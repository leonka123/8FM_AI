"""Resumable driver that trains the ``lu_cosmos`` 8FM policy on Kaggle GPU.

``lu_cosmos`` is the v5 "opponent-modelling" successor of ``lu_astra``.  It
keeps the exact same ``RLNetwork`` architecture and JSON export, but the model
sees a much larger, opponent-aware input vector (v5: 348 state / 49 action
values) and is warm-started by behaviour cloning from ``lu_astra`` instead of
the combo teacher.  ``lu_astra`` is also the live league champion and the
head-to-head selector the best checkpoint must beat.

Why a driver instead of one call
--------------------------------
A single Kaggle session is not always long enough for the whole run, so this
driver trains in time-budgeted **chunks** and keeps enough state on disk that
the next session continues exactly where the previous one stopped:

* the latest weights (``lu_cosmos-latest.json``) are the resume point;
* ``driver_state.json`` records the global update counter and the best score so
  the learning-rate / entropy anneal stays **monotone** across sessions;
* the globally-best checkpoint is kept separately from the latest one.

Typical Kaggle use (GPU accelerator, Internet On)::

    git clone https://github.com/leonka123/8FM_AI repo
    cd repo
    python kaggle/train_lu_cosmos.py --work-dir /kaggle/working \
        --total-updates 12000 --time-budget-seconds 39600

Re-running the same command in the next session resumes automatically.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    """Walk upwards until the ``eightfm`` package is found."""
    for candidate in [start, *start.parents]:
        if (candidate / "eightfm" / "__init__.py").exists():
            return candidate
    raise SystemExit(
        "Не удалось найти пакет 'eightfm'. Запустите драйвер из клона репозитория "
        "или укажите --repo с его корнем."
    )


def _lerp(start: float, end: float, fraction: float) -> float:
    fraction = min(1.0, max(0.0, fraction))
    return start + (end - start) * fraction


def _load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"global_step": 0, "best_score": float("-inf"), "chunks": 0}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _merge_metrics(target: Path, chunk: dict, global_start: int) -> None:
    """Append one chunk's metrics to a combined file for later plotting."""
    if target.exists():
        try:
            combined = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            combined = None
    else:
        combined = None
    if not combined or combined.get("format") != "eightfm-rl-training-metrics":
        combined = {
            "format": "eightfm-rl-training-metrics",
            "config": chunk.get("config", {}),
            "chunks": [],
            "updates": [],
            "evaluations": [],
        }
    combined["config"] = chunk.get("config", combined.get("config", {}))
    combined.setdefault("chunks", []).append(
        {
            "global_start": global_start,
            "updates": chunk.get("updates", []),
            "evaluations": chunk.get("evaluations", []),
            "best_score": chunk.get("best_score"),
            "seconds": chunk.get("seconds"),
        }
    )
    combined["updates"].extend(chunk.get("updates", []))
    combined["evaluations"].extend(chunk.get("evaluations", []))
    combined["best_score"] = max(
        float(combined.get("best_score", float("-inf"))),
        float(chunk.get("best_score", float("-inf"))),
    )
    target.write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _diagnose(chunk_metrics: dict, combined_path: Path) -> None:
    """Print a cheap overfit/collapse diagnostic after a chunk.

    Mirrors the important checks of ``tools/overfit_check.py`` without needing
    the model on disk: behaviour-cloning collapse, entropy collapse and the
    train-vs-held-out score gap.
    """
    warm = chunk_metrics.get("warm_start") or {}
    if warm and float(warm.get("bc_accuracy", 0.0)) > 0.98:
        print(
            f"[diag] WARNING: BC accuracy {float(warm['bc_accuracy']):.3f} over "
            f"{float(warm.get('bc_epochs', 0)):.0f} epochs - the teacher is almost "
            "memorised; PPO may barely explore."
        )
    updates = chunk_metrics.get("updates", [])
    if updates:
        tail = updates[-20:]
        train_score = sum(float(u.get("mean_score", 0.0)) for u in tail) / len(tail)
        entropy_end = float(updates[-1].get("entropy", 0.0))
        evaluations = chunk_metrics.get("evaluations", [])
        if evaluations:
            eval_score = float(evaluations[-1].get("summary", {}).get("mean_score", 0.0))
            gap = train_score - eval_score
            flag = "WARNING" if gap > 6.0 else ("watch" if gap > 3.0 else "ok")
            print(
                f"[diag] score train {train_score:.1f} vs eval {eval_score:.1f} "
                f"(gap {gap:+.1f}) - {flag}"
            )
            summary = evaluations[-1].get("summary", {})
            if "head_to_head_win_rate" in summary:
                passed = summary.get("head_to_head_gate_passed")
                margin = float(summary.get("head_to_head_gate_margin", 0.0))
                print(
                    f"[diag] h2h {float(summary['head_to_head_win_rate']):.3f} vs "
                    f"chance {float(summary['head_to_head_chance']):.3f} "
                    f"(need +{margin:.3f}); gate {'PASS' if passed else 'not yet'}"
                )
        if entropy_end < 0.01 and len(updates) > 50:
            print(
                f"[diag] WARNING: entropy {entropy_end:.4f} - policy may be "
                "committing to one line and losing exploration."
            )


def _numpy_sanity(model_path: Path, games: int = 2) -> bool:
    """Run the exported checkpoint through the NumPy deployment path.

    This catches export/format breakage and gross torch-vs-NumPy divergence
    that the torch-only training loop would never notice.
    """
    if not model_path.exists():
        return True
    try:
        from eightfm.baselines import GreedyPolicy
        from eightfm.rl import RLGreedyPolicy, load_rl
        from eightfm.rl_train import evaluate_controlled_seat

        network = load_rl(model_path)
        report = evaluate_controlled_seat(
            4, RLGreedyPolicy(network), GreedyPolicy(seed=31), games
        )
        print(
            f"[diag] numpy sanity OK: v{network.feature_version} "
            f"state {network.W1.shape[0]}, {games} games -> score {report.mean_score:.1f}"
        )
        return True
    except Exception as error:  # noqa: BLE001 - diagnostic must never abort training
        print(f"[diag] WARNING: NumPy sanity check failed: {error}")
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable training driver for the 'lu_cosmos' 8FM policy."
    )
    parser.add_argument(
        "--repo", default=None,
        help="Repository root (defaults to auto-detection from this file)",
    )
    parser.add_argument(
        "--work-dir", default="/kaggle/working",
        help="Where checkpoints live; keep this on persistent storage between runs",
    )
    parser.add_argument("--total-updates", type=int, default=12000)
    parser.add_argument("--chunk-updates", type=int, default=100)
    parser.add_argument("--games-per-update", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--ppo-epochs", type=int, default=6)
    parser.add_argument("--warm-start-games", type=int, default=8000)
    parser.add_argument("--bc-epochs", type=int, default=6)

    # Network width -- identical to lu_astra so the export stays compact.
    parser.add_argument("--hidden1", type=int, default=2048)
    parser.add_argument("--hidden2", type=int, default=1024)
    parser.add_argument("--action-hidden", type=int, default=1024)
    parser.add_argument(
        "--feature-version", type=int, default=5, choices=(1, 2, 3, 4, 5, 6),
        help="State/action feature layout (5 = v5 opponent modelling, the lu_cosmos default; 6 = v6 with my/leader combo identity, distance to 61, turn order)",
    )

    # Score-oriented reward and selection (the 61+ point objective).
    parser.add_argument("--win-weight", type=float, default=1.0)
    parser.add_argument("--placement-weight", type=float, default=0.3)
    parser.add_argument("--score-weight", type=float, default=1.2)
    parser.add_argument("--success-weight", type=float, default=1.5)
    parser.add_argument("--margin-weight", type=float, default=0.4)
    parser.add_argument("--success-threshold", type=float, default=61.0,
        help="Score threshold that counts as a successful game (reward bonus)")

    # League / evaluation.
    parser.add_argument("--league-fraction", type=float, default=0.85)
    parser.add_argument("--snapshot-every", type=int, default=15)
    parser.add_argument("--snapshot-pool-size", type=int, default=24)
    parser.add_argument(
        "--champion-league-weight", type=float, default=0.4,
        help=(
            "Share of league seats played against --selection-opponent "
            "(lu_astra); 0 disables live training against the champion"
        ),
    )
    parser.add_argument(
        "--selection-opponent", default="models/lu_astra.json",
        help="Champion checkpoint the best model must beat ('none' to disable)",
    )
    parser.add_argument(
        "--head-to-head-margin", type=float, default=0.02,
        help=(
            "Required win-rate edge over chance for the champion gate to open; "
            "guards against selecting a lucky checkpoint"
        ),
    )
    parser.add_argument(
        "--league-opponents",
        default="models/lu_sol.json,models/lu_luna.json",
        help=(
            "Comma-separated prefix-nested RLNetwork paths used as extra live "
            "league seats ('none' to disable); missing files are skipped at runtime"
        ),
    )
    parser.add_argument("--league-opponent-weight", type=float, default=0.15)
    parser.add_argument(
        "--bc-teacher", default="models/lu_astra.json",
        help="Frozen checkpoint used as the behaviour-cloning teacher ('none' for combo)",
    )
    parser.add_argument("--head-to-head-games", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-games", type=int, default=50)

    parser.add_argument(
        "--device", default="auto",
        help="Torch device: auto, cpu, cuda, cuda:0, mps",
    )
    parser.add_argument("--seed", type=int, default=82027)
    parser.add_argument(
        "--time-budget-seconds", type=int, default=39600,
        help="Stop cleanly before this many seconds so the session can save (0 = no limit)",
    )
    parser.add_argument(
        "--min-chunk-seconds", type=int, default=600,
        help="Do not start another chunk if less than this much budget remains",
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Ignore any existing driver state and start from scratch",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    repo = Path(args.repo).resolve() if args.repo else _find_repo_root(
        Path(__file__).resolve().parent
    )
    sys.path.insert(0, str(repo))

    try:
        from eightfm.torch_rl import (  # noqa: E402
            LU_COSMOS_ENTROPY,
            LU_COSMOS_ENTROPY_FINAL,
            LU_COSMOS_LEARNING_RATE,
            LU_COSMOS_LEARNING_RATE_FINAL,
            resolve_device,
            train_lu_cosmos,
        )
    except ImportError as error:
        raise SystemExit(
            f"Torch backend is unavailable ({error}). Install torch "
            "(see requirements-training.txt)."
        ) from error

    device = resolve_device(args.device)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    best_path = work / "lu_cosmos.json"
    latest_path = work / "lu_cosmos-latest.json"
    chunk_best_path = work / ".chunk-best.json"
    chunk_metrics_path = work / ".chunk-metrics.json"
    combined_metrics_path = work / "lu_cosmos-metrics.json"
    checkpoint_dir = work / "checkpoints"
    state_path = work / "driver_state.json"

    if args.reset:
        for stale in (state_path, latest_path, chunk_best_path, chunk_metrics_path,
                      combined_metrics_path, best_path):
            stale.unlink(missing_ok=True)
        print("[driver] --reset: starting a fresh run")

    # Never silently resume a checkpoint from a different feature layout.
    if latest_path.exists():
        try:
            existing_version = int(
                json.loads(latest_path.read_text(encoding="utf-8")).get(
                    "features_version", -1
                )
            )
        except (OSError, ValueError):
            existing_version = -1
        if existing_version not in (-1, args.feature_version):
            raise SystemExit(
                f"[driver] {latest_path.name} uses features v{existing_version}, but "
                f"--feature-version {args.feature_version} was requested. "
                "Re-run with --reset (or a new --work-dir) to start a clean run."
            )

    def _resolve(path: str | None) -> str | None:
        if not path or path.lower() == "none":
            return None
        if not Path(path).is_absolute() and (repo / path).exists():
            return str(repo / path)
        return path

    selection_opponent = _resolve(args.selection_opponent)
    bc_teacher = _resolve(args.bc_teacher)
    league_opponents = [
        _resolve(item.strip())
        for item in (args.league_opponents or "").split(",")
        if item.strip() and item.strip().lower() != "none"
    ]
    league_opponents = [path for path in league_opponents if path]

    state = _load_state(state_path)
    global_step = int(state.get("global_step", 0))
    best_score = float(state.get("best_score", float("-inf")))
    # A recorded best score is only meaningful if the checkpoint itself is
    # still on disk; otherwise a high stale score would block every new best.
    if not best_path.exists():
        best_score = float("-inf")

    print("=" * 68)
    print(
        " lu_cosmos — resumable training driver "
        f"(features v{args.feature_version})"
    )
    print(f" repo         : {repo}")
    print(f" work dir     : {work}")
    print(f" resume step  : {global_step}/{args.total_updates}")
    print(
        f" best score   : {best_score:.4f}"
        if best_score > float("-inf")
        else " best score   : -"
    )
    print(f" device       : {device}")
    print(f" net          : {args.hidden1}/{args.hidden2}/{args.action_hidden}")
    print(f" games/update : {args.games_per_update}")
    print(f" bc teacher   : {bc_teacher or 'combo'}")
    print(f" champion liga: {args.champion_league_weight} vs {selection_opponent or 'none'}")
    print(f" league extras: {', '.join(league_opponents) or 'none'} (weight {args.league_opponent_weight})")
    print(f" gate margin  : +{args.head_to_head_margin:.3f} over chance ({args.head_to_head_games} games/seat)")
    print(f" time budget  : {args.time_budget_seconds or '∞'} s")
    print("=" * 68)

    if global_step >= args.total_updates:
        print("[driver] Target already reached. Nothing to do.")
        return 0

    start_time = time.time()
    first_chunk = True
    while global_step < args.total_updates:
        elapsed = time.time() - start_time
        remaining_budget = (
            args.time_budget_seconds - elapsed
            if args.time_budget_seconds
            else float("inf")
        )
        if remaining_budget < args.min_chunk_seconds:
            print(
                f"[driver] {remaining_budget:.0f}s left - below the minimum chunk "
                "time, stopping to let the session save."
            )
            break

        chunk = min(args.chunk_updates, args.total_updates - global_step)
        span = max(1, args.total_updates)
        lr_start = _lerp(LU_COSMOS_LEARNING_RATE, LU_COSMOS_LEARNING_RATE_FINAL, global_step / span)
        lr_end = _lerp(LU_COSMOS_LEARNING_RATE, LU_COSMOS_LEARNING_RATE_FINAL, (global_step + chunk) / span)
        ent_start = _lerp(LU_COSMOS_ENTROPY, LU_COSMOS_ENTROPY_FINAL, global_step / span)
        ent_end = _lerp(LU_COSMOS_ENTROPY, LU_COSMOS_ENTROPY_FINAL, (global_step + chunk) / span)

        resume = str(latest_path) if latest_path.exists() else None
        warm_start = args.warm_start_games if (first_chunk and resume is None) else 0

        print(
            f"\n[driver] chunk {state.get('chunks', 0) + 1}: "
            f"steps {global_step}->{global_step + chunk} "
            f"(lr {lr_start:.2e}->{lr_end:.2e}, ent {ent_start:.3f}->{ent_end:.3f}, "
            f"warm_start={warm_start}, resume={'yes' if resume else 'no'})"
        )

        _, metrics = train_lu_cosmos(
            updates=chunk,
            games_per_update=args.games_per_update,
            batch_size=args.batch_size,
            ppo_epochs=args.ppo_epochs,
            seed=args.seed,
            warm_start_games=warm_start,
            bc_epochs=args.bc_epochs,
            learning_rate=lr_start,
            learning_rate_final=lr_end,
            entropy_coef=ent_start,
            entropy_coef_final=ent_end,
            league_fraction=args.league_fraction,
            snapshot_every=args.snapshot_every,
            snapshot_pool_size=args.snapshot_pool_size,
            champion_league_weight=args.champion_league_weight,
            selection_opponent_path=selection_opponent,
            bc_teacher_path=bc_teacher,
            head_to_head_games=args.head_to_head_games,
            head_to_head_margin=args.head_to_head_margin,
            league_opponent_paths=league_opponents,
            league_opponent_weight=args.league_opponent_weight,
            hidden1=args.hidden1,
            hidden2=args.hidden2,
            action_hidden=args.action_hidden,
            feature_version=args.feature_version,
            win_weight=args.win_weight,
            placement_weight=args.placement_weight,
            score_weight=args.score_weight,
            success_weight=args.success_weight,
            margin_weight=args.margin_weight,
            success_threshold=args.success_threshold,
            goal_selection=True,
            device=device,
            eval_every=args.eval_every,
            eval_games=args.eval_games,
            resume=resume,
            output=chunk_best_path,
            latest_path=latest_path,
            metrics_path=chunk_metrics_path,
            checkpoint_dir=checkpoint_dir,
            plot_path=None,
            verbose=True,
        )

        global_step += chunk
        state["global_step"] = global_step
        state["chunks"] = int(state.get("chunks", 0)) + 1

        chunk_best = float(metrics.get("best_score", float("-inf")))
        if chunk_best > best_score and chunk_best_path.exists():
            best_score = chunk_best
            shutil.copyfile(chunk_best_path, best_path)
            print(f"[driver] new global best {best_score:.4f} -> {best_path.name}")

        state["best_score"] = best_score
        _save_state(state_path, state)
        _merge_metrics(combined_metrics_path, metrics, global_step - chunk)
        _diagnose(metrics, combined_metrics_path)

        # End-to-end deployment check on the freshly written best checkpoint.
        if best_score > float("-inf") and best_path.exists():
            _numpy_sanity(best_path)

        print(
            f"[driver] progress {global_step}/{args.total_updates} "
            f"({100 * global_step / max(1, args.total_updates):.1f}%) | "
            f"elapsed {time.time() - start_time:.0f}s"
        )
        first_chunk = False

    print("\n" + "=" * 68)
    print("[driver] finished this session")
    print(f" latest : {latest_path}")
    print(f" best   : {best_path}  (score {best_score:.4f})")
    print(f" metrics: {combined_metrics_path}")
    print(f" step   : {global_step}/{args.total_updates}")
    print(" Re-run the same command to continue; download the JSON checkpoints")
    print(" from the notebook's Output tab to use them on your laptop.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
