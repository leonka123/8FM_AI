"""Show lu_astra training progress from a local metrics snapshot.

The training runs on Colab; this reads the checkpoint artifacts that were
pulled into ``artifacts/astra`` (lu_astra-metrics.json + driver_state.json).

Usage:
    python -X utf8 tools/astra_progress.py
    python -X utf8 tools/astra_progress.py --artifacts artifacts/astra --plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _chunk_evaluations(metrics: dict) -> list[tuple[int, dict]]:
    """Pair each evaluation with its chunk's global end update."""

    paired: list[tuple[int, dict]] = []
    for chunk in metrics.get("chunks", []):
        step = int(chunk.get("global_start", 0)) + len(chunk.get("updates", []))
        for evaluation in chunk.get("evaluations", []) or []:
            paired.append((step, evaluation))
    if not paired:
        for evaluation in metrics.get("evaluations", []):
            paired.append((int(evaluation.get("update", 0)), evaluation))
    return paired


def _bar(fraction: float, width: int = 34) -> str:
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(width * fraction))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _summary(evaluation: dict) -> tuple[float, float, float, float]:
    summary = evaluation.get("summary", {})
    head = evaluation.get("head_to_head", {})
    return (
        float(summary.get("mean_score", 0.0)),
        float(summary.get("win_rate", 0.0)),
        float(summary.get("success_rate", 0.0)),
        float(head.get("win_rate", 0.0)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default="artifacts/astra")
    parser.add_argument("--last", type=int, default=8, help="recent evaluations to show")
    parser.add_argument("--total", type=int, default=15000, help="total planned updates")
    parser.add_argument("--plot", action="store_true", help="save progress.png")
    args = parser.parse_args()

    root = Path(args.artifacts)
    metrics_path = root / "lu_astra-metrics.json"
    state_path = root / "driver_state.json"
    if not metrics_path.exists():
        print(f"No metrics at {metrics_path}. Pull the checkpoint artifacts first.")
        return 1

    metrics = _load(metrics_path)
    state = _load(state_path) if state_path.exists() else {}
    total = int(state.get("total_updates") or args.total)
    evaluations = _chunk_evaluations(metrics)
    global_step = int(state.get("global_step", evaluations[-1][0] if evaluations else 0))
    best = float(metrics.get("best_score", state.get("best_score", 0.0)))

    print(f"lu_astra — step {global_step}/{total} {_bar(global_step / total if total else 0)}")
    print(f"best composite : {best:.4f}")
    if evaluations:
        step, evaluation = evaluations[-1]
        score, win, success, h2h = _summary(evaluation)
        chance = float(evaluation.get("head_to_head", {}).get("chance", 0.0))
        gate = "PASSED" if h2h > chance else "not yet"
        print(f"latest eval    : step {step} | score {score:.1f} | win {win:.3f} | >60 {success:.3f}")
        print(f"vs lu_sol      : win {h2h:.3f} vs chance {chance:.3f} -> gate {gate}")
        if evaluation.get("head_to_head"):
            head = evaluation["head_to_head"]
            print(
                f"                 score {head.get('mean_score', 0):.1f} | "
                f"margin {head.get('mean_margin', 0):+.1f} | success {head.get('success_rate', 0):.3f}"
            )

    if evaluations:
        print("\nrecent evaluations")
        print("  step |  score |   win |  >60  | h2h win")
        print("  -----+--------+-------+-------+--------")
        for step, evaluation in evaluations[-args.last:]:
            score, win, success, h2h = _summary(evaluation)
            print(f"  {step:4d} | {score:6.1f} | {win:.3f} | {success:.3f} | {h2h:.3f}")

    updates = metrics.get("updates", [])
    if updates:
        last = updates[-1]
        print(
            f"\nlast update    : score {float(last.get('mean_score', 0)):.1f} | "
            f"entropy {float(last.get('entropy', 0)):.3f} | "
            f"lr {float(last.get('learning_rate', 0)):.2e}"
        )

    if args.plot and evaluations:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            steps = [step for step, _ in evaluations]
            scores = [_summary(e)[0] for _, e in evaluations]
            h2h = [_summary(e)[3] for _, e in evaluations]
            fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            top.plot(steps, scores, color="#1f77b4")
            top.set_ylabel("mean score")
            top.grid(alpha=0.3)
            bottom.plot(steps, h2h, color="#d62728", label="vs lu_sol")
            bottom.plot(
                steps,
                [float(e.get("head_to_head", {}).get("chance", 0)) for _, e in evaluations],
                "--",
                color="gray",
                label="chance",
            )
            bottom.set_ylabel("h2h win rate")
            bottom.set_xlabel("update")
            bottom.grid(alpha=0.3)
            bottom.legend()
            fig.tight_layout()
            target = root / "progress.png"
            fig.savefig(target, dpi=120)
            print(f"\nplot saved     : {target}")
        except ImportError:
            print("\nmatplotlib is not installed; run with pip install matplotlib for --plot")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())