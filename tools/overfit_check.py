"""Diagnose whether an 8FM RL checkpoint is overfitting.

Overfitting in this project can only show up as a gap between the *training*
signal (self-play / league games, where the policy is in-distribution) and the
*held-out* signal (the controlled-seat evaluation on fresh seeds and against
fixed greedy/combo/supervised opponents).  This tool reads a training metrics
file and reports that gap, the behaviour-cloning warm-start statistics and the
entropy trend, then prints a verdict.

Usage:
    python -X utf8 tools/overfit_check.py --metrics artifacts/astra/lu_astra-metrics.json
    python -X utf8 tools/overfit_check.py --metrics models/lu_cosmos-metrics.json --last 100
    python -X utf8 tools/overfit_check.py --metrics ... --model models/lu_cosmos.json --games 40

The optional ``--model`` check plays a fresh, fixed-seed controlled-seat match
against greedy and combo and compares the result with the reported training
score.  It needs the simulator (NumPy path) but not torch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _flatten_updates(metrics: dict) -> list[dict]:
    updates: list[dict] = list(metrics.get("updates", []))
    if not updates:
        for chunk in metrics.get("chunks", []):
            updates.extend(chunk.get("updates", []))
    return updates


def _flatten_evaluations(metrics: dict) -> list[dict]:
    evaluations: list[dict] = list(metrics.get("evaluations", []))
    if not evaluations:
        for chunk in metrics.get("chunks", []):
            evaluations.extend(chunk.get("evaluations", []))
    return evaluations


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _metrics_report(metrics: dict, last: int) -> dict:
    updates = _flatten_updates(metrics)
    evaluations = _flatten_evaluations(metrics)
    tail = updates[-last:] if last > 0 else updates

    train_score = _mean([float(u.get("mean_score", 0.0)) for u in tail])
    train_win = _mean([float(u.get("win_rate", 0.0)) for u in tail])
    train_success = _mean([float(u.get("success_rate", 0.0)) for u in tail])
    entropy_start = float(updates[0].get("entropy", 0.0)) if updates else 0.0
    entropy_end = float(updates[-1].get("entropy", 0.0)) if updates else 0.0

    eval_score = eval_win = eval_success = 0.0
    h2h = chance = 0.0
    if evaluations:
        summary = evaluations[-1].get("summary", {})
        head = evaluations[-1].get("head_to_head", {})
        eval_score = float(summary.get("mean_score", 0.0))
        eval_win = float(summary.get("win_rate", 0.0))
        eval_success = float(summary.get("success_rate", 0.0))
        h2h = float(head.get("win_rate", 0.0))
        chance = float(head.get("chance", 0.0))

    warm = metrics.get("warm_start", {}) or {}
    return {
        "updates_seen": len(updates),
        "evaluations_seen": len(evaluations),
        "train_score": train_score,
        "train_win": train_win,
        "train_success": train_success,
        "eval_score": eval_score,
        "eval_win": eval_win,
        "eval_success": eval_success,
        "score_gap": train_score - eval_score,
        "win_gap": train_win - eval_win,
        "success_gap": train_success - eval_success,
        "entropy_start": entropy_start,
        "entropy_end": entropy_end,
        "h2h_win": h2h,
        "h2h_chance": chance,
        "bc_accuracy": float(warm.get("bc_accuracy", 0.0)),
        "bc_loss": float(warm.get("bc_loss", 0.0)),
        "bc_epochs": float(warm.get("bc_epochs", 0.0)),
    }


def _verdict(report: dict) -> tuple[str, list[str]]:
    notes: list[str] = []
    score_gap = report["score_gap"]
    win_gap = report["win_gap"]

    if report["bc_epochs"] and report["bc_accuracy"] > 0.98:
        notes.append(
            f"behaviour cloning reached {report['bc_accuracy']:.3f} accuracy over "
            f"{report['bc_epochs']:.0f} epochs - the warm start is close to a "
            "memorised teacher; prefer fewer epochs / a stronger teacher."
        )
    if report["entropy_end"] < 0.01 and report["updates_seen"] > 50:
        notes.append(
            f"policy entropy collapsed to {report['entropy_end']:.4f}; the policy "
            "may be committing to one line and losing exploration."
        )
    if score_gap > 6.0:
        notes.append(
            f"training score is {score_gap:.1f} points above the held-out score - "
            "a real generalisation gap."
        )
    elif score_gap > 3.0:
        notes.append(
            f"mild generalisation gap ({score_gap:.1f} points); watch it does not grow."
        )
    if win_gap > 0.15:
        notes.append(f"win-rate gap {win_gap:.3f} between train and held-out seats.")

    if score_gap > 6.0 or win_gap > 0.15:
        return "OVERFITTING", notes
    if score_gap > 3.0 or win_gap > 0.08:
        return "MILD GAP", notes
    return "HEALTHY", notes


def _live_check(model_path: Path, games: int, seed_base: int) -> dict:
    from eightfm.baselines import ComboPolicy, GreedyPolicy
    from eightfm.rl import RLGreedyPolicy, load_rl
    from eightfm.rl_train import evaluate_controlled_seat

    policy = RLGreedyPolicy(load_rl(model_path))
    result: dict[str, dict[str, float]] = {}
    for name, opponent in (("greedy", GreedyPolicy(seed=31)), ("combo", ComboPolicy(seed=33))):
        scores: list[float] = []
        wins: list[float] = []
        for players in (3, 4, 5, 6, 7):
            report = evaluate_controlled_seat(
                players, policy, opponent, games, seed_base=seed_base + players * 1000
            )
            scores.append(report.mean_score)
            wins.append(report.win_rate)
        result[name] = {"mean_score": _mean(scores), "win_rate": _mean(wins)}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, help="Training metrics JSON")
    parser.add_argument("--model", help="Optional RLNetwork JSON for a live held-out check")
    parser.add_argument("--last", type=int, default=100, help="Training updates to average")
    parser.add_argument("--games", type=int, default=40, help="Games per opponent per player count")
    parser.add_argument("--seed-base", type=int, default=880000)
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    if not metrics_path.exists():
        print(f"No metrics at {metrics_path}.")
        return 1
    metrics = _load(metrics_path)
    report = _metrics_report(metrics, args.last)

    print(f"checkpoint     : {metrics_path}")
    print(f"updates seen   : {report['updates_seen']} | evaluations: {report['evaluations_seen']}")
    print()
    print("training signal (last updates) vs held-out evaluation")
    print("  metric   |   train |   eval  |   gap")
    print("  ---------+---------+---------+--------")
    print(f"  score    | {report['train_score']:7.1f} | {report['eval_score']:7.1f} | {report['score_gap']:+6.1f}")
    print(f"  win rate | {report['train_win']:7.3f} | {report['eval_win']:7.3f} | {report['win_gap']:+6.3f}")
    print(f"  >60 rate | {report['train_success']:7.3f} | {report['eval_success']:7.3f} | {report['success_gap']:+6.3f}")
    print()
    print(f"entropy        : {report['entropy_start']:.4f} -> {report['entropy_end']:.4f}")
    print(f"vs champion    : {report['h2h_win']:.3f} (chance {report['h2h_chance']:.3f})")
    if report["bc_epochs"]:
        print(
            f"bc warm start  : accuracy {report['bc_accuracy']:.3f}, "
            f"loss {report['bc_loss']:.4f}, epochs {report['bc_epochs']:.0f}"
        )

    if args.model:
        model_path = Path(args.model)
        if not model_path.exists():
            print(f"\nlive check skipped: no model at {model_path}")
        else:
            print(f"\nlive held-out check ({args.games} games per opponent per player count)")
            live = _live_check(model_path, args.games, args.seed_base)
            for name, values in live.items():
                print(f"  vs {name:8s}: score {values['mean_score']:5.1f} | win {values['win_rate']:.3f}")

    verdict, notes = _verdict(report)
    print(f"\nverdict: {verdict}")
    for note in notes:
        print(f"  - {note}")
    if verdict == "HEALTHY":
        print("  - training and held-out performance are consistent; no strong overfit signal.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
