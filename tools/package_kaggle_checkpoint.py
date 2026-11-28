"""Package local lu_astra checkpoints for a Kaggle dataset upload.

Copies the training state into a folder that can be uploaded as a Kaggle
dataset (or created with ``kaggle datasets create -p``), optionally compacting
the model JSONs so the dataset stays small.

Usage:
    python -X utf8 tools/package_kaggle_checkpoint.py
    python -X utf8 tools/package_kaggle_checkpoint.py --source artifacts/astra --dataset lu-astra-checkpoint
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

FILES = (
    "lu_astra.json",
    "lu_astra-latest.json",
    "lu_astra-metrics.json",
    "driver_state.json",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="artifacts/astra")
    parser.add_argument("--output", default="kaggle_upload")
    parser.add_argument("--dataset", default="lu-astra-checkpoint")
    parser.add_argument("--username", default="leonka123")
    parser.add_argument("--no-compact", action="store_true")
    args = parser.parse_args()

    source = Path(args.source)
    target = Path(args.output) / args.dataset
    target.mkdir(parents=True, exist_ok=True)

    missing = [name for name in FILES if not (source / name).exists()]
    if missing:
        print("missing checkpoints:", ", ".join(missing))
        return 1

    for name in FILES:
        shutil.copyfile(source / name, target / name)

    if not args.no_compact:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from eightfm.rl import load_rl, save_rl

        for name in ("lu_astra.json", "lu_astra-latest.json"):
            path = target / name
            before = path.stat().st_size
            save_rl(load_rl(path), path, compact=True)
            print(f"compacted {name}: {before / 1e6:.1f} -> {path.stat().st_size / 1e6:.1f} MB")

    metadata = {
        "title": "lu astra checkpoint",
        "id": f"{args.username}/{args.dataset}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (target / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    state = json.loads((target / "driver_state.json").read_text(encoding="utf-8"))
    readme = f"""# lu_astra checkpoint

Resume data for `kaggle/lu_astra-continue.ipynb`.

- global_step: {state.get('global_step')}
- best_score: {state.get('best_score')}
- chunks: {state.get('chunks')}

Attach this dataset to the Kaggle notebook; the resume cell copies the files
into `/kaggle/working`.
"""
    (target / "README.md").write_text(readme, encoding="utf-8")

    print(f"\npackaged -> {target}")
    for name in sorted(p.name for p in target.iterdir()):
        print(f"  {name}: {(target / name).stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())