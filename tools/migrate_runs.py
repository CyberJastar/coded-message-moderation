"""One-off script that renames old training runs (stages A/B/C) to the Baseline and Experiments A-D. Safe to run
twice.

    uv run python tools/migrate_runs.py [runs]        (--dry-run to only print the moves)

    runs/<split>/<run>/stage_a          -> runs/<split>/<run>/baseline
    runs/<split>/<run>/stage_b          -> runs/<split>/<run>/experiment_a
    runs/<split>/<run>/stage_c          -> runs/<split>/<run>/experiment_b
    runs/<split>/<run>-t4/stage_b       -> runs/<split>/<run>/experiment_c   (it started from <run>'s stage A)
    runs/<split>/<run>-t4/stage_c       -> runs/<split>/<run>/experiment_d
    runs/<split>/<run>-t4/stage_a       removed (links to <run>/stage_a), then the empty <run>-t4/

It also updates each seed's config.json and metrics.json to use the new names and folders.
"""
import json
import shutil
import sys
from pathlib import Path

PLAIN = {"stage_a": "baseline", "stage_b": "experiment_a", "stage_c": "experiment_b"}
T4 = {"stage_b": "experiment_c", "stage_c": "experiment_d"}
EXP = {"baseline": "baseline", "experiment_a": "a", "experiment_b": "b", "experiment_c": "c", "experiment_d": "d"}


def fix_json(seed_dir: Path, run: str, folder: str, dry: bool):
    """Update one seed's config.json and metrics.json to the new experiment and run names."""
    for name in ("config.json", "metrics.json"):
        p = seed_dir / name
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        d.pop("stage", None)
        d = {"experiment": EXP[folder], **d}
        if name == "config.json":
            for k in ("b_extra_pools", "reuse_stage_a"):
                d.pop(k, None)
            if d.get("name"):
                d["name"] = run
            if "init" in d and "/stage_a/" in d["init"]:  # .../<old run>/stage_a/seed_n/model
                head, tail = d["init"].split("/stage_a/")
                d["init"] = f"{head.rsplit('/', 1)[0]}/{run}/baseline/{tail}"
        else:
            d["run"] = run
        if not dry:
            p.write_text(json.dumps(d, indent=2) + "\n")


def move(src: Path, dst: Path, run: str, dry: bool):
    """Rename one experiment folder and fix up its seeds."""
    if dst.exists():
        raise SystemExit(f"{dst} already exists; not moving {src} over it")
    print(f"{src} -> {dst}")
    if not dry:
        src.rename(dst)
    for seed_dir in sorted((src if dry else dst).glob("seed_*")):
        fix_json(seed_dir, run, dst.name, dry)


def main(root: Path, dry: bool):
    for split in sorted(p for p in root.iterdir() if p.is_dir()):
        for run_dir in sorted(p for p in split.iterdir() if p.is_dir() and not p.name.endswith("-t4")):
            for old, new in PLAIN.items():
                if (run_dir / old).exists():
                    move(run_dir / old, run_dir / new, run_dir.name, dry)
        for t4 in sorted(split.glob("*-t4")):
            parent = split / t4.name.removesuffix("-t4")
            if not parent.is_dir():
                raise SystemExit(f"{t4}: no {parent} to merge into")
            for old, new in T4.items():
                if (t4 / old).exists():
                    move(t4 / old, parent / new, parent.name, dry)
            a = t4 / "stage_a"
            if a.exists():
                if any(not s.is_symlink() for s in a.iterdir()):
                    raise SystemExit(f"{a} holds a trained model, not links to {parent.name}'s; left in place")
                print(f"remove {a} (links to {parent.name}'s baseline)")
                if not dry:
                    shutil.rmtree(a)
            if not dry and not any(t4.iterdir()):
                t4.rmdir()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    main(Path(args[0] if args else "runs"), "--dry-run" in sys.argv)
