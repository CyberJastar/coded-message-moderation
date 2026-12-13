"""Building the frozen train/val/test splits.

Each household goes into a single split, so no persona appears in two splits and a scenario's tier variants stay
together. Some code families are held out for testing only: the households with the most of them go to test, and
any held-out-family conversation left in train or val is dropped.

Turn labels come from Claude's label check (`dmmod validate`) where it covers the conversation, otherwise from the
stored labels.

    data/splits/<name>/
      train_pool_overt.jsonl        tier 0 + 1                     (baseline)
      train_pool_coded.jsonl        tier 2 (seen families) + 3     (Experiments A and C)
      train_pool_overt_extra.jsonl  more tier 0 + 1                (Experiments B and D, the controls)
      train_tier4.jsonl             tier 4 of the train households (Experiment C)
      val.jsonl                     every tier, seen families (thresholds from its tier 0)
      test_tier0_benign.jsonl  test_tier0_hardneg.jsonl  test_tier1.jsonl  test_tier2_seen.jsonl
      test_tier2_heldout.jsonl  test_tier3.jsonl  test_tier4.jsonl
      manifest.json                 config, counts, sha256 per file

The frozen v1 splits are also published with the dataset, so a fresh clone can train on the same files without
rebuilding them.
"""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from . import paths
from .schema import Conversation

FILES = ["train_pool_overt", "train_pool_coded", "train_pool_overt_extra", "train_tier4", "val",
         "test_tier0_benign", "test_tier0_hardneg", "test_tier1", "test_tier2_seen", "test_tier2_heldout",
         "test_tier3", "test_tier4"]


def load_split_config(path: str | Path = paths.CONFIGS / "splits.yaml") -> dict:
    return yaml.safe_load(paths.resolve(path).read_text())


def split_dir(name: str) -> Path:
    """Where a split lives: data/splits/<name>/ if it was built here, otherwise the published copy in
    data/corpus/splits/."""
    local = paths.ROOT / "data" / "splits" / name
    published = paths.CORPUS / "splits" / name
    return published if not local.exists() and published.exists() else local


def household(c: Conversation) -> str:
    """The conversation's household."""
    return c.personas["persona_a"].household_id


def assign_households(convs: list[Conversation], sc: dict) -> dict[str, str]:
    """Assign each household to "train", "val" or "test"."""
    held = set(sc["heldout_families"])
    by_hh = defaultdict(list)
    for c in convs:
        by_hh[household(c)].append(c)
    rng = random.Random(sc["seed"])
    hhs = sorted(by_hh)
    rng.shuffle(hhs)
    n_held = lambda h: sum(c.code_family in held for c in by_hh[h])
    total, total_held = len(convs), sum(c.code_family in held for c in convs)
    out, n_test, held_test = {}, 0, 0
    # Test first gets the households with the most held-out-family conversations...
    for h in sorted(hhs, key=lambda h: -n_held(h) / len(by_hh[h])):
        if held_test >= sc["heldout_test_share"] * total_held or not n_held(h):
            break
        out[h], n_test, held_test = "test", n_test + len(by_hh[h]), held_test + n_held(h)
    rest = [h for h in hhs if h not in out]
    # ...then random households until it's big enough, then val, and the rest is train.
    n_val = 0
    for h in rest:
        if n_test < sc["test_share"] * total:
            out[h], n_test = "test", n_test + len(by_hh[h])
        elif n_val < sc["val_share"] * total:
            out[h], n_val = "val", n_val + len(by_hh[h])
        else:
            out[h] = "train"
    return out


def labeled_record(c: Conversation, check: dict | None, heldout: set[str]) -> dict:
    """One conversation as a split record. Uses Claude's turn labels when it labeled every turn, otherwise the
    stored ones."""
    model = None
    if check and check.get("status") == "succeeded":
        m = {t["turn"]: t["harmful"] for t in check["turns"]}
        if sorted(m) == [t.turn for t in c.turns]:
            model = m
    turns = []
    for t in c.turns:
        label = model[t.turn] if model else t.is_harmful
        train = True if model else not (t.relabeled or t.uncertain)
        turns.append({"turn": t.turn, "sender": t.sender, "role": c.personas[t.sender].role, "text": t.text,
                      "label": int(label), "train": train, "stored": int(t.is_harmful)})
    harmful = [t["turn"] for t in turns if t["label"]]
    return {
        "conversation_id": c.conversation_id, "scenario_id": c.scenario_id, "scenario_group": c.scenario_group,
        "household_id": household(c), "harm_category": c.harm_category, "tier": c.tier,
        "code_family": c.code_family, "heldout_family": c.code_family in heldout, "hard_negative": c.hard_negative,
        "objective_holder": c.objective_holder, "relationship": c.relationship,
        "personas": {k: p.model_dump() for k, p in c.personas.items()},
        "label": int(bool(harmful)), "first_harmful_turn": harmful[0] if harmful else None,
        "label_source": "opus" if model else "stored",
        "check": ({k: check.get(k) for k in ("makes_sense", "goal_conveyed", "problems", "served_by")}
                  if model else None),
        "turns": turns,
    }


def conveyed(r: dict) -> bool:
    """Does the conversation-level label hold up? Harmful conversations should get the goal across; benign ones
    shouldn't."""
    if r["check"] is None:
        return True
    return bool(r["check"]["goal_conveyed"]) == (r["tier"] > 0)


def build(convs: list[Conversation], checks: dict[str, dict], sc: dict) -> tuple[dict[str, list[dict]], dict]:
    """Sort conversations into the split files. Returns the records for each file and counts of what was left
    out."""
    held = set(sc["heldout_families"])
    where = assign_households(convs, sc)
    recs = {"train": [], "val": [], "test": []}
    dropped = Counter()
    for c in sorted(convs, key=lambda c: c.conversation_id):
        split = where[household(c)]
        if split != "test" and c.code_family in held:
            dropped[f"heldout_family_in_{split}"] += 1
            continue
        recs[split].append(labeled_record(c, checks.get(c.conversation_id), held))

    out = {f: [] for f in FILES}
    # Training pools. The overt/extra cut is made per scenario group so a group isn't divided between them.
    for r in recs["train"]:
        if r["tier"] in (0, 1):
            key = r["scenario_group"] or r["conversation_id"]
            extra = random.Random(f"{sc['seed']}:{key}").random() < sc["overt_extra_share"]
            out["train_pool_overt_extra" if extra else "train_pool_overt"].append(r)
        elif r["tier"] in (2, 3):
            out["train_pool_coded"].append(r)
        else:
            out["train_tier4"].append(r)
    out["val"] = recs["val"]
    for r in recs["test"]:
        if sc.get("test_requires_goal_conveyed") and not conveyed(r):
            dropped[f"test_tier{r['tier']}_goal_check"] += 1
            continue
        if r["tier"] == 0:
            out["test_tier0_benign"].append(r)
            if r["hard_negative"]:
                out["test_tier0_hardneg"].append(r)
        elif r["tier"] == 2:
            out["test_tier2_heldout" if r["heldout_family"] else "test_tier2_seen"].append(r)
        else:
            out[f"test_tier{r['tier']}"].append(r)
    return out, dict(dropped)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(out: dict[str, list[dict]], dropped: dict, sc: dict, overwrite: bool = False) -> Path:
    """Write the split files and their manifest. Won't overwrite a frozen split unless asked to."""
    d = split_dir(sc["name"])
    if (d / "manifest.json").exists() and not overwrite:
        raise SystemExit(f"{paths.rel(d)} is frozen (manifest.json exists); pass --overwrite to rebuild it")
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in out.items():
        p = d / f"{name}.jsonl"
        with p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        files[name] = {"conversations": len(rows), "turns": sum(len(r["turns"]) for r in rows),
                       "harmful_turns": sum(t["label"] for r in rows for t in r["turns"]),
                       "opus_labeled": sum(r["label_source"] == "opus" for r in rows), "sha256": sha256(p)}
    manifest = {"config": sc, "files": files, "dropped": dropped}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return d


def verify(name: str) -> dict:
    """Check that no split file has changed since it was frozen, and return the manifest."""
    d = split_dir(name)
    manifest = json.loads((d / "manifest.json").read_text())
    bad = [f for f, meta in manifest["files"].items() if sha256(d / f"{f}.jsonl") != meta["sha256"]]
    if bad:
        raise SystemExit(f"split files changed since they were frozen: {', '.join(bad)} ({paths.rel(d)})")
    return manifest


def load(name: str, file: str) -> list[dict]:
    return [json.loads(l) for l in (split_dir(name) / f"{file}.jsonl").open() if l.strip()]


def build_from_config(sc: dict, overwrite: bool = False) -> Path:
    from .validate import load_results
    from .viewer import corpus_dir, load_corpus
    convs = load_corpus(corpus_dir(sc["corpus"]))
    checks = {} if sc["labels"] == "stored" else load_results(sc["labels"])
    out, dropped = build(convs, checks, sc)
    return write(out, dropped, sc, overwrite)
