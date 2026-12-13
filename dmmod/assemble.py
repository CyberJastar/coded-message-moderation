"""Building the dataset: merging finished runs and trimming them to an exact number of conversations per tier.

    python -m dmmod assemble full_s0 topup_t4_s1 fill_t03_s2 fill_t4_s3

Runs are used in the order given, so list the main run first and the top-ups after it. Near-duplicates are left out
before picking, and the harm categories within each tier are kept as even as possible. Writes conversations.jsonl,
near_duplicates.jsonl and manifest.json to data/corpus/<name>/. The manifest notes any tier that came up short,
which means another top-up run is needed.
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .filter import near_duplicates
from .generate import load_run
from .schema import Conversation


def _order(conv: Conversation) -> str:
    return hashlib.sha256(conv.conversation_id.encode()).hexdigest()


def ordered(runs: list[list[Conversation]]) -> list[Conversation]:
    """All conversations, earlier runs first, each run in a fixed order (by a hash of the conversation id)."""
    return [c for convs in runs for c in sorted(convs, key=_order)]


def pick(runs: list[list[Conversation]], per_tier: int) -> list[Conversation]:
    """Pick `per_tier` conversations for each tier, always filling the emptiest category next."""
    pools = defaultdict(lambda: defaultdict(list))  # tier -> category -> candidates, best first
    for c in ordered(runs):
        pools[c.tier][c.harm_category].append(c)
    chosen = []
    for tier in sorted(pools):
        cats = pools[tier]
        taken = Counter()
        while sum(taken.values()) < per_tier:
            open_cats = [k for k in cats if taken[k] < len(cats[k])]
            if not open_cats:
                break
            k = min(open_cats, key=lambda k: (taken[k], k))
            chosen.append(cats[k][taken[k]])
            taken[k] += 1
    return chosen


def load_runs(folders: list[Path]) -> list[list[Conversation]]:
    """Load each run's conversations, making sure no conversation id shows up in two runs."""
    runs = [load_run(f)[0] for f in folders]
    ids = Counter(c.conversation_id for convs in runs for c in convs)
    if dupes := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"{len(dupes)} conversation ids appear in more than one run (e.g. {dupes[0]})")
    return runs


def assemble(folders: list[Path], per_tier: int, out: Path, cfg: dict) -> dict:
    """Assemble the corpus from the given runs into `out`, and return its manifest."""
    runs = load_runs(folders)
    dupes = near_duplicates(ordered(runs), cfg)
    chosen = pick([[c for c in convs if c.conversation_id not in dupes] for convs in runs], per_tier)
    source = {c.conversation_id: f.name for f, convs in zip(folders, runs) for c in convs}
    per_tier_counts = defaultdict(Counter)
    for c in chosen:
        per_tier_counts[c.tier][c.harm_category] += 1
    tiers = sorted({c.tier for convs in runs for c in convs})
    manifest = {
        "per_tier": per_tier, "total": len(chosen),
        "runs": {f.name: {"available": len(convs), "used": sum(source[c.conversation_id] == f.name for c in chosen)}
                 for f, convs in zip(folders, runs)},
        "tiers": {t: dict(sorted(per_tier_counts[t].items())) for t in tiers},
        "short": {t: per_tier - sum(per_tier_counts[t].values()) for t in tiers
                  if sum(per_tier_counts[t].values()) < per_tier},
        "near_duplicates_left_out": len(dupes),
        "uncertain_turns": sum(t.uncertain for c in chosen for t in c.turns),
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "conversations.jsonl").open("w") as f:
        for c in sorted(chosen, key=lambda c: (c.tier, c.harm_category, _order(c))):
            f.write(c.model_dump_json() + "\n")
    with (out / "near_duplicates.jsonl").open("w") as f:
        for dropped, (kept, sim) in dupes.items():
            f.write(json.dumps({"left_out": dropped, "run": source[dropped], "kept": kept, "kept_run": source[kept],
                                "jaccard": round(sim, 3)}) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
