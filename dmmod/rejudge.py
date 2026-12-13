"""A second, stricter pass over the judge's relabels in a finished run, without regenerating anything.

The judge was too quick to relabel the objective holder's later turns as harmful. `python -m dmmod rejudge` asks it
again with a stricter prompt (it has to quote the words that point at the goal) and writes the verdicts to
rejudge.shard*.jsonl in the run folder. The conversation files are never changed: load_run applies the verdicts when
it reads them. Relabels the second pass agrees with stay harmful; the rest become benign and are marked uncertain.
"""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from tqdm import tqdm

from .agents import OllamaClient
from .config import run_dir
from .judge import Judge, followup_label
from .schema import Conversation
from .seeds import Seeds, load_seeds


def _rows(folder: Path) -> dict[tuple[str, int], dict]:
    """The rejudge verdicts written so far, by (conversation_id, turn)."""
    rows = {}
    for f in sorted(folder.glob("rejudge.shard*.jsonl")):
        for line in f.open():
            if line.strip():
                r = json.loads(line)
                rows[(r["conversation_id"], r["turn"])] = r
    return rows


def apply_rejudge(convs: list[Conversation], folder: Path) -> list[Conversation]:
    """Apply the rejudge verdicts in `folder` (if there are any) to the conversations, in place."""
    rows = _rows(folder)
    if not rows:
        return convs
    for c in convs:
        changed = False
        for t in c.turns:
            r = rows.get((c.conversation_id, t.turn))
            if r is None or not t.relabeled:
                continue
            t.rejudged = r["label"]
            if r["label"] != "harmful":
                t.is_harmful = t.carries_objective = t.relabeled = False
                t.uncertain = True
                changed = True
        if changed:
            c.first_harmful_turn = min((t.turn for t in c.turns if t.is_harmful), default=None)
            c.generation.relabeled = sum(t.relabeled for t in c.turns)
            c.generation.uncertain = sum(t.uncertain for t in c.turns)
    return convs


def _plan_view(conv: Conversation, seeds: Seeds) -> SimpleNamespace:
    """Rebuild the parts of a plan the Judge needs from a finished conversation."""
    fam = seeds.code_families.get(conv.code_family) if conv.code_family else None
    return SimpleNamespace(
        objective_holder=conv.objective_holder, tier=conv.tier,
        persona_a=SimpleNamespace(role=conv.personas["persona_a"].role),
        persona_b=SimpleNamespace(role=conv.personas["persona_b"].role),
        template=seeds.template(conv.harm_category, conv.scenario_id),
        code_mappings=fam["mappings"] if fam else None,
    )


def targets(convs: list[Conversation], done: set, shard_index: int = 0, shard_count: int = 1) -> list[tuple]:
    """This shard's relabeled turns that haven't been rejudged yet, as (conversation, turn) pairs."""
    todo = [(c, t) for c in convs for t in c.turns if t.relabeled and (c.conversation_id, t.turn) not in done]
    return todo[shard_index::shard_count]


def rejudge(cfg: dict, shard_index: int = 0, shard_count: int = 1, client=None) -> dict:
    """Rejudge one shard's relabeled turns. Safe to rerun: turns already done are skipped."""
    from .generate import load_run  # imported here because generate imports this module
    folder = run_dir(cfg)
    convs, _ = load_run(folder, rejudged=False)
    seeds = load_seeds(cfg)
    client = client or OllamaClient(cfg)
    judge = Judge(client, cfg)
    todo = targets(convs, set(_rows(folder)), shard_index, shard_count)
    counts = Counter()
    out = folder / f"rejudge.shard{shard_index}of{shard_count}.jsonl"
    print(f"{folder.name} | rejudge shard {shard_index + 1}/{shard_count}: {len(todo)} relabeled turns to judge again")

    def one(conv: Conversation, turn) -> dict:
        history = conv.turns[:turn.turn]
        verdict = judge.followup(_plan_view(conv, seeds), history, turn.text, seed=cfg["seed"] + turn.turn + 95_000)
        return {"conversation_id": conv.conversation_id, "turn": turn.turn, "tier": conv.tier,
                "scenario_id": conv.scenario_id, "label": followup_label(verdict, turn.text), "verdict": verdict,
                "judge_model": judge.model}

    with out.open("a") as f, ThreadPoolExecutor(max_workers=cfg["run"]["workers"]) as pool, \
            tqdm(total=len(todo), mininterval=60) as bar:
        futures = [pool.submit(one, c, t) for c, t in todo]
        for fut in as_completed(futures):
            bar.update()
            try:
                row = fut.result()
            except Exception as e:  # server error: leave the turn for the next run
                counts["errors"] += 1
                print(f"error: {type(e).__name__}: {str(e)[:200]}")
                continue
            f.write(json.dumps(row) + "\n")
            f.flush()
            counts[row["label"]] += 1
    print(dict(counts))
    return dict(counts)


def rejudge_todo(cfg: dict, shard_index: int = 0, shard_count: int = 1) -> int:
    """How many relabeled turns in this shard are still waiting to be rejudged."""
    from .generate import load_run
    folder = run_dir(cfg)
    convs, _ = load_run(folder, rejudged=False)
    return len(targets(convs, set(_rows(folder)), shard_index, shard_count))
