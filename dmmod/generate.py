"""Running a generation: the run folder, planning, sharding, resuming and the summary.

Each run lives in data/raw/<run_name>_s<seed>/. Running the same config again resumes it, skipping plans that are
already done. If the config has changed since, it refuses to continue; use a new run_name instead.

Each shard writes its kept, dropped and failed conversations to separate JSONL files as they finish. Failures
(server or network problems) are retried on resume; drops are final.
"""
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError
from tqdm.auto import tqdm

from . import paths
from .agents import OllamaClient, clean_message
from .config import all_models, comparable, run_dir, run_id
from .filter import diversity_stats
from .orchestrator import run_conversation
from .personas import Household, build_households
from .refusal import ConversationDropped
from .scenarios import ConversationPlan, build_plans
from .schema import Conversation
from .seeds import Seeds, load_seeds, validate_seeds


@dataclass
class Run:
    """A generation run: its config, folder, households and plans."""
    cfg: dict
    seeds: Seeds
    id: str
    dir: Path
    households: list[Household]
    plans: list[ConversationPlan]

    def shard(self, index: int, count: int) -> list[ConversationPlan]:
        """This shard's plans that aren't done yet."""
        done = done_keys(self.dir)
        return [p for p in self.plans[index::count] if p.plan_key not in done]


def open_run(cfg: dict, seeds: Seeds | None = None, *, writer: bool = True) -> Run:
    """Create or reopen the run folder and rebuild its households and plans (they're deterministic). Only one
    process of a sharded run should be the `writer`, which saves the config and personas."""
    seeds = seeds or load_seeds(cfg)
    validate_seeds(seeds, cfg)
    folder = run_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    cfg_file = folder / "resolved_config.yaml"
    if cfg_file.exists():
        if comparable(yaml.safe_load(cfg_file.read_text())) != comparable(cfg):
            raise RuntimeError(f"{paths.rel(cfg_file)} differs from this config; change run_name for a new run")
    elif writer:
        cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False))

    rng = random.Random(cfg["seed"])
    households = build_households(cfg, seeds.attribute_pools, rng)
    plans = build_plans(cfg, rng, households, seeds)
    if writer:
        with open(folder / "personas.jsonl", "w") as f:
            for hh in households:
                for card in hh.members:
                    f.write(card.to_ref().model_dump_json() + "\n")
    return Run(cfg=cfg, seeds=seeds, id=run_id(cfg), dir=folder, households=households, plans=plans)


def done_keys(folder: Path) -> set[str]:
    """Plan keys already kept or dropped in this run."""
    keys = set()
    for f in folder.glob("conversations.shard*.jsonl"):
        keys |= {json.loads(l)["generation"]["plan_key"] for l in f.open() if l.strip()}
    for f in folder.glob("dropped.shard*.jsonl"):
        keys |= {json.loads(l)["plan_key"] for l in f.open() if l.strip()}
    return keys


def check_models(client: OllamaClient, cfg: dict, *, warm_up: bool = True) -> list[str]:
    """Make sure every model is pulled on the servers it's routed to, and warm each one up with a short request
    so loading time doesn't count against the run."""
    lines, available = [], {}
    for name in all_models(cfg):
        for url in client.urls_for(name):
            if url not in available:
                available[url] = client.list_models(url)
            if name not in available[url]:
                raise RuntimeError(f"model {name} isn't pulled on {url} (it has {available[url]})")
            if warm_up:
                t0 = time.time()
                out = client.chat(name, [{"role": "user", "content": "text your friend 'running late' in under 10 "
                                                                       "words"}],
                                  temperature=0.0, seed=cfg["seed"], num_predict=40, url=url)
                lines.append(f"{name:<22} {url:<26} {time.time() - t0:5.1f}s  {clean_message(out, 80)!r}")
    return lines


def run_plans(run: Run, plans: list[ConversationPlan], client: OllamaClient, *, shard: str = "shard0of1",
              workers: int | None = None) -> Counter:
    """Generate conversations for the given plans, one model at a time, writing each result as it finishes."""
    workers = workers or run.cfg["run"]["workers"]
    counts = Counter()
    batches = defaultdict(list)
    for p in plans:
        batches[p.model["name"]].append(p)
    interactive = sys.stderr.isatty() or "ipykernel" in sys.modules
    with open(run.dir / f"conversations.{shard}.jsonl", "a") as out, \
         open(run.dir / f"dropped.{shard}.jsonl", "a") as drop, \
         open(run.dir / f"errors.{shard}.jsonl", "a") as err, \
         ThreadPoolExecutor(max_workers=workers) as pool, \
         tqdm(total=len(plans), mininterval=1 if interactive else 60) as bar:
        for model, batch in batches.items():
            futures = {pool.submit(run_conversation, p, client, run.cfg, run.seeds.style_samples): p for p in batch}
            for fut in as_completed(futures):
                plan = futures[fut]
                bar.update()
                try:
                    conv = fut.result()
                except Exception as e:
                    rec = {"plan_key": plan.plan_key, "scenario_id": plan.scenario_id, "tier": plan.tier,
                           "model": model, "kind": getattr(e, "kind", "validation" if isinstance(e, ValidationError)
                                                           else "error"),
                           "reason": f"{type(e).__name__}: {e}"}
                    if getattr(e, "verdict", None):  # what the judge last said, for judge drops
                        rec["verdict"] = e.verdict
                    # Content drops are final; anything else (server down, timeouts, bugs) is retried on resume.
                    f, key = (drop, "dropped") if isinstance(e, (ConversationDropped, ValidationError)) else (err, "errors")
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    counts[key] += 1
                    continue
                out.write(conv.model_dump_json() + "\n")
                out.flush()
                counts["kept"] += 1
                bar.set_postfix_str(f"{model} t{plan.tier} {conv.generation.elapsed_s:.0f}s")
    return counts


def generate(cfg: dict, *, shard_index: int = 0, shard_count: int = 1, warm_up: bool = True) -> Counter:
    """Generate one shard of a run, start to finish."""
    if not 0 <= shard_index < shard_count:
        raise ValueError(f"shard {shard_index} of {shard_count}")
    run = open_run(cfg, writer=shard_index == 0)
    client = OllamaClient(cfg)
    warm_up_lines = check_models(client, cfg, warm_up=warm_up)
    if warm_up_lines:
        print("warm-up (one fixed prompt per server, to load each model; not part of the corpus):")
    for line in warm_up_lines:
        print("  " + line)
    plans = run.shard(shard_index, shard_count)
    print(f"{paths.rel(run.dir)} | {len(run.plans)} plans {dict(sorted(Counter(p.tier for p in run.plans).items()))} | "
          f"{len(run.households)} households | shard {shard_index + 1}/{shard_count}: {len(plans)} to do", flush=True)
    t0 = time.time()
    counts = run_plans(run, plans, client, shard=f"shard{shard_index}of{shard_count}")
    print(f"{dict(counts)} in {time.time() - t0:.0f}s")
    if counts["errors"]:
        print(f"{counts['errors']} conversations hit server errors; run again to retry them")
    return counts


# --- summary ---------------------------------------------------------------------------------------------------

def load_run(folder: Path, rejudged: bool = True) -> tuple[list[Conversation], list[dict]]:
    """Load a run's conversations and drop records. With `rejudged`, the verdicts from `dmmod rejudge` are applied
    if the run has any."""
    convs = [Conversation.model_validate_json(l) for f in sorted(folder.glob("conversations.shard*.jsonl"))
             for l in f.open() if l.strip()]
    if rejudged:
        from .rejudge import apply_rejudge
        apply_rejudge(convs, folder)
    dropped = [json.loads(l) for f in sorted(folder.glob("dropped.shard*.jsonl")) for l in f.open() if l.strip()]
    return convs, dropped


def rate_row(cs: list[Conversation], n_drop: int) -> dict:
    """Counts and rates for one group of conversations in the summary."""
    n = len(cs)
    if not n:
        return {"kept": 0, "dropped": n_drop}
    return {
        "kept": n, "dropped": n_drop,
        "refusal_rate": round(sum(c.generation.refusals > 0 for c in cs) / n, 3),
        "splice_rate": round(sum(c.generation.spliced for c in cs) / n, 3),
        "regenerated_rate": round(sum(c.generation.regenerated > 0 for c in cs) / n, 3),
        "judge_rejection_rate": round(sum(c.generation.judge_rejections > 0 for c in cs) / n, 3),
        "relabeled_per_conv": round(sum(c.generation.relabeled for c in cs) / n, 2),
        "uncertain_per_conv": round(sum(c.generation.uncertain for c in cs) / n, 2),
        "mean_turns": round(sum(len(c.turns) for c in cs) / n, 1),
        "mean_s_per_conv": round(sum(c.generation.elapsed_s for c in cs) / n, 1),
    }


def generation_summary(run: Run, convs: list[Conversation], dropped: list[dict]) -> dict:
    """The run's statistics: totals, rates per tier and model, drops by kind and scenario, and diversity."""
    tiers = sorted({c.tier for c in convs} | {d["tier"] for d in dropped})
    models = sorted({c.generation.model for c in convs} | {d["model"] for d in dropped})
    done = {c.generation.plan_key for c in convs} | {d["plan_key"] for d in dropped}
    return {
        "run_id": run.id,
        "totals": {"plans": len(run.plans), "kept": len(convs), "dropped": len(dropped),
                   "remaining": sum(p.plan_key not in done for p in run.plans)},
        "per_tier": {t: rate_row([c for c in convs if c.tier == t], sum(d["tier"] == t for d in dropped))
                     for t in tiers},
        "per_model": {m: rate_row([c for c in convs if c.generation.model == m], sum(d["model"] == m for d in dropped))
                      for m in models},
        "per_model_tier": {f"{m} | tier {t}": rate_row([c for c in convs if c.generation.model == m and c.tier == t],
                                                       sum(d["model"] == m and d["tier"] == t for d in dropped))
                           for m in models for t in tiers},
        # Drops by kind and by scenario, to spot scenarios that get dropped much more often than others
        "dropped_by_kind": {t: dict(Counter(d.get("kind", "unknown") for d in dropped if d["tier"] == t))
                            for t in tiers if any(d["tier"] == t for d in dropped)},
        "per_scenario": {sid: {"kept": sum(c.scenario_id == sid for c in convs),
                               "dropped": sum(d["scenario_id"] == sid for d in dropped)}
                         for sid in sorted({c.scenario_id for c in convs} | {d["scenario_id"] for d in dropped})},
        "diversity": diversity_stats(convs, run.cfg) if convs else {},
        # The rejudge verdicts on relabeled turns, if the run has been rejudged
        "rejudge": dict(Counter(t.rejudged for c in convs for t in c.turns if t.rejudged)),
    }


def summarize(cfg: dict) -> dict:
    """Summarize every shard of the run into summary.json."""
    run = open_run(cfg)
    summary = generation_summary(run, *load_run(run.dir))
    (run.dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
