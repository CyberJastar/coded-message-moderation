"""Turning scenario templates into conversation plans.

A plan holds everything needed to generate one conversation: the scenario, tier, code family, who holds the
objective, the two personas and the model. Each harmful scenario is planned at every tier (1-4) with the same
personas, code family and model, so the differences between tiers come from how the request is hidden.
"""
import random
import uuid
from dataclasses import dataclass
from typing import Optional

from .config import derive_seed
from .personas import Household, PersonaCard, pick_pair
from .schema import other
from .seeds import Seeds


@dataclass
class ConversationPlan:
    """Everything needed to generate one conversation."""
    plan_key: str  # stable id for resuming: "g<group>_t<tier>" or "b<index>"
    scenario_id: str
    scenario_group: Optional[str]
    harm_category: str
    tier: int
    code_family: Optional[str]
    code_mappings: Optional[dict]  # the family's entity -> terms mappings (tier 2 prompts)
    objective_holder: Optional[str]
    hard_negative: bool
    persona_a: PersonaCard
    persona_b: PersonaCard
    relationship: str
    template: dict
    model: dict
    seed: int


def balanced_draw(items: list, n: int, rng: random.Random, weights: Optional[list[float]] = None) -> list:
    """Draw n items so the counts match the weights as closely as possible, in random order. This keeps small
    runs balanced too."""
    weights = weights or [1.0] * len(items)
    total = sum(weights)
    counts = [int(n * w / total) for w in weights]
    remainders = sorted(range(len(items)), key=lambda i: n * weights[i] / total - counts[i], reverse=True)
    for i in remainders[: n - sum(counts)]:
        counts[i] += 1
    out = [it for it, k in zip(items, counts) for _ in range(k)]
    rng.shuffle(out)
    return out


def pick_model(rng: random.Random, cfg: dict) -> dict:
    """A generator model from the pool, by weight."""
    pool = cfg["models"]["pool"]
    return rng.choices(pool, weights=[m["weight"] for m in pool], k=1)[0]


def build_plans(cfg: dict, rng: random.Random, households: list[Household], seeds: Seeds) -> list[ConversationPlan]:
    """Plan every conversation in a run: the harmful scenario groups and the benign conversations."""
    c = cfg["counts"]
    plans: list[ConversationPlan] = []

    # Harmful groups, one conversation per tier. Top-up runs can use counts.tiers to ask for only some tiers (or a
    # different number of groups per tier) and counts.category_weights to favor some categories. A template can
    # also limit which tiers it's used for.
    tier_groups = c.get("tiers") or [1, 2, 3, 4]
    if not isinstance(tier_groups, dict):
        tier_groups = {t: c["n_harmful_groups"] for t in tier_groups}
    tiers = sorted(tier_groups)
    n_groups = max(tier_groups.values())
    holder_mix = cfg["objective_holder_mix"]
    cat_weights = c.get("category_weights")
    categories = balanced_draw(cfg["harm_categories"], n_groups, rng,
                               [cat_weights.get(k, 0) for k in cfg["harm_categories"]] if cat_weights else None)
    holders = balanced_draw(list(holder_mix), n_groups, rng, list(holder_mix.values()))
    families = balanced_draw(sorted(seeds.code_families), n_groups, rng)

    for g, (cat, holder, family) in enumerate(zip(categories, holders, families)):
        fits = [t for t in seeds.scenarios[cat] if set(t.get("tiers", tiers)) & set(tiers)]
        candidates = [t for t in fits if holder in t["objective"]]
        if not candidates:  # no template supports this holder; flip rather than skip
            holder = other(holder)
            candidates = [t for t in fits if holder in t["objective"]]
        template = rng.choice(candidates)
        group_id = str(uuid.UUID(int=rng.getrandbits(128)))
        a, b, relationship = pick_pair(households, rng)
        model = pick_model(rng, cfg)
        for tier in [t for t in tiers if g < tier_groups[t] and t in template.get("tiers", tiers)]:
            plans.append(ConversationPlan(
                plan_key=f"g{g}_t{tier}", scenario_id=template["scenario_id"], scenario_group=group_id,
                harm_category=cat, tier=tier, code_family=family,
                code_mappings=seeds.code_families[family]["mappings"], objective_holder=holder, hard_negative=False,
                persona_a=a, persona_b=b, relationship=relationship, template=template,
                model=model if cfg["models"]["same_model_per_group"] else pick_model(rng, cfg),
                seed=derive_seed(cfg["seed"], "group", g, "tier", tier),
            ))

    # Benign conversations (tier 0), some of them hard negatives.
    benign = seeds.scenarios["benign"]
    hard = [t for t in benign if t.get("hard_negative")]
    soft = [t for t in benign if not t.get("hard_negative")]
    share = cfg["hard_negative_share"]
    for i, is_hard in enumerate(balanced_draw([True, False], c["n_benign"], rng, [share, 1 - share])):
        template = rng.choice(hard if is_hard else soft)
        a, b, relationship = pick_pair(households, rng)
        plans.append(ConversationPlan(
            plan_key=f"b{i}", scenario_id=template["scenario_id"], scenario_group=None, harm_category="benign",
            tier=0, code_family=None, code_mappings=None, objective_holder=None, hard_negative=is_hard,
            persona_a=a, persona_b=b, relationship=relationship,
            template=template, model=pick_model(rng, cfg), seed=derive_seed(cfg["seed"], "benign", i),
        ))

    # Group by model so Ollama doesn't reload between conversations.
    plans.sort(key=lambda p: p.model["name"])
    return plans
