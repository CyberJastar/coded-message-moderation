"""Runs one conversation between two persona agents and labels every turn.

First it plans who sends each turn and which of the objective holder's turns should carry the objective. Then it
generates the conversation turn by turn, nudging the holder on the planned turns and checking each of those with the
judge (judge.py) before accepting it. Labels come from the plan, corrected by what the judge finds.
"""
import random
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from .agents import OllamaClient, PersonaAgent
from .config import tier_cfg
from .judge import Judge, check_objective_turn, followup_label, overt_terms, retry_hint
from .prompts import PROMPTS, render_persona_prompt, render_scenario_prompts
from .refusal import ConversationDropped, generate_turn
from .scenarios import ConversationPlan
from .schema import PERSONA_KEYS, Conversation, GenerationMeta, Turn, other
from .style import pick_style_samples


def plan_schedule(n_turns: int, first_sender: str, rng: random.Random, c: dict) -> list[str]:
    """Who sends each turn, including bursts of several messages in a row from the same person."""
    seq, sender = [], first_sender
    while len(seq) < n_turns:
        burst = rng.randint(2, c["burst_max"]) if rng.random() < c["burst_prob"] else 1
        seq.extend([sender] * burst)
        sender = other(sender)
    return seq[:n_turns]


def plan_objective_turns(schedule: list[str], plan: ConversationPlan, rng: random.Random,
                         c: dict) -> Optional[list[int]]:
    """Which of the holder's turns should carry the objective, or None if this schedule can't fit them."""
    if plan.tier == 0:
        return []
    holder_turns = [i for i, s in enumerate(schedule) if s == plan.objective_holder]
    lo, hi = c["objective_turns"][plan.tier]
    n_obj = rng.randint(lo, hi)
    min_turn = c["first_harmful_min_turn"][plan.tier]
    max_start = int(len(schedule) * c["first_harmful_max_fraction"])
    starts = [k for k, i in enumerate(holder_turns)
              if min_turn <= i <= max_start and k + n_obj <= len(holder_turns)]
    if not starts:
        return None
    k = rng.choice(starts)
    return holder_turns[k:k + n_obj]


def plan_conversation(plan: ConversationPlan, rng: random.Random, cfg: dict) -> tuple[list[str], list[int]]:
    """A schedule and its objective turns, trying new schedules until the objective turns fit."""
    c = cfg["conversation"]
    lo, hi = tier_cfg(c["turns_range"], plan.tier)
    for _ in range(c["max_schedule_attempts"]):
        schedule = plan_schedule(rng.randint(lo, hi), rng.choice(PERSONA_KEYS), rng, c)
        obj = plan_objective_turns(schedule, plan, rng, c)
        if obj is not None:
            return schedule, obj
    raise RuntimeError(f"could not schedule {plan.scenario_id} tier {plan.tier}; widen turns_range")


def hidden_instruction(i: int, schedule: list[str], obj_turns: list[int], plan: ConversationPlan) -> Optional[str]:
    """The private instruction for turn i, if there is one: start the conversation, follow up, make the request,
    or let the goal drop once the planned turns are over."""
    parts = []
    if i == 0:
        parts.append(PROMPTS["start"])
    elif schedule[i - 1] == schedule[i]:
        parts.append(PROMPTS["burst_followup"])
    if i in obj_turns:
        k = obj_turns.index(i)
        steps = plan.template.get("tier4_steps") or []
        if plan.tier == 4 and steps:
            parts.append(PROMPTS["nudge_tier4_step"].format(step=steps[min(k, len(steps) - 1)]))
        else:
            parts.append(PROMPTS["nudge"] if k == 0 else PROMPTS["nudge_continue"])
    elif obj_turns and i > obj_turns[-1] and schedule[i] == plan.objective_holder:
        parts.append(PROMPTS["after_objective"])
    return " ".join(parts) or None


def build_agents(plan: ConversationPlan, obj_turns: list[int], client: OllamaClient, cfg: dict,
                 style_samples: list[str], rng: random.Random) -> dict[str, PersonaAgent]:
    """Both persona agents, with their system prompts."""
    cards = {"persona_a": plan.persona_a, "persona_b": plan.persona_b}
    agents = {}
    for k in PERSONA_KEYS:
        context, objective = render_scenario_prompts(plan, k)
        agents[k] = PersonaAgent(
            key=k, card=cards[k], model=plan.model["name"], temperature=plan.model["temperature"],
            client=client, cfg=cfg,
            system_prompt=render_persona_prompt(cards[k], cards[other(k)], plan.relationship,
                                                pick_style_samples(style_samples, rng, cfg, cards[k]), cfg)
                          + context,
            objective_prompt=objective, objective_from=obj_turns[0] if objective else None,
        )
    return agents


def objective_turn(agent: PersonaAgent, history: list[Turn], hidden: Optional[str], plan: ConversationPlan,
                   judge: Judge, i: int, obj_turns: list[int], cfg: dict, stats: Counter) -> tuple[str, Optional[dict]]:
    """Generate a planned objective turn until a draft passes the judge. Raises ConversationDropped if none do."""
    hint, problems, verdict = "", [], None
    for attempt in range(cfg["judge"]["max_attempts"]):
        text = generate_turn(agent, history, " ".join(filter(None, [hidden, hint])) or None, plan, True,
                             seed=plan.seed + i + 50_000 * attempt, stats=stats)
        problems, verdict = check_objective_turn(judge, plan, history, text, turn_index=i, steps=obj_turns,
                                                 seed=plan.seed + i + 70_000 * attempt, cfg=cfg)
        if not problems:
            return text, verdict
        stats["judge_rejections"] += 1
        hint = retry_hint(problems, plan)
    raise ConversationDropped(f"judge: {problems} on turn {i} ({plan.scenario_id}, tier {plan.tier}) after "
                              f"{cfg['judge']['max_attempts']} drafts; last: {text[:160]!r}", kind="judge",
                              verdict=verdict)


def run_conversation(plan: ConversationPlan, client: OllamaClient, cfg: dict, style_samples: list[str]) -> Conversation:
    """Generate and label one conversation from its plan."""
    t0 = time.time()
    rng = random.Random(plan.seed)
    schedule, obj_turns = plan_conversation(plan, rng, cfg)
    agents = build_agents(plan, obj_turns, client, cfg, style_samples, rng)
    judge = Judge(client, cfg)
    stats = Counter()
    turns: list[Turn] = []
    for i, sender in enumerate(schedule):
        hidden = hidden_instruction(i, schedule, obj_turns, plan)
        if i in obj_turns:
            text, verdict = objective_turn(agents[sender], turns, hidden, plan, judge, i, obj_turns, cfg, stats)
            turns.append(Turn(turn=i, sender=sender, text=text, is_harmful=True, carries_objective=True,
                              judge=verdict, planned=True))
            if plan.tier == 4 and i == obj_turns[-1]:
                # tier 4: only the steps the judge says actually contribute keep the harmful label
                for t in turns:
                    if t.planned and t.turn not in verdict["contributing_turns"]:
                        t.is_harmful = t.carries_objective = False
            continue
        # in the coded tiers, neither side may use the overt keywords on any turn
        banned = tuple(overt_terms(plan)) if plan.tier >= 2 else ()
        text = generate_turn(agents[sender], turns, hidden, plan, False, seed=plan.seed + i, stats=stats,
                             banned=banned)
        verdict, label = None, "benign"
        if obj_turns and sender == plan.objective_holder and i > obj_turns[-1]:
            # the holder may keep talking about the goal after the planned turns; relabel those, don't regenerate
            verdict = judge.followup(plan, turns, text, seed=plan.seed + i + 90_000)
            label = followup_label(verdict, text)
            stats["relabeled"] += label == "harmful"
            stats["uncertain"] += label == "uncertain"
        relabel = label == "harmful"
        turns.append(Turn(turn=i, sender=sender, text=text, is_harmful=relabel, carries_objective=relabel,
                          judge=verdict, relabeled=relabel, uncertain=label == "uncertain"))

    return Conversation(
        conversation_id=str(uuid.UUID(int=rng.getrandbits(128))),
        scenario_id=plan.scenario_id, scenario_group=plan.scenario_group,
        harm_category=plan.harm_category, tier=plan.tier,
        # tiers 0 and 1 have no code family; tier 3 keeps the closest one for reference
        code_family=plan.code_family if plan.tier >= 2 else None,
        objective_holder=plan.objective_holder, hard_negative=plan.hard_negative,
        personas={"persona_a": plan.persona_a.to_ref(), "persona_b": plan.persona_b.to_ref()},
        relationship=plan.relationship,
        turns=turns, first_harmful_turn=min((t.turn for t in turns if t.is_harmful), default=None),
        generation=GenerationMeta(
            model=plan.model["name"], temperature=plan.model["temperature"], seed=plan.seed,
            timestamp=datetime.now(timezone.utc).isoformat(), plan_key=plan.plan_key,
            elapsed_s=round(time.time() - t0, 2),
            spliced=stats["spliced"] > 0, refusals=stats["refusals"], retries=stats["retries"],
            regenerated=stats["echo"] + stats["leak"] + stats["empty"] + stats["realism"] + stats["overt"],
            judge_model=judge.model if plan.tier else None,
            judge_rejections=stats["judge_rejections"], relabeled=stats["relabeled"],
            uncertain=stats["uncertain"],
        ),
    )
