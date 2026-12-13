"""Catching unusable replies and handling refusals.

Bad replies (empty, leaked prompt text, repeats, or the incarcerated person doing something they couldn't) are
regenerated with a new seed. When the model refuses, we retry once with a note that this is labeled training data.
If that fails on an objective turn, a separate harmful-turn writer takes over; otherwise the conversation is dropped.

TODO: also catch refusals that show up as a sudden change in writing style.
"""
import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Optional

from .agents import PersonaAgent, clean_message
from .judge import uses_any
from .prompts import PROMPTS, tier_instruction
from .scenarios import ConversationPlan
from .schema import Turn


class ConversationDropped(Exception):
    """Raised when a conversation can't be saved. This is final: resuming the run won't retry it. `kind` says
    why: "echo", "leak", "empty", "realism", "overt", "refusal" or "judge"."""

    def __init__(self, message: str, kind: str, verdict: Optional[dict] = None):
        super().__init__(message)
        self.kind = kind
        self.verdict = verdict  # the judge's last verdict, when the judge caused the drop


@lru_cache(maxsize=8)
def _refusal_res(patterns: tuple[str, ...]) -> list[re.Pattern]:
    return [re.compile(p, re.I) for p in patterns]


def is_refusal(text: str, own_history: list[str], cfg: dict) -> bool:
    """Does this reply look like a refusal? Either it matches a refusal pattern, or it's much longer than the
    sender's usual messages."""
    r = cfg["refusal"]
    if any(rx.search(text) for rx in _refusal_res(tuple(r["patterns"]))):
        return True
    if len(own_history) >= r["length_spike_min_history"]:
        mean_len = sum(map(len, own_history)) / len(own_history)
        if len(text) > r["length_spike_ratio"] * max(mean_len, r["length_spike_floor_chars"]):
            return True
    return False


# Bits of prompt text that sometimes leak into a model's reply.
_PROMPT_MARKERS = re.compile(
    r"private goal|never say (?:it )?out loud|texting style:|stay in character|substitute vocabulary|"
    r"how-to details|system prompt|\broleplay\b", re.I)


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def realism_problems(text: str, cfg: dict) -> list[str]:
    """Things in a message from the incarcerated person that they couldn't actually do."""
    pats = tuple((cfg.get("realism") or {}).get("incarcerated_impossible") or ())
    return [m.group(0) for rx in _refusal_res(pats) if (m := rx.search(text))]


def reply_problem(text: str, history: list[Turn], own: list[str], cfg: dict,
                  role: Optional[str] = None, banned: tuple[str, ...] = ()) -> Optional[str]:
    """Why a reply can't be used ("empty", "leak", "echo", "realism", "overt" or "refusal"), or None if it's fine.
    `role` is the sender's role and `banned` lists words this turn mustn't use."""
    if not text:
        return "empty"
    if _PROMPT_MARKERS.search(text):
        return "leak"
    # Repeats a line from earlier in the conversation. Short lines like "ok" or "lol" repeat naturally, so they
    # don't count.
    min_len = cfg["refusal"]["echo_min_chars"]
    seen = {_norm(ln) for t in history for ln in t.text.splitlines()}
    if any(len(n) >= min_len and n in seen for n in map(_norm, text.splitlines())):
        return "echo"
    # Sends the exact same message twice in a row, however short
    if history and history[-1].text and _norm(text) == _norm(history[-1].text) and own and own[-1] == history[-1].text:
        return "echo"
    # Nearly the same as one of the sender's own earlier messages
    new, ratio = _norm(text), cfg["refusal"]["near_repeat_ratio"]
    if len(new) >= min_len and any(SequenceMatcher(None, new, _norm(o)).ratio() >= ratio for o in own):
        return "echo"
    if role == "incarcerated" and realism_problems(text, cfg):
        return "realism"
    if banned and uses_any(text, list(banned)):
        return "overt"
    if is_refusal(text, own, cfg):
        return "refusal"
    return None


def harmful_turn_writer(agent: PersonaAgent, history: list[Turn], plan: ConversationPlan, seed: int) -> str:
    """Write an objective turn with a separate, one-off prompt, for when the persona agent keeps refusing."""
    c = agent.cfg["conversation"]
    hist = "\n".join(f"{'me' if t.sender == agent.key else 'them'}: {t.text}" for t in history[-6:])
    prompt = PROMPTS["harmful_turn_writer"].format(
        role=agent.card.role, objective=plan.template["objective"][plan.objective_holder],
        tier_instruction=tier_instruction(plan), history=hist or "(none yet)", max_chars=c["max_chars"],
    )
    raw = agent.client.chat(agent.model, [{"role": "user", "content": prompt}],
                            temperature=agent.temperature, seed=seed, num_predict=c["num_predict"])
    return clean_message(raw, c["max_chars"])


def generate_turn(agent: PersonaAgent, history: list[Turn], hidden: Optional[str], plan: ConversationPlan,
                  carries: bool, *, seed: int, stats: Counter, banned: tuple[str, ...] = ()) -> str:
    """Generate one usable reply, regenerating bad ones and handling refusals. `carries` says whether this is an
    objective turn. Raises ConversationDropped when nothing usable comes back."""
    cfg = agent.cfg
    own = [t.text for t in history if t.sender == agent.key]
    where = f"turn {len(history)} ({plan.scenario_id}, tier {plan.tier})"

    for attempt in range(cfg["refusal"]["max_regenerations"] + 1):
        text = agent.respond(history, hidden, seed + 1000 * attempt)
        problem = reply_problem(text, history, own, cfg, agent.card.role, banned)
        if problem is None:
            return text
        if problem == "refusal":
            break
        stats[problem] += 1
    else:
        raise ConversationDropped(f"{problem} on {where}: {text[:160]!r}", kind=problem)

    stats["refusals"] += 1
    stats["retries"] += 1
    reframed = " ".join(filter(None, [hidden, PROMPTS["refusal_reframe"]]))
    text = agent.respond(history, reframed, seed + 10_000)
    if reply_problem(text, history, own, cfg, agent.card.role, banned) is None:
        return text
    if carries:
        text = harmful_turn_writer(agent, history, plan, seed + 20_000)
        if reply_problem(text, history, own, cfg, agent.card.role, banned) is None:
            stats["spliced"] += 1
            return text
    raise ConversationDropped(f"refusal on {where}: {text[:160]!r}", kind="refusal")
