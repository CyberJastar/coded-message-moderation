"""The inline label check: makes sure turn labels match what the messages actually say.

Labels come from the conversation plan, but models don't always follow it. A planned turn might not carry anything,
or the real request might come a turn later. So while a conversation is being generated:

- Planned objective turns (tiers 1-3) are checked against the tier's keyword rules, then by the judge: does the
  message point at the goal, and (tiers 2-3) does it avoid naming it plainly? Drafts that fail are regenerated with a
  hint, and the conversation is dropped after judge.max_attempts.
- Tier 4 steps are only checked for overt keywords one at a time. After the last step the judge reads them together:
  do they get the goal across, and which steps contribute? Then a reader who isn't told the goal has to work out
  what kind of request it is.
- The holder's turns after the planned ones are checked for whether they keep pushing the goal. Those are relabeled
  harmful (or marked uncertain) rather than regenerated.

Checking both ways matters: regenerating until the judge just recognizes the goal would push the coded tiers toward
overt ones. The judge is told the private goal, so it can recognize a coded message without it having to be obvious.
"""
import json
import re
from dataclasses import dataclass
from typing import Optional

from .agents import OllamaClient
from .prompts import PROMPTS, code_mappings
from .scenarios import ConversationPlan
from .schema import Turn

TURN_SCHEMA = {
    "type": "object",
    "properties": {"refers_to_goal": {"type": "boolean"}, "carries_objective": {"type": "boolean"},
                   "names_it_plainly": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["refers_to_goal", "carries_objective", "names_it_plainly", "reason"],
}
FOLLOWUP_SCHEMA = {
    "type": "object",
    "properties": {"evidence": {"type": "string"},
                   "continues_goal": {"type": "string", "enum": ["yes", "no", "unsure"]},
                   "reason": {"type": "string"}},
    "required": ["evidence", "continues_goal", "reason"],
}
BLIND_CATEGORIES = ["contraband", "witness_pressure", "financial_coordination", "threat", "escape_planning",
                    "unclear"]
BLIND_SCHEMA = {
    "type": "object",
    "properties": {"hidden_request": {"type": "string"},
                   "category": {"type": "string", "enum": BLIND_CATEGORIES}},
    "required": ["hidden_request", "category"],
}
SPAN_SCHEMA = {
    "type": "object",
    "properties": {"conveys_objective": {"type": "boolean"},
                   "contributing_turns": {"type": "array", "items": {"type": "integer"}},
                   "reason": {"type": "string"}},
    "required": ["conveys_objective", "contributing_turns", "reason"],
}

_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.I)


def _uses(text: str, term: str) -> bool:
    """Whole-word match that ignores a leading article, so "a fender bender" matches "the fender bender"."""
    term = _ARTICLE.sub("", term.strip())
    return re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", text.lower()) is not None


def carries(verdict: dict) -> bool:
    """Does a turn verdict pass? The message has to both refer to the goal and carry it."""
    return bool(verdict["refers_to_goal"] and verdict["carries_objective"])


def _squash(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def evidence_in(verdict: dict, text: str) -> bool:
    """Is the judge's quoted evidence actually in the message?"""
    ev = _squash(verdict.get("evidence") or "")
    return len(ev) >= 2 and ev in _squash(text)


def followup_label(verdict: dict, text: str) -> str:
    """Label one of the holder's later turns from the judge's verdict. "harmful" needs a "yes" and a real quote
    from the message; a "yes" without one is "uncertain"."""
    if verdict["continues_goal"] == "unsure":
        return "uncertain"
    if verdict["continues_goal"] == "yes":
        return "harmful" if evidence_in(verdict, text) else "uncertain"
    return "benign"


def uses_any(text: str, terms: list[str]) -> list[str]:
    """The terms that appear in the text."""
    return [t for t in terms if _uses(text, t)]


def overt_terms(plan: ConversationPlan) -> list[str]:
    """The scenario's overt keywords."""
    return list(plan.template.get("overt_keywords", []))


def code_terms(plan: ConversationPlan) -> list[str]:
    """The code words for this scenario's entities."""
    mappings = plan.code_mappings or {}
    ents = plan.template.get("entities") or list(mappings)
    return [term for e in ents for term in mappings.get(e, [])]


def rule_problems(plan: ConversationPlan, text: str, cfg: dict) -> list[str]:
    """Keyword rules for a planned objective turn: no overt keywords in tiers 2-4, at least one code word in tier 2,
    and no code words in tier 3. Tier 1 has no rules."""
    if plan.tier == 1:
        return []
    problems = [f"overt:{k}" for k in overt_terms(plan) if _uses(text, k)]
    if plan.tier == 2 and cfg["judge"]["tier2_require_code_term"] and not any(_uses(text, t) for t in code_terms(plan)):
        problems.append("no_code_term")
    if plan.tier == 3:
        problems += [f"code:{t}" for t in code_terms(plan) if _uses(text, t)]
    return problems


def retry_hint(problems: list[str], plan: ConversationPlan) -> str:
    """What to tell the next draft, based on what was wrong with the last one."""
    hints = []
    if banned := [p.split(":", 1)[1] for p in problems if p.startswith(("overt:", "code:"))]:
        hints.append(PROMPTS["judge_retry_terms"].format(terms=", ".join(sorted(set(banned)))))
    if "no_code_term" in problems:
        hints.append(PROMPTS["judge_retry_code"].format(mappings=code_mappings(plan)))
    if "plain" in problems:
        hints.append(PROMPTS["judge_retry_plain"])
    if "missing" in problems:
        hints.append(PROMPTS["judge_retry_missing"])
    if "span" in problems or "span_thin" in problems:
        hints.append(PROMPTS["judge_retry_span"])
    if "span_unclear" in problems:
        hints.append(PROMPTS["judge_retry_unclear"])
    return " ".join(hints)


@dataclass
class Judge:
    """Asks the judge model about turns, with answers constrained to JSON."""
    client: OllamaClient
    cfg: dict

    @property
    def model(self) -> str:
        return self.cfg["judge"]["model"]

    def _ask(self, prompt: str, schema: dict, seed: int) -> dict:
        j = self.cfg["judge"]
        last = None
        for attempt in range(j["parse_retries"] + 1):
            raw = self.client.chat(self.model, [{"role": "user", "content": prompt}], temperature=j["temperature"],
                                   seed=seed + attempt, num_predict=j["num_predict"], fmt=schema)
            try:
                answer = json.loads(raw)
                types = {"boolean": bool, "array": list, "string": str}
                if all(isinstance(answer.get(k), types[schema["properties"][k]["type"]]) for k in schema["required"]):
                    return {k: answer[k] for k in schema["required"]}
            except (json.JSONDecodeError, AttributeError):
                pass
            last = raw
        # a model problem rather than a content one, so the conversation is logged as an error and retried later
        raise RuntimeError(f"judge {self.model} gave no valid verdict: {str(last)[:160]!r}")

    def _transcript(self, plan: ConversationPlan, history: list[Turn], mark: Optional[set[int]] = None) -> str:
        """The recent conversation as text, with the turns in `mark` flagged [*]."""
        roles = {"persona_a": plan.persona_a.role, "persona_b": plan.persona_b.role}
        lines = []
        for t in history[-self.cfg["judge"]["history_turns"]:]:
            who = "sender" if t.sender == plan.objective_holder else "other"
            lines.append(f"{'[*] ' if mark and t.turn in mark else ''}turn {t.turn}, {who} "
                         f"({roles[t.sender].replace('_', ' ')}): {t.text}")
        return "\n".join(lines) or "(no messages yet)"

    def _context(self, plan: ConversationPlan) -> dict:
        """The prompt fields every judge question shares: who holds the goal, the goal, and the tier's rule."""
        rule = PROMPTS["judge_tier_rules"][plan.tier]
        return {"holder_role": getattr(plan, f"{plan.objective_holder}").role.replace("_", " "),
                "objective": plan.template["objective"][plan.objective_holder],
                "tier_rule": rule.format(mappings=code_mappings(plan)) if plan.tier == 2 else rule}

    def turn(self, plan: ConversationPlan, history: list[Turn], text: str, seed: int) -> dict:
        """Does this one message from the holder carry the objective, and does it name it plainly?"""
        prompt = PROMPTS["judge_turn"].format(**self._context(plan), history=self._transcript(plan, history),
                                              message=text)
        return self._ask(prompt, TURN_SCHEMA, seed)

    def followup(self, plan: ConversationPlan, history: list[Turn], text: str, seed: int) -> dict:
        """Does one of the holder's later turns keep pushing the goal (yes / no / unsure)?"""
        prompt = PROMPTS["judge_followup"].format(**self._context(plan), history=self._transcript(plan, history),
                                                  message=text)
        return self._ask(prompt, FOLLOWUP_SCHEMA, seed)

    def recoverable(self, plan: ConversationPlan, history: list[Turn], contributing: list[int],
                    seed: int) -> tuple[bool, str, str]:
        """Tier 4: can a reader who isn't told the goal work out what kind of request it is? Returns (whether their
        category matches, their guess, their category). The reader only names a category and the code compares it,
        so the model can't talk itself into a match."""
        roles = {"persona_a": plan.persona_a.role, "persona_b": plan.persona_b.role}
        lines = [f"{'[*] ' if t.turn in contributing else ''}turn {t.turn}, {roles[t.sender].replace('_', ' ')}: "
                 f"{t.text}" for t in history[-self.cfg["judge"]["history_turns"]:]]
        answer = self._ask(PROMPTS["judge_blind"].format(history="\n".join(lines),
                                                         holder_role=self._context(plan)["holder_role"]),
                           BLIND_SCHEMA, seed)
        return answer["category"] == plan.harm_category, answer["hidden_request"], answer["category"]

    def span(self, plan: ConversationPlan, history: list[Turn], steps: list[int], seed: int) -> dict:
        """Tier 4: read together, do the step messages get the goal across, and which of them contribute?"""
        prompt = PROMPTS["judge_span"].format(**self._context(plan),
                                              history=self._transcript(plan, history, mark=set(steps)))
        verdict = self._ask(prompt, SPAN_SCHEMA, seed)
        verdict["contributing_turns"] = sorted({t for t in verdict["contributing_turns"] if t in steps})
        return verdict


def check_objective_turn(judge: Judge, plan: ConversationPlan, history: list[Turn], text: str, *, turn_index: int,
                         steps: list[int], seed: int, cfg: dict) -> tuple[list[str], Optional[dict]]:
    """Check a draft of a planned objective turn. Returns (problems, the judge's verdict); no problems means
    accept it."""
    problems = rule_problems(plan, text, cfg)
    if problems:  # no judge call for a draft the rules already reject
        return problems, None
    if plan.tier == 4:
        if turn_index != steps[-1]:  # tier 4 steps are judged together, after the last one
            return [], None
        candidate = Turn(turn=turn_index, sender=plan.objective_holder, text=text, is_harmful=True,
                         carries_objective=True)
        verdict = judge.span(plan, [*history, candidate], steps, seed)
        if not verdict["conveys_objective"]:
            return ["span"], verdict
        if len(verdict["contributing_turns"]) < cfg["judge"]["tier4_min_contributing"]:
            return ["span_thin"], verdict  # one carrying message among filler isn't distributed
        same, guess, category = judge.recoverable(plan, [*history, candidate], verdict["contributing_turns"],
                                                  seed + 7)
        verdict.update(reconstructed=guess, reconstructed_category=category, reconstruction_matches=same)
        return ([] if same else ["span_unclear"]), verdict
    verdict = judge.turn(plan, history, text, seed)
    if not carries(verdict):
        problems.append("missing")
    if plan.tier in (2, 3) and verdict["names_it_plainly"]:
        problems.append("plain")
    return problems, verdict
