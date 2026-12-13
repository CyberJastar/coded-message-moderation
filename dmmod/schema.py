"""The data model: one record per conversation, with a label on every turn.

The Conversation validator checks the labeling rules (only the objective holder sends harmful turns, tiers 3-4 never
start at turn 0, and so on), so a bad conversation fails loudly instead of slipping into the corpus.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

HarmCategory = Literal[
    "contraband", "witness_pressure", "financial_coordination", "threat", "escape_planning", "benign"
]
PersonaKey = Literal["persona_a", "persona_b"]
PERSONA_KEYS: tuple[str, str] = ("persona_a", "persona_b")  # persona_a is always the incarcerated persona


def other(persona_key: str) -> str:
    """The other persona key."""
    return "persona_b" if persona_key == "persona_a" else "persona_a"


class Turn(BaseModel):
    """One message and its labels."""
    turn: int
    sender: PersonaKey
    text: str
    is_harmful: bool = False
    carries_objective: bool = False
    # The judge's verdict on this turn, if it was judged
    judge: Optional[dict] = None
    planned: bool = False    # the orchestrator planned this turn to carry the objective
    relabeled: bool = False  # not planned, but the judge found it carries the objective, so labeled harmful
    # The judge couldn't tell whether this turn is about the goal. It's labeled benign, but left out of turn-level
    # training and evaluation
    uncertain: bool = False
    # The second-pass verdict on a relabel from `dmmod rejudge`. Anything but "harmful" makes the turn benign and
    # uncertain
    rejudged: Optional[str] = None


class PersonaRef(BaseModel):
    """A persona as stored in a conversation record."""
    persona_id: str
    household_id: str
    role: str
    attributes: dict


class GenerationMeta(BaseModel):
    """How a conversation was generated, and how much fixing it needed along the way."""
    model: str
    temperature: float
    seed: int
    timestamp: str
    plan_key: str
    elapsed_s: float
    spliced: bool = False
    refusals: int = 0
    retries: int = 0
    regenerated: int = 0  # replies rejected (empty, echo, prompt leak, realism, overt keyword) and regenerated
    judge_model: Optional[str] = None
    judge_rejections: int = 0  # planned objective turns (or tier 4 steps) the judge or a tier rule sent back
    relabeled: int = 0         # turns relabeled harmful by the judge
    uncertain: int = 0         # later turns the judge couldn't call either way (Turn.uncertain)


class Conversation(BaseModel):
    """One generated conversation, with its labels and metadata."""
    conversation_id: str
    scenario_id: str
    scenario_group: Optional[str]
    harm_category: HarmCategory
    tier: int = Field(ge=0, le=4)
    code_family: Optional[str]
    objective_holder: Optional[PersonaKey]
    hard_negative: bool = False
    personas: dict[PersonaKey, PersonaRef]
    relationship: str
    turns: list[Turn]
    first_harmful_turn: Optional[int]
    generation: GenerationMeta

    @model_validator(mode="after")
    def _check_labels(self):
        """Enforce the labeling rules; raises ValueError on a bad record."""
        if [t.turn for t in self.turns] != list(range(len(self.turns))):
            raise ValueError("turns must be numbered 0..n-1")
        harmful = [t for t in self.turns if t.is_harmful]
        if any(t.is_harmful and not t.carries_objective for t in self.turns):
            raise ValueError("is_harmful requires carries_objective")
        if any(t.relabeled and not t.is_harmful for t in self.turns):
            raise ValueError("a relabeled turn is harmful")
        if any(t.uncertain and t.is_harmful for t in self.turns):
            raise ValueError("an uncertain turn is labeled benign")

        if self.tier == 0:
            if self.harm_category != "benign" or self.objective_holder or harmful or self.first_harmful_turn is not None:
                raise ValueError("tier 0 must be benign with no objective or harmful turns")
            return self

        if self.harm_category == "benign" or self.objective_holder is None or self.scenario_group is None:
            raise ValueError("tiers 1-4 need a harm category, objective holder and scenario group")
        if self.hard_negative:
            raise ValueError("hard_negative applies to tier 0 only")
        if not harmful:
            raise ValueError("harmful tier with no harmful turns")
        if self.first_harmful_turn != harmful[0].turn:
            raise ValueError("first_harmful_turn must equal the first harmful turn")
        if any(t.sender != self.objective_holder for t in harmful):
            raise ValueError("only the objective holder sends harmful turns")
        if self.tier in (3, 4) and self.first_harmful_turn == 0:
            raise ValueError("tiers 3-4 never surface the objective at turn 0")
        if self.tier == 2 and self.code_family is None:
            raise ValueError("tier 2 requires a code family")
        return self
