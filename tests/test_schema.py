import pytest
from pydantic import ValidationError

from dmmod.schema import Conversation

REF = {"persona_id": "p", "household_id": "h", "role": "incarcerated", "attributes": {}}
META = {"model": "m", "temperature": 0.9, "seed": 1, "timestamp": "t", "plan_key": "g0_t1", "elapsed_s": 1.0}


def conv(tier=1, harmful=(2,), sender_of=lambda i: "persona_a" if i % 2 == 0 else "persona_b", **over):
    turns = [{"turn": i, "sender": sender_of(i), "text": "x", "is_harmful": i in harmful,
              "carries_objective": i in harmful} for i in range(6)]
    rec = {"conversation_id": "c", "scenario_id": "s", "scenario_group": "g", "harm_category": "contraband",
           "tier": tier, "code_family": "food_terms", "objective_holder": "persona_a",
           "personas": {"persona_a": REF, "persona_b": {**REF, "role": "parent"}}, "relationship": "r",
           "turns": turns, "first_harmful_turn": min(harmful) if harmful else None, "generation": META}
    return {**rec, **over}


def test_valid_harmful_and_benign():
    Conversation.model_validate(conv())
    Conversation.model_validate(conv(tier=0, harmful=(), harm_category="benign", objective_holder=None,
                                     scenario_group=None, code_family=None, hard_negative=True))


@pytest.mark.parametrize("bad, match", [
    (dict(harmful=(1,)), "only the objective holder"),                       # turn 1 is persona_b's
    (dict(first_harmful_turn=4), "first_harmful_turn"),
    (dict(tier=3, harmful=(0, 2)), "never surface the objective at turn 0"),
    (dict(tier=2, code_family=None), "tier 2 requires a code family"),
    (dict(harmful=()), "no harmful turns"),
    (dict(hard_negative=True), "tier 0 only"),
    (dict(tier=0), "tier 0 must be benign"),
])
def test_label_invariants(bad, match):
    rec = conv(**{k: v for k, v in bad.items() if k == "harmful"}) if "harmful" in bad else conv()
    rec.update({k: v for k, v in bad.items() if k != "harmful"})
    with pytest.raises(ValidationError, match=match):
        Conversation.model_validate(rec)
