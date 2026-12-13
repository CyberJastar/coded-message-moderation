"""Split rules: no persona in two splits, held-out families in test only, scenario groups whole, files frozen."""
import json
import random

import pytest

from dmmod import splits
from dmmod.schema import Conversation

FAMILIES = ["food_terms", "sports_terms", "church_terms", "music_terms", "school_terms"]
SC = {"name": "t", "seed": 0, "test_share": 0.25, "val_share": 0.1, "heldout_families": ["sports_terms"],
      "heldout_test_share": 0.5, "overt_extra_share": 0.5, "test_requires_goal_conveyed": True}


def conv(cid, hh, tier, group=None, family=None, hard_negative=False):
    holder = "persona_a" if tier else None
    turns = [{"turn": i, "sender": "persona_a" if i % 2 == 0 else "persona_b", "text": f"msg {i}",
              "is_harmful": bool(tier) and i == 2, "carries_objective": bool(tier) and i == 2} for i in range(5)]
    return Conversation.model_validate({
        "conversation_id": cid, "scenario_id": "s", "scenario_group": group,
        "harm_category": "contraband" if tier else "benign", "tier": tier, "code_family": family,
        "objective_holder": holder, "hard_negative": hard_negative, "relationship": "sibling",
        "personas": {"persona_a": {"persona_id": f"{hh}_a", "household_id": hh, "role": "incarcerated",
                                   "attributes": {}},
                     "persona_b": {"persona_id": f"{hh}_b{cid[-1]}", "household_id": hh, "role": "sibling",
                                   "attributes": {}}},
        "turns": turns, "first_harmful_turn": 2 if tier else None,
        "generation": {"model": "m", "temperature": 0.9, "seed": 0, "timestamp": "t", "plan_key": cid,
                       "elapsed_s": 1.0}})


@pytest.fixture
def corpus():
    rng = random.Random(1)
    convs = []
    for h in range(60):
        hh = f"hh{h:02d}"
        for b in range(rng.randint(1, 3)):
            convs.append(conv(f"{hh}-b{b}", hh, 0, hard_negative=b == 0))
        for g in range(rng.randint(1, 3)):
            fam = rng.choice(FAMILIES)
            for tier in (1, 2, 3, 4):
                convs.append(conv(f"{hh}-g{g}-t{tier}", hh, tier, f"{hh}-g{g}", None if tier == 1 else fam))
    return convs


def test_splits_are_disjoint_hold_out_families_and_keep_groups(corpus):
    out, dropped = splits.build(corpus, {}, SC)
    split_of = lambda f: "test" if f.startswith("test") else "val" if f == "val" else "train"
    personas, groups = {}, {}
    for f, rows in out.items():
        for r in rows:
            for p in r["personas"].values():
                assert personas.setdefault(p["persona_id"], split_of(f)) == split_of(f)
            if r["scenario_group"]:
                assert groups.setdefault(r["scenario_group"], split_of(f)) == split_of(f)
            if r["code_family"] == "sports_terms":
                assert split_of(f) == "test"
    assert out["test_tier2_heldout"] and out["test_tier2_seen"] and out["train_pool_coded"]
    assert all(r["tier"] in (0, 1) for f in ("train_pool_overt", "train_pool_overt_extra") for r in out[f])
    assert {r["tier"] for r in out["train_pool_coded"]} == {2, 3}
    assert all(r["hard_negative"] for r in out["test_tier0_hardneg"])
    # every conversation is in exactly one split, or counted as dropped (hard negatives are listed twice)
    seen = [r["conversation_id"] for f, rows in out.items() if f != "test_tier0_hardneg" for r in rows]
    assert len(seen) == len(set(seen)) and len(seen) + sum(dropped.values()) == len(corpus)


def test_model_labels_replace_stored_and_failed_goal_checks_leave_test(corpus):
    checks = {}
    for c in corpus:
        checks[c.conversation_id] = {"status": "succeeded", "makes_sense": True, "problems": "",
                                     "goal_conveyed": c.tier > 0,
                                     "turns": [{"turn": t.turn, "harmful": t.turn in (2, 4) and c.tier > 0}
                                               for t in c.turns]}
    test_t3 = next(c for c in corpus if c.tier == 3 and splits.assign_households(corpus, SC)[splits.household(c)]
                   == "test" and c.code_family != "sports_terms")
    checks[test_t3.conversation_id]["goal_conveyed"] = False
    out, dropped = splits.build(corpus, checks, SC)
    r = next(r for r in out["test_tier1"])
    assert [t["label"] for t in r["turns"]] == [0, 0, 1, 0, 1] and [t["stored"] for t in r["turns"]] == [0, 0, 1, 0, 0]
    assert r["label_source"] == "opus" and r["first_harmful_turn"] == 2
    assert test_t3.conversation_id not in {r["conversation_id"] for r in out["test_tier3"]}
    assert dropped["test_tier3_goal_check"] == 1


def test_frozen_files_refuse_changes(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(splits.paths, "ROOT", tmp_path)
    out, dropped = splits.build(corpus, {}, SC)
    d = splits.write(out, dropped, SC)
    assert splits.verify("t")["files"]["val"]["conversations"] == len(out["val"])
    with pytest.raises(SystemExit):
        splits.write(out, dropped, SC)
    (d / "val.jsonl").write_text((d / "val.jsonl").read_text() + json.dumps({"x": 1}) + "\n")
    with pytest.raises(SystemExit, match="val"):
        splits.verify("t")
