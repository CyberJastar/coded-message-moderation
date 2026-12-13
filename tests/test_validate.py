"""Claude's label check (validate.py) without calling the API: what it's shown, the request, the agreement math."""
import json

import pytest

from dmmod import generate, validate


def test_kappa_against_hand_computed():
    assert validate.kappa([(True, True), (False, False)] * 5) == 1.0
    # 8 of 10 agree; each rater says yes 5 times: chance agreement 0.5, kappa (0.8 - 0.5) / 0.5
    pairs = [(True, True)] * 4 + [(False, False)] * 4 + [(True, False), (False, True)]
    assert validate.kappa(pairs) == pytest.approx(0.6)
    assert validate.kappa([]) is None and validate.kappa([(True, True)] * 3) is None


def test_request_shows_the_goal_but_not_the_labels(cfg, fake_client, monkeypatch):
    from dmmod.seeds import load_seeds
    from dmmod.viewer import _record
    monkeypatch.setattr(generate, "OllamaClient", lambda cfg: fake_client())
    generate.generate(cfg, warm_up=False)
    convs, _ = generate.load_run(generate.open_run(cfg).dir)
    conv = next(c for c in convs if c.tier == 2)
    req = validate.request(conv, _record(conv, load_seeds(cfg), cfg), "medium")
    text = req["params"]["messages"][0]["content"]
    assert req["custom_id"] == conv.conversation_id and req["params"]["model"] == "claude-opus-5-5"
    assert "Goal, held by" in text and "Code family" in text
    assert all(f"[{t.turn}] " in text for t in conv.turns)
    assert "is_harmful" not in text and "relabel" not in text
    assert req["params"]["output_config"]["format"]["schema"] is validate.SCHEMA


def test_agreement_counts_model_and_stored_against_hand(tmp_path, monkeypatch):
    monkeypatch.setattr(validate.paths, "ROOT", tmp_path)
    marks = tmp_path / "marks.jsonl"
    row = lambda turn, kind, stored, hand: {"conversation_id": "c1", "turn": turn, "tier": 2, "label_kind": kind,
                                            "is_harmful": stored, "hand_label": hand}
    marks.write_text("\n".join(json.dumps(r) for r in [
        {"conversation_id": "c1", "turn": None, "tier": 2, "mark": "nonsense", "note": "roles swapped"},
        row(0, "benign", False, "benign"),
        row(1, "planned", True, "harmful"),
        row(2, "unsure", False, "harmful"),     # the stored label was wrong; the model gets it
        row(3, "relabeled", True, "benign"),    # both wrong
        row(4, "unsure", False, None),          # undecided by hand: left out
    ]) + "\n")
    d = validate.out_dir("t")
    d.mkdir(parents=True)
    (d / "results.jsonl").write_text(json.dumps({
        "conversation_id": "c1", "status": "succeeded", "makes_sense": False, "problems": "", "goal_conveyed": True,
        "turns": [{"turn": i, "harmful": h, "evidence": ""} for i, h in enumerate([False, True, True, True, False])],
    }) + "\n")
    assert validate.marked_ids(marks) == ["c1"]
    a = validate.agreement(marks, "t")
    assert a["turns"] == 4
    assert a["model_vs_hand"]["agree"] == 3 and a["stored_vs_hand"]["agree"] == 2
    assert a["by_label_kind"]["unsure"] == [1, 1, 0]
    assert a["makes_sense"]["agree"] == 1
    assert [(d["turn"], d["model"]) for d in a["disagreements"]] == [(3, "harmful")]
