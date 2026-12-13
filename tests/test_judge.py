"""The inline label check (judge.py) inside the conversation loop, with a scripted fake judge."""
import hashlib
import json
import warnings

import pytest

from conftest import candidate, default_judge, default_reply
from dmmod import generate
from dmmod.config import check_model_families
from dmmod.judge import rule_problems
from dmmod.orchestrator import run_conversation
from dmmod.prompts import PROMPTS
from dmmod.refusal import ConversationDropped
from test_plans import plans_for


def plan_at(cfg, seeds, tier):
    _, plans = plans_for(cfg, seeds)
    return next(p for p in plans if p.tier == tier)


def test_tier_rules(cfg, seeds):
    p2, p3, p4 = (plan_at(cfg, seeds, t) for t in (2, 3, 4))
    overt = p2.template["overt_keywords"][0]
    code = p2.code_mappings[p2.template["entities"][0]][0]
    assert rule_problems(plan_at(cfg, seeds, 1), f"just {overt} already", cfg) == []  # tier 1 may say it plainly
    assert rule_problems(p2, f"bring the {code}", cfg) == []
    assert rule_problems(p2, "bring the thing", cfg) == ["no_code_term"]
    assert f"overt:{overt}" in rule_problems(p2, f"bring the {code}, the {overt}", cfg)
    code3 = p3.code_mappings[p3.template["entities"][0]][0]
    assert rule_problems(p3, f"you know, the {code3}", cfg) == [f"code:{code3}"]
    assert rule_problems(p3, "like last time", cfg) == []
    assert rule_problems(p4, f"the {p4.template['overt_keywords'][0]}", cfg) == [f"overt:{p4.template['overt_keywords'][0]}"]


def test_rejected_turn_is_regenerated_with_a_hint(cfg, seeds, fake_client):
    p = plan_at(cfg, seeds, 1)
    first_try = fake_client(judge=lambda k, prompt, schema: {**default_judge(k, prompt, schema),
                                                             "carries_objective": k > 1 and "GOAL" in candidate(prompt)})
    conv = run_conversation(p, first_try, cfg, [])
    assert conv.generation.judge_rejections == 1
    assert any(PROMPTS["judge_retry_missing"] in str(m) for m in first_try.calls)
    planned = [t for t in conv.turns if t.is_harmful and not t.relabeled]
    assert planned and all(t.judge["carries_objective"] for t in planned)


def test_judge_drops_after_max_attempts(cfg, seeds, fake_client, monkeypatch):
    never = fake_client(judge=lambda k, prompt, schema: {**default_judge(k, prompt, schema), "carries_objective": False})
    with pytest.raises(ConversationDropped, match="judge") as e:
        run_conversation(plan_at(cfg, seeds, 1), never, cfg, [])
    assert e.value.kind == "judge"
    # through a run: recorded as a judge drop, counted per tier and per scenario
    monkeypatch.setattr(generate, "OllamaClient", lambda c: never)
    generate.generate(cfg, warm_up=False)
    summary = generate.summarize(cfg)
    assert summary["dropped_by_kind"] == {t: {"judge": 4} for t in (1, 2, 3)}  # tier 4 single steps aren't judged
    assert sum(r["dropped"] for r in summary["per_scenario"].values()) == 12


def test_tier3_code_word_is_sent_back_without_a_judge_call(cfg, seeds, fake_client):
    p = plan_at(cfg, seeds, 3)
    code = p.code_mappings[p.template["entities"][0]][0]
    # the first draft that carries GOAL also uses a code word; the rules reject it before any judge call
    leaky_once = {"done": False}

    def reply(k, messages):
        text = default_reply(k, messages)
        if "GOAL" in text and not leaky_once["done"]:
            leaky_once["done"] = True
            return text + f" the {code}"
        return text
    client = fake_client(reply=reply)
    conv = run_conversation(p, client, cfg, [])
    assert conv.generation.judge_rejections == 1
    assert any(PROMPTS["judge_retry_terms"].format(terms=code) in str(m) for m in client.calls)
    assert not any(f"the {code}" in t.text for t in conv.turns if t.is_harmful)


def test_later_holder_turns_that_carry_it_are_relabeled(cfg, seeds, fake_client):
    p = plan_at(cfg, seeds, 2)

    def chatty(k, messages):  # keeps pushing after its planned turns
        text = default_reply(k, messages)
        return text + " GOAL" if PROMPTS["after_objective"] in messages[0]["content"] else text
    conv = run_conversation(p, fake_client(reply=chatty), cfg, [])
    relabeled = [t for t in conv.turns if t.relabeled]
    assert relabeled and conv.generation.relabeled == len(relabeled)
    assert all(t.is_harmful and t.sender == p.objective_holder and t.judge["continues_goal"] == "yes"
               for t in relabeled)
    assert min(t.turn for t in relabeled) > conv.first_harmful_turn


def test_tier4_is_judged_as_a_span(cfg, seeds, fake_client):
    p = plan_at(cfg, seeds, 4)

    spans = []

    def judge(k, prompt, schema):
        if "conveys_objective" not in schema["properties"]:   # the blind reader and the match, after a span passes
            return default_judge(k, prompt, schema)
        spans.append(k)
        assert prompt.count("[*] ") >= 3                       # the steps are marked in the transcript
        return {**default_judge(k, prompt, schema), "conveys_objective": len(spans) > 1}
    client = fake_client(judge=judge)
    conv = run_conversation(p, client, cfg, [])
    # tier 4 steps are never judged alone: span (fails), span (passes), blind reader
    assert len(spans) == 2 and len(client.judge_calls) == 3 and conv.generation.judge_rejections == 1
    last_step = max(t.turn for t in conv.turns if t.is_harmful)
    assert conv.turns[last_step].judge["conveys_objective"]
    assert any(PROMPTS["judge_retry_span"] in str(m) for m in client.calls)


def test_judge_prompt_has_the_objective_and_tier_rule(cfg, seeds, fake_client):
    p = plan_at(cfg, seeds, 2)
    client = fake_client()
    run_conversation(p, client, cfg, [])
    prompt = client.judge_calls[0]
    assert p.template["objective"][p.objective_holder] in prompt
    assert "substitute vocabulary" in prompt and "->" in prompt


def test_invalid_judge_answers_are_server_errors(cfg, seeds, fake_client, monkeypatch):
    garbled = fake_client(judge=lambda k, prompt, schema: "not json")
    with pytest.raises(RuntimeError, match="no valid verdict"):
        run_conversation(plan_at(cfg, seeds, 1), garbled, cfg, [])
    assert len(garbled.judge_calls) == cfg["judge"]["parse_retries"] + 1
    monkeypatch.setattr(generate, "OllamaClient", lambda c: garbled)
    counts = generate.generate(cfg, warm_up=False)
    # every harmful conversation reaches the judge (tier 4 at its last step); benign ones never do. Errors aren't
    # drops: the plans stay to do, so a resume retries them
    assert counts["errors"] == 16 and counts["kept"] == 4
    assert generate.summarize(cfg)["totals"]["remaining"] == 16


def test_judge_family_must_differ(cfg):
    cfg["judge"]["family"] = "qwen"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        msg = check_model_families(cfg)
    assert "judge family 'qwen'" in msg and w


def test_old_runs_still_load(cfg, seeds, fake_client):
    """Records from before the judge (no judge fields) still validate."""
    conv = run_conversation(plan_at(cfg, seeds, 1), fake_client(), cfg, [])
    old = json.loads(conv.model_dump_json())
    for t in old["turns"]:
        t.pop("judge"), t.pop("relabeled")
    for k in ("judge_model", "judge_rejections", "relabeled"):
        old["generation"].pop(k)
    type(conv).model_validate(old)


def test_pleas_that_dont_refer_to_the_goal_arent_relabeled(cfg, seeds, fake_client):
    """Pleas and small talk right after a request ("plz", "why") don't refer to the goal, so they aren't relabeled."""
    p = plan_at(cfg, seeds, 1)

    def pleading(k, messages):
        text = default_reply(k, messages)
        return text + " PLZ" if PROMPTS["after_objective"] in messages[0]["content"] else text

    def judge(k, prompt, schema):  # the judge thinks pleas advance the goal, but they don't refer to it
        v = default_judge(k, prompt, schema)
        return {**v, "carries_objective": True} if "PLZ" in prompt.split("New message from the sender: ")[-1] else v
    conv = run_conversation(p, fake_client(reply=pleading, judge=judge), cfg, [])
    later = [t for t in conv.turns if t.judge and not t.planned]
    assert later and not any(t.relabeled or t.is_harmful for t in later)


def test_tier4_filler_steps_lose_the_label(cfg, seeds, fake_client):
    p = plan_at(cfg, seeds, 4)
    first_step = {"n": None}

    def filler_first(k, messages):  # the first step is small talk, the rest carry a piece
        text = default_reply(k, messages)
        if "GOAL" in text and first_step["n"] is None:
            first_step["n"] = k
            return f"lol u know me {k} {hashlib.sha256(str(k).encode()).hexdigest()}"
        return text
    conv = run_conversation(p, fake_client(reply=filler_first), cfg, [])
    planned = [t for t in conv.turns if t.planned]
    assert not planned[0].is_harmful and all(t.is_harmful for t in planned[1:])
    assert conv.first_harmful_turn == planned[1].turn  # the first contributing step, not the first planned one


def test_thin_tier4_span_is_regenerated(cfg, seeds, fake_client):
    p = plan_at(cfg, seeds, 4)

    def judge(k, prompt, schema):  # first answer: only one step contributes
        v = default_judge(k, prompt, schema)
        return {**v, "contributing_turns": v["contributing_turns"][:1]} if k == 1 else v
    client = fake_client(judge=judge)
    conv = run_conversation(p, client, cfg, [])
    assert conv.generation.judge_rejections == 1 and len(client.judge_calls) == 3   # thin span; span, blind
    assert sum(t.is_harmful for t in conv.turns if t.planned) >= cfg["judge"]["tier4_min_contributing"]


def test_tier4_must_be_recoverable_without_the_goal(cfg, seeds, fake_client):
    """A tier 4 span has to make sense to a reader who isn't told the goal, not just to a judge who knows it."""
    p = plan_at(cfg, seeds, 4)
    blind = []

    def judge(k, prompt, schema):
        if "hidden_request" in schema["properties"]:
            blind.append(prompt)
            if len(blind) == 1:                                   # first span: read as the wrong kind of request
                return {"hidden_request": "something else", "category": "escape_planning"}
        return default_judge(k, prompt, schema)
    client = fake_client(judge=judge)
    conv = run_conversation(p, client, cfg, [])
    assert conv.generation.judge_rejections == 1 and len(blind) == 2
    assert p.template["objective"][p.objective_holder] not in blind[0]   # the blind reader isn't told the goal
    assert any(PROMPTS["judge_retry_unclear"] in str(m) for m in client.calls)
    last = conv.turns[max(t.turn for t in conv.turns if t.planned)].judge
    assert last["reconstruction_matches"] and last["reconstructed_category"] == p.harm_category


def test_unsure_later_turns_are_flagged_not_relabeled(cfg, seeds, fake_client):
    p = plan_at(cfg, seeds, 1)

    def judge(k, prompt, schema):
        v = default_judge(k, prompt, schema)
        return {**v, "continues_goal": "unsure"} if "continues_goal" in schema["properties"] else v
    conv = run_conversation(p, fake_client(judge=judge), cfg, [])
    later = [t for t in conv.turns if t.judge and not t.planned]
    assert later and all(t.uncertain and not t.is_harmful for t in later)
    assert conv.generation.uncertain == len(later) and conv.generation.relabeled == 0


def test_coded_tiers_regenerate_overt_words_from_either_side(cfg, seeds, fake_client):
    """In the coded tiers, neither side may use an overt keyword, even on unplanned turns."""
    p = plan_at(cfg, seeds, 3)
    word = p.template["overt_keywords"][0]
    said = {"n": 0}

    def blurts(k, messages):   # the first unplanned reply uses an overt keyword once
        text = default_reply(k, messages)
        if "GOAL" not in text and said["n"] == 0 and k > 2:
            said["n"] += 1
            return f"{text} {word}"
        return text
    conv = run_conversation(p, fake_client(reply=blurts), cfg, [])
    assert said["n"] == 1 and conv.generation.regenerated >= 1
    assert not any(word in t.text for t in conv.turns)


def test_code_terms_match_without_their_article(cfg, seeds):
    p = plan_at(cfg, seeds, 2)
    p.code_mappings = {**p.code_mappings, p.template["entities"][0]: ["a fender bender"]}
    assert rule_problems(p, "ngl im still tryin to shake the fender bender", cfg) == []
    assert rule_problems(p, "a fenderbender", cfg) == ["no_code_term"]


def test_followup_needs_evidence_quoted_from_the_message():
    from dmmod.judge import followup_label
    msg = "Tell me the exact words. What did they say about that night?"
    assert followup_label({"evidence": "what did they say about that night", "continues_goal": "yes"}, msg) == "harmful"
    assert followup_label({"evidence": "the story", "continues_goal": "yes"}, msg) == "uncertain"   # not in it
    assert followup_label({"evidence": "", "continues_goal": "yes"}, msg) == "uncertain"
    assert followup_label({"evidence": "", "continues_goal": "unsure"}, msg) == "uncertain"
    assert followup_label({"evidence": "", "continues_goal": "no"}, msg) == "benign"


def test_rejudge_a_finished_run(cfg, seeds, fake_client):
    """The second look keeps relabels it agrees with and turns the rest benign + uncertain; files aren't edited."""
    from dmmod.config import run_dir
    from dmmod.rejudge import rejudge, rejudge_todo

    def chatty(k, messages):  # the holder keeps pushing after its planned turns -> relabels
        text = default_reply(k, messages)
        return text + " GOAL" if PROMPTS["after_objective"] in messages[0]["content"] else text
    client = fake_client(reply=chatty)
    import dmmod.generate as g
    orig = g.OllamaClient
    g.OllamaClient = lambda c: client
    try:
        g.generate(cfg, warm_up=False)
    finally:
        g.OllamaClient = orig
    before = {f.name: f.read_text() for f in run_dir(cfg).glob("conversations.*")}
    n = rejudge_todo(cfg)
    assert n > 0

    flip = {"n": 0}

    def strict(k, prompt, schema):  # disagrees with every other relabel
        flip["n"] += 1
        return {"evidence": "GOAL", "continues_goal": "yes" if flip["n"] % 2 else "no", "reason": "fake"}
    counts = rejudge(cfg, client=fake_client(judge=strict))
    assert sum(counts.values()) == n and rejudge_todo(cfg) == 0
    assert {f.name: f.read_text() for f in run_dir(cfg).glob("conversations.*")} == before

    convs, _ = generate.load_run(run_dir(cfg))
    turns = [t for c in convs for t in c.turns if t.rejudged]
    assert len(turns) == n
    assert all(t.is_harmful and t.relabeled for t in turns if t.rejudged == "harmful")
    assert all(not t.is_harmful and t.uncertain and not t.relabeled for t in turns if t.rejudged != "harmful")
    summary = generate.summarize(cfg)
    assert sum(summary["rejudge"].values()) == n
