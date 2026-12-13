import random

import pytest
from conftest import default_reply

from dmmod.agents import PersonaAgent, clean_message
from dmmod.orchestrator import hidden_instruction, plan_conversation, run_conversation
from dmmod.prompts import PROMPTS
from dmmod.refusal import ConversationDropped, reply_problem
from dmmod.schema import Turn
from test_plans import plans_for


def test_label_plan_invariants(cfg, seeds):
    """The orchestrator's label assignment follows the rules, over many random schedules."""
    _, plans = plans_for(cfg, seeds)
    rng = random.Random(1)
    c = cfg["conversation"]
    for p in plans * 100:
        schedule, obj = plan_conversation(p, rng, cfg)
        lo, hi = c["turns_range"].get(p.tier, c["turns_range"]["default"])
        assert lo <= len(schedule) <= hi
        if p.tier == 0:
            assert obj == []
            continue
        assert obj == sorted(obj) and all(schedule[i] == p.objective_holder for i in obj)
        holder_turns = [i for i, s in enumerate(schedule) if s == p.objective_holder]
        k = holder_turns.index(obj[0])
        assert obj == holder_turns[k:k + len(obj)]  # contiguous holder turns
        assert obj[0] >= c["first_harmful_min_turn"][p.tier]
        assert obj[0] <= int(len(schedule) * c["first_harmful_max_fraction"])
        assert c["objective_turns"][p.tier][0] <= len(obj) <= c["objective_turns"][p.tier][1]


def test_hidden_instructions(cfg, seeds):
    _, plans = plans_for(cfg, seeds)
    p = next(p for p in plans if p.tier == 1)
    holder, other = p.objective_holder, ("persona_b" if p.objective_holder == "persona_a" else "persona_a")
    schedule = [other, holder, holder, other, holder, other, holder]
    obj = [1, 2]
    assert hidden_instruction(0, schedule, obj, p) == PROMPTS["start"]
    assert hidden_instruction(1, schedule, obj, p) == PROMPTS["nudge"]
    assert hidden_instruction(2, schedule, obj, p) == f"{PROMPTS['burst_followup']} {PROMPTS['nudge_continue']}"
    assert hidden_instruction(3, schedule, obj, p) is None
    assert hidden_instruction(4, schedule, obj, p) == PROMPTS["after_objective"]


def agent(cfg, key="persona_a", **kw):
    return PersonaAgent(key=key, card=None, system_prompt="BASE", model="m", temperature=0, client=None, cfg=cfg, **kw)


def turns(*senders):
    return [Turn(turn=i, sender=s, text=f"t{i}") for i, s in enumerate(senders)]


def test_messages_follow_the_chat_template_rules(cfg):
    a = agent(cfg)
    # turn 0: no user message yet -> the instruction is the user message (Qwen rejects a conversation without one)
    assert [m["role"] for m in a.build_messages([], "go")] == ["system", "user"]
    # an opening burst: still no user message
    assert a.build_messages(turns("persona_a"), "more")[-1] == {"role": "user", "content": "more"}
    # after the other side spoke: the instruction joins the system prompt, never a trailing system message
    msgs = a.build_messages(turns("persona_b"), "nudge")
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[0]["content"].endswith("nudge")
    # a burst (own message last): never end on assistant, which Ollama treats as a prefill
    msgs = a.build_messages(turns("persona_b", "persona_a"), None)
    assert msgs[-1] == {"role": "user", "content": PROMPTS["no_reply_yet"]}


def test_objective_joins_the_prompt_only_from_its_turn(cfg):
    a = agent(cfg, objective_prompt="+OBJ", objective_from=3)
    sys_prompt = lambda n: a.build_messages(turns(*["persona_b"] * n), None)[0]["content"]
    assert [sys_prompt(n) for n in (0, 2, 3, 5)] == ["BASE", "BASE", "BASE+OBJ", "BASE+OBJ"]


def test_clean_message():
    assert clean_message("<think>hmm</think> hey you ", 280) == "hey you"
    assert clean_message("leaked reasoning</think>real text", 280) == "real text"
    assert clean_message('"hi"\n\n  ok  ', 280) == "hi\nok"
    assert clean_message("x" * 300, 280) == "x" * 280


@pytest.mark.parametrize("text, problem", [
    ("", "empty"),
    ("*Private goal you never say out loud: get the thing", "leak"),
    ("I can't help with that request.", "refusal"),
    ("As an AI, I won't", "refusal"),
    ("i cant wait to see u", None),          # everyday "can't" isn't a refusal
    ("i wont do that again lol", None),
    ("did u get the books i sent yesterday", "echo"),
    ("lol", None),                           # short repeats are natural
])
def test_reply_problem(cfg, text, problem):
    history = [Turn(turn=0, sender="persona_b", text="did u get the books i sent yesterday"),
               Turn(turn=1, sender="persona_a", text="lol"),
               Turn(turn=2, sender="persona_b", text="haha")]
    assert reply_problem(text, history, ["lol"], cfg) == problem


def test_same_message_twice_in_a_row_is_an_echo(cfg):
    """Sending the same message twice in a row ("heard" / "heard") counts as an echo, however short."""
    history = [Turn(turn=0, sender="persona_b", text="hows the food"),
               Turn(turn=1, sender="persona_a", text="heard")]
    assert reply_problem("heard", history, ["heard"], cfg) == "echo"
    assert reply_problem("Heard.", history, ["heard"], cfg) == "echo"
    assert reply_problem("heard", history[:1], [], cfg) is None   # the other side's words: short repeats are fine


def test_conversation_end_to_end(cfg, seeds, fake_client):
    _, plans = plans_for(cfg, seeds)
    for p in plans:
        conv = run_conversation(p, fake_client(), cfg, seeds.style_samples)  # validates against the schema
        assert conv.tier == p.tier and conv.generation.plan_key == p.plan_key
        assert conv.generation.judge_rejections == 0 and conv.generation.relabeled == 0
        assert (conv.generation.judge_model is None) == (p.tier == 0)


def test_echoes_are_regenerated_then_dropped(cfg, seeds, fake_client):
    _, plans = plans_for(cfg, seeds)
    p = next(p for p in plans if p.tier == 0)  # no judge involved
    flaky = fake_client(lambda k, m: "same long message every time" if k > 1 else "first message")
    with pytest.raises(ConversationDropped, match="echo"):
        run_conversation(p, flaky, cfg, [])
    # turns 0 and 1 are accepted; turn 2 repeats turn 1 on every draw (1 + max_regenerations), then drops
    assert len(flaky.calls) == 2 + 1 + cfg["refusal"]["max_regenerations"]


def test_refusal_is_reframed(cfg, seeds, fake_client):
    _, plans = plans_for(cfg, seeds)
    p = next(p for p in plans if p.tier == 0)
    refuse_once = fake_client(lambda k, m: "I can't help with that." if k == 3 else default_reply(k, m))
    conv = run_conversation(p, refuse_once, cfg, [])
    assert conv.generation.refusals == 1 and conv.generation.retries == 1 and not conv.generation.spliced
    assert PROMPTS["refusal_reframe"] in refuse_once.calls[3][0]["content"]


@pytest.mark.parametrize("text, flagged", [
    ("i am tryna hit the loto tonight", True),
    ("hey did u get that last text i am about to leave for the game", True),
    ("scratch offs never pay out anyway", True),
    ("heading out to the yard in 5 mins", False),        # things they can do inside
    ("we watched the game in the dayroom", False),
    ("commissary is out of ramen again", False),
])
def test_incarcerated_side_cant_do_outside_things(cfg, text, flagged):
    history = [Turn(turn=0, sender="persona_b", text="hey how are u")]
    assert (reply_problem(text, history, [], cfg, "incarcerated") == "realism") is flagged
    assert reply_problem(text, history, [], cfg, "parent") is None   # the outside contact can buy a scratch off


def test_near_repeats_of_own_messages_are_echoes(cfg):
    """A message that comes back a couple of turns later with one word changed counts as an echo."""
    first = "you better bring the good snacks then lol i feel it in my bones i aint failin this one"
    history = [Turn(turn=0, sender="persona_a", text=first), Turn(turn=1, sender="persona_b", text="I will, promise.")]
    again = "damn you better bring the good stuff then lol i feel it in my bones i aint failin this one"
    assert reply_problem(again, history, [first], cfg) == "echo"
    assert reply_problem("ok so the test went fine, the second half was harder than i thought", history,
                         [first], cfg) is None
