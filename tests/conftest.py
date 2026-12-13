import hashlib
import itertools
import json
import re
import threading

import pytest

from dmmod.config import load_config
from dmmod.prompts import PROMPTS
from dmmod.seeds import load_seeds


@pytest.fixture
def cfg(tmp_path):
    """The pilot config, writing runs under a temporary folder."""
    c = load_config("configs/generation.yaml")
    c["paths"]["raw_dir"] = str(tmp_path / "raw")
    c["run_name"] = "test"
    return c


@pytest.fixture
def seeds(cfg):
    return load_seeds(cfg)


NUDGES = (PROMPTS["nudge"], PROMPTS["nudge_continue"], PROMPTS["nudge_tier4_step"].split("{")[0])


def nudged(messages) -> bool:
    """Was this generator call told to carry the objective? (the hidden instruction is in the system prompt, or the
    last user message on turn 0)"""
    return any(n in messages[0]["content"] or n in messages[-1]["content"] for n in NUDGES)


def _categories() -> dict[str, str]:
    """objective text -> its harm category, from the seed scenarios."""
    import yaml
    scen = yaml.safe_load(open("data/seeds/scenarios.yaml"))
    return {o: cat for cat, ts in scen.items() if cat != "benign" for t in ts for o in t["objective"].values()}


CATEGORIES = _categories()
CAT_NAMES = sorted(set(CATEGORIES.values()))


def default_reply(k, messages):
    """Different messages each call (the near-repeat check rejects similar ones); on an objective turn they carry
    "GOAL", a CATn token for the scenario's harm category (so the fake blind reader can name it) and, at tier 2, the
    first code term."""
    text = f"message {k} {hashlib.sha256(str(k).encode()).hexdigest()}"
    if nudged(messages):
        code = re.search(r"the way you two always do: \w+ -> ([^,;\n]+)", messages[0]["content"])
        cat = next((c for o, c in CATEGORIES.items() if o in messages[0]["content"]), None)
        text += " GOAL" + (f" CAT{CAT_NAMES.index(cat)}" if cat else "") + (f" {code.group(1)}" if code else "")
    return text


def candidate(prompt: str) -> str:
    """The message a judge_turn prompt asks about."""
    return prompt.split("New message from the sender: ", 1)[1].split("\n\n", 1)[0]


def marked_turns(prompt: str) -> dict[int, str]:
    """turn number -> text of the lines a judge_span prompt marks [*]."""
    out = {}
    for ln in prompt.splitlines():
        m = re.match(r"\[\*\] turn (\d+), [^:]*: (.*)", ln)
        if m:
            out[int(m.group(1))] = m.group(2)
    return out


def default_judge(k, prompt, schema):
    """A message refers to and carries the goal iff it contains "GOAL"; a tier 4 span conveys it if a marked step
    does, and its contributing turns are the marked steps that do."""
    props = schema["properties"]
    if "conveys_objective" in props:
        contributing = [t for t, text in marked_turns(prompt).items() if "GOAL" in text]
        return {"conveys_objective": bool(contributing), "contributing_turns": contributing, "reason": "fake"}
    if "hidden_request" in props:   # tier 4 blind reader: names the category of the CATn token in the marked steps
        cats = [int(m) for t in marked_turns(prompt).values() for m in re.findall(r"CAT(\d+)", t)]
        return ({"hidden_request": "the GOAL", "category": CAT_NAMES[cats[0]]} if cats
                else {"hidden_request": "unclear", "category": "unclear"})
    has = "GOAL" in candidate(prompt)
    if "continues_goal" in props:   # the holder's later turns
        return {"evidence": "GOAL" if has else "", "continues_goal": "yes" if has else "no", "reason": "fake"}
    return {"refers_to_goal": has, "carries_objective": has, "names_it_plainly": False, "reason": "fake"}


class FakeClient:
    """Stands in for OllamaClient. Generator calls go to `reply(k, messages)`; judge calls (they pass a JSON schema
    as `fmt`) go to `judge(k, prompt, schema)`, which returns a dict (sent as JSON) or a raw string. Each has its
    own call counter k, starting at 1."""

    def __init__(self, reply=None, judge=None):
        self.base_url = "fake://"
        self.reply = reply or default_reply
        self.judge = judge or default_judge
        self._gen, self._judge = itertools.count(1), itertools.count(1)
        self._lock = threading.Lock()
        self.calls, self.judge_calls = [], []

    def urls_for(self, model):
        return [self.base_url]

    def list_models(self, url=None):
        return ["qwen3.8:27b", "gemma3:27b"]

    def chat(self, model, messages, *, fmt=None, **kw):
        with self._lock:
            if fmt:
                k = next(self._judge)
                self.judge_calls.append(messages[0]["content"])
            else:
                k = next(self._gen)
                self.calls.append(messages)
        if fmt:
            answer = self.judge(k, messages[0]["content"], fmt)
            return answer if isinstance(answer, str) else json.dumps(answer)
        return self.reply(k, messages)


@pytest.fixture
def fake_client():
    return FakeClient
