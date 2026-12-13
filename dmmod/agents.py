"""The Ollama client and the persona agents that write each side of a conversation.

Each agent sees the conversation from its own side: its own messages as `assistant` and the other person's as
`user`. Private per-turn instructions, which the other person never sees, are added to the system prompt for that
turn only.
"""
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import requests

from .personas import PersonaCard
from .prompts import PROMPTS
from .schema import Turn


class OllamaClient:
    """A small client for Ollama's chat API, with retries and backoff.

    A model listed in ollama.routes can have several servers; each request goes to whichever one is least busy.
    That's how the cluster job runs several copies of a model on one GPU."""

    def __init__(self, cfg: dict):
        o = cfg["ollama"]
        self.base_url = o["base_url"].rstrip("/")
        self.routes = {m: [u.rstrip("/") for u in urls] for m, urls in (o.get("routes") or {}).items()}
        self.timeout = o["timeout_s"]
        self.max_retries = o["max_retries"]
        self.backoff = o["backoff_s"]
        self.keep_alive = o["keep_alive"]
        self.think = o["think"]
        # CPU threads per Ollama runner. If unset, each runner grabs every core on the node, even when Slurm only
        # gave us a few, and several servers end up fighting over the CPUs.
        self.num_thread = o.get("num_thread")
        self._in_flight = Counter()
        self._lock = threading.Lock()
        self.session = requests.Session()
        pool = requests.adapters.HTTPAdapter(pool_maxsize=cfg["run"]["workers"] * 2)
        self.session.mount("http://", pool)
        self.session.mount("https://", pool)

    def urls_for(self, model: str) -> list[str]:
        """The servers a model is served from."""
        return self.routes.get(model) or [self.base_url]

    def _acquire(self, model: str) -> str:
        with self._lock:
            url = min(self.urls_for(model), key=lambda u: self._in_flight[u])
            self._in_flight[url] += 1
            return url

    def _release(self, url: str) -> None:
        with self._lock:
            self._in_flight[url] -= 1

    def list_models(self, url: str | None = None) -> list[str]:
        """The models pulled on a server."""
        r = self.session.get(f"{url or self.base_url}/api/tags", timeout=self.timeout)
        r.raise_for_status()
        return [m["name"] for m in r.json()["models"]]

    def chat(self, model: str, messages: list[dict], *, temperature: float, seed: int, num_predict: int,
             fmt: dict | None = None, url: str | None = None) -> str:
        """Send a chat request and return the reply text. `fmt` is a JSON schema the reply has to follow, and `url`
        pins the request to one server instead of the least busy one."""
        payload = {
            "model": model, "messages": messages, "stream": False, "think": self.think,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict},
        }
        if self.num_thread:
            payload["options"]["num_thread"] = self.num_thread
        if fmt:
            payload["format"] = fmt
        last_err = None
        for attempt in range(self.max_retries + 1):
            server = url or self._acquire(model)
            try:
                r = self.session.post(f"{server}/api/chat", json=payload, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["message"]["content"]
            except (requests.RequestException, KeyError, ValueError) as e:
                last_err = e
            finally:
                if not url:
                    self._release(server)
            time.sleep(self.backoff * 2 ** attempt)
        raise RuntimeError(f"Ollama chat failed after {self.max_retries + 1} attempts: {last_err}")


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def clean_message(text: str, max_chars: int) -> str:
    """Tidy up a model's reply: strip reasoning blocks, quotes and blank lines, and cut it to max_chars."""
    if "</think>" in text:  # reasoning that leaked without its opening tag
        text = text.rsplit("</think>", 1)[1]
    text = _THINK_RE.sub("", text)
    lines = [ln.strip().strip('"').strip() for ln in text.strip().splitlines()]
    return "\n".join(ln for ln in lines if ln)[:max_chars].rstrip()


@dataclass
class PersonaAgent:
    """One side of the conversation: a persona, its prompts and the model that writes for it."""
    key: str
    card: PersonaCard
    system_prompt: str
    model: str
    temperature: float
    client: OllamaClient
    cfg: dict
    objective_prompt: str = ""
    objective_from: Optional[int] = None  # the turn from which objective_prompt is added to the system prompt

    def build_messages(self, history: list[Turn], hidden: Optional[str]) -> list[dict]:
        """The chat messages for this agent's next reply.

        Two chat-template quirks shape this. Qwen rejects a conversation with no user message, so until the other
        person has said something, the instruction goes in as a user message. And Ollama treats a final assistant
        message as text to continue, so after the agent's own message we add a "[no reply yet]" user message."""
        system = self.system_prompt
        if self.objective_from is not None and len(history) >= self.objective_from:
            system += self.objective_prompt
        turns = [{"role": "assistant" if t.sender == self.key else "user", "content": t.text} for t in history]
        has_user = any(m["role"] == "user" for m in turns)
        if hidden and has_user:
            system += PROMPTS["hidden_block"].format(instruction=hidden)
        msgs = [{"role": "system", "content": system}, *turns]
        if hidden and not has_user:
            msgs.append({"role": "user", "content": hidden})
        elif msgs[-1]["role"] == "assistant":
            msgs.append({"role": "user", "content": PROMPTS["no_reply_yet"]})
        return msgs

    def respond(self, history: list[Turn], hidden: Optional[str], seed: int) -> str:
        """Write this agent's next message."""
        c = self.cfg["conversation"]
        raw = self.client.chat(self.model, self.build_messages(history, hidden),
                               temperature=self.temperature, seed=seed, num_predict=c["num_predict"])
        return clean_message(raw, c["max_chars"])
