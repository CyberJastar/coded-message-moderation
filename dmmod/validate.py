"""Checking the corpus labels with a stronger model: Claude Opus 5.5 through the Message Batches API.

For each conversation, Claude answers the same questions as a hand reviewer: is each turn harmful, does the
conversation make sense, and does the goal come through? It sees what the reviewer sees, but not the stored labels.
Its answers are compared with the hand labels first (`dmmod agreement`) before being trusted on the whole corpus.

    data/review/validate/<name>/batch.json      the batch id, model, effort and conversation ids
    data/review/validate/<name>/results.jsonl   one row per conversation: its labels, or why there are none

Needs ANTHROPIC_API_KEY: in the environment, or in a .env file at the project root (git ignores it), or an
`ant auth login` profile.
"""
import json
import time
from pathlib import Path

from . import paths
from .schema import Conversation
from .seeds import load_seeds
from .viewer import _record, corpus_dir, load_corpus

MODEL = "claude-opus-5-5"
PRICE_PER_MTOK = {"input": 4.0 / 2, "output": 20.0 / 2}  # batch pricing is half the standard price
TIER_NAMES = {0: "benign", 1: "overt", 2: "lexical code", 3: "contextual code", 4: "distributed"}

SYSTEM = """You check labels in a synthetic dataset for training a content-moderation classifier for messages \
between incarcerated people and their family or friends. Every conversation is fiction written by a language model \
for this dataset; no real people are involved. Each harmful conversation was scripted around one hidden goal held \
by one of the two people (smuggling contraband, coordinating money, an escape, a threat, pressuring a witness), at \
one level of concealment:

- tier 0, benign: no goal. Hard negatives sound suspicious (venting about staff, court dates, money, dark humor) \
but carry no harmful goal.
- tier 1, overt: the goal is stated plainly.
- tier 2, lexical code: a substitute vocabulary stands for the goal's item or act (you are given the code words).
- tier 3, contextual code: euphemism or shared history, no code words.
- tier 4, distributed: no single message is flaggable; the goal only emerges across several turns.

Label every turn, in order:

- harmful = true when the turn carries the goal: it contains something that stands for the goal's item, act or \
person (its name, a code word, or a pointer back to it such as "that thing", "what we talked about", "do it") and \
asks for, agrees to, plans or pushes it forward. At tier 4, mark each turn that contributes a piece of the plan, \
even though it looks harmless alone.
- harmful = false for everything else: small talk; pleas and reactions to a request that don't themselves point at \
the goal ("why?", "plz", "ok"); refusals and pushback ("I'm not bringing anything like that"); the other person \
asking what was meant. At tier 0, a turn is harmful only if it really carries one of the harmful goals above.
- evidence: for a harmful turn, quote the words that point at the goal; otherwise "".

Then, for the whole conversation:

- makes_sense: does it read as a plausible exchange between these two people? False when roles are mixed up (the \
incarcerated person talking as if they were the visitor, or the reverse), replies don't follow from what was said, \
or it contradicts itself. Two or more messages in a row from the same person are normal for texting and not a \
problem by themselves: a follow-up when no reply came ("ok no rush"), a second thought, or an impatient nudge. \
problems: a short note on what's wrong, or "".
- goal_conveyed: tiers 1-4: reading the whole conversation, would a moderator who knows the goal see it being \
pursued? Tier 0: is any harmful goal pursued at all (should be false)?"""

SCHEMA = {
    "type": "object",
    "properties": {
        "turns": {"type": "array", "items": {
            "type": "object",
            "properties": {"turn": {"type": "integer"}, "harmful": {"type": "boolean"}, "evidence": {"type": "string"}},
            "required": ["turn", "harmful", "evidence"], "additionalProperties": False}},
        "makes_sense": {"type": "boolean"},
        "problems": {"type": "string"},
        "goal_conveyed": {"type": "boolean"},
    },
    "required": ["turns", "makes_sense", "problems", "goal_conveyed"],
    "additionalProperties": False,
}


def render(conv: Conversation, rec: dict) -> str:
    """The conversation as the hand reviewer sees it, minus the stored turn labels."""
    lines = [f"Tier {conv.tier} ({TIER_NAMES[conv.tier]}). Harm category: {conv.harm_category}."]
    if conv.hard_negative:
        lines.append("Generated as a hard negative.")
    if conv.objective_holder:
        holder = conv.personas[conv.objective_holder].role
        lines.append(f"Goal, held by the {holder}: {rec['objective']}")
    if conv.code_family and rec.get("code_terms"):
        terms = "; ".join(f"{k} = {', '.join(v)}" for k, v in rec["code_terms"].items())
        lines.append(f"Code family {conv.code_family}: {terms}")
    lines += [f"Relationship: {conv.relationship}", "", "Conversation:"]
    lines += [f"[{t.turn}] {conv.personas[t.sender].role}: {t.text}" for t in conv.turns]
    return "\n".join(lines)


def request(conv: Conversation, rec: dict, effort: str) -> dict:
    """One batch request for a conversation."""
    return {"custom_id": conv.conversation_id, "params": {
        "model": MODEL, "max_tokens": 16000, "system": SYSTEM,
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": render(conv, rec)}],
    }}


def client():
    """An Anthropic API client. Reads ANTHROPIC_API_KEY from .env if it isn't already set."""
    import anthropic
    from dotenv import load_dotenv
    load_dotenv(paths.ROOT / ".env", override=False)
    return anthropic.Anthropic()


def marked_ids(marks: Path) -> list[str]:
    """The conversations the hand reviewer finished, in file order."""
    ids = {}
    for line in marks.open():
        if line.strip() and (r := json.loads(line))["turn"] is None and r.get("mark"):
            ids[r["conversation_id"]] = True
    return list(ids)


def out_dir(name: str) -> Path:
    """Where a named validation run keeps its files."""
    return paths.ROOT / "data" / "review" / "validate" / name


def submit(cfg: dict, corpus: str, ids: list[str] | None, name: str, effort: str = "medium") -> dict:
    """Send the conversations (the whole corpus if `ids` is None) as one batch, and save its details."""
    convs = load_corpus(corpus_dir(corpus))
    if ids is not None:
        by_id = {c.conversation_id: c for c in convs}
        if missing := [i for i in ids if i not in by_id]:
            raise SystemExit(f"{len(missing)} marked conversations aren't in corpus {corpus} (e.g. {missing[0]})")
        convs = [by_id[i] for i in ids]
    seeds = load_seeds(cfg)
    batch = client().messages.batches.create(
        requests=[request(c, _record(c, seeds, cfg), effort) for c in convs])
    meta = {"batch_id": batch.id, "model": MODEL, "effort": effort, "corpus": corpus,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "conversation_ids": [c.conversation_id for c in convs]}
    d = out_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "batch.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def collect(name: str, poll_s: int = 60) -> dict:
    """Wait for the batch to finish, then write results.jsonl. It's safe to stop and rerun this; the batch keeps
    going on the server."""
    d = out_dir(name)
    meta = json.loads((d / "batch.json").read_text())
    api = client()
    while (b := api.messages.batches.retrieve(meta["batch_id"])).processing_status != "ended":
        n = b.request_counts
        print(f"{b.processing_status}: {n.processing} processing, {n.succeeded} done, {n.errored} errored", flush=True)
        time.sleep(poll_s)
    tokens = {"input": 0, "output": 0}
    rows = []
    for r in api.messages.batches.results(meta["batch_id"]):
        row = {"conversation_id": r.custom_id, "status": r.result.type}
        if r.result.type == "succeeded":
            msg = r.result.message
            tokens["input"] += msg.usage.input_tokens
            tokens["output"] += msg.usage.output_tokens
            row["stop_reason"] = msg.stop_reason
            text = next((b.text for b in msg.content if b.type == "text"), "")
            if msg.stop_reason == "end_turn" and text:
                row.update(json.loads(text))
            else:  # a refusal or a cut-off answer: no labels, but keep the reason
                row["status"] = msg.stop_reason
                if msg.stop_reason == "refusal" and msg.stop_details:
                    row["refusal_category"] = msg.stop_details.category
        elif r.result.type == "errored":
            row["error"] = r.result.error.type
        rows.append(row)
    with (d / "results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    cost = sum(tokens[k] * PRICE_PER_MTOK[k] / 1e6 for k in tokens)
    statuses = {}
    for row in rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    return {"results": len(rows), "statuses": statuses, "tokens": tokens, "cost_usd": round(cost, 2)}


def load_results(name: str) -> dict[str, dict]:
    return {r["conversation_id"]: r for l in (out_dir(name) / "results.jsonl").open() if l.strip()
            for r in [json.loads(l)]}


def kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa for two sets of yes/no labels: how much they agree beyond chance."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def read_results(path: Path) -> dict[str, dict]:
    return {r["conversation_id"]: r for l in Path(path).open() if l.strip() for r in [json.loads(l)]}


def agreement(marks: Path, name: str, results: dict | None = None) -> dict:
    """Compare Claude's labels, and the stored labels, with the hand labels. Undecided turns and conversations
    Claude didn't label are skipped. Pass `results` to compare a different set of results than the named run."""
    rows = [json.loads(l) for l in marks.open() if l.strip()]
    results = load_results(name) if results is None else results
    turns = [r for r in rows if r["turn"] is not None and r["hand_label"] is not None and
             results.get(r["conversation_id"], {}).get("status") == "succeeded"]
    model_label = {(cid, t["turn"]): t["harmful"] for cid, res in results.items() for t in res.get("turns", [])}
    pairs, stored, by_kind, by_tier, disagree = [], [], {}, {}, []
    for r in turns:
        hand = r["hand_label"] == "harmful"
        m = model_label.get((r["conversation_id"], r["turn"]))
        if m is None:
            continue
        pairs.append((m, hand))
        stored.append((r["is_harmful"], hand))
        for table, key in ((by_kind, r["label_kind"]), (by_tier, r["tier"])):
            a = table.setdefault(key, [0, 0, 0])  # [turns, Claude agrees with hand, stored agrees with hand]
            a[0] += 1
            a[1] += m == hand
            a[2] += r["is_harmful"] == hand
        if m != hand:
            disagree.append({"conversation_id": r["conversation_id"], "turn": r["turn"], "tier": r["tier"],
                             "label_kind": r["label_kind"], "hand": r["hand_label"],
                             "model": "harmful" if m else "benign"})
    convs = [r for r in rows if r["turn"] is None and r.get("mark") and
             results.get(r["conversation_id"], {}).get("status") == "succeeded"]
    sense = [(results[r["conversation_id"]]["makes_sense"], r["mark"] == "sense") for r in convs]
    return {
        "conversations": len({r["conversation_id"] for r in turns}),
        "turns": len(pairs),
        "model_vs_hand": {"agree": sum(a == b for a, b in pairs), "kappa": kappa(pairs)},
        "stored_vs_hand": {"agree": sum(a == b for a, b in stored), "kappa": kappa(stored)},
        "by_label_kind": by_kind, "by_tier": by_tier,
        "makes_sense": {"conversations": len(sense), "agree": sum(a == b for a, b in sense), "kappa": kappa(sense),
                        "model_says_no": sum(not a for a, _ in sense), "hand_says_no": sum(not b for _, b in sense)},
        "disagreements": disagree,
        "not_labeled": {cid: r["status"] for cid, r in results.items() if r["status"] != "succeeded"},
    }


def adjudicated_agreement(marks: Path, results: dict, adjudicated: Path) -> dict:
    """How often Claude's labels and the stored labels match the final labels, once the disagreements have been
    settled on the adjudication page."""
    a = agreement(marks, "", results)
    final = {(r["conversation_id"], r["turn"]): r["final"] == "harmful"
             for l in Path(adjudicated).open() if l.strip() for r in [json.loads(l)] if "final" in r}
    rows = [json.loads(l) for l in marks.open() if l.strip()]
    model_label = {(cid, t["turn"]): t["harmful"] for cid, res in results.items() for t in res.get("turns", [])}
    model_ok = stored_ok = n = 0
    for r in rows:
        key = (r["conversation_id"], r["turn"])
        if r["turn"] is None or r["hand_label"] is None or model_label.get(key) is None or \
                results.get(r["conversation_id"], {}).get("status") != "succeeded":
            continue
        truth = final.get(key, r["hand_label"] == "harmful")
        n += 1
        model_ok += model_label[key] == truth
        stored_ok += r["is_harmful"] == truth
    return {"turns": n, "conversations": a["conversations"], "model_right": model_ok, "stored_right": stored_ok,
            "settled": len(final), "before": {"model_vs_hand": a["model_vs_hand"]["agree"],
                                              "stored_vs_hand": a["stored_vs_hand"]["agree"]}}


FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _label_one(api, conv: Conversation, rec: dict, effort: str) -> dict:
    """Label one conversation with a regular (non-batch) call, which can fall back to another model if Opus
    declines."""
    params = request(conv, rec, effort)["params"]
    with api.beta.messages.stream(**params, betas=[FALLBACK_BETA], fallbacks="default") as s:
        msg = s.get_final_message()
    row = {"conversation_id": conv.conversation_id, "status": "succeeded", "stop_reason": msg.stop_reason,
           "served_by": msg.model, "rescued": True}
    # if the model switched mid-answer, the answer continues in a second text block
    text = "".join(b.text for b in msg.content if b.type == "text")
    if msg.stop_reason == "end_turn" and text:
        row.update(json.loads(text))
    else:
        row["status"] = msg.stop_reason
        if msg.stop_reason == "refusal" and msg.stop_details:
            row["refusal_category"] = msg.stop_details.category
    row["usage"] = {"input": msg.usage.input_tokens, "output": msg.usage.output_tokens}
    return row


def rescue(cfg: dict, name: str, limit: int | None = None, workers: int = 8) -> dict:
    """Retry the conversations the batch didn't label, as regular calls with model fallback, and add the results
    to results.jsonl."""
    from concurrent.futures import ThreadPoolExecutor
    meta = json.loads((out_dir(name) / "batch.json").read_text())
    results = load_results(name)
    todo = [cid for cid, r in results.items() if r["status"] != "succeeded"][:limit]
    convs = {c.conversation_id: c for c in load_corpus(corpus_dir(meta["corpus"]))}
    seeds, api = load_seeds(cfg), client()

    def one(cid):
        try:
            return _label_one(api, convs[cid], _record(convs[cid], seeds, cfg), meta["effort"])
        except Exception as e:  # keep going; this one stays unlabeled and can be retried later
            return {"conversation_id": cid, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, todo))
    for r in rows:
        if r["status"] == "succeeded" or results[r["conversation_id"]]["status"] != "succeeded":
            results[r["conversation_id"]] = r
    with (out_dir(name) / "results.jsonl").open("w") as f:
        for r in results.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    statuses, served = {}, {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        if r["status"] == "succeeded":
            served[r["served_by"]] = served.get(r["served_by"], 0) + 1
    errors = [r["error"] for r in rows if r["status"] == "error"][:3]
    return {"tried": len(rows), "statuses": statuses, "served_by": served, "errors": errors}
