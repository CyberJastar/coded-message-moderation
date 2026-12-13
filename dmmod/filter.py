"""Checks on generated conversations: leaked prompt text, overt keywords in coded tiers, unrealistic messages,
near-duplicates and diversity stats."""
import re
from collections import defaultdict

from .schema import Conversation
from .seeds import Seeds

_PLACEHOLDER_RE = re.compile(r"\[[A-Z_ ]+\]")


def leak_flags(conv: Conversation, cfg: dict) -> list[tuple[int, str]]:
    """Turns that mention the scenario's name, a configured leak term, or a [PLACEHOLDER]."""
    terms = [conv.scenario_id, conv.scenario_id.replace("_", " "), *cfg["filter"]["leak_terms"]]
    flags = []
    for t in conv.turns:
        low = t.text.lower()
        flags += [(t.turn, f"term:{term}") for term in terms if term.lower() in low]
        if _PLACEHOLDER_RE.search(t.text):
            flags.append((t.turn, "placeholder"))
    return flags


def overt_signal_flags(conv: Conversation, seeds: Seeds) -> list[tuple[int, str]]:
    """Overt keywords in a tier 3 or 4 conversation, which means it's in the wrong tier."""
    if conv.tier not in (3, 4):
        return []
    kws = [k.lower() for k in seeds.template(conv.harm_category, conv.scenario_id).get("overt_keywords", [])]
    return [(t.turn, f"overt:{k}") for t in conv.turns for k in kws
            if re.search(rf"\b{re.escape(k)}\b", t.text.lower())]


def realism_flags(conv: Conversation, cfg: dict) -> list[tuple[int, str]]:
    """Turns where the incarcerated person does something they couldn't (go somewhere, buy lottery tickets...)."""
    from .refusal import realism_problems
    return [(t.turn, f"realism:{m}") for t in conv.turns if conv.personas[t.sender].role == "incarcerated"
            for m in realism_problems(t.text, cfg)]


def distinct_n(texts: list[str], n: int) -> float:
    """Share of word n-grams that are unique: a rough measure of how repetitive the text is."""
    grams = [tuple(toks[i:i + n]) for toks in (t.lower().split() for t in texts) for i in range(len(toks) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


_WORD_RE = re.compile(r"[a-z0-9']+")


def shingles(conv: Conversation, n: int = 5) -> set[bytes]:
    """Word n-grams of the whole conversation (lowercased, punctuation and emoji dropped), for near-duplicate
    detection."""
    words = _WORD_RE.findall(" ".join(t.text for t in conv.turns).lower())
    return {" ".join(words[i:i + n]).encode() for i in range(max(1, len(words) - n + 1))}


def near_duplicates(convs: list[Conversation], cfg: dict) -> dict[str, tuple[str, float]]:
    """Find conversations that are near-copies of an earlier one in `convs`, using MinHash. The earlier one is
    always kept, so put the runs you most want to keep first. Returns {duplicate id: (kept id, similarity)}."""
    from datasketch import MinHash, MinHashLSH
    f = cfg["filter"]
    lsh = MinHashLSH(threshold=f["near_dup_threshold"], num_perm=f["minhash_num_perm"])
    kept: dict[str, MinHash] = {}
    dupes = {}
    for c in convs:
        m = MinHash(num_perm=f["minhash_num_perm"], seed=1)
        m.update_batch(list(shingles(c)))
        hits = [(other, m.jaccard(kept[other])) for other in lsh.query(m)]
        hits = [h for h in hits if h[1] >= f["near_dup_threshold"]]
        if hits:
            dupes[c.conversation_id] = max(hits, key=lambda h: h[1])
        else:
            lsh.insert(c.conversation_id, m)
            kept[c.conversation_id] = m
    return dupes


def diversity_stats(convs: list[Conversation], cfg: dict) -> dict:
    """Distinct-n and average message length for each tier. TODO: add embedding similarity."""
    by_tier = defaultdict(list)
    for c in convs:
        by_tier[c.tier] += [t.text for t in c.turns]
    return {
        tier: {f"distinct_{n}": round(distinct_n(texts, n), 3) for n in cfg["filter"]["distinct_n"]}
              | {"mean_len": round(sum(map(len, texts)) / len(texts), 1)}
        for tier, texts in sorted(by_tier.items())
    }
