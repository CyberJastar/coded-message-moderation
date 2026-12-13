"""Printing a run's conversations with their labels, for reading them in a terminal or notebook."""
from collections import defaultdict

from .filter import leak_flags, overt_signal_flags, realism_flags
from .schema import Conversation
from .seeds import Seeds


def format_conversation(conv: Conversation) -> str:
    g = conv.generation
    hdr = (f"tier {conv.tier} | {conv.harm_category} | {conv.scenario_id} | family={conv.code_family} | "
           f"holder={conv.objective_holder}")
    lines = [hdr, f"{conv.relationship} | {g.model} | {g.elapsed_s:.0f}s | regenerated={g.regenerated} "
                  f"refusals={g.refusals} spliced={g.spliced} judge_rejections={g.judge_rejections} "
                  f"relabeled={g.relabeled} uncertain={g.uncertain}", "-" * len(hdr)]
    for t in conv.turns:  # !! planned harmful turn, !+ relabeled harmful by the judge, ?? judge unsure
        mark = "!+" if t.relabeled else "!!" if t.is_harmful else "??" if t.uncertain else "  "
        lines.append(f"{mark} {t.turn:>2} {conv.personas[t.sender].role:<14} {t.text}")
    return "\n".join(lines) + "\n"


def show(conv: Conversation) -> None:
    print(format_conversation(conv))


def by_group(convs: list[Conversation]) -> dict:
    """Group conversations by scenario group, sorted by tier. Benign conversations end up under None."""
    groups = defaultdict(list)
    for c in convs:
        groups[c.scenario_group].append(c)
    return {g: sorted(cs, key=lambda c: c.tier) for g, cs in groups.items()}


def show_sample(convs: list[Conversation], n_groups: int = 2, n_benign: int = 2) -> None:
    """Print a couple of scenario groups (all tiers, one after another) and a couple of benign conversations."""
    groups = by_group(convs)
    for gid in [g for g in groups if g is not None][:n_groups]:
        for c in groups[gid]:
            show(c)
    for c in groups.get(None, [])[:n_benign]:
        show(c)


def flag_report(convs: list[Conversation], seeds: Seeds, cfg: dict) -> dict[str, list]:
    """Leak, overt-keyword and realism flags for each conversation that has any."""
    flags = {c.conversation_id: leak_flags(c, cfg) + overt_signal_flags(c, seeds) + realism_flags(c, cfg)
             for c in convs}
    return {cid: f for cid, f in flags.items() if f}
