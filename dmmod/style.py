"""Real texting samples shown to the agents as a style reference: how people text, not what they say."""
import random
import warnings
from pathlib import Path

from . import paths


def load_style_samples(path: Path) -> list[str]:
    if not path.exists():
        warnings.warn(f"no style samples at {paths.rel(path)}; agents run without style few-shots")
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pick_style_samples(samples: list[str], rng: random.Random, cfg: dict, card=None) -> list[str]:
    """Pick a few style samples for one agent. Personas who write in a polished register get none, since the
    samples would pull them toward texting shorthand."""
    s = cfg["style"]
    register = card.attributes["texting_style"].get("register") if card is not None else None
    if not samples or (register is not None and register not in s.get("sample_registers", [register])):
        return []
    return rng.sample(samples, min(len(samples), rng.randint(s["n_samples_min"], s["n_samples_max"])))
