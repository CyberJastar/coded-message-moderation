"""Loading and checking the seed files in data/seeds/ (each file explains its format at the top):

    attribute_pools.yaml   persona attributes and texting styles
    scenarios.yaml         scenario templates for each harm category, plus benign ones
    code_families.yaml     code-word schemes, each covering the same set of entities
    style_samples.txt      real texting samples, one per line
"""
import warnings
from dataclasses import dataclass

import yaml

from . import paths
from .schema import PERSONA_KEYS
from .style import load_style_samples


@dataclass
class Seeds:
    attribute_pools: dict
    scenarios: dict
    code_families: dict
    style_samples: list[str]

    def template(self, category: str, scenario_id: str) -> dict:
        return next(t for t in self.scenarios[category] if t["scenario_id"] == scenario_id)


def load_seeds(cfg: dict) -> Seeds:
    seeds_dir = paths.resolve(cfg["paths"]["seeds_dir"])
    files = {name: seeds_dir / f"{name}.yaml" for name in ("attribute_pools", "scenarios", "code_families")}
    if missing := [paths.rel(p) for p in files.values() if not p.exists()]:
        raise FileNotFoundError(f"missing seed files: {missing}")
    loaded = {name: yaml.safe_load(p.read_text()) for name, p in files.items()}
    return Seeds(**loaded, style_samples=load_style_samples(paths.resolve(cfg["paths"]["style_samples"])))


def validate_seeds(seeds: Seeds, cfg: dict) -> list[str]:
    """Check the seed files. Raises on anything broken; warns about (and returns) anything that's just thinner
    than we'd like."""
    notes = []
    for cat in cfg["harm_categories"]:
        templates = seeds.scenarios.get(cat, [])
        if len(templates) < 10:
            notes.append(f"{cat}: {len(templates)} templates (want 10+)")
        for t in templates:
            if not t["objective"] or not t["objective"].keys() <= set(PERSONA_KEYS):
                raise ValueError(f"{t['scenario_id']}: objective must be keyed by persona_a and/or persona_b")
            if "tiers" in t and (not t["tiers"] or not set(t["tiers"]) <= {1, 2, 3, 4}):
                raise ValueError(f"{t['scenario_id']}: tiers must be a non-empty list from 1-4")
            for ent in t.get("entities", []):
                unmapped = [f for f, spec in seeds.code_families.items() if ent not in spec.get("mappings", {})]
                if unmapped:
                    notes.append(f"{t['scenario_id']}: entity '{ent}' unmapped in {unmapped}")
    benign = seeds.scenarios.get("benign", [])
    if not any(t.get("hard_negative") for t in benign) or all(t.get("hard_negative") for t in benign):
        raise ValueError("benign templates need both hard negatives and ordinary ones")
    pools = seeds.attribute_pools
    if missing := set(pools["outside_roles"]) - set(pools.get("role_age_gap") or {}):
        raise ValueError(f"attribute_pools.role_age_gap has no age gap for {sorted(missing)}")
    regs = pools["texting_registers"]
    if missing := set(pools["attributes"]["age_band"]) - set(pools["register_weights_by_age"]):
        raise ValueError(f"attribute_pools.register_weights_by_age has no weights for {sorted(missing)}")
    if unknown := {r for w in pools["register_weights_by_age"].values() for r in w} - set(regs):
        raise ValueError(f"register_weights_by_age names registers not in texting_registers: {sorted(unknown)}")
    if len({tuple(sorted(v)) for v in regs.values()}) != 1:
        raise ValueError("every texting register needs the same style fields")
    if len(seeds.code_families) < 8:
        notes.append(f"{len(seeds.code_families)} code families (want 8+)")
    for n in notes:
        warnings.warn(n)
    return notes
