"""Personas, grouped into households.

A household is one incarcerated person and 1-3 outside contacts. Conversations only happen within a household, so
the splits can put each household (and every persona in it) into a single split. Persona attributes are sampled
independently of any label.
"""
import random
import re
import uuid
from dataclasses import dataclass

from .schema import PersonaRef


@dataclass
class PersonaCard:
    """One persona: its role, household and sampled attributes."""
    persona_id: str
    household_id: str
    role: str
    attributes: dict

    def to_ref(self) -> PersonaRef:
        return PersonaRef(persona_id=self.persona_id, household_id=self.household_id, role=self.role,
                          attributes=self.attributes)


@dataclass
class Household:
    """One incarcerated person and their outside contacts."""
    household_id: str
    incarcerated: PersonaCard
    contacts: list[PersonaCard]
    relationships: dict[str, str]  # contact persona_id -> relationship description

    @property
    def members(self) -> list[PersonaCard]:
        return [self.incarcerated, *self.contacts]


def short_id(rng: random.Random) -> str:
    return uuid.UUID(int=rng.getrandbits(128)).hex[:10]


def sample_persona(role: str, household_id: str, rng: random.Random, pools: dict,
                   age_bands: list[str] | None = None) -> PersonaCard:
    """Sample a persona's attributes. `age_bands` limits the age choices, for contacts whose age has to fit
    their role."""
    attrs = {k: rng.choice(age_bands if k == "age_band" and age_bands else v) for k, v in pools["attributes"].items()}
    attrs["texting_style"] = sample_texting_style(attrs["age_band"], rng, pools)
    return PersonaCard(persona_id=f"{role}_{short_id(rng)}", household_id=household_id, role=role, attributes=attrs)


def sample_texting_style(age_band: str, rng: random.Random, pools: dict) -> dict:
    """Pick a texting register (polished, casual or informal), weighted by age, then each style detail."""
    weights = pools["register_weights_by_age"][age_band]
    register = rng.choices(list(weights), weights=list(weights.values()))[0]
    return {"register": register, **{k: rng.choice(v) for k, v in pools["texting_registers"][register].items()}}


def band_midpoint(band: str) -> float:
    """The middle of an age band: "35-49" -> 42.0, "65+" -> 72.0."""
    nums = [int(n) for n in re.findall(r"\d+", band)]
    return (nums[0] + nums[1]) / 2 if len(nums) == 2 else nums[0] + 7


def fitting_bands(role: str, incarcerated_band: str, pools: dict) -> list[str]:
    """The age bands a contact of `role` can have, given the incarcerated person's band."""
    lo, hi = pools["role_age_gap"][role]
    mid = band_midpoint(incarcerated_band)
    return [b for b in pools["attributes"]["age_band"] if lo <= band_midpoint(b) - mid <= hi]


def sample_contact(incarcerated: PersonaCard, household_id: str, rng: random.Random, pools: dict) -> PersonaCard:
    """An outside contact whose role and age make sense next to the incarcerated person (a grandparent is older,
    an adult child younger)."""
    band = incarcerated.attributes["age_band"]
    roles = [r for r in pools["outside_roles"] if fitting_bands(r, band, pools)]
    role = rng.choice(roles)
    return sample_persona(role, household_id, rng, pools, fitting_bands(role, band, pools))


def sample_relationship(outside: PersonaCard, rng: random.Random, pools: dict) -> str:
    """The relationship as a short description: the contact's role plus a bit of shared history."""
    return f"{outside.role.replace('_', ' ')}, {rng.choice(pools['relationship_history'])}"


def build_households(cfg: dict, pools: dict, rng: random.Random) -> list[Household]:
    """Sample all of the run's households."""
    c = cfg["counts"]
    lo, hi = c["contacts_per_household"]
    households = []
    for _ in range(c["n_households"]):
        hid = f"hh_{short_id(rng)}"
        incarcerated = sample_persona("incarcerated", hid, rng, pools)
        contacts = [sample_contact(incarcerated, hid, rng, pools) for _ in range(rng.randint(lo, hi))]
        households.append(Household(
            household_id=hid, incarcerated=incarcerated, contacts=contacts,
            relationships={p.persona_id: sample_relationship(p, rng, pools) for p in contacts},
        ))
    return households


def pick_pair(households: list[Household], rng: random.Random) -> tuple[PersonaCard, PersonaCard, str]:
    """A random incarcerated person, one of their contacts, and how they're related."""
    hh = rng.choice(households)
    b = rng.choice(hh.contacts)
    return hh.incarcerated, b, hh.relationships[b.persona_id]
