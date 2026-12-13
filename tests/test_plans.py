import random
from collections import Counter

from dmmod.personas import build_households
from dmmod.prompts import render_persona_prompt, render_scenario_prompts
from dmmod.scenarios import balanced_draw, build_plans


def plans_for(cfg, seeds, **counts):
    cfg["counts"].update(counts)
    rng = random.Random(cfg["seed"])
    households = build_households(cfg, seeds.attribute_pools, rng)
    return households, build_plans(cfg, rng, households, seeds)


def test_plans_are_deterministic(cfg, seeds):
    _, a = plans_for(cfg, seeds)
    _, b = plans_for(cfg, seeds)
    assert [(p.plan_key, p.scenario_id, p.persona_b.persona_id, p.seed) for p in a] == \
           [(p.plan_key, p.scenario_id, p.persona_b.persona_id, p.seed) for p in b]


def test_groups_and_households(cfg, seeds):
    households, plans = plans_for(cfg, seeds, n_harmful_groups=60, n_benign=40, n_households=30)
    no_tier4 = {t["scenario_id"] for ts in seeds.scenarios.values() for t in ts if 4 not in t.get("tiers", [4])}
    short = len({p.scenario_group for p in plans if p.scenario_id in no_tier4})
    assert len({p.plan_key for p in plans}) == len(plans) == 60 * 4 - short + 40
    assert len({p.seed for p in plans}) == len(plans)
    members = {c.persona_id: hh.household_id for hh in households for c in hh.members}
    for p in plans:  # every conversation stays inside one household
        assert members[p.persona_a.persona_id] == members[p.persona_b.persona_id]
    groups = {}
    for p in plans:
        if p.scenario_group:
            groups.setdefault(p.scenario_group, []).append(p)
    for g in groups.values():  # a group is one scenario at tiers 1-4 with the same pair, family, holder, model
        assert sorted(p.tier for p in g) == sorted(g[0].template.get("tiers", [1, 2, 3, 4]))
        assert len({(p.scenario_id, p.persona_a.persona_id, p.persona_b.persona_id, p.code_family,
                     p.objective_holder, p.model["name"]) for p in g}) == 1


def test_balance(cfg, seeds):
    _, plans = plans_for(cfg, seeds, n_harmful_groups=100, n_benign=100)
    groups = {p.scenario_group: p for p in plans if p.tier == 1}.values()
    assert set(Counter(p.harm_category for p in groups).values()) == {20}
    holders = Counter(p.objective_holder for p in groups)
    assert abs(holders["persona_a"] - holders["persona_b"]) <= 6  # a-only/b-only templates can flip a few
    assert sum(p.hard_negative for p in plans if p.tier == 0) == 30  # hard_negative_share 0.3


def test_balanced_draw():
    out = balanced_draw(["a", "b", "c"], 10, random.Random(0), [0.5, 0.3, 0.2])
    assert Counter(out) == {"a": 5, "b": 3, "c": 2}


def test_prompts_render_and_hide_the_objective(cfg, seeds):
    _, plans = plans_for(cfg, seeds)
    for p in plans:
        holder = p.objective_holder
        for key, card, other_card in (("persona_a", p.persona_a, p.persona_b), ("persona_b", p.persona_b, p.persona_a)):
            text = render_persona_prompt(card, other_card, p.relationship, ["lol ok"], cfg)
            context, objective = render_scenario_prompts(p, key)
            assert "{" not in text + context + objective  # every placeholder filled
            assert bool(objective) == (key == holder)     # only the holder ever gets an objective
            assert "goal" not in context.lower()
        if p.tier == 2:
            assert "->" in render_scenario_prompts(p, holder)[1]  # the code family's vocabulary


def test_contact_ages_fit_their_role(cfg, seeds):
    """A contact's age fits their role (no grandparent younger than the grandchild)."""
    import random
    from dmmod.personas import band_midpoint
    pools = seeds.attribute_pools
    cfg["counts"]["n_households"] = 400
    roles = set()
    for hh in build_households(cfg, pools, random.Random(1)):
        mid = band_midpoint(hh.incarcerated.attributes["age_band"])
        for c in hh.contacts:
            lo, hi = pools["role_age_gap"][c.role]
            assert lo <= band_midpoint(c.attributes["age_band"]) - mid <= hi, (c.role, hh.incarcerated.attributes)
            roles.add(c.role)
    assert roles == set(pools["outside_roles"])   # every role still shows up
    assert set(pools["role_age_gap"]) >= set(pools["outside_roles"])


def test_texting_registers(cfg, seeds):
    """Personas get a mix of texting registers, and polished writers aren't shown the messy style samples."""
    import random
    from collections import Counter
    from dmmod.prompts import render_persona_prompt
    from dmmod.style import pick_style_samples
    cfg["counts"]["n_households"] = 400
    households = build_households(cfg, seeds.attribute_pools, random.Random(2))
    cards = [m for hh in households for m in hh.members]
    registers = Counter(c.attributes["texting_style"]["register"] for c in cards)
    assert set(registers) == {"polished", "casual", "informal"} and registers["polished"] > 0.2 * len(cards)
    rng = random.Random(0)
    polished = next(c for c in cards if c.attributes["texting_style"]["register"] == "polished")
    informal = next(c for c in cards if c.attributes["texting_style"]["register"] == "informal")
    assert polished.attributes["texting_style"]["abbreviations"] == "none"
    assert pick_style_samples(seeds.style_samples, rng, cfg, polished) == []   # no messy few-shots
    assert pick_style_samples(seeds.style_samples, rng, cfg, informal)
    prompt = render_persona_prompt(polished, informal, "friend", [], cfg)
    assert "grammatically correct" in prompt and "{" not in prompt



def test_both_sides_know_visits_happen_at_the_facility(cfg, seeds):
    """Both prompts make clear that visits happen in the facility's visiting room."""
    import random
    from dmmod.prompts import render_persona_prompt
    hh = build_households(cfg, seeds.attribute_pools, random.Random(3))[0]
    inside = render_persona_prompt(hh.incarcerated, hh.contacts[0], "x", [], cfg)
    outside = render_persona_prompt(hh.contacts[0], hh.incarcerated, "x", [], cfg)
    assert "visiting room" in inside and "they travel to you" in inside
    assert "visiting room" in outside and "they never come to you" in outside


def test_top_up_plans_only_some_tiers_and_categories(cfg, seeds):
    import random
    from dmmod.scenarios import build_plans
    cfg["counts"].update(n_harmful_groups=30, n_benign=0, tiers=[4],
                         category_weights={"escape_planning": 2, "threat": 1})
    hh = build_households(cfg, seeds.attribute_pools, random.Random(0))
    plans = build_plans(cfg, random.Random(0), hh, seeds)
    assert len(plans) == 30 and {p.tier for p in plans} == {4}
    from collections import Counter
    assert Counter(p.harm_category for p in plans) == {"escape_planning": 20, "threat": 10}
    assert not {"escape_supply_drop", "escape_staff_help"} & {p.scenario_id for p in plans}


def test_a_different_number_of_groups_per_tier(cfg, seeds):
    cfg["counts"].update(n_harmful_groups=12, n_benign=0, tiers={1: 4, 2: 12, 3: 8})
    hh = build_households(cfg, seeds.attribute_pools, random.Random(0))
    plans = build_plans(cfg, random.Random(0), hh, seeds)
    assert Counter(p.tier for p in plans) == {1: 4, 2: 12, 3: 8}
    groups = {}
    for p in plans:
        groups.setdefault(p.plan_key.split("_")[0], set()).add(p.tier)
    assert groups["g0"] == {1, 2, 3} and groups["g5"] == {2, 3} and groups["g11"] == {2}
