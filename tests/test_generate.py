"""A whole run with a fake model: shards, resume, retried server errors, the config guard, the summary."""
import json

import pytest

from dmmod import generate
from dmmod.release import release_notes


@pytest.fixture
def no_ollama(monkeypatch, fake_client):
    """generate.generate() builds its own OllamaClient; give it the fake instead."""
    def install(reply=None):
        client = fake_client(reply)
        monkeypatch.setattr(generate, "OllamaClient", lambda cfg: client)
        return client
    return install


def test_shards_resume_and_summary(cfg, no_ollama):
    no_ollama()
    a = generate.generate(cfg, shard_index=0, shard_count=2)
    b = generate.generate(cfg, shard_index=1, shard_count=2)
    assert a["kept"] + b["kept"] == 20
    assert generate.generate(cfg, shard_index=0, shard_count=2)["kept"] == 0  # resume: nothing left
    summary = generate.summarize(cfg)
    assert summary["totals"] == {"plans": 20, "kept": 20, "dropped": 0, "remaining": 0}
    run_dir = generate.open_run(cfg).dir
    assert {f.name for f in run_dir.iterdir()} >= {"conversations.shard0of2.jsonl", "conversations.shard1of2.jsonl",
                                                   "personas.jsonl", "resolved_config.yaml", "summary.json"}
    personas = [json.loads(l) for l in (run_dir / "personas.jsonl").open()]
    assert len({p["household_id"] for p in personas}) == cfg["counts"]["n_households"]
    notes = release_notes(summary, "configs/generation.yaml", "abc123")
    assert "| 4 |" in notes and "20 conversations kept" in notes


def test_server_errors_are_retried_on_resume(cfg, no_ollama):
    no_ollama(lambda k, m: (_ for _ in ()).throw(RuntimeError("Ollama chat failed")))
    assert generate.generate(cfg, warm_up=False)["errors"] == 20
    assert generate.summarize(cfg)["totals"]["remaining"] == 20  # errors don't count as done
    no_ollama()
    assert generate.generate(cfg, warm_up=False)["kept"] == 20


def test_changed_config_refuses_to_resume(cfg, no_ollama):
    no_ollama()
    generate.open_run(cfg)
    cfg["conversation"]["burst_prob"] = 0.5
    with pytest.raises(RuntimeError, match="change run_name"):
        generate.open_run(cfg)


def test_missing_model_fails_early(cfg, no_ollama):
    no_ollama()
    cfg["models"]["pool"][0]["name"] = "not-pulled:7b"
    with pytest.raises(RuntimeError, match="pulled on"):
        generate.generate(cfg)


def test_review_page(cfg, no_ollama):
    from dmmod.viewer import write_view
    no_ollama()
    generate.generate(cfg, warm_up=False)
    page = write_view(cfg).read_text()
    assert page.count('"conversation_id"') == 20 and "__DATA__" not in page and "</script>" in page



def test_corpus_sample_covers_every_stratum():
    from types import SimpleNamespace as NS
    from collections import Counter
    from dmmod.viewer import sample_corpus
    convs = ([NS(tier=0, harm_category="benign", hard_negative=h) for h in [False] * 30 + [True] * 4] +
             [NS(tier=t, harm_category=cat, hard_negative=False) for t in (1, 4) for cat in "xy" for _ in range(20)])
    for i, c in enumerate(convs):
        c.conversation_id = f"c{i}"
    sample = sample_corpus(convs, per_stratum=5, seed=0)
    assert Counter((c.tier, c.harm_category, c.hard_negative) for c in sample) == {
        (0, "benign", False): 5, (0, "benign", True): 4, (1, "x", False): 5, (1, "y", False): 5,
        (4, "x", False): 5, (4, "y", False): 5}
    ids = lambda seed: [c.conversation_id for c in sample_corpus(convs, per_stratum=5, seed=seed)]
    assert ids(0) == [c.conversation_id for c in sample] != ids(1)


def test_assemble_takes_exactly_per_tier_with_even_categories():
    from types import SimpleNamespace as NS
    from collections import Counter
    from dmmod.assemble import pick
    first = [NS(conversation_id=f"a{i}", tier=1, harm_category=cat) for i, cat in enumerate(["x"] * 5 + ["y"] * 1)]
    second = [NS(conversation_id=f"b{i}", tier=1, harm_category=cat) for i, cat in enumerate(["x"] * 5 + ["y"] * 5)]
    chosen = pick([first, second], per_tier=8)
    assert len(chosen) == 8
    assert Counter(c.harm_category for c in chosen) == {"x": 4, "y": 4}
    assert {c.conversation_id for c in chosen if c.harm_category == "y"} >= {"a5"}  # the earlier run first
    assert all(c.conversation_id.startswith("a") for c in chosen if c.harm_category == "x")
    assert len(pick([first], per_tier=8)) == 6  # short: everything there is


def test_assemble_leaves_out_near_duplicates(cfg, no_ollama, tmp_path):
    from dmmod.assemble import assemble
    from dmmod.filter import near_duplicates
    no_ollama()
    generate.generate(cfg)
    first = generate.open_run(cfg).dir
    convs, _ = generate.load_run(first)
    copy = convs[0].model_copy(deep=True)
    copy.conversation_id = "near-copy"
    copy.turns[-1].text += " ok"
    second = tmp_path / "second_run"
    second.mkdir()
    (second / "conversations.shard0of1.jsonl").write_text(copy.model_dump_json() + "\n")
    assert near_duplicates(convs, cfg) == {}  # the fake run's own conversations are all different
    m = assemble([first, second], per_tier=100, out=tmp_path / "corpus", cfg=cfg)
    assert m["near_duplicates_left_out"] == 1 and m["runs"]["second_run"]["used"] == 0
    row = json.loads((tmp_path / "corpus" / "near_duplicates.jsonl").read_text())
    assert row["left_out"] == "near-copy" and row["kept"] == convs[0].conversation_id and row["jaccard"] > 0.9
    assert m["total"] == 20 and m["short"]
