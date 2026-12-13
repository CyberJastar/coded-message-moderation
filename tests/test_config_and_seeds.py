import pytest

from dmmod.config import comparable, derive_seed, get, load_config, run_id, tier_cfg
from dmmod.seeds import validate_seeds


def test_full_config_extends_pilot():
    pilot, full = load_config("configs/generation.yaml"), load_config("configs/generation_full.yaml")
    assert full["run_name"] == "full" and full["counts"]["n_harmful_groups"] == 1500
    assert full["conversation"] == pilot["conversation"]  # inherited untouched
    assert full["counts"]["contacts_per_household"] == pilot["counts"]["contacts_per_household"]  # deep merge


def test_runtime_overrides_dont_change_the_run():
    a = load_config("configs/generation.yaml")
    b = load_config("configs/generation.yaml", ollama_url="http://127.0.0.1:9999", workers=32)
    assert b["ollama"]["base_url"] == "http://127.0.0.1:9999" and b["run"]["workers"] == 32
    assert comparable(a) == comparable(b) and run_id(a) == run_id(b)


def test_helpers():
    assert derive_seed(0, "group", 1) == derive_seed(0, "group", 1) != derive_seed(1, "group", 1)
    assert 0 <= derive_seed(0, "x") < 2 ** 31
    assert tier_cfg({"default": [6, 16], 4: [10, 16]}, 4) == [10, 16]
    assert tier_cfg({"default": [6, 16], 4: [10, 16]}, 2) == [6, 16]
    assert get({"a": {"b": 3}}, "a.b") == 3


def test_seed_files_meet_the_spec(cfg, seeds):
    assert validate_seeds(seeds, cfg) == []  # 10+ templates per category, 8+ families, every entity mapped
    assert seeds.style_samples
    # every attribute key the persona prompt formats exists in the pools
    assert {"age_band", "region", "dialect", "education", "temperament"} <= set(seeds.attribute_pools["attributes"])


def test_broken_seeds_raise(cfg, seeds):
    seeds.scenarios["benign"] = [t for t in seeds.scenarios["benign"] if t.get("hard_negative")]
    with pytest.raises(ValueError, match="hard negatives and ordinary"):
        validate_seeds(seeds, cfg)


def test_routes_pick_the_least_busy_server():
    from dmmod.agents import OllamaClient
    from dmmod.config import parse_routes
    routes = parse_routes(["qwen3.8:27b=http://h:1,http://h:2,http://h:3", "gemma3:27b=http://h:4"])
    cfg = load_config("configs/generation.yaml", routes=routes, ollama_url="http://h:4")
    client = OllamaClient(cfg)
    assert client.urls_for("qwen3.8:27b") == ["http://h:1", "http://h:2", "http://h:3"]
    assert client.urls_for("anything-else") == ["http://h:4"]
    taken = [client._acquire("qwen3.8:27b") for _ in range(3)]
    assert sorted(taken) == ["http://h:1", "http://h:2", "http://h:3"]  # one request each before any doubles up
    client._release("http://h:2")
    assert client._acquire("qwen3.8:27b") == "http://h:2"
    with pytest.raises(ValueError):
        parse_routes(["no-urls="])


def test_num_thread_goes_into_the_request_options(monkeypatch):
    from dmmod.agents import OllamaClient
    sent = []

    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"message": {"content": "hi"}}

    cfg = load_config("configs/generation.yaml", num_thread=4)
    client = OllamaClient(cfg)
    monkeypatch.setattr(client.session, "post", lambda url, json, timeout: sent.append(json) or Resp())
    client.chat("m", [{"role": "user", "content": "x"}], temperature=0.1, seed=1, num_predict=5)
    assert sent[0]["options"]["num_thread"] == 4
    client = OllamaClient(load_config("configs/generation.yaml"))
    monkeypatch.setattr(client.session, "post", lambda url, json, timeout: sent.append(json) or Resp())
    client.chat("m", [{"role": "user", "content": "x"}], temperature=0.1, seed=1, num_predict=5)
    assert "num_thread" not in sent[1]["options"]
