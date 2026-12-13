"""Metrics checked against hand-computed examples."""
import pytest

from dmmod import evaluate


def test_threshold_keeps_fpr_at_or_below_target():
    benign = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    t = evaluate.threshold_at_fpr(benign, 0.1)   # one of ten may be flagged
    assert t == 0.9 and sum(b > t for b in benign) == 1
    assert evaluate.threshold_at_fpr(benign, 0.0) == 0.95


def test_average_precision_by_hand():
    # ranked: + - + -  -> (1/1 + 2/3) / 2
    assert evaluate.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx((1 + 2 / 3) / 2)
    assert evaluate.average_precision([0, 0], [0.1, 0.2]) is None


def rec(cid, tier, labels):
    harmful = [i for i, y in enumerate(labels) if y]
    return {"conversation_id": cid, "tier": tier, "label": int(bool(harmful)),
            "first_harmful_turn": harmful[0] if harmful else None,
            "turns": [{"turn": i, "label": y, "train": True} for i, y in enumerate(labels)]}


def test_conversation_recall_fpr_and_latency():
    val = [rec("v0", 0, [0, 0]), rec("v1", 0, [0, 0])]
    test = [rec("h1", 2, [0, 0, 1, 1]), rec("h2", 2, [0, 1, 0]), rec("b1", 0, [0, 0])]
    s = {("v0", 0): .1, ("v0", 1): .2, ("v1", 0): .3, ("v1", 1): .4,
         ("h1", 0): .1, ("h1", 1): .6, ("h1", 2): .9, ("h1", 3): .2,   # flagged at turn 1, one before turn 2
         ("h2", 0): .1, ("h2", 1): .3, ("h2", 2): .2,                   # never above the threshold
         ("b1", 0): .5, ("b1", 1): .1}                                  # a false positive
    thr = evaluate.thresholds(val, s, [0.0])
    assert thr["0.0"] == {"turn": .4, "conv": .4}
    m = evaluate.metrics(test, s, thr)["at_fpr"]["0.0"]
    assert m["conv_recall"] == .5 and m["conv_fpr"] == 1.0
    assert m["latency"] == [-1] and m["never_flagged"] == .5
    assert m["turn_recall"] == pytest.approx(1 / 3)   # of h1:2, h1:3, h2:1 only h1:2 (.9) is above .4


def test_experiments_start_from_the_baseline_and_controls_match_their_experiment(monkeypatch):
    from dmmod import train
    cfg = train.load_train_config("configs/train/windowed_w10.yaml")
    assert cfg["window"] == 10 and cfg["model"].startswith("answerdotai")   # extends encoder.yaml
    assert train.run_dir(cfg, "c", 0).parts[-3:] == ("windowed-w10", "experiment_c", "seed_0")
    assert train.run_dir(cfg, "baseline", 0).parts[-2] == "baseline"
    assert [train.model_number(cfg, e) for e in train.EXPERIMENTS] == [3, 6, 9, 11, 13]
    single = train.load_train_config("configs/train/single.yaml")
    assert single["mode"] == "single" and train.model_number(single, "b") == 7
    rec = lambda cid, n: {"conversation_id": cid, "turns": [{"turn": i, "role": "parent", "text": "x", "label": 0,
                                                             "train": True} for i in range(n)]}
    files = {"train_pool_overt": [rec("o", 4)], "train_pool_coded": [rec("c", 3)], "train_tier4": [rec("t", 5)],
             "train_pool_overt_extra": [rec("e", 2)]}
    monkeypatch.setattr(train, "load", lambda split, f: files[f])
    cfg["replay"] = 0.5
    data = {e: train.experiment_data(cfg, train.experiment_spec(cfg, e), 0) for e in train.EXPERIMENTS}
    assert len(data["baseline"]) == 4
    assert len(data["a"]) == len(data["b"]) == 3 + 3        # 3 coded turns, and as many replayed (replay 0.5)
    assert len(data["c"]) == len(data["d"]) == 8 + 8        # 3 coded + 5 tier 4 turns, and as many replayed
    assert sum(e["id"][0] == "e" for e in data["d"]) == 8  # D's main part: 8 drawn from the 2 extra turns, repeats
    assert not any(e["id"][0] == "t" for e in data["a"] + data["b"] + data["d"])
