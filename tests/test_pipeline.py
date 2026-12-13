"""main.ipynb's building blocks: published splits, resumable training, reports in a chosen folder."""
import json

from dmmod import paths, report, splits, train

TESTS = report.TESTS


def fake_metrics(recall: float) -> dict:
    at = {"conv_recall": recall, "conv_fpr": 0.05, "turn_recall": recall, "turn_fpr": 0.05, "latency_mean": 1.0,
          "never_flagged": 1 - recall}
    return {"seed": 0, "thresholds": {}, "sets": {t: {"turn_pr_auc": 0.9, "conversations": 10, "turns": 50,
                                                       "at_fpr": {"0.05": at}} for t in TESTS}}


def write_runs(root, runs: dict):
    """runs: {run: {experiment: recall}} -> <root>/v1/<run>/<folder>/seed_0/metrics.json"""
    for run, exps in runs.items():
        for exp, recall in exps.items():
            d = root / "v1" / run / train.folder(exp) / "seed_0"
            d.mkdir(parents=True)
            (d / "metrics.json").write_text(json.dumps(fake_metrics(recall)))


def test_split_dir_falls_back_to_the_published_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "CORPUS", tmp_path / "data" / "corpus")
    assert splits.split_dir("v1") == tmp_path / "data" / "splits" / "v1"   # neither exists: the local path
    (tmp_path / "data" / "corpus" / "splits" / "v1").mkdir(parents=True)
    assert splits.split_dir("v1") == tmp_path / "data" / "corpus" / "splits" / "v1"
    (tmp_path / "data" / "splits" / "v1").mkdir(parents=True)
    assert splits.split_dir("v1") == tmp_path / "data" / "splits" / "v1"   # a local build wins


def test_train_runs_each_run_and_seed_and_skips_finished_ones(tmp_path, monkeypatch):
    write_runs(tmp_path, {"windowed": {"a": 0.9}})
    trained = []
    monkeypatch.setattr(train, "run_experiment",
                        lambda cfg, spec, seed: trained.append((cfg["mode"], seed, spec["pools"])) or {})
    cfgs = [train.load_train_config(f"configs/train/{c}.yaml", out_dir=str(tmp_path))
            for c in ("single", "encoder")]
    out = train.train("a", runs=cfgs, pools=["train_pool_coded"], seeds=[0, 1])
    assert trained == [("single", 0, ["train_pool_coded"]), ("single", 1, ["train_pool_coded"]),
                       ("windowed", 1, ["train_pool_coded"])]   # windowed seed 0 finished earlier
    assert out["windowed"][0]["sets"]["test_tier1"]["at_fpr"]["0.05"]["conv_recall"] == 0.9


def test_train_spells_out_the_same_experiments_as_the_config():
    cfg = train.load_train_config("configs/train/encoder.yaml")
    # what main.ipynb passes to train() for B, and what the command line reads from encoder.yaml
    notebook_b = {"name": "b", "start_from": "baseline", "pools": ["train_pool_overt_extra"],
                  "size_match": ["train_pool_coded"], "replay": 0.25, "replay_from": "train_pool_overt"}
    config_b = train.experiment_spec(cfg, "b")
    assert {k: config_b.get(k, notebook_b[k]) for k in notebook_b} == notebook_b


def test_reports_go_to_the_chosen_folder(tmp_path):
    runs = tmp_path / "runs"
    write_runs(runs, {"windowed": {"baseline": 0.7, "a": 0.9, "b": 0.8}, "single": {"baseline": 0.6, "a": 0.7}})
    rep = report.write_report("v1", "windowed", out_dir=str(runs), report_dir=str(tmp_path / "rep"))
    assert rep == tmp_path / "rep" / "v1-windowed" and (rep / "summary.md").exists()
    text = report.results_tables(str(runs), str(tmp_path / "rep"), "v1")
    assert (tmp_path / "rep" / "results.md").read_text() == text
    assert "| Tier 1 | 70.0 ± 0.0 | 90.0 ± 0.0 | 80.0 ± 0.0 | +10.0 ± 0.0 |" in text
    assert "single message" in text and "Tier 4 (distributed)" not in text  # no C/D runs yet
    table = report.experiment_table(str(runs), "v1", "a", minus="baseline")
    assert "Model 4 (single message)" in table and "Model 5 − Model 2" in table
