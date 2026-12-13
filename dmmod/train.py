"""Training and evaluating the turn-level classifier: the baseline and Experiments A-D.

    python -m dmmod train --experiment baseline --seed 0     (then a b c d, which start from that seed's baseline)

Each example is one turn, "<role>: <text>". In windowed mode the previous few turns come first as context. Turns
marked train=false are left out of training and evaluation.

- Baseline: the base model trained on the overt pool (tiers 0-1).
- A: continues from the baseline on the coded pool (tiers 2-3). C: the coded pool plus tier 4.
- B and D are the controls for A and C: the same amount of extra training, but on more overt data.
Every experiment also mixes in some overt examples so the model keeps what the baseline learned.

    runs/<split>/<run>/<baseline | experiment_<x>>/seed_<n>/
      config.json  train.json (examples, loss per epoch, time)  metrics.json  scores.jsonl  model/ (experiments in
      save_checkpoints)
"""
import json
import random
import time
from pathlib import Path

import yaml

from . import paths
from .evaluate import metrics, thresholds
from .splits import FILES, load, verify

TEST_FILES = [f for f in FILES if f.startswith("test_")]


def load_train_config(path: str | Path = paths.CONFIGS / "train" / "encoder.yaml", **over) -> dict:
    """A config can name a base file with `extends:` (relative to it) and override only what differs."""
    path = paths.resolve(path)
    cfg = yaml.safe_load(path.read_text())
    if base := cfg.pop("extends", None):
        cfg = {**load_train_config(path.parent / base), **cfg}
    cfg.update({k: v for k, v in over.items() if v is not None})
    return cfg


def run_name(cfg: dict) -> str:
    """The run's folder name under runs/<split>/: the config's `name` if it has one, otherwise its mode."""
    return cfg.get("name") or cfg["mode"]


EXPERIMENTS = ["baseline", "a", "b", "c", "d"]


def folder(exp: str) -> str:
    """baseline -> baseline, a -> experiment_a"""
    return exp if exp == "baseline" else f"experiment_{exp}"


def label(exp: str) -> str:
    """baseline -> Baseline, a -> Experiment A"""
    return "Baseline" if exp == "baseline" else f"Experiment {exp.upper()}"


def model_number(cfg: dict, exp: str) -> int | None:
    """The model number for this run's experiment, from model_numbers in the config."""
    return cfg.get("model_numbers", {}).get(run_name(cfg), {}).get(exp)


def run_dir(cfg: dict, exp: str, seed: int) -> Path:
    """Where one experiment's results for one seed go."""
    return paths.resolve(cfg["out_dir"]) / cfg["split"] / run_name(cfg) / folder(exp) / f"seed_{seed}"


def line(t: dict) -> str:
    """A turn as the classifier sees it: "<role>: <text>"."""
    return f"{t['role']}: {t['text']}"


def examples(records: list[dict], cfg: dict, trainable_only: bool = True) -> list[dict]:
    """Turn split records into classifier examples, with the previous turns as context in windowed mode."""
    out = []
    for r in records:
        for i, t in enumerate(r["turns"]):
            if trainable_only and not t["train"]:
                continue
            ctx = r["turns"][max(0, i - cfg["window"]):i] if cfg["mode"] == "windowed" else []
            out.append({"id": (r["conversation_id"], t["turn"]), "context": "\n".join(map(line, ctx)),
                        "text": line(t), "label": t["label"]})
    return out


def draw(pool: list, n: int, rng: random.Random) -> list:
    """Draw n items from the pool: without repeats if it's big enough, otherwise all of it plus some repeats."""
    if n <= len(pool):
        return rng.sample(pool, n)
    return pool + [rng.choice(pool) for _ in range(n - len(pool))]


def experiment_spec(cfg: dict, exp: str) -> dict:
    """An experiment's settings from the config's `experiments:` section (see train() for what they mean)."""
    return {"name": exp, **cfg["experiments"][exp]}


def experiment_data(cfg: dict, spec: dict, seed: int) -> list[dict]:
    """The training examples for one experiment and seed."""
    split = cfg["split"]
    pooled = lambda files: [e for f in files for e in examples(load(split, f), cfg)]
    main = pooled(spec["pools"])
    # The seed string uses the old experiment letters, so rerunning gives exactly the same examples as the
    # finished runs.
    rng = random.Random(f"{seed}:{'c' if spec.get('size_match') else 'b'}")
    if spec.get("size_match"):
        main = draw(main, len(pooled(spec["size_match"])), rng)
    replay = spec.get("replay", cfg["replay"])
    n_replay = round(replay / (1 - replay) * len(main))
    if not n_replay:
        return main
    return main + draw(pooled([spec.get("replay_from", "train_pool_overt")]), n_replay, rng)


def device():
    """CUDA if there is one, then Apple's MPS, then the CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Encoder:
    """Tokenizer + sequence classifier, with batching for training and scoring."""

    def __init__(self, init: str, cfg: dict):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.cfg, self.dev = cfg, device()
        self.tok = AutoTokenizer.from_pretrained(init)
        self.tok.truncation_side = "left"  # cut the context's oldest turns first
        self.model = AutoModelForSequenceClassification.from_pretrained(init, num_labels=2).to(self.dev)

    def batch(self, exs: list[dict]):
        # MPS compiles a new kernel for every input shape and memory keeps growing, so pad to a multiple of 64 to
        # limit the number of shapes. CUDA uses plain padding.
        pad = {"pad_to_multiple_of": 64} if self.dev.type == "mps" else {}
        if self.cfg["mode"] == "windowed":
            enc = self.tok([e["context"] for e in exs], [e["text"] for e in exs], truncation="only_first",
                           max_length=self.cfg["max_len"], padding=True, return_tensors="pt", **pad)
        else:
            enc = self.tok([e["text"] for e in exs], truncation=True, max_length=self.cfg["max_len"],
                           padding=True, return_tensors="pt", **pad)
        return {k: v.to(self.dev) for k, v in enc.items()}

    def autocast(self):
        import contextlib
        import torch
        return (torch.autocast("cuda", dtype=torch.bfloat16) if self.dev.type == "cuda"
                else contextlib.nullcontext())

    def fit(self, exs: list[dict], epochs: int, seed: int) -> list[float]:
        import torch
        from transformers import get_linear_schedule_with_warmup
        bs, accum = self.cfg["batch_size"], self.cfg.get("grad_accum", 1)  # effective batch: bs * accum
        steps = epochs * ((len(exs) + bs * accum - 1) // (bs * accum))
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
        sched = get_linear_schedule_with_warmup(opt, int(self.cfg["warmup_ratio"] * steps), steps)
        rng, losses = random.Random(seed), []
        self.model.train()
        for ep in range(epochs):
            order = list(exs)
            rng.shuffle(order)
            total, n = 0.0, 0
            for i in range(0, len(order), bs * accum):
                step = order[i:i + bs * accum]
                for j in range(0, len(step), bs):
                    chunk = step[j:j + bs]
                    labels = torch.tensor([e["label"] for e in chunk], device=self.dev)
                    with self.autocast():
                        loss = self.model(**self.batch(chunk), labels=labels).loss
                    (loss * len(chunk) / len(step)).backward()
                    total, n = total + loss.item() * len(chunk), n + len(chunk)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            losses.append(total / n)
            print(f"  epoch {ep + 1}/{epochs}: loss {losses[-1]:.4f}", flush=True)
        return losses

    def score(self, exs: list[dict]) -> dict:
        import torch
        self.model.eval()
        out, bs = {}, self.cfg["eval_batch_size"]
        with torch.no_grad():
            for i in range(0, len(exs), bs):
                chunk = exs[i:i + bs]
                with self.autocast():
                    logits = self.model(**self.batch(chunk)).logits.float()
                p = torch.softmax(logits, -1)[:, 1].tolist()
                out.update({e["id"]: s for e, s in zip(chunk, p)})
        return out

    def save(self, path: Path):
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)


def set_seed(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_experiment(cfg: dict, spec: dict, seed: int) -> dict:
    """Train one experiment for one seed, then score the validation and test sets."""
    manifest = verify(cfg["split"])  # refuse to train if the split files changed after they were frozen
    exp = spec["name"]
    out = run_dir(cfg, exp, seed)
    out.mkdir(parents=True, exist_ok=True)
    start = spec.get("start_from", "baseline")
    init = cfg["model"] if start == "pretrained" else run_dir(cfg, start, seed) / "model"
    if start != "pretrained" and not Path(init).exists():
        raise SystemExit(f"{label(exp)} starts from {label(start)}'s model; train it first: {paths.rel(init)} missing")
    epochs = spec.get("epochs") or cfg["epochs"][exp]
    (out / "config.json").write_text(json.dumps({**cfg, "experiment": exp, "spec": spec, "seed": seed,
                                                 "init": str(init), "split_sha256": {f: m["sha256"] for f, m in
                                                                                     manifest["files"].items()}},
                                                indent=2) + "\n")
    set_seed(seed)
    data = experiment_data(cfg, spec, seed)
    print(f"{label(exp)} seed {seed}: {len(data)} training turns ({sum(e['label'] for e in data)} harmful), "
          f"from {init}", flush=True)
    enc = Encoder(str(init), cfg)
    t0 = time.time()
    losses = enc.fit(data, epochs, seed)
    train_s = time.time() - t0
    (out / "train.json").write_text(json.dumps({"examples": len(data), "harmful": sum(e["label"] for e in data),
                                                "loss": losses, "seconds": round(train_s, 1),
                                                "device": str(enc.dev)}, indent=2) + "\n")
    if spec.get("save_model", exp in cfg.get("save_checkpoints", [])):
        enc.save(out / "model")

    sets = {"val": load(cfg["split"], "val"), **{f: load(cfg["split"], f) for f in TEST_FILES}}
    scores = {}
    for name in sets:
        todo = [e for e in examples(sets[name], cfg, trainable_only=False) if e["id"] not in scores]
        scores.update(enc.score(todo))
    thr = thresholds(sets["val"], scores, cfg["fpr"])
    result = {"experiment": exp, "seed": seed, "mode": cfg["mode"], "run": run_name(cfg), "model": cfg["model"],
              "thresholds": thr,
              "sets": {name: metrics(recs, scores, thr) for name, recs in sets.items()}}
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "scores.jsonl").open("w") as f:
        for (cid, turn), s in scores.items():
            f.write(json.dumps({"conversation_id": cid, "turn": turn, "score": round(s, 6)}) + "\n")
    print(f"  done in {train_s:.0f}s -> {paths.rel(out)}", flush=True)
    return result


def train(name: str, runs: list[dict], pools: list[str], start_from: str = "baseline",
          size_match: list[str] | None = None, replay: float = 0.25, replay_from: str = "train_pool_overt",
          epochs: int = 3, seeds: list[int] = (0,), save_model: bool = False, skip_done: bool = True) -> dict:
    """Train and evaluate one experiment for each run (input setup) and seed. Returns {run: {seed: metrics}}.

    name        the experiment's folder: <out_dir>/<split>/<run>/<baseline | experiment_<name>>/seed_<n>/
    runs        training configs (load_train_config): model, input mode, context window, batch size, ...
    pools       split files to train on, e.g. ["train_pool_coded"]
    start_from  "pretrained" (the config's base model) or the experiment whose saved model to continue from
    size_match  split files whose example count the pools are drawn to (with repeats if the pools are smaller): a
                control experiment, the same amount of training as the one it controls but with other data
    replay      share of the training examples drawn from `replay_from`, so the model keeps what it already learned
    epochs      passes over the training examples
    save_model  keep the trained model, for experiments that start from it
    skip_done   load a finished seed's metrics.json instead of retraining (an interrupted notebook picks up again)
    """
    spec = {"name": name, "start_from": start_from, "pools": list(pools), "size_match": list(size_match or []),
            "replay": replay, "replay_from": replay_from, "epochs": epochs, "save_model": save_model}
    out = {}
    for cfg in runs:
        for seed in seeds:
            done = run_dir(cfg, name, seed) / "metrics.json"
            if skip_done and done.exists():
                print(f"{label(name)} {run_name(cfg)} seed {seed}: finished earlier, loading {paths.rel(done)}")
                result = json.loads(done.read_text())
            else:
                result = run_experiment(cfg, spec, seed)
            out.setdefault(run_name(cfg), {})[seed] = result
    return out


def summary_lines(result: dict, fpr: str = "0.05") -> list[str]:
    rows = [f"{'set':22} {'conv rec':>8} {'conv fpr':>8} {'turn rec':>8} {'turn AP':>8} {'never':>6} {'lat':>5}"]
    fmt = lambda x, p=True: "   -   " if x is None else (f"{x:7.1%}" if p else f"{x:7.2f}")
    for name, m in result["sets"].items():
        a = m["at_fpr"][fpr]
        rows.append(f"{name:22} {fmt(a['conv_recall']):>8} {fmt(a['conv_fpr']):>8} {fmt(a['turn_recall']):>8} "
                    f"{fmt(m['turn_pr_auc'], False):>8} {fmt(a['never_flagged']):>6} "
                    f"{fmt(a['latency_mean'], False):>5}")
    return rows
