"""Loading configs, plus small helpers used all over (derived seeds, per-tier lookups, run ids)."""
import hashlib
import warnings
from pathlib import Path

import yaml

from . import paths


def deep_merge(base: dict, over: dict) -> dict:
    """Merge `over` into `base`, recursing into nested dicts."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path = paths.DEFAULT_CONFIG, *, ollama_url: str | None = None,
                workers: int | None = None, routes: dict[str, list[str]] | None = None,
                num_thread: int | None = None) -> dict:
    """Load a generation config. A config can `extends:` a base file and override only what's different. The
    keyword arguments override runtime settings, which the cluster jobs use to point at their own Ollama servers."""
    path = paths.resolve(path)
    cfg = yaml.safe_load(path.read_text())
    if base := cfg.pop("extends", None):
        cfg = deep_merge(load_config(path.parent / base), cfg)
    if ollama_url:
        cfg["ollama"]["base_url"] = ollama_url
    if routes:
        cfg["ollama"]["routes"] = {**(cfg["ollama"].get("routes") or {}), **routes}
    if workers:
        cfg["run"]["workers"] = workers
    if num_thread:
        cfg["ollama"]["num_thread"] = num_thread
    return cfg


def parse_routes(specs: list[str] | None) -> dict[str, list[str]]:
    """Parse the CLI's --route arguments ("model=url1,url2") into {model: [url1, url2]}."""
    routes = {}
    for spec in specs or []:
        model, _, urls = spec.partition("=")
        if not model or not urls:
            raise ValueError(f"--route wants MODEL=URL[,URL...], got {spec!r}")
        routes[model] = [u for u in urls.split(",") if u]
    return routes


def get(cfg: dict, dotted: str):
    """Look up a dotted key: "a.b" gives cfg["a"]["b"]."""
    value = cfg
    for key in dotted.split("."):
        value = value[key]
    return value


def comparable(cfg: dict) -> dict:
    """The config without the settings that are allowed to change between shards or resumes of the same run:
    where the models are served, the worker count and the cluster layout."""
    return {k: v for k, v in cfg.items() if k not in ("ollama", "run", "hpc")}


def run_id(cfg: dict) -> str:
    """The run's name. It has no timestamp, so running the same config again resumes the same run."""
    return f"{cfg['run_name']}_s{cfg['seed']}"


def run_dir(cfg: dict) -> Path:
    """The run's folder under data/raw/."""
    return paths.resolve(cfg["paths"]["raw_dir"]) / run_id(cfg)


def derive_seed(seed: int, *parts) -> int:
    """A stable seed derived from the run seed and some identifying parts."""
    h = hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def tier_cfg(table: dict, tier: int):
    """Look up a per-tier config value, falling back to 'default'."""
    return table.get(tier, table.get("default"))


def check_model_families(cfg: dict) -> str:
    """Warn if the generators, the classifier and the judge share a model family. They should all differ, so the
    judge doesn't share the generator's blind spots or the classifier's quirks."""
    gen = {m["family"].lower() for m in cfg["models"]["pool"]}
    clf = {f.lower() for f in cfg["models"]["classifier_families"]}
    judge = cfg["judge"]["family"].lower()
    problems = []
    if clash := gen & clf:
        problems.append(f"generator and classifier share model families: {sorted(clash)}")
    if judge in gen | clf:
        problems.append(f"judge family {judge!r} is also a generator or classifier family")
    for msg in problems:
        warnings.warn(msg)
    return "; ".join(problems) or (f"OK: generator families {sorted(gen)}, judge {judge!r}, "
                                   f"classifier families {sorted(clf)}")


def all_models(cfg: dict) -> list[str]:
    """Every Ollama model a run needs: the generator pool and the judge."""
    return [*dict.fromkeys([m["name"] for m in cfg["models"]["pool"]] + [cfg["judge"]["model"]])]
