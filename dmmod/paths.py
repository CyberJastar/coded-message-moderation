"""Where files live. Paths are relative to the project root (the folder that holds dmmod/), not the current
directory, so the notebook, the CLI and the cluster jobs all agree. Set DMMOD_ROOT to use a different root.

    configs/      generation configs (YAML; one config can `extends:` another)
    data/seeds/   persona pools, scenario templates, code families, style samples
    data/raw/     generated runs, one folder per run (not in git)
    data/corpus/  the assembled dataset, also published on Hugging Face (not in git)
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("DMMOD_ROOT", Path(__file__).resolve().parent.parent))
CONFIGS = ROOT / "configs"
DEFAULT_CONFIG = CONFIGS / "generation.yaml"
CORPUS = ROOT / "data" / "corpus"
HF_DATASET = os.environ.get("DMMOD_HF_DATASET", "CyberJastar/coded-message-moderation")


def resolve(path: str | Path) -> Path:
    """Resolve a path from a config: absolute paths as given, relative ones from the project root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def rel(path: Path) -> str:
    """Shorten a path for printing: relative to the project root when it's inside it."""
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def fetch_corpus(revision: str | None = None, repo: str | None = None) -> str:
    """Download the published dataset from Hugging Face into data/corpus/. Use the tag splits-v1 to also get the
    frozen v1 splits and label files."""
    from huggingface_hub import snapshot_download
    repo = repo or HF_DATASET
    path = snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=CORPUS)
    return f"{repo} @ {revision or 'main'} -> {rel(Path(path))}"
