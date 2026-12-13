#!/bin/bash
# One-time setup on the cluster's login node (needs internet), run from the project root. hpc/run_generation.sh
# runs it for you.
#   bash hpc/setup.sh
#
# It installs uv and the Python environment, installs Ollama into ~/.local/ollama (no root needed), and pulls every
# model the config needs into $OLLAMA_MODELS.
#
# The models are about 35 GB, and home directories often have small quotas. Point OLLAMA_MODELS at a project or
# scratch filesystem the compute nodes can also see, and use the same value when you submit:
#   OLLAMA_MODELS=/path/to/big/disk/ollama-models bash hpc/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.local/ollama/bin:$PATH"
OLLAMA_VERSION=${OLLAMA_VERSION:-0.33.2}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/.ollama/models}
GEN_CONFIG=${GEN_CONFIG:-configs/generation_full.yaml}

if ! command -v uv >/dev/null; then
  echo "== installing uv to ~/.local/bin"; curl -LsSf https://astral.sh/uv/install.sh | sh
fi
echo "== uv sync"; uv sync

if ! "$HOME/.local/ollama/bin/ollama" --version 2>/dev/null | grep -q "$OLLAMA_VERSION"; then
  echo "== installing Ollama $OLLAMA_VERSION to ~/.local/ollama"
  mkdir -p "$HOME/.local/ollama"
  base=https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION
  # the release archive format has changed over time, so try .tar.zst, then .tgz
  if curl -fsSL "$base/ollama-linux-amd64.tar.zst" -o /tmp/ollama-$$.tar.zst 2>/dev/null; then
    tar --use-compress-program=unzstd -xf /tmp/ollama-$$.tar.zst -C "$HOME/.local/ollama"
  else
    curl -fsSL "$base/ollama-linux-amd64.tgz" | tar -xz -C "$HOME/.local/ollama"
  fi
  rm -f /tmp/ollama-$$.tar.zst
fi
ollama --version

source hpc/cfg.sh
MODELS=$(uv run python -m dmmod --config "$GEN_CONFIG" models)   # generators + judge
echo "== pulling into $OLLAMA_MODELS: $MODELS"
mkdir -p "$OLLAMA_MODELS"
df -h "$OLLAMA_MODELS" | tail -1
PORT=$(free_port)
OLLAMA_HOST=127.0.0.1:$PORT ollama serve > /tmp/ollama-setup-$$.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -fs "http://127.0.0.1:$PORT/api/tags" >/dev/null && break; sleep 1; done
for m in $MODELS; do OLLAMA_HOST=127.0.0.1:$PORT ollama pull "$m"; done
OLLAMA_HOST=127.0.0.1:$PORT ollama list
echo "== done. Submit with:  OLLAMA_MODELS=$OLLAMA_MODELS bash hpc/generate.sh"
