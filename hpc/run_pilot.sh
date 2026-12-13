#!/bin/bash
# Run the small pilot on the cluster (configs/generation.yaml: 20 conversations on one GPU), using the same jobs as
# the full run. It's worth reading the pilot's conversations before starting the full run.
#
# Run it on the login node, from any folder; it also works copied on its own:
#   OLLAMA_MODELS=/path/to/big/disk/ollama-models bash hpc/run_pilot.sh          # inside a clone
#   OLLAMA_MODELS=/path/to/big/disk/ollama-models bash run_pilot.sh [WORKDIR]     # copied on its own
#
# It's hpc/run_generation.sh with the pilot's config, on one GPU. Running it again resumes the pilot; change run_name
# in configs/generation.yaml for a fresh one. The run ends up in data/raw/<run_name>_s<seed>/ under WORKDIR.
set -euo pipefail
REPO=${REPO:-CyberJastar/coded-message-moderation}
export GEN_CONFIG=${GEN_CONFIG:-configs/generation.yaml}
export SHARDS=${SHARDS:-1}   # the pilot stays on one GPU whatever hpc.shards says
export CHAIN=${CHAIN:-1}   # the pilot finishes well inside one job
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -f "$HERE/run_generation.sh" ]; then
  exec bash "$HERE/run_generation.sh" "$@"  # inside a clone (hpc/)
fi
# copied on its own, so download run_generation.sh from the repo
export PATH="$HOME/.local/bin:$PATH"
RUN_GENERATION=$(mktemp)
trap 'rm -f "$RUN_GENERATION"' EXIT
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
  gh api "repos/$REPO/contents/hpc/run_generation.sh" -H "Accept: application/vnd.github.raw" > "$RUN_GENERATION"
else
  curl -fsSL "https://raw.githubusercontent.com/$REPO/main/hpc/run_generation.sh" -o "$RUN_GENERATION" ||
    { echo "download failed; if $REPO is private, log in first: gh auth login (or export GH_TOKEN)"; exit 1; }
fi
bash "$RUN_GENERATION" "$@"
