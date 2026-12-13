#!/bin/bash
# Generate the full corpus on the cluster: clone or update the repo, set up the environment, Ollama and the models,
# then submit the generation jobs (hpc/setup.sh, then hpc/generate.sh).
#
# Run it on the login node (it needs internet for git, uv, Ollama and the model downloads):
#
#   git clone https://github.com/CyberJastar/coded-message-moderation.git && cd coded-message-moderation
#   bash hpc/run_generation.sh       # uses this clone (and updates it with git pull)
#
# Or copy the script on its own and run  bash run_generation.sh [WORKDIR]  to clone into WORKDIR (default
# $HOME/coded-message-moderation). REPO=<owner>/<name> clones a different copy, such as your fork.
#
# A GitHub login is optional. With one (gh auth login, or GH_TOKEN), cloning goes through the GitHub CLI and works for
# private repositories too; without one, plain git clones a public repository.
#
# The models are about 35 GB. If your home quota is small, put them on a bigger filesystem the compute nodes can see:
#   OLLAMA_MODELS=/path/to/big/disk/ollama-models bash run_generation.sh
# Other settings are passed through to hpc/generate.sh, e.g. CHAIN=4, GEN_CONFIG=configs/other.yaml,
# REPORT_WEBHOOK=<url> or RELEASE_JOB=1.
#
# Running it again updates the clone and resubmits; conversations already written are skipped. The finished run ends
# up in data/raw/<run_name>_s<seed>/ under WORKDIR.
set -euo pipefail
REPO=${REPO:-CyberJastar/coded-message-moderation}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -d "$HERE/../.git" ]; then CLONE=$(cd "$HERE/.." && pwd); else CLONE=$HOME/coded-message-moderation; fi
WORKDIR=${1:-$CLONE}   # this clone, or $HOME/coded-message-moderation when the script was copied on its own
export PATH="$HOME/.local/bin:$PATH"
export GIT_TERMINAL_PROMPT=0; unset SSH_ASKPASS  # fail with a message instead of asking for a password
USE_GH=
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then USE_GH=1; fi
PRIVATE_HINT="if $REPO is private, log in first: gh auth login (or export GH_TOKEN)"
if ! command -v uv >/dev/null; then
  echo "installing uv to ~/.local/bin"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"
fi

if [ -d "$WORKDIR/.git" ]; then
  if [ -n "$USE_GH" ]; then
    # git itself has no GitHub login; borrow gh's for this one command (nothing is written to ~/.gitconfig)
    git -C "$WORKDIR" -c credential.helper= -c credential.helper='!gh auth git-credential' pull --ff-only
  else
    git -C "$WORKDIR" pull --ff-only || { echo "git pull failed; $PRIVATE_HINT"; exit 1; }
  fi
elif [ -n "$USE_GH" ]; then
  gh repo clone "$REPO" "$WORKDIR"
else
  git clone "https://github.com/$REPO.git" "$WORKDIR" || { echo "git clone failed; $PRIVATE_HINT"; exit 1; }
fi
cd "$WORKDIR"
echo "== $(git log -1 --format='%h %s')"

bash hpc/setup.sh
bash hpc/generate.sh
