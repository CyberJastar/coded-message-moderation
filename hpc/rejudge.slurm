#!/bin/bash
# Judge a finished run's relabeled turns again with the stricter prompt (python -m dmmod rejudge), on one GPU with
# one judge server. Usually submitted by hpc/rejudge.sh. With the GPU to itself, the judge gets more parallel slots
# than during generation (REJUDGE_WORKERS).
#SBATCH --job-name=dm-rejudge
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=hpc/logs/%x-%j.out
# Your cluster's settings: uncomment and fill these in (##SBATCH lines are ignored), or set SBATCH_PARTITION /
# SBATCH_ACCOUNT / SBATCH_QOS before submitting.
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --qos=<qos>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export PATH="$HOME/.local/bin:$HOME/.local/ollama/bin:$PATH"
export UV_NO_SYNC=1
unset VIRTUAL_ENV
export GEN_CONFIG=${GEN_CONFIG:-configs/generation_full.yaml}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/.ollama/models}
WORKERS=${REJUDGE_WORKERS:-12}
mkdir -p hpc/logs
source hpc/cfg.sh
TAG=${SLURM_JOB_ID:-local}_rejudge

TODO=$(uv run python -m dmmod --config "$GEN_CONFIG" rejudge --todo)
echo "$(date -Is) | $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-?} | $TODO relabeled turns to judge again | $WORKERS workers"
[ "$TODO" = 0 ] && { echo "nothing to do"; exit 0; }

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
JUDGE=$(cfg_get "$GEN_CONFIG" judge.model)
start_server judge "$WORKERS"
THREADS=$(( ${SLURM_CPUS_PER_TASK:-$(nproc)} ))

uv run python -m dmmod --config "$GEN_CONFIG" rejudge --ollama-url "$SERVER_URL" --route "$JUDGE=$SERVER_URL" \
  --workers "$WORKERS" --num-thread "$THREADS"
LEFT=$(uv run python -m dmmod --config "$GEN_CONFIG" rejudge --todo)
echo "$(date -Is) | done; $LEFT left (server errors: run hpc/rejudge.sh again)"
[ "$LEFT" = 0 ]
