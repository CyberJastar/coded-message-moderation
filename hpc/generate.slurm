#!/bin/bash
# Generate on one GPU: start several Ollama servers for the generator and one for the judge, then run
#   python -m dmmod generate --shard i/n --route GENERATOR=url,url,... --route JUDGE=url
# Usually submitted by hpc/generate.sh.
#
# Why several servers: Ollama runs Qwen 3.x models one request at a time, which leaves the GPU mostly idle. A few
# servers sharing the GPU can work in parallel, and the client sends each request to the least busy one. The job's
# CPUs are split between the servers (--num-thread), since otherwise each one grabs every core on the node.
#
# Array tasks split the plans between them, but the default is a single task, so the run stays on one GPU. A job
# with nothing left to do exits before starting any servers.
#SBATCH --job-name=dm-generate
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=hpc/logs/%x-%A_%a.out
# Your cluster's settings: uncomment and fill these in (##SBATCH lines are ignored), or set SBATCH_PARTITION /
# SBATCH_ACCOUNT / SBATCH_QOS before submitting.
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --qos=<qos>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export PATH="$HOME/.local/bin:$HOME/.local/ollama/bin:$PATH"
export UV_NO_SYNC=1   # use the environment hpc/setup.sh built; never re-sync mid-job
unset VIRTUAL_ENV
export GEN_CONFIG=${GEN_CONFIG:-configs/generation_full.yaml}
export SHARD_INDEX=${SLURM_ARRAY_TASK_ID:-0}
export SHARD_COUNT=${SLURM_ARRAY_TASK_COUNT:-1}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/.ollama/models}
mkdir -p hpc/logs
source hpc/cfg.sh
TAG=${SLURM_ARRAY_JOB_ID:-local}_$SHARD_INDEX
HEAD="shard $((SHARD_INDEX + 1))/$SHARD_COUNT"

TODO=$(uv run python -m dmmod --config "$GEN_CONFIG" todo --shard "$SHARD_INDEX/$SHARD_COUNT")
if [ "$TODO" = 0 ]; then
  echo "$(date -Is) | $HEAD | nothing left to generate; exiting"
  exit 0
fi

WORKERS=$(cfg_get "$GEN_CONFIG" run.workers)
N_GEN=$(cfg_get "$GEN_CONFIG" hpc.generator_servers)
GENERATORS=$(cfg_get "$GEN_CONFIG" models.pool)   # space-separated names
JUDGE=$(cfg_get "$GEN_CONFIG" judge.model)
echo "$(date -Is) | $HEAD | $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-?} $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "$TODO plans to do | $WORKERS workers | $N_GEN generator servers ($GENERATORS) + 1 judge server ($JUDGE)"

PIDS=()
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 60 > "hpc/logs/gpu-$TAG.csv" &
PIDS+=($!)
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT

GEN_URLS=()
for k in $(seq "$N_GEN"); do
  start_server "gen$k" 1   # one slot each: these models run one request at a time anyway
  GEN_URLS+=("$SERVER_URL")
done
start_server judge "$WORKERS"
JUDGE_URL=$SERVER_URL
ROUTES=()
for model in $GENERATORS; do ROUTES+=(--route "$model=$(IFS=,; echo "${GEN_URLS[*]}")"); done
ROUTES+=(--route "$JUDGE=$JUDGE_URL")
echo "routes: ${ROUTES[*]}"
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
THREADS=$(( CPUS / (N_GEN + 1) )); [ "$THREADS" -ge 2 ] || THREADS=2
echo "$CPUS CPUs: $THREADS threads per Ollama runner"

uv run python -m dmmod --config "$GEN_CONFIG" generate --shard "$SHARD_INDEX/$SHARD_COUNT" \
  --ollama-url "$JUDGE_URL" "${ROUTES[@]}" --num-thread "$THREADS"
echo "$(date -Is) | $HEAD finished"
