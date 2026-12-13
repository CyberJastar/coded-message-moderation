#!/bin/bash
# Train and evaluate one input setup on one GPU: the Baseline, then the experiments that start from it, for every
# seed, and then write its report.
#
# First, once, on the login node in the project root (compute nodes may have no internet):
#   uv sync --group train
#   uv run python -m dmmod fetch-corpus --revision splits-v1     # the corpus and its frozen splits
#   uv run python -c "from transformers import AutoModel; AutoModel.from_pretrained('answerdotai/ModernBERT-base')"
#
# Then one job per input setup:
#   sbatch hpc/train.slurm                                                       # 6-message window: Baseline, A-D
#   sbatch --export=ALL,TRAIN_CONFIG=configs/train/windowed_w10.yaml hpc/train.slurm   # 10-message window
#   sbatch --export=ALL,TRAIN_CONFIG=configs/train/single.yaml,EXPERIMENTS="baseline a b" hpc/train.slurm
#
# Settings: TRAIN_CONFIG (default configs/train/encoder.yaml), EXPERIMENTS (default "baseline a b c d"; C and D aren't
# meant for single-message mode) and SEEDS (default "0 1 2"). Set your cluster's partition, account and QoS with
# SBATCH_PARTITION, SBATCH_ACCOUNT and SBATCH_QOS, or as sbatch flags. On an RTX 4090, training took about 1.3 h with
# the 6-message window, 1.7 h with 10 messages and 15 min for single messages, plus time to score the test sets.
#SBATCH --job-name=dm-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1   # use the environment synced on the login node; never re-sync mid-job
unset VIRTUAL_ENV
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}   # the base model comes from the cache filled on the login node
TRAIN_CONFIG=${TRAIN_CONFIG:-configs/train/encoder.yaml}
EXPERIMENTS=${EXPERIMENTS:-baseline a b c d}
SEEDS=${SEEDS:-0 1 2}
mkdir -p hpc/logs

RUN=$(uv run python -c "from dmmod.train import load_train_config, run_name; print(run_name(load_train_config('$TRAIN_CONFIG')))")
SPLIT=$(uv run python -c "from dmmod.train import load_train_config; print(load_train_config('$TRAIN_CONFIG')['split'])")
echo "$(date -Is) | $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-?} $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "run $RUN ($TRAIN_CONFIG) | split $SPLIT | experiments $EXPERIMENTS | seeds $SEEDS"

# shellcheck disable=SC2086  # EXPERIMENTS and SEEDS are space-separated lists
uv run python -m dmmod train --train-config "$TRAIN_CONFIG" --experiment $EXPERIMENTS --seed $SEEDS
uv run python -m dmmod report --split "$SPLIT" --run "$RUN"
echo "$(date -Is) | done -> runs/$SPLIT/$RUN/, reports/$SPLIT-$RUN/"
