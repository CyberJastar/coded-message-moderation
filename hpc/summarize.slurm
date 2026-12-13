#!/bin/bash
# Summarize every shard of the run into summary.json. hpc/generate.sh queues this to run after all the generate jobs
# end, even if some timed out. It doesn't need a GPU, so give it any partition your account can use.
#SBATCH --job-name=dm-summarize
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=hpc/logs/%x-%j.out
# Your cluster's settings: uncomment and fill these in (##SBATCH lines are ignored), or set SBATCH_PARTITION /
# SBATCH_ACCOUNT / SBATCH_QOS before submitting.
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --qos=<qos>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export PATH="$HOME/.local/bin:$PATH" UV_NO_SYNC=1
export GEN_CONFIG=${GEN_CONFIG:-configs/generation_full.yaml}
unset VIRTUAL_ENV
uv run python -m dmmod --config "$GEN_CONFIG" summarize | tail -1
echo "summary: $(uv run python -m dmmod --config "$GEN_CONFIG" run-dir)/summary.json"
