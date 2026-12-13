#!/bin/bash
# Judge a finished run's relabeled turns again with the stricter prompt, then summarize. The conversation files
# aren't changed; the verdicts go in rejudge.shard*.jsonl next to them.
# On the login node, in the project root:
#   bash hpc/rejudge.sh                                   # configs/generation_full.yaml
#   GEN_CONFIG=configs/other.yaml bash hpc/rejudge.sh
# Running it again continues where it stopped. REPORT_WEBHOOK and RELEASE_JOB work as in hpc/generate.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export GEN_CONFIG=${GEN_CONFIG:-configs/generation_full.yaml}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/.ollama/models}
mkdir -p hpc/logs
source hpc/cfg.sh
env_or_dotenv REPORT_WEBHOOK
uv run python -m dmmod --config "$GEN_CONFIG" check
uv run pytest -q
echo "relabeled turns to judge again: $(uv run python -m dmmod --config "$GEN_CONFIG" rejudge --todo)"

REJ=$(sbatch --parsable --export=ALL hpc/rejudge.slurm)
echo "rejudge:   $REJ (log hpc/logs/dm-rejudge-$REJ.out)"
SUM=$(sbatch --parsable --dependency=afterok:"$REJ" --kill-on-invalid-dep=yes --export=ALL hpc/summarize.slurm)
echo "summarize: $SUM"
REL=
if [ -n "${RELEASE_JOB:-}" ]; then
  REL=$(sbatch --parsable --dependency=afterok:"$SUM" --kill-on-invalid-dep=yes \
        --export=ALL,GEN_JOB="$REJ",SUM_JOB="$SUM" hpc/release.slurm)
  echo "release:   $REL"
fi
if [ -n "${REPORT_WEBHOOK:-}" ]; then
  REP=$(sbatch --parsable --dependency=afterany:"${REL:-$SUM}" \
        --export=ALL,GEN_JOB="$REJ",SUM_JOB="$SUM",REL_JOB="$REL" hpc/report.slurm)
  echo "report:    $REP"
fi
