#!/bin/bash
# Queue the two runs that fill the corpus up to 7,500 conversations (generation_fill_t03.yaml, then
# generation_fill_t4.yaml), one after the other on the same 2 GPUs. On the login node, in the project root:
#   bash hpc/run_fill.sh
#   OLLAMA_MODELS=/path/to/models bash hpc/run_fill.sh
# Both are queued at once, but the second only starts generating once the first is done. Running it again resumes
# both.
set -euo pipefail
cd "$(dirname "$0")/.."
JOB_FILE=$(mktemp); trap 'rm -f "$JOB_FILE"' EXIT

echo "== fill_t03 (tiers 0-3) =="
GEN_CONFIG=configs/generation_fill_t03.yaml GEN_JOB_FILE="$JOB_FILE" bash hpc/generate.sh
FIRST=$(cat "$JOB_FILE")

echo "== fill_t4 (tier 4), after job $FIRST =="
GEN_CONFIG=configs/generation_fill_t4.yaml AFTER="$FIRST" bash hpc/generate.sh

echo
echo "Queued. Watch with:  squeue -u \$USER"
echo "Releases corpus-fill_t03_s2-... and corpus-fill_t4_s3-... appear on GitHub as each run finishes."
