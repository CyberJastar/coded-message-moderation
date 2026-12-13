#!/bin/bash
# Submit a generation run from the cluster's login node, in the project root (run hpc/setup.sh once first):
#   bash hpc/generate.sh                   # generate on one GPU, then summarize
#   CHAIN=4 bash hpc/generate.sh           # allow up to 4 x 24 h of generation (default 3)
#   SHARDS=2 bash hpc/generate.sh          # split across 2 GPUs (default: hpc.shards in the config)
#   REPORT_WEBHOOK=<url> bash hpc/generate.sh   # post how the run ended to a webhook (see hpc/report.sh)
#   RELEASE_JOB=1 bash hpc/generate.sh     # publish the finished run as a GitHub release (needs write access)
#   GEN_CONFIG=configs/other.yaml bash hpc/generate.sh
#   AFTER=12345 bash hpc/generate.sh       # wait for job 12345 to end before generating
#   GEN_JOB_FILE=f bash hpc/generate.sh    # write the last generate job's id to f, for a later AFTER
#
# Usually you'd run hpc/run_generation.sh instead, which clones or updates the repo and runs the setup first.
# The finished run ends up in data/raw/<run_name>_s<seed>/. Resubmitting continues where the last run stopped; change
# run_name in the config for a fresh run.
#
# Generation runs as a chain of CHAIN jobs, each starting when the one before it ends. A full run takes longer than
# one job's 24-hour limit, so when a job times out the next one picks up where it left off; a job with nothing left to
# do exits right away. The summarize job runs after the last one.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export GEN_CONFIG=${GEN_CONFIG:-configs/generation_full.yaml}
source hpc/cfg.sh
env_or_dotenv REPORT_WEBHOOK   # just the URL, to decide whether to queue the report; that job reads the token itself
SHARDS=${SHARDS:-$(cfg_get "$GEN_CONFIG" hpc.shards)}
CHAIN=${CHAIN:-3}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/.ollama/models}
[ -d "$OLLAMA_MODELS" ] || { echo "$OLLAMA_MODELS missing: run hpc/setup.sh first (same OLLAMA_MODELS)"; exit 1; }
mkdir -p hpc/logs

# Catch problems here on the login node, rather than in a queued GPU job
uv run python -m dmmod --config "$GEN_CONFIG" check
uv run pytest -q

GENS=()
GEN=${AFTER:-}   # each job waits for the one before it; the first waits for AFTER, if given
for link in $(seq "$CHAIN"); do
  DEP=${GEN:+--dependency=afterany:$GEN}
  # shellcheck disable=SC2086  # DEP is one word or empty
  GEN=$(sbatch --parsable --array=0-$((SHARDS - 1)) $DEP --export=ALL hpc/generate.slurm)
  GENS+=("$GEN")
done
[ -n "${GEN_JOB_FILE:-}" ] && echo "$GEN" > "$GEN_JOB_FILE"
GEN_JOBS=$(IFS=:; echo "${GENS[*]}")   # colon-separated, since sbatch --export splits on commas
echo "generate: $GEN_JOBS ($CHAIN links x $SHARDS shard(s); logs hpc/logs/dm-generate-<job>_<i>.out)"
SUM=$(sbatch --parsable --dependency=afterany:"$GEN" --export=ALL hpc/summarize.slurm)
echo "summarize: $SUM (after every shard ends; log hpc/logs/dm-summarize-$SUM.out)"
REL=
if [ -n "${RELEASE_JOB:-}" ]; then
  # if summarize fails, cancel the release instead of leaving it pending forever, so the report job still runs
  REL=$(sbatch --parsable --dependency=afterok:"$SUM" --kill-on-invalid-dep=yes \
        --export=ALL,GEN_JOB="$GEN_JOBS",SUM_JOB="$SUM" hpc/release.slurm)
  echo "release:   $REL (after summarize succeeds, if every plan is done; log hpc/logs/dm-release-$REL.out)"
fi
if [ -n "${REPORT_WEBHOOK:-}" ]; then
  REP=$(sbatch --parsable --dependency=afterany:"${REL:-$SUM}" \
        --export=ALL,GEN_JOB="$GEN_JOBS",SUM_JOB="$SUM",REL_JOB="$REL" hpc/report.slurm)
  echo "report:    $REP (POSTs how the chain ended to REPORT_WEBHOOK; log hpc/logs/dm-report-$REP.out)"
fi
echo "run folder: $(run_dir_of "$GEN_CONFIG")"
