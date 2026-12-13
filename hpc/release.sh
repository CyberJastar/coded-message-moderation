#!/bin/bash
# Publish a finished run as a GitHub release of the repository this clone came from: the generation stats as the
# release notes, the run's data as one zip, and the job logs as another.
#
#   bash hpc/release.sh                  # usually queued by hpc/generate.sh
#   DRY_RUN=1 bash hpc/release.sh        # build the zips and notes in data/.release-*/ without publishing
#   FORCE=1 bash hpc/release.sh          # publish even if some plans haven't been generated yet
#
# Reads GEN_CONFIG (default configs/generation_full.yaml), GEN_JOB / SUM_JOB (the job ids whose logs to include) and
# TAG from the environment. Needs internet and a GitHub login with write access (gh auth login, or GH_TOKEN).
# tools/fetch_corpus.sh downloads a release onto your machine.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH" UV_NO_SYNC=1
GEN_CONFIG=${GEN_CONFIG:-configs/generation_full.yaml}
source hpc/cfg.sh
RUN_DIR=$(run_dir_of "$GEN_CONFIG")
RUN_ID=$(basename "$RUN_DIR")
[ -f "$RUN_DIR/summary.json" ] || { echo "$RUN_DIR/summary.json missing: the summarize job didn't run"; exit 1; }

REMAINING=$(uv run python -m dmmod --config "$GEN_CONFIG" totals --field remaining)
if [ "$REMAINING" != 0 ] && [ -z "${FORCE:-}" ]; then
  echo "$RUN_ID: $REMAINING plans not generated yet (shards timed out, or server errors to retry)."
  echo "Resubmit with  bash hpc/generate.sh  (it continues and queues a new release), or publish anyway with FORCE=1."
  exit 1
fi

TAG=${TAG:-corpus-$RUN_ID-$(date +%Y%m%d-%H%M)}
STAGE=$(mktemp -d "$PWD/data/.release-XXXX")
[ -n "${DRY_RUN:-}" ] || trap 'rm -rf "$STAGE"' EXIT

(cd "$(dirname "$RUN_DIR")" && zip -qr "$STAGE/${RUN_ID}_corpus.zip" "$RUN_ID" -x "$RUN_ID/*.ipynb" -x "$RUN_ID/*.log")
LOGS=()
for id in ${GEN_JOB//:/ } ${SUM_JOB:-}; do  # GEN_JOB is a colon-separated list of generate jobs
  for f in hpc/logs/*"$id"*; do [ -e "$f" ] && LOGS+=("$f"); done
done
[ ${#LOGS[@]} -gt 0 ] && zip -qj "$STAGE/${RUN_ID}_logs.zip" "${LOGS[@]}"

uv run python -m dmmod --config "$GEN_CONFIG" release-notes --commit "$(git rev-parse --short HEAD)" > "$STAGE/notes.md"

echo "$TAG: $(ls "$STAGE" | tr '\n' ' ')($(du -sh "$STAGE" | cut -f1))"
if [ -n "${DRY_RUN:-}" ]; then echo "dry run: not published; files in $STAGE"; exit 0; fi
gh release create "$TAG" --title "Corpus $RUN_ID ($TAG)" --notes-file "$STAGE/notes.md" \
  --target "$(git rev-parse HEAD)" "$STAGE"/*.zip
echo "released $TAG: $(gh release view "$TAG" --json url -q .url)"
