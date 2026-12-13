#!/bin/bash
# Post how a generation run ended to a webhook, so you can keep an eye on a run without logging in to the cluster.
# hpc/generate.sh queues this after the last job, but only when REPORT_WEBHOOK is set:
#
#   REPORT_WEBHOOK=https://hooks.slack.com/services/... bash hpc/generate.sh
#
# The POST body is JSON:
#   text, content   the message as plain text (Slack reads `text`, Discord reads `content`, cut to 2,000 characters)
#   run_id, status ("succeeded" | "failed"), config, commit, host, totals, server_errors
#   jobs            [{id, name, state, exit_code, elapsed}], one per Slurm job
#   logs            {path: last TAIL_LINES lines} of each failed job's logs
# Anything that accepts a JSON POST works: Slack, Discord, ntfy, a Teams workflow or your own endpoint.
#
# Settings come from the environment first, then from the project's .env file, e.g.
#   REPORT_WEBHOOK=https://monitor.example.com/hook
#   REPORT_WEBHOOK_TOKEN=<secret>
# .env is the best place for the token. It's read here on the node, so it never shows up in your shell history or in
# Slurm's job records (which cluster admins can read).
#
# For your own listener, set REPORT_WEBHOOK_TOKEN and the request carries "Authorization: Bearer <token>" for the
# listener to check. REPORT_WEBHOOK_HEADER puts the token in a different header instead (e.g. X-Api-Key). Slack and
# Discord webhook URLs already contain their own secret, so they don't need a token. The token reaches curl through a
# private file, never the command line, where other users on the node could see it.
#
# Other settings: GEN_JOB, SUM_JOB and REL_JOB (the Slurm job ids), GEN_CONFIG, TAIL_LINES (default 30), and DRY_RUN=1
# to print the JSON instead of sending it. Needs internet on the compute node.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH" UV_NO_SYNC=1
source hpc/cfg.sh
env_or_dotenv REPORT_WEBHOOK REPORT_WEBHOOK_TOKEN REPORT_WEBHOOK_HEADER
[ -n "${REPORT_WEBHOOK:-}" ] || [ -n "${DRY_RUN:-}" ] || { echo "REPORT_WEBHOOK not set; nothing to report to"; exit 0; }
GEN_CONFIG=${GEN_CONFIG:-configs/generation_full.yaml}
RUN_DIR=$(run_dir_of "$GEN_CONFIG")
RUN_ID=$(basename "$RUN_DIR")
export TAIL_LINES=${TAIL_LINES:-30}
JOBS=()
GEN_JOB=${GEN_JOB:-}
for id in ${GEN_JOB//:/ } ${SUM_JOB:-} ${REL_JOB:-}; do JOBS+=("$id"); done  # GEN_JOB is colon-separated
[ ${#JOBS[@]} -gt 0 ] || { echo "no job ids given (GEN_JOB / SUM_JOB / REL_JOB)"; exit 1; }

# One line per job: id, name, state, exit code and elapsed time
STATES=$(sacct -n -X -P -j "$(IFS=,; echo "${JOBS[*]}")" --format=JobID,JobName,State,ExitCode,Elapsed 2>/dev/null || true)
if [ -z "$STATES" ]; then
  echo "sacct returned nothing for ${JOBS[*]} (accounting off?); reporting as unknown"
  STATES=$(for id in "${JOBS[@]}"; do echo "$id|?|UNKNOWN|?|?"; done)
fi
FAILED=$(echo "$STATES" | awk -F'|' '$3 !~ /^COMPLETED/' || true)
# A generate job timing out is expected, since the next one resumes it. So the run counts as a success if the release
# went through, or, without a release job, if the summary shows nothing left to do.
if [ -n "${REL_JOB:-}" ] && echo "$STATES" | awk -F'|' -v r="$REL_JOB" '$1 == r && $3 ~ /^COMPLETED/ {found=1} END {exit !found}'; then
  FAILED=
elif [ -z "${REL_JOB:-}" ] && [ -f "$RUN_DIR/summary.json" ] &&
     [ "$(uv run python -m dmmod --config "$GEN_CONFIG" totals --field remaining)" = 0 ] &&
     ! echo "$FAILED" | grep -q "dm-summarize"; then
  FAILED=
fi

TOTALS="no summary.json (the summarize job didn't finish)"
[ -f "$RUN_DIR/summary.json" ] && TOTALS=$(uv run python -m dmmod --config "$GEN_CONFIG" totals)
ERRORS=$( (cat "$RUN_DIR"/errors.shard*.jsonl 2>/dev/null || true) | wc -l | tr -d ' ')   # none yet: 0

# Attach each failed job's Slurm log, plus the Ollama logs of failed generate jobs
LOGS=()
if [ -n "$FAILED" ]; then
  while IFS='|' read -r id _; do
    for f in hpc/logs/*-"$id".out hpc/logs/ollama-"$id"-*.log; do
      if [ -f "$f" ]; then LOGS+=("$f"); fi   # not `[ -f ] && ...`: a false last test would end the script (set -e)
    done
  done <<< "$FAILED"
fi

PAYLOAD=$(mktemp)
HEADERS=$(mktemp)   # mktemp files are readable by this user only
trap 'rm -f "$PAYLOAD" "$HEADERS"' EXIT
export RUN_ID GEN_CONFIG TOTALS ERRORS STATES
export STATUS=$([ -z "$FAILED" ] && echo succeeded || echo failed)
export COMMIT=$(git rev-parse --short HEAD) HOST=$(hostname) WORKDIR=$(pwd)
python3 - ${LOGS[@]+"${LOGS[@]}"} > "$PAYLOAD" <<'PY'   # (the + form: bash 3.2 calls an empty array unset)
import json, os, sys
from pathlib import Path

env = os.environ
jobs = [dict(zip(["id", "name", "state", "exit_code", "elapsed"], line.split("|")))
        for line in env["STATES"].splitlines() if line.strip()]
failed = [j for j in jobs if not j["state"].startswith("COMPLETED")]
n = int(env["TAIL_LINES"])
logs = {p: "\n".join(Path(p).read_text(errors="replace").splitlines()[-n:]) for p in sys.argv[1:]}
ok = env["STATUS"] == "succeeded"
lines = [f"{'✅' if ok else '❌'} Generation run {env['RUN_ID']} {env['STATUS']} on {env['HOST']}",
         f"Corpus: {env['TOTALS']}; {env['ERRORS']} server error(s) waiting to be retried."]
if not ok:
    lines += ["Not completed: " + ", ".join(f"{j['name']} {j['id']} ({j['state']})" for j in failed),
              f"To continue, on the login node: cd {env['WORKDIR']} && bash hpc/generate.sh "
              "(finished conversations are skipped)"]
    lines += [f"Log: {p}" for p in logs]
text = "\n".join(lines)
print(json.dumps({"text": text, "content": text[:2000], "run_id": env["RUN_ID"], "status": env["STATUS"],
                  "config": env["GEN_CONFIG"], "commit": env["COMMIT"], "host": env["HOST"],
                  "totals": env["TOTALS"], "server_errors": int(env["ERRORS"]), "jobs": jobs, "logs": logs}))
PY

echo "$RUN_ID: $STATUS ($TOTALS)"
echo "Content-Type: application/json" > "$HEADERS"
if [ -n "${REPORT_WEBHOOK_TOKEN:-}" ]; then
  if [ -n "${REPORT_WEBHOOK_HEADER:-}" ]; then
    printf '%s: %s\n' "$REPORT_WEBHOOK_HEADER" "$REPORT_WEBHOOK_TOKEN" >> "$HEADERS"
  else
    printf 'Authorization: Bearer %s\n' "$REPORT_WEBHOOK_TOKEN" >> "$HEADERS"
  fi
fi
if [ -n "${DRY_RUN:-}" ]; then
  echo "headers: $(cut -d: -f1 "$HEADERS" | paste -sd, -)"   # names only, never the token
  python3 -m json.tool "$PAYLOAD"
  exit 0
fi
curl -fsS --max-time 30 -X POST -H @"$HEADERS" --data-binary @"$PAYLOAD" "$REPORT_WEBHOOK" >/dev/null
echo "sent to the webhook"
