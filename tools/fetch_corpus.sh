#!/bin/bash
# Download a corpus release made by hpc/release.sh and unpack it into data/raw/<run_id>/ (logs go in
# data/raw/<run_id>/logs/). With no tag, it takes the newest run release.
#   bash tools/fetch_corpus.sh
#   bash tools/fetch_corpus.sh corpus-full_s0-20261127-0400
#   bash tools/fetch_corpus.sh corpus-v1   # an assembled dataset -> data/corpus/v1/ (also on Hugging Face:
#                                          # python -m dmmod fetch-corpus --revision corpus-v1)
# An existing folder is moved aside to <folder>.bak-<date> first, never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
# no tag: take the newest run release (corpus-<run>-<date>-<time>), never an assembled dataset (corpus-v<N>)
TAG=${1:-$(gh release list --limit 100 --json tagName,createdAt -q 'sort_by(.createdAt) | reverse | .[].tagName' |
           grep -m1 -E '^corpus-.+-[0-9]{8}-[0-9]{4}$' || true)}
[ -n "$TAG" ] || { echo "no corpus-* release found (gh release list)"; exit 1; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
if [[ $TAG =~ ^corpus-(v[0-9]+)$ ]]; then
  V=${BASH_REMATCH[1]}
  gh release download "$TAG" --dir "$TMP" --pattern "$TAG.zip"
  mkdir -p data/corpus
  [ -e "data/corpus/$V" ] && mv "data/corpus/$V" "data/corpus/$V.bak-$(date +%Y%m%d-%H%M%S)"
  unzip -qo "$TMP/$TAG.zip" -d data/corpus
  echo "$TAG -> data/corpus/$V: $(wc -l < "data/corpus/$V/conversations.jsonl") conversations"
  exit 0
fi
gh release download "$TAG" --dir "$TMP"
CORPUS=("$TMP"/*_corpus.zip)
[ -f "${CORPUS[0]}" ] || { echo "no *_corpus.zip in release $TAG"; exit 1; }
RUN_ID=$(basename "${CORPUS[0]}" _corpus.zip)
mkdir -p data/raw
[ -e "data/raw/$RUN_ID" ] && mv "data/raw/$RUN_ID" "data/raw/$RUN_ID.bak-$(date +%Y%m%d-%H%M%S)"
unzip -q "${CORPUS[0]}" -d data/raw
for f in "$TMP"/*_logs.zip; do [ -e "$f" ] && unzip -q "$f" -d "data/raw/$RUN_ID/logs"; done
echo "$TAG -> data/raw/$RUN_ID: $(cat data/raw/$RUN_ID/conversations.shard*.jsonl | wc -l) conversations"
