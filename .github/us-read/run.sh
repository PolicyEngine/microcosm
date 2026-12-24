#!/usr/bin/env bash
# One job of the September scoring trial. usage: run.sh quick | run.sh chunk <number>
# Needs the code in $GITHUB_WORKSPACE/tree and the feed in $RUNNER_TEMP/sept/in/feed.
set -euo pipefail
HERE="$GITHUB_WORKSPACE/.github/us-read"
S="$RUNNER_TEMP/sept"
H5_SHA=6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84
H5_BYTES=826917837
FEED_SHA=3b10aa4571220e634cd3b11f5096094eb8cd6a06775ed71c89525ce44b4b433e
FEED_BYTES=373611386
HUB=https://huggingface.co/datasets/policyengine/populace-us/resolve/5d986da457223e7546cdee72e6d53ebf2aba4167/releases/microcosm-us-2024-national/populace-us-2024-spm-20260915

nproc; free -m; df -h "$RUNNER_TEMP"
mkdir -p "$S/in/h5" "$S/out"
fetch() { curl -sSfL --retry 8 --retry-all-errors --retry-delay 10 -o "$2" "$HUB/$1"; }

# The file's hash, from the release's own public manifest, must be the trial's.
fetch release_manifest.json "$S/in/h5/release_manifest.json"
python3 -I -c 'import json, sys; got = json.load(open(sys.argv[1]))["artifacts"]["populace_us_2024"]["sha256"]; sys.exit(got != sys.argv[2])' \
  "$S/in/h5/release_manifest.json" "$H5_SHA"
fetch populace_us_2024.h5 "$S/in/h5/populace_us_2024.h5"
test "$(stat -c %s "$S/in/h5/populace_us_2024.h5")" = "$H5_BYTES"
test "$(stat -c %s "$S/in/feed/consumer_facts.jsonl")" = "$FEED_BYTES"
printf '%s  %s\n' "$H5_SHA" "$S/in/h5/populace_us_2024.h5" "$FEED_SHA" "$S/in/feed/consumer_facts.jsonl" | sha256sum -c

cd "$GITHUB_WORKSPACE/tree"
export PYTHONPATH=tools PYTHONUNBUFFERED=1
trial() { /usr/bin/time -v uv run --no-sync python "$HERE/sept_score.py" "$@" --work "$S/work" --out "$S/out"; }
inputs=(--h5 "$S/in/h5/populace_us_2024.h5" --feed "$S/in/feed/consumer_facts.jsonl")
case "$1" in
  quick)
    trial prepare "${inputs[@]}" --households 300 --batch 150
    trial score --chunk all
    # The long jobs' list, from the plan the scorer made.
    python3 -I -c 'import json, sys; n = len(json.load(open(sys.argv[1]))["ranges"]); print("chunks=" + json.dumps(list(range(1, n + 1))))' \
      "$S/out/registry.json" >> "$GITHUB_OUTPUT"
    ;;
  chunk)
    trial prepare "${inputs[@]}"
    free -m
    trial score --chunk "$2"
    ;;
  *) echo "unknown job $1"; exit 64 ;;
esac
