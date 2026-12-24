#!/usr/bin/env bash
# Score blocks. usage: runs.sh <asec|acs> <block>...
set -uo pipefail
here=$GITHUB_WORKSPACE/.github/us-read; kind=$1; shift; bad=0; out=$RUNNER_TEMP/plain; mkdir -p "$out" "$RUNNER_TEMP/out"; cd tree
one() { uv run --no-sync python "$here/run_block.py" "$RUNNER_TEMP/blocks" "$@" "$out" 2> "$RUNNER_TEMP/err.txt" || { bad=1; echo "FAILED $*"; grep -E '^[A-Za-z.]*(Error|Exception)|^  File' "$RUNNER_TEMP/err.txt" | tail -8; }; }
for b in "$@"; do
  one "$b" published current 2024
  versions=published; [ "$kind" = asec ] && versions="published matched matched_seed1 all_unscaled survey_half"
  for v in $versions; do one "$b" "$v" current 2026; done
done
bash "$here/seal.sh" "$out" "$RUNNER_TEMP/out/results.tar.cms" || { echo "sealing failed"; bad=1; }
exit $bad
