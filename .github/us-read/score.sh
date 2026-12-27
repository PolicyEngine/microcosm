#!/usr/bin/env bash
set -uo pipefail
here=$GITHUB_WORKSPACE/.github/us-read; bad=0; out=$RUNNER_TEMP/out; mkdir -p "$out"; cd tree
for b in "$@"; do uv run --no-sync python "$here/score_tanf.py" "$RUNNER_TEMP/blocks" "$b" "$out" 2> "$RUNNER_TEMP/err.txt" || { bad=1; echo "FAILED $b"; grep -E '^[A-Za-z.]*(Error|Exception)|^  File' "$RUNNER_TEMP/err.txt" | tail -8; }; done
exit $bad
