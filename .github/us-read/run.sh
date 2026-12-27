#!/usr/bin/env bash
set -uo pipefail
here=$GITHUB_WORKSPACE/.github/us-read; bad=0; out=$RUNNER_TEMP/plain; mkdir -p "$out" "$RUNNER_TEMP/out"; cd tree
for b in "$@"; do uv run --no-sync python "$here/score.py" "$RUNNER_TEMP/blocks" "$b" "$out" 2> "$RUNNER_TEMP/err.txt" || { bad=1; echo "FAILED $b"; grep -E '^[A-Za-z.]*(Error|Exception)|^  File' "$RUNNER_TEMP/err.txt" | tail -8; }; done
small=$RUNNER_TEMP/small; mkdir -p "$small"; uv run --no-sync python "$here/reduce.py" "$out" "$small/r$1.npz" && cp "$out"/*.json "$small/" || bad=1
bash "$here/seal.sh" "$small" "$RUNNER_TEMP/out/results.bin" || bad=1
exit $bad
