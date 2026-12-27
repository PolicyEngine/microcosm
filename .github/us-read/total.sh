#!/usr/bin/env bash
set -uo pipefail
here=$GITHUB_WORKSPACE/.github/us-read G=$RUNNER_TEMP/given C=$RUNNER_TEMP/clear S=$RUNNER_TEMP/sealed; mkdir -p "$C" "$S"; cd tree
uv run --no-sync python "$here/total.py" "$G/o" "$G/d" "$G/surface" "$C/total.json" > "$C/log.txt" 2>&1; rc=$?; bash "$here/seal.sh" "$C" "$S/part.bin" || exit 1; echo "rc $rc"; exit $rc
