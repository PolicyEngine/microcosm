#!/usr/bin/env bash
# Read one public file and seal everything it says. The public log shows the exit code only.
set -uo pipefail
H="$GITHUB_WORKSPACE/.github/us-read" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed" G="$RUNNER_TEMP/given" D="$RUNNER_TEMP/down"
mkdir -p "$C" "$S" "$D"; export TREE="$GITHUB_WORKSPACE/tree" PYTHONPATH="$H" PYTHONDONTWRITEBYTECODE=1 STATES=""
work() { set -e; sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc; df -h /; cd "$TREE"; eval "$(uv run --no-sync python -c 'from common import *; print(f"A={LOCAL}")')"; curl -fsSL --retry 5 -o "$D/local.h5" "$A/microcosm_us_2024_acs_local.h5"; uv run --no-sync python "$H/own.py" "$D" "$G/surface" "$C"; }
export -f work; export H G C D; (work) > "$C/log.txt" 2>&1; rc=$?
bash "$H/seal.sh" "$C" "$S/part.bin" > /dev/null 2>&1 || { echo "seal failed"; exit 1; }
echo "rc $rc"; exit $rc
