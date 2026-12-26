#!/usr/bin/env bash
# Run the trial and seal everything it says. The public log shows its exit code only.
set -uo pipefail
H="$GITHUB_WORKSPACE/.github/us-read" W="$RUNNER_TEMP/work" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed"
mkdir -p "$W" "$C" "$S"
cd "$W"
"$GITHUB_WORKSPACE/.venv/bin/python" "$H/trial2.py" "$C" > "$C/log.txt" 2>&1; rc=$?
bash "$H/seal.sh" "$C" "$S/trial.bin" > /dev/null 2>&1 || { echo "seal failed"; exit 1; }
echo "trial: rc $rc"
exit $rc
