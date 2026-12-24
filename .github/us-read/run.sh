#!/usr/bin/env bash
# Run one part and seal everything it says. usage: run.sh <part>. The public log shows the part's name and exit code only.
set -uo pipefail
P=$1 H="$GITHUB_WORKSPACE/.github/us-read" R="$GITHUB_WORKSPACE/src" W="$RUNNER_TEMP/work" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed"
mkdir -p "$W" "$C" "$S"
cd "$W"
{
  uv venv --quiet --python 3.13 "$W/env" && uv pip install --quiet --python "$W/env/bin/python" -r "$H/req.txt" &&
  ( cd "$R" && uv sync --quiet --all-packages --locked --extra us --python 3.13 )
} > "$C/log-install.txt" 2>&1; rc=$?
if [[ $rc == 0 ]]; then
  export PYTHONPATH="$R/tools" HOMES_PYTHON="$W/env/bin/python"
  "$R/.venv/bin/python" "$H/score.py" "$P" "$C" > "$C/log.txt" 2>&1; rc=$?
fi
bash "$H/seal.sh" "$C" "$S/$P.bin" > /dev/null 2>&1 || { echo "part $P: seal failed"; exit 1; }
echo "part $P: rc $rc"
exit $rc
