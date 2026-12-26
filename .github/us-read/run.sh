#!/usr/bin/env bash
# Run one part and seal everything it says. usage: run.sh <part>. The public log shows the part's name and exit code only.
set -uo pipefail
P=$1 H="$GITHUB_WORKSPACE/.github/us-read" W="$RUNNER_TEMP/work" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed"
mkdir -p "$W" "$C" "$S"
R="$H/req.txt"
if [[ $P == q* ]]; then  # the older version beside it
  R="$W/req.txt"
  cat > "$R" <<'END'
policyengine-us @ https://github.com/PolicyEngine/policyengine-us/archive/92e6052d3e057c4e03b955d01a7ee4e3c2fb3131.zip
policyengine-core==3.30.0
spm-calculator==0.3.1
microdf-python==1.3.0
pandas==3.0.5
numpy==2.4.6
tables
h5py
END
fi
uv venv --quiet --python 3.13 "$W/env" && uv pip install --quiet --python "$W/env/bin/python" -r "$R" || { echo "part $P: install failed"; exit 1; }
cd "$W"
"$W/env/bin/python" "$H/score.py" "$P" "$C" > "$C/log.txt" 2>&1; rc=$?
bash "$H/seal.sh" "$C" "$S/$P.bin" > /dev/null 2>&1 || { echo "part $P: seal failed"; exit 1; }
echo "part $P: rc $rc"
exit $rc
