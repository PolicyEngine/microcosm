#!/usr/bin/env bash
# Args: engine label, output folder. Requests core/github-5 and part A of core/github-6.
set -uo pipefail
mkdir -p "$2"; here=$PWD/.github/us-ask; out=$2; bad=0
curl -fsSL --retry 3 -o "$RUNNER_TEMP/us.h5" https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5 || exit 8
cd tree; git apply "$here/fix-12747.diff" || exit 9
step() { local n=$1; shift; uv run --no-sync python "$@" > "$out/$n.log" 2>&1; local rc=$?; echo "$n rc $rc" | tee -a "$out/result.txt"; tail -4 "$out/$n.log" | cut -c1-600; ((rc == 0)) || bad=1; }
[[ $1 == new ]] && step counter-cases-2 "$here/counter_cases_2.py" "$here/core_all.py" "$out/counter-cases-2.json"
[[ $1 == new ]] && step core-spm "$here/core_spm.py" "$here/core_all.py" "$out/core-spm.json"
step "memory-cut-$1" "$here/batch_memory.py" cut "$RUNNER_TEMP/us.h5" "$RUNNER_TEMP/subset.pkl"
for mode in plain checked; do step "memory-$mode-$1" "$here/batch_memory.py" $mode "$RUNNER_TEMP/subset.pkl" "$out/memory-$mode-$1.json"; done
if [[ $1 == new ]]; then uv run --no-sync pytest -p no:cacheprovider --tb=short -rfE packages/microcosm-build/tests/engine_free/us/test_us_household_batches.py packages/microcosm-data/tests/engine_free/shared/test_us_engine_variables.py > "$out/pytest-fix-v2.txt" 2>&1; echo "tests rc $?" | tee -a "$out/result.txt"; tail -3 "$out/pytest-fix-v2.txt"; fi
exit $bad
