#!/usr/bin/env bash
# Args: engine label, output folder.
set -uo pipefail
mkdir -p "$2"; here=$PWD/.github/us-ask; bad=0
curl -fsSL --retry 3 -o "$RUNNER_TEMP/us.h5" https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5 || exit 8
cd tree; git apply "$here/fix-12747.diff" || exit 9
step() { local n=$1; shift; uv run --no-sync python "$@" > "$out/$n.log" 2>&1; local rc=$?; echo "$n rc $rc" | tee -a "$out/result.txt"; tail -4 "$out/$n.log" | cut -c1-600; ((rc == 0)) || bad=1; }
out=$2
[[ $1 == new ]] && step counter-cases "$here/counter_cases.py" "$here/core_all.py" "$out/counter-cases.json"
for mode in plain checked; do step "batch-$mode-$1" "$here/batch_cost.py" "$RUNNER_TEMP/us.h5" $mode "$out/batch-$mode-$1.json"; done
exit $bad
