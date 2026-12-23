#!/usr/bin/env bash
# Regenerate the US spec pins from the code, then check and test them.
# Every step runs even when an earlier one fails, so one run shows everything.
set -uo pipefail
export PYTHONPATH=$PWD
here=.github/us-pins; out=us-pins-out; mkdir -p "$out"; bad=0
step() {
  local name=$1; shift; local t=$SECONDS
  uv run --no-sync "$@" > "$out/$name.txt" 2>&1; local rc=$?
  echo "$name rc $rc $((SECONDS - t))s" | tee -a "$out/summary.txt"
  if ((rc)); then bad=1; tail -40 "$out/$name.txt"; fi
}
step 01-bootstrap python "$here/bootstrap.py" . packages/microcosm-build/src/microcosm/build/us
# The package refuses to import until the engine lock and its counts are current.
step 02-pool python tools/repin_us_pool_engine_contracts.py
step 02-import python -c "import microcosm.build.us_runtime.stacked_spine"
step 03-literals python "$here/literals.py"
step 04-bundle python tools/generate_us_bundle_from_constants.py
step 05-repin python tools/repin_us_spec_engine_contracts.py
step 06-coverage python tools/spec_engine_coverage.py
step 07-graph python tools/graph_us_post_transfer_fixture.py
step 09-concepts python tools/refresh_concept_coverage.py --engine policyengine-us
step 10-live python "$here/live_hashes.py"
step 10-hand python "$here/hand_pins.py"
step 10-doc python "$here/doc_counts.py"
step 10-summary python "$here/gate_summary.py"
git diff > "$out/pins.patch"
git diff --stat | tee -a "$out/summary.txt"
step 11-check-bundle python tools/generate_us_bundle_from_constants.py --check
step 12-check-repin python tools/repin_us_spec_engine_contracts.py --check
step 13-check-coverage python tools/spec_engine_coverage.py --check
step 14-check-pool python tools/repin_us_pool_engine_contracts.py --check
# A branch may lack some of the listed files: run those it has, and print the others.
tests=(); while read -r t; do if [[ -f $t ]]; then tests+=("$t"); else echo "not on this branch: $t" | tee -a "$out/summary.txt"; fi; done < "$here/tests.txt"
step 15-tests pytest "${tests[@]}" -n 4 --dist loadfile --tb=short -p no:cacheprovider
grep -E "^(FAILED|ERROR)" "$out/15-tests.txt" | tee -a "$out/summary.txt"
exit "$bad"
