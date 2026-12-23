#!/usr/bin/env bash
# Write the recorded US hashes again with the repo's own tools, check them, compare main's stages with this branch's, and test.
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
step 01-compare python "$here/compare.py"; cat "$out/01-compare.txt" | tail -3 | tee -a "$out/summary.txt"
step 02-legacy python tools/repin_us_spec_engine_contracts.py --legacy-only
step 03-bundle python tools/generate_us_bundle_from_constants.py
step 04-repin python tools/repin_us_spec_engine_contracts.py
step 05-coverage python tools/spec_engine_coverage.py
git diff > "$out/pins.patch"
git diff --stat | tee -a "$out/summary.txt"
git status --short | tee -a "$out/summary.txt"
step 11-check-bundle python tools/generate_us_bundle_from_constants.py --check
step 12-check-repin python tools/repin_us_spec_engine_contracts.py --check
step 13-check-coverage python tools/spec_engine_coverage.py --check
E=packages/microcosm-build/tests/engine_free
step 14-stage-tests pytest $E/us/test_us_declared_predictors.py $E/us/test_us_prior_year_income.py $E/us/test_us_child_support.py $E/us/test_us_disability_benefits.py $E/shared/test_source_runtime.py --tb=short -p no:cacheprovider --durations=15
tail -30 "$out/14-stage-tests.txt" | tee -a "$out/summary.txt"
tests=(); while read -r t; do if [[ -f $t ]]; then tests+=("$t"); else echo "not on this branch: $t" | tee -a "$out/summary.txt"; fi; done < "$here/tests.txt"
step 15-spec-tests pytest "${tests[@]}" -n 4 --dist loadfile --tb=short -p no:cacheprovider
grep -E "^(FAILED|ERROR)" "$out/15-spec-tests.txt" | tee -a "$out/summary.txt"
tail -2 "$out/15-spec-tests.txt" | tee -a "$out/summary.txt"
exit "$bad"
