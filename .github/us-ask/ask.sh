#!/usr/bin/env bash
# Does the coverage manifest's text alone move the recorded reform coverage output? Runs the test with each manifest in place. Args: engine, output folder.
set -uo pipefail
out=$2; here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$out"; cd tree
M=packages/microcosm-build/src/microcosm/build/us/release_input_coverage_manifest.json
for which in before after; do
  cp "$here/$which.json" "$M"
  uv run --no-sync python -m pytest -p no:cacheprovider --tb=short -vv \
    packages/microcosm-build/tests/engine_free/us/test_us_post_export_requests.py::test_the_release_s_recorded_post_export_outputs_are_unchanged > "$out/$which.txt" 2>&1
  echo "$which exit $?" | tee -a "$out/$which.txt"
  grep -E "reform_coverage_smoke': '" "$out/$which.txt" | sort -u | head -4
done
exit 0
