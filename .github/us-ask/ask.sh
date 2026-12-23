#!/usr/bin/env bash
# Args: engine label, output folder. Request core/github-6, part B: new engine only, with the review's version moved for this test alone.
set -uo pipefail
mkdir -p "$2"; here=$PWD/.github/us-ask; [[ $1 == new ]] || { echo skipped > "$2/skipped.txt"; exit 0; }
cd tree; git apply "$here/fix-12747.diff" && git apply "$here/pins.diff" || exit 9
f=packages/microcosm-frame/src/microcosm/frame/adapters/policyengine_us.py; grep -c '_GENERATED_SOURCE_VERSION = "2.239.23"' $f || exit 10
sed -i 's/_GENERATED_SOURCE_VERSION = "2.239.23"/_GENERATED_SOURCE_VERSION = "2.247.2"/' $f; git diff --stat
uv run --no-sync pytest -p no:cacheprovider --tb=short -rfE packages/microcosm-build/tests/engine_workflow/us/test_us_batched_target_materialization.py packages/microcosm-build/tests/engine_workflow/us/test_us_input_batch_loops.py 2>&1 | tee "$2/pytest-both.txt"; exit "${PIPESTATUS[0]}"
