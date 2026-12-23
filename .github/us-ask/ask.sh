#!/usr/bin/env bash
# Args: engine label, output folder. Request core/github-6, part B again: new engine only, with the helpers' five patches, so the audit gate is open.
set -uo pipefail
mkdir -p "$2"; here=$PWD/.github/us-ask; [[ $1 == new ]] || { echo skipped > "$2/skipped.txt"; exit 0; }
cd tree; for p in "$here"/0[1-5]*.patch "$here/fix-12747.diff" "$here/pins.diff"; do git apply "$p"; r=$?; echo "$(basename "$p") apply rc $r" | tee -a "$2/result.txt"; [[ $r == 0 ]] || exit 9; done
uv run --no-sync python tools/generate_us_bundle_from_constants.py --engine-lock-only > "$2/lock.log" 2>&1; echo "lock rc $?" | tee -a "$2/result.txt"; git diff --stat
uv run --no-sync pytest -p no:cacheprovider --tb=short -rfE packages/microcosm-build/tests/engine_workflow/us/test_us_batched_target_materialization.py packages/microcosm-build/tests/engine_workflow/us/test_us_input_batch_loops.py 2>&1 | tee "$2/pytest-both.txt"; exit "${PIPESTATUS[0]}"
