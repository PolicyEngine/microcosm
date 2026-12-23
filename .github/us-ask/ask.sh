#!/usr/bin/env bash
# Args: engine label, output folder.
set -uo pipefail
mkdir -p "$2"; here=$PWD/.github/us-ask; cd tree
git apply "$here/fix-12747.diff" || exit 9
uv run --no-sync python "$here/branch_fix_check.py" "$here/core_all.py" "$here/scoring_vars.json" "$2/branch-fix-$1.json" 2>&1 | tee "$2/branch-fix-$1.log"; a=${PIPESTATUS[0]}
mapfile -t tests < <(git ls-files | grep -E 'test_us_(engine_variables|household_batches|batched_target_materialization|post_export_scoring|input_batch_loops)\.py$')
uv run --no-sync pytest "${tests[@]}" -p no:cacheprovider --tb=short -rfE 2>&1 | tee "$2/pytest-$1.txt"; b=${PIPESTATUS[0]}
echo "script $a tests $b" | tee "$2/result-$1.txt"; exit "$a"
