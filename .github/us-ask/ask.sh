#!/usr/bin/env bash
# Args: engine label, output folder. The old engine has nothing to do here.
set -uo pipefail
mkdir -p "$2"; out=$2; here=$PWD/.github/us-ask; [[ $1 == new ]] || { echo skipped > "$out/skipped.txt"; exit 0; }
cd tree; git config user.email test@example.com; git config user.name test
note() { echo "$*" | tee -a "$out/result.txt"; }
for p in "$here"/0[1-5]*; do git apply "$p"; note "$(basename "$p") apply rc $?"; done
git apply "$here/fix-12747.diff"; note "fix-12747 apply rc $?"; git add -A; git commit -qm patches; mapfile -t touched < <(git diff --name-only HEAD~1 | grep '\.py$')
run() { local n=$1; shift; "$@" > "$out/$n.log" 2>&1; local rc=$?; note "$n rc $rc"; tail -3 "$out/$n.log" | cut -c1-500; }
run defaults uv run --no-sync python "$here/engine_defaults.py" "$out/defaults-new.json"
run audit uv run --no-sync python tools/refresh_us_generated_variable_audit.py; git diff > "$out/audit.diff"; note "audit.diff $(wc -l < "$out/audit.diff") lines"
run lock uv run --no-sync python tools/generate_us_bundle_from_constants.py --engine-lock-only
run pool uv run --no-sync python tools/repin_us_pool_engine_contracts.py; git diff --stat | tee "$out/pool.stat"; git diff -- '*.py' > "$out/pool.diff"; note "pool.diff $(wc -l < "$out/pool.diff") lines"
run ruff-check uv run --no-sync ruff check "${touched[@]}"; run ruff-format uv run --no-sync ruff format --check "${touched[@]}"
F=packages/microcosm-frame/tests/engine_free/us B=packages/microcosm-build/tests
uv run --no-sync pytest -p no:cacheprovider --tb=short -rfE $F/test_policyengine_us_consumer_index.py $F/test_policyengine_us_metadata_index.py $B/engine_free/us/test_us_multispine_pool.py $B/engine_contract/us/test_us_multispine_pool.py $B/engine_contract/us/test_spec_engine_engine_abi.py $B/engine_contract/us/test_us_post_calibration_take_up_inputs.py $B/engine_contract/us/test_us_household_pass_inputs.py $B/engine_workflow/us/test_us_post_calibration_take_up_inputs.py > "$out/pytest-1.txt" 2>&1; note "pytest-1 rc $?"; tail -15 "$out/pytest-1.txt" | cut -c1-300
git apply "$here"/06*; note "06 apply rc $?"
uv run --no-sync python "$here/dump_graph.py" "$out/graph-keywords.json" .venv/lib/python3.*/site-packages/policyengine_us > "$out/graph-keywords.txt" 2>&1; note "graph-keywords rc $?"; [[ -e $out/graph-keywords.json ]] && gzip -9 "$out/graph-keywords.json"
uv run --no-sync pytest -p no:cacheprovider --tb=short -rfE $F/test_policyengine_us_consumer_index.py > "$out/pytest-6.txt" 2>&1; note "pytest-6 rc $?"; tail -8 "$out/pytest-6.txt" | cut -c1-300
exit 0
