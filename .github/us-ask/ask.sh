#!/usr/bin/env bash
# Does the capital gains tail label explain January's manifest digest? New = the update's tree. Old = January's branch 55dda71764 on its own lock. Args: engine, output folder.
set -uo pipefail
out=$2; mkdir -p "$out"; here=$PWD/.github/us-ask; side=$1
cd tree; T=packages/microcosm-build/tests/engine_free/us/test_us_multispine_pool_tool.py::test_legacy_entrypoint_publication_matches_origin_main_golden
git rev-parse HEAD > "$out/commit.txt"; uv run --no-sync python -c 'from importlib.metadata import version as v; print(v("policyengine-us"), v("policyengine-core"))' > "$out/versions.txt" 2>&1
run() { PUT_CONTRACT=$2 PUT_LABEL=$3 PYTHONPATH=$here uv run --no-sync python -m pytest -p put_back_label -p no:cacheprovider --tb=short -vv --basetemp="$RUNNER_TEMP/b-$1" "$T" > "$out/$1.txt" 2>&1; r=$?
  got=$(grep -o "'manifest': '[0-9a-f]*'} !=" "$out/$1.txt" | grep -o '[0-9a-f]\{64\}' | head -1); echo "$side $1 contract=${2:-own} label=${3:-own} rc=$r manifest=${got:-as recorded} expected=$4" | tee -a "$out/result.txt"; }
if [[ $side == new ]]; then run contract-and-label 2.180.7 old 40e1cb99 & run label-only "" old other & wait
else run january-as-it-is "" "" 9922cbad & run january-old-label "" old "as recorded (40e1cb99)" & wait; fi
exit 0
