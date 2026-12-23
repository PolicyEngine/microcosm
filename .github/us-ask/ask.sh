#!/usr/bin/env bash
# Which of the two ingredients moves the manifest digest? Four runs of the golden test on the new tree, each with older ingredients. Args: engine, output folder.
set -uo pipefail
out=$2; mkdir -p "$out"; here=$PWD/.github/us-ask; [[ $1 == new ]] || { echo skipped > "$out/skipped.txt"; exit 0; }
cd tree; T=packages/microcosm-build/tests/engine_free/us/test_us_multispine_pool_tool.py::test_legacy_entrypoint_publication_matches_origin_main_golden
run() { PUT_CONTRACT=$2 PUT_VERSION=$3 PYTHONPATH=$here uv run --no-sync python -m pytest -p put_back -p no:cacheprovider --tb=short -vv --basetemp="$RUNNER_TEMP/b-$1" "$T" > "$out/$1.txt" 2>&1; r=$?
  got=$(grep -o "'manifest': '[0-9a-f]*'} !=" "$out/$1.txt" | grep -o '[0-9a-f]\{64\}' | head -1); echo "$1 contract=${2:-new} version=${3:-new} rc=$r manifest=${got:-unchanged} expected=$4" | tee -a "$out/result.txt"; }
run both-2.180.7 2.180.7 2.180.7 40e1cb99 & run both-2.239.23 2.239.23 2.239.23 a11801f1 & wait
run version-only "" 2.239.23 other & run contract-only 2.239.23 "" other & wait
cat "$out/result.txt"; exit 0
