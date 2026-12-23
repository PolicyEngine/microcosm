#!/usr/bin/env bash
# Keep the manifest that the golden test hashes, so the two engines' copies can be compared key by key. Args: engine, output folder.
set -uo pipefail
out=$2; mkdir -p "$out"; cd tree
uv run --no-sync python -m pytest -p no:cacheprovider --tb=short -vv --basetemp="$RUNNER_TEMP/base" -o tmp_path_retention_policy=all \
  packages/microcosm-build/tests/engine_free/us/test_us_multispine_pool_tool.py::test_legacy_entrypoint_publication_matches_origin_main_golden 2>&1 | tee "$out/test.txt"
echo "exit ${PIPESTATUS[0]}" | tee -a "$out/test.txt"
find "$RUNNER_TEMP/base" -name '*manifest*.json' | while read -r f; do n=$(basename "$f"); sed "s#$(dirname "$f")#\$TMP#g" "$f" > "$out/$n"; done
ls -la "$out"; exit 0
