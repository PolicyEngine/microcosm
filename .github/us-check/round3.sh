#!/usr/bin/env bash
# Round 3: the check pass, four test files, and two controls that must fail with the old digest. Args: part, output folder.
set -uo pipefail
part=$1; out=$2; mkdir -p "$out"; here=.github/us-check; T=packages/microcosm-build/tests
py() { uv run --no-sync python "$@"; }
case "$part" in
  check) py $here/gen_tools.py check --keep-going 2>&1 | tee "$out/check.txt"; exit "${PIPESTATUS[0]}" ;;
  tests) py -m pytest -p no:cacheprovider --tb=short -rfEs $T/engine_free/us/test_us_multispine_pool_tool.py $T/engine_free/us/test_us_post_export_requests.py \
      $T/engine_contract/us/test_spec_engine_stacked_authority_semantics.py $T/engine_scenario/us/test_us_soi_income_tax_concept.py 2>&1 | tee "$out/tests.txt"; exit "${PIPESTATUS[0]}" ;;
  controls) bad=0
    PYTHONPATH=$here py -m pytest -p january_contract -p no:cacheprovider --tb=short -vv \
      "$T/engine_free/us/test_us_multispine_pool_tool.py::test_legacy_entrypoint_publication_matches_origin_main_golden" > "$out/control-2.txt" 2>&1; echo "control 2: exit $? (1 expected)" | tee "$out/controls.txt"
    grep -c 40e1cb99114d4e9f85ea6e1425776a31a88fd3f7ca4725585085edf9424d5386 "$out/control-2.txt" | sed 's/^/lines with the old manifest digest: /' | tee -a "$out/controls.txt"
    py $here/old_reasons.py | tee -a "$out/controls.txt" || bad=1
    py -m pytest -p no:cacheprovider --tb=short -vv "$T/engine_free/us/test_us_post_export_requests.py::test_the_release_s_recorded_post_export_outputs_are_unchanged" > "$out/control-1.txt" 2>&1; echo "control 1: exit $? (1 expected)" | tee -a "$out/controls.txt"
    grep -c 7efb489a82a1a4558474ae333b8f2ddf2e50dec535611a4ed5e08c38fda51e92 "$out/control-1.txt" | sed 's/^/lines with the old smoke digest: /' | tee -a "$out/controls.txt"
    grep -h -E '^E  ' "$out/control-1.txt" "$out/control-2.txt" | cut -c1-200 | head -60 | tee -a "$out/controls.txt"; exit $bad ;;
  *) echo "unknown part $part"; exit 2 ;;
esac
