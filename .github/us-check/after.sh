#!/usr/bin/env bash
# One part of the check on the written tree. Args: part, output folder.
set -uo pipefail
part=$1; out=$2; mkdir -p "$out"; here=.github/us-check
case "$part" in
  check) [[ ! -f $here/extra.py ]] || uv run --no-sync python $here/extra.py 2>&1 | tee "$out/extra.txt"
    uv run --no-sync python $here/gen_tools.py check --keep-going 2>&1 | tee "$out/check.txt"; exit "${PIPESTATUS[0]}" ;;
  lint-wheels) uv run --no-sync ruff check . --extend-exclude .github/us-check 2>&1 | tee "$out/lint.txt"; a=${PIPESTATUS[0]}
    tools/build_and_inspect_wheels.sh > "$out/wheels.txt" 2>&1; b=$?; tail -5 "$out/wheels.txt"; echo "lint $a wheels $b" | tee "$out/result.txt"; exit $((a | b)) ;;
  contract) match=/engine_contract/ ;; free-shared) match=/engine_free/shared/ ;; free-us) match=/engine_free/us/ ;; workflow) match=/engine_workflow/ ;;
  scenario) match=/engine_scenario/ ;;
  *) echo "unknown part $part"; exit 2 ;;
esac
if left=$(grep -v -E "/engine_contract/|/engine_free/shared/|/engine_free/us/|/engine_workflow/|/engine_scenario/" $here/tests.txt); then echo "in no part: $left"; exit 3; fi
while read -r t; do [[ -f $t ]] || { echo "no such file: $t"; exit 4; }; done < $here/tests.txt
mapfile -t tests < <(grep -F "$match" $here/tests.txt); echo "${#tests[@]} files"
uv run --no-sync pytest "${tests[@]}" -n 4 --dist loadfile --tb=short -rfEs -p no:cacheprovider 2>&1 | tee "$out/tests.txt"; exit "${PIPESTATUS[0]}"
