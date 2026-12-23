#!/usr/bin/env bash
# One part of the comparison. Args: part, output folder. Every step runs; the exit code is the number that failed.
set -uo pipefail
part=$1; out=$2; mkdir -p "$out"; root=$PWD; here=$root/.github/us-read; bad=0
new=$(echo "$root"/.venv/lib/python3.*/site-packages/policyengine_us); old=$(echo "$root"/old/.venv/lib/python3.*/site-packages/policyengine_us)
step() { local name=$1; shift; local t=$SECONDS; "$@" > "$out/$name.txt" 2>&1; local rc=$?; echo "$name rc $rc $((SECONDS - t))s" | tee -a "$out/summary.txt"; tail -3 "$out/$name.txt" | cut -c1-400; ((rc == 0)) || bad=$((bad + 1)); }
newpy() { cd "$root" && uv run --no-sync python "$@"; }
oldpy() { (cd "$root/old" && uv run --no-sync python "$@"); }
case "$part" in
  sources)
    step collect newpy "$here/collect.py" "$out" "old=$old" "new=$new"
    step graph-old oldpy "$here/dump_graph.py" "$out/graph-old.json" "$old"
    step graph-new newpy "$here/dump_graph.py" "$out/graph-new.json" "$new"
    step scan3 newpy "$here/scan3.py" "$out/scan3.json" "$old" "$new"
    step ltc newpy "$here/ltc_out.py" "$new"
    step isin newpy "$here/isin.py" "$new" test_support/microcosm_build/us_batched_target_materialization.py
    diff -r -u -x __pycache__ -x tests "$old" "$new" > "$out/engine.diff"; echo "engine.diff $(wc -l < "$out/engine.diff") lines" | tee -a "$out/summary.txt"
    gzip -9 "$out"/*.json "$out/engine.diff" ;;
  core)
    step digest newpy "$here/digest.py" us
    step bool-inputs newpy "$here/bool_inputs.py"
    step defaults-new newpy "$here/engine_defaults.py" "$out/defaults-new.json"
    step core-all newpy "$here/core_all.py" "$out/core-all.json" ;;
  values)
    step defaults-old oldpy "$here/engine_defaults.py" "$out/defaults-old.json"
    step values-old oldpy "$here/values.py" "$out/old.pkl"
    step values-new newpy "$here/values.py" "$out/new.pkl"
    step values-diff newpy "$here/values_diff.py" "$out/old.pkl" "$out/new.pkl" "$out/values-diff.json"
    rm -f "$out"/*.pkl ;;
  national-*)
    url=https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5
    curl -fsSL --retry 3 -o "$RUNNER_TEMP/us.h5" "$url" && sha256sum "$RUNNER_TEMP/us.h5" | cut -c1-16 | tee "$out/file-sha.txt"
    run=newpy; [[ $part == national-old ]] && run=oldpy
    step national $run "$here/national.py" "$RUNNER_TEMP/us.h5" 35 5 "$out/$part.json" ;;
  *) echo "unknown part $part"; exit 2 ;;
esac
cat "$out/summary.txt"; exit "$bad"
