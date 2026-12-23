#!/usr/bin/env bash
# usage: run.sh <stored|filled|fill> [block]
set -uo pipefail
here=$GITHUB_WORKSPACE/.github/us-read; kind=$1; b=${2:-0}; T=$RUNNER_TEMP; h5=$T/in/national.h5; bad=0; mkdir -p "$T/in" "$T/plain" "$T/out"
curl -sSL --retry 5 --retry-all-errors -o "$h5" https://huggingface.co/datasets/policyengine/populace-us/resolve/03f441158180d89646a2c0c20df16aa959bd8284/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5
echo "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864  $h5" | sha256sum -c --quiet || exit 3
cd tree
if [ "$kind" = fill ]; then
  curl -sSL --retry 5 --retry-all-errors -o "$T/in/hus.zip" https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/csv_hus.zip
  cd "$here" && uv run --project "$GITHUB_WORKSPACE/tree" --no-sync python make_fill.py "$h5" "$T/in/hus.zip" "$T/draw" "$T/out/fills.npz"; exit $?
fi
one() { uv run --no-sync python "$here/own_block.py" "$h5" "$b" "$1" "$2" "$3" "$T/plain" 2> "$T/err.txt" || { bad=1; echo "FAILED $1 $2"; grep -E '^[A-Za-z.]*(Error|Exception)|^  File' "$T/err.txt" | tail -8; }; }
if [ "$kind" = stored ]; then for y in 2024 2025 2026; do one stored $y -; done; mkdir -p "$T/draw-out"; cp "$T"/plain/draw/* "$T/draw-out/" || bad=1
else for a in survey both; do for y in 2024 2025 2026; do one $a $y "$T/fills/fills.npz"; done; done; fi
bash "$here/seal.sh" "$T/plain/units" "$T/out/units.tar.cms" || bad=1
exit $bad
