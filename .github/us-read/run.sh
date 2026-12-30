#!/usr/bin/env bash
# Keep output private, including diagnostics from a failed job. Only handoff inputs leave unsealed.
set -uo pipefail
H="$GITHUB_WORKSPACE/.github/us-read"
C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed" G="$RUNNER_TEMP/given" O="$RUNNER_TEMP/handed"
export TREE="$GITHUB_WORKSPACE/tree" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export MALLOC_ARENA_MAX=2
if [[ $1 == --inside ]]; then
  set -e
  shift
  step=$1 ref=$2
  shift 2
  cd "$TREE"
  uv sync --quiet --python 3.14 --all-packages --locked --extra us
  py="$TREE/.venv/bin/python"
  "$py" -B "$H/common.py" "$ref"
  base=$("$py" -B -c 'import sys; sys.path.insert(0,sys.argv[1]); from common import LOCAL; print(LOCAL)' "$H")
  case "$step" in
    payable|remake)
      curl -fsSL --retry 5 -o "$RUNNER_TEMP/local.h5" "$base/microcosm_us_2024_acs_local.h5"
      blocks="$RUNNER_TEMP/blocks"
      "$py" -B "$H/blocks.py" "$RUNNER_TEMP/local.h5" "$blocks" "$1" "$2"
      count=$("$py" -B -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$blocks/chunks.json")
      extra=()
      if [[ $step == remake ]]; then extra=("$G/draw/rows.json" "$G/draw"); fi
      for ((b=0; b<count; b++)); do
        "$py" -B "$H/$step.py" "$blocks" "$O" "$b" "${extra[@]}"
      done ;;
    gate)
      curl -fsSL --retry 5 -o "$RUNNER_TEMP/local.h5" "$base/microcosm_us_2024_acs_local.h5"
      "$py" -B "$H/blocks.py" "$RUNNER_TEMP/local.h5" "$RUNNER_TEMP/blocks" "$1" "$2"
      rm "$RUNNER_TEMP/local.h5"
      curl -fsSL --retry 5 -o "$RUNNER_TEMP/diag.json" "$base/calibration_diagnostics.json"
      "$py" -B "$H/gate.py" model "$RUNNER_TEMP/blocks" "$G/surface" "$RUNNER_TEMP/diag.json" ;;
    solver)
      "$py" -B "$H/gate.py" solver ;;
    districts)
      "$py" -B tools/build_us_chronicle_feed.py --chronicle-root "$GITHUB_WORKSPACE/chronicle" \
        --chronicle-command 'uv run --frozen --python 3.13 chronicle' --out "$RUNNER_TEMP/feed" --skip-artifact
      "$py" -B "$H/districts.py" "$G/surface" "$RUNNER_TEMP/feed/consumer_facts.jsonl" "$O/districts.json" ;;
    draw)
      "$py" -B "$H/draw.py" "$G/surface" "$G/units" "$O" "$C"
      cp "$G/surface/rows.json" "$O/rows.json" ;;
    assemble)
      curl -fsSL --retry 5 -o "$RUNNER_TEMP/diag.json" "$base/calibration_diagnostics.json"
      "$py" -B "$H/assemble.py" "$G/surface" "$G/parts" "$G/draw" "$G/districts/districts.json" "$RUNNER_TEMP/diag.json" "$O" ;;
    solve)
      "$py" -B "$H/solve.py" "$G/assembled" "$C" "$1" "$2" ;;
    *) exit 2 ;;
  esac
  exit 0
fi

mkdir -p "$C" "$S" "$G" "$O" || exit 1
work() {
  set -e
  if [[ $1 == solve ]]; then
    # As in the earlier solves, allow disk backing for the temporary torch transpose.
    swap="/mnt/tanf-swap"
    if ! sudo fallocate -l 10G "$swap"; then
      swap="$RUNNER_TEMP/tanf-swap"
      sudo fallocate -l 8G "$swap"
    fi
    sudo chmod 600 "$swap"
    sudo mkswap "$swap"
    sudo swapon "$swap"
  fi
  sudo systemd-run --quiet --scope -p MemoryMax=13500000000 \
    runuser -u "$(id -un)" -- env PATH="$PATH" HOME="$HOME" \
    GITHUB_WORKSPACE="$GITHUB_WORKSPACE" GITHUB_SHA="$GITHUB_SHA" GITHUB_RUN_ID="$GITHUB_RUN_ID" \
    RUNNER_TEMP="$RUNNER_TEMP" bash "$H/run.sh" --inside "$@"
}
(work "$@") >"$C/log.txt" 2>&1
rc=$?
if ! bash "$H/seal.sh" "$C" "$RUNNER_TEMP/part.bin" >/dev/null 2>&1 ||
   ! mv "$RUNNER_TEMP/part.bin" "$S/part.bin" >/dev/null 2>&1; then
  echo "$1 seal failed"
  exit 1
fi
if ((rc == 0)); then echo "$1 passed"; else echo "$1 failed"; fi
exit "$rc"
