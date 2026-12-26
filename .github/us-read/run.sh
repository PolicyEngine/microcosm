#!/usr/bin/env bash
# Run one step and seal everything it says. The public log shows the step's name and exit code only. usage: run.sh <step> [arguments]
set -uo pipefail
H="$GITHUB_WORKSPACE/.github/us-read" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed" G="$RUNNER_TEMP/given" O="$RUNNER_TEMP/handed"; K=$1; shift
mkdir -p "$C" "$S" "$G" "$O"; export TREE="$GITHUB_WORKSPACE/tree" PYTHONPATH="$H" PYTHONDONTWRITEBYTECODE=1
py() { (cd "$TREE" && uv run --no-sync python "$@"); }
work() {
  set -e; df -h / /mnt; free -g; nproc
  case $K in
    cut) sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc; df -h /; D="$RUNNER_TEMP/down"; mkdir -p "$D"
      eval "$(py -c 'from common import *; print(f"A={COUNTY} B={DONOR}")')"
      curl -sSL --retry 5 -o "$D/county.h5" "$A/microcosm_us_2024_acs_local.h5" & curl -sSL --retry 5 -o "$D/donor.h5" "$B/microcosm_us_2024.h5" & curl -sSL --retry 5 -o "$D/diag.json" "$A/calibration_diagnostics.json"; curl -sSL --retry 5 -o "$D/build.json" "$A/build_manifest.json"; wait
      py "$H/cut.py" "$D" "$O/blocks" "$1"; du -sh "$O/blocks" ;;
    matrix) python3 -c 'import json,sys; print(*range(int(sys.argv[2]), len(json.load(open(sys.argv[1]))), int(sys.argv[3])), sep="\n")' "$G/blocks/chunks.json" "$1" "$2" | xargs -P 2 -I{} bash -c 'cd "$TREE" && OMP_NUM_THREADS=2 uv run --no-sync python "$0/matrix.py" "$1/blocks" "$2/parts" {}' "$H" "$G" "$O" ;;
    prove) py "$H/prove.py" "$G/blocks" "$G/parts" "$O/surface" "$C" ;;
    toy) export EPOCHS=30; py "$H/toy.py" "$O/toy"; py "$H/solve.py" "$O/toy" "$C" dec rest 10 200; py "$H/solve.py" "$O/toy" "$C/own" n1 own 10 200; py "$H/toy.py" "$O/toyn" all; py "$H/solve.py" "$O/toyn" "$C/nation" dec own 10 200 ;;
    blocks) D="$RUNNER_TEMP/down"; mkdir -p "$D"; eval "$(py -c 'from common import *; print(f"A={COUNTY}")')"; curl -sSL --retry 5 -o "$D/county.h5" "$A/microcosm_us_2024_acs_local.h5"
      py "$H/blocks.py" "$D" "$G/blocks" "$1" "$2"; rm -f "$D/county.h5"; free -g
      python3 -c 'import json,sys; print(*range(len(json.load(open(sys.argv[1])))), sep="\n")' "$G/blocks/chunks.json" | xargs -P 2 -I{} bash -c 'cd "$TREE" && OMP_NUM_THREADS=2 uv run --no-sync python "$0/matrix.py" "$1/blocks" "$2/parts" {}' "$H" "$G" "$O" ;;
    nation) sudo fallocate -l 12G /mnt/more || sudo fallocate -l 12G /more; for f in /mnt/more /more; do [ -f $f ] && { sudo chmod 600 $f; sudo mkswap $f; sudo swapon $f; }; done; free -g; read -r _ SET < <(grep "^$1 " "$H/sets.txt"); py "$H/toy.py" "$O/toyn" all; EPOCHS=20 py "$H/solve.py" "$O/toyn" "$C/toy" $SET; py "$H/solve.py" "$G/surface" "$C" $SET ;;
    held) # the three solves that also score the held-out counties and keep their weights
      sudo fallocate -l 12G /mnt/more || sudo fallocate -l 12G /more; for f in /mnt/more /more; do [ -f $f ] && { sudo chmod 600 $f; sudo mkswap $f; sudo swapon $f; }; done; read -r _ SET < <(grep "^$1 " "$H/sets.txt"); D="$RUNNER_TEMP/down"; mkdir -p "$D"
      eval "$(py -c 'from common import *; print(f"A={COUNTY}")')"; Q=https://raw.githubusercontent.com/PolicyEngine/chronicle/00151520f356529d93725ccda1167d9fa2cb6454/db/data
      curl -fsSL --retry 5 -o "$D/rel.csv" "$A/county_reliability.csv"; curl -fsSL --retry 5 -o "$D/run_identity.json" "$A/run_identity.json"; curl -fsSL --retry 5 -o "$D/soi.csv" "$Q/irs_soi/county_2023/23incyallnoagi.csv"; curl -fsSL --retry 5 -o "$D/b11001.json" "$Q/census/acs5_b11001_county_2024/acs5_2024_B11001_county.json"
      py "$H/heldout.py" "$D" "$G/surface" "$C" > "$C/heldout.txt" 2>&1 || { echo "held-out rows not proven"; rm -f "$G/surface/held.npz"; }; tail -30 "$C/heldout.txt"
      if [ "$SET" != proof ]; then py "$H/toy.py" "$O/toyn" all; EPOCHS=20 py "$H/solve.py" "$O/toyn" "$C/toy" $SET; touch "$C/keep"; timeout -k 60 335m bash -c 'cd "$TREE" && uv run --no-sync python "$@"' _ "$H/solve.py" "$G/surface" "$C" $SET; fi; [ -f "$G/surface/held.npz" ] ;;
    second) EPOCHS=4 py "$H/second.py" all "$G/surface" "$RUNNER_TEMP/quick" "$C/quick"; py "$H/second.py" all "$G/surface" "$RUNNER_TEMP/work" "$C" ;;
    scan) read -r _ SET < <(grep "^$1 " "$H/sets.txt"); py "$H/scan.py" "$G/surface" "$C" $SET ;;
    solve) if [ "$1" = e800 ]; then export EPOCHS=800; shift; fi; py "$H/solve.py" "$G/surface" "$C" "$@" ;;
  esac
}
export H G O C S; export -f py; (work "$@") > "$C/log.txt" 2>&1; rc=$?
rm -f "$S/part.bin"; bash "$H/seal.sh" "$C" "$S/part.bin" > /dev/null 2>&1 || { echo "step $K: seal failed"; exit 1; }
echo "step $K: rc $rc"; exit $rc
