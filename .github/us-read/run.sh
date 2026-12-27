#!/usr/bin/env bash
# Run one step and seal everything it says. The public log shows the step's name and exit code only. usage: run.sh <step> [arguments]
set -uo pipefail
H="$GITHUB_WORKSPACE/.github/us-read" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed" G="$RUNNER_TEMP/given" O="$RUNNER_TEMP/handed"; K=$1; shift
mkdir -p "$C" "$S" "$G" "$O"; export TREE="$GITHUB_WORKSPACE/tree" PYTHONPATH="$H" PYTHONDONTWRITEBYTECODE=1 STATES=""
py() { (cd "$TREE" && uv run --no-sync python "$@"); }
work() {
  set -e; df -h / /mnt; free -g; nproc
  case $K in
    cut) sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc; df -h /; D="$RUNNER_TEMP/down"; mkdir -p "$D"
      eval "$(py -c 'from common import *; print(f"A={LOCAL} B={DONOR}")')"
      curl -fsSL --retry 5 -o "$D/local.h5" "$A/microcosm_us_2024_acs_local.h5" & curl -fsSL --retry 5 -o "$D/donor.h5" "$B/microcosm_us_2024.h5" & curl -fsSL --retry 5 -o "$D/diag.json" "$A/calibration_diagnostics.json"; curl -fsSL --retry 5 -o "$D/build.json" "$A/build_manifest.json"; wait
      py "$H/cut.py" "$D" "$O/blocks" "$1"; du -sh "$O/blocks" ;;
    blocks) D="$RUNNER_TEMP/down"; mkdir -p "$D"; eval "$(py -c 'from common import *; print(f"A={LOCAL}")')"; curl -fsSL --retry 5 -o "$D/local.h5" "$A/microcosm_us_2024_acs_local.h5"
      py "$H/blocks.py" "$D" "$G/blocks" "$1" "$2"; rm -f "$D/local.h5"; free -g
      python3 -c 'import json,sys; print(*range(len(json.load(open(sys.argv[1])))), sep="\n")' "$G/blocks/chunks.json" | xargs -P 2 -I{} bash -c 'cd "$TREE" && OMP_NUM_THREADS=2 uv run --no-sync python "$0/matrix.py" "$1/blocks" "$2/parts" {}' "$H" "$G" "$O" ;;
    prove) py "$H/prove.py" "$G/blocks" "$G/parts" "$O/surface" "$C" ;;
    toy) py "$H/toy.py" "$O/toy"; for s in dec n1 n2 don mix; do py "$H/pairs.py" "$O/toy" "$C/$s" $s ordinary 30; done ;;
    three) # one start, three solves one after the other on this machine, after a short try on made-up data
      lscpu | sed -n 1,20p; sudo fallocate -l 12G /mnt/more || sudo fallocate -l 12G /more; for f in /mnt/more /more; do [ -f $f ] && { sudo chmod 600 $f; sudo mkswap $f; sudo swapon $f; }; done; free -g
      py "$H/toy.py" "$O/toy" "$TREE/tools/us_net_income_loss_scales.json"; for m in ordinary placebo option; do py "$H/pairs.py" "$O/toy" "$C/toy/$m" "$1" $m 20; done
      for m in ordinary placebo; do py "$H/pairs.py" "$G/surface" "$C/$m" "$1" $m; done
      mkdir -p "$C/option"; py "$H/pairs.py" "$G/surface" "$C/option" "$1" option > "$C/option/log.txt" 2>&1 ;;
    pairs) [ "$2" = ordinary ]; sudo fallocate -l 12G /mnt/more || sudo fallocate -l 12G /more; for f in /mnt/more /more; do [ -f $f ] && { sudo chmod 600 $f; sudo mkswap $f; sudo swapon $f; }; done; free -g; lscpu | sed -n 1,20p
      wide=$(py -c 'from numpy._core._multiarray_umath import __cpu_dispatch__ as d; print(" ".join(x for x in d if x.startswith("AVX512") or x == "X86_V4"))'); echo "wide features of numpy: $wide"
      # The noise of three starts is rounded in the last bit by numpy's wide instructions. Take the setting that gives the recorded start, or stop.
      if py "$H/match.py" "$G/surface" "$1" "$H/want.json"; then echo "start matches with every feature"
      elif [ -n "$wide" ] && NPY_DISABLE_CPU_FEATURES="$wide" py "$H/match.py" "$G/surface" "$1" "$H/want.json"; then export NPY_DISABLE_CPU_FEATURES="$wide"; echo "start matches without the wide features"
      else echo "this machine can't build the recorded start"; touch "$C/no-match"; return 0; fi
      py "$H/pairs.py" "$G/surface" "$C" "$@" ;;
  esac
}
export H G O C S; export -f py; (work "$@") > "$C/log.txt" 2>&1; rc=$?
rm -f "$S"/*.bin; [ -z "$(ls "$S")" ] || { echo "step $K: seal failed"; exit 1; }
# The solve with the option has a seal of its own: it is opened last.
if [ -d "$C/option" ]; then bash "$H/seal.sh" "$C/option" "$S/option.bin" > /dev/null 2>&1 || { echo "step $K: seal failed"; exit 1; }; rm -rf "$C/option"; [ ! -e "$C/option" ] || { rm -f "$S"/*.bin; echo "step $K: seal failed"; exit 1; }; fi
bash "$H/seal.sh" "$C" "$S/part.bin" > /dev/null 2>&1 || { echo "step $K: seal failed"; exit 1; }
echo "step $K: rc $rc"; exit $rc
