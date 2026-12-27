#!/usr/bin/env bash
# One variant, one start: a short try on made-up data, the variant, the ordinary solve on it, the reading; everything it says is sealed. usage: run.sh <variant> <start>
set -uo pipefail
H="$GITHUB_WORKSPACE/.github/us-read" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed" G="$RUNNER_TEMP/given" O="$RUNNER_TEMP/handed"; mkdir -p "$C" "$S" "$G" "$O"; export TREE="$GITHUB_WORKSPACE/tree" PYTHONPATH="$H" PYTHONDONTWRITEBYTECODE=1 STATES=""
py() { (cd "$TREE" && uv run --no-sync python "$@"); }
work() {
  set -e; sudo fallocate -l 12G /mnt/more || sudo fallocate -l 12G /more; for f in /mnt/more /more; do [ -f $f ] && { sudo chmod 600 $f; sudo mkswap $f; sudo swapon $f; }; done; free -g
  py -c "import sys, numpy as np, pandas as pd; np.savez(sys.argv[2], w=pd.read_parquet(sys.argv[1]).w_end.to_numpy(float))" "$G/surface/homes.parquet" "$O/published.npz"; py "$H/tell.py" "$G/surface" "$G/traits" "$O/published.npz" "$C/told-published.json" published dec; [ "$1" != read ] || return 0
  py "$H/toy.py" "$O/toy" "$TREE/tools/us_net_income_loss_scales.json"; py "$H/pairs.py" "$O/toy" "$C/toy" "$2" ordinary 20
  V=$1; case $1 in near-*) export L2=${1#near-}; V=ordinary ;; nearguard-*) export L2=${1#nearguard-}; V=guard ;; esac; echo "strength ${L2:-none}, rows $V"; py "$H/variant.py" "$G/surface" "$G/traits" "$O/surface" "$V"; py "$H/pairs.py" "$O/surface" "$C/solve" "$2" ordinary
  py "$H/tell.py" "$G/surface" "$G/traits" "$C/solve/weights.npz" "$C/told.json" "$1" "$2"; rm -rf "$C/solve/weights.npz" "$C/solve/rows.tsv.gz" "$C/toy"
}
export H G O C S TREE; export -f py; (work "$@") > "$C/log.txt" 2>&1; rc=$?
bash "$H/seal.sh" "$C" "$S/part.bin" > /dev/null 2>&1 || { echo "seal failed"; exit 1; }
echo "rc $rc"; exit $rc
