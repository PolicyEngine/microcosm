# The chain after materialize, by the build's own shell functions, in the shell that runs this file. usage: <shell> chain.sh <given> <work> <sealed> <label>
# a: one solve and its package, no second solve. b: a first solve with the old settings on the same materialization. c: as on the laptop: solve, set aside, solve again, package, bring the first solve back, package again.
GIVEN=$1 WORK=$2 CLEAR=$3; cd "$TREE"; export LADDER="$RUNNER_TEMP/given/ladder/us_puma_ladder_2020.npz"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fresh() { export RUN="$WORK/$1"; mkdir -p "$RUN/logs"; ln "$GIVEN"/acs_multispine_staging.h5 "$GIVEN"/acs_multispine_staging.summary.json "$RUN/"; cp -r "$GIVEN/checkpoints" "$RUN/checkpoints"; echo "$2" > "$RUN/answer"; [ ! -s "$WORK/extra" ] || cp "$WORK/extra" "$RUN/logs/extra"; }
. "$H/functions.sh"; say "shell: ${ZSH_VERSION:+zsh $ZSH_VERSION}${BASH_VERSION:+bash $BASH_VERSION}"; clean && say "tree is clean"
after() { SECONDS=0; r2 --stage qa && say "qa $SECONDS s" && SECONDS=0 && r2 --stage finalize && say "finalize $SECONDS s" && SECONDS=0 && clean && r2 --stage package --out "$RUN/release" && say "package $SECONDS s"; }
# The premium check again on the solved weights: if the sample fails that and nothing else, go on with the tool's own option for it.
esi_only() {
  tail -c 3000 "$RUN/logs/r2-finalize.log"; grep -q "hard gate failure(s): \['esi_premiums_[a-z]*'\(, 'esi_premiums_[a-z]*'\)*\]" "$RUN/logs/r2-finalize.log" || { say "stopped for another reason"; return 1; }
  say "only the premium check fails on this sample; going on with --allow-esi-premium-gaps"; echo "--allow-esi-premium-gaps" > "$WORK/extra"; cp "$WORK/extra" "$RUN/logs/extra"; SECONDS=0; r2 --stage finalize && say "finalize $SECONDS s" && SECONDS=0 && clean && r2 --stage package --out "$RUN/release" && say "package $SECONDS s"
}
pre() { uv run --no-sync microcosm-publish-release-build "$RUN/release/releases/microcosm-us-2024-local" --repo-id policyengine/populace-us --artifact-root "$RUN/release" --preflight-only > "$RUN/logs/preflight$1.log" 2>&1; say "preflight$1 of ${RUN##*/} ended with $?"; }
list() { (cd "$RUN" && find . -type f -not -path './acs_multi*' -exec ls -ln --time-style=+%H:%M:%S {} + | awk '{print $5, $6, $7}' | sort -k3) > "$CLEAR/files-$1.txt"; }
keep() { mkdir -p "$CLEAR/$1"; cp "$2"/calibration_summary.json "$CLEAR/$1/" 2>/dev/null; gzip -9 -c "$2/calibration_diagnostics.json" > "$CLEAR/$1/calibration_diagnostics.json.gz"; }
say "== a: one solve"; fresh a 0; SECONDS=0; solve; say "solve ended with $?, $SECONDS s; hold: $(cat "$RUN/logs/hold")"; keep a "$RUN/checkpoints"; after || esi_only; list a; pre; du -sh "$RUN"/*
say "== b: a first solve with the old settings"; fresh b 0; echo 10 > "$RUN/logs/county-limit"; SECONDS=0; r2 --stage calibrate; say "solve ended with $?, $SECONDS s"; keep b "$RUN/checkpoints"; list b
say "== c: as on the laptop, the script asks for a second solve"; fresh c 3; SECONDS=0
solve && r2 --stage qa && r2 --stage finalize && clean && r2 --stage package --out "$RUN/release"; say "block ended with $?, $SECONDS s; hold: $(cat "$RUN/logs/hold"); limit file: $(cat "$RUN/logs/county-limit")"; keep c-second "$RUN/checkpoints"; list c-1-after-second-solve; du -sh "$RUN"/*; first=$(ls -d "$RUN"/solve-set-aside-* | head -1); ls -la "$first"
cp -r "$RUN/checkpoints/gate_battery_shadow" "$RUN/logs/gate-after-second"; SECONDS=0; use_first_solve "$first"; say "use_first_solve ended with $?, $SECONDS s; hold: $(cat "$RUN/logs/hold"); limit file: $(cat "$RUN/logs/county-limit")"; keep c-first "$RUN/checkpoints"; list c-2-after-first-is-back; ls -d "$RUN"/*; pre; du -sh "$RUN"/*; df -h /
mkdir -p "$CLEAR/logs"; for r in a b c; do for f in "$WORK/$r"/logs/*; do [ -f "$f" ] && cp "$f" "$CLEAR/logs/$r-${f##*/}"; done; done
say "comparing"; uv run --no-sync python "$H/compare.py" "$WORK" "$CLEAR"; say "compare ended with $?"
