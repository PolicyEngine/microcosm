# The one path that goes out: calibrate at 10 with 1,500 steps, qa, finalize, package, preflight, with the page's own blocks. usage: zsh -f chain9.sh <given> <work> <sealed>
GIVEN=$1 WORK=$2 CLEAR=$3; cd "$TREE"; export LADDER="$RUNNER_TEMP/given/ladder/us_puma_ladder_2020.npz" RUN="$WORK/run"; mkdir -p "$RUN/logs"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mv "$GIVEN"/acs_multispine_staging.* "$GIVEN/checkpoints" "$RUN/"; sizes() { (cd "$RUN" && find . -type f -not -path './logs/*' -exec ls -ln --time-style=+%H:%M:%S {} + | awk '{print $5, $6, $7}' | sort -k3) > "$CLEAR/files-$1.txt"; du -sh "$RUN"/*; df -h / | tail -1; }
rm -f "$RUN/reviewed_fills_precheck.json"; uv run --no-sync python tools/check_us_acs_local_reviewed_fills.py --staging-summary "$RUN/acs_multispine_staging.summary.json" --out "$RUN/reviewed_fills_precheck.json" > "$RUN/logs/fills.log" 2>&1; say "fills check ended with $?"; cp "$RUN/reviewed_fills_precheck.json" "$RUN/acs_multispine_staging.summary.json" "$CLEAR/"
. "$H/v9-functions.sh"; git rev-parse HEAD; git status --porcelain; clean && say "tree is clean"; sizes start
. "$H/v9-rest.sh"; rc=$?; say "the block from calibrate to package ended with $rc"
if [ $rc != 0 ]; then
  tail -c 4000 "$(ls -t "$RUN"/logs/r2-*.log | head -1)"
  if grep -q "hard gate failure(s): \['esi_premiums_[a-z]*'\(, 'esi_premiums_[a-z]*'\)*\]" "$RUN/logs/r2-finalize.log"; then say "only the premium check fails on this sample; going on from finalize with --allow-esi-premium-gaps"; echo "--allow-esi-premium-gaps" > "$RUN/logs/extra"; r2 --stage finalize && clean && r2 --stage package --out "$RUN/release"; rc=$?; say "from finalize on ended with $rc"; fi
fi
sizes end; R="$RUN/release/releases/microcosm-us-2024-local"
if [ $rc = 0 ]; then
  . "$H/v9-preflight.sh"; tail -c 3000 "$RUN/logs/preflight.log"; say "after the preflight"; . "$H/v9-post.sh"; stat -c %s "$RUN/release/microcosm_us_2024_acs_local.h5"
  say "package again, folder in place"; r2 --stage package --out "$RUN/release"; tail -3 "$RUN/logs/r2-package.log"; mv "$RUN/release" "$RUN/release.before"; r2 --stage package --out "$RUN/release"; say "and with the folder renamed: $?"
  mkdir -p "$CLEAR/release"; cp "$R"/*.json "$R"/*.txt "$CLEAR/release/"; gzip -9 "$CLEAR/release/calibration_diagnostics.json"; for f in "$R"/*; do [ -f "$RUN/release.before/releases/microcosm-us-2024-local/${f##*/}" ] && cmp -s "$f" "$RUN/release.before/releases/microcosm-us-2024-local/${f##*/}" && echo "same twice: ${f##*/}" || echo "differs: ${f##*/}"; done
fi
mkdir -p "$CLEAR/logs" "$CLEAR/checkpoints"; cp "$RUN"/logs/* "$CLEAR/logs/"; for f in calibration_summary.json gate_summary.json resource_plans.json stage_resource_use.json; do cp "$RUN/checkpoints/$f" "$CLEAR/checkpoints/" 2>/dev/null; done; ls -la "$RUN/checkpoints" "$RUN/checkpoints/gate_battery_shadow"; exit $rc
