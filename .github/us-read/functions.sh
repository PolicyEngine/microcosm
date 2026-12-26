export KEEP_SCRIPT=$H/keep_standin.py
r2() {
  local limit; limit="$(cat "$RUN/logs/county-limit" 2>/dev/null || echo 200)"
  local steps=4000; test "$limit" != 10 || steps=1500
  test ! -e "$RUN/logs/r2-$2.log" || mv "$RUN/logs/r2-$2.log" "$RUN/logs/r2-$2.before-$(date +%H%M%S).log"
  MICROCOSM_LOCAL_MATERIALIZE_WORKERS=3 \
  caffeinate -ims uv run --no-sync python tools/build_us_acs_local_release.py "$@" \
    --staging-h5 "$RUN/acs_multispine_staging.h5" \
    --staging-summary "$RUN/acs_multispine_staging.summary.json" \
    --checkpoint-dir "$RUN/checkpoints" --ladder "$LADDER" \
    --out-h5 "$RUN/populace_us_2024_acs_local.h5" \
    --families snap,medicaid,soi,age,aca,ssa --geographies state,cd,county --soi-mode state_county \
    --county-column county_fips_2023 --county-holdout-fraction 0.1 \
    --county-holdout-salt acs-local-county-v1 --county-min-support 3 \
    --county-target-loss-cap "$limit" --county-max-weight-ratio 5 \
    --epochs "$steps" --hh-chunk 20000 --seed 0 \
    > "$RUN/logs/r2-$2.log" 2>&1; local code=$?; echo "$2 ended with $code"; return $code
}
clean() { test -z "$(git status --porcelain)" || { git status --porcelain; echo "dirty tree"; return 1; }; }
set_aside() {
  local to="$RUN/solve-set-aside-$(date +%H%M%S)" f
  test -f "$RUN/populace_us_2024_acs_local.h5" && test -f "$RUN/checkpoints/consumer_export.json" || { echo "no finished solve here; nothing moved"; return 1; }
  mkdir "$to" && mv "$RUN/populace_us_2024_acs_local.h5" "$to/" || return 1
  for f in weights_latest.npz calibration_summary.json calibration_diagnostics.json county_reliability.json county_reliability.csv \
           consumer_export.json consumer_reviewed_null_fills.json spine_qa.json \
           us_snap_caseload_composition_holdout.json us_snap_state_fit.json; do
    test ! -e "$RUN/checkpoints/$f" || mv "$RUN/checkpoints/$f" "$to/" || return 1
  done
  for f in resource_plans.json stage_resource_use.json; do
    test ! -e "$RUN/checkpoints/$f" || cp "$RUN/checkpoints/$f" "$to/" || return 1
  done
  echo "that solve is now in $to"
}
solve_at_10() {
  echo yes > "$RUN/logs/hold" && echo 10 > "$RUN/logs/county-limit" && clean && r2 --stage calibrate || return 1
  python3 -I "$KEEP_SCRIPT" "$RUN/checkpoints/calibration_diagnostics.json" --second > "$RUN/logs/keep-2.txt" 2>&1
  cat "$RUN/logs/keep-2.txt"; echo "The upload waits for our word."
}
use_first_solve() {
  local first="${1:?name the folder of the first solve}" f
  echo yes > "$RUN/logs/hold" || return 1
  test -f "$first/populace_us_2024_acs_local.h5" && test -f "$first/consumer_export.json" || { echo "no finished solve in $first; nothing moved"; return 1; }
  set_aside || return 1
  mv "$first/populace_us_2024_acs_local.h5" "$RUN/" || return 1
  for f in "$first"/*; do mv -f "$f" "$RUN/checkpoints/" || return 1; done
  test ! -e "$RUN/release" || mv "$RUN/release" "$RUN/release-second-solve" || return 1
  echo 200 > "$RUN/logs/county-limit"
  r2 --stage qa && r2 --stage finalize && clean && r2 --stage package --out "$RUN/release"
}
solve() {
  local answer
  test "$(shasum -a 256 "$KEEP_SCRIPT" | cut -c1-64)" = "0d6187b762bfa0c34ed99c8a681264c263b152d082aede094d07226d8a313249" || { echo "KEEP_SCRIPT doesn't name the attached keep_or_solve_again.py"; return 1; }
  echo yes > "$RUN/logs/hold"; echo 200 > "$RUN/logs/county-limit"
  clean && r2 --stage calibrate || return 1
  python3 -I "$KEEP_SCRIPT" "$RUN/checkpoints/calibration_diagnostics.json" > "$RUN/logs/keep.txt" 2>&1; answer=$?
  cat "$RUN/logs/keep.txt"
  case $answer in
    0) echo no > "$RUN/logs/hold" ;;
    4) echo "The stages carry on. The upload waits for our word." ;;
    3) set_aside && solve_at_10 ;;
    *) echo "Stopped. Please post the lines above and leave the folder as it is."; return 1 ;;
  esac
}
