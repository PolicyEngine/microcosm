r2() {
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
    --county-target-loss-cap 10 --county-max-weight-ratio 5 \
    --epochs 1500 --hh-chunk 20000 --seed 0 \
    > "$RUN/logs/r2-$2.log" 2>&1; local code=$?; echo "$2 ended with $code"; return $code
}
clean() { test -z "$(git status --porcelain)" || { git status --porcelain; echo "dirty tree"; return 1; }; }
