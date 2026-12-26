#!/usr/bin/env bash
# Run one step and seal everything it says. The public log shows the step's name and exit code only. usage: run.sh <step> [arguments]
set -uo pipefail
H="$GITHUB_WORKSPACE/.github/us-read" C="$RUNNER_TEMP/clear" S="$RUNNER_TEMP/sealed" G="$RUNNER_TEMP/given" O="$RUNNER_TEMP/handed"; K=$1; shift
mkdir -p "$C" "$S" "$G" "$O" "$RUNNER_TEMP/bin"; export TREE="$GITHUB_WORKSPACE/tree" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# The laptop's caffeinate doesn't exist on Linux: this stand-in drops its options and runs the command.
cp "$H/caffeinate_standin" "$RUNNER_TEMP/bin/caffeinate"; chmod +x "$RUNNER_TEMP/bin/caffeinate"; export PATH="$RUNNER_TEMP/bin:$PATH"
py() { (cd "$TREE" && uv run --no-sync python "$@"); }
is() { test "$(sha256sum "$1" | cut -c1-64)" = "$2" || { echo "WRONG CHECKSUM $1 $(sha256sum "$1" | cut -c1-64)"; return 1; }; echo "checksum right: $(basename "$1") ${2:0:12}"; }
LADDER_SHA=39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8 FEED_SHA=0211cf41883fa865e0c63e5d45a607fde498cf842c9ccca2c6978ee753017fc0 COUNTY_SHA=d5c7b63e57b2ad7d8f2da84b1ccc9703f641052aa4e6eb766b7d08cd2a10abfa
HF=https://huggingface.co/datasets/policyengine/populace-us/resolve/5d986da457223e7546cdee72e6d53ebf2aba4167/releases ACS=https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year
room() { sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc /usr/local/.ghcup /opt/hostedtoolcache/CodeQL; sudo fallocate -l "$1" /more; sudo chmod 600 /more; sudo mkswap /more; sudo swapon /more; df -h /; free -g; }
work() {
  set -e; df -h /; [ $K = shell ] || { free -g; nproc; }
  case $K in
    shell) sw_vers; /bin/bash --version | head -1; /bin/zsh --version; python3 --version; mkdir -p "$RUNNER_TEMP/sh"; rm "$RUNNER_TEMP/bin/caffeinate"; which caffeinate shasum; python3 "$H/shell_run.py" "$H" "$RUNNER_TEMP/sh" ;;
    ladder) time py tools/build_us_puma_ladder_artifact.py --out "$O/ladder/us_puma_ladder_2020.npz" --cache-dir "$RUNNER_TEMP/geo" > "$C/ladder.log" 2>&1; is "$O/ladder/us_puma_ladder_2020.npz" $LADDER_SHA; ls -la "$O/ladder" ;;
    feed) room 8G; R="$RUNNER_TEMP/chronicle"; git init -q "$R"; git -C "$R" remote add origin https://github.com/PolicyEngine/chronicle; git -C "$R" fetch -q --depth 1 origin 00151520f356529d93725ccda1167d9fa2cb6454; git -C "$R" checkout -q FETCH_HEAD; git -C "$R" log -1 --format=%H; (cd "$R" && uv sync --frozen > "$C/chronicle-sync.log" 2>&1) ; git -C "$R" status --porcelain | head; mkdir -p "$O/feed"
      time py tools/build_us_chronicle_feed.py --chronicle-root "$R" --out "$RUNNER_TEMP/f1" --skip-artifact > "$C/feed.log" 2>&1; mv "$RUNNER_TEMP/f1/consumer_facts.jsonl" "$O/feed/district.jsonl"; rm -rf "$RUNNER_TEMP/f1"; is "$O/feed/district.jsonl" $FEED_SHA
      time py tools/build_us_chronicle_feed.py --chronicle-root "$R" --out "$RUNNER_TEMP/f2" --skip-artifact --scope packages/microcosm-build/src/microcosm/build/us/chronicle_county_facts_scope.json > "$C/county.log" 2>&1; mv "$RUNNER_TEMP/f2/consumer_facts.jsonl" "$O/feed/county.jsonl"; is "$O/feed/county.jsonl" $COUNTY_SHA; ls -la "$O/feed" ;;
    r1) room 24G; is "$G/ladder/us_puma_ladder_2020.npz" $LADDER_SHA; D="$RUNNER_TEMP/down" RUN="$RUNNER_TEMP/run" N="$RUNNER_TEMP/national"; mkdir -p "$D" "$RUN/logs"; L=$HF/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z
      curl -sSL --retry 5 -o "$D/donor.h5" "$L/microcosm_us_2024.h5" & curl -sSL --retry 5 -o "$D/csv_hus.zip" "$ACS/csv_hus.zip" & curl -sSL --retry 5 -o "$D/csv_pus.zip" "$ACS/csv_pus.zip" & curl -sSL --retry 5 -o "$D/release_manifest.json" "$L/release_manifest.json"; curl -sSL --retry 5 -o "$D/run_identity.json" "$HF/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/run_identity.json"; wait; ls -la "$D"
      is "$D/csv_hus.zip" 8281008e53de98f0ef81e7a2ee5a8725991dda1ecfd2713ead73246425e515d0; is "$D/csv_pus.zip" afdc6d90c6e2f0bab365ed32d95ba4c4d8ac651162f46ac7861295b2dc469894
      py "$H/sample.py" acs "$D" "$G/ladder/us_puma_ladder_2020.npz" "$RUNNER_TEMP/acs" "$RUNNER_TEMP/acs-manifest.json"; py "$H/sample.py" donor "$D/donor.h5" "$D/release_manifest.json" "$D/run_identity.json" "$N"; rm -rf "$D"; df -h /
      export DONOR_H5="$N/artifacts/microcosm_us_2024.h5" DONOR_DIR="$N/releases/microcosm-us-2024-national"; echo "R1 starts $(date -u)"
      # The build's own first command with one option more: --source-manifest, for the sample of the Census files.
      (cd "$TREE" && time POPULACE_ACS_POOL_PEAK_LIMIT_BYTES=100000000000 POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES=100000000000 \
      caffeinate -ims uv run --no-sync python tools/build_us_acs_multispine_base.py --source-manifest "$RUNNER_TEMP/acs-manifest.json" \
        --base-h5 "$DONOR_H5" --donor-release-manifest "$DONOR_DIR/release_manifest.json" --out-h5 "$RUN/acs_multispine_staging.h5" --summary "$RUN/acs_multispine_staging.summary.json" \
        --inputs-dir "$RUNNER_TEMP/acs" --puma-ladder "$G/ladder/us_puma_ladder_2020.npz" --period 2024 --seed 0 --geography-seed 0 --acs-share 0.8 --n-estimators 32 --max-targets-per-fit 8 --chunksize 100000 \
        --donor-channel auto --location-rule legacy --hours-under15-policy us_hours_under15_zero_completion_v1 > "$RUN/logs/r1.log" 2>&1) && rc=0 || rc=$?; cp "$RUN/logs/r1.log" "$C/r1.log"; echo "R1 ended with $rc $(date -u)"; test $rc = 0
      py tools/check_us_acs_local_reviewed_fills.py --staging-summary "$RUN/acs_multispine_staging.summary.json" --out "$RUN/reviewed_fills_precheck.json" > "$C/fills.log" 2>&1 && echo "fills check 0" || echo "fills check $?"; cp "$RUN/acs_multispine_staging.summary.json" "$C/"; ls -la "$RUN"
      mkdir -p "$O/staging"; mv "$RUN"/acs_multispine_staging.* "$O/staging/"; cp "$DONOR_DIR/us_snap_state_take_up.json" "$O/staging/" ;;
    mat) room 24G; command -v zsh || sudo apt-get install -y -qq zsh > /dev/null 2>&1; export RUN="$RUNNER_TEMP/run" LADDER="$G/ladder/us_puma_ladder_2020.npz" FEED="$G/feed/district.jsonl" FEED_SHA256=$FEED_SHA COUNTY_FACTS="$G/feed/county.jsonl" COUNTY_FACTS_SHA256=$COUNTY_SHA DONOR_SNAP_TAKE_UP="$G/staging/us_snap_state_take_up.json"; mkdir -p "$RUN/logs"; mv "$G"/staging/acs_multispine_staging.* "$RUN/"
      # The shell functions as they are, but for the three workers, which this machine has no memory for: the chunks run in one process.
      sed 's/MICROCOSM_LOCAL_MATERIALIZE_WORKERS=3/MICROCOSM_LOCAL_MATERIALIZE_WORKERS=serial/' "$H/functions.sh" > "$RUNNER_TEMP/f.sh"
      (cd "$TREE" && time zsh -f -c '. "$RUNNER_TEMP/f.sh"; clean && r2 --stage materialize --feed "$FEED" --feed-sha256 "$FEED_SHA256" --donor-snap-take-up "$DONOR_SNAP_TAKE_UP" --county-facts "$COUNTY_FACTS" --county-facts-sha256 "$COUNTY_FACTS_SHA256" --sample-fraction 1.0') && rc=0 || rc=$?
      cp "$RUN"/logs/* "$C/"; for f in county_support.json stage_resource_use.json resource_plans.json run_identity.json materialize_rss.json; do cp "$RUN/checkpoints/$f" "$C/" 2>/dev/null || true; done; ls -la "$RUN" "$RUN/checkpoints" || true; free -g; test $rc = 0; mkdir -p "$O/checkpoint"; rm -rf "$RUN/checkpoints/materialize_chunks"; mv "$RUN"/acs_multispine_staging.* "$RUN/checkpoints" "$O/checkpoint/" ;;
    zsh|bash) room 16G; command -v zsh || sudo apt-get install -y -qq zsh > /dev/null 2>&1; W="$RUNNER_TEMP/work"; mkdir -p "$W"; if [ $K = zsh ]; then zsh -f "$H/chain.sh" "$G/checkpoint" "$W" "$C"; else sed -i 's/steps=4000;/steps=400;/' "$H/functions.sh"; bash "$H/chain.sh" "$G/checkpoint" "$W" "$C"; fi ;;
    v9) room 16G; command -v zsh || sudo apt-get install -y -qq zsh > /dev/null 2>&1; W="$RUNNER_TEMP/work"; mkdir -p "$W"; zsh -f "$H/chain9.sh" "$G/checkpoint" "$W" "$C" ;;
    again) room 16G; command -v zsh || sudo apt-get install -y -qq zsh > /dev/null 2>&1; W="$RUNNER_TEMP/work"; mkdir -p "$W"; sed -i 's/steps=4000;/steps=400;/' "$H/functions-new.sh"; grep -n "steps=" "$H/functions-new.sh"; zsh -f "$H/chain3.sh" "$G/checkpoint" "$W" "$C" ;;
  esac
}
export H G O C S; export -f py is room; (work "$@") > "$C/log.txt" 2>&1; rc=$?
rm -f "$S/part.bin"; bash "$H/seal.sh" "$C" "$S/part.bin" > /dev/null 2>&1 || { echo "step $K: seal failed"; exit 1; }
echo "step $K: rc $rc"; exit $rc
