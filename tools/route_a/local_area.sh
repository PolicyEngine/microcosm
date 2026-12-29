# shellcheck shell=bash
# Route A's US local-area build (tracker task 3.1 · 9), sourced by route_a.sh,
# which runs these functions after its national builds. The file defines
# functions and constants only; route_a.sh's settings, helpers and stage
# runner (log, fail, write_config, run_stage, stage_done, result_accepted,
# certify_command, stage_bundle_command, upload_command) are
# the ones these functions call.
#
# After the sparse build's verify, stage-bundle and upload stages, the dense
# build, the run's household file, is certified (dense-certify), verified
# with its promotion group skipped (dense-verify), staged (dense-stage-bundle,
# unless ROUTE_A_STAGING=0) and, when its report's build group passed as a
# release candidate's and the preflights were not blocked, uploaded into the
# national release without being made current (dense-upload). None of them
# runs when the dense release stage did not exit 0 or LOCAL_AREA=0.
#
# Once the sparse build's report has a passed build group (whatever its
# promotion group says) and dense-upload has exited 0, the local-area build
# reads the uploaded dense build as its donor: local-staging (R1,
# tools/build_us_acs_multispine_base.py) at the build commit, then, at
# LOCAL_COMMIT, local-fills-check (tools/check_us_acs_local_reviewed_fills.py),
# local-materialize, local-calibrate, local-qa, local-finalize and
# local-package (R2, tools/build_us_acs_local_release.py), and local-verify,
# local-stage-bundle and local-upload, as for the sparse build. A fill the
# reviewed-fill register has no ruling for stops the run for a person's
# review with exit 6 (REVIEW_EXIT_CODE); a rerun with LOCAL_COMMIT set to a
# pushed commit that holds the ruling continues in the same run directory.

#: The US local-area release, which the local-area build is a build of.
US_LOCAL_RELEASE=microcosm-us-2024-local
#: The dense build's stages, then the local-area build's, in the order they
#: run.
DENSE_BUILD_STAGES="dense-certify dense-verify dense-stage-bundle dense-upload"
LOCAL_AREA_STAGES="local-staging local-fills-check local-materialize local-calibrate local-qa local-finalize local-package local-verify local-stage-bundle local-upload"
#: The local-area tool's steps, each a stage named local-<step>.
LOCAL_RELEASE_STEPS="materialize calibrate qa finalize package"
#: The exit code of a run that stops for a person's review.
REVIEW_EXIT_CODE=6
#: The register of reviewed fills the reviewed-fill check grades against, and
#: the runbook section that says how a ruling is added.
REVIEWED_FILL_REGISTER=packages/microcosm-build/src/microcosm/build/us_runtime/acs_local_reviewed_fill_consumers.yaml
REVIEWED_FILL_RUNBOOK="section 3 of docs/us-county-files-final-build.md"
#: The local-area tools: for each, the sources whose code declares its
#: parser's options (R1's command, tools/build_us_acs_multispine_base.py,
#: runs the legacy file's parser; both build tools add host_resources'
#: options, and the local-area tool the county module's), and the options the
#: driver passes it, which the commit check asks each tool at its commit to
#: declare.
LOCAL_STAGING_SOURCES="tools/_legacy/build_us_acs_multispine_base.py packages/microcosm-build/src/microcosm/build/host_resources.py"
LOCAL_STAGING_FLAGS="--base-h5 --donor-release-manifest --puma-ladder --out-h5 --summary"
LOCAL_FILLS_CHECK_SOURCES=tools/check_us_acs_local_reviewed_fills.py
LOCAL_FILLS_CHECK_FLAGS="--staging-summary --out"
LOCAL_RELEASE_SOURCES="tools/build_us_acs_local_release.py tools/us_acs_local_county_surface.py packages/microcosm-build/src/microcosm/build/host_resources.py"
LOCAL_RELEASE_FLAGS="--stage --staging-h5 --staging-summary --checkpoint-dir --ladder --out-h5 --checks --feed --feed-sha256 --donor-snap-take-up --out --no-staging"

# What the stages found, for the hand-off record and the exit code. A stage
# that does not run leaves its value empty, and *_NOT_RUN says why.
DENSE_REL_DIR=
DENSE_NOT_RUN=
DENSE_VERDICT=
DENSE_REPORT=
DENSE_STAGED_RUN_ID=
DENSE_UPLOADED=0
DENSE_MADE_CURRENT=0
LOCAL_NOT_RUN=
LOCAL_BUILD=
LOCAL_VERDICT=
LOCAL_REPORT=
LOCAL_STAGED_RUN_ID=
LOCAL_UPLOADED=0
LOCAL_MADE_CURRENT=0
#: Why the dense and local-area stages had not finished when the hand-off
#: record was last written, or empty once they have: the record is written
#: before they run, so a run that stops in them keeps it.
LOCAL_STOPPED=
#: The hand-off record the dense and local-area stages add their results to.
HAND_OFF_RECORD=
#: The local-area build's outcome, read as Route A's exit code (3, 5 or 0),
#: once local-verify ran; empty before.
LOCAL_EXIT=

# The local-area settings, as route_a.sh reads its others: LOCAL_AREA (1, the
# default, or 0, which ends the run after its national builds, as before this
# task), LOCAL_COMMIT (the pushed commit the reviewed-fill check and the
# stages from local-materialize on run at; the build commit by default),
# LOCAL_PUMA_LADDER (the PUMA ladder R1 and R2 read), LOCAL_STAGING_ARGS (R1's
# other options) and LOCAL_RELEASE_ARGS (R2's other options, given to each of
# its steps). An option the driver sets, or one that would keep the build from
# being a release, is refused. Exits 64 on a setting it refuses.
# Whether this run builds the local-area build: LOCAL_AREA=1 in a run that
# builds, or in its dry run (--resolve), whose build checks are not skipped.
# A probe or sample run, and a run whose checks are skipped
# (ROUTE_A_CHECKS=skip, which ends at its sparse build's record), end before
# the dense build's stages, so they read no LOCAL_COMMIT and make no
# worktree of it.
local_area_builds() {
  [ "$LOCAL_AREA" = 1 ] && { [ "$MODE" = run ] || [ "$MODE" = resolve ]; } \
    && [ "${ROUTE_A_BUILD_CHECKS:-}" != skip ]
}

read_local_area_settings() {
  : "${LOCAL_AREA:=1}" "${LOCAL_COMMIT:=}" "${LOCAL_PUMA_LADDER:=}"
  : "${LOCAL_STAGING_ARGS:=}" "${LOCAL_RELEASE_ARGS:=}"
  case "$LOCAL_AREA" in
    0|1) ;;
    *) echo "LOCAL_AREA must be 0 or 1" >&2; exit 64 ;;
  esac
  if local_area_builds; then
    case "$LOCAL_PUMA_LADDER" in
      /*) ;;
      "") echo "set LOCAL_PUMA_LADDER in $ROUTE_A_ENV to the absolute path of the PUMA ladder the local-area build reads (docs/us-county-files-final-build.md, section 2), or LOCAL_AREA=0 to end the run after its national builds" >&2; exit 64 ;;
      *) echo "LOCAL_PUMA_LADDER must be an absolute path, not '$LOCAL_PUMA_LADDER'" >&2; exit 64 ;;
    esac
  fi
  local word previous=''
  for word in $LOCAL_STAGING_ARGS; do
    case "${word%%=*}" in
      --base-h5|--donor-release-manifest|--out-h5|--summary|--puma-ladder)
        echo "LOCAL_STAGING_ARGS may not carry $word: the driver sets it (the dense build is the donor; LOCAL_PUMA_LADDER is the ladder)" >&2; exit 64 ;;
      --allow-*|--max-households)
        echo "LOCAL_STAGING_ARGS may not carry $word: a staging made with it cannot be released (docs/us-county-files-final-build.md, step 1)" >&2; exit 64 ;;
    esac
  done
  for word in $LOCAL_RELEASE_ARGS; do
    [ "$previous" = --sample-fraction ] && refuse_a_local_area_sample "$word"
    case "${word%%=*}" in
      --stage|--staging-h5|--staging-summary|--checkpoint-dir|--ladder|--out-h5|--out|\
      --feed|--feed-sha256|--donor-snap-take-up|--no-staging)
        echo "LOCAL_RELEASE_ARGS may not carry $word: the driver sets it" >&2; exit 64 ;;
      --checks)
        echo "LOCAL_RELEASE_ARGS may not carry $word: set ROUTE_A_CHECKS, which passes --checks to the local-area build too" >&2; exit 64 ;;
      --allow-dirty)
        echo "LOCAL_RELEASE_ARGS may not carry $word: the local-area build runs in a clean worktree of LOCAL_COMMIT" >&2; exit 64 ;;
      --allow-*)
        echo "LOCAL_RELEASE_ARGS may not carry $word: a build made with it cannot be released" >&2; exit 64 ;;
      --donor-h5|--donor-build-manifest|--donor-release-manifest|--donor-calibration-diagnostics)
        echo "LOCAL_RELEASE_ARGS may not carry $word: staging records the dense build's files, and materialize reads them there" >&2; exit 64 ;;
      --sample-fraction)
        case "$word" in *=*) refuse_a_local_area_sample "${word#*=}" ;; esac ;;
    esac
    previous=$word
  done
}

# Exits 64 unless the local-area tool's --sample-fraction $1 is 1, the whole
# staging: package refuses a build of a household sample.
refuse_a_local_area_sample() {  # $1 = the fraction
  [[ "$1" =~ ^1(\.0*)?$ ]] && return 0
  echo "LOCAL_RELEASE_ARGS may not carry --sample-fraction $1: a build of a sample of the staging's households cannot be released" >&2
  exit 64
}

# The local-area build's input file, a row of route_a.sh's input_rows, for
# a run that builds the local-area build: checked at the start of every run,
# with the national builds' inputs, so a missing ladder stops the run before
# its days of national builds.
local_area_input_rows() {
  [ "$LOCAL_AREA" = 1 ] || return 0
  [ "$MODE" = run ] || [ "$MODE" = resolve ] || return 0
  printf 'local_puma_ladder|%s|-|-|LOCAL_PUMA_LADDER (docs/us-county-files-final-build.md, section 2)\n' "$LOCAL_PUMA_LADDER"
}

# The policyengine-us version commit $1's uv.lock locks, or nothing.
locked_policyengine_us() {  # $1 = commit
  git -C "$MAIN" show "$1:uv.lock" 2>/dev/null | "$PYTHON" -I -c '
import sys
import tomllib

try:
    packages = tomllib.loads(sys.stdin.read()).get("package") or []
except tomllib.TOMLDecodeError:
    sys.exit(0)
for package in packages:
    if isinstance(package, dict) and package.get("name") == "policyengine-us":
        print(package.get("version") or "")
        break
'
}

# check_commit's checks of LOCAL_COMMIT: held to the build commit's rule (on
# an origin branch, and reachable from origin/main when REQUIRE_ON_MAIN=1),
# descended from the build commit, and locking the same policyengine-us, so
# the local-area build reads the dense build on the engine it was made on.
check_local_commit() {  # $1 = full build sha, $2 = local-area ref; adds to COMMIT_NOTES/COMMIT_BLOCKERS
  local full=$1 ref=$2 lfull branches build_engine local_engine
  if [ "$LOCAL_AREA" != 1 ]; then
    COMMIT_NOTES+=("LOCAL_AREA=0: no local-area build, so LOCAL_COMMIT is not read")
    return
  fi
  if ! local_area_builds; then
    if [ "$MODE" = probe ] || [ "$MODE" = sample ]; then
      COMMIT_NOTES+=("a $MODE run builds no local-area build, so LOCAL_COMMIT is not read")
    else
      COMMIT_NOTES+=("a run whose build checks are skipped builds no local-area build, so LOCAL_COMMIT is not read")
    fi
    return
  fi
  lfull=$(git -C "$MAIN" rev-parse --verify --quiet "$ref^{commit}") || {
    COMMIT_BLOCKERS+=("local-area commit $ref (LOCAL_COMMIT) does not exist locally after git fetch origin"); return; }
  check_local_area_tools "$full" "$lfull"
  if [ "$lfull" = "$full" ]; then
    COMMIT_NOTES+=("the local-area build runs at the build commit $full")
    return
  fi
  branches=$(git -C "$MAIN" branch -r --contains "$lfull" 2>/dev/null | grep -v -- '->' | tr -d ' ' | tr '\n' ' ')
  if [ -z "$branches" ]; then
    COMMIT_BLOCKERS+=("local-area commit $lfull (LOCAL_COMMIT) is on no origin branch (not pushed)")
  else
    COMMIT_NOTES+=("local-area commit $lfull is on: $branches")
  fi
  if ! git -C "$MAIN" merge-base --is-ancestor "$lfull" origin/main; then
    if [ "$REQUIRE_ON_MAIN" = 1 ]; then
      COMMIT_BLOCKERS+=("local-area commit $lfull (LOCAL_COMMIT) is not reachable from origin/main (set REQUIRE_ON_MAIN=0 only for a PR-tree receipt run)")
    else
      COMMIT_NOTES+=("local-area commit $lfull is not on origin/main (REQUIRE_ON_MAIN=0: PR-tree receipt run)")
    fi
  fi
  if git -C "$MAIN" merge-base --is-ancestor "$full" "$lfull" 2>/dev/null; then
    COMMIT_NOTES+=("local-area commit $lfull descends from the build commit $full")
  else
    COMMIT_BLOCKERS+=("local-area commit $lfull (LOCAL_COMMIT) does not descend from the build commit $full: the local-area build continues the run's own builds, so LOCAL_COMMIT must be the build commit or a later commit on its history")
  fi
  build_engine=$(locked_policyengine_us "$full")
  local_engine=$(locked_policyengine_us "$lfull")
  if [ -z "$build_engine" ]; then
    COMMIT_BLOCKERS+=("cannot read the policyengine-us version uv.lock locks at the build commit $full")
  elif [ "$local_engine" != "$build_engine" ]; then
    COMMIT_BLOCKERS+=("uv.lock at the local-area commit $lfull (LOCAL_COMMIT) locks policyengine-us ${local_engine:-no readable version}, and at the build commit $full $build_engine: the local-area build must run on the engine the dense build was made on")
  else
    COMMIT_NOTES+=("uv.lock locks policyengine-us $build_engine at both the build commit and the local-area commit")
  fi
}

# Whether each local-area tool, at the commit it runs at (the staging tool
# at the build commit $1, the others at LOCAL_COMMIT $2), declares every
# option the driver passes it and every option LOCAL_STAGING_ARGS or
# LOCAL_RELEASE_ARGS gives it. An option it does not declare is a blocker:
# argparse would refuse it days into the run, or read an abbreviation as
# one of the driver's own options. A tool's sources are read as one.
check_local_area_tools() {  # $1 = full build sha, $2 = full local-area sha; adds to COMMIT_NOTES/COMMIT_BLOCKERS
  local tool commit sources flags extra word source_path source text missing
  for tool in staging fills-check release; do
    case "$tool" in
      staging) commit=$1 sources=$LOCAL_STAGING_SOURCES flags=$LOCAL_STAGING_FLAGS extra=$LOCAL_STAGING_ARGS ;;
      fills-check) commit=$2 sources=$LOCAL_FILLS_CHECK_SOURCES flags=$LOCAL_FILLS_CHECK_FLAGS extra='' ;;
      release) commit=$2 sources=$LOCAL_RELEASE_SOURCES flags=$LOCAL_RELEASE_FLAGS extra=$LOCAL_RELEASE_ARGS ;;
    esac
    for word in $extra; do
      case "$word" in --*) flags="$flags $word" ;; esac
    done
    text=''
    for source_path in $sources; do
      source=$(git -C "$MAIN" show "$commit:$source_path" 2>/dev/null) || {
        COMMIT_BLOCKERS+=("the local-area build's $source_path does not exist at $commit"); continue 2; }
      text="$text$source"$'\n'
    done
    # shellcheck disable=SC2086 # flags are a whitespace-separated option list
    if missing=$(printf '%s' "$text" | "$PYTHON" "$SCRIPT_DIR/check_flags.py" $flags 2>&1); then
      COMMIT_NOTES+=("${sources%% *} at $commit declares every option the driver passes it")
    else
      COMMIT_BLOCKERS+=("${sources%% *} at $commit does not declare: ${missing##*declare: }")
    fi
  done
}

# LW: the worktree of LOCAL_COMMIT ($LC), where the reviewed-fill check and
# the stages from local-materialize on run; the build worktree when it is the
# build commit. Call it once W is set.
prepare_local_area_worktree() {
  local console_script
  LW=$W
  local_area_builds || return 0
  if [ "$LC" != "$C" ]; then
    ensure_worktree "$LC"
    LW=$WT
  fi
  for console_script in microcosm-verify-release-build microcosm-stage-release-build \
      microcosm-publish-release-build; do
    [ -x "$LW/.venv/bin/$console_script" ] || fail "no $console_script in $LW/.venv"
  done
  log "local-area worktree $LW (LOCAL_COMMIT $LC)"
}

# The verdicts of verification report $1: its build group's, 1 or 0 for
# release_candidate, and its own, on one line.
report_verdicts() {  # $1 = the report
  "$PY" - "$1" <<'EOF'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
print(report["groups"]["build"]["verdict"], int(report.get("release_candidate") is True), report["verdict"])
EOF
}

# Whether the US release repository's releases.json lists build $1 of release
# $2, and whether it names it as the current build: "1 1", "1 0" or "0 0".
release_upload_state() {  # $1 = build ID, $2 = release
  "$TOKEN_WRAPPER" "$AGENT_SECRET" "$PY" - "$1" "$US_RELEASE_REPO" "$2" <<'EOF'
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from microcosm.data.releases_record import RELEASES_RECORD_PATH, parse_releases_record

build, repository, release_name = sys.argv[1:]
path = hf_hub_download(repo_id=repository, filename=RELEASES_RECORD_PATH, repo_type="dataset")
release = parse_releases_record(Path(path).read_bytes()).releases.get(release_name)
listed = release is not None and build in release.builds
print(int(listed), int(listed and release.current == build))
EOF
}

# The build ID release folder $1's manifest names.
release_folder_build() {  # $1 = the release folder
  "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["build"])' "$1/release_manifest.json"
}

# Sets aside the dense and local-area stages a run left from another dense
# build, and the local-area build's files, so none is kept for this one: the
# dense build is built again under a new ID only after --rebuild, which a
# certified sparse build refuses, so this finds them only after a rebuild
# that followed a sparse build set aside before its certification.
set_aside_stages_of_another_dense_build() {
  local recorded aside stage state set_aside=
  recorded=$(cat "$RUN/dense-build.id" 2>/dev/null) || recorded=
  if [ -n "$recorded" ] && [ "$recorded" != "$DENSE_RID" ]; then
    aside=set-aside-$(date +%s)
    for stage in $DENSE_BUILD_STAGES $LOCAL_AREA_STAGES; do wait_prior_supervisor "$stage"; done
    for stage in $DENSE_BUILD_STAGES $LOCAL_AREA_STAGES; do
      if [ -e "$RUN/$stage-sup" ]; then
        mv "$RUN/$stage-sup" "$RUN/$stage-sup.$aside" \
          || fail "could not set aside $RUN/$stage-sup, which read the dense build $recorded"
        set_aside="$set_aside $stage-sup"
      fi
    done
    if [ -e "$RUN/local" ]; then
      mv "$RUN/local" "$RUN/local.$aside" || fail "could not set aside $RUN/local, the local-area build on the dense build $recorded"
      set_aside="$set_aside local"
    fi
    # The package's telemetry run holds the earlier build's files, and
    # local-stage-bundle refuses another build under it.
    for state in local-package.run_id local-package.staging; do
      if [ -e "$RUN/$state" ]; then
        mv "$RUN/$state" "$RUN/$state.$aside" || fail "could not set aside $RUN/$state, the local-area package's run on the dense build $recorded"
        set_aside="$set_aside $state"
      fi
    done
    log "dense build: the stages after it read the dense build $recorded, not $DENSE_RID; set aside$set_aside (.$aside)"
  fi
  echo "$DENSE_RID" > "$RUN/dense-build.id" || fail "could not record the dense build in $RUN/dense-build.id"
}

# The dense-verify stage's command: the dense build's verification report,
# from the base's check results, the dense release's and certification's
# national_release part, with its promotion group skipped, so its verdict is
# failed and the upload never makes it current. No preflight ran on it.
dense_verify_command() {
  local -a parts=() candidates=()
  local part
  candidates=("${BASE_H5%/*}/check_results.json" "$DENSE_REL_OUT/check_results.json"
    "$DENSE_REL_DIR/national_release.check_results.json")
  for part in "${candidates[@]}"; do
    if [ -f "$part" ]; then
      parts+=(--part-results "$part")
    else
      log "dense-verify: no part file $part; the report reads no check results from it"
    fi
  done
  DENSE_VERIFY_ARGV=("$TOKEN_WRAPPER" "$AGENT_SECRET" "$W/.venv/bin/microcosm-verify-release-build"
    "$DENSE_REL_DIR" --artifact-root "$DENSE_REL_OUT/artifacts" ${parts[@]+"${parts[@]}"}
    --checks promotion=skip)
}

# The dense build's stages. The sparse build's commands, certify_command,
# stage_bundle_command and upload_command, read REL_OUT, REL_DIR,
# BUILD_FAILED_GATES and STAGED_RUN_ID; this function declares them local
# with the dense build's values, so those commands build the dense build's,
# and the sparse build's values stay for the hand-off.
run_dense_build_stages() {
  local report_before
  if [ "$LOCAL_AREA" != 1 ]; then
    DENSE_NOT_RUN="LOCAL_AREA=0"
    log "dense build: not certified, verified, staged or uploaded (LOCAL_AREA=0)"
    return 0
  fi
  if [ "$DENSE_REL_RC" != 0 ]; then
    DENSE_NOT_RUN="the dense release stage exited $DENSE_REL_RC"
    log "dense build: not certified, verified, staged or uploaded: its release stage exited $DENSE_REL_RC, so it is no local-area donor; no local-area build"
    return 0
  fi
  DENSE_REL_DIR=$DENSE_REL_OUT/releases/$REL_RELEASE
  # shellcheck disable=SC2034 # read by certify_command, stage_bundle_command and upload_command
  local REL_OUT=$DENSE_REL_OUT REL_DIR=$DENSE_REL_DIR BUILD_FAILED_GATES=0 STAGED_RUN_ID=''
  local -a CERTIFY_ARGV=() STAGE_BUNDLE_ARGV=() UPLOAD_ARGV=()
  local verdicts build_verdict candidate hub_state build
  set_aside_stages_of_another_dense_build
  wait_prior_supervisor dense-certify
  if ! stage_done dense-certify; then
    certify_command
    # A certification an earlier supervisor finished is accepted as it is.
    if ! result_accepted "$RUN/dense-certify-sup" 0 >/dev/null; then
      write_config dense-certify 45 "${CERTIFY_WALL_SECONDS:-345600}" 2000000 "$W" "$BUILD_ENV" -- \
        "${CERTIFY_ARGV[@]}"
    fi
    run_stage dense-certify 0 "Certification scores the written H5; free disk beside the build."
  fi
  [ -f "$DENSE_REL_DIR/release_manifest.json" ] || fail "dense-certify accepted but $DENSE_REL_DIR/release_manifest.json is missing"
  DENSE_REPORT=$DENSE_REL_DIR/verification_report.json
  report_before=
  if ! stage_done dense-verify; then
    # The folder's report before a verification that is to run; one an
    # earlier supervisor finished wrote its report already.
    stage_kept dense-verify "0 1" || report_before=$(report_sha256 "$DENSE_REPORT") \
      || fail "dense-verify: cannot read $DENSE_REPORT"
    dense_verify_command
    write_config dense-verify 22 7200 14400 "$W" "$BUILD_ENV" -- "${DENSE_VERIFY_ARGV[@]}"
    run_stage dense-verify "0 1"
  fi
  verify_wrote_its_report dense-verify "$DENSE_REPORT" "$report_before"
  verdicts=$(report_verdicts "$DENSE_REPORT") || fail "cannot read the verdicts of $DENSE_REPORT"
  read -r build_verdict candidate DENSE_VERDICT <<<"$verdicts"
  log "dense-verify: $DENSE_VERDICT (build group $build_verdict, promotion group skipped); report $DENSE_REPORT"
  update_hand_off
  if [ "$ROUTE_A_STAGING" = 1 ]; then
    if ! stage_done dense-stage-bundle; then
      stage_bundle_command
      write_config dense-stage-bundle 22 14400 14400 "$W" "$BUILD_ENV" -- "${STAGE_BUNDLE_ARGV[@]}"
      ( run_stage dense-stage-bundle 0 ) \
        || fail "dense-stage-bundle did not stage $DENSE_REL_DIR: $(grep '^error:' "$RUN/dense-stage-bundle-sup/run.log" 2>/dev/null | tail -1); log $RUN/dense-stage-bundle-sup/run.log"
    else
      stage_bundle_command
    fi
    DENSE_STAGED_RUN_ID=$STAGED_RUN_ID
    log "dense-stage-bundle: staged $DENSE_REL_DIR under run $DENSE_STAGED_RUN_ID"
    update_hand_off
  else
    log "dense-stage-bundle: not run (ROUTE_A_STAGING=0)"
  fi
  if [ "$PF_BLOCKED" = 1 ]; then
    DENSE_NOT_RUN="the release-gate preflights were blocked"
    log "dense-upload: not run; the release-gate preflights were blocked, so no local-area build"
    return 0
  fi
  if [ "$build_verdict" != passed ] || [ "$candidate" != 1 ]; then
    DENSE_NOT_RUN="the dense report's build group $build_verdict, release candidate $candidate"
    log "dense-upload: not run; the dense report's build group $build_verdict, release candidate $candidate, so no local-area build"
    return 0
  fi
  if ! stage_done dense-upload; then
    upload_command
    write_config dense-upload 22 28800 14400 "$W" "$BUILD_ENV" -- "${UPLOAD_ARGV[@]}"
    run_stage dense-upload 0
  fi
  build=$(release_folder_build "$DENSE_REL_DIR") || fail "cannot read the build ID from $DENSE_REL_DIR/release_manifest.json"
  hub_state=$(release_upload_state "$build" "$REL_RELEASE") || fail "cannot read whether $US_RELEASE_REPO's releases.json lists the dense build $build"
  read -r DENSE_UPLOADED DENSE_MADE_CURRENT <<<"$hub_state"
  update_hand_off
  [ "$DENSE_UPLOADED" = 1 ] || fail "dense-upload accepted but $US_RELEASE_REPO's releases.json does not list the dense build $build"
  if [ "$DENSE_MADE_CURRENT" = 1 ]; then
    LOCAL_STOPPED="the run stopped: $US_RELEASE_REPO's releases.json names the dense build $build the current build of $REL_RELEASE, which its upload must never make it"
    # MADE_CURRENT is the sparse build's (route_a.sh's section 8).
    [ "${MADE_CURRENT:-0}" = 1 ] && LOCAL_STOPPED="$LOCAL_STOPPED, so the sparse build is no longer its current build"
    update_hand_off
    fail "$US_RELEASE_REPO's releases.json names the dense build $build the current build of $REL_RELEASE, which its upload should never make it (its report's promotion group was skipped): check which build should be current before anything reads the release"
  fi
  log "dense-upload: the dense build $build uploaded to $US_RELEASE_REPO; current build: $DENSE_MADE_CURRENT"
}

# Whether stage $1 ran at LOCAL_COMMIT. A stage that runs there records the
# commit as it starts; one recorded at another commit is set aside, so it
# runs again, and so does every one after it, which recorded that commit too.
keep_only_at_local_commit() {  # $1 = stage
  local recorded
  recorded=$(cat "$RUN/$1.local_commit" 2>/dev/null) || recorded=
  [ "$recorded" = "$LC" ] && return 0
  wait_prior_supervisor "$1"
  if [ -e "$RUN/$1-sup" ]; then
    mv "$RUN/$1-sup" "$RUN/$1-sup.at-${recorded:0:12}-$(date +%s)" \
      || fail "could not set aside $RUN/$1-sup, which ran at ${recorded:-an unrecorded commit}"
    log "$1: ran at ${recorded:-an unrecorded commit}, not LOCAL_COMMIT $LC; runs again"
  fi
  echo "$LC" > "$RUN/$1.local_commit" || fail "could not record LOCAL_COMMIT in $RUN/$1.local_commit"
}

# Stops the run when stage $1, kept from an earlier run, ran with other
# settings than $2, those it would run with now, as the national stages
# refuse a kept release run whose options changed (release_ran): the steps
# after it would otherwise run with the new settings on its output. A stage
# that is to run records $2 as it starts; one kept from before the driver
# recorded settings is kept. A kept stage is one the driver accepted, or one
# the supervisor of a stopped driver finished (stage_kept).
refuse_changed_local_settings() {  # $1 = stage, $2 = its settings
  local recorded
  # A stage the supervisor of a stopped driver finished is kept as the
  # driver's own is (run_stage accepts its result), so it is compared too.
  wait_prior_supervisor "$1"
  if stage_kept "$1" 0; then
    [ -f "$RUN/$1.settings" ] || return 0
    recorded=$(cat "$RUN/$1.settings") || fail "cannot read $RUN/$1.settings"
    [ "$recorded" = "$2" ] && return 0
    fail "$1 ran with other settings than this run's: it ran with $recorded, and this run has $2. Restore those settings, or set aside $RUN/$1-sup and the local-area stages after it to build them again with these"
  fi
  printf '%s\n' "$2" > "$RUN/$1.settings" || fail "could not record $1's settings in $RUN/$1.settings"
}

# LOCAL_RUN_ID: the telemetry run local-package reports and stages under,
# and local-stage-bundle stages the bundle under, us-acs-local-release-<the
# build commit's first 12 characters>-<UTC time>. It is chosen when
# local-package first starts at LOCAL_COMMIT ($1 choose) and kept in the
# run's state, so a resumed or repeated package reports under one run; once
# package has run, it is read from there ($1 read).
local_package_run_id() {  # $1 = choose or read
  local recorded_commit='' recorded_run=''
  if [ -f "$RUN/local-package.run_id" ]; then
    read -r recorded_commit recorded_run < "$RUN/local-package.run_id"
  fi
  if [ "$recorded_commit" = "$LC" ] && [ -n "$recorded_run" ]; then
    LOCAL_RUN_ID=$recorded_run
    return 0
  fi
  [ "$1" = choose ] || fail "cannot tell the run local-package staged under at LOCAL_COMMIT $LC: $RUN/local-package.run_id names ${recorded_run:-none}${recorded_commit:+ at $recorded_commit}"
  LOCAL_RUN_ID=us-acs-local-release-${C:0:12}-$(date -u +%Y%m%dT%H%M%SZ)
  echo "$LC $LOCAL_RUN_ID" > "$RUN/local-package.run_id" || fail "could not record the package's run in $RUN/local-package.run_id"
}

# One local-area tool step's command, LOCAL_RELEASE_ARGV, in LOCAL_COMMIT's
# worktree, with the build mode as its --checks. Every step but package runs
# offline without credentials and stages nothing; package stages its run's
# files with the builder's token under LOCAL_RUN_ID, or with ROUTE_A_STAGING=0
# runs as the others with --no-staging.
local_release_command() {  # $1 = the step
  local -a launcher=("${NOSECRETS[@]}") step_args=() words=()
  # shellcheck disable=SC2206 # LOCAL_RELEASE_ARGS is split into words, as RELEASE_EXTRA_ARGS is
  words=($LOCAL_RELEASE_ARGS)
  case "$1" in
    materialize)
      step_args=(--feed "$FEED" --feed-sha256 "$FEED_SHA"
        --donor-snap-take-up "$DENSE_REL_DIR/us_snap_state_take_up.json") ;;
    package)
      step_args=(--out "$LOCAL_DIR/out")
      if [ "$ROUTE_A_STAGING" = 1 ]; then
        launcher=("$TOKEN_WRAPPER" "$AGENT_SECRET")
      else
        step_args+=(--no-staging)
      fi ;;
  esac
  LOCAL_RELEASE_ARGV=("${launcher[@]}" "$LW/.venv/bin/python" -B tools/build_us_acs_local_release.py
    --stage "$1"
    --staging-h5 "$LOCAL_DIR/acs_multispine_staging.h5"
    --staging-summary "$LOCAL_DIR/acs_multispine_staging.summary.json"
    --checkpoint-dir "$LOCAL_DIR/checkpoints" --ladder "$LOCAL_PUMA_LADDER"
    --out-h5 "$LOCAL_DIR/populace_us_2024_acs_local.h5" --checks "$ROUTE_A_BUILD_CHECKS"
    ${step_args[@]+"${step_args[@]}"} ${words[@]+"${words[@]}"})
}

# The reviewed-fill check, at LOCAL_COMMIT. Exit 0 goes on. Exit 2 whose
# refusals are all the register's (as many as its gate's failures) stops the
# run for a person's review with exit 6; with any other refusal, a refusal of
# the staging itself, the stage fails. Either way the check runs again on the
# next run.
run_reviewed_fill_check() {
  local report=$LOCAL_DIR/reviewed_fills_precheck.json rc kind
  keep_only_at_local_commit local-fills-check
  stage_done local-fills-check && return 0
  write_config local-fills-check 1 1800 3600 "$LW" "$BUILD_ENV" -- "${NOSECRETS[@]}" "$LW/.venv/bin/python" -B \
    tools/check_us_acs_local_reviewed_fills.py \
    --staging-summary "$LOCAL_DIR/acs_multispine_staging.summary.json" --out "$report"
  run_stage local-fills-check "0 2"
  rc=$(sed -n 's/^returncode=\(-\{0,1\}[0-9]*\) .*/\1/p' "$RUN/local-fills-check-sup/ACCEPTED")
  [ "$rc" = 2 ] || return 0
  mv "$RUN/local-fills-check-sup" "$RUN/local-fills-check-sup.refused-$(date +%s)" \
    || fail "could not set aside $RUN/local-fills-check-sup, which refused the staging"
  kind=$("$PY" - "$report" <<'EOF'
import json, sys
try:
    report = json.load(open(sys.argv[1], encoding="utf-8"))
    refusals = report["refusals"]
    register = report["gate"]["failures"]
except (OSError, ValueError, KeyError, TypeError):
    print("unreadable")
    sys.exit(0)
print("register" if refusals and len(refusals) == len(register) else "staging")
EOF
) || kind=unreadable
  case "$kind" in
    register)
      LOCAL_STOPPED="stopped for a reviewed-fill ruling: read $report"
      update_hand_off
      log "REVIEW NEEDED: the reviewed-fill check refused fills the register has no ruling for; read $report. Add each ruling to $REVIEWED_FILL_REGISTER as $REVIEWED_FILL_RUNBOOK says, merge it, then rerun this driver with LOCAL_COMMIT set to that pushed commit: the run goes on in $RUN, keeping every stage that finished"
      exit "$REVIEW_EXIT_CODE" ;;
    staging)
      fail "the reviewed-fill check refused the staging itself, which no ruling fixes; read $report. The staging runs at the build commit, so only a run at a new COMMIT builds it again" ;;
    *)
      fail "the reviewed-fill check exited 2 and its report $report cannot be read" ;;
  esac
}

# The local-area build, after the sparse build's report passed its build
# group (BUILD_VERDICT, section 8) and dense-upload uploaded its donor.
run_local_area_stages() {
  local step stage dense_h5 verdicts build_verdict candidate hub_state wall cpu disk env_json
  local part part_sha verify_settings staged_run report_before
  local -a parts=()
  if [ "$LOCAL_AREA" != 1 ]; then
    LOCAL_NOT_RUN="LOCAL_AREA=0"
    return 0
  fi
  # shellcheck disable=SC2153 # BUILD_VERDICT is the sparse report's, from route_a.sh's section 8
  if [ "$BUILD_VERDICT" != passed ]; then
    LOCAL_NOT_RUN="the sparse build's report has a $BUILD_VERDICT build group"
    log "local-area build: not run; the sparse build's report has a $BUILD_VERDICT build group"
    return 0
  fi
  if [ "$DENSE_UPLOADED" != 1 ]; then
    LOCAL_NOT_RUN="the dense build was not uploaded: $DENSE_NOT_RUN"
    log "local-area build: not run; the dense build, its donor, was not uploaded ($DENSE_NOT_RUN)"
    return 0
  fi
  LOCAL_DIR=$RUN/local
  mkdir -p "$LOCAL_DIR" || fail "could not create $LOCAL_DIR"
  [ -f "$LOCAL_PUMA_LADDER" ] || fail "LOCAL_PUMA_LADDER $LOCAL_PUMA_LADDER is not a file"
  dense_h5=$("$PY" - "$DENSE_REL_OUT/build_record.json" <<'EOF'
import json, sys
from pathlib import Path
record_path = Path(sys.argv[1])
layout = json.loads(record_path.read_text(encoding="utf-8"))["layout"]
print(record_path.parent / layout["artifact_root"] / layout["dataset_filename"])
EOF
) || fail "cannot read the dense build's household file from $DENSE_REL_OUT/build_record.json"
  # R1 at the build commit: the staging of the dense build's households with
  # the ACS rows. It reads public files and may fetch them, so it runs online
  # without credentials, as the probe does; the peak limits are the
  # runbook's (docs/us-county-files-final-build.md, step 1).
  refuse_changed_local_settings local-staging \
    "LOCAL_STAGING_ARGS=$LOCAL_STAGING_ARGS LOCAL_PUMA_LADDER=$LOCAL_PUMA_LADDER"
  if ! stage_done local-staging; then
    # shellcheck disable=SC2086 # LOCAL_STAGING_ARGS is split into words, as RELEASE_EXTRA_ARGS is
    write_config local-staging 45 43200 500000 "$W" \
      '{"PYTHONUNBUFFERED": "1", "POPULACE_ACS_POOL_PEAK_LIMIT_BYTES": "100000000000", "POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES": "100000000000"}' -- \
      "${PROBE_LAUNCHER[@]}" "$W/.venv/bin/python" -B tools/build_us_acs_multispine_base.py \
      --base-h5 "$dense_h5" --donor-release-manifest "$DENSE_REL_DIR/release_manifest.json" \
      --puma-ladder "$LOCAL_PUMA_LADDER" \
      --out-h5 "$LOCAL_DIR/acs_multispine_staging.h5" \
      --summary "$LOCAL_DIR/acs_multispine_staging.summary.json" $LOCAL_STAGING_ARGS
    run_stage local-staging 0
  fi
  run_reviewed_fill_check
  for step in $LOCAL_RELEASE_STEPS; do
    stage=local-$step
    keep_only_at_local_commit "$stage"
    # A package the supervisor of a stopped driver finished is kept as the
    # driver's own is, so its staging setting is checked too.
    wait_prior_supervisor "$stage"
    if [ "$step" = package ] && [ "$ROUTE_A_STAGING" = 1 ] && stage_kept "$stage" 0 \
        && [ "$(cat "$RUN/local-package.staging" 2>/dev/null)" = 0 ]; then
      fail "local-package ran with ROUTE_A_STAGING=0, so it staged no run, and local-stage-bundle would stage its release folder under a run that holds none of the package's files: rerun with ROUTE_A_STAGING=0, or set aside $RUN/local-package-sup and the local-verify, local-stage-bundle and local-upload stages' to package again with staging"
    fi
    refuse_changed_local_settings "$stage" \
      "LOCAL_RELEASE_ARGS=$LOCAL_RELEASE_ARGS LOCAL_PUMA_LADDER=$LOCAL_PUMA_LADDER ROUTE_A_BUILD_CHECKS=$ROUTE_A_BUILD_CHECKS"
    stage_done "$stage" && continue
    env_json=$BUILD_ENV
    if [ "$step" = package ]; then
      local_package_run_id choose
      # Recorded as package starts: a package an earlier supervisor finished
      # keeps the setting it ran with.
      if ! stage_kept "$stage" 0; then
        echo "$ROUTE_A_STAGING" > "$RUN/local-package.staging" \
          || fail "could not record the package's staging setting in $RUN/local-package.staging"
      fi
      if [ "$ROUTE_A_STAGING" = 1 ]; then
        env_json="{\"PYTHONUNBUFFERED\": \"1\", \"MICROCOSM_TELEMETRY_RUN_ID\": \"$LOCAL_RUN_ID\"}"
      fi
      # Package refuses to write into an earlier attempt's release folder.
      wait_prior_supervisor "$stage"
      if ! result_accepted "$RUN/$stage-sup" 0 >/dev/null && [ -e "$LOCAL_DIR/out" ]; then
        mv "$LOCAL_DIR/out" "$LOCAL_DIR/out.set-aside-$(date +%s)" \
          || fail "could not set aside $LOCAL_DIR/out, an earlier package's"
      fi
    fi
    case "$step" in
      materialize) disk=45 wall=172800 cpu=2000000 ;;
      calibrate|qa) disk=22 wall=86400 cpu=2000000 ;;
      *) disk=22 wall=14400 cpu=200000 ;;
    esac
    local_release_command "$step"
    write_config "$stage" "$disk" "$wall" "$cpu" "$LW" "$env_json" -- "${LOCAL_RELEASE_ARGV[@]}"
    run_stage "$stage" 0
  done
  [ "$ROUTE_A_STAGING" = 1 ] && local_package_run_id read
  LOCAL_REL_DIR=$LOCAL_DIR/out/releases/$US_LOCAL_RELEASE
  [ -f "$LOCAL_REL_DIR/release_manifest.json" ] || fail "local-package accepted but $LOCAL_REL_DIR/release_manifest.json is missing"
  LOCAL_BUILD=$(release_folder_build "$LOCAL_REL_DIR") || fail "cannot read the build ID from $LOCAL_REL_DIR/release_manifest.json"
  LOCAL_REPORT=$LOCAL_REL_DIR/verification_report.json
  update_hand_off
  keep_only_at_local_commit local-verify
  # The local part's check results: the tool writes them beside its
  # checkpoints, never in the release folder.
  part=$LOCAL_DIR/checkpoints/check_results.json
  part_sha=none
  if [ -f "$part" ]; then
    part_sha=$(file_sha256 "$part") || fail "cannot read the SHA-256 of $part"
  fi
  verify_settings="promotion=$ROUTE_A_PROMOTION_CHECKS part_sha256=$part_sha"
  verify_again_with_other_settings "$verify_settings"
  report_before=
  if ! stage_done local-verify; then
    if [ -f "$part" ]; then
      parts=(--part-results "$part")
    else
      log "local-verify: no part file $part; the report reads no check results from it"
    fi
    # Recorded as it starts: one an earlier supervisor finished keeps the
    # settings it ran with.
    if ! stage_kept local-verify "0 1"; then
      printf '%s\n' "$verify_settings" > "$RUN/local-verify.settings" \
        || fail "could not record local-verify's settings in $RUN/local-verify.settings"
      # The folder's report before it runs: one verified again keeps the
      # earlier report until it writes its own.
      report_before=$(report_sha256 "$LOCAL_REPORT") || fail "local-verify: cannot read $LOCAL_REPORT"
    fi
    write_config local-verify 22 7200 14400 "$LW" "$BUILD_ENV" -- "$TOKEN_WRAPPER" "$AGENT_SECRET" \
      "$LW/.venv/bin/microcosm-verify-release-build" "$LOCAL_REL_DIR" --artifact-root "$LOCAL_DIR/out" \
      ${parts[@]+"${parts[@]}"} --checks "promotion=$ROUTE_A_PROMOTION_CHECKS"
    run_stage local-verify "0 1"
  fi
  verify_wrote_its_report local-verify "$LOCAL_REPORT" "$report_before"
  verdicts=$(report_verdicts "$LOCAL_REPORT") || fail "cannot read the verdicts of $LOCAL_REPORT"
  read -r build_verdict candidate LOCAL_VERDICT <<<"$verdicts"
  log "local-verify: $LOCAL_VERDICT (build group $build_verdict); report $LOCAL_REPORT"
  update_hand_off
  if [ "$ROUTE_A_STAGING" = 1 ]; then
    keep_only_at_local_commit local-stage-bundle
    if ! stage_done local-stage-bundle; then
      # The package's run, unless it already holds a bundle of an earlier
      # report of this build, which the staging command refuses to replace:
      # then the run the verification names (verify_again_with_other_settings).
      staged_run=$LOCAL_RUN_ID
      if [ "$(cat "$RUN/local-stage-bundle.restage" 2>/dev/null)" = "$LOCAL_RUN_ID" ]; then
        staged_run=$(verification_run_id "$LOCAL_REL_DIR" "$LOCAL_DIR/out") \
          || fail "local-stage-bundle: cannot tell the run ID $LOCAL_REL_DIR, verified again, stages under"
      fi
      # Recorded as it starts: one an earlier supervisor finished keeps the
      # run it staged under.
      if ! stage_kept local-stage-bundle 0; then
        echo "$staged_run" > "$RUN/local-stage-bundle.run_id" \
          || fail "could not record local-stage-bundle's run in $RUN/local-stage-bundle.run_id"
      fi
      write_config local-stage-bundle 22 14400 14400 "$LW" "$BUILD_ENV" -- "$TOKEN_WRAPPER" "$AGENT_SECRET" \
        "$LW/.venv/bin/microcosm-stage-release-build" "$LOCAL_REL_DIR" --artifact-root "$LOCAL_DIR/out" \
        --run-id "$staged_run"
      ( run_stage local-stage-bundle 0 ) \
        || fail "local-stage-bundle did not stage $LOCAL_REL_DIR: $(grep '^error:' "$RUN/local-stage-bundle-sup/run.log" 2>/dev/null | tail -1); log $RUN/local-stage-bundle-sup/run.log"
    fi
    # Read back; a stage-bundle kept from before the driver recorded its run
    # staged under the package's.
    LOCAL_STAGED_RUN_ID=$(cat "$RUN/local-stage-bundle.run_id" 2>/dev/null) || LOCAL_STAGED_RUN_ID=
    [ -n "$LOCAL_STAGED_RUN_ID" ] || LOCAL_STAGED_RUN_ID=$LOCAL_RUN_ID
    log "local-stage-bundle: staged $LOCAL_REL_DIR under run $LOCAL_STAGED_RUN_ID"
    update_hand_off
  else
    log "local-stage-bundle: not run (ROUTE_A_STAGING=0)"
  fi
  if [ "$build_verdict" != passed ] || [ "$candidate" != 1 ]; then
    log "local-upload: not run; the local-area report's build group $build_verdict, release candidate $candidate"
    LOCAL_EXIT=3
    return 0
  fi
  keep_only_at_local_commit local-upload
  if ! stage_done local-upload; then
    write_config local-upload 22 28800 14400 "$LW" "$BUILD_ENV" -- "$TOKEN_WRAPPER" "$AGENT_SECRET" \
      /usr/bin/env "UV=$UV" "$LW/.venv/bin/microcosm-publish-release-build" "$LOCAL_REL_DIR" \
      --repo-id "$US_RELEASE_REPO" --artifact-root "$LOCAL_DIR/out"
    run_stage local-upload 0
  fi
  hub_state=$(release_upload_state "$LOCAL_BUILD" "$US_LOCAL_RELEASE") \
    || fail "cannot read whether $US_RELEASE_REPO's releases.json lists the local-area build $LOCAL_BUILD"
  read -r LOCAL_UPLOADED LOCAL_MADE_CURRENT <<<"$hub_state"
  update_hand_off
  [ "$LOCAL_UPLOADED" = 1 ] || fail "local-upload accepted but $US_RELEASE_REPO's releases.json does not list the local-area build $LOCAL_BUILD"
  log "local-upload: the local-area build $LOCAL_BUILD uploaded to $US_RELEASE_REPO; current build: $LOCAL_MADE_CURRENT"
  if [ "$LOCAL_MADE_CURRENT" = 1 ]; then LOCAL_EXIT=0; else LOCAL_EXIT=5; fi
}

# The SHA-256 of file $1.
file_sha256() {  # $1 = the file
  "$PY" -c 'import hashlib, sys
with open(sys.argv[1], "rb") as handle:
    print(hashlib.file_digest(handle, "sha256").hexdigest())' "$1"
}

# The SHA-256 of report $1, or "none" when there is none.
report_sha256() {  # $1 = the report
  if [ -f "$1" ]; then file_sha256 "$1"; else echo none; fi
}

# The run ID microcosm-stage-release-build stages verified release folder $1,
# whose artifacts are under $2, under when it names none:
# <build>-v<verified_at> (default_staged_run_id), so a build verified again
# stages as a bundle of its own.
verification_run_id() {  # $1 = the release folder, $2 = its artifact root
  "$LW/.venv/bin/python" -c 'import sys
from pathlib import Path
from microcosm.build.build_folder_staging import default_staged_run_id
print(default_staged_run_id(Path(sys.argv[1]), artifact_root=Path(sys.argv[2])))' "$1" "$2"
}

# A verify stage exits 1 when its report's verdict failed, having written
# the report; the token wrapper (with_hf_token.sh) exits 1 too when it cannot
# read the token, writing none. A verify stage $1 accepted without its report
# $2, or, when it ran in this run, without a new one (its SHA-256 before was
# $3; a folder verified again holds the earlier report until the new one is
# written), is set aside, so a rerun verifies again, and the run stops naming
# its log (review of PR #2422, as 3.1 · 6 does for its own verify stage).
verify_wrote_its_report() {  # $1 = the stage, $2 = its report, $3 = its SHA-256 before, or empty
  local aside after
  after=$(report_sha256 "$2") || fail "$1: cannot read $2"
  if [ "$after" != none ] && { [ -z "$3" ] || [ "$after" != "$3" ]; }; then
    return 0
  fi
  aside=$RUN/$1-sup.no-report-$(date +%s)
  mv "$RUN/$1-sup" "$aside" \
    || fail "$1 accepted but wrote no new report $2, and $RUN/$1-sup could not be set aside to verify again"
  fail "$1 wrote no new report $2: the token wrapper exits 1 when it cannot read the token, as a failed verification does after writing its report; log $aside/run.log. The stage is set aside, so a rerun verifies again"
}

# local-verify's settings, $1: the promotion mode and the SHA-256 of the part
# file it reads. Its report decides the upload, and whether the upload makes
# the build current, so a local-verify kept from an earlier run with other
# settings runs again (review of PR #2422), and so does local-stage-bundle
# after it. The package's run holds the earlier report's bundle, which the
# staging command does not replace, so the new report stages under its
# verification's own run (local-stage-bundle.restage). A build uploaded on
# the earlier report stops the run instead: one local-upload finished, or one
# releases.json lists though local-upload did not finish, as when its
# publication landed after its wait ended (3.1 · 7's rule, after Vahid's
# review of PR #2418), since a listed build never changes. A local-verify
# kept from before the driver recorded its settings is kept.
verify_again_with_other_settings() {  # $1 = local-verify's settings
  local recorded aside listing listed
  wait_prior_supervisor local-verify
  stage_kept local-verify "0 1" || return 0
  [ -f "$RUN/local-verify.settings" ] || return 0
  recorded=$(cat "$RUN/local-verify.settings") || fail "cannot read $RUN/local-verify.settings"
  [ "$recorded" = "$1" ] && return 0
  wait_prior_supervisor local-upload
  if stage_kept local-upload 0; then
    fail "local-verify ran with $recorded, and this run has $1, but local-upload already uploaded the local-area build $LOCAL_BUILD on that report: restore those settings (ROUTE_A_CHECKS)"
  fi
  listing=$(release_upload_state "$LOCAL_BUILD" "$US_LOCAL_RELEASE") \
    || fail "local-verify ran with $recorded, and this run has $1, and the run cannot read whether $US_RELEASE_REPO's releases.json lists the local-area build $LOCAL_BUILD, which it must know before verifying it again"
  read -r listed _ <<<"$listing"
  if [ "$listed" = 1 ]; then
    fail "local-verify ran with $recorded, and this run has $1, but $US_RELEASE_REPO's releases.json already lists the local-area build $LOCAL_BUILD, uploaded on that report though local-upload did not finish; a listed build never changes, so restore those settings (ROUTE_A_CHECKS), and the rerun uploads it again"
  fi
  aside=$(date +%s)
  mv "$RUN/local-verify-sup" "$RUN/local-verify-sup.settings-$aside" \
    || fail "could not set aside $RUN/local-verify-sup, which ran with $recorded"
  log "local-verify: ran with $recorded, and this run has $1; verifies again"
  wait_prior_supervisor local-stage-bundle
  if stage_kept local-stage-bundle 0; then
    echo "$LOCAL_RUN_ID" > "$RUN/local-stage-bundle.restage" \
      || fail "could not record in $RUN/local-stage-bundle.restage that run $LOCAL_RUN_ID holds an earlier report's bundle"
  fi
  if [ -e "$RUN/local-stage-bundle-sup" ]; then
    mv "$RUN/local-stage-bundle-sup" "$RUN/local-stage-bundle-sup.settings-$aside" \
      || fail "could not set aside $RUN/local-stage-bundle-sup, which staged the earlier report"
  fi
}

# The dense build's stages, then the local-area build's, after the national
# builds' hand-off record $1 is written. Each group's results are added to
# the record as it ends; until then the record's local_area.stopped says
# which group had not finished, so a run that stops in one (a failed stage,
# or the review stop) leaves the national builds' record, with what the
# dense build's stages did.
run_dense_and_local_area_stages() {  # $1 = the hand-off record
  HAND_OFF_RECORD=$1
  LOCAL_STOPPED="the run had not finished the dense build's stages"
  update_hand_off
  run_dense_build_stages
  LOCAL_STOPPED="the run had not finished the local-area stages"
  update_hand_off
  run_local_area_stages
  LOCAL_STOPPED=
  update_hand_off
}

# Writes what the dense and local-area stages found so far into the hand-off
# record, once run_dense_and_local_area_stages has named it. The stages call
# it as each result is known, so a run that stops in a stage keeps the
# results of those before it.
update_hand_off() {
  [ -n "$HAND_OFF_RECORD" ] || return 0
  record_dense_and_local_area "$HAND_OFF_RECORD"
}

# Adds the dense build's stage results to the hand-off record $1's
# dense_build entry, and the local-area build's as local_area.
record_dense_and_local_area() {  # $1 = the hand-off record
  "$PY" - "$1" "$DENSE_NOT_RUN" "$DENSE_VERDICT" "$DENSE_REPORT" "$DENSE_STAGED_RUN_ID" \
    "$DENSE_UPLOADED" "$DENSE_MADE_CURRENT" "$LOCAL_NOT_RUN" "$LOCAL_BUILD" "${LC:-$C}" \
    "$LOCAL_VERDICT" "$LOCAL_REPORT" "$LOCAL_STAGED_RUN_ID" "$LOCAL_UPLOADED" "$LOCAL_MADE_CURRENT" \
    "$LOCAL_STOPPED" "$US_LOCAL_RELEASE" "${RUN:-}/local-upload-sup/run.log" <<'EOF' \
    || fail "cannot add the dense and local-area builds to the hand-off record $1"
import hashlib, json, sys
(out, dense_not_run, dense_verdict, dense_report, dense_staged, dense_uploaded,
 dense_current, local_not_run, local_build, local_commit, local_verdict, local_report,
 local_staged, local_uploaded, local_current, stopped, local_release,
 upload_log) = sys.argv[1:]


def report(path):
    if not path:
        return None
    with open(path, "rb") as handle:
        return {"path": path, "sha256": hashlib.sha256(handle.read()).hexdigest()}


# What to do about the local-area build, as the national build's next
# says for it; none while its stages have not ended, which stopped says.
if stopped:
    local_next = None
elif local_not_run:
    local_next = f"No local-area build: {local_not_run}."
elif local_uploaded == "1" and local_current == "1":
    local_next = (
        f"The local-area build {local_build} is uploaded and is the current "
        f"build of {local_release}."
    )
elif local_uploaded == "1":
    local_next = (
        f"The local-area build {local_build} is uploaded to {local_release} "
        f"and is not its current build: its report, {local_report}, and the "
        f"local-upload log, {upload_log}, say why."
    )
elif local_verdict:
    local_next = (
        f"The local-area build {local_build} was verified and not uploaded: "
        "its report's build group failed, or it is no release candidate, and "
        f"the report's blocking entries, in {local_report}, name the failures."
    )
else:
    local_next = None

with open(out, encoding="utf-8") as handle:
    done = json.load(handle)
done["dense_build"].update(
    {
        "verdict": dense_verdict or None,
        "report": report(dense_report if dense_verdict else ""),
        "staged_run_id": dense_staged or None,
        "uploaded": dense_uploaded == "1",
        # Its report's promotion group is skipped, so its upload never makes
        # it current; a releases.json that names it current stops the run.
        "made_current": dense_current == "1",
        # Why its stages did not run, or stopped before its upload.
        "not_run": dense_not_run or None,
    }
)
done["local_area"] = {
    "build": local_build or None,
    "local_commit": local_commit,
    "verdict": local_verdict or None,
    "report": report(local_report if local_verdict else ""),
    "staged_run_id": local_staged or None,
    "uploaded": local_uploaded == "1",
    "made_current": local_current == "1",
    "not_run": local_not_run or None,
    "stopped": stopped or None,
    "next": local_next,
}
with open(out, "w", encoding="utf-8") as handle:
    json.dump(done, handle, indent=1)
EOF
}

# Route A's exit code: the worse of the national outcome $1 and the
# local-area outcome $2 (empty when the local-area build did not run), in
# the order 3, 4, 5, 0.
worse_exit_code() {  # $1 = the national outcome, $2 = the local-area outcome or empty
  local code worst='' rank worst_rank=9
  for code in "$1" ${2:+"$2"}; do
    case "$code" in 3) rank=0 ;; 4) rank=1 ;; 5) rank=2 ;; 0) rank=3 ;; *) rank=0 ;; esac
    if [ "$rank" -lt "$worst_rank" ]; then worst=$code; worst_rank=$rank; fi
  done
  printf '%s\n' "$worst"
}

# Logs the local-area build's outcome at the end of a run.
log_local_area_outcome() {
  case "$LOCAL_EXIT" in
    "") log "local-area build: not run (${LOCAL_NOT_RUN:-it did not reach verification})" ;;
    3) log "local-area build $LOCAL_BUILD verified ($LOCAL_VERDICT), ${LOCAL_STAGED_RUN_ID:+staged under run $LOCAL_STAGED_RUN_ID, }not uploaded: its report's build group failed or it is no release candidate" ;;
    5) log "local-area build $LOCAL_BUILD uploaded to $US_RELEASE_REPO and not made the current build of $US_LOCAL_RELEASE" ;;
    0) log "local-area build $LOCAL_BUILD uploaded; it is the current build of $US_LOCAL_RELEASE" ;;
  esac
}
