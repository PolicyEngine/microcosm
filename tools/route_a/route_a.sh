#!/bin/bash
# Route A (microcosm epic #956, acceleration A): a from-scratch US base, then a
# --base-h5 release candidate on the committed labelled Ledger feed, then the
# release-gate preflight and the publisher's --preflight-only check.
#
# Builds the base and two release builds on it, and stops there: the dense
# build, with every household, then the sparse build of SPARSE_HOUSEHOLDS
# households on the same base and compiled targets (the release tool's L0
# and refit arm), which is the build the run probes and certifies. Each is
# written, checked by its own gates and recorded, and nothing is publishable.
# Before the release starts, its gates are dry-run on the fresh base
# (ROUTE_A_DRY_RUN=1, the default, when ROUTE_A_CHECKS is enforce), so a
# certain failure stops the run in minutes, not hours. ROUTE_A_CHECKS
# (enforce, report or skip) says how the base's and the release's own checks
# run. A build has no tier. --certify (or ROUTE_A_CERTIFY=1)
# on the same RUN_ROOT then certifies the sparse build at the tier
# ROUTE_A_CERTIFY_TIER chooses (the release's post-export checks and its
# manifests, tools/certify_build.py), runs the preflights (no Hub
# reads; the publisher's simulates the build in a uv environment it installs
# from PyPI), and leaves publication to Max (microcosm#1585 item 11). A build
# that failed its release gates is kept, and only
# ROUTE_A_CERTIFY_TIER=evidence, with an owner for each failure, certifies
# it. Release and certification staging telemetry is enabled unless
# ROUTE_A_STAGING=0.
#
# Usage: ./route_a.sh [--resolve|--rebuild|--probe|--certify|--sample]
#   (none)     builds: the base, its preflight, the release-gate dry run and
#              the release, which calibrates, exports and checks the dense
#              build, then the sparse release's dry run and the sparse
#              release, then stops with ROUTE_A_BUILT.json. Accepted stages
#              are skipped; a rerun with another SPARSE_HOUSEHOLDS builds only
#              the sparse build again.
# --resolve    fetches refs, hashes inputs, and checks commit pins; no stages.
# --rebuild    sets the accepted builds aside (they stay on disk) and builds
#              both releases again on the accepted base, under new build IDs.
# --probe      probes the accepted sparse build on a 5% household sample with
#              certification's own post-export checks (about 10 hours), and
#              stops. It certifies nothing.
# --certify    runs every stage, certification included; accepted stages are
#              skipped, so after a build it certifies the sparse build.
# --sample     builds no base: draws a household sample (5% by default) of
#              the base H5 SAMPLE_BASE_H5 names, which SAMPLE_BASE_SHA pins,
#              with tools/sample_us_base_households.py, dry-runs the release's
#              gates on it, and builds the release on it with --sample-receipt,
#              without staging. It stops at the build record with
#              ROUTE_A_SAMPLED.json and certifies nothing. With
#              SAMPLE_DRAWN_RECEIPT and SAMPLE_DRAWN_SHA it draws no sample and
#              builds on the one another run drew (tools/run_us_before_after.py
#              does this).
# Settings come from ROUTE_A_ENV, defaulting to route_a.env beside this script.
# Memory: the supervisor stops a stage whose processes pass the memory budget,
# MICROCOSM_MEMORY_BUDGET (75% of memory by default). A stage that runs a
# pooled stage first waits for free memory for that pool's parent and one
# worker, as the pool planner plans them (stage_memory.py); every other stage
# starts without waiting for memory, and the run is refused before its first
# stage when the planner refuses one it will start.
# Accepted stages are skipped on restart. Live supervisors are waited for;
# failed attempts are moved aside. Releases use fresh IDs and shared caches.
set +x
set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROUTE_A_ENV=${ROUTE_A_ENV:-$SCRIPT_DIR/route_a.env}
SUP=$SCRIPT_DIR/supervise.py
STAGE_MEMORY=$SCRIPT_DIR/stage_memory.py
SAMPLER=$SCRIPT_DIR/sample_series.py
TOKEN_WRAPPER=$SCRIPT_DIR/with_hf_token.sh
GIB=1073741824

MODE=run
CERTIFY_FLAG=0
REBUILD=0
USAGE="usage: $0 [--resolve|--rebuild|--probe|--certify|--sample]"
case "${1:-}" in
  --resolve|--dry-run) MODE=resolve ;;
  --certify) CERTIFY_FLAG=1 ;;
  --rebuild) REBUILD=1 ;;
  --probe) MODE=probe ;;
  --sample) MODE=sample ;;
  "") ;;
  -h|--help) sed -n '2,/^set +x$/p' "$0"; exit 0 ;;
  *) echo "$USAGE" >&2; exit 64 ;;
esac
[ $# -le 1 ] || { echo "$USAGE (one mode at a time)" >&2; exit 64; }

[ -f "$ROUTE_A_ENV" ] || { echo "missing settings: $ROUTE_A_ENV (copy route_a.env.example)" >&2; exit 64; }
# shellcheck source=/dev/null
. "$ROUTE_A_ENV"
: "${PE:?set PE in route_a.env}" "${MAIN:?set MAIN}" "${WT_ROOT:?set WT_ROOT}"
: "${RUN_ROOT:?set RUN_ROOT}" "${CHAIN_ROOT:?set CHAIN_ROOT}" "${CHAIN_LOG:?set CHAIN_LOG}"
: "${DISK_PATH:?set DISK_PATH}" "${UV:?set UV}" "${PYTHON:?set PYTHON}"
: "${STORAGE:?set STORAGE}" "${EDU:?set EDU}" "${FEED:?set FEED}"
: "${LADDER:?set LADDER}" "${SSI:?set SSI}" "${SCF:?set SCF}"
: "${AGENT_SECRET:?set AGENT_SECRET}" "${ROUTE_A_STAGING=1}"
# The free memory a stage waits for is not a setting (tracker task 2.6 · 4): a
# stage that runs a pooled stage waits for what the pool planner plans for it,
# every other stage waits for none, and every stage is stopped at the memory
# budget. A settings file that still sets the old figures is refused.
for retired in RELEASE_RAM_GIB SAMPLE_RAM_GIB; do
  if [ -n "${!retired+set}" ]; then
    echo "$retired is no longer read: a stage waits for free memory only when it runs a pooled stage, for what the pool planner plans, and every stage is stopped at the memory budget, MICROCOSM_MEMORY_BUDGET (75% of memory by default). Remove $retired from $ROUTE_A_ENV or the environment." >&2
    exit 64
  fi
done
case "$ROUTE_A_STAGING" in 0|1) ;; *) echo "ROUTE_A_STAGING must be 0 or 1" >&2; exit 64 ;; esac
: "${ROUTE_A_CERTIFY=0}"
[ "$CERTIFY_FLAG" = 1 ] && ROUTE_A_CERTIFY=1
case "$ROUTE_A_CERTIFY" in 0|1) ;; *) echo "ROUTE_A_CERTIFY must be 0 or 1" >&2; exit 64 ;; esac
# 1 makes a run that certifies treat an accepted release as a rerun that only
# builds does: it verifies the release's inputs again, and stops unless the
# dense and sparse builds ran with this run's commands and inputs. With 0,
# changing the sparse settings rebuilds the sparse release.
: "${RELEASE_MUST_MATCH:=0}"
case "$RELEASE_MUST_MATCH" in 0|1) ;; *) echo "RELEASE_MUST_MATCH must be 0 or 1" >&2; exit 64 ;; esac
# The tier certification chooses (microcosm#1585 item 11): certified, into the
# national release, or evidence, into the evidence release, with the per-run
# owners file ROUTE_A_EVIDENCE_FAILURE_OWNERS (an absolute path) checked ahead
# of the standing register.
: "${ROUTE_A_CERTIFY_TIER=certified}" "${ROUTE_A_EVIDENCE_FAILURE_OWNERS=}"
case "$ROUTE_A_CERTIFY_TIER" in certified|evidence) ;; *) echo "ROUTE_A_CERTIFY_TIER must be certified or evidence" >&2; exit 64 ;; esac
if [ -n "$ROUTE_A_EVIDENCE_FAILURE_OWNERS" ]; then
  [ "$ROUTE_A_CERTIFY_TIER" = evidence ] || { echo "ROUTE_A_EVIDENCE_FAILURE_OWNERS needs ROUTE_A_CERTIFY_TIER=evidence" >&2; exit 64; }
  case "$ROUTE_A_EVIDENCE_FAILURE_OWNERS" in /*) ;; *) echo "ROUTE_A_EVIDENCE_FAILURE_OWNERS must be an absolute path" >&2; exit 64 ;; esac
fi
# How the base's and the release's checks run, passed to both tools as their
# --checks option (the README's settings table). enforce, the default, passes
# nothing, so the tools stop on a failed check as they always have; report
# runs every check and records the failures without stopping on them; skip
# runs none. The release-dry-run stage runs only at enforce, the
# preflight-base and preflight-release stages also accept their failure (exit
# 1) at report and do not run at skip. A build whose checks were skipped is
# never certified, and one whose checks were reported is certified only at the
# evidence tier.
: "${ROUTE_A_CHECKS:=enforce}"
case "$ROUTE_A_CHECKS" in enforce|report|skip) ;; *) echo "ROUTE_A_CHECKS must be enforce, report or skip" >&2; exit 64 ;; esac
if [ "$ROUTE_A_CHECKS" = skip ] && [ "$ROUTE_A_CERTIFY" = 1 ]; then
  echo "--certify (ROUTE_A_CERTIFY=1) does not certify a build with ROUTE_A_CHECKS=skip, which runs none of its checks: set ROUTE_A_CHECKS to enforce or report" >&2
  exit 64
fi
if [ "$ROUTE_A_CHECKS" = report ] && [ "$ROUTE_A_CERTIFY" = 1 ] && [ "$ROUTE_A_CERTIFY_TIER" = certified ]; then
  echo "--certify (ROUTE_A_CERTIFY=1) does not certify a build with ROUTE_A_CHECKS=report at the certified tier: its checks, or its base's, may have failed without stopping it. Set ROUTE_A_CERTIFY_TIER=evidence, or ROUTE_A_CHECKS=enforce" >&2
  exit 64
fi
# The base command's --checks, empty at enforce.
BASE_CHECKS_ARGS=()
[ "$ROUTE_A_CHECKS" = enforce ] || BASE_CHECKS_ARGS=(--checks "$ROUTE_A_CHECKS")
# --sample: the base H5 it samples, pinned by its sha256, the fraction of its
# source households it draws and the draw's seed. Its stages are stopped at the
# memory budget, as a full build's are: 24 GiB on a 32 GiB machine by default.
# It never stages and never certifies. SAMPLE_DRAWN_RECEIPT and SAMPLE_DRAWN_SHA,
# together, name a sample another run drew with these settings, by its
# sampler's receipt and its sampled H5's sha256: the run draws none and builds
# on that one, so two commits' builds read the same households.
if [ "$MODE" = sample ]; then
  [ -n "${SAMPLE_BASE_H5:-}" ] || { echo "--sample needs SAMPLE_BASE_H5, the base H5 it samples" >&2; exit 64; }
  [[ ${SAMPLE_BASE_SHA:-} =~ ^[0-9a-f]{64}$ ]] || { echo "--sample needs SAMPLE_BASE_SHA, the sha256 of SAMPLE_BASE_H5 in 64 lowercase hexadecimal digits" >&2; exit 64; }
  : "${SAMPLE_FRACTION:=0.05}" "${SAMPLE_SEED:=0}"
  : "${SAMPLE_DRAWN_RECEIPT:=}" "${SAMPLE_DRAWN_SHA:=}"
  if [ -n "$SAMPLE_DRAWN_RECEIPT" ] && [ -z "$SAMPLE_DRAWN_SHA" ]; then
    echo "SAMPLE_DRAWN_RECEIPT needs SAMPLE_DRAWN_SHA, the sha256 of the sampled H5 its receipt names" >&2; exit 64
  fi
  if [ -n "$SAMPLE_DRAWN_SHA" ]; then
    [ -n "$SAMPLE_DRAWN_RECEIPT" ] || { echo "SAMPLE_DRAWN_SHA needs SAMPLE_DRAWN_RECEIPT, the receipt of the sample another run drew" >&2; exit 64; }
    [[ $SAMPLE_DRAWN_SHA =~ ^[0-9a-f]{64}$ ]] || { echo "SAMPLE_DRAWN_SHA must be the sha256 of the drawn sample's H5 in 64 lowercase hexadecimal digits" >&2; exit 64; }
  fi
  [[ $SAMPLE_FRACTION =~ ^(0?\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] || { echo "SAMPLE_FRACTION must be a decimal above 0 and at most 1, such as 0.05" >&2; exit 64; }
  [[ $SAMPLE_SEED =~ ^[0-9]+$ ]] || { echo "SAMPLE_SEED must be a whole number" >&2; exit 64; }
  [ "$ROUTE_A_CERTIFY" = 0 ] || { echo "--sample stops at the build record and certifies nothing: set ROUTE_A_CERTIFY=0" >&2; exit 64; }
  [ -z "${BASE_FROM_RUN:-}" ] || { echo "BASE_FROM_RUN does not combine with --sample, which draws its base from SAMPLE_BASE_H5" >&2; exit 64; }
  ROUTE_A_STAGING=0
fi
for folder in RUN_ROOT BASE_FROM_RUN; do
  case "${!folder:-}" in *$'\n'*) echo "$folder may not hold a line break" >&2; exit 64 ;; esac
done
mkdir -p "$RUN_ROOT"
# From here on each folder has one name, however it was spelled (a doubled
# slash, a link, another letter case): supervisor_running looks for the run
# folder by its name. /bin/pwd, since bash 3.2's own keeps the letter case.
RUN_ROOT=$(cd -- "$RUN_ROOT" && /bin/pwd -P) || { echo "cannot read RUN_ROOT" >&2; exit 64; }
LOG=$RUN_ROOT/route_a.log
: "${COMMIT:=}" "${REQUIRE_ON_MAIN:=1}" "${REQUIRE_SPM_ROLE:=1}" "${PREFLIGHT_COMMIT:=}"
: "${PREFLIGHT_NEW_LINEAGE_ARGS:=}" "${EARLY_START_AFTER_HEAVY:=0}" "${PRUNE_BASE_CHECKPOINTS:=0}"
: "${RELEASE_EXTRA_ARGS:=}" "${REFERENCE_BUILD:=}"
# The export input-mass check compares the export with the national line's
# current build (microcosm#2088). The run resolves it once, from the Hub's
# releases.json, with the build commit's resolver, and keeps it here: a rerun,
# --rebuild included, compares with the build the run started with, and a
# fresh RUN_ROOT resolves again. REFERENCE_BUILD names a listed build
# instead, which the record marks as pinned. EXPORT_MASS_REF_H5 named a file
# by hand, with no pin, so a settings file that still sets it is refused.
[ -z "${EXPORT_MASS_REF_H5:-}" ] || { echo "EXPORT_MASS_REF_H5 is retired: the run resolves its export input-mass reference from the Hub's releases.json (tools/resolve_us_reference.py). Remove it, and --export-input-mass-reference-h5 from RELEASE_EXTRA_ARGS; set REFERENCE_BUILD to compare with another listed build" >&2; exit 64; }
# RELEASE_DESPITE_PREFLIGHT_FAIL=1 let the run go on after a base preflight
# that failed, and QRF_TAIL_EXCLUSIONS named a QRF tail exclusion register the
# release read. Both are retired, so a settings file that still sets one to a
# value that would change the run is refused. 0 and empty changed nothing and
# are accepted: settings files copied from route_a.env.example set
# RELEASE_DESPITE_PREFLIGHT_FAIL to 0. QRF_TAIL_EXCLUSIONS_SHA is not read.
case "${RELEASE_DESPITE_PREFLIGHT_FAIL:-0}" in
  0) ;;
  *) echo "RELEASE_DESPITE_PREFLIGHT_FAIL is retired: set ROUTE_A_CHECKS=report to run the preflight-base and preflight-release stages, the base and the release with their failed checks recorded, without stopping on them. Remove RELEASE_DESPITE_PREFLIGHT_FAIL from $ROUTE_A_ENV or the environment" >&2; exit 64 ;;
esac
[ -z "${QRF_TAIL_EXCLUSIONS:-}" ] || { echo "QRF_TAIL_EXCLUSIONS is retired: the release tool reads its QRF tail exclusions from the committed list packages/microcosm-build/src/microcosm/build/us/qrf_tail_reviewed_exclusions.json. Remove QRF_TAIL_EXCLUSIONS and QRF_TAIL_EXCLUSIONS_SHA from $ROUTE_A_ENV or the environment" >&2; exit 64; }
[[ -z $REFERENCE_BUILD || $REFERENCE_BUILD =~ ^[A-Za-z0-9._-]+$ ]] || { echo "REFERENCE_BUILD must be a build ID of microcosm-us-2024-national" >&2; exit 64; }
REFERENCE_DIR=$RUN_ROOT/reference
EXPORT_MASS_REF_RECORD=$REFERENCE_DIR/input_mass_reference.json
EXPORT_MASS_REF_SHA=
REFERENCE_RESOLVER=tools/resolve_us_reference.py
REFERENCE_RESOLVER_FLAGS="--output-dir${REFERENCE_BUILD:+ --build}"
: "${RESOURCE_WAIT_HOURS:=12}"
# The run directory (run-<12-character commit>) of an earlier run whose
# accepted base this run's release builds on. This run then builds no base
# and hashes none of the base's raw inputs, and its release starts from that
# run's compiled target frame when that run left one, so it compiles its
# targets again only when the frame's identity no longer matches (README,
# "Building on another run's base").
: "${BASE_FROM_RUN:=}"
if [ -n "${BASE_FROM_RUN:-}" ]; then
  case "$BASE_FROM_RUN" in /*) ;; *) echo "BASE_FROM_RUN must be an absolute path" >&2; exit 64 ;; esac
  [ -f "$BASE_FROM_RUN/base-sup/ACCEPTED" ] || { echo "BASE_FROM_RUN $BASE_FROM_RUN has no accepted base (base-sup/ACCEPTED)" >&2; exit 64; }
  [ -f "$BASE_FROM_RUN/base.sha256" ] || { echo "BASE_FROM_RUN $BASE_FROM_RUN has no base.sha256" >&2; exit 64; }
  BASE_FROM_RUN=$(cd -- "$BASE_FROM_RUN" && /bin/pwd -P) || { echo "cannot read BASE_FROM_RUN" >&2; exit 64; }
  # The mode the base's checks ran in: the value of the last --checks in the
  # base command its supervisor recorded in COMMAND.json, as argparse reads it,
  # or enforce when the command has none. The command may start with a
  # launcher (with_hf_token.sh and its helper, or env without the token
  # variables), so the whole command is searched.
  recorded_checks_mode() {
    "$PYTHON" -I - "$1" <<'PY'
import json
import sys

command_file = sys.argv[1]
try:
    with open(command_file, encoding="utf-8") as handle:
        argv = json.load(handle)["argv"]
except (OSError, ValueError, KeyError, TypeError) as error:
    sys.exit(f"cannot read the command its supervisor recorded in {command_file}: {error}")
if not isinstance(argv, list) or not all(isinstance(token, str) for token in argv):
    sys.exit(f"cannot read the command its supervisor recorded in {command_file}: argv is not a list of strings")
mode = "enforce"
for index, token in enumerate(argv):
    if token == "--checks":
        if index + 1 == len(argv):
            sys.exit(f"the command its supervisor recorded in {command_file} ends with --checks and no mode")
        mode = argv[index + 1]
    elif token.startswith("--checks="):
        mode = token.split("=", 1)[1]
print(mode)
PY
  }
  BASE_FROM_CHECKS=$(recorded_checks_mode "$BASE_FROM_RUN/base-sup/COMMAND.json" 2>&1) \
    || { echo "BASE_FROM_RUN $BASE_FROM_RUN: $BASE_FROM_CHECKS" >&2; exit 64; }
  # A base whose checks were relaxed is used only by a run whose checks are
  # relaxed the same way, so a run that enforces its checks never builds its
  # release on a base that did not.
  if [ "$BASE_FROM_CHECKS" != enforce ] && [ "$BASE_FROM_CHECKS" != "$ROUTE_A_CHECKS" ]; then
    echo "BASE_FROM_RUN $BASE_FROM_RUN built its base with --checks $BASE_FROM_CHECKS, and this run has ROUTE_A_CHECKS=$ROUTE_A_CHECKS: build on it only with ROUTE_A_CHECKS=$BASE_FROM_CHECKS, or unset BASE_FROM_RUN to build a base with this run's checks" >&2
    exit 64
  fi
fi
# 1 stops after the base, the base preflight and the release config, before
# the multi-day release, so the operator can dry-run the release's gates on
# this base (tools/dry_run_us_release_gates.py, microcosm#1042; ruled for the
# next national build on 17 Nov 2026). With the dense build accepted, it
# stops in the same way before the sparse release, after its own dry run,
# and sets nothing aside. Rerun with 0 to continue: accepted stages are kept.
: "${STOP_BEFORE_RELEASE:=0}"
case "$STOP_BEFORE_RELEASE" in 0|1) ;; *) echo "STOP_BEFORE_RELEASE must be 0 or 1" >&2; exit 64 ;; esac
# 1, the default, dry-runs the release's gates on the fresh base as a stage
# of its own before the release starts (tools/dry_run_us_release_gates.py):
# exit 0 (clean) or 2 (AT-RISK only) lets the release start, and 1, a
# certain failure, stops the run. 0 skips it. It runs only when
# ROUTE_A_CHECKS is enforce: a run that reports or skips its checks does not
# stop on a failure the dry run predicts.
: "${ROUTE_A_DRY_RUN:=1}"
case "$ROUTE_A_DRY_RUN" in 0|1) ;; *) echo "ROUTE_A_DRY_RUN must be 0 or 1" >&2; exit 64 ;; esac
# The sparse national build (tracker task 3.1 · 5): after its dense release,
# every run that builds makes a sparse build of SPARSE_HOUSEHOLDS households
# on the same base and compiled target frame, with the release tool's L0 and
# refit arm (--l0-target-records), and certifies that build. The dense build
# is the run's household file: it is neither probed nor certified, and
# nothing publishes it.
# SPARSE_MAX_WEIGHT_RATIO and SPARSE_TARGET_LOSS_MULTIPLIERS, when set, take
# the place of the dense release's --max-weight-ratio and
# --target-loss-multiplier options (the tool's cap is 5 without either): a
# number above 1, and space-separated NAME@PERIOD=MULTIPLIER entries, each a
# row name of the dense build's calibration diagnostics. A rerun on the same
# RUN_ROOT with other sparse settings builds the sparse release again and
# keeps the dense build. The settings are compared as numbers: each number is
# read in its plain form, so 10 and 10.0 are the same weight cap. --sample makes no sparse build, and --probe reads the
# accepted one, so neither needs the count.
for retired in SPARSE_CUT_FROM_RUN SPARSE_CUT_HOUSEHOLDS SPARSE_CUT_MAX_WEIGHT_RATIO \
    SPARSE_CUT_TARGET_LOSS_MULTIPLIERS SPARSE_CUT_RUN_ROOT SPARSE_CUT_FENCE_SSI_ADULT_BANDS; do
  if [ -n "${!retired:-}" ]; then
    echo "$retired is retired with tools/route_a/sparse_cut.sh: every run that builds makes its sparse build after the dense one. Set SPARSE_HOUSEHOLDS, SPARSE_MAX_WEIGHT_RATIO or SPARSE_TARGET_LOSS_MULTIPLIERS instead, and remove $retired from $ROUTE_A_ENV or the environment" >&2
    exit 64
  fi
done
: "${SPARSE_HOUSEHOLDS:=}" "${SPARSE_MAX_WEIGHT_RATIO:=}" "${SPARSE_TARGET_LOSS_MULTIPLIERS:=}"
if [ -n "$SPARSE_HOUSEHOLDS" ]; then
  [[ $SPARSE_HOUSEHOLDS =~ ^[1-9][0-9]*$ ]] \
    || { echo "SPARSE_HOUSEHOLDS must be a whole number of households above 0, not '$SPARSE_HOUSEHOLDS'" >&2; exit 64; }
elif [ "$MODE" = run ] || [ "$MODE" = resolve ]; then
  echo "set SPARSE_HOUSEHOLDS in $ROUTE_A_ENV: the household count of the sparse national build every run makes after its dense one, and certifies" >&2
  exit 64
fi
# The first release is the dense build, of every household; a household count
# in its arguments would make it a sparse build named as the dense one.
for word in $RELEASE_EXTRA_ARGS; do
  case "$word" in
    --l0-target-records|--l0-target-records=*)
      echo "RELEASE_EXTRA_ARGS may not carry --l0-target-records: the first release is the dense build, of every household; SPARSE_HOUSEHOLDS sets the sparse build's count" >&2
      exit 64 ;;
  esac
done
# A decimal number, checked as ^[0-9]+([.][0-9]+)?$, in its plain form: no
# leading zero before its point, no trailing zero after it, and no point
# when nothing follows it.
plain_number() {  # $1 = the number
  local whole=${1%%.*} fraction=
  case "$1" in *.*) fraction=${1#*.} ;; esac
  whole=${whole#"${whole%%[!0]*}"}
  [ -n "$whole" ] || whole=0
  while [ "${fraction%0}" != "$fraction" ]; do fraction=${fraction%0}; done
  if [ -n "$fraction" ]; then printf '%s.%s\n' "$whole" "$fraction"; else printf '%s\n' "$whole"; fi
}
if [ -n "$SPARSE_MAX_WEIGHT_RATIO" ]; then
  if ! [[ $SPARSE_MAX_WEIGHT_RATIO =~ ^[0-9]+([.][0-9]+)?$ ]] \
      || ! awk -v ratio="$SPARSE_MAX_WEIGHT_RATIO" 'BEGIN { exit !(ratio + 0 > 1) }'; then
    echo "SPARSE_MAX_WEIGHT_RATIO must be a number above 1, not '$SPARSE_MAX_WEIGHT_RATIO'" >&2
    exit 64
  fi
  SPARSE_MAX_WEIGHT_RATIO=$(plain_number "$SPARSE_MAX_WEIGHT_RATIO")
fi
# Checks SPARSE_TARGET_LOSS_MULTIPLIERS' entries and prints them sorted on
# one line, each multiplier in its plain form (as plain_number writes it), then the calibration diagnostics their names were checked
# against: those of the dense build in $1 when it is given and has them,
# otherwise none (an empty second line).
check_sparse_target_loss_multipliers() {  # $1 = the dense build's directory or empty, $2 = the entries
  "$PYTHON" -I - "$1" "$2" <<'EOF'
import json
import os
import re
import sys

dense, entries = sys.argv[1], sys.argv[2].split()
names = []
plain_entries = []
for entry in entries:
    name, _, value = entry.rpartition("=")
    if (
        not re.fullmatch(r"[^=\s]+@[^=@\s]+", name)
        or not re.fullmatch(r"[0-9]+([.][0-9]+)?", value)
        or float(value) <= 0
    ):
        sys.exit(
            f"SPARSE_TARGET_LOSS_MULTIPLIERS: {entry!r} is not NAME@PERIOD=MULTIPLIER "
            "with a positive multiplier"
        )
    if name in names:
        sys.exit(f"SPARSE_TARGET_LOSS_MULTIPLIERS: {name!r} is named twice")
    names.append(name)
    whole, _, fraction = value.partition(".")
    whole, fraction = whole.lstrip("0") or "0", fraction.rstrip("0")
    plain_entries.append(f"{name}={whole}.{fraction}" if fraction else f"{name}={whole}")
checked = ""
for relative in ("build/calibration_diagnostics.json", "calibration_diagnostics.json"):
    path = os.path.join(dense, relative)
    if not dense or not os.path.isfile(path):
        continue
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("targets") if isinstance(payload, dict) else None
    if isinstance(rows, list) and rows:
        known = {
            row.get("name"): row.get("metadata") for row in rows if isinstance(row, dict)
        }
        missing = [name for name in names if name not in known]
        if missing:
            sys.exit(
                "SPARSE_TARGET_LOSS_MULTIPLIERS: no target of the dense build is named "
                f"{', '.join(missing)} (its row names are in {path})"
            )
        for name in names:
            metadata = known[name]
            if isinstance(metadata, dict) and metadata.get("role") == "scored_only":
                sys.exit(
                    f"SPARSE_TARGET_LOSS_MULTIPLIERS: {name} is scored_only and has "
                    "zero loss weight, so a multiplier cannot change it"
                )
        checked = path
    break
print(" ".join(sorted(plain_entries)))
print(checked)
EOF
}
if [ -n "$SPARSE_TARGET_LOSS_MULTIPLIERS" ]; then
  SPARSE_CHECKED=$(check_sparse_target_loss_multipliers "" "$SPARSE_TARGET_LOSS_MULTIPLIERS") || exit 64
  SPARSE_TARGET_LOSS_MULTIPLIERS=$(printf '%s\n' "$SPARSE_CHECKED" | sed -n 1p)
fi
# uv sync takes the newest installed CPython unless told otherwise, and the
# lock's torch wheels stop at cp314; a fresh worktree on 3.15 fails to sync.
: "${UV_SYNC_PYTHON:=3.14}"
# The base's household location rule (microcosm#1047, #696). legacy, the
# default, is the published run's: a congressional district drawn from SOI
# return counts, then a block within it. block_v1 draws one 2020 census block
# per household within its CPS ASEC source geography and takes every other
# geography, the district included, from that block. It needs a block ladder
# that carries each block's PUMA.
: "${LOCATION_RULE:=legacy}"
case "$LOCATION_RULE" in
  legacy|block_v1) ;;
  *) echo "LOCATION_RULE must be legacy or block_v1" >&2; exit 64 ;;
esac
# The returns whose capital gains the base's ordinary PUF copies stand for
# (docs/us-puf-donor-aging.md). rest_of_tax_file counts the returns that the
# capital gains tail copies once; whole_tax_file counts them twice, as bases
# did before that step. Empty, the default, passes nothing, so the base tool's
# own default stands and a commit from before the step stays free of a blocker.
: "${PUF_GAINS_LEVEL:=}"
case "$PUF_GAINS_LEVEL" in
  ""|rest_of_tax_file|whole_tax_file) ;;
  *) echo "PUF_GAINS_LEVEL must be empty, rest_of_tax_file or whole_tax_file" >&2; exit 64 ;;
esac
# The release reads these two from its environment. Export a settings-file
# value so the stages see what --resolve checked.
[ -z "${MICROCOSM_TELEMETRY_REQUIRED+set}" ] || export MICROCOSM_TELEMETRY_REQUIRED
[ -z "${MICROCOSM_EMITTER_COMMAND+set}" ] || export MICROCOSM_EMITTER_COMMAND
# Certification reads its post-export scoring workers from its environment.
[ -z "${MICROCOSM_POST_EXPORT_WORKERS+set}" ] || export MICROCOSM_POST_EXPORT_WORKERS
# The release reads its target compilation and input-run workers from its
# environment.
[ -z "${MICROCOSM_BUILD_ENGINE_WORKERS+set}" ] || export MICROCOSM_BUILD_ENGINE_WORKERS
# Every build stage reads its memory budget and core limit from its environment
# (tools/load_host_resources.py; the build commands' --memory-budget and
# --max-cores), and the supervisor stops a stage whose processes pass that
# budget.
[ -z "${MICROCOSM_MEMORY_BUDGET+set}" ] || export MICROCOSM_MEMORY_BUDGET
[ -z "${MICROCOSM_MAX_CORES+set}" ] || export MICROCOSM_MAX_CORES

# ---------------------------------------------------------------------------
# Inputs, resolved and hashed on this machine on 2026-09-23 (see status.md).
# The ASEC H5 and Census archive rows moved to the default pool on 2026-11-07;
# their digests and byte counts are the registries' (d2603).
# Format: role|path|sha256|bytes|where main pins it
# ---------------------------------------------------------------------------
# Preserve the published defaults; a rerun's settings must pin the feed and
# crosswalk at its chosen commit when those inputs have changed on main.
: "${FEED_SHA:=b85437390021777e746f507c5890305496baf5fc7f2c78ba08ddb090f4839801}"
: "${FEED_BYTES:=164603204}"
# The block ladder's pins default to the published run's ladder, the d713
# Connecticut-fixed ladder rebuilt at microcosm#1072 (af98853e). A build with
# another ladder, such as a block_v1 build, sets LADDER, LADDER_SHA and
# LADDER_BYTES together. Under block_v1, verify_inputs also requires the
# per-block PUMA array (#1047).
: "${LADDER_SHA:=6840b990acdfa2003d7723da5595e3cfff7205a4fa3d8d6206ed835c85c3f233}"
: "${LADDER_BYTES:=18991218}"
# The base stage reads the feed to age the PUF donor to the target year
# (us/puf_donor_aging.json, microcosm#1248) and, under the legacy location
# rule, for the SOI congressional-district return counts. On 2026-09-23 the
# pinned feed and the 2026-09-16 base feed (consumer_facts_builde_aging_v5.jsonl,
# a5d34d4a...) gave the same 436-row distribution through main's
# congressional_district_distribution_from_ledger_facts; after the vintage
# crosswalk, 73 weights differ by at most 2.2e-16 relative.
# Both stages default to this feed, so the donor's anchors and the release's
# targets come from one feed. BASE_LEDGER_FACTS and its SHA can name another.
# Since microcosm#2014 the legacy draw reads only district rows of tax year
# 2023, so check_commit refuses a legacy base with another digest. A block_v1
# base may still take a different feed; its donor then ages from that feed.
BASE_LEDGER_FACTS=${BASE_LEDGER_FACTS:-$FEED}
BASE_LEDGER_FACTS_SHA=${BASE_LEDGER_FACTS_SHA:-$FEED_SHA}
# d713 (Max 2026-10-03): the next certified build uses the Connecticut-fixed ladder from microcosm#1072
# (CT blocks get planning-region CBSAs; only cbsa_code differs from 7ba39b95). The published 4b57d15a2 release used 7ba39b95.
SSI_SHA=25fe8af50a99d717f3408b2de7f0849d2307d4f05b1a7d55d2703999002fff0a
# The pooled ASEC years are main's default pool, income years 2023-2025 (ASEC
# 2024-2026; asec_sources.ASEC_DEFAULT_POOL_INCOME_YEARS), from d2603 (Max,
# 2026-11-07). Builds up to the November 2026 certified build pooled 2022-2024
# and keep the driver of their own commit. Each pin is copied from its registry
# and written out here, not derived; test_route_a_asec_pool.py fails when the
# years leave the default pool or a pin leaves its registry.
ASEC_2025_SHA=4c5a32188b6acfbcfbeb9f5d719d3847873887b72ebdbb19bc402c16e0a64e58
ASEC_2024_SHA=ec36604cb735a660b51b0b2f90be27d803b5878f3464fb30d0eacead59c1260d
ASEC_2023_SHA=cb57817327799f42b741caed5f9be94d04021c2e6809c1ad7bd0686da5428d88
# The Census survey archive of each pooled income year (asecpubYY+1csv.zip).
ASEC_EDU_2023_SHA=cdb39cdac34bef99dd0940ab28e306f692404c2eea44d85dfd634214872a0a09
ASEC_EDU_2024_SHA=318845a2b5e0034eb2973898de1738f4df0025727de38499e7669cb9c0deef0b
ASEC_EDU_2025_SHA=fe819d0d2fc4470c282e76c247b8aa8b6054811619730307e9f2fe6186707d93
# The packaged crosswalk the base's location arguments pass. The legacy rule
# draws districts from the facts file's SOI district rows, which are on the
# 118th Congress's plan since microcosm#2014, and the base refuses a crosswalk
# of another plan. block_v1 reads no district row, and keeps the 117th plan's.
if [ "$LOCATION_RULE" = block_v1 ]; then
  CROSSWALK_REL=packages/microcosm-build/src/microcosm/build/us_runtime/data/congressional_district_vintage_crosswalk.csv
else
  CROSSWALK_REL=packages/microcosm-build/src/microcosm/build/us_runtime/data/congressional_district_vintage_crosswalk_118_to_119.csv
fi
: "${CROSSWALK_SHA:=c7cb040b1f57ca2ea2adcbfe60cc2b250ca23acbc4b640cd421e766fa54c1aec}"
FEED_PIN_REL=packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json
ASEC_PIN_REL=packages/microcosm-build/src/microcosm/build/us_runtime/asec_sources.py
EDU_PIN_REL=packages/microcosm-build/src/microcosm/build/us_runtime/education_assistance_source.py
SPM_ROLE_REL=packages/microcosm-build/src/microcosm/build/us_runtime/spm_independence_role.py
EMITTER_FLOOR_REL=packages/microcosm-build/src/microcosm/build/minimum_emitter_version.json
BASE_FLAGS="--stage --checkpoint-dir --asec-h5 --asec-h5-sha256 --puf-h5 --puf-source-year-csv --acs-h5 --asec-education-source --target-year --seed --n-estimators --ledger-facts --assign-congressional-districts --congressional-district-vintage-crosswalk --congressional-district-seed --block-ladder-artifact --checks --out"
# block_v1 passes two more flags. Checking them only then keeps a legacy build
# of a commit from before #1047 free of a blocker.
[ "$LOCATION_RULE" = block_v1 ] && BASE_FLAGS="$BASE_FLAGS --location-rule --location-seed"
[ -n "$PUF_GAINS_LEVEL" ] && BASE_FLAGS="$BASE_FLAGS --puf-gains-level"
# --checks is required of the base and release tools whatever ROUTE_A_CHECKS
# is: the build commit's own tools/route_a runs its build, so its tools are
# always ones that declare it.
RELEASE_FLAGS="--base-h5 --ledger-facts --ledger-facts-sha256 --ssi-take-up-prior-weight-basis --ssi-take-up-prior-weight-basis-sha256 --scf-summary-extract --export-input-mass-reference-record --checks --out --release-id --checkpoint-root --seed"
[ "$ROUTE_A_STAGING" = 0 ] && RELEASE_FLAGS="$RELEASE_FLAGS --no-staging"
[ "$MODE" = sample ] && RELEASE_FLAGS="$RELEASE_FLAGS --sample-receipt"
# The sparse release's options, beside the dense release's.
if [ "$MODE" = run ] || [ "$MODE" = resolve ]; then
  RELEASE_FLAGS="$RELEASE_FLAGS --l0-target-records"
  [ -z "$SPARSE_MAX_WEIGHT_RATIO" ] || RELEASE_FLAGS="$RELEASE_FLAGS --max-weight-ratio"
  [ -z "$SPARSE_TARGET_LOSS_MULTIPLIERS" ] || RELEASE_FLAGS="$RELEASE_FLAGS --target-loss-multiplier"
fi
# --sample's household sampler, and the flags the driver passes it, which its
# copy at the build commit must declare.
HOUSEHOLD_SAMPLER=tools/sample_us_base_households.py
HOUSEHOLD_SAMPLER_FLAGS="--base --fraction --seed --out"
for extra in $RELEASE_EXTRA_ARGS; do
  case "$extra" in --*) RELEASE_FLAGS="$RELEASE_FLAGS ${extra%%=*}" ;; esac
done
PREFLIGHT_FLAGS="--base-h5 --ledger-facts --ledger-facts-sha256 --export-input-mass-reference-record --release-manifest --json-out"
# The preflights get --checks only at report, and PREFLIGHT_COMMIT may be
# another commit than the build's, so its preflight tool is required to
# declare it only then.
[ "$ROUTE_A_CHECKS" = report ] && PREFLIGHT_FLAGS="$PREFLIGHT_FLAGS --checks"
# The flags certify_command passes beside the build directory, which the
# certification parser (_certify_parser) at the build commit must declare.
CERTIFY_FLAGS=
[ "$ROUTE_A_STAGING" = 0 ] && CERTIFY_FLAGS="--no-staging"
if [ "$ROUTE_A_CERTIFY_TIER" = evidence ]; then
  CERTIFY_FLAGS="$CERTIFY_FLAGS --evidence-release"
  [ -n "$ROUTE_A_EVIDENCE_FAILURE_OWNERS" ] && CERTIFY_FLAGS="$CERTIFY_FLAGS --evidence-failure-owners"
fi
# The release tool's exit status for a build that failed release gates once
# its H5 and record were written (US_BUILD_FAILED_RELEASE_GATES_EXIT): the
# release stage accepts it, so the build is kept for evaluation and for an
# evidence-tier certification rather than built again.
BUILT_FAILED_GATES_RC=3

# The base's raw inputs, then the release's own. A run that builds on another
# run's accepted base (BASE_FROM_RUN) builds no base, so it reads and hashes
# only the release's.
input_rows() {
  [ -n "${BASE_FROM_RUN:-}" ] || base_input_rows
  release_input_rows
}

base_input_rows() {
  cat <<EOF
asec_2025_h5|$STORAGE/census_cps_2025.h5|$ASEC_2025_SHA|304753967|us_runtime/asec_sources.py ASEC_SOURCE_ARTIFACTS
asec_2024_h5|$STORAGE/census_cps_2024.h5|$ASEC_2024_SHA|323994739|us_runtime/asec_sources.py ASEC_SOURCE_ARTIFACTS
asec_2023_h5|$STORAGE/census_cps_2023.h5|$ASEC_2023_SHA|299036610|us_runtime/asec_sources.py ASEC_SOURCE_ARTIFACTS
puf_2024_h5|$STORAGE/puf_2024.h5|7669f5b5281f20080e77204f9bd4aabfad0aa101fa283e22caf9ba8d61d4d6df|316939164|us/spec/sources.yaml
puf_2015_csv|$STORAGE/puf_2015.csv|0a7fd643edb1acc55c507db795914b41d232922be78c149b58d111f4672499df|126034649|us/spec/sources.yaml
acs_2022_h5|$STORAGE/acs_2022.h5|0b319b496f19a6913066f9c5ea572edfda3d78a187be6f375846617d0b441bd4|472220686|us/source_stages.json, us_runtime/housing_inputs.py
asec_education_2023_zip|$EDU/asecpub24csv.zip|$ASEC_EDU_2023_SHA|148664101|us_runtime/education_assistance_source.py ASEC_EDUCATION_ASSISTANCE_ARCHIVES
asec_education_2024_zip|$EDU/asecpub25csv.zip|$ASEC_EDU_2024_SHA|147271429|us_runtime/education_assistance_source.py ASEC_EDUCATION_ASSISTANCE_ARCHIVES
asec_education_2025_zip|$EDU/asecpub26csv.zip|$ASEC_EDU_2025_SHA|139103894|us_runtime/education_assistance_source.py ASEC_EDUCATION_ASSISTANCE_ARCHIVES
base_ledger_facts|$BASE_LEDGER_FACTS|$BASE_LEDGER_FACTS_SHA|-|us/chronicle_feed.json when it is the pinned feed
block_ladder_npz|$LADDER|$LADDER_SHA|$LADDER_BYTES|LADDER_SHA; default d713: Connecticut-fixed ladder rebuilt at microcosm#1072 (af98853e); _build_artifacts/us-ct-cbsa/verify_vs_route_a.json
EOF
}

release_input_rows() {
  cat <<EOF
release_ledger_facts|$FEED|$FEED_SHA|$FEED_BYTES|us/chronicle_feed.json facts_sha256
ssi_take_up_prior_basis|$SSI|$SSI_SHA|4782|--ssi-take-up-prior-weight-basis-sha256
scf_summary_extract|$SCF|ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a|34487960|us/source_stages.json, us_runtime/scf_wealth.py (the Fed's 2026-11-18 reissue of its 2026-10-09 republication, microcosm#1368)
EOF
}

# What --sample reads: the base H5 it samples, then the release's own inputs.
# It builds no base, so the base stage's raw inputs are not hashed.
sample_input_rows() {
  printf 'sample_base_h5|%s|%s|-|SAMPLE_BASE_SHA\n' "$SAMPLE_BASE_H5" "$SAMPLE_BASE_SHA"
  input_rows | awk -F'|' '$1 == "release_ledger_facts" || $1 == "ssi_take_up_prior_basis" || $1 == "scf_summary_extract"'
}

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
fail() {
  log "FAIL: $*"
  echo "$(date '+%F %T') $*" > "$RUN_ROOT/ROUTE_A_FAILED"
  exit 1
}
# The file's sha256, or nothing and status 1 when openssl prints no digest:
# an unreadable file (in a launchd job on 2026-11-17, /usr/bin/openssl got
# "Operation not permitted" on an external drive) must not hash as empty.
sha_of() {
  local out
  out=$(openssl dgst -sha256 -r "$1" 2>/dev/null | cut -c1-64)
  [[ $out =~ ^[0-9a-f]{64}$ ]] || return 1
  printf '%s\n' "$out"
}
# Portable on Linux and macOS: GNU stat takes -c %s and BSD stat -f %z, and
# df -P keeps each filesystem on one line (Linux wraps a long device name).
file_bytes() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1"; }
# A byte count in GiB, to one decimal place.
gib_text() { awk -v bytes="$1" 'BEGIN { printf "%.1f", bytes / 1073741824 }'; }
free_bytes() { df -Pk "$DISK_PATH" | awk 'NR==2 {print $4*1024}'; }

INPUT_PROBLEMS=()
verify_inputs() {  # fills INPUT_PROBLEMS; writes $RUN_ROOT/inputs.resolved.json
  INPUT_PROBLEMS=()
  local json=$RUN_ROOT/inputs.resolved.json.tmp first=1 role path sha size pin actual asize status
  printf '{\n "resolved_at": "%s",\n "host": "%s",\n "inputs": [\n' "$(date '+%F %T %Z')" "$(hostname -s)" > "$json"
  while IFS='|' read -r role path sha size pin; do
    [ -n "$role" ] || continue
    status=ok; actual=; asize=
    if [ ! -f "$path" ]; then
      status=missing; INPUT_PROBLEMS+=("$role missing: $path")
    else
      asize=$(file_bytes "$path")
      if [ "$size" != "-" ] && [ "$asize" != "$size" ]; then
        status=size_mismatch; INPUT_PROBLEMS+=("$role size $asize != $size: $path")
      fi
      if ! actual=$(sha_of "$path"); then
        status=unreadable; INPUT_PROBLEMS+=("$role could not be read to hash it: $path")
      elif [ "$sha" != "-" ] && [ "$actual" != "$sha" ]; then
        status=sha_mismatch; INPUT_PROBLEMS+=("$role sha256 $actual != $sha: $path")
      fi
    fi
    [ $first = 1 ] || printf ',\n' >> "$json"
    first=0
    printf '  {"role": "%s", "path": "%s", "expected_sha256": "%s", "observed_sha256": "%s", "bytes": "%s", "status": "%s", "pinned_by": "%s"}' \
      "$role" "$path" "$sha" "$actual" "$asize" "$status" "$pin" >> "$json"
  done < <(if [ "$MODE" = sample ]; then sample_input_rows; else input_rows; fi)
  printf '\n ]\n}\n' >> "$json"
  mv "$json" "$RUN_ROOT/inputs.resolved.json"
  # The ladder is the base's input: a sample, or a run on another run's
  # base, reads none.
  if [ "$MODE" != sample ] && [ -z "${BASE_FROM_RUN:-}" ] && [ "$LOCATION_RULE" = block_v1 ] && [ -f "$LADDER" ]; then
    ladder_has_puma "$LADDER"
    case $? in
      0) ;;
      1) INPUT_PROBLEMS+=("block_ladder_npz has no per-block puma array, which --location-rule block_v1 needs: rebuild it on main with tools/build_us_block_ladder_artifact.py and set LADDER, LADDER_SHA and LADDER_BYTES: $LADDER") ;;
      *) INPUT_PROBLEMS+=("block_ladder_npz could not be read to list its arrays: $LADDER") ;;
    esac
  fi
}

# 0 when the block ladder NPZ holds the per-block PUMA array (puma.npy) that
# block_v1's load_us_location_ladder requires; 1 when it does not; 2 when the
# file cannot be read as an NPZ.
ladder_has_puma() {
  "$PYTHON" - "$1" 2>/dev/null <<'PY'
import sys
import zipfile

try:
    with zipfile.ZipFile(sys.argv[1]) as archive:
        names = archive.namelist()
except Exception:
    sys.exit(2)
sys.exit(0 if "puma.npy" in names else 1)
PY
}

COMMIT_BLOCKERS=()
COMMIT_NOTES=()
# Adds a blocker unless check_registry_pins.py reads, in the file at the build
# commit, one registry entry per pooled year pinning that year's digest and no
# statement it recognizes as changing the registry (its docstring lists them).
# It parses the registry, so a digest left in a comment, under another year or
# outside the registry does not pass (round-1 review of #1559). It exits 3 for
# a registry problem; other nonzero exits are the check failing (a syntax or
# encoding error exits 4, a resource failure such as a parser stack overflow
# exits 1), not the commit. git streams the blob's bytes straight to
# the checker, because $(...) would drop a NUL byte, and each one's stderr goes
# to its own file, so neither is read as a registry problem (review of #1953).
check_registry_pins() {  # $1 = commit, $2 = file, $3 = registry, $4 = entry class, $5 = digest field, $6 = why the base needs the pin, then YEAR=SHA256...
  local full=$1 rel=$2 registry=$3 entry=$4 field=$5 why=$6 nl=$'\n'
  local file listed tmp out status git_rc rc problems problem rest git_errors errors added
  shift 6
  file=${rel##*/}
  if ! tmp=$(mktemp -d "${TMPDIR:-/tmp}/route_a_pins.XXXXXX"); then
    COMMIT_BLOCKERS+=("the check of $registry in $file at $full could not start: mktemp -d failed")
    return
  fi
  # ls-tree prints nothing on stdout for an absent file and fails when git
  # cannot read. Its stderr (a GIT_TRACE line, a warning) goes to its own file,
  # so only stdout decides whether the file is there (review of #1953).
  if ! listed=$(git -C "$MAIN" ls-tree "$full" -- "$rel" 2>"$tmp/list"); then
    git_errors=$(cat "$tmp/list" 2>/dev/null)
    rm -f "$tmp/list"; rmdir "$tmp" 2>/dev/null
    [ -n "$git_errors" ] || git_errors="git ls-tree failed"
    COMMIT_BLOCKERS+=("could not read $rel at $full: ${git_errors//"$nl"/ | }")
    return
  fi
  if [ -z "$listed" ]; then
    rm -f "$tmp/list"; rmdir "$tmp" 2>/dev/null
    COMMIT_BLOCKERS+=("$file is absent at $full ($why)")
    return
  fi
  out=$(git -C "$MAIN" show "$full:$rel" 2>"$tmp/git" |
    "$PYTHON" -I "$SCRIPT_DIR/check_registry_pins.py" "$registry" "$entry" "$field" "$@" 2>"$tmp/check"
    printf '\n%s %s' "${PIPESTATUS[0]}" "${PIPESTATUS[1]}")
  status=${out##*"$nl"}
  problems=${out%"$nl"*}
  # The checker ends its output with a newline; drop it so a joined message
  # does not end in " | ".
  problems=${problems%"$nl"}
  git_rc=${status% *}
  rc=${status#* }
  git_errors=$(cat "$tmp/git" 2>/dev/null)
  errors=$(cat "$tmp/check" 2>/dev/null)
  rm -f "$tmp/list" "$tmp/git" "$tmp/check"
  rmdir "$tmp" 2>/dev/null
  # A failed read gave the checker partial input, so its verdict says nothing.
  # A checker that stopped before reading can make git fail on the closed pipe,
  # so its own failure comes first.
  if [ "$git_rc" != 0 ]; then
    case $rc in
      0|3|4) [ -n "$git_errors" ] || git_errors="git show exited $git_rc"
             COMMIT_BLOCKERS+=("could not read $rel at $full: ${git_errors//"$nl"/ | }")
             return ;;
    esac
  fi
  case $rc in
    0|3) [ -z "$errors" ] || \
           COMMIT_NOTES+=("the check of $registry in $file at $full also wrote to stderr: ${errors//"$nl"/ | }") ;;
  esac
  case $rc in
    0) COMMIT_NOTES+=("$registry in $file at $full pins income years ${*%%=*} as the driver does") ;;
    3) added=0
       rest=$problems
       # Split without a here-string, whose temporary file can fail to open.
       while [ -n "$rest" ]; do
         problem=${rest%%"$nl"*}
         case $rest in *"$nl"*) rest=${rest#*"$nl"} ;; *) rest= ;; esac
         [ -n "$problem" ] || continue
         COMMIT_BLOCKERS+=("$file at $full: $problem ($why)")
         added=1
       done
       [ "$added" = 1 ] || \
         COMMIT_BLOCKERS+=("the check of $registry in $file at $full failed (exit 3) with no problem lines") ;;
    *) [ -z "$errors" ] || problems=${problems:+$problems$nl}$errors
       [ -n "$problems" ] || problems="no output"
       COMMIT_BLOCKERS+=("the check of $registry in $file at $full failed (exit $rc): ${problems//"$nl"/ | }") ;;
  esac
}
check_commit() {  # $1 = build ref, $2 = preflight ref; fills COMMIT_BLOCKERS/COMMIT_NOTES
  local ref=$1 pref=$2 full branches tok missing=
  COMMIT_BLOCKERS=(); COMMIT_NOTES=()
  full=$(git -C "$MAIN" rev-parse --verify --quiet "$ref^{commit}") || {
    COMMIT_BLOCKERS+=("build commit $ref does not exist locally after git fetch origin"); return; }
  branches=$(git -C "$MAIN" branch -r --contains "$full" 2>/dev/null | grep -v -- '->' | tr -d ' ' | tr '\n' ' ')
  if [ -z "$branches" ]; then
    COMMIT_BLOCKERS+=("build commit $full is on no origin branch (not pushed)")
  else
    COMMIT_NOTES+=("build commit $full is on: $branches")
  fi
  # The driver loads itself and its helpers from the checkout it was started
  # in, so that copy must be the build commit's own: another commit's driver
  # can run other stages under these settings. The untracked settings file is
  # not compared.
  local driver_differs='' driver_file driver_files
  driver_files=$(git -C "$MAIN" ls-tree --name-only "$full" tools/route_a/ 2>/dev/null)
  if [ -z "$driver_files" ]; then
    COMMIT_BLOCKERS+=("the build commit $full has no tools/route_a, so this driver ($SCRIPT_DIR) cannot be its own")
  else
    while IFS= read -r driver_file; do
      git -C "$MAIN" show "$full:$driver_file" 2>/dev/null | cmp -s - "$SCRIPT_DIR/${driver_file#tools/route_a/}" \
        || driver_differs="$driver_differs ${driver_file#tools/route_a/}"
    done <<< "$driver_files"
    if [ -n "$driver_differs" ]; then
      COMMIT_BLOCKERS+=("this driver ($SCRIPT_DIR) is not the build commit's: it differs from tools/route_a at $full in:$driver_differs. Run it from a checkout of that commit (in MAIN: git checkout --detach $full)")
    else
      COMMIT_NOTES+=("this driver is the build commit's own (tools/route_a at $full)")
    fi
  fi
  if ! git -C "$MAIN" merge-base --is-ancestor "$full" origin/main; then
    if [ "$REQUIRE_ON_MAIN" = 1 ]; then
      COMMIT_BLOCKERS+=("build commit $full is not reachable from origin/main (set REQUIRE_ON_MAIN=0 only for a PR-tree receipt run)")
    else
      COMMIT_NOTES+=("build commit $full is not on origin/main (REQUIRE_ON_MAIN=0: PR-tree receipt run)")
    fi
  fi
  if git -C "$MAIN" show "$full:$FEED_PIN_REL" 2>/dev/null | grep -q "\"facts_sha256\": \"$FEED_SHA\""; then
    COMMIT_NOTES+=("us/chronicle_feed.json at $full pins facts_sha256 $FEED_SHA")
  else
    local pinned_feed
    pinned_feed=$(git -C "$MAIN" show "$full:$FEED_PIN_REL" 2>/dev/null | \
      "$PYTHON" -c 'import json, sys; print(json.load(sys.stdin).get("facts_sha256") or "")' 2>/dev/null)
    COMMIT_BLOCKERS+=("us/chronicle_feed.json at $full does not pin facts_sha256 $FEED_SHA (the release tool would refuse the feed); it pins ${pinned_feed:-no readable facts_sha256}: set FEED to that feed's file, FEED_SHA to its digest and FEED_BYTES to its size")
  fi
  # Only where the run may build a base (RUN_STAGES, below), which a release on
  # BASE_FROM_RUN's base never does; --resolve checks the commit before it sets
  # CERTIFY_ONLY.
  if [ "$LOCATION_RULE" = legacy ] && [ "$BASE_LEDGER_FACTS_SHA" != "$FEED_SHA" ] && [ "$MODE" != sample ] \
    && [ -z "${BASE_FROM_RUN:-}" ] && { [ "${CERTIFY_ONLY:-0}" != 1 ] || [ "$REBUILD" = 1 ]; }; then
    COMMIT_BLOCKERS+=("BASE_LEDGER_FACTS_SHA $BASE_LEDGER_FACTS_SHA is not FEED_SHA $FEED_SHA: the legacy base draws districts from this file, which must be the feed the commit pins; unset BASE_LEDGER_FACTS and BASE_LEDGER_FACTS_SHA")
  fi
  check_registry_pins "$full" "$ASEC_PIN_REL" ASEC_SOURCE_ARTIFACTS AsecSourceArtifact sha256 \
    "the base compares each CLI pin with this registry's entry for its year when there is one" \
    "2025=$ASEC_2025_SHA" "2024=$ASEC_2024_SHA" "2023=$ASEC_2023_SHA"
  check_registry_pins "$full" "$EDU_PIN_REL" ASEC_EDUCATION_ASSISTANCE_ARCHIVES AsecEducationArchive zip_sha256 \
    "the base refuses an archive its registry does not pin" \
    "2025=$ASEC_EDU_2025_SHA" "2024=$ASEC_EDU_2024_SHA" "2023=$ASEC_EDU_2023_SHA"
  local crosswalk
  if ! git -C "$MAIN" cat-file -e "$full:$CROSSWALK_REL" 2>/dev/null; then
    COMMIT_BLOCKERS+=("no packaged CD vintage crosswalk at $full ($CROSSWALK_REL)")
  else
    crosswalk=$(git -C "$MAIN" show "$full:$CROSSWALK_REL" | openssl dgst -sha256 -r | cut -c1-64)
    if [ "$crosswalk" = "$CROSSWALK_SHA" ]; then
      COMMIT_NOTES+=("packaged CD vintage crosswalk at $full = $CROSSWALK_SHA")
    else
      COMMIT_BLOCKERS+=("packaged CD vintage crosswalk at $full is $crosswalk, not $CROSSWALK_SHA: set CROSSWALK_SHA to it once the change is reviewed")
    fi
  fi
  if git -C "$MAIN" show "$full:tools/build_us_fiscal_refresh_release.py" 2>/dev/null | grep -q '_check_committed_us_ledger_feed_pin'; then
    COMMIT_NOTES+=("release tool at $full holds the feed to the committed pin")
  else
    COMMIT_BLOCKERS+=("release tool at $full has no committed-feed-pin check (#955 missing)")
  fi
  # Every flag the driver passes must be declared by the tool at that commit.
  local tool flag missing
  tool="tools/build_us_puf_support_base.py:$BASE_FLAGS"
  missing=
  for flag in ${tool#*:}; do
    git -C "$MAIN" show "$full:${tool%%:*}" 2>/dev/null | grep -q -- "\"$flag\"" || missing="$missing $flag"
  done
  if [ -n "$missing" ]; then COMMIT_BLOCKERS+=("${tool%%:*} at $full does not declare:$missing")
  else COMMIT_NOTES+=("${tool%%:*} at $full declares every flag the driver passes"); fi
  # shellcheck disable=SC2086 # flags are a whitespace-separated option list
  if git -C "$MAIN" show "$full:tools/build_us_fiscal_refresh_release.py" | \
      "$PYTHON" "$SCRIPT_DIR/check_flags.py" $RELEASE_FLAGS; then
    COMMIT_NOTES+=("release parser at $full declares every flag the driver passes")
  else
    COMMIT_BLOCKERS+=("release parser at $full does not declare every driver flag")
  fi
  # The build is certified at this commit (--certify), whatever the tier and
  # whether or not this run certifies, so a commit that cannot certify is
  # refused before the build: check_flags.py refuses a source without
  # _certify_parser even when the tier passes no flag (review of #1681).
  # shellcheck disable=SC2086 # flags are a whitespace-separated option list
  if ! git -C "$MAIN" cat-file -e "$full:tools/certify_build.py" 2>/dev/null; then
    COMMIT_BLOCKERS+=("tools/certify_build.py is absent at $full, so its build could not be certified")
  elif git -C "$MAIN" show "$full:tools/build_us_fiscal_refresh_release.py" | \
      "$PYTHON" "$SCRIPT_DIR/check_flags.py" --in-function _certify_parser $CERTIFY_FLAGS; then
    COMMIT_NOTES+=("certification parser at $full declares every flag the driver passes ($ROUTE_A_CERTIFY_TIER tier)")
  else
    COMMIT_BLOCKERS+=("certification parser at $full does not declare every flag the $ROUTE_A_CERTIFY_TIER tier passes")
  fi
  if [ "$ROUTE_A_DRY_RUN" = 1 ]; then
    if git -C "$MAIN" cat-file -e "$full:tools/dry_run_us_release_gates.py" 2>/dev/null; then
      COMMIT_NOTES+=("release-gate dry run (tools/dry_run_us_release_gates.py) present at $full")
    else
      COMMIT_BLOCKERS+=("tools/dry_run_us_release_gates.py is absent at $full: set ROUTE_A_DRY_RUN=0 to build without the release-gate dry run")
    fi
  fi
  if [ "$MODE" = probe ]; then
    for tok in tools/sample_us_export_households.py tools/probe_us_post_export.py; do
      git -C "$MAIN" cat-file -e "$full:$tok" 2>/dev/null \
        || COMMIT_BLOCKERS+=("$tok is absent at $full, so --probe cannot run")
    done
  fi
  # --sample runs the commit's household sampler with these flags; the
  # release's --sample-receipt is in RELEASE_FLAGS, checked above.
  if [ "$MODE" = sample ]; then
    # shellcheck disable=SC2086 # flags are a whitespace-separated option list
    if ! git -C "$MAIN" cat-file -e "$full:$HOUSEHOLD_SAMPLER" 2>/dev/null; then
      COMMIT_BLOCKERS+=("$HOUSEHOLD_SAMPLER is absent at $full, so --sample cannot run")
    elif git -C "$MAIN" show "$full:$HOUSEHOLD_SAMPLER" | \
        "$PYTHON" "$SCRIPT_DIR/check_flags.py" $HOUSEHOLD_SAMPLER_FLAGS 2>/dev/null; then
      COMMIT_NOTES+=("$HOUSEHOLD_SAMPLER at $full declares every flag the driver passes")
    else
      COMMIT_BLOCKERS+=("$HOUSEHOLD_SAMPLER at $full does not declare every flag the driver passes ($HOUSEHOLD_SAMPLER_FLAGS)")
    fi
  fi
  # Every run resolves its export input-mass reference with the commit's own
  # resolver, with these flags (microcosm#2088).
  # shellcheck disable=SC2086 # flags are a whitespace-separated option list
  if ! git -C "$MAIN" cat-file -e "$full:$REFERENCE_RESOLVER" 2>/dev/null; then
    COMMIT_BLOCKERS+=("$REFERENCE_RESOLVER is absent at $full, so the run cannot resolve its export input-mass reference (microcosm#2088)")
  elif git -C "$MAIN" show "$full:$REFERENCE_RESOLVER" | \
      "$PYTHON" "$SCRIPT_DIR/check_flags.py" $REFERENCE_RESOLVER_FLAGS 2>/dev/null; then
    COMMIT_NOTES+=("$REFERENCE_RESOLVER at $full declares every flag the driver passes")
  else
    COMMIT_BLOCKERS+=("$REFERENCE_RESOLVER at $full does not declare every flag the driver passes ($REFERENCE_RESOLVER_FLAGS)")
  fi
  if git -C "$MAIN" cat-file -e "$full:$SPM_ROLE_REL" 2>/dev/null; then
    COMMIT_NOTES+=("SPM independence role stage (#959) present at $full")
  elif [ "$REQUIRE_SPM_ROLE" = 1 ]; then
    COMMIT_BLOCKERS+=("#959 SPM independence role stage absent at $full ($SPM_ROLE_REL); without it the release's reform-coverage smoke refuses (docs/us-release-build-rule.md section 2)")
  else
    COMMIT_NOTES+=("#959 absent at $full; REQUIRE_SPM_ROLE=0")
  fi
  if [ -z "$PREFLIGHT_NEW_LINEAGE_ARGS" ]; then
    COMMIT_NOTES+=("PREFLIGHT_NEW_LINEAGE_ARGS empty: both release-gate preflights will be BLOCKED (tools/preflight_us_release_gates.py requires --selection-source-manifest)")
  else
    local pfull
    pfull=$(git -C "$MAIN" rev-parse --verify --quiet "$pref^{commit}") || {
      COMMIT_BLOCKERS+=("preflight commit $pref does not exist locally"); return; }
    missing=
    for flag in $PREFLIGHT_FLAGS; do
      git -C "$MAIN" show "$pfull:tools/preflight_us_release_gates.py" 2>/dev/null | grep -q -- "\"$flag\"" || missing="$missing $flag"
    done
    [ -z "$missing" ] || COMMIT_BLOCKERS+=("tools/preflight_us_release_gates.py at $pfull does not declare:$missing")
    tok=${PREFLIGHT_NEW_LINEAGE_ARGS%% *}
    if git -C "$MAIN" show "$pfull:tools/preflight_us_release_gates.py" 2>/dev/null | grep -q -- "\"$tok\""; then
      COMMIT_NOTES+=("preflight tool at $pfull declares $tok")
    else
      COMMIT_BLOCKERS+=("preflight tool at $pfull does not declare \"$tok\" (new-lineage PR not in that commit?)")
    fi
    git -C "$MAIN" branch -r --contains "$pfull" 2>/dev/null | grep -qv -- '->' \
      || COMMIT_BLOCKERS+=("preflight commit $pfull is on no origin branch")
  fi
  check_emitter "$full"
}

check_emitter() {  # $1 = full build sha; adds to COMMIT_NOTES/COMMIT_BLOCKERS
  # The release starts microcosm-emitter (MICROCOSM_EMITTER_COMMAND, then PATH)
  # for collector telemetry and staging hand-overs, and never starts one older
  # than the commit's minimum_emitter_version.json. With
  # MICROCOSM_TELEMETRY_REQUIRED=1 such an emitter stops the release before it
  # does any work; otherwise the release runs without telemetry.
  # check_emitter.py repeats the release's checks without importing microcosm.
  local full=$1 line
  if ! git -C "$MAIN" cat-file -e "$full:$EMITTER_FLOOR_REL" 2>/dev/null; then
    COMMIT_NOTES+=("no $EMITTER_FLOOR_REL at $full; emitter not checked")
    return
  fi
  line=$(git -C "$MAIN" show "$full:$EMITTER_FLOOR_REL" | "$PYTHON" -I "$SCRIPT_DIR/check_emitter.py" 2>&1)
  case "$line" in
    "NOTE "*) COMMIT_NOTES+=("${line#NOTE }") ;;
    "BLOCKER "*) COMMIT_BLOCKERS+=("${line#BLOCKER }") ;;
    *) COMMIT_BLOCKERS+=("the emitter check at $full failed: ${line:-no output}") ;;
  esac
}

refuse_bad_release_args() {
  local a
  for a in $RELEASE_EXTRA_ARGS; do
    case "${a%%=*}" in
      --dense-default-dataset)
        # Max's ruling d122 (2026-09-23): route A's first certified release is
        # calibrated whole-base dense. Allowed only with this explicit opt-in.
        [ "${DENSE_RELEASE_D122:-0}" = 1 ] || fail "RELEASE_EXTRA_ARGS may carry --dense-default-dataset only with DENSE_RELEASE_D122=1 (Max's d122 ruling)" ;;
      --checks)
        # The base and the release run their checks in one mode, which only
        # ROUTE_A_CHECKS sets.
        fail "RELEASE_EXTRA_ARGS may not carry $a: set ROUTE_A_CHECKS, which passes --checks to the base and the release" ;;
      --skip-reform-validation|--allow-unpinned-feed|--selection-source-*|\
      --selection-mass-protection|--evidence-release|--evidence-failure-owners|--allow-*|\
      --skip-reform-coverage-smoke|--skip-out-of-sample-reforms|--no-target-materialization-cache|\
      --exact-k*|--pool-manifest*|--staging-*|--no-staging|--release-id|--out|--checkpoint-root|--base-h5|--ledger-facts*|\
      --sample-receipt|--export-input-mass-reference-*)
        fail "RELEASE_EXTRA_ARGS may not carry $a (it would make the run not a release, or it is set by the driver)" ;;
    esac
  done
}

# One value of the reference's resolution record, by a dotted key.
reference_record_field() {  # $1 = key, such as reference.build
  "$PYTHON" - "$REFERENCE_DIR/reference.json" "$1" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    value = json.load(handle)
for key in sys.argv[2].split("."):
    value = value[key]
print(value)
PY
}

# --resolve: the reference the run keeps, or the one a run resolves at start.
report_reference() {
  local label
  if [ -f "$REFERENCE_DIR/reference.json" ]; then
    label=$(reference_record_field input_mass_reference.label 2>/dev/null) || label="an unreadable resolution record"
    log "export input-mass reference: kept in $REFERENCE_DIR ($label); the run compares with it"
  elif [ -n "$REFERENCE_BUILD" ]; then
    log "export input-mass reference: none kept; the run resolves the listed build $REFERENCE_BUILD into $REFERENCE_DIR at its start, before the base"
  else
    log "export input-mass reference: none kept; the run resolves the national line's current build into $REFERENCE_DIR at its start, before the base"
  fi
}

report_resolution() {  # $1 = label of the ref checked
  local x
  log "inputs: ${#INPUT_PROBLEMS[@]} problem(s); see $RUN_ROOT/inputs.resolved.json"
  for x in ${INPUT_PROBLEMS[@]+"${INPUT_PROBLEMS[@]}"}; do log "  INPUT PROBLEM: $x"; done
  for x in ${COMMIT_NOTES[@]+"${COMMIT_NOTES[@]}"}; do log "  commit ($1): $x"; done
  for x in ${COMMIT_BLOCKERS[@]+"${COMMIT_BLOCKERS[@]}"}; do log "  BLOCKER ($1): $x"; done
}

# The base's location arguments for LOCATION_RULE, into BASE_LOCATION_ARGS.
# Call it once W is set. legacy keeps the published run's flags and order.
# block_v1 drops the SOI district draw (--assign-congressional-districts and
# its seed), because the base refuses them beside --location-rule block_v1. It
# keeps the feed, which ages the PUF donor, the vintage crosswalk, which the
# release checks, and the block ladder, which the draw samples.
base_location_args() {
  if [ "$LOCATION_RULE" = block_v1 ]; then
    BASE_LOCATION_ARGS=(--ledger-facts "$BASE_LEDGER_FACTS"
      --congressional-district-vintage-crosswalk "$W/$CROSSWALK_REL"
      --location-rule block_v1 --location-seed 0 --block-ladder-artifact "$LADDER")
  else
    BASE_LOCATION_ARGS=(--ledger-facts "$BASE_LEDGER_FACTS"
      --assign-congressional-districts --congressional-district-vintage-crosswalk "$W/$CROSSWALK_REL"
      --congressional-district-seed 0 --block-ladder-artifact "$LADDER")
  fi
}

# Stops the run unless the base it would keep was built with this run's
# PUF_GAINS_LEVEL: a base's name and commit don't tell the levels apart, so the
# release would read the other one without a word. The Modal hand-off
# records the effective level in the stage context instead of COMMAND.json.
refuse_other_gains_level() {
  local kept='' requested=$PUF_GAINS_LEVEL context=$RUN/base-sup/modal-stage_run_context.json
  if [ -f "$RUN/base-sup/COMMAND.json" ]; then
    kept=$("$PY" -c 'import json,sys; a=json.load(open(sys.argv[1]))["argv"]; f="--puf-gains-level"; print(a[a.index(f)+1] if f in a else "")' "$RUN/base-sup/COMMAND.json") \
      || fail "cannot read the base's command in $RUN/base-sup/COMMAND.json"
  elif [ -f "$context" ]; then
    kept=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_config"].get("puf_gains_level", ""))' "$context") \
      || fail "cannot read the Modal base's run config in $context"
    # The context records the effective setting even when the plan omitted it.
    if [ -n "$kept" ]; then : "${requested:=rest_of_tax_file}"; fi
  fi
  [ "$kept" = "$requested" ] \
    || fail "the base in $RUN was built with PUF_GAINS_LEVEL=${kept:-(empty)}, not ${PUF_GAINS_LEVEL:-(empty)}: build this one in another run root (RUN_ROOT), or restore the setting"
}

# A new build's ID, in the release tool's default shape:
# populace-us-2024-[sample-]<base digest>-<commit>-<UTC time>. The release
# requires "-sample-" in the ID of a build with --sample-receipt and refuses it
# in any other build's, and the dry run passes this ID on to the release.
new_release_id() {
  local sample_segment=
  if [ "${MODE-}" = sample ]; then
    sample_segment=sample-
  fi
  printf 'populace-us-2024-%s%s-%s-%s\n' "$sample_segment" "${BASE_SHA:0:7}" "${C:0:12}" \
    "$(date -u +%Y%m%dT%H%M%SZ)"
}

# The dense release's command, or with sparse the sparse release's: the same
# launcher, base, inputs and arguments, without --dense-default-dataset, with
# --l0-target-records SPARSE_HOUSEHOLDS, and with SPARSE_MAX_WEIGHT_RATIO and
# SPARSE_TARGET_LOSS_MULTIPLIERS in place of the dense release's
# --max-weight-ratio and --target-loss-multiplier options when they are set.
# Either builds as $RID into $REL_OUT from $REL_CKPT, which the caller sets.
release_command() {  # $1 = dense (the default) or sparse
  local arm=${1:-dense} word skip=0
  local -a words=() extra=() staging=() launcher=() sample=() checks=()
  # shellcheck disable=SC2206 # retain the driver's word-split extra-args contract
  words=($RELEASE_EXTRA_ARGS)
  case "$arm" in
  dense) extra=(${words[@]+"${words[@]}"}) ;;
  sparse)
    for word in ${words[@]+"${words[@]}"}; do
      if [ "$skip" = 1 ]; then skip=0; continue; fi
      case "$word" in
        --dense-default-dataset|--l0-target-records=*) continue ;;
        --l0-target-records) skip=1; continue ;;
        --max-weight-ratio=*) [ -z "$SPARSE_MAX_WEIGHT_RATIO" ] || continue ;;
        --max-weight-ratio) [ -z "$SPARSE_MAX_WEIGHT_RATIO" ] || { skip=1; continue; } ;;
        --target-loss-multiplier=*) [ -z "$SPARSE_TARGET_LOSS_MULTIPLIERS" ] || continue ;;
        --target-loss-multiplier) [ -z "$SPARSE_TARGET_LOSS_MULTIPLIERS" ] || { skip=1; continue; } ;;
      esac
      extra+=("$word")
    done
    extra+=(--l0-target-records "$SPARSE_HOUSEHOLDS")
    [ -z "$SPARSE_MAX_WEIGHT_RATIO" ] || extra+=(--max-weight-ratio "$SPARSE_MAX_WEIGHT_RATIO")
    # The entries were checked as the settings were read: none holds a space.
    for word in $SPARSE_TARGET_LOSS_MULTIPLIERS; do
      extra+=(--target-loss-multiplier "$word")
    done
    ;;
  *) fail "release_command: no release $arm" ;;
  esac
  # --sample: the release reads the sample as its base, with the sampler's
  # receipt, which its build record then names.
  if [ "${MODE-}" = sample ]; then
    sample=(--sample-receipt "$SAMPLE_RECEIPT")
  fi
  case "${ROUTE_A_STAGING-1}" in
  0)
    staging=(--no-staging)
    launcher=(/usr/bin/env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u HUGGING_FACE_TOKEN_MAX)
    ;;
  1)
    launcher=("$TOKEN_WRAPPER" "$AGENT_SECRET")
    ;;
  *) fail "ROUTE_A_STAGING must be 0 or 1" ;;
  esac
  # How the release's checks run: nothing at enforce, the default, so an
  # enforcing run's command is that of a run before ROUTE_A_CHECKS existed.
  case "${ROUTE_A_CHECKS-enforce}" in
  enforce) ;;
  report|skip) checks=(--checks "$ROUTE_A_CHECKS") ;;
  *) fail "ROUTE_A_CHECKS must be enforce, report or skip" ;;
  esac
  # --checks comes before --seed, where it has always been: a rerun keeps an
  # accepted build only while its recorded command is the one given here.
  RELEASE_ARGV=("${launcher[@]}" "$PY" -B tools/build_us_fiscal_refresh_release.py
    --base-h5 "$BASE_H5"
    --ledger-facts "$FEED" --ledger-facts-sha256 "$FEED_SHA"
    --ssi-take-up-prior-weight-basis "$SSI" --ssi-take-up-prior-weight-basis-sha256 "$SSI_SHA"
    --scf-summary-extract "$SCF"
    --export-input-mass-reference-record "$EXPORT_MASS_REF_RECORD"
    ${checks[@]+"${checks[@]}"}
    --out "$REL_OUT" --release-id "$RID" --checkpoint-root "$REL_CKPT" --seed 0
    ${sample[@]+"${sample[@]}"} ${staging[@]+"${staging[@]}"} ${extra[@]+"${extra[@]}"})
}

# --sample's sampler: whole source households drawn from SAMPLE_BASE_H5 into
# SAMPLE_DIR, beside the receipt the release reads. It reads a local file and
# stages nothing, so it runs as the probe does, without the HF credentials.
sample_command() {
  SAMPLE_ARGV=("${PROBE_LAUNCHER[@]}" "$PY" -B "$HOUSEHOLD_SAMPLER"
    --base "$SAMPLE_BASE_H5" --fraction "$SAMPLE_FRACTION" --seed "$SAMPLE_SEED"
    --out "$SAMPLE_DIR")
}

certify_command() {
  # Certification stages where its build staged, in a run of its own, so it
  # needs the release stage's staging credential. Without staging it runs as
  # the release stage does: online, without the HF tokens (microcosm#1585
  # item 11, PR 4a). ROUTE_A_CERTIFY_TIER chooses the tier.
  local -a staging=() launcher=() tier=()
  case "${ROUTE_A_STAGING-1}" in
  0)
    staging=(--no-staging)
    launcher=(/usr/bin/env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u HUGGING_FACE_TOKEN_MAX)
    ;;
  1)
    launcher=("$TOKEN_WRAPPER" "$AGENT_SECRET")
    ;;
  *) fail "ROUTE_A_STAGING must be 0 or 1" ;;
  esac
  case "${ROUTE_A_CERTIFY_TIER-certified}" in
  certified) ;;
  evidence)
    tier=(--evidence-release)
    [ -n "${ROUTE_A_EVIDENCE_FAILURE_OWNERS-}" ] && tier+=(--evidence-failure-owners "$ROUTE_A_EVIDENCE_FAILURE_OWNERS")
    ;;
  *) fail "ROUTE_A_CERTIFY_TIER must be certified or evidence" ;;
  esac
  CERTIFY_ARGV=("${launcher[@]}" "$W/.venv/bin/python" -B tools/certify_build.py
    "$REL_OUT" ${staging[@]+"${staging[@]}"} ${tier[@]+"${tier[@]}"})
}

dry_run_command() {  # $1 = the release stage, release (the default) or sparse-release
  # The release's gates, dry-run on this base from the config the release
  # stage runs (tools/dry_run_us_release_gates.py, microcosm#1042). It starts
  # the release tool as that stage does, so it gets the same launcher: it
  # keeps hosted progress reporting and writes no staging run files.
  local stage=${1:-release}
  local -a launcher=()
  case "${ROUTE_A_STAGING-1}" in
  0)
    launcher=(/usr/bin/env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u HUGGING_FACE_TOKEN_MAX)
    ;;
  1)
    launcher=("$TOKEN_WRAPPER" "$AGENT_SECRET")
    ;;
  *) fail "ROUTE_A_STAGING must be 0 or 1" ;;
  esac
  DRY_RUN_ARGV=("${launcher[@]}" "$PY" -B tools/dry_run_us_release_gates.py
    --release-config "$RUN/$stage-config.json" --json-out "$RUN/$stage-dry-run.json")
}

# What checked a release's settings before it started, for the hand-offs: its
# dry run's result, or why none ran.
dry_run_outcome() {  # $1 = release-dry-run or sparse-release-dry-run
  if [ "${ROUTE_A_CHECKS-enforce}" != enforce ]; then
    echo "not run (ROUTE_A_CHECKS=$ROUTE_A_CHECKS)"
  else
    cat "$RUN/$1-sup/ACCEPTED" 2>/dev/null || echo "not run"
  fi
}

# The digest of a release command with its build ID taken out: a restart's
# new ID changes nothing in it, and changed settings do.
release_settings_key() {  # $1 = build ID, then the release argv
  "$PY" - "$@" <<'EOF'
import hashlib
import json
import sys

build, *argv = sys.argv[1:]
named = [argument.replace(build, "<build>") for argument in argv]
print(hashlib.sha256(json.dumps(named).encode()).hexdigest())
EOF
}

# 0 when the accepted stage $1 ran exactly the command that follows it.
stage_ran() {  # $1 = stage name, then its argv
  "$PY" - "$RUN/$1-sup/COMMAND.json" "${@:2}" <<'EOF'
import json
import sys

recorded, *argv = sys.argv[1:]
with open(recorded, encoding="utf-8") as handle:
    sys.exit(0 if json.load(handle).get("argv") == argv else 1)
EOF
}

# 0 when the release that the stage records ran the given release
# command; otherwise 1, and it prints the arguments that differ. Two paths that
# lead to one file are the same argument. With RELEASE_MUST_MATCH=1 only what
# changes the build counts: the release tool's own arguments, without
# --no-staging. So a finished release can still be certified with staging
# switched off, or after the token helper or the checkout moved.
release_ran() {  # $1 = release or sparse-release, then the release argv
  local stage=$1
  shift
  "$PY" - "${RELEASE_MUST_MATCH-0}" "$RUN/$stage-sup/COMMAND.json" "$@" <<'EOF'
import difflib
import json
import os
import sys

must_match, recorded, *argv = sys.argv[1:]
tool = "tools/build_us_fiscal_refresh_release.py"


def compared(argv):
    start = argv.index(tool) if tool in argv else 0
    launcher, words = argv[:start], argv[start:]
    if must_match == "1":
        launcher, words = [], [word for word in words if word != "--no-staging"]
    files = [os.path.realpath(word) if word.startswith("/") else word for word in words]
    return launcher + words, launcher + files


with open(recorded, encoding="utf-8") as handle:
    ran, ran_as = compared(json.load(handle)["argv"])
now, now_as = compared(argv)
matcher = difflib.SequenceMatcher(None, ran_as, now_as, autojunk=False)
for change, i, j, k, m in matcher.get_opcodes():
    if change != "equal":
        print(*(f"< {word}" for word in ran[i:j]), *(f"> {word}" for word in now[k:m]), sep="\n")
sys.exit(ran_as != now_as)
EOF
}

# The digest of what the release reads by path, beside its command: the
# base H5, the release's pinned inputs (verified against their files before
# the release starts) and the export input-mass reference record the run
# resolved (resolve_export_mass_reference). The command alone cannot tell a
# file replaced in place under the same path, such as a base H5 built again
# at the same path (review of #1681).
release_inputs_key() {
  [[ $EXPORT_MASS_REF_SHA =~ ^[0-9a-f]{64}$ ]] || return 1
  {
    printf 'base_h5|%s\n' "$BASE_SHA"
    input_rows | awk -F'|' '$1 == "release_ledger_facts" || $1 == "ssi_take_up_prior_basis" || $1 == "scf_summary_extract" { print $1 "|" $3 }'
    printf 'export_input_mass_reference|%s\n' "$EXPORT_MASS_REF_SHA"
  } | openssl dgst -sha256 -r | cut -c1-64
}

# Stops the run unless release $RID, which it would keep, was started with this
# run's command and inputs: kept with others, it would pass for this run's
# without a word (review of #1681). A sample rerun builds again in a sample run
# directory of its own, since --rebuild is a mode of its own.
refuse_other_release() {
  local REBUILD_ADVICE inputs_now differs arm=${1:-dense} stage=release
  if [ "$arm" = sparse ]; then
    stage=sparse-release
    local RID=$2 REL_CKPT=$RUN/sparse-$SPARSE_HOUSEHOLDS-checkpoints
    local REL_OUT=$RUN/sparse-$SPARSE_HOUSEHOLDS-out/$RID
  fi
  if [ "$MODE" = sample ]; then
    REBUILD_ADVICE="move $RUN aside to sample and build again with these"
  elif [ "$RELEASE_MUST_MATCH" = 1 ]; then
    REBUILD_ADVICE="build with these in another run root (RUN_ROOT)"
    # With 0 the driver goes by sparse-release.settings alone, so it builds the
    # sparse build again only where that file names other settings than these.
    [ "$arm" != sparse ] || sparse_release_built_from_these || REBUILD_ADVICE="set RELEASE_MUST_MATCH=0 to build only the sparse build again with these, $REBUILD_ADVICE"
  else
    REBUILD_ADVICE="rerun with --rebuild to build again with these"
  fi
  release_command "$arm"
  if ! differs=$(release_ran "$stage" "${RELEASE_ARGV[@]}"); then
    if [ "$RELEASE_MUST_MATCH" = 1 ]; then
      log "the arguments that differ, < build $RID's and > this run's:"
      printf '%s\n' "$differs" | tee -a "$LOG"
    fi
    fail "build $RID was started with other release settings than this run's (its command is in $RUN/$stage-sup/COMMAND.json): $REBUILD_ADVICE, or restore them"
  fi
  if [ -f "$RUN/$stage-inputs.key" ]; then
    inputs_now=$(release_inputs_key) || fail "cannot digest the release's inputs"
    [ "$inputs_now" = "$(cat "$RUN/$stage-inputs.key")" ] \
      || fail "build $RID was started with other release inputs than it would read now: the base H5, a pinned release input or the export input-mass reference changed in place since: $REBUILD_ADVICE, or restore them"
  elif [ "$RELEASE_MUST_MATCH" = 1 ]; then
    fail "build $RID cannot be compared with this run's release inputs, since $RUN/$stage-inputs.key is missing: $REBUILD_ADVICE, or restore it"
  else
    log "release inputs not compared: $RUN/$stage-inputs.key predates this driver"
  fi
}

# The probe's arguments, one per line, from the build record: the export,
# then its reference. A build that passed its gates is its own reference
# (its build directory). A failed build is no reference, nor is one whose
# certification found gates failing (certification_failures.json, its own
# attempts only), so their fit and target surface are given instead, which
# the probe accepts of any build (tools/probe_us_post_export.py; review of
# #1681).
probe_record_arguments() {  # $1 = 1 when the build failed its release gates
  "$PY" - "$REL_OUT/build_record.json" "$1" <<'EOF'
import json
import sys
from pathlib import Path

record_path, failed = Path(sys.argv[1]), sys.argv[2] == "1"
record = json.loads(record_path.read_text(encoding="utf-8"))
register = record_path.parent / "certification_failures.json"
if not failed and register.exists():
    try:
        attempts = json.loads(register.read_text(encoding="utf-8"))["attempts"]
        failed = any(
            attempt.get("record_sha256") in (None, record.get("record_sha256"))
            and attempt.get("failures")
            for attempt in attempts
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        failed = True
layout = record["layout"]
build_dir = record_path.parent / layout["build_dir"]
lines = [record_path.parent / layout["artifact_root"] / layout["dataset_filename"]]
if failed:
    selection = (record.get("manifest") or {}).get("target_surface_selection") or {}
    lines += ["--calibration-diagnostics", build_dir / "calibration_diagnostics.json"]
    if selection.get("mode"):
        lines += ["--target-surface", selection["mode"]]
    dropped = selection.get("dropped_congressional_district_targets")
    if dropped is not None:
        lines += ["--dropped-congressional-district-targets", dropped]
else:
    lines += ["--reference-release-dir", build_dir]
print("\n".join(str(line) for line in lines))
EOF
}

probe_commands() {  # $1 = 1 when the build failed its release gates
  local line
  local -a found=()
  while IFS= read -r line; do found+=("$line"); done < <(probe_record_arguments "$1")
  [ ${#found[@]} -ge 3 ] || fail "cannot read the export and the probe's reference from $REL_OUT/build_record.json"
  PROBE_SAMPLE_ARGV=("${PROBE_LAUNCHER[@]}" "$PY" -B tools/sample_us_export_households.py
    --export "${found[0]}" --fraction 0.05 --seed 0 --out "$RUN/probe/subsample")
  PROBE_ARGV=("${PROBE_LAUNCHER[@]}" "$PY" -B tools/probe_us_post_export.py
    --export "$RUN/probe/subsample/${found[0]##*/}" --out "$RUN/probe/report"
    "${found[@]:1}" --stages "$PROBE_STAGES")
}

# ---------------------------------------------------------------------------
# Dry run.
# ---------------------------------------------------------------------------
FETCH_OK=1
git -C "$MAIN" fetch origin --quiet || FETCH_OK=0
if [ "$MODE" = resolve ]; then
  LOG=$RUN_ROOT/resolve.log
  REF=${COMMIT:-origin/main}
  PREF=${PREFLIGHT_COMMIT:-$REF}
  [ "$FETCH_OK" = 1 ] || { echo "git fetch origin failed" >&2; exit 1; }
  log "resolve: build ref $REF ($(git -C "$MAIN" rev-parse --short=12 "$REF" 2>/dev/null)), preflight ref $PREF"
  verify_inputs
  check_commit "$REF" "$PREF"
  report_resolution "$REF"
  report_reference
  log "free disk $(( $(free_bytes) / GIB )) GiB; chain: $(grep -E '^[0-9-]{10} [0-9:]{8} ' "$CHAIN_LOG" | tail -1)"
  [ ${#INPUT_PROBLEMS[@]} = 0 ] || exit 2
  exit 0
fi

# ---------------------------------------------------------------------------
# Real run.
# ---------------------------------------------------------------------------
LOCK=$RUN_ROOT/.route_a.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  other=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$other" ] && kill -0 "$other" 2>/dev/null; then
    echo "another route_a.sh (pid $other) holds $LOCK" >&2; exit 75
  fi
  rm -f "$LOCK/pid"; rmdir "$LOCK" 2>/dev/null
  mkdir "$LOCK" || { echo "cannot take $LOCK" >&2; exit 75; }
fi
# Two starts at once can each find no live driver in the lock and take it. A
# start never writes its pid over another's, and the one whose pid is there a
# second later holds the lock.
( set -C; echo $$ > "$LOCK/pid" ) 2>/dev/null || { echo "another route_a.sh took $LOCK" >&2; exit 75; }
sleep 1
[ "$(cat "$LOCK/pid" 2>/dev/null)" = $$ ] || { echo "another route_a.sh took $LOCK" >&2; exit 75; }
trap 'rm -f "$LOCK/pid"; rmdir "$LOCK" 2>/dev/null' EXIT
rm -f "$RUN_ROOT/ROUTE_A_FAILED"
# A sample run's hand-over holds only for the run that wrote it.
[ "$MODE" = sample ] && rm -f "$RUN_ROOT/ROUTE_A_SAMPLED.json"

log "route A driver start (pid $$)"
log "settings: $ROUTE_A_ENV"
if [ "$MODE" = sample ] && [ -n "${SAMPLE_DRAWN_RECEIPT:-}" ]; then
  log "--sample: draws no sample; builds the release without staging on the sample another run drew ($SAMPLE_FRACTION of $SAMPLE_BASE_H5, seed $SAMPLE_SEED), whose receipt is $SAMPLE_DRAWN_RECEIPT; every stage is stopped at the memory budget"
elif [ "$MODE" = sample ]; then
  log "--sample: draws $SAMPLE_FRACTION of $SAMPLE_BASE_H5 (seed $SAMPLE_SEED) and builds the release on it without staging; every stage is stopped at the memory budget"
fi
[ "$FETCH_OK" = 1 ] || log "warning: git fetch origin failed; checking pins against local refs"
[ -n "$COMMIT" ] || fail "COMMIT is unset in route_a.env: choose a pushed commit carrying #959 (and the new-lineage preflight PR)"
C=$(git -C "$MAIN" rev-parse --verify --quiet "$COMMIT^{commit}") || fail "COMMIT $COMMIT not found after git fetch origin"
PC=$(git -C "$MAIN" rev-parse --verify --quiet "${PREFLIGHT_COMMIT:-$C}^{commit}") || fail "PREFLIGHT_COMMIT $PREFLIGHT_COMMIT not found"
refuse_bad_release_args
# Certifying an accepted build reads none of the raw inputs, which the build
# verified when it ran, so they are not hashed again (microcosm#1585 item 11,
# PR 4a). RELEASE_MUST_MATCH=1 compares the release's inputs by their pins, so
# they are.
CERTIFY_ONLY=0
if [ "$ROUTE_A_CERTIFY" = 1 ] && [ "$RELEASE_MUST_MATCH" = 0 ] && [ -f "$RUN_ROOT/run-${C:0:12}/release-sup/ACCEPTED" ]; then
  if [ -f "$RUN_ROOT/run-${C:0:12}/sparse-release-sup/ACCEPTED" ]; then
    CERTIFY_ONLY=1
  fi
fi
# --probe reads the written sparse build alone, so it needs an accepted one,
# and hashes no raw input either.
if [ "$MODE" = probe ]; then
  [ -f "$RUN_ROOT/run-${C:0:12}/release-sup/ACCEPTED" ] \
    || fail "--probe: no accepted build at ${C:0:12} under $RUN_ROOT; build it first (route_a.sh)"
  [ -f "$RUN_ROOT/run-${C:0:12}/sparse-release-sup/ACCEPTED" ] \
    || fail "--probe: no accepted sparse build at ${C:0:12} under $RUN_ROOT; build it first (route_a.sh)"
  CERTIFY_ONLY=1
fi
if [ "$CERTIFY_ONLY" = 1 ]; then
  log "inputs: not hashed again; the build at ${C:0:12} is accepted and neither certification nor the probe reads them"
else
  verify_inputs
fi
check_commit "$C" "$PC"
report_resolution "$C"
[ ${#INPUT_PROBLEMS[@]} = 0 ] || fail "input problems (see above)"
[ ${#COMMIT_BLOCKERS[@]} = 0 ] || fail "commit blockers (see above)"

RUN=$RUN_ROOT/run-${C:0:12}
# A sample run keeps its stages apart from a full build's at the same commit.
if [ "$MODE" = sample ]; then RUN=$RUN_ROOT/sample-${C:0:12}; fi
mkdir -p "$RUN"
# Whether a stage is accepted: by a driver (its ACCEPTED file), or, for
# result_accepted, by its supervisor's result, which the supervisor of an
# earlier, stopped driver can have written.
stage_done() { [ -f "$RUN/$1-sup/ACCEPTED" ]; }
result_accepted() {  # $1 dir, $2 accepted return codes ("0" or "0 2")
  local rc
  [ -f "$1/RESULT.json" ] || return 1
  grep -q '"refusal": null' "$1/RESULT.json" || return 1
  rc=$(sed -n 's/^ *"returncode": \(-\{0,1\}[0-9]*\),*$/\1/p' "$1/RESULT.json")
  case " $2 " in *" $rc "*) echo "$rc"; return 0 ;; esac
  return 1
}
# A stage that will not start again: accepted, or finished by the supervisor
# of an earlier, stopped driver with a return code run_stage accepts.
stage_kept() { stage_done "$1" || result_accepted "$RUN/$1-sup" "$2" >/dev/null; }
# A supervisor an earlier, stopped driver left running the stage, which this
# driver waits for (wait_prior_supervisor) and whose result it keeps. The
# folder's name is made literal for pgrep, which reads a pattern.
supervisor_running() {
  local folder
  folder=$(printf '%s' "$RUN/$1-sup" | LC_ALL=C sed 's/[][\.*^$+?(){}|]/\\&/g')
  pgrep -f "supervise\.py $folder " >/dev/null 2>&1
}
# A stage this run may start: neither kept nor still running.
stage_will_start() { ! stage_kept "$1" "$2" && ! supervisor_running "$1"; }

# --- 1. Clean worktree(s) at pushed commits, with a locked environment. Light
# (git worktree add + uv sync), so it runs before the wait and fails early. ---
ensure_worktree() {  # $1 = full sha; sets WT
  local c=$1
  WT=$WT_ROOT/microcosm-route-a-${c:0:12}
  if [ -d "$WT" ]; then
    [ "$(git -C "$WT" rev-parse HEAD)" = "$c" ] || fail "$WT exists but is not at $c"
  else
    git -C "$MAIN" worktree add --detach "$WT" "$c" >>"$LOG" 2>&1 || fail "git worktree add $WT $c"
    log "created worktree $WT at $c"
  fi
  [ -z "$(git -C "$WT" status --porcelain)" ] || fail "worktree $WT is dirty"
  local marker=$WT/.venv/.route_a_synced synced
  if [ ! -f "$marker" ]; then
    log "uv sync --python $UV_SYNC_PYTHON --all-packages --locked --extra us in $WT"
    # uv refuses --locked beside UV_FROZEN=1, which a profile shell may export,
    # so the sync drops it, as supervise.py does for the stages.
    (cd "$WT" && unset UV_FROZEN && "$UV" sync --python "$UV_SYNC_PYTHON" --all-packages --locked --extra us) >>"$LOG" 2>&1 || fail "uv sync in $WT"
    "$WT/.venv/bin/python" -c 'import psutil, policyengine_us' >>"$LOG" 2>&1 || fail "venv in $WT lacks psutil/policyengine_us"
    printf '%s\npython=%s\n' "$(date '+%F %T')" "$UV_SYNC_PYTHON" > "$marker"
  else
    # A resumed chain keeps its venv; a changed interpreter setting would
    # otherwise be ignored without a word.
    synced=$(sed -n 's/^python=//p' "$marker")
    if [ -z "$synced" ]; then
      log "worktree $WT was synced before its interpreter was recorded; keeping its venv"
    elif [ "$synced" != "$UV_SYNC_PYTHON" ]; then
      fail "worktree $WT was synced with --python $synced, not UV_SYNC_PYTHON=$UV_SYNC_PYTHON: set it back, or remove $marker to re-sync"
    fi
  fi
  [ -z "$(git -C "$WT" status --porcelain)" ] || fail "worktree $WT dirty after uv sync"
}
ensure_worktree "$C"; W=$WT
ensure_worktree "$PC"; PW=$WT
PY=$W/.venv/bin/python
CROSSWALK_ACTUAL=$(sha_of "$W/$CROSSWALK_REL") || fail "could not read $W/$CROSSWALK_REL to hash it"
[ "$CROSSWALK_ACTUAL" = "$CROSSWALK_SHA" ] || fail "packaged crosswalk digest in $W"
PEUS=$("$PY" -c 'import importlib.metadata as m; print(m.version("policyengine-us"))')
[ -x "$W/.venv/bin/microcosm-publish-release-build" ] || fail "no microcosm-publish-release-build in $W/.venv"
log "build worktree $W (policyengine-us $PEUS); preflight worktree $PW"
# The pool planner plans every pooled stage this run will start, now, before
# the first stage: the run is refused here when the planner refuses one
# (stage_memory.py, tracker task 2.6 · 4). A stage an earlier run kept, or an
# earlier driver's supervisor is still running, is not started again, so it is
# not planned; each dry run is planned whenever its release is and the run
# enforces its checks, since it is kept only for the settings it checked. --rebuild sets the accepted builds
# aside after this check, so it plans the releases it builds again. A run that
# builds plans the sparse release after the dense one whenever the dense
# release builds again, or the sparse build is not kept for these sparse
# settings, and certification whenever the sparse release is. Certification of an accepted sparse build is planned at the batch
# size its build recorded, as at its own stage; of a build this run will
# make, at the one RELEASE_EXTRA_ARGS gives the release, which records it.
release_accepted() { stage_kept release "0 $BUILT_FAILED_GATES_RC"; }
release_kept() { [ "$REBUILD" != 1 ] && release_accepted; }
release_will_run() { [ "$REBUILD" = 1 ] || stage_will_start release "0 $BUILT_FAILED_GATES_RC"; }
# The sparse release is kept only for the dense build and the sparse settings
# it was started with, which the driver records beside it as it
# starts it ($RUN/sparse-release.settings); with others, the run builds it
# again and keeps the dense build.
sparse_settings() {
  printf 'households=%s max_weight_ratio=%s target_loss_multipliers=%s\n' \
    "$SPARSE_HOUSEHOLDS" "$SPARSE_MAX_WEIGHT_RATIO" "$SPARSE_TARGET_LOSS_MULTIPLIERS"
}
sparse_release_current() {
  [ "$REBUILD" != 1 ] && grep -qxF "sparse_settings=$(sparse_settings)" "$RUN/sparse-release.settings" 2>/dev/null
}
sparse_release_kept() {
  ! release_will_run && sparse_release_current && stage_kept sparse-release "0 $BUILT_FAILED_GATES_RC"
}
sparse_release_will_run() {
  release_will_run || ! sparse_release_current || stage_will_start sparse-release "0 $BUILT_FAILED_GATES_RC"
}
# The accepted release's build ID, from its command, or another of its options.
accepted_release_id() {  # $1 = release (the default) or sparse-release, $2 = --release-id (the default) or another option
  "$PY" -c 'import json,sys; a=json.load(open(sys.argv[1]))["argv"]; print(a[a.index(sys.argv[2])+1])' \
    "$RUN/${1:-release}-sup/COMMAND.json" "${2:---release-id}"
}
RUN_STAGES=()
RUN_BUILD_RECORD=()
if [ "$CERTIFY_ONLY" != 1 ] || [ "$REBUILD" = 1 ]; then
  if [ "$MODE" != sample ] && stage_will_start base 0; then RUN_STAGES+=(base); fi
  if release_will_run; then
    [ "$ROUTE_A_DRY_RUN" = 1 ] && [ "$ROUTE_A_CHECKS" = enforce ] && RUN_STAGES+=(release-dry-run)
    RUN_STAGES+=(release)
  fi
fi
if [ "$MODE" = run ] && sparse_release_will_run; then
  [ "$ROUTE_A_DRY_RUN" = 1 ] && [ "$ROUTE_A_CHECKS" = enforce ] && RUN_STAGES+=(sparse-release-dry-run)
  RUN_STAGES+=(sparse-release)
fi
if [ "$MODE" = probe ] && stage_will_start probe 0; then RUN_STAGES+=(probe); fi
# A sparse release that builds sets aside a certification on disk, which
# read another build, so certification then runs again.
if [ "$MODE" = run ] && [ "$ROUTE_A_CERTIFY" = 1 ] \
    && { sparse_release_will_run || stage_will_start certify 0; }; then
  RUN_STAGES+=(certify)
  if sparse_release_kept && SPARSE_ACCEPTED_OUT=$(accepted_release_id sparse-release --out 2>/dev/null) \
      && [ -f "$SPARSE_ACCEPTED_OUT/build_record.json" ]; then
    RUN_BUILD_RECORD=(--build-record "$SPARSE_ACCEPTED_OUT/build_record.json")
  fi
fi
RUN_PLANS=$("$PY" "$STAGE_MEMORY" --build-worktree "$W" check ${RUN_STAGES[@]+"${RUN_STAGES[@]}"} \
  --release-args="$RELEASE_EXTRA_ARGS" ${RUN_BUILD_RECORD[@]+"${RUN_BUILD_RECORD[@]}"} 2>&1) \
  || fail "the pool planner refuses this run: $RUN_PLANS"
while IFS= read -r plan; do log "$plan"; done <<<"$RUN_PLANS"


# --- 2. Wait for the overnight chain to leave the machine. ---
chain_alive() {
  pgrep -f 'overnight_chain\.sh' >/dev/null 2>&1 && return 0
  pgrep -f "supervise\.py $CHAIN_ROOT/run/" >/dev/null 2>&1 && return 0
  return 1
}
chain_terminal_line() {
  grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} (CHAIN DONE|FAIL: )' "$CHAIN_LOG" 2>/dev/null | tail -1
}
waited=0
while chain_alive; do
  if [ "$EARLY_START_AFTER_HEAVY" = 1 ] && grep -q 'local release preflight passed' "$CHAIN_LOG" 2>/dev/null; then
    log "overnight chain still running its certification/publication tail; heavy stages are over (EARLY_START_AFTER_HEAVY=1)"
    break
  fi
  [ $(( waited % 1800 )) = 0 ] && log "waiting for the overnight chain: $(grep -E '^[0-9-]{10} [0-9:]{8} ' "$CHAIN_LOG" | tail -1 | cut -c1-160)"
  sleep 300; waited=$(( waited + 300 ))
done
end_line=$(chain_terminal_line)
if chain_alive; then
  log "overnight chain still alive in its tail; starting early (last terminal line: ${end_line:-none})"
else
  case "$end_line" in
    *"CHAIN DONE"*) log "overnight chain finished: $end_line" ;;
    *"FAIL: "*) log "overnight chain ended in failure; the machine is free, proceeding: $end_line" ;;
    *) log "overnight chain process gone without CHAIN DONE or FAIL; proceeding" ;;
  esac
fi
if [ "$CERTIFY_ONLY" != 1 ]; then
  verify_inputs
  [ ${#INPUT_PROBLEMS[@]} = 0 ] || { report_resolution "$C"; fail "inputs changed while waiting"; }
fi

# --- helpers for supervised stages ---
# Free memory as the build reads it (microcosm.build.host_resources, loaded from
# its file): psutil's available memory, bounded by a cgroup limit.
avail_ram_bytes() { "$PY" "$SCRIPT_DIR/../load_host_resources.py" available-memory-bytes; }
# Waits until the free memory and free disk the stage's configuration names
# are there: the memory stage_memory_bytes gave it (0 for a stage that runs no
# pooled stage) and its disk.
wait_resources() {  # $1 stage config, $2 label, $3 disk hint
  local need ram_need disk_need ram disk deadline=$(( $(date +%s) + RESOURCE_WAIT_HOURS * 3600 )) n=0
  need=$("$PY" -c 'import json, sys; limits = json.load(open(sys.argv[1]))["limits"]; print(limits["available_ram_admission_bytes"], limits["disk_admission_bytes"])' "$1") \
    || fail "$2: cannot read the free memory and disk it waits for from $1"
  read -r ram_need disk_need <<<"$need"
  while :; do
    ram=$(avail_ram_bytes); disk=$(free_bytes)
    [[ $ram =~ ^[0-9]+$ && $disk =~ ^[0-9]+$ ]] || fail "$2: cannot read free memory ($ram) or free disk ($disk)"
    [ "$ram" -ge "$ram_need" ] && [ "$disk" -ge "$disk_need" ] && return 0
    [ "$(date +%s)" -lt "$deadline" ] || fail "$2: needs $(gib_text "$ram_need") GiB of free memory and $(gib_text "$disk_need") GiB of free disk; has $(gib_text "$ram") and $(gib_text "$disk") GiB after ${RESOURCE_WAIT_HOURS} h. ${3:-}"
    [ $(( n % 6 )) = 0 ] && log "$2 waiting: free memory $(gib_text "$ram") of $(gib_text "$ram_need") GiB, free disk $(gib_text "$disk") of $(gib_text "$disk_need") GiB. ${3:-}"
    n=$(( n + 1 )); sleep 300
  done
}

AUTH="Route A for microcosm epic #956 acceleration A, staged 2026-09-23 by an Opus 5.5 subagent; builds a local release candidate only; publication is Max's call. Build commit $C."

# The free memory a stage waits for, in bytes (stage_memory.py): for a stage
# that runs a pooled stage, that pool's parent and one worker as the pool
# planner plans them, at most the memory budget; 0 for any other stage.
# Certification is planned at the batch size its build recorded.
stage_memory_bytes() {  # $1 stage
  if [ "$1" = certify ]; then
    "$PY" "$STAGE_MEMORY" --build-worktree "$W" admission "$1" --release-args="$RELEASE_EXTRA_ARGS" \
      --build-record "$REL_OUT/build_record.json"
  else
    "$PY" "$STAGE_MEMORY" --build-worktree "$W" admission "$1" --release-args="$RELEASE_EXTRA_ARGS"
  fi
}

# write_config <name> <disk adm GiB> <wall s> <cpu s> <cwd> <env json> -- argv...
# No memory limit: the supervisor stops the stage at the memory budget, which
# it reads itself. The stage waits for the free memory stage_memory_bytes
# gives, and the planner's refusal stops the run here.
write_config() {
  local name=$1 adm=$2 wall=$3 cpu=$4 cwd=$5 envj=$6 memory; shift 7
  if ! memory=$(stage_memory_bytes "$name" 2>&1) || ! [[ $memory =~ ^[0-9]+$ ]]; then
    fail "$name: cannot tell the free memory it waits for: $memory"
  fi
  "$PY" - "$RUN/$name-config.json" "$cwd" "$C" "$memory" "$adm" "$wall" "$cpu" "$envj" "$AUTH" "$@" <<'EOF'
import json, subprocess, sys
path, cwd, commit, memory, adm, wall, cpu, envj, auth, *argv = sys.argv[1:]
G = 1024 ** 3
head = subprocess.check_output(["git", "-C", cwd, "rev-parse", "HEAD"], text=True).strip()
json.dump({
    "argv": argv,
    "cwd": cwd,
    "env": json.loads(envj),
    "authorization": auth,
    "source_identity": {"worktree": cwd, "head": head, "build_commit": commit},
    "limits": {
        "wall_seconds": int(wall), "cpu_seconds": int(cpu),
        # supervise.py counts only its own directory (child log + JSON) here.
        "output_bytes": 2 * G, "log_bytes": 512 * 1024 * 1024,
        "disk_floor_bytes": 20 * G, "disk_floor_persist_seconds": 180,
        "disk_admission_bytes": int(float(adm) * G),
        "available_ram_admission_bytes": int(memory),
    },
}, open(path, "w"), indent=1)
EOF
  [ -s "$RUN/$name-config.json" ] || fail "could not write $name config"
}

wait_prior_supervisor() {  # $1 name: a killed driver can leave its supervisor running
  while supervisor_running "$1"; do
    log "$1: a supervisor from an earlier driver is still running it; waiting"; sleep 300
  done
}
run_stage() {  # $1 name, $2 accepted return codes, $3 disk hint; its config names what it waits for
  local name=$1 accept=$2 dir=$RUN/$1-sup sp smp rc
  local deadline=$(( $(date +%s) + RESOURCE_WAIT_HOURS * 3600 ))
  wait_prior_supervisor "$name"
  if rc=$(result_accepted "$dir" "$accept"); then
    echo "returncode=$rc $(date '+%F %T')" > "$dir/ACCEPTED"; log "$name finished earlier (rc $rc); accepted"; return 0
  fi
  [ -d "$dir" ] && mv "$dir" "$dir.failed-$(date +%s)"
  while :; do
    wait_resources "$RUN/$name-config.json" "$name" "${3:-}"
    log "$name start"
    "$PY" "$SUP" "$dir" "$RUN/$name-config.json" >>"$LOG" 2>&1 &
    sp=$!
    "$PY" "$SAMPLER" "$dir" "$RUN/$name.series.csv" "$sp" 30 >/dev/null 2>&1 &
    smp=$!
    wait "$sp"
    kill "$smp" 2>/dev/null; wait "$smp" 2>/dev/null
    if grep -q '"status": "REFUSED_ADMISSION"' "$dir/RESULT.json" 2>/dev/null; then
      [ "$(date +%s)" -lt "$deadline" ] || fail "$name refused admission until the deadline: $(tr -d '\n ' < "$dir/ADMISSION.json" | cut -c1-200)"
      log "$name refused admission (a race with another process); retrying in 5 min"
      mv "$dir" "$dir.refused-$(date +%s)"; sleep 300; continue
    fi
    break
  done
  if rc=$(result_accepted "$dir" "$accept"); then
    echo "returncode=$rc $(date '+%F %T')" > "$dir/ACCEPTED"
    log "$name ACCEPTED (rc $rc) $(tr -d '\n ' < "$dir/RESULT.json" | cut -c1-220)"
    return 0
  fi
  fail "$name $(tr -d '\n' < "$dir/RESULT.json" 2>/dev/null | cut -c1-300); log $dir/run.log"
}

PF_ENV='{"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}'
BUILD_ENV='{"PYTHONUNBUFFERED": "1"}'
NOSECRETS=(/usr/bin/env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u HUGGING_FACE_TOKEN_MAX
           -u SLACK_WEBHOOK_POPULACE_US -u SLACK_WEBHOOK_POPULACE_UK POPULACE_RELEASE_ENV=/dev/null HF_HUB_OFFLINE=1)
# The probe reads the written build and stages nothing, so no credential
# reaches it; it runs online, as certification without staging does. So does
# --sample's household sampler, which reads the base H5 SAMPLE_BASE_H5 names.
PROBE_LAUNCHER=(/usr/bin/env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u HUGGING_FACE_TOKEN_MAX
                -u SLACK_WEBHOOK_POPULACE_US -u SLACK_WEBHOOK_POPULACE_UK)
# Certification's post-export checks, the probe's stages. Its QRF tail stage
# is left out: it grades the export at final weights, while the build decides
# that gate at base weights (since 17 Nov 2026), and certification does not
# run it. So is its stored-input stage, which the build ran on the written H5.
PROBE_STAGES=take_up_participation,reform_coverage_smoke,reform_validation,demographics,source_coverage

# --- 2a. The export input-mass reference (microcosm#2088): the national
# line's current build, as the Hub's releases.json names it, or the listed
# build REFERENCE_BUILD names. The build commit's resolver writes its record
# under REFERENCE_DIR once per run, before the base, so a Hub failure stops
# the run in minutes; the preflight, the dry run and the release read that
# record, and the rerun key hashes it. A run that only certifies or probes an
# accepted build resolves none: it compares the record its build read. ---
resolve_export_mass_reference() {
  local recorded build selection
  if [ ! -f "$REFERENCE_DIR/reference.json" ]; then
    if [ "$CERTIFY_ONLY" = 1 ] || { [ "$RELEASE_MUST_MATCH" = 1 ] && release_kept; }; then
      fail "export input-mass reference: $REFERENCE_DIR holds none, so the accepted build's release inputs cannot be compared; the run that built it resolved one there"
    fi
    if [ -n "$REFERENCE_BUILD" ]; then
      log "export input-mass reference: resolving the listed build $REFERENCE_BUILD into $REFERENCE_DIR"
    else
      log "export input-mass reference: resolving the national line's current build into $REFERENCE_DIR"
    fi
    (cd "$W" && "${PROBE_LAUNCHER[@]}" "$PY" -B "$REFERENCE_RESOLVER" --output-dir "$REFERENCE_DIR" \
      ${REFERENCE_BUILD:+--build "$REFERENCE_BUILD"}) >>"$LOG" 2>&1 \
      || fail "export input-mass reference: $REFERENCE_RESOLVER refused or failed (see $LOG)"
  fi
  [ -f "$EXPORT_MASS_REF_RECORD" ] \
    || fail "export input-mass reference: $REFERENCE_DIR holds a resolution record but no $EXPORT_MASS_REF_RECORD"
  EXPORT_MASS_REF_SHA=$(sha_of "$EXPORT_MASS_REF_RECORD") \
    || fail "export input-mass reference: cannot read $EXPORT_MASS_REF_RECORD to hash it"
  recorded=$(reference_record_field input_mass_reference.sha256) \
    || fail "export input-mass reference: $REFERENCE_DIR/reference.json cannot be read"
  build=$(reference_record_field reference.build) \
    || fail "export input-mass reference: $REFERENCE_DIR/reference.json names no build"
  selection=$(reference_record_field reference.selection) \
    || fail "export input-mass reference: $REFERENCE_DIR/reference.json names no selection"
  [ "$EXPORT_MASS_REF_SHA" = "$recorded" ] \
    || fail "export input-mass reference: $EXPORT_MASS_REF_RECORD has sha256 $EXPORT_MASS_REF_SHA, not the $recorded its resolution recorded, so it changed after the run resolved it: restore it, or use a fresh RUN_ROOT"
  # A run keeps the reference it started with: a changed REFERENCE_BUILD
  # needs a fresh RUN_ROOT.
  if [ -n "$REFERENCE_BUILD" ] && [ "$build" != "$REFERENCE_BUILD" ]; then
    fail "export input-mass reference: REFERENCE_BUILD is $REFERENCE_BUILD, but the run resolved $build ($selection); a run keeps its reference: use a fresh RUN_ROOT, or set REFERENCE_BUILD=$build"
  elif [ -z "$REFERENCE_BUILD" ] && [ "$selection" = pinned ]; then
    fail "export input-mass reference: the run resolved the pinned build $build, and REFERENCE_BUILD is unset; a run keeps its reference: set REFERENCE_BUILD=$build, or use a fresh RUN_ROOT"
  fi
  log "export input-mass reference: $build ($selection); record $EXPORT_MASS_REF_RECORD sha256 $EXPORT_MASS_REF_SHA"
}
resolve_export_mass_reference

# --rebuild: the accepted dense and sparse builds, the probe and the target
# frames the sparse releases linked are set aside, and stay on disk, the
# builds under their build IDs, so this run builds both releases
# again on the accepted base, under new build IDs: after a build whose gates
# failed, or with changed release settings. Each dry run's settings key
# decides whether that dry run runs again. A change to the base's inputs
# needs a fresh RUN_ROOT. A certified build is never set aside (review of
# #1681).
if [ "$REBUILD" = 1 ]; then
  [ ! -f "$RUN/certify-sup/ACCEPTED" ] \
    || fail "--rebuild: the build at ${C:0:12} is certified; build again under a fresh RUN_ROOT"
  aside=set-aside-$(date +%s)
  set_aside=
  for stage in release sparse-release probe-sample probe; do
    wait_prior_supervisor "$stage"
    if [ -e "$RUN/$stage-sup" ]; then
      mv "$RUN/$stage-sup" "$RUN/$stage-sup.$aside"; set_aside="$set_aside $stage-sup"
    fi
  done
  if [ -e "$RUN/probe" ]; then mv "$RUN/probe" "$RUN/probe.$aside"; set_aside="$set_aside probe"; fi
  if [ -e "$RUN_ROOT/ROUTE_A_BUILT.json" ]; then
    mv "$RUN_ROOT/ROUTE_A_BUILT.json" "$RUN/ROUTE_A_BUILT.json.$aside"; set_aside="$set_aside ROUTE_A_BUILT.json"
  fi
  # The target frame in a sparse checkpoint root is the one the earlier
  # dense release compiled, linked there; set aside, the sparse release links
  # the one the dense release compiles or keeps now.
  for sparse_frame in "$RUN"/sparse-*-checkpoints/target_frame_checkpoint.h5; do
    if [ -e "$sparse_frame" ]; then
      mv "$sparse_frame" "$sparse_frame.$aside" \
        || fail "--rebuild: could not set aside $sparse_frame, the earlier dense release's target frame; set aside so far:${set_aside:- nothing}"
      set_aside="$set_aside ${sparse_frame#"$RUN"/}"
    fi
  done
  log "--rebuild: set aside${set_aside:- nothing} (.$aside); the releases build again"
fi

# --- 3. Prefetch the donors the release tool fetches itself when no flag names
# them (build_us_fiscal_refresh_release.py :9444, :10393, :10401, :10595,
# :10708, :10749 on origin/main), so a network failure surfaces in minutes,
# not hours into the release. Each fetch helper verifies its pinned digest per
# its module docstring; results land in ~/.cache/microcosm. ---
if ! stage_done prefetch; then
  write_config prefetch 26 10800 20000 "$W" "$BUILD_ENV" -- "$PY" -B -c '
import json
from microcosm.build.us_runtime import (
    fetch_asec_2023_weeks_unemployed_source, fetch_org_2024_donor,
    fetch_scf_2022_full_extract, fetch_scf_2022_summary_extract,
    fetch_sipp_2023_financial_asset_donor, fetch_sipp_2023_tip_donor)
paths = {}
for fn in (fetch_asec_2023_weeks_unemployed_source, fetch_scf_2022_summary_extract,
           fetch_sipp_2023_financial_asset_donor, fetch_scf_2022_full_extract,
           fetch_sipp_2023_tip_donor, fetch_org_2024_donor):
    paths[fn.__name__] = str(fn())
    print(fn.__name__, paths[fn.__name__], flush=True)
print(json.dumps(paths, indent=1))
'
  # Non-fatal here. The base reads only the LKWEEKS archive and the full SCF
  # extract (for retirement accounts), and it fetches both itself. The release
  # stage below requires every one of these, so it retries the prefetch.
  if ! ( run_stage prefetch 0 ); then
    rm -f "$RUN_ROOT/ROUTE_A_FAILED"
    log "prefetch failed (see $RUN/prefetch-sup/run.log); the base proceeds and the release retries the prefetch"
  fi
fi

# --- 4. Base stage from raw sources (main + #959). Measured 2026-09-16 under
# policyengine-us 1.819.0: 2,787.90 s wall, 6,238 CPU-s, 72.47 GB (67.5 GiB)
# peak, 44 GB of frame checkpoints + a 2.35 GB H5; under contention 5,058 s,
# 8,560 CPU-s, 65.10 GB. Not re-measured on policyengine-us 2.2.1. ---
# The base also reads the LKWEEKS sidecar, the income-2022 Census archive
# asecpub23csv.zip, in every mode; it is not a pooled year. The driver passes
# no --asec-2023-weeks-unemployed-source: the base fetches the archive into
# ~/.cache/microcosm/cps/asec_2023/ (the prefetch above warms it) and checks
# its pin, and the Modal registrations seed the same cache, so a local base and
# a Modal base of the same LOCATION_RULE lock the same run config
# (us-puf-support-base-block-v1 builds a block_v1 base on Modal).
BASE_CKPT=$RUN/base-checkpoints
BASE_OUT=$RUN/base-out
BASE_H5=$BASE_OUT/base_populace_us_2024_puf_support.h5
if [ -n "${BASE_FROM_RUN:-}" ]; then
  # No base stage: the release builds on BASE_FROM_RUN's accepted base, which
  # must still hash to the digest that run recorded (checked below).
  [ "$(cd "$BASE_FROM_RUN" && pwd -P)" != "$(cd "$RUN" && pwd -P)" ] \
    || fail "BASE_FROM_RUN is this run's own directory ($RUN): unset it to build the base here"
  BASE_H5=$BASE_FROM_RUN/base-out/base_populace_us_2024_puf_support.h5
  log "base: none built; the release builds on the accepted base of $BASE_FROM_RUN"
elif [ "$MODE" = sample ] && [ -n "${SAMPLE_DRAWN_RECEIPT:-}" ]; then
  # --- 4s, on a drawn sample. --sample with SAMPLE_DRAWN_RECEIPT: no base
  # stage and no sampler. The release reads the sample another run drew, once
  # its receipt matches SAMPLE_BASE_SHA, SAMPLE_FRACTION, SAMPLE_SEED and
  # SAMPLE_DRAWN_SHA and its H5, beside the receipt, hashes to
  # SAMPLE_DRAWN_SHA. A run folder that drew a sample of its own keeps it. ---
  SAMPLE_DIR=$RUN/sample
  wait_prior_supervisor sample
  if stage_done sample || result_accepted "$RUN/sample-sup" 0 >/dev/null || [ -e "$SAMPLE_DIR" ]; then
    fail "this run drew its own sample in $SAMPLE_DIR, so it cannot build on the one SAMPLE_DRAWN_RECEIPT names: move $RUN aside, or unset SAMPLE_DRAWN_RECEIPT and SAMPLE_DRAWN_SHA"
  fi
  drawn=$("$PY" - "$SAMPLE_DRAWN_RECEIPT" "$SAMPLE_BASE_SHA" "$SAMPLE_FRACTION" \
    "$SAMPLE_SEED" "$SAMPLE_DRAWN_SHA" 2>&1 <<'EOF'
import json, sys
from pathlib import Path
receipt_path, base_sha, fraction, seed, drawn_sha = sys.argv[1:]
try:
    receipt = json.loads(Path(receipt_path).read_text())
except (OSError, ValueError) as error:
    sys.exit(f"cannot read the drawn sample's receipt {receipt_path}: {error}")
if not isinstance(receipt, dict) or receipt.get("kind") != "us_base_source_household_sample":
    sys.exit(f"{receipt_path} is not a receipt of tools/sample_us_base_households.py")
def field(section, key):
    value = receipt.get(section)
    return value.get(key) if isinstance(value, dict) else None
problems = []
if field("source", "sha256") != base_sha:
    problems.append(f"it was drawn from a base H5 with sha256 {field('source', 'sha256')}, not SAMPLE_BASE_SHA {base_sha}")
if field("design", "fraction") != float(fraction):
    problems.append(f"it drew a fraction of {field('design', 'fraction')}, not SAMPLE_FRACTION {fraction}")
if field("design", "seed") != int(seed):
    problems.append(f"it was drawn with seed {field('design', 'seed')}, not SAMPLE_SEED {seed}")
if field("output", "sha256") != drawn_sha:
    problems.append(f"its sampled H5 has sha256 {field('output', 'sha256')}, not SAMPLE_DRAWN_SHA {drawn_sha}")
if not field("output", "path"):
    problems.append("it names no sampled H5")
if problems:
    sys.exit(f"the drawn sample's receipt {receipt_path} does not match: " + "; ".join(problems))
print(Path(receipt_path).parent / Path(field("output", "path")).name)
EOF
  ) || fail "$drawn"
  BASE_H5=$drawn
  drawn_sha=$(sha_of "$BASE_H5") || fail "could not read the drawn sample $BASE_H5 to hash it"
  [ "$drawn_sha" = "$SAMPLE_DRAWN_SHA" ] \
    || fail "the drawn sample $BASE_H5 has sha256 $drawn_sha, not SAMPLE_DRAWN_SHA $SAMPLE_DRAWN_SHA"
  # Recorded here, so the base hashing below reads this sample's digest.
  echo "$drawn_sha  $BASE_H5" > "$RUN/base.sha256"
  SAMPLE_RECEIPT=$SAMPLE_DRAWN_RECEIPT
  log "sample: none drawn; the release reads the sample drawn by another run, $BASE_H5 (receipt $SAMPLE_RECEIPT)"
elif [ "$MODE" = sample ]; then
  # --- 4s. --sample: no base stage. The household sampler draws whole source
  # households from SAMPLE_BASE_H5 (hashed with the inputs above) into
  # SAMPLE_DIR, beside the receipt the release reads, and the release reads
  # the sample as its base. A sample already drawn, whether a driver accepted
  # it or a supervisor an earlier, stopped driver left finished it (which
  # run_stage accepts), is kept only for the sampler command and the base
  # sha256 it was drawn with. A fresh draw moves an earlier attempt's files
  # aside first. ---
  SAMPLE_DIR=$RUN/sample
  SAMPLE_RECEIPT=$SAMPLE_DIR/sample_receipt.json
  BASE_H5=$SAMPLE_DIR/${SAMPLE_BASE_H5##*/}
  sample_command
  wait_prior_supervisor sample
  if stage_done sample || result_accepted "$RUN/sample-sup" 0 >/dev/null; then
    stage_ran sample "${SAMPLE_ARGV[@]}" \
      || fail "the sample in $SAMPLE_DIR was drawn with other settings than route_a.env gives now (its command is in $RUN/sample-sup/COMMAND.json): move $RUN aside to sample again with these, or restore them"
    drawn_from=$(cat "$RUN/sample-base.sha256" 2>/dev/null)
    [ "$drawn_from" = "$SAMPLE_BASE_SHA" ] \
      || fail "the sample in $SAMPLE_DIR was drawn from a base H5 with sha256 ${drawn_from:-unrecorded}, not SAMPLE_BASE_SHA $SAMPLE_BASE_SHA: move $RUN aside to sample again, or restore it"
  elif [ -e "$SAMPLE_DIR" ]; then
    mv "$SAMPLE_DIR" "$SAMPLE_DIR.failed-$(date +%s)"
  fi
  if ! stage_done sample; then
    # Recorded before the draw, so a driver stopped during it leaves the
    # digest of the base its supervisor is sampling.
    result_accepted "$RUN/sample-sup" 0 >/dev/null || echo "$SAMPLE_BASE_SHA" > "$RUN/sample-base.sha256"
    write_config sample 10 7200 14400 "$W" "$BUILD_ENV" -- "${SAMPLE_ARGV[@]}"
    run_stage sample 0
  fi
  [ -f "$SAMPLE_RECEIPT" ] || fail "sample stage accepted but $SAMPLE_RECEIPT is missing"
elif ! stage_done base; then
  mkdir -p "$BASE_CKPT"
  have_ckpt=$(( $(du -sk "$BASE_CKPT" | cut -f1) / 1048576 ))
  base_disk=$(( 20 + 50 - have_ckpt )); [ $base_disk -lt 26 ] && base_disk=26
  base_location_args
  write_config base "$base_disk" 21600 64800 "$W" "$BUILD_ENV" -- "$PY" -B tools/build_us_puf_support_base.py \
    --stage all --checkpoint-dir "$BASE_CKPT" \
    --asec-h5 "2025=$STORAGE/census_cps_2025.h5" --asec-h5 "2024=$STORAGE/census_cps_2024.h5" --asec-h5 "2023=$STORAGE/census_cps_2023.h5" \
    --asec-h5-sha256 "2025=$ASEC_2025_SHA" --asec-h5-sha256 "2024=$ASEC_2024_SHA" --asec-h5-sha256 "2023=$ASEC_2023_SHA" \
    --puf-h5 "$STORAGE/puf_2024.h5" --puf-source-year-csv "$STORAGE/puf_2015.csv" --acs-h5 "$STORAGE/acs_2022.h5" \
    --asec-education-source "2023=$EDU/asecpub24csv.zip" --asec-education-source "2024=$EDU/asecpub25csv.zip" \
    --asec-education-source "2025=$EDU/asecpub26csv.zip" \
    --target-year 2024 --seed 0 --n-estimators 32 \
    "${BASE_LOCATION_ARGS[@]}" ${PUF_GAINS_LEVEL:+--puf-gains-level "$PUF_GAINS_LEVEL"} \
    ${BASE_CHECKS_ARGS[@]+"${BASE_CHECKS_ARGS[@]}"} \
    --out "$BASE_OUT"
  run_stage base 0
fi
if [ -z "${BASE_FROM_RUN:-}" ] && [ "$MODE" != sample ]; then refuse_other_gains_level; fi
[ -f "$BASE_H5" ] || fail "base stage accepted but $BASE_H5 is missing"
if [ -n "${BASE_FROM_RUN:-}" ]; then
  # Another run's base is hashed on every start. This run records its digest
  # once and never rewrites it: a base replaced since is refused, and the
  # record still names the one this run's accepted stages read.
  BASE_NOW=$(sha_of "$BASE_H5") || fail "could not read $BASE_H5 to hash it"
  FROM_BASE_SHA=$(cut -c1-64 "$BASE_FROM_RUN/base.sha256")
  [ "$BASE_NOW" = "$FROM_BASE_SHA" ] \
    || fail "$BASE_H5 hashes to $BASE_NOW, not the $FROM_BASE_SHA that $BASE_FROM_RUN/base.sha256 recorded"
  [ -f "$RUN/base.sha256" ] || echo "$BASE_NOW  $BASE_H5" > "$RUN/base.sha256"
elif [ ! -f "$RUN/base.sha256" ] || [ "$BASE_H5" -nt "$RUN/base.sha256" ]; then
  BASE_SHA=$(sha_of "$BASE_H5") || fail "could not read $BASE_H5 to hash it"
  echo "$BASE_SHA  $BASE_H5" > "$RUN/base.sha256"
fi
BASE_SHA=$(cut -c1-64 "$RUN/base.sha256")
[[ $BASE_SHA =~ ^[0-9a-f]{64}$ ]] || fail "$RUN/base.sha256 holds no sha256; delete it and rerun"
if [ -n "${BASE_FROM_RUN:-}" ] && [ "$BASE_NOW" != "$BASE_SHA" ]; then
  fail "$RUN started on a base with sha256 $BASE_SHA, and $BASE_H5 hashes to $BASE_NOW: build on this base in another run root (RUN_ROOT), or restore the earlier one"
fi
log "base H5 $BASE_H5 sha256 $BASE_SHA ($(file_bytes "$BASE_H5") bytes)"
# A run on another run's base built none, so it has no base checkpoints to prune.
if [ -z "${BASE_FROM_RUN:-}" ] && [ "$PRUNE_BASE_CHECKPOINTS" = 1 ] && ls "$BASE_CKPT"/*.frame.h5 >/dev/null 2>&1; then
  log "PRUNE_BASE_CHECKPOINTS=1: removing base frame checkpoints ($(du -sh "$BASE_CKPT" | cut -f1)) after the base H5 was hashed"
  rm -f "$BASE_CKPT"/*.frame.h5
fi

# --- 5. Release-gate preflight on the fresh base (32.58 s / 9.76 GB on 09-16).
# Needs the new-lineage mode: on origin/main --selection-source-manifest is
# required (tools/preflight_us_release_gates.py:273-277). This preflight and
# the one in section 7 accept exit 0 (clean) and 2 (AT-RISK only). At
# ROUTE_A_CHECKS=report they run with --checks report and also accept 1 (a
# failure, which their report still records), and at skip neither runs. ---
PF_BLOCKED=0
PF_COMMON=(--base-h5 "$BASE_H5" --ledger-facts "$FEED" --ledger-facts-sha256 "$FEED_SHA")
# The preflight runs offline, so it reads the run's resolved copy.
[ -f "$EXPORT_MASS_REF_RECORD" ] && PF_COMMON+=(--export-input-mass-reference-record "$EXPORT_MASS_REF_RECORD")
PF_ACCEPT="0 2"
if [ "$ROUTE_A_CHECKS" = report ]; then
  PF_COMMON+=(--checks report)
  PF_ACCEPT="0 1 2"
fi
if [ "$MODE" = sample ]; then
  log "preflight-base: not run (--sample runs no release-gate preflight; the dry run below checks the release's gates on the sample)"
elif [ "$ROUTE_A_CHECKS" = skip ]; then
  log "preflight-base: not run (ROUTE_A_CHECKS=skip)"
elif [ -z "$PREFLIGHT_NEW_LINEAGE_ARGS" ]; then
  PF_BLOCKED=1
  log "preflight-base BLOCKED: PREFLIGHT_NEW_LINEAGE_ARGS is empty (new-lineage preflight PR not landed); the release still runs"
  echo "BLOCKED $(date '+%F %T'): no new-lineage preflight mode" > "$RUN/preflight-base.BLOCKED"
else
  # shellcheck disable=SC2206
  PF_MODE=($PREFLIGHT_NEW_LINEAGE_ARGS)
  if ! stage_done preflight-base; then
    write_config preflight-base 22 3600 7200 "$PW" "$PF_ENV" -- "${NOSECRETS[@]}" "$PW/.venv/bin/python" -B \
      tools/preflight_us_release_gates.py "${PF_COMMON[@]}" "${PF_MODE[@]}" --json-out "$RUN/preflight-base.json"
    run_stage preflight-base "$PF_ACCEPT"
  fi
  log "preflight-base: $(cat "$RUN/preflight-base-sup/ACCEPTED") (0 clean, 2 AT-RISK only, 1 FAIL); report $RUN/preflight-base.json"
fi

# --- 6. Release tool, --base-h5 arm, committed feed, no
# selection source. Unmeasured at this size: without a selection the tool
# materializes PolicyEngine over the whole ~353k-household base
# (build_us_fiscal_refresh_release.py:9500-9506 on origin/main); July's 57k
# household run took 2 h 42 min at 85 GB. The supervisor stops it at the
# memory budget, as every stage; its wall limit is RELEASE_WALL_SECONDS. ---
refuse_bad_release_args
stage_done prefetch || run_stage prefetch 0
REL_CKPT=$RUN/release-checkpoints
# A release can run for days, so with RELEASE_MUST_MATCH=1 one that still runs
# is compared before the wait, once its supervisor has recorded its command.
if [ "$RELEASE_MUST_MATCH" = 1 ] && supervisor_running release \
    && RID=$(accepted_release_id 2>/dev/null); then
  REL_OUT=$RUN/release-out/$RID
  refuse_other_release
fi
wait_prior_supervisor release
RELEASE_PENDING=0
if ! release_accepted; then
  RELEASE_PENDING=1
  RID=$(new_release_id)
  REL_OUT=$RUN/release-out/$RID
  release_command
  write_config release 45 "${RELEASE_WALL_SECONDS:-345600}" 2000000 "$W" "$BUILD_ENV" -- "${RELEASE_ARGV[@]}"
  INPUTS_KEY=$(release_inputs_key) || fail "cannot digest the release's inputs"
  echo "$INPUTS_KEY" > "$RUN/release-inputs.key" || fail "could not record the release inputs"
fi
# A release on BASE_FROM_RUN's base starts from the target frame that run's
# release compiled and saved, and the sparse release from the one the dense
# release did. The frame's identity is the base H5, the staged frame, the
# engine version, the feed and the SSI inputs, never the commit or the
# release's arm, so a release reuses it only when they all match, and
# otherwise compiles its targets again and writes its own. The file is linked
# (or copied across filesystems) into the release's checkpoint root, so a new
# frame replaces only that link and the other release's file stays.
link_target_frame() {  # $1 = the frame, $2 = the checkpoint root, $3 = the release, for the log; 1 when there is no frame
  [ -f "$1" ] || return 1
  mkdir -p "$2" || fail "could not create the checkpoint root $2"
  if ln "$1" "$2/target_frame_checkpoint.h5" 2>/dev/null; then
    log "$3 checkpoint: linked the target frame $1"
  else
    cp "$1" "$2/target_frame_checkpoint.h5.tmp" \
      || fail "could not copy the target frame $1 into $2"
    mv "$2/target_frame_checkpoint.h5.tmp" "$2/target_frame_checkpoint.h5" \
      || fail "could not copy the target frame $1 into $2"
    log "$3 checkpoint: copied the target frame $1"
  fi
}
if [ "$RELEASE_PENDING" = 1 ] && [ -n "${BASE_FROM_RUN:-}" ] && [ ! -e "$REL_CKPT/target_frame_checkpoint.h5" ]; then
  FROM_FRAME=$BASE_FROM_RUN/release-checkpoints/target_frame_checkpoint.h5
  link_target_frame "$FROM_FRAME" "$REL_CKPT" release \
    || log "release checkpoint: $BASE_FROM_RUN left no target frame ($FROM_FRAME); the release compiles its targets"
fi
# --- 6a. The release's gates, dry-run on this base before the release starts
# (ROUTE_A_DRY_RUN=1; ruled for the next national build on 17 Nov 2026): its
# base load, input stages and pre-solve gates, then every data-dependent
# register at base weights, in about 35 minutes where the release takes
# hours. 0 (clean) and 2 (AT-RISK only) let the release start; 1, a certain
# failure, stops the run (stop point S1). A dry run holds for the release
# settings it checked: a restart with other settings dry-runs them again. It
# runs only when ROUTE_A_CHECKS is enforce. ---
if [ "$RELEASE_PENDING" = 1 ] && [ "$ROUTE_A_DRY_RUN" = 1 ] && [ "$ROUTE_A_CHECKS" = enforce ]; then
  wait_prior_supervisor release-dry-run
  DRY_KEY=$(release_settings_key "$RID" "${RELEASE_ARGV[@]}" "inputs=$INPUTS_KEY") || fail "cannot digest the release settings"
  # A dry run counts only for the settings it checked, whether a driver
  # accepted it or the supervisor of an earlier, stopped driver finished it
  # (which run_stage accepts). Its key is recorded as it starts, so either
  # carries the key of the settings it checked.
  if { stage_done release-dry-run || result_accepted "$RUN/release-dry-run-sup" "0 2" >/dev/null; } \
      && [ "$(cat "$RUN/release-dry-run.key" 2>/dev/null)" != "$DRY_KEY" ]; then
    mv "$RUN/release-dry-run-sup" "$RUN/release-dry-run-sup.stale-$(date +%s)"
    log "release-dry-run: the release settings changed since it ran; dry-running them again"
  fi
  if ! stage_done release-dry-run; then
    dry_run_command
    write_config release-dry-run 22 14400 50000 "$W" "$BUILD_ENV" -- "${DRY_RUN_ARGV[@]}"
    result_accepted "$RUN/release-dry-run-sup" "0 2" >/dev/null || echo "$DRY_KEY" > "$RUN/release-dry-run.key"
    ( run_stage release-dry-run "0 2" ) \
      || fail "the release-gate dry run found a certain failure or did not finish (stop point S1): read $RUN/release-dry-run.json and $RUN/release-dry-run-sup/run.log. Once that is decided, ROUTE_A_DRY_RUN=0 builds without it"
  fi
  log "release-dry-run: $(cat "$RUN/release-dry-run-sup/ACCEPTED") (0 clean, 2 AT-RISK only); report $RUN/release-dry-run.json"
fi
if [ "$STOP_BEFORE_RELEASE" = 1 ] && ! stage_done release; then
  if [ "$ROUTE_A_CHECKS" != enforce ]; then
    log "STOP_BEFORE_RELEASE=1: stopped before the release, with no dry run of its checks (ROUTE_A_CHECKS=$ROUTE_A_CHECKS); rerun with STOP_BEFORE_RELEASE=0 to build"
  elif [ "$ROUTE_A_DRY_RUN" = 1 ]; then
    log "STOP_BEFORE_RELEASE=1: stopped before the release, after its gates' dry run ($RUN/release-dry-run.json); rerun with STOP_BEFORE_RELEASE=0 to build"
  else
    log "STOP_BEFORE_RELEASE=1: stopped before the release. Dry-run it from $W with: $PY -B tools/dry_run_us_release_gates.py --release-config $RUN/release-config.json --json-out $RUN/release-dry-run.json ; then rerun with STOP_BEFORE_RELEASE=0"
  fi
  echo "STOPPED $(date '+%F %T'): STOP_BEFORE_RELEASE=1; release config $RUN/release-config.json" > "$RUN/release.STOPPED"
  exit 0
fi
rm -f "$RUN/release.STOPPED"
if ! stage_done release; then
  # What checked these release settings, recorded as the release starts, so
  # the hand-over describes the build, not a later rerun. A release that the
  # supervisor of an earlier, stopped driver finished keeps that driver's.
  if [ "$RELEASE_PENDING" = 1 ]; then
    if [ "$ROUTE_A_CHECKS" != enforce ]; then
      echo "not run (ROUTE_A_CHECKS=$ROUTE_A_CHECKS)" > "$RUN/release-dry-run.result"
    elif [ "$ROUTE_A_DRY_RUN" = 1 ]; then
      cat "$RUN/release-dry-run-sup/ACCEPTED" > "$RUN/release-dry-run.result" 2>/dev/null \
        || echo "not run" > "$RUN/release-dry-run.result"
    else
      echo "not run (ROUTE_A_DRY_RUN=0)" > "$RUN/release-dry-run.result"
    fi
  fi
  run_stage release "0 $BUILT_FAILED_GATES_RC" "Set PRUNE_BASE_CHECKPOINTS=1 in route_a.env to reclaim the base's frame checkpoints."
fi
STARTED_RID=${RID-}
RID=$(accepted_release_id) || fail "cannot read the release id from release-sup/COMMAND.json"
REL_OUT=$RUN/release-out/$RID
# A release that an earlier start left running is waited for before this run
# prepares one of its own. If its supervisor was not found (one folder mounted
# under two names, no pgrep), it can end in the meantime, and run_stage keeps
# it. This run has then replaced its inputs' key, so nothing can compare it.
if [ "$RELEASE_MUST_MATCH" = 1 ] && [ "$RELEASE_PENDING" = 1 ] && [ "$RID" != "$STARTED_RID" ]; then
  rm -f "$RUN/release-inputs.key"
  fail "build $RID was not started by this run and ended while it prepared its own, so its inputs cannot be compared: build in another run root (RUN_ROOT)"
fi
# A rerun to build keeps an accepted build only for the settings and inputs it
# was built with. So does a run that certifies with RELEASE_MUST_MATCH=1, before
# it certifies.
if { [ "$MODE" = run ] || [ "$MODE" = sample ]; } && [ "$RELEASE_PENDING" = 0 ] \
    && { [ "$ROUTE_A_CERTIFY" != 1 ] || [ "$RELEASE_MUST_MATCH" = 1 ]; }; then
  refuse_other_release
fi
# The release tool builds and stops: its build record is what certification
# reads (microcosm#1585 item 11, PR 4a). A build has no tier, so it writes its
# own files to $REL_OUT/build; certification places them in the release
# directory of the tier it chooses, the national release's or the evidence
# release's, and $RID is the build ID (microcosm#1570).
[ -f "$REL_OUT/build_record.json" ] || fail "release accepted but $REL_OUT/build_record.json is missing"
REL_RC=$(sed -n 's/^returncode=\(-\{0,1\}[0-9]*\) .*/\1/p' "$RUN/release-sup/ACCEPTED")
BUILD_FAILED_GATES=0
[ "$REL_RC" = "$BUILT_FAILED_GATES_RC" ] && BUILD_FAILED_GATES=1

# --- 6s. --sample stops here, at the build record. A sample build is a
# diagnostic: it is never probed or certified (certification refuses a build
# whose record names a sample), so nothing can publish it. ROUTE_A_SAMPLED.json
# names the sampled base, the sample and the build. ---
if [ "$MODE" = sample ]; then
  # The dry run that checked the build, as recorded when its release started.
  SAMPLE_DRY_RUN=$(cat "$RUN/release-dry-run.result" 2>/dev/null || echo "not recorded")
  "$PY" - "$RUN_ROOT/ROUTE_A_SAMPLED.json" "$C" "$PEUS" "$SAMPLE_BASE_H5" "$SAMPLE_BASE_SHA" \
    "$SAMPLE_FRACTION" "$SAMPLE_SEED" "$BASE_H5" "$BASE_SHA" "$SAMPLE_RECEIPT" "$RID" "$REL_OUT" \
    "$BUILD_FAILED_GATES" "$SAMPLE_DRY_RUN" \
    "${SAMPLE_DRAWN_RECEIPT:-}" <<'EOF' || fail "could not write $RUN_ROOT/ROUTE_A_SAMPLED.json"
import hashlib, json, sys
from pathlib import Path
(out, commit, peus, base_h5, base_sha, fraction, seed, sample_h5, sample_sha, receipt,
 rid, rel_out, failed, dry, drawn_receipt) = sys.argv[1:]
json.dump({
    "state": "sampled",
    "certified": False,
    "published": False,
    "staging": False,
    "build_commit": commit,
    "policyengine_us": peus,
    "sampled_base_h5": base_h5,
    "sampled_base_sha256": base_sha,
    "sample_fraction": float(fraction),
    "sample_seed": int(seed),
    "sample_h5": sample_h5,
    "sample_sha256": sample_sha,
    "sample_receipt": receipt,
    "sample_receipt_sha256": hashlib.sha256(Path(receipt).read_bytes()).hexdigest(),
    # False when the run built on a sample another run drew (SAMPLE_DRAWN_RECEIPT).
    "sample_drawn_by_this_run": not drawn_receipt,
    "release_id": rid,
    "build_dir": rel_out,
    "build_record": rel_out + "/build_record.json",
    "release_gates_failed": failed == "1",
    "release_dry_run": dry,
    "next": (
        "A sample build is a diagnostic: certification refuses it, so it is "
        "never published. Its build record and files are in build_dir. Compare "
        "it with another commit's build on the same sample; to sample or build "
        "again with other settings, move this run's directory aside."
    ),
}, open(out, "w"), indent=1)
EOF
  if [ "$BUILD_FAILED_GATES" = 1 ]; then
    log "ROUTE A SAMPLED, RELEASE GATES FAILED: build $RID at $REL_OUT on the sample $BASE_H5 (exit $REL_RC); its build record lists the failures; nothing published"
    exit 3
  fi
  log "ROUTE A SAMPLED: build $RID at $REL_OUT on the sample $BASE_H5; nothing published"
  exit 0
fi

# --- 6c. The sparse national build (tracker task 3.1 · 5): the release
# tool's L0 and refit arm selects SPARSE_HOUSEHOLDS households on the dense
# build's base, from the target frame the dense release compiled, with the
# dense release's command otherwise (release_command sparse), into a build of
# its own under $RUN/sparse-<households>-out. It has a dry run of its own, and
# it runs whether or not the dense build passed its release gates. From here
# on RID, REL_OUT and REL_DIR name the sparse build, which the probe,
# certification, the preflights and the hand-offs read; the dense build is
# the run's household file, named beside it and never certified. ---
DENSE_RID=$RID
DENSE_REL_OUT=$REL_OUT
DENSE_REL_CKPT=$REL_CKPT
DENSE_REL_RC=$REL_RC
DENSE_BUILD_FAILED_GATES=$BUILD_FAILED_GATES
# What checked the dense release's settings as it started, as the sample
# hand-over reports it; a dry run left on disk only when nothing was recorded.
DENSE_DRY_RUN=$(cat "$RUN/release-dry-run.result" 2>/dev/null || dry_run_outcome release-dry-run)
# 0 when the sparse release was built from this dense build with these
# sparse settings, as the driver recorded when it started it.
sparse_release_built_from_these() {
  grep -qxF "dense_build=$DENSE_RID" "$RUN/sparse-release.settings" 2>/dev/null \
    && grep -qxF "sparse_settings=$(sparse_settings)" "$RUN/sparse-release.settings" 2>/dev/null
}
# The sparse settings identify the dense build and three options, but do
# not attest the command or the inputs read by the sparse release.
refuse_other_sparse_release() {
  refuse_other_release sparse "$1"
  sparse_release_built_from_these \
    || fail "sparse build $1 has missing or different settings in $RUN/sparse-release.settings, or used another dense build"
}
if [ "$MODE" != probe ]; then
  if [ "$RELEASE_MUST_MATCH" = 1 ] && supervisor_running sparse-release \
      && SPARSE_RID=$(accepted_release_id sparse-release 2>/dev/null); then
    refuse_other_sparse_release "$SPARSE_RID"
  fi
  wait_prior_supervisor sparse-release
  SPARSE_PENDING=1
  SPARSE_STALE=0
  if stage_kept sparse-release "0 $BUILT_FAILED_GATES_RC"; then
    if [ "$RELEASE_MUST_MATCH" = 1 ]; then
      SPARSE_RID=$(accepted_release_id sparse-release) || fail "cannot read the sparse build's id from sparse-release-sup/COMMAND.json"
      refuse_other_sparse_release "$SPARSE_RID"
      SPARSE_PENDING=0
    elif sparse_release_built_from_these; then
      SPARSE_PENDING=0
      [ "$ROUTE_A_CERTIFY" != 1 ] || log "release settings: an accepted build that this run keeps is certified without comparing RELEASE_EXTRA_ARGS or the inputs with this run's; RELEASE_MUST_MATCH=1 compares both first"
    else
      SPARSE_STALE=1
    fi
  fi
  if [ "$SPARSE_PENDING" = 1 ]; then
    # The sparse release takes the dense build's settings and inputs, so the
    # settings and inputs given now must be the ones the dense build was made
    # with, whether this run built it or an earlier one did.
    release_command dense
    release_ran release "${RELEASE_ARGV[@]}" \
      || fail "the dense build $DENSE_RID was accepted with other release settings than route_a.env gives now (its command is in $RUN/release-sup/COMMAND.json), and the sparse release takes the dense build's: restore them, or rerun with --rebuild to build both again with these"
    if [ "$CERTIFY_ONLY" = 1 ]; then
      verify_inputs
      [ ${#INPUT_PROBLEMS[@]} = 0 ] || { report_resolution "$C"; fail "the sparse release reads the release inputs, and they have problems (see above)"; }
    fi
    INPUTS_KEY=$(release_inputs_key) || fail "cannot digest the release's inputs"
    if [ -f "$RUN/release-inputs.key" ] && [ "$INPUTS_KEY" != "$(cat "$RUN/release-inputs.key")" ]; then
      fail "the dense build $DENSE_RID was built from other release inputs than the sparse release would read now: the base H5, a pinned release input or the export input-mass reference changed in place since: restore them, or rerun with --rebuild"
    fi
    if [ -n "$SPARSE_TARGET_LOSS_MULTIPLIERS" ]; then
      SPARSE_CHECKED=$(check_sparse_target_loss_multipliers "$DENSE_REL_OUT" "$SPARSE_TARGET_LOSS_MULTIPLIERS" 2>&1) \
        || fail "$SPARSE_CHECKED"
      SPARSE_CHECKED=$(printf '%s\n' "$SPARSE_CHECKED" | sed -n 2p)
      log "SPARSE_TARGET_LOSS_MULTIPLIERS: names checked against ${SPARSE_CHECKED:-nothing: the dense build has no calibration diagnostics rows}"
    fi
    RID=$(new_release_id)
    REL_OUT=$RUN/sparse-$SPARSE_HOUSEHOLDS-out/$RID
    REL_CKPT=$RUN/sparse-$SPARSE_HOUSEHOLDS-checkpoints
    release_command sparse
    write_config sparse-release 45 "${RELEASE_WALL_SECONDS:-345600}" 2000000 "$W" "$BUILD_ENV" -- "${RELEASE_ARGV[@]}"
    if [ ! -e "$REL_CKPT/target_frame_checkpoint.h5" ]; then
      link_target_frame "$DENSE_REL_CKPT/target_frame_checkpoint.h5" "$REL_CKPT" "sparse release" \
        || log "sparse release checkpoint: the dense release left no target frame ($DENSE_REL_CKPT/target_frame_checkpoint.h5); the sparse release compiles its targets"
    fi
    # The sparse release's gates, dry-run as the dense release's are (6a),
    # and kept only for the settings they checked.
    if [ "$ROUTE_A_DRY_RUN" = 1 ] && [ "$ROUTE_A_CHECKS" = enforce ]; then
      wait_prior_supervisor sparse-release-dry-run
      SPARSE_DRY_KEY=$(release_settings_key "$RID" "${RELEASE_ARGV[@]}" "inputs=$INPUTS_KEY") \
        || fail "cannot digest the sparse release settings"
      if { stage_done sparse-release-dry-run || result_accepted "$RUN/sparse-release-dry-run-sup" "0 2" >/dev/null; } \
          && [ "$(cat "$RUN/sparse-release-dry-run.key" 2>/dev/null)" != "$SPARSE_DRY_KEY" ]; then
        mv "$RUN/sparse-release-dry-run-sup" "$RUN/sparse-release-dry-run-sup.stale-$(date +%s)" \
          || fail "could not set aside $RUN/sparse-release-dry-run-sup, which checked other sparse release settings"
        log "sparse-release-dry-run: the sparse release settings changed since it ran; dry-running them again"
      fi
      if ! stage_done sparse-release-dry-run; then
        dry_run_command sparse-release
        write_config sparse-release-dry-run 22 14400 50000 "$W" "$BUILD_ENV" -- "${DRY_RUN_ARGV[@]}"
        result_accepted "$RUN/sparse-release-dry-run-sup" "0 2" >/dev/null \
          || echo "$SPARSE_DRY_KEY" > "$RUN/sparse-release-dry-run.key"
        ( run_stage sparse-release-dry-run "0 2" ) \
          || fail "the sparse release's gate dry run found a certain failure or did not finish: read $RUN/sparse-release-dry-run.json and $RUN/sparse-release-dry-run-sup/run.log. Once that is decided, ROUTE_A_DRY_RUN=0 builds without it"
      fi
      log "sparse-release-dry-run: $(cat "$RUN/sparse-release-dry-run-sup/ACCEPTED") (0 clean, 2 AT-RISK only); report $RUN/sparse-release-dry-run.json"
    fi
    if [ "$STOP_BEFORE_RELEASE" = 1 ]; then
      log "STOP_BEFORE_RELEASE=1: stopped before the sparse release ($RUN/sparse-release-config.json), with the dense build $DENSE_RID accepted; rerun with STOP_BEFORE_RELEASE=0 to build it"
      echo "STOPPED $(date '+%F %T'): STOP_BEFORE_RELEASE=1; sparse release config $RUN/sparse-release-config.json" > "$RUN/sparse-release.STOPPED"
      exit 0
    fi
    # Only now that the sparse release starts: a sparse build made for other
    # sparse settings, or from another dense build, is set aside with every
    # stage that read it and this run's hand-off files, and stays on disk
    # under its build ID; the dense build is kept. Without such a build, a
    # stage on disk that reads a build read another one than this sparse
    # release makes (a run stopped while it set an earlier sparse build
    # aside), so it is set aside as well. A hand-off file another commit's
    # run wrote in RUN_ROOT stays.
    SPARSE_SET_ASIDE_STAGES="probe-sample probe certify preflight-release publisher-preflight"
    if [ "$SPARSE_STALE" = 1 ]; then
      SPARSE_SET_ASIDE_STAGES="sparse-release $SPARSE_SET_ASIDE_STAGES"
      OLD_SPARSE_RID=$(accepted_release_id sparse-release 2>/dev/null) || OLD_SPARSE_RID="of unknown ID"
    fi
    aside=set-aside-$(date +%s)
    aside_count=0
    while [ -e "$RUN/sparse-release-sup.$aside" ] || [ -e "$RUN/certify-sup.$aside" ]; do
      aside_count=$((aside_count + 1))
      aside=set-aside-$(date +%s)-$aside_count
    done
    # Every earlier supervisor is waited for before anything moves, so a run
    # stopped while it waits leaves the earlier sparse build's stages
    # together, and the next run sets them aside as this one would. A move
    # that fails stops the run before the new settings are recorded, so the
    # next run still finds the earlier build made for other settings.
    for stage in $SPARSE_SET_ASIDE_STAGES; do wait_prior_supervisor "$stage"; done
    set_aside=
    for stage in $SPARSE_SET_ASIDE_STAGES; do
      if [ -e "$RUN/$stage-sup" ]; then
        mv "$RUN/$stage-sup" "$RUN/$stage-sup.$aside" \
          || fail "could not set aside $RUN/$stage-sup, which read the earlier sparse build; set aside so far:${set_aside:- nothing}"
        set_aside="$set_aside $stage-sup"
      fi
    done
    if [ -e "$RUN/probe" ]; then
      mv "$RUN/probe" "$RUN/probe.$aside" \
        || fail "could not set aside $RUN/probe, which read the earlier sparse build; set aside so far:${set_aside:- nothing}"
      set_aside="$set_aside probe"
    fi
    for hand_off in ROUTE_A_BUILT.json ROUTE_A_DONE.json ROUTE_A_BLOCKED.json; do
      if [ -e "$RUN_ROOT/$hand_off" ] \
          && "$PY" -I -c 'import json, sys; sys.exit(json.load(open(sys.argv[1])).get("build_commit") != sys.argv[2])' \
            "$RUN_ROOT/$hand_off" "$C" 2>/dev/null; then
        mv "$RUN_ROOT/$hand_off" "$RUN/$hand_off.$aside" \
          || fail "could not set aside $RUN_ROOT/$hand_off, which names the earlier sparse build; set aside so far:${set_aside:- nothing}"
        set_aside="$set_aside $hand_off"
      fi
    done
    if [ "$SPARSE_STALE" = 1 ]; then
      log "sparse release: the sparse build $OLD_SPARSE_RID was made for other sparse settings or from another dense build than these; set aside$set_aside (.$aside); the sparse release builds again"
    elif [ -n "$set_aside" ]; then
      log "sparse release: set aside$set_aside (.$aside), which read another build than the sparse build this run makes"
    fi
    printf 'dense_build=%s\nsparse_settings=%s\n' "$DENSE_RID" "$(sparse_settings)" > "$RUN/sparse-release.settings" \
      || fail "could not record the sparse release's settings in $RUN/sparse-release.settings"
    echo "$INPUTS_KEY" > "$RUN/sparse-release-inputs.key" \
      || fail "could not record the sparse release's inputs in $RUN/sparse-release-inputs.key"
  fi
  rm -f "$RUN/sparse-release.STOPPED"
  if ! stage_done sparse-release; then
    # What checked these sparse settings, recorded as the sparse release
    # starts, as the dense release's is: a dry run an earlier sparse build of
    # other settings left on disk checked none of them.
    if [ "$SPARSE_PENDING" = 1 ]; then
      if [ "$ROUTE_A_CHECKS" != enforce ]; then
        echo "not run (ROUTE_A_CHECKS=$ROUTE_A_CHECKS)" > "$RUN/sparse-release-dry-run.result"
      elif [ "$ROUTE_A_DRY_RUN" = 1 ]; then
        cat "$RUN/sparse-release-dry-run-sup/ACCEPTED" > "$RUN/sparse-release-dry-run.result" 2>/dev/null \
          || echo "not run" > "$RUN/sparse-release-dry-run.result"
      else
        echo "not run (ROUTE_A_DRY_RUN=0)" > "$RUN/sparse-release-dry-run.result"
      fi
    fi
    run_stage sparse-release "0 $BUILT_FAILED_GATES_RC" "Set PRUNE_BASE_CHECKPOINTS=1 in route_a.env to reclaim the base's frame checkpoints."
  fi
fi
STARTED_SPARSE_RID=$RID
RID=$(accepted_release_id sparse-release) || fail "cannot read the sparse build's id from sparse-release-sup/COMMAND.json"
if [ "$MODE" != probe ] && [ "$RELEASE_MUST_MATCH" = 1 ] && [ "$SPARSE_PENDING" = 1 ] && [ "$RID" != "$STARTED_SPARSE_RID" ]; then
  # Both files name this run's settings and inputs, not that build's.
  rm -f "$RUN/sparse-release-inputs.key" "$RUN/sparse-release.settings"
  fail "sparse build $RID was not started by this run and ended while it prepared its own, so its inputs cannot be compared: build in another run root (RUN_ROOT)"
fi
REL_OUT=$(accepted_release_id sparse-release --out) || fail "cannot read the sparse build's directory from sparse-release-sup/COMMAND.json"
SPARSE_BUILT_HOUSEHOLDS=$(accepted_release_id sparse-release --l0-target-records) \
  || fail "cannot read the sparse build's household count from sparse-release-sup/COMMAND.json"
[ -f "$REL_OUT/build_record.json" ] || fail "sparse release accepted but $REL_OUT/build_record.json is missing"
# The count asked for is a target: the release tool's search can end at
# another, and no check compares them. The build record names the households
# its H5 holds (manifest.default_dataset.n_exported_households).
SPARSE_KEPT_HOUSEHOLDS=$("$PY" -I -c '
import json, sys
record = json.load(open(sys.argv[1]))
count = ((record.get("manifest") or {}).get("default_dataset") or {}).get("n_exported_households")
print("" if count is None else int(count))' "$REL_OUT/build_record.json" 2>/dev/null) || SPARSE_KEPT_HOUSEHOLDS=
if [ -n "$SPARSE_KEPT_HOUSEHOLDS" ]; then
  SPARSE_SIZE="$SPARSE_BUILT_HOUSEHOLDS households asked for, $SPARSE_KEPT_HOUSEHOLDS kept"
else
  SPARSE_SIZE="$SPARSE_BUILT_HOUSEHOLDS households asked for; its build record names no count kept"
fi
REL_RC=$(sed -n 's/^returncode=\(-\{0,1\}[0-9]*\) .*/\1/p' "$RUN/sparse-release-sup/ACCEPTED")
BUILD_FAILED_GATES=0
[ "$REL_RC" = "$BUILT_FAILED_GATES_RC" ] && BUILD_FAILED_GATES=1
if [ "$DENSE_BUILD_FAILED_GATES" = 1 ]; then
  log "dense build $DENSE_RID at $DENSE_REL_OUT failed its release gates (exit $DENSE_REL_RC); it is the run's household file, kept and not certified"
else
  log "dense build $DENSE_RID at $DENSE_REL_OUT: the run's household file, not certified"
fi
if [ "$ROUTE_A_CERTIFY_TIER" = evidence ]; then
  REL_RELEASE=microcosm-us-2024-evidence
else
  REL_RELEASE=microcosm-us-2024-national
fi
REL_DIR=$REL_OUT/releases/$REL_RELEASE
if [ "$BUILD_FAILED_GATES" = 1 ]; then
  log "build $RID at $REL_OUT failed its release gates (exit $REL_RC); its H5 and record are kept, and only an evidence-tier certification can ship the failures (see $REL_OUT/build_record.json)"
else
  log "build $RID at $REL_OUT"
fi

# --- 6b. The probe, with --probe only: certification's post-export checks
# on a 5% household sample of the written H5 (tools/sample_us_export_households.py,
# tools/probe_us_post_export.py; the release build rule's "Probing an export
# on a household subsample"), in about 10 hours where certification takes
# about 48. Its verdicts are diagnostics: it certifies nothing. Its files
# stay in $RUN/probe and its logs in the stages' directories. ---
if [ "$MODE" = probe ]; then
  probe_commands "$BUILD_FAILED_GATES"
  if ! stage_done probe-sample; then
    write_config probe-sample 10 7200 14400 "$W" "$BUILD_ENV" -- "${PROBE_SAMPLE_ARGV[@]}"
    run_stage probe-sample 0
  fi
  if ! stage_done probe; then
    # A probe an earlier supervisor finished is accepted as it is: its
    # config, which plans it, is not written again.
    wait_prior_supervisor probe
    if ! result_accepted "$RUN/probe-sup" 0 >/dev/null; then
      write_config probe 10 172800 800000 "$W" "$BUILD_ENV" -- "${PROBE_ARGV[@]}"
    fi
    run_stage probe 0
  fi
  log "ROUTE A PROBED: build $RID; $(grep -E '^\[probe\] ' "$RUN/probe-sup/run.log" 2>/dev/null | tail -1 | cut -c9-); report $RUN/probe/report/probe_report.json; not certified; nothing published"
  exit 0
fi

# --- 6b. Certification, only when asked (--certify or ROUTE_A_CERTIFY=1): the
# release's post-export checks on the written H5 and the manifests publication
# requires. Without it the run hands the build over and stops. ---
if [ "$ROUTE_A_CERTIFY" != 1 ]; then
  "$PY" - "$RUN_ROOT/ROUTE_A_BUILT.json" "$C" "$PEUS" "$BASE_H5" "$BASE_SHA" "$RID" "$REL_OUT" \
    "$(if [ "$ROUTE_A_CHECKS" = skip ]; then echo "not run (ROUTE_A_CHECKS=skip)"; else cat "$RUN/preflight-base-sup/ACCEPTED" 2>/dev/null || echo BLOCKED; fi)" \
    "$BUILD_FAILED_GATES" "$(cat "$RUN/sparse-release-dry-run.result" 2>/dev/null || dry_run_outcome sparse-release-dry-run)" \
    "${BASE_FROM_RUN:-}" "$SPARSE_BUILT_HOUSEHOLDS" "$SPARSE_KEPT_HOUSEHOLDS" \
    "$DENSE_RID" "$DENSE_REL_OUT" "$DENSE_BUILD_FAILED_GATES" "$DENSE_DRY_RUN" <<'EOF'
import json, sys
(out, commit, peus, base_h5, base_sha, rid, rel_out, pfb, failed, dry, base_from_run, households,
 kept, dense_rid, dense_out, dense_failed, dense_dry) = sys.argv[1:]
failed = failed == "1"
json.dump({
    "state": "built",
    "certified": False,
    "published": False,
    "build_commit": commit,
    "policyengine_us": peus,
    "base_h5": base_h5,
    "base_sha256": base_sha,
    "base_from_run": base_from_run or None,
    # The build certification reads: the sparse build, on the dense build's
    # base and target frame. sparse_households is the count asked for;
    # sparse_households_kept the count its build record says its H5 holds.
    "release_build": "sparse",
    "sparse_households": int(households),
    "sparse_households_kept": int(kept) if kept else None,
    "release_id": rid,
    "build_dir": rel_out,
    "build_record": rel_out + "/build_record.json",
    "release_gates_failed": failed,
    "preflight_base": pfb,
    "release_dry_run": dry,
    # The run's household file: never certified.
    "dense_build": {
        "release_id": dense_rid,
        "build_dir": dense_out,
        "build_record": dense_out + "/build_record.json",
        "release_gates_failed": dense_failed == "1",
        "release_dry_run": dense_dry,
    },
    "next": (
        "The sparse build failed its release gates, which build_record.json lists; "
        "its H5 and record are kept, so it can be evaluated. A build has no "
        "tier, and only an evidence-tier certification can ship its failures: "
        "rerun this driver with --certify and ROUTE_A_CERTIFY_TIER=evidence on "
        "the same RUN_ROOT once each failure has an owner "
        "(ROUTE_A_EVIDENCE_FAILURE_OWNERS, or the standing register). To "
        "build both builds again, rerun it with --rebuild; to make another "
        "sparse build from the dense one, set another SPARSE_HOUSEHOLDS in "
        "route_a.env and rerun it."
        if failed
        else "The sparse build is written and checked by its own gates; it is not "
        "publishable. A build has no tier. To check it first, rerun this "
        "driver with --probe; to certify it, rerun it with --certify on the "
        "same RUN_ROOT (ROUTE_A_CERTIFY_TIER chooses the tier), or run "
        "tools/certify_build.py on build_dir. To make another sparse build "
        "from the dense one, set another SPARSE_HOUSEHOLDS in route_a.env and "
        "rerun it."
    ),
}, open(out, "w"), indent=1)
EOF
  if [ "$BUILD_FAILED_GATES" = 1 ]; then
    log "ROUTE A BUILT, RELEASE GATES FAILED: sparse build $RID ($SPARSE_SIZE) at $REL_OUT, from the dense build $DENSE_RID; kept; certifiable only at the evidence tier; nothing published"
    exit 3
  fi
  if [ "$PF_BLOCKED" = 1 ]; then
    log "ROUTE A BUILT, BLOCKED: sparse build $RID ($SPARSE_SIZE) at $REL_OUT, from the dense build $DENSE_RID; the release-gate preflight needs the new-lineage mode; not certified; nothing published"
    exit 4
  fi
  log "ROUTE A BUILT: sparse build $RID ($SPARSE_SIZE) at $REL_OUT, from the dense build $DENSE_RID; not certified (rerun with --probe to probe it, --certify to certify it); nothing published"
  exit 0
fi
if [ "$BUILD_FAILED_GATES" = 1 ] && [ "$ROUTE_A_CERTIFY_TIER" != evidence ]; then
  fail "build $RID failed its release gates, so certification refuses it at the certified tier; set ROUTE_A_CERTIFY_TIER=evidence (with ROUTE_A_EVIDENCE_FAILURE_OWNERS for failures the standing register does not own) to certify it at the evidence tier, or build again"
fi
if [ -n "$ROUTE_A_EVIDENCE_FAILURE_OWNERS" ]; then
  [ -f "$ROUTE_A_EVIDENCE_FAILURE_OWNERS" ] || fail "ROUTE_A_EVIDENCE_FAILURE_OWNERS $ROUTE_A_EVIDENCE_FAILURE_OWNERS is not a file"
  OWNERS_SHA=$(sha_of "$ROUTE_A_EVIDENCE_FAILURE_OWNERS") || fail "could not read $ROUTE_A_EVIDENCE_FAILURE_OWNERS to hash it"
  log "certification owners file $ROUTE_A_EVIDENCE_FAILURE_OWNERS sha256 $OWNERS_SHA"
fi
wait_prior_supervisor certify
if ! stage_done certify; then
  certify_command
  # A certification an earlier supervisor finished is accepted as it is: its
  # config, which plans it, is not written again.
  if ! result_accepted "$RUN/certify-sup" 0 >/dev/null; then
    write_config certify 45 "${CERTIFY_WALL_SECONDS:-345600}" 2000000 "$W" "$BUILD_ENV" -- \
      "${CERTIFY_ARGV[@]}"
  fi
  run_stage certify 0 "Certification scores the written H5; free disk beside the build."
fi
[ -f "$REL_DIR/release_manifest.json" ] || fail "certify accepted but $REL_DIR/release_manifest.json is missing ($ROUTE_A_CERTIFY_TIER tier)"
# The build is certified now, so the build-only hand-off an earlier run
# without --certify left no longer holds, whatever the preflights find.
rm -f "$RUN_ROOT/ROUTE_A_BUILT.json"
log "release candidate $RID at $REL_DIR ($ROUTE_A_CERTIFY_TIER tier)"

# --- 7. Release-gate preflight against the built release manifest. ---
if [ "$ROUTE_A_CHECKS" = skip ]; then
  log "preflight-release: not run (ROUTE_A_CHECKS=skip)"
elif [ "$PF_BLOCKED" = 1 ]; then
  log "preflight-release BLOCKED: no new-lineage preflight mode"
  echo "BLOCKED $(date '+%F %T'): no new-lineage preflight mode" > "$RUN/preflight-release.BLOCKED"
else
  if ! stage_done preflight-release; then
    write_config preflight-release 22 3600 7200 "$PW" "$PF_ENV" -- "${NOSECRETS[@]}" "$PW/.venv/bin/python" -B \
      tools/preflight_us_release_gates.py "${PF_COMMON[@]}" "${PF_MODE[@]}" \
      --release-manifest "$REL_DIR/release_manifest.json" --json-out "$RUN/preflight-release.json"
    run_stage preflight-release "$PF_ACCEPT"
  fi
  log "preflight-release: $(cat "$RUN/preflight-release-sup/ACCEPTED"); report $RUN/preflight-release.json"
fi

# --- 8. Publisher preflight, reading nothing from the Hub:
# microcosm-publish-release-build checks the build with its release contract,
# simulates a sample of it in a throwaway uv environment (which installs the
# build's model and policyengine-core from PyPI, so the stage names the
# driver's uv), and lists what it would publish when --preflight-only is set,
# and starts no emitter. Secrets are stripped as overnight_chain.sh does. It
# takes no --extra-file: the command publishes every artifact the release
# manifest lists, a --scf-education-debt build's two fit tables included. ---
if ! stage_done publisher-preflight; then
  write_config publisher-preflight 22 7200 14400 "$W" "$PF_ENV" -- "${NOSECRETS[@]}" \
    "PATH=$W/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin" "UV=$UV" "$W/.venv/bin/microcosm-publish-release-build" \
    "$REL_DIR" --repo-id policyengine/populace-us --artifact-root "$REL_OUT/artifacts" --preflight-only
  run_stage publisher-preflight 0
fi
PUB_VERDICT=$(grep -E '^\{"valid"' "$RUN/publisher-preflight-sup/run.log" | tail -1)
log "publisher --preflight-only: $PUB_VERDICT"

# --- 9. Hand-off. Nothing was published. ---
STATE="done"; [ "$PF_BLOCKED" = 1 ] && STATE=blocked
OUTF=$RUN_ROOT/ROUTE_A_DONE.json; [ "$STATE" = blocked ] && OUTF=$RUN_ROOT/ROUTE_A_BLOCKED.json
PFB=BLOCKED; PFR=BLOCKED
if [ "$PF_BLOCKED" = 0 ]; then
  PFB=$(cat "$RUN/preflight-base-sup/ACCEPTED"); PFR=$(cat "$RUN/preflight-release-sup/ACCEPTED")
fi
"$PY" - "$OUTF" "$STATE" "$C" "$PC" "$PEUS" "$BASE_H5" "$BASE_SHA" "$RID" "$REL_DIR" "$REL_OUT/artifacts" \
  "$PFB" "$PFR" "$PUB_VERDICT" "$ROUTE_A_CERTIFY_TIER" "${BASE_FROM_RUN:-}" "$SPARSE_BUILT_HOUSEHOLDS" \
  "$SPARSE_KEPT_HOUSEHOLDS" "$DENSE_RID" "$DENSE_REL_OUT" "$DENSE_BUILD_FAILED_GATES" "$DENSE_DRY_RUN" <<'EOF'
import json, os, shlex, sys
(out, state, commit, pcommit, peus, base_h5, base_sha, rid, rel_dir, art, pfb, pfr, pub, tier, base_from_run,
 households, kept, dense_rid, dense_out, dense_failed, dense_dry) = sys.argv[1:]
# The build certification published: the build ID, with an -evidence- segment
# at the evidence tier (microcosm#1585 item 11).
published = json.load(open(os.path.join(rel_dir, "release_manifest.json"))).get("build")
release = os.path.basename(rel_dir)
json.dump({
    "state": state,
    "published": False,
    "build_commit": commit,
    "preflight_commit": pcommit,
    "policyengine_us": peus,
    "base_h5": base_h5,
    "base_sha256": base_sha,
    "base_from_run": base_from_run or None,
    # The certified build: the sparse build, on the dense build's base and
    # target frame. sparse_households is the count asked for;
    # sparse_households_kept the count its build record says its H5 holds.
    "release_build": "sparse",
    "sparse_households": int(households),
    "sparse_households_kept": int(kept) if kept else None,
    "release_id": rid,
    "tier": tier,
    "release": release,
    "build": published,
    "release_dir": rel_dir,
    "artifact_root": art,
    "preflight_base": pfb,
    "preflight_release": pfr,
    "publisher_preflight_only": pub,
    "publish_command": shlex.join(["uv", "run", "microcosm-publish-release-build", rel_dir, "--repo-id", "policyengine/populace-us", "--artifact-root", art]),
    "promote_command": shlex.join(["uv", "run", "microcosm-publish-release-build", rel_dir, "--repo-id", "policyengine/populace-us", "--promote"]),
    # The run's household file: never probed, certified or published.
    "dense_build": {
        "release_id": dense_rid,
        "build_dir": dense_out,
        "build_record": dense_out + "/build_record.json",
        "release_gates_failed": dense_failed == "1",
        "release_dry_run": dense_dry,
    },
    "next": (
        "Publication is Max's call: publish_command publishes the build into "
        f"its folder of {release}, the "
        + ("evidence release, never the US default" if tier == "evidence" else "national release")
        + ", and promote_command then makes it the release's current build."
    ),
}, open(out, "w"), indent=1)
EOF
if [ "$STATE" = blocked ]; then
  log "ROUTE A BLOCKED: base and release candidate built, release-gate preflight needs the new-lineage mode; nothing published"
  exit 4
fi
if [ "$ROUTE_A_CERTIFY_TIER" = evidence ]; then
  log "ROUTE A DONE: release candidate $RID, the sparse build ($SPARSE_SIZE) from the dense build $DENSE_RID, certified at the evidence tier, its failures owned, and checked by both preflights; nothing published (Max's call)"
else
  log "ROUTE A DONE: release candidate $RID, the sparse build ($SPARSE_SIZE) from the dense build $DENSE_RID, passed the release tool's gates and both preflights; nothing published (Max's call)"
fi
