#!/bin/bash
# The sparse cut of a dense national build, in one command: Route A from this
# checkout on the dense run's accepted base, the L0+refit arm cut to a
# household count, then certification and the two offline preflights, with
# no stop in between. Nothing is published.
#
# Run it on the machine of the dense run, from a checkout of the dense run's
# commit, so the base and the release code come from one commit:
#   git fetch origin && git checkout --detach <the dense run's commit>
#   export SPARSE_CUT_FROM_RUN=<the dense run's directory>
#   export SPARSE_CUT_HOUSEHOLDS=<household count>
#   tools/route_a/sparse_cut.sh              # the whole run
#   tools/route_a/sparse_cut.sh --resolve    # optional: inputs and pins only
#
# It reads the settings of the dense run (ROUTE_A_ENV, or route_a.env beside
# this script) and that run's recorded release arguments, and changes only
# what the cut needs:
#   COMMIT              this checkout's HEAD; REQUIRE_ON_MAIN=0 (PR-tree run)
#   RUN_ROOT            a root of its own,
#                       <dense run's root>-sparse-cut-<households>, then
#                       -x<cap>, -tw<digest> and -ssi-fence when those are set
#                       (SPARSE_CUT_RUN_ROOT overrides); the digest is the
#                       first 8 hex digits of the sha256 of the sorted
#                       per-target loss weights. Another name of a folder is
#                       the same folder
#   BASE_FROM_RUN       SPARSE_CUT_FROM_RUN (required), the dense run's
#                       directory, run-<12-character commit> under its
#                       RUN_ROOT: no base is built, and the release starts
#                       from that run's compiled targets
#   RELEASE_EXTRA_ARGS  the dense release's, without --dense-default-dataset,
#                       with --l0-target-records SPARSE_CUT_HOUSEHOLDS
#                       (required); with SPARSE_CUT_FENCE_SSI_ADULT_BANDS=1,
#                       --fence-ssi-adult-bands, which was decided for builds
#                       without the child disability stage only (otherwise
#                       the adult SSI bands stay enforced); with
#                       SPARSE_CUT_MAX_WEIGHT_RATIO, --max-weight-ratio as
#                       well (otherwise the dense release's own cap, or the
#                       release tool's default, 5); with
#                       SPARSE_CUT_TARGET_LOSS_MULTIPLIERS, space-separated
#                       NAME@PERIOD=MULTIPLIER entries (NAME@PERIOD a row
#                       name of the calibration diagnostics), one
#                       --target-loss-multiplier each, their names checked
#                       first against the dense build's diagnostics
#   certification       --certify at the certified tier; the release-gate dry
#                       run stays on
# The settings it runs with are written to
# <RUN_ROOT>/route_a.sparse_cut.<digest>.env, whose digest is the first 12 hex
# digits of the file's sha256, so two cuts with different settings of their
# own never share one; route_a.log names the file each start read. Rerunning it
# resumes: accepted stages are skipped. A root holds one cut of a commit: with
# RELEASE_MUST_MATCH=1, which the settings set, the driver stops before
# certification when the release this commit left in RUN_ROOT ran with other
# release settings or inputs than this cut's. A release that ended without a
# build is never kept, and the next one starts with this cut's settings.
#
# At the end it packs the run's evidence (logs and JSON, no data files) into
# $HOME/route-a-sparse-cut-evidence-<time>.tar.gz and prints the path.
# Exit codes are route_a.sh's: 0 certified and both preflights ran; 4 built
# and certified but the release-gate preflight is BLOCKED; 75 another start
# holds RUN_ROOT; anything else stopped the run, and route_a.log and
# ROUTE_A_FAILED in RUN_ROOT say where.
set +x
set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DRIVER=$SCRIPT_DIR/route_a.sh
USAGE="usage: $0 [--resolve]"

MODE=--certify
case "${1:-}" in
  "") ;;
  --resolve) MODE=--resolve ;;
  -h|--help) sed -n '2,/^set +x$/p' "$0"; exit 0 ;;
  *) echo "$USAGE" >&2; exit 64 ;;
esac
[ $# -le 1 ] || { echo "$USAGE" >&2; exit 64; }

say() { echo "sparse_cut.sh: $*"; }
die() { echo "sparse_cut.sh: $*" >&2; exit 64; }

SETTINGS=${ROUTE_A_ENV:-$SCRIPT_DIR/route_a.env}
[ -f "$SETTINGS" ] || die "missing settings: $SETTINGS (the dense run's settings; ROUTE_A_ENV points at another file)"
SETTINGS=$(cd -- "$(dirname -- "$SETTINGS")" && pwd)/$(basename -- "$SETTINGS")
# A setting's value once the settings file has run, read in a subshell.
setting() {
  (
    # shellcheck source=/dev/null
    . "$SETTINGS" >/dev/null 2>&1
    printf '%s' "${!1:-}"
  )
}
PYTHON_BIN=$(setting PYTHON)
: "${PYTHON_BIN:=python3}"

FROM_RUN=${SPARSE_CUT_FROM_RUN:-}
[ -n "$FROM_RUN" ] || die "set SPARSE_CUT_FROM_RUN to the dense run's directory (run-<12-character commit> under its RUN_ROOT, which holds base-sup/ACCEPTED)"
case "$FROM_RUN" in /*) ;; *) die "the dense run's directory must be an absolute path, not $FROM_RUN" ;; esac
FROM_RUN=${FROM_RUN%/}
if [ ! -f "$FROM_RUN/base-sup/ACCEPTED" ] || [ ! -f "$FROM_RUN/base.sha256" ]; then
  die "no accepted base at $FROM_RUN: set SPARSE_CUT_FROM_RUN to the dense run's directory (run-<12-character commit>, which holds base-sup/ACCEPTED)"
fi
[ -f "$FROM_RUN/release-config.json" ] \
  || die "$FROM_RUN has no release-config.json, the dense release's recorded arguments"
HOUSEHOLDS=${SPARSE_CUT_HOUSEHOLDS:-}
[ -n "$HOUSEHOLDS" ] || die "set SPARSE_CUT_HOUSEHOLDS to the household count the cut keeps"
[[ "$HOUSEHOLDS" =~ ^[1-9][0-9]*$ ]] || die "SPARSE_CUT_HOUSEHOLDS must be a positive household count, not $HOUSEHOLDS"
# The weight cap: unset, the dense release's own holds, or the release tool's
# default (5) when that release set none.
RATIO=${SPARSE_CUT_MAX_WEIGHT_RATIO:-}
if [ -n "$RATIO" ]; then
  if ! [[ "$RATIO" =~ ^[0-9]+([.][0-9]+)?$ ]] || ! awk -v r="$RATIO" 'BEGIN { exit !(r + 0 > 1) }'; then
    die "SPARSE_CUT_MAX_WEIGHT_RATIO must be a number above 1, not $RATIO"
  fi
fi
# The adult SSI bands: enforced unless the fence is asked for by name. It was
# decided for builds without the child disability stage (microcosm#1928), and
# it re-adjudicates before a build with the stage uses it (microcosm#2166).
FENCE=${SPARSE_CUT_FENCE_SSI_ADULT_BANDS:-0}
case "$FENCE" in 0|1) ;; *) die "SPARSE_CUT_FENCE_SSI_ADULT_BANDS must be 0 or 1, not $FENCE" ;; esac
# Per-target loss weights (--target-loss-multiplier). Checks the entries and
# their names, then prints the first 8 hex digits of the sha256 of the sorted
# entries and the diagnostics the names were checked against (empty when the
# dense run left none: the release then checks them as it weights the targets).
check_target_weights() {  # $1 = the dense run's directory, then the entries
  "$PYTHON_BIN" -I - "$@" <<'EOF'
import glob
import hashlib
import json
import os
import re
import sys

dense_run, entries = sys.argv[1], sys.argv[2:]
names = []
for entry in entries:
    name, _, value = entry.rpartition("=")
    if not re.fullmatch(r"[^=\s]+@[^=@\s]+", name) or not re.fullmatch(
        r"[0-9]+([.][0-9]+)?", value
    ) or float(value) <= 0:
        sys.exit(f"{entry!r} is not NAME@PERIOD=MULTIPLIER with a positive multiplier")
    if name in names:
        sys.exit(f"{name!r} is named twice")
    names.append(name)
checked = ""
builds = os.path.join(glob.escape(dense_run), "release-out", "*")
found = glob.glob(os.path.join(builds, "build", "calibration_diagnostics.json"))
found += glob.glob(os.path.join(builds, "calibration_diagnostics.json"))
if found:
    path = max(found, key=os.path.getmtime)
    with open(path) as handle:
        payload = json.load(handle)
    rows = payload.get("targets") if isinstance(payload, dict) else None
    if isinstance(rows, list) and rows:
        checked = path
        known = {row.get("name") for row in rows if isinstance(row, dict)}
        missing = [name for name in names if name not in known]
        if missing:
            sys.exit(f"no target of the dense build is named {', '.join(missing)} (its row names are in {path})")
print(hashlib.sha256(" ".join(sorted(entries)).encode()).hexdigest()[:8])
print(checked)
EOF
}
TARGET_WEIGHTS=()
read -r -a TARGET_WEIGHTS <<< "${SPARSE_CUT_TARGET_LOSS_MULTIPLIERS:-}"
TW_LIST='' TW_DIGEST='' TW_CHECKED=''
if [ ${#TARGET_WEIGHTS[@]} -gt 0 ]; then
  TW_LIST="${TARGET_WEIGHTS[*]}"
  TW_CHECK=$(check_target_weights "$FROM_RUN" "${TARGET_WEIGHTS[@]}") \
    || die "SPARSE_CUT_TARGET_LOSS_MULTIPLIERS must be space-separated NAME@PERIOD=MULTIPLIER entries, each a row name of the dense build's calibration diagnostics with a positive multiplier, not '$TW_LIST'"
  { IFS= read -r TW_DIGEST; IFS= read -r TW_CHECKED; } <<< "$TW_CHECK"
fi
# The dense run's root, by the name given and by its own.
FROM_ROOT=$(dirname -- "$FROM_RUN")
DENSE_ROOT=$(cd -- "$FROM_RUN" && /bin/pwd -P) || die "cannot read $FROM_RUN"
DENSE_ROOT=$(dirname -- "$DENSE_ROOT")
# A cut with another household count, cap, per-target weights or fence gets a
# root of its own by default. A named root can still hold another cut's
# release, which the driver refuses (RELEASE_MUST_MATCH, below).
SUFFIX=-sparse-cut-$HOUSEHOLDS
[ -z "$RATIO" ] || SUFFIX+="-x$RATIO"
[ -z "$TW_DIGEST" ] || SUFFIX+="-tw$TW_DIGEST"
[ "$FENCE" = 0 ] || SUFFIX+=-ssi-fence
# The default root is the one beside the name given, when it is there, and
# otherwise the one beside the dense run's root itself: the same cut finds its
# root again through a link to the dense run, and after a move that left one.
NEW_ROOT=${SPARSE_CUT_RUN_ROOT:-$FROM_ROOT$SUFFIX}
[ -n "${SPARSE_CUT_RUN_ROOT:-}" ] || [ -d "$NEW_ROOT" ] || NEW_ROOT=$DENSE_ROOT$SUFFIX
case "$NEW_ROOT" in /*) ;; *) die "SPARSE_CUT_RUN_ROOT must be an absolute path, not $NEW_ROOT" ;; esac
NEW_ROOT=${NEW_ROOT%/}
case "$NEW_ROOT$FROM_RUN" in *$'\n'*) die "neither the run root nor the dense run's directory may hold a line break" ;; esac
[ ! "$NEW_ROOT" -ef "$DENSE_ROOT" ] \
  || die "the sparse cut needs a RUN_ROOT of its own, not the dense run's ($DENSE_ROOT)"
COMMIT=$(git -C "$SCRIPT_DIR" rev-parse --verify --quiet 'HEAD^{commit}') \
  || die "cannot read the commit of the checkout at $SCRIPT_DIR"

# The dense release's own arguments, as its supervisor recorded them: the
# driver appends RELEASE_EXTRA_ARGS after its own flags, the last of which is
# --seed <seed> (then --no-staging when staging was off). The cut keeps them,
# drops --dense-default-dataset and adds the household count, and the SSI
# fence, the weight cap and per-target loss weights when they are set (each in
# place of any the dense release set). It drops the export-mass reference the
# dense release named by hand (--export-input-mass-reference-h5), a flag since
# retired: the driver resolves the reference at --resolve (microcosm#2088).
# Prints the cut's extra arguments and the dense build's commit, one per line.
derive_release_args() {  # $1 = the dense run's release-config.json, $2 = households, $3 = the cap or empty, $4 = the per-target weights or empty, $5 = 1 for the SSI fence
  "$PYTHON_BIN" -I - "$1" "$2" "$3" "$4" "$5" <<'EOF'
import json
import sys

path, households, ratio, weights, fence = sys.argv[1:]
weights = sorted(weights.split())
with open(path) as handle:
    config = json.load(handle)
argv = config.get("argv") if isinstance(config, dict) else None
tool = "tools/build_us_fiscal_refresh_release.py"
if not isinstance(argv, list) or tool not in argv:
    sys.exit(f"{path} records no {tool} command")
rest = argv[argv.index(tool) + 1 :]
if "--seed" not in rest:
    sys.exit(f"{path}: the release command has no --seed, so its extra arguments cannot be told apart")
start = rest.index("--seed") + 2
if start < len(rest) and rest[start] == "--no-staging":
    start += 1
extras = rest[start:]
if "--dense-default-dataset" not in extras:
    sys.exit(f"{path}: that release was not the dense arm (no --dense-default-dataset)")
kept, skip = [], False
for token in extras:
    if skip:
        skip = False
        continue
    if not token or any(character.isspace() for character in token):
        sys.exit(f"{path}: the extra argument {token!r} cannot pass through RELEASE_EXTRA_ARGS")
    name = token.split("=", 1)[0]
    if name in ("--dense-default-dataset", "--fence-ssi-adult-bands"):
        continue
    if (
        name in ("--l0-target-records", "--export-input-mass-reference-h5")
        or (ratio and name == "--max-weight-ratio")
        or (weights and name == "--target-loss-multiplier")
    ):
        skip = "=" not in token
        continue
    kept.append(token)
kept += ["--l0-target-records", households]
if fence == "1":
    kept.append("--fence-ssi-adult-bands")
if ratio:
    kept += ["--max-weight-ratio", ratio]
for entry in weights:
    kept += ["--target-loss-multiplier", entry]
build_commit = str((config.get("source_identity") or {}).get("build_commit") or "")
print(" ".join(kept))
print(build_commit)
EOF
}
DERIVED=$(derive_release_args "$FROM_RUN/release-config.json" "$HOUSEHOLDS" "$RATIO" "$TW_LIST" "$FENCE") \
  || die "could not read the dense release's arguments from $FROM_RUN/release-config.json"
{ IFS= read -r EXTRA; IFS= read -r DENSE_COMMIT; } <<< "$DERIVED"

mkdir -p "$NEW_ROOT" || die "cannot create $NEW_ROOT"
# Written under this process's own name, then named by its content.
WRITTEN=$NEW_ROOT/route_a.sparse_cut.$$.tmp
{
  echo "# shellcheck shell=bash"
  echo "# Written by tools/route_a/sparse_cut.sh at ${COMMIT:0:12}: the dense run's"
  echo "# settings, then the sparse cut's. The file's name holds its digest."
  printf '. %q\n' "$SETTINGS"
  printf 'COMMIT=%q\n' "$COMMIT"
  echo "REQUIRE_ON_MAIN=0"
  echo "PREFLIGHT_COMMIT="
  printf 'RUN_ROOT=%q\n' "$NEW_ROOT"
  printf 'BASE_FROM_RUN=%q\n' "$FROM_RUN"
  echo "DENSE_RELEASE_D122=0"
  printf 'RELEASE_EXTRA_ARGS=%q\n' "$EXTRA"
  # The dense run's settings may still name its reference by hand, which the
  # driver refuses: it resolves the reference itself (microcosm#2088).
  echo "EXPORT_MASS_REF_H5="
  echo "STOP_BEFORE_RELEASE=0"
  echo "ROUTE_A_DRY_RUN=1"
  echo "ROUTE_A_CERTIFY=1"
  echo "RELEASE_MUST_MATCH=1"
  echo "ROUTE_A_CERTIFY_TIER=certified"
  echo "ROUTE_A_EVIDENCE_FAILURE_OWNERS="
} > "$WRITTEN" || die "cannot write $WRITTEN"
DIGEST=$(openssl dgst -sha256 -r "$WRITTEN" | cut -c1-12)
[[ "$DIGEST" =~ ^[0-9a-f]{12}$ ]] || die "cannot digest $WRITTEN"
OVERLAY=$NEW_ROOT/route_a.sparse_cut.$DIGEST.env
mv "$WRITTEN" "$OVERLAY" || die "cannot write $OVERLAY"

say "build commit ${COMMIT:0:12}; the dense run $FROM_RUN (build commit ${DENSE_COMMIT:-unrecorded})"
say "RUN_ROOT $NEW_ROOT; settings $OVERLAY"
say "release extra arguments: $EXTRA"
if [ "$FENCE" = 1 ]; then
  say "the adult SSI recipient bands are fenced: their misses ship in the scorecard and do not fail the build"
else
  say "the adult SSI recipient bands are enforced: a miss over 5% fails the build"
fi
if [ -n "$TW_LIST" ]; then
  if [ -n "$TW_CHECKED" ]; then
    say "per-target loss weights: their names are rows of $TW_CHECKED"
  else
    say "per-target loss weights: the dense run left no calibration diagnostics to check their names against, so the release checks them as it weights the targets"
  fi
fi
if [ -f "$FROM_RUN/release-checkpoints/target_frame_checkpoint.h5" ]; then
  say "the release starts from the dense run's compiled targets when their identity matches"
else
  say "the dense run left no compiled target frame, so the release compiles its targets again (about 3 hours more)"
fi

ROUTE_A_ENV=$OVERLAY bash "$DRIVER" "$MODE"
rc=$?
[ "$MODE" = --resolve ] && exit "$rc"

case $rc in
  0) say "done: certified, both preflights ran; hand-off $NEW_ROOT/ROUTE_A_DONE.json" ;;
  4) say "built and certified, but the release-gate preflight is BLOCKED; hand-off $NEW_ROOT/ROUTE_A_BLOCKED.json" ;;
  75) say "stopped (exit 75): another start holds $NEW_ROOT" ;;
  *) say "stopped (exit $rc): $NEW_ROOT/ROUTE_A_FAILED and $NEW_ROOT/route_a.log say where" ;;
esac
# The runbook's evidence command (docs/national-build-runbook.md, "Sending the
# evidence") on this run's root: logs and JSON, no H5, npz, checkpoint or
# artifact.
out="$HOME/route-a-sparse-cut-evidence-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
if ( cd "$NEW_ROOT" && find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.ndjson' -o -name '*.log' -o -name '*.series.csv' -o -name '*.sha256' -o -name '*.key' -o -name ACCEPTED -o -name 'ROUTE_A_*' -o -name '*.STOPPED' -o -name '*.BLOCKED' -o -name '*.env' \) -not -path '*/artifacts/*' -not -path '*checkpoints*' -print0 | tar -czf "$out" --null -T - ); then
  say "evidence: $out"
else
  say "could not pack the evidence into $out"
fi
exit "$rc"
