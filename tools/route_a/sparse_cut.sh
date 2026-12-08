#!/bin/bash
# The sparse cut of the dense national build
# populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z, in one command:
# Route A from this checkout on that run's accepted base, the L0+refit arm cut
# to about 57,240 households, then certification and the two offline
# preflights, with no stop in between. Nothing is published.
#
# Run it from a checkout of this commit, on the machine of the dense run:
#   git fetch origin && git checkout --detach <this commit>
#   tools/route_a/sparse_cut.sh              # the whole run
#   tools/route_a/sparse_cut.sh --resolve    # optional: inputs and pins only
#
# It reads the settings of the dense run (ROUTE_A_ENV, or route_a.env beside
# this script) and that run's recorded release arguments, and changes only
# what the cut needs:
#   COMMIT              this checkout's HEAD; REQUIRE_ON_MAIN=0 (PR-tree run)
#   RUN_ROOT            a root of its own, <dense run's root>-sparse-cut,
#                       then -<households> and -x<cap> when those are
#                       overridden (SPARSE_CUT_RUN_ROOT overrides)
#   BASE_FROM_RUN       the dense run, <RUN_ROOT of the settings>/run-12693b9db03d
#                       (SPARSE_CUT_FROM_RUN overrides): no base is built, and
#                       the release starts from that run's compiled targets
#   RELEASE_EXTRA_ARGS  the dense release's, without --dense-default-dataset,
#                       with --l0-target-records 57240 (SPARSE_CUT_HOUSEHOLDS
#                       overrides) and --fence-ssi-adult-bands; with
#                       SPARSE_CUT_MAX_WEIGHT_RATIO, --max-weight-ratio as
#                       well (otherwise the release tool's default, 5)
#   certification       --certify at the certified tier; the release-gate dry
#                       run stays on
# The settings it runs with are written to <RUN_ROOT>/route_a.sparse_cut.env.
# Rerunning it resumes: accepted stages are skipped.
#
# At the end it packs the run's evidence (logs and JSON, no data files) into
# $HOME/route-a-sparse-cut-evidence-<time>.tar.gz and prints the path.
# Exit codes are route_a.sh's: 0 certified and both preflights ran; 4 built
# and certified but the release-gate preflight is BLOCKED; anything else
# stopped the run, and route_a.log and ROUTE_A_FAILED in RUN_ROOT say where.
set +x
set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DRIVER=$SCRIPT_DIR/route_a.sh
DENSE_RUN_NAME=run-12693b9db03d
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
SETTINGS_RUN_ROOT=$(setting RUN_ROOT)
PYTHON_BIN=$(setting PYTHON)
: "${PYTHON_BIN:=python3}"

FROM_RUN=${SPARSE_CUT_FROM_RUN:-${SETTINGS_RUN_ROOT:+${SETTINGS_RUN_ROOT%/}/$DENSE_RUN_NAME}}
[ -n "$FROM_RUN" ] || die "$SETTINGS sets no RUN_ROOT: set SPARSE_CUT_FROM_RUN to the dense run's directory ($DENSE_RUN_NAME)"
case "$FROM_RUN" in /*) ;; *) die "the dense run's directory must be an absolute path, not $FROM_RUN" ;; esac
FROM_RUN=${FROM_RUN%/}
[ -f "$FROM_RUN/base-sup/ACCEPTED" ] && [ -f "$FROM_RUN/base.sha256" ] \
  || die "no accepted base at $FROM_RUN: set SPARSE_CUT_FROM_RUN to the dense run's directory ($DENSE_RUN_NAME, which holds base-sup/ACCEPTED)"
[ -f "$FROM_RUN/release-config.json" ] \
  || die "$FROM_RUN has no release-config.json, the dense release's recorded arguments"
HOUSEHOLDS=${SPARSE_CUT_HOUSEHOLDS:-57240}
[[ "$HOUSEHOLDS" =~ ^[1-9][0-9]*$ ]] || die "SPARSE_CUT_HOUSEHOLDS must be a positive household count, not $HOUSEHOLDS"
# The weight cap: unset, the release tool's default (5) holds.
RATIO=${SPARSE_CUT_MAX_WEIGHT_RATIO:-}
if [ -n "$RATIO" ]; then
  [[ "$RATIO" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v r="$RATIO" 'BEGIN { exit !(r + 0 > 1) }' \
    || die "SPARSE_CUT_MAX_WEIGHT_RATIO must be a number above 1, not $RATIO"
fi
FROM_ROOT=$(dirname -- "$FROM_RUN")
# A cut with another household count or cap gets a root of its own, so
# it never resumes or certifies an earlier cut's build.
SUFFIX=-sparse-cut
[ "$HOUSEHOLDS" = 57240 ] || SUFFIX+="-$HOUSEHOLDS"
[ -z "$RATIO" ] || SUFFIX+="-x$RATIO"
NEW_ROOT=${SPARSE_CUT_RUN_ROOT:-$FROM_ROOT$SUFFIX}
case "$NEW_ROOT" in /*) ;; *) die "SPARSE_CUT_RUN_ROOT must be an absolute path, not $NEW_ROOT" ;; esac
NEW_ROOT=${NEW_ROOT%/}
[ "$NEW_ROOT" != "$FROM_ROOT" ] \
  || die "the sparse cut needs a RUN_ROOT of its own, not the dense run's ($FROM_ROOT)"
COMMIT=$(git -C "$SCRIPT_DIR" rev-parse --verify --quiet 'HEAD^{commit}') \
  || die "cannot read the commit of the checkout at $SCRIPT_DIR"

# The dense release's own arguments, as its supervisor recorded them: the
# driver appends RELEASE_EXTRA_ARGS after its own flags, the last of which is
# --seed <seed> (then --no-staging when staging was off). The cut keeps them,
# drops --dense-default-dataset and adds the household count and the fence,
# and the weight cap when one is set (in place of any the dense release set).
# Prints the cut's extra arguments, the export-mass reference they name and
# the dense build's commit, one per line.
derive_release_args() {  # $1 = the dense run's release-config.json, $2 = households, $3 = the cap or empty
  "$PYTHON_BIN" -I - "$1" "$2" "$3" <<'EOF'
import json
import sys

path, households, ratio = sys.argv[1:]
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
kept, mass_reference, skip = [], "", False
for index, token in enumerate(extras):
    if skip:
        skip = False
        continue
    if not token or any(character.isspace() for character in token):
        sys.exit(f"{path}: the extra argument {token!r} cannot pass through RELEASE_EXTRA_ARGS")
    name = token.split("=", 1)[0]
    if name in ("--dense-default-dataset", "--fence-ssi-adult-bands"):
        continue
    if name == "--l0-target-records" or (ratio and name == "--max-weight-ratio"):
        skip = "=" not in token
        continue
    if name == "--export-input-mass-reference-h5":
        if "=" in token:
            mass_reference = token.split("=", 1)[1]
        elif index + 1 < len(extras):
            mass_reference = extras[index + 1]
    kept.append(token)
kept += ["--l0-target-records", households, "--fence-ssi-adult-bands"]
if ratio:
    kept += ["--max-weight-ratio", ratio]
build_commit = str((config.get("source_identity") or {}).get("build_commit") or "")
print(" ".join(kept))
print(mass_reference)
print(build_commit)
EOF
}
DERIVED=$(derive_release_args "$FROM_RUN/release-config.json" "$HOUSEHOLDS" "$RATIO") \
  || die "could not read the dense release's arguments from $FROM_RUN/release-config.json"
{ IFS= read -r EXTRA; IFS= read -r MASS_REF; IFS= read -r DENSE_COMMIT; } <<< "$DERIVED"

mkdir -p "$NEW_ROOT" || die "cannot create $NEW_ROOT"
OVERLAY=$NEW_ROOT/route_a.sparse_cut.env
{
  echo "# shellcheck shell=bash"
  echo "# Written by tools/route_a/sparse_cut.sh at ${COMMIT:0:12}: the dense run's"
  echo "# settings, then the sparse cut's. Rewritten on every run of the script."
  printf '. %q\n' "$SETTINGS"
  printf 'COMMIT=%q\n' "$COMMIT"
  echo "REQUIRE_ON_MAIN=0"
  echo "PREFLIGHT_COMMIT="
  printf 'RUN_ROOT=%q\n' "$NEW_ROOT"
  printf 'BASE_FROM_RUN=%q\n' "$FROM_RUN"
  echo "DENSE_RELEASE_D122=0"
  printf 'RELEASE_EXTRA_ARGS=%q\n' "$EXTRA"
  [ -z "$MASS_REF" ] || printf 'EXPORT_MASS_REF_H5=%q\n' "$MASS_REF"
  echo "STOP_BEFORE_RELEASE=0"
  echo "ROUTE_A_DRY_RUN=1"
  echo "ROUTE_A_CERTIFY=1"
  echo "ROUTE_A_CERTIFY_TIER=certified"
  echo "ROUTE_A_EVIDENCE_FAILURE_OWNERS="
} > "$OVERLAY.tmp" && mv "$OVERLAY.tmp" "$OVERLAY" || die "cannot write $OVERLAY"

say "build commit ${COMMIT:0:12}; the dense run $FROM_RUN (build commit ${DENSE_COMMIT:-unrecorded})"
say "RUN_ROOT $NEW_ROOT; settings $OVERLAY"
say "release extra arguments: $EXTRA"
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
  *) say "stopped (exit $rc): $NEW_ROOT/ROUTE_A_FAILED and $NEW_ROOT/route_a.log say where" ;;
esac
# The runbook's evidence command (docs/us-national-build-runbook.md, step 6)
# on this run's root: logs and JSON, no H5, npz, checkpoint or artifact.
out="$HOME/route-a-sparse-cut-evidence-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
if ( cd "$NEW_ROOT" && find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.ndjson' -o -name '*.log' -o -name '*.series.csv' -o -name '*.sha256' -o -name '*.key' -o -name ACCEPTED -o -name 'ROUTE_A_*' -o -name '*.STOPPED' -o -name '*.BLOCKED' -o -name '*.env' \) -not -path '*/artifacts/*' -not -path '*checkpoints*' -print0 | tar -czf "$out" --null -T - ); then
  say "evidence: $out"
else
  say "could not pack the evidence into $out"
fi
exit "$rc"
