#!/usr/bin/env bash
# Args: engine label, output folder.
set -uo pipefail
mkdir -p "$2"; here=$PWD/.github/us-ask; cd tree
uv run --no-sync python "$here/branch_check.py" "$here/core_all.py" "$2/branch-check-$1.json" 2>&1 | tee "$2/branch-check-$1.log"; exit "${PIPESTATUS[0]}"
