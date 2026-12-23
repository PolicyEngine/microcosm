#!/usr/bin/env bash
# Args: engine label, output folder. The old engine has nothing to do here.
set -uo pipefail
mkdir -p "$2"; here=$PWD/.github/us-ask; [[ $1 == new ]] || { echo skipped > "$2/skipped.txt"; exit 0; }
cd tree; uv run --no-sync python "$here/core_spm.py" "$here/core_all.py" "$2/core-spm.json" 2>&1 | tee "$2/core-spm.log"; exit "${PIPESTATUS[0]}"
