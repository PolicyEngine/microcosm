#!/usr/bin/env bash
# Args: engine label, output folder.
set -uo pipefail
mkdir -p "$2"; here=$PWD/.github/us-ask
curl -fsSL --retry 3 -o "$RUNNER_TEMP/us.h5" https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5
sha256sum "$RUNNER_TEMP/us.h5" | cut -c1-16; cd tree
uv run --no-sync python "$here/national_law2.py" "$RUNNER_TEMP/us.h5" 35 5 "$2/law2-$1.json" 2>&1 | tee "$2/law2-$1.log"; exit "${PIPESTATUS[0]}"
