#!/usr/bin/env bash
# usage: run.sh <calibrated|equal> <name> [all]
set -euo pipefail
h5=$RUNNER_TEMP/national.h5; mkdir -p "$RUNNER_TEMP/out"
curl -sSL --retry 5 --retry-all-errors -o "$h5" https://huggingface.co/datasets/policyengine/populace-us/resolve/03f441158180d89646a2c0c20df16aa959bd8284/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5
echo "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864  $h5" | sha256sum -c --quiet
cd tree; uv run --no-sync python "$GITHUB_WORKSPACE/.github/us-read/cs_draw.py" "$h5" "$1" "$RUNNER_TEMP/out/$2.json" "${@:3}"
