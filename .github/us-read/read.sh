#!/usr/bin/env bash
set -euo pipefail
df -h / /mnt 2>/dev/null; nproc; free -g | head -2
U=https://huggingface.co/datasets/policyengine/populace-us/resolve/5d986da457223e7546cdee72e6d53ebf2aba4167/releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261218T153440Z/microcosm_us_2024_acs_local.h5
mkdir -p "$RUNNER_TEMP/data"; time curl -sSL --retry 5 -o "$RUNNER_TEMP/data/local.h5" "$U"
time echo "ea24fb002c04b19ae50055e0ed1ddc3b3e4f5635a385aceb4ba3054047b263c5  $RUNNER_TEMP/data/local.h5" | sha256sum -c
df -h /; cd tree; uv run --no-sync python "$GITHUB_WORKSPACE/.github/us-read/layout.py" "$RUNNER_TEMP/data/local.h5"
