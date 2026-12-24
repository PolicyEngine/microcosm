#!/usr/bin/env bash
# usage: run.sh <module>
set -euo pipefail
B=https://huggingface.co/datasets/policyengine/populace-us/resolve/03f441158180d89646a2c0c20df16aa959bd8284/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z
mkdir -p "$RUNNER_TEMP/out"; cd "$RUNNER_TEMP"
curl -sSL --retry 5 --retry-all-errors -o national.h5 "$B/microcosm_us_2024.h5"; curl -sSL --retry 5 --retry-all-errors -o calibration.npz "$B/microcosm_us_2024_calibration.npz"
printf '%s  %s\n' e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864 national.h5 6a367e4a339743d61f99f3ac575c71ee1658c4a021d13cb6531d059858a08b22 calibration.npz | sha256sum -c --quiet
cd "$GITHUB_WORKSPACE/tree"; /usr/bin/time -v uv run --no-sync python "$GITHUB_WORKSPACE/.github/us-read/weeks_rule.py" "$1" "$RUNNER_TEMP/national.h5" "$RUNNER_TEMP/calibration.npz" "$RUNNER_TEMP/out/$1.json"
