#!/usr/bin/env bash
# usage: run.sh <name> <path under releases> <sha256>. The scripts are PolicyEngine/us-model-version-drift's at 3eb0b0e6f2, unchanged.
set -euo pipefail
h5=$RUNNER_TEMP/state.h5; mkdir -p "$RUNNER_TEMP/out"
curl -sSL --retry 5 --retry-all-errors -o "$h5" "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-local/$2"
echo "$3  $h5" | sha256sum -c --quiet
R="uv run --no-project --with h5py==3.16.0 --with numpy==2.5.5 --with pandas==3.1.2 --with tables==3.11.1 python -B -u .github/us-read"
$R/by_state.py --selftest; $R/by_state.py "$h5" "$RUNNER_TEMP/out/$1.csv" | tee "$RUNNER_TEMP/out/$1.txt"
