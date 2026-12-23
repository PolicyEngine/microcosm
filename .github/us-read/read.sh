#!/usr/bin/env bash
# usage: run.sh <name> <path under releases> <sha256>
set -euo pipefail
h5=$RUNNER_TEMP/state.h5; mkdir -p "$RUNNER_TEMP/out"; df -h "$RUNNER_TEMP" | tail -1
curl -sSL --retry 5 --retry-all-errors -o "$h5" "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-local/$2"
echo "$3  $h5" | sha256sum -c --quiet
curl -sSL --retry 5 -o "$RUNNER_TEMP/census.csv" https://raw.githubusercontent.com/PolicyEngine/child-poverty-impact-dashboard/15c0f27b2f0d3a43db0242aab0862d7590e37da0/analysis/state_audit/targets/census_pep_v2025_state_single_age.csv
uv run --no-project --with h5py==3.16.0 --with numpy==2.4.6 python .github/us-read/bars.py "$h5" "$RUNNER_TEMP/census.csv" "$1" "$RUNNER_TEMP/out/$1.json"
