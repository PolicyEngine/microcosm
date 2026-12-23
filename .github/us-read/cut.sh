#!/usr/bin/env bash
set -euo pipefail
here=$GITHUB_WORKSPACE/.github/us-read; B=https://huggingface.co/datasets/policyengine/populace-us/resolve/5d986da457223e7546cdee72e6d53ebf2aba4167/releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261218T153440Z
df -h / | tail -1; mkdir -p "$RUNNER_TEMP/in" "$RUNNER_TEMP/blocks" "$RUNNER_TEMP/keep" "$RUNNER_TEMP/out"
uv venv -q --python 3.14 "$RUNNER_TEMP/env"; uv pip install -q --python "$RUNNER_TEMP/env/bin/python" $PINS
"$RUNNER_TEMP/env/bin/python" "$here/check_fill.py"
curl -sSL --retry 5 -o "$RUNNER_TEMP/in/local.h5" "$B/microcosm_us_2024_acs_local.h5"
echo "ea24fb002c04b19ae50055e0ed1ddc3b3e4f5635a385aceb4ba3054047b263c5  $RUNNER_TEMP/in/local.h5" | sha256sum -c --quiet && echo "hash pass"
curl -sSL --retry 5 -o "$RUNNER_TEMP/in/diag.json" "$B/calibration_diagnostics.json"
"$RUNNER_TEMP/env/bin/python" "$here/diag.py" "$RUNNER_TEMP/in/diag.json" "$RUNNER_TEMP/keep/diag.json"
"$RUNNER_TEMP/env/bin/python" "$here/cut.py" "$RUNNER_TEMP/in/local.h5" "$RUNNER_TEMP/blocks"
mv "$RUNNER_TEMP/blocks/households.parquet" "$RUNNER_TEMP/keep/"; cp "$RUNNER_TEMP/blocks/cut.json" "$RUNNER_TEMP/keep/"
du -sh "$RUNNER_TEMP/blocks" "$RUNNER_TEMP/keep"; bash "$here/seal.sh" "$RUNNER_TEMP/keep" "$RUNNER_TEMP/out/households.tar.cms"
