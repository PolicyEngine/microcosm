#!/usr/bin/env bash
set -euo pipefail
here=$GITHUB_WORKSPACE/.github/us-read; read -r URL SHA BLOCKS < "$here/file.txt"
mkdir -p "$RUNNER_TEMP/in" "$RUNNER_TEMP/blocks"; uv venv -q --python 3.14 "$RUNNER_TEMP/env"; uv pip install -q --python "$RUNNER_TEMP/env/bin/python" $PINS
curl -sSL --retry 5 -o "$RUNNER_TEMP/in/local.h5" "$URL"; echo "$SHA  $RUNNER_TEMP/in/local.h5" | sha256sum -c --quiet; echo "hash pass"
"$RUNNER_TEMP/env/bin/python" "$here/cut.py" "$RUNNER_TEMP/in/local.h5" "$RUNNER_TEMP/blocks" "$BLOCKS"; du -sh "$RUNNER_TEMP/blocks"
