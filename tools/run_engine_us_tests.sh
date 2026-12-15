#!/usr/bin/env bash
set -euo pipefail

# With a shard number, run that shard's files, as each engine-us leg in CI
# does; with none, every engine-us file. tools/ci_test_plan.py splits the files.
/usr/bin/time -v uv run --no-sync python \
  -m tools.run_engine_test_categories ${1:+--shard "$1"} \
  --test-reports test-reports \
  --json-report engine-us-timings.json \
  --markdown-report engine-us-timings.md
