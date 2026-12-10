#!/usr/bin/env bash
set -euo pipefail

# The CI job whose files run: engine-uk, or engine-uk-after-merge. With a
# shard number after it, only that shard's files run, as each engine-uk leg in
# CI does. tools/ci_test_plan.py splits the files. A command substitution in an
# assignment stops the script when list-job fails, where `< <(...)` would
# leave pytest no file to run.
job="${1:-engine-uk}"
listing="$(
  uv run --no-sync python tools/ci_test_plan.py list-job "$job" ${2:+--shard "$2"}
)"
files=()
while IFS= read -r file; do files+=("$file"); done <<< "$listing"

# Keep country-engine execution serial so each process stays within its
# configured memory limit.
/usr/bin/time -v uv run --no-sync pytest "${files[@]}" \
  -v --tb=short --maxfail=1 --durations=25 -p no:cacheprovider \
  --shard-report "test-reports/$job.json"
