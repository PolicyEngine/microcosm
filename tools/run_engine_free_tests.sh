#!/usr/bin/env bash
set -euo pipefail

# With a shard number, run that shard's files, as each engine-free leg in CI
# does; with none, every engine-free file. tools/ci_test_plan.py splits the
# files. A command substitution in an assignment stops the script when
# list-job fails, where `< <(...)` would leave pytest no file to run.
listing="$(
  uv run --no-sync python tools/ci_test_plan.py list-job engine-free ${1:+--shard "$1"}
)"
files=()
while IFS= read -r file; do files+=("$file"); done <<< "$listing"

/usr/bin/time -v uv run --no-sync pytest "${files[@]}" \
  -n 4 --dist loadfile -v --tb=short --maxfail=1 \
  --durations=25 -p no:cacheprovider --freeze-objects-between-files \
  --shard-report test-reports/engine-free.json
