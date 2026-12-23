#!/usr/bin/env bash
# Compile the targets from the pinned feed here and on main, compare them, then run the tests that read the feed.
set -uo pipefail
here=.github/us-pins; out=$PWD/us-pins-out; mkdir -p "$out"; bad=0; feeds=$RUNNER_TEMP/feeds; base=$RUNNER_TEMP/base
step() {
  local name=$1; shift; local t=$SECONDS
  "$@" > "$out/$name.txt" 2>&1; local rc=$?
  echo "$name rc $rc $((SECONDS - t))s" | tee -a "$out/feed-summary.txt"
  if ((rc)); then bad=1; tail -30 "$out/$name.txt"; fi
}
path="$(PYTHONPATH=tools uv run --no-sync python -c 'import build_us_target_parity_manifest as m; print(m.DEFAULT_FEED_PATH)')"
mkdir -p "$(dirname "$path")"; mv "$feeds/us-chronicle_feed/consumer_facts.jsonl" "$path"
county="$feeds/us-chronicle_county_facts/consumer_facts.jsonl"; test -s "$path" && test -s "$county" || exit 1
export MICROCOSM_US_CHRONICLE_FACTS=$path MICROCOSM_US_CHRONICLE_COUNTY_FACTS=$county
step f1-write-here uv run --no-sync python tools/compare_us_target_registries.py write --feed "$path" --out "$out/here.jsonl.gz"
step f2-write-main uv run --no-sync --project "$base" --directory "$base" python tools/compare_us_target_registries.py write --feed "$path" --out "$out/main.jsonl.gz"
step f3-compare uv run --no-sync python tools/compare_us_target_registries.py compare "$out/main.jsonl.gz" "$out/here.jsonl.gz" --out "$out/compare.json" --markdown "$out/compare.md"
step f4-parity uv run --no-sync python tools/build_us_target_parity_manifest.py
git diff > "$out/parity.patch"; git diff --stat | tee -a "$out/feed-summary.txt"
step f6-pins uv run --no-sync python "$here/feed_pins.py"
grep "^MOVED" "$out/f6-pins.txt" | cut -c1-300 | tee -a "$out/feed-summary.txt"
plan() { uv run --no-sync python tools/ci_test_plan.py list "$1"; }
reads='MICROCOSM_US_CHRONICLE_|build_us_target_parity_manifest'
files="$(plan engine-free-us | xargs grep -lE "$reads|pinned_feed") $(plan engine-free-shared | xargs grep -lE "$reads")"
step f5-tests uv run --no-sync pytest $files -n 2 --dist loadfile --tb=short -rfEs -p no:cacheprovider
grep -E "^(FAILED|ERROR)|passed|failed" "$out/f5-tests.txt" | cut -c1-600 | tee -a "$out/feed-summary.txt"
exit "$bad"
