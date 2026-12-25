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
# The population rows need the PUMA ladder: one public file, checked by its hash.
ladder="$RUNNER_TEMP/us_puma_ladder_2020.npz"
step f0-ladder curl -sSfL --max-time 120 -o "$ladder" https://huggingface.co/datasets/policyengine/populace-us-staging/resolve/main/inputs/us-puma-ladder/39a2ab2a/us_puma_ladder_2020.npz
echo "39a2ab2abeab07a88362af7ab2940e0e1d50a297c919e4bbc6fb65bab51147d8  $ladder" | sha256sum -c - || exit 1
export MICROCOSM_US_PUMA_LADDER_ARTIFACT=$ladder
step f1-write-here uv run --no-sync python tools/compare_us_target_registries.py write --feed "$path" --out "$out/here.jsonl.gz"
step f2-write-main uv run --no-sync --project "$base" --directory "$base" python tools/compare_us_target_registries.py write --feed "$path" --out "$out/main.jsonl.gz"
step f3-compare uv run --no-sync python tools/compare_us_target_registries.py compare "$out/main.jsonl.gz" "$out/here.jsonl.gz" --out "$out/compare.json" --markdown "$out/compare.md"
step f4-parity uv run --no-sync python tools/build_us_target_parity_manifest.py
git diff > "$out/parity.patch"; git diff --stat | tee -a "$out/feed-summary.txt"
step f6-pins uv run --no-sync python "$here/feed_pins.py"
grep "^MOVED" "$out/f6-pins.txt" | cut -c1-300 | tee -a "$out/feed-summary.txt"
# Two passes: read the live versions with population rows, write them in, and run the same test again.
sets=packages/microcosm-build/tests/engine_free/us/test_us_target_sets.py
uv run --no-sync pytest "$sets" -k ladder_population --tb=short -p no:cacheprovider > "$out/f7-ladder-before.txt" 2>&1; echo "f7-ladder-before rc $?" | tee -a "$out/feed-summary.txt"
uv run --no-sync python - "$out/f7-ladder-before.txt" "$sets" <<'PY' | tee -a "$out/feed-summary.txt"
import re, sys
log, path = open(sys.argv[1]).read(), sys.argv[2]; text = open(path).read()
for name in ("PINNED_LOCAL_WITH_POPULATION", "PINNED_LOCAL_WITH_AGE_AND_POPULATION"):
    old = re.search(rf'^{name} = \((\d[\d_]*), "(\w+)"\)$', text, re.M); n, v = int(old[1].replace("_", "")), old[2]
    live = set(re.findall(rf"\((\d+), '(\w+)'\) == \({n}, '{v}'\)", log))
    if not live: print("same" if "failed" not in log else "BY HAND", name, n, v); continue
    (m, w), = live; print("MOVED", name, n, v, "live", m, w); text = text.replace(old[0], f'{name} = ({int(m):_}, "{w}")')
open(path, "w").write(text)
PY
step f7-ladder-after uv run --no-sync pytest "$sets" -k ladder_population --tb=short -p no:cacheprovider
git diff -- "$sets" > "$out/ladder.patch"
plan() { uv run --no-sync python tools/ci_test_plan.py list "$1"; }
reads='MICROCOSM_US_CHRONICLE_|build_us_target_parity_manifest'
files="$(plan engine-free-us | xargs grep -lE "$reads|pinned_feed") $(plan engine-free-shared | xargs grep -lE "$reads")"
step f5-tests uv run --no-sync pytest $files -n 2 --dist loadfile --tb=short -rfEs -p no:cacheprovider
grep -E "^(FAILED|ERROR)|passed|failed" "$out/f5-tests.txt" | cut -c1-600 | tee -a "$out/feed-summary.txt"
exit "$bad"
