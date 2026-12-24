"""Set the counts that no tool writes: the producer input rows in inventory_coverage.py. Prints each node's count, so the change can be explained by name."""
import pathlib, re
from microcosm.build.us_runtime.us_late_producer_registry import CANONICAL_US_LATE_PRODUCER_REGISTRY as live
total = sum(len(row.inputs) for row in live.values())
for name in sorted(live): print(len(live[name].inputs), name)
print("total", total)
path = pathlib.Path("packages/microcosm-build/src/microcosm/build/spec_engine/inventory_coverage.py"); text = path.read_text()
text, a = re.subn(r"(input row count differs\": input_count == )\d+", rf"\g<1>{total}", text)
text, b = re.subn(r"(expected=\{\"rows\": )\d+(, \"relation\": \"source rows preserved exactly\"\})", rf"\g<1>{total}\g<2>", text)
# (0, 0): the clauses read EXPECTED_INVENTORY_COUNTS, which the repin tool writes.
assert (a, b) in {(1, 1), (0, 0)}, (a, b); path.write_text(text); print("changed", a + b, "literals")
# The three legacy files' own hashes: the generator refuses to start while one is stale, and the tool that writes them runs after it.
import hashlib
tool = pathlib.Path("tools/generate_us_bundle_from_constants.py")
places = [tool, pathlib.Path("test_support/microcosm_build/us_spec_bundle.py"), pathlib.Path("packages/microcosm-build/tests/engine_free/us/test_us_bundle_core_contracts.py")]
for name in ("source_stages.json", "support_spine.json", "take_up_contract.json"):
    old = re.search(rf'"{name}": \(\s*[\'"]([0-9a-f]{{64}})', tool.read_text())[1]
    new = hashlib.sha256(pathlib.Path("packages/microcosm-build/src/microcosm/build/us", name).read_bytes()).hexdigest()
    if new == old: continue
    for place in places: print(name, old[:8], "->", new[:8], place.name, place.read_text().count(old)); place.write_text(place.read_text().replace(old, new))
