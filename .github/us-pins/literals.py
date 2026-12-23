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
