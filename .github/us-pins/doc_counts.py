"""Print what docs/us-multispine-operator-ordering.md states: the late schedule's hashes, and each producer's inputs. Reads only."""
from microcosm.build.us_runtime import us_late_producer_registry as g
from microcosm.build.us_runtime.us_late_overlap_ownership import us_late_overlap_ownership_receipt
s = g.us_late_producer_schedule_receipt()
print("schedule", s.get("schedule_sha256") or s["schedule"].get("schedule_sha256"), "payload", s["payload_sha256"], "version", s["schema_version"])
o = us_late_overlap_ownership_receipt(); print("ownership", len(o["ownership"]), o["sha256"])
R = g.CANONICAL_US_LATE_PRODUCER_REGISTRY; S = g.CANONICAL_US_LATE_PRODUCER_SCHEDULE
print("producers", len(R), "edges", len(S.edges), "waves", len(S.waves))
for name, c in R.items():
    print(name, "inputs", len(c.inputs), "outputs", len(c.outputs), "optional", sum(bool(getattr(i, "optional", False)) for i in c.inputs), "from_primary", sum(i.producing_stage == "primary_puf_qrf" for i in c.inputs))
print("--- primary inventory")
for r in g.US_LATE_PRIMARY_PUF_INPUT_INVENTORY.requirements:
    print(r.label, "| opt" if r.optional else "|", " or ".join("+".join(f"{c.entity}.{c.column}" for c in a) for a in r.alternatives))
