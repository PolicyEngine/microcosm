"""On a throwaway tree only: put 2.239.23 back in the two probe reasons that this move changed. The smoke digest must then be 7efb489a..., the one recorded for 2.239.23."""
P = "packages/microcosm-build/src/microcosm/build/us/release_input_coverage_manifest.json"
t = open(P, encoding="utf-8").read()
for new in ("employer-premium total. In 2.247.2 its only other reader", "signal gate. In PolicyEngine-US 2.247.2 only"):
    assert t.count(new) == 1, (new, t.count(new)); t = t.replace(new, new.replace("2.247.2", "2.239.23"))
open(P, "w", encoding="utf-8").write(t); print("two reasons put back")
