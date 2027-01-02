"""On January's whole US target lists: only the three retirement lines name other model columns than before, and nothing else moves. The local build's check takes every row of this commit and refuses the old ones. usage: compare_lines.py BASE THIS"""
import collections, json, sys
sys.path.insert(0, "tools")
import us_acs_local_cd_surface as surface
LINES = {"taxable_pension_income", "total_pension_income", "ira_distributions"}
base, this = ([json.loads(l) for l in open(p)] for p in sys.argv[1:3])
key = lambda r: (r["part"], r["name"])
bad = [("rows", len(base), len(this))] if list(map(key, base)) != list(map(key, this)) else []
moved = collections.Counter()
def refused(row):
    try: surface.refuse_targets_of_older_code([row["metadata"]], where="saved")
    except SystemExit: return True
    return False
for a, b in zip(base, this):
    line = a["metadata"].get("source_variable") if a["metadata"].get("materializer") == "irs_soi_slice" else None
    fields = {f for f in a if f != "metadata" and a[f] != b[f]} | {"metadata." + m for m in a["metadata"].keys() | b["metadata"].keys() if a["metadata"].get(m) != b["metadata"].get(m)}
    if fields: moved[a["part"], line, *sorted(fields)] += 1
    if fields != ({"metadata.base_variable", "metadata.base_variables"} if line in LINES else set()): bad.append((key(a), sorted(fields)))
    if refused(b): bad.append((key(b), "this commit's own row refused"))
    if refused(a) != (line in LINES): bad.append((key(a), "the old row", "refused" if refused(a) else "taken"))
print(collections.Counter(r["part"] for r in base)); print("rows that name other columns:", *sorted(moved.items(), key=str), sep="\n  ")
if not moved: bad.append("no retirement row found")
print("RESULT", "as expected" if not bad else f"{len(bad)} wrong", *bad[:12], sep="\n  "); sys.exit(bool(bad))
