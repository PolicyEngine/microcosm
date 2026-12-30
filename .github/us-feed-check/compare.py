"""Compare three lists: start commit, this commit without the setting, this commit with it."""
import collections, json, sys
start, off, on = (([json.loads(l) for l in open(p)]) for p in sys.argv[1:4])
MEASURES = {"ctc_amount": (80775519000, 81715105000), "ctc_claims": (37235545, 37467560), "actc_amount": (33487334000, 32679797000), "actc_claims": (16637874, 16815230)}
bad = 0
def check(ok, text):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", text)
check(start == off, f"without the setting every row equals the start commit's ({len(start)} rows)")
key = lambda r: (r["part"], r["name"])
A, B = {key(r): r for r in off}, {key(r): r for r in on}
check(len(A) == len(off) and list(map(key, off)) == list(map(key, on)), "same names in the same order")
moved = collections.defaultdict(list)
wrong = []
for k, a in A.items():
    b = B[k]; m = a["metadata"].get("source_measure_id")
    if m in MEASURES and a.get("family") == "irs_soi":
        n, d = MEASURES[m]; old = float(a["metadata"].get("aging_factor") or 1)
        want = a["value"] / old * n / d
        if abs(b["value"] - want) > 1e-9 * abs(want): wrong.append((k, a["value"], b["value"], want))
        moved[k[0], m, a["metadata"].get("ledger_geography_level"), str(a["metadata"].get("source_period")), round(old, 6)].append(b["value"] / a["value"] if a["value"] else None)
        if any(a[f] != b[f] for f in a if f not in ("value", "se", "metadata", "adjustments", "notes", "tolerance")): wrong.append((k, "other field", [f for f in a if a[f] != b[f]]))
    elif a != b:
        wrong.append((k, "moved though it isn't a credit row", [f for f in a if a[f] != b[f]]))
check(not wrong, f"credit rows move by their own factor and nothing else moves: {len(wrong)} wrong"); print(*wrong[:10], sep="\n")
for k, v in sorted(moved.items(), key=str): print("  ", k, len(v), "new over old", sorted({round(x, 6) for x in v if x is not None}))
def sums(rows):
    state, parts = {}, collections.Counter()
    for r in rows:
        m = r["metadata"]
        if r["part"] != "selected" or m.get("source_measure_id") not in MEASURES or r.get("family") != "irs_soi": continue
        g = str(m.get("ledger_geography_id")); cell = (m["source_measure_id"], tuple(sorted((k, str(v)) for k, v in m.items() if k.startswith("ledger_filter_") and "geo" not in k and "district" not in k and "state" not in k)))
        if m.get("ledger_geography_level") == "state": state[g[-2:], cell] = r["value"]
        elif m.get("ledger_geography_level") == "congressional_district": parts[g[-4:-2], cell] += r["value"]
    return {k: parts[k] / v for k, v in state.items() if k in parts and v}
a, b = sums(off), sums(on)
check(a.keys() == b.keys() and len(a) > 0 and max(abs(a[k] - b[k]) for k in a) < 1e-9, f"districts over their state are as before, {len(a)} pairs; range {min(b.values()):.6f} to {max(b.values()):.6f}" if a else "no pairs")
sys.exit(bool(bad))
