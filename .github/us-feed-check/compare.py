"""Every target keeps its name, order and value. Which other fields differ is counted, not judged. usage: compare_both.py BASE THIS"""
import collections, json, sys
base, this = ([json.loads(l) for l in open(p)] for p in sys.argv[1:3])
key = lambda r: (r["part"], r["name"])
bad = [("rows", len(base), len(this))] if list(map(key, base)) != list(map(key, this)) else []
other = collections.Counter()
for a, b in zip(base, this):
    if a["value"] != b["value"]: bad.append((key(a), a["value"], b["value"]))
    for f in a:
        if f == "metadata":
            for m in a[f].keys() | b[f].keys():
                if a[f].get(m) != b[f].get(m): other[a["part"], "metadata." + m] += 1
        elif a[f] != b[f]: other[a["part"], f] += 1
print(collections.Counter(r["part"] for r in base)); print("other fields that differ:", *sorted(other.items()), sep="\n  ")
print("RESULT", "every target keeps its name, order and value" if not bad else f"{len(bad)} differ", *bad[:12], sep="\n  "); sys.exit(bool(bad))
