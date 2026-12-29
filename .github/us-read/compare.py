"""Compare two outputs of the match byte for byte. Prints counts, never a home's record. usage: compare.py ONE.csv TWO.csv"""
import csv, hashlib, sys
from collections import Counter

one, two = (open(p, "rb").read() for p in sys.argv[1:3])
for n, b in (("first", one), ("second", two)):
    print(n, hashlib.sha256(b).hexdigest(), len(b), "bytes", b.count(b"\n"), "lines")
print("BYTE FOR BYTE THE SAME" if one == two else "DIFFERENT")
if one != two:
    a, b = (list(csv.DictReader(x.decode().splitlines())) for x in (one, two))
    print("rows", len(a), len(b), "same header", list(a[0]) == list(b[0]))
    key = lambda r: (r["year"], r["h_seq"])  # noqa: E731
    other = {key(r): r for r in b}
    print("homes in one file only", len(set(map(key, a)) ^ set(other)))
    diff = Counter(c for r in a if key(r) in other for c in r if r[c] != other[key(r)].get(c))
    print("columns that differ, homes", dict(diff))
    first = Counter(next(c for c in r if r[c] != other[key(r)].get(c)) for r in a if key(r) in other and r != other[key(r)])
    print("first column that differs, homes", dict(first))
sys.exit(one != two)
