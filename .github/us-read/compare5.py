"""Compare the five files of both programs byte for byte. Prints hashes, sizes and counts, never a home's record. usage: compare5.py ONE TWO"""
import csv, hashlib, sys
from collections import Counter
from pathlib import Path

WANT = "ba0ac60c3f61ec7021d6d5db6245d0ebb2cac11ae9bd7afa984b69489bb68810"  # homes.csv of both programs on 29 December (run 52619101309)
one, two = map(Path, sys.argv[1:3])
bad = 0
names = sorted({p.name for d in (one, two) for p in d.iterdir()})
if names != ["counts.csv", "donors.csv", "factors.csv", "homes.csv", "places.csv"]:
    print("FILES", names); bad = 1
for name in names:
    x, y = ((d / name).read_bytes() if (d / name).exists() else b"" for d in (one, two))
    print(name, "SAME" if x == y else "DIFFERENT", hashlib.sha256(x).hexdigest(), len(x), "bytes", x.count(b"\n"), "lines")
    if x != y:
        bad = 1
        a, b = (list(csv.reader(z.decode().splitlines())) for z in (x, y))
        print("  rows", len(a), len(b), "header same", a[:1] == b[:1], "columns that differ", dict(Counter(a[0][i] for r, s in zip(a, b) if len(r) == len(s) == len(a[0]) for i in range(len(r)) if r[i] != s[i])))
got = hashlib.sha256((one / "homes.csv").read_bytes()).hexdigest()
print("homes.csv is", "the file of 29 December" if got == WANT else "ANOTHER FILE THAN ON 29 DECEMBER"); bad |= got != WANT
print((one / "counts.csv").read_text()); print((one / "factors.csv").read_text())
print("ALL THE SAME" if not bad else "NOT THE SAME"); sys.exit(bad)
