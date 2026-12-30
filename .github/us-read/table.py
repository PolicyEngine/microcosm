"""What the reference holds, beside a second count of the same homes written without the build's code. Public Census file."""
import base64, gzip, json, sys
from zipfile import ZipFile
import pandas as pd
from microcosm.build.us_runtime import heating_cost as c
t = c.reference(); r = t.reset_index()
meta = json.loads(c.REFERENCE.with_suffix(".json").read_text())
unknown = meta.pop("unknown_and_occupied_by_state"); print(meta); print("states", len(unknown), "unknown homes", sum(v["sum"] for v in unknown.values()), "of", sum(v["size"] for v in unknown.values()))
print("rows", len(r), "cells under 50 homes", int((r[(r.state > 0) & (r.building > 0)]["count"] < 50).sum()), "of", int(((r.state > 0) & (r.building > 0)).sum()))
us = r[(r.state == 0)]; print("homes", int(us["count"].sum()), "weighted", int(us.weight.sum()))
use = ["TYPEHUGQ", "NP", "HFL", "ELEFP", "GASFP", "FULFP", "BLD", "TEN", "FS", "WGTP", "STATE", "ST"]
rows = []
with ZipFile(sys.argv[1]) as z:
    for name in ("psam_husa.csv", "psam_husb.csv"):
        for h in pd.read_csv(z.open(name), usecols=lambda k: k in use, chunksize=200_000):
            h = h[(h.TYPEHUGQ == 1) & (h.NP > 0)]
            st = h["STATE" if "STATE" in h else "ST"]
            for a in zip(st, h.TEN, h.FS, h.HFL, h.ELEFP, h.GASFP, h.FULFP, h.WGTP): rows.append(a)
def pays(f, e, g, o):
    if f in (1, 2) and (g == 4 or (g == 2 and e == 3)): return True
    if f == 2 and g == 3 and o == 3: return True
    if f in (3, 7): return e == 3
    return f in (4, 5, 6, 8) and o == 3
tot = {}
for s, ten, fs, f, e, g, o, w in rows:
    y = pays(f, e, g, o); z = y or e == 3
    for k in ((s, ten, fs), ("US", ten, fs)):
        x = tot.setdefault(k, [0, 0, 0, 0]); x[0] += 1; x[1] += w; x[2] += w * y; x[3] += w * z
bad = 0
for (s, ten, fs), (n, w, a, b) in tot.items():
    x = t.loc[(0 if s == "US" else int(s), int(ten), 0, int(fs))]
    bad += abs(x["count"] - n) > 0 or abs(x.weight - w) > 0 or abs(x.heating - a / w) > 1e-9 or abs(x.heating_or_electricity - b / w) > 1e-9
print("cells compared", len(tot), "different", bad)
name = {1: "mortgage", 2: "outright", 3: "rented", 4: "no rent"}
for fs in (1, 2):
    for ten in (1, 2, 3, 4):
        n, w, a, b = tot[("US", ten, fs)]; print(f"SNAP {'yes' if fs == 1 else 'no '} {name[ten]:9} homes {n:8,} weighted {w:12,} heating {a / w:.3f} heating or electricity {b / w:.3f}")
for fs in (1, 2):
    s = [tot[("US", k, fs)] for k in (1, 2, 3, 4)]; w = sum(x[1] for x in s); print("SNAP", fs, "all", round(sum(x[2] for x in s) / w, 4), round(sum(x[3] for x in s) / w, 4))
state = {}
for (s, ten, fs), (n, w, a, b) in tot.items():
    if s != "US" and fs == 1: x = state.setdefault(s, [0, 0, 0]); x[0] += w; x[1] += a; x[2] += b
print("SNAP homes by state, heating / heating or electricity:", " ".join(f"{int(s)}:{x[1] / x[0]:.2f}/{x[2] / x[0]:.2f}" for s, x in sorted(state.items())))
print("TABLE", base64.b64encode(gzip.compress(c.REFERENCE.read_bytes(), mtime=0)).decode())
assert not bad
