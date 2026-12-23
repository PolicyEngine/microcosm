"""Which formula variables differ between two engines on the same synthetic households, and in which states. Usage: values_diff.py OLD.pkl NEW.pkl OUT.json"""
import json, pickle, sys
import numpy as np
o, n = (pickle.load(open(p, "rb")) for p in sys.argv[1:3])
out = {"only_old": sorted({k[0] for k in o["values"]} - {k[0] for k in n["values"]}), "only_new": sorted({k[0] for k in n["values"]} - {k[0] for k in o["values"]}),
       "errors_old": o["errors"], "errors_new": n["errors"], "changed": {}}
S = len(o["states"]); where = lambda h: f'{o["shapes"][(h - 1) // S]}/{o["states"][(h - 1) % S]}'
for k in sorted(o["values"].keys() & n["values"].keys(), key=str):
    a, b = o["values"][k], n["values"][k]
    if a.shape != b.shape: out["changed"][f"{k[0]}@{k[1]}"] = {"shape": [a.shape, b.shape]}; continue
    if a.dtype.kind in "OUSb" or b.dtype.kind in "OUSb": d = a.astype(str) != b.astype(str)
    else:
        x, y = a.astype(float), b.astype(float); d = ~((x == y) | (np.isnan(x) & np.isnan(y))) & ~(np.abs(x - y) <= 1e-4 * np.maximum(1, np.abs(x)))
    if d.any():
        i = np.flatnonzero(d); homes = o["home"][o["entity"][k[0]]][i]
        out["changed"][f"{k[0]}@{k[1]}"] = {"rows": int(d.sum()), "entity": o["entity"][k[0]], "examples": [[where(int(h)), str(a[j])[:20], str(b[j])[:20]] for j, h in list(zip(i, homes))[:12]], "states": sorted({o["states"][(int(h) - 1) % S] for h in homes})}
json.dump(out, open(sys.argv[3], "w"), indent=1); print("compared", len(o["values"].keys() & n["values"].keys()), "changed", len(out["changed"]), "only old", len(out["only_old"]), "only new", len(out["only_new"]), "errors", len(o["errors"]), len(n["errors"]))
