"""Why do mobile homes lose property tax, and which order mends it? Files already used only. usage: mobile.py <folder> <out.json>"""
import json
import sys

import holdout as H
import numpy as np
import pandas as pd
import rules
from tabulate import amounts, load

COSTS = ["property tax", "principal and interest", "home insurance", "mobile home costs"]
A, B = ["t", "snap", "st"], ["t", "st"]
P = [A + ["valf", "inc3", "old", "size"], A + ["valf", "inc3", "old"], A + ["valf", "inc3"], A + ["valf"], B + ["valf", "inc3"], B + ["valf"]]
TRY = {"now, 10": (rules.MOBILE, 10), "now, 5": (rules.MOBILE, 5), "now, 3": (rules.MOBILE, 3),
       "value before state, 10": (P + [B + ["val4"], ["t", "valf"], B, ["t"]], 10), "value before state, 5": (P + [B + ["val4"], ["t", "valf"], B, ["t"]], 5),
       "value before state, no val4, 5": (P + [["t", "valf"], B, ["t"]], 5)}


def main(folder, out):
    h = load(folder)
    h = h[h["TEN"].isin([1, 2]) & (h["BLD"] == 1)].reset_index(drop=True)
    a, k, w = amounts(h)[COSTS], rules.keys(h), h["WGTP"].to_numpy(float)
    k["val4"] = pd.cut(h["VALP"], [0, 5e4, 1.5e5, 3e5, 1e9], labels=False).fillna(-1).astype(int)
    v = h["VALP"].to_numpy(float)
    print(f"{len(h)} mobile homes; tax ${(w * a['property tax']).sum() / 1e9:.2f}bn; share of the tax by value under 100k, 300k, 600k, over:", [round(float((w * a['property tax'])[(v > lo) & (v <= hi)].sum() / (w * a['property tax']).sum()), 3) for lo, hi in ((0, 1e5), (1e5, 3e5), (3e5, 6e5), (6e5, 1e9))])
    r = {}
    for name, (levels, few) in TRY.items():
        H.FEW = few
        e, by = {c: [] for c in COSTS}, []
        for seed in range(41, 81):
            rng = np.random.default_rng(seed)
            hidden = rng.random(len(h)) < 0.1
            take, level = H.draw(k, w, pd.DataFrame({"hidden": hidden, "pool": ~hidden}), levels, rng)
            i = np.flatnonzero(hidden)
            t, ww = take[i], w[i]
            for c in COSTS:
                y = a[c].to_numpy()
                e[c].append((float(ww @ y[i]), float(ww @ y[t])))
            y = a["property tax"].to_numpy()
            by.append([[float((ww * (y[t] - y[i]))[(v[i] > lo) & (v[i] <= hi)].sum()), float((ww * (v[i] > lo) * (v[i] <= hi)).sum())] for lo, hi in ((0, 1e5), (1e5, 3e5), (3e5, 6e5), (6e5, 1e9))])
        z = {c: np.array(q) for c, q in e.items()}
        r[name] = {c: float(q[:, 1].sum() / q[:, 0].sum() - 1) for c, q in z.items()}
        gap = np.array(by)[:, :, 0].sum(axis=0) / z["property tax"][:, 0].sum()
        print(f"{name}: " + ", ".join(f"{c} {x:+.1%}" for c, x in r[name].items()) + f"; tax error by value band, points of the total: {[round(float(g) * 100, 1) for g in gap]}; one seed's spread {np.std(z['property tax'][:, 1] / z['property tax'][:, 0]):.1%}")
    json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
