"""Try other fallback rules on files that are already used (2023, 2024). Owned homes. usage: explore.py <folder> <out.json>"""
import json
import sys

import holdout as H
import numpy as np
import pandas as pd
from tabulate import amounts, load

COSTS = ["property tax", "principal and interest", "home insurance", "association fees"]
A, B = ["t", "b3", "snap", "st"], ["t", "b3", "st"]
NOW = H.RULES["the same with SNAP"]
V1 = [A + ["val", "inc3", "old", "size"], A + ["val", "inc3", "old"], A + ["val", "inc3"], A + ["val"], B + ["val", "inc3"], B + ["val"], A + ["val3"], B + ["val3"], B, ["t", "b3"], ["t"]]
fine = lambda levels: [["valf" if x == "val" else x for x in lv] for lv in levels]  # noqa: E731
RULES = {"now, 30 donors": (NOW, 30), "now, 10 donors": (NOW, 10), "value kept before SNAP, 30": (V1, 30), "value kept before SNAP, 15": (V1, 15), "value kept before SNAP, 10": (V1, 10),
         "finer low values, 30": (fine(V1), 30), "finer low values, 15": (fine(V1), 15), "finer low values, 10": (fine(V1), 10)}


def main(folder, out):
    h = load(folder)
    h = h[h["TEN"].isin([1, 2])].reset_index(drop=True)
    a, k, w = amounts(h)[COSTS], H.keys(h), h["WGTP"].to_numpy(float)
    k["valf"] = pd.cut(h["VALP"], [0, 2e4, 5e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5, 8e5, 1.2e6, 1e9], labels=False).fillna(-1).astype(int)
    income, st = (h["HINCP"] * h["ADJINC"] / 1e6).to_numpy(), k["st"].to_numpy()
    old, snap, b3 = k["old"].to_numpy() == 1, k["snap"].to_numpy() == 1, k["b3"].to_numpy()
    pop = pd.Series(w).groupby(st).sum().sort_values()
    groups = {"all owners": np.ones(len(h), bool), "with a loan": h["TEN"].eq(1).to_numpy(), "outright": h["TEN"].eq(2).to_numpy(), "with SNAP": snap, "65+": old, "65+, under $50,000": old & (income < 5e4),
              "mobile homes": b3 == 0, "2 or more homes": b3 == 2, "$1.2m or more": h["VALP"].to_numpy() >= 1.2e6, "ten smallest states": np.isin(st, pop.index[:10])}
    r = {}
    for name, (levels, few) in RULES.items():
        H.FEW = few
        err = {g: {c: [] for c in COSTS} for g in groups}
        reuse, same, spread = [], [], []
        for seed in range(21, 27):
            rng = np.random.default_rng(seed)
            hidden = rng.random(len(h)) < 0.1
            take, _ = H.draw(k, w, pd.DataFrame({"hidden": hidden, "pool": ~hidden}), levels, rng)
            i = np.flatnonzero(hidden)
            t, v = take[i], w[i]
            reuse.append(int(np.bincount(t).max()))
            same.append(float(v[st[i] == st[t]].sum() / v.sum()))
            spread.append(len(np.unique(t)) / len(t))
            for g, m in groups.items():
                m = m[i]
                for c in COSTS:
                    y = a[c].to_numpy()
                    x = np.average(y[i][m], weights=v[m])
                    if x:
                        err[g][c].append(float(np.average(y[t][m], weights=v[m]) / x - 1))
        r[name] = {"most used": max(reuse), "same state": float(np.mean(same)), "different donors": float(np.mean(spread)), "groups": {g: {c: [float(np.mean(e)), float(np.std(e, ddof=1) / len(e) ** .5)] for c, e in cs.items() if e} for g, cs in err.items()}}
        flat = [(abs(e), g, c) for g, cs in r[name]["groups"].items() for c, (e, _) in cs.items() if c != "association fees"]
        print(f"## {name}: worst three {[(g, c, round(e, 3)) for e, g, c in sorted(flat, reverse=True)[:3]]}; mean of all {np.mean([e for e, _, _ in flat]):.4f}; most used {max(reuse)}, same state {np.mean(same):.4f}")
        for g in ("with SNAP", "mobile homes", "65+, under $50,000", "$1.2m or more"):
            print("   ", g, {c: f"{e:+.1%} (se {s:.1%})" for c, (e, s) in r[name]["groups"][g].items()})
    json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
