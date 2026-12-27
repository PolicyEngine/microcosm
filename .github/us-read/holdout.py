"""Hide the housing costs of one home in ten, draw them from the others, and compare. Public ACS 2024 only.

A drawn home may use only what the Current Population Survey also asks: tenure with loan, state, value, building, income, size, age, SNAP.
usage: holdout.py <folder with psam_hus*.csv> <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd
from tabulate import amounts, load

FEW = 30


def keys(h):
    k = pd.DataFrame(index=h.index)
    k["t"] = h["TEN"].astype(int)
    k["t2"] = h["TEN"].isin([1, 2]).astype(int)
    k["st"] = h["STATE"].astype(int)
    band = lambda x, cuts: pd.cut(x, cuts, labels=False).fillna(-1).astype(int)  # noqa: E731
    k["val"] = band(h["VALP"], [0, 1e5, 2e5, 3e5, 4e5, 6e5, 8e5, 1.2e6, 1e9])
    k["val3"] = band(h["VALP"], [0, 2e5, 5e5, 1e9])
    income = h["HINCP"] * h["ADJINC"] / 1e6
    k["inc"] = band(income, [-1e9, 2.5e4, 5e4, 7.5e4, 1e5, 1.5e5, 2.5e5, 1e12])
    k["inc3"] = band(income, [-1e9, 5e4, 1.2e5, 1e12])
    k["size"] = h["NP"].clip(upper=5).astype(int)
    k["age"] = band(h["HHLDRAGEP"], [0, 34, 44, 54, 64, 74, 200])
    k["old"] = (h["HHLDRAGEP"] >= 65).astype(int)
    # as in HUNITS and H_LIVQRT: mobile, one unit, 2, 3-4, 5-9, 10 or more, other
    k["bld"] = h["BLD"].map({1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 5, 9: 5, 10: 6}).astype(int)
    k["b3"] = h["BLD"].map({1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 3}).astype(int)
    k["snap"] = (h["FS"] == 1).astype(int)
    return k


RULES = {
    "like today: no loan, value or building": [["t2", "st", "size", "age", "inc"], ["t2", "st", "size", "inc"], ["t2", "st", "inc"], ["t2", "st"], ["t2"]],
    "page, draft 1": [["t", "st", "val", "bld", "inc", "size"], ["t", "st", "val", "bld", "inc"], ["t", "st", "val", "bld"], ["t", "st", "val"], ["t", "st"], ["t"]],
    "building kept, age kept longer": [["t", "b3", "st", "val", "inc", "old", "size"], ["t", "b3", "st", "val", "inc", "old"], ["t", "b3", "st", "val", "inc3", "old"], ["t", "b3", "st", "val", "old"], ["t", "b3", "st", "val3"], ["t", "b3", "st"], ["t", "b3"], ["t"]],
    "the same with SNAP": [["t", "b3", "snap", "st", "val", "inc3", "old", "size"], ["t", "b3", "snap", "st", "val", "inc3", "old"], ["t", "b3", "snap", "st", "val", "inc3"], ["t", "b3", "snap", "st", "val3", "inc3"], ["t", "b3", "snap", "st", "val3"], ["t", "b3", "snap", "st"], ["t", "b3", "snap"], ["t", "b3"], ["t"]],
}
RULES["the same with SNAP, answered donors only"] = RULES["the same with SNAP"]
COSTS = ["property tax", "principal and interest", "home insurance", "association fees", "mobile home costs", "contract rent", "electricity", "gas", "other fuel"]


def codes(k, cols):
    c = np.zeros(len(k), dtype=np.int64)
    for x in cols:
        v = k[x].to_numpy() + 1
        c = c * (int(v.max()) + 1) + v
    return c


def draw(k, w, donor, levels, rng):
    """One donor home for each hidden home, by weight, from the finest cell with enough donors."""
    take = np.full(len(k), -1, dtype=np.int64)
    level = np.full(len(k), -1)
    left = np.flatnonzero(donor["hidden"].to_numpy())
    pool = np.flatnonzero(donor["pool"].to_numpy())
    for i, cols in enumerate(levels):
        if not len(left):
            break
        c = codes(k, cols)
        order = pool[np.argsort(c[pool], kind="stable")]
        cc, cw = c[order], np.cumsum(w[order])
        lo, hi = np.searchsorted(cc, c[left], "left"), np.searchsorted(cc, c[left], "right")
        need = 1 if i == len(levels) - 1 else FEW
        ok = hi - lo >= need
        a = np.where(lo[ok] > 0, cw[lo[ok] - 1], 0.0)
        b = cw[hi[ok] - 1]
        pos = np.searchsorted(cw, a + rng.random(ok.sum()) * (b - a), "right")
        take[left[ok]] = order[np.clip(pos, lo[ok], hi[ok] - 1)]
        level[left[ok]] = i
        left = left[~ok]
    return take, level


def main(folder, out):
    h = load(folder)
    h = h[h["TEN"].isin([1, 2, 3])].reset_index(drop=True)
    a = amounts(h)[COSTS + ["owner costs"]]
    a["bedrooms"] = h["BDSP"].astype(float)
    k, w = keys(h), h["WGTP"].to_numpy(float)
    flags = h[["FTAXP", "FINSP", "FCONP", "FMRGP", "FSMP", "FRNTP"]].eq(1).any(axis=1).to_numpy()
    income = (h["HINCP"] * h["ADJINC"] / 1e6).to_numpy()
    own, rent = h["TEN"].isin([1, 2]).to_numpy(), (h["TEN"] == 3).to_numpy()
    old, snap = k["old"].to_numpy() == 1, k["snap"].to_numpy() == 1
    pop = pd.Series(w).groupby(k["st"].to_numpy()).sum().sort_values()
    small = np.isin(k["st"].to_numpy(), pop.index[:10])
    G = {"owned": own, "owned with a loan": h["TEN"].eq(1).to_numpy(), "owned outright": h["TEN"].eq(2).to_numpy(), "owned, SNAP": own & snap,
         "owned, 65 and over": own & old, "owned, 65 and over, income under $50,000": own & old & (income < 5e4), "owned mobile homes": own & (k["b3"].to_numpy() == 0),
         "owned, building with 2 or more homes": own & (k["b3"].to_numpy() == 2), "owned, worth $1.2m or more": own & (h["VALP"].to_numpy() >= 1.2e6),
         "owned, ten smallest states": own & small, "rented": rent, "rented, SNAP": rent & snap, "rented, 65 and over": rent & old, "rented, ten smallest states": rent & small}
    r = {"homes": int(len(h)), "fewest donors in a cell": FEW, "rules": {}}
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        hidden = rng.random(len(h)) < 0.1
        for name, levels in RULES.items():
            donor = pd.DataFrame({"hidden": hidden, "pool": ~hidden & (~flags if "answered" in name else True)})
            take, level = draw(k, w, donor, levels, rng)
            idx = np.flatnonzero(hidden)
            assert (take[idx] >= 0).all()
            real, got = a.iloc[idx].reset_index(drop=True), a.iloc[take[idx]].reset_index(drop=True)
            ww = w[idx]
            res = {"level used, share of homes": {str(i): float(ww[level[idx] == i].sum() / ww.sum()) for i in range(len(levels))},
                   "most times one donor was used": int(np.bincount(take[idx]).max()), "groups": {}}
            for g, mask in G.items():
                m = mask[idx]
                res["groups"][g] = {"hidden homes": int(m.sum())}
                for c in COSTS + ["bedrooms"]:
                    x, y, v = real.loc[m, c].to_numpy(), got.loc[m, c].to_numpy(), ww[m]
                    if not (x != 0).any():
                        continue
                    res["groups"][g][c] = {"share": [float(v[x != 0].sum() / v.sum()), float(v[y != 0].sum() / v.sum())], "mean": [float(np.average(x, weights=v)), float(np.average(y, weights=v))]}
                o = m & own[idx]
                if o.any():
                    s = lambda d: d.loc[o, COSTS[:4]].sum(axis=1).to_numpy()  # noqa: E731
                    q = lambda x: [float(np.interp(p, np.cumsum(ww[o][np.argsort(x)]) / ww[o].sum(), np.sort(x))) for p in (.1, .5, .9, .99)]  # noqa: E731
                    big = lambda x: float(ww[o][x > 0.5 * np.maximum(income[idx][o], 1)].sum() / ww[o].sum())  # noqa: E731
                    res["groups"][g]["four owner costs together"] = {"10th, 50th, 90th, 99th": [q(s(real)), q(s(got))], "over half of income": [big(s(real)), big(s(got))]}
            stt = {}
            for c, base in {"property tax": own, "principal and interest": own, "home insurance": own, "contract rent": rent}.items():
                b = base[idx]
                d = pd.DataFrame({"s": k["st"].to_numpy()[idx][b], "x": ww[b] * real.loc[b, c], "y": ww[b] * got.loc[b, c]}).groupby("s").sum()
                e = (d["y"] / d["x"] - 1).abs()
                stt[c] = {"over 5%": int((e > .05).sum()), "over 10%": int((e > .10).sum()), "worst": [str(e.idxmax()), float(e.max())]}
            res["states"] = stt
            r["rules"].setdefault(name, {})[str(seed)] = res
    json.dump(r, open(out, "w"), indent=1)
    for name, seeds in r["rules"].items():
        print(f"\n## {name}\n levels used {[round(v, 3) for v in seeds['1']['level used, share of homes'].values()]}, one donor used at most {seeds['1']['most times one donor was used']} times; states {json.dumps(seeds['1']['states'])}")
        for g in G:
            parts = []
            for c in COSTS[:6]:
                z = [seeds[s]["groups"][g].get(c) for s in ("1", "2")]
                if z[0]:
                    parts.append(f"{c}: share {z[0]['share'][0]:.3f}>{z[0]['share'][1]:.3f}, mean {'/'.join(f'{(v['mean'][1] / v['mean'][0] - 1) * 100:+.1f}%' for v in z)}")
            print(f"  {g}: " + "; ".join(parts))


if __name__ == "__main__":
    main(*sys.argv[1:])
