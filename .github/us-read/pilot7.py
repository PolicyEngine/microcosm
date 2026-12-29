"""The final match rules (rules7.py) on real survey homes: public CPS files, donors from the public ACS of 2024.

usage: pilot7.py <acs folder> <folder with hhpub24.csv pppub24.csv ... 26> <out.json>
Each CPS year alone; the three together in their own dollars; the three together with incomes and values put in 2024 dollars by the CPS's own means of all owned homes.
"""
import json
import sys

import numpy as np
import pandas as pd
import rules7 as rules
from tabulate import amounts, load

COSTS = ["property tax", "principal and interest", "home insurance", "association fees"]
PUBLISHED = {"owned": 86.635506, "with a loan": 51.697973, "outright": 34.937533, "homes with property tax": 82.1, "property tax, $bn": 370.0142, "homes with $100+ insurance": 86.635506 - 4.642283 - 7.584566, "homes with a fee": 21.619648}


def cps(hh, pp):
    c = pd.read_csv(hh, low_memory=False)
    c.columns = [x.upper() for x in c.columns]
    c = c[(c["H_HHTYPE"] == 1) & (c["H_TENURE"] == 1)].reset_index(drop=True)
    p = pd.read_csv(pp, usecols=lambda x: x.upper() in ("PH_SEQ", "A_AGE", "PERRP"), low_memory=False)
    p.columns = [x.upper() for x in p.columns]
    ref = p[p["PERRP"].isin([40, 41])].drop_duplicates("PH_SEQ").set_index("PH_SEQ")["A_AGE"]
    bld = c["HUNITS"].map({1: 2, 2: 4, 3: 5, 4: 6, 5: 7}).where(~c["H_LIVQRT"].isin([5, 6]), 1)
    return pd.DataFrame({"TEN": np.where(c["HPRES_MORT"] == 1, 1, 2), "STATE": c["GESTFIPS"], "VALP": c["HPROP_VAL"], "HINCP": c["HTOTVAL"], "ADJINC": 1_000_000, "NP": c["H_NUMPER"], "HHLDRAGEP": c["H_SEQ"].map(ref),
                         "BLD": bld, "FS": c["HFOODSP"], "WGTP": c["HSUP_WGT"] / 100, "I_PROPVAL": c["I_PROPVAL"]})


def med(x, w):
    o = np.argsort(x)
    return float(np.interp(.5, (np.cumsum(w[o]) - w[o] / 2) / w.sum(), x[o]))


def tell(m, w, t):
    z = lambda c, over=0: float(w[m[c].to_numpy() > over].sum() / 1e6)  # noqa: E731
    s = lambda c: float((w * m[c].to_numpy()).sum() / 1e9)  # noqa: E731
    return {"owned": w.sum() / 1e6, "with a loan": w[t == 1].sum() / 1e6, "outright": w[t == 2].sum() / 1e6, "homes with property tax": z("property tax"), "property tax, $bn": s("property tax"), "homes with $100+ insurance": z("home insurance", 99.99),
            "insurance, $bn": s("home insurance"), "homes with a fee": z("association fees"), "fees, $bn": s("association fees"), "homes with a payment above zero": z("principal and interest"), "payments, $bn": s("principal and interest")}


def states(c, a, inc):
    """State medians of value and income. Different: ten times the gap over the ACS median (an exact 10% isn't), and over three standard errors of the CPS median."""
    out, rng = {}, np.random.default_rng(7)
    for name, x, y in (("value", c["VALP"].to_numpy(float), a["VALP"].to_numpy(float)), ("income", c["HINCP"].to_numpy(float), inc)):
        over, sure = [], []
        cw, aw = c["WGTP"].to_numpy(float), a["WGTP"].to_numpy(float)
        for s in sorted(a["STATE"].unique()):
            i, j = np.flatnonzero(c["STATE"] == s), np.flatnonzero(a["STATE"] == s)
            m, n = med(x[i], cw[i]), med(y[j], aw[j])
            if 10 * abs(round(m) - round(n)) > round(n):
                over.append(int(s))
                boot = [med(x[k], cw[k]) for k in (rng.choice(i, len(i)) for _ in range(200))]
                if abs(m - n) > 3 * np.std(boot, ddof=1):
                    sure.append([int(s), round(m), round(n)])
        out[name] = {"more than 10%": over, "and over 3 standard errors": sure, "national": [med(x, cw), med(y, aw)]}
    return out


def main(folder, cpsdir, out):
    a = load(folder)
    a = a[a["TEN"].isin([1, 2])].reset_index(drop=True)
    cost, aw, ten = amounts(a)[COSTS], a["WGTP"].to_numpy(float), a["TEN"].to_numpy()
    inc = (a["HINCP"] * a["ADJINC"] / 1e6).to_numpy()
    real = tell(cost, aw, ten)
    gross = amounts(a)["loan payments as answered"].to_numpy()
    one = {y: cps(f"{cpsdir}/hhpub{y}.csv", f"{cpsdir}/pppub{y}.csv") for y in (24, 25, 26)}
    mean = lambda c, x: float(np.average(c[x], weights=c["WGTP"]))  # noqa: E731
    f = {y: {x: mean(one[25], x) / mean(c, x) for x in ("HINCP", "VALP")} for y, c in one.items()}
    third = pd.concat([c.assign(WGTP=c["WGTP"] / 3) for c in one.values()], ignore_index=True)
    same = pd.concat([c.assign(WGTP=c["WGTP"] / 3, HINCP=c["HINCP"] * f[y]["HINCP"], VALP=(c["VALP"] * f[y]["VALP"]).round()) for y, c in one.items()], ignore_index=True)
    inco = pd.concat([c.assign(WGTP=c["WGTP"] / 3, HINCP=c["HINCP"] * f[y]["HINCP"]) for y, c in one.items()], ignore_index=True)
    r = {"acs, public file": real, "factors to 2024": f, "acs homes with a payment answered and no principal or interest": float(aw[(gross > 0) & (cost["principal and interest"] == 0).to_numpy()].sum())}
    sets = {"March 2024": one[24], "March 2025": one[25], "March 2026": one[26], "pooled, own dollars": third, "pooled, incomes in 2024 dollars": inco, "pooled, incomes and values in 2024 dollars": same}
    cols = ["TEN", "STATE", "VALP", "HINCP", "ADJINC", "NP", "HHLDRAGEP", "BLD", "FS", "WGTP"]
    for name, c in sets.items():
        n, cw = len(c), c["WGTP"].to_numpy(float)
        both = pd.concat([c[cols], a[cols]], ignore_index=True)
        hidden, w, st = np.arange(len(both)) < n, both["WGTP"].to_numpy(float), both["STATE"].to_numpy()
        runs, by, stay = [], [], []
        for seed in (61, 62, 63):
            rng = np.random.default_rng(seed)
            take, _ = rules.draw(rules.keys(rules.by_rank(both, hidden, rng)), w, hidden, rng)
            got = cost.iloc[take[:n] - n].reset_index(drop=True)
            runs.append(tell(got, cw, c["TEN"].to_numpy()))
            stay.append(float(cw[st[take[:n]] == st[:n]].sum() / cw.sum()))
            by.append(pd.DataFrame({"s": st[:n], **{q: cw * got[q].to_numpy() for q in COSTS}}).groupby("s").sum())
        g = {t: cw[c["TEN"] == t].sum() / aw[ten == t].sum() for t in (1, 2)}
        s, acs = sum(by) / 3, pd.DataFrame({"s": a["STATE"], **{q: aw * cost[q].to_numpy() for q in COSTS}}).groupby("s").sum()
        r[name] = {"homes": n, "fewest in a state": int(c["STATE"].value_counts().min()), "no value": int((c["VALP"] < 1).sum()), "mean": {q: float(np.mean([z[q] for z in runs])) for q in runs[0]}, "range": {q: [min(z[q] for z in runs), max(z[q] for z in runs)] for q in runs[0]},
                   "acs at these loan counts": tell(cost, aw * np.where(ten == 1, g[1], g[2]), ten), "same state": stay, "states within 10%": {q: int((abs(s[q] / acs[q] - 1) <= .1).sum()) for q in COSTS}, "state medians": states(c, a, inc)}
    json.dump(r, open(out, "w"), indent=1)
    print("factors", f, "zero payments, homes", r["acs homes with a payment answered and no principal or interest"])
    for name in sets:
        z = r[name]
        print(f"\n## {name}: {z['homes']} homes, fewest in a state {z['fewest in a state']}, no value {z['no value']}, same state {min(z['same state']):.4f}, states within 10% {z['states within 10%']}")
        for q, v in z["mean"].items():
            p = PUBLISHED.get(q)
            print(f"  {q:32} {v:8.2f} [{z['range'][q][0]:.2f}, {z['range'][q][1]:.2f}]  acs file {v / real[q] - 1:+.1%}  at these loan counts {v / z['acs at these loan counts'][q] - 1:+.1%}" + (f"  published {v / p - 1:+.1%} [{z['range'][q][0] / p - 1:+.1%}, {z['range'][q][1] / p - 1:+.1%}]" if p else ""))
        print("  medians", {n: (len(v["more than 10%"]), v["and over 3 standard errors"], [round(x) for x in v["national"]]) for n, v in z["state medians"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
