"""The step on real survey homes: public CPS of March 2025, donors from the public ACS of 2024. usage: pilot.py <acs folder> <cps household csv> <cps person csv> <out.json>"""
import json
import sys

import numpy as np
import pandas as pd
import rules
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
                         "BLD": bld, "FS": c["HFOODSP"], "WGTP": c["HSUP_WGT"] / 100, "I_HUNITS": c["I_HUNITS"], "I_PROPVAL": c["I_PROPVAL"]})


def main(folder, hh, pp, out):
    a = load(folder)
    a = a[a["TEN"].isin([1, 2])].reset_index(drop=True)
    cost = amounts(a)[COSTS]
    c = cps(hh, pp)
    aw, cw = a["WGTP"].to_numpy(float), c["WGTP"].to_numpy(float)
    r = {}
    kind = lambda b: b.map({1: "mobile", 2: "one family", 3: "one family", 4: "2", 5: "3-4", 6: "5-9", 7: "10+", 8: "10+", 9: "10+", 10: "boat"})  # noqa: E731
    tab = {"cps, all": (kind(c["BLD"]), cw), "cps, building answered": (kind(c["BLD"])[c["I_HUNITS"] == 0], cw[c["I_HUNITS"] == 0]), "cps, building filled in": (kind(c["BLD"])[c["I_HUNITS"] == 1], cw[c["I_HUNITS"] == 1]), "acs": (kind(a["BLD"]), aw)}
    r["building"] = {n: (pd.Series(w).groupby(np.asarray(x)).sum() / w.sum()).round(4).to_dict() for n, (x, w) in tab.items()}
    print(json.dumps(r["building"], indent=0))
    cols = ["TEN", "STATE", "VALP", "HINCP", "ADJINC", "NP", "HHLDRAGEP", "BLD", "FS", "WGTP"]
    both = pd.concat([c[cols], a[cols]], ignore_index=True)
    n = len(c)
    hidden = np.arange(len(both)) < n
    w = both["WGTP"].to_numpy(float)
    y = pd.concat([pd.DataFrame(0.0, index=range(n), columns=COSTS), cost], ignore_index=True)

    def tell(m, ww, t):
        z = lambda c, over=0: float(ww[m[c].to_numpy() > over].sum() / 1e6)  # noqa: E731
        s = lambda c: float((ww * m[c].to_numpy()).sum() / 1e9)  # noqa: E731
        return {"owned": ww.sum() / 1e6, "with a loan": ww[t == 1].sum() / 1e6, "outright": ww[t == 2].sum() / 1e6, "homes with property tax": z("property tax"), "property tax, $bn": s("property tax"), "homes with $100+ insurance": z("home insurance", 99.99),
                "insurance, $bn": s("home insurance"), "homes with a fee": z("association fees"), "fees, $bn": s("association fees"), "homes with a payment": z("principal and interest"), "payments, $bn": s("principal and interest")}

    real = tell(cost, aw, a["TEN"].to_numpy())
    r["acs, public file"] = real
    # The same ACS homes, weighted to the CPS count of homes with and without a loan: what a perfect draw would give.
    ten = a["TEN"].to_numpy()
    f = {t: cw[c["TEN"] == t].sum() / aw[ten == t].sum() for t in (1, 2)}
    r["acs at the cps's loan counts"] = tell(cost, aw * np.where(ten == 1, f[1], f[2]), ten)
    st = both["STATE"].to_numpy()
    for name in ("building as the cps has it", "only mobile or not", "building where answered"):
        b = both.copy()
        if name == "only mobile or not":
            b.loc[~b["BLD"].isin([1, 10]), "BLD"] = 2
        if name == "building where answered":  # filled-in ones match without regard to the building
            pass
        k = rules.keys(b)
        runs, by, lv = [], [], []
        for seed in (51, 52, 53):
            rng = np.random.default_rng(seed)
            if name == "building where answered":
                filled = np.concatenate([(c["I_HUNITS"] == 1).to_numpy(), np.zeros(len(a), bool)])
                b2 = both.copy()
                b2.loc[~b2["BLD"].isin([1, 10]), "BLD"] = 2
                k2 = rules.keys(b2)
                t1, _ = rules.draw(k[~filled | ~hidden].reset_index(drop=True), w[~filled | ~hidden], hidden[~filled | ~hidden], rng)
                keep = np.flatnonzero(~filled | ~hidden)
                t2, _ = rules.draw(k2, w, hidden, rng)
                take = t2.copy()
                take[keep] = np.where(t1 >= 0, keep[np.clip(t1, 0, None)], -1)
                level = np.zeros(len(both), int)
            else:
                take, level = rules.draw(k, w, hidden, rng)
            got = y.iloc[take[:n]].reset_index(drop=True)
            runs.append(tell(got, cw, c["TEN"].to_numpy()))
            lv.append(float((cw * (st[take[:n]] == st[:n])).sum() / cw.sum()))
            by.append(pd.DataFrame({"s": st[:n], **{q: cw * got[q].to_numpy() for q in COSTS}}).groupby("s").sum())
        mean = {q: float(np.mean([z[q] for z in runs])) for q in runs[0]}
        rng_ = {q: [min(z[q] for z in runs), max(z[q] for z in runs)] for q in runs[0]}
        s = sum(by) / len(by)
        acs = pd.DataFrame({"s": a["STATE"], **{q: aw * cost[q].to_numpy() for q in COSTS}}).groupby("s").sum()
        r[name] = {"mean": mean, "range": rng_, "same state": lv, "states within 10%": {q: int((abs(s[q] / acs[q] - 1) <= .1).sum()) for q in COSTS}}
        got["kind"], got["w"] = kind(c["BLD"]), cw
        r[name]["fee share by kind"] = {str(q): round(float((z["w"] * (z["association fees"] > 0)).sum() / z["w"].sum()), 3) for q, z in got.groupby("kind")}
    a["fee"] = cost["association fees"] > 0
    r["acs fee share by kind"] = {str(q): round(float((z["WGTP"] * z["fee"]).sum() / z["WGTP"].sum()), 3) for q, z in a.groupby(kind(a["BLD"]))}
    json.dump(r, open(out, "w"), indent=1)
    names = ["acs, public file", "acs at the cps's loan counts"]
    print(f"{'':32}{'published':>10}" + "".join(f"{q[:26]:>30}" for q in names + list(r)[3:6]))
    for q in real:
        print(f"{q:32}{PUBLISHED.get(q, float('nan')):10.1f}" + "".join(f"{r[x][q]:30.1f}" for x in names) + "".join(f"{r[x]['mean'][q]:16.1f} ({r[x]['mean'][q] / real[q] - 1:+.1%})    " for x in list(r)[3:6]))
    for x in list(r)[3:6]:
        print(x, r[x]["same state"], r[x]["states within 10%"], r[x]["fee share by kind"])
    print("acs", r["acs fee share by kind"])


if __name__ == "__main__":
    main(*sys.argv[1:])
