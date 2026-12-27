"""Owned homes in the CPS (March 2025) beside the ACS of 2024: the match keys, by state. Public files. usage: two_surveys.py <acs folder> <cps household csv> <cps person csv> <out.json>"""
import json
import sys

import numpy as np
import pandas as pd
import rules
from tabulate import load


def med(x, w, q=.5):
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x)
    return float(np.interp(q, (np.cumsum(w[o]) - w[o] / 2) / w.sum(), x[o]))


def main(folder, hh, pp, out):
    a = load(folder)
    allw = a["WGTP"].sum()
    a = a[a["TEN"].isin([1, 2])].reset_index(drop=True)
    c = pd.read_csv(hh, low_memory=False)
    c.columns = [x.upper() for x in c.columns]
    c = c[(c["H_HHTYPE"] == 1)].reset_index(drop=True)
    p = pd.read_csv(pp, usecols=lambda x: x.upper() in ("PH_SEQ", "A_AGE", "PERRP"), low_memory=False)
    p.columns = [x.upper() for x in p.columns]
    ref = p[p["PERRP"].isin([40, 41])].drop_duplicates("PH_SEQ").set_index("PH_SEQ")["A_AGE"]
    c["age"] = c["H_SEQ"].map(ref)
    c["w"] = c["HSUP_WGT"] / 100
    r = {"homes": {"cps": len(c), "acs": None}, "occupied, millions": [c["w"].sum() / 1e6, allw / 1e6]}
    own = c[c["H_TENURE"] == 1].reset_index(drop=True)
    v = own["HPROP_VAL"]
    r["owned"] = {"cps homes": len(own), "cps millions": own["w"].sum() / 1e6, "acs millions": a["WGTP"].sum() / 1e6, "HPROP_VAL below 1": int((v < 1).sum()), "no age": int(own["age"].isna().sum()),
                  "with a loan": [float(np.average(own["HPRES_MORT"] == 1, weights=own["w"])), float(np.average(a["TEN"] == 1, weights=a["WGTP"]))], "HPRES_MORT": own["HPRES_MORT"].value_counts().to_dict()}
    r["flags"] = {f: float(np.average(own[f] == 1, weights=own["w"])) for f in own.columns if f in ("I_PROPVAL", "THPROP_VAL", "I_HUNITS")}
    r["flags seen"] = [x for x in own.columns if "PROP" in x or "MORT" in x or "UNIT" in x]
    r["distinct values"] = int(v.nunique())
    top = v.value_counts(normalize=True)
    r["commonest values"] = {str(int(i)): float(x) for i, x in top.head(12).items()}
    r["share a multiple of 10,000, 50,000"] = [float((v % 10_000 == 0).mean()), float((v % 50_000 == 0).mean())]
    inc = a["HINCP"] * a["ADJINC"] / 1e6
    aw, cw = a["WGTP"].to_numpy(float), own["w"].to_numpy(float)
    r["value, percentiles"] = {str(q): [med(v, cw, q), med(a["VALP"], aw, q)] for q in (.1, .25, .5, .75, .9, .95)}
    r["income, percentiles"] = {str(q): [med(own["HTOTVAL"], cw, q), med(inc, aw, q)] for q in (.1, .25, .5, .75, .9)}
    bld = a["BLD"].map({1: "mobile", 2: "1", 3: "1", 4: "2", 5: "3-4", 6: "5-9", 7: "10+", 8: "10+", 9: "10+", 10: "boat"})
    units = own["HUNITS"].map({1: "1", 2: "2", 3: "3-4", 4: "5-9", 5: "10+"}).where(~own["H_LIVQRT"].isin([5, 6]), "mobile")
    share = lambda x, w: (pd.Series(w).groupby(np.asarray(x.fillna("none"))).sum() / w.sum()).round(4).to_dict()  # noqa: E731
    r["building"] = {"cps": share(units, cw), "acs": share(bld, aw)}
    r["living quarters codes"] = own["H_LIVQRT"].value_counts().to_dict()
    r["mobile homes, HUNITS"] = own.loc[own["H_LIVQRT"].isin([5, 6]), "HUNITS"].value_counts().to_dict()
    snap = [x for x in ("HFOODSP",) if x in own]
    r["SNAP"] = [float(np.average(own[snap[0]] == 1, weights=cw)) if snap else None, float(np.average(a["FS"] == 1, weights=aw))]
    r["65 and over"] = [float(np.average(own["age"] >= 65, weights=cw)), float(np.average(a["HHLDRAGEP"] >= 65, weights=aw))]
    cols = {"value": (v, a["VALP"]), "income": (own["HTOTVAL"], inc)}
    r["states"] = {}
    for name, (x, y) in cols.items():
        d = {}
        for s in sorted(a["STATE"].unique()):
            i, j = (own["GESTFIPS"] == s).to_numpy(), (a["STATE"] == s).to_numpy()
            d[str(int(s))] = [int(i.sum()), med(x[i], cw[i]), med(y[j], aw[j])]
        gap = {s: z[1] / z[2] - 1 for s, z in d.items()}
        r["states"][name] = {"more than 10% apart": {s: round(g, 3) for s, g in gap.items() if abs(g) > .1}, "median gap": float(np.median(list(gap.values()))), "all": d}
    for name, m, n in (("mobile homes", units == "mobile", bld == "mobile"), ("shared buildings", units.isin(["2", "3-4", "5-9", "10+"]), bld.isin(["2", "3-4", "5-9", "10+"]))):
        m, n = m.to_numpy(), n.to_numpy()
        r[f"{name}: homes, value 25 50 75"] = [int(m.sum()), [[med(v[m], cw[m], q), med(a["VALP"][n], aw[n], q)] for q in (.25, .5, .75)]]
    # The group each CPS home would draw from: how many donors, at which step.
    k = pd.DataFrame({"st": own["GESTFIPS"], "t": np.where(own["HPRES_MORT"] == 1, 1, 2)})
    r["owned homes by state, fewest"] = k["st"].value_counts().tail(5).to_dict()
    json.dump(r, open(out, "w"), indent=1, default=str)
    print(json.dumps({q: z for q, z in r.items() if q != "states"}, indent=0, default=str)[:6000])
    for n, z in r["states"].items():
        print(n, "median gap", round(z["median gap"], 4), "more than 10% apart:", len(z["more than 10% apart"]), z["more than 10% apart"])


if __name__ == "__main__":
    main(*sys.argv[1:])
