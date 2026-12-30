"""The match with ranks and without, on the same homes, factors and donor numbers. Totals and shares only.

usage: side_by_side.py ACS_FOLDER CPS_FOLDER OUT.csv OUT.json
"""
import json
import sys

import match1 as m
import numpy as np
import pandas as pd
from tabulate import amounts, load

COSTS = {"property_tax": "property tax", "payments": "principal and interest", "insurance": "home insurance", "fees": "association fees"}


def median(x, w):
    o = np.argsort(x, kind="stable")
    return float(np.interp(0.5, (np.cumsum(w[o]) - w[o] / 2) / w.sum(), x[o]))


def apart(c, a, col, rng):
    """How far the two surveys' medians are apart inside the cells that are ranked in their state."""
    rows = []
    there = a.groupby(["loan", "mobile", "state"]).indices
    for k, i in c.groupby(["loan", "mobile", "state"]).indices.items():
        j = there.get(k, [])
        if len(i) < m.ENOUGH or len(j) < m.ENOUGH:
            continue
        x, y, w, v = c[col].to_numpy(float), a[col].to_numpy(float), c["w"].to_numpy(float), a["w"].to_numpy(float)
        p, q = median(x[i], w[i]), median(y[j], v[j])
        boot = [median(x[s], w[s]) - median(y[t], v[t]) for s, t in ((rng.choice(i, len(i)), rng.choice(j, len(j))) for _ in range(200))]
        rows.append({"loan": int(k[0]), "mobile": int(k[1]), "state": int(k[2]), "cps homes": len(i), "acs homes": len(j), "cps": round(p), "acs": round(q), "apart": p / q - 1, "standard error": float(np.std(boot, ddof=1) / q), "weight": float(w[i].sum())})
    d = pd.DataFrame(rows)
    far, sure = d["apart"].abs() > 0.1, d["apart"].abs() > 3 * d["standard error"]
    total = float(c["w"].sum())
    return {"cells": len(d), "over 10% apart": int(far.sum()), "and over 3 standard errors": int((far & sure).sum()), "share of homes in cells over 10% apart": float(d.loc[far, "weight"].sum() / total), "and over 3 standard errors, share": float(d.loc[far & sure, "weight"].sum() / total),
            "fewest CPS homes": int(d["cps homes"].min()), "median CPS homes": float(d["cps homes"].median()), "the ten furthest": d.reindex(d["apart"].abs().sort_values(ascending=False).index).head(10).to_dict("records")}


def main(acs, cps, out, told):
    c, a, own, mv, mi, take, r = m.main(acs, cps, out)
    h = load(acs)
    h = h[h["TEN"].isin([1, 2])].reset_index(drop=True)
    real = amounts(h)[list(COSTS.values())]
    hw = h["WGTP"].to_numpy(float)
    by_real = pd.DataFrame({"s": h["STATE"].astype(int), **{q: hw * real[q].to_numpy() for q in real}}).groupby("s").sum()
    w, every = c["w"].to_numpy(float) / 300, {}
    def each(state, weight, amount, loan):
        """Mean by state: payments for each home with a loan, everything else for each owned home."""
        g = pd.DataFrame({"s": state, "w": weight, "b": weight * loan, **{q: weight * amount[q] * (loan if q == "principal and interest" else 1) for q in amount}}).groupby("s").sum()
        return pd.DataFrame({q: g[q] / g["b" if q == "principal and interest" else "w"] for q in amount})

    per_real = each(h["STATE"].astype(int).to_numpy(), hw, {q: real[q].to_numpy() for q in real}, h["TEN"].eq(1).to_numpy(float))
    ranks = {0: (mv, mi), **{n: (m.rank(c, a, "value", own, n), m.rank(c, a, "income", own, n)) for n in (1, 2)}}
    plain = (c["value"].to_numpy(), c["income"].to_numpy())
    runs = {**{f"ranks, donor draw {n}": (*ranks[0], n) for n in range(5)}, **{f"ranks drawn again {n}": (*ranks[n], 0) for n in (1, 2)}, **{f"no ranks, donor draw {n}": (*plain, n) for n in range(5)}}
    costs = m.amounts(a, np.arange(len(a)))
    for name, (v, i, n) in runs.items():
        step, _, t = m.draw(c, a, v, i, n)
        got = costs.iloc[t].reset_index(drop=True)
        s = pd.DataFrame({"s": c["state"], **{q: w * got[p].to_numpy() for p, q in COSTS.items()}}).groupby("s").sum()
        off = s / by_real - 1
        per = each(c["state"].to_numpy(), w, {q: got[p].to_numpy(float) for p, q in COSTS.items()}, c["loan"].to_numpy(float)) / per_real - 1
        every[name] = {"totals, $bn": {q: float(s[q].sum() / 1e9) for q in s}, "homes with it, m": {q: float(w[got[p].to_numpy() > 0].sum() / 1e6) for p, q in COSTS.items()}, "states within 10%": {q: int((off[q].abs() <= 0.1).sum()) for q in s},
                       "per home, states within 10%": {q: int((per[q].abs() <= 0.1).sum()) for q in per}, "per home, mean distance of states": {q: float(per[q].abs().mean()) for q in per},
                       "mean distance of states": {q: float(off[q].abs().mean()) for q in s}, "steps, share of homes": {int(k): float(z) for k, z in (pd.Series(w).groupby(step).sum() / w.sum()).items()}, "same state": float(w[(a["state"].to_numpy()[t] == c["state"].to_numpy())].sum() / w.sum())}
    mob = c["mobile"].to_numpy()
    b0, b1 = m.bands(*plain, mob), m.bands(mv, mi, mob)
    rng = np.random.default_rng(11)
    res = {"homes": len(c), "donors": len(a), "ranked in the country's cell, share": float(w[~own].sum() / w.sum()), "band changed by the rank, share": {k: float(w[(b0[k] != b1[k]).to_numpy()].sum() / w.sum()) for k in b0}, "ACS file, $bn": {q: float((hw * real[q].to_numpy()).sum() / 1e9) for q in real},
           "medians inside the ranked cells": {col: apart(c, a, col, rng) for col in ("value", "income")}, "runs": every}
    json.dump(res, open(told, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1)[:4000])
    for name, v in every.items():
        print(name, {q: round(z, 1) for q, z in v["totals, $bn"].items()}, v["states within 10%"], {q: round(z, 4) for q, z in v["mean distance of states"].items()}, "| per home", v["per home, states within 10%"], {q: round(z, 4) for q, z in v["per home, mean distance of states"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
