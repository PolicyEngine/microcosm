"""Hide one ACS home in ten, draw its costs by match1.py, with ranks and without, and compare with the truth. LIMITS.md says what counts.

usage: hidden2.py ACS_FOLDER OUT.json
"""
import json
import sys

import match1 as m
import numpy as np
import pandas as pd

COSTS = ["property_tax", "payments", "insurance", "fees"]
SPLITS, CASES = range(5), ["plain", "round", "cut", "loan, by chance", "loan, cheap homes"]


def at(x, w, share):
    o = np.argsort(x, kind="stable")
    return int(x[o][np.searchsorted(np.cumsum(w[o]), share * w.sum())])


def said(c, case, caps, middle, split):
    """The hidden homes' answers in one case."""
    c = c.copy()
    if case == "round":
        c["value"] = np.maximum((c["value"] + 25_000) // 50_000 * 50_000, 10_000)
    elif case == "cut":
        c["value"], c["income"] = np.minimum(c["value"], caps[0]), np.minimum(c["income"], caps[1])
    elif case.startswith("loan"):
        u = np.array([m.number("hidden-loan", 2024, s, split) / 2**64 for s in c["seq"]])
        cheap = c["value"].to_numpy() < middle
        hide = (c["loan"] == 1).to_numpy() & ((u < 0.05) if case == "loan, by chance" else (cheap & (u < 0.10)))
        c.loc[hide, "loan"] = 0
    return c


def main(folder, out):
    a = m.acs_homes(folder)
    a["seq"], a["year"] = np.arange(len(a)), 2024
    costs = m.amounts(a, np.arange(len(a)))[COSTS].to_numpy(float)
    w = a["w"].to_numpy(float)
    caps = [at(a[x].to_numpy(), w, 0.96) for x in ("value", "income")]
    with_loan = (a["loan"] == 1).to_numpy()
    middle = at(a["value"].to_numpy()[with_loan], w[with_loan], 0.5)
    print("caps", caps, "median value with a loan", middle, "donor homes", len(a), flush=True)
    true_band = m.bands(a["value"].to_numpy(), a["income"].to_numpy(), a["mobile"].to_numpy())
    names = ["w", "n", *[f"true {x}" for x in COSTS], *[f"drawn {x}" for x in COSTS]]
    rows, other = [], []
    for split in SPLITS:
        u = np.array([m.number("hidden-home", 2024, s, split) for s in a["seq"]], dtype=object)
        hidden = np.array([x < 2**64 // 10 for x in u])
        idx, pool = np.flatnonzero(hidden), a[~hidden].reset_index(drop=True)
        back = np.flatnonzero(~hidden)
        for case in CASES:
            c = said(a.iloc[idx].reset_index(drop=True), case, caps, middle, split)
            own = m.cells(c, pool)
            for how in ("ranks", "as given"):
                v, i = (m.rank(c, pool, "value", own, split), m.rank(c, pool, "income", own, split)) if how == "ranks" else (c["value"].to_numpy(), c["income"].to_numpy())
                _, _, take = m.draw(c, pool, v, i, split)
                got, real, hw = costs[back[take]], costs[idx], w[idx]
                g = pd.DataFrame(np.column_stack([hw, np.ones(len(idx)), hw[:, None] * real, hw[:, None] * got]), columns=names)
                loan, kind = np.where(c["loan"] == 1, "with a loan", "outright"), np.where(c["mobile"] == 1, "mobile", "other")
                tb = true_band.iloc[idx].reset_index(drop=True)
                for group, key in (("kind", kind), ("value", [f"{k}, band {b}" for k, b in zip(kind, tb["fine"], strict=True)]), ("income", [f"band {b}" for b in tb["inc"]])):
                    s = g.groupby([loan, np.asarray(key)]).sum()
                    s.index.names = ["loan", "key"]
                    rows.append(s.reset_index().assign(split=split, case=case, how=how, group=group))
                used = m.bands(v, i, c["mobile"].to_numpy())
                other.append({"split": split, "case": case, "how": how, "homes": len(idx), "another value band than the true one": float(hw[(used["fine"] != tb["fine"]).to_numpy()].sum() / hw.sum()), "in the country's cell": float(hw[~own].sum() / hw.sum()),
                              **{f"mean absolute error, {x}": float((hw * np.abs(got[:, k] - real[:, k])).sum() / hw.sum()) for k, x in enumerate(COSTS)}})
            print("split", split, case, "done", flush=True)
    d = pd.concat(rows, ignore_index=True)
    s = d.groupby(["case", "group", "loan", "key", "how"])[names].sum().reset_index()
    judged, misses = [], []
    for (case, group, loan, key), z in s.groupby(["case", "group", "loan", "key"]):
        z = z.set_index("how")
        if z.loc["ranks", "n"] / len(SPLITS) < 500:
            continue
        for x in COSTS:
            if x == "payments" and loan == "outright":
                continue
            e = {h: float(z.loc[h, f"drawn {x}"] / z.loc[h, f"true {x}"] - 1) for h in z.index}
            r = {"case": case, "group": group, "loan": loan, "key": key, "cost": x, "homes a split": float(z.loc["ranks", "n"] / len(SPLITS)), "true mean": float(z.loc["ranks", f"true {x}"] / z.loc["ranks", "w"]), "ranks": e["ranks"], "as given": e["as given"]}
            r["holds"] = abs(e["ranks"]) <= 0.1 or abs(e["ranks"]) <= abs(e["as given"]) + 0.005
            judged.append(r)
            if not r["holds"]:
                misses.append(r)
    o = pd.DataFrame(other).groupby(["case", "how"]).mean(numeric_only=True).drop(columns="split")
    json.dump({"caps": caps, "median value with a loan": middle, "judged": judged, "other": o.reset_index().to_dict("records")}, open(out, "w"), indent=1)
    print(f"\njudged {len(judged)}, misses {len(misses)}, over 10% with ranks but no further off than without {sum(abs(r['ranks']) > .1 and r['holds'] for r in judged)}")
    for r in misses:
        print("MISS", r["case"], "|", r["loan"], "|", r["group"], r["key"], "|", r["cost"], f"ranks {r['ranks']:+.1%} as given {r['as given']:+.1%} true mean {r['true mean']:.0f} homes {r['homes a split']:.0f}")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(o.round(4).to_string())
    for case in CASES:
        z = [r for r in judged if r["case"] == case]
        print(case, "| largest with ranks", f"{max(abs(r['ranks']) for r in z):.1%}", "| as given", f"{max(abs(r['as given']) for r in z):.1%}", "| groups over 10%", sum(abs(r["ranks"]) > .1 for r in z), sum(abs(r["as given"]) > .1 for r in z), "of", len(z))


if __name__ == "__main__":
    main(*sys.argv[1:])
