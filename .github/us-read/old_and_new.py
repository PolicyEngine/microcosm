"""The older script's rules (rules7.py, numpy's generator) and match1.py on the same homes: totals over eight draws each. Totals only.

usage: old_and_new.py ACS_FOLDER CPS_FOLDER
"""
import sys

import match1 as m
import numpy as np
import pandas as pd
import pilot7 as old
import rules7 as rules
from tabulate import amounts, load

COSTS = old.COSTS


def show(name, rows):
    d = pd.DataFrame(rows, columns=COSTS)
    print(f"{name:44}", {c: f"{d[c].mean():.2f} (sd of a draw {d[c].std(ddof=1):.2f})" for c in COSTS}, flush=True)
    return d


def main(acs, cps):
    c, a = m.convert(m.cps_homes(cps)), m.acs_homes(acs)
    own, w, costs = m.cells(c, a), c["w"].to_numpy(float) / 300, m.amounts(a, np.arange(len(a))).to_numpy(float)
    new = []
    for n in range(8):
        _, _, t = m.draw(c, a, m.rank(c, a, "value", own, n), m.rank(c, a, "income", own, n), n)
        new.append((w[:, None] * costs[t]).sum(0) / 1e9)
    new = show("match1, ranks and donors drawn eight times", new)

    h = load(acs)
    h = h[h["TEN"].isin([1, 2])].reset_index(drop=True)
    cost = amounts(h)[COSTS].to_numpy(float)
    one = {y: old.cps(f"{cps}/hhpub{y}.csv", f"{cps}/pppub{y}.csv") for y in (24, 25, 26)}
    mean = lambda f, x: float(np.average(f[x], weights=f["WGTP"]))  # noqa: E731
    f = {y: {x: mean(one[25], x) / mean(d, x) for x in ("HINCP", "VALP")} for y, d in one.items()}
    same = pd.concat([d.assign(WGTP=d["WGTP"] / 3, HINCP=d["HINCP"] * f[y]["HINCP"], VALP=(d["VALP"] * f[y]["VALP"]).round()) for y, d in one.items()], ignore_index=True)
    cols, n = ["TEN", "STATE", "VALP", "HINCP", "ADJINC", "NP", "HHLDRAGEP", "BLD", "FS", "WGTP"], len(same)
    both = pd.concat([same[cols], h[cols]], ignore_index=True)
    hidden, bw = np.arange(len(both)) < n, both["WGTP"].to_numpy(float)
    was = []
    for seed in range(61, 69):
        rng = np.random.default_rng(seed)
        take, _ = rules.draw(rules.keys(rules.by_rank(both, hidden, rng)), bw, hidden, rng)
        was.append((bw[:n, None] * cost[take[:n] - n]).sum(0) / 1e9)
    was = show("rules7, eight seeds", was)
    for x in COSTS:
        gap, se = new[x].mean() - was[x].mean(), float(np.sqrt(new[x].var(ddof=1) / 8 + was[x].var(ddof=1) / 8))
        print(f"{x:24} difference {gap:+.2f}bn, {gap / se:+.1f} standard errors")
    # the same homes, attribute by attribute
    k = same.reset_index(drop=True)
    order = c.assign(at=np.arange(len(c))).sort_values(["year", "seq"], kind="stable")["at"].to_numpy()
    print("homes", len(c), n, "weights", w.sum(), k["WGTP"].sum(), "loans", int(c["loan"].sum()), int((k["TEN"] == 1).sum()), "mobile", int(c["mobile"].sum()), int((k["BLD"] == 1).sum()), "snap", int(c["snap"].sum()), int((k["FS"] == 1).sum()), "65+", int(c["old"].sum()), int((k["HHLDRAGEP"] >= 65).sum()), "order", len(order))
    print("weighted value", float((w * c["value"]).sum() / w.sum()), float((k["WGTP"] * k["VALP"]).sum() / k["WGTP"].sum()), "income", float((w * c["income"]).sum() / w.sum()), float((k["WGTP"] * k["HINCP"]).sum() / k["WGTP"].sum()))


if __name__ == "__main__":
    main(*sys.argv[1:])
