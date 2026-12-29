"""Why do the cheapest homes miss? Rank the hidden homes among themselves (as the step does) and among all homes (no small samples).

If the miss goes away when the rank is taken among all homes, small groups cause it. If it stays, the answers themselves do (rounding to a band's end).
usage: cause.py ACS_FOLDER OUT.json
"""
import json
import sys

import hidden2 as t
import match1 as m
import numpy as np

GROUPS = [("mobile", 0, "outright"), ("mobile", 1, "outright"), ("mobile", 2, "outright"), ("other", 0, "outright"), ("other", 0, "with a loan"), ("other", 1, "outright"), ("other", 1, "with a loan")]


def main(folder, out):
    a = m.acs_homes(folder)
    a["seq"], a["year"] = np.arange(len(a)), 2024
    costs = m.amounts(a, np.arange(len(a)))[t.COSTS].to_numpy(float)
    w = a["w"].to_numpy(float)
    band = m.bands(a["value"].to_numpy(), a["income"].to_numpy(), a["mobile"].to_numpy())["fine"].to_numpy()
    kind, loan = np.where(a["mobile"] == 1, "mobile", "other"), np.where(a["loan"] == 1, "with a loan", "outright")
    add = {}
    for split in t.SPLITS:
        hidden = np.array([m.number("hidden-home", 2024, s, split) < 2**64 // 10 for s in a["seq"]])
        idx, back, pool = np.flatnonzero(hidden), np.flatnonzero(~hidden), a[~hidden].reset_index(drop=True)
        for case in ("plain", "round"):
            every = t.said(a, case, None, None, split)
            c = every.iloc[idx].reset_index(drop=True)
            own, own_all = m.cells(c, pool), m.cells(every, pool)
            ways = {"as given": (c["value"].to_numpy(), c["income"].to_numpy()), "ranks": tuple(m.rank(c, pool, x, own, split) for x in ("value", "income")), "ranks among all homes": tuple(m.rank(every, pool, x, own_all, split)[idx] for x in ("value", "income"))}
            for how, (v, i) in ways.items():
                _, _, take = m.draw(c, pool, v, i, split)
                got, used = costs[back[take]], m.bands(v, i, c["mobile"].to_numpy())["fine"].to_numpy()
                for k, b, o in GROUPS:
                    g = (kind[idx] == k) & (band[idx] == b) & (loan[idx] == o)
                    z = add.setdefault((case, k, b, o, how), [0.0, 0.0, np.zeros(4), np.zeros(4)])
                    hw = w[idx][g]
                    z[0] += hw.sum()
                    z[1] += hw[used[g] != b].sum()
                    z[2] += hw @ costs[idx][g]
                    z[3] += hw @ got[g]
            print("split", split, case, "done", flush=True)
    r = [{"case": c, "kind": k, "band": int(b), "loan": o, "how": how, "in another band": z[1] / z[0], **{x: (float(z[3][n] / z[2][n] - 1) if z[2][n] else None) for n, x in enumerate(t.COSTS)}} for (c, k, b, o, how), z in add.items()]
    json.dump(r, open(out, "w"), indent=1)
    for x in r:
        print(x["case"], x["kind"], x["band"], x["loan"], "|", x["how"], "|", f"another band {x['in another band']:.1%}", {q: None if x[q] is None else f"{x[q]:+.1%}" for q in t.COSTS})


if __name__ == "__main__":
    main(*sys.argv[1:])
