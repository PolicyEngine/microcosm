"""The untouched test of UNTOUCHED-TEST.md with rules7.py. usage: untouched7.py <folder with psam_hus*.csv> <out.json> [used] [bent]   ("bent": the hidden homes' values and incomes are changed first, as if another survey had asked; "used": a file that helped to choose the rules, other seeds)"""
import json
import sys

import numpy as np
import pandas as pd
from rules7 import MOBILE, OTHER, by_rank, draw, keys
from tabulate import amounts, load

COSTS = ["property tax", "principal and interest", "home insurance", "association fees"]
ONLY_SHOWN = ("2 or more homes in the building",)  # the CPS can't tell these homes
SEEDS = (11, 12, 13, 14, 15)  # as fixed in UNTOUCHED-TEST.md


def main(folder, out, *more):
    global SEEDS
    bent = "bent" in more
    if "used" in more:  # files that helped to choose the rules: other seeds
        SEEDS = tuple(range(31, 41))
    h = load(folder)
    h = h[h["TEN"].isin([1, 2])].reset_index(drop=True)
    a, k, w = amounts(h)[COSTS], keys(h), h["WGTP"].to_numpy(float)
    income, st = (h["HINCP"] * h["ADJINC"] / 1e6).to_numpy(), k["st"].to_numpy()
    old, snap, b3 = k["old"].to_numpy() == 1, k["snap"].to_numpy() == 1, k["b3"].to_numpy()
    pop = pd.Series(w).groupby(st).sum().sort_values()
    groups = {"all owners": np.ones(len(h), bool), "with a loan": h["TEN"].eq(1).to_numpy(), "outright": h["TEN"].eq(2).to_numpy(), "with SNAP": snap, "65 and over": old,
              "65 and over, income under $50,000": old & (income < 5e4), "mobile homes": b3 == 0, "2 or more homes in the building": b3 == 2, "worth $1.2m or more": h["VALP"].to_numpy() >= 1.2e6,
              "ten smallest states": np.isin(st, pop.index[:10])}
    seen_h = h.copy()
    if bent:  # another survey: 12% higher in one state, 7% lower in the next, incomes 8% lower or 5% higher, and round numbers
        odd = (h["STATE"].rank(method="dense") % 2 == 1).to_numpy()
        value = h["VALP"].to_numpy(float) * np.where(odd, 1.12, 0.93)
        seen_h["VALP"] = np.maximum(np.where(value > 1e5, np.round(value / 1e4) * 1e4, np.round(value / 5e3) * 5e3), 1000)
        seen_h["HINCP"] = h["HINCP"] * np.where(odd, 0.92, 1.05)

    def ranked(hidden, rng):
        """What the draw may see: donors as they answered, hidden homes as the other survey has them, then by rank."""
        f = h.copy()
        for c in ("VALP", "HINCP"):
            f[c] = f[c].astype(float)
            f.loc[hidden, c] = seen_h.loc[hidden, c]
        return keys(by_rank(f, hidden, rng))

    n_levels = max(len(MOBILE), len(OTHER))
    mean, share = {g: {c: [] for c in COSTS} for g in groups}, {g: {c: [] for c in COSTS} for g in groups}
    pct, states, used, same_state = [], {c: [] for c in COSTS[:3]}, [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        hidden = rng.random(len(h)) < 0.1
        k = ranked(hidden, rng)
        take, level = draw(k, w, hidden, rng)
        i = np.flatnonzero(hidden)
        t, v = take[i], w[i]
        used.append([float(v[level[i] == j].sum() / v.sum()) for j in range(n_levels)])
        same_state.append(float(v[st[i] == st[t]].sum() / v.sum()))
        for g, m in groups.items():
            m = m[i]
            for c in COSTS:
                y = a[c].to_numpy()
                for store, x, z in ((mean, y[i][m], y[t][m]), (share, (y[i][m] != 0).astype(float), (y[t][m] != 0).astype(float))):
                    p, d = v[m] / v[m].sum(), z - x
                    diff = float(p @ d)
                    store[g][c].append((float(p @ x), diff, float(np.sqrt(np.sum(p**2 * (d - diff) ** 2)))))
        total = a.sum(axis=1).to_numpy()
        q = lambda x: np.interp((.1, .5, .9), np.cumsum(v[np.argsort(x)]) / v.sum(), np.sort(x))  # noqa: E731
        pct.append((q(total[t]) / q(total[i]) - 1).tolist())
        for c in COSTS[:3]:
            y = a[c].to_numpy()
            s = pd.DataFrame({"s": st[i], "x": v * y[i], "z": v * y[t]}).groupby("s").sum()
            states[c].append(s)
    r, misses = {"homes": len(h), "level used": used, "same state": same_state, "groups": {}}, []
    for g in groups:
        for c in COSTS:
            x, d, se = (np.array(z) for z in zip(*mean[g][c], strict=True))
            rel, err = (d.mean() / x.mean(), float(np.sqrt((se**2).sum()) / len(SEEDS) / x.mean())) if x.mean() else (0.0 if not d.any() else 1.0, 0.0)
            x2, d2, se2 = (np.array(z) for z in zip(*share[g][c], strict=True))
            err2 = float(np.sqrt((se2**2).sum()) / len(SEEDS))
            lim, lim2 = min(max(.05, 3 * err), .15), min(max(.02, 3 * err2), .05)
            ok, ok2 = abs(rel) <= lim, abs(d2.mean()) <= lim2
            r["groups"].setdefault(g, {})[c] = {"real mean": float(x.mean()), "error": float(rel), "by seed": (d / np.where(x == 0, 1, x)).tolist(), "limit": lim, "real share": float(x2.mean()), "share error": float(d2.mean()), "share limit": lim2, "holds": bool(ok and ok2)}
            if g in ONLY_SHOWN:
                continue
            if not x2.mean() and d2.any():
                misses.append(f"{g}, {c}: drawn where none can be")
            if x2.mean() and not (ok and ok2):
                misses.append(f"{g}, {c}: mean {rel:+.1%} (limit {lim:.1%}), share {d2.mean():+.3f} (limit {lim2:.3f})")
    p = np.mean(pct, axis=0)
    r["percentiles, 10th 50th 90th"] = p.tolist()
    if (abs(p) > .05).any():
        misses.append(f"percentiles {p}")
    r["states within 10%"] = {}
    for c, parts in states.items():
        s = sum(parts[1:], parts[0])
        e = s["z"] / s["x"] - 1
        n = int((e.abs() <= .10).sum())
        r.setdefault("states within 10%, by seed", {})[c] = [int(((q["z"] / q["x"] - 1).abs() <= .10).sum()) for q in parts]
        r["states within 10%"][c] = [n, {str(q): float(z) for q, z in e[e.abs() > .10].items()}]
        if n < 45:
            misses.append(f"states, {c}: {n} within 10%")
    # The same recipients, twenty draws of donors: what one draw moves by itself.
    rng = np.random.default_rng(99)
    hidden = rng.random(len(h)) < 0.1
    i, again = np.flatnonzero(hidden), {g: {c: [] for c in COSTS} for g in groups}
    k = ranked(hidden, rng)
    for _ in range(20):
        take, _ = draw(k, w, hidden, rng)
        for g, m in groups.items():
            for c in COSTS:
                again[g][c].append(float(np.average(a[c].to_numpy()[take[i][m[i]]], weights=w[i][m[i]])))
    r["one draw, standard deviation"] = {g: {c: float(np.std(x, ddof=1) / np.mean(x)) if np.mean(x) else 0.0 for c, x in cs.items()} for g, cs in again.items()}
    r["misses"] = misses
    json.dump(r, open(out, "w"), indent=1)
    for g, cs in r["groups"].items():
        print(f"{g}: " + "; ".join(f"{c} {z['error']:+.1%} (limit {z['limit']:.1%}), share {z['share error']:+.3f}" for c, z in cs.items() if z["real mean"]))
    print("levels", np.round(np.mean(used, axis=0), 4).tolist(), "same state", round(float(np.mean(same_state)), 4), "percentiles", np.round(p, 4).tolist(), "states", {c: v[0] for c, v in r["states within 10%"].items()})
    print("one draw, standard deviation:", {g: {c[:9]: round(x, 3) for c, x in cs.items()} for g, cs in r["one draw, standard deviation"].items()})
    print("states by seed", r["states within 10%, by seed"])
    print("UNTOUCHED TEST:", "PASS" if not misses else "MISSED: " + " | ".join(misses))


if __name__ == "__main__":
    main(*sys.argv[1:])
