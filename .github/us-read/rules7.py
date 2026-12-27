"""The matching rules for owned homes, seventh version: the sixth, with home value and income taken by rank.

In nine states the CPS's typical value differs from the ACS's by more than 10%. So a CPS home's value and income only say where it stands among its state's homes with the same loan answer;
the ACS amount at that rank decides which group it draws from. Mobile homes and all other homes have their own order. A group needs ten donors, for mobile homes five.

The number of homes in the building isn't used: the CPS counts twice as many owners in shared buildings as the ACS, so matching on it adds 42% to the fees.
Boats and vans give no costs to anybody.
"""
import holdout as H
import numpy as np
import pandas as pd

FEW = {"mobile": 5, "other": 10}
A, B = ["t", "snap", "st"], ["t", "st"]
OTHER = [A + ["val", "inc3", "old", "size"], A + ["val", "inc3", "old"], A + ["val", "inc3"], A + ["val3", "inc3"], A + ["val3"], A, B, ["t"]]
MOBILE = [A + ["valf", "inc3", "old", "size"], A + ["valf", "inc3", "old"], A + ["valf", "inc3"], A + ["valf"], B + ["valf", "inc3"], B + ["valf"], B + ["val4"], ["t", "valf"], B, ["t"]]


def keys(h):
    k = H.keys(h)
    k["valf"] = pd.cut(h["VALP"], [0, 2e4, 5e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5, 8e5, 1.2e6, 1e9], labels=False).fillna(-1).astype(int)
    k["val4"] = pd.cut(h["VALP"], [0, 5e4, 1.5e5, 3e5, 1e9], labels=False).fillna(-1).astype(int)
    return k


def at_rank(x, w, cell, y, v, other, rng):
    """For each x the y at the same weighted rank in its cell. Equal answers get random ranks inside their share, so that round numbers don't pile up."""
    out = np.full(len(x), np.nan)
    a, b = pd.Series(np.arange(len(x))).groupby(cell).indices, pd.Series(np.arange(len(y))).groupby(other).indices
    for c, i in a.items():
        j = b.get(c, np.empty(0, int))
        if len(i) < 50 or len(j) < 50:
            continue
        o = np.lexsort((rng.random(len(i)), x[i]))
        u = np.empty(len(i))
        u[o] = (np.cumsum(w[i][o]) - w[i][o] * rng.random(len(i))) / w[i].sum()
        q = np.argsort(y[j], kind="stable")
        cum = np.cumsum(v[j][q]) / v[j].sum()
        out[i] = y[j][q][np.minimum(np.searchsorted(cum, u, "left"), len(j) - 1)]
    return out


def by_rank(h, hidden, rng):
    """The frame with the hidden homes' value and income replaced by the donors' amounts at the same rank: state, loan and mobile or not; where a cell has under 50 homes, the country's."""
    h, i, j = h.copy(), np.flatnonzero(hidden), np.flatnonzero(~hidden & (h["BLD"] != 10).to_numpy())
    mobile, w = (h["BLD"] == 1).astype(int).to_numpy(), h["WGTP"].to_numpy(float)
    fine = (h["STATE"].astype(int) * 100 + h["TEN"].astype(int) * 10).to_numpy() + mobile
    wide = fine % 100
    amounts = {"VALP": h["VALP"].to_numpy(float), "HINCP": (h["HINCP"] * h["ADJINC"] / 1e6).to_numpy(float)}
    for name, x in amounts.items():
        z = at_rank(x[i], w[i], fine[i], x[j], w[j], fine[j], rng)
        z = np.where(np.isnan(z), at_rank(x[i], w[i], wide[i], x[j], w[j], wide[j], rng), z)
        assert not np.isnan(z).any()
        x[i] = z
        h[name] = x
    h["ADJINC"] = 1_000_000
    return h


def draw(k, w, hidden, rng):
    """One donor home for each hidden home. Mobile homes draw only from mobile homes."""
    mobile, boat = k["b3"].to_numpy() == 0, k["b3"].to_numpy() == 3
    take, level = np.full(len(k), -1, dtype=np.int64), np.full(len(k), -1)
    for name, group, levels in (("mobile", mobile, MOBILE), ("other", ~mobile, OTHER)):
        H.FEW = FEW[name]
        t, lv = H.draw(k, w, pd.DataFrame({"hidden": hidden & group, "pool": ~hidden & group & ~boat}), levels, rng)
        m = hidden & group
        take[m], level[m] = t[m], lv[m]
    assert (take[hidden] >= 0).all() and (mobile[take[hidden]] == mobile[hidden]).all()
    return take, level
