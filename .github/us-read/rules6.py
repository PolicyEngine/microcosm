"""The matching rules for owned homes, sixth version. Mobile homes and all other homes have their own order. A group needs ten donors, for mobile homes five.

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
