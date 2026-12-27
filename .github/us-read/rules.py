"""The matching rules for owned homes, fourth version. Mobile homes, homes in shared buildings and all other homes have their own order. A group needs ten donors, for mobile homes five."""
import os

import holdout as H
import numpy as np
import pandas as pd

FEW = {"mobile": 5, "shared": 10, "other": 10}
A, B = ["t", "snap", "st"], ["t", "st"]
OTHER = [A + ["b3", "val", "inc3", "old", "size"], A + ["b3", "val", "inc3", "old"], A + ["b3", "val", "inc3"], A + ["b3", "val3", "inc3"], A + ["b3", "val3"], A + ["b3"], ["t", "snap", "b3"], ["t", "b3"]]
TOP = [A + ["bld", "val", "inc3", "old", "size"], A + ["bld", "val", "inc3", "old"], A + ["bld", "val", "inc3"], A + ["bld", "val"]]
ORDERS = {
    "a": TOP + [A + ["b2", "val3"], A + ["b2"], ["t", "snap", "bld", "val3"], ["t", "snap", "bld"], ["t", "bld"]],
    "b": TOP + [A + ["b2", "val"], A + ["b2", "val3"], ["t", "snap", "bld", "val"], ["t", "snap", "bld", "val3"], ["t", "snap", "bld"], ["t", "bld"]],
    "c": TOP + [["t", "snap", "bld", "val", "inc3"], ["t", "snap", "bld", "val"], ["t", "snap", "bld", "val3"], ["t", "snap", "bld"], ["t", "bld"]],
}
SHARED = ORDERS[os.environ.get("SHARED_ORDER", "a")]
MOBILE = [A + ["valf", "inc3", "old", "size"], A + ["valf", "inc3", "old"], A + ["valf", "inc3"], A + ["valf"], B + ["valf", "inc3"], B + ["valf"], B + ["val4"], ["t", "valf"], B, ["t"]]


def keys(h):
    k = H.keys(h)
    k["valf"] = pd.cut(h["VALP"], [0, 2e4, 5e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5, 8e5, 1.2e6, 1e9], labels=False).fillna(-1).astype(int)
    k["b2"] = (k["bld"] >= 4).astype(int)  # two to four homes, five or more
    k["val4"] = pd.cut(h["VALP"], [0, 5e4, 1.5e5, 3e5, 1e9], labels=False).fillna(-1).astype(int)
    return k


def draw(k, w, hidden, rng):
    """One donor home for each hidden home. Mobile homes draw only from mobile homes."""
    mobile, shared = k["b3"].to_numpy() == 0, k["b3"].to_numpy() == 2
    take, level = np.full(len(k), -1, dtype=np.int64), np.full(len(k), -1)
    for name, group, levels in (("mobile", mobile, MOBILE), ("shared", shared, SHARED), ("other", ~mobile & ~shared, OTHER)):
        H.FEW = FEW[name]
        t, lv = H.draw(k, w, pd.DataFrame({"hidden": hidden & group, "pool": ~hidden & group}), levels, rng)
        m = hidden & group
        take[m], level[m] = t[m], lv[m]
    assert (take[hidden] >= 0).all() and (mobile[take[hidden]] == mobile[hidden]).all()
    return take, level
