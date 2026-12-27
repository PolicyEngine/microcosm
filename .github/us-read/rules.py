"""The matching rules for owned homes, second version. Mobile homes and all other homes have their own order; a group needs ten donors."""
import holdout as H
import numpy as np
import pandas as pd

FEW = 10
A, B = ["t", "snap", "st"], ["t", "st"]
OTHER = [A + ["b3", "val", "inc3", "old", "size"], A + ["b3", "val", "inc3", "old"], A + ["b3", "val", "inc3"], A + ["b3", "val3", "inc3"], A + ["b3", "val3"], A + ["b3"], ["t", "snap", "b3"], ["t", "b3"]]
MOBILE = [A + ["valf", "inc3", "old", "size"], A + ["valf", "inc3", "old"], A + ["valf", "inc3"], A + ["valf"], B + ["valf", "inc3"], B + ["valf"], B + ["val3"], B, ["t"]]


def keys(h):
    k = H.keys(h)
    k["valf"] = pd.cut(h["VALP"], [0, 2e4, 5e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5, 8e5, 1.2e6, 1e9], labels=False).fillna(-1).astype(int)
    return k


def draw(k, w, hidden, rng):
    """One donor home for each hidden home. Mobile homes draw only from mobile homes."""
    H.FEW = FEW
    mobile = k["b3"].to_numpy() == 0
    take, level = np.full(len(k), -1, dtype=np.int64), np.full(len(k), -1)
    for group, levels in ((mobile, MOBILE), (~mobile, OTHER)):
        t, lv = H.draw(k, w, pd.DataFrame({"hidden": hidden & group, "pool": ~hidden & group}), levels, rng)
        m = hidden & group
        take[m], level[m] = t[m], lv[m]
    assert (take[hidden] >= 0).all() and (mobile[take[hidden]] == mobile[hidden]).all()
    return take, level
