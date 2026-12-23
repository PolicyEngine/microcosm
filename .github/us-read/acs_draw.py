"""The stand-in fill for microcosm#2242: a property tax amount for each owner household, drawn from 2024 ACS PUMS owners."""
import numpy as np, pandas as pd

CELL = ["state_fips", "old", "snap"]


def donors(path):
    d = pd.read_parquet(path); d = d[d.TEN.isin([1, 2]) & (d.WGTP > 0)]
    d = pd.DataFrame({"state_fips": d.STATE, "old": d.R65 > 0, "snap": d.FS == 1, "income": d.HINCP, "tax": d.TAXAMT, "weight": d.WGTP})
    return dict(list(d.groupby(CELL)))


def ranks(g):
    """Rows sorted by income, with each row's weighted midpoint rank in its cell."""
    g = g.sort_values("income", kind="stable"); c = g.weight.cumsum() - g.weight / 2
    return g, (c / g.weight.sum()).values


def draw(hh, d, seed):
    """One amount per row of hh (NaN to 0 for renters). hh needs owner, weight, income and the cell columns, on a 0..n-1 index."""
    rng, filled = np.random.default_rng(seed), np.zeros(len(hh))
    for key, g in hh[hh.owner & (hh.weight > 0)].groupby(CELL):
        g, r = ranks(g); q, dr = ranks(d[key])
        half = max(0.05, 15 / len(q))
        at = np.clip(r + rng.uniform(-half, half, len(r)), 0, 1)
        filled[g.index.values] = q.tax.values[np.clip(np.searchsorted(dr, at), 0, len(q) - 1)]
    return filled
