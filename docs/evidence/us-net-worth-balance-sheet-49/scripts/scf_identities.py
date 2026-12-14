"""Check SCF 2022 balance-sheet identities and sign support (Observed)."""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/maxghenis/reviews/net-worth-components/scripts")
from scf_load import load

raw = load()
w = raw["wgt"].to_numpy(float)


def v(c):
    return pd.to_numeric(raw[c], errors="coerce").to_numpy(float)


ids = {
    "fin": [
        "liq",
        "cds",
        "nmmf",
        "stocks",
        "bond",
        "retqliq",
        "savbnd",
        "cashli",
        "othma",
        "othfin",
    ],
    "nfin": ["vehic", "houses", "oresre", "nnresre", "bus", "othnfin"],
    "asset": ["fin", "nfin"],
    "debt": ["mrthel", "resdbt", "othloc", "ccbal", "install", "odebt"],
    "mrthel": ["nh_mort", "heloc"],
    "install": ["veh_inst", "edn_inst", "oth_inst"],
    "bus": ["actbus", "nonactbus"],
}
for tot, parts in ids.items():
    d = v(tot) - sum(v(p) for p in parts)
    print(
        f"{tot} - sum{parts}: max|diff|={np.nanmax(np.abs(d)):.4g} weighted share diff>1: {np.sum(w * (np.abs(d) > 1)) / w.sum():.4f}"
    )
d = v("networth") - (v("asset") - v("debt"))
print("networth - (asset-debt) max|diff|", np.nanmax(np.abs(d)))
d = v("homeeq") - (v("houses") - v("mrthel"))
print(
    "homeeq - (houses - mrthel) max|diff|",
    np.nanmax(np.abs(d)),
    "share>1",
    np.sum(w * (np.abs(d) > 1)) / w.sum(),
)
print(
    "\ncomponent sign support (weighted share neg / zero / pos; weighted total $bn in 2022 dollars; note wgt sums 5 implicates so divide by 5):"
)
allc = sorted(set(sum(ids.values(), [])) | set(ids) | {"networth", "homeeq"})
W = w.sum()
for c in allc:
    x = v(c)
    print(
        f"{c:10s} neg={np.sum(w * (x < 0)) / W:.4f} zero={np.sum(w * (x == 0)) / W:.4f} pos={np.sum(w * (x > 0)) / W:.4f} total={np.sum(w * x) / 1e9:,.0f}bn sentinel_min={np.nanmin(x):.0f}"
    )
print(
    "rows",
    len(raw),
    "families",
    raw["yy1"].nunique(),
    "implicates per family",
    raw.groupby("yy1").size().value_counts().to_dict(),
)
print("sum wgt (households, millions)", w.sum() / 1e6)
