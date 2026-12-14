"""Weighted share of households whose bank+stock+bond exceeds net worth: shipped release vs SCF 2022 itself."""

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/maxghenis/reviews/net-worth-components/scripts")
from scf_load import load

REL = sys.argv[1]
out = {"release_file": REL}
st = pd.HDFStore(REL, "r")
hh = st.select("/household", columns=["household_id", "net_worth", "household_weight"])
pp = st.select(
    "/person",
    columns=[
        "person_household_id",
        "bank_account_assets",
        "stock_assets",
        "bond_assets",
    ],
)
st.close()
pp["liquid"] = pp[["bank_account_assets", "stock_assets", "bond_assets"]].sum(axis=1)
liq = pp.groupby("person_household_id")["liquid"].sum()
hh["liquid"] = liq.reindex(hh["household_id"].to_numpy()).fillna(0.0).to_numpy()
w = hh["household_weight"].to_numpy(float)
W = w.sum()
nw = hh["net_worth"].to_numpy(float)
L = hh["liquid"].to_numpy(float)


def sh(m):
    return float(np.sum(w * m) / W)


out["release"] = {
    "households_weighted_millions": W / 1e6,
    "share_liquid_gt_nw": sh(L > nw),
    "share_liquid_gt_nw_and_nw_positive": sh((L > nw) & (nw > 0)),
    "share_liquid_gt_nw_and_nw_le_0": sh((L > nw) & (nw <= 0)),
    "share_nw_negative": sh(nw < 0),
    "share_liquid_gt_nw_among_liquid_positive": float(
        np.sum(w * ((L > nw) & (L > 0))) / np.sum(w * (L > 0))
    ),
    "weighted_mean_gap_where_liquid_gt_nw": float(
        np.sum(w * np.where(L > nw, L - nw, 0)) / np.sum(w * (L > nw))
    ),
    "total_nw_trillions": float(np.sum(w * nw) / 1e12),
    "total_liquid_trillions": float(np.sum(w * L) / 1e12),
}
# SCF 2022 itself (2022 dollars): liq + stocks + nmmf + bond vs networth
raw = load()
ws = raw["wgt"].to_numpy(float)
Ws = ws.sum()
Ls = sum(
    pd.to_numeric(raw[c]).to_numpy(float) for c in ["liq", "stocks", "nmmf", "bond"]
)
nws = pd.to_numeric(raw["networth"]).to_numpy(float)


def shs(m):
    return float(np.sum(ws * m) / Ws)


out["scf_2022"] = {
    "households_weighted_millions": Ws / 1e6,
    "share_liquid_gt_nw": shs(Ls > nws),
    "share_liquid_gt_nw_and_nw_positive": shs((Ls > nws) & (nws > 0)),
    "share_liquid_gt_nw_and_nw_le_0": shs((Ls > nws) & (nws <= 0)),
    "share_nw_negative": shs(nws < 0),
    "share_liquid_gt_nw_among_liquid_positive": float(
        np.sum(ws * ((Ls > nws) & (Ls > 0))) / np.sum(ws * (Ls > 0))
    ),
    "weighted_mean_gap_where_liquid_gt_nw": float(
        np.sum(ws * np.where(Ls > nws, Ls - nws, 0)) / np.sum(ws * (Ls > nws))
    ),
    "total_nw_trillions": float(np.sum(ws * nws) / 1e12),
    "total_liquid_trillions": float(np.sum(ws * Ls) / 1e12),
}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[2], "w"), indent=1)
