"""Run the production SCF donor loader on the pinned summary extract (identity check included)."""

import json

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.scf_wealth import (
    _SCF_SENTINELS,
    SCF_BALANCE_SHEET_COMPONENTS,
    load_scf_2022_financial_asset_donor,
    read_scf_2022_summary_extract,
)
from microcosm.build.us_runtime.scf_wealth import (
    SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256 as SHA,
)

PATH = "/Users/maxghenis/.cache/microcosm/scf/ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a/rscfp2022.dta"
raw = read_scf_2022_summary_extract(PATH, expected_member_sha256=SHA)
cols = ["networth", "liq", "stocks", "nmmf", "bond"] + [
    c for cs, _ in SCF_BALANCE_SHEET_COMPONENTS.values() for c in cs
]
sentinel_cells = {
    c: int(pd.to_numeric(raw[c]).isin(_SCF_SENTINELS).sum()) for c in cols
}
donor = load_scf_2022_financial_asset_donor(PATH, expected_member_sha256=SHA)
liquid = donor[["bank_account_assets", "stock_assets", "bond_assets"]].sum(axis=1)
signed = sum(sign * donor[c] for c, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items())
gap = (liquid + signed - donor["net_worth"]).abs()
w = donor["scf_weight"].to_numpy(float)
print(
    json.dumps(
        {
            "rows": int(len(donor)),
            "max_identity_gap_dollars": float(gap.max()),
            "rows_gap_over_0.01": int((gap > 0.01).sum()),
            "sentinel_valued_cells": {k: v for k, v in sentinel_cells.items() if v},
            "homeowner_weighted_share": float(
                np.sum(w * donor["is_homeowner"]) / w.sum()
            ),
            "mortgage_weighted_share": float(
                np.sum(w * donor["has_mortgage"]) / w.sum()
            ),
            "liquid_gt_nw_weighted_share": float(
                np.sum(w * (liquid > donor["net_worth"])) / w.sum()
            ),
        },
        indent=1,
    )
)
