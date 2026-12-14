"""Control arm for the release replay: today's direct net-worth draw, redrawn.

The release replay compares the new balance-sheet draw with the release's own
net worth at the release's calibrated weights. Those weights were fitted with
that draw in the loss, so the comparison favours it. This script redraws
today's direct draw (main's ``impute_us_scf_net_worth``: one signed QRF on SCF
``networth`` and the shared eight predictors, the reference person's value per
household) on the same frame, at the same weights, with fresh seeds. The gap
between this and the release's own draw is the weight-selection effect; the
gap between this and the balance-sheet draw is what the change does.

Every number this writes is Observed from this run.

Usage: release_control.py <out_json> [seed ...]
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from release_replay import LIQUID, RELEASE, SCF, dist, liquid_vs_nw

from microcosm.build.us_runtime.scf_wealth import (
    _RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS,
    _RECIPIENT_INTEREST_DIVIDEND_COLUMNS,
    _RECIPIENT_SS_PENSION_COLUMNS,
    SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256,
    SCF_WEALTH_PREDICTORS,
    US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS,
    _draw_us_scf_targets,
    load_scf_2022_financial_asset_donor,
)


def main() -> None:
    out = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0]
    income_cols = (
        set(_RECIPIENT_INTEREST_DIVIDEND_COLUMNS)
        | set(_RECIPIENT_SS_PENSION_COLUMNS)
        | set(_RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS)
    )
    with pd.HDFStore(RELEASE, "r") as st:
        stored = set(st.select("person", start=0, stop=1).columns)
        person_cols = sorted(
            set(US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS)
            | {"A_LINENO", "person_household_id", "person_id", *LIQUID}
            | (income_cols & stored)
        )
        person = st.select("person", columns=person_cols).reset_index(drop=True)
        household = st.select(
            "household", columns=["household_id", "net_worth", "household_weight"]
        ).reset_index(drop=True)
    donor = load_scf_2022_financial_asset_donor(
        SCF, expected_member_sha256=SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256
    )
    w = household["household_weight"].to_numpy(float)
    hh_ids = pd.to_numeric(household["household_id"]).to_numpy()
    liquid_hh = (
        person[LIQUID]
        .sum(axis=1)
        .groupby(pd.to_numeric(person["person_household_id"]).to_numpy())
        .sum()
        .reindex(hh_ids)
        .fillna(0.0)
        .to_numpy(float)
    )
    released = pd.to_numeric(household["net_worth"]).to_numpy(float)
    res: dict = {
        "release_file": RELEASE,
        "predictors": list(SCF_WEALTH_PREDICTORS),
        "income_predictor_columns_absent_read_as_zero": sorted(
            income_cols - set(person.columns)
        ),
        "households": int(len(household)),
        "release_draw": {
            "liquid_vs_nw": liquid_vs_nw(liquid_hh, released, w),
            "net_worth": dist(released, w),
        },
        "direct8_redraw": {},
    }
    for seed in seeds:
        t1 = time.time()
        drawn, head_mask = _draw_us_scf_targets(
            person,
            donor,
            predictors=SCF_WEALTH_PREDICTORS,
            targets=("net_worth",),
            seed=seed,
            n_estimators=100,
        )
        heads = pd.to_numeric(person.loc[head_mask, "person_household_id"]).to_numpy()
        nw = (
            pd.Series(drawn["net_worth"].to_numpy(float), index=heads)
            .reindex(hh_ids)
            .to_numpy(float)
        )
        res["direct8_redraw"][str(seed)] = {
            "draw_s": time.time() - t1,
            "households_without_a_draw": int(np.isnan(nw).sum()),
            "liquid_vs_nw": liquid_vs_nw(liquid_hh, np.nan_to_num(nw), w),
            "net_worth": dist(np.nan_to_num(nw), w),
        }
        print(json.dumps({"seed": seed, "draw_s": time.time() - t1}), flush=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
