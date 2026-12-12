"""Replay the balance sheet on the release frame with freshly drawn SCF leaves.

The release replay conditions the balance-sheet chain on the release's own
liquid leaves: a 50/50 SIPP/SCF blend drawn before the 2026-11-17 dollar fix
and before #1996. This script separates the leaves from the chain:

- ``scf_leaves``: the current SCF asset draw (``impute_us_scf_financial_assets``,
  the nine predictors) on the release frame, then the balance-sheet chain on
  those leaves, with the same seed for both, as the stage does. No SIPP leaves.
- ``direct8_redraw``: more seeds of today's direct net-worth draw (main's
  ``impute_us_scf_net_worth``: the shared eight predictors), to measure its
  seed spread.

All at the release's own household weights. Every number this writes is
Observed from this run.

Usage: release_scf_leaves.py <out_json> --chain SEED [SEED ...] --direct SEED [SEED ...]
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from release_replay import LIQUID, RELEASE, SCF, SPM_TENURE, dist, liquid_vs_nw

from microcosm.build.us_runtime.scf_wealth import (
    _RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS,
    _RECIPIENT_INTEREST_DIVIDEND_COLUMNS,
    _RECIPIENT_SS_PENSION_COLUMNS,
    SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256,
    SCF_BALANCE_SHEET_COMPONENTS,
    SCF_WEALTH_PREDICTORS,
    US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS,
    _draw_us_scf_targets,
    impute_us_scf_balance_sheet,
    impute_us_scf_financial_assets,
    load_scf_2022_financial_asset_donor,
)


def _seeds(flag: str) -> list[int]:
    args = sys.argv[2:]
    if flag not in args:
        return []
    out = []
    for token in args[args.index(flag) + 1 :]:
        if token.startswith("--"):
            break
        out.append(int(token))
    return out


def main() -> None:
    out = sys.argv[1]
    chain_seeds, direct_seeds = _seeds("--chain"), _seeds("--direct")
    income_cols = (
        set(_RECIPIENT_INTEREST_DIVIDEND_COLUMNS)
        | set(_RECIPIENT_SS_PENSION_COLUMNS)
        | set(_RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS)
    )
    with pd.HDFStore(RELEASE, "r") as st:
        stored = set(st.select("person", start=0, stop=1).columns)
        person_cols = sorted(
            set(US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS)
            | {
                "A_LINENO",
                "is_household_head",
                "person_household_id",
                "person_spm_unit_id",
                "SPM_TENMORTSTATUS",
                "person_id",
                *LIQUID,
            }
            | (income_cols & stored)
            | ({"own_children_in_household"} & stored)
        )
        person = st.select("person", columns=person_cols).reset_index(drop=True)
        household = st.select(
            "household",
            columns=["household_id", "tenure_type", "net_worth", "household_weight"],
        ).reset_index(drop=True)
    first = person.drop_duplicates("person_spm_unit_id")
    spm_unit = pd.DataFrame(
        {
            "spm_unit_id": first["person_spm_unit_id"].to_numpy(),
            "spm_unit_tenure_type": pd.to_numeric(
                first["SPM_TENMORTSTATUS"], errors="coerce"
            )
            .map(SPM_TENURE)
            .fillna("RENTER")
            .to_numpy(),
        }
    )
    donor = load_scf_2022_financial_asset_donor(
        SCF, expected_member_sha256=SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256
    )
    w = household["household_weight"].to_numpy(float)
    hh_ids = pd.to_numeric(household["household_id"]).to_numpy()
    person_hh = pd.to_numeric(person["person_household_id"]).to_numpy()

    def household_liquid(leaves: pd.DataFrame) -> np.ndarray:
        return (
            leaves[LIQUID]
            .sum(axis=1)
            .groupby(person_hh)
            .sum()
            .reindex(hh_ids)
            .fillna(0.0)
            .to_numpy(float)
        )

    release_liquid = household_liquid(person)
    res: dict = {
        "release_file": RELEASE,
        "own_children_carried": "own_children_in_household" in person.columns,
        "income_predictor_columns_absent_read_as_zero": sorted(
            income_cols - set(person.columns)
        ),
        "households": int(len(household)),
        "release_liquid_total_trillions": float(np.sum(w * release_liquid) / 1e12),
        "release_liquid_by_leaf_trillions": {
            c: float(
                np.sum(
                    w
                    * person[c]
                    .groupby(person_hh)
                    .sum()
                    .reindex(hh_ids)
                    .fillna(0.0)
                    .to_numpy(float)
                )
                / 1e12
            )
            for c in LIQUID
        },
        "scf_leaves": {},
        "direct8_redraw": {},
    }
    for seed in chain_seeds:
        t1 = time.time()
        leaves = impute_us_scf_financial_assets(
            person, donor, seed=seed, n_estimators=100
        )
        leaves = leaves.loc[:, LIQUID]
        liquid = household_liquid(leaves)
        t_leaves = time.time() - t1
        hh_res, _person_res = impute_us_scf_balance_sheet(
            person, household, spm_unit, donor, leaves, seed=seed, n_estimators=100
        )
        res.setdefault("head_selector", hh_res.attrs.get("head_selector"))
        nw = hh_res["net_worth"].to_numpy(float)
        res["scf_leaves"][str(seed)] = {
            "leaves_s": t_leaves,
            "chain_s": time.time() - t1 - t_leaves,
            "sheet_liquid_matches_leaves": bool(
                np.allclose(hh_res["liquid_assets"].to_numpy(float), liquid)
            ),
            "liquid_total_trillions": float(np.sum(w * liquid) / 1e12),
            "liquid_by_leaf_trillions": {
                c: float(
                    np.sum(
                        w
                        * leaves[c]
                        .groupby(person_hh)
                        .sum()
                        .reindex(hh_ids)
                        .fillna(0.0)
                        .to_numpy(float)
                    )
                    / 1e12
                )
                for c in LIQUID
            },
            "components_net_trillions": float(
                np.sum(
                    w
                    * sum(
                        s * hh_res[c].to_numpy(float)
                        for c, (_, s) in SCF_BALANCE_SHEET_COMPONENTS.items()
                    )
                )
                / 1e12
            ),
            "liquid_vs_nw": liquid_vs_nw(liquid, nw, w),
            "net_worth": dist(nw, w),
        }
        print(json.dumps({"chain_seed": seed, "s": time.time() - t1}), flush=True)
    for seed in direct_seeds:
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
            "liquid_vs_nw": liquid_vs_nw(release_liquid, np.nan_to_num(nw), w),
            "net_worth": dist(np.nan_to_num(nw), w),
        }
        print(json.dumps({"direct_seed": seed, "s": time.time() - t1}), flush=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
