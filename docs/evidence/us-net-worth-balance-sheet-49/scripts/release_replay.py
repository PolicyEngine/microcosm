"""Replay the new balance-sheet draw on a published release frame.

Every number this writes is Observed from this run. It is a stage replay, not
a build: the release's own liquid leaves (head-carried bank, stock and bond
assets) and tenure columns feed ``impute_us_scf_balance_sheet`` at production
settings (real SCF 2022 donor, 100 trees). Those leaves predate the 2026-11-17
dollar fix and #1996, so this measures the balance-sheet draw on a realistic
frame, not the next release.

Usage: release_replay.py <out_json> [seed ...]
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from microcosm.build.gates import tail_concentration_gate
from microcosm.build.us_runtime.scf_wealth import (
    _RECIPIENT_BUSINESS_FARM_RENTAL_COLUMNS,
    _RECIPIENT_INTEREST_DIVIDEND_COLUMNS,
    _RECIPIENT_SS_PENSION_COLUMNS,
    SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256,
    SCF_BALANCE_SHEET_COMPONENTS,
    US_SCF_WEALTH_REQUIRED_SOURCE_COLUMNS,
    _household_head_mask,
    impute_us_scf_balance_sheet,
    load_scf_2022_financial_asset_donor,
)

RELEASE = (
    "/Users/maxghenis/.cache/huggingface/hub/datasets--policyengine--populace-us/snapshots/"
    "f188b6a5f9277ee2cec8ce06043f9315cc9e4502/releases/microcosm-us-2024-national/"
    "populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9/microcosm_us_2024.h5"
)
SCF = (
    "/Users/maxghenis/.cache/microcosm/scf/ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a/"
    "rscfp2022.dta"
)
LIQUID = ["bank_account_assets", "stock_assets", "bond_assets"]
SPM_TENURE = {1: "OWNER_WITH_MORTGAGE", 2: "OWNER_WITHOUT_MORTGAGE", 3: "RENTER"}
QS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]


def wquantile(x, w, qs):
    o = np.argsort(x, kind="stable")
    xs, ws = x[o], w[o]
    cw = np.cumsum(ws) / ws.sum()
    return [float(xs[min(np.searchsorted(cw, q), len(xs) - 1)]) for q in qs]


def dist(x, w):
    o = np.argsort(x, kind="stable")
    xs, ws = x[o], w[o]
    cw = np.cumsum(ws) / ws.sum()
    tot = float(np.sum(xs * ws))
    return {
        "quantiles": dict(zip([f"p{q * 100:g}" for q in QS], wquantile(x, w, QS))),
        "share_negative": float(np.sum(w * (x < 0)) / w.sum()),
        "share_zero": float(np.sum(w * (x == 0)) / w.sum()),
        "weighted_mean": tot / float(w.sum()),
        "total_trillions": tot / 1e12,
        "top_1pct_share": float(np.sum((xs * ws)[cw > 0.99]) / tot),
        "top_10pct_share": float(np.sum((xs * ws)[cw > 0.90]) / tot),
    }


def liquid_vs_nw(liq, nw, w):
    gt = liq > nw
    return {
        "share_liquid_gt_nw": float(np.sum(w * gt) / w.sum()),
        "share_liquid_gt_nw_and_nw_positive": float(
            np.sum(w * (gt & (nw > 0))) / w.sum()
        ),
        "share_liquid_gt_nw_and_nw_le_0": float(np.sum(w * (gt & (nw <= 0))) / w.sum()),
        "weighted_mean_gap_where_liquid_gt_nw": float(
            np.sum(w[gt] * (liq[gt] - nw[gt])) / max(w[gt].sum(), 1e-12)
        ),
    }


def main() -> None:
    out = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0]
    t0 = time.time()
    # The predictor table sums whichever optional income columns are present and
    # reads absent ones as 0, so select every one the release carries and record
    # the ones it lacks.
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
        person = st.select("person", columns=person_cols)
        household = st.select(
            "household",
            columns=["household_id", "tenure_type", "net_worth", "household_weight"],
        )
    person = person.reset_index(drop=True)
    household = household.reset_index(drop=True)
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
    res: dict = {
        "release_file": RELEASE,
        "own_children_carried": "own_children_in_household" in person.columns,
        "income_predictor_columns_absent_read_as_zero": sorted(
            income_cols - set(person.columns)
        ),
        "persons": int(len(person)),
        "households": int(len(household)),
        "spm_units": int(len(spm_unit)),
        "tenure_type_counts": household["tenure_type"]
        .astype(str)
        .value_counts()
        .to_dict(),
        "spm_unit_tenure_counts": spm_unit["spm_unit_tenure_type"]
        .value_counts()
        .to_dict(),
        "load_s": time.time() - t0,
    }
    w = household["household_weight"].to_numpy(float)
    hh_ids = pd.to_numeric(household["household_id"]).to_numpy()
    # Which member each head rule picks: the declared householder
    # (is_household_head, CPS P_SEQ == 1) or the lowest line number.
    declared = pd.to_numeric(person["is_household_head"]).to_numpy(float) == 1.0
    by_line = _household_head_mask(person)
    person_hh = pd.to_numeric(person["person_household_id"]).to_numpy()
    line = pd.to_numeric(person["A_LINENO"]).to_numpy(float)
    differ = pd.Series(declared != by_line).groupby(person_hh).any()
    differ_ids = differ.index[differ.to_numpy()]
    declared_line = pd.Series(line[declared], index=person_hh[declared])
    weight_by_hh = pd.Series(w, index=hh_ids)
    res["head_rules"] = {
        "households": int(differ.size),
        "declared_heads_per_household": pd.Series(declared.astype(int))
        .groupby(person_hh)
        .sum()
        .value_counts()
        .sort_index()
        .to_dict(),
        "households_where_rules_differ": int(len(differ_ids)),
        "weighted_households_where_rules_differ": float(
            weight_by_hh.reindex(differ_ids).sum()
        ),
        "declared_head_line_where_rules_differ": declared_line.reindex(differ_ids)
        .value_counts()
        .sort_index()
        .to_dict(),
        "households_with_declared_head_not_on_line_1": int((declared_line != 1).sum()),
    }
    print(json.dumps({"head_rules": res["head_rules"]}, default=str), flush=True)
    liquid_hh = (
        (
            person[LIQUID]
            .sum(axis=1)
            .groupby(pd.to_numeric(person["person_household_id"]).to_numpy())
            .sum()
        )
        .reindex(hh_ids)
        .fillna(0.0)
        .to_numpy(float)
    )
    old_nw = pd.to_numeric(household["net_worth"]).to_numpy(float)
    res["release_draw"] = {
        "liquid_vs_nw": liquid_vs_nw(liquid_hh, old_nw, w),
        "net_worth": dist(old_nw, w),
    }
    weight_by_person = (
        pd.Series(w, index=hh_ids)
        .reindex(pd.to_numeric(person["person_household_id"]).to_numpy())
        .to_numpy(float)
    )
    res["seeds"] = {}
    for seed in seeds:
        t1 = time.time()
        hh_res, person_res = impute_us_scf_balance_sheet(
            person,
            household,
            spm_unit,
            donor,
            person[LIQUID],
            seed=seed,
            n_estimators=100,
        )
        res.setdefault("head_selector", hh_res.attrs.get("head_selector"))
        nw = hh_res["net_worth"].to_numpy(float)
        sheet_liquid = hh_res["liquid_assets"].to_numpy(float)
        cols_hh = {
            "net_worth": nw,
            "household_business_assets_equity": hh_res[
                "household_business_assets_equity"
            ].to_numpy(float),
            "household_other_real_estate_equity": hh_res[
                "household_other_real_estate_equity"
            ].to_numpy(float),
        }
        home_equity = person_res["home_equity"].to_numpy(float)
        tail_values = {**cols_hh, "home_equity": home_equity}
        tail_weights = {**{k: w for k in cols_hh}, "home_equity": weight_by_person}
        # The build checks only sparse columns (nonzero share <= 5% of the entity's records);
        # run the gate's arithmetic on all four to see where each would land.
        gate = tail_concentration_gate(
            tail_values,
            tail_weights,
            top_k=100,
            max_top_share=0.75,
            min_nonzero_records=500,
        )
        owner = (
            household["tenure_type"]
            .astype(str)
            .isin(["OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT"])
            .to_numpy()
        )
        res["seeds"][str(seed)] = {
            "draw_s": time.time() - t1,
            "liquid_matches_release": bool(np.allclose(sheet_liquid, liquid_hh)),
            "liquid_vs_nw": liquid_vs_nw(sheet_liquid, nw, w),
            "net_worth": dist(nw, w),
            "record_nonzero_share": {
                k: float(np.mean(v != 0)) for k, v in tail_values.items()
            },
            "weighted_nonzero_share": {
                **{
                    k: float(np.sum(w * (v != 0)) / w.sum()) for k, v in cols_hh.items()
                },
                # Counts nonzero residence value, not equity; see the README errata.
                "home_equity_households": float(
                    np.sum(
                        w * (hh_res["scf_primary_residence_value"].to_numpy(float) != 0)
                    )
                    / w.sum()
                ),
            },
            "tail_top100_share_all_columns": gate.details.get("top_share")
            if hasattr(gate, "details")
            else str(gate),
            "component_totals_trillions": {
                c: float(np.sum(w * hh_res[c].to_numpy(float)) / 1e12)
                for c in SCF_BALANCE_SHEET_COMPONENTS
            },
            "home_equity_total_trillions": float(
                np.sum(weight_by_person * home_equity) / 1e12
            ),
            "owner_share": float(np.sum(w * owner) / w.sum()),
            "renters_with_home_value": int(
                np.sum(
                    ~owner
                    & (hh_res["scf_primary_residence_value"].to_numpy(float) != 0)
                )
            ),
            "identity_max_gap": float(
                np.max(
                    np.abs(
                        sheet_liquid
                        + sum(
                            s * hh_res[c].to_numpy(float)
                            for c, (_, s) in SCF_BALANCE_SHEET_COMPONENTS.items()
                        )
                        - nw
                    )
                )
            ),
        }
        print(
            json.dumps({"seed": seed, "draw_s": res["seeds"][str(seed)]["draw_s"]}),
            flush=True,
        )
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
