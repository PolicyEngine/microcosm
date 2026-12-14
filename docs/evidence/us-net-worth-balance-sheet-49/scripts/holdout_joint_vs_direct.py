"""Family-split SCF 2022 holdout: joint chained balance-sheet draw vs direct net-worth draw.

Every number this writes is Observed from this run. Usage:
  holdout_joint_vs_direct.py <out_dir> <split_seed> [<split_seed> ...]

Arms (all microcosm.fit.QRF, n_estimators=100, weighted by SCF wgt, fit on the
training families' rows, all five implicates):
  direct8   QRF(net_worth | shared 8 predictors)             today's net-worth draw
  direct9  QRF(net_worth | 1996 nine predictors (shared eight + business income))            predictor effect alone
  assets9  QRF(bank, stock, bond | nine)                    1712's SCF liquid draw
  joint9   QRF(17 balance-sheet components | nine), chained; net worth = assets - debts
  joint8    the same chain on the shared eight predictors
  cond9    assets9's liquid leaves, then QRF(other 14 components | nine + the three liquid leaves)
  cond9_tenure  cond9 plus owner and mortgage flags as predictors, structural zeros after;
                 its own seed stream, balance_sheet_model_seed(split seed), as production
  cond9_tenure_shared_seed  the same on the liquid draw's seed (row i reuses its bank uniforms)
  cond9_true_liquid  the same fit, conditioned on the holdout's true liquid leaves
  hotdeck_uncond  a weighted random training row per holdout row (no predictors): the floor
Noise floor for marginals: the training families' own truth vs the holdout truth.
Truth: the holdout families' own SCF values (all five implicates, wgt).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/maxghenis/reviews/net-worth-components/scripts")
from scf_load import load  # noqa: E402

from microcosm.build.us_runtime.scf_wealth import (  # noqa: E402
    SCF_WEALTH_PREDICTORS,
    _decode_scf_business_farm_rental_income,
    _scf_summary_predictor_table,
    balance_sheet_model_seed,
)
from microcosm.fit import QRF  # noqa: E402

NINE = (*SCF_WEALTH_PREDICTORS, "business_farm_rental_income")
EIGHT = tuple(SCF_WEALTH_PREDICTORS)

# (target name, SCF summary-extract columns summed, side)
COMPONENTS: list[tuple[str, tuple[str, ...], str]] = [
    ("bank_account_assets", ("liq",), "asset"),
    ("stock_assets", ("stocks", "nmmf"), "asset"),
    ("bond_assets", ("bond",), "asset"),
    ("primary_residence_value", ("houses",), "asset"),
    ("primary_residence_debt", ("mrthel",), "debt"),
    ("retirement_assets", ("retqliq",), "asset"),
    ("business_equity", ("bus",), "asset"),
    ("other_residential_real_estate_value", ("oresre",), "asset"),
    ("other_residential_real_estate_debt", ("resdbt",), "debt"),
    ("nonresidential_real_estate_equity", ("nnresre",), "asset"),
    ("household_vehicles_value", ("vehic",), "asset"),
    ("vehicle_debt", ("veh_inst",), "debt"),
    ("education_debt", ("edn_inst",), "debt"),
    ("credit_card_debt", ("ccbal",), "debt"),
    ("other_financial_assets", ("cds", "savbnd", "cashli", "othma", "othfin"), "asset"),
    ("other_nonfinancial_assets", ("othnfin",), "asset"),
    ("other_debt", ("oth_inst", "othloc", "odebt"), "debt"),
]
TARGETS = [name for name, _, _ in COMPONENTS]
ASSETS = [name for name, _, side in COMPONENTS if side == "asset"]
DEBTS = [name for name, _, side in COMPONENTS if side == "debt"]
LIQUID = ["bank_account_assets", "stock_assets", "bond_assets"]
W = "scf_weight"
import os  # noqa: E402

# HOLDOUT_LEAN=1 skips the arms #1996's merge made moot (joint8) or that the
# tenure arm supersedes (cond9, cond9_true_liquid), and runs the shared-seed arm
# on split 0 only.
LEAN = os.environ.get("HOLDOUT_LEAN") == "1"
N_EST = int(
    os.environ.get("HOLDOUT_N_EST", "100")
)  # 100 = production _DEFAULT_N_ESTIMATORS


def donor_table() -> pd.DataFrame:
    raw = load()
    donor = _scf_summary_predictor_table(raw).copy()
    donor["business_farm_rental_income"] = _decode_scf_business_farm_rental_income(
        raw["bussefarminc"]
    )
    donor["market_income"] = (
        donor["employment_income"]
        + donor["business_farm_rental_income"]
        + donor["interest_dividend_income"]
        + donor["social_security_pension_income"]
    )
    for name, cols, _ in COMPONENTS:
        donor[name] = sum(
            pd.to_numeric(raw[c], errors="coerce").fillna(0.0).to_numpy(float)
            for c in cols
        )
    donor["net_worth"] = pd.to_numeric(raw["networth"], errors="coerce").to_numpy(float)
    donor["family"] = pd.to_numeric(raw["yy1"]).to_numpy(int)
    donor["is_homeowner"] = (donor["primary_residence_value"] > 0).astype(float)
    donor["has_mortgage"] = (donor["primary_residence_debt"] > 0).astype(float)
    identity = donor[ASSETS].sum(axis=1) - donor[DEBTS].sum(axis=1) - donor["net_worth"]
    assert float(identity.abs().max()) < 1e-3, (
        f"component identity fails: {identity.abs().max()}"
    )
    return donor.loc[donor[W] > 0].reset_index(drop=True)


def wquantile(x: np.ndarray, w: np.ndarray, qs) -> list[float]:
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cw = np.cumsum(ws) / ws.sum()
    return [float(xs[min(np.searchsorted(cw, q), len(xs) - 1)]) for q in qs]


def wks(
    a: np.ndarray, b: np.ndarray, w: np.ndarray, wb: np.ndarray | None = None
) -> float:
    """Weighted two-sample KS; b takes weights wb (default: the same w)."""
    wb = w if wb is None else wb
    grid = np.unique(np.concatenate([a, b]))

    def ecdf(x, ww):
        o = np.argsort(x, kind="stable")
        cw = np.concatenate([[0.0], np.cumsum(ww[o])]) / ww.sum()
        return cw[np.searchsorted(x[o], grid, side="right")]

    return float(np.max(np.abs(ecdf(a, w) - ecdf(b, wb))))


def ww1_asinh(
    a: np.ndarray, b: np.ndarray, w: np.ndarray, wb: np.ndarray | None = None
) -> float:
    """Weighted Wasserstein-1 on asinh(x / 10,000): scale-free across the sign."""
    wb = w if wb is None else wb
    qs = np.linspace(0.0005, 0.9995, 2000)
    fa = np.arcsinh(np.array(wquantile(a, w, qs)) / 1e4)
    fb = np.arcsinh(np.array(wquantile(b, wb, qs)) / 1e4)
    return float(np.mean(np.abs(fa - fb)))


def top_shares(x: np.ndarray, w: np.ndarray) -> dict[str, float]:
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cw = np.cumsum(ws) / ws.sum()
    tot = float(np.sum(xs * ws))

    def above(q):
        return float(np.sum((xs * ws)[cw > q]) / tot)

    return {
        "top_1pct": above(0.99),
        "top_10pct": above(0.90),
        "bottom_50pct": float(np.sum((xs * ws)[cw <= 0.5]) / tot),
    }


QS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]


def nw_summary(truth: np.ndarray, arm: np.ndarray, w: np.ndarray) -> dict:
    W_ = w.sum()
    return {
        "quantiles": dict(zip([f"p{q * 100:g}" for q in QS], wquantile(arm, w, QS))),
        "share_negative": float(np.sum(w * (arm < 0)) / W_),
        "share_zero": float(np.sum(w * (arm == 0)) / W_),
        "share_below_minus_10k": float(np.sum(w * (arm < -1e4)) / W_),
        "share_above_1m": float(np.sum(w * (arm > 1e6)) / W_),
        "share_above_10m": float(np.sum(w * (arm > 1e7)) / W_),
        "weighted_mean": float(np.sum(w * arm) / W_),
        "total_trillions": float(np.sum(w * arm) / 1e12),
        **top_shares(arm, w),
        "ks_vs_truth": wks(truth, arm, w) if arm is not truth else 0.0,
        "w1_asinh_vs_truth": ww1_asinh(truth, arm, w) if arm is not truth else 0.0,
    }


def cells(hold: pd.DataFrame) -> np.ndarray:
    w = hold[W].to_numpy(float)
    age = hold["age"].to_numpy(float)
    age_band = np.digitize(age, [35, 45, 55, 65, 75])
    mi = hold["market_income"].to_numpy(float)
    edges = wquantile(mi, w, [0.2, 0.4, 0.6, 0.8])
    inc_q = np.digitize(mi, edges, right=True)
    return age_band * 10 + inc_q


def conditional(
    truth: np.ndarray, arm: np.ndarray, w: np.ndarray, cell: np.ndarray
) -> dict:
    ks, med_err, mean_err, wt = [], [], [], []
    for c in np.unique(cell):
        m = cell == c
        if m.sum() < 30:
            continue
        tm, am = wquantile(truth[m], w[m], [0.5])[0], wquantile(arm[m], w[m], [0.5])[0]
        ks.append(wks(truth[m], arm[m], w[m]))
        med_err.append(abs(np.arcsinh(am / 1e4) - np.arcsinh(tm / 1e4)))
        mean_err.append(abs(np.sum(w[m] * arm[m]) / np.sum(w[m] * truth[m]) - 1.0))
        wt.append(w[m].sum())
    wt = np.array(wt) / np.sum(wt)
    return {
        "cells": len(wt),
        "weighted_mean_ks": float(np.sum(wt * np.array(ks))),
        "weighted_mean_abs_asinh_median_error": float(np.sum(wt * np.array(med_err))),
        "weighted_mean_abs_mean_ratio_error": float(np.sum(wt * np.array(mean_err))),
    }


def liquid_vs_nw(liquid: np.ndarray, nw: np.ndarray, w: np.ndarray) -> dict:
    W_ = w.sum()
    gt = liquid > nw
    return {
        "share_liquid_gt_nw": float(np.sum(w * gt) / W_),
        "share_liquid_gt_nw_and_nw_positive": float(np.sum(w * (gt & (nw > 0))) / W_),
        "mean_gap_where_liquid_gt_nw": float(
            np.sum(w * np.where(gt, liquid - nw, 0.0)) / max(np.sum(w * gt), 1e-12)
        ),
    }


def component_checks(df: pd.DataFrame, w: np.ndarray) -> dict:
    W_ = w.sum()
    out = {}
    for name in TARGETS:
        x = df[name].to_numpy(float)
        out[name] = {
            "total_billions": float(np.sum(w * x) / 1e9),
            "nonzero_share": float(np.sum(w * (x != 0)) / W_),
            "negative_share": float(np.sum(w * (x < 0)) / W_),
        }
    h = df["primary_residence_value"].to_numpy(float)
    m = df["primary_residence_debt"].to_numpy(float)
    v = df["household_vehicles_value"].to_numpy(float)
    vd = df["vehicle_debt"].to_numpy(float)
    o = df["other_residential_real_estate_value"].to_numpy(float)
    od = df["other_residential_real_estate_debt"].to_numpy(float)
    out["logic"] = {
        "mortgage_without_home": float(np.sum(w * ((m > 0) & (h <= 0))) / W_),
        "home_with_mortgage": float(np.sum(w * ((m > 0) & (h > 0))) / W_),
        "negative_home_equity": float(np.sum(w * ((h - m) < 0)) / W_),
        "vehicle_debt_without_vehicle": float(np.sum(w * ((vd > 0) & (v <= 0))) / W_),
        "vehicle_debt_above_value": float(np.sum(w * ((vd > v) & (vd > 0))) / W_),
        "other_re_debt_without_other_re": float(np.sum(w * ((od > 0) & (o <= 0))) / W_),
        "home_equity_total_billions": float(np.sum(w * (h - m)) / 1e9),
    }
    return out


def fit_draw(
    train: pd.DataFrame, hold: pd.DataFrame, predictors, targets, seed: int
) -> tuple[pd.DataFrame, float]:
    t0 = time.time()
    fitted = QRF(n_estimators=N_EST, seed=int(seed)).fit(
        train.loc[:, [*predictors, *targets, W]],
        predictors=list(predictors),
        targets=list(targets),
        weights=W,
    )
    drawn = fitted.predict(hold.loc[:, list(predictors)])
    return drawn, time.time() - t0


def run_split(donor: pd.DataFrame, split_seed: int) -> dict:
    fams = np.unique(donor["family"].to_numpy())
    rng = np.random.default_rng(np.random.SeedSequence([20261209, split_seed]))
    hold_fams = set(
        rng.choice(fams, size=int(round(0.2 * len(fams))), replace=False).tolist()
    )
    is_hold = donor["family"].isin(hold_fams).to_numpy()
    train, hold = (
        donor.loc[~is_hold].reset_index(drop=True),
        donor.loc[is_hold].reset_index(drop=True),
    )
    w = hold[W].to_numpy(float)
    truth = hold["net_worth"].to_numpy(float)
    res = {
        "split_seed": split_seed,
        "n_estimators": N_EST,
        "train_rows": int(len(train)),
        "holdout_rows": int(len(hold)),
        "holdout_families": len(hold_fams),
        "holdout_weight_millions": float(w.sum() / 1e6),
        "timing_s": {},
    }
    d8, res["timing_s"]["direct8"] = fit_draw(
        train, hold, EIGHT, ["net_worth"], split_seed
    )
    d10, res["timing_s"]["direct9"] = fit_draw(
        train, hold, NINE, ["net_worth"], split_seed
    )
    a10, res["timing_s"]["assets9"] = fit_draw(train, hold, NINE, LIQUID, split_seed)
    j10, res["timing_s"]["joint9"] = fit_draw(train, hold, NINE, TARGETS, split_seed)
    res["lean"] = LEAN
    j8 = None
    if not LEAN:
        j8, res["timing_s"]["joint8"] = fit_draw(
            train, hold, EIGHT, TARGETS, split_seed
        )
    # Two-fit form: the rest of the balance sheet conditioned on the liquid leaves, whatever their source.
    REST = [t for t in TARGETS if t not in LIQUID]
    rest_drawn = rest_true_liq = None
    if not LEAN:
        cond_in = hold.loc[:, list(NINE)].copy()
        for c in LIQUID:
            cond_in[c] = a10[c].to_numpy(float)
        t0 = time.time()
        cond_fit = QRF(n_estimators=N_EST, seed=int(split_seed)).fit(
            train.loc[:, [*NINE, *LIQUID, *REST, W]],
            predictors=[*NINE, *LIQUID],
            targets=REST,
            weights=W,
        )
        rest_drawn = cond_fit.predict(cond_in.loc[:, [*NINE, *LIQUID]])
        true_in = hold.loc[:, [*NINE, *LIQUID]]
        rest_true_liq = cond_fit.predict(true_in)
        res["timing_s"]["cond9_fit_and_two_draws"] = time.time() - t0
    # Tenure-conditioned form: the recipient's owner and mortgage flags (CPS H_TENURE and
    # SPM_TENMORTSTATUS in production; here the SCF family's own houses > 0 and mrthel > 0),
    # with structural zeros applied after the draw.
    TENURE = ["is_homeowner", "has_mortgage"]
    owner = hold["is_homeowner"].to_numpy(float) > 0
    mort = hold["has_mortgage"].to_numpy(float) > 0

    def tenure_arm(seed: int, label: str):
        t0 = time.time()
        ten_fit = QRF(n_estimators=N_EST, seed=int(seed)).fit(
            train.loc[:, [*NINE, *TENURE, *LIQUID, *REST, W]],
            predictors=[*NINE, *TENURE, *LIQUID],
            targets=REST,
            weights=W,
        )
        ten_in = hold.loc[:, [*NINE, *TENURE]].copy()
        for c in LIQUID:
            ten_in[c] = a10[c].to_numpy(float)
        rest_ten = ten_fit.predict(
            ten_in.loc[:, [*NINE, *TENURE, *LIQUID]]
        ).reset_index(drop=True)
        res["timing_s"][label] = time.time() - t0
        disagreement = {
            "owner_drawn_no_home": float(
                np.sum(
                    w
                    * (
                        owner
                        & (rest_ten["primary_residence_value"].to_numpy(float) <= 0)
                    )
                )
                / w.sum()
            ),
            "nonowner_drawn_home": float(
                np.sum(
                    w
                    * (
                        ~owner
                        & (rest_ten["primary_residence_value"].to_numpy(float) > 0)
                    )
                )
                / w.sum()
            ),
            "mortgage_drawn_no_mortgage": float(
                np.sum(
                    w
                    * (mort & (rest_ten["primary_residence_debt"].to_numpy(float) <= 0))
                )
                / w.sum()
            ),
            "no_mortgage_drawn_mortgage": float(
                np.sum(
                    w
                    * (~mort & (rest_ten["primary_residence_debt"].to_numpy(float) > 0))
                )
                / w.sum()
            ),
        }
        rest_ten.loc[~owner, "primary_residence_value"] = 0.0
        rest_ten.loc[~mort, "primary_residence_debt"] = 0.0
        frame = pd.concat([a10[LIQUID].reset_index(drop=True), rest_ten], axis=1)
        nw = frame[ASSETS].sum(axis=1).to_numpy(float) - frame[DEBTS].sum(
            axis=1
        ).to_numpy(float)
        return frame, nw, disagreement

    c10ten, nw_c10ten, res["tenure_gate_disagreement_before_zeros"] = tenure_arm(
        balance_sheet_model_seed(split_seed), "cond9_tenure"
    )
    shared = not LEAN or split_seed == 0
    c10ten_s = nw_c10ten_s = None
    if shared:
        (
            c10ten_s,
            nw_c10ten_s,
            res["tenure_gate_disagreement_before_zeros_shared_seed"],
        ) = tenure_arm(split_seed, "cond9_tenure_shared_seed")

    # Same-uniform coupling check: weighted rank correlation of drawn bank assets with
    # drawn home value among owners, per seeding, and in the truth.
    def rank_corr(a, b, ww):
        ra = pd.Series(a).rank(pct=True).to_numpy(float)
        rb = pd.Series(b).rank(pct=True).to_numpy(float)
        ma, mb = np.average(ra, weights=ww), np.average(rb, weights=ww)
        cov = np.average((ra - ma) * (rb - mb), weights=ww)
        return float(
            cov
            / np.sqrt(
                np.average((ra - ma) ** 2, weights=ww)
                * np.average((rb - mb) ** 2, weights=ww)
            )
        )

    res["bank_home_rank_corr_owners"] = {
        "truth": rank_corr(
            hold.loc[owner, "bank_account_assets"],
            hold.loc[owner, "primary_residence_value"],
            w[owner],
        ),
        "cond9_tenure": rank_corr(
            c10ten.loc[owner, "bank_account_assets"],
            c10ten.loc[owner, "primary_residence_value"],
            w[owner],
        ),
    }
    if shared:
        res["bank_home_rank_corr_owners"]["cond9_tenure_shared_seed"] = rank_corr(
            c10ten_s.loc[owner, "bank_account_assets"],
            c10ten_s.loc[owner, "primary_residence_value"],
            w[owner],
        )
    nwof = lambda df: (
        df[ASSETS].sum(axis=1).to_numpy(float) - df[DEBTS].sum(axis=1).to_numpy(float)
    )
    c10 = c10t = nw_c10 = nw_c10t = nw_j8 = None
    if not LEAN:
        c10 = pd.concat(
            [a10[LIQUID].reset_index(drop=True), rest_drawn.reset_index(drop=True)],
            axis=1,
        )
        c10t = pd.concat(
            [hold[LIQUID].reset_index(drop=True), rest_true_liq.reset_index(drop=True)],
            axis=1,
        )
        nw_c10, nw_c10t, nw_j8 = nwof(c10), nwof(c10t), nwof(j8)
    nw_j10 = nwof(j10)
    # Noise floor: an unconditional weighted hot deck from the training families.
    tw = train[W].to_numpy(float)
    hd_rng = np.random.default_rng(np.random.SeedSequence([20261209, split_seed, 1]))
    hd_idx = hd_rng.choice(len(train), size=len(hold), p=tw / tw.sum())
    arms = {
        "truth": truth,
        "direct8": d8["net_worth"].to_numpy(float),
        "direct9": d10["net_worth"].to_numpy(float),
        "joint9": nw_j10,
        "joint8": nw_j8,
        "cond9": nw_c10,
        "cond9_true_liquid": nw_c10t,
        "cond9_tenure": nw_c10ten,
        "cond9_tenure_shared_seed": nw_c10ten_s,
        "hotdeck_uncond": train["net_worth"].to_numpy(float)[hd_idx],
    }
    arms = {k: v for k, v in arms.items() if v is not None}
    res["net_worth"] = {k: nw_summary(truth, v, w) for k, v in arms.items()}
    ttruth = train["net_worth"].to_numpy(float)
    train_summary = nw_summary(ttruth, ttruth, tw)
    train_summary["ks_vs_truth"] = wks(truth, ttruth, w, tw)
    train_summary["w1_asinh_vs_truth"] = ww1_asinh(truth, ttruth, w, tw)
    res["net_worth"]["train_truth_other_families"] = train_summary
    cell = cells(hold)
    res["conditional_age_by_income_quintile"] = {
        k: conditional(truth, v, w, cell) for k, v in arms.items() if k != "truth"
    }
    truth_liq = hold[LIQUID].sum(axis=1).to_numpy(float)
    liq = lambda df: df[LIQUID].sum(axis=1).to_numpy(float)
    lvn = {
        "truth": (truth_liq, truth),
        "today_assets9_plus_direct8": (liq(a10), arms["direct8"]),
        "joint9": (liq(j10), nw_j10),
        "cond9": (None if c10 is None else liq(c10), nw_c10),
        "cond9_tenure": (liq(c10ten), nw_c10ten),
        "cond9_tenure_shared_seed": (
            None if c10ten_s is None else liq(c10ten_s),
            nw_c10ten_s,
        ),
        "cond9_true_liquid": (None if c10t is None else liq(c10t), nw_c10t),
        "hotdeck_uncond": (
            train[LIQUID].sum(axis=1).to_numpy(float)[hd_idx],
            arms["hotdeck_uncond"],
        ),
    }
    res["liquid_vs_net_worth"] = {
        k: liquid_vs_nw(a, b, w) for k, (a, b) in lvn.items() if b is not None
    }
    res["liquid_prefix_identical_to_assets9"] = {
        c: bool(np.array_equal(a10[c].to_numpy(float), j10[c].to_numpy(float)))
        for c in LIQUID
    }
    comps = {
        "truth": hold,
        "joint9": j10,
        "joint8": j8,
        "cond9": c10,
        "cond9_tenure": c10ten,
    }
    res["components"] = {
        k: component_checks(v, w) for k, v in comps.items() if v is not None
    }
    return res


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    donor = donor_table()
    for s in [int(x) for x in sys.argv[2:]]:
        res = run_split(donor, s)
        (out_dir / f"split_{s}.json").write_text(json.dumps(res, indent=1))
        print(
            json.dumps(
                {
                    "split": s,
                    "timing_s": res["timing_s"],
                    "prefix": res["liquid_prefix_identical_to_assets9"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
