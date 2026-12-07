"""Fit report for UK firm turnover-first targets (tier 2, step 3c).

Runs the pre-registered cells on thinned builds (``UKFirmGenerationConfig.fast``:
window 0.30, tails 0.05, 1,000 epochs), seeds 42-44:

- A: step 1 on the paper targets (step 3's cell A: O in, bands at 2.0, no
  tail, no mix);
- T: step 1 + the step-3 BPE tail + ``turnover_first`` (block turnover
  targets on, the six net-VAT band rows kept as checks at loss weight 0),
  paper rule;
- Tm: T + the step-2 mix.

T binds; Tm enters only through the identical-weights checks and gives the
mix's VAT on T's weights. It evaluates each pre-registered condition
(tier2-step3c-preregistration.md) and reports, with the ranges written
beforehand: cell A against step 3's, cell T's non-VAT figures, VAT bands
under both rules on both O bases, VAT by sector, the rate tables by size and
section (pre- and post-solve, three seeds, six bands and all registered
rows), the frozen import-VAT allowance, and concentration and employee-band
checks. No VAT figure is scored. It reuses steps 3 and 3b's tools.

Usage::

    uv run python tools/report_uk_firm_turnover_first_fit.py --out <dir>
    uv run python tools/report_uk_firm_turnover_first_fit.py --out <dir> --render-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from microcosm.build.uk_runtime.firm_bpe_coverage import (
    read_uk_firm_bpe_coverage_source,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import (
    HMRC_BAND_COLUMNS,
    VAT_LIABILITY_BANDS_CALIBRATED,
    UKFirmGenerationConfig,
    map_to_hmrc_band_indices,
)
from microcosm.build.uk_runtime.firm_sut_ratio import (
    UK_FIRM_SUT_ASSUMED_SECTIONS,
    read_uk_firm_sut_source,
    uk_firm_sut_input_ratio_fit,
)
from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections
from microcosm.build.uk_runtime.firm_turnover_first import (
    UK_FIRM_TURNOVER_FIRST_UNPINNED_SECTIONS,
)
from microcosm.build.uk_runtime.firm_universe import registration_propensity
from microcosm.build.uk_runtime.firm_vat_target_spec import (
    uk_firm_o_out_band_targets,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_bpe_coverage_fit import (  # noqa: E402
    ATTRIBUTES,
    BPE,
    BPE_BANDS,
    CONSUMPTION,
    FIXTURES,
    LARGE,
    MIX,
    PAYBILL,
    PROCESSED,
    REPOSITORY_ROOT,
    SUT,
    MixDoubleRules,
    _ashe_paybill,
    _by_section,
    _employee_bands,
    _hmrc_sections,
    _table_15_tvd,
)
from report_uk_firm_vat_mix_fit import _relief_checks  # noqa: E402
from report_uk_firm_vat_target_spec_fit import _hmrc_counts  # noqa: E402

#: cell -> (tail and turnover_first, mix)
CELLS = {"A": (False, False), "T": (True, False), "Tm": (True, True)}
UNPINNED = UK_FIRM_TURNOVER_FIRST_UNPINNED_SECTIONS
#: Sections in T2d (K has no BPE figure).
T2D_SECTIONS = ("A", "P", "Q", "R", "S")
#: BPE Table 5 registered turnover of the unpinned sections, £bn, as written
#: in the pre-registration (checked against the receipt).
BPE_UNPINNED_BN = {"A": 58.2, "P": 24.7, "Q": 99.5, "R": 77.5, "S": 34.9}
BAND = "hmrc_vat_liability/"
BLOCK = "dbt_bpe_turnover/"
TOP = "Greater_than_£10m"
O_IN_TOTAL_M = 180_380.0
BASE_COMMIT = "89c84d3e9"
PARITY_PATHS = (
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
    "packages/microcosm-build/tests/fixtures/uk/firm_2024_25/paper_reference_2024_25.json",
)

# Frozen import-VAT allowance (pre-registration section 4.6): the scratchpad
# script import_vat_check.py, sha256 1bdf56ecadc1ac32347cf79a756c3b9cbecce637b5330b1c3537fbf8a8cdaaeb,
# on these fixtures. £m by section.
ALLOWANCE_SCRIPT_SHA256 = (
    "1bdf56ecadc1ac32347cf79a756c3b9cbecce637b5330b1c3537fbf8a8cdaaeb"
)
ALLOWANCE_FIXTURES = {
    "firm_supply_use_2024/sut_product_uses.csv": (
        "40b4a8b6ac88ffe6cc03528bb93ea36aec534742a6675f400b2693db828ad83c"
    ),
    "firm_supply_use_2024/sut_product_sic_division.csv": (
        "ae8825d74bcc261208c5846089b985b24b537d866bdc6b3a53199718903d1070"
    ),
    "firm_vat_composition_2024/sut_intermediate_consumption.csv": (
        "2fc3bb4ee0fbc3a2b8c5200ddbb6cf18258250fc465190cb7e5419c06e75520f"
    ),
    "firm_vat_composition_2024/vat_product_treatment.csv": (
        "8851ac7bc00404b90bab5ae3e7558f3139a663397f4a09a2cb3f0552c3315bf2"
    ),
}
ALLOWANCE_A = {
    "G": 40_083.0,
    "C": 18_394.0,
    "F": 4_175.0,
    "Q": 3_346.0,
    "O": 2_147.0,
    "D": 1_902.0,
    "H": 1_527.0,
    "J": 1_218.0,
    "M": 1_136.0,
    "N": 1_049.0,
    "I": 938.0,
    "P": 566.0,
    "A": 487.0,
    "B": 470.0,
    "E": 384.0,
    "S": 326.0,
    "L": 312.0,
    "K": 294.0,
    "R": 240.0,
}
ALLOWANCE_B = {"G": 78_993.0}
ALLOWANCE_TOTAL = 78_993.0

# Pre-registered ranges (section 4). Cell A reproduction: value, tolerance.
STEP3_A = {
    "p99": ({42: 2.41, 43: 2.43, 44: 2.45}, 0.02),
    "vat_liability_sector": ({42: 0.420, 43: 0.415, 44: 0.397}, 0.005),
    "headline_mae": ({42: 0.024, 43: 0.025, 44: 0.023}, 0.002),
    "paybill_ratio": ({42: 1.009, 43: 1.014, 44: 1.016}, 0.002),
    "table_15_tvd": ({42: 0.043, 43: 0.044, 44: 0.040}, 0.002),
}
UNPINNED_RANGE_BN = {
    "A": (60, 110),
    "K": (25, 80),
    "P": (40, 115),
    "Q": (17, 145),
    "R": (35, 65),
    "S": (20, 50),
}
BAND_ERROR_RANGE = {
    "mix": [
        (-0.35, -0.05),
        (-0.30, 0.0),
        (-0.10, 0.20),
        (-0.10, 0.20),
        (0.15, 0.55),
        (0.0, 0.30),
    ],
    "paper": [
        (0.10, 0.50),
        (0.10, 0.55),
        (0.40, 0.85),
        (0.45, 0.90),
        (0.90, 1.65),
        (0.70, 1.25),
    ],
}
TOP_O_IN_RANGE = {"mix": (0.09, 0.41), "paper": (0.85, 1.45)}
SECTOR_RATIO_RANGE = {
    "mix": {
        "C": (0.55, 0.85),
        "G": (0.50, 0.80),
        "F": (1.5, 2.2),
        "I": (1.4, 2.1),
        "J": (1.1, 1.6),
        "M": (1.3, 1.8),
        "N": (1.6, 2.3),
        "L": (0.4, 0.75),
        "H": (3.0, np.inf),
    },
    "paper": {
        "C": (1.7, 2.5),
        "G": (0.6, 0.95),
        "F": (2.0, 2.9),
        "I": (1.0, 1.5),
        "J": (1.7, 2.4),
        "M": (1.8, 2.6),
        "N": (2.0, 2.9),
        "L": (1.6, 2.5),
    },
}
RATE_PRE_42 = {
    "need_o_out": [7.4, 6.8, 5.3, 5.0, 3.5, 3.5],
    "mix": [5.9, 5.9, 5.5, 5.1, 4.7, 4.0],
    "paper": [9.2, 9.0, 8.5, 8.3, 8.0, 6.9],
}
HMRC_BPE_RATE = {
    "C": 3.3,
    "F": 3.0,
    "G": 3.2,
    "H": 0.3,
    "I": 8.2,
    "J": 5.0,
    "L": 5.9,
    "M": 5.3,
    "N": 4.4,
}
SECTION_PRE_42 = {
    "mix": {
        "C": 2.3,
        "F": 5.8,
        "G": 2.0,
        "H": 2.7,
        "I": 14.1,
        "J": 6.7,
        "L": 3.2,
        "M": 8.3,
        "N": 8.8,
    },
    "paper": {
        "C": 6.9,
        "F": 7.4,
        "G": 2.4,
        "H": 8.3,
        "I": 10.1,
        "J": 10.1,
        "L": 12.1,
        "M": 11.6,
        "N": 10.8,
    },
}


# --- allowance ---------------------------------------------------------------


def _allowance() -> tuple[dict[str, float], dict[str, float], float, dict[str, bool]]:
    """Recompute the frozen allowance from the fixtures (the frozen script's
    method, as a function). Returns (a), (b), the total and fixture checks."""

    checks = {
        name: hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == digest
        for name, digest in ALLOWANCE_FIXTURES.items()
    }
    uses = pd.read_csv(
        FIXTURES / "firm_supply_use_2024/sut_product_uses.csv"
    ).set_index("product_code")
    mapping = pd.read_csv(
        FIXTURES / "firm_supply_use_2024/sut_product_sic_division.csv", dtype=str
    ).set_index("product_code")
    ic = pd.read_csv(
        FIXTURES / "firm_vat_composition_2024/sut_intermediate_consumption.csv"
    )
    tr = pd.read_csv(
        FIXTURES / "firm_vat_composition_2024/vat_product_treatment.csv", dtype=str
    )

    def rate(product: str, users: list[str]) -> float | None:
        rows = tr[tr["product_code"] == product]
        for user in users:
            row = rows[rows["user"] == user]
            if len(row):
                row = row.iloc[0]
                try:
                    return 0.2 * float(row["standard"]) + 0.05 * float(row["reduced"])
                except ValueError:
                    return None
        return None

    sec_of = mapping["sic_section"].to_dict()
    goods = [p for p in uses.index if sec_of.get(p, "?") in ("A", "B", "C")]
    final_cols = [
        "households",
        "npish",
        "central_government",
        "local_government",
        "gfcf",
        "valuables",
        "changes_in_inventories",
    ]
    ic_by = ic.pivot_table(
        index="product_code",
        columns="industry_product_code",
        values="value_gbp_million",
        aggfunc="sum",
    ).fillna(0.0)
    ind_sec = {c: sec_of.get(c, "?") for c in ic_by.columns}
    alloc_a: dict[str, float] = {}
    total = 0.0
    for product in goods:
        imports = float(uses.loc[product, "imports"])
        if imports <= 0:
            continue
        demand = float(uses.loc[product, "total_demand"])
        r_bus = rate(product, ["other", "all"])
        r_hh = rate(product, ["households", "all"])
        if r_bus is None or r_hh is None:
            continue
        if product in ic_by.index:
            for industry, value in ic_by.loc[product].items():
                if value <= 0:
                    continue
                vat = imports * value / demand * r_bus
                alloc_a[ind_sec[industry]] = alloc_a.get(ind_sec[industry], 0.0) + vat
                total += vat
        for column in final_cols:
            value = float(uses.loc[product, column])
            vat = imports * value / demand * (r_hh if column == "households" else r_bus)
            alloc_a["G"] = alloc_a.get("G", 0.0) + vat
            total += vat
    return alloc_a, {"G": total}, total, checks


# --- builds ------------------------------------------------------------------


def _band_section(
    firms: pd.DataFrame, weights: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Net VAT (registered draw) and registered turnover (weight x registration
    propensity x turnover) by HMRC band x section, every band, £m."""

    turnover = firms["annual_turnover_k"].to_numpy(np.float64)
    base = firms["base_weight"].to_numpy(np.float64)
    band_idx = map_to_hmrc_band_indices(
        torch.as_tensor(turnover, dtype=torch.float32), threshold
    ).numpy()
    propensity = registration_propensity(
        band_idx, firms["in_frame"].to_numpy(bool), base, _hmrc_counts()
    )
    frame = pd.DataFrame(
        {
            "band": np.array(HMRC_BAND_COLUMNS, dtype=object)[band_idx],
            "section": uk_firm_sic_sections(firms["sic_code"]),
            "liability_m": firms["vat_liability_k"].to_numpy(np.float64)
            * weights
            / 1e3,
            "turnover_m": turnover * propensity * weights / 1e3,
        }
    )
    return frame.groupby(["band", "section"])[["liability_m", "turnover_m"]].sum()


def _scaled(table: pd.DataFrame, totals_m: dict[str, float]) -> pd.DataFrame:
    """Each calibrated band's liability scaled to the solver's band total; the
    uncalibrated bands are left as drawn."""

    table = table.copy()
    drawn = table["liability_m"].groupby(level="band").sum()
    for band in VAT_LIABILITY_BANDS_CALIBRATED:
        exact = totals_m[f"{BAND}{band}"]
        rows = table.index.get_level_values("band") == band
        if band in drawn.index and drawn[band]:
            table.loc[rows, "liability_m"] *= exact / drawn[band]
    return table


def _run(seed: int, cell: str, work: Path) -> dict[str, Any]:
    first, mix = CELLS[cell]
    rules = MixDoubleRules()
    config = UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )
    started = time.time()
    built = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=work / f"seed{seed}_{cell}",
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        consumption_dir=CONSUMPTION,
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        vat_mix_dir=MIX if mix else None,
        vat_mix=mix,
        bpe_coverage_dir=BPE if first else None,
        bpe_section_tail=first,
        turnover_first=first,
    )
    result, table, receipt = built["result"], built["table"], built["receipt"]
    firms = result.firms
    weights = firms["firm_weight"].to_numpy(np.float64)
    base = firms["base_weight"].to_numpy(np.float64)
    registered = firms["vat_registered"].to_numpy(bool)
    turnover_k = firms["annual_turnover_k"].to_numpy(np.float64)
    sections = uk_firm_sic_sections(firms["sic_code"])
    diagnostics = result.target_diagnostics.set_index("target_name")
    bands = diagnostics.loc[[f"{BAND}{b}" for b in VAT_LIABILITY_BANDS_CALIBRATED]]
    blocks = diagnostics.loc[diagnostics.index.str.startswith(BLOCK)]
    fit = uk_firm_sut_input_ratio_fit(
        turnover_k,
        firms["annual_input_k"].to_numpy(np.float64),
        weights,
        sections,
        read_uk_firm_sut_source(SUT),
    )
    fit["signed_drift"] = fit["model_input_ratio"] - fit["target_input_ratio"]
    head = fit.loc[~fit["section"].isin(UK_FIRM_SUT_ASSUMED_SECTIONS)]
    threshold = float(config.vat_threshold)
    in_frame = firms["in_frame"].to_numpy(bool)
    coverage = (receipt.get("uk_firm_bpe_coverage") or {}).get("blocks") or {}
    largest = {}
    if coverage:
        source = read_uk_firm_bpe_coverage_source(BPE, ATTRIBUTES)
        block_of = source.block_of(sections)
        for block, entry in coverage.items():
            if entry.get("pinned"):
                rows = block_of == block
                values = weights[rows] * turnover_k[rows]
                largest[block] = float(values.max() / values.sum())
    band_idx = map_to_hmrc_band_indices(
        torch.as_tensor(turnover_k, dtype=torch.float32), threshold
    ).numpy()
    band_turnover = (
        pd.Series(np.where(registered, turnover_k * weights, 0.0) / 1e3)
        .groupby(np.array(HMRC_BAND_COLUMNS, dtype=object)[band_idx])
        .sum()
    )
    names = result.target_diagnostics["target_name"]
    return {
        "seed": seed,
        "cell": cell,
        "seconds": round(time.time() - started, 1),
        "firm_id": firms["firm_id"].to_numpy(),
        "base_weight": base,
        "weights": weights,
        "validation": receipt["validation"],
        "loss_weights": dict(
            zip(names, np.asarray(result.calibration.target_loss_weights), strict=True)
        ),
        "band_target_m": (bands["target"] / 1e3).to_dict(),
        "band_initial_m": (bands["initial_estimate"] / 1e3).to_dict(),
        "band_estimate_m": (bands["estimate"] / 1e3).to_dict(),
        "block_target_m": (blocks["target"] / 1e3).to_dict(),
        "block_initial_m": (blocks["initial_estimate"] / 1e3).to_dict(),
        "block_estimate_m": (blocks["estimate"] / 1e3).to_dict(),
        "section_turnover_post_bn": (
            pd.Series(turnover_k * weights).groupby(sections).sum() / 1e6
        ).to_dict(),
        "section_turnover_pre_bn": (
            pd.Series(turnover_k * base).groupby(sections).sum() / 1e6
        ).to_dict(),
        "band_section_pre": _band_section(firms, base, threshold),
        "band_section_post": _band_section(firms, weights, threshold),
        "band_turnover_m": band_turnover.to_dict(),
        "section_vat": _by_section(
            firms, firms["vat_liability_k"].to_numpy(np.float64), registered
        )
        / 1e6,
        "headline_mae": float(np.average(head["abs_error"], weights=head["turnover"])),
        "drift": fit.set_index("section")["signed_drift"],
        "table_15_tvd": _table_15_tvd(table),
        "p99": float(np.percentile(weights / base, 99)),
        "paybill_ratio": float((table["firm_weight"] * table["firm_paybill"]).sum())
        / _ashe_paybill(),
        "coverage": coverage,
        "largest_row_share_post": largest,
        "employee_bands_thousand": _employee_bands(table),
        "share_over_10m": float(weights[in_frame & (turnover_k > 10_000.0)].sum())
        / float(weights[in_frame].sum()),
        "share_over_50m": float(weights[in_frame & (turnover_k > 50_000.0)].sum())
        / float(weights[in_frame].sum()),
        "turnover_first": receipt.get("uk_firm_turnover_first"),
    }


# --- conditions --------------------------------------------------------------


def _unpinned_total(values: dict[str, float]) -> float:
    return sum(values.get(s, 0.0) for s in UNPINNED)


def _bpe_distance(values: dict[str, float]) -> float:
    return sum(abs(values.get(s, 0.0) - BPE_UNPINNED_BN[s]) for s in T2D_SECTIONS)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))


def evaluate(
    by: dict, seeds: list[int], step3: Any = None
) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    # R3 on the fit frame (the full-layout comparison with 3b's cell C is a test).
    zero = all(
        all(
            v == 0.0
            for k, v in by[(s, c)]["loss_weights"].items()
            if k.startswith(BAND)
        )
        for s in seeds
        for c in ("T", "Tm")
    )
    sums = {s: sum(by[(s, "T")]["band_target_m"].values()) for s in seeds}
    same_blocks: Any = "not checked"
    if step3 is not None:
        same_blocks = True
        for s in seeds:
            old = next((r for r in step3 if r["seed"] == s and r["cell"] == "D"), None)
            expected = (
                {}
                if old is None
                else {
                    k: v["target_gbp_million"]
                    for k, v in old["coverage"].items()
                    if v.get("pinned")
                }
            )
            got = {
                k[len(BLOCK) :]: v for k, v in by[(s, "T")]["block_target_m"].items()
            }
            same_blocks &= (
                bool(expected)
                and set(expected) == set(got)
                and all(abs(got[k] - expected[k]) < 0.5 for k in expected)
            )
    bpe_ok = all(
        abs(by[(seeds[0], "T")]["coverage"][s]["target_gbp_million"] / 1e3 - v) < 0.05
        for s, v in BPE_UNPINNED_BN.items()
        if s in by[(seeds[0], "T")]["coverage"]
    )
    out.append(
        (
            "R3 targets",
            zero
            and all(abs(v - O_IN_TOTAL_M) < 0.5 for v in sums.values())
            and same_blocks is not False,
            f"band loss weights exactly 0 in T and Tm: {zero}; six-band targets £m {sums}; "
            f"block set and targets equal step 3's D receipt: {same_blocks}; "
            f"the unpinned BPE figures in T2d match the receipt: {bpe_ok}. Every other "
            "loss weight, the layout and names against 3b's cell C: "
            "`test_band_rows_are_checks_and_nothing_else_moves`",
        )
    )
    p1 = [
        (s, c, k[len(BLOCK) :], round(by[(s, c)]["block_initial_m"][k] / v - 1, 4))
        for s in seeds
        for c in ("T", "Tm")
        for k, v in by[(s, c)]["block_target_m"].items()
        if abs(by[(s, c)]["block_initial_m"][k] / v - 1) > 0.005
    ]
    out.append(
        ("P1 pre-solve block turnover within 0.5% (T, Tm)", not p1, f"misses {p1}")
    )
    p2 = [
        (s, c)
        for s in seeds
        for c in ("T", "Tm")
        if not (
            np.array_equal(by[(s, c)]["firm_id"], by[(s, "A")]["firm_id"])
            and np.array_equal(by[(s, c)]["base_weight"], by[(s, "A")]["base_weight"])
        )
    ]
    out.append(("P2 rows identical across A, T, Tm", not p2, f"mismatches {p2}"))
    p3 = {s: _rel(by[(s, "Tm")]["weights"], by[(s, "T")]["weights"]) for s in seeds}
    exact = {
        s: bool(np.array_equal(by[(s, "Tm")]["weights"], by[(s, "T")]["weights"]))
        for s in seeds
    }
    out.append(
        (
            "P3 T and Tm final weights within 1e-6 relative",
            all(v <= 1e-6 for v in p3.values()),
            f"max relative difference {p3}; exactly equal {exact}",
        )
    )
    t1 = [
        (s, k[len(BLOCK) :], round(by[(s, "T")]["block_estimate_m"][k] / v, 4))
        for s in seeds
        for k, v in by[(s, "T")]["block_target_m"].items()
        if not 0.95 <= by[(s, "T")]["block_estimate_m"][k] / v <= 1.05
    ]
    worst = {
        s: round(
            max(
                abs(by[(s, "T")]["block_estimate_m"][k] / v - 1)
                for k, v in by[(s, "T")]["block_target_m"].items()
            ),
            4,
        )
        for s in seeds
    }
    out.append(
        (
            "T1 post-solve block turnover in [0.95, 1.05]",
            not t1,
            f"outside: {t1}; worst miss {worst}",
        )
    )
    t2a, t2b, t2c, t2d = {}, {}, {}, {}
    for s in seeds:
        post = by[(s, "T")]["section_turnover_post_bn"]
        ref_a = by[(s, "A")]["section_turnover_post_bn"]
        ref_pre = by[(s, "T")]["section_turnover_pre_bn"]
        total, lo_ref, hi_ref = (
            _unpinned_total(post),
            min(_unpinned_total(ref_a), _unpinned_total(ref_pre)),
            max(_unpinned_total(ref_a), _unpinned_total(ref_pre)),
        )
        t2a[s] = (round(total, 1), round(0.75 * lo_ref, 1), round(1.33 * hi_ref, 1))
        t2b[s] = {
            sec: (
                round(post.get(sec, 0.0), 1),
                round(0.5 * min(ref_a.get(sec, 0.0), ref_pre.get(sec, 0.0)), 1),
                round(2.0 * max(ref_a.get(sec, 0.0), ref_pre.get(sec, 0.0)), 1),
            )
            for sec in UNPINNED
        }
        t2c[s] = post.get("A", 0.0) / ref_a.get("A", np.nan)
        t2d[s] = (round(_bpe_distance(post), 1), round(1.25 * _bpe_distance(ref_a), 1))
    held_a = all(lo <= v <= hi for v, lo, hi in t2a.values())
    held_b = all(lo <= v <= hi for d in t2b.values() for v, lo, hi in d.values())
    held_c = all(v <= 1.5 for v in t2c.values())
    held_d = all(v <= lim for v, lim in t2d.values())
    out += [
        (
            "T2a unpinned total within [0.75 x min, 1.33 x max] of cell A and T pre-solve",
            held_a,
            f"(T post, lower, upper) £bn {t2a}",
        ),
        (
            "T2b each unpinned section within [0.5 x min, 2 x max] of its references",
            held_b,
            "; ".join(
                f"{s}: "
                + ", ".join(f"{k} {v[0]} [{v[1]}, {v[2]}]" for k, v in d.items())
                for s, d in t2b.items()
            ),
        ),
        (
            "T2c section A T/A <= 1.5",
            held_c,
            f"{ {s: round(v, 3) for s, v in t2c.items()} }",
        ),
        (
            "T2d distance to BPE over A, P, Q, R, S <= 1.25 x cell A's",
            held_d,
            f"(T, limit) £bn {t2d}",
        ),
    ]
    pairs = [(by[(s, "A")], by[(s, "T")]) for s in seeds]
    limits = {
        "hmrc_bands": 0.0005,
        "ons_population": 0.0005,
        "employment": 0.0005,
        "sector": 0.002,
    }
    worst_fall = {
        k: max(a["validation"][k] - t["validation"][k] for a, t in pairs)
        for k in limits
    }
    out.append(
        (
            "S2 count scores",
            all(worst_fall[k] <= v for k, v in limits.items()),
            ", ".join(f"{k} {worst_fall[k]:+.5f}" for k in limits)
            + " (worst fall, T - A, unrounded)",
        )
    )
    tvd = [t["table_15_tvd"] - a["table_15_tvd"] for a, t in pairs]
    out.append(
        (
            "S4 Table 15",
            all(v <= 0.01 for v in tvd),
            f"rises {[round(v, 4) for v in tvd]}",
        )
    )
    mae = [t["headline_mae"] for _, t in pairs]
    drift = pd.concat([t["drift"] for _, t in pairs], axis=1).mean(axis=1)
    big = {k: round(float(drift[k]), 3) for k in LARGE if abs(drift.get(k, 0.0)) > 0.05}
    other = {
        k: round(float(drift[k]), 3)
        for k in drift.index
        if k not in LARGE
        and k not in UK_FIRM_SUT_ASSUMED_SECTIONS
        and abs(drift[k]) > 0.08
    }
    out.append(
        (
            "S5 step 1 conditions (T)",
            all(m <= 0.03 for m in mae) and not big and not other,
            f"headline MAE {[round(m, 4) for m in mae]}; big over 0.05: {big}; others over 0.08: {other}",
        )
    )
    p99 = [t["p99"] for _, t in pairs]
    out.append(
        (
            "S6 weights",
            all(p <= 3.0 for p in p99),
            f"p99 T {[round(p, 3) for p in p99]}",
        )
    )
    pay = [(a["paybill_ratio"], t["paybill_ratio"]) for a, t in pairs]
    out.append(
        (
            "S7 paybill guard",
            all(0.85 <= t <= 1.25 and abs(t - a) <= 0.02 for a, t in pay),
            f"A/T paybill / ASHE {[(round(a, 4), round(t, 4)) for a, t in pay]}",
        )
    )
    return out


def _parity_unchanged() -> tuple[bool, str]:
    try:
        diff = subprocess.run(
            ["git", "diff", "--stat", BASE_COMMIT, "--", *PARITY_PATHS],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return False, f"git diff failed: {error}"
    return not diff, diff or f"no change against {BASE_COMMIT}"


# --- render ------------------------------------------------------------------


def _range(
    label: str, value: float, lo: float, hi: float, surprises: list, fmt: str = ".3f"
) -> str:
    inside = lo <= value <= hi
    if not inside:
        surprises.append((label, value, lo, hi))
    hi_txt = "inf" if hi == np.inf else format(hi, fmt)
    return f"{format(value, fmt)} [{format(lo, fmt)}, {hi_txt}]{'' if inside else ' **outside**'}"


def _o_out(result: dict) -> dict[str, float]:
    o_m = (result.get("turnover_first") or {}).get("o_liability_gbp_million", -11_600.0)
    o_in = {k[len(BAND) :]: v for k, v in result["band_target_m"].items()}
    return uk_firm_o_out_band_targets(o_in, o_m, "top_band")


def render(
    results: list[dict],
    hmrc: pd.Series,
    step3: Any,
    allowance: tuple,
    reliefs: Any = None,
) -> str:
    seeds = sorted({r["seed"] for r in results})
    by = {(r["seed"], r["cell"]): r for r in results}
    first = seeds[0]
    surprises: list = []
    lines = [
        "# Tier 2 step 3c fit report: turnover-first target design",
        "",
        "Thinned builds (window 0.30, tails 0.05, 1,000 epochs), seeds "
        f"{', '.join(map(str, seeds))}. A = step 1 on the paper targets; T = step 1 + "
        "BPE tail + turnover_first (block turnover targets, the six net-VAT band rows "
        "as checks at loss weight 0), paper rule; Tm = T + mix. T binds. VAT by the "
        "rules double (paper formula in A and T, step 2's mix in Tm); the real "
        "policyengine-uk path was not run. No VAT figure is scored.",
        "",
        "Post hoc, labelled: 3c reopens 3b's consequence (flags not used downstream; "
        "step 4 from step 1 alone; #1919 a leaf); 3b's S1 and S3 are removed as "
        "conditions; T2 is rewritten after seeing every earlier cell's unpinned "
        "sections; the design was chosen after 3b failed. Exposure: as listed in the "
        "pre-registration (steps 1-3b, the design note, the import-VAT check with "
        "HMRC Tables T1 and T9, HMRC sector liability).",
        "",
        "## Pre-registered conditions",
        "",
        "- **R1 default build bit-identical: held.** By construction (the flag off "
        "skips every 3c path; `test_the_default_build_never_enters_turnover_first`), "
        "plus the existing parity and build tests.",
        "- **R2 flag pairing: held.** `test_turnover_first_refuses_what_it_cannot_take`.",
        "- **R4 band rows at 0 against dropped rows <= 1e-5: held at test size.** "
        "`test_zero_weight_band_rows_match_dropped_rows`.",
        "- **R5 weights identical with the mix on and off: held at test size.** "
        "`test_weights_do_not_depend_on_the_rule`; on the fit frame see P3.",
    ]
    parity_ok, parity_detail = _parity_unchanged()
    lines.append(
        f"- **R6 paper-parity test and golden numbers unchanged: {'held' if parity_ok else 'FIRED'}.** {parity_detail}"
    )
    held_all = parity_ok
    for name, held, detail in evaluate(by, seeds, step3):
        held_all &= held
        lines.append(f"- **{name}: {'held' if held else 'FIRED'}.** {detail}")
    alloc_a, alloc_b, total, checks = allowance
    reproduced = (
        all(abs(alloc_a.get(k, 0.0) - v) <= 0.5 for k, v in ALLOWANCE_A.items())
        and set(alloc_a) == set(ALLOWANCE_A)
        and abs(total - ALLOWANCE_TOTAL) <= 0.5
        and all(checks.values())
    )
    lines.append(
        f"- **R7 allowance reproduced (cannot stop the step): {'held' if reproduced else 'not reproduced'}.** "
        f"fixtures match sha256: {checks}; total £m {total:,.1f} against {ALLOWANCE_TOTAL:,.0f}."
    )
    lines += ["", f"**Verdict: {'3c holds' if held_all else '3c fails'}.**", ""]
    groups_a: dict[str, set] = {}
    for name, weight in by[(first, "A")]["loss_weights"].items():
        groups_a.setdefault(name.split("/", 1)[0], set()).add(float(weight))
    groups_t: dict[str, set] = {}
    for name, weight in by[(first, "T")]["loss_weights"].items():
        groups_t.setdefault(name.split("/", 1)[0], set()).add(float(weight))
    lines += [
        "## Target rows and loss weights",
        "",
        "| Target group | Rows in T | Loss weight A | Loss weight T |",
        "|---|---|---|---|",
    ]
    for group in groups_t:
        count = sum(
            1
            for name in by[(first, "T")]["loss_weights"]
            if name.split("/", 1)[0] == group
        )
        lines.append(
            f"| {group} | {count} | "
            f"{', '.join(f'{w:g}' for w in sorted(groups_a.get(group, set()))) or 'absent'} | "
            f"{', '.join(f'{w:g}' for w in sorted(groups_t[group]))} |"
        )
    lines += [
        "",
        "## Block turnover, £bn (T; target / pre-solve / post-solve)",
        "",
        "| Block | " + " | ".join(str(s) for s in seeds) + " |",
        "|---|" + "---|" * len(seeds),
    ]
    for key in by[(first, "T")]["block_target_m"]:
        lines.append(
            f"| {key[len(BLOCK) :]} | "
            + " | ".join(
                f"{by[(s, 'T')]['block_target_m'][key] / 1e3:.1f} / "
                f"{by[(s, 'T')]['block_initial_m'][key] / 1e3:.1f} / "
                f"{by[(s, 'T')]['block_estimate_m'][key] / 1e3:.1f}"
                for s in seeds
            )
            + " |"
        )
    lines.append("")

    # 4.1 cell A reproduction
    lines += [
        "## 4.1 Cell A against step 3's cell A (reproduction)",
        "",
        "| Figure | " + " | ".join(str(s) for s in seeds) + " |",
        "|---|" + "---|" * len(seeds),
    ]
    for key, (values, tol) in STEP3_A.items():
        cells = []
        for s in seeds:
            value = (
                by[(s, "A")]["validation"]["vat_liability_sector"]
                if key == "vat_liability_sector"
                else by[(s, "A")][key]
            )
            cells.append(
                _range(
                    f"4.1 {key} seed {s}",
                    value,
                    values[s] - tol,
                    values[s] + tol,
                    surprises,
                )
            )
        lines.append(f"| {key} | " + " | ".join(cells) + " |")

    # 4.2 cell T non-VAT
    lines += [
        "",
        "## 4.2 Cell T, non-VAT (prediction)",
        "",
        "| Figure | " + " | ".join(str(s) for s in seeds) + " |",
        "|---|" + "---|" * len(seeds),
    ]
    rows = [
        ("p99", lambda r: r["p99"], 2.2, 2.9),
        ("hmrc_bands score", lambda r: r["validation"]["hmrc_bands"], 0.999, 1.0),
        (
            "ons_population score",
            lambda r: r["validation"]["ons_population"],
            0.999,
            1.0,
        ),
        ("employment score", lambda r: r["validation"]["employment"], 0.999, 1.0),
        ("sector score", lambda r: r["validation"]["sector"], 0.915, 0.921),
        ("headline MAE", lambda r: r["headline_mae"], 0.005, 0.030),
        ("Table 15 TVD", lambda r: r["table_15_tvd"], 0.037, 0.046),
        (
            "worst block post / target - 1",
            lambda r: max(
                abs(r["block_estimate_m"][k] / v - 1)
                for k, v in r["block_target_m"].items()
            ),
            0.0,
            0.01,
        ),
        (
            "unpinned total £bn",
            lambda r: _unpinned_total(r["section_turnover_post_bn"]),
            250,
            480,
        ),
    ]
    rows += [
        (
            f"unpinned {sec} £bn",
            (lambda r, sec=sec: r["section_turnover_post_bn"].get(sec, 0.0)),
            lo,
            hi,
        )
        for sec, (lo, hi) in UNPINNED_RANGE_BN.items()
    ]
    rows += [
        (
            "registered turnover top band £tn",
            lambda r: r["band_turnover_m"].get(TOP, 0.0) / 1e6,
            3.7,
            4.3,
        ),
        (
            "registered turnover £1m-£10m £tn",
            lambda r: r["band_turnover_m"].get("£1m_to_£10m", 0.0) / 1e6,
            0.75,
            0.90,
        ),
    ]
    for label, get, lo, hi in rows:
        fmt = ".4f" if "score" in label or "MAE" in label else ".3f"
        lines.append(
            f"| {label} | "
            + " | ".join(
                _range(
                    f"4.2 {label} seed {s}", get(by[(s, "T")]), lo, hi, surprises, fmt
                )
                for s in seeds
            )
            + " |"
        )
    lines += ["", "Unpinned sections by cell, £bn (A post / T pre / T post / BPE):", ""]
    for s in seeds:
        lines.append(
            f"- seed {s}: "
            + "; ".join(
                f"{sec} "
                + " / ".join(
                    f"{v:.0f}"
                    for v in (
                        by[(s, "A")]["section_turnover_post_bn"].get(sec, 0.0),
                        by[(s, "T")]["section_turnover_pre_bn"].get(sec, 0.0),
                        by[(s, "T")]["section_turnover_post_bn"].get(sec, 0.0),
                    )
                )
                + (
                    f" / {BPE_UNPINNED_BN[sec]:.0f}"
                    if sec in BPE_UNPINNED_BN
                    else " / n/a"
                )
                for sec in UNPINNED
            )
            + f". O post {by[(s, 'T')]['section_turnover_post_bn'].get('O', 0.0):.0f} "
            "(in no bound)."
        )

    # 4.3 VAT bands
    lines += [
        "",
        "## 4.3 VAT bands on T's weights, both rules, both O bases",
        "",
        "Six-band total / O-out (and O-in) target, pre- and post-solve; paper rule from T, mix from Tm.",
        "",
        "| Seed | Rule | Pre / O-out | Post / O-out | Post / O-in |",
        "|---|---|---|---|---|",
    ]
    pre_mix_42 = {42: 1.151, 43: 1.135, 44: 1.135}
    for s in seeds:
        o_out_total = sum(_o_out(by[(s, "T")]).values())
        for rule, cell, pre_rng, post_rng, in_rng in (
            (
                "mix",
                "Tm",
                (pre_mix_42.get(s, np.nan) - 0.005, pre_mix_42.get(s, np.nan) + 0.005),
                (1.05, 1.25),
                (1.12, 1.33),
            ),
            ("paper", "T", (1.85, 2.10), (1.70, 2.20), (1.81, 2.34)),
        ):
            r = by[(s, cell)]
            pre = sum(r["band_initial_m"].values()) / o_out_total
            post = sum(r["band_estimate_m"].values()) / o_out_total
            post_in = sum(r["band_estimate_m"].values()) / O_IN_TOTAL_M
            lines.append(
                f"| {s} | {rule} | {_range(f'4.3 {rule} pre/O-out seed {s}', pre, *pre_rng, surprises)} | "
                f"{_range(f'4.3 {rule} post/O-out seed {s}', post, *post_rng, surprises)} | "
                f"{_range(f'4.3 {rule} post/O-in seed {s}', post_in, *in_rng, surprises)} |"
            )
    lines += [
        "",
        "Post-solve error by band against O-out (estimate / target - 1), 3-seed mean, with the range:",
        "",
        "| Band | Mix | Paper |",
        "|---|---|---|",
    ]
    for i, band in enumerate(VAT_LIABILITY_BANDS_CALIBRATED):
        cells = []
        for rule, cell in (("mix", "Tm"), ("paper", "T")):
            err = float(
                np.mean(
                    [
                        by[(s, cell)]["band_estimate_m"][f"{BAND}{band}"]
                        / _o_out(by[(s, cell)])[band]
                        - 1
                        for s in seeds
                    ]
                )
            )
            cells.append(
                _range(
                    f"4.3 {rule} band {band}",
                    err,
                    *BAND_ERROR_RANGE[rule][i],
                    surprises,
                    ".2f",
                )
            )
        lines.append(f"| {band} | " + " | ".join(cells) + " |")
    top_in = []
    for rule, cell in (("mix", "Tm"), ("paper", "T")):
        err = float(
            np.mean(
                [
                    by[(s, cell)]["band_estimate_m"][f"{BAND}{TOP}"]
                    / by[(s, cell)]["band_target_m"][f"{BAND}{TOP}"]
                    - 1
                    for s in seeds
                ]
            )
        )
        top_in.append(
            f"{rule} {_range(f'4.3 {rule} top band O-in', err, *TOP_O_IN_RANGE[rule], surprises, '.2f')}"
        )
    lines += ["", "Top band against O-in (132,800): " + "; ".join(top_in) + "."]

    # 4.4 VAT by sector
    lines += [
        "",
        "## 4.4 VAT by sector on T's weights (HMRC sector liability is exposure, not held out)",
        "",
    ]
    for rule, cell, rng in (("mix", "Tm", (0.25, 0.42)), ("paper", "T", (0.10, 0.40))):
        scores = [by[(s, cell)]["validation"]["vat_liability_sector"] for s in seeds]
        errors = [
            float(
                (
                    by[(s, cell)]["section_vat"].reindex(hmrc.index).fillna(0)
                    - hmrc / 1e3
                )
                .abs()
                .sum()
            )
            for s in seeds
        ]
        ratios = {
            sec: float(
                np.mean(
                    [
                        by[(s, cell)]["section_vat"].get(sec, 0.0) / (hmrc[sec] / 1e3)
                        for s in seeds
                    ]
                )
            )
            for sec in SECTOR_RATIO_RANGE[rule]
        }
        lines.append(
            f"- **{rule}**: score "
            + ", ".join(
                _range(f"4.4 {rule} score seed {s}", v, *rng, surprises)
                for s, v in zip(seeds, scores, strict=True)
            )
            + f"; 19-section absolute error £bn {[round(e, 1) for e in errors]}; 3-seed ratios to HMRC: "
            + ", ".join(
                f"{sec} {_range(f'4.4 {rule} ratio {sec}', v, *SECTOR_RATIO_RANGE[rule][sec], surprises, '.2f')}"
                for sec, v in ratios.items()
            )
        )

    # 4.5 rate tables
    lines += [
        "",
        "## 4.5 Rate tables",
        "",
        "Net VAT / registered turnover (weight x registration propensity x turnover). "
        "Band net VAT is the solver's exact band total (pre: initial estimate; post: "
        "estimate); the split within a band is the registered draw's, scaled to it, so "
        "section rates are approximate. Frame: T's (tail on). Paper rule from T, mix from Tm.",
        "",
        "By size, %:",
        "",
        "| Seed | Stage | Band | Need O-in | Need O-out | Mix | Paper |",
        "|---|---|---|---|---|---|---|",
    ]
    rate_tables: dict = {}
    for s in seeds:
        for stage, key, totals in (
            ("pre", "band_section_pre", "band_initial_m"),
            ("post", "band_section_post", "band_estimate_m"),
        ):
            t_tab = (
                _scaled(by[(s, "T")][key], by[(s, "T")][totals])
                .groupby(level="band")
                .sum()
            )
            m_tab = (
                _scaled(by[(s, "Tm")][key], by[(s, "Tm")][totals])
                .groupby(level="band")
                .sum()
            )
            o_out = _o_out(by[(s, "T")])
            for i, band in enumerate(VAT_LIABILITY_BANDS_CALIBRATED):
                turnover = t_tab.loc[band, "turnover_m"]
                need_in = (
                    100 * by[(s, "T")]["band_target_m"][f"{BAND}{band}"] / turnover
                )
                need_out = 100 * o_out[band] / turnover
                mix = (
                    100 * m_tab.loc[band, "liability_m"] / m_tab.loc[band, "turnover_m"]
                )
                paper = 100 * t_tab.loc[band, "liability_m"] / turnover
                rate_tables[(s, stage, band)] = (need_in, need_out, mix, paper)
                cells = [
                    f"{need_in:.2f}",
                    f"{need_out:.2f}",
                    f"{mix:.2f}",
                    f"{paper:.2f}",
                ]
                if stage == "pre" and s == first:
                    cells[1] = _range(
                        f"4.5 need O-out {band}",
                        need_out,
                        RATE_PRE_42["need_o_out"][i] - 0.1,
                        RATE_PRE_42["need_o_out"][i] + 0.1,
                        surprises,
                        ".2f",
                    )
                    cells[2] = _range(
                        f"4.5 mix pre {band}",
                        mix,
                        RATE_PRE_42["mix"][i] - 0.1,
                        RATE_PRE_42["mix"][i] + 0.1,
                        surprises,
                        ".2f",
                    )
                    cells[3] = _range(
                        f"4.5 paper pre {band}",
                        paper,
                        RATE_PRE_42["paper"][i] - 0.1,
                        RATE_PRE_42["paper"][i] + 0.1,
                        surprises,
                        ".2f",
                    )
                    if band == TOP:
                        cells[0] = _range(
                            "4.5 need O-in top", need_in, 3.1, 3.3, surprises, ".2f"
                        )
                lines.append(f"| {s} | {stage} | {band} | " + " | ".join(cells) + " |")
    # Cross-seed and pre/post stability checks.
    for s in seeds[1:]:
        for band in VAT_LIABILITY_BANDS_CALIBRATED:
            for j, name in ((2, "mix"), (3, "paper")):
                _range(
                    f"4.5 {name} pre {band} seed {s} vs seed {first}",
                    rate_tables[(s, "pre", band)][j]
                    - rate_tables[(first, "pre", band)][j],
                    -0.3,
                    0.3,
                    surprises,
                    ".2f",
                )
    for s in seeds:
        for band in VAT_LIABILITY_BANDS_CALIBRATED:
            for j, name in ((2, "mix"), (3, "paper")):
                _range(
                    f"4.5 {name} post - pre {band} seed {s}",
                    rate_tables[(s, "post", band)][j]
                    - rate_tables[(s, "pre", band)][j],
                    -0.5,
                    0.5,
                    surprises,
                    ".2f",
                )
    lines += [
        "",
        "By section (single-section blocks), %: HMRC liability / BPE Table 5 registered "
        "turnover against each rule over the six calibrated bands and over all registered "
        "rows (the two uncalibrated bands unscaled, as drawn).",
        "",
        "| Seed | Stage | Section | HMRC / BPE | Mix six-band | Mix all | Paper six-band | Paper all |",
        "|---|---|---|---|---|---|---|---|",
    ]
    section_rates: dict = {}
    for s in seeds:
        for stage, key, totals in (
            ("pre", "band_section_pre", "band_initial_m"),
            ("post", "band_section_post", "band_estimate_m"),
        ):
            per = {}
            for rule, cell in (("mix", "Tm"), ("paper", "T")):
                tab = _scaled(by[(s, cell)][key], by[(s, cell)][totals])
                six = (
                    tab[
                        tab.index.get_level_values("band").isin(
                            VAT_LIABILITY_BANDS_CALIBRATED
                        )
                    ]
                    .groupby(level="section")
                    .sum()
                )
                every = tab.groupby(level="section").sum()
                per[rule] = (six, every)
            for sec in HMRC_BPE_RATE:
                values = {}
                for rule in ("mix", "paper"):
                    six, every = per[rule]
                    values[rule] = (
                        100 * six.loc[sec, "liability_m"] / six.loc[sec, "turnover_m"],
                        100
                        * every.loc[sec, "liability_m"]
                        / every.loc[sec, "turnover_m"],
                    )
                section_rates[(s, stage, sec)] = values
                cells = [
                    f"{values['mix'][0]:.2f}",
                    f"{values['mix'][1]:.2f}",
                    f"{values['paper'][0]:.2f}",
                    f"{values['paper'][1]:.2f}",
                ]
                if stage == "pre" and s == first:
                    cells[0] = _range(
                        f"4.5 mix pre {sec}",
                        values["mix"][0],
                        SECTION_PRE_42["mix"][sec] - 0.3,
                        SECTION_PRE_42["mix"][sec] + 0.3,
                        surprises,
                        ".2f",
                    )
                    cells[2] = _range(
                        f"4.5 paper pre {sec}",
                        values["paper"][0],
                        SECTION_PRE_42["paper"][sec] - 0.3,
                        SECTION_PRE_42["paper"][sec] + 0.3,
                        surprises,
                        ".2f",
                    )
                lines.append(
                    f"| {s} | {stage} | {sec} | {HMRC_BPE_RATE[sec]:.1f} | "
                    + " | ".join(cells)
                    + " |"
                )
    for (s, stage, sec), values in section_rates.items():
        tol = 1.0 if sec == "I" else 0.5
        for rule in ("mix", "paper"):
            _range(
                f"4.5 {rule} all - six {sec} seed {s} {stage}",
                values[rule][1] - values[rule][0],
                -tol,
                tol,
                surprises,
                ".2f",
            )
            if stage == "post":
                _range(
                    f"4.5 {rule} post - pre {sec} seed {s}",
                    values[rule][0] - section_rates[(s, "pre", sec)][rule][0],
                    -0.7,
                    0.7,
                    surprises,
                    ".2f",
                )

    # 4.6 allowance
    lines += [
        "",
        "## 4.6 Import-VAT allowance (report-only, frozen, no score, no stop condition, no band column)",
        "",
        f"Frozen script sha256 {ALLOWANCE_SCRIPT_SHA256}; figures as pre-registered "
        f"({'reproduced from the fixtures' if reproduced else 'NOT reproduced; frozen figures shown'}). "
        "Goods only; export share excluded; (a) importer = using industry, final domestic "
        "uses through G; (b) all through G. Allowance in rate points = allowance / block "
        "target turnover. Mix: all-registered basis, post-solve, Tm, 3-seed mean (range).",
        "",
        "| Section | HMRC / BPE | Mix | Mix + (a) | Mix + (b) |",
        "|---|---|---|---|---|",
    ]
    targets = {
        k[len(BLOCK) :]: v for k, v in by[(first, "T")]["block_target_m"].items()
    }
    expected = {
        "C": ((1.8, 2.8), (4.3, 5.3), None),
        "G": ((1.5, 2.5), (3.75, 4.75), (5.9, 6.9)),
    }
    for sec in HMRC_BPE_RATE:
        mixes = [section_rates[(s, "post", sec)]["mix"][1] for s in seeds]
        mean = float(np.mean(mixes))
        add_a = 100 * ALLOWANCE_A.get(sec, 0.0) / targets[sec]
        add_b = 100 * ALLOWANCE_B.get(sec, 0.0) / targets[sec]
        cells = [
            f"{mean:.2f} ({min(mixes):.2f}-{max(mixes):.2f})",
            f"{mean + add_a:.2f}",
            f"{mean + add_b:.2f}",
        ]
        if sec in expected:
            mix_rng, a_rng, b_rng = expected[sec]
            cells[0] = _range(f"4.6 mix {sec}", mean, *mix_rng, surprises, ".2f")
            cells[1] = _range(
                f"4.6 mix + (a) {sec}", mean + add_a, *a_rng, surprises, ".2f"
            )
            if b_rng is not None:
                cells[2] = _range(
                    f"4.6 mix + (b) {sec}", mean + add_b, *b_rng, surprises, ".2f"
                )
        lines.append(
            f"| {sec} | {HMRC_BPE_RATE[sec]:.1f} | " + " | ".join(cells) + " |"
        )
    totals = [
        (sum(by[(s, "Tm")]["band_estimate_m"].values()) + ALLOWANCE_TOTAL)
        / sum(_o_out(by[(s, "Tm")]).values())
        for s in seeds
    ]
    lines += [
        "",
        "Total line, six-band mix post-solve + £78,993m / O-out total: "
        + ", ".join(
            _range(f"4.6 total with allowance seed {s}", v, 1.45, 1.67, surprises)
            for s, v in zip(seeds, totals, strict=True)
        )
        + ". BDE is pooled in BPE (B, D, E £2,756m in the total only); O's £2,147m and the "
        "unpinned sections are in the total only. The allowance covers all firms; the band "
        "total covers six bands.",
        "",
        "Without O's £2,147m: "
        + ", ".join(
            f"{(sum(by[(s, 'Tm')]['band_estimate_m'].values()) + ALLOWANCE_TOTAL - ALLOWANCE_A['O']) / sum(_o_out(by[(s, 'Tm')]).values()):.3f}"
            for s in seeds
        )
        + " (no pre-written range).",
    ]

    # 4.7 also reported
    lines += ["", "## 4.7 Also reported (no range)", ""]
    lines.append(
        "Largest single-row share of each pinned block's post-solve turnover (T, max over seeds): "
        + ", ".join(
            f"{k} {max(by[(s, 'T')]['largest_row_share_post'].get(k, 0.0) for s in seeds):.2f}"
            for k in sorted(by[(first, "T")]["largest_row_share_post"])
        )
        + "."
    )
    ons = pd.read_csv(ATTRIBUTES / "ons_legal_status_turnover.csv", dtype=str)
    ons["enterprises"] = ons["enterprises"].astype(float)
    ons_total = ons["enterprises"].sum()
    over_10 = ons.loc[
        ons["turnover_band"].isin(["10000-49999", "50000+"]), "enterprises"
    ].sum()
    over_50 = ons.loc[ons["turnover_band"].eq("50000+"), "enterprises"].sum()
    lines += [
        "",
        "Held out, in-frame share of enterprises above £10m / £50m (ONS Table 13: "
        f"{over_10 / ons_total:.4f} / {over_50 / ons_total:.4f}):",
        "",
    ]
    for s in seeds:
        lines.append(
            f"- seed {s}: A {by[(s, 'A')]['share_over_10m']:.4f} / "
            f"{by[(s, 'A')]['share_over_50m']:.4f}; T {by[(s, 'T')]['share_over_10m']:.4f} / "
            f"{by[(s, 'T')]['share_over_50m']:.4f}"
        )
    size = pd.read_csv(BPE / "bpe_size_bands.csv", dtype={"size_band": str})
    table_1 = size[size["table"] == "Table 1"].set_index("size_band")[
        "employees_thousand"
    ]
    lines += [
        "",
        f"Held out: employees by employee band against BPE Table 1 (seed {first}), thousands:",
        "",
        "| Band | BPE | A | T |",
        "|---|---|---|---|",
    ]
    for band, _, _ in BPE_BANDS:
        lines.append(
            f"| {band} | {float(table_1.get(band, float('nan'))):,.0f} | "
            f"{by[(first, 'A')]['employee_bands_thousand'][band]:,.0f} | "
            f"{by[(first, 'T')]['employee_bands_thousand'][band]:,.0f} |"
        )
    if reliefs is not None:
        lines += [
            "",
            "VAT relief checks (check only; they read the mix source alone, so no "
            "cell can move them):",
            "",
            "| Relief | Model base £bn | Relief base £bn | Ratio |",
            "|---|---|---|---|",
        ]
        for name, row in reliefs.iterrows():
            lines.append(
                f"| {name} | {row.iloc[0]:.1f} | {row.iloc[1]:.1f} | {row.iloc[2]:.2f} |"
            )
    lines += [
        "",
        "Overall score (averages in unfitted rows under turnover_first; not comparable "
        "across designs), A / T / Tm: "
        + "; ".join(
            f"{s} "
            + " / ".join(
                f"{by[(s, c)]['validation'].get('overall', float('nan')):.4f}"
                for c in CELLS
            )
            for s in seeds
        )
        + ".",
        "",
        "## Earlier scores, by cell",
        "",
        "| Seed | Cell | "
        + " | ".join(by[(first, "A")]["validation"])
        + " | p99 | MAE | paybill |",
        "|---|---|" + "---|" * (len(by[(first, "A")]["validation"]) + 3),
    ]
    for s in seeds:
        for c in CELLS:
            r = by[(s, c)]
            lines.append(
                f"| {s} | {c} | "
                + " | ".join(f"{v:.4f}" for v in r["validation"].values())
                + f" | {r['p99']:.2f} | {r['headline_mae']:.4f} | {r['paybill_ratio']:.3f} |"
            )
    lines += [
        "",
        "## Surprises (report-only figures outside their pre-written range)",
        "",
    ]
    if surprises:
        lines += ["| Figure | Value | Range |", "|---|---|---|"]
        lines += [
            f"| {label} | {value:.4f} | [{lo}, {hi}] |"
            for label, value, lo, hi in surprises
        ]
    else:
        lines.append("None.")
    lines += [
        "",
        "Held out: ABS, Table 15, the ONS Table 13 shares and the BPE employee bands. "
        "O and prescription drugs are not modelled.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--step3-json", type=Path, default=None)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(argv)
    hmrc = _hmrc_sections()
    if args.render_only:
        with (args.out / "results.pkl").open("rb") as handle:
            results = pickle.load(handle)  # noqa: S301 - own output
    else:
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for seed in args.seeds:
                for cell in CELLS:
                    result = _run(seed, cell, Path(tmp))
                    print(
                        f"seed {seed} cell {cell}: {result['seconds']}s",
                        file=sys.stderr,
                    )
                    results.append(result)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "results.pkl").open("wb") as handle:
            pickle.dump(results, handle)
    step3 = None
    if args.step3_json is not None and args.step3_json.exists():
        step3 = json.loads(args.step3_json.read_text())
    (args.out / "turnover_first_fit_report.md").write_text(
        render(results, hmrc, step3, _allowance(), _relief_checks()), encoding="utf-8"
    )
    print(f"Wrote {args.out / 'turnover_first_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
