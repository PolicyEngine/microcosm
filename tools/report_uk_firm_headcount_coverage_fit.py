"""Fit report for UK firm tier 2 step 5: headcount coverage (pre-registered).

Builds cell A (step 1 on the paper targets) and cell H (A + ``bpe_dir`` +
``headcount_coverage``) on thinned builds (``UKFirmGenerationConfig.fast``)
for each seed, checks A against 3c's saved cell A and H against A row by row,
and prints every condition and report-only figure beside its pre-written
value or range. H binds. The step holds only if every class R, P, T and S
condition holds.

Usage::

    uv run python tools/report_uk_firm_headcount_coverage_fit.py --out DIR \\
        --step3-json tier2-step3-fit-report.json --saved-3c fit3c/results.pkl
"""

from __future__ import annotations

import argparse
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

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_headcount import (
    read_uk_firm_bpe_source,
    uk_firm_employees,
)
from microcosm.build.uk_runtime.firm_headcount_coverage import (
    UK_FIRM_HEADCOUNT_COVERAGE_BANDS,
)
from microcosm.build.uk_runtime.firm_sut_ratio import (
    UK_FIRM_SUT_ASSUMED_SECTIONS,
    read_uk_firm_sut_source,
    uk_firm_sut_input_ratio_fit,
)
from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_bpe_coverage_fit import (  # noqa: E402
    ATTRIBUTES,
    BPE,
    CONSUMPTION,
    PAYBILL,
    PROCESSED,
    REPOSITORY_ROOT,
    SUT,
    MixDoubleRules,
    _ashe_paybill,
    _employee_bands,
    _table_15_tvd,
)

BASE_COMMIT = "027cdd19c"
UNCHANGED_PATHS = (
    "packages/microcosm-build/tests/fixtures/uk/firm_bpe_2025",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
    "packages/microcosm-build/tests/fixtures/uk/firm_2024_25/paper_reference_2024_25.json",
    ".github",
)
CELLS = ("A", "H")
PRIVATE = (1, 2, 3, 4)
ONS_EDGES = np.array([5, 10, 20, 50, 100, 250])
#: Columns that differ by design between A and H.
HEADCOUNT_COLUMNS = {
    "firm_employees",
    "firm_paybill",
    "ons_employment",
    "firm_employee_size_band",
    "firm_mean_pay",
    "firm_sic_division",
    "firm_is_public_sector",
}

# Pre-registration section 5.
P1_TOL = 1e-6
P4_1000 = (1_970.0, 0.02)
P4_500 = (2_075.0, 0.03)
T1_TOL = 0.03
T2_TOL = 0.10
T3_TOL = 0.05
S1_RANGE = (0.85, 1.25)
# Section 6.1 (reproductions) and 6.2 to 6.6 (predictions).
REPRO_BAND_TOL = 0.005
REPRO_PAYBILL = {42: 1.009, 43: 1.014, 44: 1.016}
REPRO_PAYBILL_TOL = 0.002
REPRO_P99 = {42: 2.41, 43: 2.43, 44: 2.45}
REPRO_P99_TOL = 0.02
A_PRIVATE_1000 = (1.1e6, 1.9e6)
A_OUT_OF_FRAME = (1.3e6, 2.6e6)
A_STATUS_5_7 = (2.3e6, 3.3e6)
H_BAND_RANGE = {
    "0-1": (0.96, 1.06),
    "2-4": (0.94, 1.04),
    "5-9": (0.99, 1.09),
    "10-19": (0.97, 1.07),
    "20-49": (0.96, 1.06),
    "50-99": (0.96, 1.07),
    "100-199": (0.95, 1.06),
    "200-249": (0.93, 1.08),
    "250-499": (0.90, 1.12),
    "500-999": (0.98, 1.03),
    "1000+": (0.98, 1.03),
}
H_TOTAL_RANGE = (0.98, 1.04)
H_FIRMS_250 = (7_900.0, 8_900.0)
H_FIRMS_TOTAL = (2_638_145.0, 0.03)
H_EMPLOYEES = (27.6e6, 29.6e6)
H_PAYBILL = (1.09, 1.21)
H_PAYBILL_MOVE = (0.08, 0.20)
H_PAYBILL_BPE = (0.85, 0.94)
H_OUT_OF_FRAME_FALL = (0.1e6, 0.6e6)
H_WHOLE_1000 = (0.60, 0.72)
BPE_WHOLE_1000 = 14_107_000.0
H_TOP_SHARE = (0.10, 0.40)
H_TURNOVER_1000 = (1e9, 8e9)
BPE_TURNOVER_1000 = 1_763_807e6
H_TURNOVER_PER_EMPLOYEE_MAX = 1_000.0
A_PAY_OVER_TURNOVER = (0.55, 0.90)
H_PAY_OVER_TURNOVER = (0.65, 0.95)
A_PAY_TO_VA = (0.85, 1.00)
H_PAY_TO_VA = (0.93, 1.15)
UNEXPECTED_FIRMS_250_MIN = 4_045.0
UNEXPECTED_250_499_MAX = 1.25
UNEXPECTED_TOP_SHARE = 0.5
UNEXPECTED_TURNOVER_SHARE = 0.02


def _ons_band(employment: np.ndarray) -> np.ndarray:
    return np.searchsorted(ONS_EDGES, employment, side="right")


def _build(seed: int, cell: str, work: Path) -> dict[str, Any]:
    rules = MixDoubleRules()
    config = UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )
    extra = {"bpe_dir": BPE, "headcount_coverage": True} if cell == "H" else {}
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=work / f"seed{seed}_{cell}",
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        consumption_dir=CONSUMPTION,
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        **extra,
    )


def _solve_summary(built: dict) -> dict[str, Any]:
    firms = built["result"].firms
    weights = firms["firm_weight"].to_numpy(np.float64)
    base = firms["base_weight"].to_numpy(np.float64)
    fit = uk_firm_sut_input_ratio_fit(
        firms["annual_turnover_k"].to_numpy(np.float64),
        firms["annual_input_k"].to_numpy(np.float64),
        weights,
        uk_firm_sic_sections(firms["sic_code"]),
        read_uk_firm_sut_source(SUT),
    )
    head = fit.loc[~fit["section"].isin(UK_FIRM_SUT_ASSUMED_SECTIONS)]
    drift = (fit["model_input_ratio"] - fit["target_input_ratio"]).to_numpy()
    return {
        "validation": built["receipt"]["validation"],
        "p99": float(np.percentile(weights / base, 99)),
        "headline_mae": float(np.average(head["abs_error"], weights=head["turnover"])),
        "drift": drift,
        "table_15_tvd": _table_15_tvd(built["table"]),
    }


def _frame_figures(table: pd.DataFrame, employment: np.ndarray) -> dict[str, Any]:
    """Figures on one cell's table; ``employment`` is the ONS-band headcount."""

    weight = table["firm_weight"].to_numpy(np.float64)
    employees = table["firm_employees"].to_numpy(np.float64)
    paybill = table["firm_paybill"].to_numpy(np.float64)
    turnover = table["firm_turnover"].to_numpy(np.float64)
    inputs = table["firm_input_costs"].to_numpy(np.float64)
    status = table["ons_legal_status"].to_numpy(np.int64)
    in_frame = table["in_frame"].to_numpy(bool)
    private = in_frame & np.isin(status, PRIVATE)
    split = uk_firm_employees(status, employment.astype(np.int64)).astype(np.float64)
    top_private = private & (split >= 1000)
    total_paybill = float(np.dot(weight, paybill))
    return {
        "weighted_employees": float(np.dot(weight, employees)),
        "paybill_ratio": total_paybill / _ashe_paybill(),
        "private_1000_employees_split": float(
            np.dot(weight[top_private], split[top_private])
        ),
        "out_of_frame_employment": float(
            np.dot(weight[~in_frame], employment[~in_frame])
        ),
        "out_of_frame_employees": float(
            np.dot(weight[~in_frame], employees[~in_frame])
        ),
        "status_5_7_employment": float(
            np.dot(
                weight[in_frame & (status >= 5)], employment[in_frame & (status >= 5)]
            )
        ),
        "whole_1000_employees": float(
            np.dot(weight[employees >= 1000], employees[employees >= 1000])
        ),
        "private_firms_250": float(weight[private & (employment >= 250)].sum()),
        "private_firms_1000": float(weight[private & (employment >= 1000)].sum()),
        "private_firms_500_999": float(
            weight[private & (employment >= 500) & (employment < 1000)].sum()
        ),
        "private_firms_total": float(weight[private].sum()),
        "private_1000_turnover": float(
            np.dot(
                weight[private & (employees >= 1000)],
                turnover[private & (employees >= 1000)],
            )
        ),
        "private_1000_employees": float(
            np.dot(
                weight[private & (employees >= 1000)],
                employees[private & (employees >= 1000)],
            )
        ),
        "pay_over_turnover_share": float(
            np.dot(weight[paybill > turnover], paybill[paybill > turnover])
            / total_paybill
        ),
        "pay_to_value_added": total_paybill / float(np.dot(weight, turnover - inputs)),
        "largest_employment": float(employment.max()),
        "employee_bands_thousand": _employee_bands(table).to_dict(),
        "section_paybill_bn": (
            pd.Series(weight * paybill)
            .groupby(table["firm_sic_section"].to_numpy())
            .sum()
            / 1e9
        ).to_dict(),
        "section_employees_thousand": (
            pd.Series(weight * employees)
            .groupby(table["firm_sic_section"].to_numpy())
            .sum()
            / 1e3
        ).to_dict(),
    }


def _run_seed(seed: int, work: Path) -> dict[str, Any]:
    started = time.time()
    a = _build(seed, "A", work)
    a_seconds = round(time.time() - started, 1)
    started = time.time()
    h = _build(seed, "H", work)
    h_seconds = round(time.time() - started, 1)
    ta = a["table"].sort_values("firm_id").reset_index(drop=True)
    th = h["table"].sort_values("firm_id").reset_index(drop=True)
    a_employment = ta["firm_employees"].to_numpy(np.float64)  # no split in A
    h_employment = th["ons_employment"].to_numpy(np.float64)
    shared = [c for c in ta.columns if c in th.columns and c not in HEADCOUNT_COLUMNS]
    table_equal = ta[shared].equals(th[shared])
    fa, fh = a["result"].firms, h["result"].firms
    firms_equal = fa.equals(fh)
    sa, sh = _solve_summary(a), _solve_summary(h)
    scores_equal = (
        sa["validation"] == sh["validation"]
        and sa["p99"] == sh["p99"]
        and sa["headline_mae"] == sh["headline_mae"]
        and np.array_equal(sa["drift"], sh["drift"])
        and sa["table_15_tvd"] == sh["table_15_tvd"]
    )
    status = th["ons_legal_status"].to_numpy(np.int64)
    in_frame = th["in_frame"].to_numpy(bool)
    band_kept = np.array_equal(_ons_band(a_employment), _ons_band(h_employment))
    unnamed = (
        (in_frame & (status >= 5))
        | (in_frame & (status == 4) & (a_employment < 5))
        | (~in_frame & (a_employment >= 5))
    )
    unnamed_kept = np.array_equal(a_employment[unnamed], h_employment[unnamed])
    return {
        "seed": seed,
        "seconds": {"A": a_seconds, "H": h_seconds},
        "a_firm_id": fa["firm_id"].to_numpy(),
        "a_base_weight": fa["base_weight"].to_numpy(np.float64),
        "a_weights": fa["firm_weight"].to_numpy(np.float64),
        "p2": {
            "shared_columns": len(shared),
            "table_columns_equal": bool(table_equal),
            "generator_firms_equal": bool(firms_equal),
            "scores_equal": bool(scores_equal),
        },
        "p3": {
            "bands_kept": bool(band_kept),
            "unnamed_rows_unchanged": bool(unnamed_kept),
        },
        "solve": {k: v for k, v in sa.items() if k != "drift"},
        "A": _frame_figures(ta, a_employment),
        "H": _frame_figures(th, h_employment),
        "record": h["receipt"]["uk_firm_headcount_coverage"],
        "headcount": {
            k: v
            for k, v in h["receipt"]["uk_firm_headcount"].items()
            if k
            in (
                "paybill_vs_bpe_employees_x_ashe_mean",
                "weighted_employees",
                "weighted_ons_employment",
                "mid_band_remap",
                "large_band_remap",
            )
        },
    }


# --- conditions ----------------------------------------------------------------


def _unchanged() -> tuple[bool, str]:
    try:
        diff = subprocess.run(
            ["git", "diff", "--stat", BASE_COMMIT, "--", *UNCHANGED_PATHS],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return False, f"git diff failed: {error}"
    return not diff, diff or f"no change against {BASE_COMMIT}"


def _p1(results: list, saved_path: Path | None) -> dict[int, Any]:
    if saved_path is None or not saved_path.exists():
        return {r["seed"]: "saved 3c results not found" for r in results}
    with saved_path.open("rb") as handle:
        saved = pickle.load(handle)  # noqa: S301 - own output
    out: dict[int, Any] = {}
    for result in results:
        match = [s for s in saved if s["seed"] == result["seed"] and s["cell"] == "A"]
        if not match:
            out[result["seed"]] = "no saved cell A"
            continue
        other = match[0]
        if not np.array_equal(other["firm_id"], result["a_firm_id"]):
            out[result["seed"]] = "firm ids differ"
            continue
        out[result["seed"]] = max(
            float(
                np.max(
                    np.abs(result[f"a_{k}"] - other[ok])
                    / np.maximum(np.abs(other[ok]), 1e-12)
                )
            )
            for k, ok in (("base_weight", "base_weight"), ("weights", "weights"))
        )
    return out


def _in(value: float | None, bounds: tuple[float, float]) -> bool:
    return value is not None and bounds[0] <= value <= bounds[1]


def evaluate(results: list, step3: list | None, saved: Path | None) -> dict[str, Any]:
    unchanged, detail = _unchanged()
    p1 = _p1(results, saved)
    conditions: list[tuple[str, str, int | str, Any, str, bool]] = []
    # (class, name, seed, value, expected, ok)
    reports: list[tuple[str, int, Any, str, bool]] = []
    a_step3 = {r["seed"]: r for r in (step3 or []) if r["cell"] == "A"}
    for r in results:
        seed, rec, a_fig, h_fig = r["seed"], r["record"], r["A"], r["H"]
        p1v = p1[seed]
        conditions += [
            ("P", "P1 cell A equals saved cell A (≤ 1e-6)", seed, p1v, "≤ 1e-6",
             isinstance(p1v, float) and p1v <= P1_TOL),
            ("P", "P2 A and H: shared table columns equal", seed, r["p2"]["table_columns_equal"], "True",
             r["p2"]["table_columns_equal"]),
            ("P", "P2 A and H: generator output equal", seed, r["p2"]["generator_firms_equal"], "True",
             r["p2"]["generator_firms_equal"]),
            ("P", "P2 A and H: scores, p99, MAE, drift, Table 15 equal", seed, r["p2"]["scores_equal"], "True",
             r["p2"]["scores_equal"]),
            ("P", "P3 every row keeps its ONS band", seed, r["p3"]["bands_kept"], "True", r["p3"]["bands_kept"]),
            ("P", "P3 unnamed rows unchanged", seed, r["p3"]["unnamed_rows_unchanged"], "True",
             r["p3"]["unnamed_rows_unchanged"]),
            ("P", "P4 private firms 1000+", seed, h_fig["private_firms_1000"], "1,970 ± 2%",
             abs(h_fig["private_firms_1000"] / P4_1000[0] - 1) <= P4_1000[1]),
            ("P", "P4 private firms 500-999", seed, h_fig["private_firms_500_999"], "2,075 ± 3%",
             abs(h_fig["private_firms_500_999"] / P4_500[0] - 1) <= P4_500[1]),
        ]  # fmt: skip
        top = rec["by_band"]["1000+"]["employees_ratio"]
        conditions.append(
            (
                "T",
                "T1 1000+ employees ÷ BPE",
                seed,
                top,
                "1 ± 0.03",
                abs(top - 1) <= T1_TOL,
            )
        )
        for band in UK_FIRM_HEADCOUNT_COVERAGE_BANDS:
            ratio = rec["by_band"][band]["employees_ratio"]
            conditions.append(
                (
                    "T",
                    f"T2 {band} employees ÷ BPE",
                    seed,
                    ratio,
                    "1 ± 0.10",
                    abs(ratio - 1) <= T2_TOL,
                )
            )
        total = rec["totals"]["employees_ratio"]
        conditions.append(
            (
                "T",
                "T3 total employees ÷ BPE",
                seed,
                total,
                "1 ± 0.05",
                abs(total - 1) <= T3_TOL,
            )
        )
        conditions.append(
            (
                "S",
                "S1 paybill ÷ ASHE",
                seed,
                h_fig["paybill_ratio"],
                "0.85–1.25",
                _in(h_fig["paybill_ratio"], S1_RANGE),
            )
        )
        # Report-only.
        ref = a_step3.get(seed)
        if ref is not None:
            for band, value in a_fig["employee_bands_thousand"].items():
                expected = ref["employee_bands_thousand"][band]
                reports.append(
                    (f"6.1 A {band} (reproduction)", seed, value, f"{expected:,.1f} ± 0.5%",
                     abs(value / expected - 1) <= REPRO_BAND_TOL)
                )  # fmt: skip
        reports += [
            ("6.1 A paybill ÷ ASHE (reproduction)", seed, a_fig["paybill_ratio"], f"{REPRO_PAYBILL[seed]} ± 0.002",
             abs(a_fig["paybill_ratio"] - REPRO_PAYBILL[seed]) <= REPRO_PAYBILL_TOL),
            ("6.1 A p99 (reproduction)", seed, r["solve"]["p99"], f"{REPRO_P99[seed]} ± 0.02",
             abs(r["solve"]["p99"] - REPRO_P99[seed]) <= REPRO_P99_TOL),
            ("6.2 A in-frame private 1000+ employees (split)", seed, a_fig["private_1000_employees_split"],
             "1.1m–1.9m", _in(a_fig["private_1000_employees_split"], A_PRIVATE_1000)),
            ("6.2 A out-of-frame employment", seed, a_fig["out_of_frame_employment"], "1.3m–2.6m",
             _in(a_fig["out_of_frame_employment"], A_OUT_OF_FRAME)),
            ("6.2 A in-frame statuses 5-7 employment", seed, a_fig["status_5_7_employment"], "2.3m–3.3m",
             _in(a_fig["status_5_7_employment"], A_STATUS_5_7)),
        ]  # fmt: skip
        for band, bounds in H_BAND_RANGE.items():
            ratio = rec["by_band"][band]["employees_ratio"]
            reports.append(
                (
                    f"6.3 H {band} employees ÷ BPE",
                    seed,
                    ratio,
                    f"{bounds[0]:.2f}–{bounds[1]:.2f}",
                    _in(ratio, bounds),
                )
            )
        move = h_fig["paybill_ratio"] - a_fig["paybill_ratio"]
        fall = a_fig["out_of_frame_employment"] - h_fig["out_of_frame_employees"]
        bpe_pay = r["headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
        whole = h_fig["whole_1000_employees"] / BPE_WHOLE_1000
        share = rec["largest_row_share_of_1000_plus_employees"]
        per_employee = (
            h_fig["private_1000_turnover"] / h_fig["private_1000_employees"]
            if h_fig["private_1000_employees"] > 0
            else None
        )
        reports += [
            ("6.3 H total employees ÷ BPE", seed, total, "0.98–1.04", _in(total, H_TOTAL_RANGE)),
            ("6.3 H private in-frame firms 250+", seed, h_fig["private_firms_250"], "7,900–8,900",
             _in(h_fig["private_firms_250"], H_FIRMS_250)),
            ("6.3 H private in-frame firms, all", seed, h_fig["private_firms_total"], "2,638,145 ± 3%",
             abs(h_fig["private_firms_total"] / H_FIRMS_TOTAL[0] - 1) <= H_FIRMS_TOTAL[1]),
            ("6.4 H weighted employees, whole frame", seed, h_fig["weighted_employees"], "27.6m–29.6m",
             _in(h_fig["weighted_employees"], H_EMPLOYEES)),
            ("6.4 H paybill ÷ ASHE", seed, h_fig["paybill_ratio"], "1.09–1.21", _in(h_fig["paybill_ratio"], H_PAYBILL)),
            ("6.4 paybill ÷ ASHE move, H − A", seed, move, "+0.08 to +0.20", _in(move, H_PAYBILL_MOVE)),
            ("6.4 H paybill ÷ (BPE employees × ASHE mean)", seed, bpe_pay, "0.85–0.94", _in(bpe_pay, H_PAYBILL_BPE)),
            ("6.4 out-of-frame fall, A employment − H employees", seed, fall, "0.1m–0.6m",
             _in(fall, H_OUT_OF_FRAME_FALL)),
            ("6.4 H whole-frame 1000+ employees ÷ BPE Table 2", seed, whole, "0.60–0.72", _in(whole, H_WHOLE_1000)),
            ("6.5 H largest row's share of 1000+ employees", seed, share, "0.10–0.40", _in(share, H_TOP_SHARE)),
            ("6.6 H private 1000+ turnover (£)", seed, h_fig["private_1000_turnover"], "£1bn–£8bn",
             _in(h_fig["private_1000_turnover"], H_TURNOVER_1000)),
            ("6.6 H private 1000+ turnover per employee (£)", seed, per_employee, "< £1,000",
             per_employee is not None and per_employee < H_TURNOVER_PER_EMPLOYEE_MAX),
            ("6.6 A share of paybill in rows with paybill > turnover", seed, a_fig["pay_over_turnover_share"],
             "0.55–0.90", _in(a_fig["pay_over_turnover_share"], A_PAY_OVER_TURNOVER)),
            ("6.6 H share of paybill in rows with paybill > turnover", seed, h_fig["pay_over_turnover_share"],
             "0.65–0.95 and above A",
             _in(h_fig["pay_over_turnover_share"], H_PAY_OVER_TURNOVER)
             and h_fig["pay_over_turnover_share"] > a_fig["pay_over_turnover_share"]),
            ("6.6 A paybill ÷ (turnover − inputs)", seed, a_fig["pay_to_value_added"], "0.85–1.00",
             _in(a_fig["pay_to_value_added"], A_PAY_TO_VA)),
            ("6.6 H paybill ÷ (turnover − inputs)", seed, h_fig["pay_to_value_added"], "0.93–1.15",
             _in(h_fig["pay_to_value_added"], H_PAY_TO_VA)),
        ]  # fmt: skip
    unexpected = []
    for r in results:
        seed, h_fig, rec = r["seed"], r["H"], r["record"]
        if h_fig["private_firms_250"] < UNEXPECTED_FIRMS_250_MIN:
            unexpected.append(
                f"seed {seed}: private 250+ firms {h_fig['private_firms_250']:,.0f} < 4,045"
            )
        if rec["by_band"]["250-499"]["employees_ratio"] > UNEXPECTED_250_499_MAX:
            unexpected.append(f"seed {seed}: 250-499 above 1.25 × BPE")
        share = rec["largest_row_share_of_1000_plus_employees"]
        if share is not None and share > UNEXPECTED_TOP_SHARE:
            unexpected.append(
                f"seed {seed}: one row holds {share:.2f} of 1000+ employees"
            )
        if (
            h_fig["private_1000_turnover"]
            > UNEXPECTED_TURNOVER_SHARE * BPE_TURNOVER_1000
        ):
            unexpected.append(f"seed {seed}: 1000+ turnover above 0.02 of BPE")
    r_conditions = {
        "R6 BPE fixture, parity files and CI config unchanged": unchanged,
        "R8 record totals equal band sums": all(
            abs(
                r["record"]["totals"]["model_employees"]
                - sum(v["model_employees"] for v in r["record"]["by_band"].values())
            )
            <= 1e-6 * max(r["record"]["totals"]["model_employees"], 1.0)
            for r in results
        ),
    }
    return {
        "r_conditions": r_conditions,
        "unchanged_detail": detail,
        "conditions": conditions,
        "reports": reports,
        "unexpected": unexpected,
    }


# --- render ----------------------------------------------------------------------


def _f(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if abs(value) >= 1e5:
            return f"{value:,.0f}"
        return f"{value:.4f}"
    return str(value)


def render(results: list, verdict: dict) -> str:
    seeds = [r["seed"] for r in results]
    out = [
        "# UK firm tier 2 step 5: headcount coverage (fit report)",
        "",
        "A = step 1 on the paper targets. H = A + `--bpe-dir` + `--headcount-coverage`. "
        "Fast thinned builds (window 0.30, tails 0.05, 1,000 epochs), seeds "
        + ", ".join(map(str, seeds))
        + ". Build seconds (A / H): "
        + ", ".join(f"{r['seconds']['A']} / {r['seconds']['H']}" for r in results)
        + ".",
        "",
        "**The known limit.** Headcount is assigned by headcount rank; turnover is the "
        "paper's, capped at £50m and drawn independently. A 'holds' verdict says nothing "
        "about any per-firm ratio of pay or headcount to turnover. The BPE employee bands "
        "are in-sample: the 500+ bands match BPE by construction. Not a held-out test.",
        "",
        "## Class R",
        "",
        "| Condition | Result |",
        "|---|---|",
    ]
    for name, ok in verdict["r_conditions"].items():
        extra = f" ({verdict['unchanged_detail']})" if name.startswith("R6") else ""
        out.append(f"| {name} | {'held' if ok else '**failed**'}{extra} |")
    out.append(
        "| R1–R5, R7 | test_uk_firm_headcount_coverage.py (default never enters; "
        "pairing errors; the flag equals the three old flags; solve untouched; "
        "fixture pins and sums) |"
    )
    out += ["", "## Class P, T and S", "", "| Class | Condition | Seed | Value | Expected | Result |",
            "|---|---|---|---|---|---|"]  # fmt: skip
    for cls, name, seed, value, expected, ok in verdict["conditions"]:
        out.append(
            f"| {cls} | {name} | {seed} | {_f(value)} | {expected} | "
            f"{'held' if ok else '**fired**'} |"
        )
    r_ok = all(verdict["r_conditions"].values())
    p_ok = all(c[5] for c in verdict["conditions"] if c[0] == "P")
    ts_ok = all(c[5] for c in verdict["conditions"] if c[0] in ("T", "S"))
    if not (r_ok and p_ok):
        word = "no verdict yet: a class R or P condition missed"
    else:
        word = "holds" if ts_ok else "fails"
    out += ["", f"**Verdict (pre-registered): {word}.**", ""]

    out += [
        "## Bands (in-frame, statuses 1-4, employees, against BPE 2025 Table 1)",
        "",
        "| Band | BPE employees (k) | H employees (k) | Ratio | H businesses | BPE businesses |",
        "|---|---|---|---|---|---|",
    ]
    for band in UK_FIRM_HEADCOUNT_COVERAGE_BANDS:
        rows = [r["record"]["by_band"][band] for r in results]
        out.append(
            f"| {band} | {rows[0]['bpe_employees'] / 1e3:,.0f} | "
            + " / ".join(f"{x['model_employees'] / 1e3:,.0f}" for x in rows)
            + " | "
            + " / ".join(f"{x['employees_ratio']:.3f}" for x in rows)
            + " | "
            + " / ".join(f"{x['model_businesses']:,.0f}" for x in rows)
            + f" | {rows[0]['bpe_businesses']:,.0f} |"
        )
    tot = [r["record"]["totals"] for r in results]
    out.append(
        f"| Total | {tot[0]['bpe_employees'] / 1e3:,.0f} | "
        + " / ".join(f"{x['model_employees'] / 1e3:,.0f}" for x in tot)
        + " | "
        + " / ".join(f"{x['employees_ratio']:.3f}" for x in tot)
        + " | "
        + " / ".join(f"{x['model_businesses']:,.0f}" for x in tot)
        + f" | {tot[0]['bpe_businesses']:,.0f} |"
    )
    out += [
        "",
        "Cell A as published (all rows, ONS employment, thousands): "
        + "; ".join(
            f"{band} "
            + " / ".join(
                f"{r['A']['employee_bands_thousand'][band]:,.0f}" for r in results
            )
            for band in results[0]["A"]["employee_bands_thousand"]
        )
        + ".",
        "",
        "## Four groups (cell H, weighted employees and paybill)",
        "",
        "| Group | Employees (k) | Paybill £bn |",
        "|---|---|---|",
    ]
    for group in results[0]["record"]["groups"]:
        rows = [r["record"]["groups"][group] for r in results]
        out.append(
            f"| {group} | "
            + " / ".join(f"{x['weighted_employees'] / 1e3:,.0f}" for x in rows)
            + " | "
            + " / ".join(f"{x['weighted_paybill_gbp'] / 1e9:,.1f}" for x in rows)
            + " |"
        )
    out += [
        "",
        "## Report-only figures (ranges written before the build)",
        "",
        "| Figure | Seed | Value | Range | In range |",
        "|---|---|---|---|---|",
    ]
    for name, seed, value, bounds, ok in verdict["reports"]:
        out.append(
            f"| {name} | {seed} | {_f(value)} | {bounds} | {'yes' if ok else '**no**'} |"
        )
    misses = [x for x in verdict["reports"] if not x[4]]
    out += ["", "## Surprises (outside their pre-written ranges)", ""]
    out += [
        f"- {name}, seed {seed}: {_f(value)} against {bounds}"
        for name, seed, value, bounds, _ in misses
    ] or ["None."]
    out += ["", "## Unexpected (section 8)", ""]
    out += [f"- {u}" for u in verdict["unexpected"]] or [
        "None of the section 8 triggers fired."
    ]
    out += [
        "",
        "## Also reported, no range (seed 42)",
        "",
        "Largest headcount in H: "
        + " / ".join(f"{r['H']['largest_employment']:,.0f}" for r in results)
        + ". Cell H paybill by section, £bn: "
        + ", ".join(
            f"{k} {v:.1f}"
            for k, v in sorted(results[0]["H"]["section_paybill_bn"].items())
        )
        + ". Cell H employees by section, thousands: "
        + ", ".join(
            f"{k} {v:,.0f}"
            for k, v in sorted(results[0]["H"]["section_employees_thousand"].items())
        )
        + ".",
        "",
        f"Record note: {results[0]['record']['note']}",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--step3-json", type=Path, default=None)
    parser.add_argument("--saved-3c", type=Path, default=None)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(argv)
    read_uk_firm_bpe_source(BPE)  # fail fast on a bad fixture
    if args.render_only:
        with (args.out / "results.pkl").open("rb") as handle:
            results = pickle.load(handle)  # noqa: S301 - own output
    else:
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for seed in args.seeds:
                result = _run_seed(seed, Path(tmp))
                print(f"seed {seed}: {result['seconds']}", file=sys.stderr)
                results.append(result)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "results.pkl").open("wb") as handle:
            pickle.dump(results, handle)
    step3 = None
    if args.step3_json is not None and args.step3_json.exists():
        step3 = json.loads(args.step3_json.read_text())
    verdict = evaluate(results, step3, args.saved_3c)
    (args.out / "headcount_coverage_fit_report.md").write_text(
        render(results, verdict), encoding="utf-8"
    )
    with (args.out / "headcount_coverage_records.json").open("w") as handle:
        json.dump({r["seed"]: r["record"] for r in results}, handle, indent=1)
    print(f"Wrote {args.out / 'headcount_coverage_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
