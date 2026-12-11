#!/usr/bin/env python3
"""Fit report for UK firm tier 2 step T3: legal status x size counts (pre-registered).

Builds, per seed (42, 43, 44), T2's ``ref`` recipe (thinned,
``UKFirmGenerationConfig.fast``, the VAT double at the solve) and ``step``
(the same plus ``legal_status_counts=True``), keeps both, then checks R7 and
P1-P10. P3 (weights, pre-solve and status-independent columns), P4 (the
catch-all: no column outside the 19 listed may differ) and P6 (each listed
column differs only on its locus) run before anything else is computed on
``step``. Only if every condition holds does it print the class T pass line,
the section 7 column table with measured sizes, the section 9 ranges, the tax
totals beside T2's, T6 readiness, and the surprises and unexpected items.

It refuses to build or to open a build unless the working tree has no
uncommitted change under ``packages/`` or ``tools/``. When it builds it
writes ``<builds>/report/provenance.json`` (commit, build times, parquet
sha256); with ``--report-only`` it refuses a build whose sha256 is not there.
``--peuk-check`` (after the policyengine-uk hand-off) evaluates P11 from each
``step/check/`` folder with T2's check.

The Table 13 and Table 15 distances (report only) are the mass-weighted mean,
over (industry group x turnover band) or (region x turnover band) cells of
in-frame rows with positive turnover, of half the L1 distance between the
cell's weighted status shares and the table's.

Exit codes: 0, every R and P condition holds and T3 passes; 2, an R or P
condition fails or a stop trigger fired (no figure printed beyond what a stop
requires); 3, the conditions hold and T3 fails a class T line. T6 readiness
does not change the exit code.

Usage::

    uv run python tools/report_uk_firm_legal_status_counts_fit.py \\
        --builds <dir> --t2-ref <T2 ref builds> --t2-records <json> \\
        [--seeds 42 43 44] [--out <dir>] [--report-only] [--peuk-check]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_attributes import (
    industry_group_divisions,
    parse_turnover_band_lowers,
    turnover_band_index,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles
from microcosm.build.uk_runtime.firm_tax_totals import (
    _weight_baselines,
    read_uk_firm_tax_total_bases,
    uk_firm_tax_totals_record,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_tax_totals_fit import (  # noqa: E402
    ATTRIBUTES,
    PROCESSED,
    REFERENCE_DIRS,
    REPOSITORY_ROOT,
    TAX_TOTALS,
    MixDoubleRules,
    _config,
    peuk_check,
)

KEY = "uk_firm_legal_status_counts"
BASE_COMMIT = "0d878fc3f"
SEEDS = (42, 43, 44)
TOL = 1e-9
TABLE12 = ATTRIBUTES / "ons_legal_status_employment.csv"
TABLE13 = ATTRIBUTES / "ons_legal_status_turnover.csv"
TABLE15 = ATTRIBUTES / "ons_legal_status_region_turnover.csv"

# Section 5.
SRC = "packages/microcosm-build/src/microcosm/build"
ALLOWED_CHANGES = (
    f"{SRC}/uk_runtime/firm_legal_status_counts.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_legal_status_counts.py",
    "tools/report_uk_firm_legal_status_counts_fit.py",
    "changelog.d/1705-uk-firm-legal-status-counts.added.md",
    f"{SRC}/uk_runtime/firm_build.py",
    "tools/build_uk_firms.py",
    "docs/firm-support-plan.md",
)
MUST_NOT_CHANGE = (
    *(
        f"{SRC}/uk_runtime/{name}.py"
        for name in (
            "firm_attributes",
            "firm_headcount",
            "firm_public_sector",
            "firm_paybill",
            "firm_pay_distribution",
            "firm_employment_allowance",
            "firm_employment_allowance_takeup",
            "firm_profit",
            "firm_rd_tax_credits",
            "firm_rateable_value",
            "firm_table",
            "firm_generation",
            "firm_universe",
            "firm_registration_by_sector",
            "firm_industry_group_counts",
            "firm_tax_totals",
            "firm_tax_doubles",
        )
    ),
    f"{SRC}/firms/registration.py",
    f"{SRC}/firms/registration_by_group.py",
    "tools/report_uk_firm_tax_totals_fit.py",
    "tools/report_uk_firm_industry_group_counts.py",
    "tools/report_uk_firm_vat_registration_by_sector_fit.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
)

# T2's ref parquet sha256 (P1) and cell A (P2), as T2 printed them.
REF_SHA256 = {
    42: "759855bf4a55e53856eec3f6a9cc046efc2d8b4e34a369b98011c5fd9d0633af",
    43: "f7035275d3d37b48ed0e0e195752a55cfa497142b1281879e69d7ef7439c6b12",
    44: "16ba6f4d4c3e0d49ee9bc213635d8019853c0dd7d45fda147a61502de11913a7",
}
CELL_A = {
    42: {
        "rows": 626283,
        "p99_final_over_base": 2.4108450248714335,
        "max_final_over_base": 9.379208835184228,
        "kish_effective_sample_size": 154202.71647499446,
    },
    43: {
        "rows": 625790,
        "p99_final_over_base": 2.431013913618428,
        "max_final_over_base": 9.786668280540722,
        "kish_effective_sample_size": 151812.97162579096,
    },
    44: {
        "rows": 626626,
        "p99_final_over_base": 2.446069432479062,
        "max_final_over_base": 10.212437065664979,
        "kish_effective_sample_size": 151323.31605225758,
    },
}
IN_FRAME_ROWS = {42: 414_883, 43: 414_390, 44: 415_226}
P_REF_SEEN = {42: 9_344.9, 43: 9_370.4, 44: 9_485.7}

# Section 7.
PRE_SOLVE = (
    "firm_id",
    "firm_weight",
    "base_weight",
    "in_frame",
    "firm_turnover",
    "firm_input_costs",
    "firm_sic_section",
    "firm_sic_division",
    "data_vintage",
    "source_firm_id",
    "source_firm_key",
)
STATUS_INDEPENDENT = (
    "vat_scope",
    "vat_registered",
    "firm_standard_rated_supplies",
    "firm_exempt_supplies",
    "firm_vat_voluntarily_registered",
    "firm_input_vat",
    "ons_region_code",
    "firm_region",
    "firm_in_england",
    "firm_household_sales",
    "firm_intermediate_sales",
    "firm_other_final_sales",
)
IDENTICAL = PRE_SOLVE + STATUS_INDEPENDENT
LISTED = (
    "ons_legal_status",
    "firm_legal_form",
    "firm_is_public_body",
    "firm_is_charity",
    "firm_is_public_sector",
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_paybill",
    "firm_mean_pay",
    "firm_employees_below_secondary_threshold",
    "firm_paybill_below_secondary_threshold",
    "firm_claims_employment_allowance",
    "firm_employment_allowance_rule_claims",
    "firm_is_single_director_company",
    "firm_taxable_trading_profit",
    "firm_qualifying_rd_expenditure",
    "firm_is_sme",
    "firm_rateable_value",
)
RECEIPT_MAY_DIFFER = (
    "output",
    "uk_firm_headcount",
    "uk_firm_paybill_anchor",
    "uk_firm_paybill_in_frame",
    "uk_firm_paybill_fallback_counts",
    "uk_firm_pay_distribution",
    "uk_firm_employment_allowance",
    "uk_firm_employment_allowance_takeup",
    "uk_firm_profit",
    "uk_firm_public_sector",
    "uk_firm_rateable_value",
    "uk_firm_rd_tax_credits",
    KEY,
    "config",  # checked apart: only the flag's key may differ
)
HEADCOUNT_IDENTICAL = ("small_band_redraw", "out_of_frame_employment_removed")
SOLVE_SECTIONS = ("calibration", "target_diagnostics", "validation", "validation_basis")

# Section 7 sizes: (rows that differ, unweighted change, weighted change).
# Kinds: "diff" step - ref; "pct" unweighted step / ref - 1; "ratio" weighted
# step / ref; "net_true" step - ref count of true rows; None: no range.
INF = math.inf
SIZES: dict[str, dict[str, Any]] = {
    "ons_legal_status": {
        "rows": (2_500, 9_000),
        "weighted": ("relabelled", (20_000, 40_000)),
    },
    "firm_legal_form": {
        "rows": (2_000, 9_000),
        "unweighted": ("net_other_rows", (-200, 400)),
        "weighted": (
            "other_and_company",
            {"OTHER": (0, 1_000), "COMPANY": (-5_000, 2_000)},
        ),
    },
    "firm_is_public_body": {
        "rows": (150, 3_000),
        "unweighted": ("net_true", (80, 600)),
        "weighted": ("net_true", (800, 2_000)),
    },
    "firm_is_charity": {
        "rows": (200, 4_000),
        "unweighted": ("net_true", (-400, -30)),
        "weighted": ("net_true", (-1_300, -600)),
    },
    "firm_is_public_sector": {
        "rows": (150, 3_000),
        "unweighted": ("net_true", (80, 600)),
        "weighted": ("net_true", (800, 2_000)),
    },
    "ons_employment": {
        "rows": (3_500, 60_000),
        "unweighted": ("diff", (-0.9e6, 0.5e6)),
        "weighted": ("diff", (-1.0e6, -0.10e6)),
    },
    "firm_employees": {
        "rows": (4_000, 65_000),
        "unweighted": ("diff", (-0.9e6, 0.5e6)),
        "weighted": ("diff", (-1.05e6, -0.10e6)),
    },
    "firm_employee_size_band": {"rows": (1_000, 20_000)},
    "firm_paybill": {
        "rows": (4_000, 65_000),
        "unweighted": ("diff", (-35e9, 20e9)),
        "weighted": ("diff", (-42e9, -4e9)),
    },
    "firm_mean_pay": {"rows": (100, 6_000), "unweighted": ("diff", (-250e6, 250e6))},
    "firm_employees_below_secondary_threshold": {
        "rows": (1_500, 60_000),
        "unweighted": ("pct", (-0.25, 0.15)),
        "weighted": ("ratio", (0.95, 1.01)),
    },
    "firm_paybill_below_secondary_threshold": {
        "rows": (1_500, 60_000),
        "unweighted": ("pct", (-0.25, 0.15)),
        "weighted": ("ratio", (0.95, 1.01)),
    },
    "firm_claims_employment_allowance": {
        "rows": (200, 8_000),
        "unweighted": ("net_true", (-1_500, 1_500)),
        "weighted": ("ratio", (0.995, 1.005)),
    },
    "firm_employment_allowance_rule_claims": {
        "rows": (100, 5_000),
        "unweighted": ("net_true", (-2_000, 2_000)),
        "weighted": ("ratio", (0.98, 1.02)),
    },
    "firm_is_single_director_company": {
        "rows": (50, 4_000),
        "unweighted": ("net_true", (-1_500, 1_500)),
        "weighted": ("ratio", (0.97, 1.03)),
    },
    "firm_taxable_trading_profit": {
        "rows": (20_000, 205_000),
        "unweighted": ("pct", (-0.10, 0.10)),
        "weighted": ("ratio", (0.998, 1.002)),
    },
    "firm_qualifying_rd_expenditure": {
        "rows": (300, 12_700),
        "unweighted": ("pct", (-0.25, 0.25)),
        "weighted": ("ratio", (0.97, 1.03)),
    },
    "firm_is_sme": {
        "rows": (10, 1_500),
        "unweighted": ("net_true", (-800, 800)),
        "weighted": ("net_true", None),
    },
    "firm_rateable_value": {
        "rows": (20_000, 307_000),
        "unweighted": ("pct", (-0.08, 0.08)),
        "weighted": ("ratio", (1 - 1e-6, 1 + 1e-6)),
    },
}

# Section 9 ranges (step, every seed).
RANGES: dict[str, tuple[float, float]] = {
    "relabelled weight": (20_000.0, 40_000.0),
    "rows relabelled": (2_500.0, 9_000.0),
    "largest miss / cell's largest row weight": (0.0, 1.5),
    "status 1 in frame": (2_110e3, 2_118e3),
    "status 2 in frame": (388e3, 395e3),
    "status 3 in frame": (169e3, 174e3),
    "status 4 in frame": (100.0, 250.0),
    "status 5 in frame": (2_250.0, 2_700.0),
    "status 6 in frame": (4_450.0, 5_050.0),
    "status 7 in frame": (49_500.0, 51_200.0),
    "statuses 5-7 / Table 12 96,470": (0.585, 0.607),
    "private 0-4 / Table 12": (1.005, 1.016),
    "private 5-9 / Table 12": (1.020, 1.032),
    "private 10-19 / Table 12": (1.020, 1.035),
    "private 20-49 / Table 12": (1.025, 1.038),
    "private 50-99 / Table 12": (1.040, 1.056),
    "private 100-249 / Table 12": (1.058, 1.073),
    "P_step / Table 12 8,365": (1.065, 1.100),
    "P_step / BPE 8,335": (1.069, 1.104),
    "|P_step - P_tgt|": (0.0, 84.0),
    "between-group residual": (0.060, 0.105),
    "implied 250-499 / BPE, (P_step - 4,045) / 4,290": (1.12, 1.22),
    "status 5 at 250+ (record) / Table 12 1,490": (0.75, 0.90),
    "central government factor": (3.5, 8.0),
    "local government factor": (6.5, 11.5),
    "status 5 and 6 rows (receipt)": (3_500.0, 4_300.0),
    "largest firm_employees": (11_000.0, 24_000.0),
    "ons_employment step / ref": (0.962, 0.996),
    "employees step / ref": (0.960, 0.996),
    "paybill step / ref": (0.958, 0.996),
    "paybill / RTI pay": (0.81, 0.85),
    "employer NIC / cash incl. Class 1A": (0.84, 0.89),
    "NIC before EA / paybill": (0.1055, 0.1085),
    "levy step / ref": (0.88, 1.01),
    "levy / cash": (0.49, 0.58),
    "corporation tax / liabilities": (0.984, 0.996),
    "CT step / ref": (0.995, 1.005),
    "EA claimants / HMRC": (0.985, 1.000),
    "EA cost / HMRC": (1.76, 1.82),
    "NNDR net / collectable": (1.13, 1.21),
    "NNDR gross / NNDR3 gross": (1.027, 1.031),
    "charitable relief step - ref (£bn)": (-0.6, 0.3),
}
TABLE12_PRIVATE_TOP = 8_365.0
BPE_TOP = 8_335.0
BPE_250_499_SPLIT = (4_045.0, 4_290.0)
TABLE12_PUBLIC_NONPROFIT = 96_470.0
TABLE12_STATUS5_TOP = 1_490.0
ONS_PUBLIC = {5: 4_020_000.0, 6: 1_977_000.0}
T1_MIN_DROP = 167.3
TOP_EMPLOYMENT = 250


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300) if b != 0 else abs(a)


def _twice(low: float, high: float) -> tuple[float, float]:
    centre, half = (low + high) / 2, (high - low) / 2
    return centre - 2 * half, centre + 2 * half


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
    ).stdout


# --- R7 and the commit ------------------------------------------------------------


def r7() -> dict[str, Any]:
    changed = sorted(
        set(git("diff", "--name-only", BASE_COMMIT).split())
        | set(git("diff", "--name-only", "--cached", BASE_COMMIT).split())
    )
    outside = [p for p in changed if p not in ALLOWED_CHANGES]
    forbidden = [p for p in changed if p in MUST_NOT_CHANGE]
    fixtures = [p for p in changed if "/fixtures/" in p or p.startswith(".github")]
    return {
        "holds": not outside and not forbidden and not fixtures,
        "changed": changed,
        "outside_allowed": outside,
        "must_not_change_touched": forbidden,
        "fixtures_or_ci": fixtures,
    }


def clean_tree() -> tuple[bool, str, str]:
    dirty = git("status", "--porcelain", "--", "packages", "tools").strip()
    commit = git("rev-parse", "HEAD").strip()
    return not dirty, dirty, commit


# --- builds -------------------------------------------------------------------------


def _build(seed: int, out: Path, flag: bool) -> dict[str, Any]:
    rules = MixDoubleRules()
    extra = {"legal_status_counts": True} if flag else {}
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=out,
        rules=rules,
        config=_config(seed, rules),
        employment_allowance=True,
        bpe_mid_headcount=True,
        out_of_frame_no_employees=True,
        sut_input_ratio=True,
        **REFERENCE_DIRS,
        **extra,
    )


def make_builds(builds: Path, seeds: list[int], commit: str) -> dict[str, Any]:
    provenance: dict[str, Any] = {"commit": commit, "builds": {}}
    stops: list[str] = []
    for seed in seeds:
        for name, flag in (("ref", False), ("step", True)):
            folder = builds / f"seed{seed}" / name
            started = time.time()
            try:
                _build(seed, folder, flag)
            except ValueError as error:  # S6: no group, or M > 0 with N = 0
                stops.append(f"S6: seed {seed} {name}: {error}")
                print(f"seed {seed} {name}: refused: {error}", file=sys.stderr)
                continue
            ended = time.time()
            provenance["builds"][f"{seed}/{name}"] = {
                "start": started,
                "end": ended,
                "seconds": round(ended - started, 1),
                "sha256": sha256_file(folder / "uk_firms.parquet"),
            }
            print(f"seed {seed} {name}: {ended - started:.1f} s", file=sys.stderr)
    (builds / "report").mkdir(parents=True, exist_ok=True)
    (builds / "report" / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    return {"provenance": provenance, "stops": stops}


def load(folder: Path) -> tuple[pd.DataFrame, dict, str]:
    sha = sha256_file(folder / "uk_firms.parquet")
    table = pd.read_parquet(folder / "uk_firms.parquet")
    receipt = json.loads((folder / "uk_firms.receipt.json").read_text())
    return table, receipt, sha


# --- shared keys --------------------------------------------------------------------


def _table12() -> pd.DataFrame:
    t = pd.read_csv(TABLE12, dtype={"industry_group": str, "employment_band": str})
    t["industry_group"] = t["industry_group"].str.strip()
    t["employment_band"] = t["employment_band"].str.strip()
    return t


def _groups(table: pd.DataFrame, keys: list[str]) -> np.ndarray:
    division_group = industry_group_divisions(keys)
    return np.array(
        [division_group.get(int(d), "") for d in table["firm_sic_division"]],
        dtype=object,
    )


def _bands(values: np.ndarray, labels: list[str]) -> np.ndarray:
    lowers = parse_turnover_band_lowers(labels)
    names = np.array(list(lowers), dtype=object)
    idx = turnover_band_index(np.asarray(values, dtype=np.float64), lowers)
    return names[np.clip(idx, 0, len(names) - 1)]


def _differs(ref: pd.DataFrame, step: pd.DataFrame, column: str) -> np.ndarray:
    a, b = ref[column], step[column]
    same = (a == b).fillna(False).to_numpy(bool) | (a.isna() & b.isna()).to_numpy()
    return ~same


# --- P3, P4, P6: before anything else on step ----------------------------------------


def p3(ref, step, r_receipt, s_receipt) -> dict[str, Any]:
    if len(ref) != len(step) or not ref["firm_id"].equals(step["firm_id"]):
        return {"holds": False, "detail": "rows or row order differ"}
    unequal = [c for c in IDENTICAL if not ref[c].equals(step[c])]
    sections = [s for s in SOLVE_SECTIONS if r_receipt.get(s) != s_receipt.get(s)]
    return {
        "holds": not unequal and not sections,
        "detail": {
            "columns differing": unequal,
            "receipt sections differing": sections,
        },
    }


def p4(ref, step) -> dict[str, Any]:
    detail: dict[str, Any] = {}
    if list(ref.columns) != list(step.columns):
        detail["column set or order"] = {
            "ref only": [c for c in ref.columns if c not in step.columns],
            "step only": [c for c in step.columns if c not in ref.columns],
            "same set, other order": set(ref.columns) == set(step.columns),
        }
        return {"holds": False, "detail": detail}
    dtypes = [c for c in ref.columns if ref[c].dtype != step[c].dtype]
    if dtypes:
        detail["dtype"] = {c: (str(ref[c].dtype), str(step[c].dtype)) for c in dtypes}
    unlisted = {}
    for column in ref.columns:
        if column in LISTED:
            continue
        d = _differs(ref, step, column)
        if d.any():
            entry: dict[str, Any] = {"rows": int(d.sum())}
            if pd.api.types.is_numeric_dtype(ref[column]):
                entry["unweighted change"] = float(
                    step[column].astype(float).sum() - ref[column].astype(float).sum()
                )
            unlisted[column] = entry
    if unlisted:
        detail["unlisted columns differing"] = unlisted
    missing = [c for c in LISTED + IDENTICAL if c not in ref.columns]
    extra = [c for c in ref.columns if c not in LISTED + IDENTICAL]
    if missing or extra:
        detail["column list"] = {"missing": missing, "not in section 7": extra}
    return {"holds": not detail, "detail": detail}


def loci(ref: pd.DataFrame, step: pd.DataFrame) -> dict[str, Any]:
    status_ref = ref["ons_legal_status"].to_numpy()
    status_step = step["ons_legal_status"].to_numpy()
    frame = ref["in_frame"].to_numpy(bool)
    relabelled = status_ref != status_step
    d = {c: _differs(ref, step, c) for c in LISTED}
    public = np.isin(status_ref, (5, 6)) | np.isin(status_step, (5, 6))
    private_both = np.isin(status_ref, (1, 2, 3, 4)) & np.isin(
        status_step, (1, 2, 3, 4)
    )
    emp = ref["ons_employment"].to_numpy()
    mid = (emp >= 5) & (emp <= 249)
    company_either = (status_ref == 1) | (status_step == 1)
    rule = "firm_employment_allowance_rule_claims"
    rule_either = ref[rule].to_numpy(bool) | step[rule].to_numpy(bool)
    allowed = {
        "ons_legal_status": relabelled & frame,
        "firm_legal_form": relabelled,
        "firm_is_public_body": relabelled,
        "firm_is_charity": relabelled,
        "firm_is_public_sector": relabelled,
        "ons_employment": relabelled | (frame & public) | (frame & private_both & mid),
        "firm_employees": d["ons_employment"] | relabelled,
        "firm_employee_size_band": d["firm_employees"],
        "firm_paybill": d["firm_employees"],
        "firm_mean_pay": d["firm_employees"],
        "firm_employees_below_secondary_threshold": d["firm_employees"],
        "firm_paybill_below_secondary_threshold": d["firm_employees"],
        "firm_claims_employment_allowance": rule_either,
        "firm_employment_allowance_rule_claims": relabelled | d["ons_employment"],
        "firm_is_single_director_company": relabelled | d["ons_employment"],
        "firm_taxable_trading_profit": company_either,
        "firm_qualifying_rd_expenditure": company_either,
        "firm_is_sme": d["ons_employment"]
        | d["firm_employees"]
        | d["firm_qualifying_rd_expenditure"],
        "firm_rateable_value": ref["firm_in_england"].to_numpy(bool),
    }
    outside = {c: int((d[c] & ~allowed[c]).sum()) for c in LISTED}
    outside_change = {}
    for c in LISTED:
        rows = d[c] & ~allowed[c]
        if rows.any() and pd.api.types.is_numeric_dtype(ref[c]):
            outside_change[c] = float(
                step[c].to_numpy()[rows].astype(float).sum()
                - ref[c].to_numpy()[rows].astype(float).sum()
            )
    outside["firm_paybill equal to firm_employees rows"] = int(
        (d["firm_paybill"] != d["firm_employees"]).sum()
    )
    # Section 13: decision 8's test (status 1-3 on both, not relabelled, ref
    # headcount 1-4, in frame) — inside the locus only if it does not move.
    small = (
        frame & ~relabelled & np.isin(status_ref, (1, 2, 3)) & (emp >= 1) & (emp <= 4)
    )
    return {
        "holds": all(v == 0 for v in outside.values()),
        "outside": outside,
        "outside unweighted change": outside_change,
        "rows differing": {c: int(d[c].sum()) for c in LISTED},
        "locus rows": {c: int(allowed[c].sum()) for c in LISTED},
        "decision 8 rows moved": int((small & d["ons_employment"]).sum()),
        "_d": d,
        "_relabelled": relabelled,
    }


# --- P5, P7, P8, P9, P10 ------------------------------------------------------------


def p5(ref, step, record, d6) -> dict[str, Any]:
    relabelled = d6["_relabelled"]
    frame = ref["in_frame"].to_numpy(bool)
    weight = step["firm_weight"].to_numpy(np.float64)
    out_of_frame = int((relabelled & ~frame).sum())
    rows = int(relabelled.sum())
    w = float(weight[relabelled].sum())
    # National from -> to matrix from the parquet against the record's.
    pairs = pd.DataFrame(
        {
            "a": ref["ons_legal_status"].to_numpy()[relabelled],
            "b": step["ons_legal_status"].to_numpy()[relabelled],
            "w": weight[relabelled],
        }
    )
    mine = {
        f"{a}->{b}": (int(len(g)), float(g["w"].sum()))
        for (a, b), g in pairs.groupby(["a", "b"])
    }
    theirs: dict[str, list[float]] = {}
    bad_direction = []
    for cell in record["cells"]:
        for key, move in cell["moves"].items():
            a, b = key.split("->")
            sa, sb = cell["statuses"][a], cell["statuses"][b]
            if not (sa["before"] > sa["target"] and sb["before"] < sb["target"]):
                bad_direction.append(
                    (cell["industry_group"], cell["employment_band"], key)
                )
            entry = theirs.setdefault(key, [0, 0.0])
            entry[0] += move["rows"]
            entry[1] += move["weight"]
    matrix_ok = set(mine) == set(theirs) and all(
        mine[k][0] == theirs[k][0] and _rel(mine[k][1], theirs[k][1]) <= TOL
        for k in mine
    )
    holds = (
        out_of_frame == 0
        and rows == record["rows_relabelled"]
        and w == record["weight_relabelled"]
        and matrix_ok
        and not bad_direction
    )
    return {
        "holds": holds,
        "detail": {
            "relabelled out of frame": out_of_frame,
            "rows": (rows, record["rows_relabelled"]),
            "weight": (w, record["weight_relabelled"]),
            "weight equal exactly": w == record["weight_relabelled"],
            "from -> to equal to the record": matrix_ok,
            "moves not surplus -> deficit": bad_direction,
        },
        "matrix": mine,
    }


def _cell_counts(table, t12, statuses) -> dict[tuple[str, str, int], float]:
    keys = sorted(t12["industry_group"].unique())
    labels = list(dict.fromkeys(t12["employment_band"]))
    scope = table["in_frame"].to_numpy(bool) & (
        table["firm_turnover"].to_numpy(np.float64) > 0
    )
    g = _groups(table, keys)
    e = _bands(table["ons_employment"].to_numpy(), labels)
    frame = pd.DataFrame(
        {
            "g": g[scope],
            "e": e[scope],
            "s": table["ons_legal_status"].to_numpy()[scope],
            "w": table["firm_weight"].to_numpy(np.float64)[scope],
        }
    )
    frame = frame[frame["s"].isin(statuses)]
    return frame.groupby(["g", "e", "s"])["w"].sum().to_dict()


def p7(ref, step, record, t12) -> dict[str, Any]:
    bad: dict[str, list] = {
        "targets": [],
        "group mass": [],
        "before": [],
        "after": [],
        "bound": [],
    }
    keys = sorted(t12["industry_group"].unique())
    scope = ref["in_frame"].to_numpy(bool) & (ref["firm_turnover"].to_numpy() > 0)
    g_ref = _groups(ref, keys)
    weight = ref["firm_weight"].to_numpy(np.float64)
    group_mass = {k: float(weight[scope & (g_ref == k)].sum()) for k in keys}
    by_group: dict[str, float] = {}
    for cell in record["cells"]:
        by_group[cell["industry_group"]] = (
            by_group.get(cell["industry_group"], 0.0) + cell["mass"]
        )
    for k in keys:
        if _rel(by_group.get(k, 0.0), group_mass[k]) > TOL:
            bad["group mass"].append((k, by_group.get(k, 0.0), group_mass[k]))
    t = t12.groupby(["industry_group", "employment_band", "legal_status"])[
        "enterprises"
    ].sum()
    cell_before = _cell_counts(ref, t12, (1, 2, 3, 4, 7))
    cell_after = _cell_counts(step, t12, (1, 2, 3, 4, 7))
    group_status_ref: dict[tuple[str, int], float] = {}
    group_status_step: dict[tuple[str, int], float] = {}
    for _name, table, store in (
        ("ref", ref, group_status_ref),
        ("step", step, group_status_step),
    ):
        g = _groups(table, keys)
        s = table["ons_legal_status"].to_numpy()
        for k in keys:
            for code in (5, 6):
                store[(k, code)] = float(weight[scope & (g == k) & (s == code)].sum())
    rec_group: dict[tuple[str, int], list[float]] = {}
    for cell in record["cells"]:
        group, band = cell["industry_group"], cell["employment_band"]
        total = float(sum(t.get((group, band, s), 0.0) for s in range(1, 8)))
        w_max = cell["largest_row_weight"]
        for code, row in cell["statuses"].items():
            s = int(code)
            share = t.get((group, band, s), 0.0) / total
            if abs(row["target"] - cell["mass"] * share) > 1e-12 * max(
                cell["mass"], 1.0
            ):
                bad["targets"].append((group, band, s))
            if abs(row["after"] - row["target"]) > 2.0 * w_max:
                bad["bound"].append(
                    (group, band, s, row["after"] - row["target"], w_max)
                )
            if s in (5, 6):
                entry = rec_group.setdefault((group, s), [0.0, 0.0])
                entry[0] += row["before"]
                entry[1] += row["after"]
                continue
            for label, mine, rec_value in (
                ("before", cell_before.get((group, band, s), 0.0), row["before"]),
                ("after", cell_after.get((group, band, s), 0.0), row["after"]),
            ):
                if abs(mine - rec_value) > TOL * max(abs(rec_value), 1.0):
                    bad[label].append((group, band, s, mine, rec_value))
    for (group, s), (before, after) in rec_group.items():
        if abs(group_status_ref[(group, s)] - before) > TOL * max(before, 1.0):
            bad["before"].append(
                (group, "all bands", s, group_status_ref[(group, s)], before)
            )
        if abs(group_status_step[(group, s)] - after) > TOL * max(after, 1.0):
            bad["after"].append(
                (group, "all bands", s, group_status_step[(group, s)], after)
            )
    return {"holds": not any(bad.values()), "detail": bad}


def p8(step, s_receipt) -> dict[str, Any]:
    weight = step["firm_weight"].to_numpy(np.float64)
    employment = step["ons_employment"].to_numpy(np.float64)
    status = step["ons_legal_status"].to_numpy()
    sectors = {
        v["ons_legal_status"]: v
        for v in s_receipt["uk_firm_public_sector"]["sectors"].values()
    }
    detail = {}
    holds = True
    for code, target in ONS_PUBLIC.items():
        rows = status == code
        total = float((weight[rows] * employment[rows]).sum())
        limit = 0.5 * float(weight[rows].max())
        receipt_value = sectors[code]["weighted_employment_after"]
        ok = abs(total - target) <= limit and _rel(total, receipt_value) <= TOL
        holds &= ok
        detail[code] = {
            "weighted employment": total,
            "target": target,
            "half largest row weight": limit,
            "receipt": receipt_value,
            "holds": ok,
        }
    return {"holds": holds, "detail": detail}


def p9(r_receipt, s_receipt) -> dict[str, Any]:
    bad = []
    for key in sorted(set(r_receipt) | set(s_receipt)):
        if key in RECEIPT_MAY_DIFFER:
            continue
        if r_receipt.get(key) != s_receipt.get(key):
            bad.append(key)
    config_r = dict(r_receipt["config"])
    config_s = dict(s_receipt["config"])
    flag = config_s.pop("legal_status_counts", None)
    if config_r != config_s or flag is not True or "legal_status_counts" in config_r:
        bad.append("config")
    if KEY in r_receipt or KEY not in s_receipt:
        bad.append(KEY)
    for sub in HEADCOUNT_IDENTICAL:
        if r_receipt["uk_firm_headcount"].get(sub) != s_receipt[
            "uk_firm_headcount"
        ].get(sub):
            bad.append(f"uk_firm_headcount.{sub}")
    return {"holds": not bad, "detail": bad}


def tax_record(table: pd.DataFrame) -> dict[str, Any]:
    return uk_firm_tax_totals_record(table, read_uk_firm_tax_total_bases(TAX_TOTALS))


def p10(record: dict, t2: dict) -> dict[str, Any]:
    bad = []
    for key, entry in t2["totals"].items():
        mine = record["totals"][key]["value"]
        if entry["value"] is None:
            if mine is not None:
                bad.append(key)
        elif _rel(mine, entry["value"]) > TOL and abs(mine - entry["value"]) > 1e-6:
            bad.append(key)
    return {"holds": not bad, "detail": bad}


# --- figures ------------------------------------------------------------------------


def _ratio(record: dict, total: str, basis: str) -> float | None:
    for e in record["against_official"].get(total, []):
        if e["basis"] == basis:
            return e["ratio"]
    return None


def _private_top(table: pd.DataFrame) -> float:
    frame = table["in_frame"].to_numpy(bool)
    private = np.isin(table["ons_legal_status"].to_numpy(), (1, 2, 3, 4))
    top = table["ons_employment"].to_numpy() >= TOP_EMPLOYMENT
    return float(table["firm_weight"].to_numpy(np.float64)[frame & private & top].sum())


def _tvd(table, t, key_values: np.ndarray, key_name: str) -> float:
    labels = list(dict.fromkeys(t["turnover_band"].astype(str).str.strip()))
    turnover_k = table["firm_turnover"].to_numpy(np.float64) / 1000.0
    scope = table["in_frame"].to_numpy(bool) & (turnover_k > 0)
    band = _bands(np.where(turnover_k > 0, turnover_k, 0.0), labels)
    frame = pd.DataFrame(
        {
            "k": key_values[scope],
            "b": band[scope],
            "s": table["ons_legal_status"].to_numpy()[scope],
            "w": table["firm_weight"].to_numpy(np.float64)[scope],
        }
    )
    model = frame.groupby(["k", "b", "s"])["w"].sum().unstack(fill_value=0.0)
    tab = t.assign(
        k=t[key_name].astype(str).str.strip(),
        b=t["turnover_band"].astype(str).str.strip(),
        s=t["legal_status"].astype(int),
    )
    tab = tab.groupby(["k", "b", "s"])["enterprises"].sum().unstack(fill_value=0.0)
    num, den = 0.0, 0.0
    for idx, row in model.iterrows():
        if idx not in tab.index or tab.loc[idx].sum() <= 0:
            continue
        mass = float(row.sum())
        p = row.reindex(range(1, 8), fill_value=0.0) / mass
        q = tab.loc[idx].reindex(range(1, 8), fill_value=0.0)
        q = q / q.sum()
        num += mass * 0.5 * float((p - q).abs().sum())
        den += mass
    return num / den if den > 0 else float("nan")


def tvds(table: pd.DataFrame, t12: pd.DataFrame) -> dict[str, float]:
    t13 = pd.read_csv(TABLE13, dtype={"industry_group": str, "turnover_band": str})
    t15 = pd.read_csv(TABLE15, dtype={"region_code": str, "turnover_band": str})
    keys13 = sorted(t13["industry_group"].str.strip().unique())
    return {
        "Table 13": _tvd(table, t13, _groups(table, keys13), "industry_group"),
        "Table 15": _tvd(
            table,
            t15,
            table["ons_region_code"].astype(str).str.strip().to_numpy(dtype=object),
            "region_code",
        ),
    }


def column_sizes(ref, step, lc) -> dict[str, dict[str, Any]]:
    d = lc["_d"]
    w = ref["firm_weight"].to_numpy(np.float64)
    out = {}
    for column in LISTED:
        a, b = ref[column], step[column]
        entry: dict[str, Any] = {"rows": int(d[column].sum())}
        spec = SIZES[column]
        u = spec.get("unweighted")
        if u is not None:
            kind = u[0]
            if kind == "diff":
                entry["unweighted"] = float(
                    b.astype(float).sum() - a.astype(float).sum()
                )
            elif kind == "pct":
                entry["unweighted"] = float(
                    b.astype(float).sum() / a.astype(float).sum() - 1
                )
            elif kind == "net_true":
                entry["unweighted"] = float(b.astype(bool).sum() - a.astype(bool).sum())
            elif kind == "net_other_rows":
                entry["unweighted"] = float((b == "OTHER").sum() - (a == "OTHER").sum())
        wt = spec.get("weighted")
        if wt is not None:
            kind = wt[0]
            if kind == "diff":
                entry["weighted"] = float(
                    (w * b.astype(float)).sum() - (w * a.astype(float)).sum()
                )
            elif kind == "ratio":
                entry["weighted"] = float(
                    (w * b.astype(float)).sum() / (w * a.astype(float)).sum()
                )
            elif kind == "net_true":
                entry["weighted"] = float(
                    w[b.to_numpy(bool)].sum() - w[a.to_numpy(bool)].sum()
                )
            elif kind == "relabelled":
                entry["weighted"] = float(w[d[column]].sum())
            elif kind == "other_and_company":
                entry["weighted"] = {
                    form: float(
                        w[(b == form).to_numpy()].sum()
                        - w[(a == form).to_numpy()].sum()
                    )
                    for form in ("OTHER", "COMPANY")
                }
        if column == "ons_legal_status":
            frame = ref["in_frame"].to_numpy(bool)
            entry["net weighted by status (in frame)"] = {
                s: float(
                    w[frame & (b.to_numpy() == s)].sum()
                    - w[frame & (a.to_numpy() == s)].sum()
                )
                for s in range(1, 8)
            }
        if column == "firm_employee_size_band":
            entry["weighted by band"] = {
                str(k): (
                    float(w[(a == k).to_numpy()].sum()),
                    float(w[(b == k).to_numpy()].sum()),
                )
                for k in sorted(set(a.dropna()) | set(b.dropna()))
            }
        if column == "firm_is_sme":
            entry["weighted (no range)"] = entry.get("weighted")
        out[column] = entry
    return out


def size_rows(seed: int, sizes: dict) -> list[dict[str, Any]]:
    rows = []

    def add(label, value, rng):
        low2, high2 = _twice(*rng)
        rows.append(
            {
                "seed": seed,
                "figure": label,
                "value": value,
                "range": rng,
                "in_range": rng[0] <= value <= rng[1],
                "outside_twice": not (low2 <= value <= high2),
            }
        )

    for column, spec in SIZES.items():
        got = sizes[column]
        add(f"{column}: rows differing", float(got["rows"]), spec["rows"])
        if "unweighted" in spec and spec["unweighted"][1] is not None:
            add(
                f"{column}: unweighted ({spec['unweighted'][0]})",
                got["unweighted"],
                spec["unweighted"][1],
            )
        if "weighted" in spec and spec["weighted"][1] is not None:
            kind, rng = spec["weighted"]
            if kind == "other_and_company":
                for form, r in rng.items():
                    add(f"{column}: weighted {form}", got["weighted"][form], r)
            else:
                add(f"{column}: weighted ({kind})", got["weighted"], rng)
    return rows


def seed_figures(seed, ref, step, tax_ref, tax_step, record, t12, lc) -> dict:
    r_table, r_receipt = ref
    s_table, s_receipt = step
    w = s_table["firm_weight"].to_numpy(np.float64)
    frame = s_table["in_frame"].to_numpy(bool)
    status = s_table["ons_legal_status"].to_numpy()
    emp = s_table["ons_employment"].to_numpy()
    labels = list(dict.fromkeys(t12["employment_band"]))
    band = _bands(emp, labels)
    private = np.isin(status, (1, 2, 3, 4))
    t12_private = (
        t12[t12["legal_status"].isin((1, 2, 3, 4))]
        .groupby("employment_band")["enterprises"]
        .sum()
    )
    national = record["national"]
    p_ref = _private_top(r_table)
    p_step = _private_top(s_table)
    p_tgt = national["private_top_band_target"]
    top = national["top_band"]
    status5_top = sum(
        c["statuses"]["5"]["after"]
        for c in record["cells"]
        if c["employment_band"] == top
    )
    sectors = {
        v["ons_legal_status"]: v
        for v in s_receipt["uk_firm_public_sector"]["sectors"].values()
    }
    nic_s, nic_r = tax_step["components"]["nic"], tax_ref["components"]["nic"]
    f: dict[str, Any] = {
        "scoped rows": record["scope"]["rows"],
        "cells with M > 0": len(record["cells"]),
        "relabelled weight": record["weight_relabelled"],
        "rows relabelled": float(record["rows_relabelled"]),
        "largest miss / cell's largest row weight": record[
            "largest_miss_over_row_weight"
        ],
        **{
            f"status {s} in frame": float(w[frame & (status == s)].sum())
            for s in range(1, 8)
        },
        "statuses 5-7 / Table 12 96,470": float(
            w[frame & np.isin(status, (5, 6, 7))].sum()
        )
        / TABLE12_PUBLIC_NONPROFIT,
        **{
            f"private {b} / Table 12": float(w[frame & private & (band == b)].sum())
            / float(t12_private[b])
            for b in labels[:-1]
        },
        "P_ref": p_ref,
        "P_step": p_step,
        "P_tgt": p_tgt,
        "P_step / Table 12 8,365": p_step / TABLE12_PRIVATE_TOP,
        "P_step / BPE 8,335": p_step / BPE_TOP,
        "|P_step - P_tgt|": abs(p_step - p_tgt),
        "between-group residual": national["between_group_residual"],
        "T6 readiness": 0.95 <= p_step / TABLE12_PRIVATE_TOP <= 1.05,
        "implied 250-499 / BPE, (P_step - 4,045) / 4,290": (
            p_step - BPE_250_499_SPLIT[0]
        )
        / BPE_250_499_SPLIT[1],
        "status 5 at 250+ (record) / Table 12 1,490": status5_top / TABLE12_STATUS5_TOP,
        "central government factor": sectors[5]["scale_factor"],
        "local government factor": sectors[6]["scale_factor"],
        "status 5 and 6 rows (receipt)": float(sectors[5]["rows"] + sectors[6]["rows"]),
        "largest firm_employees": float(s_table["firm_employees"].max()),
        "largest firm_employees, ref": float(r_table["firm_employees"].max()),
        "ons_employment step / ref": float((w * emp).sum())
        / float(
            (
                r_table["firm_weight"].to_numpy() * r_table["ons_employment"].to_numpy()
            ).sum()
        ),
        "employees step / ref": nic_s["employees"] / nic_r["employees"],
        "paybill step / ref": nic_s["paybill"] / nic_r["paybill"],
        "paybill / RTI pay": _ratio(tax_step, "firm_paybill", "paye_rti_aggregate_pay"),
        "employer NIC / cash incl. Class 1A": _ratio(
            tax_step, "firm_employer_ni", "cash_nic1_employer_including_class_1a"
        ),
        "NIC before EA / paybill": nic_s["ni_before_allowance"] / nic_s["paybill"],
        "levy step / ref": tax_step["components"]["levy"]["total"]
        / tax_ref["components"]["levy"]["total"],
        "levy / cash": _ratio(tax_step, "apprenticeship_levy", "cash"),
        "NIC step / ref": tax_step["totals"]["firm_employer_ni"]["value"]
        / tax_ref["totals"]["firm_employer_ni"]["value"],
        "public-body levy, step / ref": (
            tax_step["components"]["levy"]["public_body_levy"]
            / tax_ref["components"]["levy"]["public_body_levy"]
            if tax_ref["components"]["levy"]["public_body_levy"]
            else None
        ),
        "corporation tax / liabilities": _ratio(
            tax_step, "corporation_tax", "hmrc_liabilities_fy"
        ),
        "CT step / ref": tax_step["totals"]["corporation_tax"]["value"]
        / tax_ref["totals"]["corporation_tax"]["value"],
        "EA claimants / HMRC": _ratio(
            tax_step, "employment_allowance_claimants", "hmrc_claimants"
        ),
        "EA claimants step / ref": tax_step["components"]["ea"]["claimants"]
        / tax_ref["components"]["ea"]["claimants"],
        "EA cost / HMRC": _ratio(tax_step, "employment_allowance", "hmrc_cost"),
        "NNDR net / collectable": _ratio(
            tax_step, "firm_business_rates", "nndr_net_collectable_england"
        ),
        "NNDR gross / NNDR3 gross": _ratio(
            tax_step, "firm_business_rates", "nndr3_gross_rates_payable"
        ),
        "charitable relief step - ref (£bn)": (
            tax_step["components"]["rates"]["charitable_rate_relief"]
            - tax_ref["components"]["rates"]["charitable_rate_relief"]
        )
        / 1e9,
        "RV step / ref": tax_step["totals"]["firm_rateable_value"]["value"]
        / tax_ref["totals"]["firm_rateable_value"]["value"],
        "VAT step / ref (total and bands) all exactly 1": (
            tax_step["totals"]["firm_vat"]["value"]
            == tax_ref["totals"]["firm_vat"]["value"]
            and tax_step["components"]["vat"]["by_turnover_band"]
            == tax_ref["components"]["vat"]["by_turnover_band"]
        ),
        "bank surcharge": tax_step["components"]["ct"]["bank_surcharge"],
        "RHL relief": tax_step["components"]["rates"][
            "retail_hospitality_leisure_rate_relief"
        ],
        "weights identical": _weight_baselines(s_table) == _weight_baselines(r_table),
        "public factors, ref": {
            v["ons_legal_status"]: v["scale_factor"]
            for v in r_receipt["uk_firm_public_sector"]["sectors"].values()
        },
        "TVD ref": tvds(r_table, t12),
        "TVD step": tvds(s_table, t12),
        "decision 8 rows moved": lc["decision 8 rows moved"],
        "locus rows actually changed": lc["rows differing"],
    }
    # Reported, no range.
    companies = {}
    for name, table in (("ref", r_table), ("step", s_table)):
        tw = table["firm_weight"].to_numpy(np.float64)
        is_co = table["ons_legal_status"].to_numpy() == 1
        companies[name] = (
            pd.Series(tw * is_co)
            .groupby(table["firm_sic_section"].to_numpy())
            .sum()
            .to_dict()
        )
    f["companies by section"] = companies
    f["taxes by section"] = {
        "ref": tax_ref["by_section"],
        "step": tax_step["by_section"],
    }
    f["EA by employee band"] = {
        "ref": {
            k: tax_ref["components"]["ea"][k]
            for k in ("claimants_by_employee_band", "cost_by_employee_band")
        },
        "step": {
            k: tax_step["components"]["ea"][k]
            for k in ("claimants_by_employee_band", "cost_by_employee_band")
        },
    }
    f["levy payers"] = {
        "ref": {
            k: tax_ref["components"]["levy"][k] for k in ("payers", "paybill_of_payers")
        },
        "step": {
            k: tax_step["components"]["levy"][k]
            for k in ("payers", "paybill_of_payers")
        },
    }
    f["BPE reconciliation (receipt)"] = {
        "ref": r_receipt["uk_firm_headcount"].get("bpe_reconciliation"),
        "step": s_receipt["uk_firm_headcount"].get("bpe_reconciliation"),
    }
    mid = {}
    for name, table in (("ref", r_table), ("step", s_table)):
        tw = table["firm_weight"].to_numpy(np.float64)
        te = table["ons_employment"].to_numpy()
        tb = _bands(te, labels)
        tp = np.isin(table["ons_legal_status"].to_numpy(), (1, 2, 3, 4)) & table[
            "in_frame"
        ].to_numpy(bool)
        mid[name] = {b: float((tw * te)[tp & (tb == b)].sum()) for b in labels[1:-1]}
    f["private mid-band employment"] = mid
    # Status x band against Table 12 for every status group (in frame). For
    # statuses 5 and 6 the band is the final (rescaled) headcount's; the
    # record's cells give the draw-time band.
    groups = {"1-4": (1, 2, 3, 4), "5": (5,), "6": (6,), "7": (7,)}
    by_band = {}
    for name, table in (("ref", r_table), ("step", s_table)):
        tw = table["firm_weight"].to_numpy(np.float64)
        tb = _bands(table["ons_employment"].to_numpy(), labels)
        ts = table["ons_legal_status"].to_numpy()
        tf = table["in_frame"].to_numpy(bool)
        by_band[name] = {
            g: {
                b: float(tw[tf & np.isin(ts, codes) & (tb == b)].sum())
                / max(
                    float(
                        t12[
                            t12["legal_status"].isin(codes)
                            & (t12["employment_band"] == b)
                        ]["enterprises"].sum()
                    ),
                    1e-300,
                )
                for b in labels
            }
            for g, codes in groups.items()
        }
    by_band["step, draw-time (record)"] = {
        g: {
            b: sum(
                c["statuses"][str(k)]["after"]
                for c in record["cells"]
                if c["employment_band"] == b
                for k in codes
            )
            / max(
                float(
                    t12[
                        t12["legal_status"].isin(codes) & (t12["employment_band"] == b)
                    ]["enterprises"].sum()
                ),
                1e-300,
            )
            for b in labels
        }
        for g, codes in groups.items()
    }
    f["status x band / Table 12"] = by_band
    # Public bodies apart (section 6, for T4): paybill, employer NIC, levy.
    public = {}
    for name, table in (("ref", r_table), ("step", s_table)):
        tw = table["firm_weight"].to_numpy(np.float64)
        pb = table["firm_is_public_body"].to_numpy(bool)
        doubles = uk_firm_tax_doubles(table)
        public[name] = {
            "paybill": float(
                (tw * table["firm_paybill"].to_numpy(np.float64))[pb].sum()
            ),
            "employer NIC": float(
                (tw * doubles["firm_employer_ni"].astype(np.float64))[pb].sum()
            ),
            "levy": float(
                (tw * doubles["apprenticeship_levy"].astype(np.float64))[pb].sum()
            ),
        }
    public["step / ref"] = {
        k: public["step"][k] / public["ref"][k] if public["ref"][k] else None
        for k in public["ref"]
    }
    f["public bodies"] = public
    return f


def t_lines(seed: int, f: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    drop = f["P_ref"] - f["P_step"]
    out["T1 P_ref - P_step"] = {
        "value": drop,
        "limit": T1_MIN_DROP,
        "margin": drop - T1_MIN_DROP,
        "passes": drop >= T1_MIN_DROP,
    }
    for name, key in (
        ("T2 CT / liabilities", "corporation tax / liabilities"),
        ("T3 EA claimants / HMRC", "EA claimants / HMRC"),
    ):
        v = f[key]
        out[name] = {
            "value": v,
            "limit": (0.98, 1.02),
            "margin": min(v - 0.98, 1.02 - v),
            "passes": 0.98 <= v <= 1.02,
        }
    out["passes"] = all(v["passes"] for k, v in out.items())
    return out


def range_rows(seed: int, f: dict) -> list[dict[str, Any]]:
    rows = []
    for label, rng in RANGES.items():
        value = f[label]
        low2, high2 = _twice(*rng)
        if rng[0] == 0.0:  # "<= c": twice is "<= 2c"
            low2, high2 = 0.0, 2 * rng[1]
        rows.append(
            {
                "seed": seed,
                "figure": label,
                "value": value,
                "range": rng,
                "in_range": rng[0] <= value <= rng[1],
                "outside_twice": not (low2 <= value <= high2),
            }
        )
    return rows


def unexpected_items(seed, f, t, sizes, record) -> list[str]:
    items = []
    for name, line in t.items():
        if name != "passes" and not line["passes"]:
            items.append(f"seed {seed}: {name} fails")
    if f["scoped rows"] != IN_FRAME_ROWS[seed]:
        items.append(
            f"seed {seed}: scoped rows {f['scoped rows']} != {IN_FRAME_ROWS[seed]}"
        )
    if f["cells with M > 0"] != 119:
        items.append(
            f"seed {seed}: {f['cells with M > 0']} cells with M > 0 (119 expected)"
        )
    if abs(f["P_ref"] - P_REF_SEEN[seed]) > 0.05:
        items.append(
            f"seed {seed}: P_ref {f['P_ref']:.1f} differs from {P_REF_SEEN[seed]}"
        )
    # Directions (section 13).
    if f["P_step"] >= f["P_ref"]:
        items.append(f"seed {seed}: private 250+ did not fall")
    s5_ref = sizes["ons_legal_status"]["net weighted by status (in frame)"][5]
    if s5_ref <= 0:
        items.append(f"seed {seed}: status 5 did not rise")
    for code, label in (
        (5, "central government factor"),
        (6, "local government factor"),
    ):
        if f[label] > f["public factors, ref"][code]:
            items.append(f"seed {seed}: the {label} rose")
    if f["largest firm_employees"] >= f["largest firm_employees, ref"]:
        items.append(f"seed {seed}: largest firm_employees at or above ref's")
    emp = f["employees step / ref"]
    if emp > 1 or emp < 0.96:
        items.append(f"seed {seed}: weighted employees step / ref {emp:.4f}")
    for column, entry in sizes.items():
        if entry["rows"] == 0:
            items.append(f"seed {seed}: listed column {column} does not change")
    if abs(f["CT step / ref"] - 1) > 0.01:
        items.append(f"seed {seed}: CT moves {f['CT step / ref'] - 1:+.4f}")
    if abs(f["EA claimants step / ref"] - 1) > 0.01:
        items.append(
            f"seed {seed}: EA claimants move {f['EA claimants step / ref'] - 1:+.4f}"
        )
    if abs(f["RV step / ref"] - 1) > 1e-6:
        items.append(f"seed {seed}: weighted RV moves {f['RV step / ref'] - 1:+.3e}")
    if not 15_000 <= record["weight_relabelled"] <= 50_000:
        items.append(
            f"seed {seed}: relabelled weight {record['weight_relabelled']:,.0f}"
        )
    if not 2_000 <= record["rows_relabelled"] <= 12_000:
        items.append(f"seed {seed}: rows relabelled {record['rows_relabelled']:,}")
    if record["largest_miss_over_row_weight"] > 1.5:
        items.append(
            f"seed {seed}: a miss of {record['largest_miss_over_row_weight']:.3f} W (> 1.5 W)"
        )
    for table in ("Table 13", "Table 15"):
        if f["TVD step"][table] > 2 * f["TVD ref"][table]:
            items.append(f"seed {seed}: {table} TVD more than twice ref's")
    if f["decision 8 rows moved"]:
        items.append(f"seed {seed}: {f['decision 8 rows moved']} decision 8 rows moved")
    if not f["VAT step / ref (total and bands) all exactly 1"]:
        items.append(f"seed {seed}: VAT moved")
    if f["bank surcharge"] != 0 or f["RHL relief"] != 0:
        items.append(f"seed {seed}: bank surcharge or RHL relief not 0")
    if not f["weights identical"]:
        items.append(f"seed {seed}: weight diagnostics differ")
    if f["T6 readiness"]:
        items.append(f"seed {seed}: T6 readiness 'yes' (expected 'no')")
    # Further section 13 directions (pre-build fix, OS32).
    net = sizes["ons_legal_status"]["net weighted by status (in frame)"]
    if net[6] <= 0:
        items.append(f"seed {seed}: status 6 did not rise")
    if net[7] >= 0:
        items.append(f"seed {seed}: status 7 did not fall")
    if f["paybill step / ref"] >= 1:
        items.append(f"seed {seed}: weighted paybill did not fall")
    if f["NIC step / ref"] >= 1:
        items.append(f"seed {seed}: employer NIC did not fall")
    if f["levy step / ref"] >= 1:
        items.append(f"seed {seed}: the levy did not fall")
    for column in (
        "firm_employees_below_secondary_threshold",
        "firm_paybill_below_secondary_threshold",
    ):
        if sizes[column]["weighted"] >= 1:
            items.append(f"seed {seed}: weighted {column} did not fall")
    if f["charitable relief step - ref (£bn)"] >= 0:
        items.append(f"seed {seed}: charitable relief did not fall")
    return items


# --- P11 (after the hand-off) ------------------------------------------------------


def _column_diff(check: Path) -> list[str] | None:
    """The check's own step-against-ref column diff, if the check wrote one."""

    files = sorted(check.glob("*columns_changed*.json"))
    if not files:
        return None
    value = json.loads(files[0].read_text())
    if isinstance(value, dict):
        value = value.get("columns", value.get("changed", list(value)))
    return sorted(str(c) for c in value)


def _official(record: dict, total: str, basis: str) -> float | None:
    for e in record["against_official"].get(total, []):
        if e["basis"] == basis:
            return e["official"]
    return None


def p11(builds: Path, out: dict) -> dict[str, Any]:
    """The doubles against the check, its column diff, and section 6 item 3."""

    results = [
        {
            "seed": s,
            "step": {"receipt": {"uk_firm_tax_totals": out["taxes"][s]["step"]}},
        }
        for s in out["taxes"]
    ]
    doubles = peuk_check(results, builds)
    per_seed: dict[int, dict[str, Any]] = {}
    for seed in out["taxes"]:
        check = builds / f"seed{seed}" / "step" / "check"
        entry: dict[str, Any] = {"doubles": doubles.get(seed)}
        if not check.exists() or "missing" in (doubles.get(seed) or {}):
            entry["missing"] = True
            per_seed[seed] = entry
            continue
        diff = _column_diff(check)
        entry["column diff"] = (
            "by hand (parent): the check wrote no *columns_changed*.json"
            if diff is None
            else {"columns": diff, "unlisted": [c for c in diff if c not in LISTED]}
        )
        baseline = json.loads((check / "results.json").read_text())["baseline"]
        step_record = out["taxes"][seed]["step"]
        same = {}
        for line, total, basis in (
            ("T2 CT / liabilities", "corporation_tax", "hmrc_liabilities_fy"),
            (
                "T3 EA claimants / HMRC",
                "employment_allowance_claimants",
                "hmrc_claimants",
            ),
        ):
            ratio = float(baseline[total]) / _official(step_record, total, basis)
            same[line] = {
                "check ratio": ratio,
                "check passes": 0.98 <= ratio <= 1.02,
                "tool passes": out["T"][seed][line]["passes"],
            }
        entry["section 6 item 3"] = same
        entry["holds"] = (
            bool(doubles[seed]["holds"])
            and (diff is None or not entry["column diff"]["unlisted"])
            and all(v["check passes"] == v["tool passes"] for v in same.values())
        )
        entry["column diff by hand"] = diff is None
        per_seed[seed] = entry
    return per_seed


# --- output -------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): _jsonable(v) for k, v in value.items() if not str(k).startswith("_")
        }
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return _jsonable(value.reset_index().to_dict(orient="records"))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _f(x: Any) -> str:
    if isinstance(x, bool) or x is None:
        return str(x)
    if isinstance(x, float | np.floating):
        x = float(x)
        if not math.isfinite(x):
            return str(x)
        if x == 0:
            return "0"
        if abs(x) < 0.01:
            return f"{x:.3e}"
        return f"{x:,.4f}" if abs(x) < 1000 else f"{x:,.0f}"
    if isinstance(x, int | np.integer):
        return f"{int(x):,}"
    return str(x)


def render(out: dict) -> str:
    lines = ["# UK firm tier 2 step T3: legal status x size counts", ""]
    lines += [
        f"- commit: {out.get('commit')}",
        f"- status: **{out.get('status')}**",
        "",
    ]
    lines += ["## Conditions", "", f"- R7: {out['R7']['holds']}"]
    if not out["R7"]["holds"]:
        lines.append(f"  - {json.dumps(_jsonable(out['R7']))}")
    for stop in out.get("stops", []):
        lines.append(f"- stop: {stop}")
    for seed, p in out.get("P", {}).items():
        for name, v in p.items():
            mark = v["holds"]
            lines.append(f"- seed {seed} {name}: {mark}")
            if not mark:
                lines.append(
                    f"  - {json.dumps(_jsonable(v.get('detail')), default=str)[:4000]}"
                )
    if "P11" in out:
        lines += ["", "## P11 (policyengine-uk check)", ""]
        lines.append(
            f"```\n{json.dumps(_jsonable(out['P11']), indent=1, default=str)[:6000]}\n```"
        )
    if "T" not in out:
        return "\n".join(lines) + "\n"

    lines += ["", "## Class T", "", "| seed | line | value | limit | margin | passes |"]
    lines.append("|---|---|---|---|---|---|")
    for seed, t in out["T"].items():
        for name, v in t.items():
            if name == "passes":
                continue
            lines.append(
                f"| {seed} | {name} | {_f(v['value'])} | {v['limit']} | {_f(v['margin'])} | {v['passes']} |"
            )
    lines += ["", "## The relabel (record)", ""]
    for seed, rec in out["records"].items():
        n = rec["national"]
        lines.append(
            f"- seed {seed}: rows relabelled {rec['rows_relabelled']:,}, weight "
            f"{rec['weight_relabelled']:,.1f}, largest miss / W "
            f"{rec['largest_miss_over_row_weight']:.4f}; private 250+ before "
            f"{n['private_top_band_before']:,.1f}, target {n['private_top_band_target']:,.1f}, "
            f"after {n['private_top_band_after']:,.1f}; between-group residual "
            f"{n['between_group_residual']:.4f}"
        )
        lines.append(f"  - from -> to: {json.dumps(_jsonable(out['matrices'][seed]))}")
    lines += ["", "## Section 7: listed columns", ""]
    lines += [
        "| seed | figure | value | range | in range | outside twice |",
        "|---|---|---|---|---|---|",
    ]
    for r in out["sizes"]:
        lines.append(
            f"| {r['seed']} | {r['figure']} | {_f(r['value'])} | {r['range']} | {r['in_range']} | {r['outside_twice']} |"
        )
    lines += ["", "## Section 9: ranges", ""]
    lines += [
        "| seed | figure | value | range | in range | outside twice |",
        "|---|---|---|---|---|---|",
    ]
    for r in out["ranges"]:
        lines.append(
            f"| {r['seed']} | {r['figure']} | {_f(r['value'])} | {r['range']} | {r['in_range']} | {r['outside_twice']} |"
        )
    lines += ["", "## Other figures", ""]
    skip = set(RANGES) | {
        "companies by section",
        "taxes by section",
        "EA by employee band",
        "levy payers",
        "BPE reconciliation (receipt)",
        "private mid-band employment",
        "locus rows actually changed",
    }
    for seed, f in out["figures"].items():
        for k, v in f.items():
            if k in skip:
                continue
            lines.append(
                f"- seed {seed}: {k}: {_f(v) if not isinstance(v, dict) else json.dumps(_jsonable(v), default=str)}"
            )
    lines += ["", "## Tax totals (step against ref and T2)", ""]
    lines += ["| seed | total | ref | step | step / ref |", "|---|---|---|---|---|"]
    for seed, taxes in out["taxes"].items():
        for key, entry in taxes["step"]["totals"].items():
            r = taxes["ref"]["totals"][key]["value"]
            s = entry["value"]
            ratio = s / r if (r not in (None, 0) and s is not None) else None
            lines.append(f"| {seed} | {key} | {_f(r)} | {_f(s)} | {_f(ratio)} |")
    lines += ["", "## T6 readiness", ""]
    for seed, f in out["figures"].items():
        lines.append(
            f"- seed {seed}: P_step / 8,365 = {f['P_step / Table 12 8,365']:.4f}: "
            f"{'yes' if f['T6 readiness'] else 'no'}"
        )
    lines += ["", "## Surprises (outside range)", ""]
    for r in out["sizes"] + out["ranges"]:
        if not r["in_range"]:
            lines.append(
                f"- seed {r['seed']}: {r['figure']} = {_f(r['value'])} (range {r['range']})"
            )
    lines += ["", "## Unexpected", ""]
    lines += [f"- {u}" for u in out["unexpected"]] or ["- none"]
    lines += ["", "## Builds", ""]
    for k, v in out.get("provenance", {}).get("builds", {}).items():
        lines.append(f"- {k}: {v.get('seconds')} s, sha256 {v.get('sha256')}")
    return "\n".join(lines) + "\n"


def _write(out_dir: Path, out: dict) -> str:
    report = render(out)
    (out_dir / "legal_status_counts_report.md").write_text(report)
    (out_dir / "legal_status_counts_results.json").write_text(
        json.dumps(_jsonable(out), indent=2, default=str) + "\n"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--builds", type=Path, required=True)
    parser.add_argument("--t2-ref", type=Path, required=True)
    parser.add_argument("--t2-records", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--peuk-check", action="store_true")
    args = parser.parse_args(argv)
    out_dir = args.out or args.builds / "report"
    out_dir.mkdir(parents=True, exist_ok=True)

    clean, dirty, commit = clean_tree()
    if not clean:
        print(
            f"refused: uncommitted changes under packages/ or tools/:\n{dirty}",
            file=sys.stderr,
        )
        return 2
    out: dict[str, Any] = {"commit": commit, "R7": r7(), "P": {}, "stops": []}
    print(f"commit {commit}", file=sys.stderr)
    if not out["R7"]["holds"]:
        out["status"] = "R7 fails"
        print(_write(out_dir, out))
        return 2

    provenance_path = args.builds / "report" / "provenance.json"
    if args.report_only:
        if not provenance_path.exists():
            print("refused: no provenance.json", file=sys.stderr)
            return 2
        provenance = json.loads(provenance_path.read_text())
    else:
        made = make_builds(args.builds, args.seeds, commit)
        provenance = made["provenance"]
        out["stops"] += made["stops"]
    out["provenance"] = provenance

    t12 = _table12()
    t2 = json.loads(args.t2_records.read_text())
    tables: dict[int, dict[str, Any]] = {}

    def stop(message: str) -> int:
        out["stops"].append(message)
        out["status"] = "not run: an R or P condition fails or a stop fired"
        out["exit"] = 2
        print(_write(out_dir, out))
        return 2

    # P1-P4 and P6 on every seed before anything else is computed on step.
    for seed in args.seeds:
        p: dict[str, Any] = {}
        out["P"][seed] = p
        try:
            r_table, r_receipt, r_sha = load(args.builds / f"seed{seed}" / "ref")
            s_table, s_receipt, s_sha = load(args.builds / f"seed{seed}" / "step")
        except FileNotFoundError as error:
            return stop(f"seed {seed}: missing build: {error}")
        for name, sha in (("ref", r_sha), ("step", s_sha)):
            known = provenance["builds"].get(f"{seed}/{name}", {}).get("sha256")
            if known != sha:
                out["stops"].append(
                    f"seed {seed} {name}: sha256 not in provenance.json"
                )
        p["P1"] = {"holds": r_sha == REF_SHA256[seed], "detail": r_sha}
        if not p["P1"]["holds"]:  # F3: equal by column?
            t2_table = pd.read_parquet(args.t2_ref / f"seed{seed}" / "uk_firms.parquet")
            p["P1"]["detail"] = {
                "sha256": r_sha,
                "F3: every column equal to T2's ref": bool(
                    list(t2_table.columns) == list(r_table.columns)
                    and all(t2_table[c].equals(r_table[c]) for c in r_table.columns)
                ),
            }
        base = _weight_baselines(r_table)
        p["P2"] = {
            "holds": base["rows"] == CELL_A[seed]["rows"]
            and all(
                _rel(base[k], v) <= TOL for k, v in CELL_A[seed].items() if k != "rows"
            ),
            "detail": {k: base[k] for k in CELL_A[seed]},
        }
        p["P3"] = p3(r_table, s_table, r_receipt, s_receipt)
        p["P4"] = p4(r_table, s_table)
        if not p["P3"]["holds"]:
            return stop(f"seed {seed}: S2 (P3)")
        if not p["P4"]["holds"]:
            return stop(f"seed {seed}: S3 (P4)")
        lc = loci(r_table, s_table)
        p["P6"] = {
            "holds": lc["holds"],
            "detail": {
                "rows outside the locus": {k: v for k, v in lc["outside"].items() if v},
                "unweighted change on those rows": lc["outside unweighted change"],
            },
        }
        if not lc["holds"]:
            return stop(f"seed {seed}: S4 (P6)")
        tables[seed] = {
            "ref": (r_table, r_receipt),
            "step": (s_table, s_receipt),
            "loci": lc,
        }

    # P5, P7-P10.
    loaded: dict[int, dict[str, Any]] = {}
    for seed, run in tables.items():
        p = out["P"][seed]
        (r_table, r_receipt), (s_table, s_receipt) = run["ref"], run["step"]
        if KEY not in s_receipt:
            p["P5"] = {"holds": False, "detail": "no record on step"}
            continue
        record = s_receipt[KEY]
        p5_out = p5(r_table, s_table, record, run["loci"])
        matrix = p5_out.pop("matrix")
        p["P5"] = p5_out
        p["P7"] = p7(r_table, s_table, record, t12)
        p["P8"] = p8(s_table, s_receipt)
        p["P9"] = p9(r_receipt, s_receipt)
        tax_ref = tax_record(r_table)
        p["P10"] = p10(tax_ref, t2[str(seed)]["uk_firm_tax_totals"])
        loaded[seed] = {**run, "tax_ref": tax_ref, "record": record, "matrix": matrix}

    all_hold = (
        not out["stops"]
        and len(loaded) == len(args.seeds)
        and all(v["holds"] for p in out["P"].values() for v in p.values())
    )
    if not all_hold:
        out["status"] = "not run: an R or P condition fails or a stop fired"
        out["exit"] = 2
        print(_write(out_dir, out))
        return 2

    out["figures"], out["T"], out["ranges"], out["sizes"], out["unexpected"] = (
        {},
        {},
        [],
        [],
        [],
    )
    out["records"], out["taxes"], out["matrices"], out["column sizes"] = {}, {}, {}, {}
    for seed, run in loaded.items():
        s_table, _ = run["step"]
        tax_step = tax_record(s_table)
        f = seed_figures(
            seed,
            run["ref"],
            run["step"],
            run["tax_ref"],
            tax_step,
            run["record"],
            t12,
            run["loci"],
        )
        sizes = column_sizes(run["ref"][0], s_table, run["loci"])
        t = t_lines(seed, f)
        out["figures"][seed] = f
        out["T"][seed] = t
        out["column sizes"][seed] = sizes
        srows = size_rows(seed, sizes)
        rrows = range_rows(seed, f)
        out["sizes"] += srows
        out["ranges"] += rrows
        out["records"][seed] = run["record"]
        out["matrices"][seed] = run["matrix"]
        out["taxes"][seed] = {"ref": run["tax_ref"], "step": tax_step}
        out["unexpected"] += unexpected_items(seed, f, t, sizes, run["record"])
        out["unexpected"] += [
            f"seed {seed}: {r['figure']} = {_f(r['value'])} outside twice {r['range']}"
            for r in srows + rrows
            if r["outside_twice"]
        ]
    passes = {seed: t["passes"] for seed, t in out["T"].items()}
    if len(set(passes.values())) > 1:
        out["unexpected"].append(f"seeds disagree on the pass line: {passes}")
    passed = all(passes.values())
    out["status"] = "T3 passes, P11 pending" if passed else "T3 fails a class T line"
    out["exit"] = 0 if passed else 3

    if args.peuk_check:
        out["P11"] = p11(args.builds, out)
        entries = out["P11"].values()
        if any(e.get("missing") for e in entries):
            out["status"] = (
                "T3 judged on the doubles; not verified by policyengine-uk on step "
                f"(F2); class T: {'passes' if passed else 'fails'}"
            )
        elif not all(e["holds"] for e in entries):
            out["status"] = "P11 fails"
            out["exit"] = 2
        elif passed:
            by_hand = any(e["column diff by hand"] for e in entries)
            out["status"] = "T3 passes" + (
                " (P11 column diff by hand, parent)" if by_hand else ""
            )
        else:
            out["status"] = "T3 fails a class T line (P11 holds)"

    print(_write(out_dir, out))
    return out["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
