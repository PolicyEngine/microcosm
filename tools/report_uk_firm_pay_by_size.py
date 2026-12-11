#!/usr/bin/env python3
"""Fit report for UK firm tier 2 step T5: pay level by employer size (pre-registered).

Follows the T5 pre-registration (notes folder,
``tier2-T5-pay-by-size-preregistration.md``; Opus, standing in for Fable;
OS90-OS99). Two modes.

``--expect`` (stage 0, section 7) never builds. Per seed it reads T4a's kept
``step`` build (pinned by sha256), first reproduces the paybill, the size
band, the below-threshold paybill and the Employment Allowance take-up draw
on the unmodified table (stop S5 if any fails), then applies the T5 rule
exactly (``uk_firm_pay_by_size_factors``), re-caps the below-threshold
paybill, re-runs the take-up draw, and seals every figure: the record, the
per-row values (a pinned parquet beside ``expected.json``), the tax doubles
and totals, the T lines, the memos M1-M4 and the sealed directions. It prints
``expected.json``'s sha256 and UTC time and copies it into the notes folder.
Exit 0: written, T1-T3 hold; 3: written, a T line fails; 2: a stop or error.

The build mode builds, per seed (42, 43, 44), ``ref`` (T4a's ``step``
recipe) and ``step`` (plus ``pay_by_size_dir``), keeps both, then checks, in
order: R7; P1 (``ref`` equals T4a's ``step`` byte for byte, or F3); P2-P4
before anything else on ``step`` (P3 is the catch-all; P4 includes "no U row
differs"); P5 (ties to stage 0); P6-P10; then the class T lines, section 9's
table, section 11's ranges, the tax totals beside T4a's ``step``, the public
Q artefacts block (OS77), surprises and unexpected items. ``--peuk-check``
(after the policyengine-uk hand-off) evaluates P11.

Records are read by key; no figure is formed by subtracting one record field
from another. Both modes refuse to run with uncommitted changes under
``packages/`` or ``tools/``. The build mode refuses to build without
``expected.json`` and requires its time to precede the first build's start;
it writes ``<builds>/report/provenance.json``; ``--report-only`` refuses a
build whose sha256 is not there.

Exit codes: 0, every R and P condition holds and T5 passes; 2, an R or P
condition fails, a stop fired, or any exception (one ``stop (error)`` line);
3, the conditions hold and a class T line fails. Never 1.

Usage::

    uv run python tools/report_uk_firm_pay_by_size.py --expect \\
        --t4a-builds /Users/vahid/firm-engine-plan/work/builds/T4a \\
        --out /Users/vahid/firm-engine-plan/work/builds/T5/report
    uv run python tools/report_uk_firm_pay_by_size.py \\
        --builds /Users/vahid/firm-engine-plan/work/builds/T5 \\
        --t4a-results <notes>/tier2-T4a-tool-results-peuk.json \\
        [--seeds 42 43 44] [--report-only] [--peuk-check]
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime import firm_public_sector_coverage as coverage
from microcosm.build.uk_runtime.firm_build import (
    UK_FIRM_SECONDARY_THRESHOLD_GBP,
    build_uk_firm_dataset,
)
from microcosm.build.uk_runtime.firm_employment_allowance_takeup import (
    UK_FIRM_EA_TAKEUP_METHOD,
    UK_FIRM_EA_TAKEUP_STATUS,
    assign_uk_firm_employment_allowance_takeup,
    read_uk_firm_employment_allowance_takeup,
    uk_firm_employment_allowance_takeup_held_out,
)
from microcosm.build.uk_runtime.firm_headcount import uk_firm_employee_size_bands
from microcosm.build.uk_runtime.firm_pay_by_size import (
    UK_FIRM_PAY_BY_SIZE_ASHE_BANDS,
    UK_FIRM_PAY_BY_SIZE_BAND_MAP,
    UK_FIRM_PAY_BY_SIZE_FILE,
    UK_FIRM_PAY_BY_SIZE_POST_HOC,
    UK_FIRM_PAY_BY_SIZE_PUBLIC_STATUSES,
    UK_FIRM_PAY_BY_SIZE_WINDOW,
    UKFirmPayBySizeSource,
    read_uk_firm_pay_by_size_source,
    uk_firm_pay_by_size_factors,
    uk_firm_pay_by_size_groups,
    uk_firm_pay_by_size_reports,
)
from microcosm.build.uk_runtime.firm_pay_distribution import (
    read_uk_firm_pay_distribution_source,
    uk_firm_pay_below_threshold_by_section,
)
from microcosm.build.uk_runtime.firm_paybill import (
    assign_uk_firm_paybill,
    read_uk_firm_paybill_source,
)
from microcosm.build.uk_runtime.firm_public_sector import (
    read_uk_firm_public_sector_source,
)
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles
from microcosm.build.uk_runtime.firm_tax_totals import (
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

KEY = "uk_firm_pay_by_size"
TAKEUP = "uk_firm_employment_allowance_takeup"
BASE_COMMIT = "a2bee2f09"
SEEDS = (42, 43, 44)
U_STATUSES = UK_FIRM_PAY_BY_SIZE_PUBLIC_STATUSES
PUBLIC_BODY_STATUSES = (4, 5, 6)
TOL = 1e-9
TIGHT = 1e-12
HMRC_CLAIMANTS = 1_223_000.0
T3_CLAIMANTS_RANGE = (0.98, 1.02)
T3_BAND_LIMIT = 0.02
T3_BANDS = ("1-9", "10-49")
POOLED_BAND = "50+"
NIC_BEFORE_UNEXPECTED = 1e-6
LEVY_RATE = 0.005

FIXTURES = REPOSITORY_ROOT / "packages/microcosm-build/tests/fixtures/uk"
PAY_BY_SIZE_DIR = FIXTURES / "firm_pay_by_size_2015"
INDUSTRY_DIR = FIXTURES / "firm_public_sector_industry_2025"
PAYBILL_DIR = REFERENCE_DIRS["paybill_dir"]
PAY_DISTRIBUTION_DIR = REFERENCE_DIRS["pay_distribution_dir"]
TAKEUP_DIR = REFERENCE_DIRS["employment_allowance_takeup_dir"]
PUBLIC_DIR = REFERENCE_DIRS["public_sector_dir"]
#: N8: ``top_band_table``'s inputs, as T4a's tool reads them.
TABLE12 = FIXTURES / "firm_attributes_2025" / "ons_legal_status_employment.csv"
NOTES = Path(
    "/Users/vahid/Library/Application Support/Claude/side-session-notes/"
    "local_4e538c0e-d69f-46ad-b7ff-c0da069d1f20"
)
T4A_BUILDS = Path("/Users/vahid/firm-engine-plan/work/builds/T4a")

# Section 3: the workbook the fixture must name (P10).
WORKBOOK_SHA256 = "45f2b05e7623971bbd264f5336123248ee6bbdd13fc3bbd784702d7f54247541"
WORKBOOK_BYTES = 78_336

# Section 6: the allowed-change list, and what may not change (R7).
SRC = "packages/microcosm-build/src/microcosm/build"
FIXTURE = "packages/microcosm-build/tests/fixtures/uk/firm_pay_by_size_2015"
NEW_TEST = "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_pay_by_size.py"
ALLOWED_CHANGES = (
    f"{SRC}/uk_runtime/firm_pay_by_size.py",
    NEW_TEST,
    f"{FIXTURE}/{UK_FIRM_PAY_BY_SIZE_FILE}",
    f"{FIXTURE}/{UK_FIRM_PAY_BY_SIZE_FILE}.provenance.json",
    "tools/extract_uk_firm_ashe_size_table.py",
    "tools/report_uk_firm_pay_by_size.py",
    "changelog.d/1705-uk-firm-pay-by-size.added.md",
    f"{SRC}/uk_runtime/firm_build.py",
    "tools/build_uk_firms.py",
    "docs/firm-support-plan.md",
)
MUST_NOT_CHANGE = (
    *(
        f"{SRC}/uk_runtime/{name}.py"
        for name in (
            "firm_paybill",
            "firm_pay_distribution",
            "firm_headcount",
            "firm_employment_allowance",
            "firm_employment_allowance_takeup",
            "firm_public_sector",
            "firm_public_headcount_by_industry",
            "firm_public_sector_coverage",
            "firm_legal_status_counts",
            "firm_profit",
            "firm_rd_tax_credits",
            "firm_rateable_value",
            "firm_table",
            "firm_tax_doubles",
            "firm_tax_totals",
            "firm_attributes",
            "firm_generation",
        )
    ),
    f"{SRC}/stochastic_assignment.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
)

# Sections 7 and 8: T4a's step build (= T5's ref, P1), its check files, and
# the notes input.
T4A_STEP_PARQUET = {
    42: "8addfe468b87240e135519e2546ae15ccf76732ea6cb2f6b8ad8df591ac1f3b8",
    43: "4c5a1fee254c9b89b5d37c0d1b36f7859b85b07683879ea0c1647a9379b1848e",
    44: "0d324ef69a0b5cab5e2901558d6213e4d47b60816805c41ad30f534c0b116658",
}
T4A_STEP_RECEIPT = {
    42: "afbde05d052dbf41cc5b543c3fe831fdc6e46b696e661d8c814d44d6c8fde8ac",
    43: "9ac374c8dcb54777db1729a6b982a0f2235f6c38e3a69e9da549d885d0b1d85b",
    44: "63bfa95bfc1de4657555e3ee924b00f69e51664c8e0d2e01e1d539fd24cb38f6",
}
T4A_STEP_CHECK = {  # public_split.json, baseline_by_section.csv
    42: (
        "5040672d7ea6e38e27aca2640bf2e44ab6503d8d5ebcd91b1a1aa537f1714630",
        "a9758914921a72d9aa2d2fb89571d34d6f790c53fc2a69ed41eb7710b11e3ff2",
    ),
    43: (
        "2ada25024316c09f8ac85b930df20acfa841dfe9222bc6c4218d0a9d1202764c",
        "3e10c021369745bc693e2624001debef1ba0343ff6f9591ba389fa312cbdbe5c",
    ),
    44: (
        "a72324ef5f869520c0e2f30bcb0fa1ce45cca3595af0fdced8bdd969cdbb5984",
        "908061e2435a1fa7ee0de00a3f13508066163e8e64e558976e831bf4124c495d",
    ),
}
T4A_RESULTS_SHA256 = "e905e0d6aef6036b95fe32673b6141f835a2df1560dc6c87b4bf68169c474ec1"

# Section 9: the 38 identical and 4 listed columns.
IDENTICAL_COLUMNS = (
    # Before the solve (11).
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
    # Status-independent post-solve (12).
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
    # Status, headcount and their derivatives (9).
    "ons_legal_status",
    "firm_legal_form",
    "firm_is_public_body",
    "firm_is_charity",
    "firm_is_public_sector",
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_is_sme",
    # Read from code (6).
    "firm_employees_below_secondary_threshold",
    "firm_employment_allowance_rule_claims",
    "firm_is_single_director_company",
    "firm_taxable_trading_profit",
    "firm_qualifying_rd_expenditure",
    "firm_rateable_value",
)
PAYBILL = "firm_paybill"
MEAN_PAY = "firm_mean_pay"
BELOW_PAY = "firm_paybill_below_secondary_threshold"
BELOW_COUNT = "firm_employees_below_secondary_threshold"
CLAIMS = "firm_claims_employment_allowance"
RULE_CLAIMS = "firm_employment_allowance_rule_claims"
LISTED_COLUMNS = (PAYBILL, MEAN_PAY, BELOW_PAY, CLAIMS)
MUST_CHANGE = (PAYBILL, MEAN_PAY)

# Section 9: receipt keys that may differ (step against ref).
RECEIPT_MAY_DIFFER = (
    "output",
    "uk_firm_paybill_in_frame",
    "uk_firm_pay_distribution",
    "uk_firm_headcount",
    "uk_firm_paybill_anchor",
    TAKEUP,
    "config",
    "inputs",
    KEY,
    # PA4 (pending the pre-build review): the EA receipt's weighted sum of
    # ``firm_claims_employment_allowance``, a listed column, may differ; it
    # must equal fsum(w x claims) on ``step``. Every other sub-key identical.
    "uk_firm_employment_allowance",
)
EA_RECEIPT = "uk_firm_employment_allowance"
EA_SUMMED = ("weighted_firms_where_true", "firm_claims_employment_allowance")
OUTPUT_MAY_DIFFER = ("sha256", "weighted_paybill_gbp")
TAKEUP_BAND_MAY_DIFFER = (
    "eligible_rows",
    "weighted_eligible",
    "propensity",
    "weighted_claimants",
    "cap_shortfall",
    "capped",
)
TAKEUP_MAY_DIFFER = (
    "bands",
    "weighted_claimants",
    "weighted_eligible",
    "rule_claimants_ineligible_weighted",
    "rule_claimants_ineligible_weighted_total",
    "held_out",
)
#: PA5 / OS104 (B5): of ``rule_claimants_ineligible_weighted`` only the £100k
#: proxy entry reads pay; every other sub-key must be identical.
TAKEUP_INELIGIBLE_MAY_DIFFER = ("proxy_nic_over_limit",)
#: B6: the doubles' outputs that read paybill, the below-threshold paybill or
#: claims (``firm_tax_doubles._labour``); every other output must be identical
#: row by row, which covers CT, VAT, business rates and their reliefs.
DOUBLES_MAY_DIFFER = (
    "firm_paybill_after_minimum_wage",
    "firm_class_1_earnings_above_secondary_threshold",
    "firm_employer_ni_before_allowance",
    "firm_prior_year_secondary_class_1_liabilities",
    "employment_allowance_eligible",
    "employment_allowance",
    "firm_employer_ni",
    "apprenticeship_levy",
)
SOLVE_SECTIONS = ("calibration", "target_diagnostics", "validation", "validation_basis")

# Section 11 ranges ("†": fixture-dependent, deliberately wide).
INF = math.inf
FIGURE_RANGES: dict[str, tuple[float, float]] = {
    "phi min over K (†)": (0.5, 2.0),
    "phi max over K (†)": (0.5, 2.0),
    "k_g min (†)": (0.5, 2.0),
    "k_g max (†)": (0.5, 2.0),
    "largest group residual (relative)": (-INF, 1e-12),
    "|total paybill step / ref - 1|": (-INF, 1e-12),
    "|guard step / ref - 1|": (-INF, 1e-12),
    "|NIC before EA step / ref - 1|": (-INF, 1e-6),
    "EA cost step - ref (£) (†)": (-0.40e9, 0.05e9),
    "EA mean per claimant step - ref (£) (†)": (-400.0, 10.0),
    "ea.claimants / HMRC": T3_CLAIMANTS_RANGE,
    "50+ weighted claimants": (0.0, 7_000.0),
    "levy (non-U) step - ref (£) (†)": (-0.30e9, 0.30e9),
    "below-threshold paybill step / ref": (0.999, 1.001),
    "fixture E4 worst window range": (-INF, 0.04),
    "fixture E5 worst path range": (-INF, 0.08),
}
UNEXPECTED_FACTOR = (0.25, 4.0)
E7_UNEXPECTED = 0.04
FLOOR_NIC_UNEXPECTED = 0.01e9


def _rel(a: float, b: float) -> float:
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b), 1.0)


def _twice(low: float, high: float) -> tuple[float, float]:
    if low == -INF:
        return -INF, 2 * high if high > 0 else high
    centre, half = (low + high) / 2, (high - low) / 2
    return centre - 2 * half, centre + 2 * half


def _range_row(seed: int, figure: str, value: float | None, rng) -> dict[str, Any]:
    if value is None or not math.isfinite(value):
        return {
            "seed": seed,
            "figure": figure,
            "value": value,
            "range": rng,
            "in_range": False,
            "outside_twice": True,
        }
    low2, high2 = _twice(*rng)
    return {
        "seed": seed,
        "figure": figure,
        "value": float(value),
        "range": rng,
        "in_range": rng[0] <= value <= rng[1],
        "outside_twice": not (low2 <= value <= high2),
    }


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
    ).stdout


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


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


# --- R7 and the commit ----------------------------------------------------------------


def r7() -> dict[str, Any]:
    changed = sorted(
        set(git("diff", "--name-only", BASE_COMMIT).split())
        | set(git("diff", "--name-only", "--cached", BASE_COMMIT).split())
    )
    outside = [p for p in changed if p not in ALLOWED_CHANGES]
    forbidden = [p for p in changed if p in MUST_NOT_CHANGE]
    tests = [
        p
        for p in changed
        if p.startswith("packages/microcosm-build/tests/")
        and p != NEW_TEST
        and not p.startswith(FIXTURE + "/")
    ]
    ci = [p for p in changed if p.startswith(".github")]
    return {
        "holds": not outside and not forbidden and not ci and not tests,
        "changed": changed,
        "outside_allowed": outside,
        "must_not_change_touched": forbidden,
        "existing tests or fixtures touched": tests,
        "ci": ci,
    }


def clean_tree() -> tuple[bool, str, str]:
    dirty = git("status", "--porcelain", "--", "packages", "tools").strip()
    commit = git("rev-parse", "HEAD").strip()
    return not dirty, dirty, commit


# --- sources --------------------------------------------------------------------------


def _dir_sha(folder: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()}


def read_sources(pay_by_size_dir: Path, post_hoc: bool = False) -> dict[str, Any]:
    """The T5 fixture (stop S2/S3 from the reader), paybill, pay distribution
    and take-up sources, each pinned at run time."""

    csv = pay_by_size_dir / UK_FIRM_PAY_BY_SIZE_FILE
    if not csv.is_file():
        raise FileNotFoundError(
            f"S2: no T5 fixture at {csv} (the extraction runs after the pre-build "
            "review, section 13)"
        )
    return {
        "pay_by_size": read_uk_firm_pay_by_size_source(
            pay_by_size_dir, post_hoc_t5ph=post_hoc
        ),
        "paybill": read_uk_firm_paybill_source(PAYBILL_DIR),
        "pay_distribution": read_uk_firm_pay_distribution_source(PAY_DISTRIBUTION_DIR),
        "takeup": read_uk_firm_employment_allowance_takeup(TAKEUP_DIR),
        "sha256": {
            "pay by size dir": _dir_sha(pay_by_size_dir),
            "paybill dir": _dir_sha(PAYBILL_DIR),
            "pay distribution dir": _dir_sha(PAY_DISTRIBUTION_DIR),
            "take-up dir": _dir_sha(TAKEUP_DIR),
        },
    }


def p10(pay_by_size_dir: Path, source: UKFirmPayBySizeSource) -> dict[str, Any]:
    """The fixture names the workbook; its CSV equals its provenance; E1-E4."""

    path = pay_by_size_dir / f"{UK_FIRM_PAY_BY_SIZE_FILE}.provenance.json"
    if not path.is_file():
        return {"holds": False, "detail": "no provenance file"}
    prov = json.loads(path.read_text())
    detail: dict[str, Any] = {
        "names the workbook sha256": prov.get("source", {}).get("sha256")
        == WORKBOOK_SHA256,
        "names the workbook size": prov.get("source", {}).get("bytes")
        == WORKBOOK_BYTES,
        "CSV sha256 equals the provenance's": prov.get("files", {})
        .get(UK_FIRM_PAY_BY_SIZE_FILE, {})
        .get("sha256")
        == source.sha256,
    }
    bad: list[str] = []
    _compare_records(
        _jsonable(dict(source.checks)), prov.get("checks", {}), "checks", bad
    )
    detail["E1-E4 recomputed equal the provenance's"] = bad[:20] or True
    holds = all(v is True for v in detail.values())
    return {"holds": holds, "detail": detail}


# --- the rule on a table (stage 0 and the memos) ---------------------------------------


def _status(table: pd.DataFrame) -> np.ndarray:
    return table["ons_legal_status"].to_numpy().astype(np.int64)


def u_mask(table: pd.DataFrame) -> np.ndarray:
    return np.isin(_status(table), U_STATUSES)


def k_mask(table: pd.DataFrame) -> np.ndarray:
    return (~u_mask(table)) & (table["firm_employees"].to_numpy() >= 1)


def ashe_bands(table: pd.DataFrame) -> np.ndarray:
    """Each row's ASHE band from ``firm_employee_size_band`` ("" for band 0)."""

    return np.array(
        [
            UK_FIRM_PAY_BY_SIZE_BAND_MAP.get(b, "")
            for b in table["firm_employee_size_band"].astype(str)
        ],
        dtype=object,
    )


def _below_uncapped(table: pd.DataFrame, pay_distribution) -> np.ndarray:
    by_section = uk_firm_pay_below_threshold_by_section(
        pay_distribution, threshold_gbp=UK_FIRM_SECONDARY_THRESHOLD_GBP
    ).set_index("sic_section")
    mean = (
        by_section["mean_pay_at_or_below_gbp"]
        .reindex(table["firm_sic_section"].astype(str))
        .to_numpy(np.float64)
    )
    return table[BELOW_COUNT].to_numpy() * mean


def _mean_pay(paybill: np.ndarray, employees: np.ndarray) -> np.ndarray:
    out = np.zeros(len(paybill), dtype=np.float64)
    has = employees > 0
    out[has] = paybill[has] / employees[has]
    return out


def takeup_draw(
    table: pd.DataFrame, sources: dict[str, Any], seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """The build's take-up draw re-run on a written table (claims from rule)."""

    rule = table.assign(**{CLAIMS: table[RULE_CLAIMS].to_numpy(bool)})
    drawn, diagnostics = assign_uk_firm_employment_allowance_takeup(
        rule, sources["takeup"], seed=seed
    )
    claims = drawn[CLAIMS].to_numpy(bool)
    record = {
        "status": UK_FIRM_EA_TAKEUP_STATUS,
        "method": UK_FIRM_EA_TAKEUP_METHOD,
        **diagnostics,
        "held_out": uk_firm_employment_allowance_takeup_held_out(
            drawn, claims, sources["takeup"]
        ),
    }
    return claims, record


def reproduce(
    table: pd.DataFrame, receipt: dict, sources: dict[str, Any]
) -> dict[str, Any]:
    """Section 7 step 2 on the unmodified table; each failure is stop S5."""

    out: dict[str, Any] = {}
    pay = table[PAYBILL].to_numpy(np.float64)
    again = assign_uk_firm_paybill(table, sources["paybill"])
    worst = float(
        np.max(np.abs(again - pay) / np.maximum(np.abs(pay), 1e-300)) if len(pay) else 0
    )
    out["(a) paybill reproduced (max relative)"] = worst
    out["(a) holds"] = worst <= TIGHT
    bands = np.asarray(uk_firm_employee_size_bands(table["firm_employees"].to_numpy()))
    out["(b) size band reproduced"] = bool(
        np.array_equal(
            bands.astype(str), table["firm_employee_size_band"].astype(str).to_numpy()
        )
    )
    below = np.minimum(_below_uncapped(table, sources["pay_distribution"]), pay)
    have = table[BELOW_PAY].to_numpy(np.float64)
    worst = float(
        np.max(np.abs(below - have) / np.maximum(np.abs(have), 1.0)) if len(have) else 0
    )
    out["(c) below-threshold paybill reproduced (max relative)"] = worst
    out["(c) holds"] = worst <= TIGHT
    claims, record = takeup_draw(table, sources, int(receipt["seed"]))
    out["(d) claims reproduced"] = bool(
        np.array_equal(claims, table[CLAIMS].to_numpy(bool))
    )
    bad: list[str] = []
    _compare_records(
        _jsonable(record), _jsonable(receipt[TAKEUP]), TAKEUP, bad, exact_ints=True
    )
    out["(d) take-up record reproduced"] = bad[:20] or True
    out["holds"] = (
        out["(a) holds"]
        and out["(b) size band reproduced"]
        and out["(c) holds"]
        and out["(d) claims reproduced"]
        and out["(d) take-up record reproduced"] is True
    )
    return out


def apply_rule(
    table: pd.DataFrame,
    phi: np.ndarray,
    sources: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The expected table: paybill x phi, mean pay, the re-capped
    below-threshold paybill and the re-drawn claims."""

    out = table.copy()
    pay = table[PAYBILL].to_numpy(np.float64)
    new = np.where(phi == 1.0, pay, pay * phi)
    out[PAYBILL] = new
    out[MEAN_PAY] = _mean_pay(new, table["firm_employees"].to_numpy())
    out[BELOW_PAY] = np.minimum(
        _below_uncapped(table, sources["pay_distribution"]), new
    )
    claims, record = takeup_draw(out, sources, seed)
    out[CLAIMS] = claims
    return out, record


def _taxes(table: pd.DataFrame) -> dict[str, Any]:
    return uk_firm_tax_totals_record(table, read_uk_firm_tax_total_bases(TAX_TOTALS))


def _w(table: pd.DataFrame) -> np.ndarray:
    return table["firm_weight"].to_numpy(np.float64)


def splits(table: pd.DataFrame, doubles: dict[str, np.ndarray]) -> dict[str, Any]:
    """NIC before/after EA, EA, levy, paybill and levy payers by group."""

    w = _w(table)
    status = _status(table)
    u = np.isin(status, U_STATUSES)
    groups = {
        "all": np.ones(len(table), dtype=bool),
        "U": u,
        "non-U": ~u,
        "public bodies (4-6)": np.isin(status, PUBLIC_BODY_STATUSES),
        "status 4": status == 4,
    }
    values = {
        "paybill": table[PAYBILL].to_numpy(np.float64),
        "nic before EA": doubles["firm_employer_ni_before_allowance"],
        "nic": doubles["firm_employer_ni"],
        "EA": doubles["employment_allowance"],
        "levy": doubles["apprenticeship_levy"],
    }
    out: dict[str, Any] = {}
    for g, mask in groups.items():
        out[g] = {k: math.fsum((w * v)[mask]) for k, v in values.items()}
        out[g]["levy payers"] = math.fsum(w[mask & (values["levy"] > 0)])
    band = ashe_bands(table)
    out["by ASHE band (non-U)"] = {
        b: {k: math.fsum((w * v)[(~u) & (band == b)]) for k, v in values.items()}
        for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
    }
    sections = table["firm_sic_section"].astype(str).to_numpy()
    out["nic before EA by section"] = {
        s: math.fsum((w * values["nic before EA"])[sections == s])
        for s in sorted(set(sections))
    }
    return out


def cut_ratios(
    table: pd.DataFrame, source: UKFirmPayBySizeSource, cut: str
) -> dict[str, Any]:
    """r-hat_b on cut A (every row with employees) or B (K), and D."""

    w = _w(table)
    n = table["firm_employees"].to_numpy(np.float64)
    pay = table[PAYBILL].to_numpy(np.float64)
    rows = (n >= 1) if cut == "A" else k_mask(table)
    band = ashe_bands(table)
    overall = math.fsum((w * pay)[rows]) / math.fsum((w * n)[rows])
    r_hat = {}
    for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS:
        m = rows & (band == b)
        emp = math.fsum((w * n)[m])
        r_hat[b] = (math.fsum((w * pay)[m]) / emp) / overall if emp > 0 else None
    total_share = math.fsum(source.shares[b] for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS)
    d = math.fsum(
        source.shares[b] / total_share * abs(r_hat[b] - source.rho[b])
        for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
        if r_hat[b] is not None
    )
    return {"r_hat": r_hat, "D": d}


def _band_claimants(record: dict, label: str) -> float | None:
    for b in record["bands"]:
        if b["band"] == label:
            return float(b["weighted_claimants"])
    return None


def t_lines(
    ref_cut: dict,
    step_cut: dict,
    tax_ref: dict,
    tax_step: dict,
    take_ref: dict,
    take_step: dict,
) -> dict[str, Any]:
    """T1-T3 from their inputs, read by key."""

    ea_r, ea_s = tax_ref["components"]["ea"], tax_step["components"]["ea"]
    lines: dict[str, Any] = {
        "T1 D on cut A": {
            "ref": ref_cut["D"],
            "step": step_cut["D"],
            "margin": ref_cut["D"] - step_cut["D"],
            "passes": step_cut["D"] < ref_cut["D"],
        },
        "T2 ea.mean_per_claimant": {
            "ref": ea_r["mean_per_claimant"],
            "step": ea_s["mean_per_claimant"],
            "margin": ea_r["mean_per_claimant"] - ea_s["mean_per_claimant"],
            "passes": ea_s["mean_per_claimant"] < ea_r["mean_per_claimant"],
        },
    }
    ratio = ea_s["claimants"] / HMRC_CLAIMANTS
    lo, hi = T3_CLAIMANTS_RANGE
    lines["T3(a) ea.claimants / 1,223,000"] = {
        "ref": ea_r["claimants"] / HMRC_CLAIMANTS,
        "step": ratio,
        "margin": min(ratio - lo, hi - ratio),
        "passes": lo <= ratio <= hi,
    }
    for label in T3_BANDS:
        r, s = _band_claimants(take_ref, label), _band_claimants(take_step, label)
        change = None if (r is None or s is None or r == 0) else s / r - 1
        lines[f"T3(b) take-up band {label} weighted_claimants"] = {
            "ref": r,
            "step": s,
            "margin": None if change is None else T3_BAND_LIMIT - abs(change),
            "passes": change is not None and abs(change) <= T3_BAND_LIMIT,
        }
    lines["passes"] = all(v["passes"] for v in lines.values())
    return lines


def t_inputs_missing(take_ref: dict, take_step: dict) -> list[str]:
    missing = []
    for label in (*T3_BANDS, POOLED_BAND):
        for name, rec in (("ref", take_ref), ("step", take_step)):
            if _band_claimants(rec, label) is None:
                missing.append(f"{name} take-up band {label}")
    return missing


def floor_rows(
    table_ref: pd.DataFrame,
    table_new: pd.DataFrame,
    d_ref: dict,
    d_new: dict,
    changed: np.ndarray,
) -> dict[str, Any]:
    """Changed rows where the NIC-before-EA floor binds on either table."""

    w = _w(table_ref)
    a = d_ref["firm_employer_ni_before_allowance"]
    b = d_new["firm_employer_ni_before_allowance"]
    binds = changed & ((a <= 0) | (b <= 0))
    return {
        "rows": int(binds.sum()),
        "weight": math.fsum(w[binds]),
        "delta NIC before EA": math.fsum((w * (b - a))[binds]),
    }


def public_q_artefacts(table: pd.DataFrame, doubles: dict) -> dict[str, Any]:
    """OS77 / OS81 item 5: public Q (statuses 5-6, section Q), report only."""

    w = _w(table)
    n = table["firm_employees"].to_numpy(np.float64)
    q = u_mask(table) & (table["firm_sic_section"].astype(str).to_numpy() == "Q")
    bands = table["firm_employee_size_band"].astype(str).to_numpy()
    return {
        "label": "artefact (OS77)",
        "rows by band": {
            b: int((q & (bands == b)).sum()) for b in sorted(set(bands[q]))
        },
        "weighted count 1000+": math.fsum(w[q & (n >= 1000)]),
        "weighted count 5000+": math.fsum(w[q & (n >= 5000)]),
        "levy payers (weighted)": math.fsum(
            w[q & (doubles["apprenticeship_levy"] > 0)]
        ),
        "largest row employees": float(n[q].max()) if q.any() else None,
    }


def memos(
    table: pd.DataFrame,
    sources: dict[str, Any],
    seed: int,
    guard_denominator: float,
) -> dict[str, Any]:
    """M1-M4 (section 4). Never switched to; no line reads them."""

    source = sources["pay_by_size"]
    base_d = uk_firm_tax_doubles(table)
    w = _w(table)
    out: dict[str, Any] = {}

    def variant(rho: dict[str, float]) -> tuple[pd.DataFrame, np.ndarray, dict]:
        alt = dataclasses.replace(source, rho=rho)
        phi, _ = uk_firm_pay_by_size_factors(table, table, sources["paybill"], alt)
        new, _ = apply_rule(table, phi, sources, seed)
        return new, phi, uk_firm_tax_doubles(new)

    def deltas(new: pd.DataFrame, d_new: dict) -> dict[str, Any]:
        band = ashe_bands(table)
        u = u_mask(table)
        dp = new[PAYBILL].to_numpy(np.float64) - table[PAYBILL].to_numpy(np.float64)
        return {
            "delta paybill by ASHE band (non-U)": {
                b: math.fsum((w * dp)[(~u) & (band == b)])
                for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
            },
            "delta levy": math.fsum(
                w * (d_new["apprenticeship_levy"] - base_d["apprenticeship_levy"])
            ),
            "delta EA": math.fsum(
                w * (d_new["employment_allowance"] - base_d["employment_allowance"])
            ),
            "delta NIC before EA": math.fsum(
                w
                * (
                    d_new["firm_employer_ni_before_allowance"]
                    - base_d["firm_employer_ni_before_allowance"]
                )
            ),
            "D on cut A": cut_ratios(new, source, "A")["D"],
        }

    last = UK_FIRM_PAY_BY_SIZE_WINDOW[-1]
    new, _, d_new = variant(
        {b: source.ratios[b][last] for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS}
    )
    out["M1 rho from 2015p alone"] = deltas(new, d_new)
    rho2 = dict(source.rho)
    rho2["1000_plus"] = rho2["500_999"]
    new, _, d_new = variant(rho2)
    out["M2 1000+ given the 500-999 ratio"] = deltas(new, d_new)
    # M3: no normalisation (k_g = 1).
    band = ashe_bands(table)
    k = k_mask(table)
    phi = np.ones(len(table))
    phi[k] = np.array([source.rho[b] for b in band[k]], dtype=np.float64)
    new, _ = apply_rule(table, phi, sources, seed)
    d_new = uk_firm_tax_doubles(new)
    m3 = deltas(new, d_new)
    paybill_new = math.fsum(w * new[PAYBILL].to_numpy(np.float64))
    m3["delta total paybill"] = paybill_new - math.fsum(
        w * table[PAYBILL].to_numpy(np.float64)
    )
    m3["guard"] = paybill_new / guard_denominator
    out["M3 no normalisation (k_g = 1)"] = m3
    out["M4 composition ratio c_b on ref, cut A"] = cut_ratios(table, source, "A")[
        "r_hat"
    ]
    return out


POST_HOC = UK_FIRM_PAY_BY_SIZE_POST_HOC


def condition_v(
    table: pd.DataFrame,
    sources: dict[str, Any],
    seed: int,
    take_ref: dict,
    tax_ref: dict,
) -> dict[str, Any]:
    """Condition V (T5-ph, post hoc, after S3): T1-T3 under each single-year
    vector rho^(y)_b = r_b,y, y in W.

    Each run is stage 0's own: k_g recomputed for that vector, the re-capped
    below-threshold paybill and the re-drawn take-up. T1's D is measured
    against the vector applied in that run, with the same 2015 jobs shares.
    These runs gate the outcome only; no build uses them. A vector the
    module refuses raises S4 (V not evaluable), never a fallback.
    """

    source = sources["pay_by_size"]
    runs: dict[str, Any] = {}
    for y in UK_FIRM_PAY_BY_SIZE_WINDOW:
        vector = {b: source.ratios[b][y] for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS}
        alt = dataclasses.replace(source, rho=vector)
        try:
            phi, _ = uk_firm_pay_by_size_factors(table, table, sources["paybill"], alt)
        except ValueError as error:
            raise ValueError(f"S4: condition V not evaluable at {y}: {error}") from None
        new, take = apply_rule(table, phi, sources, seed)
        missing = t_inputs_missing(take_ref, take)  # B9: S5, as stage 0's own run
        if missing:
            raise ValueError(
                f"S5: condition V not evaluable at {y}: T-line inputs missing: {missing}"
            )
        runs[y] = {
            "rho": vector,
            "T": t_lines(
                cut_ratios(table, alt, "A"),
                cut_ratios(new, alt, "A"),
                tax_ref,
                _taxes(new),
                take_ref,
                take,
            ),
        }
    return {
        "label": POST_HOC,
        "vectors": runs,
        "holds": all(r["T"]["passes"] for r in runs.values()),
    }


def construction_checks(
    table: pd.DataFrame,
    expected: pd.DataFrame,
    record: dict,
    guard: float,
    guard_ref: float,
) -> dict[str, Any]:
    """Stage 0's own identities (N1): sealed, and a miss is listed as
    unexpected, never a stop (P6 and P7 stop at build time)."""

    w = _w(table)
    pay_ref = table[PAYBILL].to_numpy(np.float64)
    pay_exp = expected[PAYBILL].to_numpy(np.float64)
    u = u_mask(table)
    residual = max((abs(e["residual"]) for e in record["groups"].values()), default=0.0)
    total = math.fsum(w * pay_exp) / math.fsum(w * pay_ref) - 1.0
    guard_gap = guard / guard_ref - 1.0
    out = {
        "max |group residual|": residual,
        "total paybill (expected / T4a step) - 1": total,
        "guard / T4a step guard - 1": guard_gap,
        "U paybill bit-identical": bool(np.array_equal(pay_ref[u], pay_exp[u])),
    }
    out["holds"] = (
        residual <= TIGHT
        and abs(total) <= TIGHT
        and abs(guard_gap) <= TIGHT
        and out["U paybill bit-identical"]
    )
    return out


def stage0_seed(seed: int, t4a_builds: Path, sources: dict[str, Any]) -> dict[str, Any]:
    folder = t4a_builds / f"seed{seed}" / "step"
    parquet = folder / "uk_firms.parquet"
    receipt_path = folder / "uk_firms.receipt.json"
    pins = {
        "parquet": sha256_file(parquet) == T4A_STEP_PARQUET[seed],
        "receipt": sha256_file(receipt_path) == T4A_STEP_RECEIPT[seed],
    }
    if not all(pins.values()):
        raise ValueError(f"S5: seed {seed}: T4a step pins differ: {pins}")
    table = pd.read_parquet(parquet)
    receipt = json.loads(receipt_path.read_text())
    repro = reproduce(table, receipt, sources)
    if not repro["holds"]:
        raise ValueError(f"S5: seed {seed}: reproduction fails: {_jsonable(repro)}")
    source = sources["pay_by_size"]
    rseed = int(receipt["seed"])
    phi, record = uk_firm_pay_by_size_factors(table, table, sources["paybill"], source)
    expected, take_exp = apply_rule(table, phi, sources, rseed)
    take_ref = receipt[TAKEUP]
    d_ref, d_exp = uk_firm_tax_doubles(table), uk_firm_tax_doubles(expected)
    tax_ref, tax_exp = _taxes(table), _taxes(expected)
    s_ref, s_exp = splits(table, d_ref), splits(expected, d_exp)
    cut_a_ref, cut_a_exp = (
        cut_ratios(table, source, "A"),
        cut_ratios(expected, source, "A"),
    )
    cut_b_ref, cut_b_exp = (
        cut_ratios(table, source, "B"),
        cut_ratios(expected, source, "B"),
    )
    missing = t_inputs_missing(take_ref, take_exp)
    if missing:
        raise ValueError(f"S5: seed {seed}: T-line inputs missing: {missing}")
    lines = t_lines(cut_a_ref, cut_a_exp, tax_ref, tax_exp, take_ref, take_exp)
    w = _w(table)
    guard_ref = float(
        receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
    )
    paybill_ref = float(receipt["output"]["weighted_paybill_gbp"])
    denominator = paybill_ref / guard_ref
    weighted_paybill = float((expected["firm_weight"] * expected[PAYBILL]).sum())
    guard = weighted_paybill / denominator
    changed = {
        c: (expected[c].to_numpy() != table[c].to_numpy()) for c in LISTED_COLUMNS
    }
    k = k_mask(table)
    band = ashe_bands(table)
    phi_by_band = {}
    for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS:
        m = k & (band == b)
        wn = w[m] * table["firm_employees"].to_numpy(np.float64)[m]
        phi_by_band[b] = {
            "min": float(phi[m].min()) if m.any() else None,
            "max": float(phi[m].max()) if m.any() else None,
            "employment-weighted mean": (
                math.fsum(wn * phi[m]) / math.fsum(wn) if m.any() else None
            ),
        }
    dpay = expected[PAYBILL].to_numpy(np.float64) - table[PAYBILL].to_numpy(np.float64)
    groups = uk_firm_pay_by_size_groups(table, sources["paybill"])
    u = u_mask(table)
    nic_total_ref = s_ref["all"]["nic before EA"]
    delta_nic_before = s_exp["all"]["nic before EA"] - nic_total_ref
    claim_rows = expected[CLAIMS].to_numpy(bool) != table[CLAIMS].to_numpy(bool)
    delta_by_band_cut = {
        cut: {
            b: math.fsum((w * dpay)[mask & (band == b)])
            for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
        }
        for cut, mask in (
            ("A", table["firm_employees"].to_numpy() >= 1),
            ("B", k),
        )
    }
    pooled_ref = _band_claimants(take_ref, POOLED_BAND)
    pooled_exp = _band_claimants(take_exp, POOLED_BAND)
    big = np.isin(band, ("250_499", "500_999", "1000_plus"))
    directions = {
        "delta levy (non-U)": s_exp["non-U"]["levy"] - s_ref["non-U"]["levy"],
        "delta EA": s_exp["all"]["EA"] - s_ref["all"]["EA"],
        "delta NIC after EA": s_exp["all"]["nic"] - s_ref["all"]["nic"],
        "delta 50+ claimants": pooled_exp - pooled_ref,
        "delta paybill 250+ (non-U)": math.fsum((w * dpay)[(~u) & big]),
        "delta paybill Below 20 (non-U)": math.fsum(
            (w * dpay)[(~u) & (band == "below_20")]
        ),
    }
    out = {
        "seed": seed,
        "receipt seed": rseed,
        "inputs": {
            "T4a step parquet": T4A_STEP_PARQUET[seed],
            "T4a step receipt": T4A_STEP_RECEIPT[seed],
        },
        "reproduction": repro,
        "record": record,
        "phi by ASHE band": phi_by_band,
        "rows that differ from T4a step": {c: int(v.sum()) for c, v in changed.items()},
        "claims switched on": int((claim_rows & expected[CLAIMS].to_numpy(bool)).sum()),
        "claims switched off": int((claim_rows & table[CLAIMS].to_numpy(bool)).sum()),
        "delta paybill by ASHE band": delta_by_band_cut,
        "delta paybill by group (non-U)": {
            str(g): math.fsum((w * dpay)[(~u) & (groups == g)])
            for g in sorted(set(groups))
        },
        "cut A": {"ref": cut_a_ref, "expected": cut_a_exp},
        "cut B": {"ref": cut_b_ref, "expected": cut_b_exp},
        "T": lines,
        "splits": {"ref": s_ref, "expected": s_exp},
        "delta NIC before EA": delta_nic_before,
        "delta NIC before EA by section": {
            s: s_exp["nic before EA by section"][s] - v
            for s, v in s_ref["nic before EA by section"].items()
        },
        "|delta NIC before EA| / total": abs(delta_nic_before) / nic_total_ref,
        "floor-binding rows": floor_rows(
            table, expected, d_ref, d_exp, changed[PAYBILL]
        ),
        "sealed directions": {
            k2: {"value": v, "sign": int(np.sign(v))} for k2, v in directions.items()
        },
        "take-up record": take_exp,
        "tax totals": tax_exp,
        "tax totals, T4a step": tax_ref,
        "weighted paybill": weighted_paybill,
        "guard": guard,
        "guard, T4a step": guard_ref,
        "public Q artefacts": public_q_artefacts(expected, d_exp),
        "memos": memos(table, sources, rseed, denominator),
        "construction": construction_checks(table, expected, record, guard, guard_ref),
        "_expected": expected,
        "_phi": phi,
    }
    if source.post_hoc is not None:
        out["V"] = condition_v(table, sources, rseed, take_ref, tax_ref)
    return out


def _per_row_frame(s: dict[str, Any]) -> pd.DataFrame:
    expected = s["_expected"]
    return pd.DataFrame(
        {
            "firm_id": expected["firm_id"].to_numpy(),
            "phi": s["_phi"],
            **{c: expected[c].to_numpy() for c in LISTED_COLUMNS},
        }
    )


def stage0_unexpected(
    seeds: dict[str, Any], source: UKFirmPayBySizeSource
) -> list[str]:
    items = []
    reports = uk_firm_pay_by_size_reports(source)
    for b, e in reports["E5"].items():
        if e["vintage_sensitive"]:
            items.append(f"band {b} is vintage-sensitive (E5 range {e['range']:.4f})")
    for b, e in reports["E7"].items():
        if e["abs_rho_minus_2015p"] > E7_UNEXPECTED:
            items.append(
                f"band {b}: |rho - r_2015p| {e['abs_rho_minus_2015p']:.4f} above 0.04"
            )
    for seed, s in seeds.items():
        rec = s["record"]
        lo, hi = UNEXPECTED_FACTOR
        if rec["phi_min"] is not None and not (
            lo <= rec["phi_min"] <= rec["phi_max"] <= hi
        ):
            items.append(f"seed {seed}: phi outside [0.25, 4.0]")
        for g, entry in rec["groups"].items():
            if not lo <= entry["k"] <= hi:
                items.append(f"seed {seed}: k for group {g} outside [0.25, 4.0]")
        if s["|delta NIC before EA| / total"] > NIC_BEFORE_UNEXPECTED:
            items.append(
                f"seed {seed}: |delta NIC before EA| / total "
                f"{s['|delta NIC before EA| / total']:.3e} above 1e-6 (floor rows)"
            )
        if abs(s["floor-binding rows"]["delta NIC before EA"]) > FLOOR_NIC_UNEXPECTED:
            items.append(f"seed {seed}: floor-binding rows' |delta NIC| above £0.01bn")
        c = s["construction"]
        if not c["holds"]:
            misses = [
                name
                for name, value in c.items()
                if name != "holds"
                and (
                    value is False
                    or (not isinstance(value, bool) and abs(value) > TIGHT)
                )
            ]
            items.append(f"seed {seed}: stage 0 construction identities miss: {misses}")
        if "V" in s:
            for y, run in s["V"]["vectors"].items():
                failed = [
                    n
                    for n, line in run["T"].items()
                    if n != "passes" and not line["passes"]
                ]
                if failed:
                    items.append(f"seed {seed}: V fails under rho^({y}): {failed}")
    for b in source.window_unstable:
        items.append(f"band {b} is window-unstable (E4 above 0.04; {POST_HOC})")
    t = {seed: s["T"]["passes"] for seed, s in seeds.items()}
    if len(set(t.values())) > 1:
        items.append(f"seeds disagree on the T lines: {t}")
    return items


def stage0_outcome(seeds: dict[str, Any], post_hoc: bool) -> tuple[bool, bool | None]:
    """``(passes, V holds)`` at stage 0: T1-T3 on every seed, and on the
    post-hoc path V on every seed too (exit 0 if passes, else 3)."""

    passes = all(s["T"]["passes"] for s in seeds.values())
    if not post_hoc:
        return passes, None
    v_holds = all(s["V"]["holds"] for s in seeds.values())
    return passes and v_holds, v_holds


def builds_outcome(post_hoc: bool, t_passed: bool, v_holds: Any) -> tuple[bool, str]:
    """``(passed, status)`` after every P holds; a sealed V that is not
    exactly True fails T5-ph."""

    if not post_hoc:
        return t_passed, (
            "T5 passes, P11 pending" if t_passed else "T5 fails a class T line"
        )
    passed = t_passed and v_holds is True
    return passed, (
        "T5-ph passes (post hoc), P11 pending"
        if passed
        else "T5-ph fails (post hoc): a class T line or condition V"
    )


def not_run_status(post_hoc: bool) -> str:
    name = "T5-ph not run (post hoc)" if post_hoc else "not run"
    return f"{name}: an R or P condition fails or a stop fired"


def notes_stem(source: UKFirmPayBySizeSource) -> str:
    return "tier2-T5ph" if source.post_hoc is not None else "tier2-T5"


def run_expect(args: argparse.Namespace) -> int:
    clean, dirty, commit = clean_tree()
    if not clean:
        print(f"refused: uncommitted changes:\n{dirty}", file=sys.stderr)
        return 2
    rule7 = r7()
    if not rule7["holds"]:
        print(f"refused: R7 fails: {json.dumps(rule7)}", file=sys.stderr)
        return 2
    try:
        sources = read_sources(args.pay_by_size_dir, args.post_hoc_t5ph)
    except (FileNotFoundError, ValueError) as error:
        message = str(error)
        code = "S3" if message.startswith("S3") else "S2"
        print(f"stop {code}: {message}")
        return 2
    started = utc_now()
    seeds: dict[str, Any] = {}
    for seed in args.seeds:
        try:
            seeds[str(seed)] = stage0_seed(seed, args.t4a_builds, sources)
        except ValueError as error:
            print(f"stop: seed {seed}: {error}")
            return 2
    args.out.mkdir(parents=True, exist_ok=True)
    per_row = {}
    for seed, s in seeds.items():
        path = args.out / f"expected_rows_seed{seed}.parquet"
        _per_row_frame(s).to_parquet(path, index=False)
        per_row[seed] = {"file": path.name, "sha256": sha256_file(path)}
    source = sources["pay_by_size"]
    passes, v_holds = stage0_outcome(seeds, source.post_hoc is not None)
    out = {
        "kind": "t5_stage0_expected",
        "variant": source.post_hoc,
        "window_unstable": list(source.window_unstable),
        "V holds on every seed": v_holds,
        "commit": commit,
        "started": started,
        "written": utc_now(),
        "sources sha256": sources["sha256"],
        "rho": dict(source.rho),
        "ratios": {b: dict(v) for b, v in source.ratios.items()},
        "E1-E4": _jsonable(dict(source.checks)),
        "E5-E7": uk_firm_pay_by_size_reports(source),
        "per-row files": per_row,
        "seeds": seeds,
        "T1-T3 hold on every seed": passes,
        "unexpected": stage0_unexpected(seeds, source),
    }
    path = args.out / "expected.json"
    path.write_text(json.dumps(_jsonable(out), indent=1, default=str) + "\n")
    sha = sha256_file(path)
    if args.notes is not None and args.notes.is_dir():
        # N3, N5: the notes copies P5 ties to (``--expected <notes copy>`` works).
        stem = notes_stem(source)
        shutil.copyfile(path, args.notes / f"{stem}-expected.json")
        for entry in per_row.values():
            shutil.copyfile(
                args.out / entry["file"], args.notes / f"{stem}-{entry['file']}"
            )
    print(render_expect(out))
    print(f"expected.json sha256 {sha}, written {out['written']}")
    return 0 if passes else 3


def render_expect(out: dict) -> str:
    title = "T5 stage 0 (sealed expectations)"
    if out.get("variant"):
        title = f"{out['variant']}: stage 0 (sealed expectations)"
    lines = [f"# {title}", ""]
    lines.append(f"- commit {out['commit']}; written {out['written']}")
    if out.get("variant"):
        lines.append(f"- window-unstable bands: {out['window_unstable']}")
        lines.append(f"- V holds on every seed: {out['V holds on every seed']}")
    lines.append(f"- rho: {json.dumps(_jsonable(out['rho']))}")
    lines.append(f"- E1-E4: {json.dumps(_jsonable(out['E1-E4']))}")
    lines.append(f"- E5-E7: {json.dumps(_jsonable(out['E5-E7']))}")
    for seed, s in out["seeds"].items():
        rec = s["record"]
        lines += ["", f"## seed {seed}", ""]
        lines.append(f"- reproduction: {json.dumps(_jsonable(s['reproduction']))}")
        lines.append(
            f"- phi min {rec['phi_min']} (id {rec.get('phi_min_source_firm_id')}), "
            f"max {rec['phi_max']} (id {rec.get('phi_max_source_firm_id')}); "
            f"K rows {rec['k_rows']}, changed {rec['changed_rows']}, U rows {rec['u_rows']}"
        )
        for g, e in rec["groups"].items():
            lines.append(
                f"  - group {g}: k {e['k']:.6f}, K rows {e['k_rows']}, residual "
                f"{e['residual']:.2e}"
            )
        lines.append(f"- phi by band: {json.dumps(_jsonable(s['phi by ASHE band']))}")
        lines.append(f"- rows that differ: {s['rows that differ from T4a step']}")
        for name, line in s["T"].items():
            if name != "passes":
                lines.append(f"- {name}: {json.dumps(_jsonable(line))}")
        lines.append(f"- cut A: {json.dumps(_jsonable(s['cut A']))}")
        lines.append(f"- cut B: {json.dumps(_jsonable(s['cut B']))}")
        lines.append(
            f"- sealed directions: {json.dumps(_jsonable(s['sealed directions']))}"
        )
        lines.append(
            f"- delta NIC before EA {s['delta NIC before EA']:,.2f} "
            f"(relative {s['|delta NIC before EA| / total']:.3e}); floor rows "
            f"{json.dumps(_jsonable(s['floor-binding rows']))}"
        )
        lines.append(f"- guard {s['guard']:.9f} (T4a step {s['guard, T4a step']:.9f})")
        lines.append(f"- memos: {json.dumps(_jsonable(s['memos']))}")
        lines.append(f"- construction (N1): {json.dumps(_jsonable(s['construction']))}")
        if "V" in s:
            lines.append(f"- V holds: {s['V']['holds']}")
            for y, run in s["V"]["vectors"].items():
                for name, line in run["T"].items():
                    if name != "passes":
                        lines.append(f"  - V {y} {name}: {json.dumps(_jsonable(line))}")
        lines.append(
            f"- public Q artefacts (OS77): {json.dumps(_jsonable(s['public Q artefacts']))}"
        )
    lines += ["", "## Unexpected", ""]
    lines += [f"- {u}" for u in out["unexpected"]] or ["- none"]
    return "\n".join(lines) + "\n"


# --- builds (section 8) --------------------------------------------------------------


def _build(
    seed: int, out: Path, pay_by_size_dir: Path | None, post_hoc: bool = False
) -> dict[str, Any]:
    rules = MixDoubleRules()
    extra: dict[str, Any] = {}
    if pay_by_size_dir is not None:
        extra["pay_by_size_dir"] = pay_by_size_dir
        if post_hoc:
            extra["pay_by_size_post_hoc"] = True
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
        legal_status_counts=True,
        public_headcount_by_industry_dir=INDUSTRY_DIR,
        **REFERENCE_DIRS,
        **extra,
    )


def make_builds(
    builds: Path,
    seeds: list[int],
    commit: str,
    pay_by_size_dir: Path,
    expected: dict[str, Any],
    post_hoc: bool = False,
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "commit": commit,
        "expected.json": expected,
        "builds": {},
    }
    stops: list[str] = []
    for seed in seeds:
        for name, flag in (("ref", None), ("step", pay_by_size_dir)):
            folder = builds / f"seed{seed}" / name
            started = time.time()
            start_utc = utc_now()
            if start_utc <= expected["time"]:
                stops.append("expected.json is not older than the build")
                break
            try:
                _build(seed, folder, flag, post_hoc)
            except ValueError as error:  # S4: the rule raised
                stops.append(f"S4: seed {seed} {name}: {error}")
                print(f"seed {seed} {name}: refused: {error}", file=sys.stderr)
                continue
            ended = time.time()
            provenance["builds"][f"{seed}/{name}"] = {
                "start": start_utc,
                "end": utc_now(),
                "seconds": round(ended - started, 1),
                "sha256": sha256_file(folder / "uk_firms.parquet"),
            }
            print(f"seed {seed} {name}: {ended - started:.1f} s", file=sys.stderr)
    (builds / "report").mkdir(parents=True, exist_ok=True)
    (builds / "report" / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    return {"provenance": provenance, "stops": stops}


def load(folder: Path) -> tuple[pd.DataFrame, dict, str, str]:
    sha = sha256_file(folder / "uk_firms.parquet")
    rsha = sha256_file(folder / "uk_firms.receipt.json")
    table = pd.read_parquet(folder / "uk_firms.parquet")
    receipt = json.loads((folder / "uk_firms.receipt.json").read_text())
    return table, receipt, sha, rsha


def _differing_rows(a: pd.DataFrame, b: pd.DataFrame, column: str) -> np.ndarray:
    x, y = a[column], b[column]
    same = (x == y).fillna(False).to_numpy(bool) | (x.isna() & y.isna()).to_numpy()
    return ~same


# --- P1-P4 ---------------------------------------------------------------------------


def p1(seed: int, ref, ref_receipt, sha: str, rsha: str, t4a_builds: Path) -> dict:
    holds = sha == T4A_STEP_PARQUET[seed] and rsha == T4A_STEP_RECEIPT[seed]
    detail: dict[str, Any] = {"parquet sha256": sha, "receipt sha256": rsha}
    if holds:
        return {"holds": True, "F3": False, "detail": detail}
    folder = t4a_builds / f"seed{seed}" / "step"
    t4a = pd.read_parquet(folder / "uk_firms.parquet")
    t4a_receipt = json.loads((folder / "uk_firms.receipt.json").read_text())
    columns_equal = list(t4a.columns) == list(ref.columns) and all(
        t4a[c].equals(ref[c]) for c in ref.columns
    )
    a = {k: v for k, v in ref_receipt.items() if k != "output"}
    b = {k: v for k, v in t4a_receipt.items() if k != "output"}
    oa = {k: v for k, v in ref_receipt["output"].items() if k != "sha256"}
    ob = {k: v for k, v in t4a_receipt["output"].items() if k != "sha256"}
    receipts = a == b and oa == ob
    detail["F3: every column equal to T4a step's"] = bool(columns_equal)
    detail["F3: receipts differ only in output.sha256"] = bool(receipts)
    f3 = columns_equal and receipts
    return {"holds": f3, "F3": f3, "detail": detail}


def p2(ref, step, r_receipt, s_receipt) -> dict[str, Any]:
    if len(ref) != len(step) or not ref["firm_id"].equals(step["firm_id"]):
        return {"holds": False, "detail": "rows or row order differ"}
    unequal = [
        c
        for c in IDENTICAL_COLUMNS
        if c not in ref or c not in step or _differing_rows(ref, step, c).any()
    ]
    sections = [s for s in SOLVE_SECTIONS if r_receipt.get(s) != s_receipt.get(s)]
    return {
        "holds": not unequal and not sections,
        "detail": {
            "columns differing": unequal,
            "receipt sections differing": sections,
        },
    }


def p3(ref, step) -> dict[str, Any]:
    """The catch-all: only the four listed columns may differ."""

    detail: dict[str, Any] = {}
    if list(ref.columns) != list(step.columns):
        detail["column set or order"] = {
            "ref only": [c for c in ref.columns if c not in step.columns],
            "step only": [c for c in step.columns if c not in ref.columns],
        }
        return {"holds": False, "detail": detail}
    dtypes = [c for c in ref.columns if ref[c].dtype != step[c].dtype]
    if dtypes:
        detail["dtype"] = {c: (str(ref[c].dtype), str(step[c].dtype)) for c in dtypes}
    unlisted = {}
    for column in ref.columns:
        if column in LISTED_COLUMNS:
            continue
        d = _differing_rows(ref, step, column)
        if d.any():
            entry: dict[str, Any] = {"rows": int(d.sum())}
            if pd.api.types.is_numeric_dtype(ref[column]):
                entry["unweighted change"] = float(
                    step[column].astype(float).sum() - ref[column].astype(float).sum()
                )
            unlisted[column] = entry
    if unlisted:
        detail["unlisted columns differing"] = unlisted
    known = set(LISTED_COLUMNS) | set(IDENTICAL_COLUMNS)
    missing = [c for c in known if c not in ref.columns]
    extra = [c for c in ref.columns if c not in known]
    if missing or extra:
        detail["column list"] = {"missing": missing, "not in section 9": extra}
    return {"holds": not detail, "detail": detail}


def locus_violations(
    ref: pd.DataFrame, step: pd.DataFrame, phi: np.ndarray, pay_distribution
) -> dict[str, Any]:
    """Section 9's loci (P4)."""

    u = u_mask(ref)
    k = k_mask(ref)
    d = {c: _differing_rows(ref, step, c) for c in ref.columns}
    pay_ref = ref[PAYBILL].to_numpy(np.float64)
    pay_step = step[PAYBILL].to_numpy(np.float64)
    uncapped = _below_uncapped(ref, pay_distribution)
    capped = k & ((uncapped > pay_ref) | (uncapped > pay_step))
    claims_locus = (
        ref[RULE_CLAIMS].to_numpy(bool)
        & (ref["firm_employees"].to_numpy() >= 1)
        & ~ref["firm_is_public_body"].to_numpy(bool)
        & ~ref["firm_is_single_director_company"].to_numpy(bool)
    )
    allowed = {
        PAYBILL: k & (phi != 1.0),
        MEAN_PAY: d[PAYBILL],
        BELOW_PAY: capped,
        CLAIMS: claims_locus,
    }
    outside = {c: int((d[c] & ~allowed[c]).sum()) for c in LISTED_COLUMNS}
    employees = ref["firm_employees"].to_numpy()
    exact = {
        "no U row differs in any column": not bool(
            np.any([d[c] & u for c in ref.columns])
        ),
        "firm_mean_pay differs on exactly firm_paybill's rows": bool(
            np.array_equal(d[MEAN_PAY], d[PAYBILL])
        ),
        "firm_mean_pay = firm_paybill / firm_employees (ref)": bool(
            np.array_equal(
                ref[MEAN_PAY].to_numpy(np.float64), _mean_pay(pay_ref, employees)
            )
        ),
        "firm_mean_pay = firm_paybill / firm_employees (step)": bool(
            np.array_equal(
                step[MEAN_PAY].to_numpy(np.float64), _mean_pay(pay_step, employees)
            )
        ),
        "band read equals firm_employee_size_band": bool(
            np.array_equal(
                np.asarray(uk_firm_employee_size_bands(employees)).astype(str),
                step["firm_employee_size_band"].astype(str).to_numpy(),
            )
        ),
    }
    return {
        "holds": all(v == 0 for v in outside.values()) and all(exact.values()),
        "outside": outside,
        "exact": exact,
        "rows differing": {c: int(d[c].sum()) for c in LISTED_COLUMNS},
        "rows in locus": {c: int(allowed[c].sum()) for c in LISTED_COLUMNS},
        "_d": d,
    }


# --- P5-P9 ---------------------------------------------------------------------------


def _compare_records(
    mine: Any,
    theirs: Any,
    path: str,
    bad: list[str],
    exact_ints: bool = True,
    tol: float = TIGHT,
) -> None:
    if isinstance(mine, dict) and isinstance(theirs, dict):
        if set(mine) != set(theirs):
            bad.append(f"{path}: keys differ")
            return
        for key in mine:
            _compare_records(
                mine[key], theirs[key], f"{path}/{key}", bad, exact_ints, tol
            )
    elif isinstance(mine, list) and isinstance(theirs, list):
        if len(mine) != len(theirs):
            bad.append(f"{path}: lengths differ")
            return
        for i, (a, b) in enumerate(zip(mine, theirs, strict=True)):
            _compare_records(a, b, f"{path}/{i}", bad, exact_ints, tol)
    elif isinstance(mine, bool) or isinstance(theirs, bool):
        if mine != theirs:
            bad.append(path)
    elif isinstance(mine, int) and isinstance(theirs, int) and exact_ints:
        if mine != theirs:
            bad.append(path)
    elif isinstance(mine, int | float) and isinstance(theirs, int | float):
        if not _close(float(mine), float(theirs), tol):
            bad.append(f"{path}: differs")
    elif mine != theirs:
        bad.append(path)


def _tax_tie(mine: dict, theirs: dict, tol: float) -> list[str]:
    bad = []
    for key, entry in theirs["totals"].items():
        a, b = mine["totals"][key]["value"], entry["value"]
        if (a is None) != (b is None) or (
            a is not None and not _close(float(a), float(b), tol)
        ):
            bad.append(key)
    for section in ("nic", "ea", "levy"):
        for key, value in theirs["components"][section].items():
            other = mine["components"][section][key]
            if isinstance(value, dict):
                for k2, v2 in value.items():
                    if not _close(float(other[k2]), float(v2), tol):
                        bad.append(f"components.{section}.{key}.{k2}")
            elif value is not None and not _close(float(other), float(value), tol):
                bad.append(f"components.{section}.{key}")
    return bad


def p5(
    seed: int,
    step: pd.DataFrame,
    s_receipt: dict,
    expected: dict[str, Any],
    expected_sha: tuple[str, str | None, str | None],
    rows: pd.DataFrame,
    tax_step: dict,
    t: dict,
) -> dict[str, Any]:
    exp = expected["seeds"][str(seed)]
    detail: dict[str, Any] = {
        "expected.json sha256 equals the recorded": expected_sha[0] == expected_sha[1],
        # N3: tied to the notes copy stage 0 wrote and printed.
        "expected.json sha256 equals the notes copy": expected_sha[0]
        == expected_sha[2],
    }
    if not rows["firm_id"].equals(step["firm_id"]):
        return {"holds": False, "detail": "per-row file ids differ from step"}
    pay = step[PAYBILL].to_numpy(np.float64)
    want = rows[PAYBILL].to_numpy(np.float64)
    detail["firm_paybill equals stage 0 on every row (1e-12)"] = bool(
        np.all(np.abs(pay - want) <= TIGHT * np.maximum(np.abs(want), 1.0))
    )
    for c in (MEAN_PAY, BELOW_PAY):
        a, b = step[c].to_numpy(np.float64), rows[c].to_numpy(np.float64)
        detail[f"{c} equals stage 0 on every row (1e-12)"] = bool(
            np.all(np.abs(a - b) <= TIGHT * np.maximum(np.abs(b), 1.0))
        )
    detail["claims equal stage 0 on every row (exactly)"] = bool(
        np.array_equal(step[CLAIMS].to_numpy(bool), rows[CLAIMS].to_numpy(bool))
    )
    bad: list[str] = []
    _compare_records(_jsonable(s_receipt.get(KEY)), exp["record"], KEY, bad)
    detail["record equals stage 0's"] = bad[:20] or True
    bad = []
    _compare_records(
        _jsonable(s_receipt.get(TAKEUP)), exp["take-up record"], TAKEUP, bad, tol=TOL
    )
    detail["take-up record equals stage 0's"] = bad[:20] or True
    bad = _tax_tie(tax_step, exp["tax totals"], TOL)
    detail["tax totals equal stage 0's (1e-9)"] = bad[:20] or True
    for name, line in t.items():
        if name != "passes" and exp["T"][name]["passes"] != line["passes"]:
            detail[f"{name}: stage 0 and the build disagree"] = False
    holds = all(v is True for v in detail.values())
    return {"holds": holds, "detail": detail}


def p6(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    record: dict,
    paybill_source,
    r_receipt: dict,
    s_receipt: dict,
) -> dict:
    w = _w(ref)
    k = k_mask(ref)
    groups = uk_firm_pay_by_size_groups(ref, paybill_source)
    pr, ps = ref[PAYBILL].to_numpy(np.float64), step[PAYBILL].to_numpy(np.float64)
    detail: dict[str, Any] = {}
    holds = True
    for g, entry in record["groups"].items():
        m = k & (groups == g)
        a, b = math.fsum((w * pr)[m]), math.fsum((w * ps)[m])
        ok = (
            _close(a, b, TIGHT)
            and _close(a, entry["paybill_before"], TIGHT)
            and _close(b, entry["paybill_after"], TIGHT)
        )
        holds &= ok
        detail[f"group {g}"] = {"ref": a, "step": b, "holds": ok}
    total_r, total_s = math.fsum(w * pr), math.fsum(w * ps)
    ok = _close(total_r, total_s, TIGHT)
    detail["total paybill"] = {"ref": total_r, "step": total_s, "holds": ok}
    holds &= ok
    guard = "paybill_vs_bpe_employees_x_ashe_mean"
    g_r = float(r_receipt["uk_firm_headcount"][guard])
    g_s = float(s_receipt["uk_firm_headcount"][guard])
    ok = _close(g_r, g_s, TIGHT)  # N2
    detail["guard"] = {"ref": g_r, "step": g_s, "holds": ok}
    holds &= ok
    return {"holds": bool(holds), "detail": detail}


def _leaf_diffs(a: Any, b: Any, path: str = "") -> list[str]:
    """Paths whose leaves differ (structure differences are reported too)."""

    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in set(a) | set(b):
            if key not in a or key not in b:
                out.append(f"{path}/{key} (missing)")
            else:
                out += _leaf_diffs(a[key], b[key], f"{path}/{key}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} (length)"]
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += _leaf_diffs(x, y, f"{path}/{i}")
        return out
    return [] if a == b else [path]


def _numeric_rel(a: Any, b: Any) -> float | None:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return None
        values = [_numeric_rel(a[k], b[k]) for k in a]
        return None if any(v is None for v in values) else max(values, default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return None
        values = [_numeric_rel(x, y) for x, y in zip(a, b, strict=True)]
        return None if any(v is None for v in values) else max(values, default=0.0)
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else None
    if isinstance(a, int | float) and isinstance(b, int | float):
        return _rel(float(b), float(a))
    return 0.0 if a == b else None


def p7(
    r_receipt: dict, s_receipt: dict, step: pd.DataFrame, post_hoc: bool = False
) -> dict[str, Any]:
    bad: list[str] = []
    er, es = r_receipt[EA_RECEIPT], s_receipt[EA_RECEIPT]
    for path in _leaf_diffs(er, es):
        if path.strip("/").split("/") != list(EA_SUMMED):
            bad.append(f"{EA_RECEIPT}{path}")
    claims = step["firm_claims_employment_allowance"].to_numpy(bool)
    summed = float(_w(step)[claims].sum())
    if es[EA_SUMMED[0]][EA_SUMMED[1]] != summed:
        bad.append(f"{EA_RECEIPT}: the claims sum is not the step table's")
    for key in sorted(set(r_receipt) | set(s_receipt)):
        if key in RECEIPT_MAY_DIFFER:
            continue
        if r_receipt.get(key) != s_receipt.get(key):
            bad.append(key)
    cr, cs = dict(r_receipt["config"]), dict(s_receipt["config"])
    flag = cs.pop("pay_by_size", None)
    late = cs.pop("pay_by_size_post_hoc", None)
    if (
        cr != cs
        or flag is not True
        or "pay_by_size" in cr
        or "pay_by_size_post_hoc" in cr
        or late is not (True if post_hoc else None)
    ):
        bad.append("config")
    ir, is_ = dict(r_receipt["inputs"]), dict(s_receipt["inputs"])
    new = is_.pop("pay_by_size", None)
    if ir != is_ or new is None or "pay_by_size" in ir:
        bad.append("inputs")
    if KEY in r_receipt or KEY not in s_receipt:
        bad.append(KEY)
    orr = {k: v for k, v in r_receipt["output"].items() if k not in OUTPUT_MAY_DIFFER}
    oss = {k: v for k, v in s_receipt["output"].items() if k not in OUTPUT_MAY_DIFFER}
    if orr != oss:
        bad.append("output (other than sha256 and weighted paybill)")
    rel = _rel(
        float(s_receipt["output"]["weighted_paybill_gbp"]),
        float(r_receipt["output"]["weighted_paybill_gbp"]),
    )
    if rel > TIGHT:
        bad.append(f"output.weighted_paybill_gbp (relative {rel})")
    hr, hs = r_receipt["uk_firm_headcount"], s_receipt["uk_firm_headcount"]
    for sub in set(hr) | set(hs):
        if sub == "paybill_vs_bpe_employees_x_ashe_mean":
            rel = _rel(float(hs[sub]), float(hr[sub]))
            if rel > TIGHT:
                bad.append(f"uk_firm_headcount.{sub} (relative {rel})")
        elif hr.get(sub) != hs.get(sub):
            bad.append(f"uk_firm_headcount.{sub}")
    for key in ("uk_firm_paybill_in_frame", "uk_firm_paybill_anchor"):
        rel = _numeric_rel(r_receipt[key], s_receipt[key])
        if rel is None or rel > TIGHT:
            bad.append(f"{key} (relative {rel})")
    diffs = _leaf_diffs(
        r_receipt["uk_firm_pay_distribution"], s_receipt["uk_firm_pay_distribution"]
    )
    if any("paybill" not in d for d in diffs):
        bad.append("uk_firm_pay_distribution (a non-paybill field)")
    for path in _leaf_diffs(r_receipt[TAKEUP], s_receipt[TAKEUP]):
        parts = path.strip("/").split("/")
        if (
            parts[0] not in TAKEUP_MAY_DIFFER
            or (
                parts[0] == "bands"
                and (len(parts) < 3 or parts[2] not in TAKEUP_BAND_MAY_DIFFER)
            )
            or (
                parts[0] == "rule_claimants_ineligible_weighted"
                and (len(parts) < 2 or parts[1] not in TAKEUP_INELIGIBLE_MAY_DIFFER)
            )
        ):
            bad.append(f"{TAKEUP}{path}")
    return {"holds": not bad, "detail": bad}


def p8(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    d_ref: dict,
    d_step: dict,
    s_ref: dict,
    s_step: dict,
    exp: dict,
) -> dict[str, Any]:
    u = u_mask(ref)
    w = _w(ref)
    detail: dict[str, Any] = {}
    u_ok = bool(
        np.array_equal(
            ref[PAYBILL].to_numpy(np.float64)[u], step[PAYBILL].to_numpy(np.float64)[u]
        )
    )
    for name in (
        "firm_employer_ni_before_allowance",
        "firm_employer_ni",
        "apprenticeship_levy",
    ):
        u_ok &= bool(np.array_equal(d_ref[name][u], d_step[name][u]))
    detail["U paybill, NIC before and after EA, levy identical (S9)"] = u_ok
    if set(d_ref) != set(d_step) or not set(DOUBLES_MAY_DIFFER) <= set(d_ref):
        detail["doubles outputs: same names"] = False
    moved = sorted(
        name
        for name in d_ref
        if name not in DOUBLES_MAY_DIFFER
        and not np.array_equal(d_ref[name], d_step.get(name))
    )
    detail["every doubles output but the 8 pay outputs identical"] = not moved
    if moved:
        detail["doubles outputs that moved"] = moved
    total = s_ref["all"]["nic before EA"]
    delta = s_step["all"]["nic before EA"] - total
    detail["delta NIC before EA equals stage 0's (1e-9 of the total)"] = abs(
        delta - exp["delta NIC before EA"]
    ) <= TOL * abs(total)
    worst = 0.0
    for s, v in s_ref["nic before EA by section"].items():
        dsec = s_step["nic before EA by section"][s] - v
        worst = max(worst, abs(dsec - exp["delta NIC before EA by section"][s]))
    detail["delta NIC before EA by section equals stage 0's (1e-9 of the total)"] = (
        worst <= TOL * abs(total)
    )
    d_after = s_step["all"]["nic"] - s_ref["all"]["nic"]
    d_ea = s_step["all"]["EA"] - s_ref["all"]["EA"]
    detail["delta NIC after EA = delta before - delta EA (1e-9 of the total)"] = abs(
        d_after - (delta - d_ea)
    ) <= TOL * abs(s_step["all"]["nic"])
    dpay = step[PAYBILL].to_numpy(np.float64) - ref[PAYBILL].to_numpy(np.float64)
    bound = LEVY_RATE * math.fsum(w * np.abs(dpay))
    d_levy = s_step["all"]["levy"] - s_ref["all"]["levy"]
    detail["|delta levy| <= 0.005 x sum w |delta paybill|"] = abs(d_levy) <= bound
    return {
        "holds": all(v for v in detail.values() if isinstance(v, bool)),
        "u_holds": u_ok,
        "detail": detail,
        "delta NIC before EA / total": abs(delta) / total,
    }


def p9(tax_ref: dict, t4a_record: dict) -> dict[str, Any]:
    """``ref``'s tax totals equal T4a ``step``'s, by key, at 1e-9 (N7).

    No absolute escape: a zero total must be zero. ``totals`` and every
    ``components`` section are tied key by key.
    """

    bad = []
    for key, entry in t4a_record["totals"].items():
        mine = tax_ref["totals"].get(key, {}).get("value")
        theirs = entry["value"]
        if (mine is None) != (theirs is None) or (
            theirs is not None and _rel(float(mine), float(theirs)) > TOL
        ):
            bad.append(f"totals.{key}")
    for section, values in t4a_record["components"].items():
        mine_section = tax_ref["components"].get(section)
        if mine_section is None or set(mine_section) != set(values):
            bad.append(f"components.{section} (keys)")
            continue
        for key, value in values.items():
            rel = _numeric_rel(mine_section[key], value)
            if rel is None or rel > TOL:
                bad.append(f"components.{section}.{key}")
    return {"holds": not bad, "detail": bad}


# --- figures, ranges, unexpected (sections 9-11, 15) ---------------------------------


def seed_figures(
    ref, step, s_receipt, source, tax_ref, tax_step, s_ref, s_step, lc, exp, guard_ref
) -> dict[str, Any]:
    rec = s_receipt[KEY]
    w = _w(ref)
    ks = [e["k"] for e in rec["groups"].values()]
    below_r = math.fsum(w * ref[BELOW_PAY].to_numpy(np.float64))
    below_s = math.fsum(w * step[BELOW_PAY].to_numpy(np.float64))
    guard_s = float(
        s_receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
    )
    ea_r, ea_s = tax_ref["components"]["ea"], tax_step["components"]["ea"]
    take = s_receipt[TAKEUP]
    return {
        "phi min over K (†)": rec["phi_min"],
        "phi max over K (†)": rec["phi_max"],
        "k_g min (†)": min(ks),
        "k_g max (†)": max(ks),
        "largest group residual (relative)": max(
            abs(e["residual"]) for e in rec["groups"].values()
        ),
        "|total paybill step / ref - 1|": abs(
            s_step["all"]["paybill"] / s_ref["all"]["paybill"] - 1
        ),
        "|guard step / ref - 1|": abs(guard_s / guard_ref - 1),
        "|NIC before EA step / ref - 1|": abs(
            s_step["all"]["nic before EA"] / s_ref["all"]["nic before EA"] - 1
        ),
        "EA cost step - ref (£) (†)": ea_s["cost"] - ea_r["cost"],
        "EA mean per claimant step - ref (£) (†)": ea_s["mean_per_claimant"]
        - ea_r["mean_per_claimant"],
        "ea.claimants / HMRC": ea_s["claimants"] / HMRC_CLAIMANTS,
        "50+ weighted claimants": _band_claimants(take, POOLED_BAND),
        "levy (non-U) step - ref (£) (†)": s_step["non-U"]["levy"]
        - s_ref["non-U"]["levy"],
        "below-threshold paybill step / ref": below_s / below_r,
        "fixture E4 worst window range": source.checks["E4"]["worst"],
        "fixture E5 worst path range": max(
            e["range"] for e in uk_firm_pay_by_size_reports(source)["E5"].values()
        ),
        "U levy": s_step["U"]["levy"],
        "U levy, ref": s_ref["U"]["levy"],
        "implied NIC rate on paybill (ref, step)": [
            tax_ref["components"]["nic"]["implied_rate_on_paybill"],
            tax_step["components"]["nic"]["implied_rate_on_paybill"],
        ],
        "rows differing": lc["rows differing"],
        "rows in locus": lc["rows in locus"],
        "splits": {"ref": s_ref, "step": s_step},
        "cut A": {
            "ref": cut_ratios(ref, source, "A"),
            "step": cut_ratios(step, source, "A"),
        },
        "cut B": {
            "ref": cut_ratios(ref, source, "B"),
            "step": cut_ratios(step, source, "B"),
        },
        "sealed directions (stage 0)": exp["sealed directions"],
        "guard": guard_s,
        "guard, ref": guard_ref,
    }


def range_rows(seed: int, f: dict) -> list[dict[str, Any]]:
    return [_range_row(seed, name, f[name], rng) for name, rng in FIGURE_RANGES.items()]


def unexpected_items(seed: int, f: dict, lc: dict, exp: dict) -> list[str]:
    items = []
    for c in MUST_CHANGE:
        if lc["rows differing"][c] == 0:
            items.append(f"seed {seed}: listed column {c} did not change")
    lo, hi = UNEXPECTED_FACTOR
    for name in (
        "phi min over K (†)",
        "phi max over K (†)",
        "k_g min (†)",
        "k_g max (†)",
    ):
        if f[name] is not None and not lo <= f[name] <= hi:
            items.append(f"seed {seed}: {name} {f[name]} outside [0.25, 4.0]")
    built = {
        "delta levy (non-U)": f["splits"]["step"]["non-U"]["levy"]
        - f["splits"]["ref"]["non-U"]["levy"],
        "delta EA": f["splits"]["step"]["all"]["EA"] - f["splits"]["ref"]["all"]["EA"],
        "delta NIC after EA": f["splits"]["step"]["all"]["nic"]
        - f["splits"]["ref"]["all"]["nic"],
    }
    for name, value in built.items():
        if int(np.sign(value)) != exp["sealed directions"][name]["sign"]:
            items.append(f"seed {seed}: sealed direction reversed: {name}")
    return items


# --- P11 ------------------------------------------------------------------------------


def _column_diff(check: Path) -> list[str] | None:
    files = sorted(check.glob("*columns_changed*.json"))
    if not files:
        return None
    value = json.loads(files[0].read_text())
    if isinstance(value, dict):
        value = value.get("columns", value.get("changed", list(value)))
    return sorted(str(c) for c in value)


def p11(builds: Path, out: dict) -> dict[str, Any]:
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
        step_check = builds / f"seed{seed}" / "step" / "check"
        ref_check = builds / f"seed{seed}" / "ref" / "check"
        entry: dict[str, Any] = {"doubles": doubles.get(seed)}
        if not step_check.exists() or "missing" in (doubles.get(seed) or {}):
            entry["missing"] = True
            per_seed[seed] = entry
            continue
        diff = _column_diff(step_check)
        entry["column diff"] = (
            "by hand (parent): the check wrote no *columns_changed*.json"
            if diff is None
            else {
                "columns": diff,
                "unlisted": [c for c in diff if c not in LISTED_COLUMNS],
            }
        )
        must: dict[str, Any] = {}
        if ref_check.exists():
            for name, pin in zip(
                ("public_split.json", "baseline_by_section.csv"),
                T4A_STEP_CHECK[seed],
                strict=True,
            ):
                path = ref_check / name
                must[f"ref/check/{name} equals T4a step's"] = (
                    path.exists() and sha256_file(path) == pin
                )
            a, b = (
                ref_check / "weight_diagnostics.json",
                step_check / "weight_diagnostics.json",
            )
            must["weight_diagnostics.json identical"] = (
                a.exists() and b.exists() and a.read_bytes() == b.read_bytes()
            )
            br = json.loads((ref_check / "results.json").read_text())["baseline"]
            bs = json.loads((step_check / "results.json").read_text())["baseline"]
            for key in (
                "firm_vat",
                "corporation_tax",
                "bank_surcharge",
                "firm_business_rates",
            ):
                must[f"{key} identical"] = _close(float(br[key]), float(bs[key]), TIGHT)
            for key in ("firm_paybill", "firm_employer_ni_before_allowance"):
                must[f"{key} within 1e-6"] = (
                    _rel(float(bs[key]), float(br[key])) <= 1e-6
                )
        else:
            must["ref/check present"] = False
        entry["must not move"] = must
        entry["U figures"] = "by the doubles (P8); the check splits public bodies only"
        entry["compare.md kept"] = (step_check / "compare.md").exists()
        d = doubles[seed]
        entry["above 1e-6 (unexpected)"] = d.get("above_1e-6")
        entry["holds"] = (
            bool(d["holds"])
            and (diff is None or not entry["column diff"]["unlisted"])
            and all(must.values())
            and entry["compare.md kept"]
        )
        entry["column diff by hand"] = diff is None
        per_seed[seed] = entry
    return per_seed


# --- output ---------------------------------------------------------------------------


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
        return f"{x:,.5f}" if abs(x) < 1000 else f"{x:,.0f}"
    if isinstance(x, int | np.integer):
        return f"{int(x):,}"
    return str(x)


WITHHELD = "(figure withheld: a P condition failed)"


def _withhold(value: Any) -> Any:
    """Every float in a P entry replaced (bools, ints and names are kept)."""

    if isinstance(value, dict):
        return {k: _withhold(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_withhold(v) for v in value]
    if isinstance(value, float | np.floating):
        return WITHHELD
    return value


def strip_figures(out: dict) -> None:
    """After a failed R or P condition no figure is printed (OS73 item 5; B3).

    Drops every figure block, the coverage and the source values; resets the
    unexpected list to stage 0's sealed list; and drops the measured figures
    held in P entries (every float), so only pass/fail detail, counts and
    names remain.
    """

    for key in (
        "figures",
        "T",
        "ranges",
        "taxes",
        "records",
        "public Q artefacts",
        "coverage",
        "source",
    ):
        out.pop(key, None)
    out["unexpected"] = list(out.get("stage 0 unexpected", []))
    for seed, entries in out.get("P", {}).items():
        out["P"][seed] = _withhold(entries)


def render(out: dict) -> str:
    title = "# UK firm tier 2 step T5: pay level by employer size"
    if out.get("variant"):
        title += f" ({out['variant']})"
    lines = [title, ""]
    lines += [
        f"- commit: {out.get('commit')}",
        f"- status: **{out.get('status')}**",
    ]
    if out.get("variant"):
        lines += [
            "- the pre-registered T5: not run (S3, E4 at 50_99), final (OS112)",
            f"- window-unstable bands: {out.get('window_unstable')}",
            f"- condition V (sealed at stage 0): {out.get('V (sealed at stage 0)')}",
        ]
    lines.append("")
    lines += ["## Conditions", "", f"- R7: {out['R7']['holds']}"]
    if not out["R7"]["holds"]:
        lines.append(f"  - {json.dumps(_jsonable(out['R7']))}")
    for stop in out.get("stops", []):
        lines.append(f"- stop: {stop}")
    for seed, p in out.get("P", {}).items():
        for name, v in p.items():
            lines.append(f"- seed {seed} {name}: {v['holds']}")
            if not v["holds"] or name in ("P1", "P5", "P8"):
                lines.append(
                    f"  - {json.dumps(_jsonable(v.get('detail')), default=str)[:4000]}"
                )
    if "P11" in out:
        lines += ["", "## P11 (policyengine-uk check)", ""]
        lines.append(
            f"```\n{json.dumps(_jsonable(out['P11']), indent=1, default=str)[:8000]}\n```"
        )
    if "T" not in out:
        if "unexpected" in out:
            lines += ["", "## Unexpected", ""]
            lines += [f"- {u}" for u in out["unexpected"]] or ["- none"]
        return "\n".join(lines) + "\n"
    lines += ["", "## The source", ""]
    lines.append(f"- rho: {json.dumps(_jsonable(out['source']['rho']))}")
    lines.append(f"- E1-E4: {json.dumps(_jsonable(out['source']['E1-E4']))}")
    lines.append(f"- E5-E7: {json.dumps(_jsonable(out['source']['E5-E7']))}")
    lines += ["", "## Class T", "", "| seed | line | ref | step | margin | passes |"]
    lines.append("|---|---|---|---|---|---|")
    for seed, t in out["T"].items():
        for name, v in t.items():
            if name == "passes":
                continue
            lines.append(
                f"| {seed} | {name} | {_f(v['ref'])} | {_f(v['step'])} | "
                f"{_f(v['margin'])} | {v['passes']} |"
            )
    lines += ["", "## Per-band ratios r-hat (cut A, then cut B)", ""]
    for seed, f in out["figures"].items():
        for cut in ("cut A", "cut B"):
            lines.append(
                f"- seed {seed} {cut}: ref {json.dumps(_jsonable(f[cut]['ref']))}; "
                f"step {json.dumps(_jsonable(f[cut]['step']))}"
            )
    lines += ["", "## The record (read by key)", ""]
    for seed, rec in out["records"].items():
        lines.append(
            f"- seed {seed}: k_rows {rec['k_rows']}, changed_rows {rec['changed_rows']}, "
            f"u_rows {rec['u_rows']}; phi_min {rec['phi_min']} (source_firm_id "
            f"{rec.get('phi_min_source_firm_id')}), phi_max {rec['phi_max']} "
            f"(source_firm_id {rec.get('phi_max_source_firm_id')})"
        )
        for g, e in rec["groups"].items():
            lines.append(
                f"  - groups.{g}: k {e['k']:.6f}, k_rows {e['k_rows']}, "
                f"paybill_before {e['paybill_before']:,.0f}, paybill_after "
                f"{e['paybill_after']:,.0f}, residual {e['residual']:.2e}"
            )
        for b, e in rec["bands"].items():
            lines.append(
                f"  - bands.{b}: rho {e['rho']:.5f}, k_rows {e['k_rows']}, "
                f"k_weighted_employees {e['k_weighted_employees']:,.0f}, phi "
                f"[{e['phi_min']}, {e['phi_max']}]"
            )
    lines += ["", "## Columns (section 9)", ""]
    for seed, f in out["figures"].items():
        lines.append(
            f"- seed {seed}: rows differing {f['rows differing']}; rows in locus "
            f"{f['rows in locus']}"
        )
    lines += ["", "## Ranges (section 11)", ""]
    lines += [
        "| seed | figure | value | range | in range | outside twice |",
        "|---|---|---|---|---|---|",
    ]
    for r in out["ranges"]:
        lines.append(
            f"| {r['seed']} | {r['figure']} | {_f(r['value'])} | {r['range']} | "
            f"{r['in_range']} | {r['outside_twice']} |"
        )
    lines += ["", "## Splits (doubles)", ""]
    for seed, f in out["figures"].items():
        for build in ("ref", "step"):
            sp = f["splits"][build]
            for g in ("all", "U", "non-U", "public bodies (4-6)", "status 4"):
                lines.append(
                    f"- seed {seed} {build} {g}: "
                    + ", ".join(f"{k} {_f(v)}" for k, v in sp[g].items())
                )
        lines.append(
            f"- seed {seed}: implied NIC rate on paybill (ref, step) "
            f"{f['implied NIC rate on paybill (ref, step)']}"
        )
        lines.append(
            f"- seed {seed}: sealed directions (stage 0) "
            f"{json.dumps(_jsonable(f['sealed directions (stage 0)']))}"
        )
    lines += ["", "## Tax totals (step against ref = T4a step)", ""]
    lines += ["| seed | total | ref | step | step / ref |", "|---|---|---|---|---|"]
    for seed, taxes in out["taxes"].items():
        for key, entry in taxes["step"]["totals"].items():
            r = taxes["ref"]["totals"][key]["value"]
            s = entry["value"]
            ratio = s / r if (r not in (None, 0) and s is not None) else None
            lines.append(f"| {seed} | {key} | {_f(r)} | {_f(s)} | {_f(ratio)} |")
    lines += ["", "## Four-way split and top band (T4's renderers)", ""]
    for seed, extra in out.get("coverage", {}).items():
        lines.append(
            f"- seed {seed} four_way_split: {json.dumps(_jsonable(extra['four_way_split']), default=str)[:3000]}"
        )
        lines.append(
            f"- seed {seed} public_split: {json.dumps(_jsonable(extra['public_split']), default=str)[:3000]}"
        )
    lines += ["", "## Public Q artefacts (OS77; no line reads them)", ""]
    for seed, a in out["public Q artefacts"].items():
        lines.append(f"- seed {seed}: {json.dumps(_jsonable(a))}")
    lines += ["", "## Surprises (outside range)", ""]
    surprises = [r for r in out["ranges"] if not r["in_range"]]
    lines += [
        f"- seed {r['seed']}: {r['figure']} = {_f(r['value'])} (range {r['range']})"
        for r in surprises
    ] or ["- none"]
    lines += ["", "## Unexpected", ""]
    lines += [f"- {u}" for u in out["unexpected"]] or ["- none"]
    lines += ["", "## Builds", ""]
    for k, v in out.get("provenance", {}).get("builds", {}).items():
        lines.append(f"- {k}: {v.get('seconds')} s, sha256 {v.get('sha256')}")
    return "\n".join(lines) + "\n"


def _write(out_dir: Path, out: dict) -> str:
    report = render(out)
    (out_dir / "pay_by_size_report.md").write_text(report)
    (out_dir / "pay_by_size_results.json").write_text(
        json.dumps(_jsonable(out), indent=2, default=str) + "\n"
    )
    return report


# --- the build mode --------------------------------------------------------------------


def run_builds(args: argparse.Namespace) -> int:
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
    if args.post_hoc_t5ph:
        out["variant"] = POST_HOC
    print(f"commit {commit}", file=sys.stderr)
    if not out["R7"]["holds"]:
        out["status"] = "R7 fails"
        out["exit"] = 2
        print(_write(out_dir, out))
        return 2
    expected_path = args.expected or args.builds / "report" / "expected.json"
    if not expected_path.is_file():
        print(f"refused: no stage 0 expected.json at {expected_path}", file=sys.stderr)
        return 2
    expected_sha = sha256_file(expected_path)
    expected = json.loads(expected_path.read_text())
    stem = "tier2-T5ph" if args.post_hoc_t5ph else "tier2-T5"
    notes_copy = args.notes / f"{stem}-expected.json" if args.notes else None
    notes_sha = (
        sha256_file(notes_copy)
        if notes_copy is not None and notes_copy.is_file()
        else None
    )
    out["stage 0 unexpected"] = list(expected.get("unexpected", []))
    expected_meta = {"sha256": expected_sha, "time": expected["written"]}
    provenance_path = args.builds / "report" / "provenance.json"
    if args.report_only:
        if not provenance_path.exists():
            print("refused: no provenance.json", file=sys.stderr)
            return 2
        provenance = json.loads(provenance_path.read_text())
    else:
        made = make_builds(
            args.builds,
            args.seeds,
            commit,
            args.pay_by_size_dir,
            expected_meta,
            args.post_hoc_t5ph,
        )
        provenance = made["provenance"]
        out["stops"] += made["stops"]
    out["provenance"] = provenance
    recorded_sha = provenance.get("expected.json", {}).get("sha256")

    def stop(message: str) -> int:
        out["stops"].append(message)
        out["status"] = not_run_status(args.post_hoc_t5ph)
        out["exit"] = 2
        strip_figures(out)
        print(_write(out_dir, out))
        return 2

    if out["stops"]:
        return stop("build stops")
    try:
        sources = read_sources(args.pay_by_size_dir, args.post_hoc_t5ph)
    except (FileNotFoundError, ValueError) as error:
        return stop(f"S2: {error}")
    if sha256_file(args.t4a_results) != T4A_RESULTS_SHA256:
        return stop(f"{args.t4a_results} differs from its pin")
    t4a = json.loads(args.t4a_results.read_text())
    source = sources["pay_by_size"]

    loaded: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        p: dict[str, Any] = {}
        out["P"][seed] = p
        try:
            ref, r_receipt, r_sha, r_rsha = load(args.builds / f"seed{seed}" / "ref")
            step, s_receipt, s_sha, _ = load(args.builds / f"seed{seed}" / "step")
        except FileNotFoundError as error:
            return stop(f"seed {seed}: missing build: {error}")
        for name, sha in (("ref", r_sha), ("step", s_sha)):
            known = provenance["builds"].get(f"{seed}/{name}", {}).get("sha256")
            if known != sha:
                return stop(f"seed {seed} {name}: sha256 not in provenance.json")
        p["P1"] = p1(seed, ref, r_receipt, r_sha, r_rsha, args.t4a_builds)
        if not p["P1"]["holds"]:
            return stop(f"seed {seed}: S1 (P1)")
        p["P2"] = p2(ref, step, r_receipt, s_receipt)
        if not p["P2"]["holds"]:
            return stop(f"seed {seed}: S6 (P2)")
        p["P3"] = p3(ref, step)
        if not p["P3"]["holds"]:
            return stop(f"seed {seed}: S7 (P3)")
        rows_file = expected["per-row files"][str(seed)]
        rows_path = expected_path.parent / rows_file["file"]
        if sha256_file(rows_path) != rows_file["sha256"]:
            return stop(f"seed {seed}: S8 (stage 0 per-row file differs from its pin)")
        rows = pd.read_parquet(rows_path)
        phi = rows["phi"].to_numpy(np.float64)
        lc = locus_violations(ref, step, phi, sources["pay_distribution"])
        p["P4"] = {
            "holds": lc["holds"],
            "detail": {
                "rows outside the locus": {k: v for k, v in lc["outside"].items() if v},
                "exact": lc["exact"],
            },
        }
        if not lc["holds"]:
            stop_name = (
                "S9 (a U row differs)"
                if not lc["exact"]["no U row differs in any column"]
                else "S8 (P4)"
            )
            return stop(f"seed {seed}: {stop_name}")
        loaded[seed] = {
            "ref": ref,
            "step": step,
            "r_receipt": r_receipt,
            "s_receipt": s_receipt,
            "loci": lc,
            "rows": rows,
        }

    # Phase 1 (B3): every P condition for every seed, before any figure.
    for seed, run in loaded.items():
        p = out["P"][seed]
        ref, step = run["ref"], run["step"]
        r_receipt, s_receipt = run["r_receipt"], run["s_receipt"]
        if KEY not in s_receipt:
            return stop(f"seed {seed}: no record on step")
        exp = expected["seeds"][str(seed)]
        d_ref, d_step = uk_firm_tax_doubles(ref), uk_firm_tax_doubles(step)
        s_ref, s_step = splits(ref, d_ref), splits(step, d_step)
        tax_ref, tax_step = _taxes(ref), _taxes(step)
        take_ref, take_step = r_receipt[TAKEUP], s_receipt[TAKEUP]
        missing = t_inputs_missing(take_ref, take_step)
        if missing:
            return stop(f"seed {seed}: a T-line input is missing: {missing}")
        t = t_lines(
            cut_ratios(ref, source, "A"),
            cut_ratios(step, source, "A"),
            tax_ref,
            tax_step,
            take_ref,
            take_step,
        )
        p["P5"] = p5(
            seed,
            step,
            s_receipt,
            expected,
            (expected_sha, recorded_sha, notes_sha),
            run["rows"],
            tax_step,
            t,
        )
        p["P6"] = p6(
            ref, step, s_receipt[KEY], sources["paybill"], r_receipt, s_receipt
        )
        p["P7"] = p7(r_receipt, s_receipt, step, args.post_hoc_t5ph)
        p8_out = p8(ref, step, d_ref, d_step, s_ref, s_step, exp)
        p["P8"] = p8_out
        if not p8_out["u_holds"]:
            return stop(f"seed {seed}: S9 (U's paybill, NIC or levy changed)")
        p["P9"] = p9(tax_ref, t4a["taxes"][str(seed)]["step"])
        p["P10"] = p10(args.pay_by_size_dir, source)
        run.update(
            exp=exp,
            d_step=d_step,
            s_ref=s_ref,
            s_step=s_step,
            tax_ref=tax_ref,
            tax_step=tax_step,
            t=t,
        )

    all_hold = all(v["holds"] for p in out["P"].values() for v in p.values())
    if not all_hold:
        # N11: section 14's stop labels.
        labels = {"P5": "S8", "P6": "S9", "P7": "S9", "P8": "S9"}
        for seed, p in out["P"].items():
            for name, v in p.items():
                if not v["holds"]:
                    out["stops"].append(
                        f"seed {seed}: {labels.get(name, 'not run')} ({name})"
                    )
        out["status"] = not_run_status(args.post_hoc_t5ph)
        out["exit"] = 2
        strip_figures(out)
        print(_write(out_dir, out))
        return 2

    # Phase 2: every P holds on every seed; now the figures.
    top_band_inputs = {
        "table12": pd.read_csv(
            TABLE12, dtype={"industry_group": str, "employment_band": str}
        ),
        "pins": dict(read_uk_firm_public_sector_source(PUBLIC_DIR).headcount),
    }
    out["unexpected"] = list(out["stage 0 unexpected"])
    out["taxes"], out["records"], out["figures"], out["T"], out["ranges"] = (
        {},
        {},
        {},
        {},
        [],
    )
    out["public Q artefacts"], out["coverage"] = {}, {}
    out["source"] = {
        "rho": dict(source.rho),
        "E1-E4": _jsonable(dict(source.checks)),
        "E5-E7": uk_firm_pay_by_size_reports(source),
    }
    for seed, run in loaded.items():
        ref, step, s_receipt = run["ref"], run["step"], run["s_receipt"]
        r_receipt, exp, t = run["r_receipt"], run["exp"], run["t"]
        guard_ref = float(
            r_receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
        )
        f = seed_figures(
            ref,
            step,
            s_receipt,
            source,
            run["tax_ref"],
            run["tax_step"],
            run["s_ref"],
            run["s_step"],
            run["loci"],
            exp,
            guard_ref,
        )
        rows_out = range_rows(seed, f)
        out["figures"][seed] = f
        out["T"][seed] = t
        out["ranges"] += rows_out
        out["records"][seed] = s_receipt[KEY]
        out["taxes"][seed] = {"ref": run["tax_ref"], "step": run["tax_step"]}
        out["public Q artefacts"][seed] = public_q_artefacts(step, run["d_step"])
        v = coverage.coverage_values(step)
        out["coverage"][seed] = {
            "four_way_split": coverage.four_way_split(v),
            "public_split": coverage.public_split(v),
            "top_band": coverage.top_band_table(
                v,
                top_band_inputs["table12"],
                top_band_inputs["pins"],
                s_receipt.get("uk_firm_legal_status_counts"),
            ),
        }
        out["unexpected"] += unexpected_items(seed, f, run["loci"], exp)
        out["unexpected"] += [
            f"seed {seed}: {r['figure']} = {_f(r['value'])} outside twice {r['range']}"
            for r in rows_out
            if r["outside_twice"]
        ]

    passes = {seed: t["passes"] for seed, t in out["T"].items()}
    lines = [name for name in next(iter(out["T"].values())) if name != "passes"]
    for line in lines:
        values = {seed: t[line]["passes"] for seed, t in out["T"].items()}
        if len(set(values.values())) > 1:
            out["unexpected"].append(f"seeds disagree on {line}: {values}")
    v_holds = expected.get("V holds on every seed")
    if args.post_hoc_t5ph:
        out["variant"] = POST_HOC
        out["window_unstable"] = list(source.window_unstable)
        # PH-N3: the sealed top-level V must agree with its seeds.
        per_seed = [
            expected["seeds"][str(seed)].get("V", {}).get("holds")
            for seed in args.seeds
        ]
        consistent = isinstance(v_holds, bool) and all(x is v_holds for x in per_seed)
        if not consistent:
            out["unexpected"].append(
                "the sealed V disagrees with its seeds; V not True"
            )
            v_holds = None
        out["V (sealed at stage 0)"] = v_holds
    passed, out["status"] = builds_outcome(
        args.post_hoc_t5ph, all(passes.values()), v_holds
    )
    if set(args.seeds) != set(SEEDS):
        out["status"] += f" (seeds {sorted(args.seeds)}, not the pre-registered 42-44)"
    out["exit"] = 0 if passed else 3

    if args.peuk_check:
        out["P11"] = p11(args.builds, out)
        entries = out["P11"].values()
        for seed, e in out["P11"].items():
            if e.get("above 1e-6 (unexpected)"):
                out["unexpected"].append(
                    f"seed {seed}: policyengine-uk residual above 1e-6: "
                    f"{e['above 1e-6 (unexpected)']}"
                )
        name = "T5-ph" if args.post_hoc_t5ph else "T5"
        tag = " (post hoc)" if args.post_hoc_t5ph else ""
        if any(e.get("missing") for e in entries):
            out["status"] = (
                f"{name} judged on the doubles{tag}; not verified by policyengine-uk "
                f"on step (F2); class T: {'passes' if passed else 'fails'}"
            )
        elif not all(e["holds"] for e in entries):
            out["status"] = f"P11 fails ({name})"
            out["exit"] = 2
        elif passed:
            by_hand = any(e["column diff by hand"] for e in entries)
            out["status"] = f"{name} passes{tag}" + (
                " (P11 column diff by hand, parent)" if by_hand else ""
            )
        else:
            out["status"] = (
                f"{name} fails{tag}: a class T line or condition V (P11 holds)"
            )

    print(_write(out_dir, out))
    return out["exit"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--expect", action="store_true", help="stage 0 (section 7)")
    parser.add_argument("--t4a-builds", type=Path, default=T4A_BUILDS)
    parser.add_argument("--builds", type=Path)
    parser.add_argument("--t4a-results", type=Path)
    parser.add_argument("--notes", type=Path, default=NOTES)
    parser.add_argument("--pay-by-size-dir", type=Path, default=PAY_BY_SIZE_DIR)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--peuk-check", action="store_true")
    parser.add_argument(
        "--post-hoc-t5ph",
        action="store_true",
        help="T5-ph (post hoc, after S3): E4 a report; condition V at stage 0",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        print("stop (error): bad arguments", file=sys.stderr)
        return 2
    if args.expect and args.out is None:
        print("stop (error): --expect needs --out", file=sys.stderr)
        return 2
    if not args.expect and (args.builds is None or args.t4a_results is None):
        print(
            "stop (error): the build mode needs --builds and --t4a-results",
            file=sys.stderr,
        )
        return 2
    mode = "expect" if args.expect else "builds"
    try:
        return run_expect(args) if args.expect else run_builds(args)
    except Exception as error:  # noqa: BLE001 - exits are 0, 2 or 3 only
        print(
            f"stop (error): {type(error).__name__} at {mode}: {error}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
