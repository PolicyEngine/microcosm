#!/usr/bin/env python3
"""Fit report for UK firm tier 2 step T4a: public headcount by industry (pre-registered).

Follows the T4a pre-registration (notes folder,
``tier2-T4a-public-headcount-preregistration.md``; Opus, standing in for
Fable). Two modes.

``--expect`` (stage 0, section 7) never builds. Per seed it reads T3's kept
``step`` build (pinned by sha256), recovers the pre-rescale headcount of every
status 5 and 6 row as ``round(ons_employment / f_s)`` (exact for ``f_s > 2``),
runs the T4a rule on it exactly, and writes the expected table's figures to
``expected.json``: every headcount, the record, placement, paybill, the guard,
and NIC and levy. It prints the file's sha256 and UTC time and copies it into
the notes folder. Exit 0: written, T1 and T2 hold; 3: written, T1 or T2
fails; 2: a stop (S2-S5).

The build mode builds, per seed (42, 43, 44), ``ref`` (T3's ``step`` recipe)
and ``step`` (plus ``public_headcount_by_industry_dir``), keeps both, then
checks, in order: R7; P1 (``ref`` equals T3's ``step`` byte for byte, or F3);
P2-P4 before anything else on ``step`` (P3 is the catch-all: any unlisted
column that differs is a stop); P5 (ties to stage 0); P6-P10; then the class
T lines, section 9's table, section 11's ranges, the tax totals beside T3's
``step``, the guard beside stage 0's and T6's projection, surprises and
unexpected items. ``--peuk-check`` (after the policyengine-uk hand-off)
evaluates P11.

Both modes refuse to run unless the working tree has no uncommitted change
under ``packages/`` or ``tools/``. The build mode refuses to build without
``expected.json`` and requires its time to precede the first build's start;
it writes ``<builds>/report/provenance.json`` (commit, build times, parquet
sha256, ``expected.json``'s sha256 and time). ``--report-only`` refuses a
build whose sha256 is not there.

Exit codes (build mode): 0, every R and P condition holds and T4a passes; 2,
an R or P condition fails or a stop fired (no figure printed beyond what the
stop requires); 3, the conditions hold and a class T line fails. The guard
does not change the exit code.

Usage::

    uv run python tools/report_uk_firm_public_headcount_by_industry.py --expect \\
        --t3-builds /Users/vahid/firm-engine-plan/work/builds/T3 \\
        --out /Users/vahid/firm-engine-plan/work/builds/T4a/report
    uv run python tools/report_uk_firm_public_headcount_by_industry.py \\
        --builds /Users/vahid/firm-engine-plan/work/builds/T4a \\
        --t3-results <notes>/tier2-T3-tool-results-peuk.json \\
        [--seeds 42 43 44] [--report-only] [--peuk-check]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
from microcosm.build.uk_runtime.firm_headcount import uk_firm_employee_size_bands
from microcosm.build.uk_runtime.firm_pay_distribution import (
    assign_uk_firm_pay_below_secondary_threshold,
    read_uk_firm_pay_distribution_source,
)
from microcosm.build.uk_runtime.firm_paybill import (
    assign_uk_firm_paybill,
    read_uk_firm_paybill_source,
)
from microcosm.build.uk_runtime.firm_public_headcount_by_industry import (
    UK_FIRM_PUBLIC_INDUSTRY_CLASS_ORDER,
    UK_FIRM_PUBLIC_INDUSTRY_FILE,
    read_uk_firm_public_industry_source,
    uk_firm_public_headcount_by_industry_headcounts,
)
from microcosm.build.uk_runtime.firm_public_sector import (
    read_uk_firm_public_sector_source,
    scale_uk_firm_public_sector_employment,
)
from microcosm.build.uk_runtime.firm_rti_section_check import read_uk_firm_rti_section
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

KEY = "uk_firm_public_headcount_by_industry"
BASE_COMMIT = "a865d1202"
SEEDS = (42, 43, 44)
STATUSES = (5, 6)
CLASSES = UK_FIRM_PUBLIC_INDUSTRY_CLASS_ORDER
PINS = {5: 4_020_000.0, 6: 1_977_000.0}
TOL = 1e-9
TIGHT = 1e-12

FIXTURES = REPOSITORY_ROOT / "packages/microcosm-build/tests/fixtures/uk"
PUBLIC_DIR = FIXTURES / "firm_public_sector_2025"
INDUSTRY_DIR = FIXTURES / "firm_public_sector_industry_2025"
PAYBILL_DIR = FIXTURES / "firm_paybill_2024"
PAY_DISTRIBUTION_DIR = FIXTURES / "firm_pay_distribution_2024"
RTI_DIR = FIXTURES / "firm_rti_section_2024_25"
TABLE12 = FIXTURES / "firm_attributes_2025" / "ons_legal_status_employment.csv"
NOTES = Path(
    "/Users/vahid/Library/Application Support/Claude/side-session-notes/"
    "local_4e538c0e-d69f-46ad-b7ff-c0da069d1f20"
)
T3_BUILDS = Path("/Users/vahid/firm-engine-plan/work/builds/T3")

# Section 3: the workbook the fixture must name (P10).
WORKBOOK_SHA256 = "00f38ef61bd115ac0acc9a2351530feedd8e68f3982fd86e9a9f823311698cd2"
WORKBOOK_BYTES = 218_985

# Section 6: the allowed-change list, and what may not change (R7).
SRC = "packages/microcosm-build/src/microcosm/build"
INDUSTRY_FIXTURE = (
    "packages/microcosm-build/tests/fixtures/uk/firm_public_sector_industry_2025"
)
ALLOWED_CHANGES = (
    f"{SRC}/uk_runtime/firm_public_headcount_by_industry.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_public_headcount_by_industry.py",
    f"{INDUSTRY_FIXTURE}/ons_public_sector_employment_by_industry.csv",
    f"{INDUSTRY_FIXTURE}/ons_public_sector_employment_by_industry.csv.provenance.json",
    "tools/report_uk_firm_public_headcount_by_industry.py",
    "changelog.d/1705-uk-firm-public-headcount-by-industry.added.md",
    f"{SRC}/uk_runtime/firm_build.py",
    "tools/build_uk_firms.py",
    "tools/extract_uk_firm_public_sector_table.py",
    "docs/firm-support-plan.md",
)
MUST_NOT_CHANGE = (
    *(
        f"{SRC}/uk_runtime/{name}.py"
        for name in (
            "firm_public_sector",
            "firm_public_sector_coverage",
            "firm_legal_status_counts",
            "firm_headcount",
            "firm_paybill",
            "firm_pay_distribution",
            "firm_employment_allowance",
            "firm_employment_allowance_takeup",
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
    "tools/report_uk_firm_public_sector_coverage.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
)
# The existing Table 1 fixture's two files (R7, P10).
TABLE1_PINS = {
    "ons_public_sector_employment.csv": (
        "e8fafbefc8132178731728854db83fab2dc490d389a3504a0c75a490f3868e15"
    ),
    "ons_public_sector_employment.csv.provenance.json": (
        "8d2beb8dc8a20250ff58413361b924e77cdfd5d27c985661160b4473985a8a7a"
    ),
}

# Sections 7 and 8: T3's step build (= T4a's ref, P1), its check files, and
# the notes inputs.
T3_STEP_PARQUET = {
    42: "044ad87dcbdfef8ab2dbee916348e1ef526bf0a279717e79edc1ad6ab9789d8d",
    43: "80405835a49ff16ba5b322bc701f23c588d22c9f7afad72163596d8b0ecbd0d8",
    44: "5b7114112c661016c4f49c60d80c0df0c7245809bff7041db67f84dc3e560ecf",
}
T3_STEP_RECEIPT = {
    42: "96185fe7b1bb910d508b89a0026b9828490c560e7327b26e94e128fc4eea4538",
    43: "9876fbe728e6ffc5d02caa94944cc985530e52015bd655e3af290fd7df9af46f",
    44: "d49c57c7187467dda67cf021e720495de97fbdfb3c4842133dfa44f3c8ccbd66",
}
T3_STEP_CHECK = {  # public_split.json, baseline_by_section.csv
    42: (
        "1d133c7ce41d28a88395a6ffe00d0866296e37d9e20f43d30e66e9d02192dc44",
        "f376260e1e9584a34e6a577c0672d0a6dd9d5f4a7a29590ca6d7bd762d3914dc",
    ),
    43: (
        "b335cee5cbd7e6e6ddd4dcc05415b02393ca1dd84fb326e45a10d55c819068c9",
        "c4fc80bb379d462ca866c9b2a1b19d5e345426062abc651bdd306e0e22a2756a",
    ),
    44: (
        "99dcdf6cf3d44cdd67828f26b93ba6d0be4b4e9a15953ab602f2781cecc4669f",
        "ba673a1ba338ea2524374e0be7bac330383b9c96837ed02f059c224d9028ed20",
    ),
}
RTI_SHA256 = "bf7d432d5f1cfa6bfe27b385ca646ffb2e529b81746570c29312adc9503ee8f7"
T4_RESULTS_SHA256 = "ed70773541a2a297d36c2324f88a1c373a6a477fbd555c17a9ff4d981a8aa2f6"
T3_RESULTS_SHA256 = "8b1acd82212516479268a135f1fe06a543eeb2c79a9802acc27ea37986a6cdee"
T6_GUARD_BY_HAND = (1.232, 1.234)  # OS44
GUARD_LIMIT = 1.25

# Section 9: the 33 identical and 9 listed columns.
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
    # Status and status-derived (5).
    "ons_legal_status",
    "firm_legal_form",
    "firm_is_public_body",
    "firm_is_charity",
    "firm_is_public_sector",
    # Read from code (5).
    "firm_claims_employment_allowance",
    "firm_employment_allowance_rule_claims",
    "firm_is_single_director_company",
    "firm_taxable_trading_profit",
    "firm_qualifying_rd_expenditure",
)
LISTED_COLUMNS = (
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_paybill",
    "firm_mean_pay",
    "firm_employees_below_secondary_threshold",
    "firm_paybill_below_secondary_threshold",
    "firm_is_sme",
    "firm_rateable_value",
)
# Listed columns whose not changing is unexpected (section 9 note).
MUST_CHANGE = (
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_paybill",
    "firm_employees_below_secondary_threshold",
    "firm_paybill_below_secondary_threshold",
    "firm_rateable_value",
)
BELOW = (
    "firm_employees_below_secondary_threshold",
    "firm_paybill_below_secondary_threshold",
)

# Section 9: receipt keys that may differ (step against ref).
RECEIPT_MAY_DIFFER = (
    "output",
    "uk_firm_paybill_fallback_counts",
    "uk_firm_paybill_in_frame",
    "uk_firm_pay_distribution",
    "uk_firm_headcount",
    "uk_firm_paybill_anchor",
    "uk_firm_rateable_value",
    "uk_firm_employment_allowance_takeup",
    "config",
    "inputs",
    KEY,
)
#: Pre-build amendment (proposed to the reviewer before any Table 2 value was
#: read): rule claimants include public bodies and the take-up reasons
#: overlap, so the public rows' proxy NIC can cross the EA limit and move this
#: one overlap count. Claims, eligibility and every other leaf stay identical.
EA_TAKEUP_MAY_DIFFER = ("rule_claimants_ineligible_weighted", "proxy_nic_over_limit")
OUTPUT_MAY_DIFFER = ("sha256", "weighted_paybill_gbp")
HEADCOUNT_MAY_DIFFER = (
    "paybill_vs_bpe_employees_x_ashe_mean",
    "weighted_employees",
    "weighted_ons_employment",
    "bpe_reconciliation",
)
SOLVE_SECTIONS = ("calibration", "target_diagnostics", "validation", "validation_basis")

# Section 9 and 11 ranges. "le": (-inf, c]; twice (-inf, 2c].
INF = math.inf
COLUMN_RANGES: dict[str, tuple[float, float]] = {
    "ons_employment: rows differing (†)": (300.0, 2_560.0),
    "firm_employees: rows differing (†)": (300.0, 2_560.0),
    "firm_paybill: rows differing (†)": (300.0, 2_560.0),
    "firm_is_sme: rows differing (†)": (0.0, 600.0),
    "firm_rateable_value: rows differing": (0.0, 310_000.0),
    "firm_rateable_value: unweighted step / ref - 1": (-0.08, 0.08),
    "firm_employees_below_secondary_threshold: weighted step / ref": (0.97, 1.03),
    "firm_paybill_below_secondary_threshold: weighted step / ref": (0.97, 1.03),
}
BELOW_ROWS_IF_NOT_REPRODUCED = (200.0, 2_560.0)
FIGURE_RANGES: dict[str, tuple[float, float]] = {
    "held rows' weight": (600.0, 900.0),
    "fit iterations": (-INF, 500.0),
    "largest class residual (people)": (-INF, 1_000.0),
    "NNDR gross / NNDR3 gross": (1.0287, 1.0296),
    "charitable relief step - ref (£bn)": (-0.10, 0.10),
    "NIC before EA / paybill": (0.1055, 0.1095),
    "public NIC before EA / public paybill (†)": (0.100, 0.110),
}
NNDR_NET_HALF_WIDTH = 0.005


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


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# --- R7 and the commit ----------------------------------------------------------------


def r7() -> dict[str, Any]:
    changed = sorted(
        set(git("diff", "--name-only", BASE_COMMIT).split())
        | set(git("diff", "--name-only", "--cached", BASE_COMMIT).split())
    )
    outside = [p for p in changed if p not in ALLOWED_CHANGES]
    forbidden = [p for p in changed if p in MUST_NOT_CHANGE]
    ci = [p for p in changed if p.startswith(".github")]
    table1 = {
        name: sha256_file(PUBLIC_DIR / name) == pin for name, pin in TABLE1_PINS.items()
    }
    return {
        "holds": not outside and not forbidden and not ci and all(table1.values()),
        "changed": changed,
        "outside_allowed": outside,
        "must_not_change_touched": forbidden,
        "ci": ci,
        "table 1 fixture equal to its pins": table1,
    }


def clean_tree() -> tuple[bool, str, str]:
    dirty = git("status", "--porcelain", "--", "packages", "tools").strip()
    commit = git("rev-parse", "HEAD").strip()
    return not dirty, dirty, commit


# --- sources --------------------------------------------------------------------------


def read_sources(industry_dir: Path) -> dict[str, Any]:
    """Table 1, Table 2 (stop S2 if missing or failing its checks), paybill, pay
    distribution, RTI and Table 12, each with its sha256."""

    csv = industry_dir / UK_FIRM_PUBLIC_INDUSTRY_FILE
    if not csv.is_file():
        raise FileNotFoundError(
            f"S2: no T4a fixture at {csv} (the extraction runs after the pre-build "
            "review, section 13)"
        )
    if sha256_file(RTI_DIR / "paye_rti_section.csv") != RTI_SHA256:
        raise ValueError("S5: RTI fixture differs from its pin")
    public = read_uk_firm_public_sector_source(PUBLIC_DIR)
    industry = read_uk_firm_public_industry_source(industry_dir, public)
    return {
        "public": public,
        "industry": industry,
        "paybill": read_uk_firm_paybill_source(PAYBILL_DIR),
        "pay_distribution": read_uk_firm_pay_distribution_source(PAY_DISTRIBUTION_DIR),
        "rti": read_uk_firm_rti_section(RTI_DIR),
        "table12": pd.read_csv(
            TABLE12, dtype={"industry_group": str, "employment_band": str}
        ),
        "sha256": {
            "industry csv": sha256_file(csv),
            "industry provenance": sha256_file(
                industry_dir / f"{UK_FIRM_PUBLIC_INDUSTRY_FILE}.provenance.json"
            )
            if (
                industry_dir / f"{UK_FIRM_PUBLIC_INDUSTRY_FILE}.provenance.json"
            ).is_file()
            else None,
            **{f"table 1 {k}": sha256_file(PUBLIC_DIR / k) for k in TABLE1_PINS},
            "rti": sha256_file(RTI_DIR / "paye_rti_section.csv"),
            "paybill dir": _dir_sha(PAYBILL_DIR),
            "pay distribution dir": _dir_sha(PAY_DISTRIBUTION_DIR),
        },
    }


def _dir_sha(folder: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()}


def p10(industry_dir: Path, step_record: dict | None = None) -> dict[str, Any]:
    """The fixture names the workbook; its CSV equals its provenance; Table 1.

    Read by key. With ``step_record``, the provenance's class targets (the
    extraction tool's own standard-library arithmetic) must equal the step
    record's exactly: an independent tie on the mapping.
    """

    csv = industry_dir / UK_FIRM_PUBLIC_INDUSTRY_FILE
    prov_path = industry_dir / f"{UK_FIRM_PUBLIC_INDUSTRY_FILE}.provenance.json"
    detail: dict[str, Any] = {}
    if not prov_path.is_file():
        return {"holds": False, "detail": "no provenance file"}
    prov = json.loads(prov_path.read_text())
    source = prov.get("source", {})
    detail["workbook sha256 named"] = source.get("sha256") == WORKBOOK_SHA256
    detail["workbook size named"] = source.get("size_bytes") == WORKBOOK_BYTES
    csv_sha = sha256_file(csv)
    named = prov.get("files", {}).get(UK_FIRM_PUBLIC_INDUSTRY_FILE, {}).get("sha256")
    detail["csv sha256 equals provenance"] = named == csv_sha
    if step_record is not None:
        detail["class targets equal the step record"] = prov.get(
            "class_targets"
        ) == step_record.get("class_targets")
    detail["table 1 fixture pins"] = {
        k: sha256_file(PUBLIC_DIR / k) == v for k, v in TABLE1_PINS.items()
    }
    holds = (
        detail["workbook sha256 named"]
        and detail["workbook size named"]
        and detail["csv sha256 equals provenance"]
        and all(detail["table 1 fixture pins"].values())
        and detail.get("class targets equal the step record", True)
    )
    return {"holds": holds, "detail": detail}


# --- stage 0 (section 7) ----------------------------------------------------------------


def one_factor_factors(receipt: dict) -> dict[int, float]:
    sectors = receipt["uk_firm_public_sector"]["sectors"].values()
    return {int(v["ons_legal_status"]): float(v["scale_factor"]) for v in sectors}


def recover_pre_rescale(
    table: pd.DataFrame, factors: dict[int, float]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``table`` with ``ons_employment`` of status 5 and 6 rows set to
    ``round(ons_employment / f_s)``; other rows unchanged.

    Raises ``ValueError`` (stop S5) unless every ``f_s`` exceeds 2, the bound
    under which the recovery is exact.
    """

    for s in STATUSES:
        if s not in factors or not factors[s] > 2:
            raise ValueError(f"S5: one-factor factor of status {s} is not above 2")
    status = table["ons_legal_status"].to_numpy().astype(np.int64)
    post = table["ons_employment"].to_numpy(np.float64)
    pre = post.copy()
    for s in STATUSES:
        rows = status == s
        pre[rows] = np.round(post[rows] / factors[s])
    recovered = table.copy()
    recovered["ons_employment"] = pre.astype(table["ons_employment"].dtype)
    return recovered, {
        "factors": {str(s): factors[s] for s in STATUSES},
        "rows recovered at 0": int((np.isin(status, STATUSES) & (pre == 0)).sum()),
    }


def recovered_by_section(recovered: pd.DataFrame) -> dict[str, dict[str, float]]:
    w = recovered["firm_weight"].to_numpy(np.float64)
    e = recovered["ons_employment"].to_numpy(np.float64)
    status = recovered["ons_legal_status"].to_numpy().astype(np.int64)
    section = recovered["firm_sic_section"].astype(str).to_numpy()
    out: dict[str, dict[str, float]] = {}
    for sec in sorted(set(section)):
        out[sec] = {
            str(s): float((w * e)[(section == sec) & (status == s)].sum())
            for s in STATUSES
        }
    return out


def _set_public(
    table: pd.DataFrame, rows: np.ndarray, headcount: np.ndarray
) -> pd.DataFrame:
    out = table.copy()
    for column in ("ons_employment", "firm_employees"):
        values = out[column].to_numpy().copy()
        values[rows] = headcount[rows].astype(values.dtype)
        out[column] = values
    return out


def expected_table(
    t3_step: pd.DataFrame,
    headcount: np.ndarray,
    sources: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """T3's step table with status 5 and 6 headcounts set to ``headcount`` and
    the columns that read them recomputed by the build's own functions."""

    status = t3_step["ons_legal_status"].to_numpy().astype(np.int64)
    public_rows = np.isin(status, STATUSES)
    checks: dict[str, Any] = {}
    # The build's paybill must reproduce on the unmodified table (else S5).
    paybill_t3 = assign_uk_firm_paybill(t3_step, sources["paybill"])
    have = t3_step["firm_paybill"].to_numpy(np.float64)
    worst = float(
        np.max(np.abs(paybill_t3 - have) / np.maximum(np.abs(have), 1e-300))
        if len(have)
        else 0.0
    )
    checks["paybill reproduced on T3 step (max relative)"] = worst
    if worst > TIGHT:
        raise ValueError(f"S5: assign_uk_firm_paybill does not reproduce ({worst})")
    bands_t3 = uk_firm_employee_size_bands(t3_step["firm_employees"].to_numpy())
    checks["size band reproduced on T3 step"] = bool(
        np.array_equal(
            np.asarray(bands_t3, dtype=str),
            t3_step["firm_employee_size_band"].astype(str).to_numpy(),
        )
    )
    below_t3 = assign_uk_firm_pay_below_secondary_threshold(
        t3_step,
        sources["pay_distribution"],
        threshold_gbp=UK_FIRM_SECONDARY_THRESHOLD_GBP,
    )
    reproduced = all(
        np.array_equal(np.asarray(below_t3[c]), t3_step[c].to_numpy(), equal_nan=True)
        for c in BELOW
    )
    checks["draw order reproduced"] = bool(reproduced)

    out = _set_public(t3_step, public_rows, headcount)
    out["firm_paybill"] = assign_uk_firm_paybill(out, sources["paybill"])
    out["firm_employee_size_band"] = pd.Series(
        np.asarray(uk_firm_employee_size_bands(out["firm_employees"].to_numpy())),
        index=out.index,
    ).astype(t3_step["firm_employee_size_band"].dtype)
    sme = out["firm_is_sme"].to_numpy(bool).copy()
    sme[public_rows] = out["firm_employees"].to_numpy()[public_rows] < 500
    out["firm_is_sme"] = sme
    below = assign_uk_firm_pay_below_secondary_threshold(
        out,
        sources["pay_distribution"],
        threshold_gbp=UK_FIRM_SECONDARY_THRESHOLD_GBP,
    )
    for c in BELOW:
        out[c] = np.asarray(below[c]).astype(t3_step[c].dtype)
    return out, checks


def _differing_rows(a: pd.DataFrame, b: pd.DataFrame, column: str) -> np.ndarray:
    x, y = a[column], b[column]
    same = (x == y).fillna(False).to_numpy(bool) | (x.isna() & y.isna()).to_numpy()
    return ~same


def placement_figures(
    table: pd.DataFrame, sources: dict[str, Any], legal_record: dict | None
) -> dict[str, Any]:
    """Placement, the four-way split, 250+ and the doubles, via T4's functions."""

    v = coverage.coverage_values(table)
    sections = coverage.section_table(v, sources["rti"])
    pins = dict(sources["public"].headcount)
    return {
        "_v": v,
        "focus": sections["focus"],
        "by_section": {
            s: {
                "employees": e["all"]["employees"],
                "paybill": e["all"]["paybill"],
                "nic": e["all"]["nic"],
                "levy": e["all"]["levy"],
            }
            for s, e in sections["by_section"].items()
        },
        "placement": coverage.placement(v),
        "four_way_split": coverage.four_way_split(v),
        "public_split": coverage.public_split(v),
        "top_band": coverage.top_band_table(v, sources["table12"], pins, legal_record),
    }


def class_totals(table: pd.DataFrame) -> dict[str, float]:
    """Weighted ``ons_employment`` of every status 5 and 6 row by class."""

    w = table["firm_weight"].to_numpy(np.float64)
    e = table["ons_employment"].to_numpy(np.float64)
    status = table["ons_legal_status"].to_numpy().astype(np.int64)
    section = table["firm_sic_section"].astype(str).to_numpy()
    cls = np.where(np.isin(section, ("O", "P", "Q")), section, "other")
    u = np.isin(status, STATUSES)
    return {c: math.fsum((w * e)[u & (cls == c)]) for c in CLASSES}


def t1_t2(focus_ref: dict, focus_step: dict) -> dict[str, Any]:
    p_ref = abs(focus_ref["P"]["employees_over_rti"] - 1)
    p_step = abs(focus_step["P"]["employees_over_rti"] - 1)
    q_ref = focus_ref["Q"]["public_employees"]
    q_step = focus_step["Q"]["public_employees"]
    return {
        "T1 |all-frame P employees / RTI P - 1|": {
            "ref": p_ref,
            "step": p_step,
            "margin": p_ref - p_step,
            "passes": p_step < p_ref,
        },
        "T2 public Q employees": {
            "ref": q_ref,
            "step": q_step,
            "margin": q_step - q_ref,
            "passes": q_step > q_ref,
        },
    }


def _guard_denominator(table: pd.DataFrame, receipt: dict) -> float:
    paybill = float((table["firm_weight"] * table["firm_paybill"]).sum())
    return paybill / float(
        receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
    )


def predictions(ref_fig: dict, step_fig: dict, record: dict, t3_largest: float) -> dict:
    """Section 11's structural predictions and section 15's directions."""

    fr, fs = ref_fig["focus"], step_fig["focus"]
    ratio = {
        c: record["classes"][c]["weighted_headcount"]
        / record["classes"][c]["one_factor_weighted_headcount"]
        if record["classes"][c]["one_factor_weighted_headcount"]
        else None
        for c in CLASSES
    }
    largest_cells = [
        (cell.get("largest_after", 0), key.split("/")[1])
        for key, cell in record["cells"].items()
    ]
    largest_after, largest_class = max(largest_cells)
    out = {
        "public P / RTI P below 1": fs["P"]["public_over_rti"] < 1,
        "public Q / RTI Q below 1": fs["Q"]["public_over_rti"] < 1,
        "all-frame Q / RTI Q below 1": fs["Q"]["employees_over_rti"] < 1,
        "public O employees rise": fs["O"]["public_employees"]
        > fr["O"]["public_employees"],
        "public P employees fall": fs["P"]["public_employees"]
        < fr["P"]["public_employees"],
        "public Q employees rise": fs["Q"]["public_employees"]
        > fr["Q"]["public_employees"],
        "class ratio P below 1": ratio["P"] is not None and ratio["P"] < 1,
        "class ratio O above 1": ratio["O"] is not None and ratio["O"] > 1,
        "class ratio Q above 1": ratio["Q"] is not None and ratio["Q"] > 1,
        "class ratio Q the largest": ratio["Q"] is not None
        and all(ratio["Q"] >= (r or 0) for r in ratio.values()),
        "largest row a Q or O row": largest_class in ("Q", "O"),
        "largest row above T3 step's": largest_after > t3_largest,
    }
    return {
        "holds": out,
        "class ratios": ratio,
        "largest after": largest_after,
        "largest after class": largest_class,
        "T3 step largest firm_employees": t3_largest,
        "public O / RTI O": fs["O"]["public_over_rti"],
        "all-frame O / RTI O": fs["O"]["employees_over_rti"],
        "public P / RTI P": fs["P"]["public_over_rti"],
        "all-frame P / RTI P": fs["P"]["employees_over_rti"],
        "public Q / RTI Q": fs["Q"]["public_over_rti"],
        "all-frame Q / RTI Q": fs["Q"]["employees_over_rti"],
        "other public employees": step_fig["placement"]["public_employees"]
        - sum(
            step_fig["placement"]["employees_by_section"].get(s, 0.0)
            for s in ("O", "P", "Q")
        ),
    }


def _taxes(table: pd.DataFrame) -> dict[str, Any]:
    return uk_firm_tax_totals_record(table, read_uk_firm_tax_total_bases(TAX_TOTALS))


def _ratio(record: dict, total: str, basis: str) -> float | None:
    for e in record["against_official"].get(total, []):
        if e["basis"] == basis:
            return e["ratio"]
    return None


def stage0_seed(
    seed: int, t3_builds: Path, sources: dict[str, Any], t4_results: dict | None
) -> dict[str, Any]:
    folder = t3_builds / f"seed{seed}" / "step"
    parquet, receipt_path = (
        folder / "uk_firms.parquet",
        folder / "uk_firms.receipt.json",
    )
    pins = {
        "parquet": sha256_file(parquet) == T3_STEP_PARQUET[seed],
        "receipt": sha256_file(receipt_path) == T3_STEP_RECEIPT[seed],
    }
    if not all(pins.values()):
        raise ValueError(f"S5: seed {seed}: T3 step pins differ: {pins}")
    table = pd.read_parquet(parquet)
    receipt = json.loads(receipt_path.read_text())
    factors = one_factor_factors(receipt)
    recovered, info = recover_pre_rescale(table, factors)
    # The one-factor check on the recovered frame (parquet order).
    again = scale_uk_firm_public_sector_employment(
        recovered, sources["public"], employment_column="ons_employment"
    )["ons_employment"].to_numpy()
    status = table["ons_legal_status"].to_numpy().astype(np.int64)
    u = np.isin(status, STATUSES)
    info["one-factor reproduced"] = bool(
        np.array_equal(again[u], table["ons_employment"].to_numpy()[u])
    )
    # Cross-check with T4's pre-rescale employees (1e-9).
    if t4_results is not None:
        t4 = t4_results["figures"][str(seed)]["t4a_inputs"]["by_section_and_status"]
        mine = recovered_by_section(recovered)
        worst = 0.0
        for sec, by in mine.items():
            for s, value in by.items():
                theirs = t4.get(sec, {}).get(s, {}).get("pre_rescale_employees")
                if theirs is None:
                    worst = INF if value else worst
                    continue
                worst = max(worst, _rel(value, theirs) if theirs else abs(value))
        info["T4 pre-rescale employees tie (max relative)"] = worst
        info["T4 tie holds"] = worst <= TOL
    headcount, record = uk_firm_public_headcount_by_industry_headcounts(
        recovered,
        sources["public"],
        sources["industry"],
        employment_column="ons_employment",
        one_factor=table["ons_employment"].to_numpy(np.float64),
    )
    expected, checks = expected_table(table, headcount, sources)
    legal = receipt.get("uk_firm_legal_status_counts")
    ref_fig = placement_figures(table, sources, legal)
    exp_fig = placement_figures(expected, sources, legal)
    tax_ref, tax_exp = _taxes(table), _taxes(expected)
    denominator = _guard_denominator(table, receipt)
    guard_ref = float(
        receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
    )
    weighted_paybill = float((expected["firm_weight"] * expected["firm_paybill"]).sum())
    guard = weighted_paybill / denominator
    differ = {
        c: int(_differing_rows(table, expected, c).sum())
        for c in (
            "ons_employment",
            "firm_employees",
            "firm_employee_size_band",
            "firm_paybill",
            "firm_is_sme",
            *BELOW,
        )
    }
    by_section_delta = {
        s: {
            k: exp_fig["by_section"][s][k] - ref_fig["by_section"][s][k]
            for k in ("employees", "paybill", "nic", "levy")
        }
        for s in exp_fig["by_section"]
    }
    pred = predictions(ref_fig, exp_fig, record, float(table["firm_employees"].max()))
    lines = t1_t2(ref_fig["focus"], exp_fig["focus"])
    rows = np.flatnonzero(u)
    ids = table["firm_id"].to_numpy()[rows]
    per_row = {
        "firm_id": ids.tolist(),
        "ons_employment": expected["ons_employment"].to_numpy()[rows].tolist(),
        "firm_paybill": expected["firm_paybill"].to_numpy()[rows].tolist(),
        "firm_employee_size_band": expected["firm_employee_size_band"]
        .astype(str)
        .to_numpy()[rows]
        .tolist(),
        "firm_is_sme": expected["firm_is_sme"].to_numpy()[rows].tolist(),
        **{c: expected[c].to_numpy()[rows].tolist() for c in BELOW},
    }
    nic = tax_exp["components"]["nic"]
    return {
        "seed": seed,
        "inputs": {
            "T3 step parquet": T3_STEP_PARQUET[seed],
            "T3 step receipt": T3_STEP_RECEIPT[seed],
        },
        "recovery": info,
        "checks": checks,
        "class targets": record["class_targets"],
        "memo targets": record["memo_targets"],
        "E1-E7": record["checks"],
        "record": record,
        "rows that differ from T3 step": differ,
        "delta by section": by_section_delta,
        "delta total": {
            k: sum(v[k] for v in by_section_delta.values())
            for k in ("employees", "paybill", "nic", "levy")
        },
        "focus": {"T3 step": ref_fig["focus"], "expected": exp_fig["focus"]},
        "placement": {
            "T3 step": ref_fig["placement"],
            "expected": exp_fig["placement"],
        },
        "four_way_split": exp_fig["four_way_split"],
        "public_split": exp_fig["public_split"],
        "top_band": exp_fig["top_band"],
        "predictions": pred,
        "T": {**lines, "passes": all(v["passes"] for v in lines.values())},
        "paybill / RTI pay": _ratio(tax_exp, "firm_paybill", "paye_rti_aggregate_pay"),
        "paybill / RTI pay, T3 step": _ratio(
            tax_ref, "firm_paybill", "paye_rti_aggregate_pay"
        ),
        "weighted paybill": weighted_paybill,
        "guard": guard,
        "guard, T3 step": guard_ref,
        "delta guard": guard - guard_ref,
        "T6 projected guard": [
            T6_GUARD_BY_HAND[0] + guard - guard_ref,
            T6_GUARD_BY_HAND[1] + guard - guard_ref,
        ],
        "doubles": {
            "nic": tax_exp["totals"]["firm_employer_ni"]["value"],
            "nic before EA": tax_exp["totals"]["firm_employer_ni_before_allowance"][
                "value"
            ],
            "EA": tax_exp["totals"]["employment_allowance"]["value"],
            "levy": tax_exp["totals"]["apprenticeship_levy"]["value"],
            "NIC before EA / paybill": nic["ni_before_allowance"] / nic["paybill"],
            "approximate": not checks["draw order reproduced"],
        },
        "per_row": per_row,
    }


def _provenance_e1(industry_dir: Path) -> Any:
    """E1 as the extraction tool recorded it (the module reader has no E1)."""

    path = industry_dir / f"{UK_FIRM_PUBLIC_INDUSTRY_FILE}.provenance.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get("checks", {}).get("E1")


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
        sources = read_sources(args.industry_dir)
    except (FileNotFoundError, ValueError) as error:
        message = str(error)
        code = "S3" if "E6" in message else "S2"
        print(f"stop {code}: {message}")
        return 2
    t4_path = args.t4_results
    t4 = None
    if t4_path is not None:
        if sha256_file(t4_path) != T4_RESULTS_SHA256:
            print(f"stop S5: {t4_path} differs from its pin")
            return 2
        t4 = json.loads(t4_path.read_text())
    started = utc_now()
    seeds: dict[str, Any] = {}
    for seed in args.seeds:
        try:
            seeds[str(seed)] = stage0_seed(seed, args.t3_builds, sources, t4)
        except ValueError as error:
            print(f"stop: seed {seed}: {error}")
            return 2
    provenance_e1 = _provenance_e1(args.industry_dir)
    for s in seeds.values():
        s["E1-E7"] = {"E1": provenance_e1, **s["E1-E7"]}
    passes = all(s["T"]["passes"] for s in seeds.values())
    out = {
        "kind": "t4a_stage0_expected",
        "commit": commit,
        "started": started,
        "written": utc_now(),
        "sources sha256": sources["sha256"],
        "seeds": seeds,
        "T1 and T2 hold on every seed": passes,
        "unexpected": stage0_unexpected(seeds),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "expected.json"
    path.write_text(json.dumps(_jsonable(out), indent=1, default=str) + "\n")
    sha = sha256_file(path)
    if args.notes is not None and args.notes.is_dir():
        shutil.copyfile(path, args.notes / "tier2-T4a-expected.json")
    print(render_expect(out))
    print(f"expected.json sha256 {sha}, written {out['written']}")
    return 0 if passes else 3


# Section 15: the predicted directions whose reversal is unexpected.
UNEXPECTED_IF_REVERSED = (
    "public O employees rise",
    "public P employees fall",
    "public Q employees rise",
    "public P / RTI P below 1",
    "public Q / RTI Q below 1",
)


def stage0_unexpected(seeds: dict[str, Any]) -> list[str]:
    items = []
    for seed, s in seeds.items():
        if not s["recovery"]["one-factor reproduced"]:
            items.append(f"seed {seed}: one-factor rescale not reproduced (f > 2)")
        if s["recovery"].get("T4 tie holds") is False:
            items.append(f"seed {seed}: recovered E differs from T4's pre-rescale")
        e7 = s["E1-E7"].get("E7", {}).get("difference")
        if e7 is not None and abs(e7) > 60:
            items.append(f"seed {seed}: E7 difference {e7:.1f} above 60")
        rec = s["record"]
        if rec["iterations"] > 500:
            items.append(f"seed {seed}: fit iterations {rec['iterations']} above 500")
        worst = max(abs(c["residual"]) for c in rec["classes"].values())
        if worst > 1_000:
            items.append(f"seed {seed}: class residual {worst:,.0f} above 1,000")
        for name in UNEXPECTED_IF_REVERSED:
            if not s["predictions"]["holds"][name]:
                items.append(f"seed {seed}: prediction reversed: {name}")
        if max(s["T6 projected guard"]) > GUARD_LIMIT:
            items.append(
                f"seed {seed}: T6's projected guard {s['T6 projected guard']} above "
                "1.25 (for T6's reviewer, OS44)"
            )
    t = {seed: s["T"]["passes"] for seed, s in seeds.items()}
    if len(set(t.values())) > 1:
        items.append(f"seeds disagree on T1/T2: {t}")
    return items


def render_expect(out: dict) -> str:
    lines = ["# T4a stage 0 (sealed expectations)", ""]
    lines.append(f"- commit {out['commit']}; written {out['written']}")
    for seed, s in out["seeds"].items():
        rec = s["record"]
        lines += ["", f"## seed {seed}", ""]
        lines.append(f"- recovery: {json.dumps(_jsonable(s['recovery']))}")
        lines.append(f"- checks: {json.dumps(_jsonable(s['checks']))}")
        lines.append(f"- class targets: {json.dumps(_jsonable(s['class targets']))}")
        lines.append(
            f"- memo targets (OS61, unused): {json.dumps(_jsonable(s['memo targets']))}"
        )
        lines.append(f"- E1-E7: {json.dumps(_jsonable(s['E1-E7']))}")
        lines.append(
            f"- fit: iterations {rec['iterations']}, margin residual "
            f"{rec['margin_residual']:.3e}"
        )
        for key, cell in rec["cells"].items():
            lines.append(
                f"  - {key}: E {cell['E']:,.1f}, m {cell['m']:,.1f}, g "
                f"{cell['g']:.4f}, g/f {cell['g_over_one_factor']:.4f}"
            )
        lines.append(f"- rows that differ: {s['rows that differ from T3 step']}")
        lines.append(f"- delta total: {json.dumps(_jsonable(s['delta total']))}")
        for name, line in s["T"].items():
            if name != "passes":
                lines.append(f"- {name}: {json.dumps(_jsonable(line))}")
        lines.append(f"- predictions: {json.dumps(_jsonable(s['predictions']))}")
        lines.append(
            f"- guard {s['guard']:.5f} (T3 step {s['guard, T3 step']:.5f}); T6 "
            f"projected {s['T6 projected guard']}"
        )
        lines.append(f"- doubles: {json.dumps(_jsonable(s['doubles']))}")
    lines += ["", "## Unexpected", ""]
    lines += [f"- {u}" for u in out["unexpected"]] or ["- none"]
    return "\n".join(lines) + "\n"


# --- builds (section 8) --------------------------------------------------------------


def _build(seed: int, out: Path, industry_dir: Path | None) -> dict[str, Any]:
    rules = MixDoubleRules()
    extra = (
        {}
        if industry_dir is None
        else {"public_headcount_by_industry_dir": industry_dir}
    )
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
        **REFERENCE_DIRS,
        **extra,
    )


def make_builds(
    builds: Path,
    seeds: list[int],
    commit: str,
    industry_dir: Path,
    expected: dict[str, Any],
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "commit": commit,
        "expected.json": expected,
        "builds": {},
    }
    stops: list[str] = []
    for seed in seeds:
        for name, flag in (("ref", None), ("step", industry_dir)):
            folder = builds / f"seed{seed}" / name
            started = time.time()
            start_utc = utc_now()
            if start_utc <= expected["time"]:
                stops.append("expected.json is not older than the build")
                break
            try:
                _build(seed, folder, flag)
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


# --- P1-P4 ---------------------------------------------------------------------------


def p1(seed: int, ref, ref_receipt, sha: str, rsha: str, t3_builds: Path) -> dict:
    holds = sha == T3_STEP_PARQUET[seed] and rsha == T3_STEP_RECEIPT[seed]
    detail: dict[str, Any] = {"parquet sha256": sha, "receipt sha256": rsha}
    if holds:
        return {"holds": True, "F3": False, "detail": detail}
    folder = t3_builds / f"seed{seed}" / "step"
    t3 = pd.read_parquet(folder / "uk_firms.parquet")
    t3_receipt = json.loads((folder / "uk_firms.receipt.json").read_text())
    columns_equal = list(t3.columns) == list(ref.columns) and all(
        t3[c].equals(ref[c]) for c in ref.columns
    )
    a = {k: v for k, v in ref_receipt.items() if k != "output"}
    b = {k: v for k, v in t3_receipt.items() if k != "output"}
    oa = {k: v for k, v in ref_receipt["output"].items() if k != "sha256"}
    ob = {k: v for k, v in t3_receipt["output"].items() if k != "sha256"}
    receipts = a == b and oa == ob
    detail["F3: every column equal to T3 step's"] = bool(columns_equal)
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
    """The catch-all: only the nine listed columns may differ."""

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


def locus_violations(ref: pd.DataFrame, step: pd.DataFrame) -> dict[str, Any]:
    """Section 9's loci (P4): rows of each listed column that differ outside
    its locus, and the exact-locus and held-row conditions."""

    status = ref["ons_legal_status"].to_numpy().astype(np.int64)
    u = np.isin(status, STATUSES)
    emp_ref = ref["ons_employment"].to_numpy()
    emp_step = step["ons_employment"].to_numpy()
    d = {c: _differing_rows(ref, step, c) for c in LISTED_COLUMNS}
    v_prime = d["ons_employment"]
    scalable = u & (emp_ref > 1)
    held = u & (emp_ref == 1)
    e_ref = ref["firm_employees"].to_numpy()
    e_step = step["firm_employees"].to_numpy()
    cross = v_prime & ((e_ref < 500) != (e_step < 500))
    allowed = {
        "ons_employment": scalable,
        "firm_employees": v_prime,
        "firm_employee_size_band": v_prime,
        "firm_paybill": v_prime,
        "firm_mean_pay": v_prime,
        "firm_employees_below_secondary_threshold": v_prime,
        "firm_paybill_below_secondary_threshold": v_prime,
        "firm_is_sme": cross,
        "firm_rateable_value": ref["firm_in_england"].to_numpy(bool),
    }
    outside = {c: int((d[c] & ~allowed[c]).sum()) for c in LISTED_COLUMNS}
    exact = {
        "firm_employees differs on exactly V'": bool(
            np.array_equal(d["firm_employees"], v_prime)
        ),
        "firm_paybill differs on exactly V'": bool(
            np.array_equal(d["firm_paybill"], v_prime)
        ),
        "firm_is_sme differs on exactly the crossing rows": bool(
            np.array_equal(d["firm_is_sme"], cross)
        ),
        "firm_employees = ons_employment on statuses 5-6 (ref)": bool(
            np.array_equal(e_ref[u], emp_ref[u])
        ),
        "firm_employees = ons_employment on statuses 5-6 (step)": bool(
            np.array_equal(e_step[u], emp_step[u])
        ),
        "held rows 1 on both builds": bool(
            np.all(emp_ref[held] == 1) and np.all(emp_step[held] == 1)
        ),
    }
    # Rows outside U differ only in firm_rateable_value.
    others = [c for c in LISTED_COLUMNS if c != "firm_rateable_value"]
    outside_u = int(np.any([d[c] & ~u for c in others], axis=0).sum())
    exact["rows outside statuses 5-6 differ only in firm_rateable_value"] = (
        outside_u == 0
    )
    mean_ref = ref["firm_mean_pay"].to_numpy(np.float64)
    mean_step = step["firm_mean_pay"].to_numpy(np.float64)
    rows = d["firm_mean_pay"]
    mean_ok = bool(
        np.all(
            np.abs(mean_step[rows] - mean_ref[rows])
            <= 1e-9 * np.maximum(np.abs(mean_ref[rows]), 1e-300)
        )
    )
    exact["firm_mean_pay changes within 1e-9 x value"] = mean_ok
    return {
        "holds": all(v == 0 for v in outside.values()) and all(exact.values()),
        "outside": outside,
        "exact": exact,
        "rows differing": {c: int(d[c].sum()) for c in LISTED_COLUMNS},
        "_d": d,
        "_v_prime": v_prime,
    }


# --- P5-P9 ---------------------------------------------------------------------------


def _compare_records(mine: Any, theirs: Any, path: str, bad: list[str]) -> None:
    if isinstance(mine, dict) and isinstance(theirs, dict):
        if set(mine) != set(theirs):
            bad.append(f"{path}: keys differ")
            return
        for k in mine:
            _compare_records(mine[k], theirs[k], f"{path}/{k}", bad)
    elif isinstance(mine, bool) or isinstance(theirs, bool):
        if mine != theirs:
            bad.append(path)
    elif isinstance(mine, int) and isinstance(theirs, int):
        if mine != theirs:
            bad.append(path)
    elif isinstance(mine, int | float) and isinstance(theirs, int | float):
        if not _close(float(mine), float(theirs), TIGHT):
            bad.append(f"{path}: {mine} vs {theirs}")
    elif mine != theirs:
        bad.append(path)


def p5(
    seed: int,
    ref: pd.DataFrame,
    step: pd.DataFrame,
    s_receipt: dict,
    expected: dict[str, Any],
    expected_sha: tuple[str, str],
    step_taxes: dict[str, Any],
) -> dict[str, Any]:
    exp = expected["seeds"][str(seed)]
    detail: dict[str, Any] = {
        "expected.json sha256 equals the recorded": expected_sha[0] == expected_sha[1]
    }
    rows = exp["per_row"]
    ids = step["firm_id"].to_numpy()
    index = pd.Index(ids)
    pos = index.get_indexer(rows["firm_id"])
    if (pos < 0).any():
        return {"holds": False, "detail": "expected firm ids missing from step"}
    others = np.ones(len(step), dtype=bool)
    others[pos] = False
    emp = step["ons_employment"].to_numpy()
    detail["ons_employment equals stage 0 on every row"] = bool(
        np.array_equal(emp[pos], np.asarray(rows["ons_employment"], dtype=emp.dtype))
        and np.array_equal(emp[others], ref["ons_employment"].to_numpy()[others])
    )
    bad: list[str] = []
    _compare_records(_jsonable(s_receipt.get(KEY)), exp["record"], KEY, bad)
    detail["record equals stage 0's"] = bad[:20] or True
    pay = step["firm_paybill"].to_numpy(np.float64)
    detail["paybill equals stage 0's (1e-12)"] = bool(
        np.all(
            np.abs(pay[pos] - np.asarray(rows["firm_paybill"]))
            <= TIGHT * np.maximum(np.abs(pay[pos]), 1.0)
        )
    )
    detail["size band equals stage 0's"] = bool(
        np.array_equal(
            step["firm_employee_size_band"].astype(str).to_numpy()[pos],
            np.asarray(rows["firm_employee_size_band"], dtype=str),
        )
    )
    detail["firm_is_sme equals stage 0's"] = bool(
        np.array_equal(
            step["firm_is_sme"].to_numpy(bool)[pos],
            np.asarray(rows["firm_is_sme"], dtype=bool),
        )
    )
    guard = float(
        s_receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
    )
    detail["guard equals stage 0's (1e-9)"] = _close(guard, exp["guard"], TOL)
    wp = float(s_receipt["output"]["weighted_paybill_gbp"])
    detail["weighted paybill equals stage 0's (1e-12)"] = _close(
        wp, exp["weighted paybill"], TIGHT
    )
    unexpected: list[str] = []
    if not exp["doubles"]["approximate"]:
        detail["below-threshold pair equals stage 0's"] = all(
            np.array_equal(
                step[c].to_numpy()[pos], np.asarray(rows[c], dtype=step[c].dtype)
            )
            if c == BELOW[0]
            else bool(
                np.all(
                    np.abs(step[c].to_numpy(np.float64)[pos] - np.asarray(rows[c]))
                    <= TOL * np.maximum(np.abs(step[c].to_numpy(np.float64)[pos]), 1.0)
                )
            )
            for c in BELOW
        )
        for key, total in (
            ("nic", "firm_employer_ni"),
            ("nic before EA", "firm_employer_ni_before_allowance"),
            ("EA", "employment_allowance"),
            ("levy", "apprenticeship_levy"),
        ):
            detail[f"doubles {key} equals stage 0's (1e-9)"] = _close(
                step_taxes["totals"][total]["value"], exp["doubles"][key], TOL
            )
    else:
        nic_gap = abs(
            step_taxes["totals"]["firm_employer_ni"]["value"] - exp["doubles"]["nic"]
        )
        levy_gap = abs(
            step_taxes["totals"]["apprenticeship_levy"]["value"]
            - exp["doubles"]["levy"]
        )
        detail["approximate NIC gap (£)"] = nic_gap
        detail["approximate levy gap (£)"] = levy_gap
        if nic_gap > 0.05e9:
            unexpected.append(
                f"seed {seed}: NIC differs from stage 0 by £{nic_gap:,.0f}"
            )
        if levy_gap > 0.005e9:
            unexpected.append(
                f"seed {seed}: levy differs from stage 0 by £{levy_gap:,.0f}"
            )
    holds = all(v is True for v in detail.values() if isinstance(v, bool | list))
    holds = holds and detail["record equals stage 0's"] is True
    return {"holds": holds, "detail": detail, "unexpected": unexpected}


def p6(step: pd.DataFrame, record: dict) -> dict[str, Any]:
    w = step["firm_weight"].to_numpy(np.float64)
    e = step["ons_employment"].to_numpy(np.float64)
    status = step["ons_legal_status"].to_numpy().astype(np.int64)
    detail: dict[str, Any] = {}
    holds = True
    for s, target in PINS.items():
        rows = status == s
        total = math.fsum((w * e)[rows])
        limit = 0.5 * float(w[rows].max())
        rec = record["statuses_detail"][str(s)]
        ok = abs(total - target) <= limit and _close(
            total, rec["weighted_headcount"], TOL
        )
        holds &= ok
        detail[f"status {s}"] = {
            "weighted": total,
            "target": target,
            "half largest row weight": limit,
            "record": rec["weighted_headcount"],
            "holds": ok,
        }
    totals = class_totals(step)
    for c in CLASSES:
        rec = record["classes"][c]
        ok = abs(totals[c] - rec["target"]) <= rec["bound"] and _close(
            totals[c], rec["weighted_headcount"], TOL
        )
        holds &= ok
        detail[f"class {c}"] = {
            "total": totals[c],
            "target": rec["target"],
            "bound": rec["bound"],
            "record": rec["weighted_headcount"],
            "holds": ok,
        }
    ok = record["margin_residual"] <= TIGHT
    holds &= ok
    detail["margin residual"] = record["margin_residual"]
    worst = cross_product_residual(record)
    detail["cross-product ratio residual"] = worst
    holds &= worst <= TOL
    return {"holds": bool(holds), "detail": detail}


def cross_product_residual(record: dict) -> float:
    """The largest relative miss of m's cross-product ratios against E's."""

    worst = 0.0
    cells = record["cells"]
    for i, c in enumerate(CLASSES):
        for c2 in CLASSES[i + 1 :]:
            keys = [f"5/{c}", f"6/{c2}", f"5/{c2}", f"6/{c}"]
            es = [cells[k]["E"] for k in keys]
            ms = [cells[k]["m"] for k in keys]
            if min(es) <= 0:
                continue
            ratio_m = ms[0] * ms[1] / (ms[2] * ms[3])
            ratio_e = es[0] * es[1] / (es[2] * es[3])
            worst = max(worst, _rel(ratio_m, ratio_e))
    return worst


def p7(r_receipt: dict, s_receipt: dict) -> dict[str, Any]:
    bad: list[str] = []
    for key in sorted(set(r_receipt) | set(s_receipt)):
        if key in RECEIPT_MAY_DIFFER:
            continue
        if r_receipt.get(key) != s_receipt.get(key):
            bad.append(key)
    cr, cs = dict(r_receipt["config"]), dict(s_receipt["config"])
    flag = cs.pop("public_headcount_by_industry", None)
    if cr != cs or flag is not True or "public_headcount_by_industry" in cr:
        bad.append("config")
    ir, is_ = dict(r_receipt["inputs"]), dict(s_receipt["inputs"])
    new = is_.pop("public_sector_by_industry", None)
    if ir != is_ or new is None or "public_sector_by_industry" in ir:
        bad.append("inputs")
    if KEY in r_receipt or KEY not in s_receipt:
        bad.append(KEY)
    orr = {k: v for k, v in r_receipt["output"].items() if k not in OUTPUT_MAY_DIFFER}
    oss = {k: v for k, v in s_receipt["output"].items() if k not in OUTPUT_MAY_DIFFER}
    if orr != oss:
        bad.append("output (other than sha256 and weighted paybill)")
    hr, hs = r_receipt["uk_firm_headcount"], s_receipt["uk_firm_headcount"]
    for sub in set(hr) | set(hs):
        if sub not in HEADCOUNT_MAY_DIFFER and hr.get(sub) != hs.get(sub):
            bad.append(f"uk_firm_headcount.{sub}")
    er = json.loads(json.dumps(r_receipt["uk_firm_employment_allowance_takeup"]))
    es = json.loads(json.dumps(s_receipt["uk_firm_employment_allowance_takeup"]))
    outer, inner = EA_TAKEUP_MAY_DIFFER
    er.get(outer, {}).pop(inner, None)
    es.get(outer, {}).pop(inner, None)
    if er != es:
        bad.append("uk_firm_employment_allowance_takeup (other than the overlap count)")
    pr = [e for e in r_receipt["uk_firm_paybill_in_frame"] if not e["in_frame"]]
    ps = [e for e in s_receipt["uk_firm_paybill_in_frame"] if not e["in_frame"]]
    if pr != ps:
        bad.append("uk_firm_paybill_in_frame (in_frame: false entry)")
    rv = _numeric_rel(
        r_receipt["uk_firm_rateable_value"], s_receipt["uk_firm_rateable_value"]
    )
    if rv is None or rv > 1e-6:
        bad.append(f"uk_firm_rateable_value (relative change {rv})")
    return {"holds": not bad, "detail": bad}


def _numeric_rel(a: Any, b: Any) -> float | None:
    """Largest relative difference over numeric leaves; None if the shapes or
    non-numeric leaves differ."""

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


def p8(ref_fig: dict, step_fig: dict, tax_ref: dict, tax_step: dict) -> dict:
    detail: dict[str, Any] = {}
    for total in (
        "employment_allowance",
        "employment_allowance_claimants",
        "corporation_tax",
        "firm_vat",
        "bank_surcharge",
    ):
        detail[f"{total} identical"] = (
            tax_ref["totals"][total]["value"] == tax_step["totals"][total]["value"]
        )
    sr, ss = ref_fig["public_split"], step_fig["public_split"]
    for name in ("firm_employer_ni", "apprenticeship_levy"):
        a = sr[name]["excluding_public_bodies"]
        b = ss[name]["excluding_public_bodies"]
        detail[f"{name} outside public bodies identical (1e-12)"] = _close(a, b, TIGHT)
    d_after = (
        tax_step["totals"]["firm_employer_ni"]["value"]
        - tax_ref["totals"]["firm_employer_ni"]["value"]
    )
    d_before = (
        tax_step["totals"]["firm_employer_ni_before_allowance"]["value"]
        - tax_ref["totals"]["firm_employer_ni_before_allowance"]["value"]
    )
    detail["delta NIC after EA = delta before (1e-9)"] = _close(d_after, d_before, TOL)
    return {"holds": all(detail.values()), "detail": detail}


def p9(tax_ref: dict, t3_record: dict) -> dict[str, Any]:
    bad = []
    for key, entry in t3_record["totals"].items():
        mine = tax_ref["totals"][key]["value"]
        theirs = entry["value"]
        if theirs is None:
            if mine is not None:
                bad.append(key)
        elif _rel(mine, theirs) > TOL and abs(mine - theirs) > 1e-6:
            bad.append(key)
    return {"holds": not bad, "detail": bad}


# --- figures, T lines, ranges (sections 9-11, 15) --------------------------------------


def column_figures(ref, step, lc) -> dict[str, Any]:
    w = ref["firm_weight"].to_numpy(np.float64)
    d = lc["_d"]
    out: dict[str, Any] = {"rows differing": lc["rows differing"]}

    def wsum(t, c):
        return float((w * t[c].to_numpy(np.float64)).sum())

    out["weighted ons_employment step - ref"] = wsum(step, "ons_employment") - wsum(
        ref, "ons_employment"
    )
    out["weighted firm_employees step - ref"] = wsum(step, "firm_employees") - wsum(
        ref, "firm_employees"
    )
    out["weighted paybill step - ref"] = wsum(step, "firm_paybill") - wsum(
        ref, "firm_paybill"
    )
    for c in BELOW:
        out[f"{c}: weighted step / ref"] = wsum(step, c) / wsum(ref, c)
    rv_ref = ref["firm_rateable_value"].to_numpy(np.float64)
    rv_step = step["firm_rateable_value"].to_numpy(np.float64)
    out["firm_rateable_value: unweighted step / ref - 1"] = float(
        rv_step.sum() / rv_ref.sum() - 1
    )
    out["firm_rateable_value: weighted step / ref"] = float(
        (w * rv_step).sum() / (w * rv_ref).sum()
    )
    out["firm_is_sme: net true rows"] = int(
        step["firm_is_sme"].sum() - ref["firm_is_sme"].sum()
    )
    out["firm_is_sme: weighted net true"] = float(
        w[step["firm_is_sme"].to_numpy(bool)].sum()
        - w[ref["firm_is_sme"].to_numpy(bool)].sum()
    )
    bands = sorted(
        set(ref["firm_employee_size_band"].astype(str))
        | set(step["firm_employee_size_band"].astype(str))
    )
    out["size band weighted counts"] = {
        b: (
            float(
                w[(ref["firm_employee_size_band"].astype(str) == b).to_numpy()].sum()
            ),
            float(
                w[(step["firm_employee_size_band"].astype(str) == b).to_numpy()].sum()
            ),
        )
        for b in bands
    }
    out["|delta levy| <= 0.005 x sum w |delta paybill|"] = None  # filled by caller
    out["_abs_paybill_change"] = float(
        (w * np.abs(step["firm_paybill"].to_numpy() - ref["firm_paybill"].to_numpy()))[
            d["firm_paybill"]
        ].sum()
    )
    return out


def seed_figures(
    seed: int,
    ref: pd.DataFrame,
    step: pd.DataFrame,
    r_receipt: dict,
    s_receipt: dict,
    ref_fig: dict,
    step_fig: dict,
    tax_ref: dict,
    tax_step: dict,
    lc: dict,
    exp: dict,
) -> dict[str, Any]:
    record = s_receipt[KEY]
    cols = column_figures(ref, step, lc)
    d_levy = (
        tax_step["totals"]["apprenticeship_levy"]["value"]
        - tax_ref["totals"]["apprenticeship_levy"]["value"]
    )
    cols["|delta levy| <= 0.005 x sum w |delta paybill|"] = (
        abs(d_levy) <= 0.005 * cols.pop("_abs_paybill_change") + 1e-6
    )
    status = step["ons_legal_status"].to_numpy().astype(np.int64)
    w = step["firm_weight"].to_numpy(np.float64)
    largest_w = {s: float(w[status == s].max()) for s in STATUSES}
    held_weight = sum(float(c["held_weight"]) for c in record["cells"].values())
    guard = float(
        s_receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
    )
    guard_ref = float(
        r_receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
    )
    pb = step_fig["four_way_split"]["figures"]["public"]
    pred = predictions(ref_fig, step_fig, record, float(ref["firm_employees"].max()))
    f: dict[str, Any] = {
        "columns": cols,
        "largest status row weight": largest_w,
        "W5 + W6": largest_w[5] + largest_w[6],
        "held rows' weight": held_weight,
        "fit iterations": float(record["iterations"]),
        "fit margin residual": record["margin_residual"],
        "status pin residual / (half largest row weight)": {
            s: abs(record["statuses_detail"][str(s)]["pin_residual"])
            / record["statuses_detail"][str(s)]["half_largest_row_weight"]
            for s in map(str, STATUSES)
        },
        "largest class residual (people)": max(
            abs(c["residual"]) for c in record["classes"].values()
        ),
        "NNDR gross / NNDR3 gross": _ratio(
            tax_step, "firm_business_rates", "nndr3_gross_rates_payable"
        ),
        "NNDR gross / NNDR3 gross, ref": _ratio(
            tax_ref, "firm_business_rates", "nndr3_gross_rates_payable"
        ),
        "NNDR net / collectable": _ratio(
            tax_step, "firm_business_rates", "nndr_net_collectable_england"
        ),
        "NNDR net / collectable, ref": _ratio(
            tax_ref, "firm_business_rates", "nndr_net_collectable_england"
        ),
        "charitable relief step - ref (£bn)": (
            tax_step["components"]["rates"]["charitable_rate_relief"]
            - tax_ref["components"]["rates"]["charitable_rate_relief"]
        )
        / 1e9,
        "RV step / ref": tax_step["totals"]["firm_rateable_value"]["value"]
        / tax_ref["totals"]["firm_rateable_value"]["value"],
        "NIC before EA / paybill": tax_step["components"]["nic"]["ni_before_allowance"]
        / tax_step["components"]["nic"]["paybill"],
        "public NIC before EA / public paybill (†)": pb["nic_before_allowance"]
        / pb["paybill"],
        "guard": guard,
        "guard, ref": guard_ref,
        "guard, stage 0": exp["guard"],
        "T6 projected guard": [
            T6_GUARD_BY_HAND[0] + guard - guard_ref,
            T6_GUARD_BY_HAND[1] + guard - guard_ref,
        ],
        "paybill / RTI pay": _ratio(tax_step, "firm_paybill", "paye_rti_aggregate_pay"),
        "predictions": pred,
        "focus": {"ref": ref_fig["focus"], "step": step_fig["focus"]},
        "placement": {"ref": ref_fig["placement"], "step": step_fig["placement"]},
        "four_way_split": step_fig["four_way_split"],
        "top_band": step_fig["top_band"],
        "public bodies": {
            "ref": ref_fig["public_split"],
            "step": step_fig["public_split"],
        },
        "taxes by section": {
            "ref": tax_ref["by_section"],
            "step": tax_step["by_section"],
        },
        "levy payers": {
            "ref": {
                k: tax_ref["components"]["levy"][k]
                for k in ("payers", "paybill_of_payers")
            },
            "step": {
                k: tax_step["components"]["levy"][k]
                for k in ("payers", "paybill_of_payers")
            },
        },
        "BPE reconciliation": {
            "ref": r_receipt["uk_firm_headcount"].get("bpe_reconciliation"),
            "step": s_receipt["uk_firm_headcount"].get("bpe_reconciliation"),
        },
        "VAT identical": tax_step["totals"]["firm_vat"]["value"]
        == tax_ref["totals"]["firm_vat"]["value"],
        "weights identical": _weight_baselines(step) == _weight_baselines(ref),
    }
    return f


def t_line_inputs_missing(f: dict) -> list[str]:
    """The T-line inputs that are absent or not finite (a stop, not a fail)."""

    inputs = {
        "NNDR gross / NNDR3 gross": f.get("NNDR gross / NNDR3 gross"),
        "NNDR gross / NNDR3 gross, ref": f.get("NNDR gross / NNDR3 gross, ref"),
    }
    for build in ("ref", "step"):
        focus = f.get("focus", {}).get(build, {})
        inputs[f"{build} P employees_over_rti"] = focus.get("P", {}).get(
            "employees_over_rti"
        )
        inputs[f"{build} Q public_employees"] = focus.get("Q", {}).get(
            "public_employees"
        )
    return [
        name
        for name, value in inputs.items()
        if not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(value)
    ]


def strip_figures(out: dict, expected: dict | None) -> dict:
    """``out`` without figures, for a stop: only the conditions that stop.

    Drops the T lines, figures, ranges, records and taxes, and resets the
    unexpected items to stage 0's list plus P5's own NIC and levy gap lines.
    """

    for key in ("T", "figures", "ranges", "records", "taxes"):
        out.pop(key, None)
    out["unexpected"] = list((expected or {}).get("unexpected", [])) + list(
        out.get("p5_unexpected", [])
    )
    return out


def t_lines(f: dict) -> dict[str, Any]:
    out = t1_t2(f["focus"]["ref"], f["focus"]["step"])
    v = f["NNDR gross / NNDR3 gross"]
    out["T3 (W6) NNDR gross / NNDR3 gross"] = {
        "ref": f["NNDR gross / NNDR3 gross, ref"],
        "step": v,
        "margin": None if v is None else min(v - 0.97, 1.03 - v),
        "passes": v is not None and 0.97 <= v <= 1.03,
    }
    out["passes"] = all(x["passes"] for k, x in out.items() if k != "passes")
    return out


def range_rows(seed: int, f: dict, exp: dict) -> list[dict[str, Any]]:
    rows = []
    cols = f["columns"]
    diff = cols["rows differing"]
    for column in ("ons_employment", "firm_employees", "firm_paybill", "firm_is_sme"):
        label = f"{column}: rows differing (†)"
        rows.append(_range_row(seed, label, diff[column], COLUMN_RANGES[label]))
    rows.append(
        _range_row(
            seed,
            "firm_rateable_value: rows differing",
            diff["firm_rateable_value"],
            COLUMN_RANGES["firm_rateable_value: rows differing"],
        )
    )
    key = "firm_rateable_value: unweighted step / ref - 1"
    rows.append(_range_row(seed, key, cols[key], COLUMN_RANGES[key]))
    for c in BELOW:
        key = f"{c}: weighted step / ref"
        rows.append(_range_row(seed, key, cols[key], COLUMN_RANGES[key]))
        if exp["doubles"]["approximate"]:
            rows.append(
                _range_row(
                    seed, f"{c}: rows differing", diff[c], BELOW_ROWS_IF_NOT_REPRODUCED
                )
            )
    bound = f["W5 + W6"]
    rows.append(
        _range_row(
            seed,
            "weighted ons_employment step - ref",
            cols["weighted ons_employment step - ref"],
            (-bound, bound),
        )
    )
    for label, rng in FIGURE_RANGES.items():
        rows.append(_range_row(seed, label, f[label], rng))
    for s, value in f["status pin residual / (half largest row weight)"].items():
        rows.append(
            _range_row(seed, f"status {s} pin residual / (W/2)", value, (-INF, 1.0))
        )
    ref_net = f["NNDR net / collectable, ref"]
    rows.append(
        _range_row(
            seed,
            "NNDR net / collectable",
            f["NNDR net / collectable"],
            (ref_net - NNDR_NET_HALF_WIDTH, ref_net + NNDR_NET_HALF_WIDTH),
        )
    )
    return rows


def unexpected_items(seed: int, f: dict, t: dict, exp: dict, lc: dict) -> list[str]:
    items = []
    for name, line in t.items():
        if name != "passes" and not line["passes"]:
            items.append(f"seed {seed}: {name} fails")
    for name in UNEXPECTED_IF_REVERSED:
        if not f["predictions"]["holds"][name]:
            items.append(f"seed {seed}: prediction reversed: {name}")
    for column in MUST_CHANGE:
        if lc["rows differing"][column] == 0:
            items.append(f"seed {seed}: listed column {column} never changes")
    if abs(f["columns"]["firm_rateable_value: weighted step / ref"] - 1) > 1e-6:
        items.append(f"seed {seed}: weighted RV moved by more than 1e-6")
    g, gr = f["NNDR gross / NNDR3 gross"], f["NNDR gross / NNDR3 gross, ref"]
    if g is not None and gr is not None and _rel(g, gr) > 1e-4:
        items.append(f"seed {seed}: NNDR gross moved by more than 1e-4")
    if f["fit iterations"] > 500:
        items.append(f"seed {seed}: fit iterations above 500")
    if f["largest class residual (people)"] > 1_000:
        items.append(f"seed {seed}: a class residual above 1,000 people")
    e7 = exp["E1-E7"].get("E7", {}).get("difference")
    if e7 is not None and abs(e7) > 60:
        items.append(f"seed {seed}: E7 above 60")
    if not exp["recovery"]["one-factor reproduced"]:
        items.append(f"seed {seed}: stage 0's one-factor check: reproduced no")
    if max(f["T6 projected guard"]) > GUARD_LIMIT:
        items.append(
            f"seed {seed}: T6's projected guard {f['T6 projected guard']} above 1.25 "
            "(for T6's reviewer, OS44; not a T4a stop)"
        )
    if not f["columns"]["|delta levy| <= 0.005 x sum w |delta paybill|"]:
        items.append(f"seed {seed}: the levy's Lipschitz bound fails")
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
                T3_STEP_CHECK[seed],
                strict=True,
            ):
                path = ref_check / name
                must[f"ref/check/{name} equals T3 step's"] = (
                    path.exists() and sha256_file(path) == pin
                )
            for name in ("weight_diagnostics.json",):
                a, b = ref_check / name, step_check / name
                must[f"{name} identical"] = (
                    a.exists() and b.exists() and a.read_bytes() == b.read_bytes()
                )
            br = json.loads((ref_check / "results.json").read_text())["baseline"]
            bs = json.loads((step_check / "results.json").read_text())["baseline"]
            for key in (
                "firm_vat",
                "corporation_tax",
                "employment_allowance",
                "employment_allowance_claimants",
                "bank_surcharge",
            ):
                must[f"{key} identical"] = _close(float(br[key]), float(bs[key]), TIGHT)
            sr = json.loads((ref_check / "public_split.json").read_text())
            ss = json.loads((step_check / "public_split.json").read_text())
            for key in ("firm_employer_ni", "apprenticeship_levy"):
                must[f"{key} outside public bodies identical"] = _close(
                    float(sr[key]["excluding_public_bodies"]),
                    float(ss[key]["excluding_public_bodies"]),
                    TOL,
                )
        else:
            must["ref/check present"] = False
        entry["must not move"] = must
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
        return f"{x:,.5f}" if abs(x) < 1000 else f"{x:,.0f}"
    if isinstance(x, int | np.integer):
        return f"{int(x):,}"
    return str(x)


def render(out: dict) -> str:
    lines = ["# UK firm tier 2 step T4a: public headcount by industry", ""]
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
            lines.append(f"- seed {seed} {name}: {v['holds']}")
            if not v["holds"] or name in ("P1", "P5"):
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
    lines += ["", "## The record", ""]
    for seed, rec in out["records"].items():
        lines.append(
            f"- seed {seed}: iterations {rec['iterations']}, margin residual "
            f"{rec['margin_residual']:.3e}; class targets "
            f"{json.dumps(_jsonable(rec['class_targets']))}"
        )
        for key, cell in rec["cells"].items():
            lines.append(
                f"  - {key}: E {cell['E']:,.1f}, m {cell['m']:,.1f}, g {cell['g']:.4f}, "
                f"g/f {cell['g_over_one_factor']:.4f}, largest after "
                f"{cell.get('largest_after')}"
            )
        for c, entry in rec["classes"].items():
            lines.append(
                f"  - class {c}: total {entry['weighted_headcount']:,.0f}, target "
                f"{entry['target']:,.0f}, residual {entry['residual']:,.1f}, bound "
                f"{entry['bound']:,.1f}"
            )
    lines += ["", "## Ranges (sections 9 and 11)", ""]
    lines += [
        "| seed | figure | value | range | in range | outside twice |",
        "|---|---|---|---|---|---|",
    ]
    for r in out["ranges"]:
        lines.append(
            f"| {r['seed']} | {r['figure']} | {_f(r['value'])} | {r['range']} | "
            f"{r['in_range']} | {r['outside_twice']} |"
        )
    lines += ["", "## Figures", ""]
    skip = {
        "taxes by section",
        "BPE reconciliation",
        "top_band",
        "four_way_split",
        "public bodies",
        "focus",
        "placement",
    }
    for seed, f in out["figures"].items():
        for k, v in f.items():
            if k in skip:
                continue
            lines.append(
                f"- seed {seed}: {k}: "
                f"{_f(v) if not isinstance(v, dict | list) else json.dumps(_jsonable(v), default=str)}"
            )
        for name in ("O", "P", "Q"):
            for build in ("ref", "step"):
                fo = f["focus"][build][name]
                lines.append(
                    f"- seed {seed} {build} {name}: public / RTI "
                    f"{_f(fo['public_over_rti'])}, all-frame / RTI "
                    f"{_f(fo['employees_over_rti'])}, paybill / RTI "
                    f"{_f(fo['paybill_over_rti'])}"
                )
    lines += ["", "## Tax totals (step against ref = T3 step)", ""]
    lines += ["| seed | total | ref | step | step / ref |", "|---|---|---|---|---|"]
    for seed, taxes in out["taxes"].items():
        for key, entry in taxes["step"]["totals"].items():
            r = taxes["ref"]["totals"][key]["value"]
            s = entry["value"]
            ratio = s / r if (r not in (None, 0) and s is not None) else None
            lines.append(f"| {seed} | {key} | {_f(r)} | {_f(s)} | {_f(ratio)} |")
    lines += ["", "## The guard", ""]
    for seed, f in out["figures"].items():
        lines.append(
            f"- seed {seed}: guard {f['guard']:.5f} (ref {f['guard, ref']:.5f}, stage 0 "
            f"{f['guard, stage 0']:.5f}); T6 projected {f['T6 projected guard']}"
        )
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
    (out_dir / "public_headcount_by_industry_report.md").write_text(report)
    (out_dir / "public_headcount_by_industry_results.json").write_text(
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
    print(f"commit {commit}", file=sys.stderr)
    if not out["R7"]["holds"]:
        out["status"] = "R7 fails"
        print(_write(out_dir, out))
        return 2

    expected_path = args.expected or args.builds / "report" / "expected.json"
    if not expected_path.is_file():
        print(f"refused: no stage 0 expected.json at {expected_path}", file=sys.stderr)
        return 2
    expected_sha = sha256_file(expected_path)
    expected = json.loads(expected_path.read_text())
    expected_meta = {"sha256": expected_sha, "time": expected["written"]}

    provenance_path = args.builds / "report" / "provenance.json"
    if args.report_only:
        if not provenance_path.exists():
            print("refused: no provenance.json", file=sys.stderr)
            return 2
        provenance = json.loads(provenance_path.read_text())
    else:
        made = make_builds(
            args.builds, args.seeds, commit, args.industry_dir, expected_meta
        )
        provenance = made["provenance"]
        out["stops"] += made["stops"]
    out["provenance"] = provenance
    recorded_sha = provenance.get("expected.json", {}).get("sha256")

    def stop(message: str) -> int:
        out["stops"].append(message)
        out["status"] = "not run: an R or P condition fails or a stop fired"
        out["exit"] = 2
        strip_figures(out, expected)
        print(_write(out_dir, out))
        return 2

    if out["stops"]:
        return stop("build stops")
    try:
        sources = read_sources(args.industry_dir)
    except (FileNotFoundError, ValueError) as error:
        return stop(f"S2: {error}")
    if sha256_file(args.t3_results) != T3_RESULTS_SHA256:
        return stop(f"{args.t3_results} differs from its pin")
    t3 = json.loads(args.t3_results.read_text())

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
        p["P1"] = p1(seed, ref, r_receipt, r_sha, r_rsha, args.t3_builds)
        if not p["P1"]["holds"]:
            return stop(f"seed {seed}: S1 (P1)")
        p["P2"] = p2(ref, step, r_receipt, s_receipt)
        if not p["P2"]["holds"]:
            return stop(f"seed {seed}: S6 (P2)")
        p["P3"] = p3(ref, step)
        if not p["P3"]["holds"]:
            return stop(f"seed {seed}: S7 (P3)")
        lc = locus_violations(ref, step)
        p["P4"] = {
            "holds": lc["holds"],
            "detail": {
                "rows outside the locus": {k: v for k, v in lc["outside"].items() if v},
                "exact": lc["exact"],
            },
        }
        if not lc["holds"]:
            return stop(f"seed {seed}: S8 (P4)")
        loaded[seed] = {
            "ref": ref,
            "step": step,
            "r_receipt": r_receipt,
            "s_receipt": s_receipt,
            "loci": lc,
        }

    out["unexpected"] = list(expected.get("unexpected", []))
    out["taxes"], out["records"], out["figures"], out["T"], out["ranges"] = (
        {},
        {},
        {},
        {},
        [],
    )
    for seed, run in loaded.items():
        p = out["P"][seed]
        ref, step = run["ref"], run["step"]
        r_receipt, s_receipt = run["r_receipt"], run["s_receipt"]
        if KEY not in s_receipt:
            return stop(f"seed {seed}: no record on step")
        exp = expected["seeds"][str(seed)]
        legal = r_receipt.get("uk_firm_legal_status_counts")
        ref_fig = placement_figures(ref, sources, legal)
        step_fig = placement_figures(step, sources, legal)
        tax_ref, tax_step = _taxes(ref), _taxes(step)
        p5_out = p5(
            seed, ref, step, s_receipt, expected, (expected_sha, recorded_sha), tax_step
        )
        p5_lines = p5_out.pop("unexpected")
        out["unexpected"] += p5_lines
        out.setdefault("p5_unexpected", []).extend(p5_lines)
        p["P5"] = p5_out
        if not p["P5"]["detail"].get("ons_employment equals stage 0 on every row"):
            return stop(f"seed {seed}: S8 (P5 row-level headcount tie)")
        p["P6"] = p6(step, s_receipt[KEY])
        p["P7"] = p7(r_receipt, s_receipt)
        p["P8"] = p8(ref_fig, step_fig, tax_ref, tax_step)
        p["P9"] = p9(tax_ref, t3["taxes"][str(seed)]["step"])
        p["P10"] = p10(args.industry_dir, s_receipt[KEY])
        f = seed_figures(
            seed,
            ref,
            step,
            r_receipt,
            s_receipt,
            ref_fig,
            step_fig,
            tax_ref,
            tax_step,
            run["loci"],
            exp,
        )
        missing = t_line_inputs_missing(f)
        if missing:
            return stop(f"seed {seed}: a T-line input is missing: {missing}")
        t = t_lines(f)
        rows = range_rows(seed, f, exp)
        out["figures"][seed] = f
        out["T"][seed] = t
        out["ranges"] += rows
        out["records"][seed] = s_receipt[KEY]
        out["taxes"][seed] = {"ref": tax_ref, "step": tax_step}
        out["unexpected"] += unexpected_items(seed, f, t, exp, run["loci"])
        out["unexpected"] += [
            f"seed {seed}: {r['figure']} = {_f(r['value'])} outside twice {r['range']}"
            for r in rows
            if r["outside_twice"]
        ]
        stage0_t = exp["T"]
        for name in ("T1 |all-frame P employees / RTI P - 1|", "T2 public Q employees"):
            if stage0_t[name]["passes"] != t[name]["passes"]:
                p["P5"]["holds"] = False
                p["P5"]["detail"][f"{name}: stage 0 and the build disagree"] = False

    all_hold = all(v["holds"] for p in out["P"].values() for v in p.values())
    if not all_hold:
        out["status"] = "not run: an R or P condition fails or a stop fired"
        out["exit"] = 2
        strip_figures(out, expected)
        print(_write(out_dir, out))
        return 2
    passes = {seed: t["passes"] for seed, t in out["T"].items()}
    for line in (
        "T1 |all-frame P employees / RTI P - 1|",
        "T2 public Q employees",
        "T3 (W6) NNDR gross / NNDR3 gross",
    ):
        values = {seed: t[line]["passes"] for seed, t in out["T"].items()}
        if len(set(values.values())) > 1:
            out["unexpected"].append(f"seeds disagree on {line}: {values}")
    passed = all(passes.values())
    out["status"] = "T4a passes, P11 pending" if passed else "T4a fails a class T line"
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
        if any(e.get("missing") for e in entries):
            out["status"] = (
                "T4a judged on the doubles; not verified by policyengine-uk on step "
                f"(F2); class T: {'passes' if passed else 'fails'}"
            )
        elif not all(e["holds"] for e in entries):
            out["status"] = "P11 fails"
            out["exit"] = 2
        elif passed:
            by_hand = any(e["column diff by hand"] for e in entries)
            out["status"] = "T4a passes" + (
                " (P11 column diff by hand, parent)" if by_hand else ""
            )
        else:
            out["status"] = "T4a fails a class T line (P11 holds)"

    print(_write(out_dir, out))
    return out["exit"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--expect", action="store_true", help="stage 0 (section 7)")
    parser.add_argument("--t3-builds", type=Path, default=T3_BUILDS)
    parser.add_argument("--builds", type=Path)
    parser.add_argument("--t3-results", type=Path)
    parser.add_argument(
        "--t4-results", type=Path, default=NOTES / "tier2-T4-tool-results.json"
    )
    parser.add_argument("--notes", type=Path, default=NOTES)
    parser.add_argument("--industry-dir", type=Path, default=INDUSTRY_DIR)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--peuk-check", action="store_true")
    args = parser.parse_args(argv)
    if args.expect and args.out is None:
        parser.error("--expect needs --out")
    if not args.expect and (args.builds is None or args.t3_results is None):
        parser.error("the build mode needs --builds and --t3-results")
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
