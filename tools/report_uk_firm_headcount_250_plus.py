#!/usr/bin/env python3
"""Fit report for UK firm tier 2 step T6: headcount coverage, private 250+ firms (pre-registered).

Follows the T6 pre-registration (notes folder,
``tier2-T6-headcount-preregistration.md``; Opus, standing in for Fable;
OS161-OS184, amendments A1-A9). **Base includes a post hoc step (T5-ph,
after T5's S3).** ``ref`` is T5-ph's kept ``step`` build (pinned by sha256,
never rebuilt); T6's builds are that recipe plus ``headcount_250_plus``,
with ``pay_spread_lambda`` absent.

Modes (exactly one):

``--reproduce-only``
    Section 7 items 1-2 only: the pins (S1) and the reproduction of every
    downstream column on the unmodified ``ref`` table (S5). It never imports
    or calls the T6 module and needs no clean tree. ``--out`` gets
    ``reproduce.json`` when given; the notes folder gets a file only on a stop
    (A14).
``--stage0``
    Section 7 in full: pins (S1), BPE and constant checks (S6), the static
    downstream-reader check (S8), the reproduction (S5), then T6's pure
    function on the same table and the whole chain again, P6's construction
    items (S2, S3, S4) and section 9's loci (S7). Only after every seed is
    computed does it write ``expected.json`` and its per-row parquets to
    ``--out`` and copy them into the notes folder (``tier2-T6-expected.json``,
    ``tier2-T6-expected_rows_seed{N}.parquet``, ``tier2-T6-stage0.md`` with
    the sha256 of ``expected.json``). It reads no line as a verdict, but
    prints the lines' expected values. Exit 0 when sealed (even with the
    expected G-ASHE above 1.25, section 7 item 6); 2 on a stop ("T6 not run
    (Sx)", kept in the notes) or a refusal: fewer than the three seeds, or a
    seal that exists already (A14).
``--builds``
    Builds ``step`` for each seed into ``<t6-builds>/seed{N}/step/`` (thinned,
    ``UKFirmGenerationConfig.fast``), then reports as ``--report-only``.
``--report-only``
    R7, then P1-P4 per seed, then P5-P10 on every seed before any figure;
    then the T lines, section 11's figures with ranges, section 15's
    unexpected items and section 12's outcome. Writes ``tier2-T6-report.md``,
    ``tier2-T6-results.json`` and ``tier2-T6-provenance.json`` to the notes
    folder (and the report directory).
``--peuk-check``
    The report, plus P11: the parent's summary ``t6-check/SUMMARY.md`` in the
    notes folder (its verdict line), and T5b's machine checks (``peuk_check`` on ``step/check``, the column diff,
    the ``ref`` check pins, what must not move).

Every output carries the base statement and the in-sample statement
(section 10.4). The two guard ratios are named everywhere: **G-ASHE**
(whole-frame weighted paybill / (24,889,000 x £40,444.9), T3's line) and
**G-BPE** (the receipt field ``paybill_vs_bpe_employees_x_ashe_mean``, memo
M2, never a line).

Exit codes: 0, T6 passes (or stage 0 / reproduction sealed); 3, every R and
P condition holds and a T line fails; 2, a stop, a refusal, "T6 not run" or
"T6 not judged"; 1, an unexpected error (one ``stop (error)`` line).

Usage::

    uv run python tools/report_uk_firm_headcount_250_plus.py --reproduce-only
    uv run python tools/report_uk_firm_headcount_250_plus.py --stage0
    uv run python tools/report_uk_firm_headcount_250_plus.py --builds
    uv run python tools/report_uk_firm_headcount_250_plus.py --report-only \\
        [--peuk-check]

Implementer choices and answers (for the pre-build review)
----------------------------------------------------------

1. Guard denominator: the exact fixture product 24,889,000 x 40,444.9 =
   £1,006,633,116,100 (section 7 item 5: "exact constants from the
   fixture"); "£1,006.6bn" in the text is its rounding. The base values
   0.9824 / 0.9880 / 0.9915 are reproduced on this denominator only.
2. W6b's denominator (A6, "£35.44bn"): the tax totals record's
   ``nndr3_gross_rates_payable`` basis, £35,439,307,710, which gives T4a's
   1.02915. It is tied to £35.44bn at 2 decimals; a mismatch is S6.
3. T2's denominator: BPE Table 1 private "All businesses" employees, 23,999k,
   read from the fixture and tied. The coverage record's own total (the sum
   of the 11 rounded bands, 24,000k) is reported beside it.
4. P6 counts use the T6 record's blocks (``top_1000_weight``,
   ``top_500_weight``, ``top_1000_employees``): A5 checks the remap's own
   output. The 1000+ and 500-999 employee bands are reported beside them.
5. The 1-9 mean per claimant is the 1-9 band's EA cost / its claimants
   (4,715.6 on ``ref``), not ``ea.mean_per_claimant``. The 1-9 full-cap
   share is weighted 1-9 claimants with EA >= £4,999.5 over 1-9 claimants
   (the tax totals record's own thresholds).
6. Stage 0 stop labels: S2 (P re-read), S3 (feasibility or a top-block
   count outside step 5's tolerance; section 5 makes those S3), S4 (the
   rule), S6 (BPE pins, fixture values, the guard, anchor and official
   constants), S7 (a column outside section 9's loci, or an unlisted column
   change), S8 (the downstream-reader list), and "P6" for T5's invariants
   or OS105's precondition, which no S code names.
7. P4's loci follow section 9 as amended: row 11 (EA claims) by A10, row 9
   (rateable value) by A11, whose tolerance applies outside the locus only;
   the rows that use it are counted.
8. P7's receipt list is section 9's as amended by A12, which adds the keys
   that are sums of section 9's columns and the flag's own keys: ``output`` (sha256, weighted paybill),
   ``uk_firm_paybill_in_frame``, ``uk_firm_paybill_anchor``,
   ``uk_firm_paybill_fallback_counts``, ``uk_firm_employment_allowance``
   (the claims sum only), ``uk_firm_headcount`` (paybill and employee
   fields, ``bpe_reconciliation``), ``config.headcount_250_plus`` and the
   record. The record must carry every section 6 field; its ``ea_cost``
   string is flagged, not failed, if it differs from section 6's wording.
9. Reproduction (S5) compares integers, booleans and strings exactly and
   floats within 1e-9 relative (a zero must equal a zero), per column, with
   the worst relative difference and the rows that differ. Records: T5's,
   the take-up's, the R&D record rebuilt as ``firm_build`` writes it, RV and
   pay distribution totals, the weighted paybill; the doubles against
   ``tier2-T5ph-results-peuk.json`` (P9's test).
10. A8 (row order): the below-threshold count and RV are re-drawn with the
    public functions, module default seeds (the build passes none), in the
    parquet's row order (ascending ``firm_id``). Reproducing them is the
    A8 test. R&D and take-up get the receipt seed.
11. Section 5 (c): ``source_firm_id == firm_id`` is recorded on every row of
    every seed. The remap keys its ties on ``source_firm_id``; T6's 250-499
    tie keys on ``firm_id`` (the exported integer id).
12. A6: ``uk_firm_headcount_coverage_record`` counts in-frame statuses 1-4
    on ``firm_employees`` (11 bands, 0 and 1 pooled). A7: the T5-ph recipe
    passes no ``vat_composition_dir``, so the VAT composition path is not
    live; VAT is P3's identity. Section 6's reader list is checked
    mechanically (S8): the calls between the hook and the export must equal
    ``S8_CALLS``.
13. Section 11.3 (rates gross): RV is a fixed value set assigned by weighted
    rank, so total RV is checked within 1e-6 (P4); gross rates are stated.
14. ``--peuk-check`` reads ``t6-check/SUMMARY.md`` (its "**Verdict: P11
    holds on every seed" line and sha256) and T5b's machine checks on every
    seed; P11 holds only if both do, and the check's column diff must equal
    section 9's columns that moved on that seed.
15. A15: ``--builds`` and ``--report-only`` refuse a commit (theirs or the
    builds') that differs from stage 0's in more than the changelog fragment
    and the plan paragraph.
"""

from __future__ import annotations

import argparse
import ast
import copy
import datetime as dt
import json
import math
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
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
from microcosm.build.uk_runtime.firm_employment_allowance import (
    uk_firm_employment_allowance_flags,
)
from microcosm.build.uk_runtime.firm_employment_allowance_takeup import (
    uk_firm_employment_allowance_eligible,
    uk_firm_employment_allowance_takeup_bands,
)
from microcosm.build.uk_runtime.firm_headcount import (
    UK_FIRM_BPE_LEGAL_STATUS_FILE,
    UK_FIRM_BPE_SIZE_BANDS_FILE,
    UK_FIRM_MID_BAND_STATUSES,
    read_uk_firm_bpe_source,
    remap_uk_firm_large_headcount,
    uk_firm_employee_size_bands,
    uk_firm_employees,
)
from microcosm.build.uk_runtime.firm_headcount_coverage import (
    UK_FIRM_HEADCOUNT_COVERAGE_BANDS,
    uk_firm_headcount_coverage_record,
)
from microcosm.build.uk_runtime.firm_pay_by_size import (
    uk_firm_pay_by_size_factors,
    uk_firm_pay_by_size_groups,
)
from microcosm.build.uk_runtime.firm_pay_distribution import (
    assign_uk_firm_pay_below_secondary_threshold,
)
from microcosm.build.uk_runtime.firm_paybill import (
    assign_uk_firm_paybill,
    uk_firm_paybill_mean_pay,
)
from microcosm.build.uk_runtime.firm_public_sector import (
    read_uk_firm_public_sector_source,
)
from microcosm.build.uk_runtime.firm_rateable_value import (
    assign_uk_firm_rateable_value,
    read_uk_firm_rateable_value_source,
)
from microcosm.build.uk_runtime.firm_rd_tax_credits import (
    draw_uk_firm_rd_tax_credits,
    read_uk_firm_rd_source,
)
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_uk_firm_pay_by_size as t5  # noqa: E402
from report_uk_firm_tax_totals_fit import (  # noqa: E402
    ATTRIBUTES,
    PROCESSED,
    REFERENCE_DIRS,
    REPOSITORY_ROOT,
    MixDoubleRules,
    _config,
    peuk_check,
)

# --- labels ---------------------------------------------------------------------------

KEY = "uk_firm_headcount_250_plus"
T5_KEY = "uk_firm_pay_by_size"
TAKEUP = t5.TAKEUP
RD_KEY = "uk_firm_rd_tax_credits"
RV_KEY = "uk_firm_rateable_value"
EA_RECEIPT = "uk_firm_employment_allowance"
PAYDIST_KEY = "uk_firm_pay_distribution"
GBPE_FIELD = "paybill_vs_bpe_employees_x_ashe_mean"
BASE_COMMIT = "59a9c4668"
SEEDS = (42, 43, 44)
TOL = 1e-9
TIGHT = 1e-12
FLAG = "headcount_250_plus"
G_ASHE = "G-ASHE"
G_BPE = "G-BPE"
#: Section "Base statement", verbatim in every T6 output.
BASE_LABEL = "base includes a post hoc step (T5-ph, after T5's S3)"
#: Section 10.4, verbatim in every T6 output.
IN_SAMPLE_LABEL = (
    "BPE counts, means and the 250–499 employee total are inputs; bands are "
    "in-sample by construction; the under-250 bands were seen before the lines "
    "were set; the guard was projected before the lines were set; EA cost is a "
    "check, not in-sample."
)
GUARD_NAMES = (
    f"{G_ASHE} = whole-frame weighted paybill / (24,889,000 x £40,444.9), T3's "
    f"line; {G_BPE} = the receipt field {GBPE_FIELD} (memo M2), never a line"
)

# --- paths ----------------------------------------------------------------------------

FIXTURES = t5.FIXTURES
PAY_BY_SIZE_DIR = t5.PAY_BY_SIZE_DIR
INDUSTRY_DIR = t5.INDUSTRY_DIR
BPE_DIR = Path(REFERENCE_DIRS["bpe_dir"])
PAYBILL_DIR = Path(REFERENCE_DIRS["paybill_dir"])
ANCHOR_DIR = Path(REFERENCE_DIRS["paybill_anchor_dir"])
RD_DIR = Path(REFERENCE_DIRS["rd_tax_credits_dir"])
RV_DIR = Path(REFERENCE_DIRS["rateable_value_dir"])
PUBLIC_DIR = Path(REFERENCE_DIRS["public_sector_dir"])
TABLE12 = t5.TABLE12
NOTES = t5.NOTES
T5PH_BUILDS = Path("/Users/vahid/firm-engine-plan/work/builds/T5ph")
T6_BUILDS = Path("/Users/vahid/firm-engine-plan/work/builds/T6")
T5PH_RESULTS = NOTES / "tier2-T5ph-results-peuk.json"
STEM = "tier2-T6"

# --- section 2 item 1 (A2): ref pins ----------------------------------------------------

T5PH_STEP_PARQUET = {
    42: "4f0f3f1b38f4efa6229e8f5a0926c560a89920eafe4c994399d48e2e4474b0a9",
    43: "5d04c0bd48b481a096d76e89e7a9a0441ae6957d3bfaabee0d1fba2c3d36eb75",
    44: "1b56b03f066b5b9167910849b026c143d49cff3bac63e458cc7e6a31c9b55fd2",
}
T5PH_STEP_RECEIPT = {
    42: "f9f837f91e006e8a0b32fce8c015952f01fcccff2cfbfe615b9d5f65de3147d9",
    43: "a7e46665eaf6809024c08b1766208bc9fe8a55abd55f2851879d2a1176fa4c33",
    44: "b8b9c1fbc2fc5daa5aac0a9e0d25dce082d11e210d9d832dd0608e330281244a",
}
T5PH_RESULTS_SHA256 = "5e73f26180135672837863a5902809da8022a5dbf9e0048533f7012225fbd796"
T5PH_ROWS = {42: 626_283, 43: 625_790, 44: 626_626}
#: T5-ph step's check files (public_split.json, baseline_by_section.csv), as
#: T5b's tool pins them: P11's ref check.
T5PH_STEP_CHECK = {
    42: (
        "4c8a3fdc42bd974c98a776bbf59d413d97e229a1502cfe97c9b14c42571b4605",
        "aed47979f9feb0a17cb8c8c9be4eca58da064247286d766e98960f733ae919d5",
    ),
    43: (
        "d8ba47051480536a7204e5f1db914772d28fde3eabc57653eebfa42e9b54b50f",
        "70a56e298798ffa745b4df5758731e09a2b54b03808f382a447f839fd13702cf",
    ),
    44: (
        "887ccf943b2598d3251a1b9cbf63e787d93ebd419e71795695881f68a279d4ec",
        "6b88ab8b4ad05a994992660cdb256c883aebf571550e385ae41fe99615a1b7fe",
    ),
}

# --- section 3: the source and constants (S6) -----------------------------------------

BPE_SHA256 = {
    UK_FIRM_BPE_SIZE_BANDS_FILE: (
        "b636affd3b889f987f2787fbd9f44c79def85584550b4a205f0a4bd1bfa67275"
    ),
    UK_FIRM_BPE_LEGAL_STATUS_FILE: (
        "c4c2706bdaa79a268fdc3da247701da1b99f6db6f1b334455448b9100918db44"
    ),
}
ASHE_JOBS = 24_889_000.0
ASHE_MEAN = 40_444.9
ASHE_DENOMINATOR = ASHE_JOBS * ASHE_MEAN
BPE_PRIVATE_EMPLOYEES = 23_999_000.0
RTI_PAY = 1_189_583_389_662.0
RTI_EMPLOYEES = 30_430_260.17
ONS_D11 = 1_162_752_000_000.0
#: Officials read from the tax totals record (against_official) and tied.
OFFICIALS = {
    "corporation_tax": ("corporation_tax", "hmrc_liabilities_fy", 87_945_000_000.0),
    "nndr3_gross": ("firm_business_rates", "nndr3_gross_rates_payable", 35.44e9),
    "claimants": (
        "employment_allowance_claimants",
        "hmrc_claimants",
        1_223_000.0,
    ),
    "nic": ("firm_employer_ni", "cash_nic1_employer_including_class_1a", 116.07e9),
    "levy": ("apprenticeship_levy", "cash", 4.1e9),
}
#: Section 2 item 2 as amended by A13: P, the weighted private in-frame 250+
#: count on ``ref``, unrounded and matched within ``TOL`` relative (S2).
P_PINNED = {
    42: 8_999.99846830964,
    43: 9_074.719327151775,
    44: 9_134.504408419132,
}
#: A11: outside its locus a rateable value is unchanged within these.
RV_REL_TOL = 1e-6
RV_ABS_TOL = 0.01
R_TARGET = 1_487_000.0
R_BUSINESSES = 4_290.0
RESIDUAL_LIMIT = 1_487.0
FEASIBLE = (R_TARGET / 499.0, R_TARGET / 250.0)
BAND_250_499_MEAN = R_TARGET / R_BUSINESSES
#: A5: step 5's tolerances (construction, P6).
P6_COUNTS = {
    "top_1000_weight": (1_970.0, 0.02),
    "top_500_weight": (2_075.0, 0.03),
    "top_1000_employees": (8_307_000.0, 0.03),
}
EA_FULL = 4_999.5

# --- section 10.3: the lines ----------------------------------------------------------

T1_LIMIT = 0.10
T2_LIMIT = 0.05
T3_RANGE = (0.85, 1.25)
W6A_RANGE = (0.98, 1.02)
W6B_RANGE = (0.97, 1.03)
W6C_RANGE = (0.98, 1.02)

# --- section 11: report-only ranges (every one †) -------------------------------------

FIGURE_RANGES: dict[str, tuple[float, float]] = {
    "EA cost (£) †": (5.55e9, 5.80e9),
    "1-9 mean per claimant (£) †": (4_500.0, 4_725.0),
    "1-9 full-cap share †": (0.70, 0.79),
    "50-249 claimants †": (0.0, 7_000.0),
    "paybill step - ref (£) †": (200e9, 290e9),
    "NIC before EA step - ref (£) †": (20e9, 32e9),
    "NIC after EA / £116.07bn †": (1.03, 1.15),
    "levy (£) †": (3.3e9, 4.1e9),
    "|CT step - ref| (£) †": (0.0, 0.5e9),
    "|rates gross step / ref - 1| †": (0.0, 1e-4),
    "|charitable relief step - ref| (£) †": (0.0, 0.15e9),
    "|rates net step - ref| (£) †": (0.0, 0.15e9),
}
CLAIMANTS_UNEXPECTED = 0.01
CT_UNEXPECTED = 0.5e9

# --- section 6: the allowed-change list (R7) ------------------------------------------

SRC = "packages/microcosm-build/src/microcosm/build"
NEW_MODULE = f"{SRC}/uk_runtime/firm_headcount_250_plus.py"
NEW_TEST = (
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_headcount_250_plus.py"
)
TOOL = "tools/report_uk_firm_headcount_250_plus.py"
CHANGELOG = "changelog.d/1705-uk-firm-headcount-250-plus.added.md"
FIRM_BUILD = f"{SRC}/uk_runtime/firm_build.py"
BUILD_CLI = "tools/build_uk_firms.py"
PLAN = "docs/firm-support-plan.md"
ALLOWED_CHANGES = (
    NEW_MODULE,
    NEW_TEST,
    TOOL,
    CHANGELOG,
    FIRM_BUILD,
    BUILD_CLI,
    PLAN,
)
INSERT_ONLY = (FIRM_BUILD, BUILD_CLI, PLAN)
PROTECTED = (
    *(
        f"{SRC}/uk_runtime/{name}.py"
        for name in (
            "firm_headcount",
            "firm_headcount_coverage",
            "firm_pay_by_size",
            "firm_paybill",
            "firm_pay_distribution",
            "firm_employment_allowance",
            "firm_employment_allowance_takeup",
            "firm_public_sector",
            "firm_public_headcount_by_industry",
            "firm_public_sector_coverage",
            "firm_legal_status_counts",
            "firm_profit",
            "firm_rd_tax_credits",
            "firm_rateable_value",
            "firm_vat_composition",
            "firm_consumption",
            "firm_table",
            "firm_tax_doubles",
            "firm_tax_totals",
            "firm_attributes",
            "firm_generation",
        )
    ),
    f"{SRC}/stochastic_assignment.py",
    "tools/report_uk_firm_pay_by_size.py",
    "tools/report_uk_firm_tax_totals_fit.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
)
UNTRACKED_ROOTS = ("packages", "tools", "changelog.d", "docs")
BUILD_FUNCTION = "build_uk_firm_dataset"
NEW_IMPORT_MODULE = "microcosm.build.uk_runtime.firm_headcount_250_plus"
#: Section 6 (S8): every function called by name between the hook and the
#: export in ``build_uk_firm_dataset`` at the reviewed commit. A new name is
#: a reader the pre-registration did not list.
S8_CALLS = frozenset(
    {
        "RuntimeError",
        "add_uk_firm_vat_composition_columns",
        "apply_uk_firm_pay_by_size",
        "assign_uk_firm_employment_allowance",
        "assign_uk_firm_employment_allowance_takeup",
        "assign_uk_firm_pay_below_secondary_threshold",
        "assign_uk_firm_paybill",
        "assign_uk_firm_rateable_value",
        "assign_uk_firm_taxable_profit",
        "check_uk_table3_consumer_trends",
        "draw_uk_firm_rd_tax_credits",
        "float",
        "list",
        "read_uk_firm_employment_allowance_takeup",
        "read_uk_firm_pay_distribution_source",
        "read_uk_firm_paybill_source",
        "read_uk_firm_profit_source",
        "read_uk_firm_rateable_value_source",
        "read_uk_firm_rd_source",
        "read_uk_firm_supply_use_source",
        "read_uk_firm_vat_composition_source",
        "to_policyengine_uk_firm_table",
        "uk_firm_consumption_sales",
        "uk_firm_employees",
        "uk_firm_employment_allowance_takeup_held_out",
        "uk_firm_sic_sections",
        "uk_firm_vat_section_shares",
    }
)

# --- section 9: the columns -----------------------------------------------------------

EMPLOYMENT = "ons_employment"
EMPLOYEES = "firm_employees"
BAND = "firm_employee_size_band"
PAYBILL = "firm_paybill"
MEAN_PAY = "firm_mean_pay"
BELOW_COUNT = "firm_employees_below_secondary_threshold"
BELOW_PAY = "firm_paybill_below_secondary_threshold"
SME = "firm_is_sme"
RV = "firm_rateable_value"
RD = "firm_qualifying_rd_expenditure"
CLAIMS = "firm_claims_employment_allowance"
RULE_CLAIMS = "firm_employment_allowance_rule_claims"
SD_FLAG = "firm_is_single_director_company"
LISTED_COLUMNS = (
    EMPLOYMENT,
    EMPLOYEES,
    BAND,
    PAYBILL,
    MEAN_PAY,
    BELOW_COUNT,
    BELOW_PAY,
    SME,
    RV,
    RD,
    CLAIMS,
)
#: The columns the reproduction re-derives (section 7 item 2).
REPRODUCED_COLUMNS = (
    EMPLOYEES,
    BAND,
    PAYBILL,
    MEAN_PAY,
    BELOW_COUNT,
    BELOW_PAY,
    RULE_CLAIMS,
    SD_FLAG,
    RD,
    SME,
    RV,
    CLAIMS,
)
LOCI = {
    EMPLOYMENT: "S",
    EMPLOYEES: "S",
    BAND: "S",
    PAYBILL: "K rows in a pay-level group with a changed S row; never U",
    MEAN_PAY: "as firm_paybill",
    BELOW_COUNT: "S",
    BELOW_PAY: "as firm_paybill",
    SME: "S, and R&D claimants on ref or step",
    RV: "England rows at or above the lowest pre- or post-T6 S employment; "
    "elsewhere within 1e-6 relative or £0.01 (A11)",
    RD: "companies (status 1, turnover > 0) in sections with a changed S row",
    CLAIMS: "K rows eligible for take-up on ref or step, in firm_paybill's groups "
    "or in a take-up size band whose weighted eligible count differs (A10)",
}
U_STATUSES = (5, 6)
A11_FIELD = "rateable values outside the locus within A11's tolerance"

# --- section 9 as amended by A12: receipt keys (P7) ------------------------------------

RECEIPT_MAY_DIFFER = (
    "output",
    "config",
    "uk_firm_headcount",
    T5_KEY,
    PAYDIST_KEY,
    RD_KEY,
    RV_KEY,
    TAKEUP,
    "uk_firm_paybill_fallback_counts",
    "uk_firm_paybill_in_frame",
    "uk_firm_paybill_anchor",
    EA_RECEIPT,
    KEY,
)
OUTPUT_MAY_DIFFER = ("sha256", "weighted_paybill_gbp")
HEADCOUNT_MAY_DIFFER = (
    GBPE_FIELD,
    "weighted_employees",
    "weighted_ons_employment",
    "bpe_reconciliation",
)
EA_MAY_DIFFER = (("weighted_firms_where_true", CLAIMS),)
#: Section 6's record fields (P7); every one must be present.
RECORD_FIELDS = (
    "status",
    "role",
    "base",
    "route",
    "ea_cost",
    "seed",
    "salt",
    "bpe_sha256",
    "p_weight",
    "p_rows",
    "top_1000_weight",
    "top_1000_employees",
    "top_500_weight",
    "top_500_employees",
    "top_block_edge_rows",
    "top_block_edge_weight",
    "r_rows",
    "r_weight",
    "r_count_residual",
    "mu_star",
    "ratio",
    "clipped",
    "r_employees",
    "r_employee_residual",
    "moved_rows",
    "moved_weight",
    "delta_employees",
    "edge_200_249_rows",
    "outside_s_rows",
    "weights",
)
RECORD_STRINGS = {
    "role": "input (post-solve headcount, private 250+)",
    "base": "includes a post hoc step (T5-ph, after T5's S3)",
    "route": "(c), employee-total form",
    "ea_cost": "a check, not in-sample",
    "outside_s_rows": "untouched",
    "weights": "unchanged",
}


class StopError(Exception):
    """A pre-registered stop (section 14): ``code`` is S1-S12 or P6."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


_rel = t5._rel
_close = t5._close
_jsonable = t5._jsonable
_compare_records = t5._compare_records
_leaf_diffs = t5._leaf_diffs
_numeric_rel = t5._numeric_rel
_differing_rows = t5._differing_rows
_withhold = t5._withhold
_f = t5._f
WITHHELD = t5.WITHHELD


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
    ).stdout


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def progress(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def clean_tree() -> tuple[bool, str, str]:
    dirty = git("status", "--porcelain", "--", "packages", "tools").strip()
    commit = git("rev-parse", "HEAD").strip()
    return not dirty, dirty, commit


# --- R7 (section 6 and 10.1) ------------------------------------------------------------


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_hunks(diff_text: str) -> list[dict[str, Any]]:
    """Hunks of a ``git diff -U0``: old and new start and count, and lines."""

    hunks: list[dict[str, Any]] = []
    for line in diff_text.splitlines():
        match = _HUNK.match(line)
        if match:
            a, b, c, d = match.groups()
            hunks.append(
                {
                    "old_start": int(a),
                    "old_count": 1 if b is None else int(b),
                    "new_start": int(c),
                    "new_count": 1 if d is None else int(d),
                    "removed": [],
                    "added": [],
                }
            )
        elif hunks and line.startswith("-") and not line.startswith("---"):
            hunks[-1]["removed"].append(line[1:])
        elif hunks and line.startswith("+") and not line.startswith("+++"):
            hunks[-1]["added"].append(line[1:])
    return hunks


def removed_lines(diff_text: str) -> list[str]:
    return [line for h in parse_hunks(diff_text) for line in h["removed"]]


def _bound_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.asname or a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {a.asname or a.name for a in node.names}
    return names


def private_imports(source: str) -> list[str]:
    """Every ``_``-prefixed name the module imports or reads off an import.

    Checks imported names (``from x import _y``), module paths with a private
    part, and attribute access ``module._y`` on an imported name. Dunders
    (``__future__``, ``__name__``) are not private.
    """

    tree = ast.parse(source)
    bad: list[str] = []

    def private(name: str) -> bool:
        return name.startswith("_") and not name.startswith("__")

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if any(private(part) for part in module.split(".")):
                bad.append(f"from {module}")
            bad += [f"{module}.{a.name}" for a in node.names if private(a.name)]
        elif isinstance(node, ast.Import):
            bad += [
                a.name for a in node.names if any(private(p) for p in a.name.split("."))
            ]
    bound = _bound_names(tree)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and private(node.attr)
            and isinstance(node.value, ast.Name)
            and node.value.id in bound
        ):
            bad.append(f"{node.value.id}.{node.attr}")
    return sorted(set(bad))


def _is_guard_test(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == FLAG
    return (
        isinstance(test, ast.BoolOp)
        and isinstance(test.op, ast.And)
        and isinstance(test.values[0], ast.Name)
        and test.values[0].id == FLAG
    )


def is_guarded(stmt: ast.stmt) -> bool:
    """A statement inserted under the flag: ``if headcount_250_plus[ and
    ...]:`` with no ``else``."""

    return isinstance(stmt, ast.If) and not stmt.orelse and _is_guard_test(stmt.test)


def _drop_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def strip_function(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[ast.AST, int]:
    """``fn`` without its docstring, its top-level guarded statements and the
    flag parameter (with its default); and the number of guarded statements
    removed."""

    out = copy.deepcopy(fn)
    body = _drop_docstring(out.body)
    kept = [s for s in body if not is_guarded(s)]
    removed = len(body) - len(kept)
    out.body = kept or [ast.Pass()]
    args = out.args
    names = [a.arg for a in args.kwonlyargs]
    if FLAG in names:
        i = names.index(FLAG)
        del args.kwonlyargs[i]
        del args.kw_defaults[i]
    positional = [a.arg for a in args.args]
    if FLAG in positional:
        i = positional.index(FLAG)
        first_default = len(args.args) - len(args.defaults)
        if i >= first_default:
            del args.defaults[i - first_default]
        del args.args[i]
    return out, removed


def _split_module(tree: ast.Module) -> tuple[dict[str, ast.AST], list[ast.stmt]]:
    functions = {
        n.name: n
        for n in tree.body
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    others = [
        n
        for n in tree.body
        if not isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    return functions, others


def _is_new_import(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.ImportFrom) and stmt.module == NEW_IMPORT_MODULE


def firm_build_ast(base_source: str, work_source: str) -> dict[str, Any]:
    """R7's AST check: every function equals the base's once its docstring,
    its top-level guarded statements and the flag parameter are removed; the
    module's other statements equal the base's plus exactly one import of the
    new module."""

    base, work = ast.parse(base_source), ast.parse(work_source)
    base_fns, base_other = _split_module(base)
    work_fns, work_other = _split_module(work)
    bad: list[str] = []
    new_imports = [s for s in work_other if _is_new_import(s)]
    if len(new_imports) != 1:
        bad.append(f"module: {len(new_imports)} imports of the new module, not 1")
    elif any(a.name.startswith("_") for a in new_imports[0].names):
        bad.append("module: the new import names a private name")
    rest = [ast.dump(s) for s in work_other if not _is_new_import(s)]
    if rest != [ast.dump(s) for s in base_other]:
        bad.append("module: a statement outside the functions changed")
    if set(base_fns) != set(work_fns):
        bad.append(
            f"functions added or removed: {sorted(set(work_fns) ^ set(base_fns))}"
        )
    guarded: dict[str, int] = {}
    for name in sorted(set(base_fns) & set(work_fns)):
        b, _ = strip_function(base_fns[name])
        w, removed = strip_function(work_fns[name])
        if removed:
            guarded[name] = removed
            fn_args = work_fns[name].args
            params = {a.arg for a in [*fn_args.args, *fn_args.kwonlyargs]}
            if FLAG not in params:
                bad.append(f"{name}: guarded statements without the {FLAG} parameter")
        if ast.dump(b) != ast.dump(w):
            bad.append(f"{name}: differs from {BASE_COMMIT} beyond guarded insertions")
    return {
        "holds": not bad,
        "detail": bad,
        "guarded statements removed per function": guarded,
    }


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def s8_readers(source: str) -> dict[str, Any]:
    """S8: the functions called by name between T6's hook (the first
    top-level ``if headcount_250_plus:`` that assigns) and the export
    (``table = ...``) must equal ``S8_CALLS``."""

    fn = _find_function(ast.parse(source), BUILD_FUNCTION)
    if fn is None:
        return {"holds": False, "detail": f"no {BUILD_FUNCTION}"}
    body = fn.body
    hook = next(
        (
            i
            for i, s in enumerate(body)
            if is_guarded(s)
            and isinstance(s.test, ast.Name)
            and any(isinstance(x, ast.Assign) for x in s.body)
        ),
        None,
    )
    if hook is None:
        return {"holds": False, "detail": "no hook"}
    end = next(
        (
            i
            for i, s in enumerate(body)
            if i > hook
            and isinstance(s, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "table" for t in s.targets)
        ),
        None,
    )
    if end is None:
        return {"holds": False, "detail": "no export after the hook"}
    called = {
        n.func.id
        for s in body[hook + 1 : end + 1]
        for n in ast.walk(s)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    return {
        "holds": called == S8_CALLS,
        "new readers": sorted(called - S8_CALLS),
        "missing": sorted(S8_CALLS - called),
    }


def _read_work(path: str) -> str:
    return (REPOSITORY_ROOT / path).read_text()


def r7(
    git_fn: Callable[..., str] | None = None,
    read_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """R3-R7: ``git diff 59a9c4668`` touches only section 6's list; protected
    files byte-identical; the insert-only files remove no line; the new
    module imports no private name; ``firm_build.py``'s AST check.

    ``git_fn`` and ``read_fn`` (the working file's text) are injectable for
    tests; by default they run git and read the working tree.
    """

    run = git_fn or git
    read = read_fn or _read_work
    changed = sorted(
        set(run("diff", "--name-only", BASE_COMMIT).split())
        | set(run("diff", "--name-only", "--cached", BASE_COMMIT).split())
        | set(
            run(
                "ls-files", "--others", "--exclude-standard", "--", *UNTRACKED_ROOTS
            ).split()
        )
    )
    outside = [p for p in changed if p not in ALLOWED_CHANGES]
    forbidden = [p for p in changed if p in PROTECTED]
    tests = [
        p
        for p in changed
        if p.startswith("packages/microcosm-build/tests/") and p != NEW_TEST
    ]
    ci = [p for p in changed if p.startswith(".github")]
    out: dict[str, Any] = {
        "changed": changed,
        "outside_allowed": outside,
        "protected touched": forbidden,
        "existing tests or fixtures touched": tests,
        "ci": ci,
    }
    holds = not (outside or forbidden or tests or ci)
    differ = []
    for path in PROTECTED:
        try:
            if run("show", f"{BASE_COMMIT}:{path}") != read(path):
                differ.append(path)
        except (FileNotFoundError, subprocess.CalledProcessError):
            differ.append(f"{path} (missing)")
    out["protected byte-identical"] = differ or True
    holds &= not differ
    removals = {}
    for path in INSERT_ONLY:
        if path in changed:
            lines = removed_lines(run("diff", "-U0", BASE_COMMIT, "--", path))
            if lines:
                removals[path] = lines[:20]
    out["insert-only files remove no line"] = removals or True
    holds &= not removals
    try:
        private = private_imports(read(NEW_MODULE))
    except FileNotFoundError:
        private = ["(new module missing)"]
    out["new module imports no private name"] = private or True
    holds &= not private
    if FIRM_BUILD in changed:
        out["firm_build.py AST"] = firm_build_ast(
            run("show", f"{BASE_COMMIT}:{FIRM_BUILD}"), read(FIRM_BUILD)
        )
        holds &= out["firm_build.py AST"]["holds"]
    out["holds"] = bool(holds)
    return out


# --- sources (section 3) ----------------------------------------------------------------


def read_constants() -> dict[str, Any]:
    """The guard's ASHE row, the report anchors and BPE's private total, each
    tied to the pre-registered values (S6)."""

    ashe = pd.read_csv(PAYBILL_DIR / "ashe_section_annual_pay.csv", dtype=str)
    row = ashe[ashe["sic_section"].str.strip() == "ALL"].iloc[0]
    jobs = float(row["jobs_thousand"]) * 1_000.0
    mean = float(row["mean_annual_gross_pay_gbp"])
    anchors = pd.read_csv(ANCHOR_DIR / "paybill_anchors.csv").set_index("anchor")
    bpe = pd.read_csv(BPE_DIR / UK_FIRM_BPE_SIZE_BANDS_FILE)
    total = bpe[
        (bpe["table"] == "Table 1")
        & (bpe["sector"] == "private_sector")
        & (bpe["size_band"] == "All businesses")
    ]
    out = {
        "ASHE jobs": jobs,
        "ASHE mean": mean,
        "G-ASHE denominator": jobs * mean,
        "RTI aggregate pay": float(anchors.at["paye_rti_aggregate_pay", "value"]),
        "RTI payrolled employees": float(
            anchors.at["paye_rti_payrolled_employees", "value"]
        ),
        "ONS D.11": float(anchors.at["ons_d11_wages_and_salaries", "value"]),
        "BPE private employees": float(total["employees_thousand"].iloc[0]) * 1e3,
    }
    pinned = {
        "ASHE jobs": ASHE_JOBS,
        "ASHE mean": ASHE_MEAN,
        "RTI aggregate pay": RTI_PAY,
        "RTI payrolled employees": RTI_EMPLOYEES,
        "ONS D.11": ONS_D11,
        "BPE private employees": BPE_PRIVATE_EMPLOYEES,
    }
    differ = {k: (out[k], v) for k, v in pinned.items() if out[k] != v}
    if differ:
        raise StopError("S6", f"constants differ from the pre-registration: {differ}")
    return out


def bpe_pins(receipts: list[dict] | None = None) -> dict[str, Any]:
    """P10 / S6: the BPE files equal section 3's sha256 (and each receipt's
    ``inputs.bpe``)."""

    detail: dict[str, Any] = {}
    for name, pin in BPE_SHA256.items():
        sha = sha256_file(BPE_DIR / name)
        detail[f"{name} equals section 3"] = sha == pin
        for i, receipt in enumerate(receipts or []):
            got = receipt.get("inputs", {}).get("bpe", {}).get(name)
            detail[f"{name} equals receipt {i} inputs.bpe"] = got == sha
    return {"holds": all(detail.values()), "detail": detail}


def read_sources() -> dict[str, Any]:
    """T5-ph's sources (post hoc fixture, paybill, pay distribution, take-up),
    R&D, RV, BPE and the constants, pinned at run time."""

    sources = t5.read_sources(PAY_BY_SIZE_DIR, True)
    sources["rd"] = read_uk_firm_rd_source(RD_DIR)
    sources["rv"] = read_uk_firm_rateable_value_source(RV_DIR)
    sources["bpe"] = read_uk_firm_bpe_source(BPE_DIR)
    sources["constants"] = read_constants()
    for label, folder in (
        ("bpe dir", BPE_DIR),
        ("R&D dir", RD_DIR),
        ("RV dir", RV_DIR),
    ):
        sources["sha256"][label] = t5._dir_sha(folder)
    pins = bpe_pins()
    if not pins["holds"]:
        raise StopError("S6", f"BPE fixture hashes differ: {pins['detail']}")
    return sources


def officials(tax: dict) -> dict[str, float]:
    """The official denominators from a tax totals record, tied (S6)."""

    out = {}
    for name, (total, basis, pinned) in OFFICIALS.items():
        value = next(
            (
                e["official"]
                for e in tax["against_official"].get(total, [])
                if e["basis"] == basis
            ),
            None,
        )
        if value is None:
            raise StopError("S6", f"no official {total}/{basis}")
        ok = (
            round(float(value) / 1e7) / 100 == round(pinned / 1e7) / 100
            if name == "nndr3_gross"
            else float(value) == pinned
        )
        if not ok:
            raise StopError("S6", f"official {name} {value} is not {pinned}")
        out[name] = float(value)
    return out


# --- tables -----------------------------------------------------------------------------


def _w(table: pd.DataFrame) -> np.ndarray:
    return table["firm_weight"].to_numpy(np.float64)


def _status(table: pd.DataFrame) -> np.ndarray:
    return table["ons_legal_status"].to_numpy().astype(np.int64)


def s_mask(table: pd.DataFrame) -> np.ndarray:
    """S: in-frame statuses 1-4 with employment of 250 or more."""

    return (
        table["in_frame"].to_numpy(bool)
        & np.isin(_status(table), UK_FIRM_MID_BAND_STATUSES)
        & (table[EMPLOYMENT].to_numpy() >= 250)
    )


def u_mask(table: pd.DataFrame) -> np.ndarray:
    return np.isin(_status(table), U_STATUSES)


def p_reread(seed: int, table: pd.DataFrame) -> dict[str, Any]:
    value = math.fsum(_w(table)[s_mask(table)])
    pinned = P_PINNED.get(seed)
    return {
        "value": value,
        "pinned": pinned,
        "holds": pinned is not None and _close(value, pinned, TOL),
    }


def load_pinned(seed: int, t5ph_builds: Path) -> tuple[pd.DataFrame, dict, dict]:
    """``ref`` (T5-ph's ``step``), pinned (S1)."""

    folder = t5ph_builds / f"seed{seed}" / "step"
    parquet, receipt_path = (
        folder / "uk_firms.parquet",
        folder / "uk_firms.receipt.json",
    )
    pins = {
        "parquet": sha256_file(parquet) == T5PH_STEP_PARQUET[seed],
        "receipt": sha256_file(receipt_path) == T5PH_STEP_RECEIPT[seed],
    }
    if not all(pins.values()):
        raise StopError("S1", f"seed {seed}: T5-ph step pins differ: {pins}")
    table = pd.read_parquet(parquet)
    if len(table) != T5PH_ROWS[seed]:
        raise StopError("S1", f"seed {seed}: {len(table)} rows, not {T5PH_ROWS[seed]}")
    return table, json.loads(receipt_path.read_text()), pins


def load_results(path: Path) -> dict:
    if not Path(path).is_file():
        raise StopError("S1", f"{path} is missing (P9 needs it)")
    if sha256_file(path) != T5PH_RESULTS_SHA256:
        raise StopError("S1", f"{path} differs from its pin")
    return json.loads(Path(path).read_text())


# --- the chain (section 6 call order, from the hook on) --------------------------------


def chain(
    table: pd.DataFrame,
    sources: dict[str, Any],
    seed: int,
    employment: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The build's consumers of headcount, re-run on an exported table.

    With ``employment`` the table's ``ons_employment`` is replaced first (T6's
    hook-time employment). Then: employees and the size band; the paybill
    (``assign_uk_firm_paybill``) and T5's post hoc pay level by size
    (``uk_firm_pay_by_size_factors``, k_g recomputed); mean pay; the
    below-threshold pair (positional draw, default seed); the EA rule flags;
    R&D (receipt seed); RV (positional ties, default seed); the take-up draw
    (receipt seed). Returns the table and the records.
    """

    t = table.copy()
    if employment is not None:
        t[EMPLOYMENT] = np.asarray(employment).astype(t[EMPLOYMENT].dtype)
    status = _status(t)
    employment_now = t[EMPLOYMENT].to_numpy()
    employees = np.asarray(uk_firm_employees(status, employment_now)).astype(
        t[EMPLOYEES].dtype
    )
    t[EMPLOYEES] = employees
    t[BAND] = pd.Series(
        np.asarray(uk_firm_employee_size_bands(employees)).astype(str), index=t.index
    ).astype(t[BAND].dtype)
    before = np.asarray(assign_uk_firm_paybill(t, sources["paybill"]), dtype=np.float64)
    t[PAYBILL] = before
    phi, t5_record = uk_firm_pay_by_size_factors(
        t, t, sources["paybill"], sources["pay_by_size"]
    )
    pay = np.where(phi == 1.0, before, before * phi)
    t[PAYBILL] = pay
    t[MEAN_PAY] = t5._mean_pay(pay, employees)
    below = assign_uk_firm_pay_below_secondary_threshold(
        t, sources["pay_distribution"], threshold_gbp=UK_FIRM_SECONDARY_THRESHOLD_GBP
    )
    t[BELOW_COUNT] = below[BELOW_COUNT].astype(t[BELOW_COUNT].dtype)
    t[BELOW_PAY] = below[BELOW_PAY]
    flags = uk_firm_employment_allowance_flags(status, employment_now)
    t[RULE_CLAIMS] = flags[CLAIMS]
    t[SD_FLAG] = flags[SD_FLAG]
    rd = draw_uk_firm_rd_tax_credits(t, sources["rd"], seed=int(seed))
    t[RD] = rd.qualifying_rd_expenditure
    t[SME] = rd.is_sme
    t[RV] = assign_uk_firm_rateable_value(t, sources["rv"])
    claims, take = t5.takeup_draw(t, sources, int(seed))
    t[CLAIMS] = claims
    w = _w(t)
    records = {
        T5_KEY: t5_record,
        TAKEUP: take,
        RD_KEY: {
            "weighted_expenditure_gbp": float((w * t[RD]).sum()),
            **dict(rd.diagnostics),
        },
        RV_KEY: {"weighted_rateable_value_gbp": float((w * t[RV]).sum())},
        PAYDIST_KEY: {
            "weighted_employees_below": float((w * t[BELOW_COUNT]).sum()),
            "weighted_paybill_below_gbp": float((w * t[BELOW_PAY]).sum()),
        },
        "weighted_paybill_gbp": float((t["firm_weight"] * t[PAYBILL]).sum()),
    }
    return t, {
        "records": records,
        "phi": phi,
        "paybill before T5": before,
        "rd claimant": np.asarray(rd.claimant, dtype=bool),
    }


def _rel_array(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    diff = np.abs(a - b)
    scale = np.maximum(np.abs(a), np.abs(b))
    out = np.zeros(len(a), dtype=np.float64)
    nonzero = diff > 0
    out[nonzero] = np.where(
        scale[nonzero] > 0, diff[nonzero] / np.maximum(scale[nonzero], 1e-300), np.inf
    )
    return out


def compare_columns(
    mine: pd.DataFrame, theirs: pd.DataFrame, columns: tuple[str, ...], tol: float = TOL
) -> dict[str, dict[str, Any]]:
    """Per column: integers, booleans and strings exactly; floats within
    ``tol`` relative (a zero must equal a zero)."""

    ids = theirs["firm_id"].to_numpy()
    out: dict[str, dict[str, Any]] = {}
    for c in columns:
        if c not in mine or c not in theirs:
            out[c] = {"holds": False, "detail": "column missing"}
            continue
        b = theirs[c]
        a = mine[c]
        if pd.api.types.is_bool_dtype(b):
            differ = a.to_numpy(bool) != b.to_numpy(bool)
            rel = differ.astype(np.float64)
            holds = not differ.any()
            kind = "bool (exact)"
        elif pd.api.types.is_integer_dtype(b):
            rel = _rel_array(a.to_numpy(np.float64), b.to_numpy(np.float64))
            differ = a.to_numpy(np.int64) != b.to_numpy(np.int64)
            holds = not differ.any()
            kind = "integer (exact)"
        elif pd.api.types.is_float_dtype(b):
            rel = _rel_array(a.to_numpy(np.float64), b.to_numpy(np.float64))
            differ = rel > 0
            holds = bool(np.all(rel <= tol))
            kind = f"float ({tol:g} relative)"
        else:
            differ = a.astype(str).to_numpy() != b.astype(str).to_numpy()
            rel = differ.astype(np.float64)
            holds = not differ.any()
            kind = "string (exact)"
        worst = float(rel.max()) if len(rel) else 0.0
        out[c] = {
            "holds": bool(holds),
            "kind": kind,
            "worst relative difference": worst,
            "rows differing": int(differ.sum()),
            "rows above tolerance": int((rel > tol).sum())
            if kind.startswith("float")
            else int(differ.sum()),
            "first differing firm_id": [int(x) for x in ids[differ][:5]],
        }
    return out


def record_mismatch(key: str, mine: Any, receipt_record: Any) -> list[str] | bool:
    """``True`` if a re-derived record equals the receipt's at 1e-9, else the
    differing paths. The receipt's R&D record adds ``firm_build``'s status and
    method strings, which the draw does not return; nothing else may differ."""

    bad: list[str] = []
    mine = _jsonable(mine)
    theirs = _jsonable(receipt_record) or {}
    if key == RD_KEY and isinstance(mine, dict) and isinstance(theirs, dict):
        extra = set(theirs) - set(mine)
        if extra - {"status", "method"}:
            bad.append(f"{key}: keys only on the receipt {sorted(extra)}")
        theirs = {k: v for k, v in theirs.items() if k in mine}
    _compare_records(mine, theirs, key, bad, tol=TOL)
    return bad[:20] or True


def reproduce(
    table: pd.DataFrame, receipt: dict, sources: dict[str, Any], t5ph_taxes: dict
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Section 7 item 2 on the unmodified table (S5). No T6 code runs here."""

    out: dict[str, Any] = {
        "source_firm_id equals firm_id (every row)": bool(
            np.array_equal(
                table["source_firm_id"].to_numpy(np.int64),
                table["firm_id"].to_numpy(np.int64),
            )
        ),
        "rows in ascending firm_id (the export's order)": bool(
            table["firm_id"].is_monotonic_increasing
        ),
    }
    frame, info = chain(table, sources, int(receipt["seed"]))
    out["columns"] = compare_columns(frame, table, REPRODUCED_COLUMNS)
    records: dict[str, Any] = {}
    for key in (T5_KEY, TAKEUP, RD_KEY):
        bad: list[str] = []
        records[key] = record_mismatch(key, info["records"][key], receipt.get(key))
    rv_mine = info["records"][RV_KEY]["weighted_rateable_value_gbp"]
    rv_theirs = float(receipt[RV_KEY]["weighted_rateable_value_gbp"])
    records[RV_KEY] = _close(rv_mine, rv_theirs, TOL) or [rv_mine, rv_theirs]
    bad = []
    pd_theirs = {
        k: receipt[PAYDIST_KEY][k]
        for k in ("weighted_employees_below", "weighted_paybill_below_gbp")
    }
    _compare_records(info["records"][PAYDIST_KEY], pd_theirs, PAYDIST_KEY, bad, tol=TOL)
    records[PAYDIST_KEY] = bad or True
    pb_mine = info["records"]["weighted_paybill_gbp"]
    pb_theirs = float(receipt["output"]["weighted_paybill_gbp"])
    records["output.weighted_paybill_gbp"] = _close(pb_mine, pb_theirs, TOL) or [
        pb_mine,
        pb_theirs,
    ]
    out["records"] = records
    tax_table = t5._taxes(table)
    tax_frame = t5._taxes(frame)
    out["P9: doubles on the ref parquet equal tier2-T5ph-results-peuk.json"] = t5.p9(
        tax_table, t5ph_taxes
    )
    out["P9: doubles on the reproduced table equal tier2-T5ph-results-peuk.json"] = (
        t5.p9(tax_frame, t5ph_taxes)
    )
    out["holds"] = bool(
        out["source_firm_id equals firm_id (every row)"]
        and out["rows in ascending firm_id (the export's order)"]
        and all(v["holds"] for v in out["columns"].values())
        and all(v is True for v in records.values())
        and out["P9: doubles on the ref parquet equal tier2-T5ph-results-peuk.json"][
            "holds"
        ]
        and out[
            "P9: doubles on the reproduced table equal tier2-T5ph-results-peuk.json"
        ]["holds"]
    )
    out["failing"] = [c for c, v in out["columns"].items() if not v["holds"]] + [
        k for k, v in records.items() if v is not True
    ]
    return out, frame, {**info, "taxes": tax_table}


# --- T6 (stage 0 only) ------------------------------------------------------------------


def apply_t6(
    table: pd.DataFrame, source: Any, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """The only entry to T6's module: its pure function on the exported
    table (``ons_employment``, ids ``firm_id``). Imported here, so
    ``--reproduce-only`` never loads it. The module's stops keep their codes."""

    from microcosm.build.uk_runtime import (  # noqa: PLC0415
        firm_headcount_250_plus as module,
    )

    try:
        return module.uk_firm_headcount_250_plus_assignment(
            table,
            source,
            seed=int(seed),
            weight_column="firm_weight",
            employment_column=EMPLOYMENT,
            id_column="firm_id",
        )
    except module.UKFirmHeadcount250PlusStopError as error:
        raise StopError(error.code, str(error)) from None


# --- figures shared by stage 0 and the report ------------------------------------------


def public_remap(table: pd.DataFrame, source: Any, seed: int) -> np.ndarray:
    """Step 5's public large remap on a table's hook-time employment."""

    remapped = remap_uk_firm_large_headcount(
        table,
        source,
        seed=int(seed),
        weight_column="firm_weight",
        employment_column=EMPLOYMENT,
    )
    return remapped[EMPLOYMENT].to_numpy(np.int64)


def coverage_record(table: pd.DataFrame, source: Any) -> dict[str, Any]:
    return uk_firm_headcount_coverage_record(table, source, BPE_DIR)


def band_ratios(cov: dict[str, Any]) -> dict[str, Any]:
    by_band = {
        b: cov["by_band"][b]["employees_ratio"]
        for b in UK_FIRM_HEADCOUNT_COVERAGE_BANDS
    }
    model = math.fsum(
        cov["by_band"][b]["model_employees"] for b in UK_FIRM_HEADCOUNT_COVERAGE_BANDS
    )
    return {
        "by band (employees / BPE)": by_band,
        "private employees": model,
        "total / 23,999k (T2)": model / BPE_PRIVATE_EMPLOYEES,
        "total / sum of the 11 bands (coverage record)": cov["totals"][
            "employees_ratio"
        ],
        "businesses by band": {
            b: cov["by_band"][b]["model_businesses"]
            for b in UK_FIRM_HEADCOUNT_COVERAGE_BANDS
        },
    }


def g_ashe(table: pd.DataFrame, denominator: float = ASHE_DENOMINATOR) -> float:
    return math.fsum(_w(table) * table[PAYBILL].to_numpy(np.float64)) / denominator


def _range_line(name: str, rule: str, ref: Any, value: float, rng) -> dict[str, Any]:
    lo, hi = rng
    return {
        "rule": rule,
        "ref": ref,
        "step": value,
        "margin": min(value - lo, hi - value),
        "passes": bool(lo <= value <= hi),
    }


def t_lines(
    cov_ref: dict,
    cov_step: dict,
    tax_ref: dict,
    tax_step: dict,
    g_ref: float,
    g_step: float,
    off: dict[str, float],
) -> dict[str, Any]:
    """T1-T3 and W6a-W6c (section 10.3), read by key."""

    lines: dict[str, Any] = {}
    for band in UK_FIRM_HEADCOUNT_COVERAGE_BANDS:
        r = cov_ref["by_band"][band]["employees_ratio"]
        s = cov_step["by_band"][band]["employees_ratio"]
        lines[f"T1 {band}"] = {
            "rule": "private employees / BPE within ±10%",
            "ref": r,
            "step": s,
            "margin": T1_LIMIT - abs(s - 1.0),
            "passes": bool(abs(s - 1.0) <= T1_LIMIT),
        }
    tr = band_ratios(cov_ref)["total / 23,999k (T2)"]
    ts = band_ratios(cov_step)["total / 23,999k (T2)"]
    lines["T2"] = {
        "rule": "private employees / 23,999k within ±5%",
        "ref": tr,
        "step": ts,
        "margin": T2_LIMIT - abs(ts - 1.0),
        "passes": bool(abs(ts - 1.0) <= T2_LIMIT),
    }
    lines[f"T3 ({G_ASHE})"] = _range_line(
        "T3",
        f"{G_ASHE}: whole-frame weighted paybill / £1,006.6bn in [0.85, 1.25]",
        g_ref,
        g_step,
        T3_RANGE,
    )
    ct = tax_step["totals"]["corporation_tax"]["value"] / off["corporation_tax"]
    lines["W6a"] = _range_line(
        "W6a",
        "CT / HMRC liabilities (£87.945bn) in [0.98, 1.02]",
        tax_ref["totals"]["corporation_tax"]["value"] / off["corporation_tax"],
        ct,
        W6A_RANGE,
    )
    lines["W6b"] = _range_line(
        "W6b",
        "NNDR gross / NNDR3 gross (£35.44bn) in [0.97, 1.03]",
        tax_ref["components"]["rates"]["gross"] / off["nndr3_gross"],
        tax_step["components"]["rates"]["gross"] / off["nndr3_gross"],
        W6B_RANGE,
    )
    lines["W6c"] = _range_line(
        "W6c",
        "EA claimants (doubles) / 1,223,000 in [0.98, 1.02]",
        tax_ref["components"]["ea"]["claimants"] / off["claimants"],
        tax_step["components"]["ea"]["claimants"] / off["claimants"],
        W6C_RANGE,
    )
    lines["passes"] = all(v["passes"] for k, v in lines.items() if k != "passes")
    return lines


def _line_group(name: str) -> str:
    return name.split(" ")[0]


def outcome(t_by_seed: dict[Any, dict]) -> tuple[str, list[str]]:
    """Section 12 after every P holds: "passes", "fails (T3)" (T3 on any
    seed, whatever else fails) or "fails"; and the failing line groups."""

    failed = sorted(
        {
            _line_group(name)
            for t in t_by_seed.values()
            for name, line in t.items()
            if name != "passes" and not line["passes"]
        }
    )
    if not failed:
        return "passes", []
    if "T3" in failed:
        return "fails (T3)", failed
    return "fails", failed


def status_text(result: str, failed: list[str]) -> str:
    if result == "passes":
        text = "T6 passes (post hoc labelled step; base includes T5-ph), P11 pending"
        then = "T7 and T8 start from T6's step (flag on)"
    elif result == "fails (T3)":
        text = (
            f"T6 fails (T3; failing lines {', '.join(failed)}): no re-route, "
            "re-base or tightening; paybill / RTI and NIC go to T8 as information"
        )
        then = "T7 and T8 start from T5-ph's step; T10 blocked for Fable"
    else:
        text = f"T6 fails ({', '.join(failed)})"
        then = "T7 and T8 start from T5-ph's step; T10 blocked for Fable"
    return f"{text}; {then}; {BASE_LABEL}"


def not_run_text(code: str) -> str:
    return (
        f"T6 not run ({code}); T7 and T8 start from T5-ph's step; T10 blocked "
        f"for Fable; {BASE_LABEL}"
    )


def not_judged_text(labels: list[str]) -> str:
    return (
        f"T6 not judged ({', '.join(labels)}); a fix only through a new "
        f"pre-registration; T7 and T8 start from T5-ph's step; {BASE_LABEL}"
    )


def _ea(tax: dict) -> dict:
    return tax["components"]["ea"]


def ea_band_figures(table: pd.DataFrame, doubles: dict, tax: dict) -> dict[str, Any]:
    """Claimants by band, the 1-9 mean per claimant (band cost / band
    claimants) and the 1-9 full-cap share, from the doubles."""

    ea = _ea(tax)
    w = _w(table)
    employees = table[EMPLOYEES].to_numpy()
    allowance = doubles["employment_allowance"]
    micro = (employees >= 1) & (employees <= 9) & (allowance > 0)
    claimants_19 = ea["claimants_by_employee_band"]["1-9"]
    return {
        "claimants by band": dict(ea["claimants_by_employee_band"]),
        "1-9 mean per claimant (£)": (
            ea["cost_by_employee_band"]["1-9"] / claimants_19 if claimants_19 else None
        ),
        "1-9 full-cap share": (
            math.fsum(w[micro & (allowance >= EA_FULL)]) / math.fsum(w[micro])
            if micro.any()
            else None
        ),
        "all-band full-cap share": (
            ea["claimants_at_full_5000"] / ea["claimants"] if ea["claimants"] else None
        ),
    }


def rd_stratum(claimant: np.ndarray, sme: np.ndarray) -> np.ndarray:
    return np.where(claimant, np.where(sme, "sme", "large"), "")


def figures(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    tax_ref: dict,
    tax_step: dict,
    d_ref: dict,
    d_step: dict,
    record: dict,
    rd_ref: dict,
    rd_step: dict,
    stratum_rows: int,
    gbpe: tuple[float, float],
    constants: dict[str, Any],
    off: dict[str, float],
) -> dict[str, Any]:
    """Section 11's figures: every key of ``FIGURE_RANGES`` and the stated
    ones (``_stated``)."""

    w = _w(ref)
    er, es = _ea(tax_ref), _ea(tax_step)
    br, bs = (
        ea_band_figures(ref, d_ref, tax_ref),
        ea_band_figures(step, d_step, tax_step),
    )
    nr, ns = tax_ref["components"]["nic"], tax_step["components"]["nic"]
    rr, rs = tax_ref["components"]["rates"], tax_step["components"]["rates"]
    cr, cs = tax_ref["components"]["ct"], tax_step["components"]["ct"]
    lr, ls = tax_ref["components"]["levy"], tax_step["components"]["levy"]
    vr, vs = (
        tax_ref["totals"]["firm_vat"]["value"],
        tax_step["totals"]["firm_vat"]["value"],
    )
    ct_r = tax_ref["totals"]["corporation_tax"]["value"]
    ct_s = tax_step["totals"]["corporation_tax"]["value"]
    pb_r = math.fsum(w * ref[PAYBILL].to_numpy(np.float64))
    pb_s = math.fsum(w * step[PAYBILL].to_numpy(np.float64))
    emp_r = math.fsum(w * ref[EMPLOYEES].to_numpy(np.float64))
    emp_s = math.fsum(w * step[EMPLOYEES].to_numpy(np.float64))
    den = constants["G-ASHE denominator"]
    out: dict[str, Any] = {
        "EA cost (£) †": es["cost"],
        "1-9 mean per claimant (£) †": bs["1-9 mean per claimant (£)"],
        "1-9 full-cap share †": bs["1-9 full-cap share"],
        "50-249 claimants †": es["claimants_by_employee_band"]["50-249"],
        "paybill step - ref (£) †": pb_s - pb_r,
        "NIC before EA step - ref (£) †": ns["ni_before_allowance"]
        - nr["ni_before_allowance"],
        "NIC after EA / £116.07bn †": ns["ni_after_allowance"] / off["nic"],
        "levy (£) †": ls["total"],
        "|CT step - ref| (£) †": abs(ct_s - ct_r),
        "|rates gross step / ref - 1| †": abs(rs["gross"] / rr["gross"] - 1.0),
        "|charitable relief step - ref| (£) †": abs(
            rs["charitable_rate_relief"] - rr["charitable_rate_relief"]
        ),
        "|rates net step - ref| (£) †": abs(rs["net"] - rr["net"]),
    }
    out["_stated"] = {
        f"{G_ASHE} (ref, step)": [pb_r / den, pb_s / den],
        f"{G_ASHE} headroom to 1.25 (£) (ref, step)": [
            1.25 * den - pb_r,
            1.25 * den - pb_s,
        ],
        f"{G_BPE} (memo M2; ref, step)": list(gbpe),
        "EA cost (ref, step, step - ref)": [
            er["cost"],
            es["cost"],
            es["cost"] - er["cost"],
        ],
        "EA claimants (ref, step)": [er["claimants"], es["claimants"]],
        "EA claimants / 1,223,000 (ref, step)": [
            er["claimants"] / off["claimants"],
            es["claimants"] / off["claimants"],
        ],
        "EA claimants step / ref - 1": es["claimants"] / er["claimants"] - 1.0,
        "EA claimants by band (ref, step)": [
            br["claimants by band"],
            bs["claimants by band"],
        ],
        "1-9 mean per claimant (£) (ref, step)": [
            br["1-9 mean per claimant (£)"],
            bs["1-9 mean per claimant (£)"],
        ],
        "1-9 full-cap share (ref, step)": [
            br["1-9 full-cap share"],
            bs["1-9 full-cap share"],
        ],
        "all-band full-cap share (ref, step)": [
            br["all-band full-cap share"],
            bs["all-band full-cap share"],
        ],
        "paybill (ref, step)": [pb_r, pb_s],
        "paybill / RTI aggregate pay (ref, step; T8)": [
            pb_r / constants["RTI aggregate pay"],
            pb_s / constants["RTI aggregate pay"],
        ],
        "delta paybill / RTI aggregate pay (T8)": (pb_s - pb_r)
        / constants["RTI aggregate pay"],
        "paybill / ONS D.11 (ref, step)": [
            pb_r / constants["ONS D.11"],
            pb_s / constants["ONS D.11"],
        ],
        "whole-frame employees / RTI payrolled (ref, step)": [
            emp_r / constants["RTI payrolled employees"],
            emp_s / constants["RTI payrolled employees"],
        ],
        "NIC before EA (ref, step)": [
            nr["ni_before_allowance"],
            ns["ni_before_allowance"],
        ],
        "NIC after EA (ref, step)": [
            nr["ni_after_allowance"],
            ns["ni_after_allowance"],
        ],
        "NIC after EA / £116.07bn (ref)": nr["ni_after_allowance"] / off["nic"],
        "implied NIC rate on paybill (ref, step)": [
            nr["implied_rate_on_paybill"],
            ns["implied_rate_on_paybill"],
        ],
        "levy (ref, step)": [lr["total"], ls["total"]],
        "levy / £4.1bn (ref, step)": [
            lr["total"] / off["levy"],
            ls["total"] / off["levy"],
        ],
        "levy payers (ref, step)": [lr["payers"], ls["payers"]],
        "CT (ref, step, step - ref)": [ct_r, ct_s, ct_s - ct_r],
        "R&D expenditure credit (ref, step)": [
            cr["rd_expenditure_credit"],
            cs["rd_expenditure_credit"],
        ],
        "R&D large / SME expenditure and claimants (ref, step)": [
            {k: rd_ref.get(k) for k in _RD_FIELDS},
            {k: rd_step.get(k) for k in _RD_FIELDS},
        ],
        "rows that change R&D stratum": stratum_rows,
        "rates gross, SBRR, charitable, net (ref)": [
            rr["gross"],
            rr["small_business_rate_relief"],
            rr["charitable_rate_relief"],
            rr["net"],
        ],
        "rates gross, SBRR, charitable, net (step)": [
            rs["gross"],
            rs["small_business_rate_relief"],
            rs["charitable_rate_relief"],
            rs["net"],
        ],
        "VAT (ref, step, step - ref)": [vr, vs, vs - vr],
        "250-499 businesses / BPE (W_R / 4,290)": record["r_weight"] / R_BUSINESSES,
        "250-499 mean / 346.6": (record["r_employees"] / record["r_weight"])
        / BAND_250_499_MEAN,
    }
    return out


_RD_FIELDS = (
    "model_large_expenditure_gbp",
    "model_sme_expenditure_gbp",
    "weighted_large_claimants",
    "weighted_sme_claimants",
)


def private_over_table12(table: pd.DataFrame, table12: pd.DataFrame) -> float:
    """Section 11.3: weighted private in-frame 250+ firms (statuses 1-4, ONS
    employment) / Table 12's 250+ enterprises of statuses 1-4."""

    cells = table12[
        table12["legal_status"].isin(UK_FIRM_MID_BAND_STATUSES)
        & (table12["employment_band"] == "250+")
    ]
    return math.fsum(_w(table)[s_mask(table)]) / float(cells["enterprises"].sum())


def t5ph_lines_reread(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    tax_ref: dict,
    tax_step: dict,
    take_ref: dict,
    take_step: dict,
    pay_by_size: Any,
) -> dict[str, dict[str, Any]]:
    """Section 11.3: T5-ph's line measures on T6's builds. A report, never
    judged: T5-ph compared with T4a, so no pass or fail is carried over."""

    lines = t5.t_lines(
        t5.cut_ratios(ref, pay_by_size, "A"),
        t5.cut_ratios(step, pay_by_size, "A"),
        tax_ref,
        tax_step,
        take_ref,
        take_step,
    )
    return {
        name: {"ref": v["ref"], "step": v["step"]}
        for name, v in lines.items()
        if name != "passes"
    }


def range_rows(seed: Any, f: dict) -> list[dict[str, Any]]:
    rows = []
    for name, rng in FIGURE_RANGES.items():
        value = f.get(name)
        ok = value is not None and math.isfinite(value) and rng[0] <= value <= rng[1]
        rows.append(
            {
                "seed": seed,
                "figure": name,
                "value": value,
                "range": list(rng),
                "in_range": bool(ok),
            }
        )
    return rows


def unexpected_items(seed: Any, f: dict, rows: list[dict]) -> list[str]:
    """Section 15's unexpected items for one seed."""

    items = [
        f"seed {seed}: {r['figure']} = {_f(r['value'])} outside {r['range']}"
        for r in rows
        if not r["in_range"]
    ]
    stated = f["_stated"]
    if stated["EA cost (ref, step, step - ref)"][2] > 0:
        items.append(f"seed {seed}: EA cost up")
    move = stated["EA claimants step / ref - 1"]
    if abs(move) > CLAIMANTS_UNEXPECTED:
        items.append(f"seed {seed}: EA claimants moved {move:+.4%} (more than 1%)")
    if abs(stated["CT (ref, step, step - ref)"][2]) > CT_UNEXPECTED:
        items.append(f"seed {seed}: CT moved more than £0.5bn")
    if stated["VAT (ref, step, step - ref)"][2] != 0:
        items.append(f"seed {seed}: VAT moved")
    return items


def seeds_disagree(t_by_seed: dict[Any, dict]) -> list[str]:
    items = []
    names = [n for n in next(iter(t_by_seed.values())) if n != "passes"]
    for line in names:
        values = {s: t[line]["passes"] for s, t in t_by_seed.items()}
        if len(set(values.values())) > 1:
            items.append(f"seeds disagree on {line}: {values}")
    return items


# --- P4 / section 9's loci and P6's construction ---------------------------------------


def takeup_pool(
    table: pd.DataFrame, takeup: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eligibility, the take-up size band and the weighted eligible count per
    band, as the take-up draw reads them (claims from the rule)."""

    rule = table.assign(**{CLAIMS: table[RULE_CLAIMS].to_numpy(bool)})
    eligible = uk_firm_employment_allowance_eligible(rule)["eligible"]
    edges = np.array(
        [b.lower for b in uk_firm_employment_allowance_takeup_bands(takeup)],
        dtype=np.float64,
    )
    band = (
        np.searchsorted(edges, table[EMPLOYEES].to_numpy(np.float64), side="right") - 1
    )
    eligible = eligible & (band >= 0)
    w = _w(table)
    pool = np.array(
        [math.fsum(w[eligible & (band == i)]) for i in range(len(edges))],
        dtype=np.float64,
    )
    return eligible, band, pool


def claims_locus(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    takeup: Any,
    k: np.ndarray,
    in_groups: np.ndarray,
) -> np.ndarray:
    """Section 9 row 11 as amended by A10."""

    e_r, b_r, pool_r = takeup_pool(ref, takeup)
    e_s, b_s, pool_s = takeup_pool(step, takeup)
    moved = np.flatnonzero(pool_r != pool_s)
    in_moved_band = (e_r & np.isin(b_r, moved)) | (e_s & np.isin(b_s, moved))
    return k & (e_r | e_s) & (in_groups | in_moved_band)


def rv_rounding(ref: pd.DataFrame, step: pd.DataFrame) -> np.ndarray:
    """A11: rows whose rateable value differs by no more than rounding."""

    a, b = ref[RV].to_numpy(np.float64), step[RV].to_numpy(np.float64)
    gap = np.abs(b - a)
    return (gap <= RV_ABS_TOL) | (gap <= RV_REL_TOL * np.maximum(np.abs(a), np.abs(b)))


def locus_violations(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    sources: dict[str, Any],
    claimant_ref: np.ndarray,
    claimant_step: np.ndarray,
) -> dict[str, Any]:
    """Section 9's loci (P4 at the build; S7 at stage 0)."""

    d = {c: _differing_rows(ref, step, c) for c in ref.columns}
    rows_differing = {c: int(d[c].sum()) for c in LISTED_COLUMNS}
    s = s_mask(ref)
    u = u_mask(ref)
    emp_r, emp_s = ref[EMPLOYMENT].to_numpy(), step[EMPLOYMENT].to_numpy()
    n_r, n_s = ref[EMPLOYEES].to_numpy(), step[EMPLOYEES].to_numpy()
    k = (~u) & ((n_r >= 1) | (n_s >= 1))
    groups = uk_firm_pay_by_size_groups(ref, sources["paybill"])
    changed_s = s & d[EMPLOYMENT]
    in_groups = np.isin(groups, sorted(set(groups[changed_s])))
    pay_locus = k & in_groups
    sections = ref["firm_sic_section"].astype(str).to_numpy()
    company = (_status(ref) == 1) & (ref["firm_turnover"].to_numpy(np.float64) > 0)
    rd_locus = company & np.isin(sections, sorted(set(sections[changed_s])))
    lowest = (
        min(int(emp_r[s].min()), int(emp_s[s].min()))
        if s.any()
        else np.iinfo(np.int64).max
    )
    england = ref["firm_in_england"].to_numpy(bool)
    rv_locus = england & ((emp_r >= lowest) | (emp_s >= lowest))
    # A11: outside the locus only, a rounding difference counts as unchanged.
    rounding = d[RV] & ~rv_locus & rv_rounding(ref, step)
    rv_gap = np.abs(step[RV].to_numpy(np.float64) - ref[RV].to_numpy(np.float64))
    a11 = {
        "rows": int(rounding.sum()),
        "largest difference (£)": float(rv_gap[rounding].max(initial=0.0)),
    }
    d[RV] = d[RV] & ~rounding
    allowed = {
        EMPLOYMENT: s,
        EMPLOYEES: s,
        BAND: s,
        PAYBILL: pay_locus,
        MEAN_PAY: pay_locus,
        BELOW_COUNT: s,
        BELOW_PAY: pay_locus,
        SME: s | claimant_ref | claimant_step,
        RV: rv_locus,
        RD: rd_locus,
        CLAIMS: claims_locus(ref, step, sources["takeup"], k, in_groups),
    }
    outside = {c: int((d[c] & ~allowed[c]).sum()) for c in LISTED_COLUMNS}
    unlisted = {
        c: int(d[c].sum())
        for c in ref.columns
        if c not in LISTED_COLUMNS and d[c].any()
    }
    any_diff = np.zeros(len(ref), dtype=bool)
    for c in ref.columns:
        if c != RV:
            any_diff |= d[c]
    union = np.zeros(len(ref), dtype=bool)
    for mask in allowed.values():
        union |= mask
    every = np.zeros(len(ref), dtype=bool)
    for c in ref.columns:
        every |= d[c]
    w = _w(ref)
    rv_r = math.fsum(w * ref[RV].to_numpy(np.float64))
    rv_s = math.fsum(w * step[RV].to_numpy(np.float64))
    status = _status(step)
    exact = {
        "no U row differs in any column but firm_rateable_value (S10)": not bool(
            np.any(any_diff & u)
        ),
        "no row outside every section 9 locus differs": not bool(
            np.any(every & ~union)
        ),
        "no column outside section 9 differs (S7)": not unlisted,
        "firm_employees = employment less proprietors (step)": bool(
            np.array_equal(n_s, np.asarray(uk_firm_employees(status, emp_s)))
        ),
        "firm_employee_size_band follows firm_employees (step)": bool(
            np.array_equal(
                np.asarray(uk_firm_employee_size_bands(n_s)).astype(str),
                step[BAND].astype(str).to_numpy(),
            )
        ),
        "firm_mean_pay = firm_paybill / firm_employees (step)": bool(
            np.array_equal(
                step[MEAN_PAY].to_numpy(np.float64),
                t5._mean_pay(step[PAYBILL].to_numpy(np.float64), n_s),
            )
        ),
        "total rateable value within 1e-6 relative": _rel(rv_s, rv_r) <= 1e-6,
    }
    return {
        "holds": all(v == 0 for v in outside.values()) and all(exact.values()),
        "outside": outside,
        "unlisted columns differing": unlisted,
        "exact": exact,
        "rows differing": rows_differing,
        A11_FIELD: a11,
        "rows in locus": {c: int(allowed[c].sum()) for c in LISTED_COLUMNS},
    }


def construction_checks(
    seed: int,
    ref: pd.DataFrame,
    step: pd.DataFrame,
    record: dict,
    t5_record: dict,
    before_t5: np.ndarray,
    sources: dict[str, Any],
    rseed: int,
) -> dict[str, Any]:
    """P6 (section 10.2), each item with the stop it maps to at stage 0."""

    w = _w(ref)
    s = s_mask(ref)
    items: dict[str, dict[str, Any]] = {}

    def item(name: str, code: str, holds: bool, **detail: Any) -> None:
        items[name] = {"code": code, "holds": bool(holds), **detail}

    p = p_reread(seed, ref)
    item(
        "P re-read equals section 2 item 2 (A13)",
        "S2",
        p["holds"],
        value=p["value"],
        pinned=p["pinned"],
    )
    after_a = public_remap(ref, sources["bpe"], rseed)
    new_emp = step[EMPLOYMENT].to_numpy(np.int64)
    top = s & (after_a >= 500)
    item(
        "top blocks equal remap_uk_firm_large_headcount's output",
        "S3",
        np.array_equal(new_emp[top], after_a[top]),
        rows=int(top.sum()),
    )
    for field, (target, limit) in P6_COUNTS.items():
        value = float(record[field])
        item(
            f"{field} within {limit:.0%} of {target:,.0f}",
            "S3",
            abs(value / target - 1.0) <= limit,
            value=value,
        )
    r = s & (after_a <= 499)
    employees = step[EMPLOYEES].to_numpy()
    item(
        "every R row's employees in [250, 499]",
        "S4",
        bool(np.all((employees[r] >= 250) & (employees[r] <= 499))),
        rows=int(r.sum()),
    )
    item(
        "R's employee residual in [0, 1,487]",
        "S4",
        0.0 <= float(record["r_employee_residual"]) <= RESIDUAL_LIMIT,
        value=float(record["r_employee_residual"]),
    )
    item("clipped is false", "S4", record["clipped"] is False)
    item(
        "the record's R equals the remap's (rows, weight)",
        "S4",
        int(record["r_rows"]) == int(r.sum())
        and _close(float(record["r_weight"]), math.fsum(w[r]), TIGHT),
    )
    item(
        "W_R in [2,980, 5,948]",
        "S3",
        FEASIBLE[0] <= float(record["r_weight"]) <= FEASIBLE[1],
        value=float(record["r_weight"]),
    )
    item(
        "rows outside S keep their employment",
        "S7",
        np.array_equal(new_emp[~s], ref[EMPLOYMENT].to_numpy(np.int64)[~s]),
    )
    worst = max(
        (
            _rel(float(e["paybill_after"]), float(e["paybill_before"]))
            for e in t5_record["groups"].values()
        ),
        default=0.0,
    )
    item(
        "T5: each group's non-U paybill held (1e-9 relative)",
        "P6",
        worst <= TOL,
        worst=worst,
    )
    groups = uk_firm_pay_by_size_groups(step, sources["paybill"])
    k = (~u_mask(step)) & (employees >= 1)
    pay = step[PAYBILL].to_numpy(np.float64)
    tie = 0.0
    for g, entry in t5_record["groups"].items():
        m = k & (groups == g)
        tie = max(
            tie,
            _rel(math.fsum((w * before_t5)[m]), float(entry["paybill_before"])),
            _rel(math.fsum((w * pay)[m]), float(entry["paybill_after"])),
        )
    item(
        "T5: the record's group paybills equal the table's", "P6", tie <= TOL, worst=tie
    )
    mean = uk_firm_paybill_mean_pay(step, sources["paybill"])
    rel = _rel_array(before_t5, employees * mean)
    item(
        "OS105: before T5, paybill = employees x group mean on every row",
        "P6",
        float(rel.max(initial=0.0)) <= TIGHT,
        worst=float(rel.max(initial=0.0)),
    )
    n_old = ref[EMPLOYEES].to_numpy(np.float64)
    gap = g_ashe(step) - g_ashe(ref)
    identity = math.fsum(w * (employees - n_old) * mean) / ASHE_DENOMINATOR
    item(
        f"OS105: expected {G_ASHE} - base {G_ASHE} = sum w x delta e x group mean "
        "/ denominator (1e-9 of the step ratio; T5 holds group paybill to 1e-9)",
        "P6",
        abs(gap - identity) <= TOL * max(abs(g_ashe(step)), 1.0),
        gap=gap,
        identity=identity,
    )
    first = next((v["code"] for v in items.values() if not v["holds"]), None)
    return {
        "holds": first is None,
        "first stop": first,
        "items": items,
        "_after_a": after_a,
    }


# --- stage 0 (section 7) --------------------------------------------------------------


def memos(
    ref: pd.DataFrame,
    expected: pd.DataFrame,
    after_a: np.ndarray,
    source: Any,
    gbpe: tuple[float, float],
    den: float,
) -> dict[str, Any]:
    """M1-M4 (section 4). Never switched to; no line reads them."""

    w = _w(ref)
    s = s_mask(ref)
    status = _status(ref)
    r = s & (after_a <= 499)
    m1_employees = np.asarray(uk_firm_employees(status, after_a))
    remap_only = ref.assign(
        **{
            EMPLOYMENT: after_a.astype(ref[EMPLOYMENT].dtype),
            EMPLOYEES: m1_employees.astype(ref[EMPLOYEES].dtype),
        }
    )
    m1_band = coverage_record(remap_only, source)["by_band"]["250-499"]
    out: dict[str, Any] = {
        "M1 step 5's own 250-499 assignment (replaced by T6)": {
            "rows": int(r.sum()),
            "weight": math.fsum(w[r]),
            "weighted employees": math.fsum((w * m1_employees)[r]),
            "weighted employees / 1,487,000": math.fsum((w * m1_employees)[r])
            / R_TARGET,
            "private 250-499 band employees / BPE (remap alone)": m1_band[
                "employees_ratio"
            ],
        },
        f"M2 {G_BPE} (receipt basis; not the line)": {
            "ref": gbpe[0],
            "expected": gbpe[1],
        },
    }
    m3 = {}
    for label, table in (("ref", ref), ("expected", expected)):
        st = _status(table)
        frame = table["in_frame"].to_numpy(bool)
        pay = w * table[PAYBILL].to_numpy(np.float64)
        m3[label] = {
            "in-frame statuses 1-4 / £1,006.6bn": math.fsum(
                pay[frame & np.isin(st, UK_FIRM_MID_BAND_STATUSES)]
            )
            / den,
            "statuses 5-6 / £1,006.6bn (never read as structure)": math.fsum(
                pay[np.isin(st, U_STATUSES)]
            )
            / den,
            "status 7 / £1,006.6bn": math.fsum(pay[st == 7]) / den,
            "out of frame / £1,006.6bn": math.fsum(pay[~frame]) / den,
        }
    out[f"M3 {G_ASHE} by group (OS78)"] = m3
    m4 = {}
    for label, table in (("ref", ref), ("expected", expected)):
        n = table[EMPLOYEES].to_numpy(np.float64)
        m4[label] = {
            "whole-frame weighted employees, 250+": math.fsum((w * n)[n >= 250]),
            "whole-frame weighted employees, 1000+": math.fsum((w * n)[n >= 1000]),
        }
    out["M4 whole-frame 250+ and 1000+ employees (artefacts, OS78)"] = m4
    return out


def os105(
    ref: pd.DataFrame,
    expected: pd.DataFrame,
    before_t5: np.ndarray,
    sources: dict[str, Any],
    den: float,
) -> dict[str, Any]:
    """Section 7 item 5: the paybill precondition at T5's hook, and expected
    G-ASHE - base G-ASHE = sum w x delta employees x group mean / den."""

    w = _w(ref)
    mean = uk_firm_paybill_mean_pay(expected, sources["paybill"])
    n_new = expected[EMPLOYEES].to_numpy(np.float64)
    n_old = ref[EMPLOYEES].to_numpy(np.float64)
    pre = _rel_array(before_t5, n_new * mean)
    gap = g_ashe(expected, den) - g_ashe(ref, den)
    identity = math.fsum(w * (n_new - n_old) * mean) / den
    return {
        "before T5, paybill = employees x group mean (max relative)": float(
            pre.max(initial=0.0)
        ),
        "precondition holds": float(pre.max(initial=0.0)) <= TIGHT,
        f"expected {G_ASHE} - base {G_ASHE}": gap,
        "sum w x delta employees x group mean / denominator": identity,
        "identity holds (1e-9 relative)": _rel(gap, identity) <= TOL,
    }


def delta_paybill(
    ref: pd.DataFrame, expected: pd.DataFrame
) -> tuple[dict[str, float], dict[str, Any]]:
    w = _w(ref)
    dp = w * (
        expected[PAYBILL].to_numpy(np.float64) - ref[PAYBILL].to_numpy(np.float64)
    )
    sections = ref["firm_sic_section"].astype(str).to_numpy()
    by_section = {s: math.fsum(dp[sections == s]) for s in sorted(set(sections))}
    total = math.fsum(dp)
    i = int(np.argmax(np.abs(dp))) if len(dp) else 0
    largest = {
        "firm_id": int(ref["firm_id"].iloc[i]),
        "weighted delta paybill (£)": float(dp[i]),
        "share of total delta paybill": float(dp[i] / total) if total else None,
        "total delta paybill (£)": total,
    }
    return by_section, largest


def per_row_frame(expected: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "firm_id": expected["firm_id"].to_numpy(),
            **{c: expected[c].to_numpy() for c in LISTED_COLUMNS},
        }
    )


def stage0_seed(
    seed: int,
    table: pd.DataFrame,
    receipt: dict,
    sources: dict[str, Any],
    repro: dict[str, Any],
    ref_info: dict[str, Any],
) -> dict[str, Any]:
    """Section 7 items 3-5 for one seed (no writes). Raises ``StopError``."""

    rseed = int(receipt["seed"])
    p = p_reread(seed, table)
    if not p["holds"]:
        raise StopError(
            "S2", f"seed {seed}: P re-read {p['value']} is not {p['pinned']}"
        )
    new_employment, record = apply_t6(table, sources["bpe"], rseed)
    expected, info = chain(table, sources, rseed, new_employment)
    construction = construction_checks(
        seed,
        table,
        expected,
        record,
        info["records"][T5_KEY],
        info["paybill before T5"],
        sources,
        rseed,
    )
    after_a = construction.pop("_after_a")
    if not construction["holds"]:
        raise StopError(
            construction["first stop"],
            f"seed {seed}: construction: "
            + json.dumps(
                _jsonable(
                    {k: v for k, v in construction["items"].items() if not v["holds"]}
                ),
                default=str,
            ),
        )
    loci = locus_violations(
        table, expected, sources, ref_info["rd claimant"], info["rd claimant"]
    )
    if not loci["holds"]:
        raise StopError(
            "S7",
            f"seed {seed}: section 9 loci: "
            + json.dumps(
                _jsonable({"outside": loci["outside"], "exact": loci["exact"]})
            ),
        )
    den = sources["constants"]["G-ASHE denominator"]
    d_ref, d_exp = uk_firm_tax_doubles(table), uk_firm_tax_doubles(expected)
    tax_ref, tax_exp = ref_info["taxes"], t5._taxes(expected)
    off = officials(tax_ref)
    cov_ref, cov_exp = (
        coverage_record(table, sources["bpe"]),
        coverage_record(expected, sources["bpe"]),
    )
    gbpe_ref = float(receipt["uk_firm_headcount"][GBPE_FIELD])
    gbpe_den = float(receipt["output"]["weighted_paybill_gbp"]) / gbpe_ref
    gbpe = (gbpe_ref, math.fsum(_w(expected) * expected[PAYBILL]) / gbpe_den)
    g_ref, g_exp = g_ashe(table, den), g_ashe(expected, den)
    lines = t_lines(cov_ref, cov_exp, tax_ref, tax_exp, g_ref, g_exp, off)
    strata = int(
        np.sum(
            rd_stratum(ref_info["rd claimant"], table[SME].to_numpy(bool))
            != rd_stratum(info["rd claimant"], expected[SME].to_numpy(bool))
        )
    )
    fig = figures(
        table,
        expected,
        tax_ref,
        tax_exp,
        d_ref,
        d_exp,
        record,
        receipt.get(RD_KEY, {}),
        info["records"][RD_KEY],
        strata,
        gbpe,
        sources["constants"],
        off,
    )
    rows = range_rows(seed, fig)
    by_section, largest = delta_paybill(table, expected)
    t5_record = info["records"][T5_KEY]
    return {
        "receipt seed": rseed,
        "inputs": {
            "T5-ph step parquet": T5PH_STEP_PARQUET[seed],
            "T5-ph step receipt": T5PH_STEP_RECEIPT[seed],
        },
        "reproduction": repro,
        "record": record,
        "construction (P6)": construction,
        "loci (section 9)": loci,
        "P3 at stage 0": loci["exact"]["no column outside section 9 differs (S7)"],
        "band ratios": {"ref": band_ratios(cov_ref), "expected": band_ratios(cov_exp)},
        "coverage record (expected)": cov_exp,
        f"expected {G_ASHE}": g_exp,
        f"{G_ASHE}, ref": g_ref,
        f"expected {G_ASHE} headroom to 1.25 (£)": 1.25 * den
        - math.fsum(_w(expected) * expected[PAYBILL]),
        "expected lines (not a verdict)": lines,
        "memos": memos(table, expected, after_a, sources["bpe"], gbpe, den),
        "OS105": os105(table, expected, info["paybill before T5"], sources, den),
        "delta paybill by SIC section (£)": by_section,
        "largest row's share of delta paybill": largest,
        "figures": {k: v for k, v in fig.items() if k != "_stated"},
        "stated": fig["_stated"],
        "ranges": rows,
        "unexpected (sealed)": unexpected_items(seed, fig, rows),
        "T5 record": t5_record,
        "k_g by group": {g: e["k"] for g, e in t5_record["groups"].items()},
        "take-up record": info["records"][TAKEUP],
        "R&D record": info["records"][RD_KEY],
        "RV record": info["records"][RV_KEY],
        "pay distribution record": info["records"][PAYDIST_KEY],
        "tax totals": tax_exp,
        "tax totals, ref": tax_ref,
        "officials": off,
        "_expected": expected,
    }


def _jdump(value: Any, n: int = 6000) -> str:
    return json.dumps(_jsonable(value), default=str)[:n]


def render_stage0(out: dict) -> str:
    lines = ["# T6 stage 0 (sealed expectations)", ""]
    lines += [
        f"- {BASE_LABEL}",
        f"- {IN_SAMPLE_LABEL}",
        f"- guard names: {GUARD_NAMES}",
        f"- commit {out.get('commit')}; written {out.get('written')}",
        "- stage 0 reads no line as a verdict; the lines' expected values follow",
    ]
    for seed, s in out["seeds"].items():
        rec = s["record"]
        lines += ["", f"## seed {seed}", ""]
        lines.append(f"- reproduction holds: {s['reproduction']['holds']}")
        lines.append(
            f"- W_R {rec['r_weight']:.3f}; mu* {rec['mu_star']:.9f}; ratio "
            f"{rec['ratio']:.9f}; employee residual {rec['r_employee_residual']:.3f}; "
            f"count residual {rec['r_count_residual']:.3f}; edge rows "
            f"{rec['top_block_edge_rows']} (200-249 edge {rec['edge_200_249_rows']})"
        )
        lines.append(
            f"- expected {G_ASHE} {s[f'expected {G_ASHE}']:.6f} (ref "
            f"{s[f'{G_ASHE}, ref']:.6f}); headroom to 1.25 "
            f"£{s[f'expected {G_ASHE} headroom to 1.25 (£)']:,.0f}"
        )
        for name, line in s["expected lines (not a verdict)"].items():
            if name != "passes":
                lines.append(
                    f"- {name}: ref {_f(line['ref'])}, expected {_f(line['step'])}, "
                    f"margin {_f(line['margin'])}"
                )
        lines.append(f"- band ratios: {_jdump(s['band ratios'])}")
        lines.append(f"- memos: {_jdump(s['memos'])}")
        lines.append(f"- OS105: {_jdump(s['OS105'])}")
        lines.append(
            f"- delta paybill by section: {_jdump(s['delta paybill by SIC section (£)'])}"
        )
        lines.append(
            f"- largest row: {_jdump(s['largest row' + chr(39) + 's share of delta paybill'])}"
        )
        lines.append("- section 11 figures (ranges, all †):")
        for r in s["ranges"]:
            lines.append(
                f"  - {r['figure']}: {_f(r['value'])} in {r['range']}: {r['in_range']}"
            )
        lines.append(f"- stated: {_jdump(s['stated'], 8000)}")
        lines.append(f"- k_g by group: {_jdump(s['k_g by group'])}")
        lines.append(f"- construction (P6): {_jdump(s['construction (P6)'])}")
        lines.append(
            f"- loci: rows differing {s['loci (section 9)']['rows differing']}; "
            f"rows in locus {s['loci (section 9)']['rows in locus']}; A11 "
            f"{s['loci (section 9)'][A11_FIELD]}"
        )
    lines += ["", "## Unexpected (sealed)", ""]
    lines += [f"- {u}" for u in out["unexpected"]] or ["- none"]
    return "\n".join(lines) + "\n"


def note_stop(notes: Path | None, mode: str, commit: str, stop: StopError) -> None:
    """A14: a stop is kept in the notes; an earlier one is never overwritten."""

    if notes is None or not notes.is_dir():
        return
    stamp = re.sub(r"[^0-9T]", "", utc_now())
    path = notes / f"{STEM}-stop-{stop.code}-{stamp}.md"
    n = 1
    while path.exists():
        n += 1
        path = notes / f"{STEM}-stop-{stop.code}-{stamp}-{n}.md"
    path.write_text(
        f"# T6 stop {stop.code} ({mode})\n\n"
        f"- status: {not_run_text(stop.code)}\n"
        f"- commit {commit}; written {utc_now()}\n"
        f"- {BASE_LABEL}\n- {IN_SAMPLE_LABEL}\n\n{stop}\n"
    )


def seal_refusal(args: argparse.Namespace) -> str | None:
    """A14: one seal, of the three pre-registered seeds, never overwritten."""

    if sorted(args.seeds) != sorted(SEEDS):
        return f"stage 0 seals seeds {list(SEEDS)} together, not {args.seeds}"
    if args.notes is None or not args.notes.is_dir():
        return f"no notes folder at {args.notes}: the seal and stops are kept there"
    for path in (args.out / "expected.json", args.notes / f"{STEM}-expected.json"):
        if path.exists():
            return f"a seal exists at {path}; it is never overwritten"
    return None


def run_stage0(args: argparse.Namespace) -> int:
    clean, dirty, commit = clean_tree()
    if not clean:
        print(f"refused: uncommitted changes:\n{dirty}", file=sys.stderr)
        return 2
    refusal = seal_refusal(args)
    if refusal is not None:
        print(f"refused: {refusal}", file=sys.stderr)
        return 2
    rule7 = r7()
    if not rule7["holds"]:
        print(f"refused: R7 fails: {json.dumps(_jsonable(rule7))}", file=sys.stderr)
        return 2
    try:
        s8 = s8_readers(_read_work(FIRM_BUILD))
        if not s8["holds"]:
            raise StopError("S8", f"downstream readers differ from section 6: {s8}")
        sources = read_sources()
        t5ph = load_results(args.t5ph_results)
        started = utc_now()
        seeds: dict[str, Any] = {}
        for seed in args.seeds:
            t0 = time.time()
            table, receipt, _ = load_pinned(seed, args.t5ph_builds)
            pins = bpe_pins([receipt])
            if not pins["holds"]:
                raise StopError("S6", f"seed {seed}: {pins['detail']}")
            repro, _, ref_info = reproduce(
                table, receipt, sources, t5ph["taxes"][str(seed)]["step"]
            )
            if not repro["holds"]:
                raise StopError(
                    "S5", f"seed {seed}: reproduction fails: {repro['failing']}"
                )
            seeds[str(seed)] = stage0_seed(
                seed, table, receipt, sources, repro, ref_info
            )
            progress(f"stage 0 seed {seed}: {time.time() - t0:.1f} s")
    except StopError as stop:
        note_stop(args.notes, "stage 0", commit, stop)
        print(f"stop {stop}")
        print(f"status: {not_run_text(stop.code)}")
        print(f"- {IN_SAMPLE_LABEL}")
        return 2
    # Every seed is computed; now write.
    args.out.mkdir(parents=True, exist_ok=True)
    per_row = {}
    for seed, s in seeds.items():
        path = args.out / f"expected_rows_seed{seed}.parquet"
        per_row_frame(s.pop("_expected")).to_parquet(path, index=False)
        per_row[seed] = {"file": path.name, "sha256": sha256_file(path)}
    unexpected = [u for s in seeds.values() for u in s["unexpected (sealed)"]]
    unexpected += seeds_disagree(
        {k: v["expected lines (not a verdict)"] for k, v in seeds.items()}
    )
    out = {
        "kind": "t6_stage0_expected",
        "base": BASE_LABEL,
        "in-sample": IN_SAMPLE_LABEL,
        "guard names": GUARD_NAMES,
        "commit": commit,
        "R7": rule7,
        "S8": s8,
        "started": started,
        "sources sha256": sources["sha256"],
        "constants": sources["constants"],
        "per-row files": per_row,
        "seeds": seeds,
        "unexpected": unexpected,
        "verdict": "none (stage 0 reads no line as a verdict, section 7 item 6)",
    }
    out["written"] = utc_now()
    path = args.out / "expected.json"
    path.write_text(json.dumps(_jsonable(out), indent=1, default=str) + "\n")
    sha = sha256_file(path)
    text = (
        render_stage0(out) + f"\nexpected.json sha256 {sha}, written {out['written']}\n"
    )
    shutil.copyfile(path, args.notes / f"{STEM}-expected.json")
    for entry in per_row.values():
        shutil.copyfile(
            args.out / entry["file"], args.notes / f"{STEM}-{entry['file']}"
        )
    (args.notes / f"{STEM}-stage0.md").write_text(text)
    print(text)
    return 0


# --- reproduce-only (section 7 items 1-2) ----------------------------------------------


def render_reproduce(out: dict) -> str:
    lines = ["# T6 reproduction on the unmodified ref (section 7 items 1-2)", ""]
    lines += [
        f"- {BASE_LABEL}",
        f"- {IN_SAMPLE_LABEL}",
        f"- commit {out['commit']}; uncommitted: {out['dirty'] or 'none'}",
        f"- status: **{out['status']}**",
    ]
    for seed, r in out["seeds"].items():
        lines += ["", f"## seed {seed}", ""]
        if "stop" in r:
            lines.append(f"- stop: {r['stop']}")
            continue
        lines.append(f"- pins: {r['pins']}")
        rep = r["reproduction"]
        for k in (
            "source_firm_id equals firm_id (every row)",
            "rows in ascending firm_id (the export's order)",
        ):
            lines.append(f"- {k}: {rep[k]}")
        lines.append("")
        lines.append("| column | kind | holds | worst relative | rows differing |")
        lines.append("|---|---|---|---|---|")
        for c, v in rep["columns"].items():
            lines.append(
                f"| {c} | {v.get('kind')} | {v['holds']} | "
                f"{v.get('worst relative difference', 0):.3e} | "
                f"{v.get('rows differing')} |"
            )
        lines.append("")
        for k, v in rep["records"].items():
            lines.append(f"- record {k}: {v if v is True else _jdump(v, 2000)}")
        for k in (
            "P9: doubles on the ref parquet equal tier2-T5ph-results-peuk.json",
            "P9: doubles on the reproduced table equal tier2-T5ph-results-peuk.json",
        ):
            lines.append(f"- {k}: {rep[k]['holds']} {rep[k]['detail'] or ''}")
        lines.append(f"- holds: {rep['holds']}")
    return "\n".join(lines) + "\n"


def run_reproduce(args: argparse.Namespace) -> int:
    clean, dirty, commit = clean_tree()
    out: dict[str, Any] = {
        "kind": "t6_reproduce_only",
        "base": BASE_LABEL,
        "in-sample": IN_SAMPLE_LABEL,
        "commit": commit,
        "dirty": dirty,
        "seeds": {},
    }
    code = None
    try:
        sources = read_sources()
        t5ph = load_results(args.t5ph_results)
    except StopError as stop:
        code = stop.code
        out["stop"] = str(stop)
    if code is None:
        for seed in args.seeds:
            t0 = time.time()
            try:
                table, receipt, pins = load_pinned(seed, args.t5ph_builds)
            except StopError as stop:
                out["seeds"][str(seed)] = {"stop": str(stop)}
                code = code or stop.code
                continue
            repro, _, _ = reproduce(
                table, receipt, sources, t5ph["taxes"][str(seed)]["step"]
            )
            out["seeds"][str(seed)] = {"pins": pins, "reproduction": repro}
            if not repro["holds"]:
                code = code or "S5"
            progress(f"reproduce seed {seed}: {time.time() - t0:.1f} s")
    out["status"] = (
        "reproduction holds on every seed (items 1-2; no T6 code run)"
        if code is None
        else f"stop {code}: T6 would not run"
    )
    if code is not None:
        detail = out.get("stop") or {
            s: v.get("stop") or v["reproduction"]["failing"]
            for s, v in out["seeds"].items()
        }
        note_stop(args.notes, "reproduce only", commit, StopError(code, str(detail)))
    text = render_reproduce(out)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "reproduce.json").write_text(
            json.dumps(_jsonable(out), indent=1, default=str) + "\n"
        )
        (args.out / "reproduce.md").write_text(text)
    print(text)
    return 0 if code is None else 2


# --- A15: the commit --------------------------------------------------------------------


def commit_check(sealed: str | None, head: str, git_fn=None) -> dict[str, Any]:
    """A15: ``head`` is stage 0's commit, or differs from it only in the
    changelog fragment and the plan paragraph."""

    run = git_fn or git
    if not sealed:
        return {"holds": False, "sealed": sealed, "head": head, "changed": None}
    changed = [] if sealed == head else run("diff", "--name-only", sealed, head).split()
    return {
        "holds": set(changed) <= {CHANGELOG, PLAN},
        "sealed": sealed,
        "head": head,
        "changed": changed,
    }


# --- builds (section 8) ----------------------------------------------------------------


def _build(seed: int, out: Path) -> dict[str, Any]:
    """T5-ph's ``step`` recipe plus ``headcount_250_plus``; no
    ``pay_spread_lambda``."""

    rules = MixDoubleRules()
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
        pay_by_size_dir=PAY_BY_SIZE_DIR,
        pay_by_size_post_hoc=True,
        headcount_250_plus=True,
        **REFERENCE_DIRS,
    )


def make_builds(
    builds: Path, seeds: list[int], commit: str, expected_meta: dict[str, Any]
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "commit": commit,
        "expected.json": expected_meta,
        "ref": "T5-ph's step (not rebuilt)",
        "builds": {},
    }
    stops: list[str] = []
    for seed in seeds:
        folder = builds / f"seed{seed}" / "step"
        started = time.time()
        start_utc = utc_now()
        if start_utc <= expected_meta["time"]:
            stops.append("expected.json is not older than the build")
            break
        try:
            _build(seed, folder)
        except ValueError as error:
            code = getattr(error, "code", "S4")
            stops.append(f"{code}: seed {seed} step: the build raised")
            print(f"seed {seed} step: refused: {error}", file=sys.stderr)
            continue
        ended = time.time()
        provenance["builds"][f"{seed}/step"] = {
            "start": start_utc,
            "end": utc_now(),
            "seconds": round(ended - started, 1),
            "sha256": sha256_file(folder / "uk_firms.parquet"),
            "receipt sha256": sha256_file(folder / "uk_firms.receipt.json"),
        }
        progress(f"seed {seed} step: {ended - started:.1f} s")
    (builds / "report").mkdir(parents=True, exist_ok=True)
    (builds / "report" / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    return {"provenance": provenance, "stops": stops}


# --- P1-P10 ---------------------------------------------------------------------------


def p1(seed: int, sha: str, rsha: str) -> dict[str, Any]:
    holds = sha == T5PH_STEP_PARQUET[seed] and rsha == T5PH_STEP_RECEIPT[seed]
    return {"holds": holds, "detail": {"parquet sha256": sha, "receipt sha256": rsha}}


def p2(ref: pd.DataFrame, step: pd.DataFrame) -> dict[str, Any]:
    if len(ref) != len(step) or not ref["firm_id"].equals(step["firm_id"]):
        return {"holds": False, "detail": "rows or row order differ"}
    weights = {
        c: bool(np.array_equal(ref[c].to_numpy(), step[c].to_numpy()))
        for c in ("firm_weight", "base_weight")
    }
    return {
        "holds": all(weights.values()),
        "detail": {"weights bit-identical": weights},
    }


def p3(ref: pd.DataFrame, step: pd.DataFrame) -> dict[str, Any]:
    """The catch-all (S7): every column not in section 9 bit-identical."""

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
    unlisted = {
        c: int(_differing_rows(ref, step, c).sum())
        for c in ref.columns
        if c not in LISTED_COLUMNS and _differing_rows(ref, step, c).any()
    }
    if unlisted:
        detail["unlisted columns differing"] = unlisted
    return {"holds": not detail, "detail": detail}


def p5(
    step: pd.DataFrame,
    s_receipt: dict,
    exp: dict,
    expected_sha: tuple[str, str | None, str | None],
    rows: pd.DataFrame,
    tax_step: dict,
    t: dict,
) -> dict[str, Any]:
    detail: dict[str, Any] = {
        "expected.json sha256 equals the recorded": expected_sha[0] == expected_sha[1],
        "expected.json sha256 equals the notes copy": expected_sha[0]
        == expected_sha[2],
    }
    if not rows["firm_id"].equals(step["firm_id"]):
        return {"holds": False, "detail": "per-row file ids differ from step"}
    cols = compare_columns(step, rows, LISTED_COLUMNS)
    detail["section 9 columns equal stage 0's"] = [
        c for c, v in cols.items() if not v["holds"]
    ] or True
    for key, sealed in (
        (KEY, exp["record"]),
        (TAKEUP, exp["take-up record"]),
        (T5_KEY, exp["T5 record"]),
        (RD_KEY, exp["R&D record"]),
    ):
        detail[f"{key} equals stage 0's"] = record_mismatch(
            key, sealed, s_receipt.get(key)
        )
    bad = t5._tax_tie(tax_step, exp["tax totals"], TOL)
    detail["tax totals equal stage 0's (1e-9)"] = bad[:20] or True
    for name, line in t.items():
        if name != "passes":
            sealed = exp["expected lines (not a verdict)"][name]["passes"]
            if sealed != line["passes"]:
                detail[f"{name}: stage 0 and the build disagree"] = False
    return {"holds": all(v is True for v in detail.values()), "detail": detail}


def p6(
    seed: int,
    ref: pd.DataFrame,
    step: pd.DataFrame,
    s_receipt: dict,
    sources: dict[str, Any],
    rseed: int,
) -> dict[str, Any]:
    before = np.asarray(assign_uk_firm_paybill(step, sources["paybill"]), dtype=float)
    c = construction_checks(
        seed, ref, step, s_receipt[KEY], s_receipt[T5_KEY], before, sources, rseed
    )
    c.pop("_after_a")
    return {"holds": c["holds"], "detail": c["items"]}


def p7(r_receipt: dict, s_receipt: dict, step: pd.DataFrame) -> dict[str, Any]:
    """Section 9's receipt keys and section 6's record fields (S7)."""

    bad: list[str] = []
    flagged: list[str] = []
    for key in sorted(set(r_receipt) | set(s_receipt)):
        if key not in RECEIPT_MAY_DIFFER and r_receipt.get(key) != s_receipt.get(key):
            bad.append(key)
    cr, cs = dict(r_receipt.get("config", {})), dict(s_receipt.get("config", {}))
    if cs.pop(FLAG, None) is not True or FLAG in cr or cr != cs:
        bad.append("config")
    if KEY in r_receipt or KEY not in s_receipt:
        bad.append(f"{KEY} present only with the flag on")
    record = s_receipt.get(KEY, {})
    missing = [f for f in RECORD_FIELDS if f not in record]
    if missing:
        bad.append(f"{KEY} missing fields {missing}")
    for field, text in RECORD_STRINGS.items():
        if field in record and record[field] != text:
            flagged.append(
                f"{KEY}.{field} is {record[field]!r}, section 6 has {text!r}"
            )
    orr = {k: v for k, v in r_receipt["output"].items() if k not in OUTPUT_MAY_DIFFER}
    oss = {k: v for k, v in s_receipt["output"].items() if k not in OUTPUT_MAY_DIFFER}
    if orr != oss:
        bad.append("output (other than sha256 and weighted paybill)")
    hr, hs = r_receipt["uk_firm_headcount"], s_receipt["uk_firm_headcount"]
    for sub in sorted(set(hr) | set(hs)):
        if sub not in HEADCOUNT_MAY_DIFFER and hr.get(sub) != hs.get(sub):
            bad.append(f"uk_firm_headcount.{sub}")
    for path in _leaf_diffs(r_receipt.get(EA_RECEIPT), s_receipt.get(EA_RECEIPT)):
        if tuple(path.strip("/").split("/")) not in EA_MAY_DIFFER:
            bad.append(f"{EA_RECEIPT}{path}")
    summed = float(_w(step)[step[CLAIMS].to_numpy(bool)].sum())
    recorded = s_receipt[EA_RECEIPT]["weighted_firms_where_true"].get(CLAIMS)
    if recorded is None or not _close(float(recorded), summed, TOL):
        bad.append(f"{EA_RECEIPT}: the claims sum is not the step table's")
    for path in _leaf_diffs(r_receipt.get(PAYDIST_KEY), s_receipt.get(PAYDIST_KEY)):
        if path.strip("/") not in (
            "weighted_employees_below",
            "weighted_paybill_below_gbp",
        ):
            bad.append(f"{PAYDIST_KEY}{path}")
    rv = float((_w(step) * step[RV]).sum())
    if not _close(float(s_receipt[RV_KEY]["weighted_rateable_value_gbp"]), rv, TOL):
        bad.append(f"{RV_KEY}: not the step table's total")
    return {"holds": not bad, "detail": bad, "flagged (not failed)": flagged}


def p8(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    d_ref: dict,
    d_step: dict,
    tax_step: dict,
) -> dict[str, Any]:
    u = u_mask(ref)
    w = _w(step)
    detail: dict[str, Any] = {}
    u_ok = bool(
        np.array_equal(
            ref[PAYBILL].to_numpy(np.float64)[u], step[PAYBILL].to_numpy(np.float64)[u]
        )
    )
    for name in (
        "firm_employer_ni_before_allowance",
        "firm_employer_ni",
        "employment_allowance",
        "apprenticeship_levy",
    ):
        u_ok &= bool(np.array_equal(d_ref[name][u], d_step[name][u]))
    detail["U paybill, NIC before and after EA, EA, levy identical (S10)"] = u_ok
    for name, key in (
        ("firm_employer_ni_before_allowance", "firm_employer_ni_before_allowance"),
        ("firm_employer_ni", "firm_employer_ni"),
        ("employment_allowance", "employment_allowance"),
        ("apprenticeship_levy", "apprenticeship_levy"),
    ):
        mine = math.fsum(w * d_step[name])
        detail[f"{name} from rows equals the record (1e-9)"] = _close(
            mine, float(tax_step["totals"][key]["value"]), TOL
        )
    return {
        "holds": all(v for v in detail.values() if isinstance(v, bool)),
        "u_holds": u_ok,
        "detail": detail,
    }


def p10(r_receipt: dict, s_receipt: dict, git_fn=None) -> dict[str, Any]:
    pins = bpe_pins([r_receipt, s_receipt])
    run = git_fn or git
    changed = run(
        "diff",
        "--name-only",
        BASE_COMMIT,
        "--",
        "packages/microcosm-build/tests/fixtures",
    ).split()
    detail = dict(pins["detail"])
    detail["no fixture changed"] = not changed
    return {"holds": all(detail.values()), "detail": detail}


# --- P11 -----------------------------------------------------------------------------


SUMMARY_VERDICT = re.compile(r"\*\*Verdict: P11 holds on every seed")


def read_summary(notes: Path | None) -> dict[str, Any]:
    path = None if notes is None else notes / "t6-check" / "SUMMARY.md"
    if path is None or not path.is_file():
        return {"present": False, "holds": False, "path": str(path)}
    text = path.read_text()
    return {
        "present": True,
        "path": str(path),
        "sha256": sha256_file(path),
        "holds": bool(SUMMARY_VERDICT.search(text)),
        "verdict line": next(
            (line for line in text.splitlines() if "Verdict" in line), None
        ),
    }


def p11(builds: Path, t5ph_builds: Path, notes: Path | None, out: dict) -> dict:
    summary = read_summary(notes)
    results = [
        {
            "seed": s,
            "step": {"receipt": {"uk_firm_tax_totals": out["taxes"][s]["step"]}},
        }
        for s in out["taxes"]
    ]
    doubles = peuk_check(results, builds)
    per_seed: dict[Any, dict[str, Any]] = {}
    for seed in out["taxes"]:
        step_check = builds / f"seed{seed}" / "step" / "check"
        ref_check = t5ph_builds / f"seed{seed}" / "step" / "check"
        entry: dict[str, Any] = {"doubles": doubles.get(seed)}
        if not step_check.exists() or "missing" in (doubles.get(seed) or {}):
            entry["missing"] = True
            entry["holds"] = False
            per_seed[seed] = entry
            continue
        diff = t5._column_diff(step_check)
        moved = sorted(
            c for c, n in out["figures"][seed]["rows differing"].items() if n
        )
        entry["column diff"] = (
            "missing: the check wrote no *columns_changed*.json"
            if diff is None
            else {
                "columns": diff,
                "unlisted": [c for c in diff if c not in LISTED_COLUMNS],
                "equals section 9's columns that moved": diff == moved,
                "section 9's columns that moved": moved,
            }
        )
        must: dict[str, Any] = {}
        if ref_check.exists():
            for name, pin in zip(
                ("public_split.json", "baseline_by_section.csv"),
                T5PH_STEP_CHECK[int(seed)],
                strict=True,
            ):
                path = ref_check / name
                must[f"ref/check/{name} equals T5-ph step's"] = (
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
            for key in ("firm_vat", "bank_surcharge"):
                must[f"{key} identical"] = _close(float(br[key]), float(bs[key]), TIGHT)
        else:
            must["ref/check present"] = False
        entry["must not move"] = must
        entry["compare.md kept"] = (step_check / "compare.md").exists()
        d = doubles[seed]
        entry["above 1e-6 (unexpected)"] = d.get("above_1e-6")
        entry["holds"] = (
            bool(d["holds"])
            and diff == moved
            and all(must.values())
            and entry["compare.md kept"]
        )
        per_seed[seed] = entry
    machine = [bool(e["holds"]) for e in per_seed.values()]
    return {
        "summary (t6-check/SUMMARY.md)": summary,
        "seeds": per_seed,
        "holds": bool(summary["holds"] and machine and all(machine)),
        "machine checks present": not any(e.get("missing") for e in per_seed.values()),
    }


# --- output ---------------------------------------------------------------------------

FIGURE_BLOCKS = (
    "figures",
    "T",
    "ranges",
    "taxes",
    "records",
    "coverage",
    "memos",
    "band ratios",
    "stated",
    "public Q artefacts",
)


def strip_figures(out: dict) -> None:
    """After a failed R or P condition no figure is printed."""

    for key in FIGURE_BLOCKS:
        out.pop(key, None)
    out["unexpected"] = list(out.get("stage 0 unexpected", []))
    for seed, entries in out.get("P", {}).items():
        out["P"][seed] = _withhold(entries)
    if "provenance" in out:
        out["provenance"] = _withhold(out["provenance"])


def render(out: dict) -> str:
    j = _jdump
    lines = [
        "# UK firm tier 2 step T6: headcount coverage, private 250+ firms",
        "",
        f"- commit: {out.get('commit')}",
        f"- status: **{out.get('status')}**",
        f"- {BASE_LABEL}",
        f"- {IN_SAMPLE_LABEL}",
        f"- guard names: {GUARD_NAMES}",
        "",
        "## Conditions",
        "",
        f"- R7: {out['R7']['holds']}",
        f"- A15 (commit): {_jdump(out.get('A15'))}",
    ]
    if not out["R7"]["holds"]:
        lines.append(f"  - {j(out['R7'])}")
    for stop in out.get("stops", []):
        lines.append(f"- stop: {stop}")
    for seed, p in out.get("P", {}).items():
        for name, v in p.items():
            lines.append(f"- seed {seed} {name}: {v['holds']}")
            if not v["holds"] or name in ("P1", "P5", "P7"):
                lines.append(f"  - {j(v.get('detail'), 4000)}")
    if "P11" in out:
        lines += ["", "## P11 (policyengine-uk check)", ""]
        lines.append(f"```\n{j(out['P11'], 8000)}\n```")
    if "T" not in out:
        lines += ["", "## Unexpected", ""]
        lines += [f"- {u}" for u in out.get("unexpected", [])] or ["- none"]
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "## Lines (section 10.3)",
        "",
        "| seed | line | ref | step | margin | passes |",
    ]
    lines.append("|---|---|---|---|---|---|")
    for seed, t in out["T"].items():
        for name, v in t.items():
            if name != "passes":
                lines.append(
                    f"| {seed} | {name} | {_f(v['ref'])} | {_f(v['step'])} | "
                    f"{_f(v['margin'])} | {v['passes']} |"
                )
    lines += ["", "## The record (read by key)", ""]
    for seed, rec in out["records"].items():
        lines.append(f"- seed {seed}: {j(rec, 3000)}")
    lines += ["", "## Band ratios (coverage record)", ""]
    for seed, b in out["band ratios"].items():
        lines.append(f"- seed {seed}: {j(b)}")
    lines += ["", "## Columns (section 9)", ""]
    for c in LISTED_COLUMNS:
        lines.append(f"- {c}: locus {LOCI[c]}")
    for seed, f in out["figures"].items():
        lines.append(
            f"- seed {seed}: rows differing {f['rows differing']}; rows in locus "
            f"{f['rows in locus']}"
        )
    lines += ["", "## Section 11 figures (every range †)", ""]
    lines += ["| seed | figure | value | range | in range |", "|---|---|---|---|---|"]
    for r in out["ranges"]:
        lines.append(
            f"| {r['seed']} | {r['figure']} | {_f(r['value'])} | {r['range']} | "
            f"{r['in_range']} |"
        )
    lines += ["", "## Stated figures", ""]
    for seed, s in out["stated"].items():
        lines.append(f"- seed {seed}: {j(s, 8000)}")
    lines += ["", "## Memos (stage 0, sealed)", ""]
    for seed, m in out["memos"].items():
        lines.append(f"- seed {seed}: {j(m)}")
    lines += ["", "## Tax totals (step against ref = T5-ph step)", ""]
    lines += ["| seed | total | ref | step | step / ref |", "|---|---|---|---|---|"]
    for seed, taxes in out["taxes"].items():
        for key, entry in taxes["step"]["totals"].items():
            r = taxes["ref"]["totals"][key]["value"]
            s = entry["value"]
            ratio = s / r if (r not in (None, 0) and s is not None) else None
            lines.append(f"| {seed} | {key} | {_f(r)} | {_f(s)} | {_f(ratio)} |")
    lines += ["", "## Four-way split and top band (T4's renderers)", ""]
    for seed, extra in out.get("coverage", {}).items():
        lines.append(f"- seed {seed}: {j(extra, 4000)}")
    lines += ["", "## Unexpected (section 15)", ""]
    lines += [f"- {u}" for u in out["unexpected"]] or ["- none"]
    lines += ["", "## Builds", ""]
    for k, v in out.get("provenance", {}).get("builds", {}).items():
        lines.append(f"- {k}: {v.get('seconds')} s, sha256 {v.get('sha256')}")
    return "\n".join(lines) + "\n"


def _write(out_dir: Path, out: dict, notes: Path | None = None) -> str:
    report = render(out)
    results = json.dumps(_jsonable(out), indent=2, default=str) + "\n"
    (out_dir / "headcount_250_plus_report.md").write_text(report)
    (out_dir / "headcount_250_plus_results.json").write_text(results)
    if notes is not None and notes.is_dir():
        (notes / f"{STEM}-report.md").write_text(report)
        (notes / f"{STEM}-results.json").write_text(results)
        if "provenance" in out:
            (notes / f"{STEM}-provenance.json").write_text(
                json.dumps(
                    _jsonable(
                        {
                            "base": BASE_LABEL,
                            "in-sample": IN_SAMPLE_LABEL,
                            **out["provenance"],
                        }
                    ),
                    indent=2,
                    default=str,
                )
                + "\n"
            )
    return report


# --- the build and report modes --------------------------------------------------------


def run_report(args: argparse.Namespace, build: bool) -> int:
    builds = args.t6_builds
    out_dir = args.out or builds / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    clean, dirty, commit = clean_tree()
    if not clean:
        print(
            f"refused: uncommitted changes under packages/ or tools/:\n{dirty}",
            file=sys.stderr,
        )
        return 2
    out: dict[str, Any] = {
        "commit": commit,
        "base": BASE_LABEL,
        "in-sample": IN_SAMPLE_LABEL,
        "guard names": GUARD_NAMES,
        "R7": r7(),
        "P": {},
        "stops": [],
    }
    if not out["R7"]["holds"]:
        out["status"] = not_run_text("R7")
        out["exit"] = 2
        print(_write(out_dir, out, args.notes))
        return 2
    expected_path = args.expected or builds / "report" / "expected.json"
    if not expected_path.is_file():
        print(f"refused: no stage 0 expected.json at {expected_path}", file=sys.stderr)
        return 2
    expected_sha = sha256_file(expected_path)
    expected = json.loads(expected_path.read_text())
    notes_copy = args.notes / f"{STEM}-expected.json" if args.notes else None
    notes_sha = sha256_file(notes_copy) if notes_copy and notes_copy.is_file() else None
    out["A15"] = commit_check(expected.get("commit"), commit)
    if not out["A15"]["holds"]:
        print(
            f"refused: the commit is not stage 0's (A15): {out['A15']}", file=sys.stderr
        )
        return 2
    out["stage 0 unexpected"] = list(expected.get("unexpected", []))
    expected_meta = {"sha256": expected_sha, "time": expected["written"]}
    provenance_path = builds / "report" / "provenance.json"
    if build:
        made = make_builds(builds, args.seeds, commit, expected_meta)
        provenance = made["provenance"]
        out["stops"] += made["stops"]
    else:
        if not provenance_path.exists():
            print("refused: no provenance.json", file=sys.stderr)
            return 2
        provenance = json.loads(provenance_path.read_text())
        built = commit_check(expected.get("commit"), str(provenance.get("commit")))
        if not built["holds"]:
            print(
                f"refused: the builds' commit is not stage 0's (A15): {built}",
                file=sys.stderr,
            )
            return 2
    out["provenance"] = provenance
    recorded_sha = provenance.get("expected.json", {}).get("sha256")

    def stop(message: str, code: str, judged: bool = False) -> int:
        out["stops"].append(message)
        out["status"] = not_judged_text([code]) if judged else not_run_text(code)
        out["exit"] = 2
        strip_figures(out)
        print(_write(out_dir, out, args.notes))
        return 2

    if out["stops"]:
        return stop("build stops", out["stops"][0].split(":")[0])
    try:
        sources = read_sources()
        t5ph = load_results(args.t5ph_results)
    except StopError as error:
        return stop(str(error), error.code)

    loaded: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        p: dict[str, Any] = {}
        out["P"][seed] = p
        try:
            ref, r_receipt, r_sha, r_rsha = t5.load(
                args.t5ph_builds / f"seed{seed}" / "step"
            )
            step, s_receipt, s_sha, _ = t5.load(builds / f"seed{seed}" / "step")
        except FileNotFoundError:
            return stop(f"seed {seed}: missing build", "S9", judged=True)
        known = provenance["builds"].get(f"{seed}/step", {}).get("sha256")
        if known != s_sha:
            return stop(f"seed {seed} step: sha256 not in provenance.json", "S9", True)
        p["P1"] = p1(seed, r_sha, r_rsha)
        if not p["P1"]["holds"]:
            return stop(f"seed {seed}: S1 (P1)", "P1", True)
        p["P2"] = p2(ref, step)
        if not p["P2"]["holds"]:
            return stop(f"seed {seed}: S7 (P2)", "P2", True)
        p["P3"] = p3(ref, step)
        if not p["P3"]["holds"]:
            return stop(f"seed {seed}: S7 (P3)", "P3", True)
        rows_file = expected["per-row files"][str(seed)]
        rows_path = expected_path.parent / rows_file["file"]
        if sha256_file(rows_path) != rows_file["sha256"]:
            return stop(f"seed {seed}: S9 (stage 0 per-row file differs)", "P5", True)
        rows = pd.read_parquet(rows_path)
        rseed = int(r_receipt["seed"])
        claim_r = draw_uk_firm_rd_tax_credits(ref, sources["rd"], seed=rseed).claimant
        claim_s = draw_uk_firm_rd_tax_credits(step, sources["rd"], seed=rseed).claimant
        lc = locus_violations(
            ref, step, sources, np.asarray(claim_r, bool), np.asarray(claim_s, bool)
        )
        p["P4"] = {
            "holds": lc["holds"],
            "detail": {
                "rows outside the locus": {k: v for k, v in lc["outside"].items() if v},
                "exact": lc["exact"],
            },
        }
        if not lc["holds"]:
            u_bad = not lc["exact"][
                "no U row differs in any column but firm_rateable_value (S10)"
            ]
            return stop(f"seed {seed}: {'S10' if u_bad else 'S7'} (P4)", "P4", True)
        loaded[seed] = {
            "ref": ref,
            "step": step,
            "r_receipt": r_receipt,
            "s_receipt": s_receipt,
            "loci": lc,
            "rows": rows,
            "rseed": rseed,
            "claimants": (np.asarray(claim_r, bool), np.asarray(claim_s, bool)),
        }

    # Phase 1: every P condition for every seed, before any figure.
    for seed, run in loaded.items():
        p = out["P"][seed]
        ref, step = run["ref"], run["step"]
        r_receipt, s_receipt = run["r_receipt"], run["s_receipt"]
        if KEY not in s_receipt:
            return stop(f"seed {seed}: no record on step", "P7", True)
        exp = expected["seeds"][str(seed)]
        d_ref, d_step = uk_firm_tax_doubles(ref), uk_firm_tax_doubles(step)
        tax_ref, tax_step = t5._taxes(ref), t5._taxes(step)
        try:
            off = officials(tax_ref)
        except StopError as error:
            return stop(str(error), error.code, True)
        den = sources["constants"]["G-ASHE denominator"]
        cov_ref = coverage_record(ref, sources["bpe"])
        cov_step = coverage_record(step, sources["bpe"])
        t = t_lines(
            cov_ref,
            cov_step,
            tax_ref,
            tax_step,
            g_ashe(ref, den),
            g_ashe(step, den),
            off,
        )
        p["P5"] = p5(
            step,
            s_receipt,
            exp,
            (expected_sha, recorded_sha, notes_sha),
            run["rows"],
            tax_step,
            t,
        )
        p["P6"] = p6(seed, ref, step, s_receipt, sources, run["rseed"])
        p["P7"] = p7(r_receipt, s_receipt, step)
        p8_out = p8(ref, step, d_ref, d_step, tax_step)
        p["P8"] = p8_out
        if not p8_out["u_holds"]:
            return stop(f"seed {seed}: S10 (U's figures changed)", "P8", True)
        p["P9"] = t5.p9(tax_ref, t5ph["taxes"][str(seed)]["step"])
        p["P10"] = p10(r_receipt, s_receipt)
        run.update(
            exp=exp,
            d_ref=d_ref,
            d_step=d_step,
            tax_ref=tax_ref,
            tax_step=tax_step,
            off=off,
            cov_ref=cov_ref,
            cov_step=cov_step,
            t=t,
        )

    failed = [
        f"seed {seed} {name}"
        for seed, p in out["P"].items()
        for name, v in p.items()
        if not v["holds"]
    ]
    if failed:
        out["stops"] += failed
        names = sorted({f.split(" ")[-1] for f in failed})
        out["status"] = not_judged_text(names)
        out["exit"] = 2
        strip_figures(out)
        print(_write(out_dir, out, args.notes))
        return 2

    # Phase 2: every P holds on every seed; now the figures.
    top_band_inputs = {
        "table12": pd.read_csv(
            TABLE12, dtype={"industry_group": str, "employment_band": str}
        ),
        "pins": dict(read_uk_firm_public_sector_source(PUBLIC_DIR).headcount),
    }
    out["unexpected"] = list(out["stage 0 unexpected"])
    for key in (
        "taxes",
        "records",
        "figures",
        "T",
        "coverage",
        "memos",
        "band ratios",
        "stated",
    ):
        out[key] = {}
    out["ranges"] = []
    for seed, run in loaded.items():
        ref, step = run["ref"], run["step"]
        r_receipt, s_receipt = run["r_receipt"], run["s_receipt"]
        record = s_receipt[KEY]
        gbpe = (
            float(r_receipt["uk_firm_headcount"][GBPE_FIELD]),
            float(s_receipt["uk_firm_headcount"][GBPE_FIELD]),
        )
        claim_r, claim_s = run["claimants"]
        strata = int(
            np.sum(
                rd_stratum(claim_r, ref[SME].to_numpy(bool))
                != rd_stratum(claim_s, step[SME].to_numpy(bool))
            )
        )
        f = figures(
            ref,
            step,
            run["tax_ref"],
            run["tax_step"],
            run["d_ref"],
            run["d_step"],
            record,
            r_receipt.get(RD_KEY, {}),
            s_receipt.get(RD_KEY, {}),
            strata,
            gbpe,
            sources["constants"],
            run["off"],
        )
        rows_out = range_rows(seed, f)
        stated = f.pop("_stated")
        stated["private 250+ / Table 12 (ref, step)"] = [
            private_over_table12(t, top_band_inputs["table12"]) for t in (ref, step)
        ]
        stated["T5-ph's lines re-read (report only, never judged)"] = t5ph_lines_reread(
            ref,
            step,
            run["tax_ref"],
            run["tax_step"],
            r_receipt[TAKEUP],
            s_receipt[TAKEUP],
            sources["pay_by_size"],
        )
        f["rows differing"] = run["loci"]["rows differing"]
        f["rows in locus"] = run["loci"]["rows in locus"]
        out["figures"][seed] = f
        out["stated"][seed] = stated
        out["T"][seed] = run["t"]
        out["ranges"] += rows_out
        out["records"][seed] = record
        out["taxes"][seed] = {"ref": run["tax_ref"], "step": run["tax_step"]}
        out["band ratios"][seed] = {
            "ref": band_ratios(run["cov_ref"]),
            "step": band_ratios(run["cov_step"]),
        }
        out["memos"][seed] = run["exp"]["memos"]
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
        out["unexpected"] += unexpected_items(seed, {**f, "_stated": stated}, rows_out)
    out["unexpected"] += seeds_disagree(out["T"])
    result, failed_lines = outcome(out["T"])
    out["outcome"] = result
    out["status"] = status_text(result, failed_lines)
    if set(args.seeds) != set(SEEDS):
        out["status"] += f" (seeds {sorted(args.seeds)}, not the pre-registered 42-44)"
    out["exit"] = 0 if result == "passes" else 3

    if args.peuk_check:
        out["P11"] = p11(builds, args.t5ph_builds, args.notes, out)
        for seed, e in out["P11"]["seeds"].items():
            if e.get("above 1e-6 (unexpected)"):
                out["unexpected"].append(
                    f"seed {seed}: policyengine-uk residual above 1e-6: "
                    f"{e['above 1e-6 (unexpected)']}"
                )
        if not out["P11"]["summary (t6-check/SUMMARY.md)"]["present"]:
            out["status"] = (
                f"T6 judged on the doubles; not verified by policyengine-uk (no "
                f"t6-check/SUMMARY.md); lines: {result}; {BASE_LABEL}"
            )
        elif not out["P11"]["holds"]:
            out["status"] = not_judged_text(["P11"])
            out["exit"] = 2
        else:
            out["status"] = out["status"].replace(", P11 pending", ", P11 holds")

    print(_write(out_dir, out, args.notes))
    return out["exit"]


# --- main -------------------------------------------------------------------------------

MODES = ("stage0", "reproduce_only", "builds", "report_only")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--stage0", action="store_true", help="section 7 in full")
    parser.add_argument(
        "--reproduce-only", action="store_true", help="section 7 items 1-2 only"
    )
    parser.add_argument("--builds", action="store_true", help="build step, then report")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--peuk-check", action="store_true")
    parser.add_argument("--t5ph-builds", type=Path, default=T5PH_BUILDS)
    parser.add_argument("--t6-builds", type=Path, default=T6_BUILDS)
    parser.add_argument("--t5ph-results", type=Path, default=T5PH_RESULTS)
    parser.add_argument("--notes", type=Path, default=NOTES)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        if exit_.code == 0:  # --help
            return 0
        print("stop (error): bad arguments", file=sys.stderr)
        return 2
    chosen = [m for m in MODES if getattr(args, m)]
    if args.peuk_check and not chosen:
        args.report_only = True
        chosen = ["report_only"]
    if len(chosen) != 1:
        print(
            "stop (error): give exactly one of --stage0, --reproduce-only, "
            "--builds, --report-only",
            file=sys.stderr,
        )
        return 2
    mode = chosen[0]
    if mode == "stage0" and args.out is None:
        args.out = args.t6_builds / "report"
    try:
        if mode == "reproduce_only":
            return run_reproduce(args)
        if mode == "stage0":
            return run_stage0(args)
        return run_report(args, build=mode == "builds")
    except Exception as error:  # noqa: BLE001 - an unexpected error exits 1
        print(
            f"stop (error): {type(error).__name__} at {mode}: {error}", file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
