#!/usr/bin/env python3
"""Fit report for UK firm tier 2 step T5b: pay spread in micro employers, with the single-director draw (pre-registered).

Follows the T5b pre-registration (notes folder,
``tier2-T5b-pay-spread-preregistration.md``; Opus, standing in for Fable;
OS136-OS149, amendments A-D and A-S10). **Base includes a post hoc step
(T5-ph, after S3).** EA cost is in-sample from T5b on: rule F's scalar lambda
is closed on HMRC's 2024-25 Employment Allowance cost. Two modes.

``--expect`` (stage 0, section 7) never builds. Per seed it reads T5-ph's
kept ``step`` build (pinned by sha256) and reproduces it (S5 checks (a)-(f)).
It then runs the 21-point grid at s = 0.9 (and at s = 0.5 and 1.0 for the
memos M5 and M6) and the pre-registered root-find (smallest crossing,
bisection to 0.001, midpoint rounded half to even at 3 decimals). It seals
the run at lambda*, the memos M1-M8, the decomposition (amendment A-D), the
T lines, arm D's T2 and T3 and the directions in ``expected.json``, with
per-row parquets. Each evaluation runs Part A (``uk_firm_pay_spread_factors``),
the below-threshold cap, Part B (``uk_firm_single_director_draw``, candidates
reset to the rule), the EA take-up draw (T5's tool's re-run), the doubles and
``uk_firm_tax_totals_record``. Exit 0: written, T1-T3 hold; 3: written, a T
line fails; 2: a stop (S4-S6) or any exception, and nothing is written.

The build mode builds, per seed, ``ref`` (T5-ph's ``step`` recipe) and
``step`` (plus ``pay_spread_lambda`` = lambda*; ``--arm-d``: 0), then checks,
in order: R7; P1; P2-P4 before anything else on ``step``; P5-P10 (phase 1,
every seed); then the T lines, section 9's table, section 11's ranges, the
tax totals beside T5-ph ``step``, the decomposition memos, the public Q
block, surprises and unexpected items (phase 2). ``--peuk-check`` evaluates
P11. No figure is printed after a failed R or P condition.

Records are read by key; no figure is formed by subtracting one record field
from another. Both modes refuse to run with uncommitted changes under
``packages/`` or ``tools/``.

Exit codes: 0, every R and P condition holds and T5b (or arm D) passes; 2, an
R or P condition fails, a stop fired, or any exception (one ``stop (error)``
line); 3, the conditions hold and a class T line fails. Never 1.

Usage::

    uv run python tools/report_uk_firm_pay_spread.py --expect \\
        --t5ph-builds /Users/vahid/firm-engine-plan/work/builds/T5ph \\
        --out /Users/vahid/firm-engine-plan/work/builds/T5b/report
    uv run python tools/report_uk_firm_pay_spread.py \\
        --builds /Users/vahid/firm-engine-plan/work/builds/T5b \\
        --t5ph-results <notes>/tier2-T5ph-results-peuk.json \\
        [--seeds 42 43 44] [--report-only] [--peuk-check] [--arm-d]

Implementer choices (for the pre-build review)
----------------------------------------------

1. Root-find arithmetic is exact: grid points are ``Fraction(i, 20)``, the
   bisection halves exact fractions until the interval is no wider than
   1/1000, and the midpoint is rounded half to even at 3 decimals on the
   exact rational (``round_half_even``). f is evaluated at ``float`` of each
   point. lambda* is the float of the rounded fraction, and the build
   receives exactly that float.
2. Section 7 step 4 is ambiguous when f is non-monotone, has a crossing, and
   f(1) is above the target. The tool takes the smallest crossing first and
   uses lambda* = 1 ("at the end of its range") only when no grid interval
   crosses. Both cases are listed as unexpected.
3. In the root-find, a ``ValueError`` starting "S4" stays S4. Any other
   exception while evaluating a point, or a non-finite f, is S6.
4. M5 and M6 interpolate linearly inside the smallest crossing interval of
   their own 21-point grid. With no crossing they report 1 ("at the end of
   its range"); with f(0) at or below the target they report no value.
5. M4 replaces mu_c by the fixture's published mean (where one is published
   and positive) with ``dataclasses.replace`` on the curves passed to
   ``uk_firm_pay_spread_factors``, and runs at lambda*, s = 0.9.
6. Reproduction (e)'s key path: the implied Below-20 level of group g is the
   paybill source's mean pay for the row (``uk_firm_paybill_mean_pay``) x
   ``uk_firm_pay_by_size.groups[g].k`` x ``uk_firm_pay_by_size.rho.below_20``,
   snapped to the mean pay when within ``uk_firm_pay_by_size.phi_snap`` of
   factor 1, as T5's module snaps.
7. Stage 0 also cross-checks ``ref``'s tax totals against T5-ph ``step``'s
   record in ``tier2-T5ph-results-peuk.json`` (P9's test, at stage 0). A
   pin or tie miss is S5.
8. HMRC's figures are read from the fixtures (EA check: cost and claimants;
   take-up by size: 1-9, 10-49, pooled 50+) and must equal the
   pre-registered values (3.30bn, 1,223,000, 1,049,000, 166,000, 7,000); a
   difference is S5.
9. Held-out distances: total variation distance of shares over the HMRC
   rows with a published count (as the pre-registration's ``facts.py``).
10. The NIC kink count (section 5): M rows whose
    ``firm_class_1_earnings_above_secondary_threshold`` is 0 on ``ref``.
11. The levy bound: 9 x the largest pay per head in M on ``ref`` x the
    largest q over the curve keys used x the largest c_g at lambda*.
12. Per-row parquets hold ``firm_id`` and the five listed columns, for the
    sealed run (``expected_rows_seed{N}.parquet``) and for M1 / arm D
    (``expected_rows_armD_seed{N}.parquet``). P4's paybill locus is M, and
    the rows that differ must equal the rows stage 0's paybill changes.
13. Arm D (``--arm-d``) builds its own ``ref`` and ``step`` (lambda = 0)
    under ``--builds`` (the parent passes the ``T5b-armD`` folder). The tool
    refuses it unless stage 0's sealed outcome is "fails (T1 only)" or
    "fails" and M1's T2 and T3 hold on every seed; the parent's go-ahead is
    not machine-checked. Arm D's range rows skip the spread's figures
    (``ARM_D_SKIP``); its T lines are T2 and T3; EA cost is stated.
14. Section 11 ranges are evaluated at stage 0 too: a figure outside twice its
    range is listed as unexpected at stage 0 (and again at the build).
15. Sealed directions are the eight of section 15, each with its expected
    sign; M1's are computed as information only.
16. The tool validates the stage 0 tables and the ``step`` parquet with
    ``validate_uk_firm_table(..., single_director_draw=
    single_director_draw_for_export(record))`` (amendment A-S10) and ``ref``
    with no record; a miss is unexpected at stage 0 and fails P4 at the build.
17. R7 (amendment A-S10): in ``firm_table.py`` every changed hunk (``git diff
    -U0``) lies, on each side, within one of the three functions' line
    ranges, from ``ast`` on the base and the working file. In
    ``firm_build.py`` every hunk is an insertion, except one hunk per
    base call site whose removed lines are exactly one of the three forms
    and some contiguous run of whose added lines is that form plus only a
    ``single_director_draw=`` argument (whitespace and a trailing comma
    ignored; the hunk's other added lines are insertions). The base has two
    ``to_policyengine_uk_firm_table(firms, threshold_k=...)`` calls (the
    take-up's rule table and the export), so that form may change twice.
    Untracked files under ``packages/`` and ``tools/`` count as changed.
18. Build mode copies the report, results and provenance into the notes
    folder as ``tier2-T5b-report.md``, ``tier2-T5b-results.json`` and
    ``tier2-T5b-provenance.json`` (``tier2-T5b-armD-...`` for arm D); stage 0
    copies ``expected.json``, its per-row files and ``tier2-T5b-stage0.md``.
19. The decomposition block per seed carries (a), (b), (c) and, for
    reading, ``ref`` (T5-ph ``step``).
20. P11's "must not move" adds the levy (identical) when ``results.json``
    carries ``apprenticeship_levy``; otherwise it is left to the parent.
21. Reproduction check (f) compares paybill, mean pay and below-threshold
    paybill at 1e-12 relative (section 7 says "exactly"; P5 uses 1e-12), and
    the two flags exactly.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import math
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime import firm_public_sector_coverage as coverage
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_employment_allowance import (
    read_uk_firm_employment_allowance_check,
)
from microcosm.build.uk_runtime.firm_employment_allowance_takeup import (
    uk_firm_employment_allowance_takeup_bands,
)
from microcosm.build.uk_runtime.firm_headcount import uk_firm_employee_size_bands
from microcosm.build.uk_runtime.firm_pay_by_size import (
    UK_FIRM_PAY_BY_SIZE_ASHE_BANDS,
    uk_firm_pay_by_size_groups,
)
from microcosm.build.uk_runtime.firm_pay_spread import (
    UK_FIRM_T5B_MICRO_MAX_EMPLOYEES,
    UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE,
    single_director_draw_for_export,
    uk_firm_pay_spread_curves,
    uk_firm_pay_spread_factors,
    uk_firm_pay_spread_micro_mask,
    uk_firm_pay_spread_published_means,
    uk_firm_pay_spread_q,
    uk_firm_single_director_draw,
)
from microcosm.build.uk_runtime.firm_paybill import uk_firm_paybill_mean_pay
from microcosm.build.uk_runtime.firm_public_sector import (
    read_uk_firm_public_sector_source,
)
from microcosm.build.uk_runtime.firm_table import validate_uk_firm_table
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

KEY = "uk_firm_pay_spread"
SD = "single_director"
T5_KEY = "uk_firm_pay_by_size"
TAKEUP = t5.TAKEUP
EA_RECEIPT = "uk_firm_employment_allowance"
BASE_COMMIT = "59a9c4668"
SEEDS = (42, 43, 44)
TOL = 1e-9
TIGHT = 1e-12
BASE_LABEL = "base includes a post hoc step (T5-ph, after S3)"
EA_LABEL = "EA cost in-sample from T5b (lambda closed on HMRC's 2024-25 cost)"
END_LABEL = "at the end of its range"

# HMRC's figures, as pre-registered (read from the fixtures and tied; S5).
HMRC_COST = 3_300_000_000.0
#: The root-find's target: HMRC's cost (section 1 decision 4).
TARGET = HMRC_COST
HMRC_CLAIMANTS = 1_223_000.0
HMRC_BANDS = {"1-9": 1_049_000.0, "10-49": 166_000.0, "50+": 7_000.0}
EA_AMOUNT = 5_000.0

# Class T (section 10).
T1_RANGE = (2_805_000_000.0, 3_795_000_000.0)
T2_RANGE = (0.98, 1.02)
T2_BAND_LIMIT = 0.02
T2_BANDS = ("1-9", "10-49")
T3_LIMIT = 0.01

# The root-find (section 7 step 4): not tunable.
GRID = tuple(Fraction(i, 20) for i in range(21))
BISECTION_TOL = Fraction(1, 1000)
LAMBDA_DP = 3
SHARE = UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE
MEMO_SHARES = {"M5": 0.5, "M6": 1.0}

FIXTURES = t5.FIXTURES
PAY_BY_SIZE_DIR = t5.PAY_BY_SIZE_DIR
INDUSTRY_DIR = t5.INDUSTRY_DIR
PAY_DISTRIBUTION_DIR = REFERENCE_DIRS["pay_distribution_dir"]
TAKEUP_DIR = REFERENCE_DIRS["employment_allowance_takeup_dir"]
PUBLIC_DIR = REFERENCE_DIRS["public_sector_dir"]
EA_CHECK_DIR = FIXTURES / "firm_employment_allowance_2024_25"
TAX_TOTAL_BASES = FIXTURES / "firm_tax_totals_2024_25" / "tax_total_bases.csv"
TABLE12 = t5.TABLE12
NOTES = t5.NOTES
T5PH_BUILDS = Path("/Users/vahid/firm-engine-plan/work/builds/T5ph")
T5B_REPORT = Path("/Users/vahid/firm-engine-plan/work/builds/T5b/report")
T5PH_RESULTS = NOTES / "tier2-T5ph-results-peuk.json"

# Section 6 and amendment A-S10: the allowed-change list (R7).
SRC = "packages/microcosm-build/src/microcosm/build"
NEW_TEST = "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_pay_spread.py"
FIRM_TABLE = f"{SRC}/uk_runtime/firm_table.py"
FIRM_BUILD = f"{SRC}/uk_runtime/firm_build.py"
ALLOWED_CHANGES = (
    f"{SRC}/uk_runtime/firm_pay_spread.py",
    NEW_TEST,
    "tools/report_uk_firm_pay_spread.py",
    "changelog.d/1705-uk-firm-pay-spread.added.md",
    FIRM_BUILD,
    FIRM_TABLE,
    "tools/build_uk_firms.py",
    "docs/firm-support-plan.md",
)
#: A-S10: the only functions of ``firm_table.py`` that may change.
FIRM_TABLE_FUNCTIONS = (
    "to_policyengine_uk_firm_table",
    "validate_uk_firm_table",
    "_validate_employment_allowance_columns",
)
#: A-S10 (with its confirmed correction, P-T5b-S10a): the only removed lines of
#: ``firm_build.py`` (whitespace removed), each with its exact count. The
#: argument line belongs to two calls: the take-up's ``rule_table`` and the
#: export.
FIRM_BUILD_CALL_SITE_COUNTS = {
    "firms,threshold_k=float(result.config.vat_threshold)": 2,
    "validate_uk_firm_table(table)": 1,
    "validate_uk_firm_table(written)": 1,
}
FIRM_BUILD_CALL_SITES = tuple(FIRM_BUILD_CALL_SITE_COUNTS)
NEW_KEYWORD = "single_director_draw"
MUST_NOT_CHANGE = (
    *(
        f"{SRC}/uk_runtime/{name}.py"
        for name in (
            "firm_pay_by_size",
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
            "firm_tax_doubles",
            "firm_tax_totals",
            "firm_attributes",
            "firm_generation",
        )
    ),
    f"{SRC}/stochastic_assignment.py",
    "tools/report_uk_firm_pay_by_size.py",
    "tools/extract_uk_firm_ashe_size_table.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
)

# Sections 7 and 8: T5-ph's step build (= T5b's ref, P1), its check files and
# the notes input.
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
T5PH_STEP_CHECK = {  # public_split.json, baseline_by_section.csv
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
T5PH_RESULTS_SHA256 = "5e73f26180135672837863a5902809da8022a5dbf9e0048533f7012225fbd796"

# Section 9: the 37 identical and 5 listed columns.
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
    # Read from code (5).
    "firm_employees_below_secondary_threshold",
    "firm_employment_allowance_rule_claims",
    "firm_taxable_trading_profit",
    "firm_qualifying_rd_expenditure",
    "firm_rateable_value",
)
PAYBILL = "firm_paybill"
MEAN_PAY = "firm_mean_pay"
BELOW_PAY = "firm_paybill_below_secondary_threshold"
SD_FLAG = "firm_is_single_director_company"
CLAIMS = "firm_claims_employment_allowance"
RULE_CLAIMS = "firm_employment_allowance_rule_claims"
LISTED_COLUMNS = (PAYBILL, MEAN_PAY, BELOW_PAY, SD_FLAG, CLAIMS)
#: Section 9's loci (P4), as the tool evaluates them.
LOCI = {
    PAYBILL: "M (not status 5-6; 1-9 employees); exactly stage 0's changed rows",
    MEAN_PAY: "exactly firm_paybill's rows",
    BELOW_PAY: "M rows where count x mean below exceeds the new or the old paybill",
    SD_FLAG: "status 1 and employment 1 candidates; true to false only",
    CLAIMS: (
        "rule flag, 1-9 employees, not a public body, not single-director on step"
    ),
}

# Section 9: receipt keys that may differ (step against ref).
RECEIPT_MAY_DIFFER = (
    "output",
    "uk_firm_paybill_in_frame",
    "uk_firm_headcount",
    "uk_firm_paybill_anchor",
    "uk_firm_pay_distribution",
    EA_RECEIPT,
    TAKEUP,
    "config",
    KEY,
)
OUTPUT_MAY_DIFFER = ("sha256", "weighted_paybill_gbp")
PAY_DISTRIBUTION_MAY_DIFFER = ("weighted_paybill_below_gbp",)
EA_MAY_DIFFER = (
    ("weighted_firms_where_true", SD_FLAG),
    ("weighted_firms_where_true", CLAIMS),
)
TAKEUP_MAY_DIFFER = (
    "bands",
    "weighted_eligible",
    "weighted_claimants",
    "rule_claimants_ineligible_weighted",
    "rule_claimants_ineligible_weighted_total",
    "held_out",
)
TAKEUP_BAND_LABELS_MAY_DIFFER = ("1-9",)
TAKEUP_BAND_MAY_DIFFER = (
    "weighted_eligible",
    "eligible_rows",
    "propensity",
    "weighted_claimants",
    "capped",
    "cap_shortfall",
)
TAKEUP_INELIGIBLE_MAY_DIFFER = ("single_director_company", "proxy_nic_over_limit")
#: The doubles' outputs that read paybill, the below-threshold paybill, the
#: claim or the single-director flag (``firm_tax_doubles._labour``), less the
#: levy, which must be identical on every row (P8).
DOUBLES_MAY_DIFFER = (
    "firm_paybill_after_minimum_wage",
    "firm_class_1_earnings_above_secondary_threshold",
    "firm_employer_ni_before_allowance",
    "firm_prior_year_secondary_class_1_liabilities",
    "employment_allowance_eligible",
    "employment_allowance",
    "firm_employer_ni",
)
SOLVE_SECTIONS = t5.SOLVE_SECTIONS

# Section 11 ranges ("†": set without any computation under lambda or s).
INF = math.inf
FIGURE_RANGES: dict[str, tuple[float, float]] = {
    "lambda*": (0.0, 1.0),
    "c_g min, groups with >= 50 M rows (†)": (0.85, 1.15),
    "c_g max, groups with >= 50 M rows (†)": (0.85, 1.15),
    "m x c min over M (†)": (0.0, 3.5),
    "m x c max over M (†)": (0.0, 3.5),
    "q max over curve keys (†)": (0.0, 3.0),
    "largest group M paybill residual (relative)": (-INF, 1e-12),
    "|total paybill step / ref - 1|": (-INF, 1e-12),
    "|guard step / ref - 1|": (-INF, 1e-12),
    "NIC before EA step / ref - 1": (-1e-8, 0.01),
    "EA cost (£) (T1)": T1_RANGE,
    "EA mean per claimant, step (£) (†)": (2_000.0, 3_300.0),
    "claimants at the full £5,000, share of claimants (†)": (0.25, 0.85),
    "ea.claimants / 1,223,000 (T2)": T2_RANGE,
    "zero-liability drawn claimants (weighted)": (0.0, 15_000.0),
    "one-employee claimants, status 1 (weighted) (†)": (20_000.0, 110_000.0),
    "one-employee claimants, status 2, step / ref (†)": (0.75, 1.25),
    "one-employee claimants, status 3, step / ref (†)": (0.75, 1.25),
    "one-employee claimants, status 7, step / ref (†)": (0.75, 1.25),
    "single-director rows switched off": (13_000.0, 15_000.0),
    "single-director weight switched off": (85_000.0, 103_000.0),
    "1-9 take-up propensity (†)": (0.70, 0.87),
    "50-249 claimants (doubles)": (0.0, 0.0),
    "below-threshold paybill step / ref (†)": (0.95, 1.001),
    "held-out sector TVD step - ref (†)": (-0.03, 0.02),
    "held-out region TVD step - ref (†)": (-0.01, 0.01),
    "NIC after EA step - ref (£) (†)": (1.9e9, 4.1e9),
    "status 4 paybill change, absolute (£) (†)": (0.0, 1e6),
}
#: Implementer choice 13: arm D (lambda = 0) skips the spread's figures.
ARM_D_SKIP = (
    "lambda*",
    "c_g min, groups with >= 50 M rows (†)",
    "c_g max, groups with >= 50 M rows (†)",
    "m x c min over M (†)",
    "m x c max over M (†)",
    "q max over curve keys (†)",
    "EA cost (£) (T1)",
    "EA mean per claimant, step (£) (†)",
    "claimants at the full £5,000, share of claimants (†)",
    "NIC after EA step - ref (£) (†)",
)
#: Section 15's sealed directions: (name, expected relation of step - ref).
DIRECTIONS = (
    ("NIC before EA (rises or stays)", ">=0"),
    ("EA cost (falls)", "<0"),
    ("EA mean per claimant (falls)", "<0"),
    ("claimants, doubles (fall or stay)", "<=0"),
    ("one-employee claimants, status 1 (rise)", ">0"),
    ("claimants at the full £5,000 (fall)", "<0"),
    ("1-9 take-up propensity (falls)", "<0"),
    ("below-threshold paybill (falls or stays)", "<=0"),
)
SEALED = "sealed"
ARM_D = "M1 (arm D)"


class StopError(Exception):
    """A pre-registered stop (section 14): ``code`` is S1-S12."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


_rel = t5._rel
_close = t5._close
_twice = t5._twice
_range_row = t5._range_row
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
    return t5.utc_now()


def progress(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


# --- R7 (section 6, amendment A-S10) -------------------------------------------------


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


def function_ranges(source: str) -> dict[str, tuple[int, int]]:
    """Top-level function name -> (first line incl. decorators, last line)."""

    out: dict[str, tuple[int, int]] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            out[node.name] = (first, int(node.end_lineno or node.lineno))
    return out


def _within(start: int, count: int, ranges: dict[str, tuple[int, int]]) -> set[str]:
    last = start + count - 1
    return {
        name
        for name, (lo, hi) in ranges.items()
        if name in FIRM_TABLE_FUNCTIONS and lo <= start and last <= hi
    }


def firm_table_hunks(base: str, work: str, diff_text: str) -> dict[str, Any]:
    """A-S10: every changed hunk of ``firm_table.py`` lies inside one of the
    three functions, on the base side (``ast`` of the base) and on the working
    side (``ast`` of the working file)."""

    old_ranges, new_ranges = function_ranges(base), function_ranges(work)
    outside: list[str] = []
    for h in parse_hunks(diff_text):
        names: set[str] | None = None
        if h["old_count"] > 0:
            names = _within(h["old_start"], h["old_count"], old_ranges)
        if h["new_count"] > 0:
            new = _within(h["new_start"], h["new_count"], new_ranges)
            names = new if names is None else names & new
        if not names:
            outside.append(
                f"@@ -{h['old_start']},{h['old_count']} "
                f"+{h['new_start']},{h['new_count']} @@"
            )
    return {"holds": not outside, "hunks outside the three functions": outside}


def _squash(lines: list[str]) -> str:
    return "".join("".join(line.split()) for line in lines)


def drop_keyword(text: str, name: str = NEW_KEYWORD) -> str:
    """``text`` (whitespace removed) without one ``name=<expr>`` argument."""

    marker = f"{name}="
    at = text.find(marker)
    if at < 0:
        return text
    depth, end = 0, at + len(marker)
    while end < len(text):
        ch = text[end]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
        elif ch == "," and depth == 0:
            end += 1
            break
        end += 1
    head, tail = text[:at], text[end:]
    if head.endswith(",") and (tail == "" or tail[0] in ")]}"):
        head = head[:-1]
    return head + tail


def _replacement_found(added: list[str], removed: str) -> bool:
    """Some contiguous run of ``added`` lines is ``removed`` plus exactly the
    new keyword argument; the other added lines are insertions."""

    for start in range(len(added)):
        for end in range(start + 1, len(added) + 1):
            text = _squash(added[start:end])
            if NEW_KEYWORD + "=" not in text:
                continue
            if drop_keyword(text).rstrip(",") == removed.rstrip(","):
                return True
    return False


def firm_build_hunks(diff_text: str) -> dict[str, Any]:
    """A-S10: in ``firm_build.py`` every hunk is an insertion, except the call
    sites (four lines: the shared argument line twice, each validate call
    once, exactly), each replaced by itself plus ``single_director_draw=``
    (other added lines in the hunk are insertions)."""

    bad: list[str] = []
    used: list[str] = []
    for h in parse_hunks(diff_text):
        if not h["removed"]:
            continue
        label = f"@@ -{h['old_start']},{h['old_count']} @@"
        removed = _squash(h["removed"])
        if removed not in FIRM_BUILD_CALL_SITES:
            bad.append(f"{label}: removed lines are not a call site")
            continue
        # The base has two ``to_policyengine_uk_firm_table(`` calls with the
        # same argument line (the take-up's rule table and the export); each
        # removed line is one base occurrence, so a form may repeat.
        used.append(removed)
        if not _replacement_found(h["added"], removed):
            bad.append(
                f"{label}: no added lines replace the call site with only "
                f"{NEW_KEYWORD}= added"
            )
    counts = {form: used.count(form) for form in FIRM_BUILD_CALL_SITES}
    if counts != FIRM_BUILD_CALL_SITE_COUNTS:
        bad.append(
            f"call sites changed {counts}, expected exactly "
            f"{FIRM_BUILD_CALL_SITE_COUNTS}"
        )
    return {"holds": not bad, "detail": bad, "call sites changed": used}


def _read_work(path: str) -> str:
    return (REPOSITORY_ROOT / path).read_text()


def r7(
    git_fn: Callable[..., str] | None = None,
    read_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """``git diff 59a9c4668`` touches only section 6's list (A-S10 limits).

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
                "ls-files", "--others", "--exclude-standard", "--", "packages", "tools"
            ).split()
        )
    )
    outside = [p for p in changed if p not in ALLOWED_CHANGES]
    forbidden = [p for p in changed if p in MUST_NOT_CHANGE]
    tests = [
        p
        for p in changed
        if p.startswith("packages/microcosm-build/tests/") and p != NEW_TEST
    ]
    ci = [p for p in changed if p.startswith(".github")]
    out: dict[str, Any] = {
        "changed": changed,
        "outside_allowed": outside,
        "must_not_change_touched": forbidden,
        "existing tests or fixtures touched": tests,
        "ci": ci,
    }
    holds = not outside and not forbidden and not ci and not tests
    if FIRM_TABLE in changed:
        out["firm_table.py (A-S10)"] = firm_table_hunks(
            run("show", f"{BASE_COMMIT}:{FIRM_TABLE}"),
            read(FIRM_TABLE),
            run("diff", "-U0", BASE_COMMIT, "--", FIRM_TABLE),
        )
        holds &= out["firm_table.py (A-S10)"]["holds"]
    if FIRM_BUILD in changed:
        out["firm_build.py (A-S10)"] = firm_build_hunks(
            run("diff", "-U0", BASE_COMMIT, "--", FIRM_BUILD)
        )
        holds &= out["firm_build.py (A-S10)"]["holds"]
    out["holds"] = bool(holds)
    return out


def clean_tree() -> tuple[bool, str, str]:
    dirty = git("status", "--porcelain", "--", "packages", "tools").strip()
    commit = git("rev-parse", "HEAD").strip()
    return not dirty, dirty, commit


# --- sources (section 3) ----------------------------------------------------------------


def read_sources() -> dict[str, Any]:
    """T5's sources (post hoc T5-ph fixture, paybill, pay distribution,
    take-up), the curves, the published means and HMRC's figures, each tied
    to the pre-registered values (S5)."""

    sources = t5.read_sources(PAY_BY_SIZE_DIR, True)
    sources["curves"] = uk_firm_pay_spread_curves(sources["pay_distribution"])
    sources["published means"] = uk_firm_pay_spread_published_means(
        PAY_DISTRIBUTION_DIR
    )
    check = read_uk_firm_employment_allowance_check(EA_CHECK_DIR)
    bands = {
        b.label: float(b.hmrc_claimants)
        for b in uk_firm_employment_allowance_takeup_bands(sources["takeup"])
    }
    hmrc = {"cost": check.cost_gbp, "claimants": check.claimants, "bands": bands}
    if (
        check.cost_gbp != HMRC_COST
        or check.claimants != HMRC_CLAIMANTS
        or any(bands.get(b) != v for b, v in HMRC_BANDS.items())
    ):
        raise StopError(
            "S5", f"HMRC's fixtures differ from the pre-registration: {hmrc}"
        )
    sources["hmrc"] = hmrc
    sources["sha256"]["EA check dir"] = t5._dir_sha(EA_CHECK_DIR)
    return sources


def p10(r_receipt: dict | None = None) -> dict[str, Any]:
    """The pay distribution CSV equals its provenance (and ``ref``'s
    ``inputs.pay_distribution``); the EA check equals T2's basis
    ``source_sha256``; each take-up CSV equals its provenance."""

    detail: dict[str, Any] = {}
    prov = json.loads(next(PAY_DISTRIBUTION_DIR.glob("*.provenance.json")).read_text())
    for name, entry in prov["files"].items():
        sha = sha256_file(PAY_DISTRIBUTION_DIR / name)
        detail[f"pay distribution {name} equals its provenance"] = (
            sha == entry["sha256"]
        )
        if r_receipt is not None:
            detail[f"pay distribution {name} equals ref inputs.pay_distribution"] = (
                r_receipt.get("inputs", {}).get("pay_distribution", {}).get(name) == sha
            )
    bases = pd.read_csv(TAX_TOTAL_BASES, dtype=str, keep_default_na=False)
    ea_sha = sha256_file(next(EA_CHECK_DIR.glob("*.csv")))
    for total in ("employment_allowance", "employment_allowance_claimants"):
        pinned = set(bases.loc[bases["total"] == total, "source_sha256"])
        detail[f"EA check equals tax_total_bases {total}.source_sha256"] = pinned == {
            ea_sha
        }
    for path in sorted(TAKEUP_DIR.glob("*.provenance.json")):
        entry = json.loads(path.read_text())["file"]
        detail[f"take-up {entry['name']} equals its provenance"] = (
            sha256_file(TAKEUP_DIR / entry["name"]) == entry["sha256"]
        )
    return {"holds": all(v is True for v in detail.values()), "detail": detail}


# --- the rule on a table (stage 0) ---------------------------------------------------


def _w(table: pd.DataFrame) -> np.ndarray:
    return table["firm_weight"].to_numpy(np.float64)


def _status(table: pd.DataFrame) -> np.ndarray:
    return table["ons_legal_status"].to_numpy().astype(np.int64)


def micro_mask(table: pd.DataFrame) -> np.ndarray:
    return uk_firm_pay_spread_micro_mask(
        _status(table), table["firm_employees"].to_numpy()
    )


def rule_flag(table: pd.DataFrame) -> np.ndarray:
    """The single-director rule: status 1 and ONS employment 1."""

    return (_status(table) == 1) & (table["ons_employment"].to_numpy() == 1)


@dataclasses.dataclass
class SeedContext:
    seed: int
    rseed: int
    table: pd.DataFrame
    receipt: dict[str, Any]
    uncapped: np.ndarray
    rule_frame: pd.DataFrame
    micro: np.ndarray


def make_context(seed: int, table: pd.DataFrame, receipt: dict, sources) -> SeedContext:
    return SeedContext(
        seed=seed,
        rseed=int(receipt["seed"]),
        table=table,
        receipt=receipt,
        uncapped=t5._below_uncapped(table, sources["pay_distribution"]),
        rule_frame=table.assign(**{SD_FLAG: rule_flag(table)}),
        micro=micro_mask(table),
    )


def spread_stage(
    ctx: SeedContext, sources: dict, lam: float, curves: dict | None = None
) -> dict[str, Any]:
    """Part A, the mean pay and the re-capped below-threshold paybill."""

    pay, record = uk_firm_pay_spread_factors(
        ctx.table,
        ctx.table,
        sources["paybill"],
        sources["curves"] if curves is None else curves,
        lam=float(lam),
        seed=ctx.rseed,
        published_means=sources["published means"],
    )
    return {
        "paybill": pay,
        "record": record,
        "mean_pay": t5._mean_pay(pay, ctx.table["firm_employees"].to_numpy()),
        "below": np.minimum(ctx.uncapped, pay),
    }


def draw_stage(
    ctx: SeedContext, sources: dict, spread: dict, share: float, full: bool = False
) -> dict[str, Any]:
    """Part B (candidates reset to the rule), the take-up re-run, the doubles
    and the tax totals."""

    flag, sd_record = uk_firm_single_director_draw(
        ctx.rule_frame, share=share, seed=ctx.rseed
    )
    expected = ctx.table.assign(
        **{
            PAYBILL: spread["paybill"],
            MEAN_PAY: spread["mean_pay"],
            BELOW_PAY: spread["below"],
            SD_FLAG: flag,
        }
    )
    claims, take = t5.takeup_draw(expected, sources, ctx.rseed)
    expected[CLAIMS] = claims
    doubles = uk_firm_tax_doubles(expected)
    taxes = t5._taxes(expected)
    out = {
        "summary": summarise(expected, doubles, taxes, take),
        "record": {**spread["record"], SD: sd_record},
    }
    if full:
        out.update(expected=expected, doubles=doubles, taxes=taxes, take=take)
    return out


def evaluate(
    ctx: SeedContext,
    sources: dict,
    lam: float,
    share: float,
    *,
    curves: dict | None = None,
    full: bool = False,
) -> dict[str, Any]:
    return draw_stage(
        ctx, sources, spread_stage(ctx, sources, lam, curves), share, full
    )


def _take_band(take: dict, label: str, field: str) -> float | None:
    for b in take["bands"]:
        if b["band"] == label:
            return float(b[field])
    return None


def summarise(
    table: pd.DataFrame, doubles: dict, taxes: dict, take: dict
) -> dict[str, Any]:
    w = _w(table)
    ea = doubles["employment_allowance"]
    zero = table[CLAIMS].to_numpy(bool) & ~(ea > 0)
    e = taxes["components"]["ea"]
    return {
        "ea.cost": e["cost"],
        "ea.claimants": e["claimants"],
        "ea.claimants_by_employee_band": {
            b: e["claimants_by_employee_band"][b] for b in ("1-9", "10-49", "50-249")
        },
        "ea.mean_per_claimant": e["mean_per_claimant"],
        "ea.claimants_at_full_5000": e["claimants_at_full_5000"],
        "nic.ni_before_allowance": taxes["components"]["nic"]["ni_before_allowance"],
        "levy.total": taxes["components"]["levy"]["total"],
        "zero-liability drawn claimants (weighted)": math.fsum(w[zero]),
        "zero-liability drawn claimants (rows)": int(zero.sum()),
        "take-up 1-9 propensity": _take_band(take, "1-9", "propensity"),
    }


def decomposition_line(taxes: dict) -> dict[str, Any]:
    """Amendment A-D's report line, read by key from a tax totals record."""

    e = taxes["components"]["ea"]
    return {
        "ea.cost": e["cost"],
        "ea.claimants": e["claimants"],
        "ea.claimants 1-9": e["claimants_by_employee_band"]["1-9"],
        "ea.claimants 10-49": e["claimants_by_employee_band"]["10-49"],
        "nic.ni_before_allowance": taxes["components"]["nic"]["ni_before_allowance"],
        "levy.total": taxes["components"]["levy"]["total"],
    }


# --- the root-find (section 7 step 4) -------------------------------------------------


def round_half_even(x: Fraction, dp: int = LAMBDA_DP) -> Fraction:
    """``x`` rounded to ``dp`` decimals, half to even, exactly."""

    scaled = Fraction(x) * 10**dp
    floor = scaled.numerator // scaled.denominator
    rest = scaled - floor
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and floor % 2 == 1):
        floor += 1
    return Fraction(floor, 10**dp)


def _evaluate_point(f: Callable[[Fraction], float], lam: Fraction) -> float:
    try:
        value = float(f(lam))
    except StopError:
        raise
    except ValueError as error:
        if str(error).startswith("S4"):
            raise StopError("S4", str(error)) from None
        raise StopError(
            "S6", f"the root-find cannot evaluate {float(lam)}: {error}"
        ) from None
    except Exception as error:  # noqa: BLE001 - S6 by rule
        raise StopError(
            "S6", f"the root-find cannot evaluate {float(lam)}: {error}"
        ) from None
    if not math.isfinite(value):
        raise StopError("S6", f"f({float(lam)}) is not finite")
    return value


def root_find(
    f: Callable[[Fraction], float],
    target: float,
    grid: tuple[Fraction, ...] = GRID,
    tol: Fraction = BISECTION_TOL,
) -> dict[str, Any]:
    """The pre-registered root-find on f (the three-seed mean EA cost).

    Smallest grid crossing f(lambda_i) > target >= f(lambda_{i+1}); bisection
    until the interval is no wider than ``tol``; lambda* the final midpoint
    rounded half to even at 3 decimals. f(0) <= target is S6; no crossing
    (so f(1) > target) gives lambda* = 1, at the end of its range.
    """

    values = [(lam, _evaluate_point(f, lam)) for lam in grid]
    unexpected: list[str] = []
    monotone = all(values[i + 1][1] <= values[i][1] for i in range(len(values) - 1))
    if not monotone:
        unexpected.append(
            "f is not non-increasing on the grid (section 15); the smallest "
            "crossing applies"
        )
    out: dict[str, Any] = {
        "target": target,
        "grid": [[float(lam), v] for lam, v in values],
        "monotone on the grid": monotone,
        "f(1) above the target": values[-1][1] > target,
    }
    if values[0][1] <= target:
        raise StopError("S6", "f(0) is at or below the target")
    crossing = next(
        (
            i
            for i in range(len(values) - 1)
            if values[i][1] > target >= values[i + 1][1]
        ),
        None,
    )
    if crossing is None:
        unexpected.append(f"lambda* = 1 ({END_LABEL})")
        out.update(
            {
                "lambda*": 1.0,
                "lambda* exact": "1",
                "label": END_LABEL,
                "bracket": None,
                "path": [],
                "final interval": None,
                "unexpected": unexpected,
            }
        )
        return out
    if values[-1][1] > target:
        unexpected.append(
            "f(1) is above the target although the grid crosses it (non-monotone): "
            "the smallest crossing is taken (implementer choice 2)"
        )
    lo, hi = values[crossing][0], values[crossing + 1][0]
    bracket = [float(lo), float(hi)]
    path = []
    while hi - lo > tol:
        mid = (lo + hi) / 2
        v = _evaluate_point(f, mid)
        path.append([float(mid), v])
        if v > target:
            lo = mid
        else:
            hi = mid
    star = round_half_even((lo + hi) / 2)
    out.update(
        {
            "lambda*": float(star),
            "lambda* exact": str(star),
            "label": "closed",
            "bracket": bracket,
            "path": path,
            "final interval": [float(lo), float(hi)],
            "final interval exact": [str(lo), str(hi)],
            "unexpected": unexpected,
        }
    )
    return out


def interpolate_crossing(
    pairs: list[tuple[float, float]], target: float
) -> dict[str, Any]:
    """M5 / M6: lambda*(s) by linear interpolation in the smallest crossing
    interval of a grid (no bisection)."""

    if pairs[0][1] <= target:
        return {"lambda*(s)": None, "label": "f(0) at or below the target"}
    for (l0, f0), (l1, f1) in zip(pairs, pairs[1:], strict=False):
        if f0 > target >= f1:
            return {
                "lambda*(s)": l0 + (f0 - target) / (f0 - f1) * (l1 - l0),
                "label": "interpolated",
            }
    return {"lambda*(s)": 1.0, "label": END_LABEL}


# --- stage 0's reproduction (section 7 step 2) ---------------------------------------


def implied_levels(table: pd.DataFrame, receipt: dict, sources: dict) -> np.ndarray:
    """Implementer choice 6: each row's T5-ph Below-20 level per head."""

    rec = receipt[T5_KEY]
    groups = uk_firm_pay_by_size_groups(table, sources["paybill"])
    mean = uk_firm_paybill_mean_pay(table, sources["paybill"])
    rho = float(rec["rho"]["below_20"])
    snap = float(rec.get("phi_snap", 0.0))
    factor = np.ones(len(table), dtype=np.float64)
    for g, entry in rec["groups"].items():
        value = float(entry["k"]) * rho
        if abs(value - 1.0) <= snap:
            value = 1.0
        factor[groups == g] = value
    return mean * factor


def reproduce(
    ctx: SeedContext, sources: dict, curves: dict | None = None
) -> dict[str, Any]:
    """Section 7 step 2, (a)-(f); each failure is stop S5."""

    table, receipt = ctx.table, ctx.receipt
    out: dict[str, Any] = {}
    employees = table["firm_employees"].to_numpy()
    bands = np.asarray(uk_firm_employee_size_bands(employees)).astype(str)
    out["(a) size band reproduced"] = bool(
        np.array_equal(bands, table["firm_employee_size_band"].astype(str).to_numpy())
    )
    pay = table[PAYBILL].to_numpy(np.float64)
    have = table[BELOW_PAY].to_numpy(np.float64)
    below = np.minimum(ctx.uncapped, pay)
    worst = float(
        np.max(np.abs(below - have) / np.maximum(np.abs(have), 1.0)) if len(have) else 0
    )
    out["(b) below-threshold paybill reproduced (max relative)"] = worst
    out["(b) holds"] = worst <= TIGHT
    claims, record = t5.takeup_draw(table, sources, ctx.rseed)
    out["(c) claims reproduced"] = bool(
        np.array_equal(claims, table[CLAIMS].to_numpy(bool))
    )
    bad: list[str] = []
    _compare_records(_jsonable(record), _jsonable(receipt[TAKEUP]), TAKEUP, bad)
    out["(c) take-up record reproduced"] = bad[:20] or True
    out["(d) single-director rule reproduced"] = bool(
        np.array_equal(rule_flag(table), table[SD_FLAG].to_numpy(bool))
    )
    micro = ctx.micro
    groups = uk_firm_pay_by_size_groups(table, sources["paybill"])
    level = implied_levels(table, receipt, sources)
    per_head = np.zeros(len(table))
    has = employees > 0
    per_head[has] = pay[has] / employees[has]
    spread_worst, level_worst = 0.0, 0.0
    for g in sorted(set(groups[micro])):
        m = micro & (groups == g)
        values = per_head[m]
        spread_worst = max(
            spread_worst,
            float(np.max(np.abs(values - values[0]) / max(abs(values[0]), 1e-300))),
        )
        level_worst = max(
            level_worst, float(np.max(np.abs(values - level[m]) / np.abs(level[m])))
        )
    out["(e) pay per head one value within each M group (max relative)"] = spread_worst
    out["(e) equals the T5-ph record's Below-20 level (max relative)"] = level_worst
    out["(e) holds"] = spread_worst <= TIGHT and level_worst <= TIGHT
    ident = evaluate(ctx, sources, 0.0, 1.0, curves=curves, full=True)["expected"]
    same = {}
    for c in LISTED_COLUMNS:
        a, b = ident[c].to_numpy(), table[c].to_numpy()
        if c in (SD_FLAG, CLAIMS):
            same[c] = bool(np.array_equal(a.astype(bool), b.astype(bool)))
        elif c == PAYBILL:
            # N2: lambda 0 returns the same array, so the paybill matches exactly.
            same[c] = bool(np.array_equal(a.astype(np.float64), b.astype(np.float64)))
        else:
            a, b = a.astype(np.float64), b.astype(np.float64)
            same[c] = bool(np.all(np.abs(a - b) <= TIGHT * np.maximum(np.abs(b), 1.0)))
    out["(f) lambda 0 and s 1 give back the table (five columns)"] = same
    out["holds"] = (
        out["(a) size band reproduced"]
        and out["(b) holds"]
        and out["(c) claims reproduced"]
        and out["(c) take-up record reproduced"] is True
        and out["(d) single-director rule reproduced"]
        and out["(e) holds"]
        and all(same.values())
    )
    return out


# --- figures shared by stage 0 and the build mode -------------------------------------


def one_employee_claimants(table: pd.DataFrame, doubles: dict) -> dict[str, float]:
    w = _w(table)
    status = _status(table)
    one = (table["firm_employees"].to_numpy() == 1) & (
        doubles["employment_allowance"] > 0
    )
    return {str(s): math.fsum(w[one & (status == s)]) for s in range(1, 8)}


def held_out_tvd(take: dict) -> dict[str, float | None]:
    """Implementer choice 9: TVD of shares over HMRC rows with a count."""

    out: dict[str, float | None] = {}
    for key in ("sector", "region"):
        block = take.get("held_out", {}).get(key)
        if block is None:
            out[key] = None
            continue
        rows = [r for r in block["rows"] if r["hmrc_claimants"]]
        model = np.array([r["model_weighted_claimants"] for r in rows], dtype=float)
        hmrc = np.array([r["hmrc_claimants"] for r in rows], dtype=float)
        if model.sum() <= 0 or hmrc.sum() <= 0:
            out[key] = None
            continue
        out[key] = float(0.5 * np.abs(model / model.sum() - hmrc / hmrc.sum()).sum())
    return out


def t_lines(tax_ref: dict, tax_step: dict, *, arm_d: bool = False) -> dict[str, Any]:
    """T1-T3 (section 10), read by key from the tax totals records. Arm D:
    T2 and T3 only (EA cost stated, not judged)."""

    ea_r, ea_s = tax_ref["components"]["ea"], tax_step["components"]["ea"]
    lines: dict[str, Any] = {}
    if not arm_d:
        lo, hi = T1_RANGE
        cost = ea_s["cost"]
        lines["T1"] = {
            "rule": "ea.cost in [2.805bn, 3.795bn] (in-sample: lambda is closed on it)",
            "ref": ea_r["cost"],
            "step": cost,
            "margin": min(cost - lo, hi - cost),
            "passes": lo <= cost <= hi,
        }
    ratio = ea_s["claimants"] / HMRC_CLAIMANTS
    lo, hi = T2_RANGE
    lines["T2(a)"] = {
        "rule": "ea.claimants / 1,223,000 in [0.98, 1.02]",
        "ref": ea_r["claimants"] / HMRC_CLAIMANTS,
        "step": ratio,
        "margin": min(ratio - lo, hi - ratio),
        "passes": lo <= ratio <= hi,
    }
    for b in T2_BANDS:
        r = ea_r["claimants_by_employee_band"][b]
        s = ea_s["claimants_by_employee_band"][b]
        change = None if not r else s / r - 1
        lines[f"T2(b) {b}"] = {
            "rule": f"|ea.claimants_by_employee_band[{b}] step / ref - 1| <= 0.02",
            "ref": r,
            "step": s,
            "margin": None if change is None else T2_BAND_LIMIT - abs(change),
            "passes": change is not None and abs(change) <= T2_BAND_LIMIT,
        }
    nr = tax_ref["components"]["nic"]["ni_before_allowance"]
    ns = tax_step["components"]["nic"]["ni_before_allowance"]
    lines["T3"] = {
        "rule": "|delta nic.ni_before_allowance| <= 0.01 x ref",
        "ref": nr,
        "step": ns,
        "margin": T3_LIMIT * abs(nr) - abs(ns - nr),
        "passes": abs(ns - nr) <= T3_LIMIT * abs(nr),
    }
    lines["passes"] = all(v["passes"] for v in lines.values())
    return lines


def _t1_misses(t_by_seed: dict[Any, dict]) -> list[dict]:
    return [t["T1"] for t in t_by_seed.values() if "T1" in t and not t["T1"]["passes"]]


def outcome(t_by_seed: dict[Any, dict], lam: float | None = None) -> str:
    """ "passes", "fails (T1 only)" or "fails" over every seed.

    "fails (T1 only)" is section 12's row only: lambda* = 1, every T1 miss
    above the band, and T2 and T3 hold (N1). Any other T1 miss is "fails",
    and ``t1_unexpected`` lists it.
    """

    failed = {
        name
        for t in t_by_seed.values()
        for name, line in t.items()
        if name != "passes" and not line["passes"]
    }
    if not failed:
        return "passes"
    if failed == {"T1"} and lam == 1.0:
        if all(line["step"] > T1_RANGE[1] for line in _t1_misses(t_by_seed)):
            return "fails (T1 only)"
    return "fails"


def t1_unexpected(t_by_seed: dict[Any, dict], lam: float | None) -> list[str]:
    """N1: a T1 miss with lambda* < 1 or below the band is not a section 12
    row (section 1 decision 4 says it should be impossible)."""

    misses = _t1_misses(t_by_seed)
    if misses and (lam != 1.0 or any(line["step"] < T1_RANGE[0] for line in misses)):
        return ["T1 fails with lambda* < 1 or below the band"]
    return []


def arm_d_permitted(expected: dict) -> bool:
    """Section 12: arm D after "fails (T1 only)" or "fails", and only when
    M1's T2 and T3 hold on every seed (the parent's go-ahead is separate)."""

    return expected.get("outcome") in ("fails (T1 only)", "fails") and (
        expected.get("arm D (M1) T2 and T3 hold on every seed") is True
    )


def status_text(result: str, *, arm_d: bool, lam: float | None) -> str:
    name = "T5b arm D" if arm_d else "T5b"
    if result == "passes":
        text = f"{name} passes, P11 pending"
        if not arm_d and lam == 1.0:
            text += f" (lambda {END_LABEL})"
    else:
        text = f"{name} {result}"
    return f"{text}; {BASE_LABEL}; {EA_LABEL}"


def direction_values(
    tax_ref: dict,
    tax_step: dict,
    one_ref: dict,
    one_step: dict,
    prop_ref: float | None,
    prop_step: float | None,
    below_ref: float,
    below_step: float,
) -> dict[str, Any]:
    er, es = tax_ref["components"]["ea"], tax_step["components"]["ea"]
    nr, ns = tax_ref["components"]["nic"], tax_step["components"]["nic"]
    mr, ms = er["mean_per_claimant"], es["mean_per_claimant"]
    values = {
        "NIC before EA (rises or stays)": ns["ni_before_allowance"]
        - nr["ni_before_allowance"],
        "EA cost (falls)": es["cost"] - er["cost"],
        "EA mean per claimant (falls)": None if mr is None or ms is None else ms - mr,
        "claimants, doubles (fall or stay)": es["claimants"] - er["claimants"],
        "one-employee claimants, status 1 (rise)": one_step["1"] - one_ref["1"],
        "claimants at the full £5,000 (fall)": es["claimants_at_full_5000"]
        - er["claimants_at_full_5000"],
        "1-9 take-up propensity (falls)": None
        if prop_ref is None or prop_step is None
        else prop_step - prop_ref,
        "below-threshold paybill (falls or stays)": below_step - below_ref,
    }
    out = {}
    for name, relation in DIRECTIONS:
        v = values[name]
        if v is None:
            ok = False
        elif relation == ">=0":
            ok = v >= 0
        elif relation == "<=0":
            ok = v <= 0
        elif relation == ">0":
            ok = v > 0
        else:
            ok = v < 0
        out[name] = {
            "value": v,
            "sign": None if v is None else int(np.sign(v)),
            "expected": relation,
            "as expected": bool(ok),
        }
    return out


def figures(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    record: dict,
    take_ref: dict,
    take_step: dict,
    tax_ref: dict,
    tax_step: dict,
    s_ref: dict,
    s_step: dict,
    d_ref: dict,
    d_step: dict,
    guard_ref: float,
    guard_step: float,
) -> dict[str, Any]:
    """Section 11's figures (every key of ``FIGURE_RANGES``) and extras."""

    w = _w(ref)
    groups = record.get("groups", {})
    cs = [e["c"] for e in groups.values() if e["m_rows"] >= 50]
    ea_s = tax_step["components"]["ea"]
    one_r = one_employee_claimants(ref, d_ref)
    one_s = one_employee_claimants(step, d_step)
    below_r = math.fsum(w * ref[BELOW_PAY].to_numpy(np.float64))
    below_s = math.fsum(w * step[BELOW_PAY].to_numpy(np.float64))
    tvd_r, tvd_s = held_out_tvd(take_ref), held_out_tvd(take_step)
    sd = record.get(SD, {})
    curves = record.get("curves", {})

    def ratio(a: float, b: float) -> float | None:
        return a / b if b else None

    def diff(a: float | None, b: float | None) -> float | None:
        return None if a is None or b is None else a - b

    nic_r = tax_ref["components"]["nic"]["ni_before_allowance"]
    nic_s = tax_step["components"]["nic"]["ni_before_allowance"]
    out = {
        "lambda*": record.get("lambda"),
        "c_g min, groups with >= 50 M rows (†)": min(cs) if cs else None,
        "c_g max, groups with >= 50 M rows (†)": max(cs) if cs else None,
        "m x c min over M (†)": record.get("factor_min"),
        "m x c max over M (†)": record.get("factor_max"),
        "q max over curve keys (†)": max(
            (c["q_max"] for c in curves.values()), default=None
        ),
        "largest group M paybill residual (relative)": max(
            (abs(e["residual"]) for e in groups.values()), default=0.0
        ),
        "|total paybill step / ref - 1|": abs(
            s_step["all"]["paybill"] / s_ref["all"]["paybill"] - 1
        ),
        "|guard step / ref - 1|": abs(guard_step / guard_ref - 1),
        "NIC before EA step / ref - 1": nic_s / nic_r - 1,
        "EA cost (£) (T1)": ea_s["cost"],
        "EA mean per claimant, step (£) (†)": ea_s["mean_per_claimant"],
        "claimants at the full £5,000, share of claimants (†)": ratio(
            ea_s["claimants_at_full_5000"], ea_s["claimants"]
        ),
        "ea.claimants / 1,223,000 (T2)": ea_s["claimants"] / HMRC_CLAIMANTS,
        "zero-liability drawn claimants (weighted)": math.fsum(
            w[step[CLAIMS].to_numpy(bool) & ~(d_step["employment_allowance"] > 0)]
        ),
        "one-employee claimants, status 1 (weighted) (†)": one_s["1"],
        "one-employee claimants, status 2, step / ref (†)": ratio(
            one_s["2"], one_r["2"]
        ),
        "one-employee claimants, status 3, step / ref (†)": ratio(
            one_s["3"], one_r["3"]
        ),
        "one-employee claimants, status 7, step / ref (†)": ratio(
            one_s["7"], one_r["7"]
        ),
        "single-director rows switched off": sd.get("switched_off_rows"),
        "single-director weight switched off": sd.get("switched_off_weight"),
        "1-9 take-up propensity (†)": _take_band(take_step, "1-9", "propensity"),
        "50-249 claimants (doubles)": ea_s["claimants_by_employee_band"]["50-249"],
        "below-threshold paybill step / ref (†)": ratio(below_s, below_r),
        "held-out sector TVD step - ref (†)": diff(tvd_s["sector"], tvd_r["sector"]),
        "held-out region TVD step - ref (†)": diff(tvd_s["region"], tvd_r["region"]),
        "NIC after EA step - ref (£) (†)": s_step["all"]["nic"] - s_ref["all"]["nic"],
        "status 4 paybill change, absolute (£) (†)": abs(
            s_step["status 4"]["paybill"] - s_ref["status 4"]["paybill"]
        ),
    }
    out["_extras"] = {
        "one-employee claimants by status (ref, step)": {"ref": one_r, "step": one_s},
        "held-out TVD (ref, step)": {"ref": tvd_r, "step": tvd_s},
        "implied NIC rate on paybill (ref, step)": [
            tax_ref["components"]["nic"]["implied_rate_on_paybill"],
            tax_step["components"]["nic"]["implied_rate_on_paybill"],
        ],
        "directions": direction_values(
            tax_ref,
            tax_step,
            one_r,
            one_s,
            _take_band(take_ref, "1-9", "propensity"),
            _take_band(take_step, "1-9", "propensity"),
            below_r,
            below_s,
        ),
    }
    return out


def range_rows(seed: Any, f: dict, *, arm_d: bool = False) -> list[dict[str, Any]]:
    return [
        _range_row(seed, name, f[name], rng)
        for name, rng in FIGURE_RANGES.items()
        if not (arm_d and name in ARM_D_SKIP)
    ]


# --- stage 0 (section 7) --------------------------------------------------------------


def construction_checks(
    ctx: SeedContext,
    expected: pd.DataFrame,
    record: dict,
    sources: dict,
    guard: float,
    guard_ref: float,
) -> dict[str, Any]:
    """Stage 0's own identities: a miss is unexpected, never a stop (P6 stops
    at build)."""

    table = ctx.table
    w = _w(table)
    pr = table[PAYBILL].to_numpy(np.float64)
    pe = expected[PAYBILL].to_numpy(np.float64)
    u = np.isin(_status(table), (5, 6))
    employees = table["firm_employees"].to_numpy()
    band = t5.ashe_bands(table)
    k = t5.k_mask(table)
    band_gap = 0.0
    for mask in (employees >= 1, k):
        for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS:
            m = mask & (band == b)
            a, e = math.fsum((w * pr)[m]), math.fsum((w * pe)[m])
            band_gap = max(band_gap, _rel(e, a))
    source = sources["pay_by_size"]
    d_gap = max(
        abs(
            t5.cut_ratios(expected, source, cut)["D"]
            - t5.cut_ratios(table, source, cut)["D"]
        )
        for cut in ("A", "B")
    )
    rule = rule_flag(table)
    flag = expected[SD_FLAG].to_numpy(bool)
    try:
        validate_uk_firm_table(
            expected, single_director_draw=single_director_draw_for_export(record)
        )
        valid: Any = True
    except ValueError as error:
        valid = str(error)
    out = {
        "max |group residual|": max(
            (abs(e["residual"]) for e in record.get("groups", {}).values()),
            default=0.0,
        ),
        "total paybill (expected / ref) - 1": math.fsum(w * pe) / math.fsum(w * pr)
        - 1.0,
        "guard / ref guard - 1": guard / guard_ref - 1.0,
        "max relative band paybill change (cuts A and B)": band_gap,
        "max |T5 D change| (cuts A and B)": d_gap,
        "U rows bit-identical (paybill)": bool(np.array_equal(pr[u], pe[u])),
        "rows outside M bit-identical (paybill)": bool(
            np.array_equal(pr[~ctx.micro], pe[~ctx.micro])
        ),
        "flag only true to false, on candidates": bool(not np.any(flag & ~rule)),
        "validates with the draw record (A-S10)": valid,
    }
    out["holds"] = (
        out["max |group residual|"] <= TIGHT
        and abs(out["total paybill (expected / ref) - 1"]) <= TIGHT
        and abs(out["guard / ref guard - 1"]) <= TIGHT
        and band_gap <= TIGHT
        and d_gap <= TIGHT
        and out["U rows bit-identical (paybill)"]
        and out["rows outside M bit-identical (paybill)"]
        and out["flag only true to false, on candidates"]
        and valid is True
    )
    return out


def sealed_block(
    ctx: SeedContext,
    sources: dict,
    ev: dict,
    ref: dict,
    *,
    arm_d: bool,
) -> dict[str, Any]:
    """Everything stage 0 seals for one configuration (sealed, or M1 / arm D)."""

    table = ctx.table
    expected, doubles, taxes, take = (
        ev["expected"],
        ev["doubles"],
        ev["taxes"],
        ev["take"],
    )
    s_exp = t5.splits(expected, doubles)
    w = _w(table)
    paybill_ref = float(ctx.receipt["output"]["weighted_paybill_gbp"])
    guard_ref = float(
        ctx.receipt["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
    )
    guard = math.fsum(w * expected[PAYBILL].to_numpy(np.float64)) / (
        paybill_ref / guard_ref
    )
    fig = figures(
        table,
        expected,
        ev["record"],
        ctx.receipt[TAKEUP],
        take,
        ref["taxes"],
        taxes,
        ref["splits"],
        s_exp,
        ref["doubles"],
        doubles,
        guard_ref,
        guard,
    )
    nic_ref = ref["splits"]["all"]["nic before EA"]
    delta = s_exp["all"]["nic before EA"] - nic_ref
    changed = {
        c: int(np.sum(_differing_rows(table, expected, c))) for c in LISTED_COLUMNS
    }
    levy_rows = int(
        np.sum(doubles["apprenticeship_levy"] != ref["doubles"]["apprenticeship_levy"])
    )
    return {
        "lambda": ev["record"]["lambda"],
        "share": ev["record"][SD]["share"],
        "record": ev["record"],
        "take-up record": take,
        "tax totals": taxes,
        "T": t_lines(ref["taxes"], taxes, arm_d=arm_d),
        "summary": ev["summary"],
        "rows that differ from T5-ph step": changed,
        "levy rows that change": levy_rows,
        "largest M paybill (£)": float(
            np.max(expected[PAYBILL].to_numpy(np.float64)[ctx.micro], initial=0.0)
        ),
        "delta NIC before EA": delta,
        "delta NIC before EA by section": {
            s: s_exp["nic before EA by section"][s] - v
            for s, v in ref["splits"]["nic before EA by section"].items()
        },
        "splits": s_exp,
        "guard": guard,
        "figures": {k: v for k, v in fig.items() if k != "_extras"},
        "extras": fig["_extras"],
        "directions": fig["_extras"]["directions"],
        "ranges": range_rows(ctx.seed, fig, arm_d=arm_d),
        "construction": construction_checks(
            ctx, expected, ev["record"], sources, guard, guard_ref
        ),
        "public Q artefacts": t5.public_q_artefacts(expected, doubles),
        "_expected": expected,
    }


def m4_curves(sources: dict) -> dict:
    """M4: mu_c replaced by the published section mean, where published."""

    out = {}
    for key, curve in sources["curves"].items():
        mean = sources["published means"].get(key)
        if mean is not None and mean > 0:
            out[key] = dataclasses.replace(
                curve, mu=float(mean), q_max=curve.pay[-1] / float(mean)
            )
        else:
            out[key] = curve
    return out


def curve_table(sources: dict) -> dict[str, Any]:
    """M7: per key, mu_c against the published mean; q at 0.1, 0.5, 0.9."""

    out = {}
    for key, curve in sorted(sources["curves"].items()):
        q = uk_firm_pay_spread_q(curve, np.array([0.1, 0.5, 0.9]))
        out[key] = {
            "percentiles": list(curve.percentiles),
            "mu": curve.mu,
            "published_mean": sources["published means"].get(key),
            "q(0.1)": float(q[0]),
            "q(0.5)": float(q[1]),
            "q(0.9)": float(q[2]),
            "q_max": curve.q_max,
        }
    return out


def levy_bound(ctx: SeedContext, record: dict) -> dict[str, Any]:
    """Implementer choice 11 (section 5)."""

    employees = ctx.table["firm_employees"].to_numpy(np.float64)
    pay = ctx.table[PAYBILL].to_numpy(np.float64)
    m = ctx.micro & (employees > 0)
    top = float(np.max(pay[m] / employees[m], initial=0.0))
    q_max = max((c["q_max"] for c in record.get("curves", {}).values()), default=1.0)
    c_max = max((e["c"] for e in record.get("groups", {}).values()), default=1.0)
    bound = UK_FIRM_T5B_MICRO_MAX_EMPLOYEES * top * q_max * c_max
    return {
        "largest pay per head in M on ref (£)": top,
        "q max": q_max,
        "c_g max": c_max,
        "bound (£)": bound,
        "below the levy's £3m": bound < 3_000_000.0,
    }


def kink_count(ctx: SeedContext, d_ref: dict) -> dict[str, Any]:
    """Implementer choice 10: M rows at or below their NIC kink on ``ref``."""

    at = ctx.micro & ~(d_ref["firm_class_1_earnings_above_secondary_threshold"] > 0)
    return {"rows": int(at.sum()), "weight": math.fsum(_w(ctx.table)[at])}


def load_pinned(seed: int, t5ph_builds: Path) -> tuple[pd.DataFrame, dict]:
    folder = t5ph_builds / f"seed{seed}" / "step"
    parquet = folder / "uk_firms.parquet"
    receipt_path = folder / "uk_firms.receipt.json"
    pins = {
        "parquet": sha256_file(parquet) == T5PH_STEP_PARQUET[seed],
        "receipt": sha256_file(receipt_path) == T5PH_STEP_RECEIPT[seed],
    }
    if not all(pins.values()):
        raise StopError("S5", f"seed {seed}: T5-ph step pins differ: {pins}")
    return pd.read_parquet(parquet), json.loads(receipt_path.read_text())


def _per_row_frame(expected: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "firm_id": expected["firm_id"].to_numpy(),
            **{c: expected[c].to_numpy() for c in LISTED_COLUMNS},
        }
    )


def stage0(
    contexts: dict[int, SeedContext],
    sources: dict,
    t5ph: dict | None,
) -> dict[str, Any]:
    """The grid, the root-find, the sealed run and the memos (no writes)."""

    started = time.time()
    seeds = list(contexts)
    refs: dict[int, dict] = {}
    for seed, ctx in contexts.items():
        d_ref = uk_firm_tax_doubles(ctx.table)
        tax_ref = t5._taxes(ctx.table)
        if t5ph is not None:
            tie = t5.p9(tax_ref, t5ph["taxes"][str(seed)]["step"])
            if not tie["holds"]:
                raise StopError(
                    "S5", f"seed {seed}: ref tax totals differ from T5-ph's record"
                )
        refs[seed] = {
            "doubles": d_ref,
            "taxes": tax_ref,
            "splits": t5.splits(ctx.table, d_ref),
        }

    # M3, M5, M6: the 21-point grid at s = 0.9, 0.5 and 1.0 (Part A shared).
    shares = {"0.9": SHARE, **{str(v): v for v in MEMO_SHARES.values()}}
    grid: dict[str, dict[Fraction, dict[int, dict]]] = {s: {} for s in shares}
    for seed, ctx in contexts.items():
        for lam in GRID:
            t0 = time.time()
            try:
                spread = spread_stage(ctx, sources, float(lam))
                for name, share in shares.items():
                    ev = draw_stage(ctx, sources, spread, share)
                    grid[name].setdefault(lam, {})[seed] = ev["summary"]
            except StopError:
                raise
            except Exception as error:  # N8: every grid error is labelled
                code = "S4" if str(error).startswith("S4") else "S6"
                raise StopError(code, f"grid point {float(lam)}: {error}") from None
            progress(
                f"grid seed {seed} lambda {float(lam):.2f}: {time.time() - t0:.1f} s"
            )

    cache = grid["0.9"]

    def f(lam: Fraction) -> float:
        if lam not in cache:
            t0 = time.time()
            cache[lam] = {
                seed: evaluate(ctx, sources, float(lam), SHARE)["summary"]
                for seed, ctx in contexts.items()
            }
            progress(f"bisection lambda {float(lam):.6f}: {time.time() - t0:.1f} s")
        return math.fsum(cache[lam][s]["ea.cost"] for s in seeds) / len(seeds)

    rf = root_find(f, TARGET)
    lam_star = rf["lambda*"]
    progress(f"root-find done: {time.time() - started:.1f} s")

    def grid_table(name: str) -> dict[str, Any]:
        return {
            str(float(lam)): {
                "f (mean ea.cost over seeds)": math.fsum(
                    v["ea.cost"] for v in per_seed.values()
                )
                / len(per_seed),
                "seeds": {str(s): v for s, v in per_seed.items()},
            }
            for lam, per_seed in sorted(grid[name].items())
            if lam in GRID
        }

    memo_interp = {}
    for memo, share in MEMO_SHARES.items():
        pairs = [
            (
                float(lam),
                math.fsum(grid[str(share)][lam][s]["ea.cost"] for s in seeds)
                / len(seeds),
            )
            for lam in GRID
        ]
        memo_interp[memo] = {"share": share, **interpolate_crossing(pairs, TARGET)}

    m4 = m4_curves(sources)
    per_seed: dict[str, Any] = {}
    frames: dict[str, dict[int, pd.DataFrame]] = {SEALED: {}, ARM_D: {}}
    for seed, ctx in contexts.items():
        t0 = time.time()
        ref = refs[seed]
        sealed = sealed_block(
            ctx,
            sources,
            evaluate(ctx, sources, lam_star, SHARE, full=True),
            ref,
            arm_d=False,
        )
        arm = sealed_block(
            ctx,
            sources,
            evaluate(ctx, sources, 0.0, SHARE, full=True),
            ref,
            arm_d=True,
        )
        m2 = evaluate(ctx, sources, lam_star, 1.0, full=True)
        m4_ev = evaluate(ctx, sources, lam_star, SHARE, curves=m4, full=True)
        frames[SEALED][seed] = _per_row_frame(sealed["_expected"])
        frames[ARM_D][seed] = _per_row_frame(arm["_expected"])
        e_ref = ref["taxes"]["components"]["ea"]
        e_exp = sealed["tax totals"]["components"]["ea"]
        implied = (
            sources["hmrc"]["cost"]
            - sources["hmrc"]["bands"]["10-49"] * EA_AMOUNT
            - sources["hmrc"]["bands"]["50+"] * EA_AMOUNT
        ) / sources["hmrc"]["bands"]["1-9"]
        per_seed[str(seed)] = {
            "receipt seed": ctx.rseed,
            "inputs": {
                "T5-ph step parquet": T5PH_STEP_PARQUET[seed],
                "T5-ph step receipt": T5PH_STEP_RECEIPT[seed],
            },
            SEALED: sealed,
            ARM_D: arm,
            "M2 (spread only)": {
                "summary": m2["summary"],
                "record": m2["record"],
                "T": t_lines(ref["taxes"], m2["taxes"]),
            },
            "M4 (published-mean shape)": {
                "summary": m4_ev["summary"],
                "record c_g": {
                    g: e["c"] for g, e in m4_ev["record"].get("groups", {}).items()
                },
            },
            "decomposition": {
                "(a) draw alone: lambda 0, s 0.9": decomposition_line(
                    arm["tax totals"]
                ),
                "(b) spread alone: lambda*, s 1": decomposition_line(m2["taxes"]),
                "(c) both: lambda*, s 0.9": decomposition_line(sealed["tax totals"]),
                "ref (T5-ph step)": decomposition_line(ref["taxes"]),
                "label": "report lines only, not judged (amendment A-D)",
            },
            "M8 (HMRC's implied 1-9 mean)": {
                "HMRC implied 1-9 mean per claimant (£)": implied,
                "model 1-9 mean per claimant, ref (£)": (
                    e_ref["cost_by_employee_band"]["1-9"]
                    / e_ref["claimants_by_employee_band"]["1-9"]
                    if e_ref["claimants_by_employee_band"]["1-9"]
                    else None
                ),
                "model 1-9 mean per claimant, step (£)": (
                    e_exp["cost_by_employee_band"]["1-9"]
                    / e_exp["claimants_by_employee_band"]["1-9"]
                    if e_exp["claimants_by_employee_band"]["1-9"]
                    else None
                ),
                "label": "derived from the target; not a test",
            },
            "NIC kink on ref": kink_count(ctx, ref["doubles"]),
            "levy bound": levy_bound(ctx, sealed["record"]),
            "tax totals, T5-ph step": ref["taxes"],
            "reproduction": ctx.receipt.get("_reproduction"),
        }
        progress(f"sealed run and memos seed {seed}: {time.time() - t0:.1f} s")

    t_main = {s: v[SEALED]["T"] for s, v in per_seed.items()}
    t_arm = {s: v[ARM_D]["T"] for s, v in per_seed.items()}
    result = outcome(t_main, lam_star)
    out = {
        "kind": "t5b_stage0_expected",
        "base": BASE_LABEL,
        "ea_cost": EA_LABEL,
        "hmrc": sources["hmrc"],
        "target": TARGET,
        "lambda*": {
            "value": lam_star,
            "exact": rf["lambda* exact"],
            "label": rf["label"],
        },
        "root-find": rf,
        "M3 grid (s 0.9)": grid_table("0.9"),
        "M5 grid (s 0.5)": grid_table("0.5"),
        "M6 grid (s 1.0)": grid_table("1.0"),
        "M5 / M6 (lambda*(s) by interpolation)": memo_interp,
        "M7 curve table": curve_table(sources),
        "seeds": per_seed,
        "outcome": result,
        "T1-T3 hold on every seed": result == "passes",
        "arm D (M1) T2 and T3 hold on every seed": outcome(t_arm) == "passes",
        "seconds": round(time.time() - started, 1),
    }
    out["arm D permitted"] = arm_d_permitted(out)
    out["unexpected"] = stage0_unexpected(out) + t1_unexpected(t_main, lam_star)
    out["_frames"] = frames
    return out


def stage0_unexpected(out: dict) -> list[str]:
    items = list(out["root-find"]["unexpected"])
    lam = out["lambda*"]["value"]
    for seed, s in out["seeds"].items():
        sealed = s[SEALED]
        if not sealed["construction"]["holds"]:
            misses = [
                k
                for k, v in sealed["construction"].items()
                if k != "holds"
                and (
                    v is False
                    or isinstance(v, str)
                    or (not isinstance(v, bool) and abs(v) > TIGHT)
                )
            ]
            items.append(f"seed {seed}: stage 0 construction identities miss: {misses}")
        if s["NIC kink on ref"]["rows"] > 0:
            items.append(f"seed {seed}: M rows at or below their NIC kink on ref (> 0)")
        if sealed["levy rows that change"] > 0:
            items.append(f"seed {seed}: a row's levy changes at lambda*")
        for name, d in sealed["directions"].items():
            if not d["as expected"]:
                items.append(f"seed {seed}: sealed direction reversed: {name}")
        for r in sealed["ranges"]:
            if r["outside_twice"]:
                items.append(f"seed {seed}: {r['figure']} outside twice {r['range']}")
        changed = sealed["rows that differ from T5-ph step"]
        must = [SD_FLAG] + ([PAYBILL, MEAN_PAY] if lam > 0 else [])
        for c in must:
            if changed[c] == 0:
                items.append(f"seed {seed}: listed column {c} did not change")
    for block in (SEALED, ARM_D):
        lines = [
            n for n in next(iter(out["seeds"].values()))[block]["T"] if n != "passes"
        ]
        for line in lines:
            values = {s: v[block]["T"][line]["passes"] for s, v in out["seeds"].items()}
            if len(set(values.values())) > 1:
                items.append(f"{block}: seeds disagree on {line}: {values}")
    return items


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
        sources = read_sources()
        if args.t5ph_results is None or not Path(args.t5ph_results).is_file():
            raise StopError("S5", "the T5-ph results file is missing (P9 needs it)")
        if sha256_file(args.t5ph_results) != T5PH_RESULTS_SHA256:
            raise StopError("S5", f"{args.t5ph_results} differs from its pin")
        t5ph = json.loads(args.t5ph_results.read_text())
        started = utc_now()
        contexts: dict[int, SeedContext] = {}
        for seed in args.seeds:
            t0 = time.time()
            table, receipt = load_pinned(seed, args.t5ph_builds)
            fixtures = p10(receipt)
            if not fixtures["holds"]:
                raise StopError("S5", f"seed {seed}: fixture pins differ: {fixtures}")
            ctx = make_context(seed, table, receipt, sources)
            repro = reproduce(ctx, sources)
            if not repro["holds"]:
                raise StopError(
                    "S5", f"seed {seed}: reproduction fails: {_jsonable(repro)}"
                )
            receipt["_reproduction"] = repro
            contexts[seed] = ctx
            progress(f"seed {seed} loaded and reproduced: {time.time() - t0:.1f} s")
        out = stage0(contexts, sources, t5ph)
    except StopError as stop:
        print(f"stop {stop}")
        return 2
    except FileNotFoundError as error:
        print(f"stop S2: {error}")
        return 2
    # Every figure exists; now write (per-row files, expected.json, notes).
    for seed, ctx in contexts.items():
        out["seeds"][str(seed)]["reproduction"] = ctx.receipt["_reproduction"]
    frames = out.pop("_frames")
    out.update(commit=commit, started=started, sources_sha256=sources["sha256"])
    args.out.mkdir(parents=True, exist_ok=True)
    per_row: dict[str, dict[str, Any]] = {SEALED: {}, ARM_D: {}}
    for block, stem in (
        (SEALED, "expected_rows_seed"),
        (ARM_D, "expected_rows_armD_seed"),
    ):
        for seed, frame in frames[block].items():
            path = args.out / f"{stem}{seed}.parquet"
            frame.to_parquet(path, index=False)
            per_row[block][str(seed)] = {"file": path.name, "sha256": sha256_file(path)}
    out["per-row files"] = per_row
    out["written"] = utc_now()
    path = args.out / "expected.json"
    path.write_text(json.dumps(_jsonable(out), indent=1, default=str) + "\n")
    sha = sha256_file(path)
    text = (
        render_expect(out) + f"\nexpected.json sha256 {sha}, written {out['written']}\n"
    )
    if args.notes is not None and args.notes.is_dir():
        shutil.copyfile(path, args.notes / "tier2-T5b-expected.json")
        for block in per_row.values():
            for entry in block.values():
                shutil.copyfile(
                    args.out / entry["file"], args.notes / f"tier2-T5b-{entry['file']}"
                )
        (args.notes / "tier2-T5b-stage0.md").write_text(text)
    print(text)
    return 0 if out["T1-T3 hold on every seed"] else 3


def render_expect(out: dict) -> str:
    j = lambda v: json.dumps(_jsonable(v), default=str)  # noqa: E731
    lines = ["# T5b stage 0 (sealed expectations)", ""]
    lines.append(f"- {BASE_LABEL}; {EA_LABEL}")
    lines.append(f"- commit {out.get('commit')}; written {out.get('written')}")
    star = out["lambda*"]
    lines.append(f"- lambda* {star['value']} ({star['exact']}; {star['label']})")
    rf = out["root-find"]
    lines.append(f"- bracket {rf['bracket']}; final interval {rf['final interval']}")
    lines.append(f"- bisection path {j(rf['path'])}")
    lines.append(f"- grid (lambda, f) {j(rf['grid'])}")
    lines.append(
        f"- outcome: {out['outcome']}; arm D permitted: {out['arm D permitted']}"
    )
    lines.append(f"- M5 / M6: {j(out['M5 / M6 (lambda*(s) by interpolation)'])}")
    lines += ["", "## M7 curve table", ""]
    for key, c in out["M7 curve table"].items():
        lines.append(f"- {key}: {j(c)}")
    for seed, s in out["seeds"].items():
        lines += ["", f"## seed {seed}", ""]
        lines.append(f"- reproduction: {j(s.get('reproduction'))}")
        for block in (SEALED, ARM_D):
            b = s[block]
            lines.append(f"### {block} (lambda {b['lambda']}, s {b['share']})")
            for name, line in b["T"].items():
                if name != "passes":
                    lines.append(f"- {name}: {j(line)}")
            rec = b["record"]
            lines.append(
                f"- record: m_rows {rec['m_rows']}, changed_rows {rec['changed_rows']}, "
                f"m [{rec['m_min']}, {rec['m_max']}], factor [{rec['factor_min']}, "
                f"{rec['factor_max']}]; single director {j(rec[SD])}"
            )
            for g, e in rec.get("groups", {}).items():
                lines.append(f"  - groups.{g}: {j(e)}")
            lines.append(f"- rows that differ: {b['rows that differ from T5-ph step']}")
            lines.append(f"- summary: {j(b['summary'])}")
            lines.append(f"- directions: {j(b['directions'])}")
            lines.append(f"- construction: {j(b['construction'])}")
            lines.append(f"- figures: {j(b['figures'])}")
        lines.append(f"- decomposition (A-D): {j(s['decomposition'])}")
        lines.append(f"- M2: {j(s['M2 (spread only)']['summary'])}")
        lines.append(f"- M4: {j(s['M4 (published-mean shape)'])}")
        m8 = s["M8 (HMRC's implied 1-9 mean)"]
        lines.append(f"- M8: {j(m8)}")
        lines.append(f"- NIC kink on ref: {j(s['NIC kink on ref'])}")
        lines.append(f"- levy bound: {j(s['levy bound'])}")
    lines += ["", "## Unexpected", ""]
    lines += [f"- {u}" for u in out["unexpected"]] or ["- none"]
    return "\n".join(lines) + "\n"


# --- builds (section 8) --------------------------------------------------------------


def _build(seed: int, out: Path, lam: float | None) -> dict[str, Any]:
    """T5-ph's ``step`` recipe (T4a's ``step`` + T5-ph), plus the flag."""

    rules = MixDoubleRules()
    extra: dict[str, Any] = {}
    if lam is not None:
        extra["pay_spread_lambda"] = lam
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
        **REFERENCE_DIRS,
        **extra,
    )


def make_builds(
    builds: Path,
    seeds: list[int],
    commit: str,
    lam: float,
    expected_meta: dict[str, Any],
    arm_d: bool,
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "commit": commit,
        "expected.json": expected_meta,
        "lambda*": lam,
        "arm D": arm_d,
        "builds": {},
    }
    stops: list[str] = []
    for seed in seeds:
        for name, flag in (("ref", None), ("step", lam)):
            folder = builds / f"seed{seed}" / name
            started = time.time()
            start_utc = utc_now()
            if start_utc <= expected_meta["time"]:
                stops.append("expected.json is not older than the build")
                break
            try:
                _build(seed, folder, flag)
            except ValueError as error:
                stops.append(f"S4: seed {seed} {name}: the build raised")
                print(f"seed {seed} {name}: refused: {error}", file=sys.stderr)
                continue
            ended = time.time()
            provenance["builds"][f"{seed}/{name}"] = {
                "start": start_utc,
                "end": utc_now(),
                "seconds": round(ended - started, 1),
                "sha256": sha256_file(folder / "uk_firms.parquet"),
            }
            progress(f"seed {seed} {name}: {ended - started:.1f} s")
    (builds / "report").mkdir(parents=True, exist_ok=True)
    (builds / "report" / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    return {"provenance": provenance, "stops": stops}


# --- P1-P4 ---------------------------------------------------------------------------


def p1(seed: int, ref, ref_receipt, sha: str, rsha: str, t5ph_builds: Path) -> dict:
    holds = sha == T5PH_STEP_PARQUET[seed] and rsha == T5PH_STEP_RECEIPT[seed]
    detail: dict[str, Any] = {"parquet sha256": sha, "receipt sha256": rsha}
    if holds:
        return {"holds": True, "F3": False, "detail": detail}
    folder = t5ph_builds / f"seed{seed}" / "step"
    other = pd.read_parquet(folder / "uk_firms.parquet")
    other_receipt = json.loads((folder / "uk_firms.receipt.json").read_text())
    columns_equal = list(other.columns) == list(ref.columns) and all(
        other[c].equals(ref[c]) for c in ref.columns
    )
    a = {k: v for k, v in ref_receipt.items() if k != "output"}
    b = {k: v for k, v in other_receipt.items() if k != "output"}
    oa = {k: v for k, v in ref_receipt["output"].items() if k != "sha256"}
    ob = {k: v for k, v in other_receipt["output"].items() if k != "sha256"}
    receipts = a == b and oa == ob
    detail["F3: every column equal to T5-ph step's"] = bool(columns_equal)
    detail["F3: receipts differ only in output.sha256"] = bool(receipts)
    f3 = bool(columns_equal and receipts)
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
    """The catch-all: only the five listed columns may differ."""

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
    missing = sorted(c for c in known if c not in ref.columns)
    extra = [c for c in ref.columns if c not in known]
    if missing or extra:
        detail["column list"] = {"missing": missing, "not in section 9": extra}
    return {"holds": not detail, "detail": detail}


def locus_violations(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    rows: pd.DataFrame,
    s_receipt: dict,
    pay_distribution,
) -> dict[str, Any]:
    """Section 9's loci (P4)."""

    status = _status(ref)
    employees = ref["firm_employees"].to_numpy()
    u = np.isin(status, (5, 6))
    big = employees >= 10
    micro = micro_mask(ref)
    d = {c: _differing_rows(ref, step, c) for c in ref.columns}
    pay_ref = ref[PAYBILL].to_numpy(np.float64)
    pay_step = step[PAYBILL].to_numpy(np.float64)
    uncapped = t5._below_uncapped(ref, pay_distribution)
    candidates = rule_flag(ref) & ref[SD_FLAG].to_numpy(bool)
    sd_ref, sd_step = ref[SD_FLAG].to_numpy(bool), step[SD_FLAG].to_numpy(bool)
    allowed = {
        PAYBILL: micro,
        MEAN_PAY: d[PAYBILL],
        BELOW_PAY: micro & ((uncapped > pay_ref) | (uncapped > pay_step)),
        SD_FLAG: candidates & sd_ref & ~sd_step,
        CLAIMS: (
            ref[RULE_CLAIMS].to_numpy(bool)
            & (employees >= 1)
            & (employees <= UK_FIRM_T5B_MICRO_MAX_EMPLOYEES)
            & ~ref["firm_is_public_body"].to_numpy(bool)
            & ~sd_step
        ),
    }
    outside = {c: int((d[c] & ~allowed[c]).sum()) for c in LISTED_COLUMNS}
    any_diff = np.zeros(len(ref), dtype=bool)
    for c in ref.columns:
        any_diff |= d[c]
    stage0_changed = rows[PAYBILL].to_numpy(np.float64) != pay_ref
    try:
        validate_uk_firm_table(
            step,
            single_director_draw=single_director_draw_for_export(s_receipt.get(KEY)),
        )
        step_valid: Any = True
    except ValueError as error:
        step_valid = str(error)
    try:
        validate_uk_firm_table(ref)
        ref_valid: Any = True
    except ValueError as error:
        ref_valid = str(error)
    exact = {
        "no U row differs in any column": not bool(np.any(any_diff & u)),
        "no row with 10+ employees differs in any column": not bool(
            np.any(any_diff & big)
        ),
        "firm_paybill differs on exactly stage 0's changed rows": bool(
            np.array_equal(d[PAYBILL], stage0_changed)
        ),
        "firm_mean_pay differs on exactly firm_paybill's rows": bool(
            np.array_equal(d[MEAN_PAY], d[PAYBILL])
        ),
        "firm_mean_pay = firm_paybill / firm_employees (ref)": bool(
            np.array_equal(
                ref[MEAN_PAY].to_numpy(np.float64), t5._mean_pay(pay_ref, employees)
            )
        ),
        "firm_mean_pay = firm_paybill / firm_employees (step)": bool(
            np.array_equal(
                step[MEAN_PAY].to_numpy(np.float64), t5._mean_pay(pay_step, employees)
            )
        ),
        "single-director flag only true to false, on candidates": not bool(
            np.any(sd_step & ~sd_ref) or np.any(d[SD_FLAG] & ~candidates)
        ),
        "step validates with the receipt's draw record (A-S10)": step_valid is True,
        "ref validates with no record": ref_valid is True,
    }
    return {
        "holds": all(v == 0 for v in outside.values()) and all(exact.values()),
        "outside": outside,
        "exact": exact,
        "rows differing": {c: int(d[c].sum()) for c in LISTED_COLUMNS},
        "rows in locus": {c: int(allowed[c].sum()) for c in LISTED_COLUMNS},
    }


# --- P5-P8 ---------------------------------------------------------------------------


def p5(
    step: pd.DataFrame,
    s_receipt: dict,
    block: dict,
    lam: float,
    lam_star: float,
    arm_d: bool,
    expected_sha: tuple[str, str | None, str | None],
    rows: pd.DataFrame,
    tax_step: dict,
    t: dict,
) -> dict[str, Any]:
    detail: dict[str, Any] = {
        "expected.json sha256 equals the recorded": expected_sha[0] == expected_sha[1],
        "expected.json sha256 equals the notes copy": expected_sha[0]
        == expected_sha[2],
        "config.pay_spread_lambda equals the build's lambda": s_receipt.get(
            "config", {}
        ).get("pay_spread_lambda")
        == lam,
        "the build's lambda is lambda* (arm D: 0)": lam == (0.0 if arm_d else lam_star),
        "record lambda equals the build's lambda": s_receipt.get(KEY, {}).get("lambda")
        == lam,
    }
    if not rows["firm_id"].equals(step["firm_id"]):
        return {"holds": False, "detail": "per-row file ids differ from step"}
    for c in (PAYBILL, MEAN_PAY, BELOW_PAY):
        a, b = step[c].to_numpy(np.float64), rows[c].to_numpy(np.float64)
        detail[f"{c} equals stage 0 on every row (1e-12)"] = bool(
            np.all(np.abs(a - b) <= TIGHT * np.maximum(np.abs(b), 1.0))
        )
    for c in (SD_FLAG, CLAIMS):
        detail[f"{c} equals stage 0 on every row (exactly)"] = bool(
            np.array_equal(step[c].to_numpy(bool), rows[c].to_numpy(bool))
        )
    bad: list[str] = []
    _compare_records(_jsonable(s_receipt.get(KEY)), block["record"], KEY, bad)
    detail["record equals stage 0's"] = bad[:20] or True
    bad = []
    _compare_records(
        _jsonable(s_receipt.get(TAKEUP)), block["take-up record"], TAKEUP, bad, tol=TOL
    )
    detail["take-up record equals stage 0's"] = bad[:20] or True
    bad = t5._tax_tie(tax_step, block["tax totals"], TOL)
    detail["tax totals equal stage 0's (1e-9)"] = bad[:20] or True
    for name, line in t.items():
        if name != "passes" and block["T"][name]["passes"] != line["passes"]:
            detail[f"{name}: stage 0 and the build disagree"] = False
    return {"holds": all(v is True for v in detail.values()), "detail": detail}


def p6(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    record: dict,
    sources: dict,
    r_receipt: dict,
    s_receipt: dict,
) -> dict:
    w = _w(ref)
    micro = micro_mask(ref)
    groups = uk_firm_pay_by_size_groups(ref, sources["paybill"])
    pr, ps = ref[PAYBILL].to_numpy(np.float64), step[PAYBILL].to_numpy(np.float64)
    detail: dict[str, Any] = {}
    holds = True
    for g, entry in record.get("groups", {}).items():
        m = micro & (groups == g)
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
    band = t5.ashe_bands(ref)
    employees = ref["firm_employees"].to_numpy()
    for cut, mask in (("A", employees >= 1), ("B", t5.k_mask(ref))):
        for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS:
            m = mask & (band == b)
            a, c = math.fsum((w * pr)[m]), math.fsum((w * ps)[m])
            ok = _close(a, c, TIGHT)
            holds &= ok
            detail[f"cut {cut} band {b} paybill"] = {"ref": a, "step": c, "holds": ok}
        d_r = t5.cut_ratios(ref, sources["pay_by_size"], cut)["D"]
        d_s = t5.cut_ratios(step, sources["pay_by_size"], cut)["D"]
        ok = _close(d_r, d_s, TIGHT)
        holds &= ok
        detail[f"T5 D cut {cut}"] = {"ref": d_r, "step": d_s, "holds": ok}
    guard = "paybill_vs_bpe_employees_x_ashe_mean"
    g_r = float(r_receipt["uk_firm_headcount"][guard])
    g_s = float(s_receipt["uk_firm_headcount"][guard])
    ok = _close(g_r, g_s, TIGHT)
    detail["guard"] = {"ref": g_r, "step": g_s, "holds": ok}
    holds &= ok
    return {"holds": bool(holds), "detail": detail}


def p7(r_receipt: dict, s_receipt: dict, step: pd.DataFrame, lam: float) -> dict:
    """Section 9's receipt key lists (step against ref)."""

    bad: list[str] = []
    for key in sorted(set(r_receipt) | set(s_receipt)):
        if key in RECEIPT_MAY_DIFFER:
            continue
        if r_receipt.get(key) != s_receipt.get(key):
            bad.append(key)
    cr, cs = dict(r_receipt.get("config", {})), dict(s_receipt.get("config", {}))
    flag = cs.pop("pay_spread_lambda", None)
    if cr != cs or flag != lam or "pay_spread_lambda" in cr:
        bad.append("config")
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
        bad.append("output.weighted_paybill_gbp (relative above 1e-12)")
    hr, hs = r_receipt["uk_firm_headcount"], s_receipt["uk_firm_headcount"]
    for sub in sorted(set(hr) | set(hs)):
        if sub == "paybill_vs_bpe_employees_x_ashe_mean":
            if _rel(float(hs[sub]), float(hr[sub])) > TIGHT:
                bad.append(f"uk_firm_headcount.{sub} (relative above 1e-12)")
        elif hr.get(sub) != hs.get(sub):
            bad.append(f"uk_firm_headcount.{sub}")
    for key in ("uk_firm_paybill_in_frame", "uk_firm_paybill_anchor"):
        if key not in r_receipt and key not in s_receipt:
            continue
        rel = _numeric_rel(r_receipt.get(key), s_receipt.get(key))
        if rel is None or rel > TIGHT:
            bad.append(f"{key} (relative above 1e-12)")
    for path in _leaf_diffs(
        r_receipt.get("uk_firm_pay_distribution"),
        s_receipt.get("uk_firm_pay_distribution"),
    ):
        if path.strip("/").split("/") not in [[k] for k in PAY_DISTRIBUTION_MAY_DIFFER]:
            bad.append(f"uk_firm_pay_distribution{path}")
    er, es = r_receipt[EA_RECEIPT], s_receipt[EA_RECEIPT]
    for path in _leaf_diffs(er, es):
        if tuple(path.strip("/").split("/")) not in EA_MAY_DIFFER:
            bad.append(f"{EA_RECEIPT}{path}")
    w = _w(step)
    for column in (SD_FLAG, CLAIMS):
        summed = float(w[step[column].to_numpy(bool)].sum())
        if es["weighted_firms_where_true"].get(column) != summed:
            bad.append(f"{EA_RECEIPT}: the {column} sum is not the step table's")
    tr, ts = r_receipt[TAKEUP], s_receipt[TAKEUP]
    labels_r = [b["band"] for b in tr["bands"]]
    if labels_r != [b["band"] for b in ts["bands"]]:
        bad.append(f"{TAKEUP}/bands (labels)")
    for path in _leaf_diffs(tr, ts):
        parts = path.strip("/").split("/")
        ok = parts[0] in TAKEUP_MAY_DIFFER
        if parts[0] == "bands":
            ok = (
                len(parts) >= 3
                and parts[1].isdigit()
                and int(parts[1]) < len(labels_r)
                and labels_r[int(parts[1])] in TAKEUP_BAND_LABELS_MAY_DIFFER
                and parts[2] in TAKEUP_BAND_MAY_DIFFER
            )
        elif parts[0] == "rule_claimants_ineligible_weighted":
            ok = len(parts) >= 2 and parts[1] in TAKEUP_INELIGIBLE_MAY_DIFFER
        if not ok:
            bad.append(f"{TAKEUP}{path}")
    return {"holds": not bad, "detail": bad}


def p8(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    d_ref: dict,
    d_step: dict,
    s_ref: dict,
    s_step: dict,
    block: dict,
) -> dict[str, Any]:
    u = np.isin(_status(ref), (5, 6))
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
    detail["U paybill, NIC before and after EA, EA, levy identical (S9)"] = u_ok
    levy_ok = bool(
        np.array_equal(d_ref["apprenticeship_levy"], d_step["apprenticeship_levy"])
    )
    detail["levy identical on every row (S9)"] = levy_ok
    if set(d_ref) != set(d_step) or not set(DOUBLES_MAY_DIFFER) <= set(d_ref):
        detail["doubles outputs: same names"] = False
    moved = sorted(
        name
        for name in d_ref
        if name not in DOUBLES_MAY_DIFFER
        and not np.array_equal(d_ref[name], d_step.get(name))
    )
    detail[
        "CT, VAT, rates, surcharge and every other non-pay output identical"
    ] = not moved
    if moved:
        detail["doubles outputs that moved"] = moved
    outside = ~(micro_mask(ref) | rule_flag(ref))
    moved_outside = sorted(
        name
        for name in d_ref
        if not np.array_equal(d_ref[name][outside], d_step[name][outside])
    )
    detail[
        "every doubles output identical outside M and the candidates"
    ] = not moved_outside
    total = s_ref["all"]["nic before EA"]
    delta = s_step["all"]["nic before EA"] - total
    detail["delta NIC before EA equals stage 0's (1e-9 of the total)"] = abs(
        delta - block["delta NIC before EA"]
    ) <= TOL * abs(total)
    worst = 0.0
    for s, v in s_ref["nic before EA by section"].items():
        dsec = s_step["nic before EA by section"][s] - v
        worst = max(worst, abs(dsec - block["delta NIC before EA by section"][s]))
    detail["delta NIC before EA by section equals stage 0's (1e-9 of the total)"] = (
        worst <= TOL * abs(total)
    )
    d_after = s_step["all"]["nic"] - s_ref["all"]["nic"]
    d_ea = s_step["all"]["EA"] - s_ref["all"]["EA"]
    detail["delta NIC after EA = delta before - delta EA (1e-9 of the total)"] = abs(
        d_after - (delta - d_ea)
    ) <= TOL * abs(s_step["all"]["nic"])
    return {
        "holds": all(v for v in detail.values() if isinstance(v, bool)),
        "u_holds": u_ok,
        "levy_holds": levy_ok,
        "detail": detail,
    }


# --- P11 ------------------------------------------------------------------------------


def p11(builds: Path, out: dict) -> dict[str, Any]:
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
        ref_check = builds / f"seed{seed}" / "ref" / "check"
        entry: dict[str, Any] = {"doubles": doubles.get(seed)}
        if not step_check.exists() or "missing" in (doubles.get(seed) or {}):
            entry["missing"] = True
            per_seed[seed] = entry
            continue
        diff = t5._column_diff(step_check)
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
                T5PH_STEP_CHECK[int(seed)],
                strict=True,
            ):
                path = ref_check / name
                must[f"ref/check/{name} equals T5-ph step's"] = (
                    path.exists() and sha256_file(path) == pin
                )
            a = ref_check / "weight_diagnostics.json"
            b = step_check / "weight_diagnostics.json"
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
            if "apprenticeship_levy" in br and "apprenticeship_levy" in bs:
                must["apprenticeship_levy identical"] = _close(
                    float(br["apprenticeship_levy"]),
                    float(bs["apprenticeship_levy"]),
                    TIGHT,
                )
            else:
                entry["levy"] = "not in results.json: the parent checks it by hand"
            must["firm_paybill within 1e-6"] = (
                _rel(float(bs["firm_paybill"]), float(br["firm_paybill"])) <= 1e-6
            )
        else:
            must["ref/check present"] = False
        entry["must not move"] = must
        entry["compare.md kept"] = (step_check / "compare.md").exists()
        d = doubles[seed]
        entry["above 1e-6 (unexpected)"] = d.get("above_1e-6")
        entry["column diff by hand"] = diff is None
        entry["holds"] = (
            bool(d["holds"])
            and (diff is None or not entry["column diff"]["unlisted"])
            and all(must.values())
            and entry["compare.md kept"]
        )
        per_seed[seed] = entry
    return per_seed


# --- output ---------------------------------------------------------------------------


#: Every block that carries a T5b figure (dropped after a failed R or P).
FIGURE_BLOCKS = (
    "figures",
    "T",
    "ranges",
    "taxes",
    "records",
    "public Q artefacts",
    "coverage",
    "decomposition",
    "lambda*",
    "root-find",
    "memos",
    "curve table",
    "directions",
)


def strip_figures(out: dict) -> None:
    """After a failed R or P condition no figure is printed (OS73 item 5).

    Drops every figure block (lambda*, the grid, the memos and the
    decomposition included), resets the unexpected list to stage 0's sealed
    list, and withholds every float left in the P entries and the provenance.
    """

    for key in FIGURE_BLOCKS:
        out.pop(key, None)
    out["unexpected"] = list(out.get("stage 0 unexpected", []))
    for seed, entries in out.get("P", {}).items():
        out["P"][seed] = _withhold(entries)
    if "provenance" in out:
        out["provenance"] = _withhold(out["provenance"])


def render(out: dict) -> str:
    j = lambda v, n=4000: json.dumps(_jsonable(v), default=str)[:n]  # noqa: E731
    title = "# UK firm tier 2 step T5b: pay spread in micro employers"
    if out.get("arm D"):
        title += " (arm D: the single-director draw alone)"
    lines = [title, ""]
    lines += [
        f"- commit: {out.get('commit')}",
        f"- status: **{out.get('status')}**",
        f"- {BASE_LABEL}; {EA_LABEL}",
        "",
        "## Conditions",
        "",
        f"- R7: {out['R7']['holds']}",
    ]
    if not out["R7"]["holds"]:
        lines.append(f"  - {j(out['R7'])}")
    for stop in out.get("stops", []):
        lines.append(f"- stop: {stop}")
    for seed, p in out.get("P", {}).items():
        for name, v in p.items():
            lines.append(f"- seed {seed} {name}: {v['holds']}")
            if not v["holds"] or name in ("P1", "P5", "P8"):
                lines.append(f"  - {j(v.get('detail'))}")
    if "P11" in out:
        lines += ["", "## P11 (policyengine-uk check)", ""]
        lines.append(f"```\n{j(out['P11'], 8000)}\n```")
    if "T" not in out:
        lines += ["", "## Unexpected", ""]
        lines += [f"- {u}" for u in out.get("unexpected", [])] or ["- none"]
        return "\n".join(lines) + "\n"
    lines += ["", "## lambda* and the root-find (stage 0, sealed)", ""]
    lines.append(f"- lambda*: {j(out['lambda*'])}")
    rf = out["root-find"]
    lines.append(f"- grid: {j(rf.get('grid'))}")
    lines.append(f"- bracket {rf.get('bracket')}; path {j(rf.get('path'))}")
    lines += ["", "## Curve table (M7)", ""]
    for key, c in out["curve table"].items():
        lines.append(f"- {key}: {j(c)}")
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
    lines += ["", "## The record (read by key)", ""]
    for seed, rec in out["records"].items():
        lines.append(
            f"- seed {seed}: lambda {rec.get('lambda')}, spread {rec.get('spread')}, "
            f"m_rows {rec.get('m_rows')}, changed_rows {rec.get('changed_rows')}, "
            f"u_rows {rec.get('u_rows')}; m [{rec.get('m_min')}, {rec.get('m_max')}]; "
            f"factor [{rec.get('factor_min')}, {rec.get('factor_max')}]"
        )
        for g, e in rec.get("groups", {}).items():
            lines.append(f"  - groups.{g}: {j(e)}")
        lines.append(f"  - single_director: {j(rec.get(SD))}")
    lines += ["", "## Columns (section 9)", ""]
    for c in LISTED_COLUMNS:
        lines.append(f"- {c}: locus {LOCI[c]}")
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
    lines += ["", "## Directions (built against sealed)", ""]
    for seed, f in out["figures"].items():
        lines.append(f"- seed {seed}: {j(f['directions'])}")
    lines += ["", "## Tax totals (step against ref = T5-ph step)", ""]
    lines += ["| seed | total | ref | step | step / ref |", "|---|---|---|---|---|"]
    for seed, taxes in out["taxes"].items():
        for key, entry in taxes["step"]["totals"].items():
            r = taxes["ref"]["totals"][key]["value"]
            s = entry["value"]
            ratio = s / r if (r not in (None, 0) and s is not None) else None
            lines.append(f"| {seed} | {key} | {_f(r)} | {_f(s)} | {_f(ratio)} |")
    lines += ["", "## Decomposition (amendment A-D; report lines only)", ""]
    for seed, d in out["decomposition"].items():
        lines.append(f"- seed {seed}: {j(d)}")
    lines += ["", "## Memos (stage 0, sealed)", ""]
    for seed, m in out["memos"].items():
        lines.append(f"- seed {seed}: {j(m, 6000)}")
    lines += ["", "## Four-way split and top band (T4's renderers)", ""]
    for seed, extra in out.get("coverage", {}).items():
        lines.append(
            f"- seed {seed} four_way_split: {j(extra['four_way_split'], 3000)}"
        )
        lines.append(f"- seed {seed} public_split: {j(extra['public_split'], 3000)}")
    lines += ["", "## Public Q artefacts (OS77; no line reads them)", ""]
    for seed, a in out["public Q artefacts"].items():
        lines.append(f"- seed {seed}: {j(a)}")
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


def _write(out_dir: Path, out: dict, notes: Path | None = None) -> str:
    report = render(out)
    (out_dir / "pay_spread_report.md").write_text(report)
    results = json.dumps(_jsonable(out), indent=2, default=str) + "\n"
    (out_dir / "pay_spread_results.json").write_text(results)
    if notes is not None and notes.is_dir():
        stem = "tier2-T5b-armD" if out.get("arm D") else "tier2-T5b"
        (notes / f"{stem}-report.md").write_text(report)
        (notes / f"{stem}-results.json").write_text(results)
        if "provenance" in out:
            (notes / f"{stem}-provenance.json").write_text(
                json.dumps(_jsonable(out["provenance"]), indent=2, default=str) + "\n"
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
    arm_d = bool(args.arm_d)
    out: dict[str, Any] = {
        "commit": commit,
        "R7": r7(),
        "P": {},
        "stops": [],
        "arm D": arm_d,
    }
    progress(f"commit {commit}")
    if not out["R7"]["holds"]:
        out["status"] = "R7 fails"
        out["exit"] = 2
        print(_write(out_dir, out))
        return 2
    expected_path = args.expected or T5B_REPORT / "expected.json"
    if not expected_path.is_file():
        print(f"refused: no stage 0 expected.json at {expected_path}", file=sys.stderr)
        return 2
    expected_sha = sha256_file(expected_path)
    expected = json.loads(expected_path.read_text())
    notes_copy = args.notes / "tier2-T5b-expected.json" if args.notes else None
    notes_sha = (
        sha256_file(notes_copy)
        if notes_copy is not None and notes_copy.is_file()
        else None
    )
    if arm_d and not arm_d_permitted(expected):
        print(
            "refused: arm D is not permitted by stage 0's sealed outcome (section 12)",
            file=sys.stderr,
        )
        return 2
    lam_star = float(expected["lambda*"]["value"])
    lam = 0.0 if arm_d else lam_star
    block_key = ARM_D if arm_d else SEALED
    out["stage 0 unexpected"] = list(expected.get("unexpected", []))
    expected_meta = {"sha256": expected_sha, "time": expected["written"]}
    provenance_path = args.builds / "report" / "provenance.json"
    if args.report_only:
        if not provenance_path.exists():
            print("refused: no provenance.json", file=sys.stderr)
            return 2
        provenance = json.loads(provenance_path.read_text())
    else:
        made = make_builds(args.builds, args.seeds, commit, lam, expected_meta, arm_d)
        provenance = made["provenance"]
        out["stops"] += made["stops"]
    out["provenance"] = provenance
    recorded_sha = provenance.get("expected.json", {}).get("sha256")

    def stop(message: str) -> int:
        out["stops"].append(message)
        out["status"] = "T5b not run: an R or P condition fails or a stop fired"
        out["exit"] = 2
        strip_figures(out)
        print(_write(out_dir, out, args.notes))
        return 2

    if out["stops"]:
        return stop("build stops")
    try:
        sources = read_sources()
    except (FileNotFoundError, ValueError, StopError) as error:
        return stop(f"S2/S5: sources: {type(error).__name__}")
    if sha256_file(args.t5ph_results) != T5PH_RESULTS_SHA256:
        return stop(f"{args.t5ph_results} differs from its pin")
    t5ph = json.loads(args.t5ph_results.read_text())

    loaded: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        p: dict[str, Any] = {}
        out["P"][seed] = p
        try:
            ref, r_receipt, r_sha, r_rsha = t5.load(args.builds / f"seed{seed}" / "ref")
            step, s_receipt, s_sha, _ = t5.load(args.builds / f"seed{seed}" / "step")
        except FileNotFoundError:
            return stop(f"seed {seed}: missing build")
        for name, sha in (("ref", r_sha), ("step", s_sha)):
            known = provenance["builds"].get(f"{seed}/{name}", {}).get("sha256")
            if known != sha:
                return stop(f"seed {seed} {name}: sha256 not in provenance.json")
        p["P1"] = p1(seed, ref, r_receipt, r_sha, r_rsha, args.t5ph_builds)
        if not p["P1"]["holds"]:
            return stop(f"seed {seed}: S1 (P1)")
        p["P2"] = p2(ref, step, r_receipt, s_receipt)
        if not p["P2"]["holds"]:
            return stop(f"seed {seed}: S7 (P2)")
        p["P3"] = p3(ref, step)
        if not p["P3"]["holds"]:
            return stop(f"seed {seed}: S7 (P3)")
        rows_file = expected["per-row files"][block_key][str(seed)]
        rows_path = expected_path.parent / rows_file["file"]
        if sha256_file(rows_path) != rows_file["sha256"]:
            return stop(f"seed {seed}: S8 (stage 0 per-row file differs from its pin)")
        rows = pd.read_parquet(rows_path)
        lc = locus_violations(ref, step, rows, s_receipt, sources["pay_distribution"])
        p["P4"] = {
            "holds": lc["holds"],
            "detail": {
                "rows outside the locus": {k: v for k, v in lc["outside"].items() if v},
                "exact": lc["exact"],
            },
        }
        if not lc["holds"]:
            u_or_big = not (
                lc["exact"]["no U row differs in any column"]
                and lc["exact"]["no row with 10+ employees differs in any column"]
            )
            return stop(
                f"seed {seed}: "
                + ("S9 (a U or 10+ row differs)" if u_or_big else "S8 (P4)")
            )
        loaded[seed] = {
            "ref": ref,
            "step": step,
            "r_receipt": r_receipt,
            "s_receipt": s_receipt,
            "loci": lc,
            "rows": rows,
        }

    # Phase 1: every P condition for every seed, before any figure.
    for seed, run in loaded.items():
        p = out["P"][seed]
        ref, step = run["ref"], run["step"]
        r_receipt, s_receipt = run["r_receipt"], run["s_receipt"]
        if KEY not in s_receipt:
            return stop(f"seed {seed}: no record on step")
        block = expected["seeds"][str(seed)][block_key]
        d_ref, d_step = uk_firm_tax_doubles(ref), uk_firm_tax_doubles(step)
        s_ref, s_step = t5.splits(ref, d_ref), t5.splits(step, d_step)
        tax_ref, tax_step = t5._taxes(ref), t5._taxes(step)
        t = t_lines(tax_ref, tax_step, arm_d=arm_d)
        p["P5"] = p5(
            step,
            s_receipt,
            block,
            lam,
            lam_star,
            arm_d,
            (expected_sha, recorded_sha, notes_sha),
            run["rows"],
            tax_step,
            t,
        )
        p["P6"] = p6(ref, step, s_receipt[KEY], sources, r_receipt, s_receipt)
        p["P7"] = p7(r_receipt, s_receipt, step, lam)
        p8_out = p8(ref, step, d_ref, d_step, s_ref, s_step, block)
        p["P8"] = p8_out
        if not (p8_out["u_holds"] and p8_out["levy_holds"]):
            return stop(f"seed {seed}: S9 (U's figures or a row's levy changed)")
        p["P9"] = t5.p9(tax_ref, t5ph["taxes"][str(seed)]["step"])
        p["P10"] = p10(r_receipt)
        run.update(
            block=block,
            d_ref=d_ref,
            d_step=d_step,
            s_ref=s_ref,
            s_step=s_step,
            tax_ref=tax_ref,
            tax_step=tax_step,
            t=t,
        )

    all_hold = all(v["holds"] for p in out["P"].values() for v in p.values())
    if not all_hold:
        labels = {"P5": "S8", "P6": "S9", "P7": "S9", "P8": "S9"}
        for seed, p in out["P"].items():
            for name, v in p.items():
                if not v["holds"]:
                    out["stops"].append(
                        f"seed {seed}: {labels.get(name, 'not run')} ({name})"
                    )
        out["status"] = "T5b not run: an R or P condition fails or a stop fired"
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
    for key in ("taxes", "records", "figures", "T", "public Q artefacts", "coverage"):
        out[key] = {}
    out["ranges"] = []
    out["decomposition"], out["memos"] = {}, {}
    out["lambda*"] = expected["lambda*"]
    out["root-find"] = expected["root-find"]
    out["curve table"] = expected["M7 curve table"]
    for seed, run in loaded.items():
        ref, step, s_receipt = run["ref"], run["step"], run["s_receipt"]
        r_receipt, block = run["r_receipt"], run["block"]
        guard = "paybill_vs_bpe_employees_x_ashe_mean"
        f = figures(
            ref,
            step,
            s_receipt[KEY],
            r_receipt[TAKEUP],
            s_receipt[TAKEUP],
            run["tax_ref"],
            run["tax_step"],
            run["s_ref"],
            run["s_step"],
            run["d_ref"],
            run["d_step"],
            float(r_receipt["uk_firm_headcount"][guard]),
            float(s_receipt["uk_firm_headcount"][guard]),
        )
        rows_out = range_rows(seed, f, arm_d=arm_d)
        extras = f.pop("_extras")
        f.update(
            directions=extras["directions"],
            extras={k: v for k, v in extras.items() if k != "directions"},
            **{
                "rows differing": run["loci"]["rows differing"],
                "rows in locus": run["loci"]["rows in locus"],
            },
        )
        out["figures"][seed] = f
        out["T"][seed] = run["t"]
        out["ranges"] += rows_out
        out["records"][seed] = s_receipt[KEY]
        out["taxes"][seed] = {"ref": run["tax_ref"], "step": run["tax_step"]}
        out["public Q artefacts"][seed] = t5.public_q_artefacts(step, run["d_step"])
        sealed_seed = expected["seeds"][str(seed)]
        out["decomposition"][seed] = sealed_seed["decomposition"]
        out["memos"][seed] = {
            k: sealed_seed[k]
            for k in (
                "M2 (spread only)",
                "M4 (published-mean shape)",
                "M8 (HMRC's implied 1-9 mean)",
                "NIC kink on ref",
                "levy bound",
            )
        }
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
        out["unexpected"] += unexpected_items(seed, f, run["loci"], block, lam)
        out["unexpected"] += [
            f"seed {seed}: {r['figure']} = {_f(r['value'])} outside twice {r['range']}"
            for r in rows_out
            if r["outside_twice"]
        ]
    names = [n for n in next(iter(out["T"].values())) if n != "passes"]
    for line in names:
        values = {seed: t[line]["passes"] for seed, t in out["T"].items()}
        if len(set(values.values())) > 1:
            out["unexpected"].append(f"seeds disagree on {line}: {values}")
    result = outcome(out["T"], None if arm_d else lam_star)
    for item in t1_unexpected(out["T"], None if arm_d else lam_star):
        if item not in out["unexpected"]:
            out["unexpected"].append(item)
    out["outcome"] = result
    out["status"] = status_text(result, arm_d=arm_d, lam=lam_star)
    if set(args.seeds) != set(SEEDS):
        out["status"] += f" (seeds {sorted(args.seeds)}, not the pre-registered 42-44)"
    out["exit"] = 0 if result == "passes" else 3

    if args.peuk_check:
        out["P11"] = p11(args.builds, out)
        entries = out["P11"].values()
        for seed, e in out["P11"].items():
            if e.get("above 1e-6 (unexpected)"):
                out["unexpected"].append(
                    f"seed {seed}: policyengine-uk residual above 1e-6: "
                    f"{e['above 1e-6 (unexpected)']}"
                )
        name = "T5b arm D" if arm_d else "T5b"
        if any(e.get("missing") for e in entries):
            out["status"] = (
                f"{name} judged on the doubles; not verified by policyengine-uk on "
                f"step (F2); class T: {result}; {BASE_LABEL}"
            )
        elif not all(e["holds"] for e in entries):
            out["status"] = f"P11 fails ({name})"
            out["exit"] = 2
        elif result == "passes":
            by_hand = any(e["column diff by hand"] for e in entries)
            out["status"] = status_text(result, arm_d=arm_d, lam=lam_star).replace(
                ", P11 pending", ""
            ) + (" (P11 column diff by hand, parent)" if by_hand else "")
        else:
            out["status"] = f"{name} {result} (P11 holds); {BASE_LABEL}"

    print(_write(out_dir, out, args.notes))
    return out["exit"]


def unexpected_items(
    seed: int, f: dict, lc: dict, block: dict, lam: float
) -> list[str]:
    items = []
    must = [SD_FLAG] + ([PAYBILL, MEAN_PAY] if lam > 0 else [])
    for c in must:
        if lc["rows differing"][c] == 0:
            items.append(f"seed {seed}: listed column {c} did not change")
    for name, d in f["directions"].items():
        sealed = block["directions"][name]["sign"]
        if d["sign"] != sealed:
            items.append(f"seed {seed}: sealed direction reversed at build: {name}")
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--expect", action="store_true", help="stage 0 (section 7)")
    parser.add_argument("--t5ph-builds", type=Path, default=T5PH_BUILDS)
    parser.add_argument("--builds", type=Path)
    parser.add_argument("--t5ph-results", type=Path, default=T5PH_RESULTS)
    parser.add_argument("--notes", type=Path, default=NOTES)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--peuk-check", action="store_true")
    parser.add_argument(
        "--arm-d",
        action="store_true",
        help="arm D (section 12): the single-director draw alone, lambda 0",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        print("stop (error): bad arguments", file=sys.stderr)
        return 2
    if args.expect and args.out is None:
        args.out = T5B_REPORT
    if not args.expect and args.builds is None:
        print("stop (error): the build mode needs --builds", file=sys.stderr)
        return 2
    if args.expect and args.arm_d:
        print("stop (error): --arm-d is a build-mode flag", file=sys.stderr)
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
