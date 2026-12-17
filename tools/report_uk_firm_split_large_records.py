"""Tier 2 step H1 (split heavy large-firm records): stage 0, the builds and the check.

The sealed text is ``tier2-H1-split-large-records-preregistration.md``
(sha256 ``11c8c789...fc47d``), Fable 5.2's review of 17 Dec 2026 applied. The
base is T10p-3's ``step`` table, seeds 42-44, pinned by sha256 (P1). One tool
with three modes, in the house pattern of the new-tax steps (the N10-2 and
N1-2 stage 0 tools and build checkers). Nothing here is fitted; 250, 1.5,
floor(w + 0.5) and the id rule are fixed by the sealed text.

``--stage0`` (no build). On each seed's pinned T10p-3 ``step`` table it runs
the build's own rule (``firm_split_large_records.split_uk_firm_large_records``)
and checks the split table with ``validate_uk_firm_table``. It writes the
expected split table (``seed{n}.parquet``, for P4), ``expected.json`` and
``stage0.md`` to ``--out-dir`` and copies the two files to ``--notes`` as
``tier2-H1-expected.json`` and ``tier2-H1-stage0.md``. It reports, per seed:
the receipt record (national, by legal status and staff band), the section 6
figures against their expected ranges, records at 250+ by SIC section and by
SIC division before and after the split, beside BPE 2025 Table 6's private
sector businesses with 250 or more employees (``--bpe-workbook``, pinned by
sha256), the divisions with BPE 250+ businesses but no record at 250+, and the
exported table's size in bytes. Nothing is computed or printed by region. A
rule stop on a seed is written and sealed like a pass (outcome STOP). It
refuses, writing nothing: if ``--notes`` is not a folder (checked first); if a
stage 0 file is already in ``--out-dir`` or ``--notes``; if
``microcosm.build`` is not imported from this repository; on a working tree
that is not clean (untracked files count); on base rows or a workbook that
differ from their pins, or a receipt whose seed is not its folder's.

``--build`` (one build per run; it refuses an existing folder). At a clean
tree at the commit sealed in stage 0's ``expected.json`` (checked by its
sha256, ``--sealed-sha256``), one thinned build with T10p-3's own recipe
(``build`` and ``build_flags_off`` of
``tools/report_uk_firm_headcount_turnover_pairing.py``, captured, not copied):

- ``--variant h1 --seed {42,43,44}``: T10p-3's ``step`` recipe plus
  ``split_large_records`` into ``--builds-dir/seed{n}``;
- ``--variant off-h1 --seed 42``: T10p-3's ``step`` recipe, H1 off, into
  ``--builds-dir/p6/seed42-off-h1`` (P6: must equal T10p-3's ``step`` byte for
  byte);
- ``--variant off-both --seed 42``: T10p-3's flags-off recipe, H1 off, into
  ``--builds-dir/p6/seed42-off-both`` (P6: must equal T5-ph's ``step`` byte
  for byte).

Each build's commit, time and sha256 go to ``--builds-dir/provenance.json``.

``--check --stage microcosm|full``. Judges the builds against the sealed stage
0 and the pinned base: P1-P8 and L1-L3; with ``full``, also L4 (P11, the
policyengine-uk check at ``32c8e0a37``) from ``--peuk-dir`` (see
``check_peuk_meta`` and ``line_l4`` for what the runner must write). A failed
P condition or line is a stop for Fable, not a verdict. Writes
``tier2-H1-build-check-{stage}.md`` and ``.json`` to ``--out-dir``. Figures by
division or region are never printed: cell lines report only counts of cells
that miss and the largest relative miss.

Exit codes: 0 done (every judged condition and line holds); 2 a stop, a
refusal or a miss.

    python tools/report_uk_firm_split_large_records.py --stage0 \\
        --t10p3-builds <work>/builds/T10p3 --bpe-workbook <BPE xlsx> \\
        --out-dir <work>/builds/H1/stage0 --notes <prereg folder>
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime import firm_split_large_records as h1
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_split_large_records import (
    UK_FIRM_SPLIT_CLONE_WEIGHT_RANGE,
    UK_FIRM_SPLIT_FLAG,
    UK_FIRM_SPLIT_LABELS,
    UK_FIRM_SPLIT_MIN_EMPLOYEES,
    UK_FIRM_SPLIT_MIN_WEIGHT,
    UK_FIRM_SPLIT_PREREGISTRATION_SHA256,
    UK_FIRM_SPLIT_RECORD_KEY,
    UK_FIRM_SPLIT_STEP,
    UKFirmSplitStopError,
    split_uk_firm_large_records,
    uk_firm_split_parents,
)
from microcosm.build.uk_runtime.firm_table import (
    UK_FIRM_SPLIT_PARENT_COLUMN,
    validate_uk_firm_table,
)

REPOSITORY = Path(__file__).resolve().parents[1]
STEM = UK_FIRM_SPLIT_STEP
SEEDS = (42, 43, 44)
PARENT = UK_FIRM_SPLIT_PARENT_COLUMN
#: H1's base commit (the tip of ``uk-firm-headcount-turnover-pairing-3``).
BASE_COMMIT = "57bcef1cf"
RULE_FILE = (
    "packages/microcosm-build/src/microcosm/build/uk_runtime/"
    "firm_split_large_records.py"
)
TOOL_FILE = "tools/report_uk_firm_split_large_records.py"
#: Blobs fixed at stage 0 and checked again by the builds and the checker.
PINNED_BLOBS = (
    RULE_FILE,
    TOOL_FILE,
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_build.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_table.py",
    "tools/report_uk_firm_headcount_turnover_pairing.py",
)
#: The sealed file list (section 4); a change elsewhere is reported.
SEALED_FILES = frozenset(
    {
        RULE_FILE,
        TOOL_FILE,
        "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_build.py",
        "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_table.py",
        "packages/microcosm-build/tests/engine_free/uk/"
        "test_uk_firm_split_large_records.py",
        "packages/microcosm-build/tests/engine_free/uk/"
        "test_uk_firm_split_large_records_build.py",
        "tools/build_uk_firms.py",
        "changelog.d/1705-uk-firm-split-large-records.added.md",
    }
)
FIXTURE_PATHS = ("packages/microcosm-build/tests/fixtures",)

#: P1: T10p-3's ``step`` (parquet, receipt), the base.
BASE_PINS: Mapping[int, tuple[str, str]] = {
    42: (
        "4298e2419223b929b93f71d833ae500943127f0cb2479693eb613719e413b582",
        "6a7bf91badc96ce60ca38188ab549ceede6324cfdfb4e637ff5eb6235bdb410f",
    ),
    43: (
        "cbacc02d66fef9d3d65ada3adfc33a0f849c54c41fcc10aa5a21b394dede7dbb",
        "a7b89427ea41d1d0ed3036422cf585a40821019c553f9636f4ab954f45b5bc38",
    ),
    44: (
        "f5ba10096397e99bce055302cbdf58c9d98e8332d0c7461da8cf4c393db275be",
        "a8aed2d54ea902ea90fdae6a06223c92e58e12172c02b73c568fa76869fefd89",
    ),
}
#: P6: T5-ph's ``step``, seed 42 (``REF_PINS[42]`` of T10p-3's tool).
T5PH_PINS_42 = (
    "4f0f3f1b38f4efa6229e8f5a0926c560a89920eafe4c994399d48e2e4474b0a9",
    "f9f837f91e006e8a0b32fce8c015952f01fcccff2cfbfe615b9d5f65de3147d9",
)
P6_SEED = 42
#: BPE 2025 detailed tables (DBT), read locally for Table 6; never fetched.
BPE_WORKBOOK_SHA256 = "223790dfd61d41d5866b747f2ea24535cef0db754ee261ae9a2d88bba9f478d7"
BPE_TABLE = "Table 6"
BPE_LARGE_ROWS = ("250 to 499", "500 or more")

EXPECTED = "expected.json"
NOTE = "stage0.md"
NOTES_EXPECTED = f"{STEM}-expected.json"
NOTES_NOTE = f"{STEM}-stage0.md"
NOTES_BLOCKING = (NOTES_EXPECTED, NOTES_NOTE, f"{STEM}-stage0-expected.json")

#: The seal record's lines that begin "Exposure", then its queue line, word for
#: word (``tier2-H1-seal-record.md`` lines 13, 16, 17, 18, 14; Fable 5.2,
#: ``tier2-H1-queue-fable-ruling.md`` section 9), carried in every output.
SEAL_EXPOSURE = (
    "Exposure (Fable 5.2's review, `tier2-H1-fable-review.md`). At the review "
    "Fable read the six saved `step` tables (T10p-3 and T5-ph, seeds 42 to 44) "
    "nationally, by staff band and by legal status only: the parent and clone "
    "counts, the largest weights at 250+, the records at 250+ after the split, "
    "the Kish ratio, and the 2 / 1 / 1 records on which `firm_employees` and "
    "`ons_employment` differ at 250. Nothing was computed or printed by SIC "
    "division or by region, and no tax or value figure. All of it is listed in "
    "section 2 of the sealed text. The stage 0 of N8, N3a and N3b had not run."
)
SEAL_EXPOSURE_N3A = (
    "Exposure from N3a's stage 0 and its ruling (17 Dec 2026; Fable 5.2, "
    "`tier2-N3a-stage0-fable-ruling.md`). N3a's sealed stage 0 note prints, on "
    "the T5-ph `step` rows (T10p-3's rows and weights), seeds 42 to 44, for "
    "England and Northern Ireland, every legal status but 2: rows and weight "
    "by region and legal status, and N3a's drawn rows by price band and "
    "region. At the ruling the reviewer printed, for N3a's drawn rows only: "
    "records of 250 or more staff (T5-ph headcounts) are 0 or 1 of the 54 to "
    "78 rows of N3a's top band, and carry 0.5% to 2% of its purchase tax and "
    "36% to 44% of its rent tax; top-band weights run from 0.8 to 133. Nothing "
    "was printed by SIC division, and no T10p-3 table was read. No parent, "
    "clone or line of this step was worked out. N3a's fail counts as N3a's "
    "stop for this step's build gate; N3a-2 does not hold this step's stage 0 "
    "or builds (if both are ready for the build slot, N3a-2 goes first). The "
    "sealed text is unchanged. From this point no change to this step's rule "
    "or stops is blind to it; any re-seal must say so."
)
SEAL_EXPOSURE_N8 = (
    "Exposure from a new-tax step (17 Dec 2026; Fable 5.2, "
    "`tier2-N8-stage0-fable-review.md`). N8's sealed stage 0 note prints, on "
    "the T5-ph `step` rows (the same rows and weights as T10p-3; headcount "
    "differs), seeds 42 to 44, every row in frame or out: rows and weight by "
    "SIC division × `firm_employees` band, the 250 to 999 and 1,000+ bands "
    "included, and which division × band cells hold no record (28 to 43 cells "
    "per seed across electricity and gas, mostly 1,000+). At the review the "
    "reviewer also saw that N8's CCA flag, about 300 rows per seed of weight "
    "up to 34 to 40, moves N8's gas levy by 3.5% between seeds because a few "
    "heavy rows hold most of some divisions' gas; and the flagged rows by band "
    "(17 to 27 of 1,000 or more staff, 120 to 144 of 250 to 999). This bears "
    "on what H1 splits: records of 250 or more staff. No turnover, paybill or "
    "tax of any row was read, and nothing of H1 was worked out. N8 is not "
    "re-run on an H1 base (`tier2-H1-queue-fable-ruling.md`). The sealed text "
    "is unchanged. From this point no change to this step's thresholds, pools "
    "or stops is blind to it; any re-seal must say so."
)
SEAL_EXPOSURE_N3B = (
    "Exposure from a new-tax step (17 Dec 2026; Fable 5.2, "
    "`tier2-N3b-stage0-fable-review.md`). N3b's sealed stage 0 note prints, "
    "for Scotland only, on the T5-ph `step` rows (the same rows and weights as "
    "T10p-3; headcount differs), seeds 42 to 44, in frame, every legal status "
    "but 2: rows and weight by legal status, N3b's drawn rows per vigintile, "
    "and its tax by staff band on `ons_employment` (250 or more staff: £27.2m "
    "/ £18.1m / £20.2m of £215.1m). At the review the reviewer printed, for "
    "Scotland's rows only: weights run from 0.34 to 174 / 188 / 199; the 76 / "
    "64 / 79 drawn records of 250 or more staff carry 12.6% / 8.4% / 9.4% of "
    "N3b's tax; N3b's top lease group (35 to 38 rows) has a median headcount "
    "of 932 / 560 / 634 and a largest of 125,783 / 6,770 / 173,131; one "
    "record, a purchase of weight 54 / 27 / 105, carries 11% / 17% / 24% of "
    "all of N3b's tax, and its staff were not looked at. Nothing was printed "
    "by SIC division, no T10p-3 table was read, and no parent, clone or line "
    "of this step was worked out. N3b is not re-run on an H1 base "
    "(`tier2-H1-queue-fable-ruling.md`). The sealed text is unchanged. From "
    "this point no change to this step's thresholds, pools or stops is blind "
    "to it; any re-seal must say so."
)
SEAL_QUEUE = (
    "Queue (Fable 5.2, `tier2-H1-queue-fable-ruling.md`, sections 1 and 4). No "
    "H1 code before this seal. H1's stage 0 runs only after the stage 0 of N8, "
    "N3a and N3b is sealed. H1's builds and P11 run only after N1-2, N8, N3a "
    "and N3b are each at a P11 result or a stop, and after BR1. No report says "
    'H1 "fixes" the new-tax stops.'
)
SEAL_LINES = (
    SEAL_EXPOSURE,
    SEAL_EXPOSURE_N3A,
    SEAL_EXPOSURE_N8,
    SEAL_EXPOSURE_N3B,
    SEAL_QUEUE,
)

#: Section 6: expected ranges on T10p-3 (report only; a figure outside is
#: reported as unexpected, not a fail).
EXPECTED_RANGES: Mapping[str, tuple[float | None, float | None]] = {
    "parents": (1185, 1275),
    "records added": (10759, 11022),
    "largest weight at 250+, after": (None, UK_FIRM_SPLIT_MIN_WEIGHT),
    "largest clone weight": (None, UK_FIRM_SPLIT_CLONE_WEIGHT_RANGE[1]),
    "Kish effective size, whole table, after / before": (1.0, None),
    "in-frame records at 250+, after": (12200, 12377),
}
#: Section 6's "about" figures, printed beside the ranges.
EXPECTED_ABOUT = {
    "largest weight at 250+, after": "about 1.48-1.50, on a record left unsplit",
    "largest clone weight": "about 1.24-1.25",
    "Kish effective size, whole table, after / before": (
        "about 1.006-1.007; it rises because of the copies, which are not new "
        "information; the pre-split figure stays the measure"
    ),
}

# --- lines (section 5; fixed before any build) ----------------------------------------

L1_RELATIVE = 1e-9
L1_ZERO_ABSOLUTE = 1e-6
L2_PARENT_RELATIVE = 1e-12
P4_WEIGHT_RELATIVE = 1e-12
P8_WEIGHTED_FIRMS_RELATIVE = 1e-9
L4_TOTAL_RELATIVE = 1e-9
L4_PEUK_TOTAL_SHARE = 1e-6
#: L1 and L2's cells.
CELL_COLUMNS = (
    "firm_sic_division",
    "firm_employee_size_band",
    "ons_legal_status",
    "firm_region",
)
#: L1 leaves these out: ids are new on clones, a weight times a weight falls.
L1_LEFT_OUT = ("firm_id", PARENT, "firm_weight", "base_weight")
#: L2: the receipt's solve records, equal to the base's exactly.
SOLVE_RECORDS = ("target_diagnostics", "calibration", "validation")
#: P8: the receipt records that may change.
RECEIPT_MAY_CHANGE = (UK_FIRM_SPLIT_RECORD_KEY, "config", "output")

#: L4: policyengine-uk commit of T10p-3's P11, both sides evaluated there.
PEUK_COMMIT = "32c8e0a37"
PEUK_COMMIT_FULL = "32c8e0a37219b6818521a1b1e7b50c5b0ca8d952"
#: Every Firm variable with a formula or an ``adds``/``subtracts`` list at
#: ``32c8e0a37`` (``policyengine_uk/variables``), read from the source with
#: ``ast`` before any build, not run: the outputs L4 compares per record.
FIRM_OUTPUTS = (
    "apprenticeship_levy",
    "bank_surcharge",
    "corporation_tax",
    "corporation_tax_before_credits",
    "digital_services_tax",
    "employment_allowance",
    "employment_allowance_eligible",
    "energy_profits_levy",
    "firm_aia_main_pool_new",
    "firm_aia_main_pool_used",
    "firm_aia_special_rate_new",
    "firm_aia_special_rate_used",
    "firm_annual_investment_allowance",
    "firm_annual_investment_allowance_limit",
    "firm_augmented_profits",
    "firm_auto_enrolment_employer_contribution",
    "firm_auto_enrolment_qualifying_earnings",
    "firm_business_rates",
    "firm_business_rates_multiplier",
    "firm_business_rates_reliefs",
    "firm_capital_allowances",
    "firm_charitable_rate_relief",
    "firm_claims_rd_sme_relief",
    "firm_class_1_earnings_above_secondary_threshold",
    "firm_class_1a_ni",
    "firm_class_1b_ni",
    "firm_corporation_tax_lower_limit",
    "firm_corporation_tax_upper_limit",
    "firm_employer_ni",
    "firm_employer_ni_before_allowance",
    "firm_empty_property_rates_exemption",
    "firm_flat_rate_percentage",
    "firm_flat_rate_scheme_eligible",
    "firm_flat_rate_sector_percentage",
    "firm_flat_rate_turnover",
    "firm_full_expensing_allowance",
    "firm_full_expensing_balancing_charge",
    "firm_gross_business_rates",
    "firm_group_relief",
    "firm_group_relief_for_carried_forward_losses",
    "firm_is_rd_intensive",
    "firm_liable_to_corporation_tax",
    "firm_losses_used",
    "firm_main_pool_balance",
    "firm_main_pool_balancing_charge",
    "firm_main_pool_carried_forward",
    "firm_main_pool_new_expenditure_after_full_expensing",
    "firm_main_pool_writing_down_allowance",
    "firm_main_rate_first_year_allowance",
    "firm_marginal_relief",
    "firm_minimum_wage_cost",
    "firm_off_payroll_employer_ni",
    "firm_off_payroll_levy_earnings",
    "firm_only_tax",
    "firm_output_vat",
    "firm_partial_exemption_recovery_share",
    "firm_patent_box_applicable_rate",
    "firm_patent_box_deduction",
    "firm_paybill_after_minimum_wage",
    "firm_plastic_packaging_tonnes_total",
    "firm_prior_year_secondary_class_1_liabilities",
    "firm_profits_before_losses",
    "firm_profits_before_patent_box",
    "firm_pubs_and_live_music_venues_rate_relief",
    "firm_rates_in_england",
    "firm_rates_in_northern_ireland",
    "firm_rd_additional_deduction",
    "firm_rd_expenditure_credit",
    "firm_rd_intensity",
    "firm_rd_payable_credit",
    "firm_rd_surrenderable_loss",
    "firm_rdec_excess_payable",
    "firm_recoverable_input_vat",
    "firm_retail_hospitality_leisure_rate_relief",
    "firm_sdil_annual_production_litres",
    "firm_small_business_rate_relief",
    "firm_special_rate_first_year_allowance",
    "firm_special_rate_first_year_allowance_available",
    "firm_special_rate_pool_balance",
    "firm_special_rate_pool_carried_forward",
    "firm_special_rate_pool_writing_down_allowance",
    "firm_structures_and_buildings_allowance",
    "firm_tax",
    "firm_taxable_profit",
    "firm_termination_award_class_1a_ni",
    "firm_vat",
    "firm_vat_flat_rate_liability",
    "firm_vat_liability_if_registered",
    "firm_vat_normal_liability",
    "firm_vat_registered",
    "firm_vat_taxable_turnover",
    "plastic_packaging_tax",
    "residential_property_developer_tax",
    "soft_drinks_industry_levy",
)
#: What ``meta.json`` records per side; the agreed fields must be equal.
META_FIELDS = ("policyengine_uk_commit", "peuk_tree", "period", "table_sha256")
#: ``session``: one id per runner process (both sides run in it); the sealed
#: L4 asks for the base run "in the same session and environment".
ENVIRONMENT_FIELDS = ("python", "numpy", "policyengine_core", "interpreter", "session")
AGREED_FIELDS = ("policyengine_uk_commit", "peuk_tree", "period", *ENVIRONMENT_FIELDS)


class StopError(RuntimeError):
    """A refusal or a stop: nothing is judged."""


# --- code state -------------------------------------------------------------------------


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def code_state() -> dict[str, Any]:
    """The commit, the pinned blobs, the files changed since the base commit,
    and whether the tree is clean (untracked files count)."""

    status = _git("status", "--porcelain", "--untracked-files=all")
    changed = sorted(_git("diff", "--name-only", BASE_COMMIT, "HEAD").split())
    return {
        "commit": _git("rev-parse", "HEAD"),
        "blobs": {path: _git("rev-parse", f"HEAD:{path}") for path in PINNED_BLOBS},
        "clean": status == "",
        "changed or untracked paths": len(status.splitlines()),
        "files changed since base": changed,
    }


def imported_here() -> bool:
    """The rule, the build and the table contract are imported from this
    worktree (not, say, the main checkout through the venv)."""

    from microcosm.build.uk_runtime import firm_build, firm_table

    return all(
        Path(module.__file__).resolve().is_relative_to(REPOSITORY)
        for module in (h1, firm_build, firm_table)
    )


def p7_code(state: dict[str, Any]) -> dict[str, Any]:
    """P7 (judged): no fixture changes. The sealed file list (report only)."""

    changed = state["files changed since base"]
    fixtures = [p for p in changed if p.startswith(FIXTURE_PATHS)]
    return {
        "holds": not fixtures,
        "fixture_files_changed": fixtures,
        "report_only_files_outside_the_sealed_list": sorted(
            set(changed) - SEALED_FILES
        ),
    }


# --- loading ----------------------------------------------------------------------------


def load_pinned(
    folder: Path, seed: int, pins: tuple[str, str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    parquet = folder / "uk_firms.parquet"
    receipt_path = folder / "uk_firms.receipt.json"
    if not parquet.is_file() or not receipt_path.is_file():
        raise StopError(f"{folder} has no table and receipt.")
    if (sha256_file(parquet), sha256_file(receipt_path)) != tuple(pins):
        raise StopError(f"{folder} differs from its pins.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if int(receipt["seed"]) != int(seed):
        raise StopError(f"{folder} was built with seed {receipt['seed']}, not {seed}.")
    return pd.read_parquet(parquet), receipt


def load_base(
    t10p3_builds: Path, seed: int, pins: Mapping[int, tuple[str, str]] = BASE_PINS
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """P1: the pinned T10p-3 ``step`` table and receipt of the seed."""

    return load_pinned(t10p3_builds / f"seed{seed}" / "step", seed, pins[seed])


def read_bpe_table6(path: Path, sha256: str = BPE_WORKBOOK_SHA256) -> dict[int, Any]:
    """BPE 2025 Table 6: private sector businesses with 250 or more employees
    per SIC division ("250 to 499" plus "500 or more"; None if either cell is
    not a number). Refuses a workbook that is not the pinned one."""

    if not path.is_file() or sha256_file(path) != sha256:
        raise StopError(f"{path} is not the pinned BPE 2025 workbook.")
    import openpyxl

    sheet = openpyxl.load_workbook(path, read_only=True, data_only=True)[BPE_TABLE]
    out: dict[int, Any] = {}
    division: int | None = None
    parts: dict[int, list[Any]] = {}
    for row in sheet.iter_rows(values_only=True):
        label = row[0] if row else None
        if not isinstance(label, str):
            continue
        # A division label is "NN Name"; size bands such as "10 to 19" are not.
        match = re.match(r"^(\d{2}) (?!to\b)[A-Za-z]", label)
        if match:
            division = int(match.group(1))
            parts[division] = []
        elif division is not None and label.strip() in BPE_LARGE_ROWS:
            parts[division].append(row[1])
    for division, values in parts.items():
        numbers = [v for v in values if isinstance(v, int | float)]
        out[division] = (
            int(sum(numbers))
            if len(values) == len(BPE_LARGE_ROWS) and len(numbers) == len(values)
            else None
        )
    if not out:
        raise StopError("BPE Table 6 has no division block.")
    return out


# --- stage 0 ----------------------------------------------------------------------------


def _large(table: pd.DataFrame) -> np.ndarray:
    return table["in_frame"].to_numpy(bool) & (
        table["firm_employees"].to_numpy(np.int64) >= UK_FIRM_SPLIT_MIN_EMPLOYEES
    )


def _counts(table: pd.DataFrame, column: str) -> dict[str, int]:
    keys = table[column].to_numpy()[_large(table)]
    values, counts = np.unique(keys.astype(str), return_counts=True)
    return {str(v): int(c) for v, c in zip(values, counts, strict=True)}


def section6_figures(
    base: pd.DataFrame, split: pd.DataFrame, record: dict[str, Any]
) -> dict[str, Any]:
    whole = record["kish_effective_size"]["whole_table"]
    return {
        "parents": record["parents"],
        "records added": record["records_added"],
        "largest weight at 250+, after": record["largest_weight_250_plus"]["after"],
        "largest clone weight": (
            record["clone_weight_range"][1] if record["clone_weight_range"] else None
        ),
        "Kish effective size, whole table, after / before": (
            whole["after"] / whole["before"] if whole["before"] else None
        ),
        "in-frame records at 250+, after": record["in_frame_records_250_plus"]["after"],
    }


def unexpected(figures: Mapping[str, Any]) -> list[str]:
    out = []
    for name, (low, high) in EXPECTED_RANGES.items():
        value = figures.get(name)
        if value is None:
            out.append(name)
        elif (low is not None and value < low) or (high is not None and value > high):
            out.append(name)
    return out


def divisions_report(
    base: pd.DataFrame, split: pd.DataFrame, bpe: Mapping[int, Any] | None
) -> dict[str, Any]:
    """Records at 250+ by division, before and after, beside BPE Table 6; and
    the divisions with BPE 250+ businesses but no record at 250+."""

    before = _counts(base, "firm_sic_division")
    after = _counts(split, "firm_sic_division")
    divisions = sorted({int(d) for d in (*before, *after, *(bpe or {}))})
    rows = [
        {
            "division": d,
            "records_250_plus_before": before.get(str(d), 0),
            "records_250_plus_after": after.get(str(d), 0),
            "bpe_businesses_250_plus": None if bpe is None else bpe.get(d),
        }
        for d in divisions
    ]

    def empty(side: str) -> list[int] | None:
        if bpe is None:
            return None
        return [
            r["division"]
            for r in rows
            if (r["bpe_businesses_250_plus"] or 0) > 0 and r[side] == 0
        ]

    return {
        "by_division": rows,
        "bpe_250_plus_but_no_record_before": empty("records_250_plus_before"),
        "bpe_250_plus_but_no_record_after": empty("records_250_plus_after"),
        "unchanged_by_h1": empty("records_250_plus_before")
        == empty("records_250_plus_after"),
    }


def stage0_seed(
    base: pd.DataFrame,
    seed: int,
    out_dir: Path,
    bpe: Mapping[int, Any] | None,
    validate: Callable[[pd.DataFrame], None] = validate_uk_firm_table,
) -> dict[str, Any]:
    """Section 6 on one seed; a rule stop is returned under ``stop``."""

    try:
        split, record = split_uk_firm_large_records(base)
        validate(split)
    except (UKFirmSplitStopError, ValueError) as stop:
        return {"stop": f"seed {seed}: {stop}"}
    path = out_dir / f"seed{seed}.parquet"
    split.to_parquet(path, index=False, engine="pyarrow")
    figures = section6_figures(base, split, record)
    return {
        "rows_sha256": sha256_file(path),
        "rows": len(split),
        "record": record,
        "figures": figures,
        "unexpected (report only)": unexpected(figures),
        "records at 250+ by section": {
            "before": _counts(base, "firm_sic_section"),
            "after": _counts(split, "firm_sic_section"),
        },
        "divisions": divisions_report(base, split, bpe),
        "exported table bytes": path.stat().st_size,
    }


def run_stage0(
    t10p3_builds: Path,
    out_dir: Path,
    notes: Path,
    bpe_workbook: Path | None,
    *,
    pins: Mapping[int, tuple[str, str]] = BASE_PINS,
    require_clean: bool = True,
    bpe_sha256: str = BPE_WORKBOOK_SHA256,
    validate: Callable[[pd.DataFrame], None] = validate_uk_firm_table,
    state: dict[str, Any] | None = None,
) -> int:
    """Stage 0 on every seed, written once. Refusals raise ``StopError``
    before anything is written; a seed's rule stop is written and sealed."""

    if not notes.is_dir():
        raise StopError(f"{notes} is not a folder.")
    sealed_here = [EXPECTED, NOTE, *(f"seed{s}.parquet" for s in SEEDS)]
    if any((out_dir / name).exists() for name in sealed_here) or any(
        (notes / name).exists() for name in NOTES_BLOCKING
    ):
        raise StopError("stage 0 is already sealed.")
    if not imported_here():
        raise StopError("microcosm.build is not imported from this repository.")
    state = code_state() if state is None else state
    if require_clean and not state["clean"]:
        raise StopError("the working tree is not clean.")
    bpe = None if bpe_workbook is None else read_bpe_table6(bpe_workbook, bpe_sha256)
    bases = {seed: load_base(t10p3_builds, seed, pins)[0] for seed in SEEDS}
    out_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "step": STEM,
        "preregistration sha256": UK_FIRM_SPLIT_PREREGISTRATION_SHA256,
        "labels": list(UK_FIRM_SPLIT_LABELS),
        "seal record lines": list(SEAL_LINES),
        "commit": state["commit"],
        "blobs": state["blobs"],
        "clean": state["clean"],
        "time": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference": {
            str(seed): {"parquet": pins[seed][0], "receipt": pins[seed][1]}
            for seed in SEEDS
        },
        "bpe workbook sha256": None if bpe is None else bpe_sha256,
        "expected ranges (report only)": {
            k: list(v) for k, v in EXPECTED_RANGES.items()
        },
        "seeds": {
            str(seed): stage0_seed(bases[seed], seed, out_dir, bpe, validate)
            for seed in SEEDS
        },
    }
    stops = {s: v["stop"] for s, v in out["seeds"].items() if "stop" in v}
    out["outcome"] = (
        {"stage 0": "STOP", "stops": stops} if stops else {"stage 0": "passes"}
    )
    path = out_dir / EXPECTED
    path.write_text(
        json.dumps(out, indent=1, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    digest = sha256_file(path)
    report = render_stage0(out, digest)
    (out_dir / NOTE).write_text(report, encoding="utf-8")
    shutil.copyfile(path, notes / NOTES_EXPECTED)
    shutil.copyfile(out_dir / NOTE, notes / NOTES_NOTE)
    print(f"expected.json sha256 {digest}")
    print(f"outcome: {out['outcome']}")
    return 2 if stops else 0


def _number(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.6g}"
    return str(value)


def render_stage0(out: dict[str, Any], digest: str) -> str:
    seeds = out["seeds"]
    lines = [
        f"# {STEM}, stage 0: split heavy 250+ records (no build)",
        "",
        f"Commit `{out['commit']}` (clean: {out['clean']}); {out['time']}; "
        f"pre-registration sha256 `{out['preregistration sha256']}`.",
        f"`expected.json` sha256 `{digest}`.",
        "",
        *[f"- {label}" for label in out["labels"]],
        "",
        "## Seal record",
        "",
        *[line for note in out["seal record lines"] for line in (f"- {note}", "")],
        "## Outcome",
        "",
        *[f"- {k}: {v}" for k, v in out["outcome"].items()],
        "",
        "## Section 6 figures (report only; expected ranges on T10p-3)",
        "",
        f"| Figure | expected | {' | '.join(seeds)} |",
        "|---|---|" + "---|" * len(seeds),
    ]
    for name, (low, high) in EXPECTED_RANGES.items():
        expected = f"{_number(low)} to {_number(high)}"
        if name in EXPECTED_ABOUT:
            expected += f" ({EXPECTED_ABOUT[name]})"
        cells = [_number(s.get("figures", {}).get(name)) for s in seeds.values()]
        lines.append(f"| {name} | {expected} | {' | '.join(cells)} |")
    lines.append(
        "| unexpected | | "
        + " | ".join(str(s.get("unexpected (report only)", "")) for s in seeds.values())
        + " |"
    )
    lines.append(
        f"| stop | | {' | '.join(s.get('stop', '') for s in seeds.values())} |"
    )
    for seed, s in seeds.items():
        if "stop" in s:
            continue
        record = s["record"]
        lines += [
            "",
            f"## Seed {seed}",
            "",
            f"- rows {s['rows']}; expected table sha256 `{s['rows_sha256']}`; "
            f"exported table bytes {s['exported table bytes']}",
            f"- parents {record['parents']}, clones {record['clones']}, records "
            f"added {record['records_added']}; clone weights "
            f"{record['clone_weight_range']}",
            f"- largest weight at 250+: {record['largest_weight_250_plus']}",
            f"- Kish effective size: {record['kish_effective_size']}",
            "",
            "| ONS legal status | staff band | parents | clones | records added |",
            "|---|---|---|---|---|",
            *[
                f"| {c['ons_legal_status']} | {c['firm_employee_size_band']} | "
                f"{c['parents']} | {c['clones']} | {c['records_added']} |"
                for c in record["by_legal_status_and_size_band"]
            ],
            "",
            "Records at 250+ by SIC section (before -> after): "
            + ", ".join(
                f"{k} {v} -> {s['records at 250+ by section']['after'].get(k, 0)}"
                for k, v in s["records at 250+ by section"]["before"].items()
            ),
            "",
            "| SIC division | records 250+ before | after | BPE businesses 250+ |",
            "|---|---|---|---|",
            *[
                f"| {r['division']:02d} | {r['records_250_plus_before']} | "
                f"{r['records_250_plus_after']} | "
                f"{_number(r['bpe_businesses_250_plus'])} |"
                for r in s["divisions"]["by_division"]
            ],
            "",
            "Divisions with BPE 250+ businesses but no record at 250+: before "
            f"{s['divisions']['bpe_250_plus_but_no_record_before']}, after "
            f"{s['divisions']['bpe_250_plus_but_no_record_after']} (unchanged: "
            f"{s['divisions']['unchanged_by_h1']}).",
        ]
    lines += [
        "",
        "## Base pins (T10p-3 step, P1)",
        "",
        *[
            f"- seed {seed}: parquet `{pin['parquet']}`, receipt `{pin['receipt']}`"
            for seed, pin in out["reference"].items()
        ],
    ]
    return "\n".join(lines) + "\n"


# --- the sealed stage 0 -----------------------------------------------------------------


def load_sealed(stage0_dir: Path, sealed_sha256: str) -> dict[str, Any]:
    """The sealed stage 0; refuses another file, a STOP or another step's."""

    path = stage0_dir / EXPECTED
    if not path.is_file() or sha256_file(path) != sealed_sha256:
        raise StopError("expected.json differs from its sealed sha256.")
    expected = json.loads(path.read_text(encoding="utf-8"))
    if expected.get("outcome") != {"stage 0": "passes"}:
        raise StopError("expected.json is a STOP; nothing is built or judged.")
    if expected.get("step") != STEM:
        raise StopError(f"expected.json is not {STEM}'s.")
    if expected.get("preregistration sha256") != UK_FIRM_SPLIT_PREREGISTRATION_SHA256:
        raise StopError("expected.json is not of the sealed H1 text.")
    for seed in SEEDS:
        seed_out = expected["seeds"].get(str(seed), {})
        rows = stage0_dir / f"seed{seed}.parquet"
        if not rows.is_file() or sha256_file(rows) != seed_out.get("rows_sha256"):
            raise StopError(f"stage 0 rows of seed {seed} differ from the seal.")
    return expected


def check_blobs(state: dict[str, Any], expected: dict[str, Any]) -> None:
    if not state["clean"]:
        raise StopError("the working tree is not clean.")
    moved = [p for p, b in expected["blobs"].items() if state["blobs"].get(p) != b]
    if moved:
        raise StopError(f"files changed since stage 0: {moved}.")


# --- builds -----------------------------------------------------------------------------

VARIANTS = ("h1", "off-h1", "off-both")


def _t10p3_tool():
    name = "report_uk_firm_headcount_turnover_pairing"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parent / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _CapturedError(Exception):
    pass


def t10p3_recipe(seed: int, out: Path, *, flags_off: bool) -> dict[str, Any]:
    """The arguments T10p-3's own ``build`` (or ``build_flags_off``) passes to
    ``build_uk_firm_dataset``, captured without building."""

    tool = _t10p3_tool()
    seen: dict[str, Any] = {}

    def capture(**kwargs: Any) -> None:
        seen.update(kwargs)
        raise _CapturedError

    original = tool.build_uk_firm_dataset
    tool.build_uk_firm_dataset = capture
    try:
        (tool.build_flags_off if flags_off else tool.build)(seed, out)
    except _CapturedError:
        pass
    finally:
        tool.build_uk_firm_dataset = original
    if not seen:
        raise StopError("T10p-3's recipe did not reach the build.")
    return seen


def build_folder(builds_dir: Path, seed: int, variant: str) -> Path:
    if variant == "h1":
        return builds_dir / f"seed{seed}"
    return builds_dir / "p6" / f"seed{seed}-{variant}"


def variant_kwargs(seed: int, out: Path, variant: str) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise StopError(f"unknown variant {variant}.")
    if variant != "h1" and seed != P6_SEED:
        raise StopError(f"P6's flag-off builds are seed {P6_SEED} only.")
    kwargs = t10p3_recipe(seed, out, flags_off=variant == "off-both")
    if variant == "h1":
        kwargs[UK_FIRM_SPLIT_FLAG] = True
    return kwargs


def run_build(
    args: argparse.Namespace,
    *,
    state: dict[str, Any] | None = None,
    build: Callable[..., Any] = build_uk_firm_dataset,
) -> int:
    if not imported_here():
        raise StopError("microcosm.build is not imported from this repository.")
    expected = load_sealed(args.stage0_dir, args.sealed_sha256)
    state = code_state() if state is None else state
    check_blobs(state, expected)
    if state["commit"] != expected["commit"]:
        raise StopError("builds run at the commit sealed in stage 0 only.")
    folder = build_folder(args.builds_dir, args.seed, args.variant)
    if folder.exists():
        raise StopError(f"{folder} exists; no build is repeated.")
    kwargs = variant_kwargs(args.seed, folder, args.variant)
    start, clock = dt.datetime.now(dt.UTC).isoformat(), time.time()
    build(**kwargs)
    provenance_path = args.builds_dir / "provenance.json"
    provenance = (
        json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance_path.is_file()
        else {"builds": {}}
    )
    provenance["builds"][str(folder.relative_to(args.builds_dir))] = {
        "commit": state["commit"],
        "variant": args.variant,
        "seed": args.seed,
        "start": start,
        "seconds": round(time.time() - clock, 1),
        "parquet sha256": sha256_file(folder / "uk_firms.parquet"),
        "receipt sha256": sha256_file(folder / "uk_firms.receipt.json"),
    }
    provenance_path.write_text(json.dumps(provenance, indent=1) + "\n")
    print(f"{folder}: built in {time.time() - clock:.0f} s", file=sys.stderr)
    return 0


# --- the check: P conditions ------------------------------------------------------------


def _relative_ok(a: Any, b: Any, tolerance: float, zero: float = 0.0) -> np.ndarray:
    """|a - b| <= tolerance |b|, or <= ``zero`` where b is 0."""

    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    gap = np.abs(x - y)
    return np.where(y == 0, gap <= zero, gap <= tolerance * np.abs(y)) & np.isfinite(x)


def parents_of(build: pd.DataFrame, base: pd.DataFrame) -> np.ndarray:
    """Each build record's parent position in the base table."""

    position = pd.Series(np.arange(len(base)), index=base["firm_id"].to_numpy())
    pointed = position.reindex(build[PARENT].to_numpy(np.int64))
    if pointed.isna().any():
        raise StopError("a split_parent_firm_id names no base record.")
    return pointed.to_numpy(np.int64)


def p2_p3(base: pd.DataFrame, build: pd.DataFrame) -> dict[str, Any]:
    """P2: the first N base records keep their order and every column but the
    weights of parents; ``split_parent_firm_id`` is new and last. P3: no
    unlisted column changes (each appended record is its parent's copy but
    for the four written columns)."""

    n = len(base)
    columns = list(base.columns)
    layout = list(build.columns) == [*columns, PARENT]
    if not layout or len(build) < n:
        return {"P2": False, "P3": False, "layout": layout}
    head = build.iloc[:n].reset_index(drop=True)
    parents = uk_firm_split_parents(base)
    kept = [c for c in columns if c not in ("firm_weight", "base_weight")]
    p2 = bool(head[kept].equals(base[kept].reset_index(drop=True)))
    for column in ("firm_weight", "base_weight"):
        same = head[column].to_numpy(np.float64) == base[column].to_numpy(np.float64)
        p2 &= bool(same[~parents].all())
    p2 &= bool(
        np.array_equal(head[PARENT].to_numpy(np.int64), base["firm_id"].to_numpy())
    )
    tail = build.iloc[n:].reset_index(drop=True)
    pointed = parents_of(tail, base)
    copied = [c for c in columns if c not in h1.UK_FIRM_SPLIT_WRITTEN_COLUMNS]
    p3 = bool(parents[pointed].all()) and bool(
        tail[copied].equals(base.iloc[pointed][copied].reset_index(drop=True))
    )
    return {"P2": p2, "P3": p3, "layout": layout}


def p4(build: pd.DataFrame, sealed: pd.DataFrame) -> bool:
    """The build equals the sealed stage 0 table: every column exactly but the
    two weights, within 1e-12 relative."""

    if list(build.columns) != list(sealed.columns) or len(build) != len(sealed):
        return False
    exact = [c for c in build.columns if c not in ("firm_weight", "base_weight")]
    if (
        not build[exact]
        .reset_index(drop=True)
        .equals(sealed[exact].reset_index(drop=True))
    ):
        return False
    return all(
        bool(
            _relative_ok(
                build[c].to_numpy(), sealed[c].to_numpy(), P4_WEIGHT_RELATIVE
            ).all()
        )
        for c in ("firm_weight", "base_weight")
    )


def p5(build: pd.DataFrame, base: pd.DataFrame) -> bool:
    """The stops hold on the build: ids unique and ascending, a column
    validated, every parent split into k >= 2 records, clone weights in range
    and summing back (also L2 and L3)."""

    ids = build["firm_id"].to_numpy(np.int64)
    if ids.size and not bool(np.all(np.diff(ids) > 0)):
        return False
    try:
        validate_uk_firm_table(build)
    except ValueError:
        return False
    pointed = parents_of(build, base)
    parents = uk_firm_split_parents(base)
    sizes = np.bincount(pointed, minlength=len(base))
    k = h1.uk_firm_split_counts(base["firm_weight"].to_numpy(np.float64))
    return bool(np.array_equal(sizes[parents], k[parents])) and bool(
        (sizes[~parents] == 1).all()
    )


def p6(
    builds_dir: Path,
    base_pin: tuple[str, str] = BASE_PINS[P6_SEED],
    t5ph_pin: tuple[str, str] = T5PH_PINS_42,
) -> dict[str, Any]:
    """P6: the two flag-off seed 42 builds equal T10p-3's and T5-ph's ``step``
    byte for byte. A missing build is reported as waiting."""

    out: dict[str, Any] = {}
    for variant, pins in (("off-h1", base_pin), ("off-both", t5ph_pin)):
        folder = build_folder(builds_dir, P6_SEED, variant)
        files = (folder / "uk_firms.parquet", folder / "uk_firms.receipt.json")
        if not all(f.is_file() for f in files):
            out[variant] = {"holds": None, "waiting": True}
            continue
        got = tuple(sha256_file(f) for f in files)
        out[variant] = {
            "holds": got == tuple(pins),
            "parquet_is_the_pin": got[0] == pins[0],
            "receipt_is_the_pin": got[1] == pins[1],
        }
    return out


def p8(
    receipt: dict[str, Any],
    base_receipt: dict[str, Any],
    build: pd.DataFrame,
    build_sha: str,
    records_added: int,
) -> dict[str, Any]:
    """P8: every receipt record but the new one, ``config`` and ``output``
    equals the base's exactly; in ``config`` only the H1 flag differs; in
    ``output`` rows, columns and weighted_firms as sealed, sha256 the build's,
    and every other key the base's exactly."""

    keys = set(receipt) | set(base_receipt)
    differ = sorted(
        k
        for k in keys
        if k not in RECEIPT_MAY_CHANGE and receipt.get(k) != base_receipt.get(k)
    )
    config = dict(receipt.get("config", {}))
    flag = config.pop(UK_FIRM_SPLIT_FLAG, None)
    config_ok = flag is True and config == base_receipt["config"]
    out_build, out_base = receipt.get("output", {}), base_receipt["output"]
    output = {
        "rows": out_build.get("rows") == out_base["rows"] + records_added,
        "columns": out_build.get("columns") == [*out_base["columns"], PARENT],
        "weighted_firms": bool(
            _relative_ok(
                out_build.get("weighted_firms", np.nan),
                out_base["weighted_firms"],
                P8_WEIGHTED_FIRMS_RELATIVE,
            ).all()
        ),
        "sha256": out_build.get("sha256") == build_sha,
        "other_keys_equal": {
            k: v
            for k, v in out_build.items()
            if k not in ("rows", "columns", "weighted_firms", "sha256")
        }
        == {
            k: v
            for k, v in out_base.items()
            if k not in ("rows", "columns", "weighted_firms", "sha256")
        },
        "rows_are_the_table": out_build.get("rows") == len(build),
    }
    return {
        "holds": not differ and config_ok and all(output.values()),
        "records_differing": differ,
        "config_only_the_flag": config_ok,
        "output": output,
        "has_the_h1_record": UK_FIRM_SPLIT_RECORD_KEY in receipt,
    }


# --- the check: lines -------------------------------------------------------------------


def _numeric_columns(table: pd.DataFrame) -> list[str]:
    return [
        c
        for c in table.columns
        if c not in L1_LEFT_OUT
        and (
            pd.api.types.is_bool_dtype(table[c])
            or pd.api.types.is_numeric_dtype(table[c])
        )
    ]


def _cell_sums(table: pd.DataFrame, columns: list[str], weighted: bool) -> pd.DataFrame:
    weight = table["firm_weight"].to_numpy(np.float64)
    values = {
        c: table[c].to_numpy(np.float64) * (weight if weighted else 1.0)
        for c in columns
    }
    frame = pd.DataFrame(values)
    for c in CELL_COLUMNS:
        frame[f"_cell_{c}"] = table[c].astype(str).to_numpy()
    return frame.groupby([f"_cell_{c}" for c in CELL_COLUMNS], sort=True).sum()


def _compare_cells(
    build: pd.DataFrame, base: pd.DataFrame, tolerance: float
) -> dict[str, Any]:
    """Counts of cells that miss and the largest relative miss; no cell value
    and no cell key is returned."""

    if list(build.index) != list(base.index):
        return {"holds": False, "cells_differ_in_keys": True}
    ok = _relative_ok(build.to_numpy(), base.to_numpy(), tolerance, L1_ZERO_ABSOLUTE)
    scale = np.abs(base.to_numpy())
    gap = np.abs(build.to_numpy() - base.to_numpy())
    rel = np.where(scale > 0, gap / np.where(scale > 0, scale, 1.0), 0.0)
    return {
        "holds": bool(ok.all()),
        "cells": int(base.shape[0]),
        "cell_values_missing": int((~ok).sum()),
        "columns_with_a_miss": sorted(
            str(c)
            for c, bad in zip(base.columns, (~ok).any(axis=0), strict=True)
            if bad
        ),
        "largest_relative_gap": float(rel.max()) if rel.size else 0.0,
    }


def line_l1(build: pd.DataFrame, base: pd.DataFrame) -> dict[str, Any]:
    """L1: weighted totals of every numeric or true/false column but the four,
    whole table and per cell, within 1e-9 relative (1e-6 absolute where the
    base's is 0); the plain sum of ``base_weight`` the same way."""

    columns = _numeric_columns(base)
    if _numeric_columns(build) != columns:
        return {"holds": False, "columns_differ": True}
    whole_build = pd.DataFrame(
        {
            c: [float(np.dot(build["firm_weight"], build[c].astype(np.float64)))]
            for c in columns
        }
    )
    whole_base = pd.DataFrame(
        {
            c: [float(np.dot(base["firm_weight"], base[c].astype(np.float64)))]
            for c in columns
        }
    )
    whole = _compare_cells(whole_build, whole_base, L1_RELATIVE)
    cells = _compare_cells(
        _cell_sums(build, columns, True), _cell_sums(base, columns, True), L1_RELATIVE
    )
    plain_whole = bool(
        _relative_ok(
            build["base_weight"].sum(),
            base["base_weight"].sum(),
            L1_RELATIVE,
            L1_ZERO_ABSOLUTE,
        ).all()
    )
    plain_cells = _compare_cells(
        _cell_sums(build, ["base_weight"], False),
        _cell_sums(base, ["base_weight"], False),
        L1_RELATIVE,
    )
    return {
        "holds": whole["holds"]
        and cells["holds"]
        and plain_whole
        and plain_cells["holds"],
        "columns": len(columns),
        "whole_table": whole,
        "per_cell": cells,
        "base_weight_plain_sum_whole": plain_whole,
        "base_weight_plain_sum_per_cell": plain_cells,
    }


def line_l2(
    build: pd.DataFrame,
    base: pd.DataFrame,
    receipt: dict[str, Any],
    base_receipt: dict[str, Any],
) -> dict[str, Any]:
    """L2: weighted record count per cell within 1e-9; ``firm_weight`` and
    ``base_weight`` summed by parent equal the base record's within 1e-12
    relative; the solve records of the receipt equal the base's exactly."""

    def counts(table: pd.DataFrame) -> pd.DataFrame:
        return _cell_sums(table.assign(_one=1.0), ["_one"], True)

    cells = _compare_cells(counts(build), counts(base), L1_RELATIVE)
    pointed = parents_of(build, base)
    per_parent = {}
    for column in ("firm_weight", "base_weight"):
        total = np.bincount(
            pointed, weights=build[column].to_numpy(np.float64), minlength=len(base)
        )
        per_parent[column] = bool(
            _relative_ok(
                total, base[column].to_numpy(np.float64), L2_PARENT_RELATIVE
            ).all()
        )
    solve = {k: receipt.get(k) == base_receipt.get(k) for k in SOLVE_RECORDS}
    return {
        "holds": cells["holds"] and all(per_parent.values()) and all(solve.values()),
        "weighted_count_per_cell": cells,
        "summed_by_parent": per_parent,
        "solve_records_equal": solve,
    }


def line_l3(build: pd.DataFrame, base: pd.DataFrame) -> dict[str, Any]:
    """L3: no in-frame record at 250+ above 1.5; every clone weight in
    [0.75, 1.25]."""

    weight = build["firm_weight"].to_numpy(np.float64)
    heavy = int((_large(build) & (weight > UK_FIRM_SPLIT_MIN_WEIGHT)).sum())
    pointed = parents_of(build, base)
    clone = uk_firm_split_parents(base)[pointed]
    low, high = UK_FIRM_SPLIT_CLONE_WEIGHT_RANGE
    outside = int(((weight < low) | (weight > high))[clone].sum())
    return {
        "holds": heavy == 0 and outside == 0,
        "in_frame_250_plus_above_1_5": heavy,
        "clone_weights_outside_range": outside,
    }


# --- the check: L4 (P11) ----------------------------------------------------------------


def check_peuk_meta(
    peuk_dir: Path, seed: int, base_sha: str, build_sha: str
) -> dict[str, Any]:
    """``meta.json``: ``reference`` (the pinned base) and ``build`` sides, each
    with ``META_FIELDS`` and ``ENVIRONMENT_FIELDS``; both at ``32c8e0a37`` and
    the same tree, period and environment."""

    path = peuk_dir / f"seed{seed}" / "meta.json"
    if not path.is_file():
        raise StopError(f"seed {seed}: no pe-uk meta.json.")
    meta = json.loads(path.read_text(encoding="utf-8"))
    for side, sha in (("reference", base_sha), ("build", build_sha)):
        record = meta.get(side) or {}
        missing = [f for f in (*META_FIELDS, *ENVIRONMENT_FIELDS) if f not in record]
        if missing:
            raise StopError(f"seed {seed}: meta.json {side} lacks {missing}.")
        commit = str(record["policyengine_uk_commit"])
        if len(commit) < len(PEUK_COMMIT) or not PEUK_COMMIT_FULL.startswith(commit):
            raise StopError(f"seed {seed}: the {side} is not at {PEUK_COMMIT}.")
        if record["table_sha256"] != sha:
            raise StopError(f"seed {seed}: the {side} is not the table judged.")
    differ = [
        f for f in AGREED_FIELDS if str(meta["reference"][f]) != str(meta["build"][f])
    ]
    if differ:
        raise StopError(f"seed {seed}: the two sides differ in {differ}.")
    return meta


def _identical(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise bit identity, same dtype required (NaN equal to NaN)."""

    if a.dtype != b.dtype:
        return np.zeros(len(a), dtype=bool)
    same = a == b
    if a.dtype.kind == "f":
        same &= np.signbit(a) == np.signbit(b)
        same |= np.isnan(a) & np.isnan(b)
    return same


def control(peuk_dir: Path, seed: int, t10p3_builds: Path) -> dict[str, Any]:
    """The reference run's totals equal T10p-3's stored ``check/results.json``
    (its ``baseline``) exactly; if not, P11 is not judged (to Fable)."""

    mine = json.loads(
        (peuk_dir / f"seed{seed}" / "reference_results.json").read_text("utf-8")
    )["baseline"]
    stored = json.loads(
        (t10p3_builds / f"seed{seed}" / "step" / "check" / "results.json").read_text(
            "utf-8"
        )
    )["baseline"]
    differ = sorted(k for k in set(mine) | set(stored) if mine.get(k) != stored.get(k))
    return {"holds": not differ, "keys_differing": differ}


def line_l4(
    peuk_dir: Path, seed: int, base: pd.DataFrame, build: pd.DataFrame
) -> dict[str, Any]:
    """L4 on ``reference.parquet`` (outputs on the base table, its row order)
    and ``build.parquet`` (outputs on the build table, its row order), each
    with ``firm_id`` and every ``FIRM_OUTPUTS`` as stored, and
    ``reference_totals.json`` / ``build_totals.json`` (pe-uk's own weighted
    total of each output, weights held as float32)."""

    folder = peuk_dir / f"seed{seed}"
    reference = pd.read_parquet(folder / "reference.parquet")
    outputs = pd.read_parquet(folder / "build.parquet")
    for name, frame, table in (
        ("reference", reference, base),
        ("build", outputs, build),
    ):
        missing = [c for c in ("firm_id", *FIRM_OUTPUTS) if c not in frame.columns]
        if missing:
            raise StopError(f"seed {seed}: pe-uk {name} outputs lack {missing}.")
        if not np.array_equal(
            frame["firm_id"].to_numpy(np.int64), table["firm_id"].to_numpy(np.int64)
        ):
            raise StopError(f"seed {seed}: pe-uk {name} outputs are not in row order.")
    pointed = parents_of(build, base)
    w_build = build["firm_weight"].to_numpy(np.float64)
    w_base = base["firm_weight"].to_numpy(np.float64)
    ref_totals = json.loads((folder / "reference_totals.json").read_text("utf-8"))
    build_totals = json.loads((folder / "build_totals.json").read_text("utf-8"))
    per_record_miss, total_miss, peuk_miss = [], [], []
    largest_share = 0.0
    for column in FIRM_OUTPUTS:
        mine = outputs[column].to_numpy()
        theirs = reference[column].to_numpy()[pointed]
        if not bool(_identical(mine, theirs).all()):
            per_record_miss.append(column)
        a = float(np.dot(w_build, mine.astype(np.float64)))
        b = float(np.dot(w_base, reference[column].to_numpy().astype(np.float64)))
        # within 1e-9 of the base's total (exact where the base's is 0)
        if not bool(_relative_ok(a, b, L4_TOTAL_RELATIVE).all()):
            total_miss.append(column)
        scale = float(
            np.abs(w_base * reference[column].to_numpy().astype(np.float64)).sum()
        )
        if column not in ref_totals or column not in build_totals:
            peuk_miss.append(column)
            continue
        gap = abs(float(build_totals[column]) - float(ref_totals[column]))
        share = gap / scale if scale > 0 else (0.0 if gap == 0 else np.inf)
        largest_share = max(largest_share, share)
        if share > L4_PEUK_TOTAL_SHARE:
            peuk_miss.append(column)
    return {
        "holds": not per_record_miss and not total_miss and not peuk_miss,
        "outputs": len(FIRM_OUTPUTS),
        "per_record_not_bit_identical_to_parent": per_record_miss,
        "float64_totals_missing_1e_9": total_miss,
        "peuk_totals_missing_1e_6_of_abs_sum": peuk_miss,
        "largest_peuk_total_gap_share": largest_share,
    }


# --- the check: the run -----------------------------------------------------------------

JUDGED_P = ("P1", "P2", "P3", "P4", "P5", "P8")
JUDGED_LINES = ("L1", "L2", "L3")


def check_seed(
    seed: int,
    args: argparse.Namespace,
    expected: dict[str, Any],
    pins: Mapping[int, tuple[str, str]],
) -> dict[str, Any]:
    base, base_receipt = load_base(args.t10p3_builds, seed, pins)
    folder = build_folder(args.builds_dir, seed, "h1")
    parquet = folder / "uk_firms.parquet"
    receipt_path = folder / "uk_firms.receipt.json"
    if not parquet.is_file() or not receipt_path.is_file():
        raise StopError(f"seed {seed}: no build in {folder}.")
    build = pd.read_parquet(parquet)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if int(receipt.get("seed", -1)) != seed:
        raise StopError(f"seed {seed}: the build's receipt seed differs.")
    sealed = pd.read_parquet(args.stage0_dir / f"seed{seed}.parquet")
    record = receipt.get(UK_FIRM_SPLIT_RECORD_KEY) or {}
    records_added = len(build) - len(base)
    structure = p2_p3(base, build)
    out: dict[str, Any] = {
        "P1": {"holds": True},
        "P2": {"holds": structure["P2"]},
        "P3": {"holds": structure["P3"]},
        "P4": {"holds": p4(build, sealed)},
        "P5": {"holds": structure["layout"] and p5(build, base)},
        "P8": p8(receipt, base_receipt, build, sha256_file(parquet), records_added),
        "report_only_record_equals_stage0": json.loads(json.dumps(record))
        == expected["seeds"][str(seed)]["record"],
    }
    if not all(out[name]["holds"] for name in JUDGED_P):
        return out
    out["L1"] = line_l1(build, base)
    out["L2"] = line_l2(build, base, receipt, base_receipt)
    out["L3"] = line_l3(build, base)
    if args.stage == "full":
        out["P11 control"] = control(args.peuk_dir, seed, args.t10p3_builds)
        if out["P11 control"]["holds"]:
            out["L4"] = line_l4(args.peuk_dir, seed, base, build)
    return out


def render_check(result: dict[str, Any]) -> str:
    lines = [
        f"# {STEM}: build check ({result['stage']})",
        "",
        f"Commit `{result['code']['commit']}`; expected.json "
        f"`{result['expected_sha256']}`.",
        "",
        *[f"- {label}" for label in UK_FIRM_SPLIT_LABELS],
        "",
        *[f"- {note}" for note in SEAL_LINES],
        "",
        f"- P6: {json.dumps(result['P6'])}",
        f"- P7: {json.dumps(result['P7'])}",
        "",
    ]
    for seed, s in result["seeds"].items():
        lines += [f"## Seed {seed}", ""]
        if "stop" in s:
            lines += [f"STOP: {s['stop']}", ""]
            continue
        for name, value in s.items():
            lines.append(f"- {name}: {json.dumps(value)}")
        lines.append("")
    if result["stage"] == "microcosm":
        lines.append("L4 (P11, the policyengine-uk check) is still to come.")
    lines.append(f"All hold: {result['all_hold']}.")
    lines.append(
        "A miss on any P condition or line is a coding error, not a finding: a "
        "stop for Fable, with no verdict."
    )
    return "\n".join(lines) + "\n"


def run_check(
    args: argparse.Namespace,
    *,
    pins: Mapping[int, tuple[str, str]] = BASE_PINS,
    t5ph_pin: tuple[str, str] = T5PH_PINS_42,
    state: dict[str, Any] | None = None,
) -> int:
    if not imported_here():
        raise StopError("microcosm.build is not imported from this repository.")
    expected = load_sealed(args.stage0_dir, args.sealed_sha256)
    state = code_state() if state is None else state
    check_blobs(state, expected)
    result: dict[str, Any] = {
        "step": STEM,
        "stage": args.stage,
        "code": state,
        "expected_sha256": args.sealed_sha256,
        "labels": list(UK_FIRM_SPLIT_LABELS),
        "P6": p6(args.builds_dir, tuple(pins[P6_SEED]), t5ph_pin),
        "P7": p7_code(state),
        "seeds": {},
    }
    if args.stage == "full":
        for seed in args.seeds:
            build_sha = sha256_file(
                build_folder(args.builds_dir, seed, "h1") / "uk_firms.parquet"
            )
            result.setdefault("peuk_meta", {})[str(seed)] = check_peuk_meta(
                args.peuk_dir, seed, pins[seed][0], build_sha
            )
    all_hold = result["P7"]["holds"] and all(
        v["holds"] is True for v in result["P6"].values()
    )
    for seed in args.seeds:
        try:
            s = check_seed(seed, args, expected, pins)
        except StopError as stop:
            result["seeds"][str(seed)] = {"stop": str(stop)}
            all_hold = False
            continue
        result["seeds"][str(seed)] = s
        judged = [*JUDGED_P, *JUDGED_LINES]
        if args.stage == "full":
            judged += ["P11 control", "L4"]
        all_hold &= all(name in s and s[name]["holds"] for name in judged)
    result["all_hold"] = bool(all_hold)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{STEM}-build-check-{args.stage}"
    text = render_check(result)
    (args.out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    (args.out_dir / f"{stem}.json").write_text(
        json.dumps(result, indent=1, allow_nan=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )
    print(f"all hold: {result['all_hold']}")
    return 0 if all_hold else 2


# --- the command line ---------------------------------------------------------------------


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage0", action="store_true")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--t10p3-builds", type=Path)
    parser.add_argument("--bpe-workbook", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--stage0-dir", type=Path)
    parser.add_argument("--sealed-sha256")
    parser.add_argument("--builds-dir", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--stage", choices=("microcosm", "full"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--peuk-dir", type=Path)
    args = parser.parse_args(argv)
    need = (
        ("t10p3_builds", "bpe_workbook", "out_dir", "notes")
        if args.stage0
        else ("stage0_dir", "sealed_sha256", "builds_dir", "seed", "variant")
        if args.build
        else (
            "stage0_dir",
            "sealed_sha256",
            "builds_dir",
            "t10p3_builds",
            "out_dir",
            "stage",
        )
    )
    missing = [f"--{n.replace('_', '-')}" for n in need if getattr(args, n) is None]
    if args.check and args.stage == "full" and args.peuk_dir is None:
        missing.append("--peuk-dir")
    if missing:
        parser.error(f"this mode needs {missing}.")
    if not set(args.seeds) <= set(SEEDS):
        parser.error(f"--seeds must be among {list(SEEDS)}.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.stage0:
            return run_stage0(
                args.t10p3_builds, args.out_dir, args.notes, args.bpe_workbook
            )
        if args.build:
            return run_build(args)
        return run_check(args)
    except StopError as stop:
        print(f"STOP: {stop}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
