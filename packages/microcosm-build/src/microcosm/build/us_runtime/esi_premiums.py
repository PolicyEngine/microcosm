"""MEPS-IC employer premiums for ESI policyholders.

Microcosm #454. PolicyEngine-US 2.2.1 reads a person input that no Microcosm
stage produced: ``employer_sponsored_insurance_premiums``, "annual
employer-paid health insurance premiums", one of
``gov.household.cbo_market_income_additions`` (CBO household market income).

The retired eCPS derivation (archived 42ed5d45 ``datasets/cps/cps.py``
L197-271) read the CPS ASEC current employment-based coverage fields, which the
pinned H5 inputs omit; :mod:`.asec_census_person_columns` now restores them,
with employment status and employer size, from the pinned Census person files.

Employer premium
----------------
Both national accounts that publish an employer-contribution total (CMS NHE
Table 24 and BEA NIPA Table 7.8 line 17) count contributions for active
**and** retired employees, and both build the non-federal part from MEPS-IC.
So the stage prices every **current ESI policyholder** (``NOW_OWNGRP`` 1,
employed or not: the accounts' universe), scales that universe to the account
total, and writes the result only for the **employed** policyholders
(``PEMLR`` 1-2) whose current job has an employer (``PEIO1COW`` 1-6). The
column is the compensation of a current job: dependents carry nothing (the
policyholder carries the premium), and retired, unemployed and other
non-employed policyholders, self-employed-unincorporated workers and workers
without pay carry nothing either. Their scaled share stays out of the column
rather than being loaded onto workers.

Each policyholder's raw employer share comes from the MEPS-IC cell of their
coverage tier (``NOW_GRPFTYP2``: family, self plus one, self-only), employer
sector (``PEIO1COW``) and, for private employers, State and firm size
(``NOEMP`` under 50 / 50 or more):

* employer paid all of the premium (``NOW_HIPAID`` 1): the cell's average
  total premium;
* employer paid some (2): the average total premium minus the contribution of
  an employee who pays one. MEPS-IC averages the employee contribution over
  every enrollee, including those who pay nothing, so the stage divides it by
  one minus the published share of enrollees whose coverage required no
  contribution (Tables II.C/D/E.4.a, national by firm size; most State cells
  of those tables are flagged unreliable). A cohort with MEPS-IC's own
  all/some mix then reproduces the cell's published employer mean;
* employer paid none (3): zero. MEPS-IC publishes no share of enrollees who
  pay the whole premium, so they are treated as outside its averages.

Private-sector cells are MEPS-IC 2025 Series II (State by firm size).
Government cells are MEPS-IC 2024 Series III by census division (the latest
year published), aged to 2025 by the private-sector national 2025/2024 ratio of
the same tier and measure: State government employees take the
State-government column, local and federal employees the all-governments
column (MEPS-IC does not survey the federal government, so that is a
stand-in). Series III publishes no no-contribution share, so government cells
take the private 50-or-more share (a stand-in). A policyholder with no
employer class (not employed and never asked, self-employed unincorporated or
without pay) takes the State's all-sizes private cell. No MEPS-IC table prices
retiree coverage, so non-employed policyholders are priced as active
employees; if retiree plans cost less, the employed column is understated.
AHRQ suppresses nine small-firm employee-contribution cells; each takes the
national small-firm cell times the State's total-to-national ratio.

One factor scales every policyholder's raw share so the weighted total equals
BEA NIPA Table 7.8 line 17 (series B4923C, "Private group health insurance")
for the build year, the anchor decision d1317 chose. BEA's State Personal
Income methodology (December 2025, paragraphs 3.18-3.19) says its MEPS source
"covers both health insurance purchased by employers for their active and
retired employees" and its federal estimate covers "active and retired federal
civilian employees". The pinned US Chronicle feed carries the same values
(record sets ``bea_nipa.cy<year>.private_group_health_insurance``), and the
release tool refuses a feed whose values differ from the stage's.

CMS NHE Table 24's employer contribution to private health insurance premiums
is a second estimate of the same concept, 7.2% higher for 2024 (its
methodology paper: "active employees, continuation of health coverage
(COBRA), and retirees"). It is recorded beside the anchor verdict, as is
MEPS-IC's own private-sector active-employee total, which the private part of
the column matches within half a percent on the pinned pools. Neither is
gated.

Frames that mix CPS and transferred rows
----------------------------------------
A frame can hold CPS rows, which carry the raw ASEC columns, beside rows a
cross-source transfer filled, which carry none of them: the ACS local lane's
pooled frame is one. The summary and both gates take the keyword-only
``allow_transferred_rows``:

* ``False``, the default (Route A's base builder and release, and the
  idempotent branch of :func:`with_us_esi_premium_inputs`): every row must
  carry every raw ASEC field, and a row without them is refused. ``PERIDNUM``
  is not read.
* ``True`` (the ACS local lane): a row is transferred only if it has none of
  the raw fields and no CPS record id (``PERIDNUM``). A row with some of the
  fields, a CPS record without them, a row with them but no id, and any
  incomplete row in a frame without the id column are refused, so lost
  coverage codes cannot pass as a transfer. The CPS rows are graded as on a
  single-source frame, and the transferred rows are summarized against them.

When every row is a CPS row, the summary computes every figure as it does for
a single-source frame, under either setting.

Once the transfer has filled every other row,
:func:`with_us_esi_premium_pool_anchor` gives each support clone its source
record's draw, clears the premium where that record reports zero wages, and
scales the transferred premiums to the CPS rows' weighted total per unit of
household mass. A missing wage is refused, not read as zero. The transferred
rows have no policyholder flag, so the anchor-universe total a gate derives
for a mixed frame assumes employed policyholders carry the same share of it
there as on the CPS rows.

Not produced here
-----------------
``pre_tax_health_insurance_premiums``, the employee share paid by pre-tax
payroll deduction, has no producer yet. PolicyEngine-US treats it as disjoint
from the other premium inputs (PolicyEngine/policyengine-us#10046), so
producing it means moving those dollars out of the reported premium the base
carries, on an engine that counts the pre-tax input where the reported premium
was counted. That is a separate change.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib.resources import files
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_manifest import (
    SourceOperationSpec,
    SourceStageSpec,
    load_source_manifest,
)
from microcosm.build.source_runtime import (
    SourceRuntimeConfig,
    SourceRuntimeContext,
    SourceRuntimeError,
    run_source_stage,
)
from microcosm.build.us_runtime.acs_income_universe import (
    ACS_PUMS_EARNINGS_SOURCE_COLUMNS,
    ACS_PUMS_EARNINGS_UNIVERSE_PERSON_INPUTS,
    resolve_acs_pums_earnings_universe,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "US_ESI_EMPLOYER_PREMIUM_COLUMN",
    "US_ESI_PREMIUMS_NONCONSTANT_PERSON_COLUMNS",
    "US_ESI_PREMIUMS_OUTPUT_COLUMNS",
    "US_ESI_PREMIUMS_CPS_RECORD_COLUMN",
    "US_ESI_PREMIUMS_POOL_ANCHOR_PERSON_INPUTS",
    "US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS",
    "US_ESI_PREMIUMS_STAGE_NAME",
    "US_ESI_PREMIUMS_WAGE_COLUMN",
    "derive_us_employer_esi_premiums_from_manifest",
    "load_meps_ic_esi_premium_cells",
    "meps_ic_private_active_employer_totals",
    "refuse_unassigned_us_esi_premiums",
    "refuse_us_esi_premium_nulls",
    "us_esi_anchor_missing_columns",
    "us_esi_anchor_scale_factor",
    "us_esi_anchor_universe_premiums",
    "us_esi_premiums_anchor_feed_mismatches",
    "us_esi_premiums_anchor_gate",
    "us_esi_premiums_signal_gate",
    "us_esi_premiums_stage_spec",
    "us_esi_premiums_summary",
    "with_us_esi_premium_inputs",
    "with_us_esi_premium_pool_anchor",
]

US_ESI_PREMIUMS_STAGE_NAME = "meps_esi_premiums"
US_ESI_EMPLOYER_PREMIUM_COLUMN = "employer_sponsored_insurance_premiums"
US_ESI_PREMIUMS_OUTPUT_COLUMNS: tuple[str, ...] = (US_ESI_EMPLOYER_PREMIUM_COLUMN,)
US_ESI_PREMIUMS_NONCONSTANT_PERSON_COLUMNS = US_ESI_PREMIUMS_OUTPUT_COLUMNS

#: Raw CPS ASEC person columns the stage reads (the six NOW_*/PEMLR/NOEMP
#: columns through :mod:`.asec_census_person_columns`), plus the household
#: State (``state_fips``, from GESTFIPS), joined onto the person table by
#: ``person_household_id`` when it lives on the household table.
US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "NOW_OWNGRP",
    "NOW_HIPAID",
    "NOW_GRPFTYP",
    "NOW_GRPFTYP2",
    "PEMLR",
    "NOEMP",
    "PEIO1COW",
    "state_fips",
)

#: Census CPS ASEC person codes (survey years 2023-2026 codebooks, matching the
#: pinned person members on 2026-10-10).
_CODE_DOMAINS: Mapping[str, frozenset[int]] = MappingProxyType(
    {
        "NOW_OWNGRP": frozenset({0, 1, 2}),
        "NOW_HIPAID": frozenset({0, 1, 2, 3}),
        "NOW_GRPFTYP": frozenset({0, 1, 2}),
        "NOW_GRPFTYP2": frozenset({0, 1, 2, 3}),
        "PEMLR": frozenset(range(8)),
        "NOEMP": frozenset(range(7)),
        "PEIO1COW": frozenset(range(9)),
    }
)
_POLICYHOLDER = 1
_EMPLOYED = (1, 2)
_PAYS_ALL, _PAYS_SOME, _PAYS_NONE = 1, 2, 3
#: NOW_GRPFTYP2 -> MEPS-IC tier; NOW_GRPFTYP must agree (1 family, 2 self-only).
_TIER_BY_CODE: Mapping[int, str] = MappingProxyType(
    {1: "family", 2: "employee_plus_one", 3: "single"}
)
_GRPFTYP_FOR_GRPFTYP2: Mapping[int, int] = MappingProxyType({1: 1, 2: 1, 3: 2})
#: NOEMP ("Work experience, persons who work for employer"): 1 under 10 and
#: 2 10-49 -> under 50; 3-6 -> 50 or more; 0 (not in universe) -> the State's
#: all-sizes cell.
_SIZE_BY_NOEMP: Mapping[int, str] = MappingProxyType(
    {
        0: "total",
        1: "lt50",
        2: "lt50",
        3: "50plus",
        4: "50plus",
        5: "50plus",
        6: "50plus",
    }
)
#: PEIO1COW: 1 federal, 2 state, 3 local, 4 private for profit, 5 private
#: nonprofit, 6 self-employed incorporated, 7 self-employed unincorporated,
#: 8 without pay.
_FEDERAL, _STATE_GOVERNMENT, _LOCAL_GOVERNMENT = 1, 2, 3
_GOVERNMENT_EMPLOYER_CODES = (_FEDERAL, _STATE_GOVERNMENT, _LOCAL_GOVERNMENT)
_PRIVATE_EMPLOYER_CODES = (4, 5, 6)
_EMPLOYER_SECTOR_CODES = (_FEDERAL, _STATE_GOVERNMENT, _LOCAL_GOVERNMENT, 4, 5, 6)

#: Wages of a person without raw ASEC columns: the canonical input ACS maps
#: natively from ``WAGP`` (:mod:`.acs_inputs`).
US_ESI_PREMIUMS_WAGE_COLUMN = "employment_income_before_lsr"
#: The raw ASEC person columns whose presence marks a row the stage derived
#: itself. ``state_fips`` is on the household of every source.
_RAW_EVIDENCE_COLUMNS: tuple[str, ...] = tuple(
    column
    for column in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS
    if column != "state_fips"
)
#: The raw ASEC record id. A pool marks its CPS-source rows by it, so it
#: corroborates the row kind the raw coverage fields imply: a CPS record
#: always carries those fields, and a row without the id never had them.
US_ESI_PREMIUMS_CPS_RECORD_COLUMN = "PERIDNUM"
_CPS_EVIDENCE_COLUMN = US_ESI_PREMIUMS_CPS_RECORD_COLUMN
#: The raw ACS wage behind the mapped wage. A transferred person's wage must be
#: evidence: the raw field reported, or blank only below the ACS earnings age.
_RAW_ACS_WAGE_COLUMN = ACS_PUMS_EARNINGS_SOURCE_COLUMNS[US_ESI_PREMIUMS_WAGE_COLUMN]
_PERSON_SOURCE_ID_COLUMN = "person_source_id"
_PERSON_CLONE_INDEX_COLUMN = "person_support_clone_index"
#: Every assembled person column :func:`with_us_esi_premium_pool_anchor` reads
#: besides the stage output, with the provision that supplies it, for a
#: caller's input manifest.
US_ESI_PREMIUMS_POOL_ANCHOR_PERSON_INPUTS: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(
            (*_RAW_EVIDENCE_COLUMNS, _CPS_EVIDENCE_COLUMN),
            "assembled_raw_asec_source_evidence",
        ),
        US_ESI_PREMIUMS_WAGE_COLUMN: "assembled_native_person_input",
        _RAW_ACS_WAGE_COLUMN: "assembled_raw_acs_source_authority",
        # The ACS earnings universe the wage evidence is resolved against:
        # age, tax-unit membership and support provenance.
        **ACS_PUMS_EARNINGS_UNIVERSE_PERSON_INPUTS,
        _PERSON_SOURCE_ID_COLUMN: "assembly_support_source_identity",
        _PERSON_CLONE_INDEX_COLUMN: "assembly_support_provenance",
    }
)
#: Relative tolerance of a pool's weighted employer total around the
#: CPS-source total divided by its mass share, straight after
#: :func:`with_us_esi_premium_pool_anchor`.
_POOL_ANCHOR_RTOL = 1e-9
#: Transferred rows against source-derived rows, for the weighted share with a
#: positive employer premium and its mean. The pool anchor holds the totals,
#: so these ratios are what show a transfer that put the premiums on the wrong
#: people.
_TRANSFERRED_TO_SOURCE_BAND = (0.5, 2.0)
#: Transferred rows' weighted employer premium per unit of household mass over
#: the source-derived rows'. The pool anchor sets it to 1; calibration and
#: sparse selection move it. Outside this band a mixed frame's anchor-universe
#: total no longer rests on comparable halves.
_TRANSFERRED_PER_MASS_BAND = (0.8, 1.25)

_CELLS_RESOURCE = "meps_ic_esi_premium_cells.json"
_CELLS_SHA256 = "29a5502abbd921e70007d6bcec8ed1ae065b309cacfa80f49f9bc4dd9a28ec93"
_PERSON_WEIGHT_COLUMN = "person_weight"

_BEA_SECTION7_URL = (
    "https://apps.bea.gov/national/Release/XLS/Survey/Section7All_xls.xlsx"
)
_NHE_TABLES_URL = "https://www.cms.gov/files/zip/nhe-tables.zip"

#: BEA NIPA Table 7.8 line 17 (B4923C), millions of dollars converted to
#: dollars, from the annual update published 2026-09-30 (file created
#: 2026-09-28; that update revised 2024 from the $1,002.9B the retired us-data
#: loss matrix pinned). The anchor decision d1317 chose. The pinned US
#: Chronicle feed banks the same three values (chronicle#331).
EMPLOYER_PREMIUM_ANCHOR: Mapping[str, Any] = MappingProxyType(
    {
        "source": _BEA_SECTION7_URL,
        "sha256": "de1c34e37da9b8b8d765efc0611cc653102373fe522fe9218c7689067b29b7fd",
        "table": "NIPA Table 7.8 Supplements to Wages and Salaries by Type",
        "row": "line 17, series B4923C, Private group health insurance",
        "line": 17,
        "series": "B4923C",
        "published": "2026-09-30",
        "feed_record_set": "bea_nipa.cy{year}.private_group_health_insurance",
        "coverage": (
            "employer contributions for active and retired employees (BEA "
            "State Personal Income methodology, December 2025, paragraphs "
            "3.18-3.19)"
        ),
        # Integer dollars: the manifest round-trips through YAML.
        "values": {
            "2023": 923_195_000_000,
            "2024": 977_034_000_000,
            "2025": 1_027_929_000_000,
        },
    }
)
#: CMS NHE Table 24 (2024 National Health Expenditure Accounts, data through
#: CY2024), row "Employer Contribution to Private Health Insurance Premiums":
#: private, federal and State and local employers, for active employees, COBRA
#: enrollees and retirees; banked in the pinned feed as
#: cms_nhe.cy{2023,2024}.esi_employer_contribution_premiums. A second estimate
#: of the same concept; recorded, not gated. ``sha256`` is the digest of the
#: zip archive at ``source`` (520,391 bytes), not of the Table 24 workbook
#: inside it.
EMPLOYER_PREMIUM_CROSS_CHECK: Mapping[str, Any] = MappingProxyType(
    {
        "source": _NHE_TABLES_URL,
        "sha256": "a09ef6d3e84e25d745047a47b6b08a0d96b303085b4c725b67ce67a0eb0c4420",
        "table": "NHE Table 24 Employer-Sponsored Private Health Insurance",
        "row": "Employer Contribution to Private Health Insurance Premiums",
        "values": {"2023": 975_700_000_000, "2024": 1_047_000_000_000},
        "relation": (
            "second estimate of the same concept: employer contributions for "
            "active employees, COBRA enrollees and retirees (NHEA methodology "
            "paper, 2024, p. 29)"
        ),
    }
)
#: Tolerance of the calibrated release aggregate around the anchor, over the
#: anchor's universe (every policyholder). The stage pins the pre-calibration
#: aggregate exactly and the national calibration targets it (microcosm#2345),
#: so the band is the room a release gives calibration and sparse selection to
#: miss it. It is a chosen release criterion, not a measured error.
ANCHOR_RELATIVE_TOLERANCE = 0.05
#: Weighted-raw employer share per positive employed holder, before scaling.
#: MEPS-IC 2025 employer shares run $7.2k (single) to $19.0k (family) and the
#: pinned pools measure $12.0-12.1k. The band catches a gross unit error in the
#: cell table (monthly for annual, cents for dollars), which the scale factor
#: would otherwise hide; it does not catch a level error inside the band.
_RAW_MEAN_BAND = (6_000.0, 20_000.0)
#: Weighted share of all persons with a positive employer premium. Measured
#: on both pinned pools: 22.7%.
_POSITIVE_SHARE_BAND = (0.15, 0.32)
#: Employed policyholders' share of the anchor-universe employer total.
#: Measured on the pinned pools: 88.4% and 88.2%. A release whose calibration
#: moves the split far from that has reweighted workers against retirees.
_EMPLOYED_SHARE_BAND = (0.80, 0.95)

_EMPLOYER_PREMIUM_PARAMETERS: Mapping[str, Any] = MappingProxyType(
    {
        "cells_resource": f"microcosm.build.us_runtime.data/{_CELLS_RESOURCE}",
        "cells_sha256": _CELLS_SHA256,
        "anchor_universe": "NOW_OWNGRP == 1",
        "universe": (
            "NOW_OWNGRP == 1 and PEMLR in (1, 2) and PEIO1COW in (1, 2, 3, 4, 5, 6)"
        ),
        "tier_column": "NOW_GRPFTYP2",
        "size_column": "NOEMP",
        "sector_column": "PEIO1COW",
        "payment_column": "NOW_HIPAID",
        "payment_rule": (
            "1 (employer paid all): average total premium; 2 (some): average "
            "total premium minus average employee contribution / (1 - "
            "no-contribution share); 3 (none): 0"
        ),
        "no_contribution_share": (
            "MEPS-IC 2025 Tables II.C/D/E.4.a, United States row by firm size; "
            "government cells take the 50-or-more share"
        ),
        "other_policyholder_cell": (
            "PEIO1COW outside 1-6: the State's all-sizes private cell"
        ),
        "suppressed_cell_fallback": (
            "national firm-size cell times the State total-to-national ratio"
        ),
        "government_cell_aging": (
            "MEPS-IC 2024 Series III x private-sector national 2025/2024 "
            "ratio of the same tier and measure"
        ),
        "scaling": (
            "one factor, anchor / weighted raw share of the anchor universe; "
            "written to the universe only"
        ),
        "anchor": {
            "source": EMPLOYER_PREMIUM_ANCHOR["source"],
            "sha256": EMPLOYER_PREMIUM_ANCHOR["sha256"],
            "table": EMPLOYER_PREMIUM_ANCHOR["table"],
            "row": EMPLOYER_PREMIUM_ANCHOR["row"],
            "values": dict(EMPLOYER_PREMIUM_ANCHOR["values"]),
        },
    }
)


def us_esi_premiums_stage_spec() -> SourceStageSpec:
    """Load the ``meps_esi_premiums`` stage and pin it to this contract."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    spec = manifest.stage_map().get(US_ESI_PREMIUMS_STAGE_NAME)
    if spec is None:
        raise ValueError(
            f"US source manifest declares no {US_ESI_PREMIUMS_STAGE_NAME!r} stage."
        )
    if spec.grain != "person":
        raise ValueError("US ESI premium stage must have person grain.")
    if tuple(spec.outputs) != US_ESI_PREMIUMS_OUTPUT_COLUMNS:
        raise ValueError("US ESI premium manifest outputs drifted from the runtime.")
    expected = (
        ("read_table", {"table": "person", "weight": _PERSON_WEIGHT_COLUMN}),
        (
            "derive_employer_sponsored_insurance_premiums",
            _plain(_EMPLOYER_PREMIUM_PARAMETERS),
        ),
    )
    actual = tuple(
        (operation.kind, dict(operation.parameters)) for operation in spec.operations
    )
    if actual != expected:
        raise ValueError(
            "US ESI premium operations drifted from the reviewed MEPS-IC cell "
            "assignment contract."
        )
    return spec


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def load_meps_ic_esi_premium_cells() -> Mapping[str, Any]:
    """The packaged MEPS-IC cell table, verified against its pinned digest."""

    raw = (
        files("microcosm.build.us_runtime.data").joinpath(_CELLS_RESOURCE).read_bytes()
    )
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _CELLS_SHA256:
        raise SourceRuntimeError(
            f"{_CELLS_RESOURCE} digest {digest} is not the reviewed {_CELLS_SHA256}; "
            "regenerate it with tools/build_us_meps_ic_esi_cells.py and re-pin."
        )
    return json.loads(raw)


@dataclass(frozen=True)
class _EsiCodes:
    owner: np.ndarray
    hipaid: np.ndarray
    tier: np.ndarray
    employed: np.ndarray
    noemp: np.ndarray
    sector: np.ndarray
    state_fips: np.ndarray

    @property
    def policyholder(self) -> np.ndarray:
        """Every current ESI policyholder: the universe the anchor measures."""

        return self.owner == _POLICYHOLDER

    @property
    def universe(self) -> np.ndarray:
        """Employed policyholders with an employer: the column's universe."""

        return (
            self.policyholder
            & self.employed
            & np.isin(self.sector, _EMPLOYER_SECTOR_CODES)
        )


def _integer_codes(person: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(person[column], errors="coerce")
    numeric = values.to_numpy(dtype=np.float64, na_value=np.nan)
    bad = ~np.isfinite(numeric) | (numeric != np.round(numeric))
    if bad.any():
        raise SourceRuntimeError(
            f"US ESI premium stage: {column} has {int(bad.sum())} missing or "
            "non-integer row(s); the Census column was not restored for every "
            "vintage (asec_census_person_columns) and is never defaulted."
        )
    codes = numeric.astype(np.int64)
    domain = _CODE_DOMAINS.get(column)
    if domain is not None:
        outside = ~np.isin(codes, sorted(domain))
        if outside.any():
            raise SourceRuntimeError(
                f"US ESI premium stage: {column} has {int(outside.sum())} code(s) "
                f"outside the Census codebook {sorted(domain)}, e.g. "
                f"{sorted(set(codes[outside].tolist()))[:5]}."
            )
    return codes


def _esi_person_codes(person: pd.DataFrame) -> _EsiCodes:
    """Validate the raw ASEC coverage, employment and employer fields.

    Reads NOW_OWNGRP, NOW_HIPAID, NOW_GRPFTYP, NOW_GRPFTYP2, PEMLR, NOEMP and
    PEIO1COW, and refuses the Census universe relations the pinned person
    members satisfy exactly: a policyholder reports a payment status and a
    tier, everyone else reports neither, and NOW_GRPFTYP (family/self-only)
    agrees with NOW_GRPFTYP2.
    """

    missing = [
        column
        for column in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS
        if column not in person.columns
    ]
    if missing:
        raise SourceRuntimeError(
            "US ESI premium stage is source-unavailable: the person table lacks "
            f"{missing}. Restore them from the pinned Census person files "
            "(asec_census_person_columns); they are never proxied or defaulted."
        )
    owner = _integer_codes(person, "NOW_OWNGRP")
    hipaid = _integer_codes(person, "NOW_HIPAID")
    grpftyp = _integer_codes(person, "NOW_GRPFTYP")
    tier = _integer_codes(person, "NOW_GRPFTYP2")
    pemlr = _integer_codes(person, "PEMLR")
    noemp = _integer_codes(person, "NOEMP")
    sector = _integer_codes(person, "PEIO1COW")
    state_fips = _integer_codes(person, "state_fips")
    holder = owner == _POLICYHOLDER
    violations = {
        "policyholder_without_payment_status": int(
            (holder & ~np.isin(hipaid, [_PAYS_ALL, _PAYS_SOME, _PAYS_NONE])).sum()
        ),
        "policyholder_without_tier": int((holder & ~np.isin(tier, [1, 2, 3])).sum()),
        "non_policyholder_with_payment_status": int((~holder & (hipaid != 0)).sum()),
        "non_policyholder_with_tier": int((~holder & (tier != 0)).sum()),
        "grpftyp_disagrees_with_grpftyp2": int(
            (
                holder
                & (
                    grpftyp
                    != pd.Series(tier)
                    .map(dict(_GRPFTYP_FOR_GRPFTYP2))
                    .fillna(-1)
                    .to_numpy()
                )
            ).sum()
        ),
    }
    if any(violations.values()):
        rendered = ", ".join(
            f"{key}={value}" for key, value in violations.items() if value
        )
        raise SourceRuntimeError(
            f"US ESI premium stage refused the ASEC coverage fields: {rendered}."
        )
    return _EsiCodes(
        owner=owner,
        hipaid=hipaid,
        tier=tier,
        employed=np.isin(pemlr, _EMPLOYED),
        noemp=noemp,
        sector=sector,
        state_fips=state_fips,
    )


def _private_cell(
    cells: Mapping[str, Any], tier: str, measure: str, state: str, size: str
) -> float:
    rows = cells["private_state_2025"][tier][measure]["rows"]
    if state not in rows:
        raise SourceRuntimeError(
            f"US ESI premium stage: no MEPS-IC row for State {state}."
        )
    value = rows[state][size]
    if value is None:
        # AHRQ suppressed the cell: national firm-size cell scaled by the
        # State's all-sizes level relative to the nation.
        national = rows["US"]
        value = national[size] * rows[state]["total"] / national["total"]
    return float(value)


def _government_cell(
    cells: Mapping[str, Any], tier: str, measure: str, division: str, column: str
) -> float:
    value = cells["public_division_2024"][tier][measure]["rows"][division][column]
    current = cells["private_state_2025"][tier][measure]["rows"]["US"]["total"]
    prior = cells["private_national_2024"][tier][measure]["total"]
    return float(value) * float(current) / float(prior)


def _no_contribution_share(cells: Mapping[str, Any], tier: str, size: str) -> float:
    return float(cells["no_contribution_share_2025"][tier][size]) / 100.0


def _cell_values(
    codes: _EsiCodes, cells: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each policyholder's cell: premium, employee contribution, no-contribution share.

    NaN for everyone who is not a policyholder.
    """

    premium = np.full(len(codes.owner), np.nan)
    contribution = np.full(len(codes.owner), np.nan)
    no_contribution = np.full(len(codes.owner), np.nan)
    divisions = cells["state_census_division"]
    keys = pd.DataFrame(
        {
            "tier": codes.tier,
            "noemp": codes.noemp,
            "sector": codes.sector,
            "state": codes.state_fips,
        }
    )
    for (tier_code, noemp, sector, state), index in (
        keys[codes.policyholder]
        .groupby(["tier", "noemp", "sector", "state"])
        .groups.items()
    ):
        tier = _TIER_BY_CODE[int(tier_code)]
        state_key = f"{int(state):02d}"
        if state_key not in divisions:
            raise SourceRuntimeError(
                f"US ESI premium stage: State FIPS {int(state)} has no MEPS-IC cell."
            )
        if int(sector) in _GOVERNMENT_EMPLOYER_CODES:
            column = (
                "state" if int(sector) == _STATE_GOVERNMENT else "all_state_and_local"
            )
            values = [
                _government_cell(cells, tier, measure, divisions[state_key], column)
                for measure in ("premium", "employee_contribution")
            ]
            # Series III publishes no no-contribution share.
            size = "50plus"
        else:
            # Private employers by firm size; a policyholder with no employer
            # class takes the State's all-sizes private cell.
            size = (
                _SIZE_BY_NOEMP[int(noemp)]
                if int(sector) in _PRIVATE_EMPLOYER_CODES
                else "total"
            )
            values = [
                _private_cell(cells, tier, measure, state_key, size)
                for measure in ("premium", "employee_contribution")
            ]
        rows = np.asarray(index, dtype=np.int64)
        premium[rows], contribution[rows] = values
        no_contribution[rows] = _no_contribution_share(cells, tier, size)
    return premium, contribution, no_contribution


def _raw_employer_share(
    codes: _EsiCodes,
    premium: np.ndarray,
    contribution: np.ndarray,
    no_contribution: np.ndarray,
) -> np.ndarray:
    """Unscaled employer share of every policyholder (zero for everyone else)."""

    raw = np.zeros(len(codes.owner), dtype=np.float64)
    holder = codes.policyholder
    pays_all = holder & (codes.hipaid == _PAYS_ALL)
    pays_some = holder & (codes.hipaid == _PAYS_SOME)
    raw[pays_all] = premium[pays_all]
    # The published contribution averages over enrollees who pay nothing;
    # dividing by the share who pay gives the contribution of those who do.
    raw[pays_some] = np.clip(
        premium[pays_some]
        - contribution[pays_some] / (1.0 - no_contribution[pays_some]),
        0.0,
        None,
    )
    return raw


def _person_raw_shares(
    person: pd.DataFrame,
) -> tuple[_EsiCodes, np.ndarray, np.ndarray, np.ndarray]:
    """Codes, raw employer share, cell premium and cell employee contribution."""

    codes = _esi_person_codes(person)
    premium, contribution, no_contribution = _cell_values(
        codes, load_meps_ic_esi_premium_cells()
    )
    raw = _raw_employer_share(codes, premium, contribution, no_contribution)
    return codes, raw, premium, contribution


def meps_ic_private_active_employer_totals(
    cells: Mapping[str, Any],
) -> dict[str, float]:
    """MEPS-IC's own private-sector employer total for enrolled employees.

    Enrolled employees (employees x the share in establishments that offer
    health insurance x the share enrolled there) times each tier's share of
    enrollees and its average premium less average employee contribution,
    from the United States rows of the pinned Series II tables. It covers
    active private-sector employees only, so it checks the private part of
    the column against the survey the cells come from.
    """

    national = {
        "2024": lambda tier, measure: cells["private_national_2024"][tier][measure][
            "total"
        ],
        "2025": lambda tier, measure: cells["private_state_2025"][tier][measure][
            "rows"
        ]["US"]["total"],
    }
    totals: dict[str, float] = {}
    for year, rows in cells["private_enrollment_national"].items():
        enrolled = (
            float(rows["employees"]["total"])
            * float(rows["offer_percent"]["total"])
            / 100.0
            * float(rows["enrolled_percent"]["total"])
            / 100.0
        )
        totals[year] = sum(
            enrolled
            * float(rows["tier_share_percent"][tier]["total"])
            / 100.0
            * (
                float(national[year](tier, "premium"))
                - float(national[year](tier, "employee_contribution"))
            )
            for tier in _TIER_BY_CODE.values()
        )
    return totals


def us_esi_premiums_anchor_feed_mismatches(
    facts: Iterable[Mapping[str, Any]],
) -> list[str]:
    """Where the Chronicle feed's B4923C facts differ from the stage's anchor.

    The stage pins the BEA values it scales to; the pinned US feed banks the
    same series (``bea_nipa.cy<year>.private_group_health_insurance``). The
    release tool calls this on the facts it compiles targets from, so the
    producer's anchor and the banked fact cannot drift apart unseen. Returns
    one message per anchor year whose fact is missing, repeated or different.
    """

    template = str(EMPLOYER_PREMIUM_ANCHOR["feed_record_set"])
    wanted = {
        template.format(year=year): (year, int(value))
        for year, value in EMPLOYER_PREMIUM_ANCHOR["values"].items()
    }
    found: dict[str, list[Any]] = {record_set: [] for record_set in wanted}
    for fact in facts:
        layout = fact.get("layout")
        record_set = (
            layout.get("record_set_id") if isinstance(layout, Mapping) else None
        )
        if record_set in found:
            found[record_set].append(fact.get("value"))
    problems: list[str] = []
    for record_set, (year, expected) in sorted(wanted.items()):
        values = found[record_set]
        if not values:
            problems.append(f"{record_set}: no fact in the feed ({year}).")
        elif len(values) > 1:
            problems.append(f"{record_set}: {len(values)} facts in the feed ({year}).")
        elif values[0] != expected:
            problems.append(
                f"{record_set}: feed value {values[0]!r} is not the stage's "
                f"anchor {expected} ({year})."
            )
    return problems


def _anchor(year: int) -> float:
    values = EMPLOYER_PREMIUM_ANCHOR["values"]
    if str(year) not in values:
        raise SourceRuntimeError(
            f"US ESI premium stage has no BEA NIPA 7.8 line 17 anchor for {year}; pinned "
            f"years: {sorted(values)}."
        )
    return float(values[str(year)])


def _check_parameters(
    operation: SourceOperationSpec, expected: Mapping[str, Any]
) -> None:
    if dict(operation.parameters) != _plain(expected):
        raise SourceRuntimeError(
            f"US ESI premium operation {operation.kind!r} parameters drifted from "
            "the reviewed contract."
        )


def _person_weights(frame: pd.DataFrame) -> np.ndarray:
    if _PERSON_WEIGHT_COLUMN not in frame.columns:
        raise SourceRuntimeError("US ESI premium stage requires person weights.")
    weights = frame[_PERSON_WEIGHT_COLUMN].to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise SourceRuntimeError(
            "US ESI premium stage requires finite nonnegative weights."
        )
    return weights


def derive_us_employer_esi_premiums_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    context: SourceRuntimeContext,
) -> pd.DataFrame:
    """Assign MEPS-IC employer shares and scale them to the BEA anchor.

    The factor is set over every policyholder, the anchor's universe; the
    column carries the employed policyholders' part.
    """

    if operation.kind != "derive_employer_sponsored_insurance_premiums":
        raise SourceRuntimeError(
            f"Unexpected ESI premium operation {operation.kind!r}."
        )
    if frame is None:
        raise SourceRuntimeError("ESI premium assignment requires the person table.")
    _check_parameters(operation, _EMPLOYER_PREMIUM_PARAMETERS)
    codes, raw, _premium, _contribution = _person_raw_shares(frame)
    weights = _person_weights(frame)
    universe = codes.universe
    if not float(weights[universe] @ raw[universe]) > 0:
        raise SourceRuntimeError(
            "US ESI premium stage found no weighted employer-paid premium mass to "
            "scale: no employed policyholder with an employer share."
        )
    scale = _anchor(context.config.target_year) / float(weights @ raw)
    result = copy_for_pandas_writes(frame)
    result[US_ESI_EMPLOYER_PREMIUM_COLUMN] = np.where(universe, raw * scale, 0.0)
    return result


def _stable_person_keys(frame: pd.DataFrame) -> pd.Series:
    if {"source_year", "source_household_id", "source_person_id"} <= set(frame.columns):
        return (
            frame["source_year"].astype(str)
            + ":"
            + frame["source_household_id"].astype(str)
            + ":"
            + frame["source_person_id"].astype(str)
        )
    return frame["person_id"].astype(str)


@fragmentation_warnings_silenced()
def _person_with_state(frame: Frame) -> pd.DataFrame:
    """The person table with the household ``state_fips`` joined on."""

    person = copy_for_pandas_writes(frame.table("person"))
    if "state_fips" in person.columns:
        return person
    household = frame.table("household")
    if "state_fips" not in household.columns:
        return person
    state = household.set_index("household_id")["state_fips"]
    if not state.index.is_unique:
        raise SourceRuntimeError("US ESI premium stage: household ids repeat.")
    joined = person["person_household_id"].map(state)
    if joined.isna().any():
        raise SourceRuntimeError(
            f"US ESI premium stage: {int(joined.isna().sum())} person(s) have no "
            "household state_fips."
        )
    person["state_fips"] = joined.to_numpy()
    return person


def _outputs_carry_signal(person: pd.DataFrame) -> bool:
    return all(
        column in person.columns and person[column].dropna().nunique() > 1
        for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS
    )


@fragmentation_warnings_silenced()
def with_us_esi_premium_inputs(frame: Frame, *, seed: int, time_period: int) -> Frame:
    """Run the ``meps_esi_premiums`` stage over a US frame.

    A frame that already carries the output with signal and passes the signal
    gate is returned unchanged (idempotent). Otherwise the person table must
    still carry the raw ASEC columns; the stage never defaults them. The
    assignment is deterministic: ``seed`` only fills the runtime config that
    every source stage takes.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US ESI premium inputs require the US schema.")
    person = frame.table("person")
    if _outputs_carry_signal(person):
        gate = us_esi_premiums_signal_gate(frame)
        if not gate.passed:
            raise SourceRuntimeError(
                "US ESI premium preexisting inputs fail the signal gate: "
                + "; ".join(gate.failures)
            )
        return frame
    stage_person = _person_with_state(frame)
    stage_person[_PERSON_WEIGHT_COLUMN] = frame.resolve_weights("person").values
    output = run_source_stage(
        us_esi_premiums_stage_spec(),
        tables={"person": stage_person},
        operation_handlers={
            "derive_employer_sponsored_insurance_premiums": (
                derive_us_employer_esi_premiums_from_manifest
            ),
        },
        config=SourceRuntimeConfig(seed=int(seed), target_year=int(time_period)),
    )
    aligned = output.set_index("person_id").reindex(person["person_id"])
    output_columns: dict[str, np.ndarray] = {}
    for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS:
        values = aligned[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"US ESI premium stage output does not cover {column!r}.")
        output_columns[column] = values
    return frame.with_columns("person", **output_columns)


def refuse_unassigned_us_esi_premiums(frame: Frame, *, consumer: str) -> None:
    """Refuse a frame whose ESI employer premium input is null on some rows.

    A lineage that pools rows the stage never ran on (ACS-spine rows beside an
    ASEC donor that carries the column) leaves it null there unless something
    assigns it. Filling those with the engine default would ship a column that
    is zero on part of the population yet looks populated. The ACS local lane
    transfers the premium onto its ACS rows and grades it with both ESI gates
    (``acs_local_esi_premiums``), so on that lineage a null means an older
    staging frame or one a diagnostic build waived (``--allow-esi-premium-gaps``).
    The consumer refuses it, as the backstop.
    """

    person = frame.table("person")
    refuse_us_esi_premium_nulls(
        {
            column: int(person[column].isna().sum())
            for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS
            if column in person.columns
        },
        consumer=consumer,
    )


def refuse_us_esi_premium_nulls(null_rows: Mapping[str, int], *, consumer: str) -> None:
    """:func:`refuse_unassigned_us_esi_premiums`, given the null counts.

    ``null_rows`` maps each ESI premium column to its null rows, for a caller
    that counts them over the parts of a frame.
    """

    gaps = {column: rows for column, rows in null_rows.items() if rows}
    if gaps:
        raise SourceRuntimeError(
            f"{consumer}: ESI premium input(s) are null on some rows {gaps}. The "
            "meps_esi_premiums stage (microcosm#454) ran on the ASEC rows only; "
            "its output is never filled with an engine default. Assign or "
            "transfer it for every spine before building this lineage."
        )


def _cps_record_evidence(person: pd.DataFrame) -> np.ndarray | None:
    """Rows that carry a CPS record id; ``None`` if the frame has no such column."""

    if _CPS_EVIDENCE_COLUMN not in person.columns:
        return None
    evidence = person[_CPS_EVIDENCE_COLUMN]
    available = evidence.notna()
    if pd.api.types.is_string_dtype(evidence.dtype) or evidence.dtype == object:
        available &= evidence.astype("string").str.strip().ne("").fillna(False)
    return available.to_numpy(dtype=bool)


def _raw_evidence_mask(
    person: pd.DataFrame, *, allow_transferred_rows: bool = False
) -> np.ndarray:
    """Rows whose premiums the stage derived from measured ASEC fields.

    A single-source frame carries the raw fields on every row. Without
    ``allow_transferred_rows`` that is the only frame accepted: a row that
    lacks any raw field is refused, naming each field that is missing and on
    how many rows, and the CPS record id is not read.

    With it, a frame may also hold rows a cross-source transfer filled, with
    transferred premiums and nulls in all of the fields. A row with some of
    the fields is neither, and is refused. Nulls alone do not make a row
    transferred: a CPS record that lost its fields would look the same. The
    CPS record id decides. A row with the id must carry every field, a row
    with the fields must carry the id, and a frame without the id column
    cannot hold transferred rows at all.
    """

    present = person[list(_RAW_EVIDENCE_COLUMNS)].notna().to_numpy(dtype=bool)
    complete = present.all(axis=1)
    if not allow_transferred_rows:
        if not complete.all():
            gaps = [
                f"{column} has {int(count)} missing row(s)"
                for column, count in zip(
                    _RAW_EVIDENCE_COLUMNS, (~present).sum(axis=0), strict=True
                )
                if count
            ]
            not_restored = (
                "the Census column was not restored for every vintage "
                "(asec_census_person_columns) and is never defaulted"
                if len(gaps) == 1
                else "the Census columns were not restored for every vintage "
                "(asec_census_person_columns) and are never defaulted"
            )
            raise SourceRuntimeError(
                f"US ESI premium stage: {int((~complete).sum())} row(s) lack some "
                f"of the raw ASEC fields: {', '.join(gaps)}; {not_restored}. "
                "Only a frame that holds transferred ACS rows needs "
                "allow_transferred_rows=True; on any other frame, restore the "
                "fields."
            )
        return complete
    partial = present.any(axis=1) & ~complete
    if partial.any():
        raise SourceRuntimeError(
            f"US ESI premium stage: {int(partial.sum())} row(s) carry only some "
            f"of the raw ASEC fields {list(_RAW_EVIDENCE_COLUMNS)}; a row is "
            "either source-derived (all present) or transferred (all null)."
        )
    evidenced = _cps_record_evidence(person)
    if evidenced is None:
        if not complete.all():
            raise SourceRuntimeError(
                f"US ESI premium stage: {int((~complete).sum())} row(s) carry "
                "none of the raw ASEC fields and the frame has no "
                f"{_CPS_EVIDENCE_COLUMN!r} column to show they are not CPS "
                "records that lost them. Only a frame that marks its CPS "
                "records can hold transferred rows."
            )
        return complete
    lost = evidenced & ~complete
    if lost.any():
        raise SourceRuntimeError(
            f"US ESI premium stage: {int(lost.sum())} CPS record(s) "
            f"({_CPS_EVIDENCE_COLUMN!r} present) lack the raw ASEC fields. A CPS "
            "record's premium is recomputed from those fields; it is never "
            "graded as transferred."
        )
    stray = complete & ~evidenced
    if stray.any():
        raise SourceRuntimeError(
            f"US ESI premium stage: {int(stray.sum())} row(s) carry the raw ASEC "
            f"fields without a CPS record id ({_CPS_EVIDENCE_COLUMN!r})."
        )
    return complete


def _household_masses(
    frame: Frame, person_rows: np.ndarray | pd.Series
) -> tuple[float, float]:
    """Household mass in the households of ``person_rows``, and in the others.

    Each side is summed on its own, so a side holds exactly its own weight at
    any scale and a ratio of the two never loses a small side to rounding. A
    household whose members fall on both sides is refused.
    """

    rows = np.asarray(person_rows, dtype=bool)
    person = frame.table("person")
    if rows.shape != (len(person),):
        raise SourceRuntimeError(
            "US ESI premium household mass share needs one flag per person."
        )
    membership = person[frame.schema.membership_column("household")]
    household_ids = frame.table("household")[frame.schema.entity_id_column("household")]
    selected = household_ids.isin(membership[rows]).to_numpy(dtype=bool)
    unselected = household_ids.isin(membership[~rows]).to_numpy(dtype=bool)
    if (selected & unselected).any():
        raise SourceRuntimeError(
            f"US ESI premium stage: {int((selected & unselected).sum())} "
            "household(s) mix source-derived and transferred people."
        )
    weights = np.asarray(frame.resolve_weights("household").values, dtype=np.float64)
    if not (np.isfinite(weights).all() and (weights >= 0).all()):
        raise SourceRuntimeError(
            "US ESI premium stage requires finite nonnegative household weights."
        )
    selected_mass = float(weights[selected].sum())
    unselected_mass = float(weights[unselected].sum())
    if not selected_mass + unselected_mass > 0:
        raise SourceRuntimeError(
            "US ESI premium stage requires household weights with positive mass."
        )
    return selected_mass, unselected_mass


def _source_record_values(person: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Each row's value on its clone-0 source record, for every support clone.

    A support clone is the same surveyed person with another tax-detail
    vector. Frames without clone provenance hold source records only, and
    ``values`` is returned as it is.
    """

    if not {_PERSON_SOURCE_ID_COLUMN, _PERSON_CLONE_INDEX_COLUMN} <= set(
        person.columns
    ):
        return values
    native = (
        pd.to_numeric(person[_PERSON_CLONE_INDEX_COLUMN], errors="coerce")
        .eq(0)
        .to_numpy(dtype=bool)
    )
    source_id = person[_PERSON_SOURCE_ID_COLUMN]
    by_source = pd.Series(values[native], index=source_id[native].to_numpy())
    if not by_source.index.is_unique:
        raise SourceRuntimeError(
            "US ESI premium stage: source records repeat a "
            f"{_PERSON_SOURCE_ID_COLUMN!r}."
        )
    orphan = ~source_id.isin(by_source.index).to_numpy(dtype=bool)
    if orphan.any():
        raise SourceRuntimeError(
            f"US ESI premium stage: {int(orphan.sum())} support clone(s) have no "
            "clone-0 source record."
        )
    return source_id.map(by_source).to_numpy(dtype=np.float64, na_value=np.nan)


def _source_record_wages(person: pd.DataFrame) -> np.ndarray:
    """Wages each person's source record reports, for every support clone.

    A clone takes the survey-side wages of its clone-0 record, as the
    source-derived rows take one premium per source person. A wage that is
    missing or not a number comes back as NaN; the caller decides what a
    missing wage means, and it never means zero.
    """

    if US_ESI_PREMIUMS_WAGE_COLUMN not in person.columns:
        raise SourceRuntimeError(
            "US ESI premium stage: transferred rows need "
            f"{US_ESI_PREMIUMS_WAGE_COLUMN!r} to place the premiums' structural "
            "zeros."
        )
    wages = pd.to_numeric(
        person[US_ESI_PREMIUMS_WAGE_COLUMN], errors="coerce"
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    return _source_record_values(person, wages)


def _transferred_wage_evidence(
    frame: Frame, transferred: np.ndarray
) -> dict[str, object]:
    """Refuse transferred people whose wage is not evidence, and receipt the rest.

    A transferred person's premium is cleared when the source record reports
    zero wages, so that zero must be a measurement. The ACS earnings universe
    (:func:`resolve_acs_pums_earnings_universe`) says when it is: the raw
    ``WAGP`` field reported a value, or is blank below the age Census asks it
    from and the mapped wage is the named universe zero. A blank raw field on
    an eligible person is missing evidence however a producer filled the
    mapped wage, and is refused.
    """

    try:
        universe = resolve_acs_pums_earnings_universe(
            frame,
            columns=(US_ESI_PREMIUMS_WAGE_COLUMN,),
            person_scope=transferred,
            boundary="US ESI premium pool anchor wage evidence",
        )
    except ValueError as error:
        raise SourceRuntimeError(str(error)) from error
    rule = dict(universe.receipt["rules"][US_ESI_PREMIUMS_WAGE_COLUMN])
    missing = int(rule["in_universe_null_rows"]) + int(
        rule["raw_in_universe_null_rows"]
    )
    if missing:
        raise SourceRuntimeError(
            "US ESI premium pool anchor: transferred people the ACS asks for "
            f"wages lack them (in_universe_null_rows={rule['in_universe_null_rows']}, "
            f"raw_in_universe_null_rows={rule['raw_in_universe_null_rows']} under "
            f"{rule['rule_id']}). A missing wage is not a zero wage, even after a "
            "producer filled the mapped column."
        )
    return {
        key: rule[key]
        for key in (
            "rule_id",
            "eligible_acs_person_rows",
            "structurally_absent_person_rows",
            "mapped_universe_zero_rows",
        )
    }


def with_us_esi_premium_pool_anchor(frame: Frame) -> tuple[Frame, dict[str, object]]:
    """Hold a mixed frame's transferred employer premiums to the stage's scale.

    Runs once every row carries the stage's outputs: the stage derived them on
    the rows with raw ASEC fields, and a cross-source transfer filled the
    rest. Rows are told apart as ``allow_transferred_rows=True`` grades them
    (:func:`_raw_evidence_mask`). The source-derived rows are never
    rewritten. On the transferred rows it

    1. gives every support clone its clone-0 source record's draw, so a
       person carries one premium however the pool ordered its transfer and
       its clone;
    2. clears the outputs where that source record reports zero wages (the
       stage's universe is people employed by an employer); and
    3. scales the employer premiums by one factor so those rows carry the same
       weighted total per unit of household mass as the source-derived rows:
       ``source total / source mass x transferred mass``, with each side's
       household mass summed on its own.

    A transferred person's source record must report a wage. A missing wage
    is refused: it is not evidence of no wages.

    The frame-wide weighted employer premium then equals ``source total /
    share``, with ``share`` the source-derived rows' share of household mass,
    and each side carries it in proportion to household mass, so reweighting
    across sources downstream does not move the total. Transferred rows that
    hold no household mass have nothing to scale to and keep the factor at
    one. A frame with no transferred row is returned unchanged. Returns the
    frame and a receipt.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US ESI premium pool anchor requires the US schema.")
    person = frame.table("person")
    missing = [
        column
        for column in (*US_ESI_PREMIUMS_OUTPUT_COLUMNS, *_RAW_EVIDENCE_COLUMNS)
        if column not in person.columns
    ]
    if missing:
        raise SourceRuntimeError(
            f"US ESI premium pool anchor: the person table lacks {missing}; it "
            "needs the stage outputs on every row and the raw ASEC fields that "
            "mark the source-derived rows."
        )
    outputs = {
        column: person[column].to_numpy(dtype=np.float64)
        for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS
    }
    for column, values in outputs.items():
        if not np.isfinite(values).all() or (values < 0).any():
            raise SourceRuntimeError(
                f"US ESI premium pool anchor: {column} must be finite and "
                "nonnegative on every row; the transfer left a gap."
            )
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise SourceRuntimeError(
            "US ESI premium pool anchor requires finite nonnegative weights."
        )
    source = _raw_evidence_mask(person, allow_transferred_rows=True)
    transferred = ~source
    if not source.any():
        raise SourceRuntimeError(
            "US ESI premium pool anchor: no row carries the raw ASEC fields."
        )
    employer = outputs[US_ESI_EMPLOYER_PREMIUM_COLUMN]
    source_mass, transferred_mass = _household_masses(frame, source)
    share = source_mass / (source_mass + transferred_mass)
    source_total = _weighted(weights, employer, source)
    if not (source_mass > 0 and source_total > 0):
        raise SourceRuntimeError(
            "US ESI premium pool anchor: the source-derived rows hold no "
            "employer premium mass."
        )
    # Premium per unit of household mass on the source-derived rows, divided
    # out first so every intermediate stays on the scale of the result: any
    # finite weights whose correct totals are finite give finite targets.
    intensity = source_total / source_mass
    target = intensity * transferred_mass
    pool_target = source_total + target
    if not (
        np.isfinite(intensity) and np.isfinite(target) and np.isfinite(pool_target)
    ):
        raise SourceRuntimeError(
            "US ESI premium pool anchor: the employer premium target is not "
            "finite at these household weights."
        )
    receipt: dict[str, object] = {
        "source_household_mass_share": share,
        "source_household_mass": source_mass,
        "transferred_household_mass": transferred_mass,
        "source_rows": int(source.sum()),
        "transferred_rows": int(transferred.sum()),
        "source_employer_premium_total": source_total,
        "pool_employer_premium_target": pool_target,
        "wage_column": US_ESI_PREMIUMS_WAGE_COLUMN,
    }
    if not transferred.any():
        return frame, receipt | {
            "status": "no_transferred_rows",
            "employer_premium_total": source_total,
        }

    wage_evidence = _transferred_wage_evidence(frame, transferred)
    wages = _source_record_wages(person)
    unknown = transferred & ~np.isfinite(wages)
    if unknown.any():
        raise SourceRuntimeError(
            f"US ESI premium pool anchor: {int(unknown.sum())} transferred row(s) "
            f"have no finite {US_ESI_PREMIUMS_WAGE_COLUMN!r} on their source "
            "record. A missing wage is not a zero wage; map it, or zero it "
            "under a named universe rule, before the anchor."
        )
    # One premium per source person on the transferred side too.
    drawn = {
        column: np.where(transferred, _source_record_values(person, values), values)
        for column, values in outputs.items()
    }
    reset = {column: drawn[column] != outputs[column] for column in outputs}
    no_wages = transferred & ~(wages > 0)
    cleared = {column: no_wages & (values > 0) for column, values in drawn.items()}
    before = _weighted(
        weights, drawn[US_ESI_EMPLOYER_PREMIUM_COLUMN], transferred & ~no_wages
    )
    if target > 0 and not before > 0:
        raise SourceRuntimeError(
            "US ESI premium pool anchor: the transferred rows hold no employer "
            "premium mass on people with wages, so there is nothing to scale."
        )
    # Transferred rows without household mass have no total to be held to.
    factor = target / before if before > 0 else 1.0
    if not (np.isfinite(factor) and factor >= 0):
        raise SourceRuntimeError(
            "US ESI premium pool anchor: the transferred rows' scale factor "
            f"{factor!r} is not a finite nonnegative number."
        )
    receipt |= {
        "transferred_household_mass_share": transferred_mass
        / (source_mass + transferred_mass),
        "transferred_wage_evidence": wage_evidence,
        "transferred_rows_reset_to_source_record": {
            column: int(rows.sum()) for column, rows in reset.items()
        },
        "transferred_rows_without_source_wages": int(no_wages.sum()),
        "cleared_rows": {column: int(rows.sum()) for column, rows in cleared.items()},
        "cleared_weighted_total": {
            column: _weighted(weights, drawn[column], rows)
            for column, rows in cleared.items()
        },
        "transferred_employer_premium_total_before": before,
        "transferred_employer_premium_target": target,
        "scale_factor": factor,
    }
    settled = (
        not any(rows.any() for rows in reset.values())
        and not any(rows.any() for rows in cleared.values())
        and np.isclose(factor, 1.0, rtol=1e-12, atol=0.0)
    )
    if settled:
        # Already on the stage's scale: rerunning must not move a byte.
        return frame, receipt | {
            "status": "already_on_anchor" if target > 0 else "no_transferred_mass",
            "employer_premium_total": _weighted(weights, employer),
        }
    outputs = {column: values.copy() for column, values in drawn.items()}
    for values in outputs.values():
        values[no_wages] = 0.0
    outputs[US_ESI_EMPLOYER_PREMIUM_COLUMN][transferred] *= factor
    if not np.isfinite(outputs[US_ESI_EMPLOYER_PREMIUM_COLUMN]).all():
        raise SourceRuntimeError(
            "US ESI premium pool anchor: scaling left a transferred employer "
            "premium that is not finite."
        )
    total = _weighted(weights, outputs[US_ESI_EMPLOYER_PREMIUM_COLUMN])
    # Matching infinities would pass isclose, so a total must be finite first.
    if not (
        np.isfinite(total)
        and np.isclose(total, pool_target, rtol=_POOL_ANCHOR_RTOL, atol=0.0)
    ):
        raise SourceRuntimeError(
            f"US ESI premium pool anchor: the pool totals ${total / 1e9:,.6f}B "
            f"after scaling, not ${pool_target / 1e9:,.6f}B."
        )
    result = frame.with_columns("person", **outputs)
    return result, receipt | {"status": "scaled", "employer_premium_total": total}


def _weighted(
    weights: np.ndarray, values: np.ndarray, mask: np.ndarray | None = None
) -> float:
    if mask is None:
        return float(weights @ values)
    return float(weights[mask] @ values[mask])


def _clone_disagreements(person: pd.DataFrame, rows: np.ndarray) -> int:
    """Source persons among ``rows`` whose support clones disagree."""

    if not {"source_year", "source_household_id", "source_person_id"} <= set(
        person.columns
    ):
        return 0
    # A frame of source rows is read as it is, as a single-source frame is:
    # only a mixed frame is subset.
    if not rows.all():
        person = person.loc[rows]
    keys = _stable_person_keys(person)
    work = person[list(US_ESI_PREMIUMS_OUTPUT_COLUMNS)].copy()
    work["_key"] = keys.to_numpy()
    return int(
        work.groupby("_key", sort=False)[list(US_ESI_PREMIUMS_OUTPUT_COLUMNS)]
        .nunique()
        .gt(1)
        .any(axis=1)
        .sum()
    )


def _positive_share_and_mean(
    weights: np.ndarray, values: np.ndarray, rows: np.ndarray
) -> tuple[float, float]:
    """Weighted share of ``rows`` with a positive value, and its mean."""

    mass = float(weights[rows].sum())
    positive = rows & (values > 0)
    positive_mass = float(weights[positive].sum())
    return (
        positive_mass / mass if mass else 0.0,
        _weighted(weights, values, positive) / positive_mass if positive_mass else 0.0,
    )


def _refuse_overflowing_mixed_aggregates(*terms: tuple[str, float]) -> None:
    """Refuse a mixed frame whose weighted sums, or totals formed from them,
    run past the largest float.

    Finite nonnegative weights can still sum to infinity. Positive infinity
    passes a ``not x > 0`` check, and the shares formed from it come out zero
    or NaN, so this names each infinite term instead. Both gates record the
    refusal as red.
    """

    overflowing = [f"{label} ({value!r})" for label, value in terms if np.isinf(value)]
    if overflowing:
        raise SourceRuntimeError(
            "US ESI premium stage: on this mixed frame "
            f"{'; '.join(overflowing)} ran past the largest float, so the "
            "shares and ratios formed from it have no value."
        )


def _transferred_row_summary(
    frame: Frame,
    person: pd.DataFrame,
    weights: np.ndarray,
    employer: np.ndarray,
    source: np.ndarray,
) -> dict[str, object]:
    """How the rows without raw ASEC columns compare with the rows that have them."""

    transferred = ~source
    source_mass, transferred_mass = _household_masses(frame, source)
    # Each side's mass stays finite only up to the largest float, and their
    # sum can overflow while both sides stay finite.
    _refuse_overflowing_mixed_aggregates(
        ("the source-derived rows' household mass", source_mass),
        ("the transferred rows' household mass", transferred_mass),
        ("the two sides' household mass together", source_mass + transferred_mass),
    )
    share = source_mass / (source_mass + transferred_mass)
    source_total = _weighted(weights, employer, source)
    transferred_total = _weighted(weights, employer, transferred)
    # The premium totals read the person weights, which can overflow while
    # the household masses stay finite.
    _refuse_overflowing_mixed_aggregates(
        ("the source-derived rows' weighted employer premium", source_total),
        ("the transferred rows' weighted employer premium", transferred_total),
    )
    source_positive, source_mean = _positive_share_and_mean(weights, employer, source)
    positive, mean = _positive_share_and_mean(weights, employer, transferred)
    without_wages: int | None = None
    missing_wages: int | None = None
    if US_ESI_PREMIUMS_WAGE_COLUMN in person.columns:
        records = transferred
        if _PERSON_CLONE_INDEX_COLUMN in person.columns:
            records = transferred & pd.to_numeric(
                person[_PERSON_CLONE_INDEX_COLUMN], errors="coerce"
            ).eq(0).to_numpy(dtype=bool)
        wages = pd.to_numeric(
            person[US_ESI_PREMIUMS_WAGE_COLUMN], errors="coerce"
        ).to_numpy(dtype=np.float64, na_value=np.nan)
        held = records & (employer > 0)
        without_wages = int((held & np.isfinite(wages) & ~(wages > 0)).sum())
        missing_wages = int((held & ~np.isfinite(wages)).sum())
    clone_disagreements = 0
    if {_PERSON_SOURCE_ID_COLUMN, _PERSON_CLONE_INDEX_COLUMN} <= set(person.columns):
        clone_disagreements = int(
            pd.Series(employer[transferred])
            .groupby(person.loc[transferred, _PERSON_SOURCE_ID_COLUMN].to_numpy())
            .nunique()
            .gt(1)
            .sum()
        )
    # Transferred rows that hold no household mass cannot be compared.
    weighed = transferred_mass > 0
    # The source-derived rows' premium per unit of household mass. It rounds
    # to zero when their premium holders carry far less weight than the rest
    # of their side, and then, as when they hold no premium, there is no
    # ratio to grade.
    source_rate = source_total / source_mass if source_mass > 0 else 0.0
    return {
        "source_rows": int(source.sum()),
        "transferred_rows": int(transferred.sum()),
        "source_household_mass_share": share,
        "transferred_household_mass_share": transferred_mass
        / (source_mass + transferred_mass),
        # Absolute masses: a share can round to zero while its side holds mass,
        # so whether the transferred side is weighed is read from these.
        "source_household_mass": source_mass,
        "transferred_household_mass": transferred_mass,
        "transferred_clone_disagreement_source_records": clone_disagreements,
        "source_employer_premium_total": source_total,
        "transferred_employer_premium_total": transferred_total,
        "source_employer_premium_positive_share": source_positive,
        "transferred_employer_premium_positive_share": positive,
        "source_employer_premium_mean_per_positive_person": source_mean,
        "transferred_employer_premium_mean_per_positive_person": mean,
        "transferred_to_source_positive_share_ratio": (
            positive / source_positive if weighed and source_positive else float("nan")
        ),
        "transferred_to_source_mean_ratio": (
            mean / source_mean if weighed and source_mean else float("nan")
        ),
        "transferred_to_source_band": list(_TRANSFERRED_TO_SOURCE_BAND),
        "transferred_to_source_per_household_mass_ratio": (
            (transferred_total / transferred_mass) / source_rate
            if source_rate and weighed
            else float("nan")
        ),
        "transferred_per_household_mass_band": list(_TRANSFERRED_PER_MASS_BAND),
        # Recorded, not gated: later stages may rewrite wages. The pool anchor
        # enforces both when the pool is built.
        "transferred_source_records_with_premium_and_no_wages": without_wages,
        "transferred_source_records_with_premium_and_missing_wages": missing_wages,
    }


def _refuse_unusable_source_anchor_evidence(
    *,
    source_household_mass: float,
    raw_anchor_total: float,
    raw_universe_total: float,
    raw_positive_weight: float,
    employed_share: float,
) -> None:
    """Refuse a mixed frame whose source-derived rows cannot anchor the rest.

    A mixed frame's anchor-universe total prices the transferred rows' column
    at the source-derived rows' employed share of the anchor universe, and
    the raw mean divides by their weight. Both need source-derived rows that
    hold household mass, policyholders among them with a weighted MEPS-IC
    employer share, and employed ones with a positive part of it, large
    enough that their share of the whole does not round to zero. Without
    that weighted evidence there is no total to compare, so the frame is
    refused here and both gates record the refusal as a red verdict. A total
    that ran past the largest float would pass the checks below as positive
    infinity, so this refuses it first, by name.
    """

    _refuse_overflowing_mixed_aggregates(
        (
            "the source-derived rows' policyholders' weighted MEPS-IC employer share",
            raw_anchor_total,
        ),
        (
            "their employed policyholders' weighted MEPS-IC employer share",
            raw_universe_total,
        ),
        (
            "their employed policyholders' weight with a positive share",
            raw_positive_weight,
        ),
    )
    gaps = [
        reason
        for unusable, reason in (
            (
                not source_household_mass > 0,
                f"hold no household mass ({source_household_mass!r})",
            ),
            (
                not raw_anchor_total > 0,
                "give their policyholders no weighted MEPS-IC employer share "
                f"({raw_anchor_total!r})",
            ),
            (
                not (raw_universe_total > 0 and raw_positive_weight > 0),
                "give their employed policyholders no weighted MEPS-IC employer "
                f"share ({raw_universe_total!r} over weight {raw_positive_weight!r})",
            ),
            (
                raw_anchor_total > 0
                and raw_universe_total > 0
                and not employed_share > 0,
                "give their employed policyholders a part of the policyholders' "
                "weighted MEPS-IC employer share that rounds to zero "
                f"({raw_universe_total!r} of {raw_anchor_total!r})",
            ),
        )
        if unusable
    ]
    if gaps:
        raise SourceRuntimeError(
            "US ESI premium stage: the source-derived rows of this mixed frame "
            f"{'; they '.join(gaps)}. Their weighted raw ASEC fields are what "
            "the rows without them are priced against, so there is no "
            "anchor-universe total to grade."
        )


def us_esi_anchor_missing_columns(columns: Iterable[str]) -> tuple[str, ...]:
    """The columns the anchor-universe total reads that ``columns`` lacks.

    ``columns`` names a file's person and household columns: the stage's
    premium column, the raw ASEC fields and the State. A file from before the
    stage lacks them, so BEA's total can't be measured on it.
    """

    stored = set(columns)
    return tuple(
        column
        for column in (
            US_ESI_EMPLOYER_PREMIUM_COLUMN,
            *US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS,
        )
        if column not in stored
    )


def _anchor_universe_shares(
    frame: Frame,
) -> tuple[_EsiCodes, np.ndarray, np.ndarray]:
    """Codes, raw employer share and stored premium of each person."""

    person = frame.table("person")
    if US_ESI_EMPLOYER_PREMIUM_COLUMN not in person.columns:
        raise SourceRuntimeError(
            f"US ESI premium total: the person table lacks "
            f"{US_ESI_EMPLOYER_PREMIUM_COLUMN!r}."
        )
    codes, raw, _premium, _contribution = _person_raw_shares(_person_with_state(frame))
    employer = person[US_ESI_EMPLOYER_PREMIUM_COLUMN].to_numpy(dtype=np.float64)
    return codes, raw, employer


def _scale_factor(codes: _EsiCodes, raw: np.ndarray, employer: np.ndarray) -> float:
    priced = codes.universe & (raw > 0)
    factor = (
        float(employer[priced].sum() / raw[priced].sum()) if priced.any() else np.nan
    )
    if not (np.isfinite(factor) and factor > 0):
        raise SourceRuntimeError(
            "US ESI premium total: no employed policyholder's premium gives the "
            "scale factor."
        )
    return factor


def us_esi_anchor_scale_factor(frame: Frame) -> float:
    """The stage's one scale factor, read back from the premium column.

    The signal gate proves that every premium is one common multiple of its
    MEPS-IC share, so the factor doesn't depend on the weights. A caller that
    prices a file in parts reads it from the whole file, because a part may
    hold no employed policyholder. Refuses (``SourceRuntimeError``) a frame
    without the columns, or without an employed policyholder who has a premium.
    """

    return _scale_factor(*_anchor_universe_shares(frame))


def us_esi_anchor_universe_premiums(
    frame: Frame, *, scale_factor: float | None = None
) -> np.ndarray:
    """Each person's part of the total the anchor gate holds to BEA.

    The national calibration target of BEA NIPA 7.8 line 17 sums these values
    (microcosm#2345). BEA counts every policyholder, so a policyholder's value
    is their MEPS-IC employer share times the stage's scale factor, in or out
    of the column's universe, and everyone else's is zero. Who counts and each
    share come from :func:`_person_raw_shares`, which
    :func:`us_esi_premiums_summary` reads too, so at any household weights the
    weighted sum is the ``anchor_universe_employer_total`` that
    :func:`us_esi_premiums_anchor_gate` grades. The factor doesn't depend on
    the weights, so the total is linear in them, as a target must be.

    ``scale_factor`` is the whole file's (:func:`us_esi_anchor_scale_factor`)
    when ``frame`` is a part of one. Without it, the frame's own is read.

    Refuses (``SourceRuntimeError``) a frame with no such value for each
    person: one without the column or the raw ASEC fields, one that holds rows
    a transfer filled, whose total takes the CPS rows' weighted employed share,
    and, without ``scale_factor``, one whose policyholders carry a share while
    no employed policyholder gives the factor.
    """

    codes, raw, employer = _anchor_universe_shares(frame)
    if not raw.any():
        return raw
    if scale_factor is None:
        scale_factor = _scale_factor(codes, raw, employer)
    return raw * scale_factor


def us_esi_premiums_summary(
    frame: Frame, *, allow_transferred_rows: bool = False
) -> dict[str, object]:
    """Weighted ESI premium lineage and structure, for gates and manifests.

    It recomputes the raw MEPS-IC shares from the raw ASEC columns, so the
    scale factor, the anchor-universe total and every structural zero are
    checked against the cells rather than trusted. A frame that lacks those
    columns gets the column totals only, with ``source_columns_missing``
    naming what is absent; both gates fail on it.

    By default every row must carry the raw columns. With
    ``allow_transferred_rows`` a frame may also hold rows a transfer filled
    (:func:`_raw_evidence_mask`). The recomputation then covers the CPS rows,
    the transferred rows are summarized against them, and
    ``anchor_universe_employer_total`` adds the transferred column at the CPS
    rows' employed share of the anchor universe: those rows have no
    policyholder flag to price the other policyholders from. A mixed frame
    whose CPS rows hold no household mass, or give their policyholders or
    their employed policyholders no weighted MEPS-IC share (or the employed a
    part of it that rounds to zero), has no such total and is refused
    (``SourceRuntimeError``), which both gates record as red. So is a mixed
    frame with a weighted sum that runs past the largest float: household
    mass on either side or both together, the employer premium on either
    side or both together, the anchor-universe total formed from it, or the
    CPS rows' MEPS-IC share or the weight of their employed policyholders
    with a positive share.
    When every row is a CPS row, every figure is computed as for a
    single-source frame.
    """

    person = frame.table("person")
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    employer = person[US_ESI_EMPLOYER_PREMIUM_COLUMN].to_numpy(dtype=np.float64)
    positive = employer > 0
    total_weight = float(weights.sum())
    holders = float(weights[positive].sum())
    person = _person_with_state(frame)
    source_columns_missing = [
        column
        for column in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS
        if column not in person.columns
    ]
    source = (
        np.ones(len(person), dtype=bool)
        if source_columns_missing
        else _raw_evidence_mask(person, allow_transferred_rows=allow_transferred_rows)
    )
    summary: dict[str, object] = {
        "employer_premium_total": _weighted(weights, employer),
        "employer_premium_positive_persons": holders,
        "employer_premium_mean_per_positive_person": (
            _weighted(weights, employer, positive) / holders if holders else 0.0
        ),
        "employer_premium_positive_share": holders / total_weight
        if total_weight
        else 0.0,
        "nonfinite_rows": int((~np.isfinite(employer)).sum()),
        "negative_rows": int((employer < 0).sum()),
        "clone_disagreement_source_persons": _clone_disagreements(person, source),
        "anchor": dict(EMPLOYER_PREMIUM_ANCHOR),
        "cross_check": dict(EMPLOYER_PREMIUM_CROSS_CHECK),
        "cells_sha256": _CELLS_SHA256,
        "source_columns_missing": source_columns_missing,
    }
    if source_columns_missing:
        return summary
    mixed = not source.all()
    transferred_total = 0.0
    # Only a mixed frame is subset by ``source``; a frame of CPS rows keeps its
    # own arrays, as a single-source frame does. No in-process test can see
    # this part of the guard, because an all-True subset holds the same values
    # in the same order: it holds by construction, not by a test.
    if mixed:
        summary |= _transferred_row_summary(frame, person, weights, employer, source)
        transferred_total = float(summary["transferred_employer_premium_total"])
        # Everything below is over the source-derived rows.
        person = person.loc[source].reset_index(drop=True)
        weights, employer = weights[source], employer[source]
        positive = employer > 0
    codes, raw, premium, contribution = _person_raw_shares(person)
    universe = codes.universe
    holder = codes.policyholder
    other = holder & ~universe
    raw_positive = universe & (raw > 0)
    raw_universe_total = _weighted(weights, raw, universe)
    raw_anchor_total = _weighted(weights, raw)
    employed_share = (
        raw_universe_total / raw_anchor_total if raw_anchor_total else float("nan")
    )
    if mixed:
        _refuse_unusable_source_anchor_evidence(
            source_household_mass=float(summary["source_household_mass"]),
            raw_anchor_total=raw_anchor_total,
            raw_universe_total=raw_universe_total,
            raw_positive_weight=float(weights[raw_positive].sum()),
            employed_share=employed_share,
        )
        scale = (
            _weighted(weights, employer) / raw_universe_total
            if raw_universe_total
            else float("nan")
        )
        anchor_universe_total = scale * raw_anchor_total + (
            transferred_total / employed_share if transferred_total else 0.0
        )
        # Each side's premium total was refused above if it overflowed; their
        # sum, and the anchor-universe total that divides it by the employed
        # share, can still overflow while both stay finite.
        _refuse_overflowing_mixed_aggregates(
            (
                "the weighted employer premium of both kinds of row together",
                float(summary["employer_premium_total"]),
            ),
            ("the anchor-universe employer total", anchor_universe_total),
        )
        other_policyholder_total = anchor_universe_total - float(
            summary["employer_premium_total"]
        )
    else:
        # Every row is a CPS row: a single-source frame's expressions, on the
        # frame's own arrays.
        scale = (
            summary["employer_premium_total"] / raw_universe_total
            if raw_universe_total
            else float("nan")
        )
        anchor_universe_total = scale * raw_anchor_total
        other_policyholder_total = scale * (raw_anchor_total - raw_universe_total)
    by_tier = {
        tier: _weighted(weights, employer, universe & (codes.tier == code))
        for code, tier in _TIER_BY_CODE.items()
    }
    by_sector = {
        "private": _weighted(
            weights, employer, np.isin(codes.sector, _PRIVATE_EMPLOYER_CODES)
        ),
        "federal": _weighted(weights, employer, codes.sector == _FEDERAL),
        "state_and_local": _weighted(
            weights,
            employer,
            np.isin(codes.sector, [_STATE_GOVERNMENT, _LOCAL_GOVERNMENT]),
        ),
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(
            raw_positive, employer / np.where(raw_positive, raw, 1.0), np.nan
        )
    # MEPS-IC's published employer mean of a cell is premium less average
    # contribution over every enrollee the employer pays for.
    employer_pays = universe & np.isin(codes.hipaid, [_PAYS_ALL, _PAYS_SOME])
    published = _weighted(weights, premium - contribution, employer_pays)
    summary |= {
        "weighted_policyholders": float(weights[holder].sum()),
        "weighted_employed_policyholders": float(weights[universe].sum()),
        "weighted_employed_policyholders_by_payment": {
            name: float(weights[universe & (codes.hipaid == code)].sum())
            for name, code in (
                ("all", _PAYS_ALL),
                ("some", _PAYS_SOME),
                ("none", _PAYS_NONE),
            )
        },
        "weighted_other_policyholders": float(weights[other].sum()),
        "weighted_other_policyholders_with_employer_share": float(
            weights[other & (raw > 0)].sum()
        ),
        "raw_employer_share_total": raw_universe_total,
        "raw_anchor_universe_total": raw_anchor_total,
        "raw_employer_share_mean_per_positive_person": (
            _weighted(weights, raw, raw_positive) / float(weights[raw_positive].sum())
            if raw_positive.any()
            else 0.0
        ),
        "raw_employer_share_band": list(_RAW_MEAN_BAND),
        "raw_over_published_employer_mean": (
            _weighted(weights, raw, employer_pays) / published
            if published
            else float("nan")
        ),
        "scale_factor": scale,
        "scale_factor_spread": (
            float(np.nanmax(ratio) - np.nanmin(ratio)) if raw_positive.any() else 0.0
        ),
        "anchor_universe_employer_total": anchor_universe_total,
        "other_policyholder_employer_total": other_policyholder_total,
        "employed_share_of_anchor_universe": employed_share,
        "employer_premium_by_tier": by_tier,
        "employer_premium_by_sector": by_sector,
        "employer_premium_outside_universe_rows": int((positive & ~universe).sum()),
        "employer_premium_where_employer_pays_none_rows": int(
            (positive & (codes.hipaid == _PAYS_NONE)).sum()
        ),
        "employer_premium_without_raw_share_rows": int(
            (positive & ~raw_positive).sum()
        ),
        "meps_ic_private_active_employer_total": (
            meps_ic_private_active_employer_totals(load_meps_ic_esi_premium_cells())
        ),
    }
    return summary


def _missing_source_failure(missing: list[str], consequence: str) -> str:
    return (
        f"assignment provenance incomplete: the person table lacks {missing}, so "
        f"{consequence}. Rebuild the base with the meps_esi_premiums stage; a "
        "release must carry the raw ASEC coverage columns the assignment read."
    )


def us_esi_premiums_signal_gate(
    frame: Frame, *, allow_transferred_rows: bool = False
) -> GateResult:
    """Structure and scale-invariant signal of the ESI employer premium input.

    Holds on any frame size (smoke builds included). It proves every positive
    value sits in the employed-policyholder universe and equals one common
    multiple of its MEPS-IC cell. Those proofs read the raw ASEC columns, so a
    frame without them fails: it cannot be certified.

    ``allow_transferred_rows`` goes to :func:`us_esi_premiums_summary`. With
    it, the proofs cover the CPS rows of a mixed frame, and the rows a
    transfer filled must carry the premium too, with a weighted positive share
    and mean within ``_TRANSFERRED_TO_SOURCE_BAND`` of the CPS rows'.
    """

    person = frame.table("person")
    missing = [
        column
        for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS
        if column not in person.columns
    ]
    if missing:
        return GateResult(
            name="esi_premiums_signal",
            passed=False,
            failures=tuple(f"person column missing: {column}." for column in missing),
            details={"missing": missing},
        )
    try:
        summary = us_esi_premiums_summary(
            frame, allow_transferred_rows=allow_transferred_rows
        )
    except SourceRuntimeError as exc:
        return GateResult(
            name="esi_premiums_signal",
            passed=False,
            failures=(str(exc),),
            details={"structural_error": str(exc)},
        )
    failures: list[str] = []
    if summary["source_columns_missing"]:
        failures.append(
            _missing_source_failure(
                list(summary["source_columns_missing"]),
                "the universe, payment-status and MEPS-IC cell checks did not run",
            )
        )
    for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS:
        if person[column].dropna().nunique() < 2:
            failures.append(f"{column}: constant column — zero mass or no signal.")
    for key, label in (
        ("nonfinite_rows", "non-finite value(s)"),
        ("negative_rows", "negative value(s)"),
        ("clone_disagreement_source_persons", "support-clone disagreement(s)"),
        (
            "transferred_clone_disagreement_source_records",
            "support-clone disagreement(s) on the rows without raw ASEC columns",
        ),
        (
            "employer_premium_outside_universe_rows",
            "employer premium(s) outside employed policyholders",
        ),
        (
            "employer_premium_where_employer_pays_none_rows",
            "employer premium(s) where the employer pays none",
        ),
        (
            "employer_premium_without_raw_share_rows",
            "employer premium(s) with no MEPS-IC share",
        ),
    ):
        count = int(summary.get(key, 0))
        if count:
            failures.append(f"ESI premiums: {count} {label}.")
    share = float(summary["employer_premium_positive_share"])
    low, high = _POSITIVE_SHARE_BAND
    if not low <= share <= high:
        failures.append(
            f"employer premium positive share {share:.4f} outside [{low}, {high}]."
        )
    if float(summary.get("transferred_household_mass", 0.0)) > 0:
        low, high = _TRANSFERRED_TO_SOURCE_BAND
        for key, label in (
            ("transferred_to_source_positive_share_ratio", "positive share"),
            ("transferred_to_source_mean_ratio", "mean per positive person"),
        ):
            ratio = float(summary[key])
            if not low <= ratio <= high:
                failures.append(
                    f"employer premium {label} on the rows without raw ASEC "
                    f"columns is {ratio:.3f} times the source-derived rows', "
                    f"outside [{low}, {high}]."
                )
    if "raw_employer_share_mean_per_positive_person" in summary:
        mean = float(summary["raw_employer_share_mean_per_positive_person"])
        low, high = _RAW_MEAN_BAND
        if not low <= mean <= high:
            failures.append(
                f"raw MEPS-IC employer share per holder ${mean:,.0f} outside "
                f"[${low:,.0f}, ${high:,.0f}]: the cell table's units are broken."
            )
        # Relative to the factor: a float32 round trip leaves ~1e-7.
        spread = float(summary["scale_factor_spread"])
        if spread > 1e-6 * float(summary["scale_factor"]):
            failures.append(
                f"employer premiums are not one common multiple of their MEPS-IC "
                f"cells (scale-factor spread {spread:.3g})."
            )
    return GateResult(
        name="esi_premiums_signal",
        passed=not failures,
        failures=tuple(failures),
        details=summary,
    )


def us_esi_premiums_anchor_gate(
    frame: Frame, *, time_period: int, allow_transferred_rows: bool = False
) -> GateResult:
    """Hold a release's weighted ESI employer premium total to its anchor.

    Runs on the calibrated export (dense and sparse). The anchor, BEA NIPA
    7.8 line 17, counts employer contributions for every policyholder, so the
    gate compares the anchor-universe total: the column (employed
    policyholders) plus the same scale factor applied to the other
    policyholders' MEPS-IC shares, recomputed from the raw ASEC columns at the
    frame's weights. It fails when the column is absent or zero-mass, when
    the raw columns are absent, when that total leaves
    ±``ANCHOR_RELATIVE_TOLERANCE`` of the anchor for ``time_period``, or when
    the employed share of it leaves its band. CMS NHE Table 24 and MEPS-IC's
    own private-sector enrollment total are recorded beside the verdict, not
    gated.

    ``allow_transferred_rows`` goes to :func:`us_esi_premiums_summary`. With
    it, a mixed frame carries the raw columns on its CPS rows only. Its
    anchor-universe total is theirs plus the transferred rows' column at the
    CPS rows' employed share, and the gate also fails when the transferred
    rows' column per unit of household mass leaves
    ``_TRANSFERRED_PER_MASS_BAND`` of the CPS rows', because the total then
    rests on halves that no longer compare. CPS rows without the weighted
    evidence that total needs fail it as a refusal. The private-sector
    cross-check is scaled by the CPS rows' share of household mass. When that
    share rounds to zero, or the CPS rows' sector total or the scaled total is
    not finite, it is recorded without a value and with an ``unavailable``
    reason that names which.
    """

    person = frame.table("person")
    missing = [
        column
        for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS
        if column not in person.columns
    ]
    if missing:
        return GateResult(
            name="esi_premiums_anchor",
            passed=False,
            failures=tuple(f"person column missing: {column}." for column in missing),
            details={"missing": missing},
        )
    try:
        summary = us_esi_premiums_summary(
            frame, allow_transferred_rows=allow_transferred_rows
        )
    except SourceRuntimeError as exc:
        return GateResult(
            name="esi_premiums_anchor",
            passed=False,
            failures=(str(exc),),
            details={"structural_error": str(exc)},
        )
    employer_total = float(summary["employer_premium_total"])
    year = str(int(time_period))
    failures: list[str] = []
    details: dict[str, object] = {
        "time_period": int(time_period),
        "employer_premium_total": employer_total,
        "employer_premium_positive_persons": summary[
            "employer_premium_positive_persons"
        ],
        "employer_premium_mean_per_positive_person": summary[
            "employer_premium_mean_per_positive_person"
        ],
        "relative_tolerance": ANCHOR_RELATIVE_TOLERANCE,
        "anchor": dict(EMPLOYER_PREMIUM_ANCHOR),
        "cross_check": dict(EMPLOYER_PREMIUM_CROSS_CHECK),
    }
    if not employer_total > 0:
        failures.append(f"{US_ESI_EMPLOYER_PREMIUM_COLUMN}: zero weighted mass.")
    anchor = EMPLOYER_PREMIUM_ANCHOR["values"].get(year)
    if anchor is None:
        failures.append(f"no BEA NIPA 7.8 line 17 anchor for {year}.")
    if summary["source_columns_missing"]:
        failures.append(
            _missing_source_failure(
                list(summary["source_columns_missing"]),
                "the anchor-universe total (every policyholder) cannot be computed",
            )
        )
    else:
        universe_total = float(summary["anchor_universe_employer_total"])
        employed_share = float(summary["employed_share_of_anchor_universe"])
        details |= {
            key: summary[key]
            for key in (
                "anchor_universe_employer_total",
                "other_policyholder_employer_total",
                "employed_share_of_anchor_universe",
                "scale_factor",
                "weighted_policyholders",
                "weighted_employed_policyholders",
                "weighted_other_policyholders",
                "employer_premium_by_sector",
            )
        }
        if not np.isfinite(universe_total):
            failures.append(
                "the anchor-universe employer total is not finite: no employed "
                "policyholder carries a MEPS-IC share to recover the scale from."
            )
        elif anchor is not None:
            relative = universe_total / float(anchor) - 1.0
            details |= {"anchor_value": float(anchor), "relative_error": relative}
            if abs(relative) > ANCHOR_RELATIVE_TOLERANCE:
                failures.append(
                    "employer premiums over every policyholder total "
                    f"${universe_total / 1e9:,.1f}B, {relative:+.1%} from BEA NIPA 7.8 "
                    f"line 17 ${float(anchor) / 1e9:,.1f}B ({year}); tolerance "
                    f"±{ANCHOR_RELATIVE_TOLERANCE:.0%}."
                )
        low, high = _EMPLOYED_SHARE_BAND
        details["employed_share_band"] = [low, high]
        if not low <= employed_share <= high:
            failures.append(
                f"employed policyholders carry {employed_share:.4f} of the "
                f"anchor-universe employer total, outside [{low}, {high}]."
            )
        if "transferred_rows" in summary:
            details |= {
                key: summary[key]
                for key in (
                    "source_rows",
                    "transferred_rows",
                    "source_household_mass_share",
                    "transferred_household_mass_share",
                    "source_household_mass",
                    "transferred_household_mass",
                    "source_employer_premium_total",
                    "transferred_employer_premium_total",
                    "transferred_to_source_per_household_mass_ratio",
                    "transferred_per_household_mass_band",
                )
            }
            details["anchor_universe_assumption"] = (
                "rows without raw ASEC columns carry the source-derived rows' "
                "employed share of the anchor universe"
            )
            ratio = float(summary["transferred_to_source_per_household_mass_ratio"])
            low, high = _TRANSFERRED_PER_MASS_BAND
            weighed = float(summary["transferred_household_mass"]) > 0
            if weighed and not low <= ratio <= high:
                failures.append(
                    "rows without raw ASEC columns carry "
                    f"{ratio:.3f} times the source-derived rows' employer "
                    f"premium per unit of household mass, outside [{low}, {high}]."
                )
        nhe = EMPLOYER_PREMIUM_CROSS_CHECK["values"].get(year)
        if nhe is not None and np.isfinite(universe_total):
            details["cross_check_ratio"] = universe_total / float(nhe)
        active = dict(summary["meps_ic_private_active_employer_total"])
        if year in active:
            private = float(dict(summary["employer_premium_by_sector"])["private"])
            unavailable: str | None = None
            if "transferred_rows" in summary:
                # The sector split reads the raw columns, so in a mixed frame it
                # covers the source-derived rows; their share of household mass
                # scales it to the population. That share can round to zero
                # while those rows hold mass, and then scales nothing. The
                # cross-check is recorded, not gated, so when the scaled total
                # has no finite value it goes without one, naming the term at
                # fault, rather than divide by zero.
                share = float(summary["source_household_mass_share"])
                causes = []
                if not np.isfinite(private):
                    causes.append(
                        "the source-derived rows' private-sector employer total "
                        f"({private!r}) is not finite"
                    )
                if not share > 0:
                    causes.append(
                        "the source-derived rows' share of household mass "
                        f"({share!r}) is not a positive number, so it scales "
                        "nothing"
                    )
                if not causes:
                    scaled = private / share
                    if not np.isfinite(scaled):
                        causes.append(
                            "the source-derived rows' private-sector employer "
                            f"total ({private!r}) over their share of household "
                            f"mass ({share!r}) is not finite"
                        )
                    private = scaled
                if causes:
                    private = float("nan")
                    unavailable = "; ".join(causes)
            cross_check: dict[str, object] = {
                "meps_ic_private_active_employer_total": active[year],
                "employer_premium_private_sector": private,
                "ratio": private / active[year],
            }
            if unavailable is not None:
                cross_check["unavailable"] = unavailable
            details["private_active_cross_check"] = cross_check
    return GateResult(
        name="esi_premiums_anchor",
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )
