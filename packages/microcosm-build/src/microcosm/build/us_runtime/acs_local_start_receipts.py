"""Start receipts of the ACS local staging, by spine and by state (#2022).

The legacy staging tool (``tools/_legacy/build_us_acs_multispine_base.py``)
records these receipts in its summary after the staging H5 is written, and
``tools/us_acs_staging_start_receipts.py`` computes the same receipts from a
staging H5 already on disk. They are recorded, never graded, and the local
release never requires them.

Every block is computed on plain tables (person, tax unit, household) with
the household weights and the person spine tag, and no engine runs:

1. **Transferred inputs**, per spine and per state and spine: for each tax
   input, itemized component and retirement deferral, the rows, the weighted
   non-zero share of persons aged 15 and over, the weighted total, the
   weighted mean among non-zero amounts and the weighted number of tax units
   whose members' amounts sum to non-zero.
2. **Survey answers on ACS rows** (INTP, RETP and SSP, times ADJINC), over
   the nation and by state, beside each spine's sum of the donor leaves the
   shared transfer pairs with each answer.
3. **Tax-unit structure**, per spine and per state and spine: tax units per
   person, dependents per tax unit, persons by tax-unit role, tax units by
   filing status and by the voluntary-filing input, and persons by
   relationship group with their tax-unit roles.
4. **People without an SSN** (``ssn_card_type`` ``NONE``), per spine and per
   state and spine.
5. **Top-coded incomes on ACS rows**, over the nation and by state: persons
   at the state's highest positive value where two or more persons share it.
   Census PUMS replaces top-coded amounts by the state mean of the amounts it
   top-codes, so a shared highest value marks them. This is a detection
   rule, not a flag the Census publishes.
6. **Districts**: one line per congressional district and spine with the
   households, their weight, the Kish effective sample size over rows and
   over distinct source households (by the pre-clone source ID, which a
   donor household's support clones share), and the spine's share of the
   district's weight.

Weights are the staging household weights (a person and a tax unit take
their household's), so each spine's totals are at its pooled scale. Every
count of persons or tax units comes with the rows and the distinct
households behind it, so a reader can leave out a class that rests on few
households. The ACS asks no income item under 15: shares are of persons aged
15 and over with a value, while totals and tax-unit counts include every age.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_local_weeks_deferrals import (
    ACS_LOCAL_RETIREMENT_DEFERRAL_COLUMNS,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import (
    ACS_INCOME_UNIVERSE_MIN_AGE,
    ACS_TRANSFER_SURVEY_COMPONENT_INPUTS,
    acs_transfer_execution_contract_identity,
)
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.support_provenance import support_source_id_column
from microcosm.build.us_runtime.voluntary_filing import (
    US_VOLUNTARY_FILING_OUTPUT_COLUMNS,
)

ACS_LOCAL_START_RECEIPTS_KEY = "acs_local_start_receipts"
ACS_LOCAL_START_RECEIPTS_ISSUE = "microcosm#2022"
ACS_LOCAL_START_RECEIPTS_SCHEMA_VERSION = 1
#: Shares are of persons at or over this age: the ACS income universe.
ACS_LOCAL_START_RECEIPT_MIN_AGE = ACS_INCOME_UNIVERSE_MIN_AGE

#: Block 1: the transferred tax inputs, in the order they are reported.
ACS_LOCAL_START_RECEIPT_INPUTS: tuple[str, ...] = (
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
    "short_term_capital_gains",
    "long_term_capital_gains_before_response",
    "non_sch_d_capital_gains",
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "taxable_federal_pension_income",
    "tax_exempt_public_pension_income",
    "taxable_ira_distributions",
    "social_security_retirement",
    "social_security_disability",
    "social_security_dependents",
    "social_security_survivors",
    "rental_income",
    "farm_rent_income",
    "estate_income",
    "partnership_income",
    "s_corp_income",
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
    "bank_account_assets",
    "stock_assets",
    "bond_assets",
    # The itemized components the shared transfer draws.
    "home_mortgage_interest",
    "charitable_cash_donations",
    "charitable_non_cash_donations",
    "health_insurance_premiums_without_medicare_part_b",
    "other_medical_expenses",
    "over_the_counter_health_expenses",
    # The retirement deferrals the local weeks-and-deferrals pass stages.
    *ACS_LOCAL_RETIREMENT_DEFERRAL_COLUMNS,
)

#: Block 2: the ACS survey answers the shared combined predictors read, by
#: the PUMS item behind each.
ACS_LOCAL_START_RECEIPT_SURVEY_ITEMS: dict[str, str] = {
    "acs_interest_dividend_rental_income": "INTP",
    "acs_retirement_income": "RETP",
    "acs_social_security_income": "SSP",
}

#: Block 5: the raw PUMS items read for top-coding, on ACS rows only.
ACS_LOCAL_START_RECEIPT_TOP_CODED_ITEMS: tuple[str, ...] = (
    "WAGP",
    "SEMP",
    "INTP",
    "RETP",
    "SSP",
)
ACS_LOCAL_START_RECEIPT_TOP_CODE_RULE = (
    "detection rule, not a published flag: on the ACS rows of one state, the "
    "persons at the highest positive value of the item when two or more "
    "persons share that value (Census PUMS replaces top-coded amounts by the "
    "state mean of the amounts it top-codes); a state whose highest value "
    "rests on one person counts none"
)

#: Block 4: the person column and value marking a person without an SSN.
ACS_LOCAL_START_RECEIPT_SSN_COLUMN = "ssn_card_type"
ACS_LOCAL_START_RECEIPT_NO_SSN_VALUE = "NONE"

#: Block 3: the CPS relationship recode (``A_EXPRRP``). Both spines carry it,
#: as tax-unit construction requires it on every person row; the ACS loader
#: maps RELSHIPP onto it. Its code 13 joins unmarried partners and roommates.
ACS_LOCAL_START_RECEIPT_RELATIONSHIP_COLUMN = "A_EXPRRP"
_RELATIONSHIP_CODES: dict[str, tuple[int, ...]] = {
    "head": (1, 2),
    "spouse": (3, 4),
    "partner_or_roommate": (13,),
    "other_relative": (7, 8, 9, 10),
    "nonrelative": (11, 12, 14),
}
_CHILD_OF_HEAD_CODES: tuple[int, ...] = (5,)
#: Children of the head by age: 0 to 18, 19 to 23, 24 and over.
_CHILD_AGE_BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("child_of_head_0_to_18", 0, 18),
    ("child_of_head_19_to_23", 19, 23),
    ("child_of_head_24_and_over", 24, None),
)
ACS_LOCAL_START_RECEIPT_RELATIONSHIP_GROUPS: tuple[str, ...] = (
    "head",
    "spouse",
    "partner_or_roommate",
    *(name for name, _low, _high in _CHILD_AGE_BANDS),
    "other_relative",
    "nonrelative",
    "unknown",
)
ACS_LOCAL_START_RECEIPT_TAX_UNIT_ROLES: tuple[str, ...] = (
    "HEAD",
    "SPOUSE",
    "DEPENDENT",
)
ACS_LOCAL_START_RECEIPT_FILING_STATUSES: tuple[str, ...] = (
    "JOINT",
    "HEAD_OF_HOUSEHOLD",
    "SINGLE",
    "SEPARATE",
    "SURVIVING_SPOUSE",
)
#: Block 3: the tax-unit voluntary-filing input the local lane stages on ACS
#: tax units, which the engine's filer rule reads.
ACS_LOCAL_START_RECEIPT_VOLUNTARY_FILING_COLUMN = US_VOLUNTARY_FILING_OUTPUT_COLUMNS[0]
#: Block 6: the household's congressional district, assigned on both spines.
ACS_LOCAL_START_RECEIPT_DISTRICT_COLUMN = "congressional_district_geoid"
_ROLE_COLUMN = "tax_unit_role_input"
_FILING_STATUS_COLUMN = "filing_status_input"
_MISSING_LABEL = "missing"
_PERSON_REQUIRED = ("person_household_id", "person_tax_unit_id", "age")
_HOUSEHOLD_REQUIRED = ("household_id", "state_fips")
_TAX_UNIT_REQUIRED = ("tax_unit_id",)
_GROUPINGS = ("by_spine", "by_state_and_spine")


def acs_local_start_receipt_columns() -> dict[str, tuple[str, ...]]:
    """The columns of each entity table the receipts read, by entity.

    A reader of a staging H5 reads these where the table has them. The
    receipts record an absent optional column; only the links, the age, the
    state and the person spine tag are required. The household pre-clone
    source ID is read only to count distinct source households per district.
    """

    components = tuple(
        leaf for leaves in _survey_answer_components().values() for leaf in leaves
    )
    person = tuple(
        dict.fromkeys(
            (
                *_PERSON_REQUIRED,
                spine_column("person"),
                _ROLE_COLUMN,
                ACS_LOCAL_START_RECEIPT_RELATIONSHIP_COLUMN,
                ACS_LOCAL_START_RECEIPT_SSN_COLUMN,
                *ACS_LOCAL_START_RECEIPT_INPUTS,
                *ACS_LOCAL_START_RECEIPT_SURVEY_ITEMS,
                *components,
                *ACS_LOCAL_START_RECEIPT_TOP_CODED_ITEMS,
            )
        )
    )
    return {
        "person": person,
        "tax_unit": (
            *_TAX_UNIT_REQUIRED,
            _FILING_STATUS_COLUMN,
            ACS_LOCAL_START_RECEIPT_VOLUNTARY_FILING_COLUMN,
        ),
        "household": (
            *_HOUSEHOLD_REQUIRED,
            ACS_LOCAL_START_RECEIPT_DISTRICT_COLUMN,
            support_source_id_column("household"),
        ),
    }


def acs_local_start_receipts(
    *,
    person: pd.DataFrame,
    tax_unit: pd.DataFrame,
    household: pd.DataFrame,
    household_weights: Sequence[float] | np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Compute the six start-receipt blocks on plain tables.

    ``household_weights`` align with the rows of ``household``. The person
    table must carry ``person_household_id``, ``person_tax_unit_id``, ``age``
    and the person spine tag; the household table ``household_id`` and
    ``state_fips``; the tax-unit table ``tax_unit_id``. Every other column is
    optional, and an absent one is recorded. The tables are read, never
    changed, and the result is strict JSON (no NaN, no infinity).

    Raises:
        ValueError: If a required column is missing, a weight is negative or
            not finite, or a person names a household the household table
            does not carry.
    """

    _require_columns(person, _PERSON_REQUIRED, "person")
    _require_columns(household, _HOUSEHOLD_REQUIRED, "household")
    _require_columns(tax_unit, _TAX_UNIT_REQUIRED, "tax_unit")
    tag = spine_column("person")
    if tag not in person:
        raise ValueError(f"Start receipts need the person spine tag {tag!r}.")
    # The pre-clone ID: R1's pool keeps the base's, which a donor household's
    # support clones share, and gives each ACS household its own.
    source_id = support_source_id_column("household")
    source_households = household[source_id] if source_id in household else None
    layout = _layout(
        person=person,
        tax_unit=tax_unit,
        household=household,
        household_weights=household_weights,
        spines=person[tag],
    )
    return {
        "issue": ACS_LOCAL_START_RECEIPTS_ISSUE,
        "schema_version": ACS_LOCAL_START_RECEIPTS_SCHEMA_VERSION,
        "status": "recorded",
        "graded": False,
        "required_by_release": False,
        "weights": (
            "staging household weights; a person and a tax unit take their "
            "household's, so each spine's totals are at its pooled scale"
        ),
        "share_universe": (
            f"persons aged {ACS_LOCAL_START_RECEIPT_MIN_AGE} and over with a "
            "value; totals and tax-unit counts include every age"
        ),
        "spines": list(layout.spines),
        "states": list(layout.states),
        "person_rows": layout.persons,
        "tax_unit_rows": layout.tax_units,
        "household_rows": layout.households,
        "persons_without_tax_unit": int((~layout.has_unit).sum()),
        "tax_units_spanning_households": layout.tax_units_spanning_households,
        "transferred_inputs": _transferred_inputs_block(person, layout),
        "survey_answers": _survey_answers_block(person, layout),
        "tax_unit_structure": _tax_unit_structure_block(person, tax_unit, layout),
        "people_without_ssn": _people_without_ssn_block(person, layout),
        "top_coded_incomes": _top_coded_incomes_block(person, layout),
        "districts": _districts_block(
            household, layout, source_households, source_id_column=source_id
        ),
    }


@dataclass(frozen=True)
class _Layout:
    """Positional links, weights and labels every block shares."""

    persons: int
    tax_units: int
    households: int
    spines: tuple[str, ...]
    states: tuple[str, ...]
    household_weight: np.ndarray
    #: Per person: household row, tax-unit row (-1 for none), spine and state
    #: codes (positions in ``spines`` and ``states``), weight and age.
    household_row: np.ndarray
    unit_row: np.ndarray
    has_unit: np.ndarray
    person_spine_code: np.ndarray
    person_state_code: np.ndarray
    person_weight: np.ndarray
    age: np.ndarray
    #: Per tax unit: whether a person belongs to it, and its first member's
    #: spine and state codes and household weight.
    unit_present: np.ndarray
    unit_spine_code: np.ndarray
    unit_state_code: np.ndarray
    unit_weight: np.ndarray
    tax_units_spanning_households: int

    def grouping(self, name: str) -> _Grouping:
        """Persons and tax units by spine, or by state and spine."""

        if name == "by_spine":
            return _Grouping(
                person=self.person_spine_code,
                unit=np.where(self.unit_present, self.unit_spine_code, -1),
                keys=tuple((spine,) for spine in self.spines),
            )
        spines = len(self.spines)
        return _Grouping(
            person=self.person_state_code * spines + self.person_spine_code,
            unit=np.where(
                self.unit_present,
                self.unit_state_code * spines + self.unit_spine_code,
                -1,
            ),
            keys=tuple(
                (state, spine) for state in self.states for spine in self.spines
            ),
        )

    def acs(self, *, by_state: bool) -> _Grouping:
        """ACS rows only, over the nation or by state."""

        acs_code = (
            self.spines.index(ACS_2024_1YR_SPINE)
            if ACS_2024_1YR_SPINE in self.spines
            else -1
        )
        person_acs = self.person_spine_code == acs_code
        unit_acs = self.unit_present & (self.unit_spine_code == acs_code)
        if by_state:
            return _Grouping(
                person=np.where(person_acs, self.person_state_code, -1),
                unit=np.where(unit_acs, self.unit_state_code, -1),
                keys=tuple((state,) for state in self.states),
            )
        return _Grouping(
            person=np.where(person_acs, 0, -1),
            unit=np.where(unit_acs, 0, -1),
            keys=(("national",),),
        )


@dataclass(frozen=True)
class _Grouping:
    """Group codes of persons and tax units (-1: in no group), with keys."""

    person: np.ndarray
    unit: np.ndarray
    keys: tuple[tuple[str, ...], ...]

    @property
    def size(self) -> int:
        return len(self.keys)

    def person_rows(self, mask: np.ndarray) -> np.ndarray:
        return _count(self.person[mask], self.size)

    def weighted_persons(self, mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return _sum(self.person[mask], weights[mask], self.size)

    def households(self, mask: np.ndarray, household_row: np.ndarray) -> np.ndarray:
        """Distinct households of the selected persons, per group."""

        groups = self.person[mask]
        rows = household_row[mask]
        keep = groups >= 0
        if not keep.any():
            return np.zeros(self.size, dtype=np.int64)
        span = int(household_row.max()) + 1
        pairs = np.unique(groups[keep].astype(np.int64) * span + rows[keep])
        return _count(pairs // span, self.size)

    def nest(self, values: Sequence[Any]) -> dict[str, Any]:
        """Nest one value per group under its key path."""

        nested: dict[str, Any] = {}
        for key, value in zip(self.keys, values, strict=True):
            level = nested
            for part in key[:-1]:
                level = level.setdefault(part, {})
            level[key[-1]] = value
        return nested


def _layout(
    *,
    person: pd.DataFrame,
    tax_unit: pd.DataFrame,
    household: pd.DataFrame,
    household_weights: Sequence[float] | np.ndarray | pd.Series,
    spines: pd.Series,
) -> _Layout:
    weights = np.asarray(household_weights, dtype=np.float64)
    if weights.shape != (len(household),):
        raise ValueError(
            "Start receipts need one weight per household row; got shape "
            f"{weights.shape} for {len(household)} rows."
        )
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Start receipts need finite, non-negative weights.")
    household_row = pd.Index(household["household_id"]).get_indexer(
        person["person_household_id"]
    )
    if (household_row < 0).any():
        raise ValueError(
            f"{int((household_row < 0).sum())} person row(s) name a household "
            "the household table does not carry."
        )
    unit_row = pd.Index(tax_unit["tax_unit_id"]).get_indexer(
        person["person_tax_unit_id"]
    )
    has_unit = unit_row >= 0
    spine_codes, spine_labels = _codes(_labels(spines))
    state_codes, state_labels = _codes(_state_labels(household["state_fips"]))
    person_state_code = state_codes[household_row]

    # A tax unit takes its first member's household, spine and state.
    member_rows = np.flatnonzero(has_unit)
    units, first = np.unique(unit_row[member_rows], return_index=True)
    first_rows = member_rows[first]
    unit_present = np.zeros(len(tax_unit), dtype=bool)
    unit_present[units] = True
    unit_household = np.full(len(tax_unit), -1, dtype=np.int64)
    unit_household[units] = household_row[first_rows]
    unit_spine_code = np.full(len(tax_unit), -1, dtype=np.int64)
    unit_spine_code[units] = spine_codes[first_rows]
    unit_state_code = np.full(len(tax_unit), -1, dtype=np.int64)
    unit_state_code[units] = person_state_code[first_rows]
    unit_weight = np.zeros(len(tax_unit), dtype=np.float64)
    unit_weight[units] = weights[unit_household[units]]
    spanning = 0
    if len(member_rows):
        span = int(household_row.max()) + 1
        pairs = np.unique(
            unit_row[member_rows].astype(np.int64) * span + household_row[member_rows]
        )
        _ids, households_per_unit = np.unique(pairs // span, return_counts=True)
        spanning = int((households_per_unit > 1).sum())
    return _Layout(
        persons=len(person),
        tax_units=len(tax_unit),
        households=len(household),
        spines=spine_labels,
        states=state_labels,
        household_weight=weights,
        household_row=household_row,
        unit_row=unit_row,
        has_unit=has_unit,
        person_spine_code=spine_codes,
        person_state_code=person_state_code,
        person_weight=weights[household_row],
        age=_amounts(person, "age"),
        unit_present=unit_present,
        unit_spine_code=unit_spine_code,
        unit_state_code=unit_state_code,
        unit_weight=unit_weight,
        tax_units_spanning_households=spanning,
    )


def _transferred_inputs_block(person: pd.DataFrame, layout: _Layout) -> dict[str, Any]:
    present = [column for column in ACS_LOCAL_START_RECEIPT_INPUTS if column in person]
    return {
        "inputs": list(ACS_LOCAL_START_RECEIPT_INPUTS),
        "absent": [
            column for column in ACS_LOCAL_START_RECEIPT_INPUTS if column not in person
        ],
        **_summaries(
            ((column, partial(_amounts, person, column)) for column in present),
            layout,
            {name: layout.grouping(name) for name in _GROUPINGS},
        ),
    }


def _survey_answers_block(person: pd.DataFrame, layout: _Layout) -> dict[str, Any]:
    acs_rows = layout.acs(by_state=False).person >= 0

    def answer(column: str) -> np.ndarray:
        return np.where(acs_rows, _amounts(person, column), np.nan)

    def drawn(leaf: str) -> str:
        return ACS_TRANSFER_SURVEY_COMPONENT_INPUTS.get(leaf, leaf)

    def leaf_amounts(leaf: str) -> np.ndarray:
        if drawn(leaf) == leaf:
            return _amounts(person, leaf)
        # ACS rows hold the drawn input, not the raw survey column. A side
        # without its column adds nothing, like any absent leaf.
        acs_side, donor_side = (
            _amounts(person, column) if column in person else 0.0
            for column in (drawn(leaf), leaf)
        )
        return np.where(acs_rows, acs_side, donor_side)

    def component_sum(leaves: Sequence[str]) -> np.ndarray:
        total = np.array(leaf_amounts(leaves[0]), dtype=np.float64, copy=True)
        for leaf in leaves[1:]:
            np.add(total, leaf_amounts(leaf), out=total)
        return total

    answers = _summaries(
        (
            (column, partial(answer, column))
            for column in ACS_LOCAL_START_RECEIPT_SURVEY_ITEMS
            if column in person
        ),
        layout,
        {
            "national": layout.acs(by_state=False),
            "by_state": layout.acs(by_state=True),
        },
    )
    contract = _survey_answer_components()
    observed = {
        column: [leaf for leaf in leaves if leaf in person or drawn(leaf) in person]
        for column, leaves in contract.items()
    }
    return {
        "items": dict(ACS_LOCAL_START_RECEIPT_SURVEY_ITEMS),
        "definition": "the PUMS item times ADJINC / 1e6, blank under 15",
        "absent": [
            column
            for column in ACS_LOCAL_START_RECEIPT_SURVEY_ITEMS
            if column not in person
        ],
        "acs_spine": ACS_2024_1YR_SPINE,
        "national": answers["national"].get("national", {}),
        "by_state": answers["by_state"],
        "donor_component_sums": {
            "definition": (
                "per row, the sum of the donor leaves the shared transfer "
                "pairs with each answer (on ACS rows, the transferred leaves, "
                "with acs_row_inputs in place of the raw survey columns)"
            ),
            "components": {column: list(leaves) for column, leaves in contract.items()},
            "acs_row_inputs": dict(ACS_TRANSFER_SURVEY_COMPONENT_INPUTS),
            "absent_components": {
                column: [
                    name
                    for leaf in leaves
                    for name in dict.fromkeys((leaf, drawn(leaf)))
                    if name not in person
                ]
                for column, leaves in contract.items()
            },
            **_summaries(
                (
                    (column, partial(component_sum, leaves))
                    for column, leaves in observed.items()
                    if leaves
                ),
                layout,
                {name: layout.grouping(name) for name in _GROUPINGS},
            ),
        },
    }


def _tax_unit_structure_block(
    person: pd.DataFrame, tax_unit: pd.DataFrame, layout: _Layout
) -> dict[str, Any]:
    roles = _labels(person[_ROLE_COLUMN]) if _ROLE_COLUMN in person else None
    statuses = (
        _labels(tax_unit[_FILING_STATUS_COLUMN])
        if _FILING_STATUS_COLUMN in tax_unit
        else None
    )
    voluntary = ACS_LOCAL_START_RECEIPT_VOLUNTARY_FILING_COLUMN
    voluntary_filing = (
        _labels(tax_unit[voluntary].map(_boolean_label, na_action="ignore"))
        if voluntary in tax_unit
        else None
    )
    relationship = _relationship_groups(person, layout.age)
    block: dict[str, Any] = {
        "relationship_column": ACS_LOCAL_START_RECEIPT_RELATIONSHIP_COLUMN,
        "relationship_note": (
            "the CPS relationship recode on both spines; its code 13 joins "
            "unmarried partners and roommates, so partners are not told "
            "apart from roommates"
        ),
        "absent": [
            column
            for column, values in (
                (_ROLE_COLUMN, roles),
                (_FILING_STATUS_COLUMN, statuses),
                (voluntary, voluntary_filing),
                (ACS_LOCAL_START_RECEIPT_RELATIONSHIP_COLUMN, relationship),
            )
            if values is None
        ],
    }
    everyone = np.ones(layout.persons, dtype=bool)
    for name in _GROUPINGS:
        grouping = layout.grouping(name)
        persons = grouping.weighted_persons(everyone, layout.person_weight)
        person_rows = grouping.person_rows(everyone)
        households = grouping.households(everyone, layout.household_row)
        unit_rows = _count(grouping.unit, grouping.size)
        units = _sum(grouping.unit, layout.unit_weight, grouping.size)
        by_role = (
            _person_label_tables(
                roles, ACS_LOCAL_START_RECEIPT_TAX_UNIT_ROLES, layout, grouping
            )
            if roles is not None
            else None
        )
        by_status = (
            _unit_label_tables(
                statuses, ACS_LOCAL_START_RECEIPT_FILING_STATUSES, layout, grouping
            )
            if statuses is not None
            else None
        )
        by_voluntary_filing = (
            _unit_label_tables(voluntary_filing, ("true", "false"), layout, grouping)
            if voluntary_filing is not None
            else None
        )
        by_relationship = (
            _relationship_tables(relationship, roles, layout, grouping)
            if relationship is not None
            else None
        )
        entries: list[dict[str, Any]] = []
        for group in range(grouping.size):
            entry: dict[str, Any] = {
                "person_rows": int(person_rows[group]),
                "households": int(households[group]),
                "persons": float(persons[group]),
                "tax_unit_rows": int(unit_rows[group]),
                "tax_units": float(units[group]),
                "tax_units_per_person": _ratio(units[group], persons[group]),
            }
            if by_role is not None:
                entry["dependents_per_tax_unit"] = _ratio(
                    by_role[group]["DEPENDENT"]["weighted"], units[group]
                )
                entry["persons_by_role"] = by_role[group]
            if by_status is not None:
                entry["tax_units_by_filing_status"] = by_status[group]
            if by_voluntary_filing is not None:
                entry["tax_units_by_voluntary_filing"] = by_voluntary_filing[group]
            if by_relationship is not None:
                entry["persons_by_relationship"] = by_relationship[group]
            entries.append(entry)
        block[name] = grouping.nest(entries)
    return block


def _people_without_ssn_block(person: pd.DataFrame, layout: _Layout) -> dict[str, Any]:
    column = ACS_LOCAL_START_RECEIPT_SSN_COLUMN
    block: dict[str, Any] = {
        "column": column,
        "value": ACS_LOCAL_START_RECEIPT_NO_SSN_VALUE,
        "present": column in person,
    }
    if column not in person:
        return block
    labels = _labels(person[column])
    without = labels == ACS_LOCAL_START_RECEIPT_NO_SSN_VALUE
    missing = labels == _MISSING_LABEL
    everyone = np.ones(layout.persons, dtype=bool)
    for name in _GROUPINGS:
        grouping = layout.grouping(name)
        persons = grouping.weighted_persons(everyone, layout.person_weight)
        weighted = grouping.weighted_persons(without, layout.person_weight)
        rows = grouping.person_rows(without)
        households = grouping.households(without, layout.household_row)
        missing_rows = grouping.person_rows(missing)
        block[name] = grouping.nest(
            [
                {
                    "rows": int(rows[group]),
                    "households": int(households[group]),
                    "weighted": float(weighted[group]),
                    "weighted_share": _ratio(weighted[group], persons[group]),
                    "missing_rows": int(missing_rows[group]),
                }
                for group in range(grouping.size)
            ]
        )
    return block


def _top_coded_incomes_block(person: pd.DataFrame, layout: _Layout) -> dict[str, Any]:
    states = layout.acs(by_state=True)
    nation = layout.acs(by_state=False)
    per_state: list[dict[str, Any]] = [{} for _ in range(states.size)]
    national: dict[str, Any] = {}
    for item in ACS_LOCAL_START_RECEIPT_TOP_CODED_ITEMS:
        if item not in person:
            continue
        values = _amounts(person, item)
        positive = (states.person >= 0) & np.isfinite(values) & (values > 0)
        flagged = _shared_state_maxima(values, positive, states)
        for grouping, entries in ((states, per_state), (nation, None)):
            rows = grouping.person_rows(flagged)
            households = grouping.households(flagged, layout.household_row)
            weighted = grouping.weighted_persons(flagged, layout.person_weight)
            reporters = grouping.weighted_persons(positive, layout.person_weight)
            summaries = [
                {
                    "rows": int(rows[group]),
                    "households": int(households[group]),
                    "weighted": float(weighted[group]),
                    "weighted_share_of_positive": _ratio(
                        weighted[group], reporters[group]
                    ),
                }
                for group in range(grouping.size)
            ]
            if entries is None:
                national[item] = {
                    **summaries[0],
                    "states_with_a_shared_top_value": int(
                        len(np.unique(states.person[flagged]))
                    ),
                }
            else:
                for group, summary in enumerate(summaries):
                    entries[group][item] = summary
    return {
        "rule": ACS_LOCAL_START_RECEIPT_TOP_CODE_RULE,
        "items": list(ACS_LOCAL_START_RECEIPT_TOP_CODED_ITEMS),
        "absent": [
            item
            for item in ACS_LOCAL_START_RECEIPT_TOP_CODED_ITEMS
            if item not in person
        ],
        "acs_spine": ACS_2024_1YR_SPINE,
        "national": national,
        "by_state": states.nest(per_state),
    }


def _districts_block(
    household: pd.DataFrame,
    layout: _Layout,
    source_households: pd.Series | None,
    *,
    source_id_column: str,
) -> dict[str, Any]:
    """One line per district and spine: households, weight and Kish ESS.

    The ESS over source households first sums the weights of the households
    that share a pre-clone source ID (a donor household's support clones), so
    it counts how many distinct survey households the district's weight rests
    on. A household without a source ID counts as its own source.
    """

    column = ACS_LOCAL_START_RECEIPT_DISTRICT_COLUMN
    block: dict[str, Any] = {
        "column": column,
        "present": column in household,
        "source_id_column": source_id_column,
        "source_household_ids": source_households is not None,
    }
    if column not in household:
        return block
    weights = np.asarray(layout.household_weight, dtype=np.float64)
    spine = np.full(layout.households, -1, dtype=np.int64)
    spine[layout.household_row] = layout.person_spine_code
    district_codes, districts = _codes(_district_labels(household[column]))
    spines = len(layout.spines)
    groups = np.where(spine >= 0, district_codes * spines + spine, -1)
    size = len(districts) * spines
    rows = _count(groups, size)
    weight = _sum(groups, weights, size)
    squares = _sum(groups, weights * weights, size)
    district_weight = _sum(
        np.where(spine >= 0, district_codes, -1), weights, len(districts)
    )
    source_rows = source_ess = None
    if source_households is not None:
        labels = _labels(source_households)
        source_codes, _ = _codes(labels)
        own = labels == _MISSING_LABEL
        span = int(source_codes.max(initial=0)) + 1 + layout.households
        source_codes = np.where(
            own, span - layout.households + np.arange(layout.households), source_codes
        )
        keep = groups >= 0
        keys, inverse = np.unique(
            groups[keep].astype(np.int64) * span + source_codes[keep],
            return_inverse=True,
        )
        source_weight = np.bincount(inverse, weights=weights[keep])
        source_groups = keys // span
        source_rows = _count(source_groups, size)
        source_squares = _sum(source_groups, source_weight * source_weight, size)
        source_ess = np.divide(
            weight * weight,
            source_squares,
            out=np.zeros(size),
            where=source_squares > 0,
        )
    lines: list[dict[str, Any]] = []
    for district_code, district in enumerate(districts):
        for spine_code, spine_label in enumerate(layout.spines):
            group = district_code * spines + spine_code
            if not rows[group]:
                continue
            lines.append(
                {
                    "congressional_district_geoid": district,
                    "spine": spine_label,
                    "households": int(rows[group]),
                    "weight": float(weight[group]),
                    "kish_ess_rows": _ratio(weight[group] ** 2, squares[group]),
                    "source_households": (
                        int(source_rows[group]) if source_rows is not None else None
                    ),
                    "kish_ess_source_households": (
                        float(source_ess[group]) if source_ess is not None else None
                    ),
                    "district_weight_share": _ratio(
                        weight[group], district_weight[district_code]
                    ),
                }
            )
    block["households_without_persons"] = int((spine < 0).sum())
    block["lines"] = lines
    return block


def _shared_state_maxima(
    values: np.ndarray, positive: np.ndarray, states: _Grouping
) -> np.ndarray:
    """Rows at their state's highest positive value, where two or more share it."""

    flagged = np.zeros(len(values), dtype=bool)
    if not positive.any():
        return flagged
    groups = states.person[positive]
    amounts = values[positive]
    highest = np.full(states.size, -np.inf)
    np.maximum.at(highest, groups, amounts)
    at_top = amounts == highest[groups]
    sharing = _count(groups[at_top], states.size)
    flagged[np.flatnonzero(positive)] = at_top & (sharing[groups] >= 2)
    return flagged


def _summaries(
    columns: Iterable[tuple[str, Callable[[], np.ndarray]]],
    layout: _Layout,
    groupings: Mapping[str, _Grouping],
) -> dict[str, dict[str, Any]]:
    """Each column's amount summary per group of each grouping, nested.

    A column is loaded once, when its turn comes, so only one column's
    values are held at a time.
    """

    entries = {
        name: [{} for _ in range(grouping.size)] for name, grouping in groupings.items()
    }
    for column, load in columns:
        values = load()
        for name, grouping in groupings.items():
            for group, summary in enumerate(
                _amount_summaries(values, layout, grouping)
            ):
                entries[name][group][column] = summary
        del values
    return {name: grouping.nest(entries[name]) for name, grouping in groupings.items()}


def _amount_summaries(
    values: np.ndarray, layout: _Layout, grouping: _Grouping
) -> list[dict[str, Any]]:
    """One amount's weighted summary in every group of ``grouping``."""

    weights = layout.person_weight
    finite = np.isfinite(values)
    nonzero = finite & (values != 0)
    negative = finite & (values < 0)
    adult = layout.age >= ACS_LOCAL_START_RECEIPT_MIN_AGE
    weighted_values = weights * np.where(finite, values, 0.0)

    rows = grouping.person_rows(finite)
    missing_rows = grouping.person_rows(~finite)
    nonzero_rows = grouping.person_rows(nonzero)
    negative_rows = grouping.person_rows(negative)
    households = grouping.households(nonzero, layout.household_row)
    adults = grouping.weighted_persons(finite & adult, weights)
    nonzero_adults = grouping.weighted_persons(nonzero & adult, weights)
    negative_adults = grouping.weighted_persons(negative & adult, weights)
    nonzero_persons = grouping.weighted_persons(nonzero, weights)
    total = _sum(grouping.person, weighted_values, grouping.size)
    negative_total = _sum(
        grouping.person[negative], weighted_values[negative], grouping.size
    )

    # Tax units whose members' amounts sum to non-zero: every tax unit, as the
    # staging does not know who files.
    unit_sum = np.bincount(
        layout.unit_row[layout.has_unit],
        weights=np.where(finite, values, 0.0)[layout.has_unit],
        minlength=layout.tax_units,
    )
    unit_groups = np.where(unit_sum != 0, grouping.unit, -1)
    unit_rows = _count(unit_groups, grouping.size)
    units = _sum(unit_groups, layout.unit_weight, grouping.size)
    return [
        {
            "rows": int(rows[group]),
            "missing_rows": int(missing_rows[group]),
            "nonzero_rows": int(nonzero_rows[group]),
            "nonzero_households": int(households[group]),
            "negative_rows": int(negative_rows[group]),
            "weighted_nonzero_share_15_and_over": _ratio(
                nonzero_adults[group], adults[group]
            ),
            "weighted_negative_share_15_and_over": _ratio(
                negative_adults[group], adults[group]
            ),
            "weighted_total": float(total[group]),
            "weighted_negative_total": float(negative_total[group]),
            "weighted_nonzero_persons": float(nonzero_persons[group]),
            "weighted_mean_nonzero": _ratio(total[group], nonzero_persons[group]),
            "nonzero_tax_unit_rows": int(unit_rows[group]),
            "weighted_nonzero_tax_units": float(units[group]),
        }
        for group in range(grouping.size)
    ]


def _person_label_tables(
    labels: np.ndarray,
    expected: Sequence[str],
    layout: _Layout,
    grouping: _Grouping,
) -> list[dict[str, dict[str, float | int]]]:
    """Rows and weighted persons by label, per group."""

    tables: list[dict[str, dict[str, float | int]]] = [{} for _ in range(grouping.size)]
    for key in _label_keys(labels, expected):
        selected = labels == key
        rows = grouping.person_rows(selected)
        weighted = grouping.weighted_persons(selected, layout.person_weight)
        for group in range(grouping.size):
            tables[group][key] = {
                "rows": int(rows[group]),
                "weighted": float(weighted[group]),
            }
    return tables


def _unit_label_tables(
    labels: np.ndarray,
    expected: Sequence[str],
    layout: _Layout,
    grouping: _Grouping,
) -> list[dict[str, dict[str, float | int]]]:
    """Rows and weighted tax units by label, per group."""

    present = labels[layout.unit_present]
    tables: list[dict[str, dict[str, float | int]]] = [{} for _ in range(grouping.size)]
    for key in _label_keys(present, expected):
        unit_groups = np.where(labels == key, grouping.unit, -1)
        rows = _count(unit_groups, grouping.size)
        weighted = _sum(unit_groups, layout.unit_weight, grouping.size)
        for group in range(grouping.size):
            tables[group][key] = {
                "rows": int(rows[group]),
                "weighted": float(weighted[group]),
            }
    return tables


def _relationship_tables(
    relationship: np.ndarray,
    roles: np.ndarray | None,
    layout: _Layout,
    grouping: _Grouping,
) -> list[dict[str, dict[str, Any]]]:
    """Persons by relationship group, and their tax-unit roles, per group."""

    role_keys = (
        _label_keys(roles, ACS_LOCAL_START_RECEIPT_TAX_UNIT_ROLES)
        if roles is not None
        else ()
    )
    tables: list[dict[str, dict[str, Any]]] = [{} for _ in range(grouping.size)]
    for name in ACS_LOCAL_START_RECEIPT_RELATIONSHIP_GROUPS:
        selected = relationship == name
        rows = grouping.person_rows(selected)
        households = grouping.households(selected, layout.household_row)
        weighted = grouping.weighted_persons(selected, layout.person_weight)
        by_role = {
            key: grouping.weighted_persons(
                selected & (roles == key), layout.person_weight
            )
            for key in role_keys
        }
        for group in range(grouping.size):
            entry: dict[str, Any] = {
                "rows": int(rows[group]),
                "households": int(households[group]),
                "weighted": float(weighted[group]),
            }
            if roles is not None:
                entry["weighted_by_role"] = {
                    key: float(values[group]) for key, values in by_role.items()
                }
            tables[group][name] = entry
    return tables


def _relationship_groups(person: pd.DataFrame, age: np.ndarray) -> np.ndarray | None:
    column = ACS_LOCAL_START_RECEIPT_RELATIONSHIP_COLUMN
    if column not in person:
        return None
    codes = _amounts(person, column)
    groups = np.full(len(codes), "unknown", dtype=object)
    for name, values in _RELATIONSHIP_CODES.items():
        groups[np.isin(codes, values)] = name
    child = np.isin(codes, _CHILD_OF_HEAD_CODES)
    for name, low, high in _CHILD_AGE_BANDS:
        in_band = child & (age >= low)
        if high is not None:
            in_band &= age <= high
        groups[in_band] = name
    return groups


def _survey_answer_components() -> dict[str, tuple[str, ...]]:
    """Each survey answer column and the donor leaves the transfer pairs it with.

    Read from the shared transfer's execution contract, so the receipt cannot
    drift from the predictors the transfer builds.
    """

    identity = acs_transfer_execution_contract_identity()
    sources: Mapping[str, str] = identity["recipient_combined_sources"]
    components: Mapping[str, Sequence[str]] = identity["donor_combined_components"]
    by_column = {sources[feature]: tuple(components[feature]) for feature in sources}
    return {
        column: by_column[column]
        for column in ACS_LOCAL_START_RECEIPT_SURVEY_ITEMS
        if column in by_column
    }


def _sum(groups: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
    keep = groups >= 0
    if not keep.any():
        return np.zeros(size, dtype=np.float64)
    return np.bincount(groups[keep], weights=weights[keep], minlength=size)


def _count(groups: np.ndarray, size: int) -> np.ndarray:
    keep = groups >= 0
    if not keep.any():
        return np.zeros(size, dtype=np.int64)
    return np.bincount(groups[keep], minlength=size)


def _amounts(table: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(table[column], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )


def _labels(series: pd.Series) -> np.ndarray:
    """Text labels with bytes decoded and a missing value as ``missing``."""

    codes, uniques = pd.factorize(series, use_na_sentinel=True)
    decoded = [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in np.asarray(uniques, dtype=object)
    ]
    table = np.asarray([*decoded, _MISSING_LABEL], dtype=object)
    return table[np.where(codes >= 0, codes, len(decoded))]


def _state_labels(states: pd.Series) -> np.ndarray:
    """Two-digit state FIPS codes, a missing or fractional code as ``missing``."""

    codes = pd.to_numeric(states, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    valid = np.isfinite(codes) & (np.floor(codes) == codes)
    labels = np.full(len(codes), _MISSING_LABEL, dtype=object)
    uniques, inverse = np.unique(codes[valid], return_inverse=True)
    labels[valid] = np.asarray([f"{int(code):02d}" for code in uniques], dtype=object)[
        inverse
    ]
    return labels


def _district_labels(districts: pd.Series) -> np.ndarray:
    """Four-digit district GEOIDs (state FIPS and district) as text."""

    codes = pd.to_numeric(districts, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    numeric = np.isfinite(codes) & (np.floor(codes) == codes)
    labels = _labels(districts)
    uniques, inverse = np.unique(codes[numeric], return_inverse=True)
    labels[numeric] = np.asarray(
        [f"{int(code):04d}" for code in uniques], dtype=object
    )[inverse]
    return labels


def _boolean_label(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return "true" if value == 1 else "false"
    return str(value)


def _codes(labels: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Sorted label codes: each row's position among the sorted labels."""

    codes, uniques = pd.factorize(labels, sort=True)
    return codes.astype(np.int64), tuple(str(value) for value in uniques)


def _label_keys(labels: np.ndarray, expected: Sequence[str]) -> tuple[str, ...]:
    """The expected labels, then any other label found, sorted."""

    found = set(pd.unique(labels).tolist()) if len(labels) else set()
    return (*expected, *sorted(str(label) for label in found - set(expected)))


def _require_columns(table: pd.DataFrame, columns: Sequence[str], entity: str) -> None:
    missing = [column for column in columns if column not in table]
    if missing:
        raise ValueError(f"Start receipts need {entity} column(s) {missing}.")


def _ratio(numerator: float, denominator: float) -> float | None:
    if not denominator > 0:
        return None
    return float(numerator) / float(denominator)


__all__ = [
    "ACS_LOCAL_START_RECEIPTS_ISSUE",
    "ACS_LOCAL_START_RECEIPTS_KEY",
    "ACS_LOCAL_START_RECEIPTS_SCHEMA_VERSION",
    "ACS_LOCAL_START_RECEIPT_DISTRICT_COLUMN",
    "ACS_LOCAL_START_RECEIPT_FILING_STATUSES",
    "ACS_LOCAL_START_RECEIPT_INPUTS",
    "ACS_LOCAL_START_RECEIPT_MIN_AGE",
    "ACS_LOCAL_START_RECEIPT_NO_SSN_VALUE",
    "ACS_LOCAL_START_RECEIPT_RELATIONSHIP_COLUMN",
    "ACS_LOCAL_START_RECEIPT_RELATIONSHIP_GROUPS",
    "ACS_LOCAL_START_RECEIPT_SSN_COLUMN",
    "ACS_LOCAL_START_RECEIPT_SURVEY_ITEMS",
    "ACS_LOCAL_START_RECEIPT_TAX_UNIT_ROLES",
    "ACS_LOCAL_START_RECEIPT_TOP_CODED_ITEMS",
    "ACS_LOCAL_START_RECEIPT_TOP_CODE_RULE",
    "ACS_LOCAL_START_RECEIPT_VOLUNTARY_FILING_COLUMN",
    "acs_local_start_receipt_columns",
    "acs_local_start_receipts",
]
