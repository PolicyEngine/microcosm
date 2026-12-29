"""Income after a death and help from outside the household, from the CPS.

The CPS ASEC asks everyone 15 and over about two kinds of money that no pinned
ASEC H5 carries: survivor income (``SRVS_VAL``, with up to two sources in ``SUR_SC1``
and ``SUR_SC2`` and their amounts in ``SUR_VAL1`` and ``SUR_VAL2``) and
financial assistance from people outside the household (``FIN_VAL``).
:data:`.asec_census_person_columns.ASEC_CENSUS_PERSON_COLUMNS` restores all six
columns from each vintage's Census person file, and this module says where the
money goes. Nothing here draws or predicts a value.

**Where each answer goes.** ``FIN_VAL`` is ``financial_assistance``. Survivor
income is one Census item but several kinds of money, so it is split by its
source code (:data:`US_SURVIVOR_INCOME_SOURCES`, the whole value list of the
Census codebooks for survey years 2024, 2025 and 2026, which agree):

- codes 6 (workers' compensation survivor), 7 (black lung) and 10 (other or
  don't know) are ``survivor_benefits``, written before the support clone by
  the ``eligibility_inputs`` stage, so a record's tax-file copy inherits them;
- codes 1 (company or union) and 9 (annuities and paid-up life insurance) are
  private pensions, and codes 2 to 5 (federal, military, state or local,
  railroad) public ones, split between their taxable and tax-exempt leaves like
  every other CPS pension (:data:`.cps_carried.TAXABLE_PENSION_FRACTION`). Code
  2 is also in the federal memo amount, as pension code 3 is;
- code 8 (regular payments from estates or trusts) is ``estate_income``.

:func:`with_us_survivor_income_by_source` writes the last two groups, on the
survey half only and after the tax-file copies are final. Every line of a copy is
left as it is, to the last bit. The filers' pension and estate lines there are
tax-return amounts, which hold a survivor's pension already.

**A limit: copied dependents.** A dependent on a copy keeps the pensions of their
own survey record (:data:`.puf_support.PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS`),
not a tax return's, and holds no estate income. So a dependent's survivor pension
or estate payment is in the survey half's lines and in no line of the copy.

**Answers that don't fit** (:func:`split_us_survivor_income`). The parts always
add up to ``SRVS_VAL``, the Census total, never below zero:

- an amount without a code counts as code 10, whose label is "Other or don't
  know";
- a code without an amount holds no money, so it adds nothing;
- if the two amounts add up to less than ``SRVS_VAL``, the rest counts as code
  10; if they add up to more, both are scaled down to it.

:func:`us_survivor_income_receipt` counts the people each rule meets.

**Dollar year.** The amounts are the respondent's own income-year dollars, as
every other CPS income in the pooled person tables is (``docs/
us-asec-source-pins.md``, "Money"). No stage restates them.

**Files built before.** A frame that carries none of the six columns and
neither output passes every step here unchanged. If the ``eligibility_inputs``
stage ran on it, it was built before the change, and
:func:`us_inputs_older_files_lack` names the two inputs the release gates then
report as absent instead of refusing the file. A frame that carries some of the
columns is a defect, and refused.

**Against Census's total.** :func:`us_financial_assistance_report` puts the
file's outside help beside the total Census publishes. It judges nothing, and no
calibration target reads the input.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.cps_carried import TAXABLE_PENSION_FRACTION
from microcosm.build.us_runtime.support_provenance import (
    support_copy_rank_series,
)
from microcosm.frame import Frame, fragmentation_warnings_silenced

__all__ = [
    "US_FINANCIAL_ASSISTANCE_INPUT",
    "US_FINANCIAL_ASSISTANCE_SOURCE_COLUMN",
    "US_OLDER_FILE_INPUT_REASONS",
    "US_SURVIVOR_AND_ASSISTANCE_INPUTS",
    "US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS",
    "US_SURVIVOR_BENEFITS_INPUT",
    "US_SURVIVOR_INCOME_ROUTED_COLUMNS",
    "US_SURVIVOR_INCOME_SOURCES",
    "US_SURVIVOR_INCOME_SOURCE_COLUMNS",
    "UsSurvivorIncomeSource",
    "derive_us_survivor_and_assistance_inputs",
    "has_us_survivor_and_assistance_sources",
    "split_us_survivor_income",
    "us_financial_assistance_report",
    "us_inputs_nobody_reported",
    "us_inputs_older_files_lack",
    "us_survivor_income_receipt",
    "with_us_survivor_income_by_source",
]

US_FINANCIAL_ASSISTANCE_INPUT = "financial_assistance"
US_SURVIVOR_BENEFITS_INPUT = "survivor_benefits"
#: The two inputs the ``eligibility_inputs`` stage writes when the frame
#: carries their Census columns.
US_SURVIVOR_AND_ASSISTANCE_INPUTS: tuple[str, ...] = (
    US_FINANCIAL_ASSISTANCE_INPUT,
    US_SURVIVOR_BENEFITS_INPUT,
)

US_FINANCIAL_ASSISTANCE_SOURCE_COLUMN = "FIN_VAL"
_TOTAL = "SRVS_VAL"
_CODES = ("SUR_SC1", "SUR_SC2")
_AMOUNTS = ("SUR_VAL1", "SUR_VAL2")
US_SURVIVOR_INCOME_SOURCE_COLUMNS: tuple[str, ...] = (_TOTAL, *_CODES, *_AMOUNTS)
US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS: tuple[str, ...] = (
    US_FINANCIAL_ASSISTANCE_SOURCE_COLUMN,
    *US_SURVIVOR_INCOME_SOURCE_COLUMNS,
)

#: What each part of a person's survivor income is, in the split's order.
_BENEFITS = US_SURVIVOR_BENEFITS_INPUT
_PRIVATE = "private_pension"
_PUBLIC = "public_pension"
_ESTATE = "estate_income"
_KINDS = (_BENEFITS, _PRIVATE, _PUBLIC, _ESTATE)
#: The part of the public pensions the federal government pays; a memo amount
#: inside ``_PUBLIC``, not a further kind.
_FEDERAL = "federal_pension"


@dataclass(frozen=True)
class UsSurvivorIncomeSource:
    """One ``SUR_SC`` code: its Census label and the kind of money it is."""

    label: str
    kind: str | None


#: Every code of ``SUR_SC1`` and ``SUR_SC2``, with the label of the Census API
#: codebook (identical for both items in survey years 2024, 2025 and 2026).
US_SURVIVOR_INCOME_SOURCES: Mapping[int, UsSurvivorIncomeSource] = MappingProxyType(
    {
        0: UsSurvivorIncomeSource("none or niu", None),
        1: UsSurvivorIncomeSource("company or union survivor pension", _PRIVATE),
        2: UsSurvivorIncomeSource("Federal Government", _PUBLIC),
        3: UsSurvivorIncomeSource("US Military Retirement survivor pension", _PUBLIC),
        4: UsSurvivorIncomeSource("state or local gov't survivor pension", _PUBLIC),
        5: UsSurvivorIncomeSource("US Railroad Retirement survivor pension", _PUBLIC),
        6: UsSurvivorIncomeSource("worker compensation survivor", _BENEFITS),
        7: UsSurvivorIncomeSource("black lung", _BENEFITS),
        8: UsSurvivorIncomeSource("Regular payments from estates or trusts", _ESTATE),
        9: UsSurvivorIncomeSource(
            "regular payments from annuities or paid-up life insurance", _PRIVATE
        ),
        10: UsSurvivorIncomeSource("Other or don't know", _BENEFITS),
    }
)
#: The code that pays from the federal civil service, as ``PEN_SC`` code 3 does.
_FEDERAL_CODE = 2
#: The code an amount without one counts as: "Other or don't know".
_UNKNOWN_CODE = 10

#: The person columns :func:`with_us_survivor_income_by_source` adds to.
US_SURVIVOR_INCOME_ROUTED_COLUMNS: tuple[str, ...] = (
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
    "taxable_federal_pension_income",
    "estate_income",
)

#: An input the ``eligibility_inputs`` stage has always written. A frame without
#: it never went through the stage, so it is incomplete rather than older.
_STAGE_MARK = "veterans_benefits"

#: PINC-08 for income year 2024, all people 15 and over: those with financial
#: assistance from outside the household, and their mean. The table prints no
#: total, so the product approximates it.
_PUBLISHED_ASSISTANCE_PEOPLE = 3_514_000
_PUBLISHED_ASSISTANCE_MEAN = 11_370

#: Why a release gate reports each input as absent from an older file instead
#: of refusing it.
US_OLDER_FILE_INPUT_REASONS: Mapping[str, str] = MappingProxyType(
    {
        US_FINANCIAL_ASSISTANCE_INPUT: (
            "This file was built before the CPS answer on financial assistance "
            "from people outside the household (FIN_VAL) was fetched: it carries "
            "neither the input nor any of its Census columns, and the engine "
            "reads 0. A file built since carries both, and must."
        ),
        US_SURVIVOR_BENEFITS_INPUT: (
            "This file was built before the CPS answers on survivor income "
            "(SRVS_VAL and its two sources) were fetched: it carries neither the "
            "input nor any of its Census columns, and the engine reads 0. A file "
            "built since carries both, and must."
        ),
    }
)


def has_us_survivor_and_assistance_sources(columns: Iterable[str]) -> bool:
    """Whether a person table carries the six Census columns.

    Raises:
        ValueError: If it carries some of them. They are restored together, so
            a part of them means that a step dropped the rest.
    """

    present = set(columns)
    carried = [
        column
        for column in US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS
        if column in present
    ]
    if carried and len(carried) != len(US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS):
        absent = sorted(set(US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS) - present)
        raise ValueError(
            f"The person table carries {carried} but not {absent}. The Census "
            "columns of survivor income and financial assistance are restored "
            "together, so a step dropped some of them."
        )
    return bool(carried)


def us_inputs_older_files_lack(frame: Frame) -> dict[str, str]:
    """The inputs a file built before them lacks, each with its reason.

    Empty for a frame that carries either input or any of their Census
    columns: that frame was built with them, so an input it lacks is a defect
    the release gates refuse. Empty too for a frame that the
    ``eligibility_inputs`` stage never ran on, which is no release file of any
    age.
    """

    present = set(frame.table("person").columns)
    if _STAGE_MARK not in present or present & {
        *US_SURVIVOR_AND_ASSISTANCE_INPUTS,
        *US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS,
    }:
        return {}
    return dict(US_OLDER_FILE_INPUT_REASONS)


def _dollars(person: pd.DataFrame, column: str) -> np.ndarray:
    """One Census amount, never below zero; a missing value is no money."""

    values = pd.to_numeric(person[column], errors="coerce").fillna(0.0)
    return np.maximum(values.to_numpy(dtype=np.float64), 0.0)


def _coded_amounts(person: pd.DataFrame) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Each source's code and amount as the respondent gave them.

    Raises:
        ValueError: If a code is not one of :data:`US_SURVIVOR_INCOME_SOURCES`.
    """

    codes = []
    for column in _CODES:
        values = pd.to_numeric(person[column], errors="coerce").fillna(0.0)
        unknown = ~values.isin(list(US_SURVIVOR_INCOME_SOURCES))
        if unknown.any():
            examples = sorted(set(values[unknown].tolist()))[:5]
            raise ValueError(
                f"{column} holds {int(unknown.sum())} values outside the Census "
                f"code list 0 to 10, e.g. {examples}."
            )
        codes.append(values.to_numpy(dtype=np.int64))
    return codes, [_dollars(person, column) for column in _AMOUNTS]


def split_us_survivor_income(person: pd.DataFrame) -> pd.DataFrame:
    """Each person's survivor income by kind, adding up to ``SRVS_VAL``.

    The columns are ``survivor_benefits``, ``private_pension``,
    ``public_pension`` and ``estate_income``, which add up to the person's
    ``SRVS_VAL`` (zero if it is negative), and ``federal_pension``, the part of
    ``public_pension`` that the federal government pays. The module docstring
    has the rules for answers that don't fit.
    """

    total = _dollars(person, _TOTAL)
    codes, amounts = _coded_amounts(person)
    told = amounts[0] + amounts[1]
    over = told > total
    scale = np.where(over, total / np.where(over, told, 1.0), 1.0)
    parts = {kind: np.zeros(len(person)) for kind in (*_KINDS, _FEDERAL)}
    for code, amount in zip(codes, amounts, strict=True):
        amount = amount * scale
        # An amount without a code is "other or don't know".
        source = np.where((code == 0) & (amount > 0), _UNKNOWN_CODE, code)
        for value, meaning in US_SURVIVOR_INCOME_SOURCES.items():
            if meaning.kind is not None:
                parts[meaning.kind] += np.where(source == value, amount, 0.0)
        parts[_FEDERAL] += np.where(source == _FEDERAL_CODE, amount, 0.0)
    # Money the two sources don't account for is of an unknown source too.
    parts[_BENEFITS] += np.maximum(total - told, 0.0)
    return pd.DataFrame(parts, index=person.index)


def derive_us_survivor_and_assistance_inputs(
    person: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """The two inputs of a person table that carries their Census columns.

    Empty for a table that carries none of them, which was built before them.
    """

    if not has_us_survivor_and_assistance_sources(person.columns):
        return {}
    return {
        US_FINANCIAL_ASSISTANCE_INPUT: _dollars(
            person, US_FINANCIAL_ASSISTANCE_SOURCE_COLUMN
        ),
        US_SURVIVOR_BENEFITS_INPUT: split_us_survivor_income(person)[
            _BENEFITS
        ].to_numpy(dtype=np.float64),
    }


def us_inputs_nobody_reported(frame: Frame) -> frozenset[str]:
    """The inputs that are zero for everybody because nobody reported the money.

    A small sample can hold nobody with survivor income of codes 6, 7 and 10, a
    rare income, and its all-zero input is right. An input is named only if the
    frame carries the Census columns, they hold no money for it, and it is zero on
    every row. Without the columns the zeros prove nothing.
    """

    person = frame.table("person")
    if not set(US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS) <= set(person.columns):
        return frozenset()
    nobody = set()
    for column, reported in derive_us_survivor_and_assistance_inputs(person).items():
        if column in person.columns and not reported.any():
            values = pd.to_numeric(person[column], errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
            if (values == 0.0).all():
                nobody.add(column)
    return frozenset(nobody)


def us_survivor_income_receipt(person: pd.DataFrame) -> dict[str, object]:
    """How many people each rule for an answer that doesn't fit meets."""

    total = _dollars(person, _TOTAL)
    codes, amounts = _coded_amounts(person)
    told = amounts[0] + amounts[1]
    return {
        "people_with_survivor_income": int((total > 0).sum()),
        "amount_without_a_code": int(
            np.logical_or.reduce(
                [
                    (code == 0) & (amount > 0)
                    for code, amount in zip(codes, amounts, strict=True)
                ]
            ).sum()
        ),
        "code_without_an_amount": int(
            np.logical_or.reduce(
                [
                    (code != 0) & (amount == 0)
                    for code, amount in zip(codes, amounts, strict=True)
                ]
            ).sum()
        ),
        "sources_below_the_total": int((told < total).sum()),
        "sources_above_the_total": int((told > total).sum()),
    }


def us_financial_assistance_report(frame: Frame) -> dict[str, object] | None:
    """Outside help in the file beside the total Census publishes.

    A report, never a verdict: no target holds the input to a total, so this
    says how far the file's weights take it from Census's. ``None`` for a frame
    without the input.
    """

    person = frame.table("person")
    if US_FINANCIAL_ASSISTANCE_INPUT not in person.columns:
        return None
    amount = _dollars(person, US_FINANCIAL_ASSISTANCE_INPUT)
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    published = _PUBLISHED_ASSISTANCE_PEOPLE * _PUBLISHED_ASSISTANCE_MEAN
    total = float((amount * weights).sum())
    return {
        "people": float(weights[amount > 0].sum()),
        "dollars": total,
        "published_people": _PUBLISHED_ASSISTANCE_PEOPLE,
        "published_dollars": published,
        "dollars_over_published": total / published,
        "published_year": 2024,
        "source": (
            "Census Bureau PINC-08, 2025 CPS ASEC, all people 15 and over: the "
            "number with financial assistance from outside the household times "
            "their mean"
        ),
        "source_url": (
            "https://www2.census.gov/programs-surveys/cps/tables/pinc-08/2025/"
            "pinc08_1_1_1.xlsx"
        ),
        "note": (
            "Reported only; no target and no limit. The file pools three CPS "
            "years in their own dollars, so part of any difference is the other "
            "two years' answers."
        ),
    }


@fragmentation_warnings_silenced()
def with_us_survivor_income_by_source(
    frame: Frame, *, diagnostics: dict[str, object]
) -> Frame:
    """Add survivors' pensions and estate income to the survey half's lines.

    Runs after the tax-file copies are final, because their pension amounts
    start from the survey half's. Only survey rows (support clone 0) change;
    every other row keeps its bytes. A frame without the Census columns was
    built before them and is returned as it is.

    Raises:
        ValueError: If the frame carries some of the Census columns, lacks a
            line the money goes to, or holds a blank in such a line for a
            person who gets some.
    """

    person = frame.table("person")
    if not has_us_survivor_and_assistance_sources(person.columns):
        diagnostics.update(applied=False, reason="the frame has no survivor columns")
        return frame
    missing = [
        column
        for column in US_SURVIVOR_INCOME_ROUTED_COLUMNS
        if column not in person.columns
    ]
    if missing:
        raise ValueError(
            f"Survivor income by source requires person column(s) {missing}."
        )
    survey = support_copy_rank_series(person, entity="person").to_numpy() == 0
    answers = person.loc[survey]
    split = split_us_survivor_income(answers)
    taxable = TAXABLE_PENSION_FRACTION
    added = {
        "taxable_private_pension_income": split[_PRIVATE] * taxable,
        "tax_exempt_private_pension_income": split[_PRIVATE] * (1.0 - taxable),
        "taxable_public_pension_income": split[_PUBLIC] * taxable,
        "tax_exempt_public_pension_income": split[_PUBLIC] * (1.0 - taxable),
        "taxable_federal_pension_income": split[_FEDERAL] * taxable,
        "estate_income": split[_ESTATE],
    }
    columns = {}
    for column in US_SURVIVOR_INCOME_ROUTED_COLUMNS:
        values = person[column].to_numpy(copy=True)
        if not np.issubdtype(values.dtype, np.floating):
            raise ValueError(
                f"Survivor income by source requires a float {column}, not "
                f"{values.dtype}."
            )
        amount = added[column].to_numpy(dtype=np.float64)
        rows = np.flatnonzero(survey)[amount > 0]
        if blanks := int(np.isnan(values[rows]).sum()):
            raise ValueError(
                f"{column} is blank for {blanks} people with survivor income to "
                "add to it, and a blank would swallow the amount."
            )
        values[rows] += amount[amount > 0]
        columns[column] = values
    diagnostics.update(
        us_survivor_income_receipt(answers),
        applied=True,
        survey_people=int(survey.sum()),
        people_added_to={
            column: int((added[column] > 0).sum())
            for column in US_SURVIVOR_INCOME_ROUTED_COLUMNS
        },
    )
    return frame.with_columns("person", **columns)
