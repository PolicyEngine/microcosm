"""Survey-to-survey backcast inputs: CPS ASEC income years as frames.

The registered gate for a change to the default projection method (W13 in
``docs/static-aging-survey-backcast-registration.md``) projects one CPS ASEC
income year to a later one with each method, and scores each projection
against the later year measured the same way. Nothing here runs it. This
module supplies the pieces the run needs:

* :func:`read_asec_year_frame` reads one processed CPS ASEC H5 (the files
  ``microcosm.build.us_runtime.asec_sources`` pins) into a US frame. It builds
  the units with :func:`~microcosm.build.us_runtime.asec_pool.build_pooled_asec_unit_frame`
  (one year, weighted by ``HSUP_WGT``), carries the raw ASEC values onto input
  leaves with :func:`~microcosm.build.us_runtime.cps_carried.derive_us_cps_carried_inputs`
  (including the four-way Social Security split by ``RESNSS1`` and
  ``RESNSS2``, and the public and private pension split, which needs the
  pension-source sidecar for a person who reports one of each), and adds
  the SSA age cells.
* :func:`survey_backcast_inputs` measures the target year's realized inputs
  on the later frame: person counts by age cell and sex, the population, and
  the Social Security total. Every input carries :data:`ASEC_SERIES`.
* :func:`survey_backcast_actuals` measures the registered quantities on both
  frames, as the base-year and target-year actuals of the same series.

A method that reweights to the later year's cells fits each cell, but the
population total and every registered age-by-sex group span several cells,
so each row is held out with ``constituents_fitted`` set. The cells' inputs are measured on the same two
frames as the actuals, so static aging's target for each cell is the later
frame's own count: the group's error is the calibration's residual, not
evidence of composition. The population total is targeted under uniform
growth. A method that factors Social Security to the later year's total fits
that total, and the harness tags it ``targeted``. The Social Security rows by
type are held out under every method: they are the test. Every type column
follows the one total, so uniform growth per capita and static aging both
predict each type's amount at the total's growth: the amounts by type are
the same under the two, and only the counts and averages tell them apart.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.asec_pool import (
    AsecSource,
    build_pooled_asec_unit_frame,
    load_asec_h5_tables,
)
from microcosm.build.us_runtime.cps_carried import (
    CPS_CARRIED_PERSON_INPUTS,
    CPS_CARRIED_SPM_UNIT_INPUTS,
    derive_us_cps_carried_inputs,
)
from microcosm.build.us_runtime.static_aging_backcast import (
    AGE_CELL_COLUMN,
    SOCIAL_SECURITY_COLUMNS,
    _read_path,
    _require_unchanged,
    _sha256,
    us_quantity,
    with_age_cells,
)
from microcosm.calibrate.backcast import (
    _NUMPY_FLOAT_TYPES,
    _NUMPY_INTEGER_TYPES,
    AMOUNT,
    COUNT,
    REALIZED,
    Actual,
    ActualSet,
    BackcastInputError,
    ProjectionInputs,
    Quantity,
    Source,
    _column_values,
    _exact,
    _frame_weights,
    _is_integer,
    _is_one_of,
    _member_key,
    _missing,
    _read_collection,
    _shown,
    _text,
    _typed,
    actuals_from_frame,
    measure_quantity,
)
from microcosm.calibrate.static_aging import COUNT as CELL_COUNT
from microcosm.calibrate.static_aging import (
    YEAR,
    DemographicProjection,
    SeriesProjection,
)
from microcosm.frame import Frame

__all__ = [
    "ASEC_SERIES",
    "KNOWN_WRONG_METHOD",
    "REGISTERED_PAIRS",
    "SOCIAL_SECURITY_TOTAL",
    "SURVEY_BACKCAST_QUANTITIES",
    "SurveyYear",
    "read_asec_year_frame",
    "survey_backcast_actuals",
    "survey_backcast_inputs",
]

#: The series of every value measured on a CPS ASEC frame read by
#: :func:`read_asec_year_frame`: weighted estimates from one survey on one
#: processing, the same in every income year.
ASEC_SERIES = "census.cps_asec.microcosm_processed.weighted_estimate"

#: The name of the Social Security total in the inputs' series.
SOCIAL_SECURITY_TOTAL = "cps_asec_social_security"

#: Proposed income-year pairs (base, target), for the registration to fix.
#: Social Security rows run on 2018 to 2023: before the Social Security
#: Fairness Act and the policyengine-us 2023 to 2024 series break. They need
#: one new pin, income year 2018. Other rows also run on 2022 to 2025, from
#: existing pins.
REGISTERED_PAIRS: dict[str, tuple[int, int]] = {
    "social_security": (2018, 2023),
    "other": (2022, 2025),
}

#: The method the registered test must fail: uniform growth per capita, the
#: projection policyengine-us 2.145.3 applies. It keeps the age structure, so
#: recipient counts grow with the population and averages absorb the rest.
KNOWN_WRONG_METHOD = "uniform_per_capita"

#: Quantities scored on both frames. The Census quantities are the population
#: and age-by-sex groups, each spanning several SSA age cells (held out, with
#: their constituent cells fitted, under a method that reweights to the later
#: year's cells); the SSA quantities are Social Security receipt by type,
#: measured as persons with receipt in the income year and their annual
#: amounts.
SURVEY_BACKCAST_QUANTITIES: tuple[str, ...] = (
    "census_population_total",
    "census_population_under_18_male",
    "census_population_under_18_female",
    "census_population_18_to_64_male",
    "census_population_18_to_64_female",
    "census_population_65_plus_male",
    "census_population_65_plus_female",
    "ssa_retirement",
    "ssa_disability",
    "ssa_survivors",
    "ssa_dependents",
    "ssa_beneficiaries",
    "ssa_oasdi_benefit_payments",
)

_CELLS = (AGE_CELL_COLUMN, "is_female")


@dataclass(frozen=True)
class SurveyYear:
    """One observed survey year: its frame, income year and provenance."""

    frame: Frame
    income_year: int
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Read once, as the harness reads a year: an integer of its own type.
        if not isinstance(self.frame, Frame):
            raise BackcastInputError(
                f"A survey year's frame is a Frame, not a {type(self.frame).__name__}."
            )
        if not _is_integer(self.income_year):
            raise BackcastInputError(
                f"The income year must be an integer: {_typed(self.income_year)}."
            )
        object.__setattr__(self, "income_year", int(self.income_year))


def _survey(value: Any, what: str) -> SurveyYear:
    """A survey year read as its own class, so its fields are the ones its
    constructor read."""
    if type(value) is not SurveyYear:
        raise BackcastInputError(
            f"The {what} survey year is a SurveyYear, not a {type(value).__name__}."
        )
    return value


def read_asec_year_frame(
    path: str | Path,
    income_year: int,
    *,
    census_person_source: Path | None = None,
    public_assistance_type_source: pd.DataFrame | None = None,
    pension_source: pd.DataFrame | None = None,
    tax_unit_mode: str = "policyengine",
) -> SurveyYear:
    """One processed CPS ASEC income year as a US frame with carried inputs.

    The frame keeps the metadata unit construction gives it; the income year
    and the pooling receipt travel beside it in the returned
    :class:`SurveyYear`.

    The survey reader stores each raw household weight w as w ×
    ``ASEC_WEIGHT_SCALE`` (the float nearest 0.01), times a pool scale that
    is exactly 1 for one year, rounded once. That is within 1.19 parts in
    2**53 of w/100. The frame stores that weight.

    Without a Census person source the frame carries no interest
    (``taxable_interest_income`` defaults to zero). The registered population
    and Social Security quantities never use interest, and ``INT_VAL`` includes
    interest credited inside retirement accounts.

    Args:
        path: A processed CPS ASEC H5 (``census_cps_<income year>.h5``) with
            ``person`` and ``household`` tables.
        income_year: The income year the file describes (survey year minus
            one). The frame describes this year.
        census_person_source: The year's pinned Census person file for
            restoring and verifying reviewed columns, including
            ``TRDINT_VAL`` for interest outside retirement accounts (see
            :class:`~microcosm.build.us_runtime.asec_pool.AsecSource`).
        public_assistance_type_source: The ``PAW_TYP`` sidecar
            :func:`~microcosm.build.us_runtime.cps_carried.derive_us_cps_carried_inputs`
            needs when the H5 has positive ``PAW_VAL`` rows and no ``PAW_TYP``.
        pension_source: The pension-source sidecar
            (:func:`~microcosm.build.us_runtime.pension_source.load_asec_pension_sources`)
            the carried inputs need when a person reports both a public and a
            private pension and the H5 has no ``PEN_VAL1`` and ``PEN_VAL2``;
            without it such a file is refused (microcosm#1068). Its pins
            cover income years 2022 to 2025.
        tax_unit_mode: Passed to unit construction.
    """
    if not _is_integer(income_year):
        raise BackcastInputError(
            f"The income year must be an integer: {_typed(income_year)}."
        )
    income_year = int(income_year)
    mode = _text(tax_unit_mode)
    if mode is None:
        raise BackcastInputError(
            f"tax_unit_mode is a string, not {_typed(tax_unit_mode)}."
        )
    # The file is named once: the digest, the raw-code check, unit
    # construction and the second digest all read this one path.
    file = _read_path(path, "The ASEC H5")
    # The raw codes are checked as the file holds them, before unit
    # construction reads A_AGE (its tax units read ages as integers) and
    # before the carried inputs read both. Census column restoration neither
    # supplies nor replaces A_AGE or A_SEX (it refuses an A_AGE that
    # disagrees with its member), so the file's own columns are the ones
    # every later step reads. Unit construction reads the file again: its
    # bytes must be the ones checked.
    digest = _sha256(file)
    tables = load_asec_h5_tables(file)
    _require_raw_age_and_sex(tables["person"])
    _require_raw_columns(tables)
    frame, pooled = build_pooled_asec_unit_frame(
        [
            AsecSource(
                year=income_year,
                path=file,
                census_person_source=census_person_source,
            )
        ],
        target_year=income_year,
        tax_unit_mode=mode,
    )
    _require_unchanged(file, digest)
    _require_no_carried_columns(frame)
    if census_person_source is None:
        frame = frame.replace_tables(
            person=frame.person.drop(columns=["INT_VAL", "TRDINT_VAL"], errors="ignore")
        )
    frame = derive_us_cps_carried_inputs(
        frame,
        public_assistance_type_source=public_assistance_type_source,
        pension_source=pension_source,
    )
    return SurveyYear(
        frame=with_age_cells(frame),
        income_year=income_year,
        provenance={"path": str(file), "pooling": dict(pooled)},
    )


#: The raw person codes unit construction and the carried inputs read, and
#: the codes each may hold.
_RAW_CODES = (
    ("A_AGE", "a whole number of years from 0 to 150", tuple(range(151))),
    ("A_SEX", "1 (male) or 2 (female)", (1, 2)),
)


def _require_raw_age_and_sex(person: pd.DataFrame) -> None:
    """Refuse a survey file whose raw age or sex is not a whole code.

    Unit construction reads ``A_AGE`` as an integer, the carried inputs read
    ``A_AGE`` and ``A_SEX`` for ``age`` and ``is_female`` (a missing or
    unreadable value as 0, so a sex coded 3 reads as male), and the Social
    Security split reads ``A_AGE`` on its own, whatever derived age a file
    carries. Each code is read as the file holds it, never converted first:
    a Python or NumPy integer, or a Python or NumPy float holding a whole
    number (64.0 is 64), in the code's range. A string, a boolean, a
    duration, a complex number, a fractional value (30.5 is not read as 30)
    and a Fraction or decimal of any value are refused. The carried inputs
    convert each code with ``pd.to_numeric`` and an integer cast; a test
    runs each accepted type through that conversion and finds it unchanged,
    and only those types are accepted, so no value is rounded, truncated or
    zeroed into a valid code. A
    NumPy column of another kind (boolean, duration, date, complex or text)
    is refused whole; a pandas column of another type is read value by
    value, as an object column is. Age and sex are refused separately, each
    naming examples."""
    for raw, meaning, codes in _RAW_CODES:
        if raw not in person.columns:
            raise BackcastInputError(
                f"The survey file's person table has no {raw}; each person "
                f"needs {meaning}."
            )
        values = _column_values(person[raw])
        kind = values.dtype.kind
        if kind in "iuf":
            # Compared exactly: NumPy compares a float with a small integer
            # without rounding either, and NaN equals no code.
            valid = np.isin(values, codes)
        elif kind == "O":
            allowed = set(codes)
            valid = np.array([_is_code(value, allowed) for value in values], dtype=bool)
        else:
            # Booleans, durations, dates, complex numbers or text.
            valid = np.zeros(len(values), dtype=bool)
        bad = np.flatnonzero(~valid)
        if len(bad):
            examples = ", ".join(_shown(value) for value in values[bad[:3]])
            raise BackcastInputError(
                f"The survey file's {raw} has {len(bad)} "
                f"{'value that is' if len(bad) == 1 else 'values that are'} "
                f"missing or not {meaning}, for example {examples}."
            )


def _is_code(value: object, allowed: set[int]) -> bool:
    """Whether one stored value is a whole number in ``allowed``, read
    exactly, of a type the carried inputs read as that number: a Python or
    NumPy integer or float, matched by identity (a boolean, a Fraction and a
    decimal are not codes)."""
    kind = type(value)
    if not (
        kind is int
        or kind is float
        or _is_one_of(kind, _NUMPY_INTEGER_TYPES)
        or _is_one_of(kind, _NUMPY_FLOAT_TYPES)
    ):
        return False
    exact = _exact(value)
    return exact is not None and exact.denominator == 1 and exact.numerator in allowed


#: The raw columns that household membership, the household weight and
#: state, the Social Security split and the person relationships read, which
#: unit construction and the carried inputs coerce or fill, as (table,
#: column, what each value must be, whole, least value), beside ``A_AGE`` and
#: ``A_SEX`` (:data:`_RAW_CODES`). Unit construction joins persons to
#: households by ``PH_SEQ`` and ``H_SEQ``, through float64 when their types
#: differ, so each must be stored as NumPy ``int64``, ``uint64`` or
#: ``float64`` (:data:`_ID_DTYPES`) and hold whole numbers of at most 2**53:
#: those three types hold every such id exactly and match it in every
#: pairing. It reads the
#: household weight as ``pd.to_numeric(errors="coerce")`` filled with 0 and
#: the state code as int64; in every file its marital units read the line
#: and spouse codes through float64, a missing or negative one as 0, and its
#: tax units read the parent codes; when the file has no ``A_EXPRRP``, its
#: relationship recode reads all four, filled with 0. The carried inputs
#: read ``SS_VAL``, ``RESNSS1`` and ``RESNSS2`` filled with 0 (the codes
#: through float64), and an absent column as all zeros. The Census API
#: codebooks for survey years 2023, 2024 and 2026
#: (``api.census.gov/data/<year>/cps/asec/mar/variables/<NAME>.json``; the
#: 2026 one has no ``GESTFIPS`` entry, and 2023 and 2024 code it 1 to 56)
#: give none of these columns a negative value except the parent codes,
#: whose -1 is "No Parent 1 present" (``PEPAR1``) and "No Parent 2 present"
#: (``PEPAR2``), beside line numbers 1 to 16; unit construction reads a
#: parent only from a code above 0, so -1 reads as no parent. No column here
#: is an income that can be a loss: ``SS_VAL`` runs from 0 to 99999. Codes
#: are bounded by 2**53, which every code reader's float64 holds exactly;
#: the codebooks' largest code is 56. Unit construction also coerces
#: ``A_MARITL``, ``A_EXPRRP``, ``PF_SEQ`` and ``SPM_ID``, which only tax,
#: family and SPM units read; they are not checked, since every registered
#: survey-backcast quantity is a person count or amount weighted by the
#: household weight, and :func:`survey_backcast_actuals` refuses any other.
_RAW_NUMBERS = (
    ("household", "H_SEQ", "a whole, nonnegative id of at most 2**53", True, 0),
    ("person", "PH_SEQ", "a whole, nonnegative id of at most 2**53", True, 0),
    ("household", "HSUP_WGT", "a finite, nonnegative number", False, 0),
    ("household", "GESTFIPS", "a whole, nonnegative code", True, 0),
    ("person", "SS_VAL", "a finite, nonnegative amount", False, 0),
    ("person", "RESNSS1", "a whole, nonnegative code", True, 0),
    ("person", "RESNSS2", "a whole, nonnegative code", True, 0),
)
_RAW_RELATIONSHIP_NUMBERS = (
    ("person", "A_LINENO", "a whole, nonnegative line number", True, 0),
    ("person", "A_SPOUSE", "a whole, nonnegative line number", True, 0),
    ("person", "PEPAR1", "a whole line number, or -1 for none", True, -1),
    ("person", "PEPAR2", "a whole line number, or -1 for none", True, -1),
)
#: The largest whole code a float64 holds with every smaller one.
_LARGEST_CODE = 2**53
#: The NumPy types a household or person id column may be stored as.
_ID_DTYPES = (np.dtype(np.int64), np.dtype(np.uint64), np.dtype(np.float64))
#: The least positive raw household weight the reader takes, 100·2**-1022:
#: the reader scales each weight by the float nearest 0.01, and this is the
#: least raw weight whose scaled weight is a normal float.
_LEAST_RAW_WEIGHT = Fraction(100, 2**1022)
#: The largest raw household weight the reader takes, which keeps the pool's
#: person-weight total finite.
_MOST_RAW_WEIGHT = 2**53


def _require_raw_columns(tables: Mapping[str, pd.DataFrame]) -> None:
    """Refuse a survey file whose raw columns, among those household
    membership, weights and state, the Social Security split and person
    relationships read, unit construction or the carried inputs would
    coerce or fill.

    Each column :data:`_RAW_NUMBERS` and :data:`_RAW_RELATIONSHIP_NUMBERS`
    name must be present (``GESTFIPS`` only where present: unit construction
    reads it only then), and each value a Python or NumPy integer or float
    (not a boolean, string, decimal or duration), finite, at least its least
    value, and held exactly by the reader: a float for an amount or weight,
    a whole number of at most 2**53 for a code, which its readers take
    through float64. A missing, non-numeric, nonfinite, negative or lossy
    value would otherwise be read as 0 or rounded, silently. ``PERIDNUM``,
    which unit construction reads as text, must be a string or an integer
    in every row: under pandas 3, a missing value stays missing and a float
    reads as its float text (``1e16`` as ``"1e+16"``), which matches no
    integer id's text. The household ``H_SEQ`` must hold no missing or repeated
    value: unit construction keeps the first household row of a repeated id
    (its weight and state) and gives every person of both households that
    weight, and matches a missing id to a missing one. ``H_SEQ`` and
    ``PH_SEQ`` must be stored as NumPy ``int64``, ``uint64`` or ``float64``;
    any other storage (an object, categorical or pandas extension column, a
    narrower integer or float, a long double) is refused by name before any
    value is read. A household weight ``HSUP_WGT`` must be 0, or from
    100·2**-1022 to 2**53, compared exactly: below that, its scaled weight
    would not be a normal float; above it, the pool's weight total could
    leave a float's range. Each column is refused on its own, naming
    examples."""
    person = tables["person"]
    household = tables["household"]
    for table, column in (("household", "H_SEQ"), ("person", "PH_SEQ")):
        if column not in tables[table].columns:
            continue  # Refused below as absent.
        dtype = tables[table][column].dtype
        if not (isinstance(dtype, np.dtype) and dtype in _ID_DTYPES):
            raise BackcastInputError(
                f"The survey file's {table} {column} is stored as {dtype}; the "
                "reader takes ids stored as NumPy int64, uint64 or float64, "
                "which hold every whole id up to 2**53 exactly and match in "
                "every pairing."
            )
    if "H_SEQ" in household.columns:
        ids = household["H_SEQ"]
        missing = np.flatnonzero(np.asarray(ids.isna(), dtype=bool))
        repeated = ids[ids.duplicated(keep=False) & ~ids.isna()]
        if len(missing) or len(repeated):
            shown = [_shown(value) for value in repeated.head(3)]
            raise BackcastInputError(
                f"The survey file's household H_SEQ has {len(missing)} missing "
                f"and {len(repeated)} repeated values"
                + (f" (repeated: {', '.join(shown)})" if shown else "")
                + "; unit construction would merge those households under "
                "the first row's weight."
            )
    checks = [*_RAW_NUMBERS, *_RAW_RELATIONSHIP_NUMBERS]
    for table, column, meaning, whole, least in checks:
        frame = tables[table]
        if column not in frame.columns:
            if table == "household" and column == "GESTFIPS":
                continue  # Unit construction reads it only when present.
            raise BackcastInputError(
                f"The survey file's {table} table has no {column}; each row "
                f"needs {meaning}."
            )
        values = _column_values(frame[column])
        bad = np.flatnonzero(~_raw_numbers_ok(values, whole=whole, least=least))
        if len(bad):
            examples = ", ".join(_shown(value) for value in values[bad[:3]])
            raise BackcastInputError(
                f"The survey file's {table} {column} has {len(bad)} "
                f"{'value that is' if len(bad) == 1 else 'values that are'} "
                f"missing or not {meaning}, held exactly, for example {examples}."
            )
    _require_weight_range(_column_values(household["HSUP_WGT"]))
    if "PERIDNUM" in person.columns:
        values = _column_values(person["PERIDNUM"])
        if values.dtype.kind in "iu":
            return
        if values.dtype.kind == "O":
            valid = np.array(
                [
                    type(value) is str
                    or type(value) is int
                    or _is_one_of(type(value), _NUMPY_INTEGER_TYPES)
                    for value in values
                ],
                dtype=bool,
            )
        else:
            valid = np.zeros(len(values), dtype=bool)
        bad = np.flatnonzero(~valid)
        if len(bad):
            examples = ", ".join(_shown(value) for value in values[bad[:3]])
            raise BackcastInputError(
                f"The survey file's person PERIDNUM has {len(bad)} "
                f"{'value that is' if len(bad) == 1 else 'values that are'} "
                "missing or neither text nor an integer, for example "
                f"{examples}; unit construction reads each as text."
            )


def _require_weight_range(values: np.ndarray) -> None:
    """Refuse a raw household weight above 0 and below 100·2**-1022, or
    above 2**53, comparing exact values. Each value is already a number a
    float holds exactly (:func:`_require_raw_columns`)."""
    kind = values.dtype.kind
    if kind in "iu":
        # A whole weight above 0 is at least 1, far above the least one.
        bad = values > _MOST_RAW_WEIGHT
    elif kind == "f" and values.dtype.itemsize <= 8:
        # NumPy float64 scalars, so a narrower float compares as float64,
        # exactly; both bounds are floats.
        least = np.float64(_LEAST_RAW_WEIGHT)
        most = np.float64(_MOST_RAW_WEIGHT)
        bad = ((values > 0) & (values < least)) | (values > most)
    else:
        # Object columns and long doubles, value by value, as fractions.
        bad = np.array(
            [
                0 < exact < _LEAST_RAW_WEIGHT or exact > _MOST_RAW_WEIGHT
                for exact in (_exact(value) for value in values)
            ],
            dtype=bool,
        )
    found = np.flatnonzero(bad)
    if len(found):
        examples = ", ".join(_shown(value) for value in values[found[:3]])
        raise BackcastInputError(
            f"The survey file's household HSUP_WGT has {len(found)} "
            f"{'value that is' if len(found) == 1 else 'values that are'} above "
            "0 and below 100 * 2**-1022, or above 2**53, for example "
            f"{examples}: the reader scales each weight by the float nearest "
            "0.01, so a smaller positive weight would not scale to a normal "
            "float, and it takes a weight of at most 2**53, which keeps the "
            "pool's weight total finite."
        )


def _require_no_carried_columns(frame: Frame) -> None:
    """Refuse a pooled frame that already holds a column the carried inputs
    derive (:data:`~microcosm.build.us_runtime.cps_carried.CPS_CARRIED_PERSON_INPUTS`
    on persons, :data:`~microcosm.build.us_runtime.cps_carried.CPS_CARRIED_SPM_UNIT_INPUTS`
    on SPM units). The carried inputs keep a column they find, so a pooled
    column of that name would stand in for the value they derive. Names are
    compared as the carried inputs compare them, by membership in the
    table's columns, and every one found is named."""
    held = [
        f"{entity} {name}"
        for entity, names in (
            ("person", CPS_CARRIED_PERSON_INPUTS),
            ("spm_unit", CPS_CARRIED_SPM_UNIT_INPUTS),
        )
        for name in sorted(names)
        if name in frame.table(entity).columns
    ]
    if held:
        raise BackcastInputError(
            f"The pooled survey frame already holds {len(held)} "
            f"{'column' if len(held) == 1 else 'columns'} the carried inputs "
            f"derive: {', '.join(held)}. The carried inputs keep a column they "
            "find, so each would stand in for the value they derive."
        )


def _raw_numbers_ok(values: np.ndarray, *, whole: bool, least: int) -> np.ndarray:
    """Whether each raw value is a number the reader converts exactly: a
    float (``whole`` false) or a whole number of at most 2**53 (``whole``
    true), finite and at least ``least``. A float wider than float64 (a long
    double on Linux) is read value by value, as the readers round it."""
    kind = values.dtype.kind
    if kind == "f" and values.dtype.itemsize > 8:
        values = np.array(list(values), dtype=object)
        kind = "O"
    if kind in "iu":
        ok = values >= least
        if whole:
            ok &= values <= _LARGEST_CODE
            return ok
        # An integer past 2**53 may not be a float exactly.
        large = np.flatnonzero(ok & ((values > 2**53) | (values < -(2**53))))
        for i in large:
            ok[i] = int(float(values[i])) == int(values[i])
        return ok
    if kind == "f":
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(values) & (values >= least)
            if whole:
                ok &= (np.floor(values) == values) & (np.abs(values) <= _LARGEST_CODE)
        return ok
    if kind == "O":
        return np.array(
            [_raw_number_ok(value, whole=whole, least=least) for value in values],
            dtype=bool,
        )
    # Booleans, durations, dates, complex numbers or text.
    return np.zeros(len(values), dtype=bool)


def _raw_number_ok(value: object, *, whole: bool, least: int) -> bool:
    kind = type(value)
    if not (
        kind is int
        or kind is float
        or _is_one_of(kind, _NUMPY_INTEGER_TYPES)
        or _is_one_of(kind, _NUMPY_FLOAT_TYPES)
    ):
        return False
    exact = _exact(value)
    if exact is None or exact < least:
        return False
    if whole:
        return exact.denominator == 1 and abs(exact.numerator) <= _LARGEST_CODE
    try:
        return Fraction(float(exact)) == exact
    except OverflowError:
        return False


def _cell_counts(frame: Frame, year: int) -> pd.DataFrame:
    person = frame.person
    missing = sorted(set(_CELLS) - set(person.columns))
    if missing:
        raise BackcastInputError(
            f"The survey frame lacks {missing}; read it with read_asec_year_frame."
        )
    weights = _frame_weights(frame, frame.schema.person_entity)
    # astype(bool) would read a missing sex, or a sex coded 2, as female.
    absent = np.zeros(len(person), dtype=bool)
    for column in _CELLS:
        absent |= _missing(_column_values(person[column]))
    missing = int(absent.sum())
    if missing:
        raise BackcastInputError(
            f"The survey frame has {missing} persons with no age cell or sex; "
            "a cell count would misplace them."
        )
    table = pd.DataFrame(
        {
            AGE_CELL_COLUMN: _age_cells(_column_values(person[AGE_CELL_COLUMN])),
            "is_female": _female(_column_values(person["is_female"])),
            CELL_COUNT: weights,
        }
    )
    counts = table.groupby(list(_CELLS), as_index=False)[CELL_COUNT].sum()
    counts.insert(0, YEAR, year)
    return counts


def _age_cells(values: np.ndarray) -> np.ndarray:
    """Age cells as int64, each read by its exact value before anything
    groups them: an integer of a Python or NumPy integer type, or a whole
    float of a Python or NumPy float type (matched by identity, as
    :func:`_is_code` reads codes). Any other value is refused, never
    grouped: grouped as given, a value whose type compares and hashes as
    another number (18 as 17) would join that number's cell."""
    kind = values.dtype.kind
    bad: list[Any] = []
    if kind in "iu":
        if len(values) and int(values.max()) > np.iinfo(np.int64).max:
            bad = [
                int(value) for value in values if int(value) > np.iinfo(np.int64).max
            ]
        else:
            return values.astype(np.int64)
    elif kind == "f":
        whole = np.isfinite(values) & (np.floor(values) == values)
        # int64 holds -2**63 but not 2**63.
        whole &= (values >= -(2.0**63)) & (values < 2.0**63)
        if whole.all():
            return values.astype(np.int64)
        bad = values[~whole].tolist()
    elif kind == "O":
        read = []
        for value in values:
            number = type(value)
            exact = (
                _exact(value)
                if _is_integer(value)
                or number is float
                or _is_one_of(number, _NUMPY_FLOAT_TYPES)
                else None
            )
            if (
                exact is None
                or exact.denominator != 1
                or not (
                    np.iinfo(np.int64).min <= exact.numerator <= np.iinfo(np.int64).max
                )
            ):
                bad.append(value)
            else:
                read.append(exact.numerator)
        if not bad:
            return np.array(read, dtype=np.int64)
    else:
        bad = list(values[:3])
    examples = ", ".join(_shown(value) for value in bad[:3])
    raise BackcastInputError(
        f"The survey frame's {AGE_CELL_COLUMN} holds a value that is not a whole "
        "number of a Python or NumPy integer or float type within int64's "
        f"range, for example {examples}; a cell count would group it by its "
        "own comparison."
    )


def _female(values: np.ndarray) -> np.ndarray:
    """``is_female`` as booleans, each value read by its exact value: a
    boolean, or a number equal to 0 or 1. Any other value (2, 0.5, a string,
    a complex number, a date or a duration, a subclass of a number type) is
    refused, never converted: ``astype(bool)`` reads each of them as female
    or not."""
    kind = values.dtype.kind
    if kind == "b":
        return values.astype(bool)
    if kind in "iuf":
        if np.isin(values, (0, 1)).all():
            return values == 1
    elif kind == "O":
        keys = []
        for value in values:
            try:
                keys.append(_member_key(value))
            except TypeError:
                keys.append(None)
        if all(key in _SEX_KEYS for key in keys):
            return np.array([key == _SEX_KEYS[1] for key in keys], dtype=bool)
    raise BackcastInputError(
        "The survey frame's is_female holds a value other than a boolean, 0 or 1 "
        f"(its values are {values.dtype})."
    )


#: The values ``is_female`` may hold, as :func:`_member_key` reads them.
_SEX_KEYS = (("number", 0), ("number", 1))


def _require_same_grid(
    base: pd.DataFrame, base_year: int, target: pd.DataFrame, target_year: int
) -> None:
    """Refuse two years' cell counts unless they hold the same cells, each
    with positive weight in both years or in neither. A cell one year holds
    and the other does not, or one with positive weight in one year only, is
    named, with the weight its persons carry in each year."""
    grids = {}
    for year, counts in ((base_year, base), (target_year, target)):
        grids[year] = {
            (int(age), bool(female)): float(count)
            for age, female, count in counts[[*_CELLS, CELL_COUNT]].itertuples(
                index=False
            )
        }

    def held(year: int, cell: tuple[int, bool]) -> str:
        if cell not in grids[year]:
            return f"no persons in {year}"
        weight = "positive weight" if grids[year][cell] > 0 else "zero weight only"
        return f"{weight} in {year}"

    differing = []
    for cell in sorted(set(grids[base_year]) | set(grids[target_year])):
        sides = [held(year, cell).split(" in ")[0] for year in (base_year, target_year)]
        if sides[0] != sides[1]:
            age, female = cell
            differing.append(
                f"age cell {age}, {'female' if female else 'male'} "
                f"({held(base_year, cell)}, {held(target_year, cell)})"
            )
    if differing:
        more = len(differing) - 5
        raise BackcastInputError(
            f"The {base_year} and {target_year} frames hold different age-by-sex "
            f"cells: {'; '.join(differing[:5])}"
            f"{f', and {more} more' if more > 0 else ''}. Both years must hold "
            "the same cells, each with positive weight in both or in neither: "
            "every year of the projection must carry the same cells."
        )


def _measure(frame: Frame, quantity: Quantity, metric: str) -> float:
    return float(measure_quantity(frame, quantity)[metric])


def survey_backcast_inputs(
    base: SurveyYear, target: SurveyYear, *, source: str = ""
) -> ProjectionInputs:
    """Realized inputs for projecting ``base`` to ``target``'s year.

    Each input is measured on the survey frames, so each carries
    :data:`ASEC_SERIES`: person counts by SSA age cell and sex, the weighted
    population, and the Social Security total (the four type columns summed,
    which every type column follows).

    The two years must hold the same age-by-sex cells, each with positive
    weight in both years or in neither: a cell either frame holds a person
    in and the other does not, or one with positive weight in one year only,
    is refused by name, as every reader of the projection refuses years
    that carry different cells.
    """
    base, target = _survey(base, "base"), _survey(target, "target")
    base_year, target_year = base.income_year, target.income_year
    if target_year <= base_year:
        raise BackcastInputError(
            f"The target frame ({target_year}) must follow the base ({base_year})."
        )
    base_counts = _cell_counts(base.frame, base_year)
    target_counts = _cell_counts(target.frame, target_year)
    _require_same_grid(base_counts, base_year, target_counts, target_year)
    counts = pd.concat([base_counts, target_counts], ignore_index=True)
    population_quantity = us_quantity("census_population_total")
    payments = us_quantity("ssa_oasdi_benefit_payments")
    frames = {base_year: base.frame, target_year: target.frame}
    population = {
        year: _measure(frame, population_quantity, COUNT)
        for year, frame in frames.items()
    }
    total = {year: _measure(frame, payments, AMOUNT) for year, frame in frames.items()}
    described = source or "CPS ASEC income years measured on Microcosm-read frames"
    return ProjectionInputs(
        demographics=DemographicProjection(
            counts=counts, cells=_CELLS, source=described
        ),
        population=population,
        vintage=REALIZED,
        series=SeriesProjection(totals={SOCIAL_SECURITY_TOTAL: total}),
        column_series={
            column: SOCIAL_SECURITY_TOTAL for column in SOCIAL_SECURITY_COLUMNS
        },
        source=described,
        demographics_series=ASEC_SERIES,
        population_series=ASEC_SERIES,
        series_ids={SOCIAL_SECURITY_TOTAL: ASEC_SERIES},
    )


def survey_backcast_actuals(
    base: SurveyYear,
    target: SurveyYear,
    *,
    source: Source,
    quantities: Sequence[str] = SURVEY_BACKCAST_QUANTITIES,
) -> ActualSet:
    """The registered quantities measured on both frames, one series. Only
    registered quantities (or some of them) are measured; any other name is
    refused, since the survey reader checks only the raw columns they read.

    Values are calendar-year receipt and amounts (the ASEC's income-year
    concept) and persons as surveyed in March of the following year; both
    years are measured the same way, so their growth compares like with like.
    """
    names = _read_collection(
        quantities, "quantities", BackcastInputError, item="quantity name"
    )
    # The reader checks the raw columns the registered quantities read
    # (:func:`_require_raw_columns`): each counts or sums persons on the
    # household weight. Another US quantity can read tax, family or SPM
    # units, whose raw columns the reader does not check.
    unregistered = [name for name in names if name not in SURVEY_BACKCAST_QUANTITIES]
    if unregistered:
        raise BackcastInputError(
            f"The survey backcast measures only its registered quantities, not "
            f"{', '.join(map(repr, unregistered))}: the survey reader checks "
            "only the raw columns those read."
        )
    chosen = [us_quantity(name) for name in names]
    actuals: list[Actual] = []
    for survey in (_survey(base, "base"), _survey(target, "target")):
        actuals += actuals_from_frame(
            survey.frame,
            chosen,
            year=survey.income_year,
            period="cps_asec_income_year",
            series=ASEC_SERIES,
            source=source,
        )
    return ActualSet(actuals)
