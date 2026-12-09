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
  ``RESNSS2``), and adds the SSA age cells.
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
from pathlib import Path
from typing import Any

import pandas as pd

from microcosm.build.us_runtime.asec_pool import (
    AsecSource,
    build_pooled_asec_unit_frame,
)
from microcosm.build.us_runtime.cps_carried import derive_us_cps_carried_inputs
from microcosm.build.us_runtime.static_aging_backcast import (
    AGE_CELL_COLUMN,
    SOCIAL_SECURITY_COLUMNS,
    us_quantity,
    with_age_cells,
)
from microcosm.calibrate.backcast import (
    AMOUNT,
    COUNT,
    REALIZED,
    Actual,
    ActualSet,
    BackcastInputError,
    ProjectionInputs,
    Quantity,
    Source,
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


def read_asec_year_frame(
    path: str | Path,
    income_year: int,
    *,
    census_person_source: Path | None = None,
    public_assistance_type_source: pd.DataFrame | None = None,
    tax_unit_mode: str = "policyengine",
) -> SurveyYear:
    """One processed CPS ASEC income year as a US frame with carried inputs.

    The frame keeps the metadata unit construction gives it; the income year
    and the pooling receipt travel beside it in the returned
    :class:`SurveyYear`.

    Args:
        path: A processed CPS ASEC H5 (``census_cps_<income year>.h5``) with
            ``person`` and ``household`` tables.
        income_year: The income year the file describes (survey year minus
            one). The frame describes this year.
        census_person_source: The year's pinned Census person file, when the
            H5 lacks reviewed person columns (see
            :class:`~microcosm.build.us_runtime.asec_pool.AsecSource`).
        public_assistance_type_source: The ``PAW_TYP`` sidecar
            :func:`~microcosm.build.us_runtime.cps_carried.derive_us_cps_carried_inputs`
            needs when the H5 has positive ``PAW_VAL`` rows and no ``PAW_TYP``.
        tax_unit_mode: Passed to unit construction.
    """
    income_year = int(income_year)
    frame, pooled = build_pooled_asec_unit_frame(
        [
            AsecSource(
                year=income_year,
                path=Path(path),
                census_person_source=census_person_source,
            )
        ],
        target_year=income_year,
        tax_unit_mode=tax_unit_mode,
    )
    _require_raw_age_and_sex(frame)
    frame = derive_us_cps_carried_inputs(
        frame, public_assistance_type_source=public_assistance_type_source
    )
    return SurveyYear(
        frame=with_age_cells(frame),
        income_year=income_year,
        provenance={"path": str(path), "pooling": dict(pooled)},
    )


#: The raw person columns the carried inputs read ``age`` and ``is_female``
#: from when a frame lacks them, and the values each must hold.
_RAW_CELLS = (
    ("age", "A_AGE", "a whole number of years from 0 to 150"),
    ("is_female", "A_SEX", "1 (male) or 2 (female)"),
)


def _require_raw_age_and_sex(frame: Frame) -> None:
    """Refuse a survey frame whose age or sex the carried inputs would
    invent. When the frame lacks ``age`` or ``is_female``,
    :func:`~microcosm.build.us_runtime.cps_carried.derive_us_cps_carried_inputs`
    reads them from ``A_AGE`` and ``A_SEX``: a missing or unreadable value
    as 0, and an absent column as zeros. That is an age of 0, or a sex that
    is not female (a code of 3 too), so a cell count would misplace the
    person. Each such value is refused by column, as the cell counts refuse
    a missing ``age`` or ``is_female``."""
    person = frame.person
    for column, raw, meaning in _RAW_CELLS:
        if column in person.columns:
            continue
        if raw not in person.columns:
            raise BackcastInputError(
                f"The survey frame has neither {column} nor {raw}; the carried "
                f"inputs would read every person's {column} as 0."
            )
        values = pd.to_numeric(person[raw], errors="coerce")
        if raw == "A_SEX":
            valid = values.isin([1, 2])
        else:
            valid = (values >= 0) & (values <= 150) & (values == values.round())
        bad = int((~valid.fillna(False).astype(bool)).sum())
        if bad:
            raise BackcastInputError(
                f"The survey frame's {raw} has {bad} values that are missing or "
                f"not {meaning}; the carried inputs would read them as 0."
            )


def _cell_counts(frame: Frame, year: int) -> pd.DataFrame:
    person = frame.person
    missing = sorted(set(_CELLS) - set(person.columns))
    if missing:
        raise BackcastInputError(
            f"The survey frame lacks {missing}; read it with read_asec_year_frame."
        )
    weights = frame.resolve_weights(frame.schema.person_entity).values
    # astype(bool) would read a missing sex, or a sex coded 2, as female.
    missing = int(person[list(_CELLS)].isna().any(axis=1).sum())
    if missing:
        raise BackcastInputError(
            f"The survey frame has {missing} persons with no age cell or sex; "
            "a cell count would misplace them."
        )
    sex = person["is_female"]
    if sex.dtype != bool and not sex.isin([0, 1]).all():
        raise BackcastInputError(
            "The survey frame's is_female holds a value other than 0 or 1."
        )
    table = pd.DataFrame(
        {
            AGE_CELL_COLUMN: person[AGE_CELL_COLUMN].to_numpy(),
            "is_female": person["is_female"].astype(bool).to_numpy(),
            CELL_COUNT: weights,
        }
    )
    counts = table.groupby(list(_CELLS), as_index=False)[CELL_COUNT].sum()
    counts.insert(0, YEAR, year)
    return counts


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
    """
    base_year, target_year = base.income_year, target.income_year
    if target_year <= base_year:
        raise BackcastInputError(
            f"The target frame ({target_year}) must follow the base ({base_year})."
        )
    counts = pd.concat(
        [
            _cell_counts(base.frame, base_year),
            _cell_counts(target.frame, target_year),
        ],
        ignore_index=True,
    )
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
    """The registered quantities measured on both frames, one series.

    Values are calendar-year receipt and amounts (the ASEC's income-year
    concept) and persons as surveyed in March of the following year; both
    years are measured the same way, so their growth compares like with like.
    """
    chosen = [us_quantity(name) for name in quantities]
    actuals: list[Actual] = []
    for survey in (base, target):
        actuals += actuals_from_frame(
            survey.frame,
            chosen,
            year=survey.income_year,
            period="cps_asec_income_year",
            series=ASEC_SERIES,
            source=source,
        )
    return ActualSet(actuals)
