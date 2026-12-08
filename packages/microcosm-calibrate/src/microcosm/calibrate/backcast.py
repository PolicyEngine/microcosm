"""Backcast: choose a future-year projection method against published actuals.

A projection method moves a base-year frame to a later year. Several are on
the table for Microcosm's future years:

* the engine's uniform growth, where every weight grows with total population
  and every amount with its series per person (policyengine-us
  ``data/economic_assumptions.py`` and ``tools/per_capita_uprating.py``), or
  with its series' full aggregate growth (policyengine-us before per-capita
  uprating);
* :func:`~microcosm.calibrate.static_aging.static_aging`, which recalibrates
  the weights to projected demographic cells and then solves one factor per
  amount column against the reweighted totals;
* any variant of static aging: another distance, another margin set.

A backcast chooses among them by projecting an older base to a year whose
actuals are known, then scoring each method's predictions against those
actuals. The base can be any frame: a Microcosm release, or a survey year such
as a CPS ASEC file. The actuals can be published aggregates, or the same
quantities measured on an observed frame for the target year
(:func:`actuals_from_frame`), which makes a survey-to-survey backcast. This
module runs that comparison. It builds each method's frame for the target year
once, measures every scored quantity on it, and returns one tidy row per
method, quantity and metric.

Three rules shape the scorecard:

* **Counts and averages are scored separately.** A method that reweights only
  to demographics leaves the growth in a program's recipient count to the
  amount factor, which then spreads it over every recipient. The total is
  right, the count is low and the average is high (PWBM 2020 p.8; Immervoll
  et al. 2005). A count-plus-average split exposes that failure; a total
  alone hides it.
* **Growth is scored, not levels.** The base frame misses some actuals before
  any projection runs (microcosm#1213: about 15% too few Social Security
  beneficiaries). Comparing levels in the target year would mostly score that
  base error. Each row therefore compares the predicted growth from the base
  year to the target year with the actual growth over the same years, from
  the same series and period type. Levels are reported beside it.
* **What a method targets is not evidence.** A reweighting method fits the
  demographic cells, and every method that preserves series totals hits a
  column's national total by construction. A row is tagged ``targeted`` when
  the method fits it by construction *and* the statistic it fits is the one
  the row scores: every actual and every input names its concept, and a
  method that fits one concept (a CBO population projection, SSA's
  calendar-year payments) predicts another (Census estimates, CBO's
  fiscal-year outlays). Targeted rows are left out of the summary. Only
  ``held_out`` rows count.

The inputs carry a vintage. ``realized`` inputs (the target year's actual
demographics and series) isolate the method. ``forecast`` inputs (as
projected from the base year) score the method and the forecast together.
``mixed`` inputs (outturns for some values, projections from a later vintage
for others, as an engine's parameters hold them) do neither cleanly.

Everything here fails closed. It refuses a missing or non-positive actual,
actuals whose concept or period type differs between the two years, a frame
or method output for the wrong year, inputs that do not cover both years or
leave a total's concept undeclared, a quantity whose column the frame lacks
or whose filter column has missing values, and a person a reweighting method
cannot place in a cell with a positive base-year count. A method that cannot
predict a held-out row (a zero prediction) leaves its summary incomplete: it
is never ranked on fewer rows than the others.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.calibrate.static_aging import COUNT as CELL_COUNT
from microcosm.calibrate.static_aging import (
    DemographicProjection,
    SeriesProjection,
    score_predictions,
    static_aging,
)
from microcosm.frame import Frame, MassChange, Weights, apply_scale

__all__ = [
    "AVERAGE",
    "AMOUNT",
    "COUNT",
    "FORECAST",
    "HELD_OUT",
    "METRICS",
    "MIXED",
    "REALIZED",
    "TARGETED",
    "VINTAGES",
    "Actual",
    "ActualSet",
    "BackcastInputError",
    "BackcastResult",
    "Filter",
    "MethodOutput",
    "ProjectionInputs",
    "ProjectionMethod",
    "Quantity",
    "Source",
    "actuals_from_frame",
    "backcast",
    "backcast_markdown",
    "backcast_report",
    "measure_quantity",
    "require_cell_coverage",
    "static_aging_method",
    "uniform_growth",
]

COUNT = "count"
AMOUNT = "amount"
AVERAGE = "average"
METRICS = (COUNT, AMOUNT, AVERAGE)

REALIZED = "realized"
FORECAST = "forecast"
MIXED = "mixed"
VINTAGES = (REALIZED, FORECAST, MIXED)

TARGETED = "targeted"
HELD_OUT = "held_out"

#: Frame metadata keys that say which year a frame describes. The harness
#: sets ``projection_year``; static aging's ``frame_for`` sets
#: ``static_aging_year``.
PROJECTION_YEAR_KEYS = ("projection_year", "static_aging_year")
BASE_YEAR_KEYS = (*PROJECTION_YEAR_KEYS, "time_period", "period", "data_year")

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_KEY_SEPARATOR = "\x1f"

TABLE_COLUMNS = (
    "method",
    "quantity",
    "family",
    "entity",
    "metric",
    "role",
    "base_year",
    "target_year",
    "predicted_base",
    "actual_base",
    "predicted",
    "actual",
    "level_ratio_base",
    "level_ratio",
    "predicted_growth",
    "actual_growth",
    "growth_ratio",
    "log_growth_error",
    "level_comparable",
    "period",
    "series",
    "vintage",
    "source_url",
)


class BackcastInputError(ValueError):
    """A backcast input is missing, inconsistent or for the wrong year."""


# --------------------------------------------------------------------------
# Scored quantities
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Filter:
    """Keep the units whose ``column`` value passes every given condition.

    Attributes:
        column: A column on the quantity's entity table.
        values: Allowed values, or ``None`` for any value.
        low, high: Inclusive numeric bounds, or ``None`` for no bound.
    """

    column: str
    values: tuple[Any, ...] | None = None
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        if self.values is None and self.low is None and self.high is None:
            raise ValueError(f"Filter on {self.column!r} sets no condition.")
        if self.values is not None:
            object.__setattr__(self, "values", tuple(self.values))
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError(f"Filter on {self.column!r} has low above high.")

    def mask(self, values: np.ndarray) -> np.ndarray:
        keep = np.ones(len(values), dtype=bool)
        if self.values is not None:
            keep &= pd.Series(values).isin(self.values).to_numpy()
        if self.low is not None:
            keep &= values >= self.low
        if self.high is not None:
            keep &= values <= self.high
        return keep

    def describe(self) -> str:
        parts = []
        if self.values is not None:
            parts.append(f"in {list(self.values)}")
        if self.low is not None:
            parts.append(f">= {self.low:g}")
        if self.high is not None:
            parts.append(f"<= {self.high:g}")
        return f"{self.column} " + " and ".join(parts)


@dataclass(frozen=True)
class Quantity:
    """A quantity the projected frame predicts and an actual can score.

    Attributes:
        name: Unique name; actuals refer to it.
        family: Source family for grouping (for example ``"ssa"``).
        entity: The unit counted and summed over (``"person"``,
            ``"tax_unit"``, ...).
        metrics: Which of ``count``, ``amount`` and ``average`` to score.
            ``count`` is the weighted number of units with a positive amount
            (or passing the filters, when there are no amount columns);
            ``amount`` is the weighted sum of the amount over the filtered
            units; ``average`` is ``amount / count``.
        amount_columns: Columns summed per unit. A group-entity column
            broadcasts to persons for a person quantity; a person column sums
            to the group for a group quantity.
        filters: Conditions on the entity's own columns.
        count_margin: Person columns whose joint cells decide the count. A
            reweighting method whose cells include all of them targets this
            quantity's count, when its cells come from the statistic the
            actual reports. Empty when no demographic margin decides it. Only
            a person count with no amount columns, whose filters read only
            these columns, can name one: anything else is not a sum of cells.
        description: Free text for the report.
    """

    name: str
    family: str
    entity: str
    metrics: tuple[str, ...]
    amount_columns: tuple[str, ...] = ()
    filters: tuple[Filter, ...] = ()
    count_margin: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Quantity.name must be non-empty.")
        metrics = tuple(self.metrics)
        if not metrics or len(set(metrics)) != len(metrics):
            raise ValueError(f"Quantity {self.name!r} needs distinct metrics.")
        unknown = sorted(set(metrics) - set(METRICS))
        if unknown:
            raise ValueError(f"Quantity {self.name!r} has unknown metrics {unknown}.")
        if not self.amount_columns and set(metrics) - {COUNT}:
            raise ValueError(
                f"Quantity {self.name!r} scores an amount or average but names "
                "no amount columns."
            )
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "amount_columns", tuple(self.amount_columns))
        object.__setattr__(self, "filters", tuple(self.filters))
        object.__setattr__(self, "count_margin", tuple(self.count_margin))
        if self.count_margin:
            if self.amount_columns:
                raise ValueError(
                    f"Quantity {self.name!r} names a count margin and amount "
                    "columns; its count (units with a positive amount) is not a "
                    "sum of cells. Score the cell count as its own quantity."
                )
            outside = sorted({f.column for f in self.filters} - set(self.count_margin))
            if outside:
                raise ValueError(
                    f"Quantity {self.name!r} filters on {outside}, outside its "
                    f"count margin {list(self.count_margin)}."
                )

    def columns(self) -> tuple[str, ...]:
        """Every frame column the quantity reads."""
        return (*self.amount_columns, *(f.column for f in self.filters))


def _person_to_group(frame: Frame, group: str, values: np.ndarray) -> np.ndarray:
    schema = frame.schema
    membership = frame.person[schema.membership_column(group)].to_numpy()
    ids = frame.table(group)[schema.id_column(group)].to_numpy()
    order = np.argsort(ids, kind="stable")
    positions = order[np.searchsorted(ids[order], membership)]
    if not np.array_equal(ids[positions], membership):
        raise BackcastInputError(f"Every person must belong to a {group} row.")
    return np.bincount(positions, weights=values, minlength=len(ids))


def _entity_values(frame: Frame, column: str, entity: str) -> np.ndarray:
    try:
        owner = frame.column_entity(column)
    except (KeyError, ValueError) as error:
        raise BackcastInputError(
            f"The frame has no column {column!r}: {error}"
        ) from error
    person = frame.schema.person_entity
    if owner == entity:
        values = frame.table(entity)[column].to_numpy(dtype=float)
    elif entity == person:
        values = frame.broadcast(column, to=person).to_numpy(dtype=float)
    elif owner == person:
        values = _person_to_group(
            frame, entity, frame.person[column].to_numpy(dtype=float)
        )
    else:
        raise BackcastInputError(
            f"Column {column!r} lives on {owner!r}; a {entity!r} quantity can "
            "read only its own, person or (for persons) group columns."
        )
    if not np.isfinite(values).all():
        raise BackcastInputError(f"Column {column!r} has non-finite values.")
    return values


def measure_quantity(frame: Frame, quantity: Quantity) -> dict[str, float]:
    """The quantity's metrics on ``frame``, under the frame's own weights."""
    weights = frame.resolve_weights(quantity.entity).values
    keep = np.ones(len(weights), dtype=bool)
    for condition in quantity.filters:
        owner = frame.column_entity(condition.column)
        if owner != quantity.entity:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} filters on {condition.column!r}, "
                f"which lives on {owner!r}, not {quantity.entity!r}."
            )
        column = frame.table(owner)[condition.column]
        if column.isna().any():
            raise BackcastInputError(
                f"Quantity {quantity.name!r} filters on {condition.column!r}, "
                f"which is missing for {int(column.isna().sum())} rows; a filter "
                "would silently drop them."
            )
        keep &= condition.mask(column.to_numpy())
    if not quantity.amount_columns:
        return {COUNT: float(weights[keep].sum())}
    amount = np.zeros(len(weights))
    for column in quantity.amount_columns:
        amount = amount + _entity_values(frame, column, quantity.entity)
    count = float(weights[keep & (amount > 0)].sum())
    total = float((weights * amount)[keep].sum())
    result = {COUNT: count, AMOUNT: total}
    result[AVERAGE] = total / count if count > 0 else math.nan
    return result


# --------------------------------------------------------------------------
# Actuals
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """Where an actual comes from.

    Attributes:
        url: The publication's https URL.
        retrieved: ISO date the bytes were fetched.
        sha256: Digest of the fetched bytes the value was read from.
        locator: Table, row and column within the source.
        publisher: The agency.
        archive_url: An archived copy, when the original refuses fetches.
    """

    url: str
    retrieved: str
    sha256: str
    locator: str
    publisher: str = ""
    archive_url: str = ""

    def __post_init__(self) -> None:
        if not self.url.startswith("https://"):
            raise BackcastInputError(f"Source URL {self.url!r} is not https.")
        try:
            date.fromisoformat(self.retrieved)
        except (TypeError, ValueError) as error:
            raise BackcastInputError(
                f"Source retrieval date {self.retrieved!r} is not an ISO date."
            ) from error
        if not _SHA256.match(self.sha256):
            raise BackcastInputError(
                f"Source sha256 {self.sha256!r} is not 64 lower-case hex digits."
            )
        if not self.locator:
            raise BackcastInputError(f"Source {self.url!r} has no locator.")
        if self.archive_url and not self.archive_url.startswith("https://"):
            raise BackcastInputError(f"Archive URL {self.archive_url!r} is not https.")


@dataclass(frozen=True)
class Actual:
    """One published value set for a quantity in one year.

    Attributes:
        quantity: The :class:`Quantity` name.
        year: The year the value describes.
        period: Period type (``"december"``, ``"calendar_year"``,
            ``"fiscal_year"``, ``"tax_year"``, ``"july_1"``). The base-year
            and target-year actuals of a quantity must share it.
        values: ``metric -> value``. An ``average`` missing here is derived
            from ``amount / count`` when both are present.
        source: Provenance.
        series: Keyword only. A stable identifier of the statistical series
            the value belongs to (``"cbo.historical_budget.social_security"``),
            the same in every edition and year, never a URL. The base-year and
            target-year actuals of a quantity must share it, and a row is
            targeted only when the method fits this same series.
        level_comparable: False when the published concept differs from the
            frame's in level (a December count against an annual one, a
            monthly benefit against an annual one). Growth still compares.
        note: Free text.
    """

    quantity: str
    year: int
    period: str
    values: Mapping[str, float]
    source: Source
    level_comparable: bool = True
    note: str = ""
    series: str = field(kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.series, str) or not self.series.strip():
            raise BackcastInputError(
                f"Actual for {self.quantity!r} names no series identifier."
            )
        if isinstance(self.year, bool) or not isinstance(self.year, (int, np.integer)):
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has a non-integer year {self.year!r}."
            )
        object.__setattr__(self, "year", int(self.year))
        if not self.period:
            raise BackcastInputError(f"Actual for {self.quantity!r} has no period.")
        values = {str(metric): float(value) for metric, value in self.values.items()}
        unknown = sorted(set(values) - set(METRICS))
        if unknown:
            raise BackcastInputError(
                f"Actual for {self.quantity!r} has unknown metrics {unknown}."
            )
        if not values:
            raise BackcastInputError(f"Actual for {self.quantity!r} has no values.")
        if any(not math.isfinite(value) for value in values.values()):
            raise BackcastInputError(
                f"Actual for {self.quantity!r} {self.year} has a non-finite value."
            )
        if AVERAGE not in values and COUNT in values and AMOUNT in values:
            if values[COUNT] <= 0:
                raise BackcastInputError(
                    f"Actual for {self.quantity!r} {self.year} has a non-positive count."
                )
            values[AVERAGE] = values[AMOUNT] / values[COUNT]
        object.__setattr__(self, "values", MappingProxyType(values))


class ActualSet:
    """Actuals keyed by ``(quantity, year)``; duplicates are refused."""

    def __init__(self, actuals: Iterable[Actual]):
        table: dict[tuple[str, int], Actual] = {}
        for actual in actuals:
            key = (actual.quantity, actual.year)
            if key in table:
                raise BackcastInputError(
                    f"Two actuals for {actual.quantity!r} in {actual.year}."
                )
            table[key] = actual
        self._table = table

    def __iter__(self):
        return iter(self._table.values())

    def __len__(self) -> int:
        return len(self._table)

    def get(self, quantity: str, year: int) -> Actual:
        try:
            return self._table[(quantity, int(year))]
        except KeyError:
            years = sorted(y for q, y in self._table if q == quantity)
            raise BackcastInputError(
                f"No actual for {quantity!r} in {year}; it has years {years}."
            ) from None

    def years(self, quantity: str) -> tuple[int, ...]:
        return tuple(sorted(y for q, y in self._table if q == quantity))


def actuals_from_frame(
    frame: Frame,
    quantities: Sequence[Quantity],
    *,
    year: int,
    period: str,
    series: str,
    source: Source,
    level_comparable: bool = True,
    note: str = "",
) -> list[Actual]:
    """Each quantity measured on an observed frame, as that year's actuals.

    This makes a survey-to-survey backcast: project one survey year, then
    score it against the same quantities measured on a later year of the
    same survey. Pass the result for both years: the base frame measured as
    the base-year actuals, the later frame as the target-year ones. Growth
    then compares like with like, and the levels match by construction in
    the base year.

    ``series`` names the observed frames' series (one survey on one
    processing) and must be the same for both years. A frame whose metadata
    declares a year must declare ``year``, and a projected frame (one that
    carries a projection year) is refused: a projection is not an observation.
    """
    year = int(year)
    projected = [key for key in PROJECTION_YEAR_KEYS if key in frame.metadata]
    if projected:
        raise BackcastInputError(
            f"The observed frame carries {projected}; a projected frame is not "
            "an observation."
        )
    declared = _frame_year(frame, BASE_YEAR_KEYS)
    if declared is not None and declared != year:
        raise BackcastInputError(
            f"The observed frame describes {declared}, not {year}."
        )
    actuals = []
    for quantity in quantities:
        measured = measure_quantity(frame, quantity)
        actuals.append(
            Actual(
                quantity.name,
                year,
                period,
                {metric: measured[metric] for metric in quantity.metrics},
                source,
                level_comparable,
                note,
                series=series,
            )
        )
    return actuals


# --------------------------------------------------------------------------
# Inputs and methods
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectionInputs:
    """What every method projects with.

    Every input names the statistical series it comes from, in the same
    identifiers :attr:`Actual.series` uses. A method that fits an input fits
    that series and no other: a row scored against another series is held
    out, however close the two are.

    Attributes:
        demographics: Person counts by cell and year (for reweighting).
        population: Total population by year. Uniform growth multiplies every
            weight by its growth; per-capita uprating divides series growth by
            it. Pass the series the comparator uses (for policyengine-us, its
            own population parameter), not the demographic cells' sum, unless
            they are the same series.
        vintage: ``"realized"`` when the target year's inputs are outturns,
            ``"forecast"`` when they are projections made from the base year,
            ``"mixed"`` when they mix outturns with projections made later
            than the base year.
        series: National totals and indices by year.
        column_series: ``column -> series`` for the columns that follow one.
        source: Free-text provenance of the inputs.
        demographics_series: Keyword only. The series the demographic cells
            come from.
        population_series: Keyword only. The series the population comes from.
        series_ids: Keyword only. ``total name -> series identifier`` for
            every national total in ``series``. Indices need none: no method
            fits a quantity to an index.
        forecast_series: Keyword only. The input series identifiers whose
            target-year values are projections, not outturns. A method that
            fits a projection does not fit the outturn of the same series, so
            no row is targeted through one. Under ``"forecast"`` every input
            is a projection; ``"mixed"`` inputs must name theirs here and
            ``"realized"`` ones name none.
    """

    demographics: DemographicProjection
    population: Mapping[int, float]
    vintage: str
    series: SeriesProjection = field(default_factory=SeriesProjection)
    column_series: Mapping[str, str] = field(default_factory=dict)
    source: str = ""
    demographics_series: str = field(kw_only=True)
    population_series: str = field(kw_only=True)
    series_ids: Mapping[str, str] = field(default_factory=dict, kw_only=True)
    forecast_series: frozenset[str] = field(default_factory=frozenset, kw_only=True)

    def __post_init__(self) -> None:
        if self.vintage not in VINTAGES:
            raise BackcastInputError(
                f"vintage must be one of {VINTAGES}, got {self.vintage!r}."
            )
        for label, value in (
            ("demographics_series", self.demographics_series),
            ("population_series", self.population_series),
        ):
            if not isinstance(value, str) or not value.strip():
                raise BackcastInputError(f"ProjectionInputs.{label} is empty.")
        population = {
            int(year): float(value) for year, value in self.population.items()
        }
        if any(not math.isfinite(v) or v <= 0 for v in population.values()):
            raise BackcastInputError("Population totals must be finite and positive.")
        series_ids = {str(name): str(value) for name, value in self.series_ids.items()}
        unnamed = sorted(set(self.series.totals) - set(series_ids))
        if unnamed:
            raise BackcastInputError(
                f"Series totals {unnamed} name no series identifier in series_ids."
            )
        if any(not value.strip() for value in series_ids.values()):
            raise BackcastInputError("series_ids holds an empty identifier.")
        if isinstance(self.forecast_series, str):
            raise BackcastInputError("forecast_series is a set of identifiers.")
        forecast = frozenset(str(value) for value in self.forecast_series)
        carried = {
            self.demographics_series,
            self.population_series,
            *series_ids.values(),
        }
        unknown = sorted(forecast - carried)
        if unknown:
            raise BackcastInputError(
                f"forecast_series names {unknown}, which no input carries."
            )
        if self.vintage == REALIZED and forecast:
            raise BackcastInputError(
                f"Realized inputs are outturns; forecast_series names {sorted(forecast)}."
            )
        if self.vintage == MIXED and not forecast:
            raise BackcastInputError(
                "Mixed inputs must name their projected series in forecast_series."
            )
        object.__setattr__(self, "forecast_series", forecast)
        object.__setattr__(self, "population", MappingProxyType(population))
        object.__setattr__(self, "series_ids", MappingProxyType(series_ids))
        object.__setattr__(
            self, "column_series", MappingProxyType(dict(self.column_series))
        )

    def described(self) -> dict[str, Any]:
        """The series identifiers of every input, for the report."""
        return {
            "demographics": self.demographics_series,
            "population": self.population_series,
            "totals": dict(self.series_ids),
            "indices": sorted(self.series.indices),
            "forecast": sorted(self.forecast_series),
        }

    def fits(self, series_id: str | None, actual_series: str) -> bool:
        """Whether fitting input ``series_id`` fits an actual of ``actual_series``.

        Only an outturn input of the same series does: a projection of it is
        evidence about the projection, not a fit to the outturn.
        """
        return (
            series_id is not None
            and series_id == actual_series
            and self.vintage != FORECAST
            and series_id not in self.forecast_series
        )

    def require_years(self, base_year: int, target_year: int) -> None:
        for year in (base_year, target_year):
            if year not in self.demographics.years:
                raise BackcastInputError(
                    f"The demographic projection has no year {year}; it has "
                    f"{self.demographics.years}."
                )
            if year not in self.population:
                raise BackcastInputError(f"The population series has no year {year}.")
        for column, name in self.column_series.items():
            if name not in self.series.totals and name not in self.series.indices:
                raise BackcastInputError(
                    f"Column {column!r} maps to series {name!r}, which the inputs "
                    "do not carry."
                )
            for year in (base_year, target_year):
                try:
                    self.series.value(name, year)
                except (KeyError, ValueError) as error:
                    raise BackcastInputError(str(error)) from error

    def population_growth(self, base_year: int, target_year: int) -> float:
        return self.population[target_year] / self.population[base_year]


@dataclass(frozen=True)
class MethodOutput:
    """A method's projected frame and any diagnostics it reports."""

    frame: Frame
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


ProjectFunction = Callable[[Frame, int, int, ProjectionInputs], "Frame | MethodOutput"]


@dataclass(frozen=True)
class ProjectionMethod:
    """A named way to project a base frame to a target year.

    Attributes:
        name: Unique name in the report.
        project: ``project(frame, base_year, target_year, inputs)`` returns
            the target year's frame (or a :class:`MethodOutput`). Its metadata
            must name the target year under ``projection_year`` or
            ``static_aging_year``.
        reweights_to: Person cell columns the method fits weights to; it
            targets the count of any quantity whose ``count_margin`` they
            cover, scored against the series the cells come from. ``None``
            means the inputs' demographic cells.
        preserves_series_totals: True when the columns mapped to a total
            series together grow by exactly the series' growth, summed over
            their own entity's weights. An unfiltered amount over every frame
            column mapped to that series, on that entity, scored against that
            series, is then targeted. One over only some of the columns is
            not: its growth is the series' by construction, not fitted to the
            quantity's own actual.
        targets_population: True when the weighted person count grows by
            exactly the inputs' population growth, so the unfiltered person
            count scored against the population's series is targeted.
        description: Free text for the report.
        cell_series: The series of the cells in ``reweights_to``, required
            when they are not the inputs' cells: one identifier, or, for a
            margin set built from several sources, ``margin columns ->
            identifier`` (``{("age", "is_female"): census, ("receives",): ssa}``).
            A count margin takes the series of the smallest margin that
            contains it, and none when those disagree.
        scales_weights_uniformly: True when every weight grows by one factor.
            A preserved total then stays preserved under any aggregation (a
            household amount broadcast to persons), not only its own entity's.
        fits_cell_growth: True when the method fits each cell's growth from
            the frame's own base count. False when it fits target-year levels
            (static aging's ``anchor="projection"``): a cell count's growth
            then carries the frame's base-year gap, so it is not targeted.
    """

    name: str
    project: ProjectFunction
    reweights_to: tuple[str, ...] | None = ()
    preserves_series_totals: bool = False
    targets_population: bool = False
    description: str = ""
    cell_series: str | Mapping[tuple[str, ...], str] | None = None
    scales_weights_uniformly: bool = False
    fits_cell_growth: bool = True

    def __post_init__(self) -> None:
        if self.reweights_to and not self.cell_series:
            raise ValueError(
                f"Method {self.name!r} reweights to its own cells "
                f"{list(self.reweights_to)}; name their series in cell_series."
            )
        if isinstance(self.cell_series, Mapping):
            margins = {}
            for margin, series in self.cell_series.items():
                key = (margin,) if isinstance(margin, str) else tuple(margin)
                outside = sorted(set(key) - set(self.reweights_to or ()))
                if not key or outside:
                    raise ValueError(
                        f"Method {self.name!r} names a cell_series margin {key} "
                        f"outside its cells {list(self.reweights_to or ())}."
                    )
                if not isinstance(series, str) or not series.strip():
                    raise ValueError(
                        f"Method {self.name!r} names an empty series for {key}."
                    )
                margins[key] = series
            object.__setattr__(self, "cell_series", MappingProxyType(margins))

    def cells(self, inputs: ProjectionInputs) -> tuple[str, ...]:
        if self.reweights_to is None:
            return tuple(inputs.demographics.cells)
        return tuple(self.reweights_to)

    def fitted_cell_series(
        self, inputs: ProjectionInputs, margin: Sequence[str] = ()
    ) -> str | None:
        """The series a count over ``margin`` is fitted to, or ``None``."""
        if self.reweights_to is None:
            return inputs.demographics_series
        if not self.reweights_to:
            return None
        if isinstance(self.cell_series, str):
            return self.cell_series
        holding = [key for key in self.cell_series if set(margin) <= set(key)]
        if not holding:
            return None
        smallest = min(len(key) for key in holding)
        found = {self.cell_series[key] for key in holding if len(key) == smallest}
        return next(iter(found)) if len(found) == 1 else None


def _rebuilt(frame: Frame, tables: Mapping[str, pd.DataFrame], year: int) -> Frame:
    weights = {entity: frame.weights_for(entity) for entity in frame.weighted_entities}
    return Frame(
        tables,
        frame.schema,
        weights,
        frame.strata,
        mass_log=frame.mass_log,
        metadata={**frame.metadata, "projection_year": int(year)},
    )


def uniform_growth(
    *, per_capita: bool = True, name: str | None = None
) -> ProjectionMethod:
    """The engine's projection: one population factor for every weight.

    Every stored weight grows by total population growth. A column mapped to
    a national total grows by the total's growth divided by population growth
    when ``per_capita`` (policyengine-us with per-capita uprating, as in
    2.145.3: ``policyengine_us/tools/per_capita_uprating.py``), or by the
    total's full growth otherwise (policyengine-us before per-capita
    uprating). A column mapped to an
    index grows by the index ratio. Unmapped columns carry over.
    """

    def project(
        frame: Frame, base_year: int, target_year: int, inputs: ProjectionInputs
    ) -> MethodOutput:
        growth = inputs.population_growth(base_year, target_year)
        aged = frame
        for entity in frame.weighted_entities:
            current = frame.weights_for(entity)
            aged = aged.with_weights(
                entity,
                Weights(values=current.values * growth, kind=current.kind),
                mass=MassChange(
                    factor=growth,
                    reason=f"uniform growth: {target_year} total population",
                ),
            )
        tables = {entity: aged.table(entity).copy() for entity in aged.entities}
        tables.update({link: aged.link(link).copy() for link in aged.links})
        factors = {}
        for column, series_name in inputs.column_series.items():
            ratio = inputs.series.value(series_name, target_year) / inputs.series.value(
                series_name, base_year
            )
            if series_name in inputs.series.totals and per_capita:
                ratio /= growth
            entity = aged.column_entity(column)
            tables[entity][column] = apply_scale(tables[entity][column], ratio)
            factors[column] = ratio
        return MethodOutput(
            frame=_rebuilt(aged, tables, target_year),
            diagnostics={"population_growth": growth, "factors": factors},
        )

    label = name or ("uniform_per_capita" if per_capita else "uniform_aggregate")
    return ProjectionMethod(
        name=label,
        project=project,
        reweights_to=(),
        preserves_series_totals=per_capita,
        targets_population=True,
        scales_weights_uniformly=True,
        description=(
            "Weights times total population growth; amounts times series growth"
            + (" per person." if per_capita else " (full aggregate growth).")
        ),
    )


def require_cell_coverage(
    frame: Frame, projection: DemographicProjection, base_year: int, method: str
) -> None:
    """Refuse a weighted person a reweighting method cannot place.

    Static aging matches cells by equality, so a person whose cell values
    the projection does not carry (an age of 82 against cells banded at 80)
    is left out of every fitted cell, and one in a cell whose base-year count
    is zero has an undefined cell growth. Both are refused, naming examples.
    """
    person = frame.person
    columns = list(projection.cells)
    missing = [column for column in columns if column not in person.columns]
    if missing:
        raise BackcastInputError(
            f"Method {method!r} reweights to cells {columns}; the frame has no "
            f"person columns {missing}."
        )
    weights = frame.resolve_weights(frame.schema.person_entity).values
    occupied = person.loc[weights > 0, columns].reset_index(drop=True)
    if occupied.isna().any().any():
        raise BackcastInputError(
            f"Method {method!r}: weighted persons have missing cell values in "
            f"{columns}."
        )
    base = projection.for_year(base_year)
    positive = base.loc[base[CELL_COUNT] > 0, columns]
    unmatched = ~pd.MultiIndex.from_frame(occupied).isin(
        pd.MultiIndex.from_frame(positive.reset_index(drop=True))
    )
    if unmatched.any():
        examples = (
            occupied[unmatched].drop_duplicates().head(5).to_dict(orient="records")
        )
        raise BackcastInputError(
            f"Method {method!r}: {int(unmatched.sum())} weighted persons fall in "
            f"no cell with a positive {base_year} count (for example {examples}). "
            "Code the frame's cell columns as the projection codes them."
        )


def static_aging_method(
    name: str = "static_aging",
    *,
    demographics: DemographicProjection | None = None,
    demographics_series: str | Mapping[tuple[str, ...], str] | None = None,
    description: str = "",
    **static_aging_kwargs: Any,
) -> ProjectionMethod:
    """Static aging with the given settings, as a backcast method.

    ``demographics`` replaces the inputs' projection, for a different margin
    set (marital status, a recipient indicator); ``demographics_series`` then
    names the series its cells come from (see
    :attr:`ProjectionMethod.cell_series`). Every other keyword passes to
    :func:`~microcosm.calibrate.static_aging.static_aging` unchanged, so a
    distance or bound added there needs no change here.

    Before fitting, every weighted person must fall in a projection cell with
    a positive base-year count (:func:`require_cell_coverage`).
    """
    reserved = {"base_year", "years", "demographics", "series", "column_series"}
    clash = sorted(reserved & set(static_aging_kwargs))
    if clash:
        raise ValueError(
            f"static_aging_method sets {clash} itself; pass them through the "
            "inputs or the demographics argument."
        )
    if (demographics is None) != (demographics_series is None):
        raise ValueError(
            "static_aging_method takes demographics and demographics_series "
            "together, or neither."
        )

    def project(
        frame: Frame, base_year: int, target_year: int, inputs: ProjectionInputs
    ) -> MethodOutput:
        projection = demographics if demographics is not None else inputs.demographics
        for year in (base_year, target_year):
            if year not in projection.years:
                raise BackcastInputError(
                    f"Method {name!r} demographics have no year {year}."
                )
        require_cell_coverage(frame, projection, base_year, name)
        result = static_aging(
            frame,
            base_year=base_year,
            years=(target_year,),
            demographics=projection,
            series=inputs.series,
            column_series=dict(inputs.column_series),
            **static_aging_kwargs,
        )
        year = result.year(target_year)
        weight_entity = result.weight_entity
        base_weights = frame.weights_for(weight_entity).values
        ratio = np.divide(
            year.weights.values,
            base_weights,
            out=np.full(len(base_weights), np.nan),
            where=base_weights > 0,
        )
        fit = year.demographic_fit
        relative = (fit["achieved"] - fit["target"]) / fit["target"].where(
            fit["target"] > 0
        )
        diagnostics = {
            "fraction_within_10pct": float(year.fraction_within_10pct),
            "max_abs_cell_error": float(np.nanmax(np.abs(relative.to_numpy())))
            if len(fit)
            else 0.0,
            "weight_ratio_quantiles": {
                f"p{q:g}": float(np.nanpercentile(ratio, q)) for q in (1, 5, 50, 95, 99)
            },
        }
        return MethodOutput(
            frame=result.frame_for(frame, target_year), diagnostics=diagnostics
        )

    return ProjectionMethod(
        name=name,
        project=project,
        reweights_to=None if demographics is None else tuple(demographics.cells),
        cell_series=demographics_series,
        preserves_series_totals=True,
        fits_cell_growth=static_aging_kwargs.get("anchor", "frame") == "frame",
        description=description
        or (
            "Static aging"
            + (
                f" ({', '.join(f'{k}={v}' for k, v in sorted(static_aging_kwargs.items()))})"
                if static_aging_kwargs
                else ""
            )
            + "."
        ),
    )


# --------------------------------------------------------------------------
# Running and scoring
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _ProjectedYear:
    year: int


@dataclass(frozen=True)
class _ProjectedFrames:
    """The one projected frame of a method, in the shape score_predictions reads."""

    year: int
    frame: Frame

    @property
    def years(self) -> tuple[_ProjectedYear, ...]:
        return (_ProjectedYear(self.year),)

    def frame_for(self, frame: Frame, year: int) -> Frame:  # noqa: ARG002
        if year != self.year:
            raise BackcastInputError(f"Projected frame is for {self.year}, not {year}.")
        return self.frame


@dataclass(frozen=True)
class BackcastResult:
    """The scorecard of one backcast.

    Attributes:
        base_year, target_year, vintage: The run's settings.
        table: One row per method, quantity and metric (:data:`TABLE_COLUMNS`).
        diagnostics: ``method -> diagnostics`` the methods reported.
        methods: ``method -> description``.
        quantities: ``quantity -> description``.
        actuals: The base- and target-year actuals used, as records.
        inputs_source: The inputs' provenance.
        input_series: The series identifiers of the inputs.
    """

    base_year: int
    target_year: int
    vintage: str
    table: pd.DataFrame
    diagnostics: Mapping[str, Mapping[str, Any]]
    methods: Mapping[str, str]
    quantities: Mapping[str, str]
    actuals: tuple[Mapping[str, Any], ...]
    inputs_source: str = ""
    input_series: Mapping[str, Any] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        """Mean absolute log growth error of each method's held-out rows.

        A held-out row with no growth error (the method predicted zero in
        either year) is a failure, not a gap: ``n_unscorable`` counts it,
        ``complete`` turns false and the mean and maximum are NaN, so a
        method is never ranked on fewer rows than it was asked to predict.
        Methods target different rows, so these means can cover different
        quantities; :meth:`common_summary` compares them on the same ones.
        A method with no held-out row for a metric is not complete either:
        nothing scored it.
        """
        return _summarize(self.table[self.table["role"] == HELD_OUT], self.table)

    def common_summary(self) -> pd.DataFrame:
        """The summary over rows every method holds out.

        Each method's mean then covers the same quantities and metrics, so
        the methods compare on equal evidence. ``n_targeted`` still counts
        each method's own targeted rows. A method that failed any of its own
        held-out rows (an unscorable prediction) is not complete here either,
        even when another method targets that row.
        """
        table = self.table
        held = table["role"] == HELD_OUT
        key = ["quantity", "metric"]
        everywhere = (
            table.assign(_held=held)
            .groupby(key, sort=False)["_held"]
            .all()
            .loc[lambda flags: flags]
            .index
        )
        common = table[pd.MultiIndex.from_frame(table[key]).isin(everywhere)]
        own = self.summary()
        failed = {
            (row.method, row.metric) for row in own.itertuples() if row.n_unscorable > 0
        }
        return _summarize(common, table, failed)


SUMMARY_COLUMNS = (
    "method",
    "metric",
    "n_held_out",
    "n_targeted",
    "n_unscorable",
    "complete",
    "mean_abs_log_growth_error",
    "max_abs_log_growth_error",
)


def _summarize(
    held: pd.DataFrame,
    table: pd.DataFrame,
    failed: frozenset[tuple[str, str]] | set[tuple[str, str]] = frozenset(),
) -> pd.DataFrame:
    rows = []
    for (method, metric), group in table.groupby(["method", "metric"], sort=False):
        rows_held = held[(held["method"] == method) & (held["metric"] == metric)]
        errors = rows_held["log_growth_error"]
        unscorable = int(errors.isna().sum())
        complete = (
            unscorable == 0 and bool(len(errors)) and (method, metric) not in failed
        )
        scored = complete
        rows.append(
            {
                "method": method,
                "metric": metric,
                "n_held_out": int(len(rows_held)),
                "n_targeted": int((group["role"] == TARGETED).sum()),
                "n_unscorable": unscorable,
                "complete": complete,
                "mean_abs_log_growth_error": float(errors.abs().mean())
                if scored
                else math.nan,
                "max_abs_log_growth_error": float(errors.abs().max())
                if scored
                else math.nan,
            }
        )
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


_YEAR_TEXT = re.compile(r"(\d{4})(?:-\d{2}(?:-\d{2})?)?")


def _year_value(value: Any, key: str = "year") -> int | None:
    """A metadata year: an integer, or text such as ``2024`` or ``2024-07-01``.

    A missing value is None; any other value is refused rather than skipped,
    so a frame cannot pass a year check by carrying an unreadable year.
    """
    if value is None:
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        match = _YEAR_TEXT.fullmatch(value.strip())
        if match is not None:
            return int(match.group(1))
    raise BackcastInputError(f"Frame metadata {key}={value!r} is not a year.")


def _frame_year(frame: Frame, keys: Sequence[str]) -> int | None:
    """The first year a frame's metadata declares under ``keys``."""
    for key in keys:
        year = _year_value(frame.metadata.get(key), key)
        if year is not None:
            return year
    return None


def _projected_year(
    base: Frame, projected: Frame, method: str, target_year: int
) -> None:
    """Require the method to stamp the target year, and nothing else.

    Only keys the method set or changed count, so a year the base frame
    already carried cannot pass for the projection's.
    """
    stamped = {
        key: _year_value(projected.metadata.get(key), key)
        for key in PROJECTION_YEAR_KEYS
        if projected.metadata.get(key) != base.metadata.get(key)
    }
    if not stamped:
        raise BackcastInputError(
            f"Method {method!r} returned a frame that declares no projection "
            f"year; set its projection_year metadata to {target_year}."
        )
    wrong = {key: year for key, year in stamped.items() if year != target_year}
    if wrong:
        raise BackcastInputError(
            f"Method {method!r} returned a frame for {wrong}, not {target_year}."
        )


def _weights_nest(frame: Frame, group: str) -> bool:
    """Whether every person carries their ``group`` row's weight.

    Then a person column summed to the group, under the group's weights,
    equals the column's person-weighted total.
    """
    schema = frame.schema
    person = schema.person_entity
    membership = frame.person[schema.membership_column(group)].to_numpy()
    ids = frame.table(group)[schema.id_column(group)].to_numpy()
    order = np.argsort(ids, kind="stable")
    positions = order[np.searchsorted(ids[order], membership)]
    group_weights = frame.resolve_weights(group).values[positions]
    person_weights = frame.resolve_weights(person).values
    return bool(np.allclose(group_weights, person_weights, rtol=1e-9, atol=0.0))


def _aggregation_preserves(
    method: ProjectionMethod, quantity: Quantity, frames: Sequence[Frame]
) -> bool:
    """Whether summing the quantity's columns to its entity keeps their totals.

    A column on the quantity's own entity does. A person column summed to a
    group does when, in the base and the projected frame, every person
    carries their group's weight. A group column broadcast to persons does
    only under a uniform weight factor.
    """
    if method.scales_weights_uniformly:
        return True
    frame = frames[0]
    person = frame.schema.person_entity
    for column in quantity.amount_columns:
        owner = frame.column_entity(column)
        if owner == quantity.entity:
            continue
        if owner == person and all(
            _weights_nest(each, quantity.entity) for each in frames
        ):
            continue
        return False
    return True


def _role(
    method: ProjectionMethod,
    inputs: ProjectionInputs,
    quantity: Quantity,
    metric: str,
    actual_series: str,
    frames: Sequence[Frame],
    series_members: Mapping[str, frozenset[str]],
) -> str:
    """Whether ``method`` fits this row by construction.

    It does only when the statistic it fits is the one the row scores, so
    every branch requires the fitted input to be an outturn of the actual's
    series (:meth:`ProjectionInputs.fits`). A count is fitted when the
    method's cells decide it (its count margin) and the method fits cell
    growth, or when it is the unfiltered person count and the method grows
    persons by the population input. An amount is fitted when it is the
    unfiltered sum of every column mapped to one preserved total, aggregated
    to an entity whose weights keep that total. ``frames`` are the base and
    the projected frame.
    """
    frame = frames[0]
    count_targeted = (
        bool(quantity.count_margin)
        and method.fits_cell_growth
        and inputs.fits(
            method.fitted_cell_series(inputs, quantity.count_margin), actual_series
        )
        and set(quantity.count_margin) <= set(method.cells(inputs))
    )
    if (
        method.targets_population
        and inputs.fits(inputs.population_series, actual_series)
        and quantity.entity == frame.schema.person_entity
        and not quantity.filters
        and not quantity.amount_columns
    ):
        count_targeted = True
    names = {inputs.column_series.get(column) for column in quantity.amount_columns}
    name = next(iter(names)) if len(names) == 1 else None
    amount_targeted = (
        method.preserves_series_totals
        and not quantity.filters
        and name is not None
        and name in inputs.series.totals
        and inputs.fits(inputs.series_ids[name], actual_series)
        and series_members[name] <= set(quantity.amount_columns)
        and _aggregation_preserves(method, quantity, frames)
    )
    if metric == COUNT:
        return TARGETED if count_targeted else HELD_OUT
    if metric == AMOUNT:
        return TARGETED if amount_targeted else HELD_OUT
    return TARGETED if count_targeted and amount_targeted else HELD_OUT


def _ratio(numerator: float, denominator: float) -> float:
    if (
        not (math.isfinite(numerator) and math.isfinite(denominator))
        or denominator == 0
    ):
        return math.nan
    return numerator / denominator


def _check_quantities(
    frame: Frame,
    quantities: Sequence[Quantity],
    actuals: ActualSet,
    years: Sequence[int],
) -> None:
    names = [q.name for q in quantities]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise BackcastInputError(f"Duplicate quantity names {duplicates}.")
    if not quantities:
        raise BackcastInputError("A backcast needs at least one quantity.")
    for quantity in quantities:
        if quantity.entity not in frame.entities:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} counts {quantity.entity!r}, which the "
                "frame does not have."
            )
        if quantity.count_margin and quantity.entity != frame.schema.person_entity:
            raise BackcastInputError(
                f"Quantity {quantity.name!r} counts {quantity.entity!r} but names "
                "a person count margin; person cells do not decide a group count."
            )
        for column in quantity.columns():
            try:
                frame.column_entity(column)
            except (KeyError, ValueError) as error:
                raise BackcastInputError(
                    f"Quantity {quantity.name!r} needs column {column!r}, which the "
                    "frame lacks."
                ) from error
        found = [actuals.get(quantity.name, year) for year in years]
        periods = {actual.period for actual in found}
        if len(periods) != 1:
            raise BackcastInputError(
                f"Actuals for {quantity.name!r} mix period types {sorted(periods)} "
                f"across {list(years)}; growth needs one series."
            )
        series = {actual.series for actual in found}
        if len(series) != 1:
            raise BackcastInputError(
                f"Actuals for {quantity.name!r} come from different series "
                f"{sorted(series)} across {list(years)}; growth needs one series."
            )
        for actual in found:
            missing = sorted(set(quantity.metrics) - set(actual.values))
            if missing:
                raise BackcastInputError(
                    f"Actual for {quantity.name!r} in {actual.year} lacks {missing}."
                )
            non_positive = sorted(
                metric for metric in quantity.metrics if actual.values[metric] <= 0
            )
            if non_positive:
                raise BackcastInputError(
                    f"Actual for {quantity.name!r} in {actual.year} has non-positive "
                    f"{non_positive}; growth from or to zero is undefined."
                )
        comparable = {actual.level_comparable for actual in found}
        if len(comparable) != 1:
            raise BackcastInputError(
                f"Actuals for {quantity.name!r} disagree on level comparability."
            )


def backcast(
    frame: Frame,
    *,
    base_year: int,
    target_year: int,
    methods: Sequence[ProjectionMethod],
    inputs: ProjectionInputs,
    quantities: Sequence[Quantity],
    actuals: ActualSet | Iterable[Actual],
) -> BackcastResult:
    """Project ``frame`` with each method and score it against actuals.

    Args:
        frame: The base-year frame.
        base_year: The year the frame describes. A year the frame's metadata
            declares must equal it.
        target_year: A later year with published actuals.
        methods: Methods to compare; names must be unique.
        inputs: Demographics, population and series for both years.
        quantities: What to score.
        actuals: Base- and target-year actuals for every quantity.

    Returns:
        A :class:`BackcastResult`.

    Raises:
        BackcastInputError: On a missing or non-positive actual, a period-type
            or series mismatch between the years, a frame or projection for
            the wrong year, inputs that miss a year, a quantity column the
            frame lacks, or a filter column with missing values.
    """
    base_year, target_year = int(base_year), int(target_year)
    if target_year <= base_year:
        raise BackcastInputError(
            f"Target year {target_year} must follow base year {base_year}."
        )
    declared = _frame_year(frame, BASE_YEAR_KEYS)
    if declared is not None and declared != base_year:
        raise BackcastInputError(
            f"The base frame describes {declared}, not base year {base_year}."
        )
    method_names = [m.name for m in methods]
    if not methods or len(set(method_names)) != len(method_names):
        raise BackcastInputError(f"Methods need unique names; got {method_names}.")
    inputs.require_years(base_year, target_year)
    actual_set = actuals if isinstance(actuals, ActualSet) else ActualSet(actuals)
    _check_quantities(frame, quantities, actual_set, (base_year, target_year))

    base_values = {q.name: measure_quantity(frame, q) for q in quantities}
    for quantity in quantities:
        for metric in quantity.metrics:
            value = base_values[quantity.name][metric]
            if not math.isfinite(value) or value <= 0:
                raise BackcastInputError(
                    f"Quantity {quantity.name!r} measures {metric} {value} on the "
                    "base frame; growth from it is undefined, so it would score "
                    "no method. That is a gap in the base frame."
                )
    present = {
        column for entity in frame.entities for column in frame.table(entity).columns
    }
    series_members: dict[str, frozenset[str]] = {}
    for column, name in inputs.column_series.items():
        if column in present:
            series_members[name] = series_members.get(name, frozenset()) | {column}
    keys = {
        (q.name, metric): f"{q.name}{_KEY_SEPARATOR}{metric}"
        for q in quantities
        for metric in q.metrics
    }
    measures = {
        keys[(q.name, metric)]: (
            lambda projected, q=q, metric=metric: measure_quantity(projected, q)[metric]
        )
        for q in quantities
        for metric in q.metrics
    }
    externals = {
        keys[(q.name, metric)]: {
            target_year: actual_set.get(q.name, target_year).values[metric]
        }
        for q in quantities
        for metric in q.metrics
    }

    rows = []
    diagnostics: dict[str, Mapping[str, Any]] = {}
    for method in methods:
        output = method.project(frame, base_year, target_year, inputs)
        if isinstance(output, Frame):
            output = MethodOutput(frame=output)
        if not isinstance(output, MethodOutput):
            raise BackcastInputError(
                f"Method {method.name!r} returned {type(output).__name__}, not a frame."
            )
        _projected_year(frame, output.frame, method.name, target_year)
        diagnostics[method.name] = dict(output.diagnostics)
        scored = score_predictions(
            frame,
            _ProjectedFrames(target_year, output.frame),
            measures,
            externals,
        ).set_index("name")
        for quantity in quantities:
            base_actual = actual_set.get(quantity.name, base_year)
            target_actual = actual_set.get(quantity.name, target_year)
            for metric in quantity.metrics:
                record = scored.loc[keys[(quantity.name, metric)]]
                predicted = float(record["predicted"])
                actual = float(record["external"])
                predicted_base = base_values[quantity.name][metric]
                actual_base = base_actual.values[metric]
                predicted_growth = _ratio(predicted, predicted_base)
                actual_growth = _ratio(actual, actual_base)
                growth_ratio = _ratio(predicted_growth, actual_growth)
                rows.append(
                    {
                        "method": method.name,
                        "quantity": quantity.name,
                        "family": quantity.family,
                        "entity": quantity.entity,
                        "metric": metric,
                        "role": _role(
                            method,
                            inputs,
                            quantity,
                            metric,
                            target_actual.series,
                            (frame, output.frame),
                            series_members,
                        ),
                        "base_year": base_year,
                        "target_year": target_year,
                        "predicted_base": predicted_base,
                        "actual_base": actual_base,
                        "predicted": predicted,
                        "actual": actual,
                        "level_ratio_base": _ratio(predicted_base, actual_base),
                        "level_ratio": _ratio(predicted, actual),
                        "predicted_growth": predicted_growth,
                        "actual_growth": actual_growth,
                        "growth_ratio": growth_ratio,
                        "log_growth_error": math.log(growth_ratio)
                        if math.isfinite(growth_ratio) and growth_ratio > 0
                        else math.nan,
                        "level_comparable": target_actual.level_comparable,
                        "period": target_actual.period,
                        "series": target_actual.series,
                        "vintage": inputs.vintage,
                        "source_url": target_actual.source.url,
                    }
                )
    used = [
        actual_set.get(q.name, year)
        for q in quantities
        for year in (base_year, target_year)
    ]
    return BackcastResult(
        base_year=base_year,
        target_year=target_year,
        vintage=inputs.vintage,
        table=pd.DataFrame(rows, columns=list(TABLE_COLUMNS)),
        diagnostics=diagnostics,
        methods={m.name: m.description for m in methods},
        quantities={q.name: q.description for q in quantities},
        actuals=tuple(_actual_record(actual) for actual in used),
        inputs_source=inputs.source,
        input_series=inputs.described(),
    )


def _actual_record(actual: Actual) -> dict[str, Any]:
    source = actual.source
    return {
        "quantity": actual.quantity,
        "year": actual.year,
        "period": actual.period,
        "series": actual.series,
        "values": dict(actual.values),
        "level_comparable": actual.level_comparable,
        "note": actual.note,
        "source": {
            "url": source.url,
            "retrieved": source.retrieved,
            "sha256": source.sha256,
            "locator": source.locator,
            "publisher": source.publisher,
            "archive_url": source.archive_url,
        },
    }


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------

REPORT_SCHEMA_VERSION = 2


def _json_safe(value: Any) -> Any:
    """Strict-JSON values: NaN and infinities become null, numpy becomes Python."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if value is None or isinstance(value, str):
        return value
    raise BackcastInputError(
        f"A report value of type {type(value).__name__} is not JSON; methods "
        "report numbers, text, lists, arrays and mappings of them."
    )


def backcast_report(result: BackcastResult) -> dict[str, Any]:
    """The result as a strict-JSON document."""
    return _json_safe(
        {
            "schema_version": REPORT_SCHEMA_VERSION,
            "kind": "static_aging_backcast",
            "base_year": result.base_year,
            "target_year": result.target_year,
            "vintage": result.vintage,
            "inputs_source": result.inputs_source,
            "input_series": dict(result.input_series),
            "scoring": (
                "growth: (predicted target / predicted base) / (actual target / "
                "actual base), per quantity and metric; held_out rows only in "
                "the summary; a row is targeted only when the method fits the "
                "series the actual reports; an unscorable held-out row makes "
                "the summary incomplete"
            ),
            "methods": dict(result.methods),
            "quantities": dict(result.quantities),
            "summary": result.summary().to_dict(orient="records"),
            "common_summary": result.common_summary().to_dict(orient="records"),
            "rows": result.table.to_dict(orient="records"),
            "diagnostics": {k: dict(v) for k, v in result.diagnostics.items()},
            "actuals": [dict(record) for record in result.actuals],
        }
    )


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


_VINTAGE_NOTES = {
    REALIZED: " (target-year outturns: scores the method alone).",
    FORECAST: " (projected from the base year: scores method and forecast together).",
    MIXED: (
        " (outturns mixed with projections made after the base year: neither "
        "the method alone nor a real-time forecast)."
    ),
}


def _summary_lines(summary: pd.DataFrame) -> list[str]:
    lines = [
        "| Method | Metric | Held out | Targeted | Unscorable | Mean abs log growth error | Max |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        incomplete = "incomplete" if not row["complete"] else None
        lines.append(
            f"| {row['method']} | {row['metric']} | {row['n_held_out']} | "
            f"{row['n_targeted']} | {row['n_unscorable']} | "
            f"{incomplete or _fmt(row['mean_abs_log_growth_error'])} | "
            f"{incomplete or _fmt(row['max_abs_log_growth_error'])} |"
        )
    return lines


def backcast_markdown(result: BackcastResult) -> str:
    """A short Markdown report: summaries by metric, then every held-out row."""
    lines = [
        f"# Static aging backcast: {result.base_year} to {result.target_year}",
        "",
        f"Inputs vintage: **{result.vintage}**" + _VINTAGE_NOTES[result.vintage],
        "",
        "Each row compares predicted growth from the base year with actual growth "
        "from the same series. `growth ratio` above 1 means the method grew the "
        "quantity faster than it actually grew. A row is targeted, and excluded "
        "from the method's summary, when the method fits the series the row "
        "scores. A method with an unscorable held-out row (a zero prediction) "
        "has an incomplete summary.",
        "",
        "## Summary (held-out rows)",
        "",
        *_summary_lines(result.summary()),
        "",
        "## Common summary (rows every method holds out)",
        "",
        *_summary_lines(result.common_summary()),
    ]
    lines += [
        "",
        "## Held-out rows",
        "",
        "| Method | Quantity | Metric | Predicted growth | Actual growth | Growth ratio | Level ratio (target) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    held = result.table[result.table["role"] == HELD_OUT]
    for row in held.to_dict(orient="records"):
        level = (
            _fmt(row["level_ratio"]) if row["level_comparable"] else "not comparable"
        )
        lines.append(
            f"| {row['method']} | {row['quantity']} | {row['metric']} | "
            f"{_fmt(row['predicted_growth'])} | {_fmt(row['actual_growth'])} | "
            f"{_fmt(row['growth_ratio'])} | {level} |"
        )
    lines += ["", "## Actual sources", ""]
    seen = set()
    for record in result.actuals:
        source = record["source"]
        key = (source["url"], source["sha256"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"- {source['url']} (retrieved {source['retrieved']}, sha256 "
            f"`{source['sha256'][:12]}…`)"
        )
    return "\n".join(lines) + "\n"
