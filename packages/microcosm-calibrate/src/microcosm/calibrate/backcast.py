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
actuals are published, then scoring each method's predictions against those
actuals. This module runs that comparison. It builds each method's frame for
the target year once, measures every scored quantity on it, and returns one
tidy row per method, quantity and metric.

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
  column's national total by construction. Rows a method fitted are tagged
  ``targeted`` and left out of its summary. Only ``held_out`` rows count.

The inputs carry a vintage. ``realized`` inputs (the target year's actual
demographics and series) isolate the method. ``forecast`` inputs (as
projected from the base year) score the method and the forecast together.

Everything here fails closed. It refuses a missing actual, an actual whose
period type differs between the two years, a frame or method output for the
wrong year, inputs that do not cover both years, and a quantity whose column
the frame lacks.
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
    "REALIZED",
    "TARGETED",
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
    "backcast",
    "backcast_markdown",
    "backcast_report",
    "measure_quantity",
    "static_aging_method",
    "uniform_growth",
]

COUNT = "count"
AMOUNT = "amount"
AVERAGE = "average"
METRICS = (COUNT, AMOUNT, AVERAGE)

REALIZED = "realized"
FORECAST = "forecast"
VINTAGES = (REALIZED, FORECAST)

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
            quantity's count. Empty when no demographic margin decides it.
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
        keep &= condition.mask(frame.table(owner)[condition.column].to_numpy())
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

    def __post_init__(self) -> None:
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


# --------------------------------------------------------------------------
# Inputs and methods
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectionInputs:
    """What every method projects with.

    Attributes:
        demographics: Person counts by cell and year (for reweighting).
        population: Total population by year. Uniform growth multiplies every
            weight by its growth; per-capita uprating divides series growth by
            it. Pass the series the engine uses (Census total population for
            policyengine-us), not the demographic cells' sum, unless they are
            the same series.
        series: National totals and indices by year.
        column_series: ``column -> series`` for the columns that follow one.
        vintage: ``"realized"`` when the target year's inputs are outturns,
            ``"forecast"`` when they are projections made from the base year.
        source: Free-text provenance of the inputs.
    """

    demographics: DemographicProjection
    population: Mapping[int, float]
    vintage: str
    series: SeriesProjection = field(default_factory=SeriesProjection)
    column_series: Mapping[str, str] = field(default_factory=dict)
    source: str = ""

    def __post_init__(self) -> None:
        if self.vintage not in VINTAGES:
            raise BackcastInputError(
                f"vintage must be one of {VINTAGES}, got {self.vintage!r}."
            )
        population = {
            int(year): float(value) for year, value in self.population.items()
        }
        if any(not math.isfinite(v) or v <= 0 for v in population.values()):
            raise BackcastInputError("Population totals must be finite and positive.")
        object.__setattr__(self, "population", MappingProxyType(population))
        object.__setattr__(
            self, "column_series", MappingProxyType(dict(self.column_series))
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
            cover. ``None`` means the inputs' demographic cells.
        preserves_series_totals: True when the columns mapped to a total
            series together grow by exactly the series' growth. An unfiltered
            amount over every frame column mapped to that series is then
            targeted. One over only some of them is not: its growth is the
            series' by construction, not fitted to the quantity's own actual.
        targets_population: True when the weighted person count grows by
            exactly the inputs' population growth, so the unfiltered person
            count is targeted.
        description: Free text for the report.
    """

    name: str
    project: ProjectFunction
    reweights_to: tuple[str, ...] | None = ()
    preserves_series_totals: bool = False
    targets_population: bool = False
    description: str = ""

    def cells(self, inputs: ProjectionInputs) -> tuple[str, ...]:
        if self.reweights_to is None:
            return tuple(inputs.demographics.cells)
        return tuple(self.reweights_to)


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
    when ``per_capita`` (policyengine-us since per-capita uprating, PR #9526),
    or by the total's full growth otherwise (policyengine-us before it, and
    the release line policyengine.py certifies today). A column mapped to an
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
        description=(
            "Weights times total population growth; amounts times series growth"
            + (" per person." if per_capita else " (full aggregate growth).")
        ),
    )


def static_aging_method(
    name: str = "static_aging",
    *,
    demographics: DemographicProjection | None = None,
    description: str = "",
    **static_aging_kwargs: Any,
) -> ProjectionMethod:
    """Static aging with the given settings, as a backcast method.

    ``demographics`` replaces the inputs' projection, for a different margin
    set (marital status, a recipient indicator). Every other keyword passes
    to :func:`~microcosm.calibrate.static_aging.static_aging` unchanged, so a
    distance or bound added there needs no change here.
    """
    reserved = {"base_year", "years", "demographics", "series", "column_series"}
    clash = sorted(reserved & set(static_aging_kwargs))
    if clash:
        raise ValueError(
            f"static_aging_method sets {clash} itself; pass them through the "
            "inputs or the demographics argument."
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
        preserves_series_totals=True,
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

    def summary(self) -> pd.DataFrame:
        """Mean absolute log growth error of held-out rows by method and metric.

        ``n_unscorable`` counts held-out rows with no growth (a zero base on
        either side); they are reported, never silently dropped.
        """
        rows = []
        for (method, metric), group in self.table.groupby(
            ["method", "metric"], sort=False
        ):
            held = group[group["role"] == HELD_OUT]
            errors = held["log_growth_error"].dropna()
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "n_held_out": int(len(held)),
                    "n_targeted": int((group["role"] == TARGETED).sum()),
                    "n_unscorable": int(len(held) - len(errors)),
                    "mean_abs_log_growth_error": float(errors.abs().mean())
                    if len(errors)
                    else math.nan,
                    "max_abs_log_growth_error": float(errors.abs().max())
                    if len(errors)
                    else math.nan,
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "method",
                "metric",
                "n_held_out",
                "n_targeted",
                "n_unscorable",
                "mean_abs_log_growth_error",
                "max_abs_log_growth_error",
            ],
        )


def _year_value(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _frame_year(frame: Frame, keys: Sequence[str]) -> int | None:
    """The first year a frame's metadata declares under ``keys``."""
    for key in keys:
        year = _year_value(frame.metadata.get(key))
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
        key: _year_value(projected.metadata.get(key))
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


def _role(
    method: ProjectionMethod,
    inputs: ProjectionInputs,
    quantity: Quantity,
    metric: str,
    person_entity: str,
    series_members: Mapping[str, frozenset[str]],
) -> str:
    count_targeted = bool(quantity.count_margin) and set(quantity.count_margin) <= set(
        method.cells(inputs)
    )
    if (
        method.targets_population
        and quantity.entity == person_entity
        and not quantity.filters
        and not quantity.amount_columns
    ):
        count_targeted = True
    series = {inputs.column_series.get(column) for column in quantity.amount_columns}
    amount_targeted = (
        method.preserves_series_totals
        and not quantity.filters
        and bool(quantity.amount_columns)
        and all(name in inputs.series.totals for name in series)
        and all(series_members[name] <= set(quantity.amount_columns) for name in series)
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
        for actual in found:
            missing = sorted(set(quantity.metrics) - set(actual.values))
            if missing:
                raise BackcastInputError(
                    f"Actual for {quantity.name!r} in {actual.year} lacks {missing}."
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
        BackcastInputError: On a missing actual, a period-type mismatch, a
            frame or projection for the wrong year, inputs that miss a year,
            or a quantity column the frame lacks.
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
                            frame.schema.person_entity,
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
    )


def _actual_record(actual: Actual) -> dict[str, Any]:
    source = actual.source
    return {
        "quantity": actual.quantity,
        "year": actual.year,
        "period": actual.period,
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

REPORT_SCHEMA_VERSION = 1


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
    return value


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
            "scoring": (
                "growth: (predicted target / predicted base) / (actual target / "
                "actual base), per quantity and metric; held_out rows only in "
                "the summary"
            ),
            "methods": dict(result.methods),
            "quantities": dict(result.quantities),
            "summary": result.summary().to_dict(orient="records"),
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


def backcast_markdown(result: BackcastResult) -> str:
    """A short Markdown report: summary by metric, then every held-out row."""
    lines = [
        f"# Static aging backcast: {result.base_year} to {result.target_year}",
        "",
        f"Inputs vintage: **{result.vintage}**"
        + (
            " (target-year outturns: scores the method alone)."
            if result.vintage == REALIZED
            else " (projected from the base year: scores method and forecast together)."
        ),
        "",
        "Each row compares predicted growth from the base year with actual growth "
        "from the same series. `growth ratio` above 1 means the method grew the "
        "quantity faster than it actually grew. Rows a method targets are "
        "excluded from its summary.",
        "",
        "## Summary (held-out rows)",
        "",
        "| Method | Metric | Held out | Targeted | Unscorable | Mean abs log growth error | Max |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result.summary().to_dict(orient="records"):
        lines.append(
            f"| {row['method']} | {row['metric']} | {row['n_held_out']} | "
            f"{row['n_targeted']} | {row['n_unscorable']} | "
            f"{_fmt(row['mean_abs_log_growth_error'])} | "
            f"{_fmt(row['max_abs_log_growth_error'])} |"
        )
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
