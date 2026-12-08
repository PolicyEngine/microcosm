"""Static aging: project a base-year frame to later years.

Two things change between a base year and a projection year, and this operator
keeps them apart:

* **Who exists** goes into the weights. For each projection year the weight
  entity's weights are recalibrated to that year's projected population by
  demographic cell (age and sex, and any other cell columns the projection
  declares). Nothing else is targeted: a program count or an income total is
  an output of rules, take-up and demographics, and a weight vector forced to
  match one can no longer be wrong about it, so it can no longer be checked.
* **How much** goes into per-column factors. A column that follows a national
  total gets the factor that makes its weighted total under the year's
  weights grow, from the base year, by exactly the total's projected growth,
  so the factor absorbs only what the reweighting did not explain. The
  series' level never enters: a column may follow a series for a broader
  concept than its own. Mixed-sign inputs apply the same projected growth
  separately to positive amounts and losses, preserving each record's sign
  even when the net total cancels. A column that follows a per-person rate or a price
  index gets the index ratio. Applying the factors to the base-year values
  gives the year's values.

Program counts and totals are therefore predictions the projected frame makes,
and :func:`score_predictions` compares them with an external projection
without ever feeding it back.

The base-year cross-section is reweighted once per year with no person
identity across years. Every year is solved from the base-year weights, never
from the previous year's, so each year's weight shift is measured against the
data year. The operator performs no employment or marriage transitions, so a
projected downturn shows up only as slower per-capita income growth. The
design decision in microcosm#333 governs its use before the planned Dynamics
operator.

Two methods find a year's weights:

* ``method="adam"`` (the default) runs :func:`~microcosm.calibrate.calibrate`:
  Adam on log-weights against the capped relative-error loss, with a cap on
  each weight's ratio to its base value. The weights stay near the base only
  because the solve starts there and stops after ``epochs``; the result
  depends on ``epochs`` and ``learning_rate``.
* ``method="raking"`` makes the shift in weights the objective. It runs
  :func:`~microcosm.calibrate.raking.bounded_raking`: the weights nearest the
  base-year weights in Kullback-Leibler distance that meet every cell to
  ``margin_tolerance``, with each ratio to the base weight in
  ``[min_weight_ratio, max_weight_ratio]`` (generalized raking, Deville and
  Särndal 1992; Deville, Särndal and Sautory 1993). It has no epochs,
  learning rate or seed, and bounds that cannot meet the cells raise rather
  than loosen.

Either method reports each year's :class:`WeightShift` from the base-year
weights. A :class:`NestedMargin` adds cells that refine the demographic cells
(marital status within age band and sex, say); its targets are scaled to sum,
within each parent group, to the demographic cells' targets, so the two sets
never conflict.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from microcosm.calibrate.raking import (
    DEFAULT_MARGIN_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    RakingInfeasibleError,
    bounded_raking,
    kl_distance,
)
from microcosm.calibrate.solve import (
    _DEFAULT_TARGET_LOSS_CAP,
    _PRUNE_REL_ATOL,
    FREE_MASS,
    L2_BASIS_RECORD,
    CalibrationResult,
    calibrate,
    chi_square_distance,
    default_target_loss_scales,
    effective_sample_size,
    rebuild_calibration_result,
    relative_error_loss,
)
from microcosm.calibrate.target import Target, TargetSet
from microcosm.frame import (
    Frame,
    MassChange,
    ScaleFactor,
    SignedScale,
    WeightKind,
    Weights,
    apply_scale,
)

__all__ = [
    "ADAM",
    "AGING_METHODS",
    "MARITAL_AGE_BANDS",
    "MARITAL_STATUSES",
    "RAKING",
    "DemographicProjection",
    "NestedMargin",
    "SeriesProjection",
    "StaticAgingResult",
    "WeightShift",
    "YearProjection",
    "age_band",
    "score_predictions",
    "ssa_marital_projection",
    "ssa_population_projection",
    "static_aging",
    "weight_shift",
]

COUNT = "count"
YEAR = "year"

#: Adam on log-weights against the capped relative-error loss (the default).
ADAM = "adam"
#: Bounded generalized raking: minimum KL distance to the base-year weights.
RAKING = "raking"
AGING_METHODS = (ADAM, RAKING)

# The settings ``method="adam"`` uses when the caller names none: the values
# static aging has always passed to ``calibrate``.
_ADAM_EPOCHS = 256
_ADAM_LEARNING_RATE = 0.02
_ADAM_L2_LAMBDA = 0.0
_ADAM_SEED = 0

#: A weight whose ratio to its base value moves by more than this counts as
#: changed in :attr:`WeightShift.share_changed`.
CHANGED_RATIO = 1e-9

#: The SSA Trustees marital statuses, in the order of the population file's
#: columns (``Sin``, ``Mar``, ``Wid``, ``Div``).
MARITAL_STATUSES = ("never_married", "married", "widowed", "divorced")
_SSA_MARITAL_COLUMNS = dict(
    zip(MARITAL_STATUSES, ("Sin", "Mar", "Wid", "Div"), strict=True)
)
#: Lower edges of the marital margin's age bands; the last is open-ended.
#: 15 is the first band because SSA counts nobody under 15 as ever married
#: in practice, and banding by ten years keeps cells supported. The edges sit
#: on CPS age codes: 75-84 holds code 80 (ages 80-84) and 85 is 85 and over.
MARITAL_AGE_BANDS = (15, 25, 35, 45, 55, 65, 75, 85)


@dataclass(frozen=True)
class DemographicProjection:
    """Projected person counts by year and demographic cell.

    Attributes:
        counts: One row per (year, cell) with the cell columns, a ``year``
            column and a ``count`` column. Every year must carry the same set
            of cells.
        cells: The cell column names, each of which must also be a person
            column on the frame (for example ``("age", "is_female")``).
        source: Free-text provenance.
    """

    counts: pd.DataFrame
    cells: tuple[str, ...]
    source: str = ""

    def __post_init__(self) -> None:
        if not self.cells:
            raise ValueError(
                "DemographicProjection.cells must name at least one column."
            )
        required = {YEAR, COUNT, *self.cells}
        missing = sorted(required - set(self.counts.columns))
        if missing:
            raise ValueError(
                f"DemographicProjection.counts is missing columns {missing}."
            )
        counts = self.counts[[YEAR, *self.cells, COUNT]].copy()
        counts[YEAR] = counts[YEAR].astype(int)
        counts[COUNT] = counts[COUNT].astype(float)
        if (counts[COUNT] < 0).any() or not np.isfinite(counts[COUNT]).all():
            raise ValueError(
                "DemographicProjection counts must be finite and non-negative."
            )
        keys = counts[[YEAR, *self.cells]]
        if keys.duplicated().any():
            raise ValueError("DemographicProjection has duplicate (year, cell) rows.")
        cell_sets = counts.groupby(YEAR)[list(self.cells)].apply(
            lambda frame: frozenset(map(tuple, frame.to_numpy().tolist()))
        )
        if cell_sets.nunique() != 1:
            raise ValueError(
                "DemographicProjection must carry the same cells in every year."
            )
        object.__setattr__(self, "counts", counts.reset_index(drop=True))
        object.__setattr__(self, "cells", tuple(self.cells))

    @property
    def years(self) -> tuple[int, ...]:
        return tuple(sorted(self.counts[YEAR].unique().tolist()))

    def for_year(self, year: int) -> pd.DataFrame:
        """The cells and counts of one year, in a stable cell order."""
        if year not in self.years:
            raise ValueError(
                f"DemographicProjection has no year {year}; years are {self.years}."
            )
        rows = self.counts[self.counts[YEAR] == year]
        return rows.sort_values(list(self.cells)).reset_index(drop=True)

    def total(self, year: int) -> float:
        return float(self.for_year(year)[COUNT].sum())


@dataclass(frozen=True)
class NestedMargin:
    """Cells that refine groups of the demographic cells.

    ``projection`` carries person counts by its own cells, for example
    ``("age_band", "is_female", "marital_status")``. ``within`` names the cell
    columns that identify a parent group (``("age_band", "is_female")``);
    the remaining cell columns split each parent group. Every person column
    in ``within`` must be constant within each demographic cell, so each
    demographic cell falls in one parent group.

    Static aging scales the margin's targets within each parent group to sum
    to that group's share of the demographic targets: the demographic cells
    set each group's size, and this margin moves only the split within it.
    Under ``anchor="frame"`` a cell's raw target is its base-year weighted
    count times the projection's growth for that cell, so the frame's own
    split is kept and only the projected change in it is applied.
    """

    projection: DemographicProjection
    within: tuple[str, ...]

    def __post_init__(self) -> None:
        within = tuple(self.within)
        cells = self.projection.cells
        if not within:
            raise ValueError("NestedMargin.within must name at least one column.")
        missing = [column for column in within if column not in cells]
        if missing:
            raise ValueError(
                f"NestedMargin.within columns {missing} are not cells of its "
                f"projection {cells}."
            )
        if set(within) == set(cells):
            raise ValueError(
                "NestedMargin needs at least one cell column outside within to "
                "split each parent group."
            )
        object.__setattr__(self, "within", within)


@dataclass(frozen=True)
class SeriesProjection:
    """Projected national totals and per-person indices by series and year.

    Attributes:
        totals: National totals, ``series -> {year: value}``. A column mapped
            to one of these gets the factor that makes its weighted total
            under the year's weights grow from the base year by the series'
            growth; the series' level is never imposed. Mixed-sign columns
            assume that positive amounts and losses share this growth rate.
        indices: Per-person rates and price indices, ``series -> {year:
            value}``. A column mapped to one of these gets the ratio of the
            year's value to the base year's.
        source: Free-text provenance.
    """

    totals: Mapping[str, Mapping[int, float]] = field(default_factory=dict)
    indices: Mapping[str, Mapping[int, float]] = field(default_factory=dict)
    source: str = ""

    def __post_init__(self) -> None:
        overlap = sorted(set(self.totals) & set(self.indices))
        if overlap:
            raise ValueError(f"Series {overlap} appear as both totals and indices.")
        object.__setattr__(self, "totals", {k: dict(v) for k, v in self.totals.items()})
        object.__setattr__(
            self, "indices", {k: dict(v) for k, v in self.indices.items()}
        )

    def value(self, series: str, year: int) -> float:
        table = self.totals.get(series) or self.indices.get(series)
        if table is None:
            raise KeyError(f"SeriesProjection has no series {series!r}.")
        if year not in table:
            raise KeyError(f"Series {series!r} has no value for {year}.")
        value = float(table[year])
        if not np.isfinite(value):
            raise ValueError(f"Series {series!r} at {year} is not finite.")
        return value


@dataclass(frozen=True)
class WeightShift:
    """How far one year's weights moved from the base-year weights.

    Every statistic compares the year's weights with the base-year weights
    over records whose base weight is positive.

    Attributes:
        kl_distance: ``sum(w log(w / d) - w + d) / sum(d)``, the distance
            raking minimizes (:func:`~microcosm.calibrate.raking.kl_distance`).
        chi_square_distance: ``sum((w - d) ** 2 / d) / sum(d)``
            (:func:`~microcosm.calibrate.chi_square_distance`).
        min_ratio, max_ratio: The smallest and largest ``w / d``.
        effective_sample_size: Kish's ``(sum w) ** 2 / sum(w ** 2)`` for the
            year's weights.
        base_effective_sample_size: The same for the base-year weights.
        share_changed: The share of records whose ratio moved from 1 by more
            than :data:`CHANGED_RATIO`.
        max_margin_error: The largest ``|achieved - target| / target`` over
            the fitted cells with a positive base-year weighted count and a
            positive target, or ``None`` when no fit was given.
    """

    kl_distance: float
    chi_square_distance: float
    min_ratio: float
    max_ratio: float
    effective_sample_size: float
    base_effective_sample_size: float
    share_changed: float
    max_margin_error: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "kl_distance": self.kl_distance,
            "chi_square_distance": self.chi_square_distance,
            "min_ratio": self.min_ratio,
            "max_ratio": self.max_ratio,
            "effective_sample_size": self.effective_sample_size,
            "base_effective_sample_size": self.base_effective_sample_size,
            "share_changed": self.share_changed,
            "max_margin_error": self.max_margin_error,
        }


def weight_shift(
    base_weights: np.ndarray,
    weights: np.ndarray,
    fits: Sequence[pd.DataFrame] = (),
) -> WeightShift:
    """The :class:`WeightShift` of ``weights`` from ``base_weights``.

    Args:
        base_weights: The base-year weights.
        weights: One year's weights, aligned to ``base_weights``.
        fits: Cell fits with ``base``, ``target`` and ``achieved`` columns
            (:attr:`YearProjection.demographic_fit` and
            :attr:`YearProjection.nested_fit`), for the margin error.
    """
    base = np.asarray(base_weights, dtype=np.float64)
    year = np.asarray(weights, dtype=np.float64)
    if base.shape != year.shape:
        raise ValueError(
            f"weights shape {year.shape} must match base shape {base.shape}."
        )
    supported = base > 0.0
    if not supported.any():
        raise ValueError("weight_shift needs a positive base weight.")
    ratio = year[supported] / base[supported]
    errors = []
    for fit in fits:
        missing = sorted({"base", "target", "achieved"} - set(fit.columns))
        if missing:
            raise ValueError(f"A cell fit is missing columns {missing}.")
        rows = (fit["base"] > 0) & (fit["target"] > 0)
        if rows.any():
            target = fit.loc[rows, "target"].to_numpy(dtype=np.float64)
            achieved = fit.loc[rows, "achieved"].to_numpy(dtype=np.float64)
            errors.append(float(np.max(np.abs(achieved - target) / target)))
    return WeightShift(
        kl_distance=kl_distance(year, base),
        chi_square_distance=chi_square_distance(year, base),
        min_ratio=float(ratio.min()),
        max_ratio=float(ratio.max()),
        effective_sample_size=effective_sample_size(year),
        base_effective_sample_size=effective_sample_size(base),
        share_changed=float(np.mean(np.abs(ratio - 1.0) > CHANGED_RATIO)),
        max_margin_error=max(errors) if errors else None,
    )


@dataclass(frozen=True)
class YearProjection:
    """One projected year.

    Attributes:
        year: The projection year.
        weights: The weight entity's weights for the year.
        factors: ``column -> factor`` to apply to base-year values. Mixed-sign
            total inputs use separate positive and negative factors. Columns
            without a mapped series are absent and carry over unchanged.
        demographic_fit: One row per cell with ``base``, ``target`` and
            ``achieved`` weighted person counts.
        calibration: The full calibration record for the year. Under
            ``method="raking"`` its ``options`` record the method, bounds,
            tolerance and iterations, and its loss trajectory holds the
            loss at the base and at the raked weights.
        nested_fit: One fit table per :class:`NestedMargin`, in order, with
            the same columns as :attr:`demographic_fit`.
    """

    year: int
    weights: Weights
    factors: Mapping[str, ScaleFactor]
    demographic_fit: pd.DataFrame
    calibration: CalibrationResult
    nested_fit: tuple[pd.DataFrame, ...] = ()

    @property
    def fraction_within_10pct(self) -> float:
        return self.calibration.fraction_within_10pct

    @property
    def shift(self) -> WeightShift:
        """How far this year's weights moved from the base-year weights."""
        return weight_shift(
            self.calibration.initial_weights,
            self.weights.values,
            (self.demographic_fit, *self.nested_fit),
        )


@dataclass(frozen=True)
class StaticAgingResult:
    """The projected years of one static-aging run."""

    base_year: int
    weight_entity: str
    years: tuple[YearProjection, ...]

    def year(self, year: int) -> YearProjection:
        for projection in self.years:
            if projection.year == year:
                return projection
        raise KeyError(f"No projection for {year}; years are {self.year_list}.")

    @property
    def year_list(self) -> tuple[int, ...]:
        return tuple(projection.year for projection in self.years)

    def frame_for(self, frame: Frame, year: int) -> Frame:
        """``frame`` with the year's weights on the weight entity and the
        year's factors applied to its columns."""
        projection = self.year(year)
        aged = frame.with_weights(
            self.weight_entity,
            projection.weights,
            mass=MassChange(
                factor=None,
                reason=f"static aging: {year} population by demographic cell",
            ),
        )
        tables = {entity: aged.table(entity).copy() for entity in aged.entities}
        tables.update({name: aged.link(name).copy() for name in aged.links})
        for column, factor in projection.factors.items():
            entity = aged.column_entity(column)
            tables[entity][column] = apply_scale(tables[entity][column], factor)
        weights = {
            entity: aged.weights_for(entity) for entity in aged.weighted_entities
        }
        return Frame(
            tables,
            aged.schema,
            weights,
            aged.strata,
            mass_log=aged.mass_log,
            metadata={**aged.metadata, "static_aging_year": year},
        )


def _group_positions(frame: Frame, group: str) -> np.ndarray:
    """Position of each person's ``group`` row within the group table."""
    if group == "person":
        return np.arange(frame.n("person"))
    schema = frame.schema
    membership = frame.person[schema.membership_column(group)].to_numpy()
    ids = frame.table(group)[schema.id_column(group)].to_numpy()
    order = np.argsort(ids, kind="stable")
    positions = order[np.searchsorted(ids[order], membership)]
    if not np.array_equal(ids[positions], membership):
        raise ValueError(f"Every person must belong to a {group} row.")
    return positions


def _cell_masks(
    frame: Frame, projection: DemographicProjection, cells: pd.DataFrame
) -> list[np.ndarray]:
    person = frame.person
    for column in projection.cells:
        if column not in person.columns:
            raise ValueError(
                f"Demographic cell column {column!r} is not a person column."
            )
    values = [person[column].to_numpy() for column in projection.cells]
    masks = []
    for row in cells[list(projection.cells)].itertuples(index=False):
        mask = np.ones(len(person), dtype=bool)
        for column_values, wanted in zip(values, row, strict=True):
            mask &= column_values == wanted
        masks.append(mask)
    return masks


def _cell_label(projection: DemographicProjection, row: tuple) -> str:
    return ",".join(f"{c}={v}" for c, v in zip(projection.cells, row, strict=True))


def static_aging(
    frame: Frame,
    *,
    base_year: int,
    years: Sequence[int],
    demographics: DemographicProjection,
    series: SeriesProjection | None = None,
    column_series: Mapping[str, str] | None = None,
    weight_entity: str = "household",
    anchor: str = "frame",
    epochs: int | None = None,
    learning_rate: float | None = None,
    max_weight_ratio: float | None = 5.0,
    l2_lambda: float | None = None,
    l2_basis: str | None = None,
    seed: int | None = None,
    method: str = ADAM,
    min_weight_ratio: float | None = None,
    margin_tolerance: float | None = None,
    max_iterations: int | None = None,
    nested: Sequence[NestedMargin] = (),
) -> StaticAgingResult:
    """Project ``frame`` from ``base_year`` to each of ``years``.

    Args:
        frame: The base-year frame. Its weight-entity weights are the starting
            point of every year's calibration.
        base_year: The year the frame's values and weights describe.
        years: Projection years; each must be in ``demographics`` and, for
            every mapped series, in ``series``.
        demographics: Projected person counts by cell and year.
        series: Projected national totals and indices.
        column_series: ``column -> series`` for the columns that follow a
            series. Every series must be in ``series``. Unmapped columns carry
            over unchanged.
        weight_entity: The sole entity with stored weights. Its weights carry
            the demographics; all other entity weights derive from it.
        anchor: ``"frame"`` (default) targets each cell at the frame's own
            base-year weighted count times the projection's growth for that
            cell, so the base-year calibration is kept and only projected
            change is applied. ``"projection"`` targets the projection's
            absolute counts.
        epochs, learning_rate, l2_lambda, l2_basis, seed: ``method="adam"``
            only. Passed to :func:`~microcosm.calibrate.calibrate`; unset,
            they take 256, 0.02, 0.0, ``"record"`` and 0. Aging runs at free
            mass, where the ``"record"`` basis also pulls the total down;
            ``"chi_square"`` instead penalizes distance from the base-year
            weights.
        max_weight_ratio: The largest ratio of a record's weight to its
            base-year value (``None``: no cap). Under ``method="adam"`` it is
            ``calibrate``'s cap; under ``method="raking"`` it is the upper
            bound ``U``.
        method: ``"adam"`` (default) or ``"raking"`` (see the module
            docstring).
        min_weight_ratio, margin_tolerance, max_iterations:
            ``method="raking"`` only. The lower ratio bound ``L`` (unset: 0,
            no lower bound), the largest relative cell error the weights may
            leave (unset: 1e-9) and the cap on Newton iterations (unset: 100).
        nested: Margins that refine the demographic cells; see
            :class:`NestedMargin`.

    Returns:
        A :class:`StaticAgingResult` with one :class:`YearProjection` per year.

    Raises:
        RakingInfeasibleError: Under ``method="raking"``, when no weights
            within the ratio bounds meet a year's cells.
        RakingConvergenceError: Under ``method="raking"``, when the cells are
            feasible but the solver stopped before meeting them.
    """
    if anchor not in ("frame", "projection"):
        raise ValueError(f"anchor must be 'frame' or 'projection', got {anchor!r}.")
    if method not in AGING_METHODS:
        raise ValueError(f"method must be one of {AGING_METHODS}, got {method!r}.")
    adam_only = {
        "epochs": epochs,
        "learning_rate": learning_rate,
        "l2_lambda": l2_lambda,
        "l2_basis": l2_basis,
        "seed": seed,
    }
    raking_only = {
        "min_weight_ratio": min_weight_ratio,
        "margin_tolerance": margin_tolerance,
        "max_iterations": max_iterations,
    }
    unused = adam_only if method == RAKING else raking_only
    passed = sorted(name for name, value in unused.items() if value is not None)
    if passed:
        other = ADAM if method == RAKING else RAKING
        raise ValueError(
            f"{', '.join(passed)} apply only to method={other!r}, not "
            f"method={method!r}."
        )
    if method == RAKING:
        lower = 0.0 if min_weight_ratio is None else float(min_weight_ratio)
        upper = math.inf if max_weight_ratio is None else float(max_weight_ratio)
        if not (math.isfinite(lower) and 0.0 <= lower <= 1.0):
            raise ValueError(f"min_weight_ratio must be in [0, 1], got {lower}.")
        if math.isnan(upper) or upper < 1.0:
            raise ValueError(f"max_weight_ratio must be at least 1, got {upper}.")
        tolerance = (
            DEFAULT_MARGIN_TOLERANCE
            if margin_tolerance is None
            else float(margin_tolerance)
        )
        iterations = (
            DEFAULT_MAX_ITERATIONS if max_iterations is None else max_iterations
        )
    else:
        epochs = _ADAM_EPOCHS if epochs is None else epochs
        learning_rate = _ADAM_LEARNING_RATE if learning_rate is None else learning_rate
        l2_lambda = _ADAM_L2_LAMBDA if l2_lambda is None else l2_lambda
        l2_basis = L2_BASIS_RECORD if l2_basis is None else l2_basis
        seed = _ADAM_SEED if seed is None else seed
    if set(frame.weighted_entities) != {weight_entity}:
        raise ValueError(
            f"Static aging requires {weight_entity!r} to be the sole stored "
            "weight entity; other entity weights must derive from it."
        )
    years = tuple(int(year) for year in years)
    if not years:
        raise ValueError("years must name at least one projection year.")
    if any(year <= base_year for year in years):
        raise ValueError(f"Projection years must follow base year {base_year}.")
    column_series = dict(column_series or {})
    series = series if series is not None else SeriesProjection()
    for column, name in column_series.items():
        if name not in series.totals and name not in series.indices:
            raise ValueError(
                f"Column {column!r} maps to series {name!r}, which the "
                "SeriesProjection does not carry."
            )
        frame.column_entity(column)  # raises if the column is absent
    nested = tuple(nested)
    if anchor == "frame":
        for projection in (demographics, *(margin.projection for margin in nested)):
            if base_year not in projection.years:
                raise ValueError(
                    f"anchor='frame' needs the base year {base_year} in the projection."
                )

    base_weights = frame.resolve_weights("person").values
    base_cells = demographics.for_year(demographics.years[0])
    masks = _cell_masks(frame, demographics, base_cells)
    positions = _group_positions(frame, weight_entity)
    n_groups = frame.n(weight_entity)
    cell_counts = [
        np.bincount(positions, weights=mask.astype(float), minlength=n_groups)
        for mask in masks
    ]
    base_counts = np.array([float((mask * base_weights).sum()) for mask in masks])
    labels = [
        _cell_label(demographics, row)
        for row in base_cells[list(demographics.cells)].itertuples(index=False)
    ]
    if anchor == "frame":
        base_projection = demographics.for_year(base_year)[COUNT].to_numpy()
    nested_parts = [
        _NestedPart.build(
            frame,
            margin,
            masks,
            positions,
            n_groups,
            base_weights,
            base_year,
            anchor,
            weight_entity,
        )
        for margin in nested
    ]

    projections = []
    for year in years:
        cells = demographics.for_year(year)
        if not cells[list(demographics.cells)].equals(
            base_cells[list(demographics.cells)]
        ):
            raise ValueError("Demographic cells differ between years.")
        projected = cells[COUNT].to_numpy()
        if anchor == "frame":
            growth = np.divide(
                projected,
                base_projection,
                out=np.ones_like(projected),
                where=base_projection > 0,
            )
            target_counts = base_counts * growth
        else:
            target_counts = projected
        targets = []
        columns = []
        for label, counts, value, base_count in zip(
            labels, cell_counts, target_counts, base_counts, strict=True
        ):
            if counts.sum() == 0:
                continue  # no record supports this cell; it cannot be targeted
            if method == RAKING and base_count == 0.0 and value == 0.0:
                continue  # only zero-weight records: raking keeps them at zero
            targets.append(
                Target(
                    name=f"population[{label}]",
                    entity=weight_entity,
                    measure=_constant_measure(counts),
                    value=float(value),
                    period=year,
                    source=demographics.source,
                )
            )
            columns.append(counts)
        nested_years = [
            part.year_targets(year, base_counts, target_counts, method)
            for part in nested_parts
        ]
        for _, part_targets in nested_years:
            for target, counts in part_targets:
                targets.append(target)
                columns.append(counts)
        mass_reason = (
            f"static aging: {year} population by {', '.join(demographics.cells)}"
        )
        if method == RAKING:
            result = _rake(
                frame,
                targets,
                columns,
                weight_entity=weight_entity,
                mass_reason=mass_reason,
                lower=lower,
                upper=upper,
                tolerance=tolerance,
                max_iterations=iterations,
            )
        else:
            result = calibrate(
                frame,
                TargetSet(targets),
                weight_entity=weight_entity,
                epochs=epochs,
                learning_rate=learning_rate,
                mass=FREE_MASS,
                mass_reason=mass_reason,
                max_weight_ratio=max_weight_ratio,
                l2_lambda=l2_lambda,
                l2_basis=l2_basis,
                seed=seed,
            )
        year_person_weights = result.frame.resolve_weights("person").values
        achieved = np.array(
            [float((mask * year_person_weights).sum()) for mask in masks]
        )
        fit = base_cells[list(demographics.cells)].copy()
        fit["base"] = base_counts
        fit["target"] = target_counts
        fit["achieved"] = achieved
        nested_fit = tuple(
            part.fit(year_person_weights, values)
            for part, (values, _) in zip(nested_parts, nested_years, strict=True)
        )
        factors = _factors(result.frame, frame, base_year, year, series, column_series)
        projections.append(
            YearProjection(
                year=year,
                weights=Weights(values=result.weights, kind=WeightKind.CALIBRATED),
                factors=factors,
                demographic_fit=fit,
                calibration=result,
                nested_fit=nested_fit,
            )
        )
    return StaticAgingResult(
        base_year=base_year, weight_entity=weight_entity, years=tuple(projections)
    )


def _rake(
    frame: Frame,
    targets: list[Target],
    columns: list[np.ndarray],
    *,
    weight_entity: str,
    mass_reason: str,
    lower: float,
    upper: float,
    tolerance: float,
    max_iterations: int,
) -> CalibrationResult:
    """One year's bounded raking, recorded as a :class:`CalibrationResult`."""
    values = np.array([target.value for target in targets], dtype=np.float64)
    names = [target.name for target in targets]
    zero = [name for name, value in zip(names, values, strict=True) if value <= 0.0]
    if zero:
        raise RakingInfeasibleError(
            "Raking keeps every weight positive, so it cannot meet a zero target "
            f"on supported records: {', '.join(zero[:10])}."
        )
    base = np.asarray(frame.weights_for(weight_entity).values, dtype=np.float64)
    if not columns:
        raise ValueError("Static aging found no supported cell to target.")
    # Built sparse column by column: a dense records-by-cells copy would
    # double the memory the cells' count vectors already take.
    nonzero = [np.flatnonzero(counts) for counts in columns]
    matrix = sparse.csc_matrix(
        (
            np.concatenate([c[i] for c, i in zip(columns, nonzero, strict=True)]),
            np.concatenate(nonzero),
            np.concatenate([[0], np.cumsum([i.size for i in nonzero])]),
        ),
        shape=(base.size, len(columns)),
    ).tocsr()
    raked = bounded_raking(
        matrix,
        values,
        base,
        lower=lower,
        upper=upper,
        tolerance=tolerance,
        max_iterations=max_iterations,
        names=names,
    )
    scales = default_target_loss_scales(values)
    losses = [
        relative_error_loss(
            matrix.T @ weights,
            values,
            target_loss_weights=None,
            target_loss_scales=scales,
            target_loss_cap=_DEFAULT_TARGET_LOSS_CAP,
        )
        for weights in (base, raked.weights)
    ]
    prune_atol = _PRUNE_REL_ATOL * float(np.mean(base))
    return rebuild_calibration_result(
        frame,
        TargetSet(targets),
        weight_entity=weight_entity,
        weights=raked.weights,
        loss_trajectory=np.asarray(losses, dtype=np.float64),
        l0_lambda=0.0,
        n_nonzero=int((raked.weights > prune_atol).sum()),
        target_loss_weights=np.ones_like(values),
        target_loss_scales=scales,
        target_loss_cap=_DEFAULT_TARGET_LOSS_CAP,
        options={
            "method": RAKING,
            "distance": "kl",
            "mass": FREE_MASS,
            "mass_reason": mass_reason,
            "min_weight_ratio": lower,
            "max_weight_ratio": upper if math.isfinite(upper) else None,
            "margin_tolerance": tolerance,
            "max_iterations": max_iterations,
            "iterations": raked.iterations,
            "max_relative_error": raked.max_relative_error,
        },
    )


@dataclass(frozen=True)
class _NestedPart:
    """A :class:`NestedMargin` compiled against one frame."""

    margin: NestedMargin
    cells: pd.DataFrame
    labels: tuple[str, ...]
    masks: tuple[np.ndarray, ...]
    cell_counts: tuple[np.ndarray, ...]
    base_counts: np.ndarray
    cell_parent: np.ndarray
    person_parent: np.ndarray
    person_main: np.ndarray
    base_weights: np.ndarray
    base_projection: np.ndarray | None
    weight_entity: str

    @classmethod
    def build(
        cls,
        frame: Frame,
        margin: NestedMargin,
        main_masks: Sequence[np.ndarray],
        positions: np.ndarray,
        n_groups: int,
        base_weights: np.ndarray,
        base_year: int,
        anchor: str,
        weight_entity: str,
    ) -> _NestedPart:
        projection = margin.projection
        cells = projection.for_year(projection.years[0])
        masks = tuple(_cell_masks(frame, projection, cells))
        within = list(margin.within)
        parents = cells[within].drop_duplicates().reset_index(drop=True)
        parent_keys = {
            key: index
            for index, key in enumerate(map(tuple, parents.to_numpy().tolist()))
        }
        cell_parent = np.array(
            [parent_keys[key] for key in map(tuple, cells[within].to_numpy().tolist())]
        )
        person = frame.person
        person_parent = np.full(len(person), -1, dtype=np.int64)
        values = [person[column].to_numpy() for column in within]
        for key, index in parent_keys.items():
            chosen = np.ones(len(person), dtype=bool)
            for column_values, wanted in zip(values, key, strict=True):
                chosen &= column_values == wanted
            person_parent[chosen] = index
        person_main = np.full(len(person), -1, dtype=np.int64)
        for index, mask in enumerate(main_masks):
            person_main[mask] = index
        for index, mask in enumerate(main_masks):
            if mask.any() and np.unique(person_parent[mask]).size > 1:
                raise ValueError(
                    f"NestedMargin within columns {tuple(within)} vary inside "
                    f"demographic cell {index}; each demographic cell must fall "
                    "in one parent group."
                )
        return cls(
            margin=margin,
            cells=cells,
            labels=tuple(
                _cell_label(projection, row)
                for row in cells[list(projection.cells)].itertuples(index=False)
            ),
            masks=masks,
            cell_counts=tuple(
                np.bincount(positions, weights=mask.astype(float), minlength=n_groups)
                for mask in masks
            ),
            base_counts=np.array(
                [float((mask * base_weights).sum()) for mask in masks]
            ),
            cell_parent=cell_parent,
            person_parent=person_parent,
            person_main=person_main,
            base_weights=base_weights,
            base_projection=(
                projection.for_year(base_year)[COUNT].to_numpy()
                if anchor == "frame"
                else None
            ),
            weight_entity=weight_entity,
        )

    def year_targets(
        self,
        year: int,
        main_base: np.ndarray,
        main_targets: np.ndarray,
        method: str,
    ) -> tuple[np.ndarray, list[tuple[Target, np.ndarray]]]:
        """Every cell's target this year, scaled within its parent group, and
        the targets for the cells that can be targeted."""
        projection = self.margin.projection
        cells = projection.for_year(year)
        cell_columns = list(projection.cells)
        if not cells[cell_columns].equals(self.cells[cell_columns]):
            raise ValueError("NestedMargin cells differ between years.")
        projected = cells[COUNT].to_numpy()
        if self.base_projection is not None:
            growth = np.divide(
                projected,
                self.base_projection,
                out=np.ones_like(projected),
                where=self.base_projection > 0,
            )
            raw = self.base_counts * growth
        else:
            raw = projected.astype(float)
        supported = np.array([counts.sum() > 0 for counts in self.cell_counts])
        raw = np.where(supported, raw, 0.0)
        # Each person carries their demographic cell's target per base person;
        # a parent group's total is the sum over its persons.
        per_base = np.divide(
            main_targets,
            main_base,
            out=np.zeros_like(main_targets, dtype=float),
            where=main_base > 0,
        )
        person_ratio = np.where(
            self.person_main >= 0, per_base[np.maximum(self.person_main, 0)], 0.0
        )
        in_parent = self.person_parent >= 0
        n_parents = int(self.cell_parent.max()) + 1
        parent_total = np.bincount(
            self.person_parent[in_parent],
            weights=(self.base_weights * person_ratio)[in_parent],
            minlength=n_parents,
        )
        parent_raw = np.bincount(self.cell_parent, weights=raw, minlength=n_parents)
        stranded = np.flatnonzero((parent_raw <= 0.0) & (parent_total > 0.0))
        if stranded.size:
            raise ValueError(
                "A NestedMargin parent group has a positive demographic target "
                "but no supported cell with a positive projected count to split "
                f"it across (parent groups {stranded.tolist()[:10]})."
            )
        share = np.divide(
            raw,
            parent_raw[self.cell_parent],
            out=np.zeros_like(raw),
            where=parent_raw[self.cell_parent] > 0,
        )
        values = parent_total[self.cell_parent] * share
        result = []
        for index, (label, counts) in enumerate(
            zip(self.labels, self.cell_counts, strict=True)
        ):
            if not supported[index]:
                continue
            if (
                method == RAKING
                and self.base_counts[index] == 0.0
                and values[index] == 0.0
            ):
                continue
            result.append(
                (
                    Target(
                        name=f"population[{label}]",
                        entity=self.weight_entity,
                        measure=_constant_measure(counts),
                        value=float(values[index]),
                        period=year,
                        source=projection.source,
                    ),
                    counts,
                )
            )
        return values, result

    def fit(self, year_person_weights: np.ndarray, values: np.ndarray) -> pd.DataFrame:
        """One row per cell with ``base``, ``target`` and ``achieved``."""
        fit = self.cells[list(self.margin.projection.cells)].copy()
        fit["base"] = self.base_counts
        fit["target"] = values
        fit["achieved"] = [
            float((mask * year_person_weights).sum()) for mask in self.masks
        ]
        return fit


def _constant_measure(values: np.ndarray) -> Callable[[Frame], np.ndarray]:
    def measure(frame: Frame) -> np.ndarray:  # noqa: ARG001 - Target protocol
        return values

    return measure


def _factors(
    aged: Frame,
    base: Frame,
    base_year: int,
    year: int,
    series: SeriesProjection,
    column_series: Mapping[str, str],
) -> dict[str, ScaleFactor]:
    factors: dict[str, ScaleFactor] = {}
    for column, name in column_series.items():
        entity = base.column_entity(column)
        values = base.table(entity)[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Column {column!r} contains non-finite values.")
        base_value = series.value(name, base_year)
        projected_value = series.value(name, year)
        if base_value == 0.0:
            raise ValueError(f"Series {name!r} has a zero base-year value.")
        growth = projected_value / base_value
        if not np.isfinite(growth) or growth <= 0.0:
            raise ValueError(f"Series {name!r} must have finite positive growth.")
        if name in series.totals:
            base_weights = base.resolve_weights(entity).values
            aged_weights = aged.resolve_weights(entity).values
            if not np.any(values):
                factors[column] = 1.0
                continue
            positive, negative = values > 0, values < 0
            if positive.any() and negative.any():
                # A net series does not identify gross income/loss growth.
                # Apply its growth to both gross components, preserving record
                # signs and the net-growth contract even when the net cancels.
                factors[column] = SignedScale(
                    positive=_component_factor(
                        values[positive],
                        base_weights[positive],
                        aged_weights[positive],
                        growth,
                        column,
                    ),
                    negative=_component_factor(
                        values[negative],
                        base_weights[negative],
                        aged_weights[negative],
                        growth,
                        column,
                    ),
                )
            else:
                factors[column] = _component_factor(
                    values, base_weights, aged_weights, growth, column
                )
        else:
            factors[column] = growth
    return factors


def _component_factor(
    values: np.ndarray,
    base_weights: np.ndarray,
    aged_weights: np.ndarray,
    growth: float,
    column: str,
) -> float:
    """Scale one sign's gross total without creating or removing support."""
    base_total = float((base_weights * values).sum())
    aged_total = float((aged_weights * values).sum())
    if base_total == 0.0 and aged_total == 0.0:
        return 1.0
    if base_total == 0.0 or aged_total == 0.0:
        raise ValueError(
            f"Column {column!r} cannot preserve gross growth with a positive "
            "factor because a component has zero weighted support."
        )
    factor = growth * base_total / aged_total
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"Column {column!r} has no finite positive aging factor.")
    return factor


def score_predictions(
    frame: Frame,
    result: StaticAgingResult,
    measures: Mapping[str, Callable[[Frame], float]],
    projections: Mapping[str, Mapping[int, float]],
) -> pd.DataFrame:
    """Compare what the projected frames imply with external projections.

    Nothing here feeds back into weights or factors: this is the scorecard for
    the counts and totals static aging predicts rather than targets.

    Args:
        frame: The base-year frame.
        result: The static-aging result.
        measures: ``name -> measure(frame) -> float`` computed on each
            projected frame (for example a weighted count of recipients).
        projections: ``name -> {year: external value}``.

    Returns:
        One row per (name, year) with ``predicted``, ``external`` and
        ``ratio`` columns, for the years both sides carry.
    """
    rows = []
    for name, measure in measures.items():
        external = projections.get(name, {})
        for projection in result.years:
            if projection.year not in external:
                continue
            aged = result.frame_for(frame, projection.year)
            predicted = float(measure(aged))
            value = float(external[projection.year])
            rows.append(
                {
                    "name": name,
                    YEAR: projection.year,
                    "predicted": predicted,
                    "external": value,
                    "ratio": predicted / value if value else np.nan,
                }
            )
    return pd.DataFrame(rows, columns=["name", YEAR, "predicted", "external", "ratio"])


def ssa_population_projection(
    path: str | Path,
    *,
    age_top: int = 85,
    age_bands: Mapping[int, int] | None = None,
    sex_column: str = "is_female",
    age_column: str = "age",
) -> DemographicProjection:
    """Read SSA's single-year-of-age population projection into cells.

    The file is the Trustees Report population table (``SSPopJul_TR<year>.csv``)
    with ``Year``, ``Age``, ``M Tot`` and ``F Tot`` columns. Pool ages at or
    above ``age_top`` into one cell. ``age_bands`` maps a lower age to an
    inclusive upper age; pool each range into its lower age code. For CPS
    ASEC coding, pass ``age_bands={80: 84}`` alongside ``age_top=85``.
    Bands must not overlap each other or the open-ended top-coded cell.
    """
    bands = sorted((age_bands or {}).items())
    previous_upper = -1
    for lower, upper in bands:
        if (
            not isinstance(lower, (int, np.integer))
            or not isinstance(upper, (int, np.integer))
            or not 0 <= lower <= upper < age_top
            or lower <= previous_upper
        ):
            raise ValueError(
                "age_bands must contain disjoint integer ranges below age_top."
            )
        previous_upper = upper
    table = pd.read_csv(path)
    required = {"Year", "Age", "M Tot", "F Tot"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"SSA population file is missing columns {missing}.")
    age = table["Age"].astype(int).clip(upper=age_top)
    for lower, upper in bands:
        age = age.mask(age.between(lower, upper), lower)
    long = pd.concat(
        [
            pd.DataFrame(
                {
                    YEAR: table["Year"].astype(int),
                    age_column: age,
                    sex_column: female,
                    COUNT: table[column].astype(float),
                }
            )
            for column, female in (("M Tot", False), ("F Tot", True))
        ]
    )
    counts = long.groupby([YEAR, age_column, sex_column], as_index=False)[COUNT].sum()
    return DemographicProjection(
        counts=counts,
        cells=(age_column, sex_column),
        source=f"SSA Trustees Report population projection ({Path(path).name})",
    )


def age_band(age: object, lowers: Sequence[int]) -> np.ndarray:
    """The lower edge of each age's band, or -1 below the first edge.

    ``lowers`` are increasing non-negative integers; band ``i`` runs from
    ``lowers[i]`` up to ``lowers[i + 1]``, and the last band is open-ended.
    """
    edges = _checked_band_edges(lowers)
    ages = np.asarray(age, dtype=np.float64)
    if not np.isfinite(ages).all():
        raise ValueError("Ages must be finite.")
    index = np.searchsorted(edges, ages, side="right") - 1
    return np.where(index >= 0, edges[np.maximum(index, 0)], -1).astype(np.int64)


def _checked_band_edges(lowers: Sequence[int]) -> np.ndarray:
    edges = list(lowers)
    if not edges or any(
        not isinstance(edge, (int, np.integer)) or isinstance(edge, bool) or edge < 0
        for edge in edges
    ):
        raise ValueError("Age band edges must be non-negative integers.")
    if any(later <= earlier for earlier, later in zip(edges, edges[1:], strict=False)):
        raise ValueError("Age band edges must increase.")
    return np.asarray(edges, dtype=np.int64)


def ssa_marital_projection(
    path: str | Path,
    *,
    age_bands: Sequence[int] = MARITAL_AGE_BANDS,
    sex_column: str = "is_female",
    band_column: str = "marital_age_band",
    marital_column: str = "marital_status",
) -> NestedMargin:
    """Read SSA's projection of persons by age band, sex and marital status.

    The file is the Trustees Report population table (``SSPopJul_TR<year>.csv``),
    whose ``M Sin``, ``M Mar``, ``M Wid``, ``M Div`` and ``F ...`` columns
    split each age and sex into never married, married, widowed and divorced
    (:data:`MARITAL_STATUSES`). Ages are pooled into ``age_bands``
    (:func:`age_band`); ages below the first edge are left out. The result is
    a :class:`NestedMargin` within ``(band_column, sex_column)``: within each
    age band and sex, static aging moves only the split by marital status.

    A frame aged with it needs person columns ``band_column`` (the band's
    lower edge, from :func:`age_band` on the frame's own ages), ``sex_column``
    and ``marital_column`` (one of :data:`MARITAL_STATUSES`).
    """
    edges = _checked_band_edges(age_bands)
    table = pd.read_csv(path)
    columns = [
        f"{sex} {code}" for sex in ("M", "F") for code in _SSA_MARITAL_COLUMNS.values()
    ]
    missing = sorted({"Year", "Age", *columns} - set(table.columns))
    if missing:
        raise ValueError(
            f"SSA population file is missing marital-status columns {missing}."
        )
    band = age_band(table["Age"].astype(int), edges.tolist())
    table = table.loc[band >= 0]
    band = band[band >= 0]
    long = pd.concat(
        [
            pd.DataFrame(
                {
                    YEAR: table["Year"].astype(int).to_numpy(),
                    band_column: band,
                    sex_column: sex == "F",
                    marital_column: status,
                    COUNT: table[f"{sex} {code}"].astype(float).to_numpy(),
                }
            )
            for sex in ("M", "F")
            for status, code in _SSA_MARITAL_COLUMNS.items()
        ]
    )
    counts = long.groupby(
        [YEAR, band_column, sex_column, marital_column], as_index=False
    )[COUNT].sum()
    return NestedMargin(
        projection=DemographicProjection(
            counts=counts,
            cells=(band_column, sex_column, marital_column),
            source=(
                "SSA Trustees Report population projection by marital status "
                f"({Path(path).name})"
            ),
        ),
        within=(band_column, sex_column),
    )
