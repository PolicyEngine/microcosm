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
  gives the year's values. Columns named in a column group share one pooled
  factor instead: the one that makes their summed weighted total grow by the
  series' growth, solved separately for positive amounts and losses when the
  members hold both (:class:`ColumnGroupFactor`). A group suits components of
  one total, such as the types of Social Security benefit, whose split the
  reweighting may move in ways the total's growth says nothing about.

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
  learning rate or seed. One solve never loosens its bounds or drops a cell
  it was given: it rechecks every returned weight's cell totals on the
  original matrix and its ratio on the original base weight, and raises on
  a miss.

Raking measures the distance over records by default (``distance_form=
"count"``): a household moves on the sum of its members' cell multipliers (in
logs). ``distance_form="mean"`` sums the distance over persons instead, so a
household moves on its members' mean multiplier. Neither form is neutral to
household composition; the receipts let the two be compared.

``ratio_bounds="ladder"`` replaces fixed ratio bounds with a ladder of
attempts per year: the unbounded solve, kept if every ratio lies in a box
around the year's cell growth range; the box itself; the envelope of the box
and ``[1/3, 3]``; then cells pooled in a declared order (:class:`CellPooling`),
each step retried with the same three bounds. The ladder builds a pooling
step only when the step before has failed (every rung failed, or its
unbounded solve was proven infeasible, which skips its bounded rungs; a
numerical failure proves nothing and skips nothing), and releases that step
first; once a year is recorded, its kept step is released too. The year
fails if every rung fails: with :class:`RakingInfeasibleError` only when the
last step's unbounded solve or widest rung was proven infeasible, and
otherwise with :class:`RakingConvergenceError`. :class:`BoundsRung` records
the rung each year used and every attempt before it.

A cell is supported when a person with a positive base weight holds it,
decided before any pooling or rescaling: zero-weight records cannot carry a
target, since weights move multiplicatively. Under ``anchor="frame"`` a
supported cell's target is its base-year weighted count times the
projection's growth. Growth from a zero base-year count to a positive one
raises, and so does a target that is not finite; a growth that over- or
underflows on the way to a normal target (a frame count of ``1e100`` and a
projection from ``1e200`` to ``1e-150``: a growth of ``1e-350``, which
rounds to 0, and a target of ``1e-250``) is taken again without that
rounding; and a target from positive counts that is still 0 or below
float64's smallest normal value raises before any pooling. Each names the
cell and year. A cell the projection counts zero in both years keeps the
frame's count (:attr:`YearProjection.zero_source_cells`).

Either method reports, for each year: its :class:`WeightShift` from the
base-year weights; its :class:`PersonDistance`, beside Lagrange-dual lower
bounds, floored at 0, on the distance of any weights that meet the same
cells to within a tolerance (a raking year's own weights among them; an
Adam year's can miss the cells by more and sit below them); every
unsupported cell (:attr:`YearProjection.skipped_cells`); its
zero-source cells; and the persons in no demographic cell
(:class:`UncoveredPersons`), whom no target reaches. Each column group's
pooled factor is in :attr:`YearProjection.column_groups`. A projection that
names only some of the frame's cells can fit them (raking, to its
tolerance) while those persons move freely: the fit covers only the persons in its cells. The KL
bound comes from unbounded person-level raking
under either method, so :mod:`microcosm.calibrate.raking` runs on the Adam
path too, without changing its weights. The distances, effective sample
sizes and bounds are computed with the weights scaled by a power of two,
which changes none of them in exact arithmetic; a value float64 still cannot
hold is ``None`` with its reason, not a 0, ``inf`` or ``NaN`` that over- or
underflow made.

A :class:`NestedMargin` adds cells that refine the demographic cells
(marital status within age band and sex, say); its targets are scaled to
sum, within each parent group, to the demographic cells' targets, carried by
the group's supported cells. A group's target is the sum of its demographic
cells' targets, rounded once, never a sum over persons of each cell's
target per base-year person, which a normal target over a huge base count
rounds to 0. Every person in a parent group must fall in a demographic cell
and a nested cell, so the two sets never conflict. A parent group whose
target, or whose cells' targets before that scaling, sum past float64's
largest value raises, naming the year and the group, rather than scaling
to zero or infinite targets. So does a supported cell with a
positive count (the projection's, or under ``anchor="frame"`` the frame's
count kept from zero to zero), in a group with a positive target, whose
scaled target is 0 or below float64's smallest normal value, naming the
year, the margin, the group and the cell. A subnormal group target gives
such a target, and so does a share of the group so small that the target
itself is below that value. A share or product that merely rounds on the
way to a normal target (a group target of ``1e300``, and a cell counting
``1e-20`` of its group's ``1e300``: a share of ``1e-320``, which keeps few
digits, and a target of ``1e-20``) is taken again without that rounding
and kept. Under ``anchor="frame"`` a cell whose count before scaling (the
frame's count times the growth) is 0 or below that value though its
counts are positive is refused earlier, where that count is taken, naming
the cell and year. A group whose target is 0 gives its cells zero
targets, and a cell the
projection counts 0 in the year gets a zero target (unless, under
``anchor="frame"``, it counts the cell 0 in the base year too, which keeps
the frame's count); neither is refused.

The population readers check the file before they sum rows into cells, so
a malformed file raises instead of changing a cell's count unnoticed. Each
reader first checks its arguments (``label`` for a buffer, then
``age_top`` and ``age_bands`` or the band edges); a file pandas cannot
parse at all (an empty one, say) raises pandas' own error. Then, in
order:

* The SSA readers (:func:`ssa_population_projection`,
  :func:`ssa_marital_projection`) refuse a file missing a column they read
  (``Year``, ``Age``, and ``M Tot`` and ``F Tot`` or the eight marital
  columns) and a file with a header but no data rows. They read each row's
  ``Year`` and ``Age`` as text and check them before any integer cast:
  whole numbers, years from 1900 to 2300 and ages from 0 to 150 (on the
  parsed values), each label written in digits as CBO's must be (so
  ``"15.00000000000000001"``, ``"1e1"`` and ``"-0"``, which a float parse
  reads as whole numbers, are refused), each (Year, Age) once, and every
  year holding the same ages (:func:`_checked_ssa_keys`). Then come the
  counts (below), and last a
  check that ``age_top`` or the top band edge is not above the file's top
  age.
* The CBO readers (:func:`cbo_population_projection`,
  :func:`cbo_marital_projection`) refuse a file missing a column they read
  (``year``, ``age``, ``marital``, ``sex``, ``number_of_people``). They
  check each row's labels as written: a numeric age must be a whole number
  written in digits, and the open top age its digits and ``+``, since a
  float parse reads ``"15.00000000000000001"``, ``"1e1"`` or ``"-0"`` as a
  whole number; an age label of digits too long for float64 is refused as
  unreadable.
  There is one open top age (a file with no data rows has none, and is
  refused here), no older than 150, and no numeric age at or above it.
  Years are whole numbers written in digits, from 1900 to 2300; sex and
  marital codes are CBO's; each (year, age, sex, marital) appears once; and
  the panel is complete (:func:`_read_cbo_ss_area`). Then come the counts
  (below), and last a check that ``age_top`` or the top band edge is not
  above the open top age.
* Every reader checks, on every row and before any cast or sum, each
  count it sums (SSA's ``M Tot`` and ``F Tot``, or its eight marital
  columns, ages below the first band included; CBO's ``number_of_people``),
  and refuses a blank count (pandas reads ``NA`` and ``null`` as blank),
  a non-numeric one, a Boolean column, a count that is not finite in
  float64 or a negative one, naming the first bad row's key and its value
  (:func:`_checked_counts`): a sum would skip a blank count and let a
  negative one cancel another row's.

The :class:`DemographicProjection` a reader returns checks the summed
counts again (see its docstring).

Each reader takes a path or an open binary buffer of the file's bytes (with
``label`` naming the file), so a caller can parse the bytes it checked
against a pinned digest.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import IO

import numpy as np
import pandas as pd
from scipy import sparse, special

from microcosm.calibrate.raking import (
    DEFAULT_MARGIN_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    RakingConvergenceError,
    RakingError,
    RakingInfeasibleError,
    bounded_raking,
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
    "BOUNDS_LADDER",
    "COUNT_FORM",
    "DISTANCE_FORMS",
    "FIXED_BOUNDS",
    "MARITAL_AGE_BANDS",
    "MARITAL_LEVELS_CALIBRATED",
    "MARITAL_STATUSES",
    "MEAN_FORM",
    "RAKING",
    "RATIO_BOUNDS",
    "BoundsRung",
    "CellPooling",
    "ColumnGroup",
    "ColumnGroupFactor",
    "DemographicProjection",
    "NestedMargin",
    "PersonDistance",
    "SeriesProjection",
    "StaticAgingResult",
    "UncoveredPersons",
    "WeightShift",
    "YearProjection",
    "age_band",
    "cbo_marital_projection",
    "cbo_population_projection",
    "five_year_age_pooling",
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

#: Raking's distance summed over weight-entity records (the default): a
#: household moves on the sum of its members' cell multipliers, in logs.
COUNT_FORM = "count"
#: Raking's distance summed over persons: a household moves on the mean of its
#: members' cell multipliers, in logs.
MEAN_FORM = "mean"
DISTANCE_FORMS = (COUNT_FORM, MEAN_FORM)
#: Raking within ``[min_weight_ratio, max_weight_ratio]`` (the default).
FIXED_BOUNDS = "fixed"
#: Raking through the bounds ladder (:class:`BoundsRung`).
BOUNDS_LADDER = "ladder"
RATIO_BOUNDS = (FIXED_BOUNDS, BOUNDS_LADDER)
#: The ladder's box around a year's cell growth range ``[g_min, g_max]``:
#: ``[0.8 g_min, 1.25 g_max]``, kept within ``[0, 1]`` below and at least 1
#: above. The multipliers are judgment, to be confirmed on a real build.
LADDER_BOX_MULTIPLIERS = (0.8, 1.25)
#: The ladder's wide rung, widened further if the box already reaches past it.
LADDER_WIDE_BOUNDS = (1.0 / 3.0, 3.0)
#: The frame metadata key a base sets to the Boolean ``True`` once its marital
#: levels are calibrated (microcosm#1212). A projection-anchored marital margin
#: needs it; any other value, the string ``"true"`` included, is refused.
MARITAL_LEVELS_CALIBRATED = "marital_levels_calibrated"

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
#: The years a population projection may name. A year outside them is a
#: misread number; it is refused while still a float, since casting a huge
#: value to an integer can wrap it into a plausible one.
_YEAR_RANGE = (1900, 2300)
#: The oldest age a population file may name, checked the same way. Nobody
#: lives longer, and the bound keeps a file's open top age castable.
_MAX_AGE = 150


@dataclass(frozen=True)
class DemographicProjection:
    """Projected person counts by year and demographic cell.

    Attributes:
        counts: One row per (year, cell) with the cell columns, a ``year``
            column and a ``count`` column. Every year must carry the same set
            of cells. Years must be whole numbers from 1900 to 2300; ``2025.5``
            is refused, never truncated to 2025.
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
        counts[YEAR] = _whole_numbers(
            counts[YEAR], "years", "DemographicProjection", *_YEAR_RANGE
        )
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

    A cell that no record with a positive base weight holds cannot carry a
    target: raking leaves it out, and ``method="adam"`` leaves out a cell no
    record holds and targets one that only zero-weight records hold at zero
    (those records keep their zero weights). Its parent group's target is
    split across the group's supported cells instead, and under either method
    and anchor the year's ``skipped_cells`` lists the cell with its parent
    group, the cells that carry the group's target and the value the solver
    targets it at (``solver_target``).

    ``projection_anchor_requires`` names a frame metadata key that must be
    the Boolean ``True`` (not a truthy string or number) before the margin may
    run with ``anchor="projection"``, which would impose the projection's
    level on the frame's split. The marital readers
    set it to :data:`MARITAL_LEVELS_CALIBRATED`: the base's marital levels are
    wrong until microcosm#1212 is fixed.
    """

    projection: DemographicProjection
    within: tuple[str, ...]
    projection_anchor_requires: str | None = None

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
class CellPooling:
    """The order in which the bounds ladder pools demographic cells.

    Pooling step ``k`` merges each of the first ``k`` groups of ``column``
    values into one cell, within every combination of the other cell columns
    (for age and sex cells: within each sex). Groups must be disjoint and hold
    at least two values each.
    """

    column: str
    groups: tuple[tuple[object, ...], ...]

    def __post_init__(self) -> None:
        groups = tuple(tuple(group) for group in self.groups)
        if not groups:
            raise ValueError("CellPooling needs at least one group.")
        seen: set[object] = set()
        for group in groups:
            if len(group) < 2:
                raise ValueError(
                    f"Each CellPooling group pools at least two values: {group}."
                )
            if seen & set(group):
                raise ValueError("CellPooling groups must be disjoint.")
            seen |= set(group)
        object.__setattr__(self, "groups", groups)


def five_year_age_pooling(ages: Sequence[int], *, column: str = "age") -> CellPooling:
    """Single ages pooled into five-year bands (0-4, 5-9, ...), oldest first.

    ``ages`` are the single-year age codes to pool, for CPS-coded cells the
    ages below the 80-84 band. A band with fewer than two of them is left out.
    """
    values = sorted({int(age) for age in ages})
    if any(age < 0 for age in values):
        raise ValueError("Ages must be non-negative.")
    bands: dict[int, list[int]] = {}
    for age in values:
        bands.setdefault(age // 5, []).append(age)
    groups = tuple(
        tuple(bands[band])
        for band in sorted(bands, reverse=True)
        if len(bands[band]) > 1
    )
    return CellPooling(column=column, groups=groups)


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

    The distances and effective sample sizes are computed with the weights
    scaled by a power of two (:func:`_distances`,
    :func:`_effective_sample_size`), which changes none of them in exact
    arithmetic and keeps their squares and sums in float64's range. A value
    float64 still cannot hold is ``None``, with the reason in
    :attr:`unavailable`, not a 0, ``inf`` or ``NaN`` that over- or underflow
    made.

    Attributes:
        kl_distance: ``sum(w log(w / d) - w + d) / sum(d)``, the distance
            raking minimizes (:func:`~microcosm.calibrate.raking.kl_distance`),
            with the terms near ratio one summed by a series, and a term
            whose ratio float64 cannot hold taken from ``log w - log d``
            (see :func:`_kl`).
        chi_square_distance: ``sum((w - d) ** 2 / d) / sum(d)``
            (:func:`~microcosm.calibrate.chi_square_distance`).
        min_ratio, max_ratio: The smallest and largest ``w / d``.
        p1_ratio, median_ratio, p99_ratio: The 1st, 50th and 99th
            percentiles of ``w / d`` over records, unweighted (numpy's
            linear interpolation between the two order statistics around
            each). Each of these five is ``None`` when an order statistic
            it reads is a ratio float64 cannot hold: past its largest value
            (a weight more than about ``2 ** 1024`` times its base weight),
            or a positive weight's ratio below its smallest normal value,
            where it rounds to 0 or loses digits (:func:`_ratio_statistics`).
        effective_sample_size: Kish's ``(sum w) ** 2 / sum(w ** 2)`` for the
            year's weights.
        base_effective_sample_size: The same for the base-year weights.
        share_changed: The share of records whose ratio moved from 1 by more
            than :data:`CHANGED_RATIO`.
        max_margin_error: The largest ``|achieved - target| / target`` over
            the fitted cells with a positive base-year weighted count and a
            positive target, or ``None`` when no fit was given (no reason
            then) or when it is not finite in float64 (with its reason).
        unavailable: Why each ``None`` distance, effective sample size,
            ratio statistic or margin error is withheld, keyed by its name
            (``effective_sample_size_ratio`` included). Held as a read-only
            copy of the mapping given; :meth:`to_dict` writes it as a plain
            ``dict``, and ``dataclasses.asdict`` cannot convert the record
            (use :meth:`to_dict`).
    """

    kl_distance: float | None
    chi_square_distance: float | None
    min_ratio: float | None
    max_ratio: float | None
    effective_sample_size: float | None
    base_effective_sample_size: float | None
    share_changed: float
    max_margin_error: float | None
    p1_ratio: float | None
    median_ratio: float | None
    p99_ratio: float | None
    # Left out of the hash (a mappingproxy has none); equality still reads it.
    unavailable: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )

    def __post_init__(self) -> None:
        # A copy, so a caller's later change to its own dict cannot reach in.
        object.__setattr__(
            self, "unavailable", MappingProxyType(dict(self.unavailable))
        )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        # A mappingproxy cannot be pickled or deep-copied; rebuild from a dict.
        values = [getattr(self, item.name) for item in fields(self)]
        return (type(self), (*values[:-1], dict(self.unavailable)))

    @property
    def effective_sample_size_ratio(self) -> float | None:
        """The year's Kish effective sample size over the base year's, or
        ``None`` when either is withheld or the base year's is 0."""
        if self.effective_sample_size is None or not self.base_effective_sample_size:
            return None
        return self.effective_sample_size / self.base_effective_sample_size

    def to_dict(self) -> dict[str, object]:
        return {
            "kl_distance": self.kl_distance,
            "chi_square_distance": self.chi_square_distance,
            "min_ratio": self.min_ratio,
            "p1_ratio": self.p1_ratio,
            "median_ratio": self.median_ratio,
            "p99_ratio": self.p99_ratio,
            "max_ratio": self.max_ratio,
            "effective_sample_size": self.effective_sample_size,
            "base_effective_sample_size": self.base_effective_sample_size,
            "effective_sample_size_ratio": self.effective_sample_size_ratio,
            "share_changed": self.share_changed,
            "max_margin_error": self.max_margin_error,
            "unavailable": dict(self.unavailable),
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

    Raises:
        ValueError: If the weights are misaligned, any weight is negative or
            not finite, no base weight is positive, or a fit lacks a column.
    """
    base = np.asarray(base_weights, dtype=np.float64)
    year = np.asarray(weights, dtype=np.float64)
    if base.shape != year.shape:
        raise ValueError(
            f"weights shape {year.shape} must match base shape {base.shape}."
        )
    for label, values in (("base_weights", base), ("weights", year)):
        if not np.isfinite(values).all() or (values < 0.0).any():
            raise ValueError(f"weight_shift requires finite, non-negative {label}.")
    supported = base > 0.0
    if not supported.any():
        raise ValueError("weight_shift needs a positive base weight.")
    # A weight past about 2 ** 1024 times its base weight overflows the
    # ratio; _ratio_statistics withholds what that reaches.
    with np.errstate(over="ignore", under="ignore"):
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
            # Checked below: an error past float64's largest value is withheld.
            with np.errstate(over="ignore", invalid="ignore"):
                errors.append(float(np.max(np.abs(achieved - target) / target)))
    kl, chi, unavailable = _distances(year, base)
    statistics, ratio_reasons = _ratio_statistics(year[supported], base[supported])
    unavailable.update(ratio_reasons)
    max_margin_error = max(errors) if errors else None
    if errors and not all(math.isfinite(error) for error in errors):
        max_margin_error = None
        unavailable["max_margin_error"] = (
            "not finite in float64: a cell's achieved count, or its error "
            "relative to its target, is past float64's largest value"
        )
    year_ess, year_reason = _effective_sample_size(year)
    base_ess, base_reason = _effective_sample_size(base)
    for name, reason in (
        ("effective_sample_size", year_reason),
        ("base_effective_sample_size", base_reason),
    ):
        if reason is not None:
            unavailable[name] = reason
    if year_ess is None or not base_ess:
        unavailable["effective_sample_size_ratio"] = (
            "an effective sample size it divides is withheld"
        )
    return WeightShift(
        kl_distance=kl,
        chi_square_distance=chi,
        min_ratio=statistics["min_ratio"],
        max_ratio=statistics["max_ratio"],
        effective_sample_size=year_ess,
        base_effective_sample_size=base_ess,
        # An overflowed ratio (inf) or one rounded to 0 moved from 1 too.
        share_changed=float(np.mean(np.abs(ratio - 1.0) > CHANGED_RATIO)),
        max_margin_error=max_margin_error,
        p1_ratio=statistics["p1_ratio"],
        median_ratio=statistics["median_ratio"],
        p99_ratio=statistics["p99_ratio"],
        unavailable=unavailable,
    )


#: Each :class:`WeightShift` ratio statistic and the quantile it takes.
_RATIO_QUANTILES = (
    ("min_ratio", 0.0),
    ("p1_ratio", 0.01),
    ("median_ratio", 0.5),
    ("p99_ratio", 0.99),
    ("max_ratio", 1.0),
)


def _ratio_statistics(
    weights: np.ndarray, base: np.ndarray
) -> tuple[dict[str, float | None], dict[str, str]]:
    """The weight-ratio statistics of :class:`WeightShift`, and why any is
    withheld.

    ``weights`` and ``base`` are aligned, finite and non-negative, and every
    ``base`` value is positive. The ratios are ``weights / base``. A ratio
    float64 cannot hold is one past its largest value (``inf``: a weight
    more than about ``2 ** 1024`` times its base weight) or a positive
    weight's ratio below its smallest normal value, where it rounds to 0 or
    loses digits; a zero weight's ratio is exactly 0. A statistic is taken
    as before (``min``, ``max`` or ``np.quantile``'s linear interpolation)
    when every order statistic it reads holds a ratio float64 can hold, and
    is otherwise ``None`` with its reason: interpolating with ``inf`` gives
    ``inf`` or ``NaN``, and a rounded-away ratio would be reported as 0.

    Rounding keeps the ratios' order, so the order statistics are ranked by
    the computed ratio, a zero weight's exact 0 before a positive weight's
    ratio rounded to 0. ``np.quantile`` at ``q`` reads ranks ``floor(v)``
    and ``floor(v) + 1`` for ``v = (n - 1) q``, or rank ``n - 1`` alone
    when ``v >= n - 1`` (numpy 2's ``_get_indexes``).
    """
    with np.errstate(over="ignore", under="ignore"):
        ratio = weights / base
    overflowed = ~np.isfinite(ratio)
    rounded = (weights > 0.0) & (ratio < _TINY)
    lost = overflowed | rounded
    order = np.lexsort((weights > 0.0, ratio))
    count = ratio.size
    values: dict[str, float | None] = {}
    unavailable: dict[str, str] = {}
    for name, quantile in _RATIO_QUANTILES:
        if name == "min_ratio":
            ranks = [0]
        elif name == "max_ratio":
            ranks = [count - 1]
        else:
            virtual = (count - 1) * quantile
            first = math.floor(virtual)
            ranks = [count - 1] if virtual >= count - 1 else [first, first + 1]
        read = order[ranks]
        if not lost[read].any():
            if name == "min_ratio":
                values[name] = float(ratio.min())
            elif name == "max_ratio":
                values[name] = float(ratio.max())
            else:
                values[name] = float(np.quantile(ratio, quantile))
            continue
        kinds = []
        if overflowed[read].any():
            kinds.append(
                "past float64's largest value (a weight more than about "
                "2 ** 1024 times its base weight)"
            )
        if rounded[read].any():
            kinds.append(
                "below float64's smallest normal value for a positive weight "
                "(less than about 2 ** -1022 times its base weight), where it "
                "rounds to 0 or loses digits"
            )
        values[name] = None
        unavailable[name] = (
            "withheld: it reads a weight ratio float64 cannot hold, "
            f"{' and '.join(kinds)}"
        )
    return values, unavailable


def _sum_exponent(values: np.ndarray) -> int:
    """``E`` with ``sum(ldexp(values, E))`` in ``[0.5, 1)``.

    For finite, non-negative ``values`` with a positive sum. ``E`` is found
    from the largest value first, so a sum that overflows float64 still
    scales. When scaling by the largest value's power of two is exact, as it
    is for any weights a frame holds, ``E`` is ``-frexp(sum(values))[1]``:
    the sum of the exactly scaled values is the scaled sum.
    """
    first = -math.frexp(float(np.max(values)))[1]
    with np.errstate(under="ignore"):
        total = float(np.ldexp(values, first).sum())
    return first - math.frexp(total)[1]


def _rounded_sum(values: np.ndarray) -> float:
    """The sum of finite ``values``, rounded once (:func:`math.fsum`), or
    ``inf`` when it is past float64's largest value."""
    try:
        return math.fsum(values.tolist())
    except OverflowError:
        return math.inf


def _product_quotient(
    factor: np.ndarray, numerator: np.ndarray, denominator: np.ndarray
) -> np.ndarray:
    """``factor * (numerator / denominator)`` for positive, finite, aligned
    arrays, with no intermediate over- or underflow.

    Each value is split into its mantissa in ``[0.5, 1)`` and its power of
    two (:func:`numpy.frexp`, exact on subnormals too), the mantissas are
    combined in the same order and with the same two roundings as the
    direct form, and the powers of two are added once, at the end
    (:func:`numpy.ldexp`). Where the direct form's quotient and product are
    normal numbers the two agree bit for bit; where the quotient alone
    over- or underflows (``1e100 * (1e-150 / 1e200)``: the quotient
    ``1e-350`` rounds to 0, the result is ``1e-250``) this one is still the
    correctly scaled product. A result past float64's largest value is
    ``inf``, and one below its smallest normal value rounds to a subnormal
    or 0: callers refuse both.
    """
    factor_mantissa, factor_exponent = np.frexp(factor)
    numerator_mantissa, numerator_exponent = np.frexp(numerator)
    denominator_mantissa, denominator_exponent = np.frexp(denominator)
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(
            factor_mantissa * (numerator_mantissa / denominator_mantissa),
            factor_exponent + numerator_exponent - denominator_exponent,
        )


def _share(
    part: np.ndarray, whole: np.ndarray, denominator: float | None = None
) -> tuple[float | None, str | None]:
    """``sum(part) / sum(whole)`` for finite, non-negative ``part`` and
    ``whole``, ``part`` a part of ``whole``, and why it is withheld.

    The direct quotient of the two sums (``denominator``, when given, is the
    caller's own sum of ``whole``) is kept wherever both sums are finite,
    so on any ordinary counts the share is the direct one bit for bit. When
    a sum is past float64's largest value (two counts of ``1e308`` each sum
    to ``inf``, which put each one's share at 0), each sum is taken with its
    values scaled by the power of two that brings it into ``[0.5, 1)``
    (:func:`_sum_exponent`) and the quotient scaled back: two counts of
    ``1e308`` are half each. The share is 0 when ``part`` holds no positive
    value or ``whole`` sums to 0, and ``None``, with the reason, when it is
    positive but below float64's smallest normal value, where it rounds to
    0 or loses digits.
    """
    part = np.asarray(part, dtype=np.float64)
    whole = np.asarray(whole, dtype=np.float64)
    if not (part > 0.0).any() or not (whole > 0.0).any():
        return 0.0, None
    with np.errstate(over="ignore", under="ignore"):
        numerator = float(part.sum())
        if denominator is None:
            denominator = float(whole.sum())
        if math.isfinite(numerator) and math.isfinite(denominator):
            share = numerator / denominator
        else:
            part_exponent = _sum_exponent(part)
            whole_exponent = _sum_exponent(whole)
            scaled = float(np.ldexp(part, part_exponent).sum()) / float(
                np.ldexp(whole, whole_exponent).sum()
            )
            share = float(np.ldexp(scaled, whole_exponent - part_exponent))
    if share >= _TINY and math.isfinite(share):
        return share, None
    return None, (
        "withheld: positive, but below float64's smallest normal value "
        f"({_TINY:.6g}), where it rounds to 0 or loses digits"
    )


def _distances(
    weights: np.ndarray, anchor: np.ndarray
) -> tuple[float | None, float | None, dict[str, str]]:
    """The KL and chi-square distances of ``weights`` from ``anchor``.

    ``weights`` and ``anchor`` are aligned, finite and non-negative, and
    ``anchor`` has a positive sum. Both distances are ``sum_i d_i G(w_i /
    d_i) / sum(d)``, unchanged when ``w`` and ``d`` are scaled by one factor,
    so both are first scaled by the power of two that brings ``sum(d)`` into
    ``[0.5, 1)`` (:func:`_sum_exponent`, as :func:`_dual_bound` scales). That
    scaling is exact unless a value overflows or falls below float64's
    normal range, so on any weights a frame holds the chi-square distance is
    the one :func:`~microcosm.calibrate.chi_square_distance` gives unscaled,
    bit for bit, and it keeps every square and sum away from overflow and
    from the subnormals (base weights of a few times ``2 ** -1074``, or near
    ``1e308``). The KL distance is :func:`_kl`'s.

    A distance is ``None``, with the reason keyed by its name in the
    returned mapping, when: a record with a zero base weight has a positive
    weight (the distance is infinite by definition); a scaled weight
    overflows (a weight above about ``2 ** 1023`` times ``sum(d)``, which
    puts both distances above float64's range too); a weight falls below
    float64's normal range when scaled (the weights span more than one power
    of two can hold, so the scaling would round); a weight differs from its
    base weight by less than ``2 ** -511`` once scaled, so the difference's
    square falls below the normal range (chi-square, and KL when that weight
    is positive: a zero weight's KL term is its base weight exactly); or the
    computation is still not finite.

    Raises:
        ValueError: If the vectors are misaligned, any value is negative or
            not finite, or ``anchor`` has no positive value.
    """
    if weights.shape != anchor.shape:
        raise ValueError(
            f"weights shape {weights.shape} must match anchor shape {anchor.shape}."
        )
    for label, values in (("weights", weights), ("anchor", anchor)):
        if not np.isfinite(values).all() or (values < 0.0).any():
            raise ValueError(f"The distances require finite, non-negative {label}.")
    if not (anchor > 0.0).any():
        raise ValueError("The distances require a positive anchor weight.")
    names = ("kl_distance", "chi_square_distance")
    if (weights[anchor <= 0.0] > 0.0).any():
        reason = (
            "infinite: a record with a zero base weight has a positive weight, "
            "which no rescaling of a zero reaches"
        )
        return None, None, dict.fromkeys(names, reason)
    exponent = _sum_exponent(anchor)
    with np.errstate(over="ignore", under="ignore"):
        scaled_anchor = np.ldexp(anchor, exponent)
        scaled = np.ldexp(weights, exponent)
        if not np.isfinite(scaled).all():
            reason = (
                "not finite in float64: a weight is more than about 2 ** 1023 "
                "times the base weights' total, so the distance is too"
            )
            return None, None, dict.fromkeys(names, reason)
        exact = np.array_equal(np.ldexp(scaled, -exponent), weights) and np.array_equal(
            np.ldexp(scaled_anchor, -exponent), anchor
        )
        if not exact:
            reason = (
                "withheld: scaled so the base weights sum to about 1, a weight "
                "falls below float64's normal range and would round (the "
                "weights span more than one power of two can hold)"
            )
            return None, None, dict.fromkeys(names, reason)
        # Scaled exactly, a nonzero w - d below 2 ** -511 still squares below
        # the normal range (to 0 below 2 ** -537), so chi-square's term
        # (w - d) ** 2 / d loses its digits, however large it is once divided
        # by a small d; a positive w's KL term, built from the same small
        # numbers, can too. Both need w and d under about 2 ** -458.
        residual = scaled - scaled_anchor
        lost = (residual != 0.0) & (np.abs(residual) < _SQUARE_FLOOR)
        values = {
            "kl_distance": _kl(scaled, scaled_anchor),
            "chi_square_distance": chi_square_distance(scaled, scaled_anchor),
        }
    unavailable: dict[str, str] = {}
    lost_reason = (
        "withheld: scaled so the base weights sum to about 1, a {weight} "
        "differs from its base weight by less than 2 ** -511, so {term} falls "
        "below float64's normal range and loses its digits (the weights span "
        "more than float64's squares can hold)"
    )
    if lost.any():
        values["chi_square_distance"] = None
        unavailable["chi_square_distance"] = lost_reason.format(
            weight="weight", term="that difference's square"
        )
    # A zero weight's KL term is its base weight, exactly: nothing is lost.
    if (lost & (scaled > 0.0)).any():
        values["kl_distance"] = None
        unavailable["kl_distance"] = lost_reason.format(
            weight="positive weight", term="the KL term's product"
        )
    for name in names:
        if values[name] is not None and not math.isfinite(values[name]):
            values[name] = None
            unavailable[name] = (
                "not finite in float64: the computation overflows even with "
                "the weights rescaled"
            )
    return values["kl_distance"], values["chi_square_distance"], unavailable


#: The Taylor coefficients of ``h(u) / u ** 2`` at ``u = 0``, where ``h(u) =
#: (1 + u) log(1 + u) - u`` is the KL term per unit of base weight at ratio
#: ``1 + u``: ``(-1) ** j / ((j + 1) (j + 2))``. 48 terms leave a truncation
#: below ``2 ** -57`` of ``h / u ** 2`` for ``|u| <= 1 / 2`` (at ``u = -1 / 2``,
#: where every term has one sign: ``2 ** -47 / 2450`` against ``0.61``).
_KL_SERIES = tuple((-1.0) ** j / ((j + 1) * (j + 2)) for j in range(48))
#: Terms with ``|w / d - 1|`` at most this take :data:`_KL_SERIES`.
_KL_SERIES_RADIUS = 0.5
#: The smallest value whose square is a normal float64, ``sqrt(2 ** -1022)``:
#: a smaller nonzero difference ``w - d`` squares into the subnormals, where
#: rounding is absolute, not relative (:func:`_distances`).
_SQUARE_FLOOR = 2.0**-511


def _kl(weights: np.ndarray, anchor: np.ndarray) -> float:
    """``sum(w log(w / d) - w + d) / sum(d)`` over records with ``d > 0``.

    The direct form, :func:`~microcosm.calibrate.raking.kl_distance`'s,
    cancels near ratio one: ``w log(w / d)`` and ``w - d`` both come to
    about ``d u`` (``u = w / d - 1``), and their difference, ``d u ** 2 /
    2``, keeps an absolute rounding error of about ``eps d``: a relative
    error near ``2 eps / u ** 2``, so a year whose weights barely moved can
    come out negative or below its person-level bound. A term with ``|u| <=
    1 / 2`` is computed instead as ``(w - d) u P(u)``, ``P`` the series
    :data:`_KL_SERIES` by Horner's rule: there ``w - d`` is exact (Sterbenz)
    and ``u = (w - d) / d`` rounds once, so the term is good to a few units
    in the last place. Other terms keep the direct form, whose relative
    error there is under about ``15 eps`` (largest near ``u = 1 / 2``), and
    are the direct form's bit for bit, except a positive ``w`` whose ratio
    ``w / d`` float64 cannot hold as a normal number: past its largest
    value, the ratio is ``inf`` and so is the direct term, though ``w log w
    - w log d`` is finite (``w = 1``, ``d = 1e-309``: about ``710.5``);
    below its smallest normal value, the ratio rounds to 0 (a ``-inf``
    term) or loses digits. Those terms are ``w (log w - log d) - w + d``,
    each logarithm of a float64 value good to an ulp. Callers check the
    inputs (finite, non-negative, aligned, a positive ``sum(d)``, no
    positive ``w`` where ``d`` is 0) and rescale them.
    """
    supported = anchor > 0.0
    w, d = weights[supported], anchor[supported]
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        quotient = w / d
        terms = special.xlogy(w, quotient) - w + d
        unheld = (w > 0.0) & ~(np.isfinite(quotient) & (quotient >= _TINY))
        if unheld.any():
            w_unheld, d_unheld = w[unheld], d[unheld]
            terms[unheld] = (
                w_unheld * (np.log(w_unheld) - np.log(d_unheld)) - w_unheld + d_unheld
            )
    residual = w - d
    with np.errstate(over="ignore"):
        ratio = residual / d
    near = np.abs(ratio) <= _KL_SERIES_RADIUS
    if near.any():
        u = ratio[near]
        series = np.full_like(u, _KL_SERIES[-1])
        for coefficient in reversed(_KL_SERIES[:-1]):
            series = series * u + coefficient
        terms[near] = residual[near] * u * series
    return float(np.sum(terms) / float(anchor.sum()))


def _effective_sample_size(values: np.ndarray) -> tuple[float | None, str | None]:
    """Kish's effective sample size of ``values``, or ``None`` and why.

    The effective sample size depends on one vector and is unchanged when it
    is scaled, so ``values`` take their own power of two
    (:func:`_sum_exponent`): their sum comes into ``[0.5, 1)``, so neither
    the squared sum nor the sum of squares overflows, and the sum of squares
    is at least the largest value's square, which stays normal. The scaling
    is exact on any weights a frame holds, so the value is
    :func:`~microcosm.calibrate.effective_sample_size`'s unscaled one, bit
    for bit. An all-zero vector has size 0, as there.
    """
    if not (values > 0.0).any():
        return effective_sample_size(values), None
    with np.errstate(under="ignore"):
        size = effective_sample_size(np.ldexp(values, _sum_exponent(values)))
    if not (math.isfinite(size) and size > 0.0):
        return None, (
            f"not finite and positive in float64 ({size!r}) even with the "
            "weights rescaled"
        )
    return size, None


@dataclass(frozen=True)
class BoundsRung:
    """Which rung of the bounds ladder gave a year's weights.

    The rungs: (1) solve unbounded; (2) keep it if every ratio lies in the
    box; (3) solve within the box; (4) solve within the wide bounds; (5) pool
    cells (:class:`CellPooling`) one step at a time, retrying (1) to (4) at
    each step; (6) otherwise the year fails.

    Attributes:
        rung: 2, 3, 4 or 5.
        bounds: ``"unbounded"``, ``"box"`` or ``"wide"``: the bounds of the
            kept solve (at rung 5, at the kept pooling step).
        lower, upper: The kept solve's ratio bounds (``0`` and ``inf`` when
            unbounded).
        box: The year's box ``(L, U)``.
        growth_range: The smallest and largest target-to-base ratio over the
            year's targeted demographic cells. Both, and the box, are 0 or
            finite normal numbers: a year whose range or box float64 cannot
            hold that way is refused before any pooling (``_growth_range``).
        pooled: The pooled cells' labels at the kept step (empty below rung
            5).
        attempts: Every solve tried, in order, with its outcome.
    """

    rung: int
    bounds: str
    lower: float
    upper: float
    box: tuple[float, float]
    growth_range: tuple[float, float]
    pooled: tuple[str, ...]
    attempts: tuple[Mapping[str, object], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "rung": self.rung,
            "bounds": self.bounds,
            "lower": self.lower,
            "upper": self.upper if math.isfinite(self.upper) else None,
            "box": list(self.box),
            "growth_range": list(self.growth_range),
            "pooled": list(self.pooled),
            "attempts": [dict(attempt) for attempt in self.attempts],
        }


@dataclass(frozen=True)
class PersonDistance:
    """A year's weight shift measured over persons, beside lower bounds on it.

    Each person carries their weight-entity record's weight, and every
    distance is a sum over persons divided by the base person total, as in
    :class:`WeightShift`. Each bound is a Lagrange-dual lower bound on the
    person-level problem (each person free to move alone), taken over every
    weight vector that meets each cell to within relative tolerance
    :attr:`bound_tolerance` (``tau``), and floored at 0. By weak duality, no
    such weights sit closer to the base than the bound, however inexactly its
    multipliers were solved for: not the exact person-level optimum, and not
    a raking year's own weights, each person carrying their household's
    weight, since a raking year's ``tau`` is its margin tolerance. So a
    raking year's distances sit at or above its bounds. An Adam year's
    ``tau`` is raking's default (1e-9); Adam's weights can miss the cells by
    more than that, so an Adam year's distances can sit below its bounds. The
    KL multipliers come from unbounded person-level raking, the chi-square
    multipliers from linear calibration (see :func:`_dual_bound`).

    Attributes:
        kl_distance, chi_square_distance: The year's weights, computed as
            :class:`WeightShift`'s are (scaled by a power of two), or
            ``None`` when float64 cannot hold them.
        kl_lower_bound, chi_square_lower_bound: The bounds, or ``None`` when
            unavailable: the year targets no cell, person-level raking fails
            (KL; proven infeasible, stopped short or failed numerically), a
            cell with a positive target
            is held only by persons with a zero base weight (chi-square;
            proven infeasible, since no weights at a finite distance meet
            it), no finite linear-calibration multiplier is found
            (chi-square; numerically unavailable), the bound is not finite
            in float64, or (KL only) a cell's target is zero, since the
            diagnostic solver behind the KL bound (unbounded person-level
            raking) requires strictly positive targets. The KL distance to
            weights meeting a zero target can be finite (a base weight of 1
            moved to 0 adds 1), so the bound is withheld, not infinite.
        bound_tolerance: ``tau``, the relative cell error the bounds allow.
        unavailable_bounds: Why each ``None`` bound is unavailable, keyed by
            its attribute name (``"kl_lower_bound"`` or
            ``"chi_square_lower_bound"``). Held as a read-only copy of the
            mapping given, so the frozen record holds no mutable state;
            :meth:`to_dict` writes it as a plain ``dict``.
        unavailable_distances: Why each ``None`` distance is withheld, keyed
            by its attribute name, held and written the same way.

    ``dataclasses.asdict`` cannot convert a ``PersonDistance``, or a
    :class:`YearProjection` holding one: it deep-copies
    :attr:`unavailable_bounds`, and a read-only mapping cannot be copied, so
    it raises ``TypeError``. Use :meth:`to_dict`. Pickling and
    ``copy.deepcopy`` of the record itself work.
    """

    kl_distance: float | None
    chi_square_distance: float | None
    kl_lower_bound: float | None
    chi_square_lower_bound: float | None
    bound_tolerance: float
    # Left out of the hash (a mappingproxy has none); equality still reads them.
    unavailable_bounds: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )
    unavailable_distances: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )

    def __post_init__(self) -> None:
        # Copies, so a caller's later change to its own dict cannot reach in.
        for name in ("unavailable_bounds", "unavailable_distances"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        # A mappingproxy cannot be pickled or deep-copied; rebuild from a dict.
        return (
            type(self),
            (
                self.kl_distance,
                self.chi_square_distance,
                self.kl_lower_bound,
                self.chi_square_lower_bound,
                self.bound_tolerance,
                dict(self.unavailable_bounds),
                dict(self.unavailable_distances),
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kl_distance": self.kl_distance,
            "chi_square_distance": self.chi_square_distance,
            "kl_lower_bound": self.kl_lower_bound,
            "chi_square_lower_bound": self.chi_square_lower_bound,
            "bound_tolerance": self.bound_tolerance,
            "unavailable_bounds": dict(self.unavailable_bounds),
            "unavailable_distances": dict(self.unavailable_distances),
        }


@dataclass(frozen=True)
class UncoveredPersons:
    """The persons a year's demographic cells leave out.

    Static aging targets only the cells the demographic projection names, so
    a person in none of them carries no target: the year's weights move them
    only through their households, and the year's fit (its
    ``demographic_fit``, largest cell error and ``skipped_cells``) covers
    only the persons in the cells. A projection that names every cell the
    frame's persons hold leaves no one out, and every value here is 0. A
    partial projection can fit its cells exactly while the persons it leaves
    out move freely; these values say how many persons that is.

    Attributes:
        persons: Persons with a positive base-year weight who fall in no
            demographic cell.
        base_count, count: The weighted count, at the base-year and at the
            year's person weights, of every person in no demographic cell
            (a person with a zero weight adds nothing), or ``None`` when
            the sum is past float64's largest value or the weights are not
            all finite and non-negative.
        base_share, share: Those counts as a share of the weighted person
            total at the same weights (:func:`_share`: the direct quotient,
            or, when a sum is past float64's largest value, each sum scaled
            by a power of two); 0 when no person has a positive weight, and
            ``None`` when the weights are not all finite and non-negative or
            the share is positive but below float64's smallest normal
            value, where it rounds to 0 or loses digits.
        unavailable: Why each ``None`` value is withheld, keyed by its
            attribute name; held and written as in :class:`PersonDistance`.
    """

    persons: int
    base_count: float | None
    base_share: float | None
    count: float | None
    share: float | None
    # Left out of the hash (a mappingproxy has none); equality still reads it.
    unavailable: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({}), hash=False
    )

    def __post_init__(self) -> None:
        # A copy, so a caller's later change to its own dict cannot reach in.
        object.__setattr__(
            self, "unavailable", MappingProxyType(dict(self.unavailable))
        )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        # A mappingproxy cannot be pickled or deep-copied; rebuild from a dict.
        return (
            type(self),
            (
                self.persons,
                self.base_count,
                self.base_share,
                self.count,
                self.share,
                dict(self.unavailable),
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "persons": self.persons,
            "base_count": self.base_count,
            "base_share": self.base_share,
            "count": self.count,
            "share": self.share,
            "unavailable": dict(self.unavailable),
        }


def _uncovered_persons(
    uncovered: np.ndarray, base_weights: np.ndarray, year_weights: np.ndarray
) -> UncoveredPersons:
    """The :class:`UncoveredPersons` of persons ``uncovered`` marks, at the
    base-year and the year's person weights."""
    values: dict[str, float | None] = {}
    unavailable: dict[str, str] = {}
    for prefix, weights in (("base_", base_weights), ("", year_weights)):
        weights = np.asarray(weights, dtype=np.float64)
        count_name, share_name = f"{prefix}count", f"{prefix}share"
        if not (np.isfinite(weights).all() and (weights >= 0.0).all()):
            reason = "the person weights are not all finite and non-negative"
            values[count_name] = values[share_name] = None
            unavailable[count_name] = unavailable[share_name] = reason
            continue
        with np.errstate(over="ignore"):
            count = float(weights[uncovered].sum())
        if math.isfinite(count):
            values[count_name] = count
        else:
            values[count_name] = None
            unavailable[count_name] = "past float64's largest value"
        # 0 when no person has a positive weight; past float64's largest
        # value, each sum is scaled by its own power of two (_share).
        share, reason = _share(weights[uncovered], weights)
        values[share_name] = share
        if reason is not None:
            unavailable[share_name] = reason
    return UncoveredPersons(
        persons=int((uncovered & (np.asarray(base_weights) > 0.0)).sum()),
        base_count=values["base_count"],
        base_share=values["base_share"],
        count=values["count"],
        share=values["share"],
        unavailable=unavailable,
    )


@dataclass(frozen=True)
class ColumnGroup:
    """The columns that share one national total's factor.

    Attributes:
        columns: The columns that make up the total's concept, such as the
            types of Social Security benefit. Their summed weighted total
            grows by the series' growth (each sign's total, when they hold
            both positive amounts and losses).
        borrowers: Columns that follow the same series without being one of
            its parts: an index borrowed from it, a lagged value or a stored
            sum of the members. Each takes the members' factor and adds
            nothing to the pooled totals. Static aging checks only that a
            borrower's values are finite; that the members' factor suits it
            is the caller's claim. A borrower's own weighted total grows by
            the series' growth times its weighted-total ratio over the
            members' (``A_b / B_b`` over ``A / B``, as for a member in
            :class:`ColumnGroupFactor`); no such ratio is defined when its
            base-year weighted total ``B_b`` is zero. A stored sum that holds
            exactly the members' sum, record by record, therefore grows by
            the series' growth. One that also holds parts no member stores
            takes a factor solved without them, so it misses that growth, up
            or down, unless its ratio happens to equal the members' (the US
            annual builder checks its ``social_security`` sum before
            calibration). A group with borrowers must have members of one
            sign, so that its factor is one scale, and, if a borrower holds
            any nonzero value, members with weighted support: a nonzero
            member value on a record whose base-year or year weight is
            positive.
    """

    columns: tuple[str, ...]
    borrowers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ColumnGroupFactor:
    """The one factor a column group's members share in one year.

    The factor is ``growth * B / A``, where ``B`` and ``A`` are the members'
    summed weighted totals under the base-year and the year's weights, so
    their summed weighted total grows from the base year by the series'
    growth. When the members' values have both signs, positive amounts and
    losses are pooled and scaled separately, as a single mixed-sign column
    is: each sign has its own ``B`` and ``A``, and each sign's total grows by
    the growth.

    A member's own total grows by the growth times its own weighted-total
    ratio over the group's (``A_m / B_m`` over ``A / B``; no such ratio is
    defined when its base-year weighted total ``B_m`` is zero): a member whose
    weighted total the reweighting raised by more than the group's grows more
    than the series, and one it raised by less grows less. In a mixed-sign
    group this holds separately for each sign in which the member has
    base-year weighted support, with that sign's totals. A member's net
    total then has no single growth ratio of this form, and none is defined
    when its base-year net total is zero.

    A sign whose values all sit on records weighted zero in both years has no
    weighted support and keeps factor 1; support in one year only raises.
    Support is read from the values and the weights, never from their
    products, which can underflow to zero although a record has support. A
    total with weighted support that float64 cannot hold as a normal number
    (it overflows, or underflows to zero or a subnormal) raises, naming the
    group and the year: this record keeps the totals beside the factor, and
    ``growth * B / A`` recomputed from a total float64 lost would divide by
    zero or lose digits.

    Attributes:
        name: The group's name.
        columns: The member columns, in the order given.
        series: The national total every member follows.
        growth: The series' value in the year over its base-year value.
        factor: The factor applied to every member: a float, or a
            :class:`~microcosm.frame.SignedScale` when the members' values
            have both signs.
        base_positive, base_negative: The members' summed weighted positive
            amounts and losses under the base-year weights, as float64 sums:
            a normal float64 number for a sign with weighted support in that
            year (otherwise the group raises), and 0 for a sign without it.
        aged_positive, aged_negative: The same under the year's weights,
            before the factor.
        borrowers: The columns that take the factor without counting toward
            the totals (:class:`ColumnGroup`).
    """

    name: str
    columns: tuple[str, ...]
    series: str
    growth: float
    factor: ScaleFactor
    base_positive: float
    base_negative: float
    aged_positive: float
    aged_negative: float
    borrowers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """A JSON-ready record of the group's factor and totals."""
        if isinstance(self.factor, SignedScale):
            factor: object = {
                "positive": self.factor.positive,
                "negative": self.factor.negative,
            }
        else:
            factor = float(self.factor)
        return {
            "name": self.name,
            "columns": list(self.columns),
            "borrowers": list(self.borrowers),
            "series": self.series,
            "growth": self.growth,
            "factor": factor,
            "base_positive": self.base_positive,
            "base_negative": self.base_negative,
            "aged_positive": self.aged_positive,
            "aged_negative": self.aged_negative,
        }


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
        bounds: Under ``ratio_bounds="ladder"``, the rung the weights came
            from; otherwise ``None``.
        person_distance: The year's :class:`PersonDistance`.
        skipped_cells: The cells the year's weights cannot move: every cell
            that no record with a positive base weight holds, under either
            method and anchor. One row per cell
            with the demographic cell columns (``None`` on a nested row),
            ``projected`` (the projection's count), ``share`` (of its
            margin's projected total that year; 0 when that total is 0),
            ``reason``, ``solver_target`` (the value the solver's own target
            for the cell asks for, or ``None`` when the solver leaves the
            cell out: raking leaves out every such cell, and Adam a cell no
            record holds; Adam targets a cell only zero-weight records hold
            at 0, or, for a demographic cell under ``anchor="projection"``,
            at its projected count, which it cannot meet when it is
            positive, because those records keep their zero weights; a
            demographic row's value is the target at pooling step 0, the
            unpooled cells, and a year the raking ladder keeps at a pooled
            step targets its pooled cells instead, to which a skipped cell
            adds a zero target), ``margin``
            (``"demographic"``, or ``"nested[i]"`` for the ``i``-th
            :class:`NestedMargin`) and ``cell`` (its label). A nested row
            also names its ``parent`` group, its ``parent_share`` of that
            group's projected count, the group's ``parent_target`` and the
            cells that carry that target (``carried_by``); those four are
            ``None`` on a demographic row. Each share is the direct
            quotient, taken without overflow when a projected total is past
            float64's largest value (two counts of ``1e308`` are half each),
            or ``None`` when it is positive but below float64's smallest
            normal value; every row's ``unavailable`` maps a withheld
            share's name (``share`` or ``parent_share``) to the reason, and
            is empty otherwise. ``share`` is float64 unless a share is
            withheld.
        zero_source_cells: The supported cells whose projection counts
            zero in both the base year and this year, under
            ``anchor="frame"``. Their growth is taken as 1, so each keeps
            the frame's base-year count (``base``; a nested cell's count
            before its parent group's scaling). One row per cell with
            ``margin``, ``cell``, ``parent`` (``None`` on a demographic row)
            and ``base``.
        uncovered: The persons in no demographic cell, whom the year's fit
            does not cover (:class:`UncoveredPersons`), under either method.
        column_groups: One :class:`ColumnGroupFactor` per column group, in
            the order given; every member's and borrower's entry in
            :attr:`factors` is its group's factor.
    """

    year: int
    weights: Weights
    factors: Mapping[str, ScaleFactor]
    demographic_fit: pd.DataFrame
    calibration: CalibrationResult
    nested_fit: tuple[pd.DataFrame, ...] = ()
    bounds: BoundsRung | None = None
    person_distance: PersonDistance | None = None
    skipped_cells: pd.DataFrame | None = None
    zero_source_cells: pd.DataFrame | None = None
    uncovered: UncoveredPersons | None = None
    column_groups: tuple[ColumnGroupFactor, ...] = ()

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
    distance_form: str | None = None,
    ratio_bounds: str | None = None,
    pooling: CellPooling | None = None,
    column_groups: Mapping[str, Sequence[str] | ColumnGroup] | None = None,
) -> StaticAgingResult:
    """Project ``frame`` from ``base_year`` to each of ``years``.

    Args:
        frame: The base-year frame. Its weight-entity weights are the starting
            point of every year's calibration.
        base_year: The year the frame's values and weights describe.
        years: Projection years; each must be in ``demographics`` and, for
            every mapped series, in ``series``. Each must be a whole number
            from 1900 to 2300, as :class:`DemographicProjection`'s years
            must: ``2025.0`` is year 2025, and ``2025.9`` is refused, never
            truncated to 2025.
        demographics: Projected person counts by cell and year. Only the
            persons in its cells are targeted; a person in none of them is
            counted in each year's :attr:`YearProjection.uncovered`, and the
            year's fit says nothing about them.
        series: Projected national totals and indices.
        column_series: ``column -> series`` for the columns that follow a
            series. Every series must be in ``series``. Unmapped columns carry
            over unchanged.
        weight_entity: The sole entity with stored weights. Its weights carry
            the demographics; all other entity weights derive from it.
        anchor: ``"frame"`` (default) targets each cell at the frame's own
            base-year weighted count times the projection's growth for that
            cell, so the base-year calibration is kept and only projected
            change is applied. An unsupported cell (one no record with a
            positive base weight holds) gets target 0 and no growth. A
            supported cell that the projection counts zero in the base year
            has no growth: it raises if the projection counts it positive in
            the year, and keeps the frame's count (growth 1) if the
            projection counts it zero then too, listed in the year's
            ``zero_source_cells``. ``"projection"`` targets the projection's
            absolute counts. Every unsupported cell, demographic or nested,
            is listed in the year's ``skipped_cells`` under either method
            and anchor.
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
            docstring). Under either method each year's
            :class:`PersonDistance` runs unbounded person-level raking for
            its KL bound's multipliers; that solve never changes the year's
            weights. The bounds cover weights within ``margin_tolerance`` of
            each cell under raking, and within raking's default (1e-9)
            under Adam.
        min_weight_ratio, margin_tolerance, max_iterations:
            ``method="raking"`` only. The lower ratio bound ``L`` (unset: 0,
            no lower bound), the largest relative cell error the weights may
            leave (unset: 1e-9) and the cap on Newton iterations (unset: 100).
        nested: Margins that refine the demographic cells; see
            :class:`NestedMargin`.
        distance_form: ``method="raking"`` only. ``"count"`` (unset) sums the
            distance over weight-entity records; ``"mean"`` sums it over
            persons, so a record moves on its members' mean cell multiplier.
        ratio_bounds: ``method="raking"`` only. ``"fixed"`` (unset) rakes
            within ``[min_weight_ratio, max_weight_ratio]``; ``"ladder"`` runs
            the bounds ladder (:class:`BoundsRung`) and needs
            ``max_weight_ratio=None`` and no ``min_weight_ratio``. The
            ladder's wide rung solves within the envelope of the box and
            :data:`LADDER_WIDE_BOUNDS` (``[1/3, 3]``), and is skipped when
            that envelope is the box.
        pooling: ``ratio_bounds="ladder"`` only. The order in which the
            ladder's last rung pools demographic cells; unset, the ladder
            fails after its wide rung. Each pooling step is built only when
            the ladder reaches it.
        column_groups: ``group name -> member columns`` or ``group name ->``
            :class:`ColumnGroup` (members and borrowers). Every member and
            borrower must be in ``column_series`` and follow the group's one
            national total; a column sits in one group only, a series has one
            group, and every mapped column on a grouped series must be a
            member or a borrower. The members share one pooled factor
            (:class:`ColumnGroupFactor`) and the borrowers take it; columns on
            ungrouped series keep their own factor.

    Returns:
        A :class:`StaticAgingResult` with one :class:`YearProjection` per year.

    Raises:
        RakingInfeasibleError: Under ``method="raking"``, only on a proof:
            with fixed bounds, when no weights within the ratio bounds meet a
            year's cells (a cell no record with a positive base weight
            holds, multipliers checked in exact arithmetic that prove the
            cells infeasible, proposed by a cell's needed average ratio or
            by a linear program's duals, or, with
            ``min_weight_ratio > 0``, a zero target on a cell such a record
            holds); under the ladder, when
            every rung fails and the last pooling step's unbounded solve or
            widest rung was proven infeasible; or when
            ``anchor="projection"`` gives a positive target to a demographic
            cell that no record with a positive base weight holds (checked
            before any pooling, which would otherwise hand that target to
            the cells pooled with it).
        RakingConvergenceError: Under ``method="raking"`` with fixed bounds,
            when the cells are not proven infeasible but the solver stopped
            before meeting them, or the weights it would return miss a cell
            when rechecked on the original matrix; under the ladder, when
            every rung fails without that proof.
        RakingError: Under ``method="raking"`` with fixed bounds, on a
            numerical failure, which proves nothing about feasibility: with
            ``distance_form="mean"``, the scaled problem does not fit in
            float64 (static aging's scales are person counts of at least 1,
            so only a base weight near float64's largest value reaches it);
            float64 rounding moves a returned weight outside its ratio
            bounds or to zero; or a cell's target is zero with
            ``min_weight_ratio`` 0, which the solver cannot meet though the
            cells are not proven infeasible. The ladder records any
            :class:`RakingError` as a failed rung instead.
        ValueError: When a requested year is not a whole number from 1900 to
            2300 (naming it), a projection-anchored :class:`NestedMargin`
            needs a frame metadata flag that is not the Boolean ``True`` (a
            string such as ``"true"`` or ``"false"``, or 1, is refused), a
            nested margin's parent groups hold persons outside its cells, or,
            under
            ``anchor="frame"``, a supported cell (demographic or nested)
            grows from a zero base-year projection count to a positive one,
            its target is not finite (a subnormal base-year projection count
            can give a growth and target past float64's largest value), or,
            though its frame count and both projection counts are positive,
            its target is 0 or below float64's smallest normal value (a
            growth that merely over- or underflows on the way to a normal
            target is taken without that rounding instead). Under the
            ladder it also raises when the cells' growth range, or the box
            around it, is past float64's largest value or below its
            smallest normal value, and when a pooled cell's targets sum past
            float64's largest value. Each names the cells and the year, and
            all but the pooled sum are raised before any pooling. Also when
            a column group fails its checks, before any calibration (for
            example no members, a repeated or unmapped column, a column in
            two groups, members on different series or on an index, a
            borrower off the group's series, two groups on one series, or
            another mapped column on a grouped series), or in a year whose
            members have both signs while the group has borrowers, have no
            weighted support (no nonzero value on a record with a positive
            base-year or year weight) while a borrower holds values, hold
            non-finite values, or have a weighted total with weighted
            support that float64 cannot hold as a normal number (it
            overflows, or underflows to zero or a subnormal). Also in a year
            whose weighted totals for a single column stay outside float64's
            normal range even after rescaling by powers of two. Each support
            and range error, for a group or a single column, names it and
            the year.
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
        "distance_form": distance_form,
        "ratio_bounds": ratio_bounds,
        "pooling": pooling,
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
        distance_form = COUNT_FORM if distance_form is None else distance_form
        if distance_form not in DISTANCE_FORMS:
            raise ValueError(
                f"distance_form must be one of {DISTANCE_FORMS}, got {distance_form!r}."
            )
        ratio_bounds = FIXED_BOUNDS if ratio_bounds is None else ratio_bounds
        if ratio_bounds not in RATIO_BOUNDS:
            raise ValueError(
                f"ratio_bounds must be one of {RATIO_BOUNDS}, got {ratio_bounds!r}."
            )
        if ratio_bounds == BOUNDS_LADDER and (
            min_weight_ratio is not None or max_weight_ratio is not None
        ):
            raise ValueError(
                "ratio_bounds='ladder' sets each year's bounds itself; pass "
                "max_weight_ratio=None and leave min_weight_ratio unset."
            )
        if pooling is not None and ratio_bounds != BOUNDS_LADDER:
            raise ValueError("pooling applies only to ratio_bounds='ladder'.")
        if pooling is not None and pooling.column not in demographics.cells:
            raise ValueError(
                f"pooling column {pooling.column!r} is not a demographic cell "
                f"column {demographics.cells}."
            )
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
    # The person-level lower bounds cover every weight vector within this
    # relative tolerance of each cell. Adam takes no margin tolerance, so its
    # years' bounds use raking's default; Adam's weights can miss the cells
    # by more, so an Adam year's distances can sit below its bounds.
    bound_tolerance = tolerance if method == RAKING else DEFAULT_MARGIN_TOLERANCE
    if set(frame.weighted_entities) != {weight_entity}:
        raise ValueError(
            f"Static aging requires {weight_entity!r} to be the sole stored "
            "weight entity; other entity weights must derive from it."
        )
    # Checked as DemographicProjection checks its years, before the integer
    # cast, which would truncate 2025.9 to 2025 and project the wrong year.
    years = tuple(
        int(year)
        for year in _whole_numbers(
            pd.Series(list(years), dtype=object),
            "requested years",
            "static_aging",
            *_YEAR_RANGE,
        )
    )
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
    groups = _checked_column_groups(column_groups, column_series, series)
    nested = tuple(nested)
    if anchor == "projection":
        for margin in nested:
            flag = margin.projection_anchor_requires
            if flag is None:
                continue
            # Only the Boolean True attests it: a string such as "false" is
            # truthy, and an int or float 1 is no attestation either.
            attested = frame.metadata.get(flag)
            if attested is not True:
                raise ValueError(
                    f"anchor='projection' would impose {margin.projection.source or 'the nested projection'}'s "
                    f"levels on the frame's split, which needs frame metadata "
                    f"{flag!r} to be the Boolean True; it is {attested!r} (the "
                    "base's marital levels are not calibrated until "
                    "microcosm#1212 is fixed). Use anchor='frame', which "
                    "applies only the projected growth."
                )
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
    # Every pooling step and every year targets these arrays themselves (see
    # _pooled_cells), so a write to one would change them all: refuse it.
    for array in (*masks, *cell_counts):
        array.setflags(write=False)
    # The persons no demographic cell holds: no target reaches them, so each
    # year's receipt reports them (YearProjection.uncovered).
    uncovered = np.ones(base_weights.size, dtype=bool)
    for mask in masks:
        uncovered &= ~mask
    base_counts = np.array([float((mask * base_weights).sum()) for mask in masks])
    # A cell is supported when a person with a positive base weight holds it:
    # weights move multiplicatively, so zero-weight records cannot carry a
    # target. Decided here, before any pooling or rescaling.
    supported = _positive_support(masks, base_weights)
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
            name=f"nested[{index}]",
        )
        for index, margin in enumerate(nested)
    ]

    base_cell_frame = base_cells[list(demographics.cells)]
    if pooling is not None:
        present = set(base_cell_frame[pooling.column].tolist())
        absent = sorted(
            {value for group in pooling.groups for value in group} - present, key=str
        )
        if absent:
            raise ValueError(
                f"pooling names {pooling.column} values the projection lacks: "
                f"{absent[:10]}."
            )
    steps = len(pooling.groups) if pooling is not None else 0
    person_counts = np.bincount(positions, minlength=n_groups).astype(np.float64)
    distance_scale = (
        np.maximum(person_counts, 1.0)
        if method == RAKING and distance_form == MEAN_FORM
        else None
    )
    household_base = np.asarray(
        frame.weights_for(weight_entity).values, dtype=np.float64
    )

    projections = []
    for year in years:
        cells = demographics.for_year(year)
        if not cells[list(demographics.cells)].equals(base_cell_frame):
            raise ValueError("Demographic cells differ between years.")
        projected = cells[COUNT].to_numpy()
        zero_source = np.zeros(projected.size, dtype=bool)
        if anchor == "frame":
            what = f"demographic cells of {demographics.source or 'the projection'}"
            zero_source = _zero_source(
                supported,
                base_projection,
                projected,
                labels,
                year=year,
                base_year=base_year,
                what=what,
            )
            target_counts = _anchored_counts(
                supported,
                base_counts,
                base_projection,
                projected,
                labels,
                year=year,
                base_year=base_year,
                what=what,
            )
        else:
            target_counts = projected
        if method == RAKING and anchor == "projection":
            stranded = [
                label
                for label, held, value in zip(
                    labels, supported, target_counts, strict=True
                )
                if not held and value > 0
            ]
            if stranded:
                raise RakingInfeasibleError(
                    f"{year}: anchor='projection' gives these cells positive "
                    "targets, but no record with a positive base weight holds "
                    "them, so raking cannot meet them, and pooling would hand "
                    "their targets to the cells pooled with them: "
                    f"{', '.join(stranded[:10])}. Pool them in the projection."
                )
        nested_years = [
            part.year_targets(year, base_counts, target_counts, method)
            for part in nested_parts
        ]
        nested_targets = [
            item for part_year in nested_years for item in part_year.targets
        ]

        def problem(
            level: int,
            year: int = year,
            target_counts: np.ndarray = target_counts,
            nested_targets: list = nested_targets,
        ) -> _YearProblem:
            # Built on demand: the ladder builds a pooling step only once the
            # step before it has failed, and drops that step first.
            return _year_problem(
                _pooled_cells(
                    base_cell_frame,
                    demographics.cells,
                    pooling,
                    level,
                    masks,
                    cell_counts,
                    labels,
                ),
                target_counts,
                base_counts,
                nested_targets,
                year=year,
                level=level,
                method=method,
                weight_entity=weight_entity,
                source=demographics.source,
            )

        skipped = _skipped_cells(
            base_cell_frame,
            cells,
            cell_counts,
            supported,
            base_counts,
            target_counts,
            method,
            labels,
            [part_year.skipped for part_year in nested_years],
        )
        zero_source_cells = _zero_source_cells(
            [
                ("demographic", label, None, base)
                for label, base, kept in zip(
                    labels, base_counts, zero_source, strict=True
                )
                if kept
            ]
            + [row for part_year in nested_years for row in part_year.zero_source]
        )
        mass_reason = (
            f"static aging: {year} population by {', '.join(demographics.cells)}"
        )
        bounds = None
        if method == RAKING and ratio_bounds == BOUNDS_LADDER:
            result, bounds, kept = _ladder(
                frame,
                problem,
                steps,
                household_base,
                year=year,
                weight_entity=weight_entity,
                mass_reason=mass_reason,
                tolerance=tolerance,
                max_iterations=iterations,
                distance_scale=distance_scale,
                distance_form=distance_form,
                growth_range=_growth_range(
                    cell_counts, base_counts, target_counts, labels, year=year
                ),
            )
        elif method == RAKING:
            kept = problem(0)
            result = _rake(
                frame,
                kept.targets,
                kept.columns,
                weight_entity=weight_entity,
                mass_reason=mass_reason,
                lower=lower,
                upper=upper,
                tolerance=tolerance,
                max_iterations=iterations,
                distance_scale=distance_scale,
                distance_form=distance_form,
            )
        else:
            kept = problem(0)
            result = calibrate(
                frame,
                TargetSet(kept.targets),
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
        fit = base_cell_frame.copy()
        fit["base"] = base_counts
        fit["target"] = target_counts
        fit["achieved"] = achieved
        nested_fit = tuple(
            part.fit(year_person_weights, part_year.values)
            for part, part_year in zip(nested_parts, nested_years, strict=True)
        )
        group_factors = tuple(
            _group_factor(
                name,
                group.columns,
                result.frame,
                frame,
                base_year,
                year,
                series,
                column_series[group.columns[0]],
                borrowers=group.borrowers,
            )
            for name, group in groups.items()
        )
        factors = _factors(
            result.frame,
            frame,
            base_year,
            year,
            series,
            column_series,
            groups=group_factors,
        )
        projections.append(
            YearProjection(
                year=year,
                weights=Weights(values=result.weights, kind=WeightKind.CALIBRATED),
                factors=factors,
                demographic_fit=fit,
                calibration=result,
                nested_fit=nested_fit,
                bounds=bounds,
                person_distance=_person_distance(
                    kept,
                    base_weights,
                    year_person_weights,
                    tolerance=bound_tolerance,
                    year=year,
                ),
                skipped_cells=skipped,
                zero_source_cells=zero_source_cells,
                uncovered=_uncovered_persons(
                    uncovered, base_weights, year_person_weights
                ),
                column_groups=group_factors,
            )
        )
        # Drop this year's kept step before the next year's ladder: it holds
        # the step's pooled person masks, which nothing recorded keeps. (The
        # year's CalibrationResult keeps the targets, and so their counts.)
        del kept, result
    return StaticAgingResult(
        base_year=base_year, weight_entity=weight_entity, years=tuple(projections)
    )


@dataclass(frozen=True)
class _PooledCells:
    """The demographic cells at one pooling step, ready to target."""

    labels: tuple[str, ...]
    members: tuple[tuple[int, ...], ...]
    counts: tuple[np.ndarray, ...]
    masks: tuple[np.ndarray, ...]
    pooled: tuple[str, ...]


def _pooled_cells(
    cells: pd.DataFrame,
    columns: Sequence[str],
    pooling: CellPooling | None,
    level: int,
    masks: Sequence[np.ndarray],
    cell_counts: Sequence[np.ndarray],
    cell_labels: Sequence[str],
) -> _PooledCells:
    """Merge the first ``level`` pooling groups, within the other columns.

    Unpooled cells keep their order and label (``cell_labels``), so step 0
    targets exactly the cells static aging always has; a pooled cell takes
    the place of its first member, and its label gives the pooled column's
    range.

    An unpooled cell keeps the caller's own count and mask arrays, which
    static aging marks read-only, so step 0 copies nothing; only a pooled
    cell gets new arrays, its members' sum and union, made read-only too.
    A step's arrays then cost two arrays per pooled cell, not two per cell.
    """
    merged: dict[object, int] = {}
    if pooling is not None:
        for index, group in enumerate(pooling.groups[:level]):
            for value in group:
                merged[value] = index
    keys: dict[tuple, list[int]] = {}
    for position, row in enumerate(cells[list(columns)].itertuples(index=False)):
        key = tuple(
            ("pooled", merged[value])
            if pooling is not None and column == pooling.column and value in merged
            else (column, value)
            for column, value in zip(columns, row, strict=True)
        )
        keys.setdefault(key, []).append(position)
    labels: list[str] = []
    pooled: list[str] = []
    for positions in keys.values():
        if len(positions) == 1:
            labels.append(cell_labels[positions[0]])
            continue
        rows = cells.iloc[list(positions)]
        parts = []
        for column in columns:
            values = rows[column].tolist()
            if len(set(values)) == 1:
                parts.append(f"{column}={values[0]}")
            else:
                parts.append(f"{column}={min(values)}..{max(values)}")
        labels.append(",".join(parts))
        pooled.append(labels[-1])
    members = tuple(tuple(positions) for positions in keys.values())
    counts: list[np.ndarray] = []
    unions: list[np.ndarray] = []
    for group in members:
        if len(group) == 1:
            counts.append(cell_counts[group[0]])
            unions.append(masks[group[0]])
            continue
        summed = np.sum([cell_counts[i] for i in group], axis=0)
        union = np.logical_or.reduce([masks[i] for i in group])
        summed.setflags(write=False)
        union.setflags(write=False)
        counts.append(summed)
        unions.append(union)
    return _PooledCells(
        labels=tuple(labels),
        members=members,
        counts=tuple(counts),
        masks=tuple(unions),
        pooled=tuple(pooled),
    )


@dataclass(frozen=True)
class _YearProblem:
    """One year's targets at one pooling step.

    ``columns`` count each weight-entity record's persons in a target's cell;
    ``person_masks`` mark the persons themselves.
    """

    targets: list[Target]
    columns: list[np.ndarray]
    person_masks: list[np.ndarray]
    pooled: tuple[str, ...]
    level: int


def _year_problem(
    cells: _PooledCells,
    target_counts: np.ndarray,
    base_counts: np.ndarray,
    nested_targets: Sequence[tuple[Target, np.ndarray, np.ndarray]],
    *,
    year: int,
    level: int,
    method: str,
    weight_entity: str,
    source: str,
) -> _YearProblem:
    targets: list[Target] = []
    columns: list[np.ndarray] = []
    person_masks: list[np.ndarray] = []
    for label, group, counts, mask in zip(
        cells.labels, cells.members, cells.counts, cells.masks, strict=True
    ):
        # Each cell's target is finite; a pooled cell's sum of them can
        # overflow, checked here so the refusal names the cell and the year.
        with np.errstate(over="ignore"):
            value = float(target_counts[list(group)].sum())
            base = float(base_counts[list(group)].sum())
        if not math.isfinite(value):
            raise ValueError(
                f"{year}: pooling step {level} pools cells into {label}, whose "
                "targets sum past float64's largest value, so the pooled cell "
                "has no target float64 can hold. Check the cells' targets."
            )
        if counts.sum() == 0:
            continue  # no record supports this cell; it cannot be targeted
        if method == RAKING and base == 0.0 and value == 0.0:
            continue  # only zero-weight records: raking keeps them at zero
        targets.append(
            Target(
                name=f"population[{label}]",
                entity=weight_entity,
                measure=_constant_measure(counts),
                value=value,
                period=year,
                source=source,
            )
        )
        columns.append(counts)
        person_masks.append(mask)
    for target, counts, mask in nested_targets:
        targets.append(target)
        columns.append(counts)
        person_masks.append(mask)
    return _YearProblem(
        targets=targets,
        columns=columns,
        person_masks=person_masks,
        pooled=cells.pooled,
        level=level,
    )


#: The :attr:`YearProjection.skipped_cells` columns only a nested row fills.
_SKIPPED_NESTED_COLUMNS = ("parent", "parent_share", "parent_target", "carried_by")
_NO_RECORD = "no record holds the cell"
_ZERO_WEIGHT_ONLY = "only zero-weight records hold the cell"


def _positive_support(
    masks: Sequence[np.ndarray], base_weights: np.ndarray
) -> np.ndarray:
    """Whether a person with a positive base weight holds each cell.

    Weights move multiplicatively from their base values, so a cell held only
    by zero-weight records cannot carry a target, whatever its record count.
    """
    positive = base_weights > 0.0
    return np.array([bool((mask & positive).any()) for mask in masks], dtype=bool)


def _zero_source(
    supported: np.ndarray,
    base_projection: np.ndarray,
    projected: np.ndarray,
    labels: Sequence[str],
    *,
    year: int,
    base_year: int,
    what: str,
) -> np.ndarray:
    """The supported cells the projection counts zero in both years.

    Under ``anchor="frame"`` a cell's growth is its projected count over its
    base-year count. From zero to a positive count that ratio is undefined:
    taking it as 1 would keep the frame's count while the projection says the
    cell grew from nothing, so the year raises, naming the cells. From zero to
    zero the projection records no change, so the cell keeps the frame's
    count (growth 1) and the caller lists it in ``zero_source_cells``.
    Unsupported cells are left out: their target is zero whatever the growth.
    """
    zero_base = base_projection <= 0.0
    undefined = np.flatnonzero(supported & zero_base & (projected > 0.0))
    if undefined.size:
        named = ", ".join(
            f"{labels[index]} (0 to {projected[index]:.6g})" for index in undefined[:10]
        )
        raise ValueError(
            f"{year}: anchor='frame' cannot grow {what} that a record with a "
            f"positive base weight holds but the projection counts zero in base "
            f"year {base_year}; growth from zero to a positive {year} count is "
            f"undefined: {named}. Pool them in the projection so each held cell "
            "has a positive base-year count."
        )
    return supported & zero_base


def _anchored_counts(
    supported: np.ndarray,
    base_counts: np.ndarray,
    base_projection: np.ndarray,
    projected: np.ndarray,
    labels: Sequence[str],
    *,
    year: int,
    base_year: int,
    what: str,
) -> np.ndarray:
    """Each cell's ``anchor="frame"`` target: its base-year weighted count
    times the projection's growth, on supported cells only.

    An unsupported cell's target is 0 and never takes a growth, which could
    be infinite (0 times an infinite growth is NaN). Run :func:`_zero_source`
    first: a cell with a zero base-year projection count takes growth 1.

    The target is ``base * (projected / base_projection)``, the direct form, on
    every cell whose growth and target are normal numbers. A supported cell
    whose three counts are positive has a positive target in exact
    arithmetic, but either step can over- or underflow though the target
    itself is a normal number: a frame count of ``1e100`` and a projection
    from ``1e200`` to ``1e-150`` is a growth of ``1e-350``, which rounds to
    0, and a target of ``1e-250``. Such a cell's target is taken again with
    no intermediate rounding (:func:`_product_quotient`).

    Raises:
        ValueError: Naming the cells and the year, when a supported cell's
            target is past float64's largest value (as when a subnormal
            base-year projection count gives a huge growth), or when a
            supported cell whose three counts are positive gets a target
            of 0 or below float64's smallest normal value, which would
            otherwise be met as a different count, or pooled away, though
            the projection gives the cell people. Both are raised before
            any pooling.
    """
    # Over- and underflow are checked below on the cells that use the result.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        growth = np.divide(
            projected,
            base_projection,
            out=np.ones_like(projected),
            where=base_projection > 0,
        )
        anchored = base_counts * growth
    positive = (
        supported & (base_counts > 0.0) & (base_projection > 0.0) & (projected > 0.0)
    )
    rounded = positive & ~(
        np.isfinite(growth)
        & (growth >= _TINY)
        & np.isfinite(anchored)
        & (anchored >= _TINY)
    )
    if rounded.any():
        anchored[rounded] = _product_quotient(
            base_counts[rounded], projected[rounded], base_projection[rounded]
        )
    undefined = np.flatnonzero(supported & ~np.isfinite(anchored))
    if undefined.size:
        named = ", ".join(
            f"{labels[index]} ({base_projection[index]:.6g} to {projected[index]:.6g})"
            for index in undefined[:10]
        )
        raise ValueError(
            f"{year}: anchor='frame' gives {what} a target (the frame's "
            f"base-year count times the growth from base year {base_year} to "
            f"{year}) that is not finite: {named}. Check the projection's "
            "base-year counts, or pool the cells so each has a base-year count "
            "the growth can divide by."
        )
    lost = np.flatnonzero(positive & ~(anchored >= _TINY))
    if lost.size:
        named = ", ".join(
            f"{labels[index]} (frame count {base_counts[index]:.6g}, projected "
            f"{base_projection[index]:.6g} to {projected[index]:.6g}, target "
            f"{anchored[index]:.6g})"
            for index in lost[:10]
        )
        raise ValueError(
            f"{year}: anchor='frame' gives {what} a target of 0 or below "
            f"float64's smallest normal value ({_TINY:.6g}), though the frame's "
            f"count and the projection's counts in {base_year} and {year} are "
            f"positive: {named}. The target is the frame's count times the "
            "projection's growth, taken without intermediate rounding, and "
            "float64 cannot hold it: a target rounded to 0 or to a subnormal "
            "value would be met as another count, or pooled away. Check the "
            "projection's counts, or pool the cells."
        )
    return np.where(supported, anchored, 0.0)


def _zero_source_cells(
    rows: Sequence[tuple[str, str, str | None, float]],
) -> pd.DataFrame:
    """:attr:`YearProjection.zero_source_cells` from ``(margin, cell, parent,
    base)`` rows."""
    return pd.DataFrame(
        {
            "margin": pd.Series([row[0] for row in rows], dtype=object),
            "cell": pd.Series([row[1] for row in rows], dtype=object),
            "parent": pd.Series([row[2] for row in rows], dtype=object),
            "base": pd.Series([float(row[3]) for row in rows], dtype=np.float64),
        }
    )


def _skipped_cells(
    cell_frame: pd.DataFrame,
    cells: pd.DataFrame,
    cell_counts: Sequence[np.ndarray],
    supported: np.ndarray,
    base_counts: np.ndarray,
    target_counts: np.ndarray,
    method: str,
    labels: Sequence[str],
    nested: Sequence[Sequence[Mapping[str, object]]] = (),
) -> pd.DataFrame:
    """The cells a year cannot target, with their population share.

    Every demographic cell that no record with a positive base weight holds
    is listed, whatever the method, with the value the solver's own target
    for it asks for (``solver_target``, by :func:`_year_problem`'s rule at
    pooling step 0) or ``None`` when the solver leaves it out. Demographic
    rows come first, then each nested margin's rows (``nested``, from
    :meth:`_NestedPart.year_targets`). The receipt is JSON written with
    ``allow_nan=False``, so the columns one kind of row leaves empty hold
    ``None``, never NaN. A share is :func:`_share`'s: the direct quotient
    on ordinary counts, taken without overflow when the margin's projected
    total is past float64's largest value, and ``None``, with the reason in
    the row's ``unavailable`` map (empty otherwise), when it is positive
    but below float64's smallest normal value; the ``share`` column is
    float64 unless a share is withheld.
    """
    projected = cells[COUNT].to_numpy(dtype=np.float64)
    rows, reasons, solver_targets = [], [], []
    for index, counts in enumerate(cell_counts):
        if supported[index]:
            continue
        held = bool(counts.sum() > 0)
        reasons.append(_ZERO_WEIGHT_ONLY if held else _NO_RECORD)
        targeted = held and not (
            method == RAKING
            and base_counts[index] == 0.0
            and target_counts[index] == 0.0
        )
        solver_targets.append(float(target_counts[index]) if targeted else None)
        rows.append(index)
    skipped = cell_frame.iloc[rows].reset_index(drop=True)
    nested_rows = [row for part in nested for row in part]
    if nested_rows:
        # A nested row has no demographic cell: its label is in ``cell``.
        skipped = pd.DataFrame(
            {
                column: pd.Series(
                    [*skipped[column].tolist(), *([None] * len(nested_rows))],
                    dtype=object,
                )
                for column in cell_frame.columns
            }
        )

    def column(demographic: list, key: str, dtype: object) -> pd.Series:
        return pd.Series(
            [*demographic, *(row[key] for row in nested_rows)], dtype=dtype
        )

    # Counts are non-negative, so a zero total holds only zero counts.
    shares, unavailable = [], []
    for index in rows:
        share, reason = _share(projected[index : index + 1], projected)
        shares.append(share)
        unavailable.append({} if reason is None else {"share": reason})
    withheld = any(share is None for share in shares) or any(
        row["share"] is None for row in nested_rows
    )
    skipped["projected"] = column(projected[rows].tolist(), "projected", np.float64)
    skipped["share"] = column(shares, "share", object if withheld else np.float64)
    skipped["reason"] = column(reasons, "reason", object)
    skipped["solver_target"] = column(solver_targets, "solver_target", object)
    skipped["margin"] = column(["demographic"] * len(rows), "margin", object)
    skipped["cell"] = column([labels[index] for index in rows], "cell", object)
    for key in _SKIPPED_NESTED_COLUMNS:
        skipped[key] = column([None] * len(rows), key, object)
    skipped["unavailable"] = column(unavailable, "unavailable", object)
    return skipped


def _growth_range(
    cell_counts: Sequence[np.ndarray],
    base_counts: np.ndarray,
    target_counts: np.ndarray,
    labels: Sequence[str],
    *,
    year: int,
) -> tuple[float, float]:
    """The year's cell growth range: target over base, over targetable cells.

    A cell counts when a record holds it and its base weighted count is
    positive. With no such cell the range is (1, 1).

    Raises:
        ValueError: Naming the cells and the year, before any pooling, when
            the range, or the ladder's box around it (``0.8`` times its
            low end, ``1.25`` times its high end), is past float64's largest
            value or rounds below its smallest normal value: a cell with a
            positive target whose growth overflows (its target over a
            subnormal base count), or, unless a zero target makes the low
            end exactly 0, whose growth rounds to 0 or loses digits (a
            target of ``1e-250`` over a base count of ``1e100``). The box
            would then be ``inf`` (which no receipt can hold), or a bound
            float64 rounded, and the rung the ladder keeps would be wrong.
    """
    held = np.array([counts.sum() > 0 for counts in cell_counts], dtype=bool)
    usable = held & (base_counts > 0.0)
    if not usable.any():
        return 1.0, 1.0
    # Over- and underflow are checked below.
    with np.errstate(over="ignore", under="ignore"):
        ratio = target_counts[usable] / base_counts[usable]
        box_low = LADDER_BOX_MULTIPLIERS[0] * ratio
        box_high = LADDER_BOX_MULTIPLIERS[1] * ratio
    low, high = float(ratio.min()), float(ratio.max())
    positive = target_counts[usable] > 0.0
    overflowed = positive & ~np.isfinite(box_high)
    rounded = positive & ~(box_low >= _TINY)
    # A zero target makes the low end exactly 0, so a rounded growth is
    # then neither end of the range, unless every positive growth rounded.
    zero_target = bool((~positive).any())
    if overflowed.any() or (rounded.any() and (not zero_target or high < _TINY)):
        cells = np.flatnonzero(usable)[overflowed | rounded]
        named = ", ".join(
            f"{labels[index]} (base-year count {base_counts[index]:.6g}, target "
            f"{target_counts[index]:.6g})"
            for index in cells[:10]
        )
        raise ValueError(
            f"{year}: the bounds ladder sets its box from each cell's growth "
            "(its target over its base-year weighted count), between "
            f"{LADDER_BOX_MULTIPLIERS[0]} times the smallest and "
            f"{LADDER_BOX_MULTIPLIERS[1]} times the largest, and these cells' "
            "growth, or the box around it, is past float64's largest value or "
            f"below its smallest normal value ({_TINY:.6g}), so the box cannot "
            f"be set: {named}. Check the cells' targets and base-year counts, "
            "or pool the cells."
        )
    return low, high


def _ladder(
    frame: Frame,
    problem: Callable[[int], _YearProblem],
    steps: int,
    base: np.ndarray,
    *,
    year: int,
    weight_entity: str,
    mass_reason: str,
    tolerance: float,
    max_iterations: int,
    distance_scale: np.ndarray | None,
    distance_form: str,
    growth_range: tuple[float, float],
) -> tuple[CalibrationResult, BoundsRung, _YearProblem]:
    """Run the bounds ladder for one year (see :class:`BoundsRung`).

    ``problem(level)`` builds a pooling step's targets. A step is built only
    once the step before it has failed: every rung failed, or its unbounded
    solve was proven infeasible (:class:`RakingInfeasibleError`), which skips
    that step's bounded rungs, since no bounds can help. Any other
    :class:`RakingError` (a solve that stopped, or a numerical failure such as
    rounding that moves a returned weight outside its bounds) proves nothing,
    so the bounded rungs are still tried. The failed step, with any solve it
    rejected, is released first, so one step's pooled arrays are alive at a
    time.

    Raises:
        RakingInfeasibleError: When every rung fails and the last pooling
            step's unbounded solve or its widest rung was proven infeasible.
            That step's cells are sums of the year's cells, so no weights
            within those bounds meet the year's cells either, and the ladder
            keeps an unbounded solve only inside the box, which the widest
            rung contains.
        RakingConvergenceError: When every rung fails without that proof:
            the cells are not proven infeasible.
    """
    low, high = growth_range
    box = (
        min(LADDER_BOX_MULTIPLIERS[0] * low, 1.0),
        max(LADDER_BOX_MULTIPLIERS[1] * high, 1.0),
    )
    wide = (min(LADDER_WIDE_BOUNDS[0], box[0]), max(LADDER_WIDE_BOUNDS[1], box[1]))
    rungs = [("unbounded", 0.0, math.inf), ("box", *box)]
    if wide != box:
        rungs.append(("wide", *wide))
    supported = base > 0.0
    widest = rungs[-1][0]
    attempts: list[dict[str, object]] = []
    # Whether the current step's unbounded solve or widest rung was proven
    # infeasible. Only this flag is kept, never the error: its traceback would
    # hold the step's pooled arrays past the step's release.
    proven = False
    for level in range(steps + 1):
        current = problem(level)
        proven = False
        for name, lower, upper in rungs:
            attempt: dict[str, object] = {
                "pooling_step": level,
                "bounds": name,
                "lower": lower,
                "upper": upper if math.isfinite(upper) else None,
            }
            try:
                result = _rake(
                    frame,
                    current.targets,
                    current.columns,
                    weight_entity=weight_entity,
                    mass_reason=mass_reason,
                    lower=lower,
                    upper=upper,
                    tolerance=tolerance,
                    max_iterations=max_iterations,
                    distance_scale=distance_scale,
                    distance_form=distance_form,
                )
            except RakingError as error:
                attempt["outcome"] = f"{type(error).__name__}: {error}"
                attempts.append(attempt)
                # Only a proof skips the bounded rungs: RakingInfeasibleError
                # is raised on a structural or linear-program proof, never on
                # a numerical failure (raking's RakingError or
                # RakingConvergenceError).
                infeasible = isinstance(error, RakingInfeasibleError)
                if infeasible and name in ("unbounded", widest):
                    proven = True
                if name == "unbounded" and infeasible:
                    break  # no bounds can help: pool the next step
                continue
            if name == "unbounded":
                # A ratio that overflows to inf, or a positive weight's that
                # rounds below float64's normal range, falls on the same side
                # of the box as the exact ratio: the box's ends are 0 or
                # normal numbers (_growth_range refuses any other).
                with np.errstate(over="ignore", under="ignore"):
                    ratio = result.weights[supported] / base[supported]
                if ratio.min() < box[0] * (1 - 1e-12) or ratio.max() > box[1] * (
                    1 + 1e-12
                ):
                    attempt["outcome"] = (
                        f"ratios {ratio.min():.6g} to {ratio.max():.6g} leave the "
                        f"box [{box[0]:.6g}, {box[1]:.6g}]"
                    )
                    attempts.append(attempt)
                    # Its targets hold this step's arrays: release them now.
                    del result
                    continue
            attempt["outcome"] = "kept"
            attempts.append(attempt)
            rung = 5 if level else {"unbounded": 2, "box": 3, "wide": 4}[name]
            return (
                result,
                BoundsRung(
                    rung=rung,
                    bounds=name,
                    lower=lower,
                    upper=upper,
                    box=box,
                    growth_range=growth_range,
                    pooled=current.pooled,
                    attempts=tuple(attempts),
                ),
                current,
            )
        # Every rung failed at this step: release it before building the next.
        del current
    shown = "; ".join(
        f"step {a['pooling_step']} {a['bounds']}: {a['outcome']}" for a in attempts
    )
    if proven:
        raise RakingInfeasibleError(
            f"{year}: every rung of the bounds ladder failed (rung 6). The last "
            "pooling step's unbounded solve or widest rung was proven "
            "infeasible, so no weights within the ladder's bounds meet the "
            f"year's cells. {shown}"
        )
    raise RakingConvergenceError(
        f"{year}: every rung of the bounds ladder failed (rung 6). The cells are "
        "not proven infeasible: neither the last pooling step's unbounded solve "
        f"nor its widest rung ({widest}) raised RakingInfeasibleError. {shown}"
    )


def _person_distance(
    problem: _YearProblem,
    base_weights: np.ndarray,
    weights: np.ndarray,
    *,
    tolerance: float,
    year: int,
) -> PersonDistance:
    """The year's distance over persons, beside the person-level bounds.

    ``tolerance`` is the relative cell error the bounds allow (see
    :func:`_dual_bound`). A bound that cannot be had is ``None``, with the
    reason in :attr:`PersonDistance.unavailable_bounds`, and a distance
    float64 cannot hold is ``None``, with the reason in
    :attr:`PersonDistance.unavailable_distances`: they are a receipt, so they
    never refuse a year that met its cells.
    """
    kl, chi, unavailable_distances = _distances(weights, base_weights)
    values = np.array([target.value for target in problem.targets], dtype=np.float64)
    if values.size == 0:
        return PersonDistance(
            kl_distance=kl,
            chi_square_distance=chi,
            kl_lower_bound=None,
            chi_square_lower_bound=None,
            bound_tolerance=tolerance,
            unavailable_bounds={
                "kl_lower_bound": "the year targets no cell",
                "chi_square_lower_bound": "the year targets no cell",
            },
            unavailable_distances=unavailable_distances,
        )
    unavailable: dict[str, str] = {}
    overflow = (
        f"{year}: the bound is not finite in float64 at its multipliers, even "
        "with the base weights and targets rescaled (or a target overflows "
        "when rescaled)"
    )
    rows = np.concatenate([np.flatnonzero(mask) for mask in problem.person_masks])
    cols = np.concatenate(
        [
            np.full(int(mask.sum()), index, dtype=np.int64)
            for index, mask in enumerate(problem.person_masks)
        ]
    )
    matrix = sparse.csr_matrix(
        (np.ones(rows.size), (rows, cols)),
        shape=(base_weights.size, len(problem.person_masks)),
    )
    kl_bound: float | None = None
    # Adam may target a cell at zero. The KL distance itself is finite there
    # (a weight of 0 adds its base weight: d = 1, w = 0 and a target of 0
    # give a KL of 1), but the bound's multipliers come from unbounded
    # person-level raking, which requires strictly positive targets.
    if not (values > 0.0).all():
        unavailable["kl_lower_bound"] = (
            "a cell's target is zero, and the diagnostic solver behind this "
            "bound (unbounded person-level raking, bounded_raking) requires "
            "strictly positive targets; the KL distance to weights that meet "
            "a zero target can still be finite, so no bound is given rather "
            "than an infinite one"
        )
    else:
        try:
            raked = bounded_raking(matrix, values, base_weights)
        except RakingError as error:
            raked = None
            unavailable["kl_lower_bound"] = f"person-level raking failed: {error}"
        # Unbounded and unscaled, raking's weights are d exp(A lambda): its
        # multipliers are the KL dual's lambda.
        if raked is not None:
            kl_bound = _dual_bound(
                matrix,
                raked.multipliers,
                values,
                base_weights,
                distance=_KL,
                tolerance=tolerance,
            )
            if kl_bound is None:
                unavailable["kl_lower_bound"] = overflow
    chi_bound: float | None = None
    # A cell with a positive target that only zero-base persons hold: any
    # weights within tau < 1 of it give one of them a positive weight, at an
    # infinite distance, so no weights at a finite distance meet the cells.
    held = matrix.T @ (base_weights > 0.0).astype(np.float64)
    unheld = np.flatnonzero((held == 0.0) & (values > 0.0))
    if unheld.size and tolerance < 1.0:
        named = ", ".join(problem.targets[index].name for index in unheld[:10])
        unavailable["chi_square_lower_bound"] = (
            f"{year}: proven infeasible: only persons with a zero base weight "
            f"hold {named}, whose target is positive, so no weights at a "
            "finite distance from the base meet the cells"
        )
    else:
        # Linear calibration: r = 1 + x' mu minimizes sum d (r - 1)^2
        # subject to X'(d r) = T, so (X' D X) mu = T - X' d; lstsq handles
        # nested redundancy. The chi-square dual's multipliers are nu = 2 mu
        # (see _dual_bound). mu is unchanged when d and T are scaled by one
        # factor, so both are scaled first, by _dual_bound's power of two:
        # each Gram entry, a sum of base weights over persons in two cells,
        # is then under 1, never infinite. On ordinary weights the scaling is
        # exact (it rounds only weights it moves into float64's subnormal
        # range), so the scaled system is the unscaled one times 2 ** E,
        # entry for entry.
        exponent = _sum_exponent(base_weights)
        with np.errstate(over="ignore", under="ignore"):
            scaled_base = np.ldexp(base_weights, exponent)
            scaled_values = np.ldexp(values, exponent)
        if not np.isfinite(scaled_values).all():
            unavailable["chi_square_lower_bound"] = overflow
        else:
            gram = (matrix.T @ matrix.multiply(scaled_base[:, None])).toarray()
            gap = scaled_values - matrix.T @ scaled_base
            candidates = _chi_square_multipliers(
                gram, gap, atol=1e-8 * np.abs(scaled_values).max()
            )
            # Every finite multiplier gives a valid bound (weak duality); one
            # that misses the normal equations gives a weaker one.
            bounds = [
                bound
                for mu in candidates
                if (
                    bound := _dual_bound(
                        matrix,
                        2.0 * mu,
                        values,
                        base_weights,
                        distance=_CHI_SQUARE,
                        tolerance=tolerance,
                    )
                )
                is not None
            ]
            if bounds:
                chi_bound = max(bounds)
            elif candidates:
                unavailable["chi_square_lower_bound"] = overflow
            else:
                unavailable["chi_square_lower_bound"] = (
                    f"{year}: numerically unavailable: no finite "
                    "linear-calibration multiplier was found in float64 (this "
                    "does not show that no weights meet the cells)"
                )
    return PersonDistance(
        kl_distance=kl,
        chi_square_distance=chi,
        kl_lower_bound=kl_bound,
        chi_square_lower_bound=chi_bound,
        bound_tolerance=tolerance,
        unavailable_bounds=unavailable,
        unavailable_distances=unavailable_distances,
    )


def _chi_square_multipliers(
    gram: np.ndarray, gap: np.ndarray, *, atol: float
) -> list[np.ndarray]:
    """Linear-calibration multipliers ``mu`` for ``gram mu = gap``.

    The plain least-squares solve truncates the singular values below
    ``eps`` times the largest, so a cell whose base total is that much
    smaller than another's can lose its multiplier: with a Gram matrix
    ``diag(1e12, 1e-6)`` and gap ``(0, 1e6)`` it returns ``(0, 0)``, not
    ``(0, 1e12)``. When the plain solve misses the normal equations
    (relative ``1e-8``, absolute ``atol``), the system is solved again with
    the Gram matrix scaled to a unit diagonal (Jacobi), which measures each
    cell against its own base total.

    Returns the plain solution alone when it meets the normal equations, as
    the bound always took it; otherwise the scaled solution alone when it
    does; otherwise every finite candidate, each of which still gives a valid
    (weaker) dual bound. A system that is not finite (never handed to
    LAPACK, which reports one on stderr), a solve that raises and a
    non-finite multiplier each yield no candidate, so the list can be empty;
    nothing here raises or warns.
    """

    def solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray | None:
        if not (np.isfinite(matrix).all() and np.isfinite(rhs).all()):
            return None
        try:
            with np.errstate(all="ignore"):
                solution, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
        except (np.linalg.LinAlgError, ValueError):
            return None
        return solution if np.isfinite(solution).all() else None

    def meets(mu: np.ndarray) -> bool:
        with np.errstate(all="ignore"):
            return bool(np.allclose(gram @ mu, gap, rtol=1e-8, atol=atol))

    plain = solve(gram, gap)
    if plain is not None and meets(plain):
        return [plain]
    diagonal = np.diag(gram).copy()
    scale = np.ones_like(diagonal)
    positive = np.isfinite(diagonal) & (diagonal > 0.0)
    scale[positive] = 1.0 / np.sqrt(diagonal[positive])
    with np.errstate(all="ignore"):
        unit = solve(gram * scale[:, None] * scale[None, :], gap * scale)
        jacobi = None if unit is None else scale * unit
    if jacobi is not None and not np.isfinite(jacobi).all():
        jacobi = None
    if jacobi is not None and meets(jacobi):
        return [jacobi]
    return [mu for mu in (plain, jacobi) if mu is not None]


#: The person-level distances :func:`_dual_bound` bounds.
_KL = "KL"
_CHI_SQUARE = "chi-square"
_EPSILON = float(np.finfo(np.float64).eps)
#: The smallest positive float64 (subnormal): the spacing of the subnormals.
_SMALLEST = math.ulp(0.0)
#: The smallest normal positive float64; below it a value loses precision.
_TINY = float(np.finfo(np.float64).tiny)


def _dual_bound(
    matrix: sparse.csr_matrix,
    multipliers: np.ndarray,
    targets: np.ndarray,
    base_weights: np.ndarray,
    *,
    distance: str,
    tolerance: float,
) -> float | None:
    """A lower bound on a person-level distance, from its Lagrange dual.

    Both distances are ``D(w) = sum_i d_i G(w_i / d_i) / sum(d)`` over
    persons: KL with ``G(r) = r log r - r + 1``
    (:func:`~microcosm.calibrate.raking.kl_distance`) and
    chi-square with ``G(r) = (r - 1) ** 2``
    (:func:`~microcosm.calibrate.chi_square_distance`).
    Their convex conjugates ``G*(s) = sup_r (s r - G(r))`` are
    ``exp(s) - 1`` (over ``r >= 0``) and ``s + s ** 2 / 4`` (over every real
    ``r``, a relaxation that admits negative weights and can only lower the
    bound). The
    Fenchel-Young inequality ``d G(w / d) >= s w - d G*(s)``, taken for each
    person ``i`` at ``s_i = a_i' nu`` (``a_i`` the person's row of cell
    indicators, ``nu`` any multipliers) and summed, gives::

        sum_i d_i G(w_i / d_i) >= nu' A' w - sum_i d_i G*(a_i' nu)

    A person with ``d_i = 0`` adds nothing to the right unless their weight
    is positive, which makes the distance infinite. Weights that meet each
    cell to relative tolerance ``tau`` have ``|A' w - t| <= tau t`` entrywise,
    so ``nu' A' w >= nu' t - tau |nu|' t``. Every such ``w`` (the exact
    optimum, and the weights a solve met the cells with) therefore has::

        D(w) sum(d) >= g(nu) = nu' t - tau |nu|' t - sum_i d_i G*(a_i' nu)

    This is weak duality: it holds at any ``nu``, so the bound survives a
    multiplier solve that stopped at its own tolerance. With ``tau = 0``,
    KL's ``g`` is ``lambda' t - sum_i d_i (exp(a_i' lambda) - 1)``, and
    chi-square's at ``nu = 2 mu`` is ``2 mu' gap - mu' G mu``, with
    ``gap = t - A' d`` and ``G = A' D A``.

    ``g`` and ``sum(d)`` are both 1-homogeneous in ``(d, t)`` jointly, so the
    bound ``g / sum(d)`` is unchanged when ``d`` and ``t`` are scaled by one
    factor. Both are first scaled by the power of two ``2 ** -E`` that brings
    ``sum(d)`` into ``[0.5, 1)`` (within a factor of two of ``1 / sum(d)``;
    :func:`_sum_exponent`, which also scales a ``sum(d)`` that overflows),
    through ``ldexp``, which is exact for every scaled value in float64's
    normal range. That keeps the sums away from overflow (a base near
    ``1e308`` with a larger target) and from the subnormals (a base of a few
    times ``2 ** -1074``), where rounding is no longer relative.
    :func:`_person_distance` scales the chi-square normal equations by the
    same power of two.

    Computing ``g`` in float64 rounds. The value returned is ``g`` less twice
    a bound on that rounding error, divided by the scaled ``sum(d)`` as both
    distances are, and floored at zero, below which neither distance goes.
    The rounding bound is the standard ``gamma_N`` times the sum of the
    terms' magnitudes (``N`` the number of terms any sum takes), plus an
    absolute part for results that fall into the subnormals, which round by
    up to half the subnormal spacing ``2 ** -1074`` whatever their size: that
    spacing times ``N``, and times each conjugate, multiplier and slope such
    an error can be multiplied by (a scaled ``d_i`` or ``t_j`` among the
    subnormals rounds the same way).

    Returns:
        The bound, or ``None`` when it is not finite in float64 even after
        the rescaling (a multiplier large enough to overflow ``exp``, say),
        or when the rescaling itself overflows: a target above about
        ``2 ** 1023`` times ``sum(d)`` has no scaled value in float64.
    """
    nu = np.asarray(multipliers, dtype=np.float64)
    positive = base_weights > 0.0
    rows = matrix[positive]
    # The scaling goes through ldexp: 2 ** -E itself overflows when sum(d) is
    # subnormal. E comes from the largest d first, so a sum(d) that
    # overflows to inf still scales.
    exponent = _sum_exponent(base_weights)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        base = np.ldexp(base_weights[positive], exponent)
        scaled = np.ldexp(np.asarray(targets, dtype=np.float64), exponent)
        # A target too large for its scaled value overflows here; the bound
        # is then unavailable, never computed from an infinite target.
        if not (np.isfinite(base).all() and np.isfinite(scaled).all()):
            return None
        s = rows @ nu
        if distance == _KL:
            conjugate, slope = np.expm1(s), np.exp(s)
        else:
            conjugate, slope = s + 0.25 * s * s, np.abs(1.0 + 0.5 * s)
        nu_abs = np.abs(nu)
        spread = float(nu_abs @ np.abs(scaled))
        value = float(nu @ scaled) - tolerance * spread - float(base @ conjugate)
        # Each term's magnitude, plus the effect of the rounding in s itself
        # (at most gamma_m times rows @ |nu|, scaled by the conjugate's slope).
        magnitude = (1.0 + tolerance) * spread + float(
            base @ (np.abs(conjugate) + slope * (rows @ nu_abs))
        )
        widest = int(np.diff(rows.indptr).max(initial=0))
        terms = rows.shape[0] + rows.shape[1] + widest + 4
        # What an error of one subnormal spacing can be multiplied by: each
        # product's own rounding (terms), an entry of s through its slope, a
        # scaled d_i through its conjugate, a scaled t_j through its multiplier.
        reach = (
            terms
            + widest * float(base @ slope)
            + float(np.abs(conjugate).sum())
            + (1.0 + tolerance) * float(nu_abs.sum())
        )
        allowance = 2.0 * (terms * _EPSILON * magnitude + _SMALLEST * reach)
        total = float(base.sum())
        bound = (value - allowance) / total if total > 0.0 else math.nan
    if not math.isfinite(bound):
        return None
    return max(0.0, bound)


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
    distance_scale: np.ndarray | None = None,
    distance_form: str = COUNT_FORM,
) -> CalibrationResult:
    """One year's bounded raking, recorded as a :class:`CalibrationResult`.

    Raking's solver takes only positive targets: its weights ``d exp(u)``
    (clipped to the bounds) stay positive. A zero target is refused before
    the solve. With ``lower > 0`` and a record with a positive base weight
    holding the cell, that is proven infeasible (the record keeps at least
    ``lower`` times its base weight, so the cell's total is positive):
    :class:`RakingInfeasibleError`. With ``lower == 0`` it is not: a weight
    of 0 lies inside the bounds, at a finite distance, and zero weights for
    the cell's records could meet it, so the refusal is a plain
    :class:`RakingError` saying the cells are not proven infeasible.
    """
    values = np.array([target.value for target in targets], dtype=np.float64)
    names = [target.name for target in targets]
    base = np.asarray(frame.weights_for(weight_entity).values, dtype=np.float64)
    zero = [index for index, value in enumerate(values) if value <= 0.0]
    if zero:
        held = [
            index
            for index in zero
            if (base[np.flatnonzero(columns[index])] > 0.0).any()
        ]
        if lower > 0.0 and held:
            raise RakingInfeasibleError(
                f"No weights with ratios in [{lower:g}, {upper:g}] meet a zero "
                "target on a cell a record with a positive base weight holds: "
                f"that record keeps at least {lower:g} times its base weight, so "
                "the cell's total is positive: "
                f"{', '.join(names[index] for index in held[:10])}."
            )
        why = (
            "With a lower ratio bound of 0 the cells are not proven infeasible: "
            "a weight of 0 lies inside the bounds, and zero weights for the "
            "records that hold them could meet them."
            if lower <= 0.0
            else "No record with a positive base weight holds them, so any "
            "weights meet them: the cells are not proven infeasible."
        )
        raise RakingError(
            "Raking keeps every weight positive, so its solver cannot meet a "
            f"zero target: {', '.join(names[index] for index in zero[:10])}. {why}"
        )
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
        distance_scale=distance_scale,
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
    # The solver's own threshold (solve.py's _PRUNE_REL_ATOL times the
    # mean base weight); past float64's largest value the base weights' sum
    # overflows (so their mean is inf and n_nonzero would read 0), and the
    # mean is taken on the weights scaled by a power of two instead.
    with np.errstate(over="ignore"):
        mean = float(np.mean(base))
    if not math.isfinite(mean):
        exponent = _sum_exponent(base)
        with np.errstate(under="ignore"):
            mean = math.ldexp(float(np.mean(np.ldexp(base, exponent))), -exponent)
    prune_atol = _PRUNE_REL_ATOL * mean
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
            "distance_form": distance_form,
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
class _NestedYear:
    """One nested margin's targets in one year.

    ``values`` holds every cell's target; ``targets`` the cells that can be
    targeted, each with its count column and person mask; ``skipped`` the
    :attr:`YearProjection.skipped_cells` rows; ``zero_source`` the
    ``(margin, cell, parent, base)`` rows of
    :attr:`YearProjection.zero_source_cells`.
    """

    values: np.ndarray
    targets: list[tuple[Target, np.ndarray, np.ndarray]]
    skipped: list[dict[str, object]]
    zero_source: list[tuple[str, str, str | None, float]]


@dataclass(frozen=True)
class _NestedPart:
    """A :class:`NestedMargin` compiled against one frame.

    ``held`` marks the cells any record holds; ``supported`` those a record
    with a positive base weight holds, the only cells that can carry a
    target. ``main_parent`` gives each demographic cell's parent group, or
    -1 for a cell no person in a parent group holds.
    """

    margin: NestedMargin
    name: str
    cells: pd.DataFrame
    labels: tuple[str, ...]
    parent_labels: tuple[str, ...]
    masks: tuple[np.ndarray, ...]
    cell_counts: tuple[np.ndarray, ...]
    base_counts: np.ndarray
    held: np.ndarray
    supported: np.ndarray
    cell_parent: np.ndarray
    main_parent: np.ndarray
    base_year: int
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
        *,
        name: str,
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
        parent_labels = tuple(
            ",".join(f"{c}={v}" for c, v in zip(within, row, strict=True))
            for row in parents.itertuples(index=False)
        )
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
        covered = np.zeros(len(person), dtype=bool)
        for mask in masks:
            covered |= mask
        uncovered = (person_parent >= 0) & ((person_main < 0) | ~covered)
        if uncovered.any():
            raise ValueError(
                f"{int(uncovered.sum())} persons in NestedMargin parent groups "
                f"{tuple(within)} fall in no demographic cell or in no nested "
                "cell. The nested targets split each parent group's whole "
                "demographic target across its nested cells, so they would push "
                "those persons' households towards zero weight. Give every such "
                "person a nested cell (for example a status the projection "
                "carries), or leave them out of the parent groups."
            )
        # Each demographic cell's parent group, from its persons: the checks
        # above put each cell in one group (or none), and every person in a
        # group in a demographic cell.
        main_parent = np.full(len(main_masks), -1, dtype=np.int64)
        in_parent = person_parent >= 0
        main_parent[person_main[in_parent]] = person_parent[in_parent]
        cell_counts = tuple(
            np.bincount(positions, weights=mask.astype(float), minlength=n_groups)
            for mask in masks
        )
        # Every year's and every pooling step's targets share these arrays.
        for array in (*masks, *cell_counts):
            array.setflags(write=False)
        return cls(
            margin=margin,
            name=name,
            cells=cells,
            labels=tuple(
                _cell_label(projection, row)
                for row in cells[list(projection.cells)].itertuples(index=False)
            ),
            parent_labels=parent_labels,
            masks=masks,
            cell_counts=cell_counts,
            base_counts=np.array(
                [float((mask * base_weights).sum()) for mask in masks]
            ),
            held=np.array([counts.sum() > 0 for counts in cell_counts], dtype=bool),
            supported=_positive_support(masks, base_weights),
            cell_parent=cell_parent,
            main_parent=main_parent,
            base_year=base_year,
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
    ) -> _NestedYear:
        """Every cell's target this year, scaled within its parent group, and
        the targets for the cells that can be targeted, each with its count
        column and person mask.

        A parent group's target is the sum of the ``main_targets`` of its
        demographic cells with a positive ``main_base``, rounded once; each
        cell's share of it is its target before scaling over the group's.

        A cell that no record with a positive base weight holds cannot carry
        a target: its count goes to the supported cells of its parent group,
        whose targets split the group's whole demographic target. Under
        either method and anchor it is listed in the year's skipped cells
        with its projected count, its share of the group's, the group's
        target, the cells that carry it and the value the solver targets it
        at (``None`` when the solver leaves it out; 0 when Adam targets a
        cell only zero-weight records hold). Under ``anchor="projection"``
        that changes the projection's split within the group, which the
        listing records.

        Raises:
            ValueError: Naming the year and the parent groups, when a group's
                target or its cells' targets before scaling sum past
                float64's largest value, or a group has a positive target but
                no supported cell with a positive projected count; and naming
                the year, the margin, the group and the cell, when a
                supported cell with a
                positive projected count (or, under ``anchor="frame"``, a
                frame count kept from zero to zero), in a group with a
                positive target, gets a target of 0 or below float64's
                smallest normal value: a subnormal group target, or a share
                of the group that makes the target itself that small. A
                share or product that merely rounds on the way to a normal
                target is taken again without that rounding; under
                ``anchor="frame"`` a cell whose count before scaling would
                round to 0 or a subnormal value is refused earlier
                (:func:`_anchored_counts`). A group target of 0 gives its
                cells zero targets, and a projected count of 0 its cell a
                zero target (unless ``anchor="frame"`` keeps the cell at the
                frame's count from zero to zero). A skipped cell's
                ``share`` and ``parent_share`` are :func:`_share`'s.
        """
        projection = self.margin.projection
        cells = projection.for_year(year)
        cell_columns = list(projection.cells)
        if not cells[cell_columns].equals(self.cells[cell_columns]):
            raise ValueError("NestedMargin cells differ between years.")
        projected = cells[COUNT].to_numpy()
        zero_source = np.zeros(projected.size, dtype=bool)
        if self.base_projection is not None:
            what = (
                f"{self.name} cells of {projection.source or 'the nested projection'}"
            )
            zero_source = _zero_source(
                self.supported,
                self.base_projection,
                projected,
                self.labels,
                year=year,
                base_year=self.base_year,
                what=what,
            )
            anchored = _anchored_counts(
                self.supported,
                self.base_counts,
                self.base_projection,
                projected,
                self.labels,
                year=year,
                base_year=self.base_year,
                what=what,
            )
        else:
            anchored = projected.astype(float)
        raw = np.where(self.supported, anchored, 0.0)
        n_parents = int(self.cell_parent.max()) + 1
        # A parent group's target is the sum of its demographic cells'
        # targets, over the cells a positive base weight holds (a positive
        # base-year count): each demographic cell falls in one group
        # (``main_parent``). Summed directly and rounded once, never through
        # each cell's target per base-year person, which can round to 0 (a
        # target of 1e-250 over a base count of 1e100) or overflow (a
        # subnormal base count) though the target itself is a normal number.
        counted = (self.main_parent >= 0) & (main_base > 0.0)
        parent_total = np.array(
            [
                _rounded_sum(main_targets[counted & (self.main_parent == group)])
                for group in range(n_parents)
            ]
        )
        # Overflow is checked below, naming the year and the parent groups.
        with np.errstate(over="ignore", invalid="ignore"):
            parent_raw = np.bincount(self.cell_parent, weights=raw, minlength=n_parents)
        # Each demographic target is finite, but a group's sum of them can
        # overflow; every share of it would then be infinite or NaN.
        overflowed = np.flatnonzero(~np.isfinite(parent_total))
        if overflowed.size:
            named = ", ".join(self.parent_labels[i] for i in overflowed[:10])
            raise ValueError(
                f"{year}: {self.name}'s parent groups {named} take their targets "
                "from their demographic cells' targets, which sum past float64's "
                "largest value, so no group target can be taken. Check the "
                "demographic targets."
            )
        # Each supported cell's raw target is finite (see _anchored_counts),
        # but a parent group's sum of them can still overflow: every share
        # would then be 0, and the group's positive target would become zero
        # targets without failing.
        overflowed = np.flatnonzero(~np.isfinite(parent_raw))
        if overflowed.size:
            named = ", ".join(self.parent_labels[i] for i in overflowed[:10])
            raise ValueError(
                f"{year}: the {self.name} cells of parent groups {named} have "
                "targets, before their scaling to the group's target, that sum "
                "past float64's largest value, so no cell's share of its "
                "group can be taken. A tiny base-year projection count gives "
                "its cell a huge, finite growth; check the projection's "
                "base-year counts, or pool the cells."
            )
        stranded = np.flatnonzero((parent_raw <= 0.0) & (parent_total > 0.0))
        if stranded.size:
            raise ValueError(
                f"{year}: a NestedMargin parent group has a positive demographic "
                "target but no supported cell with a positive projected count "
                "to split it across ("
                f"{', '.join(self.parent_labels[i] for i in stranded[:10])})."
            )
        share = np.divide(
            raw,
            parent_raw[self.cell_parent],
            out=np.zeros_like(raw),
            where=parent_raw[self.cell_parent] > 0,
        )
        group_target = parent_total[self.cell_parent]
        with np.errstate(under="ignore"):
            values = group_target * share
        # A share or product below float64's normal range rounds, though the
        # target itself can be a normal number (a group target of 1e10 and a
        # share of 1e-310, which keeps only a few digits): such a target is
        # taken again without intermediate rounding, and kept where it is
        # a normal number. The check below refuses what is still not.
        rounded = (
            (raw > 0.0) & (group_target > 0.0) & ~((share >= _TINY) & (values >= _TINY))
        )
        if rounded.any():
            retaken = _product_quotient(
                group_target[rounded],
                raw[rounded],
                parent_raw[self.cell_parent][rounded],
            )
            values[rounded] = np.where(retaken >= _TINY, retaken, values[rounded])
        # A supported cell with a positive count, in a group with a positive
        # target, has a positive target in exact arithmetic, but in float64 it
        # can round to 0 or to a subnormal value: when the group's target is
        # itself tiny (subnormal, say), when the cell's share of the group
        # underflows (a count of 1e-322 against a group's 3e4 is a share of
        # 0), or when the group target times a normal share does. (Under
        # anchor="frame" a count before scaling, ``raw``, that would round to
        # 0 or a subnormal value from positive counts, as 1e-322 over 500
        # does, is refused earlier, in _anchored_counts.) So positivity is
        # read from the projected count, never from the share or ``raw``;
        # ``raw > 0`` adds the cells anchor="frame" keeps at the frame's count
        # from zero to zero. Without this check
        # Adam targets such a cell at 0 or at the subnormal value, silently.
        # Raking refuses a target of exactly 0 as a zero target, and cannot
        # meet a subnormal one (the subnormal cases tested ran to its
        # iteration cap and raised RakingConvergenceError); neither names
        # the rounding. A group whose target is 0, or a cell the projection
        # counts 0 (CBO's widowed 15 to 24, say), gives a zero target and is
        # not refused.
        positive = self.supported & ((projected > 0.0) | (raw > 0.0))
        lost = np.flatnonzero(positive & (group_target > 0.0) & ~(values >= _TINY))
        if lost.size:
            named = "; ".join(
                f"{self.labels[i]} in parent group "
                f"{self.parent_labels[self.cell_parent[i]]} (projected count "
                f"{projected[i]:.6g}, count before scaling {raw[i]:.6g}, group "
                f"target {group_target[i]:.6g}, share {share[i]:.6g}, target "
                f"{values[i]:.6g})"
                for i in lost[:10]
            )
            raise ValueError(
                f"{year}: {self.name} cells with a positive count in a parent "
                "group with a positive target get targets of 0 or below "
                f"float64's smallest normal value ({_TINY:.6g}): {named}. Each "
                "cell's target is its group's target times its share of the "
                "group's counts (under anchor='frame', each count is the "
                "frame's base-year count times the projection's growth), and a "
                "tiny group target, count or growth rounds it away. Check the "
                "projection's counts for the group, or pool the cells."
            )
        result = []
        emitted = np.zeros(len(self.labels), dtype=bool)
        for index, (label, counts) in enumerate(
            zip(self.labels, self.cell_counts, strict=True)
        ):
            # Which cells reach the solver is unchanged: Adam still gets a
            # zero target on a cell only zero-weight records hold.
            if not self.held[index]:
                continue
            if (
                method == RAKING
                and self.base_counts[index] == 0.0
                and values[index] == 0.0
            ):
                continue
            emitted[index] = True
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
                    self.masks[index],
                )
            )
        # List every unsupported cell, whatever the method and anchor: Adam
        # still targets a zero-weight-only cell, at zero, so its
        # solver_target says so.
        # A sum past float64's largest value is taken again, scaled, by
        # _share, which also withholds a share below its normal range.
        with np.errstate(over="ignore"):
            group_projected = np.bincount(
                self.cell_parent, weights=projected, minlength=n_parents
            )
        skipped = []
        for index in np.flatnonzero(~self.supported):
            parent = int(self.cell_parent[index])
            carriers = np.flatnonzero((self.cell_parent == parent) & (raw > 0.0))
            count = float(projected[index])
            part = projected[index : index + 1]
            # Counts are non-negative, so a zero total holds a zero count.
            share, share_reason = _share(part, projected)
            parent_share, parent_reason = _share(
                part,
                projected[self.cell_parent == parent],
                float(group_projected[parent]),
            )
            unavailable = {}
            if share_reason is not None:
                unavailable["share"] = share_reason
            if parent_reason is not None:
                unavailable["parent_share"] = parent_reason
            skipped.append(
                {
                    "projected": count,
                    "share": share,
                    "reason": _ZERO_WEIGHT_ONLY if self.held[index] else _NO_RECORD,
                    "solver_target": (float(values[index]) if emitted[index] else None),
                    "margin": self.name,
                    "cell": self.labels[index],
                    "parent": self.parent_labels[parent],
                    "parent_share": parent_share,
                    "parent_target": float(parent_total[parent]),
                    "carried_by": [self.labels[i] for i in carriers],
                    "unavailable": unavailable,
                }
            )
        return _NestedYear(
            values=values,
            targets=result,
            skipped=skipped,
            zero_source=[
                (
                    self.name,
                    self.labels[index],
                    self.parent_labels[int(self.cell_parent[index])],
                    float(self.base_counts[index]),
                )
                for index in np.flatnonzero(zero_source)
            ],
        )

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


def _checked_column_groups(
    column_groups: Mapping[str, Sequence[str] | ColumnGroup] | None,
    column_series: Mapping[str, str],
    series: SeriesProjection,
) -> dict[str, ColumnGroup]:
    """``column_groups`` checked against the column map and the series.

    A series has one group, and every mapped column on a grouped series is
    one of its members or borrowers: a series' columns never mix the group's
    factor with factors of their own.
    """
    groups: dict[str, ColumnGroup] = {}
    owner: dict[str, str] = {}
    grouped: dict[str, str] = {}
    for name, spec in (column_groups or {}).items():
        if not isinstance(name, str) or not name:
            raise ValueError("A column group needs a non-empty string name.")
        if isinstance(spec, ColumnGroup):
            members, borrowers = spec.columns, spec.borrowers
        else:
            members, borrowers = spec, ()
        for role, columns in (("member columns", members), ("borrowers", borrowers)):
            if isinstance(columns, str):
                raise ValueError(
                    f"Column group {name!r} must list its {role}, not a single string."
                )
        members, borrowers = tuple(members), tuple(borrowers)
        if not members:
            raise ValueError(f"Column group {name!r} has no member columns.")
        listed = members + borrowers
        if len(set(listed)) != len(listed):
            raise ValueError(f"Column group {name!r} lists a column twice.")
        unmapped = [column for column in listed if column not in column_series]
        if unmapped:
            raise ValueError(
                f"Column group {name!r} names columns without a mapped series: "
                f"{unmapped}."
            )
        for column in listed:
            if column in owner:
                raise ValueError(
                    f"Column {column!r} is in column groups {owner[column]!r} "
                    f"and {name!r}; a column may sit in one group only."
                )
            owner[column] = name
        followed = sorted({column_series[column] for column in members})
        if len(followed) != 1:
            raise ValueError(
                f"Column group {name!r} pools columns that follow different "
                f"series {followed}; its members must follow one national total."
            )
        (total,) = followed
        if total not in series.totals:
            raise ValueError(
                f"Column group {name!r} follows index {total!r}; a group "
                "pools columns that follow one national total."
            )
        astray = [column for column in borrowers if column_series[column] != total]
        if astray:
            raise ValueError(
                f"Column group {name!r} borrowers {astray} do not follow its "
                f"series {total!r}; a borrower takes the factor of the series "
                "it follows."
            )
        if total in grouped:
            raise ValueError(
                f"Column groups {grouped[total]!r} and {name!r} both follow "
                f"{total!r}; a series has one group."
            )
        grouped[total] = name
        groups[name] = ColumnGroup(columns=members, borrowers=borrowers)
    for total, name in grouped.items():
        loose = sorted(
            column
            for column, followed in column_series.items()
            if followed == total and column not in owner
        )
        if loose:
            raise ValueError(
                f"Columns {loose} follow {total!r}, which column group {name!r} "
                "factors; list each as a member or a borrower."
            )
    return groups


def _factors(
    aged: Frame,
    base: Frame,
    base_year: int,
    year: int,
    series: SeriesProjection,
    column_series: Mapping[str, str],
    *,
    groups: Sequence[ColumnGroupFactor] = (),
) -> dict[str, ScaleFactor]:
    """Each mapped column's factor; a member or borrower of one of ``groups``
    takes its group's pooled factor."""
    pooled = {
        column: group.factor
        for group in groups
        for column in (*group.columns, *group.borrowers)
    }
    factors: dict[str, ScaleFactor] = {}
    for column, name in column_series.items():
        if column in pooled:
            factors[column] = pooled[column]
            continue
        entity = base.column_entity(column)
        values = base.table(entity)[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Column {column!r} contains non-finite values.")
        growth = _series_growth(series, name, base_year, year)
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
                        year=year,
                    ),
                    negative=_component_factor(
                        values[negative],
                        base_weights[negative],
                        aged_weights[negative],
                        growth,
                        column,
                        year=year,
                    ),
                )
            else:
                factors[column] = _component_factor(
                    values, base_weights, aged_weights, growth, column, year=year
                )
        else:
            factors[column] = growth
    return factors


def _series_growth(
    series: SeriesProjection, name: str, base_year: int, year: int
) -> float:
    base_value = series.value(name, base_year)
    projected_value = series.value(name, year)
    if base_value == 0.0:
        raise ValueError(f"Series {name!r} has a zero base-year value.")
    growth = projected_value / base_value
    if not np.isfinite(growth) or growth <= 0.0:
        raise ValueError(f"Series {name!r} must have finite positive growth.")
    return growth


def _group_factor(
    group: str,
    members: tuple[str, ...],
    aged: Frame,
    base: Frame,
    base_year: int,
    year: int,
    series: SeriesProjection,
    name: str,
    *,
    borrowers: tuple[str, ...] = (),
) -> ColumnGroupFactor:
    """The pooled factor of one column group: every member's values and
    weights are concatenated, so each sign's totals are the members' sums.
    Borrowers take the factor and add nothing to the totals.

    Whether the members can lend a factor is read from their values and
    weights, never from the weighted totals, which can be zero although a
    record holds a value (it sits on a zero weight) or underflow to zero
    although the members have support. A total with weighted support that
    is not a normal float64 number raises, naming the group and the year,
    since the record keeps the totals beside the factor."""
    for column in borrowers:
        borrowed = base.table(base.column_entity(column))[column].to_numpy(dtype=float)
        if not np.isfinite(borrowed).all():
            raise ValueError(f"Column {column!r} contains non-finite values.")
    values, base_weights, aged_weights = [], [], []
    for column in members:
        entity = base.column_entity(column)
        column_values = base.table(entity)[column].to_numpy(dtype=float)
        if not np.isfinite(column_values).all():
            raise ValueError(f"Column {column!r} contains non-finite values.")
        values.append(column_values)
        base_weights.append(base.resolve_weights(entity).values)
        aged_weights.append(aged.resolve_weights(entity).values)
    pooled = np.concatenate(values)
    base_w = np.concatenate(base_weights)
    aged_w = np.concatenate(aged_weights)
    growth = _series_growth(series, name, base_year, year)
    label = f"Column group {group!r}"
    positive, negative = pooled > 0, pooled < 0
    totals = {
        "base_positive": float((base_w[positive] * pooled[positive]).sum()),
        "base_negative": float((base_w[negative] * pooled[negative]).sum()),
        "aged_positive": float((aged_w[positive] * pooled[positive]).sum()),
        "aged_negative": float((aged_w[negative] * pooled[negative]).sum()),
    }
    overflowed = sorted(key for key, total in totals.items() if not np.isfinite(total))
    if overflowed:
        raise ValueError(
            f"{label}'s weighted totals {overflowed} overflow float64 in {year}, "
            "so its receipt cannot record them."
        )
    # Underflow likewise: a total with weighted support (a value of its sign on
    # a record with a positive weight in its year) that float64 holds only as
    # zero or a subnormal has lost digits, and ``growth * B / A`` recomputed
    # from the receipt would divide by zero or lose them. A total without
    # support sums products that are exactly 0, so 0 is its true value.
    supports = {
        "base_positive": positive & (base_w > 0),
        "base_negative": negative & (base_w > 0),
        "aged_positive": positive & (aged_w > 0),
        "aged_negative": negative & (aged_w > 0),
    }
    underflowed = sorted(
        key
        for key, total in totals.items()
        if supports[key].any() and not _is_normal(total)
    )
    if underflowed:
        raise ValueError(
            f"{label}'s weighted totals {underflowed} underflow float64 in "
            f"{year}: each has weighted support, but float64 holds it only as "
            "zero or a subnormal number, so its receipt cannot record it beside "
            "the factor."
        )
    # A member value supports the group when its record has a positive weight
    # in the base year or the year. Read from the values and weights, not from
    # the totals: a value on a zero weight adds 0 to them, and a supported
    # product can underflow to 0.
    supported = (pooled != 0) & ((base_w > 0) | (aged_w > 0))
    if borrowers and not supported.any():
        held = [
            column
            for column in borrowers
            if base.table(base.column_entity(column))[column]
            .to_numpy(dtype=float)
            .any()
        ]
        if held:
            raise ValueError(
                f"{label} has no weighted support in {year}: no member holds a "
                "nonzero value on a record with a positive base-year or year "
                f"weight, so it has no factor to lend, but its borrowers {held} "
                "hold values."
            )
    # Raw amounts suffice here: any member value of each sign refuses
    # borrowers, so this check can refuse a group a weighted check would pass,
    # never lend a factor one would refuse.
    if borrowers and positive.any() and negative.any():
        raise ValueError(
            f"{label}'s members have both signs in {year}, so its factor has two "
            f"scales; a borrower takes one factor, so borrowers {list(borrowers)} "
            "need members of one sign."
        )
    factor: ScaleFactor
    if not positive.any() and not negative.any():
        factor = 1.0
    elif positive.any() and negative.any():
        factor = SignedScale(
            positive=_component_factor(
                pooled[positive],
                base_w[positive],
                aged_w[positive],
                growth,
                group,
                label=label,
                year=year,
            ),
            negative=_component_factor(
                pooled[negative],
                base_w[negative],
                aged_w[negative],
                growth,
                group,
                label=label,
                year=year,
            ),
        )
    else:
        factor = _component_factor(
            pooled, base_w, aged_w, growth, group, label=label, year=year
        )
    # Each sign's factor must carry its members, as they will hold them, to
    # g times the sign's base total (r2 of microcosm#1965 found a quotient
    # rounded into float64's subnormals missing it by half, and a correct
    # factor that scaled every member amount to zero).
    for sign, held in (("positive", positive), ("negative", negative)):
        base_total, aged_total = totals[f"base_{sign}"], totals[f"aged_{sign}"]
        if base_total == 0.0 and aged_total == 0.0:
            continue
        _check_group_scale(
            label,
            year,
            sign,
            pooled[held],
            aged_w[held],
            getattr(factor, sign) if isinstance(factor, SignedScale) else factor,
            growth,
            base_total,
            aged_total,
        )
    return ColumnGroupFactor(
        name=group,
        columns=members,
        series=name,
        growth=growth,
        factor=factor,
        **totals,
        borrowers=tuple(borrowers),
    )


#: How far a group's ``f A``, and its projected weighted total (the members'
#: scaled amounts summed under the year's weights), may each lie from ``g B``,
#: relatively and in exact arithmetic. Float64's rounding of the quotient, the
#: scaled amounts and their sums stays below ``1e-13`` even over millions of
#: records [I]; amounts or quotients rounded into the subnormals or to zero
#: miss by far more (by half or all of ``g B`` on the inputs of r2 of
#: microcosm#1965).
_GROUP_SCALE_TOLERANCE = Fraction(1, 10**9)


def _check_group_scale(
    label: str,
    year: int,
    sign: str,
    values: np.ndarray,
    aged_weights: np.ndarray,
    factor: float,
    growth: float,
    base_total: float,
    aged_total: float,
) -> None:
    """Refuse a group factor that does not carry one sign to ``g B``.

    Two checks, both against ``g B`` in exact arithmetic and both within
    :data:`_GROUP_SCALE_TOLERANCE` of it. The factor's product with the
    year's total ``A`` must lie there: a quotient rounded into float64's
    subnormal range (growth ``5e-324``) or computed from a ``g B`` that
    rounds there misses by far more. Then the members' amounts scaled by the
    factor, as :func:`~microcosm.frame.apply_scale` scales them (in float64,
    whatever the column's dtype), summed under the year's weights, must lie
    there too: an amount of ``2 ** -1022`` scaled by ``2 ** -53`` rounds to
    0, so a correct factor can still leave the group without its total.
    Either failure raises, naming the group, the sign and the year. The
    group is refused, not given a rescaled quotient: on each of the three
    inputs of r2 of microcosm#1965 the true factor ``g B / A``
    (``3.3e-324`` for growth ``5e-324``), the scaled amounts or ``g B``
    itself falls below float64's normal range, so no float64 factor carries
    the members to ``g B``.
    """
    target = Fraction(growth) * Fraction(base_total)
    largest = Fraction(float(np.finfo(np.float64).max))
    shown = f"{float(target)!r}" if abs(target) <= largest else "beyond float64"
    miss = abs(Fraction(factor) * Fraction(aged_total) - target)
    if miss > abs(target) * _GROUP_SCALE_TOLERANCE:
        raise ValueError(
            f"{label}'s {sign} factor {factor!r} in {year} misses by a relative "
            f"{float(miss / abs(target)):.3g}: times its weighted total "
            f"{aged_total!r} it should give the growth {growth!r} times its "
            f"base-year total {base_total!r} ({shown}), but float64 rounds g B "
            "or the quotient g B / A below its normal range."
        )
    try:
        scaled = apply_scale(values, factor)
    except ValueError as error:
        raise ValueError(
            f"{label}'s {sign} members, scaled by its factor {factor!r} in "
            f"{year}, leave float64's range: {error}"
        ) from error
    with np.errstate(over="ignore"):
        projected = float((aged_weights * scaled).sum())
    if not (
        math.isfinite(projected)
        and abs(Fraction(projected) - target) <= abs(target) * _GROUP_SCALE_TOLERANCE
    ):
        raise ValueError(
            f"{label}'s {sign} members, scaled by its factor {factor!r}, total "
            f"{projected!r} under the {year} weights, not the growth times "
            f"their base-year total ({shown}): float64 rounds the scaled amounts "
            "(into its subnormal range or to zero, or past its largest value), "
            f"so one factor cannot age the group in {year}."
        )


#: The smallest positive normal float64, 2**-1022. A weighted total below it
#: has lost digits to underflow, or is zero, so no factor is read from it.
_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)


def _is_normal(total: float) -> bool:
    """Whether ``total`` is a finite float64 of normal magnitude."""
    return bool(np.isfinite(total)) and abs(total) >= _SMALLEST_NORMAL


def _component_factor(
    values: np.ndarray,
    base_weights: np.ndarray,
    aged_weights: np.ndarray,
    growth: float,
    column: str,
    *,
    label: str | None = None,
    year: int | None = None,
) -> float:
    """Scale one sign's gross total without creating or removing support.

    ``values`` hold one sign, and possibly zeros. The factor is
    ``growth * base_total / aged_total``, the two weighted totals under the
    base-year and the year's weights.

    When both totals are finite normal floats (magnitude at least
    ``2**-1022``), the factor is that expression on those totals and nothing
    below runs, so these inputs, every ordinary one among them, get the plain
    quotient to the bit. It is evaluated as ``(growth * base_total) /
    aged_total``, as it always was, so ``growth * base_total`` overflows when
    ``growth`` is above 1 and the base total lies within a factor ``growth``
    of float64's largest value, and the factor then raises. Otherwise a total
    is zero, subnormal or infinite, and the totals no longer say whether the
    values have weighted support. A year has weighted support when a record
    holds a nonzero value and a positive weight in that year, read from the
    values and the weights themselves. Without support in either year the
    factor is 1; with support in one year only no positive factor exists,
    and it raises. With support in both, the supported records' weights are
    shifted by one power of two and their values by another
    (:func:`_shifted_totals`), which changes the totals' ratio only by the
    rounding of weights and values shifted into float64's subnormal range,
    and the factor is ``growth`` times the shifted totals' ratio. If a
    shifted total is still not a normal float, it raises; that check also
    bounds the subnormal rounding. Every error names ``label`` (or
    ``column``) and ``year``.
    """
    what = label if label is not None else f"Column {column!r}"
    when = "" if year is None else f" in {year}"
    base_total = float((base_weights * values).sum())
    aged_total = float((aged_weights * values).sum())
    if _is_normal(base_total) and _is_normal(aged_total):
        factor = growth * base_total / aged_total
    else:
        if (
            not np.isfinite(values).all()
            or not np.isfinite(base_weights).all()
            or not np.isfinite(aged_weights).all()
            or (base_weights < 0).any()
            or (aged_weights < 0).any()
        ):
            raise ValueError(
                f"{what} needs finite values and finite non-negative weights{when}."
            )
        held = values != 0
        base_support = held & (base_weights > 0)
        aged_support = held & (aged_weights > 0)
        if not base_support.any() and not aged_support.any():
            return 1.0
        if not base_support.any() or not aged_support.any():
            raise ValueError(
                f"{what} cannot preserve gross growth with a positive "
                f"factor because a component has zero weighted support{when}."
            )
        supported = base_support | aged_support
        base_shifted, aged_shifted = _shifted_totals(
            values[supported], base_weights[supported], aged_weights[supported]
        )
        if not (_is_normal(base_shifted) and _is_normal(aged_shifted)):
            raise ValueError(
                f"{what}'s weighted totals{when} are not normal float64 values, "
                "even with its weights and values rescaled by powers of two."
            )
        factor = growth * (base_shifted / aged_shifted)
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"{what} has no finite positive aging factor{when}.")
    return factor


def _shifted_totals(
    values: np.ndarray, base_weights: np.ndarray, aged_weights: np.ndarray
) -> tuple[float, float]:
    """The base-year and year weighted totals of ``values``, both times one
    power of two.

    The weights of both years are shifted together so the largest lies in
    ``[0.5, 1)``, and the values so the largest magnitude does. Multiplying
    by a power of two is exact while the result stays a normal float64. A
    weight or value smaller than its peak by a factor of about ``2**1022``
    or more is shifted into the subnormal range and rounds, by at most
    ``2**-1075``. Each shifted product is otherwise the true product times
    one power of two shared by every record and both years, rounded once.
    Every shifted weight and value is below 1 in magnitude, so these
    roundings (the weight's, the value's and a subnormal product's) move a
    record's shifted product by at most about ``3 * 2**-1075``. The caller
    refuses a shifted total below ``2**-1022``, so on the totals it keeps
    they come to at most about ``3 * n * 2**-53`` of each total for ``n``
    records, and the two totals' ratio is the true weighted totals' ratio
    up to that and the sums' own rounding.

    Every shifted product is below 1 in magnitude, so neither sum
    overflows; a shifted product leaves the normal range only when it is
    smaller than the largest weight times the largest value by a factor of
    about ``2**1022``. When the largest weight and the largest value sit on
    different records, every product can be that small although a larger
    shift would bring the totals into range, and the caller then raises
    although a factor exists: values ``[1e-310, 1]`` on weights
    ``[1, 1e-310]``, then ``[2, 2e-310]``, have true totals ``2e-310`` and
    ``4e-310``, but shifted base-year products of about ``1.25e-311``.
    Callers pass records with a nonzero value and a positive weight in one
    of the years, so both peaks are positive.
    """
    weight_peak = max(float(base_weights.max()), float(aged_weights.max()))
    value_peak = float(np.abs(values).max())
    weight_shift = -int(np.frexp(weight_peak)[1])
    value_shift = -int(np.frexp(value_peak)[1])
    shifted = np.ldexp(values, value_shift)
    base = float((np.ldexp(base_weights, weight_shift) * shifted).sum())
    aged = float((np.ldexp(aged_weights, weight_shift) * shifted).sum())
    return base, aged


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


def _file_name(path: object, label: str | None) -> str:
    """The file name a reader's ``source`` gives: ``label``, or the path's.

    A reader given an open binary buffer (the bytes a caller checked against
    a pinned digest, say) has no path to name, so it needs ``label``.
    """
    if label is not None:
        return label
    if isinstance(path, (str, os.PathLike)):
        return Path(path).name
    raise ValueError(
        "A population file read from a buffer needs label=, the file name its "
        "projection's source names."
    )


def ssa_population_projection(
    path: str | Path | IO[bytes],
    *,
    age_top: int = 85,
    age_bands: Mapping[int, int] | None = None,
    sex_column: str = "is_female",
    age_column: str = "age",
    label: str | None = None,
) -> DemographicProjection:
    """Read SSA's single-year-of-age population projection into cells.

    The file is the Trustees Report population table (``SSPopJul_TR<year>.csv``)
    with ``Year``, ``Age``, ``M Tot`` and ``F Tot`` columns. Pool ages at or
    above ``age_top`` into one cell. ``age_bands`` maps a lower age to an
    inclusive upper age; pool each range into its lower age code. For CPS
    ASEC coding, pass ``age_bands={80: 84}`` alongside ``age_top=85``.
    Bands must not overlap each other or the open-ended top-coded cell.
    Years and ages (:func:`_checked_ssa_keys`) and the ``M Tot`` and ``F Tot``
    counts (:func:`_checked_ssa_counts`) are checked on every row before any
    cells are summed.

    ``path`` may be an open binary buffer of the file's bytes, so a caller
    can parse the very bytes it checked against a pinned digest; ``label``
    then gives the file name the projection's ``source`` names (by default,
    the path's name).
    """
    name = _file_name(path, label)
    bands = _checked_age_bands(age_bands, age_top)
    table = pd.read_csv(path, dtype=_SSA_KEY_DTYPES)
    required = {"Year", "Age", "M Tot", "F Tot"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"SSA population file is missing columns {missing}.")
    years, ages = _checked_ssa_keys(table)
    totals = _checked_ssa_counts(table, ("M Tot", "F Tot"), years, ages)
    _check_within_file_ages(
        age_top, int(ages.max()), "age_top", "the SSA population file"
    )
    age = _pooled_ages(ages, bands, age_top)
    long = pd.concat(
        [
            pd.DataFrame(
                {
                    YEAR: years,
                    age_column: age,
                    sex_column: female,
                    COUNT: totals[column],
                }
            )
            for column, female in (("M Tot", False), ("F Tot", True))
        ]
    )
    counts = long.groupby([YEAR, age_column, sex_column], as_index=False)[COUNT].sum()
    return DemographicProjection(
        counts=counts,
        cells=(age_column, sex_column),
        source=f"SSA Trustees Report population projection ({name})",
    )


def _checked_age_bands(
    age_bands: Mapping[int, int] | None, age_top: int
) -> list[tuple[int, int]]:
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
    return bands


def _pooled_ages(
    age: pd.Series, bands: Sequence[tuple[int, int]], age_top: int
) -> pd.Series:
    age = age.clip(upper=age_top)
    for lower, upper in bands:
        age = age.mask(age.between(lower, upper), lower)
    return age


def _check_within_file_ages(highest: int, file_top: int, what: str, name: str) -> None:
    """Refuse an age cut above the file's top age, which is open-ended.

    Above it, the file's top cell would pool persons the frame keeps apart,
    and the older ones would fall in no cell.
    """
    if highest > file_top:
        raise ValueError(
            f"{what} {highest} is above the top age {file_top} of {name}, whose "
            "top age holds everyone that age and over."
        )


def _whole_numbers(
    values: pd.Series, what: str, name: str, lowest: int, highest: int
) -> pd.Series:
    """``values`` as int64, refused unless each is a whole number in range.

    Every check runs on the parsed floats, before the integer cast: the cast
    would truncate a fractional value (40.5 into 40) and wrap one too large
    for int64 into a plausible number, and either would move persons into
    another cell without failing. ``what`` and ``name`` name the values and
    their source in the error.
    """
    numbers = pd.to_numeric(values, errors="coerce").astype(np.float64)
    labels = values.astype(str)
    not_whole = ~np.isfinite(numbers) | (numbers != np.floor(numbers))
    if not_whole.any():
        bad = sorted(set(labels[not_whole]))[:10]
        raise ValueError(f"{name} has non-integer {what} {bad}.")
    outside = (numbers < lowest) | (numbers > highest)
    if outside.any():
        bad = sorted(set(labels[outside]))[:10]
        raise ValueError(f"{name} has {what} outside {lowest} to {highest} {bad}.")
    return numbers.astype(np.int64)


#: The SSA readers read ``Year`` and ``Age`` as text, so each label is checked
#: as written (:func:`_checked_ssa_keys`), never only as the float it parses to.
_SSA_KEY_DTYPES = {"Year": str, "Age": str}


def _checked_ssa_keys(table: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The SSA population file's ``Year`` and ``Age`` columns as int64.

    Every row is checked before a reader sums rows into cells, since a bad row
    would change a cell's count without failing: years must be whole numbers
    from 1900 to 2300 and ages whole numbers from 0 to 150 (``40.5`` is
    refused, never truncated to 40), each (Year, Age) must appear once, and
    every year must hold the same ages. The ages need not be contiguous.

    The readers read both columns as text (``_SSA_KEY_DTYPES``), and each
    label, stripped, is checked as written too, as CBO's are
    (:func:`_check_labels`): a whole number written in digits (``15``, or
    ``15.0``). A float parse rounds ``"15.00000000000000001"`` and
    ``"2024.0000000000000001"`` to whole numbers and reads ``"1e1"`` as 10
    and ``"-0"`` as 0, so each is refused, naming the first bad row, never
    read as a cell the file does not name. The parsed values are checked
    first, so a fractional, negative or out-of-range label gets the
    message that says so.
    """
    name = "SSA population file"
    if table.empty:
        raise ValueError(f"{name} has no rows.")
    checked = {}
    for column, what, (lowest, highest) in (
        ("Year", "years", _YEAR_RANGE),
        ("Age", "ages", (0, _MAX_AGE)),
    ):
        # Python strings, so a blank label reads "nan" in every message.
        labels = pd.Series(
            [str(label).strip() for label in table[column].tolist()],
            index=table.index,
            dtype=object,
        )
        checked[column] = _whole_numbers(labels, what, name, lowest, highest)
        _check_labels(labels, labels.str.fullmatch(_WHOLE_LABEL, na=False), what, name)
    years, ages = checked["Year"], checked["Age"]
    keys = pd.DataFrame({"Year": years, "Age": ages})
    repeated = keys.duplicated(keep=False)
    if repeated.any():
        named = [
            (int(year), int(age))
            for year, age in keys[repeated]
            .drop_duplicates()
            .head(10)
            .itertuples(index=False)
        ]
        raise ValueError(
            f"{name} has more than one row for (Year, Age) {named}; summing them "
            "would count those persons twice."
        )
    year_set = sorted(set(years.tolist()))
    age_set = sorted(set(ages.tolist()))
    # Keys are unique, so the panel is balanced exactly when every pair is in.
    total = len(year_set) * len(age_set)
    if len(keys) < total:
        present = set(keys.itertuples(index=False, name=None))
        year, age = next(
            key for key in product(year_set, age_set) if key not in present
        )
        raise ValueError(
            f"{name} has no row for (Year, Age) ({year}, {age}), an age another "
            "year holds; every year must hold the same ages "
            f"({total - len(keys)} of {total} rows missing)."
        )
    return years, ages


def _checked_counts(
    table: pd.DataFrame,
    columns: Sequence[str],
    name: str,
    row_key: Callable[[int, str], str],
) -> dict[str, pd.Series]:
    """A population file's count ``columns`` as float64, checked per row.

    A reader sums these counts into cells, and the sum would hide a bad row:
    ``groupby().sum()`` skips a blank (``NaN``) count, shrinking its cell, a
    negative count can cancel another row's within a pooled cell, and
    :class:`DemographicProjection` checks only the summed counts. So every row
    of every column must hold a finite, non-negative number before any cast
    or sum, rows the reader then leaves out (ages below the first marital
    band) included. A count is refused when it is blank (pandas also reads
    ``NA``, ``null`` and its other missing-value markers as blank, so they are
    reported as blank counts), non-numeric (``"12x"``), not finite (``"inf"``,
    or ``"1e400"``, which overflows float64) or negative; a Boolean column is
    refused too, since a float cast reads ``True`` and ``False`` as 1 and 0.

    The first bad count, in row order and then ``columns`` order, is named by
    its value and ``row_key(row, column)``, the row's key (and the column,
    for a file with more than one count column), with ``name`` naming the
    file. ``row`` is the position in ``table``.
    """
    counts: dict[str, pd.Series] = {}
    bad = np.zeros((len(table), len(columns)), dtype=bool)
    for position, column in enumerate(columns):
        raw = table[column]
        numbers = pd.to_numeric(raw, errors="coerce").astype(np.float64)
        if pd.api.types.is_bool_dtype(raw):
            bad[:, position] = True
        else:
            values = numbers.to_numpy()
            bad[:, position] = ~np.isfinite(values) | (values < 0)
        counts[column] = numbers
    if bad.any():
        row, position = (int(index) for index in np.argwhere(bad)[0])
        column = columns[position]
        value = table[column].iloc[row]
        shown = "a blank count" if pd.isna(value) else f"count {str(value)!r}"
        raise ValueError(
            f"{name} has {shown} for {row_key(row, column)}; every count a "
            "reader sums must be a finite, non-negative number on every row, "
            "checked before any sum."
        )
    return counts


def _checked_ssa_counts(
    table: pd.DataFrame,
    columns: Sequence[str],
    years: pd.Series,
    ages: pd.Series,
) -> dict[str, pd.Series]:
    """The SSA population file's count ``columns``, checked by
    :func:`_checked_counts`, a bad count named by its (Year, Age, column).

    ``years`` and ``ages`` are the rows' checked keys
    (:func:`_checked_ssa_keys`).
    """

    def row_key(row: int, column: str) -> str:
        return (
            f"(Year, Age, column) ({int(years.iloc[row])}, "
            f"{int(ages.iloc[row])}, {column!r})"
        )

    return _checked_counts(table, columns, "SSA population file", row_key)


#: CBO's SS-area marital codes, mapped to :data:`MARITAL_STATUSES`.
_CBO_MARITAL = {
    "single": "never_married",
    "married": "married",
    "widowed": "widowed",
    "divorced": "divorced",
}
_CBO_SEX = {"female": True, "male": False}

#: A numeric year or age label in CBO's file: a whole number in digits,
#: written plainly (``"15"``) or with a zero fraction (``"15.0"``).
_WHOLE_LABEL = r"[0-9]+(?:\.0+)?"
#: CBO's open top age label: a whole number in digits and ``"+"``.
_OPEN_AGE_LABEL = r"[0-9]+\+"


def _check_labels(labels: pd.Series, valid: pd.Series, what: str, name: str) -> None:
    """Refuse every label ``valid`` marks false, naming the first one's row.

    Parsing a label as a float accepts what no whole number is written as:
    ``"15.00000000000000001"`` and ``"2024.0000000000000001"`` round to the
    whole numbers 15 and 2024, ``"1e1"`` is 10, and ``"-0"`` is 0. Each would
    put its persons in a cell the file never names, so only the label forms
    ``valid`` names are read. The first bad row is counted from 1 after the
    header.
    """
    invalid = ~valid.to_numpy(dtype=bool)
    if invalid.any():
        bad = sorted({str(label) for label in labels[invalid]})[:10]
        row = int(np.flatnonzero(invalid)[0]) + 1
        raise ValueError(
            f"{name} has {what} {bad} that are not whole numbers written in "
            f"digits; the first is on data row {row}."
        )


def _read_cbo_ss_area(path: str | Path | IO[bytes]) -> tuple[pd.DataFrame, int]:
    """CBO's Social Security area population file in long form.

    The file (``ss_area_population_<vintage>.csv`` in US-CBO/cbo-data) has
    ``year``, ``age`` (``"0"`` to ``"99"`` and ``"100+"``), ``marital``,
    ``sex`` and ``number_of_people`` (persons). Returns ``year``, ``age``
    (100 for ``"100+"``), ``female``, ``marital`` (a
    :data:`MARITAL_STATUSES` value) and ``count``, with the open top age (the
    number of the one age label ending in ``"+"``). ``path`` may be an open
    binary buffer of the file's bytes.

    Every row is checked before any caller sums rows into cells, since a bad
    row would change a cell's count without failing. Each year and numeric
    age label must be a whole number written in digits (``"15"``, or
    ``"15.0"``), and the open top age's label digits and ``"+"``: ``"15.5"``,
    ``"15.00000000000000001"``, ``"1e1"`` and ``"-0"`` are refused, naming the
    first bad row, never read as the whole number a float parse rounds them
    to. Years must run from 1900 to 2300, the file must have one open top
    age, no older than 150, and no numeric age at or above it, sex and
    marital codes must be CBO's, and each (year, age, sex, marital) key must
    appear once. Every range check runs on the parsed floats before the
    integer cast, which would wrap an age such as ``"10000000000000000000"``
    into a negative one (and the marital reader would drop it from every
    band). The panel must be complete: every year holds every age from 0 to
    the open top age, for both sexes and all four marital codes, so a missing
    row cannot shrink a cell's count unnoticed. Every ``number_of_people`` is
    then checked on its row before any cast or sum (:func:`_checked_counts`):
    a blank, non-numeric, Boolean, non-finite or negative count raises,
    naming the first bad row's (year, age, sex, marital) key and its value.
    """
    name = "CBO SS-area population file"
    table = pd.read_csv(
        path, dtype={"year": str, "age": str, "marital": str, "sex": str}
    )
    required = {"year", "age", "marital", "sex", "number_of_people"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"{name} is missing columns {missing}.")
    labels = table["age"].str.strip()
    top = labels.str.fullmatch(_OPEN_AGE_LABEL, na=False)
    _check_labels(
        labels, top | labels.str.fullmatch(_WHOLE_LABEL, na=False), "ages", name
    )
    numbers = pd.to_numeric(labels.mask(top, labels.str[:-1]), errors="coerce").astype(
        np.float64
    )
    # Digits alone can still overflow float64 (a label hundreds of digits long).
    unreadable = ~np.isfinite(numbers)
    if unreadable.any():
        bad = sorted({str(label) for label in labels[unreadable]})[:10]
        raise ValueError(f"{name} has unreadable ages {bad}.")
    # Python ints are exact at any size, so the open age is named before
    # its range is checked.
    open_ages = sorted({int(age) for age in numbers[top]})
    if len(open_ages) != 1:
        raise ValueError(
            f"{name} must have one open top age (a label ending in '+', such as "
            f"'100+'); it has {[f'{age}+' for age in open_ages]}."
        )
    open_age = open_ages[0]
    if open_age > _MAX_AGE:
        bad = sorted(set(labels[top]))[:10]
        raise ValueError(
            f"{name} has open top age {bad}, above {_MAX_AGE}, the oldest age a "
            "population file may name."
        )
    above = ~top & (numbers >= open_age)
    if above.any():
        bad = sorted(set(labels[above]))[:10]
        raise ValueError(
            f"{name} has numeric ages {bad} at or above its open top age "
            f"'{open_age}+', which holds everyone that age and over."
        )
    ages = numbers.astype(np.int64)
    year_labels = table["year"].str.strip()
    _check_labels(
        year_labels, year_labels.str.fullmatch(_WHOLE_LABEL, na=False), "years", name
    )
    years = _whole_numbers(year_labels, "years", name, *_YEAR_RANGE)
    for column, codes in (("marital", _CBO_MARITAL), ("sex", _CBO_SEX)):
        unknown = sorted({str(code) for code in set(table[column]) - set(codes)})
        if unknown:
            raise ValueError(
                f"CBO SS-area population file has unknown {column} codes {unknown}."
            )
    keys = pd.DataFrame(
        {
            YEAR: years,
            "age": ages,
            "sex": table["sex"],
            "marital": table["marital"],
        }
    )

    def label(age: int) -> str:
        return f"{age}+" if age == open_age else str(age)

    repeated = keys.duplicated(keep=False)
    if repeated.any():
        named = [
            (int(year), label(age), sex, marital)
            for year, age, sex, marital in keys[repeated]
            .drop_duplicates()
            .head(10)
            .itertuples(index=False)
        ]
        raise ValueError(
            f"{name} has more than one row for (year, age, sex, marital) "
            f"{named}; summing them would count those persons twice."
        )
    # Every key component is checked and the keys are unique, so the panel is
    # complete exactly when it has one row per (year, age, sex, marital).
    year_set = sorted(set(years.tolist()))
    panel = (year_set, range(open_age + 1), tuple(_CBO_SEX), tuple(_CBO_MARITAL))
    total = math.prod(map(len, panel))
    if len(keys) < total:
        present = set(keys.itertuples(index=False, name=None))
        year, age, sex, marital = next(
            key for key in product(*panel) if key not in present
        )
        raise ValueError(
            f"{name} has no row for (year, age, sex, marital) "
            f"{(year, label(age), sex, marital)}; every year must hold every age "
            f"from 0 to {open_age - 1} and '{open_age}+' for both sexes and all "
            f"four marital codes ({total - len(keys)} of {total} rows missing)."
        )

    # Checked per row before any cast or sum: a cast would read a Boolean
    # column as 1 and 0, and fail on "12x" without naming its row.
    def row_key(row: int, column: str) -> str:  # noqa: ARG001 - one column
        key = (
            int(years.iloc[row]),
            label(int(ages.iloc[row])),
            table["sex"].iloc[row],
            table["marital"].iloc[row],
        )
        return f"(year, age, sex, marital) {key}"

    counts = _checked_counts(table, ("number_of_people",), name, row_key)[
        "number_of_people"
    ]
    long = pd.DataFrame(
        {
            YEAR: years,
            "age": ages,
            "female": table["sex"].map(_CBO_SEX).astype(bool),
            "marital": table["marital"].map(_CBO_MARITAL),
            COUNT: counts,
        }
    )
    return long, open_age


def cbo_population_projection(
    path: str | Path | IO[bytes],
    *,
    age_top: int = 85,
    age_bands: Mapping[int, int] | None = None,
    sex_column: str = "is_female",
    age_column: str = "age",
    label: str | None = None,
) -> DemographicProjection:
    """Read CBO's Social Security area population projection into cells.

    The file is CBO's demographic projection by single year of age, sex and
    marital status (``ss_area_population_2026-01.csv`` for the January 2026
    baseline; see :func:`_read_cbo_ss_area`). Marital status is summed out.
    ``age_top`` and ``age_bands`` pool ages as in
    :func:`ssa_population_projection`, so the cells match the SSA reader's.
    ``path`` and ``label`` are as in :func:`ssa_population_projection`: a
    buffer of the file's bytes needs ``label``, the file name ``source``
    gives.
    """
    name = _file_name(path, label)
    bands = _checked_age_bands(age_bands, age_top)
    table, open_age = _read_cbo_ss_area(path)
    _check_within_file_ages(age_top, open_age, "age_top", "the CBO SS-area file")
    long = pd.DataFrame(
        {
            YEAR: table[YEAR],
            age_column: _pooled_ages(table["age"], bands, age_top),
            sex_column: table["female"],
            COUNT: table[COUNT],
        }
    )
    counts = long.groupby([YEAR, age_column, sex_column], as_index=False)[COUNT].sum()
    return DemographicProjection(
        counts=counts,
        cells=(age_column, sex_column),
        source=f"CBO Social Security area population projection ({name})",
    )


def cbo_marital_projection(
    path: str | Path | IO[bytes],
    *,
    age_bands: Sequence[int] = MARITAL_AGE_BANDS,
    sex_column: str = "is_female",
    band_column: str = "marital_age_band",
    marital_column: str = "marital_status",
    label: str | None = None,
) -> NestedMargin:
    """Read CBO's SS-area projection by age band, sex and marital status.

    The same nested margin as :func:`ssa_marital_projection`, from CBO's file
    (:func:`_read_cbo_ss_area`); CBO's ``single`` is never married. ``path``
    and ``label`` are as in :func:`ssa_population_projection`.
    """
    name = _file_name(path, label)
    edges = _checked_band_edges(age_bands)
    table, open_age = _read_cbo_ss_area(path)
    _check_within_file_ages(
        int(edges[-1]), open_age, "The top band edge", "the CBO SS-area file"
    )
    band = age_band(table["age"].to_numpy(), edges.tolist())
    keep = band >= 0
    long = pd.DataFrame(
        {
            YEAR: table[YEAR].to_numpy()[keep],
            band_column: band[keep],
            sex_column: table["female"].to_numpy()[keep],
            marital_column: table["marital"].to_numpy()[keep],
            COUNT: table[COUNT].to_numpy()[keep],
        }
    )
    counts = long.groupby(
        [YEAR, band_column, sex_column, marital_column], as_index=False
    )[COUNT].sum()
    return NestedMargin(
        projection=DemographicProjection(
            counts=counts,
            cells=(band_column, sex_column, marital_column),
            source=(
                "CBO Social Security area population projection by marital "
                f"status ({name})"
            ),
        ),
        within=(band_column, sex_column),
        projection_anchor_requires=MARITAL_LEVELS_CALIBRATED,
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
    path: str | Path | IO[bytes],
    *,
    age_bands: Sequence[int] = MARITAL_AGE_BANDS,
    sex_column: str = "is_female",
    band_column: str = "marital_age_band",
    marital_column: str = "marital_status",
    label: str | None = None,
) -> NestedMargin:
    """Read SSA's projection of persons by age band, sex and marital status.

    The file is the Trustees Report population table (``SSPopJul_TR<year>.csv``),
    whose ``M Sin``, ``M Mar``, ``M Wid``, ``M Div`` and ``F ...`` columns
    split each age and sex into never married, married, widowed and divorced
    (:data:`MARITAL_STATUSES`). Years and ages are checked as in
    :func:`ssa_population_projection`, and these eight counts on every row,
    ages below the first band included (:func:`_checked_ssa_counts`), before
    any row is left out or summed. Ages are pooled into ``age_bands``
    (:func:`age_band`); ages below the first edge are left out. The result is
    a :class:`NestedMargin` within ``(band_column, sex_column)``: within each
    age band and sex, static aging moves only the split by marital status.

    A frame aged with it needs person columns ``band_column`` (the band's
    lower edge, from :func:`age_band` on the frame's own ages), ``sex_column``
    and ``marital_column`` (one of :data:`MARITAL_STATUSES`). ``path`` and
    ``label`` are as in :func:`ssa_population_projection`.
    """
    name = _file_name(path, label)
    edges = _checked_band_edges(age_bands)
    table = pd.read_csv(path, dtype=_SSA_KEY_DTYPES)
    columns = [
        f"{sex} {code}" for sex in ("M", "F") for code in _SSA_MARITAL_COLUMNS.values()
    ]
    missing = sorted({"Year", "Age", *columns} - set(table.columns))
    if missing:
        raise ValueError(
            f"SSA population file is missing marital-status columns {missing}."
        )
    years, ages = _checked_ssa_keys(table)
    # Every row, those under the first band edge included, before any is left
    # out or summed.
    counts = _checked_ssa_counts(table, columns, years, ages)
    _check_within_file_ages(
        int(edges[-1]),
        int(ages.max()),
        "The top band edge",
        "the SSA population file",
    )
    band = age_band(ages.to_numpy(), edges.tolist())
    keep = band >= 0
    years = years.to_numpy()[keep]
    band = band[keep]
    long = pd.concat(
        [
            pd.DataFrame(
                {
                    YEAR: years,
                    band_column: band,
                    sex_column: sex == "F",
                    marital_column: status,
                    COUNT: counts[f"{sex} {code}"].to_numpy()[keep],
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
                f"SSA Trustees Report population projection by marital status ({name})"
            ),
        ),
        within=(band_column, sex_column),
        projection_anchor_requires=MARITAL_LEVELS_CALIBRATED,
    )
