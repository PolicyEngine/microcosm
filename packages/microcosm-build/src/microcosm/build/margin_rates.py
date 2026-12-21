"""Rates for weighted units from two published margins, stratum by stratum.

A publisher counts events (purchases, say) in two tables that share one
dimension: events by stratum × row and events by stratum × column. The units
that could have the event (owners, say) are on a weighted frame, each in one
stratum, one row and one column. This module gives each unit a rate, so that
the frame's expected events (weight × rate) reproduce both tables.

Within a stratum the rate is a row factor × a column factor. The factors are
fitted by raking the stratum's weighted units (the seed) to the two margins.
So the stated assumption is that, within a stratum, the row effect is the
same in every column. A cell with few units takes its row's and its
column's factors, each fitted on a whole margin, so a thin cell does not
give an unstable ratio.

A margin level needs support before it keeps a factor of its own:
``minimum_sources`` distinct sources among its units, and a published share.
A level without it is pooled:

* **Rows are ordered** (age bands, say). A row without support merges with
  the row after it (the row before it, for the last one), again and again,
  until every segment has support or one segment is left.
* **Columns are not ordered** (regions, say). The columns without support
  form one pool. While the pool lacks support it takes in the column with
  the least support that still stands alone.

A row segment's share is the sum of its rows' published shares, and the
segments' shares are scaled to add up to one. A column that stands alone
keeps its published share; the pool takes what the others leave of one, so
it also holds what the publisher withheld. A margin whose published shares
add up to nothing states nothing: its levels form one segment, which takes
the whole.

The functions carry no country detail: strata, rows and columns are integer
codes, sources are any integer labels, and the shares and totals are the
caller's. Nothing here refuses a thin stratum; the result says what was
pooled and how well the margins were met, and the caller reports it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["MarginRates", "fit_margin_rates", "rake_table"]


def rake_table(
    seed: np.ndarray,
    row_targets: np.ndarray,
    column_targets: np.ndarray,
    *,
    iterations: int,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Row and column factors that rake ``seed`` to the two targets.

    Returns ``(row_factors, column_factors, sweeps, gap)``. The fitted table
    is ``seed × row_factors[:, None] × column_factors[None, :]``. ``gap`` is
    the largest difference between a fitted margin and its target, over the
    total of the row targets. A cell of no seed stays empty, so a margin
    whose seed is empty cannot be met; the gap then stays above the
    tolerance, and the caller reports it. The sweeps use element-wise
    products and plain sums, no linear algebra library, so a platform's
    library does not change a factor.
    """

    seed = np.asarray(seed, dtype=float)
    rows = np.asarray(row_targets, dtype=float)
    columns = np.asarray(column_targets, dtype=float)
    if seed.ndim != 2 or seed.shape != (len(rows), len(columns)):
        raise ValueError("The seed must be a rows × columns table.")
    for name, values in (("seed", seed), ("row", rows), ("column", columns)):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"The {name} values must be finite and nonnegative.")
    if iterations < 1 or not tolerance > 0:
        raise ValueError("Raking needs a positive sweep count and tolerance.")
    total = float(rows.sum())
    nothing = np.zeros(len(rows)), np.zeros(len(columns))
    if not total > 0:
        return *nothing, 0, 0.0
    row_factors = np.ones(len(rows))
    column_factors = np.ones(len(columns))
    gap = np.inf
    sweeps = 0
    while sweeps < iterations:
        with np.errstate(over="ignore", invalid="ignore"):
            reach = (seed * row_factors[:, None]).sum(axis=0)
            next_columns = np.divide(
                columns, reach, out=np.zeros(len(columns)), where=reach > 0
            )
            reach = (seed * next_columns[None, :]).sum(axis=1)
            next_rows = np.divide(rows, reach, out=np.zeros(len(rows)), where=reach > 0)
            products = next_rows[:, None] * next_columns[None, :]
        if not np.all(np.isfinite(products)):
            # Margins the seed cannot meet drive one factor up and another
            # down without end. The sweep is not taken, so every product of
            # two factors stays finite, and the gap says the margins are unmet.
            break
        sweeps += 1
        row_factors, column_factors = next_rows, next_columns
        fitted = seed * products
        gap = float(
            max(
                np.abs(fitted.sum(axis=1) - rows).max(),
                np.abs(fitted.sum(axis=0) - columns).max(),
            )
            / total
        )
        if gap <= tolerance:
            break
    if sweeps == 0:
        return *nothing, 0, gap
    return row_factors, column_factors, sweeps, gap


@dataclass(frozen=True)
class MarginRates:
    """The fitted factors and what was pooled, stratum by stratum.

    ``row_factors`` and ``column_factors`` are strata × rows and strata ×
    columns. ``row_segments`` gives each row the first row of its segment,
    and ``column_segments`` each column its own index when it stands alone
    and -1 in the pool. ``row_pooled`` and ``column_pooled`` mark the levels
    that share a factor. ``below_minimum`` marks a stratum whose rows or
    columns ended as one segment without support, and ``without_units`` one
    with a target and no unit to carry it. ``sweeps`` and ``gaps`` are the
    raking's, per stratum.
    """

    row_factors: np.ndarray
    column_factors: np.ndarray
    row_segments: np.ndarray
    column_segments: np.ndarray
    row_pooled: np.ndarray
    column_pooled: np.ndarray
    below_minimum: np.ndarray
    without_units: np.ndarray
    sweeps: np.ndarray
    gaps: np.ndarray

    def rates(
        self, stratum: np.ndarray, row: np.ndarray, column: np.ndarray
    ) -> np.ndarray:
        """Each unit's rate: its row's factor × its column's, uncapped."""

        stratum = np.asarray(stratum, dtype=np.int64)
        return (
            self.row_factors[stratum, np.asarray(row, dtype=np.int64)]
            * self.column_factors[stratum, np.asarray(column, dtype=np.int64)]
        )


def _codes(name: str, values: np.ndarray, size: int, length: int) -> np.ndarray:
    codes = np.asarray(values, dtype=np.int64)
    if codes.shape != (length,):
        raise ValueError(f"The {name} codes do not align with the units.")
    if length and (codes.min() < 0 or codes.max() >= size):
        raise ValueError(f"A {name} code falls outside the {name} levels.")
    return codes


def _shares(name: str, values: np.ndarray, strata: int) -> np.ndarray:
    shares = np.asarray(values, dtype=float)
    if shares.ndim != 2 or shares.shape[0] != strata or shares.shape[1] < 1:
        raise ValueError(f"The {name} shares must be a strata × levels table.")
    stated = shares[~np.isnan(shares)]
    if not np.all(np.isfinite(stated)) or np.any(stated < 0):
        raise ValueError(f"A stated {name} share must be finite and nonnegative.")
    return shares


def _stated(shares: np.ndarray) -> np.ndarray:
    """The levels with a published share. A margin whose shares add up to
    nothing states none, so its levels end as one segment."""

    stated = ~np.isnan(shares)
    return stated if np.nansum(shares) > 0 else np.zeros(len(shares), dtype=bool)


def _support(labels: np.ndarray, sources: np.ndarray, size: int) -> np.ndarray:
    """Distinct sources under each label."""

    if not len(labels):
        return np.zeros(size, dtype=np.int64)
    pairs = pd.DataFrame({"label": labels, "source": sources}).drop_duplicates()
    return np.bincount(pairs["label"].to_numpy(), minlength=size)


def _ordered_segments(
    row: np.ndarray, sources: np.ndarray, stated: np.ndarray, minimum: int
) -> np.ndarray:
    """Each row's segment (the first row in it), merging rows without
    support with a neighbour until every segment has it or one is left. A
    segment stands when its rows together have the sources and at least one
    of them has a published share."""

    levels = len(stated)
    segment = np.arange(levels)
    while True:
        firsts = np.unique(segment)
        support = _support(segment[row], sources, levels)
        standing = np.array(
            [
                support[first] >= minimum and bool(stated[segment == first].any())
                for first in firsts
            ]
        )
        if standing.all() or len(firsts) == 1:
            return segment
        position = int(np.flatnonzero(~standing)[0])
        if position + 1 < len(firsts):
            segment[segment == firsts[position + 1]] = firsts[position]
        else:
            segment[segment == firsts[position]] = firsts[position - 1]


def _pooled_columns(
    column: np.ndarray, sources: np.ndarray, stated: np.ndarray, minimum: int
) -> np.ndarray:
    """Whether each column is in the pool: those without support, and the
    least supported columns the pool takes in until it has support. A pool
    that holds no unit takes in none: it has nothing to carry a factor."""

    levels = len(stated)
    support = _support(column, sources, levels)
    pooled = ~stated | (support < minimum)
    while pooled.any() and not pooled.all():
        held = len(np.unique(sources[pooled[column]]))
        if held == 0 or held >= minimum:
            break
        standing = np.flatnonzero(~pooled)
        # The least supported standing column; the lowest index breaks a tie.
        pooled[standing[np.argmin(support[standing])]] = True
    return pooled


def fit_margin_rates(
    stratum: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
    weight: np.ndarray,
    source: np.ndarray,
    *,
    row_shares: np.ndarray,
    column_shares: np.ndarray,
    totals: np.ndarray,
    minimum_sources: int,
    iterations: int = 1000,
    tolerance: float = 1e-10,
) -> MarginRates:
    """Fit each stratum's row and column factors to its two margins.

    ``stratum``, ``row`` and ``column`` code each unit; ``weight`` is its
    weight and ``source`` its source label. A unit of no weight carries
    nothing and is left out. ``row_shares`` (strata × rows) and
    ``column_shares`` (strata × columns) are the published shares of the
    stratum's events, NaN where the publisher states none. ``totals`` is the
    events each stratum's margins are scaled to.
    """

    totals = np.asarray(totals, dtype=float)
    if totals.ndim != 1 or not np.all(np.isfinite(totals)) or np.any(totals < 0):
        raise ValueError("The stratum totals must be finite and nonnegative.")
    strata = len(totals)
    row_shares = _shares("row", row_shares, strata)
    column_shares = _shares("column", column_shares, strata)
    if type(minimum_sources) is not int or minimum_sources < 1:
        raise ValueError("The minimum of distinct sources must be a positive integer.")
    weight = np.asarray(weight, dtype=float)
    units = len(weight)
    if not np.all(np.isfinite(weight)) or np.any(weight < 0):
        raise ValueError("Weights must be finite and nonnegative.")
    rows, columns = row_shares.shape[1], column_shares.shape[1]
    stratum = _codes("stratum", stratum, strata, units)
    row = _codes("row", row, rows, units)
    column = _codes("column", column, columns, units)
    source = np.asarray(source)
    if source.shape != (units,):
        raise ValueError("The sources do not align with the units.")
    carrying = weight > 0

    row_factors = np.zeros((strata, rows))
    column_factors = np.zeros((strata, columns))
    row_segments = np.tile(np.arange(rows), (strata, 1))
    column_segments = np.tile(np.arange(columns), (strata, 1))
    below_minimum = np.zeros(strata, dtype=bool)
    without_units = np.zeros(strata, dtype=bool)
    sweeps = np.zeros(strata, dtype=np.int64)
    gaps = np.zeros(strata)

    for index in range(strata):
        mine = carrying & (stratum == index)
        unit_row, unit_column = row[mine], column[mine]
        unit_source, unit_weight = source[mine], weight[mine]
        if not mine.any():
            row_segments[index] = 0
            column_segments[index] = -1
            without_units[index] = totals[index] > 0
            continue
        stated_rows = _stated(row_shares[index])
        stated_columns = _stated(column_shares[index])
        segment = _ordered_segments(unit_row, unit_source, stated_rows, minimum_sources)
        pooled = _pooled_columns(
            unit_column, unit_source, stated_columns, minimum_sources
        )
        row_segments[index] = segment
        column_segments[index] = np.where(pooled, -1, np.arange(columns))
        firsts = np.unique(segment)
        row_position = np.searchsorted(firsts, segment)
        standing = np.flatnonzero(~pooled)
        column_position = np.full(columns, len(standing), dtype=np.int64)
        column_position[standing] = np.arange(len(standing))
        column_count = len(standing) + int(pooled.any())

        whole = len(np.unique(unit_source)) >= minimum_sources
        below_minimum[index] = not whole

        row_target = np.bincount(
            row_position,
            weights=np.where(stated_rows, row_shares[index], 0.0),
            minlength=len(firsts),
        )
        # Rows that state nothing are one segment, which takes the whole.
        row_target = (
            row_target / row_target.sum()
            if row_target.sum() > 0
            else np.full(len(firsts), 1.0 / len(firsts))
        )
        column_target = np.zeros(column_count)
        column_target[: len(standing)] = column_shares[index][standing]
        seed = np.zeros((len(firsts), column_count))
        np.add.at(
            seed, (row_position[unit_row], column_position[unit_column]), unit_weight
        )
        # The pool takes what the standing columns leave of one, unless it
        # holds no unit: then nothing can carry its share, and the standing
        # columns are scaled to the whole.
        if pooled.any() and seed[:, -1].sum() > 0:
            column_target[-1] = max(0.0, 1.0 - column_target[: len(standing)].sum())
        if column_target.sum() > 0:
            column_target = column_target / column_target.sum()

        fitted_rows, fitted_columns, sweeps[index], gaps[index] = rake_table(
            seed,
            row_target * totals[index],
            column_target * totals[index],
            iterations=iterations,
            tolerance=tolerance,
        )
        row_factors[index] = fitted_rows[row_position]
        column_factors[index] = fitted_columns[column_position]

    segment_sizes = np.stack(
        [np.bincount(row_segments[index], minlength=rows) for index in range(strata)]
    )
    row_pooled = np.take_along_axis(segment_sizes, row_segments, axis=1) > 1
    return MarginRates(
        row_factors=row_factors,
        column_factors=column_factors,
        row_segments=row_segments,
        column_segments=column_segments,
        row_pooled=row_pooled,
        column_pooled=column_segments < 0,
        below_minimum=below_minimum,
        without_units=without_units,
        sweeps=sweeps,
        gaps=gaps,
    )
