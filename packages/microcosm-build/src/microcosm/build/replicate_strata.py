"""Arithmetic within each replicate of a population.

A frame can hold a population several times over: ``K`` replicates of every
source record, each at ``1/K`` of its weight (the UK spine's geographic
clones, microcosm#931). A statistic taken over every row at once (a rank, a
pooled rate, a count against a floor, a walk to a target) then gives one
replicate's rows other values than that replicate takes alone, although the
replicates agree in expectation. So a frame of one replicate is no longer the
first replicate of a frame of many (microcosm#1815).

:func:`replicate_strata` splits the rows by replicate, and
:func:`within_replicates` runs one function on each replicate's rows as on a
population of its own. The function reads each stratum's row positions and
its ``weight_factor``, the number that returns a row's weight to the
whole-population scale (``K``), so a target stated for the whole population
is each replicate's target unchanged.

With one replicate the stratum is every row in order at a factor of exactly
one. A row's values taken at ``rows`` are then the arrays themselves, and a
weight times one is the weight, so the function computes what it computes
without strata, bit for bit. At ``K`` a power of two a weight times ``K`` is
one replicate's weight bit for bit too; at any other ``K`` it is that weight
to one rounding, since a division by ``K`` does not invert exactly.

Country-neutral: the caller reads its own replicate labels off its frame.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["ReplicateStratum", "replicate_strata", "within_replicates"]


@dataclass(frozen=True)
class ReplicateStratum:
    """One replicate's rows.

    ``rows`` are the row positions in ascending order, so values taken at
    them keep the frame's order. ``weight_factor`` is the replicate count as
    a float: a row's weight times it is the row's weight in a frame of that
    replicate alone.
    """

    replicate: int
    rows: np.ndarray
    weight_factor: float


def replicate_strata(
    labels: Sequence[int] | np.ndarray | None,
    *,
    rows: int,
    replicates: int | None = None,
) -> tuple[ReplicateStratum, ...]:
    """The strata of ``rows`` rows, one per replicate, in label order.

    ``labels`` is one integer per row, the row's replicate, from 0 to
    ``replicates - 1``; ``None`` means one replicate holding every row.
    ``replicates`` is the frame's replicate count, which the caller reads
    from its own table when the rows are a subset that some replicate may not
    reach: such a replicate takes a stratum of no rows, and the others keep
    the frame's factor. Left out, it is one more than the largest label.

    Refused, naming no label or row: labels that do not align with the rows,
    that are not integers (a float or object column can hide a missing
    value), that are negative, or that reach past ``replicates``; and a
    replicate count below one.
    """

    if rows < 0:
        raise ValueError("The row count must be non-negative.")
    if labels is None:
        count = 1 if replicates is None else int(replicates)
        if count != 1:
            raise ValueError(
                "Rows without replicate labels are one replicate, and the "
                "replicate count given is another."
            )
        return (ReplicateStratum(0, np.arange(rows), 1.0),)
    values = np.asarray(labels)
    if values.shape != (rows,):
        raise ValueError("Replicate labels must align with the rows.")
    if values.dtype.kind not in "iu":
        raise TypeError("Replicate labels must be integers, one per row.")
    if rows and int(values.min()) < 0:
        raise ValueError("Replicate labels must not be negative.")
    largest = int(values.max()) if rows else -1
    count = largest + 1 if replicates is None else int(replicates)
    if count < 1:
        raise ValueError("The replicate count must be at least one.")
    if largest >= count:
        raise ValueError("A replicate label reaches past the replicate count.")
    factor = float(count)
    return tuple(
        ReplicateStratum(replicate, np.flatnonzero(values == replicate), factor)
        for replicate in range(count)
    )


def within_replicates(
    strata: Sequence[ReplicateStratum],
    function: Callable[[ReplicateStratum], np.ndarray],
    *,
    rows: int,
    dtype: np.dtype | type | str | None = None,
) -> np.ndarray:
    """``function``'s per-row result, computed within each stratum.

    ``function`` takes one stratum and returns one value per row of it, in
    the order of ``stratum.rows``. The results are placed at those rows of an
    array of ``rows`` values, whose dtype is the first result's. Every row
    must lie in exactly one stratum, as :func:`replicate_strata` gives them.
    A stratum of no rows is not run. ``dtype`` is the result's type where no
    stratum holds a row; without it such a call is refused.

    One stratum over every row in order returns ``function``'s own result,
    so a caller with one replicate takes the values it took without strata.
    """

    filled = np.zeros(rows, dtype=bool)
    result: np.ndarray | None = None
    for stratum in strata:
        positions = np.asarray(stratum.rows)
        if positions.size == 0:
            continue
        values = np.asarray(function(stratum))
        if values.shape[:1] != positions.shape:
            raise ValueError(
                "A replicate's result must hold one value per row of the replicate."
            )
        if filled[positions].any():
            raise ValueError("A row lies in more than one replicate.")
        if result is None:
            result = np.empty((rows, *values.shape[1:]), dtype=values.dtype)
        result[positions] = values
        filled[positions] = True
    if not filled.all():
        raise ValueError("A row lies in no replicate.")
    if result is None:
        if dtype is None:
            raise ValueError("No replicate holds a row, so no result has a type.")
        return np.empty(rows, dtype=dtype)
    return result
