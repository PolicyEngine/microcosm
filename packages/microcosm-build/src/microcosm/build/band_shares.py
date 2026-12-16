"""Shares of a weighted sample across contiguous bands, in any country.

A calibration target can take its split across income bands from a sample
where no published table gives that split: the sample says how a published
total divides, and the total stays as published. Three rules make such a
split fit to bind:

- **Every band rests on enough of the sample.** :func:`merged_band_runs`
  joins adjacent bands until each band's effective sample size reaches a
  minimum for every measure the band carries. The effective size is Kish's,
  ``(sum w x)^2 / sum (w x)^2`` over the band's records (:func:`band_sums`,
  :func:`effective_size`): ``microcosm.calibrate.solve.effective_sample_size``
  of their weighted values, kept as sums so any run of bands is measured
  without the records. A band of a few heavily weighted records or of one
  dominant value counts as few records. The relative sampling error of a
  band's share is about one over the square root of its effective size.
- **The split is moved to the target year as the bands' own totals move.**
  :func:`drifted_shares` multiplies each band's share by its band's growth
  and divides by the sum, so the total stays fixed and only the split moves:
  a fixed nominal band gains members when incomes grow.
- **The shares add to one.** :func:`shares` divides by the total and refuses
  a total that is not positive.

The caller declares the bands, the measures, the weights and the growth;
nothing here reads a country's data.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BandSums",
    "band_sums",
    "drifted_shares",
    "effective_size",
    "merged_band_runs",
    "shares",
]


@dataclass(frozen=True)
class BandSums:
    """One band's sums for one measure.

    ``records`` counts the band's records, ``total`` is the sum of their
    weighted values and ``total_of_squares`` the sum of the squared weighted
    values.
    """

    records: int
    total: float
    total_of_squares: float

    def __post_init__(self) -> None:
        if self.records < 0:
            raise ValueError("A band cannot hold a negative number of records.")
        if not (math.isfinite(self.total) and math.isfinite(self.total_of_squares)):
            raise ValueError("A band's sums must be finite.")
        if self.total_of_squares < 0:
            raise ValueError("A band's sum of squares cannot be negative.")


def band_sums(
    band_index: np.ndarray, weighted_values: np.ndarray, band_count: int
) -> tuple[BandSums, ...]:
    """Each band's sums of ``weighted_values``, bands ``0 .. band_count - 1``.

    A record's weighted value is its weight times its value: its weight alone
    for a count. Every record must sit in a band, and no weighted value may
    be negative.
    """

    index = np.asarray(band_index)
    values = np.asarray(weighted_values, dtype=float)
    if index.shape != values.shape:
        raise ValueError("Each record needs one band and one weighted value.")
    if index.size and (index.min() < 0 or index.max() >= band_count):
        raise ValueError(f"A record's band lies outside 0 to {band_count - 1}.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Weighted values must be finite and zero or more.")
    records = np.bincount(index, minlength=band_count)
    totals = np.bincount(index, weights=values, minlength=band_count)
    squares = np.bincount(index, weights=values * values, minlength=band_count)
    return tuple(
        BandSums(int(records[b]), float(totals[b]), float(squares[b]))
        for b in range(band_count)
    )


def effective_size(sums: Iterable[BandSums]) -> float:
    """Kish's effective sample size of the union of the given bands."""

    total = 0.0
    total_of_squares = 0.0
    for band in sums:
        total += band.total
        total_of_squares += band.total_of_squares
    if total_of_squares <= 0:
        return 0.0
    return total * total / total_of_squares


def merged_band_runs(
    sums_by_measure: Mapping[str, Sequence[BandSums]],
    minimum_effective_size: float,
) -> tuple[tuple[int, int], ...]:
    """Adjacent bands joined until each reaches the minimum effective size.

    Each run is ``(start, stop)``, the half-open range of the band indices it
    joins; the runs tile every band in order. Walking up from the lowest
    band, a run closes once every measure's effective size over it reaches
    ``minimum_effective_size``. Bands still open after the highest band join
    the last closed run. Joining can lower a run's effective size (a band of
    one dominant value does), so while the last run falls short it joins the
    run below it. Every run returned reaches the minimum; a sample in which
    even all the bands together fall short is refused.
    """

    if not sums_by_measure:
        raise ValueError("Band merging needs at least one measure.")
    if not (math.isfinite(minimum_effective_size) and minimum_effective_size > 0):
        raise ValueError("The minimum effective size must be a positive number.")
    lengths = {len(sums) for sums in sums_by_measure.values()}
    if len(lengths) != 1:
        raise ValueError("Every measure must give sums for the same bands.")
    (band_count,) = lengths
    if band_count == 0:
        raise ValueError("Band merging needs at least one band.")

    def closes(start: int, stop: int) -> bool:
        return all(
            effective_size(sums[start:stop]) >= minimum_effective_size
            for sums in sums_by_measure.values()
        )

    runs: list[tuple[int, int]] = []
    start = 0
    for stop in range(1, band_count + 1):
        if closes(start, stop):
            runs.append((start, stop))
            start = stop
    if start < band_count and runs:
        last_start, _ = runs.pop()
        runs.append((last_start, band_count))
    while len(runs) > 1 and not closes(*runs[-1]):
        _, stop = runs.pop()
        last_start, _ = runs.pop()
        runs.append((last_start, stop))
    if not runs or not closes(*runs[-1]):
        raise ValueError(
            "No run of bands reaches the minimum effective size of "
            f"{minimum_effective_size:g}: the sample is too thin to split."
        )
    return tuple(runs)


def shares(values: Sequence[float]) -> tuple[float, ...]:
    """Each value over their sum, which must be positive."""

    numbers = [float(value) for value in values]
    if any(not math.isfinite(value) or value < 0 for value in numbers):
        raise ValueError("Shares need finite values of zero or more.")
    total = math.fsum(numbers)
    if total <= 0:
        raise ValueError("Shares need a positive total.")
    return tuple(value / total for value in numbers)


def drifted_shares(
    base_shares: Sequence[float], growth: Sequence[float]
) -> tuple[float, ...]:
    """Each share times its band's growth, over the sum of those products.

    The total stays where it was and only the split moves: a band whose
    total grows faster than the rest takes a larger share.
    """

    if len(base_shares) != len(growth):
        raise ValueError("Each band needs one share and one growth factor.")
    if any(not math.isfinite(float(g)) or float(g) <= 0 for g in growth):
        raise ValueError("Growth factors must be finite and positive.")
    return shares(
        [float(s) * float(g) for s, g in zip(base_shares, growth, strict=True)]
    )
