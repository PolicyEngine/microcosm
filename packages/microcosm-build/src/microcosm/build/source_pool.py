"""Several survey years of one source pooled as one sample (microcosm#1765).

A country can pool years of a survey: the US pools CPS ASEC income years
(:mod:`microcosm.build.us_runtime.asec_pool`), the UK pools Family Resources
Survey years (:mod:`microcosm.build.uk_runtime.frs_pool`). The steps that do
not depend on the survey are the same for every country, and live here:

- the years are unique (:func:`require_unique_years`);
- each year takes a share of the pooled total, equal unless every year
  declares one (:func:`resolve_shares`, or :func:`shares_by_count`);
- the pooled total is the anchor year's total, or the first year's when no
  anchor is named (:func:`anchor_total`); the caller chooses the measure
  (the US uses weighted persons);
- each year's weights are scaled so that the year holds its share of that
  total (:func:`year_scale`); a one-year pool's scale is exactly 1.0;
- each pooled year's ids stay unique, by a declared rule
  (:class:`PoolIdRule`);
- a per-year unit id becomes unique across the years
  (:func:`globalize_unit_ids`);
- a default pool is the newest pinned years (:func:`newest_years`).

The country reads its files, maps its columns and builds its units. This
module names no country's columns, files or constants. ``label`` arguments
only name the source in a refusal, so each country keeps its own messages.
Every refusal names years, shares, totals and declared constants only, never
an id or another value of a record.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "SOURCE_YEAR_COLUMN",
    "PoolIdRule",
    "PooledYear",
    "anchor_total",
    "globalize_unit_ids",
    "newest_years",
    "require_unique_years",
    "resolve_shares",
    "shares_by_count",
    "year_scale",
]

#: The column a pooled record's source year sits in, unless a caller names
#: another.
SOURCE_YEAR_COLUMN = "source_year"


@dataclass(frozen=True)
class PooledYear:
    """One year of a pool: its share, its weight scale and its totals.

    ``raw_total`` is the year's own total before scaling, ``pooled_total``
    the total it holds in the pool. Each country builds its own metadata
    from these.
    """

    year: int
    share: float
    scale: float
    raw_total: float
    pooled_total: float


def require_unique_years(years: Sequence[int], *, label: str) -> None:
    """Refuse a pool that names a year twice."""

    seen: set[int] = set()
    duplicates: set[int] = set()
    for year in years:
        if year in seen:
            duplicates.add(year)
        seen.add(year)
    if duplicates:
        listed = ", ".join(str(year) for year in sorted(duplicates))
        raise ValueError(
            f"{label} source years must be unique; duplicate year(s): {listed}."
        )


def resolve_shares(
    declared: Sequence[float | None], *, label: str
) -> tuple[float, ...]:
    """Each year's share of the pooled total.

    Equal shares when no year declares one. Otherwise every year declares
    one, each positive, and they sum to 1.
    """

    raw = list(declared)
    if not raw:
        raise ValueError(f"A {label} pool needs at least one source year.")
    if all(value is None for value in raw):
        return tuple(1.0 / len(raw) for _value in raw)
    if any(value is None for value in raw):
        raise ValueError(f"Either all {label} sources declare share or none do.")
    shares = tuple(float(value) for value in raw if value is not None)
    if any(value <= 0.0 for value in shares):
        raise ValueError(f"{label} source shares must be positive.")
    total = sum(shares)
    if not np.isclose(total, 1.0):
        raise ValueError(f"{label} source shares must sum to 1, got {total}.")
    return shares


def shares_by_count(counts: Sequence[int]) -> tuple[float, ...]:
    """Shares in proportion to each year's count of sampled units."""

    values = [int(count) for count in counts]
    if not values:
        raise ValueError("A pool needs at least one source year.")
    if any(value < 0 for value in values):
        raise ValueError("Sample counts of a pool cannot be negative.")
    total = sum(values)
    if total <= 0:
        raise ValueError("A pool's sample counts must sum to more than zero.")
    return tuple(value / total for value in values)


def anchor_total(
    years: Sequence[int],
    totals: Sequence[float],
    anchor_year: int | None,
    *,
    label: str,
) -> float:
    """The pooled total: the anchor year's total, or the first year's."""

    year_list = list(years)
    total_list = list(totals)
    if len(year_list) != len(total_list):
        raise ValueError(f"A {label} pool needs one total per source year.")
    if not year_list:
        raise ValueError(f"A {label} pool needs at least one source year.")
    if anchor_year is None:
        return float(total_list[0])
    matches = [index for index, year in enumerate(year_list) if year == anchor_year]
    if not matches:
        available = ", ".join(str(year) for year in year_list)
        raise ValueError(
            f"{label} anchor year {anchor_year} is not among source years: {available}."
        )
    if len(matches) > 1:
        raise ValueError(f"{label} anchor year {anchor_year} appears more than once.")
    return float(total_list[matches[0]])


def year_scale(target_total: float, share: float, raw_total: float) -> float:
    """The factor that takes a year's weights to its share of the target.

    Zero for a year whose raw total is zero. For a one-year pool the target
    is the year's own total and its share is 1, so the scale is exactly 1.0.
    """

    if raw_total == 0.0:
        return 0.0
    return target_total * share / raw_total


def newest_years(
    pinned: Iterable[int], size: int, *, unit: str = "source year"
) -> tuple[int, ...]:
    """The ``size`` newest pinned years, oldest first.

    ``unit`` names a year in the refusal ("income year" for the US ASEC
    pool, say).
    """

    years = tuple(pinned)
    require_unique_years(years, label="Pinned")
    if size < 1:
        raise ValueError(f"A pool needs at least one {unit}, got {size}.")
    if size > len(years):
        raise ValueError(
            f"Cannot pool the {size} newest {unit}s; only {sorted(years)} are pinned."
        )
    return tuple(sorted(years)[-size:])


def globalize_unit_ids(
    table: pd.DataFrame, column: str, *, year_column: str = SOURCE_YEAR_COLUMN
) -> pd.DataFrame:
    """Number a per-year unit id ``1..N`` across the pooled years.

    Units are ordered by (year, id). A missing id stays missing; the column
    is then of object dtype. A table without the column, or with only
    missing ids in it, is returned unchanged.
    """

    if column not in table.columns:
        return table
    result = table.copy(deep=True)
    values = result[column]
    missing = pd.isna(values)
    if missing.all():
        return result

    keys = pd.MultiIndex.from_arrays(
        [
            result.loc[~missing, year_column].to_numpy(),
            values.loc[~missing].to_numpy(),
        ],
        names=[year_column, column],
    )
    codes, _uniques = pd.factorize(keys, sort=True)
    if missing.any():
        result[column] = result[column].astype("object")
        result.loc[~missing, column] = codes.astype("int64") + 1
    else:
        result[column] = codes.astype("int64") + 1
    return result


_RENUMBER = "renumber"
_FIELD = "field"


@dataclass(frozen=True)
class PoolIdRule:
    """How a country keeps the ids of its pooled years unique.

    :meth:`renumber` numbers the households ``1..N`` across the years, each
    year after the ones before it, by raw id within a year (the US ASEC
    pool). :meth:`field` keeps the anchor year's ids and mints every other
    year's ids at ordinal ``anchor_year - year`` in an id field the country
    declares (the UK's ``vintage`` copy-id field). Its ``mint(ids, ordinal)``
    must return one id per id, as a function of that id and the ordinal
    alone; the rule refuses an ordinal below 0 (a year newer than the anchor)
    or at ``bound``.
    """

    mode: str
    mint: Callable[[np.ndarray, int], np.ndarray] | None = None
    bound: int | None = None

    def __post_init__(self) -> None:
        if self.mode == _RENUMBER:
            if self.mint is not None or self.bound is not None:
                raise ValueError("A renumbering pool-id rule takes no mint or bound.")
            return
        if self.mode != _FIELD:
            raise ValueError(f"Unknown pool-id rule mode {self.mode!r}.")
        if not callable(self.mint):
            raise TypeError("A field pool-id rule's mint must be callable.")
        if type(self.bound) is not int or self.bound < 2:
            raise ValueError(
                "A field pool-id rule needs an integer bound of at least 2."
            )

    @classmethod
    def renumber(cls) -> PoolIdRule:
        """Households numbered ``1..N`` across the years, in pool order."""

        return cls(_RENUMBER)

    @classmethod
    def field(
        cls, mint: Callable[[np.ndarray, int], np.ndarray], bound: int
    ) -> PoolIdRule:
        """The anchor's ids kept; other years minted in a declared field."""

        return cls(_FIELD, mint, bound)

    def numbering(
        self, raw_ids: pd.Series | np.ndarray | Sequence[Hashable], *, offset: int
    ) -> tuple[dict[Hashable, int], int]:
        """A renumbering rule's ids for one year: ``{raw id: id}``, next offset.

        The year's distinct raw ids, sorted, take ``offset + 1`` onwards.
        """

        if self.mode != _RENUMBER:
            raise ValueError("Only a renumbering pool-id rule numbers households.")
        raw = pd.Series(raw_ids).drop_duplicates().sort_values()
        mapping = {
            raw_id: offset + index + 1 for index, raw_id in enumerate(raw.tolist())
        }
        return mapping, offset + len(mapping)

    def ordinal(self, year: int, *, anchor_year: int) -> int:
        """A field rule's ordinal for ``year``: ``anchor_year - year``."""

        if self.mode != _FIELD or self.bound is None:
            raise ValueError("Only a field pool-id rule has year ordinals.")
        ordinal = int(anchor_year) - int(year)
        if ordinal < 0:
            raise ValueError(
                f"Source year {year} is newer than the anchor year {anchor_year}; "
                "a field pool-id rule mints older years only."
            )
        if ordinal >= self.bound:
            raise ValueError(
                f"Source year {year} is {ordinal} years before the anchor year "
                f"{anchor_year}; the pool-id field holds at most {self.bound - 1}."
            )
        return ordinal

    def pooled_ids(self, ids: np.ndarray, *, year: int, anchor_year: int) -> np.ndarray:
        """A field rule's ids for one year: unchanged for the anchor year."""

        ordinal = self.ordinal(year, anchor_year=anchor_year)
        values = np.asarray(ids)
        if ordinal == 0:
            return values
        assert self.mint is not None
        return np.asarray(self.mint(values, ordinal))
