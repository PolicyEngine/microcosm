"""Age each record's money from its own year to one target year (microcosm#1765).

A pool of several survey years holds records whose money columns are in
different years' money. This module moves every record to one year, record by
record: each mapped column of a row is multiplied by the ratio of its series'
value in the target year to its value in the row's own year. It is the index
branch of :func:`microcosm.calibrate.static_aging.static_aging` ("a column that
follows a per-person rate or a price index gets the index ratio"), applied per
record at the record's own year. No weight enters, so one record ages the
same whatever else the pool holds.

The country declares the series and which column follows which
(:class:`RecordAgingDeclaration`). A column may follow one series, or one
series per value of a key column (:class:`KeyedSeries`; rent by tenure, say).
Every other column of the table must be declared exempt (ages, hours, codes,
flags, dates, ids), so no money column is left unaged by accident. A series
from :attr:`SeriesProjection.totals` is refused: a national total grows with
the population, so its ratio cannot age one record.

Rows already in the target year are not touched, so they stay bit-identical,
and a table whose rows are all in the target year comes back unchanged. Rows
newer than the target year age back down. The receipt
(:class:`AgingReceipt`) gives each column's series and each (series, year)
factor; it holds no row count. Every refusal names columns, series, years and
declared keys only, never a value of a record.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.calibrate.static_aging import SeriesProjection
from microcosm.frame import copy_for_pandas_writes

__all__ = [
    "AgingReceipt",
    "KeyedSeries",
    "RecordAgingDeclaration",
    "age_records",
]


@dataclass(frozen=True)
class KeyedSeries:
    """One series per value of a key column.

    ``series_by_key`` maps each value of ``key_column``, written as text, to
    the series rows with that value follow. A row whose key is not mapped is
    refused.
    """

    key_column: str
    series_by_key: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.key_column:
            raise ValueError("A keyed series needs a key column.")
        if not self.series_by_key:
            raise ValueError(
                f"Keyed series on {self.key_column!r} maps no key to a series."
            )
        object.__setattr__(
            self,
            "series_by_key",
            MappingProxyType(
                {str(key): str(name) for key, name in self.series_by_key.items()}
            ),
        )

    @property
    def series_names(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.series_by_key.values())))


def _series_names(rule: str | KeyedSeries) -> tuple[str, ...]:
    if isinstance(rule, KeyedSeries):
        return rule.series_names
    return (rule,)


@dataclass(frozen=True)
class RecordAgingDeclaration:
    """Which series each column follows, and which columns never age."""

    series: SeriesProjection
    column_series: Mapping[str, str | KeyedSeries]
    exempt: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "column_series", MappingProxyType(dict(self.column_series))
        )
        object.__setattr__(self, "exempt", frozenset(self.exempt))
        both = sorted(set(self.column_series) & self.exempt)
        if both:
            raise ValueError(f"Columns {both} are both aged and exempt.")
        totals: set[str] = set()
        missing: set[str] = set()
        for rule in self.column_series.values():
            if not isinstance(rule, str | KeyedSeries):
                raise TypeError(
                    "A column follows a series name or a KeyedSeries, not "
                    f"{type(rule).__name__}."
                )
            for name in _series_names(rule):
                if name in self.series.totals:
                    totals.add(name)
                elif name not in self.series.indices:
                    missing.add(name)
        if totals:
            raise ValueError(
                f"Series {sorted(totals)} are national totals; a total grows with "
                "the population, so it cannot age one record. Declare a per-head "
                "or price index instead."
            )
        if missing:
            raise ValueError(
                f"Series {sorted(missing)} are not among the declaration's indices."
            )
        keyed = {
            rule.key_column
            for rule in self.column_series.values()
            if isinstance(rule, KeyedSeries)
        }
        aged_keys = sorted(keyed & set(self.column_series))
        if aged_keys:
            raise ValueError(f"Key columns {aged_keys} cannot themselves be aged.")


@dataclass(frozen=True)
class AgingReceipt:
    """What one call aged: each column's series, each (series, year) factor."""

    to_year: int
    years: tuple[int, ...]
    column_series: Mapping[str, str | Mapping[str, str]]
    factors: Mapping[str, Mapping[int, float]]

    def as_dict(self) -> dict[str, object]:
        """The receipt as plain JSON-ready data."""

        return {
            "to_year": self.to_year,
            "years": list(self.years),
            "column_series": {
                column: (rule if isinstance(rule, str) else dict(rule))
                for column, rule in sorted(self.column_series.items())
            },
            "factors": {
                name: {str(year): factor for year, factor in sorted(by_year.items())}
                for name, by_year in sorted(self.factors.items())
            },
        }


def _row_years(years: object, n_rows: int) -> np.ndarray:
    values = np.asarray(years)
    if values.shape != (n_rows,):
        raise ValueError(
            f"Record aging needs one year per row: {n_rows} rows, years of shape "
            f"{values.shape}."
        )
    if values.dtype.kind not in "iu":
        raise TypeError(f"Record years must be integers, not {values.dtype}.")
    return values.astype(np.int64, copy=False)


def _factor(series: SeriesProjection, name: str, year: int, to_year: int) -> float:
    try:
        start = series.value(name, year)
        end = series.value(name, to_year)
    except KeyError as error:
        raise ValueError(
            f"Series {name!r} has no value for {year} or {to_year}."
        ) from error
    if start <= 0.0 or end <= 0.0:
        raise ValueError(
            f"Series {name!r} must be positive at {year} and {to_year} to age a record."
        )
    factor = end / start
    if not np.isfinite(factor):
        raise ValueError(f"Series {name!r} gives no finite factor from {year}.")
    return factor


def age_records(
    table: pd.DataFrame,
    *,
    years: object,
    to_year: int,
    declaration: RecordAgingDeclaration,
) -> tuple[pd.DataFrame, AgingReceipt]:
    """Age every mapped column of ``table`` from each row's year to ``to_year``.

    ``years`` gives each row's own year, aligned with the table's rows. A
    column the declaration maps but the table lacks is skipped, so one
    declaration can cover several tables. A column of the table that is
    neither mapped nor exempt is refused.
    """

    row_years = _row_years(years, len(table))
    target = int(to_year)
    unknown = [
        str(column)
        for column in table.columns
        if column not in declaration.column_series and column not in declaration.exempt
    ]
    if unknown:
        raise ValueError(
            f"Columns {sorted(unknown)} are neither aged nor exempt; declare each "
            "one, so no money column is left unaged by accident."
        )
    present = {
        column: rule
        for column, rule in declaration.column_series.items()
        if column in table.columns
    }
    for column, rule in present.items():
        if isinstance(rule, KeyedSeries) and rule.key_column not in table.columns:
            raise ValueError(
                f"Column {column!r} follows a series keyed on {rule.key_column!r}, "
                "which the table lacks."
            )
        if table[column].dtype.kind not in "iuf":
            raise TypeError(
                f"Column {column!r} follows a series but is {table[column].dtype}, "
                "not a number."
            )

    distinct_years = tuple(sorted(int(year) for year in np.unique(row_years)))
    factors: dict[str, dict[int, float]] = {}
    column_series: dict[str, str | Mapping[str, str]] = {
        column: (rule if isinstance(rule, str) else dict(rule.series_by_key))
        for column, rule in present.items()
    }
    to_age = row_years != target
    if not to_age.any():
        return table, AgingReceipt(target, distinct_years, column_series, factors)

    result = copy_for_pandas_writes(table)
    for column, rule in present.items():
        values = result[column].to_numpy(dtype=np.float64, copy=True)
        if isinstance(rule, KeyedSeries):
            keys = result[rule.key_column].astype(str).to_numpy()
            unmapped = sorted(set(keys[to_age]) - set(rule.series_by_key))
            if unmapped:
                raise ValueError(
                    f"Column {column!r}: key value(s) {unmapped} of "
                    f"{rule.key_column!r} map to no series."
                )
            names = np.array([rule.series_by_key.get(key, "") for key in keys])
        else:
            names = np.full(len(result), rule, dtype=object)
        for name in sorted(set(names[to_age])):
            for year in sorted(set(row_years[to_age & (names == name)].tolist())):
                factor = factors.setdefault(name, {}).get(year)
                if factor is None:
                    factor = _factor(declaration.series, name, year, target)
                    factors[name][year] = factor
                rows = to_age & (names == name) & (row_years == year)
                values[rows] = values[rows] * factor
        if result[column].dtype.kind == "f":
            result[column] = values.astype(result[column].dtype, copy=False)
        else:
            result[column] = values
    return result, AgingReceipt(target, distinct_years, column_series, factors)
