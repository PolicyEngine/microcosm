"""Put a tax unit's total on the people whose return it is (microcosm#2105).

A tax return reports the head's and spouse's amounts. When a model draws a
return's total for a tax unit, that total belongs to those two people, and a
dependent's own income is no part of it. The functions here read each person's
role, name the filers, and split a unit total among them.

Every result depends on which rows are given, never on their order: a unit's
carrier comes from its declared roles, and a unit with nobody to hold a total
leaves it unplaced and counted instead of putting it on whoever is listed
first.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "TAX_UNIT_ROLES",
    "TAX_UNIT_ROLE_COLUMN",
    "DroppedUnitTotals",
    "UnitTotalSplit",
    "dropped_unit_totals",
    "split_by_weights",
    "split_unit_totals",
    "tax_unit_carrier_mask",
    "tax_unit_filer_mask",
    "tax_unit_role_rank",
]

#: The person column that declares each member's role in the tax unit.
TAX_UNIT_ROLE_COLUMN = "tax_unit_role_input"
#: The declared roles, in the order a unit's carrier is chosen.
TAX_UNIT_ROLES = ("HEAD", "SPOUSE", "DEPENDENT")
_HEAD_RANK, _SPOUSE_RANK, _DEPENDENT_RANK = range(len(TAX_UNIT_ROLES))


@dataclass(frozen=True)
class DroppedUnitTotals:
    """Drawn totals of one output that nobody in the unit could hold.

    ``weighted_total`` is the weighted sum of the dropped totals, in dollars
    for an amount and in people for a flag. ``weighted_absolute_total`` sums
    their sizes, because dropped gains and losses offset in the first.
    """

    units: int
    weighted_total: float
    weighted_absolute_total: float

    def __add__(self, other: DroppedUnitTotals) -> DroppedUnitTotals:
        """Join the records of two separate sets of units."""

        return DroppedUnitTotals(
            units=self.units + other.units,
            weighted_total=self.weighted_total + other.weighted_total,
            weighted_absolute_total=(
                self.weighted_absolute_total + other.weighted_absolute_total
            ),
        )


@dataclass(frozen=True)
class UnitTotalSplit:
    """Each row's part of its unit's total, and the totals nobody could hold."""

    amounts: np.ndarray
    dropped: DroppedUnitTotals


def tax_unit_role_rank(roles: Any) -> np.ndarray:
    """Return 0 for HEAD, 1 for SPOUSE and 2 for DEPENDENT.

    Roles may be text or bytes, in any case.

    Raises:
        ValueError: If a role is missing or is none of the three.
    """

    values = np.asarray(roles, dtype=object)
    if values.ndim != 1:
        raise ValueError(f"{TAX_UNIT_ROLE_COLUMN} must be one value per person.")
    codes, distinct = pd.factorize(values)
    rank_by_role = {role: rank for rank, role in enumerate(TAX_UNIT_ROLES)}
    distinct_ranks = np.asarray(
        [rank_by_role.get(_role_text(value), -1) for value in distinct],
        dtype=np.int8,
    )
    ranks = np.full(len(values), -1, dtype=np.int8)
    present = codes >= 0
    ranks[present] = distinct_ranks[codes[present]]
    if (ranks < 0).any():
        unknown = sorted(
            {
                repr(value)
                for value, rank in zip(distinct, distinct_ranks, strict=True)
                if rank < 0
            }
        )
        raise ValueError(
            f"{TAX_UNIT_ROLE_COLUMN} is missing on {int((~present).sum())} "
            f"person(s) and unknown on {int(((ranks < 0) & present).sum())} "
            f"{unknown[:5]}; every person needs one of {list(TAX_UNIT_ROLES)} "
            "before a tax unit's total can be read or placed (microcosm#2105)."
        )
    return ranks


def _role_text(value: object) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value.upper() if isinstance(value, str) else None


def tax_unit_filer_mask(roles: Any) -> np.ndarray:
    """Mark the people whose return it is: each unit's HEAD and SPOUSE."""

    return tax_unit_role_rank(roles) < _DEPENDENT_RANK


def tax_unit_carrier_mask(
    unit_ids: Any,
    roles: Any,
    *,
    allowed: Any | None = None,
) -> np.ndarray:
    """Mark the one person who carries a total nobody has a share of.

    The carrier is the unit's HEAD, else its SPOUSE, among the ``allowed``
    rows (all rows by default). A dependent never carries, so a unit with no
    allowed filer has no carrier.

    Raises:
        ValueError: If a role is missing or unknown, or a unit has two heads
            or two spouses, which would leave the choice to row order.
    """

    ranks = tax_unit_role_rank(roles)
    codes, unit_count = _unit_codes(unit_ids, rows=len(ranks))
    for role_rank in (_HEAD_RANK, _SPOUSE_RANK):
        members = np.bincount(codes[ranks == role_rank], minlength=unit_count)
        if (members > 1).any():
            raise ValueError(
                f"{TAX_UNIT_ROLE_COLUMN} names more than one "
                f"{TAX_UNIT_ROLES[role_rank]} in {int((members > 1).sum())} tax "
                "unit(s), so no one person carries the unit's total "
                "(microcosm#2105)."
            )
    eligible = ranks < _DEPENDENT_RANK
    if allowed is not None:
        eligible &= _row_mask(allowed, rows=len(ranks), label="allowed")
    best = np.full(unit_count, _DEPENDENT_RANK, dtype=np.int8)
    np.minimum.at(best, codes[eligible], ranks[eligible])
    return eligible & (ranks == best[codes])


def split_by_weights(unit_ids: Any, unit_amount: Any, *weights: Any) -> np.ndarray:
    """Split a unit's amount, repeated on each of its rows, by weights.

    A unit uses the first of ``weights`` that is positive for any of its rows.
    A unit with no positive weight gets 0 on every row; the caller decides
    whether that is right or an amount it has to report. A missing weight
    reads as zero, and a negative one is refused.
    """

    amount = _numbers(unit_amount, label="unit amount")
    codes, unit_count = _unit_codes(unit_ids, rows=len(amount))
    weight, weight_sum = _first_positive_weight(codes, unit_count, weights)
    return _shares_of(amount, weight, weight_sum)


def split_unit_totals(
    unit_ids: Any,
    roles: Any,
    *,
    totals: pd.Series,
    unit_weights: pd.Series,
    own: Any,
    allowed: Any,
    basis: Any | None = None,
    superset: Any | None = None,
    nonnegative: bool = False,
    all_members: bool = False,
) -> UnitTotalSplit:
    """Split each unit's drawn total among the people who may hold it.

    The holders are the unit's HEAD and SPOUSE among the ``allowed`` rows, or
    every allowed row with ``all_members`` (an amount paid for a student, say).
    A unit uses the first of these weights that is positive for any holder:

    1. the size of the holder's own amount where it has the total's sign;
    2. the size of the holder's own amount;
    3. the holder's ``basis``;
    4. its carrier: HEAD, else SPOUSE.

    So nobody receives an amount of the opposite sign to the total, or more
    than the total. Where every holder's own amount has the total's sign, this
    is the plain split by own amounts. ``nonnegative`` reads a negative own
    amount as zero, for an output that cannot be one. A missing own amount or
    basis reads as zero, and so does a negative basis.

    An output that is part of another amount follows that amount instead: with
    ``superset``, the one weight is the size of the holder's superset, a loss
    included. A unit whose holders have none of the superset has nobody to
    hold a part of it, so its total is dropped.

    Args:
        unit_ids: Each row's tax unit.
        roles: Each row's declared tax-unit role.
        totals: Drawn totals, indexed by tax unit. A row whose unit has no
            total gets 0.
        unit_weights: Survey weights, indexed by tax unit, for the record of
            dropped totals.
        own: Each row's own amount before the split.
        allowed: The rows this output may sit on.
        basis: A declared stand-in for shares, where nobody has an own amount.
        superset: Each row's signed amount that this output is part of. It
            replaces all four weights.
        nonnegative: Whether the output cannot be negative.
        all_members: Whether dependents may hold the output too.

    Returns:
        Each row's amount, 0 for everyone who isn't a holder, and the nonzero
        totals of units where nobody could hold one.
    """

    ranks = tax_unit_role_rank(roles)
    rows = len(ranks)
    codes, unit_count = _unit_codes(unit_ids, rows=rows)
    allowed_rows = _row_mask(allowed, rows=rows, label="allowed")
    holders = allowed_rows if all_members else allowed_rows & (ranks < _DEPENDENT_RANK)
    carriers = tax_unit_carrier_mask(unit_ids, roles, allowed=allowed_rows)

    if not totals.index.is_unique:
        raise ValueError("Unit totals must name each tax unit once.")
    total_values = _numbers(totals, label="unit total", missing_is_zero=False)
    position = totals.index.get_indexer(np.asarray(unit_ids))
    has_total = position >= 0
    row_total = np.zeros(rows, dtype=np.float64)
    row_total[has_total] = total_values[position[has_total]]

    if superset is not None:
        candidates = [np.abs(_numbers(superset, label="superset", rows=rows))]
    else:
        own_amount = _numbers(own, label="own amount", rows=rows)
        if nonnegative:
            own_amount = np.clip(own_amount, 0.0, None)
        candidates = [
            np.clip(np.sign(row_total) * own_amount, 0.0, None),
            np.abs(own_amount),
        ]
        if basis is not None:
            candidates.append(
                np.clip(_numbers(basis, label="basis", rows=rows), 0.0, None)
            )
        candidates.append(carriers.astype(np.float64))
    weight, weight_sum = _first_positive_weight(
        codes, unit_count, [candidate * holders for candidate in candidates]
    )

    held = np.zeros(len(total_values), dtype=bool)
    held[position[has_total & (weight > 0.0)]] = True
    return UnitTotalSplit(
        amounts=_shares_of(row_total, weight, weight_sum),
        dropped=dropped_unit_totals(
            pd.Series(total_values, index=totals.index)[~held],
            unit_weights=unit_weights,
        ),
    )


def dropped_unit_totals(
    totals: pd.Series, *, unit_weights: pd.Series
) -> DroppedUnitTotals:
    """Count the units of ``totals`` that are not zero, and add them up.

    Both arguments are indexed by tax unit. Zeros are left out: a unit that
    drew nothing dropped nothing.
    """

    nonzero = totals[totals != 0.0]
    if not unit_weights.index.is_unique:
        raise ValueError("Unit weights must name each tax unit once.")
    weights = _numbers(
        unit_weights.reindex(nonzero.index),
        label="weight of a unit with a dropped total",
        missing_is_zero=False,
    )
    # fsum is exact, so the order of the units cannot move the record.
    weighted = weights * nonzero.to_numpy(dtype=np.float64)
    return DroppedUnitTotals(
        units=len(nonzero),
        weighted_total=math.fsum(weighted),
        weighted_absolute_total=math.fsum(np.abs(weighted)),
    )


def _first_positive_weight(
    codes: np.ndarray,
    unit_count: int,
    candidates: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return each row's weight and its unit's sum, from the first usable one."""

    weight = np.zeros(len(codes), dtype=np.float64)
    weight_sum = np.zeros(len(codes), dtype=np.float64)
    undecided = np.ones(len(codes), dtype=bool)
    for candidate in candidates:
        values = _numbers(candidate, label="split weight", rows=len(codes))
        if (values < 0.0).any():
            raise ValueError("Split weights must not be negative.")
        # Adding a unit's values in size order makes the rounded sum, and so
        # every share, independent of the order of the rows.
        order = np.argsort(values, kind="stable")
        sums = np.bincount(codes[order], weights=values[order], minlength=unit_count)[
            codes
        ]
        usable = undecided & (sums > 0.0)
        weight[usable] = values[usable]
        weight_sum[usable] = sums[usable]
        undecided &= ~usable
    return weight, weight_sum


def _shares_of(
    amount: np.ndarray, weight: np.ndarray, weight_sum: np.ndarray
) -> np.ndarray:
    # Multiply before dividing, as the split by own amounts always has, so a
    # split this module leaves alone keeps its exact values.
    return np.divide(
        amount * weight,
        weight_sum,
        out=np.zeros(len(amount), dtype=np.float64),
        where=weight > 0.0,
    )


def _unit_codes(unit_ids: Any, *, rows: int) -> tuple[np.ndarray, int]:
    codes, units = pd.factorize(np.asarray(unit_ids))
    if len(codes) != rows:
        raise ValueError(f"Got {len(codes)} tax-unit id(s) for {rows} row(s).")
    if (codes < 0).any():
        raise ValueError(f"{int((codes < 0).sum())} row(s) have no tax-unit id.")
    return codes, len(units)


def _row_mask(mask: Any, *, rows: int, label: str) -> np.ndarray:
    values = np.asarray(mask)
    if values.dtype != np.bool_ or values.shape != (rows,):
        raise ValueError(f"{label!r} must be one boolean per row.")
    return values


def _numbers(
    values: Any,
    *,
    label: str,
    rows: int | None = None,
    missing_is_zero: bool = True,
) -> np.ndarray:
    numbers = pd.to_numeric(pd.Series(values), errors="raise").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if rows is not None and len(numbers) != rows:
        raise ValueError(f"Got {len(numbers)} {label} value(s) for {rows} row(s).")
    if missing_is_zero:
        numbers = np.where(np.isnan(numbers), 0.0, numbers)
    if not np.isfinite(numbers).all():
        raise ValueError(f"Every {label} must be a finite number.")
    return numbers
