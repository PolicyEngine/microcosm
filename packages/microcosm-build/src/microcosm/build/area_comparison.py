"""Compare a build's area totals with an independent table's: a report only.

A build can write a value on each record and also hold an independent total
for each area, for example a land value on each home and a stock table's
land by constituency. This module checks whether the records reproduce the
table's pattern: which areas hold more and which hold less. It compares
shares of the total over the areas compared, so the price basis of either
side does not matter. It uses two statistics: Spearman's rank correlation of
the two shares, and the largest ratio between an area's two shares, read
either way (so 1.25 and 0.8 both read 1.25).

An area enters the comparison only where at least ``floor`` distinct
carriers hold its observed total. The caller counts the carriers in its own
disclosure unit. The result counts the areas left out and never names them.

The thresholds are the caller's stated parameters. A threshold of None
measures its statistic and judges nothing. No statistic here refuses
anything: the result is a report, and a caller must not block on it.

Country-neutral: the areas, the totals, the carriers and the floor are the
caller's inputs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from microcosm.build.residual_land import rank_correlation

__all__ = [
    "AreaComparison",
    "AreaComparisonThresholds",
    "NO_THRESHOLDS",
    "STATUSES",
    "compare_area_totals",
]

#: ``not_evaluated``: fewer than two areas, or a constant share, so there is
#: no rank correlation. ``measured``: no threshold is stated. ``within`` and
#: ``outside``: every stated threshold holds, or one does not.
STATUSES = ("not_evaluated", "measured", "within", "outside")


@dataclass(frozen=True)
class AreaComparisonThresholds:
    """The stated thresholds: the lowest rank correlation and the largest
    share ratio that read ``within``. None states no threshold."""

    min_rank_correlation: float | None = None
    max_share_ratio: float | None = None

    def __post_init__(self) -> None:
        for name in ("min_rank_correlation", "max_share_ratio"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite or None.")
        if self.max_share_ratio is not None and self.max_share_ratio < 1.0:
            raise ValueError("max_share_ratio is read either way, so it is 1 or more.")


#: No threshold stated: every statistic is measured and none is judged.
NO_THRESHOLDS = AreaComparisonThresholds()


@dataclass(frozen=True)
class AreaComparison:
    """The comparison's counts and statistics. No area is named.

    ``areas_compared``: areas of the independent table with ``floor`` or
    more carriers. ``areas_below_floor``: areas of the table with fewer
    (none included). ``areas_only_observed``: areas with an observed total
    that the table does not hold. ``areas_one_side_zero``: compared areas
    whose share is zero on one side; the largest ratio leaves them out.
    """

    areas_compared: int
    areas_below_floor: int
    areas_only_observed: int
    areas_one_side_zero: int
    rank_correlation: float | None
    largest_share_ratio: float | None
    status: str
    floor: int
    thresholds: AreaComparisonThresholds

    def to_payload(self) -> dict[str, object]:
        return {
            "areas_compared": self.areas_compared,
            "areas_below_floor": self.areas_below_floor,
            "areas_only_observed": self.areas_only_observed,
            "areas_one_side_zero": self.areas_one_side_zero,
            "rank_correlation": self.rank_correlation,
            "largest_share_ratio": self.largest_share_ratio,
            "status": self.status,
            "floor": self.floor,
            "thresholds": {
                "min_rank_correlation": self.thresholds.min_rank_correlation,
                "max_share_ratio": self.thresholds.max_share_ratio,
            },
            "basis": "shares of the compared areas' total on each side",
            "report_only": True,
        }


def _finite_nonnegative(totals: Mapping[str, float], what: str) -> dict[str, float]:
    out = {str(area): float(value) for area, value in totals.items()}
    bad = [
        area for area, value in out.items() if not (math.isfinite(value) and value >= 0)
    ]
    if bad:
        raise ValueError(f"{what} must be finite and not negative in every area.")
    return out


def compare_area_totals(
    observed: Mapping[str, float],
    expected: Mapping[str, float],
    *,
    carriers: Mapping[str, int],
    floor: int,
    thresholds: AreaComparisonThresholds = NO_THRESHOLDS,
) -> AreaComparison:
    """Compare ``observed`` with ``expected`` area totals by their shares.

    ``carriers`` gives the distinct carriers of each observed total; an
    area without an entry has none. Only areas of ``expected`` with
    ``floor`` or more carriers are compared, and each side's shares are of
    its total over those areas.
    """

    if int(floor) < 1:
        raise ValueError("The floor must be a positive count.")
    floor = int(floor)
    observed = _finite_nonnegative(observed, "The observed totals")
    expected = _finite_nonnegative(expected, "The expected totals")
    held = {str(area): int(count) for area, count in carriers.items()}
    if any(count < 0 for count in held.values()):
        raise ValueError("A carrier count cannot be negative.")

    compared = sorted(area for area in expected if held.get(area, 0) >= floor)
    below = len(expected) - len(compared)
    only_observed = len(set(observed) - set(expected))
    first = np.array([observed.get(area, 0.0) for area in compared], dtype=float)
    second = np.array([expected[area] for area in compared], dtype=float)
    first_total, second_total = first.sum(), second.sum()
    if not (first_total > 0 and second_total > 0):
        first_share = np.zeros_like(first)
        second_share = np.zeros_like(second)
    else:
        first_share, second_share = first / first_total, second / second_total

    both = (first_share > 0) & (second_share > 0)
    one_side_zero = int(np.sum((first_share > 0) != (second_share > 0)))
    largest = None
    if both.any():
        ratio = first_share[both] / second_share[both]
        largest = float(np.max(np.maximum(ratio, 1.0 / ratio)))
    correlation = None
    if len(compared) >= 2 and np.ptp(first_share) > 0 and np.ptp(second_share) > 0:
        correlation = rank_correlation(first_share, second_share)

    if correlation is None:
        status = "not_evaluated"
    elif thresholds.min_rank_correlation is None and thresholds.max_share_ratio is None:
        status = "measured"
    else:
        holds = []
        if thresholds.min_rank_correlation is not None:
            holds.append(correlation >= thresholds.min_rank_correlation)
        if thresholds.max_share_ratio is not None:
            holds.append(largest is not None and largest <= thresholds.max_share_ratio)
        status = "within" if all(holds) else "outside"
    return AreaComparison(
        areas_compared=len(compared),
        areas_below_floor=below,
        areas_only_observed=only_observed,
        areas_one_side_zero=one_side_zero,
        rank_correlation=correlation,
        largest_share_ratio=largest,
        status=status,
        floor=floor,
        thresholds=thresholds,
    )
