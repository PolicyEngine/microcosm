"""A credit counted against tax stops at each return's own tax."""

from __future__ import annotations

import numpy as np

from microcosm.build.us_runtime.reform_validation import _capped_weighted_total


class _Weighted(np.ndarray):
    """The parts of a weighted series that the report reads."""

    weights: np.ndarray


class _Returns:
    def __init__(self, **columns):
        self._columns = columns

    def calculate(self, name, period):
        assert period == 2024
        values = np.asarray(self._columns[name], dtype=float).view(_Weighted)
        values.weights = np.array([2.0, 3.0, 4.0, 5.0])
        return values


def test_the_cap_holds_for_each_return_before_the_weights() -> None:
    """Capping the totals would give 1,610 and no cap 2,870. A negative tax must
    not make the credit negative."""
    returns = _Returns(credit=[205, 205, 205, 205], tax=[0, 500, 40, -10])
    total = _capped_weighted_total(returns, "credit", "tax", 2024)
    assert total == 3 * 205 + 4 * 40
