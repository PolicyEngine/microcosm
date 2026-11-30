"""Synthetic properties of the State Pension split and its cell receipts."""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime import receipt_counts
from microcosm.build.uk_runtime.state_pension_split import (
    SharePrior,
    split_state_pension,
)

_PRIOR = SharePrior()
_CELL = ("70-79", "female", "single", "NEW", "above_cap")
_MONEY = st.integers(0, 3_000_000)
_RATE = st.integers(1, 32_000)
_WEIGHT = st.integers(1, 100_000)
_ROWS = st.lists(
    st.tuples(_MONEY, _RATE, _WEIGHT, st.sampled_from(("NONE", "BASIC", "NEW"))),
    min_size=1,
    max_size=25,
)
_RECIPIENTS = st.lists(
    st.tuples(st.integers(100, 3_000_000), _RATE, _WEIGHT, st.just("NEW")),
    min_size=3,
    max_size=25,
)


def _inputs(rows):
    annual, weekly, weight, kind = zip(*rows, strict=True)
    count = len(rows)
    return {
        "person_id": np.arange(500, 500 + count),
        "annual_total": np.asarray(annual) / 100.0,
        "cap_weekly": np.where(
            np.asarray(kind) == "NONE", np.nan, np.asarray(weekly) / 100
        ),
        "sp_type": np.asarray(kind),
        "cell_key": [_CELL] * count,
        "household_weight": np.asarray(weight) / 100.0,
        "source_household_id": np.arange(200, 200 + count),
    }


def _bounds(inputs, prior=_PRIOR):
    annual = inputs["annual_total"]
    annual_cap = np.where(inputs["sp_type"] == "NONE", 0.0, 52 * inputs["cap_weekly"])
    bound = np.minimum(annual, annual_cap)
    weight = inputs["household_weight"]
    return (
        math.fsum(weight * (annual - bound)),
        math.fsum(weight * (annual - prior.lower * bound)),
    )


@given(rows=_ROWS)
@example(rows=[(100, 0, 100, "NONE"), (0, 200, 100, "BASIC")])
def test_reconstruction_bounds_and_none(rows):
    inputs = _inputs(rows)
    minimum, maximum = _bounds(inputs)
    e1, e2, _ = split_state_pension(
        **inputs, targets={_CELL: minimum + 0.4 * (maximum - minimum)}
    )
    none = inputs["sp_type"] == "NONE"
    annual = inputs["annual_total"]
    weekly = np.where(none, 0.0, inputs["cap_weekly"])
    np.testing.assert_allclose(52 * (e1 * weekly + e2), annual, rtol=1e-9, atol=0)
    np.testing.assert_array_equal(e1[none], 0.0)
    np.testing.assert_array_equal(e2[none], annual[none] / 52)
    assert np.all((e1 >= 0.0) & (e1 <= 1.0))
    assert np.all(e2 >= 0.0)


@given(rows=_ROWS)
def test_unidentified_uses_all_flat_up_to_the_cap(rows):
    inputs = _inputs(rows)
    e1, e2, receipt = split_state_pension(**inputs)
    cap = 52 * inputs["cap_weekly"]
    active = inputs["sp_type"] != "NONE"
    annual = inputs["annual_total"]
    bound = np.minimum(annual[active], cap[active])
    np.testing.assert_array_equal(e1[active], bound / cap[active])
    np.testing.assert_array_equal(e2[active], (annual[active] - bound) / 52)
    assert "unidentified" in receipt[_CELL]["flags"]


@given(rows=_RECIPIENTS, data=st.data())
def test_row_order_and_person_keyed_draws(rows, data):
    # Repeat the same person and its source. Target the repeated person's
    # cell so the test exercises draws and weighted fitting after a shuffle.
    inputs = _inputs([*rows, rows[0]])
    inputs["person_id"][-1] = inputs["person_id"][0]
    inputs["source_household_id"][-1] = inputs["source_household_id"][0]
    minimum, maximum = _bounds(inputs)
    target = minimum + 0.6 * (maximum - minimum)
    e1, e2, receipt = split_state_pension(**inputs, targets={_CELL: target})
    assert (e1[0], e2[0]) == (e1[-1], e2[-1])

    order = list(data.draw(st.permutations(range(len(rows) + 1))))
    shuffled = {
        name: [values[i] for i in order] if name == "cell_key" else values[order]
        for name, values in inputs.items()
    }
    shuffled_e1, shuffled_e2, shuffled_receipt = split_state_pension(
        **shuffled, targets={_CELL: target}
    )
    np.testing.assert_array_equal(shuffled_e1, e1[order])
    np.testing.assert_array_equal(shuffled_e2, e2[order])
    assert shuffled_receipt == receipt

    # Check the draw against the same hash inputs used by PIP's helper.
    u = stable_identity_uniforms(
        inputs["person_id"], seed=0, salt="state_pension_flat_share"
    )
    scale = receipt[_CELL]["parameter"]
    shares = _PRIOR.lower + (1 - _PRIOR.lower) * np.minimum(1, scale * -np.log(u))
    cap = 52 * inputs["cap_weekly"]
    np.testing.assert_array_equal(
        e1, shares * np.minimum(inputs["annual_total"], cap) / cap
    )


@given(rows=_RECIPIENTS, fraction=st.integers(1, 999), lower=st.floats(0, 0.99))
def test_bisection_meets_reachable_targets_and_upper_bounds(rows, fraction, lower):
    inputs = _inputs(rows)
    prior = SharePrior(lower=lower)
    minimum, maximum = _bounds(inputs, prior)
    target = minimum + (maximum - minimum) * fraction / 1000

    for mode in ("targets", "upper_bounds"):
        _, e2, receipt = split_state_pension(
            **inputs, prior=prior, **{mode: {_CELL: target}}
        )
        entry = receipt[_CELL]
        assert entry["cpi_at_full_share"] == minimum
        assert entry["cpi_at_lowest_share"] == maximum
        assert entry["target"] == target
        assert entry["achieved"] == pytest.approx(target, rel=1e-12, abs=1e-9)
        assert math.fsum(inputs["household_weight"] * (52 * e2)) == pytest.approx(
            entry["achieved"], rel=1e-12, abs=1e-9
        )
        if mode == "upper_bounds":
            assert "upper_bound" in entry["flags"]
            assert entry["achieved"] <= target


@given(rows=_RECIPIENTS)
def test_bisection_accepts_endpoints_and_raises_outside_the_reachable_range(rows):
    inputs = _inputs(rows)
    minimum, maximum = _bounds(inputs)
    for target in (minimum, maximum):
        _, _, receipt = split_state_pension(**inputs, targets={_CELL: target})
        assert receipt[_CELL]["achieved"] == target

    too_high = np.nextafter(maximum, np.inf)
    with pytest.raises(ValueError, match="outside the reachable range"):
        split_state_pension(**inputs, targets={_CELL: too_high})
    _, _, receipt = split_state_pension(**inputs, upper_bounds={_CELL: too_high})
    assert receipt[_CELL]["achieved"] == maximum

    if minimum > 0:
        too_low = np.nextafter(minimum, 0.0)
        for mode in ("targets", "upper_bounds"):
            with pytest.raises(ValueError, match="outside the reachable range"):
                split_state_pension(**inputs, **{mode: {_CELL: too_low}})


@given(
    source_weights=st.lists(
        st.tuples(st.integers(1, 40), st.integers(0, 1)),
        min_size=1,
        max_size=60,
    )
)
@example(source_weights=[(1, 1), (1, 1), (2, 1), (3, 0)])
@example(source_weights=[(1, 1), (2, 1), (3, 1)])
def test_receipt_count_uses_distinct_source_support_and_the_shared_band(source_weights):
    sources, weights = zip(*source_weights, strict=True)
    inputs = _inputs([(2000, 100, 100, "NEW")] * len(sources))
    inputs["source_household_id"] = np.asarray(sources)
    inputs["household_weight"] = np.asarray(weights)
    minimum, maximum = _bounds(inputs)
    target = (minimum + maximum) / 2
    support = len({source for source, weight in source_weights if weight > 0})
    expected_band = receipt_counts.support_band(support)
    with patch.object(
        receipt_counts, "support_band", wraps=receipt_counts.support_band
    ) as band:
        _, e2, receipt = split_state_pension(**inputs, targets={_CELL: target})
        band.assert_called_once_with(support)

    entry = receipt[_CELL]
    assert entry["count"] == expected_band
    if support < receipt_counts.UK_DISCLOSURE_FLOOR:
        assert entry["flags"] == ["withheld"]
        assert all(
            entry[field] is None
            for field in (
                "parameter",
                "target",
                "achieved",
                "cpi_at_full_share",
                "cpi_at_lowest_share",
            )
        )
    else:
        assert entry["achieved"] == pytest.approx(target, rel=1e-12, abs=1e-9)
    assert math.fsum(inputs["household_weight"] * (52 * e2)) == pytest.approx(
        target, rel=1e-12, abs=1e-9
    )


def test_cells_fit_independently_and_none_stays_fixed():
    other = ("80-89", "male", "married", "BASIC", "below_cap")
    none = ("80-89", "male", "married", "NONE", "no_cap")
    inputs = _inputs(
        [(10_000, 200, 100, "NEW")] * 3
        + [(5200, 100, 100, "BASIC")]
        + [(5200, 0, 200, "NONE")] * 3
    )
    inputs["cell_key"] = [_CELL] * 3 + [other] + [none] * 3
    e1, e2, receipt = split_state_pension(**inputs, targets={_CELL: 25, none: 312})
    assert receipt[_CELL]["achieved"] == pytest.approx(25)
    assert receipt[other]["flags"] == ["unidentified", "withheld"]
    assert e2[3] == 0
    assert receipt[none]["achieved"] == 312
    assert receipt[none]["cpi_at_full_share"] == receipt[none]["cpi_at_lowest_share"]
    np.testing.assert_array_equal(e1[4:], 0.0)
    np.testing.assert_array_equal(e2[4:], 1.0)
