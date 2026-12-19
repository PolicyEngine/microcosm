"""The County Files runner checks stored weights against the retained solve."""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build import us_annual_static_aging as aging
from microcosm.calibrate import weight_shift
from tools.us_annual_projection_weights import _weight_bounds, check_weights


def _check(
    projected,
    *,
    base=(1, 1),
    settings=None,
    bounds=None,
    shift=None,
    base_year=False,
    **limits,
):
    before, after = np.array(base, dtype=float), np.array(projected, dtype=float)
    households = pd.DataFrame({"state_fips": [1, 2], "county_fips_2023": [1001, 2001]})
    shares = aging.geography_share_drift(households, before, after)
    receipt = {"geography_shares": shares, "bounds": bounds}
    if shift is not None:
        receipt["weight_shift"] = shift
    evidence = {"household_weight": {}, "geography_shares": shares}
    failures = []
    check_weights(
        before,
        after,
        settings or {"max_weight_ratio": 5},
        None if base_year else receipt,
        {"max_state_share_change": 1, "max_county_share_change": 1, **limits},
        evidence,
        failures,
    )
    return evidence, failures


@pytest.mark.parametrize("minimum", [0.8, math.nextafter(0.8, 1)])
def test_kish_size_and_inclusive_floor(minimum):
    evidence, failures = _check(
        [1, 3], base=[2, 2], min_effective_sample_size_ratio=minimum
    )
    weights = evidence["household_weight"]
    assert weights["base_effective_sample_size"] == 2
    assert weights["effective_sample_size"] == 1.6
    assert weights["effective_sample_size_ratio"] == 0.8
    assert bool(failures) == (minimum > 0.8)
    assert weights["min_effective_sample_size_ratio"]["status"] == (
        "failed" if failures else "passed"
    )


@pytest.mark.parametrize(
    ("reported", "valid"),
    [(0.8 + 7e-10, True), (0.8 + 9e-10, False), (None, False), ("0.8", False)],
)
def test_receipt_ess_replay_uses_relative_error_even_without_a_floor(reported, valid):
    evidence, failures = _check(
        [1, 3], base=[2, 2], shift={"effective_sample_size_ratio": reported}
    )
    weights = evidence["household_weight"]
    assert weights["effective_sample_size_ratio"] == 0.8
    assert weights["reported_effective_sample_size_ratio"] == reported
    assert weights["min_effective_sample_size_ratio"]["status"] == "not_run"
    assert bool(failures) != valid
    if failures:
        assert "differs from receipt" in failures[0]


def test_malformed_weight_shift_cannot_hide_a_reported_ratio():
    with pytest.raises(ValueError, match="weight_shift"):
        _check([1, 1], shift=[{"effective_sample_size_ratio": 0.5}])


@pytest.mark.parametrize("limit", [1, math.nextafter(1, 0)])
def test_relative_drift_uses_each_states_own_share(limit):
    evidence, failures = _check(
        [2, 8], base=[1, 9], max_state_share_relative_change=limit
    )
    assert bool(failures) == (limit < 1)
    assert evidence["state_share_relative_change"] == {
        "state_fips": "1",
        "max_relative_change": 1,
        "status": "failed" if failures else "passed",
    }


@pytest.mark.parametrize("limit", [None, 0, -1, True, "5"])
def test_missing_or_invalid_fixed_cap_cannot_disable_the_check(limit):
    with pytest.raises(ValueError, match="maximum household weight ratio"):
        _weight_bounds({"max_weight_ratio": limit}, {})


def test_adam_has_no_ladder_margin():
    _, failures = _check([5, math.nextafter(5, 6)])
    assert len(failures) == 1 and "ratio exceeds" in failures[0]


@pytest.mark.parametrize("lower", [None, -1, True, "0.7", 3])
def test_fixed_raking_requires_a_valid_lower_bound(lower):
    with pytest.raises(ValueError, match="minimum household weight ratio"):
        _weight_bounds(
            {
                "raking_bounds": "fixed",
                "min_weight_ratio": lower,
                "max_weight_ratio": 2,
            },
            {},
        )


def test_clipped_weights_are_compared_as_products():
    settings = {
        "raking_bounds": "fixed",
        "min_weight_ratio": 0.7,
        "max_weight_ratio": 3.2,
    }
    lower, upper = 0.7 * 3, 3.2 * 3
    assert lower / 3 < 0.7 and upper / 3 > 3.2
    _, failures = _check(
        [lower, upper], base=[3, 3], settings=settings, max_weight_ratio_ceiling=3.2
    )
    assert not failures
    _, failures = _check(
        [math.nextafter(lower, 0), math.nextafter(upper, math.inf)],
        base=[3, 3],
        settings=settings,
    )
    assert len(failures) == 2


@pytest.mark.parametrize(
    ("name", "lower", "upper", "margin"),
    [("unbounded", 0.5, 2, 1e-12), ("box", 0.5, 2, 0), ("wide", 0.2, 5, 0)],
)
def test_ladder_allows_a_margin_only_for_the_unbounded_solve(
    name, lower, upper, margin
):
    settings = {"raking_bounds": "ladder", "max_weight_ratio": None}
    bounds = {
        "bounds": name,
        "box": [0.5, 2],
        "lower": 0 if name == "unbounded" else lower,
        "upper": None if name == "unbounded" else upper,
    }
    left, right = lower * (1 - margin), upper * (1 + margin)
    evidence, failures = _check([left, right], settings=settings, bounds=bounds)
    assert not failures
    weights = evidence["household_weight"]
    assert weights["min_weight_ratio"] == lower
    assert weights["max_weight_ratio"] == upper
    assert weights["bounds_margin"] == margin
    _, failures = _check(
        [math.nextafter(left, 0), math.nextafter(right, math.inf)],
        settings=settings,
        bounds=bounds,
    )
    assert len(failures) == 2
    with pytest.raises(ValueError, match="per-year raking bounds"):
        _weight_bounds(settings, {"bounds": None})


@pytest.mark.parametrize("limit", [5, math.nextafter(5, 0)])
def test_ceiling_checks_the_cap_even_if_no_household_reaches_it(limit):
    evidence, failures = _check([1, 1], max_weight_ratio_ceiling=limit)
    assert bool(failures) == (limit < 5)
    assert evidence["household_weight"]["max_weight_ratio_ceiling"]["status"] == (
        "failed" if failures else "passed"
    )


def test_ceiling_is_absolute_even_for_an_unbounded_solve():
    _, failures = _check(
        [1, math.nextafter(2, 3)],
        settings={"raking_bounds": "ladder"},
        bounds={"bounds": "unbounded", "box": [0.5, 2]},
        max_weight_ratio_ceiling=2,
    )
    assert len(failures) == 1 and "ceiling" in failures[0]


def test_base_has_no_projection_bounds_or_sample_size_floor():
    evidence, failures = _check(
        [1, 1],
        base_year=True,
        min_effective_sample_size_ratio=2,
        max_weight_ratio_ceiling=0,
    )
    assert not failures
    weights = evidence["household_weight"]
    assert weights["effective_sample_size_ratio"] == 1
    assert weights["min_effective_sample_size_ratio"]["status"] == "not_run"
    assert weights["max_weight_ratio_ceiling"]["status"] == "not_run"


@settings(deadline=None)
@given(st.floats(0.01, 5), st.floats(0.01, 5), st.booleans())
def test_unset_weight_limits_do_not_reject_permitted_shifts(first, second, with_shift):
    base, projected = np.ones(2), np.array([first, second])
    shift = weight_shift(base, projected).to_dict() if with_shift else None
    evidence, failures = _check(projected, base=base, shift=shift)
    assert not failures
    weights = evidence["household_weight"]
    if with_shift:
        assert (
            weights["reported_effective_sample_size_ratio"]
            == weights["effective_sample_size_ratio"]
        )
    assert weights["min_effective_sample_size_ratio"]["status"] == "not_run"
    assert weights["max_weight_ratio_ceiling"]["status"] == "not_run"
    assert evidence["state_share_relative_change"]["status"] == "not_run"
