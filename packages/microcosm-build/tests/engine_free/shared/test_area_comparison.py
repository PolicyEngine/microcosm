"""The shared area comparison: shares, a floor, and a report that refuses nothing.

Properties on invented areas: the statistics read shares, so scaling either
side changes none of them; the largest ratio reads either way, so swapping
the sides changes neither statistic; every area of the independent table is
either compared or below the floor; and a stated threshold only labels the
result.
"""

from __future__ import annotations

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from microcosm.build.area_comparison import (
    NO_THRESHOLDS,
    STATUSES,
    AreaComparisonThresholds,
    compare_area_totals,
)


@st.composite
def _areas(draw):
    names = draw(
        st.lists(
            st.text("ABCDEFGH", min_size=1, max_size=3),
            min_size=1,
            max_size=12,
            unique=True,
        )
    )
    total = st.one_of(st.just(0.0), st.floats(1.0, 1e9))
    observed = {name: draw(total) for name in names}
    expected = {name: draw(total) for name in names}
    carriers = {name: draw(st.integers(0, 40)) for name in names}
    return observed, expected, carriers


@settings(max_examples=200, deadline=None)
@given(areas=_areas(), floor=st.integers(1, 10), scale=st.floats(1e-3, 1e3))
def test_the_statistics_read_shares_and_every_area_is_counted(
    areas, floor, scale
) -> None:
    observed, expected, carriers = areas
    result = compare_area_totals(observed, expected, carriers=carriers, floor=floor)
    assert result.areas_compared + result.areas_below_floor == len(expected)
    assert result.areas_compared == sum(
        1 for area in expected if carriers.get(area, 0) >= floor
    )
    assert result.status in STATUSES
    assert result.status in {"measured", "not_evaluated"}
    assert (result.status == "not_evaluated") == (result.rank_correlation is None)
    if result.largest_share_ratio is not None:
        assert result.largest_share_ratio >= 1.0
    if result.rank_correlation is not None:
        assert -1.0 - 1e-12 <= result.rank_correlation <= 1.0 + 1e-12

    scaled = compare_area_totals(
        {area: value * scale for area, value in observed.items()},
        expected,
        carriers=carriers,
        floor=floor,
    )
    assert scaled.areas_compared == result.areas_compared
    for name in ("rank_correlation", "largest_share_ratio"):
        first, second = getattr(result, name), getattr(scaled, name)
        if first is not None and second is not None:
            assert second == pytest.approx(first, rel=1e-6, abs=1e-9)

    # With every area carried, the two sides are interchangeable.
    swapped = compare_area_totals(
        expected, observed, carriers=dict.fromkeys(observed, floor), floor=floor
    )
    straight = compare_area_totals(
        observed, expected, carriers=dict.fromkeys(observed, floor), floor=floor
    )
    for name in ("rank_correlation", "largest_share_ratio"):
        first, second = getattr(straight, name), getattr(swapped, name)
        assert (first is None) == (second is None)
        if first is not None:
            assert second == pytest.approx(first, rel=1e-9)


@settings(max_examples=100, deadline=None)
@given(
    areas=_areas(),
    correlation=st.one_of(st.none(), st.floats(-1.0, 1.0)),
    ratio=st.one_of(st.none(), st.floats(1.0, 10.0)),
)
def test_a_stated_threshold_only_labels_the_result(areas, correlation, ratio) -> None:
    observed, expected, carriers = areas
    thresholds = AreaComparisonThresholds(
        min_rank_correlation=correlation, max_share_ratio=ratio
    )
    plain = compare_area_totals(observed, expected, carriers=carriers, floor=3)
    judged = compare_area_totals(
        observed, expected, carriers=carriers, floor=3, thresholds=thresholds
    )
    assert judged.rank_correlation == plain.rank_correlation
    assert judged.largest_share_ratio == plain.largest_share_ratio
    assume(plain.rank_correlation is not None)
    if correlation is None and ratio is None:
        assert judged.status == "measured"
        return
    holds = (correlation is None or plain.rank_correlation >= correlation) and (
        ratio is None
        or (
            plain.largest_share_ratio is not None and plain.largest_share_ratio <= ratio
        )
    )
    assert judged.status == ("within" if holds else "outside")
    assert judged.to_payload()["report_only"] is True


def test_an_area_below_the_floor_is_left_out_and_counted() -> None:
    result = compare_area_totals(
        {"a": 10.0, "b": 20.0, "c": 30.0, "d": 5.0},
        {"a": 10.0, "b": 20.0, "c": 40.0, "e": 1.0},
        carriers={"a": 3, "b": 4, "c": 9, "d": 7},
        floor=3,
    )
    assert result.areas_compared == 3
    assert result.areas_below_floor == 1
    assert result.areas_only_observed == 1
    assert result.rank_correlation == pytest.approx(1.0)
    assert result.thresholds == NO_THRESHOLDS
    payload = result.to_payload()
    assert set(payload) == {
        "areas_compared",
        "areas_below_floor",
        "areas_only_observed",
        "areas_one_side_zero",
        "rank_correlation",
        "largest_share_ratio",
        "status",
        "floor",
        "thresholds",
        "basis",
        "report_only",
    }


@pytest.mark.parametrize(
    ("observed", "carriers", "floor"),
    [
        ({"a": -1.0}, {"a": 3}, 3),
        ({"a": float("nan")}, {"a": 3}, 3),
        ({"a": 1.0}, {"a": -1}, 3),
        ({"a": 1.0}, {"a": 3}, 0),
    ],
)
def test_inputs_that_are_not_totals_are_refused(observed, carriers, floor) -> None:
    with pytest.raises(ValueError):
        compare_area_totals(observed, {"a": 1.0}, carriers=carriers, floor=floor)


def test_a_ratio_threshold_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="either way"):
        AreaComparisonThresholds(max_share_ratio=0.5)
