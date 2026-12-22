"""Band shares: effective sizes, merged runs and drifted splits (microcosm#1999).

Every record, weight and growth factor below is made up for the test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.band_shares import (
    BandSums,
    band_sums,
    drifted_shares,
    effective_size,
    merged_band_runs,
    shares,
)
from microcosm.calibrate.solve import effective_sample_size

_VALUE = st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False)
_POSITIVE = st.floats(
    min_value=1e-3, max_value=1e6, allow_nan=False, allow_infinity=False
)
_GROWTH = st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False)


@st.composite
def _banded_sample(draw: st.DrawFn) -> tuple[int, np.ndarray, dict[str, np.ndarray]]:
    band_count = draw(st.integers(min_value=1, max_value=8))
    size = draw(st.integers(min_value=1, max_value=60))
    index = np.asarray(
        draw(st.lists(st.integers(0, band_count - 1), min_size=size, max_size=size))
    )
    weight = np.asarray(draw(st.lists(_POSITIVE, min_size=size, max_size=size)))
    amount = np.asarray(draw(st.lists(_VALUE, min_size=size, max_size=size)))
    return band_count, index, {"count": weight, "amount": weight * amount}


@given(_banded_sample(), st.data())
@settings(max_examples=200, deadline=None)
def test_effective_size_of_any_run_is_the_kish_size_of_its_records(
    sample, data
) -> None:
    band_count, index, values = sample
    start = data.draw(st.integers(0, band_count - 1))
    stop = data.draw(st.integers(start + 1, band_count))
    inside = (index >= start) & (index < stop)
    for measure, weighted in values.items():
        sums = band_sums(index, weighted, band_count)
        assert sum(cell.records for cell in sums) == index.size
        assert math.isclose(
            sum(cell.total for cell in sums),
            math.fsum(weighted),
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        assert effective_size(sums[start:stop]) == pytest.approx(
            effective_sample_size(weighted[inside]), rel=1e-9, abs=1e-9
        ), measure


@given(_banded_sample(), st.floats(min_value=0.5, max_value=40.0))
@settings(max_examples=300, deadline=None)
def test_merged_runs_tile_the_bands_and_each_reaches_the_minimum(
    sample, minimum: float
) -> None:
    band_count, index, values = sample
    sums = {measure: band_sums(index, v, band_count) for measure, v in values.items()}
    # Refused exactly when all the bands together fall short.
    if any(effective_size(cells) < minimum for cells in sums.values()):
        with pytest.raises(ValueError, match="too thin"):
            merged_band_runs(sums, minimum)
        return
    runs = merged_band_runs(sums, minimum)
    assert runs[0][0] == 0 and runs[-1][1] == band_count
    assert all(start < stop for start, stop in runs)
    assert all(a[1] == b[0] for a, b in zip(runs, runs[1:], strict=False))
    for start, stop in runs:
        for cells in sums.values():
            assert effective_size(cells[start:stop]) >= minimum
    # Every run below the last is the shortest from its start that reaches
    # the minimum, so no band is merged further than it needs to be.
    for start, stop in runs[:-1]:
        if stop - start > 1:
            assert any(
                effective_size(cells[start : stop - 1]) < minimum
                for cells in sums.values()
            )


def test_merged_runs_fixed_examples() -> None:
    def equal(records: int) -> BandSums:
        return BandSums(records, float(records), float(records))

    # Effective sizes 5, 95, 263, 513: the first two bands join; the last
    # two close alone.
    cells = [equal(5), equal(95), equal(263), equal(513)]
    assert merged_band_runs({"count": cells}, 100) == ((0, 2), (2, 3), (3, 4))
    # A thin top band joins the run below it.
    cells = [equal(150), equal(120), equal(40)]
    assert merged_band_runs({"count": cells}, 100) == ((0, 1), (1, 3))
    # Every measure must reach the minimum: the amount holds the first run open.
    count = [equal(150), equal(150), equal(150)]
    amount = [BandSums(150, 150.0, 300.0), BandSums(150, 150.0, 150.0), equal(150)]
    assert merged_band_runs({"count": count, "amount": amount}, 100) == ((0, 2), (2, 3))
    # One dominant value drags the joined top run under the minimum, so it
    # joins the run below it again.
    dominant = BandSums(1, 1000.0, 1e6)
    cells = [equal(150), equal(150), dominant]
    runs = merged_band_runs({"amount": cells}, 1.0)
    assert runs == ((0, 1), (1, 2), (2, 3))
    with pytest.raises(ValueError, match="too thin"):
        merged_band_runs({"amount": cells}, 100)
    with pytest.raises(ValueError, match="too thin"):
        merged_band_runs({"count": [equal(5), equal(5)]}, 100)


@given(st.lists(_VALUE, min_size=1, max_size=12).filter(lambda v: math.fsum(v) > 0))
def test_shares_add_to_one_in_proportion(values: list[float]) -> None:
    result = shares(values)
    assert math.isclose(math.fsum(result), 1.0, abs_tol=1e-12)
    total = math.fsum(values)
    for value, share in zip(values, result, strict=True):
        assert share == pytest.approx(value / total, rel=1e-12, abs=1e-15)


@given(
    st.lists(st.tuples(_POSITIVE, _GROWTH), min_size=1, max_size=12),
    _GROWTH,
)
def test_drift_keeps_the_total_and_moves_the_split_by_relative_growth(
    pairs: list[tuple[float, float]], common: float
) -> None:
    base = shares([value for value, _ in pairs])
    growth = [g for _, g in pairs]
    moved = drifted_shares(base, growth)
    assert math.isclose(math.fsum(moved), 1.0, abs_tol=1e-12)
    # A common factor moves nothing; only relative growth moves the split.
    assert drifted_shares(base, [g * common for g in growth]) == pytest.approx(moved)
    assert drifted_shares(base, [common] * len(base)) == pytest.approx(base)
    for i in range(len(base)):
        for j in range(len(base)):
            if growth[i] > growth[j]:
                assert moved[i] / moved[j] >= base[i] / base[j] * (1 - 1e-12)


def test_refusals() -> None:
    with pytest.raises(ValueError, match="outside"):
        band_sums(np.array([0, 2]), np.array([1.0, 1.0]), 2)
    with pytest.raises(ValueError, match="zero or more"):
        band_sums(np.array([0, 1]), np.array([1.0, -1.0]), 2)
    with pytest.raises(ValueError, match="positive total"):
        shares([0.0, 0.0])
    with pytest.raises(ValueError, match="positive"):
        drifted_shares([0.5, 0.5], [1.0, 0.0])
    with pytest.raises(ValueError, match="same bands"):
        merged_band_runs({"a": [BandSums(1, 1.0, 1.0)], "b": []}, 1)
