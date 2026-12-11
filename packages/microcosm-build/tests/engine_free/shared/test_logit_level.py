"""One logit shift levels probabilities to any reachable total (microcosm#2040)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from microcosm.build.logit_level import logit_level

_PROBABILITY = st.one_of(
    st.just(0.0),
    st.just(1.0),
    st.floats(min_value=1e-9, max_value=1.0 - 1e-9),
)
_WEIGHT = st.floats(min_value=0.0, max_value=1e4)


@st.composite
def _levels(draw):
    """Probabilities, weights and a total as a fraction of the reachable range."""

    rows = draw(st.integers(min_value=1, max_value=40))
    probabilities = draw(st.lists(_PROBABILITY, min_size=rows, max_size=rows))
    weights = draw(st.lists(_WEIGHT, min_size=rows, max_size=rows))
    fraction = draw(st.floats(min_value=1e-3, max_value=1.0 - 1e-3))
    return probabilities, weights, fraction


#: A licence-like case: a gate's probabilities among households without a free
#: licence, above the published share on average, levelled down to it.
_LICENCE_CASE = (
    [0.55, 0.62, 0.70, 0.76, 0.81, 0.85, 0.88, 0.91, 0.93, 0.95],
    [900.0, 1100.0, 1000.0, 950.0, 1050.0, 1000.0, 980.0, 1020.0, 990.0, 1010.0],
    0.7841,
)
#: Records the shift cannot move: certain, impossible and weightless ones.
_FIXED_RECORDS_CASE = ([1.0, 0.0, 0.3, 0.6, 0.9], [5.0, 7.0, 0.0, 2.0, 3.0], 0.5)


@example(case=_LICENCE_CASE)
@example(case=_FIXED_RECORDS_CASE)
@given(case=_levels())
def test_one_logit_shift_meets_any_reachable_total(case) -> None:
    """For any probabilities, weights and total strictly inside the reachable
    range, the levelled probabilities' weighted sum is the total; records at
    zero or one keep their probability; the shift keeps the records' order
    and moves the way the total asks; and the shift is the one common amount
    added to every movable record's log-odds."""

    probabilities, weights, fraction = case
    p = np.asarray(probabilities)
    w = np.asarray(weights)
    movable = (p > 0.0) & (p < 1.0)
    certain = float(w[p == 1.0].sum())
    possible = certain + float(w[movable].sum())
    if possible - certain <= 1e-6 * max(1.0, possible):
        return
    total = certain + fraction * (possible - certain)
    level = logit_level(p, w, total)

    assert level.total == pytest.approx(total, rel=1e-9, abs=1e-9 * possible)
    assert float(np.dot(w, level.probabilities)) == pytest.approx(level.total)
    np.testing.assert_array_equal(level.probabilities[~movable], p[~movable])
    order = np.argsort(p[movable], kind="stable")
    assert (np.diff(level.probabilities[movable][order]) >= 0.0).all()
    current = float(np.dot(w, p))
    if total > current:
        assert level.shift >= 0.0
    elif total < current:
        assert level.shift <= 0.0
    # Read back where both probabilities keep their precision in log-odds.
    q, unshifted = level.probabilities[movable], p[movable]
    inner = (np.minimum(q, unshifted) > 1e-6) & (np.maximum(q, unshifted) < 1 - 1e-6)
    after, before = q[inner], unshifted[inner]
    shifts = (np.log(after) - np.log1p(-after)) - (np.log(before) - np.log1p(-before))
    np.testing.assert_allclose(shifts, level.shift, rtol=1e-6, atol=1e-6)


@example(case=_LICENCE_CASE, other=0.9)
@given(case=_levels(), other=st.floats(min_value=1e-3, max_value=1.0 - 1e-3))
def test_a_higher_total_never_unflags_a_record(case, other) -> None:
    """At fixed uniforms, a record drawn at or above one minus its levelled
    probability is still drawn so at any higher total: raising the level only
    adds records, so a published total moves the fewest draws it can."""

    probabilities, weights, fraction = case
    p = np.asarray(probabilities)
    w = np.asarray(weights)
    movable = (p > 0.0) & (p < 1.0)
    certain = float(w[p == 1.0].sum())
    span = float(w[movable].sum())
    if span <= 1e-6 * max(1.0, certain + span):
        return
    low, high = sorted((fraction, other))
    lower = logit_level(p, w, certain + low * span).probabilities
    higher = logit_level(p, w, certain + high * span).probabilities
    assert (higher >= lower - 1e-15).all()
    uniforms = np.random.default_rng(len(p)).random(len(p))
    assert ((uniforms >= 1.0 - lower) <= (uniforms >= 1.0 - higher)).all()


def test_unreachable_totals_and_bad_inputs_are_refused() -> None:
    """A total at or beyond the mass the model makes certain or possible has
    no finite shift, and malformed inputs are refused; the input's own total
    is met by no shift at all."""

    p = np.array([1.0, 0.25, 0.5, 0.0])
    w = np.array([2.0, 1.0, 1.0, 3.0])
    for total in (2.0, 1.0, 4.0, 4.5):
        with pytest.raises(ValueError, match="no finite logit shift"):
            logit_level(p, w, total)
    assert logit_level(p, w, float(np.dot(w, p))).shift == 0.0
    with pytest.raises(ValueError, match="one probability and one weight"):
        logit_level(p, w[:2], 2.5)
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        logit_level(np.array([0.5, 1.5]), np.ones(2), 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        logit_level(np.array([0.5, 0.5]), np.array([1.0, -1.0]), 0.5)
    with pytest.raises(ValueError, match="total must be finite"):
        logit_level(p, w, float("nan"))
