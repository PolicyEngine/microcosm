"""Behavioral contracts for bounded generalized raking.

The solver returns the unique weights nearest the starting weights in KL
distance that meet every margin, within ratio bounds, or it raises. Each
test below checks one part of that sentence against an answer computed some
other way: a closed form, an independent primal solver, or a linear program.
"""

from __future__ import annotations

import math
import re
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import optimize, sparse

from microcosm.calibrate import (
    RakingConvergenceError,
    RakingError,
    RakingInfeasibleError,
    bounded_raking,
    kl_distance,
)
from microcosm.calibrate import raking as raking_module
from microcosm.calibrate.raking import DEFAULT_MARGIN_TOLERANCE


def _overlapping_problem(seed: int = 0, n: int = 12, k: int = 4):
    """Households holding persons in several cells, with feasible targets."""
    rng = np.random.default_rng(seed)
    matrix = rng.integers(0, 3, size=(n, k)).astype(float)
    matrix[np.arange(n), rng.integers(0, k, size=n)] += 1.0  # every row has support
    base = rng.uniform(0.5, 2.0, size=n)
    # Targets reached by a known positive weight vector, so they are feasible.
    reachable = base * rng.uniform(0.8, 1.25, size=n)
    return matrix, matrix.T @ reachable, base


def _primal(matrix, targets, base, lower, upper, scale=None):
    """The bounded KL problem solved directly in the primal (SLSQP).

    ``scale`` weights each record's distance term (``distance_scale``).
    """
    weight = base if scale is None else scale * base

    def objective(ratio):
        return float(np.sum(weight * (special_xlogy(ratio) - ratio + 1.0)))

    def gradient(ratio):
        return weight * np.log(ratio)

    constraints = {
        "type": "eq",
        "fun": lambda ratio: (matrix.T @ (base * ratio) - targets) / targets,
        "jac": lambda ratio: (matrix.T * base) / targets[:, None],
    }
    result = optimize.minimize(
        objective,
        x0=np.ones_like(base),
        jac=gradient,
        bounds=[(max(lower, 1e-12), upper if math.isfinite(upper) else None)]
        * len(base),
        constraints=[constraints],
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    assert result.success, result.message
    return base * result.x


def special_xlogy(ratio):
    return ratio * np.log(ratio)


def _assert_kkt(result, matrix, base, lower=0.0, upper=math.inf) -> None:
    """The optimality certificate of the bounded KL problem.

    With ``u = X lambda``: an interior record has ``log(w / d) = u``, a record
    held at the lower bound has ``u <= log L`` and one at the upper bound has
    ``u >= log U``. Together with feasibility these conditions are sufficient
    for the minimum of a convex problem.
    """
    u = matrix @ result.multipliers
    log_ratio = np.log(result.weights / base)
    at_lower = np.isclose(result.weights / base, lower, rtol=1e-12)
    at_upper = np.isclose(result.weights / base, upper, rtol=1e-12)
    interior = ~(at_lower | at_upper)
    np.testing.assert_allclose(log_ratio[interior], u[interior], atol=1e-12)
    if lower > 0:
        assert (u[at_lower] <= math.log(lower) + 1e-12).all()
    if math.isfinite(upper):
        assert (u[at_upper] >= math.log(upper) - 1e-12).all()


def test_one_cell_per_record_reduces_to_post_stratification() -> None:
    """With each record in one cell, raking scales each cell by target / base."""
    cells = np.array([0, 0, 1, 1, 1, 2])
    matrix = np.eye(3)[cells]
    base = np.array([1.0, 3.0, 2.0, 2.0, 4.0, 5.0])
    targets = np.array([6.0, 4.0, 5.5])
    result = bounded_raking(matrix, targets, base)
    support = matrix.T @ base
    np.testing.assert_allclose(
        result.weights, base * (targets / support)[cells], rtol=1e-12
    )
    assert result.max_relative_error <= 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unbounded_raking_is_the_primal_minimum(seed) -> None:
    matrix, targets, base = _overlapping_problem(seed)
    result = bounded_raking(matrix, targets, base)
    primal = _primal(matrix, targets, base, 0.0, math.inf)
    np.testing.assert_allclose(result.weights, primal, rtol=1e-5)
    np.testing.assert_allclose(matrix.T @ result.weights, targets, rtol=1e-9)
    _assert_kkt(result, matrix, base)
    # The primal solver meets the constraints only to about 1e-8, so its
    # distance may sit a hair below the true constrained minimum.
    assert kl_distance(result.weights, base) <= kl_distance(primal, base) * (1 + 1e-7)


@pytest.mark.parametrize("seed", [3, 4, 8])
def test_bounded_raking_is_the_bounded_primal_minimum_and_bounds_bind(seed) -> None:
    matrix, targets, base = _overlapping_problem(seed)
    free = bounded_raking(matrix, targets, base)
    ratios = free.weights / base
    # Shrink the unbounded solution's ratio range by a tenth on each side: the
    # bounds then clip it on both sides, and (for these draws) stay feasible.
    lower = 1.0 - 0.9 * (1.0 - ratios.min())
    upper = 1.0 + 0.9 * (ratios.max() - 1.0)
    assert lower < 1.0 < upper
    result = bounded_raking(matrix, targets, base, lower=lower, upper=upper)
    primal = _primal(matrix, targets, base, lower, upper)
    bounded = result.weights / base
    assert bounded.min() >= lower * (1 - 1e-12)
    assert bounded.max() <= upper * (1 + 1e-12)
    assert np.isclose(bounded, lower).any() and np.isclose(bounded, upper).any()
    np.testing.assert_allclose(result.weights, primal, rtol=1e-5)
    _assert_kkt(result, matrix, base, lower, upper)
    assert kl_distance(result.weights, base) <= kl_distance(primal, base) * (1 + 1e-7)
    assert kl_distance(result.weights, base) >= kl_distance(free.weights, base)


def test_result_is_deterministic_and_meets_the_stated_tolerance() -> None:
    matrix, targets, base = _overlapping_problem(5, n=200, k=12)
    first = bounded_raking(matrix, targets, base, tolerance=1e-11)
    second = bounded_raking(sparse.csr_matrix(matrix), targets, base, tolerance=1e-11)
    assert np.array_equal(first.weights, second.weights)
    assert first.iterations == second.iterations
    errors = np.abs(matrix.T @ first.weights - targets) / targets
    assert errors.max() <= 1e-11
    assert first.max_relative_error == pytest.approx(errors.max(), abs=1e-15)
    assert first.error_trajectory[0] > first.error_trajectory[-1]
    assert len(first.error_trajectory) == first.iterations + 1


def test_targets_already_met_return_the_starting_weights() -> None:
    matrix, _, base = _overlapping_problem(6)
    result = bounded_raking(matrix, matrix.T @ base, base)
    assert result.iterations == 0
    assert np.array_equal(result.weights, base)
    assert kl_distance(result.weights, base) == 0.0


def test_zero_starting_weights_stay_zero() -> None:
    matrix, _, base = _overlapping_problem(7)
    base = base.copy()
    base[[0, 3]] = 0.0
    targets = matrix.T @ (base * 1.1)
    result = bounded_raking(matrix, targets, base)
    assert result.weights[0] == 0.0 and result.weights[3] == 0.0
    np.testing.assert_allclose(matrix.T @ result.weights, targets, rtol=1e-9)


def test_redundant_margins_are_solved_without_special_handling() -> None:
    """A margin set that repeats a sum of other margins, as nesting does."""
    matrix, targets, base = _overlapping_problem(8)
    with_sum = np.column_stack([matrix, matrix[:, :2].sum(axis=1)])
    targets_with_sum = np.append(targets, targets[:2].sum())
    plain = bounded_raking(matrix, targets, base)
    redundant = bounded_raking(with_sum, targets_with_sum, base)
    np.testing.assert_allclose(redundant.weights, plain.weights, rtol=1e-9)


def test_a_margin_needing_a_ratio_outside_the_bounds_is_named() -> None:
    matrix = np.array([[1.0, 0.0], [1.0, 1.0]])
    base = np.ones(2)
    with pytest.raises(RakingInfeasibleError, match="young needs ratio 1.5"):
        bounded_raking(
            matrix,
            np.array([2.0, 1.5]),
            base,
            upper=1.2,
            names=["old", "young"],
        )


def test_jointly_infeasible_margins_fail_closed() -> None:
    """Each margin alone fits the bounds; together they do not."""
    # Household A is in cell 1 only; household B is in both cells. Cell 2
    # needs B at 1.2, which leaves A at 0.3 for cell 1: below L = 0.5.
    matrix = np.array([[1.0, 0.0], [1.0, 1.0]])
    base = np.ones(2)
    targets = np.array([1.5, 1.2])
    with pytest.raises(RakingInfeasibleError, match="jointly"):
        bounded_raking(matrix, targets, base, lower=0.5, upper=2.0)
    # The same margins without the lower bound are met.
    result = bounded_raking(matrix, targets, base, upper=2.0)
    np.testing.assert_allclose(result.weights, [0.3, 1.2], rtol=1e-9)


def test_unsupported_margin_is_refused() -> None:
    matrix = np.array([[1.0, 0.0], [1.0, 0.0]])
    with pytest.raises(RakingInfeasibleError, match="no record"):
        bounded_raking(matrix, np.array([2.0, 1.0]), np.ones(2), names=["a", "b"])


def test_stopping_early_on_a_feasible_problem_is_a_convergence_error() -> None:
    matrix, targets, base = _overlapping_problem(9, n=60, k=6)
    with pytest.raises(RakingConvergenceError, match="not proven infeasible"):
        bounded_raking(matrix, targets * 1.3, base, max_iterations=1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"lower": -0.1}, "lower bound"),
        ({"lower": 1.5}, "lower bound"),
        ({"upper": 0.9}, "upper bound"),
        ({"lower": 1.0, "upper": 1.0}, "room to move"),
        ({"tolerance": 0.0}, "tolerance"),
        ({"max_iterations": 0}, "at least 1"),
        ({"max_iterations": 2.5}, "integer"),
    ],
)
def test_invalid_settings_are_refused(kwargs, match) -> None:
    matrix, targets, base = _overlapping_problem(10)
    with pytest.raises(ValueError, match=match):
        bounded_raking(matrix, targets, base, **kwargs)


def test_invalid_inputs_are_refused() -> None:
    matrix, targets, base = _overlapping_problem(11)
    with pytest.raises(ValueError, match="non-negative"):
        bounded_raking(-matrix, targets, base)
    with pytest.raises(ValueError, match="positive"):
        bounded_raking(matrix, np.zeros_like(targets), base)
    with pytest.raises(ValueError, match="base_weights"):
        bounded_raking(matrix, targets, -base)
    with pytest.raises(ValueError, match="shape"):
        bounded_raking(matrix, targets[:-1], base)


@pytest.mark.parametrize("seed", [0, 5])
@pytest.mark.parametrize("bounded", [False, True])
def test_a_distance_scale_gives_the_scaled_primal_minimum(seed, bounded) -> None:
    """``distance_scale`` minimizes ``sum c d G(w / d)``: checked in the primal."""
    matrix, targets, base = _overlapping_problem(seed)
    scale = matrix.sum(axis=1)  # each record's member count: the mean form
    lower, upper = (0.0, math.inf)
    if bounded:
        free = bounded_raking(matrix, targets, base, distance_scale=scale)
        ratios = free.weights / base
        lower = 1.0 - 0.9 * (1.0 - ratios.min())
        upper = 1.0 + 0.9 * (ratios.max() - 1.0)
    result = bounded_raking(
        matrix, targets, base, lower=lower, upper=upper, distance_scale=scale
    )
    primal = _primal(matrix, targets, base, lower, upper, scale=scale)
    np.testing.assert_allclose(result.weights, primal, rtol=1e-5)
    np.testing.assert_allclose(matrix.T @ result.weights, targets, rtol=1e-9)
    # The certificate with scaled rows: an interior record has
    # log(w / d) = x' lambda / c.
    u = (matrix @ result.multipliers) / scale
    ratio = result.weights / base
    interior = ~(np.isclose(ratio, lower, rtol=1e-12) | np.isclose(ratio, upper))
    np.testing.assert_allclose(np.log(ratio[interior]), u[interior], atol=1e-12)
    # A different distance: the unscaled solution is not this one.
    plain = bounded_raking(matrix, targets, base, lower=lower, upper=upper)
    assert not np.allclose(plain.weights, result.weights, rtol=1e-6)


def test_a_unit_distance_scale_changes_nothing() -> None:
    matrix, targets, base = _overlapping_problem(2)
    plain = bounded_raking(matrix, targets, base, lower=0.5, upper=2.0)
    unit = bounded_raking(
        matrix, targets, base, lower=0.5, upper=2.0, distance_scale=np.ones(len(base))
    )
    np.testing.assert_array_equal(unit.weights, plain.weights)
    assert unit.iterations == plain.iterations


def test_the_mean_form_moves_a_household_on_its_members_mean_multiplier() -> None:
    """Finding W2's case: a cell held by a couple's household and a single's.

    Summed over households (the count form), a household moves on the sum of
    its members' log multipliers, so the couple's household moves by the
    square of the single's ratio. Summed over persons (the mean form, scale =
    persons per household), each household moves on its members' mean, so
    every household whose members all sit in the cell moves by its growth.
    """
    #          cell A  cell B
    matrix = np.array(
        [
            [2.0, 0.0],  # a couple, both in A
            [1.0, 0.0],  # a single in A
            [0.0, 1.0],  # a single in B
        ]
    )
    base = np.array([1.0, 2.0, 3.0])
    growth = 1.75
    targets = np.array([growth * 4.0, 3.0])
    persons = matrix.sum(axis=1)
    mean = bounded_raking(matrix, targets, base, distance_scale=persons)
    np.testing.assert_allclose(mean.weights / base, [growth, growth, 1.0], rtol=1e-12)
    count = bounded_raking(matrix, targets, base)
    ratio = count.weights / base
    np.testing.assert_allclose(ratio[0], ratio[1] ** 2, rtol=1e-12)
    assert ratio[0] > growth > ratio[1]
    np.testing.assert_allclose(matrix.T @ count.weights, targets, rtol=1e-9)


def test_invalid_distance_scales_are_refused() -> None:
    matrix, targets, base = _overlapping_problem(0)
    for scale, match in (
        (np.ones(len(base) - 1), "distance_scale must have shape"),
        (np.zeros(len(base)), "finite and positive"),
        (np.full(len(base), np.nan), "finite and positive"),
    ):
        with pytest.raises(ValueError, match=match):
            bounded_raking(matrix, targets, base, distance_scale=scale)


@pytest.mark.parametrize("layout", ["reversed", "duplicated"])
def test_non_canonical_sparse_input_matches_dense_exactly(layout) -> None:
    """Unsorted indices or duplicate entries leave the answer bit-identical."""
    matrix, targets, base = _overlapping_problem(7, n=40, k=6)
    dense = bounded_raking(matrix, targets, base, lower=0.3, upper=3.0)
    rows, cols = np.nonzero(matrix)
    values = matrix[rows, cols]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(base)))])
    if layout == "reversed":
        indices = np.concatenate(
            [cols[indptr[r] : indptr[r + 1]][::-1] for r in range(len(base))]
        )
        data = np.concatenate(
            [values[indptr[r] : indptr[r + 1]][::-1] for r in range(len(base))]
        )
    else:
        indices = np.repeat(cols, 2)
        data = np.repeat(values / 2.0, 2)
        indptr = indptr * 2
    stored = sparse.csr_matrix((data, indices, indptr), shape=matrix.shape)
    assert not stored.has_canonical_format
    copy = (stored.data.copy(), stored.indices.copy(), stored.indptr.copy())
    result = bounded_raking(stored, targets, base, lower=0.3, upper=3.0)
    np.testing.assert_array_equal(result.weights, dense.weights)
    # The caller's matrix is left as it was.
    for kept, before in zip(
        (stored.data, stored.indices, stored.indptr), copy, strict=True
    ):
        np.testing.assert_array_equal(kept, before)


@pytest.mark.parametrize(
    "entry, base, scale",
    [
        (1.0, 0.01, 5e-324),  # the review's case: x / c = inf and c * d = 0
        (1.0, 1.0, 1e-320),  # x / c = 1e320 overflows
        (1.0, 1e10, 1e300),  # c * d = 1e310 overflows
        (1e-30, 1.0, 1e300),  # x / c = 1e-330 underflows to zero
        # x / c = 1e300 and c * d = 1e-302 are finite, but the damping's
        # (x / c) ** 2 = 1e600 overflows: the solve stalled with a zero step.
        (1.0, 0.01, 1e-300),
    ],
)
def test_a_scale_the_scaled_problem_cannot_hold_is_refused(entry, base, scale) -> None:
    """Review P0 on microcosm#1950: such a scale returned a missed margin.

    With ``X = [[1]]``, base weight 0.01, target 0.02 and scale 5e-324, the
    scaled sums were ``NaN``, ``NaN > tolerance`` is false, and the solver
    returned the starting weight 0.01: half the target. Each case is refused
    before the solve, as the scale's fault, not as a solve that stopped.
    """
    with pytest.raises(RakingError, match=r"distance_scale.*record 0") as caught:
        bounded_raking(
            np.array([[entry]]),
            np.array([2.0 * entry * base]),
            np.array([base]),
            distance_scale=np.array([scale]),
        )
    assert type(caught.value) is RakingError
    assert "numerical failure: the margins are not proven infeasible" in str(
        caught.value
    )


@pytest.mark.parametrize("scale", [None, 1.0, 1e-300, 5e-324])
def test_a_start_that_meets_every_margin_is_returned_before_any_scale_check(
    scale,
) -> None:
    """Round 2's verifier case: ``X = [[1]]``, ``d = 0.01``, ``T = 0.01``.

    The start meets the margin, so no step is needed. Scales of ``1e-300``
    and ``5e-324`` leave a scaled problem float64 cannot hold (``(x / c) **
    2`` or ``x / c`` overflows), and the solver refused the start for it,
    though it never needed the scaled problem. The start is now checked on
    the original matrix first and returned unchanged.
    """
    result = bounded_raking(
        np.array([[1.0]]),
        np.array([0.01]),
        np.array([0.01]),
        distance_scale=None if scale is None else np.array([scale]),
    )
    assert result.weights.tolist() == [0.01]
    assert result.iterations == 0
    assert result.multipliers.tolist() == [0.0]
    assert result.estimates.tolist() == [0.01]
    assert result.max_relative_error == 0.0
    assert result.error_trajectory.tolist() == [0.0]


def test_a_start_within_tolerance_is_returned_whatever_its_scale() -> None:
    """Margins met to within the tolerance, not exactly, on the original
    matrix, with ratio bounds: the start comes back unchanged, though the
    scale ``1e-300`` overflows every scaled row's square. A start that
    misses a margin by more than the tolerance still meets the scale check.
    """
    matrix, _, base = _overlapping_problem(6)
    targets = (matrix.T @ base) * (1.0 + 5e-10)
    tiny = np.full(len(base), 1e-300)
    result = bounded_raking(
        matrix, targets, base, lower=0.5, upper=2.0, distance_scale=tiny
    )
    assert np.array_equal(result.weights, base)
    assert result.iterations == 0
    assert 0.0 < result.max_relative_error <= 1e-9
    with pytest.raises(RakingError, match="distance_scale"):
        bounded_raking(
            matrix, targets * 1.1, base, lower=0.5, upper=2.0, distance_scale=tiny
        )


@pytest.mark.parametrize("scale", [None, 1.0])
def test_a_damping_sum_that_overflows_is_refused_before_the_solve(scale) -> None:
    """Round 2's verifier case: ``X = [[1e154]]``, ``d = 2``, ``T = 4e154``.

    The square ``1e308`` is finite, so the scale checks pass, but the
    damping sums it times the starting weight: ``2e308`` overflows. The
    margin's step was then zero, the line search found no descent, and the
    solve stalled and ended in an error that hid the cause (here a false
    ``RakingInfeasibleError``: the margin is feasible). It is now refused
    before the first step, as a plain ``RakingError`` naming the
    margin.
    """
    with pytest.raises(
        RakingError, match=r"damping.*not finite in float64 for cell"
    ) as caught:
        bounded_raking(
            np.array([[1e154]]),
            np.array([4e154]),
            np.array([2.0]),
            names=["cell"],
            distance_scale=None if scale is None else np.array([scale]),
        )
    assert type(caught.value) is RakingError
    assert "at the starting weights" in str(caught.value)


@pytest.mark.parametrize("scale", [None, 1.0])
def test_a_damping_sum_that_overflows_at_a_later_iterate_is_refused(scale) -> None:
    """r3 verifier: ``X = [[1e150]]``, ``d = 1``, ``T = 1e160``.

    The start's damping, ``1e300``, is finite, so the start's check passes.
    The margin needs the ratio ``1e10``, at which the damping would be
    ``1e310``: an iterate on the way overflows it. That margin's step was
    then zero, the line search found no descent, and the solve ended in the
    linear program's verdict on a numeric failure. The damping is now
    checked at every iterate, and the solve raises a plain ``RakingError``
    naming the margin and the iterate.
    """
    entry, target = 1e150, 1e160
    assert math.isfinite(entry * entry) and not math.isfinite(entry * target)
    with pytest.raises(
        RakingError,
        match=r"damping.*not finite in float64 for cell at the weights after "
        r"iteration [1-9]",
    ) as caught:
        bounded_raking(
            np.array([[entry]]),
            np.array([target]),
            np.array([1.0]),
            names=["cell"],
            distance_scale=None if scale is None else np.array([scale]),
        )
    assert type(caught.value) is RakingError


@pytest.mark.parametrize("scale", [None, 1.0])
def test_the_later_iterate_damping_refusal_warns_of_no_overflow(scale) -> None:
    """r4 verifier: on the way to that refusal the line search tries steps
    whose remainder overflows ``expm1``. The remainder is then infinite,
    which the line search reads as no descent, but the overflow was also
    warned about, so under ``-W error`` the solve raised ``RuntimeWarning``
    instead of the ``RakingError``. The remainder now computes under
    ``np.errstate``, and the same case raises the same error with every
    ``RuntimeWarning`` an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(
            RakingError,
            match=r"damping.*not finite in float64 for cell at the weights after "
            r"iteration [1-9]",
        ) as caught:
            bounded_raking(
                np.array([[1e150]]),
                np.array([1e160]),
                np.array([1.0]),
                names=["cell"],
                distance_scale=None if scale is None else np.array([scale]),
            )
    assert type(caught.value) is RakingError


@pytest.mark.parametrize("scale", [None, 1.0])
def test_a_damping_that_overflows_at_the_last_iterate_is_refused(scale) -> None:
    """r4 verifier: the damping was checked only where a step was formed, so
    when the iterate whose damping overflows was the last one the iteration
    cap allowed, no check saw it, and the solve ended in the linear
    program's verdict (raise ``max_iterations``), though no further step
    could move the margin. The last iterate's damping is now checked too.
    The cap is set to the iterate the uncapped solve names."""
    common = {
        "names": ["cell"],
        "distance_scale": None if scale is None else np.array([scale]),
    }
    problem = (np.array([[1e150]]), np.array([1e160]), np.array([1.0]))
    with pytest.raises(RakingError, match=r"after iteration ([1-9][0-9]*),") as caught:
        bounded_raking(*problem, **common)
    last = int(re.search(r"after iteration ([0-9]+),", str(caught.value)).group(1))
    assert last < raking_module.DEFAULT_MAX_ITERATIONS
    with pytest.raises(
        RakingError,
        match=r"damping.*not finite in float64 for cell at the weights after "
        rf"iteration {last}, so no step",
    ) as capped:
        bounded_raking(*problem, max_iterations=last, **common)
    assert type(capped.value) is RakingError


def test_the_damping_check_names_each_margin_and_the_iterate() -> None:
    """The check itself, on a damping vector: finite margins pass, and each
    non-finite one is named with the iterate the damping was formed at."""
    raking_module._check_damping(np.array([1.0, 1e308]), ["a", "b"], scaled=False)
    for iterate, where in (
        (0, "at the starting weights"),
        (3, "at the weights after iteration 3"),
    ):
        with pytest.raises(
            RakingError, match=rf"not finite in float64 for b {where}, so no step"
        ):
            raking_module._check_damping(
                np.array([1.0, np.inf]), ["a", "b"], scaled=False, iterate=iterate
            )
    with pytest.raises(
        RakingError,
        match=r"so no step could move their multipliers\. That is a numerical "
        r"failure: the margins are not proven infeasible\.",
    ):
        raking_module._check_damping(np.array([np.inf]), ["a"], scaled=False)
    with pytest.raises(
        RakingError,
        match=r"scaled rows x / c and weights c d r\), is not finite in float64 "
        r"for a; b at the starting weights",
    ):
        raking_module._check_damping(
            np.array([np.nan, np.inf]), ["a", "b"], scaled=True
        )


@pytest.mark.parametrize(
    "met, missed, bounds",
    [
        # 5e-10 above the start, within the 1e-9 tolerance, but the needed
        # ratio 1 + 5e-10 is above U = 1 by more than the check's 1e-12
        # slack. 1 + 1e-8 misses the start by more than the tolerance.
        (1.0 + 5e-10, 1.0 + 1e-8, {"upper": 1.0}),
        (1.0 - 5e-10, 1.0 - 1e-8, {"lower": 1.0, "upper": 2.0}),
    ],
)
def test_a_start_within_tolerance_is_returned_whatever_its_bound_at_1(
    met, missed, bounds
) -> None:
    """r3 verifier: the needed-ratio check ran before the met-start return,
    with a slack (1e-12) tighter than the tolerance (1e-9), so a bound at 1
    refused a start that already met the margin (``X = [[1]]``, ``d = 1``,
    ``T = 1 + 5e-10``, ``U = 1``). The start is now returned unchanged
    first; a start that misses by more than the tolerance is still refused
    by the needed-ratio check."""
    matrix, base = np.array([[1.0]]), np.ones(1)
    result = bounded_raking(matrix, np.array([met]), base, **bounds)
    assert result.weights.tolist() == [1.0]
    assert result.iterations == 0
    assert 0.0 < result.max_relative_error <= 1e-9
    with pytest.raises(RakingInfeasibleError, match="needs ratio"):
        bounded_raking(matrix, np.array([missed]), base, **bounds)


def test_a_scale_that_loses_precision_is_caught_on_the_original_matrix() -> None:
    """A finite, positive scaled entry can still hold too few bits.

    Record 1's entry ``1e-17`` over its scale ``1e300`` is the subnormal
    ``1e-317``, stored about 2e-7 off. Record 0 absorbs that gap on the
    solver's own scaled sums, which meet the margin, so the solve converges;
    the returned weights, summed over the original matrix, miss the margin by
    about 2e-7. Only the check on the original matrix catches it.
    """
    matrix = np.array([[1.0], [1e-17]])
    scale = np.array([1.0, 1e300])
    stored = Fraction(1e-17 / 1e300) * Fraction(1e300) / Fraction(1e-17)
    assert abs(stored - 1) > 1e-7  # the premise: the scaled entry lost precision
    with pytest.raises(RakingConvergenceError, match="original matrix miss them"):
        bounded_raking(
            matrix,
            np.array([1e-10 + 2e-12]),
            np.array([1e-12, 1e7]),
            distance_scale=scale,
        )


def test_non_finite_starting_sums_stop_the_solve() -> None:
    """Entries and weights near the float64 limit overflow the first sums."""
    with pytest.raises(RakingError, match="starting weights gave non-finite margin"):
        bounded_raking(np.array([[1e300]]), np.array([1e300]), np.array([1e300]))


def test_a_non_finite_iterate_is_never_within_tolerance(monkeypatch) -> None:
    """A ``NaN`` iterate once read as converged, since ``NaN > tol`` is false."""
    ratio = raking_module._Dual.ratio
    calls = []

    def poisoned(self, u):
        calls.append(None)
        weight_ratio, curvature = ratio(self, u)
        if len(calls) > 1:  # every iterate after the starting point
            weight_ratio = np.full_like(weight_ratio, np.nan)
        return weight_ratio, curvature

    monkeypatch.setattr(raking_module._Dual, "ratio", poisoned)
    matrix, targets, base = _overlapping_problem(0)
    with pytest.raises(
        RakingConvergenceError,
        match="iteration 1 gave non-finite weight ratios and margin estimates",
    ):
        bounded_raking(matrix, targets * 1.1, base)


def test_returned_weights_outside_the_bounds_are_refused() -> None:
    """A subnormal starting weight rounds its weight out of the box.

    Both records rake by 1.8, inside ``U = 1.9``, but ``5e-324 * 1.8`` rounds
    to ``1e-323``: ratio 2. The margin is met, so only the check of each
    returned ratio against its original starting weight catches it. That is
    float64 rounding, not a proof that no weights within the bounds meet the
    margin (ratio 1.8 does), so r3 of microcosm#1950 asked for a plain
    ``RakingError``: a ``RakingInfeasibleError`` here made the bounds ladder
    skip its bounded rungs and pool cells.
    """
    with pytest.raises(
        RakingError, match=r"leave the ratio bounds.*record 1 at ratio 2"
    ) as caught:
        bounded_raking(
            np.array([[1.0], [1.0]]),
            np.array([1.8]),
            np.array([1.0, 5e-324]),
            upper=1.9,
        )
    assert type(caught.value) is RakingError
    assert "not proven infeasible" in str(caught.value)


def test_a_linear_program_model_error_is_no_infeasibility_verdict() -> None:
    """r3 of microcosm#1950, finding 1: ``X = [[1e16]]``, ``d = 1``,
    ``T = 2e16``, bounds ``[0.5, 3]``, one Newton iteration.

    The weight 2 meets the margin within the bounds. The linear program on
    the raw rows held the coefficient ``1e16``, at or above HiGHS's
    ``large_matrix_value``, so HiGHS ended in a model error, which SciPy
    reports as linprog status 2, as it does infeasibility, and the solver
    raised ``RakingInfeasibleError``. On rows scaled to their targets the
    coefficient is ``0.5`` and the program finds the ratio 2.
    """
    problem = (np.array([[1e16]]), np.array([2e16]), np.ones(1))
    with pytest.raises(RakingConvergenceError, match="not proven infeasible") as caught:
        bounded_raking(*problem, lower=0.5, upper=3.0, max_iterations=1)
    assert "phase-one slack objective of at most 1e-07" in str(caught.value)
    result = bounded_raking(*problem, lower=0.5, upper=3.0)
    np.testing.assert_allclose(result.weights, [2.0], rtol=1e-9)


def test_no_solver_status_is_an_infeasibility_verdict(monkeypatch) -> None:
    """r4 of microcosm#1950: HiGHS called a feasible problem infeasible after
    presolve, so no status is a verdict. The program minimizes the margins'
    total violation, and only its duals, confirmed in exact arithmetic, give
    ``False``. On the jointly infeasible problem ``X = [[1, 0], [1, 1]]``,
    ``T = [1.5, 1.2]``, bounds ``[0.5, 2]``, every status, "The problem is
    infeasible" included, gives no verdict without such duals. The
    multipliers ``z = (-1, 1)`` prove it: record 0 is in margin A alone, so
    ``z' X' w = -r_0 <= -0.5 < -0.3 = z' T``. The duals weight rows divided
    by their targets, so the reply carries ``z T``, of either sign. On the
    same problem made feasible on its bound (``T = [1.5, 1]``: ratios 0.5
    and 1), the same duals prove nothing."""
    matrix = sparse.csr_matrix(np.array([[1.0, 0.0], [1.0, 1.0]]))
    infeasible, feasible = np.array([1.5, 1.2]), np.array([1.5, 1.0])
    solved = "Optimization terminated successfully."
    replies = [
        (infeasible, (2, "The problem is infeasible. (HiGHS Status 8: ...)"), None),
        (infeasible, (2, "(HiGHS Status 2: Model error)"), None),
        (infeasible, (4, "The problem is unbounded or infeasible."), None),
        (infeasible, (0, solved, 0.3, None), None),
        (infeasible, (0, solved, 0.3, [1.0, 1.0]), None),
        (infeasible, (0, solved, 0.3, [-1.5, 1.2]), False),
        (infeasible, (0, solved, 0.3, [1.5, -1.2]), False),
        (feasible, (0, solved, 0.3, [-1.5, 1.0]), None),
        (feasible, (0, solved, 0.0, None), True),
    ]
    for targets, reply, verdict in replies:
        status, message, *rest = reply
        fields = {"status": status, "message": message}
        if rest:
            fields["fun"] = rest[0]
            if rest[1] is not None:
                fields["eqlin"] = optimize.OptimizeResult(marginals=np.array(rest[1]))
        monkeypatch.setattr(
            optimize,
            "linprog",
            lambda *args, fields=fields, **kwargs: optimize.OptimizeResult(**fields),
        )
        assert (
            raking_module._feasible(matrix, np.ones(2), targets, 0.5, 2.0) is verdict
        ), reply


def test_duals_with_a_slightly_positive_record_term_are_shifted_into_a_proof(
    monkeypatch,
) -> None:
    """Round 8 of microcosm#1950: HiGHS meets the dual constraints only to
    its tolerance, so a record the program leaves above its lower bound can
    get a slightly positive term ``c_h``, and under ``U = inf`` one positive
    ``c_h`` voids the certificate. The 120-household fixture of
    test_static_aging lost its proof that way. Here ``X = [[1, 1], [0, 1]]``,
    ``T = [1, 0.5]``, ``d = 1``, unbounded: margin A needs ``w_0 = 1``, so
    margin B needs ``w_1 = -0.5``. The duals ``(1, -0.5)`` prove it with
    ``c_0 = 0``; HiGHS-style duals ``(1 + 1e-9, -0.5)`` give
    ``c_0 = 1e-9``, prove nothing as given, and prove it once shifted. The
    same duals prove nothing on the feasible ``T = [1, 1.5]``."""
    matrix = sparse.csr_matrix(np.array([[1.0, 1.0], [0.0, 1.0]]))
    base = np.ones(2)
    duals = np.array([1.0 + 1e-9, -0.5])
    reply = optimize.OptimizeResult(
        status=0,
        message="Optimization terminated successfully.",
        fun=0.5,
        eqlin=optimize.OptimizeResult(marginals=duals),
    )
    monkeypatch.setattr(optimize, "linprog", lambda *args, **kwargs: reply)
    infeasible, feasible = np.array([1.0, 0.5]), np.array([1.0, 1.5])
    for sign in (1.0, -1.0):
        assert not raking_module._proves_infeasible(
            matrix, base, infeasible, 0.0, math.inf, 1e-9, sign * duals / infeasible
        )
    assert raking_module._feasible(matrix, base, infeasible, 0.0, math.inf) is False
    assert raking_module._feasible(matrix, base, feasible, 0.0, math.inf) is None


def test_a_weight_whose_ratio_rounds_onto_a_subnormal_lower_bound_is_no_proof() -> None:
    """The review of round 8 of microcosm#1950: at ``L = 2 ** -1074`` and
    ``d = 1.25``, ``d L`` rounds to ``2 ** -1074``, which meets the target
    ``2 ** -574`` of ``X = [[2 ** 500]]`` exactly. Its exact ratio is
    ``0.8 L``, but its float64 ratio rounds to ``L``, so the ratio check
    accepts it, and the needed-ratio path's ``z = -1`` proved the margin
    infeasible: a verdict on a problem raking could have returned weights
    for. The certificate now loosens the lower bound by ``2 ** -1073``
    absolute, so no unit multiplier proves it, and the solve does not call
    it infeasible: it stops not proven infeasible, with no overflow warning
    on the way."""
    matrix, base = np.array([[2.0**500]]), np.array([1.25])
    targets, lower = np.array([2.0**-574]), 2.0**-1074
    witness = base * lower
    assert witness[0] == 2.0**-1074
    assert (matrix.T @ witness)[0] == targets[0]
    assert Fraction(witness[0]) / Fraction(base[0]) == Fraction(4, 5) * Fraction(lower)
    raking_module._check_ratios(witness, base, lower, math.inf, np.array([0]))
    for sign in (1.0, -1.0):
        assert not raking_module._proves_infeasible(
            sparse.csr_matrix(matrix),
            base,
            targets,
            lower,
            math.inf,
            DEFAULT_MARGIN_TOLERANCE,
            np.array([sign]),
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = bounded_raking(matrix, targets, base, lower=lower)
    except RakingInfeasibleError as error:
        pytest.fail(f"a false infeasibility verdict: {error}")
    except RakingConvergenceError as error:
        assert "not proven infeasible" in str(error)
    else:
        assert result.max_relative_error <= DEFAULT_MARGIN_TOLERANCE


def test_a_stored_zero_gives_the_dense_verdict_and_leaves_the_rows_alone() -> None:
    """The review of round 8 of microcosm#1950: ``_feasible`` built its
    scaled matrix on the original CSR's index arrays, and
    ``eliminate_zeros`` compacted them in place, so a stored zero
    misaligned the rows and entries the certificate then read (an
    ``IndexError``, not a verdict). ``X = [[1, 0], [1, 1]]`` with the zero
    stored, ``T = [1.5, 1.2]``, ``d = 1``, bounds ``[0.5, 2]``: margin 0
    alone needs a ratio of 0.75 and margin 1 of 1.2, but jointly the first
    record needs 0.3. Stored and dense, the solve raises the same joint
    ``RakingInfeasibleError`` (``_as_matrix`` now also drops stored zeros,
    so the solve never sees one), and the program, called directly on a
    matrix that stores one, leaves its input's rows as they were."""
    dense = np.array([[1.0, 0.0], [1.0, 1.0]])
    stored = sparse.csr_matrix(
        (np.array([1.0, 0.0, 1.0, 1.0]), np.array([0, 1, 0, 1]), np.array([0, 2, 4])),
        shape=(2, 2),
    )
    assert stored.nnz == 4
    targets = np.array([1.5, 1.2])
    messages = []
    for matrix in (dense, stored):
        with pytest.raises(RakingInfeasibleError, match="jointly") as caught:
            bounded_raking(
                matrix, targets, np.ones(2), lower=0.5, upper=2.0, max_iterations=1
            )
        messages.append(str(caught.value))
    assert messages[0] == messages[1]
    held = sparse.csr_matrix(stored, copy=True)
    before = (held.indptr.copy(), held.indices.copy(), held.data.copy())
    assert raking_module._feasible(held, np.ones(2), targets, 0.5, 2.0) is False
    for kept, now in zip(before, (held.indptr, held.indices, held.data), strict=True):
        np.testing.assert_array_equal(now, kept)


def test_a_one_dimensional_sparse_matrix_is_refused_before_conversion() -> None:
    """Round 9's verifiers: SciPy's ``tocsr`` of a one-dimensional COO array
    sums its duplicates in the caller's own arrays, so converting before the
    shape check changed the caller's input and then refused it. The shape is
    now checked first, and the input is left as it was."""
    data, coords = np.array([2.0, 3.0]), np.array([1, 1])
    vector = sparse.coo_array((data, (coords,)), shape=(3,))
    with pytest.raises(ValueError, match="two-dimensional"):
        bounded_raking(vector, np.ones(1), np.ones(3))
    np.testing.assert_array_equal(vector.data, [2.0, 3.0])
    np.testing.assert_array_equal(vector.coords[0], [1, 1])


def test_a_feasible_problem_highs_called_infeasible_gets_no_verdict() -> None:
    """r4 of microcosm#1950: ``X = [[16384, 512], [2 ** -21, 2 ** -14],
    [2 ** -28, 2 ** -25]]``, ``d = [0.0625, 1, 4]``, bounds ``[0.5, 4]``,
    and targets exactly ``X' w`` for the witness ``w = [0.25, 0.5, 2]``
    (ratios 4, 0.5 and 0.5, on the bounds). After one Newton iteration the
    feasibility program ended, after presolve, in HiGHS's ``kInfeasible``,
    and the solver raised ``RakingInfeasibleError``; with presolve off it was
    optimal. No multipliers prove a feasible problem infeasible, so the
    solver now says the margins are not proven infeasible."""
    matrix = np.array([[16384.0, 512.0], [2.0**-21, 2.0**-14], [2.0**-28, 2.0**-25]])
    base = np.array([0.0625, 1.0, 4.0])
    witness = [0.25, 0.5, 2.0]
    exact = [
        sum(
            (Fraction(x) * Fraction(w) for x, w in zip(column, witness, strict=True)),
            Fraction(0),
        )
        for column in matrix.T.tolist()
    ]
    targets = np.array([float(value) for value in exact])
    assert [Fraction(value) for value in targets.tolist()] == exact
    with pytest.raises(RakingConvergenceError, match="not proven infeasible"):
        bounded_raking(matrix, targets, base, lower=0.5, upper=4.0, max_iterations=1)
    assert (
        raking_module._feasible(sparse.csr_matrix(matrix), base, targets, 0.5, 4.0)
        is not False
    )


def test_a_support_sum_that_rounds_low_gives_no_false_verdict() -> None:
    """r4 of microcosm#1950: one record with entry 1 and ``2 ** 19`` with
    entry ``2 ** -53``, all at weight 1, ``T = 2 + 2 ** -33`` and bounds
    ``[0.5, 2]``. The exact support is ``1 + 2 ** -34``, so ratio 2 on every
    record meets the margin exactly; the float64 support sums to 1, the
    needed ratio read ``2 + 5.8e-11``, above ``U = 2`` by more than the
    1e-12 slack, and the solver raised ``RakingInfeasibleError``. The ratio
    now only proposes the margin, the exact check proves nothing, and the
    solver meets the margin to the tolerance."""
    n = 2**19
    column = np.full((n + 1, 1), 2.0**-53)
    column[0, 0] = 1.0
    target = 2.0 + 2.0**-33
    assert Fraction(target) == 2 * (1 + n * Fraction(2) ** -53)
    result = bounded_raking(
        column, np.array([target]), np.ones(n + 1), lower=0.5, upper=2.0
    )
    assert result.max_relative_error <= 1e-9
    assert (result.weights >= 0.5).all() and (result.weights <= 2.0).all()


@pytest.mark.parametrize("excess, refused", [(5e-10, False), (3e-9, True)])
def test_a_verdict_covers_margins_met_to_the_tolerance(excess, refused) -> None:
    """r4 advisor check: a verdict says no weights within the bounds meet the
    margins to the tolerance, which is what the solver accepts. ``X = [[1]]``,
    ``d = 1``, bounds ``[0.5, 2]``: ``w = 2`` meets ``T = 2 (1 + 5e-10)``
    within 5e-10 (it was refused with "needs ratio 2"), and nothing within
    the bounds meets ``T = 2 (1 + 3e-9)``, which is refused."""
    problem = (np.array([[1.0]]), np.array([2.0 * (1.0 + excess)]), np.ones(1))
    if refused:
        with pytest.raises(RakingInfeasibleError, match="needs ratio 2"):
            bounded_raking(*problem, lower=0.5, upper=2.0)
    else:
        result = bounded_raking(*problem, lower=0.5, upper=2.0)
        assert result.weights.tolist() == [2.0]
        assert result.max_relative_error <= 1e-9


@pytest.mark.parametrize(
    "entries, base, targets",
    [
        # Record 0's shares x d / T are 1 and 1e-30. With its column scaled
        # halfway between them, its coefficients are about 5.6e14 and
        # 5.6e-16: the second at or below small_matrix_value, which HiGHS
        # drops as zero (record 0 would leave margin 1).
        ([[1.0, 1.0], [0.0, 1.0]], [1.0, 1.0], [1.0, 1e30]),
        # Shares of 1e308 and 1e-308 spread past what any column scale can
        # bring into float64: a coefficient overflows.
        ([[1e308, 1e-308]], [1e308], [1e-308, 1e308]),
    ],
)
def test_the_linear_program_gives_no_verdict_on_coefficients_highs_cannot_hold(
    monkeypatch, entries, base, targets
) -> None:
    """Each record's coefficient is its share ``x d / T`` of its margin's
    target, its column scaled by a power of two halfway between its largest
    and smallest share. A record whose shares spread past what that brings
    into HiGHS's range (about ``2 ** 57``) gives no verdict, before any
    solve."""

    def never(*args, **kwargs):
        raise AssertionError("the linear program ran")

    monkeypatch.setattr(optimize, "linprog", never)
    for lower, upper in ((0.0, math.inf), (0.5, 2.0)):
        verdict = raking_module._feasible(
            sparse.csr_matrix(np.array(entries)),
            np.array(base),
            np.array(targets),
            lower,
            upper,
        )
        assert verdict is None


@pytest.mark.parametrize(
    "entries, base, targets, verdict",
    [
        # Record 0's shares are 1 and 1e-16 (a spread below 2 ** 57): its
        # coefficients are about 6.7e7 and 6.7e-9, which HiGHS holds. The
        # ratios 1 and 1e16 - 1 meet both margins.
        ([[1.0, 1.0], [0.0, 1.0]], [1.0, 1.0], [1.0, 1e16], True),
        # A share of 1e16 (a model error on the raw rows) is one coefficient
        # of about 0.56 in a column scaled by 2 ** 54. The record's weight
        # is at least 0.5, so it puts at least 5e15 in a margin of 1.
        ([[1e16]], [1.0], [1.0], False),
        # A share of 1e-12 (dropped as zero on rows scaled to their targets
        # alone): record 1's column is scaled by 2 ** -39, and the ratio
        # about 1 on record 0 meets the margin.
        ([[1.0], [1.0]], [1.0, 1e-12], [1.0], True),
        # A share of 1e616, past float64's largest value: formed from
        # mantissas and powers of two, it is one coefficient of about 0.62
        # in a column scaled by 2 ** 2047. The lower bound 0.5 * 2 ** 2047
        # is loosened to 2 ** 66, and the program is still infeasible.
        ([[1e308]], [1e308], [1.0], False),
    ],
)
def test_a_record_whose_shares_lie_far_from_1_keeps_its_verdict(
    entries, base, targets, verdict
) -> None:
    """r3 of microcosm#1950, verifier R12a: with only its rows divided by
    their targets the linear program gave no verdict whenever a record's
    share was at or below HiGHS's ``small_matrix_value`` (``1e-9``) or at or
    above its ``large_matrix_value`` (``1e15``). (The raw rows decided the
    small shares; their entries of ``1e16`` and ``1e308`` were model errors.)
    Scaling each record's column by a power of two brings its shares into
    HiGHS's range, and the program decides each case."""
    lower, upper = (0.0, math.inf) if verdict else (0.5, 2.0)
    assert (
        raking_module._feasible(
            sparse.csr_matrix(np.array(entries)),
            np.array(base),
            np.array(targets),
            lower,
            upper,
        )
        is verdict
    )


@pytest.mark.parametrize("small", [1e-10, 1e-200])
def test_a_record_with_a_tiny_weight_keeps_the_infeasibility_proof(small) -> None:
    """r3 of microcosm#1950, verifier R12a: ``X = [[1, 1], [1, 0]]``,
    ``T = [1, 2]``, ``d = [1e-10, 1]``, unbounded. Margin B needs
    ``w_0 = 2``, so margin A needs ``w_1 = -1``: jointly infeasible. The raw
    rows' linear program proved it; on rows divided by their targets record
    0's shares, ``1e-10`` and ``5e-11``, are at or below HiGHS's
    ``small_matrix_value``, the program gave no verdict, and the solver
    raised ``RakingConvergenceError``. A household weight below about
    ``1e-9`` times its cells' targets does that on an ordinary frame, so
    the ladder's unbounded rung lost its only proof. With record 0's column
    scaled by a power of two its coefficients are about 1.7 and 0.86, and
    the proof stands, at ``d = 1e-200`` too."""
    matrix, targets = np.array([[1.0, 1.0], [1.0, 0.0]]), np.array([1.0, 2.0])
    base = np.array([small, 1.0])
    assert (
        raking_module._feasible(sparse.csr_matrix(matrix), base, targets, 0.0, math.inf)
        is False
    )
    with pytest.raises(RakingInfeasibleError, match="jointly"):
        bounded_raking(matrix, targets, base)


def _raw_verdict(matrix, base, targets, lower, upper):
    """The verdict of the linear program on the raw rows, as before r3 of
    microcosm#1950: weights in ``[d L, d U]`` and rows ``X' w = T``."""
    upper_bounds = base * upper if math.isfinite(upper) else np.full_like(base, np.inf)
    result = optimize.linprog(
        c=np.zeros(base.size),
        A_eq=matrix.T,
        b_eq=targets,
        bounds=np.column_stack([base * lower, upper_bounds]),
        method="highs",
    )
    return {0: True, 2: False}.get(result.status)


@pytest.mark.parametrize("stretch", [1.0, 3.0])
@pytest.mark.parametrize("bounds", [(0.0, math.inf), (0.5, 2.0), (0.75, 1.3)])
@pytest.mark.parametrize("seed", [0, 3, 5])
def test_the_scaled_linear_program_gives_the_raw_rows_verdict_on_ordinary_inputs(
    seed, bounds, stretch
) -> None:
    """On ordinary inputs (counts of 0 to 3, weights of 0.5 to 2) scaling the
    rows and columns changes no verdict: the targets some ratios in
    ``[0.8, 1.25]`` reach are feasible within each bound pair, and three
    times them are feasible only unbounded."""
    matrix, targets, base = _overlapping_problem(seed, n=40, k=5)
    targets = targets * stretch
    lower, upper = bounds
    raw = _raw_verdict(matrix, base, targets, lower, upper)
    assert raw is (stretch == 1.0 or not math.isfinite(upper))
    assert (
        raking_module._feasible(sparse.csr_matrix(matrix), base, targets, lower, upper)
        is raw
    )


def test_a_support_sum_that_overflows_gives_no_false_verdict() -> None:
    """r3 of microcosm#1950, finding 1: ``X = [[1], [1]]``,
    ``d = [1e308, 1e308]``, ``T = 1.5e308``, bounds ``[0.5, 2]``.

    The support ``2e308`` overflowed to ``inf``, the needed ratio came out
    0, below ``L = 0.5``, and the solver raised ``RakingInfeasibleError``,
    though the ratio 0.75 meets the margin. The needed ratio is now formed
    from mantissas and powers of two: 0.75, inside the bounds. The start's
    margin sum still overflows, so the solve stops; the linear program, on
    shares ``x d / T = 2/3``, reports a phase-one slack objective within
    HiGHS's own tolerance (not a check at the caller's tolerance)."""
    matrix, base, targets = np.array([[1.0], [1.0]]), np.full(2, 1e308), [1.5e308]
    needed = raking_module._needed_ratios(
        sparse.csr_matrix(matrix), base, np.array(targets)
    )
    # 1.5e308 / 1e308 in float64 is 1.5 to within an ulp or two.
    assert needed[0] == pytest.approx(0.75, rel=1e-15, abs=0)
    with pytest.raises(RakingConvergenceError, match="not proven infeasible") as caught:
        bounded_raking(matrix, np.array(targets), base, lower=0.5, upper=2.0)
    assert "phase-one slack objective of at most 1e-07" in str(caught.value)


def test_a_support_sum_that_underflows_is_still_support() -> None:
    """r3 of microcosm#1950, finding 1: an entry of ``1e-200`` at a weight
    of ``1e-200`` sums to a support of 0 in float64, and the margin was
    called unsupported ("no weights can meet them"). Support is now read
    from the sparsity pattern; the needed ratio, ``1e-300 / 1e-400 =
    1e100``, is formed without the underflow. The solve cannot move the
    underflowing estimate and stops: not proven infeasible. The linear
    program, whose share ``1e-100`` HiGHS would drop as zero on rows divided
    by their targets alone, finds the ratio ``1e100`` once the record's
    column is scaled by a power of two (verifier R12a)."""
    matrix, base, targets = np.array([[1e-200]]), np.array([1e-200]), [1e-300]
    needed = raking_module._needed_ratios(
        sparse.csr_matrix(matrix), base, np.array(targets)
    )
    assert needed[0] == pytest.approx(1e100, rel=1e-15, abs=0)
    assert (
        raking_module._feasible(
            sparse.csr_matrix(matrix), base, np.array(targets), 0.0, math.inf
        )
        is True
    )
    with pytest.raises(RakingError) as caught:
        bounded_raking(matrix, np.array(targets), base)
    assert not isinstance(caught.value, RakingInfeasibleError)
    assert "not proven infeasible" in str(caught.value)


def test_a_needed_ratio_float64_cannot_hold_gives_no_verdict() -> None:
    """A needed ratio past float64's largest value (``1e300`` over a support
    of ``1e-300``) or below its smallest normal one is ``NaN``: no
    verdict from that check."""
    matrix = sparse.csr_matrix(np.array([[1e-300, 1.0]]))
    needed = raking_module._needed_ratios(matrix, np.ones(1), np.array([1e300, 1e-310]))
    assert np.isnan(needed).all()


def test_a_weight_that_rounds_to_zero_is_refused() -> None:
    """r3 of microcosm#1950, finding 7: ``d = [5e-324, 1]`` and a single
    total target of 0.2. Both records rake by 0.2, and ``5e-324 * 0.2``
    rounds to 0: a positive starting weight returned at zero, which callers
    read as a zero starting weight, though raking's weights for positive
    starting weights are positive. The margin is met and the ratio 0 lies
    inside ``[0, inf]``, so the solver returned it. It is now refused, as a
    numerical failure naming the record."""
    with pytest.raises(
        RakingError, match=r"round to zero.*record 0 \(starting weight 4\.94066e-324"
    ) as caught:
        bounded_raking(
            np.array([[1.0], [1.0]]), np.array([0.2]), np.array([5e-324, 1.0])
        )
    assert type(caught.value) is RakingError
    assert "not proven infeasible" in str(caught.value)


def test_the_line_search_takes_a_step_only_on_a_finite_remainder_and_bound() -> None:
    """r3 of microcosm#1950, finding 8: ``inf <= inf`` accepted an infinite
    remainder against an infinite Armijo bound (a slope that overflowed)."""
    accepts = raking_module._armijo_accepts
    assert not accepts(math.inf, 1.0, -math.inf)
    assert not accepts(math.inf, 1.0, -1.0)
    assert not accepts(0.5, 1.0, -math.inf)
    assert not accepts(math.nan, 1.0, -1.0)
    assert not accepts(1.0, 1.0, -1.0)  # above (1 - 1e-4) * 1 * 1
    assert accepts(0.5, 1.0, -1.0)
    assert accepts(0.0, 0.5, -1e-300)


@pytest.mark.parametrize("bounds", [(0.0, math.inf), (0.5, 2.0), (0.75, 1.3)])
@pytest.mark.parametrize("seed", [0, 3, 5])
def test_the_r3_guards_leave_an_ordinary_solve_bit_identical(
    monkeypatch, seed, bounds
) -> None:
    """On ordinary inputs the guards added for r3 of microcosm#1950 change
    nothing: the solve with the earlier forms of the line-search test, the
    needed ratio and no positivity check returns the same bits, and neither
    raises a warning. The needed ratio itself agrees with the earlier
    ``T / (X' d)`` to a few ulps (a sparse product compiled with fused
    multiply-adds can round the earlier form's sum differently); it decides
    only a verdict, with a ``1e-12`` slack."""
    matrix, targets, base = _overlapping_problem(seed, n=40, k=5)
    lower, upper = bounds
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        guarded = bounded_raking(matrix, targets, base, lower=lower, upper=upper)
    csr = sparse.csr_matrix(matrix)
    np.testing.assert_allclose(
        raking_module._needed_ratios(csr, base, targets),
        targets / (csr.T @ base),
        rtol=1e-14,
        atol=0.0,
    )
    armijo = raking_module._ARMIJO
    monkeypatch.setattr(
        raking_module,
        "_armijo_accepts",
        lambda rest, step, slope: rest <= (1.0 - armijo) * step * (-slope),
    )
    monkeypatch.setattr(
        raking_module,
        "_needed_ratios",
        lambda matrix, base, targets: targets / (matrix.T @ base),
    )
    monkeypatch.setattr(raking_module, "_check_positive", lambda *args: None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        earlier = bounded_raking(matrix, targets, base, lower=lower, upper=upper)
    np.testing.assert_array_equal(guarded.weights, earlier.weights)
    np.testing.assert_array_equal(guarded.multipliers, earlier.multipliers)
    assert guarded.iterations == earlier.iterations
    np.testing.assert_array_equal(guarded.error_trajectory, earlier.error_trajectory)


#: Distance scales for the property test. The first three must solve; the
#: wide ones may raise (refused, stalled or imprecise) but never return a miss.
_SCALES = {
    "none": (False, lambda rng, matrix: None),
    # As static aging's mean form: members per record, at least 1.
    "members": (False, lambda rng, matrix: np.maximum(matrix.sum(axis=1), 1.0)),
    "moderate": (False, lambda rng, matrix: 10.0 ** rng.uniform(-3, 3, len(matrix))),
    "wide": (True, lambda rng, matrix: 10.0 ** rng.uniform(-150, 150, len(matrix))),
    # Down to 1e-323: below about 1e-308, x / c overflows and the scale is refused.
    "extreme": (True, lambda rng, matrix: 10.0 ** rng.uniform(-323, 10, len(matrix))),
}


@pytest.mark.parametrize("seed", range(12))
def test_every_returned_solution_meets_every_margin_on_the_original_matrix(
    seed,
) -> None:
    """Seeded random problems: what the solver returns meets what it claims.

    Each draw has overlapping cells, some zero starting weights and targets
    some weights inside ``[0.8, 1.25]`` reach. For every scale and bound
    setting, a returned solution must meet every margin within tolerance,
    summed here over the original dense matrix, keep every ratio inside the
    bounds and leave zero starting weights at zero.
    """
    rng = np.random.default_rng(1950 + seed)
    n, k = int(rng.integers(2, 25)), int(rng.integers(1, 6))
    matrix, _, base = _overlapping_problem(seed, n=n, k=k)
    base = np.where(rng.random(n) < 0.15, 0.0, base)
    base[0] = max(base[0], 0.5)
    targets = matrix.T @ (base * rng.uniform(0.8, 1.25, size=n))
    matrix = matrix[:, targets > 0.0]
    targets = targets[targets > 0.0]
    for name, (may_raise, draw) in _SCALES.items():
        scale = draw(rng, matrix)
        for lower, upper in ((0.0, math.inf), (0.75, 1.3), (0.5, 2.0)):
            try:
                result = bounded_raking(
                    matrix,
                    targets,
                    base,
                    lower=lower,
                    upper=upper,
                    distance_scale=scale,
                )
            except RakingError:
                assert may_raise, f"{name} [{lower}, {upper}] raised"
                continue
            errors = np.abs(matrix.T @ result.weights - targets) / targets
            assert errors.max() <= result.tolerance, (name, lower, upper)
            assert result.max_relative_error <= result.tolerance
            np.testing.assert_allclose(result.estimates, targets, rtol=1e-9)
            held = base > 0.0
            ratio = result.weights[held] / base[held]
            assert np.isfinite(result.weights).all()
            assert (ratio >= lower * (1 - 1e-12)).all()
            assert (ratio <= upper * (1 + 1e-12)).all()
            assert (result.weights[~held] == 0.0).all()


def test_kl_distance() -> None:
    anchor = np.array([1.0, 2.0, 0.0])
    assert kl_distance(anchor, anchor) == 0.0
    weights = np.array([2.0, 1.0, 0.0])
    expected = (2 * math.log(2) - 2 + 1 + 1 * math.log(0.5) - 1 + 2) / 3.0
    assert kl_distance(weights, anchor) == pytest.approx(expected)
    assert kl_distance(np.array([1.0, 2.0, 1.0]), anchor) == math.inf
    assert kl_distance(np.array([0.0, 2.0, 0.0]), anchor) == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="positive anchor total"):
        kl_distance(np.zeros(2), np.zeros(2))
