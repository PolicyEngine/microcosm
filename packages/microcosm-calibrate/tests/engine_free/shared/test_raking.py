"""Behavioral contracts for bounded generalized raking.

The solver returns the unique weights nearest the starting weights in KL
distance that meet every margin, within ratio bounds, or it raises. Each
test below checks one part of that sentence against an answer computed some
other way: a closed form, an independent primal solver, or a linear program.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import optimize, sparse

from microcosm.calibrate import (
    RakingConvergenceError,
    RakingInfeasibleError,
    bounded_raking,
    kl_distance,
)


def _overlapping_problem(seed: int = 0, n: int = 12, k: int = 4):
    """Households holding persons in several cells, with feasible targets."""
    rng = np.random.default_rng(seed)
    matrix = rng.integers(0, 3, size=(n, k)).astype(float)
    matrix[np.arange(n), rng.integers(0, k, size=n)] += 1.0  # every row has support
    base = rng.uniform(0.5, 2.0, size=n)
    # Targets reached by a known positive weight vector, so they are feasible.
    reachable = base * rng.uniform(0.8, 1.25, size=n)
    return matrix, matrix.T @ reachable, base


def _primal(matrix, targets, base, lower, upper):
    """The bounded KL problem solved directly in the primal (SLSQP)."""

    def objective(ratio):
        return float(np.sum(base * (special_xlogy(ratio) - ratio + 1.0)))

    def gradient(ratio):
        return base * np.log(ratio)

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
