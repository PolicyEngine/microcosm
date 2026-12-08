"""Bounded generalized raking: minimum-distance calibration to margins.

Calibration in the sense of Deville and Särndal (1992) finds the weights
``w`` closest to a set of starting weights ``d`` that reproduce known
margins::

    minimize    sum_h d_h G(w_h / d_h)
    subject to  sum_h w_h x_hk = T_k      for every margin k
                L <= w_h / d_h <= U       for every record with d_h > 0

Raking takes ``G(r) = r log r - r + 1``, so the objective is the
Kullback-Leibler (entropy) divergence of ``w`` from ``d``. Truncated raking
adds the ratio bounds ``[L, U]`` (Deville, Särndal and Sautory 1993,
"Generalized raking procedures in survey sampling", JASA 88:1013-1020). The
Karush-Kuhn-Tucker conditions give the solution the form
``w_h = d_h clip(exp(x_h' lambda), L, U)``, with one multiplier per margin,
and ``lambda`` minimizes the convex dual::

    Phi(lambda) = sum_h d_h psi(x_h' lambda) - lambda' T

where ``psi`` is the antiderivative of ``clip(exp(u), L, U)``. ``Phi`` is
continuously differentiable and its gradient is the margin error, so
the margins are met exactly where ``Phi`` is smallest. The clipped weights
are the exact minimum of the bounded problem, not an approximation to it.

:func:`bounded_raking` minimizes ``Phi`` by damped Newton steps
(Levenberg-Marquardt, so redundant margins, as nested margin sets produce,
need no special handling) with an Armijo line search. It uses no random
numbers, epochs or learning rate. It returns the unique minimum-distance
weights, with every margin met to the stated relative tolerance, or it raises.

With household weights and person margins, row ``h`` of the constraint matrix
counts household ``h``'s persons in each cell (integrative calibration), so
person and household totals stay consistent.

``distance_scale`` weights each record's term of the distance:
``sum_h c_h d_h G(w_h / d_h)``. The solution becomes
``w_h = d_h clip(exp(x_h' lambda / c_h), L, U)``. With ``c_h`` a household's
person count, the distance is summed over persons rather than households, and
a household moves on the mean of its members' cell multipliers (in logs)
rather than their sum. The dual is the same problem with constraint rows
``x_h / c_h`` and starting weights ``c_h d_h``, so the solver is unchanged.

A margin set the bounds cannot meet fails closed. :class:`RakingInfeasibleError`
names the margins, and the bounds are never loosened.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse, special

__all__ = [
    "DEFAULT_MARGIN_TOLERANCE",
    "DEFAULT_MAX_ITERATIONS",
    "RakingConvergenceError",
    "RakingError",
    "RakingInfeasibleError",
    "RakingResult",
    "bounded_raking",
    "kl_distance",
]

#: The default largest relative margin error a solution may leave.
DEFAULT_MARGIN_TOLERANCE = 1e-9
#: The default cap on Newton iterations.
DEFAULT_MAX_ITERATIONS = 100

_ARMIJO = 1e-4
_MAX_HALVINGS = 60
_MU_START = 1e-10
_MU_MIN = 1e-14
_MU_MAX = 1e12
_SERIES_BELOW = 1e-4
_SHOWN = 10


class RakingError(ValueError):
    """Raking could not return weights that meet every margin."""


class RakingInfeasibleError(RakingError):
    """No weights within the ratio bounds meet the margins."""


class RakingConvergenceError(RakingError):
    """The margins are feasible, but the solver stopped before meeting them."""


@dataclass(frozen=True)
class RakingResult:
    """The minimum-KL weights for one margin set.

    Attributes:
        weights: The calibrated weights, aligned to the starting weights.
            Records whose starting weight is zero keep a zero weight.
        multipliers: The dual multiplier of each margin (``lambda``). With
            redundant margins these are one of many equivalent solutions;
            the weights are unique.
        estimates: Each margin's total under :attr:`weights`.
        targets: Each margin's target.
        iterations: Newton iterations taken.
        max_relative_error: The largest ``|estimate - target| / target``.
        error_trajectory: :attr:`max_relative_error` before the first
            iteration and after each one.
        lower: The ratio lower bound ``L``.
        upper: The ratio upper bound ``U`` (``inf`` when unbounded).
        tolerance: The relative margin tolerance the solution met.
    """

    weights: np.ndarray
    multipliers: np.ndarray
    estimates: np.ndarray
    targets: np.ndarray
    iterations: int
    max_relative_error: float
    error_trajectory: np.ndarray
    lower: float
    upper: float
    tolerance: float


def kl_distance(weights: np.ndarray, anchor: np.ndarray) -> float:
    """Generalized Kullback-Leibler distance of ``weights`` from ``anchor``.

    ``sum(w log(w / d) - w + d) / sum(d)`` over records with ``d > 0``: the
    quantity raking minimizes, divided by the anchor total. It is zero
    exactly when ``w == d``, positive otherwise, and stays well defined when
    the totals differ. A record with ``d == 0`` contributes nothing when its
    weight is zero too and makes the distance infinite otherwise.

    Raises:
        ValueError: If the vectors are misaligned, any value is negative or
            non-finite, or the anchor total is not positive.
    """
    weights = np.asarray(weights, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    if weights.shape != anchor.shape:
        raise ValueError(
            f"weights shape {weights.shape} must match anchor shape {anchor.shape}."
        )
    for label, values in (("weights", weights), ("anchor", anchor)):
        if not np.isfinite(values).all() or (values < 0.0).any():
            raise ValueError(f"kl_distance requires finite, non-negative {label}.")
    total = float(anchor.sum())
    if total <= 0.0:
        raise ValueError("kl_distance requires a positive anchor total.")
    supported = anchor > 0.0
    if (weights[~supported] > 0.0).any():
        return math.inf
    w, d = weights[supported], anchor[supported]
    return float(np.sum(special.xlogy(w, w / d) - w + d) / total)


def _as_matrix(matrix: object) -> sparse.csr_matrix:
    if sparse.issparse(matrix):
        # A copy, made canonical (sorted indices, duplicates summed), so sums
        # run in one order whatever the caller's storage and match dense input.
        csr = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
        csr.sum_duplicates()
    else:
        dense = np.asarray(matrix, dtype=np.float64)
        if dense.ndim != 2:
            raise ValueError("The constraint matrix must be two-dimensional.")
        csr = sparse.csr_matrix(dense)
    if not np.isfinite(csr.data).all() or (csr.data < 0.0).any():
        raise ValueError(
            "The constraint matrix must be finite and non-negative: each entry "
            "counts a record's members in a margin cell."
        )
    return csr


def _check_bounds(lower: float, upper: float) -> tuple[float, float]:
    lower, upper = float(lower), float(upper)
    if not (math.isfinite(lower) and 0.0 <= lower <= 1.0):
        raise ValueError(f"The ratio lower bound must be in [0, 1], got {lower}.")
    if math.isnan(upper) or upper < 1.0:
        raise ValueError(f"The ratio upper bound must be at least 1, got {upper}.")
    if lower >= upper:
        raise ValueError(
            f"The ratio bounds must leave room to move: {lower} >= {upper}."
        )
    return lower, upper


def _label(names: Sequence[str] | None, index: int) -> str:
    return str(names[index]) if names is not None else f"margin {index}"


def _listed(labels: list[str]) -> str:
    shown = "; ".join(labels[:_SHOWN])
    more = len(labels) - _SHOWN
    return shown + (f"; and {more} more" if more > 0 else "")


class _Dual:
    """The dual objective's pieces for one margin set (active records only)."""

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        base: np.ndarray,
        targets: np.ndarray,
        lower: float,
        upper: float,
    ) -> None:
        self.matrix = matrix
        self.transpose = matrix.T.tocsr()
        self.squared_transpose = matrix.multiply(matrix).T.tocsr()
        self.base = base
        self.targets = targets
        self.lower = lower
        self.upper = upper
        self.log_lower = math.log(lower) if lower > 0.0 else -math.inf
        self.log_upper = math.log(upper) if math.isfinite(upper) else math.inf

    def ratio(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``psi'(u) = clip(exp(u), L, U)`` and ``psi''(u)``."""
        with np.errstate(over="ignore"):
            exp_u = np.exp(u)
        ratio = np.clip(exp_u, self.lower, self.upper)
        inside = (u > self.log_lower) & (u < self.log_upper)
        return ratio, np.where(inside, exp_u, 0.0)

    def _psi(self, u: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            value = np.exp(np.minimum(u, self.log_upper))
        below = u < self.log_lower
        above = u > self.log_upper
        if below.any():
            value[below] = self.lower * (1.0 + u[below] - self.log_lower)
        if above.any():
            value[above] = self.upper * (1.0 + u[above] - self.log_upper)
        return value

    def remainder(self, u: np.ndarray, ratio: np.ndarray, step: np.ndarray) -> float:
        """``sum d [psi(u + s) - psi(u) - psi'(u) s]``, computed stably.

        This is ``Phi(lambda + t delta) - Phi(lambda) - t g'delta``: the
        second-order part of the change, non-negative by convexity. Taking
        it apart from the first-order part keeps the line search exact near
        the solution, where the full difference sinks below rounding.
        """
        moved = u + step
        both_inside = (
            (u > self.log_lower)
            & (u < self.log_upper)
            & (moved > self.log_lower)
            & (moved < self.log_upper)
        )
        terms = np.zeros_like(u)
        if both_inside.any():
            s = step[both_inside]
            small = np.abs(s) < _SERIES_BELOW
            excess = np.where(
                small,
                s * s * (0.5 + s * (1.0 / 6.0 + s / 24.0)),
                np.expm1(s) - s,
            )
            with np.errstate(over="ignore", invalid="ignore"):
                terms[both_inside] = np.exp(u[both_inside]) * excess
        rest = ~both_inside
        both_below = (u < self.log_lower) & (moved < self.log_lower)
        both_above = (u > self.log_upper) & (moved > self.log_upper)
        rest &= ~(both_below | both_above)
        if rest.any():
            with np.errstate(over="ignore", invalid="ignore"):
                terms[rest] = (
                    self._psi(moved[rest])
                    - self._psi(u[rest])
                    - ratio[rest] * step[rest]
                )
        with np.errstate(over="ignore", invalid="ignore"):
            total = float(np.dot(self.base, terms))
        return total if math.isfinite(total) else math.inf


def _relative_errors(estimates: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.abs(estimates - targets) / targets


def _feasible(
    matrix: sparse.csr_matrix,
    base: np.ndarray,
    targets: np.ndarray,
    lower: float,
    upper: float,
) -> bool | None:
    """Whether some weights within the bounds meet the margins (HiGHS LP).

    ``None`` when the LP solver ends without a verdict.
    """
    from scipy.optimize import linprog

    upper_bounds = base * upper if math.isfinite(upper) else np.full_like(base, np.inf)
    result = linprog(
        c=np.zeros(base.shape[0]),
        A_eq=matrix.T.tocsr(),
        b_eq=targets,
        bounds=np.column_stack([base * lower, upper_bounds]),
        method="highs",
    )
    if result.status == 0:
        return True
    if result.status == 2:
        return False
    return None


def bounded_raking(
    matrix: object,
    targets: np.ndarray,
    base_weights: np.ndarray,
    *,
    lower: float = 0.0,
    upper: float = math.inf,
    tolerance: float = DEFAULT_MARGIN_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    names: Sequence[str] | None = None,
    distance_scale: np.ndarray | None = None,
) -> RakingResult:
    """The weights nearest ``base_weights`` in KL distance that meet ``targets``.

    Args:
        matrix: ``(n records, K margins)``, dense or SciPy sparse, finite and
            non-negative. Entry ``(h, k)`` counts record ``h``'s members in
            margin cell ``k``.
        targets: The ``K`` margin totals, each finite and positive.
        base_weights: The ``n`` starting weights, finite and non-negative. A
            zero starting weight stays zero.
        lower, upper: Ratio bounds ``L <= w / d <= U``, with
            ``0 <= L <= 1 <= U`` and ``L < U``. ``L = 0`` and ``U = inf``
            leave raking unbounded (weights stay positive).
        tolerance: The largest relative margin error the solution may leave.
        max_iterations: The cap on Newton iterations.
        names: Optional margin names for error messages.
        distance_scale: Optional ``n`` positive weights ``c_h`` on each
            record's distance term (see the module docstring). Unset, every
            ``c_h`` is 1.

    Returns:
        A :class:`RakingResult` whose weights meet every margin to
        ``tolerance``.

    Raises:
        RakingInfeasibleError: If no weights within the bounds meet the
            margins: a margin has no supporting record, a margin alone needs
            a ratio outside the bounds, or (after the solver stops) a linear
            program finds the margins jointly infeasible.
        RakingConvergenceError: If the margins are feasible but the solver
            stopped first.
        ValueError: For malformed inputs.
    """
    csr = _as_matrix(matrix)
    n, k = csr.shape
    targets = np.asarray(targets, dtype=np.float64)
    base = np.asarray(base_weights, dtype=np.float64)
    if targets.shape != (k,):
        raise ValueError(f"targets must have shape ({k},), got {targets.shape}.")
    if base.shape != (n,):
        raise ValueError(f"base_weights must have shape ({n},), got {base.shape}.")
    if not np.isfinite(targets).all() or (targets <= 0.0).any():
        raise ValueError("Every margin target must be finite and positive.")
    if not np.isfinite(base).all() or (base < 0.0).any():
        raise ValueError("base_weights must be finite and non-negative.")
    if names is not None and len(names) != k:
        raise ValueError(f"names must have {k} entries, got {len(names)}.")
    if distance_scale is not None:
        distance_scale = np.asarray(distance_scale, dtype=np.float64)
        if distance_scale.shape != (n,):
            raise ValueError(
                f"distance_scale must have shape ({n},), got {distance_scale.shape}."
            )
        if not np.isfinite(distance_scale).all() or (distance_scale <= 0.0).any():
            raise ValueError("distance_scale must be finite and positive.")
    lower, upper = _check_bounds(lower, upper)
    tolerance = float(tolerance)
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError(f"tolerance must be finite and positive, got {tolerance}.")
    if isinstance(max_iterations, bool) or int(max_iterations) != max_iterations:
        raise ValueError("max_iterations must be an integer.")
    max_iterations = int(max_iterations)
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")
    if k == 0:
        raise ValueError("bounded_raking needs at least one margin.")

    active = np.flatnonzero(base > 0.0)
    matrix_active = csr[active]
    base_active = base[active]
    support = matrix_active.T @ base_active
    unsupported = [_label(names, j) for j in np.flatnonzero(support <= 0.0)]
    if unsupported:
        raise RakingInfeasibleError(
            "These margins have no record with a positive starting weight, so "
            f"no weights can meet them: {_listed(unsupported)}."
        )
    needed = targets / support
    slack = 1e-12
    outside = [
        f"{_label(names, j)} needs ratio {needed[j]:.6g}"
        for j in np.flatnonzero(
            (needed < lower * (1.0 - slack)) | (needed > upper * (1.0 + slack))
        )
    ]
    if outside:
        raise RakingInfeasibleError(
            f"No weights with ratios in [{lower:g}, {upper:g}] meet these margins, "
            "each of which alone needs its records' average ratio outside the "
            f"bounds: {_listed(outside)}. Widen the bounds or pool the cells; "
            "raking never loosens them."
        )

    starting = base_active
    if distance_scale is not None:
        # Minimizing sum c d G(w / d) is the unit-scale problem on rows x / c
        # and starting weights c d: its estimates (x / c)' (c d r) = x' (d r)
        # are the margins' own, and its LP over [c d L, c d U] is the same.
        # Each row's stored entries are divided in place, so the matrix keeps
        # its structure and a unit scale leaves every sum's order unchanged.
        scale_active = distance_scale[active]
        matrix_active = sparse.csr_matrix(matrix_active, copy=True)
        matrix_active.data /= np.repeat(scale_active, np.diff(matrix_active.indptr))
        base_active = scale_active * base_active
    dual = _Dual(matrix_active, base_active, targets, lower, upper)
    multipliers = np.zeros(k)
    u = np.zeros(active.shape[0])
    ratio, curvature = dual.ratio(u)
    estimates = dual.transpose @ (base_active * ratio)
    error = float(_relative_errors(estimates, targets).max())
    trajectory = [error]
    mu = _MU_START
    iterations = 0
    stalled = False
    while error > tolerance and iterations < max_iterations:
        iterations += 1
        gradient = estimates - targets
        hessian = (
            dual.transpose @ matrix_active.multiply((base_active * curvature)[:, None])
        ).toarray()
        scale = np.maximum(
            dual.squared_transpose @ (base_active * ratio), np.finfo(float).tiny
        )
        accepted = False
        while mu <= _MU_MAX:
            system = hessian + np.diag(mu * scale)
            try:
                direction = np.linalg.solve(system, -gradient)
            except np.linalg.LinAlgError:
                mu *= 100.0
                continue
            slope = float(gradient @ direction)
            if not (np.isfinite(direction).all() and slope < 0.0):
                mu *= 100.0
                continue
            u_direction = matrix_active @ direction
            step = 1.0
            for _ in range(_MAX_HALVINGS):
                rest = dual.remainder(u, ratio, step * u_direction)
                if rest <= (1.0 - _ARMIJO) * step * (-slope):
                    accepted = True
                    break
                step *= 0.5
            if accepted:
                break
            mu *= 100.0
        if not accepted:
            stalled = True
            break
        multipliers = multipliers + step * direction
        u = matrix_active @ multipliers
        ratio, curvature = dual.ratio(u)
        estimates = dual.transpose @ (base_active * ratio)
        error = float(_relative_errors(estimates, targets).max())
        trajectory.append(error)
        mu = max(mu * 0.1, _MU_MIN) if step == 1.0 else min(mu * 10.0, _MU_MAX)

    if error > tolerance:
        errors = _relative_errors(estimates, targets)
        worst = [
            f"{_label(names, j)} off by {errors[j]:.3g}"
            for j in np.argsort(-errors)
            if errors[j] > tolerance
        ]
        verdict = _feasible(matrix_active, base_active, targets, lower, upper)
        stop = (
            "the line search found no further descent"
            if stalled
            else f"{max_iterations} iterations"
        )
        if verdict is False:
            raise RakingInfeasibleError(
                f"No weights with ratios in [{lower:g}, {upper:g}] meet the margins "
                "jointly (a linear program over the same bounds finds none). The "
                f"solver stopped after {stop} with {_listed(worst)}. Widen the "
                "bounds or pool the cells; raking never loosens them."
            )
        feasibility = (
            "a linear program over the same bounds finds weights that meet them"
            if verdict
            else "a linear program over the same bounds gave no verdict"
        )
        raise RakingConvergenceError(
            f"Raking stopped after {stop} with margins above the relative "
            f"tolerance {tolerance:g}: {_listed(worst)}. The margins are not "
            f"proven infeasible ({feasibility}); raise max_iterations or check "
            "the margins for near-conflicts."
        )

    weights = np.zeros(n)
    weights[active] = starting * ratio
    return RakingResult(
        weights=weights,
        multipliers=multipliers,
        estimates=estimates,
        targets=targets.copy(),
        iterations=iterations,
        max_relative_error=error,
        error_trajectory=np.asarray(trajectory),
        lower=lower,
        upper=upper,
        tolerance=tolerance,
    )
