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
names the margins, and the bounds are never loosened. It is raised only on a
proof, checked in exact rational arithmetic on the original rows, starting
weights, targets and bounds: a margin that no record with a positive starting
weight holds (read from the matrix's sparsity pattern), or multipliers, one
per margin, under which every ratio within the bounds falls short of what any
weights meeting the margins to the tolerance would give (a Farkas
certificate; see :func:`_proves_infeasible`). Float64 arithmetic and the
HiGHS linear program only propose multipliers: a margin's needed average
ratio proposes that margin alone, and the duals of a linear program that
minimizes the margins' total violation, as given and shifted so no record's
term is positive, propose the rest. Neither a float64
comparison nor a solver status is a verdict. A proposal the exact check does
not confirm proves nothing, nor does a computation that failed numerically:
an overflow, a linear program that ends in a model error or any other status,
or rounding that moves a returned weight outside its bounds or to zero raises
:class:`RakingError` or :class:`RakingConvergenceError`, saying the margins are
not proven infeasible.

Starting weights that already meet every margin to the tolerance, summed over
the original matrix, are returned unchanged (every ratio 1, inside any
bounds). The arguments are checked first (shapes, finite values, the bounds
themselves), but of the feasibility checks only the one that every margin
has a supporting record runs before this return: the needed-ratio check,
whose ``1e-12`` slack is tighter than the tolerance, and the scaled problem
come after, so neither a bound at 1 nor a ``distance_scale`` the solver
could not use refuses a start that needs no step.

The solver never trusts its own arithmetic for the answer. A scale that the
scaled rows, their squares or the starting weights cannot hold in float64 is
refused before the solve, and so is a margin whose Levenberg-Marquardt
damping (the sum of its rows' squares times the current weights) is not
finite, though each square is, at the start or at any later iterate (the
last one included, when the solve runs out of iterations). An iterate with
a non-finite value stops the solve, and a ``NaN`` error never
counts as within tolerance. The line search takes a trial step only when its
second-order remainder and the Armijo bound are both finite, so an infinite
remainder never passes, not even against an infinite bound. Before returning,
it refuses a weight that rounds to zero from a positive starting weight,
recomputes every margin from the original matrix and the weights it returns,
and every ratio from the original starting weights, and raises if any margin
or bound is missed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import NoReturn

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
_TINY = float(np.finfo(np.float64).tiny)
#: HiGHS's default limits on a constraint matrix entry (its options
#: ``small_matrix_value`` and ``large_matrix_value``): it drops an entry at or
#: below the first as zero, which can turn a feasible margin infeasible, and
#: refuses a model holding one at or above the second (``kModelError``).
_HIGHS_SMALL_MATRIX_VALUE = 1e-9
_HIGHS_LARGE_MATRIX_VALUE = 1e15
#: HiGHS's default ``infinite_bound``: it reads a bound at or above this as
#: infinite, which relaxes an upper bound but turns a lower bound into
#: ``+inf``, a different program.
_HIGHS_INFINITE_BOUND = 1e20
#: The largest power of two below that (about ``7.4e19``).
_HIGHS_BELOW_INFINITE = 2.0**66
#: A phase-one linear program whose reported slack objective (the summed
#: slacks on rows divided by their targets) is at most this, HiGHS's default
#: primal feasibility tolerance used here as a threshold on that sum, found
#: ratios close to the margins. HiGHS meets each row only to its own per-row
#: tolerance as well, so the ratios' true summed relative violation can exceed
#: it, and neither is a check at the caller's tolerance. It only words the
#: error message; it is no verdict.
_PHASE_ONE_MET = 1e-7
#: The certificate's slack on the ratio bounds: the returned weights' ratio
#: check allows a relative 1e-12, and float64 rounding of ``w / d`` and of the
#: bound adds less than ``2 ** -50``.
_CERTIFICATE_RATIO_SLACK = Fraction(1, 10**12) + Fraction(1, 2**50)
#: The certificate's further absolute slack on the lower ratio bound. Where
#: ``w / d`` or ``L (1 - 1e-12)`` falls in float64's subnormals, rounding is
#: absolute (up to ``2 ** -1075`` each), so a weight the ratio check accepts
#: can have an exact ratio up to about ``2 ** -1074`` below ``L (1 - slack)``:
#: at ``L = 2 ** -1074`` and ``d = 1.25``, ``d L`` rounds to ``2 ** -1074``,
#: whose exact ratio is ``0.8 L`` but whose float64 ratio is ``L``
#: (microcosm#1950's review of round 8). The upper bound is at least 1
#: (:func:`_check_bounds`), so ratios near it are normal and the relative
#: slack covers them.
_CERTIFICATE_LOWER_PAD = Fraction(1, 2**1073)
#: Records per block of the certificate's exact sums, which bounds the memory
#: their integers take.
_CERTIFICATE_BLOCK = 1 << 16


class RakingError(ValueError):
    """Raking could not return weights that meet every margin."""


class RakingInfeasibleError(RakingError):
    """No weights within the ratio bounds meet the margins."""


class RakingConvergenceError(RakingError):
    """The margins are not proven infeasible, but the solve did not meet them."""


@dataclass(frozen=True)
class RakingResult:
    """The minimum-KL weights for one margin set.

    Attributes:
        weights: The calibrated weights, aligned to the starting weights.
            Records whose starting weight is zero keep a zero weight.
        multipliers: The dual multiplier of each margin (``lambda``). With
            redundant margins these are one of many equivalent solutions;
            the weights are unique.
        estimates: Each margin's total under :attr:`weights`, summed over the
            original matrix.
        targets: Each margin's target.
        iterations: Newton iterations taken.
        max_relative_error: The largest ``|estimate - target| / target`` of
            :attr:`estimates`.
        error_trajectory: The solver's own largest relative margin error
            (over its scaled rows when ``distance_scale`` is set) before the
            first iteration and after each one. A start that already meets
            every margin is returned with no iteration, and its one entry is
            that start's error over the original matrix.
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
        # Checked before converting: SciPy's tocsr of a one-dimensional COO
        # array sums its duplicates in the caller's own arrays.
        if matrix.ndim != 2:
            raise ValueError("The constraint matrix must be two-dimensional.")
        # A copy, made canonical (sorted indices, duplicates summed, stored
        # zeros dropped), so sums run in one order whatever the caller's
        # storage and match dense input, which stores no zeros (a stored zero
        # times an overflowed weight would give a NaN margin sum).
        csr = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
        csr.sum_duplicates()
        csr.eliminate_zeros()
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

        A trial step can be large enough that ``u + s``, ``expm1(s)`` or the
        series' powers overflow (``np.where`` evaluates both branches on
        every ``s``), and the remainder is then infinite in float64. That is
        its value, not an error, so the overflow is not warned about (which
        changes no value): a total that is not finite is returned as
        ``inf``, and the one caller, the line search, halves the step unless
        :func:`_armijo_accepts` takes it, which needs the remainder and the
        Armijo bound both finite, so ``inf`` never passes.
        """
        with np.errstate(over="ignore"):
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
            with np.errstate(over="ignore"):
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


def _armijo_accepts(rest: float, step: float, slope: float) -> bool:
    """Whether the line search takes the trial step ``step``.

    The step is taken when its second-order remainder ``rest`` (see
    :meth:`_Dual.remainder`) is at most the Armijo bound
    ``(1 - c) * step * (-slope)``, and both are finite. An infinite remainder
    (a step that overflows it) never passes, not even against an infinite
    bound, which ``inf <= inf`` would accept; the bound is infinite only when
    the slope ``g' delta`` overflowed, and the caller also refuses such a
    direction before its line search.
    """
    bound = (1.0 - _ARMIJO) * step * (-slope)
    return math.isfinite(rest) and math.isfinite(bound) and rest <= bound


def _relative_errors(estimates: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Each margin's relative error. An error past float64's range is ``inf``,
    which every check reads as a miss, so the overflow is not warned about,
    and a solve that meets one raises its typed error under ``-W error`` too
    (at a subnormal lower bound, a ``2 ** 500`` entry at a starting weight of
    1.25 overshoots a ``2 ** -574`` target by more than float64's range)."""
    with np.errstate(over="ignore"):
        return np.abs(estimates - targets) / targets


def _missed(errors: np.ndarray, tolerance: float) -> np.ndarray:
    """Margins whose error is not within tolerance, worst first; ``NaN`` misses."""
    order = np.argsort(-np.nan_to_num(errors, nan=np.inf), kind="stable")
    return order[~(errors[order] <= tolerance)]


def _non_finite(**arrays: np.ndarray) -> str | None:
    """The names of the arrays holding a non-finite value, or ``None``."""
    bad = [name.replace("_", " ") for name, a in arrays.items() if not _finite(a)]
    return " and ".join(bad) if bad else None


def _finite(values: np.ndarray) -> bool:
    return bool(np.isfinite(values).all())


def _check_scaled(
    matrix: sparse.csr_matrix,
    unscaled: np.ndarray,
    base: np.ndarray,
    records: np.ndarray,
) -> None:
    """Refuse a ``distance_scale`` whose scaled problem float64 cannot hold.

    The solver works on rows ``x / c`` and starting weights ``c d``. A scale
    small enough that ``x / c`` overflows, or that ``c d`` underflows to zero,
    or large enough that ``c d`` overflows, leaves sums that are infinite or
    ``NaN``, which no tolerance check can be allowed to read. A scale small
    enough that ``(x / c) ** 2`` overflows, though ``x / c`` does not, makes
    the Levenberg-Marquardt damping of each margin the record falls in, which
    sums those squares, infinite: that margin's component of every step is
    then zero, so its multiplier cannot move and the solve stalls. (Finite
    squares can still overflow in the damping's sum;
    :func:`_check_damping` refuses that, with or without a scale.) A scale
    large enough that a positive entry of ``x / c`` underflows to zero drops
    the record from that margin's scaled sums.

    Args:
        matrix: The scaled rows ``x / c``, with the structure of the original.
        unscaled: The original rows' stored entries, aligned to
            ``matrix.data``.
        base: The scaled starting weights ``c d``.
        records: Each row's position in the caller's records.

    Raises:
        RakingError: Naming the records (by position) whose scaled row, its
            square or starting weight is not finite, whose scaled row lost a
            positive entry to zero, or whose scaled starting weight is zero.
    """
    entry_rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    with np.errstate(over="ignore", invalid="ignore"):
        squared = matrix.data * matrix.data
    lost = (
        ~np.isfinite(matrix.data)
        | ~np.isfinite(squared)
        | ((unscaled > 0.0) & ~(matrix.data > 0.0))
    )
    bad = np.zeros(matrix.shape[0], dtype=bool)
    bad[entry_rows[lost]] = True
    bad |= ~np.isfinite(base) | ~(base > 0.0)
    if bad.any():
        shown = [f"record {int(record)}" for record in records[bad]]
        raise RakingError(
            "distance_scale leaves a scaled problem float64 cannot hold: each "
            "row x / c must be finite, with a finite square and every "
            "positive entry still positive, and each starting weight c * d "
            f"finite and positive. It is not for {_listed(shown)}. That is a "
            "numerical failure: the margins are not proven infeasible."
        )


def _check_damping(
    damping: np.ndarray,
    names: Sequence[str] | None,
    *,
    scaled: bool,
    iterate: int = 0,
) -> None:
    """Refuse margins whose Levenberg-Marquardt damping is not finite.

    Each Newton system is damped by ``mu`` times each margin's
    ``sum_h x_hk ** 2 d_h r_h`` (over the scaled rows and starting weights
    when ``distance_scale`` is set); ``damping`` is that sum at the iterate
    a step is about to be formed from: the start (``iterate`` 0, where every
    ratio ``r_h`` is 1) or the weights after iteration ``iterate``. When the
    solve runs out of iterations, its last iterate's damping is checked too,
    though no step is formed from it: if it is not finite there, no further
    step could move those multipliers, so more iterations would not help,
    and the error says so rather than leaving the failure to the linear
    program's verdict. The sum
    can overflow though each square is finite: at the start (``x = 1e154``
    and ``d = 2`` give ``2e308``), or at a later iterate whose ratios have
    grown (``x = 1e150``, ``d = 1``: the start's ``1e300`` is finite, but the
    ratio ``1e10`` a target of ``1e160`` needs takes it to ``1e310``). The
    margin's component of every step is then zero or ``NaN``, the line search
    finds no descent, and the solve would end in an error that hides the
    cause: its linear program's verdict, which says nothing about the
    overflow.

    Raises:
        RakingError: Naming the margins (by name or position) and the
            iterate.
    """
    bad = np.flatnonzero(~np.isfinite(damping))
    if bad.size:
        rows = (
            "scaled rows x / c and weights c d r" if scaled else "rows and weights d r"
        )
        where = (
            "at the starting weights"
            if iterate == 0
            else f"at the weights after iteration {iterate}"
        )
        shown = [_label(names, j) for j in bad]
        raise RakingError(
            "The Levenberg-Marquardt damping, each margin's sum of squared row "
            f"entries times weights (over the {rows}), is not finite in float64 "
            f"for {_listed(shown)} {where}, so no step could move their "
            "multipliers. That is a numerical failure: the margins are not "
            "proven infeasible. Rescale the matrix or the starting weights."
        )


def _needed_ratios(
    matrix: sparse.csr_matrix, base: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Each margin's target over its support ``sum_h x_hk d_h``, or ``NaN``.

    That is the average ratio the margin alone needs of its records. The
    support can overflow (entries of 1 at two weights of ``1e308``) or
    underflow (an entry of ``1e-200`` at a weight of ``1e-200``) though the
    ratio is an ordinary number, and a support of ``inf`` or 0 would give a
    needed ratio of 0 or ``inf``: a false verdict. So each product
    ``x_hk d_h`` is formed as its mantissa product times a power of two
    (``frexp``), each margin's products are scaled by the power of two of
    its largest one before they are summed, and the ratio is the target's
    mantissa over that sum, times the remaining power of two. Scaling by a
    power of two is exact on every product it leaves normal; a product it
    pushes below the normal range is below ``2 ** -1020`` times the margin's
    largest, so its lost bits change the sum by far less than one rounding.
    A ratio that is still not a normal float64 number (its power of two
    over- or underflows) is ``NaN``.

    The ratio only proposes a margin to :func:`_proves_infeasible`, which
    decides in exact arithmetic: the support sum still rounds (``2 ** 19``
    entries of ``2 ** -53`` beside an entry of 1 sum to 1 in float64, though
    their exact sum is ``1 + 2 ** -34``), so a ratio just outside the bounds
    proves nothing by itself.

    ``matrix`` holds the rows of the records with a positive starting weight
    ``base``, and every margin has one with a positive entry.
    """
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    entry_mantissa, entry_exponent = np.frexp(matrix.data)
    base_mantissa, base_exponent = np.frexp(base)
    mantissa = entry_mantissa * base_mantissa[rows]
    exponent = entry_exponent.astype(np.int64) + base_exponent[rows]
    positive = matrix.data > 0.0
    # Each margin's largest product's power of two (a margin with no positive
    # entry, which never reaches here, keeps 0).
    floor = int(np.iinfo(np.int32).min)
    top = np.full(matrix.shape[1], floor, dtype=np.int64)
    np.maximum.at(top, matrix.indices[positive], exponent[positive])
    top = np.where(top == floor, 0, top)
    shift = np.where(positive, exponent - top[matrix.indices], 0)
    scaled = matrix.copy()
    with np.errstate(under="ignore"):
        scaled.data = np.ldexp(mantissa, shift.astype(np.intc))
    support = scaled.T @ np.ones(matrix.shape[0])
    target_mantissa, target_exponent = np.frexp(targets)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        needed = np.ldexp(
            target_mantissa / support, (target_exponent - top).astype(np.intc)
        )
        return np.where(np.isfinite(needed) & (needed >= _TINY), needed, np.nan)


def _parts(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each float64 value exactly as an integer times a power of two.

    The integers are Python ints in an object array (their products and
    shifts never overflow), the powers int64. ``frexp`` gives a mantissa in
    ``[0.5, 1)`` with 53 significant bits at most, so ``2 ** 53`` times it is
    an integer below ``2 ** 53``, held exactly in int64; subnormal values
    come back normalized, with powers below ``-1021``.
    """
    mantissa, exponent = np.frexp(np.asarray(values, dtype=np.float64))
    return (
        np.ldexp(mantissa, 53).astype(np.int64).astype(object),
        exponent.astype(np.int64) - 53,
    )


def _dyadic_total(mantissas: np.ndarray, powers: np.ndarray) -> Fraction:
    """The exact sum of ``mantissas * 2 ** powers`` (Python ints, int64 powers)."""
    if not mantissas.size:
        return Fraction(0)
    low = int(powers.min())
    total = int(np.left_shift(mantissas, (powers - low).astype(object)).sum())
    return Fraction(total) * Fraction(2) ** low


def _proves_infeasible(
    matrix: sparse.csr_matrix,
    base: np.ndarray,
    targets: np.ndarray,
    lower: float,
    upper: float,
    tolerance: float,
    multipliers: np.ndarray,
) -> bool:
    """Whether ``multipliers`` prove that no weights within the bounds meet the margins.

    The check runs in exact rational arithmetic on the original rows ``x``,
    starting weights ``d`` and targets ``T`` (each float64 value is an
    integer times a power of two, so every sum is an exact integer), and no
    float64 comparison or solver status enters it. For multipliers ``z``,
    one per margin, let ``c_h = d_h sum_k x_hk z_k``. Weights ``w = d r``
    with every ratio in ``[L, U]`` give
    ``sum_k z_k X'_k w = sum_h c_h r_h``, at most
    ``lhs = sum_h max(c_h L, c_h U)``. Weights that meet every margin to the
    relative tolerance ``t`` give at least
    ``rhs = sum_k z_k T_k - sum_k |z_k| (t T_k + a)``, with ``a`` the
    absolute padding below. So ``lhs < rhs`` proves
    that no weights within the bounds meet the margins to the tolerance (a
    Farkas certificate). Any ``z`` that passes is a proof, however it was
    found; a ``z`` that fails proves nothing.

    The region is loosened, never tightened, to every weight vector
    :func:`bounded_raking` could return and accept: the bounds by
    :data:`_CERTIFICATE_RATIO_SLACK`, and the lower bound further by
    :data:`_CERTIFICATE_LOWER_PAD` (``2 ** -1073``) for ratios that round in
    the subnormals, down to no lower than 0; and the tolerance by float64
    rounding of the margin sums over ``m`` records: at most ``m 2 ** -52`` relative,
    taken twice over, plus ``a = (m + 2) 2 ** -1073`` absolute, for products
    and sums that round in the subnormals, where rounding is absolute (a
    target of ``1.25e-309`` is summed there). A record with ``c_h > 0``
    under ``U = inf`` voids the certificate. The sums are formed in blocks
    of records, which bounds the memory their integers take.

    ``matrix`` and ``base`` hold the records with a positive starting weight.
    """
    multipliers = np.asarray(multipliers, dtype=np.float64)
    if multipliers.shape != (matrix.shape[1],) or not np.isfinite(multipliers).all():
        return False
    margins = np.flatnonzero(multipliers)
    if not margins.size:
        return False
    records = matrix.shape[0]
    rows = np.repeat(np.arange(records), np.diff(matrix.indptr))
    used = (matrix.data != 0.0) & (multipliers[matrix.indices] != 0.0)
    rows, columns, entries = rows[used], matrix.indices[used], matrix.data[used]
    # Exact sums of the positive and of the negative c_h.
    above, below = Fraction(0), Fraction(0)
    if rows.size:
        # Each record's run of entries (CSR keeps a record's entries together).
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        for first in range(0, starts.size, _CERTIFICATE_BLOCK):
            block = starts[first : first + _CERTIFICATE_BLOCK]
            stop = (
                int(starts[first + _CERTIFICATE_BLOCK])
                if first + _CERTIFICATE_BLOCK < starts.size
                else rows.size
            )
            span = slice(int(block[0]), stop)
            entry_mantissa, entry_power = _parts(entries[span])
            weight_mantissa, weight_power = _parts(multipliers[columns[span]])
            product = entry_mantissa * weight_mantissa
            power = entry_power + weight_power
            offsets = block - block[0]
            # sum_k x_hk z_k for each record, as an integer times 2 ** low.
            low = np.minimum.reduceat(power, offsets)
            run = np.repeat(
                np.arange(offsets.size), np.diff(np.r_[offsets, stop - block[0]])
            )
            sums = np.add.reduceat(
                np.left_shift(product, (power - low[run]).astype(object)), offsets
            )
            base_mantissa, base_power = _parts(base[rows[block]])
            c_mantissa = sums * base_mantissa
            c_power = low + base_power
            positive = np.fromiter(
                (value > 0 for value in c_mantissa), dtype=bool, count=c_mantissa.size
            )
            negative = np.fromiter(
                (value < 0 for value in c_mantissa), dtype=bool, count=c_mantissa.size
            )
            if positive.any() and not math.isfinite(upper):
                return False
            above += _dyadic_total(c_mantissa[positive], c_power[positive])
            below += _dyadic_total(c_mantissa[negative], c_power[negative])
    floor = max(
        Fraction(lower) * (1 - _CERTIFICATE_RATIO_SLACK) - _CERTIFICATE_LOWER_PAD,
        Fraction(0),
    )
    lhs = below * floor
    if above:
        lhs += above * Fraction(upper) * (1 + _CERTIFICATE_RATIO_SLACK)
    t = Fraction(tolerance) * (1 + Fraction(1, 2**50)) + Fraction(records, 2**51) * (
        1 + Fraction(tolerance)
    )
    pad = Fraction(records + 2, 2**1073)
    z = [Fraction(float(multipliers[j])) for j in margins]
    held = [Fraction(float(targets[j])) for j in margins]
    rhs = sum((v * T for v, T in zip(z, held, strict=True)), Fraction(0)) - sum(
        (abs(v) * (t * T + pad) for v, T in zip(z, held, strict=True)), Fraction(0)
    )
    return lhs < rhs


def _shifted(scaled: sparse.csr_matrix, duals: np.ndarray) -> np.ndarray | None:
    """``duals`` less one amount ``e``, chosen so every record's term is negative.

    For dual weights ``y`` on the rows divided by their targets, record
    ``h``'s term in :func:`_proves_infeasible` is ``c_h = sum_k a_hk y_k``,
    with ``a_hk`` its share of margin ``k``'s target. A record the program
    leaves above its lower bound has ``c_h = 0`` in exact arithmetic, but
    HiGHS meets that only to its dual feasibility tolerance (``1e-7``), and
    float64 rounds it, so ``c_h`` can come out slightly positive. Under
    ``U = inf`` one positive ``c_h`` voids the certificate, so the duals of
    a jointly infeasible problem proved nothing (microcosm#1950's round-8
    job: the 120-household fixture). Every share is non-negative, so
    subtracting ``e`` from every dual lowers ``c_h`` by ``e`` times the
    record's total share ``s_h``. ``e`` is twice the largest ``c_h / s_h``
    plus ``2 ** -40`` of the largest dual, for float64 rounding, and costs
    the certificate's right side about ``e`` per margin. ``c_h / s_h`` is
    the same in ``scaled``, the program's column-scaled coefficients, which
    are finite and within HiGHS's range. The result is only a proposal:
    :func:`_proves_infeasible` decides.

    Returns:
        The shifted duals, or ``None`` when ``e`` is not a positive finite
        number.
    """
    shares = np.asarray(scaled.sum(axis=1)).ravel()
    held = shares > 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        excess = (scaled @ duals)[held] / shares[held]
        largest = float(np.max(np.abs(duals), initial=0.0))
        shift = 2.0 * max(float(np.max(excess, initial=0.0)), 0.0) + 2.0**-40 * largest
    if not (math.isfinite(shift) and shift > 0.0):
        return None
    return duals - shift


def _feasible(
    matrix: sparse.csr_matrix,
    base: np.ndarray,
    targets: np.ndarray,
    lower: float,
    upper: float,
    tolerance: float = DEFAULT_MARGIN_TOLERANCE,
) -> bool | None:
    """Whether some ratios within the bounds meet the margins (HiGHS LP).

    The linear program minimizes the margins' total violation
    ``sum_k |sum_h a_hk r_h - 1|`` over the bounds (a phase-one program,
    which always has a solution), and its equality duals, as given and
    shifted by :func:`_shifted`, divided by the targets, propose multipliers
    to :func:`_proves_infeasible`. Only that
    exact check gives ``False``: HiGHS's statuses, its presolve and the
    scaling below decide only whether a proposal is found, never a verdict.
    (r4 of microcosm#1950 found a three-record problem with a feasible
    witness on its bounds that HiGHS called infeasible after presolve.)

    In the ratios ``r_h = w_h / d_h`` in ``[L, U]``, margin ``k`` is
    ``sum_h a_hk r_h = 1``, where ``a_hk = x_hk d_h / T_k`` is record
    ``h``'s share of the margin's target: each row is divided by its target.
    On the raw rows HiGHS met entries it cannot take (``x = 1e16`` is a model
    error, which SciPy reports as linprog status 2, as it does
    infeasibility). Each record's column is scaled too, by a power of two
    ``2 ** s_h``: the program's variable is ``y_h = 2 ** s_h r_h``, in
    ``[2 ** s_h L, 2 ** s_h U]``, with coefficients ``a_hk 2 ** -s_h``, the
    same problem (its rows divided by their targets are rounded, which
    matters only to the proposal). ``s_h`` is halfway, in powers of two, between the
    record's largest and smallest positive share, so its coefficients lie
    between about ``2 ** -(m / 2)`` and ``2 ** (m / 2)``, where ``2 ** m``
    is the spread of its shares. Scaling rows alone left a record whose
    weight is small beside its margins' targets (``d = 1e-10`` at ``T = 1``)
    with shares HiGHS would drop as zero, so a jointly infeasible problem
    that the raw rows proved infeasible got no verdict. Every share and
    coefficient is formed from float64 mantissas and integer powers of two
    (``frexp``), so none over- or underflows on the way, and scaling by a
    power of two changes no digit of a normal number.

    A scaled bound that float64 or HiGHS cannot hold as given is loosened,
    never tightened: a positive lower bound below float64's smallest normal
    value to 0, and one at or above HiGHS's ``infinite_bound`` (``1e20``,
    which it would read as ``+inf``) to ``2 ** 66``; an upper bound below
    the smallest normal value up to it, and one past float64's largest value
    to ``inf``. HiGHS itself reads a finite upper bound at or above ``1e20``
    as infinite. Each needs a share or a ratio bound far from 1 (shares near
    ``1e-300`` with a finite ``U``, or ``2 ** s U`` past ``1e20``), and none
    arises at ``L = 0`` and ``U = inf``.

    Returns:
        ``False`` only when the program's duals, or their negation, as given
        or shifted, pass :func:`_proves_infeasible` on the original rows,
        targets and bounds: no weights within the bounds meet the margins to
        the tolerance.
        ``True`` when HiGHS finds ratios within the bounds as given with a
        total violation of at most ``1e-7`` (this only words the error
        message). ``None``, with no verdict, otherwise: when the duals prove
        nothing, when HiGHS finds ratios only within loosened bounds, when
        any status but optimal ends the solve (a model error included), and
        before any solve when a positive entry's coefficient
        is not finite, is at or below HiGHS's ``small_matrix_value``
        (``1e-9``; HiGHS would drop it as zero, which can turn a feasible
        margin infeasible) or is at or above its ``large_matrix_value``
        (``1e15``; a model error), which happens only when a record's
        largest share is more than ``2 ** 57`` (about ``1.4e17``) times its
        smallest.
    """
    from scipy.optimize import linprog

    n = matrix.shape[0]
    rows = np.repeat(np.arange(n), np.diff(matrix.indptr))
    entry_mantissa, entry_exponent = np.frexp(matrix.data)
    base_mantissa, base_exponent = np.frexp(base)
    target_mantissa, target_exponent = np.frexp(targets)
    # Each share x d / T as a mantissa in [0.5, 1) times an integer power of
    # two: the mantissas' quotient lies in (0.25, 2), and frexp of it moves
    # its own power of two into the exponent exactly.
    mantissa, power = np.frexp(
        entry_mantissa * base_mantissa[rows] / target_mantissa[matrix.indices]
    )
    exponent = (
        power.astype(np.int64)
        + entry_exponent
        + base_exponent[rows]
        - target_exponent[matrix.indices]
    )
    positive = matrix.data > 0.0
    # Each record's largest and smallest positive share's power of two. A
    # record with no positive entry is in no margin; its column scale is 1.
    top = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
    bottom = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    np.maximum.at(top, rows[positive], exponent[positive])
    np.minimum.at(bottom, rows[positive], exponent[positive])
    held = top != np.iinfo(np.int64).min
    shift = np.zeros(n, dtype=np.int64)
    shift[held] = (top[held] + bottom[held]) // 2
    with np.errstate(over="ignore", under="ignore"):
        data = np.ldexp(mantissa, (exponent - shift[rows]).astype(np.intc))
    coefficients = data[positive]
    if not (
        np.isfinite(coefficients).all()
        and (coefficients > _HIGHS_SMALL_MATRIX_VALUE).all()
        and (coefficients < _HIGHS_LARGE_MATRIX_VALUE).all()
    ):
        return None
    # 2 ** s L and 2 ** s U are exact where they are normal numbers. A bound
    # float64 (ldexp rounds below the normal range and overflows above it) or
    # HiGHS (1e20 and up is infinite) cannot hold as given is loosened, never
    # tightened, so only the loosened program's infeasibility is a verdict.
    with np.errstate(over="ignore", under="ignore"):
        low = np.ldexp(np.full(n, lower), shift.astype(np.intc))
        high = np.ldexp(np.full(n, upper), shift.astype(np.intc))
    loosened = (
        ((low > 0.0) & (low < _TINY))
        | (low >= _HIGHS_INFINITE_BOUND)
        | (high < _TINY)
        | ((high >= _HIGHS_INFINITE_BOUND) & math.isfinite(upper))
    )
    low = np.where(low < _TINY, 0.0, np.minimum(low, _HIGHS_BELOW_INFINITE))
    high = np.maximum(high, _TINY)
    # Stored zeros (data 0) are dropped; no positive entry is 0 after the
    # range check above. eliminate_zeros compacts the index arrays in place,
    # and without the copy they are the original matrix's, which
    # _proves_infeasible then reads: a stored zero misaligned its rows and
    # entries (an IndexError; microcosm#1950's review of round 8).
    scaled = sparse.csr_matrix(
        (data, matrix.indices, matrix.indptr), shape=matrix.shape, copy=True
    )
    scaled.eliminate_zeros()
    k = matrix.shape[1]
    # Each margin's violation is p_k + q_k, with p_k - q_k its slack.
    slack = sparse.identity(k, format="csr")
    result = linprog(
        c=np.r_[np.zeros(n), np.ones(2 * k)],
        A_eq=sparse.hstack([scaled.T.tocsr(), slack, -slack], format="csr"),
        b_eq=np.ones(k),
        bounds=np.vstack(
            [
                np.column_stack([low, high]),
                np.column_stack([np.zeros(2 * k), np.full(2 * k, np.inf)]),
            ]
        ),
        method="highs",
    )
    if getattr(result, "status", None) != 0:
        return None
    violation = getattr(result, "fun", None)
    if violation is None or not math.isfinite(violation):
        return None
    duals = getattr(getattr(result, "eqlin", None), "marginals", None)
    if violation > 0.0 and duals is not None:
        # The duals weight rows divided by their targets; divided by the
        # targets too, they weight the original rows. Either sign is tried,
        # as given and then shifted (see _shifted): a proposal costs nothing
        # but the check.
        duals = np.asarray(duals, dtype=np.float64)
        for weights in (
            duals,
            -duals,
            _shifted(scaled, duals),
            _shifted(scaled, -duals),
        ):
            if weights is None:
                continue
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                multipliers = weights / targets
            if _proves_infeasible(
                matrix, base, targets, lower, upper, tolerance, multipliers
            ):
                return False
    if violation <= _PHASE_ONE_MET:
        return None if loosened.any() else True
    return None


def _fail(
    stop: str,
    errors: np.ndarray,
    matrix: sparse.csr_matrix,
    base: np.ndarray,
    targets: np.ndarray,
    lower: float,
    upper: float,
    tolerance: float,
    names: Sequence[str] | None,
) -> NoReturn:
    """Raise for a solve that did not meet every margin.

    ``matrix`` and ``base`` are the original rows and starting weights of the
    records with a positive starting weight, so the linear program that tells
    an infeasible margin set from a stalled solve never reads scaled values.

    Raises:
        RakingInfeasibleError: When the linear program's duals prove, in
            exact arithmetic, that no weights within the bounds meet the
            margins to the tolerance (see :func:`_feasible` and
            :func:`_proves_infeasible`).
        RakingConvergenceError: Otherwise: the program reported a
            phase-one slack objective of at most ``1e-7`` (met by HiGHS only
            to its per-row tolerance, and not a check at ``tolerance``), or
            gave no verdict
            (duals that prove nothing, a model error, another status,
            coefficients HiGHS cannot hold even after scaling, or weights
            found only within bounds loosened for HiGHS), so the margins are
            not proven infeasible.
    """
    missed = _missed(errors, tolerance)
    worst = [f"{_label(names, j)} off by {errors[j]:.3g}" for j in missed]
    shown = (
        f"margins above the relative tolerance {tolerance:g}: {_listed(worst)}"
        if worst
        else "no margin measured above the relative tolerance"
    )
    verdict = _feasible(matrix, base, targets, lower, upper, tolerance)
    if verdict is False:
        raise RakingInfeasibleError(
            f"No weights with ratios in [{lower:g}, {upper:g}] meet the margins "
            "jointly (multipliers from a linear program over the same bounds "
            "prove it in exact arithmetic). The "
            f"solver stopped after {stop}, with {shown}. Widen the "
            "bounds or pool the cells; raking never loosens them."
        )
    feasibility = (
        "a linear program over the same bounds reports a phase-one slack "
        f"objective of at most {_PHASE_ONE_MET:g}, met only to HiGHS's "
        "per-row feasibility tolerance; it is not a check at the tolerance "
        "above"
        if verdict
        else "a linear program over the same bounds gave no verdict"
    )
    raise RakingConvergenceError(
        f"Raking stopped after {stop}, with {shown}. The margins are not "
        f"proven infeasible ({feasibility}); raise max_iterations or check "
        "the margins for near-conflicts."
    )


def _check_ratios(
    weights: np.ndarray,
    base: np.ndarray,
    lower: float,
    upper: float,
    records: np.ndarray,
) -> None:
    """Refuse returned weights whose ratio to the starting weight leaves the bounds.

    The solver keeps every ratio inside ``[L, U]``, so only float64 rounding
    of the product ``d r`` (a subnormal or overflowing weight) can move a
    returned weight outside; the same relative slack as the needed-ratio
    check absorbs ordinary rounding. A ``NaN`` or infinite ratio is outside.
    That is a numerical failure, not a proof that no weights within the
    bounds meet the margins, so it raises the plain :class:`RakingError`:
    the bounds ladder then tries its next rung instead of skipping its
    bounded rungs, as it does on :class:`RakingInfeasibleError`.

    Raises:
        RakingError: Naming the records (by position) and ratios, and saying
            the bounds are not proven infeasible.
    """
    slack = 1e-12
    with np.errstate(over="ignore", invalid="ignore"):
        ratios = weights / base
    inside = (
        np.isfinite(ratios)
        & (ratios >= lower * (1.0 - slack))
        & (ratios <= upper * (1.0 + slack))
    )
    if not inside.all():
        shown = [
            f"record {int(records[i])} at ratio {ratios[i]:.6g}"
            for i in np.flatnonzero(~inside)
        ]
        raise RakingError(
            f"The returned weights leave the ratio bounds [{lower:g}, {upper:g}] "
            f"of their starting weights after float64 rounding of d r: "
            f"{_listed(shown)}. That is a numerical failure: the bounds are not "
            "proven infeasible. Raking never loosens the bounds and never "
            "returns weights outside them; rescale the starting weights."
        )


def _check_positive(
    weights: np.ndarray, base: np.ndarray, ratio: np.ndarray, records: np.ndarray
) -> None:
    """Refuse a returned weight that rounds to zero from a positive start.

    Raking's weights are ``d clip(exp(u), L, U)``, positive for every
    positive starting weight in exact arithmetic, and callers read a zero
    weight as a zero starting weight. In float64 the product ``d r`` can
    round to 0 (``d = 5e-324`` at ``r = 0.2``), and with ``L = 0`` so can the
    ratio itself (``exp(u)`` below float64's smallest subnormal), and the
    ratio check reads a ratio of 0 as inside ``[0, U]``. Such a weight is
    refused rather than returned as 0, whose meaning (a record raking leaves
    at zero) it does not have. That is a numerical failure, not
    infeasibility.

    Raises:
        RakingError: Naming the records (by position), their starting weights
            and ratios.
    """
    lost = np.flatnonzero(~(weights > 0.0))
    if lost.size:
        shown = [
            f"record {int(records[i])} (starting weight {base[i]:.6g}, ratio "
            f"{ratio[i]:.6g})"
            for i in lost
        ]
        raise RakingError(
            "Returned weights round to zero in float64 though their starting "
            f"weights are positive: {_listed(shown)}. Raking keeps such weights "
            "positive, so it does not return them; the margins are not proven "
            "infeasible. Rescale the starting weights."
        )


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
            leave raking unbounded (weights for positive starting weights
            stay positive; one that rounds to zero raises).
        tolerance: The largest relative margin error the solution may leave.
        max_iterations: The cap on Newton iterations.
        names: Optional margin names for error messages.
        distance_scale: Optional ``n`` positive weights ``c_h`` on each
            record's distance term (see the module docstring). Unset, every
            ``c_h`` is 1.

    Returns:
        A :class:`RakingResult` whose weights meet every margin to
        ``tolerance``, checked over the original matrix, with every ratio to
        a positive starting weight inside ``[lower, upper]`` (to a relative
        ``1e-12`` in float64, and, where the ratio is subnormal, to about
        ``2 ** -1074``) and every weight for a positive starting weight
        positive. When the
        starting weights already meet every margin so, they are returned
        unchanged with no iteration, after the argument checks and, of the
        feasibility checks, only the supporting-record one: before the
        needed-ratio check and before ``distance_scale`` is applied to the
        matrix or its float64 limits checked.

    Raises:
        RakingError: If ``distance_scale`` makes a scaled row ``x / c``, its
            square ``(x / c) ** 2`` (which the damping sums) or a scaled
            starting weight ``c * d`` non-finite, a positive entry of
            ``x / c`` zero, or ``c * d`` zero; or if a margin's damping, the
            sum of its rows' squares times the current weights (scaled or
            not), is not finite at the start or at any later iterate, the
            last one included when the solve runs out of iterations; or if
            float64 rounding of ``d r`` moves a returned weight's ratio to its
            starting weight outside the bounds, or rounds a returned weight
            to zero though its starting weight is positive. Each is a
            numerical failure, not proven infeasibility.
        RakingInfeasibleError: Only when no weights within the bounds meet
            the margins to the tolerance, proven: a margin has no record
            with a positive starting weight and a positive entry, or exact
            arithmetic on the original rows, starting weights, targets and
            bounds confirms a certificate (see :func:`_proves_infeasible`)
            for a margin alone, proposed when its needed average ratio
            (checked only when the start misses a margin) lies outside the
            bounds or is not a normal float64 number, or (after the solver
            stops) for the margins jointly, proposed by a linear program's
            duals. A proposal the exact check does not confirm gives no
            verdict.
        RakingConvergenceError: If the margins are not proven infeasible but
            the solver stopped first: at ``max_iterations``, when the line
            search stalls, when an iterate turns non-finite, or when the
            returned weights miss a margin over the original matrix.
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
    # Support is read from the sparsity pattern, not from the sum
    # sum_h x_hk d_h, which can underflow to 0 (entries of 1e-200 at weights
    # of 1e-200) though a record holds the margin: a margin is unsupported
    # only when no record with a positive starting weight has a positive
    # entry in it (entries are non-negative; _as_matrix checks it).
    held = np.zeros(k, dtype=bool)
    held[matrix_active.indices[matrix_active.data > 0.0]] = True
    unsupported = [_label(names, j) for j in np.flatnonzero(~held)]
    if unsupported:
        raise RakingInfeasibleError(
            "These margins have no record with a positive starting weight and "
            "a positive entry, so no weights can meet them: "
            f"{_listed(unsupported)}."
        )
    # A start that already meets every margin, summed over the original
    # matrix, needs no step. Return it before the needed-ratio check, whose
    # 1e-12 slack is tighter than the tolerance (a bound at 1 would refuse a
    # margin the start meets within tolerance), and before the scaled problem
    # is formed, whose float64 limits would otherwise refuse a scale the
    # solve never uses. Every ratio is 1, which _check_bounds keeps inside
    # [L, U]. On an unscaled call this is the result the solver would return:
    # the same weights, sums and checks, with no iteration.
    weights = np.zeros(n)
    weights[active] = base_active
    estimates = csr.T @ weights
    errors = _relative_errors(estimates, targets)
    if not _missed(errors, tolerance).size:
        _check_ratios(weights[active], base_active, lower, upper, active)
        return RakingResult(
            weights=weights,
            multipliers=np.zeros(k),
            estimates=estimates,
            targets=targets.copy(),
            iterations=0,
            max_relative_error=float(errors.max()),
            error_trajectory=np.asarray([float(errors.max())]),
            lower=lower,
            upper=upper,
            tolerance=tolerance,
        )

    # Each margin's needed average ratio, computed so that its support's
    # over- or underflow cannot give a false 0 or inf; NaN where the ratio is
    # not a normal float64 number. A ratio outside the bounds, or NaN, only
    # proposes the margin: exact arithmetic decides (the support sum still
    # rounds in float64).
    needed = _needed_ratios(matrix_active, base_active, targets)
    slack = 1e-12
    with np.errstate(invalid="ignore"):
        proposed = (
            np.isnan(needed)
            | (needed < lower * (1.0 - slack))
            | (needed > upper * (1.0 + slack))
        )
    outside = []
    for j in np.flatnonzero(proposed):
        unit = np.zeros(k)
        for sign, side in ((1.0, f"above {upper:g}"), (-1.0, f"below {lower:g}")):
            unit[j] = sign
            if _proves_infeasible(
                matrix_active, base_active, targets, lower, upper, tolerance, unit
            ):
                ratio = (
                    f"ratio {needed[j]:.6g}"
                    if np.isfinite(needed[j])
                    else f"a ratio {side}"
                )
                outside.append(f"{_label(names, j)} needs {ratio}")
                break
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
        unscaled = matrix_active.data
        matrix_active = sparse.csr_matrix(matrix_active, copy=True)
        with np.errstate(over="ignore", under="ignore"):
            matrix_active.data /= np.repeat(scale_active, np.diff(matrix_active.indptr))
            base_active = scale_active * base_active
        _check_scaled(matrix_active, unscaled, base_active, active)
    dual = _Dual(matrix_active, base_active, targets, lower, upper)
    multipliers = np.zeros(k)
    u = np.zeros(active.shape[0])
    ratio, curvature = dual.ratio(u)
    estimates = dual.transpose @ (base_active * ratio)
    error = float(_relative_errors(estimates, targets).max())
    trajectory = [error]
    mu = _MU_START
    iterations = 0
    stop: str | None = None
    broken = _non_finite(margin_estimates=estimates)
    if broken is not None:
        stop = f"the starting weights gave non-finite {broken}"
    # A NaN error is never within tolerance: every test reads
    # ``not (error <= tolerance)``, never ``error > tolerance``.
    while stop is None and not (error <= tolerance) and iterations < max_iterations:
        iterations += 1
        # The damping at the current iterate, checked before any step is
        # formed from it: at the start (iteration 1) and at every later
        # iterate, whose grown ratios can overflow it though the start's
        # did not.
        damping = dual.squared_transpose @ (base_active * ratio)
        _check_damping(
            damping,
            names,
            scaled=distance_scale is not None,
            iterate=iterations - 1,
        )
        gradient = estimates - targets
        hessian = (
            dual.transpose @ matrix_active.multiply((base_active * curvature)[:, None])
        ).toarray()
        scale = np.maximum(damping, np.finfo(float).tiny)
        accepted = False
        while mu <= _MU_MAX:
            system = hessian + np.diag(mu * scale)
            try:
                direction = np.linalg.solve(system, -gradient)
            except np.linalg.LinAlgError:
                mu *= 100.0
                continue
            slope = float(gradient @ direction)
            # A slope that overflowed to -inf would make every Armijo bound
            # infinite; such a direction is refused like a non-descent one.
            if not (
                np.isfinite(direction).all() and math.isfinite(slope) and slope < 0.0
            ):
                mu *= 100.0
                continue
            u_direction = matrix_active @ direction
            step = 1.0
            for _ in range(_MAX_HALVINGS):
                rest = dual.remainder(u, ratio, step * u_direction)
                if _armijo_accepts(rest, step, slope):
                    accepted = True
                    break
                step *= 0.5
            if accepted:
                break
            mu *= 100.0
        if not accepted:
            stop = "the line search found no further descent"
            break
        multipliers = multipliers + step * direction
        u = matrix_active @ multipliers
        ratio, curvature = dual.ratio(u)
        estimates = dual.transpose @ (base_active * ratio)
        error = float(_relative_errors(estimates, targets).max())
        trajectory.append(error)
        broken = _non_finite(
            multipliers=multipliers, weight_ratios=ratio, margin_estimates=estimates
        )
        if broken is not None:
            stop = f"iteration {iterations} gave non-finite {broken}"
            break
        mu = max(mu * 0.1, _MU_MIN) if step == 1.0 else min(mu * 10.0, _MU_MAX)

    if stop is None and not (error <= tolerance):
        # The solve ran out of iterations, so no step was formed from its
        # last iterate and that iterate's damping was never checked. Check it
        # now: if it overflowed there, no further step could move those
        # multipliers and more iterations would not help, which the error
        # says, where the linear program's verdict below would only say the
        # solve stopped. Only this failure path forms it; a solve that met
        # the margins needs no further step.
        _check_damping(
            dual.squared_transpose @ (base_active * ratio),
            names,
            scaled=distance_scale is not None,
            iterate=iterations,
        )
        stop = f"{max_iterations} iterations"
    if stop is not None:
        errors = _relative_errors(estimates, targets)
        _fail(
            stop,
            errors,
            csr[active],
            starting,
            targets,
            lower,
            upper,
            tolerance,
            names,
        )

    weights = np.zeros(n)
    weights[active] = starting * ratio
    # A positive starting weight's weight is positive in exact arithmetic;
    # one the product rounds to 0 is refused, before the margin recheck, so
    # the error names that cause rather than a missed margin.
    _check_positive(weights[active], starting, ratio, active)
    # The solver met the margins on its own sums. Check the answer as the
    # caller receives it: each margin summed over the original matrix and the
    # returned weights, and each ratio against the original starting weight.
    estimates = csr.T @ weights
    errors = _relative_errors(estimates, targets)
    if _missed(errors, tolerance).size:
        scaled = (
            "; it solved rows scaled by distance_scale, which can lose float64 "
            "precision"
            if distance_scale is not None
            else ""
        )
        _fail(
            "meeting the margins on its own sums, but the returned weights "
            f"summed over the original matrix miss them{scaled}",
            errors,
            csr[active],
            starting,
            targets,
            lower,
            upper,
            tolerance,
            names,
        )
    _check_ratios(weights[active], starting, lower, upper, active)
    return RakingResult(
        weights=weights,
        multipliers=multipliers,
        estimates=estimates,
        targets=targets.copy(),
        iterations=iterations,
        max_relative_error=float(errors.max()),
        error_trajectory=np.asarray(trajectory),
        lower=lower,
        upper=upper,
        tolerance=tolerance,
    )
