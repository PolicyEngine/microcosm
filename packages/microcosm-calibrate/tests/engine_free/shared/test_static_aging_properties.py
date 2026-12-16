"""Property tests for static aging's solver verdicts, targets and receipts.

Each property runs over inputs whose magnitudes span float64: subnormal
(``5e-324``), tiny (``1e-300``), ordinary, huge (``1e300``) and near the
largest float (``1e308``), mixed within one input. Every reference value is
computed in exact rational arithmetic (:class:`fractions.Fraction`) and
rounded once, so it holds at any of those scales.

The properties guard the Sol review r3 findings on microcosm#1950:

1. :func:`bounded_raking` never calls a problem infeasible when weights
   within the bounds meet its margins (finding 1). It may return weights that
   pass its documented checks, or raise another :class:`RakingError`.
2. :func:`weight_shift`'s numbers are finite, or ``None`` with a reason, and
   it raises nothing but a documented ``ValueError`` and warns of nothing
   (finding 4).
3. Under ``anchor="frame"``, a cell with a positive frame count and positive
   projection counts gets a positive, finite target that matches the exact
   product and quotient, or the year raises a ``ValueError`` naming the cell
   and the year; the ladder never pools away a target that rounded to zero
   (finding 2).
4. Every share static aging reports lies in ``[0, 1]`` and matches the exact
   share, or is ``None`` with a reason; the receipts' numbers are finite or
   withheld with a reason (finding 4).

Properties 3 and 4 run ``method="raking"``: the Adam path solves in float32
(``torch``), which cannot hold these magnitudes, and the targets and shares
under test are computed before either solve. Their frames keep the
weight-entity totals in float64's range, since the year's mass change divides
those totals.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, event, example, given, settings
from hypothesis import strategies as st
from scipy import sparse

from microcosm.calibrate import (
    BOUNDS_LADDER,
    RAKING,
    CellPooling,
    DemographicProjection,
    NestedMargin,
    RakingError,
    RakingInfeasibleError,
    bounded_raking,
    static_aging,
    weight_shift,
)
from microcosm.calibrate import raking as raking_module
from microcosm.calibrate.raking import DEFAULT_MARGIN_TOLERANCE
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

BASE_YEAR = 2024
YEAR = 2025
SCHEMA = EntitySchema(group_entities=("household",))

_MAX = sys.float_info.max
#: The smallest normal float64; below it a value keeps fewer than 53 bits.
_TINY = sys.float_info.min
#: The relative slack bounded_raking documents on each returned ratio.
_RATIO_SLACK = Fraction(1, 10**12)

_SUBNORMAL = st.one_of(
    st.just(5e-324),
    st.just(1e-309),
    st.floats(min_value=5e-324, max_value=2e-308, allow_subnormal=True),
)
_TINY_BAND = st.one_of(st.just(1e-300), st.floats(min_value=1e-301, max_value=1e-299))
_ORDINARY = st.one_of(st.just(1.0), st.floats(min_value=1e-3, max_value=1e3))
_HUGE = st.one_of(st.just(1e300), st.floats(min_value=1e299, max_value=1e301))
_NEAR_MAX = st.one_of(st.just(1e308), st.floats(min_value=1e307, max_value=_MAX))
#: One positive value from any of the five bands.
_MAGNITUDE = st.one_of(_SUBNORMAL, _TINY_BAND, _ORDINARY, _HUGE, _NEAR_MAX)
#: A non-negative entry: zero or any band.
_ENTRY = st.one_of(st.just(0.0), _MAGNITUDE)


def _to_float(value: Fraction) -> float | None:
    """``value`` rounded once to float64, or ``None`` past its largest value."""
    try:
        return float(value)
    except OverflowError:
        return None


def _close(value: float, exact: Fraction, rel: float) -> bool:
    """Whether ``value`` is within ``rel`` of ``exact``, relatively, exactly."""
    return abs(Fraction(value) - exact) <= abs(exact) * Fraction(rel)


def _matches(value: float, exact: Fraction, *, rel: float = 1e-9) -> bool:
    """Whether ``value`` matches ``exact`` to ``rel``, or to an absolute
    ``_TINY`` where ``exact`` rounds into the subnormals."""
    expected = _to_float(exact)
    return expected is not None and math.isclose(
        value, expected, rel_tol=rel, abs_tol=_TINY
    )


def _assert_finite_or_withheld(
    what: str,
    record: Mapping[str, object],
    reasons: Mapping[str, Mapping[str, str] | None],
) -> None:
    """Each named number is finite, or ``None`` with a non-empty reason.

    ``reasons`` maps each number to the record's reason map that must explain
    its ``None``; a ``None`` map means the contract allows a bare ``None``
    there. Any other float the record holds must be finite too.
    """
    for name, why in reasons.items():
        value = record[name]
        if value is None:
            if why is None:
                continue
            reason = why.get(name)
            assert isinstance(reason, str) and reason.strip(), (
                f"{what}.{name} is None with no reason; reasons: {dict(why)}"
            )
            continue
        assert isinstance(value, int | float) and not isinstance(value, bool), (
            f"{what}.{name} = {value!r} is not a number"
        )
        assert math.isfinite(value), f"{what}.{name} = {value!r} is not finite"
    for name, value in record.items():
        if isinstance(value, float):
            assert math.isfinite(value), f"{what}.{name} = {value!r} is not finite"


# ---------------------------------------------------------------------------
# Property 1 (finding 1): proven-or-indeterminate verdicts.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RakingCase:
    """A bounded raking problem with a witness: weights within the bounds
    whose exact margins are within ``_WITNESS_GAP`` of ``targets``."""

    matrix: tuple[tuple[float, ...], ...]
    base: tuple[float, ...]
    targets: tuple[float, ...]
    witness: tuple[float, ...]
    lower: float
    upper: float
    max_iterations: int


#: Powers of two across many binades (r4 of microcosm#1950 found a false
#: verdict on entries from ``2 ** -28`` to ``2 ** 14``).
_BINADE = st.integers(min_value=-80, max_value=80).map(lambda power: 2.0**power)
_RAKING_MAGNITUDE = st.one_of(_MAGNITUDE, _BINADE)
_RAKING_ENTRY = st.one_of(st.just(0.0), _RAKING_MAGNITUDE)

#: How far, relatively, a case's targets may lie from its witness's exact
#: margins: within the 1e-9 tolerance, so the witness meets them as the solver
#: accepts them. Targets are moved by up to 5e-10 (r4 advisor check: a margin
#: met to the tolerance on its bound was refused with "needs ratio").
_WITNESS_GAP = 6e-10
_TARGET_SHIFTS = (0.0, 0.0, 1e-10, -1e-10, 5e-10, -5e-10)

_LOWERS = (0.0, 1e-300, 0.25, 0.5, 0.9, 1.0)
_UPPERS = (1.0, 1.25, 1.9, 3.0, 1e10, 1e300, math.inf)
#: One and two iterations reach the linear program's verdict on most inputs.
_ITERATIONS = (1, 2, 5, 100)


def _ratio_inside(weight: float, base: float, lower: float, upper: float) -> bool:
    ratio = Fraction(weight) / Fraction(base)
    return ratio >= Fraction(lower) and (math.isinf(upper) or ratio <= Fraction(upper))


def _exact_margins(
    matrix: Sequence[Sequence[float]], weights: Sequence[float]
) -> list[Fraction]:
    return [
        sum(
            (
                Fraction(row[j]) * Fraction(w)
                for row, w in zip(matrix, weights, strict=True)
            ),
            Fraction(0),
        )
        for j in range(len(matrix[0]))
    ]


@st.composite
def _feasible_raking_cases(draw: st.DrawFn) -> _RakingCase:
    """Feasible by construction: a non-negative matrix, positive starting
    weights ``d``, ratios ``r`` inside ``[L (1 + 1e-6), U (1 - 1e-6)]`` or
    exactly on a finite bound (where the solver's own ratios end up; r4 of
    microcosm#1950 found a false verdict on such a witness), and targets
    ``X' (d r)`` moved by a relative shift of 0, ``1e-10`` or ``5e-10``,
    kept when finite, positive and within ``_WITNESS_GAP`` of the witness's
    exact margins (so the witness meets them to the tolerance)."""
    lower = draw(st.sampled_from(_LOWERS))
    upper = draw(st.sampled_from(_UPPERS))
    low, high = lower * (1.0 + 1e-6), upper * (1.0 - 1e-6)
    assume(lower < upper and low <= high)
    n = draw(st.integers(min_value=1, max_value=5))
    k = draw(st.integers(min_value=1, max_value=3))
    matrix = [[draw(_RAKING_ENTRY) for _ in range(k)] for _ in range(n)]
    for j in range(k):  # every margin holds a record
        matrix[draw(st.integers(min_value=0, max_value=n - 1))][j] = draw(
            _RAKING_MAGNITUDE
        )
    base = [draw(_RAKING_MAGNITUDE) for _ in range(n)]
    sides = [draw(st.sampled_from(("inside", "lower", "upper"))) for _ in range(n)]
    raw = [draw(st.one_of(_MAGNITUDE, st.floats(0.0, 4.0))) for _ in range(n)]
    ratios = [
        lower
        if side == "lower"
        else upper
        if side == "upper" and math.isfinite(upper)
        else min(max(value, low), high)
        for side, value in zip(sides, raw, strict=True)
    ]
    witness = [d * r for d, r in zip(base, ratios, strict=True)]
    assume(all(math.isfinite(w) for w in witness))
    # A product rounded in the subnormals can leave the bounds: drop it.
    assume(
        all(
            _ratio_inside(w, d, lower, upper)
            for w, d in zip(witness, base, strict=True)
        )
    )
    shift = Fraction(draw(st.sampled_from(_TARGET_SHIFTS)))
    targets = []
    for exact in _exact_margins(matrix, witness):
        value = _to_float(exact * (1 + shift))
        assume(value is not None and value > 0.0 and _close(value, exact, _WITNESS_GAP))
        targets.append(value)
    return _RakingCase(
        matrix=tuple(tuple(row) for row in matrix),
        base=tuple(base),
        targets=tuple(targets),
        witness=tuple(witness),
        lower=lower,
        upper=upper,
        max_iterations=draw(st.sampled_from(_ITERATIONS)),
    )


#: Finding 1, first input: one Newton iteration, then HiGHS ends in a model
#: error (SciPy status 2) and the wrapper read it as joint infeasibility,
#: though ``w = 2`` is feasible.
_F1_MODEL_ERROR = _RakingCase(
    matrix=((1e16,),),
    base=(1.0,),
    targets=(2e16,),
    witness=(2.0,),
    lower=0.5,
    upper=3.0,
    max_iterations=1,
)
#: Finding 1, second input: the support sum ``2e308`` overflows, so the
#: needed ratio comes out 0, below ``L = 0.5``; the true ratio is 0.75.
_F1_SUPPORT_OVERFLOW = _RakingCase(
    matrix=((1.0,), (1.0,)),
    base=(1e308, 1e308),
    targets=(1.5e308,),
    witness=(0.75 * 1e308, 0.75 * 1e308),
    lower=0.5,
    upper=2.0,
    max_iterations=100,
)
#: Finding 1's class, its other failure mode: the support sum
#: ``1e-200 * 1e-200`` underflows to 0, so the margin looked unsupported. The
#: witness ratio is ``1e100`` and ``T`` is the correctly rounded margin.
_F1_SUPPORT_UNDERFLOW = _RakingCase(
    matrix=((1e-200,),),
    base=(1e-200,),
    targets=(1e-200 * 1e-100,),
    witness=(1e-100,),
    lower=0.0,
    upper=math.inf,
    max_iterations=100,
)
#: Finding 7: ``5e-324 * 0.2`` rounds to 0, so a positive starting weight
#: came back as 0. The witness keeps it at ``5e-324`` (ratio 1).
_F7_WEIGHT_ROUNDS_TO_ZERO = _RakingCase(
    matrix=((1.0,), (1.0,)),
    base=(5e-324, 1.0),
    targets=(0.2,),
    witness=(5e-324, 0.2),
    lower=0.0,
    upper=math.inf,
    max_iterations=100,
)
#: Not in the review; the same class as finding 1. Both records rake by 1.8,
#: and ``5e-324 * 1.8`` rounds to ``1e-323``, a ratio of 2 above ``U = 1.9``.
#: The witness ``(1.8, 5e-324)`` meets the margin with ratios 1.8 and 1, so
#: the problem is feasible and a rounding escape is a numerical failure, not
#: proof of infeasibility. At 475ab9d test_raking.py's
#: ``test_returned_weights_outside_the_bounds_are_refused`` asserts
#: ``RakingInfeasibleError`` on this input; the two cannot both pass.
_SUBNORMAL_ROUNDING = _RakingCase(
    matrix=((1.0,), (1.0,)),
    base=(1.0, 5e-324),
    targets=(1.8,),
    witness=(1.8, 5e-324),
    lower=0.0,
    upper=1.9,
    max_iterations=100,
)


#: r4 of microcosm#1950: a witness on both bounds (ratios 4, 0.5 and 0.5)
#: and entries from ``2 ** -28`` to ``2 ** 14``, with targets exactly
#: ``X' w``. After one Newton iteration HiGHS's presolve called the
#: feasibility program infeasible, and the solver raised
#: ``RakingInfeasibleError``.
_R4_PRESOLVE = _RakingCase(
    matrix=((16384.0, 512.0), (2.0**-21, 2.0**-14), (2.0**-28, 2.0**-25)),
    base=(0.0625, 1.0, 4.0),
    targets=(4096.000000245869, 128.00003057718277),
    witness=(0.25, 0.5, 2.0),
    lower=0.5,
    upper=4.0,
    max_iterations=1,
)


def _assert_feasible(case: _RakingCase) -> None:
    """The case's premise, in exact arithmetic: the witness keeps every ratio
    within the bounds and meets every margin to ``_WITNESS_GAP``."""
    for w, d in zip(case.witness, case.base, strict=True):
        assert (
            d > 0.0 and math.isfinite(w) and _ratio_inside(w, d, case.lower, case.upper)
        ), (w, d)
    for value, exact in zip(
        case.targets, _exact_margins(case.matrix, case.witness), strict=True
    ):
        assert math.isfinite(value) and value > 0.0
        assert _close(value, exact, _WITNESS_GAP), (value, float(exact))


def _assert_meets_the_documented_checks(case: _RakingCase, result) -> None:
    """The returned weights as bounded_raking documents them: finite and
    positive, every margin met to the tolerance over the original matrix,
    every ratio to its starting weight inside the bounds (with the
    documented ``1e-12`` slack, compared exactly)."""
    weights = np.asarray(result.weights, dtype=np.float64)
    assert weights.shape == (len(case.base),)
    assert np.isfinite(weights).all(), weights
    # Every starting weight here is positive; bounded_raking keeps each
    # weight positive and refuses one that rounds to zero.
    assert (weights > 0.0).all(), weights
    targets = np.asarray(case.targets, dtype=np.float64)
    with np.errstate(all="ignore"):
        estimates = sparse.csr_matrix(np.asarray(case.matrix)).T @ weights
        errors = np.abs(estimates - targets) / targets
    assert (errors <= DEFAULT_MARGIN_TOLERANCE).all(), errors
    assert result.max_relative_error <= DEFAULT_MARGIN_TOLERANCE
    for index, (w, d) in enumerate(zip(weights.tolist(), case.base, strict=True)):
        ratio = Fraction(w) / Fraction(d)
        assert ratio >= Fraction(case.lower) * (1 - _RATIO_SLACK), (index, w, d)
        if math.isfinite(case.upper):
            assert ratio <= Fraction(case.upper) * (1 + _RATIO_SLACK), (index, w, d)


@settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow, HealthCheck.filter_too_much),
)
@given(case=_feasible_raking_cases())
@example(case=_F1_MODEL_ERROR)
@example(case=_F1_SUPPORT_OVERFLOW)
@example(case=_F1_SUPPORT_UNDERFLOW)
@example(case=_F7_WEIGHT_ROUNDS_TO_ZERO)
@example(case=_SUBNORMAL_ROUNDING)
@example(case=_R4_PRESOLVE)
def test_bounded_raking_never_calls_a_feasible_problem_infeasible(
    case: _RakingCase,
) -> None:
    """Finding 1: a model or numerical failure, an overflowing support sum or
    a rounded product is no proof of infeasibility. On a problem some weights
    within the bounds solve, bounded_raking returns weights that pass its
    checks or raises a RakingError other than RakingInfeasibleError."""
    _assert_feasible(case)
    try:
        result = bounded_raking(
            np.asarray(case.matrix, dtype=np.float64),
            np.asarray(case.targets, dtype=np.float64),
            np.asarray(case.base, dtype=np.float64),
            lower=case.lower,
            upper=case.upper,
            max_iterations=case.max_iterations,
        )
    except RakingInfeasibleError as error:
        pytest.fail(
            "bounded_raking called a feasible problem infeasible (the witness "
            f"{case.witness} meets every margin within [{case.lower}, "
            f"{case.upper}]): {error}"
        )
    except RakingError as error:
        event(f"indeterminate: {type(error).__name__}")
        return
    event("returned")
    _assert_meets_the_documented_checks(case, result)


_MULTIPLIER = st.one_of(
    st.just(0.0), _RAKING_MAGNITUDE, _RAKING_MAGNITUDE.map(lambda value: -value)
)


def _case_arrays(case: _RakingCase, targets=None):
    return (
        sparse.csr_matrix(np.asarray(case.matrix, dtype=np.float64)),
        np.asarray(case.base, dtype=np.float64),
        np.asarray(case.targets if targets is None else targets, dtype=np.float64),
    )


def _padded(values: Sequence[float], size: int) -> np.ndarray:
    return np.asarray((list(values) * size)[:size], dtype=np.float64)


@settings(
    max_examples=200,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow, HealthCheck.filter_too_much),
)
@given(
    case=_feasible_raking_cases(),
    multipliers=st.lists(_MULTIPLIER, min_size=1, max_size=3),
)
@example(case=_R4_PRESOLVE, multipliers=[-1.0, 1.0])
@example(case=_R4_PRESOLVE, multipliers=[1.0, -32.0])
def test_no_multipliers_prove_a_feasible_problem_infeasible(
    case: _RakingCase, multipliers
) -> None:
    """r4 of microcosm#1950: every ``RakingInfeasibleError`` now rests on
    ``_proves_infeasible``. On a problem whose witness meets every margin
    to the tolerance within the bounds, no multipliers, however chosen, prove
    it infeasible."""
    _assert_feasible(case)
    matrix, base, targets = _case_arrays(case)
    z = _padded(multipliers, targets.size)
    assert not raking_module._proves_infeasible(
        matrix, base, targets, case.lower, case.upper, DEFAULT_MARGIN_TOLERANCE, z
    ), z


def _naive_proof(matrix, base, targets, lower, upper, tolerance, z) -> bool:
    """``_proves_infeasible``'s inequality, in plain Fractions."""
    slack = raking_module._CERTIFICATE_RATIO_SLACK
    lhs = Fraction(0)
    for row, d in zip(matrix.toarray().tolist(), base.tolist(), strict=True):
        c = Fraction(d) * sum(
            (Fraction(x) * Fraction(v) for x, v in zip(row, z.tolist(), strict=True)),
            Fraction(0),
        )
        if c > 0:
            if not math.isfinite(upper):
                return False
            lhs += c * Fraction(upper) * (1 + slack)
        elif c < 0:
            lhs += c * max(
                Fraction(lower) * (1 - slack) - raking_module._CERTIFICATE_LOWER_PAD,
                Fraction(0),
            )
    t = Fraction(tolerance) * (1 + Fraction(1, 2**50)) + Fraction(
        matrix.shape[0], 2**51
    ) * (1 + Fraction(tolerance))
    pad = Fraction(matrix.shape[0] + 2, 2**1073)
    rhs = sum(
        (
            Fraction(v) * Fraction(T) - abs(Fraction(v)) * (t * Fraction(T) + pad)
            for v, T in zip(z.tolist(), targets.tolist(), strict=True)
        ),
        Fraction(0),
    )
    return any(z) and lhs < rhs


@settings(
    max_examples=200,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow, HealthCheck.filter_too_much),
)
@given(
    case=_feasible_raking_cases(),
    stretch=st.sampled_from((1.0, 0.25, 0.75, 1.5, 4.0, 1e6, 1e-6)),
    multipliers=st.lists(_MULTIPLIER, min_size=1, max_size=3),
    block=st.sampled_from((1, 2, 3, 1 << 16)),
)
def test_the_certificate_is_exact_rational_arithmetic(
    case: _RakingCase, stretch, multipliers, block
) -> None:
    """r4 of microcosm#1950: ``_proves_infeasible`` forms its sums from
    integer mantissas and powers of two, in blocks of records. It decides as
    the same inequality in plain Fractions does, on feasible and stretched
    (often infeasible) targets, for blocks of 1, 2, 3 and 65536 records."""
    targets = [value * stretch for value in case.targets]
    assume(all(math.isfinite(value) and value > 0.0 for value in targets))
    matrix, base, targets = _case_arrays(case, targets)
    z = _padded(multipliers, targets.size)
    expected = _naive_proof(
        matrix, base, targets, case.lower, case.upper, DEFAULT_MARGIN_TOLERANCE, z
    )
    event(f"proof: {expected}")
    with patch.object(raking_module, "_CERTIFICATE_BLOCK", block):
        assert (
            raking_module._proves_infeasible(
                matrix,
                base,
                targets,
                case.lower,
                case.upper,
                DEFAULT_MARGIN_TOLERANCE,
                z,
            )
            is expected
        )


@settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow, HealthCheck.filter_too_much),
)
@given(
    steps=st.integers(min_value=1, max_value=(1 << 52) - 1),
    bases=st.lists(st.floats(min_value=0.5, max_value=2.0**40), min_size=1, max_size=3),
    powers=st.lists(st.integers(min_value=500, max_value=560), min_size=3, max_size=3),
    upper=st.sampled_from((math.inf, 1.0, 4.0)),
    multipliers=st.lists(_MULTIPLIER, min_size=1, max_size=1),
)
@example(
    steps=1, bases=[1.25], powers=[500, 500, 500], upper=math.inf, multipliers=[-1.0]
)
@example(steps=1, bases=[1.4], powers=[520, 500, 500], upper=4.0, multipliers=[-1.0])
@example(
    steps=3,
    bases=[0.75, 1.75],
    powers=[530, 531, 500],
    upper=math.inf,
    multipliers=[-2.0],
)
def test_a_ratio_the_check_accepts_at_a_subnormal_lower_bound_proves_nothing(
    steps, bases, powers, upper, multipliers
) -> None:
    """The review of round 8 of microcosm#1950: at a subnormal lower bound
    ``L``, ``d L`` rounds absolutely (``L = 2 ** -1074`` and ``d = 1.25``
    give ``2 ** -1074``, whose exact ratio is ``0.8 L``), and the ratio
    check, also in float64, accepts it. The witness here is each record at
    ``d L`` as float64 forms it, kept only when ``_check_ratios`` accepts
    it, under one margin of power-of-two entries (so each product is exact)
    whose target it meets to the tolerance. Such a witness defeats every
    multiplier, the unit ones the needed-ratio path proposes included."""
    lower = steps * 2.0**-1074
    base = np.asarray(bases, dtype=np.float64)
    witness = base * lower
    assume((witness > 0.0).all())
    try:
        raking_module._check_ratios(witness, base, lower, upper, np.arange(base.size))
    except raking_module.RakingError:
        assume(False)
    entries = [2.0**power for power in powers[: base.size]]
    exact = sum(
        (
            Fraction(x) * Fraction(w)
            for x, w in zip(entries, witness.tolist(), strict=True)
        ),
        Fraction(0),
    )
    target = _to_float(exact)
    assume(target is not None and target > 0.0 and _close(target, exact, _WITNESS_GAP))
    below = any(
        Fraction(w) < Fraction(d) * Fraction(lower)
        for w, d in zip(witness.tolist(), bases, strict=True)
    )
    event(f"an exact ratio below L: {below}")
    matrix = sparse.csr_matrix(np.asarray(entries, dtype=np.float64).reshape(-1, 1))
    for z in (
        np.array([1.0]),
        np.array([-1.0]),
        np.asarray(multipliers, dtype=np.float64),
    ):
        assert not raking_module._proves_infeasible(
            matrix,
            base,
            np.array([target]),
            lower,
            upper,
            DEFAULT_MARGIN_TOLERANCE,
            z,
        ), (z, steps, bases, powers)


# ---------------------------------------------------------------------------
# Property 2 (finding 4): weight_shift's numbers.
# ---------------------------------------------------------------------------

#: WeightShift's numbers at 475ab9d, as WeightShift.to_dict writes them.
_SHIFT_NUMBERS = (
    "kl_distance",
    "chi_square_distance",
    "min_ratio",
    "p1_ratio",
    "median_ratio",
    "p99_ratio",
    "max_ratio",
    "effective_sample_size",
    "base_effective_sample_size",
    "effective_sample_size_ratio",
    "share_changed",
    "max_margin_error",
)


@st.composite
def _weight_pairs(draw: st.DrawFn) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Base and year weights, valid for weight_shift: finite, non-negative,
    aligned, at least one positive base weight. Year weights are free, equal
    to the base, the base times a factor near one, or zero."""
    n = draw(st.integers(min_value=1, max_value=6))
    base = [draw(_ENTRY) for _ in range(n)]
    if not any(value > 0.0 for value in base):
        base[draw(st.integers(min_value=0, max_value=n - 1))] = draw(_MAGNITUDE)
    year = []
    for value in base:
        kind = draw(st.sampled_from(("free", "same", "scaled", "zero")))
        if kind == "free":
            moved = draw(_MAGNITUDE)
        elif kind == "same":
            moved = value
        elif kind == "scaled":
            moved = value * draw(st.floats(min_value=0.5, max_value=2.0))
            moved = moved if math.isfinite(moved) else value
        else:
            moved = 0.0
        year.append(moved)
    return tuple(base), tuple(year)


def _shift_reasons(shift, *, fitted: bool) -> dict[str, Mapping[str, str] | None]:
    """Each WeightShift number's reason map; ``max_margin_error`` is a bare
    ``None`` when no fit row has a positive base and target (documented)."""
    reasons: dict[str, Mapping[str, str] | None] = dict.fromkeys(
        _SHIFT_NUMBERS, shift.unavailable
    )
    if not fitted:
        reasons["max_margin_error"] = None
    return reasons


#: Finding 4: the second ratio, 1 / 1e-309, overflows; 475ab9d reported
#: infinite ratios and NaN percentiles.
_F4_RATIO_OVERFLOW = ((0.75, 1e-309), (0.75, 1.0))


@settings(
    max_examples=200,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)
@given(pair=_weight_pairs())
@example(pair=_F4_RATIO_OVERFLOW)
# test_static_aging.py's withheld-distance case, whose ratio 1e310 it left
# out of scope.
@example(pair=((1e-300,), (1e10,)))
@example(pair=((5e-324, 1.0), (_MAX, 1.0)))
@example(pair=((_MAX, _MAX, 5e-324), (_MAX, _MAX, 0.0)))
def test_weight_shift_numbers_are_finite_or_withheld_with_a_reason(pair) -> None:
    """Finding 4: every number weight_shift reports is finite, or ``None``
    with its reason keyed by its name in ``unavailable``; nothing warns.

    At 475ab9d the five ratio statistics are plain floats with no ``None``
    form, so a ratio float64 cannot hold reached the record as ``inf`` or
    ``NaN``; a fix that withholds them must give each a reason under its own
    name, as the distances' are. Where a ratio statistic is reported, it
    matches the exact minimum or maximum ratio, or lies between them."""
    base = np.asarray(pair[0], dtype=np.float64)
    year = np.asarray(pair[1], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shift = weight_shift(base, year)
    record = shift.to_dict()
    _assert_finite_or_withheld(
        "WeightShift", record, _shift_reasons(shift, fitted=False)
    )
    json.dumps(record, allow_nan=False)

    n = len(pair[0])
    for name in ("kl_distance", "chi_square_distance"):
        if record[name] is not None:
            assert record[name] >= 0.0, (name, record[name])
    for name in ("effective_sample_size", "base_effective_sample_size"):
        if record[name] is not None:
            assert 0.0 <= record[name] <= n * (1.0 + 1e-9), (name, record[name])
    assert 0.0 <= record["share_changed"] <= 1.0

    ratios = [
        Fraction(w) / Fraction(d)
        for d, w in zip(pair[0], pair[1], strict=True)
        if d > 0.0
    ]
    low, high = min(ratios), max(ratios)
    for name, exact in (("min_ratio", low), ("max_ratio", high)):
        value = record[name]
        # A ratio float64 holds must be reported, not withheld.
        holdable = exact == 0 or Fraction(_TINY) <= exact <= Fraction(_MAX)
        assert not holdable or value is not None, (
            name,
            float(exact),
            record["unavailable"].get(name),
        )
        if value is None:
            continue
        assert _to_float(exact) is not None, (
            f"{name} = {value!r}, but the exact ratio is past float64's range"
        )
        assert _matches(value, exact, rel=1e-12), (name, value, float(exact))
    floor = low * (1 - _RATIO_SLACK) - Fraction(_TINY)
    ceiling = high * (1 + _RATIO_SLACK) + Fraction(_TINY)
    for name in ("p1_ratio", "median_ratio", "p99_ratio"):
        value = record[name]
        if value is not None:
            assert floor <= Fraction(value) <= ceiling, (name, value)


def test_weight_shift_reports_a_kl_distance_whose_ratio_overflows() -> None:
    """Finding 4: base ``[0.75, 1e-309]`` and year ``[0.75, 1]`` have a KL
    distance of about 947.33, which float64 holds; 475ab9d withheld it
    because the intermediate ratio ``1 / 1e-309`` overflowed. The reference
    takes the log difference, ``w (log w - log d) - w + d``."""
    (b0, b1), (y0, y1) = _F4_RATIO_OVERFLOW
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shift = weight_shift(np.array([b0, b1]), np.array([y0, y1]))
    # The first record does not move, so its term is 0.
    expected = (y1 * (math.log(y1) - math.log(b1)) - y1 + b1) / (b0 + b1)
    assert 947.3 < expected < 947.4
    assert shift.kl_distance is not None, dict(shift.unavailable)
    assert shift.kl_distance == pytest.approx(expected, rel=1e-9)


@settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)
@given(
    b0=st.floats(min_value=0.5, max_value=1.0, exclude_max=True),
    b1=st.one_of(_SUBNORMAL, _TINY_BAND),
    y1=st.one_of(_ORDINARY, _HUGE),
)
@example(b0=0.75, b1=1e-309, y1=1.0)
def test_weight_shift_reports_every_kl_distance_float64_holds(b0, b1, y1) -> None:
    """Finding 4's class: a KL distance float64 holds is reported, whether or
    not the ratio ``w / d`` inside it overflows."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shift = weight_shift(np.array([b0, b1]), np.array([b0, y1]))
    # The first record does not move, so its term is 0.
    expected = (y1 * (math.log(y1) - math.log(b1)) - y1 + b1) / (b0 + b1)
    assert shift.kl_distance is not None, dict(shift.unavailable)
    assert shift.kl_distance == pytest.approx(expected, rel=1e-9)


_FLAWS = ("nan", "inf", "negative", "misaligned", "no positive base")


@settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)
@given(
    pair=_weight_pairs(),
    flaw=st.sampled_from(_FLAWS),
    on_base=st.booleans(),
    index=st.integers(min_value=0, max_value=5),
)
def test_weight_shift_refuses_invalid_weights_with_a_value_error(
    pair, flaw, on_base, index
) -> None:
    """Finding 4's other half of the contract: invalid weights raise the
    documented ``ValueError`` and nothing else, without a warning."""
    base, year = list(pair[0]), list(pair[1])
    flawed = base if on_base else year
    position = index % len(flawed)
    if flaw == "nan":
        flawed[position] = math.nan
    elif flaw == "inf":
        flawed[position] = math.inf
    elif flaw == "negative":
        flawed[position] = -1.0
    elif flaw == "misaligned":
        flawed.append(1.0)
    else:
        base = [0.0] * len(base)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            weight_shift(np.asarray(base), np.asarray(year))


# ---------------------------------------------------------------------------
# Shared frame builders for properties 3 and 4.
# ---------------------------------------------------------------------------


def _frame(
    ages: Sequence[int], weights: Sequence[float], statuses: Sequence[str]
) -> Frame:
    """One person per household, each household weighted by ``weights``."""
    n = len(ages)
    person = pd.DataFrame(
        {
            "person_id": np.arange(n, dtype="int64"),
            "person_household_id": np.arange(n, dtype="int64"),
            "age": np.asarray(ages, dtype="int64"),
            "status": list(statuses),
        }
    )
    household = pd.DataFrame({"household_id": np.arange(n, dtype="int64")})
    return Frame(
        {"person": person, "household": household},
        SCHEMA,
        {
            "household": Weights(
                values=np.asarray(weights, dtype=np.float64),
                kind=WeightKind.CALIBRATED,
            )
        },
    )


def _projection(
    counts: Mapping[tuple[object, ...], tuple[float, float]],
    cells: tuple[str, ...],
) -> DemographicProjection:
    """``cell -> (base-year count, year count)`` as a projection."""
    rows = [
        {"year": when, **dict(zip(cells, key, strict=True)), "count": count}
        for key, pair in counts.items()
        for when, count in zip((BASE_YEAR, YEAR), pair, strict=True)
    ]
    return DemographicProjection(
        counts=pd.DataFrame(rows), cells=cells, source="property"
    )


# ---------------------------------------------------------------------------
# Property 3 (finding 2): positive inputs give positive targets.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AgingCase:
    """Cells ``age = 0, 1, ...``, each held by one one-person household.

    ``frame_counts`` are the households' weights (each cell's frame count);
    ``base_counts`` and ``year_counts`` the projection's counts in the base
    year and the projection year, all positive."""

    frame_counts: tuple[float, ...]
    base_counts: tuple[float, ...]
    year_counts: tuple[float, ...]
    ladder: bool


def _exact_targets(case: _AgingCase) -> list[Fraction]:
    """Each cell's ``anchor="frame"`` target, frame count times growth."""
    return [
        Fraction(count) * Fraction(after) / Fraction(before)
        for count, before, after in zip(
            case.frame_counts, case.base_counts, case.year_counts, strict=True
        )
    ]


@st.composite
def _aging_cases(draw: st.DrawFn) -> _AgingCase:
    k = draw(st.integers(min_value=1, max_value=3))
    # The base-year household total stays in float64's range.
    cap = 0.9 * _MAX / k
    case = _AgingCase(
        frame_counts=tuple(min(draw(_MAGNITUDE), cap) for _ in range(k)),
        base_counts=tuple(draw(_MAGNITUDE) for _ in range(k)),
        year_counts=tuple(draw(_MAGNITUDE) for _ in range(k)),
        ladder=draw(st.booleans()),
    )
    exact = _exact_targets(case)
    if all(_to_float(target) is not None for target in exact):
        # So does a solved year's total (out of these properties' scope: the
        # mass change divides the year's total by the base year's).
        assume(sum(exact, Fraction(0)) <= Fraction(_MAX) * Fraction(9, 10))
    return case


#: Finding 2: a frame count of 1e100 and source growth from 1e200 to 1e-150
#: give a target of 1e-250, but the growth rounds to 0 first. At 475ab9d the
#: ladder's unbounded rung refuses that zero target as infeasible, so it pools
#: the two cells at step 1 (target 1e100 over a base of 2e100) and returns
#: the year at rung 5, its fit holding the fabricated zero.
_F2_LOST_TARGET = _AgingCase(
    frame_counts=(1e100, 1e100),
    base_counts=(1e200, 1.0),
    year_counts=(1e-150, 1.0),
    ladder=True,
)
#: The documented refusal: a subnormal base-year count overflows the growth.
_SUBNORMAL_BASE_COUNT = _AgingCase(
    frame_counts=(1.0,),
    base_counts=(5e-324,),
    year_counts=(1.0,),
    ladder=False,
)


@settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow, HealthCheck.filter_too_much),
)
@given(case=_aging_cases())
@example(case=_F2_LOST_TARGET)
@example(case=_SUBNORMAL_BASE_COUNT)
def test_positive_inputs_give_positive_targets_or_a_refusal_naming_the_cell(
    case: _AgingCase,
) -> None:
    """Finding 2: a cell with a positive frame count and positive projection
    counts gets a positive, finite target equal to count times growth (to
    ``1e-9``, or to the smallest normal float where the exact target is
    subnormal), or the year raises a ValueError naming the cell and the
    year. A target that rounded to 0 never reaches a solver, so the ladder
    never pools it away. Any other RakingError is a solve outcome on targets
    the year accepted, which property 1 covers, and passes here."""
    k = len(case.frame_counts)
    ages = list(range(k))
    frame = _frame(ages, case.frame_counts, ["a"] * k)
    projection = _projection(
        {
            (age,): (before, after)
            for age, before, after in zip(
                ages, case.base_counts, case.year_counts, strict=True
            )
        },
        ("age",),
    )
    options: dict[str, object] = {"method": RAKING, "max_weight_ratio": None}
    if case.ladder:
        options["ratio_bounds"] = BOUNDS_LADDER
        if k > 1:
            options["pooling"] = CellPooling(column="age", groups=(tuple(ages),))
    labels = [f"age={age}" for age in ages]
    try:
        result = static_aging(
            frame,
            base_year=BASE_YEAR,
            years=(YEAR,),
            demographics=projection,
            **options,
        )
    except RakingError as error:
        # Finding 2: at 475ab9d a target rounded to 0 reached raking, which
        # refused it as a zero target (naming no year), or the ladder pooled
        # it away after that refusal. From positive inputs no zero target may
        # reach the solver, on any rung the ladder lists.
        assert "zero target" not in str(error), (
            f"positive inputs gave a zero target that reached raking: {error}"
        )
        event(f"solve raised {type(error).__name__}")
        return
    except ValueError as error:
        message = str(error)
        assert str(YEAR) in message, f"the refusal does not name {YEAR}: {message}"
        assert any(label in message for label in labels), (
            f"the refusal names no cell: {message}"
        )
        event("refused, naming the cell and year")
        return
    event("returned")
    fit = result.year(YEAR).demographic_fit
    for age, exact in zip(ages, _exact_targets(case), strict=True):
        target = float(fit.loc[fit["age"] == age, "target"].iloc[0])
        assert math.isfinite(target) and target > 0.0, (
            f"age={age}: positive inputs gave target {target!r} (exact "
            f"{float(exact):.6g}); it must be refused by cell and year instead"
        )
        assert _matches(target, exact), (
            f"age={age}: target {target!r} is not count times growth "
            f"({float(exact):.17g}); an intermediate growth lost precision"
        )


# ---------------------------------------------------------------------------
# Property 4 (finding 4): shares and receipts.
# ---------------------------------------------------------------------------

#: Caps that keep the base-year and solved household totals in float64's
#: range (three supported cells growing up to about 2.5 times, one
#: zero-source cell and two uncovered persons sum below 1.6e308).
_SUPPORTED_CAP = 5e306
_UNCOVERED_CAP = 5e307
_UNCOVERED_AGE = 9
_FIRST_UNSUPPORTED_AGE = 10
_NESTED_STATUSES = ("x", "y")


@dataclass(frozen=True)
class _ShareCase:
    """A frame and projections whose shares static aging reports.

    ``supported``: ``(frame count, base-year count, year count)`` of cells
    ``age = 0, 1, ...``, each held by one one-person household.
    ``zero_source``: the frame count of one more held cell the projection
    counts 0 in both years, or ``None``.
    ``unsupported``: projection counts, in both years, of cells no record
    holds (ages 10 and up).
    ``uncovered``: weights of persons in no demographic cell (age 9).
    ``nested``: ``None``, or the counts, in both years, of nested cells no
    record holds in parent group ``age=0``; the margin splits each parent
    age by ``status``, every person holding status ``"a"``.
    """

    supported: tuple[tuple[float, float, float], ...]
    zero_source: float | None
    unsupported: tuple[float, ...]
    uncovered: tuple[float, ...]
    nested: tuple[float, ...] | None


@st.composite
def _share_cases(draw: st.DrawFn) -> _ShareCase:
    supported = []
    for _ in range(draw(st.integers(min_value=1, max_value=3))):
        count = min(draw(_MAGNITUDE), _SUPPORTED_CAP)
        before = draw(_MAGNITUDE)
        after = before * draw(st.floats(min_value=0.5, max_value=2.0))
        if not (math.isfinite(after) and after > 0.0):
            after = before
        supported.append((count, before, after))
    capped = _MAGNITUDE.map(lambda value: min(value, _SUPPORTED_CAP))
    return _ShareCase(
        supported=tuple(supported),
        zero_source=draw(st.none() | capped),
        unsupported=tuple(draw(st.lists(_MAGNITUDE, max_size=3))),
        uncovered=tuple(
            min(value, _UNCOVERED_CAP)
            for value in draw(st.lists(_MAGNITUDE, max_size=2))
        ),
        nested=draw(
            st.none() | st.lists(_MAGNITUDE, min_size=1, max_size=2).map(tuple)
        ),
    )


@dataclass(frozen=True)
class _ShareSetup:
    frame: Frame
    demographics: DemographicProjection
    nested: tuple[NestedMargin, ...]
    weights: np.ndarray
    uncovered: np.ndarray
    demographic_counts: tuple[float, ...]
    nested_counts: tuple[float, ...]
    nested_groups: Mapping[str, Fraction]


def _share_setup(case: _ShareCase) -> _ShareSetup:
    ages, weights = [], []
    demographic: dict[tuple[object, ...], tuple[float, float]] = {}
    nested: dict[tuple[object, ...], tuple[float, float]] = {}
    for age, (count, before, after) in enumerate(case.supported):
        ages.append(age)
        weights.append(count)
        demographic[(age,)] = (before, after)
        nested[(age, "a")] = (before, after)
    if case.zero_source is not None:
        age = len(case.supported)
        ages.append(age)
        weights.append(case.zero_source)
        demographic[(age,)] = (0.0, 0.0)
        nested[(age, "a")] = (0.0, 0.0)
    for offset, count in enumerate(case.unsupported):
        demographic[(_FIRST_UNSUPPORTED_AGE + offset,)] = (count, count)
    covered = len(ages)
    for weight in case.uncovered:
        ages.append(_UNCOVERED_AGE)
        weights.append(weight)
    margins: tuple[NestedMargin, ...] = ()
    if case.nested is not None:
        for status, count in zip(_NESTED_STATUSES, case.nested, strict=False):
            nested[(0, status)] = (count, count)
        margins = (
            NestedMargin(
                projection=_projection(nested, ("age", "status")), within=("age",)
            ),
        )
    groups: dict[str, Fraction] = {}
    for (age, _), (_, after) in nested.items():
        groups[f"age={age}"] = groups.get(f"age={age}", Fraction(0)) + Fraction(after)
    uncovered = np.zeros(len(ages), dtype=bool)
    uncovered[covered:] = True
    return _ShareSetup(
        frame=_frame(ages, weights, ["a"] * len(ages)),
        demographics=_projection(demographic, ("age",)),
        nested=margins,
        weights=np.asarray(weights, dtype=np.float64),
        uncovered=uncovered,
        demographic_counts=tuple(after for _, after in demographic.values()),
        nested_counts=(tuple(after for _, after in nested.values()) if margins else ()),
        nested_groups=groups,
    )


def _total(counts: Sequence[float]) -> Fraction:
    return sum((Fraction(count) for count in counts), Fraction(0))


def _assert_share(
    value: object,
    exact: Fraction,
    what: str,
    reasons: Mapping[str, str] | None = None,
    key: str | None = None,
) -> None:
    """A share in ``[0, 1]`` that matches ``exact``, or ``None``.

    Given ``reasons`` (a skipped row's ``unavailable`` map), a ``None`` share
    needs a non-empty reason under ``key``. Without them (the zero-source
    table) a ``None`` share is accepted bare. ``NaN`` is not ``None``: the
    receipt is JSON written with ``allow_nan=False``."""
    if value is None:
        if reasons is not None:
            reason = reasons.get(key)
            assert isinstance(reason, str) and reason.strip(), (
                f"{what} is None with no reason: {dict(reasons)}"
            )
        event(f"{what} withheld")
        return
    share = float(value)
    assert math.isfinite(share) and 0.0 <= share <= 1.0, (
        f"{what} = {value!r} is not a share in [0, 1]"
    )
    assert _matches(share, exact), (
        f"{what} = {share!r}, exact {float(exact):.17g}: the denominator "
        "overflowed or the share lost its digits"
    )


def _assert_skipped_shares(skipped: pd.DataFrame, setup: _ShareSetup) -> None:
    demographic_total = _total(setup.demographic_counts)
    nested_total = _total(setup.nested_counts)
    for row in skipped.to_dict("records"):
        projected = Fraction(float(row["projected"]))
        margin = row["margin"]
        reasons = row["unavailable"]
        if margin == "demographic":
            exact = projected / demographic_total if demographic_total else Fraction(0)
            _assert_share(
                row["share"], exact, f"skipped {row['cell']} share", reasons, "share"
            )
        else:
            exact = projected / nested_total if nested_total else Fraction(0)
            _assert_share(
                row["share"], exact, f"skipped {row['cell']} share", reasons, "share"
            )
            group = setup.nested_groups[row["parent"]]
            exact = projected / group if group else Fraction(0)
            _assert_share(
                row["parent_share"],
                exact,
                f"skipped {row['cell']} parent_share",
                reasons,
                "parent_share",
            )
        for column in skipped.columns:
            if "share" in str(column) and column not in ("share", "parent_share"):
                if row[column] is not None:  # a share column 475ab9d lacks
                    value = float(row[column])
                    assert math.isfinite(value) and 0.0 <= value <= 1.0, (
                        column,
                        row[column],
                    )
        for column in ("solver_target", "parent_target"):
            value = row.get(column)
            if value is not None:
                assert math.isfinite(float(value)), (column, value)


def _assert_zero_source(table: pd.DataFrame, case: _ShareCase) -> None:
    """Zero-source rows report the frame's base count, finite; 475ab9d has
    no share column there, so any share column a fix adds must be a share."""
    expected = 0 if case.zero_source is None else 1 + (case.nested is not None)
    assert len(table) == expected, table
    for row in table.to_dict("records"):
        assert float(row["base"]) == case.zero_source, row
        for column, value in row.items():
            if "share" in str(column) and value is not None:
                assert math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0, (
                    column,
                    value,
                )


def _assert_uncovered(uncovered, setup: _ShareSetup, year_weights) -> None:
    record = uncovered.to_dict()
    _assert_finite_or_withheld(
        "UncoveredPersons",
        record,
        dict.fromkeys(
            ("base_count", "base_share", "count", "share"), uncovered.unavailable
        ),
    )
    json.dumps(record, allow_nan=False)
    assert uncovered.persons == int(setup.uncovered.sum())
    for prefix, weights in (("base_", setup.weights), ("", year_weights)):
        values = [float(w) for w in weights]
        held = _total(
            [w for w, out in zip(values, setup.uncovered.tolist(), strict=True) if out]
        )
        total = _total(values)
        count = record[f"{prefix}count"]
        if count is not None:
            assert _to_float(held) is not None and _matches(count, held, rel=1e-12), (
                f"{prefix}count",
                count,
                float(held),
            )
        exact = held / total if total else Fraction(0)
        _assert_share(record[f"{prefix}share"], exact, f"uncovered {prefix}share")


#: Finding 4: two cells no record holds, each counted 1e308; their total
#: overflowed, and 475ab9d reported each with share 0 (exact: about 1/2).
_F4_DEMOGRAPHIC_SHARES = _ShareCase(
    supported=((1.0, 1.0, 1.0), (2.0, 2.0, 2.0)),
    zero_source=None,
    unsupported=(1e308, 1e308),
    uncovered=(),
    nested=None,
)
#: The same counts as nested cells in parent group age=0: each nested share
#: and parent share came out 0 (exact: about 1/2).
_F4_NESTED_SHARES = _ShareCase(
    supported=((1.0, 1.0, 1.0), (2.0, 2.0, 2.0)),
    zero_source=None,
    unsupported=(),
    uncovered=(),
    nested=(1e308, 1e308),
)
#: Both, with a zero-source cell and two uncovered persons whose weights sum
#: to 1e308.
_F4_EVERY_SHARE = _ShareCase(
    supported=((1.0, 1.0, 1.0), (2.0, 2.0, 2.0)),
    zero_source=3.0,
    unsupported=(1e308, 1e308),
    uncovered=(5e307, 5e307),
    nested=(1e308, 1e308),
)


@settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)
@given(case=_share_cases())
@example(case=_F4_DEMOGRAPHIC_SHARES)
@example(case=_F4_NESTED_SHARES)
@example(case=_F4_EVERY_SHARE)
def test_every_reported_share_is_a_share_and_every_receipt_number_finite(
    case: _ShareCase,
) -> None:
    """Finding 4: every share static aging reports (skipped cells, their
    parent shares, zero-source cells, uncovered persons) lies in ``[0, 1]``
    and matches the exact share, or is ``None``, however large the counts it
    divides; the year's WeightShift and PersonDistance numbers are finite or
    withheld with a reason. A year that raises is out of scope here: a
    RakingError, or a ValueError naming the year (the nested margin's
    documented refusal of a target below the smallest normal float)."""
    setup = _share_setup(case)
    try:
        result = static_aging(
            setup.frame,
            base_year=BASE_YEAR,
            years=(YEAR,),
            demographics=setup.demographics,
            method=RAKING,
            max_weight_ratio=None,
            nested=setup.nested,
        )
    except RakingError as error:
        event(f"solve raised {type(error).__name__}")
        return
    except ValueError as error:
        assert str(YEAR) in str(error), str(error)
        event("refused, naming the year")
        return
    year = result.year(YEAR)

    skipped = year.skipped_cells
    margins = skipped["margin"].tolist()
    assert margins.count("demographic") == len(case.unsupported), margins
    nested_rows = 0 if case.nested is None else len(case.nested)
    assert len(margins) - margins.count("demographic") == nested_rows, margins
    _assert_skipped_shares(skipped, setup)
    _assert_zero_source(year.zero_source_cells, case)
    _assert_uncovered(year.uncovered, setup, year.weights.values)

    with warnings.catch_warnings():  # property 2's contract, on a year's shift
        warnings.simplefilter("error")
        shift = year.shift
    fits = (year.demographic_fit, *year.nested_fit)
    fitted = any(((fit["base"] > 0) & (fit["target"] > 0)).any() for fit in fits)
    record = shift.to_dict()
    _assert_finite_or_withheld(
        "WeightShift", record, _shift_reasons(shift, fitted=fitted)
    )
    json.dumps(record, allow_nan=False)

    distance = year.person_distance
    record = distance.to_dict()
    _assert_finite_or_withheld(
        "PersonDistance",
        record,
        {
            "kl_distance": distance.unavailable_distances,
            "chi_square_distance": distance.unavailable_distances,
            "kl_lower_bound": distance.unavailable_bounds,
            "chi_square_lower_bound": distance.unavailable_bounds,
            "bound_tolerance": {},
        },
    )
    json.dumps(record, allow_nan=False)
