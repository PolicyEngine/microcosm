"""Level imputed probabilities to a published total by one logit shift.

A donor model gives each record a probability of a binary outcome, and a
published source gives the total the records must carry. Adding one common
intercept to every probability's log-odds moves the weighted expected total
to that level. It keeps the model's order of the records and the odds ratio
between any two of them, so the level comes from the published source and
the gradient across records comes from the donor (microcosm#2040).

The weighted total is strictly increasing in the shift, so one shift meets
any total strictly between the mass of the records the model makes certain
(probability one) and the mass of the records it makes possible (probability
above zero). A record at zero or one keeps its probability, as no finite
shift moves it. The module is country-agnostic: a country passes its
probabilities, its weights and its total.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["LogitLevel", "logit_level"]

#: Halvings of the bracketing interval: enough to reach adjacent floats from
#: any bracket the expansion can produce.
_BISECTION_STEPS = 2_000
#: The largest bracket the expansion tries, in log-odds; past it every
#: probability strictly between zero and one is at zero or one in floats.
_MAXIMUM_SHIFT = 2_048.0


@dataclass(frozen=True)
class LogitLevel:
    """The shift that meets the total, and the probabilities it gives.

    ``probabilities`` keeps the input's order of records. ``total`` is their
    weighted sum, the target up to rounding.
    """

    shift: float
    probabilities: np.ndarray
    total: float


def _expit(values: np.ndarray) -> np.ndarray:
    """The logistic function, without overflow at either tail."""

    return np.exp(-np.logaddexp(0.0, -values))


def logit_level(
    probabilities: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    total: float,
) -> LogitLevel:
    """Shift every probability's log-odds by one amount so the total is met.

    The result's probabilities ``q = expit(logit(p) + shift)`` have the
    weighted sum ``total``. A record with weight zero is shifted like any
    other but does not count towards the total.

    Raises:
        ValueError: If the inputs differ in length, a probability is outside
            ``[0, 1]`` or not finite, a weight is negative or not finite, or
            no finite shift meets ``total``: it is not strictly between the
            weighted mass of the records at probability one and that of the
            records above zero (a total equal to the input's own weighted sum
            is always met, by a zero shift).
    """

    p = np.asarray(probabilities, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if p.ndim != 1 or w.shape != p.shape:
        raise ValueError(
            "logit_level needs one probability and one weight per record, "
            f"not shapes {p.shape} and {w.shape}."
        )
    if not np.isfinite(p).all() or ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("logit_level probabilities must be finite and in [0, 1].")
    if not np.isfinite(w).all() or (w < 0.0).any():
        raise ValueError("logit_level weights must be finite and non-negative.")
    target = float(total)
    if not np.isfinite(target):
        raise ValueError("logit_level total must be finite.")
    current = float(np.dot(w, p))
    if target == current:
        return LogitLevel(shift=0.0, probabilities=p.copy(), total=current)
    movable = (p > 0.0) & (p < 1.0)
    certain = float(w[p == 1.0].sum())
    possible = certain + float(w[movable].sum())
    if not certain < target < possible:
        raise ValueError(
            f"no finite logit shift gives the total {target!r}: the records "
            f"at probability one weigh {certain!r} and those above zero "
            f"{possible!r}, and a shift reaches only totals strictly between."
        )
    logits = np.log(p[movable]) - np.log1p(-p[movable])
    mass = w[movable]

    def gap(shift: float) -> float:
        return certain + float(np.dot(mass, _expit(logits + shift))) - target

    low, high = (0.0, 1.0) if target > current else (-1.0, 0.0)
    while gap(high) < 0.0:
        low, high = high, 2.0 * high
        if high > _MAXIMUM_SHIFT:
            raise ValueError(f"no logit shift up to {_MAXIMUM_SHIFT} gives {target!r}.")
    while gap(low) > 0.0:
        low, high = 2.0 * low, low
        if low < -_MAXIMUM_SHIFT:
            raise ValueError(
                f"no logit shift down to {-_MAXIMUM_SHIFT} gives {target!r}."
            )
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        if gap(middle) < 0.0:
            low = middle
        else:
            high = middle
    shift = low if abs(gap(low)) <= abs(gap(high)) else high
    levelled = p.copy()
    levelled[movable] = _expit(logits + shift)
    return LogitLevel(
        shift=float(shift), probabilities=levelled, total=float(np.dot(w, levelled))
    )
