"""Move ACS rent against the same person's interest and dividends."""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_local_dependent_income import (
    _ANSWER_GROUPS,
    _write,
)
from microcosm.frame import copy_for_pandas_writes

PARTS = _ANSWER_GROUPS["investment"]
# Written out, so that the check of what a step reads can see the names.
RENT = "rental_income"
OFFSETS = (
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
)
# State FIPS -> compiled rent target, pooled estimate, reach, AGI target.
RentalTargets = dict[int, tuple[float, float, float, float]]


def _factor(rent, limits, weights, filers, direction, budget):
    """Stop at the gross budget or the first factor saturating all filers.

    Every change has the same direction. Thus even with nonfilers the
    gross budget (at most the initial miss) prevents a target overshoot.
    Once every weighted filer hits a personal or multiplier bound, going
    further can only move nonfilers.
    """
    relevant = filers & (weights > 0)
    if not relevant.any() or budget == 0:
        return 1.0
    end = 2.0 if direction > 0 else 0.5
    maximum = np.where(rent > 0, rent * end, rent / end) - rent
    capped = np.clip(maximum, -limits, limits)
    final = rent + capped
    ratios = np.where(rent > 0, final / rent, rent / final)[relevant]
    far = float(ratios.max() if direction > 0 else ratios.min())
    far = min(2.0, max(0.5, far))
    near = 1.0
    for iteration in range(56):
        trial = far if iteration == 0 else (near + far) / 2
        delta = _step(rent, limits, trial)
        if (weights * np.abs(delta)).sum() <= budget:
            near = trial
        else:
            far = trial
        if near == far:
            break
    return near


def _step(rent, limits, m):
    predicted = np.where(rent > 0, rent * m, rent / m)
    return np.clip(predicted - rent, -limits, limits)


def _values(person, rows):
    rent = person[RENT].iloc[rows].to_numpy(dtype=float, na_value=np.nan)
    offsets = np.column_stack(
        [person[c].iloc[rows].to_numpy(dtype=float, na_value=np.nan) for c in OFFSETS]
    )
    return rent, offsets


def _totals(offsets, weights):
    totals = np.nansum(offsets * weights.reshape(-1, 1), axis=0)
    return dict(zip(OFFSETS, totals.tolist(), strict=True))


def adjust_rent(
    person: pd.DataFrame,
    states: np.ndarray,
    weights: np.ndarray,
    eligible: np.ndarray,
    targets: RentalTargets,
    filers: np.ndarray,
) -> tuple[pd.DataFrame, dict]:
    """Decide every state on the original pool, then change a private copy."""
    if (weights < 0).any() or not np.isfinite(weights).all():
        raise ValueError("Invalid starting weights for rent.")
    receipt = {}
    for state, (target, start, reach, agi) in targets.items():
        if not np.isfinite([target, start, reach, agi]).all() or min(reach, agi) < 0:
            raise ValueError(f"Invalid rental targets for state {state}.")
        miss = abs(target - start)
        receipt[str(state)] = {
            "target": float(target),
            "start": float(start),
            "reach": float(reach),
            "out_of_reach": bool(miss > reach),
            "miss_limit": float(miss),
            "agi_limit": float(0.005 * agi),
        }

    result = copy_for_pandas_writes(person)
    for state in targets:
        record = receipt[str(state)]
        rows = np.flatnonzero(states == state)
        rent, offsets = _values(person, rows)
        w = weights[rows]
        total = offsets.sum(axis=1)
        record["offsets_before"] = _totals(offsets, w)
        candidates = np.ones(len(rows), dtype=bool)
        unchanged = {}
        for reason, exclude in (
            ("in_reach", not record["out_of_reach"]),
            ("ineligible", ~eligible[rows]),
            ("no_rent", ~np.isfinite(rent) | (rent == 0)),
            ("no_offsets", ~np.isfinite(total) | (total <= 0) | (offsets < 0).any(1)),
        ):
            unchanged[reason] = int((candidates & exclude).sum())
            candidates &= np.logical_not(exclude)
        selected = rows[candidates]
        limits = np.minimum(100_000.0, total[candidates] / 2)
        m = _factor(
            rent[candidates],
            limits,
            w[candidates],
            filers[selected],
            record["target"] - record["start"],
            min(record["miss_limit"], record["agi_limit"]),
        )
        delta = _step(rent[candidates], limits, m)
        changed = delta != 0
        unchanged["no_step"] = int((~changed).sum())
        _write(result, RENT, selected[changed], (rent[candidates] + delta)[changed])
        offsets[candidates] *= (1 - delta / total[candidates])[:, None]
        for i, column in enumerate(OFFSETS):
            _write(result, column, selected[changed], offsets[candidates, i][changed])
        record.update(
            m=m,
            gross_movement=float((w[candidates] * np.abs(delta)).sum()),
            people_changed=int(changed.sum()),
            unchanged=unchanged,
            largest_limit_share=round(
                float((np.abs(delta) / limits).max(initial=0)), 3
            ),
            offsets_after=_totals(offsets, w),
        )
    check_rent(person, result, states, weights, eligible, targets, filers)
    return result, receipt


def check_rent(
    before: pd.DataFrame,
    after: pd.DataFrame,
    states: np.ndarray,
    weights: np.ndarray,
    eligible: np.ndarray,
    targets: RentalTargets,
    filers: np.ndarray,
) -> None:
    """Verify the finished split and infer the common factor without the receipt."""
    if not before.index.equals(after.index) or not before.columns.equals(after.columns):
        raise ValueError("Rental step changed the person layout.")
    mutable = (*OFFSETS, RENT)
    for column in before:
        if column not in mutable and not before[column].equals(after[column]):
            raise ValueError(f"Rental step changed {column}.")
    allowed = np.zeros(len(before), dtype=bool)
    for state, (target, start, reach, agi) in targets.items():
        rows = np.flatnonzero(states == state)
        rent, offsets = _values(before, rows)
        final, updated = _values(after, rows)
        miss = abs(target - start)
        if miss <= reach:
            movement = np.nansum(weights[rows] * filers[rows] * (final - rent))
            if abs(target - start - movement) > reach:
                raise ValueError(f"State {state} moved out of reach.")
            continue
        total = offsets.sum(axis=1)
        valid = (
            eligible[rows]
            & np.isfinite(rent)
            & (rent != 0)
            & np.isfinite(total)
            & (total > 0)
            & (offsets >= 0).all(axis=1)
        )
        if not valid.any():
            continue
        rows = rows[valid]
        allowed[rows] = True
        rent, final = rent[valid], final[valid]
        offsets, updated, total = offsets[valid], updated[valid], total[valid]
        delta = final - rent
        limit = np.minimum(100_000.0, total / 2)
        gross = (weights[rows] * abs(delta)).sum()
        budget = min(miss, 0.005 * agi)
        if (
            (np.sign(rent) != np.sign(final)).any()
            or (abs(delta) > limit + 1e-8).any()
            or gross > budget + 1e-7 + 1e-12 * budget
            or (updated < 0).any()
            or not np.allclose(
                updated,
                offsets - offsets / total[:, None] * delta[:, None],
                rtol=1e-12,
                atol=1e-8,
            )
        ):
            raise ValueError(f"Invalid rental movement or offsets in state {state}.")
        # Clipping pulls each implied multiplier towards one. The furthest
        # implied factor among filers must reproduce even nonfilers' changes.
        relevant = filers[rows] & (weights[rows] > 0)
        ratios = np.where(rent > 0, final / rent, rent / final)[relevant]
        up = target > start
        m = ratios.max(initial=1.0) if up else ratios.min(initial=1.0)
        expected = np.where(rent > 0, rent * m, rent / m)
        expected = np.clip(expected, rent - limit, rent + limit)
        endpoint = 2.0 if up else 0.5
        best = np.where(rent > 0, rent * endpoint, rent / endpoint)
        best = np.clip(best, rent - limit, rent + limit)
        if (
            not 0.5 - 1e-12 <= m <= 2.0 + 1e-12
            or not np.allclose(final, expected, rtol=1e-12, atol=1e-8)
            or (
                not np.isclose(gross, budget, rtol=1e-10, atol=1e-7)
                and not np.allclose(
                    final[relevant], best[relevant], rtol=1e-12, atol=1e-8
                )
            )
        ):
            raise ValueError(f"Invalid or suboptimal rental factor in state {state}.")
    for column in mutable:
        old = before[column].to_numpy(dtype=float, na_value=np.nan)
        new = after[column].to_numpy(dtype=float, na_value=np.nan)
        if not np.array_equal(old[~allowed], new[~allowed], equal_nan=True):
            raise ValueError(f"Rental step changed ineligible {column}.")
