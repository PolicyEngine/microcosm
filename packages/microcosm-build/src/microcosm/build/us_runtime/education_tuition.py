"""Place return amounts on students before the engine tests eligibility.

Form 8863 cannot recover tuition above $4,000 per American Opportunity
student. The deduction cannot recover tuition above its old limit either.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import keyed_tie_order
from microcosm.build.us_runtime.unit_placement import (
    TAX_UNIT_ROLE_COLUMN,
    tax_unit_role_rank,
)

AOTC_TOTAL = "puf_aotc_credit_total"
LLC_TOTAL = "puf_llc_tuition_total"
EDUCATION_TOTALS = (AOTC_TOTAL, LLC_TOTAL)
TUITION = "qualified_tuition_expenses"
US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS = (
    "is_pursuing_credential_for_american_opportunity_credit",
    "attends_eligible_educational_institution_for_american_opportunity_credit",
    "is_enrolled_at_least_half_time_for_american_opportunity_credit",
    "has_american_opportunity_credit_1098_t_or_exception",
    "has_american_opportunity_credit_institution_ein",
)
US_LLC_ELIGIBILITY_OUTPUT_COLUMNS = (
    "has_lifetime_learning_credit_1098_t_or_exception",
    "attends_eligible_educational_institution_for_lifetime_learning_credit",
)
EDUCATION_FACTS = (
    *US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS,
    *US_LLC_ELIGIBILITY_OUTPUT_COLUMNS,
)
_INCOME_CUTS = (25_000, 50_000, 100_000, 200_000, 500_000)
_CREDIT_LIMIT = 2_500.0


def _receivers(
    candidates: np.ndarray,
    weight: np.ndarray,
    capacity: np.ndarray,
    count: float,
    dollars: float,
) -> np.ndarray:
    """Walk a random order, fitting the last whole return to the remaining weight."""
    if not len(candidates) or (count == 0 and dollars <= 0):
        return candidates[:0]
    sizes = weight[candidates]
    cumulative = sizes.cumsum()
    if cumulative[-1] <= count:
        return candidates
    # A single large return can overshoot. Try the closest remaining weight
    # at the boundary. Keep enough capacity for the dollars to be moved.
    stop = int(cumulative.searchsorted(count))
    remainder = count - (cumulative[stop - 1] if stop else 0)
    remaining = candidates[stop:]
    last = stop + int(np.argmin(abs(weight[remaining] - remainder)))
    candidates[[stop, last]] = candidates[[last, stop]]
    if (stop == 0 and dollars > 0) or weight[candidates[stop]] <= 2 * remainder:
        stop += 1
    # Prefer returns with enough students when the first sample is short.
    if weight[candidates[:stop]] @ capacity[candidates[:stop]] < dollars:
        candidates = candidates[np.argsort(-capacity[candidates], kind="stable")]
        stop = (
            int(
                (weight[candidates] * capacity[candidates])
                .cumsum()
                .searchsorted(dollars)
            )
            + 1
        )
        count_stop = int(weight[candidates].cumsum().searchsorted(count)) + 1
        stop = max(stop, count_stop)
    return candidates[:stop]


def _move_credit(
    units: pd.DataFrame, students: np.ndarray, *, seed: int
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    """Match displaced returns by income and filing type within one half."""
    credit = units[AOTC_TOTAL].to_numpy(dtype=float)
    weight = units["weight"].to_numpy(dtype=float)
    capacity = _CREDIT_LIMIT * students
    placed = np.minimum(credit, capacity)
    excess = credit - placed
    band = np.searchsorted(_INCOME_CUTS, units["total_income"], side="right")
    joint = units["joint"].to_numpy(dtype=bool)
    available = (credit == 0) & (capacity > 0) & (weight > 0)
    positions = np.flatnonzero(available)
    order = positions[
        keyed_tie_order(
            np.zeros(len(positions)),
            units.index.to_numpy()[positions],
            seed=seed,
            salt="education_credit_receivers",
        )
    ]
    records = []
    # Reserve local receivers for each group before widening. Exhaust
    # neighboring income bands before crossing the filing-status boundary.
    groups = {}
    for b in range(len(_INCOME_CUTS) + 1):
        for j in (False, True):
            donors = np.flatnonzero((band == b) & (joint == j) & (excess > 0))
            if len(donors):
                groups[b, j] = (donors, [])
    for other_type in (False, True):
        for distance in range(len(_INCOME_CUTS) + 1):
            for (b, j), (donors, selected) in groups.items():
                dollars = (
                    weight[donors] @ excess[donors]
                    - weight[selected] @ capacity[selected]
                )
                count = weight[donors].sum() - weight[selected].sum()
                if dollars <= 0 and count <= 0:
                    continue
                pool = order[
                    available[order]
                    & (abs(band[order] - b) == distance)
                    & (joint[order] == (j ^ other_type))
                ]
                take = _receivers(pool, weight, capacity, max(0, count), dollars)
                available[take] = False
                selected.extend(take.tolist())

    for (b, j), (donors, selected) in groups.items():
        dollars = float(weight[donors] @ excess[donors])
        count = float(weight[donors].sum())
        receiver_weight = float(weight[selected].sum())
        if selected and dollars > 0:
            # Pair large credits with multi-student returns. Integrating
            # over weight intervals preserves individual amounts when
            # donor and receiver weights agree. Reallocate any cap excess.
            donors = donors[np.argsort(excess[donors], kind="stable")]
            recipients = np.asarray(selected)[
                np.argsort(capacity[selected], kind="stable")
            ]
            w = weight[recipients]
            caps = capacity[recipients]
            boundaries = np.r_[0, w.cumsum()] * (count / receiver_weight)
            cumulative = np.interp(
                boundaries,
                np.r_[0, weight[donors].cumsum()],
                np.r_[0, (weight[donors] * excess[donors]).cumsum()],
            )
            amounts = np.minimum(np.diff(cumulative) / w, caps)
            remaining = dollars - w @ amounts
            while remaining > 1e-7 and (amounts < caps).any():
                active = amounts < caps
                amounts[active] = np.minimum(
                    caps[active], amounts[active] + remaining / w[active].sum()
                )
                updated = dollars - w @ amounts
                if updated >= remaining:
                    break
                remaining = updated
            placed[recipients] = amounts
        moved = float(weight[selected] @ placed[selected])
        records.append(
            {
                "income_band": b,
                "joint": j,
                "displaced_returns": len(donors),
                "displaced_weight": count,
                "displaced_credit": dollars,
                "receiver_weight": receiver_weight,
                "moved_credit": moved,
                "unplaced_credit": max(0.0, dollars - moved),
                "weight_difference": receiver_weight - count,
            }
        )
    return placed, records


def place_education_tuition(
    people: pd.DataFrame, units: pd.DataFrame, *, seed: int
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return aligned person inputs and aggregate losses for one support role.

    Units are indexed by tax unit ID and carry both draws, total income,
    joint status and the design weight. Stable IDs break age ties.
    """
    units = units.sort_index()
    values = units[[*EDUCATION_TOTALS, "weight", "total_income"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :3] < 0).any():
        raise ValueError("Invalid education totals, weights or income.")
    unit = units.index.get_indexer(people["person_tax_unit_id"])
    if (unit < 0).any() or not people["person_id"].is_unique:
        raise ValueError(
            "Education needs unique people linked to the selected returns."
        )
    enrollment = people["is_full_time_college_student"]
    if not enrollment.isin([True, False]).all():
        raise ValueError("Education needs a known college student flag.")
    student = enrollment.to_numpy(dtype=bool)
    ages = pd.to_numeric(people["age"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(ages[student]).all():
        raise ValueError("Education needs a finite age for every college student.")
    ids = people["person_id"].to_numpy()
    students = np.bincount(unit[student], minlength=len(units))
    credit, moves = _move_credit(units, students, seed=seed)
    needed = np.ceil(credit / _CREDIT_LIMIT)
    ordered = np.lexsort((ids, ages, unit))
    ordered = ordered[student[ordered]]
    rank = np.arange(len(ordered)) - np.repeat(students.cumsum() - students, students)
    holders = ordered[rank < needed[unit[ordered]]]
    aotc = np.zeros(len(people), dtype=bool)
    aotc[holders] = True
    share = credit[unit[holders]] / needed[unit[holders]]
    tuition = np.zeros(len(people))
    tuition[holders] = np.minimum(share, 2_000) + 4 * np.maximum(share - 2_000, 0)

    roles = tax_unit_role_rank(people[TAX_UNIT_ROLE_COLUMN])
    priority = np.select([student, roles == 0, roles == 1], [0, 1, 2], default=3)
    lifetime = units[LLC_TOTAL].to_numpy(dtype=float)
    available = ~aotc & (priority < 3) & (lifetime[unit] > 0)
    candidates = np.lexsort((ids, ages, priority, unit))
    candidates = candidates[available[candidates]]
    returns, first = np.unique(unit[candidates], return_index=True)
    llc = np.zeros(len(people), dtype=bool)
    llc[candidates[first]] = True
    tuition[llc] = lifetime[unit[llc]]
    unplaced = lifetime > 0
    unplaced[returns] = False
    weights = units["weight"].to_numpy(dtype=float)
    outputs = pd.DataFrame(
        {
            TUITION: tuition,
            **dict.fromkeys(US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS, aotc),
            **dict.fromkeys(US_LLC_ELIGIBILITY_OUTPUT_COLUMNS, llc),
        },
        index=people.index,
    )
    return outputs, {
        "aotc_moves": moves,
        "unplaced_aotc_credit": sum(row["unplaced_credit"] for row in moves),
        "unplaced_llc_returns": int(unplaced.sum()),
        "unplaced_llc_weight": float(weights[unplaced].sum()),
        "unplaced_llc_tuition": float(weights[unplaced] @ lifetime[unplaced]),
    }
