"""Place return amounts on students before the engine tests eligibility.

Form 8863 cannot recover tuition above $4,000 per American Opportunity
student. The deduction cannot recover tuition above its old limit either.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.build.donor_aging import RECEIPT_MIN_RECORDS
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
_MOVE_COUNTS = (
    "displaced_returns",
    "receiving_returns",
    "displaced_weight",
    "receiver_weight",
)
_MOVE_TOTALS = (
    *_MOVE_COUNTS,
    "displaced_credit",
    "moved_credit",
    "weighted_students_in",
    "weighted_students_out",
)
# A share needs this many returns, so that one is about 1% of it, and only the
# highest of these that it reaches is shown.
_SHARE_MIN_RETURNS = 100
_PLACED_SHARES = (0.0, 0.5, 0.75, 0.9, 0.95, 0.99)


def credit_student_counts(credit: np.ndarray) -> np.ndarray:
    """Count students implied by the tentative credit on each return."""
    return np.ceil(credit / _CREDIT_LIMIT)


def _receivers(
    candidates: np.ndarray,
    weight: np.ndarray,
    capacity: np.ndarray,
    count: float,
    dollars: float,
) -> np.ndarray:
    """Walk a random order, fitting the last whole return to the remaining weight."""
    if not len(candidates) or count <= 0:
        return candidates[:0]
    cumulative = weight[candidates].cumsum()
    if cumulative[-1] <= count:
        return candidates
    stop = int(cumulative.searchsorted(count))
    remainder = count - (cumulative[stop - 1] if stop else 0)
    remaining = candidates[stop:]
    last = stop + int(np.argmin(abs(weight[remaining] - remainder)))
    if weight[candidates[last]] <= 2 * remainder:
        candidates[[stop, last]] = candidates[[last, stop]]
        stop += 1
    if not stop:
        return candidates[:0]

    # Keep the random sample except for the fewest swaps needed to fit
    # the credit. Each replacement must still fit the weight budget.
    chosen = candidates[:stop].copy()
    spare = candidates[stop:]
    room = weight[chosen] * capacity[chosen]
    gap = dollars - room.sum()
    if gap > 0 and len(spare):
        extra = weight[spare] * capacity[spare]
        replacements = np.argsort(-extra, kind="stable")
        remaining_weight = count - weight[chosen].sum()
        slots = iter(np.argsort(room, kind="stable"))
        i = next(slots)
        for k in replacements:
            gain = extra[k] - room[i]
            if gain <= 0:
                break
            if weight[spare[k]] > 2 * (remaining_weight + weight[chosen[i]]):
                continue
            remaining_weight += weight[chosen[i]] - weight[spare[k]]
            chosen[i] = spare[k]
            gap -= gain
            if gap <= 0:
                break
            i = next(slots, None)
            if i is None:
                break
    return chosen


def _running_total(
    weight: np.ndarray, amount: np.ndarray, boundaries: np.ndarray
) -> np.ndarray:
    """Return the weighted total of the sorted amounts up to each boundary."""
    return np.interp(
        boundaries, np.r_[0, weight.cumsum()], np.r_[0, (weight * amount).cumsum()]
    )


def _whole_students(
    goal: np.ndarray, weight: np.ndarray, most: np.ndarray
) -> np.ndarray:
    """Give each return the student count that keeps the running total nearest.

    ``goal`` is the donors' running total of weighted students at the end of
    each return. The final total is above the goal by half of one return at
    most, apart from rounding in the last digit. It can fall further below
    where the returns have too few students.
    """
    held = np.zeros(len(weight))
    total = 0.0
    for k, limit in enumerate(most):
        short = goal[k] - total
        fewer = np.floor(short / weight[k])
        # One more student wins if it lands at least as near.
        more = (fewer + 1) * weight[k] - short <= short - fewer * weight[k]
        held[k] = min(max(fewer + more, 0.0), limit)
        total += weight[k] * held[k]
    return held


def _move_credit(
    units: pd.DataFrame, students: np.ndarray, *, seed: int
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int]]]:
    """Match displaced returns by income and filing type within one half.

    Returns each return's credit, the number of students who share it and the
    receipt of the moves.
    """
    credit = units[AOTC_TOTAL].to_numpy(dtype=float)
    weight = units["weight"].to_numpy(dtype=float)
    capacity = _CREDIT_LIMIT * np.where(units["separate"], 0, students)
    placed = np.minimum(credit, capacity)
    holding = credit_student_counts(placed)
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
            donors = np.flatnonzero(
                (band == b) & (joint == j) & (excess > 0) & (weight > 0)
            )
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
        # Only use an oversized return after trying every band and filing
        # type. A tiny shortfall on an existing sample stays unplaced.
        oversized = not selected and dollars > 0
        if oversized:
            spare = order[available[order]]
            if len(spare):
                nearest = spare[np.argmin(abs(weight[spare] - count))]
                selected.append(int(nearest))
                available[nearest] = False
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
            boundaries = np.r_[0, w.cumsum()] * (count / receiver_weight)
            shares = (
                np.diff(_running_total(weight[donors], excess[donors], boundaries)) / w
            )
            # Fix the number of students before spreading spare dollars.
            # Receivers that weigh less in total stand in for that part of the
            # donors only.
            goal = _running_total(
                weight[donors], credit_student_counts(excess[donors]), boundaries
            ) * min(1.0, receiver_weight / count)
            held = _whole_students(goal[1:], w, capacity[recipients] / _CREDIT_LIMIT)
            if oversized:
                held = np.ones(1)
            caps = _CREDIT_LIMIT * held
            amounts = np.minimum(shares, caps)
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
            holding[recipients] = np.where(amounts > 0, held, 0)
        used = [i for i in selected if placed[i] > 0]
        receiver_weight = float(weight[used].sum())
        moved = float(weight[used] @ placed[used])
        unplaced = max(0.0, dollars - moved)
        records.append(
            {
                "income_band": b,
                "joint": j,
                "displaced_returns": len(donors),
                "receiving_returns": len(used),
                "displaced_weight": count,
                "displaced_credit": dollars,
                "weighted_students_in": float(
                    weight[donors] @ credit_student_counts(excess[donors])
                ),
                "weighted_students_out": float(weight[used] @ holding[used]),
                "receiver_weight": receiver_weight,
                "moved_credit": moved,
                "unplaced_credit": unplaced,
                "weight_difference": receiver_weight - count,
            }
        )
    return placed, holding, records


def _too_few(*counts: int) -> bool:
    return any(0 < count < RECEIPT_MIN_RECORDS for count in counts)


def disclosed_share_bound(record: dict[str, object]) -> dict[str, object]:
    """Return the share bound's record without its dollar amounts."""
    hidden = [
        "clipped_mass_before",
        "clipped_mass_after",
        "largest_weighted_draw_before",
        "largest_weighted_draw_after",
    ]
    return {**record, **dict.fromkeys(hidden)}


def _disclosed_move(row: dict[str, object]) -> dict[str, object]:
    """Return a row's counts and weights, and coarse shares on many returns."""
    shown = {name: row[name] for name in _MOVE_COUNTS}
    shown |= {"student_ratio": None, "placed_credit_at_least": None}
    if row["displaced_returns"] >= _SHARE_MIN_RETURNS:
        students = row["weighted_students_out"] / row["weighted_students_in"]
        shown["student_ratio"] = round(students, 2)
        shown["placed_credit_at_least"] = max(
            share
            for share in _PLACED_SHARES
            if share * row["displaced_credit"] <= row["moved_credit"]
        )
    return shown


def disclosed_placement(receipt: dict[str, object]) -> dict[str, object]:
    """Return the part of the receipt that a build may publish.

    It names what to show, and shows no dollar amount. The finished file is
    public, so an amount beside it can give away one return by subtraction.
    One small group hides every group, because the others and the total would
    give it away too.
    """

    def withhold(row: dict[str, object]) -> bool:
        return _too_few(row["displaced_returns"], row["receiving_returns"])

    moves = receipt["aotc_moves"]
    total = {name: sum(row[name] for row in moves) for name in _MOVE_TOTALS}
    hide_groups = any(map(withhold, moves))
    hide_total = withhold(total)
    result = {
        "aotc_moves_withheld": hide_groups,
        "aotc_moves": None
        if hide_groups
        else [
            {
                "income_band": row["income_band"],
                "joint": row["joint"],
                **_disclosed_move(row),
            }
            for row in moves
        ],
        "aotc_moves_total_withheld": hide_total,
        "aotc_moves_total": None if hide_total else _disclosed_move(total),
    }
    for kind in ("separate_llc", "unplaced_llc"):
        withheld = _too_few(receipt[f"{kind}_returns"])
        result[f"{kind}_withheld"] = withheld
        for name in ("returns", "weight"):
            result[f"{kind}_{name}"] = None if withheld else receipt[f"{kind}_{name}"]
    return result


def place_education_tuition(
    people: pd.DataFrame, units: pd.DataFrame, *, seed: int
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return aligned person inputs and aggregate losses for one support role.

    Units are indexed by tax unit ID and carry both draws, total income,
    joint and separate status and the design weight. Stable IDs break age ties.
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
    # isin([True, False]) would also take the numbers 0 and 1.
    if enrollment.isna().any() or pd.api.types.infer_dtype(
        enrollment, skipna=False
    ) not in {"boolean", "empty"}:
        raise ValueError("Education needs a known college student flag.")
    student = enrollment.to_numpy(dtype=bool)
    ages = pd.to_numeric(people["age"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(ages[student]).all():
        raise ValueError("Education needs a finite age for every college student.")
    ids = people["person_id"].to_numpy()
    students = np.bincount(unit[student], minlength=len(units))
    weights = units["weight"].to_numpy(dtype=float)
    credit, holding, moves = _move_credit(units, students, seed=seed)
    ordered = np.lexsort((ids, ages, unit))
    ordered = ordered[student[ordered]]
    rank = np.arange(len(ordered)) - np.repeat(students.cumsum() - students, students)
    holders = ordered[rank < holding[unit[ordered]]]
    aotc = np.zeros(len(people), dtype=bool)
    aotc[holders] = True
    share = credit[unit[holders]] / holding[unit[holders]]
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
    # Separate filers keep their tuition but cannot claim either credit.
    separate_llc = (lifetime > 0) & units["separate"].to_numpy(dtype=bool)
    unplaced &= weights > 0
    separate_llc &= weights > 0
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
        "separate_llc_returns": int(separate_llc.sum()),
        "separate_llc_weight": float(weights[separate_llc].sum()),
        "separate_llc_tuition": float(weights[separate_llc] @ lifetime[separate_llc]),
        "unplaced_llc_returns": int(unplaced.sum()),
        "unplaced_llc_weight": float(weights[unplaced].sum()),
        "unplaced_llc_tuition": float(weights[unplaced] @ lifetime[unplaced]),
    }
