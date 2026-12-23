"""Place self-employed health premiums within each return's earnings limit.

Keep a draw up to the limit when at least half fits. Match larger displaced
amounts first to empty returns that can carry them. Widen the search before
clipping. Share spare dollars in proportion to the premiums already placed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import accumulate

import numpy as np
import pandas as pd

from microcosm.build.donor_aging import RECEIPT_MIN_RECORDS
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.population_structure_holdout import (
    SOCIAL_SECURITY_COMPONENTS,
)
from microcosm.build.us_runtime.puf_support import PUF_SE_HEALTH_DEDUCTION
from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SNAP_FILL_INCOME_COLUMNS,
)
from microcosm.build.us_runtime.unit_placement import (
    TAX_UNIT_ROLE_COLUMN,
    tax_unit_filer_mask,
)

INCOME_BAND_EDGES = (25_000, 50_000, 100_000, 200_000, 500_000)
EARNED_INCOME_LIMIT = "self_employed_health_insurance_earned_income_limit"


def _total_income(person: pd.DataFrame) -> np.ndarray:
    """Use signed money income plus gains, counting each component once.

    Partnership earnings subject to SE tax are part of partnership income.
    Farm operations are distinct from the Schedule J averaging field.
    """
    columns = (
        *SNAP_FILL_INCOME_COLUMNS,
        *(
            f"{name}_reported" if f"{name}_reported" in person else name
            for name in SOCIAL_SECURITY_COMPONENTS
        ),
        "short_term_capital_gains",
        "long_term_capital_gains_before_response",
        "non_sch_d_capital_gains",
    )
    income = np.zeros(len(person))
    for column in columns:
        if column in person:
            income += person[column].to_numpy(dtype=float)
    if not np.isfinite(income).all():
        raise SourceRuntimeError("Nonfinite income in premium matching.")
    return income


@dataclass
class _Group:
    # Each pair is an amount and the weight still to match at that amount.
    remaining: list[tuple[float, float]]
    extra: float
    receivers: list[int] = field(default_factory=list)
    excess: float = 0.0


def _match_level(
    group: _Group,
    candidates: np.ndarray,
    weights: np.ndarray,
    limits: np.ndarray,
    moved: np.ndarray,
    *,
    clip: bool = False,
) -> None:
    """Walk the group's falling amounts once. Candidates are in draw order."""
    if not candidates.size:
        return
    line = group.remaining
    caps = limits[candidates]
    if clip:
        ready = []
        by_limit = np.argsort(-caps, kind="stable").tolist()
    else:
        # The initial ranks are sorted, so they already form a heap.
        ready = np.flatnonzero(caps >= line[0][0]).tolist()
        later = np.flatnonzero((caps < line[0][0]) & (caps >= line[-1][0]))
        by_limit = later[np.argsort(-caps[later])].tolist()
    ranked_limits = caps.tolist()
    skipped = []
    # The weight after each draw, added up from the end. Taking each match off
    # one running total would leave rounding error as large as a small weight.
    after = [*accumulate((width for _, width in reversed(line)), initial=0.0)][-2::-1]
    # Adding or taking off each draw rounds once, by half an epsilon at most.
    # Twice the bound for both sums keeps every closer case for the walk.
    margin = 1 + (4 * len(line) + 16) * np.finfo(float).eps
    refused = set()
    cursor = 0
    i = 0
    while i < len(line) and (ready or cursor < len(by_limit)):
        amount, first = line[i]
        if clip:
            rank = by_limit[cursor]
            cursor += 1
        else:
            # A return enters the heap once and stays eligible as amounts fall.
            while cursor < len(by_limit) and ranked_limits[by_limit[cursor]] >= amount:
                heappush(ready, by_limit[cursor])
                cursor += 1
            if not ready:
                skipped.append(line[i])
                i += 1
                continue
            rank = heappop(ready)

        row = int(candidates[rank])
        weight = float(weights[row])
        # The rule below would refuse a return this heavy. Say so without
        # walking the line, which could otherwise repeat for every return.
        if clip:
            left = first + after[i]
            if weight in refused or weight > margin * max(
                left, 2 * (left - group.excess)
            ):
                continue
        # Integrate from this point across as many draws as the return spans.
        start = i
        needed = weight
        dollars = 0.0
        while i < len(line):
            value, width = line[i]
            if width > needed:
                dollars += value * needed
                line[i] = (value, width - needed)
                needed = 0.0
                break
            dollars += value * width
            needed -= width
            i += 1
            if needed == 0:
                break
        if needed > 0:
            # A whole return must bring us closer. Leave a tie for widening.
            if needed + group.excess >= weight - needed - group.excess:
                i = start
                if clip:
                    # A lighter return further down may still fit. Another of
                    # this weight can't until one that fits shortens the line.
                    refused.add(weight)
                    continue
                break
            group.excess += needed
        refused.clear()
        premium = min(amount, dollars / weight)
        if clip and premium > ranked_limits[rank]:
            premium = ranked_limits[rank]
            group.extra += dollars - premium * weight
        moved[row] = premium
        group.receivers.append(row)
    group.remaining = skipped + line[i:]


def _spread_extra(
    rows: np.ndarray,
    moved: np.ndarray,
    weights: np.ndarray,
    limits: np.ndarray,
    largest: float,
    extra: float,
) -> None:
    """Raise premiums by one factor, freezing each at its own ceiling."""
    current = moved[rows]
    ceiling = np.minimum(limits[rows], largest)
    # In increasing order of the factor at which each receiver fills, price
    # each increase using only the dollars still free to grow.
    factors = ceiling / current
    order = np.argsort(factors)
    levels = factors[order]
    active = (current * weights[rows])[order][::-1].cumsum()[::-1]
    cost = (np.diff(levels, prepend=1.0) * active).cumsum()
    stop = int(cost.searchsorted(extra))
    if stop == len(rows):
        moved[rows] = ceiling
        return
    factor = 1.0 + extra / active[stop]
    if stop:
        factor = levels[stop - 1] + (extra - cost[stop - 1]) / active[stop]
    moved[rows] = np.minimum(ceiling, current * factor)


def _move(
    ids: np.ndarray,
    weights: np.ndarray,
    drawn: np.ndarray,
    kept: np.ndarray,
    limits: np.ndarray,
    bands: np.ndarray,
    joint: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, float, list[dict[str, object]]]:
    """Give every group first claim on its own receivers before widening."""
    moving = (drawn > 0) & (kept == 0) & (weights > 0)
    partial = (kept > 0) & (kept < drawn)
    groups = {}
    band_count = len(INCOME_BAND_EDGES) + 1
    for band in range(band_count):
        for status in (False, True):
            members = (bands == band) & (joint == status)
            donors = np.flatnonzero(moving & members)
            if not donors.size:
                continue
            donors = donors[np.lexsort((ids[donors], -drawn[donors]))]
            capped = np.flatnonzero(partial & members)
            capped = capped[np.argsort(ids[capped])]
            groups[band, status] = _Group(
                list(
                    zip(drawn[donors].tolist(), weights[donors].tolist(), strict=True)
                ),
                float(((drawn[capped] - kept[capped]) * weights[capped]).sum()),
            )

    moved = np.zeros(len(ids))
    if not groups:
        return moved, 0.0, []
    candidates = np.flatnonzero((drawn == 0) & (limits > 0) & (weights > 0))
    priorities = stable_identity_uniforms(
        ids[candidates].tolist(), seed=seed, salt=PUF_SE_HEALTH_DEDUCTION
    )
    candidates = candidates[np.lexsort((ids[candidates], priorities))]
    candidate_bands = bands[candidates]
    candidate_joint = joint[candidates]

    # Search both neighbors together. Then relax filing type, nearest first.
    levels = [(True, 0), (True, 1)] + [(False, d) for d in range(band_count)]
    for same_type, distance in levels:
        for (band, status), group in groups.items():
            if not group.remaining:
                continue
            mask = abs(candidate_bands - band) == distance
            if same_type:
                mask &= candidate_joint == status
            pool = candidates[mask]
            pool = pool[moved[pool] == 0]
            _match_level(group, pool, weights, limits, moved)

    ratios = []
    excess = 0.0
    for (band, status), group in groups.items():
        if group.remaining:
            _match_level(
                group,
                candidates[moved[candidates] == 0],
                weights,
                limits,
                moved,
                clip=True,
            )
        rows = np.asarray(group.receivers, dtype=int)
        sources = moving & (bands == band) & (joint == status)
        largest = float(drawn[sources].max())
        if rows.size and group.extra > 0:
            _spread_extra(rows, moved, weights, limits, largest, group.extra)
        # A skipped stretch can offset an overshoot in this group only.
        unfilled = sum(width for _, width in group.remaining)
        excess += max(0.0, group.excess - unfilled)
        withheld = min(int(sources.sum()), rows.size) < RECEIPT_MIN_RECORDS
        ratios.append(
            {
                "income_band": band,
                "joint": status,
                "withheld": withheld,
                "largest_placed_to_drawn": (
                    None if withheld else float(moved[rows].max() / largest)
                ),
            }
        )
    return moved, excess, ratios


def _totals(amount: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    return {
        "weighted_returns": float(weights[amount > 0].sum()),
        "weighted_dollars": float((amount * weights).sum()),
    }


def place_deductions(
    person: pd.DataFrame,
    tax_unit: pd.DataFrame,
    *,
    copies: np.ndarray,
    eligible: np.ndarray,
    covered: np.ndarray,
    premiums: np.ndarray,
    seed: int,
) -> dict[str, object]:
    """Replace copy premiums in place and return aggregate evidence by half.

    The person limit is Form 7206 line 13 from the build's engine. It
    apportions half the SE tax by positive profits and charges the pension
    deduction to Schedule C before choosing the largest business.
    """
    ids = tax_unit["tax_unit_id"].to_numpy()
    unit = pd.Index(ids).get_indexer(person["person_tax_unit_id"])
    if (unit < 0).any():
        raise SourceRuntimeError("Premium matching found an unknown tax unit.")
    is_copy = np.zeros(len(ids), dtype=bool)
    is_copy[unit[copies]] = True
    if not np.array_equal(is_copy[unit], copies):
        raise SourceRuntimeError("A tax unit spans both premium sources.")
    weights = tax_unit["tax_unit_weight"].to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise SourceRuntimeError("Premium matching needs finite nonnegative weights.")
    drawn = np.zeros(len(ids))
    limits = np.zeros(len(ids))
    kept = np.zeros(len(ids))
    moved = np.zeros(len(ids))
    excess = 0.0
    ratios = []
    if copies.any():
        drawn[is_copy] = tax_unit.loc[is_copy, PUF_SE_HEALTH_DEDUCTION].to_numpy(
            dtype=float
        )
        cap = person[EARNED_INCOME_LIMIT].to_numpy(dtype=float)
        if any(not np.isfinite(x).all() or (x < 0).any() for x in (drawn, cap)):
            raise SourceRuntimeError(
                "Invalid premium deduction or earned income limit."
            )
        filers = copies & tax_unit_filer_mask(person[TAX_UNIT_ROLE_COLUMN])
        barred = np.zeros(len(ids), dtype=bool)
        barred[unit[filers & covered]] = True
        candidates = np.flatnonzero(filers & eligible & ~barred[unit] & (cap > 0))
        # Largest available earnings first. Break an exact tie by person ID.
        order = np.lexsort(
            (person["person_id"].to_numpy()[candidates], -cap[candidates])
        )
        candidates = candidates[order]
        holders = candidates[np.unique(unit[candidates], return_index=True)[1]]
        limits[unit[holders]] = cap[holders]

        income = np.bincount(
            unit[filers], weights=_total_income(person.loc[filers]), minlength=len(ids)
        )
        status = (
            "filing_status_input"
            if "filing_status_input" in tax_unit
            else "filing_status"
        )
        joint = tax_unit[status].isin(["JOINT", b"JOINT"]).to_numpy()
        kept = np.where(limits >= drawn / 2, np.minimum(drawn, limits), 0.0)
        moved, excess, ratios = _move(
            ids,
            weights,
            drawn,
            kept,
            limits,
            np.searchsorted(INCOME_BAND_EDGES, income, side="right"),
            joint,
            seed=seed,
        )
        premiums[copies] = 0
        premiums[holders] = (kept + moved)[unit[holders]]

    held = np.bincount(unit, weights=premiums, minlength=len(ids))
    receipt = {}
    for name, rows in (("asec", ~is_copy), ("puf_tax_detail", is_copy)):
        # Sum in ID order so the receipt survives a row shuffle bit for bit.
        indices = np.flatnonzero(rows)
        indices = indices[np.argsort(ids[indices])]
        w = weights[indices]
        original = _totals(drawn[indices], w)
        usable = _totals(kept[indices], w)
        placed = _totals(moved[indices], w)
        over = excess if name == "puf_tax_detail" else 0.0
        unplaced = {k: original[k] - usable[k] - placed[k] for k in placed}
        unplaced["weighted_returns"] += over
        # Rounding can leave a trace below zero. A real shortfall is a bug.
        if any(value < -1e-6 * original[k] for k, value in unplaced.items()):
            raise SourceRuntimeError("Premium matching placed more than was drawn.")
        receipt[name] = {
            "drawn": original,
            "usable_as_drawn": usable,
            "moved": placed,
            "not_placed": {k: max(0.0, value) for k, value in unplaced.items()},
            "excess_weighted_returns": over,
            "held": _totals(held[indices], w),
            "by_group": ratios if name == "puf_tax_detail" else [],
        }
    return receipt
