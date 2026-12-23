"""Match tax returns' self-employed health deductions to eligible filers."""

from __future__ import annotations

import numpy as np
import pandas as pd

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


def _draw_receivers(
    candidates: np.ndarray, weights: np.ndarray, target: float
) -> np.ndarray:
    """Take a random prefix and use the closest available last weight.

    Returns cannot be split. Picking the closest last return often closes
    the gap exactly when a random prefix would cross the target.
    """
    cumulative = weights[candidates].cumsum()
    stop = int(cumulative.searchsorted(target))
    if stop == len(candidates):
        return candidates
    # Try replacing the last return below the cutoff as well as adding
    # one. For weights 1, 2 and a target of 2, replacing the 1 is exact.
    best = candidates[:stop]
    error = target - (cumulative[stop - 1] if stop else 0)
    for count in (stop, stop - 1) if stop else (0,):
        gap = target - (cumulative[count - 1] if count else 0)
        rest = candidates[count:]
        last = rest[np.argmin(abs(weights[rest] - gap))]
        if abs(weights[last] - gap) < error:
            best = np.append(candidates[:count], last)
            error = abs(weights[last] - gap)
            if error == 0:
                break
    return best


def _match_amounts(
    amounts: np.ndarray,
    source_weights: np.ndarray,
    capacities: np.ndarray,
    receiver_weights: np.ndarray,
) -> np.ndarray:
    """Integrate the ascending amount distribution over receiver weights.

    One source interval may cover several receivers. At a boundary the
    receiver gets a weighted mean. A shortage leaves the unmatched share
    of dollars behind. A rounding overshoot never creates dollars.
    """
    supply = source_weights.cumsum()
    demand = receiver_weights.cumsum()
    edges = np.r_[0.0, demand] * (supply[-1] / demand[-1])
    dollars = np.interp(
        edges, np.r_[0.0, supply], np.r_[0.0, (amounts * source_weights).cumsum()]
    )
    dollars *= min(1.0, demand[-1] / supply[-1])
    assigned = np.minimum(np.diff(dollars) / receiver_weights, capacities)
    # Keep dollars clipped at a small business within the selected group
    # wherever possible. Fill the largest remaining limits first so the
    # amounts still increase with earnings.
    shortfall = dollars[-1] - (assigned * receiver_weights).sum()
    if shortfall > 0:
        spare = ((capacities - assigned) * receiver_weights)[::-1]
        extra = np.diff(np.minimum(np.r_[0.0, spare.cumsum()], shortfall))
        assigned = np.minimum(assigned + extra[::-1] / receiver_weights, capacities)
    return assigned


def _move(
    ids: np.ndarray,
    weights: np.ndarray,
    drawn: np.ndarray,
    limits: np.ndarray,
    bands: np.ndarray,
    joint: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Give every group first claim on its own receivers before widening."""
    moving = (drawn > limits) & (weights > 0)
    open_rows = (drawn == 0) & (limits > 0) & (weights > 0)
    priorities = np.zeros(len(ids))
    priorities[open_rows] = stable_identity_uniforms(
        ids[open_rows], seed=seed, salt=PUF_SE_HEALTH_DEDUCTION
    )
    groups = {}
    for band in range(len(INCOME_BAND_EDGES) + 1):
        for status in (False, True):
            donors = np.flatnonzero(moving & (bands == band) & (joint == status))
            if donors.size:
                donors = donors[np.lexsort((ids[donors], drawn[donors]))]
                groups[band, status] = donors

    selected = {key: [] for key in groups}
    needed = {key: weights[rows].sum() for key, rows in groups.items()}
    # First try the same band, then either neighbor with the same filing
    # type. Finally pool filing types, still searching nearest bands first.
    for same_type, distance in [(True, 0), (True, 1)] + [
        (False, d) for d in range(len(INCOME_BAND_EDGES) + 1)
    ]:
        for key, remaining in needed.items():
            if remaining <= 0:
                continue
            band, status = key
            mask = open_rows & (abs(bands - band) == distance)
            if same_type:
                mask &= joint == status
            candidates = np.flatnonzero(mask)
            if not candidates.size:
                continue
            order = np.lexsort((ids[candidates], priorities[candidates]))
            chosen = _draw_receivers(candidates[order], weights, remaining)
            open_rows[chosen] = False
            selected[key].extend(chosen)
            needed[key] -= weights[chosen].sum()

    moved = np.zeros(len(ids))
    for key, donors in groups.items():
        receivers = np.asarray(selected[key], dtype=int)
        if receivers.size:
            order = np.lexsort((ids[receivers], limits[receivers]))
            receivers = receivers[order]
            moved[receivers] = _match_amounts(
                drawn[donors], weights[donors], limits[receivers], weights[receivers]
            )
    # Do not offset a shortage in one group against an overshoot elsewhere.
    excess = sum(max(-gap, 0.0) for gap in needed.values())
    return moved, float(excess)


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
    moved = np.zeros(len(ids))
    excess = 0.0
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
        moved, excess = _move(
            ids,
            weights,
            drawn,
            limits,
            np.searchsorted(INCOME_BAND_EDGES, income, side="right"),
            joint,
            seed=seed,
        )
        premiums[copies] = 0
        kept = np.where(drawn <= limits, drawn, 0.0)
        premiums[holders] = (kept + moved)[unit[holders]]

    held = np.bincount(unit, weights=premiums, minlength=len(ids))
    receipt = {}
    for name, rows in (("asec", ~is_copy), ("puf_tax_detail", is_copy)):
        w = weights[rows]
        rejected = _totals(np.where(drawn > limits, drawn, 0)[rows], w)
        placed = _totals(moved[rows], w)
        over = excess if name == "puf_tax_detail" else 0.0
        unplaced = {k: rejected[k] - placed[k] for k in placed}
        unplaced["weighted_returns"] += over
        receipt[name] = {
            "drawn": _totals(drawn[rows], w),
            "usable_as_drawn": _totals(np.where(drawn <= limits, drawn, 0)[rows], w),
            "moved": placed,
            "not_placed": {k: max(0.0, value) for k, value in unplaced.items()},
            "excess_weighted_returns": over,
            "held": _totals(held[rows], w),
        }
    return receipt
