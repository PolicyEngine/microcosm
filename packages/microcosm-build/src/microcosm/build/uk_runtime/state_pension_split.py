"""Split annual State Pension into flat-rate and CPI-linked base inputs."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from microcosm.build.stochastic_assignment import (
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime import receipt_counts
from microcosm.build.uk_runtime.weekly_annualisation import WEEKS_IN_YEAR

__all__ = [
    "STATE_PENSION_COMPONENT_COLUMNS",
    "STATE_PENSION_SPLIT_COLUMNS",
    "STATE_PENSION_SPLIT_PAIR",
    "STATE_PENSION_SPLIT_TYPE",
    "STATE_PENSION_TYPES",
    "check_state_pension_export",
    "SharePrior",
    "refuse_state_pension_components",
    "split_state_pension",
]

STATE_PENSION_SPLIT_TYPE = "state_pension_split_type"
STATE_PENSION_SPLIT_PAIR = (
    "state_pension_flat_share",
    "state_pension_addon_weekly_base",
)
STATE_PENSION_SPLIT_COLUMNS = (*STATE_PENSION_SPLIT_PAIR, STATE_PENSION_SPLIT_TYPE)
STATE_PENSION_TYPES = ("BASIC", "NEW", "NONE")
STATE_PENSION_SPLIT_SEED = 0
STATE_PENSION_SPLIT_SALT = "state_pension_flat_share"
# policyengine-uk drops the stored split for every person in a period where any
# of these components carries an input, and falls back to its cap split.
STATE_PENSION_COMPONENT_COLUMNS = (
    "basic_state_pension",
    "new_state_pension",
    "additional_state_pension",
)

# With uniforms at most the float below 1, every exponential draw is at
# least 2**-53. This scale saturates every draw, including zero-weight rows.
_ALL_FLAT_SCALE = float(2**53)
_BISECTION_STEPS = 128


@dataclass(frozen=True)
class SharePrior:
    """Censored exponential prior for the flat amount's share of its bound.

    For a keyed uniform u, the share is lower + (1 - lower) times
    min(1, scale * -log(u)). Each positive scale gives a point mass at 1
    and a continuous part on [lower, 1). Scale zero puts all shares at lower.
    The default lower of 0.5 and the family are placeholders for the design
    owner's choice. They have no empirical calibration here.
    """

    lower: float = 0.5

    def __post_init__(self) -> None:
        lower = float(self.lower)
        if not 0.0 <= lower < 1.0:
            raise ValueError("SharePrior.lower must lie in [0, 1).")
        object.__setattr__(self, "lower", lower)

    def _shares(self, draws: np.ndarray, scale: float) -> np.ndarray:
        return self.lower + (1.0 - self.lower) * np.minimum(1.0, scale * draws)


_DEFAULT_PRIOR = SharePrior()


def refuse_state_pension_components(columns: Sequence[Hashable], where: str) -> None:
    """Refuse a table that stores a State Pension component as a column.

    A stored component switches policyengine-uk's split off for every person
    in that period, so the split inputs would be ignored without an error.
    """
    stored = sorted(set(STATE_PENSION_COMPONENT_COLUMNS).intersection(columns))
    if stored:
        raise ValueError(
            f"{where} stores State Pension component columns {stored}; "
            "policyengine-uk would then ignore the State Pension split for "
            "every person."
        )


def check_state_pension_export(person, receipt: object, period: str) -> None:
    """Require the fitted inputs and their own data-year evidence before writing."""
    if not isinstance(receipt, Mapping):
        raise ValueError("UK export requires a state_pension_split receipt.")
    data_year = receipt.get("data_year")
    if type(data_year) is not int:
        raise ValueError("state_pension_split receipt requires an integer data_year.")
    if int(period) != data_year:
        raise ValueError(
            f"UK export period {period} differs from the State Pension split data year {data_year}."
        )
    refuse_state_pension_components(person.columns, "UK export frame")
    missing = sorted(set(STATE_PENSION_SPLIT_COLUMNS) - set(person))
    if missing:
        raise ValueError(f"UK export lacks state_pension_split inputs {missing}.")
    names = person[STATE_PENSION_SPLIT_TYPE]
    if not names.isin(STATE_PENSION_TYPES).all():
        raise ValueError(
            f"UK export has missing or unknown {STATE_PENSION_SPLIT_TYPE}."
        )
    share, _ = STATE_PENSION_SPLIT_PAIR
    if (person.loc[names == "NONE", share] != 0).any():
        raise ValueError(f"UK export has non-zero {share} on a stored NONE.")


def _fit_cell(
    annual: np.ndarray,
    cap_bound: np.ndarray,
    weight: np.ndarray,
    draws: np.ndarray,
    prior: SharePrior,
    target: float | None,
    *,
    upper_bound: bool,
    cell: Hashable,
) -> tuple[float, float, float, float]:
    def total_at(scale: float) -> float:
        flat = cap_bound * prior._shares(draws, scale)
        return math.fsum(weight * (annual - flat))

    minimum = total_at(_ALL_FLAT_SCALE)
    maximum = total_at(0.0)
    if target is None or target == minimum:
        return _ALL_FLAT_SCALE, minimum, maximum, minimum
    if target < minimum or (target > maximum and not upper_bound):
        raise ValueError(
            f"CPI-linked target for cell {cell!r} is outside the reachable range."
        )
    if target >= maximum:
        return 0.0, minimum, maximum, maximum

    # CPI-linked pounds decrease with scale. Keep the high endpoint feasible
    # so the same solver can enforce a hard upper bound without overshooting.
    low, high = 0.0, _ALL_FLAT_SCALE
    achieved = minimum
    for _ in range(_BISECTION_STEPS):
        mid = (low + high) / 2.0
        if mid == low or mid == high:
            break
        total = total_at(mid)
        if total > target:
            low = mid
        else:
            high, achieved = mid, total
            if math.isclose(achieved, target, rel_tol=1e-12, abs_tol=1e-9):
                break
    if not math.isclose(achieved, target, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError(f"CPI-linked fit for cell {cell!r} did not converge.")
    return high, minimum, maximum, achieved


def split_state_pension(
    *,
    person_id: np.ndarray,
    annual_total: np.ndarray,
    cap_weekly: np.ndarray,
    sp_type: np.ndarray,
    cell_key: Sequence[Hashable] | np.ndarray,
    household_weight: np.ndarray,
    source_household_id: np.ndarray,
    targets: Mapping[Hashable, float] | None = None,
    upper_bounds: Mapping[Hashable, float] | None = None,
    seed: int = STATE_PENSION_SPLIT_SEED,
    salt: str = STATE_PENSION_SPLIT_SALT,
    prior: SharePrior = _DEFAULT_PRIOR,
) -> tuple[np.ndarray, np.ndarray, dict[Hashable, dict[str, object]]]:
    """Return flat-rate shares, weekly CPI-linked pounds and a cell receipt.

    Inputs are aligned 1-D arrays. Cell keys can also be a sequence of
    hashable labels, including tuples. Annual totals are net of the age
    addition. Totals and weights must be finite and nonnegative. BASIC and
    NEW rows require a positive finite full weekly rate with a finite annual
    equivalent. NONE rows have zero flat amount regardless of their cap.

    Targets and upper bounds are disjoint mappings from observed cell keys
    to weighted annual CPI-linked pounds. Equality targets must be reachable.
    The solver fits to a relative tolerance of 1e-12 or an absolute tolerance
    of 1e-9 pounds. For an upper bound, approach it from below, or take the
    largest achievable total if it already meets the bound. Untargeted cells
    use the full flat amount allowed by the cap and are flagged unidentified.

    The receipt records the fitted scale, target, achieved total and the CPI
    totals at the two share bounds. Its count bands the distinct true source
    households with positive weight. Withhold the figures for a cell below
    the disclosure floor while still applying its fit to the output arrays.
    """

    ids = np.asarray(person_id)
    annual = np.asarray(annual_total, dtype=float)
    weekly = np.asarray(cap_weekly, dtype=float)
    kinds = np.asarray(sp_type, dtype=object)
    weights = np.asarray(household_weight, dtype=float)
    sources = np.asarray(source_household_id, dtype=object)
    if ids.ndim != 1 or any(
        array.shape != ids.shape for array in (annual, weekly, kinds, weights, sources)
    ):
        raise ValueError("State Pension inputs must be aligned 1-D arrays.")
    if len(cell_key) != len(ids) or (
        isinstance(cell_key, np.ndarray) and cell_key.ndim != 1
    ):
        raise ValueError("State Pension cell keys must be aligned with person IDs.")
    if not np.isin(kinds, ("NONE", "BASIC", "NEW")).all():
        raise ValueError("State Pension types must be NONE, BASIC or NEW.")
    if not all(
        np.isfinite(values).all() and (values >= 0).all()
        for values in (annual, weights)
    ):
        raise ValueError(
            "State Pension totals and weights must be finite and nonnegative."
        )

    active = kinds != "NONE"
    cap = np.zeros_like(annual)
    with np.errstate(over="ignore"):
        cap[active] = WEEKS_IN_YEAR * weekly[active]
    if not (np.isfinite(cap[active]) & (cap[active] > 0)).all():
        raise ValueError("BASIC and NEW rows require a positive finite annual cap.")
    cap_bound = np.minimum(annual, cap)

    cells: dict[Hashable, list[int]] = {}
    for index, key in enumerate(cell_key):
        cells.setdefault(key, []).append(index)
    targets = {} if targets is None else targets
    upper_bounds = {} if upper_bounds is None else upper_bounds
    if targets.keys() & upper_bounds.keys():
        raise ValueError("A cell can supply an equality target or an upper bound.")
    for key, value in (*targets.items(), *upper_bounds.items()):
        if key not in cells or not math.isfinite(value) or value < 0:
            raise ValueError(
                "State Pension targets must be finite nonnegative totals for observed cells."
            )

    keys = integer_record_keys(ids, label="state_pension_split person_id")
    uniforms = stable_identity_uniforms(keys, seed=seed, salt=salt)
    # Keep the shared hash's floating-point endpoints inside (0, 1) for log.
    draws = -np.log(np.clip(uniforms, np.finfo(float).tiny, np.nextafter(1.0, 0.0)))
    flat = np.zeros_like(annual)
    receipt: dict[Hashable, dict[str, object]] = {}
    for key, rows in cells.items():
        index = np.asarray(rows)
        upper_bound = key in upper_bounds
        target = (upper_bounds if upper_bound else targets).get(key)
        scale, minimum, maximum, achieved = _fit_cell(
            annual[index],
            cap_bound[index],
            weights[index],
            draws[index],
            prior,
            target,
            upper_bound=upper_bound,
            cell=key,
        )
        flat[index] = cap_bound[index] * prior._shares(draws[index], scale)
        support = receipt_counts.distinct_carriers(sources[index], weights[index])
        flags = ["unidentified"] if target is None else []
        if upper_bound:
            flags.append("upper_bound")
        figures = {
            "parameter": scale,
            "target": None if target is None else float(target),
            "achieved": achieved,
            "cpi_at_full_share": minimum,
            "cpi_at_lowest_share": maximum,
        }
        if support < receipt_counts.UK_DISCLOSURE_FLOOR:
            flags.append("withheld")
            figures = dict.fromkeys(figures)
        receipt[key] = {
            **figures,
            "count": receipt_counts.support_band(support),
            "flags": flags,
        }

    flat_share = np.divide(flat, cap, out=np.zeros_like(flat), where=active)
    return flat_share, (annual - flat) / WEEKS_IN_YEAR, receipt
