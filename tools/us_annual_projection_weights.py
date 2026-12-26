"""Check the annual household weights and the shares they give each geography."""

from __future__ import annotations

import math

import numpy as np

from microcosm.build import us_annual_static_aging as aging
from microcosm.calibrate import BOUNDS_LADDER, FIXED_BOUNDS
from microcosm.calibrate.static_aging import _effective_sample_size


def _weight_bounds(settings: dict, receipt: dict) -> tuple[float, float, float]:
    """Return the kept lower and upper bounds and the ladder's relative margin."""
    mode = settings.get("raking_bounds")
    lower = settings.get("min_weight_ratio")
    upper = settings.get("max_weight_ratio")
    margin = 0.0
    if mode == BOUNDS_LADDER:
        bounds = receipt.get("bounds")
        if lower is not None or upper is not None or not bounds:
            raise ValueError("Expected per-year raking bounds instead of fixed bounds")
        if bounds["bounds"] == "unbounded":
            lower, upper = bounds["box"]
            margin = 1e-12
        elif bounds["bounds"] in ("box", "wide"):
            lower, upper = bounds["lower"], bounds["upper"]
        else:
            raise ValueError("Unknown raking bound in projection receipt")
    elif mode is None:
        # Adam records only an upper cap. The runner already requires positive weights.
        lower = settings.get("min_weight_ratio", 0.0)
    elif mode != FIXED_BOUNDS:
        raise ValueError("Unknown raking bounds in candidate settings")
    if type(upper) not in (int, float) or not math.isfinite(upper) or upper <= 0:
        raise ValueError("Missing or invalid maximum household weight ratio")
    if (
        type(lower) not in (int, float)
        or not math.isfinite(lower)
        or not 0 <= lower <= upper
    ):
        raise ValueError("Missing or invalid minimum household weight ratio")
    return lower, upper, margin


def _check_sample_size(before, after, receipt, minimum, weights, failures):
    # Use the calibration library's rescaled Kish calculation to avoid overflow
    # when squaring the weights, but measure the two stored vectors afresh.
    base, base_error = _effective_sample_size(before)
    actual, error = _effective_sample_size(after)
    if not base or not actual:
        raise ValueError(f"Invalid effective sample size: {base_error or error}")
    ratio = actual / base
    weights.update(
        base_effective_sample_size=base,
        effective_sample_size=actual,
        effective_sample_size_ratio=ratio,
    )
    floor = weights["min_effective_sample_size_ratio"] = {"status": "not_run"}
    if receipt is None:
        return
    shift = receipt.get("weight_shift", {})
    if not isinstance(shift, dict):
        raise ValueError("Expected a weight_shift object in the projection receipt")
    if "effective_sample_size_ratio" in shift:
        reported = shift["effective_sample_size_ratio"]
        weights["reported_effective_sample_size_ratio"] = reported
        if type(reported) not in (int, float) or not math.isclose(
            ratio, reported, rel_tol=1e-9
        ):
            failures.append(
                f"effective_sample_size_ratio {ratio} differs from receipt {reported}"
            )
    if minimum is not None:
        floor["status"] = "failed" if ratio < minimum else "passed"
        if ratio < minimum:
            failures.append(f"effective sample size ratio {ratio} below {minimum}")


def _check_shares(receipt, tolerances, evidence, failures):
    shares = evidence["geography_shares"]
    if aging._SHARE_STATE_COLUMN not in shares or len(shares) != 2:
        raise ValueError("The County Files require both state and county shares")
    for name, values in shares.items():
        level = "state" if name == aging._SHARE_STATE_COLUMN else "county"
        limit = tolerances[f"max_{level}_share_change"]
        drift = values["max_abs_share_change"]
        if drift > limit:
            failures.append(f"{name} share change {drift} exceeds {limit}")
    if receipt is not None and receipt["geography_shares"] != shares:
        evidence["reported_geography_shares"] = receipt["geography_shares"]
        failures.append("geography_shares differ from the projection receipt")

    relative = evidence["state_share_relative_change"] = {"status": "not_run"}
    limit = tolerances.get("max_state_share_relative_change")
    if limit is not None:
        # Every represented state has positive mass in the base.
        changes = {
            code: abs(row["projected_share"] - row["base_share"]) / row["base_share"]
            for code, row in shares[aging._SHARE_STATE_COLUMN]["values"].items()
        }
        state = max(changes, key=changes.get)
        largest = changes[state]
        relative.update(
            state_fips=state,
            max_relative_change=largest,
            status="failed" if largest > limit else "passed",
        )
        if largest > limit:
            failures.append(
                f"state_fips {state} relative share change {largest} exceeds {limit}"
            )


def check_weights(
    before: np.ndarray,
    after: np.ndarray,
    settings: dict,
    receipt: dict | None,
    tolerances: dict,
    evidence: dict,
    failures: list[str],
) -> None:
    weights = evidence["household_weight"]
    ratios = after / before
    if not np.isfinite(ratios).all() or not (ratios > 0).all():
        raise ValueError("Invalid household weight ratio")
    weights.update(min_ratio=float(ratios.min()), max_ratio=float(ratios.max()))
    _check_sample_size(
        before,
        after,
        receipt,
        tolerances.get("min_effective_sample_size_ratio"),
        weights,
        failures,
    )
    _check_shares(receipt, tolerances, evidence, failures)
    ceiling = weights["max_weight_ratio_ceiling"] = {"status": "not_run"}
    if receipt is None:
        return
    lower, upper, margin = _weight_bounds(settings, receipt)
    weights.update(min_weight_ratio=lower, max_weight_ratio=upper, bounds_margin=margin)
    if margin:
        # The ladder tests the ratios themselves when retaining an unbounded solve.
        below = weights["min_ratio"] < lower * (1 - margin)
        above = weights["max_ratio"] > upper * (1 + margin)
    else:
        # Adam and clipped raking multiply the bounds by the original weights.
        # Dividing back can put a weight one ulp outside its bound.
        below = (after < lower * before).any()
        above = (after > upper * before).any()
    if below:
        failures.append(f"household weight ratio below {lower}")
    if above:
        failures.append(f"household weight ratio exceeds {upper}")
    limit = tolerances.get("max_weight_ratio_ceiling")
    if limit is not None:
        exceeded = upper > limit or (after > limit * before).any()
        ceiling["status"] = "failed" if exceeded else "passed"
        if exceeded:
            failures.append(
                f"household weight cap {upper} or observed ratio "
                f"{weights['max_ratio']} exceeds ceiling {limit}"
            )
