"""Check weighted inputs and geography from the stored rows."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from microcosm.build import us_annual_static_aging as aging
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    SignedScale,
    WeightKind,
    Weights,
    apply_scale,
)


def _links(tables: dict[str, pd.DataFrame]) -> Frame:
    """Resolve weights and validate IDs without copying the wide tables."""
    ids = {
        entity: [US_SCHEMA.entity_id_column(entity)] for entity in US_SCHEMA.entities
    }
    ids["person"].extend(
        US_SCHEMA.membership_column(group) for group in US_SCHEMA.group_entities
    )
    weights = tables["household"]["household_weight"].to_numpy()
    if weights.dtype.kind != "f" or not (weights > 0).all():
        raise ValueError("Local household weights must be strictly positive floats")
    return Frame(
        {entity: tables[entity][names] for entity, names in ids.items()},
        US_SCHEMA,
        {"household": Weights(weights, WeightKind.CALIBRATED)},
    )


def _total(values: np.ndarray, weights: np.ndarray) -> float:
    total = float((values * weights).sum())
    if not math.isfinite(total):
        raise ValueError("Non-finite weighted total")
    return total


def _totals(
    original: pd.Series,
    projected: pd.Series,
    before: np.ndarray,
    after: np.ndarray,
    factor: float | dict,
) -> dict:
    """Reweight the original amounts, applying the receipt's factors by sign."""
    if original.dtype.kind not in "iuf" or original.name.endswith("_id"):
        raise ValueError(f"Invalid factor on {original.name}")
    values = original.to_numpy(dtype=float)
    observed = projected.to_numpy(dtype=float)
    factors = factor.values() if isinstance(factor, dict) else [factor]
    if any(type(value) not in (int, float) for value in factors):
        raise ValueError(f"Expected numeric factors on {original.name}")
    scale = SignedScale(**factor) if isinstance(factor, dict) else factor
    expected = apply_scale(values, scale)
    if not np.array_equal(np.sign(values), np.sign(observed)):
        raise ValueError(f"{original.name} changed sign or zero support")
    # A net total alone could hide equally overstated gains and losses.
    parts = {"net": slice(None)}
    if isinstance(scale, SignedScale):
        parts.update(positive=values > 0, negative=values < 0)
    results = {}
    for part, keep in parts.items():
        target = _total(expected[keep], after[keep])
        actual = _total(observed[keep], after[keep])
        error = (
            abs(actual - target) / abs(target)
            if target
            else (0 if actual == 0 else math.inf)
        )
        results[part] = {
            "base": _total(values[keep], before[keep]),
            "reweighted": _total(values[keep], after[keep]),
            "expected": target,
            "actual": actual,
            "relative_error": error if math.isfinite(error) else None,
        }
    return results


def check_aggregates(
    base: dict[str, pd.DataFrame],
    annual: dict[str, pd.DataFrame],
    receipt: dict | None,
    base_columns: set[str],
    tolerances: dict,
    evidence: dict,
) -> None:
    """For 2024 measure every later factored column at its unscaled value."""
    factors = (
        dict.fromkeys(sorted(base_columns), 1.0)
        if receipt is None
        else receipt["factors"]
    )
    if receipt is not None and factors.keys() != receipt["column_series"].keys():
        raise ValueError("Receipt factors and column_series name different columns")
    aging.refuse_protected_factors(factors, what="receipt factors")
    original = _links(base)
    current = original if annual is base else _links(annual)
    before = original.weights_for("household").values
    after = current.weights_for("household").values
    evidence.update(
        household_weight={"base": float(before.sum()), "actual": float(after.sum())},
        geography_shares=aging.geography_share_drift(
            annual["household"], before, after
        ),
        totals={},
        carried={},
    )
    failures = []
    shares = evidence["geography_shares"]
    if "state_fips" not in shares or len(shares) != 2:
        raise ValueError("The County Files require both state and county shares")
    for name, values in shares.items():
        level = "state" if name == "state_fips" else "county"
        limit = tolerances[f"max_{level}_share_change"]
        drift = values["max_abs_share_change"]
        if drift > limit:
            failures.append(f"{name} share change {drift} exceeds {limit}")
    if receipt is not None and receipt["geography_shares"] != shares:
        evidence["reported_geography_shares"] = receipt["geography_shares"]
        failures.append("geography_shares differ from the projection receipt")

    for entity, table in base.items():
        carried = evidence["carried"][entity] = {}
        weighted = None
        for name in table:
            if name == "household_weight":
                continue
            source, actual = table[name], annual[entity][name]
            if name not in factors:
                carried[name] = source.equals(actual)
                if not carried[name]:
                    failures.append(f"carried {entity}.{name} differs from base")
                continue
            if weighted is None:
                weighted = (
                    original.resolve_weights(entity).values,
                    current.resolve_weights(entity).values,
                )
            parts = _totals(source, actual, *weighted, factors[name])
            evidence["totals"][name] = {
                "entity": entity,
                "factor": factors[name],
                **parts,
            }
            limit = tolerances["max_total_relative_error"]
            for part, result in parts.items():
                error = result["relative_error"]
                if error is None or error > limit:
                    failures.append(
                        f"{entity}.{name} {part} total {result['actual']} vs "
                        f"{result['expected']} exceeds relative error limit {limit}"
                    )
    missing = sorted(factors.keys() - evidence["totals"].keys())
    if missing:
        failures.append(f"unmeasured factors {missing}")
    if failures:
        raise ValueError(", ".join(failures))
