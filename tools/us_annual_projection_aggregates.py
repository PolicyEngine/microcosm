"""Check weighted inputs and geography from the stored rows."""

from __future__ import annotations

import math
from collections.abc import Collection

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
from tools.us_annual_projection_weights import check_weights

SOCIAL_SECURITY_COLUMNS = {
    "social_security_retirement": "social_security_retirement_reported",
    "social_security_disability": "social_security_disability_reported",
    "social_security_survivors": "social_security_survivors_reported",
    "social_security_dependents": "social_security_dependents_reported",
}


def reported_names(names: Collection[str], *, require_all: bool = True) -> list[str]:
    """Check the stored spelling before resolving names in their original order.

    A receipt can cover just the factored subset of the person columns.
    """
    old = SOCIAL_SECURITY_COLUMNS.keys() & set(names)
    new = {key for key, value in SOCIAL_SECURITY_COLUMNS.items() if value in names}
    if old & new:
        raise ValueError("Both names are present for the same Social Security amount.")
    if old and new:
        raise ValueError("The Social Security columns mix old and reported names.")
    if require_all and (old or new) and old | new != SOCIAL_SECURITY_COLUMNS.keys():
        raise ValueError("A Social Security column is missing.")
    return [SOCIAL_SECURITY_COLUMNS.get(name, name) for name in names]


def reported_person(table: pd.DataFrame) -> pd.DataFrame:
    """Relabel only the person table, without copying its data blocks."""
    columns = reported_names(table.columns)
    result = table.copy(deep=False)
    result.columns = columns
    return result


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
    # Frame diagnostics can list duplicate, orphaned and dangling IDs.
    try:
        return Frame(
            {entity: tables[entity][names] for entity, names in ids.items()},
            US_SCHEMA,
            {"household": Weights(weights, WeightKind.CALIBRATED)},
        )
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"Invalid entity IDs, memberships or weights ({type(error).__name__})"
        ) from None


def _total(values: np.ndarray, weights: np.ndarray) -> float:
    total = float((values * weights).sum())
    if not math.isfinite(total):
        raise ValueError("Non-finite weighted total")
    return total


def _relative_error(actual: float, expected: float) -> float | None:
    if actual == expected:
        return 0.0
    error = abs(actual - expected) / abs(expected) if expected else math.inf
    return error if math.isfinite(error) else None


def _series(receipt: dict, column: str) -> dict:
    """Read the growth from the two series levels, independently of the factor."""
    name = receipt["column_series"][column]
    totals, indices = receipt["totals"], receipt["indices"]
    is_total = name in totals
    if is_total == (name in indices):
        raise ValueError(
            f"{column} series {name} must be in exactly one of totals and indices"
        )
    levels = (totals if is_total else indices)[name]
    base = levels.get(str(receipt["base_year"]))
    projected = levels.get(str(receipt["year"]))
    if any(type(value) not in (float, int) for value in (base, projected)) or not base:
        raise ValueError(f"Missing or invalid series levels for {name}")
    growth = projected / base
    if not math.isfinite(growth) or growth <= 0:
        raise ValueError(f"Invalid series growth for {name}")
    result = {
        "name": name,
        "kind": "total" if is_total else "index",
        "base": base,
        "projected": projected,
        "growth": growth,
    }
    if not is_total:
        factor = receipt["factors"][column]
        if type(factor) not in (int, float):
            raise ValueError(f"Expected one numeric index factor for {column}")
        result["factor_relative_error"] = _relative_error(factor, growth)
    return result


def _totals(
    original: pd.Series,
    projected: pd.Series,
    before: np.ndarray,
    after: np.ndarray,
    factor: float | dict,
    series: dict | None,
) -> tuple[dict, float | None, bool]:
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
    signs_preserved = np.array_equal(np.sign(values), np.sign(observed))
    # Opposite errors on two rows can cancel even within a sign. Leave
    # matching zeros at zero and treat a miss against zero as unbounded.
    errors = np.abs(observed - expected)
    with np.errstate(divide="ignore", over="ignore"):
        np.divide(errors, np.abs(expected), out=errors, where=errors != 0)
    max_row_error = float(errors.max(initial=0.0))
    # A scalar in a damaged receipt must not hide offsetting gains and losses.
    national = series is not None and series["kind"] == "total"
    parts = {"net": slice(None)}
    if isinstance(scale, SignedScale) or (
        national and (values < 0).any() and (values > 0).any()
    ):
        parts.update(positive=values > 0, negative=values < 0)
    results = {}
    for part, keep in parts.items():
        target = _total(expected[keep], after[keep])
        actual = _total(observed[keep], after[keep])
        result = results[part] = {
            "base": _total(values[keep], before[keep]),
            "reweighted": _total(values[keep], after[keep]),
            "expected": target,
            "actual": actual,
            "relative_error": _relative_error(actual, target),
        }
        # For one sign the net is the component. For mixed signs, test each
        # separately, since the net can cancel all the way to zero.
        if national and (part != "net" or len(parts) == 1):
            expected_total = result["base"] * series["growth"]
            if not math.isfinite(expected_total):
                raise ValueError(f"Non-finite series target for {original.name}")
            result.update(
                series_expected=expected_total,
                series_relative_error=_relative_error(actual, expected_total),
            )
    return (
        results,
        max_row_error if math.isfinite(max_row_error) else None,
        signs_preserved,
    )


def check_aggregates(
    base: dict[str, pd.DataFrame],
    annual: dict[str, pd.DataFrame],
    receipt: dict | None,
    base_columns: set[str],
    settings: dict,
    tolerances: dict,
    evidence: dict,
) -> None:
    """For 2024 measure every later factored column at its unscaled value."""
    if receipt is None:
        evidence["comparison"] = (
            "Base compared with itself at factor 1 and zero share drift. "
            "This does not test the base's fit to SSA or CBO."
        )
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
    check_weights(before, after, settings, receipt, tolerances, evidence, failures)

    limit = tolerances["max_total_relative_error"]
    index_limit = tolerances.get("max_index_factor_relative_error", limit)
    for entity, table in base.items():
        projected = annual[entity]
        if entity == "person":
            table = reported_person(table)
            projected = reported_person(projected)
        carried = evidence["carried"][entity] = {}
        weighted = None
        for name in table:
            if name == "household_weight":
                continue
            source, actual = table[name], projected[name]
            if name not in factors:
                carried[name] = source.equals(actual)
                if not carried[name]:
                    failures.append(f"carried {entity}.{name} differs from base")
                continue
            if weighted is None:
                try:
                    weighted = (
                        original.resolve_weights(entity).values,
                        current.resolve_weights(entity).values,
                    )
                except ValueError as error:
                    raise ValueError(
                        f"Cannot resolve {entity} weights ({type(error).__name__})"
                    ) from None
            series = _series(receipt, name) if receipt is not None else None
            parts, max_row_error, signs_preserved = _totals(
                source, actual, *weighted, factors[name], series
            )
            column = evidence["totals"][name] = {
                "entity": entity,
                "factor": factors[name],
                "max_row_relative_error": max_row_error,
                "signs_preserved": signs_preserved,
                **parts,
            }
            if series is not None:
                column["series"] = series
                if series["kind"] == "index":
                    error = series["factor_relative_error"]
                    if error is None or error > index_limit:
                        failures.append(
                            f"{entity}.{name} index factor {factors[name]} vs "
                            f"{series['growth']} exceeds relative error limit {index_limit}"
                        )
            if not signs_preserved:
                failures.append(f"{entity}.{name} changed sign or zero support")
            if max_row_error is None or max_row_error > limit:
                failures.append(
                    f"{entity}.{name} maximum row relative error "
                    f"{max_row_error} exceeds {limit}"
                )
            for part, result in parts.items():
                error = result["relative_error"]
                if error is None or error > limit:
                    failures.append(
                        f"{entity}.{name} {part} total {result['actual']} vs "
                        f"{result['expected']} exceeds relative error limit {limit}"
                    )
                if "series_relative_error" in result:
                    error = result["series_relative_error"]
                    if error is None or error > limit:
                        failures.append(
                            f"{entity}.{name} {part} total {result['actual']} vs "
                            f"series target {result['series_expected']} exceeds "
                            f"relative error limit {limit}"
                        )
    missing = sorted(factors.keys() - evidence["totals"].keys())
    if missing:
        failures.append(f"unmeasured factors {missing}")
    if failures:
        raise ValueError(", ".join(failures))
