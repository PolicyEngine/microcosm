"""Compare aggregate targets before and after one US fiscal export."""

import json
import logging
import math
from collections.abc import Iterable

_LOGGER = logging.getLogger("microcosm.us.export_audit")


def compare_export_targets(
    fitted: Iterable[tuple[str, float]],
    reopened: Iterable[tuple[str, str, float]],
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> list[dict[str, object]]:
    """Match diagnostics to reopened totals by row name, independent of order.

    The relative difference has no denominator at a zero fit. Report null
    there and require equality for the shadow verdict.
    """
    estimates = {}
    for name, estimate in fitted:
        if not name or name in estimates:
            raise ValueError("Missing or duplicate fitted target name")
        estimates[name] = float(estimate)

    totals = {}
    for name, entity, total in reopened:
        if not name or name in totals:
            raise ValueError("Missing or duplicate reopened target name")
        totals[name] = (entity, float(total))

    if not estimates or estimates.keys() != totals.keys():
        raise ValueError("Missing fitted or reopened target")

    records = []
    for name in sorted(estimates):
        expected = estimates[name]
        entity, observed = totals[name]
        if not math.isfinite(expected) or not math.isfinite(observed):
            raise ValueError(f"Nonfinite export comparison for {name}")
        difference = abs(observed - expected)
        bound = abs(expected) * relative_tolerance
        records.append(
            {
                "name": name,
                "entity": entity,
                "fitted": expected,
                "reopened": observed,
                "absolute_difference": difference,
                "relative_difference": difference / abs(expected) if expected else None,
                "audit_passed": difference <= max(bound, absolute_tolerance),
                "shadow_passed": difference <= bound if expected else observed == 0,
                "collapse": expected < 0 <= observed or expected > 0 >= observed,
            }
        )
    return records


def log_export_audit(
    targets, exported_values, diagnostics, relative_tolerance, absolute_tolerance
) -> None:
    """Log the audited subset. Missing fits still fail the writer's own gate."""
    reopened = {}
    for target, value in zip(targets, exported_values, strict=True):
        name = target.row_name
        if not name or name in reopened:
            raise ValueError("Missing or duplicate reopened target name")
        if not math.isfinite(value):
            raise ValueError("Nonfinite reopened target")
        reopened[name] = (target.entity, float(value))

    # A sample or materialization filter can leave diagnostics outside
    # the audit. Ignore those, but never silently collapse duplicate rows.
    fitted = [
        (row.name, row.final_estimate) for row in diagnostics if row.name in reopened
    ]
    matched = {name for name, _ in fitted}
    records = []
    if matched:
        records = compare_export_targets(
            fitted,
            ((name, *reopened[name]) for name in matched),
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
    for name in sorted(reopened.keys() - matched):
        entity, observed = reopened[name]
        records.append(
            {
                "name": name,
                "entity": entity,
                "fitted": None,
                "reopened": observed,
                "absolute_difference": None,
                "relative_difference": None,
                "audit_passed": False,
                "shadow_passed": None,
                "collapse": None,
            }
        )
    for record in records:
        _LOGGER.info(json.dumps(record, allow_nan=False))
