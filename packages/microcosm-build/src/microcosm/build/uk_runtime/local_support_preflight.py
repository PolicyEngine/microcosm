"""The early support check of a bound UK spine (microcosm#1815).

The dense build refuses a nonzero local target that no household of the pool
supports, but only at its problem node, after the target surface is compiled
and the engine has computed the metrics, hours into the build
(``local_rowwise``'s "zero household support" refusal). For some cells the
answer is a plain fact of the spine's stored household table, which the
build holds as soon as it binds the spine: how many households of a local
authority sit in a council tax band or a tenure, and whether an area holds a
household at all. This module counts that support before any engine work.

It reads:

- the active local cells: the committed membership of the local target
  references (``ledger_targets.load_uk_local_target_reference_membership``),
  whose candidates say which cells are active and what value each resolves
  to. A signed-deferred cell is not active, so the check does not read it,
  as the problem node's check does not;
- the bindings: the packaged contract's local declarations
  (``local_targets.load_uk_population_contract``). A cell is checked only
  where its metric counts households (``household_count``) under no filter,
  or under filters that test the stored columns of
  :data:`UK_STORED_SUPPORT_COLUMNS` for equality or membership. Every other
  metric needs the engine and is left to the problem node;
- the household table: each cell's area column
  (:data:`UK_SUPPORT_AREA_COLUMNS`) and the stored columns above.

It changes no deferral and no membership file, and it reads no weight: a
household of zero weight still gives the problem a nonzero entry.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "UK_STORED_SUPPORT_COLUMNS",
    "UK_SUPPORT_AREA_COLUMNS",
    "UKPlainFactCell",
    "require_uk_spine_supports_plain_fact_cells",
    "uk_build_plain_fact_scope",
    "uk_plain_fact_cells",
    "uk_unsupported_plain_fact_cells",
]

#: The stored household columns a binding's filters may test for a cell's
#: support to be a plain fact of the spine: the engine returns both as the
#: spine stores them.
UK_STORED_SUPPORT_COLUMNS = ("council_tax_band", "tenure_type")
#: The household column that names a cell's area, by the local line's grain,
#: as the dense problem assigns households to areas (``full_problem``).
UK_SUPPORT_AREA_COLUMNS: Mapping[str, str] = {
    "la": "local_authority_code",
    "constituency": "constituency_code",
}
#: The ledger's geography level of each grain the check reads.
_LEVEL_BY_GRAIN: Mapping[str, str] = {
    "la": "local_authority",
    "constituency": "constituency",
}
_COUNT_VARIABLE = "household_count"
_ACTIVE = "active"


@dataclass(frozen=True)
class UKPlainFactCell:
    """One active local cell whose support the stored household table gives.

    ``filters`` holds, for each stored column the binding tests, the values
    it accepts; a cell without a filter counts every household of its area.
    """

    name: str
    metric: str
    grain: str
    area_code: str
    filters: tuple[tuple[str, tuple[str, ...]], ...]


def _stored_filters(
    binding: Mapping[str, Any],
) -> tuple[tuple[str, tuple[str, ...]], ...] | None:
    """The binding's filters as accepted values of stored columns, or ``None``
    where one of them tests anything else."""

    filters: list[tuple[str, tuple[str, ...]]] = []
    for predicate in binding.get("filters") or ():
        if not isinstance(predicate, Mapping):
            return None
        variable = predicate.get("variable")
        if variable not in UK_STORED_SUPPORT_COLUMNS:
            return None
        if set(predicate) == {"variable", "equals"}:
            accepted: tuple[object, ...] = (predicate["equals"],)
        elif set(predicate) == {"variable", "in"}:
            accepted = tuple(predicate["in"])
        else:
            return None
        if not accepted or not all(isinstance(value, str) for value in accepted):
            return None
        filters.append((str(variable), tuple(str(value) for value in accepted)))
    return tuple(filters)


def uk_plain_fact_cells(
    *,
    membership: Mapping[str, Any] | None = None,
    contract: Mapping[str, Any] | None = None,
    grains: Iterable[str] | None = None,
    metrics: Iterable[str] | None = None,
) -> tuple[UKPlainFactCell, ...]:
    """The active local cells with a nonzero target that the stored household
    table can support or fail to support, in the contract's order.

    ``membership`` and ``contract`` are the committed ones unless given.
    ``grains`` narrows the cells to those grains of
    :data:`UK_SUPPORT_AREA_COLUMNS`, every such grain by default, and
    ``metrics`` to those metric names, every metric by default: a build that
    calibrates to some levels or families checks only their cells. Refused:
    a grain the check does not read.
    """

    if membership is None:
        from .ledger_targets import load_uk_local_target_reference_membership

        membership = load_uk_local_target_reference_membership()
    if contract is None:
        from .local_targets import load_uk_population_contract

        contract = load_uk_population_contract()
    wanted = tuple(UK_SUPPORT_AREA_COLUMNS) if grains is None else tuple(grains)
    named = None if metrics is None else frozenset(str(name) for name in metrics)
    unknown = sorted(set(wanted) - set(UK_SUPPORT_AREA_COLUMNS))
    if unknown:
        raise ValueError(
            f"The early support check reads the grains "
            f"{list(UK_SUPPORT_AREA_COLUMNS)}, not {unknown}."
        )
    entries = membership.get("targets")
    if not isinstance(entries, Mapping):
        raise ValueError(
            "The local target membership names no targets, so the early support "
            "check has no cell to read."
        )
    cells: list[UKPlainFactCell] = []
    for target in contract["targets"]:
        binding = target["bindings"]["policyengine"]
        if binding.get("value_variable") != _COUNT_VARIABLE:
            continue
        if binding.get("map_to", "household") != "household":
            continue
        if named is not None and str(binding["metric_name"]) not in named:
            continue
        filters = _stored_filters(binding)
        if filters is None:
            continue
        entry = entries.get(str(target["target_id"]))
        if not isinstance(entry, Mapping):
            continue
        levels = entry.get("geography_levels") or {}
        for grain in wanted:
            block = levels.get(_LEVEL_BY_GRAIN[grain])
            if not isinstance(block, Mapping):
                continue
            for candidate in block.get("candidates") or ():
                if candidate.get("status") != _ACTIVE:
                    continue
                if float(candidate["resolved_value"]) == 0.0:
                    continue
                cells.append(
                    UKPlainFactCell(
                        name=str(candidate["name"]),
                        metric=str(binding["metric_name"]),
                        grain=grain,
                        area_code=str(candidate["geography_id"]),
                        filters=filters,
                    )
                )
    return tuple(cells)


def uk_unsupported_plain_fact_cells(
    household: pd.DataFrame, cells: Sequence[UKPlainFactCell]
) -> tuple[UKPlainFactCell, ...]:
    """The cells of ``cells`` that no row of ``household`` supports.

    A row supports a cell where its area column holds the cell's area and
    each filtered column holds one of the accepted values. Refused, by name:
    a household table without a column the cells read.
    """

    needed = sorted(
        {UK_SUPPORT_AREA_COLUMNS[cell.grain] for cell in cells}
        | {column for cell in cells for column, _ in cell.filters}
    )
    missing = [column for column in needed if column not in household.columns]
    if missing:
        raise ValueError(
            f"The early support check reads household {missing}, which the bound "
            "spine's stages write; the household table lacks them."
        )
    # A missing area, band or tenure reads None, which no cell names or
    # accepts, so the row supports nothing through that column.
    texts = {
        column: household[column].astype("string").to_numpy(dtype=object, na_value=None)
        for column in needed
    }
    supported: dict[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], set[str]] = {}
    unsupported: list[UKPlainFactCell] = []
    for cell in cells:
        key = (cell.grain, cell.filters)
        if key not in supported:
            passing = np.ones(len(household), dtype=bool)
            for column, accepted in cell.filters:
                passing &= np.isin(texts[column], list(accepted))
            areas = texts[UK_SUPPORT_AREA_COLUMNS[cell.grain]][passing]
            supported[key] = {area for area in areas.tolist() if isinstance(area, str)}
        if cell.area_code not in supported[key]:
            unsupported.append(cell)
    return tuple(unsupported)


def require_uk_spine_supports_plain_fact_cells(
    household: pd.DataFrame,
    *,
    grains: Iterable[str] | None = None,
    metrics: Iterable[str] | None = None,
    membership: Mapping[str, Any] | None = None,
    contract: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Refuse a bound spine that leaves an active plain-fact cell without a
    supporting household; return what was checked.

    The refusal is the problem node's own
    (``local_rowwise``: "target row(s) have a nonzero target but zero
    household support"), with its examples and its breakdown by metric and
    by grain, raised here before any engine work. It names areas and metrics
    in a local failure message, as that refusal does.
    """

    cells = uk_plain_fact_cells(
        membership=membership, contract=contract, grains=grains, metrics=metrics
    )
    unsupported = uk_unsupported_plain_fact_cells(household, cells)
    if unsupported:
        examples = [f"{cell.area_code}/{cell.metric}" for cell in unsupported[:5]]
        by_metric: dict[str, int] = {}
        by_grain: dict[str, int] = {}
        for cell in unsupported:
            by_metric[cell.metric] = by_metric.get(cell.metric, 0) + 1
            by_grain[cell.grain] = by_grain.get(cell.grain, 0) + 1
        raise ValueError(
            f"{len(unsupported)} target row(s) have a nonzero target but zero "
            f"household support: {examples}; by metric "
            f"{dict(sorted(by_metric.items()))}; by grain "
            f"{dict(sorted(by_grain.items()))}. Add support (clones, assignment) "
            "or fix the target surface. This is the early check on the bound "
            f"spine's stored columns {list(UK_STORED_SUPPORT_COLUMNS)} and area "
            "columns, before any engine work: the dense problem refuses the same "
            "rows after the measures (microcosm#1815)."
        )
    return {
        "cells_checked": len(cells),
        "metrics": sorted({cell.metric for cell in cells}),
        "grains": sorted({cell.grain for cell in cells}),
        "stored_columns": list(UK_STORED_SUPPORT_COLUMNS),
    }


def uk_build_plain_fact_scope(
    geography_levels: Sequence[str] | None, *, households_only: bool
) -> tuple[tuple[str, ...], tuple[str, ...] | None]:
    """The grains and metrics of a build's local targets that the check reads.

    ``geography_levels`` is the build's ``--target-geographies`` (``None``
    for every level) and ``households_only`` its ``--households-only``,
    which calibrates the local line to the Census household counts by
    constituency alone. Returns the grains, which may be none, and the
    metric names, ``None`` for every metric.
    """

    grains = tuple(
        grain
        for grain in UK_SUPPORT_AREA_COLUMNS
        if geography_levels is None or grain in geography_levels
    )
    if households_only:
        return tuple(grain for grain in grains if grain == "constituency"), (
            "households",
        )
    return grains, None
