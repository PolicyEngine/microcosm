"""One value for each calibration cell, in any country and at any level.

A cell is one published quantity at one geography for one period: what the
quantity counts (its concept, unit, entity, aggregation and period type, and
each filter and universe constraint of its fact), where (the geography level
and id) and when (the target period). The source of a fact is not part of
its cell. When the targets of one cell give different values, the
calibration takes two levels for one quantity and can meet neither. Two
publishers of one quantity, one publisher read on two boundary plans or at
two tax years, and a row that a geography translation makes from a state
total beside a row of another source all end that way.

Targets of one cell that give one value are not refused: they state one
level. How many times a cell enters the loss is a rule of the loss
(microcosm#1729), as statement 9 of the US nesting rule says.

The rule reads only the metadata that the shared Ledger compile writes on
each spec (``_ledger_metadata`` in :mod:`microcosm.build.ledger_targets`), so
a country declares nothing. A country runs
:func:`require_one_value_per_ledger_cell` on the registry that its compile
returns, after each pass that adds, moves or drops targets, so the check sees
what the calibration reads.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from microcosm.calibrate import TargetSpec

#: The Ledger metadata of a spec that says what its cell counts and where.
#: Each key that starts with :data:`LEDGER_FILTER_PREFIX` (the fact's
#: dimensions and the numeric edges of its universe constraints) joins them.
LEDGER_CELL_KEYS: tuple[str, ...] = (
    "ledger_measure_concept",
    "ledger_measure_unit",
    "ledger_entity_name",
    "ledger_entity_role",
    "ledger_aggregation_method",
    "ledger_period_type",
    "ledger_universe_constraint_set_key",
    "ledger_geography_level",
    "ledger_geography_id",
)
LEDGER_FILTER_PREFIX = "ledger_filter_"
#: A spec without these keys did not come from a Ledger fact, so it has no
#: cell.
_REQUIRED_KEYS = ("ledger_measure_concept", "ledger_geography_id")
#: The metadata key that names the fact of a spec. A fact that a geography
#: translation derives has a name of its own.
_FACT_KEY = "ledger_source_record_id"
#: Two values agree when they differ by the order of float operations only.
_VALUE_AGREEMENT_RTOL = 1e-9
#: How many conflicts a refusal names in full.
_CONFLICTS_NAMED = 5

LedgerCell = tuple[tuple[str, str], ...]


class LedgerCellConflictError(ValueError):
    """The targets of one calibration cell give different values."""


@dataclass(frozen=True)
class LedgerCellConflict:
    """One cell whose targets give different values.

    ``facts`` names the fact of each of its specs one time, and ``specs``
    names its specs.
    """

    cell: LedgerCell
    facts: tuple[str, ...]
    specs: tuple[str, ...]


def ledger_cell(spec: TargetSpec) -> LedgerCell | None:
    """The cell that a spec binds, or ``None`` for a spec of no Ledger fact.

    The cell is the spec's entity and period, the values of
    :data:`LEDGER_CELL_KEYS`, and each ``ledger_filter_*`` key, as
    ``(name, value)`` pairs. A key that the metadata does not carry has the
    value ``""``.
    """

    metadata = spec.metadata
    if any(not metadata.get(key) for key in _REQUIRED_KEYS):
        return None
    return (
        ("entity", spec.entity),
        ("period", str(spec.period)),
        *((key, metadata.get(key, "")) for key in LEDGER_CELL_KEYS),
        *sorted(
            (key, value)
            for key, value in metadata.items()
            if key.startswith(LEDGER_FILTER_PREFIX)
        ),
    )


def ledger_cell_conflicts(
    specs: Iterable[TargetSpec],
) -> tuple[LedgerCellConflict, ...]:
    """Each cell whose targets give different values, in cell order.

    A spec with no cell is not read.
    """

    by_cell: dict[LedgerCell, list[TargetSpec]] = {}
    for spec in specs:
        cell = ledger_cell(spec)
        if cell is not None:
            by_cell.setdefault(cell, []).append(spec)
    conflicts = []
    for cell, cell_specs in sorted(by_cell.items()):
        values = [spec.value for spec in cell_specs]
        if math.isclose(min(values), max(values), rel_tol=_VALUE_AGREEMENT_RTOL):
            continue
        conflicts.append(
            LedgerCellConflict(
                cell=cell,
                facts=tuple(
                    sorted(
                        {
                            spec.metadata.get(_FACT_KEY) or spec.name
                            for spec in cell_specs
                        }
                    )
                ),
                specs=tuple(sorted(spec.name for spec in cell_specs)),
            )
        )
    return tuple(conflicts)


def require_one_value_per_ledger_cell(specs: Iterable[TargetSpec]) -> None:
    """Refuse specs in which the targets of one cell give different values.

    Raises:
        LedgerCellConflictError: If a cell has targets of different values.
            The message names the first conflicts and the number of all.
    """

    conflicts = ledger_cell_conflicts(specs)
    if not conflicts:
        return
    named = "; ".join(_describe(conflict) for conflict in conflicts[:_CONFLICTS_NAMED])
    raise LedgerCellConflictError(
        f"{len(conflicts)} calibration cell(s) have targets with different "
        f"values, so the calibration would take two levels for one quantity: "
        f"{named}. Keep one source of each cell in the compile's scope."
    )


def _describe(conflict: LedgerCellConflict) -> str:
    cell = dict(conflict.cell)
    filters = ", ".join(
        f"{key.removeprefix(LEDGER_FILTER_PREFIX)}={value}"
        for key, value in conflict.cell
        if key.startswith(LEDGER_FILTER_PREFIX)
    )
    return (
        f"{cell['ledger_measure_concept']} ({filters or 'no filter'}) at "
        f"{cell['ledger_geography_level']} {cell['ledger_geography_id']}, "
        f"period {cell['period']}, from facts {list(conflict.facts[:3])}"
    )
