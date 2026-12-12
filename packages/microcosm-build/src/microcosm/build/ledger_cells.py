"""One target for each calibration cell, in any country and at any level.

A cell is one published quantity at one geography for one period: what the
quantity counts (its concept, unit, entity, aggregation and period type, its
universe, and each filter that restricts it), where (the geography level and
id) and when (the target period). The source of a fact is not part of its
cell. Two publishers of one quantity, one publisher read on two boundary
plans or at two tax years, and a row that a geography translation makes from
a state total beside a row of another source can all bind one cell.

:func:`one_target_per_ledger_cell` gives each cell one target:

- Targets of one cell that give different values refuse the compile: the
  calibration would take two levels for one quantity and could meet neither.
- Targets of one cell that give one value are one target, and it names the
  facts it stands for. A pass that divides a parent among its members needs
  each member one time, and a cell bound twice weighs one quantity twice in
  the loss. A country may pass a preference: a target that its calibration
  surfaces keep should stand for one that a surface drops. Then the smallest
  fact id chooses, so feed order never does.

A country may pass its own cell (``cell``): a key that a country reads
from a spec, such as what its materializer builds, where and when. A spec
with no such key is not read. The default is :func:`ledger_cell`.

Two spellings of one population are one cell. A filter whose value
restricts nothing (``all``, or empty; :func:`restricts_nothing`) is not part
of a cell, so a fact that states ``income_range=all`` and a fact that leaves
the dimension out are one cell. A universe of a domain alone is that domain,
whether or not the fact also carries the publisher's universe key; a
universe with constraint rows is its key. The steps of a compile before the
rule (a selection, a geography translation, a fill) must compare facts in
the same way, or one of them drops a fact that the rule would refuse:
:func:`restricting` gives each of them the dimensions that count.

Those steps read rows before a target exists, and the same rule holds for
them. A step that adds rows (a geography translation, a sum of the members
of a file) or keeps one of them (a selection) reads each source row one
time. :func:`one_row_per_cell` gives a step one row for each of its cells:
rows of one cell that give one value are copies of one row and count one
time, and rows that give different values refuse the compile
(:class:`LedgerRowConflictError`). The step says which rows are one cell.
Without it, a sum counts a copy two times, and the wrong total passes
every check that reads a published total.

The rule reads only the metadata that the shared Ledger compile writes on
each spec (``_ledger_metadata`` in :mod:`microcosm.build.ledger_targets`), so
a country declares nothing. A country runs the rule on the registry that its
compile returns, after each pass that adds, moves or drops targets, so the
rule sees what the calibration reads.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from microcosm.calibrate import TargetSpec

#: The Ledger metadata of a spec that says what its cell counts and where.
#: The universe (:func:`ledger_cell`) and each filter that restricts the
#: quantity (a key that starts with :data:`LEDGER_FILTER_PREFIX`) join them.
LEDGER_CELL_KEYS: tuple[str, ...] = (
    "ledger_measure_concept",
    "ledger_measure_unit",
    "ledger_entity_name",
    "ledger_entity_role",
    "ledger_aggregation_method",
    "ledger_period_type",
    "ledger_geography_level",
    "ledger_geography_id",
)
LEDGER_FILTER_PREFIX = "ledger_filter_"
#: The metadata key that a kept target writes: the other facts of its cell.
ALSO_GIVEN_BY_KEY = "ledger_cell_also_given_by"
#: A spec without these keys did not come from a Ledger fact, so it has no
#: cell.
_REQUIRED_KEYS = ("ledger_measure_concept", "ledger_geography_id")
#: The metadata key that names the fact of a spec. A fact that a geography
#: translation derives has a name of its own.
_FACT_KEY = "ledger_source_record_id"
#: Filter values that restrict nothing, after case and underscores.
_UNRESTRICTED_VALUES = frozenset({"", "all"})
#: Two values agree when they differ by the order of float operations only.
_VALUE_AGREEMENT_RTOL = 1e-9
#: How many conflicts a refusal names in full.
_CONFLICTS_NAMED = 5

LedgerCell = tuple[tuple[str, str], ...]


class LedgerCellConflictError(ValueError):
    """The targets of one calibration cell give different values."""


class LedgerRowConflictError(ValueError):
    """The rows of one cell that a step reads as one row give different values."""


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
    :data:`LEDGER_CELL_KEYS`, the universe, and each filter that restricts
    the quantity, as ``(name, value)`` pairs. The universe of a fact with no
    constraint rows is its domain; otherwise it is the fact's universe key,
    or its domain where it has no key. A key that the metadata does not carry
    has the value ``""``.
    """

    metadata = spec.metadata
    if any(not metadata.get(key) for key in _REQUIRED_KEYS):
        return None
    domain = metadata.get("ledger_domain", "")
    rows = metadata.get("ledger_universe_constraint_count", "") not in ("", "0")
    universe_key = metadata.get("ledger_universe_constraint_set_key", "")
    if domain and (not rows or not universe_key):
        universe = f"domain:{domain}"
    else:
        universe = universe_key
    return (
        ("entity", spec.entity),
        ("period", str(spec.period)),
        *((key, metadata.get(key, "")) for key in LEDGER_CELL_KEYS),
        ("universe", universe),
        *sorted(
            (key, value)
            for key, value in metadata.items()
            if key.startswith(LEDGER_FILTER_PREFIX) and not restricts_nothing(value)
        ),
    )


def ledger_cell_conflicts(
    specs: Iterable[TargetSpec],
    *,
    cell: Callable[[TargetSpec], LedgerCell | None] | None = None,
) -> tuple[LedgerCellConflict, ...]:
    """Each cell whose targets give different values, in cell order.

    A spec with no cell is not read. ``cell`` gives a spec's cell; the
    default is :func:`ledger_cell`.
    """

    specs = tuple(specs)
    conflicts = []
    for key, positions in sorted(_positions_by_cell(specs, cell).items()):
        cell_specs = [specs[index] for index in positions]
        if values_agree(spec.value for spec in cell_specs):
            continue
        conflicts.append(
            LedgerCellConflict(
                cell=key,
                facts=tuple(sorted({_fact(spec) for spec in cell_specs})),
                specs=tuple(sorted(spec.name for spec in cell_specs)),
            )
        )
    return tuple(conflicts)


def one_target_per_ledger_cell(
    specs: Iterable[TargetSpec],
    *,
    prefer: Callable[[TargetSpec], Any] | None = None,
    cell: Callable[[TargetSpec], LedgerCell | None] | None = None,
) -> tuple[TargetSpec, ...]:
    """The specs with one target for each cell, in their order.

    Where the targets of one cell give one value, the one of the smallest
    ``prefer`` key stays, then of the smallest fact id and spec name, and
    :data:`ALSO_GIVEN_BY_KEY` names the other facts of the cell. A spec with
    no cell stays as it is. ``cell`` gives a spec's cell; the default is
    :func:`ledger_cell`.

    Raises:
        LedgerCellConflictError: If the targets of a cell give different
            values. The message names the first conflicts and the number of
            all.
    """

    specs = tuple(specs)
    conflicts = ledger_cell_conflicts(specs, cell=cell)
    if conflicts:
        named = "; ".join(
            _describe(conflict) for conflict in conflicts[:_CONFLICTS_NAMED]
        )
        raise LedgerCellConflictError(
            f"{len(conflicts)} calibration cell(s) have targets with different "
            f"values, so the calibration would take two levels for one quantity: "
            f"{named}. Keep one source of each cell in the compile's scope."
        )
    kept: dict[int, TargetSpec] = {}
    dropped: set[int] = set()
    for positions in _positions_by_cell(specs, cell).values():
        if len(positions) < 2:
            continue
        first, *others = sorted(
            positions,
            key=lambda index: (
                prefer(specs[index]) if prefer is not None else (),
                _fact(specs[index]),
                specs[index].name,
                index,
            ),
        )
        dropped.update(others)
        also = sorted({_fact(specs[index]) for index in others} - {_fact(specs[first])})
        if also:
            kept[first] = replace(
                specs[first],
                metadata={**specs[first].metadata, ALSO_GIVEN_BY_KEY: ",".join(also)},
            )
    return tuple(
        kept.get(index, spec)
        for index, spec in enumerate(specs)
        if index not in dropped
    )


def one_row_per_cell[Row](
    rows: Iterable[Row],
    *,
    cell: Callable[[Row], Hashable],
    row_id: Callable[[Row], str],
    value: Callable[[Row], float],
    step: str,
) -> tuple[tuple[Row, tuple[Row, ...]], ...]:
    """One row for each cell of a step, each with the copies that it stands for.

    For a step that adds the rows of its input or keeps one of them, in any
    country and at any level. ``cell`` says which rows the step reads as one
    row: one quantity at one source place and period, from one source. Rows
    of one cell that give one value are copies: the one of the smallest
    ``row_id`` stays, so feed order never chooses, and the others come with
    it. The kept rows are in their input order.

    Args:
        rows: The rows that the step reads.
        cell: The cell of a row.
        row_id: The id of a row, to choose the row that stays and to name a
            row in a refusal.
        value: The value of a row.
        step: The name of the step, for the refusal.

    Raises:
        LedgerRowConflictError: If the rows of a cell give different values:
            two levels, or two parts, of one quantity, and no rule can choose
            between them or add them. The message names the first conflicts
            and the number of all.
    """

    rows = tuple(rows)
    positions: dict[Hashable, list[int]] = {}
    for index, row in enumerate(rows):
        positions.setdefault(cell(row), []).append(index)
    kept: dict[int, tuple[Row, ...]] = {}
    conflicts: list[list[tuple[str, float]]] = []
    for indexes in positions.values():
        first, *others = sorted(indexes, key=lambda index: (row_id(rows[index]), index))
        if others and not values_agree(value(rows[index]) for index in indexes):
            conflicts.append(
                [
                    (row_id(rows[index]), value(rows[index]))
                    for index in (first, *others)
                ]
            )
            continue
        kept[first] = tuple(rows[index] for index in others)
    if conflicts:
        named = "; ".join(
            ", ".join(f"{name} = {number!r}" for name, number in conflict[:3])
            for conflict in sorted(conflicts)[:_CONFLICTS_NAMED]
        )
        raise LedgerRowConflictError(
            f"{len(conflicts)} cell(s) of {step} have rows with different "
            f"values, so the step cannot read each of them as one row: {named}. "
            "Give each quantity one time at each place and period."
        )
    return tuple((rows[index], kept[index]) for index in sorted(kept))


def _positions_by_cell(
    specs: tuple[TargetSpec, ...],
    cell: Callable[[TargetSpec], LedgerCell | None] | None = None,
) -> dict[LedgerCell, list[int]]:
    key_of = ledger_cell if cell is None else cell
    by_cell: dict[LedgerCell, list[int]] = {}
    for index, spec in enumerate(specs):
        key = key_of(spec)
        if key is not None:
            by_cell.setdefault(key, []).append(index)
    return by_cell


def _fact(spec: TargetSpec) -> str:
    return spec.metadata.get(_FACT_KEY) or spec.name


def restricts_nothing(value: object) -> bool:
    """Whether a filter or dimension value restricts nothing: ``all``, or empty.

    Case and underscores do not count. A missing value restricts nothing.
    """

    if value is None:
        return True
    return str(value).strip().lower().replace("_", " ") in _UNRESTRICTED_VALUES


def restricting(values: Mapping[str, object]) -> dict[str, object]:
    """The filters or dimensions of ``values`` that restrict something.

    A fact that states ``income_range=all`` and a fact that leaves the
    dimension out count one population. Each step of a compile that compares
    two facts as one quantity (a selection, a geography translation, a fill)
    compares what this function returns, so the steps cannot disagree about
    which facts are one quantity.
    """

    return {key: value for key, value in values.items() if not restricts_nothing(value)}


def values_agree(values: Iterable[float]) -> bool:
    """Whether values differ by the order of float operations only."""

    values = tuple(values)
    return not values or math.isclose(
        min(values), max(values), rel_tol=_VALUE_AGREEMENT_RTOL
    )


def _describe(conflict: LedgerCellConflict) -> str:
    cell = dict(conflict.cell)
    if "ledger_measure_concept" not in cell:
        # A cell that a country passes: its fields that hold a value.
        fields = ", ".join(f"{key}={value}" for key, value in conflict.cell if value)
        return f"{fields}, from facts {list(conflict.facts[:3])}"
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
