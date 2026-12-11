"""The invariants of a compiled target registry, in any country.

A compile that reconciles its targets in one stage leaves a registry that
holds three invariants (review of microcosm#1791, step 5):

- **I1, the record.** Each typed target's value is its source value times
  the factors of its rescales (:mod:`microcosm.build.target_adjustments`).
  A pass that moves a value without a typed rescale breaks it.
- **I2, the levels.** Each declared block adds up to its parent
  (:class:`Block`), and a row of a column that a level above it also binds
  is tied to that level: it took a control in the reconciliation, or a
  relation that the country declares names it.
- **I3, one value.** Each quantity at one place and period has one target
  (:func:`microcosm.build.ledger_cells.ledger_cell_conflicts`, over the cell
  that the country reads, or the ledger cell).

:func:`require_target_invariants` checks the three and raises one error that
lists every violation, so a compile reports all of them at one time. A
country passes what only it knows: the cell of a target, its blocks, the
level of a target and the relations it declares. Nothing here names a
country.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass

from microcosm.build.ledger_cells import LedgerCell, ledger_cell, values_agree
from microcosm.build.target_adjustments import AdjustedTarget
from microcosm.calibrate import TargetSpec

#: Two values agree when they differ by the order of float operations only.
VALUE_RTOL = 1e-9
#: How many violations of each invariant the error names in full.
_NAMED = 5

RECORD = "I1 record"
BLOCK = "I2 block"
LEVELS = "I2 levels"
ONE_VALUE = "I3 one value"
INVARIANTS = (RECORD, BLOCK, LEVELS, ONE_VALUE)


@dataclass(frozen=True)
class Violation:
    """One break of an invariant: which, where (targets or a block) and why."""

    invariant: str
    where: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class Block:
    """A declared block: rows that add up to one parent.

    ``parent_value`` is ``None`` where the parent does not bind.
    """

    block_id: str
    parent_value: float | None
    member_sum: float
    rtol: float


class TargetInvariantError(ValueError):
    """A compiled registry breaks an invariant. ``violations`` lists each."""

    def __init__(self, message: str, violations: Sequence[Violation]) -> None:
        super().__init__(message)
        self.violations = tuple(violations)


def record_violations(specs: Iterable[TargetSpec]) -> list[Violation]:
    """I1: each typed target is its source value times its factors."""

    violations = []
    for spec in specs:
        if not isinstance(spec, AdjustedTarget):
            continue
        expected = float(spec.source_value) * spec.factor
        if not math.isclose(spec.value, expected, rel_tol=VALUE_RTOL, abs_tol=0.0):
            violations.append(
                Violation(
                    RECORD,
                    (spec.name,),
                    f"value {spec.value!r}, and its source value "
                    f"{spec.source_value!r} times its factors is {expected!r}",
                )
            )
    return violations


def block_violations(blocks: Iterable[Block]) -> list[Violation]:
    """I2: each block adds up to a parent that binds."""

    violations = []
    for block in blocks:
        if block.parent_value is None:
            violations.append(
                Violation(BLOCK, (block.block_id,), "its parent does not bind")
            )
            continue
        scale = max(abs(block.parent_value), 1.0)
        if abs(block.member_sum - block.parent_value) > block.rtol * scale:
            violations.append(
                Violation(
                    BLOCK,
                    (block.block_id,),
                    f"its rows add up to {block.member_sum!r}, its parent is "
                    f"{block.parent_value!r}",
                )
            )
    return violations


def level_violations(
    specs: Sequence[TargetSpec],
    *,
    column: Callable[[TargetSpec], Hashable | None],
    rank: Callable[[TargetSpec], int | None],
    relation: Callable[[TargetSpec, Sequence[TargetSpec]], str | None],
) -> list[Violation]:
    """I2: a row of a column that a level above it binds is tied to it.

    ``column`` gives what a target binds without its place, and ``rank`` its
    level (0 is the top; ``None`` is not read). For each row below the top
    level of its column, the nearest level above it that binds the column
    is its higher level. The row is tied to it when its control
    (:attr:`~microcosm.build.target_adjustments.AdjustedTarget.control_rescale`)
    names a row of that level, or when ``relation`` names a declared relation
    for it and the rows of that level. Any other control ties nothing by
    itself: a source record, an index, or a row of the row's own level, such
    as the parent of a partition. So such a row needs a declared relation
    (review of microcosm#2014). A row made as the sum of the rows below it
    took no control, so a level above it needs a declared relation.
    """

    by_column: dict[Hashable, dict[int, list[TargetSpec]]] = {}
    for spec in specs:
        key, level = column(spec), rank(spec)
        if key is None or level is None:
            continue
        by_column.setdefault(key, {}).setdefault(level, []).append(spec)
    violations = []
    for levels in by_column.values():
        ranks = sorted(levels)
        for position, level in enumerate(ranks[1:], start=1):
            higher = levels[ranks[position - 1]]
            higher_names = {row.name for row in higher}
            for spec in levels[level]:
                rescale = (
                    spec.control_rescale if isinstance(spec, AdjustedTarget) else None
                )
                if (
                    rescale is not None and rescale.control in higher_names
                ) or relation(spec, higher) is not None:
                    continue
                violations.append(
                    Violation(
                        LEVELS,
                        (spec.name, higher[0].name),
                        f"level {level} binds the column of level "
                        f"{ranks[position - 1]} with no control and no "
                        "declared relation"
                        if rescale is None
                        else f"level {level} binds the column of level "
                        f"{ranks[position - 1]}, its control {rescale.control!r} "
                        "is no row of that level and no relation is declared",
                    )
                )
    return violations


def one_value_violations(
    specs: Sequence[TargetSpec],
    *,
    cell: Callable[[TargetSpec], LedgerCell | None] | None = None,
) -> list[Violation]:
    """I3: each cell has one target, by the ledger cell and by ``cell``.

    The compile's rule of one target for each cell
    (:func:`~microcosm.build.ledger_cells.one_target_per_ledger_cell`) leaves
    one target where a cell gives one value and refuses two values; this
    check finds a cell with two targets, of one value or two, that a pass
    after the rule made.
    """

    violations = []
    seen: set[tuple[str, ...]] = set()
    for key_of in (ledger_cell,) if cell is None else (ledger_cell, cell):
        by_cell: dict[Hashable, list[TargetSpec]] = {}
        for spec in specs:
            key = key_of(spec)
            if key is not None:
                by_cell.setdefault(key, []).append(spec)
        for members in by_cell.values():
            names = tuple(sorted(spec.name for spec in members))
            if len(members) < 2 or names in seen:
                continue
            seen.add(names)
            values = (
                "one value"
                if values_agree(spec.value for spec in members)
                else "two values"
            )
            violations.append(
                Violation(
                    ONE_VALUE, names, f"one cell has {len(members)} targets, {values}"
                )
            )
    return violations


def require_target_invariants(
    specs: Sequence[TargetSpec],
    *,
    cell: Callable[[TargetSpec], LedgerCell | None] | None = None,
    blocks: Iterable[Block] = (),
    column: Callable[[TargetSpec], Hashable | None] | None = None,
    rank: Callable[[TargetSpec], int | None] | None = None,
    relation: Callable[[TargetSpec, Sequence[TargetSpec]], str | None] | None = None,
) -> None:
    """Refuse a registry that breaks an invariant, with one error for all.

    ``column``, ``rank`` and ``relation`` go together: without them the
    check of the levels does not run.

    Raises:
        TargetInvariantError: If a target, block or cell breaks an
            invariant. The message counts the violations of each invariant
            and names the first of each.
    """

    specs = tuple(specs)
    violations = [
        *record_violations(specs),
        *block_violations(blocks),
        *one_value_violations(specs, cell=cell),
    ]
    if column is not None and rank is not None and relation is not None:
        violations.extend(
            level_violations(specs, column=column, rank=rank, relation=relation)
        )
    if not violations:
        return
    parts = []
    for invariant in INVARIANTS:
        found = [v for v in violations if v.invariant == invariant]
        if found:
            named = "; ".join(
                f"{', '.join(v.where)}: {v.detail}" for v in found[:_NAMED]
            )
            parts.append(f"{invariant}: {len(found)} ({named})")
    raise TargetInvariantError(
        f"The compiled registry breaks {len(violations)} invariant(s). "
        + " | ".join(parts),
        violations,
    )
