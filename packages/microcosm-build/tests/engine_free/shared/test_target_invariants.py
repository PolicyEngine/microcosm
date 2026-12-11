"""The invariants of a compiled target registry, in any country.

:mod:`microcosm.build.target_invariants` reads typed targets, the blocks and
relations a country passes, and the cell it reads, so these targets name no
country: values made by typed rescales or moved without one, blocks, levels
and cells (review of microcosm#1791, step 5).
"""

from __future__ import annotations

import dataclasses

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.target_adjustments import AGING, CONTROL, Rescale, adjust
from microcosm.build.target_invariants import (
    BLOCK,
    LEVELS,
    ONE_VALUE,
    RECORD,
    Block,
    TargetInvariantError,
    block_violations,
    level_violations,
    one_value_violations,
    record_violations,
    require_target_invariants,
)
from microcosm.calibrate import TargetSpec


def _target(name: str, value: float, **metadata: str) -> TargetSpec:
    return TargetSpec(
        name=name,
        entity="household",
        value=value,
        measure=name,
        period=2024,
        source="A publisher",
        metadata=dict(metadata),
    )


_FACTOR = st.floats(0.25, 4.0, allow_nan=False)


@settings(max_examples=200, deadline=None)
@given(
    value=st.floats(1.0, 1e9, allow_nan=False),
    factors=st.lists(_FACTOR, max_size=2),
    moved=st.sampled_from((1.0, 1.0 + 1e-6, 2.0)),
)
# A pass that rescaled a row and then moved its value with no rescale.
@example(value=100.0, factors=[1.02], moved=2.0)
def test_a_value_is_its_source_value_times_its_factors(value, factors, moved) -> None:
    """I1 holds for a target that only typed rescales moved, and breaks when
    a pass moves the value by any other means."""

    target = _target("row", value)
    kinds = (CONTROL, AGING)
    for index, factor in enumerate(factors):
        target = adjust(
            target, Rescale(f"rule{index}", factor, "control", kind=kinds[index])
        )
    target = dataclasses.replace(target, value=target.value * moved)
    violations = record_violations([target])
    # A target that no rescale moved is plain: it has no record to check.
    assert bool(violations) == (bool(factors) and moved != 1.0)
    assert all(violation.invariant == RECORD for violation in violations)


def test_a_plain_target_has_no_record_to_check() -> None:
    assert record_violations([_target("plain", 5.0)]) == []


@pytest.mark.parametrize(
    ("block", "broken"),
    [
        (Block("adds up", 10.0, 10.0 + 1e-12, 1e-9), False),
        (Block("off", 10.0, 10.5, 1e-9), True),
        (Block("within its tolerance", 10.0, 10.5, 0.1), False),
        (Block("no parent", None, 10.0, 1e-9), True),
    ],
)
def test_a_block_adds_up_to_a_parent_that_binds(block, broken) -> None:
    violations = block_violations([block])
    assert bool(violations) == broken
    assert all(violation.invariant == BLOCK for violation in violations)


#: A row of the levels check: its column, its level and how it is tied
#: (``None``, ``"control"``, ``"aged"`` or ``"declared"``).
_ROWS = st.lists(
    st.tuples(
        st.integers(0, 1),
        st.integers(0, 2),
        st.sampled_from((None, "control", "top", "stray", "aged", "declared")),
    ),
    max_size=8,
)


def _rows(rows) -> list[TargetSpec]:
    """The targets of the rows. A row tied by a control took a control
    rescale whose control is a row of the nearest level above it that binds
    its column (where there is one); a top row's control is a row of the top
    level of its column. A stray row took a control that names no row: an
    index of no level. An aged row took an aging rescale only, which ties it
    to no level."""

    def parent(column: int, level: int, *, top: bool = False) -> str:
        above = [
            (other_level, f"row{index}")
            for index, (other_column, other_level, _tie) in enumerate(rows)
            if other_column == column and other_level < level
        ]
        if not above:
            return "a_parent"
        pick = (min if top else max)(other_level for other_level, _name in above)
        return next(name for other_level, name in above if other_level == pick)

    specs: list[TargetSpec] = []
    for index, (column, level, tie) in enumerate(rows):
        spec = _target(
            f"row{index}", 1.0, column=str(column), level=str(level), tie=str(tie)
        )
        if tie in ("control", "top"):
            control = parent(column, level, top=tie == "top")
            spec = adjust(spec, Rescale("a_bridge", 2.0, control))
        elif tie == "stray":
            spec = adjust(spec, Rescale("a_bridge", 7.0, "some_index"))
        elif tie == "aged":
            spec = adjust(spec, Rescale("an_index", 1.1, "a_series", kind=AGING))
        specs.append(spec)
    return specs


@settings(max_examples=300, deadline=None)
@given(rows=_ROWS)
# One column at two levels, with no tie: one violation.
@example(rows=[(0, 0, None), (0, 1, None)])
# The lower row took a control that names the row above, or a relation is
# declared: none.
@example(rows=[(0, 0, None), (0, 1, "control")])
@example(rows=[(0, 0, None), (0, 1, "declared")])
# A control that names no row of the level above ties nothing: the county
# row rescaled by 7 against `some_index` of the review of microcosm#2014.
@example(rows=[(0, 0, None), (0, 1, "stray")])
# A control that names a row two levels up skips the level between.
@example(rows=[(0, 0, None), (0, 1, "control"), (0, 2, "top")])
# Aging ties a row to no level.
@example(rows=[(0, 0, None), (0, 1, "aged")])
# A row is read against the nearest level above it that binds its column.
@example(rows=[(0, 0, None), (0, 1, "control"), (0, 2, None)])
def test_a_column_at_two_levels_is_tied_across_them(rows) -> None:
    """I2: a row below the top level of its column is tied to the nearest
    level above it that binds the column: its control is a row of that
    level, or the country declares a relation for it."""

    specs = _rows(rows)

    def relation(spec, higher):
        return "declared" if spec.metadata["tie"] == "declared" else None

    violations = level_violations(
        specs,
        column=lambda spec: spec.metadata["column"],
        rank=lambda spec: int(spec.metadata["level"]),
        relation=relation,
    )
    levels_of: dict[str, set[int]] = {}
    for spec in specs:
        levels_of.setdefault(spec.metadata["column"], set()).add(
            int(spec.metadata["level"])
        )

    def nearest_is_top(spec) -> bool:
        level = int(spec.metadata["level"])
        above = [other for other in levels_of[spec.metadata["column"]] if other < level]
        return max(above) == min(above)

    expected = {
        spec.name
        for spec in specs
        if min(levels_of[spec.metadata["column"]]) < int(spec.metadata["level"])
        and spec.metadata["tie"] not in ("control", "declared")
        and not (spec.metadata["tie"] == "top" and nearest_is_top(spec))
    }
    assert {violation.where[0] for violation in violations} == expected
    assert all(violation.invariant == LEVELS for violation in violations)


def test_a_cell_has_one_target() -> None:
    """I3: two targets of one cell break it, of one value or two; the ledger
    cell is read too, so a country that passes no cell is checked by it."""

    one, two = _target("one", 1.0, cell="a"), _target("two", 1.0, cell="a")
    other = _target("three", 2.0, cell="b")
    violations = one_value_violations(
        [one, two, other], cell=lambda spec: (("cell", spec.metadata["cell"]),)
    )
    assert [(v.invariant, v.where) for v in violations] == [(ONE_VALUE, ("one", "two"))]
    assert one_value_violations([one, two]) == []


def test_one_error_counts_each_invariant() -> None:
    """The check reports every violation at one time, counted by invariant."""

    moved = dataclasses.replace(
        adjust(_target("moved", 1.0, cell="a"), Rescale("rule", 2.0, "control")),
        value=5.0,
    )
    with pytest.raises(TargetInvariantError) as raised:
        require_target_invariants(
            [moved, _target("again", 5.0, cell="a")],
            cell=lambda spec: (("cell", spec.metadata["cell"]),),
            blocks=[Block("a block", None, 1.0, 1e-9)],
        )
    message = str(raised.value)
    assert "3 invariant(s)" in message
    for invariant in (RECORD, BLOCK, ONE_VALUE):
        assert f"{invariant}: 1 (" in message
    assert {v.invariant for v in raised.value.violations} == {RECORD, BLOCK, ONE_VALUE}
