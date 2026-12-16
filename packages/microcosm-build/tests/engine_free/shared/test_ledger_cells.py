"""One target for each calibration cell, in any country and at any level.

The rule of :mod:`microcosm.build.ledger_cells` reads only the metadata of
the shared Ledger compile, so these specs name no country: three levels,
three places at each, three quantities, a filter, two universes written
three ways, three sources and two values.
"""

from __future__ import annotations

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.ledger_cells import (
    ALSO_GIVEN_BY_KEY,
    LedgerCellConflictError,
    LedgerRowConflictError,
    ledger_cell,
    ledger_cell_conflicts,
    one_row_per_cell,
    one_target_per_ledger_cell,
    restricting,
    restricts_nothing,
    values_agree,
)
from microcosm.calibrate import TargetSpec

#: A target: level, place, quantity, filter value (``None`` leaves the
#: filter out), universe, how the universe is written, period, source and
#: value.
_Binding = tuple[int, int, int, str | None, int, str, int, int, float]


def _spec(binding: _Binding, *, noise: int = 0) -> TargetSpec:
    """A Ledger spec of a binding: its source's fact of the cell.

    The universe is written as the publisher's universe key and its domain
    (``"both"``), the domain alone, or the key alone. ``noise`` changes what
    a cell must not depend on: the label, the record set and the fact's own
    period.
    """

    level, place, quantity, band, universe, written, period, source, value = binding
    fact = (
        f"source{source}.level{level}.place{place}.q{quantity}.{band}."
        f"u{universe}.{written}.{period}"
    )
    metadata = {
        "ledger_source_record_id": fact,
        "ledger_layout_record_set_id": f"source{source}.table{noise}",
        "ledger_fact_label": f"Label {noise}",
        "ledger_fact_period": str(period - 1 - noise % 2),
        "ledger_measure_concept": f"quantity{quantity}",
        "ledger_measure_unit": "count",
        "ledger_entity_name": "household",
        "ledger_aggregation_method": "sum",
        "ledger_period_type": "calendar_year",
        "ledger_geography_level": f"level{level}",
        "ledger_geography_id": f"L{level}-P{place}",
    }
    if band is not None:
        metadata["ledger_filter_band"] = band
    if written in ("both", "key"):
        metadata["ledger_universe_constraint_set_key"] = f"universe-key-{universe}"
    if written in ("both", "domain"):
        metadata["ledger_domain"] = f"universe-domain-{universe}"
    return TargetSpec(
        name=f"{fact}#{value}",
        entity="household",
        value=value,
        measure=f"{fact}#{value}",
        period=period,
        source=f"Publisher {source}",
        family=f"family{source}",
        metadata=metadata,
    )


def _cell_of(binding: _Binding) -> tuple:
    """The cell of a binding.

    A band of ``all`` (any case) and no band are one cell. A universe written
    with its domain is the domain, so the key and the domain together, and
    the domain alone, are one universe; the key alone is the key.
    """

    level, place, quantity, band, universe, written, period, _source, _value = binding
    band = None if band is not None and band.lower() == "all" else band
    universe_by = "key" if written == "key" else "domain"
    return (level, place, quantity, band, (universe_by, universe), period)


_bindings = st.lists(
    st.tuples(
        st.integers(0, 2),
        st.integers(0, 2),
        st.integers(0, 2),
        st.sampled_from((None, "all", "All", "low", "high")),
        st.integers(0, 1),
        st.sampled_from(("both", "domain", "key")),
        st.sampled_from((2024, 2025)),
        st.integers(0, 2),
        st.sampled_from((1.0, 2.0)),
    ),
    max_size=12,
    unique=True,
)


@settings(max_examples=200, deadline=None)
@given(
    bindings=_bindings,
    dropped=st.frozensets(st.integers(0, 2), max_size=2),
    noise=st.integers(0, 3),
    others=st.integers(0, 2),
)
# Two sources give one cell two values: one conflict.
@example(
    bindings=[
        (1, 0, 0, "low", 0, "both", 2024, 0, 1.0),
        (1, 0, 0, "low", 0, "both", 2024, 1, 2.0),
    ],
    dropped=frozenset(),
    noise=0,
    others=0,
)
# Two sources give one cell one value, as two tables of one national total
# do: one target stays, the one of the smaller fact id.
@example(
    bindings=[
        (0, 0, 0, None, 0, "both", 2024, 1, 1.0),
        (0, 0, 0, None, 0, "both", 2024, 0, 1.0),
    ],
    dropped=frozenset(),
    noise=0,
    others=0,
)
# The same two, where a surface drops the source of the smaller fact id: the
# other stays (review of microcosm#1791).
@example(
    bindings=[
        (0, 0, 0, None, 0, "both", 2024, 1, 1.0),
        (0, 0, 0, None, 0, "both", 2024, 0, 1.0),
    ],
    dropped=frozenset({0}),
    noise=0,
    others=0,
)
# A filter of "all" and no filter are one cell (review of microcosm#1791).
@example(
    bindings=[
        (1, 0, 0, "All", 0, "both", 2024, 0, 1.0),
        (1, 0, 0, None, 0, "both", 2024, 1, 2.0),
    ],
    dropped=frozenset(),
    noise=0,
    others=0,
)
# One universe written with its key and without it is one cell; two
# universes written by their domains are two (reviews of microcosm#1791).
@example(
    bindings=[
        (0, 0, 0, None, 0, "both", 2024, 0, 1.0),
        (0, 0, 0, None, 0, "domain", 2024, 1, 2.0),
        (0, 1, 0, None, 0, "domain", 2024, 0, 1.0),
        (0, 1, 0, None, 1, "domain", 2024, 1, 2.0),
    ],
    dropped=frozenset(),
    noise=0,
    others=0,
)
# One quantity at two levels, places, filters and periods: five cells.
@example(
    bindings=[
        (0, 0, 0, "low", 0, "key", 2024, 0, 1.0),
        (1, 0, 0, "low", 0, "key", 2024, 1, 2.0),
        (1, 1, 0, "low", 0, "key", 2024, 1, 1.0),
        (1, 1, 0, "high", 0, "key", 2024, 2, 2.0),
        (1, 1, 0, "high", 0, "key", 2025, 0, 1.0),
    ],
    dropped=frozenset(),
    noise=1,
    others=2,
)
def test_each_cell_keeps_one_target_of_one_value(
    bindings, dropped, noise, others
) -> None:
    """A cell is one quantity, restricted by its filters, in one universe, at
    one place, level and period, whatever its source. Targets of one cell
    with two values refuse. Targets of one cell with one value are one
    target: the one that the preference ranks first (here, a source outside
    ``dropped``), then the one of the smallest fact id; it names the other
    facts. The label, record set and fact period of a spec do not change its
    cell, and specs of no Ledger fact stay as they are."""

    specs = [
        *(
            _spec(binding, noise=noise + index)
            for index, binding in enumerate(bindings)
        ),
        # Specs of no Ledger fact have no cell.
        *(
            TargetSpec(
                name=f"other{index}",
                entity="household",
                value=float(index),
                measure="other",
                source="A declared constant",
            )
            for index in range(others)
        ),
    ]

    def prefer(spec: TargetSpec) -> bool:
        return spec.family in {f"family{source}" for source in dropped}

    by_cell: dict[tuple, list[TargetSpec]] = {}
    for binding, spec in zip(bindings, specs, strict=False):
        by_cell.setdefault(_cell_of(binding), []).append(spec)
    conflicting = {
        cell
        for cell, cell_specs in by_cell.items()
        if len({spec.value for spec in cell_specs}) > 1
    }

    assert len(ledger_cell_conflicts(specs)) == len(conflicting)
    assert all(ledger_cell(spec) is None for spec in specs[len(bindings) :])
    if conflicting:
        with pytest.raises(
            LedgerCellConflictError, match=f"^{len(conflicting)} calibration cell"
        ):
            one_target_per_ledger_cell(specs, prefer=prefer)
        return

    kept = {
        spec.name: spec for spec in one_target_per_ledger_cell(specs, prefer=prefer)
    }
    expected: dict[str, str | None] = {
        spec.name: None for spec in specs[len(bindings) :]
    }
    for cell_specs in by_cell.values():
        first, *rest = sorted(
            cell_specs,
            key=lambda s: (prefer(s), s.metadata["ledger_source_record_id"], s.name),
        )
        facts = sorted(
            {s.metadata["ledger_source_record_id"] for s in rest}
            - {first.metadata["ledger_source_record_id"]}
        )
        expected[first.name] = ",".join(facts) or None
    assert set(kept) == set(expected)
    for name, also in expected.items():
        assert kept[name].metadata.get(ALSO_GIVEN_BY_KEY) == also, name


#: A row that a step reads: its cell, its id and its value.
_Row = tuple[int, str, float]


@settings(max_examples=200, deadline=None)
@given(
    rows=st.lists(
        st.tuples(
            st.integers(0, 3),
            st.integers(0, 5).map("row{}".format),
            st.sampled_from((2.0, 2.0, 2.0, 5.0)),
        ),
        max_size=10,
    ),
    data=st.data(),
)
# A copy under a smaller id, later in the feed: the smaller id stays.
@example(rows=[(0, "row1", 2.0), (0, "row0", 2.0)], data=None)
# Two values of one cell.
@example(rows=[(0, "row0", 2.0), (1, "row1", 2.0), (0, "row2", 5.0)], data=None)
# Values that differ by the order of float operations only are one value.
@example(rows=[(0, "row0", 0.1 + 0.2), (0, "row1", 0.3)], data=None)
def test_each_cell_of_a_step_keeps_one_row_of_one_value(rows, data) -> None:
    """Property: the rows that a step reads, at four cells, under ids that can
    repeat, with one of two values, in any order. The rows of a cell that give
    one value are one row, the one of the smallest id, and the other rows of
    the cell come with it, so a sum of the kept rows counts each cell one
    time. The rows of a cell that give two values refuse, and the refusal
    names the step. Feed order chooses nothing."""

    def run(feed: list[_Row]):
        return one_row_per_cell(
            feed,
            cell=lambda row: row[0],
            row_id=lambda row: row[1],
            value=lambda row: row[2],
            step="a step of a test",
        )

    by_cell: dict[int, list[_Row]] = {}
    for row in rows:
        by_cell.setdefault(row[0], []).append(row)
    shuffled = (
        list(reversed(rows)) if data is None else data.draw(st.permutations(rows))
    )
    if not all(
        values_agree(value for _, _, value in cell) for cell in by_cell.values()
    ):
        for feed in (rows, shuffled):
            with pytest.raises(LedgerRowConflictError, match="a step of a test"):
                run(feed)
        return

    kept = run(rows)
    # One row for each cell, in the order of the feed.
    assert sorted(row[0] for row, _ in kept) == sorted(by_cell)
    positions = [rows.index(row) for row, _ in kept]
    assert positions == sorted(positions)
    for row, copies in kept:
        cell = by_cell[row[0]]
        assert row[1] == min(name for _, name, _ in cell)
        assert sorted([row, *copies]) == sorted(cell)
    assert sum(row[2] for row, _ in kept) == pytest.approx(
        sum(cell[0][2] for cell in by_cell.values())
    )
    assert {row: sorted(copies) for row, copies in run(shuffled)} == {
        row: sorted(copies) for row, copies in kept
    }


@pytest.mark.parametrize(
    ("value", "restricts"),
    [
        ("all", False),
        ("ALL", False),
        (" All ", False),
        ("", False),
        (None, False),
        ("all_ages", True),
        ("low", True),
        (0, True),
    ],
)
def test_a_value_of_all_or_nothing_restricts_nothing(value, restricts) -> None:
    """``all`` in any case or spacing, an empty value and no value restrict
    nothing; anything else, ``0`` included, restricts."""

    assert restricts_nothing(value) is not restricts


def test_restricting_keeps_the_filters_that_restrict() -> None:
    """Of a mapping of filters or dimensions, the entries that restrict
    something stay; the steps of a compile compare facts by them."""

    filters = {"band": "low", "status": "All", "age": None, "sex": "", "n": 0}
    assert restricting(filters) == {"band": "low", "n": 0}


def _column(spec: TargetSpec) -> tuple[tuple[str, str], ...] | None:
    """A country's own cell: what is counted, where and when, with no
    universe, as a materializer that applies no universe builds it. A spec of
    the third level has no such cell."""

    metadata = spec.metadata
    if metadata["ledger_geography_level"] == "level2":
        return None
    band = metadata.get("ledger_filter_band", "")
    return (
        ("concept", metadata["ledger_measure_concept"]),
        ("where", metadata["ledger_geography_id"]),
        ("band", "" if restricts_nothing(band) else band),
        ("period", str(spec.period)),
    )


@settings(max_examples=200, deadline=None)
@given(bindings=_bindings, noise=st.integers(0, 3))
# Two universes of one quantity that a country's cell does not read, with
# two values: one conflict (fix 1 of the quantities bound twice,
# microcosm#1760).
@example(
    bindings=[
        (0, 0, 0, None, 0, "domain", 2024, 0, 1.0),
        (0, 0, 0, None, 1, "domain", 2024, 1, 2.0),
    ],
    noise=0,
)
# The same with one value: one target, as Tables 1.2 and 2.1 give one
# itemized total (fix 4).
@example(
    bindings=[
        (0, 0, 0, None, 0, "domain", 2024, 1, 1.0),
        (0, 0, 0, None, 1, "both", 2024, 0, 1.0),
    ],
    noise=0,
)
# A spec with no cell of the country's is not read.
@example(
    bindings=[
        (2, 0, 0, None, 0, "domain", 2024, 0, 1.0),
        (2, 0, 0, None, 0, "domain", 2024, 1, 2.0),
    ],
    noise=0,
)
def test_a_country_may_pass_the_cell_it_reads(bindings, noise) -> None:
    """The rule runs on the cell that a country passes (``cell``): targets of
    one such cell with two values refuse, and targets of one value are one
    target, the one of the smallest fact id. A spec with no such cell stays
    as it is."""

    specs = [
        _spec(binding, noise=noise + index) for index, binding in enumerate(bindings)
    ]
    by_cell: dict[tuple, list[TargetSpec]] = {}
    for binding, spec in zip(bindings, specs, strict=True):
        level, place, quantity, band, _universe, _written, period, _s, _v = binding
        if level == 2:
            continue
        band = None if band is not None and band.lower() == "all" else band
        by_cell.setdefault((level, place, quantity, band, period), []).append(spec)
    conflicting = [
        cell for cell, members in by_cell.items() if len({s.value for s in members}) > 1
    ]

    assert len(ledger_cell_conflicts(specs, cell=_column)) == len(conflicting)
    if conflicting:
        with pytest.raises(
            LedgerCellConflictError, match=f"^{len(conflicting)} calibration cell"
        ):
            one_target_per_ledger_cell(specs, cell=_column)
        return
    kept = {spec.name for spec in one_target_per_ledger_cell(specs, cell=_column)}
    expected = {
        spec.name
        for spec in specs
        if spec.metadata["ledger_geography_level"] == "level2"
    } | {
        min(
            members,
            key=lambda s: (s.metadata["ledger_source_record_id"], s.name),
        ).name
        for members in by_cell.values()
    }
    assert kept == expected
