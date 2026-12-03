"""One value for each calibration cell, in any country and at any level.

The rule of :mod:`microcosm.build.ledger_cells` reads only the metadata of
the shared Ledger compile, so these specs name no country: three levels,
three places at each, three quantities with a filter, three sources and two
values.
"""

from __future__ import annotations

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.ledger_cells import (
    LedgerCellConflictError,
    ledger_cell,
    ledger_cell_conflicts,
    require_one_value_per_ledger_cell,
)
from microcosm.calibrate import TargetSpec

#: A target: level, place, quantity, filter value, period, source, value.
_Binding = tuple[int, int, int, str, int, int, float]


def _spec(binding: _Binding, *, noise: int = 0) -> TargetSpec:
    """A Ledger spec of a binding: its source's fact of the cell.

    ``noise`` changes what a cell must not depend on: the label, the record
    set and the fact's own period.
    """

    level, place, quantity, band, period, source, value = binding
    fact = f"source{source}.level{level}.place{place}.q{quantity}.{band}.{period}"
    return TargetSpec(
        name=f"{fact}#{value}",
        entity="household",
        value=value,
        measure=f"{fact}#{value}",
        period=period,
        source=f"Publisher {source}",
        family=f"family{source}",
        metadata={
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
            "ledger_filter_band": band,
        },
    )


def _place(conflict) -> tuple:
    cell = dict(conflict.cell)
    return (
        int(cell["ledger_geography_level"].removeprefix("level")),
        int(cell["ledger_geography_id"].split("-P")[1]),
        int(cell["ledger_measure_concept"].removeprefix("quantity")),
        cell["ledger_filter_band"],
        int(cell["period"]),
    )


_bindings = st.lists(
    st.tuples(
        st.integers(0, 2),
        st.integers(0, 2),
        st.integers(0, 2),
        st.sampled_from(("low", "high")),
        st.sampled_from((2024, 2025)),
        st.integers(0, 2),
        st.sampled_from((1.0, 2.0)),
    ),
    max_size=12,
    unique=True,
)


@settings(max_examples=200, deadline=None)
@given(bindings=_bindings, noise=st.integers(0, 3), others=st.integers(0, 2))
# Two sources give one cell two values: one conflict.
@example(
    bindings=[(1, 0, 0, "low", 2024, 0, 1.0), (1, 0, 0, "low", 2024, 1, 2.0)],
    noise=0,
    others=0,
)
# Two sources give one cell one value, as two tables of one national total
# do: one level, no conflict.
@example(
    bindings=[(0, 0, 0, "low", 2024, 0, 1.0), (0, 0, 0, "low", 2024, 1, 1.0)],
    noise=0,
    others=0,
)
# One fact with two values is a conflict too.
@example(
    bindings=[(1, 0, 0, "low", 2024, 0, 1.0), (1, 0, 0, "low", 2024, 0, 2.0)],
    noise=0,
    others=0,
)
# One quantity at two levels, two places, two filters and two periods, with
# two values: five cells, no conflict.
@example(
    bindings=[
        (0, 0, 0, "low", 2024, 0, 1.0),
        (1, 0, 0, "low", 2024, 1, 2.0),
        (1, 1, 0, "low", 2024, 1, 1.0),
        (1, 1, 0, "high", 2024, 2, 2.0),
        (1, 1, 0, "high", 2025, 0, 1.0),
    ],
    noise=1,
    others=2,
)
def test_targets_of_one_cell_with_two_values_are_refused(
    bindings, noise, others
) -> None:
    """A conflict is a cell, one quantity with one filter at one place, level
    and period, whose targets give two values, whatever their sources. Targets
    of one cell with one value, targets of other cells, and specs of no Ledger
    fact are not conflicts. The label, record set and fact period of a spec
    do not change its cell."""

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
    values: dict[tuple, set[float]] = {}
    sources: dict[tuple, set[int]] = {}
    for level, place, quantity, band, period, source, value in bindings:
        cell = (level, place, quantity, band, period)
        values.setdefault(cell, set()).add(value)
        sources.setdefault(cell, set()).add(source)
    expected = {
        cell: sorted(sources[cell]) for cell, found in values.items() if len(found) > 1
    }

    conflicts = ledger_cell_conflicts(specs)

    assert {
        _place(conflict): sorted(
            int(fact.split(".")[0].removeprefix("source")) for fact in conflict.facts
        )
        for conflict in conflicts
    } == expected
    assert all(ledger_cell(spec) is None for spec in specs[len(bindings) :])
    if expected:
        with pytest.raises(
            LedgerCellConflictError, match=f"^{len(expected)} calibration cell"
        ):
            require_one_value_per_ledger_cell(specs)
    else:
        require_one_value_per_ledger_cell(specs)
