"""The early support check of a bound UK spine (microcosm#1815).

Invented households, memberships and contracts, and the committed membership
and contract for what the check reads of them. The general rule is held by a
property test: a cell is unsupported exactly where the household-by-cell
matrix the dense problem builds has an empty row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.uk_runtime import local_support_preflight as preflight
from microcosm.build.uk_runtime.local_support_preflight import UKPlainFactCell

_AREAS = ("A1", "A2", "A3", "A4")
_BANDS = ("A", "B", "C")
_TENURES = ("OWNED_OUTRIGHT", "RENT_PRIVATELY", "RENT_FROM_COUNCIL", "RENT_FROM_HA")


def _candidate(area: str, status: str = "active", value: float = 10.0) -> dict:
    key = "resolved_value" if status == "active" else "deferred_value"
    return {
        "name": f"invented.metric@{area}",
        "geography_id": area,
        "status": status,
        key: value,
    }


def _target(
    target_id: str, metric: str, levels, *, variable="household_count", filters=None
):
    binding = {"metric_name": metric, "value_variable": variable}
    if filters is not None:
        binding["filters"] = filters
    return {
        "target_id": target_id,
        "geography_levels": list(levels),
        "bindings": {"policyengine": binding},
    }


_CONTRACT = {
    "targets": [
        _target(
            "t.band_a",
            "council_tax/band_a",
            ["local_authority"],
            filters=[{"variable": "council_tax_band", "equals": "A"}],
        ),
        _target(
            "t.social",
            "tenure/social_rent",
            ["local_authority"],
            filters=[
                {"variable": "tenure_type", "in": ["RENT_FROM_COUNCIL", "RENT_FROM_HA"]}
            ],
        ),
        _target("t.households", "households", ["constituency", "local_authority"]),
        # Metrics the engine computes: an engine variable, a filter on an
        # engine variable, and a filter with an operator.
        _target("t.uc", "uc_households", ["local_authority"], variable="benunit_count"),
        _target(
            "t.discount",
            "council_tax/single_adult_discount",
            ["local_authority"],
            filters=[{"variable": "country", "equals": "ENGLAND"}],
        ),
        _target(
            "t.operator",
            "invented/operator",
            ["local_authority"],
            filters=[{"variable": "tenure_type", "operator": "!=", "value": "X"}],
        ),
    ]
}


def _level(*candidates: dict) -> dict:
    return {"candidates": list(candidates)}


_MEMBERSHIP = {
    "targets": {
        "t.band_a": {
            "geography_levels": {
                "local_authority": _level(
                    _candidate("A1"),
                    _candidate("A2", value=0.0),
                    _candidate("A3", status="signed_deferred"),
                )
            }
        },
        "t.social": {"geography_levels": {"local_authority": _level(_candidate("A1"))}},
        "t.households": {
            "geography_levels": {
                "local_authority": _level(_candidate("A1"), _candidate("A4")),
                "constituency": _level(_candidate("C1")),
            }
        },
        "t.uc": {"geography_levels": {"local_authority": _level(_candidate("A1"))}},
        "t.discount": {
            "geography_levels": {"local_authority": _level(_candidate("A1"))}
        },
        "t.operator": {
            "geography_levels": {"local_authority": _level(_candidate("A1"))}
        },
    }
}


def _cells(**keywords) -> tuple[UKPlainFactCell, ...]:
    return preflight.uk_plain_fact_cells(
        membership=_MEMBERSHIP, contract=_CONTRACT, **keywords
    )


def test_the_cells_are_the_active_nonzero_cells_the_stored_columns_decide() -> None:
    """Active cells with a nonzero target whose metric counts households
    under no filter or under filters on the stored columns; a deferred cell,
    a zero target and every metric the engine computes are left out."""

    assert [(c.metric, c.grain, c.area_code, c.filters) for c in _cells()] == [
        ("council_tax/band_a", "la", "A1", (("council_tax_band", ("A",)),)),
        (
            "tenure/social_rent",
            "la",
            "A1",
            (("tenure_type", ("RENT_FROM_COUNCIL", "RENT_FROM_HA")),),
        ),
        ("households", "la", "A1", ()),
        ("households", "la", "A4", ()),
        ("households", "constituency", "C1", ()),
    ]
    assert {c.grain for c in _cells(grains=("constituency",))} == {"constituency"}
    assert [c.metric for c in _cells(metrics=("households",), grains=("la",))] == [
        "households",
        "households",
    ]
    with pytest.raises(ValueError, match="reads the grains"):
        _cells(grains=("brma",))
    with pytest.raises(ValueError, match="names no targets"):
        preflight.uk_plain_fact_cells(membership={}, contract=_CONTRACT)


def _household(rows) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "local_authority_code": pd.array([row[0] for row in rows], dtype="string"),
            "constituency_code": pd.array([row[1] for row in rows], dtype="string"),
            "council_tax_band": pd.array([row[2] for row in rows], dtype="string"),
            "tenure_type": pd.array([row[3] for row in rows], dtype="string"),
        }
    )


def test_a_spine_that_supports_every_cell_passes_and_says_what_it_checked() -> None:
    household = _household(
        [
            ("A1", "C1", "A", "RENT_FROM_HA"),
            ("A4", "C1", "B", "OWNED_OUTRIGHT"),
        ]
    )
    assert preflight.require_uk_spine_supports_plain_fact_cells(
        household, membership=_MEMBERSHIP, contract=_CONTRACT
    ) == {
        "cells_checked": 5,
        "metrics": ["council_tax/band_a", "households", "tenure/social_rent"],
        "grains": ["constituency", "la"],
        "stored_columns": ["council_tax_band", "tenure_type"],
    }


def test_a_cell_without_a_household_is_refused_with_the_problems_own_text() -> None:
    """A1 holds households, none in band A and none renting socially; A4 and
    the constituency hold none. The refusal is the dense problem's, with its
    examples and its breakdown by metric and by grain."""

    household = _household([("A1", "C9", "B", "OWNED_OUTRIGHT")])
    with pytest.raises(ValueError) as refused:
        preflight.require_uk_spine_supports_plain_fact_cells(
            household, membership=_MEMBERSHIP, contract=_CONTRACT
        )
    message = str(refused.value)
    assert message.startswith(
        "4 target row(s) have a nonzero target but zero household support: "
        "['A1/council_tax/band_a', 'A1/tenure/social_rent', 'A4/households', "
        "'C1/households']; by metric {'council_tax/band_a': 1, 'households': 2, "
        "'tenure/social_rent': 1}; by grain {'constituency': 1, 'la': 3}. Add "
        "support (clones, assignment) or fix the target surface."
    )
    assert "before any engine work" in message


def test_a_table_without_a_column_the_cells_read_is_refused_by_name() -> None:
    household = _household([("A1", "C1", "A", "RENT_FROM_HA")])
    with pytest.raises(ValueError, match=r"\['council_tax_band'\]"):
        preflight.uk_unsupported_plain_fact_cells(
            household.drop(columns=["council_tax_band"]), _cells()
        )
    # A column no cell reads is not needed.
    only_households = _cells(metrics=("households",))
    assert not preflight.uk_unsupported_plain_fact_cells(
        household.drop(columns=["council_tax_band", "tenure_type"]),
        tuple(cell for cell in only_households if cell.area_code != "A4"),
    )


@settings(max_examples=200, deadline=None)
@given(data=st.data())
def test_a_cell_is_unsupported_exactly_where_the_problems_row_is_empty(data) -> None:
    """Any households and any cells: the cells returned are those whose row
    of the household-by-cell matrix the dense problem builds is empty, where
    an entry is 1 for a household of the cell's area that passes each of its
    filters. Missing areas, bands and tenures support nothing."""

    count = data.draw(st.integers(min_value=0, max_value=25))
    rows = [
        (
            data.draw(st.sampled_from((*_AREAS, None))),
            data.draw(st.sampled_from(("C1", "C2", None))),
            data.draw(st.sampled_from((*_BANDS, None))),
            data.draw(st.sampled_from((*_TENURES, None))),
        )
        for _ in range(count)
    ]
    household = _household(rows)
    cells = []
    for number in range(data.draw(st.integers(min_value=0, max_value=12))):
        grain = data.draw(st.sampled_from(("la", "constituency")))
        filters = []
        if data.draw(st.booleans()):
            filters.append(
                (
                    "council_tax_band",
                    tuple(
                        data.draw(
                            st.lists(
                                st.sampled_from(_BANDS),
                                min_size=1,
                                max_size=2,
                                unique=True,
                            )
                        )
                    ),
                )
            )
        if data.draw(st.booleans()):
            filters.append(
                (
                    "tenure_type",
                    tuple(
                        data.draw(
                            st.lists(
                                st.sampled_from(_TENURES),
                                min_size=1,
                                max_size=3,
                                unique=True,
                            )
                        )
                    ),
                )
            )
        cells.append(
            UKPlainFactCell(
                name=f"cell-{number}",
                metric=f"metric-{number}",
                grain=grain,
                area_code=data.draw(
                    st.sampled_from(_AREAS if grain == "la" else ("C1", "C2", "C3"))
                ),
                filters=tuple(filters),
            )
        )
    column = {"la": 0, "constituency": 1}
    position = {"council_tax_band": 2, "tenure_type": 3}
    matrix = np.array(
        [
            [
                float(
                    row[column[cell.grain]] == cell.area_code
                    and all(
                        row[position[name]] in accepted
                        for name, accepted in cell.filters
                    )
                )
                for row in rows
            ]
            for cell in cells
        ],
        dtype=float,
    ).reshape(len(cells), len(rows))
    expected = tuple(
        cell for cell, entries in zip(cells, matrix, strict=True) if not entries.any()
    )
    assert preflight.uk_unsupported_plain_fact_cells(household, cells) == expected


def test_the_builds_scope_follows_its_levels_and_families() -> None:
    scope = preflight.uk_build_plain_fact_scope
    assert scope(None, households_only=False) == (("la", "constituency"), None)
    assert scope(("country", "la"), households_only=False) == (("la",), None)
    assert scope(("country", "region"), households_only=False) == ((), None)
    assert scope(None, households_only=True) == (("constituency",), ("households",))
    assert scope(("la",), households_only=True) == ((), ("households",))


def test_the_committed_cells_are_the_plain_fact_metrics_of_the_local_line() -> None:
    """On the committed membership and contract the check reads the council
    tax bands and the tenures by local authority and the household counts by
    area, and nothing the engine computes. Every cell is an active candidate
    with a nonzero value, and England's band H, which is deferred in every
    authority, gives no cell."""

    from microcosm.build.uk_runtime.ledger_targets import (
        load_uk_local_target_reference_membership,
    )

    cells = preflight.uk_plain_fact_cells()
    metrics = {cell.metric for cell in cells}
    assert "households" in metrics
    assert {m for m in metrics if m.startswith("tenure/")} == {
        "tenure/owned_outright",
        "tenure/owned_mortgage",
        "tenure/private_rent",
        "tenure/social_rent",
    }
    assert all(
        m == "households" or m.startswith(("tenure/", "council_tax/band_"))
        for m in metrics
    )
    assert {cell.grain for cell in cells} == {"la", "constituency"}
    membership = load_uk_local_target_reference_membership()
    active = {
        candidate["name"]
        for entry in membership["targets"].values()
        for block in entry["geography_levels"].values()
        for candidate in block["candidates"]
        if candidate["status"] == "active" and float(candidate["resolved_value"]) != 0.0
    }
    assert {cell.name for cell in cells} <= active
    assert len({cell.name for cell in cells}) == len(cells)
    assert not [
        cell
        for cell in cells
        if cell.metric == "council_tax/band_h" and cell.area_code.startswith("E")
    ]


def test_the_tool_gives_the_checks_verdict_on_a_spine(monkeypatch, capsys) -> None:
    """``tools/check_uk_spine_local_support.py`` on the toy spine, which
    supports none of the real local authorities: status 1 and the refusal on
    stderr; with no local level requested it reads no spine."""

    import importlib.util
    from pathlib import Path

    from microcosm.build.uk_runtime import national_frame
    from test_support.microcosm_build.uk_full_population_graph import spine_frame

    path = Path(__file__).resolve().parents[5] / "tools/check_uk_spine_local_support.py"
    spec = importlib.util.spec_from_file_location("check_uk_spine_local_support", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    read: list = []

    def load(checkpoint):
        read.append(checkpoint)
        return spine_frame(), {}

    monkeypatch.setattr(national_frame, "load_uk_national_frame", load)
    assert tool.main(["--input-h5", "spine.h5"]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("refused: ")
    assert "zero household support" in captured.err
    assert len(read) == 1
    assert (
        tool.main(["--input-h5", "spine.h5", "--target-geographies", "country,region"])
        == 0
    )
    assert "nothing checked" in capsys.readouterr().out
    assert len(read) == 1
