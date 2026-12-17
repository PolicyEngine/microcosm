"""The row-level pass beside the cross-grain operator.

``microcosm.build.cross_grain_controls`` runs the operator on target rows and
says what it did with each row (microcosm#1760). Until the feed re-pin it also
held three allocators that kept older arithmetic bit for bit; they went with
the re-pin, and the operator's own rule divides every control. It holds the
arithmetic of the two kinds of derived control: a sum, and a value times a
share.
"""

from __future__ import annotations

import ast
import inspect
import math
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build import cross_grain_controls as controls
from microcosm.build.cross_grain import (
    EXACT_SIGNATURE_CONTROL,
    PARTITION_KINDS,
    CrossGrainBridge,
    CrossGrainPartition,
    CrossGrainRule,
)


def test_sum_of_lower_rows_is_exactly_rounded() -> None:
    # A running float total would lose the 1.0.
    assert controls.sum_of_lower_rows([1e16, 1.0, -1e16]) == 1.0
    assert controls.sum_of_lower_rows([0.1] * 10) == 1.0


def test_a_scaled_control_is_a_value_times_a_share() -> None:
    # The lower rows are 90 of a total of 100 in their own source, and another
    # source gives 120 for that total.
    assert controls.scaled_control(120.0, 90.0, 100.0) == pytest.approx(108.0)
    # Lower rows that are the whole of their own total take the whole value.
    assert controls.scaled_control(120.0, 100.0, 100.0) == 120.0
    # A total that is a loss keeps its sign.
    assert controls.scaled_control(-50.0, -30.0, -60.0) == pytest.approx(-25.0)
    assert controls.scaled_control(120.0, 0.0, 100.0) == 0.0


@pytest.mark.parametrize(
    ("terms", "refusal"),
    [
        ((1.0, 1.0, 0.0), "denominator of zero"),
        ((1.0, 0.0, 0.0), "denominator of zero"),
        ((1.0, -1.0, 2.0), "opposite signs"),
        ((1.0, 1.0, -2.0), "opposite signs"),
        ((math.inf, 1.0, 2.0), "finite terms"),
        ((1.0, math.nan, 2.0), "finite terms"),
        ((1.0, 1.0, math.inf), "finite terms"),
    ],
)
def test_a_scaled_control_refuses_terms_it_cannot_scale(terms, refusal) -> None:
    with pytest.raises(ValueError, match=refusal):
        controls.scaled_control(*terms)


def test_a_scaled_control_gives_each_lower_row_one_factor() -> None:
    """Divided by the operator, a scaled control multiplies each lower row by
    the value over the lower rows' own total. The lower rows keep their
    shares of that total, and they are not scaled to sum to the value."""

    lower = {"A": 30.0, "B": 50.0, "C": 10.0}
    own_total, newer_total = 100.0, 120.0
    control = controls.scaled_control(newer_total, sum(lower.values()), own_total)
    rule = CrossGrainRule(
        grain_precedence=("nation", "state", "district"),
        signature_fields=("concept",),
        bridges=(
            CrossGrainBridge(
                bridge_id="newer_total",
                concept="quantity",
                higher_target_ids=("control",),
                lower_side="parts",
            ),
        ),
        leg_of_area=lambda area: area,
        # Each state is a leg of its own, and the nation covers them all.
        parent_geography_legs={
            "nation": tuple(lower),
            **{state: (state,) for state in lower},
        },
        control_grains=("nation", "state"),
    )
    rows = [
        controls.SurfaceRow("nation", "nation", "control", control),
        *(
            controls.SurfaceRow("state", state, "parts", value)
            for state, value in lower.items()
        ),
    ]
    signatures = {
        "control": {"measurement": {"concept": "newer"}},
        "parts": {"measurement": {"concept": "older"}},
    }
    # A state is a control grain too, so its target must be bound to be read.
    outcomes, _receipt = controls.reconcile_rows(
        rows, ("control", "parts"), signatures, rule
    )
    assert outcomes[0] == controls.RowOutcome(value=control)
    for outcome, value in zip(outcomes[1:], lower.values(), strict=True):
        assert outcome.status == controls.RECONCILED
        assert outcome.control == "newer_total"
        assert outcome.parent == 0
        assert outcome.factor == pytest.approx(newer_total / own_total)
        assert outcome.value == pytest.approx(value * newer_total / own_total)
    total = sum(outcome.value for outcome in outcomes[1:])
    assert total == pytest.approx(108.0)
    assert total < newer_total


def _row_rule(*bridges: CrossGrainBridge) -> CrossGrainRule:
    return CrossGrainRule(
        grain_precedence=("nation", "state", "district"),
        signature_fields=("concept",),
        bridges=bridges,
        leg_of_area=lambda area: area[0],
        parent_geography_legs={state: (state,) for state in "ABCDE"},
        control_grains=("nation", "state"),
    )


def _rows(target: str, factors: dict[str, float]) -> list[controls.SurfaceRow]:
    """A state total and two districts in each state; the factor is their gap."""

    rows = []
    for state, factor in factors.items():
        rows.append(controls.SurfaceRow("state", state, "total", 100.0 * factor))
        rows.append(controls.SurfaceRow("district", f"{state}1", target, 30.0))
        rows.append(controls.SurfaceRow("district", f"{state}2", target, 70.0))
    return rows


def test_reconcile_rows_names_the_control_of_each_row() -> None:
    """Rows of the control's own measurement: no bridge, one parent row."""

    signatures = {
        "total": {"measurement": {"concept": "quantity"}},
        "parts": {"measurement": {"concept": "quantity"}},
    }
    rows = _rows("parts", {"A": 1.1, "B": 0.5})
    outcomes, receipt = controls.reconcile_rows(
        rows, ("total",), signatures, _row_rule()
    )
    assert len(outcomes) == len(rows)
    assert [outcome.status for outcome in outcomes] == [
        controls.UNTOUCHED,
        controls.RECONCILED,
        controls.RECONCILED,
    ] * 2
    assert [outcome.value for outcome in outcomes] == pytest.approx(
        [110.0, 33.0, 77.0, 50.0, 15.0, 35.0]
    )
    # A control row keeps its value and names nothing.
    assert outcomes[0] == controls.RowOutcome(value=rows[0].value)
    for position, parent, factor in ((1, 0, 1.1), (2, 0, 1.1), (4, 3, 0.5)):
        outcome = outcomes[position]
        assert outcome.control == EXACT_SIGNATURE_CONTROL
        assert outcome.parent == parent
        assert outcome.factor == pytest.approx(factor)
        assert outcome.lower_total == 100.0
    assert len(receipt["groups"]) == 1


def test_reconcile_rows_reads_a_bridge_and_its_unbound_legs() -> None:
    """Two sources: the bridge is the control, and a leg out of bound unbinds."""

    signatures = {
        "total": {"measurement": {"concept": "source one"}},
        "parts": {"measurement": {"concept": "source two"}},
    }
    bridge = CrossGrainBridge(
        "total_vs_parts",
        concept="one quantity",
        higher_target_ids=("total",),
        lower_side="parts",
        max_factor_shift=0.25,
        min_factor_shift=-0.2,
        shift_around="median",
        out_of_bound="unbind",
    )
    factors = {"A": 2.0, "B": 2.0, "C": 2.0, "D": 2.0, "E": 4.0}
    rows = _rows("parts", factors)
    outcomes, receipt = controls.reconcile_rows(
        rows, ("total",), signatures, _row_rule(bridge)
    )
    for index, state in enumerate(factors):
        total, first, second = outcomes[3 * index : 3 * index + 3]
        assert total.status == controls.UNTOUCHED
        assert first.control == second.control == "total_vs_parts"
        assert first.parent == second.parent == 3 * index
        if state == "E":
            # The leg keeps its values. The caller takes it off its surface.
            assert first.status == second.status == controls.UNBOUND
            assert (first.value, second.value) == (30.0, 70.0)
            assert first.factor == pytest.approx(4.0)
        else:
            assert first.status == second.status == controls.RECONCILED
            assert (first.value, second.value) == pytest.approx((60.0, 140.0))
            assert first.factor == pytest.approx(2.0)
            assert first.lower_total == 100.0
    assert [leg["leg"] for leg in receipt["unbound_legs"]] == ["E"]


def test_reconcile_rows_leaves_a_row_that_no_group_covers() -> None:
    signatures = {
        "total": {"measurement": {"concept": "quantity"}},
        "parts": {"measurement": {"concept": "quantity"}},
        "other": {"measurement": {"concept": "another quantity"}},
    }
    rows = [
        *_rows("parts", {"A": 1.0}),
        controls.SurfaceRow("district", "A1", "other", 7.0),
    ]
    outcomes, _receipt = controls.reconcile_rows(
        rows, ("total",), signatures, _row_rule()
    )
    assert outcomes[-1] == controls.RowOutcome(value=7.0)


def test_reconcile_rows_refuses_a_row_under_two_controls() -> None:
    """A row names one control and one factor."""

    signatures = {
        "bridged": {"measurement": {"concept": "source one"}},
        "total": {"measurement": {"concept": "quantity"}},
        "parts": {"measurement": {"concept": "quantity"}},
    }
    bridge = CrossGrainBridge(
        "bridged_vs_parts",
        concept="one quantity",
        higher_target_ids=("bridged",),
        lower_side="parts",
    )
    rows = [
        controls.SurfaceRow("state", "A", "bridged", 120.0),
        controls.SurfaceRow("state", "A", "total", 120.0),
        controls.SurfaceRow("district", "A1", "parts", 20.0),
        controls.SurfaceRow("district", "A2", "parts", 40.0),
    ]
    with pytest.raises(ValueError, match="a row names one control"):
        controls.reconcile_rows(
            rows, ("bridged", "total"), signatures, _row_rule(bridge)
        )


def test_reconcile_rows_refuses_a_leg_id_that_holds_a_plus() -> None:
    """The operator's receipt joins the legs of one control with ``+``."""

    signatures = {
        "total": {"measurement": {"concept": "quantity"}},
        "parts": {"measurement": {"concept": "quantity"}},
    }
    rule = CrossGrainRule(
        grain_precedence=("nation", "state", "district"),
        signature_fields=("concept",),
        bridges=(),
        leg_of_area=lambda area: "A+B",
        parent_geography_legs={"A+B": ("A+B",)},
        control_grains=("nation", "state"),
    )
    rows = [
        controls.SurfaceRow("state", "A+B", "total", 120.0),
        controls.SurfaceRow("district", "A+B-1", "parts", 20.0),
        controls.SurfaceRow("district", "A+B-2", "parts", 40.0),
    ]
    with pytest.raises(ValueError, match=r"a leg id that holds '\+'"):
        controls.reconcile_rows(rows, ("total",), signatures, rule)


_PARTITION_AREAS = ("A", "B", "C")
_PARTITION_SIGNATURES = {
    "total": {"measurement": {"concept": "quantity"}},
    "low": {"measurement": {"concept": "the low band of the quantity"}},
    "high": {"measurement": {"concept": "the high band of the quantity"}},
}


def _partition_rule() -> CrossGrainRule:
    return CrossGrainRule(
        grain_precedence=("nation", "state", "district"),
        signature_fields=("concept",),
        bridges=(),
        leg_of_area=lambda area: area,
        parent_geography_legs={
            "nation": _PARTITION_AREAS,
            **{area: (area,) for area in _PARTITION_AREAS},
        },
        control_grains=("nation", "state"),
    )


def _partition_rows(
    totals: list[float], bands: list[tuple[float, float]], scale: float
) -> list[controls.SurfaceRow]:
    """A national control over three area totals, each with two band rows."""

    rows = [controls.SurfaceRow("nation", "nation", "total", scale * sum(totals))]
    for area, total, (low, high) in zip(_PARTITION_AREAS, totals, bands, strict=True):
        rows += [
            controls.SurfaceRow("state", area, "total", total),
            controls.SurfaceRow("state", area, "low", low),
            controls.SurfaceRow("state", area, "high", high),
        ]
    return rows


_AREA_TOTALS = st.floats(1e3, 1e6, allow_nan=False, allow_infinity=False)
_BAND_VALUES = st.floats(1.0, 1e6, allow_nan=False, allow_infinity=False)


@settings(max_examples=200, deadline=None)
@given(
    totals=st.lists(_AREA_TOTALS, min_size=3, max_size=3),
    bands=st.lists(st.tuples(_BAND_VALUES, _BAND_VALUES), min_size=3, max_size=3),
    scale=st.floats(0.5, 2.0, allow_nan=False, allow_infinity=False),
    kind=st.sampled_from(PARTITION_KINDS),
)
def test_a_partition_member_takes_its_parent_as_the_reconciliation_leaves_it(
    totals: list[float],
    bands: list[tuple[float, float]],
    scale: float,
    kind: str,
) -> None:
    """A partition runs after the reconciliation, on the parent's new value.

    A member of an ``exhaustive`` partition is its share of the members times
    the reconciled parent, so the members sum to it. A member of a
    ``share_of_parent`` partition moves by the parent's factor. Either way its
    outcome names the partition, the parent's row, the cell's factor and the
    members' total before.
    """

    rows = _partition_rows(totals, bands, scale)
    partition = CrossGrainPartition("bands", "total", ("low", "high"), kind=kind)
    outcomes, receipt = controls.reconcile_rows(
        rows,
        ("total",),
        _PARTITION_SIGNATURES,
        _partition_rule(),
        partitions=(partition,),
    )
    assert outcomes[0] == controls.RowOutcome(value=rows[0].value)
    for index, (total, members) in enumerate(zip(totals, bands, strict=True)):
        parent = 1 + 3 * index
        parent_outcome = outcomes[parent]
        assert parent_outcome.status == controls.RECONCILED
        assert parent_outcome.control == EXACT_SIGNATURE_CONTROL
        assert parent_outcome.parent == 0
        assert parent_outcome.value == pytest.approx(total * scale, rel=1e-12)
        before = sum(members)
        if kind == "exhaustive":
            factor = parent_outcome.value / before
        else:
            factor = parent_outcome.value / total
        for offset, value in enumerate(members, start=1):
            outcome = outcomes[parent + offset]
            assert outcome.status == controls.RECONCILED
            assert outcome.control == "bands"
            assert outcome.parent == parent
            assert outcome.factor == pytest.approx(factor, rel=1e-12)
            assert outcome.lower_total == pytest.approx(before, rel=1e-15)
            assert outcome.value == pytest.approx(value * factor, rel=1e-12)
        after = outcomes[parent + 1].value + outcomes[parent + 2].value
        if kind == "exhaustive":
            assert after == pytest.approx(parent_outcome.value, rel=1e-12)
        else:
            assert after == pytest.approx(before * scale, rel=1e-12)
    (block,) = receipt["partitions"]
    assert [cell["geography_id"] for cell in block["cells"]] == list(_PARTITION_AREAS)
    # The national row is a parent with no members.
    assert receipt["parents_without_members"] == [
        {"partition_id": "bands", "grain": "nation", "geography_id": "nation"}
    ]


def test_reconcile_rows_refuses_a_partition_member_under_a_control_too() -> None:
    """A member that a group also reconciles would name two controls."""

    totals, bands = [100.0, 200.0, 300.0], [(40.0, 60.0), (80.0, 120.0), (90.0, 210.0)]
    # The national row of the low band controls the areas' low bands; the
    # areas' totals have no national row.
    rows = [
        *_partition_rows(totals, bands, 1.1)[1:],
        controls.SurfaceRow("nation", "nation", "low", 250.0),
    ]
    with pytest.raises(
        ValueError, match="is a member of partition 'bands' and is reconciled by"
    ):
        controls.reconcile_rows(
            rows,
            ("low",),
            _PARTITION_SIGNATURES,
            _partition_rule(),
            partitions=(CrossGrainPartition("bands", "total", ("low", "high")),),
        )


def test_reconcile_rows_refuses_a_partition_under_a_member() -> None:
    """A member's value is final only after every partition ran."""

    rows = _partition_rows([100.0, 200.0, 300.0], [(40.0, 60.0)] * 3, 1.1)
    nested = (
        CrossGrainPartition("bands", "total", ("low", "high")),
        CrossGrainPartition("low_split", "low", ("low_a", "low_b")),
    )
    with pytest.raises(ValueError, match=r"\['low_split'\] have a parent that is"):
        controls.reconcile_rows(
            rows,
            ("total",),
            _PARTITION_SIGNATURES,
            _partition_rule(),
            partitions=nested,
        )


def test_the_module_holds_no_country_and_the_operator_does_not_import_it() -> None:
    from microcosm.build import cross_grain

    source = inspect.getsource(controls)
    imported = {
        (node.module if isinstance(node, ast.ImportFrom) else alias.name)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    assert imported <= {
        "__future__",
        "collections.abc",
        "dataclasses",
        "math",
        "typing",
        "numpy",
        "pandas",
        "microcosm.build.cross_grain",
    }
    named = re.findall(
        r"\b(us|uk|us_runtime|uk_runtime|irs|soi|census|hmrc)\b", source.lower()
    )
    assert named == []
    assert "cross_grain_controls" not in inspect.getsource(cross_grain)
