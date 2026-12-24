"""``transport.positive_flags@1`` and its exemption from the money check."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport import compose
from microcosm.build.transport.evidence_contract import DONOR_RANGES_REF
from microcosm.build.transport.positive_flags import (
    POSITIVE_FLAGS_REF,
    TRANSPORT_POSITIVE_FLAGS,
)
from microcosm.build.transport.registry import register_transport_population_kernels
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.graph import KernelRegistry, Node, Owned, Population, Slice
from microcosm.graph.executor import _project_context
from test_support.microcosm_build.money_normalization import graph_declaration
from test_support.microcosm_build.transport_graph import canonical_text

FLAGS = {"had_pay": "employment_income", "had_pension": "pension_income"}
#: 0.004 is under half a cent, and still above zero.
PAY = [0.0, 12345.67, 0.004, -5.0, 7654321.0]
PENSION = [98765.0, 0.0, 0.0, 1.0, 0.0]


def _context(pay=PAY, pension=PENSION, *, flags=FLAGS, columns=None, outputs=None):
    ids = np.arange(1, len(pay) + 1) * 10
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "employment_income": pay,
            "pension_income": pension,
            "age": 40,
        }
    )
    frame = Frame(
        {"person": person, "household": pd.DataFrame({"household_id": ids})},
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.ones(len(ids)), WeightKind.DESIGN)},
    )
    node = Node(
        "toy.flags",
        POSITIVE_FLAGS_REF,
        inputs=(
            Slice("person", tuple(columns or ("employment_income", "pension_income"))),
        ),
        outputs=outputs or tuple(Owned("person", flag, "bool") for flag in FLAGS),
        params={"entity": "person", "flags": canonical_text(flags)},
    )
    return _project_context(
        node,
        Population.from_frame(frame, "toy.population"),
        key="0" * 64,
        sources={},
        tolerances={},
        numerics={},
        artifacts={},
    )


def _flags(**kwargs):
    result = TRANSPORT_POSITIVE_FLAGS.run(_context(**kwargs))
    return {name: values.tolist() for (_, name), values in result.columns.items()}


def test_a_flag_says_whether_the_amount_is_above_zero():
    result = TRANSPORT_POSITIVE_FLAGS.run(_context())
    assert _flags() == {
        "had_pay": [False, True, True, False, True],
        "had_pension": [True, False, False, True, False],
    }
    for column in result.columns.values():
        assert column.dtype == np.bool_
        assert column.index.tolist() == [10, 20, 30, 40, 50]


def test_doubling_every_amount_changes_no_flag():
    doubled = _flags(pay=[2 * v for v in PAY], pension=[2 * v for v in PENSION])
    assert doubled == _flags()


def test_the_receipt_holds_counts_and_no_amount(capfd):
    context = _context()
    before = context.tables["person"].copy(deep=True)
    result = TRANSPORT_POSITIVE_FLAGS.run(context)
    receipt = result.receipt
    assert capfd.readouterr() == ("", "")
    pd.testing.assert_frame_equal(context.tables["person"], before)
    assert not context.tables["person"].attrs
    # pandas would carry a note on the working table into the columns.
    assert not any(column.attrs for column in result.columns.values())
    assert receipt["flags"]["had_pay"] == {
        "amount_column": "employment_income",
        "rows": 5,
        "rows_true": 3,
    }
    text = json.dumps(receipt)
    for amount in ("12345", "7654321", "98765"):
        assert amount not in text
    # The same flags from other amounts give the same receipt.
    doubled = _context(pay=[2 * value for value in PAY])
    assert TRANSPORT_POSITIVE_FLAGS.run(doubled).receipt == receipt


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (math.nan, "missing amount in person.employment_income"),
        (math.inf, "non-finite amount in person.employment_income"),
        (-math.inf, "non-finite amount in person.employment_income"),
    ],
)
def test_an_amount_that_is_missing_or_not_finite_refuses(bad, message):
    with pytest.raises(ValueError, match=message) as caught:
        TRANSPORT_POSITIVE_FLAGS.run(_context(pay=[*PAY[:-1], bad]))
    assert "12345" not in str(caught.value)


@pytest.mark.parametrize("pay", [["1"] * 5, [True] * 5])
def test_a_column_that_is_not_an_amount_refuses(pay):
    with pytest.raises(ValueError, match="numeric amounts"):
        TRANSPORT_POSITIVE_FLAGS.run(_context(pay=pay))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"columns": ("employment_income", "pension_income", "age")},
            "reads exactly its declared",
        ),
        ({"flags": {"had_pay": "employment_income"}}, "reads exactly its declared"),
        ({"flags": {}}, "one amount column for each flag"),
        ({"flags": {"had_pay": ["column", "age"]}}, "one amount column for each flag"),
        ({"outputs": (Owned("person", "had_pay", "bool"),)}, "own exactly"),
        (
            {
                "outputs": (
                    Owned("person", "had_pay", "float64"),
                    Owned("person", "had_pension", "bool"),
                )
            },
            "true-or-false columns",
        ),
        (
            {
                "flags": {
                    "employment_income": "employment_income",
                    "had_pension": "pension_income",
                },
                "outputs": (
                    Owned("person", "employment_income", "bool", rewrite=True),
                    Owned("person", "had_pension", "bool"),
                ),
            },
            "true-or-false columns",
        ),
    ],
)
def test_a_node_that_could_carry_an_amount_refuses(change, message):
    with pytest.raises(ValueError, match=message):
        TRANSPORT_POSITIVE_FLAGS.run(_context(**change))


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def _spec(kernel, column="employment_income", entity="person", **extra):
    """A made-up spec: a node reads donor money whose producer does not exist."""
    return {
        "country": "xx",
        "resources": {
            "money_normalization": graph_declaration(),
            "transport_graph": {
                "nodes": [
                    {
                        "id": "c",
                        "kernel": "transport.create@1",
                        "structural": "create",
                    },
                    {
                        "id": "open",
                        "kernel": "transport.boundary@1",
                        "structural": "filter",
                        "base": "c",
                    },
                    {
                        "id": "open.flags",
                        "kernel": kernel,
                        "population": "open",
                        "inputs": [{"entity": entity, "columns": [column]}],
                        "outputs": [
                            {"entity": entity, "column": "above_zero", "dtype": "bool"}
                        ],
                    },
                ]
            },
        },
    }


MONEY_COLUMNS = [
    ("person", "employment_income"),  # awaits a quantile map
    ("household", "rent"),  # awaits a quantile map
    ("person", "interest_income"),  # awaits normalization
    ("person", "dividend_income"),  # pending
]


@pytest.mark.parametrize(("entity", "column"), MONEY_COLUMNS)
def test_composition_lets_only_this_kernel_read_money_before_its_producer(
    entity, column
):
    assert compose._money_producer_gaps(_spec(POSITIVE_FLAGS_REF, column, entity)) == []
    # group_columns@1 can compute the same flag, and could pass the amount on.
    (gap,) = compose._money_producer_gaps(
        _spec("transport.group_columns@1", column, entity)
    )
    assert f"money column {entity}.{column}" in gap
    assert "(read by ['open.flags'])" in gap


@pytest.mark.parametrize(
    "change", [{"dtype": "float64"}, {"dtype": None}, {"rewrite": True}]
)
def test_an_output_that_is_not_a_new_boolean_loses_the_exemption(change):
    spec = _spec(POSITIVE_FLAGS_REF)
    spec["resources"]["transport_graph"]["nodes"][-1]["outputs"][0].update(change)
    (gap,) = compose._money_producer_gaps(spec)
    assert "money column person.employment_income" in gap


def test_one_number_among_the_outputs_loses_the_exemption():
    spec = _spec(POSITIVE_FLAGS_REF)
    outputs = spec["resources"]["transport_graph"]["nodes"][-1]["outputs"]
    outputs.append({"entity": "person", "column": "amount", "dtype": "float64"})
    (gap,) = compose._money_producer_gaps(spec)
    assert "money column person.employment_income" in gap


def test_no_other_kernel_gains_the_exemption():
    exempt = {
        kernel
        for kernel in compose.SKELETON_KERNELS
        if not compose._money_producer_gaps(_spec(kernel))
    }
    assert exempt == {POSITIVE_FLAGS_REF, DONOR_RANGES_REF}


def test_the_exemption_covers_the_node_and_not_its_neighbours():
    spec = _spec(POSITIVE_FLAGS_REF)
    nodes = spec["resources"]["transport_graph"]["nodes"]
    nodes.append({**nodes[-1], "id": "open.other", "kernel": "concepts.encode@1"})
    (gap,) = compose._money_producer_gaps(spec)
    assert "(read by ['open.other'])" in gap


def test_the_kernel_is_registered_and_allowed_in_a_skeleton():
    registry = register_transport_population_kernels(KernelRegistry())
    assert registry.get(POSITIVE_FLAGS_REF) is TRANSPORT_POSITIVE_FLAGS
    assert POSITIVE_FLAGS_REF in compose.SKELETON_KERNELS
