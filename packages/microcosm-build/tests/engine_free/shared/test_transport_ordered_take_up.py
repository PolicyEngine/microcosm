"""``takeup.assign_ordered@1``: quotas by cell, filled in a declared class order.

Everyone here is made up. ``_run`` calls the kernel's pure function on plain
rows; the kernel tests at the end go through a compiled surface and a node.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.stochastic_assignment import keyed_tie_order
from microcosm.build.transport import compose
from microcosm.build.transport.artifact_types import TARGET_SURFACE_TYPE
from microcosm.build.transport.ordered_take_up import (
    ASSIGN_ORDERED_REF,
    TAKEUP_ASSIGN_ORDERED,
    assign_ordered,
)
from microcosm.build.transport.registry import register_transport_population_kernels
from microcosm.build.transport.target_kernels import compile_target_surface
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.frame.transport import derive_transport_seed
from microcosm.graph import (
    ArtifactInput,
    KernelRegistry,
    Node,
    Owned,
    Population,
    SeedSource,
    Slice,
)
from microcosm.graph.executor import _project_context
from microcosm.graph.kernel import ArtifactValue, NumericScope
from test_support.microcosm_build.transport_graph import (
    COUNTRY,
    canonical_text,
    reference_document,
    reference_row,
    toy_fact,
    write_facts,
)
from test_support.microcosm_build.transport_population import digest

QUARTERS = [f"workers_young_q{quarter}" for quarter in (1, 2, 3, 4)]
#: The young rate is the four quarters' mean, 410, over 1000 (their
#: median is 400). The old rate is 250 over 1000.
VALUES = {
    **dict(zip(QUARTERS, (370.0, 390.0, 410.0, 470.0), strict=True)),
    "people_young": 1000.0,
    "workers_old": 250.0,
    "people_old": 1000.0,
}
RATES = {"young": 0.41, "old": 0.25}
BARRED = 9


def _rows(values=None, **units):
    return [
        SimpleNamespace(
            name=name,
            value=value,
            entity="person",
            metadata={"ledger_measure_unit": units.get(name, "count")},
        )
        for name, value in (VALUES if values is None else values).items()
    ]


def _assignment(**changes):
    return {
        "seed_column": "take_up_seed",
        "seed": 0,
        "stream": "xx.has_job",
        "class_column": "job_class",
        "classes": [1, 2, 3],
        "barred_class": BARRED,
        "input_domains": {"age": {"kind": "nonnegative_integer"}},
        "eligible": [{"column": "age", "operator": "ge", "value": 15}],
        "cells": [
            {
                "name": "young",
                "predicates": [
                    {"column": "age", "operator": "ge", "value": 15},
                    {"column": "age", "operator": "lt", "value": 40},
                ],
                "numerator": list(QUARTERS),
                "denominator": ["people_young"],
            },
            {
                "name": "old",
                "predicates": [{"column": "age", "operator": "ge", "value": 40}],
                "numerator": ["workers_old"],
                "denominator": ["people_old"],
            },
        ],
        "mode": "ordered",
        "outputs": {
            "flag": "has_job",
            "class": "has_job_class",
            "draw": "has_job_draw",
        },
        **changes,
    }


def _people(seed=3, sources=300, barred=0.1):
    """Two copies of each surveyed person, with their own ids and weights."""
    rng = np.random.default_rng(seed)
    count = 2 * sources
    source = np.repeat(np.arange(sources), 2)
    person = pd.DataFrame(
        {
            "person_id": rng.permutation(count).astype(np.int64) + 1,
            "take_up_seed": derive_transport_seed(source, "test:people"),
            "age": np.repeat(rng.integers(0, 80, sources), 2).astype(np.int64),
            "job_class": np.repeat(
                rng.choice(
                    [1, 2, 3, BARRED],
                    sources,
                    p=[0.2, 0.3, 0.5 - barred, barred],
                ),
                2,
            ).astype(np.int64),
        }
    )
    return person, rng.uniform(0.2, 5, count), source


def _run(person, weights, assignment=None, rows=None):
    return assign_ordered(
        person,
        _assignment() if assignment is None else assignment,
        weights=weights,
        rows=_rows() if rows is None else rows,
    )


def _cells(person):
    age = person["age"].to_numpy()
    return {"young": (age >= 15) & (age < 40), "old": age >= 40}


# ---------------------------------------------------------------------------
# What it chooses
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    mode=st.sampled_from(["ordered", "control"]),
)
def test_property_every_cell_meets_its_quota_within_one_person(seed, mode):
    person, weights, _ = _people(seed)
    table, receipt = _run(person, weights, _assignment(mode=mode))
    flag = table["has_job"].to_numpy()
    for row in receipt["cells"]:
        cell = _cells(person)[row["cell"]]
        wanted = RATES[row["cell"]] * math.fsum(weights[cell])
        got = math.fsum(weights[cell & flag])
        assert row["rate"] == pytest.approx(RATES[row["cell"]])
        assert row["wanted"] == pytest.approx(wanted)
        assert row["got"] == pytest.approx(got)
        assert abs(got - wanted) <= weights[cell].max()
    assert not flag[person["age"] < 15].any()
    assert not flag[person["job_class"] == BARRED].any()


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_property_the_order_is_never_broken(seed):
    person, weights, _ = _people(seed)
    table, _ = _run(person, weights)
    flag = table["has_job"].to_numpy()
    rank = np.empty(len(person), dtype=np.int64)
    # The oracle: class first, then the published draw, then the shared order.
    rank[
        keyed_tie_order(
            table["has_job_draw"].to_numpy(),
            person["person_id"].to_numpy(),
            seed=0,
            salt="xx.has_job",
        )
    ] = np.arange(len(person))
    order = person["job_class"].to_numpy() * len(person) + rank
    for cell in _cells(person).values():
        pool = cell & (person["job_class"] != BARRED).to_numpy()
        if (pool & flag).any() and (pool & ~flag).any():
            assert order[pool & flag].max() < order[pool & ~flag].min()


def test_a_class_is_entered_only_when_the_one_before_is_used_up():
    person, weights, _ = _people()
    flag = _run(person, weights)[0]["has_job"]
    entered = 0
    for cell in _cells(person).values():
        for before, after in ((1, 2), (2, 3)):
            if flag[cell & (person["job_class"] == after)].any():
                entered += 1
                assert flag[cell & (person["job_class"] == before)].all()
    assert entered


def test_shuffled_rows_change_nothing():
    person, weights, _ = _people()
    table, receipt = _run(person, weights)
    shuffle = np.random.default_rng(1).permutation(len(person))
    mixed, mixed_receipt = _run(
        person.iloc[shuffle].reset_index(drop=True), weights[shuffle]
    )
    pd.testing.assert_frame_equal(
        table.set_index("person_id").sort_index(),
        mixed.set_index("person_id").sort_index(),
    )
    assert receipt == mixed_receipt


def test_copies_of_one_person_get_the_same_number_and_others_do_not():
    person, weights, source = _people()
    draws = _run(person, weights)[0]["has_job_draw"].groupby(source)
    assert (draws.nunique() == 1).all()
    assert draws.first().nunique() == len(person) // 2


def test_ties_take_the_keyed_order_and_not_the_row_or_id_order():
    """With one seed for everyone, only the keyed tie order separates them."""
    count = 40
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, count + 1),
            "take_up_seed": np.full(count, 0.5),
            "age": np.full(count, 20),
            "job_class": np.ones(count, dtype=np.int64),
        }
    )
    table, _ = _run(person, np.ones(count))
    ids = person["person_id"].to_numpy()
    expected = keyed_tie_order(np.zeros(count), ids, seed=0, salt="xx.has_job")[:16]
    assert set(np.flatnonzero(table["has_job"])) == set(expected)
    assert set(expected) != set(range(16))


@pytest.mark.parametrize("change", [{"stream": "xx.has_pension"}, {"seed": 1}])
def test_another_stream_or_seed_draws_other_numbers(change):
    person, weights, _ = _people()
    first, _ = _run(person, weights)
    second, _ = _run(person, weights, _assignment(**change))
    draws = first["has_job_draw"], second["has_job_draw"]
    assert (draws[0] != draws[1]).all()
    assert abs(np.corrcoef(*draws)[0, 1]) < 0.2
    assert (first["has_job"] != second["has_job"]).any()


def test_the_control_mode_ignores_classes_but_not_the_bar():
    person, weights, _ = _people(sources=2000)
    ordered, _ = _run(person, weights)
    control, receipt = _run(person, weights, _assignment(mode="control"))
    flag = control["has_job"].to_numpy()
    codes = person["job_class"].to_numpy()
    assert receipt["mode"] == "control"
    assert not flag[codes == BARRED].any()
    cell = _cells(person)["young"]
    shares = [flag[cell & (codes == code)].mean() for code in (1, 2, 3)]
    # 0.41 of everyone is 0.41 / 0.9 of the people who are not barred.
    assert shares == pytest.approx([0.41 / 0.9] * 3, abs=0.08)
    assert ordered["has_job"][cell & (codes == 1)].all()
    # Moving people between open classes changes no control choice.
    moved = person.assign(job_class=np.where(codes == BARRED, BARRED, 1))
    again, _ = _run(moved, weights, _assignment(mode="control"))
    assert (again["has_job"] == control["has_job"]).all()


def test_barred_people_count_towards_the_number_wanted():
    person, weights, _ = _people(barred=0.4)
    _, receipt = _run(person, weights)
    for row in receipt["cells"]:
        open_people = math.fsum(item["available"] for item in row["classes"])
        assert row["barred"] > 0
        assert row["people"] == pytest.approx(open_people + row["barred"])
        assert row["wanted"] == pytest.approx(RATES[row["cell"]] * row["people"])


def test_the_class_output_is_the_class_of_every_eligible_person():
    person, weights, _ = _people()
    table, _ = _run(person, weights)
    eligible = person["age"] >= 15
    expected = person["job_class"].where(eligible, 0)
    assert (table["has_job_class"] == expected).all()


def test_the_receipt_adds_up():
    person, weights, _ = _people()
    table, receipt = _run(person, weights)
    assert [row["cell"] for row in receipt["cells"]] == ["young", "old"]
    assert receipt["cells"][0]["numerator"] == QUARTERS
    rows = 0
    for row in receipt["cells"]:
        assert row["got"] == pytest.approx(
            math.fsum(item["taken"] for item in row["classes"])
        )
        rows += sum(item["rows_taken"] for item in row["classes"])
        cell = _cells(person)[row["cell"]]
        codes, flag = person["job_class"], table["has_job"]
        assert row["rows_barred"] == (cell & (codes == BARRED)).sum()
        for item in row["classes"]:
            members = cell & (codes == item["class"])
            assert item["rows_available"] == members.sum()
            assert item["rows_taken"] == (members & flag).sum()
            assert item["available"] == pytest.approx(weights[members].sum())
            assert item["taken"] == pytest.approx(weights[members & flag].sum())
    assert rows == table["has_job"].sum()


def test_the_nearest_run_is_taken():
    """Weights 3, 3 and 3 with 4 wanted: one person (3) is nearer than two."""
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "take_up_seed": [0.1, 0.2, 0.3],
            "age": 20,
            "job_class": [1, 2, 3],
        }
    )
    values = {**VALUES, **dict.fromkeys(QUARTERS, 400.0), "people_young": 900.0}
    table, _ = _run(person, np.full(3, 3.0), rows=_rows(values))
    assert table["has_job"].tolist() == [True, False, False]
    values.update(dict.fromkeys(QUARTERS, 600.0))
    table, _ = _run(person, np.full(3, 3.0), rows=_rows(values))
    assert table["has_job"].tolist() == [True, True, False]


def test_a_rate_of_one_takes_everyone_and_zero_takes_nobody():
    person, weights, _ = _people(barred=0)
    person["job_class"] = person["job_class"].replace(BARRED, 3)
    values = {**VALUES, **dict.fromkeys(QUARTERS, 1000.0), "workers_old": 0.0}
    table, _ = _run(person, weights, rows=_rows(values))
    cells = _cells(person)
    assert table["has_job"][cells["young"]].all()
    assert not table["has_job"][cells["old"]].any()


# ---------------------------------------------------------------------------
# What it refuses
# ---------------------------------------------------------------------------


def test_a_short_cell_is_named_with_its_shortfall():
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 11),
            "take_up_seed": np.linspace(0, 0.9, 10),
            "age": 50,
            "job_class": [1] * 2 + [BARRED] * 8,
        }
    )
    # 0.25 of 10 people of weight 2 is 5; two people of weight 2 are open.
    for mode in ("ordered", "control"):
        with pytest.raises(ValueError, match=r"cell 'old' runs out.*short by 1\.0"):
            _run(person, np.full(10, 2.0), _assignment(mode=mode))


def test_a_cell_short_by_one_person_in_a_thousand_stops():
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 1001),
            "take_up_seed": np.linspace(0, 0.9, 1000),
            "age": 50,
            "job_class": [1] * 250 + [BARRED] * 750,
        }
    )
    weights = np.ones(1000)
    with pytest.raises(ValueError, match=r"cell 'old' runs out.*short by 1\.0"):
        _run(person, weights, rows=_rows({**VALUES, "workers_old": 251.0}))
    table, _ = _run(person, weights)
    assert table["has_job"].tolist() == [True] * 250 + [False] * 750


def test_rounding_alone_does_not_stop_a_cell():
    """1 of 10 people are open and the rate is 0.1: rounding makes the number
    wanted a hair more than those 1 weigh."""
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 11),
            "take_up_seed": np.linspace(0, 0.9, 10),
            "age": 50,
            "job_class": [1] * 1 + [BARRED] * (10 - 1),
        }
    )
    weights = np.full(10, 0.01)
    rate = 1 / 10
    assert rate * math.fsum(weights) > math.fsum(weights[:1])
    table, _ = _run(person, weights, rows=_rows({**VALUES, "workers_old": rate * 1000}))
    assert table["has_job"].sum() == 1


def test_a_tie_takes_the_shorter_run():
    person = pd.DataFrame(
        {
            "person_id": [1, 2],
            "take_up_seed": [0.1, 0.2],
            "age": 50,
            "job_class": [1, 2],
        }
    )
    # A quarter of two people of weight 2 is 1: nobody and one person are as near.
    table, _ = _run(person, np.full(2, 2.0))
    assert not table["has_job"].any()


def _without(name):
    return {key: value for key, value in VALUES.items() if key != name}


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (_rows(_without(QUARTERS[1])), "'workers_young_q2' is missing"),
        (_rows(_without("people_old")), "'people_old' is missing"),
        (_rows() + _rows({QUARTERS[0]: 1.0}), "'workers_young_q1' is a duplicate"),
        (_rows({**VALUES, QUARTERS[2]: math.nan}), "'workers_young_q3' is not finite"),
        (_rows({**VALUES, "people_old": math.inf}), "'people_old' is not finite"),
        (_rows({**VALUES, "workers_old": -1.0}), "'workers_old' is negative"),
        (_rows({**VALUES, "people_old": 0.0}), "zero denominator"),
        (_rows({**VALUES, "workers_old": 1001.0}), "'old' has a rate above 1"),
        (_rows(**{QUARTERS[3]: "thousands"}), "numerator rows have different units"),
        (_rows(people_old="thousands"), "different units"),
        (_rows(workers_old=""), "states no unit"),
    ],
)
def test_reference_rows_that_cannot_make_a_rate_refuse(rows, message):
    person, weights, _ = _people()
    with pytest.raises(ValueError, match=message):
        _run(person, weights, rows=rows)


def test_a_household_row_refuses():
    person, weights, _ = _people()
    rows = _rows()
    rows[-1].entity = "household"
    with pytest.raises(ValueError, match="does not count persons"):
        _run(person, weights, rows=rows)


def _cell_change(index, **changes):
    assignment = _assignment()
    assignment["cells"][index].update(changes)
    return assignment


@pytest.mark.parametrize(
    ("assignment", "message"),
    [
        (
            _cell_change(
                1, predicates=[{"column": "age", "operator": "ge", "value": 41}]
            ),
            "in no cell",
        ),
        (
            _cell_change(
                1, predicates=[{"column": "age", "operator": "ge", "value": 39}]
            ),
            "in more than one cell",
        ),
        (
            _cell_change(
                0, predicates=[{"column": "age", "operator": "lt", "value": 40}]
            ),
            "that are not eligible",
        ),
        (
            _cell_change(0, numerator=[QUARTERS[0], QUARTERS[0]]),
            "lists duplicate rows",
        ),
        (_cell_change(0, denominator=[]), "non-empty list of references"),
        (_cell_change(0, name="old"), "cell names must be distinct"),
        (
            _cell_change(
                0, predicates=[{"column": "sex", "operator": "eq", "value": 1}]
            ),
            "needs a validated person input",
        ),
        (_assignment(classes=[2, 1, 3]), "ascending integers"),
        (_assignment(classes=[0, 1]), "ascending integers"),
        (_assignment(classes=[1, 2]), r"undeclared classes \[3\]"),
        (_assignment(barred_class=None), r"undeclared classes \[9\]"),
        (_assignment(barred_class=3), "barred_class"),
        (_assignment(mode="random"), "mode must be"),
        (_assignment(seed=True), "seed must be an integer"),
        (_assignment(stream=""), "stream must be non-empty"),
        (_assignment(outputs={"flag": "a"}), "outputs declare"),
        (_assignment(outputs={"flag": "a", "class": "a"}), "must be distinct"),
        (_assignment(outputs={"flag": "age", "class": "a"}), "already exist"),
        (_assignment(class_column="missing"), "class column"),
        (_assignment(seed_column="missing"), "seed column"),
        ({**_assignment(), "extra": 1}, "declares exactly"),
    ],
)
def test_declarations_that_do_not_fit_refuse(assignment, message):
    person, weights, _ = _people()
    with pytest.raises(ValueError, match=message):
        _run(person, weights, assignment)


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("job_class", 1.0, "integer class"),
        ("job_class", True, "integer class"),
        ("age", -1, "outside its declared domain"),
        ("age", np.nan, "missing values"),
        ("take_up_seed", np.nan, r"\[0, 1\)"),
        ("person_id", 1, "name each record once"),
    ],
)
def test_person_columns_that_cannot_be_read_refuse(column, values, message):
    person, weights, _ = _people()
    with pytest.raises(ValueError, match=message):
        _run(person.assign(**{column: values}), weights)


def test_a_missing_class_refuses_only_for_an_eligible_person():
    person, weights, _ = _people()
    codes = person["job_class"].astype("Int64")
    young = person["age"] < 15
    _run(person.assign(job_class=codes.mask(young)), weights)
    with pytest.raises(ValueError, match="for every eligible person"):
        _run(person.assign(job_class=codes.mask(~young)), weights)


@pytest.mark.parametrize("bad", [math.nan, -1.0])
def test_weights_that_cannot_be_summed_refuse(bad):
    person, weights, _ = _people()
    weights[0] = bad
    with pytest.raises(ValueError, match="finite and non-negative"):
        _run(person, weights)


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------


def _surface(root) -> ArtifactValue:
    document = reference_document(
        [reference_row(name, entity="person", measure="people") for name in VALUES]
    )
    facts = write_facts(
        root / "facts.jsonl",
        [toy_fact(name, value, entity="person") for name, value in VALUES.items()],
    )
    payload, _ = compile_target_surface(
        facts, document, country=COUNTRY, references_sha256=digest(document)
    )
    return ArtifactValue(
        payload, TARGET_SURFACE_TYPE, "a" * 64, "b" * 64, NumericScope()
    )


OUTPUTS = (
    Owned("person", "has_job", "bool"),
    Owned("person", "has_job_class", "int64"),
    Owned("person", "has_job_draw", "float64"),
)


def _context(root, assignment, outputs=OUTPUTS, extra=(), artifacts=None):
    person, weights, _ = _people()
    extras = {name: 1.0 for name in extra}
    person = person.assign(person_household_id=person["person_id"], **extras)
    ids = person["person_id"].to_numpy()
    frame = Frame(
        {"person": person, "household": pd.DataFrame({"household_id": np.sort(ids)})},
        EntitySchema(group_entities=("household",)),
        {"household": Weights(weights[np.argsort(ids)], WeightKind.DESIGN)},
    )
    node = Node(
        "toy.has_job",
        ASSIGN_ORDERED_REF,
        inputs=(Slice("person", ("take_up_seed", "age", "job_class", *extra)),),
        outputs=outputs,
        params={
            "assignment": canonical_text(assignment),
            "assignment_sha256": digest(assignment),
        },
        artifact_inputs=(
            ArtifactInput("surface", "toy.facts", "surface", TARGET_SURFACE_TYPE),
        ),
    )
    artifacts = {"surface": _surface(root)} if artifacts is None else artifacts
    return _project_context(
        node,
        Population.from_frame(frame, "toy.population"),
        key="0" * 64,
        sources={},
        tolerances={},
        numerics={},
        artifacts=artifacts,
    )


def test_the_kernel_reads_its_rates_from_the_compiled_surface(tmp_path):
    result = TAKEUP_ASSIGN_ORDERED.run(_context(tmp_path, _assignment()))
    person, weights, _ = _people()
    table, receipt = _run(person, weights)
    assert result.receipt == receipt
    assert set(result.columns) == {("person", item.column) for item in OUTPUTS}
    for item in OUTPUTS:
        column = result.columns["person", item.column]
        assert str(column.dtype) == item.dtype
        assert column.index.tolist() == person["person_id"].tolist()
        assert column.tolist() == table[item.column].tolist()


def test_the_draw_column_is_optional(tmp_path):
    assignment = _assignment(outputs={"flag": "has_job", "class": "has_job_class"})
    result = TAKEUP_ASSIGN_ORDERED.run(_context(tmp_path, assignment, OUTPUTS[:2]))
    assert set(result.columns) == {("person", item.column) for item in OUTPUTS[:2]}


def test_the_node_must_own_its_outputs_and_read_a_surface(tmp_path):
    with pytest.raises(ValueError, match="own exactly"):
        TAKEUP_ASSIGN_ORDERED.run(_context(tmp_path, _assignment(), OUTPUTS[:2]))
    with pytest.raises(ValueError, match="typed target surface"):
        TAKEUP_ASSIGN_ORDERED.run(_context(tmp_path, _assignment(), artifacts={}))


def test_doubling_an_amount_changes_no_choice(tmp_path):
    """No amount is an input: an amount column beside the inputs is not read."""
    context = _context(tmp_path, _assignment(), extra=("employment_income",))
    first = TAKEUP_ASSIGN_ORDERED.run(context)
    context.tables["person"]["employment_income"] *= 2
    second = TAKEUP_ASSIGN_ORDERED.run(context)
    assert first.receipt == second.receipt
    for key, column in first.columns.items():
        pd.testing.assert_series_equal(column, second.columns[key])


def test_the_run_leaves_the_declaration_and_the_table_alone():
    person, weights, _ = _people()
    before, assignment = person.copy(deep=True), _assignment()
    declared = copy.deepcopy(assignment)
    _run(person, weights, assignment)
    pd.testing.assert_frame_equal(person, before)
    assert assignment == declared


def test_the_kernel_is_registered_and_allowed_in_a_skeleton():
    registry = register_transport_population_kernels(KernelRegistry())
    assert registry.get(ASSIGN_ORDERED_REF) is TAKEUP_ASSIGN_ORDERED
    assert ASSIGN_ORDERED_REF in compose.SKELETON_KERNELS
    assert TAKEUP_ASSIGN_ORDERED.capabilities.seed_source is SeedSource.KEYED
