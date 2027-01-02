"""Two corrections for Belgium's self-employed people.

Contributions are charged on income after contributions, and people with a low
self-employment income get the article 289ter credit. The packaged nodes run through
the real kernels here. CI has no rules engine, so small stand-ins take its place:
test_support/microcosm_build/be_income_engines.py says how they behave.
test_be_work_income.py runs the same nodes on the real engine, where it is installed.

Two readers worked every amount in the two tables by hand, separately.
"""

import json
import re
import tarfile
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.frame.adapters.axiom_input_surface import load_axiom_input_surface
from test_support.microcosm_build import be_income_engines as income
from test_support.microcosm_build.be_income_engines import (
    nodes_by_id,
    run_node,
    run_rules,
    stand_ins,
    supply,
)
from test_support.microcosm_build.be_pay_off import serve, turn_pay_off
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder

FIXTURES = paths_for("microcosm-build").tests / "fixtures"
SURFACE = paths_for("microcosm-frame").tests / "fixtures/axiom_input_surfaces/be.json"
READ = builder.read
A = ("11001", "BE2")  # Aartselaar
PERSON = "person"
ACTIVITY = income.ACTIVITY
CORRECTION_NODES = (
    builder.COSTS_NODE,
    builder.CREDIT_INCOME_NODE,
    builder.CREDIT_INPUT_NODE,
    builder.BEFORE_CORRECTIONS_NODE,
)

#: Age, pay, profit, starter; contributions before and after the correction.
CONTRIBUTIONS = {
    "45,000": ((40, 0, 45_000, False), 9_225.00, 7_655.60),
    "8,000, pensioner": ((66, 0, 8_000, False), 1_176.00, 1_025.28),
    "23,949.38": ((40, 0, 23_949.38, False), 4_909.62, 4_074.38),
    "18,000, main minimum": ((40, 0, 18_000, False), 3_690.00, 3_486.82),
    "21,000, just above it": ((40, 0, 21_000, False), 4_305.00, 3_572.61),
    "100,000, second band": ((40, 0, 100_000, False), 18_816.57, 16_482.63),
    "125,000, near the ceiling": ((40, 0, 125_000, False), 19_983.13, 19_583.54),
    "140,000, above it": ((40, 0, 140_000, False), 19_983.13, 19_983.13),
    "9,000, starter": ((40, 0, 9_000, True), 1_845.00, 1_800.61),
    "12,000, starter": ((40, 0, 12_000, True), 2_460.00, 2_041.49),
    "20,000, with pay": ((40, 30_000, 20_000, False), 4_100.00, 3_402.49),
    "2,000, with pay": ((40, 30_000, 2_000, False), 410.00, 0),
    "2,300, with pay": ((40, 30_000, 2_300, False), 471.50, 391.29),
    # Zero because the flags call a person without profit secondary. The main
    # tariff would charge the minimum.
    "nothing": ((40, 0, 0, False), 0, 0),
    "a loss": ((40, 0, -5_000, False), 0, 0),
}
#: Profit and the communal rate; net income, tax before the credit, the credit, the
#: final tax, and the final tax before both corrections. Flanders, aged 40, no pay.
TAX = {
    (45_000, 0.07): (37_344.40, 10_902.75, 0, 10_902.75, 10_147.08),
    (23_949.38, 0.07): (19_875.00, 2_968.72, 880.00, 2_088.72, 2_611.23),
    (30_000, 0.0717): (24_896.27, 5_125.95, 472.70, 4_653.25, 4_677.44),
    (15_000, 0.0717): (11_513.18, 161.61, 880.00, -718.39, 161.61),
}


@pytest.fixture(scope="module")
def documents():
    """The packaged files that the nodes read. Every test that changes one copies it."""
    names = (
        builder.RULES_BINDINGS,
        builder.CLOSURE,
        "concept_mapping",
        "transport_graph",
    )
    return {f"{name}.json": READ(name) for name in names}


def test_starter_and_student_limits_before_and_after_contributions(documents):
    entries = documents[f"{builder.CLOSURE}.json"]["entries"]
    for path in (builder.SELF_EMPLOYED_PATH, builder.TAX_PATH):
        rows = {row["input"]: row for row in entries if row["rulespec_path"] == path}
        index = rows[income.INDEX]["value"]
        minimum = income.LAW["main_minimum"] * index
        rate = income.RATES["first"]
        profit = minimum * (1 + rate)
        for name in (income.STARTER, "belgium_self_employed_is_student"):
            reason = rows[name]["reason"]
            assert f"EUR {profit:,.2f} before contributions" in reason
            assert f"EUR {minimum:,.2f} after contributions" in reason
            assert f"{rate:.1%}" in reason
        secondary = income.LAW["secondary_threshold"] * index
        student = rows["belgium_self_employed_is_student"]["reason"]
        assert f"EUR {secondary:,.2f} after contributions" in student
        assert f"EUR {secondary * (1 + rate):,.2f} before contributions" in student


def _run(documents, rows, *, communal=None, engines=None, receipt=None, starter=None):
    """People through the packaged nodes. rows: age, pay, profit."""
    tables = supply(
        [(age, pay, profit, 0, *A) for age, pay, profit in rows],
        documents,
        receipt or "all_past_pension_age",
    )
    if communal is not None:
        tables[PERSON][builder.COMMUNAL_RATE] = communal
    if starter is not None:
        tables[PERSON][income.STARTER] = starter
    receipts = run_rules(tables, documents, engines or stand_ins())
    return tables[PERSON], receipts


def _run_contributions(documents):
    people = [person for person, _, _ in CONTRIBUTIONS.values()]
    # The build marks nobody as a starter, so this sets the input by hand.
    return _run(
        documents,
        [person[:3] for person in people],
        starter=[person[3] for person in people],
    )[0]


def _run_tax(documents):
    return _run(
        documents,
        [(40, 0, profit) for profit, _ in TAX],
        communal=[rate for _, rate in TAX],
    )[0]


def test_contributions_come_off_their_own_base(documents):
    person = _run_contributions(documents)
    old, new = np.array([row[1:] for row in CONTRIBUTIONS.values()]).T
    assert person[builder.CONTRIBUTION_BEFORE].to_numpy() == pytest.approx(
        old, abs=0.005
    )
    assert person[builder.SELF_EMPLOYED].to_numpy() == pytest.approx(new, abs=0.006)
    charged = person[builder.SELF_EMPLOYED] > 0
    gap = person[builder.COSTS] - person[builder.SELF_EMPLOYED]
    assert gap[charged].abs().max() < 0.002


def test_tax_and_credit_follow_the_table(documents):
    person = _run_tax(documents)
    actual = person[
        [
            ACTIVITY,
            builder.TAX_BEFORE_CREDIT,
            builder.CREDIT,
            builder.FINAL_TAX,
            builder.TAX_BEFORE,
        ]
    ]
    assert actual.to_numpy() == pytest.approx(np.array(list(TAX.values())), abs=0.006)
    np.testing.assert_array_equal(person[builder.CREDIT_INPUT], person[builder.CREDIT])
    # The build uses proven costs, so the standard expenses decide nothing.
    assert person[income.PROVEN].all()
    assert not person[income.PROVEN_COSTS].any()


def test_the_solver_runs_a_fixed_number_of_times(documents):
    engines = stand_ins()
    nodes = nodes_by_id(documents)
    tables = supply([(40, 0, 45_000, 0, *A), (40, 0, 0, 0, *A)], documents)
    receipt = run_node(nodes[builder.COSTS_NODE], tables, documents, engines)
    # 25 halvings, both ends and one last check.
    assert receipt["evaluations"] == 28
    assert engines[builder.CONTRIBUTION_RULE].calls == 28


def test_tax_takes_the_same_contributions_off_once(documents):
    for person in (_run_contributions(documents), _run_tax(documents)):
        expected = person[income.PROFIT] - person[builder.SELF_EMPLOYED]
        assert person[ACTIVITY].to_numpy() == pytest.approx(
            expected.to_numpy(), abs=0.01
        )
    # Not 35,775.00, with the old contributions, nor 29,688.80, with them off twice.
    assert person[ACTIVITY].iloc[0] == pytest.approx(37_344.40, abs=0.005)


def test_just_above_a_threshold_nothing_is_charged(documents):
    profits = [1_881.75, 1_881.77, 2_267.51, 2_267.53]
    person, _ = _run(documents, [(40, 30_000, profit) for profit in profits])
    paid = person[builder.SELF_EMPLOYED]
    assert list(paid > 0) == [False, False, False, True]
    assert paid.iloc[3] == pytest.approx(385.76, abs=0.01)
    assert list(person[ACTIVITY][:3]) == profits[:3]
    # The solver keeps costs that put the base just under the threshold.
    assert list(person[builder.COSTS] > 0) == [False, True, True, True]


def test_just_above_the_pensioner_threshold_nothing_is_charged(documents):
    profits = [3_763.50, 3_763.52, 4_316.74, 4_316.76]
    person, _ = _run(documents, [(66, 0, profit) for profit in profits])
    assert list(person[builder.SELF_EMPLOYED] > 0) == [False, False, False, True]


def test_an_answer_above_the_range_is_refused(documents):
    engines = stand_ins()
    engines[builder.CONTRIBUTION_RULE].work_out = lambda person: {
        builder.SELF_EMPLOYED: np.full(len(person), 40_000.0)
    }
    with pytest.raises(ValueError, match="upper endpoint has a positive residual"):
        _run(documents, [(40, 0, 45_000)], engines=engines)


def test_the_credit_reaches_its_whole_shape(documents):
    shape = {6_550: 0, 7_645: 440, 8_740: 880, 21_860: 880, 25_140: 440, 28_420: 0}
    tables = supply([(40, 0, 20_000, 0, *A)] * len(shape), documents)
    tables[PERSON] = tables[PERSON].assign(
        **{name: [float(value) for value in shape] for name in income.CREDIT_INCOMES}
    )
    row = nodes_by_id(documents)["be.rules.low_income_credit"]
    run_node(row, tables, documents, stand_ins())
    assert list(tables[PERSON][builder.CREDIT]) == pytest.approx(list(shape.values()))


def test_who_gets_the_credit(documents):
    # Each would have an activity income between 8,740 and 21,860.
    people = {
        "main activity": (40, 0, 20_000),
        "with pay": (40, 1_000, 20_000),
        "a loss": (40, 0, -5_000),
        "aged 17": (17, 0, 20_000),
        "aged 18": (18, 0, 20_000),
        "past pension age": (66, 0, 20_000),
    }
    for receipt in ("all_past_pension_age", "none"):
        person, _ = _run(documents, list(people.values()), receipt=receipt)
        expected = [name in ("main activity", "aged 18") for name in people]
        assert list(person[builder.CREDIT_CONDITIONS]) == expected
        assert list(person[builder.CREDIT] > 0) == expected


@pytest.mark.parametrize("path", builder.CORRECTED_RULES)
@pytest.mark.parametrize("change", ["hash", "missing"])
def test_a_changed_rule_is_refused(monkeypatch, tmp_path, path, change):
    bindings = READ(builder.RULES_BINDINGS)
    (row,) = (item for item in bindings["bindings"] if item["rulespec_path"] == path)
    if change == "hash":
        row["sha256"] = "0" * 64
        message = f"{re.escape(path)}: The rule has changed. Check whether it now takes"
    else:
        bindings["bindings"].remove(row)
        message = f"Pay is on, but no binding names .*{re.escape(path)}"
    serve(monkeypatch, tmp_path, {builder.RULES_BINDINGS: bindings})
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_the_hashes_are_the_archives_own():
    with tarfile.open(FIXTURES / "be_rulespec_bound_modules.tar.gz") as archive:
        for path, digest in builder.CORRECTED_RULES.items():
            assert sha256(archive.extractfile(path).read()).hexdigest() == digest


def test_with_pay_off_the_builder_still_runs(monkeypatch, tmp_path):
    turn_pay_off(monkeypatch, tmp_path)
    nodes = nodes_by_id(builder.documents())
    assert nodes.keys().isdisjoint([*CORRECTION_NODES, "be.rules.low_income_credit"])


def test_the_unreached_inputs_match_the_formulas():
    """Every input that no formula behind the credit names, on any branch."""
    (binding,) = (
        row
        for row in READ(builder.RULES_BINDINGS)["bindings"]
        if row["id"] == builder.CREDIT_RULE
    )
    path = binding["rulespec_path"]
    with tarfile.open(FIXTURES / "be_rulespec_bound_modules.tar.gz") as archive:
        module = yaml.safe_load(archive.extractfile(path).read())
    assert "imports" not in module
    rules = {rule["name"]: rule for rule in module["rules"]}
    named, waiting = set(), list(binding["variables"])
    while waiting:
        for version in rules[waiting.pop()]["versions"]:
            words = set(re.findall(r"[A-Za-z_]\w*", str(version["formula"])))
            waiting += [name for name in words - named if name in rules]
            named |= words
    roots = set(load_axiom_input_surface(SURFACE).modules[path].inputs["Person"])
    unreached = binding["unreached_roots"]["names"]
    assert unreached == sorted(roots - named)
    assert (len(roots), len(unreached)) == (42, 36)
    closed = builder.person_inputs(READ(builder.CLOSURE), path)
    assert closed == roots & named


def _check(graph, released=True):
    builder.check_correction_nodes(
        graph, released, READ(builder.RULES_BINDINGS), READ(builder.CLOSURE)
    )


HELD = [
    builder.COSTS,
    *builder.CREDIT_INCOME,
    builder.CREDIT,
    builder.CREDIT_INPUT,
    builder.CONTRIBUTION_BEFORE,
    builder.TAX_BEFORE,
]


@pytest.mark.parametrize("column", HELD)
def test_no_other_node_reads_the_corrected_columns(documents, column):
    graph = deepcopy(documents["transport_graph.json"])
    _check(graph)
    reader = builder.node(
        "toy.reader",
        "transport.group_columns@1",
        population=builder.FAMILY_BENEFITS,
        inputs=[builder.slice_(PERSON, [column])],
    )
    graph["nodes"].append(reader)
    with pytest.raises(ValueError, match=f"be.toy.reader must not read {column}"):
        _check(graph)
    # Nor may a comparison, the battery or the export.
    graph["nodes"].remove(reader)
    for name in ("be.gates.terminal", "be.export.prepare"):
        changed = deepcopy(graph)
        inputs = nodes_by_id({"transport_graph.json": changed})[name]["inputs"]
        next(item for item in inputs if item["entity"] == PERSON)["columns"].append(
            column
        )
        with pytest.raises(ValueError, match=f"{name} must not read {column}"):
            _check(changed)


@pytest.mark.parametrize("column", HELD)
def test_each_corrected_column_has_one_writer(documents, column):
    graph = deepcopy(documents["transport_graph.json"])
    graph["nodes"].append(
        builder.node(
            "toy.writer",
            "transport.group_columns@1",
            population=builder.FAMILY_BENEFITS,
            outputs=[builder.owned(PERSON, column, "float64")],
        )
    )
    with pytest.raises(ValueError, match=f"be.toy.writer must not write {column}"):
        _check(graph)


@pytest.mark.parametrize("name", CORRECTION_NODES)
def test_the_correction_nodes_are_all_there_or_none(documents, name):
    graph = documents["transport_graph.json"]
    message = "correction nodes must be exactly what the builder makes"
    missing = {
        **graph,
        "nodes": [row for row in graph["nodes"] if row["id"] != name],
    }
    changed, twice = deepcopy(graph), deepcopy(graph)
    row = nodes_by_id({"transport_graph.json": changed})[name]
    row["population"] = builder.TERMINAL
    twice["nodes"].append(nodes_by_id(documents)[name])
    for wrong in (missing, changed, twice):
        with pytest.raises(ValueError, match=message):
            _check(wrong)
    alone = {**graph, "nodes": [nodes_by_id(documents)[name]]}
    with pytest.raises(ValueError, match=message):
        _check(alone, released=False)
    _check({**graph, "nodes": []}, released=False)


def test_only_the_exact_copy_may_read_the_credit(documents):
    changed = deepcopy(documents)
    parts = [
        changed[f"{name}.json"]
        for name in ("transport_graph", builder.RULES_BINDINGS, builder.CLOSURE)
    ]
    builder.validate_other_bindings(*parts)
    row = nodes_by_id(changed)[builder.CREDIT_INPUT_NODE]
    row["citation"] = "changed"
    with pytest.raises(ValueError, match=f"{builder.CREDIT_INPUT_NODE} must not read"):
        builder.validate_other_bindings(*parts)


def _numbers(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return set()
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return set().union(*map(_numbers, value))
    return {float(value)} if type(value) in (int, float) else set()


def test_the_solver_has_no_ceiling_of_its_own(documents):
    """Every Belgian amount comes from the rules. The nodes hold none."""
    nodes = nodes_by_id(documents)
    own = {-1.0, 0.0, 0.001, 1.0, 25.0, 32_768.0}
    names = (*CORRECTION_NODES, "be.rules.low_income_credit")
    held = set().union(*(_numbers(nodes[name]["params"]) for name in names))
    assert held <= own
    index = 4.639439281617473
    law = {
        *income.RATES.values(),
        *income.LAW.values(),
        *(round(amount * index, 2) for amount in income.LAW.values()),
        *(number for bracket in income.BRACKETS for number in bracket if number),
        income.TAX_FREE,
        income.FEDERAL_SHARE,
        *(6_550, 8_740, 21_860, 28_420, 880, 400, 970),
    }
    assert not held & law
    # The highest contributions in 2025, which the range must hold.
    assert 19_983.13 < builder.COSTS_RANGE[1]


#: Income before contributions with no consistent answer, from the threshold up to
#: the threshold over one less the rate.
NO_ANSWER = {
    "secondary": (1_881.76, 2_267.52),
    "pensioner": (3_763.51, 4_316.75),
}
TARIFFS = {
    "main": {},
    "starter": {income.STARTER: True},
    "secondary": {builder.SECONDARY: True},
    "pensioner": {builder.PENSION_AGE: True, builder.RECEIPT: True},
}


@settings(max_examples=60, deadline=None)
@given(
    profits=st.lists(
        st.floats(0, 250_000) | st.floats(1_500, 5_000), min_size=1, max_size=8
    )
)
def test_costs_equal_contributions_or_no_answer_exists(documents, profits):
    tables = income.people([(40, 0, 0, 0, *A)] * (len(profits) * len(TARIFFS)))
    person = tables[PERSON]
    tariffs = [name for name in TARIFFS for _ in profits]
    row = nodes_by_id(documents)[builder.COSTS_NODE]
    for name in row["inputs"][0]["columns"]:
        person[name] = [TARIFFS[tariff].get(name, False) for tariff in tariffs]
    person[income.PROFIT] = profits * len(TARIFFS)
    person[income.INDEX] = 4.639439281617473
    run_node(row, tables, documents, stand_ins())
    person = tables[PERSON]
    paid = income.contributions(person)
    for tariff, profit, costs, amount in zip(
        tariffs, person[income.PROFIT], person[builder.COSTS], paid, strict=True
    ):
        if abs(costs - amount) <= 0.002:
            continue
        assert amount == 0
        low, high = NO_ANSWER[tariff]
        # The limits are rounded to the cent.
        assert low - 0.01 <= profit <= high + 0.01
