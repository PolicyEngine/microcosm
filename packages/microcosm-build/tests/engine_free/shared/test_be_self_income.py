"""Belgian income maps on invented people and weights."""

import hashlib
import json
import tarfile
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from microcosm.build.ledger_targets import compile_ledger_target_references
from microcosm.build.reference_profiles import reference_document_sha256
from microcosm.build.transport.compose import (
    TransportGraphConfig,
    compose_transport_graph,
)
from microcosm.build.transport.target_kernels import (
    TARGET_SURFACE_TYPE,
    encode_target_surface,
    parse_reference_document,
)
from microcosm.frame.transport import derive_transport_seed
from microcosm.graph import Owned, compile_graph
from microcosm.graph.kernel import ArtifactValue, NumericScope
from test_support.microcosm_build import be_income_engines as engine
from test_support.microcosm_build import be_pensions_on as pensions
from test_support.microcosm_build import be_self_employment_on as on
from test_support.microcosm_build.be_self_employment_facts import self_facts
from test_support.paths import paths_for
from tools import build_be_transport_graph as b
from tools import generate_be_target_references as gen
from tools import report_be_self_employment as report
from tools import report_be_work_income as work


def compose(served, made):
    """Declare the synthetic CREATE columns in memory."""
    spec = pensions.spec_with(served, made)
    rows = made["transport_graph.json"]["nodes"]
    made_here = {
        (o["entity"], o["column"])
        for r in rows
        for o in r.get("outputs", ())
        if not o.get("rewrite")
    }
    reads = {
        (i["entity"], c)
        for r in rows
        for i in r.get("inputs", ())
        for c in i["columns"]
    }
    types = {
        "age": "int64",
        "sex": "string",
        "education_enrollment": "string",
        "has_disability": "bool",
        "partner_person_id": "Int64",
        "parent_1_person_id": "Int64",
        "parent_2_person_id": "Int64",
        "source_household_id": "string",
        "family_benefit_unit_head_person_id": "int64",
        "labour_force_status": "string",
        "enrolled_full_time": "bool",
        "weeks_looking_for_work": "int64",
        b.PENSION_RECORD: "string",
    }
    bindings = spec["resources"]["axiom_rules_bindings"]["bindings"]
    return compose_transport_graph(
        spec,
        TransportGraphConfig(
            engine_refs={r["id"]: f"test:{r['id']}" for r in bindings},
            create_outputs=tuple(
                Owned(entity, name, types.get(name, "float64"))
                for entity, name in sorted(reads - made_here)
            ),
        ),
    )


@pytest.fixture(scope="module")
def income(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        served = on.turn_income_on(patch, tmp_path_factory.mktemp("maps"))
        made = b.documents()
        graph = compose(served, made)
    return served, made, graph


def test_income_graph(income):
    _, made, graph = income
    order = list(compile_graph(graph).order)
    chain = [
        "be.self.order",
        "be.self.side_map",
        "be.self.net",
        "be.self.contribution",
        "be.self.gross",
        b.COSTS_NODE,
    ]
    assert [name for name in order if name in chain] == chain
    assert "be.work.flags" in order[: order.index("be.self.contribution")]
    assert b.NO_SELF_EMPLOYMENT_NODE not in order
    assert b.GROSS_INCOME not in [
        o["column"] for o in engine.nodes_by_id(made)["be.encode.work"]["outputs"]
    ]


@pytest.fixture(scope="module")
def surface():
    rows = on.income_rows()
    document = {
        "country": "be",
        "schema_version": 2,
        "target_references": rows,
        "hierarchy": gen._hierarchy(rows, gen.SELF_LABELS),
    }
    parsed = parse_reference_document(document, country="be")
    facts = self_facts()
    payload = encode_target_surface(
        compile_ledger_target_references(facts, parsed, country="be"),
        parsed,
        references_sha256=reference_document_sha256(document),
        facts={
            "facts_sha256": "0" * 64,
            "manifest_sha256": "1" * 64,
            "n_facts": len(facts),
        },
    )
    return ArtifactValue(
        payload, TARGET_SURFACE_TYPE, "0" * 64, "1" * 64, NumericScope()
    )


def workers(main, side):
    """Both main components, employees and a child without a job."""
    count = 2 * main + side + 1
    ids = np.arange(1, count + 1)
    first = np.r_[
        np.arange(1, main + 1), np.zeros(main, int), np.arange(1, side + 1), 100
    ]
    return pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_family_benefit_unit_id": ids,
            "take_up_seed": derive_transport_seed(ids, "be:takeup:v0"),
            "age": np.where(ids >= count - 1, 17, 18),
            b.JOB_FLAG: (ids > 2 * main) & (ids < count),
            b.MAIN_WORK_FLAG: ids <= 2 * main,
            b.PROFIT_CENTS[0]: first,
            b.PROFIT_CENTS[1]: 0,
            b.MAIN_MAP: 0.0,
            b.SIDE_MAP: 0.0,
        }
    )


def mapped(graph, surface, person, weights):
    for name in ("draw", "order", "map", "side_map", "net"):
        person, _ = pensions.run_node(
            graph.node(f"be.self.{name}"), person, weights, surface
        )
    return person


def test_profit_components_and_sum(income, surface):
    person = workers(20, 10)
    person.loc[40:43, b.PROFIT_CENTS[0]] = [-1, 7, 0, 9]
    person.loc[40:43, b.PROFIT_CENTS[1]] = [0, -7, 0, -8]
    result = mapped(income[2], surface, person, np.ones(len(person)))
    assert result[b.SIDE_WORK_FLAG][40:44].tolist() == [True, True, False, True]
    assert result[b.SIDE_ORDER][40:44].tolist() == [
        b.SIDE_OFFSET - 1,
        b.SIDE_OFFSET,
        0,
        b.SIDE_OFFSET + 1,
    ]
    assert result[b.NET_INCOME][40] == result[b.NET_INCOME][50] == 0
    assert result[b.SIDE_WORK_FLAG][49]
    assert result[b.NET_INCOME][49] > 0


def test_zero_band_capacity(income, surface):
    person = workers(0, 2)
    person.loc[0, b.PROFIT_CENTS[0]] = -1
    exact = mapped(income[2], surface, person, [73229, 224962 - 73229, 1])
    assert exact[b.NET_INCOME][0] == 0
    with pytest.raises(ValueError, match="capacity"):
        mapped(income[2], surface, person, [73230, 224962 - 73230, 1])


def test_classes_by_component(income, surface):
    person = workers(200, 200)
    weights = np.ones(len(person))
    result = mapped(income[2], surface, person, weights)
    positive, random = np.split(result[b.MAIN_MAP][:400].to_numpy(), 2)
    np.testing.assert_array_equal(positive, np.sort(random))
    for activity, column, key, groups in (
        ("main", b.MAIN_MAP, b.MAIN_ORDER, result[b.MAIN_COMPONENT]),
        ("side", b.SIDE_MAP, b.SIDE_ORDER, None),
    ):
        np.testing.assert_allclose(
            result[column],
            report._map(result[key], weights, activity, groups),
            rtol=1e-12,
        )
    assert positive.min() <= 0.004 and positive.max() > 101893
    person.loc[0:1, b.PROFIT_CENTS[0]] = 1
    weights[:2] = [0.5, 1.5]
    result = mapped(income[2], surface, person, weights)
    assert (
        result[b.MAIN_MAP][0]
        == result[b.MAIN_MAP][1]
        == pytest.approx(0.004 / 200 / (37104 / 701178))
    )
    shuffled = person.sample(frac=1, random_state=2)
    second = mapped(income[2], surface, shuffled, weights[shuffled.index])
    pd.testing.assert_frame_equal(result, second.sort_index())


def test_zero_upper_edge():
    above = np.nextafter(0.004, 1)
    tables = engine.people([(18, 0, 0, 0, "21001", "BE1")] * 4)
    tables["person"] = tables["person"].assign(
        **{b.MAIN_MAP: [0.004, above, 0, 0], b.SIDE_MAP: [0, 0, 0.004, above]}
    )
    engine.run_node(b.net_income_node(), tables, {})
    assert tables["person"][b.NET_INCOME].tolist() == [0, above, 0, above]


def test_who_unchanged_byte_for_byte(monkeypatch, tmp_path):
    served = on.turn_self_employment_on(monkeypatch, tmp_path)
    who = b.documents()
    original = json.dumps(who, indent=2, ensure_ascii=False).encode()
    # All documents on main at 43c80b5f7 (microcosm#2452), before the income step.
    assert (
        hashlib.sha256(original).hexdigest()
        == "5d3f80ab1b831326b1dd7ddca3490628a9ad44090e334678b3c6f5c90243e795"
    )
    served[b.CLOSURE] = who["axiom_input_closure.json"]
    served[b.SELF_BANDS_NAME] = gen.self_employment_bands_document()
    rows = on.income_rows()
    on.add_rows(served, rows)
    made = b.documents()
    served[b.CLOSURE] = made["axiom_input_closure.json"]
    on.park(served, rows)
    assert json.dumps(b.documents(), indent=2, ensure_ascii=False).encode() == original


@pytest.mark.parametrize(
    "options", [{}, {"pensions": True}, {"pensions": True, "amounts": True}]
)
def test_self_employment_all_pension_states(monkeypatch, tmp_path, options):
    monkeypatch.setattr(gen, "SPLIT_MOTHERS", True)
    served = on.turn_income_on(monkeypatch, tmp_path, **options)
    made = b.documents()
    compiled = compile_graph(compose(served, made))
    assert "be.jobs.choose_women" in compiled.order
    writers = [
        r["id"]
        for r in made["transport_graph.json"]["nodes"]
        for o in r.get("outputs", ())
        if o["column"] == b.HAS_PROFIT
    ]
    assert writers == ([b.GROSS_NODE] if options.get("amounts") else [])
    # Reuse the validated documents for the scenario replacements.
    monkeypatch.setattr(b, "documents", lambda: deepcopy(made))
    runs = ["no_pension_receipt"]
    if options:
        runs.append("receipt_by_age")
    if options.get("amounts"):
        runs.append("pension_credits_off")
    for name in runs:
        other = b.run_documents(name)
        assert (
            engine.nodes_by_id(other)[b.GROSS_NODE]
            == engine.nodes_by_id(made)[b.GROSS_NODE]
        )
    for name in b.JOB_RUNS:
        assert (
            engine.nodes_by_id(b.job_run_documents(name))[b.GROSS_NODE]
            == engine.nodes_by_id(made)[b.GROSS_NODE]
        )


def test_income_draw_cannot_change_work_or_weights(monkeypatch, tmp_path, income):
    on.turn_self_employment_on(monkeypatch, tmp_path)
    who = b.documents()
    before, after = map(engine.nodes_by_id, (who, income[1]))
    for name in [
        *on.JOB_NODES,
        "be.self.choose",
        "be.targets.problem",
        "be.calibrate",
        *(name for name in before if name.startswith("be.unemployment.")),
    ]:
        assert before[name] == after[name]
    first, second = on.country(), on.country()
    weights = np.linspace(1, 1.01, len(first["person"]))
    original = weights.tobytes()
    for docs, tables in ((who, first), (income[1], second)):
        on.who_works(docs["transport_graph.json"], tables, weights=weights)
        for row in docs["transport_graph.json"]["nodes"]:
            if not row["id"].startswith("be.unemployment."):
                continue
            if row["kernel"] == "takeup.assign_ordered@1":
                on.run_draw(row, tables, {row["id"]: 0.01}, weights)
            else:
                engine.run_node(row, tables, {})
    assert first["person"][b.UNEMPLOYMENT_FLAG].any()
    pd.testing.assert_frame_equal(
        first["person"], second["person"][first["person"].columns]
    )
    assert weights.tobytes() == original
    before_fit = b.calibration_ancestors(income[1]["transport_graph.json"])
    assert not set(b.INCOME_COLUMNS).intersection(
        name
        for row in after.values()
        if row["id"] in before_fit
        for _, name in b.cells_read(row)
    )


def test_only_the_contribution_node_reads_both_flags(income):
    served, made, _ = income
    closure = made["axiom_input_closure.json"]
    graph = deepcopy(made["transport_graph.json"])
    row = next(r for r in graph["nodes"] if r["id"] == "be.self.contribution")
    assert {"person"} == {entity for entity, _ in b.cells_read(row)}
    assert {b.RECEIPT, b.SECONDARY} <= {name for _, name in b.cells_read(row)}
    with pytest.raises(ValueError):
        b.check_pension_reads(graph)
    row["params"]["input_overrides"][-1]["value"] = 1
    with pytest.raises(ValueError, match="pinned"):
        b.check_pension_reads(graph, b.SELF_INCOME, closure)


def test_no_extra_money_reader(income):
    served, made, _ = income
    graph = deepcopy(made["transport_graph.json"])

    def check():
        b.check_self_employment_state(
            graph,
            made["axiom_rules_bindings.json"],
            made["axiom_input_closure.json"],
            made["concept_mapping.json"],
            served["precal_references"],
            served["reference_selection"],
        )

    check()
    for name in (*b.INCOME_COLUMNS, b.GROSS_INCOME, *b.PROFIT_CENTS):
        for extra in (
            {"inputs": [b.slice_("person", [name])]},
            {"outputs": [{**b.owned("person", name, "float64"), "rewrite": True}]},
        ):
            graph["nodes"].append(b.node("extra", "transport.group_columns@1", **extra))
            with pytest.raises(ValueError):
                check()
            graph["nodes"].pop()
    graph["nodes"].append(deepcopy(engine.nodes_by_id(made)["be.work.credit_income"]))
    with pytest.raises(ValueError):
        check()


def test_both_gross_suppliers_change_together(income):
    served, made, _ = income
    entries = [
        r
        for r in made["axiom_input_closure.json"]["entries"]
        if r["input"] == b.GROSS_INCOME
    ]
    assert [r["node"] for r in entries] == [b.GROSS_NODE] * 2
    assert not any(
        r["engine_input"] == b.GROSS_INCOME
        for r in made["concept_mapping.json"]["bindings"]
    )
    for part in ("entry", "binding", "dtype"):
        changed = deepcopy(made)
        closure = changed["axiom_input_closure.json"]
        mapping = changed["concept_mapping.json"]
        if part == "entry":
            next(r for r in closure["entries"] if r["input"] == b.GROSS_INCOME)[
                "node"
            ] = "be.encode.work"
        elif part == "binding":
            mapping["bindings"].append(
                next(
                    r
                    for r in json.loads(b.MAPPING.read_text())["bindings"]
                    if r["engine_input"] == b.GROSS_INCOME
                )
            )
        else:
            engine.nodes_by_id(changed)[b.GROSS_NODE]["outputs"][0]["dtype"] = "int64"
        with pytest.raises(ValueError):
            b.check_self_employment_state(
                changed["transport_graph.json"],
                changed["axiom_rules_bindings.json"],
                closure,
                mapping,
                served["precal_references"],
                served["reference_selection"],
            )


@pytest.fixture(scope="module")
def rule_documents():
    """Run the tariff tests without loading any job or calibration rows."""
    bindings = b.read(b.RULES_BINDINGS)
    closure, mapping = b.set_gross_income(
        "income", b.read(b.CLOSURE), json.loads(b.MAPPING.read_text())
    )
    return {
        "axiom_rules_bindings.json": bindings,
        "axiom_input_closure.json": closure,
        "concept_mapping.json": mapping,
        "transport_graph.json": {
            "nodes": [
                *b.rate_nodes(b.read(b.RATES), 2025),
                b.contribution_on_net_node(closure),
                *b.work_rule_nodes(bindings, closure, mapping),
            ]
        },
    }


def run_income(made, cases, engines, receipt="all_past_pension_age", tax=False):
    """Each case gives age, pay, main, side, N and side order."""
    tables = engine.people([(age, pay, 0, 0, "11001", "BE2") for age, pay, *_ in cases])
    for name, index in (
        (b.MAIN_WORK_FLAG, 2),
        (b.SIDE_WORK_FLAG, 3),
        (b.NET_INCOME, 4),
        (b.SIDE_ORDER, 5),
    ):
        tables["person"][name] = [row[index] for row in cases]
    nodes = engine.nodes_by_id(made)
    engine.run_node(b.work_flags_node(2025, receipt, tax, state="income"), tables, made)
    for name in (*engine.SUPPLY_NODES[1:], "be.self.contribution"):
        engine.run_node(nodes[name], tables, made, engines)
    engine.run_node(b.gross_income_node(tax), tables, made)
    engine.run_rules(tables, made, engines)
    return tables["person"]


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("receipt", ["all_past_pension_age", "none"])
def test_mapped_income_round_trip(rule_documents, tmp_path, real, receipt):
    made = rule_documents
    if real:
        pytest.importorskip("axiom_rules_engine")
        modules = (
            paths_for("microcosm-build").tests
            / "fixtures/be_rulespec_bound_modules.tar.gz"
        )
        with tarfile.open(modules) as archive:
            archive.extractall(tmp_path / "rulespec-be", filter="data")
        engines = engine.real_engines(tmp_path / "rulespec-be")
    else:
        engines = engine.stand_ins()
    index = next(
        r["value"]
        for r in made["axiom_input_closure.json"]["entries"]
        if r["input"] == engine.INDEX
    )
    amounts = [0.0, 5000.0, 20000.0, 60000.0, 150000.0]
    for name in (
        "main_minimum",
        "first_limit",
        "second_limit",
        "secondary_threshold",
        "pensioner_threshold",
    ):
        edge = engine.LAW[name] * index
        amounts += [edge - 0.01, edge, edge + 0.01]
    cases = [
        (age, 0 if main else 10000, main, not main, n, 0 if main else b.SIDE_OFFSET + 1)
        for age, main in ((18, True), (17, False), (70, True), (70, False))
        for n in amounts
    ]
    cases.extend(
        [
            (17, 10000, False, True, 0.0, b.SIDE_OFFSET - 1),
            (17, 0, False, False, 0.0, 0),
        ]
    )
    result = run_income(made, cases, engines, receipt, tax=True)
    charge = result[b.NET_CONTRIBUTION]
    assert charge[:5].tolist() == pytest.approx(
        [3486.82, 3486.82, 4100, 12300, 19983.13], abs=0.005
    )
    assert result[b.GROSS_INCOME].to_numpy() == pytest.approx(
        result[b.NET_INCOME] + charge, abs=1e-9
    )
    assert (result[b.GROSS_INCOME] - result[b.COSTS]).to_numpy() == pytest.approx(
        result[b.NET_INCOME].to_numpy(), abs=0.01
    )
    assert result[b.HAS_PROFIT].equals(result[b.GROSS_INCOME] > 0)
    assert result[b.CREDIT_CONDITIONS].equals(
        result[b.MAIN_WORK_FLAG] & (result.age < 66)
    )
    pensioner = result[b.PENSION_AGE] & result[b.RECEIPT]
    assert result[b.SECONDARY].equals(~result[b.MAIN_WORK_FLAG] & ~pensioner)
    assert result[b.SELF_EMPLOYED].iloc[:5].tolist() == pytest.approx(
        charge[:5].to_numpy(), abs=0.01
    )
    assert (
        result.iloc[-2:][
            [b.NET_INCOME, b.NET_CONTRIBUTION, b.GROSS_INCOME, b.SELF_EMPLOYED]
        ]
        == 0
    ).all(axis=None)
    older = result.iloc[2 * len(amounts)]
    assert older[b.MAIN_WORK_FLAG] and (older[b.GROSS_INCOME] == 0) == (
        receipt != "none"
    )
    assert not older[b.SECONDARY]


def test_flags_follow_activity_even_with_pay(rule_documents):
    person = run_income(
        rule_documents, [(22, 100, True, False, 0.0, 0)], engine.stand_ins()
    )
    assert not person[b.SECONDARY][0]
    assert person[b.NET_CONTRIBUTION][0] > 0


def test_every_side_loss_is_zero():
    for net, charge in ((0.01, 0), (0, 0.01)):
        tables = engine.people([(18, 1, 0, 0, "11001", "BE2")])
        tables["person"] = tables["person"].assign(
            **{
                b.NET_INCOME: net,
                b.NET_CONTRIBUTION: charge,
                b.SIDE_ORDER: b.SIDE_OFFSET - 1,
            }
        )
        with np.errstate(over="ignore"), pytest.raises(ValueError, match="non-finite"):
            engine.run_node(b.gross_income_node(False), tables, {})


def test_zero_draw_and_offset_preserve_cent_ties():
    person = workers(1, 4)
    person[b.INCOME_DRAW] = 0.0
    person.loc[2:5, b.PROFIT_CENTS[0]] = [-1, 1, 2, 1]
    person.loc[4, b.PROFIT_CENTS[1]] = -1
    tables = engine.people([(18, 0, 0, 0, "11001", "BE2")] * len(person))
    tables["person"] = person
    engine.run_node(b.income_order_node(), tables, {})
    found = tables["person"]
    assert found[b.MAIN_ORDER][1] > 0
    assert found[b.SIDE_ORDER][2:6].tolist() == [
        b.SIDE_OFFSET - 1,
        *[b.SIDE_OFFSET + 1] * 3,
    ]


def test_main_work_requires_an_adult():
    person = workers(1, 0)
    person[b.INCOME_DRAW] = 0.5
    person.loc[0, "age"] = 17
    tables = engine.people([(18, 0, 0, 0, "11001", "BE2")] * len(person))
    tables["person"] = person
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="non-finite"):
        engine.run_node(b.income_order_node(), tables, {})


def test_both_y_prices():
    assert report.y_prices(12000) == {
        "cpi": True,
        "class_edges": False,
        "passed": False,
    }
    assert report.y_prices(8233)["passed"]
    assert not report.y_prices(4000)["passed"]
    assert report._comparison((8000, 12.9), (8000, 12.9))["rule_closer"] == {
        "Y": False,
        "L": False,
    }
    assert not report._comparison((8233, 12.9), (7800, 0))["rule_closer"]["Y"]
    # The first edge itself is excluded from L.
    assert (
        report._gaps(
            np.array([report.LOW_EDGE, 0]), np.array([True, False]), np.ones(2)
        )[1]
        == 100
    )


def test_opposite_class_errors_do_not_cancel():
    keys = np.arange(1, 1001)
    weights = np.ones(1000)
    mapped = report._map(keys, weights, "main")
    above, below = mapped.copy(), mapped.copy()
    above[:20] = 10
    below[60:80] = 0.003
    for shifted in (above, below):
        assert not all(report.class_checks("main", keys, shifted, weights))
    assert all(
        report.class_checks(
            "main", np.r_[keys, keys], np.r_[above, below], np.ones(2000)
        )
    )


@pytest.fixture(scope="module")
def finished(rule_documents):
    people = workers(100, 100)
    people.loc[200, b.PROFIT_CENTS[0]] = -1
    people.loc[0, "age"] = 70
    weights = np.ones(len(people))
    tables = engine.people([(18, 0, 0, 0, "11001", "BE2")] * len(people))
    tables["person"] = people
    people[b.INCOME_DRAW] = report._draw(people.take_up_seed.to_numpy())
    engine.run_node(b.income_order_node(), tables, {})
    table = tables["person"]
    table[b.MAIN_MAP] = report._map(
        table[b.MAIN_ORDER], weights, "main", table[b.MAIN_COMPONENT]
    )
    table[b.SIDE_MAP] = report._map(table[b.SIDE_ORDER], weights, "side")
    engine.run_node(b.net_income_node(), tables, {})
    table = tables["person"]
    cases = [
        (
            row["age"],
            2000 if row[b.JOB_FLAG] else 0,
            row[b.MAIN_WORK_FLAG],
            row[b.SIDE_WORK_FLAG],
            row[b.NET_INCOME],
            row[b.SIDE_ORDER],
        )
        for row in table.to_dict("records")
    ]
    result = run_income(rule_documents, cases, engine.stand_ins(), tax=True)
    for column in table.columns.difference(result.columns):
        result[column] = table[column]
    result = result.assign(
        source_household_id=result.person_id.astype(str),
        sex=np.where(result.person_id % 2, "male", "female"),
        partner_person_id=pd.array([None] * len(result), dtype="Int64"),
        legal_marital_status="single",
        **{work.BEFORE: 1.0, work.BONUS: 0.0},
    )
    return result, weights


@pytest.mark.parametrize("internal", [True, False])
def test_income_report_and_joint_suppression(finished, internal, capsys):
    person, weights = finished
    options = {"state": "income", "internal": internal}
    result = report.self_employment_report(person, weights, **options)
    assert result["figures"] == work.WITHHELD
    assert result["marks"]["losses"] and result["marks"]["children"]
    assert {k: len(v) for k, v in result["marks"]["classes"].items()} == {
        "positive": 6,
        "other": 6,
        "side": 8,
    }
    assert result["controls"]["named"]["rule"]["Y"] == result["marks"]["Y"]
    assert list(result["controls"]["streams"]) == [f":y{i:02d}" for i in range(1, 21)]
    assert set(result["controls"]["named"]) == {
        "rule",
        "random",
        "nonpositive_above",
        "nonpositive_below",
    }
    assert json.loads(json.dumps(result))["state"] == "income"
    assert person[b.MAIN_WORK_FLAG][0] and person[b.GROSS_INCOME][0] == 0
    assert (
        person.loc[200, [b.NET_INCOME, b.NET_CONTRIBUTION, b.GROSS_INCOME]] == 0
    ).all()
    totals = work.work_income_totals(person, weights, **options)
    assert all(
        row["value"] == work.WITHHELD for key, row in totals.items() if key != "notice"
    )
    held = {
        "comparisons": [
            {
                "name": "fpb_net_mixed_income",
                "measure": b.GROSS_INCOME,
                "comparator": 123,
                "model": 456,
                "difference": 333,
                "ratio": 456 / 123,
            }
        ]
    }
    row = work.comparison_rows(held, {"comparisons": []}, person, **options)[-1]
    assert "different concept" in row["caveats"][0]
    assert all(row[k] == work.WITHHELD for k in ("modelled", "difference", "ratio"))
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "column",
    [
        b.NET_INCOME,
        b.NET_CONTRIBUTION,
        b.GROSS_INCOME,
        b.SIDE_ORDER,
        b.HAS_PROFIT,
        b.SECONDARY,
        b.SELF_EMPLOYED,
        b.MAIN_MAP,
    ],
)
def test_income_report_checks_every_person(finished, column):
    person, weights = finished
    bad = person.copy()
    if bad[column].dtype.kind == "b":
        bad.loc[5, column] = not bad.loc[5, column]
    else:
        bad.loc[5, column] += 1
    with pytest.raises(ValueError):
        report.self_employment_report(bad, weights, state="income", internal=True)


def test_jobs_use_pay_and_mapped_gross(finished):
    from tools import report_be_jobs as jobs

    person, _ = finished
    person = person.drop(columns=[b.FARM[1], b.NONFARM[1]]).assign(**{b.JOB_CLASS: 1})
    people = jobs._people(person, "main", income=True)
    np.testing.assert_array_equal(
        people.earned, person[b.PAY[1]] + person[b.GROSS_INCOME]
    )
    np.testing.assert_array_equal(
        people.works, person[b.JOB_FLAG] | person[b.MAIN_WORK_FLAG]
    )
    assert people.loss[200] and people.side[200]


def test_pension_profit_follows_gross_in_both_runs(finished):
    from tools import report_be_pensions as pension

    person, _ = finished
    person = person.assign(**{pension.TOTAL: 0.0})
    assert pension._state(person, person.copy(), b.SELF_INCOME)
    for other in (
        person.drop(columns=b.HAS_PROFIT),
        person.assign(**{b.HAS_PROFIT: ~person[b.HAS_PROFIT]}),
    ):
        with pytest.raises(ValueError, match="profit flag"):
            pension._state(person, other, b.SELF_INCOME)
