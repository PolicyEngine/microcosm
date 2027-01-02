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
from microcosm.build.transport.receipt_contract import receipt_draw_key
from microcosm.build.transport.target_kernels import (
    TARGET_SURFACE_TYPE,
    encode_target_surface,
    parse_reference_document,
)
from microcosm.frame.concepts import derive_take_up_draws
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


def test_one_generator_writes_the_holdout_note(income, monkeypatch):
    """Two writers would each find the other's file stale once incomes are on."""
    _, made, _ = income
    assert "holdout_references.json" not in made
    texts = {}
    for state, work_status, income_status in (
        ("off", gen.SELF_PARKED, gen.SELF_PARKED),
        ("who", "active", gen.SELF_PARKED),
        ("income", "active", "active"),
    ):
        monkeypatch.setattr(gen, "SELF_STATUS", work_status)
        monkeypatch.setattr(gen, "SELF_INCOME_STATUS", income_status)
        texts[state] = gen.mixed_income_compared()
    assert "be.encode.work adds them" in texts["off"]
    assert "compares zero" in texts["who"]
    assert b.GROSS_NODE in texts["income"] and "zero" not in texts["income"]
    packaged = {
        row["name"]: row["notes"]
        for row in b.read("holdout_references")["target_references"]
    }
    assert texts["off"] in packaged["fpb_net_mixed_income"]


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
    person = workers(1, 1)
    person[b.INCOME_DRAW] = 0.5
    person.loc[0, "age"] = 17
    tables = engine.people([(18, 0, 0, 0, "11001", "BE2")] * len(person))
    tables["person"] = person
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="non-finite"):
        engine.run_node(b.income_order_node(), tables, {})


@pytest.mark.parametrize(
    ("change", "stops"),
    [
        ({}, False),
        ({b.PROFIT_CENTS[0]: b.SIDE_OFFSET}, False),
        ({b.PROFIT_CENTS[0]: b.SIDE_OFFSET + 1}, True),
        ({b.PROFIT_CENTS[1]: -b.SIDE_OFFSET - 1}, True),
        ({b.PROFIT_CENTS[0]: -b.SIDE_OFFSET + 1}, False),
        ({b.PROFIT_CENTS[0]: -b.SIDE_OFFSET}, True),
        ({b.PROFIT_CENTS[0]: b.SIDE_OFFSET, b.PROFIT_CENTS[1]: 1}, True),
        ({b.JOB_FLAG: True}, True),
    ],
)
def test_the_order_stops_where_cents_or_flags_fail(change, stops):
    person = workers(1, 1)
    person[b.INCOME_DRAW] = 0.5
    for column, value in change.items():
        person.loc[0, column] = value
    tables = engine.people([(18, 0, 0, 0, "11001", "BE2")] * len(person))
    tables["person"] = person
    with np.errstate(over="ignore"):
        if stops:
            with pytest.raises(ValueError, match="non-finite"):
                engine.run_node(b.income_order_node(), tables, {})
        else:
            engine.run_node(b.income_order_node(), tables, {})


def test_a_pension_below_the_age_bars_the_credit():
    """With the pension step's own flag, main work and a pension give no credit."""
    tables = engine.people([(60, 0, 0, 0, "11001", "BE2")] * 2)
    tables["person"][b.MAIN_WORK_FLAG] = True
    tables["person"][b.SIDE_WORK_FLAG] = False
    tables["person"][b.RECEIVES_PENSION] = [True, False]
    engine.run_node(
        b.work_flags_node(2025, "boundary", state="income", pensions=True), tables, {}
    )
    assert tables["person"][b.CREDIT_CONDITIONS].tolist() == [False, True]


def test_the_old_notes_must_come_back_with_the_step_off():
    bindings = b.read(b.RULES_BINDINGS)
    b.refuse_mapped_income_notes(bindings)
    b.describe_mapped_income(bindings)
    with pytest.raises(ValueError, match="income step is off"):
        b.refuse_mapped_income_notes(bindings)


def test_both_y_prices():
    # 12,000 passes at one price and 4,000 at the other. Only the joint verdict shows.
    for gap, passed in ((8233, True), (12000, False), (4000, False)):
        assert report.y_prices(gap) is passed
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


def test_component_means_use_their_own_weights_and_include_zeros(finished):
    person, weights = finished
    marks = report.self_employment_report(person, weights, state="income")["marks"]
    for name in ("positive", "other"):
        assert all(marks["classes"][name])
        assert marks["mean_main_by_component"][name]["status"] == "reported"
        assert isinstance(
            marks["mean_main_by_component"][name]["within_main_limit"], bool
        )
    # Same unweighted mean, opposite weighted deviations. Non-workers are excluded.
    result = report._component_means(
        np.array([1, 1, 2, 2, 0]),
        np.array([0, 70000, 0, 70000, 0]),
        np.array([3, 1, 1, 3, 100]),
    )
    assert result["positive"]["relative_to_main_aim"] == "below"
    assert result["other"]["relative_to_main_aim"] == "above"
    assert (
        report._component_means(np.array([1]), np.zeros(1), np.ones(1))["other"] is None
    )
    # The limit is 1 percent around the main aim, on both sides.
    for share, fits in (
        (0.9901, True),
        (1.0099, True),
        (0.9899, False),
        (1.0101, False),
    ):
        net = np.array([share * report.MEANS["main"][0]])
        found = report._component_means(np.array([2]), net, np.ones(1))["other"]
        assert found["within_main_limit"] is fits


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


ORDERS = ("", *report.FIXED_ORDERS, *report.STREAMS)
REPEATED = tuple("random" + tag for tag in report.STREAMS)


@pytest.fixture(scope="module")
def orders(finished, rule_documents):
    """One finished table per income order, from the same rules in one pass."""
    person, weights = finished
    main = person[b.MAIN_WORK_FLAG].to_numpy()
    signed = person[b.PROFIT_CENTS[0]].to_numpy()
    seeds = person.take_up_seed.to_numpy()
    nets, maps, keys = [], [], []
    for name in (*ORDERS, *REPEATED):
        key, group = report._income_order(name, seeds[main], signed[main])
        raw = np.zeros(len(person))
        raw[main] = report._map(key, weights[main], "main", group)
        maps.append(raw)
        written = {b.MAIN_ORDER: np.zeros(len(person)), b.MAIN_COMPONENT: main * 1}
        written[b.MAIN_ORDER][main] = key
        if group is not None:
            written[b.MAIN_COMPONENT][main] = np.where(group == 1, 1, 2)
        written[b.INCOME_DRAW] = report._draw(
            seeds, ":" + name.partition(":")[2] if ":" in name else ""
        )
        keys.append(written)
        nets.append(
            np.where(main, np.where(raw <= report.ZERO, 0, raw), person[b.NET_INCOME])
        )
    cases = [
        (age, 2000 if job else 0, works, side, net, rank)
        for values in nets
        for age, job, works, side, net, rank in zip(
            person.age,
            person[b.JOB_FLAG],
            main,
            person[b.SIDE_WORK_FLAG],
            values,
            person[b.SIDE_ORDER],
            strict=True,
        )
    ]
    made = run_income(rule_documents, cases, engine.stand_ins(), tax=True)
    size = len(person)
    tables = {}
    for i, name in enumerate((*ORDERS, *REPEATED)):
        table = made.iloc[i * size : (i + 1) * size].reset_index(drop=True)
        for column in set(person) - set(table):
            table[column] = person[column]
        table[b.MAIN_MAP] = maps[i]
        for column in set(person) - report.REPLAYED:
            table[column] = person[column]
        tax = table[b.WORK_TAX] + table[b.CREDIT]
        table = table.assign(**keys[i], **{b.TAX_BEFORE_CREDIT: tax})
        tables[name] = table
    return tables


def test_order_reruns_are_compared_by_person(finished, orders):
    person, weights = finished
    # Reversed rows give the same answer, because people are matched by ID.
    runs = {name: orders[name].iloc[::-1] for name in ORDERS[1:]}
    results = report.income_order_comparisons(person, weights, iter(runs.items()))
    assert set(results) == set(ORDERS[1:])
    in_order = {name: orders[name] for name in ORDERS[1:]}
    assert results == report.income_order_comparisons(person, weights, in_order)
    for column, key in (
        (b.SELF_EMPLOYED, "contributions"),
        (b.WORK_TAX, "income_tax"),
    ):
        named = report.fsum(weights * person[column])
        for name, row in results.items():
            changed = report.fsum(weights * orders[name][column])
            assert row[key] == report._relative_to(changed, named)
    assert {row["contributions"] for row in results.values()} > {"above"}


def test_contributions_are_weighted():
    table = pd.DataFrame({b.SELF_EMPLOYED: [2.0, 5.0]})
    assert report._contributions(table, np.array([1.0, 3.0])) == 17


def test_each_order_reads_the_forecast_limit(finished, orders, monkeypatch):
    person, weights = finished
    runs = {name: orders[name] for name in ORDERS[1:]}
    named = report.fsum(weights * person[b.SELF_EMPLOYED])
    totals = {name: report.fsum(weights * runs[name][b.SELF_EMPLOYED]) for name in runs}
    name = max(totals, key=totals.get)
    assert totals[name] > named
    for share, fits in ((1.0859, True), (1.0861, False)):
        monkeypatch.setattr(report, "CONTRIBUTIONS", totals[name] / share)
        assert report._fits_forecast(named)
        found = report.income_order_comparisons(person, weights, runs)
        assert found[name]["contributions_fit_forecast"] is fits


def test_a_rerun_under_another_name_is_refused(finished, orders):
    person, weights = finished

    def compare(**changes):
        runs = {name: orders[name] for name in ORDERS[1:]} | changes
        return report.income_order_comparisons(person, weights, runs)

    for name, other in (
        (":y07", ":y08"),
        (":y07", ""),
        ("random", ":y01"),
        ("nonpositive_below", "nonpositive_above"),
    ):
        with pytest.raises(ValueError, match="another order's"):
            compare(**{name: orders[other]})
    with pytest.raises(ValueError, match="same people"):
        compare(random=orders["random"].iloc[1:])
    with pytest.raises(ValueError, match="Unexpected"):
        compare(another=orders["random"])
    with pytest.raises(ValueError, match="Missing"):
        report.income_order_comparisons(person, weights, {"random": orders["random"]})
    with pytest.raises(ValueError, match="same final tax"):
        compare(
            random=orders["random"]
            .drop(columns=b.TOTAL_TAX, errors="ignore")
            .assign(**({} if b.TOTAL_TAX in person else {b.TOTAL_TAX: 0.0}))
        )


@pytest.mark.parametrize(
    ("column", "row"),
    [
        ("take_up_seed", 5),
        (b.PROFIT_CENTS[0], 5),
        (b.PROFIT_CENTS[1], 5),
        ("age", 5),
    ],
)
def test_a_rerun_may_change_only_incomes(finished, orders, column, row):
    person, weights = finished
    changed = orders["random"].copy()
    changed.loc[row, column] += 1
    with pytest.raises(ValueError, match="A rerun changed the people or their answers"):
        report.income_order_comparisons(person, weights, {"random": changed})


def test_a_rerun_from_another_scenario_is_refused(finished, orders):
    """Other pay or pensions change the tax. That's no effect of the order."""
    person, weights = finished
    pensions_on = {b.RECEIVES_PENSION: False, b.PENSION_ANNUAL: 100}
    main = person.assign(**pensions_on)
    good = {name: orders[name].assign(**pensions_on) for name in ORDERS[1:]}
    assert len(report.income_order_comparisons(main, weights, good)) == 23
    for column, value in ((b.PAY[1], 2500.0), (b.PENSION_ANNUAL, 99)):
        other = good["random"].copy()
        other.loc[other.index[other[b.JOB_FLAG]][0], column] = value
        with pytest.raises(ValueError, match="their answers"):
            report.income_order_comparisons(main, weights, {"random": other})
    with pytest.raises(ValueError, match="lacks"):
        report.income_order_comparisons(
            main, weights, {"random": good["random"].drop(columns=b.PAY[1])}
        )


def with_pensions(table):
    """Three pensioners: one without profit, two whose larger tax differs."""
    receives = table.person_id.isin(table.person_id.sort_values().iloc[[0, 1, 200]])
    # The fixture's last person has a side loss, so no profit.
    profit = table[b.GROSS_INCOME] > 0
    pensioner = np.where(table.person_id == table.person_id.min(), 1e6, 0.0)
    work = table[b.WORK_TAX].to_numpy()
    takes = receives & (~profit | (pensioner >= work))
    return table.assign(
        **{
            b.RECEIVES_PENSION: receives,
            b.HAS_PROFIT: profit,
            b.PENSIONER_TAX: pensioner,
            b.TOTAL_TAX: np.where(takes, pensioner, work),
            b.TOTAL_TAX_FILE: np.where(takes, "P", "S"),
        }
    )


def test_order_totals_read_the_final_tax_with_pensions(finished, orders, monkeypatch):
    # The fixture's credit knows no pension. Its own check isn't the point here.
    monkeypatch.setattr(report, "check_mapped_income", lambda table: None)
    person, weights = finished
    main = with_pensions(person)
    runs = {name: with_pensions(orders[name]) for name in ORDERS[1:]}
    assert set(main[b.TOTAL_TAX_FILE]) == {"P", "S"}
    results = report.income_order_comparisons(main, weights, runs)
    named = report.fsum(weights * main[b.TOTAL_TAX])
    for name, row in results.items():
        taxed = report.fsum(weights * runs[name][b.TOTAL_TAX])
        assert row["income_tax"] == report._relative_to(taxed, named)
    with pytest.raises(ValueError, match="same final tax"):
        report.income_order_comparisons(main, weights, {"random": orders["random"]})

    def refuse(match, **changes):
        table = runs["random"].copy()
        for column, value in changes.items():
            table[column] = value(table[column])
        with pytest.raises(ValueError, match=match):
            report.income_order_comparisons(main, weights, {"random": table})

    refuse("total tax", **{b.TOTAL_TAX: lambda x: x - 1e6})
    refuse("total tax", **{b.TOTAL_TAX_FILE: lambda x: "S"})
    refuse("profit flag", **{b.HAS_PROFIT: lambda x: ~x})
    # Another pensioner tax that never decides the total is still refused, by name.
    others = ~runs["random"][b.RECEIVES_PENSION]
    refuse(b.PENSIONER_TAX, **{b.PENSIONER_TAX: lambda x: x.mask(others, 5.0)})


def test_a_work_tax_alone_cannot_change(finished, orders):
    person, weights = finished
    changed = orders["random"].copy()
    changed[b.WORK_TAX] -= 1
    with pytest.raises(ValueError, match="work tax"):
        report.income_order_comparisons(person, weights, {"random": changed})
    with pytest.raises(ValueError, match="needs"):
        report._check_taxes(person.drop(columns=b.TAX_BEFORE_CREDIT))


def test_nothing_is_cast_before_it_is_compared(finished, orders):
    person, weights = finished
    for column, add in (("age", 0.9), ("age", 0.0), ("take_up_seed", 0.5)):
        changed = orders["random"].copy()
        changed[column] = changed[column].astype(float) + add
        with pytest.raises(ValueError):
            report._check_rerun(changed, person, set())
        assert not report._same(person[column], changed[column])
    ids = pd.Series([1, 2, None], dtype="Int64")
    assert report._same(ids, ids.copy())
    assert not report._same(ids, pd.Series([1, None, 2], dtype="Int64"))
    assert not report._same(ids, ids.fillna(3))
    assert report._same(pd.Series([1, 2], dtype="int32"), pd.Series([1, 2]))
    assert report._same(pd.Series(["a", None]), pd.Series(["a", None]))
    flags = pd.Series([True, None], dtype=object)
    assert not report._same(flags, pd.Series([1, None], dtype=object))
    assert report._same(flags, pd.Series([True, None], dtype="boolean"))
    whole = pd.Series([40, None], dtype=object)
    assert report._same(whole, pd.Series([40, None], dtype="Int64"))
    assert not report._same(whole, pd.Series([40.0, None], dtype=object))
    none = pd.Series([None, None], dtype=object)
    assert report._same(none, pd.Series([np.nan, np.nan]))
    mixed = pd.Series(["a", 1], dtype=object)
    assert not report._same(mixed, pd.Series(["a", True], dtype=object))


def test_equal_incomes_do_not_prove_the_stream(finished, orders):
    """If every main sum is positive, all repeated draws give the same incomes."""
    person, weights = finished
    keep = ~person[b.MAIN_WORK_FLAG] | (person[b.MAIN_COMPONENT] == 1)
    keep = keep.to_numpy()

    def cut(table, name):
        table = table[keep].reset_index(drop=True)
        main = table[b.MAIN_WORK_FLAG].to_numpy()
        mapped = np.zeros(len(table))
        mapped[main] = 1
        return table.assign(
            **{
                b.MAIN_MAP: mapped,
                b.NET_INCOME: np.where(main, 1.0, table[b.NET_INCOME]),
            }
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(report, "check_mapped_income", lambda table: None)
        patch.setattr(report, "self_employment_step", lambda *a: True)
        patch.setattr(report, "_map", lambda order, *a, **k: np.ones(len(order)))
        some = cut(person, "")
        good = cut(orders[":y07"], ":y07")
        report._order_rerun(":y07", good, some, weights[keep])
        with pytest.raises(
            ValueError, match="another order's self_employment_income_draw"
        ):
            report._order_rerun(":y08", good, some, weights[keep])


def test_each_stored_key_belongs_to_its_order(finished, orders):
    person, weights = finished
    row = person.index[person[b.MAIN_COMPONENT] == 2][0]
    for name, column, value in (
        ("", b.MAIN_COMPONENT, 1),
        ("random", b.MAIN_COMPONENT, 2),
        (":y03", b.MAIN_COMPONENT, 1),
        (":y03", b.MAIN_ORDER, 0.5),
        (":y03", b.INCOME_DRAW, 0.5),
    ):
        changed = orders[name].copy()
        report._order_rerun(name, changed, person, weights)
        changed.loc[row, column] = value
        with pytest.raises(ValueError, match=f"another order's {column}"):
            report._order_rerun(name, changed, person, weights)


def test_the_same_income_gives_the_same_tax(finished, orders):
    """The order can't touch somebody who isn't a main worker, such as this one."""
    person, weights = finished
    row = person.index[person[b.SIDE_WORK_FLAG] & (person[b.NET_INCOME] > 0)][0]
    for column, add in (
        ([b.WORK_TAX, b.TAX_BEFORE_CREDIT], 1000),
        ([b.WORK_TAX], 0.01),
        ([b.SELF_EMPLOYED], 0.001),
    ):
        changed = orders["random"].copy()
        changed.loc[row, column] += add
        with pytest.raises(ValueError, match="at an unchanged net income"):
            report.income_order_comparisons(person, weights, {"random": changed})


def test_the_main_run_must_add_up_too(finished, orders):
    person, weights = finished
    runs = {name: orders[name] for name in ORDERS[1:]}
    wrong = person.assign(**{b.WORK_TAX: person[b.WORK_TAX] - 1e6})
    with pytest.raises(ValueError, match="The work tax isn't"):
        report.income_order_comparisons(wrong, weights, runs)


def test_a_pension_without_profit_takes_the_pensioner_tax():
    table = pd.DataFrame(
        {
            b.RECEIVES_PENSION: [True, True, True, False],
            b.HAS_PROFIT: [False, True, True, True],
            b.PENSIONER_TAX: [60.0, 60.0, 100.0, 500.0],
            b.WORK_TAX: [100.0, 100.0, 100.0, 100.0],
            b.TAX_BEFORE_CREDIT: 110.0,
            b.CREDIT: 10.0,
            b.TOTAL_TAX: [60.0, 100.0, 100.0, 100.0],
            b.TOTAL_TAX_FILE: ["P", "S", "P", "S"],
        }
    )
    report._check_taxes(table)
    for row, tax, file in ((0, 100.0, "S"), (1, 60.0, "P"), (2, 100.0, "S")):
        wrong = table.copy()
        wrong.loc[row, [b.TOTAL_TAX, b.TOTAL_TAX_FILE]] = [tax, file]
        with pytest.raises(ValueError, match="total tax"):
            report._check_taxes(wrong)


def test_repeated_random_orders_come_together(finished, orders):
    person, weights = finished
    runs = {name: orders[name] for name in (*ORDERS[1:], *REPEATED)}
    assert set(report.income_order_comparisons(person, weights, runs)) == set(runs)
    del runs["random:y20"]
    with pytest.raises(ValueError, match="Missing"):
        report.income_order_comparisons(person, weights, runs)


def test_no_main_workers_changes_nothing(finished, orders):
    person, weights = finished
    keep = ~person[b.MAIN_WORK_FLAG].to_numpy()

    def cut(table):
        return table[keep].reset_index(drop=True)

    runs = {name: cut(orders[name]) for name in ORDERS[1:]}
    results = report.income_order_comparisons(cut(person), weights[keep], runs)
    for row in results.values():
        assert row["contributions"] == row["income_tax"] == "equal"


def test_the_keys_of_each_order_by_hand(monkeypatch):
    monkeypatch.setattr(
        report, "_draw", lambda seeds, suffix="": np.array([0.4, 0.1, 0.9, 0.2])
    )
    signed = np.array([300, -5, 0, 700])

    def ranks(name):
        key, groups = report._income_order(name, np.ones(4), signed)
        return np.argsort(key).tolist(), groups

    assert ranks("nonpositive_below") == ([1, 2, 0, 3], None)
    assert ranks("nonpositive_above") == ([0, 3, 1, 2], None)
    assert ranks("random") == ([1, 3, 0, 2], None)
    key, groups = report._income_order("", np.ones(4), signed)
    assert key.tolist() == [300, 0.1, 0.9, 700]
    assert groups.tolist() == [1, 0, 0, 1]


def test_a_stream_is_what_the_graph_itself_writes(finished, orders):
    person, _ = finished
    keep = [b.MAIN_WORK_FLAG, b.JOB_FLAG, "age", *b.PROFIT_CENTS]
    seeds = person.take_up_seed.to_numpy()
    for name in (":y01", ":y20"):
        # Written out here, so that a wrong suffix in the report can't agree with itself.
        stream = "be:self:income_order:v0" + name
        assert b.INCOME_STREAM + name == stream
        assert np.array_equal(
            orders[name][b.INCOME_DRAW],
            derive_take_up_draws(seeds, receipt_draw_key(stream, "0")),
        )
        tables = engine.people([(18, 0, 0, 0, "11001", "BE2")] * len(person))
        for column in keep:
            tables["person"][column] = person[column].to_numpy()
        rerun = orders[name]
        tables["person"][b.INCOME_DRAW] = rerun[b.INCOME_DRAW].to_numpy()
        engine.run_node(b.income_order_node(), tables, {})
        for column in (b.MAIN_ORDER, b.MAIN_COMPONENT, b.SIDE_ORDER, b.SIDE_WORK_FLAG):
            assert np.array_equal(tables["person"][column], rerun[column]), column


def test_other_weights_make_another_map(finished, orders):
    person, weights = finished
    with pytest.raises(ValueError, match="another order's incomes"):
        report.income_order_comparisons(
            person, weights[::-1].copy(), {"random": orders["random"]}
        )


def test_a_zero_draw_keeps_a_positive_key(monkeypatch):
    monkeypatch.setattr(report, "_draw", lambda seeds, suffix="": np.array([0.0, 0.5]))
    signed = np.array([-1, 0])
    for name in ("", "random", ":y01", "random:y01"):
        key, _ = report._income_order(name, np.ones(2), signed)
        assert key.tolist() == [b.MINIMUM_DRAW, 0.5]


@pytest.mark.parametrize(
    "options", [{}, {"pensions": True}, {"pensions": True, "amounts": True}]
)
def test_a_rerun_may_change_what_the_graph_replays(monkeypatch, tmp_path, options):
    """The list in the report is what the graph derives from the two maps."""
    monkeypatch.setattr(gen, "SPLIT_MOTHERS", True)
    on.turn_income_on(monkeypatch, tmp_path, **options)
    # be.self.order also says who has side work and in which order. Neither depends
    # on the draw or on the variant.
    written = set(b.INCOME_COLUMNS) - {b.SIDE_WORK_FLAG, b.SIDE_ORDER}
    for row in b.documents()["transport_graph.json"]["nodes"]:
        if row["id"] == "be.self.order":
            continue
        reads = {c for item in row.get("inputs", ()) for c in item["columns"]}
        if reads & written:
            written |= {item["column"] for item in row.get("outputs", ())}
    held = {name for name in written if name.startswith("belgium_pit_pensioner_")}
    assert written - held <= report.REPLAYED
    if options.get("amounts"):
        # The report refuses a rerun that changes these, on purpose.
        assert b.PENSIONER_TAX in held and b.PENSIONER_SHARE in held
        assert written - held == report.REPLAYED
    else:
        assert not held


def test_a_rerun_keeps_side_income(finished, orders):
    person, weights = finished
    changed = orders["random"].copy()
    row = changed.index[changed[b.SIDE_WORK_FLAG] & (changed[b.NET_INCOME] > 0)][0]
    # Under a cent, so the check of the contribution identity still accepts it.
    changed.loc[row, [b.NET_INCOME, b.GROSS_INCOME]] += 0.004
    with pytest.raises(ValueError, match="changed side income"):
        report.income_order_comparisons(person, weights, {"random": changed})


def test_order_totals_require_rule_tables(finished, orders):
    person, weights = finished
    result = report.self_employment_report(person, weights, state="income")
    assert "be.self.contribution" in result["order_totals"]["graph"]
    runs = {name: orders[name] for name in ORDERS[1:]}
    result = report.self_employment_report(person, weights, state="income", reruns=runs)
    assert len(result["order_totals"]) == 23


@pytest.fixture(scope="module")
def finished(rule_documents):
    return _finished(rule_documents)


def _finished(rule_documents, variant=None):
    people = workers(100, 100)
    people.loc[200, b.PROFIT_CENTS[0]] = -1
    people.loc[0, "age"] = 70
    # Unequal weights: a rerun in another row order must not pass unseen.
    weights = 1.0 + np.arange(len(people)) % 3 / 4
    tables = engine.people([(18, 0, 0, 0, "11001", "BE2")] * len(people))
    tables["person"] = people
    people[b.INCOME_DRAW] = report._draw(people.take_up_seed.to_numpy())
    engine.run_node(b.income_order_node(), tables, {})
    table = tables["person"]
    table[b.MAIN_MAP] = report._map(
        table[b.MAIN_ORDER], weights, "main", table[b.MAIN_COMPONENT], variant=variant
    )
    table[b.SIDE_MAP] = report._map(
        table[b.SIDE_ORDER], weights, "side", variant=variant
    )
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
        **{
            work.BEFORE: 1.0,
            work.BONUS: 0.0,
            b.TAX_BEFORE_CREDIT: result[b.WORK_TAX] + result[b.CREDIT],
        },
    )
    return result, weights


def test_map_alternatives_keep_the_published_classes_and_use_packaged_bounds():
    documents = b.read(b.SELF_BANDS_NAME)["activities"]
    for activity, pairs in (("main", [(2, 0.5)]), ("side", [(2, 0.5), (4, 1 / 3)])):
        bands, tail = report._distribution(activity)
        even, same_tail = report._distribution(activity, "even")
        assert same_tail == tail
        for i, cut in pairs:
            total = bands[i]["share"] + bands[i + 1]["share"]
            assert even[i]["share"] == pytest.approx(total * cut)
            assert even[i + 1]["share"] == pytest.approx(total * (1 - cut))
        bounds = documents[activity]["tail"]["estimator"]["bracket"]
        other = "side" if activity == "main" else "main"
        unchanged, changed = report._distribution(activity, "tail_other")
        assert unchanged == bands and changed == report._distribution(other)[1]
        for name, bound in zip(("tail_lower", "tail_upper"), bounds, strict=True):
            assert f"exponent of {float(bound):.9g}," in report.MAP_VARIANTS[name]
        for variant, alpha in zip(("tail_lower", "tail_upper"), bounds, strict=True):
            unchanged, changed = report._distribution(activity, variant)
            assert unchanged == bands
            assert changed["alpha"] == float(alpha)
        known, unknown = (int(gen.SELF_PEOPLE[activity][k]) for k in ("all", "unknown"))
        for variant, position in (("unknown_low", 0), ("unknown_high", -1)):
            changed, same_tail = report._distribution(activity, variant)
            assert same_tail == tail
            expected = (bands[position]["share"] * known + unknown) / (known + unknown)
            assert changed[position]["share"] == pytest.approx(expected)
            assert sum(row["share"] for row in changed) == pytest.approx(1)


def test_map_comparisons_repeat_marks_without_changing_the_named_map(
    finished, rule_documents
):
    person, weights = finished
    other, _ = _finished(rule_documents, "even")
    result = report.self_employment_report(
        person, weights, state="income", map_reruns={"even": other}
    )
    maps = result["map_comparisons"]
    assert all("stop" not in comparison for comparison in maps.values())
    assert isinstance(result["stop"], bool)
    assert set(maps) == {
        "even",
        "tail_other",
        "tail_lower",
        "tail_upper",
        "unknown_low",
        "unknown_high",
    }
    assert maps["even"]["marks"]["contributions"] is False
    assert maps["even"]["marks"]["tariffs"] is True
    assert all(result["marks"]["classes"]["positive"])
    assert not all(maps["even"]["marks"]["classes"]["positive"])
    for name, comparison in maps.items():
        assert comparison["marks"].keys() == result["marks"].keys()
        assert comparison["controls"]["named"]["rule"]["Y"] == comparison["marks"]["Y"]
        assert len(comparison["controls"]["streams"]) == 20
        if name != "even":
            assert comparison["marks"]["contributions"] is None
            assert "rerun" in comparison["rules"]
    for name, direction in (("unknown_low", "below"), ("unknown_high", "above")):
        assert set(maps[name]["means_relative_to_named"].values()) == {direction}
    assert maps["tail_lower"]["means_relative_to_named"]["main"] == "above"
    assert maps["tail_upper"]["means_relative_to_named"]["main"] == "below"
    with pytest.raises(ValueError, match="weighted ranks"):
        report.self_employment_report(
            person, weights, state="income", map_reruns={"even": person}
        )


def test_side_reference_distinguishes_the_survey_and_register(finished):
    person, weights = finished
    result = report.self_employment_report(person, weights, state="income")
    rows = result["comparisons"]
    missing = rows["side_people_by_age"]
    assert missing["status"] == "missing reference"
    assert "by age group" in missing["missing"] and "lfsa_e2gps" in missing["missing"]
    survey = rows["Eurostat, second job at ages 15 to 64"]
    assert survey["status"] == "reported"
    assert survey["at_least_published"] == work.WITHHELD
    assert survey["published"] != rows["INASTI, side activity"]["published"]
    assert "INASTI, activity after pension age" in rows
    notes = " ".join(result["notes"])
    assert "side work rests on US records" in notes
    assert "Survey counts of main self-employment are inputs" in notes


@pytest.mark.parametrize("private", [False, True])
def test_income_report_states_the_map_assumptions(finished, private):
    person, weights = finished
    notes = report.self_employment_report(
        person, weights, state="income", internal=private
    )["notes"]
    text = " ".join(notes).lower()
    for phrase in (
        "real incomes have stayed unchanged since 2022",
        "shape inside the bands comes from the older actuarial study",
        "unknown incomes are assumed to follow the same distribution as known incomes",
        "count losses as zero",
        "upper tails are estimated separately",
    ):
        assert phrase in text


def test_unknown_high_can_exhaust_the_loss_band(finished):
    person, weights = finished
    person = person.copy()
    person.loc[200:224, b.PROFIT_CENTS[0]] = -1
    person.loc[200:224, b.SIDE_ORDER] = b.SIDE_OFFSET - 1
    signed = person[b.PROFIT_CENTS[0]].to_numpy()
    for variant, fits in (("unknown_low", True), ("unknown_high", False)):
        result, _ = report._map_checks(
            person, weights, signed, person.take_up_seed.to_numpy(), variant=variant
        )
        assert result["marks"]["losses"] is fits
        if not fits:
            assert result["stop"]


@pytest.mark.parametrize(
    "leak",
    [
        {"pay_by_sex": {}},
        {"by_sex": {"self_employment_income": {}}},
        {"contributions": [{"name": "women"}]},
        {"tax_by_gender": {}},
        {"household_income_distribution": {}},
        {"income_deciles": {"winners": {}}},
        {"losers_by_income": {}},
        {"family_by_earnings_rank": {}},
        {"Y": {"cpi": True, "class_edges": False}},
        {"I": {"runs": {"main": {"verdict": "miss", "lines": [{"name": "male"}]}}}},
    ],
)
def test_income_disclosure_rejects_forbidden_keys(leak):
    with pytest.raises(AssertionError):
        on.assert_income_disclosure({"runs": [{"marks": leak}]})


@pytest.mark.parametrize("internal", [True, False])
def test_income_report_and_joint_suppression(finished, internal, capsys):
    person, weights = finished
    options = {"state": "income", "internal": internal}
    result = report.self_employment_report(person, weights, **options)
    on.assert_income_disclosure(result)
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
    on.assert_income_disclosure(totals)
    assert all(
        row["value"] == work.WITHHELD for key, row in totals.items() if key != "notice"
    )
    measures = {
        "fpb_net_mixed_income": b.GROSS_INCOME,
        "eurostat_d51a_c1_individual_income_tax": b.WORK_TAX,
        "onss_worker_personal_contributions": work.BEFORE,
        "rsz_people_with_pay": "people_with_pay",
        "rsz_pay": work.PAY,
        "fpb_gross_wages_and_salaries": work.PAY,
    }
    assert measures.keys() == work.ROWS.keys()

    def inputs(role):
        return {
            "comparisons": [
                {
                    "name": name,
                    "measure": measures[name],
                    "comparator": 123,
                    "model": 456,
                    "difference": 333,
                    "ratio": 456 / 123,
                }
                for name, entry in work.ROWS.items()
                if entry["role"] == role
            ]
        }

    rows = work.comparison_rows(
        inputs("holdout"), inputs("dependent diagnostic"), person, jobs=True, **options
    )
    on.assert_income_disclosure(rows)
    row = next(item for item in rows if item.get("name") == "fpb_net_mixed_income")
    assert "different concept" in row["caveats"][0]
    assert all(
        item[k] == work.WITHHELD
        for item in rows
        if "name" in item
        for k in ("modelled", "difference", "ratio")
    )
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
