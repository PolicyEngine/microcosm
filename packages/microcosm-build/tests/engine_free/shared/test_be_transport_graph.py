"""Composition contracts for Belgium's family-benefit transport graph."""

import json
import runpy
import shutil
from collections import UserDict
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType

import pytest

from microcosm.build.ledger_targets import LedgerFactIndex
from microcosm.build.money_normalization import validate_money_normalization
from microcosm.build.spec_engine import load_yaml12_file
from microcosm.build.transport.cli import through
from microcosm.build.transport.compose import (
    TransportGraphConfig,
    compose_transport_graph,
    load_transport_spec,
    transport_endpoints,
)
from microcosm.graph import Owned, compile_graph
from test_support.microcosm_build.be_pay_off import turn_pay_off
from test_support.microcosm_build.be_self_employment_on import (
    park,
    turn_self_employment_on,
)
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

_BE = paths_for("microcosm-build").package / "src/microcosm/build/be"


def _read(name):
    return json.loads((_BE / f"{name}.json").read_text())


def test_builder_check():
    builder.main(["--check"])


def test_source_roster():
    assert _read("transport_graph")["sources"] == [
        {"name": "populace_us_donor", "codec": "populace-us-h5-v1"},
        {"name": "be_chronicle_facts", "codec": "ledger-consumer-artifact-v1"},
        {"name": "rulespec_be", "codec": "rulespec-tree-v1"},
        {"name": "be_exported_dataset", "codec": "axiom-entity-table-h5-v1"},
    ]


def test_calibration_bindings_match_the_adopted_statbel_cells():
    references = _read("target_references")["target_references"]
    bindings = _read("calibration_bindings")
    assert bindings["schema_version"] == 1
    assert bindings["country"] == "be"
    assert bindings["method_card_row"] == "BE-MC6"
    assert bindings["method_card_status"] == "adopted_d3517"
    assert bindings["required_inputs"] == {"person": ["age", "sex", "region_nuts1"]}
    assert bindings["input_domains"] == {
        "person": {
            "age": {"kind": "nonnegative_integer"},
            "sex": {"values": ["male", "female"]},
            "region_nuts1": {"values": ["BE1", "BE2", "BE3"]},
        }
    }

    age_bounds = {"0_17": (0, 18), "18_64": (18, 65), "65_plus": (65, None)}
    expected = [{"entity": "person", "name": "people", "constant": 1}]
    for row in references:
        if (
            row["metadata"]["contract_target_id"]
            != "statbel_population_by_region_sex_age"
        ):
            continue
        assert row["metadata"]["method_card_row"] == "BE-MC6"
        selector = row["ledger_selector"]
        dimensions = selector["dimension_values"]
        lower_age, upper_age = age_bounds[dimensions["person.age_band"]]
        predicates = [
            {
                "column": "region_nuts1",
                "operator": "eq",
                "value": selector["geography_id"],
            },
            {"column": "sex", "operator": "eq", "value": dimensions["person.sex"]},
            {"column": "age", "operator": "ge", "value": lower_age},
        ]
        if upper_age is not None:
            predicates.append({"column": "age", "operator": "lt", "value": upper_age})
        expected.append(
            {"entity": row["entity"], "name": row["filter"], "predicates": predicates}
        )
    assert len(expected) == 19
    assert sorted(bindings["columns"], key=lambda row: row["name"]) == sorted(
        expected, key=lambda row: row["name"]
    )


def test_solver_settings_are_the_reviewed_engineering_values():
    settings = _read("calibration_settings")
    assert set(settings) == {
        "version",
        "country",
        "reference_method_card",
        "status",
        "reasons",
        *settings["reasons"],
    }
    assert settings["version"] == 1
    assert settings["country"] == "be"
    reference_method_card = settings["reference_method_card"]
    assert reference_method_card["row"] == "BE-MC6"
    assert reference_method_card["status"] == "adopted_d3517"
    assert "d3517" in reference_method_card["note"]
    assert {name: settings[name] for name in settings["reasons"]} == {
        "epochs": 3000,
        "learning_rate": 0.02,
        "mass": "free",
        "max_weight_ratio": 4,
        "weight_anchor": "design",
    }


@pytest.mark.parametrize(
    ("node_id", "entity", "column"),
    [
        (row["id"], entity, column)
        for row in _read("transport_graph")["nodes"]
        for entity, column in (
            ("person", "employment_income"),
            ("person", "employment_income_cents"),
            ("household", "rent"),
        )
        if any(item["entity"] == entity for item in row.get("inputs", ()))
        # The normalizer is the one node that reads rent.
        and (row["id"], column) != (builder.MONEY_NORMALIZER, "rent")
        # Each named reader of pay may read its own columns, and no other.
        and (entity, column) not in builder.MONEY_READERS.get(row["id"], ())
    ],
)
def test_builder_refuses_money_inputs(node_id, entity, column):
    graph = _read("transport_graph")
    node = next(row for row in graph["nodes"] if row["id"] == node_id)
    node_input = next(item for item in node["inputs"] if item["entity"] == entity)
    node_input["columns"].append(column)
    with pytest.raises(ValueError) as error:
        builder.validate_rules(
            graph, _read("geography_assignment"), _read("money_normalization")
        )
    assert str(error.value) == f"{node_id} reads money column {entity}.{column}."


@pytest.mark.parametrize(
    "node_id", [row["id"] for row in _read("transport_graph")["nodes"]]
)
def test_builder_refuses_reference_resolution_param(node_id):
    graph = _read("transport_graph")
    node = next(row for row in graph["nodes"] if row["id"] == node_id)
    node.setdefault("params", {})["reference_resolution"] = "{}"
    with pytest.raises(ValueError) as error:
        builder.validate_rules(
            graph, _read("geography_assignment"), _read("money_normalization")
        )
    assert str(error.value) == f"{node_id} declares a reference_resolution parameter."


@pytest.mark.parametrize(
    ("location", "field"),
    [("assignment", "id"), ("support", "id"), ("support params", "system")],
)
def test_builder_refuses_mismatched_geography_system(location, field):
    graph = _read("transport_graph")
    assignment = _read("geography_assignment")
    support = next(row for row in graph["nodes"] if row["id"] == "be.geo.support")
    declarations = {
        "assignment": assignment["systems"][0],
        "support": support,
        "support params": support["params"],
    }
    declarations[location][field] = "other"
    with pytest.raises(ValueError, match="declare one matching system id"):
        builder.validate_rules(graph, assignment, _read("money_normalization"))


@pytest.mark.parametrize("node_id", ["be.geo.assign", "be.geo.derive", "be.geo.gate"])
@pytest.mark.parametrize("location", ["artifact", "definition"])
def test_builder_refuses_mismatched_geography_binding(node_id, location):
    graph = _read("transport_graph")
    node = next(row for row in graph["nodes"] if row["id"] == node_id)
    if location == "artifact":
        node["artifact_inputs"][0]["name"] = "other"
    else:
        node["params"]["definition"] = "{}"
    with pytest.raises(ValueError) as error:
        builder.validate_rules(
            graph, _read("geography_assignment"), _read("money_normalization")
        )
    assert str(error.value) == (
        f"{node_id} must use the matching geography assignment and support artifact."
    )


def test_builder_requires_uniform_source_household_weights():
    graph = _read("transport_graph")
    create = next(row for row in graph["nodes"] if row["id"] == "be.create")
    del create["params"]["weight_initialization"]
    with pytest.raises(ValueError, match="must initialize uniform source-household"):
        builder.validate_rules(
            graph, _read("geography_assignment"), _read("money_normalization")
        )


_FLEMISH_RULES = "be.rules.flanders_family_benefits_amounts"
_ENCODER = "be.family_benefits.closure"
_RULES_INPUTS = "must use its Child roots, selector and September binding"
_CLOSURE_COVERAGE = "encoder and evidence must cover all 170 roots"
_SELECTOR_OWNERSHIP = "must own each family-benefit selector once"
_TAKEUP_INPUTS = "must use the four determined judgments, CREATE seed"


@pytest.mark.parametrize(
    ("document", "path", "mutate", "message"),
    [
        pytest.param(
            "be.family_benefits",
            (),
            lambda node: node.update(base="be.geo.gate"),
            "must run after calibration and before the battery",
            id="family-benefits-before-calibration",
        ),
        pytest.param(
            "be.terminal",
            (),
            lambda node: node.update(base="be.calibrate"),
            "must run after calibration and before the battery",
            id="terminal-skips-family-benefits",
        ),
        pytest.param(
            "bindings",
            ("periods", "2025-09"),
            lambda period: period.update(end="2025-12-31"),
            "must use the September 2025 calendar month",
            id="binding-period-ends-in-december",
        ),
        pytest.param(
            "graph",
            ("nodes",),
            lambda nodes: nodes.remove(
                next(
                    node
                    for node in nodes
                    if node["id"] == "be.rules.belgium_lgaf_amounts"
                )
            ),
            "must run all eleven family-benefit bindings once",
            id="missing-lgaf-rules-node",
        ),
        pytest.param(
            _FLEMISH_RULES,
            (),
            lambda node: node.update(population="be.calibrate"),
            _RULES_INPUTS,
            id="wrong-rules-population",
        ),
        pytest.param(
            _FLEMISH_RULES,
            ("inputs", 0, "columns"),
            lambda columns: columns.pop(),
            _RULES_INPUTS,
            id="missing-rules-root",
        ),
        pytest.param(
            _FLEMISH_RULES,
            ("outputs", 0),
            lambda output: output.update(dtype="float32"),
            _RULES_INPUTS,
            id="wrong-rules-output-dtype",
        ),
        pytest.param(
            "closure",
            ("entries",),
            lambda entries: entries.pop(),
            _CLOSURE_COVERAGE,
            id="missing-closure-entry",
        ),
        pytest.param(
            _ENCODER,
            ("inputs", 0, "columns"),
            lambda columns: columns.remove("education_enrollment"),
            _CLOSURE_COVERAGE,
            id="encoder-missing-enrolment",
        ),
        pytest.param(
            _ENCODER,
            ("outputs",),
            lambda outputs: outputs.pop(),
            _CLOSURE_COVERAGE,
            id="missing-encoder-output",
        ),
        pytest.param(
            _ENCODER,
            ("params", "rulespec_paths"),
            lambda paths: paths.pop(),
            _CLOSURE_COVERAGE,
            id="missing-encoder-rulespec-path",
        ),
        pytest.param(
            "be.evidence.input_closure",
            ("inputs", 0, "columns"),
            lambda columns: columns.pop(),
            _CLOSURE_COVERAGE,
            id="missing-evidence-column",
        ),
        pytest.param(
            "be.family_benefits.selectors",
            ("outputs",),
            lambda outputs: outputs.append(
                builder.owned(
                    "person", "brussels_family_benefits_child_candidate", "bool"
                )
            ),
            _SELECTOR_OWNERSHIP,
            id="duplicate-selector-output",
        ),
        pytest.param(
            "be.family_benefits.selectors",
            ("outputs", 0),
            lambda output: output.update(dtype="int32"),
            _SELECTOR_OWNERSHIP,
            id="wrong-selector-output-dtype",
        ),
        pytest.param(
            "be.takeup.assign",
            ("artifact_inputs",),
            lambda edges: edges.clear(),
            _TAKEUP_INPUTS,
            id="missing-takeup-surface",
        ),
        pytest.param(
            "be.takeup.assign",
            ("inputs", 0, "columns"),
            lambda columns: columns.pop(),
            _TAKEUP_INPUTS,
            id="missing-takeup-judgment",
        ),
        pytest.param(
            "receipts",
            (),
            lambda receipts: receipts.update(seed_column="other_seed"),
            _TAKEUP_INPUTS,
            id="wrong-receipt-seed",
        ),
        pytest.param(
            "be.gates.terminal",
            ("artifact_inputs",),
            lambda edges: edges.remove(
                next(
                    edge
                    for edge in edges
                    if edge["producer"] == "be.evidence.input_closure"
                )
            ),
            "The battery must read the closure evidence",
            id="missing-closure-evidence-edge",
        ),
        pytest.param(
            "be.export.prepare",
            ("inputs", 0, "columns"),
            lambda columns: columns.remove("receives_flanders_family_benefits"),
            "must read every receipt flag",
            id="missing-export-receipt",
        ),
        pytest.param(
            "be.export.prepare",
            ("inputs", 0, "columns"),
            lambda columns: columns.append(
                "flanders_family_benefits_selected_monthly_amount"
            ),
            "must not slice a simulated money amount",
            id="export-reads-money",
        ),
    ],
)
def test_builder_refuses_family_benefit_document_mutations(
    document, path, mutate, message
):
    graph = _read("transport_graph")
    bindings = _read("axiom_rules_bindings")
    closure = _read("axiom_input_closure")
    receipts = _read("receipt_contract")["receipts"]
    documents = {node["id"]: node for node in graph["nodes"]}
    documents.update(graph=graph, bindings=bindings, closure=closure, receipts=receipts)
    target = documents[document]
    for key in path:
        target = target[key]
    mutate(target)
    with pytest.raises(ValueError, match=message):
        builder.validate_family_benefits(graph, bindings, closure, receipts)


_TOY = "toy_worker_contributions"
_TOY_RULES = f"be.rules.{_TOY}"
_TOY_ENCODER = "be.encode.toy"


def _node(graph, node_id):
    return next(row for row in graph["nodes"] if row["id"] == node_id)


@pytest.fixture(scope="module")
def packaged_documents():
    return (
        _read("transport_graph"),
        _read("axiom_rules_bindings"),
        _read("axiom_input_closure"),
        _read("receipt_contract")["receipts"],
    )


@pytest.fixture
def toy_documents(packaged_documents):
    graph, bindings, closure, receipts = deepcopy(packaged_documents)
    # Invented, so it can't collide with a module the package binds.
    path = "be/toy/worker_contributions.yaml"
    inputs = ["toy_pay", "toy_reference_pay"]
    bindings["periods"]["2025"] = {
        "kind": "calendar_year",
        "start": "2025-01-01",
        "end": "2025-12-31",
    }
    bindings["bindings"].append(
        {
            "id": _TOY,
            "rulespec_path": path,
            "entity": "person",
            "engine_entity": "Person",
            "period": "2025",
            "variables": ["toy_contribution"],
        }
    )
    closure["entries"].extend(
        {
            "rulespec_path": path,
            "entity": "Person",
            "input": name,
            "class": "defaulted",
            "value": 0.0,
        }
        for name in reversed(inputs)
    )
    graph["nodes"].append(
        builder.node(
            "encode.toy",
            "concepts.encode@1",
            population="be.family_benefits",
            params={"rulespec_paths": [path]},
            outputs=[builder.owned("person", name, "float64") for name in inputs],
        )
    )
    graph["nodes"].append(
        builder.node(
            f"rules.{_TOY}",
            "simulate.rules_by_ref@1",
            population="be.family_benefits",
            sources=["rulespec_be"],
            rules_binding=_TOY,
            inputs=[builder.slice_("person", inputs)],
            outputs=[builder.owned("person", "toy_contribution", "float64")],
            params={"variables": ["toy_contribution"]},
        )
    )
    evidence = _node(graph, "be.evidence.input_closure")["inputs"][0]
    evidence["columns"] = sorted(evidence["columns"] + inputs)
    return graph, bindings, closure, receipts


def _validate_bindings(graph, bindings, closure, receipts):
    builder.validate_family_benefits(graph, bindings, closure, receipts)
    builder.validate_other_bindings(graph, bindings, closure)


def test_packaged_bindings_are_family_benefits_and_four_income_rules(
    packaged_documents,
):
    _, bindings, _, _ = packaged_documents
    assert len(builder.family_benefit_bindings(bindings)) == 11
    assert [row["id"] for row in builder.other_bindings(bindings)] == [
        "worker_contributions",
        "self_employed_contributions",
        "individual_income_tax",
        "low_income_credit",
    ]
    assert len(bindings["bindings"]) == 15
    _validate_bindings(*packaged_documents)


def test_other_binding_leaves_family_nodes_unchanged(toy_documents, packaged_documents):
    _, bindings, closure, _ = toy_documents
    graph, family, _, _ = packaged_documents
    packaged = builder.family_benefit_bindings(family)
    assert builder.family_benefit_bindings(bindings) == packaged
    assert builder.other_bindings(bindings) == [
        *builder.other_bindings(family),
        bindings["bindings"][-1],
    ]
    generated = builder.family_benefit_rule_nodes(
        bindings, closure, _read("concept_mapping")
    )
    ids = {row["id"] for row in packaged}
    assert list(generated) == [
        row
        for row in graph["nodes"]
        if row["id"] == _ENCODER or row.get("rules_binding") in ids
    ]
    _validate_bindings(*toy_documents)


@pytest.mark.parametrize(
    ("mutate", "column"),
    [
        (lambda nodes, encoder: nodes.remove(encoder), "toy_pay"),
        (lambda nodes, encoder: encoder["outputs"].pop(), "toy_reference_pay"),
        (lambda nodes, encoder: encoder.update(population="be.central"), "toy_pay"),
        (lambda nodes, encoder: encoder["outputs"][0].update(rewrite=True), "toy_pay"),
        (
            lambda nodes, encoder: encoder["outputs"][0].update(ownership="absent"),
            "toy_pay",
        ),
    ],
    ids=["no-encoder", "missing-output", "wrong-population", "rewrite", "absent"],
)
def test_other_binding_requires_input_supplier(toy_documents, mutate, column):
    graph, bindings, closure, _ = toy_documents
    mutate(graph["nodes"], _node(graph, _TOY_ENCODER))
    with pytest.raises(ValueError, match=rf"{_TOY}.*{column}"):
        builder.validate_other_bindings(graph, bindings, closure)


def test_other_binding_refuses_duplicate_suppliers(toy_documents):
    graph, bindings, closure, _ = toy_documents
    encoder = _node(graph, _TOY_ENCODER)
    graph["nodes"].append(
        {**encoder, "id": "be.encode.duplicate", "outputs": encoder["outputs"][:1]}
    )
    with pytest.raises(ValueError, match=rf"{_TOY}.*toy_pay") as error:
        builder.validate_other_bindings(graph, bindings, closure)
    assert _TOY_ENCODER in str(error.value)
    assert "be.encode.duplicate" in str(error.value)


def _supply_reference_pay_directly(documents, **entry):
    """Move toy_reference_pay from the encoder to be.toy.group."""
    graph, _, closure, _ = documents
    reference_pay = _node(graph, _TOY_ENCODER)["outputs"].pop()
    graph["nodes"].append(
        builder.node(
            "toy.group",
            "transport.group_columns@1",
            population="be.family_benefits",
            outputs=[reference_pay],
        )
    )
    _toy_entry(closure, "toy_reference_pay").update(entry)


def _toy_entry(closure, name):
    (row,) = (row for row in closure["entries"] if row["input"] == name)
    return row


_BY_NODE = {"class": "encoded", "encoded_by": "graph_node"}


def test_other_binding_accepts_direct_input_supplier(toy_documents):
    _supply_reference_pay_directly(toy_documents, **_BY_NODE, node="be.toy.group")
    _validate_bindings(*toy_documents)


@pytest.mark.parametrize(
    "entry",
    [
        {},
        {**_BY_NODE, "node": "be.toy.other"},
        {"class": "encoded", "encoded_by": "concept_binding"},
    ],
    ids=["default", "another-node", "concept"],
)
def test_direct_supplier_needs_a_closure_entry_that_names_it(toy_documents, entry):
    graph, bindings, closure, _ = toy_documents
    _supply_reference_pay_directly(toy_documents, **entry)
    with pytest.raises(ValueError, match="toy_reference_pay comes from be.toy.group"):
        builder.validate_other_bindings(graph, bindings, closure)


def test_encoder_cannot_supply_an_input_a_node_should(toy_documents):
    graph, bindings, closure, _ = toy_documents
    _toy_entry(closure, "toy_pay").update(**_BY_NODE, node="be.toy.group")
    with pytest.raises(ValueError, match=f"toy_pay comes from {_TOY_ENCODER}"):
        builder.validate_other_bindings(graph, bindings, closure)


@pytest.mark.parametrize("duplicate", [False, True], ids=["missing", "duplicate"])
def test_other_binding_requires_one_rules_node(toy_documents, duplicate):
    graph, bindings, closure, _ = toy_documents
    rules = _node(graph, _TOY_RULES)
    if duplicate:
        graph["nodes"].append({**rules, "id": "be.rules.duplicate"})
    else:
        graph["nodes"].remove(rules)
    with pytest.raises(ValueError, match=_TOY):
        builder.validate_other_bindings(graph, bindings, closure)


@pytest.mark.parametrize("reference", [{}, {"rules_binding": "unknown"}])
def test_rules_node_requires_known_binding(toy_documents, reference):
    graph, bindings, closure, _ = toy_documents
    graph["nodes"].append(
        builder.node("rules.orphan", "simulate.rules_by_ref@1", **reference)
    )
    with pytest.raises(ValueError, match=r"^be\.rules\.orphan"):
        builder.validate_other_bindings(graph, bindings, closure)


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "be.rules.misnamed"},
        {"population": "be.central"},
        {"sources": []},
        {"params": {"variables": ["toy_contribution"], "period": "2025"}},
        {"inputs": [builder.slice_("person", ["toy_reference_pay", "toy_pay"])]},
        {"outputs": [builder.owned("household", "toy_contribution", "float64")]},
        {"outputs": [builder.owned("person", "toy_contribution", "float32")]},
        {"outputs": [{"entity": "person", "column": "toy_contribution"}]},
        {"outputs": [builder.owned("person", "other_amount", "float64")]},
    ],
)
def test_other_binding_requires_matching_rules_node(toy_documents, changes):
    graph, bindings, closure, _ = toy_documents
    _node(graph, _TOY_RULES).update(changes)
    with pytest.raises(ValueError, match=_TOY):
        builder.validate_other_bindings(graph, bindings, closure)


def _give_toy_its_own_year(bindings):
    """The income rules share the label 2025, so a fault there would name them."""
    bindings["bindings"][-1]["period"] = "2024"
    bindings["periods"]["2024"] = builder.calendar_period("2024")


def test_other_binding_requires_declared_period(toy_documents):
    graph, bindings, closure, _ = toy_documents
    _give_toy_its_own_year(bindings)
    builder.validate_other_bindings(graph, bindings, closure)
    del bindings["periods"]["2024"]
    with pytest.raises(ValueError, match=_TOY):
        builder.validate_other_bindings(graph, bindings, closure)


@pytest.mark.parametrize(
    "node_id",
    ["be.export.prepare", "be.targets.prepare", "be.calibrate", "be.gates.terminal"],
)
def test_other_binding_variables_stay_out_of_calibration_battery_and_export(
    toy_documents, node_id
):
    graph, bindings, closure, _ = toy_documents
    inputs = _node(graph, node_id)["inputs"]
    if node_id == "be.calibrate":
        inputs.append(builder.slice_("person", ["toy_contribution"]))
    else:
        next(item for item in inputs if item["entity"] == "person")["columns"].append(
            "toy_contribution"
        )
    with pytest.raises(ValueError, match=node_id):
        builder.validate_other_bindings(graph, bindings, closure)


@pytest.mark.parametrize(
    "changes",
    [
        {"entity": "household"},
        {"engine_entity": "Household"},
        {"views": []},
        {"views": None},
        {"views": [{"logical_entity": "Person"}]},
    ],
)
def test_other_bindings_require_person_without_views(toy_documents, changes):
    _, bindings, _, _ = toy_documents
    bindings["bindings"][-1].update(changes)
    with pytest.raises(ValueError, match=_TOY):
        builder.other_bindings(bindings)


@pytest.mark.parametrize("entity", ["Child", "Person"])
def test_family_binding_refuses_multiple_views(toy_documents, entity):
    _, bindings, _, _ = toy_documents
    first = bindings["bindings"][0]
    first["views"].append({"logical_entity": entity})
    with pytest.raises(ValueError, match=first["id"]):
        builder.family_benefit_bindings(bindings)


_FAMILY_COUNT = "must run all eleven family-benefit bindings once"


def test_extra_child_binding_still_fails_family_count(toy_documents, monkeypatch):
    graph, bindings, _, _ = toy_documents
    first = bindings["bindings"][0]
    amount = "extra_child_amount"
    extra = {
        **deepcopy(first),
        "id": "extra_child",
        "variables": [amount],
        "views": [{**first["views"][0], "outside": {amount: 0.0}}],
    }
    bindings["bindings"].append(extra)
    graph["nodes"].append(
        {
            **deepcopy(_node(graph, f"be.rules.{first['id']}")),
            "id": "be.rules.extra_child",
            "rules_binding": "extra_child",
            "outputs": [builder.owned("person", amount, "float64")],
            "params": {"variables": [amount]},
        }
    )
    _node(graph, _ENCODER)["params"]["rulespec_paths"].append(extra["rulespec_path"])
    with pytest.raises(ValueError, match=_FAMILY_COUNT):
        builder.validate_family_benefits(*toy_documents)
    # Only the count refuses it: the twelfth binding is otherwise complete.
    monkeypatch.setattr(builder, "FAMILY_BENEFIT_BINDING_COUNT", 12)
    builder.validate_family_benefits(*toy_documents)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda nodes, rules, bindings: rules.update(id="be.rules.renamed"),
        lambda nodes, rules, bindings: nodes.append({**rules, "id": "be.rules.second"}),
        lambda nodes, rules, bindings: bindings.__setitem__(1, bindings[0]),
    ],
    ids=["renamed-node", "second-node", "repeated-binding"],
)
def test_family_bindings_run_once_under_their_own_names(toy_documents, mutate):
    graph, bindings, _, _ = toy_documents
    mutate(graph["nodes"], _node(graph, _FLEMISH_RULES), bindings["bindings"])
    with pytest.raises(ValueError, match=_FAMILY_COUNT):
        builder.validate_family_benefits(*toy_documents)


def test_family_binding_requires_one_month_of_the_policy_year(toy_documents):
    _, bindings, _, _ = toy_documents
    bindings["bindings"][0]["period"] = "2025"
    with pytest.raises(
        ValueError, match=r"must name one calendar month in 2025\. Found \['2025', "
    ):
        builder.validate_family_benefits(*toy_documents)


def _bundle_at(directory, value):
    """Write a package folder that holds only a bundle with this target period."""
    (directory / "spec").mkdir(parents=True)
    (directory / "spec/bundle.yaml").write_text(
        f"dataset_run:\n  target_period: {value}\n"
    )
    return directory


def test_policy_year_is_the_bundle_target_period(tmp_path, monkeypatch):
    assert builder.policy_year() == generator.POLICY_YEAR == 2025
    monkeypatch.setattr(builder, "BE", _bundle_at(tmp_path / "be", 2031))
    assert builder.policy_year() == 2031


def _generator_year(root, value):
    """Run a copy of the generator beside a bundle that holds this year.

    The generator finds the package from its own path, so a copy in another
    tree reads that tree's bundle.
    """
    tool = root / "tools" / Path(generator.__file__).name
    tool.parent.mkdir()
    shutil.copyfile(generator.__file__, tool)
    _bundle_at(root / generator.SPEC.relative_to(builder.ROOT), value)
    return runpy.run_path(str(tool))["POLICY_YEAR"]


# YAML 1.1 reads 33:45 as the base-60 integer 2025. The bundle compiler reads
# YAML 1.2, where it is text.
@pytest.mark.parametrize(
    "value", ['"2025"', "true", "2025.0", "null", "[2025]", "33:45"]
)
def test_policy_year_refuses_anything_but_an_integer(tmp_path, monkeypatch, value):
    monkeypatch.setattr(builder, "BE", _bundle_at(tmp_path / "be", value))
    with pytest.raises(ValueError, match="target_period must be an integer year"):
        builder.policy_year()
    with pytest.raises(ValueError, match="target_period must be an integer year"):
        _generator_year(tmp_path, value)


# YAML 1.1 reads 02025 as octal, which is 1045.
@pytest.mark.parametrize("value", [2031, "02025"])
def test_both_tools_read_the_year_the_bundle_compiler_reads(
    tmp_path, monkeypatch, value
):
    bundle = _bundle_at(tmp_path / "be", value)
    compiled = load_yaml12_file(bundle / "spec/bundle.yaml")
    expected = compiled["dataset_run"]["target_period"]
    assert expected == int(value)
    monkeypatch.setattr(builder, "BE", bundle)
    assert builder.policy_year() == _generator_year(tmp_path, value) == expected


@pytest.mark.parametrize(
    ("year", "cutoffs"),
    [(2025, [6, 25, 5, 25]), (2026, [7, 25, 6, 25]), (2027, [8, 25, 7, 25])],
)
def test_only_the_birth_year_cutoffs_move_with_the_year(year, cutoffs):
    rows = builder.schemes(year)
    assert [row[:3] for row in rows] == [
        ("flanders_family_benefits", "BE2", "dutch"),
        ("brussels_family_benefits", "BE1", "brussels_bilingual"),
        ("wallonia_family_benefits", "BE3", "french"),
        ("german_speaking_community_family_benefits", "BE3", "german"),
    ]
    assert [row[3] for row in rows] == cutoffs


def _move_family(bindings, label):
    """Declare this period under its own label and point the family bindings at it.

    The income bindings keep their own year.
    """
    others = {row["period"] for row in builder.other_bindings(bindings)}
    bindings["periods"] = {
        name: period for name, period in bindings["periods"].items() if name in others
    }
    bindings["periods"][label] = builder.calendar_period(label)
    for row in builder.family_benefit_bindings(bindings):
        row["period"] = label


def test_family_period_returns_the_one_declared_month(packaged_documents):
    bindings = deepcopy(packaged_documents[1])
    assert builder.family_period(bindings, 2025) == (
        "2025-09",
        {"kind": "calendar_month", "start": "2025-09-01", "end": "2025-09-30"},
    )
    _move_family(bindings, "2026-01")
    assert builder.family_period(bindings, 2026) == (
        "2026-01",
        {"kind": "calendar_month", "start": "2026-01-01", "end": "2026-01-31"},
    )


def _relabel_month(bindings):
    bindings["periods"] = {"september": bindings["periods"]["2025-09"]}
    for row in bindings["bindings"]:
        row["period"] = "september"


_ONE_MONTH = "must name one calendar month in"
_SEPTEMBER = "must use the September 2025 calendar month"


@pytest.mark.parametrize(
    ("mutate", "year", "message"),
    [
        (lambda bindings: None, 2026, rf"{_ONE_MONTH} 2026\. Found \['2025-09'\]"),
        (
            lambda bindings: bindings["bindings"][3].update(period="2025-10"),
            2025,
            rf"{_ONE_MONTH} 2025\. Found \['2025-09', '2025-10'\]",
        ),
        (
            lambda bindings: bindings["bindings"][3].pop("period"),
            2025,
            rf"{_ONE_MONTH} 2025\. Found \['2025-09', 'None'\]",
        ),
        (
            lambda bindings: _move_family(bindings, "2025"),
            2025,
            rf"{_ONE_MONTH} 2025\. Found \['2025'\]",
        ),
        (_relabel_month, 2025, rf"{_ONE_MONTH} 2025\. Found \['september'\]"),
        (
            lambda bindings: bindings["bindings"].clear(),
            2025,
            rf"{_ONE_MONTH} 2025\. Found \[\]",
        ),
        (
            lambda bindings: bindings["periods"]["2025-09"].update(start="2025-09-02"),
            2025,
            _SEPTEMBER,
        ),
        (
            lambda bindings: bindings["periods"]["2025-09"].update(kind="custom"),
            2025,
            _SEPTEMBER,
        ),
        (
            lambda bindings: bindings["periods"].update(
                {"2025-09": builder.calendar_period("2025-10")}
            ),
            2025,
            _SEPTEMBER,
        ),
        (lambda bindings: bindings["periods"].clear(), 2025, _SEPTEMBER),
    ],
    ids=[
        "month-in-another-year",
        "two-months",
        "no-period",
        "whole-year",
        "key-is-not-a-month",
        "no-family-binding",
        "starts-on-the-second",
        "wrong-kind",
        "key-names-another-month",
        "undeclared",
    ],
)
def test_family_period_refuses(packaged_documents, mutate, year, message):
    bindings = deepcopy(packaged_documents[1])
    mutate(bindings)
    with pytest.raises(ValueError, match=message):
        builder.family_period(bindings, year)


def test_family_messages_name_the_declared_month(packaged_documents):
    graph, bindings, closure, receipts = deepcopy(packaged_documents)
    _move_family(bindings, "2025-11")
    builder.validate_family_benefits(graph, bindings, closure, receipts, 2025)
    rules = _node(graph, _FLEMISH_RULES)
    rules["population"] = "be.calibrate"
    with pytest.raises(ValueError, match="selector and November binding"):
        builder.validate_family_benefits(graph, bindings, closure, receipts, 2025)
    bindings["periods"]["2025-11"]["end"] = "2025-12-31"
    with pytest.raises(ValueError, match="use the November 2025 calendar month"):
        builder.validate_family_benefits(graph, bindings, closure, receipts, 2025)


def test_family_checks_default_to_the_policy_year(packaged_documents, monkeypatch):
    graph = packaged_documents[0]
    monkeypatch.setattr(builder, "policy_year", lambda: 2026)
    with pytest.raises(ValueError, match=f"{_ONE_MONTH} 2026"):
        builder.validate_family_benefits(*packaged_documents)
    with pytest.raises(ValueError, match="Incorrect geography or cohort cut-off"):
        builder.check_family_benefit_geography(graph)
    builder.validate_family_benefits(*packaged_documents, 2025)
    builder.check_family_benefit_geography(graph, 2025)


@pytest.mark.parametrize("year", [2025, 2026, 2027])
def test_selectors_pass_only_for_their_own_year(year):
    graph = {"nodes": builder.family_benefit_geography_nodes(year)}
    builder.check_family_benefit_geography(graph, year)
    for other in {2025, 2026, 2027} - {year}:
        with pytest.raises(
            ValueError, match="cohort cut-off for flanders_family_benefits"
        ):
            builder.check_family_benefit_geography(graph, other)


_YEAR_FILES = (
    "money_normalization",
    "target_references",
    "axiom_rules_bindings",
    "axiom_input_closure",
)


def _year_documents(year=2025, label="2025-09", read=_read):
    """The four files that state the policy year, moved to this year and month."""
    documents = {name: read(name) for name in _YEAR_FILES}
    documents["money_normalization"]["target_period"] = year
    for row in documents["target_references"]["target_references"]:
        row["period"] = year
    _move_family(documents["axiom_rules_bindings"], label)
    for entry in documents["axiom_input_closure"]["entries"]:
        if entry["input"] == builder.BENEFIT_YEAR:
            entry["value"] = year
    return documents


def _check_year(year, documents):
    builder.check_policy_year(year, *(documents[name] for name in _YEAR_FILES))


def _replace_documents(monkeypatch, documents):
    read = builder.read
    monkeypatch.setattr(
        builder,
        "read",
        lambda name: documents[name] if name in documents else read(name),
    )


def test_documents_refuse_a_package_without_family_bindings(monkeypatch):
    documents = _year_documents()
    documents["axiom_rules_bindings"]["bindings"].clear()
    _replace_documents(monkeypatch, documents)
    with pytest.raises(ValueError, match=rf"{_ONE_MONTH} 2025\. Found \[\]"):
        builder.documents()


def test_income_rules_refuse_another_policy_year(monkeypatch):
    """Their law is 2025's, so a 2026 build needs new bindings first."""
    monkeypatch.setattr(builder, "policy_year", lambda: 2026)
    _replace_documents(monkeypatch, _year_documents(2026, "2026-01"))
    with pytest.raises(ValueError, match="Income bindings must run for 2026"):
        builder.documents()


def test_documents_follow_the_policy_year(monkeypatch, tmp_path):
    turn_pay_off(monkeypatch, tmp_path)
    packaged = json.loads(json.dumps(builder.documents()["transport_graph.json"]))
    monkeypatch.setattr(builder, "policy_year", lambda: 2026)
    documents = _year_documents(2026, "2026-01", builder.read)
    # The one money factor ends in 2025, so a 2026 build needs money it doesn't
    # age. The next test shows the packaged file refused.
    documents["money_normalization"] = {
        **_read("money_normalization_hold_fixed"),
        "target_period": 2026,
    }
    _replace_documents(monkeypatch, documents)
    graph = json.loads(json.dumps(builder.documents()["transport_graph.json"]))
    changed = {
        new["id"]
        for new, old in zip(graph["nodes"], packaged["nodes"], strict=True)
        if new != old
    }
    assert changed == {"be.family_benefits.selectors", "be.export.prepare"}
    assert _node(graph, "be.export.prepare")["params"]["time_period"] == 2026
    for document, year in ((packaged, 2025), (graph, 2026)):
        (status,) = [
            text for text in document["pending_outputs"] if "are normalized to" in text
        ]
        assert f"are normalized to {year} euros inside the build only." in status
    builder.check_family_benefit_geography(graph)


def test_money_aged_to_another_year_is_refused(monkeypatch, tmp_path):
    turn_pay_off(monkeypatch, tmp_path)
    monkeypatch.setattr(builder, "policy_year", lambda: 2026)
    _replace_documents(monkeypatch, _year_documents(2026, "2026-01", builder.read))
    with pytest.raises(ValueError, match="ages money to 2025, not the declared"):
        builder.documents()
    graph, money = _read("transport_graph"), _read("money_normalization")
    aging = _read("reference_aging")
    builder.validate_money(graph, money, aging, 2025)
    with pytest.raises(ValueError, match="cy2025_observed doesn't cover 2026"):
        builder.validate_money(graph, money, aging, 2026)


def test_a_factor_chosen_through_a_profile_is_refused():
    graph, money = _read("transport_graph"), _read("money_normalization")
    # This factor carries the wrong purpose, so choosing it must never pass.
    unfit = "rsz_ordinary_remuneration_cy2024_to_cy2025_observed"
    money["factor_profile"] = {
        "dimension": "money_factor",
        "profiles": ["central"],
        "central_profile": "central",
    }
    for entry in money["index_family_factors"].values():
        if entry.pop("factor_id", None) is not None:
            entry["factors"] = {"central": unfit}
    # The shared schema accepts the file, so only the builder can refuse it.
    validate_money_normalization(deepcopy(money))
    with pytest.raises(ValueError, match="not chosen through a factor profile"):
        builder.validate_money(graph, money, _read("reference_aging"), 2025)


def _money_reads(graph):
    builder.validate_rules(
        graph, _read("geography_assignment"), _read("money_normalization")
    )


@pytest.mark.parametrize(
    ("node_id", "entity", "column", "message"),
    [
        ("be.targets.prepare", "person", "interest_income", "reads money column"),
        ("be.export.prepare", "household", "rent_cents", "reads money column"),
        ("be.export.prepare", "person", "rental_income", "reads barred money column"),
        (
            "be.export.prepare",
            "person",
            "realized_capital_gains",
            "reads barred money column",
        ),
        (
            "be.export.prepare",
            "person",
            "realized_capital_gains_cents",
            "reads barred money column",
        ),
        (
            "be.targets.prepare",
            "person",
            "rental_income_cents",
            "reads barred money column",
        ),
    ],
)
def test_calibration_and_export_nodes_never_read_money(
    node_id, entity, column, message
):
    graph = _read("transport_graph")
    _money_reads(graph)
    item = next(
        item for item in _node(graph, node_id)["inputs"] if item["entity"] == entity
    )
    item["columns"].append(column)
    with pytest.raises(ValueError) as error:
        _money_reads(graph)
    assert str(error.value) == f"{node_id} {message} {entity}.{column}."


@pytest.mark.parametrize(
    ("column", "message"),
    [
        ("employment_income", "reads money column"),
        ("employment_income_cents", "reads money column"),
        ("public_pension_income", "reads money column"),
        ("interest_income", "reads money column"),
        ("rental_income", "reads barred money column"),
        ("realized_capital_gains", "reads barred money column"),
    ],
)
def test_a_node_that_only_rewrites_money_still_reads_it(column, message):
    # The executor gives a kernel the old values of every column it rewrites,
    # so the node reads money that its inputs don't name.
    output = builder.owned("person", column, "float64")
    node = builder.node(
        "toy.map",
        "transport.quantile_map@1",
        population=builder.FAMILY_BENEFITS,
        inputs=[builder.slice_("person", ("age",))],
        outputs=[output],
    )
    graph = _read("transport_graph")
    graph["nodes"].append(node)
    _money_reads(graph)
    output["rewrite"] = True
    with pytest.raises(ValueError) as error:
        _money_reads(graph)
    assert str(error.value) == f"be.toy.map {message} person.{column}."


@pytest.mark.parametrize(
    "node_id", [row["id"] for row in _read("transport_graph")["nodes"]]
)
def test_no_node_may_declare_materialized_expand_outputs(node_id):
    # Even an empty list is refused, so no node can start to use the parameter.
    graph = _read("transport_graph")
    params = _node(graph, node_id).setdefault("params", {})
    params["materialized_expand_outputs"] = []
    with pytest.raises(ValueError) as error:
        _money_reads(graph)
    assert str(error.value) == (
        f"{node_id} declares a materialized_expand_outputs parameter."
    )


def test_a_named_money_reader_may_not_claim_materialized_outputs(monkeypatch):
    # The executor gives a kernel the old values of the columns it claims here,
    # though the node lists them as neither inputs nor rewrites.
    pay = ("person", "employment_income")
    monkeypatch.setitem(builder.MONEY_READERS, "be.toy.map", {pay})
    node = builder.node(
        "toy.map",
        "transport.quantile_map@1",
        population=builder.FAMILY_BENEFITS,
        outputs=[builder.owned(*pay, "float64")],
    )
    graph = _read("transport_graph")
    graph["nodes"].append(node)
    _money_reads(graph)
    node["params"] = {"materialized_expand_outputs": ["person.employment_income"]}
    with pytest.raises(ValueError, match=r"be\.toy\.map declares a materialized_"):
        _money_reads(graph)


def test_a_named_reader_may_rewrite_only_the_money_it_is_named_for(monkeypatch):
    pay = ("person", "employment_income")
    monkeypatch.setitem(builder.MONEY_READERS, "be.toy.map", {pay})
    node = builder.node(
        "toy.map",
        "transport.quantile_map@1",
        population=builder.FAMILY_BENEFITS,
        outputs=[{**builder.owned(*pay, "float64"), "rewrite": True}],
    )
    graph = _read("transport_graph")
    graph["nodes"].append(node)
    _money_reads(graph)
    node["outputs"].append(
        {**builder.owned("person", "interest_income", "float64"), "rewrite": True}
    )
    with pytest.raises(
        ValueError, match=r"be\.toy\.map reads money column person\.interest_income"
    ):
        _money_reads(graph)


@pytest.mark.parametrize(
    "column",
    [
        "rental_income",
        "rental_income_cents",
        "realized_capital_gains",
        "realized_capital_gains_cents",
    ],
)
def test_naming_a_reader_does_not_open_a_barred_column(monkeypatch, column):
    # Without the bar, a named reader could copy the amounts into a new column
    # that no money check knows, and the export could then take that column.
    cell = ("person", column)
    monkeypatch.setitem(builder.MONEY_READERS, "be.toy.map", {cell})
    graph = _read("transport_graph")
    graph["nodes"].append(
        builder.node(
            "toy.map",
            "transport.quantile_map@1",
            population=builder.FAMILY_BENEFITS,
            inputs=[builder.slice_("person", (column,))],
            outputs=[builder.owned("person", "toy_amount", "float64")],
        )
    )
    with pytest.raises(ValueError) as error:
        _money_reads(graph)
    assert str(error.value) == f"be.toy.map reads barred money column person.{column}."


def test_only_the_normalizer_names_donor_capital_gains():
    """No gate, export or other packaged node carries them, under either name."""
    named = {
        row["id"]
        for row in _read("transport_graph")["nodes"]
        if "realized_capital_gains" in json.dumps(row)
    }
    assert named == {builder.MONEY_NORMALIZER}


def test_a_listed_money_reader_must_run_after_calibration(monkeypatch):
    graph = _read("transport_graph")
    cell = ("person", "interest_income")
    monkeypatch.setitem(builder.MONEY_READERS, "be.targets.prepare", {cell})
    with pytest.raises(ValueError, match="may read money only on be.family_benefits"):
        _money_reads(graph)


_COMPARED = {resource: _read(resource) for resource in builder.COMPARISON_NODES}
_COMPARED_ENTRIES = {
    entry["name"]: entry
    for entry in _read("reference_inventory")["resolved_reads"]
    if entry["reference_set"] in {"holdout", "diagnostic"}
}


def _check_ancestry(graph):
    builder.check_comparison_ancestry(graph, _COMPARED)


def _reader(population, params, **kwargs):
    return builder.node(
        "toy.reader",
        "targets.compile@1",
        population=population,
        sources=[builder.FACTS],
        params=params,
        **kwargs,
    )


def _embedded(*rows):
    return {"references": json.dumps({"target_references": rows})}


def _carriers(resource):
    """Parameters that select a compared document or hold a row of it."""
    row = _COMPARED[resource]["target_references"][0]
    selector = row["ledger_selector"]
    (semantic,) = _COMPARED_ENTRIES[row["name"]]["semantic_facts"]
    operand = next(
        fact
        for item in _COMPARED[resource]["target_references"]
        for fact in _COMPARED_ENTRIES[item["name"]]["operand_facts"]
    )
    unlabelled = {**row, "name": "other", "metadata": {}}
    return {
        "document": {"references": builder.select(resource)},
        "file-name": {"references": builder.select(f"{resource}.json")},
        "digest": {"references_sha256": builder.select(resource, "sha256")},
        "part": {"rows": [builder.select(resource, "value", "target_references")]},
        "row": _embedded(row),
        "renamed-row": _embedded({**row, "name": "other"}),
        "row-without-metadata": _embedded({**row, "metadata": {}}),
        "renamed-row-without-metadata": _embedded(unlabelled),
        "encoded-twice": {"references": json.dumps(json.dumps([unlabelled]))},
        "encoded-inside": _embedded({"row": json.dumps(row)}),
        "fact-key": {"keys": [{"aggregate_fact_key": selector["aggregate_fact_key"]}]},
        "listed-fact-key": {"keys": [selector["aggregate_fact_key"]]},
        "semantic-key": {"keys": [semantic["semantic_fact_key"]]},
        "operand-key": {"keys": {operand["aggregate_fact_key"]: 1}},
        "key-inside-text": {"seed_stream": f"see {selector['aggregate_fact_key']}."},
        # The parameters themselves name the row or its document.
        "row-name": {"name": row["name"]},
        "reference-set": {"reference_set": _COMPARED[resource]["reference_set"]},
    }


_CARRIERS = [
    pytest.param(resource, params, id=f"{resource}-{form}")
    for resource in _COMPARED
    for form, params in _carriers(resource).items()
]
_CARRIES_DIAGNOSTICS = _carriers("diagnostic_references")


@pytest.mark.parametrize("population", ["be.open", "be.central"])
@pytest.mark.parametrize("resource, params", _CARRIERS)
def test_compared_rows_never_run_before_calibration(population, resource, params):
    graph = _read("transport_graph")
    _check_ancestry(graph)
    reader = _reader(population, params)
    graph["nodes"].append(reader)
    with pytest.raises(ValueError) as error:
        _check_ancestry(graph)
    assert str(error.value) == (
        f"be.toy.reader selects or embeds {resource}.json, or a fact its rows read, "
        "and calibration waits for it. Those rows are compared with the calibrated model, so nothing "
        "that can move its weights may hold them."
    )
    reader["population"] = builder.FAMILY_BENEFITS
    _check_ancestry(graph)


@pytest.mark.parametrize("resource", _COMPARED)
def test_every_compared_row_is_known_by_its_selector(resource):
    for row in _COMPARED[resource]["target_references"]:
        graph = _read("transport_graph")
        params = _embedded({**row, "name": "other", "metadata": {}})
        graph["nodes"].append(_reader("be.central", params))
        with pytest.raises(ValueError, match=f"selects or embeds {resource}"):
            _check_ancestry(graph)


_NOT_APPROVED = "be.toy.reader holds references that aren't a whole approved file"


@pytest.mark.parametrize("resource", builder.CALIBRATION_REFERENCES)
def test_an_approved_file_may_run_before_calibration(resource):
    """By selection, or as a copy equal to the packaged file."""
    copied = _read(resource)
    for params in (
        {"references": builder.select(resource)},
        {"references": builder.select(f"{resource}.json")},
        {"references": json.dumps(copied, indent=1)},
        {"references": json.dumps(json.dumps(copied, sort_keys=True))},
    ):
        graph = _read("transport_graph")
        graph["nodes"].append(_reader("be.central", params))
        _check_ancestry(graph)


@pytest.mark.parametrize("resource", builder.CALIBRATION_REFERENCES)
def test_part_of_an_approved_file_or_a_changed_one_is_refused(resource):
    rows = _read(resource)["target_references"]
    changed = _read(resource)
    changed["target_references"][0]["period"] = 2026
    for params in (
        _embedded(*rows),
        {"references": json.dumps(changed)},
        {"rows": [rows[0]]},
        {"selector": {"record_set_id": rows[0]["ledger_selector"]["record_set_id"]}},
    ):
        graph = _read("transport_graph")
        graph["nodes"].append(_reader("be.central", params))
        with pytest.raises(ValueError, match=_NOT_APPROVED):
            _check_ancestry(graph)


def _with_a_second_document():
    """mass_references with calibration's rows nested in it, one of them swapped."""
    mass, nested = _read("mass_references"), _read("target_references")
    holdout = next(
        row
        for row in _COMPARED["holdout_references"]["target_references"]
        if row["name"] == "fpb_net_mixed_income"
    )
    nested["target_references"][0]["ledger_selector"] = holdout["ledger_selector"]
    return {**mass, "other": nested}


def test_calibration_never_selects_part_of_an_approved_file(monkeypatch):
    changed = _with_a_second_document()
    _replace_documents(monkeypatch, {"mass_references": changed})
    graph = _read("transport_graph")
    _check_ancestry(graph)
    part = builder.select("mass_references", "json", "other")
    for name in ("be.targets.prepare", "be.targets.compile"):
        for selection in (part, [part], {**part, "resource": "mass_references.json"}):
            graph = _read("transport_graph")
            _node(graph, name)["params"]["references"] = selection
            with pytest.raises(
                ValueError, match=f"{name} selects part of an approved reference file"
            ):
                _check_ancestry(graph)


@pytest.mark.parametrize("mapping", [UserDict, MappingProxyType])
def test_a_graph_holds_nothing_but_plain_json(mapping):
    """Composition reads any mapping, and the checks read only dictionaries."""
    graph = _read("transport_graph")
    params = _node(graph, "be.targets.compile")["params"]
    params["references"] = mapping(builder.select("mass_references", "json", "other"))
    with pytest.raises(ValueError, match="The graph must be plain JSON"):
        _check_ancestry(graph)


def test_an_approved_file_never_names_a_compared_fact():
    """In a second document, in a label or inside other text."""
    inventory = _read("reference_inventory")

    def check(references):
        builder.check_calibration_reads([references], _COMPARED, inventory)

    for resource in builder.CALIBRATION_REFERENCES:
        check(_read(resource))
    with pytest.raises(ValueError, match="mass references name .* outside a selector"):
        check(_with_a_second_document())
    row = _COMPARED["holdout_references"]["target_references"][0]
    (semantic,) = _COMPARED_ENTRIES[row["name"]]["semantic_facts"]
    for key in (
        row["ledger_selector"]["aggregate_fact_key"],
        semantic["semantic_fact_key"],
    ):
        for value in (key, f"see {key}", json.dumps({"fact": key}), {key: 1}):
            references = _read("target_references")
            references["target_references"][0]["metadata"]["source_snapshot"] = value
            with pytest.raises(ValueError, match=f"references name .*{key}"):
                check(references)
            references["target_references"][0]["metadata"]["activation_status"] = (
                "parked"
            )
            check(references)
            references["description"] = value
            with pytest.raises(ValueError, match=f"references name .*{key}"):
                check(references)


def test_a_selected_resource_is_opened(monkeypatch):
    graph = _read("transport_graph")
    graph["nodes"].append(
        _reader("be.central", {"rows": [builder.select("toy_rows.json")]})
    )
    toy = {"rows": [{"name": "toy"}]}
    _replace_documents(monkeypatch, {"toy_rows": toy})
    _check_ancestry(graph)
    toy["rows"][0]["ledger_source_record_id"] = "any.record"
    with pytest.raises(ValueError, match=_NOT_APPROVED):
        _check_ancestry(graph)
    # The inventory names every compared fact.
    graph["nodes"][-1] = _reader(
        "be.central", {"rows": builder.select("reference_inventory")}
    )
    with pytest.raises(ValueError, match="be.toy.reader selects or embeds"):
        _check_ancestry(graph)


_FACTS = [
    json.loads(line)
    for line in (
        paths_for("microcosm-build").tests / "fixtures/be_work_income_comparators.jsonl"
    )
    .read_text()
    .splitlines()
]
_MIXED = next(
    fact
    for fact in _FACTS
    if fact["layout"]["record_set_id"].endswith(
        "cy2025.household_account.net_mixed_income"
    )
)
_MIXED_RECORD = _MIXED["lineage"]["source_record_id"]
_MIXED_SELECTOR = {
    "source_name": "fpb_economic_outlook",
    "period_value": 2025,
    "record_set_id": _MIXED["layout"]["record_set_id"],
}


def _compared_row(name):
    return next(
        row
        for document in _COMPARED.values()
        for row in document["target_references"]
        if row["name"] == name
    )


def _with_assertion(name):
    """A combination's selector with one more field, and its operands."""
    row = _compared_row(name)
    return {
        "ledger_selector": {**row["ledger_selector"], "assertion": "observation"},
        "value_operation": row["value_operation"],
        "value_operands": row["value_operands"],
    }


def _one_table_7_cell():
    row = _compared_row("rsz_people_with_pay")
    (operand, *_) = row["value_operands"]
    pins = dict(operand["dimension_values"])
    pins["rsz.nace2025_activity"] = pins["rsz.nace2025_activity"][:1]
    return {
        "ledger_selector": {
            **row["ledger_selector"],
            "record_set_id": operand["record_set_id"],
            "dimension_values": pins,
        }
    }


#: Other names for FPB's net mixed income that the shared compiler accepts.
_MIXED_NAMES = {
    "fact-key-aggregate": {"ledger_fact_key": _MIXED["aggregate_fact_key"]},
    "fact-key-semantic": {"ledger_fact_key": _MIXED["semantic_fact_key"]},
    "fact-key-legacy": {"ledger_fact_key": _MIXED["legacy_fact_key"]},
    "source-record-id": {"ledger_source_record_id": _MIXED_RECORD},
    **{
        f"selector-{field}-{form}": {"ledger_selector": {field: value}}
        for field, key in (
            ("aggregate_fact_key", _MIXED["aggregate_fact_key"]),
            ("semantic_fact_key", _MIXED["semantic_fact_key"]),
            ("legacy_fact_key", _MIXED["legacy_fact_key"]),
            ("source_record_id", _MIXED_RECORD),
        )
        for form, value in (("text", key), ("list", [key]))
    },
    "equivalent-selector": {"ledger_selector": _MIXED_SELECTOR},
}
#: What the review put in place of the first Statbel row's selector, and more.
_REPLACED = {
    **_MIXED_NAMES,
    "headcount-with-assertion": _with_assertion("rsz_people_with_pay"),
    "pay-with-assertion": _with_assertion("rsz_pay"),
    "one-roster-member": _one_table_7_cell(),
}


def _rewritten(change):
    """target_references.json whose first active row reads something else."""
    references = _read("target_references")
    row = references["target_references"][0]
    assert row["name"].startswith("statbel_population_by_region_sex_age")
    del row["ledger_selector"]
    row.update(deepcopy(change))
    return references, row


@pytest.mark.parametrize("change", _MIXED_NAMES.values(), ids=_MIXED_NAMES)
def test_the_shared_compiler_accepts_each_name_for_the_fact(change):
    """So each refusal below stops a row that would compile."""
    index = LedgerFactIndex.build(_FACTS)
    if "ledger_selector" in change:
        found = index.matching(change["ledger_selector"])
    else:
        (identifier,) = change.values()
        found = index.lookup(identifier)
    assert [fact["value"] for fact in found] == [39_834_000_000]


@pytest.mark.parametrize("change", _REPLACED.values(), ids=_REPLACED)
def test_a_calibration_node_never_embeds_a_rewritten_row(change):
    graph = _read("transport_graph")
    params = _node(graph, "be.targets.compile")["params"]
    params["references"] = json.dumps(_read("target_references"))
    _check_ancestry(graph)
    params["references"] = json.dumps(_rewritten(change)[0])
    with pytest.raises(
        ValueError, match="be.targets.compile (selects or embeds|holds references)"
    ):
        _check_ancestry(graph)


@pytest.mark.parametrize("params", _MIXED_NAMES.values(), ids=_MIXED_NAMES)
def test_a_parameter_never_names_a_fact_itself(params):
    """The node's own parameters, with no row or document around them."""
    graph = _read("transport_graph")
    reader = _reader("be.central", deepcopy(params))
    graph["nodes"].append(reader)
    with pytest.raises(
        ValueError, match="be.toy.reader (selects or embeds|holds references)"
    ):
        _check_ancestry(graph)
    if params == {"ledger_source_record_id": _MIXED_RECORD}:
        # The inventory lists no record id, so only the field's name gives it away.
        with pytest.raises(ValueError, match=_NOT_APPROVED):
            _check_ancestry(graph)
    reader["population"] = builder.FAMILY_BENEFITS
    _check_ancestry(graph)


def _check_reads(references, inventory=None):
    builder.check_calibration_reads(
        [references], _COMPARED, inventory or _read("reference_inventory")
    )


@pytest.mark.parametrize("change", _REPLACED.values(), ids=_REPLACED)
def test_an_approved_file_never_carries_a_rewritten_row(change):
    references, row = _rewritten(change)
    with pytest.raises(ValueError, match=f"{row['name']} (reads|names) (facts|a fact)"):
        _check_reads(references)
    # Shared code refuses to compile a parked row.
    row["metadata"]["activation_status"] = "parked"
    _check_reads(references)
    # A missing or empty status is active there.
    for status in ({}, {"activation_status": ""}):
        row["metadata"].pop("activation_status", None)
        row["metadata"].update(status)
        with pytest.raises(ValueError, match=row["name"]):
            _check_reads(references)


def test_the_builder_checks_what_the_approved_files_read(monkeypatch):
    references, row = _rewritten(_REPLACED["equivalent-selector"])
    _replace_documents(monkeypatch, {"target_references": references})
    with pytest.raises(ValueError, match=f"{row['name']} reads facts that"):
        builder.documents()


def _reviewed_again(change, **reads):
    """The rewritten file, and an inventory generated again from it."""
    references, row = _rewritten(change)
    inventory = _read("reference_inventory")
    entry = next(
        entry for entry in inventory["resolved_reads"] if entry["name"] == row["name"]
    )
    entry.update(deepcopy(reads), selector_sha256=generator.selector_digest(row))
    return references, inventory


_FIELDS = ("base_facts", "operand_facts", "semantic_facts")


@pytest.mark.parametrize("name", _COMPARED_ENTRIES)
def test_a_new_inventory_never_admits_a_compared_fact(name):
    compared = _compared_row(name)
    change = {
        key: compared[key]
        for key in ("ledger_selector", "value_operation", "value_operands")
        if key in compared
    }
    entry = _COMPARED_ENTRIES[name]
    reads = {field: entry[field] for field in _FIELDS}
    with pytest.raises(ValueError, match=f"reads a fact that .*'{name}'.* compare"):
        _check_reads(*_reviewed_again(change, **reads))


@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("fpb_net_mixed_income", "semantic_facts"),
        ("onss_worker_personal_contributions", "semantic_facts"),
        ("nbb_household_gross_disposable_income", "operand_facts"),
        ("rsz_people_with_pay", "operand_facts"),
        ("rsz_pay", "semantic_facts"),
    ],
)
def test_one_shared_fact_is_enough(name, field):
    """A semantic key, an operand or one roster member, whatever else is read."""
    change = _REPLACED["equivalent-selector"]
    own = {
        "base_facts": [{"aggregate_fact_key": "ledger.aggregate_fact.v2:toy"}],
        "operand_facts": [],
        "semantic_facts": [{"semantic_fact_key": "ledger.semantic_fact.v2:toy"}],
    }
    _check_reads(*_reviewed_again(change, **own))
    own[field] = [*own[field], _COMPARED_ENTRIES[name][field][-1]]
    with pytest.raises(ValueError, match=f"reads a fact that .*'{name}'.* compare"):
        _check_reads(*_reviewed_again(change, **own))


@pytest.mark.parametrize("resource", builder.CALIBRATION_REFERENCES)
def test_an_identifier_outside_the_selector_is_refused(resource):
    references = _read(resource)
    _check_reads(references)
    row = references["target_references"][0]
    for field in ("ledger_fact_key", "ledger_source_record_id"):
        row[field] = "any"
        with pytest.raises(ValueError, match="names a fact outside its selector"):
            _check_reads(references)
        del row[field]


def test_reads_the_inventory_leaves_out_are_refused():
    """An operation that nobody reviewed, or one that the inventory can't list."""
    references, row = _rewritten({})
    row["ledger_selector"] = _read("target_references")["target_references"][0][
        "ledger_selector"
    ]
    _check_reads(references)
    # The digest covers the operation, so a reviewed row can't change it alone.
    for operation in (
        "sum",
        "scaled_by_ratio",
        "rolled_forward_by_ratio",
        "linear_combination",
    ):
        row["value_operation"] = operation
        with pytest.raises(
            ValueError, match="reads facts that reference_inventory.json doesn't list"
        ):
            _check_reads(references)
    moved = {**_REPLACED["equivalent-selector"], "value_operation": "sum"}
    moved["value_operands"] = [{"role": "base", "geography_id": "BE2"}]
    own = {
        "base_facts": [{"aggregate_fact_key": "ledger.aggregate_fact.v2:toy"}],
        "operand_facts": [],
        "semantic_facts": [],
    }
    # With a new digest, an operation still needs one that the inventory lists, and a
    # linear combination reads no base fact.
    for operation in ("difference", "linear_combination"):
        change = {**_REPLACED["equivalent-selector"], "value_operation": operation}
        with pytest.raises(ValueError, match=f"because of its operation {operation}"):
            _check_reads(*_reviewed_again(change, **own))
    with pytest.raises(ValueError, match="or its base operand"):
        _check_reads(*_reviewed_again(moved, **own))


def test_the_mass_row_reads_one_fact_by_its_aggregate_key():
    references = _read("mass_references")
    (row,) = references["target_references"]
    _check_reads(references)
    row["ledger_selector"]["aggregate_fact_key"] = _MIXED["aggregate_fact_key"]
    with pytest.raises(ValueError, match="'fpb_net_mixed_income'.* compare"):
        _check_reads(references)
    for selector in (
        {"aggregate_fact_key": [_MIXED["aggregate_fact_key"]]},
        {"semantic_fact_key": _MIXED["semantic_fact_key"]},
        {"legacy_fact_key": _MIXED["legacy_fact_key"]},
        {"source_record_id": _MIXED_RECORD},
        _MIXED_SELECTOR,
    ):
        row["ledger_selector"] = selector
        with pytest.raises(ValueError, match="must read one fact, by its aggregate"):
            _check_reads(references)


def test_a_compared_row_the_inventory_misses_is_refused():
    inventory = _read("reference_inventory")
    inventory["resolved_reads"] = [
        entry for entry in inventory["resolved_reads"] if entry["name"] != "rsz_pay"
    ]
    with pytest.raises(ValueError, match="rsz_pay reads facts that"):
        _check_reads(_read("target_references"), inventory)


def test_a_diagnostic_source_never_runs_before_calibration():
    graph = _read("transport_graph")
    reader = _reader("be.central", {})
    reader["sources"] = ["be_Diagnostic_facts"]
    graph["nodes"].append(reader)
    with pytest.raises(ValueError, match="be.toy.reader reads a diagnostic source"):
        _check_ancestry(graph)
    reader["population"] = builder.FAMILY_BENEFITS
    _check_ancestry(graph)


def _artifact_into_the_problem(graph):
    _node(graph, "be.targets.problem")["artifact_inputs"].append(
        builder.edge("comparison", "toy.reader")
    )


def _later_endpoint(graph):
    graph["endpoints"]["calibration"] = builder.TERMINAL


def _second_reweight(graph):
    graph["nodes"].append(
        builder.node(
            "toy.calibrate",
            "calibrate.ordered_adam@1",
            structural="reweight",
            base=builder.FAMILY_BENEFITS,
        )
    )


def _second_calibration_reads_its_column(graph):
    graph["nodes"].append(
        builder.node(
            "toy.calibrate",
            "calibrate.other@1",
            population=builder.FAMILY_BENEFITS,
            inputs=[builder.slice_("person", ["toy_column"])],
        )
    )


@pytest.mark.parametrize(
    "mutate",
    [
        _artifact_into_the_problem,
        _later_endpoint,
        _second_reweight,
        _second_calibration_reads_its_column,
    ],
)
def test_no_calibration_waits_for_a_diagnostic_comparison(mutate):
    """The comparison sits after calibration, and something calibrates on it."""
    graph = _read("transport_graph")
    column = builder.owned("person", "toy_column", "float64")
    params = _CARRIES_DIAGNOSTICS["document"]
    # First, so the refusal names it before the money normalizer.
    reader = _reader(builder.FAMILY_BENEFITS, params, outputs=[column])
    graph["nodes"].insert(0, reader)
    _check_ancestry(graph)
    mutate(graph)
    with pytest.raises(ValueError, match="be.toy.reader selects or embeds"):
        _check_ancestry(graph)


def test_calibration_never_waits_for_money_aged_by_a_compared_fact():
    """The factor context names FPB's 2025 gross wages, which is a diagnostic."""
    graph = _read("transport_graph")
    _check_ancestry(graph)
    _node(graph, builder.MONEY_NORMALIZER)["population"] = "be.central"
    with pytest.raises(ValueError, match="be.money.normalize selects or embeds"):
        _check_ancestry(graph)


def test_calibration_itself_never_selects_diagnostic_rows():
    graph = _read("transport_graph")
    _node(graph, "be.calibrate")["params"].update(_CARRIES_DIAGNOSTICS["document"])
    with pytest.raises(ValueError, match="be.calibrate selects or embeds"):
        _check_ancestry(graph)


def test_the_builder_refuses_diagnostic_rows_before_calibration(monkeypatch):
    made = builder.calibration_nodes
    reader = _reader("be.central", _CARRIES_DIAGNOSTICS["document"])
    monkeypatch.setattr(
        builder, "calibration_nodes", lambda **options: [*made(**options), reader]
    )
    with pytest.raises(ValueError, match="be.toy.reader selects or embeds"):
        builder.documents()


def test_the_normalizer_runs_once_and_unchanged():
    graph, money = _read("transport_graph"), _read("money_normalization")
    aging = _read("reference_aging")
    normalizer = _node(graph, builder.MONEY_NORMALIZER)
    assert normalizer == json.loads(json.dumps(builder.money_node(money)))
    second = deepcopy(graph)
    second["nodes"].append({**normalizer, "id": "be.money.again"})
    with pytest.raises(ValueError, match="be.money.again normalizes money"):
        _money_reads(second)
    # The no-ageing node differs only in the file it names, and isn't packaged.
    held = "money_normalization_hold_fixed"
    unaged = json.loads(json.dumps(builder.money_node(_read(held), held)))
    assert unaged["params"].pop("declaration") == builder.select(held)
    assert unaged["params"].pop("declaration_sha256") == builder.select(held, "sha256")
    packaged = {**normalizer, "params": dict(normalizer["params"])}
    for name in ("declaration", "declaration_sha256"):
        del packaged["params"][name]
    assert unaged == packaged
    assert held not in json.dumps(graph)
    for nodes in (
        [row for row in graph["nodes"] if row["id"] != normalizer["id"]],
        [
            builder.money_node(_read(held), held) if row == normalizer else row
            for row in graph["nodes"]
        ],
    ):
        with pytest.raises(ValueError, match="must run once with the packaged"):
            builder.validate_money({"nodes": nodes}, money, aging, 2025)


def test_a_new_year_names_every_file_that_states_the_old_one(monkeypatch):
    _check_year(2025, {name: _read(name) for name in _YEAR_FILES})
    monkeypatch.setattr(builder, "policy_year", lambda: 2026)
    with pytest.raises(ValueError, match="don't match the policy year 2026") as error:
        builder.documents()
    for name in _YEAR_FILES:
        assert f"{name}.json" in str(error.value)
    assert "has 18 active rows for another period" in str(error.value)
    assert f"{_ONE_MONTH} 2026. Found ['2025-09']." in str(error.value)


@pytest.mark.parametrize("name", _YEAR_FILES)
def test_policy_year_check_names_only_the_file_that_differs(name):
    documents = _year_documents(2026, "2026-01")
    _check_year(2026, documents)
    with pytest.raises(ValueError) as error:
        _check_year(2026, {**documents, name: _read(name)})
    assert [other for other in _YEAR_FILES if f"{other}.json" in str(error.value)] == [
        name
    ]


def test_policy_year_check_reads_each_german_speaking_benefit_year():
    documents = {name: _read(name) for name in _YEAR_FILES}
    entries = documents["axiom_input_closure"]["entries"]
    years = [entry for entry in entries if entry["input"] == builder.BENEFIT_YEAR]
    assert [entry["value"] for entry in years] == [2025, 2025]
    message = rf"year 2025: axiom_input_closure\.json has {builder.BENEFIT_YEAR} values"
    for entry in years:
        entry["value"] = 2026
        with pytest.raises(ValueError, match=message):
            _check_year(2025, documents)
        entry["value"] = 2025
    entries.remove(years[0])
    with pytest.raises(ValueError, match=message):
        _check_year(2025, documents)


def test_policy_year_check_skips_parked_rows():
    documents = {name: _read(name) for name in _YEAR_FILES}
    rows = documents["target_references"]["target_references"]
    parked = [row for row in rows if row["metadata"]["activation_status"] != "active"]
    assert len(parked) == 40
    for row in parked:
        row["period"] = 2023
    _check_year(2025, documents)
    # Reference selection reads a row without a status as active.
    del parked[0]["metadata"]["activation_status"]
    with pytest.raises(ValueError, match=f"1 active rows.*{parked[0]['name']}"):
        _check_year(2025, documents)


def test_packaged_rule_dates_cover_the_declared_month(packaged_documents):
    bindings = deepcopy(packaged_documents[1])
    builder.check_rule_dates(bindings)
    assert {
        row["id"]
        for row in bindings["bindings"]
        if row["rule_dates"]["last_day"] is None
    } == builder.RULES_WITHOUT_LAST_DAY
    _move_family(bindings, "2025-01")
    with pytest.raises(ValueError) as error:
        builder.check_rule_dates(bindings)
    ids = [row["id"] for row in bindings["bindings"]]
    assert [name for name in ids if name in str(error.value)] == [
        "brussels_family_benefits_eligibility"
    ]
    assert "runs 2025-01-01 to 2025-01-31" in str(error.value)
    assert "give first_day 2025-09-01 and last_day None" in str(error.value)


_HELD_FOR_2025 = {
    "first_day": "2025-01-01",
    "last_day": "2025-12-31",
    "basis": "synthetic",
}


def _dated(label, rule_dates):
    return {
        "periods": {label: builder.calendar_period(label)},
        "bindings": [{"id": _TOY, "period": label, "rule_dates": rule_dates}],
    }


def test_rule_dates_accept_the_year_they_cover():
    builder.check_rule_dates(_dated("2025", _HELD_FOR_2025))


@pytest.mark.parametrize(
    ("label", "rule_dates"),
    [
        ("2026", _HELD_FOR_2025),
        ("2024", _HELD_FOR_2025),
        ("2025", {**_HELD_FOR_2025, "last_day": None}),
        ("2025", {**_HELD_FOR_2025, "last_day": "2025-12-30"}),
        ("2025", {**_HELD_FOR_2025, "first_day": "2025-01-02"}),
        ("2025", {**_HELD_FOR_2025, "first_day": None}),
        ("2025", {**_HELD_FOR_2025, "first_day": "January"}),
        ("2025", {**_HELD_FOR_2025, "basis": ""}),
        ("2025", None),
    ],
    ids=[
        "year-after",
        "year-before",
        "no-last-day",
        "ends-early",
        "starts-late",
        "no-first-day",
        "not-a-date",
        "no-basis",
        "undeclared",
    ],
)
def test_rule_dates_refuse(label, rule_dates):
    with pytest.raises(ValueError, match=f"{_TOY} runs {label}-01-01 to {label}-12-31"):
        builder.check_rule_dates(_dated(label, rule_dates))


def test_one_rule_date_error_lists_every_binding(packaged_documents):
    """Only the family bindings move, so the income ones stay out of the error."""
    bindings = deepcopy(packaged_documents[1])
    _move_family(bindings, "2019-01")
    assert {row["period"] for row in builder.other_bindings(bindings)} == {"2025"}
    with pytest.raises(ValueError) as error:
        builder.check_rule_dates(bindings)
    assert {
        row["id"] for row in bindings["bindings"] if row["id"] in str(error.value)
    } == {
        row["id"]
        for row in builder.family_benefit_bindings(bindings)
        if row["rule_dates"]["first_day"] > "2019-01-01"
    }


@pytest.mark.parametrize(
    "period",
    [
        {"kind": "calendar_year", "start": "2031-01-01", "end": "2031-12-31"},
        {"kind": "calendar_year", "start": "2024-01-01", "end": "2024-01-31"},
        {"kind": "calendar_month", "start": "2024-01-01", "end": "2024-12-31"},
    ],
    ids=["start", "end", "kind"],
)
def test_other_binding_period_matches_its_label(toy_documents, period):
    graph, bindings, closure, _ = toy_documents
    _give_toy_its_own_year(bindings)
    bindings["periods"]["2024"] = period
    with pytest.raises(ValueError, match=rf"{_TOY}.*match its label"):
        builder.validate_other_bindings(graph, bindings, closure)


def test_calendar_period_reads_months_and_years():
    assert builder.calendar_period("2028-02") == {
        "kind": "calendar_month",
        "start": "2028-02-01",
        "end": "2028-02-29",
    }
    assert builder.calendar_period("2025") == {
        "kind": "calendar_year",
        "start": "2025-01-01",
        "end": "2025-12-31",
    }


@pytest.mark.parametrize(
    "label",
    [
        "2025-Q1",
        "2025-13",
        "2025-00",
        "2025-1",
        "2025-",
        "25",
        "0000",
        "abc",
        "",
        2025,
        None,
    ],
)
def test_other_binding_refuses_a_label_that_is_no_month_or_year(toy_documents, label):
    graph, bindings, closure, _ = toy_documents
    assert builder.calendar_period(label) is None
    bindings["bindings"][-1]["period"] = label
    bindings["periods"][label] = {"kind": "calendar_quarter"}
    with pytest.raises(ValueError, match=rf"{_TOY}.*match its label"):
        builder.validate_other_bindings(graph, bindings, closure)


def test_other_binding_refuses_doubled_output(toy_documents):
    graph, bindings, closure, _ = toy_documents
    outputs = _node(graph, _TOY_RULES)["outputs"]
    outputs.append(outputs[0])
    with pytest.raises(ValueError, match="must output exactly its bound variables"):
        builder.validate_other_bindings(graph, bindings, closure)


def test_other_binding_variable_has_one_producer(toy_documents):
    graph, bindings, closure, _ = toy_documents
    graph["nodes"].append(
        builder.node(
            "toy.second",
            "measure.combine@1",
            outputs=[builder.owned("person", "toy_contribution", "float64")],
        )
    )
    with pytest.raises(ValueError, match="must be the only producer of toy_contrib"):
        builder.validate_other_bindings(graph, bindings, closure)


def test_bindings_have_unique_ids(toy_documents):
    graph, bindings, closure, _ = toy_documents
    bindings["bindings"].append(bindings["bindings"][-1])
    with pytest.raises(ValueError, match="must have unique ids"):
        builder.validate_other_bindings(graph, bindings, closure)


def test_rules_node_cannot_supply_its_own_input(toy_documents):
    graph, bindings, closure, _ = toy_documents
    graph["nodes"].remove(_node(graph, _TOY_ENCODER))
    variables = ["toy_contribution", "toy_pay", "toy_reference_pay"]
    bindings["bindings"][-1]["variables"] = variables
    _node(graph, _TOY_RULES).update(
        params={"variables": variables},
        outputs=[builder.owned("person", name, "float64") for name in variables],
    )
    with pytest.raises(ValueError, match="input toy_pay needs exactly one supplier"):
        builder.validate_other_bindings(graph, bindings, closure)


def test_household_column_does_not_supply_a_person_input(toy_documents):
    graph, _, _, _ = toy_documents
    graph["nodes"].append(
        builder.node(
            "toy.household",
            "transport.group_columns@1",
            outputs=[builder.owned("household", "toy_pay", "float64")],
        )
    )
    _validate_bindings(*toy_documents)


def test_encoder_must_encode_the_input_it_supplies(toy_documents):
    graph, bindings, closure, _ = toy_documents
    _node(graph, _TOY_ENCODER)["params"]["rulespec_paths"] = ["be/other.yaml"]
    with pytest.raises(ValueError, match=rf"toy_pay needs {_TOY_ENCODER} to encode"):
        builder.validate_other_bindings(graph, bindings, closure)


@pytest.mark.parametrize(
    ("kernel", "refused"),
    [
        ("export.prepare@1", True),
        ("measure.combine@1", True),
        ("transport.weights_audit@1", True),
        ("takeup.compare@1", False),
    ],
)
def test_only_comparisons_read_other_binding_variables(toy_documents, kernel, refused):
    graph, bindings, closure, _ = toy_documents
    graph["nodes"].append(
        builder.node(
            "toy.reader",
            kernel,
            inputs=[builder.slice_("person", ["toy_contribution"])],
        )
    )
    if not refused:
        builder.validate_other_bindings(graph, bindings, closure)
        return
    with pytest.raises(ValueError, match=r"be\.toy\.reader must not read"):
        builder.validate_other_bindings(graph, bindings, closure)


_CLOSURE_PATHS = "Each closure path must belong to"


def test_closure_check_accepts_packaged_and_other_bindings(
    packaged_documents, toy_documents
):
    mapping = _read("concept_mapping")
    builder.validate_closure(*packaged_documents[:3], mapping)
    builder.validate_closure(*toy_documents[:3], mapping)


def _orphan_entry(bindings, entries):
    entries.append({**entries[-1], "rulespec_path": "be/orphan.yaml"})


def _unclosed_binding(bindings, entries):
    bindings.append({**bindings[-1], "id": "bare", "rulespec_path": "be/bare.yaml"})


def _other_binding_on_family_path(bindings, entries):
    bindings[-1]["rulespec_path"] = bindings[0]["rulespec_path"]
    del entries[-2:]


def _other_binding_adds_family_path_entry(bindings, entries):
    bindings[-1]["rulespec_path"] = bindings[0]["rulespec_path"]
    entries.pop()
    entries[-1]["rulespec_path"] = bindings[0]["rulespec_path"]


def _household_entry(bindings, entries):
    entries[-1]["entity"] = "Household"


def _person_entry_on_family_path(bindings, entries):
    entries[0]["entity"] = "Person"


@pytest.mark.parametrize(
    "mutate",
    [
        _orphan_entry,
        _unclosed_binding,
        _other_binding_on_family_path,
        _other_binding_adds_family_path_entry,
        _household_entry,
        _person_entry_on_family_path,
    ],
)
def test_closure_paths_match_bindings_and_entities(toy_documents, mutate):
    graph, bindings, closure, _ = toy_documents
    mutate(bindings["bindings"], closure["entries"])
    with pytest.raises(ValueError, match=_CLOSURE_PATHS):
        builder.validate_closure(graph, bindings, closure, _read("concept_mapping"))


@pytest.mark.parametrize(
    "changes",
    [
        {"class": "nonsense"},
        {"encoded_by": "graph_guess"},
        {"class": "nonsense", "encoded_by": "concept_binding"},
    ],
)
def test_closure_refuses_unsupported_entry(toy_documents, changes):
    graph, bindings, closure, _ = toy_documents
    closure["entries"][-1].update(changes)
    with pytest.raises(ValueError, match="Unsupported Belgian closure entry"):
        builder.validate_closure(graph, bindings, closure, _read("concept_mapping"))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (
            "brussels_family_benefits_single_child_without_article_8_9_or_12_supplement",
            1.5,
        ),
        ("brussels_family_benefits_child_age_years", 0.0),
    ],
    ids=["default-against-default", "default-against-encoded"],
)
def test_other_entry_must_agree_with_family_entry(toy_documents, name, value):
    graph, bindings, closure, _ = toy_documents
    closure["entries"][-1].update(input=name, value=value)
    with pytest.raises(ValueError, match=f"Conflicting.* for {name}:"):
        builder.validate_closure(graph, bindings, closure, _read("concept_mapping"))


def _share_toy_pay(documents, first, second):
    """Add a binding that also reads toy_pay, and close both entries as given.

    A default is a number and an encoded input is a concept id.
    """
    graph, bindings, closure, _ = documents
    mapping = _read("concept_mapping")
    path = "be/statutes/income_tax/toy.yaml"
    bindings["bindings"].append(
        {
            **bindings["bindings"][-1],
            "id": "toy_tax",
            "rulespec_path": path,
            "variables": ["toy_tax_due"],
        }
    )
    entry = next(row for row in closure["entries"] if row["input"] == "toy_pay")
    closure["entries"].remove(entry)
    for module, supply in ((entry["rulespec_path"], first), (path, second)):
        row = {"rulespec_path": module, "entity": "Person", "input": "toy_pay"}
        if isinstance(supply, str):
            row.update({"class": "encoded", "encoded_by": "concept_binding"})
            mapping["bindings"].append(
                {
                    "module": module,
                    "engine_entity": "Person",
                    "engine_input": "toy_pay",
                    "concepts": [supply],
                    "transform": {"kind": "identity"},
                }
            )
        else:
            # The reason may differ between modules. The supply may not.
            row.update({"class": "defaulted", "value": supply, "reason": module})
        closure["entries"].append(row)
    graph["nodes"].append(
        builder.node(
            "rules.toy_tax",
            "simulate.rules_by_ref@1",
            population="be.family_benefits",
            sources=["rulespec_be"],
            rules_binding="toy_tax",
            inputs=[builder.slice_("person", ["toy_pay"])],
            outputs=[builder.owned("person", "toy_tax_due", "float64")],
            params={"variables": ["toy_tax_due"]},
        )
    )
    return mapping


_PAY = "fact:person.employment_income"
_FARM = "fact:person.farm_self_employment_income"


@pytest.mark.parametrize("supply", [0.0, _PAY], ids=["defaulted", "encoded"])
def test_bindings_may_share_an_agreeing_input(toy_documents, supply):
    graph, bindings, closure, _ = toy_documents
    mapping = _share_toy_pay(toy_documents, supply, supply)
    builder.validate_closure(graph, bindings, closure, mapping)
    _validate_bindings(*toy_documents)


@pytest.mark.parametrize(
    ("first", "second"),
    [(0.0, _PAY), (_PAY, _FARM), (0.0, 0), (0.0, 1.5)],
    ids=["class", "encoding", "dtype", "value"],
)
def test_bindings_cannot_share_a_conflicting_input(toy_documents, first, second):
    graph, bindings, closure, _ = toy_documents
    mapping = _share_toy_pay(toy_documents, first, second)
    with pytest.raises(ValueError, match="Conflicting.* for toy_pay:"):
        builder.validate_closure(graph, bindings, closure, mapping)


def test_supplier_dtype_matches_the_closure(toy_documents):
    graph, bindings, closure, _ = toy_documents
    _node(graph, _TOY_ENCODER)["outputs"][0]["dtype"] = "int64"
    with pytest.raises(ValueError, match="write closure input toy_pay as float64"):
        builder.validate_closure(graph, bindings, closure, _read("concept_mapping"))


def _add_other_binding_without_node(bindings, closure, toy):
    bindings["periods"] = toy[1]["periods"]
    bindings["bindings"].append(toy[1]["bindings"][-1])
    closure["entries"].extend(toy[2]["entries"][-2:])


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda bindings, closure, toy: bindings["periods"]["2025-09"].update(
                end="2025-12-31"
            ),
            "must use the September 2025 calendar month",
        ),
        (_add_other_binding_without_node, f"{_TOY} must run exactly once"),
        (
            lambda bindings, closure, toy: closure["entries"].append(
                toy[2]["entries"][-1]
            ),
            _CLOSURE_PATHS,
        ),
        (
            lambda bindings, closure, toy: bindings["bindings"][0]["rule_dates"].update(
                last_day="2025-08-31"
            ),
            "Each binding must run within rule dates",
        ),
    ],
    ids=["family", "other", "closure", "rule-dates"],
)
def test_generator_runs_every_binding_check(
    packaged_documents, toy_documents, monkeypatch, tmp_path, mutate, message
):
    _, bindings, closure, _ = deepcopy(packaged_documents)
    if mutate is _add_other_binding_without_node:
        # With pay on, the builder makes a node for every other binding.
        off = turn_pay_off(monkeypatch, tmp_path)
        bindings, closure = off["axiom_rules_bindings"], off["axiom_input_closure"]
    mutate(bindings, closure, toy_documents)
    changed = {"axiom_rules_bindings": bindings, "axiom_input_closure": closure}
    _replace_documents(monkeypatch, changed)
    with pytest.raises(ValueError, match=message):
        builder.documents()


def test_evidence_still_requires_other_inputs(toy_documents):
    graph, _, _, _ = toy_documents
    _node(graph, "be.evidence.input_closure")["inputs"][0]["columns"].remove("toy_pay")
    with pytest.raises(ValueError, match=_CLOSURE_COVERAGE):
        builder.validate_family_benefits(*toy_documents)


@pytest.mark.parametrize(("scheme", "cutoff"), [("flanders", 8), ("brussels", 26)])
def test_builder_refuses_incorrect_family_benefit_cutoff(scheme, cutoff):
    graph = _read("transport_graph")
    node = next(
        row for row in graph["nodes"] if row["id"] == "be.family_benefits.selectors"
    )
    params = node["params"]
    bindings = json.loads(params["bindings"])
    program = f"{scheme}_family_benefits"
    selector = next(
        row
        for row in bindings["columns"]
        if row["name"] == f"{program}_child_candidate"
    )
    age = next(row for row in selector["predicates"] if row["column"] == "age")
    age["value"] = cutoff
    params["bindings"] = json.dumps(bindings)
    with pytest.raises(
        ValueError, match=f"Incorrect geography or cohort cut-off for {program}"
    ):
        builder.check_family_benefit_geography(graph)


@pytest.mark.parametrize("step", [-1, 1])
@pytest.mark.parametrize("program", [row[0] for row in builder.schemes(2025)])
def test_each_cutoff_is_checked_on_both_sides(program, step):
    graph = _read("transport_graph")
    params = _node(graph, "be.family_benefits.selectors")["params"]
    bindings = json.loads(params["bindings"])
    (age,) = (
        condition
        for column in bindings["columns"]
        if column["name"] == f"{program}_child_candidate"
        for condition in column["predicates"]
        if condition["column"] == "age"
    )
    age["value"] += step
    params["bindings"] = json.dumps(bindings)
    with pytest.raises(ValueError, match=f"cohort cut-off for {program}"):
        builder.check_family_benefit_geography(graph)


@pytest.mark.parametrize("age_limit", [1, 3])
def test_lgaf_selector_must_refuse_the_youngest_children(age_limit):
    graph = _read("transport_graph")
    params = _node(graph, "be.family_benefits.selectors")["params"]
    bindings = json.loads(params["bindings"])
    (selector,) = (
        column
        for column in bindings["columns"]
        if column["name"] == builder.LGAF_SELECTOR
    )
    (age,) = selector["predicates"]
    assert age == {"column": "age", "operator": "lt", "value": 0}
    age["value"] = age_limit
    params["bindings"] = json.dumps(bindings)
    with pytest.raises(ValueError, match="LGAF must admit nobody"):
        builder.check_family_benefit_geography(graph)


@pytest.mark.parametrize("year", [2025, 2026, 2027])
def test_flemish_selector_needs_its_region_in_every_year(year):
    graph = {"nodes": builder.family_benefit_geography_nodes(year)}
    params = _node(graph, "be.family_benefits.selectors")["params"]
    bindings = json.loads(params["bindings"])
    (selector,) = (
        column
        for column in bindings["columns"]
        if column["name"] == "flanders_family_benefits_child_candidate"
    )
    kept = [row for row in selector["predicates"] if row["column"] != "region_nuts1"]
    assert len(kept) == len(selector["predicates"]) - 1
    selector["predicates"] = kept
    params["bindings"] = json.dumps(bindings)
    with pytest.raises(
        ValueError,
        match="Incorrect geography or cohort cut-off for flanders_family_benefits",
    ):
        builder.check_family_benefit_geography(graph, year)


def test_target_problem_reads_prepared_outputs_on_their_entities(monkeypatch):
    bindings = _read("calibration_bindings")
    person_outputs = [row["name"] for row in bindings["columns"]]
    bindings["columns"].extend(
        [
            {"entity": "household", "name": "households", "constant": 1},
            {"entity": "family_benefit_unit", "name": "family_units", "constant": 1},
        ]
    )
    monkeypatch.setattr(
        builder,
        "read",
        lambda name: bindings if name == "calibration_bindings" else _read(name),
    )
    problem = next(
        row for row in builder.calibration_nodes() if row["id"] == "be.targets.problem"
    )
    assert {item["entity"]: item["columns"] for item in problem["inputs"]} == {
        "person": person_outputs,
        "household": ["households", "source_household_id"],
        "family_benefit_unit": ["family_units", "family_benefit_unit_head_person_id"],
    }


def test_composes_through_export_with_test_receipt():
    spec = load_transport_spec("be")
    resources = spec["resources"]
    programs = resources["receipt_contract"]["receipts"]["programs"]
    bindings = resources["axiom_rules_bindings"]["bindings"]
    # Exercise the real receipt column contract with test-only rates.
    spec["resources"]["receipt_contract"] = {
        "receipts": {
            "seed_column": "take_up_seed",
            "programs": [{**program, "rate": 0.0} for program in programs],
            "exclusion_groups": [],
        }
    }
    spec["resource_hashes"].pop("receipt_contract", None)
    # Preparation normally reads the donor to supply the CREATE inventory.
    # Composition needs only the synthetic declarations this graph reads.
    config = TransportGraphConfig(
        engine_refs={row["id"]: f"test:{row['id']}" for row in bindings},
        create_outputs=(
            Owned("person", "age", "int64"),
            Owned("person", "sex", "string"),
            Owned("person", "education_enrollment", "string"),
            Owned("person", "take_up_seed", "float64"),
            # Pay, and what else be.encode.work reads for the income rules.
            Owned("person", "employment_income", "float64"),
            Owned("person", "has_disability", "bool"),
            Owned("person", "parent_1_person_id", "Int64"),
            Owned("person", "parent_2_person_id", "Int64"),
            Owned("household", "source_household_id", "int64"),
            Owned("family_benefit_unit", "family_benefit_unit_head_person_id", "int64"),
            *(
                Owned(entity, column, "float64")
                for entity, columns in _read("money_normalization")["columns"].items()
                for column in columns
            ),
        ),
    )
    graph = compose_transport_graph(spec, config)
    compiled = compile_graph(graph)
    assert transport_endpoints(spec) == {
        "geography": "be.geo.gate",
        "calibration": "be.calibrate",
        "terminal": ("be.export.prepare", "be.package"),
        "checkpoints": (),
    }
    create = graph.node("be.create")
    assert create.kernel == "transport.create@2"
    assert create.params["seed_stream"] == "be:takeup:v0"
    assert create.params["weight_initialization"] == "uniform_source_household"
    prepared = graph.node("be.targets.prepare").outputs
    assert [item.column for item in prepared if item.dtype == "int64"] == ["people"]
    assert len([item for item in prepared if item.dtype == "bool"]) == 18
    calibrate = graph.node("be.calibrate")
    assert calibrate.mass == "free"
    assert calibrate.weights.mass == "free"
    settings = _read("calibration_settings")
    assert calibrate.params == {name: settings[name] for name in settings["reasons"]}
    income = {row["id"] for row in bindings if "views" not in row}
    assert (len(income), len(bindings)) == (4, 15)
    for binding in bindings:
        rules = graph.node(f"be.rules.{binding['id']}")
        assert rules.kernel == "simulate.rules_by_ref@1"
        assert rules.params["engine_ref"] == config.engine_refs[binding["id"]]
        assert {output.column for output in rules.outputs} == set(binding["variables"])
        if binding["id"] in income:
            assert rules.params["period"] == "2025"
            assert "views" not in binding
            assert "be.encode.work" in compiled.predecessors[rules.id]
            continue
        assert rules.params["period"] == "2025-09"
        assert "be.family_benefits.closure" in compiled.predecessors[rules.id]
        assert binding["views"][0]["selector"]["column"] in rules.inputs[0].columns
    assert graph.node("be.evidence.input_closure").params["engine_refs"] == (
        json.dumps(
            {"engine_refs": dict(config.engine_refs)},
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    takeup = graph.node("be.takeup.assign")
    assert {item.column for item in takeup.outputs} == {
        program["output"] for program in programs
    }
    assert {item.producer for item in takeup.artifact_inputs} == {"be.facts.precal"}
    assert takeup.id in compiled.predecessors["be.terminal"]
    ancestors = {node.id for node in through(graph, "be.export.prepare").nodes}
    assert {f"be.rules.{row['id']}" for row in bindings} <= ancestors
    for node_id in ("be.gates.terminal", "be.export.prepare"):
        assert "be.terminal" in compiled.predecessors[node_id]
        assert {item.column for item in takeup.outputs} <= set(
            next(
                item for item in graph.node(node_id).inputs if item.entity == "person"
            ).columns
        )
    assert "be.evidence.input_closure" in compiled.predecessors["be.gates.terminal"]
    assert graph.node("be.export.prepare").params == {
        "entities": ("person", "household", "family_benefit_unit"),
        "weight_entity": "household",
        "time_period": 2025,
    }
    assert graph.node("be.export.readback").sources == ("be_exported_dataset",)
    assert [
        name
        for name in compiled.order
        if name
        in {
            "be.gates.terminal",
            "be.export.prepare",
            "be.export.readback",
            "be.package",
        }
    ] == ["be.gates.terminal", "be.export.prepare", "be.export.readback", "be.package"]
    for node in ("be.gates.terminal", "be.package"):
        assert {item.name: item.producer for item in graph.node(node).artifact_inputs}[
            "diagnostics"
        ] == "be.calibration.diagnostics"


# ---------------------------------------------------------------------------
# The states of the self-employment step
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def self_states(tmp_path_factory):
    """What check_self_employment_state takes, with the draw parked and with it on."""
    found = {}
    for state in ("off", "who"):
        with pytest.MonkeyPatch.context() as patch:
            path = tmp_path_factory.mktemp(state)
            served = turn_self_employment_on(patch, path)
            if state == "off":
                park(served)
            made = builder.documents()
            found[state] = {
                "graph": made["transport_graph.json"],
                "bindings": _read("axiom_rules_bindings"),
                "closure": made["axiom_input_closure.json"],
                "mapping": made["concept_mapping.json"],
                "references": deepcopy(served["precal_references"]),
                "selection": deepcopy(served["reference_selection"]),
            }
    # As plain JSON, so no two parts share an object.
    return json.dumps(found)


@pytest.fixture
def self_who(self_states):
    """The parts with the draw on, and the parts with it parked."""
    found = json.loads(self_states)
    return found["who"], found["off"]


def _take(name):
    """Put the off state's own node in the place of this one."""

    def change(who, off):
        rows = who["graph"]["nodes"]
        rows[rows.index(_node(who["graph"], name))] = _node(off["graph"], name)

    return change


def _part(name):
    return lambda who, off: who.update({name: off[name]})


def _one_gross_entry(place):
    def change(who, off):
        ours, theirs = (
            [
                row
                for row in parts["closure"]["entries"]
                if row["input"] == builder.GROSS_INCOME
            ][place]
            for parts in (who, off)
        )
        ours.clear()
        ours.update(theirs)

    return change


def _one_gross_binding(place):
    def change(who, off):
        gross = [
            row
            for row in off["mapping"]["bindings"]
            if row["engine_input"] == builder.GROSS_INCOME
        ]
        who["mapping"]["bindings"].append(gross[place])

    return change


def _extra(kernel="transport.group_columns@1", reads=("age",), writes=(), **more):
    def change(who, off):
        who["graph"]["nodes"].append(
            builder.node(
                "toy.extra",
                kernel,
                population=builder.FAMILY_BENEFITS,
                inputs=[builder.slice_("person", reads)],
                outputs=[
                    {**builder.owned("person", name, "float64"), **more}
                    for name in writes
                ],
            )
        )

    return change


def _reads_main_work(name):
    def change(who, off):
        _node(who["graph"], name)["inputs"][0]["columns"].append(builder.MAIN_WORK_FLAG)

    return change


def _copy_of(name):
    def change(who, off):
        row = deepcopy(_node(who["graph"], name))
        who["graph"]["nodes"].append({**row, "id": "be.toy.copy"})

    return change


def _without(name):
    return lambda who, off: who["graph"]["nodes"].remove(_node(who["graph"], name))


def _stop_that_forgets(name):
    """The stop without one of its amounts, in what it reads and in its test."""

    def change(who, off):
        row = _node(who["graph"], builder.NO_SELF_EMPLOYMENT_NODE)
        row["inputs"][0]["columns"].remove(name)
        test = f'["eq",["column","{name}"],0]'
        declared = row["params"]["declaration"]
        assert test in declared
        row["params"]["declaration"] = declared.replace(test, '["eq",0,0]')

    return change


_JOB_NODES = "the job and self-employment nodes are"
_CLOSURE_STATE = "the closure or the mapping of belgium_self_employed_gross"
_STOP = "be.work.no_self_employment belongs to another state"
MIXED_STATES = {
    "old work flags": (_take("be.work.flags"), "be.work.flags isn't that state's"),
    "old encoder": (_take("be.encode.work"), "be.encode.work isn't that state's"),
    "old job choice": (_take("be.jobs.choose"), _JOB_NODES),
    "old pool": (_take("be.unemployment.pool"), "be.unemployment.pool belongs to"),
    "old graph": (_part("graph"), _JOB_NODES),
    "old closure": (_part("closure"), _CLOSURE_STATE),
    "old mapping": (_part("mapping"), _CLOSURE_STATE),
    "one old entry, contributions": (_one_gross_entry(0), _CLOSURE_STATE),
    "one old entry, tax": (_one_gross_entry(1), _CLOSURE_STATE),
    "one old binding, contributions": (_one_gross_binding(0), _CLOSURE_STATE),
    "one old binding, tax": (_one_gross_binding(1), _CLOSURE_STATE),
    "no order of the second draw": (_without("be.jobs.order"), _JOB_NODES),
    "no draw": (_without("be.self.choose"), _JOB_NODES),
    "no stop": (_without(builder.NO_SELF_EMPLOYMENT_NODE), _STOP),
    "the stop forgets an amount": (
        _stop_that_forgets(builder.CONTRIBUTION_BEFORE),
        _STOP,
    ),
    "the draw twice": (_copy_of("be.self.choose"), _JOB_NODES),
    "a second writer of the draw": (
        _extra(writes=[builder.MAIN_WORK_FLAG], rewrite=True),
        _JOB_NODES,
    ),
    "the encoder reads the draw": (
        _reads_main_work("be.encode.work"),
        "be.encode.work reads self_employed_main_work",
    ),
    "a rule reads the draw": (
        _reads_main_work("be.rules.self_employed_contributions"),
        "contributions reads self_employed_main_work",
    ),
    "a correction reads the draw": (
        _reads_main_work("be.work.contribution_costs"),
        "costs reads self_employed_main_work",
    ),
    "a second writer of gross income": (
        _extra(writes=[builder.GROSS_INCOME]),
        "comes from .'be.encode.work', 'be.toy.extra'",
    ),
    "a node that rewrites gross income": (
        _extra(writes=[builder.GROSS_INCOME], rewrite=True),
        "comes from .'be.encode.work', 'be.toy.extra'",
    ),
    "a reader of US profit": (
        _extra(reads=[builder.FARM[1]]),
        "be.toy.extra reads .'farm_self_employment_income'",
    ),
    "a reader of its cents": (
        _extra(reads=[f"{builder.NONFARM[1]}_cents"]),
        "be.toy.extra reads .'nonfarm_self_employment_income_cents'",
    ),
    "an income map": (
        _extra(kernel="transport.quantile_map@3"),
        "be.toy.extra maps another income",
    ),
    "an income order": (
        _extra(kernel="takeup.draw@1"),
        "be.toy.extra draws another number",
    ),
}


@pytest.mark.parametrize("name", MIXED_STATES)
def test_mixed_self_employment_state_is_refused(self_who, name):
    who, off = self_who
    builder.check_self_employment_state(**who)
    builder.check_self_employment_state(**off)
    change, message = MIXED_STATES[name]
    change(who, off)
    with pytest.raises(ValueError, match=f"state is 'who', but .*{message}"):
        builder.check_self_employment_state(**who)


@pytest.mark.parametrize("part", ["graph", "closure", "mapping"])
def test_a_part_of_the_draw_is_refused_while_it_is_off(self_who, part):
    who, off = self_who
    off[part] = who[part]
    with pytest.raises(ValueError, match="state is 'off', but"):
        builder.check_self_employment_state(**off)


def test_the_stop_is_refused_while_the_draw_is_off(self_who):
    who, off = self_who
    stop = _node(who["graph"], builder.NO_SELF_EMPLOYMENT_NODE)
    off["graph"]["nodes"].append(stop)
    with pytest.raises(ValueError, match=f"state is 'off', but {_STOP}"):
        builder.check_self_employment_state(**off)


def test_the_builder_checks_the_state_itself(monkeypatch, tmp_path):
    """No other check of documents() refuses a draw with a stream of its own."""
    turn_self_employment_on(monkeypatch, tmp_path)
    builder.documents()
    made = builder.terminal_nodes
    order = builder.node(
        "toy.order",
        "takeup.draw@1",
        population=builder.TERMINAL,
        inputs=[builder.slice_("person", ("take_up_seed",))],
        outputs=[builder.owned("person", "toy_order", "float64")],
        params={
            "seed_column": "take_up_seed",
            "stream": "toy:order:v0",
            "seed": 0,
            "output": "toy_order",
        },
    )
    monkeypatch.setattr(builder, "terminal_nodes", lambda *a: [*made(*a), order])
    with pytest.raises(ValueError, match="be.toy.order draws another number"):
        builder.documents()
