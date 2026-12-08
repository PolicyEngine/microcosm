"""Composition contracts for Belgium's family-benefit transport graph."""

import json

import pytest

from microcosm.build.transport.cli import through
from microcosm.build.transport.compose import (
    TransportGraphConfig,
    compose_transport_graph,
    load_transport_spec,
    transport_endpoints,
)
from microcosm.graph import Owned, compile_graph
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder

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


def test_solver_settings_copy_nz_after_uniform_design_weights():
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
        "learning_rate": 0.15,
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
_RULES_INPUTS = "must use its Child roots, selector and January binding"
_CLOSURE_COVERAGE = "encoder and evidence must cover all 277 roots"
_SELECTOR_OWNERSHIP = "must own each family-benefit selector and region code once"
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
            ("periods", "2026-01"),
            lambda period: period.update(end="2026-12-31"),
            "must use the January 2026 calendar month",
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
            "must run all twelve family-benefit bindings once",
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
            "be.family_benefits.outside_regional_selectors",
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
            "be.family_benefits.region",
            ("outputs", 0),
            lambda output: output.update(dtype="int32"),
            _SELECTOR_OWNERSHIP,
            id="wrong-region-output-dtype",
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


def test_builder_refuses_missing_family_benefit_region_component():
    graph = _read("transport_graph")
    node = next(
        row for row in graph["nodes"] if row["id"] == "be.family_benefits.region"
    )
    params = node["params"]
    measure = json.loads(params["measure"])
    measure["components"].pop()
    params["measure"] = json.dumps(measure)
    with pytest.raises(
        ValueError, match="The bridge must encode Flanders, Brussels, Wallonia and DG"
    ):
        builder.check_family_benefit_geography(graph)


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
            Owned("household", "source_household_id", "int64"),
            Owned("family_benefit_unit", "family_benefit_unit_head_person_id", "int64"),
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
    for binding in bindings:
        rules = graph.node(f"be.rules.{binding['id']}")
        assert rules.kernel == "simulate.rules_by_ref@1"
        assert rules.params["period"] == "2026-01"
        assert rules.params["engine_ref"] == config.engine_refs[binding["id"]]
        assert {output.column for output in rules.outputs} == set(binding["variables"])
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
        "time_period": 2026,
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
