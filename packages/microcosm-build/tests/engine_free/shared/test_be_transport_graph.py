"""Composition contracts for Belgium's inactive transport skeleton."""

import json

import pytest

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


@pytest.mark.parametrize(
    ("entity", "column"), [("person", "employment_income"), ("household", "rent")]
)
def test_builder_refuses_money_inputs(entity, column):
    graph = _read("transport_graph")
    export = next(row for row in graph["nodes"] if row["id"] == "be.export.prepare")
    next(item for item in export["inputs"] if item["entity"] == entity)[
        "columns"
    ].append(column)
    with pytest.raises(
        ValueError, match=f"be.export.prepare reads money column {entity}.{column}"
    ):
        builder.validate_rules(
            graph, _read("geography_assignment"), _read("money_normalization")
        )


def test_builder_refuses_reference_resolution_param():
    graph = _read("transport_graph")
    compile_targets = next(
        row for row in graph["nodes"] if row["id"] == "be.targets.compile"
    )
    compile_targets["params"]["reference_resolution"] = "{}"
    with pytest.raises(
        ValueError, match="be.targets.compile declares a reference_resolution"
    ):
        builder.validate_rules(
            graph, _read("geography_assignment"), _read("money_normalization")
        )


@pytest.mark.parametrize("location", ["assignment", "support", "artifact"])
def test_builder_refuses_mismatched_geography_system(location):
    graph = _read("transport_graph")
    assignment = _read("geography_assignment")
    if location == "assignment":
        assignment["systems"][0]["id"] = "other"
    elif location == "support":
        support = next(row for row in graph["nodes"] if row["id"] == "be.geo.support")
        support["params"]["system"] = "other"
    else:
        derive = next(row for row in graph["nodes"] if row["id"] == "be.geo.derive")
        derive["artifact_inputs"][0]["name"] = "other"
    with pytest.raises(
        ValueError,
        match="matching (system id|geography assignment and support artifact)",
    ):
        builder.validate_rules(graph, assignment, _read("money_normalization"))


def test_composes_through_export_with_test_receipt():
    spec = load_transport_spec("be")
    spec["resources"]["receipt_contract"] = {
        "receipts": {
            "seed_column": "take_up_seed",
            "programs": [
                {
                    "program": "test.receipt",
                    "output": "receives_test_receipt",
                    "judgment_column": "test_receipt_eligible",
                    "rate": 0.0,
                }
            ],
            "exclusion_groups": [],
        }
    }
    # Preparation normally reads the donor to supply the CREATE inventory.
    # Composition needs only the synthetic declarations this graph reads.
    config = TransportGraphConfig(
        engine_refs={},
        create_outputs=(
            Owned("person", "age", "int64"),
            Owned("person", "sex", "string"),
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
    prepared = graph.node("be.targets.prepare").outputs
    assert [item.column for item in prepared if item.dtype == "int64"] == ["people"]
    assert len([item for item in prepared if item.dtype == "bool"]) == 18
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
