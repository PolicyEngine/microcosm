"""UK supplies grouping and pinned checkpoint references to shared contracts."""

import json

import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.graph import uk_spine_endpoint, uk_spine_graph
from microcosm.build.uk_runtime.graph_build import UKFullBuildConfig, uk_full_graph
from microcosm.build.uk_runtime.graph_calibration import UKGraphCalibrationConfig
from microcosm.build.uk_runtime.graph_evidence import add_uk_spine_gate_nodes
from microcosm.build.uk_runtime.graph_national import (
    NATIONAL_GATES_NODE,
    NATIONAL_PROBLEM_NODE,
    NATIONAL_READBACK_NODE,
    NATIONAL_TARGETS_NODE,
)
from microcosm.build.uk_runtime.graph_terminal import append_uk_full_gate_nodes
from microcosm.build.uk_runtime.orrery_contract import (
    checkpoint_references,
    save_uk_graph_schema,
    uk_graph_presentation,
    uk_operation_group,
    uk_spine_stage_ids,
)
from microcosm.graph import (
    Graph,
    Node,
    Owned,
    SourceRef,
    StructuralDelta,
    compile_graph,
    graph_schema,
)
from microcosm.graph.evidence import sha256
from microcosm.graph.presentation import PRESENTATION_EXTENSION, validate_presentation


def checkpoint_graph():
    return Graph(
        "uk",
        (SourceRef("uk_spine", "raw-bytes-v1"),),
        (
            Node(
                "uk.full.spine_checkpoint",
                "fixture@1",
                sources=("uk_spine",),
                structural=StructuralDelta.CREATE,
                outputs=(Owned("person", "age", "int64"),),
            ),
        ),
    )


def schema_with_presentation(graph, contract):
    """The compiler schema of ``graph`` with ``contract`` as its presentation."""
    return graph_schema(
        compile_graph(graph), extensions={PRESENTATION_EXTENSION: contract}
    )


def grouped_operations(contract):
    """Every operation the contract's groups list, once per listing."""
    return sorted(
        operation
        for group in contract["groups"]
        for operation in group.get("operations", [])
    )


def test_spine_groups_keep_composite_execution_boundaries():
    graph = uk_spine_graph(source_mode="split")
    contract = uk_graph_presentation(graph, scope="raw_spine")
    validated = validate_presentation(schema_with_presentation(graph, contract))
    assert validated == contract
    composite = validated["operations"]["was_wealth"]["composite"]
    assert composite["execution_unit"] == "composite"
    assert "coupled" in composite["coupling"]
    # Each operation is grouped exactly once, and the graph declares no
    # separate fit operation beside a composite stage.
    assert grouped_operations(validated) == sorted(node.id for node in graph.nodes)
    assert not any(".fit" in node.id for node in graph.nodes)


@pytest.mark.parametrize("households", [None, 100])
def test_complete_dense_and_size_declarations_fit_the_schema_and_are_rostered(
    households,
):
    spine = add_uk_spine_gate_nodes(
        uk_spine_graph(source_mode="split"),
        spec=load_country_spec("uk"),
        engine_identity="declaration-only",
    )
    full = uk_full_graph(
        UKFullBuildConfig(
            calibration_year=2025,
            calibration=UKGraphCalibrationConfig(dataset_households=households),
        ),
        spine=spine,
    )
    graph = append_uk_full_gate_nodes(
        full.graph,
        calibration=full.calibration,
        spine_stage_names=uk_spine_endpoint(spine).stage_names,
        engine_identity="declaration-only",
        review_date="2026-10-08",
    )
    contract = uk_graph_presentation(graph, scope="full_dense")
    # The schema's size and string bounds admit the complete declarations, and
    # the contract validates against them.
    schema = schema_with_presentation(graph, contract)
    validated = validate_presentation(schema)
    assert validated["scope"]["id"] == "full_dense"
    assert validated["scope"]["label"] == "full dense"
    assert grouped_operations(validated) == sorted(node.id for node in graph.nodes)
    # Every maintained operation is explicitly rostered; nothing falls through.
    groups = {group["id"]: group for group in contract["groups"]}
    assert "other" not in groups
    # The dense line samples, expands, keys and places nothing of its own
    # (microcosm#931): no geography group, and the pool alone in its group.
    assert set(groups) == {
        "sources",
        "enrichment",
        "population",
        "targets",
        "calibration",
        "checks",
    }
    assert all(group["description"] for group in groups.values())
    assert set(groups["enrichment"]["operations"]) == {
        node.id for node in spine.nodes if not node.id.startswith("spine.gates.")
    }
    assert groups["population"]["operations"] == ["uk.full.pool"]
    assert set(groups["checks"]["operations"]) >= {
        "spine.gates.assembled",
        "uk.full.gates.preflight",
        "uk.full.gates.calibrated",
        "uk.full.holdout",
    }
    if households is not None:
        assert {"uk.full.size_search", "uk.full.selected"} <= set(
            groups["calibration"]["operations"]
        )
    # Each validation-check node's full `gate_manifest` parameter stays in the
    # schema's declarations.
    declarations = {
        operation["id"]: operation for operation in schema["graph"]["nodes"]
    }
    for node_id in ("uk.full.gates.preflight", "uk.full.gates.calibrated"):
        assert (
            declarations[node_id]["params"]["gate_manifest"]
            == (graph.node(node_id).params["gate_manifest"])
        )


#: The dense line's own nodes retired in #931: its localisation nodes, with
#: their flags, and its sample, expansion, identity and area nodes. The dense
#: line takes home values, BRMAs, private rents and fuel-relief flags, and its
#: clones, keys, areas and sampling, from the spine.
_RETIRED_DENSE_NODES = (
    "uk.full.geography.brma",
    "uk.full.geography.rfdr",
    "uk.full.private_rent",
    "uk.full.property.value",
    "uk.full.property.band",
    "uk.full.sample",
    "uk.full.normalize",
    "uk.full.expand",
    "uk.full.expand.owned",
    "uk.full.identity",
    "uk.full.locations",
    "uk.full.geography_mapping",
    "uk.full.geography_gate",
    "uk.full.geography.assign",
    "uk.full.geography.derive",
    "uk.full.geography.local_authority",
    "uk.full.geography.gate",
)


def test_the_dense_line_composes_and_rosters_no_localisation_node():
    """The dense graph composes none of the retired nodes and neither
    declares nor reads their resources or the atomic-area supports, and the
    roster names none of them."""
    from microcosm.build.uk_runtime import (
        brma_area_layer,
        private_rent_localisation,
        property_localisation,
        rfdr_area_layer,
    )
    from microcosm.build.uk_runtime.atomic_area_support import SOURCES

    spine = add_uk_spine_gate_nodes(
        uk_spine_graph(source_mode="split"),
        spec=load_country_spec("uk"),
        engine_identity="declaration-only",
    )
    full = uk_full_graph(UKFullBuildConfig(calibration_year=2025), spine=spine)
    graph = append_uk_full_gate_nodes(
        full.graph,
        calibration=full.calibration,
        spine_stage_names=uk_spine_endpoint(spine).stage_names,
        engine_identity="declaration-only",
        review_date="2026-10-08",
    )
    spine_nodes = {node.id for node in spine.nodes}
    dense = [node for node in graph.nodes if node.id not in spine_nodes]
    composed = {node.id for node in dense}
    assert "uk.full.pool" in composed
    assert not composed & set(_RETIRED_DENSE_NODES)
    resources = {
        property_localisation.QUANTILES_SOURCE,
        property_localisation.BAND_MIX_SOURCE,
        property_localisation.SCOTLAND_BAND_MIX_SOURCE,
        brma_area_layer.BRMA_AREA_LAYER_SOURCE,
        private_rent_localisation.QUANTILES_SOURCE,
        private_rent_localisation.COUNTS_SOURCE,
        rfdr_area_layer.RFDR_AREA_LAYER_SOURCE,
        *SOURCES.values(),
    }
    assert not {name for node in dense for name in node.sources} & resources
    assert not {source.name for source in graph.sources} & resources
    stages = uk_spine_stage_ids()
    for node_id in _RETIRED_DENSE_NODES:
        assert uk_operation_group(node_id, spine_stages=stages) == "other"


def test_old_checkpoint_has_an_explicit_missing_boundary(tmp_path):
    sidecar = tmp_path / "old.build.json"
    sidecar.write_text("{}")
    contract = uk_graph_presentation(
        checkpoint_graph(), scope="checkpoint_dense", sidecar_path=sidecar
    )
    boundary = contract["scope"]["boundaries"][0]
    assert boundary["upstream"] == []
    assert boundary["missing"]
    # A boundary without upstream references is valid only with its reason.
    validated = validate_presentation(
        schema_with_presentation(checkpoint_graph(), contract)
    )
    assert validated["scope"]["boundaries"] == [boundary]
    del boundary["missing"]
    with pytest.raises(ValueError, match="missing reason"):
        validate_presentation(schema_with_presentation(checkpoint_graph(), contract))


def test_checkpoint_links_use_recorded_bytes_and_survive_moving_the_schema(tmp_path):
    sidecar = tmp_path / "spine.build.json"
    graph = tmp_path / "original.graph.json"
    manifest = tmp_path / "original.manifest.json"
    graph.write_bytes(b'{"original":true}')
    manifest.write_bytes(b'{"attempt":"recorded"}')
    sidecar.write_text(
        json.dumps(
            {
                "graph_declaration": {
                    "path": str(graph),
                    "sha256": sha256(graph.read_bytes()),
                },
                "graph_manifest": {
                    "path": str(manifest),
                    "sha256": sha256(manifest.read_bytes()),
                },
            }
        )
    )
    saved = save_uk_graph_schema(
        checkpoint_graph(), tmp_path / "out", scope="national", sidecar_path=sidecar
    )
    # The recorded bytes are copied beside the schema and linked relatively,
    # so moving the schema's directory keeps every link valid.
    relocated = tmp_path / "relocated"
    saved.parent.rename(relocated)
    saved = relocated / saved.name
    schema = json.loads(saved.read_bytes())
    (boundary,) = validate_presentation(schema)["scope"]["boundaries"]
    assert boundary["operation"] == "uk.full.spine_checkpoint"
    assert len(boundary["upstream"]) == 2
    for ref in boundary["upstream"]:
        assert sha256((saved.parent / ref["url"]).read_bytes()) == ref["sha256"]
        assert ref["url"].startswith("upstream-")
    graph.write_bytes(b'{"original":false}')
    with pytest.raises(ValueError, match="digest mismatch"):
        checkpoint_references(sidecar)


def test_national_and_export_operations_are_rostered():
    spine = uk_spine_stage_ids()
    assert uk_operation_group("create_uk_frs", spine_stages=spine) == "enrichment"
    assert uk_operation_group("was_wealth", spine_stages=spine) == "enrichment"
    # The assembled checkpoint follows area_brma, which took frs_brma's place
    # (microcosm#931); frs_brma is no spine stage now.
    assert uk_operation_group("area_brma.checkpoint", spine_stages=spine) == (
        "enrichment"
    )
    assert uk_operation_group("frs_brma.checkpoint", spine_stages=spine) == "other"
    assert uk_operation_group(NATIONAL_TARGETS_NODE, spine_stages=spine) == "targets"
    assert uk_operation_group(NATIONAL_PROBLEM_NODE, spine_stages=spine) == "targets"
    assert uk_operation_group(NATIONAL_GATES_NODE, spine_stages=spine) == "checks"
    assert uk_operation_group(NATIONAL_READBACK_NODE, spine_stages=spine) == "export"
    for node_id in (
        "uk.full.export.prepare",
        "uk.full.export.readback",
        "uk.full.package",
    ):
        assert uk_operation_group(node_id, spine_stages=spine) == "export"
    assert uk_operation_group("uk.full.spine_checkpoint", spine_stages=spine) == (
        "population"
    )
    assert uk_operation_group("uk.full.invented", spine_stages=spine) == "other"
    contract = uk_graph_presentation(checkpoint_graph(), scope="national")
    assert [group["id"] for group in contract["groups"]] == ["sources", "population"]


def test_unavailable_checkpoint_bytes_are_named_not_linked(tmp_path):
    sidecar = tmp_path / "spine.build.json"
    graph = tmp_path / "spine.graph-declaration.json"
    graph.write_bytes(b'{"original":true}')
    evidence = tmp_path / "execution.evidence.json"
    evidence.write_bytes(b'{"protocol":"x","runs":[]}')
    sidecar.write_text(
        json.dumps(
            {
                "graph_declaration": {
                    "path": str(graph),
                    "sha256": sha256(graph.read_bytes()),
                },
                "graph_manifest": {
                    "path": str(tmp_path / "gone.json"),
                    "sha256": "a" * 64,
                },
                "graph_execution_evidence": {
                    "path": str(evidence),
                    "sha256": sha256(evidence.read_bytes()),
                },
            }
        )
    )
    contract = uk_graph_presentation(
        checkpoint_graph(), scope="checkpoint_dense", sidecar_path=sidecar
    )
    boundary = contract["scope"]["boundaries"][0]
    assert [ref["label"] for ref in boundary["upstream"]] == [
        "Producing graph declaration",
        "Producing execution evidence index",
    ]
    assert "bytes unavailable" in boundary["missing"]
    assert "a" * 64 in boundary["missing"]
    assert not any("gone.json" in json.dumps(ref) for ref in boundary["upstream"])
    saved = save_uk_graph_schema(
        checkpoint_graph(), tmp_path / "out", scope="national", sidecar_path=sidecar
    )
    (saved_boundary,) = validate_presentation(json.loads(saved.read_bytes()))["scope"][
        "boundaries"
    ]
    assert saved_boundary["missing"] == boundary["missing"]
    assert all(ref["url"].startswith("upstream-") for ref in saved_boundary["upstream"])
    assert "gone.json" not in saved.read_text()


def _brma_problem(n: int = 12, level: str = "brma"):
    """An ordered problem over ``n`` households binding one constituency row on
    all of them and one Scottish BRMA row on four, its level spelt ``level``."""
    import numpy as np
    import pandas as pd

    from microcosm.calibrate import Target, TargetSet, build_constraint_matrix
    from microcosm.calibrate.artifacts import decode_problem, encode_problem
    from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.arange(n, dtype=np.int64),
                    "person_household_id": np.arange(n, dtype=np.int64),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.arange(n, dtype=np.int64),
                    "source_household_id": np.arange(n, dtype=np.int64),
                    "region": ["SCOTLAND"] * n,
                }
            ),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.ones(n), WeightKind.DESIGN)},
    )
    targets = TargetSet(
        [
            Target("households@E14000001", "household", lambda f: np.ones(n), 4.0),
            Target(
                "rent@S33000001",
                "household",
                lambda f: (np.arange(n) < 4).astype(float),
                40.0,
            ),
        ]
    )
    payload = encode_problem(
        build_constraint_matrix(frame, targets, weight_entity="household"),
        entity_ids=list(range(n)),
        # A local row names its contract target (Vahid's third review of
        # #1383, item 33); neither ties to a family.
        target_metadata=[
            {
                "geography_level": "constituency",
                "contract_target_id": "fixture.households",
            },
            {"geography_level": level, "contract_target_id": "fixture.rent"},
        ],
        bindings={},
    )
    return frame, decode_problem(payload), payload


@pytest.mark.parametrize("level", ["brma", "statistical_scope", "constituency"])
def test_a_size_summary_keeps_its_all_row_totals_but_no_rows_figure(level):
    """The size summary keeps the losses over every row, whatever it binds,
    but not the largest change in one row, which may rest on fewer than ten
    source households (Vahid's review of #1396, M1)."""
    from types import SimpleNamespace

    from microcosm.build.uk_runtime.orrery_contract import (
        _size_summary,
        public_summary_findings,
    )

    _, ordered, payload = _brma_problem(level=level)
    receipt = {
        "method": "full_pool",
        "problem_sha256": ordered.sha256,
        "dense_loss": 0.2,
        "compact_loss": 0.3,
        "max_target_scaled_change": 0.4,
        "requested_households": 4,
    }
    context = SimpleNamespace(
        payload=json.dumps(receipt).encode(),
        input_payload=lambda name: payload,
    )
    data = _size_summary(context)
    overview = data["overview"]
    assert overview["requested_households"] == 4
    assert (overview["dense_loss"], overview["compact_loss"]) == (0.2, 0.3)
    assert "max_target_scaled_change" not in overview
    assert public_summary_findings([{"data": data}]) == []
    overview["max_target_scaled_change"] = 0.4
    assert public_summary_findings([{"node": "size", "artifact": "size", "data": data}])


@pytest.mark.parametrize("level", ["brma", "statistical_scope"])
def test_the_registered_result_provider_publishes_no_rows_figures(level, monkeypatch):
    """The BRMA row rests on four source households. Since María's ruling of
    2026-10-26 the build no longer marks such rows, so the registered provider
    projects no row's figures, thin or not (Vahid's review of #1396, M1)."""
    from types import SimpleNamespace

    import numpy as np

    from microcosm.build.uk_runtime import orrery_contract
    from microcosm.calibrate.artifacts import RESULT_TYPE

    frame, ordered, _ = _brma_problem(level=level)

    def row(name, target, estimate):
        return SimpleNamespace(
            name=name,
            target=target,
            initial_estimate=estimate,
            final_estimate=estimate,
            relative_error=(estimate - target) / target,
            within_tolerance=False,
        )

    result = SimpleNamespace(
        weights=np.ones(12),
        initial_weights=np.ones(12),
        frame=SimpleNamespace(
            table=frame.table,
            weights_for=lambda entity: SimpleNamespace(
                kind=SimpleNamespace(value="calibrated")
            ),
        ),
        weight_entity="household",
        diagnostics=[
            row(ordered.problem.names[0], 4.0, 4.0),
            row(ordered.problem.names[1], 40.0, 4.0),
        ],
        target_loss_weights=np.ones(2),
        target_loss_scales=np.array([4.0, 40.0]),
        target_loss_cap=10.0,
        final_loss=0.45,
        l0_lambda=0.0,
        options={"target_loss_cap": 10.0},
    )
    monkeypatch.setattr(
        orrery_contract, "summary_result", lambda context: (result, ordered)
    )
    context = SimpleNamespace(
        node_id="uk.full.dense",
        run=SimpleNamespace(
            compiled=SimpleNamespace(predecessors={"uk.full.dense": []}),
            manifest=SimpleNamespace(nodes={}),
        ),
    )
    provider = orrery_contract.UK_SUMMARY_PROVIDERS[
        (RESULT_TYPE.name, RESULT_TYPE.schema_version)
    ]
    data = provider(context)
    rows = data["tables"]["targets"]
    assert [row["target"] for row in rows] == [4.0, 40.0]
    for row in rows:
        assert not {
            "initial",
            "achieved",
            "residual",
            "relative_error",
            "within_tolerance",
        } & set(row)
    assert data["overview"]["final_loss"] == 0.45
    assert "model figures" in data["overview"]["record_scope"]
    summary = {"node": "uk.full.dense", "artifact": "result", "data": data}
    assert orrery_contract.public_summary_findings([summary]) == []
    rows[1]["achieved"] = 4.0
    assert orrery_contract.public_summary_findings([summary]) == [
        "uk.full.dense/result carries achieved"
    ]


def test_a_gate_summary_counts_failure_lines_without_carrying_them():
    """A failure line can state a row's figures or an area's support, so the
    summary keeps each gate's verdict and the number of its lines (Vahid's
    review of #1396, M1)."""
    from types import SimpleNamespace

    from microcosm.build.uk_runtime.orrery_contract import (
        _gate_report_summary,
        public_summary_findings,
    )

    def outcome(gate, status, failures):
        return {
            "id": gate,
            "gate": gate,
            "phase": "calibrated",
            "criticality": "release_blocking",
            "status": status,
            "reason": None,
            "failures": failures,
            "evidence_sha256": "0" * 64,
        }

    report = {
        "schema_version": 1,
        "phase": "calibrated",
        "gates_manifest_sha256": "1" * 64,
        "outcomes": [
            outcome("uk_area_support", "failed", ["E14000001: rows 3 < 10"]),
            outcome("uk_target_fit", "passed", []),
        ],
    }
    data = _gate_report_summary(SimpleNamespace(payload=json.dumps(report).encode()))
    support, fit = data["tables"]["gates"]
    assert (support["status"], support["failure_count"]) == ("failed", 1)
    assert (fit["status"], fit["failure_count"]) == ("passed", 0)
    assert "failures" not in support and "E14000001" not in json.dumps(data)
    assert data["overview"]["status_counts"]["failed"] == 1
    summary = {"node": "uk.full.gates.calibrated", "artifact": "gate_report"}
    assert public_summary_findings([{**summary, "data": data}]) == []
    support["failures"] = ["E14000001: rows 3 < 10"]
    assert public_summary_findings([{**summary, "data": data}]) == [
        "uk.full.gates.calibrated/gate_report carries gate failure lines"
    ]


def test_a_full_gate_summary_lists_every_stage_report_in_one_object():
    """The full check document holds one report per stage (1.1 · 4). Its
    summary is still one object: the rows of every stage under
    ``tables.gates``, in declared order, the counts summed, and each stage's
    own overview under ``stages``."""
    from types import SimpleNamespace

    from microcosm.build.uk_runtime.orrery_contract import (
        _gate_report_summary,
        public_summary_findings,
    )

    def outcome(entry_id, stage, status, failures):
        return {
            "id": entry_id,
            "gate": "target_fit",
            "phase": stage,
            "criticality": "release_blocking",
            "status": status,
            "reason": None,
            "failures": failures,
            "evidence_sha256": "0" * 64,
        }

    def stage_report(stage, outcomes):
        return {
            "schema_version": 1,
            "phase": stage,
            "gates_manifest_sha256": "1" * 64,
            "outcomes": outcomes,
        }

    document = {
        "schema_version": 2,
        "kind": "uk_full_gate_report",
        "sample_fraction": 1.0,
        "release_candidate": True,
        "enforcement": {"artifact_permitted": False},
        "upstream_phase_reports": {
            "full_preflight": stage_report(
                "national.preflight",
                [outcome("uk_support", "national.preflight", "passed", [])],
            )
        },
        "stage_reports": [
            stage_report(
                "calibration.end",
                [outcome("uk_target_fit", "calibration.end", "passed", [])],
            ),
            stage_report(
                "local.end",
                [
                    outcome("uk_local_target_fit", "local.end", "failed", ["E1: 3"]),
                    outcome("uk_local_area_support", "local.end", "passed", []),
                ],
            ),
        ],
    }
    data = _gate_report_summary(SimpleNamespace(payload=json.dumps(document).encode()))
    assert [row["id"] for row in data["tables"]["gates"]] == [
        "uk_target_fit",
        "uk_local_target_fit",
        "uk_local_area_support",
    ]
    assert [row["phase"] for row in data["tables"]["gates"]] == [
        "calibration.end",
        "local.end",
        "local.end",
    ]
    overview = data["overview"]
    assert "phase" not in overview and "gates_manifest_sha256" not in overview
    assert overview["kind"] == "uk_full_gate_report"
    assert overview["gates"] == 3
    assert overview["status_counts"]["failed"] == 1
    assert overview["status_counts"]["passed"] == 2
    assert [stage["phase"] for stage in overview["stages"]] == [
        "calibration.end",
        "local.end",
    ]
    assert [stage["gates"] for stage in overview["stages"]] == [1, 2]
    assert overview["upstream_phases"]["full_preflight"]["phase"] == (
        "national.preflight"
    )
    assert overview["release_candidate"] is True
    assert "E1: 3" not in json.dumps(data)
    summary = {"node": "uk.full.gates.end", "artifact": "gate_report"}
    assert public_summary_findings([{**summary, "data": data}]) == []
