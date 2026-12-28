"""The UK build driver's national release role (microcosm#823) on the graph.

The national line solves the bound spine checkpoint as bound through
``uk_runtime.graph_national`` and materialises the seam-shaped evidence
(``build_record.json``, the calibration-seam gate report, the seam
diagnostics, the frozen registries, the schema-4 national manifest). These
tests run the driver end to end on the calibration seam suite's synthetic
frame and register (loaded from that module): the register materialises from
the frame's own columns (no engine), the Chronicle artifact is stood in for
on ``full_targets``, and the Hub is the candidate suite's fake.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.logbook import load_spool_rows
from microcosm.build.staging_v2 import validate_v2_bundle
from microcosm.build.uk_runtime import (
    calibration_run,
    full_targets,
    graph_national,
    national_role,
    spine_build,
)
from microcosm.build.uk_runtime.chronicle_feed import (
    load_uk_chronicle_feed,
    require_committed_uk_chronicle_feed_pin,
)
from microcosm.build.uk_runtime.content_identity import uk_frame_content_identity
from microcosm.build.uk_runtime.cut_reference import (
    UKCutReference,
    write_uk_cut_reference,
)
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.national_calibration import (
    CalibrationFrameAdapter,
    national_calibration_mass_reason,
)
from microcosm.build.uk_runtime.national_doctrine import (
    UKNationalSolveDoctrine,
    uk_national_target_loss_weights,
)
from microcosm.build.uk_runtime.national_frame import (
    load_uk_national_frame,
    write_uk_national_frame,
)
from microcosm.build.uk_runtime.release_identity import UK_NATIONAL_RELEASE_ID
from microcosm.build.uk_runtime.weight_year import (
    UK_WEIGHT_YEAR_MASS_REASON,
    uk_engine_year_frame,
    uk_weight_projection_factor,
)
from microcosm.calibrate import TargetRegistry, calibrate
from microcosm.frame import WeightKind
from test_support.microcosm_build import uk_calibration_run as seam
from test_support.microcosm_build import uk_rowwise_candidate as candidate
from test_support.microcosm_build.telemetry import (
    share_fake_hub,
    started_step_ends,
    steps_without_figures,
)
from test_support.microcosm_build.uk_calibration_run import (  # noqa: F401
    _cgt_projection,
)
from test_support.microcosm_build.uk_check_parts import uk_part_ids
from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame
from test_support.microcosm_build.uk_full_build_cli import (
    UK_STAGING_REPOSITORY,
    committed_registers_review_date,
    geography_first_sidecar_fields,
    stand_in_signed_national_exclusion,
    uk_staging_paths,
    use_national_exclusion_register,
    write_national_exclusion_register,
)
from test_support.microcosm_build.uk_household_base import passing_household_base

#: The review date the national graph's targets and gates evaluate the
#: committed registers on: the latest approval across them, so every entry
#: is in force and no test reads the wall clock (microcosm#931).
_REVIEW_DATE = committed_registers_review_date()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bound_spine(tmp_path: Path, frame) -> Path:
    """The seam fixture frame as a bound checkpoint: H5, sidecar, gate report.

    The sidecar records the stand-in geography-first roster and block at one
    clone, as a spine the national line builds on does (microcosm#931).
    """
    input_h5 = tmp_path / "spine.h5"
    write_uk_national_frame(frame, input_h5)
    report = {
        **calibration_run.uk_spine_checkpoint_gate_digests(),
        "blocked_at_phase": None,
        "gates": {
            entry.id: {"status": "passed", "criticality": entry.criticality}
            for entry in load_country_spec("uk").gates.gates
            if entry.id in uk_part_ids("spine")
        },
    }
    report_path = input_h5.with_suffix(".spine_gates.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    sidecar = {
        "schema_version": 2,
        "pipeline": "uk-frs-spine",
        "stages": ["frs_spine", "was_wealth"],
        "stage_records": [
            {
                "stage": "was_wealth",
                "produced": ["property_wealth"],
                "nonzero_share": {"property_wealth": 1.0},
                "seconds": 0.1,
            }
        ],
        "stage_evidence": {
            "was_wealth": {"stage": "was_wealth", "support_clip": {"columns": {}}}
        },
        "artifact_pins": {"person": "a" * 64},
        "input_artifact_pins": {"was_qrf_donor": {"sha256": "b" * 64}},
        "resource_pins": {"wealth.json": "c" * 64},
        "stage_artifact_pins": {"was_wealth": {"was_qrf_donor": "d" * 64}},
        "declared_seeds": {"was_wealth": {"was_wealth": 0}},
        "rules_engine": {"package": "policyengine-uk", "version": "unavailable"},
        "source_vintages": {"frs": "2024_25"},
        "stochastic_contract_sha256": "e" * 64,
        "entity_row_counts": {
            entity: int(len(frame.table(entity))) for entity in frame.entities
        },
        "household_weight_kind": frame.weights_for("household").kind.value,
        "household_weight_total": float(frame.weights_for("household").values.sum()),
        "uk_frame_content_identity": uk_frame_content_identity(frame),
        "spine_gate_report": {"sha256": _sha(report_path)},
        "fit_weight_records": {},
        **geography_first_sidecar_fields("frs_spine", "was_wealth"),
        "geographic_clone_count": 1,
    }
    # The household base's own part file, every entry passed, bound as a
    # household-base build binds it (2.1 · 1).
    passing_household_base(tmp_path, sidecar)
    input_h5.with_suffix(".build.json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n"
    )
    return input_h5


def _national_inputs(monkeypatch, tmp_path: Path, *, registry=None, frame=None):
    """The synthetic national build: bound frame (``frame``, the seam's by
    default), stood-in Chronicle artifact, no engine (the register
    materialises from the frame's own columns)."""
    frame = seam._frame() if frame is None else frame
    input_h5 = _bound_spine(tmp_path, frame)
    registry = seam._registry() if registry is None else registry
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    (ledger_dir / "consumer_facts.jsonl").write_text("{}\n")
    artifact = SimpleNamespace(
        facts=None,
        facts_sha256="1" * 64,
        manifest_sha256="2" * 64,
        fact_schema_versions=("chronicle.consumer_fact.v4",),
        path=ledger_dir,
        provenance=lambda: {
            "facts_sha256": "1" * 64,
            "manifest_sha256": "2" * 64,
            "artifact_id": "synthetic-national-fixture",
        },
    )
    pin = SimpleNamespace(
        facts_sha256="1" * 64,
        consumer_fact_schema_versions=("chronicle.consumer_fact.v4",),
        to_dict=lambda: {"facts_sha256": "1" * 64, "manifest_sha256": "2" * 64},
    )
    monkeypatch.setattr(
        full_targets, "load_ledger_consumer_artifact", lambda path, **kwargs: artifact
    )
    monkeypatch.setattr(
        full_targets,
        "require_committed_uk_chronicle_feed_pin",
        lambda facts_sha256, **kwargs: pin,
    )
    monkeypatch.setattr(
        full_targets,
        "compile_uk_target_registry",
        lambda facts, target_period: SimpleNamespace(registry=registry, unsupported=()),
    )
    monkeypatch.setattr(
        full_targets, "load_uk_calibration_measure_exclusions", lambda p: ()
    )
    monkeypatch.setattr(
        full_targets,
        "apply_uk_calibration_measure_exclusions",
        lambda reg, exclusions, now=None: (reg, {}),
    )
    # The stand-in register carries no geography; the national
    # reconciliation (#1123) has its own tests and passes it through here.
    monkeypatch.setattr(
        full_targets, "reconcile_uk_national_registry", lambda reg: (reg, {})
    )
    monkeypatch.setattr(
        full_targets,
        "assert_uk_uprating_holds_declared",
        lambda reg, **kwargs: {"scope": kwargs["scope"]},
    )
    monkeypatch.setattr(
        full_targets,
        "_ledger_provenance",
        lambda artifact: {"artifact_id": "synthetic-national-fixture"},
    )
    # No engine: the national problem node takes the seam's frame-only route.
    monkeypatch.setattr(graph_national, "UKMeasureResolver", None)
    monkeypatch.setattr(spine_build, "_rules_engine", lambda: None)
    monkeypatch.setattr(
        spine_build,
        "_rules_engine_provenance",
        lambda: {"package": "policyengine-uk", "version": "test"},
    )
    monkeypatch.setattr(
        calibration_run,
        "uk_aggregate_admin_totals",
        lambda frame, manifest: (seam._admin_anchor_values(), []),
    )
    # The build as it runs once the area-basis exclusion is signed for the
    # national line (microcosm#931); the check's refusals are tested on test
    # registers at explicit dates (test_uk_spine_posture, test_uk_full_build_cli,
    # and the refused build and dry run below).
    stand_in_signed_national_exclusion(monkeypatch)
    return input_h5, registry, artifact, pin


def _argv(input_h5: Path, out: Path, *extra: str) -> list[str]:
    return [
        "--input-h5",
        str(input_h5),
        "--release-role",
        "national",
        "--input-sha256",
        _sha(input_h5),
        "--ledger-facts",
        str(input_h5.parent / "ledger"),
        "--ledger-facts-sha256",
        "1" * 64,
        "--ledger-manifest-sha256",
        "2" * 64,
        "--out",
        str(out),
        "--review-date",
        _REVIEW_DATE,
        *extra,
    ]


def _sums_verify(folder: Path) -> None:
    """Check a national build's ``sha256sums.txt``, in its folder's ``build/``.

    It lists each bundle file by name, as the staged bundle holds them: the
    dataset is in ``artifacts/``, the build record at the top of the folder
    and every other file in ``build/``.
    """
    for line in (folder / "build" / "sha256sums.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        located = [
            directory / name
            for directory in (folder / "build", folder / "artifacts", folder)
            if (directory / name).is_file()
        ]
        assert len(located) == 1, name
        assert _sha(located[0]) == digest, name


def _seam_weights(frame, registry, doctrine: UKNationalSolveDoctrine) -> np.ndarray:
    """An in-process calibrate call under the national doctrine: the seam's solve."""
    from microcosm.build.uk_runtime.ledger_targets import materialize_uk_ledger_targets

    adapter = CalibrationFrameAdapter(frame)
    materialize_uk_ledger_targets(
        adapter, registry, period=2025, band_edge_registry=registry
    )
    families = [spec.family for spec in registry.specs]
    result = calibrate(
        adapter.prepared_frame(),
        registry.to_target_set(),
        weight_entity="household",
        epochs=doctrine.epochs,
        learning_rate=doctrine.learning_rate,
        mass=doctrine.mass_rule,
        mass_reason=national_calibration_mass_reason(families),
        max_weight_ratio=doctrine.max_weight_ratio,
        seed=doctrine.seed,
        l0_lambda=doctrine.l0_lambda,
        target_loss_cap=doctrine.target_loss_cap,
        target_loss_weights=uk_national_target_loss_weights(
            families,
            rule=doctrine.target_weight_rule,
            contract_target_ids=[
                spec.metadata.get("contract_target_id") for spec in registry.specs
            ],
        ),
    )
    return result.weights


def test_uk_national_role_builds_through_the_graph_and_stages_locally(
    monkeypatch, tmp_path, capsys
):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, registry, _artifact, pin = _national_inputs(monkeypatch, tmp_path)
    out = tmp_path / "national"

    assert (
        builder.main(_argv(input_h5, out, "--staging-local-only", "--epochs", "5")) == 0
    )

    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    assert json.loads(capsys.readouterr().out) == manifest
    run_id = manifest["build_id"]
    assert run_id.startswith("uk-frs-calibration-attempt-")
    # The attempt records how it ran its graph and names itself in its request
    # evidence, so a later attempt on the same store can link back to it.
    execution = manifest["execution"]
    assert execution["nodes_total"] > 0 and execution["nodes_reused"] == 0
    assert execution["earlier_attempts"] == []
    request = json.loads(
        (Path(execution["attempt_directory"]) / "request.json").read_text()
    )
    assert request["attempt"]["build_id"] == run_id
    # The seam's output names, from the posture.
    dataset = out / "artifacts" / "microcosm_uk_2024_25.h5"
    gates = out / "build" / "microcosm_uk_2024_25.terminal_gates.json"
    diagnostics = out / "build" / "calibration_diagnostics.json"
    for path in (
        dataset,
        gates,
        diagnostics,
        out / "build_record.json",
        out / "build" / "national_target_registry.json",
        out / "build" / "national_contract_registry.json",
        out / "build" / "target_support_manifest.json",
        out / "build" / "build.json",
        out / "build" / "graph.json",
        out / "build" / "operations.json",
        out / "build" / "build.graph.json",
    ):
        assert path.is_file(), path.name
    assert not (out / "build" / "failure.json").exists()
    from microcosm.graph import (
        ContentStore,
        collect_execution_evidence,
        load_run_evidence,
    )
    from microcosm.graph.execution_overlay import load_execution_overlay

    schema = json.loads((out / "build" / "graph.schema.json").read_bytes())
    inventory = json.loads((out / "build" / "operations.json").read_bytes())
    assert "uk.full.national.readback" in {node["id"] for node in inventory["nodes"]}
    assert {node["id"] for node in schema["graph"]["nodes"]} == {
        node["id"] for node in inventory["nodes"]
    }
    store = ContentStore(out / "build" / ".graph-store", create=False)
    runs = load_run_evidence(out / "build" / "execution.evidence.json", store=store)
    evidence = collect_execution_evidence(schema, runs=runs, store=store)
    assert any(
        "uk.full.national.readback" in phase["operations"]
        for phase in evidence["phases"]
    )
    # The build wrote the same overlay beside the schema for the collector.
    assert load_execution_overlay(out / "build" / "graph.execution.json") == evidence

    # The build record the release-cut certifier reads: the seam's schema.
    record = json.loads((out / "build_record.json").read_text())
    assert record["schema_version"] == 1
    assert record["build_id"] == run_id
    assert record["pipeline"] == "uk-frs-calibration"
    run_config = record["run_config"]
    assert run_config["pipeline"] == "uk-frs-calibration"
    assert run_config["release_id"] == UK_NATIONAL_RELEASE_ID
    assert run_config["release_role"] == "national"
    assert run_config["register_sha256"] == registry.version
    assert run_config["band_edge_register_sha256"] == registry.version
    assert run_config["calibration_year"] == 2025
    assert run_config["doctrine_overrides"] == {
        "epochs": {"default": 1500, "effective": 5}
    }
    assert run_config["doctrine"]["target_weight_rule"] == "loss_family_sized"
    assert run_config["doctrine"]["seed"] == 0
    assert run_config["allow_unpinned_feed"] is False
    assert run_config["chronicle_feed_pin"] == pin.to_dict()
    assert run_config["rowwise_driver_parameters"]["n_clones"] is None
    assert record["source_pins"]["input_h5"]["sha256"] == _sha(input_h5)
    assert record["input_posture"] == {
        "tier": "staging_candidate",
        "sha256": _sha(input_h5),
        "size_bytes": input_h5.stat().st_size,
    }
    assert record["register"] == {
        "country": "uk",
        "version": registry.version,
        "compiled_count": 2,
        "excluded_count": 0,
        "calibrated_count": 2,
    }
    assert record["artifacts"]["staging_h5"]["sha256"] == _sha(dataset)
    assert record["artifacts"]["staging_h5"]["path"] == str(dataset)
    assert record["artifacts"]["diagnostics_json"]["sha256"] == _sha(diagnostics)
    assert record["artifacts"]["terminal_gate_json"]["sha256"] == _sha(gates)
    assert record["certification"] == {
        "expected_artifact": str(
            out / "build" / "microcosm_uk_2024_25.release_certification.json"
        ),
        "producer": "tools/certify_build.py",
    }
    provenance = record["spine_provenance"]
    assert provenance["spine_gate_report"]["sha256"] == _sha(
        input_h5.with_suffix(".spine_gates.json")
    )
    # The bound spine's own roster, the geography-first one the national line
    # builds on (microcosm#931).
    assert (
        provenance["stages"]
        == json.loads(input_h5.with_suffix(".build.json").read_text())["stages"]
    )
    assert provenance["stages"][:2] == ["frs_spine", "was_wealth"]
    assert provenance["artifact_pins"] == {"person": "a" * 64}
    calibration = record["calibration"]
    assert calibration["solve"]["n_targets"] == 2
    assert calibration["solve"]["n_households"] == 4
    assert calibration["weights"]["household_weight_kind"] == "calibrated"
    assert calibration["parameters"]["doctrine"]["epochs"] == 5
    assert record["gate_summary"] == {
        gate_id: "passed" for gate_id in uk_part_ids("calibration")
    }
    assert record["staging_delivery"]["mode"] == "local_only"
    assert set(record["graph"]["artifacts"]) >= {
        "uk.full.spine_checkpoint",
        "uk.full.national_targets",
        "uk.full.national_problem",
        "uk.full.dense",
        "uk.full.gates.calibrated",
        "uk.full.national.readback",
    }
    assert record["graph"]["readback"]["passed"] is True
    # The fixture frame is a 2023 dataset solved at 2025 (microcosm#796 A19).
    factor = uk_weight_projection_factor(2023, 2025)
    assert record["graph"]["readback"]["weight_year"] == {
        "solve_year": 2025,
        "dataset_year": 2023,
        "engine_projection_factor": factor,
    }

    # The seam diagnostics with the build block, digest measured from the file.
    written = json.loads(diagnostics.read_text())
    assert written["build"]["build_id"] == run_id
    assert written["build"]["spine_provenance"] == provenance
    assert written["build"]["doctrine"]["epochs"] == 5

    # The calibration-seam gate report.
    report = json.loads(gates.read_text())
    assert report["posture"] == "calibration_seam"
    assert "scope_exclusions" not in report
    assert set(report["gates"]) == set(uk_part_ids("calibration"))
    assert report["phases"] == ["calibration.household_base", "calibration.end"]
    assert report["blocked_at_phase"] is None
    assert report["release_candidate"] is False
    assert report["release_evidence"] == {
        "calibration_diagnostics_sha256": _sha(diagnostics)
    }
    from microcosm.build.gate_battery import (
        GATE_BATTERY_ATTESTATION_SCHEMA_VERSION,
        _canonical_sha256,
    )

    attestation = report["attestation"]
    assert attestation["schema_version"] == GATE_BATTERY_ATTESTATION_SCHEMA_VERSION
    assert not {"signature", "signing_key_sha256", "signing_error"} & set(attestation)
    assert attestation["gate_outcomes_sha256"] == _canonical_sha256(report["gates"])

    # The H5: calibrated weights at the dataset's year. The seam's mass
    # record, then the division by the engine's projection to the solve year.
    staged, _ = load_uk_national_frame(dataset)
    assert staged.weights_for("household").kind is WeightKind.CALIBRATED
    assert len(staged.mass_log) == 2
    assert staged.mass_log[0].reason == national_calibration_mass_reason(
        [spec.family for spec in registry.specs]
    )
    assert staged.mass_log[1].reason == UK_WEIGHT_YEAR_MASS_REASON
    assert staged.mass_log[1].declared_factor == 1.0 / factor
    assert staged.mass_log[1].old_total == staged.mass_log[0].new_total
    # microcosm#1194: identifiers inside the range policyengine-uk stores,
    # the build's own beside them (the fixture numbers its rows from zero).
    for entity in ("person", "benunit", "household"):
        table = staged.table(entity)
        assert table[f"{entity}_id"].tolist() == [1, 2, 3, 4]
        assert table[f"{entity}_build_id"].tolist() == [0, 1, 2, 3]
    assert staged.table("person")["person_household_id"].tolist() == [1, 2, 3, 4]
    frozen = TargetRegistry.from_json(out / "build" / "national_target_registry.json")
    assert frozen.version == registry.version

    # The schema-4 national manifest.
    assert manifest["schema_version"] == 4
    assert manifest["build_kind"] == "uk_national_calibrated_candidate"
    assert manifest["release_role"] == "national"
    assert manifest["release_id"] == UK_NATIONAL_RELEASE_ID
    assert {name for name in manifest["outputs"] if not name.startswith("orrery/")} == {
        "dataset",
        "calibration_diagnostics",
        "build_record",
        "terminal_gate_report",
        "national_target_registry",
        "national_contract_registry",
    }
    assert manifest["outputs"]["dataset"]["sha256"] == _sha(dataset)
    assert manifest["outputs"]["dataset"]["path"] == str(dataset)
    assert manifest["outputs"]["build_record"]["sha256"] == _sha(
        out / "build_record.json"
    )
    assert manifest["build_record"]["sha256"] == _sha(out / "build_record.json")
    assert manifest["outputs"]["national_contract_registry"]["sha256"] == _sha(
        out / "build" / "national_contract_registry.json"
    )
    assert manifest["evaluation"]["status"] == "not_requested"
    assert manifest["solve"]["n_targets_by_kind"] == {
        "national": 2,
        "local": 0,
        "ladder": 0,
    }
    assert (
        manifest["solve"]["pool_households"] == manifest["solve"]["n_households"] == 4
    )
    assert manifest["parameters"]["n_clones"] is None
    assert manifest["parameters"]["doctrine"]["clone_count"] is None
    assert (
        manifest["parameters"]["doctrine"]["target_weight_rule"] == "loss_family_sized"
    )
    assert manifest["fit"]["national_by_family"][0]["family"] == "dwp_universal_credit"
    assert manifest["gate"]["scope"] == list(uk_part_ids("calibration"))
    assert manifest["gate"]["posture"] == "calibration_seam"
    assert set(manifest["gate"]["statuses"]) == set(uk_part_ids("calibration"))
    assert manifest["failing_gate_ids"] == []
    assert manifest["releasable"] is False
    assert manifest["release_posture"]["calibration_seam_gates_passed"] is True
    assert manifest["release_posture"]["shippable_by"] == "tools/certify_build.py"
    # A finished attempt stages no bundle of its own: the UK driver's stage
    # step stages it with its verification report (tracker task 3.1 · 6).
    assert "staged_dataset" not in manifest
    assert manifest["staging_delivery"] == record["staging_delivery"]
    assert manifest["graph"]["readback"]["passed"] is True
    # Only staging the bundle writes its sums file.
    assert not (out / "build" / "sha256sums.txt").exists()

    bundle = validate_v2_bundle(out / "build" / "staging", run_id)
    run_manifest = bundle["run_manifest"]
    assert run_manifest["operation_id"] == "uk_national_calibration"
    assert run_manifest["pipeline"]["id"] == "uk-frs-calibration"
    assert run_manifest["run_kind"] == "calibration"
    assert bundle["progress"]["status"] == "completed"
    stage_ids = {event["stage_id"] for event in bundle["events"]}
    assert {
        "input_pinning",
        "input_loading",
        "target_compilation",
        "calibration",
        "diagnostics",
        "target_support_sidecars",
        "release_check_evaluation",
        "candidate_h5_creation",
        "build_record_creation",
        "complete",
    } <= stage_ids
    assert "dataset_staging" not in stage_ids
    # The run lists no diagnostics of its own: staging the bundle attached
    # the fit summary, and the driver's staged bundle now carries the build's
    # diagnostics under a run ID of its own (tracker task 3.1 · 6).
    artifacts = out / "build" / "staging" / "runs" / run_id / "artifacts"
    assert not (artifacts / "fit_summary.json").exists()

    rows = load_spool_rows(out / "build" / "logbook-spool")
    assert len(rows) == 1
    assert rows[0].build_id == run_id
    assert rows[0].pipeline == "uk-frs-calibration"
    assert rows[0].disposition == "iterating"
    phases = list(rows[0].phases_reached)
    for phase in (
        "input_sidecar_bound",
        "targets_bound",
        "national_calibration_solved",
        "diagnostics_written",
        "calibration_gates_evaluated",
        "staging_h5_written",
        "build_record_written",
        "published",
    ):
        assert phase in phases, phase


def test_uk_national_role_records_each_step_s_memory_and_cpu_figures(
    monkeypatch, tmp_path, fake_telemetry_emitters
):
    """Tracker task 3.2 · 2: the calibration plans its run with the survey
    years and copies its spine's record names, read before the run starts,
    and records each step's memory and CPU figures: on each step's end event,
    in the figures file in its build folder's ``build/`` as each step ends,
    and in its build record, which holds every step that ended before the
    record's last write."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    out = tmp_path / "national"

    assert (
        builder.main(_argv(input_h5, out, "--staging-local-only", "--epochs", "5")) == 0
    )

    [emitter] = fake_telemetry_emitters
    assert emitter.start_options["record_stage_resources"] is True
    plan = emitter.start_options["resource_plan"]
    assert plan["household_recipe"] == {"survey_years": 1, "household_copies": 1}
    assert "sample" not in plan
    assert steps_without_figures(emitter.events) == []
    ended = emitter.completed_stage_resource_use()
    assert [entry["stage_id"] for entry in ended] == [
        stage_id for stage_id, _details in started_step_ends(emitter.events)
    ]
    assert {"preflight", "calibrating", "build_record_creation"} <= {
        entry["stage_id"] for entry in ended
    }

    record = json.loads((out / "build_record.json").read_text())
    assert record["resource_plan"] == plan
    block = record["stage_resource_use"]
    assert block["memory_measure"] == "footprint"
    recorded = block["stages"]
    # Rewritten after the build record's step, the last step a finished
    # national attempt starts, has ended: the record holds every step, the
    # first write's and the ones after it. The attempt stages no bundle of
    # its own (tracker task 3.1 · 6).
    assert recorded == ended
    assert recorded[-1]["stage_id"] == "build_record_creation"
    assert "dataset_staging" not in [entry["stage_id"] for entry in recorded]
    assert block["run_tree_peak_footprint_bytes"] >= max(
        entry["tree_peak_footprint_bytes"] for entry in recorded
    )
    figures = out / "build" / "stage-resource-use" / f"{record['build_id']}.json"
    assert json.loads(figures.read_text()) == ended
    # The figures file is no file of a staged bundle: the manifest, whose
    # outputs a bundle holds, does not register it.
    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    registered = [str(entry.get("path", "")) for entry in manifest["outputs"].values()]
    assert not [path for path in registered if "stage-resource-use" in path]
    assert not [
        path for path in registered if path.endswith(record["build_id"] + ".json")
    ]


def test_uk_national_role_keeps_a_failed_step_s_figures_without_an_emitter(
    monkeypatch, tmp_path, fake_telemetry_emitters
):
    """A refused register fails the calibration with no emitter to send to:
    the failed step's figures still reach the figures file."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.telemetry import configure_fake_emitter

    configure_fake_emitter(monkeypatch, modules=())
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        full_targets,
        "compile_uk_target_registry",
        lambda facts, target_period: SimpleNamespace(
            registry=None, unsupported=("dwp.uc.households",)
        ),
    )
    out = tmp_path / "national"

    assert builder.main(_argv(input_h5, out, "--no-staging")) == 1

    [emitter] = fake_telemetry_emitters
    assert not emitter.available
    [figures] = (out / "build" / "stage-resource-use").iterdir()
    entries = json.loads(figures.read_text())
    assert entries == emitter.completed_stage_resource_use()
    assert entries[-1]["status"] == "failed"


def test_uk_national_role_solve_is_the_seam_solve(monkeypatch, tmp_path):
    """The graph's H5 carries the weights an in-process calibrate call under
    the national doctrine produces on the same frame and register, written at
    the dataset's year: the engine's projection to the solve year returns
    them (microcosm#796 A19)."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    out = tmp_path / "national"

    assert builder.main(_argv(input_h5, out, "--no-staging", "--epochs", "7")) == 0

    staged, _ = load_uk_national_frame(out / "artifacts" / "microcosm_uk_2024_25.h5")
    expected = _seam_weights(seam._frame(), registry, UKNationalSolveDoctrine(epochs=7))
    factor = uk_weight_projection_factor(2023, 2025)
    assert np.array_equal(staged.weights_for("household").values, expected / factor)
    at_solve_year = uk_engine_year_frame(staged, simulation_year=2025)
    np.testing.assert_allclose(
        at_solve_year.weights_for("household").values, expected, rtol=1e-15, atol=0
    )


def _one_clone_spine_frame():
    """The seam's frame as a clone-first spine of one geographic clone, with
    each entity's clone index at zero, as geographic_expand writes them
    (microcosm#931); ``clone_first_frame`` writes the household's alone."""
    from microcosm.build.uk_runtime.national_frame import (
        uk_national_frame,
        uk_time_period,
    )

    frame = clone_first_frame(seam._frame(), 1)
    tables = {}
    for entity in ("person", "benunit", "household"):
        table = frame.table(entity).copy()
        table[ladder_clone_index_column(entity)] = np.zeros(len(table), dtype=np.int64)
        tables[entity] = table
    weights = frame.weights_for("household")
    return uk_national_frame(
        **tables,
        household_weights=np.asarray(weights.values, dtype=float),
        weight_kind=weights.kind,
        time_period=uk_time_period(frame),
    )


def test_uk_national_role_writes_a_one_clone_spine_without_its_clone_indices(
    monkeypatch, tmp_path
):
    """The national line end to end on a one-clone clone-first spine
    (microcosm#931): every entity of the bound frame carries its geographic
    clone index, constant at zero. The build solves, the national writer
    writes its release without the three indices (the national line's
    export), and the graph's readback of the written H5, which expects that
    export, passes."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(
        monkeypatch, tmp_path, frame=_one_clone_spine_frame()
    )
    entities = ("person", "benunit", "household")
    bound, _ = load_uk_national_frame(input_h5)
    for entity in entities:
        assert set(bound.table(entity)[ladder_clone_index_column(entity)]) == {0}
    out = tmp_path / "national"

    assert builder.main(_argv(input_h5, out, "--no-staging", "--epochs", "5")) == 0

    written, _ = load_uk_national_frame(out / "artifacts" / "microcosm_uk_2024_25.h5")
    for entity in entities:
        assert ladder_clone_index_column(entity) not in written.table(entity).columns
    record = json.loads((out / "build_record.json").read_text())
    assert record["graph"]["readback"]["passed"] is True


def test_uk_national_role_records_doctrine_overrides(monkeypatch, tmp_path):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    out = tmp_path / "override"

    assert (
        builder.main(
            _argv(
                input_h5,
                out,
                "--no-staging",
                "--epochs",
                "5",
                "--target-weight-rule",
                "uniform",
                "--target-loss-cap",
                "4",
            )
        )
        == 0
    )

    record = json.loads((out / "build_record.json").read_text())
    assert record["run_config"]["doctrine_overrides"] == {
        "epochs": {"default": 1500, "effective": 5},
        "target_loss_cap": {"default": 10.0, "effective": 4.0},
        "target_weight_rule": {"default": "loss_family_sized", "effective": "uniform"},
    }
    assert record["run_config"]["doctrine"]["target_weight_rule"] == "uniform"
    assert record["run_config"]["doctrine"]["target_loss_cap"] == 4.0
    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    assert manifest["solve"]["target_weight_rule"] == "uniform"
    assert manifest["solve"]["target_weight_rule_override"] == {
        "default": "loss_family_sized",
        "effective": "uniform",
    }
    operations = json.loads((out / "build" / "operations.json").read_text())
    problem = next(
        node for node in operations["nodes"] if node["id"] == "uk.full.national_problem"
    )
    assert problem["kernel"] == "uk.full.national_problem@1"
    assert operations["configuration"]["doctrine"]["target_loss_cap"] == 4.0


def test_uk_national_role_publishes_telemetry_and_leaves_the_bundle_to_the_driver(
    monkeypatch, tmp_path
):
    """A finished national build publishes its staging run's files and
    stages no bundle of its own: the UK driver's stage step stages the build
    folder with its verification report (tracker task 3.1 · 6)."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    hub = candidate._FakeHub()
    share_fake_hub(monkeypatch, hub)
    out = tmp_path / "national"

    assert builder.main(_argv(input_h5, out, "--epochs", "5")) == 0

    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    run_id = manifest["build_id"]
    assert run_id.startswith("uk-frs-calibration-attempt-")
    # The build's emitter committed the run files; the build uploaded nothing.
    assert hub.uploads == []
    telemetry_paths = uk_staging_paths(hub, "runs")
    assert telemetry_paths == sorted(
        f"runs/{run_id}/{name}"
        for name in (
            "run_manifest.json",
            "progress.json",
            "events.ndjson",
            "calibration_progress.json",
        )
    )
    remote_progress = json.loads(
        hub.files[("policyengine/populace-uk-staging", f"runs/{run_id}/progress.json")]
    )
    assert remote_progress["status"] == "completed"
    remote_manifest = json.loads(
        hub.files[
            ("policyengine/populace-uk-staging", f"runs/{run_id}/run_manifest.json")
        ]
    )
    assert remote_manifest["operation_id"] == "uk_national_calibration"
    delivery = manifest["staging_delivery"]
    assert delivery["mode"] == "local_and_remote"
    assert delivery["upload_successes"] == delivery["upload_attempts"] > 0
    assert delivery["last_error_code"] is None

    assert hub.commits == []
    assert uk_staging_paths(hub, "staged") == []
    assert "staged_dataset" not in manifest
    record = json.loads((out / "build_record.json").read_text())
    assert record["staging_delivery"] == delivery


def _as_an_earlier_commit_built_it(monkeypatch) -> None:
    """Make the build stage every finished national attempt itself, as
    builds of commits before tracker task 3.1 · 6 did, for the re-stage
    command's handling of such a build's own hand-over."""

    from microcosm.build.uk_runtime import full_build_cli

    monkeypatch.setattr(
        full_build_cli, "_national_attempt_stages_its_own_bundle", lambda outcome: True
    )


def test_uk_national_role_leaves_a_build_record_the_emitter_did_not_copy(
    monkeypatch, tmp_path, capsys
):
    """The build record is a bundle file: when the emitter will upload it
    from disk, it keeps its handed-over bytes, without the final staging
    receipt, and the manifest keeps the digest of those bytes; the manifest,
    which the emitter copied, still gains the delivery records. The build
    stages its own bundle as an earlier commit's build did; a build now
    does so only for an attempt its checks stopped."""
    pytest.importorskip("tables")
    _as_an_earlier_commit_built_it(monkeypatch)
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    hub = candidate._FakeHub()
    share_fake_hub(monkeypatch, hub, never_copy={"build_record.json"})
    out = tmp_path / "national"

    assert builder.main(_argv(input_h5, out, "--epochs", "5")) == 0

    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    run_id = manifest["build_id"]
    assert manifest["staged_dataset"]["status"] == "uploaded"
    assert manifest["staging_delivery"]["mode"] == "local_and_remote"
    record_bytes = (out / "build_record.json").read_bytes()
    assert (
        record_bytes
        == hub.files[(UK_STAGING_REPOSITORY, f"staged/{run_id}/build_record.json")]
    )
    assert manifest["outputs"]["build_record"]["sha256"] == (
        hashlib.sha256(record_bytes).hexdigest()
    )
    assert "build_record.json stays as handed over" in capsys.readouterr().err
    _sums_verify(out)


def _national_build(monkeypatch, tmp_path, hub, *extra, **client_options):
    """A remote national build that staged its own bundle, as builds of
    commits before tracker task 3.1 · 6 did; returns its builder and output
    directory.

    ``extra`` are more of the build's arguments."""
    _as_an_earlier_commit_built_it(monkeypatch)
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    share_fake_hub(monkeypatch, hub, **client_options)
    out = tmp_path / "national"
    assert builder.main(_argv(input_h5, out, "--epochs", "5", *extra)) == 0
    return builder, out


def _restage(monkeypatch, out, emitter):
    from test_support.microcosm_build.uk_full_build_cli import load_tool

    stager = load_tool("stage_uk_rowwise_candidate")
    monkeypatch.setattr(stager, "_start_bundle_emitter", lambda: emitter)
    return stager.main(["--run-dir", str(out), "--wait-seconds", "60"])


@pytest.mark.parametrize("delivered", ["during the re-stage", "before the re-stage"])
def test_restaging_a_national_build_records_the_bundle_its_emitter_delivered(
    monkeypatch, tmp_path, capsys, delivered
):
    """A national build rewrites its build record after the hand-over, so a
    bundle built again from the run directory differs from the one handed
    over. The re-stage command records the outcome of the build's own
    hand-over, which a later emitter on the machine delivers, instead of
    handing over a second bundle the Hub refuses as ``REMOTE_DIFFERS``."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.emitter import (
        FakeEmitterClient,
        FakeHandoverQueue,
    )

    hub = candidate._FakeHub()
    queue = FakeHandoverQueue()
    # The build's emitter takes the hand-over and stops before uploading it.
    builder, out = _national_build(
        monkeypatch, tmp_path, hub, queue=queue, deliver=False, answer_receipts=False
    )
    manifest_path = out / "build" / builder.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    run_id = manifest["build_id"]
    staged = manifest["staged_dataset"]
    assert (staged["status"], staged["error_code"]) == ("failed", "UPLOAD_PENDING")
    assert uk_staging_paths(hub, "staged") == []
    (handed_over,) = queue.jobs
    # The build record changed after the hand-over.
    (job,) = queue.jobs.values()
    # The hand-over names the build for the collector: its attempt ID and the
    # release it is a candidate for.
    from microcosm_emitter_interface import CollectorProvenance

    assert job["request"].collector == CollectorProvenance(
        country_code="UK",
        build_id=run_id,
        licensed_data=True,
        release="microcosm-uk-2024-25-national",
    )
    assert (
        job["copied"]["build_record.json"] != (out / "build_record.json").read_bytes()
    )
    if delivered == "before the re-stage":
        # Another emitter on the machine, a later build's, delivers it first.
        FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue).deliver_now()
        assert queue.jobs[handed_over]["receipt"]["status"] == "uploaded"

    capsys.readouterr()
    status = _restage(
        monkeypatch,
        out,
        FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue),
    )
    captured = capsys.readouterr()
    restaged = json.loads(manifest_path.read_text())["staged_dataset"]
    assert (restaged["status"], restaged["error_code"], status) == (
        "already_staged",
        None,
        0,
    )

    # One commit: the bundle the build handed over, with its build record.
    assert len(hub.commits) == 1
    assert (
        hub.files[(UK_STAGING_REPOSITORY, f"staged/{run_id}/build_record.json")]
        == job["copied"]["build_record.json"]
    )
    assert list(queue.jobs) == [handed_over]
    assert restaged["revision"] == hub.sha
    assert restaged["files"] == staged["files"]
    assert json.loads(captured.out) == restaged
    # The command updates the manifest; it says which records it cannot
    # change: the build's completed staging run and its Logbook row.
    assert "staging run" in captured.err and "Logbook row" in captured.err
    assert "still records failed (UPLOAD_PENDING)" in captured.err
    assert "phase dataset_stage_failed" in captured.err
    record = json.loads(manifest_path.read_text())["staged_dataset_handover"]
    assert record["handover_id"] == handed_over
    assert record["files"] == staged["files"]
    at_build = json.loads(manifest_path.read_text())["staged_dataset_at_build"]
    assert at_build["error_code"] == "UPLOAD_PENDING"
    _sums_verify(out)


def test_restaging_a_build_staged_to_the_release_repository_keeps_its_hand_over(
    monkeypatch, tmp_path, capsys
):
    """A build staged before UK bundles moved to the UK staging repository
    recorded its hand-over against the UK release repository. Re-staged
    without ``--repo-id``, it stays there: the command records the build's own
    hand-over instead of uploading the bundle a second time to the
    repository the registry names now."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.emitter import (
        FakeEmitterClient,
        FakeHandoverQueue,
    )

    release_repository = "policyengine/populace-uk-private"
    hub = candidate._FakeHub()
    queue = FakeHandoverQueue()
    builder, out = _national_build(
        monkeypatch,
        tmp_path,
        hub,
        "--staged-dataset-repo-id",
        release_repository,
        queue=queue,
        deliver=False,
        answer_receipts=False,
    )
    manifest_path = out / "build" / builder.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    assert manifest["staged_dataset_handover"]["repository"] == release_repository
    (handed_over,) = queue.jobs
    restager = FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue)
    capsys.readouterr()

    status = _restage(monkeypatch, out, restager)

    restaged = json.loads(manifest_path.read_text())["staged_dataset"]
    assert (restaged["status"], restaged["repository"], status) == (
        "already_staged",
        release_repository,
        0,
    )
    assert restager.bundle_requests == []
    assert list(queue.jobs) == [handed_over]
    assert [commit["repo_id"] for commit in hub.commits] == [release_repository]
    assert uk_staging_paths(hub, "staged") == []
    assert release_repository in capsys.readouterr().err


def test_a_local_only_check_of_a_copied_back_national_build_leaves_its_manifest(
    monkeypatch, tmp_path
):
    """A national build changes its outputs after it records its staged
    dataset: it rewrites its build record, and registers its score receipt
    when it has one. So the ``local_only`` record a ``--local-only`` run
    would write differs from the build's. With ``--modal-receipt`` the command
    leaves the build manifest as the Modal stage wrote it, and a later run
    with the receipt stages the directory."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.emitter import FakeEmitterClient
    from test_support.microcosm_build.modal_copy_back import copy_back
    from test_support.microcosm_build.uk_full_build_cli import load_tool

    hub = candidate._FakeHub()
    # As the Modal runner runs every tool, so the build keeps its bundle local.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    builder, out = _national_build(monkeypatch, tmp_path, hub)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    staged = manifest["staged_dataset"]
    assert (staged["mode"], staged["status"]) == ("local_only", "skipped")
    registered = {
        Path(entry["path"]).name: entry["sha256"]
        for entry in manifest["outputs"].values()
    }
    assert {name: entry["sha256"] for name, entry in staged["files"].items()} != (
        registered
    )
    copied, receipt = copy_back(out, tmp_path / "modal-runs")
    manifest_path = copied / "build" / builder.MANIFEST_FILENAME
    manifest_bytes = manifest_path.read_bytes()
    stager = load_tool("stage_uk_rowwise_candidate")
    started: list[FakeEmitterClient] = []

    def start() -> FakeEmitterClient:
        started.append(FakeEmitterClient(hub_files=hub.files, hub_api=hub))
        return started[-1]

    monkeypatch.setattr(stager, "_start_bundle_emitter", start)
    argv = [
        "--run-dir",
        str(copied),
        "--modal-receipt",
        str(receipt),
        "--wait-seconds",
        "60",
    ]

    assert stager.main([*argv, "--local-only"]) == 0

    assert started == []
    assert manifest_path.read_bytes() == manifest_bytes
    assert stager.main(argv) == 0
    restaged = json.loads(manifest_path.read_text())["staged_dataset"]
    assert (restaged["status"], restaged["revision"]) == ("uploaded", hub.sha)
    assert len(hub.commits) == 1
    _sums_verify(copied)


@pytest.mark.parametrize("receipt_records", ["copied back", "not copied back"])
def test_a_copied_back_national_build_missing_its_dataset_folder_names_it(
    monkeypatch, tmp_path, receipt_records
):
    """A national build keeps its dataset in ``artifacts/``, not beside its
    manifest in ``build/``. When the copy-back lacks ``artifacts/``, the
    refusal names the dataset where the receipt records it: listed as an
    output, or marked as hashed in the Modal container but never copied to
    the runs volume."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.emitter import FakeEmitterClient
    from test_support.microcosm_build.modal_copy_back import (
        copy_back,
        rewrite_receipt,
    )
    from test_support.microcosm_build.uk_full_build_cli import load_tool

    hub = candidate._FakeHub()
    # As the Modal runner runs every tool, so the build keeps its bundle local.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    builder, out = _national_build(monkeypatch, tmp_path, hub)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    copied, receipt = copy_back(out, tmp_path / "modal-runs")
    manifest = json.loads((copied / "build" / builder.MANIFEST_FILENAME).read_text())
    registered = {Path(entry["path"]).name for entry in manifest["outputs"].values()}
    dataset_names = sorted(
        path.name
        for path in (copied / "artifacts").iterdir()
        if path.name in registered
    )
    assert dataset_names
    receipt_paths = [f"out/artifacts/{name}" for name in dataset_names]
    if receipt_records == "not copied back":
        rewrite_receipt(
            receipt,
            lambda content: content.update(outputs_not_mirrored=receipt_paths),
        )
    shutil.rmtree(copied / "artifacts")
    stager = load_tool("stage_uk_rowwise_candidate")
    started: list[FakeEmitterClient] = []

    def start() -> FakeEmitterClient:
        started.append(FakeEmitterClient(hub_files=hub.files, hub_api=hub))
        return started[-1]

    monkeypatch.setattr(stager, "_start_bundle_emitter", start)

    with pytest.raises(SystemExit) as refused:
        stager.main(
            [
                "--run-dir",
                str(copied),
                "--modal-receipt",
                str(receipt),
                "--wait-seconds",
                "60",
            ]
        )

    message = str(refused.value)
    assert "nothing is staged" in message
    for name, receipt_path in zip(dataset_names, receipt_paths, strict=True):
        assert receipt_path in message
        assert f"out/build/{name}" not in message
    assert started == []
    assert hub.commits == []


def test_a_national_re_stage_never_replaces_a_landed_record(monkeypatch, tmp_path):
    """On another machine the emitter does not hold the build's hand-over,
    and the directory's outputs changed after it. A record that says the
    bundle landed, with the outputs handed over, already holds; nothing is
    handed over, so nothing can come back ``REMOTE_DIFFERS``."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.emitter import FakeEmitterClient

    hub = candidate._FakeHub()
    builder, out = _national_build(monkeypatch, tmp_path, hub)
    manifest_path = out / "build" / builder.MANIFEST_FILENAME
    before = manifest_path.read_bytes()
    assert json.loads(before)["staged_dataset"]["status"] == "uploaded"

    other_machine = FakeEmitterClient(hub_files=hub.files, hub_api=hub)
    assert _restage(monkeypatch, out, other_machine) == 0
    assert manifest_path.read_bytes() == before
    assert other_machine.bundle_requests == []
    assert len(hub.commits) == 1


def test_a_national_re_stage_elsewhere_keeps_the_record_it_cannot_decide(
    monkeypatch, tmp_path, capsys
):
    """The build's bundle reached the Hub after the build stopped waiting, and
    the re-stage runs where the emitter does not hold that hand-over. Its new
    hand-over comes back ``REMOTE_DIFFERS``, and the emitter cannot say whether
    the folder holds this build's own bundle, so the manifest keeps its records
    and the command does not advise a second copy under another run id."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.emitter import (
        FakeEmitterClient,
        FakeHandoverQueue,
    )

    hub = candidate._FakeHub()
    queue = FakeHandoverQueue()
    builder, out = _national_build(
        monkeypatch, tmp_path, hub, queue=queue, deliver=False, answer_receipts=False
    )
    # A later emitter on the build's machine delivers the bundle.
    FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue).deliver_now()
    manifest_path = out / "build" / builder.MANIFEST_FILENAME
    before = json.loads(manifest_path.read_text())
    assert before["staged_dataset"]["error_code"] == "UPLOAD_PENDING"

    capsys.readouterr()
    other_machine = FakeEmitterClient(hub_files=hub.files, hub_api=hub)
    assert _restage(monkeypatch, out, other_machine) == 1
    err = capsys.readouterr().err
    after = json.loads(manifest_path.read_text())
    assert after["staged_dataset"] == before["staged_dataset"]
    assert after["staged_dataset_handover"] == before["staged_dataset_handover"]
    assert "another run id" not in err
    assert "may hold the bundle handed over earlier" in err
    assert len(hub.commits) == 1


NATIONAL_H5 = "microcosm_uk_2024_25.h5"


@pytest.mark.parametrize(
    "case", ["landed, then moved", "queued, then moved", "queued, then copied"]
)
def test_a_national_directory_moved_after_its_hand_over(monkeypatch, tmp_path, case):
    """The build's job names its files at the paths they had at hand-over. A
    landed job is recorded wherever the directory is now; a queued one is
    waited for while its files are still at those paths; only one that can
    never finish there is left for a new hand-over of the moved directory."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.emitter import (
        FakeEmitterClient,
        FakeHandoverQueue,
    )

    hub = candidate._FakeHub()
    queue = FakeHandoverQueue()
    builder, out = _national_build(
        monkeypatch,
        tmp_path,
        hub,
        queue=queue,
        deliver=False,
        answer_receipts=False,
        never_copy={NATIONAL_H5},
    )
    (handed_over,) = queue.jobs
    (job,) = queue.jobs.values()
    if case == "landed, then moved":
        FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue).deliver_now()
    moved = tmp_path / "moved"
    if case == "queued, then copied":
        shutil.copytree(out, moved)
    else:
        shutil.move(str(out), str(moved))

    status = _restage(
        monkeypatch,
        moved,
        FakeEmitterClient(hub_files=hub.files, hub_api=hub, queue=queue),
    )
    manifest = json.loads((moved / "build" / builder.MANIFEST_FILENAME).read_text())
    staged = manifest["staged_dataset"]
    run_id = manifest["build_id"]
    remote_record = hub.files[
        (UK_STAGING_REPOSITORY, f"staged/{run_id}/build_record.json")
    ]
    assert len(hub.commits) == 1
    if case == "queued, then moved":
        # Its H5 is gone from the old path: a new job uploads the moved
        # directory, and the emitter keeps retrying the old one.
        assert (staged["status"], status) == ("uploaded", 0)
        record = manifest["staged_dataset_handover"]
        assert record["handover_id"] != handed_over
        # The job names the moved folder's build/, and its dataset and build
        # record where the folder keeps them.
        assert record["run_dir"] == str((moved / "build").resolve())
        assert record["paths"] == {
            NATIONAL_H5: str((moved / "artifacts" / NATIONAL_H5).resolve()),
            "build_record.json": str((moved / "build_record.json").resolve()),
        }
        assert queue.jobs[handed_over]["receipt"]["status"] == "pending"
        assert remote_record == (moved / "build_record.json").read_bytes()
    else:
        # The build's own bundle is the one on the Hub.
        assert (staged["status"], staged["error_code"], status) == (
            "already_staged",
            None,
            0,
        )
        assert staged["revision"] == hub.sha
        assert list(queue.jobs) == [handed_over]
        assert remote_record == job["copied"]["build_record.json"]


def test_a_national_builds_own_hand_over_settled_as_remote_differs_is_recorded(
    monkeypatch, tmp_path, capsys
):
    """The emitter settled the build's own job as ``REMOTE_DIFFERS``: that
    final code replaces the retried one, and no second run id is advised."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.emitter import (
        FakeEmitterClient,
        FakeHandoverQueue,
    )

    hub = candidate._FakeHub()
    queue = FakeHandoverQueue()
    builder, out = _national_build(
        monkeypatch, tmp_path, hub, queue=queue, deliver=False, answer_receipts=False
    )
    manifest_path = out / "build" / builder.MANIFEST_FILENAME
    record = json.loads(manifest_path.read_text())["staged_dataset_handover"]
    settled = FakeEmitterClient(
        bundle_receipts=[
            {
                "status": "failed",
                "error_code": "REMOTE_DIFFERS",
                "revision": None,
                "attempts": 1,
                "repository": UK_STAGING_REPOSITORY,
                "prefix": "",
                "copied_files": [
                    builder.MANIFEST_FILENAME,
                    "build_record.json",
                    "sha256sums.txt",
                    "staged_manifest.json",
                ],
            }
        ]
    )
    capsys.readouterr()
    assert _restage(monkeypatch, out, settled) == 1
    after = json.loads(manifest_path.read_text())
    assert (
        after["staged_dataset"]["status"],
        after["staged_dataset"]["error_code"],
    ) == (
        "failed",
        "REMOTE_DIFFERS",
    )
    assert after["staged_dataset_handover"] == record
    assert settled.bundle_requests == []
    assert "another run id" not in capsys.readouterr().err


def test_uk_national_dry_run_prints_the_plan_and_writes_nothing(
    monkeypatch, tmp_path, capsys
):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    out = tmp_path / "national"

    assert builder.main(_argv(input_h5, out, "--dry-run")) == 0

    plan = json.loads(capsys.readouterr().out)
    assert plan["build_kind"] == "uk_national_calibrated_candidate_plan"
    assert plan["release_role"] == "national"
    assert plan["release_id"] == UK_NATIONAL_RELEASE_ID
    assert plan["dry_run"] is True
    assert plan["targets"]["active"] == plan["targets"]["compiled"] == 2
    assert plan["targets"]["register_sha256"] == registry.version
    assert plan["doctrine"]["epochs"] == 1500
    assert plan["doctrine"]["target_weight_rule"] == "loss_family_sized"
    assert plan["doctrine_overrides"] == {}
    assert plan["parameters"]["release_role"] == "national"
    assert plan["engine"] == "not_run"
    assert plan["releasable"] is False
    # The compiled graph's inventory rides the plan.
    assert [node["id"] for node in plan["graph"]["nodes"]] == [
        "uk.full.spine_checkpoint",
        "uk.full.national_targets",
        "uk.full.national_problem",
        "uk.full.dense",
        "uk.full.calibrated",
        "uk.full.gates.calibrated",
    ]
    assert not out.exists()


def test_uk_national_role_marks_the_staging_run_failed_on_a_refusal(
    monkeypatch, tmp_path
):
    """A register that does not compile refuses inside the targets node; the
    driver records the failure sidecar, the failed row and the failed run."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        full_targets,
        "compile_uk_target_registry",
        lambda facts, target_period: SimpleNamespace(
            registry=None, unsupported=("dwp.uc.households",)
        ),
    )
    out = tmp_path / "national"
    assert builder.main(_argv(input_h5, out, "--staging-local-only")) == 1
    failure = json.loads((out / "build" / "failure.json").read_text())
    assert "failed to compile" in failure["message"]
    runs = sorted(path.name for path in (out / "build" / "staging" / "runs").iterdir())
    assert len(runs) == 1
    bundle = validate_v2_bundle(out / "build" / "staging", runs[0])
    assert bundle["progress"]["status"] == "failed"
    assert not (out / "build_record.json").exists()
    rows = load_spool_rows(out / "build" / "logbook-spool")
    assert len(rows) == 1
    assert rows[0].disposition == "failed"
    assert rows[0].pipeline == "uk-frs-calibration"


def test_uk_national_role_refuses_every_build_until_the_exclusion_is_signed(
    monkeypatch, tmp_path
):
    """Until the degenerate-surface register's area-basis exclusion is signed
    for the national line, a national build is stopped by its household-base
    stage once its input is authenticated (microcosm#931; 2.1 · 1): on a test
    register whose entry lists the local line alone, as the committed entry
    does, the driver records the failure sidecar with the stop, the refusal
    among its failures, as its message, the failed row and the run closed
    ``blocked`` at that stage, and writes no build record."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    evaluated = use_national_exclusion_register(
        monkeypatch,
        write_national_exclusion_register(
            tmp_path / "register.json", release_lines=("local",)
        ),
    )
    out = tmp_path / "national"
    assert builder.main(_argv(input_h5, out, "--staging-local-only")) == 1
    assert evaluated == [date.fromisoformat(_REVIEW_DATE)]
    failure = json.loads((out / "build" / "failure.json").read_text())
    assert failure["message"].startswith(
        "Checks stopped the build at stage 'calibration.household_base'"
    )
    assert "does not list the national line" in failure["message"]
    runs = sorted(path.name for path in (out / "build" / "staging" / "runs").iterdir())
    assert len(runs) == 1
    bundle = validate_v2_bundle(out / "build" / "staging", runs[0])
    assert bundle["progress"]["status"] == "blocked"
    assert bundle["progress"]["block"]["phase"] == "calibration.household_base"
    assert bundle["progress"]["block"]["blocking_gate_ids"] == [
        "uk_national_area_basis_exclusion_signed"
    ]
    assert not (out / "build_record.json").exists()
    rows = load_spool_rows(out / "build" / "logbook-spool")
    assert [row.disposition for row in rows] == ["failed"]


def test_uk_national_dry_run_is_refused_until_the_exclusion_is_signed(
    monkeypatch, tmp_path, capsys
):
    """A dry run takes its graph inventory from the national preparation, so
    an exclusion not signed for the national line stops it at the
    household-base stage there, after the dry run's own reads of the input
    and the targets, and no plan is printed (microcosm#931; 2.1 · 1)."""
    from microcosm.build.check_run import StageBlockedError

    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    evaluated = use_national_exclusion_register(
        monkeypatch,
        write_national_exclusion_register(
            tmp_path / "register.json", release_lines=("local",)
        ),
    )
    out = tmp_path / "national"
    with pytest.raises(StageBlockedError, match="does not list the national line"):
        builder.main(_argv(input_h5, out, "--dry-run"))
    assert evaluated == [date.fromisoformat(_REVIEW_DATE)]
    assert capsys.readouterr().out == ""
    assert not out.exists()


def test_uk_national_role_refuses_an_occupied_output_directory(monkeypatch, tmp_path):
    """The seam refused to overwrite an existing candidate artifact; the graph
    driver refuses it with the other argument refusals, before the attempt
    opens, so a second run into the same ``--out`` leaves the first candidate's
    directory exactly as it was: no failure sidecar, no second Logbook row
    (microcosm#1057 review round 2, item 9)."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    out = tmp_path / "national"
    assert builder.main(_argv(input_h5, out, "--no-staging", "--epochs", "5")) == 0
    before = {
        str(path.relative_to(out)): _sha(path)
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }
    head = load_spool_rows(out / "build" / "logbook-spool")[0].row_digest

    with pytest.raises(
        FileExistsError, match="refusing to overwrite existing candidate artifact"
    ):
        builder.main(
            _argv(
                input_h5,
                out,
                "--no-staging",
                "--epochs",
                "5",
                "--logbook-prev-row-digest",
                head,
            )
        )

    after = {
        str(path.relative_to(out)): _sha(path)
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }
    assert after == before
    assert not (out / "build" / "failure.json").exists()
    rows = load_spool_rows(out / "build" / "logbook-spool")
    assert [row.disposition for row in rows] == ["iterating"]


def test_uk_national_role_blocks_on_a_failed_seam_gate(monkeypatch, tmp_path):
    """A blocking calibration-seam outcome stops the artifact after the
    battery, block included, is on disk: no H5, no build record, a failed row."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        calibration_run,
        "uk_aggregate_admin_totals",
        lambda frame, manifest: (
            {name: value * 5.0 for name, value in seam._admin_anchor_values().items()},
            [],
        ),
    )
    out = tmp_path / "blocked"

    assert builder.main(_argv(input_h5, out, "--no-staging", "--epochs", "5")) == 1

    gates = json.loads(
        (out / "build" / "microcosm_uk_2024_25.terminal_gates.json").read_text()
    )
    assert gates["blocked_at_phase"] == "calibration.end"
    assert gates["gates"]["uk_calibration_aggregate_admin"]["status"] == "failed"
    assert not (out / "artifacts" / "microcosm_uk_2024_25.h5").exists()
    assert not (out / "build_record.json").exists()
    assert (out / "build" / "calibration_diagnostics.json").is_file()
    assert (out / "build" / "target_support_manifest.json").is_file()
    completion = json.loads((out / "build" / "build.json").read_text())
    assert completion["kind"] == "uk_national_build_refused"
    rows = load_spool_rows(out / "build" / "logbook-spool")
    assert rows[0].disposition == "failed"
    assert "candidate_blocked" in rows[0].phases_reached
    assert (
        rows[0].gate_verdicts["uk_calibration_aggregate_admin"]["verdict"] == "failed"
    )


def test_uk_national_role_closes_a_seam_block_as_a_blocked_run(monkeypatch, tmp_path):
    """The seam battery's refusal closes the staging run ``blocked`` at the
    terminal phase, naming the refusing gate, while the row stays ``failed``."""
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        calibration_run,
        "uk_aggregate_admin_totals",
        lambda frame, manifest: (
            {name: value * 5.0 for name, value in seam._admin_anchor_values().items()},
            [],
        ),
    )
    out = tmp_path / "blocked"

    assert (
        builder.main(_argv(input_h5, out, "--staging-local-only", "--epochs", "5")) == 1
    )

    runs = sorted(path.name for path in (out / "build" / "staging" / "runs").iterdir())
    bundle = validate_v2_bundle(out / "build" / "staging", runs[0])
    assert bundle["progress"]["status"] == "blocked"
    assert bundle["progress"]["block"]["phase"] == "calibration.end"
    assert (
        "uk_calibration_aggregate_admin"
        in bundle["progress"]["block"]["blocking_gate_ids"]
    )
    checks = [
        e for e in bundle["events"] if e["stage_id"] == "release_check_evaluation"
    ]
    statuses = checks[-1]["details"]["gate_statuses"]
    assert statuses["uk_calibration_aggregate_admin"] == "failed"
    assert load_spool_rows(out / "build" / "logbook-spool")[0].disposition == "failed"


# --- Behaviours re-anchored from the retired seam command's tests (B3) ---


def test_uk_national_role_has_no_release_id_flag(tmp_path) -> None:
    """Canonical ids are the role's own; the seam's --release-id is gone."""

    builder = candidate._load_builder_module()
    (tmp_path / "spine.h5").write_bytes(b"spine")
    with pytest.raises(SystemExit):
        builder._parse_args(
            _argv(tmp_path / "spine.h5", tmp_path / "out", "--release-id", "dev-x")
        )


def test_uk_national_role_accepts_operator_exclusions_and_refuses_a_bad_sha(
    tmp_path,
) -> None:
    builder = candidate._load_builder_module()
    (tmp_path / "spine.h5").write_bytes(b"spine")
    exclusions = tmp_path / "operator.json"
    exclusions.write_text("{}", encoding="utf-8")
    argv = _argv(tmp_path / "spine.h5", tmp_path / "out")
    argv[argv.index("--input-sha256") + 1] = "0" * 64
    parsed = builder._parse_args([*argv, "--measure-exclusions", str(exclusions)])
    builder._validate_cli_args(parsed)
    assert parsed.measure_exclusions == exclusions
    argv[argv.index("--input-sha256") + 1] = "not-a-sha"
    with pytest.raises(SystemExit):
        builder._parse_args(argv)


def test_uk_national_role_exposes_the_shared_staging_modes(tmp_path) -> None:
    builder = candidate._load_builder_module()
    (tmp_path / "spine.h5").write_bytes(b"spine")
    argv = _argv(tmp_path / "spine.h5", tmp_path / "out")
    argv[argv.index("--input-sha256") + 1] = "0" * 64
    remote = builder._parse_args(argv)
    local = builder._parse_args([*argv, "--staging-local-only"])
    disabled = builder._parse_args([*argv, "--no-staging"])
    assert remote.staging_repo_id == "policyengine/populace-uk-staging"
    assert not remote.staging_local_only and not remote.no_staging
    assert local.staging_local_only and not local.no_staging
    assert disabled.no_staging
    with pytest.raises(SystemExit):
        builder._parse_args([*argv, "--staging-repo-id", ""])
    with pytest.raises(SystemExit):
        builder._parse_args([*argv, "--staging-local-only", "--staging-read-back"])


def _foreign_artifact(ledger_dir: Path, *, facts_sha256: str, manifest_sha256):
    return SimpleNamespace(
        facts=None,
        facts_sha256=facts_sha256,
        manifest_sha256=manifest_sha256,
        fact_schema_versions=("chronicle.consumer_fact.v4",),
        path=ledger_dir,
        provenance=lambda: {
            "facts_sha256": facts_sha256,
            "manifest_sha256": manifest_sha256,
            "artifact_id": "foreign",
        },
    )


@pytest.mark.parametrize("manifest_sha256", ["c" * 64, None])
def test_uk_national_role_refuses_a_feed_outside_the_committed_pin(
    monkeypatch, tmp_path, manifest_sha256
) -> None:
    """The committed pin is checked before the register compiles."""

    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    # The fixture stubs the check; this test wants the real one.
    monkeypatch.setattr(
        full_targets,
        "require_committed_uk_chronicle_feed_pin",
        require_committed_uk_chronicle_feed_pin,
    )
    pin = load_uk_chronicle_feed()
    artifact = _foreign_artifact(
        tmp_path / "ledger",
        facts_sha256=pin.facts_sha256,
        manifest_sha256=manifest_sha256,
    )
    monkeypatch.setattr(
        full_targets, "load_ledger_consumer_artifact", lambda path, **kwargs: artifact
    )

    def compile_must_not_run(facts, target_period):
        raise AssertionError("the register compiled before the feed pin was checked")

    monkeypatch.setattr(
        full_targets, "compile_uk_target_registry", compile_must_not_run
    )
    out = tmp_path / "national"
    assert builder.main(_argv(input_h5, out, "--staging-local-only")) == 1
    failure = json.loads((out / "build" / "failure.json").read_text())
    assert "manifest: loaded" in failure["message"]
    # The refusal happened after telemetry opened: the local run reads failed.
    runs = sorted(path.name for path in (out / "build" / "staging" / "runs").iterdir())
    assert (
        validate_v2_bundle(out / "build" / "staging", runs[0])["progress"]["status"]
        == "failed"
    )


def test_uk_national_role_records_an_unpinned_feed_override(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        full_targets,
        "require_committed_uk_chronicle_feed_pin",
        require_committed_uk_chronicle_feed_pin,
    )
    artifact = _foreign_artifact(
        tmp_path / "ledger", facts_sha256="0" * 64, manifest_sha256="c" * 64
    )
    monkeypatch.setattr(
        full_targets, "load_ledger_consumer_artifact", lambda path, **kwargs: artifact
    )
    out = tmp_path / "national"
    argv = _argv(
        input_h5, out, "--no-staging", "--epochs", "5", "--allow-unpinned-feed"
    )
    argv[argv.index("--ledger-facts-sha256") + 1] = "0" * 64
    argv[argv.index("--ledger-manifest-sha256") + 1] = "c" * 64
    assert builder.main(argv) == 0
    record = json.loads((out / "build_record.json").read_text())
    assert record["run_config"]["allow_unpinned_feed"] is True
    # The pin the artifact was checked against is the committed one.
    assert record["run_config"]["chronicle_feed_pin"]["facts_sha256"] != "0" * 64
    operations = json.loads((out / "build" / "operations.json").read_text())
    assert operations["configuration"]["allow_unpinned_feed"] is True


# --- the end-of-build comparison with the reference (microcosm#823 E2, #1095) --

REFERENCE_BUILD = "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"
REFERENCE_LABEL = f"{UK_NATIONAL_RELEASE_ID}@{REFERENCE_BUILD}"


def _fake_evaluator(receipt_of, calls: list[dict]):
    """A stand-in for microcosm.build.uk_runtime.candidate_score."""

    class Module:
        @staticmethod
        def evaluate_uk_candidate_against_reference(**kwargs):
            calls.append(kwargs)
            return receipt_of(kwargs)

        @staticmethod
        def uk_default_measure_resolver_factory(scratch_dir, year):
            return lambda path, frame: None

        @staticmethod
        def pruned_warning(score):
            pruned = score.get("reference_unresolvable_pruned") or {}
            if not pruned.get("n_pruned"):
                return None
            return "warning: pruned from BOTH arms: " + ", ".join(pruned["measures"])

    return Module


def _receipt(kwargs, *, pruned_measures=()):
    n_pruned = len(pruned_measures)
    targets = {"candidate_lower_count": 1, "reference_lower_count": 0, "equal_count": 0}
    return {
        "artifacts": {
            "candidate": {"sha256": kwargs["candidate_sha256"]},
            "reference": {
                "sha256": kwargs["reference_sha256"],
                "label": kwargs["reference_label"],
            },
        },
        "candidate_full_loss": 0.01,
        "reference_full_loss": 0.2,
        "register": {"n_specs": 1},
        # A record array the reviewed telemetry artifact must not carry.
        "head_to_head": {
            "schema_version": 1,
            "loss": {"candidate": 0.01, "reference": 0.2},
            "targets": {
                **targets,
                "compared": [
                    {
                        "name": "dwp.uc.households@2025",
                        "family": "dwp_universal_credit",
                        "candidate_relative_error": 0.01,
                        "reference_relative_error": 0.2,
                        "lower_absolute_relative_error": "candidate",
                    }
                ],
            },
            "by_family": {"dwp_universal_credit": targets},
        },
        "signed_asymmetries": [{"id": "reference_own_registry", "description": "…"}],
        "measure_resolution": {
            "candidate": {"rounds": [{"round": 0}]},
            "reference": None,
        },
        "reference_unresolvable_pruned": {
            "n_pruned": n_pruned,
            "n_scored": 1,
            "n_surface": 1 + n_pruned,
            "pruned_targets": {},
            "measures": list(pruned_measures),
            "families": {"dwp_universal_credit": n_pruned} if n_pruned else {},
            "note": "pruned",
        },
        "reference": kwargs["reference_record"],
        "evaluation": {
            "schema_version": 2,
            "rule": "microcosm#1095",
            "reference": kwargs["reference_label"],
            "scored_surface": {
                "n_scored": 1,
                "n_pruned": n_pruned,
                "n_surface": 1 + n_pruned,
            },
            "losses": {"candidate_full_loss": 0.01, "reference_full_loss": 0.2},
            "targets": targets,
            "no_threshold_applied": True,
        },
    }


def _reference_argv(input_h5: Path, tmp_path: Path, *extra: str) -> list[str]:
    """A reference file and the record a cut's fetch writes for it."""

    reference = tmp_path / "reference.h5"
    shutil.copyfile(input_h5, reference)
    record = UKCutReference(
        release=UK_NATIONAL_RELEASE_ID,
        build=REFERENCE_BUILD,
        repo_id="policyengine/populace-uk-private",
        path_in_repo=f"releases/{UK_NATIONAL_RELEASE_ID}/{REFERENCE_BUILD}/x.h5",
        filename=reference.name,
        sha256=_sha(reference),
        size_bytes=reference.stat().st_size,
        built_with_model_package={"name": "policyengine-uk", "version": "2.174.1"},
        built_with_core_package={"name": "policyengine-core", "version": "3.33.3"},
        evidence={
            "key": "release_certification",
            "filename": "release_certification.json",
            "sha256": "1" * 64,
        },
        resolved_at="2026-11-10T12:00:00Z",
    )
    record_path = write_uk_cut_reference(tmp_path / "reference.json", record)
    return [
        "--reference-h5",
        str(reference),
        "--reference-record",
        str(record_path),
        *extra,
    ]


def test_uk_dense_role_refuses_the_national_reference_flags(tmp_path) -> None:
    builder = candidate._load_builder_module()
    args = argparse.Namespace(
        target_loss_cap=None,
        allow_unpinned_feed=False,
        target_weight_rule="grain_equal",
        reference_h5=tmp_path / "reference.h5",
        reference_record=None,
    )
    with pytest.raises(ValueError, match="--reference-h5/--reference-record"):
        builder._refuse_national_role_arguments(
            args, builder.uk_rowwise_posture("dense")
        )


def test_uk_national_role_refuses_the_dense_reference_surface(tmp_path) -> None:
    # The national cut's certify step reads its reference surface
    # (microcosm#1095); the national build runs no export-surface gate.
    builder = candidate._load_builder_module()
    (tmp_path / "spine.h5").write_bytes(b"spine")
    parsed = builder._parse_args(
        _argv(
            tmp_path / "spine.h5",
            tmp_path / "out",
            "--reference-surface",
            str(tmp_path / "reference_surface.json"),
        )
    )
    with pytest.raises(ValueError, match="--reference-surface"):
        builder._validate_cli_args(parsed)


def test_uk_national_role_requires_the_reference_pair(monkeypatch, tmp_path):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    out = tmp_path / "out"
    assert (
        builder.main(
            _argv(input_h5, out, "--no-staging", "--reference-h5", str(input_h5))
        )
        == 1
    )
    failure = json.loads((out / "build" / "failure.json").read_text())
    assert "must be given together" in failure["message"]
    assert not (out / "artifacts" / "microcosm_uk_2024_25.h5").exists()


def test_uk_national_role_refuses_a_reference_the_record_does_not_name(
    monkeypatch, tmp_path
):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    argv = _reference_argv(input_h5, tmp_path)
    (tmp_path / "reference.h5").write_bytes(b"another file")
    out = tmp_path / "out"

    assert builder.main(_argv(input_h5, out, "--no-staging", *argv)) == 1
    failure = json.loads((out / "build" / "failure.json").read_text())
    assert "is" in failure["message"] and "bytes" in failure["message"]
    assert not (out / "artifacts" / "microcosm_uk_2024_25.h5").exists()


def test_uk_national_role_refuses_the_reference_without_the_scorer() -> None:
    def missing(name: str):
        raise ImportError(name)

    with pytest.raises(ValueError, match="head-to-head scorer"):
        national_role._load_candidate_evaluator(importer=missing)


def test_uk_national_role_compares_with_the_reference(monkeypatch, tmp_path, capsys):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    calls: list[dict] = []
    module = _fake_evaluator(
        lambda kwargs: _receipt(
            kwargs, pruned_measures=("benunit.uc_calibration_child_count",)
        ),
        calls,
    )
    monkeypatch.setattr(
        national_role, "_load_candidate_evaluator", lambda importer=None: module
    )
    out = tmp_path / "national"

    assert (
        builder.main(
            _argv(
                input_h5,
                out,
                "--no-staging",
                "--epochs",
                "5",
                *_reference_argv(input_h5, tmp_path),
            )
        )
        == 0
    )

    call = calls[0]
    assert call["candidate_h5"] == out / "artifacts" / "microcosm_uk_2024_25.h5"
    assert call["candidate_sha256"] == _sha(
        out / "artifacts" / "microcosm_uk_2024_25.h5"
    )
    assert call["reference_h5"] == tmp_path / "reference.h5"
    assert call["reference_sha256"] == _sha(tmp_path / "reference.h5")
    assert call["reference_label"] == REFERENCE_LABEL
    assert call["reference_record"]["build"] == REFERENCE_BUILD
    # The registries the scorer receives are the ones the graph solved and
    # froze, by content hash.
    assert call["target_registry"].version == registry.version
    assert call["band_edge_registry"].version == registry.version
    assert call["calibration_year"] == 2025
    receipt_path = out / "build" / "score_vs_reference.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["evaluation"]["reference"] == REFERENCE_LABEL
    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    evaluation = manifest["evaluation"]
    assert evaluation["status"] == "completed"
    assert evaluation["reference"] == REFERENCE_LABEL
    assert "verdict" not in evaluation
    assert evaluation["losses"] == {
        "candidate_full_loss": 0.01,
        "reference_full_loss": 0.2,
    }
    assert evaluation["scored_surface"] == {
        "n_scored": 1,
        "n_pruned": 1,
        "n_surface": 2,
    }
    assert evaluation["pruned_measures"] == ["benunit.uc_calibration_child_count"]
    assert evaluation["pruned_families"] == {"dwp_universal_credit": 1}
    assert evaluation["receipt"]["sha256"] == _sha(receipt_path)
    assert evaluation["reference_input"]["label"] == REFERENCE_LABEL
    assert evaluation["reference_input"]["sha256"] == _sha(tmp_path / "reference.h5")
    assert manifest["outputs"]["score_receipt"]["sha256"] == _sha(receipt_path)
    # The absent measure is named loudly on stderr, never hidden.
    assert "benunit.uc_calibration_child_count" in capsys.readouterr().err


def test_uk_national_role_records_an_evaluation_error_without_failing(
    monkeypatch, tmp_path, capsys
):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)

    def explode(kwargs):
        raise RuntimeError("the reference frame refused to load")

    module = _fake_evaluator(explode, [])
    monkeypatch.setattr(
        national_role, "_load_candidate_evaluator", lambda importer=None: module
    )
    out = tmp_path / "national"

    assert (
        builder.main(
            _argv(
                input_h5,
                out,
                "--no-staging",
                "--epochs",
                "5",
                *_reference_argv(input_h5, tmp_path),
            )
        )
        == 0
    )

    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    assert manifest["evaluation"]["status"] == "error"
    assert "refused to load" in manifest["evaluation"]["error"]
    assert manifest["evaluation"]["receipt"] is None
    assert "score_receipt" not in manifest["outputs"]
    assert not (out / "build" / "score_vs_reference.json").exists()
    assert "the comparison with the reference failed" in capsys.readouterr().err


def test_uk_national_role_evaluates_before_it_completes(monkeypatch, tmp_path, capsys):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    calls: list[dict] = []
    module = _fake_evaluator(lambda kwargs: _receipt(kwargs), calls)
    monkeypatch.setattr(
        national_role, "_load_candidate_evaluator", lambda importer=None: module
    )
    out = tmp_path / "national"

    assert (
        builder.main(
            _argv(
                input_h5,
                out,
                "--staging-local-only",
                "--epochs",
                "5",
                *_reference_argv(input_h5, tmp_path),
            )
        )
        == 0
    )

    manifest = json.loads((out / "build" / builder.MANIFEST_FILENAME).read_text())
    run_id = manifest["build_id"]
    assert manifest["evaluation"]["status"] == "completed"
    assert manifest["evaluation"]["reference"] == REFERENCE_LABEL
    assert manifest["outputs"]["score_receipt"]["sha256"] == _sha(
        out / "build" / "score_vs_reference.json"
    )
    # Only staging the bundle writes its sums file, so none lists the receipt.
    assert not (out / "build" / "sha256sums.txt").exists()
    bundle = validate_v2_bundle(out / "build" / "staging", run_id)
    assert bundle["progress"]["status"] == "completed"
    events = [
        (event["stage_id"], event["status"])
        for event in bundle["events"]
        if event["stage_id"] == "reference_evaluation"
    ]
    assert events == [
        ("reference_evaluation", "started"),
        ("reference_evaluation", "completed"),
    ]
    # The evaluation ran before completion; a finished attempt stages no
    # bundle of its own (tracker task 3.1 · 6).
    stage_ids = [event["stage_id"] for event in bundle["events"]]
    assert "dataset_staging" not in stage_ids
    assert stage_ids.index("reference_evaluation") < stage_ids.index("complete")
    artifacts = out / "build" / "staging" / "runs" / run_id / "artifacts"
    staged_receipt = json.loads((artifacts / "score_vs_reference.json").read_text())
    assert staged_receipt["evaluation"]["reference"] == REFERENCE_LABEL
    # The staged copy keeps the summary, the pruned block and the counts and
    # drops the record arrays the reviewed-artifact policy refuses; the full
    # receipt is beside the outputs.
    assert "reference_unresolvable_pruned" in staged_receipt
    assert staged_receipt["head_to_head"]["targets"]["candidate_lower_count"] == 1
    assert "compared" not in staged_receipt["head_to_head"]["targets"]
    for key in ("signed_asymmetries", "measure_resolution"):
        assert key not in staged_receipt
    full_receipt = json.loads((out / "build" / "score_vs_reference.json").read_text())
    compared = full_receipt["head_to_head"]["targets"]["compared"]
    assert compared[0]["lower_absolute_relative_error"] == "candidate"
    assert calls[0]["candidate_sha256"] == manifest["outputs"]["dataset"]["sha256"]
    # The completion marker binds the final bytes: the build record gained
    # the delivery summary and the manifest its receipts after publication,
    # and ``build.json`` was re-issued over both.
    completion = json.loads((out / "build" / "build.json").read_text())
    for role, path in (
        ("build_record", out / "build_record.json"),
        ("rowwise_candidate_manifest", out / "build" / builder.MANIFEST_FILENAME),
    ):
        assert completion[role]["sha256"] == _sha(path), role
        assert completion[role]["size_bytes"] == path.stat().st_size
        assert "note" not in completion[role]
    assert completion["dataset"]["sha256"] == _sha(
        out / "artifacts" / "microcosm_uk_2024_25.h5"
    )


def test_uk_national_dry_run_records_the_reference(monkeypatch, tmp_path, capsys):
    pytest.importorskip("tables")
    builder = candidate._load_builder_module()
    input_h5, _registry, _artifact, _pin = _national_inputs(monkeypatch, tmp_path)
    module = _fake_evaluator(lambda kwargs: _receipt(kwargs), [])
    monkeypatch.setattr(
        national_role, "_load_candidate_evaluator", lambda importer=None: module
    )

    assert (
        builder.main(
            _argv(
                input_h5,
                tmp_path / "plan",
                "--dry-run",
                "--no-staging",
                *_reference_argv(input_h5, tmp_path),
            )
        )
        == 0
    )

    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["reference"]["label"] == REFERENCE_LABEL
    assert plan["reference"]["sha256"] == _sha(tmp_path / "reference.h5")
    assert "record" not in plan["reference"]
    assert not (tmp_path / "plan").exists()


def test_uk_national_role_loads_the_real_scorer_by_its_public_name() -> None:
    """The driver calls the scorer's public factory name; loading the real
    module (no stand-in) proves the name exists (Vahid's #965 note 1)."""
    module = national_role._load_candidate_evaluator()
    assert module.__name__ == "microcosm.build.uk_runtime.candidate_score"
    assert callable(module.uk_default_measure_resolver_factory)
    assert callable(module.evaluate_uk_candidate_against_reference)


def test_uk_score_receipt_telemetry_summary_keeps_the_pruned_block() -> None:
    """The staged copy drops the per-target comparisons and the two other
    record arrays and keeps the pruned block whole, including a populated
    pruned_targets mapping (the block a real run fills with many rows;
    Vahid's #965 note 2)."""
    pruned_targets = {
        f"dwp/uc/family_{i}": {
            "name": f"dwp/uc/family_{i}",
            "family": "dwp_universal_credit",
            "unresolvable_measure": "benunit.uc_calibration_child_count",
            "reason": "provider failed computing benunit.uc_calibration_child_count",
            "adjudication": "microcosm#823",
        }
        for i in range(3)
    }
    score = {
        "artifacts": {"candidate": {"sha256": "1" * 64}},
        "head_to_head": {
            "targets": {
                "candidate_lower_count": 1,
                "reference_lower_count": 0,
                "equal_count": 0,
                "compared": [{"name": "a@0", "lower_absolute_relative_error": "x"}],
            },
            "by_family": {},
        },
        "signed_asymmetries": [{"id": "x"}],
        "measure_resolution": {"candidate": {"rounds": []}},
        "reference_unresolvable_pruned": {
            "n_pruned": 3,
            "n_scored": 1,
            "n_surface": 4,
            "pruned_targets": pruned_targets,
            "measures": ["benunit.uc_calibration_child_count"],
            "families": {"dwp_universal_credit": 3},
            "reviewed_register": {"resource": "r.json", "sha256": "2" * 64},
            "note": "pruned",
        },
        "evaluation": {"reference": REFERENCE_LABEL},
    }
    summary = national_role._score_receipt_telemetry_summary(score)
    assert set(summary) == {
        "artifacts",
        "head_to_head",
        "reference_unresolvable_pruned",
        "evaluation",
    }
    assert summary["head_to_head"]["targets"] == {
        "candidate_lower_count": 1,
        "reference_lower_count": 0,
        "equal_count": 0,
    }
    assert summary["reference_unresolvable_pruned"]["pruned_targets"] == pruned_targets

    # No list of mappings survives (the staging content policy's record
    # array refusal); the pruned rows are a mapping keyed by target name.
    def _record_arrays(value):
        if isinstance(value, list):
            return any(isinstance(item, dict) for item in value) or any(
                _record_arrays(item) for item in value
            )
        if isinstance(value, dict):
            return any(_record_arrays(item) for item in value.values())
        return False

    assert not _record_arrays(summary)
