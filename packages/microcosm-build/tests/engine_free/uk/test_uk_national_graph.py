"""The national release role on the graph: kernels, composition, evidence.

These tests stand on the calibration seam suite's synthetic frame, sidecar
and register (``test_support.microcosm_build.uk_calibration_run``): the same
inputs the seam solved, now bound as a spine checkpoint and solved through
``uk.full.national_targets`` → ``uk.full.national_problem`` →
``uk.full.dense`` → ``uk.full.calibrated`` → ``uk.full.gates.calibrated``.
The register materialises from the frame's own columns (no engine), as
scoring does with no resolved measures (``resolution=None``). The national
line builds only on a geography-first spine of one geographic clone
(microcosm#931), so the bound
sidecar records the stand-in geography-first roster and block
(``uk_full_build_cli.geography_first_sidecar_fields``) at the frame's clone
count; the frame itself carries no area column, since the problem's refusal
reads the sidecar alone.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build.uk_runtime import calibration_run, full_targets, graph_national
from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count
from microcosm.build.uk_runtime.graph_build import (
    UKBoundSpineKernel,
    bound_spine_graph,
)
from microcosm.build.uk_runtime.graph_calibration import register_uk_calibration_kernels
from microcosm.build.uk_runtime.graph_national import (
    NATIONAL_GATES_NODE,
    NATIONAL_PROBLEM_NODE,
    NATIONAL_TARGETS_NODE,
    UKNationalBuildConfig,
    register_uk_national_kernels,
    uk_national_graph,
)
from microcosm.build.uk_runtime.national_calibration import (
    CalibrationFrameAdapter,
    national_calibration_mass_reason,
)
from microcosm.build.uk_runtime.national_doctrine import (
    UKNationalSolveDoctrine,
    uk_doctrine_with_overrides,
    uk_national_target_loss_weights,
)
from microcosm.build.uk_runtime.national_frame import write_uk_national_frame
from microcosm.calibrate import calibrate
from microcosm.calibrate.artifacts import decode_problem
from microcosm.frame import WeightKind
from microcosm.graph import ContentStore, KernelRegistry, compile_graph, run_graph
from test_support.microcosm_build import uk_calibration_run as seam
from test_support.microcosm_build.uk_calibration_run import (  # noqa: F401
    _cgt_projection,
)
from test_support.microcosm_build.uk_check_parts import uk_part_ids
from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame
from test_support.microcosm_build.uk_full_build_cli import (
    committed_registers_review_date,
    geography_first_sidecar_fields,
)


@pytest.fixture(autouse=True)
def _admin_totals(monkeypatch):
    monkeypatch.setattr(
        calibration_run,
        "uk_aggregate_admin_totals",
        lambda frame, manifest: (seam._admin_anchor_values(), []),
    )


def _patch_target_inputs(monkeypatch, registry, *, committed_facts_sha256="1" * 64):
    """Stand in for the pinned Chronicle artifact: the fixture register.

    The stand-in pin's facts digest is ``committed_facts_sha256``; any other
    than the artifact's (``"1" * 64``) is a feed that differs from the pin,
    which the stand-in check admits, as ``--allow-unpinned-feed`` does."""
    artifact = SimpleNamespace(
        facts=None,
        facts_sha256="1" * 64,
        manifest_sha256="2" * 64,
        fact_schema_versions=("chronicle.consumer_fact.v4",),
        provenance=lambda: {
            "facts_sha256": "1" * 64,
            "manifest_sha256": "2" * 64,
            "artifact_id": "synthetic-national-fixture",
        },
    )
    monkeypatch.setattr(
        full_targets, "load_ledger_consumer_artifact", lambda path, **kwargs: artifact
    )
    monkeypatch.setattr(
        full_targets,
        "require_committed_uk_chronicle_feed_pin",
        lambda facts_sha256, **kwargs: SimpleNamespace(
            facts_sha256=committed_facts_sha256,
            manifest_sha256="2" * 64,
            consumer_fact_schema_versions=("chronicle.consumer_fact.v4",),
            to_dict=lambda: {
                "facts_sha256": committed_facts_sha256,
                "manifest_sha256": "2" * 64,
            },
        ),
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
        full_targets, "_ledger_provenance", lambda artifact: {"artifact_id": "fixture"}
    )
    return artifact


def _bound_inputs(tmp_path, frame, **sidecar_fields):
    """The bound checkpoint's sources for ``frame``: its H5, a build sidecar
    and gate report that authenticate it, and a stand-in ledger.

    The sidecar records a geography-first roster and block and the frame's
    geographic clone count, as a spine the national line builds on does
    (microcosm#931); ``sidecar_fields`` replace any of its fields.
    """
    input_h5 = tmp_path / "spine.h5"
    write_uk_national_frame(frame, input_h5)
    sidecar_path, report_path, sidecar = seam._bound_checkpoint(tmp_path, frame)
    sidecar.update(geography_first_sidecar_fields("frs_spine"))
    sidecar["geographic_clone_count"] = geographic_clone_count(frame.table("household"))
    sidecar.update(sidecar_fields)
    sidecar_path.write_text(json.dumps(sidecar))
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text("{}\n")
    return {
        "uk_spine": input_h5,
        "uk_spine_evidence": sidecar_path,
        "uk_spine_gates": report_path,
        "uk_ledger_facts": ledger,
    }


def _config(**overrides):
    doctrine, receipt = uk_doctrine_with_overrides(epochs=5, **overrides)
    return UKNationalBuildConfig(
        calibration_year=2025,
        time_period="2023",
        source_year=2023,
        doctrine=doctrine,
        doctrine_overrides=receipt,
    )


def _registry_for_run():
    kernels = KernelRegistry()
    kernels.register(UKBoundSpineKernel())
    register_uk_calibration_kernels(kernels)
    register_uk_national_kernels(kernels, resolver_factory=None)
    return kernels


#: The latest approval across the committed exclusion registers, the graph's
#: review date (``committed_registers_review_date``): every entry in force,
#: and no read of the wall clock.
REVIEW_DATE = committed_registers_review_date()


def _run(
    tmp_path,
    monkeypatch,
    config=None,
    *,
    endpoint=None,
    registry=None,
    committed_facts_sha256="1" * 64,
):
    pytest.importorskip("tables")
    frame = seam._frame()
    registry = seam._registry() if registry is None else registry
    _patch_target_inputs(
        monkeypatch, registry, committed_facts_sha256=committed_facts_sha256
    )
    sources = _bound_inputs(tmp_path, frame)
    national = uk_national_graph(
        config or _config(),
        spine=bound_spine_graph(frame),
        spine_population="uk.full.spine_checkpoint",
        review_date=REVIEW_DATE,
    )
    graph = national.graph
    if endpoint is not None:
        compiled = compile_graph(graph)
        needed, pending = {endpoint}, [endpoint]
        while pending:
            for parent in compiled.predecessors[pending.pop()]:
                if parent not in needed:
                    needed.add(parent)
                    pending.append(parent)
        from dataclasses import replace

        graph = replace(
            graph, nodes=tuple(node for node in graph.nodes if node.id in needed)
        )
    store = ContentStore(tmp_path / "store")
    manifest = run_graph(
        compile_graph(graph),
        sources=sources,
        store=store,
        kernels=_registry_for_run(),
    )
    return national, manifest, store, frame, registry


def _payload(manifest, store, node, artifact):
    return store.load_bytes(manifest.nodes[node].opaque_artifacts[artifact])


def test_national_graph_composes_the_bound_checkpoint_line():
    frame = seam._frame()
    national = uk_national_graph(
        _config(),
        spine=bound_spine_graph(frame),
        spine_population="uk.full.spine_checkpoint",
        review_date=REVIEW_DATE,
    )
    compiled = compile_graph(national.graph)
    assert list(compiled.order) == [
        "uk.full.spine_checkpoint",
        NATIONAL_TARGETS_NODE,
        NATIONAL_PROBLEM_NODE,
        "uk.full.dense",
        "uk.full.calibrated",
        NATIONAL_GATES_NODE,
    ]
    dense = national.graph.node("uk.full.dense")
    # The national doctrine drives the shared solve node; its admission is the
    # bound spine's provenance, not a preflight battery.
    assert dense.params == {
        "epochs": 5,
        "learning_rate": 0.02,
        "seed": 0,
        "admission": "bound_spine",
    }
    assert [item.name for item in dense.artifact_inputs] == [
        "problem",
        "spine_provenance",
    ]
    problem = national.graph.node(NATIONAL_PROBLEM_NODE)
    assert problem.params["target_weight_rule"] == "loss_family_sized"
    assert problem.params["target_loss_cap"] == 10.0
    assert problem.params["max_weight_ratio"] == 10.0
    assert {source.name for source in national.graph.sources} == {
        "uk_spine",
        "uk_spine_evidence",
        "uk_spine_gates",
        "uk_ledger_facts",
    }
    inventory = national.operation_inventory()
    assert inventory["release_role"] == "national"
    assert inventory["configuration"]["doctrine"]["epochs"] == 5
    assert inventory["configuration"]["doctrine_overrides"] == {
        "epochs": {"default": 1500, "effective": 5}
    }
    assert national.population == "uk.full.calibrated"


def test_each_version_the_national_build_keeps_is_a_version_of_its_phase():
    """The national build's input and gates phases keep versions they run.

    ``run_graph`` refuses any other name, but only when that phase starts. The
    input phase keeps the bound checkpoint, and the gates phase the calibrated
    population the H5 is written from.
    """
    from microcosm.build.uk_runtime.full_build_cli import _through

    national = uk_national_graph(
        _config(),
        spine=bound_spine_graph(seam._frame()),
        spine_population="uk.full.spine_checkpoint",
        review_date=REVIEW_DATE,
    )
    for endpoint, kept in (
        ("uk.full.spine_checkpoint", "uk.full.spine_checkpoint"),
        (NATIONAL_GATES_NODE, national.population),
    ):
        compiled = compile_graph(_through(national.graph, endpoint))
        assert kept in set(compiled.versions.values())


def test_national_graph_refuses_a_population_without_bound_provenance():
    frame = seam._frame()
    spine = bound_spine_graph(frame)
    from dataclasses import replace

    unbound = replace(
        spine,
        nodes=tuple(replace(node, artifact_outputs=()) for node in spine.nodes),
    )
    with pytest.raises(ValueError, match="bound spine checkpoint population"):
        uk_national_graph(
            _config(),
            spine=unbound,
            spine_population="uk.full.spine_checkpoint",
            review_date=REVIEW_DATE,
        )


def test_national_problem_binds_the_seam_doctrine(tmp_path, monkeypatch):
    national, manifest, store, frame, registry = _run(
        tmp_path, monkeypatch, endpoint=NATIONAL_PROBLEM_NODE
    )
    targets = json.loads(_payload(manifest, store, NATIONAL_TARGETS_NODE, "registry"))
    assert targets["kind"] == "uk_national_target_registry"
    assert targets["calibration_year"] == 2025
    assert targets["register_completeness"]["approved_reference_count"] == 2
    assert targets["chronicle_feed_pin"] == {
        "facts_sha256": "1" * 64,
        "manifest_sha256": "2" * 64,
    }
    problem = decode_problem(
        _payload(manifest, store, NATIONAL_PROBLEM_NODE, "problem")
    )
    assert problem.entity_ids == tuple(frame.table("household")["household_id"])
    assert problem.problem.names == tuple(
        spec.to_target().row_name for spec in registry.specs
    )
    bindings = problem.bindings
    families = [spec.family for spec in registry.specs]
    assert bindings["release_role"] == "national"
    assert bindings["mass_reason"] == national_calibration_mass_reason(families)
    assert (
        bindings["target_loss_weights"]
        == uk_national_target_loss_weights(
            families,
            rule="loss_family_sized",
            contract_target_ids=[
                spec.metadata.get("contract_target_id") for spec in registry.specs
            ],
        ).tolist()
    )
    assert bindings["target_weight_rule"] == "loss_family_sized"
    assert bindings["target_loss_cap"] == 10.0
    assert bindings["max_weight_ratio"] == 10.0
    assert bindings["mass_rule"] == "free"
    # The dense node solves under free mass, the default scales and no L0
    # penalty; the doctrine the problem binds is one it honours.
    from microcosm.build.uk_runtime.graph_calibration import (
        refuse_unhonoured_solve_doctrine,
    )

    refuse_unhonoured_solve_doctrine(bindings)
    assert bindings["bound_families"] == [
        "national/dwp_universal_credit",
        "national/obr",
    ]
    assert bindings["register_sha256"] == registry.version
    assert bindings["measure_resolution"]["mode"] == "frame_only"
    assert bindings["measure_resolution"]["target_materialization"] == {
        "prepared_count": 2,
        "skipped_count": 0,
        "skipped": [],
    }
    for metadata in problem.target_metadata:
        assert metadata["materialization"] == "uk_national_measure"
        assert metadata["geography_level"] == "country"
    # The matrix is the seam's: the register materialised on the adapter and
    # compiled row for row.
    adapter = CalibrationFrameAdapter(frame)
    from microcosm.build.uk_runtime.ledger_targets import materialize_uk_ledger_targets
    from microcosm.calibrate import build_constraint_matrix

    materialize_uk_ledger_targets(
        adapter, registry, period=2025, band_edge_registry=registry
    )
    expected = build_constraint_matrix(
        adapter.prepared_frame(), registry.to_target_set(), "household"
    )
    assert np.array_equal(problem.problem.matrix.toarray(), expected.matrix.toarray())
    assert np.array_equal(problem.problem.target_vector, expected.target_vector)


def test_national_solve_is_the_seam_solve(tmp_path, monkeypatch):
    national, manifest, store, frame, registry = _run(
        tmp_path, monkeypatch, endpoint="uk.full.calibrated"
    )
    calibrated = manifest.population("uk.full.calibrated")
    weights = calibrated.weights_for("household")
    assert weights.kind is WeightKind.CALIBRATED
    # The seam solved the same register on the same frame with the same
    # doctrine: an in-process calibrate call under the national doctrine
    # reproduces the graph's weights exactly.
    doctrine = UKNationalSolveDoctrine(epochs=5)
    adapter = CalibrationFrameAdapter(frame)
    from microcosm.build.uk_runtime.ledger_targets import materialize_uk_ledger_targets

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
    assert np.array_equal(weights.values, result.weights)
    # The calibration mass record is the seam's, appended once.
    assert len(calibrated.mass_log) == len(frame.mass_log) + 1
    record = calibrated.mass_log[-1]
    assert record.reason == national_calibration_mass_reason(families)
    assert record.entity == "household"
    assert calibrated.mass_log[:-1] == frame.mass_log


def test_national_orrery_uses_shared_codec_provider(tmp_path, monkeypatch):
    from microcosm.calibrate.graph_evidence import CALIBRATION_SUMMARY_PROVIDERS
    from microcosm.graph import (
        collect_execution_evidence,
        graph_schema,
        record_run_binding,
    )

    national, manifest, store, frame, registry = _run(
        tmp_path, monkeypatch, endpoint="uk.full.calibrated"
    )
    from dataclasses import replace

    phase_graph = replace(
        national.graph,
        nodes=tuple(node for node in national.graph.nodes if node.id in manifest.nodes),
    )
    run = record_run_binding(
        compile_graph(phase_graph), manifest, attempt_id="national", phase="numerical"
    )
    evidence = collect_execution_evidence(
        graph_schema(compile_graph(national.graph)),
        runs=[run],
        store=store,
        artifact_summaries=CALIBRATION_SUMMARY_PROVIDERS,
    )
    result = next(
        summary["data"]
        for summary in evidence["summaries"]
        if summary["artifact"] == "result"
    )
    assert result["overview"]["target_count"] == len(registry.specs)
    assert result["overview"]["final_weights"]["total"] == float(
        manifest.population("uk.full.calibrated").weights_for("household").values.sum()
    )


def test_national_gates_evaluate_the_calibration_part_and_record_the_evidence(
    tmp_path, monkeypatch
):
    national, manifest, store, frame, registry = _run(tmp_path, monkeypatch)
    report = json.loads(_payload(manifest, store, NATIONAL_GATES_NODE, "gate_report"))
    assert report["kind"] == "uk_national_gate_report"
    assert report["schema_version"] == 2
    assert report["posture"] == "calibration_seam"
    assert report["part"] == "calibration"
    assert not {"policy_suffix", "scope", "scope_exclusions"} & set(report)
    assert report["report"]["phase"] == "calibration.end"
    outcomes = {row["id"]: row for row in report["report"]["outcomes"]}
    assert list(outcomes) == list(_calibration_end_ids())
    assert report["blocking"] == []
    saved = json.loads(_payload(manifest, store, NATIONAL_GATES_NODE, "check_results"))
    (part,) = saved["parts"]
    assert (part["part"], part["finished"], part["run"]["mode"]) == (
        "calibration",
        False,
        "report",
    )
    assert part["run"]["conditions"] == {
        "uk_national_role": True,
        "uk_household_base_from_file": True,
    }
    assert [row["stage"] for row in part["stages"]] == ["calibration.end"]
    assert report["artifact_permitted"] is True
    assert manifest.nodes[NATIONAL_GATES_NODE].receipt["outcome"] == "pass"
    evidence = json.loads(
        _payload(manifest, store, NATIONAL_GATES_NODE, "calibration_evidence")
    )
    calibration = evidence["calibration"]
    assert calibration["activated_reference_count"] == 2
    assert calibration["resolved_reference_count"] == 2
    assert calibration["matrix_target_count"] == 2
    assert calibration["max_weight_ratio_bound"] == 10.0
    assert calibration["weights"]["household_weight_kind"] == "calibrated"
    assert calibration["weights"]["household_weight_kind_chain"] == [
        {"stage": "staging", "kind": "design"},
        {"stage": "national_calibration", "kind": "calibrated"},
    ]
    assert calibration["weights"]["mass_log_records_before_calibration"] == 0
    assert calibration["weights"]["mass_log_records"] == 1
    assert calibration["weights"]["calibration_mass_change"]["entity"] == "household"
    assert calibration["solve"]["n_targets"] == 2
    assert calibration["solve"]["n_households"] == 4
    assert (
        calibration["parameters"]["doctrine"]["target_weight_rule"]
        == "loss_family_sized"
    )
    assert calibration["parameters"]["doctrine"]["epochs"] == 5
    assert calibration["target_materialization"]["prepared_count"] == 2
    assert "measure_resolution" not in calibration
    row_names = {spec.to_target().row_name for spec in registry.specs}
    assert {row["name"] for row in evidence["diagnostics"]} == row_names
    assert evidence["target_geography_levels"] == dict.fromkeys(row_names, "country")
    assert evidence["register"] == {
        "country": "uk",
        "version": registry.version,
        "compiled_count": 2,
        "excluded_count": 0,
        "calibrated_count": 2,
    }


def test_national_gates_judge_a_thin_row_with_its_figures(tmp_path, monkeypatch):
    """María's ruling of 2026-10-26 on the seam: each of the fixture's rows
    rests on two source households, and each keeps its figures and is judged;
    the manifest's losses are the solve's own."""

    national, manifest, store, frame, registry = _run(tmp_path, monkeypatch)
    row_names = {spec.to_target().row_name for spec in registry.specs}
    evidence = json.loads(
        _payload(manifest, store, NATIONAL_GATES_NODE, "calibration_evidence")
    )
    assert {row["name"] for row in evidence["diagnostics"]} == row_names
    for row in evidence["diagnostics"]:
        assert "model_figures_withheld" not in row
        assert np.isfinite(row["estimate"]) and np.isfinite(row["relative_error"])
    calibration = evidence["calibration"]
    assert "totals_basis" not in calibration
    assert "model_figures_withheld" not in calibration
    report = json.loads(_payload(manifest, store, NATIONAL_GATES_NODE, "gate_report"))
    outcomes = {outcome["id"]: outcome for outcome in report["report"]["outcomes"]}
    fit = outcomes["uk_target_fit"]
    assert fit["status"] == "passed"
    assert fit["details"]["targets_checked"] == 2
    assert "withheld_targets" not in fit["details"]


def test_national_gates_hold_universal_credit_to_the_calibrated_figures(
    tmp_path, monkeypatch
):
    """The calibration step's checks include Universal Credit coverage, which
    reads both Universal Credit rows from the calibration's own relative
    errors."""

    assert "uk_universal_credit_coverage" in uk_part_ids("calibration")
    national, manifest, store, frame, registry = _run(tmp_path, monkeypatch)
    report = json.loads(_payload(manifest, store, NATIONAL_GATES_NODE, "gate_report"))
    outcomes = {outcome["id"]: outcome for outcome in report["report"]["outcomes"]}
    coverage = outcomes["uk_universal_credit_coverage"]
    assert coverage["status"] == "passed", coverage["failures"]
    evidence = json.loads(
        _payload(manifest, store, NATIONAL_GATES_NODE, "calibration_evidence")
    )
    assert coverage["details"]["relative_errors"] == {
        row["name"]: row["relative_error"] for row in evidence["diagnostics"]
    }


def test_national_gates_block_a_build_without_the_universal_credit_spend_row(
    tmp_path, monkeypatch
):
    """A register without the OBR's Universal Credit spend leaves the build
    nothing to show it meets that figure: the coverage check fails and blocks
    the calibrated build, though every row it does calibrate fits."""

    national, manifest, store, frame, registry = _run(
        tmp_path,
        monkeypatch,
        endpoint=NATIONAL_GATES_NODE,
        registry=seam._registry([seam._uc_households_spec()]),
    )
    report = json.loads(_payload(manifest, store, NATIONAL_GATES_NODE, "gate_report"))
    outcomes = {outcome["id"]: outcome for outcome in report["report"]["outcomes"]}
    assert outcomes["uk_target_fit"]["status"] == "passed"
    assert report["blocking"] == ["uk_universal_credit_coverage"]
    assert report["artifact_permitted"] is False
    assert outcomes["uk_universal_credit_coverage"]["details"]["missing_targets"] == [
        "obr.universal_credit"
    ]
    assert manifest.nodes[NATIONAL_GATES_NODE].receipt["outcome"] == "fail"


def test_national_problem_refuses_an_empty_register(tmp_path, monkeypatch):
    from microcosm.calibrate import TargetRegistry

    pytest.importorskip("tables")
    frame = seam._frame()
    _patch_target_inputs(monkeypatch, TargetRegistry([], country="uk"))
    sources = _bound_inputs(tmp_path, frame)
    national = uk_national_graph(
        _config(),
        spine=bound_spine_graph(frame),
        spine_population="uk.full.spine_checkpoint",
        review_date=REVIEW_DATE,
    )
    with pytest.raises(Exception, match="selects no target"):
        run_graph(
            compile_graph(national.graph),
            sources=sources,
            store=ContentStore(tmp_path / "store"),
            kernels=_registry_for_run(),
        )


def test_dense_kernel_refuses_bound_spine_admission_without_provenance():
    from microcosm.build.uk_runtime.graph_calibration import UKDenseSolveKernel

    context = SimpleNamespace(params={"admission": "bound_spine"}, artifacts={})
    with pytest.raises(ValueError, match="bound spine's provenance"):
        UKDenseSolveKernel._admit(context)
    with pytest.raises(ValueError, match="Unknown dense calibration admission"):
        UKDenseSolveKernel._admit(
            SimpleNamespace(params={"admission": "x"}, artifacts={})
        )
    # The dense line's admission is unchanged: absent parameter, preflight required.
    with pytest.raises(ValueError, match="source preflight artifact"):
        UKDenseSolveKernel._admit(SimpleNamespace(params={}, artifacts={}))


def test_graph_national_module_has_no_seam_stage_dependency():
    import inspect

    source = inspect.getsource(graph_national)
    assert "UKNationalCalibrationStage" not in source
    assert "run_uk_calibration" not in source


def test_dense_solve_refuses_a_bound_doctrine_it_cannot_honour():
    """``mass_rule``, ``scale_rule`` and ``l0_lambda`` are recorded by the
    national problem as the doctrine the solve ran under; the dense node
    refuses any value other than the one it hard-codes (#1057 round 1)."""
    from microcosm.build.uk_runtime.graph_calibration import (
        UK_DENSE_SOLVE_FIXED_DOCTRINE,
        refuse_unhonoured_solve_doctrine,
    )

    refuse_unhonoured_solve_doctrine({})
    refuse_unhonoured_solve_doctrine(dict(UK_DENSE_SOLVE_FIXED_DOCTRINE))
    refuse_unhonoured_solve_doctrine({"l0_lambda": 0})
    for key, value in (
        ("mass_rule", "pinned"),
        ("scale_rule", "unit"),
        ("l0_lambda", 0.5),
    ):
        with pytest.raises(ValueError, match=key):
            refuse_unhonoured_solve_doctrine(
                {**UK_DENSE_SOLVE_FIXED_DOCTRINE, key: value}
            )


def test_national_gate_node_reads_its_part_from_the_posture():
    from microcosm.build.uk_runtime.rowwise_posture import UK_ROWWISE_NATIONAL_POSTURE

    national = uk_national_graph(
        _config(),
        spine=bound_spine_graph(seam._frame()),
        spine_population="uk.full.spine_checkpoint",
        review_date=REVIEW_DATE,
    )
    node = national.graph.node(NATIONAL_GATES_NODE)
    assert node.params["gate_part"] == UK_ROWWISE_NATIONAL_POSTURE.gate_part
    assert node.params["gate_part"] == "calibration"
    assert sorted(name for name in node.params if name.startswith("gate_")) == [
        "gate_manifest",
        "gate_part",
        "gate_posture",
    ]


def test_national_run_config_refuses_an_empty_register():
    from microcosm.build.uk_runtime.rowwise_posture import UK_ROWWISE_NATIONAL_POSTURE

    with pytest.raises(ValueError, match="compiled national register"):
        graph_national.national_run_config(
            posture=UK_ROWWISE_NATIONAL_POSTURE,
            config=_config(),
            registry_document={"national_registry": {}},
            driver_parameters={},
        )


def test_the_national_problem_is_the_first_national_node_to_read_the_frame():
    """The early refusal sits in the first node of the national line that is
    given the bound frame's slices: the targets read only their sources, so it
    is the problem (microcosm#931)."""

    national = uk_national_graph(
        _config(),
        spine=bound_spine_graph(seam._frame()),
        spine_population="uk.full.spine_checkpoint",
        review_date=REVIEW_DATE,
    )
    compiled = compile_graph(national.graph)
    readers = [node for node in compiled.order if national.graph.node(node).inputs]
    assert readers[0] == NATIONAL_PROBLEM_NODE
    assert not national.graph.node(NATIONAL_TARGETS_NODE).inputs


def test_the_national_problem_reads_no_build_sidecar():
    """The household base's admission is decided before the graph, in stage
    ``calibration.household_base``, so the national problem reads no build
    sidecar of its own (2.1 · 1)."""

    national = uk_national_graph(
        _config(),
        spine=bound_spine_graph(seam._frame()),
        spine_population="uk.full.spine_checkpoint",
        review_date=REVIEW_DATE,
    )
    assert national.graph.node(NATIONAL_PROBLEM_NODE).sources == ()
    assert not hasattr(graph_national, "require_national_bound_spine")


def test_the_national_problem_builds_on_a_one_clone_geography_first_spine(
    tmp_path, monkeypatch
):
    """A geography-first spine of one clone, which carries the geographic
    clone index as every clone-first spine does, is encoded on its households
    (microcosm#931). What its
    export and degenerate gate do with the clone indices is the national
    frame's and battery's to test."""

    pytest.importorskip("tables")
    frame = clone_first_frame(seam._frame(), 1)
    assert "household_clone_index" in frame.table("household").columns
    _patch_target_inputs(monkeypatch, seam._registry())
    sources = _bound_inputs(tmp_path, frame)
    assert (
        json.loads(sources["uk_spine_evidence"].read_text())["geographic_clone_count"]
        == 1
    )
    national = uk_national_graph(
        _config(),
        spine=bound_spine_graph(frame),
        spine_population="uk.full.spine_checkpoint",
        review_date=REVIEW_DATE,
    )
    compiled = compile_graph(national.graph)
    needed, pending = {NATIONAL_PROBLEM_NODE}, [NATIONAL_PROBLEM_NODE]
    while pending:
        for parent in compiled.predecessors[pending.pop()]:
            if parent not in needed:
                needed.add(parent)
                pending.append(parent)
    from dataclasses import replace

    store = ContentStore(tmp_path / "store")
    manifest = run_graph(
        compile_graph(
            replace(
                national.graph,
                nodes=tuple(node for node in national.graph.nodes if node.id in needed),
            )
        ),
        sources=sources,
        store=store,
        kernels=_registry_for_run(),
    )
    problem = decode_problem(
        _payload(manifest, store, NATIONAL_PROBLEM_NODE, "problem")
    )
    assert problem.entity_ids == tuple(frame.table("household")["household_id"])


def _calibration_end_ids() -> tuple[str, ...]:
    """The entries of stage ``calibration.end``, in file order."""
    from microcosm.build.country_spec import load_country_spec

    return tuple(
        entry.id
        for entry in load_country_spec("uk").gates.gates
        if entry.phase == "calibration.end"
    )


def _household_base_stage(tmp_path):
    """The ``calibration.household_base`` stage as a national build's
    preparation saves it, every entry passed."""
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import EvidenceContext, part_manifest
    from microcosm.build.uk_runtime.calibration_run import run_household_base_stage
    from test_support.microcosm_build.uk_household_base import passing_registry

    manifest = part_manifest(load_country_spec("uk").gates, "calibration")
    return run_household_base_stage(
        EvidenceContext(),
        release_id="uk-national-replay-test",
        results_path=tmp_path / "household_base" / "calibration.check_results.json",
        save_path=tmp_path / "household_base" / "calibration.household_base.json",
        release_candidate=False,
        reduced_build=None,
        conditions={"uk_national_role": True, "uk_household_base_from_file": True},
        registry=passing_registry(manifest),
    )


def _replay(tmp_path, document, household_base):
    return graph_national.replay_uk_national_gate_battery(
        document,
        report_path=tmp_path / "terminal_gates.json",
        release_id="uk-national-replay-test",
        diagnostics_sha256="a" * 64,
        household_base=household_base,
    )


def test_the_replay_records_both_calibration_stages(tmp_path, monkeypatch):
    """The national replay records the saved household-base stage before the
    node's ``calibration.end``: ``terminal_gates.json`` names both stages,
    holds one outcome per entry of the calibration part, and states the run's
    condition."""

    national, manifest, store, frame, registry = _run(tmp_path, monkeypatch)
    document = json.loads(_payload(manifest, store, NATIONAL_GATES_NODE, "gate_report"))
    payload = _replay(tmp_path, document, _household_base_stage(tmp_path))
    written = json.loads((tmp_path / "terminal_gates.json").read_text())
    for report in (payload, written):
        assert report["phases"] == ["calibration.household_base", "calibration.end"]
        assert set(report["gates"]) == set(uk_part_ids("calibration"))
        assert report["conditions"] == {
            "uk_national_role": True,
            "uk_household_base_from_file": True,
        }
        assert report["blocked_at_phase"] is None
        assert report["posture"] == "calibration_seam"


def test_the_replay_refuses_a_run_without_the_household_base_stage(
    tmp_path, monkeypatch
):
    """The replay records the household-base stage first, so it refuses to
    run without it, or with a stage of another name."""

    national, manifest, store, frame, registry = _run(
        tmp_path, monkeypatch, endpoint=NATIONAL_GATES_NODE
    )
    document = json.loads(_payload(manifest, store, NATIONAL_GATES_NODE, "gate_report"))
    with pytest.raises(ValueError, match="calibration.household_base"):
        _replay(tmp_path, document, None)
    from dataclasses import replace

    other = replace(_household_base_stage(tmp_path), stage="calibration.end")
    with pytest.raises(ValueError, match="calibration.household_base"):
        _replay(tmp_path, document, other)
    assert not (tmp_path / "terminal_gates.json").exists()


def test_a_blocked_national_replay_records_its_block_and_no_finalized_fields(
    tmp_path, monkeypatch
):
    """A node report whose ``calibration.end`` blocks is recorded with its
    block, and the replay returns without raising: ``terminal_gates.json``
    names the stage in ``blocked_at_phase`` and, as today, has neither of
    the fields a finished report gets (``posture``,
    ``aggregate_admin_measurement``). The build stops when it finishes the
    calibration part."""

    national, manifest, store, frame, registry = _run(
        tmp_path,
        monkeypatch,
        endpoint=NATIONAL_GATES_NODE,
        registry=seam._registry([seam._uc_households_spec()]),
    )
    document = json.loads(_payload(manifest, store, NATIONAL_GATES_NODE, "gate_report"))
    payload = _replay(tmp_path, document, _household_base_stage(tmp_path))
    written = json.loads((tmp_path / "terminal_gates.json").read_text())
    for report in (payload, written):
        assert report["blocked_at_phase"] == "calibration.end"
        assert report["gates"]["uk_universal_credit_coverage"]["status"] == "failed"
        assert "posture" not in report
        assert "aggregate_admin_measurement" not in report


def _finish(tmp_path, manifest, store, *, allow_unpinned_feed=False):
    """Finish the national build's checks as its driver does after the
    graph: the replay, the ``national_feed`` part, whose ``national_feed.pin``
    runs on the feed and pin the targets node recorded, then the calibration
    part, carrying the saved household-base stage and the check node's
    ``calibration.end``."""
    household_base = _household_base_stage(tmp_path)
    return graph_national.finish_uk_national_checks(
        manifest,
        store,
        household_base=household_base,
        household_base_save_path=(
            tmp_path / "household_base" / "calibration.household_base.json"
        ),
        report_path=tmp_path / "build" / "terminal_gates.json",
        results_path=tmp_path / "build" / _CALIBRATION_PART_FILE,
        feed_results_path=tmp_path / "build" / _FEED_PART_FILE,
        allow_unpinned_feed=allow_unpinned_feed,
        release_id="uk-national-replay-test",
        diagnostics_sha256="a" * 64,
    )


_CALIBRATION_PART_FILE = "microcosm_uk_2024_25.calibration.check_results.json"
_FEED_PART_FILE = "microcosm_uk_2024_25.national_feed.check_results.json"


def _feed_part(tmp_path) -> dict:
    """The ``national_feed`` part file the national build wrote, validated."""
    from microcosm.diagnostics.check_results import CheckResultsV1

    document = json.loads((tmp_path / "build" / _FEED_PART_FILE).read_text())
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    assert (part["part"], part["finished"], part["stopped_at"]) == (
        "national_feed",
        True,
        None,
    )
    assert part["run"]["mode"] == "enforce"
    assert [(row["stage"], row["status"]) for row in part["stages"]] == [
        ("national_feed.pin", "passed")
    ]
    return part


def test_uk_national_build_writes_its_part(tmp_path, monkeypatch):
    """The national build writes its ``calibration`` part, finished, with
    the household-base stage its preparation saved and the stage its check
    node saved, both passed, and ``terminal_gates.json`` as today with both
    stages. It also writes its ``national_feed`` part, whose one stage runs
    after the graph on the committed feed the targets node recorded: passed,
    nothing waived. The targets node runs no check, as before the part
    existed, so its output is the register alone and its key holds none of
    the check runner, which the national problem and solve key on."""
    from microcosm.diagnostics.check_results import CheckResultsV1

    national, manifest, store, frame, registry = _run(tmp_path, monkeypatch)
    payload = _finish(tmp_path, manifest, store)
    document = json.loads((tmp_path / "build" / _CALIBRATION_PART_FILE).read_text())
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    assert (part["part"], part["finished"], part["stopped_at"]) == (
        "calibration",
        True,
        None,
    )
    assert part["run"]["mode"] == "enforce"
    assert part["run"]["conditions"] == {
        "uk_national_role": True,
        "uk_household_base_from_file": True,
    }
    assert [(row["stage"], row["status"]) for row in part["stages"]] == [
        ("calibration.household_base", "passed"),
        ("calibration.end", "passed"),
    ]
    assert payload["phases"] == ["calibration.household_base", "calibration.end"]
    assert payload["posture"] == "calibration_seam"
    assert set(
        manifest.nodes[graph_national.NATIONAL_TARGETS_NODE].opaque_artifacts
    ) == {"registry"}
    feed = _feed_part(tmp_path)
    assert feed["run"]["waivers"] == {}
    (row,) = feed["stages"][0]["outcomes"]
    assert (row["entry"], row["status"], row["waived"]) == (
        "uk_national_ledger_feed_pin",
        "passed",
        False,
    )


def test_an_unpinned_feed_the_option_admits_is_waived_in_its_own_part(
    tmp_path, monkeypatch
):
    """A national build given ``--allow-unpinned-feed`` on a feed that is not
    the committed one goes on as before: after the graph, stage
    ``national_feed.pin`` records the mismatch between the feed and the pin
    the targets node recorded, and the finished ``national_feed``
    part holds the entry failed, waived by the option and not blocking, its
    stage passed. The calibration part and ``terminal_gates.json`` are as on
    the committed feed."""
    from dataclasses import replace

    national, manifest, store, frame, registry = _run(
        tmp_path,
        monkeypatch,
        config=replace(_config(), allow_unpinned_feed=True),
        committed_facts_sha256="9" * 64,
    )
    payload = _finish(tmp_path, manifest, store, allow_unpinned_feed=True)
    feed = _feed_part(tmp_path)
    assert feed["run"]["waivers"] == {
        "uk_national_ledger_feed_pin": ["--allow-unpinned-feed"]
    }
    (row,) = feed["stages"][0]["outcomes"]
    assert (row["entry"], row["status"], row["waived"], row["blocking"]) == (
        "uk_national_ledger_feed_pin",
        "failed",
        True,
        False,
    )
    assert row["failures"] == [f"facts: loaded {'1' * 64}, committed {'9' * 64}"]
    (part,) = json.loads((tmp_path / "build" / _CALIBRATION_PART_FILE).read_text())[
        "parts"
    ]
    assert part["run"]["waivers"] == {}
    assert [(row["stage"], row["status"]) for row in part["stages"]] == [
        ("calibration.household_base", "passed"),
        ("calibration.end", "passed"),
    ]
    assert payload["phases"] == ["calibration.household_base", "calibration.end"]
    assert "uk_national_ledger_feed_pin" not in payload["gates"]


def test_uk_national_build_blocks_through_finish(tmp_path, monkeypatch):
    """A national build whose ``calibration.end`` blocks stops when it
    finishes its calibration part, with the part file stopped there, and
    ``terminal_gates.json`` written blocked as today, the passed
    household-base stage before it. The ``national_feed`` part, finished
    first, is written passed."""
    from microcosm.build.check_run import StageBlockedError

    national, manifest, store, frame, registry = _run(
        tmp_path,
        monkeypatch,
        endpoint=NATIONAL_GATES_NODE,
        registry=seam._registry([seam._uc_households_spec()]),
    )
    with pytest.raises(StageBlockedError) as stopped:
        _finish(tmp_path, manifest, store)
    assert stopped.value.stopped_at == "calibration.end"
    assert "uk_universal_credit_coverage" in stopped.value.blocking_gate_ids
    (part,) = json.loads((tmp_path / "build" / _CALIBRATION_PART_FILE).read_text())[
        "parts"
    ]
    assert part["stopped_at"] == "calibration.end"
    assert [(row["stage"], row["status"]) for row in part["stages"]] == [
        ("calibration.household_base", "passed"),
        ("calibration.end", "failed"),
    ]
    written = json.loads((tmp_path / "build" / "terminal_gates.json").read_text())
    assert written["blocked_at_phase"] == "calibration.end"
    assert written["phases"] == ["calibration.household_base", "calibration.end"]
    assert "posture" not in written
    _feed_part(tmp_path)
