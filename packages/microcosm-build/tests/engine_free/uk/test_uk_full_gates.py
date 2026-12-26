"""Scope and population identity checks for the complete UK gate context."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime import full_gates as runtime
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.calibrate import TargetRegistry, TargetSpec
from microcosm.calibrate.artifacts import OrderedProblem, OrderedSolution
from microcosm.calibrate.matrix import CalibrationProblem
from microcosm.calibrate.solve import CalibrationResult
from microcosm.frame import WeightKind, Weights


def _selection(levels=None):
    rows = [{"name": "national", "period": 2024, "geography_level": "country"}]
    if levels is None:
        rows.append(
            {"name": "local", "period": 2024, "geography_level": "constituency"}
        )
    return {
        "schema": "microcosm.calibrate.target-selection.v1",
        "selector": {"geography_levels": levels, "explicit": levels is not None},
        "included": rows,
        "excluded": [],
    }


_LOCAL_FIT_IDS = {
    "uk_local_target_fit",
    "uk_local_per_family_fit",
    "uk_local_area_support",
}
_NO_LOCAL_TARGETS = (
    "No local targets were selected; local fit and per-area fit-support claims "
    "are inapplicable."
)


def test_default_full_gate_scope_owns_every_gate_the_build_runs():
    """Every entry but those of the stages run outside the build's graph:
    the household base's checks, which run before it, the national build's
    feed pin, which runs after it (2.1 · 4), the certifier's own (2.1 · 1),
    the local_release part's, which the candidate preflight runs on the
    finished build, and the promotion stages', decided when a build is
    promoted (2.1 · 5)."""
    declared = load_country_spec("uk").gates
    assert set(declared.promotion_phases) == {
        "national_promotion.provenance",
        "national_promotion.current_build",
        "local_promotion.provenance",
        "local_promotion.current_build",
    }
    outside = {
        "calibration.household_base",
        "national_feed.pin",
        "national_release.final",
        "local_release.final",
    } | set(declared.promotion_phases)
    manifest = runtime.uk_full_gate_manifest()
    assert {gate.id for gate in manifest.gates} == {
        gate.id for gate in declared.gates if gate.phase not in outside
    }
    assert manifest.phases == tuple(
        stage for stage in declared.phases if stage not in outside
    )
    assert runtime.uk_full_gate_scope_receipt()["scope_exclusions"] == {}
    assert runtime.uk_full_gate_conditions() == {"uk_local_targets_selected": True}


def test_country_filter_retains_integrity_and_registry_checks_without_local_fit_claims():
    selected = _selection(["country"])
    receipt = runtime.uk_full_gate_scope_receipt(selected)
    manifest = runtime.uk_full_gate_manifest(selected)
    assert receipt["local_fit_claim"] is False
    assert set(receipt["scope_exclusions"]) == _LOCAL_FIT_IDS
    # Every build evaluates the same manifest; the selection decides only
    # whether the local fit entries apply.
    assert manifest == runtime.uk_full_gate_manifest()
    assert runtime.uk_full_gate_conditions(selected) == {
        "uk_local_targets_selected": False
    }
    assert {
        "uk_local_geography_ladder_post_calibration",
        "uk_weight_ess",
        "uk_release_family_build_stages",
        "uk_ledger_compile_parity_local_incumbent_2025",
        "uk_target_surface_local_default_2025",
    } | _LOCAL_FIT_IDS <= {gate.id for gate in manifest.gates}


def test_without_local_targets_the_local_fit_entries_are_not_applicable():
    """The three local fit entries record not_applicable with the reason the
    build gave when it dropped them, and are never evaluated."""
    from microcosm.build.check_registry import check_bindings
    from microcosm.build.gate_battery import EvidenceContext, GateStatus, evaluate_phase

    selected = _selection(["country"])
    report = evaluate_phase(
        runtime.uk_full_gate_manifest(selected),
        "local.end",
        EvidenceContext(),
        registry=check_bindings("uk"),
        conditions=runtime.uk_full_gate_conditions(selected),
    )
    fit = {
        outcome.entry.id: outcome
        for outcome in report.outcomes
        if outcome.entry.id in _LOCAL_FIT_IDS
    }
    assert set(fit) == _LOCAL_FIT_IDS
    for outcome in fit.values():
        assert outcome.status is GateStatus.NOT_APPLICABLE
        assert outcome.reason == _NO_LOCAL_TARGETS


def test_unfiltered_build_cannot_silently_become_national_only():
    selection = _selection(["country"])
    selection["selector"]["geography_levels"] = None
    with pytest.raises(ValueError, match="unfiltered UK full build"):
        runtime.uk_full_gate_manifest(selection)


@pytest.fixture
def evidence(monkeypatch):
    specs = [
        TargetSpec(
            name="national",
            entity="household",
            value=0.5,
            measure="income",
            period=2024,
            source="test",
            family="income",
        ),
        TargetSpec(
            name="local",
            entity="household",
            value=2.0,
            measure="income",
            period=2024,
            source="test",
            family="population",
        ),
    ]
    targets = tuple(spec.to_target() for spec in specs)
    weights = Weights(np.ones(2), WeightKind.CALIBRATED)
    problem = CalibrationProblem(
        sparse.csr_array([[0.1, 0.2], [1.0, 1.0]]),
        np.array([0.5, 2.0]),
        tuple(target.row_name for target in targets),
        Weights(np.ones(2), WeightKind.IMPORTANCE),
        "household",
        targets,
    )
    metadata = (
        {
            "geography_level": "country",
            "geography_id": "UK",
            "family": "income",
            "materialization": "uk_national_measure",
        },
        {
            "geography_level": "constituency",
            "geography_id": "E14000001",
            "family": "population",
            "materialization": "uk_local_surface",
            # A local row names its contract target (Vahid's third review of
            # #1383, item 33); this one ties to no family.
            "contract_target_id": "fixture.population",
        },
    )
    ordered = OrderedProblem(
        problem, (1, 2), metadata, {"target_selection": _selection()}, "a" * 64
    )
    solution = OrderedSolution(np.ones(2), (1, 2), "a" * 64, {}, "b" * 64)
    # A real national frame: the context reads it through the release export
    # boundary, which renumbers identifiers (microcosm#1194).
    ids = np.asarray([1, 2], dtype="int64")
    frame = uk_national_frame(
        person=pd.DataFrame(
            {"person_id": ids, "person_benunit_id": ids, "person_household_id": ids}
        ),
        benunit=pd.DataFrame({"benunit_id": ids}),
        household=pd.DataFrame(
            {
                "household_id": ids,
                "source_household_id": ids,
                "income": [1.0, 1.0],
                "region": ["SOUTH_EAST", "SOUTH_EAST"],
            }
        ),
        time_period="2024",
        weight_kind=weights.kind,
        household_weights=weights.values,
    )
    monkeypatch.setattr(
        runtime,
        "uk_aggregate_admin_totals",
        lambda frame, manifest: ({"admin": 2.0}, [{"measured": 2.0}]),
    )
    monkeypatch.setattr(
        runtime,
        "uk_cgt_projection_artifact",
        lambda frame, manifest: {"stub_projection": True},
    )
    return (
        frame,
        ordered,
        solution,
        {
            "reference_registry": TargetRegistry([specs[0]], country="uk"),
            "coverage_engine": object(),
        },
    )


def _context(evidence, **overrides):
    frame, ordered, solution, supporting = evidence
    return runtime.build_full_gate_context(
        frame,
        ordered_problem=ordered,
        solution=overrides.get("solution", solution),
        selection_receipt=_selection(),
        stage_evidence={"frs_spine": {}},
        supporting_evidence=supporting,
    )


def test_gate_diagnostics_use_bound_matrix_and_row_identity(evidence):
    context = _context(evidence)
    assert context.artifacts["parity_evidence"].target_relative_errors == pytest.approx(
        {"national@2024": -0.4}
    )

    assert context.artifacts["parity_evidence"].reference_targets == {"national@2024"}
    assert context.artifacts["local_target_diagnostics"][0]["area_code"] == "E14000001"
    assert context.artifacts["local_target_diagnostics"][0]["relative_error"] == 0.0
    assert context.artifacts["national_calibration"]["matrix_target_count"] == 2
    assert context.artifacts["rules_engine"] is context.artifacts["coverage_engine"]


def test_gate_context_carries_every_rows_figures(evidence):
    """María's ruling of 2026-10-26 dropped the withholding: each row rests on
    two source households here, and the gates get its figures all the same."""

    context = _context(evidence)
    assert "model_figures_withheld" not in context.artifacts
    assert not hasattr(context.artifacts["parity_evidence"], "withheld_targets")
    rows = context.artifacts["target_diagnostics"]
    assert len(rows) == 2
    for row in rows:
        assert "model_figures_withheld" not in row
        assert np.isfinite(row["estimate"]) and np.isfinite(row["relative_error"])


def test_gate_context_subtracts_the_support_floor_drops(evidence):
    """A national row the support floor dropped (microcosm#1095 U3) was
    selected but never solved: the reference side and the activated count
    lose it, as the problem's bound measure exclusions record."""

    frame, ordered, solution, supporting = evidence
    selection = _selection()
    selection["included"].append(
        {"name": "thin", "period": 2024, "geography_level": "country"}
    )
    thin = TargetSpec(
        name="thin",
        entity="household",
        value=0.1,
        measure="income",
        period=2024,
        source="test",
        family="income",
    )
    ordered = replace(
        ordered,
        bindings={
            "target_selection": selection,
            "measure_exclusions": {"thin": {"kind": "support_floor"}},
        },
    )
    context = runtime.build_full_gate_context(
        frame,
        ordered_problem=ordered,
        solution=solution,
        selection_receipt=selection,
        stage_evidence={"frs_spine": {}},
        supporting_evidence={
            **supporting,
            "reference_registry": TargetRegistry(
                [*supporting["reference_registry"].specs, thin], country="uk"
            ),
        },
    )
    assert context.artifacts["parity_evidence"].reference_targets == {"national@2024"}
    coverage = context.artifacts["national_calibration"]
    assert coverage["activated_reference_count"] == 2
    assert coverage["resolved_reference_count"] == 2


def _completed_result(evidence):
    frame, ordered, solution, _ = evidence
    problem = ordered.problem
    return CalibrationResult(
        frame=frame,
        weight_entity="household",
        weights=solution.weights,
        initial_weights=problem.initial_weights.values,
        diagnostics=runtime._build_diagnostics(
            problem, frame, problem.initial_weights.values, solution.weights
        ),
        loss_trajectory=np.array([0.2]),
        skipped=(),
        problem=problem,
        l0_lambda=0.0,
        n_nonzero=2,
        closing_loss=0.2,
        target_loss_weights=np.ones(2),
        target_loss_scales=np.ones(2),
        target_loss_cap=10.0,
    )


def test_gate_context_reuses_authenticated_final_diagnostics(evidence, monkeypatch):
    evidence[3]["calibration_result"] = _completed_result(evidence)
    monkeypatch.setattr(
        runtime,
        "_build_diagnostics",
        lambda *args: pytest.fail("diagnostics computed twice"),
    )
    assert _context(evidence).artifacts["parity_evidence"].target_relative_errors[
        "national@2024"
    ] == pytest.approx(-0.4)


@pytest.mark.parametrize("mutation", ["weights", "problem", "diagnostic_axis"])
def test_gate_context_rejects_foreign_completed_result(evidence, mutation):
    result = _completed_result(evidence)
    if mutation == "weights":
        result = replace(result, weights=np.array([1.5, 0.5]))
    elif mutation == "problem":
        result = replace(
            result, problem=replace(result.problem, matrix=2 * result.problem.matrix)
        )
    else:
        result = replace(result, diagnostics=result.diagnostics[::-1])
    evidence[3]["calibration_result"] = result
    with pytest.raises(ValueError, match="calibration_result"):
        _context(evidence)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"problem_sha256": "c" * 64}, "different ordered problem"),
        ({"entity_ids": (2, 1)}, "different household axes"),
        ({"weights": np.array([2.0, 1.0])}, "bound solution weights"),
    ],
)
def test_gate_context_rejects_wrong_solution_identity(evidence, change, match):
    with pytest.raises(ValueError, match=match):
        _context(evidence, solution=replace(evidence[2], **change))


def test_gate_context_rejects_selection_binding_drift(evidence):
    frame, ordered, solution, supporting = evidence
    ordered = replace(ordered, bindings={"target_selection_sha256": "c" * 64})
    with pytest.raises(ValueError, match="target-selection digest"):
        _context((frame, ordered, solution, supporting))


def _phase_failure(gate_id, *, absent=False):
    """The outcomes of one stage in which ``gate_id`` failed, or had no
    evidence, as a stage run returns them."""
    from microcosm.build.gate_battery import GateOutcome, GateStatus
    from microcosm.build.gates import GateResult

    entry = next(g for g in load_country_spec("uk").gates.gates if g.id == gate_id)
    return (
        GateOutcome(
            entry=entry,
            status=GateStatus.EVIDENCE_ABSENT if absent else GateStatus.FAILED,
            result=None
            if absent
            else GateResult(name=entry.gate, passed=False, failures=("test failure",)),
            reason="missing evidence" if absent else None,
        ),
    )


def test_classification_takes_outcomes_never_unbound_json():
    """A stage's outcomes as they arrive, never a JSON row naming one."""
    row = {"entry": "uk_local_target_fit", "status": "failed"}
    with pytest.raises(TypeError, match="GateOutcome"):
        runtime.classify_full_gate_outcomes(
            [row], sample_fraction=1.0, release_candidate=True
        )


def test_existing_local_statistical_failure_can_export_but_blocks_full_release():
    report = _phase_failure("uk_local_target_fit")
    full = runtime.classify_full_gate_outcomes(
        report, sample_fraction=1.0, release_candidate=True
    )
    assert full["artifact_permitted"] is True
    assert full["exportable_blocking"] == ["uk_local_target_fit"]
    assert full["release_blocking_gates_passed"] is False
    rung = runtime.classify_full_gate_outcomes(
        report, sample_fraction=0.1, release_candidate=False
    )
    assert rung["enforced_blocking"] == []
    assert rung["unenforced_release_failures"] == ["uk_local_target_fit"]


@pytest.mark.parametrize(
    "gate_id",
    [
        "uk_local_geography_ladder_post_calibration",
        "uk_nonnegative_columns",
        "uk_input_mass_parity",
        "uk_target_fit",
        "uk_universal_credit_coverage",
        "uk_calibration_reference_coverage",
    ],
)
def test_geography_and_migrated_national_gates_keep_artifact_enforcement(gate_id):
    for fraction in (0.1, 1.0):
        result = runtime.classify_full_gate_outcomes(
            _phase_failure(gate_id), sample_fraction=fraction, release_candidate=False
        )
        assert result["artifact_permitted"] is False
        assert result["structural_failures"] == [gate_id]


def test_the_local_structural_stop_is_the_ladder_gate_alone():
    """The local battery's BRMA domain recheck retired with the dense line's
    own BRMA rewrite; the spine's transferred gate checks the column
    (microcosm#931). The ladder gate is the one local check whose failure
    stops the export; the other five's failures are exported at full scale
    and recorded without enforcement below it."""
    from test_support.microcosm_build.uk_check_parts import uk_part_ids

    assert "uk_local_brma_enum_domain" not in uk_part_ids("local")
    stops = [
        gate_id
        for gate_id in uk_part_ids("local")
        if runtime.classify_full_gate_outcomes(
            _phase_failure(gate_id), sample_fraction=0.1, release_candidate=False
        )["structural_failures"]
    ]
    assert stops == ["uk_local_geography_ladder_post_calibration"]


def test_missing_evidence_uses_declared_development_policy():
    ordinary = _phase_failure("uk_input_mass_parity", absent=True)
    assert (
        runtime.classify_full_gate_outcomes(
            ordinary, sample_fraction=1.0, release_candidate=False
        )["artifact_permitted"]
        is True
    )
    assert (
        runtime.classify_full_gate_outcomes(
            ordinary, sample_fraction=1.0, release_candidate=True
        )["artifact_permitted"]
        is False
    )
    strict = _phase_failure("uk_weights_audit", absent=True)
    assert (
        runtime.classify_full_gate_outcomes(
            strict, sample_fraction=1.0, release_candidate=False
        )["artifact_permitted"]
        is False
    )


def test_gate_context_hands_the_spine_build_state_to_the_coverage_gate(evidence):
    """The checkpoint's build state is the battery's ``spine_frame``: the
    input-coverage gate reads the stages' importance weights from it, never
    from the calibrated release frame; the raw key does not leak through."""
    frame, ordered, solution, supporting = evidence
    state = SimpleNamespace(
        household_weight_kind="importance", time_period="2024", mass_log=()
    )
    context = runtime.build_full_gate_context(
        frame,
        ordered_problem=ordered,
        solution=solution,
        selection_receipt=_selection(),
        stage_evidence={"frs_spine": {}},
        supporting_evidence={**supporting, "spine_build_state": state},
    )
    assert context.artifacts["spine_frame"] is state
    assert "spine_build_state" not in context.artifacts
    # without a published build state the certifier's own spine frame (if any) stands
    plain = _context(evidence)
    assert "spine_frame" not in plain.artifacts


def test_gate_context_computes_the_cgt_projection_for_the_entrants_fence(evidence):
    from microcosm.build.uk_runtime.cgt_projection import UK_CGT_PROJECTION_ARTIFACT_KEY

    context = _context(evidence)
    assert context.artifacts[UK_CGT_PROJECTION_ARTIFACT_KEY] == {
        "stub_projection": True
    }
    # a projection the caller already supplies is kept as given
    frame, ordered, solution, supporting = evidence
    supplied = runtime.build_full_gate_context(
        frame,
        ordered_problem=ordered,
        solution=solution,
        selection_receipt=_selection(),
        stage_evidence={"frs_spine": {}},
        supporting_evidence={**supporting, UK_CGT_PROJECTION_ARTIFACT_KEY: "given"},
    )
    assert supplied.artifacts[UK_CGT_PROJECTION_ARTIFACT_KEY] == "given"
