"""The country-agnostic gate battery: taxonomy, write-then-block, attestation.

The battery's contract (microcosm#611): every declared gate resolves to
exactly one of five statuses, the full report is on disk before any blocking
decision, an upstream block leaves downstream entries ``unreached`` (never
``not_applicable``), and the attestation is valid over failed reports too.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from microcosm.build import FitWeightRecord, GateResult, load_country_spec
from microcosm.build.check_registry import check_bindings
from microcosm.build.country_spec import GateSelectionSpec, GatesManifest
from microcosm.build.gate_battery import (
    BlockingMode,
    EvaluatorBinding,
    EvidenceContext,
    FunctionBinding,
    GateBatteryBlockedError,
    GateBatteryRun,
    GateOutcome,
    GatePhaseReport,
    GateStatus,
    ReducedBuild,
    _gates_binding_payload,
    _gates_manifest_payload,
    assemble_phase_report,
    blocking_outcomes,
    evaluate_entries,
    evaluate_phase,
    gate_phase_report_from_payload,
    gate_phase_report_payload,
    part_manifest,
    reduced_build_record,
    validate_gate_parameters,
)
from microcosm.build.trace import compute_composition_fingerprint
from test_support.microcosm_build.xx_check_bindings import xx_check_bindings

#: The runner's bindings for the made-up country ``xx``.
_XX_BINDINGS = xx_check_bindings()


def _manifest(gates: list[dict], phases: list[str] | None = None) -> GatesManifest:
    """A check file of country ``xx`` declaring ``gates`` at ``phases``."""
    return GatesManifest.from_mapping(
        {
            "version": 1,
            "country": "xx",
            "policy": "test battery",
            "stages": [
                {"name": stage} for stage in phases or ["build.preflight", "build.end"]
            ],
            "checks": gates,
        }
    )


def _entry(id_: str, **overrides) -> dict:
    """One check-file entry; ``gate`` and ``phase`` name its check and stage."""
    entry = {
        "id": id_,
        "gate": "exported_nonzero",
        "phase": "build.end",
        "criticality": "release_blocking",
    }
    entry.update(overrides)
    entry["check"] = entry.pop("gate")
    entry["stage"] = entry.pop("phase")
    return entry


def _binding(gate_name: str, *, passes: bool = True, raises: Exception | None = None):
    def gate(**kwargs) -> GateResult:
        if raises is not None:
            raise raises
        if passes:
            return GateResult(name=gate_name, passed=True)
        return GateResult(
            name=gate_name, passed=False, failures=(f"{gate_name} failed",)
        )

    return FunctionBinding(name=gate_name, gate=gate)


class TestOutcomeTaxonomy:
    def test_every_status_is_reachable_in_one_report(self, tmp_path):
        manifest = _manifest(
            [
                _entry("pf_pass", gate="support", phase="build.preflight"),
                _entry("t_pass", gate="exported_nonzero"),
                _entry("t_fail", gate="nonconstant_columns"),
                _entry(
                    "t_na",
                    gate="parity",
                    not_applicable="no incumbent dataset yet",
                ),
                _entry("t_no_impl", gate="macro_realism"),
                _entry("t_no_evidence", gate="weights_audit"),
            ]
        )
        registry = {
            "support": _binding("support"),
            "exported_nonzero": _binding("exported_nonzero"),
            "nonconstant_columns": _binding("nonconstant_columns", passes=False),
            "weights_audit": _XX_BINDINGS["weights_audit"],
        }
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=False,
            registry=registry,
        )
        run.run_phase("build.preflight", EvidenceContext())
        assert (
            run.enforce("build.preflight", mode=BlockingMode.BLOCKS_ARTIFACT) is False
        )
        run.run_phase("build.end", EvidenceContext())
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        statuses = {name: gate["status"] for name, gate in report["gates"].items()}
        assert statuses == {
            "pf_pass": "passed",
            "t_pass": "passed",
            "t_fail": "failed",
            "t_na": "not_applicable",
            "t_no_impl": "evidence_absent",
            "t_no_evidence": "evidence_absent",
        }
        assert report["gates"]["t_na"]["reason"] == "no incumbent dataset yet"
        assert "macro_realism" in report["gates"]["t_no_impl"]["reason"]
        assert "fit_weight_records" in report["gates"]["t_no_evidence"]["reason"]
        assert report["gates"]["t_fail"]["failures"] == ["nonconstant_columns failed"]

    def test_unreached_is_distinct_from_not_applicable(self, tmp_path):
        manifest = _manifest(
            [
                _entry("pf_fail", gate="support", phase="build.preflight"),
                _entry("t_gate", gate="exported_nonzero"),
                _entry("t_na", gate="parity", not_applicable="no incumbent dataset"),
            ]
        )
        registry = {"support": _binding("support", passes=False)}
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry=registry,
        )
        run.run_phase("build.preflight", EvidenceContext())
        with pytest.raises(GateBatteryBlockedError):
            run.enforce("build.preflight", mode=BlockingMode.BLOCKS_ARTIFACT)
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        assert report["blocked_at_phase"] == "build.preflight"
        assert report["phases_evaluated"] == ["build.preflight"]
        assert report["gates"]["t_gate"]["status"] == "unreached"
        assert report["gates"]["t_na"]["status"] == "not_applicable"
        assert report["shippable"] is False
        attestation = report["attestation"]
        assert attestation["blocked_at_phase"] == "build.preflight"
        assert attestation["phases_evaluated"] == ["build.preflight"]

    def test_blocked_battery_refuses_later_phases(self, tmp_path):
        manifest = _manifest(
            [
                _entry("pf_fail", gate="support", phase="build.preflight"),
                _entry("t_gate", gate="exported_nonzero"),
            ]
        )
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry={"support": _binding("support", passes=False)},
        )
        run.run_phase("build.preflight", EvidenceContext())
        assert run.enforce("build.preflight", mode=BlockingMode.MARKS_ARTIFACT) is True
        with pytest.raises(ValueError, match="blocked at phase 'build.preflight'"):
            run.run_phase("build.end", EvidenceContext())


class TestWriteThenBlock:
    def test_report_is_on_disk_before_the_raise(self, tmp_path):
        report_path = tmp_path / "terminal_gates.json"
        manifest = _manifest([_entry("t_fail", gate="exported_nonzero")], ["build.end"])
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=report_path,
            release_candidate=True,
            registry={"exported_nonzero": _binding("exported_nonzero", passes=False)},
        )
        run.run_phase("build.end", EvidenceContext())
        assert report_path.exists(), "run_phase must persist before enforce"
        with pytest.raises(GateBatteryBlockedError) as excinfo:
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert excinfo.value.report_path == report_path
        report = json.loads(report_path.read_text())
        assert report["blocked_at_phase"] == "build.end"
        assert report["gates"]["t_fail"]["status"] == "failed"

    def test_marks_artifact_records_without_raising(self, tmp_path):
        manifest = _manifest([_entry("t_fail", gate="exported_nonzero")], ["build.end"])
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry={"exported_nonzero": _binding("exported_nonzero", passes=False)},
        )
        run.run_phase("build.end", EvidenceContext())
        assert run.enforce("build.end", mode=BlockingMode.MARKS_ARTIFACT) is True
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        assert report["blocked_at_phase"] == "build.end"
        assert report["shippable"] is False

    def test_phases_run_in_declared_order_exactly_once(self, tmp_path):
        manifest = _manifest(
            [
                _entry("pf", gate="support", phase="build.preflight"),
                _entry("t", gate="exported_nonzero"),
            ]
        )
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry={
                "support": _binding("support"),
                "exported_nonzero": _binding("exported_nonzero"),
            },
        )
        with pytest.raises(ValueError, match="out of order"):
            run.run_phase("build.end", EvidenceContext())
        run.run_phase("build.preflight", EvidenceContext())
        with pytest.raises(ValueError, match="out of order"):
            run.run_phase("build.preflight", EvidenceContext())
        run.run_phase("build.end", EvidenceContext())
        with pytest.raises(ValueError, match="already run"):
            run.run_phase("build.end", EvidenceContext())


class TestFailClosed:
    def test_raising_evaluator_fails_by_name_and_the_batch_continues(self, tmp_path):
        manifest = _manifest(
            [
                _entry("t_crash", gate="support"),
                _entry("t_pass", gate="exported_nonzero"),
            ],
            ["build.end"],
        )
        registry = {
            "support": _binding("support", raises=RuntimeError("evidence exploded")),
            "exported_nonzero": _binding("exported_nonzero"),
        }
        report = evaluate_phase(
            manifest, "build.end", EvidenceContext(), registry=registry
        )
        by_id = {outcome.entry.id: outcome for outcome in report.outcomes}
        assert by_id["t_crash"].status is GateStatus.FAILED
        assert "evidence exploded" in by_id["t_crash"].result.failures[0]
        assert by_id["t_pass"].status is GateStatus.PASSED

    def test_wrong_gate_name_fails_closed(self, tmp_path):
        manifest = _manifest([_entry("t", gate="support")], ["build.end"])
        registry = {"support": _binding("parity")}  # returns the wrong name
        report = evaluate_phase(
            manifest, "build.end", EvidenceContext(), registry=registry
        )
        (outcome,) = report.outcomes
        assert outcome.status is GateStatus.FAILED
        assert "expected 'support'" in outcome.result.failures[0]

    def test_unattestable_evidence_turns_a_pass_into_a_failure(self, tmp_path):
        def bad_evidence(context, parameters):
            raise ValueError("not canonicalizable")

        manifest = _manifest([_entry("t", gate="support")], ["build.end"])
        binding = FunctionBinding(
            name="support",
            gate=lambda **kwargs: GateResult(name="support", passed=True),
            evidence=bad_evidence,
        )
        report = evaluate_phase(
            manifest, "build.end", EvidenceContext(), registry={"support": binding}
        )
        (outcome,) = report.outcomes
        assert outcome.status is GateStatus.FAILED
        assert "could not be attested" in outcome.result.failures[0]


class TestParameterVocabulary:
    def test_arming_refuses_a_parameter_outside_the_binding_vocabulary(self, tmp_path):
        manifest = _manifest(
            [
                _entry(
                    "t",
                    gate="input_mass_parity",
                    parameters={"relative_tolerence": 0.5},  # typo'd on purpose
                )
            ],
            ["build.end"],
        )
        with pytest.raises(ValueError, match=r"'t'.*relative_tolerence"):
            GateBatteryRun(
                manifest,
                release_id="xx-test-build",
                report_path=tmp_path / "terminal_gates.json",
                release_candidate=True,
                registry=_XX_BINDINGS,
            )
        with pytest.raises(ValueError, match=r"'t'.*relative_tolerence"):
            evaluate_phase(
                manifest, "build.end", EvidenceContext(), registry=_XX_BINDINGS
            )

    def test_an_unbound_gate_keeps_its_named_gap_whatever_it_declares(self):
        manifest = _manifest(
            [
                _entry(
                    "t",
                    gate="macro_realism",
                    parameters={"bands": {"gdp": [0.9, 1.1]}},
                )
            ],
            ["build.end"],
        )
        report = evaluate_phase(
            manifest, "build.end", EvidenceContext(), registry=_XX_BINDINGS
        )
        (outcome,) = report.outcomes
        assert outcome.status is GateStatus.EVIDENCE_ABSENT

    def test_a_binding_without_a_vocabulary_accepts_no_parameters(self):
        class VocabularylessBinding:
            name = "support"

            def required_artifacts(self, parameters):
                return frozenset()

            def requires_frame(self, parameters):
                return False

            def evaluate(self, context, parameters):
                return GateResult(name="support", passed=True)

            def evidence_payload(self, context, parameters):
                return None

        manifest = _manifest(
            [_entry("t", gate="support", parameters={"anything": 1})],
            ["build.end"],
        )
        with pytest.raises(ValueError, match=r"'t'.*anything"):
            evaluate_phase(
                manifest,
                "build.end",
                EvidenceContext(),
                registry={"support": VocabularylessBinding()},
            )

    def test_the_validator_is_callable_standalone(self):
        # Consumers arming a battery by hand can pre-validate a spec against
        # a registry without constructing a run.
        manifest = _manifest(
            [
                _entry(
                    "t",
                    gate="input_mass_parity",
                    parameters={"relative_tolerence": 0.5},
                )
            ],
            ["build.end"],
        )
        with pytest.raises(ValueError, match=r"'t'.*relative_tolerence"):
            validate_gate_parameters(manifest, _XX_BINDINGS)


class TestRegistryIsRequired:
    def test_the_runner_and_the_phase_evaluator_take_no_default(self, tmp_path):
        # Each country's bindings come from the check registry; a runner
        # with none would resolve every entry as unbound.
        manifest = _manifest([_entry("t", gate="weights_audit")], ["build.end"])
        with pytest.raises(TypeError, match="registry"):
            GateBatteryRun(
                manifest,
                release_id="xx-test-build",
                report_path=tmp_path / "report.json",
                release_candidate=False,
            )
        with pytest.raises(TypeError, match="registry"):
            evaluate_phase(manifest, "build.end", EvidenceContext())


class TestEvidenceAbsence:
    def test_blocks_release_candidates_and_marks_dev_builds(self, tmp_path):
        manifest = _manifest([_entry("t", gate="weights_audit")], ["build.end"])
        for release_candidate, blocked in ((True, True), (False, False)):
            run = GateBatteryRun(
                manifest,
                release_id="xx-test-build",
                report_path=tmp_path / f"report_{release_candidate}.json",
                release_candidate=release_candidate,
                registry=_XX_BINDINGS,
            )
            run.run_phase("build.end", EvidenceContext())
            assert run.enforce("build.end", mode=BlockingMode.MARKS_ARTIFACT) is blocked
            report = json.loads(run.report_path.read_text())
            assert report["gates"]["t"]["status"] == "evidence_absent"
            assert report["shippable"] is False

    def test_evidence_absent_blocks_flag_blocks_every_posture(self, tmp_path):
        # The dev-posture leniency is opt-out per entry: a manifest entry
        # declaring evidence_absent_blocks blocks the default build too,
        # while its report status stays honestly evidence_absent (the
        # legacy UK weights-audit strictness, ported in #654/#691 review).
        manifest = _manifest(
            [_entry("t", gate="weights_audit", evidence_absent_blocks=True)],
            ["build.end"],
        )
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "strict_absent.json",
            release_candidate=False,
            registry=_XX_BINDINGS,
        )
        run.run_phase("build.end", EvidenceContext())
        assert run.enforce("build.end", mode=BlockingMode.MARKS_ARTIFACT) is True
        report = json.loads(run.report_path.read_text())
        assert report["gates"]["t"]["status"] == "evidence_absent"
        assert report["shippable"] is False
        # The armed flag rides both digests: an identical manifest without
        # the flag hashes differently.
        unflagged = _manifest([_entry("t", gate="weights_audit")], ["build.end"])
        baseline = GateBatteryRun(
            unflagged,
            release_id="xx-test-build",
            report_path=tmp_path / "lenient_absent.json",
            release_candidate=False,
            registry=_XX_BINDINGS,
        )
        baseline.run_phase("build.end", EvidenceContext())
        assert baseline.enforce("build.end", mode=BlockingMode.MARKS_ARTIFACT) is False
        lenient = json.loads(baseline.report_path.read_text())
        assert lenient["policy_sha256"] != report["policy_sha256"]
        assert lenient["gates_manifest_sha256"] != report["gates_manifest_sha256"]

    def test_a_check_that_raises_evidence_absent_records_evidence_absent(
        self, tmp_path
    ):
        """A check reports missing evidence by raising ``EvidenceAbsent``: the
        outcome is ``evidence_absent`` with its reason and no result. Every
        other exception, ``ValueError`` included, still fails the check with
        ``evaluation_error``."""
        from microcosm.build.gate_battery import EvidenceAbsent

        def absent(**kwargs) -> GateResult:
            raise EvidenceAbsent("the two builds share no comparable row")

        def refused(**kwargs) -> GateResult:
            raise ValueError("a loss cap must be positive and finite")

        manifest = _manifest(
            [
                _entry("t_absent", gate="support"),
                _entry("t_refused", gate="exported_nonzero"),
            ],
            ["build.end"],
        )
        registry = {
            "support": FunctionBinding(name="support", gate=absent),
            "exported_nonzero": FunctionBinding(name="exported_nonzero", gate=refused),
        }
        outcomes = {
            outcome.entry.id: outcome
            for outcome in evaluate_phase(
                manifest, "build.end", EvidenceContext(), registry=registry
            ).outcomes
        }
        assert outcomes["t_absent"].status is GateStatus.EVIDENCE_ABSENT
        assert outcomes["t_absent"].reason == "the two builds share no comparable row"
        assert outcomes["t_absent"].result is None
        assert outcomes["t_refused"].status is GateStatus.FAILED
        assert outcomes["t_refused"].result.details["evaluation_error"] == {
            "type": "ValueError",
            "message": "a loss cap must be positive and finite",
        }
        # As any missing evidence: it blocks a release candidate, and an
        # entry declaring evidence_absent_blocks on every run.
        assert blocking_outcomes([outcomes["t_absent"]], release_candidate=True) == (
            outcomes["t_absent"],
        )
        assert blocking_outcomes([outcomes["t_absent"]], release_candidate=False) == ()
        strict = replace(
            outcomes["t_absent"],
            entry=replace(outcomes["t_absent"].entry, evidence_absent_blocks=True),
        )
        assert blocking_outcomes([strict], release_candidate=False) == (strict,)

    def test_evidence_absent_names_its_reason(self):
        from microcosm.build.gate_battery import EvidenceAbsent

        missing = EvidenceAbsent("no row can be compared")
        assert missing.reason == "no row can be compared"
        assert str(missing) == "no row can be compared"
        assert not isinstance(missing, ValueError)
        with pytest.raises(ValueError, match="needs a reason"):
            EvidenceAbsent("")

    def test_diagnostic_entries_never_block(self, tmp_path):
        manifest = _manifest(
            [
                _entry("t_diag", gate="support", criticality="diagnostic"),
                _entry("t_anchor", gate="exported_nonzero"),
            ],
            ["build.end"],
        )
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry={
                "support": _binding("support", passes=False),
                "exported_nonzero": _binding("exported_nonzero"),
            },
        )
        run.run_phase("build.end", EvidenceContext())
        assert run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT) is False
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        assert report["gates"]["t_diag"]["status"] == "failed"
        assert report["shippable"] is True


class TestDefaultRegistry:
    def test_weights_audit_end_to_end(self, tmp_path):
        manifest = _manifest([_entry("t", gate="weights_audit")], ["build.end"])
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry=_XX_BINDINGS,
        )
        context = EvidenceContext(
            artifacts={
                "fit_weight_records": (
                    FitWeightRecord("donor_fit", "design"),
                    FitWeightRecord("sneaky_fit", "none"),
                )
            }
        )
        report = run.run_phase("build.end", context)
        (outcome,) = report.outcomes
        assert outcome.status is GateStatus.FAILED
        assert "sneaky_fit" in outcome.result.failures[0]

    def test_input_mass_parity_end_to_end_with_evidence_hash(self, tmp_path):
        manifest = _manifest(
            [
                _entry(
                    "t",
                    gate="input_mass_parity",
                    parameters={"relative_tolerance": 0.5},
                )
            ],
            ["build.end"],
        )
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry=_XX_BINDINGS,
        )
        context = EvidenceContext(
            artifacts={
                "candidate_input_mass_totals": {"employment_income": 95.0},
                "reference_input_mass_totals": {"employment_income": 100.0},
            }
        )
        report = run.run_phase("build.end", context)
        (outcome,) = report.outcomes
        assert outcome.status is GateStatus.PASSED
        assert outcome.evidence_sha256 is not None
        written = json.loads((tmp_path / "terminal_gates.json").read_text())
        assert written["evidence_sha256"]["t"] == outcome.evidence_sha256

    def test_declared_thresholds_reach_the_gate(self, tmp_path):
        manifest = _manifest(
            [
                _entry(
                    "t",
                    gate="input_mass_parity",
                    parameters={"relative_tolerance": 0.01},
                )
            ],
            ["build.end"],
        )
        context = EvidenceContext(
            artifacts={
                "candidate_input_mass_totals": {"employment_income": 95.0},
                "reference_input_mass_totals": {"employment_income": 100.0},
            }
        )
        report = evaluate_phase(manifest, "build.end", context, registry=_XX_BINDINGS)
        (outcome,) = report.outcomes
        assert outcome.status is GateStatus.FAILED  # 5% drift > 1% tolerance


class TestAttestation:
    def test_the_outcome_digest_covers_a_failed_report(self, tmp_path):
        """A failed report is evidence too: its attestation digests its gates."""

        manifest = _manifest([_entry("t", gate="support")], ["build.end"])
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry={"support": _binding("support", passes=False)},
        )
        run.run_phase("build.end", EvidenceContext())
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        assert report["gates"]["t"]["status"] == "failed"
        assert report["shippable"] is False
        assert (
            report["attestation"]["gate_outcomes_sha256"]
            == hashlib.sha256(
                json.dumps(
                    report["gates"],
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
        )

    def test_a_report_is_shippable_without_any_signing_key(self, tmp_path, monkeypatch):
        """A report is tied to its build by SHA-256 digests, not a signature."""

        monkeypatch.delenv("MICROCOSM_XX_TERMINAL_GATE_SIGNING_KEY", raising=False)
        manifest = _manifest([_entry("t", gate="support")], ["build.end"])
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry={"support": _binding("support")},
        )
        run.run_phase("build.end", EvidenceContext())
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        assert report["shippable"] is True
        assert report["attestation"]["schema_version"] == 7
        assert set(report["attestation"]) == {
            "schema_version",
            "producer",
            "country",
            "release_id",
            "release_candidate",
            "synthetic_smoke",
            "spec_fingerprint",
            "gates_manifest_sha256",
            "policy_sha256",
            "phases",
            "phases_evaluated",
            "blocked_at_phase",
            "release_evidence",
            "evidence_sha256",
            "gate_outcomes_sha256",
        }

    def test_policy_hash_moves_with_a_threshold(self, tmp_path):
        def payload_for(tolerance: float) -> dict:
            manifest = _manifest(
                [
                    _entry(
                        "t",
                        gate="input_mass_parity",
                        parameters={"relative_tolerance": tolerance},
                    )
                ],
                ["build.end"],
            )
            return GateBatteryRun(
                manifest,
                release_id="xx-test-build",
                report_path=tmp_path / "terminal_gates.json",
                release_candidate=True,
                registry=_XX_BINDINGS,
            ).report_payload()

        assert (
            payload_for(0.5)["policy_sha256"] != payload_for(0.25)["policy_sha256"]
        ), "a threshold outside the policy hash is not attested"


class TestReleaseEvidence:
    """Digests of release inputs the gates do not consume ride in the report.

    The slot exists so a linkage like the UK calibration-diagnostics digest
    has a home in the report: the release contract reads it from the
    attestation, so it must be there, and present (empty) even when unused.
    """

    def test_release_evidence_rides_in_the_report_and_its_attestation(self, tmp_path):
        manifest = _manifest([_entry("t", gate="support")], ["build.end"])
        digest = "ab" * 32
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry={"support": _binding("support")},
            release_evidence={"calibration_diagnostics_sha256": digest},
        )
        run.run_phase("build.end", EvidenceContext())
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        expected = {"calibration_diagnostics_sha256": digest}
        assert report["release_evidence"] == expected
        assert report["attestation"]["release_evidence"] == expected

    def test_release_evidence_defaults_to_an_empty_mapping(self, tmp_path):
        manifest = _manifest([_entry("t", gate="support")], ["build.end"])
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry={"support": _binding("support")},
        )
        payload = run.report_payload()
        assert payload["release_evidence"] == {}
        assert payload["attestation"]["release_evidence"] == {}

    def test_release_evidence_refuses_non_string_entries(self, tmp_path):
        manifest = _manifest([_entry("t", gate="support")], ["build.end"])
        for bad in ({"calibration_diagnostics_sha256": 7}, {"": "ab" * 32}):
            with pytest.raises(ValueError, match="release_evidence"):
                GateBatteryRun(
                    manifest,
                    release_id="xx-test-build",
                    report_path=tmp_path / "terminal_gates.json",
                    release_candidate=True,
                    registry={"support": _binding("support")},
                    release_evidence=bad,
                )


class TestBelgianCompatibility:
    def test_the_be_spec_runs_as_declared_with_named_gaps(self, tmp_path):
        # The part the graph's check nodes evaluate; the others run once the
        # build folder is assembled.
        gates = part_manifest(load_country_spec("be").gates, "build")
        run = GateBatteryRun(
            gates,
            release_id="be-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry=check_bindings("be"),
        )
        run.run_phase("build.end", EvidenceContext())
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        assert set(report["gates"]) == {gate.id for gate in gates.gates}
        declared = {gate.id: gate.not_applicable for gate in gates.gates}
        assert all(
            gate["status"] == "evidence_absent"
            or (
                gate["status"] == "not_applicable"
                and gate["reason"] == declared[gate_id]
            )
            for gate_id, gate in report["gates"].items()
        ), (
            "unbound BE gates are named gaps or declared exclusions, never crashes or passes"
        )
        assert report["shippable"] is False
        assert len(report["gates_manifest_sha256"]) == 64
        assert (
            report["attestation"]["gates_manifest_sha256"]
            == report["gates_manifest_sha256"]
        )
        with pytest.raises(GateBatteryBlockedError):
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)


class TestDerivedManifestProvenance:
    def test_truncated_manifest_cannot_claim_canonical_provenance(
        self, tmp_path
    ) -> None:
        spec = load_country_spec("be")
        canonical = GateBatteryRun(
            spec.gates,
            release_id="be-canonical-build",
            report_path=tmp_path / "canonical.json",
            release_candidate=False,
            registry=check_bindings("be"),
        ).report_payload()
        substitute = GatesManifest.from_mapping(
            {
                "version": spec.gates.version,
                "country": spec.gates.country,
                "policy": spec.gates.policy,
                "stages": [{"name": stage} for stage in spec.gates.phases],
                "checks": [
                    {
                        "id": "substitute",
                        "check": "parity",
                        "stage": "build.end",
                        "criticality": "release_blocking",
                        "not_applicable": "substitute has no incumbent",
                    }
                ],
            },
            country="be",
        )

        with pytest.raises(TypeError, match="unexpected keyword argument"):
            GateBatteryRun(
                substitute,
                release_id="be-substitute-build",
                report_path=tmp_path / "forged.json",
                release_candidate=True,
                spec_fingerprint=spec.fingerprint,
                gates_manifest_sha256=spec.resource_hashes["checks.json"],
                registry=_XX_BINDINGS,
            )

        run = GateBatteryRun(
            substitute,
            release_id="be-substitute-build",
            report_path=tmp_path / "substitute.json",
            release_candidate=True,
            registry=_XX_BINDINGS,
        )
        run.run_phase("build.end", EvidenceContext())
        report = json.loads(run.report_path.read_text())

        assert list(report["gates"]) == ["substitute"]
        assert report["gates"]["substitute"]["status"] == "not_applicable"
        assert report["shippable"] is True
        for field in ("spec_fingerprint", "gates_manifest_sha256"):
            assert report[field]
            assert report["attestation"][field] == report[field]
            assert report[field] != canonical[field]
        assert report["spec_fingerprint"] == compute_composition_fingerprint(
            (report["gates_manifest_sha256"],)
        )


class TestFrozenGateParameters:
    def test_source_mutation_after_evaluation_cannot_rewrite_report(
        self, tmp_path
    ) -> None:
        source_parameters = {
            "relative_tolerance": 0.5,
            "reviewed_exclusions": {"unused": "reviewed before evaluation"},
        }
        entry = GateSelectionSpec(
            id="mass",
            gate="input_mass_parity",
            phase="build.end",
            criticality="release_blocking",
            parameters=source_parameters,
        )
        manifest = GatesManifest(
            country="xx",
            version=1,
            policy="frozen parameter regression",
            phases=("build.end",),
            gates=(entry,),
        )
        run = GateBatteryRun(
            manifest,
            release_id="xx-frozen-policy",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=True,
            registry=_XX_BINDINGS,
        )
        context = EvidenceContext(
            artifacts={
                "candidate_input_mass_totals": {"employment_income": 95.0},
                "reference_input_mass_totals": {"employment_income": 100.0},
            }
        )

        run.run_phase("build.end", context)
        rendered_before = run.report_path.read_text()
        payload_before = json.loads(rendered_before)
        assert payload_before["gates"]["mass"]["status"] == "passed"
        assert payload_before["gates"]["mass"]["details"]["relative_tolerance"] == 0.5

        source_parameters["relative_tolerance"] = 0.01
        source_parameters["reviewed_exclusions"]["unused"] = "forged after evaluation"
        payload_after = run.report_payload()
        rendered_after = (
            json.dumps(payload_after, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

        assert payload_after == payload_before
        assert rendered_after == rendered_before
        assert entry.parameters["relative_tolerance"] == 0.5
        assert (
            entry.parameters["reviewed_exclusions"]["unused"]
            == "reviewed before evaluation"
        )


def test_population_fact_check_failures_do_not_block_a_synthetic_smoke(
    tmp_path,
) -> None:
    """A population fact check fails on a synthetic fixture without blocking it.

    The gate still runs and its failure is recorded; only a synthetic smoke
    posture (``synthetic_smoke=True``) declines to block on it. A licensed
    non-release build and a release candidate block as before, and an entry
    without the flag blocks every posture.
    """

    manifest = _manifest(
        [
            _entry("fact", population_fact_check=True),
            _entry("plain", gate="nonconstant_columns"),
        ]
    )
    registry = {
        "exported_nonzero": _binding("exported_nonzero", passes=False),
        "nonconstant_columns": _binding("nonconstant_columns"),
    }

    def run(*, synthetic_smoke: bool, release_candidate: bool = False):
        battery = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / f"gates-{synthetic_smoke}-{release_candidate}.json",
            release_candidate=release_candidate,
            registry=registry,
            synthetic_smoke=synthetic_smoke,
        )
        battery.run_phase("build.preflight", EvidenceContext())
        battery.run_phase("build.end", EvidenceContext())
        return battery

    smoke = run(synthetic_smoke=True)
    assert smoke.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT) is False
    payload = smoke.report_payload()
    assert payload["synthetic_smoke"] is True
    assert payload["gates"]["fact"]["status"] == "failed"
    licensed = run(synthetic_smoke=False)
    with pytest.raises(GateBatteryBlockedError):
        licensed.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
    assert licensed.report_payload()["synthetic_smoke"] is False
    with pytest.raises(ValueError, match="release candidate"):
        run(synthetic_smoke=True, release_candidate=True)
    # Without the flag the synthetic smoke blocks on the same failure.
    plain = GateBatteryRun(
        _manifest([_entry("fact")]),
        release_id="xx-test-build",
        report_path=tmp_path / "gates-plain.json",
        release_candidate=False,
        registry=registry,
        synthetic_smoke=True,
    )
    plain.run_phase("build.preflight", EvidenceContext())
    plain.run_phase("build.end", EvidenceContext())
    with pytest.raises(GateBatteryBlockedError):
        plain.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)


def test_evidence_absent_blocks_a_synthetic_smoke_even_on_a_population_fact_check(
    tmp_path,
) -> None:
    """The two flags sit on different status branches, by design.

    ``synthetic_smoke`` excuses a *failed* population fact check (the fixture
    is not the population); ``evidence_absent_blocks`` forces an *absent*
    receipt to block in every posture, the synthetic smoke included. A stage
    that runs on the fixture but leaves no receipt is a wiring fault, not a
    population mismatch, so the smoke blocks on it.
    """

    manifest = _manifest(
        [
            _entry(
                "fact",
                gate="weights_audit",
                population_fact_check=True,
                evidence_absent_blocks=True,
            )
        ],
        ["build.end"],
    )
    battery = GateBatteryRun(
        manifest,
        release_id="xx-test-build",
        report_path=tmp_path / "smoke-absent.json",
        release_candidate=False,
        synthetic_smoke=True,
        registry=_XX_BINDINGS,
    )
    battery.run_phase("build.end", EvidenceContext())
    with pytest.raises(GateBatteryBlockedError):
        battery.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
    payload = battery.report_payload()
    assert payload["synthetic_smoke"] is True
    assert payload["gates"]["fact"]["status"] == "evidence_absent"
    # The same entry without the evidence flag is excused on absence too:
    # nothing then blocks the smoke, and the report still says absent.
    lenient = GateBatteryRun(
        _manifest(
            [_entry("fact", gate="weights_audit", population_fact_check=True)],
            ["build.end"],
        ),
        release_id="xx-test-build",
        report_path=tmp_path / "smoke-absent-lenient.json",
        release_candidate=False,
        synthetic_smoke=True,
        registry=_XX_BINDINGS,
    )
    lenient.run_phase("build.end", EvidenceContext())
    assert lenient.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT) is False
    assert lenient.report_payload()["gates"]["fact"]["status"] == "evidence_absent"


class TestStageLevelEvaluation:
    """Gates evaluated where they run, assembled into one phase (#1585 item 11).

    A build that gates each stage as it finishes keeps failing fast and gives
    each gate its own stage's evidence. The phase report is assembled from
    those outcomes and recorded through the same write-then-block boundary.
    """

    @staticmethod
    def _registry():
        return {
            "support": _binding("support"),
            "exported_nonzero": _binding("exported_nonzero", passes=False),
            "nonconstant_columns": _binding("nonconstant_columns"),
        }

    @staticmethod
    def _run(manifest, tmp_path, name, *, release_candidate=True):
        return GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / name,
            release_candidate=release_candidate,
            registry=TestStageLevelEvaluation._registry(),
        )

    def test_assembled_stages_equal_the_batched_phase(self, tmp_path):
        manifest = _manifest(
            [
                _entry("t_first", gate="support"),
                _entry("t_second", gate="exported_nonzero"),
                _entry("t_third", gate="nonconstant_columns"),
                _entry("t_na", gate="parity", not_applicable="no incumbent dataset"),
            ]
        )
        registry = self._registry()
        context = EvidenceContext()
        # Stages finish in their own order; the report keeps manifest order.
        later = evaluate_entries(manifest, ["t_third"], context, registry=registry)
        earlier = evaluate_entries(
            manifest, ["t_first", "t_second"], context, registry=registry
        )
        assembled = assemble_phase_report(manifest, "build.end", [*later, *earlier])
        assert assembled == evaluate_phase(
            manifest, "build.end", context, registry=registry
        )

        staged = self._run(manifest, tmp_path, "staged.json")
        batched = self._run(manifest, tmp_path, "batched.json")
        for run in (staged, batched):
            run.run_phase("build.preflight", context)
        staged.record_phase(assembled)
        batched.run_phase("build.end", context)
        assert staged.report_payload() == batched.report_payload()
        assert staged.blocked_at_phase is None

    def test_an_early_block_leaves_the_rest_of_its_phase_unreached(self, tmp_path):
        manifest = _manifest(
            [
                _entry("a_first", gate="support", phase="build.assembled"),
                _entry("a_block", gate="exported_nonzero", phase="build.assembled"),
                _entry("a_later", gate="nonconstant_columns", phase="build.assembled"),
                _entry(
                    "a_na",
                    gate="parity",
                    phase="build.assembled",
                    not_applicable="no incumbent dataset",
                ),
                _entry("t_gate", gate="support"),
            ],
            ["build.assembled", "build.end"],
        )
        registry = self._registry()
        context = EvidenceContext()
        first = evaluate_entries(manifest, ["a_first"], context, registry=registry)
        assert blocking_outcomes(first, release_candidate=True) == ()
        stopping = evaluate_entries(manifest, ["a_block"], context, registry=registry)
        assert blocking_outcomes(stopping, release_candidate=True) == stopping

        report = assemble_phase_report(
            manifest,
            "build.assembled",
            [*first, *stopping],
            blocked_by="a_block",
            unreached=["a_later"],
            release_candidate=True,
        )
        statuses = {outcome.entry.id: outcome.status for outcome in report.outcomes}
        assert statuses == {
            "a_first": GateStatus.PASSED,
            "a_block": GateStatus.FAILED,
            "a_later": GateStatus.UNREACHED,
            "a_na": GateStatus.NOT_APPLICABLE,
        }
        # The assembled phase crosses processes like any other.
        payload = gate_phase_report_payload(report, gates=manifest)
        restored = gate_phase_report_from_payload(payload, gates=manifest)
        assert restored == report

        run = self._run(manifest, tmp_path, "terminal_gates.json")
        run.record_phase(restored)
        # The block is on disk before enforce runs.
        written = json.loads(run.report_path.read_text())
        assert written["blocked_at_phase"] == "build.assembled"
        assert written["attestation"]["blocked_at_phase"] == "build.assembled"
        assert written["phases_evaluated"] == ["build.assembled"]
        assert written["gates"]["a_later"]["status"] == "unreached"
        assert (
            "'a_block' blocked phase 'build.assembled'"
            in (written["gates"]["a_later"]["reason"])
        )
        # An entry of a phase that never ran keeps the reasonless form.
        assert written["gates"]["t_gate"]["status"] == "unreached"
        assert written["gates"]["t_gate"]["reason"] is None
        assert written["shippable"] is False
        with pytest.raises(GateBatteryBlockedError) as blocked:
            run.enforce("build.assembled", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("a_block",)
        with pytest.raises(ValueError, match="blocked at phase 'build.assembled'"):
            run.run_phase("build.end", context)

    def test_the_assembly_refuses_a_missing_or_duplicate_entry(self):
        manifest = _manifest(
            [
                _entry("t_pass", gate="support"),
                _entry("t_fail", gate="exported_nonzero"),
                _entry("t_diag", gate="exported_nonzero", criticality="diagnostic"),
                _entry("pf_gate", gate="support", phase="build.preflight"),
            ]
        )
        registry = self._registry()
        context = EvidenceContext()
        passed, failed, diagnostic = evaluate_entries(
            manifest, ["t_pass", "t_fail", "t_diag"], context, registry=registry
        )
        (preflight,) = evaluate_entries(
            manifest, ["pf_gate"], context, registry=registry
        )
        with pytest.raises(ValueError, match=r"no outcome for \['t_diag'\]"):
            assemble_phase_report(manifest, "build.end", [passed, failed])
        with pytest.raises(ValueError, match="more than one outcome"):
            assemble_phase_report(
                manifest, "build.end", [passed, failed, diagnostic, passed]
            )
        with pytest.raises(ValueError, match="does not resolve an entry"):
            assemble_phase_report(manifest, "build.end", [preflight])
        with pytest.raises(ValueError, match="does not resolve an entry"):
            # The same id, evaluated against a different declaration.
            assemble_phase_report(
                _manifest([_entry("t_pass", gate="support", notes="edited")]),
                "build.end",
                [passed],
            )
        with pytest.raises(ValueError, match="already unreached"):
            assemble_phase_report(
                manifest,
                "build.end",
                [GateOutcome(entry=passed.entry, status=GateStatus.UNREACHED)],
                blocked_by="t_fail",
                release_candidate=True,
            )
        with pytest.raises(ValueError, match="needs the run's posture"):
            assemble_phase_report(manifest, "build.end", [failed], blocked_by="t_fail")
        with pytest.raises(ValueError, match="no outcome in phase"):
            assemble_phase_report(
                manifest,
                "build.end",
                [passed],
                blocked_by="t_fail",
                release_candidate=True,
            )
        for blocker, outcome in (("t_pass", passed), ("t_diag", diagnostic)):
            with pytest.raises(ValueError, match="cannot have blocked"):
                assemble_phase_report(
                    manifest,
                    "build.end",
                    [outcome],
                    blocked_by=blocker,
                    release_candidate=True,
                )
        with pytest.raises(ValueError, match="not in the declared order"):
            assemble_phase_report(manifest, "simulated", [])

        with pytest.raises(TypeError, match="not one string"):
            evaluate_entries(manifest, "t_pass", context, registry=registry)
        for ids, message in (
            ([], "at least one"),
            (["t_pass", "t_pass"], "more than once"),
            (["t_missing"], "not declared"),
        ):
            with pytest.raises(ValueError, match=message):
                evaluate_entries(manifest, ids, context, registry=registry)

    def test_a_phase_stopped_early_must_block_the_runs_posture(self, tmp_path):
        # Absent evidence blocks release candidates only, so a dev run cannot
        # record a phase that claims to have stopped on it.
        manifest = _manifest(
            [
                _entry("t_absent", gate="weights_audit"),
                _entry("t_later", gate="support"),
            ],
            ["build.end"],
        )
        (absent,) = evaluate_entries(
            manifest, ["t_absent"], EvidenceContext(), registry=_XX_BINDINGS
        )
        assert absent.status is GateStatus.EVIDENCE_ABSENT
        report = assemble_phase_report(
            manifest,
            "build.end",
            [absent],
            blocked_by="t_absent",
            unreached=["t_later"],
            release_candidate=True,
        )
        dev = self._run(manifest, tmp_path, "dev.json", release_candidate=False)
        with pytest.raises(ValueError, match="stops early only on a block"):
            dev.record_phase(report)
        assert dev.phases_evaluated == ()
        candidate = self._run(manifest, tmp_path, "candidate.json")
        candidate.record_phase(report)
        assert candidate.blocked_at_phase == "build.end"
        # A phase with every entry unreached, as the UK spine graph stores a
        # phase an earlier one blocked, did not stop part way: it records as
        # it did before stage-level assembly, with no block of its own.
        never_reached = GatePhaseReport(
            phase="build.end",
            outcomes=tuple(
                GateOutcome(
                    entry=entry,
                    status=GateStatus.UNREACHED,
                    reason="An earlier phase blocked this phase.",
                )
                for entry in manifest.gates
            ),
        )
        replay = self._run(manifest, tmp_path, "replay.json", release_candidate=False)
        replay.record_phase(never_reached)
        assert replay.phases_evaluated == ("build.end",)
        assert replay.blocked_at_phase is None

    def test_the_named_blocker_must_block_the_runs_posture(self, tmp_path):
        # Review of #1609: the posture decides which outcome stops a phase, so
        # the named blocker is checked against it, at assembly and at record.
        manifest = _manifest(
            [
                _entry("a_absent", gate="weights_audit", phase="build.assembled"),
                _entry("a_fail", gate="exported_nonzero", phase="build.assembled"),
                _entry("a_later", gate="support", phase="build.assembled"),
            ],
            ["build.assembled"],
        )
        registry = {
            **self._registry(),
            "weights_audit": _XX_BINDINGS["weights_audit"],
        }
        reached = evaluate_entries(
            manifest, ["a_absent", "a_fail"], EvidenceContext(), registry=registry
        )
        # A dev build does not stop on absent evidence, only on the failure.
        with pytest.raises(ValueError, match="does not block a dev build"):
            assemble_phase_report(
                manifest,
                "build.assembled",
                reached,
                blocked_by="a_absent",
                unreached=["a_later"],
                release_candidate=False,
            )
        # A phase assembled under a release candidate's posture does name it;
        # a dev run refuses to record that claim even though a_fail blocks.
        candidate_claim = assemble_phase_report(
            manifest,
            "build.assembled",
            reached,
            blocked_by="a_absent",
            unreached=["a_later"],
            release_candidate=True,
        )
        dev = self._run(manifest, tmp_path, "dev.json", release_candidate=False)
        with pytest.raises(
            ValueError, match=r"do not name an entry that blocks.*\['a_fail'\]"
        ):
            dev.record_phase(candidate_claim)
        assert dev.phases_evaluated == ()

        report = assemble_phase_report(
            manifest,
            "build.assembled",
            reached,
            blocked_by="a_fail",
            unreached=["a_later"],
            release_candidate=False,
        )
        dev.record_phase(report)
        assert (
            "'a_fail' blocked phase 'build.assembled'"
            in (dev.report_payload()["gates"]["a_later"]["reason"])
        )
        with pytest.raises(GateBatteryBlockedError) as blocked:
            dev.enforce("build.assembled", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("a_fail",)

        # A synthetic smoke build does not stop on a failed population fact.
        facts = _manifest(
            [
                _entry(
                    "a_fact",
                    gate="exported_nonzero",
                    phase="build.assembled",
                    population_fact_check=True,
                ),
                _entry("a_later", gate="support", phase="build.assembled"),
            ],
            ["build.assembled"],
        )
        fact = evaluate_entries(
            facts, ["a_fact"], EvidenceContext(), registry=self._registry()
        )
        with pytest.raises(ValueError, match="does not block a synthetic smoke"):
            assemble_phase_report(
                facts,
                "build.assembled",
                fact,
                blocked_by="a_fact",
                unreached=["a_later"],
                release_candidate=False,
                synthetic_smoke=True,
            )

    def test_the_run_evaluates_entries_with_its_own_registry(self, tmp_path):
        # Review of #1609: a stage that fell back to the default registry
        # would record a named gap for a gate only its country binds, and a
        # dev build would continue where the batch blocks.
        manifest = _manifest(
            [
                _entry("pf_gate", gate="exported_nonzero", phase="build.preflight"),
                _entry("t_gate", gate="exported_nonzero"),
                _entry("t_later", gate="exported_nonzero"),
            ]
        )
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        (stage,) = run.evaluate_entries(["t_gate"], EvidenceContext())
        assert stage.status is GateStatus.FAILED  # the run's binding ran
        with pytest.raises(TypeError, match="registry"):
            evaluate_entries(manifest, ["t_gate"], EvidenceContext())
        run.run_phase("build.preflight", EvidenceContext())
        with pytest.raises(ValueError, match="already been recorded"):
            run.evaluate_entries(["pf_gate"], EvidenceContext())
        with pytest.raises(GateBatteryBlockedError):
            run.enforce("build.preflight", mode=BlockingMode.BLOCKS_ARTIFACT)
        # An entry of a later phase that this run has not evaluated and no
        # recorded phase holds: only the block refuses it.
        with pytest.raises(ValueError, match="no later stage may run"):
            run.evaluate_entries(["t_later"], EvidenceContext())

    def test_evaluate_entries_refuses_an_undeclared_phase_and_a_stray_key(self):
        # Review of #1609: one case for each refusal before any gate runs.
        manifest = _manifest(
            [
                _entry("pf_gate", gate="support", phase="build.preflight"),
                _entry("t_gate", gate="support"),
            ]
        )
        terminal_only = replace(manifest, phases=("build.end",))
        with pytest.raises(
            ValueError, match=r"'pf_gate' binds to phase 'build.preflight'"
        ):
            evaluate_entries(
                terminal_only,
                ["pf_gate"],
                EvidenceContext(),
                registry=self._registry(),
            )
        calls = []

        def counting(**kwargs) -> GateResult:
            calls.append(kwargs)
            return GateResult(name="support", passed=True)

        stray = _manifest(
            [
                _entry("t_gate", gate="support"),
                _entry(
                    "t_typo",
                    gate="input_mass_parity",
                    parameters={"relative_tolerence": 0.5},
                ),
            ],
            ["build.end"],
        )
        with pytest.raises(ValueError, match=r"'t_typo'.*relative_tolerence"):
            evaluate_entries(
                stray,
                ["t_gate"],
                EvidenceContext(),
                registry={
                    **_XX_BINDINGS,
                    "support": FunctionBinding(name="support", gate=counting),
                },
            )
        assert calls == []

    def test_an_early_block_names_the_entries_that_never_ran(self):
        # Review of #1609: an entry with no outcome is unreached only when the
        # caller names it, so a stage's dropped outcomes are refused, not
        # recorded as never reached.
        manifest = _manifest(
            [
                _entry("t_pass", gate="support"),
                _entry("t_diag", gate="exported_nonzero", criticality="diagnostic"),
                _entry("t_block", gate="exported_nonzero"),
                _entry("t_later", gate="nonconstant_columns"),
                _entry("t_na", gate="parity", not_applicable="no incumbent dataset"),
            ],
            ["build.end"],
        )
        reached = evaluate_entries(
            manifest,
            ["t_pass", "t_diag", "t_block"],
            EvidenceContext(),
            registry=self._registry(),
        )
        block = {"blocked_by": "t_block", "release_candidate": True}
        with pytest.raises(ValueError, match=r"no outcome for \['t_pass', 't_diag'\]"):
            assemble_phase_report(
                manifest, "build.end", reached[2:], unreached=["t_later"], **block
            )
        for unreached, message in (
            (["t_later", "t_pass"], "which has an outcome"),
            (["t_later", "t_na"], "declared not_applicable"),
            (["t_later", "t_elsewhere"], "not declared in phase"),
            (["t_later", "t_later"], "more than once"),
        ):
            with pytest.raises(ValueError, match=message):
                assemble_phase_report(
                    manifest, "build.end", reached, unreached=unreached, **block
                )
        with pytest.raises(TypeError, match="not one string"):
            assemble_phase_report(
                manifest, "build.end", reached, unreached="t_later", **block
            )
        with pytest.raises(ValueError, match="without blocked_by"):
            assemble_phase_report(manifest, "build.end", reached, unreached=["t_later"])
        report = assemble_phase_report(
            manifest, "build.end", reached, unreached=["t_later"], **block
        )
        assert [outcome.status for outcome in report.outcomes] == [
            GateStatus.PASSED,
            GateStatus.FAILED,
            GateStatus.FAILED,
            GateStatus.UNREACHED,
            GateStatus.NOT_APPLICABLE,
        ]

    def test_the_run_refuses_an_unreached_entry_it_evaluated(self, tmp_path):
        # Review of #1609: a caller that fills ``unreached`` from the entries
        # it lacks outcomes for would sign a gate the run evaluated as never
        # reached, so the run keeps the ids it evaluates.
        manifest = _manifest(
            [
                _entry("a_first", gate="support", phase="build.assembled"),
                _entry("a_block", gate="exported_nonzero", phase="build.assembled"),
                _entry("a_later", gate="nonconstant_columns", phase="build.assembled"),
            ],
            ["build.assembled"],
        )
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        first = run.evaluate_entries(["a_first"], EvidenceContext())
        stopping = run.evaluate_entries(["a_block"], EvidenceContext())
        block = {"blocked_by": "a_block", "release_candidate": True}
        dropped = assemble_phase_report(
            manifest,
            "build.assembled",
            stopping,
            unreached=["a_first", "a_later"],
            **block,
        )
        with pytest.raises(
            ValueError, match=r"marks \['a_first'\] unreached, but this run evaluated"
        ):
            run.record_phase(dropped)
        # A phase with every entry unreached is refused on the same ground.
        never_reached = GatePhaseReport(
            phase="build.assembled",
            outcomes=tuple(
                GateOutcome(
                    entry=entry,
                    status=GateStatus.UNREACHED,
                    reason="An earlier phase blocked this phase.",
                )
                for entry in manifest.gates
            ),
        )
        with pytest.raises(ValueError, match=r"marks \['a_block', 'a_first'\]"):
            run.record_phase(never_reached)
        assert run.phases_evaluated == ()
        assert run.blocked_at_phase is None
        # The phase that carries what its stages produced records and blocks.
        run.record_phase(
            assemble_phase_report(
                manifest,
                "build.assembled",
                [*first, *stopping],
                unreached=["a_later"],
                **block,
            )
        )
        assert run.blocked_at_phase == "build.assembled"
        assert run.report_payload()["gates"]["a_first"]["status"] == "passed"

    def test_the_run_evaluates_each_entry_once(self, tmp_path):
        # Review of #1609: a stage that could evaluate a gate again, with
        # other evidence, could keep whichever outcome it preferred.
        manifest = _manifest(
            [
                _entry("a_first", gate="support", phase="build.assembled"),
                _entry("a_block", gate="exported_nonzero", phase="build.assembled"),
            ],
            ["build.assembled"],
        )
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        (failed,) = run.evaluate_entries(["a_block"], EvidenceContext())
        assert failed.status is GateStatus.FAILED
        other = EvidenceContext(artifacts={"exported": "other evidence"})
        with pytest.raises(ValueError, match=r"already evaluated \['a_block'\];"):
            run.evaluate_entries(["a_first", "a_block"], other)
        # Nor may the batch evaluate the phase's entries again.
        with pytest.raises(
            ValueError, match=r"already evaluated \['a_block'\] at their stages"
        ):
            run.run_phase("build.assembled", other)
        assert run.phases_evaluated == ()
        # A refused call evaluates none of its entries, so a_first still runs.
        (passed,) = run.evaluate_entries(["a_first"], EvidenceContext())
        run.record_phase(
            assemble_phase_report(manifest, "build.assembled", [passed, failed])
        )
        with pytest.raises(GateBatteryBlockedError):
            run.enforce("build.assembled", mode=BlockingMode.BLOCKS_ARTIFACT)

    def test_the_run_refuses_an_outcome_its_stage_did_not_produce(self, tmp_path):
        # Review of #1609: a phase must carry the outcome the run's stage
        # produced, not another evaluation, such as one under another registry.
        manifest = _manifest(
            [
                _entry("a_first", gate="support", phase="build.assembled"),
                _entry("a_block", gate="exported_nonzero", phase="build.assembled"),
            ],
            ["build.assembled"],
        )
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        produced = run.evaluate_entries(["a_first", "a_block"], EvidenceContext())
        lenient = {**self._registry(), "exported_nonzero": _binding("exported_nonzero")}
        (passing,) = evaluate_entries(
            manifest, ["a_block"], EvidenceContext(), registry=lenient
        )
        assert passing.status is GateStatus.PASSED
        swapped = assemble_phase_report(
            manifest, "build.assembled", [produced[0], passing]
        )
        with pytest.raises(
            ValueError, match=r"carries outcomes for \['a_block'\] other than"
        ):
            run.record_phase(swapped)
        assert run.phases_evaluated == ()
        # The stages' own outcomes, carried through a phase payload and back,
        # are compared by content and record.
        carried = gate_phase_report_from_payload(
            gate_phase_report_payload(
                assemble_phase_report(manifest, "build.assembled", produced),
                gates=manifest,
            ),
            gates=manifest,
        )
        assert carried.outcomes[1] is not produced[1]
        run.record_phase(carried)
        assert run.report_payload()["gates"]["a_block"]["status"] == "failed"

    def test_the_report_carries_a_stage_outcome_its_phase_never_recorded(
        self, tmp_path
    ):
        # Review of #1609: a terminal stage that ran before preflight blocked
        # was signed unreached, since the blocked run never records its phase.
        manifest = _manifest(
            [
                _entry("pf_gate", gate="exported_nonzero", phase="build.preflight"),
                _entry("t_gate", gate="exported_nonzero"),
                _entry("t_later", gate="support"),
            ]
        )
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        (stage,) = run.evaluate_entries(["t_gate"], EvidenceContext())
        assert stage.status is GateStatus.FAILED
        run.run_phase("build.preflight", EvidenceContext())
        with pytest.raises(GateBatteryBlockedError):
            run.enforce("build.preflight", mode=BlockingMode.BLOCKS_ARTIFACT)
        written = json.loads(run.report_path.read_text())
        assert written == run.report_payload()
        assert written["blocked_at_phase"] == "build.preflight"
        assert written["phases_evaluated"] == ["build.preflight"]
        assert written["gates"]["t_gate"] == stage.to_payload()
        # An entry the run never evaluated is still unreached.
        assert written["gates"]["t_later"]["status"] == "unreached"
        assert written["shippable"] is False

    def test_a_stage_outcome_ships_only_once_its_phase_is_recorded(self, tmp_path):
        # The report shows a stage's outcome before its phase is recorded,
        # but a run whose last phase has passed only at its stages has not
        # finished, so it cannot ship until that phase is recorded.
        manifest = _manifest(
            [
                _entry("pf_gate", gate="support", phase="build.preflight"),
                _entry("t_gate", gate="support"),
            ]
        )
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        run.run_phase("build.preflight", EvidenceContext())
        assert (
            run.enforce("build.preflight", mode=BlockingMode.BLOCKS_ARTIFACT) is False
        )
        (passed,) = run.evaluate_entries(["t_gate"], EvidenceContext())
        assert passed.status is GateStatus.PASSED
        assert run.report_payload()["shippable"] is False
        run.record_phase(assemble_phase_report(manifest, "build.end", [passed]))
        assert run.report_payload()["shippable"] is True

    def test_the_report_carries_an_outcome_another_process_produced(self, tmp_path):
        # Review of #2023: a process that stopped the build in an earlier
        # phase reported a gate an earlier process had measured as unreached,
        # since the report read only the run's own stages.
        manifest = _manifest(
            [
                _entry("pf_gate", gate="exported_nonzero", phase="build.preflight"),
                _entry("t_gate", gate="exported_nonzero"),
                _entry("t_pass", gate="support"),
                _entry("t_later", gate="nonconstant_columns"),
            ]
        )
        earlier = self._run(manifest, tmp_path, "earlier.json")
        produced = earlier.evaluate_entries(["t_gate", "t_pass"], EvidenceContext())
        assert [outcome.status for outcome in produced] == [
            GateStatus.FAILED,
            GateStatus.PASSED,
        ]
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        assert run.carry_outcomes(produced) == produced
        assert dict(run.stage_outcomes) == {
            outcome.entry.id: outcome for outcome in produced
        }
        # The run holds them as its own stages' outcomes, so neither is
        # evaluated again.
        with pytest.raises(ValueError, match=r"already evaluated \['t_gate'\];"):
            run.evaluate_entries(["t_gate"], EvidenceContext())
        run.run_phase("build.preflight", EvidenceContext())
        with pytest.raises(GateBatteryBlockedError):
            run.enforce("build.preflight", mode=BlockingMode.BLOCKS_ARTIFACT)
        written = json.loads(run.report_path.read_text())
        assert written == run.report_payload()
        assert written["blocked_at_phase"] == "build.preflight"
        assert written["phases_evaluated"] == ["build.preflight"]
        # Their phase never ran here, and each keeps the status the earlier
        # process measured: the failure is failed.
        assert written["gates"]["t_gate"] == produced[0].to_payload()
        assert written["gates"]["t_gate"]["status"] == "failed"
        assert written["gates"]["t_pass"]["status"] == "passed"
        # An entry no process evaluated is still unreached.
        assert written["gates"]["t_later"]["status"] == "unreached"
        assert written["shippable"] is False

    def test_a_carried_outcome_must_reach_its_phase(self, tmp_path):
        manifest = _manifest(
            [
                _entry("a_first", gate="support", phase="build.assembled"),
                _entry("a_block", gate="exported_nonzero", phase="build.assembled"),
                _entry("a_later", gate="nonconstant_columns", phase="build.assembled"),
            ],
            ["build.assembled"],
        )
        earlier = self._run(manifest, tmp_path, "earlier.json")
        first = earlier.evaluate_entries(["a_first"], EvidenceContext())
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        run.carry_outcomes(first)
        # Nor may the batch evaluate its phase again.
        with pytest.raises(
            ValueError, match=r"already evaluated \['a_first'\] at their stages"
        ):
            run.run_phase("build.assembled", EvidenceContext())
        stopping = run.evaluate_entries(["a_block"], EvidenceContext())
        block = {"blocked_by": "a_block", "release_candidate": True}
        dropped = assemble_phase_report(
            manifest,
            "build.assembled",
            stopping,
            unreached=["a_first", "a_later"],
            **block,
        )
        with pytest.raises(
            ValueError, match=r"marks \['a_first'\] unreached, but this run evaluated"
        ):
            run.record_phase(dropped)
        assert run.phases_evaluated == ()
        run.record_phase(
            assemble_phase_report(
                manifest,
                "build.assembled",
                [*first, *stopping],
                unreached=["a_later"],
                **block,
            )
        )
        assert run.blocked_at_phase == "build.assembled"
        assert run.report_payload()["gates"]["a_first"]["status"] == "passed"

    def test_carrying_refuses_what_the_run_cannot_hold(self, tmp_path):
        manifest = _manifest(
            [
                _entry("pf_gate", gate="support", phase="build.preflight"),
                _entry("t_gate", gate="exported_nonzero"),
                _entry("t_pass", gate="support"),
            ]
        )
        context = EvidenceContext()
        source = self._run(manifest, tmp_path, "source.json")
        failed, passed = source.evaluate_entries(["t_gate", "t_pass"], context)
        (preflight,) = source.evaluate_entries(["pf_gate"], context)
        (edited,) = evaluate_entries(
            _manifest([_entry("t_gate", gate="exported_nonzero", notes="edited")]),
            ["t_gate"],
            context,
            registry=self._registry(),
        )
        run = self._run(manifest, tmp_path, "terminal_gates.json")
        for outcomes, message in (
            ([edited], "does not resolve an entry"),
            ([passed, failed, failed], r"\['t_gate'\] are carried in more than once"),
            (
                [passed, GateOutcome(entry=failed.entry, status=GateStatus.UNREACHED)],
                r"\['t_gate'\] are unreached",
            ),
        ):
            with pytest.raises(ValueError, match=message):
                run.carry_outcomes(outcomes)
        # Every outcome is checked before any is held.
        assert dict(run.stage_outcomes) == {}
        run.carry_outcomes([failed])
        # Carrying an outcome in twice, or one for an entry this run
        # evaluated itself, is refused.
        with pytest.raises(ValueError, match=r"\['t_gate'\] already have an outcome"):
            run.carry_outcomes([failed])
        (own,) = run.evaluate_entries(["t_pass"], context)
        with pytest.raises(ValueError, match=r"\['t_pass'\] already have an outcome"):
            run.carry_outcomes([passed])
        # A recorded phase takes no outcome from elsewhere.
        run.run_phase("build.preflight", context)
        with pytest.raises(ValueError, match="which this run has already recorded"):
            run.carry_outcomes([preflight])
        # Nor does a blocked run.
        run.record_phase(assemble_phase_report(manifest, "build.end", [failed, own]))
        with pytest.raises(GateBatteryBlockedError):
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        with pytest.raises(ValueError, match="blocked at phase 'build.end'"):
            run.carry_outcomes([])
        # An entry its run's phases do not cover is refused too.
        terminal_only = replace(manifest, phases=("build.end",))
        scoped = self._run(terminal_only, tmp_path, "scoped.json")
        with pytest.raises(
            ValueError, match=r"'pf_gate' binds to phase 'build.preflight'"
        ):
            scoped.carry_outcomes([preflight])


class TestRecordWithoutEnforce:
    """The keep-going posture: run every phase, never enforce (#1585 item 11).

    An evidence build and a dry run continue past failed gates. Running every
    phase without ``enforce`` records them all, marks nothing blocked, and
    leaves the report unshippable while a release-blocking entry has not
    passed.
    """

    @pytest.mark.parametrize("release_candidate", [True, False])
    def test_every_phase_records_and_the_report_stays_unshippable(
        self, tmp_path, release_candidate
    ):
        manifest = _manifest(
            [
                _entry("pf_fail", gate="support", phase="build.preflight"),
                _entry("t_pass", gate="exported_nonzero"),
                _entry("t_absent", gate="weights_audit"),
            ]
        )
        run = GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / "terminal_gates.json",
            release_candidate=release_candidate,
            registry={
                "support": _binding("support", passes=False),
                "exported_nonzero": _binding("exported_nonzero"),
                "weights_audit": _XX_BINDINGS["weights_audit"],
            },
        )
        run.run_phase("build.preflight", EvidenceContext())
        # Under enforce the failure would have blocked here.
        assert run.phase_report("build.preflight").blocking_outcomes(
            release_candidate=release_candidate
        )
        assert json.loads(run.report_path.read_text())["phases_evaluated"] == [
            "build.preflight"
        ]
        run.run_phase("build.end", EvidenceContext())

        report = json.loads(run.report_path.read_text())
        assert report == run.report_payload()
        assert report["phases_evaluated"] == ["build.preflight", "build.end"]
        assert report["blocked_at_phase"] is None
        assert {entry: gate["status"] for entry, gate in report["gates"].items()} == {
            "pf_fail": "failed",
            "t_pass": "passed",
            "t_absent": "evidence_absent",
        }
        assert report["shippable"] is False
        assert len(report["attestation"]["gate_outcomes_sha256"]) == 64


class TestSharedBindings:
    """The UK's re-minting binding, lifted for every country: gates written
    before the battery mint their own result names, which the shared binding
    re-mints (#1585 item 11).
    """

    def test_the_binding_re_mints_only_its_declared_legacy_names(self):
        manifest = _manifest([_entry("t", gate="support")], ["build.end"])

        def minting(name):
            return lambda context, parameters: GateResult(name=name, passed=True)

        def binding(minted):
            # Frameless here; like UKGateBinding, the binding needs a frame
            # unless it says otherwise. A renamed check accepts its old
            # declared name and the name its gate mints.
            return EvaluatorBinding(
                name="support",
                evaluator=minting(minted),
                legacy_names=frozenset({"xx_support", "xx_old_support"}),
                needs_frame=False,
            )

        for minted in ("xx_support", "xx_old_support"):
            (passed,) = evaluate_phase(
                manifest,
                "build.end",
                EvidenceContext(),
                registry={"support": binding(minted)},
            ).outcomes
            assert passed.status is GateStatus.PASSED
            assert passed.result.name == "support"
        impostor = binding("parity")
        (failed,) = evaluate_phase(
            manifest, "build.end", EvidenceContext(), registry={"support": impostor}
        ).outcomes
        assert failed.status is GateStatus.FAILED
        assert failed.result.details["returned_gate"] == "parity"

    def test_the_binding_selects_its_evidence_from_declared_parameters(self):
        binding = EvaluatorBinding(
            name="support",
            evaluator=lambda context, parameters: GateResult(
                name="support", passed=True
            ),
            parameter_keys=frozenset({"source"}),
            artifact_selector=lambda parameters: frozenset({parameters["source"]}),
            frame_predicate=lambda parameters: parameters["source"] == "stage_frame",
        )
        manifest = _manifest(
            [
                _entry("t_frame", gate="support", parameters={"source": "stage_frame"}),
                _entry("t_counts", gate="support", parameters={"source": "counts"}),
            ],
            ["build.end"],
        )
        report = evaluate_phase(
            manifest,
            "build.end",
            EvidenceContext(artifacts={"counts": 3}),
            registry={"support": binding},
        )
        by_id = {outcome.entry.id: outcome for outcome in report.outcomes}
        assert by_id["t_counts"].status is GateStatus.PASSED
        assert by_id["t_frame"].status is GateStatus.EVIDENCE_ABSENT
        assert by_id["t_frame"].reason == "missing evidence: frame, stage_frame"
        with pytest.raises(ValueError, match=r"'t'.*sorce"):
            evaluate_phase(
                _manifest(
                    [_entry("t", gate="support", parameters={"sorce": "counts"})],
                    ["build.end"],
                ),
                "build.end",
                EvidenceContext(),
                registry={"support": binding},
            )


class TestPartManifest:
    """One part of a check file: its stages and its entries (1.1 · 4).

    A run over one part evaluates the stages the file declares for it, in
    declared order, and the entries naming them, in file order; no code
    holds a table of entry ids.
    """

    @staticmethod
    def _parted() -> GatesManifest:
        def entry(entry_id: str, stage: str) -> dict:
            return {
                "id": entry_id,
                "check": "exported_nonzero",
                "stage": stage,
                "criticality": "release_blocking",
            }

        return GatesManifest.from_mapping(
            {
                "version": 1,
                "country": "xx",
                "policy": "test battery",
                "stages": [
                    {"name": "base.assembled"},
                    {"name": "base.end"},
                    {"name": "release.preflight"},
                    {"name": "release.end"},
                ],
                "checks": [
                    entry("release_late", "release.end"),
                    entry("base_late", "base.end"),
                    entry("release_early", "release.preflight"),
                    entry("base_early", "base.assembled"),
                    entry("base_late_two", "base.end"),
                ],
            }
        )

    def test_a_part_keeps_its_stages_order_and_entries_file_order(self, tmp_path):
        from microcosm.build.gate_battery import part_manifest

        manifest = self._parted()
        base = part_manifest(manifest, "base")
        assert base.phases == ("base.assembled", "base.end")
        assert [entry.id for entry in base.gates] == [
            "base_late",
            "base_early",
            "base_late_two",
        ]
        assert base.policy == "test battery; part base"
        assert (base.country, base.version) == (manifest.country, manifest.version)
        release = part_manifest(manifest, "release")
        assert release.phases == ("release.preflight", "release.end")
        assert [entry.id for entry in release.gates] == [
            "release_late",
            "release_early",
        ]
        runs = [
            GateBatteryRun(
                gates,
                release_id="xx-test-build",
                report_path=tmp_path / f"{index}.json",
                release_candidate=False,
                registry={},
            )
            for index, gates in enumerate((manifest, base, release))
        ]
        for digest in ("gates_manifest_sha256", "policy_sha256", "spec_fingerprint"):
            assert len({getattr(run, digest) for run in runs}) == 3, digest

    def test_a_promotion_part_keeps_its_group_and_the_digests_carry_it(self, tmp_path):
        """A promotion part's manifest keeps its stages' group, and the
        manifest digest covers the group: the same stages declared in the
        build group hash differently. A manifest with no promotion stage
        hashes as before the group existed."""
        from microcosm.build.gate_battery import part_manifest

        def manifest(group: str | None) -> GatesManifest:
            stage = {"name": "release_promotion.current_build"}
            if group is not None:
                stage["group"] = group
            return GatesManifest.from_mapping(
                {
                    "version": 1,
                    "country": "xx",
                    "policy": "test battery",
                    "stages": [{"name": "release.end"}, stage],
                    "checks": [
                        {
                            "id": "release_end",
                            "check": "exported_nonzero",
                            "stage": "release.end",
                            "criticality": "release_blocking",
                        },
                        {
                            "id": "release_compared",
                            "check": "exported_nonzero",
                            "stage": "release_promotion.current_build",
                            "criticality": "release_blocking",
                        },
                    ],
                }
            )

        promoted = manifest("promotion")
        promotion = part_manifest(promoted, "release_promotion")
        assert promotion.promotion_phases == ("release_promotion.current_build",)
        assert part_manifest(promoted, "release").promotion_phases == ()
        assert "promotion_phases" not in _gates_manifest_payload(
            part_manifest(promoted, "release")
        )
        assert _gates_manifest_payload(promotion)["promotion_phases"] == [
            "release_promotion.current_build"
        ]
        built = manifest(None)
        assert built.promotion_phases == ()
        assert _gates_manifest_payload(built) == _gates_manifest_payload(
            manifest("build")
        )
        assert "promotion_phases" not in _gates_manifest_payload(built)
        runs = [
            GateBatteryRun(
                gates,
                release_id="xx-test-build",
                report_path=tmp_path / f"{index}.json",
                release_candidate=False,
                registry={},
            )
            for index, gates in enumerate((promoted, built))
        ]
        assert runs[0].gates_manifest_sha256 != runs[1].gates_manifest_sha256

    def test_an_undeclared_part_is_refused(self):
        from microcosm.build.gate_battery import part_manifest

        with pytest.raises(ValueError, match=r"no part 'pool'.*\['base', 'release'\]"):
            part_manifest(self._parted(), "pool")

    def test_the_runner_reports_schema_5(self):
        from microcosm.build.gate_battery import GATE_BATTERY_SCHEMA_VERSION

        assert GATE_BATTERY_SCHEMA_VERSION == 5


_SIZE_DEPENDENT = {
    "classification": "size_dependent",
    "reason": "Fewer households fill fewer of the smallest states' cells.",
}
_UNCLEAR = {
    "classification": "unclear",
    "reason": "Decided by a full-file count the build does not record.",
}
_SAMPLE = ReducedBuild(sample_fraction=0.05)


def _failing_with_details(gate_name: str, details: dict) -> FunctionBinding:
    def gate(**kwargs) -> GateResult:
        return GateResult(
            name=gate_name,
            passed=False,
            failures=(f"{gate_name} failed",),
            details=details,
        )

    return FunctionBinding(name=gate_name, gate=gate)


class TestReducedBuilds:
    """A build on fewer households lets through what depends on their number.

    A run states its reduction (``ReducedBuild``: a sample fraction, a
    household cap, or both). On such a run, a failure its gate measured on an
    entry that declares ``size_dependent`` is recorded ``failed`` with the
    entry's class and reason, and does not stop the build. A failure the
    battery failed closed, absent evidence and every other entry's failure
    stop it as before (tracker task 1.1 · 1).
    """

    @staticmethod
    def _run(manifest, tmp_path, name, *, registry, **kwargs) -> GateBatteryRun:
        kwargs.setdefault("release_candidate", False)
        return GateBatteryRun(
            manifest,
            release_id="xx-test-build",
            report_path=tmp_path / name,
            registry=registry,
            **kwargs,
        )

    def test_a_reduction_states_a_fraction_a_cap_or_both(self):
        assert ReducedBuild(sample_fraction=0.05).to_payload() == {
            "sample_fraction": 0.05,
            "household_cap": None,
        }
        assert ReducedBuild(household_cap=1).to_payload() == {
            "sample_fraction": None,
            "household_cap": 1,
        }
        assert ReducedBuild(sample_fraction=0.5, household_cap=20_000).to_payload() == {
            "sample_fraction": 0.5,
            "household_cap": 20_000,
        }
        # A sample of every household is still a sample build.
        whole = ReducedBuild(sample_fraction=1)
        assert whole.to_payload() == {"sample_fraction": 1.0, "household_cap": None}
        assert isinstance(whole.sample_fraction, float)

    @pytest.mark.parametrize(
        ("reduction", "error", "message"),
        [
            pytest.param(
                {}, ValueError, "a sample fraction, a household cap", id="neither"
            ),
            pytest.param(
                {"sample_fraction": 0.0}, ValueError, "above 0", id="fraction_zero"
            ),
            pytest.param(
                {"sample_fraction": -0.05},
                ValueError,
                "above 0",
                id="fraction_negative",
            ),
            pytest.param(
                {"sample_fraction": 1.5}, ValueError, "above 0", id="fraction_above_one"
            ),
            pytest.param(
                {"sample_fraction": float("nan")},
                ValueError,
                "finite",
                id="fraction_nan",
            ),
            pytest.param(
                {"sample_fraction": float("inf")},
                ValueError,
                "finite",
                id="fraction_infinite",
            ),
            pytest.param(
                {"sample_fraction": True},
                TypeError,
                "sample_fraction",
                id="fraction_bool",
            ),
            pytest.param(
                {"sample_fraction": "0.05"},
                TypeError,
                "sample_fraction",
                id="fraction_text",
            ),
            pytest.param({"household_cap": 0}, ValueError, "1 or more", id="cap_zero"),
            pytest.param(
                {"household_cap": -10}, ValueError, "1 or more", id="cap_negative"
            ),
            pytest.param(
                {"household_cap": True}, TypeError, "household_cap", id="cap_bool"
            ),
            pytest.param(
                {"household_cap": 1_000.0}, TypeError, "household_cap", id="cap_float"
            ),
            pytest.param(
                {"household_cap": "1000"}, TypeError, "household_cap", id="cap_text"
            ),
            pytest.param(
                {"sample_fraction": 0.05, "household_cap": 0},
                ValueError,
                "1 or more",
                id="one_of_both_refused",
            ),
        ],
    )
    def test_any_other_reduction_is_refused(self, reduction, error, message):
        with pytest.raises(error, match=message):
            ReducedBuild(**reduction)

    def test_a_reduced_run_cannot_be_a_release_candidate(self, tmp_path):
        manifest = _manifest([_entry("t_gate", size_dependent=_SIZE_DEPENDENT)])

        with pytest.raises(
            ValueError, match="a reduced build cannot be a release candidate"
        ):
            self._run(
                manifest,
                tmp_path,
                "candidate.json",
                registry={},
                release_candidate=True,
                reduced_build=_SAMPLE,
            )
        with pytest.raises(TypeError, match="reduced_build must be a ReducedBuild"):
            self._run(
                manifest,
                tmp_path,
                "mapping.json",
                registry={},
                reduced_build={"sample_fraction": 0.05},
            )
        smoke = self._run(
            manifest,
            tmp_path,
            "smoke.json",
            registry={},
            synthetic_smoke=True,
            reduced_build=_SAMPLE,
        )
        assert smoke.reduced_build == _SAMPLE
        assert (
            self._run(manifest, tmp_path, "full.json", registry={}).reduced_build
            is None
        )

    def test_a_run_says_which_entries_failures_it_lets_through(self, tmp_path):
        manifest = _manifest(
            [
                _entry("t_small_states", size_dependent=_SIZE_DEPENDENT),
                _entry("t_enforced"),
            ]
        )

        reduced = self._run(
            manifest, tmp_path, "reduced.json", registry={}, reduced_build=_SAMPLE
        )
        full = self._run(manifest, tmp_path, "full.json", registry={})

        # Before any outcome: a tool asks it for what it writes beside an
        # entry's own failures.
        assert reduced.size_dependence("t_small_states").to_payload() == _SIZE_DEPENDENT
        assert reduced.size_dependence("t_enforced") is None
        assert full.size_dependence("t_small_states") is None
        with pytest.raises(KeyError, match="t_missing"):
            reduced.size_dependence("t_missing")

    def test_only_measured_failures_of_size_dependent_entries_are_let_through(self):
        manifest = _manifest(
            [
                _entry("t_small_states", size_dependent=_SIZE_DEPENDENT),
                # A result whose details carry other keys is let through all
                # the same: the record reads no key of a result's details.
                _entry("t_unclear", gate="target_fit", size_dependent=_UNCLEAR),
                _entry("t_passes", gate="parity", size_dependent=_SIZE_DEPENDENT),
                _entry("t_crashes", gate="support", size_dependent=_SIZE_DEPENDENT),
                _entry(
                    "t_absent",
                    gate="macro_realism",
                    size_dependent=_SIZE_DEPENDENT,
                    evidence_absent_blocks=True,
                ),
                _entry("t_plain", gate="nonconstant_columns"),
            ],
            ["build.end"],
        )
        registry = {
            "exported_nonzero": _binding("exported_nonzero", passes=False),
            "target_fit": _failing_with_details(
                "target_fit",
                {"size_dependent_failures": [], "smallest_cell_households": 3},
            ),
            "parity": _binding("parity"),
            "support": _binding("support", raises=RuntimeError("no frame column")),
            "nonconstant_columns": _binding("nonconstant_columns", passes=False),
        }
        outcomes = evaluate_entries(
            manifest,
            [entry.id for entry in manifest.gates],
            EvidenceContext(),
            registry=registry,
        )

        def ids(blocking) -> list[str]:
            return [outcome.entry.id for outcome in blocking]

        assert ids(blocking_outcomes(outcomes, release_candidate=False)) == [
            "t_small_states",
            "t_unclear",
            "t_crashes",
            "t_absent",
            "t_plain",
        ]
        reduced = blocking_outcomes(
            outcomes, release_candidate=False, reduced_build=_SAMPLE
        )
        assert ids(reduced) == ["t_crashes", "t_absent", "t_plain"]
        report = assemble_phase_report(manifest, "build.end", outcomes)
        assert (
            report.blocking_outcomes(release_candidate=False, reduced_build=_SAMPLE)
            == reduced
        )
        assert {
            outcome.entry.id: reduced_build_record(outcome, reduced_build=_SAMPLE)
            for outcome in outcomes
        } == {
            "t_small_states": _SIZE_DEPENDENT,
            "t_unclear": _UNCLEAR,
            "t_passes": None,
            "t_crashes": None,
            "t_absent": None,
            "t_plain": None,
        }
        assert all(
            reduced_build_record(outcome, reduced_build=None) is None
            for outcome in outcomes
        )

    def test_a_reduced_run_records_the_failure_and_goes_on(self, tmp_path):
        manifest = _manifest(
            [
                _entry(
                    "pf_small_states",
                    phase="build.preflight",
                    size_dependent=_SIZE_DEPENDENT,
                ),
                _entry("t_plain", gate="nonconstant_columns"),
            ]
        )
        registry = {
            "exported_nonzero": _binding("exported_nonzero", passes=False),
            "nonconstant_columns": _binding("nonconstant_columns"),
        }
        context = EvidenceContext()
        reduced = self._run(
            manifest,
            tmp_path,
            "reduced.json",
            registry=registry,
            reduced_build=ReducedBuild(household_cap=1_000),
        )
        reduced.run_phase("build.preflight", context)
        assert (
            reduced.enforce("build.preflight", mode=BlockingMode.BLOCKS_ARTIFACT)
            is False
        )
        reduced.run_phase("build.end", context)
        assert reduced.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT) is False
        written = json.loads(reduced.report_path.read_text())
        assert written["blocked_at_phase"] is None
        assert written["gates"]["pf_small_states"]["status"] == "failed"
        # The same run without the reduction stops at the failure.
        full = self._run(manifest, tmp_path, "full.json", registry=registry)
        full.run_phase("build.preflight", context)
        with pytest.raises(GateBatteryBlockedError) as blocked:
            full.enforce("build.preflight", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("pf_small_states",)

    def test_another_entrys_failure_still_stops_a_reduced_run(self, tmp_path):
        manifest = _manifest(
            [
                _entry("t_small_states", size_dependent=_SIZE_DEPENDENT),
                _entry("t_plain", gate="nonconstant_columns"),
            ],
            ["build.end"],
        )
        run = self._run(
            manifest,
            tmp_path,
            "reduced.json",
            registry={
                "exported_nonzero": _binding("exported_nonzero", passes=False),
                "nonconstant_columns": _binding("nonconstant_columns", passes=False),
            },
            reduced_build=_SAMPLE,
        )
        run.run_phase("build.end", EvidenceContext())
        with pytest.raises(GateBatteryBlockedError) as blocked:
            run.enforce("build.end", mode=BlockingMode.BLOCKS_ARTIFACT)
        assert blocked.value.blocking_gate_ids == ("t_plain",)
        assert (
            json.loads(run.report_path.read_text())["blocked_at_phase"] == "build.end"
        )

    def test_a_stage_stop_cannot_be_named_for_a_let_through_entry(self, tmp_path):
        manifest = _manifest(
            [
                _entry(
                    "a_small_states",
                    phase="build.assembled",
                    size_dependent=_SIZE_DEPENDENT,
                ),
                _entry("a_later", gate="nonconstant_columns", phase="build.assembled"),
                _entry("t_gate", gate="nonconstant_columns"),
            ],
            ["build.assembled", "build.end"],
        )
        registry = {
            "exported_nonzero": _binding("exported_nonzero", passes=False),
            "nonconstant_columns": _binding("nonconstant_columns"),
        }
        stopping = evaluate_entries(
            manifest, ["a_small_states"], EvidenceContext(), registry=registry
        )
        stopped = assemble_phase_report(
            manifest,
            "build.assembled",
            stopping,
            blocked_by="a_small_states",
            unreached=["a_later"],
            release_candidate=False,
        )
        with pytest.raises(
            ValueError,
            match="cannot have blocked phase 'build.assembled'.*size_dependent on a "
            "reduced",
        ):
            assemble_phase_report(
                manifest,
                "build.assembled",
                stopping,
                blocked_by="a_small_states",
                unreached=["a_later"],
                release_candidate=False,
                reduced_build=_SAMPLE,
            )
        reduced = self._run(
            manifest, tmp_path, "reduced.json", registry=registry, reduced_build=_SAMPLE
        )
        assert reduced.blocking_outcomes(stopping) == ()
        with pytest.raises(ValueError, match="none of its outcomes blocks"):
            reduced.record_phase(stopped)
        full = self._run(manifest, tmp_path, "full.json", registry=registry)
        assert full.blocking_outcomes(stopping) == stopping
        full.record_phase(stopped)
        assert full.blocked_at_phase == "build.assembled"

    def test_only_a_reduced_runs_report_carries_the_reduction(self, tmp_path):
        manifest = _manifest(
            [
                _entry("t_small_states", size_dependent=_SIZE_DEPENDENT),
                # The record says the entry depends on size whatever else
                # keeps its failure from blocking.
                _entry(
                    "t_diagnostic",
                    gate="per_family_fit",
                    criticality="diagnostic",
                    size_dependent=_UNCLEAR,
                ),
                _entry(
                    "t_waived",
                    gate="target_fit",
                    waivable=True,
                    size_dependent=_SIZE_DEPENDENT,
                ),
                _entry("t_passes", gate="support", size_dependent=_SIZE_DEPENDENT),
                _entry("t_plain", gate="nonconstant_columns", criticality="diagnostic"),
            ],
            ["build.end"],
        )
        registry = {
            "exported_nonzero": _binding("exported_nonzero", passes=False),
            "per_family_fit": _binding("per_family_fit", passes=False),
            "target_fit": _binding("target_fit", passes=False),
            "support": _binding("support"),
            "nonconstant_columns": _binding("nonconstant_columns", passes=False),
        }

        def report(name: str, **kwargs) -> dict:
            run = self._run(
                manifest,
                tmp_path,
                name,
                registry=registry,
                waivers={"t_waived": ["--allow-target-fit"]},
                **kwargs,
            )
            run.run_phase("build.end", EvidenceContext())
            return json.loads(run.report_path.read_text())

        reduced = report(
            "reduced.json", reduced_build=ReducedBuild(household_cap=1_000)
        )
        full = report("full.json")

        reduction = {"sample_fraction": None, "household_cap": 1_000}
        assert reduced["reduced_build"] == reduction
        assert reduced["attestation"]["reduced_build"] == reduction
        assert {
            entry_id: row.get("reduced_build_record")
            for entry_id, row in reduced["gates"].items()
        } == {
            "t_small_states": _SIZE_DEPENDENT,
            "t_diagnostic": _UNCLEAR,
            "t_waived": _SIZE_DEPENDENT,
            "t_passes": None,
            "t_plain": None,
        }
        assert reduced["schema_version"] == 5
        assert reduced["attestation"]["schema_version"] == 7
        # A run that is not reduced keeps its report's shape.
        assert "reduced_build" not in full
        assert "reduced_build" not in full["attestation"]
        assert all("reduced_build_record" not in row for row in full["gates"].values())
        # The outcome digest covers the records.
        assert (
            reduced["attestation"]["gate_outcomes_sha256"]
            != full["attestation"]["gate_outcomes_sha256"]
        )
        for row in reduced["gates"].values():
            row.pop("reduced_build_record", None)
        assert reduced["gates"] == full["gates"]

    def test_a_declared_size_dependence_moves_every_digest(self, tmp_path):
        def digests(size_dependent) -> tuple[str, str, str]:
            keys = {} if size_dependent is None else {"size_dependent": size_dependent}
            run = self._run(
                _manifest([_entry("t_gate", **keys)]),
                tmp_path,
                "digests.json",
                registry={},
            )
            payload = run.report_payload()
            return (
                payload["gates_manifest_sha256"],
                payload["policy_sha256"],
                payload["spec_fingerprint"],
            )

        plain = digests(None)
        declared = digests(_SIZE_DEPENDENT)
        reclassified = digests({**_SIZE_DEPENDENT, "classification": "unclear"})
        reworded = digests({**_SIZE_DEPENDENT, "reason": "Another reviewed reason."})
        for other in (declared, reclassified, reworded):
            assert all(left != right for left, right in zip(plain, other, strict=True))
        assert len({declared, reclassified, reworded}) == 3

    def test_the_manifest_payloads_carry_the_declaration_back(self):
        plain = _manifest([_entry("t_gate")])
        declared = _manifest(
            [
                _entry("t_gate", size_dependent=_SIZE_DEPENDENT),
                _entry("t_other", gate="support", size_dependent=_UNCLEAR),
            ]
        )

        def as_check_file(payload: dict) -> dict:
            """The payload under the check file's names: ``stages`` and
            ``checks`` for ``phases`` and ``gates``."""
            header = {key: payload[key] for key in ("version", "country", "policy")}
            return {
                **header,
                "stages": [{"name": stage} for stage in payload["phases"]],
                "checks": [
                    {
                        {"gate": "check", "phase": "stage"}.get(key, key): value
                        for key, value in row.items()
                    }
                    for row in payload["gates"]
                ],
            }

        # An entry that declares none keeps its serialized form.
        assert "size_dependent" not in _gates_manifest_payload(plain)["gates"][0]
        # A graph node's manifest parameter carries it as the digests do.
        for payload in (
            _gates_manifest_payload(declared),
            _gates_binding_payload(declared),
        ):
            assert GatesManifest.from_mapping(as_check_file(payload)) == declared
