"""The schema-5 verifier's mirrors, held to the producer they mirror.

microcosm-data deliberately does not import microcosm-build, so every
expectation its schema-5 checker enforces is a hand-mirrored constant.
These tests are the lockstep: they import both shards (tests may) and hold
each mirror equal to the live producer — the executor's constants, the
committed UK spec's digests, and the canonical JSON the outcome digest covers.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace

import pytest

from microcosm.build import load_country_spec
from microcosm.build.check_registry import check_bindings
from microcosm.build.country_spec import GatesManifest
from microcosm.build.gate_battery import (
    GATE_BATTERY_ATTESTATION_SCHEMA_VERSION,
    GATE_BATTERY_PRODUCER,
    GATE_BATTERY_SCHEMA_VERSION,
    BlockingMode,
    EvidenceContext,
    FunctionBinding,
    GateBatteryRun,
    GateOutcome,
    GateStatus,
)
from microcosm.build.gates import GateResult
from microcosm.build.uk_runtime.battery_bindings import (
    UK_STAGE_RECEIPT_CHECKS,
    UKStageReceiptBinding,
)
from microcosm.build.uk_runtime.full_gates import _OUTSIDE_THE_FULL_BUILD
from microcosm.build.uk_runtime.weighted_integrity import (
    UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
    UK_INPUT_MASS_REFERENCE_REGISTRY,
)
from microcosm.data import contract as data_contract
from test_support.microcosm_build.uk_check_parts import uk_conditions_holding
from test_support.paths import REPOSITORY_ROOT, paths_for

_TEST_PATHS = paths_for("microcosm-build")

#: The UK checks' bindings by check name.
UK_BINDINGS = check_bindings("uk")


def _green_uk_details() -> dict[str, dict[str, object]]:
    """Synthetic details, keyed by entry id, shaped as the exact-k checker
    reads them; the values the checker pins come from its own mirrors."""

    evaluated_on = "2026-11-13"
    weights = dict.fromkeys(data_contract._UK_WEIGHT_SUMMARY_FIELDS, 1.0)
    reference_build = "uk-frs-calibration-attempt-fixture"
    reference_release = sorted(data_contract._UK_CUT_REFERENCE_RELEASES)[0]
    exclusions = {
        "reviewed_exclusions": {},
        "stale_exclusions": [],
        "dormant_exclusions": [],
    }
    dated_exclusions = {
        **exclusions,
        "expired_exclusions": [],
        "premature_exclusions": [],
        "exclusions_evaluated_on": evaluated_on,
    }
    return {
        "uk_release_input_coverage_manifest_current": {"check": "manifest_current"},
        "uk_release_family_build_stages": {"stage_names": ["fixture_stage"]},
        "uk_release_input_coverage": {
            "required_columns": 3,
            "present_columns": 3,
            "missing": [],
            "degenerate_required": [],
            **exclusions,
        },
        "uk_degenerate_release_surface": {
            "columns_checked": 3,
            "findings": {},
            "all_null_columns": [],
            "all_zero_columns": [],
            "constant_columns": [],
            **dated_exclusions,
        },
        "uk_zero_weight_strata": {
            "household_rows": 3,
            "zero_weight_rows": 0,
            "declared_strata": [],
            "unmatched_zero_weight_rows": 0,
            "unmatched_household_examples": [],
            "ambiguous_zero_weight_rows": 0,
            "ambiguous_household_examples": [],
        },
        "uk_weight_ess": {
            **weights,
            "minimum_ess_fraction": data_contract._UK_MIN_ESS_FRACTION,
        },
        "uk_weight_ratio": {
            **weights,
            "maximum_max_to_median_ratio": data_contract._UK_MAX_TO_MEDIAN_WEIGHT_RATIO,
        },
        "uk_weights_audit": {
            "fits_checked": 1,
            "resolved_weight_kinds": {"fixture_fit": "design"},
            "unweighted_fits": [],
            "allowed_unweighted": [],
            "unused_allowed_unweighted": [],
        },
        "uk_export_surface": {
            "candidate_columns": 3,
            "reference_columns": 3,
            "missing_reference_columns": [],
            "unexpected_candidate_columns": [],
            "forbidden_candidate_columns": [],
        },
        "uk_target_surface": {
            "candidate_targets": 3,
            "reference_targets": 3,
            "extra_candidate_targets": [],
            "missing_reference_targets": [],
        },
        "uk_target_fit": {
            "targets_checked": 3,
            "max_abs_relative_error": data_contract._UK_MAX_TARGET_ABS_RELATIVE_ERROR,
            "failing_targets": {},
            **dated_exclusions,
        },
        "uk_aggregate_admin": {"anchors_checked": 3},
        "uk_calibration_aggregate_admin": {"anchors_checked": 3},
        "uk_input_mass_parity": {
            "candidate_name": "candidate",
            "reference_name": "reference",
            "relative_tolerance": data_contract._UK_INPUT_MASS_RELATIVE_TOLERANCE,
            "minimum_reference_total": (
                data_contract._UK_INPUT_MASS_MINIMUM_REFERENCE_TOTAL
            ),
            "maximum_relative_drop": data_contract._UK_INPUT_MASS_MAXIMUM_RELATIVE_DROP,
            "excess_drops": [],
            "columns_checked": 3,
            "columns_below_reference_floor": [],
            "candidate_only_columns": [],
            "worst_drifts": [],
            "unused_reviewed_exclusions": [],
            **dated_exclusions,
            "reference": data_contract._UK_INPUT_MASS_ACTIVE_REFERENCE,
            "reference_scope_note": "fixture reference",
            "reference_label": f"{reference_release}@{reference_build}",
            "reference_identity": {
                "filename": "fixture.h5",
                "revision": reference_build,
                "sha256": "d" * 64,
                "vintage": "fixture",
            },
        },
        "uk_support": {"columns_checked": 3},
    }


@dataclass(frozen=True)
class _GreenBinding:
    """Passes every entry of one gate, each with its own details and evidence.

    Rows are ``(parameters, details, evidence)``; an entry is found by its
    declared parameters, and entries that declare equal ones share a row.
    """

    name: str
    parameter_keys: frozenset[str]
    rows: tuple[tuple[Mapping[str, object], Mapping[str, object], object], ...]

    def _row(self, parameters):
        return next(row for row in self.rows if row[0] == parameters)

    def required_artifacts(self, parameters) -> frozenset[str]:
        return frozenset()

    def requires_frame(self, parameters) -> bool:
        return False

    def evaluate(self, context, parameters) -> GateResult:
        return GateResult(
            name=self.name, passed=True, details=dict(self._row(parameters)[1])
        )

    def evidence_payload(self, context, parameters) -> object | None:
        return self._row(parameters)[2]


def _green_uk_registry(gates: GatesManifest) -> dict[str, _GreenBinding]:
    from microcosm.build.uk_runtime.terminal_gates import (
        uk_default_degenerate_reviewed_exclusions,
    )

    details = _green_uk_details()
    # The checker pins the degenerate entry's evidence to the committed register.
    committed_register = {
        "exclusions_policy": "committed",
        "reviewed_exclusions": {
            name: record.policy_payload()
            for name, record in sorted(
                uk_default_degenerate_reviewed_exclusions().items()
            )
        },
    }
    rows: dict[str, list] = {}
    for entry in gates.gates:
        evidence = None
        if entry.id == "uk_degenerate_release_surface":
            evidence = committed_register
        elif entry.id in data_contract._UK_GATE_BATTERY_EVIDENCE_IDS:
            evidence = {"fixture_evidence": entry.id}
        rows.setdefault(entry.gate, []).append(
            (entry.parameters, details.get(entry.id, {}), evidence)
        )
    return {
        gate: _GreenBinding(
            name=gate,
            parameter_keys=frozenset(key for row in gate_rows for key in row[0]),
            rows=tuple(gate_rows),
        )
        for gate, gate_rows in rows.items()
    }


def _exact_record_count_gates() -> GatesManifest:
    """The check file as an exact-record-count release's one
    ``terminal_gates.json`` declares it: every stage but
    ``calibration.household_base``, ``national_feed.pin``,
    ``national_release.final`` and ``local_release.final``, which run
    outside the full build, and the promotion stages, which run when a build
    is promoted (2.1 · 5), and their entries."""

    gates = load_country_spec("uk").gates
    outside = _OUTSIDE_THE_FULL_BUILD | frozenset(gates.promotion_phases)
    return replace(
        gates,
        phases=tuple(stage for stage in gates.phases if stage not in outside),
        gates=tuple(entry for entry in gates.gates if entry.phase not in outside),
        promotion_phases=(),
    )


def _uk_run(
    tmp_path, gates: GatesManifest | None = None, **overrides
) -> GateBatteryRun:
    gates = load_country_spec("uk").gates if gates is None else gates
    conditions = uk_conditions_holding(gates)
    arguments = {
        "release_id": "populace-uk-2023-frs-k535080",
        "report_path": tmp_path / "terminal_gates.json",
        "release_candidate": False,
        "registry": UK_BINDINGS,
        # The check file's entries apply under these conditions, each stated
        # true, as a release's report states them; the digests don't depend
        # on their values (as release_certification._manifest_digests).
        **({"conditions": conditions} if conditions else {}),
        **overrides,
    }
    return GateBatteryRun(gates, **arguments)


class TestMirrorConstants:
    def test_executor_identity_mirrors(self) -> None:
        assert (
            data_contract._UK_GATE_BATTERY_SCHEMA_VERSION == GATE_BATTERY_SCHEMA_VERSION
        )
        assert (
            data_contract._UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION
            == GATE_BATTERY_ATTESTATION_SCHEMA_VERSION
        )
        assert data_contract._UK_GATE_BATTERY_PRODUCER == GATE_BATTERY_PRODUCER

    def test_vintage_pins_mirror_the_committed_spec(self, tmp_path) -> None:
        # The certification record's pins: the whole check file.
        payload = _uk_run(tmp_path / "whole").report_payload()
        assert data_contract._UK_CHECK_FILE_POLICY_SHA256 == payload["policy_sha256"]
        assert (
            data_contract._UK_CHECK_FILE_GATES_MANIFEST_SHA256
            == payload["gates_manifest_sha256"]
        )
        assert (
            data_contract._UK_CHECK_FILE_SPEC_FINGERPRINT == payload["spec_fingerprint"]
        )
        # The one-report check's pins: the stages an exact-record-count
        # release's terminal_gates.json declares (2.1 · 1).
        payload = _uk_run(
            tmp_path / "exact", gates=_exact_record_count_gates()
        ).report_payload()
        assert data_contract._UK_GATE_BATTERY_POLICY_SHA256 == payload["policy_sha256"]
        assert (
            data_contract._UK_GATE_BATTERY_GATES_MANIFEST_SHA256
            == payload["gates_manifest_sha256"]
        )
        assert (
            data_contract._UK_GATE_BATTERY_SPEC_FINGERPRINT
            == payload["spec_fingerprint"]
        )

    def test_entry_membership_mirrors_the_committed_spec(self) -> None:
        from microcosm.build.uk_runtime.full_gates import uk_full_gate_manifest

        spec = load_country_spec("uk")
        assert data_contract._UK_CHECK_FILE_ENTRY_IDS == {
            entry.id for entry in spec.gates.gates
        }
        assert data_contract._UK_GATE_BATTERY_ENTRY_IDS == {
            entry.id for entry in uk_full_gate_manifest().gates
        }
        assert set(data_contract._UK_GATE_BATTERY_ENTRY_LEGACY_NAMES) <= {
            entry.id for entry in spec.gates.gates
        }

    def test_entry_metadata_mirrors_the_committed_spec(self) -> None:
        # The verifier pins each entry's gate, phase, and criticality, and
        # refuses not_applicable outright; all three restate the spec exactly.
        spec = load_country_spec("uk")
        assert not set(data_contract._UK_GATE_BATTERY_ENTRY_GATES) & set(
            data_contract._UK_CHECK_FILE_ENTRY_GATES
        )
        assert {
            **data_contract._UK_GATE_BATTERY_ENTRY_GATES,
            **data_contract._UK_CHECK_FILE_ENTRY_GATES,
        } == {entry.id: (entry.gate, entry.phase) for entry in spec.gates.gates}
        assert data_contract._UK_GATE_BATTERY_DIAGNOSTIC_IDS == {
            entry.id for entry in spec.gates.gates if entry.criticality == "diagnostic"
        }
        assert all(entry.not_applicable is None for entry in spec.gates.gates)

    def test_evidence_ids_are_the_entries_whose_binding_attests_evidence(
        self,
    ) -> None:
        # The verifier accepts an evidence_sha256 only under these ids: every
        # entry whose binding has an evidence hook, except uk_target_surface,
        # whose hook attests nothing for its empty parameters. Every
        # stage receipt entry is among them: each receipt check's binding
        # (UKStageReceiptBinding) attests its stage's receipt.
        spec = load_country_spec("uk")
        entries = {entry.id: entry for entry in spec.gates.gates}
        hooked = {
            entry_id
            for entry_id, entry in entries.items()
            if isinstance(UK_BINDINGS[entry.gate], UKStageReceiptBinding)
            or UK_BINDINGS[entry.gate].evidence is not None
        }
        silent = entries["uk_target_surface"]
        assert silent.id in hooked
        assert (
            UK_BINDINGS[silent.gate].evidence_payload(
                EvidenceContext(), silent.parameters
            )
            is None
        )
        assert data_contract._UK_GATE_BATTERY_EVIDENCE_IDS == hooked - {silent.id}
        assert {
            entry_id
            for entry_id, entry in entries.items()
            if entry.gate in {f"uk_stage_{check}" for check in UK_STAGE_RECEIPT_CHECKS}
        } <= data_contract._UK_GATE_BATTERY_EVIDENCE_IDS

    def test_outcome_envelope_mirrors_the_producer_construction_invariants(
        self,
    ) -> None:
        # The schema-5 checker's per-status envelope (passed -> no failures,
        # no reason; failed -> named failures, no reason; excused statuses ->
        # no failures, empty details, a non-empty reason) is a hand-mirror of
        # these construction invariants and of to_payload's emission shape.
        # Hold it to actually constructed instances so a producer change
        # breaks this test, not a release assembly.
        entry = load_country_spec("uk").gates.gates[0]

        with pytest.raises(ValueError, match="cannot pass with failures"):
            GateResult(name=entry.gate, passed=True, failures=("caveat",))
        with pytest.raises(ValueError, match="cannot fail without naming"):
            GateResult(name=entry.gate, passed=False)
        with pytest.raises(ValueError, match="requires a reason"):
            GateOutcome(entry=entry, status=GateStatus.EVIDENCE_ABSENT)
        with pytest.raises(ValueError, match="requires a reason"):
            GateOutcome(entry=entry, status=GateStatus.NOT_APPLICABLE)

        passed = GateOutcome(
            entry=entry,
            status=GateStatus.PASSED,
            result=GateResult(name=entry.gate, passed=True),
        ).to_payload()
        assert passed["failures"] == []
        assert passed["reason"] is None
        failed = GateOutcome(
            entry=entry,
            status=GateStatus.FAILED,
            result=GateResult(
                name=entry.gate, passed=False, failures=("named failure",)
            ),
        ).to_payload()
        assert failed["failures"] == ["named failure"]
        assert failed["reason"] is None
        absent = GateOutcome(
            entry=entry,
            status=GateStatus.EVIDENCE_ABSENT,
            reason="missing evidence: fixture",
        ).to_payload()
        assert absent["failures"] == []
        assert absent["details"] == {}
        assert absent["reason"] == "missing evidence: fixture"

    def test_degenerate_evidence_pin_mirrors_the_committed_register(self) -> None:
        from microcosm.build.gate_battery import _canonical_sha256
        from microcosm.build.uk_runtime.terminal_gates import (
            uk_default_degenerate_reviewed_exclusions,
        )

        records = uk_default_degenerate_reviewed_exclusions()
        payload = {
            "exclusions_policy": "committed",
            "reviewed_exclusions": {
                name: record.policy_payload()
                for name, record in sorted(records.items())
            },
        }
        assert data_contract._UK_GATE_BATTERY_DEGENERATE_EVIDENCE_SHA256 == (
            _canonical_sha256(payload)
        )

    def test_the_input_mass_evidence_is_not_pinned(self) -> None:
        """Its digest covers the reference build's own totals, which change
        with every cut (microcosm#1095); the report names the build."""

        assert not hasattr(data_contract, "_UK_GATE_BATTERY_INPUT_MASS_EVIDENCE_SHA256")
        assert not hasattr(data_contract, "_UK_INPUT_MASS_REFERENCE_EVIDENCE_SHA256")

    def test_numeric_threshold_mirrors_match_the_committed_spec(self) -> None:
        spec = load_country_spec("uk")
        params = {entry.id: entry.parameters for entry in spec.gates.gates}
        input_mass = params["uk_input_mass_parity"]
        reference = input_mass["reference"]

        assert (
            data_contract._UK_MAX_TO_MEDIAN_WEIGHT_RATIO
            == (params["uk_weight_ratio"]["maximum_max_to_median_ratio"])
        )
        assert (
            data_contract._UK_MIN_ESS_FRACTION
            == (params["uk_weight_ess"]["minimum_ess_fraction"])
        )
        assert (
            data_contract._UK_MAX_TARGET_ABS_RELATIVE_ERROR
            == (params["uk_target_fit"]["max_abs_relative_error"])
        )
        assert data_contract._UK_INPUT_MASS_ACTIVE_REFERENCE == reference
        assert input_mass["reference_registry"][reference]["kind"] == "current_build"
        assert input_mass["reviewed_exclusions_resource"] == (
            UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
        )
        assert (
            data_contract._UK_INPUT_MASS_RELATIVE_TOLERANCE
            == (input_mass["relative_tolerance"])
        )
        assert (
            data_contract._UK_INPUT_MASS_MINIMUM_REFERENCE_TOTAL
            == (input_mass["minimum_reference_total"])
        )
        expected_registry = {
            name: descriptor.spec_payload()
            for name, descriptor in UK_INPUT_MASS_REFERENCE_REGISTRY.items()
        }
        assert input_mass["reference_registry"] == expected_registry


class TestProducerRoundTrip:
    """A real executor report against the real verifier.

    The report is produced unarmed (no build evidence), so verdict-driven
    refusals are expected; what must NOT appear is any identity or pin
    failure — those would mean a mirror drifted from the producer.
    """

    MIRROR_DRIFT_NEEDLES = (
        "policy_sha256 does not match",
        "gates_manifest_sha256 does not match",
        "spec_fingerprint does not match",
        "producer must name",
        "gate_outcomes_sha256 does not match",
        "exactly the declared UK entry ids",
        "(schema 5) must contain exactly",
        "attestation must contain exactly",
    )

    def test_the_outcome_digest_is_reproducible_across_the_shards(
        self, tmp_path
    ) -> None:
        run = _uk_run(tmp_path)
        for stage in load_country_spec("uk").gates.phases:
            run.run_phase(stage, EvidenceContext())
        report = json.loads((tmp_path / "terminal_gates.json").read_text())

        recomputed = hashlib.sha256(
            data_contract._canonical_json_bytes(report["gates"])
        ).hexdigest()
        assert recomputed == report["attestation"]["gate_outcomes_sha256"], (
            "the data shard's canonical JSON must reproduce the producer's "
            "outcome digest"
        )

    def test_a_real_report_survives_every_mirror_check(self, tmp_path) -> None:
        gates = _exact_record_count_gates()
        run = _uk_run(
            tmp_path,
            gates=gates,
            release_candidate=True,
            release_evidence={"calibration_diagnostics_sha256": "c" * 64},
        )
        for stage in gates.phases:
            run.run_phase(stage, EvidenceContext())
        report = json.loads((tmp_path / "terminal_gates.json").read_text())

        failures: list[str] = []
        data_contract._check_uk_gate_battery_report(
            report,
            release_id="populace-uk-2023-frs-k535080",
            calibration_diagnostics_sha256="c" * 64,
            build_manifest=None,
            calibration_diagnostics=None,
            failures=failures,
        )
        # Unarmed evidence: every blocking entry is a named gap, so verdict
        # refusals are the honest outcome. Mirror drift is not.
        assert failures, "an unarmed candidate report cannot verify clean"
        drifted = [
            line
            for line in failures
            if any(needle in line for needle in self.MIRROR_DRIFT_NEEDLES)
        ]
        assert drifted == [], drifted

    def test_a_green_report_from_the_executor_passes_the_checker(
        self, tmp_path
    ) -> None:
        """The checker accepts, with no failure at all, what the executor writes.

        Every UK entry passes with details shaped as the checker reads them,
        so any failure is a drift between the report the executor writes and
        the one the checker expects, such as the ``synthetic_smoke`` field the
        test above missed.
        """

        gates = _exact_record_count_gates()
        run = _uk_run(
            tmp_path,
            gates=gates,
            release_candidate=True,
            registry=_green_uk_registry(gates),
            release_evidence={"calibration_diagnostics_sha256": "c" * 64},
        )
        for phase in gates.phases:
            run.run_phase(phase, EvidenceContext())
            assert run.enforce(phase, mode=BlockingMode.BLOCKS_ARTIFACT) is False
        report = json.loads((tmp_path / "terminal_gates.json").read_text())
        assert report["shippable"] is True
        assert report["synthetic_smoke"] is False

        failures: list[str] = []
        data_contract._check_uk_gate_battery_report(
            report,
            release_id="populace-uk-2023-frs-k535080",
            calibration_diagnostics_sha256="c" * 64,
            build_manifest=None,
            calibration_diagnostics={"targets": [{}, {}, {}]},
            failures=failures,
        )
        assert failures == []


class TestRunPolicyRoundTrip:
    """The verifier reads a run's conditions and waivers as the executor
    writes them, and ships a waived failure exactly when the executor does."""

    def _report(self, tmp_path, binding: FunctionBinding) -> dict:
        gates = GatesManifest.from_mapping(
            {
                "version": 1,
                "country": "xx",
                "policy": "run policy round trip",
                "stages": [{"name": "build.end"}],
                "checks": [
                    {
                        "id": "xx_waived",
                        "check": "exported_nonzero",
                        "stage": "build.end",
                        "criticality": "release_blocking",
                        "waivable": True,
                    },
                    {
                        "id": "xx_exact_k",
                        "check": "support",
                        "stage": "build.end",
                        "criticality": "release_blocking",
                        "applies_when": {
                            "condition": "exact_k",
                            "otherwise": "the exact-k arm only",
                        },
                    },
                ],
            }
        )
        run = GateBatteryRun(
            gates,
            release_id="xx-run-policy",
            report_path=tmp_path / "report.json",
            release_candidate=True,
            registry={"exported_nonzero": binding},
            conditions={"exact_k": False},
            waivers={"xx_waived": ["--allow-x"]},
        )
        run.run_phase("build.end", EvidenceContext())
        return json.loads((tmp_path / "report.json").read_text())

    @pytest.mark.parametrize("measured", [True, False])
    def test_a_waived_failure_ships_on_both_sides_or_on_neither(
        self, tmp_path, measured
    ) -> None:
        def unattestable(context, parameters) -> object:
            raise RuntimeError("cannot attest")

        report = self._report(
            tmp_path,
            FunctionBinding(
                name="exported_nonzero",
                gate=lambda: GateResult(
                    name="exported_nonzero", passed=False, failures=("measured",)
                ),
                evidence=None if measured else unattestable,
            ),
        )
        run_policy = data_contract._UK_GATE_BATTERY_RUN_POLICY_FIELDS
        assert run_policy <= set(report)
        assert run_policy <= set(report["attestation"])

        failures: list[str] = []
        waived = data_contract._check_uk_gate_battery_run_policy(
            report, gates=report["gates"], file="report.json", failures=failures
        )
        assert failures == []
        assert waived == {"xx_waived"}
        outcome = report["gates"]["xx_waived"]
        assert outcome["status"] == "failed"
        assert report["shippable"] is measured
        assert (
            data_contract._uk_gate_battery_entry_ships(outcome, waived=True) is measured
        )


class TestCertificationMirrors:
    """The data shard's certification mirrors track the build shard."""

    def test_part_scopes_mirror_the_check_file_parts(self) -> None:
        from microcosm.build.uk_runtime.release_certification import (
            _CERTIFICATION_PARTS,
            _uk_part,
        )

        for part_name, spec in _CERTIFICATION_PARTS.items():
            live = _uk_part(str(spec["part"]))
            assert data_contract._UK_CERTIFICATION_PART_SCOPES[part_name] == (
                frozenset(entry.id for entry in live.gates)
            ), part_name
        assert not hasattr(data_contract, "_UK_CERTIFICATION_SHARED_GATE_IDS")
        # microcosm#1240: the two report-only high-value homes gates sit
        # outside certification beside the local battery: the local and
        # local_diagnostic parts; so do the local-area candidate's release
        # checks (local_release). The certifier's own checks are decided in
        # their own part file (2.1 · 1): the national_release part. So is the
        # national build's feed pin (2.1 · 4): the national_feed part.
        assert data_contract._UK_CERTIFICATION_EXCLUDED_GATE_IDS == frozenset(
            entry.id
            for part in (
                "local",
                "local_diagnostic",
                "local_release",
                "national_release",
                "national_feed",
                "national_promotion",
                "local_promotion",
            )
            for entry in _uk_part(part).gates
        )

    def test_the_stage_lists_mirror_the_check_file(self) -> None:
        """The record's stage list is the check file's; the one-report check
        of a full ``terminal_gates.json`` keeps the full manifest's."""
        from microcosm.build.uk_runtime.full_gates import uk_full_gate_manifest

        assert data_contract._UK_CHECK_FILE_STAGES == tuple(
            load_country_spec("uk").gates.phases
        )
        assert data_contract._UK_GATE_BATTERY_PHASES == tuple(
            uk_full_gate_manifest().phases
        )
        assert not {
            "calibration.household_base",
            "national_feed.pin",
            "national_release.final",
        } & set(data_contract._UK_GATE_BATTERY_PHASES)
        # The promotion stages (2.1 · 5, and 3.1 · 1's provenance stages) are
        # the check file's last four, and a full report leaves them out: no
        # build runs them.
        assert data_contract._UK_CHECK_FILE_STAGES[-4:] == (
            "national_promotion.provenance",
            "national_promotion.current_build",
            "local_promotion.provenance",
            "local_promotion.current_build",
        )
        assert not {
            "national_promotion.provenance",
            "national_promotion.current_build",
            "local_promotion.provenance",
            "local_promotion.current_build",
        } & set(data_contract._UK_GATE_BATTERY_PHASES)

    def test_part_digests_mirror_the_live_part_manifests(self) -> None:
        from microcosm.build.uk_runtime.release_certification import (
            _CERTIFICATION_PARTS,
            _part_digests,
            _uk_part,
        )

        for part_name, spec in _CERTIFICATION_PARTS.items():
            live = _part_digests(str(spec["part"]))
            mirrored = data_contract._UK_CERTIFICATION_PART_DIGESTS[part_name]
            assert (
                mirrored["gates_manifest_sha256"] == (live["gates_manifest_sha256"])
            ), part_name
            assert mirrored["policy_sha256"] == live["policy_sha256"], part_name
            assert list(data_contract._UK_CERTIFICATION_PART_PHASES[part_name]) == list(
                _uk_part(str(spec["part"])).phases
            )

    def test_certification_identity_mirrors(self) -> None:
        from microcosm.build.uk_runtime import release_certification

        assert data_contract._UK_RELEASE_CERTIFICATION_SCHEMA_VERSION == (
            release_certification.UK_RELEASE_CERTIFICATION_SCHEMA_VERSION
        )
        assert data_contract._UK_RELEASE_CERTIFICATION_KIND == (
            release_certification.UK_RELEASE_CERTIFICATION_KIND
        )

    def test_national_release_id_mirrors_the_build_shard(self) -> None:
        from microcosm.build.uk_runtime.release_identity import (
            UK_NATIONAL_RELEASE_ID,
        )

        assert data_contract._UK_NATIONAL_RELEASE_ID == UK_NATIONAL_RELEASE_ID

    def test_since_baseline_record_mirrors_the_build_shard(self) -> None:
        """Round 2 of the review of microcosm#1574: where the national chain
        starts, and why a column leaves it."""

        from microcosm.build.uk_runtime.cut_reference import (
            UK_NATIONAL_SINCE_BASELINE_ORIGIN,
        )
        from microcosm.build.uk_runtime.weighted_integrity import (
            UK_SINCE_BASELINE_LEFT_REASONS,
        )

        assert data_contract._UK_NATIONAL_SINCE_BASELINE_ORIGIN == (
            UK_NATIONAL_SINCE_BASELINE_ORIGIN
        )
        assert data_contract._UK_SINCE_BASELINE_LEFT_REASONS == (
            UK_SINCE_BASELINE_LEFT_REASONS
        )


class TestDenseLineMirrors:
    """The dense joint line's contract mirrors (microcosm#762 A18)."""

    def test_release_id_mirrors_the_build_shard(self) -> None:
        from microcosm.build.uk_runtime.release_identity import UK_DENSE_RELEASE_ID

        assert data_contract._UK_DENSE_RELEASE_ID == UK_DENSE_RELEASE_ID
        # Its builds publish into their own folders, with no tag to match.
        assert data_contract.publishes_to_build_folder(UK_DENSE_RELEASE_ID)
        assert not hasattr(data_contract, "_UK_DENSE_CUT_TAG_RE")

    def test_dataset_filename_mirrors_the_assembler(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "assemble_uk_dense_release_dir",
            _TEST_PATHS.repository / "tools" / "assemble_uk_dense_release_dir.py",
        )
        assembler = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(assembler)
        from microcosm.data.registry import REGISTRY

        assert data_contract._UK_DENSE_DATASET_FILENAME == assembler._DATASET_FILENAME
        # The reader's leg: the registry's dense variant must name the file
        # the assembler mints and the contract reads (the #900 class).
        assert REGISTRY[("uk", 2025, "dense")].filename == assembler._DATASET_FILENAME
        assert (
            data_contract._UK_DENSE_DATASET_FILENAME == "microcosm_uk_2024_25_dense.h5"
        )

    def test_entry_ids_mirror_the_local_part(self) -> None:
        from microcosm.build.uk_runtime.release_certification import _uk_part

        assert data_contract._UK_DENSE_GATE_ENTRY_IDS == frozenset(
            entry.id for entry in _uk_part("local").gates
        )
        assert data_contract._UK_DENSE_RELEASE_BLOCKING_IDS == (
            data_contract._UK_DENSE_GATE_ENTRY_IDS
        )

    def test_part_digests_mirror_the_live_local_part(self) -> None:
        from microcosm.build.uk_runtime.release_certification import (
            _part_digests,
            _uk_part,
        )
        from microcosm.build.uk_runtime.rowwise_posture import (
            UK_ROWWISE_DENSE_POSTURE,
        )

        assert UK_ROWWISE_DENSE_POSTURE.gate_part == "local"
        assert data_contract._UK_DENSE_GATE_PHASES == _uk_part("local").phases
        live = _part_digests("local")
        for field, mirrored in data_contract._UK_DENSE_GATE_DIGESTS.items():
            assert mirrored == live[field], field


class TestScopedReportCanonicalForm:
    """A finalized scoped report verifies under the contract (#762 R17)."""

    def test_finalized_report_with_integral_float_verifies(self) -> None:
        import copy

        from microcosm.build.gate_battery import _canonical_sha256
        from microcosm.build.uk_runtime.calibration_run import (
            finalize_uk_scoped_gate_report,
        )

        gates = {}
        for entry_id in sorted(data_contract._UK_DENSE_GATE_ENTRY_IDS):
            blocking = entry_id in data_contract._UK_DENSE_RELEASE_BLOCKING_IDS
            gates[entry_id] = {
                "gate": entry_id.removeprefix("uk_local_"),
                "phase": "local.end",
                "criticality": "release_blocking" if blocking else "diagnostic",
                "status": "passed",
                "failures": [],
                # The integral float that separates the Logbook canonical
                # form (50) from the gate battery's (50.0).
                "details": {"floors": {"minimum_effective_sample_size": 50.0}},
                "reason": None,
            }
        attestation = {
            "schema_version": data_contract._UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION,
            "producer": data_contract._UK_GATE_BATTERY_PRODUCER,
            "country": "uk",
            "release_id": "uk-local-candidate-f100-s42-20260903T160005Z-e39715fc",
            "release_candidate": True,
            "spec_fingerprint": data_contract._UK_DENSE_GATE_DIGESTS[
                "spec_fingerprint"
            ],
            "gates_manifest_sha256": data_contract._UK_DENSE_GATE_DIGESTS[
                "gates_manifest_sha256"
            ],
            "policy_sha256": data_contract._UK_DENSE_GATE_DIGESTS["policy_sha256"],
            "phases": ["local.end"],
            "phases_evaluated": ["local.end"],
            "blocked_at_phase": None,
            "release_evidence": {},
            "evidence_sha256": {},
            "gate_outcomes_sha256": _canonical_sha256(gates),
        }
        payload = {
            "schema_version": data_contract._UK_GATE_BATTERY_SCHEMA_VERSION,
            "country": "uk",
            "release_id": attestation["release_id"],
            "release_candidate": True,
            "spec_fingerprint": attestation["spec_fingerprint"],
            "gates_manifest_sha256": attestation["gates_manifest_sha256"],
            "phases": ["local.end"],
            "phases_evaluated": ["local.end"],
            "blocked_at_phase": None,
            "shippable": True,
            "gates": gates,
            "policy_sha256": attestation["policy_sha256"],
            "release_evidence": {},
            "evidence_sha256": {},
            "attestation": attestation,
        }
        finalize_uk_scoped_gate_report(
            payload,
            posture="local_candidate",
            aggregate_admin_measurement=None,
        )
        # Round-trip through JSON exactly as the driver persists it.
        persisted = json.loads(json.dumps(payload, sort_keys=True))
        assert persisted["posture"] == "local_candidate"
        failures: list[str] = []
        data_contract._check_uk_dense_gate_report(persisted, failures=failures)
        assert failures == [], failures
        tampered = copy.deepcopy(persisted)
        next(iter(tampered["gates"].values()))["details"]["floors"][
            "minimum_effective_sample_size"
        ] = 49.0
        failures = []
        data_contract._check_uk_dense_gate_report(tampered, failures=failures)
        assert any("gate_outcomes_sha256 does not match" in f for f in failures)


def test_dense_incumbent_surface_inventory_and_limits_match_build_sources():
    from microcosm.build.uk_runtime.incumbent_surface_evaluation import (
        load_incumbent_local_fixture,
        load_incumbent_national_fixture,
    )

    for grain, fixture in (
        ("national", load_incumbent_national_fixture()),
        ("local", load_incumbent_local_fixture()),
    ):
        rows = []
        for row in fixture["rows"]:
            item = {
                "incumbent_name": row["name"],
                "incumbent_target": float(row["value"]),
            }
            item.update(
                {"family": row["family"]}
                if grain == "national"
                else {
                    "area_type": row["area_type"],
                    "geography_id": row["geography_id"],
                    "incumbent_metric": row["metric"],
                }
            )
            rows.append(item)
        expected = {
            "rows": len(rows),
            "sha256": data_contract._canonical_sha256(
                sorted(rows, key=lambda r: r["incumbent_name"])
            ),
        }
        assert expected == data_contract._UK_DENSE_SURFACE_INVENTORIES[grain]
    params = {g.id: g.parameters for g in load_country_spec("uk").gates.gates}
    limits = dict(params["uk_local_per_family_fit"])
    limits["max_abs_relative_error"] = params["uk_local_target_fit"][
        "max_abs_relative_error"
    ]
    from inspect import signature

    from microcosm.build.gates import per_family_fit_gate

    limits["min_family_size"] = (
        signature(per_family_fit_gate).parameters["min_family_size"].default
    )
    assert data_contract._UK_DENSE_SURFACE_LIMITS == limits


class TestCheckResultsMirrors:
    """The contract's copies of the check files' part names and of the check
    runner's check-file path, and the diagnostics package's release-candidacy
    parts, held to the build package (tracker task 2.1 · 6)."""

    @staticmethod
    def _country(release: str) -> str:
        return release.split("-")[1]

    def test_the_contract_s_manifest_parts_are_build_parts_of_the_check_files(
        self,
    ) -> None:
        from microcosm.build.gate_battery import part_manifest

        assert set(data_contract._BUILD_MANIFEST_CHECK_PARTS) == {
            ("microcosm-us-2024-national", None),
            ("microcosm-us-2024-national", "source_enrichment"),
            ("microcosm-us-2024-receipt-donor", "source_enrichment"),
            ("microcosm-us-2024-local", None),
            ("microcosm-uk-2024-25-national", None),
            ("microcosm-uk-2024-25-dense", None),
            ("microcosm-be-2025-national", None),
            ("microcosm-be-2026-national", None),
        }
        for (release, _), parts in data_contract._BUILD_MANIFEST_CHECK_PARTS.items():
            gates = load_country_spec(self._country(release)).gates
            for part in parts:
                # part_manifest raises ValueError for a part the file lacks.
                assert part_manifest(gates, part).promotion_phases == (), (
                    release,
                    part,
                )

    def test_the_contract_s_promotion_parts_mirror_the_check_files(self) -> None:
        for country in ("us", "uk"):
            gates = load_country_spec(country).gates
            promotion_parts = {
                stage.split(".", 1)[0] for stage in gates.promotion_phases
            }
            assert data_contract._PROMOTION_CHECK_PARTS == promotion_parts, country
        # BE publishes no local-area release.
        assert {
            stage.split(".", 1)[0]
            for stage in load_country_spec("be").gates.promotion_phases
        } == {"national_promotion"}

    def test_the_contract_s_check_file_path_mirrors_the_runner(self) -> None:
        from microcosm.build.check_run import checks_file_record

        for country in ("us", "uk", "be"):
            assert (
                data_contract._CHECKS_FILE_PATH.format(country=country)
                == (checks_file_record(country)["path"])
            ), country

    @staticmethod
    def _tool_constant(tool: str, name: str) -> object:
        """The literal a tool assigns to ``name`` at its top level, read from
        its source: the tools import the engine, so the test does not."""

        source = (REPOSITORY_ROOT / "tools" / tool).read_text(encoding="utf-8")
        (value,) = [
            node.value
            for node in ast.parse(source).body
            if isinstance(node, ast.Assign)
            and [ast.unparse(target) for target in node.targets] == [name]
        ]
        return ast.literal_eval(value)

    def test_the_contract_s_manifest_parts_are_the_parts_each_writer_records(
        self,
    ) -> None:
        preflight = "preflight_uk_local_release_candidate.py"
        us_national = "build_us_fiscal_refresh_release.py"
        from microcosm.build import spec_release_assembly

        # Both source-enrichment tools record the part their shared end
        # runs (tracker task 3.1 · 10).
        from microcosm.build.us_runtime.source_enrichment_publication import (
            SOURCE_ENRICHMENT_PART,
        )

        written = {
            ("microcosm-us-2024-national", None): (
                self._tool_constant(us_national, "US_NATIONAL_PART"),
                self._tool_constant(us_national, "US_NATIONAL_RELEASE_PART"),
            ),
            ("microcosm-us-2024-national", "source_enrichment"): (
                SOURCE_ENRICHMENT_PART,
            ),
            ("microcosm-us-2024-receipt-donor", "source_enrichment"): (
                SOURCE_ENRICHMENT_PART,
            ),
            ("microcosm-us-2024-local", None): (
                self._tool_constant("build_us_acs_local_release.py", "US_LOCAL_PART"),
            ),
            ("microcosm-uk-2024-25-national", None): self._tool_constant(
                "certify_build.py", "UK_NATIONAL_BUILD_MANIFEST_PARTS"
            ),
            ("microcosm-uk-2024-25-dense", None): (
                *self._tool_constant(preflight, "BUILD_CHECK_PARTS"),
                self._tool_constant(preflight, "LOCAL_RELEASE_PART"),
            ),
            **{
                (release, None): (
                    spec_release_assembly.BUILD_PART,
                    spec_release_assembly.RELEASE_PART,
                )
                for release in data_contract.BE_RELEASES
            },
        }

        assert dict(data_contract._BUILD_MANIFEST_CHECK_PARTS) == written

    def test_the_contract_s_source_enrichment_release_type_mirrors_its_module(
        self,
    ) -> None:
        from microcosm.data.source_enrichment import SOURCE_ENRICHMENT_RELEASE_TYPE

        assert data_contract._SOURCE_ENRICHMENT_RELEASE_TYPE == (
            SOURCE_ENRICHMENT_RELEASE_TYPE
        )

    def test_the_contract_s_check_results_file_name_mirrors_the_runner(
        self,
    ) -> None:
        from microcosm.build.check_run import CHECK_RESULTS_FILENAME

        assert data_contract._CHECK_RESULTS_FILE == CHECK_RESULTS_FILENAME

    def test_the_release_candidacy_parts_are_build_parts_of_the_check_files(
        self,
    ) -> None:
        from microcosm.diagnostics import RELEASE_CANDIDACY_PARTS

        assert set(RELEASE_CANDIDACY_PARTS) == set(
            data_contract._BUILD_MANIFEST_CHECK_PARTS
        )
        for key, part in RELEASE_CANDIDACY_PARTS.items():
            assert part in data_contract._BUILD_MANIFEST_CHECK_PARTS[key], key
