"""The UK verification report's composer: its results and its refusals."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime import release_certification
from microcosm.build.uk_runtime.calibration_run import (
    UK_CALIBRATION_GATE_SCOPE,
    UK_LOCAL_DIAGNOSTIC_GATE_SCOPE,
    UK_LOCAL_GATE_SCOPE,
    UK_NATIONAL_GATE_SCOPE,
    UK_SHARED_GATE_IDS,
    UK_SPINE_GATE_SCOPE,
)
from microcosm.build.uk_runtime.cgt_projection import UK_CGT_PROJECTION_PINS_ENGINE
from microcosm.build.uk_runtime.release_certification import (
    UKReleaseCertificationError,
    compose_uk_verification_report,
    rehydrate_uk_fit_weight_records,
    run_uk_release_cut_battery,
    uk_release_cut_scope_exclusions,
)
from microcosm.data.verification_report import (
    VERIFICATION_REPORT_COUNTRY_PART_FIELDS,
    VERIFICATION_REPORT_FIELDS,
    verified_for_release,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_fixture_module():
    path = _TEST_PATHS.tests / "uk_certification_fixtures.py"
    spec = importlib.util.spec_from_file_location("uk_certification_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_FIXTURES = _load_fixture_module()
_green_certification_inputs_fixture = _FIXTURES.green_certification_inputs
green_score_receipt = _FIXTURES.green_score_receipt
GREEN_REFERENCE_RECORD = _FIXTURES.GREEN_REFERENCE_RECORD
GREEN_REFERENCE_LABEL = _FIXTURES.GREEN_REFERENCE_LABEL
_sha = _FIXTURES.sha256
_stub_registry = _FIXTURES.stub_registry

_SHARED_FIXTURES = (_green_certification_inputs_fixture,)


def test_scope_exclusions_cover_every_non_national_gate():
    exclusions = uk_release_cut_scope_exclusions()
    declared = {entry.id for entry in load_country_spec("uk").gates.gates}
    assert set(exclusions) | set(UK_NATIONAL_GATE_SCOPE) == declared
    assert not set(exclusions) & set(UK_NATIONAL_GATE_SCOPE)
    assert all(exclusions.values())


def test_rehydrate_fit_weight_records():
    assert rehydrate_uk_fit_weight_records({}) is None
    records = rehydrate_uk_fit_weight_records(
        {
            "fit_weight_records": {
                "was_wealth": [
                    {
                        "fit_name": "uk_was_2018_20_wealth:savings",
                        "weight_kind": "design",
                    }
                ],
            }
        }
    )
    assert [(r.fit_name, r.weight_kind) for r in records] == [
        ("uk_was_2018_20_wealth:savings", "design")
    ]
    # A fitting stage that recorded nothing coerces the whole artifact to
    # (), which the weights-audit binding fails — never a vacuous pass.
    assert (
        rehydrate_uk_fit_weight_records({"fit_weight_records": {"was_wealth": []}})
        == ()
    )
    # A malformed block is corruption, not an empty audit: it raises rather
    # than degrading to (), keeping "no weights" and "weights we could not
    # read" distinguishable.
    with pytest.raises(UKReleaseCertificationError, match="unreadable block"):
        rehydrate_uk_fit_weight_records(
            {"fit_weight_records": {"was_wealth": "not-a-list"}}
        )
    with pytest.raises(UKReleaseCertificationError, match="malformed record"):
        rehydrate_uk_fit_weight_records(
            {"fit_weight_records": {"was_wealth": [{"fit_name": "x"}]}}
        )
    with pytest.raises(UKReleaseCertificationError, match="malformed record"):
        rehydrate_uk_fit_weight_records(
            {"fit_weight_records": {"was_wealth": ["not-a-mapping"]}}
        )


def test_parity_evidence_refuses_bare_name_grain():
    # Both parity sides share the name@period grain; a diagnostics row
    # missing the period label refuses loudly instead of silently falling
    # out of the comparison.
    from microcosm.build.uk_runtime.release_certification import (
        uk_release_parity_evidence,
    )

    class _Frame:
        entities = ()

        def table(self, entity):  # pragma: no cover - never reached
            raise AssertionError

    class _Registry:
        specs = ()

    with pytest.raises(UKReleaseCertificationError, match="name@period"):
        uk_release_parity_evidence(
            _Frame(),
            diagnostics_targets=[{"name": "dwp.uc.households", "relative_error": 0.1}],
            reference_registry=_Registry(),
        )
    evidence = uk_release_parity_evidence(
        _Frame(),
        diagnostics_targets=[{"name": "dwp.uc.households@2025", "relative_error": 0.1}],
        reference_registry=_Registry(),
    )
    # The export-surface gate reads the reference's columns from the cut's
    # reference surface itself (microcosm#1095).
    assert not hasattr(evidence, "reference_columns")
    assert evidence.candidate_targets == {"dwp.uc.households@2025"}
    assert evidence.target_relative_errors == {"dwp.uc.households@2025": 0.1}
    # A run built before María's ruling of 2026-10-26 dropped the withholding
    # left a thin row's figures blank; the fit gate judges every row, so such
    # a run is refused rather than certified without the row.
    thin = "dwp.uc.payment_distribution_single_thin@2025"
    with pytest.raises(UKReleaseCertificationError, match="withholds its model"):
        uk_release_parity_evidence(
            _Frame(),
            diagnostics_targets=[
                {"name": "dwp.uc.households@2025", "relative_error": 0.1},
                {
                    "name": thin,
                    "relative_error": None,
                    "metadata": {"model_figures_withheld": "model figures withheld"},
                },
            ],
            reference_registry=_Registry(),
        )


def test_compose_green_certification(green_certification_inputs):
    certification = compose_uk_verification_report(**green_certification_inputs)
    assert verified_for_release(certification)
    assert certification["kind"] == "microcosm_verification_report"
    assert certification["groups"] == {
        "build": {"mode": "enforce", "verdict": "passed"},
        "promotion": {"mode": "enforce", "verdict": "no_checks"},
    }
    # The record names the reform validation the certification checked.
    validation = green_certification_inputs["reform_validation_path"]
    assert certification["reform_validation"] == {
        "filename": "reform_validation.json",
        "sha256": _sha(validation),
    }
    uk_part = certification["uk"]
    assert set(uk_part["parts"]) == {"spine", "calibration_seam", "release_cut"}
    declared = {entry.id for entry in load_country_spec("uk").gates.gates}
    union = set()
    for part in uk_part["parts"].values():
        union.update(part["entry_ids"])
    assert union | set(uk_part["spec"]["certification_excluded_gate_ids"]) == (declared)
    assert uk_part["spec"]["certification_excluded_gate_ids"] == sorted(
        set(UK_LOCAL_GATE_SCOPE) | set(UK_LOCAL_DIAGNOSTIC_GATE_SCOPE)
    )
    assert uk_part["spec"]["shared_gate_ids"] == sorted(UK_SHARED_GATE_IDS)
    assert uk_part["doctrine"]["overrides"] == {
        "epochs": {"default": 256, "effective": 1500}
    }
    written = json.loads(
        green_certification_inputs["report_path"].read_text(encoding="utf-8")
    )
    assert verified_for_release(written)


def test_compose_accepts_parts_that_carry_floats(green_certification_inputs):
    """A real battery report carries floats such as 1.0 and 1e-05.

    A verifier that re-rendered them in the logbook's #628 form (1 and
    0.00001) refused every real spine report while agreeing with the
    float-free synthetic fixtures (the 3 October 2026 certifier run on
    microcosm#1063's final build). The seam part gets such floats here and
    must still compose.
    """

    seam_path = green_certification_inputs["seam_report_path"]
    payload = json.loads(seam_path.read_text(encoding="utf-8"))
    payload["aggregate_admin_measurement"] = {
        "whole_ratio": 1.0,
        "tiny_share": 1e-05,
        "plain": 0.5,
    }
    seam_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    green_certification_inputs["build_record"]["artifacts"]["terminal_gate_json"][
        "sha256"
    ] = _sha(seam_path)
    certification = compose_uk_verification_report(**green_certification_inputs)
    assert verified_for_release(certification)


def test_compose_refuses_entry_id_gap(green_certification_inputs):
    cut_path = green_certification_inputs["release_cut_report_path"]
    payload = json.loads(cut_path.read_text(encoding="utf-8"))
    payload["gates"].pop("uk_input_mass_parity")
    cut_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(UKReleaseCertificationError, match="entry ids"):
        compose_uk_verification_report(**green_certification_inputs)


def _rewrite_spine_part(inputs, mutate):
    """Mutate the spine part and keep the sidecar's and the build record's
    byte pins in step, so the outcome under test is the one that fires."""

    spine_path = inputs["spine_report_path"]
    payload = json.loads(spine_path.read_text(encoding="utf-8"))
    mutate(payload)
    spine_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    inputs["spine_sidecar"]["spine_gate_report"]["sha256"] = _sha(spine_path)
    inputs["build_record"]["spine_provenance"]["spine_gate_report"]["sha256"] = _sha(
        spine_path
    )


def _check_at(payload, phase: str, criticality: str = "release_blocking") -> str:
    """A check of ``criticality`` the part ran at ``phase``."""

    entries = {entry.id: entry for entry in load_country_spec("uk").gates.gates}
    return next(
        check_id
        for check_id in sorted(payload["gates"])
        if entries[check_id].phase == phase
        and entries[check_id].criticality == criticality
    )


def test_a_blocked_part_fails_the_build_group(green_certification_inputs):
    """A part that blocked is recorded, not refused: the blocking check that
    failed at the phase it stopped at fails the build group."""

    def block(payload):
        payload["blocked_at_phase"] = "transferred"
        payload["gates"][_check_at(payload, "transferred")]["status"] = "failed"

    _rewrite_spine_part(green_certification_inputs, block)
    report = compose_uk_verification_report(**green_certification_inputs)
    assert report["groups"]["build"]["verdict"] == "failed"
    assert not verified_for_release(report)


def test_a_part_that_blocked_with_every_check_passed_is_refused(
    green_certification_inputs,
):
    """A runner blocks only on a blocking check that did not pass, so a part
    that says it blocked while every check it records passed contradicts
    itself, and is refused rather than read as a pass."""

    def block_without_a_failure(payload):
        payload["blocked_at_phase"] = "transferred"

    _rewrite_spine_part(green_certification_inputs, block_without_a_failure)
    with pytest.raises(
        UKReleaseCertificationError,
        match="blocked at phase 'transferred'.*no blocking check",
    ):
        compose_uk_verification_report(**green_certification_inputs)


def test_a_part_that_blocked_on_a_diagnostic_check_alone_is_refused(
    green_certification_inputs,
):
    """A runner never blocks on a diagnostic check, so a part that says it
    blocked while only a diagnostic check failed contradicts itself; read as
    it stands, it would give the build group a pass (review round 2 of
    tracker task 7b · 10)."""

    def block_on_a_diagnostic_check(payload):
        payload["blocked_at_phase"] = "transferred"
        payload["gates"][_check_at(payload, "transferred", "diagnostic")]["status"] = (
            "failed"
        )

    _rewrite_spine_part(green_certification_inputs, block_on_a_diagnostic_check)
    with pytest.raises(
        UKReleaseCertificationError,
        match="blocked at phase 'transferred'.*no blocking check",
    ):
        compose_uk_verification_report(**green_certification_inputs)


def test_a_failing_blocking_check_fails_the_build_group(green_certification_inputs):
    """A failed blocking check is the build group's verdict, recorded with
    every other result; the verification command, not the composer, refuses
    to assemble the build."""

    cut_path = green_certification_inputs["release_cut_report_path"]
    payload = json.loads(cut_path.read_text(encoding="utf-8"))
    payload["gates"]["uk_support"]["status"] = "failed"
    payload["gates"]["uk_support"]["failures"] = ["synthetic failure"]
    cut_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    report = compose_uk_verification_report(**green_certification_inputs)
    assert report["groups"]["build"] == {"mode": "enforce", "verdict": "failed"}
    assert report["results"]["uk_support"]["status"] == "failed"
    assert report["results"]["uk_support"]["statuses"] == {"release_cut": "failed"}
    assert not verified_for_release(report)
    written = json.loads(
        green_certification_inputs["report_path"].read_text(encoding="utf-8")
    )
    assert written == report


def _rewrite_seam_part(inputs, mutate):
    """Mutate the seam part and keep the build record's byte pin in step, so
    the refusal under test is the one that fires."""

    seam_path = inputs["seam_report_path"]
    payload = json.loads(seam_path.read_text(encoding="utf-8"))
    mutate(payload)
    seam_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    inputs["build_record"]["artifacts"]["terminal_gate_json"]["sha256"] = _sha(
        seam_path
    )


def test_compose_refuses_a_part_of_an_older_attestation_schema(
    green_certification_inputs,
):
    """A part report written before signatures were removed (attestation
    schema 6) comes from older code and cannot certify."""

    def to_schema_6(payload):
        payload["attestation"]["schema_version"] = 6

    _rewrite_seam_part(green_certification_inputs, to_schema_6)
    with pytest.raises(
        UKReleaseCertificationError, match="attestation.schema_version must be 7"
    ):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_a_seam_fence_projected_from_the_pins(
    green_certification_inputs,
):
    """Without an installed engine the seam states the projection from the
    manifest pins and the fence passes, drift-checked against itself; the
    receipt says so, and that receipt can never certify a cut."""

    def to_pins(payload):
        payload["gates"]["uk_cgt_projection_entrants"]["details"][
            "projection_engine"
        ] = UK_CGT_PROJECTION_PINS_ENGINE

    _rewrite_seam_part(green_certification_inputs, to_pins)
    with pytest.raises(
        UKReleaseCertificationError, match="projection_engine.*cannot certify"
    ):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_a_seam_fence_without_a_projection_source(
    green_certification_inputs,
):
    def drop_source(payload):
        payload["gates"]["uk_cgt_projection_entrants"]["details"] = {}

    _rewrite_seam_part(green_certification_inputs, drop_source)
    with pytest.raises(UKReleaseCertificationError, match="projection_engine"):
        compose_uk_verification_report(**green_certification_inputs)


def test_a_failed_projection_check_without_its_source_fails_the_build_group(
    green_certification_inputs,
):
    """The projection source is checked only on a projection check that
    passed: a failed one, which may record no details, fails the build group
    through its status, and the report is written, as ``report`` mode needs
    (review round 1 of tracker task 7b · 10)."""

    def fail_without_details(payload):
        entry = payload["gates"]["uk_cgt_projection_entrants"]
        entry["status"] = "failed"
        entry["details"] = {}

    _rewrite_seam_part(green_certification_inputs, fail_without_details)
    report = compose_uk_verification_report(**green_certification_inputs)
    assert report["results"]["uk_cgt_projection_entrants"]["status"] == "failed"
    assert report["groups"]["build"]["verdict"] == "failed"
    assert not verified_for_release(report)


def test_compose_refuses_sidecar_report_mismatch(green_certification_inputs):
    green_certification_inputs["spine_sidecar"]["spine_gate_report"]["sha256"] = (
        "0" * 64
    )
    with pytest.raises(UKReleaseCertificationError, match="sidecar"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_candidate_mismatch(green_certification_inputs):
    green_certification_inputs["build_record"]["artifacts"]["staging_h5"]["sha256"] = (
        "0" * 64
    )
    with pytest.raises(UKReleaseCertificationError, match="staged a different"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_diagnostics_divergence(green_certification_inputs):
    green_certification_inputs["build_record"]["artifacts"]["diagnostics_json"][
        "sha256"
    ] = "0" * 64
    with pytest.raises(UKReleaseCertificationError, match="diagnostics"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_foreign_release_id(green_certification_inputs):
    green_certification_inputs["release_id"] = "uk-some-other-cut"
    with pytest.raises(UKReleaseCertificationError, match="release id"):
        compose_uk_verification_report(**green_certification_inputs)


def _without_a_reform(payload: dict) -> None:
    payload["reforms"] = payload["reforms"][:-1]


def _without_an_effect(payload: dict) -> None:
    payload["reforms"][0]["microcosm"]["budget_effect"] = None


def _on_another_dataset(payload: dict) -> None:
    payload["dataset"]["sha256"] = "0" * 64


def _out_of_sample_skipped(payload: dict) -> None:
    payload["out_of_sample_simulated"] = False


def _for_another_release(payload: dict) -> None:
    payload["release_id"] = "another-release"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_without_a_reform, "uk_vat_standard_rate_plus_1pp"),
        (_without_an_effect, "no finite simulated budget effect"),
        (_on_another_dataset, "0" * 64),
        (_out_of_sample_skipped, "out_of_sample_simulated"),
        (_for_another_release, "another-release"),
    ],
)
def test_compose_refuses_an_incomplete_reform_validation(
    green_certification_inputs, change, message
):
    path = green_certification_inputs["reform_validation_path"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(
        UKReleaseCertificationError, match="reform validation"
    ) as raised:
        compose_uk_verification_report(**green_certification_inputs)
    assert message in str(raised.value)
    assert not green_certification_inputs["report_path"].exists()


def test_compose_refuses_a_missing_reform_validation(green_certification_inputs):
    green_certification_inputs["reform_validation_path"].unlink()
    with pytest.raises(UKReleaseCertificationError, match="reform validation"):
        compose_uk_verification_report(**green_certification_inputs)
    assert not green_certification_inputs["report_path"].exists()


def test_compose_refuses_unpinned_score_receipt(green_certification_inputs):
    green_certification_inputs["score_receipt_path"].write_text(
        '{"verdict": "scored"}', encoding="utf-8"
    )
    with pytest.raises(UKReleaseCertificationError, match="score receipt"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_score_receipt_scored_on_another_artifact(
    green_certification_inputs,
):
    # The candidate digest appearing elsewhere in the document (an inputs
    # list, a provenance pin) must not satisfy the cross-pin: only
    # artifacts.candidate.sha256 names what was scored.
    candidate_sha = green_certification_inputs["candidate_sha256"]
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(
            {
                "artifacts": {
                    "candidate": {"sha256": "8" * 64},
                    "reference": {"sha256": candidate_sha},
                },
                "provenance": {"inputs": [candidate_sha]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UKReleaseCertificationError, match="artifacts.candidate.sha256"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_a_receipt_measured_against_another_reference(
    green_certification_inputs,
):
    """The comparison must be with the cut's own reference (microcosm#1095)."""
    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["reference"]["build"] = (
        "uk-frs-calibration-attempt-20261025T091414Z-a6299504"
    )
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    with pytest.raises(UKReleaseCertificationError, match="another reference"):
        compose_uk_verification_report(**green_certification_inputs)

    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["artifacts"]["reference"]["sha256"] = "7" * 64
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    with pytest.raises(UKReleaseCertificationError, match="another reference"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_certifies_a_candidate_that_fits_worse_than_its_reference(
    green_certification_inputs,
):
    """The comparison has no threshold: it is evidence, never a refusal."""
    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["evaluation"]["losses"] = {
        "candidate_full_loss": 0.5,
        "reference_full_loss": 0.01,
    }
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    certification = compose_uk_verification_report(**green_certification_inputs)
    assert verified_for_release(certification)
    assert certification["uk"]["score_evaluation"]["candidate_full_loss"] == 0.5


def test_compose_refuses_a_score_receipt_without_an_evaluation(
    green_certification_inputs,
):
    # A receipt without the head-to-head summary, or one scored against the
    # enhanced FRS under the old strict rule, was not made against the cut's
    # reference, so it cannot certify.
    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    del receipt["evaluation"]
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    with pytest.raises(UKReleaseCertificationError, match="no schema-2 evaluation"):
        compose_uk_verification_report(**green_certification_inputs)

    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["evaluation"] = {"schema_version": 1, "verdict": "passed"}
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    with pytest.raises(UKReleaseCertificationError, match="no schema-2 evaluation"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_a_score_receipt_whose_surface_does_not_close(
    green_certification_inputs,
):
    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["evaluation"]["scored_surface"]["n_pruned"] = 5
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    with pytest.raises(UKReleaseCertificationError, match="does not close"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_a_score_receipt_pruned_through_an_unlisted_measure(
    green_certification_inputs,
):
    """Pruning from both arms is doctrine: a measure the scorer pruned must
    carry a signed entry on the reviewed reference-unresolvable register."""
    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["reference_unresolvable_pruned"].update(
        {"n_pruned": 1, "n_scored": 306, "measures": ["benunit.not_reviewed"]}
    )
    receipt["evaluation"]["scored_surface"].update({"n_pruned": 1, "n_scored": 306})
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    with pytest.raises(UKReleaseCertificationError, match="not on the reviewed"):
        compose_uk_verification_report(**green_certification_inputs)

    from microcosm.build.uk_runtime.weighted_integrity import UKReviewedExclusion

    def _listed(approved_on: str, expires_on: str):
        return {
            "benunit.not_reviewed": UKReviewedExclusion(
                reason="the reference never carried it",
                approved_by="juaristi22",
                adjudication="microcosm#823 (test)",
                approved_on=approved_on,
                expires_on=expires_on,
            )
        }

    # In force on the certification's evaluation date (2026-08-27): accepted.
    compose_uk_verification_report(
        **green_certification_inputs,
        reviewed_unresolvable_measures=_listed("2026-08-01", "2027-03-01"),
    )
    # The same receipt does not outlive the entry: expired or not yet in
    # force on the evaluation date refuses (review finding A2).
    with pytest.raises(UKReleaseCertificationError, match="expired 2026-08-20"):
        compose_uk_verification_report(
            **green_certification_inputs,
            reviewed_unresolvable_measures=_listed("2026-08-01", "2026-08-20"),
        )
    with pytest.raises(UKReleaseCertificationError, match="takes force 2026-09-01"):
        compose_uk_verification_report(
            **green_certification_inputs,
            reviewed_unresolvable_measures=_listed("2026-09-01", "2027-03-01"),
        )


def test_compose_refuses_a_spine_that_is_not_the_recorded_parent(
    green_certification_inputs,
):
    """The spine is stage evidence; it must be the parent the calibration
    consumed, not whatever spine pins correctly at the path (review C1)."""
    green_certification_inputs["spine_sha256"] = "b" * 64
    with pytest.raises(UKReleaseCertificationError, match="not the parent"):
        compose_uk_verification_report(**green_certification_inputs)


def test_compose_refuses_a_build_record_without_a_recorded_parent(
    green_certification_inputs,
):
    del green_certification_inputs["build_record"]["input_posture"]
    with pytest.raises(UKReleaseCertificationError, match="not the parent"):
        compose_uk_verification_report(**green_certification_inputs)


def test_certification_names_its_reference_and_summarises_the_comparison(
    green_certification_inputs,
):
    certification = compose_uk_verification_report(**green_certification_inputs)
    assert certification["schema_version"] == 1
    assert certification["comparison"]["reference"] == {
        "release": GREEN_REFERENCE_RECORD["release"],
        "build": GREEN_REFERENCE_RECORD["build"],
        "filename": GREEN_REFERENCE_RECORD["filename"],
        "sha256": GREEN_REFERENCE_RECORD["sha256"],
        "built_with_model_package": GREEN_REFERENCE_RECORD["built_with_model_package"],
        "selection": "current",
    }
    assert certification["comparison"]["report"]["filename"] == (
        "score_vs_reference.json"
    )
    assert certification["uk"]["score_evaluation"] == {
        "reference": GREEN_REFERENCE_LABEL,
        "n_scored": 307,
        "n_pruned": 0,
        "n_surface": 307,
        "candidate_full_loss": 0.0096,
        "reference_full_loss": 0.0101,
        "candidate_lower_count": 293,
        "reference_lower_count": 12,
        "equal_count": 2,
    }


def test_the_certification_records_each_report_digest_and_no_signature(
    green_certification_inputs,
):
    """The certification ties each report to the dataset by SHA-256 alone."""

    compose_uk_verification_report(**green_certification_inputs)
    written = json.loads(
        green_certification_inputs["report_path"].read_text(encoding="utf-8")
    )
    assert written["schema_version"] == 1
    assert "attestation" not in written
    assert (
        written["dataset"]["sha256"] == (green_certification_inputs["candidate_sha256"])
    )
    for part_name, input_name in (
        ("spine", "spine_report_path"),
        ("calibration_seam", "seam_report_path"),
        ("release_cut", "release_cut_report_path"),
    ):
        report_sha = _sha(green_certification_inputs[input_name])
        assert written["checks"][part_name]["sha256"] == report_sha
        assert written["uk"]["parts"][part_name]["sha256"] == report_sha
    assert written["comparison"]["report"]["sha256"] == _sha(
        green_certification_inputs["score_receipt_path"]
    )


def test_compose_needs_no_signing_key(green_certification_inputs, monkeypatch):
    monkeypatch.delenv("MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY", raising=False)
    try:
        certification = compose_uk_verification_report(**green_certification_inputs)
    except UKReleaseCertificationError as error:
        pytest.fail(f"certifying asked for a signing key: {error}")
    assert verified_for_release(certification)


def test_finalizing_a_scoped_report_needs_no_signing_key(monkeypatch):
    from microcosm.build.uk_runtime.calibration_run import (
        finalize_uk_scoped_gate_report,
    )

    monkeypatch.delenv("MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY", raising=False)
    payload = {"attestation": {"schema_version": 7}}
    try:
        finalize_uk_scoped_gate_report(
            payload,
            posture="release_cut",
            scope_exclusions={"uk_other_gate": "another part runs it"},
            aggregate_admin_measurement=None,
        )
    except RuntimeError as error:
        pytest.fail(f"finalizing asked for a signing key: {error}")
    assert payload == {
        "attestation": {"schema_version": 7},
        "posture": "release_cut",
        "scope_exclusions": {"uk_other_gate": "another part runs it"},
        "aggregate_admin_measurement": None,
    }


def test_release_cut_battery_refuses_a_compiled_period_with_no_unsupported_report(
    tmp_path: Path,
):
    # The compile-parity gates read an unresolved reference as ledger_absent
    # only from the compile's own report, so a period that was compiled must
    # bring its report, empty or not.
    with pytest.raises(ValueError, match=r"national compile reported no .*\['2025'\]"):
        run_uk_release_cut_battery(
            object(),
            report_path=tmp_path / "release_cut_gates.json",
            release_id="uk-757-first-certified-cut",
            diagnostics_sha256="a" * 64,
            coverage_engine=object(),
            build_stage_names=("frs_spine",),
            ledger_registries={2025: object()},
            local_ledger_registries={2025: object()},
            ledger_unsupported={},
            local_ledger_unsupported={2025: ()},
            parity_evidence=object(),
            fit_weight_records=None,
            input_mass_reference={},
            reference_surface=object(),
            exclusions_evaluated_on=date(2026, 8, 27),
            gate_registry=_stub_registry(),
            spine_frame=object(),
        )


def test_release_cut_battery_runs_and_writes_its_report(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        release_certification,
        "uk_aggregate_admin_totals",
        lambda frame, manifest: ({}, {"stub": True}),
    )
    report_path = tmp_path / "release_cut_gates.json"
    payload = run_uk_release_cut_battery(
        object(),
        report_path=report_path,
        release_id="uk-757-first-certified-cut",
        diagnostics_sha256="a" * 64,
        coverage_engine=object(),
        build_stage_names=("frs_spine",),
        ledger_registries={2025: object()},
        local_ledger_registries={2025: object()},
        ledger_unsupported={2025: ()},
        local_ledger_unsupported={2025: ()},
        parity_evidence=SimpleNamespace(),
        fit_weight_records=None,
        input_mass_reference={},
        reference_surface=SimpleNamespace(),
        exclusions_evaluated_on=date(2026, 8, 27),
        gate_registry=_stub_registry(),
        spine_frame=object(),
    )
    assert payload["posture"] == "release_cut"
    assert payload["release_candidate"] is True
    assert payload["shippable"] is True
    assert set(payload["gates"]) == set(UK_NATIONAL_GATE_SCOPE)
    assert payload["blocked_at_phase"] is None
    assert set(payload["scope_exclusions"]) == (
        set(UK_SPINE_GATE_SCOPE)
        | set(UK_CALIBRATION_GATE_SCOPE)
        | set(UK_LOCAL_GATE_SCOPE)
        | set(UK_LOCAL_DIAGNOSTIC_GATE_SCOPE)
    ) - set(UK_NATIONAL_GATE_SCOPE)
    on_disk = json.loads(report_path.read_text(encoding="utf-8"))
    assert (
        on_disk["attestation"]["gate_outcomes_sha256"]
        == (payload["attestation"]["gate_outcomes_sha256"])
    )
    assert "signature" not in on_disk["attestation"]


def test_certification_fields_mirror_the_data_contract(green_certification_inputs):
    """The composed certification is the shared record with a UK part, its
    checks and comparison report named as the data contract names them, and
    it passes the contract's UK content checks (lockstep: a field added on
    one side moves the other)."""
    from microcosm.data import contract as data_contract

    certification = compose_uk_verification_report(**green_certification_inputs)
    assert list(certification) == [*VERIFICATION_REPORT_FIELDS, "uk"]
    assert list(certification["uk"]) == list(
        VERIFICATION_REPORT_COUNTRY_PART_FIELDS["uk"]
    )
    assert certification["uk"]["parent_spine"] == {
        "sha256": green_certification_inputs["spine_sha256"]
    }
    assert {
        part: check["filename"] for part, check in certification["checks"].items()
    } == dict(data_contract._UK_CERTIFICATION_PART_EVIDENCE_FILES)
    assert certification["comparison"]["report"]["filename"] == (
        data_contract._UK_CERTIFICATION_SCORE_RECEIPT_FILE
    )
    failures: list[str] = []
    data_contract._check_uk_part_of_release_certification(
        certification,
        calibration_diagnostics_sha256=certification["uk"]["diagnostics_sha256"],
        failures=failures,
        file="verification_report.json",
    )
    assert failures == []


def test_the_certification_names_the_build_and_the_commits(
    green_certification_inputs,
):
    """The shared record names the build by the build record's ID, the
    commit that certified it and the one that built it, the paths changed
    between them, the build record's digest and the reform validation; it is
    written in its own field order, and its part summaries name no file path."""

    certification = compose_uk_verification_report(**green_certification_inputs)
    assert certification["country"] == "uk"
    assert certification["release"] == green_certification_inputs["release_id"]
    assert certification["build"] == _FIXTURES.GREEN_BUILD_ID
    assert certification["tier"] == "certified"
    assert certification["code"] == _FIXTURES.GREEN_CERTIFYING_CODE
    assert certification["build_commit"] == _FIXTURES.GREEN_BUILD_COMMIT
    assert certification["changed_since_build"] == list(
        _FIXTURES.GREEN_CHANGED_SINCE_BUILD
    )
    assert certification["build_record"] == {
        "sha256": _FIXTURES.GREEN_BUILD_RECORD_SHA256
    }
    assert certification["dataset"] == {
        "filename": "microcosm_uk_2024_25.h5",
        "sha256": green_certification_inputs["candidate_sha256"],
        "size_bytes": green_certification_inputs["candidate_path"].stat().st_size,
    }
    # A UK certification checks the build's reform validation, so the record
    # always names it.
    assert certification["reform_validation"] == {
        "filename": "reform_validation.json",
        "sha256": _sha(green_certification_inputs["reform_validation_path"]),
    }
    assert certification["overrides"] == []
    for part in certification["uk"]["parts"].values():
        assert "path" not in part
    written = json.loads(
        green_certification_inputs["report_path"].read_text(encoding="utf-8")
    )
    assert written == certification
    assert list(written) == list(certification)


def test_the_certification_records_the_staging_override_it_was_given(
    green_certification_inputs,
):
    """The record lists the overrides certification was given (tracker task
    7b · 6). A UK certification takes one, --allow-missing-staging, which
    tools/verify_build.py gives the assembly too, so the build manifest's
    build_checks record lists the same."""

    assert "overrides" in inspect.signature(compose_uk_verification_report).parameters
    certification = compose_uk_verification_report(
        **green_certification_inputs, overrides=("--allow-missing-staging",)
    )

    assert certification["overrides"] == ["--allow-missing-staging"]
    written = json.loads(
        green_certification_inputs["report_path"].read_text(encoding="utf-8")
    )
    assert written["overrides"] == ["--allow-missing-staging"]


def test_compose_refuses_a_reform_validation_override(green_certification_inputs):
    """A UK build's checks run no reform validation, so no UK certification
    is given that override."""

    assert "overrides" in inspect.signature(compose_uk_verification_report).parameters
    with pytest.raises(UKReleaseCertificationError, match="overrides must be"):
        compose_uk_verification_report(
            **green_certification_inputs,
            overrides=("--allow-incomplete-reform-validation",),
        )
    assert not green_certification_inputs["report_path"].exists()


def test_compose_refuses_a_build_record_without_a_build_id(
    green_certification_inputs,
):
    del green_certification_inputs["build_record"]["build_id"]
    with pytest.raises(UKReleaseCertificationError, match="build must be the build's"):
        compose_uk_verification_report(**green_certification_inputs)
    assert not green_certification_inputs["report_path"].exists()


def test_compose_refuses_a_certification_from_a_dirty_checkout(
    green_certification_inputs,
):
    green_certification_inputs["code"]["git_dirty"] = True
    with pytest.raises(UKReleaseCertificationError, match="git_dirty must be false"):
        compose_uk_verification_report(**green_certification_inputs)
    assert not green_certification_inputs["report_path"].exists()


def test_compose_refuses_a_receipt_scored_under_another_register(
    green_certification_inputs, monkeypatch
):
    """Against the committed register of record, the receipt's register
    digest must be the committed one (review A2, second half)."""
    from microcosm.build.uk_runtime import candidate_score
    from microcosm.build.uk_runtime.weighted_integrity import UKReviewedExclusion

    measure = "benunit.reviewed_for_this_reference"
    monkeypatch.setattr(
        candidate_score,
        "load_uk_reference_unresolvable_measures",
        lambda *, reference_label, source=None: (
            {
                measure: UKReviewedExclusion(
                    reason="the reference never carried it",
                    approved_by="juaristi22",
                    adjudication="microcosm#1095 (test)",
                    approved_on="2026-08-01",
                    expires_on="2027-03-01",
                )
            }
            if reference_label == GREEN_REFERENCE_LABEL
            else {}
        ),
    )
    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["reference_unresolvable_pruned"].update(
        {"n_pruned": 1, "n_scored": 306, "measures": [measure]}
    )
    receipt["reference_unresolvable_pruned"]["reviewed_register"]["sha256"] = "0" * 64
    receipt["evaluation"]["scored_surface"].update({"n_pruned": 1, "n_scored": 306})
    path = green_certification_inputs["score_receipt_path"]
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(UKReleaseCertificationError, match="not the committed register"):
        compose_uk_verification_report(**green_certification_inputs)

    receipt["reference_unresolvable_pruned"]["reviewed_register"]["sha256"] = (
        candidate_score.uk_reference_unresolvable_register_digest()["sha256"]
    )
    path.write_text(json.dumps(receipt), encoding="utf-8")
    certification = compose_uk_verification_report(**green_certification_inputs)
    assert certification["uk"]["score_evaluation"]["n_pruned"] == 1


def test_compose_refuses_a_reference_that_is_the_candidate_itself(
    green_certification_inputs,
):
    """The review of microcosm#1574 (S1): after the cut's own promotion,
    re-resolving would compare the candidate with itself."""

    by_sha = dict(green_certification_inputs)
    by_sha["reference_record"] = {
        **by_sha["reference_record"],
        "sha256": by_sha["candidate_sha256"],
    }
    with pytest.raises(UKReleaseCertificationError, match="candidate itself"):
        compose_uk_verification_report(**by_sha)
    by_build = dict(green_certification_inputs)
    by_build["build_record"] = {
        **by_build["build_record"],
        "build_id": by_build["reference_record"]["build"],
    }
    with pytest.raises(UKReleaseCertificationError, match="candidate itself"):
        compose_uk_verification_report(**by_build)


def test_compose_refuses_a_reference_of_another_line(green_certification_inputs):
    inputs = dict(green_certification_inputs)
    inputs["reference_record"] = {
        **inputs["reference_record"],
        "release": "microcosm-uk-2024-25-dense",
    }
    with pytest.raises(UKReleaseCertificationError, match="national release"):
        compose_uk_verification_report(**inputs)


def test_the_certification_records_the_change_since_the_baseline(
    green_certification_inputs,
):
    """The review of microcosm#1574 (S5): each certification records its
    change since a fixed baseline, chained from its reference's."""

    mass = _FIXTURES.GREEN_SINCE_BASELINE_MASS
    coverage = _FIXTURES.GREEN_SINCE_BASELINE_COVERAGE

    certification = compose_uk_verification_report(**green_certification_inputs)
    assert certification["uk"]["since_baseline"] == {
        "baseline": mass["baseline"],
        # The chain starts at the national line's origin: no restart.
        "restarted_from": None,
        "input_mass_ratios": mass["ratios"],
        # Round 2 of the review: the columns that left the chain stay listed.
        "input_mass_left": mass["left"],
        "baseline_inputs": coverage["inputs"],
        "inputs_dropped": coverage["dropped"],
    }


def _release_cut_since(baseline: str, *, left: dict | None = None) -> dict:
    mass = {"baseline": baseline, "ratios": {"employment_income": 1.1}}
    if left is not None:
        mass["left"] = left
    return {
        "gates": {
            "uk_input_mass_parity": {"details": {"since_baseline": mass}},
            "uk_release_input_coverage": {
                "details": {
                    "since_baseline": {
                        "baseline": baseline,
                        "inputs": ["employment_income"],
                        "dropped": [],
                    }
                }
            },
        }
    }


def test_a_chain_that_restarted_says_so():
    """Round 2 of the review of microcosm#1574: a chain that starts at any
    build but the national line's origin has restarted, and the
    certification records where the line's chain began."""

    from microcosm.build.uk_runtime.cut_reference import (
        UK_NATIONAL_SINCE_BASELINE_ORIGIN,
    )
    from microcosm.build.uk_runtime.release_certification import _since_baseline

    origin = _since_baseline(
        _release_cut_since(UK_NATIONAL_SINCE_BASELINE_ORIGIN, left={})
    )
    assert origin["restarted_from"] is None
    restarted = _since_baseline(
        _release_cut_since("microcosm-uk-2024-25-national@older", left={})
    )
    assert restarted["baseline"] == "microcosm-uk-2024-25-national@older"
    assert restarted["restarted_from"] == UK_NATIONAL_SINCE_BASELINE_ORIGIN


def test_compose_refuses_a_release_cut_with_no_record_since_the_baseline():
    from microcosm.build.uk_runtime.release_certification import _since_baseline

    with pytest.raises(UKReleaseCertificationError, match="no change since"):
        _since_baseline({"gates": {"uk_input_mass_parity": {"details": {}}}})
    # Evidence from before the record listed the columns that leave it.
    with pytest.raises(UKReleaseCertificationError, match="no change since"):
        _since_baseline(_release_cut_since("microcosm-uk-2024-25-national@a"))
    mixed = {
        "gates": {
            "uk_input_mass_parity": {
                "details": {
                    "since_baseline": {
                        "baseline": "microcosm-uk-2024-25-national@a",
                        "ratios": {},
                        "left": {},
                    }
                }
            },
            "uk_release_input_coverage": {
                "details": {
                    "since_baseline": {
                        "baseline": "microcosm-uk-2024-25-national@b",
                        "inputs": [],
                        "dropped": [],
                    }
                }
            },
        }
    }
    with pytest.raises(UKReleaseCertificationError, match="one national baseline"):
        _since_baseline(mixed)


# ---------------------------------------------------------------------------
# The certifier's half of the geography binding check (microcosm#931)
# ---------------------------------------------------------------------------

_GEOGRAPHY_LEAD = (
    "a national release certifies only a spine of one geographic clone whose "
    "geography binding is a release's (microcosm#931); "
)


def _geography_refusal(inputs) -> str:
    """Compose ``inputs``, which the geography check must refuse, and return
    the refusal past its lead; no certification is written."""
    with pytest.raises(UKReleaseCertificationError) as refused:
        compose_uk_verification_report(**inputs)
    assert not inputs["report_path"].exists()
    message = str(refused.value)
    assert message.startswith(_GEOGRAPHY_LEAD), message
    return message[len(_GEOGRAPHY_LEAD) :]


def _pins(geography: dict, index: int) -> dict:
    from microcosm.build.uk_runtime.atomic_area_support import SYSTEMS

    return geography["support_pins"][SYSTEMS[index]]


def _system(index: int) -> str:
    from microcosm.build.uk_runtime.atomic_area_support import SYSTEMS

    return SYSTEMS[index]


_CONDITIONED = "is not the registered conditioned support"


@pytest.mark.parametrize(
    ("mutate", "failure"),
    [
        pytest.param(
            lambda g: g.update(assignment="uniform"),
            "assignment is not 'atomic'",
            id="assignment",
        ),
        pytest.param(
            lambda g: g.update(identity="household_id"),
            "identity is not 'geography_household_key'",
            id="identity",
        ),
        pytest.param(
            lambda g: g.update(definition_sha256="f" * 63),
            "definition_sha256 is not a SHA-256 hex digest",
            id="definition",
        ),
        pytest.param(
            lambda g: _pins(g, 0).update(sha256="0" * 64),
            f"support_pins.{_system(0)} {_CONDITIONED}",
            id="pin-digest",
        ),
        pytest.param(
            lambda g: _pins(g, 1).update(size_bytes=float(_pins(g, 1)["size_bytes"])),
            f"support_pins.{_system(1)} {_CONDITIONED}",
            id="pin-size-type",
        ),
        pytest.param(
            lambda g: g["support_pins"].pop(_system(2)),
            f"support_pins.{_system(2)} {_CONDITIONED}",
            id="pin-missing",
        ),
        pytest.param(
            lambda g: g["support_pins"].update(extra=dict(_pins(g, 0))),
            "support_pins names a system the register does not",
            id="pin-extra-system",
        ),
        pytest.param(
            lambda g: g.update(stream=[*g["stream"][:3], g["stream"][3] + 1]),
            "stream is not the spine's area stream at its declared seed",
            id="stream-seed",
        ),
        pytest.param(
            lambda g: g.update(stream=[*g["stream"][:3], float(g["stream"][3])]),
            "stream is not the spine's area stream at its declared seed",
            id="stream-type",
        ),
        pytest.param(
            lambda g: g.update(register="synthetic"),
            "register is not 'sources.yaml'",
            id="register",
        ),
    ],
)
def test_compose_refuses_a_spine_binding_a_release_cannot_carry(
    green_certification_inputs, mutate, failure
):
    """The certifier's half of the binding check (microcosm#931): the spine
    sidecar's geography block is held, at K = 1, to the helper the dense
    release pre-flight holds a candidate's binding to
    (country_adapter.uk_spine_geography_binding_failures). One case per
    failure class of the block's fields; each refusal names the field and
    never its value, and no certification is written."""
    mutate(green_certification_inputs["spine_sidecar"]["geography"])
    assert _geography_refusal(green_certification_inputs) == (
        f"the spine sidecar's binding fails: {failure}."
    )


@pytest.mark.parametrize("clones", [0, 3, 15, True, 1.0, "1", None])
def test_compose_refuses_a_spine_of_another_clone_count(
    green_certification_inputs, clones
):
    """The national line certifies a spine of one geographic clone, its count
    the int one: the binding check's clone-count class (microcosm#931)."""
    green_certification_inputs["spine_sidecar"]["geographic_clone_count"] = clones
    assert _geography_refusal(green_certification_inputs) == (
        "the spine sidecar's binding fails: geographic_clone_count is not K = 1."
    )


def test_compose_reads_a_sidecar_without_a_clone_count_as_one_clone(
    green_certification_inputs,
):
    """A sidecar that records no clone count describes a spine of one clone,
    as the bound checkpoint reads it (microcosm#931)."""
    del green_certification_inputs["spine_sidecar"]["geographic_clone_count"]
    certification = compose_uk_verification_report(**green_certification_inputs)
    assert verified_for_release(certification)


@pytest.mark.parametrize("clones", [1, 15])
@pytest.mark.parametrize("geography", ["absent", None, {}, "atomic"])
def test_compose_refuses_a_spine_that_records_no_geography_binding(
    green_certification_inputs, geography, clones
):
    """A spine that runs no area draw writes no geography block, and the
    certifier refuses it as recording none, naming K too where it is not one
    (microcosm#931)."""
    sidecar = green_certification_inputs["spine_sidecar"]
    sidecar["geographic_clone_count"] = clones
    if geography == "absent":
        del sidecar["geography"]
    else:
        sidecar["geography"] = geography
    expected = (
        "the spine sidecar records no geography binding (a spine that runs no "
        "area draw writes none)"
    )
    if clones != 1:
        expected += ", and its geographic_clone_count is not K = 1"
    assert _geography_refusal(green_certification_inputs) == expected + "."


def test_compose_refuses_a_binding_off_the_register(
    green_certification_inputs, monkeypatch
):
    """The block's support pins are held to sources.yaml's conditioned
    register, whatever the sidecar holds: a register whose supports are not
    the ones the spine's areas were drawn on refuses every system's pin
    (microcosm#931)."""
    from test_support.microcosm_build.uk_full_build_cli import (
        SYNTHETIC_SUPPORT_PINS,
        patch_support_register,
    )

    patch_support_register(
        monkeypatch,
        pins={
            system: {
                "sha256": hashlib.sha256(system.encode()).hexdigest(),
                "size_bytes": pin["size_bytes"],
            }
            for system, pin in SYNTHETIC_SUPPORT_PINS.items()
        },
    )
    assert _geography_refusal(green_certification_inputs) == (
        "the spine sidecar's binding fails: "
        + "; ".join(
            f"support_pins.{system} {_CONDITIONED}" for system in SYNTHETIC_SUPPORT_PINS
        )
        + "."
    )
