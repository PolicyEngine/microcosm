"""The release-cut certification producer and its composer refusals."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime import release_certification
from microcosm.build.uk_runtime.cgt_projection import UK_CGT_PROJECTION_PINS_ENGINE
from microcosm.build.uk_runtime.release_certification import (
    UKReleaseCertificationError,
    compose_uk_release_certification,
    evaluate_uk_national_release_parts,
    rehydrate_uk_fit_weight_records,
    run_uk_national_part,
)
from microcosm.data.release_certification import (
    RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS,
    RELEASE_CERTIFICATION_FIELDS,
)
from test_support.microcosm_build.uk_check_parts import uk_part_ids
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


def test_the_release_cut_battery_is_the_national_part():
    """The release cut evaluates the entries the check file declares at the
    national part's two stages, in declared order, and no other."""
    declared = load_country_spec("uk").gates
    national = release_certification._uk_part("national")
    assert national.phases == ("national.preflight", "national.end")
    assert [entry.id for entry in national.gates] == [
        entry.id
        for entry in declared.gates
        if entry.phase in ("national.preflight", "national.end")
    ]
    assert len(national.gates) == 21


def _union_parts(**extra_ids):
    """Three certification parts over the parts' stages, as reports hold them."""

    def part(ids, stages):
        return ({"gates": dict.fromkeys(ids, {}), "phases": list(stages)}, b"")

    ids = {
        "spine": ["uk_stage_uc_take_up"],
        "calibration_seam": ["uk_calibration_aggregate_admin"],
        "release_cut": ["uk_aggregate_admin"],
    }
    for name, more in extra_ids.items():
        ids[name] = [*ids[name], *more]
    return {
        "spine": part(ids["spine"], ("spine.assembled", "spine.transferred")),
        "calibration_seam": part(ids["calibration_seam"], ("calibration.end",)),
        "release_cut": part(ids["release_cut"], ("national.preflight", "national.end")),
    }


_UNION_STAGES = (
    "spine.assembled",
    "spine.transferred",
    "calibration.end",
    "national.preflight",
    "national.end",
)


def test_the_certification_union_allows_no_entry_in_two_parts():
    """Every entry has one stage, so no id may be certified by two parts, the
    aggregate-admin entry included (1.1 · 4)."""

    declared = {
        "uk_stage_uc_take_up",
        "uk_calibration_aggregate_admin",
        "uk_aggregate_admin",
    }
    release_certification._verify_union(
        _union_parts(), declared_ids=declared, declared_phases=_UNION_STAGES
    )
    with pytest.raises(
        UKReleaseCertificationError,
        match=r"more than one part: \['uk_aggregate_admin'\]",
    ):
        release_certification._verify_union(
            _union_parts(calibration_seam=["uk_aggregate_admin"]),
            declared_ids=declared,
            declared_phases=_UNION_STAGES,
        )
    with pytest.raises(UKReleaseCertificationError, match="stage coverage"):
        release_certification._verify_union(
            _union_parts(),
            declared_ids=declared,
            declared_phases=(*_UNION_STAGES, "local.end"),
        )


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
    certification = compose_uk_release_certification(**green_certification_inputs)
    assert certification["certified"] is True
    assert certification["kind"] == "microcosm_release_certification"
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
    # 2.1 · 5: the promotion parts' entries, decided when a build is
    # promoted, are left out too.
    assert uk_part["spec"]["certification_excluded_gate_ids"] == sorted(
        set(uk_part_ids("local"))
        | set(uk_part_ids("local_diagnostic"))
        | set(uk_part_ids("local_release"))
        | set(uk_part_ids("national_release"))
        | set(uk_part_ids("national_feed"))
        | set(uk_part_ids("national_promotion"))
        | set(uk_part_ids("local_promotion"))
    )
    assert "shared_gate_ids" not in uk_part["spec"]
    assert uk_part["doctrine"]["overrides"] == {
        "epochs": {"default": 256, "effective": 1500}
    }
    written = json.loads(
        green_certification_inputs["certification_path"].read_text(encoding="utf-8")
    )
    assert written["certified"] is True


def test_the_local_release_part_is_left_out_like_the_local_parts(
    green_certification_inputs, monkeypatch
):
    """The candidate preflight decides the ``local_release`` part's entries on
    the local-area build, and no national part evaluates one, so a national
    certification leaves the part out as it leaves out the local parts. Left
    in, its entries are a certification gap."""

    assert "local_release" in load_country_spec("uk").gates.parts
    release_ids = uk_part_ids("local_release")
    assert release_ids
    certification = compose_uk_release_certification(**green_certification_inputs)
    assert certification["certified"] is True
    excluded = certification["uk"]["spec"]["certification_excluded_gate_ids"]
    assert set(release_ids) <= set(excluded)
    assert not set(release_ids) & {
        entry_id
        for part in certification["uk"]["parts"].values()
        for entry_id in part["entry_ids"]
    }
    monkeypatch.setattr(
        release_certification,
        "UK_CERTIFICATION_EXCLUDED_GATE_IDS",
        frozenset(uk_part_ids("local")) | frozenset(uk_part_ids("local_diagnostic")),
    )
    with pytest.raises(UKReleaseCertificationError, match="certification gap") as gap:
        compose_uk_release_certification(**green_certification_inputs)
    assert all(entry_id in str(gap.value) for entry_id in release_ids)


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
    certification = compose_uk_release_certification(**green_certification_inputs)
    assert certification["certified"] is True


def test_compose_refuses_entry_id_gap(green_certification_inputs):
    cut_path = green_certification_inputs["release_cut_report_path"]
    payload = json.loads(cut_path.read_text(encoding="utf-8"))
    payload["gates"].pop("uk_input_mass_parity")
    cut_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(UKReleaseCertificationError, match="entry ids"):
        compose_uk_release_certification(**green_certification_inputs)


def test_compose_refuses_blocked_part(green_certification_inputs):
    spine_path = green_certification_inputs["spine_report_path"]
    payload = json.loads(spine_path.read_text(encoding="utf-8"))
    payload["blocked_at_phase"] = "spine.transferred"
    spine_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    green_certification_inputs["spine_sidecar"]["spine_gate_report"]["sha256"] = _sha(
        spine_path
    )
    green_certification_inputs["build_record"]["spine_provenance"]["spine_gate_report"][
        "sha256"
    ] = _sha(spine_path)
    with pytest.raises(UKReleaseCertificationError, match="blocked"):
        compose_uk_release_certification(**green_certification_inputs)


def test_compose_refuses_failing_release_blocking_entry(green_certification_inputs):
    cut_path = green_certification_inputs["release_cut_report_path"]
    payload = json.loads(cut_path.read_text(encoding="utf-8"))
    payload["gates"]["uk_support"]["status"] = "failed"
    payload["gates"]["uk_support"]["failures"] = ["synthetic failure"]
    cut_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(UKReleaseCertificationError, match="release-blocking"):
        compose_uk_release_certification(**green_certification_inputs)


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
        compose_uk_release_certification(**green_certification_inputs)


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
        compose_uk_release_certification(**green_certification_inputs)


def test_compose_refuses_a_seam_fence_without_a_projection_source(
    green_certification_inputs,
):
    def drop_source(payload):
        payload["gates"]["uk_cgt_projection_entrants"]["details"] = {}

    _rewrite_seam_part(green_certification_inputs, drop_source)
    with pytest.raises(UKReleaseCertificationError, match="projection_engine"):
        compose_uk_release_certification(**green_certification_inputs)


def test_compose_refuses_sidecar_report_mismatch(green_certification_inputs):
    green_certification_inputs["spine_sidecar"]["spine_gate_report"]["sha256"] = (
        "0" * 64
    )
    with pytest.raises(UKReleaseCertificationError, match="sidecar"):
        compose_uk_release_certification(**green_certification_inputs)


def test_compose_refuses_candidate_mismatch(green_certification_inputs):
    green_certification_inputs["build_record"]["artifacts"]["staging_h5"]["sha256"] = (
        "0" * 64
    )
    with pytest.raises(UKReleaseCertificationError, match="staged a different"):
        compose_uk_release_certification(**green_certification_inputs)


def test_compose_refuses_diagnostics_divergence(green_certification_inputs):
    green_certification_inputs["build_record"]["artifacts"]["diagnostics_json"][
        "sha256"
    ] = "0" * 64
    with pytest.raises(UKReleaseCertificationError, match="diagnostics"):
        compose_uk_release_certification(**green_certification_inputs)


def test_compose_refuses_foreign_release_id(green_certification_inputs):
    green_certification_inputs["release_id"] = "uk-some-other-cut"
    with pytest.raises(UKReleaseCertificationError, match="release id"):
        compose_uk_release_certification(**green_certification_inputs)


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
        compose_uk_release_certification(**green_certification_inputs)
    assert message in str(raised.value)
    assert not green_certification_inputs["certification_path"].exists()


def test_compose_refuses_a_missing_reform_validation(green_certification_inputs):
    green_certification_inputs["reform_validation_path"].unlink()
    with pytest.raises(UKReleaseCertificationError, match="reform validation"):
        compose_uk_release_certification(**green_certification_inputs)
    assert not green_certification_inputs["certification_path"].exists()


def _receipt_failures(inputs, *, reviewed_unresolvable_measures=None) -> tuple:
    """The certifier's score-receipt check's failures on the receipt at
    ``inputs``' path, measured against ``inputs``' reference on its
    evaluation date."""

    from microcosm.build.uk_runtime.household_base_checks import score_receipt

    return score_receipt(
        json.loads(inputs["score_receipt_path"].read_text(encoding="utf-8")),
        candidate_sha256=inputs["candidate_sha256"],
        reference_record=inputs["reference_record"],
        evaluated_on=inputs["exclusions_evaluated_on"],
        reviewed_unresolvable_measures=reviewed_unresolvable_measures,
    )


def _assert_receipt_refused(inputs, match, *, reviewed_unresolvable_measures=None):
    """The score-receipt check fails the receipt at ``inputs``' path once,
    with a failure that ``match`` finds."""

    (failure,) = _receipt_failures(
        inputs, reviewed_unresolvable_measures=reviewed_unresolvable_measures
    )
    assert re.search(match, failure), failure


def test_compose_refuses_unpinned_score_receipt(green_certification_inputs):
    green_certification_inputs["score_receipt_path"].write_text(
        '{"verdict": "scored"}', encoding="utf-8"
    )
    _assert_receipt_refused(green_certification_inputs, "score receipt")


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
    _assert_receipt_refused(green_certification_inputs, "artifacts.candidate.sha256")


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
    _assert_receipt_refused(green_certification_inputs, "another reference")

    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["artifacts"]["reference"]["sha256"] = "7" * 64
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    _assert_receipt_refused(green_certification_inputs, "another reference")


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
    certification = compose_uk_release_certification(**green_certification_inputs)
    assert certification["certified"] is True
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
    _assert_receipt_refused(green_certification_inputs, "no schema-2 evaluation")

    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["evaluation"] = {"schema_version": 1, "verdict": "passed"}
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    _assert_receipt_refused(green_certification_inputs, "no schema-2 evaluation")


def test_compose_refuses_a_score_receipt_whose_surface_does_not_close(
    green_certification_inputs,
):
    receipt = green_score_receipt(green_certification_inputs["candidate_sha256"])
    receipt["evaluation"]["scored_surface"]["n_pruned"] = 5
    green_certification_inputs["score_receipt_path"].write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    _assert_receipt_refused(green_certification_inputs, "does not close")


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
    _assert_receipt_refused(green_certification_inputs, "not on the reviewed")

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
    assert (
        _receipt_failures(
            green_certification_inputs,
            reviewed_unresolvable_measures=_listed("2026-08-01", "2027-03-01"),
        )
        == ()
    )
    # The same receipt does not outlive the entry: expired or not yet in
    # force on the evaluation date refuses (review finding A2).
    _assert_receipt_refused(
        green_certification_inputs,
        "expired 2026-08-20",
        reviewed_unresolvable_measures=_listed("2026-08-01", "2026-08-20"),
    )
    _assert_receipt_refused(
        green_certification_inputs,
        "takes force 2026-09-01",
        reviewed_unresolvable_measures=_listed("2026-09-01", "2027-03-01"),
    )


def test_compose_refuses_a_spine_that_is_not_the_recorded_parent(
    green_certification_inputs,
):
    """The spine is stage evidence; it must be the parent the calibration
    consumed, not whatever spine pins correctly at the path (review C1)."""
    green_certification_inputs["spine_sha256"] = "b" * 64
    with pytest.raises(UKReleaseCertificationError, match="not the parent"):
        compose_uk_release_certification(**green_certification_inputs)


def test_compose_refuses_a_build_record_without_a_recorded_parent(
    green_certification_inputs,
):
    del green_certification_inputs["build_record"]["input_posture"]
    with pytest.raises(UKReleaseCertificationError, match="not the parent"):
        compose_uk_release_certification(**green_certification_inputs)


def test_certification_names_its_reference_and_summarises_the_comparison(
    green_certification_inputs,
):
    certification = compose_uk_release_certification(**green_certification_inputs)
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

    compose_uk_release_certification(**green_certification_inputs)
    written = json.loads(
        green_certification_inputs["certification_path"].read_text(encoding="utf-8")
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
        certification = compose_uk_release_certification(**green_certification_inputs)
    except UKReleaseCertificationError as error:
        pytest.fail(f"certifying asked for a signing key: {error}")
    assert certification["certified"] is True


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
            aggregate_admin_measurement=None,
        )
    except RuntimeError as error:
        pytest.fail(f"finalizing asked for a signing key: {error}")
    assert payload == {
        "attestation": {"schema_version": 7},
        "posture": "release_cut",
        "aggregate_admin_measurement": None,
    }


def test_release_cut_battery_refuses_a_compiled_period_with_no_unsupported_report(
    tmp_path: Path,
):
    # The compile-parity gates read an unresolved reference as ledger_absent
    # only from the compile's own report, so a period that was compiled must
    # bring its report, empty or not.
    with pytest.raises(ValueError, match=r"national compile reported no .*\['2025'\]"):
        run_uk_national_part(
            object(),
            report_path=tmp_path / "release_cut_gates.json",
            results_path=tmp_path / "national.check_results.json",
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
    payload = run_uk_national_part(
        object(),
        report_path=report_path,
        results_path=tmp_path / "national.check_results.json",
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
    assert set(payload["gates"]) == set(uk_part_ids("national"))
    assert payload["blocked_at_phase"] is None
    assert "scope_exclusions" not in payload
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

    certification = compose_uk_release_certification(**green_certification_inputs)
    assert list(certification) == [*RELEASE_CERTIFICATION_FIELDS, "uk"]
    assert list(certification["uk"]) == list(
        RELEASE_CERTIFICATION_COUNTRY_PART_FIELDS["uk"]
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
    )
    assert failures == []


def test_the_certification_names_the_build_and_the_commits(
    green_certification_inputs,
):
    """The shared record names the build by the build record's ID, the
    commit that certified it and the one that built it, the paths changed
    between them, the build record's digest and the reform validation; it is
    written in its own field order, and its part summaries name no file path."""

    certification = compose_uk_release_certification(**green_certification_inputs)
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
        green_certification_inputs["certification_path"].read_text(encoding="utf-8")
    )
    assert written == certification
    assert list(written) == list(certification)


def test_the_certification_records_the_staging_override_it_was_given(
    green_certification_inputs,
):
    """The record lists the overrides certification was given (tracker task
    7b · 6). A UK certification takes one, --allow-missing-staging, which
    tools/certify_build.py gives the assembly too, so the build manifest's
    build_checks record lists the same."""

    assert "overrides" in inspect.signature(compose_uk_release_certification).parameters
    certification = compose_uk_release_certification(
        **green_certification_inputs, overrides=("--allow-missing-staging",)
    )

    assert certification["overrides"] == ["--allow-missing-staging"]
    written = json.loads(
        green_certification_inputs["certification_path"].read_text(encoding="utf-8")
    )
    assert written["overrides"] == ["--allow-missing-staging"]


def test_compose_refuses_a_reform_validation_override(green_certification_inputs):
    """A UK build's checks run no reform validation, so no UK certification
    is given that override."""

    assert "overrides" in inspect.signature(compose_uk_release_certification).parameters
    with pytest.raises(UKReleaseCertificationError, match="overrides must be"):
        compose_uk_release_certification(
            **green_certification_inputs,
            overrides=("--allow-incomplete-reform-validation",),
        )
    assert not green_certification_inputs["certification_path"].exists()


def test_compose_refuses_a_build_record_without_a_build_id(
    green_certification_inputs,
):
    del green_certification_inputs["build_record"]["build_id"]
    with pytest.raises(UKReleaseCertificationError, match="build must be the build's"):
        compose_uk_release_certification(**green_certification_inputs)
    assert not green_certification_inputs["certification_path"].exists()


def test_compose_refuses_a_certification_from_a_dirty_checkout(
    green_certification_inputs,
):
    green_certification_inputs["code"]["git_dirty"] = True
    with pytest.raises(UKReleaseCertificationError, match="git_dirty must be false"):
        compose_uk_release_certification(**green_certification_inputs)
    assert not green_certification_inputs["certification_path"].exists()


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
    _assert_receipt_refused(green_certification_inputs, "not the committed register")

    receipt["reference_unresolvable_pruned"]["reviewed_register"]["sha256"] = (
        candidate_score.uk_reference_unresolvable_register_digest()["sha256"]
    )
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert _receipt_failures(green_certification_inputs) == ()
    certification = compose_uk_release_certification(**green_certification_inputs)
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
        compose_uk_release_certification(**by_sha)
    by_build = dict(green_certification_inputs)
    by_build["build_record"] = {
        **by_build["build_record"],
        "build_id": by_build["reference_record"]["build"],
    }
    with pytest.raises(UKReleaseCertificationError, match="candidate itself"):
        compose_uk_release_certification(**by_build)


def test_compose_refuses_a_reference_of_another_line(green_certification_inputs):
    inputs = dict(green_certification_inputs)
    inputs["reference_record"] = {
        **inputs["reference_record"],
        "release": "microcosm-uk-2024-25-dense",
    }
    with pytest.raises(UKReleaseCertificationError, match="national line"):
        compose_uk_release_certification(**inputs)


def test_the_certification_records_the_change_since_the_baseline(
    green_certification_inputs,
):
    """The review of microcosm#1574 (S5): each certification records its
    change since a fixed baseline, chained from its reference's."""

    mass = _FIXTURES.GREEN_SINCE_BASELINE_MASS
    coverage = _FIXTURES.GREEN_SINCE_BASELINE_COVERAGE

    certification = compose_uk_release_certification(**green_certification_inputs)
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
    """The certifier's household-base geography check on ``inputs``' spine
    sidecar, which it must fail once: the failure past its lead."""
    from microcosm.build.uk_runtime.household_base_checks import (
        household_base_geography,
    )

    (message,) = household_base_geography(inputs["spine_sidecar"], clone_count=1)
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
    from microcosm.build.uk_runtime.household_base_checks import (
        household_base_geography,
    )

    del green_certification_inputs["spine_sidecar"]["geographic_clone_count"]
    sidecar = green_certification_inputs["spine_sidecar"]
    assert household_base_geography(sidecar, clone_count=1) == ()
    certification = compose_uk_release_certification(**green_certification_inputs)
    assert certification["certified"] is True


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


# ---------------------------------------------------------------------------
# The certifier's two parts (2.1 · 1)
# ---------------------------------------------------------------------------


def _national_part_arguments(tmp_path: Path, monkeypatch, registry=None) -> dict:
    """The ``national`` part's evidence as the release-cut tests above hand
    it, with every check stubbed to pass unless ``registry`` says otherwise."""

    monkeypatch.setattr(
        release_certification,
        "uk_aggregate_admin_totals",
        lambda frame, manifest: ({}, {"stub": True}),
    )
    return {
        "report_path": tmp_path / "build" / "release_cut_gates.json",
        "release_id": "uk-757-first-certified-cut",
        "diagnostics_sha256": "a" * 64,
        "coverage_engine": object(),
        "build_stage_names": ("frs_spine",),
        "ledger_registries": {2025: object()},
        "local_ledger_registries": {2025: object()},
        "ledger_unsupported": {2025: ()},
        "local_ledger_unsupported": {2025: ()},
        "parity_evidence": SimpleNamespace(),
        "fit_weight_records": None,
        "input_mass_reference": {},
        "reference_surface": SimpleNamespace(),
        "exclusions_evaluated_on": date(2026, 8, 27),
        "gate_registry": _stub_registry() if registry is None else registry,
        "spine_frame": object(),
    }


def _part_file(path: Path) -> dict:
    """The one part of the check results file at ``path``, which parses as
    ``CheckResultsV1``."""

    from microcosm.diagnostics.check_results import CheckResultsV1

    document = json.loads(path.read_text(encoding="utf-8"))
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    return part


def test_uk_certifier_writes_both_parts(tmp_path: Path, monkeypatch):
    """The certifier's checks write the ``national_release`` part, then the
    ``national`` part, each a finished file of one part that enforces as a
    release candidate, and ``release_cut_gates.json`` as today."""
    from microcosm.build.gate_battery import EvidenceContext

    arguments = _national_part_arguments(tmp_path, monkeypatch)
    release_path = tmp_path / "build" / "national_release.check_results.json"
    national_path = tmp_path / "build" / "national.check_results.json"
    payload = evaluate_uk_national_release_parts(
        object(),
        national_release_evidence=EvidenceContext(),
        national_release_results_path=release_path,
        national_results_path=national_path,
        **arguments,
    )
    release = _part_file(release_path)
    national = _part_file(national_path)
    assert [release["part"], national["part"]] == ["national_release", "national"]
    for part in (release, national):
        assert (part["finished"], part["stopped_at"]) == (True, None)
        assert part["run"]["release_candidate"] is True
        assert part["run"]["mode"] == "enforce"
        assert {stage["status"] for stage in part["stages"]} == {"passed"}
    assert [stage["stage"] for stage in release["stages"]] == ["national_release.final"]
    assert [stage["stage"] for stage in national["stages"]] == [
        "national.preflight",
        "national.end",
    ]
    assert payload["posture"] == "release_cut"
    assert set(payload["gates"]) == set(uk_part_ids("national"))
    written = json.loads(arguments["report_path"].read_text(encoding="utf-8"))
    assert written["blocked_at_phase"] is None


def _failing_registry(entry_stage: str) -> tuple[dict, str]:
    """The stub registry with the check of the first release-blocking entry
    of ``entry_stage`` failing, and that entry's id."""
    from microcosm.build.gate_battery import FunctionBinding
    from microcosm.build.gates import GateResult

    registry = _stub_registry()
    entry = next(
        entry
        for entry in load_country_spec("uk").gates.gates
        if entry.phase == entry_stage and entry.criticality == "release_blocking"
    )
    stub = registry[entry.gate]
    registry[entry.gate] = FunctionBinding(
        name=entry.gate,
        gate=lambda **_kwargs: GateResult(
            name=entry.gate, passed=False, failures=("synthetic failure",)
        ),
        parameter_keys=stub.parameter_keys,
    )
    return registry, entry.id


def test_a_blocked_certification_records_its_block_as_today(
    tmp_path: Path, monkeypatch
):
    """A candidate whose ``national.preflight`` blocks stops with
    ``StageBlockedError`` from the ``national`` part's run, whose file is
    written stopped there, and ``release_cut_gates.json`` is written as today:
    ``blocked_at_phase`` names the stage, and it has no ``posture`` or
    ``aggregate_admin_measurement``."""
    from microcosm.build.check_run import StageBlockedError

    registry, entry_id = _failing_registry("national.preflight")
    arguments = _national_part_arguments(tmp_path, monkeypatch, registry)
    national_path = tmp_path / "build" / "national.check_results.json"
    with pytest.raises(StageBlockedError) as stopped:
        run_uk_national_part(object(), results_path=national_path, **arguments)
    assert stopped.value.stopped_at == "national.preflight"
    assert entry_id in stopped.value.blocking_gate_ids
    written = json.loads(arguments["report_path"].read_text(encoding="utf-8"))
    assert written["blocked_at_phase"] == "national.preflight"
    assert written["gates"][entry_id]["status"] == "failed"
    assert "posture" not in written
    assert "aggregate_admin_measurement" not in written
    part = _part_file(national_path)
    assert part["stopped_at"] == "national.preflight"


def test_the_record_certifies_both_calibration_stages(green_certification_inputs):
    """A ``terminal_gates.json`` holding both calibration stages composes the
    record's ``calibration_seam`` part with every entry of the calibration
    part passed; one holding only ``calibration.end`` is refused."""
    certification = compose_uk_release_certification(**green_certification_inputs)
    seam = certification["uk"]["parts"]["calibration_seam"]
    assert seam["phases"] == ["calibration.household_base", "calibration.end"]
    assert seam["statuses"] == {"passed": len(uk_part_ids("calibration"))}
    assert seam["entry_ids"] == sorted(uk_part_ids("calibration"))

    household_base = {
        entry.id
        for entry in load_country_spec("uk").gates.gates
        if entry.phase == "calibration.household_base"
    }

    def end_stage_only(payload):
        payload["phases"] = ["calibration.end"]
        payload["phases_evaluated"] = ["calibration.end"]
        for entry_id in household_base:
            del payload["gates"][entry_id]

    _rewrite_seam_part(green_certification_inputs, end_stage_only)
    with pytest.raises(UKReleaseCertificationError, match="calibration_seam"):
        compose_uk_release_certification(**green_certification_inputs)


def test_the_national_release_part_is_left_out_like_the_local_parts():
    """The certifier's own checks are decided in their own part file, not
    in the three reports the record composes, so the record leaves their
    entries out as it does the local-area parts', the national build's feed
    pin (``national_feed``) and the promotion parts' (2.1 · 5), decided when a
    build is promoted."""
    assert set(release_certification.UK_CERTIFICATION_EXCLUDED_GATE_IDS) == (
        set(uk_part_ids("local"))
        | set(uk_part_ids("local_diagnostic"))
        | set(uk_part_ids("local_release"))
        | set(uk_part_ids("national_release"))
        | set(uk_part_ids("national_feed"))
        | set(uk_part_ids("national_promotion"))
        | set(uk_part_ids("local_promotion"))
    )
    assert set(uk_part_ids("national_promotion")) == {
        "uk_national_build_commit_on_main",
        "uk_national_reference_is_current_build",
        "uk_national_current_build_comparison",
    }
    assert set(uk_part_ids("local_promotion")) == {
        "uk_local_build_commit_on_main",
        "uk_local_current_build_comparison",
    }
    assert len(uk_part_ids("national_release")) == 5
    certified_parts = {
        str(spec["part"])
        for spec in release_certification._CERTIFICATION_PARTS.values()
    }
    assert "national_release" not in certified_parts


def test_the_promotion_parts_are_left_out_like_the_local_parts(
    green_certification_inputs, monkeypatch
):
    """No national part evaluates a promotion entry: they are evaluated at
    promotion, against the then-current build (2.1 · 5). The record composed
    from the three national part files certifies and lists both promotion
    entries among its excluded entries; without that exclusion, the
    composer refuses each as a certification gap."""
    promotion_ids = set(uk_part_ids("national_promotion")) | set(
        uk_part_ids("local_promotion")
    )
    assert promotion_ids == {
        "uk_national_build_commit_on_main",
        "uk_national_reference_is_current_build",
        "uk_national_current_build_comparison",
        "uk_local_build_commit_on_main",
        "uk_local_current_build_comparison",
    }
    assert promotion_ids <= set(
        release_certification.UK_CERTIFICATION_EXCLUDED_GATE_IDS
    )
    certification = compose_uk_release_certification(**green_certification_inputs)
    assert promotion_ids <= set(
        certification["uk"]["spec"]["certification_excluded_gate_ids"]
    )
    for entry_id in sorted(promotion_ids):
        monkeypatch.setattr(
            release_certification,
            "UK_CERTIFICATION_EXCLUDED_GATE_IDS",
            frozenset(
                release_certification.UK_CERTIFICATION_EXCLUDED_GATE_IDS - {entry_id}
            ),
        )
        with pytest.raises(
            UKReleaseCertificationError, match=rf"certification gap.*{entry_id}"
        ):
            compose_uk_release_certification(**green_certification_inputs)
        monkeypatch.undo()


def test_a_waived_feed_pin_leaves_certification_unchanged(
    green_certification_inputs, monkeypatch
):
    """The feed pin entry, which ``--allow-unpinned-feed`` waives, is decided
    in the national build's ``national_feed`` part file, which certification
    neither reads nor certifies: the record leaves the entry out as it leaves
    out the local-area parts', and certifies the three parts it certified
    before, so a national build made with the option certifies as one made
    without it. Left in, the entry is a certification gap."""
    (feed_entry,) = uk_part_ids("national_feed")
    assert feed_entry == "uk_national_ledger_feed_pin"
    certified_parts = {
        str(spec["part"])
        for spec in release_certification._CERTIFICATION_PARTS.values()
    }
    assert certified_parts == {"spine", "calibration", "national"}
    certification = compose_uk_release_certification(**green_certification_inputs)
    assert certification["certified"] is True
    spec = certification["uk"]["spec"]
    assert feed_entry in spec["certification_excluded_gate_ids"]
    assert "national_feed.pin" in spec["declared_phases"]
    assert not any(
        feed_entry in part["entry_ids"]
        for part in certification["uk"]["parts"].values()
    )
    assert len(certification["uk"]["parts"]["calibration_seam"]["entry_ids"]) == 14
    monkeypatch.setattr(
        release_certification,
        "UK_CERTIFICATION_EXCLUDED_GATE_IDS",
        release_certification.UK_CERTIFICATION_EXCLUDED_GATE_IDS - {feed_entry},
    )
    with pytest.raises(UKReleaseCertificationError, match="certification gap") as gap:
        compose_uk_release_certification(**green_certification_inputs)
    assert feed_entry in str(gap.value)


def test_manifest_digests_do_not_depend_on_condition_values():
    """The digests of a part whose entries apply under a condition are the
    same whichever value a run states for it: they hash the declarations."""
    from microcosm.build.check_registry import check_bindings
    from microcosm.build.gate_battery import GateBatteryRun

    manifest = release_certification._uk_part("calibration")

    def digests(national_role: bool) -> dict[str, str]:
        run = GateBatteryRun(
            manifest,
            release_id="uk-digest-test",
            report_path=Path("/dev/null"),
            release_candidate=False,
            registry=check_bindings("uk"),
            conditions={
                "uk_national_role": national_role,
                "uk_household_base_from_file": national_role,
            },
        )
        return {
            "gates_manifest_sha256": run.gates_manifest_sha256,
            "policy_sha256": run.policy_sha256,
            "spec_fingerprint": run.spec_fingerprint,
        }

    assert digests(True) == digests(False)
    assert release_certification._part_digests("calibration") == digests(True)
