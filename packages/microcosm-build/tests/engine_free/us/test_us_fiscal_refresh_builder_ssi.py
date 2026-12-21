"""The SSI helpers of the US fiscal-refresh builder: December amounts, the child
probe, the registry's band targets, the delivered-weight prior and the delivery
gate. Runs of the whole builder stay in ``test_us_fiscal_refresh_builder.py``."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from test_support.microcosm_build.us_fiscal_refresh_builder import (
    load_builder_module,
    ssi_prior_final_artifact_payload,
)
from test_support.microcosm_build.us_national_gate_battery import (
    armed_national_gate_battery,
)


def test_ssi_candidate_amount_uses_december_person_values() -> None:
    builder = load_builder_module()

    class FakeSimulation:
        def calculate(self, variable, *, period, map_to):
            assert variable == "uncapped_ssi"
            assert period == "2024-12"
            assert map_to == "person"
            return np.asarray([0.0, 125.0, -2.0])

    values = builder._ssi_person_uncapped_amount(
        SimpleNamespace(),
        simulation=FakeSimulation(),
    )

    np.testing.assert_array_equal(values, np.asarray([0.0, 125.0, -2.0]))


def test_child_ssi_probe_uses_complete_households_and_preserves_teen_criteria(
    monkeypatch,
) -> None:
    builder = load_builder_module()
    # Household 1 has young children and both true and false criteria
    # among teens and parents. Household 2 has a teen and no younger child.
    criteria = [True, True, False, True, False, False, True, True, False]
    person = pd.DataFrame(
        {
            "person_id": [86, 55, 31, 99, 43, 42, 60, 17, 77],
            "person_household_id": [2, 1, 1, 3, 1, 1, 2, 1, 1],
            "age": [17, 40, 14, 18, 15, 0, 49, 16, 41],
            "meets_ssi_disability_criteria": criteria,
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": [1, 2, 3]}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.ones(3), WeightKind.DESIGN)},
    )
    calls = []

    def amounts(subset, *, maximum_microsim_batch_size, refuse_population_aggregates):
        assert maximum_microsim_batch_size == 3
        assert refuse_population_aggregates is True
        rows = subset.table("person")
        flags = rows["meets_ssi_disability_criteria"].to_numpy()
        ids = rows["person_id"].to_numpy()
        calls.append(dict(zip(ids, flags, strict=True)))
        return np.where(flags, ids, -ids).astype(float)

    monkeypatch.setattr(builder, "_ssi_person_uncapped_amount", amounts)
    result = builder._child_ssi_probe_amounts(frame, maximum_microsim_batch_size=3)

    assert len(calls) == 2
    mixed = {55: True, 31: True, 43: False, 42: True, 17: True, 77: False}
    assert mixed in calls
    assert {86: True, 60: True} in calls
    np.testing.assert_array_equal(result, [86, 55, 31, 0, -43, 42, 60, 17, -77])

    calls.clear()
    fixed = np.array(criteria)
    fixed[5] = True  # Only the infant meets the fixed cutoff.
    result = builder._child_ssi_probe_amounts(
        frame, fixed, maximum_microsim_batch_size=3
    )
    assert len(calls) == 2
    assert (mixed | {31: False}) in calls
    assert {86: True, 60: True} in calls
    np.testing.assert_array_equal(result, [86, 55, -31, 0, -43, 42, 60, 17, -77])
    np.testing.assert_array_equal(
        frame.table("person")["meets_ssi_disability_criteria"], criteria
    )


def _band_spec(value, lower, upper, name, *, role=None, extra=None):
    """A minimal registry target spec carrying first-class age bounds."""
    metadata = {
        "target_role": role,
        "age_lower_bound": lower,
        "age_upper_bound": upper,
        **(extra or {}),
    }
    return SimpleNamespace(value=value, metadata=metadata, name=name)


def test_ssi_band_targets_from_registry_read_the_ledger_band_specs() -> None:
    builder = load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    # The real feed's under-18 fact carries an explicit "age >= 0"
    # constraint, so its lower bound compiles as "0", not "-inf"; ages are
    # nonnegative, so both mean the same stratum (PR #477 review finding 1).
    specs = (
        _band_spec(1_001_922.0, "0", "18", "under-18", role=role),
        _band_spec(3_905_779.0, "18", "65", "18-64", role=role),
        _band_spec(2_382_142.0, "65", "inf", "65-plus", role=role),
        SimpleNamespace(value=9.0, metadata={"target_role": "other"}, name="unrelated"),
    )
    assert builder._ssi_take_up_band_targets_from_registry(specs) == {
        "under_18": pytest.approx(1_001_922.0),
        "18_64": pytest.approx(3_905_779.0),
        "65_plus": pytest.approx(2_382_142.0),
    }


def test_ssi_band_targets_accept_unbounded_lower_edge_spelling() -> None:
    builder = load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (
        _band_spec(1_001_922.0, "-inf", "18", "under-18", role=role),
        _band_spec(3_905_779.0, "18", "65", "18-64", role=role),
        _band_spec(2_382_142.0, "65", "inf", "65-plus", role=role),
    )
    assert builder._ssi_take_up_band_targets_from_registry(specs)[
        "under_18"
    ] == pytest.approx(1_001_922.0)


def test_ssi_band_targets_fail_closed_when_a_band_is_missing() -> None:
    builder = load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (
        _band_spec(1_001_922.0, "-inf", "18", "under-18", role=role),
        _band_spec(2_382_142.0, "65", "inf", "65-plus", role=role),
    )
    with pytest.raises(RuntimeError, match=r"missing band\(s\) \['18_64'\]"):
        builder._ssi_take_up_band_targets_from_registry(specs)


def test_ssi_band_targets_reject_unrecognized_bounds() -> None:
    builder = load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (_band_spec(1_001_922.0, "-inf", "19", "off-by-one", role=role),)
    with pytest.raises(RuntimeError, match="unrecognized age bounds"):
        builder._ssi_take_up_band_targets_from_registry(specs)


def test_ssi_band_targets_reject_duplicate_bands() -> None:
    builder = load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (
        _band_spec(1_001_922.0, "-inf", "18", "under-18", role=role),
        _band_spec(999_999.0, "-inf", "18", "under-18-again", role=role),
    )
    with pytest.raises(RuntimeError, match="duplicate registry targets"):
        builder._ssi_take_up_band_targets_from_registry(specs)


def test_ssi_band_targets_reject_nonpositive_values() -> None:
    builder = load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (_band_spec(0.0, "-inf", "18", "under-18", role=role),)
    with pytest.raises(RuntimeError, match="finite and positive"):
        builder._ssi_take_up_band_targets_from_registry(specs)


# --- SSI take-up delivered-weight prior basis + delivery gate (#507/#508) ---

_SSI_BAND_TARGETS = {
    "under_18": 1_001_922.0,
    "18_64": 3_905_779.0,
    "65_plus": 2_382_142.0,
}


def test_ssi_prior_weight_basis_loads_a_prior_final_artifact(tmp_path) -> None:
    builder = load_builder_module()
    path = tmp_path / "us_ssi_take_up.json"
    path.write_text(json.dumps(ssi_prior_final_artifact_payload()))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()

    basis = builder._load_ssi_take_up_prior_weight_basis(
        path, targets=_SSI_BAND_TARGETS, expected_sha256=sha
    )

    assert basis.kind == "release_artifact"
    assert basis.source_schema_version == 2
    assert basis.source_sha256 == sha
    aged = basis.band("65_plus")
    assert aged.candidate_capacity == pytest.approx(3_995_000.0)
    assert aged.reporter_candidate_floor == pytest.approx(900_000.0)
    assert (
        builder._load_ssi_take_up_prior_weight_basis(
            None, targets=_SSI_BAND_TARGETS, expected_sha256=None
        )
        is None
    )


def test_ssi_prior_weight_basis_fails_fast_on_bad_artifacts(tmp_path) -> None:
    builder = load_builder_module()
    valid = tmp_path / "us_ssi_take_up.json"
    valid.write_text(json.dumps(ssi_prior_final_artifact_payload()))
    valid_sha = hashlib.sha256(valid.read_bytes()).hexdigest()

    # The sha256 pin is the trust receipt (microcosm#507 sol review
    # finding 1): no pin, wrong pin, and a pin without a path all fail fast.
    with pytest.raises(RuntimeError, match="companion"):
        builder._load_ssi_take_up_prior_weight_basis(
            valid, targets=_SSI_BAND_TARGETS, expected_sha256=None
        )
    with pytest.raises(RuntimeError, match="not the pinned"):
        builder._load_ssi_take_up_prior_weight_basis(
            valid, targets=_SSI_BAND_TARGETS, expected_sha256="ab" * 32
        )
    with pytest.raises(RuntimeError, match="requires"):
        builder._load_ssi_take_up_prior_weight_basis(
            None, targets=_SSI_BAND_TARGETS, expected_sha256=valid_sha
        )

    with pytest.raises(RuntimeError, match="does not exist"):
        builder._load_ssi_take_up_prior_weight_basis(
            tmp_path / "missing.json",
            targets=_SSI_BAND_TARGETS,
            expected_sha256=valid_sha,
        )

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json")
    with pytest.raises(RuntimeError, match="not valid JSON"):
        builder._load_ssi_take_up_prior_weight_basis(
            invalid,
            targets=_SSI_BAND_TARGETS,
            expected_sha256=hashlib.sha256(invalid.read_bytes()).hexdigest(),
        )

    # A basis measured against a different SSA band target contract must be
    # refused — one coherent target system (microcosm#508).
    drifted_payload = ssi_prior_final_artifact_payload()
    drifted_payload["age_bands"][2]["target"] = 2_000_000.0
    drifted = tmp_path / "drifted.json"
    drifted.write_text(json.dumps(drifted_payload))
    with pytest.raises(RuntimeError, match="target contract"):
        builder._load_ssi_take_up_prior_weight_basis(
            drifted,
            targets=_SSI_BAND_TARGETS,
            expected_sha256=hashlib.sha256(drifted.read_bytes()).hexdigest(),
        )


def test_ssi_prior_weight_basis_flag_defaults_to_none(monkeypatch, tmp_path) -> None:
    builder = load_builder_module()
    base_argv = [
        "build_us_fiscal_refresh_release.py",
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        "release",
    ]
    monkeypatch.setattr(sys, "argv", base_argv)
    assert builder._parse_args().ssi_take_up_prior_weight_basis is None

    basis_path = tmp_path / "us_ssi_take_up.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *base_argv,
            "--ssi-take-up-prior-weight-basis",
            str(basis_path),
            "--ssi-take-up-prior-weight-basis-sha256",
            "ab" * 32,
        ],
    )
    args = builder._parse_args()
    assert args.ssi_take_up_prior_weight_basis == basis_path
    assert args.ssi_take_up_prior_weight_basis_sha256 == "ab" * 32


def _ssi_delivery_diagnostics(selected: dict[str, float]) -> dict:
    return {
        "schema_version": 4,
        "measurement_phase": "release_final",
        "age_bands": [
            {
                "age_band": key,
                "target": _SSI_BAND_TARGETS[key],
                "selected_recipient_weight": selected[key],
            }
            for key in _SSI_BAND_TARGETS
        ],
    }


def test_enforce_ssi_delivery_returns_batch_failures_and_writes_the_basis(
    tmp_path,
) -> None:
    """A delivery miss returns batchable failures instead of raising.

    microcosm#547: the old in-place raise destroyed the failed run's
    calibration diagnostics and skipped every other terminal gate group.
    The failures now join the #437 batch; the basis artifact write — the
    retry remedy — is unchanged.
    """
    builder = load_builder_module()
    # Build N's measured delivery: 65+ landed 0.98M against 2.38M — the
    # microcosm#507 collapse — while under-18 stays fenced (#453/#509).
    diagnostics = _ssi_delivery_diagnostics(
        {"under_18": 120_000.0, "18_64": 4_100_000.0, "65_plus": 984_000.0}
    )
    release_dir = tmp_path / "release"
    release_dir.mkdir()

    with armed_national_gate_battery(builder, tmp_path / "out"):
        failures, gate_result = builder._enforce_ssi_take_up_delivery(
            diagnostics,
            targets=_SSI_BAND_TARGETS,
            release_dir=release_dir,
            telemetry=None,
        )

    assert failures
    # The returned gate result is the manifest receipt for this run.
    assert not gate_result.passed
    assert all(failure.startswith("SSI take-up deliver") for failure in failures)
    assert any("--ssi-take-up-prior-weight-basis" in failure for failure in failures)
    written_path = release_dir / "us_ssi_take_up.json"
    written = json.loads(written_path.read_text())
    assert written == diagnostics
    # The failure itself hands the operator BOTH halves of the retry remedy:
    # the artifact path and its sha256 pin (a failed attempt never reaches
    # the release manifest that would otherwise carry the hash).
    written_sha = hashlib.sha256(written_path.read_bytes()).hexdigest()
    assert any(written_sha in failure for failure in failures)


def test_enforce_ssi_delivery_passes_in_tolerance_and_writes_nothing(
    tmp_path,
) -> None:
    builder = load_builder_module()
    diagnostics = _ssi_delivery_diagnostics(
        {
            "under_18": 120_000.0,  # fenced: an 88% miss must not fail
            "18_64": 3_900_000.0,
            "65_plus": 2_350_000.0,
        }
    )
    release_dir = tmp_path / "release"
    release_dir.mkdir()

    with armed_national_gate_battery(builder, tmp_path / "out"):
        failures, gate_result = builder._enforce_ssi_take_up_delivery(
            diagnostics,
            targets=_SSI_BAND_TARGETS,
            release_dir=release_dir,
            telemetry=None,
        )

    assert failures == []
    assert gate_result.passed
    # No fences on this sparse-shaped call: full enforcement documented.
    assert gate_result.details["adjudication_fenced_band_keys"] == []
    assert not (release_dir / "us_ssi_take_up.json").exists()


def test_enforce_ssi_delivery_survives_unwritable_retry_artifact(
    tmp_path,
) -> None:
    """A nonfinite delivery fails the gate AND breaks the retry writer.

    The strict-JSON basis writer (allow_nan=False) raises on the very
    diagnostics that fail the gate; the reporting crash must not mask the
    gate failure or destroy the diagnostics artifact downstream
    (microcosm#547, confirm round 2 finding 1). The failure line tells the
    retry it must recompute delivery itself.
    """
    builder = load_builder_module()
    diagnostics = _ssi_delivery_diagnostics(
        {"under_18": 120_000.0, "18_64": float("nan"), "65_plus": 984_000.0}
    )
    release_dir = tmp_path / "release"
    release_dir.mkdir()

    with armed_national_gate_battery(builder, tmp_path / "out"):
        failures, gate_result = builder._enforce_ssi_take_up_delivery(
            diagnostics,
            targets=_SSI_BAND_TARGETS,
            release_dir=release_dir,
            telemetry=None,
        )

    assert failures
    assert not gate_result.passed
    assert failures[0].startswith("SSI take-up delivery failed:")
    assert any("could NOT be written" in failure for failure in failures)
    # json.dumps runs before write_text, so no partial artifact exists.
    assert not (release_dir / "us_ssi_take_up.json").exists()
