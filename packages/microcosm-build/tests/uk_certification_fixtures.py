"""Shared green-certification fixtures for UK release tests."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import (
    BlockingMode,
    EvidenceContext,
    FunctionBinding,
    GateBatteryRun,
)
from microcosm.build.gates import GateResult
from microcosm.build.uk_runtime.calibration_run import (
    UK_CALIBRATION_GATE_SCOPE,
    UK_NATIONAL_GATE_SCOPE,
    UK_SPINE_GATE_SCOPE,
    uk_scoped_gate_manifest,
)
from microcosm.build.uk_runtime.release_certification import (
    uk_release_cut_scope_exclusions,
)
from test_support.microcosm_build.uk_full_build_cli import (
    patch_support_register,
    synthetic_spine_geography,
)
from test_support.microcosm_build.uk_reform_validation import (
    write_complete_uk_reform_validation,
)

#: The projection source the stub seam records on its fence: the certifier
#: requires an installed engine there. The version matches the runtime the
#: assembler fixture writes into its diagnostics.
STUB_PROJECTION_ENGINE = "policyengine-uk==2.89.0"


GREEN_SINCE_BASELINE_MASS = {
    "baseline": "microcosm-uk-2024-25-national@uk-frs-calibration-attempt-20261107T020434Z-eeb6093e",
    "ratios": {"employment_income": 1.02, "dividend_income": 0.97},
    "left": {
        "gift_aid": {
            "reason": "thin",
            "last_ratio": 0.9,
            "last_build": "microcosm-uk-2024-25-national@uk-frs-calibration-attempt-20261107T020434Z-eeb6093e",
        }
    },
}
GREEN_SINCE_BASELINE_COVERAGE = {
    "baseline": GREEN_SINCE_BASELINE_MASS["baseline"],
    "inputs": ["dividend_income", "employment_income", "gift_aid"],
    "dropped": ["gift_aid"],
}


def stub_registry():
    """Return a registry that passes every declared gate over the real spec."""

    spec = load_country_spec("uk").gates
    parameter_keys: dict[str, set[str]] = {}
    for entry in spec.gates:
        parameter_keys.setdefault(entry.gate, set()).update(entry.parameters)

    details_by_gate = {
        "uk_cgt_projection_entrants": {"projection_engine": STUB_PROJECTION_ENGINE},
        # The release cut's change since the baseline (the review of
        # microcosm#1574): the certification records it from these two gates.
        "uk_input_mass_parity": {"since_baseline": GREEN_SINCE_BASELINE_MASS},
        "uk_release_input_coverage": {"since_baseline": GREEN_SINCE_BASELINE_COVERAGE},
    }

    def passing(name):
        def gate(**_kwargs):
            return GateResult(
                name=name, passed=True, details=details_by_gate.get(name, {})
            )

        return gate

    return {
        gate: FunctionBinding(
            name=gate,
            gate=passing(gate),
            parameter_keys=frozenset(keys),
        )
        for gate, keys in parameter_keys.items()
    }


def write_part(
    path: Path,
    scope,
    phases,
    *,
    release_id,
    release_candidate,
    release_evidence=None,
    augment=None,
    block_phase=None,
):
    registry = stub_registry()
    manifest = uk_scoped_gate_manifest(
        frozenset(scope),
        phases=tuple(phases),
        policy_suffix={
            frozenset(UK_SPINE_GATE_SCOPE): "spine_build_scope",
            frozenset(UK_CALIBRATION_GATE_SCOPE): "calibration_seam_scope",
            frozenset(UK_NATIONAL_GATE_SCOPE): "release_cut_scope",
        }[frozenset(scope)],
    )
    battery = GateBatteryRun(
        manifest,
        release_id=release_id,
        report_path=path,
        release_candidate=release_candidate,
        registry=registry,
        release_evidence=release_evidence or {},
    )
    for phase in phases:
        battery.run_phase(phase, EvidenceContext(artifacts={}))
        battery.enforce(phase, mode=BlockingMode.MARKS_ARTIFACT)
    payload = battery.report_payload()
    if augment:
        payload.update(augment)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


#: The parent spine the green fixture's calibration recorded.
GREEN_PARENT_SPINE_SHA256 = "a" * 64
#: The build the green fixture certifies, as its build record names it.
GREEN_BUILD_ID = "uk-frs-calibration-attempt-20261201T090000Z-0a1b2c3d"
#: The build record file's digest; the fixture keeps the record in memory.
GREEN_BUILD_RECORD_SHA256 = "d" * 64
#: The commit that built the build, and the clean checkout that certified it.
GREEN_BUILD_COMMIT = "0123456789abcdef0123456789abcdef01234567"
GREEN_CERTIFYING_CODE = {
    "repository": "PolicyEngine/microcosm",
    "git_commit": "89abcdef0123456789abcdef0123456789abcdef",
    "git_dirty": False,
}
GREEN_CHANGED_SINCE_BUILD = ("docs/uk-cut-anyone.md",)


#: The reference the green fixture's cut recorded (microcosm#1095).
GREEN_REFERENCE_RECORD = {
    "kind": "uk_cut_reference",
    "schema_version": 1,
    "release": "microcosm-uk-2024-25-national",
    "build": "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e",
    "repo_id": "policyengine/populace-uk-private",
    "path_in_repo": (
        "releases/microcosm-uk-2024-25-national/"
        "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e/microcosm_uk_2024_25.h5"
    ),
    "filename": "microcosm_uk_2024_25.h5",
    "sha256": "9" * 64,
    "size_bytes": 1,
    "built_with_model_package": {"name": "policyengine-uk", "version": "2.174.1"},
    "built_with_core_package": {"name": "policyengine-core", "version": "3.33.3"},
    "evidence": {
        "key": "release_certification",
        "filename": "release_certification.json",
        "sha256": "8" * 64,
    },
    "resolved_at": "2026-11-10T12:00:00Z",
    "selection": "current",
}
GREEN_REFERENCE_LABEL = (
    f"{GREEN_REFERENCE_RECORD['release']}@{GREEN_REFERENCE_RECORD['build']}"
)


def green_score_receipt(candidate_sha: str) -> dict:
    """A score receipt the certifier accepts: measured on the candidate's
    bytes against the cut's reference, on a closed common surface."""

    targets = {
        "candidate_lower_count": 293,
        "reference_lower_count": 12,
        "equal_count": 2,
    }
    return {
        "artifacts": {
            "candidate": {"sha256": candidate_sha, "size_bytes": 15},
            "reference": {
                "label": GREEN_REFERENCE_LABEL,
                "sha256": GREEN_REFERENCE_RECORD["sha256"],
                "size_bytes": 1,
            },
        },
        "candidate_full_loss": 0.0096,
        "reference_full_loss": 0.0101,
        "head_to_head": {
            "schema_version": 1,
            "decision": "owner_decides",
            "no_threshold_applied": True,
            "loss": {
                "candidate": 0.0096,
                "reference": 0.0101,
                "candidate_minus_reference": 0.0096 - 0.0101,
            },
            "targets": {**targets, "compared": []},
            "by_family": {},
        },
        "reference_unresolvable_pruned": {
            "n_pruned": 0,
            "n_scored": 307,
            "n_surface": 307,
            "pruned_targets": {},
            "measures": [],
            "families": {},
            "reviewed_register": {
                "resource": "reference_unresolvable_measures.json",
                "sha256": None,
                "reference": GREEN_REFERENCE_LABEL,
                "entries_used": {},
            },
            "note": "nothing pruned",
        },
        "reference": dict(GREEN_REFERENCE_RECORD),
        "evaluation": {
            "schema_version": 2,
            "rule": "microcosm#1095: the candidate and the current build",
            "reference": GREEN_REFERENCE_LABEL,
            "scored_surface": {"n_scored": 307, "n_pruned": 0, "n_surface": 307},
            "losses": {"candidate_full_loss": 0.0096, "reference_full_loss": 0.0101},
            "targets": targets,
            "no_threshold_applied": True,
        },
    }


@pytest.fixture(name="green_certification_inputs")
def green_certification_inputs(tmp_path: Path, monkeypatch):
    """Three green parts plus a closed identity join.

    The spine sidecar describes a spine of one geographic clone whose
    geography binding is a release's (microcosm#931): the stand-in spine's
    block, whose toy support pins the fixture registers as sources.yaml's
    conditioned supports for the test (``patch_support_register``).
    """

    candidate = tmp_path / "microcosm_uk_2024_25.h5"
    candidate.write_bytes(b"candidate-bytes")
    candidate_sha = sha256(candidate)
    diagnostics = tmp_path / "calibration_diagnostics.json"
    diagnostics.write_text('{"targets": []}', encoding="utf-8")
    diagnostics_sha = sha256(diagnostics)

    spine_report = tmp_path / "spine.spine_gates.json"
    write_part(
        spine_report,
        UK_SPINE_GATE_SCOPE,
        ("assembled", "transferred"),
        release_id="uk-frs-spine-test",
        release_candidate=True,
    )
    seam_report = tmp_path / "terminal_gates.json"
    write_part(
        seam_report,
        UK_CALIBRATION_GATE_SCOPE,
        ("terminal",),
        release_id="dev-seam-test",
        release_candidate=False,
        release_evidence={"calibration_diagnostics_sha256": diagnostics_sha},
        augment={
            "posture": "calibration_seam",
            "scope_exclusions": {},
            "aggregate_admin_measurement": {},
        },
    )
    release_cut_report = tmp_path / "release_cut_gates.json"
    write_part(
        release_cut_report,
        UK_NATIONAL_GATE_SCOPE,
        ("preflight", "terminal"),
        release_id="uk-757-first-certified-cut",
        release_candidate=True,
        release_evidence={"calibration_diagnostics_sha256": diagnostics_sha},
        augment={
            "posture": "release_cut",
            "scope_exclusions": uk_release_cut_scope_exclusions(),
            "aggregate_admin_measurement": {},
        },
    )
    seam_report_sha = sha256(seam_report)
    patch_support_register(monkeypatch)
    sidecar = {
        "stages": ["frs_spine"],
        "spine_gate_report": {
            "path": str(spine_report),
            "sha256": sha256(spine_report),
        },
        "geographic_clone_count": 1,
        "geography": synthetic_spine_geography(),
    }
    build_record = {
        "build_id": GREEN_BUILD_ID,
        "run_config": {
            "doctrine": {"epochs": 1500},
            "doctrine_overrides": {"epochs": {"default": 256, "effective": 1500}},
        },
        "spine_provenance": {
            "spine_gate_report": {"sha256": sha256(spine_report)},
        },
        # The parent the calibration consumed, recorded twice as the seam
        # writes it; the certifier binds the supplied spine to it.
        "input_posture": {
            "tier": "staging_candidate",
            "sha256": GREEN_PARENT_SPINE_SHA256,
            "size_bytes": 1,
        },
        "source_pins": {
            "input_h5": {"sha256": GREEN_PARENT_SPINE_SHA256, "size_bytes": 1}
        },
        "artifacts": {
            "staging_h5": {"sha256": candidate_sha},
            "diagnostics_json": {"sha256": diagnostics_sha},
            "terminal_gate_json": {"sha256": seam_report_sha},
        },
    }
    score_receipt = tmp_path / "score_vs_reference.json"
    score_receipt.write_text(
        json.dumps(green_score_receipt(candidate_sha)), encoding="utf-8"
    )
    # Every configured reform scored on the candidate (the reform
    # validation step of the cut).
    reform_validation = write_complete_uk_reform_validation(
        tmp_path / "reform_validation.json",
        dataset_sha256=candidate_sha,
        release_id="uk-757-first-certified-cut",
    )
    return {
        "release_id": "uk-757-first-certified-cut",
        "candidate_name": "microcosm_uk_2024_25",
        "candidate_path": candidate,
        "candidate_sha256": candidate_sha,
        "spine_sha256": GREEN_PARENT_SPINE_SHA256,
        "spine_report_path": spine_report,
        "seam_report_path": seam_report,
        "release_cut_report_path": release_cut_report,
        "spine_sidecar": sidecar,
        "build_record": build_record,
        "build_record_sha256": GREEN_BUILD_RECORD_SHA256,
        "code": dict(GREEN_CERTIFYING_CODE),
        "build_commit": GREEN_BUILD_COMMIT,
        "changed_since_build": list(GREEN_CHANGED_SINCE_BUILD),
        "score_receipt_path": score_receipt,
        "reform_validation_path": reform_validation,
        "reference_record": dict(GREEN_REFERENCE_RECORD),
        "exclusions_evaluated_on": date(2026, 8, 27),
        "certification_path": tmp_path / "release_certification.json",
    }
