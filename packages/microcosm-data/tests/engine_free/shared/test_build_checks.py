"""The checks a build runs on its finished release directory.

A build's last step (US certification, the UK national and dense
assemblers, the US annual assembler, the US local-area writer's package
stage and BE's assembly) refuses a reform validation that skipped its
out-of-sample reforms and progress uploads that never arrived, runs the
release contract's data checks, and then records in ``build_manifest.json``
that it did. ``microcosm-publish-release-build`` then checks only the files,
their SHA-256 values and the manifests of a build that carries that record.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from microcosm.data import contract
from microcosm.data.build_checks import (
    ALLOW_INCOMPLETE_REFORM_VALIDATION,
    ALLOW_MISSING_STAGING,
    BUILD_CHECKS_FIELD,
    complete_build_checks,
    recorded_build_checks,
)
from microcosm.data.contract import CHECKSUMS_FILE, ReleaseContractError

BUILD = "populace-us-2024-test-build"
COMMAND = "tools/certify_build.py"
_NO_STAGING_BLOCK = object()
_UNDELIVERED = {"enabled": True, "run_id": "r", "uploads_succeeded": 0}
_DELIVERED = {"enabled": True, "run_id": "r", "uploads_succeeded": 3}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_folder(
    directory: Path,
    *,
    staging: object = _NO_STAGING_BLOCK,
    reform_validation: dict | None = None,
    ledger: bool = False,
) -> Path:
    """A finished build's release directory: its two manifests, and its
    reform validation and checksum ledger when asked for."""
    directory.mkdir(parents=True)
    build_manifest: dict[str, object] = {"release": directory.name, "build": BUILD}
    if staging is not _NO_STAGING_BLOCK:
        build_manifest["staging"] = staging
    (directory / "build_manifest.json").write_text(
        json.dumps(build_manifest, indent=2) + "\n"
    )
    (directory / "release_manifest.json").write_text(
        json.dumps({"release": directory.name, "build": BUILD}, indent=2) + "\n"
    )
    if reform_validation is not None:
        (directory / "reform_validation.json").write_text(json.dumps(reform_validation))
    if ledger:
        (directory / CHECKSUMS_FILE).write_text(
            "".join(
                f"{_sha256(directory / name)}  {name}\n"
                for name in ("build_manifest.json", "release_manifest.json")
            )
        )
    return directory


def _build_manifest(release_dir: Path) -> dict:
    return json.loads((release_dir / "build_manifest.json").read_text())


@pytest.fixture
def contract_calls(monkeypatch) -> list[tuple[str, Path, Path | None]]:
    """Each release contract the build checks run, in place of the real ones."""

    calls: list[tuple[str, Path, Path | None]] = []

    def certified_contract(release_dir, *, artifact_root=None):
        calls.append(("certified", Path(release_dir), artifact_root))
        return ["synthetic.json carries a synthetic finding"]

    def evidence_contract(release_dir):
        calls.append(("evidence", Path(release_dir), None))

    monkeypatch.setattr(contract, "validate_release_dir", certified_contract)
    monkeypatch.setattr(contract, "validate_evidence_release_dir", evidence_contract)
    return calls


def test_build_checks_run_the_release_contract_and_then_record_that_they_ran(
    tmp_path: Path, contract_calls
) -> None:
    release_dir = _build_folder(
        tmp_path / "microcosm-us-2024-national",
        staging=_DELIVERED,
        reform_validation={"out_of_sample_simulated": True},
        ledger=True,
    )
    release_manifest_before = (release_dir / "release_manifest.json").read_bytes()

    contract_warnings = complete_build_checks(
        release_dir, command=COMMAND, artifact_root=tmp_path / "artifacts"
    )

    assert contract_warnings == ["synthetic.json carries a synthetic finding"]
    assert contract_calls == [("certified", release_dir, tmp_path / "artifacts")]
    record = {
        "schema_version": 1,
        "build": BUILD,
        "command": COMMAND,
        "overrides": [],
    }
    assert _build_manifest(release_dir)[BUILD_CHECKS_FIELD] == record
    assert recorded_build_checks(release_dir) == record
    # Only the build manifest changes, and the ledger gives it its new digest.
    assert (release_dir / "release_manifest.json").read_bytes() == (
        release_manifest_before
    )
    assert (release_dir / CHECKSUMS_FILE).read_text().splitlines() == [
        f"{_sha256(release_dir / 'build_manifest.json')}  build_manifest.json",
        f"{_sha256(release_dir / 'release_manifest.json')}  release_manifest.json",
    ]


def test_an_evidence_tier_build_runs_the_evidence_contract(
    tmp_path: Path, contract_calls
) -> None:
    release_dir = _build_folder(tmp_path / "microcosm-us-2024-evidence")

    contract_warnings = complete_build_checks(
        release_dir, command=COMMAND, evidence_release=True
    )

    assert contract_warnings == []
    assert contract_calls == [("evidence", release_dir, None)]
    assert recorded_build_checks(release_dir) is not None


def test_a_build_the_release_contract_refuses_records_nothing(
    tmp_path: Path, monkeypatch
) -> None:
    release_dir = _build_folder(tmp_path / "microcosm-us-2024-national")

    def refusing_contract(directory, *, artifact_root=None):
        raise ReleaseContractError(
            Path(directory), ["calibration_diagnostics.json is missing a target."]
        )

    monkeypatch.setattr(contract, "validate_release_dir", refusing_contract)

    with pytest.raises(ReleaseContractError, match="missing a target"):
        complete_build_checks(release_dir, command=COMMAND)

    assert BUILD_CHECKS_FIELD not in _build_manifest(release_dir)
    assert recorded_build_checks(release_dir) is None


def test_build_checks_refuse_a_reform_validation_that_skipped_out_of_sample_reforms(
    tmp_path: Path, contract_calls
) -> None:
    release_dir = _build_folder(
        tmp_path / "microcosm-us-2024-national",
        reform_validation={"out_of_sample_simulated": False},
    )

    with pytest.raises(ReleaseContractError) as refused:
        complete_build_checks(release_dir, command=COMMAND)

    [failure] = refused.value.failures
    assert "out_of_sample_simulated=false" in failure
    assert ALLOW_INCOMPLETE_REFORM_VALIDATION in failure
    # Refused before the contract runs, and nothing is recorded.
    assert contract_calls == []
    assert recorded_build_checks(release_dir) is None

    complete_build_checks(
        release_dir, command=COMMAND, allow_incomplete_reform_validation=True
    )

    assert recorded_build_checks(release_dir)["overrides"] == [
        ALLOW_INCOMPLETE_REFORM_VALIDATION
    ]


def test_a_build_that_needs_a_reform_validation_is_refused_without_one(
    tmp_path: Path, contract_calls
) -> None:
    release_dir = _build_folder(tmp_path / "microcosm-us-2024-national")

    with pytest.raises(ReleaseContractError) as refused:
        complete_build_checks(
            release_dir, command=COMMAND, require_reform_validation=True
        )

    [failure] = refused.value.failures
    assert "reform_validation.json is missing" in failure
    assert ALLOW_INCOMPLETE_REFORM_VALIDATION in failure
    assert contract_calls == []

    # A build that need not carry one (every country's but the US's today) is
    # not refused for its absence.
    complete_build_checks(release_dir, command=COMMAND)
    assert recorded_build_checks(release_dir)["overrides"] == []


@pytest.mark.parametrize(
    ("staging", "refused"),
    [
        (_UNDELIVERED, True),
        (None, True),
        # A build certified separately: the certification's block and the
        # build's own under ``build`` must both have arrived.
        ({**_DELIVERED, "build": _UNDELIVERED}, True),
        ({**_DELIVERED, "build": _DELIVERED}, False),
        ({"enabled": False, "reason": "--no-staging"}, False),
        (_NO_STAGING_BLOCK, False),
    ],
    ids=[
        "undelivered",
        "null",
        "build-undelivered",
        "both-delivered",
        "opted-out",
        "no-staging-path",
    ],
)
def test_build_checks_refuse_progress_uploads_that_never_arrived(
    tmp_path: Path, contract_calls, staging, refused
) -> None:
    release_dir = _build_folder(
        tmp_path / "microcosm-us-2024-national", staging=staging
    )

    if not refused:
        complete_build_checks(release_dir, command=COMMAND)
        assert recorded_build_checks(release_dir)["overrides"] == []
        return
    with pytest.raises(ReleaseContractError) as refusal:
        complete_build_checks(release_dir, command=COMMAND)
    [failure] = refusal.value.failures
    assert "staging" in failure
    assert ALLOW_MISSING_STAGING in failure
    assert contract_calls == []

    complete_build_checks(release_dir, command=COMMAND, allow_missing_staging=True)

    assert recorded_build_checks(release_dir)["overrides"] == [ALLOW_MISSING_STAGING]


def test_a_build_made_from_a_published_base_leaves_the_base_s_files_to_it(
    tmp_path: Path, contract_calls
) -> None:
    """An annual build carries its published base build's reform validation
    and staging record, which that base's own checks judged; the annual
    assembler runs the contract only."""
    release_dir = _build_folder(
        tmp_path / "microcosm-us-2024-annual",
        staging=_UNDELIVERED,
        reform_validation={"out_of_sample_simulated": False},
    )

    complete_build_checks(
        release_dir,
        command="tools/assemble_us_annual_release_dir.py",
        check_reform_validation_and_staging=False,
    )

    assert len(contract_calls) == 1
    assert recorded_build_checks(release_dir)["command"] == (
        "tools/assemble_us_annual_release_dir.py"
    )


def test_overrides_an_earlier_step_was_given_are_recorded_but_lift_nothing(
    tmp_path: Path, contract_calls
) -> None:
    """Upload runs the checks a US certification could not finish, and its
    record keeps the overrides certification was given beside its own, in
    the build checks' order. Those earlier overrides lift no check here: a
    refusal needs the override given to this step."""
    release_dir = _build_folder(
        tmp_path / "microcosm-us-2024-national",
        staging=_UNDELIVERED,
        reform_validation={"out_of_sample_simulated": False},
    )

    for given, earlier in (
        (ALLOW_INCOMPLETE_REFORM_VALIDATION, ALLOW_MISSING_STAGING),
        (ALLOW_MISSING_STAGING, ALLOW_INCOMPLETE_REFORM_VALIDATION),
    ):
        with pytest.raises(ReleaseContractError) as refused:
            complete_build_checks(
                release_dir,
                command="microcosm-publish-release-build",
                allow_incomplete_reform_validation=(
                    given == ALLOW_INCOMPLETE_REFORM_VALIDATION
                ),
                allow_missing_staging=given == ALLOW_MISSING_STAGING,
                earlier_overrides=[earlier],
            )
        [failure] = refused.value.failures
        assert earlier in failure
    assert contract_calls == []
    assert recorded_build_checks(release_dir) is None


def test_the_record_lists_earlier_and_own_overrides_in_the_build_checks_order(
    tmp_path: Path, contract_calls
) -> None:
    release_dir = _build_folder(
        tmp_path / "microcosm-us-2024-national",
        staging=_UNDELIVERED,
        reform_validation={"out_of_sample_simulated": True},
    )

    complete_build_checks(
        release_dir,
        command="microcosm-publish-release-build",
        allow_missing_staging=True,
        earlier_overrides=[ALLOW_INCOMPLETE_REFORM_VALIDATION, ALLOW_MISSING_STAGING],
    )

    assert recorded_build_checks(release_dir) == {
        "schema_version": 1,
        "build": BUILD,
        "command": "microcosm-publish-release-build",
        "overrides": [ALLOW_INCOMPLETE_REFORM_VALIDATION, ALLOW_MISSING_STAGING],
    }


def test_an_earlier_override_no_build_check_takes_is_refused(
    tmp_path: Path, contract_calls
) -> None:
    release_dir = _build_folder(tmp_path / "microcosm-us-2024-national")

    with pytest.raises(ValueError, match="--skip-everything"):
        complete_build_checks(
            release_dir, command=COMMAND, earlier_overrides=["--skip-everything"]
        )

    assert contract_calls == []
    assert recorded_build_checks(release_dir) is None


def test_a_build_without_a_record_of_its_checks_has_none(tmp_path: Path) -> None:
    release_dir = _build_folder(tmp_path / "microcosm-us-2024-national")

    assert recorded_build_checks(release_dir) is None
    assert recorded_build_checks(tmp_path / "no-such-release") is None


def test_a_record_another_build_wrote_is_not_this_build_s(tmp_path: Path) -> None:
    """A build manifest copied from a parent or base build carries that
    build's record, which says nothing about this build's checks."""
    release_dir = _build_folder(tmp_path / "microcosm-us-2024-annual")
    manifest = _build_manifest(release_dir)
    manifest[BUILD_CHECKS_FIELD] = {
        "schema_version": 1,
        "build": "populace-us-2024-the-base-build",
        "command": COMMAND,
        "overrides": [],
    }
    (release_dir / "build_manifest.json").write_text(json.dumps(manifest))

    assert recorded_build_checks(release_dir) is None


@pytest.mark.parametrize(
    ("record", "names"),
    [
        ("checked", "an object"),
        (
            {"schema_version": 2, "build": BUILD, "command": COMMAND, "overrides": []},
            "schema_version",
        ),
        (
            {"schema_version": 1, "build": BUILD, "command": "", "overrides": []},
            "command",
        ),
        (
            {
                "schema_version": 1,
                "build": BUILD,
                "command": COMMAND,
                "overrides": ["--allow-everything"],
            },
            "--allow-everything",
        ),
        (
            {
                "schema_version": 1,
                "build": BUILD,
                "command": COMMAND,
                "overrides": [],
                "passed": True,
            },
            "passed",
        ),
    ],
    ids=["not-an-object", "schema", "command", "override", "extra-field"],
)
def test_a_malformed_record_of_the_build_checks_is_refused(
    tmp_path: Path, record, names
) -> None:
    release_dir = _build_folder(tmp_path / "microcosm-us-2024-national")
    manifest = _build_manifest(release_dir)
    manifest[BUILD_CHECKS_FIELD] = record
    (release_dir / "build_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match=BUILD_CHECKS_FIELD) as refused:
        recorded_build_checks(release_dir)

    assert names in str(refused.value)
