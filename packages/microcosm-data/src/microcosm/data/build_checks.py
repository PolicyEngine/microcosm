"""The checks a build runs on its finished release directory.

A build's last step calls :func:`complete_build_checks` once both manifests
are written: US certification (``tools/certify_us_national_build.py``), the UK
national and dense assemblers, the US annual assembler, the US local-area
builder's package stage and the spec-driven assembler (BE's). It refuses a
reform validation that skipped its out-of-sample reforms and progress uploads
that never arrived, each unless the command was given its override (an annual
build carries its base build's files, which the base's checks judged, and
skips these two); runs the release contract, data checks included (the US
critical-target set, source coverage, stored inputs and the local-area check
results); and then records in ``build_manifest.json`` that it did, with the
overrides it was given.

``microcosm-publish-release-build`` reads that record
(:func:`recorded_build_checks`). For a build that carries it, upload runs the
contract's upload checks only: the required files, both manifests and the
agreement the data checks do not cover, and the SHA-256 value of each file. A
UK dense build runs its release's whole contract at upload either way. A
build without the record was made before builds ran these checks, so upload
refuses its reform validation and its progress uploads and runs the data
checks itself, as it did before; a compatibility recertification, which
carries its published parent's files, is not refused for them. That second
path goes once no such build remains to be published.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from microcosm.data import contract
from microcosm.data.build_folder_manifests import refresh_checksum_ledger
from microcosm.data.contract import ReleaseContractError

__all__ = [
    "ALLOW_INCOMPLETE_REFORM_VALIDATION",
    "ALLOW_MISSING_STAGING",
    "BUILD_CHECKS_FIELD",
    "BUILD_CHECKS_SCHEMA_VERSION",
    "complete_build_checks",
    "recorded_build_checks",
    "reform_validation_failure",
    "reform_validation_skipped",
    "staging_block_undelivered",
    "staging_failure",
    "staging_undelivered",
]

#: The option that lets a build go on with a reform validation that skipped
#: its out-of-sample reforms, or with none where one is required.
ALLOW_INCOMPLETE_REFORM_VALIDATION = "--allow-incomplete-reform-validation"
#: The option that lets a build go on although its progress uploads to the
#: staging repository never arrived.
ALLOW_MISSING_STAGING = "--allow-missing-staging"
#: The ``build_manifest.json`` field that records the build's own checks.
BUILD_CHECKS_FIELD = "build_checks"
BUILD_CHECKS_SCHEMA_VERSION = 1

_BUILD_MANIFEST = "build_manifest.json"
_REFORM_VALIDATION = "reform_validation.json"
_OVERRIDES = (ALLOW_INCOMPLETE_REFORM_VALIDATION, ALLOW_MISSING_STAGING)
_RECORD_FIELDS = ("schema_version", "build", "command", "overrides")


def reform_validation_skipped(release_dir: Path | str) -> bool:
    """True if ``reform_validation.json`` records that the build skipped its
    out-of-sample reforms (``out_of_sample_simulated`` false).

    Such a build publishes blank out-of-sample rows on the dashboard, which
    look like a real result. A missing or unreadable file, or a true flag,
    is not a skipped one.
    """
    path = Path(release_dir) / _REFORM_VALIDATION
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(payload, Mapping) and payload.get("out_of_sample_simulated") is False
    )


def _remedy(rebuild: str, option: str, *, override: bool) -> str:
    """What to do about a refusal: build again, or, where the command takes
    it, pass ``option``."""
    if override:
        return f"{rebuild}, or pass {option} to go on anyway."
    return f"{rebuild}."


def reform_validation_failure(
    release_dir: Path | str, *, required: bool = False, override: bool = True
) -> str | None:
    """Why the build's reform validation refuses it, or None.

    ``required`` refuses a build without ``reform_validation.json`` too:
    every US national build writes one unless told to skip it. ``override``
    false leaves the override option out of the message, for a command that
    takes none.
    """
    release_dir = Path(release_dir)
    remedy = _remedy(
        "Rebuild without skipping",
        ALLOW_INCOMPLETE_REFORM_VALIDATION,
        override=override,
    )
    if required and not (release_dir / _REFORM_VALIDATION).is_file():
        return (
            f"{_REFORM_VALIDATION} is missing (the build was made with "
            "--skip-reform-validation), so the dashboard would show no reform "
            f"rows for it. {remedy}"
        )
    if reform_validation_skipped(release_dir):
        return (
            f"{_REFORM_VALIDATION} has out_of_sample_simulated=false (built "
            "with --skip-out-of-sample-reforms), so the dashboard would show "
            f"blank out-of-sample reforms. {remedy}"
        )
    return None


def staging_undelivered(release_dir: Path | str) -> bool:
    """True if a build that should have staged has nothing to show for it.

    The check applies only where ``build_manifest.json`` has a ``staging``
    key: builders with no staging path are left alone, and an explicit
    ``enabled: false`` with a reason is a deliberate opt-out. A present but
    empty block, or an enabled run with no successful upload, records
    progress uploads that never arrived.

    A US national build is certified as a step of its own (microcosm#1585
    item 11): the ``staging`` block is its certification's, and the build's
    own rides inside it under ``build``. Both must have arrived or been
    declared opted out.
    """
    path = Path(release_dir) / _BUILD_MANIFEST
    if not path.is_file():
        return False
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(manifest, dict) or "staging" not in manifest:
        return False
    staging = manifest["staging"]
    if not isinstance(staging, dict) or "build" not in staging:
        return staging_block_undelivered(staging)
    certification = {key: value for key, value in staging.items() if key != "build"}
    return staging_block_undelivered(certification) or staging_block_undelivered(
        staging["build"]
    )


def staging_block_undelivered(staging: object) -> bool:
    """True if one staging block records progress uploads that never arrived."""

    if not isinstance(staging, dict) or not staging:
        return True
    if "contract_version" in staging:
        return _version_2_staging_undelivered(staging)
    if staging.get("enabled") is False:
        return not bool(staging.get("reason"))
    return not staging.get("uploads_succeeded")


def _version_2_staging_undelivered(staging: dict[str, object]) -> bool:
    """True unless a version 2 delivery summary records an opt-out with a
    reason, or uploads that reached a staging repository."""

    required = {
        "contract_version",
        "enabled",
        "mode",
        "run_id",
        "configured_repository",
        "upload_attempts",
        "upload_successes",
        "read_back",
        "last_error_code",
        "opt_out_reason",
    }
    if set(staging) != required or staging.get("contract_version") != 2:
        return True
    enabled = staging.get("enabled")
    mode = staging.get("mode")
    run_id = staging.get("run_id")
    repository = staging.get("configured_repository")
    attempts = staging.get("upload_attempts")
    successes = staging.get("upload_successes")
    read_back = staging.get("read_back")
    error_code = staging.get("last_error_code")
    reason = staging.get("opt_out_reason")
    if (
        not isinstance(enabled, bool)
        or isinstance(attempts, bool)
        or not isinstance(attempts, int)
        or attempts < 0
        or isinstance(successes, bool)
        or not isinstance(successes, int)
        or successes < 0
        or successes > attempts
        or read_back not in {"not_requested", "passed", "failed"}
        or (error_code is not None and not isinstance(error_code, str))
    ):
        return True
    if not enabled:
        return not (
            mode == "disabled"
            and run_id is None
            and repository is None
            and attempts == 0
            and successes == 0
            and read_back == "not_requested"
            and error_code is None
            and isinstance(reason, str)
            and bool(reason.strip())
        )
    if reason is not None or not isinstance(run_id, str) or not run_id:
        return True
    if mode == "local_only":
        return True
    if (
        mode != "local_and_remote"
        or not isinstance(repository, str)
        or not repository.strip()
    ):
        return True
    if read_back == "passed":
        return successes == 0 or error_code is not None
    if read_back == "failed":
        return True
    if error_code not in {None, "UPLOAD_FAILED"}:
        return True
    return successes == 0


def staging_failure(release_dir: Path | str, *, override: bool = True) -> str | None:
    """Why the build's record of its progress uploads refuses it, or None.

    ``override`` false leaves the override option out of the message, for a
    command that takes none.
    """

    if not staging_undelivered(release_dir):
        return None
    remedy = _remedy(
        "Build it again (or, where a US certification's own uploads never "
        "arrived, certify it again) with staging reaching its repository",
        ALLOW_MISSING_STAGING,
        override=override,
    )
    return (
        f"{_BUILD_MANIFEST} records no delivered staging telemetry for the "
        "build (for a build certified separately: for its certification, or "
        "for the build itself under staging.build), so the build never "
        "appeared on the staging dashboard and there is no review of it "
        "before publication. Either the uploads stopped during the build "
        "(they pause after repeated failures; check the build machine's "
        "Hugging Face write token), the run staged on its own machine only, "
        f"or the manifest predates staging records. {remedy} A build that "
        "declared --no-staging is not refused."
    )


def complete_build_checks(
    release_dir: Path | str,
    *,
    command: str,
    artifact_root: Path | str | None = None,
    evidence_release: bool = False,
    require_reform_validation: bool = False,
    check_reform_validation_and_staging: bool = True,
    allow_incomplete_reform_validation: bool = False,
    allow_missing_staging: bool = False,
) -> list[str]:
    """Run a finished build's checks on its release directory, then record them.

    The directory holds both manifests, in the build-folder layout. In order:

    1. Unless ``check_reform_validation_and_staging`` is false, refuse a
       reform validation that skipped its out-of-sample reforms (or, with
       ``require_reform_validation``, a missing one) unless
       ``allow_incomplete_reform_validation``, and progress uploads that
       never arrived unless ``allow_missing_staging``. A build made from a
       published base build (an annual build) carries the base's files,
       which the base's own checks judged, so it passes false.
    2. Run the release contract with its data checks: the evidence contract
       for an evidence-tier build (``evidence_release``), the certified one
       otherwise, with ``artifact_root`` where the artifacts not in the
       directory are.
    3. Record in ``build_manifest.json`` that they passed: the build, the
       command (``command``, the script's path in the repository) and the
       overrides it was given. The checksum ledger, where the directory has
       one, gets the build manifest's new digest.

    Returns:
        The release contract's warnings, which never refuse a build.

    Raises:
        ReleaseContractError: If a check refuses the build; nothing is
            recorded then.
        ValueError: If ``command`` is empty, or the build manifest names no
            build for the record to name.
        OSError: If the build manifest or the checksum ledger cannot be
            read or written.
    """
    release_dir = Path(release_dir)
    if not command:
        raise ValueError("complete_build_checks needs the command that runs them.")
    failures: list[str] = []
    if check_reform_validation_and_staging:
        if not allow_incomplete_reform_validation:
            failure = reform_validation_failure(
                release_dir, required=require_reform_validation
            )
            if failure is not None:
                failures.append(failure)
        if not allow_missing_staging:
            failure = staging_failure(release_dir)
            if failure is not None:
                failures.append(failure)
    if failures:
        raise ReleaseContractError(release_dir, failures)
    contract_warnings: list[str] = []
    if evidence_release:
        contract.validate_evidence_release_dir(release_dir)
    else:
        contract_warnings = list(
            contract.validate_release_dir(release_dir, artifact_root=artifact_root)
        )
    overrides = [
        override
        for override, given in (
            (ALLOW_INCOMPLETE_REFORM_VALIDATION, allow_incomplete_reform_validation),
            (ALLOW_MISSING_STAGING, allow_missing_staging),
        )
        if given
    ]
    _record_build_checks(release_dir, command=command, overrides=overrides)
    return contract_warnings


def _record_build_checks(
    release_dir: Path, *, command: str, overrides: list[str]
) -> None:
    path = release_dir / _BUILD_MANIFEST
    manifest = json.loads(path.read_text())
    build = manifest.get("build") if isinstance(manifest, dict) else None
    if not isinstance(build, str) or not build:
        raise ValueError(
            f"{path} names no build, so the record of its checks cannot name one."
        )
    manifest[BUILD_CHECKS_FIELD] = {
        "schema_version": BUILD_CHECKS_SCHEMA_VERSION,
        "build": build,
        "command": command,
        "overrides": overrides,
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_checksum_ledger(release_dir, {_BUILD_MANIFEST})


def recorded_build_checks(release_dir: Path | str) -> dict[str, object] | None:
    """The record of the build's own checks in its ``build_manifest.json``.

    None when the manifest is missing or unreadable, carries no record, or
    carries one that names another build: an annual build's manifest starts
    as a copy of its base build's, whose record says nothing about the
    annual build's checks.

    Raises:
        ValueError: If the record is not one this module writes.
    """
    path = Path(release_dir) / _BUILD_MANIFEST
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or BUILD_CHECKS_FIELD not in manifest:
        return None
    record = manifest[BUILD_CHECKS_FIELD]
    problem = _record_problem(record)
    if problem is not None:
        raise ValueError(f"{path}: {BUILD_CHECKS_FIELD} {problem}")
    if record["build"] != manifest.get("build"):
        return None
    return dict(record)


def _record_problem(record: object) -> str | None:
    """What is wrong with a record of the build checks, or None."""
    if not isinstance(record, dict):
        return f"must be an object, not {type(record).__name__}."
    missing = [field for field in _RECORD_FIELDS if field not in record]
    if missing:
        return f"lacks {', '.join(missing)}."
    extra = sorted(set(record) - set(_RECORD_FIELDS))
    if extra:
        return f"has fields no build check writes: {', '.join(extra)}."
    version = record["schema_version"]
    if isinstance(version, bool) or version != BUILD_CHECKS_SCHEMA_VERSION:
        return (
            f"schema_version is {version!r}; this code reads "
            f"{BUILD_CHECKS_SCHEMA_VERSION}."
        )
    for field in ("build", "command"):
        if not isinstance(record[field], str) or not record[field]:
            return f"{field} must be a non-empty string."
    overrides = record["overrides"]
    if not isinstance(overrides, list):
        return "overrides must be a list."
    unknown = [override for override in overrides if override not in _OVERRIDES]
    if unknown:
        return (
            f"overrides names {', '.join(map(str, unknown))}, which no build "
            f"check takes; the overrides are {', '.join(_OVERRIDES)}."
        )
    if len(set(overrides)) != len(overrides):
        return "overrides repeats an override."
    return None
