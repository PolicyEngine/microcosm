"""The checks a build runs on its finished release directory.

Placeholder: the names the tests import, with no checks yet.
"""

from __future__ import annotations

from pathlib import Path

ALLOW_INCOMPLETE_REFORM_VALIDATION = "--allow-incomplete-reform-validation"
ALLOW_MISSING_STAGING = "--allow-missing-staging"
BUILD_CHECKS_FIELD = "build_checks"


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
    """Placeholder: runs nothing and records nothing."""
    del release_dir, command, artifact_root, evidence_release
    del require_reform_validation, check_reform_validation_and_staging
    del allow_incomplete_reform_validation, allow_missing_staging
    return []


def recorded_build_checks(release_dir: Path | str) -> dict[str, object] | None:
    """Placeholder: reads nothing."""
    del release_dir
    return None
