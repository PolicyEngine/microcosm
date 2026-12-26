"""Build folders verified as ``microcosm-verify-release-build`` leaves them.

The verification command writes ``check_results.json`` and
``verification_report.json`` into a build folder and lists both in its
``release_manifest.json``, with the roles ``check_results`` and
``verification_report``. :func:`verify_build_folder` writes small stand-ins
for the two files, with the report's ``verified_at``, so staging tests can
read a verified folder without running any check.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from microcosm.data.build_folder_manifests import refresh_checksum_ledger
from microcosm.data.release import build_folder_identity

__all__ = [
    "VERIFIED_AT",
    "verified_run_id",
    "verify_build_folder",
]

#: When the stand-in verification ran, as the report records it.
VERIFIED_AT = "2026-12-24T10:11:12Z"


def verified_run_id(build: str, verified_at: str = VERIFIED_AT) -> str:
    """The default staged run ID of ``build`` verified at ``verified_at``."""
    compact = verified_at.replace("-", "").replace(":", "")
    return f"{build}-v{compact}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_build_folder(
    folder: Path, *, verified_at: str = VERIFIED_AT, verdict: str = "passed"
) -> str:
    """Write the two verification files into ``folder`` and list them.

    Run again with another ``verified_at`` to stand for verifying the build
    again: the files are replaced and listed with their new digests. Returns
    the report's SHA-256.
    """
    repository, release, build = build_folder_identity(folder)
    check_results = folder / "check_results.json"
    check_results.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "microcosm_check_results",
                "country": release.split("-")[1],
                "parts": [],
            },
            indent=2,
        )
        + "\n"
    )
    report = folder / "verification_report.json"
    report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "microcosm_verification_report",
                "release": release,
                "build": build,
                "verified_at": verified_at,
                "verdict": verdict,
                "check_results": {
                    "path": check_results.name,
                    "sha256": _sha256(check_results),
                },
            },
            indent=2,
        )
        + "\n"
    )
    manifest_path = folder / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for role, path in (
        ("check_results", check_results),
        ("verification_report", report),
    ):
        manifest["artifacts"][role] = {
            "role": role,
            "path": path.name,
            "repo_id": repository,
            "sha256": _sha256(path),
        }
    manifest_path.write_text(json.dumps(manifest))
    refresh_checksum_ledger(folder, {manifest_path.name})
    return _sha256(report)
