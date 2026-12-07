"""The shared certification record of a US build, for release-contract tests.

Certification writes ``release_certification.json`` (tracker task 7b · 6)
into the release folder of each US national and evidence build, and the
release manifest lists it. These helpers write the record as a literal, so a
contract test does not depend on the composer in
``microcosm.data.release_certification``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

RELEASE_CERTIFICATION_FILE = "release_certification.json"
RELEASE_CERTIFICATION_KIND = "microcosm_release_certification"
US_EVIDENCE_RELEASE = "microcosm-us-2024-evidence"
#: The commit that built and certified each fixture build.
CERTIFYING_COMMIT = "5fa48f07436a806ad75ff76fd22cfb8613bddbe0"
#: Who owns each recorded failure of an evidence-tier build.
US_EVIDENCE_FAILURE_OWNERS = {
    "standing_register": {
        "path": (
            "packages/microcosm-build/src/microcosm/build/us_runtime/"
            "evidence_failure_owners.json"
        ),
        "sha256": "7" * 64,
    },
    "per_run_file_sha256": None,
}
#: Diagnostics artifacts that are not check reports of the build. The
#: record names reform validation in its own ``reform_validation`` field.
_NOT_CHECKS = frozenset(
    {"calibration_diagnostics", "release_certification", "reform_validation"}
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def us_release_certification(release_dir: Path) -> dict[str, Any]:
    """The record certification would write for a US build-folder release.

    It names the release and the build the release manifest names,
    certifies its national dataset, lists each diagnostics artifact but the
    calibration diagnostics and reform validation as a check, under its
    artifact key, and names reform validation when the manifest lists it. A
    build of the evidence release sits at the evidence tier and names its
    failure owners.
    """

    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    evidence = manifest["release"] == US_EVIDENCE_RELEASE
    dataset = manifest["artifacts"][manifest["default_datasets"]["national"]]
    checks = {
        key: {"filename": entry["path"], "sha256": entry["sha256"]}
        for key, entry in manifest["artifacts"].items()
        if entry.get("kind") == "diagnostics" and key not in _NOT_CHECKS
    }
    reform_validation = manifest["artifacts"].get("reform_validation")
    return {
        "schema_version": 1,
        "kind": RELEASE_CERTIFICATION_KIND,
        "country": "us",
        "release": manifest["release"],
        "build": manifest["build"],
        "tier": "evidence" if evidence else "certified",
        "certified": True,
        "dataset": {
            "filename": dataset["path"],
            "sha256": dataset["sha256"],
            "size_bytes": 1,
        },
        "code": {
            "repository": "PolicyEngine/microcosm",
            "git_commit": CERTIFYING_COMMIT,
            "git_dirty": False,
        },
        "build_commit": CERTIFYING_COMMIT,
        "changed_since_build": [],
        "build_record": {"sha256": "e" * 64},
        "checks": checks,
        "reform_validation": (
            None
            if reform_validation is None
            else {
                "filename": reform_validation["path"],
                "sha256": reform_validation["sha256"],
            }
        ),
        "comparison": None,
        "overrides": [],
        "us": {
            "evidence_failure_owners": (
                dict(US_EVIDENCE_FAILURE_OWNERS) if evidence else None
            )
        },
    }


def write_release_certification(release_dir: Path, record: dict[str, Any]) -> None:
    """Write ``record`` as the release's certification and list it, with its
    SHA-256, in the release manifest under ``release_certification``."""

    path = release_dir / RELEASE_CERTIFICATION_FILE
    path.write_text(json.dumps(record, indent=2) + "\n")
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    dataset = manifest["artifacts"][manifest["default_datasets"]["national"]]
    manifest["artifacts"]["release_certification"] = {
        "kind": "diagnostics",
        "path": RELEASE_CERTIFICATION_FILE,
        "repo_id": dataset["repo_id"],
        "sha256": _sha256(path),
        "role": "release_certification",
    }
    manifest_path.write_text(json.dumps(manifest))


def write_us_release_certification(
    release_dir: Path, mutate: Callable[[dict[str, Any]], None] | None = None
) -> dict[str, Any]:
    """Write the US build's record, changed by ``mutate`` first, and list it."""

    record = us_release_certification(release_dir)
    if mutate is not None:
        mutate(record)
    write_release_certification(release_dir, record)
    return record
