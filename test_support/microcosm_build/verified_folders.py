"""Verified build folders for the upload and promotion tests.

:func:`verify_folder` writes ``check_results.json`` and
``verification_report.json`` into a release folder and lists both in its
``release_manifest.json``, as ``microcosm-verify-release-build`` does: the
check results hold one build part and the release's promotion part, whose
``<part>.current_build`` stage names the current build it compared with, and
the report's groups, verdict and data files follow from them. A national
folder also gets the ``release_certification.json`` that says which build
certification compared it with. Each argument sets one thing upload or
promotion decides by, so a test names only the one it is about.
:func:`edit_check_results` then changes the check results alone, for a
report that no longer agrees with them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from microcosm.diagnostics import (
    RELEASE_CANDIDACY_PARTS,
    CheckResultsV1,
    VerificationReportV1,
)

#: The promotion part of each release whose builds are verified, and the
#: country and scope its entry ids name.
_RELEASE_PARTS = {
    "microcosm-us-2024-national": ("us", "national", "national_promotion"),
    "microcosm-us-2024-local": ("us", "local", "local_promotion"),
    "microcosm-uk-2024-25-national": ("uk", "national", "national_promotion"),
    "microcosm-uk-2024-25-dense": ("uk", "local", "local_promotion"),
}
_BUILD_COMMIT = "29c1b109628ef13e204830bf8dc0b2b355fd0794"
_VERIFICATION_COMMIT = "41e4a2e2e6c0192d180d896a69f0f00359d4f39f"
_POLICY_SHA256 = "f5115fe4dcdd1fafc99a95806641a6048c952543b2b287799fa6603aae2e941d"
_REDUCED_BUILD = {"sample_fraction": 0.05, "household_cap": None}

#: How a group's part ran and ended: ``passed``; ``failed``, with one blocking
#: entry; or ``skipped``, with no check run.
GroupResult = Literal["passed", "failed", "skipped"]


@dataclass(frozen=True)
class VerifiedFolder:
    """The files :func:`verify_folder` wrote, and the report's SHA-256."""

    report: Path
    check_results: Path
    report_sha256: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _outcome(
    entry: str,
    *,
    status: str = "passed",
    blocking: bool = False,
    waived: bool = False,
    details: dict[str, Any] | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "entry": entry,
        "check": entry,
        "criticality": "release_blocking",
        "status": status,
        "blocking": blocking,
        "waived": waived,
        "reduced_build_record": None,
        "reason": reason,
        "failures": [f"{entry} failed"] if status == "failed" else [],
        "details": details or {},
        "evidence_sha256": None,
    }


def _part(
    part: str,
    stages: Sequence[tuple[str, list[dict[str, Any]]]],
    *,
    result: GroupResult,
    release_candidate: bool,
) -> dict[str, Any]:
    skipped = result == "skipped"
    return {
        "part": part,
        "checks_file": {
            "path": "packages/microcosm-build/src/microcosm/build/us/checks.json",
            "sha256": _POLICY_SHA256,
            "version": 1,
        },
        "run": {
            "release_candidate": release_candidate,
            "reduced_build": None if release_candidate else _REDUCED_BUILD,
            "synthetic_smoke": False,
            "mode": "skip" if skipped else "enforce",
            "conditions": {},
            "waivers": {
                outcome["entry"]: ["--waive-check"]
                for _, outcomes in stages
                for outcome in outcomes
                if outcome["waived"]
            },
            "policy_sha256": _POLICY_SHA256,
        },
        "finished": True,
        "stopped_at": None,
        "stages": []
        if skipped
        else [
            {
                "stage": stage,
                "status": "failed"
                if any(outcome["blocking"] for outcome in outcomes)
                else "passed",
                "decided_at": None,
                "outcomes": outcomes,
            }
            for stage, outcomes in stages
        ],
    }


def _group(part: dict[str, Any]) -> dict[str, Any]:
    outcomes = [outcome for stage in part["stages"] for outcome in stage["outcomes"]]
    blocking = [outcome["entry"] for outcome in outcomes if outcome["blocking"]]
    mode = part["run"]["mode"]
    return {
        "mode": mode,
        "verdict": "failed" if blocking or mode == "skip" else "passed",
        "entries": len(outcomes),
        "blocking": blocking,
        "waived": [outcome["entry"] for outcome in outcomes if outcome["waived"]],
    }


def verify_folder(
    release_dir: Path,
    *,
    artifact_root: Path | None = None,
    compared_current_build: str | None,
    build: GroupResult = "passed",
    promotion: GroupResult = "passed",
    release_candidate: bool = True,
    waived: Literal["build", "promotion"] | None = None,
    reference_pinned: bool = False,
    certified_against: str | None = None,
    comparison_details: Mapping[str, Any] | None = None,
) -> VerifiedFolder:
    """Verify ``release_dir``'s build: write both files and list them.

    ``compared_current_build`` is the build the promotion part compared with
    (None records the comparison as ``evidence_absent``, as for a release with
    no current build). ``build`` and ``promotion`` say how each group's part
    ended; ``waived`` gives that group's part one waived outcome;
    ``reference_pinned`` fails the national promotion part's
    ``<country>_national_reference_is_current_build`` entry, as for a build
    compared with a pinned build. ``certified_against`` is the comparison
    selection a national folder's ``release_certification.json`` records; by
    default ``pinned`` with ``reference_pinned`` and otherwise ``current``.
    ``comparison_details`` replaces the details a comparison with
    ``compared_current_build`` records
    (``{"current_build": compared_current_build}``). A release candidate has
    no reduced part.
    """

    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    country, scope, promotion_part = _RELEASE_PARTS[manifest["release"]]
    deciding_part = RELEASE_CANDIDACY_PARTS[manifest["release"]]
    repository = next(iter(manifest["artifacts"].values()))["repo_id"]
    if scope == "national":
        selection = certified_against or ("pinned" if reference_pinned else "current")
        certification_path = release_dir / "release_certification.json"
        certification_path.write_text(
            json.dumps({"comparison": {"reference": {"selection": selection}}})
        )
        manifest["artifacts"]["release_certification"] = {
            "path": certification_path.name,
            "kind": "diagnostics",
            "role": "release_certification",
            "sha256": _sha256(certification_path),
            "repo_id": repository,
        }
    build_outcomes = [_outcome(f"{country}_{scope}_build_sample")]
    if build == "failed":
        build_outcomes.append(
            _outcome(f"{country}_{scope}_build_targets", status="failed", blocking=True)
        )
    if waived == "build":
        build_outcomes.append(
            _outcome(f"{country}_{scope}_build_waived", status="failed", waived=True)
        )
    provenance = [_outcome(f"{country}_{scope}_build_commit_on_main")]
    if scope == "national":
        provenance.append(
            _outcome(
                f"{country}_national_reference_is_current_build",
                status="failed",
                blocking=True,
            )
            if reference_pinned
            else _outcome(f"{country}_national_reference_is_current_build")
        )
    comparison_entry = f"{country}_{scope}_current_build_comparison"
    comparison = (
        _outcome(
            comparison_entry,
            status="evidence_absent",
            blocking=True,
            reason="releases.json names no current build",
        )
        if compared_current_build is None
        else _outcome(
            comparison_entry,
            status="failed" if promotion == "failed" else "passed",
            blocking=promotion == "failed",
            details=(
                {"current_build": compared_current_build}
                if comparison_details is None
                else dict(comparison_details)
            ),
        )
    )
    current_build_stage = [comparison]
    if waived == "promotion":
        current_build_stage.append(
            _outcome(
                f"{country}_{scope}_current_build_waived", status="failed", waived=True
            )
        )
    build_part = _part(
        deciding_part,
        [(f"{deciding_part}.release", build_outcomes)],
        result=build,
        release_candidate=release_candidate,
    )
    promotion_result: GroupResult = "skipped" if promotion == "skipped" else "passed"
    promotion_part_result = _part(
        promotion_part,
        [
            (f"{promotion_part}.provenance", provenance),
            (f"{promotion_part}.current_build", current_build_stage),
        ],
        result=promotion_result,
        release_candidate=release_candidate,
    )
    check_results = {
        "schema_version": 1,
        "kind": "microcosm_check_results",
        "country": country,
        "parts": [build_part, promotion_part_result],
    }
    CheckResultsV1.model_validate(check_results)
    check_results_path = release_dir / "check_results.json"
    check_results_path.write_text(json.dumps(check_results, indent=2))
    groups = {"build": _group(build_part), "promotion": _group(promotion_part_result)}
    data_files = []
    for entry in manifest["artifacts"].values():
        local = release_dir / entry["path"]
        if not local.is_file() and artifact_root is not None:
            local = artifact_root / entry["path"]
        data_files.append({"path": entry["path"], "sha256": _sha256(local)})
    report = {
        "schema_version": 1,
        "kind": "microcosm_verification_report",
        "country": country,
        "release": manifest["release"],
        "build": manifest["build"],
        "build_commit": _BUILD_COMMIT,
        "verification_commit": _VERIFICATION_COMMIT,
        "verified_at": "2026-12-24T00:00:00Z",
        "verdict": "passed"
        if all(group["verdict"] == "passed" for group in groups.values())
        else "failed",
        "release_candidate": release_candidate,
        "reduced_parts": {} if release_candidate else {deciding_part: _REDUCED_BUILD},
        "groups": groups,
        "check_results": {
            "path": "check_results.json",
            "sha256": _sha256(check_results_path),
        },
        "data_files": data_files,
    }
    VerificationReportV1.model_validate(report)
    report_path = release_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    for role, path in (
        ("check_results", check_results_path),
        ("verification_report", report_path),
    ):
        manifest["artifacts"][role] = {
            "path": path.name,
            "kind": "verification",
            "role": role,
            "sha256": _sha256(path),
            "repo_id": repository,
        }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return VerifiedFolder(
        report=report_path,
        check_results=check_results_path,
        report_sha256=_sha256(report_path),
    )


def edit_check_results(
    release_dir: Path, edit: Callable[[dict[str, Any]], None]
) -> None:
    """Change a verified folder's ``check_results.json`` and nothing the
    report says of it: ``edit`` changes the parsed file, and the report and
    ``release_manifest.json`` then record its new SHA-256. The report's groups
    stay as they were, so only they disagree with the check results."""

    check_results_path = release_dir / "check_results.json"
    check_results = json.loads(check_results_path.read_text())
    edit(check_results)
    CheckResultsV1.model_validate(check_results)
    rewrite_artifact(
        release_dir,
        "check_results.json",
        json.dumps(check_results, indent=2).encode(),
    )
    report = json.loads((release_dir / "verification_report.json").read_text())
    report["check_results"]["sha256"] = _sha256(check_results_path)
    rewrite_artifact(
        release_dir,
        "verification_report.json",
        json.dumps(report, indent=2).encode(),
    )


def rewrite_artifact(release_dir: Path, name: str, content: bytes) -> None:
    """Replace one artifact's bytes and the SHA-256 ``release_manifest.json``
    records for it, so only a verification report's digest still differs."""

    path = release_dir / name
    path.write_bytes(content)
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["artifacts"].values():
        if entry["path"] == name:
            entry["sha256"] = hashlib.sha256(content).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2))
