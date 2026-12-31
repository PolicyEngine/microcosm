"""Verify a build for its release: ``microcosm-verify-release-build`` (3.1 · 1).

A build of one of the releases whose builds are verified (the US and UK
national releases, their local-area releases and Belgium's two national
releases) runs its checks in parts: each build tool writes its own part's
check results file. This command gathers those parts for one build folder,
runs the release's promotion part (``national_promotion`` or
``local_promotion``), and writes two files into the folder:

- ``check_results.json``: every build part exactly as its own file recorded
  it, in the order the build manifest lists them (``code.check_parts``),
  then the parts from another run the command was given, then the promotion
  part it ran.
- ``verification_report.json``: the build's verdict, the entries that block
  and the entries waived in each group (``build``: every part but the
  promotion part; ``promotion``: the promotion part), the SHA-256 of
  ``check_results.json`` and of every data file the release manifest lists.

It lists both in the folder's ``release_manifest.json`` (roles
``check_results`` and ``verification_report``) and refreshes its checksum
ledger. It exits 0 when the report passes, 1 when it fails (both files are
written), and 2 when it refuses the folder or stops on an error, writing
nothing: the files are written together, after every check of the folder.

The promotion part checks where the build came from (``<part>.provenance``:
its commit is in ``origin/main``'s history, and a national build's
certification compared it with the release's current build), then compares
it with the release's current build (``<part>.current_build``), whose files
it downloads from the Hub by their paths in that build's folder.

A source-enrichment build (``release_type`` ``source_enrichment``) of the US
national release or of the reported-receipt donor release is verified too
(3.1 · 10): its one part is ``source_enrichment``, which its tool runs. It
runs no promotion part, so it is verified only with ``--checks
promotion=skip``, and its report's promotion group is skipped; the report
fails, and its build group decides whether its tool uploads it. Its upload
never makes it current: it is promoted with ``microcosm-promote-release-build
--forced-reason``, as before.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal, NamedTuple

from microcosm.build.check_run import StageBlockedError, open_check_run
from microcosm.build.country_spec import load_country_spec, load_gates_manifest
from microcosm.build.gate_battery import EvidenceAbsent, part_manifest
from microcosm.data.contract import is_be_release
from microcosm.data.loader import huggingface_download_function, resolve_certified
from microcosm.data.registry import spec_for_release
from microcosm.data.release import build_folder_identity, missing_on_hub
from microcosm.data.releases_record import (
    RELEASES_RECORD_PATH,
    build_folder,
    parse_releases_record,
    read_releases_record,
)
from microcosm.data.source_enrichment import SOURCE_ENRICHMENT_RELEASE_TYPE
from microcosm.diagnostics import (
    CHECK_GROUP_MODES,
    RELEASE_CANDIDACY_PARTS,
    VERIFICATION_REPORT_MAX_BYTES,
    CheckGroupMode,
    CheckResultsV1,
    PartResultV1,
    VerificationReportV1,
    least_strict_check_group_mode,
    release_candidacy_part,
    report_release_candidate,
)

__all__ = [
    "CHECK_RESULTS_FILE",
    "CURRENT_BUILD_FILES",
    "CurrentBuildFile",
    "OTHER_RUN_PARTS",
    "PROMOTION_PARTS",
    "VERIFICATION_REPORT_FILE",
    "CheckGroupModes",
    "VerificationOutcome",
    "VerificationRefusedError",
    "current_build_folder",
    "default_checkout",
    "main",
    "parse_check_group_modes",
    "release_is_verified",
    "source_enrichment_is_verified",
    "verification_record",
    "verification_record_change",
    "verify_release_build",
]

CHECK_RESULTS_FILE: Final = "check_results.json"
VERIFICATION_REPORT_FILE: Final = "verification_report.json"
_RELEASE_MANIFEST: Final = "release_manifest.json"
_BUILD_MANIFEST: Final = "build_manifest.json"
_CHECKSUMS: Final = "sha256sums.txt"
#: The roles the release manifest lists the two files under.
_WRITTEN_ROLES: Final = {
    "check_results": CHECK_RESULTS_FILE,
    "verification_report": VERIFICATION_REPORT_FILE,
}

#: The promotion part each verified release runs.
PROMOTION_PARTS: Final[Mapping[str, str]] = {
    "microcosm-us-2024-national": "national_promotion",
    "microcosm-us-2024-local": "local_promotion",
    "microcosm-uk-2024-25-national": "national_promotion",
    "microcosm-uk-2024-25-dense": "local_promotion",
    "microcosm-be-2025-national": "national_promotion",
    "microcosm-be-2026-national": "national_promotion",
}

#: Parts a build's checks ran in another run, before the build itself: the
#: US household base and pool, the US release check preflight, the UK
#: spine. Their files are copied when given and are not required.
OTHER_RUN_PARTS: Final[Mapping[str, frozenset[str]]] = {
    "us": frozenset({"base", "pool", "release_check_preflight"}),
    "uk": frozenset({"spine"}),
}


class CurrentBuildFile(NamedTuple):
    """A file of the current build that its comparison reads."""

    name: str
    #: Whether a build without the file can't be compared; an optional file
    #: missing on the Hub is skipped.
    required: bool


#: The files each release's comparison reads from its current build's
#: folder, each with whether the comparison needs it: every reader checks
#: both manifests and the diagnostics, and reads ``run_identity.json`` when
#: the folder has it (``us_runtime.stored_builds.load_build``, which the UK
#: readers share); the US local-area reader also reads the folder's check
#: results for the build's effective sample sizes. Belgium's reader
#: (``spec_stored_builds``) reads the release manifest and the diagnostics
#: only. The files are read by their paths in the folder, whether or not that
#: build's release manifest lists them: the release manifests of UK builds and
#: of US local-area builds don't list ``build_manifest.json``.
CURRENT_BUILD_FILES: Final[Mapping[str, tuple[CurrentBuildFile, ...]]] = {
    "microcosm-us-2024-national": (
        CurrentBuildFile(_RELEASE_MANIFEST, required=True),
        CurrentBuildFile(_BUILD_MANIFEST, required=True),
        CurrentBuildFile("calibration_diagnostics.json", required=True),
        CurrentBuildFile("run_identity.json", required=False),
    ),
    "microcosm-us-2024-local": (
        CurrentBuildFile(_RELEASE_MANIFEST, required=True),
        CurrentBuildFile(_BUILD_MANIFEST, required=True),
        CurrentBuildFile("calibration_diagnostics.json", required=True),
        CurrentBuildFile("run_identity.json", required=False),
        CurrentBuildFile(CHECK_RESULTS_FILE, required=False),
    ),
    "microcosm-uk-2024-25-national": (
        CurrentBuildFile(_RELEASE_MANIFEST, required=True),
        CurrentBuildFile(_BUILD_MANIFEST, required=True),
        CurrentBuildFile("calibration_diagnostics.json", required=True),
        CurrentBuildFile("run_identity.json", required=False),
    ),
    "microcosm-uk-2024-25-dense": (
        CurrentBuildFile(_RELEASE_MANIFEST, required=True),
        CurrentBuildFile(_BUILD_MANIFEST, required=True),
        CurrentBuildFile("calibration_diagnostics.json", required=True),
        CurrentBuildFile("run_identity.json", required=False),
    ),
    "microcosm-be-2025-national": (
        CurrentBuildFile(_RELEASE_MANIFEST, required=True),
        CurrentBuildFile("calibration_diagnostics.json", required=True),
    ),
    "microcosm-be-2026-national": (
        CurrentBuildFile(_RELEASE_MANIFEST, required=True),
        CurrentBuildFile("calibration_diagnostics.json", required=True),
    ),
}

_GROUPS: Final = ("build", "promotion")

HubDownload = Callable[..., str]

#: One line of a checksum ledger, in either of the forms ``sha256sum`` writes
#: (``<digest>  <name>`` or, in binary mode, ``<digest> *<name>``), as
#: ``microcosm.data.build_folder_manifests`` reads it.
_LEDGER_LINE: Final = re.compile(r"(?P<digest>[0-9a-f]{64}) [ *](?P<name>.+)")

#: A web address's query string. A file the Hub serves by redirect comes from
#: a signed storage address whose signature is in its query string, and a
#: failed download's message may hold that address; reasons are published.
_ADDRESS_QUERY: Final = re.compile(r"(https?://[^\s?#'\"]+)\?[^\s#'\"]*")


class VerificationRefusedError(ValueError):
    """The command refuses the folder and writes nothing (exit 2)."""


# ---------------------------------------------------------------------------
# Which folders are verified
# ---------------------------------------------------------------------------


def _release_manifest_or_none(release_dir: Path | str) -> Mapping | None:
    try:
        manifest = json.loads((Path(release_dir) / _RELEASE_MANIFEST).read_text())
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, Mapping) else None


def release_is_verified(release_dir: Path | str) -> bool:
    """Whether a build folder is one whose upload and promotion are decided
    by its verification report.

    True for a build of a release that ``report_release_candidate`` has a
    deciding part for whatever its ``release_type``
    (``release_candidacy_part``: the US and UK national and local-area
    releases and Belgium's two national releases), except a
    source-enrichment build (``release_type`` ``source_enrichment``), which
    is uploaded and promoted as before, though
    this command verifies it (:func:`source_enrichment_is_verified`). False
    for every other release, and for a folder whose release manifest can't
    be read.
    """

    manifest = _release_manifest_or_none(release_dir)
    if manifest is None:
        return False
    release = manifest.get("release")
    return (
        isinstance(release, str)
        and release_candidacy_part(release) is not None
        and release in PROMOTION_PARTS
        and manifest.get("release_type") != SOURCE_ENRICHMENT_RELEASE_TYPE
    )


def _source_enrichment_releases() -> list[str]:
    return sorted(
        release
        for release, release_type in RELEASE_CANDIDACY_PARTS
        if release_type == SOURCE_ENRICHMENT_RELEASE_TYPE
    )


def source_enrichment_is_verified(release_dir: Path | str) -> bool:
    """Whether a build folder is a source-enrichment build this command
    verifies: ``release_type`` ``source_enrichment``, of a release whose
    source enrichments have a deciding part of their own in
    ``RELEASE_CANDIDACY_PARTS`` (the US national release and the
    reported-receipt donor release)."""

    manifest = _release_manifest_or_none(release_dir)
    if manifest is None:
        return False
    release = manifest.get("release")
    return (
        isinstance(release, str)
        and manifest.get("release_type") == SOURCE_ENRICHMENT_RELEASE_TYPE
        and (release, SOURCE_ENRICHMENT_RELEASE_TYPE) in RELEASE_CANDIDACY_PARTS
    )


# ---------------------------------------------------------------------------
# --checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckGroupModes:
    """The modes ``--checks`` names: ``build`` is ``None`` when it is taken
    from the build's parts."""

    build: CheckGroupMode | None
    promotion: CheckGroupMode


def _mode(value: str, flag: str) -> CheckGroupMode:
    if value not in CHECK_GROUP_MODES:
        raise ValueError(
            f"--checks {flag!r}: a mode is one of {list(CHECK_GROUP_MODES)}, "
            f"not {value!r}."
        )
    return value  # type: ignore[return-value]


def parse_check_group_modes(values: Sequence[str]) -> CheckGroupModes:
    """Read ``--checks``' values.

    One plain mode (``enforce``, ``report`` or ``skip``) sets both groups;
    ``build=<mode>`` and ``promotion=<mode>`` set one each, at most once
    each. A plain mode can't be combined with another value. With no value
    the build group's mode comes from the parts and the promotion part
    enforces.

    Raises:
        ValueError: A value is none of these, or the values conflict.
    """

    plain = [value for value in values if "=" not in value]
    named = [value for value in values if "=" in value]
    if plain:
        if len(values) != 1:
            raise ValueError(
                f"--checks takes one plain mode, or build=<mode> and "
                f"promotion=<mode>, not {list(values)}."
            )
        mode = _mode(plain[0], plain[0])
        return CheckGroupModes(build=mode, promotion=mode)
    modes: dict[str, CheckGroupMode] = {}
    for value in named:
        group, _, mode = value.partition("=")
        if group not in _GROUPS:
            raise ValueError(
                f"--checks {value!r}: a group is one of {list(_GROUPS)}, not {group!r}."
            )
        if group in modes:
            raise ValueError(f"--checks names the {group} group twice: {list(values)}.")
        modes[group] = _mode(mode, value)
    return CheckGroupModes(
        build=modes.get("build"), promotion=modes.get("promotion", "enforce")
    )


# ---------------------------------------------------------------------------
# What a driver gave verification
# ---------------------------------------------------------------------------


def verification_record(
    release_dir: Path | str,
    *,
    part_results: Iterable[Path | str],
    checks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """What a driver gives verification, and the report the folder holds.

    ``given`` is the checks modes ``checks`` names (``build`` is ``None``
    when it names none) and each part file's SHA-256, by its path;
    ``report_sha256`` is the SHA-256 of the folder's verification report, or
    ``None`` when it holds none. A driver records it once verification has
    written the report, and on a resumed run verifies the folder again when
    :func:`verification_record_change` finds a difference, so a report is
    never kept for checks or part results it did not read (review of tracker
    task 3.1 · 6).

    Raises:
        ValueError: ``checks`` is not a form ``--checks`` takes.
    """

    modes = parse_check_group_modes(list(checks or ()))
    report = Path(release_dir) / VERIFICATION_REPORT_FILE
    return {
        "given": {
            "checks": {"build": modes.build, "promotion": modes.promotion},
            "part_results": {
                str(Path(part)): _file_sha256(Path(part)) for part in part_results
            },
        },
        "report_sha256": _file_sha256(report) if report.is_file() else None,
    }


def verification_record_change(
    recorded: object, current: Mapping[str, Any]
) -> str | None:
    """Why the report ``recorded`` names doesn't stand for ``current``.

    Both are :func:`verification_record`'s; ``recorded`` is the one a driver
    kept when verification wrote the report. Returns ``None`` when the
    folder still holds that report and the checks modes and part files are
    the ones it was given; otherwise each difference, joined by ``"; "``.
    """

    if not isinstance(recorded, Mapping) or not isinstance(
        recorded.get("given"), Mapping
    ):
        return "no record of what verification was given"
    given = recorded["given"]
    changes: list[str] = []
    if current["report_sha256"] is None:
        changes.append("the folder holds no verification report")
    elif recorded.get("report_sha256") != current["report_sha256"]:
        changes.append(
            "the folder's verification report is not the report this run's "
            "verification wrote"
        )
    then_checks = (
        given.get("checks") if isinstance(given.get("checks"), Mapping) else {}
    )
    now_checks = current["given"]["checks"]
    for group in ("build", "promotion"):
        then_mode, now_mode = then_checks.get(group), now_checks[group]
        if then_mode != now_mode:
            changes.append(
                f"{group} checks: {then_mode or 'none named'} when verified, "
                f"{now_mode or 'none named'} now"
            )
    then_parts = (
        given.get("part_results")
        if isinstance(given.get("part_results"), Mapping)
        else {}
    )
    now_parts = current["given"]["part_results"]
    for part in sorted(set(then_parts) | set(now_parts)):
        if part not in then_parts:
            changes.append(f"{part}: given now, not when verified")
        elif part not in now_parts:
            changes.append(f"{part}: given when verified, not now")
        elif then_parts[part] != now_parts[part]:
            changes.append(f"{part}: changed since it was verified")
    return "; ".join(changes) or None


# ---------------------------------------------------------------------------
# The verifying checkout
# ---------------------------------------------------------------------------


def default_checkout() -> Path:
    """The git checkout this module runs from.

    Raises:
        VerificationRefusedError: The module is not in a git checkout.
    """

    here = Path(__file__).resolve().parent
    try:
        found = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise VerificationRefusedError(
            f"git could not run to find the verifying checkout: {error}"
        ) from error
    if found.returncode != 0:
        raise VerificationRefusedError(
            f"{here} is not in a git checkout; verification runs from a Microcosm "
            "checkout, whose commit the report records."
        )
    return Path(found.stdout.strip())


def _head_commit(checkout: Path) -> str:
    try:
        found = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise VerificationRefusedError(
            f"git could not read {checkout}: {error}"
        ) from error
    if found.returncode != 0:
        raise VerificationRefusedError(
            f"git could not read the commit of {checkout}: {found.stderr.strip()}"
        )
    return found.stdout.strip()


# ---------------------------------------------------------------------------
# The current build
# ---------------------------------------------------------------------------


def _releases_record_read_afresh(download: HubDownload, cache_dir: Path) -> HubDownload:
    """``download``, with every read of ``releases.json`` made into ``cache_dir``.

    ``hf_hub_download`` answers a request the Hub can't serve (no network, a
    401 or 403, a server error, offline mode) with the copy an earlier read
    left in its cache, without raising; that copy may name a build that is
    no longer current. Reading the record into a cache of the command's own,
    which starts empty, leaves no such copy to fall back on, while keeping
    huggingface_hub's second request after an unanswered first one, which
    ``force_download`` turns off. Files in build folders never change once
    published, so their cached copies are read as usual.
    """

    def download_releases_record_afresh(**keywords: Any) -> str:
        if keywords.get("filename") == RELEASES_RECORD_PATH:
            keywords["cache_dir"] = str(cache_dir)
        return download(**keywords)

    return download_releases_record_afresh


def _described(error: BaseException) -> str:
    """The error's class and message, and those of the error it was raised
    from: huggingface_hub raises a general error from the Hub's own (a 5xx,
    a 403, a lost connection), whose message names what went wrong. Query
    strings of web addresses are left out (:data:`_ADDRESS_QUERY`)."""

    described = f"{type(error).__name__}: {error}"
    cause = error.__cause__
    if cause is not None:
        described += f" (raised from {type(cause).__name__}: {cause})"
    return _ADDRESS_QUERY.sub(r"\1?<query removed>", described)


def _registered_current_build(
    release: str, *, download: HubDownload
) -> tuple[str, str] | None:
    """The repository and id of a release's current build, by the dataset
    registry's entry; see :func:`current_build_folder`."""

    spec = spec_for_release(release)
    try:
        record_path = download(
            repo_id=spec.hf_repo, filename=RELEASES_RECORD_PATH, repo_type="dataset"
        )
        record = parse_releases_record(Path(record_path).read_bytes())
    except Exception as error:  # noqa: BLE001 - every failure is absent evidence
        raise EvidenceAbsent(
            f"{RELEASES_RECORD_PATH} of {release} could not be read: "
            f"{_described(error)}"
        ) from error
    current = record.current_build(release)
    if current is None:
        return None
    try:
        certified = resolve_certified(
            spec.country, spec.year, variant=spec.variant, hub_download=download
        )
    except Exception as error:  # noqa: BLE001
        raise EvidenceAbsent(
            f"the current build {current} of {release} could not be resolved: "
            f"{_described(error)}"
        ) from error
    return certified.artifact_repo_id, certified.build or current


def _be_current_build(release: str, *, download: HubDownload) -> tuple[str, str] | None:
    """The repository and id of a Belgian release's current build. The
    dataset registry has no entry for either release, so the repository is
    the one BE's release contract names."""

    repository = load_country_spec("be").release_contract.artifact_repo
    try:
        record = read_releases_record(repository, hub_download=download)
    except Exception as error:  # noqa: BLE001 - every failure is absent evidence
        raise EvidenceAbsent(
            f"{RELEASES_RECORD_PATH} of {release} could not be read: "
            f"{_described(error)}"
        ) from error
    if record is None:
        raise EvidenceAbsent(
            f"the repository of {release} holds no {RELEASES_RECORD_PATH}"
        )
    current = record.current_build(release)
    return None if current is None else (repository, current)


def current_build_folder(
    release: str, *, into: Path | str, hub_download: HubDownload | None = None
) -> Path | None:
    """Download the files of ``release``'s current build that its comparison reads.

    Reads the release repository's ``releases.json`` from the Hub, into a
    cache of its own under ``into`` (never a copy an earlier read cached),
    resolves the current build with the loader's
    ``resolve_certified`` (which checks the build's release manifest), or,
    for a Belgian release, takes the build the record names, then
    downloads each file :data:`CURRENT_BUILD_FILES`
    names by its path in the build's folder, into
    ``into/releases/<release>/<build>/``.

    Args:
        release: One of the verified releases (:data:`PROMOTION_PARTS`).
        into: The directory the build's folder is made in.
        hub_download: The download function, with ``hf_hub_download``'s
            keywords; by default the loader's.

    Returns:
        The build's folder, or ``None`` when ``releases.json`` names no
        current build of the release.

    Raises:
        EvidenceAbsent: The repository holds no release record, or the
            record, the build's manifest or a file
            the comparison needs could not be read; the reason names the
            release, the build and the file.
    """

    download = _releases_record_read_afresh(
        hub_download or huggingface_download_function(),
        Path(into) / "releases-record-cache",
    )
    read_current = (
        _be_current_build if is_be_release(release) else _registered_current_build
    )
    current = read_current(release, download=download)
    if current is None:
        return None
    repository, build = current
    remote_folder = build_folder(release, build)
    local_folder = Path(into) / remote_folder
    local_folder.mkdir(parents=True, exist_ok=True)
    for name, required in CURRENT_BUILD_FILES[release]:
        try:
            downloaded = download(
                repo_id=repository,
                filename=f"{remote_folder}/{name}",
                repo_type="dataset",
            )
        except Exception as error:  # noqa: BLE001
            if not required and missing_on_hub(error):
                continue
            raise EvidenceAbsent(
                f"{name} of {release}'s current build {build} could not be read: "
                f"{_described(error)}"
            ) from error
        shutil.copyfile(downloaded, local_folder / name)
    return local_folder


# ---------------------------------------------------------------------------
# Reading the folder and the parts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _GivenPart:
    """One part as its file recorded it: the JSON object, copied unchanged,
    and the same object read as a ``PartResultV1``."""

    name: str
    recorded: Mapping[str, Any]
    model: PartResultV1
    source: Path


def _read_json_object(path: Path, what: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise VerificationRefusedError(
            f"{what} {path} could not be read: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise VerificationRefusedError(f"{what} {path} is not a JSON object.")
    return payload


def _build_code(release_dir: Path) -> tuple[str, dict[str, str]]:
    """The build's commit and its listed parts' entry-policy digests."""

    manifest = _read_json_object(release_dir / _BUILD_MANIFEST, "the build manifest")
    code = manifest.get("code")
    if not isinstance(code, Mapping):
        raise VerificationRefusedError(
            f"{release_dir / _BUILD_MANIFEST} records no code block (code.git_commit "
            "and code.check_parts)."
        )
    commit = code.get("git_commit")
    parts = code.get("check_parts")
    if not isinstance(commit, str) or not commit:
        raise VerificationRefusedError(
            f"{release_dir / _BUILD_MANIFEST} records no code.git_commit."
        )
    if (
        not isinstance(parts, Mapping)
        or not parts
        or not all(
            isinstance(name, str) and isinstance(digest, str)
            for name, digest in parts.items()
        )
    ):
        raise VerificationRefusedError(
            f"{release_dir / _BUILD_MANIFEST} records no code.check_parts mapping of "
            "each part its checks ran in to the part's run.policy_sha256."
        )
    return commit, dict(parts)


def _read_parts(
    files: Iterable[Path | str],
    *,
    country: str,
    listed: Mapping[str, str],
    promotion: frozenset[str],
) -> dict[str, _GivenPart]:
    """Every part the files hold, checked against the build manifest's list."""

    given: dict[str, _GivenPart] = {}
    other_run = OTHER_RUN_PARTS.get(country, frozenset())
    for file in files:
        path = Path(file)
        document = _read_json_object(path, "the part results file")
        try:
            results = CheckResultsV1.model_validate(document)
        except ValueError as error:
            raise VerificationRefusedError(
                f"{path} is not a check results document: {error}"
            ) from error
        if results.country != country:
            raise VerificationRefusedError(
                f"{path} holds check results of country {results.country!r}, not "
                f"{country!r}."
            )
        for recorded, model in zip(document["parts"], results.parts, strict=True):
            name = model.part
            if name in given:
                raise VerificationRefusedError(
                    f"part {name!r} is given twice: in {given[name].source} and {path}."
                )
            if name in promotion:
                raise VerificationRefusedError(
                    f"{path} holds the promotion part {name!r}: the command runs the "
                    "promotion part itself."
                )
            if name not in listed and name not in other_run:
                raise VerificationRefusedError(
                    f"{path} holds part {name!r}, which the build manifest's "
                    f"code.check_parts ({sorted(listed)}) does not list and which "
                    f"is not a part from another run ({sorted(other_run)})."
                )
            if not model.finished:
                raise VerificationRefusedError(
                    f"part {name!r} in {path} is not finished: its run stopped "
                    "before it wrote its results."
                )
            if name in listed and model.run.policy_sha256 != listed[name]:
                raise VerificationRefusedError(
                    f"part {name!r} in {path} ran under entry policy "
                    f"{model.run.policy_sha256}, but the build manifest records "
                    f"{listed[name]} for it: the part did not run under this "
                    "build's check entries."
                )
            given[name] = _GivenPart(name, recorded, model, path)
    missing = [name for name in listed if name not in given]
    if missing:
        raise VerificationRefusedError(
            f"the build manifest's code.check_parts lists {missing}, but no "
            "--part-results file holds them."
        )
    return given


def _run_conditions(
    entries: Iterable[Any], parts: Iterable[_GivenPart]
) -> dict[str, bool]:
    """The promotion run's conditions, taken from the build parts' runs."""

    conditions: dict[str, bool] = {}
    for condition in sorted(
        {entry.applies_when.condition for entry in entries if entry.applies_when}
    ):
        values = {
            part.name: part.model.run.conditions[condition]
            for part in parts
            if condition in part.model.run.conditions
        }
        if not values:
            raise VerificationRefusedError(
                f"no build part records condition {condition!r}, which entries of "
                "the promotion part apply under."
            )
        if len(set(values.values())) != 1:
            raise VerificationRefusedError(
                f"the build parts disagree on condition {condition!r}: {values}."
            )
        conditions[condition] = next(iter(values.values()))
    return conditions


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def _group(parts: Iterable[Mapping[str, Any]], mode: CheckGroupMode) -> dict[str, Any]:
    entries = 0
    blocking: list[str] = []
    waived: list[str] = []
    for part in parts:
        for stage in part.get("stages") or ():
            for outcome in stage.get("outcomes") or ():
                entries += 1
                if outcome.get("blocking"):
                    blocking.append(outcome["entry"])
                elif outcome.get("waived"):
                    waived.append(outcome["entry"])
    return {
        "mode": mode,
        "verdict": "failed" if blocking or mode == "skip" else "passed",
        "entries": entries,
        "blocking": blocking,
        "waived": waived,
    }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialized(document: Mapping[str, Any]) -> bytes:
    return (json.dumps(document, indent=2) + "\n").encode()


def _data_files(
    release_dir: Path, manifest: Mapping[str, Any], artifact_root: Path | None
) -> list[dict[str, str]]:
    """Every artifact the release manifest lists other than the two files
    this command writes, each checked against its file's bytes."""

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise VerificationRefusedError(
            f"{release_dir / _RELEASE_MANIFEST} lists no artifacts."
        )
    files = []
    for key, entry in artifacts.items():
        if not isinstance(entry, Mapping):
            raise VerificationRefusedError(f"artifact {key!r} is not an object.")
        if entry.get("role", key) in _WRITTEN_ROLES:
            continue
        name = entry.get("path")
        expected = entry.get("sha256")
        relative = PurePosixPath(str(name))
        if (
            not isinstance(name, str)
            or not name
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise VerificationRefusedError(
                f"artifact {key!r} has path {name!r}, not a path inside the build "
                "folder."
            )
        local = release_dir / name
        if not local.is_file() and artifact_root is not None:
            local = artifact_root / name
        if not local.is_file():
            raise VerificationRefusedError(
                f"artifact {key!r} ({name}) is in neither {release_dir} nor the "
                f"artifact root {artifact_root}."
            )
        digest = _file_sha256(local)
        if digest != expected:
            raise VerificationRefusedError(
                f"{name} has SHA-256 {digest}, but {_RELEASE_MANIFEST} records "
                f"{expected}."
            )
        files.append({"path": name, "sha256": digest})
    return files


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc_second(now: datetime | None) -> str:
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _ledger_text(
    ledger: str, contents: Mapping[str, bytes], *, added: Iterable[str]
) -> str:
    """The checksum ledger with each file of ``contents`` at its new digest.

    A line for one of those files, in either of ``sha256sum``'s forms, gets
    the file's new digest and a second line for it is dropped; each file in
    ``added`` that the ledger doesn't list gains a line. Other lines are
    kept as they are.
    """

    lines: list[str] = []
    listed: set[str] = set()
    for text in ledger.splitlines():
        match = _LEDGER_LINE.fullmatch(text)
        if match is None or match["name"] not in contents:
            lines.append(text)
            continue
        name = match["name"]
        if name not in listed:
            listed.add(name)
            lines.append(f"{_sha256(contents[name])}  {name}")
    lines += [
        f"{_sha256(contents[name])}  {name}" for name in added if name not in listed
    ]
    return "".join(f"{text}\n" for text in lines)


def _write_together(release_dir: Path, contents: Mapping[str, bytes]) -> None:
    """Write every file of ``contents`` into ``release_dir``, or, when a write
    fails, none of them.

    Each file is written to a temporary file beside its target first; the
    temporary files are moved into place, in ``contents``' order, only once
    every one is written.
    """

    temporaries: dict[str, Path] = {}
    try:
        for name, content in contents.items():
            temporaries[name] = release_dir / f".{name}.{os.getpid()}.tmp"
            temporaries[name].write_bytes(content)
    except BaseException:
        for temporary in temporaries.values():
            temporary.unlink(missing_ok=True)
        raise
    for name, temporary in temporaries.items():
        os.replace(temporary, release_dir / name)


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationOutcome:
    """What one verification wrote."""

    verdict: Literal["passed", "failed"]
    check_results_path: Path
    report_path: Path
    report: Mapping[str, Any]

    @property
    def exit_code(self) -> int:
        return 0 if self.verdict == "passed" else 1


def verify_release_build(
    release_dir: Path | str,
    *,
    artifact_root: Path | str | None,
    part_results: Sequence[Path | str],
    checks: Sequence[str] | None = None,
    checkout: Path | str | None = None,
    now: datetime | None = None,
    hub_download: HubDownload | None = None,
) -> VerificationOutcome:
    """Verify one build folder; see the module docstring.

    Args:
        release_dir: The build's release folder, named after its release.
        artifact_root: Where artifacts the folder doesn't hold are (the
            dataset may live beside the folder).
        part_results: The build's part files, and those of parts from
            another run.
        checks: ``--checks``' values (:func:`parse_check_group_modes`).
        checkout: The verifying checkout; by default :func:`default_checkout`.
        now: The verification time; by default now.
        hub_download: The download function for the current build; by
            default the loader's.

    Raises:
        VerificationRefusedError: Nothing was written, for the reason given.
    """

    release_dir = Path(release_dir)
    root = None if artifact_root is None else Path(artifact_root)
    try:
        modes = parse_check_group_modes(list(checks or ()))
    except ValueError as error:
        raise VerificationRefusedError(str(error)) from error
    enrichment = source_enrichment_is_verified(release_dir)
    if not enrichment and not release_is_verified(release_dir):
        raise VerificationRefusedError(
            f"{release_dir} is not a build folder of a release this command "
            f"verifies ({sorted(PROMOTION_PARTS)}, and source-enrichment builds "
            f"of {_source_enrichment_releases()})."
        )
    if enrichment and modes.promotion != "skip":
        raise VerificationRefusedError(
            f"{release_dir} is a source-enrichment build, which runs no promotion "
            "part: verify it with --checks promotion=skip, and promote it with "
            "microcosm-promote-release-build --forced-reason."
        )
    try:
        repository, release, build = build_folder_identity(release_dir)
    except (OSError, ValueError) as error:
        raise VerificationRefusedError(str(error)) from error
    # Both source-enrichment releases are US releases; the reported-receipt
    # donor release has no registry entry, nor have Belgium's releases.
    if enrichment:
        country = "us"
    elif is_be_release(release):
        country = "be"
    else:
        country = spec_for_release(release).country
    commit, listed = _build_code(release_dir)
    gates = load_gates_manifest(country)
    promotion_parts = frozenset(
        stage.split(".", 1)[0] for stage in gates.promotion_phases
    )
    given = _read_parts(
        part_results, country=country, listed=listed, promotion=promotion_parts
    )
    ordered = [given[name] for name in listed] + [
        part for name, part in given.items() if name not in listed
    ]

    build_mode = least_strict_check_group_mode(
        [part.model.run.mode for part in ordered]
    )
    if modes.build is not None and modes.build != build_mode:
        raise VerificationRefusedError(
            f"--checks names build mode {modes.build!r}, but the build's parts ran "
            f"in {build_mode!r} (the least strict of their modes); verification "
            "records the mode the parts ran in."
        )
    checkout_dir = Path(checkout) if checkout is not None else default_checkout()
    verification_commit = _head_commit(checkout_dir)
    manifest = _read_json_object(
        release_dir / _RELEASE_MANIFEST, "the release manifest"
    )
    data_files = _data_files(release_dir, manifest, root)

    models = [part.model for part in ordered]
    release_type = manifest.get("release_type")
    release_candidate = report_release_candidate(
        release,
        models,
        release_type=release_type if isinstance(release_type, str) else None,
    )
    build_check_results = {
        "schema_version": 1,
        "kind": "microcosm_check_results",
        "country": country,
        "parts": [dict(part.recorded) for part in ordered],
    }
    promotion_records = (
        []
        if enrichment
        else [
            _run_promotion_part(
                release,
                build,
                gates=gates,
                ordered=ordered,
                mode=modes.promotion,
                release_candidate=release_candidate,
                build_commit_evidence={
                    "build_commit": commit,
                    "checkout": str(checkout_dir),
                },
                release_dir=release_dir,
                build_check_results=build_check_results,
                hub_download=hub_download,
            )
        ]
    )
    check_results = {
        **build_check_results,
        "parts": [*build_check_results["parts"], *promotion_records],
    }
    CheckResultsV1.model_validate(check_results)
    check_results_bytes = _serialized(check_results)

    reduced_parts = {
        part.name: part.recorded["run"]["reduced_build"]
        for part in ordered
        if part.recorded["run"].get("reduced_build") is not None
    }
    groups = {
        "build": _group((part.recorded for part in ordered), build_mode),
        "promotion": _group(promotion_records, modes.promotion),
    }
    verdict: Literal["passed", "failed"] = (
        "passed"
        if all(group["verdict"] == "passed" for group in groups.values())
        else "failed"
    )
    report = {
        "schema_version": 1,
        "kind": "microcosm_verification_report",
        "country": country,
        "release": release,
        "build": build,
        "build_commit": commit,
        "verification_commit": verification_commit,
        "verified_at": _utc_second(now),
        "verdict": verdict,
        "release_candidate": release_candidate,
        "reduced_parts": reduced_parts,
        "groups": groups,
        "check_results": {
            "path": CHECK_RESULTS_FILE,
            "sha256": _sha256(check_results_bytes),
        },
        "data_files": data_files,
    }
    try:
        VerificationReportV1.model_validate(report)
    except ValueError as error:
        raise VerificationRefusedError(
            f"the verification report is not a valid report: {error}"
        ) from error
    report_bytes = _serialized(report)
    if len(report_bytes) > VERIFICATION_REPORT_MAX_BYTES:
        raise VerificationRefusedError(
            f"the verification report is {len(report_bytes)} bytes, more than the "
            f"{VERIFICATION_REPORT_MAX_BYTES} bytes the collector accepts."
        )

    artifacts = dict(manifest["artifacts"])
    for role, name, content in (
        ("check_results", CHECK_RESULTS_FILE, check_results_bytes),
        ("verification_report", VERIFICATION_REPORT_FILE, report_bytes),
    ):
        artifacts[role] = {
            "kind": "diagnostics",
            "path": name,
            "repo_id": repository,
            "sha256": _sha256(content),
            "role": role,
        }
    manifest_bytes = _serialized({**manifest, "artifacts": artifacts})

    contents = {
        CHECK_RESULTS_FILE: check_results_bytes,
        VERIFICATION_REPORT_FILE: report_bytes,
        _RELEASE_MANIFEST: manifest_bytes,
    }
    ledger = release_dir / _CHECKSUMS
    if ledger.is_file():
        contents[_CHECKSUMS] = _ledger_text(
            ledger.read_text(),
            contents,
            added=(CHECK_RESULTS_FILE, VERIFICATION_REPORT_FILE),
        ).encode()
    # Writing is the last step, and writes every file or none, so a refusal
    # or an error before or during it leaves the folder as it was.
    _write_together(release_dir, contents)
    return VerificationOutcome(
        verdict=verdict,
        check_results_path=release_dir / CHECK_RESULTS_FILE,
        report_path=release_dir / VERIFICATION_REPORT_FILE,
        report=report,
    )


def _run_promotion_part(
    release: str,
    build: str,
    *,
    gates: Any,
    ordered: Sequence[_GivenPart],
    mode: CheckGroupMode,
    release_candidate: bool,
    build_commit_evidence: Mapping[str, str],
    release_dir: Path,
    build_check_results: Mapping[str, Any],
    hub_download: HubDownload | None,
) -> dict[str, Any]:
    """Run the release's promotion part on the build and return the part as
    its run recorded it."""

    promotion_part = PROMOTION_PARTS[release]
    promotion_manifest = part_manifest(gates, promotion_part)
    conditions = _run_conditions(promotion_manifest.gates, ordered)
    with tempfile.TemporaryDirectory(prefix="microcosm-verify-") as scratch:
        scratch_dir = Path(scratch)
        current_folder: Path | None = None
        absent_reason: str | None = None
        if mode != "skip":
            try:
                current_folder = current_build_folder(
                    release, into=scratch_dir / "current", hub_download=hub_download
                )
            except EvidenceAbsent as absent:
                absent_reason = absent.reason
            else:
                if current_folder is None:
                    absent_reason = (
                        f"{RELEASES_RECORD_PATH} names no current build of {release}"
                    )
        evidence = {
            "build_commit_evidence": build_commit_evidence,
            "candidate_build_folder": str(release_dir),
            "current_build_folder": (
                None if current_folder is None else str(current_folder)
            ),
            "current_build_absent_reason": absent_reason,
            "build_check_results": build_check_results,
        }
        results_path = scratch_dir / f"{promotion_part}.check_results.json"
        try:
            run = open_check_run(
                promotion_manifest,
                promotion_part,
                release_id=build,
                results_path=results_path,
                release_candidate=release_candidate,
                conditions=conditions,
                mode=mode,
            )
        except ValueError as error:
            raise VerificationRefusedError(
                f"the {promotion_part} run could not open: {error}"
            ) from error
        with run:
            try:
                for stage in promotion_manifest.phases:
                    run.run_stage(stage, None, artifacts=evidence)
                run.finish()
            except StageBlockedError:
                # An enforcing run wrote its finished file before it stopped.
                pass
        promotion_document = _read_json_object(results_path, "the promotion results")
    (promotion_recorded,) = promotion_document["parts"]
    return promotion_recorded


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microcosm-verify-release-build",
        description=(
            "Write check_results.json and verification_report.json into a build's "
            "release folder: the build's check results parts, then the release's "
            "promotion part, which this command runs. Exits 0 when the report "
            "passes, 1 when it fails, 2 when it refuses the folder or stops on "
            "an error, writing nothing."
        ),
    )
    parser.add_argument("release_dir", type=Path, help="The build's release folder.")
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Where artifacts the folder doesn't hold are.",
    )
    parser.add_argument(
        "--part-results",
        type=Path,
        action="append",
        default=[],
        help=(
            "A part's check results file, as its build tool wrote it. Give one "
            "for each part the build manifest's code.check_parts lists, and "
            "any part from another run."
        ),
    )
    parser.add_argument(
        "--checks",
        nargs="+",
        action="extend",
        default=[],
        metavar="MODE",
        help=(
            "enforce, report or skip for both groups, or build=<mode> and "
            "promotion=<mode>. The build mode must be the one the parts ran in; "
            "by default the promotion part enforces."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        outcome = verify_release_build(
            arguments.release_dir,
            artifact_root=arguments.artifact_root,
            part_results=arguments.part_results,
            checks=arguments.checks,
        )
    except VerificationRefusedError as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 - exit 1 means a report was written
        traceback.print_exc()
        print(
            f"error: nothing written: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 2
    report = outcome.report
    print(
        f"{report['release']} {report['build']}: {outcome.verdict} "
        f"(build {report['groups']['build']['verdict']}, promotion "
        f"{report['groups']['promotion']['verdict']}); wrote "
        f"{outcome.check_results_path} and {outcome.report_path}"
    )
    for group in _GROUPS:
        for entry in report["groups"][group]["blocking"]:
            print(f"  {group} blocks: {entry}")
    return outcome.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
