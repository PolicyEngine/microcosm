"""Stage a verified build folder of any release as one bundle through the emitter.

A build folder (``<out>/releases/<release>/``, as the US national, US
local-area and UK builders write it) lists every file it publishes in its
release manifest, with each file's role and SHA-256. :func:`stage_build_folder`
hands those files to the emitter as one staged bundle, with the build
manifest and two sidecars (``staged_manifest.json`` and ``sha256sums.txt``),
under ``staged/<run ID>/`` in the release's staging repository
(:func:`staging_repository`: the one its dataset registry entry names,
``DatasetSpec.staged_bundle_repo``, the US one for the reported-receipt donor
release and the one BE's release contract names for BE's releases), or in the
repository it is given. It uses the same bundle, hand-over and delivery record as a UK build's
staging (:mod:`microcosm.build.staging_dataset`), so the staged manifest
records when the bundle expires.

Only a verified folder is staged: its release manifest lists the
``verification_report.json`` that ``microcosm-verify-release-build`` writes,
and the bundle carries that report and the check results it names. The
default run ID names the verification (:func:`default_staged_run_id`), so a
build verified again is staged as a second bundle. Before the hand-over,
:func:`staged_report_state` reads what ``staged/<run ID>/`` already holds:
the same build with the same report is not handed over again when the
folder's delivery record already covers it, and the same build with another
report is refused, with the command that stages the folder under the default
run ID instead.

Staging is not publication: ``releases/`` and ``releases.json`` are never
written, so no release's current build changes. No release contract or check
runs: a verified build folder is staged whatever its checks found. The build
folder is never written: the sidecars and the delivery record
(``staged_dataset.json``) go into a sidecar folder outside it, by default
``<out>/staged/<run ID>/``.

``microcosm-stage-release-build`` (:func:`main`) starts a short-lived emitter
with only its Hugging Face module, stages the folder and prints the delivery
record. The hand-over names the build for the collector
(``release_publication.collector_provenance``), so the emitter submits the
bundle's calibration diagnostics there once its commit lands. The emitter
uploads with the machine's own Hugging Face credential, which must be able to
write the destination; the command checks that before it hands anything over.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from microcosm_emitter_interface import (
    VERIFICATION_REPORT_FILE_NAME,
    VERIFICATION_REPORT_ROLE,
)
from microcosm_emitter_interface.identifiers import safe_identifier

from microcosm.build.release_publication import collector_provenance
from microcosm.build.staging_dataset import (
    DEFAULT_STAGED_DATASET_PREFIX,
    RESTAGE_WAIT_SECONDS,
    STAGED_BUNDLE_RETENTION,
    STAGED_MANIFEST_FILENAME,
    BundleEmitter,
    StagedDatasetBundle,
    StagedDatasetDelivery,
    delivery_covers_bundle,
    hub_offline,
    local_only_staged_dataset,
    stage_bundle,
    validate_staged_dataset_delivery,
    write_access_problem,
    write_sidecars,
)
from microcosm.build.staging_storage import HuggingFaceDatasetStorage, parse_utc_time
from microcosm.build.telemetry_emitter import start_bundle_emitter
from microcosm.data.registry import spec_for_release
from microcosm.data.release import build_folder_identity, missing_on_hub

__all__ = [
    "DELIVERY_RECORD_FILENAME",
    "StagedReportState",
    "default_staged_run_id",
    "main",
    "stage_build_folder",
    "staged_report_state",
    "staging_repository",
]

#: The delivery record written into the sidecar folder in every mode.
DELIVERY_RECORD_FILENAME = "staged_dataset.json"
#: The folder the builders write build folders in, under their output folder.
_RELEASES_FOLDER = "releases"
#: The command that verifies a build folder and lists its report.
_VERIFY_COMMAND = "microcosm-verify-release-build"
#: What ``staged/<run ID>/`` holds, compared with a build folder: nothing this
#: command can read, this build with the folder's verification report, or this
#: build with another report (the build was verified again).
StagedReportState = Literal["absent", "same_report", "other_report"]


@dataclass(frozen=True)
class _ListedReport:
    """The verification report a build folder's release manifest lists."""

    sha256: str
    verified_at: datetime


def _release_manifest(folder: Path) -> Mapping[str, Any]:
    manifest = json.loads((folder / "release_manifest.json").read_text())
    if not isinstance(manifest, Mapping):
        raise ValueError(f"{folder}/release_manifest.json is not an object.")
    return manifest


def _listed_report_entry(folder: Path) -> Mapping[str, Any]:
    """The release manifest's one ``verification_report`` artifact entry.

    Raises ``ValueError`` when the folder lists none (it has not been
    verified), more than one, or one under another file name.
    """

    artifacts = _release_manifest(folder).get("artifacts")
    entries = [
        entry
        for entry in (artifacts.values() if isinstance(artifacts, Mapping) else ())
        if isinstance(entry, Mapping) and entry.get("role") == VERIFICATION_REPORT_ROLE
    ]
    if not entries:
        raise ValueError(
            f"{folder} lists no {VERIFICATION_REPORT_FILE_NAME} in its release "
            f"manifest, so it has not been verified; run {_VERIFY_COMMAND} on it "
            "first. Only a verified build folder is staged."
        )
    if len(entries) > 1:
        raise ValueError(
            f"{folder}/release_manifest.json lists more than one "
            f"{VERIFICATION_REPORT_ROLE} artifact."
        )
    (entry,) = entries
    if entry.get("path") != VERIFICATION_REPORT_FILE_NAME:
        raise ValueError(
            f"{folder}/release_manifest.json lists its {VERIFICATION_REPORT_ROLE} "
            f"as {entry.get('path')!r}, not {VERIFICATION_REPORT_FILE_NAME}."
        )
    if not isinstance(entry.get("sha256"), str):
        raise ValueError(
            f"{folder}/release_manifest.json lists its "
            f"{VERIFICATION_REPORT_FILE_NAME} without a SHA-256."
        )
    return entry


def _listed_report(folder: Path, artifact_root: Path | str | None) -> _ListedReport:
    """The folder's listed verification report: its digest and ``verified_at``.

    The report is read from the folder, else from ``artifact_root``. Raises
    ``ValueError`` for an unverified folder, or a report whose ``verified_at``
    is not a UTC time as ``YYYY-MM-DDTHH:MM:SSZ``; ``FileNotFoundError`` when
    the listed report is in neither place.
    """

    entry = _listed_report_entry(folder)
    candidates = [folder / VERIFICATION_REPORT_FILE_NAME]
    if artifact_root is not None:
        candidates.append(
            Path(artifact_root).expanduser().resolve() / VERIFICATION_REPORT_FILE_NAME
        )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            f"{folder} lists {VERIFICATION_REPORT_FILE_NAME}, but it is not in the "
            "folder" + ("" if artifact_root is None else " or the artifact root") + "."
        )
    try:
        report = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not JSON ({error}).") from error
    verified_at = (
        parse_utc_time(report.get("verified_at"))
        if isinstance(report, Mapping)
        else None
    )
    if verified_at is None:
        raise ValueError(
            f"{path} has no verified_at as a UTC time of the form "
            "YYYY-MM-DDTHH:MM:SSZ, which names the staged run ID; verify the "
            f"folder again with {_VERIFY_COMMAND}."
        )
    return _ListedReport(sha256=entry["sha256"], verified_at=verified_at)


def _run_id_for(build: str, verified_at: datetime) -> str:
    return f"{build}-v{verified_at.strftime('%Y%m%dT%H%M%SZ')}"


def default_staged_run_id(
    build_folder: Path | str, *, artifact_root: Path | str | None = None
) -> str:
    """The run ID a verified build folder is staged under unless one is named.

    ``<build>-v<verified_at as YYYYMMDDTHHMMSSZ>``, from the folder's listed
    verification report (read from the folder, else from ``artifact_root``),
    so a build verified again is staged as a second bundle. Raises
    ``ValueError`` for a folder that is not verified.
    """

    folder = Path(build_folder).expanduser().resolve()
    _repository, _release, build = build_folder_identity(folder)
    return _run_id_for(build, _listed_report(folder, artifact_root).verified_at)


def _staged_manifest_at(destination: str, run_id: str) -> Mapping[str, Any] | None:
    """``staged/<run ID>/staged_manifest.json`` in ``destination``, if readable.

    None when the file is not there or cannot be read or parsed; a failure
    other than the Hub's answer that the file is absent is also printed as a
    warning, since the hand-over then goes ahead and the emitter compares the
    bundle itself. The file is always fetched from the Hub, never taken from
    a copy an earlier read left in the cache, which may name a bundle the
    daily cleanup has deleted since; a fetch that fails for another reason is
    tried once more (:meth:`HuggingFaceDatasetStorage.fetch_file`).
    """

    path = f"{DEFAULT_STAGED_DATASET_PREFIX}/{run_id}/{STAGED_MANIFEST_FILENAME}"
    storage = HuggingFaceDatasetStorage(destination, api=_hub_api())
    try:
        local = storage.fetch_file(path)
    except Exception as error:  # any failure leaves the comparison to the emitter
        if not missing_on_hub(error):
            _warn_unread(path, destination, error)
        return None
    try:
        staged = json.loads(Path(local).read_text())
    except Exception as error:  # an unparsable file leaves it to the emitter
        _warn_unread(path, destination, error)
        return None
    return staged if isinstance(staged, Mapping) else None


def _warn_unread(path: str, destination: str, error: BaseException) -> None:
    print(
        f"warning: could not read {path} in {destination} ({error}); "
        "the emitter compares the bundle with what is staged there.",
        file=sys.stderr,
        flush=True,
    )


def _report_state(
    staged: Mapping[str, Any] | None, *, release: str, build: str, report_sha256: str
) -> StagedReportState:
    if staged is None:
        return "absent"
    summary = staged.get("summary")
    if not isinstance(summary, Mapping) or (
        summary.get("release"),
        summary.get("build"),
    ) != (release, build):
        return "absent"
    files = staged.get("files")
    report = (
        files.get(VERIFICATION_REPORT_FILE_NAME) if isinstance(files, Mapping) else None
    )
    staged_sha256 = report.get("sha256") if isinstance(report, Mapping) else None
    return "same_report" if staged_sha256 == report_sha256 else "other_report"


def staging_repository(release: str) -> str:
    """The repository a release's staged bundles go to.

    The registry entry's ``staged_bundle_repo``, when the registry has one
    for ``release``. The reported-receipt donor release has none: its
    bundles go to the US staging repository, the US national release's
    ``staged_bundle_repo``. Nor have BE's releases: theirs go to the
    staging repository BE's release contract names (``hf.staging_repo``).

    Raises:
        ValueError: Any other release, naming the option that gives the
            repository (``--repo-id``).
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.data.contract import (
        US_NATIONAL_RELEASE_ID,
        US_RECEIPT_DONOR_RELEASE_ID,
        is_be_release,
    )

    try:
        return spec_for_release(release).staged_bundle_repo
    except ValueError as error:
        if release == US_RECEIPT_DONOR_RELEASE_ID:
            return spec_for_release(US_NATIONAL_RELEASE_ID).staged_bundle_repo
        if is_be_release(release):
            contract = load_country_spec("be").release_contract
            if contract is not None:
                return contract.staging_repo
        raise ValueError(
            f"{error} Name the bundle's repository (--repo-id)."
        ) from error


def _destination(release: str, repository: str | None) -> str:
    if repository is not None:
        if not repository.strip():
            raise ValueError("the repository named for the bundle is empty.")
        return repository
    return staging_repository(release)


def staged_report_state(
    build_folder: Path | str, *, run_id: str, repository: str | None = None
) -> StagedReportState:
    """What ``staged/<run ID>/`` holds, compared with this verified build folder.

    Reads ``staged/<run ID>/staged_manifest.json`` from ``repository``, else
    from the release's staging repository (:func:`staging_repository`):
    ``same_report`` when it names
    this folder's release and build and lists the folder's verification
    report digest (``files["verification_report.json"].sha256``),
    ``other_report`` when it names this build with another report (the build
    was verified again), and ``absent`` when it cannot be read or names
    another build, whose bundle the emitter's own check refuses
    (``REMOTE_DIFFERS``). Raises ``ValueError`` for an unsafe run ID, an
    unverified folder or a release with no staging repository and no
    ``repository``.
    """

    safe_identifier(run_id, label="run_id")
    folder = Path(build_folder).expanduser().resolve()
    _repository, release, build = build_folder_identity(folder)
    report_sha256 = _listed_report_entry(folder)["sha256"]
    destination = _destination(release, repository)
    return _report_state(
        _staged_manifest_at(destination, run_id),
        release=release,
        build=build,
        report_sha256=report_sha256,
    )


def _hub_api() -> Any:
    """The Hugging Face API staging reads with (test seam; None: ``HfApi()``)."""

    return None


def _existing_delivery(sidecars: Path) -> Any:
    try:
        return json.loads((sidecars / DELIVERY_RECORD_FILENAME).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _staged_time(staged: Mapping[str, Any]) -> datetime | None:
    """When the staged bundle was staged, from its ``expires_at``, if it has one."""

    expires_at = parse_utc_time(staged.get("expires_at"))
    return None if expires_at is None else expires_at - STAGED_BUNDLE_RETENTION


def _verified_again_message(
    *,
    folder: Path,
    artifact_root: Path | str | None,
    repository: str | None,
    destination: str,
    run_id: str,
    build: str,
    default_run_id: str,
) -> str:
    held = (
        f"{DEFAULT_STAGED_DATASET_PREFIX}/{run_id}/ in {destination} already holds "
        f"build {build} with another verification report (the build was verified "
        "again)"
    )
    if default_run_id == run_id:
        return (
            f"{held}, verified at the same second as this folder's report; verify "
            f"the folder again with {_VERIFY_COMMAND}, then stage it."
        )
    command = ["microcosm-stage-release-build", str(folder)]
    if artifact_root is not None:
        command += ["--artifact-root", str(Path(artifact_root).expanduser().resolve())]
    if repository is not None:
        command += ["--repo-id", destination]
    command += ["--run-id", default_run_id]
    return f"{held}; stage this folder by hand under another run ID: " + " ".join(
        shlex.quote(part) for part in command
    )


def _default_sidecar_dir(build_folder: Path | str, run_id: str) -> Path:
    """Where a build folder's sidecars go unless the caller names a folder.

    ``<out>/staged/<run ID>/`` for a build folder at ``<out>/releases/<release>/``,
    the layout every builder writes, else ``staged/<run ID>/`` beside the
    build folder. Never inside ``releases/``, whose every folder is read as a
    release.
    """

    folder = Path(build_folder).expanduser().resolve()
    parent = folder.parent
    out = parent.parent if parent.name == _RELEASES_FOLDER else parent
    return out / DEFAULT_STAGED_DATASET_PREFIX / run_id


def stage_build_folder(
    build_folder: Path | str,
    *,
    emitter: BundleEmitter | None,
    run_id: str | None = None,
    artifact_root: Path | str | None = None,
    sidecar_dir: Path | str | None = None,
    repository: str | None = None,
    local_only: bool = False,
    wait_seconds: float = RESTAGE_WAIT_SECONDS,
) -> StagedDatasetDelivery:
    """Stage the verified ``build_folder`` as one bundle; return its delivery record.

    The folder must list its ``verification_report.json`` (read from the
    folder, else from ``artifact_root``). The run ID is ``run_id``, else
    :func:`default_staged_run_id`; the sidecars go into ``sidecar_dir``, else
    ``<out>/staged/<run ID>/`` for a build folder at
    ``<out>/releases/<release>/`` (else ``staged/<run ID>/`` beside it). With
    ``local_only``, or while ``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE`` is
    set, the sidecars are written and the bundle is recorded as
    ``local_only`` (``emitter`` may then be None).

    Otherwise the bundle goes to ``repository``, else the release's staging
    repository (:func:`staging_repository`). When ``staged/<run ID>/`` there already holds this
    build with the folder's report (:func:`staged_report_state`) and the
    sidecar folder's delivery record covers the bundle, that record is
    returned and nothing is handed over; without such a record the bundle is
    handed over again, keeping the staged bundle's expiry, and the emitter
    finds it already staged. Else, once the emitter's write-access check
    passes, the bundle is handed over and the function waits at most
    ``wait_seconds`` for the emitter's first upload attempt. The delivery
    record is also written to ``staged_dataset.json`` in the sidecar folder.

    Raises:
        ValueError: For a problem found before the hand-over: a folder that
            is not a build-folder release named after its release, a folder
            whose release manifest lists no verification report (it has not
            been verified), a report without ``verified_at``, a run ID whose
            staged bundle holds this build with another verification report
            (the message names the command that stages the folder under the
            default run ID), a file
            whose bytes differ from the release manifest, a repeated name, a
            file with one of the sidecar roles or a role the emitter refuses,
            an artifact entry without a bare file name, a role or a SHA-256,
            an unsafe run ID, an empty ``repository``, a sidecar folder inside
            the build folder or another build folder, directly under
            ``releases/`` or equal to the artifact root, a release with no
            registry entry when no ``repository`` is given, a build ID the
            collector interface refuses, or a destination the emitter cannot
            write. Every outcome of the hand-over is recorded in the
            delivery record instead.
        FileNotFoundError: If a file the release manifest lists is missing.
        OSError: If the sidecar folder or a file cannot be read or written.
    """

    if repository is not None and not repository.strip():
        raise ValueError("the repository named for the bundle is empty.")
    folder = Path(build_folder).expanduser().resolve()
    _repository, release, build = build_folder_identity(folder)
    report = _listed_report(folder, artifact_root)
    default_run_id = default_staged_run_id(folder, artifact_root=artifact_root)
    staged_run_id = default_run_id if run_id is None else run_id
    sidecars = (
        _default_sidecar_dir(folder, staged_run_id)
        if sidecar_dir is None
        else Path(sidecar_dir).expanduser().resolve()
    )
    bundle = StagedDatasetBundle.from_build_folder(
        folder,
        run_id=staged_run_id,
        sidecar_dir=sidecars,
        artifact_root=artifact_root,
    )
    if local_only or hub_offline():
        if not local_only:
            print(
                "warning: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set, so the "
                f"bundle of {folder} stays on disk and is recorded as local_only.",
                file=sys.stderr,
                flush=True,
            )
        write_sidecars(
            bundle,
            repository=None,
            prefix=DEFAULT_STAGED_DATASET_PREFIX,
            telemetry=None,
        )
        delivery = local_only_staged_dataset(
            bundle, prefix=DEFAULT_STAGED_DATASET_PREFIX
        )
    else:
        try:
            provenance = collector_provenance(release, build)
        except ValueError as error:
            raise ValueError(
                f"the build ID {build!r} is not one the collector accepts "
                f"({error}); nothing was handed over."
            ) from error
        destination = _destination(release, repository)
        staged = _staged_manifest_at(destination, staged_run_id)
        state = _report_state(
            staged, release=release, build=build, report_sha256=report.sha256
        )
        if state == "other_report":
            raise ValueError(
                _verified_again_message(
                    folder=folder,
                    artifact_root=artifact_root,
                    repository=repository,
                    destination=destination,
                    run_id=staged_run_id,
                    build=build,
                    default_run_id=default_run_id,
                )
            )
        staged_at = None
        if state == "same_report" and staged is not None:
            existing = _existing_delivery(sidecars)
            if delivery_covers_bundle(existing, bundle, repository=destination):
                print(
                    f"{folder} is already staged to {destination} under "
                    f"{bundle.remote_prefix(DEFAULT_STAGED_DATASET_PREFIX)} with "
                    "this verification report; nothing was handed over.",
                    file=sys.stderr,
                    flush=True,
                )
                return validate_staged_dataset_delivery(existing)
            staged_at = _staged_time(staged)
        problem = write_access_problem(emitter, destination)
        if problem is not None:
            raise ValueError(problem)
        write_sidecars(
            bundle,
            repository=destination,
            prefix=DEFAULT_STAGED_DATASET_PREFIX,
            telemetry=None,
            staged_at=staged_at,
        )
        print(
            f"staging {folder} to {destination} under "
            f"{bundle.remote_prefix(DEFAULT_STAGED_DATASET_PREFIX)}...",
            file=sys.stderr,
            flush=True,
        )
        delivery = stage_bundle(
            bundle,
            emitter=emitter,
            repository=destination,
            prefix=DEFAULT_STAGED_DATASET_PREFIX,
            wait_seconds=wait_seconds,
            collector=provenance,
        ).delivery
    (sidecars / DELIVERY_RECORD_FILENAME).write_text(
        json.dumps(delivery, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return delivery


def _start_bundle_emitter() -> BundleEmitter:
    """This command's own short-lived emitter (test seam)."""

    return start_bundle_emitter()


def _wait_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number of seconds") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("must be a finite, nonnegative number")
    return seconds


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microcosm-stage-release-build",
        description=(
            "Stage a verified build folder of any release as one bundle under "
            "staged/<run ID>/ in its release's staged-bundle repository, "
            "through a short-lived emitter. The folder must list the "
            "verification_report.json that microcosm-verify-release-build "
            "writes. Nothing is published."
        ),
    )
    parser.add_argument(
        "build_folder",
        type=Path,
        help="The build folder, named after its release (<out>/releases/<release>).",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help=(
            "Where the artifacts the folder does not hold are read from, such "
            "as an H5 written beside the folder."
        ),
    )
    parser.add_argument(
        "--run-id",
        help=(
            "The staged run ID (default: <build>-v<the verification report's "
            "verified_at as YYYYMMDDTHHMMSSZ>, so a build verified again is "
            "staged as a second bundle)."
        ),
    )
    parser.add_argument(
        "--repo-id",
        help=(
            "The Hugging Face dataset repository that receives the bundle "
            "(default: the release's staging repository: its staged_bundle_repo "
            "in the dataset registry, the US one for the reported-receipt donor "
            "release, BE's release contract's for BE's releases)."
        ),
    )
    parser.add_argument(
        "--sidecar-dir",
        type=Path,
        help=(
            "Where staged_manifest.json, sha256sums.txt and staged_dataset.json "
            "are written (default: <out>/staged/<run ID>/ for a folder at "
            "<out>/releases/<release>/). Never inside the build folder."
        ),
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help=(
            "Check the folder and write the sidecars without starting an "
            "emitter or uploading anything."
        ),
    )
    parser.add_argument(
        "--wait-seconds",
        type=_wait_seconds,
        default=RESTAGE_WAIT_SECONDS,
        help=(
            "How long to wait for the emitter's upload attempt before closing it "
            f"(default {RESTAGE_WAIT_SECONDS:g}: three hours). Closing the emitter "
            "abandons an upload still running; the next emitter started on this "
            "machine retries it."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """``microcosm-stage-release-build``: 0 once the bundle is staged or kept local.

    It prints the delivery record as JSON and exits 0 when the bundle was
    uploaded or already staged (including a bundle with this verification
    report that the sidecar folder's delivery record already covers, which is
    not handed over again), or kept on disk with ``--local-only``, and 1
    otherwise. An unverified folder, or a run ID whose staged bundle holds this
    build with another verification report, exits 1 before the hand-over. A problem found before the hand-over, or a file that cannot be
    read or written, prints ``error: <reason>`` and exits 1. With ``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE`` set and no
    ``--local-only``, it exits 1 before starting an emitter, which would
    inherit the setting and never upload.
    """

    args = _parser().parse_args(argv)
    if not args.local_only and hub_offline():
        print(
            "error: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set, so the emitter "
            "cannot upload the bundle; unset it, or pass --local-only.",
            file=sys.stderr,
        )
        return 1
    emitter = None if args.local_only else _start_bundle_emitter()
    try:
        delivery = stage_build_folder(
            args.build_folder,
            emitter=emitter,
            run_id=args.run_id,
            artifact_root=args.artifact_root,
            sidecar_dir=args.sidecar_dir,
            repository=args.repo_id,
            local_only=args.local_only,
            wait_seconds=args.wait_seconds,
        )
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if emitter is not None:
            emitter.close()
    print(json.dumps(delivery, indent=2, sort_keys=True))
    landed = delivery["status"] in ("uploaded", "already_staged")
    return 0 if landed or delivery["mode"] == "local_only" else 1


if __name__ == "__main__":  # pragma: no cover - the console script calls main
    raise SystemExit(main())
