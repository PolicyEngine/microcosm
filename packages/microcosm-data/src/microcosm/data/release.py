"""Check a release build before it publishes.

A release publishes each build into its own folder,
``releases/<release>/<build>/``, when
:func:`~microcosm.data.contract.publishes_to_build_folder` names it: the UK
national and dense releases, each UK local-area release that the dataset
registry names, the US releases
(:data:`~microcosm.data.contract.US_RELEASES`) and BE's releases
(:data:`~microcosm.data.contract.BE_RELEASES`).
``microcosm-publish-release-build`` (``microcosm.build.release_publication``,
in ``microcosm-build``) hands each build to the emitter's ``publish_release``
call, and the repository's ``releases.json`` records which build is current.
Before it does, :func:`publication_refusal` refuses non-release smoke output,
and :func:`prepare_build_folder_release` checks the build against its release
contract and lists its files with their roles. A build's last step ran the
contract's data checks and refused an incomplete reform validation and
progress uploads that never arrived, and recorded that it did
(:mod:`microcosm.data.build_checks`); for such a build the contract runs its
upload checks only, except a UK dense build's, which runs whole. Any other
build (one made before builds recorded their own checks, or a US
certification whose final checks refused it after scoring) is refused here
for either, unless given the same override, and gets the data checks too. A
US national or evidence calibration build without that record is refused for
a missing reform validation too, as certification refuses it. Upload
refuses a US compatibility recertification before any of these checks:
Microcosm no longer publishes them. For a build whose certification record
(``release_certification.json``) certifies it but whose build manifest
records no checks (a US certification its final checks refused),
:func:`complete_build_checks_at_upload` runs those checks before the files
are listed and records them, with every override certification and upload
were given, so the published build manifest lists them all. Nothing here
writes to the Hub. No command publishes a release that
``publishes_to_build_folder`` does not name: the June 2023 UK release and
``populace-uk-<year>-<tier>-k<N>`` releases take no new builds, and a new
country's releases join it in the pull request that authorizes their first
publication.

Before each repository switched to ``releases.json``, its builds were
published under ``releases/<build_id>/`` with a tag each, and a
``latest.json`` pointer file at its root named the current release and the
path of each of its contract files. Each repository's switch deleted its
``latest.json``, the UK releases' ``latest-<line>.json`` files and the US
repository's ``latest-evidence.json``, and Microcosm neither reads nor
writes pointer files: ``releases.json`` names each release's current build.
Since the US switch, an evidence-tier build (microcosm#506) is a build of
:data:`~microcosm.data.contract.US_EVIDENCE_RELEASE_ID`, whose current
build in ``releases.json`` took the place of ``latest-evidence.json``.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from microcosm.data import contract as release_contract
from microcosm.data.build_checks import (
    ALLOW_INCOMPLETE_REFORM_VALIDATION,
    ALLOW_MISSING_STAGING,
    complete_build_checks,
    recorded_build_checks,
    reform_validation_failure,
    staging_failure,
)
from microcosm.data.contract import (
    BE_RELEASES,
    BUILD_MANIFEST_FILE_ROLE,
    CHECKSUMS_FILE,
    CHECKSUMS_FILE_ROLE,
    NATIONAL_DEFAULT_DATASET_ROLE,
    RELEASE_MANIFEST_FILE_ROLE,
    RELEASE_ROLES,
    US_EVIDENCE_RELEASE_ID,
    US_NATIONAL_RELEASE_ID,
    US_RELEASES,
    publishes_to_build_folder,
    unregistered_uk_local_release,
    validate_evidence_release_dir,
    validate_release_dir,
)
from microcosm.data.release_certification import (
    RELEASE_CERTIFICATION_FILENAME,
    RELEASE_CERTIFICATION_KIND,
)
from microcosm.data.transport_evidence import validate_transport_donor_evidence

__all__ = [
    "BUILD_FOLDER_PUBLICATION_COMMAND",
    "BuildFolderFile",
    "BuildFolderRelease",
    "TAGGED_RELEASE_ADVICE",
    "UNREGISTERED_UK_LOCAL_RELEASE_ADVICE",
    "build_folder_files",
    "build_folder_identity",
    "complete_build_checks_at_upload",
    "prepare_build_folder_release",
    "missing_on_hub",
    "not_a_build_folder_release_reason",
    "publication_refusal",
]

#: Where a build-folder release publishes from: the workspace command that
#: hands each build to the emitter (``microcosm.build.release_publication``).
BUILD_FOLDER_PUBLICATION_COMMAND = "microcosm-publish-release-build"
#: Where a release that does not publish into build folders goes. Once its
#: repository records its builds in ``releases.json``, every US build
#: publishes into one of the US releases (``microcosm.data.contract.
#: US_RELEASES``), every BE build into one of BE's (``microcosm.data.
#: contract.BE_RELEASES``), and the other UK releases take no new builds;
#: the UK switch moved the June 2023 build into a build folder of release
#: ``populace-uk-2023``.
TAGGED_RELEASE_ADVICE = (
    "US builds publish into microcosm-us-2024-national, -local, "
    "-receipt-donor, -evidence, -annual or -local-annual, and BE builds into "
    f"{' or '.join(sorted(BE_RELEASES))}, in a directory named after the "
    "release; "
    "the June 2023 UK release and populace-uk-<year>-<tier>-k<N> releases "
    "take no new builds once the UK repository records its builds in "
    "releases.json."
)


#: Why ``microcosm-publish-release-build`` refuses a UK local-area release
#: that the dataset registry does not name.
UNREGISTERED_UK_LOCAL_RELEASE_ADVICE = (
    "The dataset registry (microcosm.data.registry.REGISTRY) names no UK "
    "local-area release with this k. The pull request that authorizes a k's "
    "first publication adds its registry entry, and its builds then publish "
    f"with `{BUILD_FOLDER_PUBLICATION_COMMAND}`."
)


def not_a_build_folder_release_reason(release_id: str) -> str:
    """Why ``release_id`` cannot publish into a build folder, for a refusal."""
    advice = (
        UNREGISTERED_UK_LOCAL_RELEASE_ADVICE
        if unregistered_uk_local_release(release_id)
        else TAGGED_RELEASE_ADVICE
    )
    return f"release {release_id!r} does not publish into build folders. {advice}"


@dataclass(frozen=True)
class BuildFolderFile:
    """One file of a build folder: its bare name, role, local path and digest."""

    name: str
    role: str
    path: Path
    sha256: str
    bytes: int


@dataclass(frozen=True)
class BuildFolderRelease:
    """A checked build of a build-folder release, ready to hand to the emitter.

    ``release_role`` is the release's role in ``releases.json``
    (:data:`~microcosm.data.contract.RELEASE_ROLES`). ``files`` lists the
    release manifest, the build manifest, every artifact the release manifest
    declares and the checksum ledger when there is one, each once.
    ``contract_warnings`` are the release contract's warnings, which never
    refuse a build.
    """

    release_dir: Path
    repository: str
    release: str
    build: str
    release_role: str
    files: tuple[BuildFolderFile, ...]
    calibration_diagnostics_available: bool
    contract_warnings: tuple[str, ...] = ()


def build_folder_identity(release_dir: Path | str) -> tuple[str, str, str]:
    """``(repository, release, build)`` named by a build folder's release manifest.

    Reads only the manifest, so a published build can be promoted from its
    local directory without checking it again; raises ``ValueError`` if the
    directory is not a build-folder release or its manifest does not name
    the release, the build and one repository.
    """
    release_dir = Path(release_dir)
    if not publishes_to_build_folder(release_dir.name):
        raise ValueError(not_a_build_folder_release_reason(release_dir.name))
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    if not isinstance(manifest, Mapping):
        raise ValueError(f"{release_dir}/release_manifest.json is not an object.")
    release, build = manifest.get("release"), manifest.get("build")
    if release != release_dir.name or not isinstance(build, str) or not build:
        raise ValueError(
            f"{release_dir}/release_manifest.json does not name release "
            f"{release_dir.name!r} and a build."
        )
    artifacts = manifest.get("artifacts")
    repositories = sorted(
        {
            str(entry.get("repo_id"))
            for entry in (artifacts.values() if isinstance(artifacts, Mapping) else ())
            if isinstance(entry, Mapping)
        }
    )
    if len(repositories) != 1:
        raise ValueError(
            f"release {release!r} declares artifacts in more than one repository "
            f"({repositories}); a build is published into one repository."
        )
    return repositories[0], release, build


def build_folder_files(
    release_dir: Path | str, *, artifact_root: Path | str | None = None
) -> list[BuildFolderFile]:
    """Every file a build folder publishes, each with its role and digest.

    It reads ``release_manifest.json`` in ``release_dir`` and lists the
    release manifest (role ``release_manifest``), the build manifest
    (``build_manifest``), the checksum ledger (``checksums``) when there is
    one, and each artifact the release manifest declares, with its own role.
    An artifact is read from ``release_dir``, or else from ``artifact_root``
    (the H5 and the calibration weights may live beside the folder), and
    must match the SHA-256 the release manifest records. No release contract
    runs here: :func:`prepare_build_folder_release` runs it first, and a
    staged bundle (``microcosm.build.staging_dataset``) lists a build folder
    with this function without one.

    Raises:
        FileNotFoundError: If a file is in neither directory.
        ValueError: If an artifact's bytes differ from the release manifest,
            or the folder names a file twice.
    """
    release_dir = Path(release_dir)
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    release = manifest.get("release")
    root = Path(artifact_root) if artifact_root is not None else None
    sources: list[tuple[str, str, Path, str | None]] = [
        ("release_manifest.json", RELEASE_MANIFEST_FILE_ROLE, release_dir, None),
        ("build_manifest.json", BUILD_MANIFEST_FILE_ROLE, release_dir, None),
    ]
    if (release_dir / CHECKSUMS_FILE).is_file():
        sources.append((CHECKSUMS_FILE, CHECKSUMS_FILE_ROLE, release_dir, None))
    for entry in manifest["artifacts"].values():
        name = entry["path"]
        directory = release_dir
        if not (release_dir / name).is_file() and root is not None:
            directory = root
        sources.append((name, entry["role"], directory, entry["sha256"]))
    files: list[BuildFolderFile] = []
    for name, role, directory, expected_sha256 in sources:
        local = directory / name
        if not local.is_file():
            raise FileNotFoundError(
                f"{name} of release {release!r} is in neither {release_dir} nor "
                f"the artifact root {root}."
            )
        digest = _sha256(local)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(
                f"{name} has sha256 {digest}, but release_manifest.json records "
                f"{expected_sha256}."
            )
        files.append(BuildFolderFile(name, role, local, digest, local.stat().st_size))
    names = [item.name for item in files]
    if len(set(names)) != len(names):
        raise ValueError(f"release {release!r} names a file twice: {sorted(names)}.")
    return files


def _refuse_misplaced_parent_inputs(
    release_dir: Path,
    parent_h5: Path | str | None,
    compatibility_wheels: tuple[Path | str, ...],
) -> None:
    """Refuse a parent H5 or tested wheels for a build whose contract takes none.

    A source enrichment's contract replays its parent's H5 and the tested
    wheels; no other build's contract takes them.
    """
    if parent_h5 is None and not compatibility_wheels:
        return
    from microcosm.data.source_enrichment import SOURCE_ENRICHMENT_RELEASE_TYPE

    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    release_type = (
        manifest.get("release_type") if isinstance(manifest, Mapping) else None
    )
    if release_type != SOURCE_ENRICHMENT_RELEASE_TYPE:
        raise ValueError(
            "parent_h5 and compatibility_wheels require a source_enrichment release."
        )


def prepare_build_folder_release(
    release_dir: Path | str,
    *,
    artifact_root: Path | str | None = None,
    repository: str | None = None,
    parent_h5: Path | str | None = None,
    compatibility_wheels: tuple[Path | str, ...] = (),
) -> BuildFolderRelease:
    """Check a build-folder release's build and list the files it publishes.

    The release contract runs first: the evidence contract for a build of
    the US evidence-tier release, the certified one otherwise. Each artifact is read from the release
    directory, or else from ``artifact_root`` (the H5 and the calibration
    weights live beside the candidate), and must match the SHA-256 its
    manifest records. ``repository``, when given, must be the one the
    artifacts name. A source enrichment's contract also takes its parent's
    H5 (``parent_h5``) and the tested wheels (``compatibility_wheels``); any
    other build refuses them. A build
    whose manifest records its own checks
    (:func:`~microcosm.data.build_checks.recorded_build_checks`) ran the
    contract's data checks when it finished, so only the upload checks run
    here. Nothing on the Hub is read or written.

    Raises:
        ReleaseContractError: If the build breaks its release contract.
        ValueError: If the directory is not a build-folder release, names more
            than one repository, a file's bytes differ from the manifest,
            the record of the build's own checks is malformed, or required
            donor evidence is absent or supplied evidence is invalid.
        FileNotFoundError: If an artifact is in neither directory.
    """
    release_dir = Path(release_dir)
    named_repository, release, build = build_folder_identity(release_dir)
    _refuse_misplaced_parent_inputs(release_dir, parent_h5, compatibility_wheels)
    data_checks = recorded_build_checks(release_dir) is None
    contract_warnings: list[str] = []
    if release == US_EVIDENCE_RELEASE_ID:
        # An evidence-tier build records the validation checks it failed, so
        # its own contract runs; the certified one would refuse it.
        validate_evidence_release_dir(release_dir, data_checks=data_checks)
    else:
        contract_warnings = validate_release_dir(
            release_dir,
            parent_h5=parent_h5,
            artifact_root=artifact_root,
            compatibility_wheels=tuple(compatibility_wheels),
            data_checks=data_checks,
        )
        for contract_warning in contract_warnings:
            warnings.warn(f"release contract: {contract_warning}", stacklevel=2)
    if repository is not None and repository != named_repository:
        raise ValueError(
            f"release {release!r} names {named_repository} in its artifacts, not "
            f"{repository}."
        )
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    dataset_role = manifest.get("dataset_role", NATIONAL_DEFAULT_DATASET_ROLE)
    release_role = RELEASE_ROLES.get(dataset_role)
    if release_role is None:
        raise ValueError(
            f"release {release!r} declares dataset_role {dataset_role!r}, which "
            "has no role in releases.json."
        )
    expected_role = US_RELEASES.get(release)
    if expected_role is not None and release_role != expected_role:
        raise ValueError(
            f"release {release!r} has role {expected_role!r} in releases.json, but "
            f"this build declares dataset_role {dataset_role!r} (role "
            f"{release_role!r}); publish it into a release of its role."
        )
    files = build_folder_files(release_dir, artifact_root=artifact_root)
    # Always check publication evidence, including already-checked builds and
    # retries. Reading an old published build does not call this boundary.
    validate_transport_donor_evidence(
        manifest,
        json.loads((release_dir / "build_manifest.json").read_text()),
        release=release,
        build=build,
        required=release in release_contract.TRANSPORT_DONOR_EVIDENCE_RELEASES,
    )
    diagnostics_declaration = manifest.get("calibration_diagnostics")
    diagnostics_available = not (
        isinstance(diagnostics_declaration, Mapping)
        and diagnostics_declaration.get("status") == "failed"
    )
    if not diagnostics_available:
        warnings.warn(
            "Publishing a dataset whose calibration diagnostics generation failed: "
            f"{diagnostics_declaration.get('error_code')}: "
            f"{diagnostics_declaration.get('message')}",
            stacklevel=2,
        )
    return BuildFolderRelease(
        release_dir=release_dir,
        repository=named_repository,
        release=release,
        build=build,
        release_role=release_role,
        files=tuple(files),
        calibration_diagnostics_available=diagnostics_available,
        contract_warnings=tuple(contract_warnings),
    )


def _non_release_artifact(release_dir: Path) -> bool:
    """Return whether the manifest explicitly identifies non-release output."""

    path = release_dir / "build_manifest.json"
    if not path.exists():
        return False
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(manifest, dict) and (
        manifest.get("non_release") is True
        or manifest.get("release_posture") == "non_release_smoke"
    )


def _calibration_release(release_dir: Path) -> bool:
    """Whether ``release_dir`` holds a calibration build: its release
    manifest declares ``release_type`` ``calibration`` or no type at all.

    A manifest that does not read counts as one; the release contract
    refuses it anyway.
    """

    try:
        manifest = json.loads((release_dir / "release_manifest.json").read_text())
    except (OSError, ValueError):
        return True
    return (
        not isinstance(manifest, Mapping)
        or manifest.get("release_type", "calibration") == "calibration"
    )


def publication_refusal(
    release_dir: Path,
    *,
    allow_incomplete_reform_validation: bool = False,
    allow_missing_staging: bool = False,
) -> str | None:
    """Why a release must not be published, read from its local files, or None.

    The checks ``microcosm-publish-release-build`` runs before a build's
    release contract. A US compatibility recertification is refused first:
    Microcosm no longer publishes them, and policyengine.py's
    ``scripts/bundle.py check-compatibility`` replaces them. Non-release
    smoke output is refused. A build whose
    manifest records its own checks refused, or recorded the override it was
    given for, a reform validation that skipped its out-of-sample reforms and
    progress uploads that never arrived when it finished. Upload checks
    either only for a build without that record: one made
    before builds recorded their own checks, or a US certification whose
    final checks refused it after scoring, which keeps its manifests. A US
    national or evidence calibration build among them is refused for a
    missing reform validation too, as certification refuses it; a source
    enrichment published into the national release carries its parent's
    calibration and is not. Each override lifts one of those refusals, so
    such a build publishes without being certified or scored again; for a
    build whose checks upload does not run, an override would lift nothing
    and is refused. A record of the build checks that an earlier run of
    upload wrote (:func:`complete_build_checks_at_upload`, before a hand-over
    that then failed) lists the overrides that run was given, so a retry may
    be given them again.

    Raises:
        ValueError: If the record of the build's own checks is malformed.
    """
    from microcosm.data.compatibility_recertification import (
        NO_LONGER_PUBLISHED,
        is_recertification,
    )

    if is_recertification(release_dir):
        return f"refusing to publish: {NO_LONGER_PUBLISHED}"
    if _non_release_artifact(release_dir):
        return (
            "refusing to publish: build_manifest.json identifies this as "
            "non-release smoke output."
        )
    overrides = [
        option
        for option, given in (
            (ALLOW_INCOMPLETE_REFORM_VALIDATION, allow_incomplete_reform_validation),
            (ALLOW_MISSING_STAGING, allow_missing_staging),
        )
        if given
    ]
    checked_by = None
    build_checks = recorded_build_checks(release_dir)
    if build_checks is not None and (
        build_checks["command"] == BUILD_FOLDER_PUBLICATION_COMMAND
    ):
        overrides = [
            option for option in overrides if option not in build_checks["overrides"]
        ]
        checked_by = (
            f"an earlier run of {BUILD_FOLDER_PUBLICATION_COMMAND} ran this "
            "build's checks and recorded the overrides it was given "
            "(build_checks in build_manifest.json)"
        )
    elif build_checks is not None:
        checked_by = (
            "this build's own checks ran when it finished and recorded their "
            "overrides (build_checks in build_manifest.json)"
        )
    if checked_by is not None:
        if not overrides:
            return None
        lifts = "lifts a check" if len(overrides) == 1 else "lift checks"
        return (
            f"refusing to publish: {' and '.join(overrides)} {lifts} upload "
            "runs only for a build without a record of its own checks; "
            f"{checked_by}. Publish it without the override."
        )
    failures = []
    if not allow_incomplete_reform_validation:
        # US certification requires the file of the calibration builds it
        # places in these releases, and upload repeats that for one it
        # refused. A source enrichment published into the national release
        # carries its parent's calibration and never runs a reform
        # validation.
        failures.append(
            reform_validation_failure(
                release_dir, required=_reform_validation_required(release_dir)
            )
        )
    if not allow_missing_staging:
        failures.append(staging_failure(release_dir))
    failure = next((failure for failure in failures if failure is not None), None)
    if failure is None:
        return None
    return f"refusing to publish: {failure}"


def _reform_validation_required(release_dir: Path) -> bool:
    """Whether a build must carry ``reform_validation.json``: a calibration
    build of the US national or evidence release, as US certification
    requires. A source enrichment published into the national release
    carries its parent's calibration and never runs a reform validation."""

    return Path(release_dir).name in (
        US_NATIONAL_RELEASE_ID,
        US_EVIDENCE_RELEASE_ID,
    ) and _calibration_release(Path(release_dir))


def _certification_record_overrides(release_dir: Path, build: str) -> list[str] | None:
    """The overrides the build's own certification record lists, or None.

    None unless ``release_certification.json`` reads as a record of the
    shared kind that names ``build``: an older build has none or one of an
    older kind, and an annual build carries its base build's. Overrides
    that are not a list of strings count as none here; the release contract
    refuses such a record.
    """

    path = release_dir / RELEASE_CERTIFICATION_FILENAME
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if (
        not isinstance(record, Mapping)
        or record.get("kind") != RELEASE_CERTIFICATION_KIND
        or record.get("build") != build
    ):
        return None
    overrides = record.get("overrides")
    if not isinstance(overrides, list) or not all(
        isinstance(override, str) for override in overrides
    ):
        return []
    return list(overrides)


def complete_build_checks_at_upload(
    release_dir: Path | str,
    *,
    artifact_root: Path | str | None = None,
    allow_incomplete_reform_validation: bool = False,
    allow_missing_staging: bool = False,
) -> bool:
    """Run and record the build checks a certification left to upload.

    US certification writes ``release_certification.json`` before its final
    build checks run. When they refuse the scored build, both manifests stay
    without the record of those checks, and upload publishes the build once
    the fault is fixed or an override given. For a build whose own
    certification record names it and whose build manifest records no
    checks, this runs the build checks
    (:func:`~microcosm.data.build_checks.complete_build_checks`) as
    certification ran them: the evidence contract for a build of the
    evidence release, a required reform validation for a US national or
    evidence calibration build, and each override given here. Their record
    names ``microcosm-publish-release-build`` as the command and lists the
    overrides given here with those the certification record lists, so the
    build manifest that upload publishes lists every override the build was
    given. Upload calls it before it lists the build's files, whose SHA-256
    values then include the changed build manifest; the preflight does not.

    Returns:
        True if it recorded the checks; False for any other build, which it
        leaves as it is: one certified before the record existed, one that
        carries another build's record (an annual build carries its base
        build's), and one whose checks already ran and recorded themselves.

    Raises:
        ReleaseContractError: If a check refuses the build; nothing is
            recorded then.
        ValueError: If the directory is not a build-folder release, or the
            record of the build checks is malformed.
    """

    release_dir = Path(release_dir)
    if not (release_dir / RELEASE_CERTIFICATION_FILENAME).is_file():
        return False
    _, release, build = build_folder_identity(release_dir)
    certification_overrides = _certification_record_overrides(release_dir, build)
    if (
        certification_overrides is None
        or recorded_build_checks(release_dir) is not None
    ):
        return False
    complete_build_checks(
        release_dir,
        command=BUILD_FOLDER_PUBLICATION_COMMAND,
        artifact_root=artifact_root,
        evidence_release=release == US_EVIDENCE_RELEASE_ID,
        require_reform_validation=_reform_validation_required(release_dir),
        allow_incomplete_reform_validation=allow_incomplete_reform_validation,
        allow_missing_staging=allow_missing_staging,
        earlier_overrides=[
            override
            for override in certification_overrides
            if override in (ALLOW_INCOMPLETE_REFORM_VALIDATION, ALLOW_MISSING_STAGING)
        ],
    )
    return True


def missing_on_hub(error: BaseException) -> bool:
    """Whether a download failed because the Hub answered that the file is absent.

    Only that answer counts: ``EntryNotFoundError`` for the Hub's 404
    (``RemoteEntryNotFoundError`` in huggingface_hub 1.x). huggingface_hub
    also raises ``LocalEntryNotFoundError``, a subclass of it and of
    ``FileNotFoundError``, when it could not ask the Hub (a 5xx that outlasted
    its retries, a 403, offline mode) and nothing is cached; that says
    nothing about the file, so it, like every other error, does not count.
    """
    try:
        from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError
    except ImportError:  # pragma: no cover - declared dependency
        return False
    return isinstance(error, EntryNotFoundError) and not isinstance(
        error, LocalEntryNotFoundError
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_ABSENT_REVISION_ERRORS = frozenset({"RevisionNotFoundError", "KeyError"})
_ABSENT_ENTRY_ERRORS = frozenset({"EntryNotFoundError", "FileNotFoundError"})


def _is_absent_revision_error(exc: BaseException) -> bool:
    """A Hub (or fake) answer that the revision does not exist, nothing else."""
    return bool({cls.__name__ for cls in type(exc).__mro__} & _ABSENT_REVISION_ERRORS)


def _is_absent_entry_error(exc: BaseException) -> bool:
    """A Hub (or fake) answer that the file does not exist at that revision.

    huggingface_hub's ``LocalEntryNotFoundError`` is also an
    ``EntryNotFoundError`` and a ``FileNotFoundError``, but it is raised when
    the Hub could not be asked (a 403, a 5xx that outlasted the retries, or
    offline with nothing cached), so it is not that answer.
    """
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & _ABSENT_ENTRY_ERRORS) and "LocalEntryNotFoundError" not in names


def never_cached_offline(error: BaseException) -> bool:
    """Whether huggingface_hub is offline and the file was never cached.

    Offline, the cache is all a reader has, so the loader refuses a
    ``releases.json`` that was never cached, saying so.
    """
    try:
        from huggingface_hub import constants
        from huggingface_hub.utils import LocalEntryNotFoundError
    except ImportError:  # pragma: no cover - declared dependency
        return False
    return bool(constants.HF_HUB_OFFLINE) and isinstance(error, LocalEntryNotFoundError)
