"""``microcosm-stage-release-build``: one staged bundle for any verified build folder.

These tests hand build folders to the in-memory emitter
(``test_support.microcosm_build.emitter``), which commits each bundle to a
small fake Hub that holds several repositories; staging reads what is already
staged from the same fake Hub. They never start an emitter or reach the Hub.
Each folder is verified by the code of ``microcosm-verify-release-build``
(``test_support.microcosm_build.verification_folders``).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

from microcosm.build import build_folder_staging
from microcosm.build.build_verification import verify_release_build
from microcosm.build.staging_dataset import (
    SHA256SUMS_FILENAME,
    STAGED_MANIFEST_FILENAME,
    StagedDatasetError,
    parse_sha256sums,
    validate_staged_dataset_delivery,
)
from microcosm.data.contract import US_LOCAL_RELEASE_ID
from microcosm.data.registry import spec_for_release
from test_support.microcosm_build.emitter import FakeEmitterClient
from test_support.microcosm_build.verification_folders import (
    FAILING_ERROR,
    PASSING_ERROR,
    RELEASES,
    verify_build_folder,
    write_build_folder,
)
from test_support.microcosm_data.release import (
    RELEASE_ID,
    _as_us_national_build_folder_release,
    artifact_root,  # noqa: F401  (a fixture)
    release_dir,  # noqa: F401  (a fixture)
)

#: Where the registry stages the US releases' bundles.
US_STAGING_REPOSITORY = "policyengine/populace-us-staging"
#: The US national dataset and weights, by the names new US builds declare.
US_NATIONAL_DATASET = "microcosm_us_2024.h5"
US_NATIONAL_WEIGHTS = "microcosm_us_2024_calibration.npz"
#: When the fixture folders are verified, as their reports record it.
VERIFIED_AT = "2026-12-24T10:11:12Z"


def verified_run_id(build: str) -> str:
    """The default staged run ID of ``build``, verified at ``VERIFIED_AT``."""
    return f"{build}-v20261224T101112Z"


#: The run ID a verified fixture build is staged under by default.
RUN_ID = verified_run_id(RELEASE_ID)


class MultiRepositoryHub:
    """Several dataset repositories, as ``HfApi`` serves them.

    The fake emitter commits each bundle with it; it records each path's
    last commit, as ``get_paths_info`` does.
    """

    def __init__(self, cache: Path) -> None:
        self.cache = cache
        self.files: dict[tuple[str, str], bytes] = {}
        self.commits: list[dict] = []
        self.commit_of: dict[tuple[str, str], str] = {}
        self.sha = "0" * 40

    def paths(self, repository: str) -> list[str]:
        return sorted(path for repo, path in self.files if repo == repository)

    def file_exists(self, *, repo_id, filename, repo_type):
        assert repo_type == "dataset"
        return (repo_id, filename) in self.files

    def repo_info(self, *, repo_id, repo_type):
        assert repo_type == "dataset"
        return SimpleNamespace(sha=self.sha)

    def create_commit(
        self, *, repo_id, operations, commit_message, repo_type, parent_commit
    ):
        assert repo_type == "dataset"
        for operation in operations:
            content = operation.path_or_fileobj
            self.files[(repo_id, operation.path_in_repo)] = (
                content if isinstance(content, bytes) else Path(content).read_bytes()
            )
        self.commits.append(
            {
                "repo_id": repo_id,
                "paths": sorted(op.path_in_repo for op in operations),
            }
        )
        self.sha = hashlib.sha256(f"{commit_message}{len(self.commits)}".encode())
        self.sha = self.sha.hexdigest()[:40]
        for operation in operations:
            self.commit_of[(repo_id, operation.path_in_repo)] = self.sha
        return SimpleNamespace(oid=self.sha)

    def get_paths_info(self, *, repo_id, paths, expand, repo_type):
        assert expand and repo_type == "dataset"
        return [
            SimpleNamespace(
                path=path,
                last_commit=SimpleNamespace(oid=self.commit_of[(repo_id, path)]),
            )
            for path in paths
            if (repo_id, path) in self.commit_of
        ]

    def hf_hub_download(self, *, repo_id, filename, repo_type, **_options):
        if (repo_id, filename) not in self.files:
            raise _not_found(repo_id, filename)
        destination = self.cache / repo_id / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.files[(repo_id, filename)])
        return str(destination)


def _not_found(repo_id: str, filename: str) -> RemoteEntryNotFoundError:
    """The error huggingface_hub raises when the Hub answers 404 for a file."""
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    response = httpx.Response(404, request=httpx.Request("HEAD", url))
    return RemoteEntryNotFoundError(
        f"{filename} is not in {repo_id}", response=response
    )


class UnreachableHub:
    """A Hub that cannot be reached, read as ``hf_hub_download`` reads one.

    Without ``force_download`` it returns the copy an earlier download left
    in ``cache``, or raises ``LocalEntryNotFoundError`` when there is none;
    with it, it raises the ``ValueError`` huggingface_hub raises then.
    """

    def __init__(self, cache: Path):
        self.cache = cache

    def hf_hub_download(
        self, *, repo_id, filename, repo_type, force_download=False, **_options
    ):
        if force_download:
            raise ValueError("Force download failed due to the above error.")
        cached = self.cache / repo_id / filename
        if cached.is_file():
            return str(cached)
        raise LocalEntryNotFoundError(
            "An error happened while trying to locate the file on the Hub and we "
            "cannot find the requested files in the local cache."
        )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot(folder: Path) -> dict[str, bytes]:
    """Every file under ``folder``, by relative path, with its bytes."""
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _us_national_build_folder(folder: Path, root: Path) -> Path:
    """A US national build folder; its H5 and weights are in ``root``."""
    national = _as_us_national_build_folder_release(folder)
    for name in ("populace_us_2024.h5", "populace_us_2024_calibration.npz"):
        (root / name).rename(root / name.replace("populace_", "microcosm_"))
    return national


#: Each test's fake Hub, by the test's temporary folder.
_HUBS: dict[Path, MultiRepositoryHub] = {}


def _hub(tmp_path: Path) -> MultiRepositoryHub:
    """The test's one fake Hub: emitters commit to it, and staging reads it."""
    return _HUBS.setdefault(tmp_path, MultiRepositoryHub(tmp_path / "hub-cache"))


@pytest.fixture(autouse=True)
def _staging_reads_the_fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Staging reads ``staged/<run ID>/`` from the test's fake Hub, never the Hub."""
    monkeypatch.setattr(build_folder_staging, "_hub_api", lambda: _hub(tmp_path))
    yield
    _HUBS.pop(tmp_path, None)


def _emitter(tmp_path: Path, **options) -> tuple[FakeEmitterClient, MultiRepositoryHub]:
    hub = _hub(tmp_path)
    return FakeEmitterClient(hub_files=hub.files, hub_api=hub, **options), hub


@pytest.fixture
def unverified_us_national(
    release_dir: Path,  # noqa: F811
    artifact_root: Path,  # noqa: F811
) -> tuple[Path, Path]:
    """A US national build folder no verification has run on, and its artifact root."""
    return _us_national_build_folder(release_dir, artifact_root), artifact_root


@pytest.fixture
def us_national(unverified_us_national: tuple[Path, Path]) -> tuple[Path, Path]:
    """A verified US national build folder and the artifact root holding its H5."""
    folder, root = unverified_us_national
    verify_build_folder(folder, verified_at=VERIFIED_AT, artifact_root=root)
    return folder, root


def test_a_us_national_build_folder_is_one_bundle_in_the_us_staging_repository(
    us_national, tmp_path, capsys
):
    """Every file the release manifest lists goes over in one hand-over, with
    its release-manifest role, under ``staged/<build>/`` of the repository
    the release's registry entry names; the build manifest is the bundle's
    manifest and the two sidecars go over from the sidecar folder."""
    folder, root = us_national
    before = _snapshot(folder)
    emitter, hub = _emitter(tmp_path)

    delivery = build_folder_staging.stage_build_folder(
        folder, emitter=emitter, artifact_root=root
    )

    (request,) = emitter.bundle_requests
    destination = spec_for_release("microcosm-us-2024-national").staged_bundle_repo
    assert destination == US_STAGING_REPOSITORY
    assert request.repository == destination
    assert request.run_id == RUN_ID
    assert request.prefix == "staged"
    sidecars = tmp_path / "staged" / RUN_ID
    manifest = json.loads((folder / "release_manifest.json").read_text())
    declared = {
        entry["path"]: entry["role"] for entry in manifest["artifacts"].values()
    }
    handed_over = {
        item.name: (item.role, Path(item.local_path)) for item in request.files
    }
    assert handed_over == {
        **{
            name: (
                role,
                (root if name in (US_NATIONAL_DATASET, US_NATIONAL_WEIGHTS) else folder)
                / name,
            )
            for name, role in declared.items()
        },
        "release_manifest.json": ("release_manifest", folder / "release_manifest.json"),
        "build_manifest.json": ("build_manifest", folder / "build_manifest.json"),
        STAGED_MANIFEST_FILENAME: (
            "staged_manifest",
            sidecars / STAGED_MANIFEST_FILENAME,
        ),
        SHA256SUMS_FILENAME: ("checksums", sidecars / SHA256SUMS_FILENAME),
    }
    assert handed_over[US_NATIONAL_DATASET][0] == "dataset"
    # The emitter committed the bundle once, to the US staging repository.
    assert [commit["repo_id"] for commit in hub.commits] == [destination]
    assert hub.paths(destination) == sorted(
        f"staged/{RUN_ID}/{name}" for name in handed_over
    )
    assert delivery["status"] == "uploaded"
    assert delivery["repository"] == destination
    assert delivery["prefix"] == f"staged/{RUN_ID}"
    assert validate_staged_dataset_delivery(delivery) == delivery
    # The build folder is unchanged; the sidecars and the delivery record
    # are in the sidecar folder.
    assert _snapshot(folder) == before
    record = json.loads(
        (sidecars / build_folder_staging.DELIVERY_RECORD_FILENAME).read_text()
    )
    assert record == delivery
    assert emitter.closed is False


def test_the_bundles_sidecars_verify_every_file_it_hands_over(us_national, tmp_path):
    folder, root = us_national
    emitter, hub = _emitter(tmp_path)

    build_folder_staging.stage_build_folder(folder, emitter=emitter, artifact_root=root)

    sidecars = tmp_path / "staged" / RUN_ID
    (request,) = emitter.bundle_requests
    sums = dict(
        (name, sha)
        for sha, name in parse_sha256sums((sidecars / SHA256SUMS_FILENAME).read_text())
    )
    assert set(sums) == {item.name for item in request.files} - {SHA256SUMS_FILENAME}
    for item in request.files:
        if item.name != SHA256SUMS_FILENAME:
            assert sums[item.name] == _sha(Path(item.local_path).read_bytes())
    staged_manifest = json.loads((sidecars / STAGED_MANIFEST_FILENAME).read_text())
    assert staged_manifest["summary"]["release"] == "microcosm-us-2024-national"
    assert staged_manifest["summary"]["build"] == RELEASE_ID
    assert staged_manifest["manifest"]["sha256"] == _sha(
        (folder / "build_manifest.json").read_bytes()
    )
    assert str(folder) not in json.dumps(staged_manifest)


def test_the_bundle_goes_where_the_caller_names(us_national, tmp_path):
    """``repository``, ``run_id`` and ``sidecar_dir`` override the registry,
    the run ID that names the verification and ``<out>/staged/<run ID>/``."""
    folder, root = us_national
    emitter, hub = _emitter(tmp_path)
    sidecars = tmp_path / "elsewhere"

    delivery = build_folder_staging.stage_build_folder(
        folder,
        emitter=emitter,
        artifact_root=root,
        repository="policyengine/populace-us-other",
        run_id="us-national-check",
        sidecar_dir=sidecars,
    )

    (request,) = emitter.bundle_requests
    assert request.repository == "policyengine/populace-us-other"
    assert request.run_id == "us-national-check"
    assert hub.paths(US_STAGING_REPOSITORY) == []
    assert delivery["prefix"] == "staged/us-national-check"
    assert (sidecars / STAGED_MANIFEST_FILENAME).is_file()
    assert (sidecars / build_folder_staging.DELIVERY_RECORD_FILENAME).is_file()


@pytest.mark.parametrize("local_only", [False, True], ids=["to the Hub", "local only"])
def test_an_unverified_folder_is_refused(
    unverified_us_national, tmp_path, local_only, monkeypatch, capsys
):
    """A folder whose release manifest lists no verification report is not
    staged, nor are its sidecars written: the message names the command that
    verifies it."""
    folder, root = unverified_us_national
    before = _snapshot(folder)
    emitter, hub = _emitter(tmp_path)

    with pytest.raises(ValueError, match="microcosm-verify-release-build"):
        build_folder_staging.stage_build_folder(
            folder, emitter=emitter, artifact_root=root, local_only=local_only
        )

    assert emitter.bundle_requests == []
    assert hub.commits == []
    assert not (tmp_path / "staged").exists()
    assert _snapshot(folder) == before
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )
    exit_code = build_folder_staging.main([str(folder), "--artifact-root", str(root)])
    assert exit_code == 1
    assert "microcosm-verify-release-build" in capsys.readouterr().err


@pytest.mark.parametrize(
    "report",
    [{}, {"verified_at": "2026-12-24 10:11:12"}, {"verified_at": None}],
    ids=["no verified_at", "a time of another form", "a null verified_at"],
)
def test_a_report_without_its_verification_time_is_refused(
    us_national, tmp_path, report
):
    folder, root = us_national
    (folder / "verification_report.json").write_text(json.dumps(report))
    _rewrite_release_manifest(
        folder,
        lambda manifest: manifest["artifacts"]["verification_report"].update(
            sha256=_sha((folder / "verification_report.json").read_bytes())
        ),
    )
    emitter, _hub = _emitter(tmp_path)

    with pytest.raises(ValueError, match="verified_at"):
        build_folder_staging.stage_build_folder(
            folder, emitter=emitter, artifact_root=root
        )

    assert emitter.bundle_requests == []


def test_the_run_id_names_the_verification(us_national, tmp_path):
    """Without ``run_id`` the bundle's run ID is the build's name, ``-v`` and
    the report's ``verified_at`` as ``YYYYMMDDTHHMMSSZ``, so a build verified
    again is staged as a second bundle beside the first."""
    folder, root = us_national
    emitter, hub = _emitter(tmp_path)

    first = build_folder_staging.stage_build_folder(
        folder, emitter=emitter, artifact_root=root
    )
    verify_build_folder(folder, verified_at="2026-12-25T08:00:00Z", artifact_root=root)
    second = build_folder_staging.stage_build_folder(
        folder, emitter=emitter, artifact_root=root
    )

    assert [request.run_id for request in emitter.bundle_requests] == [
        f"{RELEASE_ID}-v20261224T101112Z",
        f"{RELEASE_ID}-v20261225T080000Z",
    ]
    assert (first["status"], second["status"]) == ("uploaded", "uploaded")
    assert second["prefix"] == f"staged/{RELEASE_ID}-v20261225T080000Z"
    assert (
        tmp_path
        / "staged"
        / f"{RELEASE_ID}-v20261225T080000Z"
        / STAGED_MANIFEST_FILENAME
    ).is_file()


def test_the_default_run_id_names_the_verification(
    us_national, tmp_path, monkeypatch, capsys
):
    """``default_staged_run_id`` is ``<build>-v<verified_at>``, read from the
    folder's listed verification report, and the command stages under it when
    no ``--run-id`` is given, as the UK driver will."""
    folder, root = us_national
    expected = f"{RELEASE_ID}-v20261224T101112Z"
    assert build_folder_staging.default_staged_run_id(folder) == expected
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )

    exit_code = build_folder_staging.main([str(folder), "--artifact-root", str(root)])

    assert exit_code == 0
    (emitter,) = emitters
    (request,) = emitter.bundle_requests
    assert request.run_id == build_folder_staging.default_staged_run_id(folder)
    assert json.loads(capsys.readouterr().out)["prefix"] == f"staged/{expected}"
    verify_build_folder(folder, verified_at="2026-12-25T08:00:00Z", artifact_root=root)
    assert (
        build_folder_staging.default_staged_run_id(folder)
        == f"{RELEASE_ID}-v20261225T080000Z"
    )


def test_the_report_and_check_results_are_in_the_bundle(us_national, tmp_path):
    """The verification report and the check results go over from the build
    folder with their roles, and the staged manifest lists their digests, as
    the collector reads the report's."""
    folder, root = us_national
    emitter, hub = _emitter(tmp_path)

    build_folder_staging.stage_build_folder(folder, emitter=emitter, artifact_root=root)

    (request,) = emitter.bundle_requests
    handed_over = {item.name: item for item in request.files}
    for name, role in (
        ("verification_report.json", "verification_report"),
        ("check_results.json", "check_results"),
    ):
        assert handed_over[name].role == role
        assert Path(handed_over[name].local_path) == folder / name
        assert handed_over[name].sha256 == _sha((folder / name).read_bytes())
    staged_manifest = json.loads(
        hub.files[
            (US_STAGING_REPOSITORY, f"staged/{RUN_ID}/{STAGED_MANIFEST_FILENAME}")
        ]
    )
    assert staged_manifest["files"]["verification_report.json"]["sha256"] == _sha(
        (folder / "verification_report.json").read_bytes()
    )
    assert staged_manifest["files"]["check_results.json"]["sha256"] == _sha(
        (folder / "check_results.json").read_bytes()
    )
    assert (
        hub.files[(US_STAGING_REPOSITORY, f"staged/{RUN_ID}/verification_report.json")]
        == (folder / "verification_report.json").read_bytes()
    )


@pytest.mark.parametrize(
    ("case", "error", "verdict"),
    [
        *(pytest.param(case, PASSING_ERROR, "passed", id=case) for case in RELEASES),
        pytest.param("us_national", FAILING_ERROR, "failed", id="a failed report"),
    ],
)
def test_a_folder_the_verification_command_wrote_is_staged(
    tmp_path, case, error, verdict
):
    """A build of each verified release, whatever its report's verdict, is
    staged as the verification command leaves its folder: under the run ID
    that names the verification, with the report and the check results the
    command wrote."""
    built = write_build_folder(tmp_path, case, error=error)
    outcome = verify_release_build(
        built.release_dir,
        artifact_root=built.artifact_root,
        part_results=list(built.part_files.values()),
        checkout=built.checkout.path,
        now=datetime.fromisoformat(VERIFIED_AT),
        hub_download=built.hub.download,
    )
    assert outcome.verdict == verdict
    emitter, hub = _emitter(tmp_path)

    delivery = build_folder_staging.stage_build_folder(
        built.release_dir, emitter=emitter, artifact_root=built.artifact_root
    )

    run_id = verified_run_id(outcome.report["build"])
    destination = spec_for_release(built.release).staged_bundle_repo
    assert delivery["status"] == "uploaded"
    (request,) = emitter.bundle_requests
    assert (request.repository, request.run_id) == (destination, run_id)
    for written in (outcome.report_path, outcome.check_results_path):
        staged = hub.files[(destination, f"staged/{run_id}/{written.name}")]
        assert staged == written.read_bytes()
    state = build_folder_staging.staged_report_state(built.release_dir, run_id=run_id)
    assert state == "same_report"


def test_a_bundle_staged_with_this_report_is_not_handed_over_again(
    us_national, tmp_path, monkeypatch, capsys
):
    """Staged again under the same run ID with the same report, the folder is
    not handed over when its delivery record covers the bundle, and the
    command exits 0 with that record. Without the record (another machine),
    it is handed over again, the emitter finds the bundle already staged, and
    the local staged manifest keeps the staged bundle's expiry."""
    folder, root = us_national
    assert build_folder_staging.staged_report_state(folder, run_id=RUN_ID) == "absent"
    emitter, hub = _emitter(tmp_path)
    first = build_folder_staging.stage_build_folder(
        folder, emitter=emitter, artifact_root=root
    )
    assert first["status"] == "uploaded"
    assert (
        build_folder_staging.staged_report_state(folder, run_id=RUN_ID) == "same_report"
    )
    commits = list(hub.commits)
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )

    exit_code = build_folder_staging.main([str(folder), "--artifact-root", str(root)])

    assert exit_code == 0
    (again,) = emitters
    assert again.bundle_requests == []
    assert json.loads(capsys.readouterr().out) == first
    assert hub.commits == commits

    sidecars = tmp_path / "staged" / RUN_ID
    remote = json.loads(
        hub.files[
            (US_STAGING_REPOSITORY, f"staged/{RUN_ID}/{STAGED_MANIFEST_FILENAME}")
        ]
    )
    (sidecars / build_folder_staging.DELIVERY_RECORD_FILENAME).unlink()
    (sidecars / STAGED_MANIFEST_FILENAME).unlink()
    elsewhere, _hub = _emitter(tmp_path)

    delivery = build_folder_staging.stage_build_folder(
        folder, emitter=elsewhere, artifact_root=root
    )

    assert len(elsewhere.bundle_requests) == 1
    assert delivery["status"] == "already_staged"
    assert hub.commits == commits
    local = json.loads((sidecars / STAGED_MANIFEST_FILENAME).read_text())
    assert local["expires_at"] == remote["expires_at"]


def test_a_bundle_staged_with_another_report_is_refused(
    us_national, tmp_path, monkeypatch, capsys
):
    """A build verified again and staged under the run ID that already holds
    it with the earlier report is refused before anything is handed over;
    the message names a command that stages the folder under the run ID that
    names the new verification, and that command stages it."""
    folder, root = us_national
    emitter, hub = _emitter(tmp_path)
    build_folder_staging.stage_build_folder(
        folder, emitter=emitter, artifact_root=root, run_id="route-a-run-7"
    )
    verify_build_folder(folder, verified_at="2026-12-25T08:00:00Z", artifact_root=root)
    assert (
        build_folder_staging.staged_report_state(folder, run_id="route-a-run-7")
        == "other_report"
    )
    commits = list(hub.commits)
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )

    exit_code = build_folder_staging.main(
        [str(folder), "--artifact-root", str(root), "--run-id", "route-a-run-7"]
    )

    assert exit_code == 1
    (again,) = emitters
    assert again.bundle_requests == []
    assert hub.commits == commits
    message = capsys.readouterr().err
    assert "staged/route-a-run-7/" in message
    assert "verified again" in message
    assert f"microcosm-stage-release-build {folder} --artifact-root {root}" in message
    named = re.search(r"--run-id (\S+)$", message.strip())
    assert named is not None
    assert named.group(1) == f"{RELEASE_ID}-v20261225T080000Z"

    delivery = build_folder_staging.stage_build_folder(
        folder, emitter=emitter, artifact_root=root, run_id=named.group(1)
    )

    assert delivery["status"] == "uploaded"


def test_a_build_verified_again_names_the_repository_it_was_staged_in(
    us_national, tmp_path, monkeypatch, capsys
):
    """Refused in a repository named with ``--repo-id``, the suggested command
    names that repository too, and stages the folder there."""
    folder, root = us_national
    repository = "policyengine/populace-us-staging-trial"
    emitter, hub = _emitter(tmp_path)
    build_folder_staging.stage_build_folder(
        folder,
        emitter=emitter,
        artifact_root=root,
        run_id="route-a-run-7",
        repository=repository,
    )
    verify_build_folder(folder, verified_at="2026-12-25T08:00:00Z", artifact_root=root)
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )

    exit_code = build_folder_staging.main(
        [
            str(folder),
            "--artifact-root",
            str(root),
            "--run-id",
            "route-a-run-7",
            "--repo-id",
            repository,
        ]
    )

    assert exit_code == 1
    message = capsys.readouterr().err
    assert f"staged/route-a-run-7/ in {repository}" in message
    suggested = re.search(r"microcosm-stage-release-build (.+)$", message.strip())
    assert suggested is not None
    arguments = suggested.group(1).split()
    assert arguments[arguments.index("--repo-id") + 1] == repository
    named = arguments[arguments.index("--run-id") + 1]
    assert named == f"{RELEASE_ID}-v20261225T080000Z"

    delivery = build_folder_staging.stage_build_folder(
        folder,
        emitter=emitter,
        artifact_root=root,
        run_id=named,
        repository=repository,
    )

    assert (delivery["status"], delivery["repository"]) == ("uploaded", repository)
    assert (repository, f"staged/{named}/{STAGED_MANIFEST_FILENAME}") in hub.files


@pytest.mark.parametrize("cached", [True, False], ids=["cached copy", "no copy"])
def test_a_staged_manifest_the_hub_cannot_confirm_is_warned_about_and_not_used(
    us_national, tmp_path, monkeypatch, capsys, cached
):
    """When the Hub cannot be reached, ``staged/<run ID>/`` reads as
    ``absent`` with a warning: never as a missing file without one, and
    never from a copy an earlier read left in the cache, which may name a
    bundle deleted since."""
    folder, root = us_national
    emitter, hub = _emitter(tmp_path)
    build_folder_staging.stage_build_folder(folder, emitter=emitter, artifact_root=root)
    assert (
        build_folder_staging.staged_report_state(folder, run_id=RUN_ID) == "same_report"
    )
    if not cached:
        for copy in hub.cache.rglob(STAGED_MANIFEST_FILENAME):
            copy.unlink()
    monkeypatch.setattr(
        build_folder_staging, "_hub_api", lambda: UnreachableHub(hub.cache)
    )
    capsys.readouterr()

    state = build_folder_staging.staged_report_state(folder, run_id=RUN_ID)

    assert state == "absent"
    assert (
        f"warning: could not read staged/{RUN_ID}/{STAGED_MANIFEST_FILENAME} in "
        f"{US_STAGING_REPOSITORY}"
    ) in capsys.readouterr().err


class OnceUnreachableHub:
    """A Hub whose first download fails as an unreachable Hub's does."""

    def __init__(self, hub: MultiRepositoryHub):
        self.hub = hub
        self.failed = False

    def hf_hub_download(self, **options):
        if not self.failed:
            self.failed = True
            raise ValueError("Force download failed due to the above error.")
        return self.hub.hf_hub_download(**options)


def test_a_staged_manifest_read_that_fails_once_is_read_again(
    us_national, tmp_path, monkeypatch, capsys
):
    """One failed read of ``staged/<run ID>/`` (a timeout, a 5xx) is tried
    again before it reads as ``absent``, as huggingface_hub retries a cached
    read once."""
    folder, root = us_national
    emitter, hub = _emitter(tmp_path)
    build_folder_staging.stage_build_folder(folder, emitter=emitter, artifact_root=root)
    flaky = OnceUnreachableHub(hub)
    monkeypatch.setattr(build_folder_staging, "_hub_api", lambda: flaky)
    capsys.readouterr()

    state = build_folder_staging.staged_report_state(folder, run_id=RUN_ID)

    assert (state, flaky.failed) == ("same_report", True)
    assert "warning" not in capsys.readouterr().err


def _us_local_build_folder(tmp_path: Path) -> tuple[Path, Path]:
    pytest.importorskip("tables")
    from test_support.microcosm_data.local_annual import local_build_folder

    out = tmp_path / "out"
    out.mkdir()
    folder = local_build_folder(out)
    verify_build_folder(folder, verified_at=VERIFIED_AT, artifact_root=out)
    return folder, out


def test_a_us_local_area_build_folder_stages_its_h5_from_the_artifact_root(
    tmp_path,
):
    """The local-area builder writes its H5 beside the folder; the folder's
    own checksum ledger is replaced by the bundle's."""
    from test_support.microcosm_data.local_annual import LOCAL_BUILD

    folder, out = _us_local_build_folder(tmp_path)
    before = _snapshot(folder)
    emitter, hub = _emitter(tmp_path)

    delivery = build_folder_staging.stage_build_folder(
        folder,
        emitter=emitter,
        artifact_root=out,
        repository=US_STAGING_REPOSITORY,
    )

    (request,) = emitter.bundle_requests
    paths = {item.name: Path(item.local_path) for item in request.files}
    assert paths["microcosm_us_2024_acs_local.h5"] == (
        out / "microcosm_us_2024_acs_local.h5"
    )
    assert paths[SHA256SUMS_FILENAME] == (
        out / "staged" / verified_run_id(LOCAL_BUILD) / SHA256SUMS_FILENAME
    )
    assert [item.role for item in request.files].count("checksums") == 1
    assert delivery["status"] == "uploaded"
    assert hub.paths(US_STAGING_REPOSITORY)
    assert _snapshot(folder) == before


def test_a_us_local_area_build_folder_stages_in_the_us_staging_repository(tmp_path):
    """The local-area release's registry entry names the US staging
    repository too. This waits for the registry entry of 1.2 · 1."""
    folder, out = _us_local_build_folder(tmp_path)
    emitter, _hub = _emitter(tmp_path)

    build_folder_staging.stage_build_folder(folder, emitter=emitter, artifact_root=out)

    (request,) = emitter.bundle_requests
    assert spec_for_release(US_LOCAL_RELEASE_ID).staged_bundle_repo == (
        US_STAGING_REPOSITORY
    )
    assert request.repository == US_STAGING_REPOSITORY


def test_local_only_writes_the_sidecars_and_starts_no_hand_over(us_national, tmp_path):
    folder, root = us_national
    before = _snapshot(folder)

    delivery = build_folder_staging.stage_build_folder(
        folder, emitter=None, artifact_root=root, local_only=True
    )

    sidecars = tmp_path / "staged" / RUN_ID
    assert delivery["mode"] == "local_only"
    assert delivery["repository"] is None
    assert (sidecars / SHA256SUMS_FILENAME).is_file()
    assert (sidecars / STAGED_MANIFEST_FILENAME).is_file()
    assert (
        json.loads(
            (sidecars / build_folder_staging.DELIVERY_RECORD_FILENAME).read_text()
        )
        == delivery
    )
    assert _snapshot(folder) == before


def test_an_offline_hub_keeps_the_bundle_local_with_a_warning(
    us_national, tmp_path, monkeypatch, capsys
):
    folder, root = us_national
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    emitter, _hub = _emitter(tmp_path)

    delivery = build_folder_staging.stage_build_folder(
        folder, emitter=emitter, artifact_root=root
    )

    assert delivery["mode"] == "local_only"
    assert emitter.bundle_requests == []
    assert "HF_HUB_OFFLINE" in capsys.readouterr().err


def _rewrite_release_manifest(folder: Path, change) -> None:
    path = folder / "release_manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("sidecars inside the folder", "inside it"),
        ("sidecars in the build folder", "inside it"),
        ("sidecars in the artifact root", "is the artifact root"),
        ("a changed file", "release_manifest.json records"),
        ("a sidecar role", "the bundle's own sidecar files take"),
        ("a role the emitter refuses", "a role the emitter refuses"),
        ("an unsafe run ID", "run_id"),
        ("a build ID the collector refuses", "is not one the collector accepts"),
        ("a destination the emitter cannot write", "read-only"),
    ],
)
def test_a_problem_found_before_the_hand_over_is_raised_and_nothing_is_handed_over(
    us_national, tmp_path, problem, message
):
    folder, root = us_national
    options: dict = {"artifact_root": root}
    emitter_options: dict = {}
    if problem == "sidecars inside the folder":
        options["sidecar_dir"] = folder / "staged"
    elif problem == "sidecars in the build folder":
        options["sidecar_dir"] = folder
    elif problem == "sidecars in the artifact root":
        options["sidecar_dir"] = root
    elif problem == "a changed file":
        (root / US_NATIONAL_DATASET).write_bytes(b"other bytes")
    elif problem == "a sidecar role":
        _rewrite_release_manifest(
            folder,
            lambda manifest: manifest["artifacts"]["calibration_diagnostics"].update(
                role="staged_manifest"
            ),
        )
    elif problem == "a role the emitter refuses":
        _rewrite_release_manifest(
            folder,
            lambda manifest: manifest["artifacts"]["calibration_diagnostics"].update(
                role="Calibration Diagnostics"
            ),
        )
    elif problem == "an unsafe run ID":
        options["run_id"] = "../outside"
    elif problem == "a build ID the collector refuses":
        # The run ID is named, since the build ID is not a usable one.
        options["run_id"] = "us-national-check"
        _rewrite_release_manifest(
            folder, lambda manifest: manifest.update(build="not a build id")
        )
    elif problem == "a destination the emitter cannot write":
        emitter_options["write_access"] = {
            "status": "checked",
            "credential": "present",
            "reachable": True,
            "can_write": False,
            "error_type": None,
        }
    before = _snapshot(folder)
    emitter, hub = _emitter(tmp_path, **emitter_options)

    with pytest.raises(ValueError, match=message):
        build_folder_staging.stage_build_folder(folder, emitter=emitter, **options)

    assert emitter.bundle_requests == []
    assert hub.commits == []
    assert _snapshot(folder) == before


def _nested_artifact(manifest: dict, folder: Path) -> None:
    """Declare an artifact in a subfolder of the build folder."""
    nested = folder / "nested" / "extra.json"
    nested.parent.mkdir()
    nested.write_text("{}")
    manifest["artifacts"]["extra"] = {
        "role": "diagnostics",
        "path": "nested/extra.json",
        "repo_id": "policyengine/populace-us",
        "sha256": _sha(nested.read_bytes()),
    }


def _backslash_artifact(manifest: dict, folder: Path) -> None:
    """Declare an artifact whose name holds a backslash."""
    odd = folder / "odd\\name.json"
    odd.write_text("{}")
    manifest["artifacts"]["odd"] = {
        "role": "diagnostics",
        "path": odd.name,
        "repo_id": "policyengine/populace-us",
        "sha256": _sha(odd.read_bytes()),
    }


def _named_artifact(manifest: dict, folder: Path, name: str) -> None:
    """Declare an artifact by a name ``sha256sums.txt`` cannot hold."""
    odd = folder / name
    odd.write_text("{}")
    manifest["artifacts"]["odd"] = {
        "role": "diagnostics",
        "path": name,
        "repo_id": "policyengine/populace-us",
        "sha256": _sha(odd.read_bytes()),
    }


@pytest.mark.parametrize(
    "malform",
    [
        _nested_artifact,
        _backslash_artifact,
        lambda manifest, _folder: manifest["artifacts"]["calibration_diagnostics"].pop(
            "role"
        ),
        lambda manifest, _folder: manifest["artifacts"]["calibration_diagnostics"].pop(
            "sha256"
        ),
        lambda manifest, _folder: manifest["artifacts"].update(extra="not an object"),
        lambda manifest, _folder: manifest.update(artifacts=["not", "a", "mapping"]),
        lambda manifest, folder: _named_artifact(manifest, folder, " notes.json"),
        lambda manifest, folder: _named_artifact(manifest, folder, "two\nlines.json"),
    ],
    ids=[
        "a file in a subfolder",
        "a backslash in a name",
        "no role",
        "no sha256",
        "an entry that is not an object",
        "artifacts that are not a mapping",
        "a name starting with a space",
        "a name with a line break",
    ],
)
def test_a_release_manifest_the_emitter_would_refuse_is_raised_before_any_write(
    us_national, tmp_path, malform
):
    """Staging runs no release contract, so the bundle checks each declared
    artifact's shape and name itself: a problem is a ``ValueError`` before
    the sidecar folder is created, never a ``KeyError``, a refused hand-over
    or a ``sha256sums.txt`` that does not verify."""
    folder, root = us_national
    _rewrite_release_manifest(folder, lambda manifest: malform(manifest, folder))
    sidecars = tmp_path / "sidecars"
    emitter, hub = _emitter(tmp_path)

    for local_only in (False, True):
        with pytest.raises(ValueError):
            build_folder_staging.stage_build_folder(
                folder,
                emitter=emitter,
                artifact_root=root,
                sidecar_dir=sidecars,
                local_only=local_only,
            )

    assert not sidecars.exists()
    assert emitter.bundle_requests == []
    assert hub.commits == []


def _other_build_folder(parent: Path) -> Path:
    """A second build folder in ``parent``, with its own checksum list."""
    other = parent / "microcosm-us-2024-local"
    other.mkdir(parents=True)
    (other / "release_manifest.json").write_text("{}")
    (other / "sha256sums.txt").write_text("unchanged\n")
    return other


@pytest.mark.parametrize(
    "sidecar_folder",
    [
        "another build folder",
        "a folder inside another build folder",
        "another build folder outside releases",
        "a new folder under releases",
        "a folder inside a new folder under releases",
    ],
)
def test_the_sidecar_folder_is_never_a_build_folder(
    us_national, tmp_path, sidecar_folder
):
    """Sidecars written into or below another build folder would change it
    (overwriting its checksum list, say), and a new folder under
    ``releases/`` would be read as a release."""
    folder, root = us_national
    other = None
    if sidecar_folder == "another build folder":
        other = _other_build_folder(folder.parent)
        sidecars = other
    elif sidecar_folder == "a folder inside another build folder":
        other = _other_build_folder(folder.parent)
        sidecars = other / "staged"
    elif sidecar_folder == "another build folder outside releases":
        other = _other_build_folder(tmp_path / "elsewhere")
        sidecars = other
    elif sidecar_folder == "a new folder under releases":
        sidecars = folder.parent / "staged-sidecars"
    else:
        sidecars = folder.parent / "scratch" / "sidecars"
    before = None if other is None else _snapshot(other)
    emitter, _hub = _emitter(tmp_path)

    with pytest.raises(StagedDatasetError, match="build folder"):
        build_folder_staging.stage_build_folder(
            folder, emitter=emitter, artifact_root=root, sidecar_dir=sidecars
        )

    assert emitter.bundle_requests == []
    if other is None:
        assert sorted(path.name for path in folder.parent.iterdir()) == [folder.name]
    else:
        assert _snapshot(other) == before


@pytest.mark.parametrize(
    "layout",
    [
        "a stray release manifest above the output folder",
        "a named sidecar folder below a stray release manifest",
        "a fetched bundle in the default sidecar folder",
    ],
)
def test_a_folder_that_only_holds_a_release_manifest_is_not_a_build_folder(
    us_national, tmp_path, layout
):
    """A build folder is named after its release (or sits directly under
    ``releases/``). A donor's ``release_manifest.json`` beside a run folder,
    or a bundle fetched into ``<out>/staged/<run ID>/``, leaves the sidecar
    folder usable."""
    folder, root = us_national
    # The output folder is tmp_path: the build folder is tmp_path/releases/<release>.
    sidecars = None
    if layout == "a stray release manifest above the output folder":
        (tmp_path / "release_manifest.json").write_text("{}")
        expected = tmp_path / "staged" / RUN_ID
    elif layout == "a named sidecar folder below a stray release manifest":
        donor = tmp_path / "donor"
        donor.mkdir()
        (donor / "release_manifest.json").write_text("{}")
        sidecars = donor / "checks" / "sidecars"
        expected = sidecars
    else:
        expected = tmp_path / "staged" / RUN_ID
        expected.mkdir(parents=True)
        for name in ("release_manifest.json", "build_manifest.json"):
            (expected / name).write_bytes((folder / name).read_bytes())
    before = _snapshot(folder)

    delivery = build_folder_staging.stage_build_folder(
        folder,
        emitter=None,
        artifact_root=root,
        sidecar_dir=sidecars,
        local_only=True,
    )

    assert delivery["mode"] == "local_only"
    assert (expected / STAGED_MANIFEST_FILENAME).is_file()
    assert (expected / build_folder_staging.DELIVERY_RECORD_FILENAME).is_file()
    assert _snapshot(folder) == before


def test_a_refused_sidecar_folder_names_the_build_folder_it_is_in(
    us_national, tmp_path
):
    folder, root = us_national
    other = _other_build_folder(tmp_path / "elsewhere")

    with pytest.raises(StagedDatasetError, match=re.escape(f"build folder {other}")):
        build_folder_staging.stage_build_folder(
            folder,
            emitter=None,
            artifact_root=root,
            sidecar_dir=other / "staged" / "sidecars",
            local_only=True,
        )


def test_a_missing_file_is_raised_before_the_hand_over(us_national, tmp_path):
    folder, root = us_national
    (root / US_NATIONAL_DATASET).unlink()
    emitter, _hub = _emitter(tmp_path)

    with pytest.raises(FileNotFoundError, match=US_NATIONAL_DATASET):
        build_folder_staging.stage_build_folder(
            folder, emitter=emitter, artifact_root=root
        )

    assert emitter.bundle_requests == []


def test_a_release_with_no_registry_entry_is_refused_without_a_repository(
    us_national, tmp_path, monkeypatch
):
    """A release the registry does not name has no destination of its own:
    without ``repository`` nothing is handed over."""
    folder, root = us_national
    from microcosm.data import registry

    monkeypatch.setattr(
        registry,
        "REGISTRY",
        {
            key: spec
            for key, spec in registry.REGISTRY.items()
            if spec.release != "microcosm-us-2024-national"
        },
    )
    emitter, hub = _emitter(tmp_path)

    with pytest.raises(ValueError, match="no entry for release.*--repo-id"):
        build_folder_staging.stage_build_folder(
            folder, emitter=emitter, artifact_root=root
        )

    assert emitter.bundle_requests == []
    assert hub.commits == []


def test_an_empty_repository_is_refused(us_national, tmp_path):
    folder, root = us_national
    emitter, _hub = _emitter(tmp_path)

    with pytest.raises(ValueError, match="repository"):
        build_folder_staging.stage_build_folder(
            folder, emitter=emitter, artifact_root=root, repository=" "
        )

    assert emitter.bundle_requests == []


def test_a_folder_that_is_not_a_build_folder_release_is_refused(tmp_path):
    folder = tmp_path / "releases" / "populace-us-2024-not-a-release"
    folder.mkdir(parents=True)

    with pytest.raises(ValueError):
        build_folder_staging.stage_build_folder(folder, emitter=None, local_only=True)


def test_from_build_folder_refuses_an_unsafe_run_id_before_reading_anything(
    tmp_path,
):
    from microcosm.build.staging_dataset import StagedDatasetBundle

    with pytest.raises(StagedDatasetError, match="run_id"):
        StagedDatasetBundle.from_build_folder(
            tmp_path / "missing", run_id="", sidecar_dir=tmp_path / "sidecars"
        )


def _start(emitters: list[FakeEmitterClient], tmp_path: Path, **options):
    def start():
        emitter, _hub = _emitter(tmp_path, **options)
        emitters.append(emitter)
        return emitter

    return start


def test_the_command_stages_the_folder_and_prints_the_delivery_record(
    us_national, tmp_path, monkeypatch, capsys
):
    folder, root = us_national
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )

    exit_code = build_folder_staging.main(
        [str(folder), "--artifact-root", str(root), "--wait-seconds", "60"]
    )

    assert exit_code == 0
    (emitter,) = emitters
    assert emitter.closed
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "uploaded"
    assert printed["repository"] == US_STAGING_REPOSITORY


def test_the_command_refuses_an_offline_hub_before_starting_an_emitter(
    us_national, tmp_path, monkeypatch, capsys
):
    folder, root = us_national
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    exit_code = build_folder_staging.main([str(folder), "--artifact-root", str(root)])

    assert exit_code == 1
    assert emitters == []
    assert "--local-only" in capsys.readouterr().err


def test_the_command_keeps_a_local_only_bundle_without_an_emitter(
    us_national, tmp_path, monkeypatch, capsys
):
    folder, root = us_national
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )

    exit_code = build_folder_staging.main(
        [str(folder), "--artifact-root", str(root), "--local-only"]
    )

    assert exit_code == 0
    assert emitters == []
    assert json.loads(capsys.readouterr().out)["mode"] == "local_only"


def test_the_command_reports_a_problem_and_closes_its_emitter(
    us_national, tmp_path, monkeypatch, capsys
):
    folder, root = us_national
    (root / US_NATIONAL_DATASET).write_bytes(b"other bytes")
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging, "_start_bundle_emitter", _start(emitters, tmp_path)
    )

    exit_code = build_folder_staging.main([str(folder), "--artifact-root", str(root)])

    assert exit_code == 1
    (emitter,) = emitters
    assert emitter.closed
    assert emitter.bundle_requests == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")


def test_the_command_reports_a_file_system_problem_without_a_traceback(
    us_national, tmp_path, monkeypatch, capsys
):
    """A sidecar folder that cannot be created (here an existing file) is an
    ``error:`` line and exit code 1, as every other problem is."""
    folder, root = us_national
    blocked = tmp_path / "a-file"
    blocked.write_text("not a folder")
    before = _snapshot(folder)

    exit_code = build_folder_staging.main(
        [
            str(folder),
            "--artifact-root",
            str(root),
            "--sidecar-dir",
            str(blocked),
            "--local-only",
        ]
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert blocked.read_text() == "not a folder"
    assert _snapshot(folder) == before


def test_the_command_exits_1_when_the_bundle_has_not_landed(
    us_national, tmp_path, monkeypatch, capsys
):
    """An emitter that takes the hand-over and stops leaves it pending; the
    command records that and exits 1."""
    folder, root = us_national
    emitters: list[FakeEmitterClient] = []
    monkeypatch.setattr(
        build_folder_staging,
        "_start_bundle_emitter",
        _start(emitters, tmp_path, deliver=False, answer_receipts=False),
    )

    exit_code = build_folder_staging.main(
        [str(folder), "--artifact-root", str(root), "--wait-seconds", "0"]
    )

    assert exit_code == 1
    (emitter,) = emitters
    assert emitter.closed
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] not in ("uploaded", "already_staged")


def test_the_command_is_installed():
    from importlib.metadata import entry_points

    (entry,) = [
        entry
        for entry in entry_points(group="console_scripts")
        if entry.name == "microcosm-stage-release-build"
    ]
    assert entry.value == "microcosm.build.build_folder_staging:main"


# ---------------------------------------------------------------------------
# Each release's staging repository (tracker task 3.1 · 10)
# ---------------------------------------------------------------------------


def _as_the_receipt_donor(folder: Path) -> Path:
    """The verified build folder, copied as a build of the receipt-qualified
    donor release, which has no registry entry."""
    from microcosm.data.build_folder_manifests import refresh_checksum_ledger
    from microcosm.data.contract import US_RECEIPT_DONOR_RELEASE_ID

    donor = folder.parent / US_RECEIPT_DONOR_RELEASE_ID
    shutil.copytree(folder, donor)
    manifest_path = donor / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["release"] = US_RECEIPT_DONOR_RELEASE_ID
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_checksum_ledger(donor, {manifest_path.name})
    return donor


def test_the_receipt_donor_goes_to_the_us_staging_repository(us_national, tmp_path):
    """The receipt donor has no registry entry; its bundles go to the US
    staging repository, as the national release's do."""
    from microcosm.data.contract import US_RECEIPT_DONOR_RELEASE_ID
    from microcosm.data.registry import spec_for_release as registry_entry

    with pytest.raises(ValueError, match="no entry"):
        registry_entry(US_RECEIPT_DONOR_RELEASE_ID)
    assert (
        build_folder_staging.staging_repository(US_RECEIPT_DONOR_RELEASE_ID)
        == US_STAGING_REPOSITORY
    )
    folder, root = us_national
    donor = _as_the_receipt_donor(folder)
    emitter, hub = _emitter(tmp_path)

    delivery = build_folder_staging.stage_build_folder(
        donor, emitter=emitter, artifact_root=root
    )

    assert delivery["repository"] == US_STAGING_REPOSITORY
    assert [commit["repo_id"] for commit in hub.commits] == [US_STAGING_REPOSITORY]
    assert (
        build_folder_staging.staged_report_state(donor, run_id=RUN_ID) == "same_report"
    )


def test_be_bundles_go_to_the_be_staging_repository():
    """A BE release has no registry entry either: its staging repository is
    the one BE's release contract names."""
    from microcosm.build.country_spec import load_country_spec
    from microcosm.data.contract import BE_RELEASES

    contract = load_country_spec("be").release_contract
    assert contract is not None
    for release in sorted(BE_RELEASES):
        assert build_folder_staging.staging_repository(release) == (
            contract.staging_repo
        )


def test_a_registered_release_goes_to_its_registry_entrys_staging_repository():
    for release in sorted(RELEASES.values()):
        assert build_folder_staging.staging_repository(release) == (
            spec_for_release(release).staged_bundle_repo
        )


def test_any_other_release_names_the_repository_option():
    with pytest.raises(ValueError, match="--repo-id"):
        build_folder_staging.staging_repository("microcosm-us-2024-evidence-nowhere")
