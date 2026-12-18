"""The baseline an upload or a promotion runs, and the checks after it lands
(tracker 7b · 7).

Before ``microcosm-publish-release-build`` hands an upload or a promotion to
the emitter, it runs a baseline on a sample of the build's households in a
throwaway environment with the build's own versions, and refuses a result
with an error, a missing value or a zero or negative total; a promotion
downloads the build from the Hub first and checks its SHA-256 values. Once
the change lands, an upload compares the SHA-256 values the Hub reports with
the manifest, and a promotion checks that the loader (for a release the
dataset registry names) or ``releases.json`` (for any other) gives the
promoted build. A failed check exits 1, says what to do and undoes nothing.

The subprocess, the Hub and the emitter are all replaced here: these tests
start no ``uv`` environment, never reach the Hub and start no emitter.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from microcosm_emitter_interface import PromoteBuild, PublishRelease

from microcosm.build import release_publication, release_simulation
from microcosm.data.build_folder_manifests import git_blob_sha1
from microcosm.data.compatibility_recertification import (
    RECERTIFICATION_RELEASE_TYPE,
)
from microcosm.data.release import BuildFolderFile, BuildFolderRelease
from microcosm.data.releases_record import parse_releases_record
from test_support.microcosm_build.emitter import FakeEmitterClient

#: These tests run the real simulation and checks, with their own fakes,
#: instead of the passing fakes the shard's conftest installs.
pytestmark = pytest.mark.publication_checks

REPOSITORY = "policyengine/populace-us"
#: A US release the dataset registry names, so promotion checks it by loading.
REGISTRY_RELEASE = "microcosm-us-2024-national"
#: A US release the registry does not name, so promotion reads releases.json.
OTHER_RELEASE = "microcosm-us-2024-evidence"
#: The US local-area release, which the registry names, so promotion loads it.
US_LOCAL_RELEASE = "microcosm-us-2024-local"
BE_RELEASE = "microcosm-be-2025-national"
BUILD = "populace-us-2024-20261208T000000Z"
PREVIOUS_BUILD = "populace-us-2024-20261101T000000Z"
DATASET = "microcosm_us_2024.h5"
DATASET_BYTES = b"the build's H5"
COMMIT = "c0ffee" + "0" * 34


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _release_manifest(release: str, **fields) -> dict:
    return {
        "release": release,
        "build": BUILD,
        "built_with_model_package": {"name": "policyengine-us", "version": "2.145.3"},
        "built_with_core_package": {
            "name": "policyengine-core",
            "version": "3.36.1",
        },
        "artifacts": {
            "dataset": {
                "path": DATASET,
                "kind": "microdata",
                "role": "dataset",
                "sha256": _sha256(DATASET_BYTES),
                "repo_id": REPOSITORY,
            }
        },
        **fields,
    }


BUILD_MANIFEST = {
    "runtime": {
        "python": "3.14.2",
        "policyengine-us": "2.145.3",
        "policyengine-core": "3.36.1",
    }
}


def _release_dir(tmp_path: Path, release: str = REGISTRY_RELEASE, **fields) -> Path:
    release_dir = tmp_path / release
    release_dir.mkdir()
    (release_dir / "release_manifest.json").write_text(
        json.dumps(_release_manifest(release, **fields))
    )
    (release_dir / "build_manifest.json").write_text(json.dumps(BUILD_MANIFEST))
    (release_dir / DATASET).write_bytes(DATASET_BYTES)
    return release_dir


def _prepared(release_dir: Path) -> BuildFolderRelease:
    files = tuple(
        BuildFolderFile(
            name,
            role,
            release_dir / name,
            _sha256((release_dir / name).read_bytes()),
            (release_dir / name).stat().st_size,
        )
        for name, role in (
            ("release_manifest.json", "release_manifest"),
            ("build_manifest.json", "build_manifest"),
            (DATASET, "dataset"),
        )
    )
    return BuildFolderRelease(
        release_dir=release_dir,
        repository=REPOSITORY,
        release=release_dir.name,
        build=BUILD,
        release_role="national",
        files=files,
        calibration_diagnostics_available=True,
        contract_warnings=(),
    )


class FakeHub:
    """The dataset repository: its build folders, ``releases.json`` and the
    hashes ``get_paths_info`` reports. ``releases.json`` names
    ``current_after`` as current once ``client`` has been handed a change."""

    def __init__(self, tmp_path: Path, client: FakeEmitterClient | None = None):
        self.root = tmp_path / "hub"
        self.files: dict[str, bytes] = {}
        self.downloads: list[str] = []
        self.client = client
        self.current_before = PREVIOUS_BUILD
        self.current_after = BUILD
        self.listed = [PREVIOUS_BUILD, BUILD]
        self.paths_info_calls: list[dict] = []

    def add_build(self, release: str, *, dataset: bytes = DATASET_BYTES, **fields):
        folder = f"releases/{release}/{BUILD}"
        self.files[f"{folder}/release_manifest.json"] = json.dumps(
            _release_manifest(release, **fields)
        ).encode()
        self.files[f"{folder}/build_manifest.json"] = json.dumps(
            BUILD_MANIFEST
        ).encode()
        self.files[f"{folder}/{DATASET}"] = dataset

    def download(self, repository: str, release: str, build: str, name: str) -> Path:
        path_in_repo = f"releases/{release}/{build}/{name}"
        self.downloads.append(path_in_repo)
        local = self.root / path_in_repo
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(self.files[path_in_repo])
        return local

    def releases_record(self, repository: str):
        handed_over = self.client is not None and self.client.release_requests
        current = self.current_after if handed_over else self.current_before
        release = self.release
        return parse_releases_record(
            json.dumps(
                {
                    "schema_version": 1,
                    "default": release,
                    "releases": {
                        release: {
                            "role": "national",
                            "current": current,
                            "builds": {
                                build: {
                                    "published_at": "2026-12-01T00:00:00+00:00",
                                    "withdrawn": False,
                                }
                                for build in self.listed
                            },
                        }
                    },
                }
            ).encode()
        )

    def get_paths_info(self, *, repo_id, paths, revision, repo_type):
        self.paths_info_calls.append({"paths": list(paths), "revision": revision})
        infos = []
        for path in paths:
            content = self.files.get(path)
            if content is None:
                continue
            if path.endswith(".h5"):
                infos.append(
                    SimpleNamespace(
                        path=path, lfs=SimpleNamespace(sha256=_sha256(content))
                    )
                )
            else:
                infos.append(
                    SimpleNamespace(path=path, lfs=None, blob_id=git_blob_sha1(content))
                )
        return infos

    def install(self, monkeypatch, release: str) -> FakeHub:
        self.release = release
        monkeypatch.setattr(release_publication, "_download_build_file", self.download)
        monkeypatch.setattr(
            release_publication, "_releases_record", self.releases_record
        )
        monkeypatch.setattr(release_publication, "_hub_api", lambda: self)
        monkeypatch.setattr(release_publication, "_repository_files", lambda _repo: [])
        return self


class FakeEnvironment:
    """The throwaway ``uv`` environment: what each run was asked, and the
    totals and loaded build it reports."""

    def __init__(self, *, total: float = 1.0e9, loaded: str = BUILD):
        self.calls: list[list[str]] = []
        self.total = total
        self.loaded = loaded
        self.client: FakeEmitterClient | None = None
        self.handed_over_before: list[int] = []

    def run(self, argv, *, timeout):
        self.calls.append(list(argv))
        if self.client is not None:
            self.handed_over_before.append(len(self.client.release_requests))
        output = Path(argv[argv.index("--output") + 1])
        arguments = argv[argv.index(str(release_simulation.SCRIPT)) + 1 :]
        if arguments[0] == "load":
            result = {"release": REGISTRY_RELEASE, "build": self.loaded, "error": None}
        else:
            outputs = arguments[arguments.index("--outputs") + 1].split(",")
            result = {
                "dataset": arguments[arguments.index("--dataset") + 1],
                "year": 2024,
                "households": {"in_file": 345_942, "sampled": 2_000},
                "weight_scale": 172.97,
                "versions": {
                    "policyengine-us": "2.145.3",
                    "policyengine-core": "3.36.1",
                },
                "outputs": {
                    variable: {"total": self.total, "missing": 0, "error": None}
                    for variable in outputs
                },
                "error": None,
            }
        output.write_text(json.dumps(result))
        return release_simulation.CommandResult(exit_code=0, stderr="")

    def datasets(self) -> list[str]:
        return [
            argv[argv.index("--dataset") + 1]
            for argv in self.calls
            if "--dataset" in argv
        ]

    def loads(self) -> list[list[str]]:
        return [
            argv
            for argv in self.calls
            if argv[argv.index(str(release_simulation.SCRIPT)) + 1] == "load"
        ]

    def install(self, monkeypatch, client=None) -> FakeEnvironment:
        self.client = client
        monkeypatch.setattr(release_simulation, "_run_in_environment", self.run)
        monkeypatch.setattr(release_simulation, "find_uv", lambda: "uv")
        return self


def _upload_setup(tmp_path, monkeypatch, *, release: str = REGISTRY_RELEASE):
    release_dir = _release_dir(tmp_path, release)
    prepared = _prepared(release_dir)
    monkeypatch.setattr(
        release_publication,
        "build_folder_identity",
        lambda _path: (REPOSITORY, release, BUILD),
    )
    monkeypatch.setattr(
        release_publication, "_refuse_pointer_files", lambda _repo: None
    )
    monkeypatch.setattr(
        release_publication,
        "prepare_build_folder_release",
        lambda _path, **_kwargs: prepared,
    )
    monkeypatch.setattr(
        release_publication, "publication_refusal", lambda *_args, **_kwargs: None
    )
    return release_dir, prepared


def _landing_client(current: str | None = PREVIOUS_BUILD) -> FakeEmitterClient:
    return FakeEmitterClient(release_receipts=[{"current": current, "commit": COMMIT}])


class _NoEmitter:
    """A client that fails the test when anything is handed over."""

    def __getattr__(self, name):
        raise AssertionError(f"the build was handed over ({name})")


def _hub_with_upload(tmp_path, monkeypatch, release_dir, client) -> FakeHub:
    """A Hub that holds exactly the files the upload handed over."""
    hub = FakeHub(tmp_path, client).install(monkeypatch, release_dir.name)
    for path in release_dir.iterdir():
        hub.files[f"releases/{release_dir.name}/{BUILD}/{path.name}"] = (
            path.read_bytes()
        )
    return hub


# --- Upload -----------------------------------------------------------------


def test_an_upload_simulates_its_dataset_before_handing_it_over(
    tmp_path, monkeypatch
) -> None:
    release_dir, _ = _upload_setup(tmp_path, monkeypatch)
    client = _landing_client()
    _hub_with_upload(tmp_path, monkeypatch, release_dir, client)
    environment = FakeEnvironment().install(monkeypatch, client)

    outcome = release_publication.publish_release_build(release_dir, client=client)

    assert environment.datasets() == [str(release_dir / DATASET)]
    assert environment.handed_over_before == [0]
    assert len(client.release_requests) == 1
    assert outcome.as_json()["simulation"]["status"] == "passed"


def test_an_upload_whose_simulation_is_refused_is_never_handed_over(
    tmp_path, monkeypatch, capsys
) -> None:
    release_dir, _ = _upload_setup(tmp_path, monkeypatch)
    FakeEnvironment(total=-1.0).install(monkeypatch)
    monkeypatch.setattr(release_publication, "_start_release_emitter", _NoEmitter)

    exit_code = release_publication.main([str(release_dir)])

    output = capsys.readouterr()
    assert exit_code == 1
    assert json.loads(output.out)["simulation"]["status"] == "refused"
    assert "zero or negative" in output.err


def test_the_publish_command_takes_no_option_that_skips_the_simulation(
    tmp_path, monkeypatch, capsys
) -> None:
    """The simulation runs before every upload a US or UK build makes."""
    release_dir, _ = _upload_setup(tmp_path, monkeypatch)
    client = _landing_client()
    _hub_with_upload(tmp_path, monkeypatch, release_dir, client)
    environment = FakeEnvironment().install(monkeypatch)
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: client)

    with pytest.raises(SystemExit) as parser_exit:
        release_publication.main(
            [str(release_dir), "--skip-simulation", "policyengine-us 2.145.3 is yanked"]
        )

    assert parser_exit.value.code == 2
    assert "--skip-simulation" in capsys.readouterr().err
    assert environment.calls == []
    assert client.release_requests == []


@pytest.mark.parametrize(
    "command",
    [
        release_publication.publish_release_build,
        release_publication.promote_release_build,
        release_publication.promote_build,
    ],
    ids=lambda command: command.__name__,
)
def test_no_python_caller_can_skip_the_simulation(command) -> None:
    assert "skip_simulation" not in inspect.signature(command).parameters


def test_the_preflight_simulates_the_build_and_reports_it(
    tmp_path, monkeypatch, capsys
) -> None:
    release_dir, _ = _upload_setup(tmp_path, monkeypatch)
    environment = FakeEnvironment().install(monkeypatch)
    monkeypatch.setattr(release_publication, "_start_release_emitter", _NoEmitter)

    exit_code = release_publication.main([str(release_dir), "--preflight-only"])

    output = capsys.readouterr()
    assert exit_code == 0
    assert environment.datasets() == [str(release_dir / DATASET)]
    assert json.loads(output.out)["simulation"]["status"] == "passed"
    assert "2,000 of 345,942 households" in output.err


def test_the_preflight_refuses_a_build_whose_simulation_is_refused(
    tmp_path, monkeypatch, capsys
) -> None:
    release_dir, _ = _upload_setup(tmp_path, monkeypatch)
    FakeEnvironment(total=0.0).install(monkeypatch)

    exit_code = release_publication.main([str(release_dir), "--preflight-only"])

    output = capsys.readouterr()
    assert exit_code == 1
    assert json.loads(output.out)["simulation"]["status"] == "refused"


def test_an_upload_compares_the_sha256_values_the_hub_reports_with_the_manifest(
    tmp_path, monkeypatch
) -> None:
    release_dir, prepared = _upload_setup(tmp_path, monkeypatch)
    client = _landing_client()
    hub = _hub_with_upload(tmp_path, monkeypatch, release_dir, client)
    FakeEnvironment().install(monkeypatch)

    outcome = release_publication.publish_release_build(release_dir, client=client)

    assert outcome.succeeded
    check = outcome.as_json()["check_after_hand_over"]
    assert check["check"] == "hub_sha256"
    assert check["passed"] is True
    [call] = hub.paths_info_calls
    assert call["revision"] == COMMIT
    assert sorted(call["paths"]) == sorted(
        f"releases/{REGISTRY_RELEASE}/{BUILD}/{item.name}" for item in prepared.files
    )


def test_an_upload_the_hub_holds_differently_exits_1_and_says_to_withdraw_it(
    tmp_path, monkeypatch, capsys
) -> None:
    release_dir, _ = _upload_setup(tmp_path, monkeypatch)
    client = _landing_client()
    hub = _hub_with_upload(tmp_path, monkeypatch, release_dir, client)
    hub.files[f"releases/{REGISTRY_RELEASE}/{BUILD}/{DATASET}"] = b"other bytes"
    FakeEnvironment().install(monkeypatch)
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: client)

    exit_code = release_publication.main([str(release_dir)])

    output = capsys.readouterr()
    assert exit_code == 1
    assert json.loads(output.out)["check_after_hand_over"]["passed"] is False
    assert DATASET in output.err
    assert "Nothing was undone" in output.err
    assert (
        f"microcosm-withdraw-release-build {REPOSITORY} {REGISTRY_RELEASE} {BUILD}"
        in output.err
    )
    assert [type(request) for request in client.release_requests] == [PublishRelease]


def test_a_current_upload_the_hub_holds_differently_says_to_promote_the_previous(
    tmp_path, monkeypatch
) -> None:
    release_dir, _ = _upload_setup(tmp_path, monkeypatch)
    client = _landing_client(current=BUILD)
    hub = _hub_with_upload(tmp_path, monkeypatch, release_dir, client)
    hub.files[f"releases/{REGISTRY_RELEASE}/{BUILD}/build_manifest.json"] = b"{}"
    FakeEnvironment().install(monkeypatch)

    outcome = release_publication.publish_release_build(
        release_dir, make_current=True, client=client
    )

    assert not outcome.succeeded
    assert "build_manifest.json" in outcome.explanation()
    assert (
        f"microcosm-promote-release-build {REPOSITORY} {REGISTRY_RELEASE} "
        f"{PREVIOUS_BUILD}" in outcome.explanation()
    )


def test_a_hash_check_that_could_not_run_says_to_repeat_it_not_to_withdraw(
    tmp_path, monkeypatch
) -> None:
    """A withdrawal cannot be undone, so a comparison that never ran must not
    advise one."""
    release_dir, _ = _upload_setup(tmp_path, monkeypatch)
    client = _landing_client()
    hub = _hub_with_upload(tmp_path, monkeypatch, release_dir, client)

    def unreachable(**_arguments):
        raise OSError("504 Gateway Timeout")

    monkeypatch.setattr(hub, "get_paths_info", unreachable)
    FakeEnvironment().install(monkeypatch)

    outcome = release_publication.publish_release_build(release_dir, client=client)

    assert not outcome.succeeded
    check = outcome.as_json()["check_after_hand_over"]
    assert check["passed"] is False
    assert check["compared"] is False
    assert "504 Gateway Timeout" in outcome.explanation()
    assert "microcosm-withdraw-release-build" not in outcome.explanation()
    assert "nothing is known to differ" in outcome.explanation()


class _CheckRanError(ValueError):
    """Raised by a check that must not run for the build under test."""


@pytest.mark.parametrize(
    "arguments",
    [(), ("--preflight-only",), ("--make-current",)],
    ids=["publish", "preflight", "make-current"],
)
def test_publication_refuses_compatibility_recertification(
    tmp_path, monkeypatch, capsys, arguments
) -> None:
    """Microcosm no longer publishes US compatibility recertifications:
    policyengine.py's compatibility check replaces them. The command and
    ``publish_release_build`` refuse one before any check runs, say what
    replaces it, and reach neither the Hub nor an emitter."""
    release_dir = _release_dir(tmp_path, release_type=RECERTIFICATION_RELEASE_TYPE)
    checks_run: list[str] = []

    def must_not_run(name):
        def check(*_args, **_kwargs):
            checks_run.append(name)
            raise _CheckRanError(f"{name} ran for a compatibility recertification")

        return check

    for name in (
        "build_folder_identity",
        "_refuse_pointer_files",
        "complete_build_checks_at_upload",
        "prepare_build_folder_release",
        "_hub_api",
        "_repository_files",
        "_start_release_emitter",
    ):
        monkeypatch.setattr(release_publication, name, must_not_run(name))
    environment = FakeEnvironment().install(monkeypatch)

    exit_code = release_publication.main([str(release_dir), *arguments])

    error_output = capsys.readouterr().err
    assert exit_code == 1
    assert "scripts/bundle.py check-compatibility" in error_output
    assert checks_run == []
    assert environment.calls == []

    with pytest.raises(ValueError, match="scripts/bundle.py check-compatibility"):
        release_publication.publish_release_build(
            release_dir,
            make_current="--make-current" in arguments,
            client=_NoEmitter(),
        )
    # Without a client the offline refusal runs too; the recertification's
    # refusal comes before it.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ValueError, match="scripts/bundle.py check-compatibility"):
        release_publication.publish_release_build(
            release_dir, make_current="--make-current" in arguments
        )
    assert checks_run == []
    assert environment.calls == []


# --- Promotion ----------------------------------------------------------------


def _promotion(tmp_path, monkeypatch, release: str = OTHER_RELEASE, **fields):
    client = _landing_client(current=BUILD)
    hub = FakeHub(tmp_path, client).install(monkeypatch, release)
    hub.add_build(release, **fields)
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: client)
    return client, hub


def test_the_promote_command_downloads_checks_and_simulates_the_build_first(
    tmp_path, monkeypatch, capsys
) -> None:
    client, hub = _promotion(tmp_path, monkeypatch)
    environment = FakeEnvironment().install(monkeypatch, client)

    exit_code = release_publication.promote_main([REPOSITORY, OTHER_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 0
    folder = f"releases/{OTHER_RELEASE}/{BUILD}"
    assert f"{folder}/release_manifest.json" in hub.downloads
    assert f"{folder}/{DATASET}" in hub.downloads
    assert environment.datasets() == [str(hub.root / folder / DATASET)]
    assert environment.handed_over_before == [0]
    assert [type(request) for request in client.release_requests] == [PromoteBuild]
    printed = json.loads(output.out)
    assert printed["simulation"]["status"] == "passed"
    assert printed["current"] is True


def test_a_promotion_refuses_a_downloaded_dataset_whose_sha256_differs(
    tmp_path, monkeypatch, capsys
) -> None:
    client, hub = _promotion(tmp_path, monkeypatch)
    hub.files[f"releases/{OTHER_RELEASE}/{BUILD}/{DATASET}"] = b"other bytes"
    environment = FakeEnvironment().install(monkeypatch)

    exit_code = release_publication.promote_main([REPOSITORY, OTHER_RELEASE, BUILD])

    assert exit_code == 1
    assert "sha256" in capsys.readouterr().err
    assert environment.calls == []
    assert client.release_requests == []


def test_a_promotion_whose_simulation_is_refused_is_never_handed_over(
    tmp_path, monkeypatch, capsys
) -> None:
    client, _ = _promotion(tmp_path, monkeypatch)
    FakeEnvironment(total=0.0).install(monkeypatch)

    exit_code = release_publication.promote_main([REPOSITORY, OTHER_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 1
    assert json.loads(output.out)["simulation"]["status"] == "refused"
    assert client.release_requests == []


def test_the_promote_flag_reads_only_the_names_from_the_folder(
    tmp_path, monkeypatch
) -> None:
    """The folder's own files are never simulated: the build is the one the
    Hub serves."""
    client, hub = _promotion(tmp_path, monkeypatch)
    environment = FakeEnvironment().install(monkeypatch, client)
    release_dir = tmp_path / OTHER_RELEASE
    release_dir.mkdir()
    (release_dir / "release_manifest.json").write_text(
        json.dumps(_release_manifest(OTHER_RELEASE))
    )

    exit_code = release_publication.main([str(release_dir), "--promote"])

    assert exit_code == 0
    folder = f"releases/{OTHER_RELEASE}/{BUILD}"
    assert environment.datasets() == [str(hub.root / folder / DATASET)]
    assert [type(request) for request in client.release_requests] == [PromoteBuild]


def test_a_promoted_registry_release_is_checked_by_loading_it(
    tmp_path, monkeypatch, capsys
) -> None:
    client, _ = _promotion(tmp_path, monkeypatch, REGISTRY_RELEASE)
    environment = FakeEnvironment(loaded=BUILD).install(monkeypatch, client)

    exit_code = release_publication.promote_main([REPOSITORY, REGISTRY_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 0
    [load] = environment.loads()
    assert environment.handed_over_before[-1] == 1
    arguments = load[load.index(str(release_simulation.SCRIPT)) + 1 :]
    assert arguments[arguments.index("--country") + 1] == "us"
    assert arguments[arguments.index("--year") + 1] == "2024"
    check = json.loads(output.out)["check_after_hand_over"]
    assert check["check"] == "load"
    assert check["passed"] is True


def test_a_promoted_us_local_area_build_is_checked_by_loading_it(
    tmp_path, monkeypatch, capsys
) -> None:
    """The registry names the US local-area release, so its promotion is
    checked by loading it with variant ``local``, after the hand-over, not
    by reading releases.json."""
    client, _ = _promotion(
        tmp_path,
        monkeypatch,
        US_LOCAL_RELEASE,
        dataset_role="non_default_local_area",
        default_datasets={},
    )
    environment = FakeEnvironment(loaded=BUILD).install(monkeypatch, client)

    exit_code = release_publication.promote_main([REPOSITORY, US_LOCAL_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 0
    [load] = environment.loads()
    assert environment.handed_over_before[-1] == 1
    arguments = load[load.index(str(release_simulation.SCRIPT)) + 1 :]
    assert arguments[arguments.index("--country") + 1] == "us"
    assert arguments[arguments.index("--year") + 1] == "2024"
    assert arguments[arguments.index("--variant") + 1] == "local"
    check = json.loads(output.out)["check_after_hand_over"]
    assert check["check"] == "load"
    assert check["passed"] is True
    assert "variant='local'" in check["detail"]


def test_a_promotion_load_does_not_return_exits_1_and_says_what_to_do(
    tmp_path, monkeypatch, capsys
) -> None:
    client, _ = _promotion(tmp_path, monkeypatch, REGISTRY_RELEASE)
    FakeEnvironment(loaded=PREVIOUS_BUILD).install(monkeypatch, client)

    exit_code = release_publication.promote_main([REPOSITORY, REGISTRY_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 1
    assert json.loads(output.out)["check_after_hand_over"]["passed"] is False
    assert PREVIOUS_BUILD in output.err
    assert "Nothing was undone" in output.err
    assert (
        f"microcosm-promote-release-build {REPOSITORY} {REGISTRY_RELEASE} "
        f"{PREVIOUS_BUILD}" in output.err
    )
    assert [type(request) for request in client.release_requests] == [PromoteBuild]


def test_a_load_check_that_could_not_run_keeps_the_environments_stderr(
    tmp_path, monkeypatch, capsys
) -> None:
    client, _ = _promotion(tmp_path, monkeypatch, REGISTRY_RELEASE)
    environment = FakeEnvironment().install(monkeypatch, client)
    simulate = environment.run

    def run(argv, *, timeout):
        arguments = argv[argv.index(str(release_simulation.SCRIPT)) + 1 :]
        if arguments[0] != "load":
            return simulate(argv, timeout=timeout)
        return release_simulation.CommandResult(
            exit_code=1,
            stderr=(
                "Traceback (most recent call last):\n"
                '  File "microcosm/data/release.py", line 40, in load\n'
                "OSError: [Errno 28] No space left on device\n"
            ),
        )

    monkeypatch.setattr(release_simulation, "_run_in_environment", run)

    exit_code = release_publication.promote_main([REPOSITORY, REGISTRY_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 1
    check = json.loads(output.out)["check_after_hand_over"]
    assert check["check"] == "load"
    assert check["compared"] is False
    assert "No space left on device" in check["detail"]
    assert "microcosm/data/release.py" in check["stderr"]
    assert "nothing is known to differ" in output.err
    assert "microcosm-withdraw-release-build" not in output.err
    assert "make another build current before withdrawing this one" in output.err


def _load_reports(monkeypatch, environment: FakeEnvironment, result: dict) -> None:
    """The load check's script runs and writes ``result``; the simulation
    runs as ``environment`` fakes it."""
    simulate = environment.run

    def run(argv, *, timeout):
        arguments = argv[argv.index(str(release_simulation.SCRIPT)) + 1 :]
        if arguments[0] != "load":
            return simulate(argv, timeout=timeout)
        Path(argv[argv.index("--output") + 1]).write_text(json.dumps(result))
        return release_simulation.CommandResult(exit_code=0, stderr="")

    monkeypatch.setattr(release_simulation, "_run_in_environment", run)


def test_a_promoted_build_the_loader_refuses_gets_the_rollback_advice(
    tmp_path, monkeypatch, capsys
) -> None:
    """A load that ran and raised found a real difference: every consumer's
    load of the release now fails, so the advice is to roll back."""
    client, _ = _promotion(tmp_path, monkeypatch, REGISTRY_RELEASE)
    environment = FakeEnvironment().install(monkeypatch, client)
    _load_reports(
        monkeypatch,
        environment,
        {
            "error": (
                "ValueError: the release manifest's compatible_model_packages "
                "excludes policyengine-us 2.145.3"
            ),
            "error_kind": "refused",
        },
    )

    exit_code = release_publication.promote_main([REPOSITORY, REGISTRY_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 1
    check = json.loads(output.out)["check_after_hand_over"]
    assert check["check"] == "load"
    assert check["compared"] is True
    assert "compatible_model_packages" in check["detail"]
    assert "nothing is known to differ" not in output.err
    assert (
        f"microcosm-promote-release-build {REPOSITORY} {REGISTRY_RELEASE} "
        f"{PREVIOUS_BUILD}" in output.err
    )


def test_a_load_check_that_could_not_reach_the_hub_could_not_run(
    tmp_path, monkeypatch, capsys
) -> None:
    client, _ = _promotion(tmp_path, monkeypatch, REGISTRY_RELEASE)
    environment = FakeEnvironment().install(monkeypatch, client)
    _load_reports(
        monkeypatch,
        environment,
        {
            "error": "ConnectError: [Errno 61] Connection refused",
            "error_kind": "transport",
        },
    )

    exit_code = release_publication.promote_main([REPOSITORY, REGISTRY_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 1
    assert json.loads(output.out)["check_after_hand_over"]["compared"] is False
    assert "nothing is known to differ" in output.err


def test_a_releases_json_that_cannot_be_parsed_after_a_promotion_is_a_difference(
    tmp_path, monkeypatch
) -> None:
    client, hub = _promotion(tmp_path, monkeypatch, OTHER_RELEASE)
    FakeEnvironment().install(monkeypatch, client)
    read = hub.releases_record

    def releases_record(repository):
        if client.release_requests:
            raise ValueError("releases.json is not a valid releases record: no default")
        return read(repository)

    monkeypatch.setattr(release_publication, "_releases_record", releases_record)

    outcome = release_publication.promote_build(
        REPOSITORY, OTHER_RELEASE, BUILD, client=client
    )

    assert not outcome.succeeded
    check = outcome.as_json()["check_after_hand_over"]
    assert check["compared"] is True
    assert "not a valid releases record" in check["detail"]
    assert "nothing is known to differ" not in outcome.explanation()


def test_a_promotion_without_uv_is_refused_before_it_downloads_its_dataset(
    tmp_path, monkeypatch
) -> None:
    """A dataset can be large: about 10 GB for a US local-area build."""
    client, hub = _promotion(tmp_path, monkeypatch, OTHER_RELEASE)
    FakeEnvironment().install(monkeypatch, client)

    def no_uv():
        raise ValueError("uv is not installed")

    monkeypatch.setattr(release_simulation, "find_uv", no_uv)

    with pytest.raises(ValueError, match="uv is not installed"):
        release_publication.promote_build(
            REPOSITORY, OTHER_RELEASE, BUILD, client=client
        )

    assert not [path for path in hub.downloads if path.endswith(DATASET)]
    assert client.release_requests == []


@pytest.mark.parametrize("release", [REGISTRY_RELEASE, US_LOCAL_RELEASE])
def test_a_registry_promotion_without_the_load_checks_needs_is_refused_first(
    tmp_path, monkeypatch, release
) -> None:
    """The load check needs this checkout's project folders and uv; a
    promotion without them is refused before its simulation, which can take
    an hour."""
    client, _ = _promotion(tmp_path, monkeypatch, release)
    environment = FakeEnvironment().install(monkeypatch, client)

    def no_projects():
        raise ValueError("microcosm-data's project folder is not here")

    monkeypatch.setattr(release_simulation, "microcosm_data_projects", no_projects)

    with pytest.raises(ValueError, match="project folder"):
        release_publication.promote_build(REPOSITORY, release, BUILD, client=client)

    assert environment.calls == []
    assert client.release_requests == []


def test_a_promotion_of_another_release_checks_releases_json(
    tmp_path, monkeypatch, capsys
) -> None:
    client, _ = _promotion(tmp_path, monkeypatch, OTHER_RELEASE)
    environment = FakeEnvironment().install(monkeypatch, client)

    exit_code = release_publication.promote_main([REPOSITORY, OTHER_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 0
    assert environment.loads() == []
    check = json.loads(output.out)["check_after_hand_over"]
    assert check["check"] == "releases_json"
    assert check["passed"] is True


def test_a_promotion_releases_json_does_not_record_exits_1(
    tmp_path, monkeypatch, capsys
) -> None:
    client, hub = _promotion(tmp_path, monkeypatch, OTHER_RELEASE)
    hub.current_after = PREVIOUS_BUILD
    FakeEnvironment().install(monkeypatch, client)

    exit_code = release_publication.promote_main([REPOSITORY, OTHER_RELEASE, BUILD])

    output = capsys.readouterr()
    assert exit_code == 1
    assert json.loads(output.out)["check_after_hand_over"]["passed"] is False
    assert PREVIOUS_BUILD in output.err
    assert "Nothing was undone" in output.err


def test_the_promote_command_refuses_a_recertification(
    tmp_path, monkeypatch, capsys
) -> None:
    client, _ = _promotion(
        tmp_path, monkeypatch, release_type=RECERTIFICATION_RELEASE_TYPE
    )
    environment = FakeEnvironment().install(monkeypatch)

    exit_code = release_publication.promote_main([REPOSITORY, OTHER_RELEASE, BUILD])

    assert exit_code == 1
    assert "compatibility recertification" in capsys.readouterr().err
    assert environment.calls == []
    assert client.release_requests == []


def test_a_promotion_refuses_a_build_releases_json_does_not_list(
    tmp_path, monkeypatch, capsys
) -> None:
    """Nothing is downloaded for a build the emitter would refuse to promote."""
    client, hub = _promotion(tmp_path, monkeypatch)
    hub.listed = [PREVIOUS_BUILD]
    FakeEnvironment().install(monkeypatch)

    exit_code = release_publication.promote_main([REPOSITORY, OTHER_RELEASE, BUILD])

    assert exit_code == 1
    assert "does not list" in capsys.readouterr().err
    assert hub.downloads == []
    assert client.release_requests == []


def test_a_be_promotion_skips_the_simulation_and_says_why(
    tmp_path, monkeypatch, capsys
) -> None:
    """A BE build is not simulated, so its promotion needs no uv."""
    client, hub = _promotion(tmp_path, monkeypatch, BE_RELEASE)
    environment = FakeEnvironment().install(monkeypatch, client)

    def no_uv():
        raise ValueError("uv is not installed")

    monkeypatch.setattr(release_simulation, "find_uv", no_uv)

    exit_code = release_publication.promote_main(
        ["policyengine/populace-be-private", BE_RELEASE, BUILD]
    )

    output = capsys.readouterr()
    assert exit_code == 0, output.err
    assert environment.calls == []
    assert not any(path.endswith(".h5") for path in hub.downloads)
    simulation = json.loads(output.out)["simulation"]
    assert simulation["status"] == "skipped"
    assert "EUROMOD" in simulation["reason"]
    assert "EUROMOD" in output.err


def test_the_promote_command_takes_no_option_that_skips_the_simulation(
    tmp_path, monkeypatch, capsys
) -> None:
    """The simulation runs before every promotion of a US or UK build."""
    client, hub = _promotion(tmp_path, monkeypatch)
    environment = FakeEnvironment().install(monkeypatch, client)

    with pytest.raises(SystemExit) as parser_exit:
        release_publication.promote_main(
            [
                REPOSITORY,
                OTHER_RELEASE,
                BUILD,
                "--skip-simulation",
                "rolling back after an incident",
            ]
        )

    assert parser_exit.value.code == 2
    assert "--skip-simulation" in capsys.readouterr().err
    assert environment.calls == []
    assert not any(path.endswith(".h5") for path in hub.downloads)
    assert client.release_requests == []


def test_releases_json_is_read_fresh_from_the_hub(tmp_path, monkeypatch) -> None:
    """A check after a promotion must not compare against a cached copy from
    before it."""
    record = tmp_path / "releases.json"
    record.write_text(
        json.dumps({"schema_version": 1, "default": None, "releases": {}})
    )
    requests: list[dict] = []

    class Hub:
        def hf_hub_download(self, **kwargs):
            requests.append(kwargs)
            return str(record)

    monkeypatch.setattr(release_publication, "_hub_api", Hub)

    release_publication._releases_record(REPOSITORY)

    assert [request.get("force_download") for request in requests] == [True]


def test_the_promote_command_refuses_a_release_without_build_folders(
    capsys,
) -> None:
    exit_code = release_publication.promote_main(
        ["policyengine/populace-uk-private", "populace-uk-2023", BUILD]
    )

    assert exit_code == 1
    assert "build folders" in capsys.readouterr().err


def test_the_promote_command_is_installed_with_the_package() -> None:
    pyproject = Path(release_publication.__file__).resolve().parents[3] / (
        "pyproject.toml"
    )

    scripts = tomllib.loads(pyproject.read_text())["project"]["scripts"]

    assert scripts["microcosm-promote-release-build"] == (
        "microcosm.build.release_publication:promote_main"
    )
