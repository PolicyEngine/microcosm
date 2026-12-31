"""``microcosm-delete-expired-bundles``: the daily deletion of expired staged bundles.

The command lists ``staged/<run ID>/`` in each staging repository, reads each
bundle's ``staged_manifest.json``, and asks the emitter to delete the bundles
whose ``expires_at`` has passed. These tests list a small fake Hub and answer
deletions with a fake emitter; they never start an emitter or reach the Hub.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError
from huggingface_hub.hf_api import RepoFile, RepoFolder
from microcosm_emitter_interface import DeleteStagedBundle

from microcosm.build import staged_bundle_cleanup, staging_dataset
from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.staging import UK_STAGING_REPOSITORY
from test_support.microcosm_build.emitter import WRITABLE
from test_support.paths import paths_for

US_STAGING = "policyengine/populace-us-staging"
UK_STAGING = "policyengine/populace-uk-staging"
#: When the job runs in these tests.
NOW = datetime(2027, 2, 1, 4, 17, tzinfo=UTC)
#: A bundle staged on 2026-12-24 at 10:11:12 UTC expired 30 days later.
EXPIRED = staging_dataset.staged_bundle_expiry(
    datetime(2026, 12, 24, 10, 11, 12, tzinfo=UTC)
)
#: A bundle staged the day before the job runs expires in 29 days.
NOT_YET = staging_dataset.staged_bundle_expiry(NOW - timedelta(days=1))
_ROOT = paths_for("microcosm-build").repository


def _not_found(path: str) -> RemoteEntryNotFoundError:
    response = httpx.Response(
        404, request=httpx.Request("GET", f"https://huggingface.co/{path}")
    )
    return RemoteEntryNotFoundError(
        f"{path} is not in the repository", response=response
    )


class FakeStagingHub:
    """Dataset repositories as ``HfApi`` lists and downloads them.

    A download leaves its copy in ``cache``, as huggingface_hub's cache does.
    A file named in ``failing_reads`` fails that many more downloads (``inf``:
    every one) as huggingface_hub answers when the Hub cannot be reached: with
    ``force_download`` it raises, and without it, it returns the cached copy,
    or raises ``LocalEntryNotFoundError`` when there is none.
    """

    def __init__(self, cache: Path) -> None:
        self.cache = cache
        self.files: dict[tuple[str, str], bytes] = {}
        self.failing_reads: dict[tuple[str, str], float] = {}

    def fail_reads(
        self, repository: str, run_id: str, *, times: float = math.inf
    ) -> None:
        """Fail the next ``times`` downloads of ``run_id``'s staged manifest."""
        self.failing_reads[(repository, f"staged/{run_id}/staged_manifest.json")] = (
            times
        )

    def stage(
        self,
        repository: str,
        run_id: str,
        *,
        expires_at: object = None,
        with_manifest: bool = True,
        manifest: Mapping[str, Any] | None = None,
    ) -> None:
        """Put a bundle under ``staged/<run_id>/``; ``expires_at=None`` writes none."""
        folder = f"staged/{run_id}"
        self.files[(repository, f"{folder}/data.h5")] = b"h5 bytes"
        if not with_manifest:
            return
        document = dict(
            manifest
            if manifest is not None
            else {
                "schema_name": staging_dataset.STAGED_MANIFEST_SCHEMA,
                "run_id": run_id,
            }
        )
        if expires_at is not None:
            document["expires_at"] = expires_at
        self.files[(repository, f"{folder}/staged_manifest.json")] = json.dumps(
            document
        ).encode()

    def run_ids(self, repository: str) -> list[str]:
        return sorted(
            {
                path.split("/")[1]
                for repo, path in self.files
                if repo == repository and path.startswith("staged/")
            }
        )

    def list_repo_tree(self, repo_id, *, path_in_repo, repo_type, **_options):
        assert repo_type == "dataset"
        prefix = f"{path_in_repo}/"
        paths = [path for repo, path in self.files if repo == repo_id]
        if not any(path.startswith(prefix) for path in paths):
            raise _not_found(path_in_repo)
        children: dict[str, Any] = {}
        for path in paths:
            if not path.startswith(prefix):
                continue
            head, _, rest = path[len(prefix) :].partition("/")
            child = f"{prefix}{head}"
            children[child] = (
                RepoFolder(path=child, oid="0" * 40)
                if rest
                else RepoFile(path=child, size=1, oid="0" * 40)
            )
        yield from (children[path] for path in sorted(children))

    def hf_hub_download(
        self, *, repo_id, filename, repo_type, force_download=False, **_options
    ):
        assert repo_type == "dataset"
        destination = self.cache / repo_id / filename
        if self.failing_reads.get((repo_id, filename), 0) > 0:
            self.failing_reads[(repo_id, filename)] -= 1
            if force_download:
                raise ValueError("Force download failed due to the above error.")
            if destination.is_file():
                return str(destination)
            raise LocalEntryNotFoundError(
                "An error happened while trying to locate the file on the Hub and "
                "we cannot find the requested files in the local cache."
            )
        if (repo_id, filename) not in self.files:
            raise _not_found(filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.files[(repo_id, filename)])
        return str(destination)

    def delete_folder(self, repository: str, folder: str) -> int:
        doomed = [
            key
            for key in self.files
            if key[0] == repository and key[1].startswith(f"{folder}/")
        ]
        for key in doomed:
            del self.files[key]
        return len(doomed)


class FakeDeletionEmitter:
    """The emitter calls the command makes, answered in memory.

    ``answers`` scripts a bundle's receipts by run ID: the first answers the
    deletion, and each later one a receipt read (the last one repeats). A
    bundle with no script is deleted from the fake Hub at once.
    """

    def __init__(
        self,
        hub: FakeStagingHub,
        *,
        answers: Mapping[str, Sequence[str | tuple[str, str]]] | None = None,
        write_access: Mapping[str, Mapping[str, Any]] | None = None,
        emitter_version: str | None = "0.24.0",
    ) -> None:
        self.hub = hub
        self.answers = {
            run_id: list(script) for run_id, script in (answers or {}).items()
        }
        self.write_access = dict(write_access or {})
        self.emitter_version = emitter_version
        self.startup_error = None
        self.last_failure = None
        self.closed = False
        self.requests: list[DeleteStagedBundle] = []
        self.receipt_reads: list[str] = []
        self._requests_by_handover: dict[str, DeleteStagedBundle] = {}

    @property
    def available(self) -> bool:
        return not self.closed

    @property
    def modules(self) -> frozenset[str]:
        return frozenset({"huggingface"})

    def check_write_access(self, repository: str) -> dict[str, Any]:
        return dict(self.write_access.get(repository, WRITABLE))

    def _receipt(self, request: DeleteStagedBundle, answer: str | tuple[str, str]):
        status, code = (answer, None) if isinstance(answer, str) else answer
        deleted = 0
        if status == "deleted":
            deleted = self.hub.delete_folder(request.repository, request.folder)
        return {
            "handover_id": request.handover_id(),
            "status": status,
            "error_code": code,
            "attempts": 1,
            "repository": request.repository,
            "folder": request.folder,
            "revision": "c" * 40 if status == "deleted" else None,
            "deleted_files": deleted,
        }

    def delete_staged_bundle(self, request: DeleteStagedBundle, *, wait_seconds=0):
        assert wait_seconds == 0
        self.requests.append(request)
        self._requests_by_handover[request.handover_id()] = request
        script = self.answers.get(request.run_id, ["deleted"])
        answer = script.pop(0) if len(script) > 1 else script[0]
        return self._receipt(request, answer)

    def staged_bundle_deletion_receipt(self, handover_id: str):
        self.receipt_reads.append(handover_id)
        request = self._requests_by_handover[handover_id]
        script = self.answers.get(request.run_id, ["deleted"])
        answer = script.pop(0) if len(script) > 1 else script[0]
        return self._receipt(request, answer)

    def close(self) -> None:
        self.closed = True


class FakeClock:
    """A monotonic clock that a sleep moves forward."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeStagingHub:
    """The fake Hub the command lists and reads, never the real one."""
    fake = FakeStagingHub(tmp_path / "hub-cache")
    monkeypatch.setattr(staged_bundle_cleanup, "_hub_api", lambda: fake)
    return fake


def _delete(emitter: FakeDeletionEmitter, repositories, **options):
    clock = FakeClock()
    return staged_bundle_cleanup.delete_expired_bundles(
        repositories,
        emitter=emitter,
        now=options.pop("now", NOW),
        clock=clock,
        sleep=clock.sleep,
        **options,
    )


def _run(monkeypatch, emitter: FakeDeletionEmitter, argv: list[str]) -> int:
    monkeypatch.setattr(staged_bundle_cleanup, "_start_bundle_emitter", lambda: emitter)
    monkeypatch.setattr(staged_bundle_cleanup, "_now", lambda: NOW)
    return staged_bundle_cleanup.main(argv)


def test_only_expired_bundles_are_deleted(hub, monkeypatch, capsys):
    """In each staging repository, a bundle whose ``expires_at`` has passed is
    deleted through the emitter, and one not yet expired is kept; the command
    prints a line for each bundle and exits 0."""
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    hub.stage(US_STAGING, "us-new", expires_at=NOT_YET)
    hub.stage(UK_STAGING, "uk-old", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(hub)

    exit_code = _run(monkeypatch, emitter, [])

    assert exit_code == 0
    assert sorted(
        (request.repository, request.run_id) for request in emitter.requests
    ) == [
        (UK_STAGING, "uk-old"),
        (US_STAGING, "us-old"),
    ]
    assert all(request.prefix == "staged" for request in emitter.requests)
    assert hub.run_ids(US_STAGING) == ["us-new"]
    assert hub.run_ids(UK_STAGING) == []
    assert emitter.closed
    out = capsys.readouterr().out
    assert any(
        "us-old" in line and EXPIRED in line and "deleted" in line
        for line in out.splitlines()
    )
    assert any(
        "us-new" in line and NOT_YET in line and "kept" in line
        for line in out.splitlines()
    )


def test_the_default_repositories_are_the_three_staging_repositories():
    """The US and UK staging repositories, from the registry, and Belgium's,
    from its release contract; no release repository."""
    assert set(staged_bundle_cleanup.default_repositories()) == {
        US_STAGING,
        UK_STAGING_REPOSITORY.default_repo_id,
        load_country_spec("be").release_contract.staging_repo,
    }


@pytest.mark.parametrize(
    ("expires_at", "with_manifest"),
    [
        (None, True),
        ("in a month", True),
        ("2027-01-01T00:00:00+00:00", True),
        (None, False),
    ],
    ids=["no expires_at", "not a time", "another time form", "no staged manifest"],
)
def test_a_bundle_without_an_expiry_is_kept_and_listed(
    hub, expires_at, with_manifest, capsys
):
    """A bundle staged before bundles carried an expiry, one whose expiry is
    not a UTC time of the form ``YYYY-MM-DDTHH:MM:SSZ``, and a folder whose
    manifest cannot be read are never deleted by age: each is listed as kept."""
    hub.stage(US_STAGING, "legacy", expires_at=expires_at, with_manifest=with_manifest)
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(hub)

    outcome = _delete(emitter, [US_STAGING])

    assert [request.run_id for request in emitter.requests] == ["us-old"]
    assert outcome.succeeded
    (legacy,) = [bundle for bundle in outcome.bundles if bundle.run_id == "legacy"]
    assert legacy.outcome == "kept"
    assert legacy.expires_at is None
    assert hub.run_ids(US_STAGING) == ["legacy"]
    out = capsys.readouterr().out
    assert any("legacy" in line and "kept" in line for line in out.splitlines())


def test_a_staged_manifest_is_read_from_the_hub_never_from_the_cache(
    hub, monkeypatch, capsys
):
    """A bundle deleted and staged again under its run ID is not deleted by
    the expiry an earlier read left in the cache, when the Hub cannot be
    reached: the manifest is fetched from the Hub, and a fetch that fails is a
    failure, so the bundle is kept and the command exits 1."""
    hub.stage(US_STAGING, "us-run", expires_at=EXPIRED)
    hub.hf_hub_download(
        repo_id=US_STAGING,
        filename="staged/us-run/staged_manifest.json",
        repo_type="dataset",
    )
    hub.stage(US_STAGING, "us-run", expires_at=NOT_YET)
    hub.fail_reads(US_STAGING, "us-run")
    emitter = FakeDeletionEmitter(hub)

    exit_code = _run(monkeypatch, emitter, ["--repository", US_STAGING])

    assert emitter.requests == []
    assert hub.run_ids(US_STAGING) == ["us-run"]
    assert exit_code == 1
    assert "us-run" in capsys.readouterr().err


@pytest.mark.parametrize(
    "unreadable",
    ["the Hub cannot be reached", "not JSON", "not a JSON object"],
)
def test_a_staged_manifest_that_is_there_but_cannot_be_read_is_a_failure(
    hub, monkeypatch, capsys, unreadable
):
    """Only a missing manifest is kept as a bundle without an expiry. One the
    Hub keeps failing to send, or that is not a JSON object, is kept too,
    since its expiry is unknown, but the command exits 1 naming it, so a
    token that lost read access cannot leave the job passing while it deletes
    nothing; the other bundles are still cleaned."""
    hub.stage(US_STAGING, "unread", expires_at=EXPIRED)
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    manifest = (US_STAGING, "staged/unread/staged_manifest.json")
    if unreadable == "the Hub cannot be reached":
        hub.fail_reads(US_STAGING, "unread")
    else:
        hub.files[manifest] = b"{not json" if unreadable == "not JSON" else b"[]"
    emitter = FakeDeletionEmitter(hub)

    outcome = _delete(emitter, [US_STAGING])

    assert [request.run_id for request in emitter.requests] == ["us-old"]
    assert not outcome.succeeded
    (unread,) = [bundle for bundle in outcome.bundles if bundle.run_id == "unread"]
    assert unread.outcome == "kept"
    assert hub.run_ids(US_STAGING) == ["unread"]
    assert "unread" in capsys.readouterr().err

    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    assert (
        _run(monkeypatch, FakeDeletionEmitter(hub), ["--repository", US_STAGING]) == 1
    )


def test_a_staged_manifest_read_that_fails_once_is_read_again(hub, capsys):
    """One failed fetch of a staged manifest (a timeout, a 5xx) is tried
    again, as staging tries it, before the bundle reads as unreadable."""
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    hub.fail_reads(US_STAGING, "us-old", times=1)
    emitter = FakeDeletionEmitter(hub)

    outcome = _delete(emitter, [US_STAGING])

    assert [request.run_id for request in emitter.requests] == ["us-old"]
    assert outcome.succeeded
    assert capsys.readouterr().err == ""


def test_a_repository_without_staged_bundles_has_none_to_delete(hub):
    """A staging repository with no ``staged/`` folder holds no bundles."""
    hub.files[(UK_STAGING, "runs/some-run/telemetry.json")] = b"{}"
    emitter = FakeDeletionEmitter(hub)

    outcome = _delete(emitter, [UK_STAGING])

    assert outcome.succeeded
    assert outcome.bundles == ()
    assert emitter.requests == []


def test_a_pending_deletion_is_a_failure(hub, monkeypatch, capsys):
    """A deletion still pending when the wait ends counts as a failure: the
    command exits 1, and the next day's run sends it again."""
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    hub.stage(US_STAGING, "us-older", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(
        hub, answers={"us-old": [("pending", "REPOSITORY_UNAVAILABLE")]}
    )

    outcome = _delete(emitter, [US_STAGING], wait_seconds=60)

    by_run = {bundle.run_id: bundle for bundle in outcome.bundles}
    assert by_run["us-old"].outcome == "pending"
    assert by_run["us-old"].detail == "REPOSITORY_UNAVAILABLE"
    assert by_run["us-older"].outcome == "deleted"
    assert not outcome.succeeded
    assert emitter.receipt_reads

    emitter = FakeDeletionEmitter(hub, answers={"us-old": ["pending"]})
    argv = ["--repository", US_STAGING, "--wait-seconds", "0"]
    assert _run(monkeypatch, emitter, argv) == 1
    assert "us-old" in capsys.readouterr().out


def test_a_deletion_that_settles_within_the_wait_is_read_until_it_does(hub):
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(
        hub, answers={"us-old": ["pending", "pending", "deleted"]}
    )

    outcome = _delete(emitter, [US_STAGING])

    assert outcome.succeeded
    assert [bundle.outcome for bundle in outcome.bundles] == ["deleted"]
    assert hub.run_ids(US_STAGING) == []


def test_an_unavailable_receipt_is_read_again_by_its_handover_id(hub):
    """An emitter that did not answer in time may still have queued the
    deletion, so its receipt is read again by the hand-over ID."""
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(hub, answers={"us-old": ["unavailable", "deleted"]})

    outcome = _delete(emitter, [US_STAGING])

    (request,) = emitter.requests
    assert emitter.receipt_reads[0] == request.handover_id()
    assert [bundle.outcome for bundle in outcome.bundles] == ["deleted"]
    assert outcome.succeeded


@pytest.mark.parametrize(
    ("answer", "succeeded"),
    [
        ("already_absent", True),
        (("refused", "NOT_A_STAGED_BUNDLE"), False),
        (("failed", "INVALID_REQUEST"), False),
    ],
    ids=["already absent", "refused", "failed"],
)
def test_every_final_receipt_but_a_deletion_or_an_absence_is_a_failure(
    hub, answer, succeeded
):
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(hub, answers={"us-old": [answer]})

    outcome = _delete(emitter, [US_STAGING])

    assert outcome.succeeded is succeeded


def test_named_bundles_are_deleted_whatever_their_expiry(hub, monkeypatch):
    """With ``--run-id``, exactly the named bundles of the one named
    repository are deleted, expired, not yet expired or without an expiry,
    and no other."""
    hub.stage(UK_STAGING, "uk-legacy-1")
    hub.stage(UK_STAGING, "uk-new", expires_at=NOT_YET)
    hub.stage(UK_STAGING, "uk-old", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(hub)

    exit_code = _run(
        monkeypatch,
        emitter,
        [
            "--repository",
            UK_STAGING,
            "--run-id",
            "uk-legacy-1",
            "--run-id",
            "uk-new",
        ],
    )

    assert exit_code == 0
    assert [request.run_id for request in emitter.requests] == ["uk-legacy-1", "uk-new"]
    assert hub.run_ids(UK_STAGING) == ["uk-old"]


@pytest.mark.parametrize(
    "repositories",
    [[], [US_STAGING, UK_STAGING]],
    ids=["the default two", "two named"],
)
def test_named_bundles_need_exactly_one_repository(
    hub, monkeypatch, capsys, repositories
):
    emitter = FakeDeletionEmitter(hub)
    argv = [
        option for repository in repositories for option in ("--repository", repository)
    ]

    with pytest.raises(SystemExit) as stopped:
        _run(monkeypatch, emitter, [*argv, "--run-id", "uk-old"])

    assert stopped.value.code == 2
    assert "--run-id" in capsys.readouterr().err
    assert emitter.requests == []


def test_a_repository_the_emitter_cannot_write_is_a_failure(hub, monkeypatch, capsys):
    """The write check runs before anything is listed or deleted in a
    repository; one that fails is reported and the other repository is
    still cleaned."""
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    hub.stage(UK_STAGING, "uk-old", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(
        hub, write_access={UK_STAGING: {**WRITABLE, "can_write": False}}
    )

    exit_code = _run(monkeypatch, emitter, [])

    assert exit_code == 1
    assert [request.run_id for request in emitter.requests] == ["us-old"]
    assert hub.run_ids(UK_STAGING) == ["uk-old"]
    assert UK_STAGING in capsys.readouterr().err


def test_an_emitter_older_than_the_deletion_release_is_refused(
    hub, monkeypatch, capsys
):
    """An emitter released before 0.24.0 cannot delete bundles: the command
    says which release it needs instead of waiting for receipts that never
    come."""
    hub.stage(US_STAGING, "us-old", expires_at=EXPIRED)
    emitter = FakeDeletionEmitter(hub, emitter_version="0.23.0")

    exit_code = _run(monkeypatch, emitter, ["--repository", US_STAGING])

    assert exit_code == 1
    assert emitter.requests == []
    assert "0.24.0" in capsys.readouterr().err


def test_the_command_is_installed():
    from importlib.metadata import entry_points

    (entry,) = [
        entry
        for entry in entry_points(group="console_scripts")
        if entry.name == "microcosm-delete-expired-bundles"
    ]
    assert entry.value == "microcosm.build.staged_bundle_cleanup:main"


def test_the_workflow_runs_the_command_daily_with_the_token_in_one_step():
    """The cleanup token reaches only the step that runs the command, in the
    ``staging-cleanup`` environment, from ``main``."""
    workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "staged-bundle-cleanup.yml").read_text()
    )
    # PyYAML reads the key ``on`` as True.
    triggers = workflow[True]
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    (schedule,) = triggers["schedule"]
    minute, hour, *every_day = schedule["cron"].split()
    assert every_day == ["*", "*", "*"]
    assert workflow["permissions"] == {"contents": "read"}
    (job,) = workflow["jobs"].values()
    assert job["environment"] == "staging-cleanup"
    assert job["permissions"] == {"contents": "read"}
    assert job["runs-on"] == "ubuntu-24.04"
    assert job["timeout-minutes"] > 30
    holders = [
        step for step in job["steps"] if "HF_STAGING_CLEANUP_TOKEN" in json.dumps(step)
    ]
    (step,) = holders
    assert step["env"] == {"HF_TOKEN": "${{ secrets.HF_STAGING_CLEANUP_TOKEN }}"}
    assert "microcosm-delete-expired-bundles" in step["run"]
    assert "secrets." not in json.dumps({**workflow, "jobs": None})
    assert "secrets." not in json.dumps(
        {key: value for key, value in job.items() if key != "steps"}
    )
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "main"
