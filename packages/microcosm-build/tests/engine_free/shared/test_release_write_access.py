"""The drivers' start check: the builder's token writes each repository a run uses.

Route A and ``tools/run_uk_cut.py`` stop at their start, before any long
step, when the builder's own Hugging Face token cannot write the release's
staging repository (unless staging is switched off) or its release repository
(unless the run uploads nothing). Both run ``release_write_access_checks``:
Route A through ``microcosm-check-release-write-access``, the UK driver from
its preflight. The check is the emitter's (``write_access_problem``), with a
write scope the Hub doesn't describe refused instead of warned about.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator

import pytest

from microcosm.build import release_publication, telemetry_emitter
from microcosm.build.telemetry_emitter import OutdatedEmitterClient
from microcosm.data.registry import spec_for_release
from test_support.microcosm_build.emitter import WRITABLE, FakeEmitterClient
from test_support.paths import REPOSITORY_ROOT

US_NATIONAL = "microcosm-us-2024-national"
US_LOCAL = "microcosm-us-2024-local"
UK_NATIONAL = "microcosm-uk-2024-25-national"
US_RELEASE_REPOSITORY = spec_for_release(US_NATIONAL).hf_repo
US_STAGING_REPOSITORY = spec_for_release(US_NATIONAL).staged_bundle_repo


@pytest.fixture
def online(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The builder's token is set and the Hub is online."""

    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_builders_own_token")
    yield


def _with_emitter(monkeypatch: pytest.MonkeyPatch, emitter: object) -> list[bool]:
    """Answer every emitter start with ``emitter``, and record each start.

    Replaced where the build's own code has it, so a rename there fails here.
    """

    started: list[bool] = []

    def start() -> object:
        started.append(True)
        return emitter

    monkeypatch.setattr(telemetry_emitter, "start_bundle_emitter", start)
    return started


def test_each_repository_is_checked_once(online, monkeypatch) -> None:
    """The two US releases name the same release and staging repositories,
    so each is checked once, release repository first, by one emitter."""

    emitter = FakeEmitterClient()
    started = _with_emitter(monkeypatch, emitter)

    checks = release_publication.release_write_access_checks(
        (US_NATIONAL, US_LOCAL), staging=True, upload=True
    )

    assert [check.name for check in checks] == [
        f"write {US_RELEASE_REPOSITORY}",
        f"write {US_STAGING_REPOSITORY}",
    ]
    assert all(check.ok for check in checks), checks
    assert emitter.calls.count("check_write_access") == 2
    assert emitter.closed
    assert started == [True]


@pytest.mark.parametrize(
    ("staging", "upload", "checked"),
    [
        (False, True, [US_RELEASE_REPOSITORY]),
        (True, False, [US_STAGING_REPOSITORY]),
        (False, False, []),
    ],
)
def test_a_use_that_is_switched_off_is_not_checked(
    online, monkeypatch, staging, upload, checked
) -> None:
    emitter = FakeEmitterClient()
    started = _with_emitter(monkeypatch, emitter)

    checks = release_publication.release_write_access_checks(
        (US_NATIONAL,), staging=staging, upload=upload
    )

    assert [check.name for check in checks] == [
        f"write {repository}" for repository in checked
    ]
    # With nothing to check, no emitter starts.
    assert started == ([True] if checked else [])


@pytest.mark.parametrize(
    ("staging", "upload", "checked"),
    [
        (True, True, [US_RELEASE_REPOSITORY, US_STAGING_REPOSITORY]),
        (False, True, [US_RELEASE_REPOSITORY]),
        (True, False, [US_STAGING_REPOSITORY]),
    ],
)
def test_the_receipt_donor_writes_the_us_repositories(
    online, monkeypatch, staging, upload, checked
) -> None:
    """The reported-receipt donor release has no registry entry: its builds
    upload to the US release repository and stage to the US staging
    repository (tracker task 3.1 · 10)."""

    emitter = FakeEmitterClient()
    _with_emitter(monkeypatch, emitter)

    checks = release_publication.release_write_access_checks(
        ("microcosm-us-2024-receipt-donor",), staging=staging, upload=upload
    )

    assert [check.name for check in checks] == [
        f"write {repository}" for repository in checked
    ]
    assert all(check.ok for check in checks), checks


def test_a_missing_token_is_named(online, monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN")
    started = _with_emitter(monkeypatch, FakeEmitterClient())

    (check,) = release_publication.release_write_access_checks(
        (UK_NATIONAL,), staging=True, upload=True
    )

    assert check.name == "HF_TOKEN"
    assert not check.ok
    assert "builder's own" in check.detail
    for repository in (
        spec_for_release(UK_NATIONAL).hf_repo,
        spec_for_release(UK_NATIONAL).staged_bundle_repo,
    ):
        assert repository in check.detail
    assert started == []


def test_an_offline_hub_is_named_before_any_emitter_starts(online, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    started = _with_emitter(monkeypatch, FakeEmitterClient())

    (check,) = release_publication.release_write_access_checks(
        (US_NATIONAL,), staging=True, upload=True
    )

    assert check.name == "Hugging Face online"
    assert not check.ok
    assert "HF_HUB_OFFLINE" in check.detail
    assert started == []


def test_an_older_emitter_is_named_with_the_upgrade_command(
    online, monkeypatch
) -> None:
    _with_emitter(monkeypatch, OutdatedEmitterClient("0.5.1"))

    checks = release_publication.release_write_access_checks(
        (US_NATIONAL,), staging=True, upload=True
    )

    assert [check.name for check in checks] == [
        f"write {US_RELEASE_REPOSITORY}",
        f"write {US_STAGING_REPOSITORY}",
    ]
    for check in checks:
        assert not check.ok
        assert "uv tool install --upgrade" in check.detail


def test_an_unread_write_scope_is_refused(online, monkeypatch) -> None:
    """Every other caller warns about a scope the Hub doesn't describe, and
    only its own upload proves it; the start check runs before any of them,
    so it refuses."""

    _with_emitter(
        monkeypatch, FakeEmitterClient(write_access={**WRITABLE, "can_write": None})
    )

    checks = release_publication.release_write_access_checks(
        (US_NATIONAL,), staging=False, upload=True
    )

    (check,) = checks
    assert check.name == f"write {US_RELEASE_REPOSITORY}"
    assert not check.ok
    assert "did not describe the token's write scope" in check.detail
    assert US_RELEASE_REPOSITORY in check.detail


def test_an_unexpected_hub_error_says_what_it_was(online, monkeypatch) -> None:
    def start() -> object:
        raise RuntimeError("the emitter could not start")

    monkeypatch.setattr(telemetry_emitter, "start_bundle_emitter", start)

    (check,) = release_publication.release_write_access_checks(
        (US_NATIONAL,), staging=True, upload=True
    )

    assert check.name == "Hugging Face reachable"
    assert not check.ok
    assert check.detail == "RuntimeError: the emitter could not start"


def test_the_console_script_exits_1_naming_the_repository(
    online, monkeypatch, capsys
) -> None:
    read_only = FakeEmitterClient(write_access={**WRITABLE, "can_write": False})
    _with_emitter(monkeypatch, read_only)

    code = release_publication.check_write_access_main(
        ["--release", US_NATIONAL, "--no-staging"]
    )

    printed = capsys.readouterr().out
    assert code == 1
    (line,) = printed.splitlines()
    assert line.startswith(f"refused write {US_RELEASE_REPOSITORY}: ")
    assert "read-only" in line

    _with_emitter(monkeypatch, FakeEmitterClient())
    assert release_publication.check_write_access_main(["--release", US_NATIONAL]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"ok write {US_RELEASE_REPOSITORY}: the emitter's write-access check passed",
        f"ok write {US_STAGING_REPOSITORY}: the emitter's write-access check passed",
    ]

    # With both uses switched off there is nothing to check.
    assert (
        release_publication.check_write_access_main(
            ["--release", US_NATIONAL, "--no-staging", "--no-upload"]
        )
        == 0
    )
    pyproject = tomllib.loads(
        (REPOSITORY_ROOT / "packages/microcosm-build/pyproject.toml").read_text()
    )
    assert pyproject["project"]["scripts"]["microcosm-check-release-write-access"] == (
        "microcosm.build.release_publication:check_write_access_main"
    )
