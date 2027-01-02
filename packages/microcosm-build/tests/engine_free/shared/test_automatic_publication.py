"""Upload and promotion decide from the build's verification report.

``microcosm-publish-release-build`` uploads a build of a release whose
builds are verified only from a folder whose ``verification_report.json``
(listed in ``release_manifest.json``, with digests that match
``check_results.json`` and every data file) is a release candidate's whose
build group passed, and makes the build current in the same change exactly
when the report passed, lists no waived outcome, and the release's current
build is still the one its promotion part compared with.
``microcosm-promote-release-build`` names the build's report by its SHA-256
and promotes, without ``--forced-reason``, only under the same rules; a
reason passes a failed or skipped promotion group, a build without a report
and a changed current build, never failed or skipped build checks or a
comparison with a pinned build.

Each test reads the ``PublishRelease`` or ``PromoteBuild`` handed to an
in-memory emitter. The simulation, the Hub and the checks after the
hand-over are the build shard's passing fakes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from microcosm.build import release_publication
from microcosm.build.build_verification import verify_release_build
from microcosm.data.release import BuildFolderRelease, build_folder_files
from microcosm.data.releases_record import ReleasesRecord, parse_releases_record
from test_support.microcosm_build import verification_folders
from test_support.microcosm_build.emitter import FakeEmitterClient
from test_support.microcosm_build.verified_folders import (
    edit_check_results,
    rewrite_artifact,
    verify_folder,
)

#: Upload and promotion apply the report's rules here, instead of treating
#: every release as one without verification, as the shard's conftest does.
pytestmark = pytest.mark.report_rules

REPOSITORY = "policyengine/populace-us"
RELEASE = "microcosm-us-2024-national"
BUILD = "populace-us-2024-20261224T000000Z"
#: The release's current build when the build was verified.
CURRENT = "populace-us-2024-20261201T000000Z"
#: A build made current after the verification.
NEWER = "populace-us-2024-20261220T000000Z"
DATASET = "microcosm_us_2024.h5"
DATASET_BYTES = b"the build's H5"
COMMIT = "c0ffee" + "0" * 34
REASON = "Roll back to the build before the 2026-12-20 regression in SNAP totals."


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _release_dir(
    tmp_path: Path, *, release: str = RELEASE, repository: str = REPOSITORY
) -> Path:
    release_dir = tmp_path / release
    release_dir.mkdir()
    (release_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "release": release,
                "build": BUILD,
                "artifacts": {
                    "dataset": {
                        "path": DATASET,
                        "kind": "microdata",
                        "role": "dataset",
                        "sha256": _sha256(DATASET_BYTES),
                        "repo_id": repository,
                    }
                },
            }
        )
    )
    (release_dir / "build_manifest.json").write_text("{}")
    (release_dir / DATASET).write_bytes(DATASET_BYTES)
    return release_dir


def _role(release: str) -> str:
    return "national" if release.endswith("-national") else "local_area"


def _releases_record(
    current: str | None,
    *,
    release: str = RELEASE,
    withdrawn: frozenset[str] = frozenset(),
) -> ReleasesRecord:
    """``releases.json`` naming ``current`` and listing the build;
    ``withdrawn`` names builds it lists as withdrawn."""
    return parse_releases_record(
        json.dumps(
            {
                "schema_version": 1,
                "default": release,
                "releases": {
                    release: {
                        "role": _role(release),
                        "current": current,
                        "builds": {
                            build: {
                                "published_at": "2026-12-01T00:00:00+00:00",
                                "withdrawn": build in withdrawn,
                            }
                            for build in (CURRENT, NEWER, BUILD)
                        },
                    }
                },
            }
        ).encode()
    )


def _publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    current: str | None = CURRENT,
    release: str = RELEASE,
    repository: str = REPOSITORY,
) -> Path:
    """A release folder whose upload lists the files it really holds and reads
    ``releases.json`` naming ``current``; the contract is not run."""
    release_dir = _release_dir(tmp_path, release=release, repository=repository)

    def prepared(path, **_kwargs) -> BuildFolderRelease:
        return BuildFolderRelease(
            release_dir=Path(path),
            repository=repository,
            release=release,
            build=BUILD,
            release_role=_role(release),
            files=tuple(build_folder_files(path)),
            calibration_diagnostics_available=True,
        )

    monkeypatch.setattr(release_publication, "prepare_build_folder_release", prepared)
    # The command's check of the build's own records, before upload, is not
    # what these tests are about.
    monkeypatch.setattr(
        release_publication, "publication_refusal", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        release_publication, "_refuse_pointer_files", lambda _repo: None
    )
    monkeypatch.setattr(
        release_publication,
        "_releases_record",
        lambda _repo: _releases_record(current, release=release),
    )
    return release_dir


def _client(current: str | None) -> FakeEmitterClient:
    return FakeEmitterClient(release_receipts=[{"current": current, "commit": COMMIT}])


# --- Upload -----------------------------------------------------------------


def test_an_unverified_folder_is_refused(tmp_path, monkeypatch) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    client = _client(BUILD)

    with pytest.raises(ValueError, match="microcosm-verify-release-build"):
        release_publication.publish_release_build(release_dir, client=client)

    assert client.release_requests == []


def test_a_report_that_is_not_a_release_candidate_is_refused(
    tmp_path, monkeypatch
) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT, release_candidate=False)
    client = _client(BUILD)

    with pytest.raises(ValueError, match="not a release candidate"):
        release_publication.publish_release_build(release_dir, client=client)

    assert client.release_requests == []


@pytest.mark.parametrize("build", ["failed", "skipped"])
def test_a_failed_build_group_is_refused(tmp_path, monkeypatch, build) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT, build=build)
    client = _client(BUILD)

    with pytest.raises(ValueError, match="build group"):
        release_publication.publish_release_build(release_dir, client=client)

    assert client.release_requests == []


def test_a_passed_report_is_published_as_current(tmp_path, monkeypatch) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verified = verify_folder(release_dir, compared_current_build=CURRENT)
    client = _client(BUILD)
    load_checks: list[tuple] = []

    def check_promotion(*args, **kwargs):
        load_checks.append(args)
        return release_publication.CheckAfterHandOver("load", True, "loads the build")

    monkeypatch.setattr(release_publication, "_check_promotion", check_promotion)

    outcome = release_publication.publish_release_build(release_dir, client=client)

    (publication,) = client.release_requests
    assert publication.make_current is True
    assert publication.forced_reason is None
    (report,) = [
        item for item in publication.files if item.role == "verification_report"
    ]
    assert (report.name, report.sha256) == (
        "verification_report.json",
        verified.report_sha256,
    )
    assert outcome.current and outcome.succeeded
    assert outcome.as_json()["not_current_reason"] is None
    assert load_checks == [(REPOSITORY, RELEASE, BUILD)]


def _uploaded_only(release_dir: Path, client: FakeEmitterClient):
    outcome = release_publication.publish_release_build(release_dir, client=client)
    (publication,) = client.release_requests
    assert publication.make_current is False
    assert outcome.published and not outcome.current and outcome.succeeded
    return outcome.as_json()["not_current_reason"]


def test_a_failed_promotion_group_is_uploaded_only(tmp_path, monkeypatch) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT, promotion="failed")

    reason = _uploaded_only(release_dir, _client(CURRENT))

    assert "promotion group" in reason
    assert "us_national_current_build_comparison" in reason
    assert "--forced-reason" in reason


@pytest.mark.parametrize("group", ["build", "promotion"])
def test_a_waived_outcome_is_uploaded_only(tmp_path, monkeypatch, group) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT, waived=group)

    reason = _uploaded_only(release_dir, _client(CURRENT))

    assert "waived" in reason
    assert ("_build_waived" if group == "build" else "_current_build_waived") in reason


def test_a_changed_current_build_is_uploaded_only(tmp_path, monkeypatch) -> None:
    release_dir = _publish(tmp_path, monkeypatch, current=NEWER)
    verify_folder(release_dir, compared_current_build=CURRENT)

    reason = _uploaded_only(release_dir, _client(NEWER))

    assert reason == (
        f"build {BUILD} was compared with {CURRENT}, but the current build of "
        f"{RELEASE} is now {NEWER}; verify it again, or give --forced-reason"
    )


@pytest.mark.parametrize("changed", ["check_results.json", DATASET])
def test_a_report_whose_digests_differ_is_refused(
    tmp_path, monkeypatch, changed
) -> None:
    """The release manifest records the new bytes, so only the report differs."""
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT)
    rewrite_artifact(release_dir, changed, (release_dir / changed).read_bytes() + b"\n")
    client = _client(BUILD)

    with pytest.raises(ValueError, match=changed.replace(".", r"\.")):
        release_publication.publish_release_build(release_dir, client=client)

    assert client.release_requests == []


def test_make_current_is_refused_where_the_report_keeps_the_build_from_current(
    tmp_path, monkeypatch, capsys
) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT, promotion="failed")
    client = _client(BUILD)
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: client)

    exit_code = release_publication.main([str(release_dir), "--make-current"])

    assert exit_code == 1
    assert "microcosm-promote-release-build" in capsys.readouterr().err
    assert client.release_requests == []


# --- Promotion --------------------------------------------------------------


def _promote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    current: str | None = CURRENT,
    verified: bool = True,
    changed: str | None = None,
    edit: Callable[[dict[str, Any]], None] | None = None,
    release: str = RELEASE,
    **verification,
) -> FakeEmitterClient:
    """A published build read from a local folder: ``verified`` gives it a
    report, verified with ``verification``; ``releases.json`` names
    ``current``. ``changed`` names a file rewritten after the verification,
    with its new SHA-256 in the release manifest. ``edit`` changes the check
    results alone (:func:`edit_check_results`)."""
    release_dir = _release_dir(tmp_path, release=release)
    if verified:
        verify_folder(
            release_dir, **{"compared_current_build": CURRENT, **verification}
        )
    if changed is not None:
        rewrite_artifact(
            release_dir, changed, (release_dir / changed).read_bytes() + b"\n"
        )
    if edit is not None:
        edit_check_results(release_dir, edit)
    manifest = json.loads((release_dir / "release_manifest.json").read_text())

    def published(repository, release, build):
        return release_publication.PublishedBuild(
            repository=repository,
            release=release,
            build=build,
            folder=release_dir,
            release_manifest=manifest,
            build_manifest={},
        )

    monkeypatch.setattr(release_publication, "_published_build", published)
    monkeypatch.setattr(
        release_publication,
        "_download_build_file",
        lambda _repository, _release, _build, name: release_dir / name,
    )
    monkeypatch.setattr(release_publication, "_repository_files", lambda _repo: [])
    monkeypatch.setattr(
        release_publication,
        "_releases_record",
        lambda _repo: _releases_record(current, release=release),
    )
    return _client(BUILD)


def test_a_promotion_names_its_report(tmp_path, monkeypatch) -> None:
    client = _promote(tmp_path, monkeypatch)
    report = tmp_path / RELEASE / "verification_report.json"

    outcome = release_publication.promote_build(
        REPOSITORY, RELEASE, BUILD, client=client
    )

    (promotion,) = client.release_requests
    assert promotion.verification_report_sha256 == _sha256(report.read_bytes())
    assert promotion.forced_reason is None
    assert outcome.current


def test_a_failed_promotion_group_needs_a_reason(tmp_path, monkeypatch) -> None:
    client = _promote(tmp_path, monkeypatch, promotion="failed")

    with pytest.raises(ValueError, match="--forced-reason"):
        release_publication.promote_build(REPOSITORY, RELEASE, BUILD, client=client)
    assert client.release_requests == []

    release_publication.promote_build(
        REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
    )

    (promotion,) = client.release_requests
    assert promotion.forced_reason == REASON
    assert promotion.verification_report_sha256 is not None


@pytest.mark.parametrize("build", ["failed", "skipped"])
def test_a_reason_never_passes_a_failed_build_group(
    tmp_path, monkeypatch, build
) -> None:
    client = _promote(tmp_path, monkeypatch, build=build)

    with pytest.raises(ValueError, match=f"build group {build}"):
        release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
        )

    assert client.release_requests == []


def test_a_build_without_a_report_needs_a_reason(tmp_path, monkeypatch) -> None:
    client = _promote(tmp_path, monkeypatch, verified=False)

    with pytest.raises(ValueError, match="no verification report"):
        release_publication.promote_build(REPOSITORY, RELEASE, BUILD, client=client)
    assert client.release_requests == []

    release_publication.promote_build(
        REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
    )

    (promotion,) = client.release_requests
    assert promotion.verification_report_sha256 is None
    assert promotion.forced_reason == REASON


def test_a_changed_current_build_needs_a_reason(tmp_path, monkeypatch) -> None:
    client = _promote(tmp_path, monkeypatch, current=NEWER)

    with pytest.raises(ValueError) as refusal:
        release_publication.promote_build(REPOSITORY, RELEASE, BUILD, client=client)
    assert str(refusal.value) == (
        f"build {BUILD} was compared with {CURRENT}, but the current build of "
        f"{RELEASE} is now {NEWER}; verify it again, or give --forced-reason"
    )
    assert client.release_requests == []

    release_publication.promote_build(
        REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
    )

    (promotion,) = client.release_requests
    assert promotion.forced_reason == REASON


def test_a_pinned_reference_build_is_never_forced(tmp_path, monkeypatch) -> None:
    """A build compared with a pinned build (``--reference-build``) fails its
    reference entry, which no reason passes (Anthony, 2026-12-09)."""
    client = _promote(tmp_path, monkeypatch, reference_pinned=True)

    with pytest.raises(ValueError, match="us_national_reference_is_current_build"):
        release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
        )

    assert client.release_requests == []


@pytest.mark.parametrize(
    ("reason", "sent"),
    [
        (REASON, True),
        ("x" * 500, True),
        ("x" * 501, False),
        ("first line\nsecond line", False),
        ("   ", False),
    ],
    ids=["one-line", "500-characters", "501-characters", "two-lines", "blank"],
)
def test_the_reason_is_sent_and_checked(
    tmp_path, monkeypatch, capsys, reason, sent
) -> None:
    client = _promote(tmp_path, monkeypatch, promotion="failed")
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: client)

    exit_code = release_publication.promote_main(
        [REPOSITORY, RELEASE, BUILD, "--forced-reason", reason]
    )

    if sent:
        assert exit_code == 0
        (promotion,) = client.release_requests
        assert promotion.forced_reason == reason
    else:
        assert exit_code == 1
        assert "forced_reason" in capsys.readouterr().err
        assert client.release_requests == []


# --- Review round 1 ---------------------------------------------------------


def test_the_load_check_runs_only_once_the_hub_check_passed(
    tmp_path, monkeypatch
) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT)
    load_checks: list[tuple] = []

    def check_promotion(*args, **kwargs):
        load_checks.append(args)
        return release_publication.CheckAfterHandOver("load", True, "loads the build")

    monkeypatch.setattr(release_publication, "_check_promotion", check_promotion)
    monkeypatch.setattr(
        release_publication,
        "_check_hub_copies",
        lambda _prepared, _receipt: release_publication.CheckAfterHandOver(
            "hub_sha256", False, f"{DATASET} differs on the Hub"
        ),
    )

    outcome = release_publication.publish_release_build(
        release_dir, client=_client(BUILD)
    )

    assert load_checks == []
    assert outcome.check_after_hand_over.check == "hub_sha256"
    assert not outcome.succeeded


def test_an_upload_of_the_current_build_again_keeps_it_current(
    tmp_path, monkeypatch
) -> None:
    """A repeated upload, after a pending or expired one that landed later,
    finds the build already current."""
    release_dir = _publish(tmp_path, monkeypatch, current=BUILD)
    verify_folder(release_dir, compared_current_build=CURRENT)
    client = _client(BUILD)

    outcome = release_publication.publish_release_build(release_dir, client=client)

    (publication,) = client.release_requests
    assert publication.make_current is True
    assert outcome.current and outcome.succeeded
    assert outcome.as_json()["not_current_reason"] is None


def test_make_current_refused_after_the_simulation_names_the_next_steps(
    tmp_path, monkeypatch, capsys
) -> None:
    release_dir = _publish(tmp_path, monkeypatch, current=NEWER)
    verify_folder(release_dir, compared_current_build=CURRENT)
    client = _client(BUILD)
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: client)

    exit_code = release_publication.main([str(release_dir), "--make-current"])

    error = capsys.readouterr().err
    assert exit_code == 1
    assert "Nothing was uploaded" in error
    assert "without --make-current" in error
    assert (
        f"microcosm-promote-release-build {REPOSITORY} {RELEASE} {BUILD} "
        "--forced-reason" in error
    )
    assert client.release_requests == []


def test_promote_through_the_publish_command_takes_a_reason(
    tmp_path, monkeypatch
) -> None:
    client = _promote(tmp_path, monkeypatch, promotion="failed")
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: client)

    exit_code = release_publication.main(
        [str(tmp_path / RELEASE), "--promote", "--forced-reason", REASON]
    )

    assert exit_code == 0
    (promotion,) = client.release_requests
    assert promotion.forced_reason == REASON


def test_a_reason_without_promote_is_refused(tmp_path, monkeypatch, capsys) -> None:
    release_dir = _publish(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as refusal:
        release_publication.main([str(release_dir), "--forced-reason", REASON])

    assert refusal.value.code == 2
    assert "--forced-reason is given only with --promote" in capsys.readouterr().err


def test_the_current_build_is_read_again_after_the_simulation(
    tmp_path, monkeypatch
) -> None:
    """Another build made current while this one was downloaded and
    simulated keeps it from being promoted."""
    client = _promote(tmp_path, monkeypatch)
    reads = iter([CURRENT])
    monkeypatch.setattr(
        release_publication,
        "_releases_record",
        lambda _repo: _releases_record(next(reads, NEWER)),
    )

    with pytest.raises(ValueError) as refusal:
        release_publication.promote_build(REPOSITORY, RELEASE, BUILD, client=client)

    assert str(refusal.value) == (
        f"build {BUILD} was compared with {CURRENT}, but the current build of "
        f"{RELEASE} is now {NEWER}; verify it again, or give --forced-reason"
    )
    assert client.release_requests == []


def test_the_advice_after_a_failed_load_check_gives_a_reason(
    tmp_path, monkeypatch
) -> None:
    """Making the previous current build current again is a promotion its
    report no longer allows, so the advice names --forced-reason."""
    client = _promote(tmp_path, monkeypatch)
    monkeypatch.setattr(
        release_publication,
        "_check_promotion",
        lambda *_args, **_kwargs: release_publication.CheckAfterHandOver(
            "load", False, "microcosm.data.load returned another build"
        ),
    )

    outcome = release_publication.promote_build(
        REPOSITORY, RELEASE, BUILD, client=client
    )

    assert not outcome.succeeded
    assert (
        f"microcosm-promote-release-build {REPOSITORY} {RELEASE} {CURRENT} "
        "--forced-reason" in outcome.explanation()
    )


def test_an_unreadable_releases_record_uploads_only(tmp_path, monkeypatch) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT)

    def unreadable(_repository):
        raise ValueError("could not read releases.json (HfHubHTTPError: 503)")

    monkeypatch.setattr(release_publication, "_releases_record", unreadable)

    reason = _uploaded_only(release_dir, _client(CURRENT))

    assert "releases.json could not be read" in reason


@pytest.mark.parametrize(
    "verification",
    [{"waived": "promotion"}, {"promotion": "skipped"}],
    ids=["waived", "promotion-skipped"],
)
def test_a_promotion_the_report_keeps_needs_a_reason(
    tmp_path, monkeypatch, verification
) -> None:
    client = _promote(tmp_path, monkeypatch, **verification)

    with pytest.raises(ValueError, match="--forced-reason"):
        release_publication.promote_build(REPOSITORY, RELEASE, BUILD, client=client)
    assert client.release_requests == []

    release_publication.promote_build(
        REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
    )

    (promotion,) = client.release_requests
    assert promotion.forced_reason == REASON


@pytest.mark.parametrize("changed", ["check_results.json", DATASET])
def test_a_promoted_report_whose_digests_differ_is_refused(
    tmp_path, monkeypatch, changed
) -> None:
    client = _promote(tmp_path, monkeypatch, changed=changed)

    with pytest.raises(ValueError, match=changed.replace(".", r"\.")):
        release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
        )

    assert client.release_requests == []


# --- Review round 2 ---------------------------------------------------------


def test_promoting_the_current_build_again_needs_no_reason(
    tmp_path, monkeypatch
) -> None:
    """A build ``releases.json`` names as current already is promoted again
    without ``--forced-reason``, naming its report and itself as the current
    build it expects, so a person can resend the ``releases-record`` of a
    build whose record the collector didn't accept (task 3.1 · 6). The
    emitter finds ``releases.json`` unchanged and commits nothing."""
    client = _promote(tmp_path, monkeypatch, current=BUILD)
    report = tmp_path / RELEASE / "verification_report.json"

    outcome = release_publication.promote_build(
        REPOSITORY, RELEASE, BUILD, client=client
    )

    (promotion,) = client.release_requests
    assert promotion.expected_current_build == BUILD
    assert promotion.verification_report_sha256 == _sha256(report.read_bytes())
    assert promotion.forced_reason is None
    assert outcome.current and outcome.succeeded


@pytest.mark.parametrize(
    "verification",
    [{"promotion": "failed"}, {"waived": "promotion"}, {"release_candidate": False}],
    ids=["failed_promotion_group", "waived_outcome", "not_a_release_candidate"],
)
def test_promoting_the_current_build_again_keeps_the_report_s_other_rules(
    tmp_path, monkeypatch, verification
) -> None:
    """Only the compared-current-build rule is relaxed for a build that is
    current already: a report that didn't pass, lists a waived outcome or is
    not a release candidate's still needs a reason."""
    client = _promote(tmp_path, monkeypatch, current=BUILD, **verification)

    with pytest.raises(ValueError, match="--forced-reason"):
        release_publication.promote_build(REPOSITORY, RELEASE, BUILD, client=client)

    assert client.release_requests == []


def test_an_upload_of_the_current_build_its_report_keeps_reports_it_current(
    tmp_path, monkeypatch
) -> None:
    """A build made current with --forced-reason, uploaded again: the upload
    doesn't make it current, and it is current."""
    release_dir = _publish(tmp_path, monkeypatch, current=BUILD)
    verify_folder(release_dir, compared_current_build=CURRENT, promotion="failed")
    client = _client(BUILD)

    outcome = release_publication.publish_release_build(release_dir, client=client)

    (publication,) = client.release_requests
    assert publication.make_current is False
    assert outcome.current and outcome.succeeded
    assert outcome.as_json()["not_current_reason"] is None


def test_make_current_refused_while_releases_json_is_unreadable_says_run_again(
    tmp_path, monkeypatch, capsys
) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT)
    client = _client(BUILD)
    monkeypatch.setattr(release_publication, "_start_release_emitter", lambda: client)

    def unreadable(_repository):
        raise ValueError("could not read releases.json (HfHubHTTPError: 503)")

    monkeypatch.setattr(release_publication, "_releases_record", unreadable)

    exit_code = release_publication.main([str(release_dir), "--make-current"])

    error = capsys.readouterr().err
    assert exit_code == 1
    assert "Nothing was uploaded" in error
    assert "run the command again once releases.json can be read" in error
    assert "microcosm-promote-release-build" not in error
    assert client.release_requests == []


@pytest.mark.parametrize(
    ("release", "repository"),
    [
        ("microcosm-us-2024-national", REPOSITORY),
        ("microcosm-us-2024-local", REPOSITORY),
        ("microcosm-uk-2024-25-national", "policyengine/populace-uk-private"),
        ("microcosm-uk-2024-25-dense", "policyengine/populace-uk-private"),
    ],
)
def test_each_verified_release_reads_its_promotion_parts_comparison(
    tmp_path, monkeypatch, release, repository
) -> None:
    """The national and local-area promotion parts each name the current
    build they compared with."""
    release_dir = _publish(
        tmp_path, monkeypatch, current=NEWER, release=release, repository=repository
    )
    verify_folder(release_dir, compared_current_build=CURRENT)

    reason = _uploaded_only(release_dir, _client(NEWER))

    assert reason == (
        f"build {BUILD} was compared with {CURRENT}, but the current build of "
        f"{release} is now {NEWER}; verify it again, or give --forced-reason"
    )


@pytest.mark.parametrize("case", sorted(verification_folders.RELEASES))
def test_a_report_the_verification_command_wrote_names_the_current_build(
    tmp_path, case
) -> None:
    """The other tests write the comparison's ``details.current_build``
    themselves; here ``microcosm-verify-release-build``'s own code compares
    two stored builds and records it, and upload and promotion read it."""
    folder = verification_folders.write_build_folder(tmp_path, case)
    verified = verify_release_build(
        folder.release_dir,
        artifact_root=folder.artifact_root,
        part_results=list(folder.part_files.values()),
        checkout=folder.checkout.path,
        hub_download=folder.hub.download,
    )
    assert verified.verdict == "passed"

    build = release_publication.verified_build(
        folder.release_dir, artifact_root=folder.artifact_root
    )

    assert build.compared_current_build == verification_folders.CURRENT_BUILD
    assert build.upload_refusal() is None
    assert build.promotion_refusal() is None


def test_a_failed_load_check_after_an_upload_fails_and_advises_a_reason(
    tmp_path, monkeypatch
) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT)
    monkeypatch.setattr(
        release_publication,
        "_check_promotion",
        lambda *_args, **_kwargs: release_publication.CheckAfterHandOver(
            "load", False, "microcosm.data.load returned another build"
        ),
    )

    outcome = release_publication.publish_release_build(
        release_dir, client=_client(BUILD)
    )

    assert outcome.current and not outcome.succeeded
    assert outcome.check_after_hand_over.check == "load"
    assert (
        f"microcosm-promote-release-build {REPOSITORY} {RELEASE} {CURRENT} "
        "--forced-reason" in outcome.explanation()
    )


def test_a_build_withdrawn_before_the_hand_over_is_not_promoted(
    tmp_path, monkeypatch
) -> None:
    client = _promote(tmp_path, monkeypatch, promotion="failed")
    reads = iter([_releases_record(CURRENT)])
    monkeypatch.setattr(
        release_publication,
        "_releases_record",
        lambda _repo: next(
            reads, _releases_record(CURRENT, withdrawn=frozenset({BUILD}))
        ),
    )

    with pytest.raises(ValueError, match="withdrawn"):
        release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
        )

    assert client.release_requests == []


@pytest.mark.parametrize("reason", [None, REASON], ids=["no-reason", "reason"])
def test_a_release_without_verification_sends_a_given_reason(
    tmp_path, monkeypatch, reason
) -> None:
    """The evidence release's builds are not verified: a build without a
    report is promoted without a reason, as before (a verified release's
    would be refused), and a given reason is checked and sent."""
    release = "microcosm-us-2024-evidence"
    client = _promote(tmp_path, monkeypatch, verified=False, release=release)

    release_publication.promote_build(
        REPOSITORY, release, BUILD, client=client, forced_reason=reason
    )

    (promotion,) = client.release_requests
    assert promotion.forced_reason == reason
    assert promotion.verification_report_sha256 is None


# --- Review round 3 ---------------------------------------------------------


def test_an_upload_compared_with_a_pinned_build_names_no_forced_promotion(
    tmp_path, monkeypatch
) -> None:
    """No reason makes such a build current, so none is advised."""
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT, reference_pinned=True)

    reason = _uploaded_only(release_dir, _client(CURRENT))

    assert "us_national_reference_is_current_build" in reason
    assert "--forced-reason '<why>'" not in reason


def test_a_promotion_compared_with_a_pinned_build_names_no_reason(
    tmp_path, monkeypatch
) -> None:
    client = _promote(tmp_path, monkeypatch, reference_pinned=True)

    with pytest.raises(ValueError) as refusal:
        release_publication.promote_build(REPOSITORY, RELEASE, BUILD, client=client)

    assert "us_national_reference_is_current_build" in str(refusal.value)
    assert "give --forced-reason" not in str(refusal.value)
    assert client.release_requests == []


def test_a_repeated_upload_of_the_current_build_while_releases_json_is_unreadable(
    tmp_path, monkeypatch
) -> None:
    """The receipt names the build current, so the outcome gives no reason
    it isn't."""
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(release_dir, compared_current_build=CURRENT)

    def unreadable(_repository):
        raise ValueError("could not read releases.json (HfHubHTTPError: 503)")

    monkeypatch.setattr(release_publication, "_releases_record", unreadable)
    client = _client(BUILD)

    outcome = release_publication.publish_release_build(release_dir, client=client)

    (publication,) = client.release_requests
    assert publication.make_current is False
    assert outcome.current and outcome.succeeded
    assert outcome.as_json()["not_current_reason"] is None


# --- Review on the PR -------------------------------------------------------

#: A passed comparison's details without ``current_build``, in the shape
#: 2.1 · 5's comparison records before 3.1 · 1 adds the key.
_DETAILS_WITHOUT_CURRENT_BUILD = {
    "release": RELEASE,
    "candidate": {"build": BUILD, "folder": "candidate"},
    "current": {"build": CURRENT, "folder": "current"},
}


def test_an_upload_whose_passed_comparison_names_no_current_build_is_refused(
    tmp_path, monkeypatch
) -> None:
    """A report that doesn't say which build it was compared with is refused,
    rather than read as one compared with no current build."""
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(
        release_dir,
        compared_current_build=CURRENT,
        comparison_details=_DETAILS_WITHOUT_CURRENT_BUILD,
    )
    client = _client(CURRENT)

    with pytest.raises(ValueError) as refusal:
        release_publication.publish_release_build(release_dir, client=client)

    assert "us_national_current_build_comparison" in str(refusal.value)
    assert "current_build" in str(refusal.value)
    assert client.release_requests == []


def test_a_promotion_whose_passed_comparison_names_no_current_build_is_refused(
    tmp_path, monkeypatch
) -> None:
    client = _promote(
        tmp_path, monkeypatch, comparison_details=_DETAILS_WITHOUT_CURRENT_BUILD
    )

    with pytest.raises(ValueError) as refusal:
        release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
        )

    assert "us_national_current_build_comparison" in str(refusal.value)
    assert client.release_requests == []


def _remove_the_comparison(check_results: dict[str, Any]) -> None:
    """Drop the promotion part's comparison outcome, and its stage once it
    holds no other outcome."""
    for part in check_results["parts"]:
        for stage in part["stages"]:
            stage["outcomes"] = [
                outcome
                for outcome in stage["outcomes"]
                if not outcome["entry"].endswith("_current_build_comparison")
            ]
        part["stages"] = [stage for stage in part["stages"] if stage["outcomes"]]


def _mark_the_comparison_not_applicable(check_results: dict[str, Any]) -> None:
    """Mark the comparison outcome ``not_applicable``, which the model
    allows only with a reason and no details."""
    for part in check_results["parts"]:
        for stage in part["stages"]:
            for outcome in stage["outcomes"]:
                if outcome["entry"].endswith("_current_build_comparison"):
                    outcome["status"] = "not_applicable"
                    outcome["reason"] = "the comparison does not apply"
                    outcome["details"] = {}


#: Promotion checks that ran, but whose comparison with the current build
#: says nothing: no outcome, or one marked ``not_applicable``.
_COMPARISONS_THAT_SAY_NOTHING = pytest.mark.parametrize(
    "edit",
    [_remove_the_comparison, _mark_the_comparison_not_applicable],
    ids=["no_comparison", "not_applicable"],
)


@_COMPARISONS_THAT_SAY_NOTHING
def test_an_upload_whose_promotion_part_has_no_comparison_is_refused(
    tmp_path, monkeypatch, edit
) -> None:
    """With ``releases.json`` naming no current build, such a report would
    otherwise read as compared with no current build and make the build
    current (task 3.1 · 6)."""
    release_dir = _publish(tmp_path, monkeypatch, current=None)
    verify_folder(release_dir, compared_current_build=CURRENT)
    edit_check_results(release_dir, edit)
    client = _client(BUILD)

    with pytest.raises(ValueError) as refusal:
        release_publication.publish_release_build(release_dir, client=client)

    assert "_current_build_comparison" in str(refusal.value)
    assert "verify the build again" in str(refusal.value)
    assert client.release_requests == []


@_COMPARISONS_THAT_SAY_NOTHING
def test_a_promotion_whose_promotion_part_has_no_comparison_is_refused(
    tmp_path, monkeypatch, edit
) -> None:
    client = _promote(tmp_path, monkeypatch, current=None, edit=edit)

    with pytest.raises(ValueError) as refusal:
        release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
        )

    assert "_current_build_comparison" in str(refusal.value)
    assert client.release_requests == []


def test_a_skipped_promotion_part_needs_no_comparison(tmp_path, monkeypatch) -> None:
    """A promotion part whose mode is ``skip`` records no outcome: the build
    is uploaded without becoming current, as before."""
    release_dir = _publish(tmp_path, monkeypatch, current=None)
    verify_folder(release_dir, compared_current_build=CURRENT, promotion="skipped")

    reason = _uploaded_only(release_dir, _client(None))

    assert "promotion group" in reason


# --- The current build each change expects ---------------------------------


def _loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        release_publication,
        "_check_promotion",
        lambda *_args, **_kwargs: release_publication.CheckAfterHandOver(
            "load", True, "loads the build"
        ),
    )


@pytest.mark.parametrize("change", ["publish", "promote", "forced"])
def test_every_change_names_the_current_build_it_read(
    tmp_path, monkeypatch, change
) -> None:
    """The emitter checks it again when it commits, so the change never
    makes the build current over a build made current in between."""
    _loads(monkeypatch)
    if change == "publish":
        release_dir = _publish(tmp_path, monkeypatch)
        verify_folder(release_dir, compared_current_build=CURRENT)
        client = _client(BUILD)
        release_publication.publish_release_build(release_dir, client=client)
        expected = CURRENT
    else:
        client = _promote(tmp_path, monkeypatch)
        # The read just before the hand-over, after the simulation, is the
        # one each promotion names.
        reads = iter([CURRENT])
        expected = CURRENT if change == "promote" else NEWER
        monkeypatch.setattr(
            release_publication,
            "_releases_record",
            lambda _repo: _releases_record(next(reads, expected)),
        )
        release_publication.promote_build(
            REPOSITORY,
            RELEASE,
            BUILD,
            client=client,
            forced_reason=REASON if change == "forced" else None,
        )

    (request,) = client.release_requests
    assert request.expected_current_build == expected
    assert request.message()["expected_current_build"] == expected


@pytest.mark.parametrize("change", ["publish", "promote"])
def test_a_current_build_changed_before_the_commit_is_named(
    tmp_path, monkeypatch, change
) -> None:
    """Another build became current after the command read releases.json:
    the outcome names it and says to verify the build again."""
    _loads(monkeypatch)
    emitter_message = (
        f"releases.json names {NEWER} as the current build of {RELEASE}, not {CURRENT}"
    )
    if change == "publish":
        release_dir = _publish(tmp_path, monkeypatch)
        verify_folder(release_dir, compared_current_build=CURRENT)
        client = FakeEmitterClient(
            release_receipts=[
                {"current": NEWER, "commit": COMMIT, "message": emitter_message}
            ]
        )
        outcome = release_publication.publish_release_build(release_dir, client=client)
        reason = outcome.as_json()["not_current_reason"]
        assert reason is not None and NEWER in reason
        assert "verify" in reason
    else:
        _promote(tmp_path, monkeypatch)
        client = FakeEmitterClient(
            release_receipts=[
                {
                    "status": "refused",
                    "error_code": "CURRENT_BUILD_CHANGED",
                    "message": emitter_message,
                }
            ]
        )
        outcome = release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client
        )

    assert not outcome.current and not outcome.succeeded
    explanation = outcome.explanation()
    assert NEWER in explanation
    assert "verify the build again" in explanation


# --- The report against its check results -----------------------------------


def _outcome(check_results: dict[str, Any], entry: str) -> tuple[dict, dict, dict]:
    """The part, the stage and the outcome of ``entry``."""
    ((part, stage, outcome),) = [
        (part, stage, outcome)
        for part in check_results["parts"]
        for stage in part["stages"]
        for outcome in stage["outcomes"]
        if outcome["entry"] == entry
    ]
    return part, stage, outcome


def _blocks(entry: str) -> Callable[[dict[str, Any]], None]:
    def edit(check_results: dict[str, Any]) -> None:
        _, stage, outcome = _outcome(check_results, entry)
        outcome.update(status="failed", blocking=True, failures=[f"{entry} failed"])
        stage["status"] = "failed"

    return edit


def _is_waived(entry: str) -> Callable[[dict[str, Any]], None]:
    def edit(check_results: dict[str, Any]) -> None:
        part, _, outcome = _outcome(check_results, entry)
        outcome.update(status="failed", waived=True, failures=[f"{entry} failed"])
        part["run"]["waivers"] = {entry: ["--waive-check"]}

    return edit


def _promotion_part_unfinished(check_results: dict[str, Any]) -> None:
    check_results["parts"][-1]["finished"] = False


def _promotion_part_missing(check_results: dict[str, Any]) -> None:
    check_results["parts"].pop()


def _promotion_part_in_report_mode(check_results: dict[str, Any]) -> None:
    check_results["parts"][-1]["run"]["mode"] = "report"


def _build_part_reduced(check_results: dict[str, Any]) -> None:
    check_results["parts"][0]["run"].update(
        release_candidate=False,
        reduced_build={"sample_fraction": 0.05, "household_cap": None},
    )


#: Check results that a passed report disagrees with: the change made to them
#: after the report was written, the release's current build that would let
#: the build become current, and what the refusal names.
_DISAGREEMENTS = pytest.mark.parametrize(
    ("edit", "current", "named"),
    [
        (
            _blocks("us_national_build_commit_on_main"),
            CURRENT,
            "us_national_build_commit_on_main",
        ),
        (
            _blocks("us_national_current_build_comparison"),
            CURRENT,
            "us_national_current_build_comparison",
        ),
        (
            _is_waived("us_national_build_commit_on_main"),
            CURRENT,
            "us_national_build_commit_on_main",
        ),
        (_promotion_part_unfinished, CURRENT, "national_promotion is not finished"),
        (_promotion_part_missing, None, "no national_promotion part"),
        (_promotion_part_in_report_mode, CURRENT, "report"),
        (_blocks("us_national_build_sample"), CURRENT, "us_national_build_sample"),
        (_is_waived("us_national_build_sample"), CURRENT, "us_national_build_sample"),
        (_build_part_reduced, CURRENT, "release_candidate"),
    ],
    ids=[
        "commit-not-on-main",
        "comparison-failed",
        "promotion-waived",
        "promotion-unfinished",
        "promotion-missing",
        "promotion-mode",
        "build-blocking",
        "build-waived",
        "build-reduced",
    ],
)


@_DISAGREEMENTS
def test_an_upload_whose_report_disagrees_with_its_check_results_is_refused(
    tmp_path, monkeypatch, edit, current, named
) -> None:
    release_dir = _publish(tmp_path, monkeypatch, current=current)
    verify_folder(release_dir, compared_current_build=CURRENT)
    edit_check_results(release_dir, edit)
    client = _client(BUILD)

    with pytest.raises(ValueError, match="disagrees with") as refusal:
        release_publication.publish_release_build(release_dir, client=client)

    assert named in str(refusal.value)
    assert client.release_requests == []


@_DISAGREEMENTS
def test_a_promotion_whose_report_disagrees_with_its_check_results_is_refused(
    tmp_path, monkeypatch, edit, current, named
) -> None:
    """With a reason too: the report doesn't say what the checks found."""
    client = _promote(tmp_path, monkeypatch, current=current, edit=edit)

    with pytest.raises(ValueError, match="disagrees with") as refusal:
        release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
        )

    assert named in str(refusal.value)
    assert client.release_requests == []


# --- Certification against a pinned build -----------------------------------


@pytest.mark.parametrize("reason", [None, REASON], ids=["no-reason", "reason"])
def test_skipped_promotion_checks_never_pass_a_pinned_build(
    tmp_path, monkeypatch, reason
) -> None:
    """A skipped promotion part records no outcome, so the build's
    certification record says it was compared with a pinned build."""
    client = _promote(tmp_path, monkeypatch, reference_pinned=True, promotion="skipped")

    with pytest.raises(ValueError, match="never promoted") as refusal:
        release_publication.promote_build(
            REPOSITORY, RELEASE, BUILD, client=client, forced_reason=reason
        )

    assert "release_certification.json" in str(refusal.value)
    assert "'pinned'" in str(refusal.value)
    assert client.release_requests == []


def test_an_upload_of_a_pinned_build_with_skipped_checks_names_no_forced_promotion(
    tmp_path, monkeypatch
) -> None:
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(
        release_dir,
        compared_current_build=CURRENT,
        reference_pinned=True,
        promotion="skipped",
    )

    reason = _uploaded_only(release_dir, _client(CURRENT))

    assert "release_certification.json" in reason
    assert "--forced-reason '<why>'" not in reason


@pytest.mark.parametrize("selection", ["pinned", "earlier"])
def test_a_passed_report_never_makes_a_pinned_build_current(
    tmp_path, monkeypatch, selection
) -> None:
    """The certification record decides, whatever the check results say of
    it; only ``current`` says the build was compared with the current build."""
    release_dir = _publish(tmp_path, monkeypatch)
    verify_folder(
        release_dir, compared_current_build=CURRENT, certified_against=selection
    )

    reason = _uploaded_only(release_dir, _client(CURRENT))

    assert "release_certification.json" in reason
    assert repr(selection) in reason


# --- Release candidacy at promotion -----------------------------------------


def test_a_promotion_of_a_build_that_is_no_release_candidate_needs_a_reason(
    tmp_path, monkeypatch
) -> None:
    client = _promote(tmp_path, monkeypatch, release_candidate=False)

    with pytest.raises(ValueError, match="not a release candidate") as refusal:
        release_publication.promote_build(REPOSITORY, RELEASE, BUILD, client=client)
    assert "--forced-reason" in str(refusal.value)
    assert client.release_requests == []

    release_publication.promote_build(
        REPOSITORY, RELEASE, BUILD, client=client, forced_reason=REASON
    )

    (promotion,) = client.release_requests
    assert promotion.forced_reason == REASON
