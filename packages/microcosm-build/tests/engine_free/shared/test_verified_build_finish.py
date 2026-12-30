"""The verification, staging and upload sequence a build tool ends in (3.1 · 10).

``finish_verified_build`` runs ``microcosm-verify-release-build``,
``microcosm-stage-release-build`` and ``microcosm-publish-release-build`` in
its own process, each through its ``main``. The commands are fakes
(``test_support.microcosm_build.finish_commands``).
"""

from __future__ import annotations

import json

import pytest

from microcosm.build.verified_build_finish import FinishedBuild, finish_verified_build
from test_support.microcosm_build.finish_commands import (
    CURRENT_BUILD,
    STAGE,
    STAGED_STATE,
    UPLOAD,
    VERIFY,
    install_fake_commands,
)

RELEASE = "microcosm-us-2024-national"
BUILD = "populace-us-2024-test-enrichment"
REPOSITORY = "policyengine/populace-us"
UPLOAD_ARGUMENTS = ("--parent-h5", "/parent.h5", "--compatibility-wheel", "/a.whl")


@pytest.fixture
def folder(tmp_path):
    """A build folder of the national release, and its part results file."""

    release_dir = tmp_path / "certified" / "releases" / RELEASE
    release_dir.mkdir(parents=True)
    (release_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "release": RELEASE,
                "build": BUILD,
                "artifacts": {
                    "dataset": {"repo_id": REPOSITORY, "path": "microcosm_us_2024.h5"}
                },
            }
        )
    )
    part_results = tmp_path / "check_results.json"
    part_results.write_text("{}")
    return release_dir, part_results


def _finish(folder, *, staging=True):
    release_dir, part_results = folder
    return finish_verified_build(
        release_dir,
        artifact_root=release_dir.parent.parent / "artifacts",
        part_results=(part_results,),
        checks=("build=enforce", "promotion=skip"),
        staging=staging,
        repository=REPOSITORY,
        upload_arguments=UPLOAD_ARGUMENTS,
    )


def test_a_failed_report_is_staged_and_not_uploaded(folder, monkeypatch):
    fakes = install_fake_commands(monkeypatch, build_verdict="failed")

    finished = _finish(folder)

    assert fakes.names() == [VERIFY, STAGE]
    assert finished == FinishedBuild(
        verdict="failed",
        staged_run_id="a-build-vfake",
        uploaded=False,
        made_current=False,
    )


def test_a_passed_build_group_is_uploaded(folder, monkeypatch):
    # The promotion group is skipped, so verification exits 1 and its report
    # fails; the build group passed and names a release candidate, so the
    # build is uploaded. Whether it became current is read afterwards.
    fakes = install_fake_commands(monkeypatch, current_build=BUILD)
    release_dir, part_results = folder
    root = release_dir.parent.parent / "artifacts"

    finished = _finish(folder)

    assert fakes.names() == [VERIFY, STAGE, UPLOAD]
    assert fakes.argv(VERIFY) == [
        str(release_dir),
        "--artifact-root",
        str(root),
        "--part-results",
        str(part_results),
        "--checks",
        "build=enforce",
        "promotion=skip",
    ]
    assert fakes.argv(STAGE) == [str(release_dir), "--artifact-root", str(root)]
    assert fakes.argv(UPLOAD) == [
        str(release_dir),
        "--repo-id",
        REPOSITORY,
        "--artifact-root",
        str(root),
        *UPLOAD_ARGUMENTS,
    ]
    assert finished == FinishedBuild(
        verdict="failed",
        staged_run_id="a-build-vfake",
        uploaded=True,
        made_current=True,
    )


def test_a_report_that_names_no_release_candidate_is_not_uploaded(folder, monkeypatch):
    fakes = install_fake_commands(monkeypatch, release_candidate=False)

    finished = _finish(folder)

    assert fakes.names() == [VERIFY, STAGE]
    assert not finished.uploaded


def test_no_staging_leaves_out_only_the_staged_bundle(folder, monkeypatch):
    fakes = install_fake_commands(monkeypatch)

    finished = _finish(folder, staging=False)

    assert fakes.names() == [VERIFY, UPLOAD]
    assert finished.staged_run_id is None
    assert finished.uploaded


def test_a_verification_that_writes_no_new_report_stops_the_sequence(
    folder, monkeypatch
):
    # An earlier report is in the folder; the verification exits 0 and
    # writes none, so the earlier report is never staged or uploaded.
    release_dir, _ = folder
    (release_dir / "verification_report.json").write_text('{"an": "earlier report"}')
    fakes = install_fake_commands(monkeypatch, writes_report=False, verification_exit=0)

    finished = _finish(folder)

    assert fakes.names() == [VERIFY]
    assert finished.verdict is None
    assert not finished.uploaded
    assert "wrote no new verification report" in finished.failure
    commands = "\n".join(finished.not_done)
    assert "microcosm-verify-release-build" in commands
    assert f"microcosm-stage-release-build {release_dir}" in commands
    assert f"microcosm-publish-release-build {release_dir} --repo-id {REPOSITORY}" in (
        commands
    )


@pytest.mark.parametrize("code", [2, 3])
def test_a_verification_refusal_stops_the_sequence(folder, monkeypatch, code):
    fakes = install_fake_commands(monkeypatch, verification_exit=code)

    finished = _finish(folder)

    assert fakes.names() == [VERIFY]
    assert f"exited {code}" in finished.failure
    assert not finished.uploaded


def test_a_staging_failure_stops_the_upload(folder, monkeypatch):
    fakes = install_fake_commands(monkeypatch, stage_exit=1)

    finished = _finish(folder)

    assert fakes.names() == [VERIFY, STAGE]
    assert finished.staged_run_id is None
    assert not finished.uploaded
    assert any("microcosm-publish-release-build" in line for line in finished.not_done)


def test_a_bundle_that_does_not_hold_the_report_is_a_staging_failure(
    folder, monkeypatch
):
    fakes = install_fake_commands(monkeypatch, staged_state="other_report")

    finished = _finish(folder)

    assert fakes.names() == [VERIFY, STAGE]
    assert "other_report" in finished.failure
    assert not finished.uploaded


def test_a_failed_upload_is_named(folder, monkeypatch):
    fakes = install_fake_commands(monkeypatch, upload_exit=1)

    finished = _finish(folder)

    assert fakes.names() == [VERIFY, STAGE, UPLOAD]
    assert not finished.uploaded
    assert not finished.made_current
    assert "exited 1" in finished.failure
    assert any("microcosm-publish-release-build" in line for line in finished.not_done)


@pytest.mark.parametrize(
    ("step", "error", "failure", "called", "not_done"),
    [
        (
            VERIFY,
            RuntimeError("git fetch failed"),
            "microcosm-verify-release-build raised RuntimeError: git fetch failed",
            [VERIFY],
            3,
        ),
        (
            STAGE,
            RuntimeError("the emitter did not start"),
            "microcosm-stage-release-build raised RuntimeError: "
            "the emitter did not start",
            [VERIFY, STAGE],
            2,
        ),
        (
            STAGED_STATE,
            OSError("the Hub did not answer"),
            "reading the staged bundle raised OSError: the Hub did not answer",
            [VERIFY, STAGE],
            2,
        ),
        (
            UPLOAD,
            RuntimeError("the emitter did not start"),
            "microcosm-publish-release-build raised RuntimeError: "
            "the emitter did not start",
            [VERIFY, STAGE, UPLOAD],
            1,
        ),
        (
            UPLOAD,
            SystemExit(2),
            "microcosm-publish-release-build exited 2",
            [VERIFY, STAGE, UPLOAD],
            1,
        ),
    ],
    ids=["verify", "stage", "staged-bundle-read", "upload", "upload-exit"],
)
def test_a_step_that_raises_is_a_failed_step(
    folder, monkeypatch, step, error, failure, called, not_done
):
    """A command's ``main`` that raises, or a read of the Hub that does,
    stops the sequence as a failed step that names the error and the
    commands left undone."""

    fakes = install_fake_commands(monkeypatch, errors={step: error})

    finished = _finish(folder)

    assert fakes.names() == called
    assert finished.failure == failure
    assert not finished.uploaded
    assert len(finished.not_done) == not_done


def test_a_current_build_that_cannot_be_read_after_the_upload_is_named(
    folder, monkeypatch
):
    fakes = install_fake_commands(
        monkeypatch, errors={CURRENT_BUILD: OSError("the Hub did not answer")}
    )

    finished = _finish(folder)

    assert fakes.names() == [VERIFY, STAGE, UPLOAD]
    assert finished.uploaded
    assert not finished.made_current
    assert finished.failure == (
        "the build was uploaded, but reading the release's current build "
        "raised OSError: the Hub did not answer"
    )
    assert finished.not_done == ()
