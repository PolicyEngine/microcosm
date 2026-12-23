"""The promotion part's check that a build's commit is on ``origin/main``.

Every test runs the check on a checkout whose ``origin`` is a bare
repository on disk (``verification_folders.verifying_checkout``), so the
fetch reaches nothing outside the test's folder.
"""

from __future__ import annotations

import pytest

from microcosm.build.build_commit_check import build_commit_on_main
from microcosm.build.gate_battery import EvidenceAbsent
from test_support.microcosm_build.verification_folders import (
    run_git,
    verifying_checkout,
)


@pytest.fixture
def checkout(tmp_path):
    return verifying_checkout(tmp_path)


def test_a_commit_on_main_passes(checkout):
    result = build_commit_on_main(
        {"build_commit": checkout.on_main, "checkout": str(checkout.path)}
    )

    assert result.passed
    assert result.details["build_commit"] == checkout.on_main
    assert result.details["branch"] == "origin/main"


def test_a_commit_off_main_fails(checkout):
    result = build_commit_on_main(
        {"build_commit": checkout.off_main, "checkout": str(checkout.path)}
    )

    assert not result.passed
    assert result.failures == (
        f"commit {checkout.off_main} is not in origin/main's history",
    )


def test_an_unknown_commit_fails(checkout):
    unknown = "0123456789abcdef0123456789abcdef01234567"

    result = build_commit_on_main(
        {"build_commit": unknown, "checkout": str(checkout.path)}
    )

    assert not result.passed
    assert result.failures == (f"commit {unknown} is not in origin/main's history",)


def test_the_check_reads_the_remote_not_the_local_branch(checkout):
    # A commit on the checkout's own main that was never pushed is not on
    # origin/main.
    (checkout.path / "local.txt").write_text("local only\n")
    run_git(checkout.path, "add", "local.txt")
    run_git(checkout.path, "commit", "--quiet", "-m", "a local commit on main")
    local_only = run_git(checkout.path, "rev-parse", "HEAD")

    result = build_commit_on_main(
        {"build_commit": local_only, "checkout": str(checkout.path)}
    )

    assert not result.passed


@pytest.mark.parametrize("problem", ["no_remote", "not_a_checkout", "no_git"])
def test_a_failed_fetch_blocks_as_absent_evidence(
    checkout, tmp_path, monkeypatch, problem
):
    evidence = {"build_commit": checkout.on_main, "checkout": str(checkout.path)}
    if problem == "no_remote":
        checkout.origin.rename(checkout.origin.with_name("moved.git"))
    elif problem == "not_a_checkout":
        evidence["checkout"] = str(tmp_path / "nowhere")
    else:
        monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))

    with pytest.raises(EvidenceAbsent) as raised:
        build_commit_on_main(evidence)

    assert "origin" in raised.value.reason or "git" in raised.value.reason


def test_a_malformed_commit_is_refused(checkout):
    result = build_commit_on_main(
        {"build_commit": "--upload-pack=evil", "checkout": str(checkout.path)}
    )

    assert not result.passed
    assert "not a full commit" in result.failures[0]
