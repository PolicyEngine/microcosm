"""The promotion part's check that a build's commit is on ``origin/main``.

Every test runs the check on a checkout whose ``origin`` is a bare
repository on disk (``verification_folders.verifying_checkout``), so the
fetch reaches nothing outside the test's folder.
"""

from __future__ import annotations

import pytest

from microcosm.build import build_commit_check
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


def test_a_commit_pushed_after_the_checkouts_last_fetch_passes(checkout, tmp_path):
    # Another clone pushes to origin/main; the verifying checkout has neither
    # the commit nor an origin/main that contains it until the check fetches.
    other = tmp_path / "other-clone"
    run_git(tmp_path, "clone", "--quiet", str(checkout.origin), str(other))
    for key, value in (
        ("user.name", "Verification test"),
        ("user.email", "verification@example.invalid"),
        ("commit.gpgsign", "false"),
    ):
        run_git(other, "config", key, value)
    (other / "later.txt").write_text("merged later\n")
    run_git(other, "add", "later.txt")
    run_git(other, "commit", "--quiet", "-m", "a commit merged later")
    run_git(other, "push", "--quiet", "origin", "main")
    merged_later = run_git(other, "rev-parse", "HEAD")

    result = build_commit_on_main(
        {"build_commit": merged_later, "checkout": str(checkout.path)}
    )

    assert result.passed
    assert run_git(checkout.path, "rev-parse", "refs/remotes/origin/main") == (
        merged_later
    )


def test_another_fetch_while_the_check_runs_changes_nothing(checkout, monkeypatch):
    # Another process may fetch in the same checkout while the check runs (an
    # editor's background fetch, a pull of another branch); that rewrites
    # FETCH_HEAD with what it fetched. The check compares the commit with the
    # remote-tracking reference its own fetch updated.
    run_git(checkout.path, "push", "--quiet", "origin", "unpushed")
    real_git = build_commit_check._git

    def git_then_another_fetch(checkout_dir, *arguments, **keywords):
        completed = real_git(checkout_dir, *arguments, **keywords)
        if arguments[0] == "fetch":
            run_git(checkout.path, "fetch", "--quiet", "origin", "unpushed")
        return completed

    monkeypatch.setattr(build_commit_check, "_git", git_then_another_fetch)

    result = build_commit_on_main(
        {"build_commit": checkout.off_main, "checkout": str(checkout.path)}
    )

    assert result.failures == (
        f"commit {checkout.off_main} is not in origin/main's history",
    )


@pytest.mark.parametrize(
    ("problem", "cause"),
    [
        pytest.param("no_remote", "(exit 128)", id="no_remote"),
        pytest.param("not_a_checkout", "(exit 128)", id="not_a_checkout"),
        pytest.param("no_git", "FileNotFoundError", id="no_git"),
    ],
)
def test_a_failed_fetch_blocks_as_absent_evidence(
    checkout, tmp_path, monkeypatch, problem, cause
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

    assert raised.value.reason.startswith("git could not fetch origin/main in ")
    assert cause in raised.value.reason


def test_a_malformed_commit_is_refused(checkout):
    result = build_commit_on_main(
        {"build_commit": "--upload-pack=evil", "checkout": str(checkout.path)}
    )

    assert not result.passed
    assert "not a full commit" in result.failures[0]
