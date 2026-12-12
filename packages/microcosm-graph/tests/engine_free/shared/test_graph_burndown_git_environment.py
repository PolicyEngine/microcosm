"""A caller's Git checkout must not redirect the graph acceptance check."""

import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from test_support.git_repositories import (
    NO_BACKGROUND_MAINTENANCE,
    NO_BACKGROUND_MAINTENANCE_ENV,
)
from test_support.microcosm_graph.graph_acceptance_burndown import (
    ONE_RED_PROPERTY,
    TWO_RED_PROPERTIES,
    _repository,
    _run,
)
from tools import graph_acceptance_burndown as burndown


def test_verify_uses_its_own_baseline_with_foreign_git_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "test_acceptance_a.py"
    root = _repository(tmp_path, {name: ONE_RED_PROPERTY})
    other = _repository(tmp_path / "other", {name: TWO_RED_PROPERTIES})
    (root / burndown.SUITE_ROOT / name).write_text(TWO_RED_PROPERTIES)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))

    result = _run(root, "--verify")

    assert result.returncode == 1
    assert "1 -> 2" in result.stdout
    assert "re-reds 1 property: A3" in result.stdout
    assert "verification=failed" in result.stdout


def test_verify_uses_its_own_suite_with_foreign_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "test_acceptance_a.py"
    root = _repository(tmp_path, {name: TWO_RED_PROPERTIES})
    other = _repository(tmp_path / "other", {"test_acceptance_b.py": ONE_RED_PROPERTY})
    (root / burndown.SUITE_ROOT / name).write_text(ONE_RED_PROPERTY)
    monkeypatch.setattr(burndown, "ROOT", root)
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))

    result = _run(root, "--verify")

    assert result.returncode == 0
    assert "2 -> 1" in result.stdout
    assert "verification=ok" in result.stdout
    # counts() skips missing files, so the verdict alone cannot expose the foreign index.
    assert burndown.suite_files() == (str(burndown.SUITE_ROOT / name),)


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *NO_BACKGROUND_MAINTENANCE, *args], cwd=root, text=True
    ).strip()


def test_fetch_baseline_updates_only_the_tools_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _repository(tmp_path, {"test_acceptance_a.py": ONE_RED_PROPERTY})
    root, other = tmp_path / "root", tmp_path / "other"
    for checkout in (root, other):
        checkout.mkdir()
        _git(checkout, "init", "-q", "-b", "main")
        _git(checkout, "remote", "add", "origin", str(origin))
    before = _git(other, "for-each-ref")

    with monkeypatch.context() as caller:
        caller.setattr(burndown, "ROOT", root)
        caller.setenv("GIT_DIR", str(other / ".git"))
        for key, value in NO_BACKGROUND_MAINTENANCE_ENV.items():
            caller.setenv(key, value)
        assert burndown.fetch_baseline(burndown.BASELINE_REF)

    assert _git(other, "for-each-ref") == before
    assert _git(root, "rev-parse", burndown.BASELINE_REF) == _git(
        origin, "rev-parse", "HEAD"
    )


def test_git_child_keeps_configuration_without_changing_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repository(tmp_path, {"test_acceptance_a.py": ONE_RED_PROPERTY})
    monkeypatch.setattr(burndown, "ROOT", root)
    preserved = {
        **NO_BACKGROUND_MAINTENANCE_ENV,
        "GIT_CONFIG_PARAMETERS": "'color.ui=false'",
        "BURNDOWN_TEST": "keep",
    }
    local = {"GIT_WORK_TREE", "GIT_QUARANTINE_PATH"}
    for key, value in preserved.items():
        monkeypatch.setenv(key, value)
    for key in local:
        monkeypatch.setenv(key, str(tmp_path))
    before = os.environ.copy()

    with patch.object(subprocess, "run", wraps=subprocess.run) as run:
        burndown.baseline_suite_files(burndown.BASELINE_REF)

    child = run.call_args.kwargs["env"]
    assert local.isdisjoint(child.keys())
    assert all(child.get(key) == value for key, value in preserved.items())
    unchanged = before == os.environ
    assert unchanged


@pytest.mark.parametrize("error", [OSError(), subprocess.CalledProcessError(1, "git")])
def test_failed_git_variable_lookup_keeps_the_inherited_environment(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setenv("GIT_DIR", "inherited")
    before = os.environ.copy()
    burndown._git_repository_variables.cache_clear()
    with patch.object(subprocess, "run", side_effect=error):
        child = burndown._git_environment()

    unchanged = child == before == os.environ
    assert unchanged
