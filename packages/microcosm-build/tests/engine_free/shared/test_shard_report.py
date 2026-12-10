"""``--shard-report``: what one pytest process writes for the CI shard check.

Each check runs its own pytest session in a subprocess.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_support import shard_report
from test_support.paths import paths_for
from test_support.shard_report import OPTION
from tools import ci_test_plan

pytest_plugins = ["pytester"]

_ROOT = paths_for("microcosm-build").repository
_PLUGIN = "test_support.shard_report"
_TESTS = """
import pytest

def test_passes():
    pass

def test_fails():
    assert False

@pytest.mark.skip(reason="not here")
def test_skipped():
    pass

@pytest.mark.xfail(strict=True)
def test_expected_failure():
    assert False

@pytest.mark.parametrize("value", [1, 2])
def test_each(value):
    pass

def test_left_out():
    pass
"""
_RAN = (
    "test_mixed.py::test_passes",
    "test_mixed.py::test_fails",
    "test_mixed.py::test_skipped",
    "test_mixed.py::test_expected_failure",
    "test_mixed.py::test_each[1]",
    "test_mixed.py::test_each[2]",
)


@pytest.fixture
def run_session(pytester, monkeypatch):
    """Run the mixed test file in a subprocess, leaving ``test_left_out`` out."""

    monkeypatch.setenv("PYTHONPATH", str(_ROOT))
    pytester.makepyfile(test_mixed=_TESTS)

    def run(*arguments: str):
        return pytester.runpytest_subprocess(
            "-p", _PLUGIN, "-p", "no:cacheprovider", "-k", "not left_out", *arguments
        )

    return run


@pytest.mark.parametrize(
    "arguments", [(), ("-n", "2")], ids=["one process", "two xdist workers"]
)
def test_the_report_holds_each_collected_test_and_how_its_phases_ended(
    pytester, run_session, arguments: tuple[str, ...]
) -> None:
    result = run_session(OPTION, "reports/mixed.json", *arguments)
    report = json.loads((pytester.path / "reports" / "mixed.json").read_text())
    tests = report["tests"]

    # The report's collected tests show that test_left_out was deselected; the
    # summary of a run with xdist workers does not count it.
    result.assert_outcomes(passed=3, failed=1, skipped=1, xfailed=1)
    assert sorted(report["collected"]) == sorted(_RAN)
    assert sorted(tests) == sorted(_RAN)
    assert tests["test_mixed.py::test_passes"]["phases"] == {
        "setup": "passed",
        "call": "passed",
        "teardown": "passed",
    }
    assert tests["test_mixed.py::test_fails"]["phases"]["call"] == "failed"
    assert tests["test_mixed.py::test_skipped"]["phases"] == {
        "setup": "skipped",
        "teardown": "passed",
    }
    assert tests["test_mixed.py::test_expected_failure"]["phases"]["call"] == "skipped"
    assert all(entry["seconds"] >= 0 for entry in tests.values())
    assert report["python_version"] == (
        f"{sys.version_info.major}.{sys.version_info.minor}"
    )
    # The layout the shard check reads.
    assert ci_test_plan._shard_report_problem(report) is None


def test_without_the_option_no_report_is_written(pytester, run_session) -> None:
    run_session().assert_outcomes(
        passed=3, failed=1, skipped=1, xfailed=1, deselected=1
    )

    assert not (pytester.path / "reports").exists()
    assert [path.name for path in pytester.path.rglob("*.json")] == []


class _Configuration:
    """The parts of a pytest configuration ``pytest_configure`` reads."""

    def __init__(self, *, worker: bool) -> None:
        if worker:
            self.workerinput: dict[str, object] = {}
        self.registered: list[str] = []
        self.pluginmanager = SimpleNamespace(
            register=lambda plugin, name: self.registered.append(name)
        )
        self.invocation_params = SimpleNamespace(dir=Path("/checkout"))

    def getoption(self, name: str) -> str:
        assert name == OPTION
        return "reports/mixed.json"


def test_only_the_main_process_writes_the_report() -> None:
    """An xdist worker sends its results to the main process, so only the
    main process registers the writer, and workers never race it for the
    file."""

    main, worker = _Configuration(worker=False), _Configuration(worker=True)

    shard_report.pytest_configure(main)
    shard_report.pytest_configure(worker)

    assert main.registered == ["shard-report"]
    assert worker.registered == []
