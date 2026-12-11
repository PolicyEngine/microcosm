"""Write what one pytest process collected and how each of its tests ended.

CI splits the engine-free, engine-us and engine-uk jobs into shards
(``tools/ci_test_plan.py``). Each leg passes ``--shard-report <path>``, and a
check job reads every leg's reports: it fails unless each test file ran in
exactly one shard and every test a shard collected finished there
(``python3 tools/ci_test_plan.py check-shards``).

A report is a JSON object:

- ``schema_version``: the layout's version, 1;
- ``python_version``: the interpreter's major and minor version, as ``3.13``;
- ``collected``: the node ID of each test pytest collected, after
  deselection;
- ``tests``: for each node ID that reported a phase, the outcome of each
  phase (``setup``, ``call`` and ``teardown``: ``passed``, ``failed`` or
  ``skipped``) and the seconds the phases took together;
- ``skipped_at_collection``: the node ID of each module, or other collector,
  that pytest skipped while collecting it, such as a test module that calls
  ``pytest.skip(..., allow_module_level=True)`` or ``pytest.importorskip`` for
  a package the environment lacks. Such a module's tests appear in neither
  ``collected`` nor ``tests``.

With pytest-xdist the main process writes the report. Its workers collect
the tests, and each sends the node IDs it collected (every worker collects the
same ones), each collector it skipped, and its tests' results to the main
process.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

OPTION = "--shard-report"
SCHEMA_VERSION = 1
_PLUGIN_NAME = "shard-report"


class ShardReport:
    """Record the tests one pytest process collected and how each ended."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.collected: list[str] | None = None
        self.tests: dict[str, dict[str, Any]] = {}
        # A dict keeps the order the skips arrived in and names each collector
        # once, however many xdist workers skipped it.
        self.skipped_at_collection: dict[str, None] = {}

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.skipped_at_collection[report.nodeid] = None

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        if session.items:
            self.collected = [item.nodeid for item in session.items]

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(
        self, node: object, ids: list[str]
    ) -> None:
        if not self.collected:
            self.collected = list(ids)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        entry = self.tests.setdefault(report.nodeid, {"phases": {}, "seconds": 0.0})
        entry["phases"][report.when] = report.outcome
        entry["seconds"] += report.duration

    def pytest_sessionfinish(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "python_version": (
                        f"{sys.version_info.major}.{sys.version_info.minor}"
                    ),
                    "collected": self.collected or [],
                    "tests": self.tests,
                    "skipped_at_collection": list(self.skipped_at_collection),
                },
                indent=1,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        OPTION,
        metavar="PATH",
        default=None,
        help=(
            "write the tests this process collected, and each test's phase "
            "outcomes and seconds, to PATH as JSON"
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    path = config.getoption(OPTION)
    # An xdist worker sends its results to the main process, which writes.
    if path is None or hasattr(config, "workerinput"):
        return
    report = ShardReport(config.invocation_params.dir / path)
    config.pluginmanager.register(report, _PLUGIN_NAME)
