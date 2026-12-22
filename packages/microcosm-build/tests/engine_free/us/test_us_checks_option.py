"""Each US build tool's ``--checks`` option (2.1 · 4).

``--checks`` is the one option that relaxes a US build's checks. It sets the
mode of the tool's check run (``microcosm.build.check_run``): ``enforce``, the
default, stops at the first stage that blocks, as every tool did before the
option; ``report`` records every stage and goes on, and the tool ends as it
ends today when everything is written; ``skip`` runs no entry and records the
part finished with no stages. The pool takes ``enforce`` and ``report`` only,
because its manifest records readiness from its checks' verdicts.

Each tool's case below drives the tool's own check-run fixture with one
failing ``release_blocking`` entry in each mode, and checks the exit code and
the files the tool writes. A case at ``enforce`` checks the result the tool
gives today.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable
from types import ModuleType

import pytest

from test_support.paths import paths_for

_TOOLS_DIRECTORY = paths_for("microcosm-build").repository / "tools"

#: Each tool: its module under ``tools/``, the function that builds or parses
#: its command line, and the modes its ``--checks`` takes.
_TOOLS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "base": ("build_us_puf_support_base", "_parse_args", ("enforce", "report", "skip")),
    "pool": ("build_us_multispine_pool", "_parser", ("enforce", "report")),
    "national": (
        "build_us_fiscal_refresh_release",
        "_parse_args",
        ("enforce", "report", "skip"),
    ),
    "local-area": (
        "build_us_acs_local_release",
        "_parse_args",
        ("enforce", "report", "skip"),
    ),
    "preflight": (
        "preflight_us_release_gates",
        "_parser",
        ("enforce", "report", "skip"),
    ),
}

_ALL_MODES = ("enforce", "report", "skip")


def _load_tool(module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"_checks_option_{module_name}", _TOOLS_DIRECTORY / f"{module_name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A tool's dataclasses look their module up by name while it loads.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _ParserBuiltError(Exception):
    """Carries the parser a tool built, out of its parse function."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__("parser built")
        self.parser = parser


def _tool_parser(tool: str, monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    """The tool's command-line parser, built as the tool builds it."""

    module_name, function_name, _ = _TOOLS[tool]
    module = _load_tool(module_name)

    def built(self, *args, **kwargs):
        raise _ParserBuiltError(self)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", built)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_known_args", built)
    try:
        returned = getattr(module, function_name)()
    except _ParserBuiltError as captured:
        return captured.parser
    assert isinstance(returned, argparse.ArgumentParser), tool
    return returned


@pytest.mark.parametrize("tool", list(_TOOLS))
def test_each_tool_declares_its_modes(tool, monkeypatch) -> None:
    parser = _tool_parser(tool, monkeypatch)
    actions = [
        action for action in parser._actions if "--checks" in action.option_strings
    ]
    assert len(actions) == 1, f"the {tool} tool declares no --checks"
    (action,) = actions
    assert tuple(action.choices) == _TOOLS[tool][2]
    assert action.default == "enforce"


# ---------------------------------------------------------------------------
# Each mode on each tool. Each tool's case registers itself with
# ``_mode_case`` in its own section below.
# ---------------------------------------------------------------------------

_MODE_CASES: dict[str, Callable[..., None]] = {}


def _mode_case(tool: str) -> Callable[[Callable[..., None]], Callable[..., None]]:
    def register(case: Callable[..., None]) -> Callable[..., None]:
        assert tool in _TOOLS and tool not in _MODE_CASES, tool
        _MODE_CASES[tool] = case
        return case

    return register


@pytest.mark.parametrize(
    ("tool", "mode"),
    [(tool, mode) for tool in _TOOLS for mode in _ALL_MODES],
)
def test_each_mode_on_each_tool(tool, mode, tmp_path, monkeypatch) -> None:
    """``mode`` on ``tool``'s check-run fixture with one failing
    ``release_blocking`` entry. A mode the tool doesn't take is refused by its
    parser."""

    if tool not in _MODE_CASES:
        pytest.fail(f"no case for the {tool} tool yet")
    _MODE_CASES[tool](mode, tmp_path, monkeypatch)


# ---------------------------------------------------------------------------
# base: tools/build_us_puf_support_base.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# pool: tools/build_us_multispine_pool.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# national: tools/build_us_fiscal_refresh_release.py
# ---------------------------------------------------------------------------

#: The national entry the case fails: one decided where it runs, before the
#: solve, so an enforcing build stops there without writing its H5.
_NATIONAL_FAILING_CHECK = "us_pregnancy_signal"
_NATIONAL_FAILING_ENTRY = "us_national_pregnancy"
_NATIONAL_FAILING_STAGE = "national.pregnancy"


def _national_build_exit(release: ModuleType, refusal: BaseException | None) -> int:
    """The exit code the tool, run as a script, gives a build that ends with
    ``refusal``: its ``_run_as_script`` around a ``main`` that raises it."""

    def main() -> None:
        if refusal is not None:
            raise refusal

    original = release.main
    release.main = main
    try:
        release._run_as_script()
    except SystemExit as exited:
        return int(exited.code)
    except BaseException:
        # Any other exception ends Python with exit status 1.
        return 1
    finally:
        release.main = original
    return 0


@_mode_case("national")
def _national_mode_case(mode, tmp_path, monkeypatch) -> None:
    from microcosm.build.check_run import SKIPPED_CHECK_LINE, StageBlockedError
    from test_support.microcosm_build.us_gate_shadow import (
        load_us_gate_tool,
        stand_in_gates,
    )
    from test_support.microcosm_build.us_national_gate_battery import (
        NATIONAL_END_STAGE,
        NATIONAL_PART,
        NATIONAL_TEST_RELEASE_ID,
        national_run_arguments,
        pass_national_stages_before,
        stage_evidence,
    )

    release = load_us_gate_tool(NATIONAL_PART)
    for handle in ("_ACTIVE_EMITTER", "_ACTIVE_PROGRESS", "_ACTIVE_DRY_RUN"):
        monkeypatch.setattr(release, handle, None, raising=False)
    stand_in_gates(
        monkeypatch, NATIONAL_PART, release, failing={_NATIONAL_FAILING_CHECK}
    )
    arguments = national_run_arguments(tmp_path / "out", checks=mode)
    release._close_national_check_run()
    check_run = release._open_national_check_run(
        arguments, release_id=NATIONAL_TEST_RELEASE_ID
    )
    try:
        assert check_run.mode == mode
        reached = pass_national_stages_before(
            release, _NATIONAL_FAILING_STAGE, arguments
        )
        if mode == "enforce":
            # The build stops where the entry runs: no H5, exit 1.
            with pytest.raises(StageBlockedError) as stopped:
                release._national_check(
                    _NATIONAL_FAILING_STAGE, stage_evidence(_NATIONAL_FAILING_STAGE)
                )
            assert stopped.value.blocking_gate_ids == (_NATIONAL_FAILING_ENTRY,)
            assert _national_build_exit(release, stopped.value) == 1
            part = _national_part(release, arguments)
            assert part["run"]["mode"] == "enforce"
            assert part["stopped_at"] == _NATIONAL_FAILING_STAGE
            return
        verdict = release._national_check(
            _NATIONAL_FAILING_STAGE, stage_evidence(_NATIONAL_FAILING_STAGE)
        )
        with pytest.MonkeyPatch.context() as stages_after:
            stand_in_gates(stages_after, NATIONAL_PART, release)
            pass_national_stages_before(
                release,
                NATIONAL_END_STAGE,
                arguments,
                skip={*reached, _NATIONAL_FAILING_STAGE},
            )
            failures = [
                *check_run.absent_evidence_lines(NATIONAL_END_STAGE),
                *release._reported_national_failures(),
            ]
            written_lines, blocked = release._decide_national_checks(
                stage_evidence(NATIONAL_END_STAGE)
            )
        assert written_lines == []
        part = _national_part(release, arguments)
        assert part["run"]["mode"] == mode
        assert part["finished"] is True
        assert part["stopped_at"] is None
        if mode == "report":
            # Every stage runs, so the build writes every file; its failure
            # joins the build's failures and the run names its block: exit 3.
            assert not verdict.passed
            assert failures == [
                f"[{_NATIONAL_FAILING_ENTRY}] {_NATIONAL_FAILING_CHECK}: stand-in."
            ]
            assert blocked is not None
            assert blocked.blocking_gate_ids == (_NATIONAL_FAILING_ENTRY,)
            refusal = release._BuildFailedReleaseGatesError(failures, blocked=blocked)
            assert _national_build_exit(release, refusal) == 3
            statuses = {stage["stage"]: stage["status"] for stage in part["stages"]}
            assert statuses[_NATIONAL_FAILING_STAGE] == "failed"
            assert {
                status
                for stage, status in statuses.items()
                if stage != _NATIONAL_FAILING_STAGE
            } == {"passed"}
        else:
            # No entry runs, so nothing fails and nothing blocks: exit 0, and
            # the build records that it skipped its checks.
            assert verdict.failures == (SKIPPED_CHECK_LINE,)
            assert failures == []
            assert blocked is None
            assert _national_build_exit(release, None) == 0
            assert part["stages"] == []
            # The record's settings are the build's arguments of these names.
            assert "checks" in release.US_BUILD_RECORD_SETTINGS
            assert arguments.checks == "skip"
    finally:
        release._close_national_check_run()


def _national_part(release: ModuleType, arguments: argparse.Namespace) -> dict:
    """The national part's record in the results file the run wrote,
    validated against the results schema."""

    import json

    from microcosm.diagnostics.check_results import CheckResultsV1

    document = json.loads(release._national_check_results_path(arguments).read_text())
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    return part


# ---------------------------------------------------------------------------
# local-area: tools/build_us_acs_local_release.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# preflight: tools/preflight_us_release_gates.py
# ---------------------------------------------------------------------------

#: The preflight check the case fails. The preflight opens no check run of
#: its own until 2.1 · 3; its case drives the tool's ``main`` with this check
#: standing in as failed and the others as passed.
_PREFLIGHT_FAILING_CHECK = "capital_gains_tail_presence"


@_mode_case("preflight")
def _preflight_mode_case(mode, tmp_path, monkeypatch) -> None:
    import json
    from types import SimpleNamespace

    import numpy as np

    from microcosm.build.us_runtime import release_gate_preflight
    from microcosm.build.us_runtime.spm_composition import CheckResult

    tool = _load_tool("preflight_us_release_gates")
    loaded: list[str] = []

    def load_base(path, *, checks_mode):
        loaded.append(checks_mode)
        return SimpleNamespace(n=lambda entity: 1), None, None

    def stand_in(name: str, status: str) -> Callable[..., CheckResult]:
        return lambda *args, **kwargs: CheckResult(
            name=name,
            status=status,
            summary="stand-in",
            failures=("stand-in failure",) if status == "FAIL" else (),
        )

    monkeypatch.setattr(release_gate_preflight, "_load_preflight_base", load_base)
    monkeypatch.setattr(
        release_gate_preflight,
        "check_capital_gains_tail_presence",
        stand_in(_PREFLIGHT_FAILING_CHECK, "FAIL"),
    )
    monkeypatch.setattr(
        release_gate_preflight,
        "check_smoke_probe_support",
        stand_in("smoke_probe_support", "PASS"),
    )
    monkeypatch.setattr(
        release_gate_preflight,
        "check_spm_composition",
        stand_in("spm_composition", "PASS"),
    )
    monkeypatch.setattr(
        release_gate_preflight,
        "selected_household_ids",
        lambda frame, mask: np.array([1]),
    )
    report_path = tmp_path / "preflight.json"

    exit_code = tool.main(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--new-lineage",
            "--checks",
            mode,
            "--json-out",
            str(report_path),
        ]
    )

    payload = json.loads(report_path.read_text())
    statuses = {check["name"]: check["status"] for check in payload["checks"]}
    assert payload["inputs"]["checks"] == mode
    if mode == "skip":
        # Nothing is loaded or graded, and the run exits 0.
        assert loaded == []
        assert exit_code == 0
        assert set(statuses.values()) == {"SKIPPED"}
        return
    # Both grade every check and exit 1 on the failure; they differ only in
    # the pool they read (test_us_release_gate_preflight.py).
    assert loaded == [mode]
    assert exit_code == 1
    assert statuses[_PREFLIGHT_FAILING_CHECK] == "FAIL"
