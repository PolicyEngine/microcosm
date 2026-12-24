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
import json
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.us_base_check_places import run_step_stages
from test_support.microcosm_build.us_local_check_places import (
    run_place,
    step_stages,
)
from test_support.microcosm_build.us_tool_checks import (
    load_us_gate_tool,
    stand_in_gates,
)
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


def _exit_code(run: Callable[..., object], *arguments: object) -> int:
    """The exit code of a process that runs ``run(*arguments)``: 0 when it
    returns, and a ``SystemExit`` message exits 1, as Python exits."""

    try:
        run(*arguments)
    except SystemExit as exited:
        if exited.code is None:
            return 0
        return exited.code if isinstance(exited.code, int) else 1
    return 0


def _validated_part(path: Path) -> dict:
    """The one part a check results file holds, once the file validates
    against ``CheckResultsV1``."""

    document = json.loads(path.read_text())
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    return part


def _failed_stages(part: dict) -> list[str]:
    return [stage["stage"] for stage in part["stages"] if stage["status"] == "failed"]


def _outcome(part: dict, entry_id: str) -> dict:
    (row,) = [
        outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
        if outcome["entry"] == entry_id
    ]
    return row


# ---------------------------------------------------------------------------
# base: tools/build_us_puf_support_base.py
# ---------------------------------------------------------------------------

#: The failing entry of the base case, which the
#: ``prior_year_income_post_clone`` step runs, and its check.
_BASE_FAILING_ENTRY = "us_base_qbi_inputs"
_BASE_FAILING_CHECK = "us_qbi_inputs_signal"
_BASE_FAILING_STAGE = "base.qbi_inputs"


def _base_step_arguments(base, root: Path, mode: str, step: str):
    """A checkpointed base build's arguments for ``step``, as its parent
    passes them to the step's process, parsed by the tool."""

    puf = root / "puf.h5"
    puf.write_bytes(b"puf")
    return base._parse_args(
        [
            "--base-h5",
            str(root / "base.h5"),
            "--puf-h5",
            str(puf),
            "--out",
            str(root / "out"),
            "--without-block-ladder",
            "--stage",
            step,
            "--checkpoint-dir",
            str(root / "checkpoints"),
            "--checks",
            mode,
        ]
    )


def _run_base_build(base, root: Path, mode: str, monkeypatch) -> int:
    """Run each step of a checkpointed base build in a check run of its own,
    as the step's process does, and return the build's exit code: the first
    step that exits ends the build.

    The steps before ``final_export`` run their stages through the base
    check-run fixture and save them. ``final_export`` runs the tool's own
    ``_run_outer_step``, which finishes the check run and then exports; the
    export is a stand-in that writes the base H5 and its summary JSON where
    the tool writes them, and the step reads no checkpoint.
    """

    def export(args, frame, stage_metadata):
        out_dir = args.out.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        output_h5 = out_dir / base._dataset_filename(args.target_year)
        output_h5.write_bytes(b"base h5")
        summary = out_dir / base._summary_filename(args.target_year)
        summary.write_text("{}")
        return {"output_h5": str(output_h5), "summary_path": str(summary)}

    monkeypatch.setattr(base, "_export_staged_result", export)
    monkeypatch.setattr(
        base, "profile_stage", lambda stage, checkpoint_dir: nullcontext()
    )
    monkeypatch.setattr(
        base,
        "_predecessor_checkpoint",
        lambda args, runtime, carried: SimpleNamespace(frame=None, identity=None),
    )
    monkeypatch.setattr(
        base, "_link_all_stage_checkpoint", lambda checkpoint_dir, source: None
    )
    completed: list[str] = []

    def run_build() -> None:
        first = _base_step_arguments(base, root, mode, "source_construction")
        for step in base._pipeline_steps_for(first):
            args = _base_step_arguments(base, root, mode, step)
            if step == "final_export":
                runtime = SimpleNamespace(
                    context=SimpleNamespace(completed=tuple(completed)),
                    metadata={},
                    complete_without_frame=lambda stage, metadata: root / "frame.h5",
                )
                base._run_outer_step(args, runtime)
            else:
                with base._step_check_run(args, tuple(completed)) as check_run:
                    run_step_stages(base, args, step)
                    check_run.save()
            completed.append(step)

    return _exit_code(run_build)


@_mode_case("base")
def _base_case(mode, tmp_path, monkeypatch) -> None:
    base = load_us_gate_tool("base")
    stand_in_gates(monkeypatch, "base", base, failing={_BASE_FAILING_CHECK})
    exit_code = _run_base_build(base, tmp_path, mode, monkeypatch)
    final = _base_step_arguments(base, tmp_path, mode, "final_export")
    written = [
        final.out / base._dataset_filename(final.target_year),
        final.out / base._summary_filename(final.target_year),
    ]
    part = _validated_part(base._check_results_path(final))
    for saved in (tmp_path / "checkpoints").glob("check_results/*.json"):
        _validated_part(saved)
    assert part["run"]["mode"] == mode
    if mode == "enforce":
        # As before --checks: the step stops the build, and no base is written.
        assert exit_code == 1
        assert not any(path.exists() for path in written)
        assert part["stopped_at"] == _BASE_FAILING_STAGE
        assert _outcome(part, _BASE_FAILING_ENTRY)["blocking"] is True
        return
    assert exit_code == 0
    assert all(path.exists() for path in written)
    assert (part["finished"], part["stopped_at"]) == (True, None)
    if mode == "report":
        assert _failed_stages(part) == [_BASE_FAILING_STAGE]
        assert _outcome(part, _BASE_FAILING_ENTRY)["blocking"] is True
    else:
        assert part["stages"] == []
        # A skipped run saves no step's stages.
        assert not list((tmp_path / "checkpoints").glob("check_results/*.json"))


# ---------------------------------------------------------------------------
# pool: tools/build_us_multispine_pool.py
# ---------------------------------------------------------------------------

#: The pool's failing entry and its stage: the hours-worked check, which the
#: pre-clone preparation runs, and the name the pool's records give it.
_POOL_FAILING_ENTRY = "us_pool_hours_worked"
_POOL_FAILING_STAGE = "pool.hours_worked"
_POOL_FAILING_RECORD = "hours_worked_signal"


@_mode_case("pool")
def _pool_mode_case(mode, tmp_path, monkeypatch) -> None:
    """The pool's run in the mode its command line names, through the
    pre-clone preparation on spines whose hours fail the check. ``enforce``
    stops there, as before ``--checks``; ``report`` goes on, its receipt
    records the failed verdict, and the verdict is among those that mark the
    pool not ready at its end. The pool refuses ``skip``."""

    from microcosm.build.check_run import StageBlockedError
    from test_support.microcosm_build import us_multispine_pool as pool_fixtures
    from test_support.microcosm_build.us_multispine_pool_tool import (
        _stacked_main_argv,
    )

    pool = load_us_gate_tool("pool")
    argv = [*_stacked_main_argv(tmp_path), "--checks", mode]
    if mode == "skip":
        # argparse refuses a choice the option doesn't take.
        assert _exit_code(pool._parse_arguments, argv) == 2
        return
    args = pool._parse_arguments(argv)
    assembled = pool_fixtures.assembled_with_implausible_hours()
    try:
        checks = pool._open_pool_check_run(
            args,
            checkpoint_root=tmp_path / "checkpoints",
            resumed_from=None,
            conditions={"location_rule_block_v1": False, "legacy_two_spine": False},
            reduced_build=None,
        )
        if mode == "enforce":
            # As before --checks: the stage stops the build.
            with pytest.raises(StageBlockedError):
                pool._prepare_pool_clone_inputs(
                    assembled,
                    acs_rent_donor=pool_fixtures._rent_donor(),
                    acs_bedroom_donor=None,
                )
            failed: tuple = ()
        else:
            prepared = pool._prepare_pool_clone_inputs(
                assembled,
                acs_rent_donor=pool_fixtures._rent_donor(),
                acs_bedroom_donor=None,
            )
            (hours_receipt,) = (
                receipt["kernel_receipt"]["hours_worked_signal_gate"]
                for receipt in prepared.receipt["suboperators"]
                if receipt["family"] == "hours_worked"
            )
            assert hours_receipt["passed"] is False
            assert hours_receipt["failures"]
            checks.run.finish()
            failed = pool._report_run_failed_verdicts(checks.run, held=())
    finally:
        pool._POOL_CHECK_RUN_CONTEXT.close()

    part = _validated_part(pool._pool_check_results_path(args))
    assert part["run"]["mode"] == mode
    assert _failed_stages(part) == [_POOL_FAILING_STAGE]
    assert _outcome(part, _POOL_FAILING_ENTRY)["blocking"] is True
    if mode == "enforce":
        assert part["stopped_at"] == _POOL_FAILING_STAGE
        return
    assert (part["finished"], part["stopped_at"]) == (True, None)
    assert [verdict.name for verdict in failed] == [_POOL_FAILING_RECORD]
    assert not any(verdict.passed for verdict in failed)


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
    from test_support.microcosm_build.us_national_gate_battery import (
        NATIONAL_END_STAGE,
        NATIONAL_PART,
        NATIONAL_TEST_RELEASE_ID,
        national_run_arguments,
        pass_national_stages_before,
        stage_evidence,
    )
    from test_support.microcosm_build.us_tool_checks import (
        load_us_gate_tool,
        stand_in_gates,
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

#: The failing entry of the local-area case, which finalize runs, and its
#: check, which has the entry's name.
_LOCAL_FAILING_ENTRY = "us_local_esi_premiums_anchor"
_LOCAL_FAILING_STAGE = "local.esi_premiums_anchor"
_LOCAL_STEPS = ("materialize", "calibrate", "finalize", "package")


def _local_step_arguments(acs, root: Path, mode: str, step: str):
    """The local-area tool's arguments for one ``--stage``, parsed by the
    tool, on a full staging run."""

    staging = root / "staging.h5"
    staging.write_bytes(b"staging")
    staging.with_suffix(".summary.json").write_text(
        json.dumps({"orchestration": {"max_households": None}})
    )
    stage_arguments = {
        "materialize": ["--feed", str(root / "feed.json")],
        "package": ["--out", str(root / "release")],
    }.get(step, [])
    return acs._parse_args(
        [
            "--stage",
            step,
            "--staging-h5",
            str(staging),
            "--checkpoint-dir",
            str(root / "checkpoints"),
            "--out-h5",
            str(root / "out.h5"),
            *stage_arguments,
            "--checks",
            mode,
        ]
    )


def _run_local_step(acs, args, step: str) -> None:
    """Run ``step``'s places through the tool's own step decorator, as the
    tool's step does: finalize decides its stages together, package finishes
    the part, and every other step saves its stages when it returns."""

    def places(args) -> None:
        results: list = []
        for stage in step_stages(step, acs._local_gate_conditions(args)):
            run_place(acs, step, stage, results)
        if step == "finalize":
            acs._decide_finalize_stages(hint="finalize: see gate_summary.json.")
        if step == "package":
            acs._finish_check_run()

    acs._local_gate_stage(step)(places)(args)


@_mode_case("local-area")
def _local_area_case(mode, tmp_path, monkeypatch) -> None:
    """Each step's exit code and the check results each step writes.

    What finalize and package write in each mode (the summary that is not
    simulation_ready, ``gate_summary.json`` and the release directory) is tested
    on the tool's finalize and package fixtures, in
    ``test_us_acs_local_release_tool.py``
    (``test_each_checks_mode_through_finalize_and_package``)."""

    acs = load_us_gate_tool("local")
    stand_in_gates(monkeypatch, "local", acs, failing={_LOCAL_FAILING_ENTRY})
    exit_codes = {}
    for step in _LOCAL_STEPS:
        args = _local_step_arguments(acs, tmp_path, mode, step)
        exit_codes[step] = _exit_code(_run_local_step, acs, args, step)
        if exit_codes[step]:
            break
    saved = sorted((tmp_path / "checkpoints").glob("check_results/*.json"))
    for path in saved:
        assert _validated_part(path)["run"]["mode"] == mode
    part = _validated_part(acs._local_check_results_path(args))
    assert part["run"]["mode"] == mode
    if mode == "enforce":
        # As before --checks: finalize stops, and package does not run.
        assert exit_codes == {"materialize": 0, "calibrate": 0, "finalize": 1}
        assert part["stopped_at"] == _LOCAL_FAILING_STAGE
        assert _outcome(part, _LOCAL_FAILING_ENTRY)["blocking"] is True
        return
    assert exit_codes == dict.fromkeys(_LOCAL_STEPS, 0)
    assert (part["finished"], part["stopped_at"]) == (True, None)
    if mode == "report":
        assert [path.stem for path in saved] == ["calibrate", "finalize", "materialize"]
        assert _failed_stages(part) == [_LOCAL_FAILING_STAGE]
        assert _outcome(part, _LOCAL_FAILING_ENTRY)["blocking"] is True
    else:
        assert saved == []
        assert part["stages"] == []


# ---------------------------------------------------------------------------
# preflight: tools/preflight_us_release_gates.py
# ---------------------------------------------------------------------------

#: The preflight check the case fails, its entry and the part's one stage.
#: The case drives the tool's ``main`` with this check standing in as failed
#: and the others as passed.
_PREFLIGHT_FAILING_CHECK = "capital_gains_tail_presence"
_PREFLIGHT_FAILING_ENTRY = "us_preflight_capital_gains_tail"
_PREFLIGHT_STAGE = "release_check_preflight.inputs"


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
    # The part's results file, which the tool writes beside its report.
    part = _validated_part(tmp_path / "preflight.check_results.json")
    assert part["run"]["mode"] == mode
    if mode == "skip":
        # Nothing is loaded or graded, the part is finished with no stages,
        # and the run exits 0.
        assert loaded == []
        assert exit_code == 0
        assert set(statuses.values()) == {"SKIPPED"}
        assert (part["finished"], part["stopped_at"]) == (True, None)
        assert part["stages"] == []
        return
    # Both grade every check and exit 1 on the failure; they differ only in
    # the pool they read (test_us_release_gate_preflight.py) and in where
    # the part's run ends.
    assert loaded == [mode]
    assert exit_code == 1
    assert statuses[_PREFLIGHT_FAILING_CHECK] == "FAIL"
    assert _failed_stages(part) == [_PREFLIGHT_STAGE]
    assert _outcome(part, _PREFLIGHT_FAILING_ENTRY)["blocking"] is True
    if mode == "enforce":
        assert part["stopped_at"] == _PREFLIGHT_STAGE
    else:
        assert (part["finished"], part["stopped_at"]) == (True, None)
