"""The national release runs the gate battery in shadow (microcosm#1585 item 11).

``tools/build_us_fiscal_refresh_release.py`` arms the ``us_national`` scope
once the release id is known and finishes it in ``main``: after a finished
build (a verdict difference then fails it), at a dry run's deliberate stop
(which never fails it), or with today's exception. These tests drive those
seams with stand-in gates; no release is built.
"""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from microcosm.build import GateResult
from microcosm.build.gate_battery import EvidenceContext, GateStatus
from microcosm.build.us_runtime.battery_bindings import (
    FRAME,
    us_flag_overrides,
)
from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest
from microcosm.build.us_runtime.gate_shadow import (
    GATE_BATTERY_SHADOW_DIRECTORY,
    US_GATE_SHADOW_SWITCH,
    LegacyVerdict,
    current_gate_shadow,
    shadow_file_paths,
    shadow_value,
)
from test_support.microcosm_build.us_gate_shadow import (
    arm_us_tool_gate_shadows,
    load_us_gate_tool,
    require_scope_checks,
    scope_check_specs,
)


@pytest.fixture(autouse=True)
def _tool_shadows_on(monkeypatch) -> None:
    arm_us_tool_gate_shadows(monkeypatch)


@pytest.fixture
def release(monkeypatch):
    module = load_us_gate_tool("us_national")
    monkeypatch.setattr(module, "_ACTIVE_EMITTER", None, raising=False)
    monkeypatch.setattr(module, "_ACTIVE_PROGRESS", None, raising=False)
    yield module
    module._finish_national_gate_shadow(stopped_at="test teardown")


def _args(tmp_path, **overrides):
    values = {
        "out": tmp_path / "out",
        "dry_run_gates_report": None,
        "allow_input_mass_drift": False,
        "allow_ecps_parity_gaps": False,
        "allow_input_coverage_gaps": False,
        "allow_esi_premium_gaps": False,
        "allow_unpinned_feed": False,
        "allow_qrf_tail_concentration": False,
        "evidence_release": False,
        "input_mass_relative_tolerance": 0.5,
        "input_mass_minimum_reference_total": 1e9,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _specs():
    return scope_check_specs("us_national")


def _target(release, reference):
    namespace, _, name = reference.partition(":")
    if namespace == "tool":
        return vars(release), name
    return vars(importlib.import_module(namespace)), name


_VERDICTS = {
    "result": LegacyVerdict.from_result,
    "receipt": lambda value: LegacyVerdict.from_failures(()),
    "failures": LegacyVerdict.from_failures,
    "failures_and_details": lambda value: LegacyVerdict.from_failures(value[0]),
    "result_and_details": lambda value: LegacyVerdict.from_result(value[0]),
    "failure_or_none": lambda value: LegacyVerdict.from_failures(
        [] if value is None else [value]
    ),
    "mapping": lambda value: LegacyVerdict.from_failures(
        () if value["passed"] else value["failures"]
    ),
}


def _stand_in_gates(monkeypatch, release, *, failing=()):
    """Every national gate the bindings call, standing in with a verdict."""

    require_scope_checks("us_national", failing)
    for spec in _specs().values():
        target, name = _target(release, spec.gate)
        failed = spec.check in failing
        result = (
            GateResult(
                name=spec.legacy_name,
                passed=False,
                failures=(f"{spec.check}: stand-in.",),
            )
            if failed
            else GateResult(name=spec.legacy_name, passed=True)
        )
        lines = list(result.failures)
        value = {
            "result": result,
            "receipt": {"passed": True},
            "failures": lines,
            "failures_and_details": (lines, {}),
            "result_and_details": (result, {}),
            "failure_or_none": lines[0] if lines else None,
        }[spec.returns]
        monkeypatch.setitem(target, name, lambda *a, _value=value, **k: _value)


def _observe_every_entry(release, *, legacy_override=None):
    specs = _specs()
    for entry in us_scoped_gate_manifest("us_national").gates:
        spec = specs[entry.gate]
        target, name = _target(release, spec.gate)
        evidence = EvidenceContext(
            frame=object() if spec.needs_frame else None,
            artifacts={key: object() for key in spec.artifact_keys},
        )
        today = (legacy_override or {}).get(entry.id) or (
            lambda target=target, name=name, spec=spec, evidence=evidence: target[name](
                *(
                    evidence.frame if source == FRAME else evidence.artifacts[source]
                    for source in spec.positional
                )
            )
        )
        shadow_value(
            entry.id,
            today,
            evidence,
            verdict=_VERDICTS[spec.returns],
            refusals=spec.refusals,
        )


def _comparison(directory):
    _, comparison = shadow_file_paths(directory, "us_national")
    return json.loads(comparison.read_text())


def test_main_finishes_the_shadow_a_build_armed(tmp_path, monkeypatch, release):
    args = _args(tmp_path)
    _stand_in_gates(monkeypatch, release)

    def build(argv):
        release._start_national_gate_shadow(args, release_id="microcosm-us-test")
        _observe_every_entry(release)
        return None

    monkeypatch.setattr(release, "_main", build)
    release.main([])
    payload = _comparison(release._national_gate_shadow_directory(args))
    assert payload["run_completed"] is True
    assert payload["verdict_difference"] is False
    assert payload["phases_recorded"] == ["preflight", "assembled", "terminal"]
    assert payload["release_id"] == "microcosm-us-test"


def test_a_build_keeps_its_shadow_files_beside_its_outputs(tmp_path, release) -> None:
    # A build has no tier (microcosm#1585 item 11), so its shadow is kept
    # once, beside its outputs, as the other US tools keep theirs.
    shadow = release._national_gate_shadow_directory(_args(tmp_path))
    assert shadow == (tmp_path / "out").resolve() / GATE_BATTERY_SHADOW_DIRECTORY


def test_a_verdict_difference_is_recorded_without_failing_a_finished_build(
    tmp_path, monkeypatch, release, capsys
):
    args = _args(tmp_path)
    _stand_in_gates(monkeypatch, release, failing={"us_pregnancy_signal"})
    passing = GateResult(name="pregnancy_signal", passed=True)

    def build(argv):
        release._start_national_gate_shadow(args, release_id="microcosm-us-test")
        _observe_every_entry(
            release, legacy_override={"us_national_pregnancy": lambda: passing}
        )
        return None

    monkeypatch.setattr(release, "_main", build)
    # Today's gates still decide: main returns as the build left it.
    release.main([])
    payload = _comparison(release._national_gate_shadow_directory(args))
    assert payload["run_completed"] is True
    assert payload["verdict_difference"] is True
    assert [row["id"] for row in payload["differences"]] == ["us_national_pregnancy"]
    assert "scope 'us_national' disagrees with today's gates" in capsys.readouterr().err


class _Recorder:
    """A stand-in staging run or emitter that records each outcome it is told.

    It closes on its first outcome, as the build's emitter does, and a
    staging run hands its outcome to the emitter it reports to, as
    ``_BuildProgress`` does.
    """

    def __init__(self, emitter: _Recorder | None = None) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.available = True
        self._emitter = emitter

    def complete(self) -> None:
        self.calls.append(("complete", None))
        self.available = False
        if self._emitter is not None:
            self._emitter.complete()

    def fail(self, error: BaseException, **_: object) -> None:
        self.calls.append(("fail", type(error).__name__))
        self.available = False
        if self._emitter is not None:
            self._emitter.fail(error)


@pytest.mark.parametrize("difference", [False, True])
def test_a_finished_builds_staging_run_keeps_the_outcome_it_recorded(
    tmp_path, monkeypatch, release, difference
):
    # Review of #1635: _main completes a finished build's staging run, and
    # with it the emitter, before main finishes the shadow. A difference is
    # then recorded without changing the exit: neither record is rewritten,
    # and each records one outcome.
    args = _args(tmp_path)
    _stand_in_gates(
        monkeypatch, release, failing={"us_pregnancy_signal"} if difference else ()
    )
    passing = GateResult(name="pregnancy_signal", passed=True)
    emitter = _Recorder()
    progress = _Recorder(emitter)
    monkeypatch.setattr(release, "_ACTIVE_EMITTER", emitter)

    def build(argv):
        release._start_national_gate_shadow(args, release_id="microcosm-us-test")
        _observe_every_entry(
            release,
            legacy_override=(
                {"us_national_pregnancy": lambda: passing} if difference else None
            ),
        )
        release._ACTIVE_PROGRESS = progress
        progress.complete()
        return None

    monkeypatch.setattr(release, "_main", build)
    release.main([])
    payload = _comparison(release._national_gate_shadow_directory(args))
    assert payload["verdict_difference"] is difference
    assert progress.calls == [("complete", None)]
    assert emitter.calls == [("complete", None)]


def test_a_build_error_still_fails_the_staging_run_and_the_emitter(
    tmp_path, monkeypatch, release
):
    # Today's handler is unchanged: an error inside _main fails both, once.
    args = _args(tmp_path)
    emitter = _Recorder()
    progress = _Recorder(emitter)
    monkeypatch.setattr(release, "_ACTIVE_EMITTER", emitter)

    def refused(argv):
        release._start_national_gate_shadow(args, release_id="microcosm-us-test")
        release._ACTIVE_PROGRESS = progress
        raise RuntimeError("Release gates failed: something upstream")

    monkeypatch.setattr(release, "_main", refused)
    with pytest.raises(RuntimeError, match="something upstream"):
        release.main([])
    assert progress.calls == [("fail", "RuntimeError")]
    assert emitter.calls == [("fail", "RuntimeError")]


def test_a_dry_run_stops_on_purpose_and_never_fails(tmp_path, monkeypatch, release):
    report = tmp_path / "dry" / "gates.json"
    args = _args(tmp_path, dry_run_gates_report=report)
    _stand_in_gates(monkeypatch, release)

    def dry_run(argv):
        release._start_national_gate_shadow(args, release_id="microcosm-us-test")
        return 0

    monkeypatch.setattr(release, "_main", dry_run)
    with pytest.raises(SystemExit) as stopped:
        release.main([])
    assert stopped.value.code == 0
    # Beside the dry run's own report; a dry run creates no --out.
    payload = _comparison(tmp_path / "dry" / "gates.gate_battery_shadow")
    assert payload["run_completed"] is False
    assert payload["stopped_at"].startswith("dry run")
    assert payload["verdict_difference"] is False
    assert not args.out.exists()


def test_todays_exception_propagates_and_the_shadow_records_it(
    tmp_path, monkeypatch, release
):
    args = _args(tmp_path)

    def refused(argv):
        release._start_national_gate_shadow(args, release_id="microcosm-us-test")
        # Past the certified-directory refusal, where _main lets it write.
        release._release_national_gate_shadow_files()
        raise RuntimeError("Release gates failed: something upstream")

    monkeypatch.setattr(release, "_main", refused)
    with pytest.raises(RuntimeError, match="something upstream"):
        release.main([])
    payload = _comparison(release._national_gate_shadow_directory(args))
    assert payload["stopped_by"]["type"] == "RuntimeError"
    assert payload["run_completed"] is False


def test_a_run_refused_before_its_outputs_leaves_earlier_files_alone(
    tmp_path, monkeypatch, release
):
    args = _args(tmp_path)
    report, comparison = shadow_file_paths(
        release._national_gate_shadow_directory(args), "us_national"
    )
    comparison.parent.mkdir(parents=True)
    comparison.write_text('{"the certified build": true}')
    report.write_text("{}")

    def refused(argv):
        release._start_national_gate_shadow(args, release_id="microcosm-us-test")
        raise RuntimeError("the release directory already carries a certified build")

    monkeypatch.setattr(release, "_main", refused)
    with pytest.raises(RuntimeError, match="already carries"):
        release.main([])
    assert json.loads(comparison.read_text()) == {"the certified build": True}
    assert report.read_text() == "{}"


def test_main_lets_the_shadow_write_only_after_the_certified_dir_refusal(
    release,
) -> None:
    tree = ast.parse(Path(release.__file__).read_text())
    main_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )
    statements = [ast.unparse(statement) for statement in main_fn.body]
    # The refusal checks both releases' directories under --out, since a build
    # has no tier and is certified into either (microcosm#1585 item 11).
    refusal = statements.index("_refuse_reusing_a_certified_build(release_root)")
    assert statements[refusal + 1] == "_release_national_gate_shadow_files()"
    starts = [
        index
        for index, statement in enumerate(statements)
        if statement.startswith("_start_national_gate_shadow(")
    ]
    assert len(starts) == 1 and starts[0] < refusal


def test_with_the_switch_off_main_arms_no_shadow(tmp_path, monkeypatch, release):
    monkeypatch.setenv(US_GATE_SHADOW_SWITCH, "off")
    args = _args(tmp_path)
    armed = []

    def build(argv):
        release._start_national_gate_shadow(args, release_id="microcosm-us-test")
        armed.append(current_gate_shadow("us_national_pregnancy"))
        return None

    monkeypatch.setattr(release, "_main", build)
    release.main([])
    assert armed == [None]
    assert not (args.out / GATE_BATTERY_SHADOW_DIRECTORY).exists()


def test_waivers_and_flag_overrides_are_recorded_by_entry(tmp_path, release):
    gates = us_scoped_gate_manifest("us_national")
    args = _args(
        tmp_path,
        allow_input_mass_drift=True,
        allow_esi_premium_gaps=True,
        input_mass_relative_tolerance=0.2,
    )
    waivers = release._national_gate_waivers(args)
    assert waivers["us_national_input_mass_reference"] == ["--allow-input-mass-drift"]
    assert waivers["us_national_esi_premiums_anchor"] == ["--allow-esi-premium-gaps"]
    assert "us_national_ecps_parity" not in waivers
    overrides = us_flag_overrides(gates, args)
    # The export check's values are pinned to us/gates.json (microcosm#2088),
    # so the flag moves only the base-frame gate's band.
    assert overrides == {
        entry_id: {"relative_tolerance": {"declared": 0.5, "runtime": 0.2}}
        for entry_id in ("us_national_input_mass_reference",)
    }
    # A build has no tier, so no tier waives a terminal entry: the build
    # records its terminal failures and refuses as the certified tier did
    # (microcosm#1585 item 11). A dry run's --evidence-release preview waives
    # nothing either.
    preview = release._national_gate_waivers(_args(tmp_path, evidence_release=True))
    assert "us_national_release_gates" not in preview
    assert "us_national_pregnancy" not in preview


def test_a_tail_register_that_never_loads_records_its_gate_not_run(
    tmp_path, release
) -> None:
    # Review of #1635: under earlier failures the degraded-mode handler
    # swallows a register that failed to load ahead of the gate's site, and
    # the build goes on; the finished build then called the entry unwired.
    release._start_national_gate_shadow(_args(tmp_path), release_id="microcosm-us-test")
    register = tmp_path / "qrf_tail_exclusions.json"
    register.write_text("[]")
    failures = ["an earlier gate failed"]
    assert (
        release._record_qrf_tail_concentration_gate(
            object(),
            base_frame=object(),
            exclusions_path=register,
            allow_concentration=False,
            terminal_gate_failures=failures,
            release_dir=tmp_path,
            telemetry=None,
        )
        == []
    )
    # Today's line is as before.
    assert failures[-1].startswith(
        "QRF tail concentration failed: evaluation error under earlier gate "
        "failures: ValueError"
    )
    shadow = current_gate_shadow("us_national_qrf_tail_concentration")
    outcome = shadow.outcome("us_national_qrf_tail_concentration")
    assert outcome is not None and outcome.status is GateStatus.EVIDENCE_ABSENT
    assert shadow.differences() == ()


def test_every_degraded_mode_handler_records_a_gate_kept_from_running(
    release,
) -> None:
    # Each handler that swallows an error under earlier failures guards one
    # gate's site. Work ahead of the site can raise before the gate runs (a
    # register or a reference that does not load), so the handler must then
    # record the entry not run; a handler whose site comes first records
    # nothing, since the site itself observed the crash.
    tree = ast.parse(Path(release.__file__).read_text(encoding="utf-8"))
    handlers = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        for handler in node.handlers:
            if not any(
                isinstance(statement, ast.If)
                and ast.unparse(statement.test) == "not terminal_gate_failures"
                for statement in handler.body
            ):
                continue
            ((index, entry_id),) = [
                (index, call.args[0].value)
                for index, statement in enumerate(node.body)
                for call in ast.walk(statement)
                if isinstance(call, ast.Call)
                and ast.unparse(call.func) in {"shadow_gate", "shadow_value"}
            ]
            recorded = {
                call.args[0].value
                for call in ast.walk(handler)
                if isinstance(call, ast.Call)
                and ast.unparse(call.func) == "shadow_not_run"
            }
            handlers[entry_id] = (index > 0, recorded)
    assert handlers == {
        "us_national_qrf_tail_concentration": (
            True,
            {"us_national_qrf_tail_concentration"},
        ),
        "us_national_release_input_coverage": (False, set()),
        "us_national_esi_premiums_anchor": (False, set()),
        # The export check's reference record loads at the build's start
        # (microcosm#2088), so nothing runs ahead of its site.
        "us_national_export_input_mass": (False, set()),
    }


ATTAINMENT_ENTRY = "us_national_cps_educational_attainment"


def _main_statement_calling(release, function: str) -> ast.stmt:
    """The one top-level statement of ``_main`` that calls ``function``."""

    tree = ast.parse(Path(release.__file__).read_text(encoding="utf-8"))
    (main,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    ]
    (statement,) = [
        node
        for node in main.body
        if any(
            isinstance(call, ast.Call) and ast.unparse(call.func) == function
            for call in ast.walk(node)
        )
    ]
    return statement


def test_main_reaches_the_attainment_stage_before_any_return(release) -> None:
    """Review of #1356: the statement test below runs ``_main``'s stage call
    on its own, so this checks ``_main`` cannot leave before it. Every
    ``return`` in ``_main``, the dry run's stop among them, comes after the
    stage's statement, and the only exit before it is the dirty-worktree
    refusal."""

    tree = ast.parse(Path(release.__file__).read_text(encoding="utf-8"))
    (main,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    ]
    stage_line = _main_statement_calling(
        release, "_cps_educational_attainment_stage_if_requested"
    ).lineno
    (stage,) = [
        index
        for index, statement in enumerate(main.body)
        if statement.lineno == stage_line
    ]
    returns = [
        index
        for index, statement in enumerate(main.body)
        for node in ast.walk(statement)
        if isinstance(node, ast.Return)
    ]
    assert returns and min(returns) > stage
    assert any(
        "dry_run.finish" in ast.unparse(node)
        for index in returns
        for node in ast.walk(main.body[index])
        if isinstance(node, ast.Return)
    )
    exits_before = [
        ast.unparse(node)
        for statement in main.body[:stage]
        for node in ast.walk(statement)
        if isinstance(node, ast.Raise)
        and node.exc is not None
        and "SystemExit" in ast.unparse(node.exc)
    ]
    assert exits_before == [
        "raise SystemExit('Refusing to build a release from a dirty git worktree.')"
    ]


def test_a_dry_run_without_the_flag_saves_the_attainment_entry_not_run(
    tmp_path, release
) -> None:
    """Review of #1356: runs ``_main``'s own call of the stage in a dry run
    without the flag, and reads the entry back from the comparison the dry
    run saves. Deleting the call from ``_main`` fails this test."""

    report = tmp_path / "dry" / "gates.json"
    args = _args(
        tmp_path, dry_run_gates_report=report, cps_educational_attainment=False
    )
    statement = _main_statement_calling(
        release, "_cps_educational_attainment_stage_if_requested"
    )
    assert ast.unparse(statement).startswith(
        "base_frame = _cps_educational_attainment_stage_if_requested(base_frame,"
    )
    release._start_national_gate_shadow(args, release_id="microcosm-us-test")
    base_frame = object()
    namespace = {
        **vars(release),
        "args": args,
        "telemetry": None,
        "release_dir": tmp_path / "build",
        "dry_run": object(),
        "base_frame": base_frame,
    }
    exec(
        compile(ast.Module(body=[statement], type_ignores=[]), "_main", "exec"),
        namespace,
    )
    assert namespace["base_frame"] is base_frame
    release._finish_national_gate_shadow(stopped_at="dry run: attainment test")

    payload = _comparison(tmp_path / "dry" / "gates.gate_battery_shadow")
    assert payload["stopped_at"] == "dry run: attainment test"
    (entry,) = [item for item in payload["entries"] if item["id"] == ATTAINMENT_ENTRY]
    assert entry["battery"]["status"] == GateStatus.EVIDENCE_ABSENT.value
    assert "--cps-educational-attainment" in entry["legacy"]["reason"]
    assert entry["match"] is True
    assert ATTAINMENT_ENTRY not in payload["not_observed"]
    assert not (tmp_path / "build").exists()


def test_a_build_without_the_attainment_flag_records_its_gate_not_run(
    tmp_path, release
) -> None:
    # Review of #1356: without the not-run record, every national build that
    # runs without --cps-educational-attainment leaves the entry unobserved,
    # and the Route A quick check's dry run reports it.
    release._start_national_gate_shadow(_args(tmp_path), release_id="microcosm-us-test")
    frame = object()
    assert (
        release._cps_educational_attainment_stage_if_requested(
            frame,
            args=SimpleNamespace(cps_educational_attainment=False),
            telemetry=None,
            receipt_path=None,
        )
        is frame
    )
    shadow = current_gate_shadow(ATTAINMENT_ENTRY)
    outcome = shadow.outcome(ATTAINMENT_ENTRY)
    assert outcome is not None and outcome.status is GateStatus.EVIDENCE_ABSENT
    assert shadow.differences() == ()


@pytest.mark.parametrize("passed", [True, False])
def test_the_attainment_stage_gates_beside_its_battery_entry(
    tmp_path, release, monkeypatch, passed
) -> None:
    frame = SimpleNamespace(
        table=lambda entity: pd.DataFrame({"source_year": [2024, 2025]})
    )
    calls = []
    monkeypatch.setattr(
        release,
        "load_asec_attainment_sources",
        lambda years, paths: calls.append(sorted(years)) or "sources",
    )
    monkeypatch.setattr(
        release,
        "with_us_cps_educational_attainment",
        lambda base_frame, *, sources: (base_frame, {"sources": sources}),
    )
    monkeypatch.setattr(
        release,
        "us_cps_educational_attainment_signal_gate",
        lambda base_frame: GateResult(
            name="cps_educational_attainment_signal",
            passed=passed,
            failures=() if passed else ("stand-in failure.",),
        ),
    )
    release._start_national_gate_shadow(_args(tmp_path), release_id="microcosm-us-test")
    args = SimpleNamespace(cps_educational_attainment=True, attainment_asec_source=[])
    if passed:
        assert (
            release._cps_educational_attainment_stage_if_requested(
                frame, args=args, telemetry=None, receipt_path=None
            )
            is frame
        )
    else:
        with pytest.raises(RuntimeError, match="educational-attainment signal failed"):
            release._cps_educational_attainment_stage_if_requested(
                frame, args=args, telemetry=None, receipt_path=None
            )
    assert calls == [[2024, 2025]]
    shadow = current_gate_shadow(ATTAINMENT_ENTRY)
    outcome = shadow.outcome(ATTAINMENT_ENTRY)
    expected = GateStatus.PASSED if passed else GateStatus.FAILED
    assert outcome is not None and outcome.status is expected
    assert shadow.differences() == ()
