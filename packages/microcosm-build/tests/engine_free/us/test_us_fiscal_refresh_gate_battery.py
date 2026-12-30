"""The national release tool: its checks run one stage at a time
(microcosm#2172).

``tools/build_us_fiscal_refresh_release.py`` runs the ``national`` part of
``us/checks.json`` through ``check_run``: each place calls ``run_stage`` with
its stage's name and evidence, and the run stops the build only where an entry
blocks under the run's release-candidate status, conditions and waivers. A
stage before the solve stops the build at its place. The stages after the
solve wait for ``national.end``, whose call checks the written file and
decides them together, so a build its release checks fail still writes its H5
and record. A full build is a release candidate, a sample build is not, and a
dry run records every stage without blocking. The run writes
``<out>/check_results.json``. These tests drive those places with stand-in
check functions; no release is built.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from microcosm.build import GateResult
from microcosm.build.check_run import StageBlockedError, current_check_run
from microcosm.build.gate_battery import EvidenceContext, GateStatus
from microcosm.build.us_runtime.battery_bindings import (
    GATE_RETURN_VALUE,
    US_CHECK_SPECS,
    GateReturnValue,
)
from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.us_national_gate_battery import (
    NATIONAL_END_STAGE,
    NATIONAL_LAST_STAGE_BEFORE_THE_SOLVE,
    NATIONAL_PART,
    NATIONAL_RELEASE_CHECKS_STAGE,
    NATIONAL_TEST_RELEASE_ID,
    applying_stages,
    national_run_arguments,
    pass_national_stages_before,
    stage_entries,
    stage_evidence,
    us_national_entries,
    us_national_part_stages,
    waits_for_the_end,
)
from test_support.microcosm_build.us_tool_checks import (
    CHECK_PLACE_HELPERS,
    gate_namespace,
    load_us_gate_tool,
    stage_places_in_call_order,
    stand_in_gates,
)

_ENTRIES = us_national_entries()
_STAGES = us_national_part_stages()
_SPECS = {entry.gate: US_CHECK_SPECS[entry.gate] for entry in _ENTRIES.values()}
_NO_OPEN_RUN = "no check run of part 'national' is open"
#: The arguments under which every entry applies.
_EVERY_CONDITION = {
    "selection_source_h5": Path("selection.h5"),
    "exact_k": 80_000,
    "cps_educational_attainment": True,
    "scf_education_debt": True,
}
#: The entries a sample build lets fail: those that declare why their
#: verdict can depend on the number of households.
_SIZE_DEPENDENT = {
    entry_id: entry.size_dependent
    for entry_id, entry in _ENTRIES.items()
    if entry.size_dependent is not None
}
#: The four entries of the release checks' stage, in the order they run.
_RELEASE_CHECKS = (
    "us_national_release_gates",
    "us_national_release_zero_support_targets",
    "us_national_release_critical_target_fit",
    "us_national_release_soi_table_1_4_national_dollar_fit",
)
#: The entries that apply only when the run's arguments run their stage.
_CONDITIONAL = {
    "us_national_capital_gains_tail_retention": "frozen_support_selection",
    "us_national_weeks_unemployed_post_selection": "frozen_support_selection",
    "us_national_exact_k_puf_capital_gains_tail": "exact_k_arm",
    "us_national_cps_educational_attainment": "cps_educational_attainment",
    "us_national_scf_education_debt": "scf_education_debt",
}
_PREGNANCY = "us_national_pregnancy"
_PREGNANCY_STAGE = "national.pregnancy"


@pytest.fixture
def release(monkeypatch):
    module = load_us_gate_tool(NATIONAL_PART)
    monkeypatch.setattr(module, "_ACTIVE_EMITTER", None, raising=False)
    monkeypatch.setattr(module, "_ACTIVE_PROGRESS", None, raising=False)
    monkeypatch.setattr(module, "_ACTIVE_DRY_RUN", None, raising=False)
    module._close_national_check_run()
    yield module
    module._close_national_check_run()


def _args(tmp_path, **overrides):
    return national_run_arguments(tmp_path / "out", **overrides)


def _dry_args(tmp_path, **overrides):
    return _args(
        tmp_path, dry_run_gates_report=tmp_path / "dry" / "gates.json", **overrides
    )


def _sample(tmp_path) -> dict[str, object]:
    return {
        "sample": {"sampled_h5_sha256": "0" * 64, "fraction": 0.05},
        "sample_receipt": tmp_path / "receipt.json",
    }


def _open(release, args):
    return release._open_national_check_run(args, release_id=NATIONAL_TEST_RELEASE_ID)


def _results(release, args) -> dict:
    """The part's record in the results file the run wrote."""

    document = json.loads(release._national_check_results_path(args).read_text())
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    return part


def _outcomes(part: dict) -> dict[str, dict]:
    return {
        outcome["entry"]: outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
    }


def _stage_statuses(part: dict) -> dict[str, str]:
    return {stage["stage"]: stage["status"] for stage in part["stages"]}


def _end(release) -> StageBlockedError | None:
    """Check the written file and finish, as the end of the build does."""

    _, blocked = release._decide_national_checks(stage_evidence(NATIONAL_END_STAGE))
    return blocked


def _injected(spec, entry_id: str, fault: str, line: str):
    """The check's function with a fault for ``entry_id``. Where entries of
    one stage share the check (the final Medicaid measurement's two), the
    fault is only in the call that carries ``entry_id``'s own parameters;
    the other entries' calls pass."""

    failing = GateResult(name=spec.legacy_name, passed=False, failures=(line,))
    passing = GateResult(name=spec.legacy_name, passed=True, failures=())
    entry = _ENTRIES[entry_id]
    shares_its_check = any(
        other.id != entry_id and other.gate == entry.gate and other.phase == entry.phase
        for other in _ENTRIES.values()
    )
    own_parameters = {
        key: value for key, value in entry.parameters.items() if key in spec.parameters
    }

    def injected(*args, **kwargs):
        if shares_its_check and any(
            kwargs.get(key) != value for key, value in own_parameters.items()
        ):
            return {
                "result": passing,
                "failures": [],
                "failures_and_details": ([], {}),
                "result_and_details": (passing, {}),
                "failure_or_none": None,
                "mapping": {"passed": True, "failures": []},
            }[spec.returns]
        if fault == "crashes":
            raise KeyError(f"{entry_id}: injected crash")
        if spec.refusals:
            raise spec.refusals[0](line)
        return {
            "result": failing,
            "failures": [line],
            "failures_and_details": ([line], {}),
            "result_and_details": (failing, {}),
            "failure_or_none": line,
            "mapping": {"passed": False, "failures": [line]},
        }[spec.returns]

    return injected


def _main_body(release) -> list[ast.stmt]:
    tree = ast.parse(Path(release.__file__).read_text(encoding="utf-8"))
    (main,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    ]
    return main.body


# ---------------------------------------------------------------------------
# The tool, its stages and its check run
# ---------------------------------------------------------------------------


def test_the_tool_keeps_every_gate_its_bindings_call(release) -> None:
    tool = vars(release)
    names = {
        spec.gate.removeprefix("tool:")
        for spec in _SPECS.values()
        if spec.gate.startswith("tool:")
    }
    assert names and all(name in tool for name in names)


def test_every_stage_has_one_entry_but_the_release_checks() -> None:
    assert len(_STAGES) == 83
    assert stage_entries(NATIONAL_RELEASE_CHECKS_STAGE) == _RELEASE_CHECKS
    # The final Medicaid measurement's two guard lines are two entries of one
    # stage, which the build decides together where it makes them (2.1 · 5).
    assert stage_entries("national.medicaid_final") == (
        "us_national_medicaid_final_diagnostics",
        "us_national_medicaid_final_diagnostics_not_evaluated",
    )
    for stage in _STAGES:
        if stage not in (NATIONAL_RELEASE_CHECKS_STAGE, "national.medicaid_final"):
            assert len(stage_entries(stage)) == 1, stage


def test_the_build_reaches_the_stages_in_file_order() -> None:
    # A stage listed before the one that stops the run, and not run yet, is
    # recorded as absent evidence, so the file's order must be the build's.
    places = stage_places_in_call_order(NATIONAL_PART, "_main")
    assert tuple(dict.fromkeys(place.stage for place in places)) == _STAGES


def test_only_the_stages_after_the_solve_wait_for_the_end() -> None:
    # They wait so that a failed build still writes its H5 and record; a
    # stage before the solve stops the build at its place. Two stages before
    # the solve also have a place that waits, for a build with an earlier
    # failure on record (microcosm#547), and three always wait.
    places = stage_places_in_call_order(NATIONAL_PART, "_main")
    waiting = {place.stage for place in places if place.waits}
    stopping = {place.stage for place in places if not place.waits}
    last_before = _STAGES.index(NATIONAL_LAST_STAGE_BEFORE_THE_SOLVE)
    before_the_solve = set(_STAGES[: last_before + 1])
    assert waiting & before_the_solve == {
        "national.degenerate_input",
        "national.ecps_parity",
        "national.retirement_distributions",
        "national.support_half_levels",
        "national.dependent_drawn_income",
    }
    assert waiting & stopping == {"national.degenerate_input", "national.ecps_parity"}
    assert stopping - before_the_solve == {NATIONAL_END_STAGE}


def test_a_place_outside_an_open_check_run_raises(release) -> None:
    with pytest.raises(RuntimeError, match=_NO_OPEN_RUN):
        release._national_check(_PREGNANCY_STAGE, object())


def test_a_passing_full_build_writes_finished_check_results(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    args = _args(tmp_path, **_EVERY_CONDITION)
    check_run = _open(release, args)
    assert current_check_run(NATIONAL_PART) is check_run
    assert check_run.mode == "enforce"
    reached = pass_national_stages_before(release, NATIONAL_END_STAGE, args)
    assert (*reached, NATIONAL_END_STAGE) == _STAGES
    assert check_run.absent_evidence_lines(NATIONAL_END_STAGE) == []
    assert _end(release) is None
    part = _results(release, args)
    assert part["part"] == NATIONAL_PART
    assert part["finished"] is True
    assert part["stopped_at"] is None
    assert set(_stage_statuses(part).values()) == {"passed"}
    assert tuple(_stage_statuses(part)) == _STAGES
    assert {row["status"] for row in _outcomes(part).values()} == {"passed"}
    assert part["run"]["release_candidate"] is True
    assert part["run"]["mode"] == "enforce"
    assert part["run"]["reduced_build"] is None
    assert part["run"]["waivers"] == {}
    assert part["run"]["conditions"] == {
        "frozen_support_selection": True,
        "exact_k_arm": True,
        "cps_educational_attainment": True,
        "scf_education_debt": True,
    }
    # The waiting stages name the call that decided them.
    decided_at = {row["stage"]: row["decided_at"] for row in part["stages"]}
    assert {stage for stage, decider in decided_at.items() if decider is not None} == {
        stage
        for stage in _STAGES
        if stage != NATIONAL_END_STAGE
        and waits_for_the_end(stage, after_a_failure=False, dry_run=False)
    }
    assert set(decided_at.values()) == {None, NATIONAL_END_STAGE}


def test_the_results_sit_beside_the_builds_outputs(tmp_path, release) -> None:
    # Outside the build files certification places in a release; a dry run
    # writes nothing under --out, so its results go beside its own report.
    assert release._national_check_results_path(_args(tmp_path)) == (
        (tmp_path / "out").resolve() / "check_results.json"
    )
    assert release._national_check_results_path(_dry_args(tmp_path)) == (
        (tmp_path / "dry").resolve() / "gates.check_results.json"
    )


def test_a_run_removes_earlier_results_when_it_opens(tmp_path, release) -> None:
    args = _args(tmp_path)
    stale = release._national_check_results_path(args)
    stale.parent.mkdir(parents=True)
    stale.write_text("{}\n")
    _open(release, args)
    assert not stale.exists()


def test_main_opens_the_check_run_once_after_refusing_a_certified_out(release) -> None:
    # The results never land in a certified build's --out, and every place
    # runs with the check run open.
    body = _main_body(release)
    statements = [ast.unparse(statement) for statement in body]
    refusal = statements.index("_refuse_reusing_a_certified_build(args.out.resolve())")
    opens = [
        index
        for index, statement in enumerate(statements)
        if statement.startswith("_open_national_check_run(")
    ]
    places = [
        index
        for index, statement in enumerate(body)
        for call in ast.walk(statement)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in CHECK_PLACE_HELPERS | {"_check_us_esi_anchor_against_feed"}
    ]
    assert len(opens) == 1
    assert refusal < opens[0] < min(places)


# ---------------------------------------------------------------------------
# Fault injection: one failure per entry, which stops the build
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry_id", list(_ENTRIES))
@pytest.mark.parametrize("fault", ["fails", "crashes"])
def test_an_injected_fault_stops_the_build_at_its_stage(
    tmp_path, monkeypatch, release, entry_id, fault
) -> None:
    # A run on which every entry applies.
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    args = _args(tmp_path, **_EVERY_CONDITION)
    entry = _ENTRIES[entry_id]
    stage = entry.phase
    spec = _SPECS[entry.gate]
    target, name = gate_namespace(release, spec.gate)
    line = f"{entry_id}: injected failure."
    injected = _injected(spec, entry_id, fault, line)
    _open(release, args)
    waits = waits_for_the_end(stage, after_a_failure=False, dry_run=False)
    if not waits:
        reached = pass_national_stages_before(release, stage, args)
        monkeypatch.setitem(target, name, injected)
        with pytest.raises(StageBlockedError) as stopped:
            release._national_stage(stage, stage_evidence(stage))
        blocked = stopped.value
    elif stage == NATIONAL_END_STAGE:
        # The written file's own check, whose call decides every stage.
        reached = pass_national_stages_before(release, stage, args)
        monkeypatch.setitem(target, name, injected)
        if fault == "crashes":
            with pytest.raises(RuntimeError, match=re.escape(f"[{entry_id}]")) as error:
                release._decide_national_checks(stage_evidence(stage))
            blocked = error.value.__cause__
        else:
            lines, blocked = release._decide_national_checks(stage_evidence(stage))
            assert lines == [line]
    else:
        # The stage stops nothing at its place; the end of the build does.
        reached = pass_national_stages_before(
            release, NATIONAL_END_STAGE, args, skip=(stage,)
        )
        with pytest.MonkeyPatch.context() as at_the_place:
            at_the_place.setitem(target, name, injected)
            if fault == "crashes":
                # With no earlier failure on record, a crash still stops the
                # build at its place.
                with pytest.raises(RuntimeError, match=re.escape(f"[{entry_id}]")):
                    release._national_stage(
                        stage,
                        stage_evidence(stage),
                        decide_at=NATIONAL_END_STAGE,
                        degraded=False,
                    )
            else:
                checked = release._national_stage(
                    stage,
                    stage_evidence(stage),
                    decide_at=NATIONAL_END_STAGE,
                    degraded=False,
                )
                assert checked.decided is False
                assert checked.blocking == (entry_id,)
                assert checked.verdicts[entry_id].failures == (line,)
        blocked = _end(release)
        assert blocked is not None
    assert blocked.blocking_gate_ids == (entry_id,)
    assert blocked.stopped_at == stage
    message = str(blocked)
    assert message.startswith(f"Checks stopped the build at stage {stage!r}")
    assert f"[{entry_id}]" in message
    part = _results(release, args)
    assert part["finished"] is True
    assert part["stopped_at"] == stage
    outcomes = _outcomes(part)
    row = outcomes[entry_id]
    assert row["status"] == "failed"
    assert row["blocking"] is True
    if fault == "fails":
        assert row["failures"] == [line]
    else:
        assert "evaluation_error" in row["details"]
    statuses = _stage_statuses(part)
    assert statuses.pop(stage) == "failed"
    decided = {*reached, *([NATIONAL_END_STAGE] if waits else [])}
    assert statuses == {
        other: "passed" if other in decided else "unreached" for other in statuses
    }


def test_a_blocked_stage_writes_what_its_place_writes_then_stops(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path)
    marked = []
    telemetry = SimpleNamespace(stage=lambda name, **details: marked.append(details))
    _open(release, args)
    pass_national_stages_before(release, _PREGNANCY_STAGE, args)
    with pytest.raises(RuntimeError) as stopped:
        release._national_check(
            _PREGNANCY_STAGE,
            object(),
            hint="See the runbook.",
            telemetry=telemetry,
            telemetry_stage="pregnancy_gate",
            telemetry_message="Pregnancy signal gate failed.",
            on_block=lambda verdicts: f"{len(verdicts)} verdict on record.",
        )
    message = str(stopped.value)
    assert message.startswith(f"Checks stopped the build at stage {_PREGNANCY_STAGE!r}")
    assert message.endswith("\nSee the runbook.\n1 verdict on record.")
    assert isinstance(stopped.value.__cause__, StageBlockedError)
    assert marked == [
        {
            "status": "failed",
            "message": "Pregnancy signal gate failed.",
            "failures": ["us_pregnancy_signal: stand-in."],
        }
    ]


def test_a_stage_an_earlier_waiting_failure_stops_writes_nothing_of_its_own(
    tmp_path, monkeypatch, release
) -> None:
    """When the build stops at one stage, the run names the first blocking
    stage in file order, here one that was waiting. The place that stopped the
    build still writes what it writes when its own entry blocks."""

    waiting = "national.retirement_distributions"
    stand_in_gates(
        monkeypatch,
        NATIONAL_PART,
        release,
        failing={"us_retirement_distributions_signal", "us_pregnancy_signal"},
    )
    args = _args(tmp_path)
    written = []
    _open(release, args)
    pass_national_stages_before(
        release, NATIONAL_END_STAGE, args, skip=(waiting, _PREGNANCY_STAGE)
    )
    release._national_waiting_check(waiting, object(), degraded=False)
    with pytest.raises(StageBlockedError) as stopped:
        release._national_check(
            _PREGNANCY_STAGE, object(), on_block=lambda verdicts: written.append(1)
        )
    assert written == [1]
    assert stopped.value.stopped_at == min(
        (waiting, _PREGNANCY_STAGE), key=_STAGES.index
    )
    assert set(stopped.value.blocking_gate_ids) == {
        _PREGNANCY,
        "us_national_retirement_distributions",
    }


# ---------------------------------------------------------------------------
# The stages that wait for the end of the build
# ---------------------------------------------------------------------------

_COVERAGE = "us_national_release_input_coverage"
_COVERAGE_STAGE = "national.release_input_coverage"


def _coverage_context() -> EvidenceContext:
    return EvidenceContext(frame=object(), artifacts={"release_engine": object()})


def test_a_waiting_failure_joins_the_builds_failures_and_stops_it_at_the_end(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(
        monkeypatch, NATIONAL_PART, release, failing={"us_release_input_coverage"}
    )
    args = _args(tmp_path)
    _open(release, args)
    pass_national_stages_before(
        release, NATIONAL_END_STAGE, args, skip=(_COVERAGE_STAGE,)
    )
    checked = release._national_waiting_check(
        _COVERAGE_STAGE, _coverage_context(), degraded=False
    )
    assert checked.blocks is True
    assert checked.enforced is checked.verdict
    assert checked.error is None and checked.error_text == ""
    # The place's own record of the verdict carries the gate's name.
    assert checked.verdict == GateResult(
        name=_SPECS["us_release_input_coverage"].legacy_name,
        passed=False,
        failures=("us_release_input_coverage: stand-in.",),
    )
    written_file_failures, blocked = release._decide_national_checks(
        stage_evidence(NATIONAL_END_STAGE)
    )
    assert written_file_failures == []
    assert blocked is not None and blocked.blocking_gate_ids == (_COVERAGE,)
    # The refusal leads with the check run's block, then names every failure
    # the record carries.
    failures = ["Input coverage failed: us_release_input_coverage: stand-in."]
    refusal = release._BuildFailedReleaseGatesError(failures, blocked=blocked)
    assert refusal.blocked is blocked
    assert refusal.failures == tuple(failures)
    assert str(refusal) == (
        f"{blocked}\nRelease gates failed: Input coverage failed: "
        "us_release_input_coverage: stand-in."
    )
    assert str(release._BuildFailedReleaseGatesError(failures)) == (
        "Release gates failed: Input coverage failed: us_release_input_coverage: stand-in."
    )


def test_the_written_files_failure_lines_reach_the_build(
    tmp_path, monkeypatch, release
) -> None:
    (entry_id,) = stage_entries(NATIONAL_END_STAGE)
    check = _ENTRIES[entry_id].gate
    args = _args(tmp_path)
    _open(release, args)
    pass_national_stages_before(release, NATIONAL_END_STAGE, args)
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={check})
    lines, blocked = release._decide_national_checks(stage_evidence(NATIONAL_END_STAGE))
    assert lines == [f"{check}: stand-in."]
    assert blocked is not None
    assert blocked.stopped_at == NATIONAL_END_STAGE
    assert blocked.blocking_gate_ids == (entry_id,)


def test_under_earlier_failures_a_crash_is_one_more_line(
    tmp_path, monkeypatch, release
) -> None:
    # Degraded mode (microcosm#547): with earlier failures on record a crash
    # is returned to its place, which records its own line instead of masking
    # them; off degraded mode it stops the build at its place.
    stand_in_gates(monkeypatch, NATIONAL_PART, release)

    def crashes(frame, engine):
        raise KeyError("coverage manifest")

    monkeypatch.setitem(vars(release), "us_release_input_coverage_gate", crashes)
    args = _args(tmp_path)
    check_run = _open(release, args)
    checked = release._national_waiting_check(
        _COVERAGE_STAGE, _coverage_context(), degraded=True
    )
    assert checked.error == ("KeyError", "'coverage manifest'")
    assert checked.error_text == "KeyError: 'coverage manifest'"
    assert checked.error_message == "'coverage manifest'"
    assert checked.blocks is True
    assert check_run.outcome(_COVERAGE).status is GateStatus.FAILED
    _open(release, args)
    with pytest.raises(RuntimeError, match=re.escape(f"[{_COVERAGE}]")):
        release._national_waiting_check(
            _COVERAGE_STAGE, _coverage_context(), degraded=False
        )


_INPUT_MASS_STAGE = "national.export_input_mass"


def _report_past_a_pregnancy_failure(release, args, stage: str) -> None:
    """Open a ``--checks report`` run, fail the pregnancy entry, which the
    run goes on past, and run every other stage the build reaches before
    ``stage``."""

    _open(release, args)
    before = pass_national_stages_before(release, _PREGNANCY_STAGE, args)
    release._national_check(_PREGNANCY_STAGE, object())
    pass_national_stages_before(release, stage, args, skip=(*before, _PREGNANCY_STAGE))
    assert release._reported_national_failures() == [
        f"[{_PREGNANCY}] us_pregnancy_signal: stand-in."
    ]


def test_under_checks_report_a_failure_gone_past_keeps_a_crash_one_more_line(
    tmp_path, monkeypatch, release
) -> None:
    # A failure a --checks report run went on past is an earlier failure on
    # record (microcosm#547): a crash at a place that records its own is one
    # more line of the build's failures, as under an earlier waiting failure.
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path, checks="report")
    _report_past_a_pregnancy_failure(release, args, _INPUT_MASS_STAGE)

    def crashes(*args, **kwargs):
        raise KeyError("input mass reference")

    monkeypatch.setitem(vars(release), "_export_input_mass_gate", crashes)
    failures: list[str] = []
    checked = release._record_export_input_mass_gate(
        object(),
        reference=object(),
        reviewed_exclusions={},
        terminal_gate_failures=failures,
    )
    assert checked is None
    assert failures == [
        "Input mass parity failed: evaluation error under earlier gate "
        "failures: KeyError: 'input mass reference'"
    ]


@pytest.mark.parametrize(
    "stage", ["national.support_half_levels", "national.dependent_drawn_income"]
)
def test_report_keeps_a_support_crash_and_an_earlier_failure(
    tmp_path, monkeypatch, release, stage
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path, checks="report")
    _report_past_a_pregnancy_failure(release, args, stage)

    def crashes(*args, **kwargs):
        raise ValueError("missing support evidence")

    (entry_id,) = stage_entries(stage)
    spec = _SPECS[_ENTRIES[entry_id].gate]
    monkeypatch.setitem(*gate_namespace(release, spec.gate), crashes)
    checked = release._national_waiting_check(
        stage, stage_evidence(stage), degraded=release._failures_on_record([])
    )
    assert checked.blocks
    assert checked.error == ("ValueError", "missing support evidence")
    assert release._reported_national_failures() == [
        f"[{_PREGNANCY}] us_pregnancy_signal: stand-in."
    ]
    run = current_check_run(NATIONAL_PART)
    assert run.outcome(_PREGNANCY).status is GateStatus.FAILED
    assert run.outcome(entry_id).status is GateStatus.FAILED


def test_under_checks_report_a_crash_that_stops_the_build_writes_its_results(
    tmp_path, monkeypatch, release, capsys
) -> None:
    # A crash at a place that cannot go on without its check stops a
    # --checks report build as it stops an enforcing one; the run's results
    # are written as the build ends, with the failure it went on past and the
    # crash, and the build prints the failures it went on past.
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path, checks="report")

    def crashes(frame, engine):
        raise KeyError("coverage manifest")

    def build(argv):
        _report_past_a_pregnancy_failure(release, args, _COVERAGE_STAGE)
        monkeypatch.setitem(vars(release), "us_release_input_coverage_gate", crashes)
        release._national_waiting_check(
            _COVERAGE_STAGE, _coverage_context(), degraded=False
        )

    monkeypatch.setattr(release, "_main", build)
    with pytest.raises(RuntimeError, match=re.escape(f"[{_COVERAGE}] ")):
        release.main([])
    assert f"  - [{_PREGNANCY}] us_pregnancy_signal: stand-in." in (
        capsys.readouterr().err
    )
    part = _results(release, args)
    assert (part["run"]["mode"], part["finished"], part["stopped_at"]) == (
        "report",
        True,
        None,
    )
    outcomes = _outcomes(part)
    assert (outcomes[_PREGNANCY]["status"], outcomes[_PREGNANCY]["blocking"]) == (
        "failed",
        True,
    )
    assert outcomes[_COVERAGE]["status"] == "failed"


def test_under_checks_report_a_failed_stage_writes_what_its_place_writes(
    tmp_path, monkeypatch, release
) -> None:
    # The place's own handling of its failure runs under --checks report as
    # it does before an enforcing build stops: what it writes, and its
    # telemetry stage marked failed. The build goes on.
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path, checks="report")
    _open(release, args)
    pass_national_stages_before(release, _PREGNANCY_STAGE, args)
    handled: list[tuple[GateResult, ...]] = []
    marked: list[tuple[str, dict]] = []
    telemetry = SimpleNamespace(
        stage=lambda stage_id, **fields: marked.append((stage_id, fields))
    )

    def on_block(verdicts):
        handled.append(verdicts)
        return "Receipt: written"

    verdict = release._national_check(
        _PREGNANCY_STAGE,
        object(),
        telemetry=telemetry,
        telemetry_stage="pregnancy_gate",
        telemetry_message="Pregnancy signal gate failed.",
        on_block=on_block,
    )
    assert verdict.passed is False
    assert [tuple(one.failures) for (one,) in handled] == [
        ("us_pregnancy_signal: stand-in.",)
    ]
    assert marked == [
        (
            "pregnancy_gate",
            {
                "status": "failed",
                "message": "Pregnancy signal gate failed.",
                "failures": ["us_pregnancy_signal: stand-in."],
            },
        )
    ]


def test_under_checks_report_an_error_writing_a_failure_does_not_end_the_build(
    tmp_path, monkeypatch, release, capsys
) -> None:
    # What a place writes on a failure is a record of it: under --checks
    # report, where the build goes on, an error writing it is printed and the
    # build goes on, with the stage's failure kept for its end.
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path, checks="report")
    _open(release, args)
    pass_national_stages_before(release, _PREGNANCY_STAGE, args)

    def unavailable(stage_id, **fields):
        raise OSError("telemetry unavailable")

    verdict = release._national_check(
        _PREGNANCY_STAGE,
        object(),
        telemetry=SimpleNamespace(stage=unavailable),
        telemetry_stage="pregnancy_gate",
        telemetry_message="Pregnancy signal gate failed.",
    )
    assert verdict.passed is False
    assert release._reported_national_failures() == [
        f"[{_PREGNANCY}] us_pregnancy_signal: stand-in."
    ]
    assert "OSError: telemetry unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("sample", [False, True])
def test_only_a_full_build_cannot_go_on_without_an_entrys_outcome(
    tmp_path, monkeypatch, release, sample
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    args = _args(tmp_path, **(_sample(tmp_path) if sample else {}))
    check_run = _open(release, args)
    pass_national_stages_before(
        release, NATIONAL_END_STAGE, args, skip=(_PREGNANCY_STAGE,)
    )
    lines = check_run.absent_evidence_lines(NATIONAL_END_STAGE)
    blocked = _end(release)
    if sample:
        assert lines == [] and blocked is None
    else:
        assert lines == [
            f"[{_PREGNANCY}] no outcome: the build reached stage 'national.end' "
            f"without running stage {_PREGNANCY_STAGE!r}"
        ]
        assert blocked is not None and blocked.blocking_gate_ids == (_PREGNANCY,)
    part = _results(release, args)
    assert part["run"]["release_candidate"] is not sample
    assert _outcomes(part)[_PREGNANCY]["status"] == "evidence_absent"
    assert part["stopped_at"] == (None if sample else _PREGNANCY_STAGE)


def test_a_tail_list_that_does_not_load_is_a_crash_of_its_check(
    tmp_path, monkeypatch, release
) -> None:
    # Review of #1635, since 2.1 · 4: the check reads the committed list
    # itself, so a list that does not load is its check crashing. Under
    # earlier failures that is one more line, under the standing prefix the
    # owner register reads, and the build goes on; the entry is recorded
    # failed with the error.
    measured = release._qrf_tail_concentration_check
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    monkeypatch.setitem(vars(release), "_qrf_tail_concentration_check", measured)

    def unloadable(base_dataset_sha256, *, now):
        raise ValueError("the committed list does not parse")

    monkeypatch.setitem(vars(release), "us_qrf_tail_reviewed_exclusions", unloadable)
    check_run = _open(release, _args(tmp_path))
    failures = ["an earlier gate failed"]
    assert (
        release._record_qrf_tail_concentration_gate(
            object(),
            base_frame=object(),
            base_dataset_sha256="0" * 64,
            terminal_gate_failures=failures,
            release_dir=tmp_path,
            telemetry=None,
        )
        == []
    )
    assert failures[-1] == (
        "QRF tail concentration failed: evaluation error under earlier gate "
        "failures: ValueError: the committed list does not parse"
    )
    outcome = check_run.outcome("us_national_qrf_tail_concentration")
    assert outcome is not None and outcome.status is GateStatus.FAILED
    # The register's own entry, which reads the register's match, is decided
    # without it, so the end of the build adds no line of its own for it.
    register_entry = "us_national_qrf_tail_register_current"
    assert check_run.outcome(register_entry).status.value == "evidence_absent"
    assert f"[{register_entry}]" not in " ".join(
        check_run.absent_evidence_lines(NATIONAL_END_STAGE)
    )


# ---------------------------------------------------------------------------
# Conditions and waivers
# ---------------------------------------------------------------------------


def test_each_condition_comes_from_the_runs_own_arguments(tmp_path, release) -> None:
    def conditions(**overrides):
        return release._national_gate_conditions(_args(tmp_path, **overrides))

    none = {
        "frozen_support_selection": False,
        "exact_k_arm": False,
        "cps_educational_attainment": False,
        "scf_education_debt": False,
    }
    assert conditions() == none
    assert conditions(selection_source_h5=Path("selection.h5")) == {
        **none,
        "frozen_support_selection": True,
    }
    assert conditions(selection_source_manifest=Path("manifest.json")) == {
        **none,
        "frozen_support_selection": True,
    }
    assert conditions(exact_k=80_000) == {**none, "exact_k_arm": True}
    assert conditions(cps_educational_attainment=True) == {
        **none,
        "cps_educational_attainment": True,
    }
    assert conditions(scf_education_debt=True) == {**none, "scf_education_debt": True}
    assert {
        entry_id: entry.applies_when.condition
        for entry_id, entry in _ENTRIES.items()
        if entry.applies_when is not None
    } == _CONDITIONAL


def test_an_entry_whose_stage_the_run_skips_is_not_applicable(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    args = _args(tmp_path)
    check_run = _open(release, args)
    reached = pass_national_stages_before(release, NATIONAL_END_STAGE, args)
    skipped = {_ENTRIES[entry_id].phase for entry_id in _CONDITIONAL}
    assert set(reached) == set(_STAGES) - skipped - {NATIONAL_END_STAGE}
    assert check_run.absent_evidence_lines(NATIONAL_END_STAGE) == []
    assert _end(release) is None
    part = _results(release, args)
    assert part["stopped_at"] is None
    for entry_id in _CONDITIONAL:
        row = _outcomes(part)[entry_id]
        assert row["status"] == "not_applicable", entry_id
        assert row["reason"] == _ENTRIES[entry_id].applies_when.otherwise


_ATTAINMENT = "us_national_cps_educational_attainment"
_ATTAINMENT_STAGE = "national.cps_educational_attainment"


def _main_statement_calling(release, function: str) -> ast.stmt:
    """The one top-level statement of ``_main`` that calls ``function``."""

    (statement,) = [
        node
        for node in _main_body(release)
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

    body = _main_body(release)
    stage_row = _main_statement_calling(
        release, "_cps_educational_attainment_stage_if_requested"
    ).lineno
    (stage,) = [
        index for index, statement in enumerate(body) if statement.lineno == stage_row
    ]
    returns = [
        index
        for index, statement in enumerate(body)
        for node in ast.walk(statement)
        if isinstance(node, ast.Return)
    ]
    assert returns and min(returns) > stage
    # The dry run's stop returns its report's exit code once its check run
    # has written its results.
    assert "return dry_run_exit" in {
        ast.unparse(node)
        for index in returns
        for node in ast.walk(body[index])
        if isinstance(node, ast.Return)
    }
    exits_before = [
        ast.unparse(node)
        for statement in body[:stage]
        for node in ast.walk(statement)
        if isinstance(node, ast.Raise)
        and node.exc is not None
        and "SystemExit" in ast.unparse(node.exc)
    ]
    assert exits_before == [
        "raise SystemExit('Refusing to build a release from a dirty git worktree.')"
    ]


def test_a_dry_run_without_the_flag_reports_the_attainment_entry_not_applicable(
    tmp_path, monkeypatch, release
) -> None:
    """Review of #1356: runs ``_main``'s own call of the stage in a dry run
    without the flag. The stage runs no gate, and the results give the
    entry's reviewed reason for not applying."""

    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    args = _dry_args(tmp_path)
    statement = _main_statement_calling(
        release, "_cps_educational_attainment_stage_if_requested"
    )
    assert ast.unparse(statement).startswith(
        "base_frame = _cps_educational_attainment_stage_if_requested(base_frame,"
    )
    check_run = _open(release, args)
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
    assert check_run.outcome(_ATTAINMENT) is None
    assert release._finish_national_checks() is None
    row = _outcomes(_results(release, args))[_ATTAINMENT]
    assert row["status"] == "not_applicable"
    assert "--cps-educational-attainment" in row["reason"]
    assert not (tmp_path / "build").exists()


@pytest.mark.parametrize("passed", [True, False])
def test_the_attainment_stage_gates_through_its_entry(
    tmp_path, monkeypatch, release, passed
) -> None:
    frame = SimpleNamespace(
        table=lambda entity: pd.DataFrame({"source_year": [2024, 2025]})
    )
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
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
    run = _args(tmp_path, cps_educational_attainment=True)
    check_run = _open(release, run)
    pass_national_stages_before(release, _ATTAINMENT_STAGE, run)
    monkeypatch.setattr(
        release,
        "us_cps_educational_attainment_signal_gate",
        lambda base_frame, **_thresholds: GateResult(
            name=_SPECS["us_cps_educational_attainment_signal"].legacy_name,
            passed=passed,
            failures=() if passed else ("stand-in failure.",),
        ),
    )
    args = SimpleNamespace(cps_educational_attainment=True, attainment_asec_source=[])
    if passed:
        assert (
            release._cps_educational_attainment_stage_if_requested(
                frame, args=args, telemetry=None, receipt_path=None
            )
            is frame
        )
    else:
        with pytest.raises(
            StageBlockedError, match=re.escape(f"[{_ATTAINMENT}] stand-in failure.")
        ):
            release._cps_educational_attainment_stage_if_requested(
                frame, args=args, telemetry=None, receipt_path=None
            )
    assert calls == [[2024, 2025]]
    outcome = check_run.outcome(_ATTAINMENT)
    expected = GateStatus.PASSED if passed else GateStatus.FAILED
    assert outcome is not None and outcome.status is expected


#: The run's two reviewed diagnostic settings (2.1 · 4), and the entries
#: each waives.
_KEPT_SETTINGS = {
    "allow_unpinned_feed": (
        "--allow-unpinned-feed",
        {"us_national_ledger_feed_pin", "us_national_esi_anchor_feed"},
    ),
    "allow_unaged_dollar_targets": (
        "--allow-unaged-dollar-targets",
        {"us_national_dollar_target_aging"},
    ),
}


def test_every_waivable_entry_has_a_setting_that_waives_it(tmp_path, release) -> None:
    waivable = {entry_id for entry_id, entry in _ENTRIES.items() if entry.waivable}
    every_setting = release._national_gate_waivers(
        _args(tmp_path, **dict.fromkeys(_KEPT_SETTINGS, True))
    )
    assert set(every_setting) == waivable
    for destination, (option, entry_ids) in _KEPT_SETTINGS.items():
        waivers = release._national_gate_waivers(_args(tmp_path, **{destination: True}))
        assert waivers == {entry_id: [option] for entry_id in entry_ids}
    # The table holds those two settings and no other.
    assert {
        destination: (option, set(entry_ids))
        for destination, option, entry_ids in release._NATIONAL_GATE_WAIVERS
    } == _KEPT_SETTINGS
    assert release._national_gate_waivers(_args(tmp_path)) == {}
    # A sample build waives nothing: what it lets through, its entries declare.
    assert release._national_gate_waivers(_args(tmp_path, **_sample(tmp_path))) == {}


_ANCHOR_FEED = "us_national_esi_anchor_feed"
_ANCHOR_FEED_STAGE = "national.esi_anchor_feed"


@pytest.mark.parametrize("allowed", [False, True])
def test_an_allow_flag_waives_a_failure_its_gate_measured(
    tmp_path, monkeypatch, release, allowed
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_esi_anchor_feed"})
    args = _args(tmp_path, allow_unpinned_feed=allowed)
    _open(release, args)
    reached = pass_national_stages_before(release, _ANCHOR_FEED_STAGE, args)
    if not allowed:
        with pytest.raises(StageBlockedError, match=re.escape(f"[{_ANCHOR_FEED}]")):
            release._national_check(
                _ANCHOR_FEED_STAGE, stage_evidence(_ANCHOR_FEED_STAGE)
            )
        return
    verdict = release._national_check(
        _ANCHOR_FEED_STAGE, stage_evidence(_ANCHOR_FEED_STAGE)
    )
    # The gate's own verdict, as the build records it.
    assert verdict == GateResult(
        name=_SPECS["us_esi_anchor_feed"].legacy_name,
        passed=False,
        failures=("us_esi_anchor_feed: stand-in.",),
    )
    pass_national_stages_before(
        release, NATIONAL_END_STAGE, args, skip=(*reached, _ANCHOR_FEED_STAGE)
    )
    assert _end(release) is None
    part = _results(release, args)
    assert part["run"]["waivers"] == {
        "us_national_ledger_feed_pin": ["--allow-unpinned-feed"],
        _ANCHOR_FEED: ["--allow-unpinned-feed"],
    }
    row = _outcomes(part)[_ANCHOR_FEED]
    assert (row["status"], row["blocking"], row["waived"]) == ("failed", False, True)
    assert part["stopped_at"] is None


def test_a_waived_failure_at_a_waiting_place_joins_no_release_line(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_esi_anchor_feed"})
    for allowed in (False, True):
        _open(release, _args(tmp_path, allow_unpinned_feed=allowed))
        checked = release._national_waiting_check(
            _ANCHOR_FEED_STAGE, stage_evidence(_ANCHOR_FEED_STAGE), degraded=True
        )
        assert checked.verdict.passed is False
        assert checked.blocks is not allowed
        assert checked.enforced is (None if allowed else checked.verdict)


def test_an_allow_flag_does_not_excuse_a_gate_that_could_not_measure(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release)

    def crashes(facts):
        raise KeyError("feed facts")

    args = _args(tmp_path, allow_unpinned_feed=True)
    _open(release, args)
    pass_national_stages_before(release, _ANCHOR_FEED_STAGE, args)
    monkeypatch.setitem(
        vars(release), "us_esi_premiums_anchor_feed_mismatches", crashes
    )
    with pytest.raises(StageBlockedError) as stopped:
        release._national_check(_ANCHOR_FEED_STAGE, stage_evidence(_ANCHOR_FEED_STAGE))
    assert stopped.value.blocking_gate_ids == (_ANCHOR_FEED,)
    row = _outcomes(_results(release, args))[_ANCHOR_FEED]
    assert "evaluation_error" in row["details"]
    assert row["waived"] is False


# ---------------------------------------------------------------------------
# A sample build
# ---------------------------------------------------------------------------


def test_a_sample_builds_results_state_its_reduction(tmp_path, release) -> None:
    def settings(**overrides) -> dict:
        args = _dry_args(tmp_path, **overrides)
        _open(release, args)
        assert release._finish_national_checks() is None
        return _results(release, args)["run"]

    sample = settings(**_sample(tmp_path))
    assert sample["reduced_build"] == {"sample_fraction": 0.05, "household_cap": None}
    assert sample["release_candidate"] is False
    # A sample that holds every household is still a sample build.
    whole = settings(**{**_sample(tmp_path), "sample": {"fraction": 1}})
    assert whole["reduced_build"] == {"sample_fraction": 1.0, "household_cap": None}
    assert whole["release_candidate"] is False
    full = settings()
    assert full["reduced_build"] is None
    assert full["release_candidate"] is True


def test_a_sample_build_lets_through_what_its_entries_declare_and_nothing_else(
    tmp_path, monkeypatch, release
) -> None:
    """Every check fails. Each entry that declares ``size_dependent`` is
    recorded with its class and reason, and every other entry blocks."""

    stand_in_gates(
        monkeypatch,
        NATIONAL_PART,
        release,
        failing={entry.gate for entry in _ENTRIES.values()},
    )
    args = _args(tmp_path, **_sample(tmp_path))
    check_run = _open(release, args)
    applying: set[str] = set()
    for stage in applying_stages(release._national_gate_conditions(args)):
        if stage == NATIONAL_END_STAGE:
            continue
        checked = release._national_stage(
            stage, stage_evidence(stage), decide_at=NATIONAL_END_STAGE, degraded=True
        )
        applying |= set(checked.verdicts)
        assert not any(verdict.passed for verdict in checked.verdicts.values()), stage
        assert set(checked.blocking) == set(checked.verdicts) - set(_SIZE_DEPENDENT)
    assert set(_SIZE_DEPENDENT) <= applying
    assert _PREGNANCY not in _SIZE_DEPENDENT
    blocked = _end(release)
    assert blocked is not None
    assert not set(blocked.blocking_gate_ids) & set(_SIZE_DEPENDENT)
    part = _results(release, args)
    assert part["run"]["waivers"] == {}
    recorded = {
        entry_id: row["reduced_build_record"]
        for entry_id, row in _outcomes(part).items()
        if row["reduced_build_record"] is not None
    }
    assert recorded == {
        entry_id: declared.to_payload()
        for entry_id, declared in _SIZE_DEPENDENT.items()
    }
    assert check_run.size_dependence(_PREGNANCY) is None


def test_a_sample_build_goes_on_past_a_let_through_failure_at_its_place(
    tmp_path, monkeypatch, release
) -> None:
    farm = "us_national_farm_business_income"
    stand_in_gates(
        monkeypatch, NATIONAL_PART, release, failing={"us_farm_business_income_signal"}
    )
    _open(release, _args(tmp_path, **_sample(tmp_path)))
    result = release._national_stage("national.farm_business_income", object())
    assert result.decided is True
    assert result.blocking == ()
    assert result.verdicts[farm].passed is False
    assert result.verdicts[farm].failures == (
        "us_farm_business_income_signal: stand-in.",
    )


def test_a_sample_build_still_stops_on_a_check_that_declares_nothing(
    tmp_path, monkeypatch, release
) -> None:
    assert _PREGNANCY not in _SIZE_DEPENDENT
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    _open(release, _args(tmp_path, **_sample(tmp_path)))
    with pytest.raises(StageBlockedError, match=re.escape(f"[{_PREGNANCY}]")):
        release._national_check(_PREGNANCY_STAGE, object())


def test_lines_the_tool_writes_follow_their_entrys_declaration(
    tmp_path, release
) -> None:
    """The Medicaid quarantine line and the QRF register lines are entries of
    their own (2.1 · 5), each declaring the size dependence of the entry its
    lines followed: the final SSI take-up law and the tail check. A sample
    build lets their failures through with that reason, and a full build fails
    on them. The line of a Medicaid evaluation that crashed declares nothing,
    so it fails a sample build too."""

    assert not hasattr(release, "_enforced_lines_of")
    followed = {
        "us_national_medicaid_final_diagnostics_not_evaluated": (
            "us_national_ssi_take_up_final"
        ),
        "us_national_qrf_tail_register_current": "us_national_qrf_tail_concentration",
    }
    for entry_id, follows in followed.items():
        assert _SIZE_DEPENDENT[entry_id] == _SIZE_DEPENDENT[follows], entry_id
        _open(release, _args(tmp_path, **_sample(tmp_path)))
        assert release._national_lets_through(entry_id) is True
        _open(release, _args(tmp_path))
        assert release._national_lets_through(entry_id) is False
    assert "us_national_medicaid_final_diagnostics" not in _SIZE_DEPENDENT
    _open(release, _args(tmp_path, **_sample(tmp_path)))
    assert (
        release._national_lets_through("us_national_medicaid_final_diagnostics")
        is False
    )


# ---------------------------------------------------------------------------
# The release checks: four entries in one stage
# ---------------------------------------------------------------------------


def _failing_release_evidence(target: float | None = 5.0) -> EvidenceContext:
    """A solve that fails every release check: a rising loss, a target of
    ``target`` no household supports, and a critical target and SOI Table 1.4
    rows its diagnostics lack."""

    result = SimpleNamespace(
        initial_loss=1.0,
        final_loss=2.0,
        diagnostics=[
            SimpleNamespace(
                name="snap_ak@2024",
                target=target,
                initial_estimate=0.0,
                final_estimate=0.0,
                relative_error=-1.0,
            )
        ],
        problem=None,
        skipped=(),
    )
    spec = _SPECS["us_release_gate_failures"]
    return EvidenceContext(
        artifacts={
            **{key: None for key in spec.artifact_keys},
            "release_gates_target_registry": None,
            "calibration_result": result,
            "target_compilation": {
                "dropped_target_names": [],
                "gate_congressional_district_targets": False,
                "diagnostic_only_dropped_target_names": [],
            },
        }
    )


_RISING_LOSS = "Calibration final loss is worse than the initial loss (2.0 > 1.0)."
_ZERO_SUPPORT = (
    "1 positive fiscal targets have zero materialized support (examples: snap_ak@2024)."
)


@pytest.mark.parametrize("sample", [False, True])
def test_the_release_checks_are_decided_as_four_entries(
    tmp_path, release, sample
) -> None:
    """Every release check fails. A full build fails on each with the lines
    it had when they were one entry, and stops at their stage, on four
    entries; a sample build lets the three target-fit parts through and
    blocks on the rest."""

    context = _failing_release_evidence()
    args = _args(tmp_path, **(_sample(tmp_path) if sample else {}))
    _open(release, args)
    pass_national_stages_before(
        release, NATIONAL_END_STAGE, args, skip=(NATIONAL_RELEASE_CHECKS_STAGE,)
    )

    summary, failures, crashes = release._evaluate_release_checks(
        context, degraded=False
    )

    result = context.artifacts["calibration_result"]
    critical = release._release_critical_target_fit_failures(result)
    table_1_4 = release._release_soi_table_1_4_national_dollar_fit_failures(result)
    assert critical and table_1_4
    target_fits = [_ZERO_SUPPORT, *critical, *table_1_4]
    expected = [_RISING_LOSS, *(() if sample else target_fits)]
    assert summary == failures == expected
    assert crashes == []
    with pytest.MonkeyPatch.context() as at_the_end:
        stand_in_gates(at_the_end, NATIONAL_PART, release)
        blocked = _end(release)
    assert blocked is not None
    assert blocked.stopped_at == NATIONAL_RELEASE_CHECKS_STAGE
    assert blocked.blocking_gate_ids == _RELEASE_CHECKS[: 1 if sample else 4]
    rows = _outcomes(_results(release, args))
    assert [rows[entry_id]["status"] for entry_id in _RELEASE_CHECKS] == ["failed"] * 4
    assert [
        rows[entry_id]["reduced_build_record"] is not None
        for entry_id in _RELEASE_CHECKS
    ] == [False, *([sample] * 3)]
    assert rows["us_national_release_zero_support_targets"]["failures"] == [
        _ZERO_SUPPORT
    ]


def test_a_release_check_that_crashes_is_one_more_line_under_earlier_failures(
    tmp_path, release
) -> None:
    # Degraded mode (microcosm#547): a target that is no number crashes the
    # zero-support check alone. It adds its line, the other three keep
    # theirs, and the record carries no summary. With no earlier failure on
    # record, the build stops on the crash.
    _open(release, _args(tmp_path))
    context = _failing_release_evidence(target=None)

    summary, failures, crash_lines = release._evaluate_release_checks(
        context, degraded=True
    )

    assert summary is None
    assert len(crash_lines) == 1
    assert crash_lines[0].startswith(
        "Release gate evaluation crashed in degraded mode; recorded instead of "
        "masking earlier failures: float()"
    )
    assert failures[0] == _RISING_LOSS
    assert any(line.startswith("Critical fiscal target ") for line in failures)
    assert any(
        line.startswith("SOI Table 1.4 national dollar fit failed: ")
        for line in failures
    )
    _open(release, _args(tmp_path))
    with pytest.raises(RuntimeError, match=re.escape(f"[{_RELEASE_CHECKS[1]}]")):
        release._evaluate_release_checks(context, degraded=False)


def test_main_evaluates_the_release_checks_once_and_keeps_every_line(release) -> None:
    body = _main_body(release)
    (assign,) = [
        node
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "_evaluate_release_checks"
    ]
    assert ast.unparse(assign.targets[0]) == (
        "(release_gate_summary, gate_failures, release_gate_crashes)"
    )
    (degraded,) = [
        ast.unparse(keyword.value)
        for keyword in assign.value.keywords
        if keyword.arg == "degraded"
    ]
    # An export check whose block waits for the release checks keeps them in
    # degraded mode too (microcosm#779).
    # Under --checks report the failures the run went on past count too.
    assert degraded == (
        "_failures_on_record(early_terminal_gate_failures) or pending_terminal_blocks"
    )
    assert "early_terminal_gate_failures.extend(release_gate_crashes)" in [
        ast.unparse(statement) for statement in body
    ]


# ---------------------------------------------------------------------------
# A dry run
# ---------------------------------------------------------------------------


def test_a_dry_run_stops_where_a_build_would_with_the_builds_block(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _dry_args(tmp_path)
    check_run = _open(release, args)
    assert check_run.mode == "report"
    reached = pass_national_stages_before(release, _PREGNANCY_STAGE, args)
    with pytest.raises(StageBlockedError) as stopped:
        release._national_check(_PREGNANCY_STAGE, object())
    assert stopped.value.blocking_gate_ids == (_PREGNANCY,)
    assert stopped.value.stopped_at == _PREGNANCY_STAGE
    assert str(stopped.value).startswith(
        f"Checks stopped the build at stage {_PREGNANCY_STAGE!r}"
    )
    assert f"[{_PREGNANCY}] us_pregnancy_signal: stand-in." in str(stopped.value)
    # Its check run recorded the failure without blocking.
    assert release._finish_national_checks() is None
    part = _results(release, args)
    assert part["run"]["mode"] == "report"
    assert part["stopped_at"] is None
    statuses = _stage_statuses(part)
    assert "unreached" not in statuses.values()
    assert {statuses[stage] for stage in reached} == {"passed"}
    assert statuses[_PREGNANCY_STAGE] == "failed"
    assert _outcomes(part)[_PREGNANCY]["status"] == "failed"
    assert not args.out.exists()


def _run_main_as_a_dry_run(monkeypatch, release, dry_run) -> int:
    monkeypatch.setattr(release, "_main", dry_run)
    with pytest.raises(SystemExit) as stopped:
        release.main([])
    return stopped.value.code


def test_a_dry_run_records_every_stage_at_its_stop_point(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    args = _dry_args(tmp_path)
    after_the_solve = _STAGES[_STAGES.index(NATIONAL_LAST_STAGE_BEFORE_THE_SOLVE) + 1 :]

    def dry_run(argv):
        _open(release, args)
        # The dry run stops before the solve.
        pass_national_stages_before(release, after_the_solve[0], args)
        release._finish_national_checks()
        return 0

    assert _run_main_as_a_dry_run(monkeypatch, release, dry_run) == 0
    part = _results(release, args)
    assert part["finished"] is True
    assert part["stopped_at"] is None
    for entry_id, row in _outcomes(part).items():
        if entry_id in _CONDITIONAL:
            assert row["status"] == "not_applicable", entry_id
        elif _ENTRIES[entry_id].phase in after_the_solve:
            assert row["status"] == "evidence_absent", entry_id
        else:
            assert row["status"] == "passed", entry_id
    with pytest.raises(RuntimeError, match=_NO_OPEN_RUN):
        current_check_run(NATIONAL_PART)


def test_a_dry_run_the_release_refuses_still_writes_its_results(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _dry_args(tmp_path)
    refused = []

    def dry_run(argv):
        release._ACTIVE_DRY_RUN = SimpleNamespace(
            refused=lambda error: refused.append(error) or 1
        )
        _open(release, args)
        pass_national_stages_before(release, _PREGNANCY_STAGE, args)
        release._national_check(_PREGNANCY_STAGE, object())

    assert _run_main_as_a_dry_run(monkeypatch, release, dry_run) == 1
    (error,) = refused
    assert isinstance(error, StageBlockedError)
    assert _outcomes(_results(release, args))[_PREGNANCY]["status"] == "failed"


# ---------------------------------------------------------------------------
# The run's end
# ---------------------------------------------------------------------------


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


def test_a_finished_build_completes_its_staging_run_once(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    args = _args(tmp_path)
    emitter = _Recorder()
    progress = _Recorder(emitter)
    monkeypatch.setattr(release, "_ACTIVE_EMITTER", emitter)

    def build(argv):
        _open(release, args)
        pass_national_stages_before(release, NATIONAL_END_STAGE, args)
        assert _end(release) is None
        release._ACTIVE_PROGRESS = progress
        progress.complete()
        return None

    monkeypatch.setattr(release, "_main", build)
    release.main([])
    part = _results(release, args)
    assert part["finished"] is True and part["stopped_at"] is None
    assert progress.calls == [("complete", None)]
    assert emitter.calls == [("complete", None)]
    with pytest.raises(RuntimeError, match=_NO_OPEN_RUN):
        current_check_run(NATIONAL_PART)


def test_a_build_a_stage_stops_fails_its_staging_run_once(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path)
    emitter = _Recorder()
    progress = _Recorder(emitter)
    monkeypatch.setattr(release, "_ACTIVE_EMITTER", emitter)

    def build(argv):
        _open(release, args)
        release._ACTIVE_PROGRESS = progress
        pass_national_stages_before(release, _PREGNANCY_STAGE, args)
        release._national_check(_PREGNANCY_STAGE, object())

    monkeypatch.setattr(release, "_main", build)
    with pytest.raises(StageBlockedError, match=re.escape(f"[{_PREGNANCY}]")):
        release.main([])
    assert progress.calls == [("fail", "StageBlockedError")]
    assert emitter.calls == [("fail", "StageBlockedError")]
    assert _results(release, args)["stopped_at"] == _PREGNANCY_STAGE
    with pytest.raises(RuntimeError, match=_NO_OPEN_RUN):
        current_check_run(NATIONAL_PART)


class _StagingRun:
    """A stand-in staging run bundle: how the build closed it."""

    def __init__(self) -> None:
        self.closed: list[tuple[object, ...]] = []

    def fail(self, error, *, error_code, failure_class) -> None:
        self.closed.append(("failed", error_code, failure_class))

    def block(self, *, phase, blocking_gate_ids, blocking_failure_count) -> None:
        self.closed.append(("blocked", phase))


def test_a_stage_stop_closes_the_staging_run_as_a_stop_in_code_did(
    tmp_path, monkeypatch, release
) -> None:
    # A gate the build decided in code stopped it with a RuntimeError, which
    # closed its staging run failed, with the generic failure class. A
    # stage's stop, with or without the place's hint, closes it the same way;
    # the refusal at the end of the build still closes it blocked.
    stand_in_gates(monkeypatch, NATIONAL_PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path)
    _open(release, args)
    pass_national_stages_before(release, _PREGNANCY_STAGE, args)
    with pytest.raises(StageBlockedError) as stopped:
        release._national_check(_PREGNANCY_STAGE, object())
    hinted = RuntimeError(f"{stopped.value}\nA hint.")
    hinted.__cause__ = stopped.value
    closed = {}
    for name, error in (
        ("in code", RuntimeError("Release gates failed: Pregnancy signal failed")),
        ("stage", stopped.value),
        ("stage with a hint", hinted),
        ("end of the build", release._BuildFailedReleaseGatesError(["a release line"])),
    ):
        run = _StagingRun()
        release._close_run(error, run)
        closed[name] = run.closed
    assert closed == {
        "in code": [("failed", "BUILD_FAILED", "error")],
        "stage": [("failed", "BUILD_FAILED", "error")],
        "stage with a hint": [("failed", "BUILD_FAILED", "error")],
        "end of the build": [("blocked", "release_gates")],
    }


# ---------------------------------------------------------------------------
# The gates evaluated outside a build
# ---------------------------------------------------------------------------


_EXPORT_FRAME, _REFERENCE_RECORD, _RECEIPTS = object(), object(), {"x": object()}


def _input_mass_context() -> EvidenceContext:
    return EvidenceContext(
        frame=_EXPORT_FRAME,
        artifacts={
            "export_input_mass_reference": _REFERENCE_RECORD,
            "export_input_mass_reviewed_exclusions": _RECEIPTS,
        },
    )


def _recording_input_mass_gate(monkeypatch, release) -> list[tuple]:
    seen: list[tuple] = []

    def gate(export_frame, reference, **kwargs):
        seen.append((export_frame, reference, kwargs))
        return GateResult(
            name=_SPECS["us_export_input_mass_parity"].legacy_name, passed=True
        )

    monkeypatch.setitem(vars(release), "_export_input_mass_gate", gate)
    return seen


def test_a_gate_outside_a_build_runs_through_its_binding(monkeypatch, release) -> None:
    # The scorers', the probe's and the dry run's checks: the binding calls
    # the gate this tool's namespace holds, nothing is recorded or blocked.
    calls = []
    failing = GateResult(
        name=_SPECS["us_target_profile_coverage"].legacy_name,
        passed=False,
        failures=("short.",),
        details={"missing": 1},
    )

    def coverage(target_specs, requirements):
        calls.append((target_specs, requirements))
        return failing

    monkeypatch.setitem(vars(release), "target_profile_coverage_gate", coverage)
    verdict = release._national_gate_verdict(
        "us_national_target_profile_coverage",
        EvidenceContext(
            artifacts={
                "target_specs": "specs",
                "target_coverage_requirements": "requirements",
            }
        ),
    )
    assert calls == [("specs", "requirements")]
    assert verdict == failing
    with pytest.raises(RuntimeError, match=_NO_OPEN_RUN):
        current_check_run(NATIONAL_PART)
    # The export input-mass entry's values are pinned to the constants its
    # gate reads (microcosm#2088), so its binding passes the evidence alone:
    # the export frame, the run's reference record and its receipts.
    seen = _recording_input_mass_gate(monkeypatch, release)
    mass = "us_national_export_input_mass"
    release._national_gate_verdict(mass, _input_mass_context())
    assert seen == [
        (_EXPORT_FRAME, _REFERENCE_RECORD, {"reviewed_exclusions": _RECEIPTS})
    ]


def test_outside_a_build_a_gate_that_raises_raises(monkeypatch, release) -> None:
    def crashes(frame):
        raise ValueError("no person table")

    monkeypatch.setitem(vars(release), "_health_input_signal_gate", crashes)
    with pytest.raises(ValueError, match="no person table"):
        release._national_gate_verdict(
            "us_national_health_input", EvidenceContext(frame=object())
        )
    with pytest.raises(KeyError, match="us_national_elsewhere"):
        release._national_gate_verdict("us_national_elsewhere", EvidenceContext())


def test_a_gate_value_is_what_the_gate_returned(monkeypatch, release) -> None:
    def stored(frame, *, stage):
        return ["a refused column"], {"stage": stage}

    monkeypatch.setitem(vars(release), "_stored_input_gate_failures", stored)
    assert release._national_gate_value(
        "us_national_stored_inputs",
        EvidenceContext(
            frame=object(), artifacts={"stored_inputs_stage": "export frame"}
        ),
    ) == (["a refused column"], {"stage": "export frame"})


def test_a_place_keeps_what_its_gate_returned(tmp_path, monkeypatch, release) -> None:
    # The tail survival receipt, which the place writes, comes back from the
    # check run's evaluation; a refusal leaves the verdict in its place.
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    receipt = {"passed": True, "columns": ["capital_gains"]}
    args = _args(tmp_path, **_EVERY_CONDITION)
    _open(release, args)
    presence = "national.capital_gains_tail_presence"
    pass_national_stages_before(release, presence, args)
    monkeypatch.setitem(
        vars(release),
        "assert_puf_capital_gains_tail_survives_selection",
        lambda candidate, selected, *, require_present: receipt,
    )
    assert release._national_tail_survival(presence, object(), object()) == receipt
    kept = GateReturnValue()
    assert (kept.value, kept.returned) == (None, False)
    release._national_gate_verdict(
        "us_national_capital_gains_tail_retention",
        EvidenceContext(
            frame=object(),
            artifacts={
                "tail_candidate_frame": object(),
                "tail_require_present": True,
                GATE_RETURN_VALUE: kept,
            },
        ),
    )
    assert (kept.value, kept.returned) == (receipt, True)


def _stub_dry_run_inputs(monkeypatch, release, pool):
    """Enter through the pooled H5 path with no feed, donors or engine."""
    from unittest.mock import Mock

    def stub(name, value=None):
        replacement = Mock(return_value=value)
        monkeypatch.setattr(release, name, replacement)
        return replacement

    stub("start_local_telemetry_emitter_service", Mock())
    stub("_BuildProgress")
    stub("_git_dirty", False)
    stub("_git_output", "a" * 40)
    authenticated = SimpleNamespace(
        path=Path("pool.h5"),
        publication_run_id="synthetic",
        verified_digest=lambda **kw: "b" * 64,
    )
    stub("_load_base_pool_if_identified", (pool, {}, authenticated))
    stub("_person_population", 1)
    stub("load_ledger_consumer_artifact", Mock(facts=()))
    registry = release.TargetRegistry((), country="us")
    compile_targets = stub("compile_us_fiscal_target_registry", registry)
    stub("apply_us_medicaid_enrollment_substitutions", (registry, ()))
    stub("_ssi_take_up_band_targets_from_registry", {"under_18": 1})
    stub("_se_health_columns", {})
    stub("_package_or_workspace_version", "test")
    stub("_staged_frame_sha256", "c" * 64)
    stub("_ssi_take_up_assignment_digest", "d" * 64)
    for name in (
        "require_se_health_draw",
        "_refuse_base_without_snap_fill_inputs",
        "_assert_cd_vintage_support_matches",
        "_read_base_location_attributes",
        "assert_validation_leaf_registry_current",
        "assert_release_input_coverage_manifest_current",
        "assert_take_up_contract_current",
        "assert_take_up_treatments_consistent",
        "_check_us_ledger_feed_row_contracts",
        "require_national_pension_deduction",
        "require_complete_us_s1501_attainment_cells",
        "us_fiscal_target_exclusion_receipt",
        "assert_target_parity_manifest_current",
        "_target_compilation_pooling",
        "_input_run_pooling",
        "us_ssi_take_up_reporter_source_ids",
        "fetch_scf_2022_summary_extract",
        "require_pinned_scf_2022_summary_extract",
        "fetch_sipp_2023_financial_asset_donor",
        "read_sipp_december_person_rows",
        "_snap_fill_asset_propensity",
        "load_scf_2022_financial_asset_donor",
        "build_sipp_2023_financial_asset_donor",
        "_scf_wealth_gate_record",
        "build_sipp_2023_ssi_disability_donor",
        "build_sipp_2023_head_start_donor",
        "build_sipp_2023_child_disability_donor",
        "_child_ssi_probe_amounts",
        "_ssi_person_uncapped_amount",
        "_ssi_assignment_priors_from_diagnostics",
        "ssi_take_up_prior_basis_from_diagnostics",
        "fetch_scf_2022_full_extract",
        "load_scf_2022_auto_loan_donor",
        "build_sipp_2023_vehicle_donor",
        "reference_person_rule_attributes",
        "build_sipp_2023_voluntary_filing_donor",
        "fetch_sipp_2023_tip_donor",
        "load_sipp_2023_tip_donor",
        "fetch_org_2024_donor",
        "load_org_2024_donor",
        "_check_se_health_columns",
        "PolicyEngineUSEngine",
        "_spm_composition_report",
    ):
        stub(name)
    return compile_targets


def _pass_frames_through_unrelated_stages(monkeypatch, release):
    # Always forward the incoming frame so a lost stage result stays lost.
    for name in (
        "with_us_snap_take_up_inputs",
        "with_us_snap_discretionary_exemption_inputs",
        "with_us_scf_wealth_inputs",
        "with_us_ssi_disability_criteria",
        "with_us_sipp_head_start_input",
        "with_us_scf_auto_loan_inputs",
        "with_us_sipp_vehicle_inputs",
        "with_us_voluntary_filing_input",
        "with_us_sipp_tip_inputs",
        "with_us_org_wages_inputs",
        "_with_aca_marketplace_source_outputs",
        "with_us_other_health_insurance_inputs",
    ):
        monkeypatch.setattr(release, name, lambda frame, *a, **kw: frame)
    for name in (
        "_with_social_security_component_value_repair",
        "_with_non_sch_d_cgd_value_repair",
        "with_us_ssdi_medicare_months",
        "with_us_se_health_inputs",
        "_with_medicaid_take_up_outputs",
        "_with_snap_state_take_up_outputs",
    ):
        monkeypatch.setattr(release, name, lambda frame, *a, **kw: (frame, {}))
    monkeypatch.setattr(
        release,
        "join_acs_release_predictors",
        lambda frame, **kw: SimpleNamespace(frame=frame, receipt={}),
    )
    reference = {"eligible_under_18": 1, "reporter_floor": 0}
    band = {
        "age_band": "under_18",
        "candidate_capacity": 1,
        "reporter_candidate_floor": 0,
        "assignment_prior": 1,
    }
    monkeypatch.setattr(
        release,
        "with_us_child_disability",
        lambda frame, **kw: (frame, {"reference": reference}),
    )
    monkeypatch.setattr(
        release,
        "with_us_ssi_take_up",
        lambda frame, **kw: (frame, {"age_bands": [band]}),
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_main_dry_run_grades_the_attainment_frame(
    tmp_path, monkeypatch, release, enabled
) -> None:
    from unittest.mock import Mock

    def frame(person):
        tables = {"person": person, "household": pd.DataFrame({"household_id": [1]})}
        return SimpleNamespace(table=tables.__getitem__, n=lambda key: len(tables[key]))

    person = pd.DataFrame({"source_year": [2024]})
    pool = frame(person)
    joined = frame(person.assign(**{release.US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN: [1]}))
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    compile_targets = _stub_dry_run_inputs(monkeypatch, release, pool)
    _pass_frames_through_unrelated_stages(monkeypatch, release)
    stage = Mock(wraps=release._cps_educational_attainment_stage_if_requested)
    monkeypatch.setattr(
        release, "_cps_educational_attainment_stage_if_requested", stage
    )
    load = Mock(return_value=object())
    join = Mock(return_value=(joined, {}))
    grade = Mock(return_value=())
    monkeypatch.setattr(release, "load_asec_attainment_sources", load)
    monkeypatch.setattr(release, "with_us_cps_educational_attainment", join)
    monkeypatch.setattr(release, "_release_dry_run_checks", grade)
    args = _dry_args(tmp_path)
    argv = [
        "--out",
        str(args.out),
        "--ledger-facts",
        str(tmp_path / "facts"),
        "--base-h5",
        str(tmp_path / "pool.h5"),
        "--dry-run-gates-report",
        str(args.dry_run_gates_report),
    ]
    if enabled:
        argv.append("--cps-educational-attainment")

    assert release._main(argv) == 0
    assert compile_targets.call_args.kwargs["attainment_targets"] is enabled
    stage.assert_called_once()
    assert stage.call_args.args[0] is pool
    assert stage.call_args.kwargs["receipt_path"] is None
    grade.assert_called_once()
    assert grade.call_args.kwargs["base_frame"] is (joined if enabled else pool)
    assert json.loads(args.dry_run_gates_report.read_text())["exit_code"] == 0
    row = _outcomes(_results(release, args))[_ATTAINMENT]
    if enabled:
        load.assert_called_once()
        assert list(load.call_args.args[0]) == [2024]
        join.assert_called_once_with(pool, sources=load.return_value)
        assert row["status"] == "passed"
    else:
        load.assert_not_called()
        join.assert_not_called()
        assert row["status"] == "not_applicable"
        assert "--cps-educational-attainment" in row["reason"]
    assert not args.out.exists()
