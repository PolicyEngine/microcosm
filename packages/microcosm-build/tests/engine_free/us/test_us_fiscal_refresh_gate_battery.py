"""The national release: the gate battery decides its gates (microcosm#1585 item 11).

``tools/build_us_fiscal_refresh_release.py`` evaluates each entry of its
part of ``us/checks.json`` (``national``) through the shared gate battery,
which stops the build only where its rule blocks under the run's
posture, conditions and waivers. A stage's gate stops the build at its site.
The end batch evaluates its entries without stopping, and the battery
decides the batch when it finishes. A full build is a release candidate, a
sample build is not, and a dry run records every stage without blocking.
These tests drive those seams with stand-in gates; no release is built.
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
from microcosm.build.gate_battery import (
    EvidenceContext,
    GateBatteryBlockedError,
    GateStatus,
    ReducedBuild,
)
from microcosm.build.us_runtime.battery_bindings import (
    GATE_RETURN_VALUE,
    US_CHECK_SPECS,
    GateReturnValue,
)
from microcosm.build.us_runtime.gate_enforcement import (
    current_gate_enforcement,
    us_part_manifest,
)
from microcosm.build.us_runtime.gate_shadow import US_GATE_SHADOW_SWITCH
from test_support.microcosm_build.us_gate_shadow import (
    gate_namespace,
    load_us_gate_tool,
    stand_in_gates,
    us_gate_tool_path,
)

_PART = "national"
_MANIFEST = us_part_manifest(_PART)
_ENTRIES = {entry.id: entry for entry in _MANIFEST.gates}
_SPECS = {entry.gate: US_CHECK_SPECS[entry.gate] for entry in _MANIFEST.gates}
_RELEASE_ID = "microcosm-us-test"
_NOT_ARMED = "no 'national' gate battery is armed"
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
#: The four entries of the release checks, in the order they are evaluated.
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
    "us_national_exact_k_frozen_register_fit": "exact_k_arm",
    "us_national_exact_k_puf_capital_gains_tail": "exact_k_arm",
    "us_national_cps_educational_attainment": "cps_educational_attainment",
    "us_national_scf_education_debt": "scf_education_debt",
}
#: The site helpers that stop the build where the battery blocks.
_STAGE_HELPERS = frozenset(
    {
        "_national_gate",
        "_national_gates",
        "_national_frame_gate",
        "_national_tail_survival",
    }
)
_PREGNANCY = "us_national_pregnancy"


@pytest.fixture
def release(monkeypatch):
    module = load_us_gate_tool(_PART)
    monkeypatch.setattr(module, "_ACTIVE_EMITTER", None, raising=False)
    monkeypatch.setattr(module, "_ACTIVE_PROGRESS", None, raising=False)
    monkeypatch.setattr(module, "_ACTIVE_DRY_RUN", None, raising=False)
    module._disarm_national_gate_battery()
    yield module
    module._disarm_national_gate_battery()


def _args(tmp_path, **overrides):
    values = {
        "out": tmp_path / "out",
        "dry_run_gates_report": None,
        "sample": None,
        "sample_receipt": None,
        "allow_input_mass_drift": False,
        "allow_ecps_parity_gaps": False,
        "allow_input_coverage_gaps": False,
        "allow_esi_premium_gaps": False,
        "allow_unpinned_feed": False,
        "allow_qrf_tail_concentration": False,
        "selection_source_h5": None,
        "selection_source_manifest": None,
        "exact_k": None,
        "cps_educational_attainment": False,
        "scf_education_debt": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _sample(tmp_path) -> dict[str, object]:
    return {
        "sample": {"sampled_h5_sha256": "0" * 64, "fraction": 0.05},
        "sample_receipt": tmp_path / "receipt.json",
    }


def _arm(release, args):
    return release._arm_national_gate_battery(args, release_id=_RELEASE_ID)


def _report(release, args) -> dict:
    return json.loads(release._national_gate_battery_report_path(args).read_text())


def _applies(release, args, entry) -> bool:
    condition = entry.applies_when
    return (
        condition is None
        or release._national_gate_conditions(args)[condition.condition]
    )


def _evidence(entry) -> EvidenceContext:
    """Evidence of the right shape; the stand-in gates ignore its values."""

    spec = _SPECS[entry.gate]
    return EvidenceContext(
        frame=object() if spec.needs_frame else None,
        artifacts={key: object() for key in spec.artifact_keys},
    )


def _order(entry) -> tuple[int, int]:
    return _MANIFEST.phases.index(entry.phase), list(_ENTRIES).index(entry.id)


_FIRST_TERMINAL = min(
    (entry for entry in _ENTRIES.values() if entry.phase == "national.end"), key=_order
)


def _pass_entries(release, args, *, before=None, skip=()) -> list[str]:
    """Evaluate, as the build reaches them, the entries that apply on this
    run: every one, or those the build reaches before ``before``."""

    evaluated = []
    for entry in sorted(_ENTRIES.values(), key=_order):
        if before is not None and _order(entry) >= _order(before):
            break
        if entry.id in skip or not _applies(release, args, entry):
            continue
        release._national_gate(entry.id, _evidence(entry))
        evaluated.append(entry.id)
    return evaluated


def _injected(spec, entry_id: str, fault: str, line: str):
    failing = GateResult(name=spec.legacy_name, passed=False, failures=(line,))

    def injected(*args, **kwargs):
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


def _site_calls() -> dict[str, set[str]]:
    """Each entry id a site of the tool names, with the helpers naming it."""

    tree = ast.parse(us_gate_tool_path(_PART).read_text(encoding="utf-8"))
    calls: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _STAGE_HELPERS | {"_national_batched_gate"}
            and node.args
        ):
            continue
        first = node.args[0]
        names = first.elts if isinstance(first, (ast.Tuple, ast.List)) else [first]
        for name in names:
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                calls.setdefault(name.value, set()).add(node.func.id)
    return calls


# ---------------------------------------------------------------------------
# The tool and its battery
# ---------------------------------------------------------------------------


def test_the_tool_keeps_every_gate_its_bindings_call(release) -> None:
    tool = vars(release)
    names = {
        spec.gate.removeprefix("tool:")
        for spec in _SPECS.values()
        if spec.gate.startswith("tool:")
    }
    assert names and all(name in tool for name in names)


def test_every_terminal_entry_joins_the_batch_and_no_other_does(release) -> None:
    # The terminal batch evaluates its entries without stopping, so a failed
    # build still writes its H5 and record; a stage's gate stops the build at
    # its site. Two entries before the solve join the batch only in degraded
    # mode (microcosm#547), and one always does.
    calls = _site_calls()
    assert set(calls) == set(_ENTRIES)
    for entry_id, entry in _ENTRIES.items():
        if entry.phase == "national.end":
            assert calls[entry_id] == {"_national_batched_gate"}, entry_id
    batched_before_the_solve = {
        entry_id
        for entry_id, helpers in calls.items()
        if "_national_batched_gate" in helpers
        and _ENTRIES[entry_id].phase != "national.end"
    }
    assert batched_before_the_solve == {
        "us_national_degenerate_input",
        "us_national_ecps_parity",
        "us_national_retirement_distributions",
    }


def test_a_gate_site_outside_an_armed_run_raises(release) -> None:
    with pytest.raises(RuntimeError, match=_NOT_ARMED):
        release._national_frame_gate(_PREGNANCY, object())


def test_the_tool_reads_no_shadow_switch(tmp_path, monkeypatch, release) -> None:
    # The tests run with the US shadow switch off (tests/conftest.py); the
    # national release reads no switch, so its battery decides regardless.
    monkeypatch.setenv(US_GATE_SHADOW_SWITCH, "off")
    stand_in_gates(monkeypatch, _PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path)
    _arm(release, args)
    _pass_entries(release, args, before=_ENTRIES[_PREGNANCY])
    with pytest.raises(GateBatteryBlockedError) as stopped:
        release._national_frame_gate(_PREGNANCY, object())
    assert stopped.value.blocking_gate_ids == (_PREGNANCY,)


def test_a_passing_full_build_writes_a_shippable_report(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, _PART, release)
    args = _args(tmp_path, **_EVERY_CONDITION)
    battery = _arm(release, args)
    assert current_gate_enforcement(_PART) is battery
    assert battery.enforcing is True
    evaluated = _pass_entries(release, args)
    assert release._national_absent_evidence_lines() == []
    assert release._finish_national_gate_battery() is None
    # The battery finishes once; a second call does nothing.
    assert release._finish_national_gate_battery() is None
    report = _report(release, args)
    assert report["release_id"] == _RELEASE_ID
    assert report["release_candidate"] is True
    assert report["blocked_at_phase"] is None
    assert report["phases_evaluated"] == [
        "national.preflight",
        "national.assembled",
        "national.end",
    ]
    assert report["shippable"] is True
    assert sorted(evaluated) == sorted(_ENTRIES)
    assert {row["status"] for row in report["gates"].values()} == {"passed"}
    assert "waivers" not in report
    assert report["conditions"] == {
        "frozen_support_selection": True,
        "exact_k_arm": True,
        "cps_educational_attainment": True,
        "scf_education_debt": True,
    }


def test_the_report_sits_beside_the_builds_outputs(tmp_path, release) -> None:
    # Outside the build files certification places in a release; a dry run
    # writes nothing under --out, so its report goes beside its own.
    assert release._national_gate_battery_report_path(_args(tmp_path)) == (
        (tmp_path / "out").resolve()
        / "gate_battery/us_national.gate_battery_report.json"
    )
    dry = _args(tmp_path, dry_run_gates_report=tmp_path / "dry" / "gates.json")
    assert release._national_gate_battery_report_path(dry) == (
        (tmp_path / "dry").resolve()
        / "gates.gate_battery/us_national.gate_battery_report.json"
    )


def test_a_run_removes_an_earlier_report_when_it_arms(tmp_path, release) -> None:
    args = _args(tmp_path)
    stale = release._national_gate_battery_report_path(args)
    stale.parent.mkdir(parents=True)
    stale.write_text("{}\n")
    _arm(release, args)
    assert not stale.exists()


def test_main_arms_the_battery_once_after_refusing_a_certified_out(release) -> None:
    # The report never lands in a certified build's --out, and every gate
    # site runs with the battery armed.
    tree = ast.parse(Path(release.__file__).read_text(encoding="utf-8"))
    (main_fn,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    ]
    statements = [ast.unparse(statement) for statement in main_fn.body]
    refusal = statements.index("_refuse_reusing_a_certified_build(args.out.resolve())")
    arms = [
        index
        for index, statement in enumerate(statements)
        if statement.startswith("_arm_national_gate_battery(")
    ]
    sites = [
        index
        for index, statement in enumerate(main_fn.body)
        for call in ast.walk(statement)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and (
            call.func.id in _STAGE_HELPERS | {"_national_batched_gate"}
            or call.func.id == "_check_us_esi_anchor_against_feed"
        )
    ]
    assert len(arms) == 1
    assert refusal < arms[0] < min(sites)


# ---------------------------------------------------------------------------
# Fault injection: one failure per entry, which the battery blocks on
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry_id", list(_ENTRIES))
@pytest.mark.parametrize("fault", ["fails", "crashes"])
def test_an_injected_fault_blocks_the_build_at_its_entry(
    tmp_path, monkeypatch, release, entry_id, fault
) -> None:
    # A run on which every entry applies.
    stand_in_gates(monkeypatch, _PART, release)
    args = _args(tmp_path, **_EVERY_CONDITION)
    entry = _ENTRIES[entry_id]
    spec = _SPECS[entry.gate]
    target, name = gate_namespace(release, spec.gate)
    line = f"{entry_id}: injected failure."
    _arm(release, args)
    if entry.phase != "national.end":
        reached = _pass_entries(release, args, before=entry)
        monkeypatch.setitem(target, name, _injected(spec, entry_id, fault, line))
        with pytest.raises(GateBatteryBlockedError) as stopped:
            release._national_gate(entry_id, _evidence(entry))
        blocked = stopped.value
    else:
        # The terminal batch: the entry stops nothing at its site, and the
        # battery blocks on it when it finishes.
        reached = _pass_entries(release, args, skip=(entry_id,))
        monkeypatch.setitem(target, name, _injected(spec, entry_id, fault, line))
        if fault == "crashes":
            # With no earlier failure on record, a crash still stops the
            # build at its site, as before the battery decided.
            with pytest.raises(RuntimeError, match=re.escape(f"[{entry_id}]")):
                release._national_batched_gate(
                    entry_id, _evidence(entry), degraded=False
                )
        else:
            checked = release._national_batched_gate(
                entry_id, _evidence(entry), degraded=False
            )
            assert checked.blocks is True
            assert checked.verdict.passed is False
            assert checked.verdict.failures == (line,)
            assert checked.enforced is checked.verdict
        blocked = release._finish_national_gate_battery()
        assert blocked is not None
    assert blocked.blocking_gate_ids == (entry_id,)
    message = str(blocked)
    assert message.startswith(f"Gate battery blocked at phase {entry.phase!r}")
    assert f"[{entry_id}]" in message
    report = _report(release, args)
    assert report["blocked_at_phase"] == entry.phase
    assert report["shippable"] is False
    row = report["gates"][entry_id]
    assert row["status"] == "failed"
    if fault == "fails":
        assert row["failures"] == [line]
    else:
        assert "evaluation_error" in row["details"]
    for other, other_row in report["gates"].items():
        if other in reached:
            assert other_row["status"] == "passed", other
        elif other != entry_id:
            assert other_row["status"] == "unreached", other


def test_a_blocked_stage_writes_what_its_site_writes_then_stops(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, _PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path)
    stages = []
    telemetry = SimpleNamespace(stage=lambda name, **details: stages.append(details))
    _arm(release, args)
    _pass_entries(release, args, before=_ENTRIES[_PREGNANCY])
    with pytest.raises(RuntimeError) as stopped:
        release._national_frame_gate(
            _PREGNANCY,
            object(),
            telemetry=telemetry,
            telemetry_stage="pregnancy_gate",
            telemetry_message="Pregnancy signal gate failed.",
            on_block=lambda verdicts: f"{len(verdicts)} verdict on record.",
        )
    message = str(stopped.value)
    assert message.startswith("Gate battery blocked at phase 'national.assembled'")
    assert message.endswith("\n1 verdict on record.")
    assert isinstance(stopped.value.__cause__, GateBatteryBlockedError)
    assert stages == [
        {
            "status": "failed",
            "message": "Pregnancy signal gate failed.",
            "failures": ["us_pregnancy_signal: stand-in."],
        }
    ]


# ---------------------------------------------------------------------------
# The terminal batch
# ---------------------------------------------------------------------------


def _coverage_context() -> EvidenceContext:
    return EvidenceContext(frame=object(), artifacts={"release_engine": object()})


def test_a_terminal_failure_joins_the_batch_and_blocks_when_the_battery_finishes(
    tmp_path, monkeypatch, release
) -> None:
    coverage = "us_national_release_input_coverage"
    stand_in_gates(monkeypatch, _PART, release, failing={"us_release_input_coverage"})
    args = _args(tmp_path)
    _arm(release, args)
    _pass_entries(release, args, skip=(coverage,))
    checked = release._national_batched_gate(
        coverage, _coverage_context(), degraded=False
    )
    assert checked.blocks is True
    assert checked.error is None and checked.error_text == ""
    # The site's own record of the verdict carries the gate's name.
    assert checked.verdict == GateResult(
        name=_SPECS["us_release_input_coverage"].legacy_name,
        passed=False,
        failures=("us_release_input_coverage: stand-in.",),
    )
    blocked = release._finish_national_gate_battery()
    assert blocked is not None and blocked.blocking_gate_ids == (coverage,)
    # The refusal leads with the battery's block, then names every failure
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


def test_under_earlier_failures_a_terminal_crash_is_one_more_line(
    tmp_path, monkeypatch, release
) -> None:
    # Degraded mode (microcosm#547): with earlier failures on record a crash
    # is returned to its site, which records its own line instead of masking
    # them; off degraded mode it stops the build at its site.
    coverage = "us_national_release_input_coverage"
    stand_in_gates(monkeypatch, _PART, release)

    def crashes(frame, engine):
        raise KeyError("coverage manifest")

    monkeypatch.setitem(vars(release), "us_release_input_coverage_gate", crashes)
    args = _args(tmp_path)
    _arm(release, args)
    checked = release._national_batched_gate(
        coverage, _coverage_context(), degraded=True
    )
    assert checked.error == ("KeyError", "'coverage manifest'")
    assert checked.error_text == "KeyError: 'coverage manifest'"
    assert checked.error_message == "'coverage manifest'"
    assert checked.blocks is True
    assert release._national_gate_battery_in_use().outcome(coverage).status is (
        GateStatus.FAILED
    )
    _arm(release, args)
    with pytest.raises(RuntimeError, match=re.escape(f"[{coverage}]")):
        release._national_batched_gate(coverage, _coverage_context(), degraded=False)


@pytest.mark.parametrize("sample", [False, True])
def test_only_a_full_build_cannot_go_on_without_an_entrys_outcome(
    tmp_path, monkeypatch, release, sample
) -> None:
    stand_in_gates(monkeypatch, _PART, release)
    args = _args(tmp_path, **(_sample(tmp_path) if sample else {}))
    _arm(release, args)
    _pass_entries(release, args, skip=(_PREGNANCY,))
    lines = release._national_absent_evidence_lines()
    assert release._national_absent_evidence_lines(excluding=(_PREGNANCY,)) == []
    blocked = release._finish_national_gate_battery()
    if sample:
        assert lines == [] and blocked is None
    else:
        assert lines == [
            f"[{_PREGNANCY}] no outcome: the build reached its terminal batch "
            "without evaluating this entry at its site"
        ]
        assert blocked is not None and blocked.blocking_gate_ids == (_PREGNANCY,)
    report = _report(release, args)
    assert report["release_candidate"] is not sample
    assert report["gates"][_PREGNANCY]["status"] == "evidence_absent"
    assert report["shippable"] is False


def test_a_tail_register_that_never_loads_leaves_its_entry_without_an_outcome(
    tmp_path, monkeypatch, release
) -> None:
    # Review of #1635: under earlier failures a register that does not load
    # ahead of the gate's site is one more line, under the standing prefix
    # the owner register reads, and the build goes on; the entry has no
    # outcome, which a full build's terminal batch reports as absent evidence.
    stand_in_gates(monkeypatch, _PART, release)
    _arm(release, _args(tmp_path))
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
            size_dependent_lines=[],
        )
        == []
    )
    assert failures[-1].startswith(
        "QRF tail concentration failed: evaluation error under earlier gate "
        "failures: ValueError"
    )
    tail = "us_national_qrf_tail_concentration"
    assert release._national_gate_battery_in_use().outcome(tail) is None
    assert f"[{tail}] no outcome" in " ".join(release._national_absent_evidence_lines())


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
    stand_in_gates(monkeypatch, _PART, release)
    args = _args(tmp_path)
    _arm(release, args)
    evaluated = _pass_entries(release, args)
    assert set(evaluated) == set(_ENTRIES) - set(_CONDITIONAL)
    assert release._national_absent_evidence_lines() == []
    assert release._finish_national_gate_battery() is None
    report = _report(release, args)
    assert report["shippable"] is True
    for entry_id in _CONDITIONAL:
        row = report["gates"][entry_id]
        assert row["status"] == "not_applicable", entry_id
        assert row["reason"] == _ENTRIES[entry_id].applies_when.otherwise


_ATTAINMENT = "us_national_cps_educational_attainment"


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
    # The dry run's stop returns its report's exit code once its battery has
    # written its report.
    assert "return dry_run_exit" in {
        ast.unparse(node)
        for index in returns
        for node in ast.walk(main.body[index])
        if isinstance(node, ast.Return)
    }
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


def test_a_dry_run_without_the_flag_reports_the_attainment_entry_not_applicable(
    tmp_path, monkeypatch, release
) -> None:
    """Review of #1356: runs ``_main``'s own call of the stage in a dry run
    without the flag. The stage runs no gate, and the report gives the
    entry's reviewed reason for not applying."""

    stand_in_gates(monkeypatch, _PART, release)
    args = _dry_args(tmp_path)
    statement = _main_statement_calling(
        release, "_cps_educational_attainment_stage_if_requested"
    )
    assert ast.unparse(statement).startswith(
        "base_frame = _cps_educational_attainment_stage_if_requested(base_frame,"
    )
    _arm(release, args)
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
    assert release._national_gate_battery_in_use().outcome(_ATTAINMENT) is None
    assert release._finish_national_gate_battery() is None
    row = _report(release, args)["gates"][_ATTAINMENT]
    assert row["status"] == "not_applicable"
    assert "--cps-educational-attainment" in row["reason"]
    assert not (tmp_path / "build").exists()


@pytest.mark.parametrize("passed", [True, False])
def test_the_attainment_stage_gates_through_its_battery_entry(
    tmp_path, monkeypatch, release, passed
) -> None:
    frame = SimpleNamespace(
        table=lambda entity: pd.DataFrame({"source_year": [2024, 2025]})
    )
    stand_in_gates(monkeypatch, _PART, release)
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
        lambda base_frame, **_thresholds: GateResult(
            name=_SPECS["us_cps_educational_attainment_signal"].legacy_name,
            passed=passed,
            failures=() if passed else ("stand-in failure.",),
        ),
    )
    run = _args(tmp_path, cps_educational_attainment=True)
    _arm(release, run)
    _pass_entries(release, run, before=_ENTRIES[_ATTAINMENT])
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
            GateBatteryBlockedError,
            match=re.escape(f"[{_ATTAINMENT}] stand-in failure."),
        ):
            release._cps_educational_attainment_stage_if_requested(
                frame, args=args, telemetry=None, receipt_path=None
            )
    assert calls == [[2024, 2025]]
    outcome = release._national_gate_battery_in_use().outcome(_ATTAINMENT)
    expected = GateStatus.PASSED if passed else GateStatus.FAILED
    assert outcome is not None and outcome.status is expected


def test_every_waiver_flag_waives_only_entries_declared_waivable(
    tmp_path, release
) -> None:
    every_flag = _args(
        tmp_path,
        allow_input_mass_drift=True,
        allow_ecps_parity_gaps=True,
        allow_input_coverage_gaps=True,
        allow_esi_premium_gaps=True,
        allow_unpinned_feed=True,
        allow_qrf_tail_concentration=True,
    )
    waivers = release._national_gate_waivers(every_flag)
    assert set(waivers) == {
        entry_id for entry_id, entry in _ENTRIES.items() if entry.waivable
    }
    assert waivers["us_national_esi_anchor_feed"] == [
        "--allow-esi-premium-gaps",
        "--allow-unpinned-feed",
    ]
    assert release._national_gate_waivers(_args(tmp_path)) == {}
    # A sample build waives nothing: what it lets through, its entries declare.
    assert release._national_gate_waivers(_args(tmp_path, **_sample(tmp_path))) == {}


@pytest.mark.parametrize("allowed", [False, True])
def test_an_allow_flag_waives_a_failure_its_gate_measured(
    tmp_path, monkeypatch, release, allowed
) -> None:
    parity = "us_national_ecps_parity"
    stand_in_gates(monkeypatch, _PART, release, failing={"us_ecps_parity"})
    args = _args(tmp_path, allow_ecps_parity_gaps=allowed)
    _arm(release, args)
    reached = _pass_entries(release, args, before=_ENTRIES[parity])
    if not allowed:
        with pytest.raises(GateBatteryBlockedError, match=re.escape(f"[{parity}]")):
            release._national_frame_gate(parity, object())
        return
    verdict = release._national_frame_gate(parity, object())
    # The gate's own verdict, as the build records it.
    assert verdict == GateResult(
        name=_SPECS["us_ecps_parity"].legacy_name,
        passed=False,
        failures=("us_ecps_parity: stand-in.",),
    )
    assert release._national_blocks(parity) is False
    assert release._national_enforced(parity, verdict) is None
    _pass_entries(release, args, skip=(*reached, parity))
    assert release._finish_national_gate_battery() is None
    report = _report(release, args)
    assert report["waivers"] == {parity: ["--allow-ecps-parity-gaps"]}
    assert report["gates"][parity]["status"] == "failed"
    assert report["shippable"] is True


def test_an_allow_flag_does_not_excuse_a_gate_that_could_not_measure(
    tmp_path, monkeypatch, release
) -> None:
    parity = "us_national_ecps_parity"
    stand_in_gates(monkeypatch, _PART, release)

    def crashes(frame):
        raise KeyError("incumbent reference")

    monkeypatch.setitem(vars(release), "_ecps_parity_gate", crashes)
    args = _args(tmp_path, allow_ecps_parity_gaps=True)
    _arm(release, args)
    _pass_entries(release, args, before=_ENTRIES[parity])
    with pytest.raises(GateBatteryBlockedError) as stopped:
        release._national_frame_gate(parity, object())
    assert stopped.value.blocking_gate_ids == (parity,)
    assert "evaluation_error" in _report(release, args)["gates"][parity]["details"]


# ---------------------------------------------------------------------------
# A sample build
# ---------------------------------------------------------------------------


def test_a_sample_builds_run_states_its_reduction(tmp_path, release) -> None:
    battery = _arm(release, _args(tmp_path, **_sample(tmp_path)))
    assert battery.reduced_build == ReducedBuild(sample_fraction=0.05)
    assert battery.release_candidate is False
    # A sample that holds every household is still a sample build.
    whole = {**_sample(tmp_path), "sample": {"fraction": 1}}
    battery = _arm(release, _args(tmp_path, **whole))
    assert battery.reduced_build == ReducedBuild(sample_fraction=1.0)
    assert _arm(release, _args(tmp_path)).reduced_build is None


def test_a_sample_build_lets_through_what_its_entries_declare_and_nothing_else(
    tmp_path, monkeypatch, release
) -> None:
    """Every check fails. Each entry that declares ``size_dependent`` is
    recorded with its class and reason, and every other entry blocks."""

    stand_in_gates(
        monkeypatch,
        _PART,
        release,
        failing={entry.gate for entry in _ENTRIES.values()},
    )
    args = _args(tmp_path, **_sample(tmp_path))
    battery = _arm(release, args)
    applying = [entry for entry in _ENTRIES.values() if _applies(release, args, entry)]
    for entry in applying:
        checked = release._national_batched_gate(
            entry.id, _evidence(entry), degraded=True
        )
        assert checked.verdict.passed is False, entry.id
        assert checked.blocks is (entry.id not in _SIZE_DEPENDENT), entry.id
        assert release._national_blocks(entry.id) is checked.blocks, entry.id
    assert set(_SIZE_DEPENDENT) <= {entry.id for entry in applying}
    assert _PREGNANCY not in _SIZE_DEPENDENT
    blocked = release._finish_national_gate_battery()
    assert blocked is not None
    assert not set(blocked.blocking_gate_ids) & set(_SIZE_DEPENDENT)
    report = _report(release, args)
    assert report["reduced_build"] == {"sample_fraction": 0.05, "household_cap": None}
    assert "waivers" not in report
    recorded = {
        entry_id: row["reduced_build_record"]
        for entry_id, row in report["gates"].items()
        if "reduced_build_record" in row
    }
    assert recorded == {
        entry_id: declared.to_payload()
        for entry_id, declared in _SIZE_DEPENDENT.items()
    }
    assert battery.size_dependence(_PREGNANCY) is None


def test_a_sample_build_goes_on_past_a_let_through_failure_at_its_site(
    tmp_path, monkeypatch, release
) -> None:
    farm = "us_national_farm_business_income"
    stand_in_gates(
        monkeypatch, _PART, release, failing={"us_farm_business_income_signal"}
    )
    _arm(release, _args(tmp_path, **_sample(tmp_path)))
    verdict = release._national_frame_gate(farm, object())
    assert verdict.passed is False
    assert verdict.failures == ("us_farm_business_income_signal: stand-in.",)
    assert release._national_blocks(farm) is False


def test_a_sample_build_still_stops_on_a_check_that_declares_nothing(
    tmp_path, monkeypatch, release
) -> None:
    assert _PREGNANCY not in _SIZE_DEPENDENT
    stand_in_gates(monkeypatch, _PART, release, failing={"us_pregnancy_signal"})
    _arm(release, _args(tmp_path, **_sample(tmp_path)))
    with pytest.raises(GateBatteryBlockedError, match=re.escape(f"[{_PREGNANCY}]")):
        release._national_frame_gate(_PREGNANCY, object())


def test_lines_the_tool_writes_follow_their_entrys_declaration(
    tmp_path, release
) -> None:
    """The Medicaid quarantine line follows the final SSI take-up law, and the
    QRF register lines the tail check: a sample build lets them through with
    their entry's reason, and a full build fails on them."""

    for entry_id in (
        "us_national_ssi_take_up_final",
        "us_national_qrf_tail_concentration",
    ):
        lines = [f"{entry_id}: first line.", f"{entry_id}: second line."]
        _arm(release, _args(tmp_path, **_sample(tmp_path)))
        let_through: list[dict] = []
        assert (
            release._enforced_lines_of(entry_id, lines, let_through=let_through) == []
        )
        assert let_through == [
            {"line": line, "entry": entry_id, **_SIZE_DEPENDENT[entry_id].to_payload()}
            for line in lines
        ]
        _arm(release, _args(tmp_path))
        let_through = []
        assert (
            release._enforced_lines_of(entry_id, lines, let_through=let_through)
            == lines
        )
        assert let_through == []
    # A line that follows an entry declaring nothing fails a sample build too.
    _arm(release, _args(tmp_path, **_sample(tmp_path)))
    assert release._enforced_lines_of(_PREGNANCY, ["a line"], let_through=[]) == [
        "a line"
    ]


# ---------------------------------------------------------------------------
# The release checks: four entries at one place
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
            "release_gates_incumbent_diagnostics": {},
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


def _stand_in_all_but_the_release_checks(monkeypatch, release) -> None:
    names = [
        _SPECS[_ENTRIES[entry_id].gate].gate.removeprefix("tool:")
        for entry_id in _RELEASE_CHECKS
    ]
    gates = {name: vars(release)[name] for name in names}
    stand_in_gates(monkeypatch, _PART, release)
    for name, gate in gates.items():
        monkeypatch.setitem(vars(release), name, gate)


@pytest.mark.parametrize("sample", [False, True])
def test_the_release_checks_are_decided_as_four_entries(
    tmp_path, monkeypatch, release, sample
) -> None:
    """Every release check fails. A full build fails on each with the lines
    it had when they were one entry, and blocks at the same place, on four
    entries; a sample build lets the three target-fit parts through and
    blocks on the rest."""

    context = _failing_release_evidence()
    _stand_in_all_but_the_release_checks(monkeypatch, release)
    args = _args(tmp_path, **(_sample(tmp_path) if sample else {}))
    _arm(release, args)
    _pass_entries(release, args, skip=_RELEASE_CHECKS)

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
    blocked = release._finish_national_gate_battery()
    assert blocked is not None
    assert blocked.phase == "national.end"
    assert blocked.blocking_gate_ids == _RELEASE_CHECKS[: 1 if sample else 4]
    rows = _report(release, args)["gates"]
    assert [rows[entry_id]["status"] for entry_id in _RELEASE_CHECKS] == ["failed"] * 4
    assert [
        "reduced_build_record" in rows[entry_id] for entry_id in _RELEASE_CHECKS
    ] == [False, *([sample] * 3)]
    assert rows["us_national_release_zero_support_targets"]["failures"] == [
        _ZERO_SUPPORT
    ]


def test_a_release_check_that_crashes_is_one_more_line_under_earlier_failures(
    tmp_path, monkeypatch, release
) -> None:
    # Degraded mode (microcosm#547): a target that is no number crashes the
    # zero-support check alone. It adds its line, the other three keep
    # theirs, and the record carries no summary. With no earlier failure on
    # record, the build stops on the crash.
    _stand_in_all_but_the_release_checks(monkeypatch, release)
    _arm(release, _args(tmp_path))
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
    _arm(release, _args(tmp_path))
    with pytest.raises(RuntimeError, match=re.escape(f"[{_RELEASE_CHECKS[1]}]")):
        release._evaluate_release_checks(context, degraded=False)


def test_main_evaluates_the_release_checks_once_and_keeps_every_line(release) -> None:
    tree = ast.parse(Path(release.__file__).read_text(encoding="utf-8"))
    (main_fn,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    ]
    (assign,) = [
        node
        for node in ast.walk(main_fn)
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
    assert degraded == "bool(early_terminal_gate_failures) or pending_terminal_blocks"
    assert "early_terminal_gate_failures.extend(release_gate_crashes)" in [
        ast.unparse(statement) for statement in main_fn.body
    ]


# ---------------------------------------------------------------------------
# A dry run
# ---------------------------------------------------------------------------


def _dry_args(tmp_path, **overrides):
    return _args(
        tmp_path, dry_run_gates_report=tmp_path / "dry" / "gates.json", **overrides
    )


def test_a_dry_run_stops_where_a_build_would_with_the_builds_block(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, _PART, release, failing={"us_pregnancy_signal"})
    args = _dry_args(tmp_path)
    battery = _arm(release, args)
    assert battery.enforcing is False
    _pass_entries(release, args, before=_ENTRIES[_PREGNANCY])
    with pytest.raises(GateBatteryBlockedError) as stopped:
        release._national_frame_gate(_PREGNANCY, object())
    assert stopped.value.blocking_gate_ids == (_PREGNANCY,)
    assert str(stopped.value).startswith(
        "Gate battery blocked at phase 'national.assembled'"
    )
    # Its battery recorded the failure without blocking.
    assert release._finish_national_gate_battery() is None
    report = _report(release, args)
    assert report["blocked_at_phase"] is None
    assert report["phases_evaluated"] == [
        "national.preflight",
        "national.assembled",
        "national.end",
    ]
    assert report["gates"][_PREGNANCY]["status"] == "failed"
    assert not args.out.exists()


def test_a_dry_run_records_every_phase_at_its_stop_point(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, _PART, release)
    args = _dry_args(tmp_path)

    def dry_run(argv):
        _arm(release, args)
        # The dry run stops before the solve, so no terminal entry runs.
        _pass_entries(release, args, before=_FIRST_TERMINAL)
        release._finish_national_gate_battery()
        return 0

    monkeypatch.setattr(release, "_main", dry_run)
    with pytest.raises(SystemExit) as stopped:
        release.main([])
    assert stopped.value.code == 0
    report = _report(release, args)
    assert report["phases_evaluated"] == [
        "national.preflight",
        "national.assembled",
        "national.end",
    ]
    assert report["blocked_at_phase"] is None
    for entry_id, row in report["gates"].items():
        entry = _ENTRIES[entry_id]
        if entry_id in _CONDITIONAL:
            assert row["status"] == "not_applicable", entry_id
        elif entry.phase == "national.end":
            assert row["status"] == "evidence_absent", entry_id
        else:
            assert row["status"] == "passed", entry_id
    with pytest.raises(RuntimeError, match=_NOT_ARMED):
        current_gate_enforcement(_PART)


def test_a_dry_run_the_release_refuses_still_writes_its_report(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, _PART, release, failing={"us_pregnancy_signal"})
    args = _dry_args(tmp_path)
    refused = []

    def dry_run(argv):
        release._ACTIVE_DRY_RUN = SimpleNamespace(
            refused=lambda error: refused.append(error) or 1
        )
        _arm(release, args)
        _pass_entries(release, args, before=_ENTRIES[_PREGNANCY])
        release._national_frame_gate(_PREGNANCY, object())

    monkeypatch.setattr(release, "_main", dry_run)
    with pytest.raises(SystemExit) as stopped:
        release.main([])
    assert stopped.value.code == 1
    (error,) = refused
    assert isinstance(error, GateBatteryBlockedError)
    assert _report(release, args)["gates"][_PREGNANCY]["status"] == "failed"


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
    stand_in_gates(monkeypatch, _PART, release)
    args = _args(tmp_path)
    emitter = _Recorder()
    progress = _Recorder(emitter)
    monkeypatch.setattr(release, "_ACTIVE_EMITTER", emitter)

    def build(argv):
        _arm(release, args)
        _pass_entries(release, args)
        release._finish_national_gate_battery()
        release._ACTIVE_PROGRESS = progress
        progress.complete()
        return None

    monkeypatch.setattr(release, "_main", build)
    release.main([])
    assert _report(release, args)["shippable"] is True
    assert progress.calls == [("complete", None)]
    assert emitter.calls == [("complete", None)]
    with pytest.raises(RuntimeError, match=_NOT_ARMED):
        current_gate_enforcement(_PART)


def test_a_build_the_battery_stops_fails_its_staging_run_once(
    tmp_path, monkeypatch, release
) -> None:
    stand_in_gates(monkeypatch, _PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path)
    emitter = _Recorder()
    progress = _Recorder(emitter)
    monkeypatch.setattr(release, "_ACTIVE_EMITTER", emitter)

    def build(argv):
        _arm(release, args)
        release._ACTIVE_PROGRESS = progress
        _pass_entries(release, args, before=_ENTRIES[_PREGNANCY])
        release._national_frame_gate(_PREGNANCY, object())

    monkeypatch.setattr(release, "_main", build)
    with pytest.raises(GateBatteryBlockedError, match=re.escape(f"[{_PREGNANCY}]")):
        release.main([])
    assert progress.calls == [("fail", "GateBatteryBlockedError")]
    assert emitter.calls == [("fail", "GateBatteryBlockedError")]
    assert _report(release, args)["blocked_at_phase"] == "national.assembled"
    with pytest.raises(RuntimeError, match=_NOT_ARMED):
        current_gate_enforcement(_PART)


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
    # Before the switch a stage's gate stopped the build with a RuntimeError,
    # which closed its staging run failed, with the generic failure class.
    # The battery's stop, with or without the site's hint, closes it the same
    # way; the terminal batch's refusal still closes it blocked.
    stand_in_gates(monkeypatch, _PART, release, failing={"us_pregnancy_signal"})
    args = _args(tmp_path)
    _arm(release, args)
    _pass_entries(release, args, before=_ENTRIES[_PREGNANCY])
    with pytest.raises(GateBatteryBlockedError) as stopped:
        release._national_frame_gate(_PREGNANCY, object())
    hinted = RuntimeError(f"{stopped.value}\nA hint.")
    hinted.__cause__ = stopped.value
    closed = {}
    for name, error in (
        ("in code", RuntimeError("Release gates failed: Pregnancy signal failed")),
        ("battery", stopped.value),
        ("battery with a hint", hinted),
        ("terminal", release._BuildFailedReleaseGatesError(["a release line"])),
    ):
        run = _StagingRun()
        release._close_run(error, run)
        closed[name] = run.closed
    assert closed == {
        "in code": [("failed", "BUILD_FAILED", "error")],
        "battery": [("failed", "BUILD_FAILED", "error")],
        "battery with a hint": [("failed", "BUILD_FAILED", "error")],
        "terminal": [("blocked", "release_gates")],
    }


# ---------------------------------------------------------------------------
# Thresholds, and the gates evaluated outside a build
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


def test_a_gate_outside_a_build_runs_through_its_binding(
    tmp_path, monkeypatch, release
) -> None:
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
    with pytest.raises(RuntimeError, match=_NOT_ARMED):
        current_gate_enforcement(_PART)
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


def test_a_site_keeps_what_its_gate_returned(tmp_path, monkeypatch, release) -> None:
    # The tail survival receipt, which the site writes, rides the battery's
    # evaluation; a refusal leaves the verdict in its place.
    stand_in_gates(monkeypatch, _PART, release)
    receipt = {"passed": True, "columns": ["capital_gains"]}
    monkeypatch.setitem(
        vars(release),
        "assert_puf_capital_gains_tail_survives_selection",
        lambda candidate, selected, *, require_present: receipt,
    )
    _arm(release, _args(tmp_path, **_EVERY_CONDITION))
    assert (
        release._national_tail_survival(
            "us_national_capital_gains_tail_presence",
            object(),
            object(),
        )
        == receipt
    )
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
