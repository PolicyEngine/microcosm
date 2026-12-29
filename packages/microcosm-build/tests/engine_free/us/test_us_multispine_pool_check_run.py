"""The pool decides its checks through the shared check runner (microcosm#1585 item 11).

``tools/build_us_multispine_pool.py`` opens the ``pool`` part of
``us/checks.json`` around its build, and each place that has a stage's
evidence runs that stage through ``run_stage``. The pre-clone source
preparation runs the hours-worked stage: a failed check stops the build
there, as its ValueError did, and the part's results file records it.

The block-location case is in ``test_us_multispine_pool_block_location.py``,
beside the block draw's fixtures; the cases that run the tool's entry point,
which reads the US engine's variable metadata, are in
``tests/engine_workflow/us/test_us_multispine_pool_check_run.py``.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

import microcosm.build.gates as gates_module
from microcosm.build.check_run import (
    STEP_CHECK_RESULTS_DIRECTORY,
    StageBlockedError,
    open_check_run,
    run_stage,
)
from microcosm.build.gates import GateResult
from microcosm.build.us_runtime import hours_worked as hours_worked_module
from microcosm.build.us_runtime.battery_bindings import us_part_manifest
from microcosm.build.us_runtime.multispine_pool import (
    MultispinePoolResult,
    prepare_multispine_source_inputs_for_clone,
)
from microcosm.build.us_runtime.pool_checks import pool_end_verdicts
from microcosm.build.us_runtime.spine_assembly import assemble_spines
from test_support.microcosm_build import us_multispine_pool as pool_runtime_fixtures
from test_support.microcosm_build.us_pool_check_run import (
    open_pool_check_run,
    pool_check_results_path,
)
from test_support.microcosm_build.us_tool_checks import load_us_gate_tool


def test_a_failed_hours_worked_check_stops_the_pre_clone_preparation(
    tmp_path: Path,
) -> None:
    asec = pool_runtime_fixtures._real_pre_clone_source_frame()
    person = asec.table("person")
    person["weekly_hours_worked_before_lsr"] = [60.0, 65.0, 70.0, 75.0]
    person["hours_worked_last_week"] = [55.0, 60.0, 65.0, 70.0]
    person["weeks_worked"] = [40.0, 44.0, 48.0, 52.0]
    asec = asec.replace_tables(person=person)
    assembled = assemble_spines(
        {"asec": asec, "acs": pool_runtime_fixtures._source_frame(offset=100.0)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )

    with open_pool_check_run(tmp_path), pytest.raises(StageBlockedError) as raised:
        prepare_multispine_source_inputs_for_clone(
            assembled,
            acs_rent_donor=pool_runtime_fixtures._rent_donor(),
            hours_worked_check=pool_runtime_fixtures.pool_hours_worked_check,
        )

    message = str(raised.value)
    assert "[us_pool_hours_worked] worked share 1.000 outside plausibility band" in (
        message
    )
    assert "mean weekly hours among workers 67.5 outside" in message
    (part,) = json.loads(pool_check_results_path(tmp_path).read_text())["parts"]
    assert part["stopped_at"] == "pool.hours_worked"
    (stage,) = (row for row in part["stages"] if row["stage"] == "pool.hours_worked")
    (hours,) = stage["outcomes"]
    assert hours["entry"] == "us_pool_hours_worked"
    assert (hours["status"], hours["blocking"]) == ("failed", True)


@pytest.mark.parametrize("enforcing", [True, False])
def test_the_hours_worked_step_stops_on_a_failed_verdict_only_when_enforcing(
    enforcing: bool,
) -> None:
    # Under --checks report the pool's check returns the failed verdict
    # instead of stopping the build, and the step records it and goes on.
    failed = GateResult(
        name="hours_worked_signal", passed=False, failures=("fixture hours failure",)
    )

    def prepare():
        return prepare_multispine_source_inputs_for_clone(
            pool_runtime_fixtures.assembled_with_implausible_hours(),
            acs_rent_donor=pool_runtime_fixtures._rent_donor(),
            hours_worked_check=lambda _frame: failed,
            enforcing=enforcing,
        )

    if enforcing:
        with pytest.raises(ValueError, match="hours-worked signal gate failed"):
            prepare()
        return
    (hours,) = (
        receipt["kernel_receipt"]["hours_worked_signal_gate"]
        for receipt in prepare().receipt["suboperators"]
        if receipt["family"] == "hours_worked"
    )
    assert hours == {
        "name": "hours_worked_signal",
        "passed": False,
        "failures": ["fixture hours failure"],
        "details": {},
    }


def test_a_report_runs_failed_verdicts_mark_either_pool_not_ready(
    monkeypatch, tmp_path
) -> None:
    # A --checks report run goes on past a failed stage; at the pool's end its
    # failed verdicts join the pool's own end verdicts, which mark the pool
    # ready, in the manifest's agreement_gate.
    pool_tool = load_us_gate_tool("pool")
    monkeypatch.setattr(
        hours_worked_module,
        "us_hours_worked_signal_gate",
        lambda _frame: GateResult(
            name="hours_worked_signal",
            passed=False,
            failures=("fixture hours failure",),
        ),
    )
    with open_pool_check_run(tmp_path, mode="report") as run:
        run_stage("pool.hours_worked", object())
        run.finish()
        failed = pool_tool._report_run_failed_verdicts(run, held=())
        # A verdict the pool's end already holds isn't added twice.
        assert pool_tool._report_run_failed_verdicts(run, held=failed) == ()

    assert [(verdict.name, verdict.passed, verdict.failures) for verdict in failed] == [
        ("hours_worked_signal", False, ("fixture hours failure",))
    ]
    end = GateResult(name="immigration_composition", passed=True)
    stacked = pool_tool._with_report_failures(
        pool_tool.StackedPoolBuildResult(
            frame=None,
            stack_receipt={},
            assembly_receipt={},
            provenance_counts={},
            stage_receipts={},
            terminal_gates=(end,),
            release_id="fixture",
        ),
        failed,
    )
    assert stacked.simulation_ready is False
    assert pool_tool._stacked_gate_payload(stacked)["passed"] is False
    assert set(pool_tool._stacked_gate_payload(stacked)["gates"]) == {
        "immigration_composition",
        "hours_worked_signal",
    }
    legacy = MultispinePoolResult(
        frame=None,
        assembly_receipt={},
        provenance_counts={},
        stage_receipts={},
        agreement_gate=GateResult(name="us_spine_agreement", passed=True),
    )
    assert legacy.simulation_ready is True
    legacy = pool_tool._with_report_failures(legacy, failed)
    assert legacy.simulation_ready is False
    payload = pool_tool._agreement_payload(legacy)
    assert payload["passed"] is False
    assert set(payload["gates"]) == {"us_spine_agreement", "hours_worked_signal"}
    # An enforcing run has none to add, and the result stays as it is.
    assert pool_tool._with_report_failures(stacked, ()) is stacked


def test_the_end_checks_sealed_results_reach_the_pool_unchanged(tmp_path) -> None:
    # The stacked completeness and by-origin checks seal their results, and
    # the pool's manifest refuses a result whose seal is missing; the check
    # run hands the pool the very results the checks returned.
    sealed = {
        name: gates_module._sealed_stacked_gate_result(
            name=name, passed=True, failures=(), details={"fixture": name}
        )
        for name in ("us_stacked_completeness", "us_by_origin_battery")
    }
    tool = types.ModuleType("pool_tool_stand_in")
    tool.stacked_completeness_gate = lambda _frame, *, tail_manifest: sealed[
        "us_stacked_completeness"
    ]
    tool.by_origin_battery = lambda _frame, *, tail_manifest: sealed[
        "us_by_origin_battery"
    ]
    tool.us_immigration_composition_gate = lambda _frame, *, time_period: GateResult(
        name="immigration_composition", passed=True
    )

    with open_pool_check_run(tmp_path, tool=tool):
        run_stage("pool.immigration", object(), decide_at="pool.end", time_period=2024)
        verdicts = pool_end_verdicts(run_stage("pool.end", object(), tail_manifest={}))

    assert verdicts["us_pool_stacked_completeness"] is sealed["us_stacked_completeness"]
    assert verdicts["us_pool_by_origin_battery"] is sealed["us_by_origin_battery"]
    assert verdicts["us_pool_immigration_composition"].name == (
        "immigration_composition"
    )


def test_a_checkpoints_saved_stages_hold_the_outcomes_the_run_holds(
    monkeypatch, tmp_path
) -> None:
    # A resumed pool carries a checkpoint's saved stages as the run decided
    # them, so the saved file holds each outcome's details as the run's own
    # document does, keys the tool's build receipts leave out included.
    pool_tool = load_us_gate_tool("pool")
    details = {"target_regimes": [], "worked_share": 0.5}
    monkeypatch.setattr(
        hours_worked_module,
        "us_hours_worked_signal_gate",
        lambda _frame: GateResult(
            name="hours_worked_signal", passed=True, details=details
        ),
    )
    directory = tmp_path / STEP_CHECK_RESULTS_DIRECTORY

    with open_check_run(
        us_part_manifest("pool"),
        "pool",
        release_id="us-multispine-pool:test",
        results_path=tmp_path / "pool.check_results.json",
        save_path=directory / "unsaved.json",
        release_candidate=False,
        conditions={"location_rule_block_v1": False, "legacy_two_spine": False},
    ) as run:
        run_stage("pool.hours_worked", object())
        held = run.save()
        pool_tool._PoolCheckResults(run=run, directory=directory).save("assembled")

    saved = json.loads((directory / "assembled.json").read_text())
    (held_part,) = held["parts"]
    (saved_part,) = saved["parts"]
    assert saved_part["stages"] == [
        row for row in held_part["stages"] if row["stage"] == "pool.hours_worked"
    ]
    (outcome,) = saved_part["stages"][0]["outcomes"]
    assert outcome["details"] == details
