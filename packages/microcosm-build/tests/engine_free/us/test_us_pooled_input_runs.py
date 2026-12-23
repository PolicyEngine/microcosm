"""The US release's population-wide input runs in the shared worker pool.

Tracker task 2.3 · 2. With an ``_InputRunPooling`` request, each of the six
input runs in ``tools/build_us_fiscal_refresh_release.py`` (December SSI
amounts, the ACA source inputs, Medicaid and SNAP eligibility, and, through
``other_health_insurance``, the self-employed health limits and the
other-health-insurance premiums) writes its
household batches once to files under the build's ``--out``, starts one pool,
runs its per-batch function on one batch per unit in spawned workers, and
places each batch's values by ID in batch order. These tests replace the six
per-batch functions with engine-free stand-ins, in this process and in each
worker (``test_support.microcosm_build.us_pool_stand_ins``), and require:

- each run's output to be byte-identical to the run in this process, at one
  and three workers, on a frame whose rows are out of household order, with
  every batch run once, in a worker, with the run's refusal flag;
- a failure in a batch to be raised with the class and message the run in
  this process raises, the first one in batch order, and the batch files to
  be removed, also when placing a batch's values fails;
- a batch whose worker ran out of memory to run again in a new worker;
- each worker to keep one PolicyEngine-US adapter for every batch of the two
  health runs;
- ``serial``, one household batch, a machine with no room for one worker,
  and every caller without a request to run in this process, as before;
- each run's plan and pool report to be kept under the run's name (a
  whole-frame rerun's with ``_after_calibration``) and reported at the run's
  telemetry stage, and to reach ``build.input_run_workers`` in the
  calibration diagnostics;
- the pooled runner, which the local-area release's SSI, Medicaid and SNAP
  take-up runs share (tracker task 3.1 · 4a), to run the units it is handed on the
  batch files it is handed and leave the files to their writer, and a worker
  to set each unit's cells on its batch before the run.
"""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.other_health_insurance as other_health_insurance
from microcosm.build import stage_cost_model, stage_cost_readings
from microcosm.build.pool_planner import STAGES_PLANNED_WHEN_THEY_START
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from microcosm.build.us_runtime.household_batch_files import HouseholdBatchFiles
from microcosm.build.us_runtime.input_run_pool import (
    ACA_SOURCE_INPUT_RUN,
    DECEMBER_SSI_RUN,
    MEDICAID_ELIGIBILITY_RUN,
    OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
    SE_HEALTH_LIMIT_RUN,
    SNAP_ELIGIBILITY_RUN,
    InputRunUnit,
)
from microcosm.build.worker_pool import WorkerPoolSettings
from microcosm.calibrate import TargetRegistry
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
)
from test_support.microcosm_build.us_input_batch_loops import (
    aca_target_tables,
    input_loop_identity_frame,
)
from test_support.microcosm_build.us_pool_stand_ins import (
    CALL_LOG,
    ENVIRONMENT_OPTIONS,
    FAILURES,
    MEMORY_ONCE,
    UNKNOWN_IDS,
    call_log,
    install_stand_ins,
    install_stand_ins_in_worker,
)
from test_support.microcosm_build.worker_pool_identity import (
    assert_identical_across_worker_counts,
    canonical_result_bytes,
)

VARIABLE = "MICROCOSM_BUILD_ENGINE_WORKERS"
#: Three batches of the identity frame's five households.
BATCH_SIZE = 2
GIB = 2**30
PLENTY_OF_FREE_MEMORY = 1024 * GIB
#: A stage cost model with no entries: the planner plans these pools with
#: their interim figures, so these tests do not change when a refresh records
#: a pooled build in the packaged model.
UNMEASURED_MODEL = read_stage_cost_model_document(
    {
        "kind": stage_cost_model.MODEL_KIND,
        "schema_version": stage_cost_model.SCHEMA_VERSION,
        "runs_kept": stage_cost_model.RUNS_KEPT,
        "entries": [],
    }
)
RUN_NAMES = (
    DECEMBER_SSI_RUN,
    ACA_SOURCE_INPUT_RUN,
    MEDICAID_ELIGIBILITY_RUN,
    SNAP_ELIGIBILITY_RUN,
    SE_HEALTH_LIMIT_RUN,
    OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
)


@pytest.fixture(scope="module")
def builder():
    return _load_builder_module()


@pytest.fixture(autouse=True)
def _stand_ins(builder, monkeypatch):
    from microcosm.build import worker_pool as worker_pool_module

    for name in (*ENVIRONMENT_OPTIONS, VARIABLE):
        monkeypatch.delenv(name, raising=False)
    # Pools whose settings carry a planned worker peak read this machine's
    # free memory before each unit and worker start (tracker task 2.6 · 3);
    # psutil, which reads it, is not installed here. A reading far above any
    # worker's peak holds nothing.
    monkeypatch.setattr(
        worker_pool_module, "_free_memory_bytes", lambda: PLENTY_OF_FREE_MEMORY
    )
    # The stand-ins include the ACA run's check for formula-owned columns,
    # which would otherwise read the installed policyengine-us.
    install_stand_ins(builder, monkeypatch)


def _pooling(builder, out: Path, setting: str, **overrides):
    overrides.setdefault("model", UNMEASURED_MODEL)
    return builder._InputRunPooling(
        out / builder.US_INPUT_RUN_BATCH_DIRECTORY,
        environment={VARIABLE: setting, **overrides.pop("environment", {})},
        worker_setup=install_stand_ins_in_worker,
        **overrides,
    )


def _run(builder, run: str, frame=None, *, input_run_workers=None, **options):
    """One input run over ``frame`` (the identity frame by default)."""
    frame = input_loop_identity_frame() if frame is None else frame
    options.setdefault("maximum_microsim_batch_size", BATCH_SIZE)
    if run in (SE_HEALTH_LIMIT_RUN, OTHER_HEALTH_INSURANCE_PREMIUM_RUN):
        function = other_health_insurance._materialize_modeled_premiums
        if run == SE_HEALTH_LIMIT_RUN:
            function = other_health_insurance._business_limits
            # Earnings above every stand-in limit, so the limits show.
            sources = other_health_insurance.US_SE_HEALTH_SELF_EMPLOYMENT_INCOME_SOURCES
            frame = frame.with_columns("person", **dict.fromkeys(sources, 50_000.0))
        return function(
            frame,
            time_period=builder.PERIOD,
            run_batches=(
                None
                if input_run_workers is None
                else partial(
                    builder._run_input_batches,
                    run=run,
                    input_run_workers=input_run_workers,
                )
            ),
            **options,
        )
    if run == ACA_SOURCE_INPUT_RUN:
        return builder._aca_source_tax_unit_table_batched(
            frame,
            aca_target_tables(builder),
            input_run_workers=input_run_workers,
            **options,
        )
    function = {
        DECEMBER_SSI_RUN: builder._ssi_person_uncapped_amount,
        MEDICAID_ELIGIBILITY_RUN: builder._medicaid_person_eligibility,
        SNAP_ELIGIBILITY_RUN: builder._snap_spm_unit_eligibility,
    }[run]
    return function(frame, input_run_workers=input_run_workers, **options)


def _batch_directories(out: Path, builder) -> list[Path]:
    parent = out / builder.US_INPUT_RUN_BATCH_DIRECTORY
    return sorted(parent.iterdir()) if parent.is_dir() else []


def _no_pool(*args, **kwargs):
    raise AssertionError("this run starts no pool")


@pytest.mark.parametrize("run", RUN_NAMES)
def test_each_run_gives_this_process_s_bytes_at_one_and_three_workers(
    builder, monkeypatch, tmp_path, run
) -> None:
    serial = _run(builder, run)
    records: dict[int, dict] = {}

    def pooled(workers: int):
        log = tmp_path / f"log-{workers}"
        log.mkdir()
        monkeypatch.setenv(CALL_LOG, str(log))
        reports: list[tuple] = []
        request = _pooling(
            builder,
            tmp_path / f"out-{workers}",
            str(workers),
            report=lambda name, record: reports.append((name, record)),
        )
        result = _run(builder, run, input_run_workers=request)
        monkeypatch.delenv(CALL_LOG)
        calls = call_log(log)
        # Every batch ran once, in a worker, with the run's refusal flag: three
        # batches, so the refusal of population aggregates is on.
        assert os.getpid() not in calls
        events = sorted(
            (event for events in calls.values() for event in events),
            key=lambda event: event["batch"],
        )
        assert [event["batch"] for event in events] == [1, 2, 3]
        assert {event["batches"] for event in events} == {3}
        assert {event["refuse_population_aggregates"] for event in events} == {True}
        if run in (SE_HEALTH_LIMIT_RUN, OTHER_HEALTH_INSURANCE_PREMIUM_RUN):
            # One adapter per worker, kept for every batch it ran.
            for worker_events in calls.values():
                assert len({event["engine"] for event in worker_events}) == 1
            assert {event["period"] for event in events} == {builder.PERIOD}
        if run == ACA_SOURCE_INPUT_RUN:
            assert {tuple(event["target_tables"]) for event in events} == {
                tuple(sorted(aca_target_tables(builder)))
            }
        assert _batch_directories(tmp_path / f"out-{workers}", builder) == []
        records[workers] = request.records
        # The plan is reported before any batch runs, then the plan and the
        # pool's report once the pool has closed.
        assert reports == [
            (run, {"plan": request.records[run]["plan"]}),
            (run, request.records[run]),
        ]
        return result

    pooled_result = assert_identical_across_worker_counts(pooled, worker_counts=(1, 3))
    assert canonical_result_bytes(pooled_result) == canonical_result_bytes(serial)
    for workers, kept in records.items():
        assert list(kept) == [run]
        plan = kept[run]["plan"]
        assert plan["mode"] == "pooled"
        assert plan["chosen_by"] == f"{VARIABLE}={workers}"
        assert plan["workers"] == workers
        assert plan["units"] == 3
        assert plan["maximum_batch_size"] == BATCH_SIZE
        pool = kept[run]["pool"]
        assert pool["units_completed"] == 3
        assert pool["failed_attempts"] == []
        assert pool["worker_starts"] == workers
        assert pool["workers_stopped_over_cap"] == 0


@pytest.mark.parametrize(
    ("failures", "match"),
    [
        # Two batches fail; the first in batch order is raised, as the run in
        # this process raises it.
        ({"2": "second batch refused", "3": "third batch refused"}, "^second batch"),
        # The release tool's own exception class is rebuilt in this process.
        ({"3": "tool error"}, "^stand-in medicaid_eligibility batch 3 refused$"),
    ],
    ids=["first_in_batch_order", "release_tool_class"],
)
def test_a_failure_in_a_batch_is_raised_as_this_process_raises_it(
    builder, monkeypatch, tmp_path, failures, match
) -> None:
    monkeypatch.setenv(FAILURES, json.dumps({MEDICAID_ELIGIBILITY_RUN: failures}))
    with pytest.raises(Exception, match=match) as serial_failure:
        _run(builder, MEDICAID_ELIGIBILITY_RUN)
    with pytest.raises(Exception, match=match) as pooled_failure:
        _run(
            builder,
            MEDICAID_ELIGIBILITY_RUN,
            input_run_workers=_pooling(builder, tmp_path, "2"),
        )
    assert type(pooled_failure.value) is type(serial_failure.value)
    assert str(pooled_failure.value) == str(serial_failure.value)
    cause = pooled_failure.value.__cause__
    assert cause is not None and "in a pool worker" in str(cause)
    assert _batch_directories(tmp_path, builder) == []


def test_a_placement_failure_closes_the_pool_and_removes_the_batch_files(
    builder, monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv(UNKNOWN_IDS, DECEMBER_SSI_RUN)
    match = "^SSI candidate batch produced person_id values not present"
    with pytest.raises(RuntimeError, match=match):
        _run(builder, DECEMBER_SSI_RUN)
    with pytest.raises(RuntimeError, match=match):
        _run(
            builder,
            DECEMBER_SSI_RUN,
            input_run_workers=_pooling(builder, tmp_path, "2"),
        )
    assert _batch_directories(tmp_path, builder) == []


def test_a_batch_whose_worker_ran_out_of_memory_runs_again(
    builder, monkeypatch, tmp_path
) -> None:
    serial = _run(builder, SNAP_ELIGIBILITY_RUN)
    marker = tmp_path / "ran-out-of-memory"
    monkeypatch.setenv(
        MEMORY_ONCE,
        json.dumps({"run": SNAP_ELIGIBILITY_RUN, "batch": 2, "marker": str(marker)}),
    )
    request = _pooling(builder, tmp_path, "1")
    pooled = _run(builder, SNAP_ELIGIBILITY_RUN, input_run_workers=request)
    assert marker.exists()
    assert canonical_result_bytes(pooled) == canonical_result_bytes(serial)
    pool = request.records[SNAP_ELIGIBILITY_RUN]["pool"]
    assert len(pool["failed_attempts"]) == 1
    assert "MemoryError" in pool["failed_attempts"][0]["cause"]
    assert pool["worker_starts"] == 2


def test_batch_files_a_killed_attempt_left_are_removed_and_nothing_else(
    builder, tmp_path
) -> None:
    parent = tmp_path / builder.US_INPUT_RUN_BATCH_DIRECTORY
    leftover = parent / f"{builder._INPUT_RUN_BATCH_DIRECTORY_PREFIX}killed"
    leftover.mkdir(parents=True)
    (leftover / "batch-00000.pickle").write_bytes(b"left by a killed attempt")
    unrelated = parent / "kept"
    unrelated.mkdir()
    _run(
        builder,
        SNAP_ELIGIBILITY_RUN,
        input_run_workers=_pooling(builder, tmp_path, "2"),
    )
    assert not leftover.exists()
    assert sorted(parent.iterdir()) == [unrelated]


def test_serial_runs_in_this_process(builder, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(builder, "WorkerPool", _no_pool)
    serial = _run(builder, ACA_SOURCE_INPUT_RUN)
    reports: list[tuple] = []
    request = _pooling(
        builder,
        tmp_path,
        "serial",
        report=lambda name, record: reports.append((name, record)),
    )
    result = _run(builder, ACA_SOURCE_INPUT_RUN, input_run_workers=request)
    assert canonical_result_bytes(result) == canonical_result_bytes(serial)
    record = request.records[ACA_SOURCE_INPUT_RUN]
    # The same shape as a pooled run's record, with no pool, as target
    # compilation records a compilation in the build process.
    assert list(record) == ["plan", "pool"]
    assert record["pool"] is None
    assert record["plan"]["mode"] == "serial"
    assert record["plan"]["chosen_by"] == f"{VARIABLE}=serial"
    # Only the plan is reported: no pool ran.
    assert reports == [(ACA_SOURCE_INPUT_RUN, {"plan": record["plan"]})]
    assert _batch_directories(tmp_path, builder) == []


def test_the_build_s_sample_fraction_reaches_each_run_s_plan(
    builder, monkeypatch, tmp_path
) -> None:
    """A sample build plans each run, and its rerun after calibration, from
    its fraction's cost model entry (review round 2)."""
    monkeypatch.setattr(builder, "WorkerPool", _no_pool)
    request = _pooling(builder, tmp_path, "serial", sample_fraction=0.05)
    _run(builder, ACA_SOURCE_INPUT_RUN, input_run_workers=request)
    plan = request.records[ACA_SOURCE_INPUT_RUN]["plan"]
    assert plan["figures"]["sample_fraction"] == 0.05
    assert request.after_calibration().sample_fraction == 0.05


def test_one_household_batch_runs_in_this_process_and_says_why(
    builder, monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setattr(builder, "WorkerPool", _no_pool)
    serial = _run(builder, MEDICAID_ELIGIBILITY_RUN, maximum_microsim_batch_size=None)
    request = _pooling(builder, tmp_path, "4")
    result = _run(
        builder,
        MEDICAID_ELIGIBILITY_RUN,
        input_run_workers=request,
        maximum_microsim_batch_size=None,
    )
    assert canonical_result_bytes(result) == canonical_result_bytes(serial)
    plan = request.records[MEDICAID_ELIGIBILITY_RUN]["plan"]
    assert plan["mode"] == "serial"
    assert plan.get("units") == 1
    assert "one household batch" in plan["reason"]
    assert (
        f"The Medicaid eligibility run runs in this process: {plan['reason']}"
        in capsys.readouterr().out
    )


def test_no_room_for_a_worker_runs_in_this_process_and_says_why(
    builder, monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setattr(builder, "WorkerPool", _no_pool)
    request = _pooling(
        builder, tmp_path, "auto", total_memory_bytes=2 * 2**30, usable_cores=4
    )
    _run(builder, DECEMBER_SSI_RUN, input_run_workers=request)
    plan = request.records[DECEMBER_SSI_RUN]["plan"]
    assert plan["mode"] == "serial"
    assert plan["chosen_by"] == "planner"
    assert "no room for one pool worker" in plan["reason"]
    assert f"The December SSI run runs in this process: {plan['reason']}" in (
        capsys.readouterr().out
    )


def test_a_caller_without_a_request_runs_as_before(builder, monkeypatch) -> None:
    monkeypatch.setattr(builder, "WorkerPool", _no_pool)
    monkeypatch.setenv(VARIABLE, "4")
    for run in RUN_NAMES:
        _run(builder, run)


def test_a_whole_frame_rerun_keeps_its_record_under_its_own_name(
    builder, tmp_path
) -> None:
    request = _pooling(builder, tmp_path, "2")
    _run(builder, MEDICAID_ELIGIBILITY_RUN, input_run_workers=request)
    rerun = request.after_calibration()
    _run(builder, MEDICAID_ELIGIBILITY_RUN, input_run_workers=rerun)
    assert rerun.records is request.records
    assert list(request.records) == [
        MEDICAID_ELIGIBILITY_RUN,
        f"{MEDICAID_ELIGIBILITY_RUN}_after_calibration",
    ]
    assert rerun.batch_parent == request.batch_parent
    assert rerun.worker_setup is request.worker_setup


def test_a_batch_function_that_is_not_the_run_s_own_is_refused(
    builder, tmp_path
) -> None:
    frame = input_loop_identity_frame()
    plan = builder.household_batch_plan(frame, BATCH_SIZE, work="The fixture pass")

    def other_function(batch_frame, **arguments):
        raise AssertionError("never runs")

    with pytest.raises(ValueError, match="its pool workers run"):
        builder._run_input_batches(
            frame,
            plan,
            other_function,
            lambda result: None,
            run=MEDICAID_ELIGIBILITY_RUN,
            input_run_workers=_pooling(builder, tmp_path, "2"),
        )


def test_the_pool_settings_add_only_the_lock_check_record(
    builder, monkeypatch, tmp_path
) -> None:
    """Workers inherit this process's environment, thread variables
    included; the pool adds the policyengine-us lock-check record, as target
    compilation's does, starts no more workers than batches and replaces a
    worker only over its cap."""

    import microcosm.build.us_runtime.take_up_contract as take_up_contract

    # The real record is kept: a worker without it checks the policyengine-us
    # lock file itself, which takes minutes where policyengine-us is
    # installed. The fixture entry shows the pool passes on what it is given.
    lock_check_record = {
        **take_up_contract.us_engine_abi_lock_check_environment(),
        "MICROCOSM_FIXTURE_LOCK_CHECK": "passed",
    }
    monkeypatch.setattr(
        take_up_contract,
        "us_engine_abi_lock_check_environment",
        lambda: dict(lock_check_record),
    )
    seen: list[WorkerPoolSettings] = []
    real_pool = builder.WorkerPool

    def recording_pool(settings, **kwargs):
        seen.append(settings)
        return real_pool(settings, **kwargs)

    monkeypatch.setattr(builder, "WorkerPool", recording_pool)
    _run(
        builder,
        SNAP_ELIGIBILITY_RUN,
        input_run_workers=_pooling(builder, tmp_path, "8"),
    )
    (settings,) = seen
    assert settings.workers == 3
    assert settings.worker_environment == lock_check_record
    assert settings.max_units_per_worker is None
    assert settings.memory_cap_bytes is not None
    # The plan's worker peak, for two-household batches.
    assert settings.planned_worker_peak_bytes == 6 * GIB


def test_a_run_held_for_free_memory_gives_this_process_s_bytes(
    builder, monkeypatch, tmp_path, capsys
) -> None:
    """With less free memory than one worker's planned peak, the run's pool
    holds new batches and worker starts while a batch runs, so one worker
    runs every batch, one at a time. The result is still this process's
    bytes; the pool's record holds the hold's figures, and a line naming the
    run is printed when the hold starts and when it ends."""

    from microcosm.build import worker_pool as worker_pool_module

    serial = _run(builder, SNAP_ELIGIBILITY_RUN)
    monkeypatch.setattr(worker_pool_module, "_free_memory_bytes", lambda: 1 * GIB)
    capsys.readouterr()
    request = _pooling(builder, tmp_path, "3")
    held = _run(builder, SNAP_ELIGIBILITY_RUN, input_run_workers=request)
    printed = capsys.readouterr().out

    assert canonical_result_bytes(held) == canonical_result_bytes(serial)
    record = request.records[SNAP_ELIGIBILITY_RUN]
    assert record["plan"]["worker_peak_bytes"] == 6 * GIB
    pool = record["pool"]
    assert pool["units_completed"] == 3
    assert pool["worker_starts"] == 1
    assert pool["max_live_workers"] == 1
    assert {
        name: pool.get(name)
        for name in ("holds", "units_sent_while_held", "lowest_free_memory_bytes")
    } == {"holds": 1, "units_sent_while_held": 3, "lowest_free_memory_bytes": GIB}
    assert pool.get("held_seconds", 0) > 0
    # The printed plan also names free memory; these are the hold's lines.
    held_lines = [
        line
        for line in printed.splitlines()
        if line.startswith(
            (
                "The SNAP eligibility run holds ",
                "The SNAP eligibility run stopped holding ",
            )
        )
    ]
    assert len(held_lines) == 2, printed
    assert held_lines[0] == (
        "The SNAP eligibility run holds new units and worker starts: 1.00 GiB "
        "free memory, less 0.00 GiB that busy workers may still grow by, is "
        "below one worker's planned peak of 6.00 GiB."
    )
    assert held_lines[1].startswith(
        "The SNAP eligibility run stopped holding for free memory after "
    )
    assert held_lines[1].endswith(" s: the run ended.")


def test_the_build_s_request_reports_each_run_at_its_stage(
    builder, tmp_path, capsys
) -> None:
    events: list[tuple] = []

    class Telemetry:
        def stage(self, stage, **details):
            events.append((stage, details))

    request = builder._input_run_pooling(tmp_path, telemetry=Telemetry())
    assert request.batch_parent == tmp_path / builder.US_INPUT_RUN_BATCH_DIRECTORY
    assert request.environment is builder.os.environ
    stages = {
        DECEMBER_SSI_RUN: "ssi_take_up",
        ACA_SOURCE_INPUT_RUN: "source_inputs",
        MEDICAID_ELIGIBILITY_RUN: "medicaid_take_up",
        SNAP_ELIGIBILITY_RUN: "snap_state_take_up",
        SE_HEALTH_LIMIT_RUN: "se_health_inputs",
        OTHER_HEALTH_INSURANCE_PREMIUM_RUN: "other_health_insurance_inputs",
        f"{DECEMBER_SSI_RUN}_after_calibration": "take_up_final_diagnostics",
        f"{MEDICAID_ELIGIBILITY_RUN}_after_calibration": "medicaid_final_diagnostics",
    }
    # The cost model refuses a refresh that reads one name both as a
    # telemetry stage and as a pool.
    assert not set(stages.values()) & set(STAGES_PLANNED_WHEN_THEY_START)
    planned = {"plan": {"mode": "pooled", "workers": 3}}
    finished = {**planned, "pool": {"units_completed": 3}}
    for name in stages:
        request.report(name, planned)
        request.report(name, finished)
    # Each run's plan before its batches run, then its plan and pool report
    # once the pool has closed, at the run's own stage, which is still the
    # current stage, so the second event is progress within it.
    assert events == [
        event
        for name, stage in stages.items()
        for event in (
            (
                stage,
                {
                    "message": f"Planned where the {name} run's batches run.",
                    "pool_records": {name: planned},
                },
            ),
            (
                stage,
                {
                    "message": f"The {name} run's pool finished.",
                    "pool_records": {name: finished},
                },
            ),
        )
    ]
    # The stage cost model's reader reads each pool's report from these
    # events, under the detail every US pool reports under (tracker task
    # 3.1 · 2), and names a rerun after calibration's pool as the run's.
    assert stage_cost_readings.POOL_RECORDS_DETAIL == "pool_records"
    assert stage_cost_readings.AFTER_CALIBRATION_SUFFIX == builder._AFTER_CALIBRATION
    record = planned

    class BrokenTelemetry:
        def stage(self, stage, **details):
            raise OSError("collector down")

    broken = builder._input_run_pooling(tmp_path, telemetry=BrokenTelemetry())
    broken.report(SNAP_ELIGIBILITY_RUN, record)
    assert "did not reach telemetry: collector down" in capsys.readouterr().out
    assert builder._input_run_pooling(tmp_path, telemetry=None).report is None


def test_a_value_that_is_not_a_setting_stops_the_build_at_its_request(
    builder, tmp_path
) -> None:
    with pytest.raises(SystemExit, match=VARIABLE):
        builder._InputRunPooling(tmp_path, environment={VARIABLE: "two"})


def test_a_cost_model_that_cannot_be_read_stops_the_build_at_its_request(
    builder, monkeypatch, tmp_path
) -> None:
    """The pooled-stage planner plans the input runs's pools from the packaged stage
    cost model; one that cannot be read stops the build as it makes its
    requests, before its first stage."""
    from microcosm.build.stage_cost_model import StageCostModelError

    def unreadable_model():
        raise StageCostModelError("the packaged stage cost model is not one")

    monkeypatch.setattr(builder, "load_stage_cost_model", unreadable_model)
    with pytest.raises(SystemExit, match="the packaged stage cost model is not one"):
        builder._InputRunPooling(tmp_path, environment={VARIABLE: "auto"})


def test_the_calibration_diagnostics_record_the_input_runs(
    builder, monkeypatch, tmp_path
) -> None:
    builds: list[dict] = []
    monkeypatch.setattr(
        builder,
        "write_calibration_diagnostics",
        lambda result, path, *, target_registry, build, target_surface: builds.append(
            build
        ),
    )
    gate = SimpleNamespace(passed=True, failures=(), details={})
    kwargs = dict(
        result=SimpleNamespace(),
        target_surface={"sha256": "b" * 64, "n_targets": 1},
        release_dir=tmp_path,
        registry=TargetRegistry((), country="us"),
        base_dataset_sha256="base-sha",
        compilation={"dropped_target_names": []},
        target_profile_gate=gate,
        health_input_gate=None,
        base_population_gate=None,
        support_value_repairs={},
        audit_export_targets=False,
        gate_failures=[],
    )
    records = {SNAP_ELIGIBILITY_RUN: {"plan": {"mode": "serial"}}}
    builder._write_release_calibration_diagnostics(input_run_workers=records, **kwargs)
    builder._write_release_calibration_diagnostics(**kwargs)
    assert builds[0]["input_run_workers"] == records
    assert "input_run_workers" not in builds[1]


def test_the_build_s_runs_place_values_by_id_on_out_of_order_rows(
    builder, monkeypatch
) -> None:
    """Each batch's values land on its own people, which the pool's tests rely
    on: the identity frame's person rows are reversed and its group IDs run
    against household order, and the stand-in's values differ from person to
    person."""

    returned: list[tuple[np.ndarray, np.ndarray]] = []
    stand_in = builder._december_ssi_batch

    def recorded(batch_frame, **options):
        person_ids, uncapped = stand_in(batch_frame, **options)
        returned.append((np.asarray(person_ids), np.asarray(uncapped)))
        return person_ids, uncapped

    monkeypatch.setattr(builder, "_december_ssi_batch", recorded)
    frame = input_loop_identity_frame()
    person_ids = frame.table("person")["person_id"].to_numpy()
    values = _run(builder, DECEMBER_SSI_RUN, frame)
    assert len(returned) == 3
    by_person = {
        int(person_id): value
        for batch_ids, batch_values in returned
        for person_id, value in zip(batch_ids, batch_values, strict=True)
    }
    assert sorted(by_person) == sorted(int(person_id) for person_id in person_ids)
    assert len(set(by_person.values())) > 2
    np.testing.assert_array_equal(
        values, [by_person[int(person_id)] for person_id in person_ids]
    )


def _written_batches(builder, directory: Path, frame, plan) -> HouseholdBatchFiles:
    """``frame``'s household batches, written as the build process writes a
    run's batches."""
    directory.mkdir()
    return HouseholdBatchFiles(
        directory,
        builder._input_run_batch_frames(frame, plan),
        label="The fixture run",
        writer="fixture writer",
    )


def _medicaid_units(plan, columns=None) -> tuple[InputRunUnit, ...]:
    return tuple(
        InputRunUnit(
            run=MEDICAID_ELIGIBILITY_RUN,
            batch=batch,
            n_batches=len(plan.batches),
            refuse_population_aggregates=plan.refuse_population_aggregates,
            columns=None if columns is None else columns[batch],
        )
        for batch in range(len(plan.batches))
    )


def test_the_pooled_runner_runs_the_units_it_is_handed_on_the_files_it_is_handed(
    builder, monkeypatch, tmp_path
) -> None:
    """Tracker task 3.1 · 4a: the runner takes written batch files and the
    run's units, runs them in a pool with the settings it is handed, hands
    each result to ``place`` in batch order, and leaves the files to the
    caller that wrote them. The placed values are those this process's
    per-batch function gives each batch."""

    frame = input_loop_identity_frame()
    plan = builder.household_batch_plan(
        frame,
        BATCH_SIZE,
        refuse_population_aggregates=True,
        work="The fixture pass",
    )
    files = _written_batches(builder, tmp_path / "batches", frame, plan)
    expected = [
        builder._medicaid_eligibility_batch(
            files[batch],
            batch=batch + 1,
            batches=len(files),
            refuse_population_aggregates=True,
        )
        for batch in range(len(files))
    ]
    log = tmp_path / "log"
    log.mkdir()
    monkeypatch.setenv(CALL_LOG, str(log))
    placed: list = []
    report = builder._run_input_batches_in_pool(
        files,
        _medicaid_units(plan),
        placed.append,
        run=MEDICAID_ELIGIBILITY_RUN,
        settings=WorkerPoolSettings(workers=2),
        worker_setup=install_stand_ins_in_worker,
        arguments={},
    )
    assert canonical_result_bytes(placed) == canonical_result_bytes(expected)
    assert report.units_completed == len(files) == 3
    assert os.getpid() not in call_log(log)
    # The files are the caller's to remove.
    assert all(Path(path).is_file() for path, _sha256 in files.files)


def test_a_worker_hands_the_run_the_frame_its_batch_preparation_returns(
    builder, monkeypatch, tmp_path
) -> None:
    """With ``prepare_batch``, the run's per-batch function gets the frame
    ``prepare_batch`` returns for each batch, after the unit's cells are set
    on the batch: a batch frame's tables are read-only (``Frame.table``
    returns a new table), so a preparation returns its own frame instead of
    writing into the batch's tables (tracker task 3.1 · 7, the local-area
    take-up runs' reviewed-null fills)."""

    frame = input_loop_identity_frame()
    plan = builder.household_batch_plan(
        frame,
        BATCH_SIZE,
        refuse_population_aggregates=True,
        work="The fixture pass",
    )
    files = _written_batches(builder, tmp_path / "batches", frame, plan)
    carried = "takes_up_ssi_if_eligible"
    prepared = "prepared_batch_marker"
    cells = [
        {"person": {carried: np.ones(files[batch].n("person"), dtype=bool)}}
        for batch in range(len(files))
    ]
    prepared_from: list[list[bool]] = []

    def prepare_batch(batch_frame, unit):
        person = batch_frame.table("person")
        prepared_from.append(list(person[carried]))
        return batch_frame.with_columns(
            "person", **{prepared: np.full(len(person), unit.batch + 1)}
        )

    seen: list[tuple] = []

    def per_batch(batch_frame, *, batch, batches, refuse_population_aggregates):
        person = batch_frame.table("person")
        seen.append((batch, set(person[prepared]), bool(person[carried].all())))
        return person["person_id"].to_numpy(), np.zeros(len(person), dtype=bool)

    monkeypatch.setattr(builder, "_medicaid_eligibility_batch", per_batch)
    worker = builder._InputRunWorker(
        files.files, MEDICAID_ELIGIBILITY_RUN, {}, prepare_batch=prepare_batch
    )
    for unit in _medicaid_units(plan, cells):
        result = worker.run(unit)
        assert result.failure is None, result.failure
    assert prepared_from == [
        [True] * files[batch].n("person") for batch in range(len(files))
    ]
    assert seen == [(batch + 1, {batch + 1}, True) for batch in range(len(files))]


def test_a_worker_sets_each_unit_s_cells_on_its_batch_before_the_run(
    builder, monkeypatch, tmp_path
) -> None:
    """A unit's cells are set on their table of the batch, in the batch's row
    order and with their own dtype, before the run's per-batch function sees
    the batch; cells whose length is not the table's are refused, and the
    refusal comes back as the unit's failure."""

    frame = input_loop_identity_frame()
    plan = builder.household_batch_plan(
        frame,
        BATCH_SIZE,
        refuse_population_aggregates=True,
        work="The fixture pass",
    )
    files = _written_batches(builder, tmp_path / "batches", frame, plan)
    column = "takes_up_ssi_if_eligible"
    cells = []
    for batch in range(len(files)):
        persons = files[batch].n("person")
        cells.append(
            {
                "person": {
                    column: pd.array(
                        [bool(position % 2) for position in range(persons - 1)]
                        + [None],
                        dtype="boolean",
                    )
                }
            }
        )
    seen: list[tuple] = []

    def per_batch(batch_frame, *, batch, batches, refuse_population_aggregates):
        person = batch_frame.table("person")
        seen.append((batch, list(person[column]), str(person[column].dtype)))
        return person["person_id"].to_numpy(), np.zeros(len(person), dtype=bool)

    monkeypatch.setattr(builder, "_medicaid_eligibility_batch", per_batch)
    worker = builder._InputRunWorker(files.files, MEDICAID_ELIGIBILITY_RUN, {})
    for unit in _medicaid_units(plan, cells):
        result = worker.run(unit)
        assert result.failure is None, result.failure
    assert seen == [
        (batch + 1, list(cells[batch]["person"][column]), "boolean")
        for batch in range(len(files))
    ]

    too_few = {"person": {column: pd.array([True], dtype="boolean")}}
    (unit, *_rest) = _medicaid_units(plan, [too_few] * len(files))
    result = worker.run(unit)
    assert result.values is None
    error = result.failure.exception()
    assert type(error) is RuntimeError
    assert str(error) == (
        "Medicaid eligibility household batch 1/3 carries 1 "
        f"{column} cell(s) for the {files[0].n('person')} row(s) of its "
        "person table."
    )
    assert len(seen) == len(files)
