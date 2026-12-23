"""The input runs' worker plan, units and serial batch runner.

Tracker task 2.3 · 2 runs the US release's five population-wide input runs
in the shared worker pool. ``microcosm.build.us_runtime.input_run_pool``
holds each run's worker plan and units, and
``household_batches.run_input_batches_here`` the batches run one after
another in one process. The pooled runs are tested in
``test_us_pooled_input_runs.py``.

Anthony's decisions of 5 and 7 December 2026: one setting,
``MICROCOSM_BUILD_ENGINE_WORKERS`` (unset or ``auto`` for the planner's
count, a positive count, or ``serial``), for target compilation and the
input runs; no room for one worker runs in the build process and says why;
workers are replaced only when over their cap; one pool per run.

Since tracker task 2.6 · 5 (Anthony, 9 December 2026) the pooled-stage
planner (``microcosm.build.pool_planner``) plans each run's pool when the run
starts: the build process as its memory footprint then plus 1 GiB for the
run's results, and each worker as the cost model's measured peak for the
pooled run plus 25%, or post-export scoring's interim figure (6 GiB for
batches of up to 2,000 households, 8 GiB above) while no build has measured
it. With no measurement the plan is the one the formula before it gave,
which a test holds it to.
"""

from __future__ import annotations

import gc
import importlib.util
import itertools

import numpy as np
import pytest

from microcosm.build import host_resources, pool_planner, stage_cost_model
from microcosm.build.pool_planner import (
    INPUT_RUN_STAGES,
    INTERIM,
    MEASURED,
    PLANNER,
    TARGET_COMPILATION,
    PoolPlanError,
)
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from microcosm.build.us_runtime import input_run_pool as pool_module
from microcosm.build.us_runtime.household_batches import (
    household_batch_plan,
    run_input_batches_here,
)
from test_support.microcosm_build.us_input_batch_loops import (
    input_loop_identity_frame,
)

GIB = 2**30
VARIABLE = "MICROCOSM_BUILD_ENGINE_WORKERS"
NATIONAL_BATCHES = 177  # 352,932 households in batches of 2,000
#: A cost model with no entry for the input runs: the planner plans each with
#: its interim figures, so these tests do not change when a refresh records a
#: pooled build in the packaged model.
EMPTY_MODEL = read_stage_cost_model_document(
    {
        "kind": stage_cost_model.MODEL_KIND,
        "schema_version": stage_cost_model.SCHEMA_VERSION,
        "runs_kept": stage_cost_model.RUNS_KEPT,
        "entries": [],
    }
)


def _plan(
    environment=None,
    *,
    run=pool_module.SNAP_ELIGIBILITY_RUN,
    memory=128 * GIB,
    cores=16,
    footprint=20 * GIB,
    batches=NATIONAL_BATCHES,
    batch=2_000,
    model=EMPTY_MODEL,
    sample_fraction=1.0,
    stages=None,
):
    return pool_module.plan_input_run_workers(
        run,
        environment or {},
        footprint_bytes=footprint,
        batches=batches,
        maximum_batch_size=batch,
        total_memory_bytes=int(memory),
        usable_cores=cores,
        model=model,
        sample_fraction=sample_fraction,
        **({} if stages is None else {"stages": stages}),
    )


def _measured_model(run: str, worker_bytes: int, sample_fraction: float = 1.0):
    """A cost model whose only entry is ``run``'s pool at
    ``sample_fraction`` for batches of up to 2,000 households, which measured
    ``worker_bytes`` in one worker."""
    reading = {
        "run_id": "run-a",
        "run_started_at": "2026-12-10T10:00:00+00:00",
        "stage_ended_at": "2026-12-10T12:00:00+00:00",
        "commit": "c" * 40,
        "machine": {
            "kind": "local",
            "os": "Darwin",
            "architecture": "arm64",
            "cpu_model": "Apple M5 Max",
            "logical_cpus": 18,
            "memory_total_bytes": 128 * GIB,
        },
        "threads": None,
        "batch_size": 2_000,
        "tree_peak": None,
        "main_process_peak": None,
        "worker_peak": {
            "bytes": worker_bytes,
            "measure": "footprint",
            "source": "pool_report",
        },
        "one_worker_peak": None,
        "cpu_seconds": None,
        "wall_seconds": None,
    }
    return read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": [
                {
                    "pipeline": "us_fiscal_refresh",
                    "run_kind": "release",
                    "stage": run,
                    "sample_fraction": sample_fraction,
                    "survey_years": None,
                    "household_copies": None,
                    "batch_band": stage_cost_model.SMALL_BATCHES,
                    "pooled": True,
                    "unmeasured": None,
                    "readings": [reading],
                }
            ],
        }
    )


def test_a_run_s_measured_worker_peak_is_planned_a_quarter_above_it() -> None:
    """Once a pooled build has reported a run's pool, that run's worker
    peak replaces the interim figure in its band; another run, and the
    larger batches, keep theirs."""
    model = _measured_model(pool_module.MEDICAID_ELIGIBILITY_RUN, 4 * GIB)
    measured = _plan(run=pool_module.MEDICAID_ELIGIBILITY_RUN, model=model)
    assert (measured.worker_peak.bytes, measured.worker_peak.source) == (
        5 * GIB,
        MEASURED,
    )
    assert measured.workers == min(15, (75 * GIB) // (5 * GIB))
    assert measured.pool_settings().planned_worker_peak_bytes == 5 * GIB
    other_run = _plan(run=pool_module.SNAP_ELIGIBILITY_RUN, model=model)
    assert (other_run.worker_peak.bytes, other_run.worker_peak.source) == (
        6 * GIB,
        INTERIM,
    )
    larger = _plan(run=pool_module.MEDICAID_ELIGIBILITY_RUN, model=model, batch=5_000)
    assert (larger.worker_peak.bytes, larger.worker_peak.source) == (8 * GIB, INTERIM)


def test_a_sample_build_plans_a_run_from_its_fraction_s_entry() -> None:
    """A sample build's pool readings are kept under its fraction, so a
    sample build plans each run from its fraction's entry (review round
    2)."""
    run = pool_module.SNAP_ELIGIBILITY_RUN
    model = _measured_model(run, 4 * GIB, sample_fraction=0.05)
    sample = _plan(run=run, model=model, sample_fraction=0.05)
    assert (sample.worker_peak.bytes, sample.worker_peak.source) == (
        5 * GIB,
        MEASURED,
    )
    assert sample.record()["figures"]["sample_fraction"] == 0.05
    full_size = _plan(run=run, model=model)
    assert (full_size.worker_peak.bytes, full_size.worker_peak.source) == (
        6 * GIB,
        INTERIM,
    )


def test_each_run_is_a_stage_the_planner_plans_when_it_starts() -> None:
    assert tuple(INPUT_RUN_STAGES) == (
        pool_module.DECEMBER_SSI_RUN,
        pool_module.ACA_SOURCE_INPUT_RUN,
        pool_module.MEDICAID_ELIGIBILITY_RUN,
        pool_module.SNAP_ELIGIBILITY_RUN,
        pool_module.SE_HEALTH_LIMIT_RUN,
        pool_module.OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
    )
    assert tuple(pool_module.INPUT_RUN_LABELS) == tuple(INPUT_RUN_STAGES)
    for run in INPUT_RUN_STAGES:
        assert _plan(run=run).stage is INPUT_RUN_STAGES[run]
    with pytest.raises(ValueError, match="no_such_run"):
        _plan(run="no_such_run")


def test_the_stages_keyword_plans_the_local_area_build_s_pools() -> None:
    """Tracker task 3.1 · 2: ``stages`` is the mapping the run's stage is
    looked up in, the national input runs by default; the local-area release
    tool plans its pools with the planner's local-area stages, the ACA
    step's runs too since tracker task 3.1 · 5. The build process's figure
    stays its footprint plus 1 GiB for the results."""
    local_area_stages = pool_planner.LOCAL_AREA_STAGES
    setting = "MICROCOSM_LOCAL_MATERIALIZE_WORKERS"
    chunks = _plan(
        run="materialize_chunks", stages=local_area_stages, batches=9, batch=5_000
    )
    assert chunks.stage is local_area_stages["materialize_chunks"]
    assert chunks.parent_at_start.reserved == (("its results", GIB),)
    assert chunks.parent_peak.bytes == 21 * GIB
    assert chunks.worker_peak.bytes == 8 * GIB
    assert chunks.max_units_per_worker == 2
    # 96 GiB less 21 GiB: nine 8 GiB workers, one per chunk.
    assert chunks.workers == 9
    ssi = _plan(
        run="december_ssi_amounts", stages=local_area_stages, batches=9, batch=40_000
    )
    assert ssi.stage is local_area_stages["december_ssi_amounts"]
    assert (ssi.workers, ssi.worker_peak.bytes) == (4, 16 * GIB)
    # The local-area setting applies, the national one does not.
    counted = _plan(
        {setting: "3", VARIABLE: "serial"},
        run="medicaid_eligibility",
        stages=local_area_stages,
    )
    assert (counted.serial, counted.workers) == (False, 3)
    assert counted.chosen_by == f"{setting}=3"
    assert (
        _plan(run="december_ssi_amounts").stage
        is (INPUT_RUN_STAGES["december_ssi_amounts"])
    )
    with pytest.raises(ValueError, match="'materialize_chunks' is not one of"):
        _plan(run="materialize_chunks")
    aca = _plan(
        run="aca_source_inputs", stages=local_area_stages, batches=9, batch=40_000
    )
    assert aca.stage is local_area_stages["aca_source_inputs"]
    assert aca.stage != INPUT_RUN_STAGES["aca_source_inputs"]
    assert (aca.workers, aca.worker_peak.bytes) == (4, 16 * GIB)


def test_the_planner_plans_the_build_process_and_its_results() -> None:
    """A national build at 2,000-household batches on the 128 GiB build Mac
    with 16 cores, the build process at 20 GiB when the run starts: the
    budget is 96 GiB, the room 75 GiB, and 12 workers of 6 GiB fit."""

    plan = _plan()
    assert plan.serial is False
    assert plan.chosen_by == PLANNER
    assert plan.reason is None
    assert plan.parent_at_start.footprint_bytes == 20 * GIB
    assert plan.parent_at_start.reserved == (("its results", GIB),)
    assert plan.room_bytes == 96 * GIB - 20 * GIB - GIB
    assert plan.worker_peak.bytes == 6 * GIB
    assert plan.units == NATIONAL_BATCHES
    assert plan.workers == 12
    assert plan.memory_cap_bytes == (75 * GIB) // 12
    settings = plan.pool_settings()
    assert settings.workers == 12
    assert settings.memory_cap_bytes == plan.memory_cap_bytes
    assert settings.max_units_per_worker is None
    assert settings.max_units_ahead is None
    assert settings.worker_environment is None
    # Each worker's planned peak also holds back new units while free memory
    # is low (tracker task 2.6 · 3).
    assert settings.planned_worker_peak_bytes == 6 * GIB


def test_cores_and_batches_bound_the_planner_s_count() -> None:
    assert _plan(cores=4).workers == 3
    assert _plan(cores=1).workers == 1
    assert _plan(batches=5).workers == 5
    assert _plan(batch=5_000).worker_peak.bytes == 8 * GIB
    assert _plan(batch=5_000).pool_settings().planned_worker_peak_bytes == 8 * GIB
    assert _plan(batch=5_000).workers == 75 // 8


def test_a_count_or_serial_overrides_the_planner() -> None:
    counted = _plan({VARIABLE: "20"})
    assert counted.serial is False
    assert counted.workers == 20
    assert counted.chosen_by == f"{VARIABLE}=20"
    # A count above the room still gets the worker's planned peak as its cap.
    assert counted.memory_cap_bytes == 6 * GIB
    # No more workers than batches.
    assert _plan({VARIABLE: "20"}, batches=3).workers == 3
    serial = _plan({VARIABLE: "serial"})
    assert serial.serial is True
    assert serial.reason is None
    assert serial.chosen_by == f"{VARIABLE}=serial"
    assert serial.pool_settings() is None
    assert serial.describe().startswith(
        "The SNAP eligibility run runs in this process alone ("
    )


@pytest.mark.parametrize("setting", ["auto", "4"])
def test_one_household_batch_runs_in_the_build_process(setting) -> None:
    plan = _plan({VARIABLE: setting}, batches=1)
    assert plan.serial is True
    assert "one household batch" in plan.reason
    assert plan.chosen_by == (PLANNER if setting == "auto" else f"{VARIABLE}=4")


def test_no_room_runs_in_the_build_process_and_says_why() -> None:
    plan = _plan(memory=24 * GIB, footprint=14 * GIB)
    assert plan.serial is True
    assert plan.chosen_by == PLANNER
    assert "no room for one pool worker of 6.00 GiB" in plan.reason
    assert "this process's footprint 14.00 GiB and 1.00 GiB for its results" in (
        plan.reason
    )
    assert VARIABLE in plan.reason
    assert "--memory-budget" in plan.reason
    # A count still uses the pool, each worker capped at its planned peak.
    counted = _plan({VARIABLE: "2"}, memory=24 * GIB, footprint=14 * GIB)
    assert counted.workers == 2
    assert counted.memory_cap_bytes == 6 * GIB


def test_an_unreadable_footprint_runs_in_the_build_process_unless_counted() -> None:
    plan = _plan(footprint=None)
    assert plan.serial is True
    assert "cannot be read" in plan.reason
    assert plan.room_bytes is None
    counted = _plan({VARIABLE: "3"}, footprint=None)
    assert counted.workers == 3
    assert counted.memory_cap_bytes == 6 * GIB
    # The printed plan says so, as target compilation's does, rather than
    # print a footprint and room of 0.00 GiB.
    line = counted.describe()
    assert "This process's footprint cannot be read" in line
    assert "no room within the budget of 96.00 GiB is planned" in line
    assert "0.00 GiB" not in line


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5", "٣", " 2"])
def test_a_value_that_is_not_a_setting_is_refused(value) -> None:
    with pytest.raises(PoolPlanError, match=VARIABLE):
        _plan({VARIABLE: value})


def test_target_compilation_and_every_run_read_the_same_setting() -> None:
    """One variable for all of them (Anthony, 7 December 2026), read by the
    planner; the module that read it before is gone."""
    assert TARGET_COMPILATION.workers_setting == VARIABLE
    for stage in INPUT_RUN_STAGES.values():
        assert stage.workers_setting == VARIABLE
    assert (
        importlib.util.find_spec("microcosm.build.us_runtime.build_engine_workers")
        is None
    )


def test_the_record_and_the_printed_plan() -> None:
    plan = _plan(run=pool_module.DECEMBER_SSI_RUN)
    record = plan.record()
    assert record["stage"] == pool_module.DECEMBER_SSI_RUN
    assert record["mode"] == "pooled"
    assert record["units"] == NATIONAL_BATCHES
    assert record["parent_at_start"] == {
        "footprint_bytes": 20 * GIB,
        "reserved_bytes": {"its results": GIB},
        "bytes": 21 * GIB,
    }
    assert record["workers"] == 12
    assert record["max_units_per_worker"] is None
    assert record["maximum_batch_size"] == 2_000
    assert record["budget"] == plan.budget.record()
    line = plan.describe()
    assert line.startswith(
        "The December SSI run: 177 household batches on up to 12 pool workers"
    )
    assert "This process's footprint 20.00 GiB and 1.00 GiB for its results" in line
    assert "batches of up to 2,000 households" in line
    assert line.endswith(
        " New units and worker starts wait while this machine's free memory, "
        "less what busy workers may still grow by to reach 6.00 GiB each, is "
        "below 6.00 GiB."
    )


def _formula_before_the_planner(
    environment, *, footprint, batches, batch, memory, cores
):
    """The input runs' worker formula as it stood before tracker task 2.6 · 5
    moved it onto the planner (``plan_input_run_workers`` on main at merge
    commit 402c3587d), copied here: the mode, workers and each worker's
    cap."""
    value = environment.get(VARIABLE, "")
    requested = (
        None if value in ("", "auto") else "serial" if value == "serial" else int(value)
    )
    budget = host_resources.resource_budget(
        environment, total_memory_bytes=memory, usable_cores=cores
    )
    per_worker = 6 * GIB if batch is not None and 0 < batch <= 2_000 else 8 * GIB
    room = None if footprint is None else budget.memory_budget_bytes - footprint - GIB
    if requested == "serial" or batches == 1:
        return ("serial", None, None)
    if requested is None:
        if room is None or room // per_worker < 1:
            return ("serial", None, None)
        workers = min(max(1, budget.cores - 1), room // per_worker, batches)
    else:
        workers = min(requested, batches)
    return ("pooled", workers, max(per_worker, max(room or 0, 0) // workers))


def test_with_no_measurement_the_plan_is_the_formula_s_before_it() -> None:
    """While the cost model holds no pooled reading for a run, its workers,
    caps and fallback to the build process are the formula's before the
    planner (Anthony, 9 December 2026)."""
    compared = 0
    for memory, cores, footprint, batches, batch, setting in itertools.product(
        (16 * GIB, 24 * GIB, int(31.3 * GIB), 48 * GIB, 128 * GIB),
        (1, 2, 10, 16, 18),
        (None, 2 * GIB, 14 * GIB, 40 * GIB),
        (1, 3, NATIONAL_BATCHES),
        (None, 0, 1, 2_000, 2_001, 5_000),
        ("", "auto", "serial", "1", "4", "20"),
    ):
        environment = {VARIABLE: setting}
        plan = _plan(
            environment,
            memory=memory,
            cores=cores,
            footprint=footprint,
            batches=batches,
            batch=batch,
        )
        expected = _formula_before_the_planner(
            environment,
            footprint=footprint,
            batches=batches,
            batch=batch,
            memory=memory,
            cores=cores,
        )
        assert (
            "serial" if plan.serial else "pooled",
            plan.workers,
            plan.memory_cap_bytes,
        ) == expected, (memory, cores, footprint, batches, batch, setting)
        assert plan.max_units_ahead is None
        compared += 1
    assert compared == 5 * 5 * 4 * 3 * 6 * 6


def test_input_run_units_check_their_fields_and_name_their_batch() -> None:
    unit = pool_module.InputRunUnit(
        run=pool_module.MEDICAID_ELIGIBILITY_RUN,
        batch=2,
        n_batches=5,
        refuse_population_aggregates=True,
    )
    assert unit.describe() == "Medicaid eligibility household batch 3/5"
    with pytest.raises(ValueError, match="not an input run"):
        pool_module.InputRunUnit("other", 0, 1, True)
    with pytest.raises(ValueError, match="not one of"):
        pool_module.InputRunUnit(pool_module.SNAP_ELIGIBILITY_RUN, 5, 5, True)
    with pytest.raises(TypeError, match="integer"):
        pool_module.InputRunUnit(pool_module.SNAP_ELIGIBILITY_RUN, True, 5, True)
    with pytest.raises(TypeError, match="bool"):
        pool_module.InputRunUnit(pool_module.SNAP_ELIGIBILITY_RUN, 0, 5, None)


def test_an_input_run_unit_carries_cells_to_set_on_its_batch() -> None:
    """Tracker task 3.1 · 4a: a unit may carry cells that the worker sets on
    its batch before the run, by table and column, in the batch's row order;
    the local-area Medicaid run carries the SSI take-up the step assigned.
    A national unit carries none."""

    national = pool_module.InputRunUnit(
        pool_module.MEDICAID_ELIGIBILITY_RUN, 0, 2, True
    )
    assert national.columns is None
    cells = np.asarray([True, False, True])
    unit = pool_module.InputRunUnit(
        run=pool_module.MEDICAID_ELIGIBILITY_RUN,
        batch=1,
        n_batches=2,
        refuse_population_aggregates=True,
        columns={"person": {"takes_up_ssi_if_eligible": cells}},
    )
    assert unit.columns["person"]["takes_up_ssi_if_eligible"] is cells
    assert unit.describe() == "Medicaid eligibility household batch 2/2"
    # The cells take no part in a unit's equality or hash: a unit carrying
    # arrays is still a value, and the same batch of the same run.
    same_batch = pool_module.InputRunUnit(
        pool_module.MEDICAID_ELIGIBILITY_RUN, 1, 2, True
    )
    assert unit == same_batch
    assert hash(unit) == hash(same_batch)
    for columns in (
        ["person"],
        {1: {"takes_up_ssi_if_eligible": cells}},
        {"person": ["takes_up_ssi_if_eligible"]},
        {"person": {2: cells}},
    ):
        with pytest.raises(TypeError, match="columns"):
            pool_module.InputRunUnit(
                pool_module.MEDICAID_ELIGIBILITY_RUN, 0, 2, True, columns=columns
            )


def test_the_serial_runner_hands_each_batch_to_the_function_then_to_place(
    monkeypatch,
) -> None:
    """Batches run in order, each on its households, with the plan's refusal
    flag and the run's arguments; automatic collection is off while a batch
    runs and is placed, a youngest-generation collection follows each batch
    and one full collection ends the run."""

    frame = input_loop_identity_frame()
    plan = household_batch_plan(frame, 2, work="The fixture pass")
    calls: list[tuple] = []
    placed: list[tuple] = []
    collections: list[tuple] = []

    def batch_function(
        batch_frame, *, batch, batches, refuse_population_aggregates, tag
    ):
        calls.append(
            (
                tuple(batch_frame.table("household")["household_id"]),
                batch,
                batches,
                refuse_population_aggregates,
                tag,
                gc.isenabled(),
            )
        )
        return batch

    def place(result):
        placed.append((result, gc.isenabled()))

    monkeypatch.setattr(gc, "collect", lambda *args: collections.append(args) or 0)
    run_input_batches_here(frame, plan, batch_function, place, tag="fixture")
    assert calls == [
        ((1, 2), 1, 3, True, "fixture", False),
        ((3, 4), 2, 3, True, "fixture", False),
        ((5,), 3, 3, True, "fixture", False),
    ]
    assert placed == [(1, False), (2, False), (3, False)]
    assert collections == [(0,)] * 3 + [()]
    assert gc.isenabled()


def test_one_batch_of_every_household_hands_over_the_frame_itself() -> None:
    frame = input_loop_identity_frame()
    plan = household_batch_plan(frame, None, work="The fixture pass")
    seen: list[object] = []
    run_input_batches_here(
        frame,
        plan,
        lambda batch_frame, **arguments: seen.append(batch_frame) or arguments,
        lambda result: seen.append(result),
    )
    assert seen[0] is frame
    assert seen[1] == {"batch": 1, "batches": 1, "refuse_population_aggregates": False}


def test_a_failure_while_placing_still_turns_automatic_collection_back_on() -> None:
    frame = input_loop_identity_frame()
    plan = household_batch_plan(frame, 2, work="The fixture pass")

    def refuse(result):
        raise RuntimeError("placement refused")

    with pytest.raises(RuntimeError, match="placement refused"):
        run_input_batches_here(
            frame, plan, lambda batch_frame, **arguments: np.zeros(1), refuse
        )
    assert gc.isenabled()
