"""The input runs' worker plan, units, shared setting and serial batch runner.

Tracker task 2.3 · 2 runs the US release's five population-wide input runs
in the shared worker pool. ``microcosm.build.us_runtime.input_run_pool``
holds each run's worker plan and units, ``build_engine_workers`` the
operator's setting that target compilation and the input runs share, and
``household_batches.run_input_batches_here`` the batches run one after
another in one process. The pooled runs are tested in
``test_us_pooled_input_runs.py``.

Anthony's decisions of 5 and 7 December 2026: one setting,
``MICROCOSM_BUILD_ENGINE_WORKERS`` (unset or ``auto`` for each pool's formula,
a positive count, or ``serial``), for target compilation and the input runs;
each run plans the build process as its memory footprint when the run starts
plus 1 GiB for the run's results, and each worker as post-export scoring's
figure (6 GiB for batches of up to 2,000 households, 8 GiB above) until a
build measures the runs' own; no room for one worker runs in the build
process and says why; workers are replaced only when over their cap; one
pool per run.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

from microcosm.build.us_runtime import build_engine_workers, target_compilation_pool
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


def _plan(
    environment=None,
    *,
    memory=128 * GIB,
    cores=16,
    footprint=20 * GIB,
    batches=NATIONAL_BATCHES,
    batch=2_000,
):
    return pool_module.plan_input_run_workers(
        environment or {},
        footprint_bytes=footprint,
        batches=batches,
        maximum_batch_size=batch,
        total_memory_bytes=int(memory),
        usable_cores=cores,
    )


def test_the_formula_plans_the_build_process_and_its_results() -> None:
    """A national build at 2,000-household batches on the 128 GiB build Mac
    with 16 cores, the build process at 20 GiB when the run starts: the
    budget is 96 GiB, the room 75 GiB, and 12 workers of 6 GiB fit."""

    plan = _plan()
    assert plan.serial is False
    assert plan.chosen_by == "formula"
    assert plan.reason is None
    assert plan.room_bytes == 96 * GIB - 20 * GIB - GIB
    assert plan.worker_peak_bytes == 6 * GIB
    assert plan.workers == 12
    assert plan.memory_cap_bytes == (75 * GIB) // 12
    settings = plan.pool_settings()
    assert settings.workers == 12
    assert settings.memory_cap_bytes == plan.memory_cap_bytes
    assert settings.max_units_per_worker is None
    assert settings.worker_environment is None
    assert settings.planned_worker_peak_bytes == 6 * GIB


def test_cores_and_batches_bound_the_formula() -> None:
    assert _plan(cores=4).workers == 3
    assert _plan(cores=1).workers == 1
    assert _plan(batches=5).workers == 5
    assert _plan(batch=5_000).worker_peak_bytes == 8 * GIB
    assert _plan(batch=5_000).pool_settings().planned_worker_peak_bytes == 8 * GIB
    assert _plan(batch=5_000).workers == 75 // 8


def test_a_count_or_serial_overrides_the_formula() -> None:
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
    assert "runs in this process" in serial.describe(pool_module.SNAP_ELIGIBILITY_RUN)


@pytest.mark.parametrize("setting", ["auto", "4"])
def test_one_household_batch_runs_in_the_build_process(setting) -> None:
    plan = _plan({VARIABLE: setting}, batches=1)
    assert plan.serial is True
    assert "one household batch" in plan.reason
    assert plan.chosen_by == ("formula" if setting == "auto" else f"{VARIABLE}=4")


def test_no_room_runs_in_the_build_process_and_says_why() -> None:
    plan = _plan(memory=24 * GIB, footprint=14 * GIB)
    assert plan.serial is True
    assert plan.chosen_by == "formula"
    assert "no room for one pool worker of 6.00 GiB" in plan.reason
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
    line = counted.describe(pool_module.SNAP_ELIGIBILITY_RUN)
    assert "This process's footprint cannot be read" in line
    assert "no room within the budget of 96.00 GiB is planned" in line
    assert "0.00 GiB" not in line


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5", "٣", " 2"])
def test_a_value_that_is_not_a_setting_is_refused(value) -> None:
    with pytest.raises(build_engine_workers.BuildEngineWorkersError, match=VARIABLE):
        _plan({VARIABLE: value})


def test_target_compilation_reads_the_same_setting() -> None:
    plan = target_compilation_pool.plan_target_compilation_workers(
        {VARIABLE: "serial"},
        footprint_bytes=20 * GIB,
        targets=6_102,
        households=352_932,
        maximum_batch_size=2_000,
        total_memory_bytes=128 * GIB,
        usable_cores=16,
    )
    assert plan.serial is True
    assert plan.chosen_by == f"{VARIABLE}=serial"
    assert build_engine_workers.requested_build_engine_workers({VARIABLE: "3"}) == 3
    assert build_engine_workers.requested_build_engine_workers({}) is None
    assert build_engine_workers.BUILD_ENGINE_WORKERS_VARIABLE == VARIABLE


def test_the_record_and_the_printed_plan() -> None:
    plan = _plan()
    record = plan.record()
    assert record["mode"] == "pooled"
    assert record["batches"] == NATIONAL_BATCHES
    assert record["footprint_bytes"] == 20 * GIB
    assert record["parent_margin_bytes"] == GIB
    assert record["workers"] == 12
    assert record["max_units_per_worker"] is None
    assert record["budget"] == plan.budget.record()
    line = plan.describe(pool_module.DECEMBER_SSI_RUN)
    assert line.startswith(
        "The December SSI run: 177 household batches on up to 12 pool workers"
    )
    assert "batches of up to 2,000 households" in line
    assert line.endswith(
        " New units and worker starts wait while this machine's free memory, "
        "less what busy workers may still grow by to reach 6.00 GiB each, is "
        "below 6.00 GiB."
    )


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
