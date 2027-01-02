"""The worker plan, units and worker entry points of pooled target compilation.

``microcosm.build.us_runtime.target_compilation_pool`` holds what the release
tool sends to pool workers when it compiles its targets in the shared worker
pool (tracker task 2.3 · 1), how it plans the pool's workers, and how an
exception a worker returns is raised again in the build process. The
compilation itself is tested in ``test_us_pooled_target_compilation.py``.

Anthony's decisions of 5 December 2026: units of one batch for the base pass
and of eight consecutive batches for each JCT reform pass; the setting
``MICROCOSM_BUILD_ENGINE_WORKERS``, which the input runs share since tracker
task 2.3 · 2 (unset or ``auto`` for the planner's count, a positive count, or
``serial``); no room for one worker compiles in the build process, as
before, and says why; workers are replaced only when over their cap.

Since tracker task 2.6 · 5 (Anthony, 9 December 2026) the pooled-stage
planner (``microcosm.build.pool_planner``) plans the pool when compilation
starts: the build process as its memory footprint then, plus what it holds
until compilation ends (Anthony, 10 December 2026; since
PolicyEngine/microcosm#1964 it fills no base target columns): the base
``income_tax`` column and one ``income_tax`` column per requested JCT reform
(households × 8 bytes each), 1 GiB for the target rows and 1 GiB for unit
results waiting to be placed; each worker as the cost model's measured peak
for pooled target compilation plus 25%, or post-export scoring's interim
figure (6 GiB for batches of up to 2,000 households, 8 GiB above) while no
build has measured it. With no measurement the plan is the one the formula
before it gave, with that reservation in place of the base target columns,
which a test holds it to.
"""

from __future__ import annotations

import hashlib
import itertools
import pickle
import sys
from types import SimpleNamespace

import pytest

from microcosm.build import host_resources, stage_cost_model
from microcosm.build.pool_planner import (
    INTERIM,
    MEASURED,
    PLANNER,
    SUPPLIED,
    TARGET_COMPILATION,
    PoolPlanError,
)
from microcosm.build.stage_cost_model import (
    BATCH_BANDS,
    SMALL_BATCHES,
    read_stage_cost_model_document,
)
from microcosm.build.worker_pool import WorkerPoolSettings

GIB = 2**30
NATIONAL_TARGETS = 6_102
NATIONAL_HOUSEHOLDS = 352_932
#: The JCT reforms a national build requests, each of whose household
#: ``income_tax`` the build process keeps until compilation ends.
NATIONAL_JCT_REFORMS = 11
#: The base ``income_tax`` column and the reforms' columns, 8 bytes per
#: household each.
NATIONAL_INCOME_TAX_COLUMNS = (1 + NATIONAL_JCT_REFORMS) * NATIONAL_HOUSEHOLDS * 8
VARIABLE = "MICROCOSM_BUILD_ENGINE_WORKERS"


@pytest.fixture
def pool_module():
    import microcosm.build.us_runtime.target_compilation_pool as module

    return module


def _model(worker_bytes: int | None = None, sample_fraction: float = 1.0):
    """A cost model whose pooled target compilation entries, at
    ``sample_fraction``, are unmeasured, or whose entry for batches of up to
    2,000 households measured ``worker_bytes`` in one worker; so these tests
    do not change when a refresh records a pooled build in the packaged
    model."""
    entries = []
    for band in BATCH_BANDS:
        measured = worker_bytes is not None and band == SMALL_BATCHES
        peak = {
            "bytes": worker_bytes,
            "measure": "footprint",
            "source": "stage_end_figures",
        }
        entries.append(
            {
                "pipeline": "us_fiscal_refresh",
                "run_kind": "release",
                "stage": "pooled_target_compilation",
                "sample_fraction": sample_fraction,
                "survey_years": None,
                "household_copies": None,
                "batch_band": band,
                "pooled": True,
                "unmeasured": None if measured else "No pooled build has reported.",
                "readings": [
                    {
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
                        "worker_peak": peak,
                        "one_worker_peak": None,
                        "cpu_seconds": None,
                        "wall_seconds": None,
                    }
                ]
                if measured
                else [],
            }
        )
    return read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": entries,
        }
    )


def _plan(
    pool_module,
    environment=None,
    *,
    memory=128 * GIB,
    cores=16,
    footprint=20 * GIB,
    targets=NATIONAL_TARGETS,
    households=NATIONAL_HOUSEHOLDS,
    jct_reforms=NATIONAL_JCT_REFORMS,
    batch=2_000,
    model=None,
    sample_fraction=1.0,
):
    return pool_module.plan_target_compilation_workers(
        environment or {},
        footprint_bytes=footprint,
        targets=targets,
        households=households,
        jct_reforms=jct_reforms,
        maximum_batch_size=batch,
        total_memory_bytes=int(memory),
        usable_cores=cores,
        model=_model() if model is None else model,
        sample_fraction=sample_fraction,
    )


def _room(
    plan,
    *,
    footprint=20 * GIB,
    households=NATIONAL_HOUSEHOLDS,
    jct_reforms=NATIONAL_JCT_REFORMS,
):
    return (
        plan.budget.memory_budget_bytes
        - footprint
        - (1 + jct_reforms) * households * 8
        - GIB
        - GIB
    )


def test_the_planner_plans_the_build_process_its_columns_rows_and_waiting_results(
    pool_module,
) -> None:
    """A national build at 2,000-household batches on the 128 GiB build Mac
    with 16 cores, the build process at 20 GiB when compilation starts. It
    sets aside the base and reform ``income_tax`` columns, 1 GiB for the
    target rows and 1 GiB for results waiting (Anthony, 10 December 2026),
    not the base target columns it filled before
    PolicyEngine/microcosm#1964."""

    plan = _plan(pool_module)
    assert plan.stage is TARGET_COMPILATION
    assert plan.serial is False
    assert plan.chosen_by == PLANNER
    assert plan.reason is None
    assert plan.parent_at_start.footprint_bytes == 20 * GIB
    assert plan.parent_at_start.reserved == (
        ("the base and JCT reform income_tax columns", NATIONAL_INCOME_TAX_COLUMNS),
        ("the target rows", GIB),
        ("results waiting", GIB),
    )
    assert pool_module.TARGET_ROWS_BYTES == GIB
    assert plan.parent_peak.source == SUPPLIED
    room = _room(plan)
    assert plan.room_bytes == room
    assert (plan.worker_peak.bytes, plan.worker_peak.source) == (6 * GIB, INTERIM)
    # One unit's result is one float64 per target and JCT reform and
    # household of its batch: floor(1 GiB / that) = 10 units at once, at most
    # twice the workers.
    assert (
        pool_module.units_within_results(
            NATIONAL_TARGETS,
            NATIONAL_HOUSEHOLDS,
            2_000,
            jct_reforms=NATIONAL_JCT_REFORMS,
        )
        == 10
    )
    # min(cores - 1, floor(room / W), the units whose results fit in 1 GiB)
    assert room // (6 * GIB) == 12
    assert plan.workers == 10
    assert plan.memory_cap_bytes == max(6 * GIB, room // 10)
    assert plan.max_units_ahead == 10
    assert plan.max_units_per_worker is None


def test_each_requested_jct_reform_adds_one_income_tax_column(pool_module) -> None:
    """The build process keeps each requested JCT reform's household
    ``income_tax`` until compilation ends, beside the base one; the number
    of targets changes only the units at once, not what it sets aside."""

    no_reforms = _plan(pool_module, jct_reforms=0)
    assert no_reforms.parent_at_start.reserved == (
        ("the base and JCT reform income_tax columns", NATIONAL_HOUSEHOLDS * 8),
        ("the target rows", GIB),
        ("results waiting", GIB),
    )
    national = _plan(pool_module)
    assert (
        national.parent_at_start.bytes - no_reforms.parent_at_start.bytes
        == NATIONAL_JCT_REFORMS * NATIONAL_HOUSEHOLDS * 8
    )
    more_targets = _plan(pool_module, targets=28_048)
    assert more_targets.parent_at_start == national.parent_at_start
    assert more_targets.max_units_ahead == pool_module.units_within_results(
        28_048, NATIONAL_HOUSEHOLDS, 2_000, jct_reforms=NATIONAL_JCT_REFORMS
    )
    assert more_targets.max_units_ahead < national.max_units_ahead
    with pytest.raises(ValueError, match="JCT reforms"):
        _plan(pool_module, jct_reforms=-1)


def test_a_measured_worker_peak_is_planned_a_quarter_above_it(pool_module) -> None:
    """Once a pooled build has reported, its worker peak replaces the
    interim figure; the build process's figure is still the one when
    compilation starts."""
    plan = _plan(pool_module, model=_model(worker_bytes=4 * GIB))
    assert (plan.worker_peak.bytes, plan.worker_peak.source) == (5 * GIB, MEASURED)
    assert plan.parent_peak.source == SUPPLIED
    assert plan.workers == min(15, _room(plan) // (5 * GIB), 10)


def test_a_sample_build_plans_from_its_fraction_s_entry(pool_module) -> None:
    """A sample build's pool readings are kept under its fraction (the
    reader keys them by the resource plan's sample), so a sample build plans
    from its fraction's entry, and from the full-size entry where that has
    none (review round 2)."""
    model = _model(worker_bytes=3 * GIB, sample_fraction=0.05)
    sample = _plan(pool_module, model=model, sample_fraction=0.05)
    assert (sample.worker_peak.bytes, sample.worker_peak.source) == (
        int(3.75 * GIB),
        MEASURED,
    )
    assert sample.record()["figures"]["sample_fraction"] == 0.05
    full_size = _plan(pool_module, model=model)
    assert (full_size.worker_peak.bytes, full_size.worker_peak.source) == (
        6 * GIB,
        INTERIM,
    )
    unmeasured_sample = _plan(pool_module, sample_fraction=0.05)
    assert unmeasured_sample.worker_peak.bytes == 6 * GIB
    assert unmeasured_sample.sample_fraction == 0.05
    # With no entry at its fraction, a sample build reads the full-size one.
    full_size_measured = _plan(
        pool_module, model=_model(worker_bytes=4 * GIB), sample_fraction=0.05
    )
    assert (
        full_size_measured.worker_peak.bytes,
        full_size_measured.worker_peak.source,
    ) == (5 * GIB, MEASURED)


def test_results_waiting_limit_the_units_at_once_and_the_planner_s_workers(
    pool_module,
) -> None:
    """At the release tool's default 5,000-household batches one unit's
    result is about 233 MiB, so 4 fit in the 1 GiB set aside for results
    waiting; the planner starts no worker that could never get a unit."""

    plan = _plan(pool_module, batch=5_000)
    assert plan.worker_peak.bytes == 8 * GIB
    assert plan.pool_settings().planned_worker_peak_bytes == 8 * GIB
    assert (
        pool_module.units_within_results(
            NATIONAL_TARGETS,
            NATIONAL_HOUSEHOLDS,
            5_000,
            jct_reforms=NATIONAL_JCT_REFORMS,
        )
        == 4
    )
    assert _room(plan) // (8 * GIB) == 9
    assert plan.max_units_ahead == 4
    assert plan.workers == 4
    assert plan.memory_cap_bytes == max(8 * GIB, _room(plan) // 4)


def test_a_count_is_used_as_given_and_the_window_still_holds(pool_module) -> None:
    four = _plan(pool_module, {VARIABLE: "4"})
    assert (four.serial, four.workers, four.chosen_by) == (False, 4, f"{VARIABLE}=4")
    assert four.memory_cap_bytes == max(6 * GIB, _room(four) // 4)
    assert four.max_units_ahead == 8
    twelve = _plan(pool_module, {VARIABLE: "12"})
    assert twelve.workers == 12
    assert twelve.max_units_ahead == 10
    # A count needs no room: the operator asked for it.
    small = _plan(pool_module, {VARIABLE: "2"}, memory=16 * GIB)
    assert (small.serial, small.workers) == (False, 2)
    assert small.room_bytes < 0
    assert small.memory_cap_bytes == 6 * GIB


@pytest.mark.parametrize("value", ["", "auto"])
def test_blank_and_auto_are_the_planner_s_count(pool_module, value) -> None:
    assert _plan(pool_module, {VARIABLE: value}).chosen_by == PLANNER


def test_serial_compiles_in_the_build_process(pool_module) -> None:
    plan = _plan(pool_module, {VARIABLE: "serial"})
    assert plan.serial is True
    assert plan.chosen_by == f"{VARIABLE}=serial"
    assert plan.reason is None
    assert plan.workers is None
    assert plan.memory_cap_bytes is None
    assert plan.max_units_ahead is None
    assert plan.pool_settings() is None
    assert plan.describe() == (
        f"Target compilation runs in this process alone ({VARIABLE}=serial; "
        "16 usable core(s), 128.00 GiB of memory)."
    )


def test_no_room_for_one_worker_compiles_in_the_build_process_and_says_why(
    pool_module,
) -> None:
    """A 32 GiB machine's 24 GiB budget less the build process's 20 GiB,
    0.03 GiB of ``income_tax`` columns, 1 GiB for the target rows and 1 GiB
    for results leaves no room for one worker."""

    plan = _plan(pool_module, memory=32 * GIB)
    assert plan.serial is True
    assert plan.chosen_by == PLANNER
    assert plan.room_bytes < 6 * GIB
    assert plan.workers is None
    assert plan.pool_settings() is None
    assert "no room for one pool worker" in plan.reason
    assert "6.00 GiB" in plan.reason
    assert "24.00 GiB" in plan.reason
    assert plan.describe() == (
        f"Target compilation runs in this process: {plan.reason}"
    )
    # 40 GiB leaves room for one.
    assert _plan(pool_module, memory=40 * GIB).workers == 1


def test_a_footprint_that_cannot_be_read_compiles_in_the_build_process(
    pool_module,
) -> None:
    plan = _plan(pool_module, footprint=None)
    assert plan.serial is True
    assert plan.room_bytes is None
    assert "memory footprint cannot be read" in plan.reason
    # A count is still used as given.
    counted = _plan(pool_module, {VARIABLE: "3"}, footprint=None)
    assert (counted.serial, counted.workers) == (False, 3)
    assert counted.memory_cap_bytes == 6 * GIB


def test_the_five_percent_run_on_a_32_gib_machine(pool_module) -> None:
    plan = _plan(
        pool_module,
        memory=32 * GIB,
        cores=10,
        footprint=4 * GIB,
        households=17_647,
    )
    # 24 GiB less 4 GiB, 0.002 GiB of income_tax columns and 2 GiB for the
    # target rows and results waiting: two 6 GiB workers. (The base target
    # columns took 0.80 GiB, so three fitted before 10 December 2026.)
    assert _room(plan, footprint=4 * GIB, households=17_647) // (6 * GIB) == 2
    assert plan.workers == 2
    # One core: still one worker.
    assert (
        _plan(
            pool_module,
            memory=32 * GIB,
            cores=1,
            footprint=4 * GIB,
            households=17_647,
        ).workers
        == 1
    )


@pytest.mark.parametrize("batch", [None, 0, 17_647, 50_000])
def test_one_batch_of_every_household_runs_one_unit_at_a_time(
    pool_module, batch
) -> None:
    plan = _plan(
        pool_module,
        memory=128 * GIB,
        footprint=4 * GIB,
        households=17_647,
        batch=batch,
    )
    assert plan.worker_peak.bytes == 8 * GIB
    assert (
        pool_module.units_within_results(
            NATIONAL_TARGETS, 17_647, batch, jct_reforms=NATIONAL_JCT_REFORMS
        )
        == 1
    )
    assert plan.max_units_ahead == 1
    assert plan.workers == 1


@pytest.mark.parametrize("value", ["0", "-1", "x", "1.5", "two", " 3"])
def test_a_value_that_is_not_a_setting_is_refused(pool_module, value) -> None:
    with pytest.raises(PoolPlanError, match=VARIABLE):
        _plan(pool_module, {VARIABLE: value})


def test_a_budget_that_is_not_one_is_refused(pool_module) -> None:
    with pytest.raises(PoolPlanError, match="MICROCOSM_MEMORY_BUDGET"):
        _plan(pool_module, {"MICROCOSM_MEMORY_BUDGET": "75"})


def test_the_pool_settings_and_the_record(pool_module) -> None:
    plan = _plan(pool_module)
    # Each worker's planned peak also holds back new units while free memory
    # is low (tracker task 2.6 · 3).
    assert plan.pool_settings() == WorkerPoolSettings(
        workers=10,
        memory_cap_bytes=plan.memory_cap_bytes,
        max_units_per_worker=None,
        max_units_ahead=10,
        planned_worker_peak_bytes=6 * GIB,
    )
    record = plan.record()
    assert record["stage"] == "pooled_target_compilation"
    assert record["mode"] == "pooled"
    assert record["chosen_by"] == PLANNER
    assert record["reason"] is None
    assert record["workers"] == 10
    assert record["memory_cap_bytes"] == plan.memory_cap_bytes
    assert record["max_units_ahead"] == 10
    assert record["max_units_per_worker"] is None
    assert record["maximum_batch_size"] == 2_000
    assert record["worker_peak_bytes"] == 6 * GIB
    assert record["room_bytes"] == _room(plan)
    assert record["parent_at_start"] == {
        "footprint_bytes": 20 * GIB,
        "reserved_bytes": {
            "the base and JCT reform income_tax columns": NATIONAL_INCOME_TAX_COLUMNS,
            "the target rows": GIB,
            "results waiting": GIB,
        },
        "bytes": 20 * GIB + NATIONAL_INCOME_TAX_COLUMNS + 2 * GIB,
    }
    assert record["budget"] == plan.budget.record()
    assert pickle.loads(pickle.dumps(record)) == record
    serial = _plan(pool_module, {VARIABLE: "serial"}).record()
    assert serial["mode"] == "serial"
    assert serial["workers"] is None


def test_the_plan_line_names_each_figure(pool_module) -> None:
    line = _plan(pool_module).describe()
    assert line.startswith("Target compilation: up to 10 pool workers (planner; ")
    for figure in (
        "16 usable core(s)",
        "128.00 GiB of memory",
        "This process's footprint 20.00 GiB",
        "0.03 GiB for the base and JCT reform income_tax columns",
        "1.00 GiB for the target rows",
        "1.00 GiB for results waiting",
        "73.97 GiB of the budget of 96.00 GiB",
        "6.00 GiB per worker for batches of up to 2,000 households",
        "capped at 7.40 GiB",
        "at most 10 units at once",
        (
            "New units and worker starts wait while this machine's free "
            "memory, less what busy workers may still grow by to reach "
            "6.00 GiB each, is below 6.00 GiB."
        ),
    ):
        assert figure in line, figure


def _formula_before_the_planner(
    environment, *, footprint, targets, households, jct_reforms, batch, memory, cores
):
    """Target compilation's worker formula as it stood before tracker task
    2.6 · 5 moved it onto the planner (``plan_target_compilation_workers``
    on main at merge commit 402c3587d), copied here: the mode, workers, each
    worker's cap and the units at once. Only what the build process sets
    aside differs (Anthony, 10 December 2026): the base and JCT reform
    ``income_tax`` columns and 1 GiB for the target rows, in place of the
    base target columns (targets × households × 8 bytes), beside 1 GiB for
    results waiting."""
    value = environment.get(VARIABLE, "")
    requested = (
        None if value in ("", "auto") else "serial" if value == "serial" else int(value)
    )
    budget = host_resources.resource_budget(
        environment, total_memory_bytes=memory, usable_cores=cores
    )
    per_worker = 6 * GIB if batch is not None and 0 < batch <= 2_000 else 8 * GIB
    largest = (
        households if batch is None or batch <= 0 or batch >= households else batch
    )
    room = (
        None
        if footprint is None
        else budget.memory_budget_bytes
        - footprint
        - (1 + jct_reforms) * households * 8
        - GIB
        - GIB
    )
    units_within_results = max(1, GIB // max(1, (targets + jct_reforms) * largest * 8))
    if requested == "serial":
        return ("serial", None, None, None)
    if requested is None:
        if room is None or room // per_worker < 1:
            return ("serial", None, None, None)
        workers = min(
            max(1, budget.cores - 1), room // per_worker, units_within_results
        )
    else:
        workers = requested
    return (
        "pooled",
        workers,
        max(per_worker, (room or 0) // workers),
        min(2 * workers, units_within_results),
    )


def test_with_no_measurement_the_plan_is_the_formula_s_before_it(pool_module) -> None:
    """While the cost model holds no pooled reading for target compilation,
    its workers, caps, units at once and fallback to the build process are
    the formula's before the planner (Anthony, 9 December 2026), with the
    reservation of 10 December 2026."""
    compared = 0
    for memory, cores, footprint, households, batch, setting in itertools.product(
        (16 * GIB, 32 * GIB, int(31.3 * GIB), 48 * GIB, 64 * GIB, 128 * GIB),
        (1, 2, 10, 16, 18),
        (None, 2 * GIB, 20 * GIB, 40 * GIB),
        (17_647, NATIONAL_HOUSEHOLDS),
        (None, 0, 1, 2_000, 2_001, 5_000, 17_647),
        ("", "auto", "serial", "1", "4", "12"),
    ):
        environment = {VARIABLE: setting}
        plan = _plan(
            pool_module,
            environment,
            memory=memory,
            cores=cores,
            footprint=footprint,
            households=households,
            batch=batch,
        )
        expected = _formula_before_the_planner(
            environment,
            footprint=footprint,
            targets=NATIONAL_TARGETS,
            households=households,
            jct_reforms=NATIONAL_JCT_REFORMS,
            batch=batch,
            memory=memory,
            cores=cores,
        )
        assert (
            "serial" if plan.serial else "pooled",
            plan.workers,
            plan.memory_cap_bytes,
            plan.max_units_ahead,
        ) == expected, (memory, cores, footprint, households, batch, setting)
        compared += 1
    assert compared == 6 * 5 * 4 * 2 * 7 * 6


def test_a_unit_s_result_holds_its_batch_s_targets_and_reforms(pool_module) -> None:
    """A unit's result is one float64 per household of its batch for each
    target and each JCT reform's income tax, so each reform adds a column to
    what the results waiting may hold."""
    assert pool_module.units_within_results(1, 1_000, 1_000, jct_reforms=0) == (
        GIB // 8_000
    )
    assert pool_module.units_within_results(1, 1_000, 1_000, jct_reforms=1) == (
        GIB // 16_000
    )
    assert pool_module.units_within_results(GIB // 8, 1, None, jct_reforms=1) == 1


def test_units_hold_one_batch_and_its_reforms(pool_module) -> None:
    reforms = (
        ("jct_salt", "salt_deduction"),
        ("jct_medical", "medical_expense_deduction"),
    )
    units = pool_module.target_compilation_units(
        177, reforms, refuse_population_aggregates=True
    )
    assert not hasattr(pool_module, "REFORM_UNIT_BATCHES")
    assert [unit.batch for unit in units] == list(range(177))
    assert all(unit.reforms == reforms for unit in units)
    assert all(unit.n_batches == 177 for unit in units)
    assert all(unit.refuse_population_aggregates for unit in units)
    without_reforms = pool_module.target_compilation_units(
        5, (), refuse_population_aggregates=False
    )
    assert [(unit.batch, unit.reforms) for unit in without_reforms] == [
        (batch, ()) for batch in range(5)
    ]
    assert not any(unit.refuse_population_aggregates for unit in without_reforms)


def test_a_unit_names_its_batch_and_reforms(pool_module) -> None:
    unit_class = pool_module.TargetCompilationUnit
    base = unit_class(2, 177, (), True)
    assert base.describe() == ("target compilation, batch 3 of 177, with no JCT reform")
    reforms = unit_class(
        8,
        177,
        (
            ("jct_salt", "salt_deduction"),
            ("jct_medical", "medical_expense_deduction"),
        ),
        True,
    )
    assert (
        reforms.describe() == "target compilation, batch 9 of 177, with 2 JCT reforms"
    )
    one = unit_class(0, 1, (("jct_salt", "salt_deduction"),), False)
    assert one.describe() == "target compilation, batch 1 of 1, with 1 JCT reform"
    assert pickle.loads(pickle.dumps(reforms)) == reforms
    for batch in (-1, 177, 178):
        with pytest.raises(ValueError, match="within the frame's 177 batches"):
            unit_class(batch, 177, (), True)
    with pytest.raises(TypeError, match="integer"):
        unit_class(True, 177, (), True)
    with pytest.raises(TypeError, match="integer"):
        unit_class(0, 1.0, (), True)
    with pytest.raises(ValueError, match="measure and neutralized variable"):
        unit_class(0, 1, (("jct_salt",),), True)


class FixtureRefusalError(ValueError):
    """An exception class a worker raises, importable by name."""


class _UnbuildableError(Exception):
    def __init__(self, first, second) -> None:
        super().__init__(f"{first} and {second}")


def _raised(error):
    try:
        raise error
    except BaseException as caught:
        return caught


def test_a_failure_is_raised_again_with_its_own_class_and_message(
    pool_module,
) -> None:
    failure = pool_module.WorkerFailure.from_exception(
        _raised(FixtureRefusalError("batch 4/5 computed a population aggregate"))
    )
    failure = pickle.loads(pickle.dumps(failure))
    error = failure.exception()
    assert type(error) is FixtureRefusalError
    assert str(error) == "batch 4/5 computed a population aggregate"
    assert "FixtureRefusalError" in failure.traceback
    assert error.worker_traceback == failure.traceback
    builtin = pool_module.WorkerFailure.from_exception(_raised(KeyError("income_tax")))
    rebuilt = builtin.exception()
    assert type(rebuilt) is KeyError
    assert str(rebuilt) == "'income_tax'"


def test_a_release_tool_class_is_found_in_the_build_process_s_tool(
    pool_module,
) -> None:
    """A worker loads the tool under its own module name; the class is looked
    up in the tool the build process runs."""

    worker_tool = SimpleNamespace(__name__="_worker_copy_of_the_tool")
    tool_class = type(
        "ToolRefusal", (RuntimeError,), {"__module__": "_worker_copy_of_the_tool"}
    )
    parent_class = type(
        "ToolRefusal", (RuntimeError,), {"__module__": "the_build_process_tool"}
    )
    failure = pool_module.WorkerFailure.from_exception(
        _raised(tool_class("refused")), release_tool_module=worker_tool.__name__
    )
    assert failure.in_release_tool is True
    error = failure.exception(release_tool=SimpleNamespace(ToolRefusal=parent_class))
    assert type(error) is parent_class
    assert str(error) == "refused"


def test_a_class_that_cannot_be_rebuilt_becomes_a_runtime_error_naming_it(
    pool_module,
) -> None:
    failure = pool_module.WorkerFailure.from_exception(_raised(_UnbuildableError(1, 2)))
    error = failure.exception()
    assert type(error) is RuntimeError
    assert str(error) == (f"{__name__}._UnbuildableError in a pool worker: 1 and 2")
    missing = pool_module.WorkerFailure(
        error_module="no_such_module_for_this_test",
        error_qualname="Refusal",
        in_release_tool=False,
        arguments=pickle.dumps(("message",)),
        message="message",
        traceback="",
    )
    assert str(missing.exception()) == (
        "no_such_module_for_this_test.Refusal in a pool worker: message"
    )


def test_a_memory_error_is_never_returned_as_data(pool_module) -> None:
    with pytest.raises(TypeError, match="MemoryError"):
        pool_module.WorkerFailure.from_exception(_raised(MemoryError()))


def test_a_worker_starts_with_the_build_process_s_tool_and_its_setup(
    pool_module, tmp_path
) -> None:
    """The initializer loads the tool (refusing other bytes), runs the setup
    hook on it, then builds the named worker class; each unit is
    ``worker.run(unit)``."""

    tool = tmp_path / "fixture_pool_tool.py"
    tool.write_text(
        "SETUP = []\n"
        "class _FixtureWorker:\n"
        "    def __init__(self, scale):\n"
        "        self.scale = scale\n"
        "        self.setup_seen = list(SETUP)\n"
        "    def run(self, unit):\n"
        "        return unit * self.scale\n"
    )
    digest = hashlib.sha256(tool.read_bytes()).hexdigest()
    try:
        with pytest.raises(RuntimeError, match="SHA-256"):
            pool_module.start_release_tool_worker(
                "fixture_pool_tool", str(tool), "0" * 64, None, "_FixtureWorker", 3
            )
        worker = pool_module.start_release_tool_worker(
            "fixture_pool_tool",
            str(tool),
            digest,
            _record_setup,
            "_FixtureWorker",
            3,
        )
        assert worker.setup_seen == ["fixture_pool_tool"]
        assert pool_module.run_release_tool_unit(worker, 5) == 15
    finally:
        sys.modules.pop("fixture_pool_tool", None)


def _record_setup(tool) -> None:
    tool.SETUP.append(tool.__name__)
