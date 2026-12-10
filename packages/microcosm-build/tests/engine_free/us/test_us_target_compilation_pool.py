"""The worker plan, units and worker entry points of pooled target compilation.

``microcosm.build.us_runtime.target_compilation_pool`` holds what the release
tool sends to pool workers when it compiles its targets in the shared worker
pool (tracker task 2.3 · 1), how many workers it starts, and how an exception
a worker returns is raised again in the build process. The compilation itself
is tested in ``test_us_pooled_target_compilation.py``.

Anthony's decisions of 5 December 2026: units of one batch for the base pass
and of eight consecutive batches for each JCT reform pass; the setting
``MICROCOSM_BUILD_ENGINE_WORKERS``, which the input runs share since tracker
task 2.3 · 2 (unset or ``auto`` for the formula, a positive count, or
``serial``); the formula plans the build
process as its memory footprint when compilation starts, plus the base target
columns it fills (targets × households × 8 bytes), plus 1 GiB for unit
results waiting to be placed, and each worker as post-export scoring's
figure (6 GiB for batches of up to 2,000 households, 8 GiB above); no room
for one worker compiles in the build process, as before, and says why;
workers are replaced only when over their cap.
"""

from __future__ import annotations

import hashlib
import pickle
import sys
from types import SimpleNamespace

import pytest

from microcosm.build.us_runtime.build_engine_workers import BuildEngineWorkersError

GIB = 2**30
NATIONAL_TARGETS = 6_102
NATIONAL_HOUSEHOLDS = 352_932
VARIABLE = "MICROCOSM_BUILD_ENGINE_WORKERS"


@pytest.fixture
def pool_module():
    import microcosm.build.us_runtime.target_compilation_pool as module

    return module


def _plan(
    pool_module,
    environment=None,
    *,
    memory=128 * GIB,
    cores=16,
    footprint=20 * GIB,
    targets=NATIONAL_TARGETS,
    households=NATIONAL_HOUSEHOLDS,
    batch=2_000,
):
    return pool_module.plan_target_compilation_workers(
        environment or {},
        footprint_bytes=footprint,
        targets=targets,
        households=households,
        maximum_batch_size=batch,
        total_memory_bytes=int(memory),
        usable_cores=cores,
    )


def _room(plan, *, footprint=20 * GIB, households=NATIONAL_HOUSEHOLDS):
    return (
        plan.budget.memory_budget_bytes
        - footprint
        - NATIONAL_TARGETS * households * 8
        - GIB
    )


def test_the_formula_plans_the_build_process_the_base_columns_and_waiting_results(
    pool_module,
) -> None:
    """A national build at 2,000-household batches on the 128 GiB build Mac
    with 16 cores, the build process at 20 GiB when compilation starts."""

    plan = _plan(pool_module)
    assert plan.serial is False
    assert plan.chosen_by == "formula"
    assert plan.reason is None
    assert plan.footprint_bytes == 20 * GIB
    assert plan.base_column_bytes == NATIONAL_TARGETS * NATIONAL_HOUSEHOLDS * 8
    assert plan.results_waiting_bytes == GIB
    room = _room(plan)
    assert plan.room_bytes == room
    assert plan.worker_peak_bytes == 6 * GIB
    # One base unit's result: one float64 per target and household.
    assert plan.unit_result_bytes == NATIONAL_TARGETS * 2_000 * 8
    # min(cores - 1, floor(room / W), the units whose results fit in 1 GiB)
    assert room // (6 * GIB) == 9
    assert plan.workers == 9
    assert plan.memory_cap_bytes == max(6 * GIB, room // 9)
    # floor(1 GiB / one base unit's result) = 10 units at once, at most twice
    # the workers.
    assert plan.max_units_ahead == 10
    assert plan.max_units_per_worker is None


def test_results_waiting_limit_the_units_at_once_and_the_formula_s_workers(
    pool_module,
) -> None:
    """At the release tool's default 5,000-household batches one base unit's
    result is about 233 MiB, so 4 fit in the 1 GiB set aside for results
    waiting; the formula starts no worker that could never get a unit."""

    plan = _plan(pool_module, batch=5_000)
    assert plan.worker_peak_bytes == 8 * GIB
    assert plan.pool_settings().planned_worker_peak_bytes == 8 * GIB
    assert plan.unit_result_bytes == NATIONAL_TARGETS * 5_000 * 8
    assert _room(plan) // (8 * GIB) == 7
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
def test_blank_and_auto_are_the_formula(pool_module, value) -> None:
    assert _plan(pool_module, {VARIABLE: value}).chosen_by == "formula"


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
        f"Target compilation runs in this process ({VARIABLE}=serial)."
    )


def test_no_room_for_one_worker_compiles_in_the_build_process_and_says_why(
    pool_module,
) -> None:
    """A 48 GiB machine has a 36 GiB budget, less than the build process's
    20 GiB, the 16.05 GiB of base columns and the 1 GiB for results."""

    plan = _plan(pool_module, memory=48 * GIB)
    assert plan.serial is True
    assert plan.chosen_by == "formula"
    assert plan.room_bytes < 6 * GIB
    assert plan.workers is None
    assert plan.pool_settings() is None
    assert "no room for one pool worker" in plan.reason
    assert "6.00 GiB" in plan.reason
    assert "36.00 GiB" in plan.reason
    assert plan.describe() == (
        f"Target compilation runs in this process: {plan.reason}"
    )
    # 64 GiB leaves room for one.
    assert _plan(pool_module, memory=64 * GIB).workers == 1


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
    assert plan.workers == 3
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
    assert plan.worker_peak_bytes == 8 * GIB
    assert plan.unit_result_bytes == NATIONAL_TARGETS * 17_647 * 8
    assert plan.max_units_ahead == 1
    assert plan.workers == 1


@pytest.mark.parametrize("value", ["0", "-1", "x", "1.5", "two", " 3"])
def test_a_value_that_is_not_a_setting_is_refused(pool_module, value) -> None:
    with pytest.raises(BuildEngineWorkersError, match=VARIABLE):
        _plan(pool_module, {VARIABLE: value})


def test_a_budget_that_is_not_one_is_refused(pool_module) -> None:
    with pytest.raises(BuildEngineWorkersError, match="MICROCOSM_MEMORY_BUDGET"):
        _plan(pool_module, {"MICROCOSM_MEMORY_BUDGET": "75"})


def test_the_pool_settings_and_the_record(pool_module) -> None:
    from microcosm.build.worker_pool import WorkerPoolSettings

    plan = _plan(pool_module)
    assert plan.pool_settings() == WorkerPoolSettings(
        workers=9,
        memory_cap_bytes=plan.memory_cap_bytes,
        max_units_per_worker=None,
        max_units_ahead=10,
        planned_worker_peak_bytes=6 * GIB,
    )
    record = plan.record()
    assert record == {
        "mode": "pooled",
        "chosen_by": "formula",
        "reason": None,
        "footprint_bytes": 20 * GIB,
        "base_column_bytes": NATIONAL_TARGETS * NATIONAL_HOUSEHOLDS * 8,
        "results_waiting_bytes": GIB,
        "room_bytes": _room(plan),
        "maximum_batch_size": 2_000,
        "worker_peak_bytes": 6 * GIB,
        "unit_result_bytes": NATIONAL_TARGETS * 2_000 * 8,
        "workers": 9,
        "memory_cap_bytes": plan.memory_cap_bytes,
        "max_units_ahead": 10,
        "max_units_per_worker": None,
        "budget": plan.budget.record(),
    }
    assert pickle.loads(pickle.dumps(record)) == record
    serial = _plan(pool_module, {VARIABLE: "serial"}).record()
    assert serial["mode"] == "serial"
    assert serial["workers"] is None


def test_the_plan_line_names_each_figure(pool_module) -> None:
    line = _plan(pool_module).describe()
    assert line.startswith("Target compilation: up to 9 pool workers (formula; ")
    for figure in (
        "16 usable core(s)",
        "128.00 GiB of memory",
        "This process's footprint 20.00 GiB",
        "16.05 GiB for the base target columns",
        "1.00 GiB for results waiting",
        "58.95 GiB of the budget of 96.00 GiB",
        "6.00 GiB per worker for batches of up to 2,000 households",
        "capped at 6.55 GiB",
        "at most 10 units at once",
        (
            "New units and worker starts wait while this machine's free "
            "memory, less what busy workers may still grow by to reach "
            "6.00 GiB each, is below 6.00 GiB."
        ),
    ):
        assert figure in line, figure


def test_units_hold_one_base_batch_or_eight_reform_batches(pool_module) -> None:
    units = pool_module.target_compilation_units(
        177,
        (("jct_salt", "salt_deduction"), ("jct_medical", "medical_expense_deduction")),
        refuse_population_aggregates=True,
    )
    base = [unit for unit in units if unit.measure is None]
    reform = [unit for unit in units if unit.measure is not None]
    assert units[: len(base)] == tuple(base)
    assert [(unit.batch_start, unit.batch_stop) for unit in base] == [
        (batch, batch + 1) for batch in range(177)
    ]
    assert pool_module.REFORM_UNIT_BATCHES == 8
    # 23 units per reform: 22 of 8 batches and one of 1.
    salt = [unit for unit in reform if unit.measure == "jct_salt"]
    assert len(salt) == 23
    assert [(unit.batch_start, unit.batch_stop) for unit in salt] == [
        (start, min(start + 8, 177)) for start in range(0, 177, 8)
    ]
    assert all(unit.neutralized_variable == "salt_deduction" for unit in salt)
    assert [unit.measure for unit in reform] == ["jct_salt"] * 23 + ["jct_medical"] * 23
    assert all(unit.n_batches == 177 for unit in units)
    assert all(unit.refuse_population_aggregates for unit in units)
    smaller = pool_module.target_compilation_units(
        5,
        (("jct_salt", "salt_deduction"),),
        refuse_population_aggregates=False,
        reform_unit_batches=2,
    )
    assert [(unit.measure, unit.batch_start, unit.batch_stop) for unit in smaller] == [
        (None, 0, 1),
        (None, 1, 2),
        (None, 2, 3),
        (None, 3, 4),
        (None, 4, 5),
        ("jct_salt", 0, 2),
        ("jct_salt", 2, 4),
        ("jct_salt", 4, 5),
    ]


def test_a_unit_names_its_pass_and_batches(pool_module) -> None:
    unit_class = pool_module.TargetCompilationUnit
    base = unit_class(None, None, 2, 3, 177, True)
    assert base.describe() == "target compilation base pass, batch 3 of 177"
    reform = unit_class("jct_salt", "salt_deduction", 8, 16, 177, True)
    assert reform.describe() == (
        "target compilation JCT reform jct_salt (salt_deduction neutralized), "
        "batches 9-16 of 177"
    )
    assert pickle.loads(pickle.dumps(reform)) == reform
    for start, stop in ((0, 0), (3, 2), (-1, 2), (0, 178)):
        with pytest.raises(ValueError, match="non-empty range"):
            unit_class(None, None, start, stop, 177, True)
    with pytest.raises(ValueError, match="both or neither"):
        unit_class("jct_salt", None, 0, 1, 177, True)
    with pytest.raises(TypeError, match="integer"):
        unit_class(None, None, 0, True, 177, True)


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
