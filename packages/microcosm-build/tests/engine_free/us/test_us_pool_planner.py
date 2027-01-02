"""The pooled-stage planner (tracker task 2.6 · 2).

``microcosm.build.pool_planner`` sizes each pooled stage's worker pool from the
memory budget and the per-stage cost model (tracker task 2.6 · 1): the
workers, each worker's memory cap, and the refusal of a stage whose parent and
one worker do not fit within the budget. These tests hold it to Anthony's
decisions of 5 to 7 December 2026: every pooled stage on the planner; each
worker with the parent's thread settings (after the Linux thread check); one
setting per stage (``auto``, a count or ``serial``); every stage planned when
its command starts; measured peaks planned 25% above them; interim figures
where the model has no measurement.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from microcosm.build import host_resources, pool_planner, stage_cost_model
from microcosm.build.pool_planner import (
    INPUT_RUN_STAGES,
    INTERIM,
    MEASURED,
    PLANNER,
    POOLED_STAGES,
    POST_EXPORT_SCORING,
    REFUSE,
    SERIAL,
    STAGES_PLANNED_WHEN_THEY_START,
    SUPPLIED,
    TARGET_COMPILATION,
    ParentAtStart,
    PooledStage,
    PoolPlanError,
    plan_pooled_stage,
    plan_pooled_stage_at_start,
    plan_pooled_stage_at_start_from_environment,
    plan_pooled_stages,
    plan_pooled_stages_from_environment,
)
from microcosm.build.stage_cost_model import (
    BATCH_BANDS,
    LARGE_BATCHES,
    SMALL_BATCH_HOUSEHOLDS,
    SMALL_BATCHES,
    batch_band,
    load_stage_cost_model,
    read_stage_cost_model_document,
)
from microcosm.build.worker_pool import WorkerPoolSettings

GIB = 2**30
SETTING = "MICROCOSM_POST_EXPORT_WORKERS"
MACHINE = {
    "kind": "local",
    "os": "Darwin",
    "architecture": "arm64",
    "cpu_model": "Apple M5 Max",
    "logical_cpus": 18,
    "memory_total_bytes": 128 * GIB,
}
UNMEASURED = "No full-size certification has run pooled post-export scoring yet."
#: Certification's comparison with the national release, planned 25% above
#: what it measured (microcosm#2355): its two large processes, the
#: certifying process and the scoring tool's, at 10.50 GiB together, and one
#: of its workers at 5.30 GiB, with 0.7 GiB for Linux added as it is.
COMPARISON_PROCESSES = 11_274_289_153
COMPARISON_WORKER = 5_690_831_667


def _peak(value: int | None) -> dict[str, object] | None:
    if value is None:
        return None
    return {"bytes": value, "measure": "footprint", "source": "stage_end_figures"}


def _reading(
    run_id: str, *, parent: int | None, worker: int | None, day: int = 1
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "run_started_at": f"2026-12-{day:02d}T10:00:00+00:00",
        "stage_ended_at": f"2026-12-{day:02d}T12:00:00+00:00",
        "commit": "c" * 40,
        "machine": dict(MACHINE),
        "threads": None,
        "batch_size": 2_000,
        "tree_peak": _peak(None if parent is None else parent + 4 * GIB),
        "main_process_peak": _peak(parent),
        "worker_peak": _peak(worker),
        "one_worker_peak": None,
        "cpu_seconds": {"seconds": 100.0, "source": "stage_end_figures"},
        "wall_seconds": 60.0,
    }


def _entry(
    band: str,
    readings: list[dict[str, object]],
    *,
    stage: str = "post_export_scoring",
    run_kind: str = "certification",
    sample_fraction: float = 1.0,
) -> dict[str, object]:
    return {
        "pipeline": "us_fiscal_refresh",
        "run_kind": run_kind,
        "stage": stage,
        "sample_fraction": sample_fraction,
        "survey_years": None,
        "household_copies": None,
        "batch_band": band,
        "pooled": True,
        "unmeasured": None if readings else UNMEASURED,
        "readings": readings,
    }


def _model(*entries: dict[str, object]):
    """A cost model of ``entries``; post-export scoring's full-size entries
    are added unmeasured where ``entries`` has none."""
    keys = {
        (entry["stage"], entry["sample_fraction"], entry["batch_band"])
        for entry in entries
    }
    entries = list(entries)
    for band in BATCH_BANDS:
        if ("post_export_scoring", 1.0, band) not in keys:
            entries.append(_entry(band, []))
    return read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": entries,
        }
    )


def _measured(parent: int | None, worker: int | None, band: str = SMALL_BATCHES):
    """A model whose post-export scoring entry for ``band`` measured
    ``parent`` and ``worker``."""
    return _model(_entry(band, [_reading("run-a", parent=parent, worker=worker)]))


def _budget(memory: float, cores: int, environment: dict[str, str] | None = None):
    return host_resources.resource_budget(
        environment or {}, total_memory_bytes=int(memory), usable_cores=cores
    )


def _plan(
    memory: float,
    cores: int,
    *,
    model=None,
    environment: dict[str, str] | None = None,
    maximum_batch_size: int | None = 2_000,
    sample_fraction: float = 1.0,
):
    """Plan post-export scoring; ``model`` defaults to one that has measured
    nothing, so the interim figures apply whatever the packaged model holds
    once a refresh records a pooled certification."""
    environment = environment or {}
    return plan_pooled_stage(
        POST_EXPORT_SCORING,
        budget=_budget(memory, cores, environment),
        model=_model() if model is None else model,
        environment=environment,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=sample_fraction,
    )


# ---------------------------------------------------------------------------
# Workers and caps from the budget and the measured figures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("memory", "cores", "workers"),
    [
        # The 128 GiB, 18-core build Mac: 96 GiB budget less this process's
        # 5 GiB leaves room for 18 workers of 5 GiB, and 17 cores for
        # workers; less the comparison's 10.50 GiB it leaves room for 16 of
        # the comparison's 5.30 GiB workers (microcosm#2355).
        (128 * GIB, 18, 16),
        # Anthony's 32 GiB, 10-core Mac: 24 GiB less 5 GiB is three workers,
        # and 24 GiB less the comparison's 10.50 GiB is two of its workers.
        (32 * GIB, 10, 2),
        # The cores term: usable cores less one, at least one.
        (128 * GIB, 3, 2),
        (32 * GIB, 1, 1),
    ],
)
def test_measured_figures_are_planned_a_quarter_above_them(
    memory, cores, workers
) -> None:
    """Anthony, 7 December: every measured peak is planned 25% above it, for
    the worker count, the refusal and each worker's cap."""
    plan = _plan(memory, cores, model=_measured(4 * GIB, 4 * GIB))
    budget = int(memory) * 3 // 4
    assert plan.parent_peak.bytes == 5 * GIB
    assert plan.worker_peak.bytes == 5 * GIB
    assert (plan.parent_peak.source, plan.worker_peak.source) == (MEASURED, MEASURED)
    assert plan.parent_peak.measured_bytes == 4 * GIB
    assert plan.worker_peak.run_id == "run-a"
    assert not plan.serial
    assert plan.workers == workers
    assert plan.chosen_by == PLANNER
    # Each worker's cap shares out the room left beside the comparison's two
    # processes, which is smaller than the room beside this process, and is
    # at least the comparison's worker figure.
    assert plan.memory_cap_bytes == max(
        COMPARISON_WORKER, (budget - COMPARISON_PROCESSES) // workers
    )
    assert plan.planned_peak_bytes == 5 * GIB + workers * 5 * GIB
    assert plan.planned_peak_bytes <= budget
    assert plan.max_units_per_worker == 2


def test_a_measured_figure_is_rounded_up_to_a_whole_byte() -> None:
    plan = _plan(128 * GIB, 18, model=_measured(4 * GIB + 1, 3 * GIB + 3))
    assert plan.parent_peak.bytes == 5 * GIB + 2
    assert plan.worker_peak.bytes == (3 * GIB + 3) * 5 // 4 + 1


@pytest.mark.parametrize(
    ("memory", "cores", "maximum_batch_size", "per_worker", "workers", "cap"),
    [
        # Tracker decision 1.4 · 6 as amended on 30 November and 1 December:
        # 6 GiB for the certifying process, and per worker 6 GiB at batches
        # of up to 2,000 households (Route A's) and 8 GiB above, a whole-file
        # batch (0) or a size not known; planned as they are. The count is
        # held to the room beside the comparison's two processes, at the
        # larger of these figures and the comparison's 5.30 GiB per worker,
        # and each cap shares out that room (microcosm#2355).
        (128 * GIB, 18, 2_000, 6, 14, (96 * GIB - COMPARISON_PROCESSES) // 14),
        (128 * GIB, 18, 1, 6, 14, (96 * GIB - COMPARISON_PROCESSES) // 14),
        (32 * GIB, 10, 2_000, 6, 2, (24 * GIB - COMPARISON_PROCESSES) // 2),
        # 12 GiB less the comparison's 10.50 GiB has no room for a worker:
        # the count stays at least one, capped at its own figure.
        (16 * GIB, 8, 2_000, 6, 1, 6 * GIB),
        (128 * GIB, 18, 2_001, 8, 10, (96 * GIB - COMPARISON_PROCESSES) // 10),
        (128 * GIB, 18, 5_000, 8, 10, (96 * GIB - COMPARISON_PROCESSES) // 10),
        (32 * GIB, 10, 0, 8, 1, 24 * GIB - COMPARISON_PROCESSES),
        # The 32 GiB, 6-core design target and Anthony's Mac at large batches.
        (32 * GIB, 6, None, 8, 1, 24 * GIB - COMPARISON_PROCESSES),
        (32 * GIB, 10, None, 8, 1, 24 * GIB - COMPARISON_PROCESSES),
        # At large batches the room beside the comparison's 10.50 GiB holds
        # 8 GiB workers to one below about 35.3 GiB of memory, where the
        # room beside this process's 6 GiB would hold two from about 29.3
        # GiB: a Linux host's 31.3 GiB, a container given 32 * 10**9 bytes
        # (29.8 GiB) and 29 GiB get 1, capped at the comparison's room.
        (
            int(31.3 * GIB),
            10,
            None,
            8,
            1,
            3 * int(31.3 * GIB) // 4 - COMPARISON_PROCESSES,
        ),
        (32 * 10**9, 10, None, 8, 1, 3 * 32 * 10**9 // 4 - COMPARISON_PROCESSES),
        (29 * GIB, 10, None, 8, 1, 3 * 29 * GIB // 4 - COMPARISON_PROCESSES),
        # The cores term: usable cores less one, at least one.
        (128 * GIB, 3, None, 8, 2, (96 * GIB - COMPARISON_PROCESSES) // 2),
        (32 * GIB, 1, None, 8, 1, 24 * GIB - COMPARISON_PROCESSES),
    ],
)
def test_figures_no_run_measured_are_the_stage_s_interim_figures(
    memory, cores, maximum_batch_size, per_worker, workers, cap
) -> None:
    """Anthony, 7 December: while the cost model has no measurement of a
    figure, the planner uses the stage's interim figure, with no further
    margin, and records the model's reason. Until certification's scoring is
    measured, the plans are those of tracker decision 1.4 · 6."""
    for value in (None, "", "auto"):
        environment = {} if value is None else {SETTING: value}
        plan = _plan(
            memory,
            cores,
            environment=environment,
            maximum_batch_size=maximum_batch_size,
        )
        assert (plan.parent_peak.bytes, plan.worker_peak.bytes) == (
            6 * GIB,
            per_worker * GIB,
        )
        assert (plan.parent_peak.source, plan.worker_peak.source) == (
            INTERIM,
            INTERIM,
        )
        assert not plan.serial and plan.chosen_by == PLANNER
        assert (plan.workers, plan.memory_cap_bytes) == (workers, cap)
        assert plan.budget_bytes == int(memory) * 3 // 4
        assert plan.planned_peak_bytes == 6 * GIB + workers * per_worker * GIB
        assert plan.maximum_batch_size == maximum_batch_size
        # Named as the build's plan names it: the manifests' scoring block
        # holds the largest batch actually scored as max_batch_households.
        assert plan.record()["maximum_batch_size"] == maximum_batch_size
        assert "max_batch_households" not in plan.record()
        settings = plan.pool_settings()
        assert (settings.workers, settings.memory_cap_bytes) == (workers, cap)
        assert settings.max_units_per_worker == 2
        assert (settings.max_attempts, settings.max_units_ahead) == (2, None)
        # Tracker task 2.6 · 3 (Anthony, 7 December): the pool holds new
        # units and worker starts while free memory, less what running
        # workers may still grow by, is below one worker's planned peak.
        assert settings.planned_worker_peak_bytes == per_worker * GIB
    assert plan.worker_peak.reason == plan.parent_peak.reason == UNMEASURED
    assert plan.worker_peak.measured_bytes is None


@pytest.mark.parametrize(
    ("memory", "maximum_batch_size", "environment"),
    [
        # 75% of memory less this process's 6 GiB leaves no room for one
        # 8 GiB worker under about 18.7 GiB, nor for one 6 GiB worker at
        # Route A's batches under 16 GiB.
        (16 * GIB, 5_000, {}),
        (16 * GIB, None, {SETTING: "auto"}),
        (18.6 * GIB, None, {}),
        (15.9 * GIB, 2_000, {}),
        (128 * GIB, None, {"MICROCOSM_MEMORY_BUDGET": "12GiB"}),
    ],
)
def test_interim_figures_refuse_a_machine_too_small_for_one_worker(
    memory, maximum_batch_size, environment
) -> None:
    with pytest.raises(PoolPlanError) as refused:
        _plan(
            memory,
            8,
            environment=environment,
            maximum_batch_size=maximum_batch_size,
        )
    message = str(refused.value)
    assert "post-export scoring" in message and "interim" in message
    assert SETTING in message and SERIAL in message
    if memory == 16 * GIB and maximum_batch_size is None:
        assert "14.00 GiB" in message and "12.00 GiB" in message
    assert _plan(18.7 * GIB, 8, maximum_batch_size=None).workers == 1
    assert _plan(16 * GIB, 8, maximum_batch_size=2_000).workers == 1


def test_the_memory_budget_and_max_cores_set_the_two_terms() -> None:
    """``--memory-budget`` replaces 75% of memory and ``--max-cores`` holds
    the pool to N cores, at most N - 1 workers (tracker task 1.8 · 1;
    Anthony, 2 December)."""

    def build_mac(environment):
        return _plan(128 * GIB, 18, environment=environment, maximum_batch_size=None)

    # 96 GiB less the comparison's 10.50 GiB: ten 8 GiB workers
    # (microcosm#2355).
    assert build_mac({}).workers == 10
    amount = build_mac({"MICROCOSM_MEMORY_BUDGET": "24GiB"})
    # 24 GiB less the comparison's 10.50 GiB leaves 13.50 GiB: one 8 GiB
    # worker, capped at that room.
    assert (amount.workers, amount.budget_bytes, amount.memory_cap_bytes) == (
        1,
        24 * GIB,
        24 * GIB - COMPARISON_PROCESSES,
    )
    assert amount.budget.memory_budget.text == "24GiB"
    share = build_mac({"MICROCOSM_MEMORY_BUDGET": "0.5"})
    # 64 GiB less the comparison's 10.50 GiB: six workers.
    assert (share.workers, share.budget_bytes) == (6, 64 * GIB)
    assert "50% of memory" in share.describe()
    capped = build_mac({"MICROCOSM_MAX_CORES": "4"})
    assert capped.workers == 3
    assert (capped.usable_cores, capped.budget.max_cores) == (18, 4)
    assert build_mac({"MICROCOSM_MAX_CORES": "64"}).workers == 10
    assert build_mac({"MICROCOSM_MAX_CORES": "1"}).workers == 1


def test_each_figure_falls_back_to_its_interim_figure_on_its_own() -> None:
    """A run that measured a worker's peak but not its parent's: the worker's
    figure is measured, the parent's interim."""
    plan = _plan(128 * GIB, 18, model=_measured(None, 4 * GIB))
    assert plan.worker_peak.source == MEASURED
    assert plan.worker_peak.bytes == 5 * GIB
    assert plan.parent_peak.source == INTERIM
    assert plan.parent_peak.bytes == 6 * GIB
    assert "main_process_peak" in plan.parent_peak.reason
    # 96 GiB less 6 GiB leaves room for 18 workers of 5 GiB, and there are
    # 17 cores for workers; 96 GiB less the comparison's 10.50 GiB leaves
    # room for 16 of its 5.30 GiB workers (microcosm#2355).
    assert plan.workers == 16


def test_a_sample_run_reads_its_own_figures_then_the_full_size_ones() -> None:
    model = _model(
        _entry(SMALL_BATCHES, [_reading("full", parent=4 * GIB, worker=4 * GIB)]),
        _entry(
            SMALL_BATCHES,
            [_reading("sample", parent=2 * GIB, worker=None)],
            sample_fraction=0.05,
        ),
    )
    sample = _plan(32 * GIB, 10, model=model, sample_fraction=0.05)
    assert sample.parent_peak.bytes == 2 * GIB * 5 // 4
    assert sample.parent_peak.sample_fraction == 0.05
    # The sample's entry measured no worker: the full-size figure is read.
    assert (sample.worker_peak.run_id, sample.worker_peak.sample_fraction) == (
        "full",
        1.0,
    )
    # A fraction the model has no entry for reads the full-size figures.
    other = _plan(32 * GIB, 10, model=model, sample_fraction=0.1)
    assert other.parent_peak.run_id == "full"
    assert other.record()["figures"]["sample_fraction"] == 0.1


# ---------------------------------------------------------------------------
# The refusal, and the operator's setting
# ---------------------------------------------------------------------------


def test_a_stage_whose_parent_and_one_worker_do_not_fit_is_refused() -> None:
    """Measured 8 GiB each, planned at 10 GiB: 20 GiB do not fit within a
    24 GiB machine's 18 GiB budget."""
    model = _measured(8 * GIB, 8 * GIB)
    for value in (None, "", "auto"):
        environment = {} if value is None else {SETTING: value}
        with pytest.raises(PoolPlanError) as refused:
            _plan(24 * GIB, 8, model=model, environment=environment)
        message = str(refused.value)
        assert "post-export scoring" in message
        # Each figure says what the run measured and what the margin added,
        # as the plan's printed line does (review round 1).
        assert message.count("10.00 GiB: 8.00 GiB measured plus 25%") == 2
        assert "GiB, measured" not in message
        assert "20.00 GiB" in message and "18.00 GiB" in message
        assert SETTING in message and SERIAL in message
        # Neither command that plans takes --memory-budget; every command
        # reads the variable (review round 3).
        assert "MICROCOSM_MEMORY_BUDGET" in message
        assert "--memory-budget" not in message
    assert _plan(27 * GIB, 8, model=model).workers == 1
    # A count or serial runs anyway (tracker decision 1.4 · 6, part 3); the
    # plan says its peak is above the budget.
    named = _plan(24 * GIB, 8, model=model, environment={SETTING: "2"})
    assert (named.workers, named.chosen_by) == (2, f"{SETTING}=2")
    assert named.memory_cap_bytes == 10 * GIB
    assert named.planned_peak_bytes > named.budget_bytes
    assert "above" in named.describe()
    assert _plan(24 * GIB, 8, model=model, environment={SETTING: SERIAL}).serial


def test_a_measured_parent_peak_is_printed_with_what_it_covers() -> None:
    """Anthony, 8 December: the cost model's measured peak for the
    certifying process is its largest over the post-export stages, baseline
    passes included, which run before the workers start. The planner keeps
    that larger figure, and the printed plan and a refusal say what it
    covers; an interim figure prints no such note."""
    covers = "baseline passes included"
    measured = _plan(128 * GIB, 18, model=_measured(8 * GIB, 4 * GIB))
    assert covers in measured.describe()
    assert covers not in _plan(128 * GIB, 18).describe()
    with pytest.raises(PoolPlanError) as refused:
        _plan(24 * GIB, 8, model=_measured(8 * GIB, 8 * GIB))
    assert covers in str(refused.value)


def test_the_stage_s_setting_names_a_count_or_serial() -> None:
    one = _plan(32 * GIB, 10, environment={SETTING: "1"})
    # One pool worker, a process of its own with the cap and replacement,
    # capped at the room beside the comparison's two processes
    # (microcosm#2355), which is smaller than the 18 GiB beside this one.
    assert (one.serial, one.workers, one.memory_cap_bytes) == (
        False,
        1,
        24 * GIB - COMPARISON_PROCESSES,
    )
    many = _plan(32 * GIB, 10, environment={SETTING: "12"})
    assert (many.workers, many.memory_cap_bytes) == (12, 6 * GIB)
    serial = _plan(32 * GIB, 10, environment={SETTING: SERIAL})
    assert serial.serial and serial.workers is None
    assert serial.chosen_by == f"{SETTING}={SERIAL}"
    assert serial.pool_settings() is None
    assert serial.planned_peak_bytes is None
    assert "in this process alone" in serial.describe()
    # A count the operator names is not held to --max-cores.
    capped = _plan(
        128 * GIB, 18, environment={SETTING: "6", "MICROCOSM_MAX_CORES": "4"}
    )
    assert capped.workers == 6
    assert _plan(128 * GIB, 18, environment={"MICROCOSM_MAX_CORES": "4"}).workers == 3


@pytest.mark.parametrize("value", ["0", "-1", "four", " 4", "4.0", "+4", "Serial"])
def test_any_other_setting_is_refused(value) -> None:
    with pytest.raises(PoolPlanError, match=SETTING):
        _plan(32 * GIB, 10, environment={SETTING: value})


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------


def test_workers_score_with_the_parent_s_thread_settings() -> None:
    """Anthony, 5 December: fewer threads per worker only if the Linux check
    found no byte that changes with the thread count; on x86_64 (emulated)
    the tax-scale products changed at 50,000 entries or more, so each worker inherits the
    parent's thread variables (tracker decision 1.4 · 6, part 5): the pool
    is given no environment of its own."""
    environment = {
        "MICROCOSM_THREADS": "8",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
    }
    for memory, cores in ((128 * GIB, 18), (32 * GIB, 10), (16 * GIB, 8)):
        plan = _plan(memory, cores, environment=environment)
        assert "runs with this process's thread settings" in plan.describe()
        assert "threads_per_worker" not in plan.record()
        assert plan.pool_settings().worker_environment is None


# ---------------------------------------------------------------------------
# What the plan records and prints
# ---------------------------------------------------------------------------


def test_the_plan_records_its_figures_and_where_they_came_from() -> None:
    plan = _plan(32 * GIB, 10)
    reason = plan.worker_peak.reason
    assert plan.record() == {
        "stage": "post_export_scoring",
        "mode": "pooled",
        "chosen_by": PLANNER,
        "workers": 2,
        "maximum_batch_size": 2_000,
        "parent_peak_bytes": 6 * GIB,
        "worker_peak_bytes": 6 * GIB,
        "planned_peak_bytes": 18 * GIB,
        "memory_cap_bytes": (24 * GIB - COMPARISON_PROCESSES) // 2,
        "max_units_per_worker": 2,
        # The comparison's planned figures, with the worker figure the plan
        # used: this stage's 6 GiB, the larger (microcosm#2355).
        "comparison": {
            "processes_peak_bytes": COMPARISON_PROCESSES,
            "worker_peak_bytes": 6 * GIB,
        },
        "figures": {
            "margin": "1/4",
            "sample_fraction": 1.0,
            "parent": {
                "bytes": 6 * GIB,
                "source": INTERIM,
                "measured_bytes": None,
                "run_id": None,
                "measure": None,
                "sample_fraction": None,
                "reason": plan.parent_peak.reason,
            },
            "worker": {
                "bytes": 6 * GIB,
                "source": INTERIM,
                "measured_bytes": None,
                "run_id": None,
                "measure": None,
                "sample_fraction": None,
                "reason": reason,
            },
        },
    }
    json.dumps(plan.record(), allow_nan=False)
    line = plan.describe()
    for text in (
        "Post-export scoring: up to 2 pool workers",
        PLANNER,
        "24.00 GiB",
        "6.00 GiB for this process",
        "6.00 GiB per worker for batches of up to 2,000 households",
        "interim figures, tracker decision 1.4 · 6",
        "within the budget of 24.00 GiB",
        "capped at 6.75 GiB",
        "runs with this process's thread settings",
        "replaced after 2 units",
        "New units and worker starts wait while this machine's free memory",
        "is below 6.00 GiB",
    ):
        assert text in line, text
    measured = _plan(128 * GIB, 18, model=_measured(4 * GIB, 4 * GIB))
    assert "measured figures plus 25%" in measured.describe()
    assert measured.record()["figures"]["worker"] == {
        "bytes": 5 * GIB,
        "source": MEASURED,
        "measured_bytes": 4 * GIB,
        "run_id": "run-a",
        "measure": "footprint",
        "sample_fraction": 1.0,
        "reason": None,
    }
    budget = _plan(128 * GIB, 18, environment={"MICROCOSM_MAX_CORES": "4"})
    assert "18 usable core(s), --max-cores 4" in budget.describe()
    serial = _plan(32 * GIB, 10, environment={SETTING: SERIAL}).record()
    assert {name: serial[name] for name in serial if name != "figures"} == {
        "stage": "post_export_scoring",
        "mode": SERIAL,
        "chosen_by": f"{SETTING}={SERIAL}",
        "workers": None,
        "maximum_batch_size": 2_000,
        "parent_peak_bytes": 6 * GIB,
        "worker_peak_bytes": 6 * GIB,
        "planned_peak_bytes": None,
        "memory_cap_bytes": None,
        "max_units_per_worker": None,
    }


# ---------------------------------------------------------------------------
# Room for certification's comparison with the national release
# (microcosm#2355)
# ---------------------------------------------------------------------------

#: The certification of 16 December 2026 of a dense build of 345,942
#: households: the certifying process's and one post-export worker's peaks.
DENSE_CERTIFICATION_PARENT = 4_613_020_656
DENSE_CERTIFICATION_WORKER = 3_446_476_544


@pytest.mark.parametrize(
    ("memory_gib", "cores", "workers", "cap"),
    [
        # 12 GiB, and 13.50 GiB on an 18 GiB Mac, have no room for one
        # comparison worker beside its two processes: at least one worker.
        (16, 8, 1, 5_690_831_667),
        (18, 12, 1, 5_690_831_667),
        (24, 12, 1, 8_053_063_679),
        (32, 16, 2, 7_247_757_311),
        (64, 16, 7, 5_752_188_342),
        # The 128 GiB, 18-core build Mac and 128 GiB Linux with 32 cores:
        # the comparison's room, not the cores, holds them to 16.
        (128, 18, 16, 5_737_807_871),
        (128, 32, 16, 5_737_807_871),
        # Modal's long container (128 GiB, 16 cores): the cores hold it to 15.
        (128, 16, 15, 6_120_328_396),
    ],
)
def test_certification_plans_room_for_the_comparison(
    memory_gib, cores, workers, cap
) -> None:
    """Certification's comparison with the national release runs on the
    post-export plan's pool settings, beside two large processes: the
    certifying process and the scoring tool's. ``auto`` plans no more workers
    than fit beside them, at least one, and each worker's cap shares out the
    smaller room, at least the comparison's worker figure. With the figures
    of the 16 December certification of a dense build, the default budget
    and 2,000-household batches, issue #2355's 18 GiB, 24 GiB and 32 GiB
    machines, and the release build rule's 64 GiB and 128 GiB Linux ones, get
    no more workers than fit there."""
    model = _measured(DENSE_CERTIFICATION_PARENT, DENSE_CERTIFICATION_WORKER)
    plan = _plan(memory_gib * GIB, cores, model=model)
    assert (plan.workers, plan.chosen_by) == (workers, PLANNER)
    assert plan.memory_cap_bytes == cap
    assert plan.record()["comparison"] == {
        "processes_peak_bytes": COMPARISON_PROCESSES,
        "worker_peak_bytes": COMPARISON_WORKER,
    }
    # One post-export worker's planned peak stays its own measured figure
    # plus 25%: the pool's free-memory wait and the build driver's admission
    # figure keep it.
    assert plan.worker_peak.bytes == 4_308_095_680
    assert plan.record()["worker_peak_bytes"] == 4_308_095_680
    assert plan.pool_settings().planned_worker_peak_bytes == 4_308_095_680
    comparison_peak = COMPARISON_PROCESSES + workers * COMPARISON_WORKER
    against = "above" if comparison_peak > plan.budget_bytes else "within"
    # The sentence names certification, which the export probe does not run,
    # and says "above the budget" where one worker does not fit beside the
    # comparison's two processes, as on 16 and 18 GiB (review round 1).
    assert (
        ". Certification's comparison with the national release runs "
        "the same number of workers beside its two large processes, planned "
        "at 10.50 GiB for those processes and 5.30 GiB per worker: a peak of "
        f"{comparison_peak / GIB:.2f} GiB, {against} the budget. Each worker"
    ) in plan.describe()
    assert "leaves room" not in plan.describe()


def test_the_comparison_s_room_holds_larger_batches_and_counts_set_by_hand() -> None:
    """At larger batches post-export scoring's own interim 8 GiB per worker
    is larger than the comparison's 5.30 GiB, and is the comparison's worker
    figure; a count set by hand stays as given, capped at no less than the
    comparison's worker figure; a serial plan runs no comparison workers and
    records no comparison block."""
    model = _measured(DENSE_CERTIFICATION_PARENT, DENSE_CERTIFICATION_WORKER)
    larger = _plan(128 * GIB, 18, model=model, maximum_batch_size=5_000)
    assert larger.workers == 10
    assert larger.worker_peak.bytes == 8 * GIB
    assert larger.record()["comparison"] == {
        "processes_peak_bytes": COMPARISON_PROCESSES,
        "worker_peak_bytes": 8 * GIB,
    }
    named = _plan(24 * GIB, 12, model=model, environment={SETTING: "4"})
    assert (named.workers, named.chosen_by) == (4, f"{SETTING}=4")
    assert named.memory_cap_bytes == COMPARISON_WORKER
    assert named.record()["comparison"]["worker_peak_bytes"] == COMPARISON_WORKER
    serial = _plan(24 * GIB, 12, model=model, environment={SETTING: SERIAL})
    assert serial.serial
    assert "comparison" not in serial.record()
    assert "comparison" not in serial.describe()


def test_a_stage_s_comparison_figures_come_together_on_a_stage_its_command_plans() -> (
    None
):
    """A stage takes both comparison figures or neither, each a positive whole
    number of bytes, and a stage that plans when it starts takes none; only
    post-export scoring has them."""
    assert {
        "comparison_processes_peak_bytes",
        "comparison_worker_peak_bytes",
    } <= set(PooledStage.__dataclass_fields__)
    fields = _stage_fields(POST_EXPORT_SCORING)
    assert (
        POST_EXPORT_SCORING.comparison_processes_peak_bytes,
        POST_EXPORT_SCORING.comparison_worker_peak_bytes,
    ) == (COMPARISON_PROCESSES, COMPARISON_WORKER)
    neither = {
        "comparison_processes_peak_bytes": None,
        "comparison_worker_peak_bytes": None,
    }
    assert PooledStage(**{**fields, **neither}).comparison_worker_peak_bytes is None
    for change in (
        {"comparison_worker_peak_bytes": None},
        {"comparison_processes_peak_bytes": None},
        {"comparison_processes_peak_bytes": 0},
        {"comparison_worker_peak_bytes": -1},
        {"comparison_worker_peak_bytes": True},
        {"comparison_processes_peak_bytes": 10.5 * GIB},
    ):
        with pytest.raises(ValueError, match="comparison"):
            PooledStage(**{**fields, **change})
    with pytest.raises(ValueError, match="comparison"):
        PooledStage(
            **{
                **_stage_fields(TARGET_COMPILATION),
                "comparison_processes_peak_bytes": COMPARISON_PROCESSES,
                "comparison_worker_peak_bytes": COMPARISON_WORKER,
            }
        )
    for stage in (
        *STAGES_PLANNED_WHEN_THEY_START.values(),
        *pool_planner.LOCAL_AREA_STAGES.values(),
    ):
        assert stage.comparison_processes_peak_bytes is None
        assert stage.comparison_worker_peak_bytes is None


# ---------------------------------------------------------------------------
# Every stage a command runs, planned when it starts
# ---------------------------------------------------------------------------

OTHER_STAGE = PooledStage(
    name="fixture_pooled_stage",
    pipeline="us_fiscal_refresh",
    run_kind="certification",
    description="the fixture's pooled stage",
    workers_setting="MICROCOSM_FIXTURE_WORKERS",
    max_units_per_worker=None,
    interim_parent_peak_bytes=2 * GIB,
    interim_worker_peak_bytes={SMALL_BATCHES: 40 * GIB, LARGE_BATCHES: 44 * GIB},
    interim_source="the fixture",
)


def test_a_command_plans_every_pooled_stage_before_it_refuses() -> None:
    """Anthony, 7 December: a command plans every pooled stage it will run
    when it starts, so one that cannot fit stops it before any work; one
    refusal names every stage that cannot run."""
    model = _model(
        _entry(SMALL_BATCHES, [], stage=OTHER_STAGE.name),
        _entry(LARGE_BATCHES, [], stage=OTHER_STAGE.name),
    )
    stages = (POST_EXPORT_SCORING, OTHER_STAGE)
    plans = plan_pooled_stages(
        stages, budget=_budget(128 * GIB, 18), model=model, maximum_batch_size=2_000
    )
    assert list(plans) == ["post_export_scoring", "fixture_pooled_stage"]
    assert plans["fixture_pooled_stage"].workers == 2
    with pytest.raises(PoolPlanError) as refused:
        plan_pooled_stages(stages, budget=_budget(32 * GIB, 10), model=model)
    message = str(refused.value)
    assert "the fixture's pooled stage" in message
    assert "post-export scoring" not in message
    with pytest.raises(PoolPlanError) as both:
        plan_pooled_stages(stages, budget=_budget(8 * GIB, 10), model=model)
    assert "post-export scoring" in str(both.value)
    assert "the fixture's pooled stage" in str(both.value)


def test_a_stage_the_model_has_no_entry_for_plans_with_its_interim_figures() -> None:
    """Anthony, 7 December: a figure no run has measured is the stage's
    interim figure. A stage the cost model has no entry for yet is planned
    the same way, for the batch band the model would read, and a count or
    serial setting runs it (review round 1)."""
    model = _model()
    budget = _budget(128 * GIB, 18)
    for size in (None, 0, 1, 2_000, 2_001, 5_000):
        try:
            plan = plan_pooled_stage(
                OTHER_STAGE,
                budget=budget,
                model=model,
                environment={},
                maximum_batch_size=size,
            )
        except PoolPlanError as error:
            pytest.fail(f"the stage was refused at batch size {size}: {error}")
        per_worker = OTHER_STAGE.interim_worker_peak_bytes[batch_band(size)]
        assert (plan.parent_peak.bytes, plan.worker_peak.bytes) == (
            2 * GIB,
            per_worker,
        )
        assert (plan.parent_peak.source, plan.worker_peak.source) == (
            INTERIM,
            INTERIM,
        )
        # Each reason names the batch band the model was searched for
        # (review round 3).
        for peak in (plan.parent_peak, plan.worker_peak):
            assert "no entry" in peak.reason
            assert f"batches {batch_band(size)}" in peak.reason
        # 96 GiB less this process's 2 GiB: two workers of 40 or 44 GiB.
        assert plan.workers == 2
        # A stage without comparison figures is planned as before
        # microcosm#2355: no comparison in its record or its line, and each
        # worker capped at max(W, (budget - P) / workers) (review round 1).
        assert "comparison" not in plan.record()
        assert "national release" not in plan.describe()
        assert plan.memory_cap_bytes == max(
            per_worker, (plan.budget_bytes - 2 * GIB) // plan.workers
        )
    sample = plan_pooled_stage(
        OTHER_STAGE,
        budget=budget,
        model=model,
        environment={},
        maximum_batch_size=2_000,
        sample_fraction=0.05,
    )
    assert "sample 0.05 batches up_to_2000" in sample.worker_peak.reason
    assert "nor at full size" in sample.worker_peak.reason
    for value in ("1", SERIAL):
        try:
            named = plan_pooled_stage(
                OTHER_STAGE,
                budget=_budget(8 * GIB, 4),
                model=model,
                environment={OTHER_STAGE.workers_setting: value},
            )
        except PoolPlanError as error:
            pytest.fail(f"the stage was refused with {value}: {error}")
        assert named.chosen_by == f"{OTHER_STAGE.workers_setting}={value}"


def test_a_measured_peak_of_zero_bytes_is_refused_whatever_the_setting() -> None:
    """No process's peak is 0 bytes, so a reading of 0 is refused as the
    model's error, with every setting, rather than divided by or planned
    with (review round 2)."""
    for parent, worker, figure in (
        (0, 5 * GIB, "main_process_peak"),
        (5 * GIB, 0, "worker_peak"),
    ):
        model = _measured(parent, worker)
        for value in (SERIAL, "2", ""):
            with pytest.raises(PoolPlanError) as refusal:
                _plan(128 * GIB, 18, model=model, environment={SETTING: value})
            message = str(refusal.value)
            assert f"{figure} of 0 bytes" in message
            assert "run-a" in message


def test_a_model_entry_that_is_not_a_pooled_stage_s_is_refused_whatever_the_setting() -> (
    None
):
    """The planner's table and the cost model disagree about the stage, so
    no setting runs it."""
    entry = {
        **_entry(SMALL_BATCHES, []),
        "batch_band": None,
        "pooled": False,
    }
    model = read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": [entry],
        }
    )
    for value in (SERIAL, "2", ""):
        with pytest.raises(PoolPlanError, match="is not a pooled stage's"):
            _plan(128 * GIB, 18, model=model, environment={SETTING: value})


def test_the_environment_supplies_the_budget_the_setting_and_the_model() -> None:
    plans = plan_pooled_stages_from_environment(
        (POST_EXPORT_SCORING,),
        {"MICROCOSM_MEMORY_BUDGET": "24GiB"},
        total_memory_bytes=128 * GIB,
        usable_cores=18,
        maximum_batch_size=2_000,
        model=_model(),
    )
    plan = plans["post_export_scoring"]
    # 24 GiB less the comparison's 10.50 GiB: two 6 GiB workers
    # (microcosm#2355).
    assert (plan.workers, plan.budget_bytes) == (2, 24 * GIB)
    assert "24.00 GiB set by --memory-budget" in plan.describe()
    # Without a model, the packaged one is read.
    packaged = plan_pooled_stages_from_environment(
        (POST_EXPORT_SCORING,),
        {},
        total_memory_bytes=128 * GIB,
        usable_cores=18,
        maximum_batch_size=2_000,
    )["post_export_scoring"]
    assert (
        packaged.record()
        == plan_pooled_stage(
            POST_EXPORT_SCORING,
            budget=_budget(128 * GIB, 18),
            model=load_stage_cost_model(),
            environment={},
            maximum_batch_size=2_000,
        ).record()
    )
    given = plan_pooled_stages_from_environment(
        (POST_EXPORT_SCORING,),
        {},
        total_memory_bytes=128 * GIB,
        usable_cores=18,
        maximum_batch_size=2_000,
        model=_measured(4 * GIB, 4 * GIB),
    )
    assert given["post_export_scoring"].worker_peak.source == MEASURED
    for environment, named in (
        ({"MICROCOSM_MEMORY_BUDGET": "75"}, "MICROCOSM_MEMORY_BUDGET"),
        ({"MICROCOSM_MEMORY_BUDGET": "256GiB"}, "above"),
        ({"MICROCOSM_MAX_CORES": "x"}, "MICROCOSM_MAX_CORES"),
        # The stage's setting is read first.
        ({"MICROCOSM_MEMORY_BUDGET": "75", SETTING: "lots"}, SETTING),
    ):
        with pytest.raises(PoolPlanError, match=named):
            plan_pooled_stages_from_environment(
                (POST_EXPORT_SCORING,),
                environment,
                total_memory_bytes=128 * GIB,
                usable_cores=18,
            )


# ---------------------------------------------------------------------------
# The stage table
# ---------------------------------------------------------------------------


def test_a_pooled_stage_needs_interim_figures_for_both_batch_bands() -> None:
    """Anthony, 7 December: a pooled stage with neither measured nor interim
    figures is refused."""
    fields = {
        "name": "fixture",
        "pipeline": "us_fiscal_refresh",
        "run_kind": "certification",
        "description": "a fixture",
        "workers_setting": "MICROCOSM_FIXTURE_WORKERS",
        "max_units_per_worker": 2,
        "interim_parent_peak_bytes": GIB,
        "interim_worker_peak_bytes": {SMALL_BATCHES: GIB, LARGE_BATCHES: GIB},
        "interim_source": "a test",
    }
    assert PooledStage(**fields).interim_worker_peak_bytes[SMALL_BATCHES] == GIB
    for change in (
        {"interim_worker_peak_bytes": {SMALL_BATCHES: GIB}},
        {"interim_worker_peak_bytes": {SMALL_BATCHES: GIB, LARGE_BATCHES: 0}},
        {"interim_parent_peak_bytes": 0},
        {"interim_parent_peak_bytes": True},
        {"max_units_per_worker": 0},
        {"workers_setting": ""},
    ):
        with pytest.raises(ValueError):
            PooledStage(**{**fields, **change})


def test_every_planned_stage_has_full_size_entries_in_the_packaged_model() -> None:
    """The packaged model holds a pooled full-size entry for each band of
    each planned stage, those that plan when their command starts and those
    that plan when they start (tracker task 2.6 · 5), so a plan records the
    model's own figures or its reason they are unmeasured, and no stage is
    refused as not pooled. (The planner also plans a stage the model has no
    entry for.)"""
    model = load_stage_cost_model()
    assert POOLED_STAGES == {"post_export_scoring": POST_EXPORT_SCORING}
    settings = [stage.workers_setting for stage in POOLED_STAGES.values()]
    assert len(set(settings)) == len(settings)
    for stage in (*POOLED_STAGES.values(), *STAGES_PLANNED_WHEN_THEY_START.values()):
        assert set(stage.interim_worker_peak_bytes) == set(BATCH_BANDS)
        for size, band in ((2_000, SMALL_BATCHES), (5_000, LARGE_BATCHES)):
            entry = model.find(
                stage.pipeline,
                stage.name,
                run_kind=stage.run_kind,
                maximum_batch_size=size,
            )
            assert entry is not None and entry.pooled
            assert entry.key.batch_band == band


def test_the_planner_s_copies_of_other_modules_names_match_them() -> None:
    """The planner imports only the standard library, so it holds its own
    copies of a few names; each must match the module it copies."""
    assert pool_planner._BATCH_BANDS == BATCH_BANDS
    assert pool_planner._SMALL_BATCH_HOUSEHOLDS == SMALL_BATCH_HOUSEHOLDS
    assert pool_planner._MEMORY_BUDGET_VARIABLE == host_resources.MEMORY_BUDGET_VARIABLE
    assert pool_planner._MEMORY_BUDGET_OPTION == host_resources.MEMORY_BUDGET_OPTION
    assert pool_planner._MAX_CORES_OPTION == host_resources.MAX_CORES_OPTION


def test_the_planner_loaded_from_its_file_plans_without_the_build_package() -> None:
    """Route A's driver and supervisor (tracker task 2.6 · 4) can load the
    planner, the budget and the cost model from their files and plan a stage
    without loading numpy or the microcosm packages, and plan as the package
    does."""
    build = Path(pool_planner.__file__).resolve().parent
    expected = plan_pooled_stage(
        POST_EXPORT_SCORING,
        budget=_budget(128 * GIB, 18),
        model=load_stage_cost_model(),
        environment={},
        maximum_batch_size=2_000,
    )
    script = f"""
import importlib.util, json, sys

def load(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module

resources = load("planner_test_host_resources", {str(build / "host_resources.py")!r})
costs = load("planner_test_stage_cost_model", {str(build / "stage_cost_model.py")!r})
planner = load("planner_test_pool_planner", {str(build / "pool_planner.py")!r})
budget = resources.resource_budget({{}}, total_memory_bytes=128 * 2**30, usable_cores=18)
plan = planner.plan_pooled_stage(
    planner.POST_EXPORT_SCORING,
    budget=budget,
    model=costs.load_stage_cost_model(),
    environment={{}},
    maximum_batch_size=2000,
)
print(json.dumps([plan.record(),
                  any(name == "numpy" or name.startswith("microcosm") for name in sys.modules)]))
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == [expected.record(), False]


# ---------------------------------------------------------------------------
# Stages that plan when they start (tracker task 2.6 · 5)
# ---------------------------------------------------------------------------

BUILD_ENGINE_WORKERS = "MICROCOSM_BUILD_ENGINE_WORKERS"
INPUT_RUN_NAMES = (
    "december_ssi_amounts",
    "aca_source_inputs",
    "medicaid_eligibility",
    "snap_eligibility",
    "other_health_insurance_premiums",
)
#: What a national build's target compilation sets aside beside its
#: footprint (Anthony, 10 December 2026): the base ``income_tax`` column and
#: the 11 JCT reforms' columns, 352,932 households × 8 bytes each, 1 GiB for
#: the target rows and 1 GiB for results waiting.
NATIONAL_INCOME_TAX_COLUMNS = (1 + 11) * 352_932 * 8
NATIONAL_RESERVED = NATIONAL_INCOME_TAX_COLUMNS + 2 * GIB


def _national_parent(footprint: int | None = 20 * GIB) -> ParentAtStart:
    return ParentAtStart(
        footprint_bytes=footprint,
        reserved=(
            ("the base and JCT reform income_tax columns", NATIONAL_INCOME_TAX_COLUMNS),
            ("the target rows", GIB),
            ("results waiting", GIB),
        ),
    )


def _plan_at_start(
    memory: float,
    cores: int,
    *,
    stage: PooledStage = TARGET_COMPILATION,
    parent: ParentAtStart | None = None,
    model=None,
    environment: dict[str, str] | None = None,
    maximum_batch_size: int | None = 2_000,
    units: int | None = None,
    units_at_once: int | None = None,
):
    environment = environment or {}
    return plan_pooled_stage_at_start(
        stage,
        parent=_national_parent() if parent is None else parent,
        budget=_budget(memory, cores, environment),
        model=_model() if model is None else model,
        environment=environment,
        maximum_batch_size=maximum_batch_size,
        units=units,
        units_at_once=units_at_once,
    )


def _start_stage_entry(
    stage: PooledStage, band: str, readings: list[dict[str, object]]
) -> dict[str, object]:
    return _entry(band, readings, stage=stage.name, run_kind=stage.run_kind)


def test_stages_that_plan_when_they_start_are_kept_apart_from_the_others() -> None:
    """Anthony, 9 December: target compilation and the five population-wide
    input runs plan when each starts, from the build process's figure then;
    with no room for one worker under ``auto`` they run in the build
    process, as before; they share ``MICROCOSM_BUILD_ENGINE_WORKERS``. They
    stay out of ``POOLED_STAGES``, which Route A's supervisor plans when each
    command starts (tracker task 2.6 · 4)."""
    assert list(STAGES_PLANNED_WHEN_THEY_START) == [
        "pooled_target_compilation",
        *INPUT_RUN_NAMES,
    ]
    assert list(INPUT_RUN_STAGES) == list(INPUT_RUN_NAMES)
    assert STAGES_PLANNED_WHEN_THEY_START["pooled_target_compilation"] is (
        TARGET_COMPILATION
    )
    assert not set(STAGES_PLANNED_WHEN_THEY_START) & set(POOLED_STAGES)
    for stage in STAGES_PLANNED_WHEN_THEY_START.values():
        assert stage.plans_at_stage_start
        assert stage.without_room == SERIAL
        assert stage.workers_setting == BUILD_ENGINE_WORKERS
        assert (stage.pipeline, stage.run_kind) == ("us_fiscal_refresh", "release")
        # Workers are replaced only when over their cap.
        assert stage.max_units_per_worker is None
        # Post-export scoring's interim worker figures, as before.
        assert stage.interim_worker_peak_bytes == (
            POST_EXPORT_SCORING.interim_worker_peak_bytes
        )
        assert stage.interim_parent_peak_bytes is None
    assert TARGET_COMPILATION.description == "target compilation"
    assert [stage.description for stage in INPUT_RUN_STAGES.values()] == [
        "the December SSI run",
        "the ACA source-input run",
        "the Medicaid eligibility run",
        "the SNAP eligibility run",
        "the other-health-insurance premium run",
    ]
    assert not POST_EXPORT_SCORING.plans_at_stage_start
    assert POST_EXPORT_SCORING.without_room == REFUSE


def test_a_stage_that_plans_when_it_starts_is_not_planned_at_command_start() -> None:
    with pytest.raises(ValueError, match="when it starts"):
        plan_pooled_stage(
            TARGET_COMPILATION, budget=_budget(128 * GIB, 18), model=_model()
        )
    with pytest.raises(ValueError, match="when its command starts"):
        _plan_at_start(128 * GIB, 18, stage=POST_EXPORT_SCORING)


def test_the_stage_s_own_parent_figure_replaces_the_model_s() -> None:
    """The build process's footprint when target compilation starts, plus
    what it sets aside, is the parent's planned peak; the model's measured parent peak is not used, its worker
    peak is, 25% above it."""
    measured = _model(
        _start_stage_entry(
            TARGET_COMPILATION,
            SMALL_BATCHES,
            [_reading("run-t", parent=50 * GIB, worker=4 * GIB)],
        )
    )
    plan = _plan_at_start(128 * GIB, 16, model=measured)
    supplied = 20 * GIB + NATIONAL_RESERVED
    assert (plan.parent_peak.bytes, plan.parent_peak.source) == (supplied, SUPPLIED)
    assert plan.parent_peak.measured_bytes is None
    assert (plan.worker_peak.bytes, plan.worker_peak.source) == (5 * GIB, MEASURED)
    room = 96 * GIB - supplied
    assert plan.workers == min(15, room // (5 * GIB))
    assert plan.chosen_by == PLANNER
    assert plan.reason is None
    assert plan.memory_cap_bytes == max(5 * GIB, room // plan.workers)
    assert plan.planned_peak_bytes == supplied + plan.workers * 5 * GIB
    assert plan.parent_at_start == _national_parent()
    # Unmeasured, the worker is the interim 6 GiB at 2,000-household
    # batches and 8 GiB above.
    interim = _plan_at_start(128 * GIB, 16)
    assert (interim.worker_peak.bytes, interim.worker_peak.source) == (
        6 * GIB,
        INTERIM,
    )
    assert _plan_at_start(
        128 * GIB, 16, maximum_batch_size=5_000
    ).worker_peak.bytes == (8 * GIB)


def test_with_no_room_a_stage_runs_in_its_parent_or_is_refused_as_it_says() -> None:
    """A 32 GiB machine's 24 GiB budget less the build process's 20 GiB,
    0.03 GiB of ``income_tax`` columns, 1 GiB for the target rows and 1 GiB
    for results leaves no room for one worker: target compilation runs in
    the build process and says why; a stage that says ``refuse`` is
    refused."""
    plan = _plan_at_start(32 * GIB, 16)
    assert plan.serial and plan.workers is None
    assert plan.chosen_by == PLANNER
    assert plan.pool_settings() is None
    assert "no room for one pool worker of 6.00 GiB" in plan.reason
    assert "within the memory budget of 24.00 GiB" in plan.reason
    assert (
        "this process's footprint 20.00 GiB, 0.03 GiB for the base and JCT "
        "reform income_tax columns, 1.00 GiB for the target rows"
    ) in plan.reason
    assert "and 1.00 GiB for results waiting leave 1.97 GiB" in plan.reason
    assert f"Set {BUILD_ENGINE_WORKERS} to a number of workers" in plan.reason
    assert "--memory-budget" in plan.reason
    assert plan.describe() == f"Target compilation runs in this process: {plan.reason}"
    # 40 GiB leaves room for one.
    assert _plan_at_start(40 * GIB, 16).workers == 1
    refusing = PooledStage(
        **{
            **_stage_fields(TARGET_COMPILATION),
            "name": "fixture_refusing_stage",
            "description": "the fixture's refusing stage",
            "without_room": REFUSE,
        }
    )
    with pytest.raises(
        PoolPlanError,
        match="The fixture's refusing stage cannot run on this machine: there is "
        "no room for one pool worker",
    ):
        _plan_at_start(32 * GIB, 16, stage=refusing)
    # A count needs no room: the operator asked for it.
    counted = _plan_at_start(32 * GIB, 16, environment={BUILD_ENGINE_WORKERS: "2"})
    assert (counted.serial, counted.workers) == (False, 2)
    assert counted.memory_cap_bytes == 6 * GIB


def _stage_fields(stage: PooledStage) -> dict[str, object]:
    return {name: getattr(stage, name) for name in PooledStage.__dataclass_fields__}


def test_a_footprint_that_cannot_be_read_plans_no_room() -> None:
    plan = _plan_at_start(128 * GIB, 16, parent=_national_parent(None))
    assert plan.serial
    assert plan.parent_peak is None
    assert "memory footprint cannot be read" in plan.reason
    assert f"Set {BUILD_ENGINE_WORKERS} to a number of workers" in plan.reason
    counted = _plan_at_start(
        128 * GIB,
        16,
        parent=_national_parent(None),
        environment={BUILD_ENGINE_WORKERS: "3"},
    )
    assert (counted.serial, counted.workers) == (False, 3)
    assert counted.parent_peak is None
    assert counted.planned_peak_bytes is None
    assert counted.memory_cap_bytes == 6 * GIB
    line = counted.describe()
    assert "This process's footprint cannot be read" in line
    assert "no room within the budget of 96.00 GiB is planned" in line
    assert "0.00 GiB" not in line


def test_units_cap_the_workers_and_one_unit_runs_in_the_parent() -> None:
    """An input run starts no more workers than it has household batches,
    also when the operator names more, and a run of one batch runs in the
    build process."""
    stage = INPUT_RUN_STAGES["snap_eligibility"]
    parent = ParentAtStart(footprint_bytes=20 * GIB, reserved=(("its results", GIB),))
    plan = _plan_at_start(128 * GIB, 16, stage=stage, parent=parent, units=177)
    # 96 GiB less 21 GiB: twelve 6 GiB workers.
    assert plan.workers == 12
    assert plan.memory_cap_bytes == 75 * GIB // 12
    assert plan.units == 177
    assert (
        _plan_at_start(128 * GIB, 16, stage=stage, parent=parent, units=5).workers == 5
    )
    counted = _plan_at_start(
        128 * GIB,
        16,
        stage=stage,
        parent=parent,
        units=3,
        environment={BUILD_ENGINE_WORKERS: "20"},
    )
    assert counted.workers == 3
    assert counted.memory_cap_bytes == 75 * GIB // 3
    for setting in ("auto", "4"):
        one = _plan_at_start(
            128 * GIB,
            16,
            stage=stage,
            parent=parent,
            units=1,
            environment={BUILD_ENGINE_WORKERS: setting},
        )
        assert one.serial
        assert "one household batch" in one.reason
        assert one.chosen_by == (
            PLANNER if setting == "auto" else f"{BUILD_ENGINE_WORKERS}=4"
        )
        assert one.describe() == (
            f"The SNAP eligibility run runs in this process: {one.reason}"
        )


def test_units_at_once_cap_the_workers_and_the_units_in_flight() -> None:
    """Target compilation keeps at most the units whose results fit in the
    1 GiB it sets aside running or waiting at once, and at most twice the
    workers; ``auto`` starts no more workers than that."""
    plan = _plan_at_start(128 * GIB, 16, units_at_once=10)
    assert plan.workers == 10
    assert plan.max_units_ahead == 10
    four = _plan_at_start(128 * GIB, 16, units_at_once=4)
    assert (four.workers, four.max_units_ahead) == (4, 4)
    # A count is used as given; the limit on units at once still holds.
    counted = _plan_at_start(
        128 * GIB, 16, units_at_once=10, environment={BUILD_ENGINE_WORKERS: "4"}
    )
    assert (counted.workers, counted.max_units_ahead) == (4, 8)
    many = _plan_at_start(
        128 * GIB, 16, units_at_once=10, environment={BUILD_ENGINE_WORKERS: "12"}
    )
    assert (many.workers, many.max_units_ahead) == (12, 10)
    assert _plan_at_start(128 * GIB, 16).max_units_ahead is None


def test_a_stage_start_plan_s_pool_settings_record_and_line() -> None:
    plan = _plan_at_start(128 * GIB, 16, units_at_once=10)
    room = 96 * GIB - (20 * GIB + NATIONAL_RESERVED)
    # Each worker's planned peak also holds back new units while free
    # memory is low (tracker task 2.6 · 3).
    assert plan.pool_settings() == WorkerPoolSettings(
        workers=10,
        memory_cap_bytes=max(6 * GIB, room // 10),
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
    assert record["units"] is None
    assert record["max_units_ahead"] == 10
    assert record["parent_peak_bytes"] == 20 * GIB + NATIONAL_RESERVED
    assert record["worker_peak_bytes"] == 6 * GIB
    assert record["parent_at_start"] == {
        "footprint_bytes": 20 * GIB,
        "reserved_bytes": {
            "the base and JCT reform income_tax columns": NATIONAL_INCOME_TAX_COLUMNS,
            "the target rows": GIB,
            "results waiting": GIB,
        },
        "bytes": 20 * GIB + NATIONAL_RESERVED,
    }
    assert record["figures"]["parent"]["source"] == SUPPLIED
    assert record["figures"]["worker"]["source"] == INTERIM
    assert record["budget"] == plan.budget.record()
    assert json.loads(json.dumps(record)) == record
    line = plan.describe()
    assert line.startswith("Target compilation: up to 10 pool workers (planner; ")
    for figure in (
        "16 usable core(s)",
        "128.00 GiB of memory",
        "This process's footprint 20.00 GiB",
        "0.03 GiB for the base and JCT reform income_tax columns",
        "1.00 GiB for the target rows",
        "1.00 GiB for results waiting",
        "leave 73.97 GiB of the budget of 96.00 GiB",
        "6.00 GiB per worker for batches of up to 2,000 households",
        "capped at 7.40 GiB",
        "at most 10 units at once",
    ):
        assert figure in line, figure
    serial = _plan_at_start(128 * GIB, 16, environment={BUILD_ENGINE_WORKERS: "serial"})
    assert serial.serial and serial.reason is None
    assert serial.record()["mode"] == "serial"
    assert serial.chosen_by == f"{BUILD_ENGINE_WORKERS}=serial"


def test_a_stage_that_plans_when_it_starts_declares_so() -> None:
    """Only a stage that plans when it starts may leave out the parent's
    interim figure, since its parent supplies its own; ``without_room`` is
    ``refuse`` or ``serial``."""
    fields = _stage_fields(TARGET_COMPILATION)
    assert PooledStage(**fields) == TARGET_COMPILATION
    for change in (
        {"plans_at_stage_start": False},
        {"without_room": "wait"},
        {"unit_name": ""},
        {"setting_counts": ""},
        {"interim_parent_peak_bytes": GIB},
    ):
        with pytest.raises(ValueError):
            PooledStage(**{**fields, **change})


def test_the_environment_supplies_the_budget_and_the_model_at_stage_start() -> None:
    plan = plan_pooled_stage_at_start_from_environment(
        TARGET_COMPILATION,
        {"MICROCOSM_MEMORY_BUDGET": "64GiB"},
        parent=_national_parent(),
        total_memory_bytes=128 * GIB,
        usable_cores=16,
        maximum_batch_size=2_000,
    )
    # The plan of the same budget from the packaged model, whatever it holds
    # (64 GiB less 22.03 GiB leaves six workers at a planned 6.4 GiB).
    assert plan.budget_bytes == 64 * GIB
    assert (
        plan.record()
        == plan_pooled_stage_at_start(
            TARGET_COMPILATION,
            parent=_national_parent(),
            budget=plan.budget,
            model=load_stage_cost_model(),
            maximum_batch_size=2_000,
        ).record()
    )
    for value in ("lots", "0", " 2"):
        with pytest.raises(
            PoolPlanError,
            match=f"{BUILD_ENGINE_WORKERS} must be auto, serial or a positive "
            "whole number of pool workers for the build's policyengine-us runs",
        ):
            plan_pooled_stage_at_start_from_environment(
                TARGET_COMPILATION,
                {BUILD_ENGINE_WORKERS: value},
                parent=_national_parent(),
                total_memory_bytes=128 * GIB,
                usable_cores=16,
            )
    with pytest.raises(PoolPlanError, match="MICROCOSM_MEMORY_BUDGET"):
        plan_pooled_stage_at_start_from_environment(
            TARGET_COMPILATION,
            {"MICROCOSM_MEMORY_BUDGET": "75"},
            parent=_national_parent(),
            total_memory_bytes=128 * GIB,
            usable_cores=16,
        )


# ---------------------------------------------------------------------------
# The local-area release build's stages (tracker task 3.1 · 2)
# ---------------------------------------------------------------------------

LOCAL_MATERIALIZE_WORKERS = "MICROCOSM_LOCAL_MATERIALIZE_WORKERS"
LOCAL_AREA_STAGE_NAMES = (
    "materialize_chunks",
    "december_ssi_amounts",
    "medicaid_eligibility",
    "aca_source_inputs",
    "snap_eligibility",
)
#: The local-area stages of the take-up steps' engine runs, named as the
#: national build names its runs of the same pass (tracker tasks 3.1 · 2 and
#: 3.1 · 5).
LOCAL_AREA_TAKE_UP_STAGE_NAMES = LOCAL_AREA_STAGE_NAMES[1:]


def _local_parent(footprint: int | None = 20 * GIB) -> ParentAtStart:
    """The local-area build process when one of its pools starts: its
    footprint and 1 GiB for the pool's results, as the national input runs
    plan theirs (``plan_input_run_workers``)."""
    return ParentAtStart(footprint_bytes=footprint, reserved=(("its results", GIB),))


def test_the_local_area_build_s_stages_plan_when_they_start() -> None:
    """The shared planner plans the pools of the local-area release build's
    ``materialize`` stage when each starts: the matrix chunks, and the
    take-up steps' engine runs (the SSI and Medicaid step's, the ACA step's
    since tracker task 3.1 · 5, and the SNAP step's, microcosm#1712 part B),
    named as the national build names its runs of the same pass. They read
    ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``, replace a worker after two
    units, and with no room for one worker run in the build process. Until a
    build measures them, a chunk worker is planned at post-export scoring's
    6 GiB and 8 GiB, a take-up worker at 6 GiB and 16 GiB. They are kept
    apart from ``POOLED_STAGES`` and from ``STAGES_PLANNED_WHEN_THEY_START``,
    where the take-up stages' names are the national input runs'."""
    local_area_stages = pool_planner.LOCAL_AREA_STAGES
    assert "LOCAL_AREA_STAGES" in pool_planner.__all__
    assert tuple(local_area_stages) == LOCAL_AREA_STAGE_NAMES
    for name, stage in local_area_stages.items():
        assert stage.name == name
        assert (stage.pipeline, stage.run_kind) == ("us_acs_local_release", "build")
        assert stage.workers_setting == LOCAL_MATERIALIZE_WORKERS
        assert stage.plans_at_stage_start
        assert stage.interim_parent_peak_bytes is None
        assert stage.without_room == SERIAL
        assert stage.max_units_per_worker == 2
        assert stage not in POOLED_STAGES.values()
        assert stage not in STAGES_PLANNED_WHEN_THEY_START.values()
    chunks = local_area_stages["materialize_chunks"]
    assert chunks.interim_worker_peak_bytes == {
        SMALL_BATCHES: 6 * GIB,
        LARGE_BATCHES: 8 * GIB,
    }
    assert chunks.interim_worker_peak_bytes == (
        POST_EXPORT_SCORING.interim_worker_peak_bytes
    )
    assert chunks.unit_name == "household chunk"
    for name in LOCAL_AREA_TAKE_UP_STAGE_NAMES:
        take_up = local_area_stages[name]
        assert take_up.interim_worker_peak_bytes == {
            SMALL_BATCHES: 6 * GIB,
            LARGE_BATCHES: 16 * GIB,
        }
        assert take_up.unit_name == "household batch"
        assert take_up != INPUT_RUN_STAGES[name]
    assert local_area_stages["aca_source_inputs"].description == (
        "the local-area ACA source-input run"
    )
    # One setting for them all, named as the materialize stage names it.
    with pytest.raises(
        PoolPlanError,
        match=f"{LOCAL_MATERIALIZE_WORKERS} must be auto, serial or a positive "
        "whole number of materialize workers, got 'two'",
    ):
        _plan_at_start(
            128 * GIB,
            18,
            stage=chunks,
            parent=_local_parent(),
            environment={LOCAL_MATERIALIZE_WORKERS: "two"},
        )


@pytest.mark.parametrize(
    ("name", "run_label"),
    [
        ("december_ssi_amounts", "The local-area December SSI run"),
        ("medicaid_eligibility", "The local-area Medicaid eligibility run"),
        ("aca_source_inputs", "The local-area ACA source-input run"),
        ("snap_eligibility", "The local-area SNAP eligibility run"),
    ],
)
def test_a_local_area_take_up_run_is_planned_from_the_build_process_then(
    name, run_label
) -> None:
    """On the 128 GiB, 18-core build Mac the budget is 96 GiB. With the build
    process at 20 GiB and 1 GiB for the run's results, 75 GiB remain: four
    take-up workers of 16 GiB for batches of 40,000 households, each capped
    at a quarter of 75 GiB and replaced after two batches. With 4 cores, the
    cores bound the count at three. Each take-up run, the ACA step's since
    tracker task 3.1 · 5, is planned so."""
    assert name in LOCAL_AREA_TAKE_UP_STAGE_NAMES
    stage = pool_planner.LOCAL_AREA_STAGES[name]
    plan = _plan_at_start(
        128 * GIB,
        18,
        stage=stage,
        parent=_local_parent(),
        maximum_batch_size=40_000,
        units=9,
    )
    assert (plan.serial, plan.workers, plan.chosen_by) == (False, 4, PLANNER)
    assert plan.worker_peak.bytes == 16 * GIB
    assert plan.memory_cap_bytes == 75 * GIB // 4
    assert plan.max_units_per_worker == 2
    assert plan.pool_settings() == WorkerPoolSettings(
        workers=4,
        memory_cap_bytes=75 * GIB // 4,
        max_units_per_worker=2,
        planned_worker_peak_bytes=16 * GIB,
    )
    record = plan.record()
    assert record["stage"] == name
    assert record["maximum_batch_size"] == 40_000
    assert record["max_units_per_worker"] == 2
    line = plan.describe()
    assert line.startswith(
        f"{run_label}: 9 household batches on up to 4 pool "
        "workers (planner; 18 usable core(s), 128.00 GiB of memory)."
    )
    assert "replaced after 2 household batches" in line
    assert "replaced only when over the cap" not in line
    assert (
        _plan_at_start(
            128 * GIB,
            4,
            stage=stage,
            parent=_local_parent(),
            maximum_batch_size=40_000,
            units=9,
        ).workers
        == 3
    )
    # Batches of up to 2,000 households plan 6 GiB workers.
    assert (
        _plan_at_start(
            128 * GIB,
            18,
            stage=stage,
            parent=_local_parent(),
            maximum_batch_size=2_000,
            units=40,
        ).workers
        == 12
    )


def test_local_area_chunks_with_no_room_for_a_worker_run_in_the_build_process() -> None:
    """On 32 GiB the budget is 24 GiB; beside the build process's 20 GiB and
    1 GiB there is no room for an 8 GiB chunk worker, so the chunks run in
    the build process and the plan says why, where the chunk plan before the
    shared planner stopped the stage. A run of one unit runs there too."""
    chunks = pool_planner.LOCAL_AREA_STAGES["materialize_chunks"]
    plan = _plan_at_start(
        32 * GIB,
        10,
        stage=chunks,
        parent=_local_parent(),
        maximum_batch_size=5_000,
        units=20,
    )
    assert plan.serial and plan.workers is None
    assert plan.chosen_by == PLANNER
    assert "no room for one pool worker of 8.00 GiB" in plan.reason
    assert f"Set {LOCAL_MATERIALIZE_WORKERS} to a number of workers" in plan.reason
    assert plan.describe() == (
        f"The materialize stage's engine pass runs in this process: {plan.reason}"
    )
    for setting in ("auto", "3"):
        one = _plan_at_start(
            128 * GIB,
            18,
            stage=chunks,
            parent=_local_parent(),
            maximum_batch_size=5_000,
            units=1,
            environment={LOCAL_MATERIALIZE_WORKERS: setting},
        )
        assert one.serial
        assert "it has one household chunk" in one.reason
    serial = _plan_at_start(
        128 * GIB,
        18,
        stage=chunks,
        parent=_local_parent(),
        units=20,
        environment={LOCAL_MATERIALIZE_WORKERS: "serial"},
    )
    assert serial.serial and serial.reason is None
    assert serial.chosen_by == f"{LOCAL_MATERIALIZE_WORKERS}=serial"
