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
    INTERIM,
    MEASURED,
    PLANNER,
    POOLED_STAGES,
    POST_EXPORT_SCORING,
    SERIAL,
    PooledStage,
    PoolPlanError,
    plan_pooled_stage,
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
        # 5 GiB leaves room for 18 workers of 5 GiB; 17 cores for workers.
        (128 * GIB, 18, 17),
        # Anthony's 32 GiB, 10-core Mac: 24 GiB less 5 GiB is three workers.
        (32 * GIB, 10, 3),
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
    # Each worker's cap shares out the room left beside this process.
    assert plan.memory_cap_bytes == max(5 * GIB, (budget - 5 * GIB) // workers)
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
        # batch (0) or a size not known; planned as they are.
        (128 * GIB, 18, 2_000, 6, 15, 6 * GIB),
        (128 * GIB, 18, 1, 6, 15, 6 * GIB),
        (32 * GIB, 10, 2_000, 6, 3, 6 * GIB),
        (16 * GIB, 8, 2_000, 6, 1, 6 * GIB),
        (128 * GIB, 18, 2_001, 8, 11, 90 * GIB // 11),
        (128 * GIB, 18, 5_000, 8, 11, 90 * GIB // 11),
        (32 * GIB, 10, 0, 8, 2, 9 * GIB),
        # The 32 GiB, 6-core design target and Anthony's Mac at large batches.
        (32 * GIB, 6, None, 8, 2, 9 * GIB),
        (32 * GIB, 10, None, 8, 2, 9 * GIB),
        # The memory term reaches 2 from about 29.3 GiB: a Linux host's 31.3
        # GiB and a container given 32 * 10**9 bytes (29.8 GiB) get 2, and
        # 29 GiB gets 1.
        (
            int(31.3 * GIB),
            10,
            None,
            8,
            2,
            (3 * int(31.3 * GIB) // 4 - 6 * GIB) // 2,
        ),
        (32 * 10**9, 10, None, 8, 2, (3 * 32 * 10**9 // 4 - 6 * GIB) // 2),
        (29 * GIB, 10, None, 8, 1, 3 * 29 * GIB // 4 - 6 * GIB),
        # The cores term: usable cores less one, at least one.
        (128 * GIB, 3, None, 8, 2, 90 * GIB // 2),
        (32 * GIB, 1, None, 8, 1, 18 * GIB),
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

    assert build_mac({}).workers == 11
    amount = build_mac({"MICROCOSM_MEMORY_BUDGET": "24GiB"})
    # 24 GiB less this process's 6 GiB leaves 18 GiB: two 8 GiB workers.
    assert (amount.workers, amount.budget_bytes, amount.memory_cap_bytes) == (
        2,
        24 * GIB,
        9 * GIB,
    )
    assert amount.budget.memory_budget.text == "24GiB"
    share = build_mac({"MICROCOSM_MEMORY_BUDGET": "0.5"})
    # 64 GiB less 6 GiB: seven workers.
    assert (share.workers, share.budget_bytes) == (7, 64 * GIB)
    assert "50% of memory" in share.describe()
    capped = build_mac({"MICROCOSM_MAX_CORES": "4"})
    assert capped.workers == 3
    assert (capped.usable_cores, capped.budget.max_cores) == (18, 4)
    assert build_mac({"MICROCOSM_MAX_CORES": "64"}).workers == 11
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
    # 96 GiB less 6 GiB leaves room for 18 workers of 5 GiB; 17 cores.
    assert plan.workers == 17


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
    # One pool worker, a process of its own with the cap and replacement.
    assert (one.serial, one.workers, one.memory_cap_bytes) == (False, 1, 18 * GIB)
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
        "workers": 3,
        "maximum_batch_size": 2_000,
        "parent_peak_bytes": 6 * GIB,
        "worker_peak_bytes": 6 * GIB,
        "planned_peak_bytes": 24 * GIB,
        "memory_cap_bytes": 6 * GIB,
        "max_units_per_worker": 2,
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
        "Post-export scoring: up to 3 pool workers",
        PLANNER,
        "24.00 GiB",
        "6.00 GiB for this process",
        "6.00 GiB per worker for batches of up to 2,000 households",
        "interim figures, tracker decision 1.4 · 6",
        "within the budget of 24.00 GiB",
        "capped at 6.00 GiB",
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
    # 24 GiB less this process's 6 GiB: three 6 GiB workers.
    assert (plan.workers, plan.budget_bytes) == (3, 24 * GIB)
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
    each planned stage, so a plan records the model's own figures or its
    reason they are unmeasured, and no stage is refused as not pooled. (The
    planner also plans a stage the model has no entry for.)"""
    model = load_stage_cost_model()
    assert POOLED_STAGES == {"post_export_scoring": POST_EXPORT_SCORING}
    settings = [stage.workers_setting for stage in POOLED_STAGES.values()]
    assert len(set(settings)) == len(settings)
    for stage in POOLED_STAGES.values():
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
