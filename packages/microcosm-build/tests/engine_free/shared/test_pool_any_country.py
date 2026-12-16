"""The shared worker pool, its planner and the resource plan serve any build.

A pipeline other than the US national build's plans a pooled stage of its
own with :func:`microcosm.build.pool_planner.plan_pooled_stage`, runs it in
:class:`microcosm.build.worker_pool.WorkerPool` and records its resource
plan, while the US runtime package cannot be imported. The QRF block of a
resource plan is passed in by the US build commands themselves
(``microcosm.build.us_runtime.worker_identity.qrf_worker_plan``), so a plan
made without it has none.
"""

from __future__ import annotations

import importlib.abc
import json
import multiprocessing
import sys
from pathlib import Path

import pytest

import microcosm.build
from microcosm.build import (
    host_resources,
    pool_planner,
    resource_plan,
    stage_cost_model,
    worker_pool,
)
from microcosm.build.pool_planner import MEASURED, PLANNER, PooledStage
from microcosm.build.stage_cost_model import (
    LARGE_BATCHES,
    SMALL_BATCHES,
    read_stage_cost_model_document,
)
from test_support.microcosm_build import worker_pool_units

GIB = 2**30
US_RUNTIME = "microcosm.build.us_runtime"

#: A pooled stage of a pipeline that is not the US national build's.
FIXTURE_STAGE = PooledStage(
    name="fixture_scoring",
    pipeline="fixture_pipeline",
    run_kind="fixture_run",
    description="the fixture pipeline's scoring",
    workers_setting="MICROCOSM_FIXTURE_POOL_WORKERS",
    max_units_per_worker=2,
    interim_parent_peak_bytes=1 * GIB,
    interim_worker_peak_bytes={SMALL_BATCHES: 1 * GIB, LARGE_BATCHES: 2 * GIB},
    interim_source="the fixture's own interim figures",
)
FIXTURE_MACHINE = {
    "kind": "local",
    "os": "Linux",
    "architecture": "x86_64",
    "cpu_model": "fixture CPU",
    "logical_cpus": 4,
    "memory_total_bytes": 32 * GIB,
}


def _peak(size: int) -> dict[str, object]:
    return {"bytes": size, "measure": "footprint", "source": "stage_end_figures"}


def _fixture_model() -> stage_cost_model.StageCostModel:
    """A cost model whose only entry is the fixture stage's, measured once at
    2,000-household batches: its parent at 2 GiB and one worker at 3 GiB."""
    return read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": [
                {
                    "pipeline": FIXTURE_STAGE.pipeline,
                    "run_kind": FIXTURE_STAGE.run_kind,
                    "stage": FIXTURE_STAGE.name,
                    "sample_fraction": 1.0,
                    "batch_band": SMALL_BATCHES,
                    "pooled": True,
                    "unmeasured": None,
                    "readings": [
                        {
                            "run_id": "fixture-run",
                            "run_started_at": "2026-12-01T10:00:00+00:00",
                            "stage_ended_at": "2026-12-01T11:00:00+00:00",
                            "commit": "c" * 40,
                            "machine": dict(FIXTURE_MACHINE),
                            "threads": None,
                            "batch_size": 2_000,
                            "tree_peak": _peak(9 * GIB),
                            "main_process_peak": _peak(2 * GIB),
                            "worker_peak": _peak(3 * GIB),
                            "cpu_seconds": {
                                "seconds": 100.0,
                                "source": "stage_end_figures",
                            },
                            "wall_seconds": 60.0,
                        }
                    ],
                }
            ],
        }
    )


class _RefuseUsRuntime(importlib.abc.MetaPathFinder):
    """Refuses every import of the US runtime package and its modules, and
    keeps the names it refused."""

    def __init__(self) -> None:
        self.refused: list[str] = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname == US_RUNTIME or fullname.startswith(f"{US_RUNTIME}."):
            self.refused.append(fullname)
            raise ModuleNotFoundError(
                f"{fullname} cannot be imported in this test", name=fullname
            )
        return None


@pytest.fixture
def us_runtime_refused(monkeypatch) -> _RefuseUsRuntime:
    """Unload the US runtime package and refuse its import for the test, so
    modules other tests loaded in this process cannot make it pass."""
    for name in [
        name
        for name in sys.modules
        if name == US_RUNTIME or name.startswith(f"{US_RUNTIME}.")
    ]:
        monkeypatch.delitem(sys.modules, name)
    # ``from microcosm.build import us_runtime`` reads the package's
    # attribute before it looks in sys.modules.
    monkeypatch.delattr(microcosm.build, "us_runtime", raising=False)
    refuser = _RefuseUsRuntime()
    monkeypatch.setattr(sys, "meta_path", [refuser, *sys.meta_path])
    return refuser


def test_another_pipeline_plans_runs_and_records_a_pooled_stage_without_us_code(
    us_runtime_refused, monkeypatch, tmp_path: Path
) -> None:
    with pytest.raises(ModuleNotFoundError):
        __import__(f"{US_RUNTIME}.worker_identity")
    us_runtime_refused.refused.clear()
    # The engine-free environment installs no country extra, and so no
    # psutil, which the pool's free-memory reading uses.
    monkeypatch.setattr(worker_pool, "_free_memory_bytes", lambda: 64 * GIB)
    budget = host_resources.resource_budget(
        {}, total_memory_bytes=32 * GIB, usable_cores=3
    )

    stage_plan = pool_planner.plan_pooled_stage(
        FIXTURE_STAGE,
        budget=budget,
        model=_fixture_model(),
        environment={},
        maximum_batch_size=2_000,
    )
    # Measured peaks planned 25% above them: the parent at 2.5 GiB and each
    # worker at 3.75 GiB, within a budget of 24 GiB (75% of 32 GiB).
    assert stage_plan.parent_peak.source == MEASURED
    assert stage_plan.parent_peak.bytes == 5 * GIB // 2
    assert stage_plan.worker_peak.bytes == 15 * GIB // 4
    assert (stage_plan.workers, stage_plan.chosen_by) == (2, PLANNER)
    settings = stage_plan.pool_settings()
    assert settings is not None

    units = [(value, US_RUNTIME) for value in range(5)]
    with worker_pool.WorkerPool(
        settings, unit_function=worker_pool_units.modules_loaded_under
    ) as pool:
        results = list(pool.map(units))
        report = pool.report()
    assert multiprocessing.active_children() == []
    # In unit order, and no worker loaded US code to run them.
    assert results == [(value, []) for value in range(5)]
    assert report.units_completed == 5
    assert 1 <= report.max_live_workers <= 2

    try:
        plan = resource_plan.resource_plan(
            budget,
            environment={},
            batch_size=resource_plan.BatchSize("--fixture-batch-size", 2_000),
        )
    except ImportError as error:
        pytest.fail(f"the resource plan imported US code: {error}")
    plans_file = tmp_path / "resource_plans.json"
    resource_plan.record_invocation_plan(
        plans_file, plan, stages=[FIXTURE_STAGE.name], telemetry_run_id="fixture"
    )
    [entry] = json.loads(plans_file.read_text())["invocations"]
    assert entry["stages"] == [FIXTURE_STAGE.name]
    assert entry["plan"] == plan
    assert "qrf" not in plan
    assert plan["batch_size"] == {"option": "--fixture-batch-size", "value": 2_000}
    assert plan["cores"] == 3
    assert us_runtime_refused.refused == []
