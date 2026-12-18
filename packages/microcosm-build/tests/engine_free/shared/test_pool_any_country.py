"""The shared worker pool, its planner and the resource plan serve any build.

A pipeline other than the US national build's plans a pooled stage of its
own with :func:`microcosm.build.pool_planner.plan_pooled_stage`, runs it in
:class:`microcosm.build.worker_pool.WorkerPool` and records its resource
plan, while the US runtime package cannot be imported. The plan's QRF block
comes from :mod:`microcosm.build.qrf_thread_controls`, which imports only the
standard library.
"""

from __future__ import annotations

import importlib
import importlib.abc
import json
import multiprocessing
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_support.microcosm_build import worker_pool_units

GIB = 2**30
US_RUNTIME = "microcosm.build.us_runtime"
#: The shared modules the test imports afresh while the US runtime package
#: cannot be imported, so an import of US code at the top of any of them
#: fails the test too, whatever other tests loaded before.
SHARED_MODULES = (
    "host_resources",
    "stage_cost_model",
    "pool_planner",
    "worker_pool",
    "qrf_thread_controls",
    "resource_plan",
)
TEST_SECONDS_LIMIT = 120
FIXTURE_MACHINE = {
    "kind": "local",
    "os": "Linux",
    "architecture": "x86_64",
    "cpu_model": "fixture CPU",
    "logical_cpus": 4,
    "memory_total_bytes": 32 * GIB,
}


@pytest.fixture(autouse=True)
def no_worker_left_behind():
    """Stop a hung test, and kill any worker a test leaves running, as the
    worker pool's own tests do."""

    def expire(signum, frame):
        raise TimeoutError(f"the test ran past {TEST_SECONDS_LIMIT} seconds")

    previous_handler = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, TEST_SECONDS_LIMIT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        leftover = multiprocessing.active_children()
        for process in leftover:
            process.kill()
            process.join(5)
    assert leftover == []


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


def _drop_module_for_the_test(monkeypatch, full_name: str) -> None:
    """Take ``full_name`` out of ``sys.modules``, and its attribute out of
    its package, until the test ends."""
    monkeypatch.delitem(sys.modules, full_name, raising=False)
    package_name, _, attribute = full_name.rpartition(".")
    package = sys.modules.get(package_name)
    if package is not None:
        # ``from package import module`` reads the attribute before
        # sys.modules; monkeypatch puts it back after the test.
        monkeypatch.delattr(package, attribute, raising=False)


@pytest.fixture
def without_us_code(monkeypatch) -> SimpleNamespace:
    """Unload the US runtime package and refuse its import for the test, then
    import the shared modules afresh: modules other tests loaded in this
    process cannot make the test pass. Gives the refusing finder and the
    fresh modules."""
    for name in [
        name
        for name in sys.modules
        if name == US_RUNTIME or name.startswith(f"{US_RUNTIME}.")
    ]:
        _drop_module_for_the_test(monkeypatch, name)
    _drop_module_for_the_test(monkeypatch, US_RUNTIME)
    for short_name in SHARED_MODULES:
        _drop_module_for_the_test(monkeypatch, f"microcosm.build.{short_name}")
    refuser = _RefuseUsRuntime()
    monkeypatch.setattr(sys, "meta_path", [refuser, *sys.meta_path])
    try:
        fresh = {
            short_name: importlib.import_module(f"microcosm.build.{short_name}")
            for short_name in SHARED_MODULES
        }
    except ImportError as error:
        fresh = {}
        refuser.refused.append(f"while importing the shared modules: {error}")
    return SimpleNamespace(refuser=refuser, **fresh)


def _peak(size: int) -> dict[str, object]:
    return {"bytes": size, "measure": "footprint", "source": "stage_end_figures"}


def _fixture_stage(pool_planner, stage_cost_model):
    """A pooled stage of a pipeline that is not the US national build's."""
    return pool_planner.PooledStage(
        name="fixture_scoring",
        pipeline="fixture_pipeline",
        run_kind="fixture_run",
        description="the fixture pipeline's scoring",
        workers_setting="MICROCOSM_FIXTURE_POOL_WORKERS",
        max_units_per_worker=2,
        interim_parent_peak_bytes=1 * GIB,
        interim_worker_peak_bytes={
            stage_cost_model.SMALL_BATCHES: 1 * GIB,
            stage_cost_model.LARGE_BATCHES: 2 * GIB,
        },
        interim_source="the fixture's own interim figures",
    )


def _fixture_model(stage, stage_cost_model):
    """A cost model whose only entry is ``stage``'s, measured once at
    2,000-household batches: its parent at 2 GiB and one worker at 3 GiB."""
    return stage_cost_model.read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": [
                {
                    "pipeline": stage.pipeline,
                    "run_kind": stage.run_kind,
                    "stage": stage.name,
                    "sample_fraction": 1.0,
                    "survey_years": None,
                    "household_copies": None,
                    "batch_band": stage_cost_model.SMALL_BATCHES,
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
                            "one_worker_peak": _peak(5 * GIB),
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


def test_another_pipeline_plans_runs_and_records_a_pooled_stage_without_us_code(
    without_us_code, monkeypatch, tmp_path: Path
) -> None:
    modules = without_us_code
    assert modules.refuser.refused == [], "a shared module imports US code"
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"{US_RUNTIME}.worker_identity")
    with pytest.raises(ImportError):
        from microcosm.build import us_runtime  # noqa: F401
    modules.refuser.refused.clear()
    # The engine-free environment installs no country extra, and so no
    # psutil, which the pool's free-memory reading uses.
    monkeypatch.setattr(modules.worker_pool, "_free_memory_bytes", lambda: 64 * GIB)
    budget = modules.host_resources.resource_budget(
        {}, total_memory_bytes=32 * GIB, usable_cores=3
    )
    stage = _fixture_stage(modules.pool_planner, modules.stage_cost_model)

    stage_plan = modules.pool_planner.plan_pooled_stage(
        stage,
        budget=budget,
        model=_fixture_model(stage, modules.stage_cost_model),
        environment={},
        maximum_batch_size=2_000,
    )
    # Measured peaks planned 25% above them: the parent at 2.5 GiB and each
    # worker at 3.75 GiB, within a budget of 24 GiB (75% of 32 GiB).
    assert stage_plan.parent_peak.source == modules.pool_planner.MEASURED
    assert stage_plan.parent_peak.bytes == 5 * GIB // 2
    assert stage_plan.worker_peak.bytes == 15 * GIB // 4
    assert (stage_plan.workers, stage_plan.chosen_by) == (
        2,
        modules.pool_planner.PLANNER,
    )
    settings = stage_plan.pool_settings()
    assert isinstance(settings, modules.worker_pool.WorkerPoolSettings)

    # Explicit QRF settings, so the plan's QRF block is the same on every
    # machine and its reading imports nothing to find a default.
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "2")
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "3")

    units = [(value, US_RUNTIME) for value in range(5)]
    with modules.worker_pool.WorkerPool(
        settings, unit_function=worker_pool_units.modules_loaded_under
    ) as pool:
        results = list(pool.map(units))
        report = pool.report()
    # In unit order, and no worker loaded US code to run them.
    assert results == [(value, []) for value in range(5)]
    assert report.units_completed == 5
    assert 1 <= report.max_live_workers <= 2

    try:
        plan = modules.resource_plan.resource_plan(
            budget,
            environment={},
            batch_size=modules.resource_plan.BatchSize("--fixture-batch-size", 2_000),
        )
    except ImportError as error:
        pytest.fail(f"the resource plan imported US code: {error}")
    plans_file = tmp_path / "resource_plans.json"
    modules.resource_plan.record_invocation_plan(
        plans_file, plan, stages=[stage.name], telemetry_run_id="fixture"
    )
    [entry] = json.loads(plans_file.read_text())["invocations"]
    assert entry["stages"] == [stage.name]
    assert entry["plan"] == plan
    assert plan["qrf"] == {
        "POPULACE_FIT_N_JOBS": {"configured": "2", "resolved": 2},
        "POPULACE_FIT_PREDICT_WORKERS": {
            "configured": "3",
            "resolved": 3,
            "resolution": "environment_override",
        },
    }
    assert plan["batch_size"] == {"option": "--fixture-batch-size", "value": 2_000}
    assert plan["cores"] == 3
    assert modules.refuser.refused == []
