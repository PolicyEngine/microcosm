"""The QRF block of a US build command's resource plan (tracker task 1.8 · 4).

The shared resource plan names no country: each US build command passes it
the QRF's fit jobs and prediction workers, as the primary-QRF worker would
start with them (``worker_identity.qrf_worker_plan``). Each command's own
tests check that its plan has this block.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from microcosm.build import (
    host_resources,
    pool_planner,
    resource_plan,
    stage_cost_model,
)
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from microcosm.build.us_runtime import worker_identity

GIB = 2**30
THREAD_NAMES = (
    "MICROCOSM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
    "NUMEXPR_MAX_THREADS",
)
QRF_VARIABLES = ("POPULACE_FIT_N_JOBS", "POPULACE_FIT_PREDICT_WORKERS")


@pytest.fixture(autouse=True)
def _no_qrf_settings(monkeypatch) -> None:
    for name in QRF_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def _budget() -> host_resources.ResourceBudget:
    return host_resources.resource_budget(
        {}, total_memory_bytes=32 * GIB, usable_cores=6
    )


def test_the_qrf_block_records_the_workers_the_qrf_would_start_with(
    monkeypatch,
) -> None:
    # joblib.cpu_count() is at most LOKY_MAX_CPU_COUNT, so one on any machine.
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    block = worker_identity.qrf_worker_plan()
    # The QRF sizes its workers from joblib.cpu_count(), which
    # LOKY_MAX_CPU_COUNT limits.
    assert block == {
        "POPULACE_FIT_N_JOBS": {"configured": None, "resolved": -1},
        "POPULACE_FIT_PREDICT_WORKERS": {
            "configured": None,
            "resolved": 1,
            "resolution": "joblib_cpu_count_fallback",
        },
    }
    assert block == worker_identity.audit_thread_controls()
    plan = resource_plan.resource_plan(_budget(), environment={}, qrf=block)
    assert plan["qrf"] == block


def test_the_qrf_block_records_an_override_and_a_setting_the_qrf_refuses(
    monkeypatch,
) -> None:
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "3")
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "2")
    assert worker_identity.qrf_worker_plan() == {
        "POPULACE_FIT_N_JOBS": {"configured": "2", "resolved": 2},
        "POPULACE_FIT_PREDICT_WORKERS": {
            "configured": "3",
            "resolved": 3,
            "resolution": "environment_override",
        },
    }
    # The plan never stops a build: the QRF refuses the setting when it runs.
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "zero")
    with pytest.raises(ValueError, match="POPULACE_FIT_N_JOBS") as refusal:
        worker_identity.audit_thread_controls()
    refused = worker_identity.qrf_worker_plan()
    assert refused == {"error": str(refusal.value)}
    plan = resource_plan.resource_plan(_budget(), environment={}, qrf=refused)
    assert plan["qrf"] == refused


def _unmeasured_model():
    """A cost model in which no run has measured post-export scoring, with a
    600-character reason for each batch band."""
    return read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": [
                {
                    "pipeline": "us_fiscal_refresh",
                    "run_kind": "certification",
                    "stage": "post_export_scoring",
                    "sample_fraction": 1.0,
                    "batch_band": band,
                    "pooled": True,
                    "unmeasured": "x" * 600,
                    "readings": [],
                }
                for band in stage_cost_model.BATCH_BANDS
            ],
        }
    )


def test_a_full_plan_fits_in_the_first_telemetry_event(monkeypatch) -> None:
    """The emitter keeps a first event's details within 8,192 bytes and drops
    nested objects first, so the plan a US command sends, with its QRF block
    and the pooled-stage planner's own record of post-export scoring, stays
    within half of that. Each interim figure carries the model's reason it is
    unmeasured; the packaged model's are about 400 characters, and this
    model's are 600, so the bound holds whatever the packaged model holds."""
    for name in THREAD_NAMES:
        monkeypatch.setenv(name, "128")
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "128")
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "128")
    budget = host_resources.resource_budget(
        {"MICROCOSM_MEMORY_BUDGET": "1536.125GiB", "MICROCOSM_MAX_CORES": "128"},
        total_memory_bytes=2048 * GIB,
        usable_cores=256,
    )
    for setting in ("128", ""):
        workers = pool_planner.plan_pooled_stage(
            pool_planner.POST_EXPORT_SCORING,
            budget=budget,
            model=_unmeasured_model(),
            environment={"MICROCOSM_POST_EXPORT_WORKERS": setting},
            maximum_batch_size=2_000_000,
        )
        plan = resource_plan.resource_plan(
            budget,
            options=SimpleNamespace(memory_budget="1536.125GiB", max_cores="128"),
            batch_size=resource_plan.BatchSize(
                "--maximum-microsim-batch-size", 2_000_000
            ),
            post_export_workers=workers.record(),
            qrf=worker_identity.qrf_worker_plan(),
        )
        assert plan["qrf"]["POPULACE_FIT_N_JOBS"]["resolved"] == 128
        assert len(json.dumps(plan, separators=(",", ":"))) <= 4_096
