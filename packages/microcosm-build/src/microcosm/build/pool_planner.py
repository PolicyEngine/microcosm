"""How many workers each pooled stage of the US build runs, and each
worker's memory cap (tracker task 2.6 · 2).

Interface only; the planner is not built yet.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

MARGIN: Final = Fraction(0)
AUTO: Final = "auto"
SERIAL: Final = "serial"
PLANNER: Final = "planner"
MEASURED: Final = "measured"
INTERIM: Final = "interim"

_BATCH_BANDS: Final = ()
_MEMORY_BUDGET_OPTION: Final = ""
_MEMORY_BUDGET_VARIABLE: Final = ""
_MAX_CORES_OPTION: Final = ""


class PoolPlanError(ValueError):
    """A plan that cannot be made."""


@dataclass(frozen=True)
class PooledStage:
    name: str
    pipeline: str
    run_kind: str
    description: str
    workers_setting: str
    max_units_per_worker: int | None
    interim_parent_peak_bytes: int
    interim_worker_peak_bytes: Mapping[str, int]
    interim_source: str


POST_EXPORT_SCORING: Final = PooledStage(
    name="post_export_scoring",
    pipeline="us_fiscal_refresh",
    run_kind="certification",
    description="post-export scoring",
    workers_setting="MICROCOSM_POST_EXPORT_WORKERS",
    max_units_per_worker=None,
    interim_parent_peak_bytes=0,
    interim_worker_peak_bytes={},
    interim_source="",
)

POOLED_STAGES: Final[Mapping[str, PooledStage]] = {}


@dataclass(frozen=True)
class PlannedPeak:
    bytes: int
    source: str
    measured_bytes: int | None = None
    run_id: str | None = None
    measure: str | None = None
    sample_fraction: float | None = None
    reason: str | None = None

    def record(self) -> dict[str, object]:
        return {}


@dataclass(frozen=True)
class PooledStagePlan:
    stage: PooledStage
    serial: bool
    workers: int | None
    chosen_by: str
    budget: Any
    maximum_batch_size: int | None
    sample_fraction: float
    parent_peak: PlannedPeak
    worker_peak: PlannedPeak
    memory_cap_bytes: int | None
    max_units_per_worker: int | None

    @property
    def total_memory_bytes(self) -> int:
        return 0

    @property
    def usable_cores(self) -> int:
        return 0

    @property
    def budget_bytes(self) -> int:
        return 0

    @property
    def planned_peak_bytes(self) -> int | None:
        return None

    def pool_settings(self) -> Any:
        return None

    def record(self) -> dict[str, object]:
        return {}

    def describe(self) -> str:
        return ""


def requested_workers(stage: PooledStage, value: str) -> int | str | None:
    return None


def plan_pooled_stage(
    stage: PooledStage,
    *,
    budget: Any,
    model: Any,
    environment: Mapping[str, str] = os.environ,
    maximum_batch_size: int | None = None,
    sample_fraction: float = 1.0,
) -> PooledStagePlan:
    return PooledStagePlan(
        stage=stage,
        serial=False,
        workers=None,
        chosen_by="",
        budget=budget,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=sample_fraction,
        parent_peak=PlannedPeak(bytes=0, source=""),
        worker_peak=PlannedPeak(bytes=0, source=""),
        memory_cap_bytes=None,
        max_units_per_worker=None,
    )


def plan_pooled_stages(
    stages: Iterable[PooledStage],
    *,
    budget: Any,
    model: Any,
    environment: Mapping[str, str] = os.environ,
    maximum_batch_size: int | None = None,
    sample_fraction: float = 1.0,
) -> dict[str, PooledStagePlan]:
    return {
        stage.name: plan_pooled_stage(
            stage,
            budget=budget,
            model=model,
            environment=environment,
            maximum_batch_size=maximum_batch_size,
            sample_fraction=sample_fraction,
        )
        for stage in stages
    }


def plan_pooled_stages_from_environment(
    stages: Iterable[PooledStage],
    environment: Mapping[str, str] = os.environ,
    *,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    maximum_batch_size: int | None = None,
    sample_fraction: float = 1.0,
    model: Any = None,
) -> dict[str, PooledStagePlan]:
    return plan_pooled_stages(
        stages,
        budget=None,
        model=model,
        environment=environment,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=sample_fraction,
    )
