"""The per-stage cost model the US build plans from (tracker task 2.6 · 1).

Interface only; the model is not built yet.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

RUNS_KEPT: Final = 3
SMALL_BATCH_HOUSEHOLDS: Final = int("2000")
SMALL_BATCHES: Final = "up_to_2000"
LARGE_BATCHES: Final = "over_2000"


class StageCostModelError(ValueError):
    """A model document that is not one."""


def batch_band(maximum_batch_size: int | None) -> str | None:
    return None


@dataclass(frozen=True)
class StageKey:
    pipeline: str
    run_kind: str
    stage: str
    sample_fraction: float
    batch_band: str | None

    def sort_key(self) -> tuple[object, ...]:
        return ()


@dataclass(frozen=True)
class StageCost:
    key: StageKey
    pooled: bool
    readings: tuple[object, ...]
    unmeasured: str | None

    @property
    def measured(self) -> bool:
        return False

    def figure(self, name: str) -> object | None:
        return None


@dataclass(frozen=True)
class StageCostModel:
    entries: tuple[StageCost, ...]
    runs_kept: int

    def find(self, pipeline: str, stage: str, **key: object) -> StageCost | None:
        return None


@dataclass(frozen=True)
class KeyedReading:
    key: StageKey
    pooled: bool
    reading: object


def read_stage_cost_model_document(document: object) -> StageCostModel:
    return StageCostModel(entries=(), runs_kept=RUNS_KEPT)


def load_stage_cost_model(path: Path | str | None = None) -> StageCostModel:
    return StageCostModel(entries=(), runs_kept=RUNS_KEPT)


def model_document(model: StageCostModel) -> dict[str, object]:
    return {}


def write_stage_cost_model(model: StageCostModel, path: Path | str) -> None:
    Path(path).write_text("", encoding="utf-8")


def merge_readings(
    model: StageCostModel, readings: Iterable[KeyedReading]
) -> tuple[StageCostModel, list[object]]:
    return model, []
