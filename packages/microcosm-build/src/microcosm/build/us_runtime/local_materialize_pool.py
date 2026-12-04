"""Pooled materialize chunks of the US ACS local-area build (tracker task 2.5 · 1).

Placeholders under the final names, so the tests that describe the change fail
on their assertions: every plan is serial, chunk files are not written, and the
worker's entry points do nothing.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from microcosm.build.worker_pool import WorkerPoolSettings

__all__ = [
    "CHUNK_FILE_PREFIX",
    "LOCAL_MATERIALIZE_WORKERS_VARIABLE",
    "LocalMaterializeChunk",
    "LocalMaterializeChunkResult",
    "LocalMaterializeWorkerPlan",
    "LocalMaterializeWorkersError",
    "MaterializeChunkFileError",
    "MaterializeChunkFiles",
    "local_release_tool",
    "materialize_local_chunk",
    "plan_local_materialize_workers",
    "start_local_materialize_worker",
]

LOCAL_MATERIALIZE_WORKERS_VARIABLE = "MICROCOSM_LOCAL_MATERIALIZE_WORKERS"
CHUNK_FILE_PREFIX = "chunk-"


class LocalMaterializeWorkersError(ValueError):
    """Placeholder."""


@dataclass(frozen=True)
class LocalMaterializeWorkerPlan:
    """Placeholder: always serial."""

    serial: bool
    workers: int | None
    chosen_by: str
    budget: Any
    memory_cap_bytes: int | None
    max_units_per_worker: int | None
    batch_size: int | None
    worker_peak_bytes: int

    @property
    def planned_peak_bytes(self) -> int | None:
        return None

    def pool_settings(self, *, chunks: int) -> WorkerPoolSettings:
        return WorkerPoolSettings(workers=1)

    def record(self) -> dict[str, object]:
        return {"mode": "serial"}

    def describe(self) -> str:
        return ""


def plan_local_materialize_workers(
    environment: Mapping[str, str] = os.environ,
    *,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    batch_size: int | None = None,
) -> LocalMaterializeWorkerPlan:
    """Placeholder: always serial."""
    return LocalMaterializeWorkerPlan(
        serial=True,
        workers=None,
        chosen_by="placeholder",
        budget=None,
        memory_cap_bytes=None,
        max_units_per_worker=None,
        batch_size=batch_size,
        worker_peak_bytes=0,
    )


@dataclass(frozen=True)
class LocalMaterializeChunk:
    """One household chunk, prepared for the engine."""

    chunk_index: int
    low: int
    household_ids: Any
    frame: Any


@dataclass(frozen=True)
class LocalMaterializeChunkResult:
    """Placeholder."""

    chunk_index: int


class MaterializeChunkFileError(RuntimeError):
    """Placeholder."""


class MaterializeChunkFiles(Sequence):
    """Placeholder: writes nothing."""

    def __init__(self, files: Sequence[tuple[str, str]]) -> None:
        self._files = tuple(files)

    @classmethod
    def write(
        cls, directory: Path, chunks: Iterable[LocalMaterializeChunk]
    ) -> MaterializeChunkFiles:
        return cls(())

    @property
    def files(self) -> tuple[tuple[str, str], ...]:
        return self._files

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, position: int) -> LocalMaterializeChunk:
        raise IndexError(position)

    def remove(self) -> None:
        return None


def local_release_tool(module_name: str, path: str | Path, *, sha256: str | None):
    """Placeholder."""
    return None


def start_local_materialize_worker(
    module_name: str, path: str, sha256: str | None, *arguments: Any
):
    """Placeholder."""
    return None


def materialize_local_chunk(worker, chunk_index: int):
    """Placeholder."""
    return None
