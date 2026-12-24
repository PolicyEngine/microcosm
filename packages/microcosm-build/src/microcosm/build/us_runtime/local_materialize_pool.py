"""Pooled materialize chunks of the US ACS local-area build (tracker task 2.5 · 1).

The local-area release tool (``tools/build_us_acs_local_release.py``) computes
its target matrix one household chunk at a time. It runs the nesting checks,
writes each chunk (:class:`LocalMaterializeChunk`), with every column the
staging H5 stores for its households, to a household batch file of its own
(:class:`~microcosm.build.us_runtime.household_batch_files.HouseholdBatchFiles`)
and decides the reviewed-null fills from every chunk's null counts, refusing
a failed fill before a failed nesting check (tracker task 3.1 · 8), then runs
the chunks in worker processes of the shared pool
(:mod:`microcosm.build.worker_pool`), or in its own process from the same
files:

- each worker reads only the files of the chunks it is given, fills each
  chunk's reviewed nulls, runs policyengine-us on it, checks the chunk's
  district rows against their state parents, and returns the chunk's
  nonzero matrix entries and check counts
  (:class:`LocalMaterializeChunkResult`);
- the tool adds the results in chunk order, as a serial run adds its chunks,
  so the target matrix is the serial run's, byte for byte;
- new chunks and worker starts wait while the machine's free memory, less
  what busy workers may still grow by to reach one worker's planned peak, is
  below that peak (tracker task 2.6 · 3), as in the build's other pools.

The chunk and result types live here, in an importable package, so a spawned
worker can unpickle them however the tool was loaded. Each worker loads the
tool itself when it starts, with the release tools' shared worker loader
(:func:`~microcosm.build.us_runtime.target_compilation_pool.start_release_tool_worker`,
tracker task 3.1 · 4a), which refuses a tool whose bytes differ from the
materialize process's.

The pooled-stage planner plans the chunks' pool when the chunks start
(``materialize_chunks`` in :data:`microcosm.build.pool_planner.LOCAL_AREA_STAGES`,
tracker task 3.1 · 2), from the machine, the operator's
``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``, the memory this process holds once
the chunk files are written and the staging H5 is closed, and the chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from microcosm.frame import Frame

__all__ = [
    "LocalMaterializeChunk",
    "LocalMaterializeChunkResult",
]

# ---------------------------------------------------------------------------
# A chunk and its result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalMaterializeChunk:
    """One household chunk, prepared for the engine.

    Attributes:
        chunk_index: The chunk's position, from 0.
        low: The position of its first household in the frame.
        household_ids: The frame's household ids of its positions, in
            order: the households the engine must return.
        frame: The chunk's households, with their persons and groups, every
            column the staging H5 stores for them and without the columns
            the engine computes. The worker fills its reviewed nulls before
            the engine runs (tracker task 3.1 · 8).
    """

    chunk_index: int
    low: int
    household_ids: np.ndarray
    frame: Frame


@dataclass(frozen=True)
class LocalMaterializeChunkResult:
    """What one chunk adds to the target matrix and to the checks.

    Attributes:
        chunk_index: The chunk's position, from 0.
        households: Households in the chunk.
        compiled_names: Names of the targets the engine compiled for the chunk,
            besides chunk 0's direct district-row checks.
        matrix_parts: The chunk's nonzero matrix entries as the target
            assembler holds them: its row, column and value arrays, in the
            order they were added (``SparseTargetAssembler.parts``).
        direct_check: Chunk 0's comparison of one directly computed district
            row of each concept with the row split from its state parent;
            ``None`` for other chunks.
        wall_seconds: Wall time of the chunk, reading its file included.
        worker_pid: The process that ran the chunk.
        footprint_bytes: That process's memory footprint when the chunk ended
            (:func:`microcosm.build.worker_pool.process_memory_bytes`), or
            ``None`` where it cannot be read.
    """

    chunk_index: int
    households: int
    compiled_names: frozenset[str]
    matrix_parts: tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]
    direct_check: dict[str, object] | None
    wall_seconds: float
    worker_pid: int
    footprint_bytes: int | None
