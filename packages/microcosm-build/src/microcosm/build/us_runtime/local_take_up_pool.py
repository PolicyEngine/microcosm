"""Pooled take-up engine runs of the US ACS local-area build
(tracker task 2.5 · 2).

Before materialize's chunks, the local-area release tool
(``tools/build_us_acs_local_release.py``) assigns SSI and Medicaid take-up to
the ACS persons (:mod:`microcosm.build.us_runtime.acs_local_ssi_medicaid_take_up`).
That step runs policyengine-us four times, one run after another: December
``uncapped_ssi`` and ``is_medicaid_eligible`` over the donor households, then
the same two variables over the ACS households, the second with the SSI
take-up the step has just assigned. Each run computes its households in
batches of up to ``--hh-chunk`` households. The SNAP take-up step
(:mod:`microcosm.build.us_runtime.acs_local_snap_take_up`, microcosm#1712
part B) runs the same way twice, over the donor and then the ACS households:
each SPM unit's share of the year's months with a positive
``snap_if_takes_up``, a value per SPM unit rather than per person.

With pooled runs the tool prepares each view as a serial run does (the input
projection and the reviewed-null fill), writes each household batch of the
view to a file of its own
(:class:`~microcosm.build.us_runtime.local_materialize_pool.MaterializeChunkFiles`),
once per view, and runs each batch in a worker process of the shared pool
(:mod:`microcosm.build.worker_pool`):

- each worker reads only the files of the batches it is given, sets the
  batch's SSI take-up cells the job carries, runs the national release tool's
  per-batch function (``_december_ssi_batch``,
  ``_medicaid_eligibility_batch`` or ``_snap_eligibility_batch``) and
  returns the batch's person IDs (SPM unit IDs for SNAP) and values as that
  function returns them (:class:`LocalTakeUpBatchResult`);
- the tool places each batch's values by person, or by SPM unit, as the
  serial batch loop does, so the assignment is the serial run's, byte for
  byte;
- a batch the engine refuses with ``ValueError`` comes back as the batch's
  result (``refusal``), and the tool raises it, so the step ends with the
  serial step's message and the pool does not retry the batch;
- each worker reads its own footprint while a batch runs
  (:class:`FootprintPeakSampler`), so each run records each worker's peak;
- new batches and worker starts wait while the machine's free memory, less
  what busy workers may still grow by to reach one worker's planned peak, is
  below that peak (tracker task 2.6 · 3), as in materialize's pool and the
  build's other pools.

The pooled-stage planner plans each run's pool when the run starts
(``december_ssi_amounts``, ``medicaid_eligibility`` and, for the SNAP runs,
``snap_eligibility`` in
:data:`microcosm.build.pool_planner.LOCAL_AREA_STAGES`, tracker task 3.1 · 2),
from ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``, which materialize's chunks
share, the memory this process holds once the run's view is prepared, before
its batch files are written, and the run's household batches.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from microcosm.build.us_runtime.local_materialize_pool import local_release_tool
from microcosm.build.worker_pool import process_memory_bytes

if TYPE_CHECKING:
    import numpy as np
    from pandas.api.extensions import ExtensionArray

__all__ = [
    "FootprintPeakSampler",
    "LocalTakeUpBatch",
    "LocalTakeUpBatchResult",
    "local_take_up_batch_values",
    "start_local_take_up_worker",
]


# ---------------------------------------------------------------------------
# A batch's job and its result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalTakeUpBatch:
    """One pool job: one household batch of one engine run.

    Attributes:
        batch_index: The batch's position in the run, from 0; its file is the
            run's file at that position.
        batches: The run's number of batches.
        ssi_take_up: The SSI take-up cells of the batch's persons, in the
            batch's person order, as the view holds them when the run starts,
            for a run that reads a batch file written for an earlier run on
            the same view; ``None`` when the file was written for this run.
    """

    batch_index: int
    batches: int
    ssi_take_up: ExtensionArray | None = None


@dataclass(frozen=True)
class LocalTakeUpBatchResult:
    """What one batch gives back.

    Attributes:
        batch_index: The batch's position in the run, from 0.
        ids: The ids of the rows ``values`` are for, in their order: the
            batch's person ids, or its SPM unit ids for a run whose variable
            is by SPM unit (the SNAP month share, microcosm#1712 part B).
        values: The variable for each of those rows; ``None`` for a refused
            batch.
        wall_seconds: Wall time of the batch, reading its file included.
        worker_pid: The process that ran the batch.
        footprint_bytes: That process's memory footprint when the batch ended
            (:func:`microcosm.build.worker_pool.process_memory_bytes`), or
            ``None`` where it cannot be read.
        peak_footprint_bytes: The largest footprint that process reached while
            the batch ran (:class:`FootprintPeakSampler`), or ``None`` where it
            cannot be read.
        refusal: The message of the ``ValueError`` the engine refused the
            batch with, or ``None``. The tool raises it as a ``ValueError``,
            so the step ends with the serial step's message.
    """

    batch_index: int
    ids: np.ndarray
    values: np.ndarray | None
    wall_seconds: float
    worker_pid: int
    footprint_bytes: int | None
    peak_footprint_bytes: int | None = None
    refusal: str | None = None


#: Seconds between readings of a worker's footprint while a batch runs: the
#: pool's own default for reading each worker's memory
#: (``WorkerPoolSettings.memory_poll_seconds``).
FOOTPRINT_READ_SECONDS = 0.5


class FootprintPeakSampler:
    """The largest memory footprint this process reaches while it is entered.

    It reads this process's footprint
    (:func:`microcosm.build.worker_pool.process_memory_bytes`, the reading the
    pool compares with each worker's memory cap) on entry, every
    ``interval_seconds`` from a background thread, and on exit. A rise that
    lasts less than one interval can fall between readings. ``peak_bytes`` is
    ``None`` where no reading succeeds.
    """

    def __init__(self, interval_seconds: float = FOOTPRINT_READ_SECONDS) -> None:
        self._interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_bytes: int | None = None

    def _read(self) -> None:
        reading = process_memory_bytes(os.getpid())
        if reading is not None and (
            self.peak_bytes is None or reading > self.peak_bytes
        ):
            self.peak_bytes = reading

    def _read_until_stopped(self) -> None:
        while not self._stop.wait(self._interval_seconds):
            self._read()

    def __enter__(self) -> FootprintPeakSampler:
        self._read()
        self._thread = threading.Thread(
            target=self._read_until_stopped,
            name="take-up-footprint-reader",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        # The thread has stopped, so only this reading changes the peak now.
        self._read()


# ---------------------------------------------------------------------------
# The worker's entry points
# ---------------------------------------------------------------------------


def start_local_take_up_worker(
    module_name: str, path: str, sha256: str | None, *arguments: Any
):
    """The pool's initializer: the tool's take-up worker over one run's batch
    files (:func:`~microcosm.build.us_runtime.local_materialize_pool.local_release_tool`
    loads the tool and refuses bytes other than the parent's)."""

    return local_release_tool(module_name, path, sha256=sha256)._TakeUpEngineWorker(
        *arguments
    )


def local_take_up_batch_values(worker, job: LocalTakeUpBatch) -> LocalTakeUpBatchResult:
    """The pool's unit function: one batch's values."""

    return worker.values(job)
