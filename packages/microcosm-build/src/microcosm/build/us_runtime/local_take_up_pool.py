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

:func:`plan_local_take_up_workers` chooses each run's workers and their
limits from materialize's own plan (``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``,
:mod:`microcosm.build.us_runtime.local_materialize_pool`), the memory this
process holds once the run's view is prepared, before its batch files are
written, and one worker's planned peak for engine runs of ``--hh-chunk``
households (Anthony, 7 December 2026).
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from microcosm.build.pool_planner import POST_EXPORT_SCORING
from microcosm.build.stage_cost_model import batch_band
from microcosm.build.us_runtime.local_materialize_pool import (
    LOCAL_MATERIALIZE_WORKERS_VARIABLE,
    local_release_tool,
)
from microcosm.build.worker_pool import WorkerPoolSettings, process_memory_bytes

if TYPE_CHECKING:
    import numpy as np
    from pandas.api.extensions import ExtensionArray

    from microcosm.build.us_runtime.local_materialize_pool import (
        LocalMaterializeWorkerPlan,
    )

__all__ = [
    "FootprintPeakSampler",
    "LARGE_BATCH_HOUSEHOLDS",
    "LARGE_BATCH_WORKER_PEAK_BYTES",
    "LocalTakeUpBatch",
    "LocalTakeUpBatchResult",
    "LocalTakeUpWorkerPlan",
    "local_take_up_batch_values",
    "plan_local_take_up_workers",
    "start_local_take_up_worker",
    "take_up_worker_peak_bytes",
]

_GIB = 2**30


# ---------------------------------------------------------------------------
# How many workers, and their limits
# ---------------------------------------------------------------------------

#: The largest engine run, in households, planned at post-export scoring's
#: interim figure for batches of more than 2,000 households (8 GiB,
#: :data:`microcosm.build.pool_planner.POST_EXPORT_SCORING`): the release
#: tool's default batch, at which post-export scoring measured a reform pass
#: at 5.93 GiB.
LARGE_BATCH_HOUSEHOLDS = 5_000

#: One worker's planned peak for an engine run of more than
#: :data:`LARGE_BATCH_HOUSEHOLDS` households (Anthony, 7 December 2026): twice
#: the figure for 5,000, a planning figure, since no run of the take-up step
#: has measured a worker at ``--hh-chunk``'s default of 40,000 households.
#: Each run records its workers' footprints, so a full-size run measures it.
LARGE_BATCH_WORKER_PEAK_BYTES = 16 * _GIB


def take_up_worker_peak_bytes(batch_size: int | None) -> int:
    """One worker's planned peak for engine runs of up to ``batch_size``
    households: 6 GiB up to 2,000, 8 GiB up to 5,000 (post-export scoring's
    interim figures for the cost model's two batch bands, which materialize's
    chunks also plan with), and 16 GiB for more, for one run of every
    household (``0``) and for a size not known (``None``)."""

    if batch_size is not None and 0 < int(batch_size) <= LARGE_BATCH_HOUSEHOLDS:
        return POST_EXPORT_SCORING.interim_worker_peak_bytes[batch_band(batch_size)]
    return LARGE_BATCH_WORKER_PEAK_BYTES


def _gib(count: int | float) -> str:
    return f"{count / _GIB:.2f} GiB"


@dataclass(frozen=True)
class LocalTakeUpWorkerPlan:
    """How one engine run of the take-up step runs on this machine.

    Attributes:
        serial: Run the batches in this process alone.
        workers: The most pool workers; ``None`` when serial. A run starts no
            more workers than it has batches.
        chosen_by: ``"formula"``, or ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS=<value>``.
        serial_reason: Why a serial plan is serial: ``"setting"`` for the
            operator's ``serial``, ``"no_room"`` when the memory budget has no
            room for one worker beside this process; ``None`` when pooled.
        memory_budget_bytes: The build's memory budget
            (:func:`microcosm.build.host_resources.resource_budget`).
        parent_footprint_bytes: This process's memory footprint when the plan
            was made (once the run's view is prepared, before its batch files
            are written), or ``None`` where it cannot be read.
        parent_planned_bytes: What the plan sets aside for this process: its
            footprint, or materialize's 6 GiB where the footprint cannot be
            read.
        memory_cap_bytes: Each worker's memory-footprint cap; ``None`` when
            serial.
        max_units_per_worker: Batches a worker runs before a fresh worker
            takes its place; ``None`` when serial.
        batch_size: The most households of one engine run (``--hh-chunk``).
        worker_peak_bytes: One worker's planned peak for that size
            (:func:`take_up_worker_peak_bytes`).
    """

    serial: bool
    workers: int | None
    chosen_by: str
    serial_reason: str | None
    memory_budget_bytes: int
    parent_footprint_bytes: int | None
    parent_planned_bytes: int
    memory_cap_bytes: int | None
    max_units_per_worker: int | None
    batch_size: int | None
    worker_peak_bytes: int

    @property
    def planned_peak_bytes(self) -> int | None:
        """This process's planned memory while the workers run, plus every
        worker's."""

        if self.workers is None:
            return None
        return self.parent_planned_bytes + self.workers * self.worker_peak_bytes

    def pool_settings(self, *, batches: int) -> WorkerPoolSettings:
        """The shared pool's settings for a run of ``batches`` batches.

        At most one worker per batch. Each worker is handed this process's
        policyengine-us lock-check record
        (:func:`~microcosm.build.us_runtime.take_up_contract.us_engine_abi_lock_check_environment`),
        so it does not check the lock file again when it imports the release
        tools. Workers inherit this process's environment, thread variables
        included, so each engine runs with the thread counts a serial run uses.
        New batches and worker starts wait while this machine's free memory,
        less what busy workers may still grow by to reach one worker's planned
        peak each, is below that peak (``planned_worker_peak_bytes``).

        Raises:
            ValueError: When the plan is serial or ``batches`` is below one.
        """

        if self.serial or self.workers is None:
            raise ValueError("A serial take-up plan starts no pool.")
        if isinstance(batches, bool) or not isinstance(batches, int) or batches < 1:
            raise ValueError(f"A pooled run needs at least one batch; got {batches!r}.")
        from microcosm.build.us_runtime.take_up_contract import (
            us_engine_abi_lock_check_environment,
        )

        environment = dict(us_engine_abi_lock_check_environment())
        return WorkerPoolSettings(
            workers=min(self.workers, batches),
            memory_cap_bytes=self.memory_cap_bytes,
            max_units_per_worker=self.max_units_per_worker,
            worker_environment=environment or None,
            # New batches and worker starts wait while free memory, less what
            # busy workers may still grow by, is below one worker's planned
            # peak (tracker task 2.6 · 3; Anthony, 11 December 2026).
            planned_worker_peak_bytes=self.worker_peak_bytes,
        )

    def record(self) -> dict[str, object]:
        """The plan's figures, as run metadata."""

        return {
            "mode": "serial" if self.serial else "pooled",
            "chosen_by": self.chosen_by,
            "serial_reason": self.serial_reason,
            "workers": self.workers,
            "batch_size": self.batch_size,
            "worker_peak_bytes": self.worker_peak_bytes,
            "memory_budget_bytes": self.memory_budget_bytes,
            "parent_footprint_bytes": self.parent_footprint_bytes,
            "parent_planned_bytes": self.parent_planned_bytes,
            "planned_peak_bytes": self.planned_peak_bytes,
            "memory_cap_bytes": self.memory_cap_bytes,
            "max_units_per_worker": self.max_units_per_worker,
        }

    def describe(self, work: str) -> str:
        """The line the take-up step prints before ``work`` runs."""

        if self.serial:
            why = (
                f"{LOCAL_MATERIALIZE_WORKERS_VARIABLE}=serial"
                if self.serial_reason == "setting"
                else (
                    "no room for one worker of "
                    f"{_gib(self.worker_peak_bytes)} beside this process's "
                    f"{_gib(self.parent_planned_bytes)} within the budget of "
                    f"{_gib(self.memory_budget_bytes)}"
                )
            )
            return f"{work}: batches run in this process alone ({why})."
        planned = self.planned_peak_bytes
        # The formula's plan is within the budget; an operator's count of
        # workers can plan above it, as materialize's plan says too.
        against = "above" if planned > self.memory_budget_bytes else "within"
        if self.batch_size is None:
            runs = "engine runs of a size not known"
        elif self.batch_size <= 0:
            # household_position_batches: one batch of every household.
            runs = "engine runs of every household"
        else:
            runs = f"engine runs of up to {self.batch_size:,} households"
        return (
            f"{work}: up to {self.workers} pool worker"
            f"{'' if self.workers == 1 else 's'} ({self.chosen_by}). Planned "
            f"peak {_gib(planned)} ({_gib(self.parent_planned_bytes)} for this "
            f"process, {_gib(self.worker_peak_bytes)} per worker for {runs}), "
            f"{against} the budget of {_gib(self.memory_budget_bytes)}. Each "
            f"worker is capped at {_gib(self.memory_cap_bytes)} and replaced "
            f"after {self.max_units_per_worker} batches. New batches and worker "
            "starts wait while this machine's free memory, less what busy "
            "workers may still grow by to reach "
            f"{_gib(self.worker_peak_bytes)} each, is below "
            f"{_gib(self.worker_peak_bytes)}."
        )


def plan_local_take_up_workers(
    materialize_plan: LocalMaterializeWorkerPlan,
    *,
    parent_footprint_bytes: int | None,
    batch_size: int | None,
) -> LocalTakeUpWorkerPlan:
    """Choose one take-up engine run's workers and limits.

    ``materialize_plan`` is the stage's plan for its chunks
    (:func:`~microcosm.build.us_runtime.local_materialize_pool.plan_local_materialize_workers`):
    its ``serial`` runs these batches in this process too, and a count the
    operator gave is used as it is. With the formula, W is one worker's
    planned peak for engine runs of ``batch_size`` households
    (:func:`take_up_worker_peak_bytes`) and P this process's footprint
    (materialize's 6 GiB where it cannot be read):

    - workers: ``min(cores - 1, floor((budget - P) / W))``, at least one;
    - no room for one worker (``budget - P < W``): the batches run in this
      process, as a serial run does;
    - each worker is capped at ``max(W, (budget - P) / workers)`` of memory
      footprint and replaced after two batches;
    - new batches and worker starts wait while this machine's free memory,
      less what busy workers may still grow by to reach W each, is below W
      (the pool's ``planned_worker_peak_bytes``, tracker task 2.6 · 3).
    """

    budget = materialize_plan.budget
    memory_budget = int(budget.memory_budget_bytes)
    per_worker = take_up_worker_peak_bytes(batch_size)
    parent_planned = (
        POST_EXPORT_SCORING.interim_parent_peak_bytes
        if parent_footprint_bytes is None
        else int(parent_footprint_bytes)
    )
    room = memory_budget - parent_planned

    def serial(reason: str) -> LocalTakeUpWorkerPlan:
        return LocalTakeUpWorkerPlan(
            serial=True,
            workers=None,
            chosen_by=materialize_plan.chosen_by,
            serial_reason=reason,
            memory_budget_bytes=memory_budget,
            parent_footprint_bytes=parent_footprint_bytes,
            parent_planned_bytes=parent_planned,
            memory_cap_bytes=None,
            max_units_per_worker=None,
            batch_size=batch_size,
            worker_peak_bytes=per_worker,
        )

    if materialize_plan.serial or materialize_plan.workers is None:
        return serial("setting")
    if materialize_plan.chosen_by == "formula":
        memory_term = room // per_worker
        if memory_term < 1:
            return serial("no_room")
        workers = min(max(1, budget.cores - 1), memory_term)
    else:
        workers = materialize_plan.workers
    return LocalTakeUpWorkerPlan(
        serial=False,
        workers=workers,
        chosen_by=materialize_plan.chosen_by,
        serial_reason=None,
        memory_budget_bytes=memory_budget,
        parent_footprint_bytes=parent_footprint_bytes,
        parent_planned_bytes=parent_planned,
        memory_cap_bytes=max(per_worker, room // workers),
        max_units_per_worker=POST_EXPORT_SCORING.max_units_per_worker,
        batch_size=batch_size,
        worker_peak_bytes=per_worker,
    )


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
