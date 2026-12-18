"""How many workers the pooled take-up engine runs of the US ACS local-area
build start, and their limits (tracker task 2.5 · 2).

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
view to a household batch file of its own
(:class:`~microcosm.build.us_runtime.household_batch_files.HouseholdBatchFiles`),
once per view, and runs the batches in the national release tool's pooled
runner (``_run_input_batches_in_pool`` in
``tools/build_us_fiscal_refresh_release.py``), as the national input run of
the variable (December SSI amounts, Medicaid eligibility or SNAP
eligibility), in that run's workers (tracker task 3.1 · 4a):

- each worker reads only the files of the batches it is given, sets the
  batch's SSI take-up cells the unit carries (``InputRunUnit.columns``), runs
  the national release tool's per-batch function (``_december_ssi_batch``,
  ``_medicaid_eligibility_batch`` or ``_snap_eligibility_batch``) and returns
  the batch's person IDs (SPM unit IDs for SNAP) and values as that function
  returns them;
- the tool places each batch's values by person, or by SPM unit, as the
  serial batch loop does, so the assignment is the serial run's, byte for
  byte;
- an exception a batch raises in a worker is raised in the tool with its own
  class and message, so a refusal (``ValueError``) ends the step with the
  serial step's message;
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

from dataclasses import dataclass
from typing import TYPE_CHECKING

from microcosm.build.pool_planner import POST_EXPORT_SCORING
from microcosm.build.stage_cost_model import batch_band
from microcosm.build.us_runtime.local_materialize_pool import (
    LOCAL_MATERIALIZE_WORKERS_VARIABLE,
)
from microcosm.build.worker_pool import WorkerPoolSettings

if TYPE_CHECKING:
    from microcosm.build.us_runtime.local_materialize_pool import (
        LocalMaterializeWorkerPlan,
    )

__all__ = [
    "LARGE_BATCH_HOUSEHOLDS",
    "LARGE_BATCH_WORKER_PEAK_BYTES",
    "LocalTakeUpWorkerPlan",
    "plan_local_take_up_workers",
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
#: Each pooled run records its pool's report, whose largest worker footprint
#: (``peak_worker_memory_bytes``) a full-size run measures it with.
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
