"""The US release's population-wide input runs, in the build process or the pool.

Before calibration the release build (``tools/build_us_fiscal_refresh_release.py``)
runs policyengine-us over every household five times, one run after another,
each over the frame the run before it left:

1. December SSI candidate amounts (``uncapped_ssi``), before SSI take-up;
2. the ACA source inputs, per tax unit;
3. Medicaid eligibility (``is_medicaid_eligible``), per person;
4. SNAP eligibility (``is_snap_eligible``), per SPM unit;
5. the other-health-insurance premiums (``chip_premium``,
   ``marketplace_net_premium``, ``medicaid_premium``), per tax unit, in
   :mod:`microcosm.build.us_runtime.other_health_insurance`.

After calibration December SSI and Medicaid eligibility run again on the
households whose inputs changed; when that reuse is refused or its check
fails, they run again on the whole export frame.

Each run splits its frame's households into batches
(:func:`~microcosm.build.us_runtime.household_batches.household_batch_plan`)
and runs one function on each batch: it builds a fresh engine on the batch,
computes the run's values and returns them with the IDs of the batch's
people or units. The run places each batch's values at those IDs in its full
table, in batch order.

:func:`~microcosm.build.us_runtime.household_batches.run_input_batches_here`
runs the batches one after another in this process, as the release always
did. With the operator's
``MICROCOSM_BUILD_ENGINE_WORKERS`` (:mod:`microcosm.build.us_runtime.build_engine_workers`)
the release build instead runs each run's batches in the shared worker pool
(:mod:`microcosm.build.worker_pool`, tracker task 2.3 · 2), one run at a time
and one pool per run (Anthony, 5 and 7 December 2026): it writes each batch
once to its own file, each :class:`InputRunUnit` is one batch, a worker runs
the same per-batch function on it, and the build process places the results
in batch order. No random draw happens inside a batch, and every
order-dependent step runs on the whole table after the run, so the outputs
are byte-identical to the serial run's.

:func:`plan_input_run_workers` chooses how many workers a run starts and the
memory cap each runs under, from the machine, the build process's memory
footprint when the run starts and the operator's setting, until tracker task
2.6 · 5 moves it onto the pooled-stage planner.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from microcosm.build import host_resources
from microcosm.build.pool_planner import POST_EXPORT_SCORING
from microcosm.build.stage_cost_model import batch_band
from microcosm.build.us_runtime.build_engine_workers import (
    BUILD_ENGINE_WORKERS_VARIABLE,
    BuildEngineWorkersError,
    requested_build_engine_workers,
)
from microcosm.build.us_runtime.target_compilation_pool import WorkerFailure
from microcosm.build.worker_pool import WorkerPoolSettings

__all__ = [
    "ACA_SOURCE_INPUT_RUN",
    "DECEMBER_SSI_RUN",
    "INPUT_RUN_LABELS",
    "INPUT_RUN_PARENT_MARGIN_BYTES",
    "MEDICAID_ELIGIBILITY_RUN",
    "OTHER_HEALTH_INSURANCE_PREMIUM_RUN",
    "SNAP_ELIGIBILITY_RUN",
    "InputRunUnit",
    "InputRunUnitResult",
    "InputRunWorkerPlan",
    "plan_input_run_workers",
]

_GIB = 2**30

#: The five runs, by the name the release build's records give them.
DECEMBER_SSI_RUN = "december_ssi_amounts"
ACA_SOURCE_INPUT_RUN = "aca_source_inputs"
MEDICAID_ELIGIBILITY_RUN = "medicaid_eligibility"
SNAP_ELIGIBILITY_RUN = "snap_eligibility"
OTHER_HEALTH_INSURANCE_PREMIUM_RUN = "other_health_insurance_premiums"

#: How each run names itself in printed lines and in a refused batch file's
#: message (``HouseholdBatchFiles``).
INPUT_RUN_LABELS: Mapping[str, str] = {
    DECEMBER_SSI_RUN: "December SSI",
    ACA_SOURCE_INPUT_RUN: "ACA source-input",
    MEDICAID_ELIGIBILITY_RUN: "Medicaid eligibility",
    SNAP_ELIGIBILITY_RUN: "SNAP eligibility",
    OTHER_HEALTH_INSURANCE_PREMIUM_RUN: "Other-health-insurance premium",
}

#: What the build process adds to its footprint while a run's workers run
#: (Anthony, 7 December): the run's result arrays, one batch frame while its
#: file is written, and the finished results the pool holds.
INPUT_RUN_PARENT_MARGIN_BYTES = _GIB


def _gib(count: int | float) -> str:
    return f"{count / _GIB:.2f} GiB"


# ---------------------------------------------------------------------------
# Units and results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InputRunUnit:
    """One household batch of one input run, which a pool worker runs.

    Attributes:
        run: The run's name (:data:`INPUT_RUN_LABELS`).
        batch: The batch, numbered from 0.
        n_batches: The run's batch count.
        refuse_population_aggregates: Whether the batch engine is refused
            when it computed a population-aggregate variable, as the run's
            plan says.
    """

    run: str
    batch: int
    n_batches: int
    refuse_population_aggregates: bool

    def __post_init__(self) -> None:
        if self.run not in INPUT_RUN_LABELS:
            raise ValueError(f"{self.run!r} is not an input run.")
        for name in ("batch", "n_batches"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"InputRunUnit.{name} must be an integer.")
        if not 0 <= self.batch < self.n_batches:
            raise ValueError(
                f"Batch {self.batch} is not one of the run's {self.n_batches}."
            )
        if not isinstance(self.refuse_population_aggregates, bool):
            raise TypeError("InputRunUnit.refuse_population_aggregates must be a bool.")

    def describe(self) -> str:
        """The unit's name in the pool's messages."""
        return (
            f"{INPUT_RUN_LABELS[self.run]} household batch "
            f"{self.batch + 1}/{self.n_batches}"
        )


@dataclass(frozen=True)
class InputRunUnitResult:
    """A unit's outcome.

    Attributes:
        values: What the run's per-batch function returned for the batch;
            ``None`` when it failed.
        failure: Why the unit has no values; ``None`` when it has.
        worker_pid: The worker's process ID.
    """

    values: Any
    failure: WorkerFailure | None
    worker_pid: int


# ---------------------------------------------------------------------------
# How many workers, and their limits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InputRunWorkerPlan:
    """How one input run runs on this machine.

    Attributes:
        serial: Run in the build process alone: the operator's ``serial``,
            one household batch, no room for one worker under the formula,
            or a footprint that cannot be read.
        chosen_by: ``"formula"``, or ``MICROCOSM_BUILD_ENGINE_WORKERS=<value>``.
        reason: Why the run stays in the build process when the operator
            did not ask for ``serial``; ``None`` otherwise.
        batches: The run's household batch count; each is one pool unit.
        budget: The machine's memory and cores and the operator's
            ``--memory-budget`` and ``--max-cores``.
        footprint_bytes: The build process's memory footprint when the run
            started, or ``None`` where it cannot be read.
        parent_margin_bytes: :data:`INPUT_RUN_PARENT_MARGIN_BYTES`.
        room_bytes: The budget less the two above; ``None`` without a
            footprint.
        maximum_batch_size: The number of households in the run's largest
            batch, which sets ``worker_peak_bytes`` (the release tool passes
            the batch plan's largest batch, not
            ``--maximum-microsim-batch-size``).
        worker_peak_bytes: One worker's planned peak: post-export scoring's
            figure for that batch size, until a build measures the input
            runs' own (Anthony, 7 December).
        workers: The most pool workers, never more than ``batches``;
            ``None`` when serial.
        memory_cap_bytes: Each worker's memory-footprint cap; ``None`` when
            serial.
    """

    serial: bool
    chosen_by: str
    reason: str | None
    batches: int
    budget: host_resources.ResourceBudget
    footprint_bytes: int | None
    parent_margin_bytes: int
    room_bytes: int | None
    maximum_batch_size: int | None
    worker_peak_bytes: int
    workers: int | None
    memory_cap_bytes: int | None

    def pool_settings(self) -> WorkerPoolSettings | None:
        """The shared pool's settings; ``None`` when serial. A worker is
        replaced only when over its cap, as in target compilation (Anthony,
        5 December), never after a number of units. Workers inherit the build
        process's environment, thread variables included."""
        if self.serial:
            return None
        return WorkerPoolSettings(
            workers=self.workers,
            memory_cap_bytes=self.memory_cap_bytes,
            max_units_per_worker=None,
        )

    def record(self) -> dict[str, object]:
        """The plan, as run metadata."""
        return {
            "mode": "serial" if self.serial else "pooled",
            "chosen_by": self.chosen_by,
            "reason": self.reason,
            "batches": self.batches,
            "footprint_bytes": self.footprint_bytes,
            "parent_margin_bytes": self.parent_margin_bytes,
            "room_bytes": self.room_bytes,
            "maximum_batch_size": self.maximum_batch_size,
            "worker_peak_bytes": self.worker_peak_bytes,
            "workers": self.workers,
            "memory_cap_bytes": self.memory_cap_bytes,
            "max_units_per_worker": None,
            "budget": self.budget.record(),
        }

    def _batch_size_text(self) -> str:
        size = self.maximum_batch_size
        if size is None or size <= 0:
            return "one batch of every household"
        return f"batches of up to {size:,} households"

    def describe(self, run: str) -> str:
        """The line the build prints for ``run``."""
        label = INPUT_RUN_LABELS[run]
        if self.serial:
            if self.reason is None:
                return f"The {label} run runs in this process ({self.chosen_by})."
            return f"The {label} run runs in this process: {self.reason}"
        cores = f"{self.budget.usable_cores} usable core(s)"
        if self.budget.max_cores is not None:
            cores += f", {host_resources.MAX_CORES_OPTION} {self.budget.max_cores}"
        machine = f"{cores}, {_gib(self.budget.total_memory_bytes)} of memory"
        if self.footprint_bytes is None:
            room = (
                "This process's footprint cannot be read, so no room within the "
                f"budget of {_gib(self.budget.memory_budget_bytes)} is planned"
            )
        else:
            room = (
                f"This process's footprint {_gib(self.footprint_bytes)} and "
                f"{_gib(self.parent_margin_bytes)} for its results leave "
                f"{_gib(self.room_bytes)} of the budget of "
                f"{_gib(self.budget.memory_budget_bytes)} "
                f"({self.budget.memory_budget.describe()})"
            )
        return (
            f"The {label} run: {self.batches} household batches on up to "
            f"{self.workers} pool worker{'' if self.workers == 1 else 's'} "
            f"({self.chosen_by}; {machine}). "
            f"{room}; {_gib(self.worker_peak_bytes)} per worker for "
            f"{self._batch_size_text()}, each capped at "
            f"{_gib(self.memory_cap_bytes)}."
        )


def plan_input_run_workers(
    run: str,
    environment: Mapping[str, str] = os.environ,
    *,
    footprint_bytes: int | None,
    batches: int,
    maximum_batch_size: int | None,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    model=None,
):
    """Interface stub (tracker task 2.6 · 5)."""
    from microcosm.build.pool_planner import (
        INPUT_RUN_STAGES,
        TARGET_COMPILATION,
        ParentAtStart,
        plan_pooled_stage_at_start_from_environment,
    )

    return plan_pooled_stage_at_start_from_environment(
        INPUT_RUN_STAGES.get(run, TARGET_COMPILATION),
        environment,
        parent=ParentAtStart(footprint_bytes),
        total_memory_bytes=total_memory_bytes,
        usable_cores=usable_cores,
        maximum_batch_size=maximum_batch_size,
        model=model,
        units=batches,
    )


def _plan_input_run_workers_before(
    environment: Mapping[str, str] = os.environ,
    *,
    footprint_bytes: int | None,
    batches: int,
    maximum_batch_size: int | None,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
) -> InputRunWorkerPlan:
    """Choose one input run's pool workers and limits for this machine.

    With W, one worker's planned peak for ``maximum_batch_size`` (post-export
    scoring's figure: 6 GiB for batches of up to 2,000 households, 8 GiB
    otherwise):

    - Room: the memory budget less the build process's footprint when the
      run starts (``footprint_bytes``) and
      :data:`INPUT_RUN_PARENT_MARGIN_BYTES`.
    - Workers: ``min(cores - 1, floor(room / W), batches)``, at least one,
      unless ``MICROCOSM_BUILD_ENGINE_WORKERS`` names a count (then the count,
      at most ``batches``) or ``serial``. The budget is ``--memory-budget``
      (``MICROCOSM_MEMORY_BUDGET``), 75% of memory by default, and the cores
      are the usable cores, at most ``--max-cores`` (``MICROCOSM_MAX_CORES``).
    - One household batch, no room for one worker, or a footprint that
      cannot be read, runs in the build process, as before, and
      :attr:`InputRunWorkerPlan.reason` says why.
    - Each worker is capped at ``max(W, room / workers)`` of memory
      footprint and replaced only when over it; it inherits the build
      process's thread variables.

    ``environment`` supplies the three settings. ``total_memory_bytes`` and
    ``usable_cores`` replace the machine's readings, for tests.

    Raises:
        BuildEngineWorkersError: For a value that is not a setting, or a
            budget the machine cannot give.
    """
    requested = requested_build_engine_workers(environment)
    if isinstance(batches, bool) or not isinstance(batches, int) or batches < 1:
        raise ValueError(f"A run has at least one household batch, not {batches!r}.")
    try:
        budget = host_resources.resource_budget(
            environment,
            total_memory_bytes=total_memory_bytes,
            usable_cores=usable_cores,
        )
    except host_resources.HostResourcesError as error:
        raise BuildEngineWorkersError(str(error)) from None
    # Post-export scoring's interim figure for the batch band (the
    # pooled-stage planner's stage table).
    per_worker = POST_EXPORT_SCORING.interim_worker_peak_bytes[
        batch_band(maximum_batch_size)
    ]
    room = (
        None
        if footprint_bytes is None
        else budget.memory_budget_bytes
        - int(footprint_bytes)
        - INPUT_RUN_PARENT_MARGIN_BYTES
    )
    fields = {
        "batches": batches,
        "budget": budget,
        "footprint_bytes": None if footprint_bytes is None else int(footprint_bytes),
        "parent_margin_bytes": INPUT_RUN_PARENT_MARGIN_BYTES,
        "room_bytes": room,
        "maximum_batch_size": maximum_batch_size,
        "worker_peak_bytes": per_worker,
    }

    def serial(chosen_by: str, reason: str | None) -> InputRunWorkerPlan:
        return InputRunWorkerPlan(
            serial=True,
            chosen_by=chosen_by,
            reason=reason,
            workers=None,
            memory_cap_bytes=None,
            **fields,
        )

    if requested == "serial":
        return serial(f"{BUILD_ENGINE_WORKERS_VARIABLE}=serial", None)
    chosen_by = (
        "formula"
        if requested is None
        else f"{BUILD_ENGINE_WORKERS_VARIABLE}={requested}"
    )
    if batches == 1:
        return serial(
            chosen_by,
            "the run has one household batch, so no other batch could run beside it.",
        )
    if requested is None:
        if room is None:
            return serial(
                "formula",
                "this process's memory footprint cannot be read here, so no "
                "room for pool workers can be planned. Set "
                f"{BUILD_ENGINE_WORKERS_VARIABLE} to a number of workers to use "
                "the pool anyway.",
            )
        memory_term = room // per_worker
        if memory_term < 1:
            return serial(
                "formula",
                "there is no room for one pool worker of "
                f"{_gib(per_worker)} within the memory budget of "
                f"{_gib(budget.memory_budget_bytes)} "
                f"({budget.memory_budget.describe()}, of "
                f"{_gib(budget.total_memory_bytes)}): this process's footprint "
                f"{_gib(footprint_bytes)} and {_gib(INPUT_RUN_PARENT_MARGIN_BYTES)} "
                f"for its results leave {_gib(max(room, 0))}. Set "
                f"{BUILD_ENGINE_WORKERS_VARIABLE} to a number of workers to use "
                "the pool anyway, or give a larger "
                f"{host_resources.MEMORY_BUDGET_OPTION}.",
            )
        workers = min(max(1, budget.cores - 1), memory_term, batches)
    else:
        workers = min(requested, batches)
    return InputRunWorkerPlan(
        serial=False,
        chosen_by=chosen_by,
        reason=None,
        workers=workers,
        memory_cap_bytes=max(per_worker, max(room or 0, 0) // workers),
        **fields,
    )
