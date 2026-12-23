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

Before these runs, the build also batches the earned income limits for
tax-file copies when at least one return draws a health deduction.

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
did. With a request
the release build instead runs each run's batches in the shared worker pool
(:mod:`microcosm.build.worker_pool`, tracker task 2.3 · 2), one run at a time
and one pool per run (Anthony, 5 and 7 December 2026): it writes each batch
once to its own file, each :class:`InputRunUnit` is one batch, a worker runs
the same per-batch function on it, and the build process places the results
in batch order. No random draw happens inside a batch, and every
order-dependent step runs on the whole table after the run, so the outputs
are byte-identical to the serial run's.

:func:`plan_input_run_workers` chooses how many workers a run starts and the
memory cap each runs under: the pooled-stage planner
(:mod:`microcosm.build.pool_planner`, tracker task 2.6 · 5) plans the run's
stage (named after the run) when the run starts, from the machine, the build
process's memory footprint then, the cost model and the operator's
``MICROCOSM_BUILD_ENGINE_WORKERS``, which target compilation shares. The
local-area release tool plans its pools with it too, from the planner's
local-area stages (``stages=LOCAL_AREA_STAGES``, tracker tasks 3.1 · 2 and
3.1 · 5).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from microcosm.build.pool_planner import (
    INPUT_RUN_STAGES,
    ParentAtStart,
    PooledStage,
    PooledStagePlan,
    plan_pooled_stage_at_start_from_environment,
)
from microcosm.build.stage_cost_model import StageCostModel
from microcosm.build.us_runtime.target_compilation_pool import WorkerFailure

__all__ = [
    "ACA_SOURCE_INPUT_RUN",
    "DECEMBER_SSI_RUN",
    "INPUT_RUN_LABELS",
    "INPUT_RUN_PARENT_MARGIN_BYTES",
    "MEDICAID_ELIGIBILITY_RUN",
    "OTHER_HEALTH_INSURANCE_PREMIUM_RUN",
    "SE_HEALTH_LIMIT_RUN",
    "SNAP_ELIGIBILITY_RUN",
    "InputRunUnit",
    "InputRunUnitResult",
    "plan_input_run_workers",
]

_GIB = 2**30

#: The input runs, by the name the release build's records give them.
DECEMBER_SSI_RUN = "december_ssi_amounts"
ACA_SOURCE_INPUT_RUN = "aca_source_inputs"
MEDICAID_ELIGIBILITY_RUN = "medicaid_eligibility"
SNAP_ELIGIBILITY_RUN = "snap_eligibility"
SE_HEALTH_LIMIT_RUN = "se_health_earned_income_limits"
OTHER_HEALTH_INSURANCE_PREMIUM_RUN = "other_health_insurance_premiums"

#: How each run names itself in the release tool's lines while its batches
#: run and in a refused batch file's message (``HouseholdBatchFiles``); its
#: plan's line names the run by its stage's description in the pooled-stage
#: planner (``INPUT_RUN_STAGES``).
INPUT_RUN_LABELS: Mapping[str, str] = {
    DECEMBER_SSI_RUN: "December SSI",
    ACA_SOURCE_INPUT_RUN: "ACA source-input",
    MEDICAID_ELIGIBILITY_RUN: "Medicaid eligibility",
    SNAP_ELIGIBILITY_RUN: "SNAP eligibility",
    SE_HEALTH_LIMIT_RUN: "Self-employed health earned income limit",
    OTHER_HEALTH_INSURANCE_PREMIUM_RUN: "Other-health-insurance premium",
}

#: What the build process adds to its footprint while a run's workers run
#: (Anthony, 7 December): the run's result arrays, one batch frame while its
#: file is written, and the finished results the pool holds.
INPUT_RUN_PARENT_MARGIN_BYTES = _GIB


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
        columns: Cells the worker sets on the batch before the run, by table
            and column, in the batch's row order; ``None`` for none. The
            national runs carry none; a local-area take-up run that reads the
            batch files an earlier run of its step wrote carries the columns
            the step handed it: the ACS Medicaid run the SSI and Medicaid
            take-up of each batch's persons (tracker tasks 3.1 · 4a and
            3.1 · 5).
    """

    run: str
    batch: int
    n_batches: int
    refuse_population_aggregates: bool
    # Not part of the unit's equality or hash: arrays have neither, and a
    # unit names its batch by its other fields.
    columns: Mapping[str, Mapping[str, Any]] | None = field(default=None, compare=False)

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
        if self.columns is not None:
            if not isinstance(self.columns, Mapping) or not all(
                isinstance(table, str)
                and isinstance(cells_by_column, Mapping)
                and all(isinstance(column, str) for column in cells_by_column)
                for table, cells_by_column in self.columns.items()
            ):
                raise TypeError(
                    "InputRunUnit.columns must map table names to mappings of "
                    "column names to cells."
                )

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


def plan_input_run_workers(
    run: str,
    environment: Mapping[str, str] = os.environ,
    *,
    footprint_bytes: int | None,
    batches: int,
    maximum_batch_size: int | None,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    model: StageCostModel | None = None,
    sample_fraction: float = 1.0,
    stages: Mapping[str, PooledStage] = INPUT_RUN_STAGES,
) -> PooledStagePlan:
    """Plan one input run's pool workers and limits for this machine, when
    the run starts, with the pooled-stage planner
    (:func:`~microcosm.build.pool_planner.plan_pooled_stage_at_start`).
    ``run`` is looked up in ``stages``: the national input runs by default
    (:data:`~microcosm.build.pool_planner.INPUT_RUN_STAGES`), or the
    local-area release tool's pools
    (:data:`~microcosm.build.pool_planner.LOCAL_AREA_STAGES`, tracker task
    3.1 · 2). The stage gives the setting, its interim figures and when a
    worker is replaced.

    With W, one worker's planned peak (the cost model's measured peak for
    ``run``'s stage at ``maximum_batch_size``'s batch band plus 25%, or,
    until a build has measured it, the stage's interim figure: for the
    national input runs and the local-area chunks post-export scoring's,
    6 GiB for batches of up to 2,000 households and 8 GiB otherwise; for the
    local-area take-up runs 6 GiB and 16 GiB):

    - Room: the memory budget less the build process's footprint when the
      run starts (``footprint_bytes``) and
      :data:`INPUT_RUN_PARENT_MARGIN_BYTES` for the run's results.
    - Workers: ``min(cores - 1, floor(room / W), batches)``, at least one,
      unless the stage's setting (``MICROCOSM_BUILD_ENGINE_WORKERS`` for the
      national input runs, ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS`` for the
      local-area pools) names a count (then the count, at most ``batches``)
      or ``serial``. The budget is ``--memory-budget``
      (``MICROCOSM_MEMORY_BUDGET``), 75% of memory by default, and the cores
      are the usable cores, at most ``--max-cores`` (``MICROCOSM_MAX_CORES``).
    - One household batch, no room for one worker, or a footprint that
      cannot be read, runs in the build process, as before, and the plan's
      ``reason`` says why.
    - Each worker is capped at ``max(W, room / workers)`` of memory
      footprint and replaced when over it; a local-area pool's worker is
      also replaced after two units. Each inherits the build process's
      thread variables.
    - New units and worker starts wait while this machine's free memory,
      less what busy workers may still grow by to reach W each, is below W
      (the pool's ``planned_worker_peak_bytes``, tracker task 2.6 · 3).

    ``maximum_batch_size`` is the number of households in the run's largest
    batch (the release tool passes the batch plan's largest batch, not
    ``--maximum-microsim-batch-size``). ``environment`` supplies the three
    settings. ``model`` is the stage cost model, the packaged one when
    ``None``, read at ``sample_fraction``, the build's sample fraction (1.0
    for a full-size build), before its full-size entry.
    ``total_memory_bytes`` and ``usable_cores`` replace the machine's
    readings, for tests.

    Raises:
        PoolPlanError: For a value that is not a setting, a budget the
            machine cannot give, or a cost model that cannot be read or used.
        ValueError: For a run that is not one of ``stages``, or a batch count
            that is not a positive whole number.
    """
    stage = stages.get(run)
    if stage is None:
        raise ValueError(f"{run!r} is not one of the stages {tuple(stages)}.")
    if isinstance(batches, bool) or not isinstance(batches, int) or batches < 1:
        raise ValueError(f"A run has at least one household batch, not {batches!r}.")
    return plan_pooled_stage_at_start_from_environment(
        stage,
        environment,
        parent=ParentAtStart(
            footprint_bytes=None if footprint_bytes is None else int(footprint_bytes),
            reserved=(("its results", INPUT_RUN_PARENT_MARGIN_BYTES),),
        ),
        total_memory_bytes=total_memory_bytes,
        usable_cores=usable_cores,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=sample_fraction,
        model=model,
        units=batches,
    )
