"""The worker plan, units and worker entry points of pooled target compilation.

The US release tool (``tools/build_us_fiscal_refresh_release.py``) compiles
its targets with one base pass of policyengine-us over the staged frame's
household batches, and one pass per JCT tax-expenditure reform the reform
cache does not hold. With a ``target_compilation_workers`` request it runs
those passes in worker processes of the shared pool
(:mod:`microcosm.build.worker_pool`, tracker task 2.3 · 1):

- the build process writes each household batch once to its own file
  (:mod:`microcosm.build.us_runtime.household_batch_files`);
- each :class:`TargetCompilationUnit` is one base batch, or eight
  consecutive batches of one reform (:func:`target_compilation_units`);
- a worker reads each batch from its file and runs the serial loop's own
  per-batch code on it; it keeps the rules of the last reform it built until
  a unit of another reform arrives;
- the build process reads the results in unit order and places each batch's
  values at its households' positions, as the serial loop does.

A refusal inside a unit is returned as data (:class:`WorkerFailure`), not
raised, so the build process raises the first one in unit order with the
serial loop's exception class and message. :exc:`MemoryError` is raised, so
the pool runs the unit again in a fresh worker.

:func:`plan_target_compilation_workers` chooses how many workers start and
the limits each runs under (Anthony's decisions of 5 December 2026): the
pooled-stage planner (:mod:`microcosm.build.pool_planner`, tracker task
2.6 · 5) plans stage ``pooled_target_compilation`` when compilation starts,
from the machine, the build process's memory then, the cost model and the
operator's ``MICROCOSM_BUILD_ENGINE_WORKERS``.

The worker entry points (:func:`start_release_tool_worker`,
:func:`run_release_tool_unit`) load the release tool in the worker and build
the worker class the caller names, so other pooled passes of the release
tool can use them with worker classes of their own.
"""

from __future__ import annotations

import builtins
import importlib
import os
import pickle
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Any

from microcosm.build.pool_planner import (
    TARGET_COMPILATION,
    ParentAtStart,
    PooledStagePlan,
    plan_pooled_stage_at_start_from_environment,
)
from microcosm.build.stage_cost_model import StageCostModel
from microcosm.build.us_runtime.post_export_pool import release_tool
from microcosm.build.worker_pool import WorkerPoolReport

__all__ = [
    "REFORM_UNIT_BATCHES",
    "RESULTS_WAITING_BYTES",
    "TARGET_ROWS_BYTES",
    "TargetCompilationUnit",
    "TargetCompilationUnitResult",
    "WorkerFailure",
    "WorkerTracebackError",
    "plan_target_compilation_workers",
    "pool_report_record",
    "run_release_tool_unit",
    "start_release_tool_worker",
    "target_compilation_parent",
    "target_compilation_units",
    "units_within_results",
]

_GIB = 2**30

#: Consecutive household batches in one JCT reform unit (Anthony, 5
#: December): long enough that a worker builds a reform's rules (10-28 s on
#: the build Mac) for several units in a row, short enough that the passes,
#: which differ in cost, share the workers evenly.
REFORM_UNIT_BATCHES = 8

#: The memory the build process sets aside for unit results it has received
#: but not yet placed. A base unit's result is one float64 per target and
#: household of its batch, about 93 MiB for 6,102 targets at 2,000-household
#: batches, so the pool keeps at most this many bytes' worth of units running
#: or waiting (``max_units_ahead``).
RESULTS_WAITING_BYTES = _GIB

#: The memory the build process sets aside for the target rows it assembles
#: from the base units' columns while the workers run (Anthony, 10 December
#: 2026). The rows keep only nonzero values, 8 bytes each plus a 4-byte
#: household index, so their size is known only once compilation ends; on a
#: 1,035-household sample of the 27 November 2026 national build they took
#: 0.9 MB where the dense columns would have taken 232 MB. A build whose
#: rows outgrow this relies on the pool's wait for free memory (tracker task
#: 2.6 · 3).
TARGET_ROWS_BYTES = _GIB


# ---------------------------------------------------------------------------
# Units and results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetCompilationUnit:
    """One pass over the household batches ``[batch_start, batch_stop)``.

    Attributes:
        measure: The JCT reform's target measure, or ``None`` for the base
            pass.
        neutralized_variable: The variable the reform sets to zero, or
            ``None`` for the base pass.
        batch_start: The first batch, numbered from 0.
        batch_stop: One past the last batch.
        n_batches: The frame's batch count, which the refusals name.
        refuse_population_aggregates: Whether each batch engine refuses the
            formulas that aggregate over their whole simulation (the serial
            loop's ``guard_armed``).
    """

    measure: str | None
    neutralized_variable: str | None
    batch_start: int
    batch_stop: int
    n_batches: int
    refuse_population_aggregates: bool

    def __post_init__(self) -> None:
        for name in ("batch_start", "batch_stop", "n_batches"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"TargetCompilationUnit.{name} must be an integer.")
        if not 0 <= self.batch_start < self.batch_stop <= self.n_batches:
            raise ValueError(
                "A target compilation unit's batches must be a non-empty range "
                f"within the frame's {self.n_batches}; got [{self.batch_start}, "
                f"{self.batch_stop})."
            )
        if (self.measure is None) != (self.neutralized_variable is None):
            raise ValueError(
                "A target compilation unit names both or neither of a reform's "
                "measure and neutralized variable."
            )

    @property
    def batches(self) -> range:
        """The unit's batches, numbered from 0."""
        return range(self.batch_start, self.batch_stop)

    def describe(self) -> str:
        """The unit's name in pool errors."""
        if self.batch_stop - self.batch_start == 1:
            batches = f"batch {self.batch_stop} of {self.n_batches}"
        else:
            batches = (
                f"batches {self.batch_start + 1}-{self.batch_stop} of {self.n_batches}"
            )
        if self.measure is None:
            return f"target compilation base pass, {batches}"
        return (
            f"target compilation JCT reform {self.measure} "
            f"({self.neutralized_variable} neutralized), {batches}"
        )


def target_compilation_units(
    n_batches: int,
    reforms: Sequence[tuple[str, str]],
    *,
    refuse_population_aggregates: bool,
    reform_unit_batches: int = REFORM_UNIT_BATCHES,
) -> tuple[TargetCompilationUnit, ...]:
    """The base pass's units, one per batch, then each reform's, in the order
    of ``reforms`` (``(measure, neutralized variable)`` pairs), each of up to
    ``reform_unit_batches`` consecutive batches: the order the serial loop
    runs them in."""
    if isinstance(reform_unit_batches, bool) or not isinstance(
        reform_unit_batches, int
    ):
        raise TypeError("reform_unit_batches must be a positive integer.")
    if reform_unit_batches < 1:
        raise ValueError("reform_unit_batches must be a positive integer.")
    base = tuple(
        TargetCompilationUnit(
            None, None, batch, batch + 1, n_batches, refuse_population_aggregates
        )
        for batch in range(n_batches)
    )
    reform = tuple(
        TargetCompilationUnit(
            measure,
            neutralized_variable,
            start,
            min(start + reform_unit_batches, n_batches),
            n_batches,
            refuse_population_aggregates,
        )
        for measure, neutralized_variable in reforms
        for start in range(0, n_batches, reform_unit_batches)
    )
    return base + reform


@dataclass(frozen=True)
class WorkerFailure:
    """An exception a worker's unit raised, returned as data.

    Attributes:
        error_module: The module of the exception's class, as the worker
            names it.
        error_qualname: The class's qualified name.
        in_release_tool: Whether the class is the release tool's own; the
            worker loads the tool under a name of its own, so the class is
            looked up in the build process's tool instead.
        arguments: The exception's ``args``, pickled, or ``None`` where they
            cannot be pickled.
        message: ``str()`` of the exception.
        traceback: The exception's traceback, formatted in the worker.
    """

    error_module: str
    error_qualname: str
    in_release_tool: bool
    arguments: bytes | None
    message: str
    traceback: str

    @classmethod
    def from_exception(
        cls, error: BaseException, *, release_tool_module: str | None = None
    ) -> WorkerFailure:
        """The failure of ``error``; ``release_tool_module`` is the name the
        worker loaded the release tool under. A :exc:`MemoryError` is refused:
        a worker raises it, so the pool runs the unit again."""
        if isinstance(error, MemoryError):
            raise TypeError(
                "A MemoryError is raised in the worker, so the pool runs the "
                "unit again; it is never returned as data."
            )
        kind = type(error)
        try:
            arguments: bytes | None = pickle.dumps(error.args)
        except Exception:
            arguments = None
        try:
            message = str(error)
        except Exception:  # an exception whose str raises
            message = f"<str() of the {kind.__name__} raised>"
        return cls(
            error_module=kind.__module__,
            error_qualname=kind.__qualname__,
            in_release_tool=(
                release_tool_module is not None
                and kind.__module__ == release_tool_module
            ),
            arguments=arguments,
            message=message,
            traceback="".join(traceback.format_exception(error)),
        )

    def _error_class(
        self, release_tool: ModuleType | SimpleNamespace | None
    ) -> type | None:
        if self.in_release_tool:
            owner = release_tool
        elif self.error_module == "builtins":
            owner = builtins
        else:
            try:
                owner = importlib.import_module(self.error_module)
            except Exception:
                return None
        for name in self.error_qualname.split("."):
            owner = getattr(owner, name, None)
            if owner is None:
                return None
        if isinstance(owner, type) and issubclass(owner, BaseException):
            return owner
        return None

    def exception(
        self, release_tool: ModuleType | SimpleNamespace | None = None
    ) -> BaseException:
        """The worker's exception, rebuilt in this process: its own class,
        from its arguments, with the same ``str()``. A class that cannot be
        found or rebuilt so becomes a :exc:`RuntimeError` that names it. The
        worker's traceback is the exception's ``worker_traceback``."""
        kind = self._error_class(release_tool)
        error: BaseException | None = None
        if kind is not None and self.arguments is not None:
            try:
                rebuilt = kind(*pickle.loads(self.arguments))
                if type(rebuilt) is kind and str(rebuilt) == self.message:
                    error = rebuilt
            except Exception:
                error = None
        if error is None:
            error = RuntimeError(
                f"{self.error_module}.{self.error_qualname} in a pool worker: "
                f"{self.message}"
            )
        error.worker_traceback = self.traceback
        return error


class WorkerTracebackError(Exception):
    """The traceback of an exception a pool worker returned; the exception
    the build process raises again is chained to it."""

    def __str__(self) -> str:
        return f"in a pool worker:\n{self.args[0]}"


@dataclass(frozen=True)
class TargetCompilationUnitResult:
    """A unit's outcome.

    Attributes:
        values: One value per batch of the unit, in batch order: a base
            batch's household columns (a mapping of column name to array, in
            the order the serial loop writes them), or a reform batch's
            household ``income_tax``. ``None`` when the unit failed.
        failure: Why the unit has no values; ``None`` when it has.
        worker_pid: The worker's process ID.
    """

    values: tuple[Any, ...] | None
    failure: WorkerFailure | None
    worker_pid: int


# ---------------------------------------------------------------------------
# The worker's entry points
# ---------------------------------------------------------------------------


def start_release_tool_worker(
    module_name: str,
    path: str,
    sha256: str | None,
    worker_setup: Callable[[Any], None] | None,
    worker_class: str,
    *arguments: Any,
):
    """The pool's initializer: the release tool's ``worker_class`` built from
    ``arguments``.

    The tool is the build process's (:func:`release_tool`, which refuses a
    tool whose bytes differ from ``sha256``). ``worker_setup``, an importable
    function or ``None``, is called with the tool before the worker class is
    built; tests install their fake engine with it.
    """
    tool = release_tool(module_name, path, sha256=sha256)
    if worker_setup is not None:
        worker_setup(tool)
    return getattr(tool, worker_class)(*arguments)


def run_release_tool_unit(worker, unit):
    """The pool's unit function: ``worker.run(unit)``."""
    return worker.run(unit)


def pool_report_record(report: WorkerPoolReport) -> dict[str, object]:
    """What a pool did, as run metadata."""
    return {
        "worker_starts": report.worker_starts,
        "units_completed": report.units_completed,
        "failed_attempts": [
            {
                "unit_index": attempt.unit_index,
                "label": attempt.label,
                "attempt": attempt.attempt,
                "cause": attempt.cause,
            }
            for attempt in report.failed_attempts
        ],
        "max_live_workers": report.max_live_workers,
        "peak_worker_memory_bytes": report.peak_worker_memory_bytes,
        "workers_stopped_over_cap": report.workers_stopped_over_cap,
        "holds": report.holds,
        "held_seconds": report.held_seconds,
        "lowest_free_memory_bytes": report.lowest_free_memory_bytes,
        "units_sent_while_held": report.units_sent_while_held,
    }


# ---------------------------------------------------------------------------
# How many workers, and their limits
# ---------------------------------------------------------------------------


def units_within_results(
    targets: int, households: int, maximum_batch_size: int | None
) -> int:
    """The most units that may run or wait with a result at once:
    ``max(1, floor(RESULTS_WAITING_BYTES / R))``, with R one base unit's
    result, ``targets`` × the largest batch's households × 8 bytes. A
    ``maximum_batch_size`` of ``None`` or ``0``, or one of every household,
    is one batch of every household."""
    households = int(households)
    largest_batch = (
        households
        if maximum_batch_size is None
        or maximum_batch_size <= 0
        or maximum_batch_size >= households
        else int(maximum_batch_size)
    )
    return max(1, RESULTS_WAITING_BYTES // max(1, int(targets) * largest_batch * 8))


def target_compilation_parent(
    footprint_bytes: int | None, *, households: int, jct_reforms: int
) -> ParentAtStart:
    """The build process's figure while compilation's workers run
    (Anthony, 10 December 2026): its footprint when compilation starts, and
    what it holds until compilation ends beside it: the base household
    ``income_tax`` column and the ``income_tax`` column of each of the
    ``jct_reforms`` requested JCT reforms (one float64 per household each),
    :data:`TARGET_ROWS_BYTES` for the target rows and
    :data:`RESULTS_WAITING_BYTES` for results waiting.

    Raises:
        ValueError: If ``jct_reforms`` is not a whole number at least 0.
    """
    if isinstance(jct_reforms, bool) or not isinstance(jct_reforms, int):
        raise ValueError(f"The JCT reforms are a whole number, got {jct_reforms!r}.")
    if jct_reforms < 0:
        raise ValueError(f"The JCT reforms are at least 0, got {jct_reforms:,}.")
    return ParentAtStart(
        footprint_bytes=None if footprint_bytes is None else int(footprint_bytes),
        reserved=(
            (
                "the base and JCT reform income_tax columns",
                (1 + jct_reforms) * int(households) * 8,
            ),
            ("the target rows", TARGET_ROWS_BYTES),
            ("results waiting", RESULTS_WAITING_BYTES),
        ),
    )


def plan_target_compilation_workers(
    environment: Mapping[str, str] = os.environ,
    *,
    footprint_bytes: int | None,
    targets: int,
    households: int,
    jct_reforms: int,
    maximum_batch_size: int | None,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    model: StageCostModel | None = None,
    sample_fraction: float = 1.0,
) -> PooledStagePlan:
    """Plan target compilation's pool workers and limits for this machine,
    when compilation starts, with the pooled-stage planner
    (:func:`~microcosm.build.pool_planner.plan_pooled_stage_at_start`).

    With W, one worker's planned peak (the cost model's measured peak for
    ``pooled_target_compilation`` at ``maximum_batch_size``'s batch band
    plus 25%, or, until a build has measured it, post-export scoring's
    interim figure: 6 GiB for batches of up to 2,000 households, 8 GiB
    otherwise):

    - Room: the memory budget less the build process's figure
      (:func:`target_compilation_parent`): its footprint now
      (``footprint_bytes``), the base and ``jct_reforms`` reform household
      ``income_tax`` columns it keeps, :data:`TARGET_ROWS_BYTES` for the
      target rows and :data:`RESULTS_WAITING_BYTES` for results waiting.
      ``targets`` sets only the units at once.
    - At most :func:`units_within_results` units, and at most twice the
      workers, run or wait with a result at once, so the results waiting
      stay within what the room sets aside.
    - Workers: ``min(cores - 1, floor(room / W), that number of units)``, at
      least one, unless ``MICROCOSM_BUILD_ENGINE_WORKERS`` names a count or
      ``serial``. The budget is ``--memory-budget``
      (``MICROCOSM_MEMORY_BUDGET``), 75% of memory by default, and the cores
      are the usable cores, at most ``--max-cores`` (``MICROCOSM_MAX_CORES``).
    - No room for one worker, or a footprint that cannot be read, compiles in
      the build process, as before, and the plan's ``reason`` says why. A
      count is used as given; the limit on units at once still holds, and
      the pool starts no more workers than it allows.
    - Each worker is capped at ``max(W, room / workers)`` of memory
      footprint and replaced only when over it; it inherits the build
      process's thread variables.
    - New units and worker starts wait while this machine's free memory,
      less what busy workers may still grow by to reach W each, is below W
      (the pool's ``planned_worker_peak_bytes``, tracker task 2.6 · 3).

    ``environment`` supplies the three settings. ``model`` is the stage cost
    model, the packaged one when ``None``, read at ``sample_fraction``, the
    build's sample fraction (1.0 for a full-size build), before its
    full-size entry. ``total_memory_bytes`` and ``usable_cores`` replace the
    machine's readings, for tests.

    Raises:
        PoolPlanError: For a value that is not a setting, a budget the
            machine cannot give, or a cost model that cannot be read or used.
        ValueError: If ``jct_reforms`` is not a whole number at least 0.
    """
    return plan_pooled_stage_at_start_from_environment(
        TARGET_COMPILATION,
        environment,
        parent=target_compilation_parent(
            footprint_bytes, households=households, jct_reforms=jct_reforms
        ),
        total_memory_bytes=total_memory_bytes,
        usable_cores=usable_cores,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=sample_fraction,
        model=model,
        units_at_once=units_within_results(targets, households, maximum_batch_size),
    )
