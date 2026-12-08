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
the limits each runs under, from the machine, the build process's memory and
the operator's ``MICROCOSM_TARGET_COMPILATION_WORKERS`` (Anthony's decisions
of 5 December 2026, until tracker task 2.6 · 2's planner replaces them).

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

from microcosm.build import host_resources
from microcosm.build.pool_planner import POST_EXPORT_SCORING
from microcosm.build.stage_cost_model import batch_band
from microcosm.build.us_runtime.post_export_pool import release_tool
from microcosm.build.worker_pool import WorkerPoolReport, WorkerPoolSettings

__all__ = [
    "REFORM_UNIT_BATCHES",
    "RESULTS_WAITING_BYTES",
    "TARGET_COMPILATION_WORKERS_VARIABLE",
    "TargetCompilationUnit",
    "TargetCompilationUnitResult",
    "TargetCompilationWorkerPlan",
    "TargetCompilationWorkersError",
    "WorkerFailure",
    "WorkerTracebackError",
    "plan_target_compilation_workers",
    "pool_report_record",
    "requested_target_compilation_workers",
    "run_release_tool_unit",
    "start_release_tool_worker",
    "target_compilation_units",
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

#: The variable an operator sets: unset, blank or ``auto`` for the formula, a
#: positive whole number for that many pool workers, or ``serial`` to compile
#: in the build process alone, as before.
TARGET_COMPILATION_WORKERS_VARIABLE = "MICROCOSM_TARGET_COMPILATION_WORKERS"


def _gib(count: int | float) -> str:
    return f"{count / _GIB:.2f} GiB"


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
    }


# ---------------------------------------------------------------------------
# How many workers, and their limits
# ---------------------------------------------------------------------------


class TargetCompilationWorkersError(ValueError):
    """``MICROCOSM_TARGET_COMPILATION_WORKERS`` or a resource setting is not a
    setting."""


@dataclass(frozen=True)
class TargetCompilationWorkerPlan:
    """How target compilation runs on this machine.

    Attributes:
        serial: Compile in the build process alone: the operator's
            ``serial``, or no room for one worker under the formula.
        chosen_by: ``"formula"``, or
            ``MICROCOSM_TARGET_COMPILATION_WORKERS=<value>``.
        reason: Why the formula compiles in the build process; ``None``
            otherwise.
        budget: The machine's memory and cores and the operator's
            ``--memory-budget`` and ``--max-cores``.
        footprint_bytes: The build process's memory footprint when
            compilation started, or ``None`` where it cannot be read.
        base_column_bytes: The base target columns the build process fills
            while the workers run: one float64 per target and household.
        results_waiting_bytes: :data:`RESULTS_WAITING_BYTES`.
        room_bytes: The budget less the three above; ``None`` without a
            footprint.
        maximum_batch_size: The largest household batch
            (``--maximum-microsim-batch-size``; ``None`` or ``0`` for one
            batch of every household).
        worker_peak_bytes: One worker's planned peak, post-export scoring's
            figure for that batch size.
        unit_result_bytes: One base unit's planned result: one float64 per
            target and household of the largest batch.
        workers: The most pool workers; ``None`` when serial.
        memory_cap_bytes: Each worker's memory-footprint cap; ``None`` when
            serial.
        max_units_ahead: The most units running or waiting with a result at
            once; ``None`` when serial.
    """

    serial: bool
    chosen_by: str
    reason: str | None
    budget: host_resources.ResourceBudget
    footprint_bytes: int | None
    base_column_bytes: int
    results_waiting_bytes: int
    room_bytes: int | None
    maximum_batch_size: int | None
    worker_peak_bytes: int
    unit_result_bytes: int
    workers: int | None
    memory_cap_bytes: int | None
    max_units_ahead: int | None

    @property
    def max_units_per_worker(self) -> None:
        """Workers are replaced only when over their cap (Anthony, 5
        December): never after a number of units."""
        return None

    def pool_settings(self) -> WorkerPoolSettings | None:
        """The shared pool's settings; ``None`` when serial. Workers inherit
        the build process's environment, thread variables included."""
        if self.serial:
            return None
        return WorkerPoolSettings(
            workers=self.workers,
            memory_cap_bytes=self.memory_cap_bytes,
            max_units_per_worker=None,
            max_units_ahead=self.max_units_ahead,
        )

    def record(self) -> dict[str, object]:
        """The plan, as run metadata."""
        return {
            "mode": "serial" if self.serial else "pooled",
            "chosen_by": self.chosen_by,
            "reason": self.reason,
            "footprint_bytes": self.footprint_bytes,
            "base_column_bytes": self.base_column_bytes,
            "results_waiting_bytes": self.results_waiting_bytes,
            "room_bytes": self.room_bytes,
            "maximum_batch_size": self.maximum_batch_size,
            "worker_peak_bytes": self.worker_peak_bytes,
            "unit_result_bytes": self.unit_result_bytes,
            "workers": self.workers,
            "memory_cap_bytes": self.memory_cap_bytes,
            "max_units_ahead": self.max_units_ahead,
            "max_units_per_worker": None,
            "budget": self.budget.record(),
        }

    def _batch_size_text(self) -> str:
        size = self.maximum_batch_size
        if size is None or size <= 0:
            return "one batch of every household"
        return f"batches of up to {size:,} households"

    def describe(self) -> str:
        """The line the build prints."""
        if self.serial:
            if self.reason is None:
                return f"Target compilation runs in this process ({self.chosen_by})."
            return f"Target compilation runs in this process: {self.reason}"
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
                f"This process's footprint {_gib(self.footprint_bytes)}, "
                f"{_gib(self.base_column_bytes)} for the base target columns and "
                f"{_gib(self.results_waiting_bytes)} for results waiting leave "
                f"{_gib(self.room_bytes)} of the budget of "
                f"{_gib(self.budget.memory_budget_bytes)} "
                f"({self.budget.memory_budget.describe()})"
            )
        return (
            f"Target compilation: up to {self.workers} pool worker"
            f"{'' if self.workers == 1 else 's'} ({self.chosen_by}; {machine}). "
            f"{room}; {_gib(self.worker_peak_bytes)} per worker for "
            f"{self._batch_size_text()}, each capped at "
            f"{_gib(self.memory_cap_bytes)}; at most {self.max_units_ahead} units "
            "at once."
        )


def requested_target_compilation_workers(
    environment: Mapping[str, str] = os.environ,
) -> int | str | None:
    """What ``MICROCOSM_TARGET_COMPILATION_WORKERS`` in ``environment`` asks
    for: ``None`` for the formula (unset, blank or ``auto``), ``"serial"``,
    or a number of workers.

    Raises:
        TargetCompilationWorkersError: For a value that is not a setting.
    """
    value = environment.get(TARGET_COMPILATION_WORKERS_VARIABLE, "")
    if value in ("", "auto"):
        return None
    if value == "serial":
        return "serial"
    if value.isascii() and value.isdigit():
        try:
            count = int(value)
        except ValueError:  # longer than int() will parse
            count = 0
        if count > 0:
            return count
    raise TargetCompilationWorkersError(
        f"{TARGET_COMPILATION_WORKERS_VARIABLE} must be auto, serial or a "
        f"positive whole number of target compilation workers, got {value!r}."
    )


def plan_target_compilation_workers(
    environment: Mapping[str, str] = os.environ,
    *,
    footprint_bytes: int | None,
    targets: int,
    households: int,
    maximum_batch_size: int | None,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
) -> TargetCompilationWorkerPlan:
    """Choose target compilation's pool workers and limits for this machine.

    With W, one worker's planned peak for ``maximum_batch_size`` (post-export
    scoring's figure: 6 GiB for batches of up to 2,000 households, 8 GiB
    otherwise), and R, one base unit's result (``targets`` × the largest
    batch's households × 8 bytes):

    - Room: the memory budget less the build process's footprint when
      compilation starts (``footprint_bytes``), the base target columns it
      fills (``targets`` × ``households`` × 8 bytes) and
      :data:`RESULTS_WAITING_BYTES` for results waiting.
    - At most ``max(1, floor(RESULTS_WAITING_BYTES / R))`` units, and at most
      twice the workers, run or wait with a result at once, so the results
      waiting stay within what the room sets aside.
    - Workers: ``min(cores - 1, floor(room / W), that number of units)``, at
      least one, unless ``MICROCOSM_TARGET_COMPILATION_WORKERS`` names a
      count or ``serial``. The budget is ``--memory-budget``
      (``MICROCOSM_MEMORY_BUDGET``), 75% of memory by default, and the cores
      are the usable cores, at most ``--max-cores`` (``MICROCOSM_MAX_CORES``).
    - No room for one worker, or a footprint that cannot be read, compiles in
      the build process, as before, and :attr:`TargetCompilationWorkerPlan.reason`
      says why. A count sets :attr:`TargetCompilationWorkerPlan.workers` as
      given; the limit on units at once still holds, and the pool starts no
      more workers than it allows.
    - Each worker is capped at ``max(W, room / workers)`` of memory
      footprint and replaced only when over it; it inherits the build
      process's thread variables.

    ``environment`` supplies the three settings. ``total_memory_bytes`` and
    ``usable_cores`` replace the machine's readings, for tests.

    Raises:
        TargetCompilationWorkersError: For a value that is not a setting, or a
            budget the machine cannot give.
    """
    requested = requested_target_compilation_workers(environment)
    try:
        budget = host_resources.resource_budget(
            environment,
            total_memory_bytes=total_memory_bytes,
            usable_cores=usable_cores,
        )
    except host_resources.HostResourcesError as error:
        raise TargetCompilationWorkersError(str(error)) from None
    # Post-export scoring's interim figure for the batch band (the
    # pooled-stage planner's stage table).
    per_worker = POST_EXPORT_SCORING.interim_worker_peak_bytes[
        batch_band(maximum_batch_size)
    ]
    targets, households = int(targets), int(households)
    largest_batch = (
        households
        if maximum_batch_size is None
        or maximum_batch_size <= 0
        or maximum_batch_size >= households
        else int(maximum_batch_size)
    )
    base_column_bytes = targets * households * 8
    unit_result_bytes = targets * largest_batch * 8
    room = (
        None
        if footprint_bytes is None
        else budget.memory_budget_bytes
        - int(footprint_bytes)
        - base_column_bytes
        - RESULTS_WAITING_BYTES
    )
    units_within_results = max(1, RESULTS_WAITING_BYTES // max(1, unit_result_bytes))
    fields = {
        "budget": budget,
        "footprint_bytes": None if footprint_bytes is None else int(footprint_bytes),
        "base_column_bytes": base_column_bytes,
        "results_waiting_bytes": RESULTS_WAITING_BYTES,
        "room_bytes": room,
        "maximum_batch_size": maximum_batch_size,
        "worker_peak_bytes": per_worker,
        "unit_result_bytes": unit_result_bytes,
    }

    def serial(chosen_by: str, reason: str | None) -> TargetCompilationWorkerPlan:
        return TargetCompilationWorkerPlan(
            serial=True,
            chosen_by=chosen_by,
            reason=reason,
            workers=None,
            memory_cap_bytes=None,
            max_units_ahead=None,
            **fields,
        )

    if requested == "serial":
        return serial(f"{TARGET_COMPILATION_WORKERS_VARIABLE}=serial", None)
    if requested is None:
        if room is None:
            return serial(
                "formula",
                "this process's memory footprint cannot be read here, so no "
                "room for pool workers can be planned. Set "
                f"{TARGET_COMPILATION_WORKERS_VARIABLE} to a number of workers "
                "to use the pool anyway.",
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
                f"{_gib(footprint_bytes)}, {_gib(base_column_bytes)} for the base "
                f"target columns and {_gib(RESULTS_WAITING_BYTES)} for results "
                f"waiting leave {_gib(room)}. Set "
                f"{TARGET_COMPILATION_WORKERS_VARIABLE} to a number of workers "
                f"to use the pool anyway, or give a larger "
                f"{host_resources.MEMORY_BUDGET_OPTION}.",
            )
        workers = min(max(1, budget.cores - 1), memory_term, units_within_results)
        chosen_by = "formula"
    else:
        workers = requested
        chosen_by = f"{TARGET_COMPILATION_WORKERS_VARIABLE}={requested}"
    return TargetCompilationWorkerPlan(
        serial=False,
        chosen_by=chosen_by,
        reason=None,
        workers=workers,
        memory_cap_bytes=max(per_worker, (room or 0) // workers),
        max_units_ahead=min(2 * workers, units_within_results),
        **fields,
    )
