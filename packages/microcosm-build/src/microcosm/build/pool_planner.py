"""How many workers each pooled stage of the US build runs, and each
worker's memory cap (tracker task 2.6 · 2).

A pooled stage runs its units in the shared worker pool
(:mod:`microcosm.build.worker_pool`) beside the process that started the
pool, its parent. The planner sizes the pool from:

- the memory budget and cores of the machine
  (:func:`microcosm.build.host_resources.resource_budget`: ``--memory-budget``,
  75% of memory by default, and the usable cores, at most ``--max-cores``);
- two figures for the stage from the per-stage cost model
  (:mod:`microcosm.build.stage_cost_model`): the parent's peak
  (``main_process_peak``, P) and one worker's peak (``worker_peak``, W), each
  the largest of the newest runs that measured it, for the stage's batch
  band. The planner plans each measured figure :data:`MARGIN` above it
  (Anthony, 7 December 2026); a figure no run has measured is the stage's
  interim figure (:class:`PooledStage`), planned as it is.

With P and W so planned (Anthony's decisions of 5 to 7 December 2026):

- Workers: ``min(max(1, cores - 1), floor((budget - P) / W))``, unless the
  stage's setting (:attr:`PooledStage.workers_setting`) names a count or
  ``serial``.
- A stage whose parent and one worker do not fit within the budget is
  refused, unless the setting names a count or ``serial``. A command plans
  every pooled stage it will run when it starts
  (:func:`plan_pooled_stages`), so it refuses before any work.
- A cost model the planner cannot use for the stage is refused whatever the
  setting: an entry for it that is not a pooled stage's, or a measured peak
  of 0 bytes.
- Each worker is capped at ``max(W, (budget - P) / workers)`` of memory
  footprint: a stage limited by cores rather than memory shares the room
  left between its workers.
- Each worker inherits the parent's thread variables (tracker decision
  1.4 · 6, part 5), so it scores with the parent's thread counts. Fewer
  threads per worker can change scored values: in Linux containers on
  7 December 2026 (numpy 2.4.6, OpenBLAS 0.3.31), policyengine-core's
  tax-scale products gave different bytes at different OpenBLAS thread counts
  on x86_64 (emulated on an arm64 Mac; on arm64 every case matched) for
  vectors of 50,000 entries or more, and Anthony's decision of
  5 December keeps inheritance in that case.

The plan is run metadata (decision 1.1 · 1): :meth:`PooledStagePlan.record`
goes in the run's resource plan (tracker task 1.8 · 4).

The module imports only the standard library, and its planning functions take
the budget and the model as arguments, so Route A's driver and supervisor can
load this file, :mod:`~microcosm.build.host_resources` and
:mod:`~microcosm.build.stage_cost_model` from their files, without numpy, as
``tools/load_host_resources.py`` loads ``host_resources``; the types named
in its signatures are for type checkers only.
:func:`plan_pooled_stages_from_environment`, which reads the machine and the
packaged model itself, and :meth:`PooledStagePlan.pool_settings` import
through the ``microcosm.build`` package.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from microcosm.build.host_resources import ResourceBudget
    from microcosm.build.stage_cost_model import StageCost, StageCostModel
    from microcosm.build.worker_pool import WorkerPoolSettings

__all__ = [
    "AUTO",
    "MARGIN",
    "MEASURED",
    "INTERIM",
    "PLANNER",
    "POOLED_STAGES",
    "POST_EXPORT_SCORING",
    "SERIAL",
    "PlannedPeak",
    "PoolPlanError",
    "PooledStage",
    "PooledStagePlan",
    "plan_pooled_stage",
    "plan_pooled_stages",
    "plan_pooled_stages_from_environment",
    "requested_workers",
]

_GIB: Final = 2**30

#: How far above a measured peak the planner plans it: 25% (Anthony, 7
#: December 2026). Interim figures are planned figures already and get none.
MARGIN: Final = Fraction(1, 4)

#: A stage setting's value for the planner's count, as unset or blank.
AUTO: Final = "auto"
#: A stage setting's value for running the stage in its parent alone.
SERIAL: Final = "serial"
#: :attr:`PooledStagePlan.chosen_by` when the planner chose the count.
PLANNER: Final = "planner"

#: Where a planned peak came from: the cost model's figure plus
#: :data:`MARGIN`, or the stage's interim figure.
MEASURED: Final = "measured"
INTERIM: Final = "interim"

#: The cost model's batch bands (``stage_cost_model.BATCH_BANDS`` and
#: ``SMALL_BATCH_HOUSEHOLDS``, which a test holds these to): batches of up to
#: 2,000 households, and larger batches, a whole-file batch or a size not
#: known.
_SMALL_BATCH_HOUSEHOLDS: Final = 2_000
_SMALL_BATCHES: Final = "up_to_2000"
_LARGE_BATCHES: Final = "over_2000"
_BATCH_BANDS: Final = (_SMALL_BATCHES, _LARGE_BATCHES)

#: The budget's variable, named in a refusal; every command reads it, while
#: not every command takes ``--memory-budget``
#: (``host_resources.MEMORY_BUDGET_VARIABLE``, which a test holds this to).
_MEMORY_BUDGET_VARIABLE: Final = "MICROCOSM_MEMORY_BUDGET"
#: The core limit's option, named in the plan's line
#: (``host_resources.MAX_CORES_OPTION``, which a test holds this to).
_MAX_CORES_OPTION: Final = "--max-cores"
_MEMORY_BUDGET_OPTION: Final = ""  # Interface stub (tracker task 2.6 · 5).
REFUSE: Final = "refuse"
SUPPLIED: Final = "supplied"


class PoolPlanError(ValueError):
    """A stage's setting is not one; the budget or the cost model cannot be
    read; the model's entry for a stage is not a pooled stage's or records a
    peak of 0 bytes; or a stage's parent and one worker do not fit within the
    budget and its setting does not say to run anyway."""


def _gib(count: int | float) -> str:
    return f"{count / _GIB:.2f} GiB"


def _margin() -> str:
    return f"{float(MARGIN) * 100:g}%"


def _batch_band(maximum_batch_size: int | None) -> str:
    """The cost model's batch band of batches of up to ``maximum_batch_size``
    households, as ``stage_cost_model.batch_band`` reads it."""
    if (
        maximum_batch_size is not None
        and 0 < int(maximum_batch_size) <= _SMALL_BATCH_HOUSEHOLDS
    ):
        return _SMALL_BATCHES
    return _LARGE_BATCHES


# --------------------------------------------------------------------------- #
# The pooled stages                                                            #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PooledStage:
    """A stage that runs its units in the worker pool, and what the planner
    needs to know of it.

    Attributes:
        name: The stage's ID in the cost model.
        pipeline: The telemetry pipeline whose figures the planner reads.
        run_kind: The telemetry run kind whose figures the planner reads.
        description: The stage in a sentence, such as ``post-export
            scoring``.
        workers_setting: The environment variable an operator sets to
            ``auto`` (or leaves unset or blank) for the planner's count, a
            positive whole number for that many workers, or ``serial`` to run
            the stage in its parent alone.
        max_units_per_worker: Units a worker runs before a fresh worker takes
            its place; ``None`` keeps each worker for the whole run.
        interim_parent_peak_bytes: The parent's planned peak while no run has
            measured it.
        interim_worker_peak_bytes: One worker's planned peak while no run has
            measured it, for each batch band (``up_to_2000`` and
            ``over_2000``).
        interim_source: Where the interim figures come from.
        measured_parent_peak: What the cost model's measured parent peak
            covers, when it covers more than the parent's footprint while the
            workers run; the printed plan and a refusal say so beside a
            measured figure. ``None`` when it covers only that.
    """

    name: str
    pipeline: str
    run_kind: str
    description: str
    workers_setting: str
    max_units_per_worker: int | None
    interim_parent_peak_bytes: int
    interim_worker_peak_bytes: Mapping[str, int]
    interim_source: str
    measured_parent_peak: str | None = None
    plans_at_stage_start: bool = False
    without_room: str = REFUSE
    unit_name: str = "unit"
    setting_counts: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "name",
            "pipeline",
            "run_kind",
            "description",
            "workers_setting",
            "interim_source",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"A pooled stage's {name} must be text.")
        covers = self.measured_parent_peak
        if covers is not None and (not isinstance(covers, str) or not covers):
            raise ValueError(
                f"Pooled stage {self.name!r}: measured_parent_peak must be text "
                f"or None, got {covers!r}."
            )
        interim = dict(self.interim_worker_peak_bytes)
        if set(interim) != set(_BATCH_BANDS):
            raise ValueError(
                f"Pooled stage {self.name!r} needs an interim worker peak for "
                f"each batch band {_BATCH_BANDS}, got {sorted(interim)}."
            )
        for label, value in (
            ("interim_parent_peak_bytes", self.interim_parent_peak_bytes),
            *((f"interim worker peak ({band})", interim[band]) for band in interim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"Pooled stage {self.name!r}: {label} must be a positive "
                    f"whole number of bytes, got {value!r}."
                )
        units = self.max_units_per_worker
        if units is not None and (
            isinstance(units, bool) or not isinstance(units, int) or units <= 0
        ):
            raise ValueError(
                f"Pooled stage {self.name!r}: max_units_per_worker must be a "
                f"positive whole number or None, got {units!r}."
            )
        object.__setattr__(self, "interim_worker_peak_bytes", interim)


#: Certification's post-export scoring: the certifying process scores every
#: baseline pass itself and the pool's workers score the reform passes
#: (tracker task 1.4 · 7). Its interim figures are tracker decision 1.4 · 6's
#: as Anthony amended them on 30 November and 1 December 2026: in the export
#: probe at 5,000-household batches the certifying process was at 4.05 GiB
#: when the workers started and one reform pass reached 5.93 GiB in a worker;
#: at 2,000-household batches, which Route A's builds use, a worker reached up
#: to 4.7 GiB. A worker is replaced after two units, each one reformed
#: simulation's passes. The interim 6 GiB for the certifying process is its
#: footprint while the workers run. The cost model's measured figure for it
#: (``main_process_peak``) is its largest peak over the post-export stages,
#: its baseline passes included, which run before the workers start; the
#: planner adds that larger figure to the workers' peaks (Anthony, 8 December
#: 2026), which can plan fewer workers than fit but never more. Reporting its
#: peak while the workers run is microcosm#1968.
POST_EXPORT_SCORING: Final = PooledStage(
    name="post_export_scoring",
    pipeline="us_fiscal_refresh",
    run_kind="certification",
    description="post-export scoring",
    workers_setting="MICROCOSM_POST_EXPORT_WORKERS",
    max_units_per_worker=2,
    interim_parent_peak_bytes=6 * _GIB,
    interim_worker_peak_bytes={_SMALL_BATCHES: 6 * _GIB, _LARGE_BATCHES: 8 * _GIB},
    interim_source=(
        "tracker decision 1.4 · 6, as Anthony amended it on 30 November and "
        "1 December 2026"
    ),
    measured_parent_peak=(
        "its largest peak over the post-export stages, baseline passes "
        "included, which run before the workers start, so it can be above "
        "this process's footprint while they run"
    ),
)

#: Every pooled stage the planner plans, by name.
POOLED_STAGES: Final[Mapping[str, PooledStage]] = {
    stage.name: stage for stage in (POST_EXPORT_SCORING,)
}

# Interface stubs (tracker task 2.6 · 5).
TARGET_COMPILATION: Final = PooledStage(
    name="pooled_target_compilation",
    pipeline="us_fiscal_refresh",
    run_kind="release",
    description="target compilation",
    workers_setting="MICROCOSM_BUILD_ENGINE_WORKERS",
    max_units_per_worker=None,
    interim_parent_peak_bytes=6 * _GIB,
    interim_worker_peak_bytes=POST_EXPORT_SCORING.interim_worker_peak_bytes,
    interim_source="an interface stub",
)
INPUT_RUN_STAGES: Final[Mapping[str, PooledStage]] = {
    name: TARGET_COMPILATION
    for name in (
        "december_ssi_amounts",
        "aca_source_inputs",
        "medicaid_eligibility",
        "snap_eligibility",
        "other_health_insurance_premiums",
    )
}
STAGES_PLANNED_WHEN_THEY_START: Final[Mapping[str, PooledStage]] = {
    TARGET_COMPILATION.name: TARGET_COMPILATION
}


@dataclass(frozen=True)
class ParentAtStart:
    """Interface stub (tracker task 2.6 · 5)."""

    footprint_bytes: int | None
    reserved: tuple[tuple[str, int], ...] = ()

    @property
    def bytes(self) -> int | None:
        return None


# --------------------------------------------------------------------------- #
# The figures                                                                  #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PlannedPeak:
    """One planned peak, and where it came from.

    Attributes:
        bytes: The peak the plan uses.
        source: :data:`MEASURED` (the cost model's figure plus
            :data:`MARGIN`) or :data:`INTERIM` (the stage's interim figure).
        measured_bytes: The cost model's figure; ``None`` for an interim one.
        run_id: The run the figure came from; ``None`` for an interim one.
        measure: How the run measured it (``footprint`` or ``rss``); ``None``
            for an interim one.
        sample_fraction: The sample fraction of the entry the figure came
            from; ``None`` for an interim one.
        reason: Why an interim figure is used: the model's reason, or that no
            reading measured the figure; ``None`` for a measured one.
    """

    bytes: int
    source: str
    measured_bytes: int | None = None
    run_id: str | None = None
    measure: str | None = None
    sample_fraction: float | None = None
    reason: str | None = None

    def record(self) -> dict[str, object]:
        return {
            "bytes": self.bytes,
            "source": self.source,
            "measured_bytes": self.measured_bytes,
            "run_id": self.run_id,
            "measure": self.measure,
            "sample_fraction": self.sample_fraction,
            "reason": self.reason,
        }


def _with_margin(measured: int) -> int:
    """``measured`` planned :data:`MARGIN` above it, rounded up to a byte."""
    return math.ceil(measured * (1 + MARGIN))


def _entries(
    model: StageCostModel,
    stage: PooledStage,
    *,
    sample_fraction: float,
    maximum_batch_size: int | None,
) -> list[StageCost]:
    """The model's entries the stage's figures are read from, in order: the
    run's sample fraction's, then the full-size entry for a sample run. Either
    may be missing; a stage the model has no entry for is planned with its
    interim figures. An entry that is not a pooled stage's is refused."""
    entries = []
    for fraction in dict.fromkeys((float(sample_fraction), 1.0)):
        entry = model.find(
            stage.pipeline,
            stage.name,
            run_kind=stage.run_kind,
            sample_fraction=fraction,
            maximum_batch_size=maximum_batch_size,
        )
        if entry is not None:
            if not entry.pooled or entry.key.batch_band not in _BATCH_BANDS:
                raise PoolPlanError(
                    f"The cost model's entry for {stage.description} "
                    f"({entry.key.describe()}) is not a pooled stage's."
                )
            entries.append(entry)
    return entries


def _searched(stage: PooledStage, sample_fraction: float, band: str) -> str:
    """The model's key for ``stage`` at ``sample_fraction`` and ``band``, as
    :meth:`microcosm.build.stage_cost_model.StageKey.describe` writes it."""
    words = [stage.pipeline, stage.run_kind, stage.name]
    if sample_fraction != 1.0:
        words.append(f"sample {sample_fraction:g}")
    words.append(f"batches {band}")
    return " ".join(words)


def _planned_peak(
    stage: PooledStage,
    entries: list[StageCost],
    figure: str,
    interim_bytes: int,
    *,
    sample_fraction: float,
    band: str,
) -> PlannedPeak:
    """The first of ``entries`` that measured ``figure``, plus :data:`MARGIN`;
    otherwise the interim figure, with the reason: the last entry's reason it
    is unmeasured, that no reading measured the figure, or that the model has
    no entry for the stage at ``sample_fraction`` (nor at full size) and
    ``band``. A measured figure of 0 bytes, which no process has, is
    refused."""
    for entry in entries:
        measured = entry.figure(figure)
        if measured is not None:
            value = int(measured.value)
            if value < 1:
                raise PoolPlanError(
                    f"The cost model's entry for {stage.description} "
                    f"({entry.key.describe()}) records a {figure} of 0 bytes "
                    f"from run {measured.run_id}, which no process has."
                )
            return PlannedPeak(
                bytes=_with_margin(value),
                source=MEASURED,
                measured_bytes=value,
                run_id=measured.run_id,
                measure=measured.measure,
                sample_fraction=entry.key.sample_fraction,
            )
    if not entries:
        reason = (
            f"the cost model has no entry for {stage.description} "
            f"({_searched(stage, sample_fraction, band)}"
            f"{'' if sample_fraction == 1.0 else ', nor at full size'})"
        )
    else:
        last = entries[-1]
        reason = last.unmeasured or (
            f"no reading of {last.key.describe()} measured its {figure}"
        )
    return PlannedPeak(bytes=interim_bytes, source=INTERIM, reason=reason)


# --------------------------------------------------------------------------- #
# The settings                                                                 #
# --------------------------------------------------------------------------- #


def requested_workers(stage: PooledStage, value: str) -> int | str | None:
    """The stage's setting read: ``None`` for the planner's count (unset,
    blank or ``auto``), :data:`SERIAL`, or a positive count; anything else is
    refused with :class:`PoolPlanError`."""
    if value in ("", AUTO):
        return None
    if value == SERIAL:
        return SERIAL
    if value.isascii() and value.isdigit():
        try:
            count = int(value)
        except ValueError:  # longer than int() will parse
            count = 0
        if count > 0:
            return count
    raise PoolPlanError(
        f"{stage.workers_setting} must be {AUTO}, {SERIAL} or a positive whole "
        f"number of {stage.description} workers, got {value!r}."
    )


# --------------------------------------------------------------------------- #
# The plan                                                                     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PooledStagePlan:
    """How one pooled stage runs on this machine.

    Attributes:
        stage: The stage.
        serial: Run the stage in its parent alone (the setting's ``serial``).
        workers: The most pool workers; ``None`` when serial. A stage starts
            no more workers than it has units.
        chosen_by: :data:`PLANNER`, or ``<setting>=<value>``.
        budget: The machine's memory and cores and the operator's
            ``--memory-budget`` and ``--max-cores``
            (:class:`~microcosm.build.host_resources.ResourceBudget`).
        maximum_batch_size: The largest household batch the stage plans for,
            ``0`` for a whole-file batch, ``None`` when not known.
        sample_fraction: The run's sample fraction (1.0 at full size).
        parent_peak: The parent's planned peak.
        worker_peak: One worker's planned peak.
        memory_cap_bytes: Each worker's memory-footprint cap; ``None`` when
            serial.
        max_units_per_worker: Units a worker runs before it is replaced;
            ``None`` when serial.

    Workers inherit this process's environment, thread variables included.
    """

    stage: PooledStage
    serial: bool
    workers: int | None
    chosen_by: str
    budget: ResourceBudget
    maximum_batch_size: int | None
    sample_fraction: float
    parent_peak: PlannedPeak
    worker_peak: PlannedPeak
    memory_cap_bytes: int | None
    max_units_per_worker: int | None
    reason: str | None = None
    max_units_ahead: int | None = None
    parent_at_start: ParentAtStart | None = None
    units: int | None = None

    @property
    def room_bytes(self) -> int | None:
        return None

    @property
    def total_memory_bytes(self) -> int:
        """The machine's or container's memory."""
        return int(self.budget.total_memory_bytes)

    @property
    def usable_cores(self) -> int:
        """The cores this process may use, before ``--max-cores``."""
        return int(self.budget.usable_cores)

    @property
    def budget_bytes(self) -> int:
        """The memory budget in bytes."""
        return int(self.budget.memory_budget_bytes)

    @property
    def planned_peak_bytes(self) -> int | None:
        """The parent's planned peak plus every worker's; ``None`` when
        serial."""
        if self.workers is None:
            return None
        return self.parent_peak.bytes + self.workers * self.worker_peak.bytes

    def pool_settings(self) -> WorkerPoolSettings | None:
        """The shared pool's settings; ``None`` when serial."""
        if self.serial:
            return None
        from microcosm.build.worker_pool import WorkerPoolSettings

        assert self.workers is not None
        return WorkerPoolSettings(
            workers=self.workers,
            memory_cap_bytes=self.memory_cap_bytes,
            max_units_per_worker=self.max_units_per_worker,
            # New units and worker starts wait while free memory, less what
            # busy workers may still grow by, is below one worker's planned
            # peak (tracker task 2.6 · 3).
            planned_worker_peak_bytes=self.worker_peak.bytes,
        )

    def record(self) -> dict[str, object]:
        """The plan as run metadata: the stage's block of the run's resource
        plan (tracker task 1.8 · 4), which records the machine's memory and
        cores, the memory budget and the core limit once, beside it."""
        return {
            "stage": self.stage.name,
            "mode": SERIAL if self.serial else "pooled",
            "chosen_by": self.chosen_by,
            "workers": self.workers,
            "maximum_batch_size": self.maximum_batch_size,
            "parent_peak_bytes": self.parent_peak.bytes,
            "worker_peak_bytes": self.worker_peak.bytes,
            "planned_peak_bytes": self.planned_peak_bytes,
            "memory_cap_bytes": self.memory_cap_bytes,
            "max_units_per_worker": self.max_units_per_worker,
            "figures": {
                "margin": str(MARGIN),
                "sample_fraction": self.sample_fraction,
                "parent": self.parent_peak.record(),
                "worker": self.worker_peak.record(),
            },
        }

    def _figures(self) -> str:
        sources = {self.parent_peak.source, self.worker_peak.source}
        if sources == {INTERIM}:
            return f"interim figures, {self.stage.interim_source}"
        if sources == {MEASURED}:
            return f"measured figures plus {_margin()}"
        measured = "parent" if self.parent_peak.source == MEASURED else "worker"
        return (
            f"the {measured}'s measured figure plus {_margin()}, "
            f"the other interim, {self.stage.interim_source}"
        )

    def describe(self) -> str:
        """The line a command prints when it plans the stage."""
        title = self.stage.description[:1].upper() + self.stage.description[1:]
        cores = f"{self.usable_cores} usable core(s)"
        if self.budget.max_cores is not None:
            cores += f", {_MAX_CORES_OPTION} {self.budget.max_cores}"
        machine = f"{cores}, {_gib(self.total_memory_bytes)} of memory"
        if self.serial:
            return f"{title} runs in this process alone ({self.chosen_by}; {machine})."
        planned, budget = self.planned_peak_bytes, self.budget_bytes
        assert planned is not None
        against = "above" if planned > budget else "within"
        batches = self.maximum_batch_size
        if batches is None:
            batch_size = "batch size not known"
        elif batches == 0:
            batch_size = "one batch of the whole file"
        else:
            batch_size = f"batches of up to {batches:,} households"
        return (
            f"{title}: up to {self.workers} pool worker"
            f"{'' if self.workers == 1 else 's'} ({self.chosen_by}; {machine}). "
            f"Planned peak {_gib(planned)} ({_gib(self.parent_peak.bytes)} for "
            f"this process, {_gib(self.worker_peak.bytes)} per worker for "
            f"{batch_size}; {self._figures()}), {against} the budget of "
            f"{_gib(budget)} ({self.budget.memory_budget.describe()})."
            f"{_parent_note(self.stage, self.parent_peak)} Each "
            f"worker is capped at {_gib(self.memory_cap_bytes or 0)}, runs with "
            "this process's thread settings"
            + (
                f" and is replaced after {self.max_units_per_worker} units."
                if self.max_units_per_worker is not None
                else "."
            )
            + " New units and worker starts wait while this machine's free "
            "memory, less what busy workers may still grow by to reach "
            f"{_gib(self.worker_peak.bytes)} each, is below "
            f"{_gib(self.worker_peak.bytes)}."
        )


def _peak_text(peak: PlannedPeak) -> str:
    """A planned peak in a refusal: what the run measured and the margin it is
    planned with, or the interim figure."""
    if peak.source == MEASURED and peak.measured_bytes is not None:
        return (
            f"{_gib(peak.bytes)}: {_gib(peak.measured_bytes)} measured plus {_margin()}"
        )
    return f"{_gib(peak.bytes)}, {peak.source}"


def _parent_note(stage: PooledStage, parent: PlannedPeak) -> str:
    """A sentence on what a measured parent peak covers, with a leading
    space; empty for an interim figure or a stage with nothing to say."""
    if parent.source != MEASURED or stage.measured_parent_peak is None:
        return ""
    return f" This process's measured figure is {stage.measured_parent_peak}."


def _refusal(
    stage: PooledStage, budget: ResourceBudget, parent: PlannedPeak, worker: PlannedPeak
) -> str:
    return (
        f"There is no room for {stage.description} on this machine: this "
        f"process ({_peak_text(parent)}) and one pool worker "
        f"({_peak_text(worker)}) need "
        f"{_gib(parent.bytes + worker.bytes)} within the memory budget of "
        f"{_gib(budget.memory_budget_bytes)} "
        f"({budget.memory_budget.describe()}, of "
        f"{_gib(budget.total_memory_bytes)}).{_parent_note(stage, parent)} "
        f"Set {stage.workers_setting} to a "
        f"number of workers, or to {SERIAL} to run it in this process alone, to "
        f"run it anyway, or set a larger {_MEMORY_BUDGET_VARIABLE}."
    )


def plan_pooled_stage(
    stage: PooledStage,
    *,
    budget: ResourceBudget,
    model: StageCostModel,
    environment: Mapping[str, str] = os.environ,
    maximum_batch_size: int | None = None,
    sample_fraction: float = 1.0,
) -> PooledStagePlan:
    """Plan ``stage`` within ``budget`` from ``model``'s figures.

    ``budget`` is a :class:`~microcosm.build.host_resources.ResourceBudget`
    and ``model`` a :class:`~microcosm.build.stage_cost_model.StageCostModel`,
    from the package or loaded from their files. The figures are the
    entry of ``maximum_batch_size``'s batch band at ``sample_fraction``, then
    the full-size entry, then the stage's interim figures, figure by figure.
    ``environment`` gives the stage's setting.

    Raises:
        PoolPlanError: For a setting that is not one, a model entry for the
            stage that is not a pooled stage's, a measured peak of 0 bytes,
            or a parent and one worker that do not fit within the budget when
            the setting names no count and not ``serial``.
    """
    requested = requested_workers(stage, environment.get(stage.workers_setting, ""))
    entries = _entries(
        model,
        stage,
        sample_fraction=sample_fraction,
        maximum_batch_size=maximum_batch_size,
    )
    band = _batch_band(maximum_batch_size)
    searched_key = {"sample_fraction": float(sample_fraction), "band": band}
    parent = _planned_peak(
        stage,
        entries,
        "main_process_peak",
        stage.interim_parent_peak_bytes,
        **searched_key,
    )
    worker = _planned_peak(
        stage,
        entries,
        "worker_peak",
        stage.interim_worker_peak_bytes[band],
        **searched_key,
    )
    common = {
        "stage": stage,
        "budget": budget,
        "maximum_batch_size": maximum_batch_size,
        "sample_fraction": float(sample_fraction),
        "parent_peak": parent,
        "worker_peak": worker,
    }
    if requested == SERIAL:
        return PooledStagePlan(
            serial=True,
            workers=None,
            chosen_by=f"{stage.workers_setting}={SERIAL}",
            memory_cap_bytes=None,
            max_units_per_worker=None,
            **common,
        )
    room = int(budget.memory_budget_bytes) - parent.bytes
    if requested is None:
        memory_term = room // worker.bytes if room > 0 else 0
        if memory_term < 1:
            raise PoolPlanError(_refusal(stage, budget, parent, worker))
        workers = min(max(1, int(budget.cores) - 1), memory_term)
        chosen_by = PLANNER
    else:
        assert isinstance(requested, int)
        workers = requested
        chosen_by = f"{stage.workers_setting}={requested}"
    return PooledStagePlan(
        serial=False,
        workers=workers,
        chosen_by=chosen_by,
        memory_cap_bytes=max(worker.bytes, room // workers),
        max_units_per_worker=stage.max_units_per_worker,
        **common,
    )


def plan_pooled_stages(
    stages: Iterable[PooledStage],
    *,
    budget: ResourceBudget,
    model: StageCostModel,
    environment: Mapping[str, str] = os.environ,
    maximum_batch_size: int | None = None,
    sample_fraction: float = 1.0,
) -> dict[str, PooledStagePlan]:
    """Plan every pooled stage a command will run, when it starts, by name.

    Every stage is planned before any refusal is raised, so one
    :class:`PoolPlanError` names each stage that cannot run, and a command
    that calls this before its first stage refuses before any work.
    """
    plans: dict[str, PooledStagePlan] = {}
    problems: list[str] = []
    for stage in stages:
        try:
            plans[stage.name] = plan_pooled_stage(
                stage,
                budget=budget,
                model=model,
                environment=environment,
                maximum_batch_size=maximum_batch_size,
                sample_fraction=sample_fraction,
            )
        except PoolPlanError as error:
            problems.append(str(error))
    if problems:
        raise PoolPlanError(" ".join(problems))
    return plans


def plan_pooled_stages_from_environment(
    stages: Iterable[PooledStage],
    environment: Mapping[str, str] = os.environ,
    *,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    maximum_batch_size: int | None = None,
    sample_fraction: float = 1.0,
    model: StageCostModel | None = None,
) -> dict[str, PooledStagePlan]:
    """:func:`plan_pooled_stages` with this machine's budget
    (``MICROCOSM_MEMORY_BUDGET`` and ``MICROCOSM_MAX_CORES`` from
    ``environment``) and the packaged cost model, unless ``model`` is given.
    ``total_memory_bytes`` and ``usable_cores`` replace the machine's
    readings, for tests.

    Raises:
        PoolPlanError: As :func:`plan_pooled_stages`, and for a budget setting
            the machine cannot give or a cost model that cannot be read. A
            stage's own setting is read first, so a bad one is named even on a
            machine whose budget cannot be read.
    """
    from microcosm.build import host_resources, stage_cost_model

    stages = tuple(stages)
    for stage in stages:
        requested_workers(stage, environment.get(stage.workers_setting, ""))
    try:
        budget = host_resources.resource_budget(
            environment,
            total_memory_bytes=total_memory_bytes,
            usable_cores=usable_cores,
        )
    except host_resources.HostResourcesError as error:
        raise PoolPlanError(str(error)) from None
    if model is None:
        try:
            model = stage_cost_model.load_stage_cost_model()
        except stage_cost_model.StageCostModelError as error:
            raise PoolPlanError(str(error)) from None
    return plan_pooled_stages(
        stages,
        budget=budget,
        model=model,
        environment=environment,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=sample_fraction,
    )


def plan_pooled_stage_at_start(
    stage: PooledStage,
    *,
    parent: ParentAtStart,
    budget: ResourceBudget,
    model: StageCostModel,
    environment: Mapping[str, str] = os.environ,
    maximum_batch_size: int | None = None,
    sample_fraction: float = 1.0,
    units: int | None = None,
    units_at_once: int | None = None,
) -> PooledStagePlan:
    """Interface stub (tracker task 2.6 · 5): a serial plan."""
    return PooledStagePlan(
        stage=stage,
        serial=True,
        workers=None,
        chosen_by="an interface stub",
        budget=budget,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=float(sample_fraction),
        parent_peak=PlannedPeak(bytes=1, source=SUPPLIED),
        worker_peak=PlannedPeak(bytes=1, source=INTERIM),
        memory_cap_bytes=None,
        max_units_per_worker=None,
        reason="an interface stub",
    )


def plan_pooled_stage_at_start_from_environment(
    stage: PooledStage,
    environment: Mapping[str, str] = os.environ,
    *,
    parent: ParentAtStart,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    maximum_batch_size: int | None = None,
    sample_fraction: float = 1.0,
    model: StageCostModel | None = None,
    units: int | None = None,
    units_at_once: int | None = None,
) -> PooledStagePlan:
    """Interface stub (tracker task 2.6 · 5)."""
    from microcosm.build import host_resources

    requested_workers(stage, environment.get(stage.workers_setting, ""))
    try:
        budget = host_resources.resource_budget(
            environment,
            total_memory_bytes=total_memory_bytes,
            usable_cores=usable_cores,
        )
    except host_resources.HostResourcesError as error:
        raise PoolPlanError(str(error)) from None
    return plan_pooled_stage_at_start(
        stage,
        parent=parent,
        budget=budget,
        model=model,  # type: ignore[arg-type]
        environment=environment,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=sample_fraction,
        units=units,
        units_at_once=units_at_once,
    )
