"""How many workers each pooled stage of a build runs, and each worker's
memory cap (tracker task 2.6 · 2).

A pooled stage runs its units in the shared worker pool
(:mod:`microcosm.build.worker_pool`) beside the process that started the
pool, its parent. The planner plans any pipeline's stage that its caller
gives it (:class:`PooledStage`, which names the stage's pipeline and run
kind), from that stage's entries in the cost model. It sizes the pool from:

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
  ``serial``. For a stage with comparison figures (below), with C their
  processes' figure and W' the larger of W and their worker figure, that
  count is then held to ``max(1, floor((budget - C) / W'))``.
- A stage whose parent and one worker do not fit within the budget is
  refused, unless the setting names a count or ``serial``. A command plans
  every pooled stage it will run when it starts
  (:func:`plan_pooled_stages`), so it refuses before any work.
- A cost model the planner cannot use for the stage is refused whatever the
  setting: an entry for it that is not a pooled stage's, or a measured peak
  of 0 bytes.
- Each worker is capped at ``max(W, (budget - P) / workers)`` of memory
  footprint: a stage limited by cores rather than memory shares the room
  left between its workers. For a stage with comparison figures, the cap is
  ``max(W', min(budget - P, budget - C) / workers)``, for the planner's count
  and for a count set by hand.
- Each worker inherits the parent's thread variables (tracker decision
  1.4 · 6, part 5), so it scores with the parent's thread counts. Fewer
  threads per worker can change scored values: in Linux containers on
  7 December 2026 (numpy 2.4.6, OpenBLAS 0.3.31), policyengine-core's
  tax-scale products gave different bytes at different OpenBLAS thread counts
  on x86_64 (emulated on an arm64 Mac; on arm64 every case matched) for
  vectors of 50,000 entries or more, and Anthony's decision of
  5 December keeps inheritance in that case.

Post-export scoring's plan leaves room for certification's comparison with
the national release (microcosm#2355), which runs later in the same command
on that plan's pool settings, beside two large processes: the certifying
process and the scoring tool's own. Its comparison figures
(:attr:`PooledStage.comparison_processes_peak_bytes` and
:attr:`PooledStage.comparison_worker_peak_bytes`) are measured figures
planned :data:`MARGIN` above them, and for the worker an estimate for Linux
that no run measured, planned as it is. Where the budget less C has no
room for one worker, the planner's count is still one, and the plan's line
gives the comparison's planned peak as above the budget. One post-export
worker's planned peak stays W, for the plan's peak and the pool's
free-memory wait.

The plan is run metadata (decision 1.1 · 1): :meth:`PooledStagePlan.record`
goes in the run's resource plan (tracker task 1.8 · 4).

Some stages plan when they start, not when their command starts
(:attr:`PooledStage.plans_at_stage_start`; tracker task 2.6 · 5, Anthony,
9 December 2026): the release tool's target compilation and its five
population-wide input runs (:data:`STAGES_PLANNED_WHEN_THEY_START`), whose
parent's footprint when they start is known only then. For them
(:func:`plan_pooled_stage_at_start`):

- P is the figure the caller gives (:class:`ParentAtStart`): the parent's
  footprint when the stage starts plus what it sets aside beside it, in
  place of the cost model's figure; W is as above.
- Workers as above, at most ``units_at_once`` under the planner's count, and
  at most ``units`` (the stage's units) whatever the setting; a stage of one
  unit runs in its parent.
- With no room for one worker, or a footprint that cannot be read, a stage
  whose :attr:`PooledStage.without_room` is :data:`SERIAL` runs in its parent
  and the plan says why (:attr:`PooledStagePlan.reason`); one whose value is
  :data:`REFUSE` is refused.
- Each worker is capped at ``max(W, max(budget - P, 0) / workers)``.

They stay out of :data:`POOLED_STAGES`, which Route A plans when each command
starts (tracker task 2.6 · 4). While the cost model holds no pooled reading
for them, their plans are those of the formulas they replace.

The local-area release tool's pools of its ``materialize`` stage
(:data:`LOCAL_AREA_STAGES`, tracker tasks 3.1 · 2 and 3.1 · 5) plan when they
start in the same way: its matrix chunks, and the take-up steps' engine runs,
which the national build's December SSI, Medicaid eligibility, ACA
source-input and SNAP eligibility runs name. They read
``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``, replace a worker after two units, and
with no room for one worker run in the build process. They are kept apart from
:data:`STAGES_PLANNED_WHEN_THEY_START`, which is keyed by name, because the
take-up stages' names are the national input runs'.

The national release build's stages are defined here too:
:data:`POST_EXPORT_SCORING`, certification's post-export scoring;
:data:`TARGET_COMPILATION` and :data:`INPUT_RUN_STAGES`, the release tool's
target compilation and population-wide input runs, which plan when they
start; and :data:`POOLED_STAGES`, the stages its commands plan when they
start. They stay in this file, which Route A loads by itself.

The module imports only the standard library, and its planning functions take
the budget and the model as arguments, so Route A's driver and supervisor can
load this file, :mod:`~microcosm.build.host_resources` and
:mod:`~microcosm.build.stage_cost_model` from their files, without numpy, as
``tools/load_host_resources.py`` loads ``host_resources``; the types named
in its signatures are for type checkers only.
:func:`plan_pooled_stages_from_environment` and
:func:`plan_pooled_stage_at_start_from_environment`, which read the machine
and the packaged model themselves, and :meth:`PooledStagePlan.pool_settings`
import through the ``microcosm.build`` package.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Final, NamedTuple

if TYPE_CHECKING:
    from microcosm.build.host_resources import ResourceBudget
    from microcosm.build.stage_cost_model import StageCost, StageCostModel
    from microcosm.build.worker_pool import WorkerPoolSettings

__all__ = [
    "AUTO",
    "INPUT_RUN_STAGES",
    "INTERIM",
    "LOCAL_AREA_STAGES",
    "MARGIN",
    "MEASURED",
    "PLANNER",
    "POOLED_STAGES",
    "POST_EXPORT_SCORING",
    "REFUSE",
    "SERIAL",
    "STAGES_PLANNED_WHEN_THEY_START",
    "SUPPLIED",
    "TARGET_COMPILATION",
    "ParentAtStart",
    "PlannedPeak",
    "PoolPlanError",
    "PooledStage",
    "PooledStagePlan",
    "plan_pooled_stage",
    "plan_pooled_stage_at_start",
    "plan_pooled_stage_at_start_from_environment",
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
#: A stage setting's value for running the stage in its parent alone, and
#: a :attr:`PooledStage.without_room` that runs it there when no worker fits.
SERIAL: Final = "serial"
#: A :attr:`PooledStage.without_room` that refuses the stage when no worker
#: fits.
REFUSE: Final = "refuse"
#: :attr:`PooledStagePlan.chosen_by` when the planner chose the count.
PLANNER: Final = "planner"

#: Where a planned peak came from: the cost model's figure plus
#: :data:`MARGIN`, or the stage's interim figure.
MEASURED: Final = "measured"
INTERIM: Final = "interim"
#: Where the parent's planned peak came from for a stage that plans when it
#: starts: the figure its caller gave (:class:`ParentAtStart`).
SUPPLIED: Final = "supplied"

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
#: The budget's option, named where a stage that plans when it starts runs in
#: its parent: the release tool, which runs those stages, takes it
#: (``host_resources.MEMORY_BUDGET_OPTION``, which a test holds this to).
_MEMORY_BUDGET_OPTION: Final = "--memory-budget"


class PoolPlanError(ValueError):
    """A stage's setting is not one; the budget or the cost model cannot be
    read; the model's entry for a stage is not a pooled stage's or records a
    peak of 0 bytes; or a stage's parent and one worker do not fit within the
    budget and its setting does not say to run anyway."""


def _gib(count: int | float) -> str:
    return f"{count / _GIB:.2f} GiB"


def _margin() -> str:
    return f"{float(MARGIN) * 100:g}%"


def _with_margin(measured: int) -> int:
    """``measured`` planned :data:`MARGIN` above it, rounded up to a byte."""
    return math.ceil(measured * (1 + MARGIN))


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
            measured it; ``None`` for a stage that plans when it starts, whose
            caller gives the parent's figure.
        interim_worker_peak_bytes: One worker's planned peak while no run has
            measured it, for each batch band (``up_to_2000`` and
            ``over_2000``).
        interim_source: Where the interim figures come from.
        measured_parent_peak: What the cost model's measured parent peak
            covers, when it covers more than the parent's footprint while the
            workers run; the printed plan and a refusal say so beside a
            measured figure. ``None`` when it covers only that.
        plans_at_stage_start: The stage plans when it starts
            (:func:`plan_pooled_stage_at_start`), from its parent's figure
            then, not when its command starts.
        without_room: With no room for one worker, or a parent footprint
            that cannot be read, under the planner's count: :data:`REFUSE`
            the stage, or run it in its parent (:data:`SERIAL`).
        unit_name: What one of the stage's units is, such as ``household
            batch``, where a plan of one unit says why it runs in its parent.
        setting_counts: What a count in :attr:`workers_setting` counts, where
            a setting that is not one is refused, when several stages share
            the setting; ``None`` for ``<description> workers``.
        comparison_processes_peak_bytes: The planned peak, together, of the
            two large processes of certification's comparison with the
            national release: the certifying process and the scoring tool's
            own (microcosm#2355). The comparison runs later in the same
            command on this stage's pool settings
            (``_comparison_worker_options`` in
            ``tools/build_us_fiscal_refresh_release.py``), so the plan holds
            its count and each worker's cap to the room beside these
            processes. ``None`` for a stage whose pool settings no comparison
            runs on; given together with
            :attr:`comparison_worker_peak_bytes`, and never for a stage that
            plans when it starts.
        comparison_worker_peak_bytes: One comparison worker's planned peak.
            The plan counts and caps the workers at the larger of it and this
            stage's own worker figure. ``None`` with
            :attr:`comparison_processes_peak_bytes`.
    """

    name: str
    pipeline: str
    run_kind: str
    description: str
    workers_setting: str
    max_units_per_worker: int | None
    interim_parent_peak_bytes: int | None
    interim_worker_peak_bytes: Mapping[str, int]
    interim_source: str
    measured_parent_peak: str | None = None
    plans_at_stage_start: bool = False
    without_room: str = REFUSE
    unit_name: str = "unit"
    setting_counts: str | None = None
    comparison_processes_peak_bytes: int | None = None
    comparison_worker_peak_bytes: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "name",
            "pipeline",
            "run_kind",
            "description",
            "workers_setting",
            "interim_source",
            "unit_name",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"A pooled stage's {name} must be text.")
        for name in ("measured_parent_peak", "setting_counts"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(
                    f"Pooled stage {self.name!r}: {name} must be text or None, "
                    f"got {value!r}."
                )
        if not isinstance(self.plans_at_stage_start, bool):
            raise ValueError(
                f"Pooled stage {self.name!r}: plans_at_stage_start must be true "
                f"or false, got {self.plans_at_stage_start!r}."
            )
        if self.without_room not in (REFUSE, SERIAL):
            raise ValueError(
                f"Pooled stage {self.name!r}: without_room must be {REFUSE!r} or "
                f"{SERIAL!r}, got {self.without_room!r}."
            )
        if self.plans_at_stage_start != (self.interim_parent_peak_bytes is None):
            raise ValueError(
                f"Pooled stage {self.name!r}: a stage that plans when it starts "
                "takes its parent's figure from its caller and has no interim "
                "parent figure; any other stage needs one."
            )
        interim = dict(self.interim_worker_peak_bytes)
        if set(interim) != set(_BATCH_BANDS):
            raise ValueError(
                f"Pooled stage {self.name!r} needs an interim worker peak for "
                f"each batch band {_BATCH_BANDS}, got {sorted(interim)}."
            )
        parent = (
            ()
            if self.interim_parent_peak_bytes is None
            else (("interim_parent_peak_bytes", self.interim_parent_peak_bytes),)
        )
        for label, value in (
            *parent,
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
        comparison = (
            ("comparison_processes_peak_bytes", self.comparison_processes_peak_bytes),
            ("comparison_worker_peak_bytes", self.comparison_worker_peak_bytes),
        )
        given = [value is not None for _, value in comparison]
        if any(given):
            if not all(given):
                raise ValueError(
                    f"Pooled stage {self.name!r}: comparison_processes_peak_bytes "
                    "and comparison_worker_peak_bytes are given together or not "
                    "at all."
                )
            if self.plans_at_stage_start:
                raise ValueError(
                    f"Pooled stage {self.name!r} plans when it starts and takes "
                    "no comparison figures."
                )
            for label, value in comparison:
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(
                        f"Pooled stage {self.name!r}: {label} must be a positive "
                        f"whole number of bytes, got {value!r}."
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
#:
#: Certification's comparison with the national release runs later in the
#: same command on this plan's pool settings (``_comparison_worker_options``
#: in ``tools/build_us_fiscal_refresh_release.py``), beside two large
#: processes, the certifying process and the scoring tool's own, so the plan
#: counts them beside its workers (microcosm#2355). Both comparison figures
#: come from
#: 2,000-household batches, and each GiB figure is written out to the nearest
#: byte:
#:
#: - Its processes: 9,019,431,322 bytes, the 8.4 GiB that the certifying
#:   process and the scoring tool held together beside the comparison's
#:   workers in the certification of 16 December 2026 of a dense build of
#:   345,942 households (issue #2355; the release build rule's "Workers for
#:   the comparison"), planned :data:`MARGIN` above it: 11,274,289,153 bytes
#:   (10.50 GiB).
#: - One of its workers: 3,951,369,912 bytes, the 3.68 GiB that a comparison
#:   worker reached on 5 December 2026, on macOS, scoring two 2,000-household
#:   slices of the national release's current build of 57,240 households,
#:   which every certification's comparison scores (``23e3fe79d``; the
#:   release build rule's "Measured worker memory"), planned :data:`MARGIN`
#:   above it; plus 751,619,277 bytes, the 0.7 GiB that a Linux worker may
#:   need beyond a Mac's reading, an estimate that no run measured, planned
#:   as it is ("Worker counts on Linux"): 5,690,831,667 bytes (5.30 GiB).
#:
#: A sparse build's certification, which Route A runs, is planned with these
#: figures too: no run has measured its own. A sparse build's certification
#: must not replace them: these two constants plan every certification,
#: dense or sparse, so figures from a smaller sparse build would plan a dense
#: build's comparison with too little room.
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
    comparison_processes_peak_bytes=_with_margin(9_019_431_322),
    comparison_worker_peak_bytes=_with_margin(3_951_369_912) + 751_619_277,
)

#: Every pooled stage the planner plans, by name.
POOLED_STAGES: Final[Mapping[str, PooledStage]] = {
    stage.name: stage for stage in (POST_EXPORT_SCORING,)
}

#: Where the interim worker figures of the stages that plan when they start
#: come from.
_STAGE_START_INTERIM_SOURCE: Final = (
    "post-export scoring's interim worker figures (tracker decision 1.4 · 6, "
    "as Anthony amended it on 30 November and 1 December 2026), until a build "
    "measures the stage's own (Anthony, 7 December 2026)"
)


def _stage_planned_when_it_starts(
    name: str, description: str, unit_name: str
) -> PooledStage:
    """A stage of the release tool that runs policyengine-us over household
    batches in the pool and plans when it starts. Its workers are replaced
    only when over their cap (Anthony, 5 December 2026); with no room for
    one worker it runs in the build process, as it did before it had a pool;
    it reads the setting every such stage shares (Anthony, 7 December 2026)."""
    return PooledStage(
        name=name,
        pipeline="us_fiscal_refresh",
        run_kind="release",
        description=description,
        workers_setting="MICROCOSM_BUILD_ENGINE_WORKERS",
        max_units_per_worker=None,
        interim_parent_peak_bytes=None,
        interim_worker_peak_bytes=POST_EXPORT_SCORING.interim_worker_peak_bytes,
        interim_source=_STAGE_START_INTERIM_SOURCE,
        plans_at_stage_start=True,
        without_room=SERIAL,
        unit_name=unit_name,
        setting_counts="pool workers for the build's policyengine-us runs",
    )


#: The release tool's target compilation and its export audit's
#: (``microcosm.build.us_runtime.target_compilation_pool``, tracker task
#: 2.3 · 1). The cost model's ``target_compilation`` entry is the release
#: stage's whole, read from its telemetry stage (which holds the pool's
#: workers when it ran one); this one is the pool's.
TARGET_COMPILATION: Final = _stage_planned_when_it_starts(
    "pooled_target_compilation", "target compilation", "unit"
)

#: The release tool's population-wide input runs
#: (``microcosm.build.us_runtime.input_run_pool``, tracker task 2.3 · 2), by
#: run name, the name each run's record has; a whole-frame rerun after
#: calibration plans as its run.
INPUT_RUN_STAGES: Final[Mapping[str, PooledStage]] = {
    stage.name: stage
    for stage in (
        _stage_planned_when_it_starts(
            "december_ssi_amounts", "the December SSI run", "household batch"
        ),
        _stage_planned_when_it_starts(
            "aca_source_inputs", "the ACA source-input run", "household batch"
        ),
        _stage_planned_when_it_starts(
            "medicaid_eligibility", "the Medicaid eligibility run", "household batch"
        ),
        _stage_planned_when_it_starts(
            "snap_eligibility", "the SNAP eligibility run", "household batch"
        ),
        _stage_planned_when_it_starts(
            "other_health_insurance_premiums",
            "the other-health-insurance premium run",
            "household batch",
        ),
    )
}

#: Every stage that plans when it starts, by name. Route A's supervisor plans
#: :data:`POOLED_STAGES` when each command starts (tracker task 2.6 · 4), so
#: these are kept apart from them.
STAGES_PLANNED_WHEN_THEY_START: Final[Mapping[str, PooledStage]] = {
    TARGET_COMPILATION.name: TARGET_COMPILATION,
    **INPUT_RUN_STAGES,
}


def _local_area_stage(
    name: str,
    description: str,
    unit_name: str,
    *,
    interim_worker_peak_bytes: Mapping[str, int],
    interim_source: str,
) -> PooledStage:
    """A pool of the local-area release tool's ``materialize`` stage
    (``tools/build_us_acs_local_release.py``), which plans when it starts
    (tracker task 3.1 · 2). A worker is replaced after two units, as the
    stage's own plans did before the shared planner; with no room for one
    worker the pool's units run in the build process, as they did before the
    pool; they share ``MICROCOSM_LOCAL_MATERIALIZE_WORKERS``."""
    return PooledStage(
        name=name,
        pipeline="us_acs_local_release",
        run_kind="build",
        description=description,
        workers_setting="MICROCOSM_LOCAL_MATERIALIZE_WORKERS",
        max_units_per_worker=POST_EXPORT_SCORING.max_units_per_worker,
        interim_parent_peak_bytes=None,
        interim_worker_peak_bytes=interim_worker_peak_bytes,
        interim_source=interim_source,
        plans_at_stage_start=True,
        without_room=SERIAL,
        unit_name=unit_name,
        setting_counts="materialize workers",
    )


#: The take-up runs' interim worker figures, until a build measures them:
#: 6 GiB for batches of up to 2,000 households and 16 GiB above (tracker task
#: 3.1 · 2). The take-up step's plan before the shared planner planned 16 GiB
#: for runs of more than 5,000 households, twice post-export scoring's
#: measured 5,000-household figure (Anthony, 7 December 2026), and 8 GiB from
#: 2,001 to 5,000; the cost model keeps two batch bands, so the planner keeps
#: two figures. The ACA step's runs take the same figures (tracker task
#: 3.1 · 5).
_LOCAL_TAKE_UP_WORKER_PEAK_BYTES: Final = {
    _SMALL_BATCHES: 6 * _GIB,
    _LARGE_BATCHES: 16 * _GIB,
}

_LOCAL_TAKE_UP_INTERIM_SOURCE: Final = (
    "6 GiB for batches of up to 2,000 households and 16 GiB above (tracker task "
    "3.1 · 2), until a build measures the stage's own"
)

#: The local-area release tool's pools, by stage name: ``materialize``'s
#: matrix chunks, then the take-up steps' engine runs (the SSI and Medicaid
#: step's, since tracker task 3.1 · 5 the ACA step's, and the SNAP step's,
#: microcosm#1712 part B), which the national build's runs of the same pass
#: name. Kept apart from :data:`STAGES_PLANNED_WHEN_THEY_START`, which holds
#: those names for the national runs, and from :data:`POOLED_STAGES`.
LOCAL_AREA_STAGES: Final[Mapping[str, PooledStage]] = {
    stage.name: stage
    for stage in (
        _local_area_stage(
            "materialize_chunks",
            "the materialize stage's engine pass",
            "household chunk",
            interim_worker_peak_bytes=POST_EXPORT_SCORING.interim_worker_peak_bytes,
            interim_source=(
                "post-export scoring's interim worker figures, as the chunk plan "
                "before the shared planner used them, until a build measures "
                "the stage's own"
            ),
        ),
        _local_area_stage(
            "december_ssi_amounts",
            "the local-area December SSI run",
            "household batch",
            interim_worker_peak_bytes=_LOCAL_TAKE_UP_WORKER_PEAK_BYTES,
            interim_source=_LOCAL_TAKE_UP_INTERIM_SOURCE,
        ),
        _local_area_stage(
            "medicaid_eligibility",
            "the local-area Medicaid eligibility run",
            "household batch",
            interim_worker_peak_bytes=_LOCAL_TAKE_UP_WORKER_PEAK_BYTES,
            interim_source=_LOCAL_TAKE_UP_INTERIM_SOURCE,
        ),
        _local_area_stage(
            "aca_source_inputs",
            "the local-area ACA source-input run",
            "household batch",
            interim_worker_peak_bytes=_LOCAL_TAKE_UP_WORKER_PEAK_BYTES,
            interim_source=_LOCAL_TAKE_UP_INTERIM_SOURCE,
        ),
        _local_area_stage(
            "snap_eligibility",
            "the local-area SNAP eligibility run",
            "household batch",
            interim_worker_peak_bytes=_LOCAL_TAKE_UP_WORKER_PEAK_BYTES,
            interim_source=_LOCAL_TAKE_UP_INTERIM_SOURCE,
        ),
    )
}


@dataclass(frozen=True)
class ParentAtStart:
    """The parent's planned peak for a stage that plans when it starts: its
    memory footprint then, and what it sets aside beside it while the
    workers run.

    Attributes:
        footprint_bytes: The parent's memory footprint when the stage starts
            (``process_memory_bytes``); ``None`` where it cannot be read.
        reserved: What the parent adds to its footprint while the workers
            run, as ``(what it is for, bytes)`` pairs, such as target
            compilation's target rows.
    """

    footprint_bytes: int | None
    reserved: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        footprint = self.footprint_bytes
        if footprint is not None and (
            isinstance(footprint, bool)
            or not isinstance(footprint, int)
            or footprint < 0
        ):
            raise ValueError(
                "A parent's footprint is a whole number of bytes, at least 0, or "
                f"None, got {footprint!r}."
            )
        reserved = tuple(tuple(part) for part in self.reserved)
        for part in reserved:
            if (
                len(part) != 2
                or not isinstance(part[0], str)
                or not part[0]
                or isinstance(part[1], bool)
                or not isinstance(part[1], int)
                or part[1] < 0
            ):
                raise ValueError(
                    "Each part a parent sets aside is (text, a whole number of "
                    f"bytes at least 0), got {part!r}."
                )
        object.__setattr__(self, "reserved", reserved)

    @property
    def bytes(self) -> int | None:
        """The footprint plus every part set aside; ``None`` when the
        footprint cannot be read."""
        if self.footprint_bytes is None:
            return None
        return self.footprint_bytes + sum(size for _, size in self.reserved)

    def describe(self) -> str:
        """The parts, for a sentence: ``this process's footprint 20.00 GiB,
        1.00 GiB for the target rows and 1.00 GiB for results waiting``."""
        assert self.footprint_bytes is not None
        parts = [f"this process's footprint {_gib(self.footprint_bytes)}"]
        parts += [f"{_gib(size)} for {label}" for label, size in self.reserved]
        if len(parts) == 1:
            return parts[0]
        return f"{', '.join(parts[:-1])} and {parts[-1]}"

    def record(self) -> dict[str, object]:
        return {
            "footprint_bytes": self.footprint_bytes,
            "reserved_bytes": dict(self.reserved),
            "bytes": self.bytes,
        }


# --------------------------------------------------------------------------- #
# The figures                                                                  #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PlannedPeak:
    """One planned peak, and where it came from.

    Attributes:
        bytes: The peak the plan uses.
        source: :data:`MEASURED` (the cost model's figure plus
            :data:`MARGIN`), :data:`INTERIM` (the stage's interim figure) or,
            for the parent of a stage that plans when it starts,
            :data:`SUPPLIED` (its caller's figure, :class:`ParentAtStart`).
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


class _ComparisonFigures(NamedTuple):
    """The comparison's figures a plan uses (microcosm#2355)."""

    #: Its two large processes' planned peak together (C).
    processes_peak_bytes: int
    #: The worker figure for the count and the caps (W'): the larger of the
    #: stage's planned worker peak and the comparison's own worker figure.
    worker_peak_bytes: int


def _comparison_figures(
    stage: PooledStage, worker: PlannedPeak
) -> _ComparisonFigures | None:
    """The comparison's figures a plan of ``stage`` with planned worker peak
    ``worker`` uses; ``None`` for a stage without them."""
    processes = stage.comparison_processes_peak_bytes
    comparison_worker = stage.comparison_worker_peak_bytes
    if processes is None or comparison_worker is None:
        return None
    return _ComparisonFigures(
        processes_peak_bytes=processes,
        worker_peak_bytes=max(worker.bytes, comparison_worker),
    )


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
    counts = stage.setting_counts or f"{stage.description} workers"
    raise PoolPlanError(
        f"{stage.workers_setting} must be {AUTO}, {SERIAL} or a positive whole "
        f"number of {counts}, got {value!r}."
    )


# --------------------------------------------------------------------------- #
# The plan                                                                     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PooledStagePlan:
    """How one pooled stage runs on this machine.

    Attributes:
        stage: The stage.
        serial: Run the stage in its parent alone: the setting's
            ``serial``, or, for a stage that plans when it starts, one unit,
            or no room for one worker under the planner's count
            (:attr:`reason`).
        workers: The most pool workers; ``None`` when serial. A stage starts
            no more workers than it has units.
        chosen_by: :data:`PLANNER`, or ``<setting>=<value>``.
        budget: The machine's memory and cores and the operator's
            ``--memory-budget`` and ``--max-cores``
            (:class:`~microcosm.build.host_resources.ResourceBudget`).
        maximum_batch_size: The largest household batch the stage plans for,
            ``0`` for a whole-file batch, ``None`` when not known.
        sample_fraction: The run's sample fraction (1.0 at full size).
        parent_peak: The parent's planned peak; ``None`` for a stage that
            plans when it starts whose parent's footprint cannot be read.
        worker_peak: One of this stage's workers' planned peak, for the
            plan's peak and the pool's free-memory wait. For a stage with
            comparison figures, the count and the caps use the larger of it
            and the comparison's worker figure, which :meth:`record` holds
            under ``comparison``.
        memory_cap_bytes: Each worker's memory-footprint cap; ``None`` when
            serial.
        max_units_per_worker: Units a worker runs before it is replaced;
            ``None`` when serial.
        reason: Why a stage that plans when it starts runs in its parent
            when its setting did not say ``serial``; ``None`` otherwise.
        max_units_ahead: The most units running or waiting with a result at
            once; ``None`` for no limit, or when serial.
        parent_at_start: The parent's figure a stage that plans when it
            starts was planned from; ``None`` for the other stages.
        units: The stage's units, when its caller gave them; ``None``
            otherwise.

    Workers inherit this process's environment, thread variables included.
    """

    stage: PooledStage
    serial: bool
    workers: int | None
    chosen_by: str
    budget: ResourceBudget
    maximum_batch_size: int | None
    sample_fraction: float
    parent_peak: PlannedPeak | None
    worker_peak: PlannedPeak
    memory_cap_bytes: int | None
    max_units_per_worker: int | None
    reason: str | None = None
    max_units_ahead: int | None = None
    parent_at_start: ParentAtStart | None = None
    units: int | None = None

    @property
    def room_bytes(self) -> int | None:
        """The budget less the parent's planned peak (below 0 when the
        parent is over it); ``None`` when the parent's footprint cannot be
        read."""
        if self.parent_peak is None:
            return None
        return self.budget_bytes - self.parent_peak.bytes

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
        serial or when the parent's footprint cannot be read."""
        if self.workers is None or self.parent_peak is None:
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
            max_units_ahead=self.max_units_ahead,
            # New units and worker starts wait while free memory, less what
            # busy workers may still grow by, is below one worker's planned
            # peak (tracker task 2.6 · 3).
            planned_worker_peak_bytes=self.worker_peak.bytes,
        )

    def record(self) -> dict[str, object]:
        """The plan as run metadata: the stage's block of the run's resource
        plan (tracker task 1.8 · 4), which records the machine's memory and
        cores, the memory budget and the core limit once, beside it. A
        stage that plans when it starts records its own run's figures in its
        stage's record, so its plan also records why it runs in its parent,
        its units, the units at once, the parent's figure, the room and the
        budget. A pooled plan of a stage with comparison figures records
        them under ``comparison``: the processes' planned peak, and the
        worker figure the count and the caps used."""
        record: dict[str, object] = {
            "stage": self.stage.name,
            "mode": SERIAL if self.serial else "pooled",
            "chosen_by": self.chosen_by,
            "workers": self.workers,
            "maximum_batch_size": self.maximum_batch_size,
            "parent_peak_bytes": (
                None if self.parent_peak is None else self.parent_peak.bytes
            ),
            "worker_peak_bytes": self.worker_peak.bytes,
            "planned_peak_bytes": self.planned_peak_bytes,
            "memory_cap_bytes": self.memory_cap_bytes,
            "max_units_per_worker": self.max_units_per_worker,
        }
        comparison = _comparison_figures(self.stage, self.worker_peak)
        if comparison is not None and not self.serial:
            record["comparison"] = comparison._asdict()
        record["figures"] = {
            "margin": str(MARGIN),
            "sample_fraction": self.sample_fraction,
            "parent": (None if self.parent_peak is None else self.parent_peak.record()),
            "worker": self.worker_peak.record(),
        }
        if self.parent_at_start is not None:
            record.update(
                reason=self.reason,
                units=self.units,
                max_units_ahead=self.max_units_ahead,
                parent_at_start=self.parent_at_start.record(),
                room_bytes=self.room_bytes,
                budget=self.budget.record(),
            )
        return record

    def _figures(self) -> str:
        if self.parent_at_start is not None:
            if self.worker_peak.source == MEASURED:
                return f"measured figure plus {_margin()}"
            return f"interim figure, {self.stage.interim_source}"
        assert self.parent_peak is not None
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
            if self.reason is not None:
                return f"{title} runs in this process: {self.reason}"
            return f"{title} runs in this process alone ({self.chosen_by}; {machine})."
        if self.parent_at_start is not None:
            return self._describe_at_start(title, machine)
        planned, budget = self.planned_peak_bytes, self.budget_bytes
        assert planned is not None and self.parent_peak is not None
        against = "above" if planned > budget else "within"
        batch_size = _batch_size_text(self.maximum_batch_size)
        return (
            f"{title}: up to {self.workers} pool worker"
            f"{'' if self.workers == 1 else 's'} ({self.chosen_by}; {machine}). "
            f"Planned peak {_gib(planned)} ({_gib(self.parent_peak.bytes)} for "
            f"this process, {_gib(self.worker_peak.bytes)} per worker for "
            f"{batch_size}; {self._figures()}), {against} the budget of "
            f"{_gib(budget)} ({self.budget.memory_budget.describe()})."
            f"{_parent_note(self.stage, self.parent_peak)}"
            f"{self._comparison_text()} Each "
            f"worker is capped at {_gib(self.memory_cap_bytes or 0)}, runs with "
            "this process's thread settings"
            + (
                f" and is replaced after {self.max_units_per_worker} units."
                if self.max_units_per_worker is not None
                else "."
            )
            + self._hold_text()
        )

    def _comparison_text(self) -> str:
        """The sentence on certification's comparison with the national
        release, which runs the same number of workers, with a leading space;
        empty for a stage without comparison figures. It names certification,
        since the export probe plans the same way but runs no comparison."""
        comparison = _comparison_figures(self.stage, self.worker_peak)
        if comparison is None or self.workers is None:
            return ""
        peak = comparison.processes_peak_bytes + (
            self.workers * comparison.worker_peak_bytes
        )
        against = "above" if peak > self.budget_bytes else "within"
        return (
            " Certification's comparison with the national release runs the "
            "same number of workers beside its two large processes, planned at "
            f"{_gib(comparison.processes_peak_bytes)} for those processes and "
            f"{_gib(comparison.worker_peak_bytes)} per worker: a peak of "
            f"{_gib(peak)}, {against} the budget."
        )

    def _hold_text(self) -> str:
        return (
            " New units and worker starts wait while this machine's free "
            "memory, less what busy workers may still grow by to reach "
            f"{_gib(self.worker_peak.bytes)} each, is below "
            f"{_gib(self.worker_peak.bytes)}."
        )

    def _describe_at_start(self, title: str, machine: str) -> str:
        """The line for a stage that plans when it starts."""
        parent = self.parent_at_start
        assert parent is not None and self.workers is not None
        workers = f"up to {self.workers} pool worker{'' if self.workers == 1 else 's'}"
        if self.units is not None:
            workers = f"{self.units:,} {_plural(self.stage.unit_name, self.units)} on {workers}"
        if parent.footprint_bytes is None:
            room = (
                "This process's footprint cannot be read, so no room within the "
                f"budget of {_gib(self.budget_bytes)} is planned"
            )
        else:
            parts = parent.describe()
            room = (
                f"{parts[:1].upper()}{parts[1:]} leave "
                f"{_gib(max(self.room_bytes or 0, 0))} of the budget of "
                f"{_gib(self.budget_bytes)} ({self.budget.memory_budget.describe()})"
            )
        ahead = (
            ""
            if self.max_units_ahead is None
            else f"; at most {self.max_units_ahead} units at once"
        )
        units_per_worker = self.max_units_per_worker
        replaced = (
            "replaced only when over the cap"
            if units_per_worker is None
            else (
                f"replaced after {units_per_worker} "
                f"{_plural(self.stage.unit_name, units_per_worker)}"
            )
        )
        return (
            f"{title}: {workers} ({self.chosen_by}; {machine}). {room}; "
            f"{_gib(self.worker_peak.bytes)} per worker for "
            f"{_batch_size_text(self.maximum_batch_size)} ({self._figures()}), "
            f"each capped at {_gib(self.memory_cap_bytes or 0)}, run with this "
            f"process's thread settings and {replaced}{ahead}." + self._hold_text()
        )


def _batch_size_text(batches: int | None) -> str:
    if batches is None:
        return "batch size not known"
    if batches <= 0:
        return "one batch of the whole file"
    return f"batches of up to {batches:,} households"


def _plural(noun: str, count: int) -> str:
    """``noun`` for ``count`` of it: ``household batch`` and ``household
    batches``."""
    if count == 1:
        return noun
    return f"{noun}es" if noun.endswith(("ch", "sh", "s", "x")) else f"{noun}s"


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
    ``environment`` gives the stage's setting. For a stage with comparison
    figures, the count and each worker's cap also count the comparison's two
    processes, as the module's docstring says.

    Raises:
        PoolPlanError: For a setting that is not one, a model entry for the
            stage that is not a pooled stage's, a measured peak of 0 bytes,
            or a parent and one worker that do not fit within the budget when
            the setting names no count and not ``serial``.
        ValueError: For a stage that plans when it starts.
    """
    if stage.plans_at_stage_start:
        raise ValueError(
            f"{stage.description[:1].upper()}{stage.description[1:]} plans when "
            "it starts, from its parent's figure then: plan it with "
            "plan_pooled_stage_at_start."
        )
    requested = requested_workers(stage, environment.get(stage.workers_setting, ""))
    entries = _entries(
        model,
        stage,
        sample_fraction=sample_fraction,
        maximum_batch_size=maximum_batch_size,
    )
    band = _batch_band(maximum_batch_size)
    searched_key = {"sample_fraction": float(sample_fraction), "band": band}
    assert stage.interim_parent_peak_bytes is not None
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
    # The room the workers share, the least each is capped at, and the most
    # the planner's count may be: beside this process, and, for a stage with
    # comparison figures, also beside the comparison's two processes at the
    # larger worker figure (microcosm#2355).
    comparison = _comparison_figures(stage, worker)
    if comparison is None:
        shared_room, smallest_cap, comparison_limit = room, worker.bytes, None
    else:
        comparison_room = int(budget.memory_budget_bytes) - (
            comparison.processes_peak_bytes
        )
        shared_room = min(room, comparison_room)
        smallest_cap = comparison.worker_peak_bytes
        # At least one: with no room for one worker beside the comparison's
        # processes, the stage still runs one, and its line says so.
        comparison_limit = max(
            1, max(comparison_room, 0) // comparison.worker_peak_bytes
        )
    if requested is None:
        memory_term = room // worker.bytes if room > 0 else 0
        if memory_term < 1:
            raise PoolPlanError(_refusal(stage, budget, parent, worker))
        workers = min(max(1, int(budget.cores) - 1), memory_term)
        if comparison_limit is not None:
            workers = min(workers, comparison_limit)
        chosen_by = PLANNER
    else:
        assert isinstance(requested, int)
        workers = requested
        chosen_by = f"{stage.workers_setting}={requested}"
    return PooledStagePlan(
        serial=False,
        workers=workers,
        chosen_by=chosen_by,
        memory_cap_bytes=max(smallest_cap, shared_room // workers),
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


def _positive_or_none(value: int | None, name: str) -> int | None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < 1
    ):
        raise ValueError(f"{name} is a positive whole number or None, got {value!r}.")
    return value


def _no_room_at_start(
    stage: PooledStage,
    budget: ResourceBudget,
    parent: ParentAtStart,
    worker: PlannedPeak,
) -> str:
    """Why a stage that plans when it starts has no room for one worker, as
    a clause: the footprint cannot be read, or the parent's figure leaves
    less than one worker's planned peak of the budget."""
    if parent.bytes is None:
        return (
            "this process's memory footprint cannot be read here, so no room "
            f"for pool workers can be planned. Set {stage.workers_setting} to a "
            "number of workers to use the pool anyway."
        )
    room = int(budget.memory_budget_bytes) - parent.bytes
    return (
        f"there is no room for one pool worker of {_gib(worker.bytes)} within "
        f"the memory budget of {_gib(budget.memory_budget_bytes)} "
        f"({budget.memory_budget.describe()}, of "
        f"{_gib(budget.total_memory_bytes)}): {parent.describe()} leave "
        f"{_gib(max(room, 0))}. Set {stage.workers_setting} to a number of "
        f"workers to use the pool anyway, or give a larger "
        f"{_MEMORY_BUDGET_OPTION}."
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
    """Plan ``stage``, which plans when it starts, within ``budget``.

    The parent's planned peak is ``parent``'s figure, the parent's footprint
    now plus what it sets aside beside it, in place of the cost model's;
    one worker's is ``model``'s, as :func:`plan_pooled_stage` reads it, or
    the stage's interim figure. With R, the budget less the parent's figure,
    and W, one worker's:

    - :data:`SERIAL` in the stage's setting runs it in its parent.
    - A stage of one unit (``units``) runs in its parent, and the plan says
      why.
    - The planner's count is ``min(max(1, cores - 1), floor(R / W))``, at
      most ``units_at_once``; a count in the setting is used as given. Either
      is at most ``units``.
    - With no room for one worker, or a footprint that cannot be read, under
      the planner's count, a stage whose :attr:`PooledStage.without_room` is
      :data:`SERIAL` runs in its parent and the plan says why; one whose
      value is :data:`REFUSE` is refused.
    - Each worker is capped at ``max(W, max(R, 0) / workers)``; at most
      ``min(2 × workers, units_at_once)`` units run or wait with a result at
      once, when ``units_at_once`` is given.

    Raises:
        PoolPlanError: For a setting that is not one, a model entry for the
            stage that is not a pooled stage's, a measured peak of 0 bytes,
            or no room for one worker in a stage that refuses then.
        ValueError: For a stage that plans when its command starts, or units
            that are not a positive whole number.
    """
    if not stage.plans_at_stage_start:
        raise ValueError(
            f"{stage.description[:1].upper()}{stage.description[1:]} plans when "
            "its command starts: plan it with plan_pooled_stage."
        )
    units = _positive_or_none(units, "A stage's units")
    units_at_once = _positive_or_none(units_at_once, "A stage's units at once")
    requested = requested_workers(stage, environment.get(stage.workers_setting, ""))
    entries = _entries(
        model,
        stage,
        sample_fraction=sample_fraction,
        maximum_batch_size=maximum_batch_size,
    )
    band = _batch_band(maximum_batch_size)
    worker = _planned_peak(
        stage,
        entries,
        "worker_peak",
        stage.interim_worker_peak_bytes[band],
        sample_fraction=float(sample_fraction),
        band=band,
    )
    parent_bytes = parent.bytes
    common = {
        "stage": stage,
        "budget": budget,
        "maximum_batch_size": maximum_batch_size,
        "sample_fraction": float(sample_fraction),
        "parent_peak": (
            None
            if parent_bytes is None
            else PlannedPeak(bytes=parent_bytes, source=SUPPLIED)
        ),
        "worker_peak": worker,
        "parent_at_start": parent,
        "units": units,
    }

    def in_parent(chosen_by: str, reason: str | None) -> PooledStagePlan:
        return PooledStagePlan(
            serial=True,
            workers=None,
            chosen_by=chosen_by,
            memory_cap_bytes=None,
            max_units_per_worker=None,
            reason=reason,
            **common,
        )

    if requested == SERIAL:
        return in_parent(f"{stage.workers_setting}={SERIAL}", None)
    chosen_by = PLANNER if requested is None else f"{stage.workers_setting}={requested}"
    if units == 1:
        return in_parent(
            chosen_by,
            f"it has one {stage.unit_name}, so no other could run beside it.",
        )
    room = (
        None if parent_bytes is None else int(budget.memory_budget_bytes) - parent_bytes
    )
    if requested is None:
        memory_term = 0 if room is None or room <= 0 else room // worker.bytes
        if memory_term < 1:
            reason = _no_room_at_start(stage, budget, parent, worker)
            if stage.without_room == REFUSE:
                title = stage.description[:1].upper() + stage.description[1:]
                raise PoolPlanError(f"{title} cannot run on this machine: {reason}")
            return in_parent(PLANNER, reason)
        workers = min(max(1, int(budget.cores) - 1), memory_term)
        if units_at_once is not None:
            workers = min(workers, units_at_once)
    else:
        assert isinstance(requested, int)
        workers = requested
    if units is not None:
        workers = min(workers, units)
    return PooledStagePlan(
        serial=False,
        workers=workers,
        chosen_by=chosen_by,
        memory_cap_bytes=max(worker.bytes, max(room or 0, 0) // workers),
        max_units_per_worker=stage.max_units_per_worker,
        max_units_ahead=(
            None if units_at_once is None else min(2 * workers, units_at_once)
        ),
        **common,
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
    """:func:`plan_pooled_stage_at_start` with this machine's budget
    (``MICROCOSM_MEMORY_BUDGET`` and ``MICROCOSM_MAX_CORES`` from
    ``environment``) and the packaged cost model, unless ``model`` is given.
    ``total_memory_bytes`` and ``usable_cores`` replace the machine's
    readings, for tests.

    Raises:
        PoolPlanError: As :func:`plan_pooled_stage_at_start`, and for a budget
            setting the machine cannot give or a cost model that cannot be
            read. The stage's own setting is read first.
    """
    from microcosm.build import host_resources, stage_cost_model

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
    return plan_pooled_stage_at_start(
        stage,
        parent=parent,
        budget=budget,
        model=model,
        environment=environment,
        maximum_batch_size=maximum_batch_size,
        sample_fraction=sample_fraction,
        units=units,
        units_at_once=units_at_once,
    )
