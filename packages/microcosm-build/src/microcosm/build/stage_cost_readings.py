"""Each stage's costs, read from a run the telemetry collector holds (tracker
task 2.6 · 1).

A run document is what the collector's read API returns for one run
(``GET /v2/runs/{run_id}``): ``{"run": ..., "events": [...]}``.
:func:`readings_from_run` turns it into one reading per stage the run
completed, for :func:`microcosm.build.stage_cost_model.merge_readings`. Only
completed stages are read: a stage that failed or was still running when the
run was read gives no reading. Each figure comes from the most precise
record the run sent:

- **Peaks.** The build's own figures on the event that ends a stage
  (:mod:`microcosm.build.stage_resource_use`: the process tree's and the
  build process's peak footprints) when it sent them. Otherwise, for a stage
  open when a heartbeat was taken, the largest of the tree's interval peaks
  over every heartbeat whose interval overlaps the stage: each heartbeat
  names the stage open when it is taken, and its peak covers the 30 seconds
  or so before, so the one taken after a stage ended holds the stage's last
  seconds. Where two stages share an interval, both get its peak. It is the
  footprint on macOS, the resident memory elsewhere. A stage open at no
  heartbeat takes the larger of the tree's resident memory on its start and
  end events (Anthony, 5 December 2026). A base step's own process is the
  base's figure for that step (:mod:`microcosm.build.stage_profile`,
  resident memory). The tree holds the build's process, so a tree peak below
  that process's peak in the same measure is raised to it: a base step's
  events hold only its parent's memory.
- **Memory with one worker** (``one_worker_peak``, tracker task 3.1 · 2).
  The build's own figures only: the largest total, at one reading of the
  tree, of the build process and its largest child process
  (``main_and_largest_child_peak_footprint_bytes``). A stage whose figures
  do not hold it, or that sent none, has none.
- **CPU seconds.** The build's figures, else the base step's figures (the
  step's process and the children it waited for), else the heartbeats' CPU
  cores, each over the part of its interval in the stage, else the
  difference of the tree's CPU time between the stage's start and end
  events. The heartbeats come before the events because on macOS a process
  that exits takes its CPU time out of the events' total (each base step,
  and each pool worker, is a process of its own), while a heartbeat keeps an
  exited process's last total; the events' difference is left out when it is
  negative. A run's last seconds after its last heartbeat are not counted.
- **Wall seconds.** The figures' elapsed time, else the time between the
  stage's start and end events.

A stage entered more than once in a run is read as one stage: its largest
peak, and its CPU and wall seconds summed (CPU seconds are left out when the
entries' sources differ).

A certification run that scored the written H5 in a worker pool (its
resource plan's ``post_export_workers.mode`` is ``pooled``, and its scoring
progress reports the pool's workers: a plan that chose the pool starts none
when no consumer opens a reform) and sent the build's figures also gives the
pool's reading (``post_export_scoring``):
over the post-export stages (:data:`POST_EXPORT_SCORING_STAGES`), the
certifying process's largest peak, the largest peak any one worker (a child
of that process) reached, the tree's largest peak, and their CPU and wall
seconds summed, in the batch band of the run's largest batch.

A release build whose target compilation or population-wide input runs ran
in the worker pool gives each pool's reading (tracker task 2.6 · 5, Anthony,
9 December 2026), under the planner's stage name for it
(``pooled_target_compilation``, or the run's name; a rerun after calibration
is its run's pool). Each pool reports its plan and, once it has closed, its
plan and the pool's report, as progress within its telemetry stage
(:data:`TARGET_COMPILATION_DETAIL`, :data:`INPUT_RUN_DETAIL`). For each pool
whose report reached telemetry and whose telemetry stage completed: the
build process's and the tree's largest peaks from the figures those stages
sent when they ended, and the largest peak the pools' own reports read from
any worker (source ``pool_report``), in the batch band of the plan's
largest batch. The telemetry stages hold other work besides the pool, so no
CPU or wall seconds are read for it.

A local-area release build's pools (:data:`LOCAL_POOLS`, tracker task
3.1 · 2) report the same way, as progress of its ``materialize`` stage under
:data:`LOCAL_POOL_DETAIL`, each by its pool's name: materialize's matrix
chunks, and the SSI and Medicaid take-up step's engine runs, named as the
release build names the run of the same pass. Each gives its reading under
the local-area release build, as the release build's pools do. The release
build's details are read only in a release build's run, and the local-area
pools' only in a local-area release build's run.

A run's sample fraction is its resource plan's ``sample.fraction``; a run
that records none is full-size (Anthony, 5 December 2026). A sample build
whose plan does not record its fraction (its run ID carries ``-sample-``) is
skipped: a build from before plans recorded samples, whose size is not
known, or one on a sample receipt of the whole base, which records none but
is still not a full build. So is a smoke run whose plan records a
``household_limit``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final

from microcosm.build.pool_planner import (
    INPUT_RUN_STAGES,
    STAGES_PLANNED_WHEN_THEY_START,
    TARGET_COMPILATION,
)
from microcosm.build.stage_cost_model import (
    MACHINE_FIELDS,
    CpuTime,
    KeyedReading,
    Peak,
    StageKey,
    StageReading,
    batch_band,
)

__all__ = [
    "AFTER_CALIBRATION_SUFFIX",
    "INPUT_RUN_DETAIL",
    "LOCAL_POOLS",
    "LOCAL_POOL_DETAIL",
    "MATERIALIZE_CHUNKS_POOL",
    "POOLED_STAGE",
    "POOL_WORKERS_DETAIL",
    "POST_EXPORT_SCORING_STAGES",
    "SAMPLE_RUN_ID_SEGMENT",
    "TARGET_COMPILATION_DETAIL",
    "RunReadings",
    "readings_from_run",
]

#: The pool's entry: the release tool reports pooled scoring's work under
#: this stage ID, while the telemetry stage open is the post-export stage
#: whose consumer it serves.
POOLED_STAGE: Final = "post_export_scoring"
#: Certification's post-export stages, whose consumers pooled scoring serves
#: (``_post_export_consumers`` in ``tools/build_us_fiscal_refresh_release.py``).
POST_EXPORT_SCORING_STAGES: Final = (
    "reform_coverage_smoke",
    "reform_validation",
    "demographics",
    "ssi_social_security_holdout",
    "medicare_irmaa_holdout",
)
#: What a sample build's run ID carries (``SAMPLE_BUILD_ID_SEGMENT`` in
#: ``tools/build_us_fiscal_refresh_release.py``).
SAMPLE_RUN_ID_SEGMENT: Final = "-sample-"
#: The detail of a pooled reform unit's scoring progress that holds the
#: pool's workers (``_PooledPostExportScorer`` in
#: ``tools/build_us_fiscal_refresh_release.py``); serial scoring's progress
#: has none.
POOL_WORKERS_DETAIL: Final = "workers"

#: The detail of a release build's progress that holds target compilation's
#: plan and, once its pool has closed, the pool's report
#: (``_target_compilation_pooling`` in
#: ``tools/build_us_fiscal_refresh_release.py``).
TARGET_COMPILATION_DETAIL: Final = "target_compilation_workers"
#: The detail that holds each input run's plan and pool report, by the run's
#: record name (``_input_run_pooling`` in the release tool).
INPUT_RUN_DETAIL: Final = "input_run_workers"
#: What a rerun after calibration's record name adds to its run's name
#: (``_AFTER_CALIBRATION`` in the release tool).
AFTER_CALIBRATION_SUFFIX: Final = "_after_calibration"

#: The detail of the local-area release build's ``materialize`` progress
#: that holds each of its pools' plan and, once the pool has closed, the
#: pool's report, by the pool's name (``_report_local_pool`` in
#: ``tools/build_us_acs_local_release.py``).
LOCAL_POOL_DETAIL: Final = "local_pool_workers"
#: The pool of materialize's matrix chunks (``prepare_materialize_chunks`` in
#: the local-area release tool).
MATERIALIZE_CHUNKS_POOL: Final = "materialize_chunks"
#: The local-area release build's pools: materialize's matrix chunks, then
#: the SSI and Medicaid take-up step's engine runs, under the names the
#: release build gives the run of the same pass (``DECEMBER_SSI_RUN`` and
#: ``MEDICAID_ELIGIBILITY_RUN`` in
#: :mod:`microcosm.build.us_runtime.input_run_pool`).
LOCAL_POOLS: Final = (
    MATERIALIZE_CHUNKS_POOL,
    "december_ssi_amounts",
    "medicaid_eligibility",
)
#: The pipeline and run kind of the local-area release build's runs, the
#: only runs whose :data:`LOCAL_POOL_DETAIL` is read.
_LOCAL_POOL_RUNS: Final = ("us_acs_local_release", "build")

_STAGE_FIGURES: Final = "tree_peak_footprint_bytes"
#: The build's stage-end figure of the build process and its largest child
#: at one reading (:mod:`microcosm.build.stage_resource_use`).
_ONE_WORKER_FIGURE: Final = "main_and_largest_child_peak_footprint_bytes"
_BASE_STEP_FIGURES: Final = "process_peak_rss_bytes"
_BASE_STEP_CPU: Final = (
    "process_cpu_user_seconds",
    "process_cpu_system_seconds",
    "children_cpu_user_seconds",
    "children_cpu_system_seconds",
)


@dataclass(frozen=True)
class RunReadings:
    """What one run gives: its readings, or why it was skipped."""

    run_id: str | None
    started_at: str | None
    readings: tuple[KeyedReading, ...]
    skipped: str | None


@dataclass
class _Span:
    """One entry into a stage, from its start event to its end event, with
    the heartbeats' figures for it."""

    start: Mapping[str, Any]
    end: Mapping[str, Any]
    heartbeat_peaks: list[int] = field(default_factory=list)
    heartbeat_cpu_seconds: float | None = None


@dataclass(frozen=True)
class _Heartbeat:
    """One heartbeat: when its interval began and when it was taken, the
    stages it names, and the tree's peak and CPU cores over the interval."""

    began: float
    taken: float
    stages: tuple[str, ...]
    peak: int | None
    cores: float | None


@dataclass(frozen=True)
class _SpanFigures:
    tree_peak: Peak | None
    main_process_peak: Peak | None
    one_worker_peak: Peak | None
    cpu_seconds: CpuTime | None
    wall_seconds: float | None


def _instant(text: object) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        instant = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return instant if instant.tzinfo is not None else None


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _whole(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        return None
    return float(value)


def _skip(run: Mapping[str, Any], reason: str) -> RunReadings:
    run_id = run.get("run_id")
    started_at = run.get("started_at")
    return RunReadings(
        run_id=run_id if isinstance(run_id, str) else None,
        started_at=started_at if isinstance(started_at, str) else None,
        readings=(),
        skipped=reason,
    )


def _machine(environment: Mapping[str, Any]) -> dict[str, Any] | None:
    if not environment:
        return None
    machine: dict[str, Any] = {}
    for name in MACHINE_FIELDS:
        value = environment.get(name)
        if name in ("logical_cpus", "memory_total_bytes"):
            machine[name] = _whole(value)
        else:
            machine[name] = value if isinstance(value, str) and value else None
    return machine


def _sample_fraction(run_id: str, plan: Mapping[str, Any]) -> tuple[float, str | None]:
    """The run's sample fraction, or why the run is skipped."""
    sample = plan.get("sample")
    if sample is None:
        if SAMPLE_RUN_ID_SEGMENT in run_id:
            # A sample build from before plans recorded samples, or one on a
            # receipt of the whole base, which records none: neither is a
            # full build (a sample build calibrates to national and state
            # targets only, in smaller batches).
            return 1.0, (
                f"its run ID carries {SAMPLE_RUN_ID_SEGMENT!r}, a sample build's, "
                "and its resource plan records no sample fraction below 1 (a "
                "build from before plans recorded samples, or one on a sample "
                "receipt of the whole base)"
            )
        return 1.0, None
    fraction = _mapping(sample).get("fraction")
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, int | float)
        or not 0 < fraction < 1
    ):
        return 1.0, f"its resource plan's sample {sample!r} has no fraction below 1"
    return float(fraction), None


def _ordered(events: Sequence[object]) -> list[Mapping[str, Any]]:
    """The events in the order they happened: by time, then sequence."""
    timed = []
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            continue
        instant = _instant(event.get("timestamp"))
        if instant is None:
            continue
        sequence = event.get("sequence")
        timed.append(
            (instant, sequence if isinstance(sequence, int) else index, index, event)
        )
    timed.sort(key=lambda item: item[:3])
    return [item[3] for item in timed]


def _completed_spans(events: list[Mapping[str, Any]]) -> dict[str, list[_Span]]:
    """Each stage's completed entries, in the order they ended. A stage
    started again before it ended counts from its last start."""
    open_stages: dict[str, Mapping[str, Any]] = {}
    spans: dict[str, list[_Span]] = {}
    for event in events:
        if event.get("event_type") != "stage":
            continue
        stage = event.get("stage_id")
        if not isinstance(stage, str) or not stage:
            continue
        status = event.get("status")
        if status == "started":
            open_stages[stage] = event
        elif status == "completed" and stage in open_stages:
            spans.setdefault(stage, []).append(_Span(open_stages.pop(stage), event))
        elif status not in ("started", "completed", "progress"):
            # Failed, or ended in any other way: no reading.
            open_stages.pop(stage, None)
    return spans


def _heartbeats(events: list[Mapping[str, Any]]) -> list[_Heartbeat]:
    heartbeats = []
    for event in events:
        if event.get("event_type") != "heartbeat":
            continue
        taken = _instant(event.get("timestamp"))
        if taken is None:
            continue
        reading = _mapping(_mapping(event.get("details")).get("reading"))
        tree = _mapping(reading.get("process_tree"))
        user = _number(tree.get("cpu_user_cores"))
        system = _number(tree.get("cpu_system_cores"))
        stages = reading.get("stages")
        interval = _number(reading.get("interval_seconds")) or 0.0
        heartbeats.append(
            _Heartbeat(
                began=taken.timestamp() - interval,
                taken=taken.timestamp(),
                stages=tuple(
                    stage
                    for stage in (stages if isinstance(stages, list) else ())
                    if isinstance(stage, str)
                ),
                peak=_whole(tree.get("interval_memory_peak_bytes")),
                cores=None if user is None or system is None else user + system,
            )
        )
    return heartbeats


def _add_heartbeats(
    heartbeats: list[_Heartbeat], spans: dict[str, list[_Span]]
) -> None:
    """Give each span the CPU seconds of every heartbeat whose interval
    overlaps it (the cores over the overlap) and, when a heartbeat naming its
    stage was taken while it was open, the tree's interval peaks of every
    heartbeat whose interval overlaps it.

    A heartbeat's peak covers its interval, the seconds before it was taken,
    so the heartbeat taken after a stage ended holds the stage's last
    seconds. A stage open at no heartbeat gets no peak here: its events give
    it one (Anthony's decision of 5 December 2026)."""
    for stage, stage_spans in spans.items():
        for span in stage_spans:
            started = _instant(span.start.get("timestamp"))
            ended = _instant(span.end.get("timestamp"))
            if started is None or ended is None:
                continue
            start, end = started.timestamp(), ended.timestamp()
            open_at_a_heartbeat = any(
                heartbeat.peak is not None
                and stage in heartbeat.stages
                and start <= heartbeat.taken <= end
                for heartbeat in heartbeats
            )
            cpu = 0.0
            overlapped = False
            for heartbeat in heartbeats:
                overlap = min(heartbeat.taken, end) - max(heartbeat.began, start)
                if open_at_a_heartbeat and heartbeat.peak is not None:
                    taken_inside = (
                        stage in heartbeat.stages and start <= heartbeat.taken <= end
                    )
                    if taken_inside or overlap > 0:
                        span.heartbeat_peaks.append(heartbeat.peak)
                if heartbeat.cores is not None and overlap > 0:
                    cpu += heartbeat.cores * overlap
                    overlapped = True
            span.heartbeat_cpu_seconds = cpu if overlapped else None


def _cpu_total(resources: Mapping[str, Any]) -> float | None:
    user = _number(resources.get("cpu_user_seconds"))
    system = _number(resources.get("cpu_system_seconds"))
    if user is None or system is None:
        return None
    return user + system


def _span_figures(span: _Span, *, heartbeat_measure: str) -> _SpanFigures:
    details = _mapping(span.end.get("details"))
    start_resources = _mapping(span.start.get("resources"))
    end_resources = _mapping(span.end.get("resources"))
    started = _instant(span.start.get("timestamp"))
    ended = _instant(span.end.get("timestamp"))

    tree: Peak | None = None
    main: Peak | None = None
    one_worker: Peak | None = None
    cpu: CpuTime | None = None
    wall: float | None = None
    if _STAGE_FIGURES in details:
        tree_bytes = _whole(details.get("tree_peak_footprint_bytes"))
        main_bytes = _whole(details.get("main_process_peak_footprint_bytes"))
        one_worker_bytes = _whole(details.get(_ONE_WORKER_FIGURE))
        if tree_bytes is not None:
            tree = Peak(tree_bytes, "footprint", "stage_end_figures")
        if main_bytes is not None:
            main = Peak(main_bytes, "footprint", "stage_end_figures")
        if one_worker_bytes is not None:
            one_worker = Peak(one_worker_bytes, "footprint", "stage_end_figures")
        user = _number(details.get("tree_cpu_user_seconds"))
        system = _number(details.get("tree_cpu_system_seconds"))
        if user is not None and system is not None:
            cpu = CpuTime(user + system, "stage_end_figures")
        wall = _number(details.get("wall_seconds"))
    if _BASE_STEP_FIGURES in details:
        step_bytes = _whole(details.get("process_peak_rss_bytes"))
        if main is None and step_bytes is not None:
            main = Peak(step_bytes, "rss", "base_step_figures")
        parts = [_number(details.get(name)) for name in _BASE_STEP_CPU]
        if cpu is None and all(part is not None for part in parts):
            cpu = CpuTime(
                sum(part for part in parts if part is not None), "base_step_figures"
            )
        if wall is None:
            wall = _number(details.get("wall_seconds"))
    if tree is None and span.heartbeat_peaks:
        tree = Peak(max(span.heartbeat_peaks), heartbeat_measure, "heartbeat_readings")
    if tree is None:
        resident = [
            value
            for value in (
                _whole(start_resources.get("rss_bytes")),
                _whole(end_resources.get("rss_bytes")),
            )
            if value is not None
        ]
        if resident:
            tree = Peak(max(resident), "rss", "stage_events")
    if main is not None and (
        tree is None or (tree.measure == main.measure and tree.bytes < main.bytes)
    ):
        # The tree holds the build's process. A base step's events are sent
        # before and after its own process runs, and hold only its parent.
        tree = main
    if cpu is None and span.heartbeat_cpu_seconds is not None:
        cpu = CpuTime(span.heartbeat_cpu_seconds, "heartbeat_readings")
    if cpu is None:
        before = _cpu_total(start_resources)
        after = _cpu_total(end_resources)
        if before is not None and after is not None and after >= before:
            cpu = CpuTime(after - before, "stage_events")
    if wall is None and started is not None and ended is not None:
        wall = max((ended - started).total_seconds(), 0.0)
    return _SpanFigures(tree, main, one_worker, cpu, wall)


def _largest(peaks: list[Peak | None]) -> Peak | None:
    best: Peak | None = None
    for peak in peaks:
        if peak is not None and (best is None or peak.bytes > best.bytes):
            best = peak
    return best


def _summed_cpu(times: list[CpuTime | None]) -> CpuTime | None:
    if not times or any(time is None for time in times):
        return None
    sources = {time.source for time in times if time is not None}
    if len(sources) != 1:
        return None
    return CpuTime(
        sum(time.seconds for time in times if time is not None), sources.pop()
    )


def _summed(values: list[float | None]) -> float | None:
    if not values or any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


@dataclass(frozen=True)
class _Run:
    run_id: str
    started_at: str
    pipeline: str
    run_kind: str
    commit: str | None
    machine: dict[str, Any]
    threads: str | None
    sample_fraction: float

    def reading(
        self,
        *,
        stage_ended_at: str,
        batch_size: int | None = None,
        tree_peak: Peak | None,
        main_process_peak: Peak | None,
        worker_peak: Peak | None = None,
        one_worker_peak: Peak | None,
        cpu_seconds: CpuTime | None,
        wall_seconds: float | None,
    ) -> StageReading:
        return StageReading(
            run_id=self.run_id,
            run_started_at=self.started_at,
            stage_ended_at=stage_ended_at,
            commit=self.commit,
            machine=dict(self.machine),
            threads=self.threads,
            batch_size=batch_size,
            tree_peak=tree_peak,
            main_process_peak=main_process_peak,
            worker_peak=worker_peak,
            one_worker_peak=one_worker_peak,
            cpu_seconds=cpu_seconds,
            wall_seconds=wall_seconds,
        )

    def key(self, stage: str, band: str | None = None) -> StageKey:
        return StageKey(
            pipeline=self.pipeline,
            run_kind=self.run_kind,
            stage=stage,
            sample_fraction=self.sample_fraction,
            batch_band=band,
        )


def _stage_reading(
    run: _Run, stage: str, spans: list[_Span], *, heartbeat_measure: str
) -> KeyedReading:
    figures = [
        _span_figures(span, heartbeat_measure=heartbeat_measure) for span in spans
    ]
    reading = run.reading(
        stage_ended_at=str(spans[-1].end["timestamp"]),
        tree_peak=_largest([figure.tree_peak for figure in figures]),
        main_process_peak=_largest([figure.main_process_peak for figure in figures]),
        one_worker_peak=_largest([figure.one_worker_peak for figure in figures]),
        cpu_seconds=_summed_cpu([figure.cpu_seconds for figure in figures]),
        wall_seconds=_summed([figure.wall_seconds for figure in figures]),
    )
    return KeyedReading(key=run.key(stage), pooled=False, reading=reading)


def _pool_started(events: list[Mapping[str, Any]]) -> bool:
    """Whether the run's scoring progress reports the pool's workers."""
    for event in events:
        if event.get("event_type") != "progress" or event.get("stage_id") != (
            POOLED_STAGE
        ):
            continue
        workers = _whole(_mapping(event.get("details")).get(POOL_WORKERS_DETAIL))
        if workers is not None and workers > 0:
            return True
    return False


def _pool_reading(
    run: _Run,
    spans: dict[str, list[_Span]],
    plan: Mapping[str, Any],
    events: list[Mapping[str, Any]],
) -> KeyedReading | None:
    """The post-export pool's reading, for a pooled certification run whose
    pool started and that sent the build's figures for its post-export
    stages. A plan that chose the pool starts none when no consumer opens a
    reform, and its largest child process is then the telemetry emitter."""
    workers = _mapping(plan.get("post_export_workers"))
    if run.run_kind != "certification" or workers.get("mode") != "pooled":
        return None
    if not _pool_started(events):
        return None
    ended = [
        span
        for stage in POST_EXPORT_SCORING_STAGES
        for span in spans.get(stage, ())
        if _STAGE_FIGURES in _mapping(span.end.get("details"))
    ]
    if not ended:
        return None
    ended.sort(key=lambda span: _instant(span.end.get("timestamp")) or datetime.min)
    details = [_mapping(span.end.get("details")) for span in ended]

    def peak(name: str) -> Peak | None:
        values = [_whole(detail.get(name)) for detail in details]
        known = [value for value in values if value is not None]
        return Peak(max(known), "footprint", "stage_end_figures") if known else None

    worker = peak("largest_child_peak_footprint_bytes")
    if worker is None:
        return None
    figures = [_span_figures(span, heartbeat_measure="footprint") for span in ended]
    maximum_batch_size = _whole(workers.get("maximum_batch_size"))
    reading = run.reading(
        stage_ended_at=str(ended[-1].end["timestamp"]),
        batch_size=maximum_batch_size,
        tree_peak=peak("tree_peak_footprint_bytes"),
        main_process_peak=peak("main_process_peak_footprint_bytes"),
        worker_peak=worker,
        one_worker_peak=peak(_ONE_WORKER_FIGURE),
        cpu_seconds=_summed_cpu([figure.cpu_seconds for figure in figures]),
        wall_seconds=_summed([figure.wall_seconds for figure in figures]),
    )
    return KeyedReading(
        key=run.key(POOLED_STAGE, batch_band(maximum_batch_size)),
        pooled=True,
        reading=reading,
    )


def _end_figures_peak(details: list[Mapping[str, Any]], name: str) -> Peak | None:
    """The largest of the build's stage-end figure ``name`` over ``details``,
    a footprint; ``None`` when none sent it."""
    values = [_whole(detail.get(name)) for detail in details]
    known = [value for value in values if value is not None]
    return Peak(max(known), "footprint", "stage_end_figures") if known else None


@dataclass(frozen=True)
class _PoolReport:
    """One pool of a stage that plans when it starts, or of the local-area
    release build, as its telemetry stage reported it once the pool had
    closed."""

    stage: str
    span: _Span
    maximum_batch_size: int | None
    worker_peak: int


def _span_holding(
    spans: dict[str, list[_Span]], stage: str, instant: datetime
) -> _Span | None:
    """The completed entry into ``stage`` that ``instant`` falls in."""
    for span in spans.get(stage, ()):
        started = _instant(span.start.get("timestamp"))
        ended = _instant(span.end.get("timestamp"))
        if started is not None and ended is not None and started <= instant <= ended:
            return span
    return None


def _planned_in(run: _Run, stage: str) -> bool:
    """Whether ``run`` is a run of the pipeline and run kind the planner
    plans the release build's pooled ``stage`` for."""
    planned = STAGES_PLANNED_WHEN_THEY_START[stage]
    return (run.pipeline, run.run_kind) == (planned.pipeline, planned.run_kind)


def _pool_reports(
    run: _Run, events: list[Mapping[str, Any]], spans: dict[str, list[_Span]]
) -> list[_PoolReport]:
    """Every pool of ``run`` that ran pooled, reported its pool's figures
    once it had closed, and whose telemetry stage completed.

    In a release build, target compilation reports under
    :data:`TARGET_COMPILATION_DETAIL`, the input runs under
    :data:`INPUT_RUN_DETAIL` with each record's name; a rerun after
    calibration (:data:`AFTER_CALIBRATION_SUFFIX`) is its run's pool. In a
    local-area release build, each of :data:`LOCAL_POOLS` reports under
    :data:`LOCAL_POOL_DETAIL` with its name. Neither build's details are
    read in the other's runs."""
    local_run = (run.pipeline, run.run_kind) == _LOCAL_POOL_RUNS
    reports = []
    for event in events:
        if event.get("event_type") != "stage" or event.get("status") != "progress":
            continue
        instant = _instant(event.get("timestamp"))
        telemetry_stage = event.get("stage_id")
        if instant is None or not isinstance(telemetry_stage, str):
            continue
        details = _mapping(event.get("details"))
        records: list[tuple[str, Mapping[str, Any]]] = []
        if TARGET_COMPILATION_DETAIL in details:
            records.append(
                (TARGET_COMPILATION.name, _mapping(details[TARGET_COMPILATION_DETAIL]))
            )
        for name, record in _mapping(details.get(INPUT_RUN_DETAIL)).items():
            if not isinstance(name, str):
                continue
            input_run = name.removesuffix(AFTER_CALIBRATION_SUFFIX)
            if input_run in INPUT_RUN_STAGES:
                records.append((input_run, _mapping(record)))
        records = [
            (stage, record) for stage, record in records if _planned_in(run, stage)
        ]
        if local_run:
            for name, record in _mapping(details.get(LOCAL_POOL_DETAIL)).items():
                if name in LOCAL_POOLS:
                    records.append((name, _mapping(record)))
        for stage, record in records:
            plan = _mapping(record.get("plan"))
            pool = _mapping(record.get("pool"))
            worker_peak = _whole(pool.get("peak_worker_memory_bytes"))
            if plan.get("mode") != "pooled" or worker_peak is None or worker_peak < 1:
                continue
            span = _span_holding(spans, telemetry_stage, instant)
            if span is None:
                continue
            reports.append(
                _PoolReport(
                    stage=stage,
                    span=span,
                    maximum_batch_size=_whole(plan.get("maximum_batch_size")),
                    worker_peak=worker_peak,
                )
            )
    return reports


def _stage_start_pool_readings(
    run: _Run, events: list[Mapping[str, Any]], spans: dict[str, list[_Span]]
) -> list[KeyedReading]:
    """The pooled readings of target compilation and the input runs, for a
    release build (tracker task 2.6 · 5), and of the local-area pools, for a
    local-area release build (tracker task 3.1 · 2): for each pool's stage
    and batch band, the build process's largest peak, the tree's, and the
    build process's with its largest child at one reading, from the figures
    its telemetry stages sent when they ended, and the largest peak the
    pools' own reports read from any worker. Their stages hold other work
    besides the pool, so no CPU or wall seconds are read for the pool."""
    grouped: dict[tuple[str, str], list[_PoolReport]] = {}
    for report in _pool_reports(run, events, spans):
        band = batch_band(report.maximum_batch_size)
        grouped.setdefault((report.stage, band), []).append(report)
    readings = []
    for (stage, band), reports in grouped.items():
        ended = sorted(
            {id(report.span): report.span for report in reports}.values(),
            key=lambda span: _instant(span.end.get("timestamp")) or datetime.min,
        )
        details = [_mapping(span.end.get("details")) for span in ended]
        sizes = [
            report.maximum_batch_size
            for report in reports
            if report.maximum_batch_size is not None
        ]
        reading = run.reading(
            stage_ended_at=str(ended[-1].end["timestamp"]),
            batch_size=max(sizes) if sizes else None,
            tree_peak=_end_figures_peak(details, "tree_peak_footprint_bytes"),
            main_process_peak=_end_figures_peak(
                details, "main_process_peak_footprint_bytes"
            ),
            one_worker_peak=_end_figures_peak(details, _ONE_WORKER_FIGURE),
            worker_peak=Peak(
                max(report.worker_peak for report in reports),
                "footprint",
                "pool_report",
            ),
            cpu_seconds=None,
            wall_seconds=None,
        )
        readings.append(
            KeyedReading(key=run.key(stage, band), pooled=True, reading=reading)
        )
    return readings


def readings_from_run(document: Mapping[str, Any]) -> RunReadings:
    """The readings of every stage ``document``'s run completed, or why the
    run is skipped."""
    run = _mapping(document.get("run"))
    run_id = run.get("run_id")
    started_at = run.get("started_at")
    pipeline = run.get("pipeline")
    run_kind = run.get("run_kind")
    if not all(
        isinstance(value, str) and value
        for value in (run_id, started_at, pipeline, run_kind)
    ):
        return _skip(run, "it records no run ID, start, pipeline or run kind")
    if _instant(started_at) is None:
        return _skip(run, f"its start {started_at!r} is not a time")
    raw_events = document.get("events")
    events = _ordered(raw_events if isinstance(raw_events, list) else [])
    first = next(
        (event for event in events if event.get("event_type") == "run"),
        events[0] if events else {},
    )
    first_details = _mapping(first.get("details"))
    identity = _mapping(first_details.get("identity"))
    plan = _mapping(identity.get("resource_plan"))
    environment = _mapping(run.get("environment")) or _mapping(
        first_details.get("environment")
    )
    machine = _machine(environment)
    if machine is None:
        return _skip(run, "it records no machine (the emitter's environment)")
    limit = plan.get("household_limit")
    if limit is not None:
        limit_record = _mapping(limit)
        return _skip(
            run,
            "its resource plan records a household limit "
            f"({limit_record.get('option')} {limit_record.get('households')}): "
            "its figures are not a full build's, and no fraction says how much "
            "smaller it is",
        )
    fraction, reason = _sample_fraction(run_id, plan)
    if reason is not None:
        return _skip(run, reason)
    threads = _mapping(plan.get("threads")).get("MICROCOSM_THREADS")
    commit = identity.get("git_commit")
    context = _Run(
        run_id=run_id,
        started_at=started_at,
        pipeline=pipeline,
        run_kind=run_kind,
        commit=commit if isinstance(commit, str) and commit else None,
        machine=machine,
        threads=threads if isinstance(threads, str) and threads else None,
        sample_fraction=fraction,
    )
    heartbeat_measure = "footprint" if machine["os"] == "Darwin" else "rss"
    spans = _completed_spans(events)
    _add_heartbeats(_heartbeats(events), spans)
    readings = [
        _stage_reading(context, stage, stage_spans, heartbeat_measure=heartbeat_measure)
        for stage, stage_spans in spans.items()
    ]
    pool = _pool_reading(context, spans, plan, events)
    if pool is not None:
        readings.append(pool)
    readings.extend(_stage_start_pool_readings(context, events, spans))
    return RunReadings(
        run_id=run_id, started_at=started_at, readings=tuple(readings), skipped=None
    )
