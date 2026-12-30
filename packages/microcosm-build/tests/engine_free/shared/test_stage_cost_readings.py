"""Readings of each stage's costs from a run the collector holds (tracker tasks
2.6 · 1 and 3.2 · 1).

A run document is what the collector's ``GET /v2/runs/{run_id}`` returns:
``{"run": ..., "events": [...]}``. These documents are written here, in the
shapes the emitter sends: stage events, the build's stage-end figures
(:mod:`microcosm.build.stage_resource_use`), the base's step figures
(:mod:`microcosm.build.stage_profile`) and the emitter's heartbeat readings.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from microcosm.build import stage_cost_readings
from microcosm.build.stage_cost_model import (
    LARGE_BATCHES,
    SMALL_BATCHES,
    Peak,
    StageKey,
)
from microcosm.build.stage_cost_readings import readings_from_run

GIB = 2**30
START = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
COMMIT = "c" * 40
DARWIN = {
    "kind": "local",
    "os": "Darwin",
    "os_version": "27.2.1",
    "architecture": "arm64",
    "cpu_model": "Apple M5 Max",
    "logical_cpus": 18,
    "memory_total_bytes": 128 * GIB,
    "cgroup_cpu_limit_cores": None,
    "cgroup_memory_limit_bytes": None,
    "modal": None,
    "emitter_version": "0.18.0",
    "python_version": "3.13.3",
}
LINUX = {
    **DARWIN,
    "kind": "modal_container",
    "os": "Linux",
    "architecture": "x86_64",
    "cpu_model": None,
    "logical_cpus": 4,
    "memory_total_bytes": 112 * GIB,
}
FULL_RELEASE_PLAN = {
    "schema_version": 1,
    "threads": {"MICROCOSM_THREADS": "16"},
    "batch_size": {"option": "--maximum-microsim-batch-size", "value": 2_000},
}


def _at(seconds: float) -> str:
    return (START + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


class _Events:
    """A run's events in order, each with the tree's resources at that time."""

    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    def add(
        self,
        event_type: str,
        stage: str,
        status: str,
        seconds: float,
        *,
        cpu: float = 0.0,
        rss: int = GIB,
        **details: object,
    ) -> _Events:
        self.events.append(
            {
                "schema_version": 1,
                "event_id": f"event-{len(self.events)}",
                "run_id": "set by _run",
                "producer_id": "producer",
                "sequence": len(self.events) + 1,
                "timestamp": _at(seconds),
                "event_type": event_type,
                "stage_id": stage,
                "status": status,
                "message": None,
                "details": details,
                "resources": {
                    "cpu_user_seconds": cpu,
                    "cpu_system_seconds": 0.0,
                    "rss_bytes": rss,
                    "peak_rss_bytes": rss,
                },
            }
        )
        return self

    def stage(self, stage: str, status: str, seconds: float, **options) -> _Events:
        return self.add("stage", stage, status, seconds, **options)

    def heartbeat(
        self,
        seconds: float,
        stages: list[str],
        interval_peak: int,
        *,
        cores: float = 1.0,
        interval: float | None = 30.0,
    ) -> _Events:
        """A heartbeat at ``seconds``: the stage open then, and the tree's
        peak and the cores it used over the ``interval`` seconds before
        (``None``: a reading that does not say how long its interval was)."""
        reading = {
            "interval_seconds": interval,
            "late_seconds": 0.0,
            "stages": stages,
            "progress": None,
            "process_tree": {
                "processes": 3,
                "memory_bytes": interval_peak,
                "memory_peak_bytes": interval_peak,
                "interval_memory_peak_bytes": interval_peak,
                "cpu_user_cores": cores,
                "cpu_system_cores": 0.0,
                "disk_read_bytes": 0,
                "disk_written_bytes": 0,
            },
            "machine": {},
        }
        if interval is None:
            del reading["interval_seconds"]
        return self.add("heartbeat", stages[0], "progress", seconds, reading=reading)


def _run(
    events: _Events,
    *,
    pipeline: str = "us_fiscal_refresh",
    run_kind: str = "release",
    run_id: str = "populace-us-build-20261206T090000Z-0a1b2c3d",
    environment: dict[str, object] | None = None,
    resource_plan: object | None = None,
    country_code: str = "US",
) -> dict[str, object]:
    environment = DARWIN if environment is None else environment
    identity: dict[str, object] = {"git_commit": COMMIT, "modal_resources": None}
    if resource_plan is not None:
        identity["resource_plan"] = resource_plan
    created = {
        "schema_version": 1,
        "event_id": "created",
        "run_id": run_id,
        "producer_id": "producer",
        "sequence": 0,
        "timestamp": _at(0),
        "event_type": "run",
        "stage_id": "created",
        "status": "started",
        "message": None,
        "details": {"identity": identity, "environment": environment},
        "resources": None,
    }
    for event in events.events:
        event["run_id"] = run_id
    return {
        "run": {
            "run_id": run_id,
            "country_code": country_code,
            "pipeline": pipeline,
            "run_kind": run_kind,
            "status": "completed",
            "started_at": _at(0),
            "registered_at": _at(0),
            "environment": environment,
        },
        "events": [created, *events.events],
    }


def _figures(
    *,
    tree: int,
    main: int,
    child: int | None,
    cpu_user: float,
    cpu_system: float,
    wall: float,
    one_worker: int | None = None,
) -> dict[str, object]:
    """The build's stage-end figures; a build from before tracker task
    3.1 · 2 sent no ``main_and_largest_child_peak_footprint_bytes``, which
    ``one_worker`` of ``None`` leaves out."""
    figures: dict[str, object] = {
        "tree_peak_footprint_bytes": tree,
        "main_process_peak_footprint_bytes": main,
        "largest_child_peak_footprint_bytes": child,
        "tree_cpu_user_seconds": cpu_user,
        "tree_cpu_system_seconds": cpu_system,
        "footprint_readings": 200,
        "wall_seconds": wall,
    }
    if one_worker is not None:
        figures["main_and_largest_child_peak_footprint_bytes"] = one_worker
    return figures


def _only(readings, stage: str):
    matches = [keyed for keyed in readings if keyed.key.stage == stage]
    assert len(matches) == 1, f"{len(matches)} reading(s) of {stage!r}"
    return matches[0]


def test_a_stage_end_with_the_builds_figures_is_read_from_them() -> None:
    events = (
        _Events()
        .stage("target_compilation", "started", 10, cpu=100.0)
        .heartbeat(40, ["target_compilation"], 99 * GIB)
        .stage(
            "target_compilation",
            "completed",
            110,
            cpu=900.0,
            **_figures(
                tree=80 * GIB,
                main=60 * GIB,
                child=GIB // 4,
                cpu_user=700.0,
                cpu_system=50.0,
                wall=100.5,
            ),
        )
    )
    result = readings_from_run(_run(events, resource_plan=FULL_RELEASE_PLAN))
    assert result.skipped is None
    keyed = _only(result.readings, "target_compilation")
    assert keyed.key == StageKey(
        pipeline="us_fiscal_refresh",
        run_kind="release",
        stage="target_compilation",
        sample_fraction=1.0,
        batch_band=None,
    )
    assert not keyed.pooled
    reading = keyed.reading
    assert reading.run_id == "populace-us-build-20261206T090000Z-0a1b2c3d"
    assert reading.run_started_at == _at(0)
    assert reading.stage_ended_at == _at(110)
    assert reading.commit == COMMIT
    # The build's own figures win over the emitter's coarser heartbeat.
    assert (reading.tree_peak.bytes, reading.tree_peak.measure) == (
        80 * GIB,
        "footprint",
    )
    assert reading.tree_peak.source == "stage_end_figures"
    assert reading.main_process_peak.bytes == 60 * GIB
    assert reading.worker_peak is None
    assert (reading.cpu_seconds.seconds, reading.cpu_seconds.source) == (
        750.0,
        "stage_end_figures",
    )
    assert reading.wall_seconds == 100.5
    assert reading.threads == "16"
    assert reading.batch_size is None
    assert reading.machine == {
        "kind": "local",
        "os": "Darwin",
        "architecture": "arm64",
        "cpu_model": "Apple M5 Max",
        "logical_cpus": 18,
        "memory_total_bytes": 128 * GIB,
    }


def _one_worker_peak(gib: float) -> Peak:
    return Peak(int(gib * GIB), "footprint", "stage_end_figures")


def test_a_stage_s_memory_with_one_worker_comes_from_the_build_s_figures() -> None:
    """Tracker task 3.1 · 2: the largest total, at one reading, of the build
    process and its largest child. A stage entered twice takes the larger;
    a stage whose figures predate it, or that only heartbeats measured, has
    none."""
    events = (
        _Events()
        .stage("materialize", "started", 0)
        .stage(
            "materialize",
            "completed",
            100,
            **_figures(
                tree=70 * GIB,
                main=40 * GIB,
                child=16 * GIB,
                cpu_user=10.0,
                cpu_system=1.0,
                wall=100.0,
                one_worker=44 * GIB,
            ),
        )
        .stage("calibrate", "started", 100)
        .stage(
            "calibrate",
            "completed",
            150,
            **_figures(
                tree=30 * GIB,
                main=28 * GIB,
                child=GIB,
                cpu_user=10.0,
                cpu_system=1.0,
                wall=50.0,
                one_worker=28 * GIB,
            ),
        )
        .stage("materialize", "started", 150)
        .stage(
            "materialize",
            "completed",
            200,
            **_figures(
                tree=50 * GIB,
                main=30 * GIB,
                child=20 * GIB,
                cpu_user=10.0,
                cpu_system=1.0,
                wall=50.0,
                one_worker=47 * GIB,
            ),
        )
        .stage("qa", "started", 200)
        .stage(
            "qa",
            "completed",
            250,
            **_figures(
                tree=30 * GIB,
                main=28 * GIB,
                child=GIB,
                cpu_user=10.0,
                cpu_system=1.0,
                wall=50.0,
            ),
        )
        .stage("finalize", "started", 250)
        .heartbeat(280, ["finalize"], 33 * GIB)
        .stage("finalize", "completed", 290)
    )
    readings = readings_from_run(
        _run(events, pipeline="us_acs_local_release", run_kind="build")
    ).readings
    assert _only(readings, "materialize").reading.one_worker_peak == (
        _one_worker_peak(47)
    )
    assert _only(readings, "calibrate").reading.one_worker_peak == _one_worker_peak(28)
    assert _only(readings, "qa").reading.one_worker_peak is None
    assert _only(readings, "finalize").reading.one_worker_peak is None


def test_without_the_builds_figures_the_heartbeats_give_the_trees_peak() -> None:
    """Runs from before tracker task 1.8 · 2 send no stage figures: each
    heartbeat names the stage open when it was taken, the tree's peak
    footprint over its interval and the cores the tree used over it."""
    events = (
        _Events()
        .stage("org_wages_inputs", "started", 0, cpu=10.0)
        .heartbeat(30, ["org_wages_inputs"], 40 * GIB, cores=8.0)
        .heartbeat(60, ["org_wages_inputs"], 48 * GIB, cores=8.0)
        # A worker exited: on macOS its CPU time leaves the events' total.
        .stage("org_wages_inputs", "completed", 70, cpu=5.0)
        .stage("source_inputs", "started", 70, cpu=5.0)
        .heartbeat(90, ["source_inputs"], 20 * GIB, cores=2.0)
        .heartbeat(100, ["source_inputs"], 19 * GIB, cores=3.0, interval=10.0)
        .stage("source_inputs", "completed", 100, cpu=65.0)
    )
    result = readings_from_run(_run(events))
    reading = _only(result.readings, "org_wages_inputs").reading
    assert (
        reading.tree_peak.bytes,
        reading.tree_peak.measure,
        reading.tree_peak.source,
    ) == (48 * GIB, "footprint", "heartbeat_readings")
    assert reading.main_process_peak is None
    # The cores of each heartbeat over the part of its interval in the stage:
    # 8 cores for 60 seconds, then 2 cores for the 10 seconds of the third
    # heartbeat's interval before the stage ended.
    assert (reading.cpu_seconds.seconds, reading.cpu_seconds.source) == (
        500.0,
        "heartbeat_readings",
    )
    assert reading.wall_seconds == 70.0
    assert reading.threads is None
    source = _only(result.readings, "source_inputs").reading
    assert source.tree_peak.bytes == 20 * GIB
    assert source.cpu_seconds.seconds == 2.0 * 20 + 3.0 * 10


def test_heartbeats_on_linux_measure_resident_memory() -> None:
    """The emitter's tree reading is the footprint on macOS and the resident
    memory elsewhere."""
    events = (
        _Events()
        .stage("build_multispine", "started", 0)
        .heartbeat(30, ["build_multispine"], 50 * GIB)
        .stage("build_multispine", "completed", 40)
    )
    result = readings_from_run(
        _run(
            events,
            pipeline="us_acs_multispine_staging",
            run_kind="build",
            environment=LINUX,
        )
    )
    reading = _only(result.readings, "build_multispine").reading
    assert (reading.tree_peak.bytes, reading.tree_peak.measure) == (50 * GIB, "rss")
    assert reading.machine["os"] == "Linux"
    assert reading.machine["logical_cpus"] == 4


def test_a_stage_too_short_for_a_heartbeat_takes_its_events_resident_memory() -> None:
    events = (
        _Events()
        .stage("release_gates", "started", 0, rss=14 * GIB, cpu=5.0)
        .stage("release_gates", "completed", 2, rss=16 * GIB, cpu=9.0)
    )
    reading = _only(readings_from_run(_run(events)).readings, "release_gates").reading
    assert (
        reading.tree_peak.bytes,
        reading.tree_peak.measure,
        reading.tree_peak.source,
    ) == (16 * GIB, "rss", "stage_events")
    # And its CPU seconds from the same events.
    assert (reading.cpu_seconds.seconds, reading.cpu_seconds.source) == (
        4.0,
        "stage_events",
    )


def test_only_stages_that_completed_are_read() -> None:
    events = (
        _Events()
        .stage("source_inputs", "started", 0)
        .stage("source_inputs", "completed", 0)
        .stage("calibrating", "started", 0)
        .heartbeat(30, ["calibrating"], 30 * GIB)
        .stage("calibrating", "failed", 40)
        .stage("export_dataset", "started", 40)
        .heartbeat(60, ["export_dataset"], 20 * GIB)
    )
    readings = readings_from_run(_run(events)).readings
    assert [keyed.key.stage for keyed in readings] == ["source_inputs"]


def test_a_stage_entered_twice_has_its_largest_peak_and_its_total_time() -> None:
    events = (
        _Events()
        .stage("voluntary_filing_input", "started", 0)
        .heartbeat(20, ["voluntary_filing_input"], 9 * GIB, interval=20.0)
        .stage("voluntary_filing_input", "completed", 30)
        .stage("ssi_take_up", "started", 30)
        .heartbeat(50, ["ssi_take_up"], 15 * GIB)
        .stage("ssi_take_up", "completed", 60)
        .stage("voluntary_filing_input", "started", 60)
        .heartbeat(80, ["voluntary_filing_input"], 12 * GIB)
        .heartbeat(100, ["voluntary_filing_input"], 11 * GIB, interval=20.0)
        .stage("voluntary_filing_input", "completed", 100)
    )
    reading = _only(
        readings_from_run(_run(events)).readings, "voluntary_filing_input"
    ).reading
    # The heartbeat taken at 50 seconds, while the other stage was open,
    # covers the 30 seconds before it: the first entry's last 10 among them.
    assert reading.tree_peak.bytes == 15 * GIB
    assert reading.wall_seconds == 70.0
    # One core over the 30 seconds and the 40 seconds the stage was open.
    assert (reading.cpu_seconds.seconds, reading.cpu_seconds.source) == (
        70.0,
        "heartbeat_readings",
    )
    assert reading.stage_ended_at == _at(100)


def test_a_stage_keeps_the_peak_its_last_seconds_reached() -> None:
    """A heartbeat's peak covers the seconds before it was taken, so the
    heartbeat taken after a stage ended holds the stage's last seconds. The
    base's post-clone steps each peaked just before they ended (review round
    1 of tracker task 2.6 · 1)."""
    events = (
        _Events()
        .stage("adult_care_post_clone", "started", 0)
        .heartbeat(30, ["adult_care_post_clone"], 4 * GIB)
        .stage("adult_care_post_clone", "completed", 45)
        .stage("disability_benefits_post_clone", "started", 45)
        # Half of this interval, 30 to 60 seconds, is the step before.
        .heartbeat(60, ["disability_benefits_post_clone"], 15 * GIB)
        # This interval, 60 to 90 seconds, lies after the step before ended.
        .heartbeat(90, ["disability_benefits_post_clone"], 20 * GIB)
        .stage("disability_benefits_post_clone", "completed", 100)
    )
    readings = readings_from_run(
        _run(events, pipeline="us_puf_support_base", run_kind="build")
    ).readings
    earlier = _only(readings, "adult_care_post_clone").reading
    assert (earlier.tree_peak.bytes, earlier.tree_peak.source) == (
        15 * GIB,
        "heartbeat_readings",
    )
    later = _only(readings, "disability_benefits_post_clone").reading
    assert later.tree_peak.bytes == 20 * GIB


def test_a_short_step_s_tree_peak_is_at_least_its_own_process_peak() -> None:
    """A base step shorter than a heartbeat interval takes the tree's
    resident memory from its events (Anthony's decision of 5 December 2026),
    which the base sends before and after the step's own process runs. That
    process is part of the tree, so the tree's peak is at least its peak."""
    events = (
        _Events()
        .stage("source_construction", "started", 0)
        .heartbeat(30, ["source_construction"], 6 * GIB)
        .stage("source_construction", "completed", 40, rss=2 * GIB)
        .stage("capital_gains_tail_transfer", "started", 40, rss=2 * GIB)
        .stage(
            "capital_gains_tail_transfer",
            "completed",
            50,
            rss=2 * GIB,
            process_peak_rss_bytes=9 * GIB,
            process_peak_rss_method="ru_maxrss",
            process_cpu_user_seconds=8.0,
            process_cpu_system_seconds=1.0,
            children_cpu_user_seconds=0.0,
            children_cpu_system_seconds=0.0,
            wall_seconds=9.8,
        )
        .stage("capital_gain_distributions", "started", 50, rss=2 * GIB)
        .heartbeat(60, ["capital_gain_distributions"], 12 * GIB)
        .stage("capital_gain_distributions", "completed", 70, rss=2 * GIB)
    )
    reading = _only(
        readings_from_run(
            _run(events, pipeline="us_puf_support_base", run_kind="build")
        ).readings,
        "capital_gains_tail_transfer",
    ).reading
    assert (
        reading.tree_peak.bytes,
        reading.tree_peak.measure,
        reading.tree_peak.source,
    ) == (9 * GIB, "rss", "base_step_figures")
    assert reading.main_process_peak.bytes == 9 * GIB


def test_a_heartbeat_without_its_interval_counts_only_where_it_was_taken() -> None:
    """A reading that does not say how long its interval was is read as
    taken at one instant: its peak is the stage's open then, and it gives no
    CPU seconds."""
    events = (
        _Events()
        .stage("source_inputs", "started", 0, cpu=1.0)
        .heartbeat(30, ["source_inputs"], 10 * GIB, interval=None)
        .stage("source_inputs", "completed", 40, cpu=9.0)
        .stage("calibrating", "started", 40)
        .heartbeat(50, ["calibrating"], 20 * GIB, interval=None)
        # Its interval, 40 to 70 seconds, starts when the stage before ended.
        .heartbeat(70, ["calibrating"], 21 * GIB)
        .stage("calibrating", "completed", 80)
    )
    readings = readings_from_run(_run(events)).readings
    earlier = _only(readings, "source_inputs").reading
    assert earlier.tree_peak.bytes == 10 * GIB
    assert (earlier.cpu_seconds.seconds, earlier.cpu_seconds.source) == (
        8.0,
        "stage_events",
    )
    assert _only(readings, "calibrating").reading.tree_peak.bytes == 21 * GIB


def test_a_stage_open_at_a_heartbeat_in_one_entry_only_takes_its_largest_peak() -> None:
    """One entry is read from heartbeats (footprint), the other, open at no
    heartbeat, from its events (resident memory); the reading keeps the
    larger, with its own measure and source."""
    events = (
        _Events()
        .stage("voluntary_filing_input", "started", 0)
        .heartbeat(30, ["voluntary_filing_input"], 9 * GIB)
        .stage("voluntary_filing_input", "completed", 40)
        .stage("ssi_take_up", "started", 40)
        .heartbeat(70, ["ssi_take_up"], 5 * GIB)
        .stage("ssi_take_up", "completed", 75)
        .stage("voluntary_filing_input", "started", 75, rss=12 * GIB)
        .stage("voluntary_filing_input", "completed", 80, rss=11 * GIB)
    )
    reading = _only(
        readings_from_run(_run(events)).readings, "voluntary_filing_input"
    ).reading
    assert (
        reading.tree_peak.bytes,
        reading.tree_peak.measure,
        reading.tree_peak.source,
    ) == (12 * GIB, "rss", "stage_events")
    assert reading.wall_seconds == 45.0


def test_a_base_step_reads_its_own_process_from_the_step_figures() -> None:
    """The base runs each step in a process of its own and sends that
    process's figures when the step ends (tracker task 1.8 · 3)."""
    events = (
        _Events()
        .stage("primary_qrf_chain", "started", 0)
        .heartbeat(30, ["primary_qrf_chain"], 23 * GIB)
        .stage(
            "primary_qrf_chain",
            "completed",
            50,
            process_peak_rss_bytes=21 * GIB,
            process_peak_rss_method="ru_maxrss",
            process_cpu_user_seconds=30.0,
            process_cpu_system_seconds=2.0,
            children_cpu_user_seconds=5.0,
            children_cpu_system_seconds=1.0,
            wall_seconds=49.5,
        )
    )
    reading = _only(
        readings_from_run(
            _run(events, pipeline="us_puf_support_base", run_kind="build")
        ).readings,
        "primary_qrf_chain",
    ).reading
    assert (
        reading.main_process_peak.bytes,
        reading.main_process_peak.measure,
        reading.main_process_peak.source,
    ) == (21 * GIB, "rss", "base_step_figures")
    assert reading.tree_peak.bytes == 23 * GIB
    assert (reading.cpu_seconds.seconds, reading.cpu_seconds.source) == (
        38.0,
        "base_step_figures",
    )
    assert reading.wall_seconds == 49.5


def test_a_sample_run_is_read_under_its_sample_fraction() -> None:
    events = (
        _Events()
        .stage("calibrating", "started", 0)
        .heartbeat(30, ["calibrating"], 3 * GIB)
        .stage("calibrating", "completed", 40)
    )
    plan = {**FULL_RELEASE_PLAN, "sample": {"fraction": 0.05, "households": 17_646}}
    result = readings_from_run(
        _run(
            events,
            run_id="populace-us-sample-build-20261206T090000Z-0a1b2c3d",
            resource_plan=plan,
        )
    )
    assert result.skipped is None
    assert _only(result.readings, "calibrating").key.sample_fraction == 0.05


@pytest.mark.parametrize(
    "run_id",
    [
        "populace-us-sample-build-20261206T090000Z-0a1b2c3d",
        "populace-us-2024-sample-3b3de63-12693b9db03d-20261206T090000Z",
    ],
)
def test_a_sample_build_that_does_not_record_its_fraction_is_skipped(run_id) -> None:
    """Its figures are not a full build's, and its size is not known."""
    events = (
        _Events()
        .stage("calibrating", "started", 0)
        .heartbeat(30, ["calibrating"], 3 * GIB)
        .stage("calibrating", "completed", 40)
    )
    result = readings_from_run(
        _run(events, run_id=run_id, resource_plan=FULL_RELEASE_PLAN)
    )
    assert result.readings == ()
    assert result.skipped is not None and "sample" in result.skipped


def _scoring_events(*, workers: int | None = 6) -> _Events:
    """Two scoring stages with the build's figures. Pooled scoring reports
    each reform unit with the pool's workers; serial scoring reports its
    batches with no workers."""
    progress = {"done": 1, "total": 1, "unit": "scoring_batch"}
    if workers is not None:
        progress["workers"] = workers
    return (
        _Events()
        .stage("reform_coverage_smoke", "started", 0)
        .stage(
            "reform_coverage_smoke",
            "completed",
            100,
            **_figures(
                tree=20 * GIB,
                main=4 * GIB,
                child=3 * GIB,
                cpu_user=900.0,
                cpu_system=10.0,
                wall=100.0,
            ),
        )
        .stage("reform_validation", "started", 100)
        .add("progress", "post_export_scoring", "progress", 150, **progress)
        .stage(
            "reform_validation",
            "completed",
            300,
            **_figures(
                tree=30 * GIB,
                main=5 * GIB,
                child=6 * GIB,
                cpu_user=1_900.0,
                cpu_system=20.0,
                wall=200.0,
            ),
        )
    )


def _certification_plan(mode: str, batch_size: int | None) -> dict[str, object]:
    return {
        **FULL_RELEASE_PLAN,
        "post_export_workers": {
            "mode": mode,
            "chosen_by": "formula",
            "workers": None if mode == "serial" else 6,
            "maximum_batch_size": batch_size,
        },
    }


@pytest.mark.parametrize(
    ("batch_size", "band"), [(2_000, SMALL_BATCHES), (5_000, LARGE_BATCHES)]
)
def test_pooled_scoring_gives_the_pools_parent_and_worker_peaks(
    batch_size, band
) -> None:
    result = readings_from_run(
        _run(
            _scoring_events(),
            run_id="populace-us-2024-3b3de63-c-20261206T090000Z-certify",
            run_kind="certification",
            resource_plan=_certification_plan("pooled", batch_size),
        )
    )
    pool = _only(result.readings, "post_export_scoring")
    assert pool.pooled
    assert pool.key == StageKey(
        pipeline="us_fiscal_refresh",
        run_kind="certification",
        stage="post_export_scoring",
        sample_fraction=1.0,
        batch_band=band,
    )
    reading = pool.reading
    # The certifying process's largest peak, and the largest one worker held.
    assert reading.main_process_peak.bytes == 5 * GIB
    assert (reading.worker_peak.bytes, reading.worker_peak.source) == (
        6 * GIB,
        "stage_end_figures",
    )
    assert reading.tree_peak.bytes == 30 * GIB
    assert reading.cpu_seconds.seconds == 2_830.0
    assert reading.wall_seconds == 300.0
    assert reading.batch_size == batch_size
    assert reading.stage_ended_at == _at(300)
    # Each scoring stage is read on its own too.
    assert not _only(result.readings, "reform_validation").pooled
    # Its scoring stages predate tracker task 3.1 · 2's figure.
    assert reading.one_worker_peak is None


def test_pooled_scoring_s_memory_with_one_worker_is_its_stages_largest() -> None:
    events = _scoring_events()
    ends = [
        event
        for event in events.events
        if event["event_type"] == "stage" and event["status"] == "completed"
    ]
    ends[0]["details"]["main_and_largest_child_peak_footprint_bytes"] = 7 * GIB
    ends[1]["details"]["main_and_largest_child_peak_footprint_bytes"] = 9 * GIB
    result = readings_from_run(
        _run(
            events,
            run_id="populace-us-2024-3b3de63-c-20261206T090000Z-certify",
            run_kind="certification",
            resource_plan=_certification_plan("pooled", 2_000),
        )
    )
    pool = _only(result.readings, "post_export_scoring").reading
    assert pool.one_worker_peak == _one_worker_peak(9)


def test_serial_scoring_and_scoring_without_stage_figures_give_no_pool_reading() -> (
    None
):
    serial = readings_from_run(
        _run(
            _scoring_events(workers=None),
            run_kind="certification",
            resource_plan=_certification_plan("serial", 2_000),
        )
    )
    # Each scoring stage is read; the pool is not, as no pool ran.
    assert {keyed.key.stage for keyed in serial.readings} == {
        "reform_coverage_smoke",
        "reform_validation",
    }
    # A pooled run from before the build sent its figures: the heartbeats
    # cannot tell the certifying process from its workers.
    heartbeat_only = (
        _Events()
        .stage("reform_coverage_smoke", "started", 0)
        .heartbeat(30, ["reform_coverage_smoke"], 20 * GIB)
        .stage("reform_coverage_smoke", "completed", 40)
    )
    pooled = readings_from_run(
        _run(
            heartbeat_only,
            run_kind="certification",
            resource_plan=_certification_plan("pooled", 2_000),
        )
    )
    assert {keyed.key.stage for keyed in pooled.readings} == {"reform_coverage_smoke"}


def test_a_pooled_plan_whose_pool_never_started_gives_no_pool_reading() -> None:
    """A pooled certification whose consumers opened no reform starts no
    pool, and its largest child is then the telemetry emitter, not a worker:
    the pool's entry is read only from a run whose scoring reported the
    pool's workers."""
    result = readings_from_run(
        _run(
            _scoring_events(workers=None),
            run_kind="certification",
            resource_plan=_certification_plan("pooled", 2_000),
        )
    )
    assert {keyed.key.stage for keyed in result.readings} == {
        "reform_coverage_smoke",
        "reform_validation",
    }


def _pool_report(peak: int | None) -> dict[str, object]:
    """A pool's report (``pool_report_record``) whose workers reached
    ``peak``."""
    return {
        "worker_starts": 9,
        "units_completed": 11,
        "failed_attempts": [],
        "max_live_workers": 9,
        "peak_worker_memory_bytes": peak,
        "workers_stopped_over_cap": 0,
    }


def _stage_start_plan(
    stage: str, mode: str = "pooled", batch_size: int | None = 2_000
) -> dict[str, object]:
    return {
        "stage": stage,
        "mode": mode,
        "chosen_by": "planner",
        "workers": None if mode == "serial" else 9,
        "maximum_batch_size": batch_size,
    }


def _stage_start_pool_events(*, batch_size: int | None = 2_000) -> _Events:
    """A release build whose December SSI run, target compilation and
    December SSI rerun after calibration ran pooled: each reports its plan
    when it starts and its plan and pool report once its pool has closed, as
    progress within its telemetry stage, and each stage sends the build's
    figures when it ends."""
    compilation = _stage_start_plan("pooled_target_compilation", batch_size=batch_size)
    ssi = _stage_start_plan("december_ssi_amounts", batch_size=batch_size)
    return (
        _Events()
        .stage("ssi_take_up", "started", 0)
        .stage(
            "ssi_take_up",
            "progress",
            10,
            pool_records={"december_ssi_amounts": {"plan": ssi}},
        )
        .stage(
            "ssi_take_up",
            "progress",
            90,
            pool_records={
                "december_ssi_amounts": {"plan": ssi, "pool": _pool_report(4 * GIB)}
            },
        )
        .stage(
            "ssi_take_up",
            "completed",
            100,
            **_figures(
                tree=60 * GIB,
                main=22 * GIB,
                child=5 * GIB,
                cpu_user=1_000.0,
                cpu_system=10.0,
                wall=100.0,
            ),
        )
        .stage("target_compilation", "started", 100)
        .stage(
            "target_compilation",
            "progress",
            110,
            pool_records={"pooled_target_compilation": {"plan": compilation}},
        )
        .stage(
            "target_compilation",
            "progress",
            290,
            pool_records={
                "pooled_target_compilation": {
                    "plan": compilation,
                    "units": {"base": 177, "reform": 46, "reform_unit_batches": 8},
                    "pool": _pool_report(6 * GIB),
                }
            },
        )
        .stage(
            "target_compilation",
            "completed",
            300,
            **_figures(
                tree=80 * GIB,
                main=40 * GIB,
                child=7 * GIB,
                cpu_user=9_000.0,
                cpu_system=50.0,
                wall=200.0,
            ),
        )
        .stage("take_up_final_diagnostics", "started", 300)
        .stage(
            "take_up_final_diagnostics",
            "progress",
            390,
            pool_records={
                "december_ssi_amounts_after_calibration": {
                    "plan": ssi,
                    "pool": _pool_report(int(4.5 * GIB)),
                }
            },
        )
        .stage(
            "take_up_final_diagnostics",
            "completed",
            400,
            **_figures(
                tree=50 * GIB,
                main=25 * GIB,
                child=5 * GIB,
                cpu_user=800.0,
                cpu_system=10.0,
                wall=100.0,
            ),
        )
    )


@pytest.mark.parametrize(
    ("batch_size", "band"), [(2_000, SMALL_BATCHES), (5_000, LARGE_BATCHES)]
)
def test_a_pooled_compilation_and_input_run_give_their_pools_readings(
    batch_size, band
) -> None:
    """Tracker task 2.6 · 5 (Anthony, 9 December 2026): the pool's entry
    takes the build process's peak from the figures its telemetry stage sent
    when it ended, and one worker's peak from the pool's own report. The
    stage holds other work besides the pool, so no CPU or wall seconds are
    read for the pool. A run's rerun after calibration is the same run's
    pool: one reading of the larger figures."""
    result = readings_from_run(
        _run(
            _stage_start_pool_events(batch_size=batch_size),
            resource_plan=FULL_RELEASE_PLAN,
        )
    )
    compilation = _only(result.readings, "pooled_target_compilation")
    assert compilation.pooled
    assert compilation.key == StageKey(
        pipeline="us_fiscal_refresh",
        run_kind="release",
        stage="pooled_target_compilation",
        sample_fraction=1.0,
        batch_band=band,
    )
    reading = compilation.reading
    assert (
        reading.main_process_peak.bytes,
        reading.main_process_peak.measure,
        reading.main_process_peak.source,
    ) == (40 * GIB, "footprint", "stage_end_figures")
    assert (
        reading.worker_peak.bytes,
        reading.worker_peak.measure,
        reading.worker_peak.source,
    ) == (6 * GIB, "footprint", "pool_report")
    assert reading.tree_peak.bytes == 80 * GIB
    assert reading.cpu_seconds is None
    assert reading.wall_seconds is None
    assert reading.batch_size == batch_size
    assert reading.stage_ended_at == _at(300)
    ssi = _only(result.readings, "december_ssi_amounts")
    assert ssi.pooled
    assert ssi.key.batch_band == band
    assert ssi.reading.main_process_peak.bytes == 25 * GIB
    assert ssi.reading.worker_peak.bytes == int(4.5 * GIB)
    assert ssi.reading.tree_peak.bytes == 60 * GIB
    assert ssi.reading.stage_ended_at == _at(400)
    # Each telemetry stage is read on its own too.
    for stage in ("ssi_take_up", "target_compilation", "take_up_final_diagnostics"):
        assert not _only(result.readings, stage).pooled
    assert "december_ssi_amounts_after_calibration" not in {
        keyed.key.stage for keyed in result.readings
    }
    # Their stages' figures predate tracker task 3.1 · 2.
    assert compilation.reading.one_worker_peak is None


def test_a_stage_start_pool_s_memory_with_one_worker_is_its_stages_largest() -> None:
    events = _stage_start_pool_events()
    sizes = {"ssi_take_up": 31, "take_up_final_diagnostics": 33}
    for event in events.events:
        if event["status"] == "completed" and event["stage_id"] in sizes:
            event["details"]["main_and_largest_child_peak_footprint_bytes"] = (
                sizes[event["stage_id"]] * GIB
            )
    result = readings_from_run(_run(events, resource_plan=FULL_RELEASE_PLAN))
    ssi = _only(result.readings, "december_ssi_amounts").reading
    assert ssi.one_worker_peak == _one_worker_peak(33)
    # Target compilation's stage sent no such figure.
    assert (
        _only(result.readings, "pooled_target_compilation").reading.one_worker_peak
        is None
    )


# ---------------------------------------------------------------------------
# The local-area release build's pools (tracker task 3.1 · 2)
# ---------------------------------------------------------------------------


def _local_plan(
    stage: str, mode: str = "pooled", maximum_batch_size: int | None = 40_000
) -> dict[str, object]:
    """A local-area pool's plan (``PooledStagePlan.record``)."""
    return {
        "stage": stage,
        "mode": mode,
        "chosen_by": "planner",
        "workers": None if mode == "serial" else 4,
        "maximum_batch_size": maximum_batch_size,
        "worker_peak_bytes": 16 * GIB,
    }


def _local_pool_events(*, materialize_ends: str = "completed") -> _Events:
    """A local-area release build's ``materialize``: the SSI and Medicaid
    take-up step's four engine runs (the donor households', then the ACS
    households'), the ACA step's two (tracker task 3.1 · 5), the SNAP
    take-up step's two, then the matrix chunks, each reporting its plan and,
    once its pool has closed, its plan and report as progress of the
    stage."""
    events = _Events().stage("materialize", "started", 0)
    seconds = 10
    for name, peak_gib in (
        ("december_ssi_amounts", 5),
        ("medicaid_eligibility", 4),
        ("december_ssi_amounts", 6),
        ("medicaid_eligibility", 3),
        ("aca_source_inputs", 2),
        ("aca_source_inputs", 7),
        ("snap_eligibility", 2),
        ("snap_eligibility", 7),
        ("materialize_chunks", 9),
    ):
        plan = _local_plan(
            name, maximum_batch_size=2_000 if name == "materialize_chunks" else 40_000
        )
        events.stage(
            "materialize",
            "progress",
            seconds,
            pool_records={name: {"plan": plan}},
        )
        events.stage(
            "materialize",
            "progress",
            seconds + 5,
            pool_records={name: {"plan": plan, "pool": _pool_report(peak_gib * GIB)}},
        )
        seconds += 10
    events.stage(
        "materialize",
        materialize_ends,
        100,
        **_figures(
            tree=70 * GIB,
            main=30 * GIB,
            child=16 * GIB,
            cpu_user=1_000.0,
            cpu_system=10.0,
            wall=100.0,
            one_worker=44 * GIB,
        ),
    )
    return events


def _local_run(events: _Events, **run) -> dict[str, object]:
    return _run(
        events,
        pipeline="us_acs_local_release",
        run_kind="build",
        run_id="us-acs-local-release-20261206T090000Z-0a1b2c3d",
        **run,
    )


def test_every_pool_s_records_are_read_from_one_detail() -> None:
    """Tracker task 3.1 · 2: every US pool planned when it starts, national
    and local-area, reports its plan and its pool's report under
    ``pool_records``, by its stage's name in the pooled-stage planner, in
    place of the release build's two details of its own."""
    assert stage_cost_readings.POOL_RECORDS_DETAIL == "pool_records"
    for old in ("TARGET_COMPILATION_DETAIL", "INPUT_RUN_DETAIL"):
        assert not hasattr(stage_cost_readings, old), old


def test_each_local_area_pool_gives_its_own_reading() -> None:
    """Each pool's entry under the local-area release build, looked up in
    the planner's local-area stages: the build process's, the tree's and
    one worker with the build process's peaks from the figures
    ``materialize`` sent when it ended, and the largest peak the pool's
    reports read from any worker over its runs, in the batch band of its
    plan's largest batch. ``materialize`` holds other work besides each
    pool, so no CPU or wall seconds are read for a pool."""
    from microcosm.build.pool_planner import LOCAL_AREA_STAGES

    result = readings_from_run(_local_run(_local_pool_events()))
    pools = {keyed.key.stage: keyed for keyed in result.readings if keyed.pooled}
    assert set(pools) == set(LOCAL_AREA_STAGES)
    for name, band, worker_gib, batch_size in (
        ("december_ssi_amounts", LARGE_BATCHES, 6, 40_000),
        ("medicaid_eligibility", LARGE_BATCHES, 4, 40_000),
        ("aca_source_inputs", LARGE_BATCHES, 7, 40_000),
        ("snap_eligibility", LARGE_BATCHES, 7, 40_000),
        ("materialize_chunks", SMALL_BATCHES, 9, 2_000),
    ):
        keyed = pools[name]
        assert keyed.key == StageKey(
            pipeline="us_acs_local_release",
            run_kind="build",
            stage=name,
            sample_fraction=1.0,
            batch_band=band,
        )
        reading = keyed.reading
        assert (reading.worker_peak.bytes, reading.worker_peak.source) == (
            worker_gib * GIB,
            "pool_report",
        )
        assert reading.main_process_peak == Peak(
            30 * GIB, "footprint", "stage_end_figures"
        )
        assert reading.tree_peak.bytes == 70 * GIB
        assert reading.one_worker_peak == _one_worker_peak(44)
        assert reading.cpu_seconds is None
        assert reading.wall_seconds is None
        assert reading.batch_size == batch_size
        assert reading.stage_ended_at == _at(100)
    assert not _only(result.readings, "materialize").pooled


def test_a_pool_is_looked_up_among_its_own_run_s_stages() -> None:
    """A stage is looked up by the run's pipeline and run kind: among the
    national stages that plan when they start in a national release build,
    and among the local-area stages in a local-area build. So the chunks
    give no reading in a national build, and the national stages' names in a
    local-area build are the local-area stages."""
    national = readings_from_run(
        _run(_local_pool_events(), resource_plan=FULL_RELEASE_PLAN)
    )
    pools = {keyed.key.stage: keyed for keyed in national.readings if keyed.pooled}
    assert set(pools) == {
        "december_ssi_amounts",
        "medicaid_eligibility",
        "aca_source_inputs",
        "snap_eligibility",
    }
    assert {keyed.key.pipeline for keyed in pools.values()} == {"us_fiscal_refresh"}
    local = readings_from_run(_local_run(_stage_start_pool_events()))
    local_pools = {keyed.key for keyed in local.readings if keyed.pooled}
    assert {key.stage for key in local_pools} == {"december_ssi_amounts"}
    assert {key.pipeline for key in local_pools} == {"us_acs_local_release"}
    certification = readings_from_run(
        _run(
            _local_pool_events(),
            run_kind="certification",
            resource_plan=FULL_RELEASE_PLAN,
        )
    )
    assert not any(keyed.pooled for keyed in certification.readings)


def test_a_local_area_pool_gives_no_reading_unless_its_report_and_stage_ended() -> None:
    """No reading for a plan that ran in the build process, a name that is
    not a local-area stage's (a national input run's only), or a
    ``materialize`` that failed."""
    events = (
        _Events()
        .stage("materialize", "started", 0)
        .stage(
            "materialize",
            "progress",
            10,
            pool_records={
                "december_ssi_amounts": {
                    "plan": _local_plan("december_ssi_amounts", "serial"),
                    "pool": None,
                }
            },
        )
        .stage(
            "materialize",
            "progress",
            20,
            pool_records={
                "other_health_insurance_premiums": {
                    "plan": _local_plan("other_health_insurance_premiums"),
                    "pool": _pool_report(4 * GIB),
                }
            },
        )
        .stage("materialize", "completed", 40)
    )
    local = readings_from_run(_local_run(events))
    assert not any(keyed.pooled for keyed in local.readings)
    failed = readings_from_run(
        _local_run(_local_pool_events(materialize_ends="failed"))
    )
    assert failed.readings == ()


def test_the_keys_pools_reported_under_before_are_not_read() -> None:
    """The release build's ``input_run_workers`` and
    ``target_compilation_workers`` give no pool reading. The collector holds
    one full-size release run whose pools reported under them, which finished
    on 16 December 2026 at 01:02 UTC. Tracker task 4.1 · 1 read its pools
    into the packaged model from a saved copy with the two keys renamed."""
    ssi = _stage_start_plan("december_ssi_amounts")
    compilation = _stage_start_plan("pooled_target_compilation")
    national = (
        _Events()
        .stage("ssi_take_up", "started", 0)
        .stage(
            "ssi_take_up",
            "progress",
            90,
            input_run_workers={
                "december_ssi_amounts": {"plan": ssi, "pool": _pool_report(4 * GIB)}
            },
        )
        .stage("ssi_take_up", "completed", 100)
        .stage("target_compilation", "started", 100)
        .stage(
            "target_compilation",
            "progress",
            290,
            target_compilation_workers={
                "plan": compilation,
                "pool": _pool_report(6 * GIB),
            },
        )
        .stage("target_compilation", "completed", 300)
    )
    result = readings_from_run(_run(national, resource_plan=FULL_RELEASE_PLAN))
    assert {keyed.key.stage for keyed in result.readings} == {
        "ssi_take_up",
        "target_compilation",
    }


def _add_compilation_pool(
    events: _Events,
    stage: str,
    start: float,
    *,
    worker_gib: int,
    main_gib: int,
    tree_gib: int,
) -> _Events:
    """``events`` with ``stage`` (``target_compilation``, or the export
    audit's ``post_export_audit``) compiling in a pool whose workers reached
    ``worker_gib``, and ending with the build's figures."""
    plan = _stage_start_plan("pooled_target_compilation")
    return (
        events.stage(stage, "started", start)
        .stage(
            stage,
            "progress",
            start + 10,
            pool_records={"pooled_target_compilation": {"plan": plan}},
        )
        .stage(
            stage,
            "progress",
            start + 90,
            pool_records={
                "pooled_target_compilation": {
                    "plan": plan,
                    "units": {"base": 177, "reform": 46, "reform_unit_batches": 8},
                    "pool": _pool_report(worker_gib * GIB),
                }
            },
        )
        .stage(
            stage,
            "completed",
            start + 100,
            **_figures(
                tree=tree_gib * GIB,
                main=main_gib * GIB,
                child=worker_gib * GIB,
                cpu_user=100.0,
                cpu_system=1.0,
                wall=100.0,
            ),
        )
    )


def test_the_build_s_and_the_export_audit_s_compilations_give_one_reading() -> None:
    """Target compilation plans its pool twice in a release build: in its
    own stage and in the export audit's. Both are the same pool's figures,
    so they give one reading of the larger peaks, ending when the later
    stage ended."""
    events = _add_compilation_pool(
        _Events(), "target_compilation", 0, worker_gib=6, main_gib=40, tree_gib=80
    )
    _add_compilation_pool(
        events, "post_export_audit", 200, worker_gib=7, main_gib=45, tree_gib=70
    )
    result = readings_from_run(_run(events, resource_plan=FULL_RELEASE_PLAN))
    compilation = _only(result.readings, "pooled_target_compilation")
    assert compilation.key.batch_band == SMALL_BATCHES
    reading = compilation.reading
    assert reading.worker_peak.bytes == 7 * GIB
    assert reading.main_process_peak.bytes == 45 * GIB
    assert reading.tree_peak.bytes == 80 * GIB
    assert reading.stage_ended_at == _at(300)


def test_a_pool_that_reported_no_worker_peak_or_did_not_end_gives_no_reading() -> None:
    """Only a pool whose report reached telemetry, with a worker's peak, in
    a stage that completed gives a reading; a plan that ran in the build
    process gives none."""
    serial = _stage_start_plan("snap_eligibility", mode="serial")
    pooled = _stage_start_plan("medicaid_eligibility")
    events = (
        _Events()
        .stage("snap_state_take_up", "started", 0)
        .stage(
            "snap_state_take_up",
            "progress",
            10,
            pool_records={"snap_eligibility": {"plan": serial, "pool": None}},
        )
        .stage("snap_state_take_up", "completed", 100)
        .stage("medicaid_take_up", "started", 100)
        .stage(
            "medicaid_take_up",
            "progress",
            150,
            pool_records={
                "medicaid_eligibility": {"plan": pooled, "pool": _pool_report(None)}
            },
        )
        .stage("medicaid_take_up", "completed", 200)
        .stage("source_inputs", "started", 200)
        .stage(
            "source_inputs",
            "progress",
            250,
            pool_records={
                "aca_source_inputs": {
                    "plan": _stage_start_plan("aca_source_inputs"),
                    "pool": _pool_report(4 * GIB),
                }
            },
        )
        .stage("source_inputs", "failed", 260)
        .stage("other_health_insurance_inputs", "started", 300)
        .stage(
            "other_health_insurance_inputs",
            "progress",
            310,
            pool_records={
                "not_an_input_run": {
                    "plan": _stage_start_plan("not_an_input_run"),
                    "pool": _pool_report(4 * GIB),
                }
            },
        )
        .stage("other_health_insurance_inputs", "completed", 400)
    )
    result = readings_from_run(_run(events, resource_plan=FULL_RELEASE_PLAN))
    assert {keyed.key.stage for keyed in result.readings} == {
        "snap_state_take_up",
        "medicaid_take_up",
        "other_health_insurance_inputs",
    }
    # A certification run's report is not a release build's pool.
    certification = readings_from_run(
        _run(
            _stage_start_pool_events(),
            run_kind="certification",
            resource_plan=FULL_RELEASE_PLAN,
        )
    )
    assert not any(keyed.pooled for keyed in certification.readings)


def test_a_run_with_a_household_limit_is_skipped() -> None:
    """A smoke run capped at a number of households (the base's
    --asec-max-households, the ACS staging's --max-households) is not a
    full build, and no fraction says how much smaller it is."""
    events = (
        _Events()
        .stage("pre_clone_enrichment", "started", 0)
        .heartbeat(30, ["pre_clone_enrichment"], GIB)
        .stage("pre_clone_enrichment", "completed", 40)
    )
    plan = {
        **FULL_RELEASE_PLAN,
        "household_limit": {"option": "--asec-max-households", "households": 1_000},
    }
    result = readings_from_run(
        _run(
            events,
            pipeline="us_puf_support_base",
            run_kind="build",
            resource_plan=plan,
        )
    )
    assert result.readings == ()
    assert result.skipped is not None
    assert "--asec-max-households" in result.skipped


# ---------------------------------------------------------------------------
# Modal runs whose figures do not say threads were left out (tracker task
# 5.2 · 3)
# ---------------------------------------------------------------------------

#: What ``materialize`` sent when it ended in
#: ``us-steps-sample-local-area-15dab735d.materialize``, a Modal run of
#: 25 December 2026 at sample fraction 0.04 (tracker task 4.2 · 4). gVisor,
#: which runs Modal's containers, listed each worker's threads as children of
#: the build process, and the recorder then read each of them as a process:
#: the tree peak counts each worker once for each of its threads.
MODAL_MATERIALIZE_FIGURES = _figures(
    tree=802_722_066_432,
    main=10_660_839_424,
    child=4_466_307_072,
    cpu_user=8544.78,
    cpu_system=2003.15,
    wall=5534.517,
)


def _materialize_run(
    environment: dict[str, object],
    *,
    run_id: str = "us-acs-local-release-20261206T090000Z-0a1b2c3d",
    resource_plan: dict[str, object] | None = None,
    **figures: object,
) -> dict:
    """A local-area release build, at sample fraction 0.04 unless
    ``resource_plan`` says otherwise, whose one stage, ``materialize``, ends
    with :data:`MODAL_MATERIALIZE_FIGURES` and ``figures``, on
    ``environment``'s machine."""
    events = (
        _Events()
        .stage("materialize", "started", 0)
        .stage(
            "materialize",
            "completed",
            5_535,
            **MODAL_MATERIALIZE_FIGURES,
            **figures,
        )
    )
    return _run(
        events,
        pipeline="us_acs_local_release",
        run_kind="build",
        run_id=run_id,
        environment=environment,
        resource_plan=(
            {"schema_version": 1, "sample": {"fraction": 0.04}}
            if resource_plan is None
            else resource_plan
        ),
    )


def test_a_modal_run_recorded_before_threads_were_left_out_is_skipped() -> None:
    """Since ac7dd7c76 the recorder's Linux process list keeps only
    processes, and since tracker task 5.2 · 3 each stage's figures say so
    (``linux_threads_left_out``). A Modal run whose figures do not say so
    gives no readings, since they may be from before ac7dd7c76; one whose
    figures say so is read, and so is a run off Modal without the field. A
    run that an earlier check skips keeps that check's reason."""
    for recorded_before in (
        _materialize_run(LINUX),
        _materialize_run(LINUX, linux_threads_left_out=False),
    ):
        skipped = readings_from_run(recorded_before)
        assert skipped.readings == ()
        assert skipped.skipped is not None
        assert "ac7dd7c76" in skipped.skipped
        assert "Modal container" in skipped.skipped

    recorded_after = readings_from_run(
        _materialize_run(LINUX, linux_threads_left_out=True)
    )
    assert recorded_after.skipped is None
    keyed = _only(recorded_after.readings, "materialize")
    assert keyed.key.sample_fraction == 0.04
    assert (keyed.reading.tree_peak.bytes, keyed.reading.tree_peak.source) == (
        802_722_066_432,
        "stage_end_figures",
    )

    # A Mac, and a Linux machine outside Modal, list only processes, so their
    # runs are read whatever commit recorded them.
    for off_modal in (DARWIN, {**LINUX, "kind": "local"}):
        result = readings_from_run(_materialize_run(off_modal))
        assert result.skipped is None
        assert len(result.readings) == 1

    # 4.2 · 4's staging run: its run ID carries -sample- and its plan records
    # no fraction, a check that comes before this one.
    staging = readings_from_run(
        _materialize_run(
            LINUX,
            run_id="us-steps-sample-staging-15dab735d.all",
            resource_plan={"schema_version": 1},
        )
    )
    assert staging.readings == ()
    assert staging.skipped is not None
    assert "-sample-" in staging.skipped
    assert "ac7dd7c76" not in staging.skipped

    # And the last of the earlier checks: a US run whose plan records a
    # household recipe, which only a UK run records.
    with_recipe = readings_from_run(
        _materialize_run(
            LINUX,
            resource_plan={
                "schema_version": 1,
                "sample": {"fraction": 0.04},
                "household_recipe": {"survey_years": 1, "household_copies": 1},
            },
        )
    )
    assert with_recipe.readings == ()
    assert with_recipe.skipped is not None
    assert "household_recipe" in with_recipe.skipped
    assert "ac7dd7c76" not in with_recipe.skipped


# ---------------------------------------------------------------------------
# Runs that are not a whole build, and UK builds (tracker task 3.2 · 1)
# ---------------------------------------------------------------------------

UK_SPINE_RUN = "uk-frs-spine-20261216T090000Z"
UK_CALIBRATION_RUN = "uk-frs-calibration-20261216T090000Z"
UK_PLAN = {
    **FULL_RELEASE_PLAN,
    "batch_size": None,
    "household_recipe": {"survey_years": 3, "household_copies": 5},
}


def _uk_events(*, nodes_reused: int | None = 0) -> _Events:
    """A UK build's step, then the end of a step that never started, which
    reports how many of the graph's steps loaded a stored result
    (``nodes_reused``): the calibration sends one when its graph has run.
    ``None`` leaves the count out."""
    events = (
        _Events()
        .stage("spine_graph", "started", 0)
        .heartbeat(30, ["spine_graph"], 6 * GIB)
        .stage("spine_graph", "completed", 40)
    )
    if nodes_reused is not None:
        events.stage(
            "graph_steps",
            "completed",
            41,
            nodes_total=12,
            nodes_reused=nodes_reused,
            nodes_computed=12 - nodes_reused,
        )
    return events


@pytest.mark.parametrize(
    ("country_code", "resource_plan", "reason"),
    [
        ("GB", UK_PLAN, "smoke"),
        ("US", FULL_RELEASE_PLAN, "smoke"),
        ("GB", None, "no resource plan"),
        (
            "GB",
            {key: value for key, value in UK_PLAN.items() if key != "household_recipe"},
            "resource plan records no household_recipe",
        ),
    ],
    ids=["UK with recipe", "US", "UK without plan", "UK without recipe"],
)
def test_a_smoke_run_is_skipped(country_code, resource_plan, reason) -> None:
    """A smoke run stops before the end of the build, so its figures are not
    a full build's, whatever its country. A UK smoke run without its recipe
    is skipped for the missing recipe (review round 3), as every UK run
    without one is."""
    result = readings_from_run(
        _run(
            _uk_events(),
            pipeline="uk-frs-spine",
            run_kind="smoke",
            run_id=UK_SPINE_RUN,
            resource_plan=resource_plan,
            country_code=country_code,
        )
    )
    assert result.readings == ()
    assert result.skipped is not None and reason in result.skipped


@pytest.mark.parametrize("country_code", ["US", "GB"])
def test_a_run_that_loaded_stored_steps_is_skipped(country_code) -> None:
    """A step that loads its stored result does not compute it, so a resumed
    run's figures are not a whole build's, whatever its country."""
    result = readings_from_run(
        _run(
            _uk_events(nodes_reused=4),
            pipeline="uk-frs-spine",
            run_kind="spine",
            run_id=UK_SPINE_RUN,
            resource_plan=UK_PLAN,
            country_code=country_code,
        )
    )
    assert result.readings == ()
    assert result.skipped is not None
    assert "nodes_reused" in result.skipped and "4" in result.skipped


def test_a_uk_run_with_no_resource_plan_is_skipped_for_its_missing_recipe() -> None:
    """A UK run that sends no resource plan says neither its survey years nor
    its household copies, so its readings would go into another build's
    entry."""
    result = readings_from_run(
        _run(
            _uk_events(),
            pipeline="uk-frs-spine",
            run_kind="spine",
            run_id=UK_SPINE_RUN,
            country_code="GB",
        )
    )
    assert result.readings == ()
    assert result.skipped is not None
    assert "no resource plan" in result.skipped
    assert "household_recipe" in result.skipped


def test_a_uk_calibration_whose_plan_has_no_recipe_is_skipped() -> None:
    """A UK calibration whose plan records no recipe does not say which
    households it calibrated; it is skipped, and the reason names the missing
    recipe."""
    plan = {key: value for key, value in UK_PLAN.items() if key != "household_recipe"}
    result = readings_from_run(
        _run(
            _uk_events(),
            pipeline="uk-frs-calibration",
            run_kind="calibration",
            run_id=UK_CALIBRATION_RUN,
            resource_plan=plan,
            country_code="GB",
        )
    )
    assert result.readings == ()
    assert result.skipped is not None
    assert "resource plan records no household_recipe" in result.skipped


@pytest.mark.parametrize(
    ("resource_plan", "reason"),
    [
        (None, "no resource plan"),
        (
            {key: value for key, value in UK_PLAN.items() if key != "household_recipe"},
            "resource plan records no household_recipe",
        ),
    ],
    ids=["no plan", "no recipe"],
)
def test_a_uk_run_without_its_recipe_is_skipped_for_it_even_after_reusing_steps(
    resource_plan, reason
) -> None:
    """Review round 1: a UK run that sent no plan, or no recipe in it, is
    skipped for the missing recipe, also when it loaded stored steps."""
    result = readings_from_run(
        _run(
            _uk_events(nodes_reused=3),
            pipeline="uk-frs-calibration",
            run_kind="calibration",
            run_id=UK_CALIBRATION_RUN,
            resource_plan=resource_plan,
            country_code="GB",
        )
    )
    assert result.readings == ()
    assert result.skipped is not None
    assert reason in result.skipped and "household_recipe" in result.skipped


def test_a_reuse_count_on_an_event_without_a_time_still_skips_the_run() -> None:
    """Review round 2: the reuse count is read from every event, also one the
    readings cannot place in time."""
    events = _uk_events(nodes_reused=2)
    del events.events[-1]["timestamp"]
    result = readings_from_run(
        _run(
            events,
            pipeline="uk-frs-spine",
            run_kind="spine",
            run_id=UK_SPINE_RUN,
            resource_plan=UK_PLAN,
            country_code="GB",
        )
    )
    assert result.readings == ()
    assert result.skipped is not None
    assert "nodes_reused 2" in result.skipped


def test_a_uk_run_whose_plan_is_not_an_object_is_skipped_as_sending_none() -> None:
    result = readings_from_run(
        _run(
            _uk_events(),
            pipeline="uk-frs-spine",
            run_kind="spine",
            run_id=UK_SPINE_RUN,
            resource_plan="16 cores",
            country_code="GB",
        )
    )
    assert result.readings == ()
    assert result.skipped is not None and "no resource plan" in result.skipped


def test_a_us_run_whose_plan_records_a_recipe_is_skipped() -> None:
    """Only a UK build records a household recipe, and the refresh tool takes
    an entry with survey years to hold UK runs; a US run whose plan records
    one is skipped instead of being filed under it."""
    events = (
        _Events()
        .stage("calibrating", "started", 0)
        .heartbeat(30, ["calibrating"], 3 * GIB)
        .stage("calibrating", "completed", 40)
    )
    result = readings_from_run(
        _run(
            events,
            resource_plan={
                **FULL_RELEASE_PLAN,
                "household_recipe": {"survey_years": 1, "household_copies": 1},
            },
        )
    )
    assert result.readings == ()
    assert result.skipped is not None
    assert "household_recipe" in result.skipped and "GB" in result.skipped


def test_a_uk_run_that_reports_no_reuse_count_is_skipped() -> None:
    """Without ``nodes_reused`` nothing says whether the run computed every
    step, so a UK run that reports none is skipped."""
    result = readings_from_run(
        _run(
            _uk_events(nodes_reused=None),
            pipeline="uk-frs-spine",
            run_kind="spine",
            run_id=UK_SPINE_RUN,
            resource_plan=UK_PLAN,
            country_code="GB",
        )
    )
    assert result.readings == ()
    assert result.skipped is not None and "nodes_reused" in result.skipped


@pytest.mark.parametrize(
    "recipe",
    [
        {"survey_years": 0, "household_copies": 5},
        {"survey_years": 3},
        {"survey_years": True, "household_copies": 5},
        {"survey_years": 3, "household_copies": 5.0},
        "3x5",
    ],
)
def test_a_run_whose_recipe_is_not_two_whole_numbers_is_skipped(recipe) -> None:
    result = readings_from_run(
        _run(
            _uk_events(),
            pipeline="uk-frs-spine",
            run_kind="spine",
            run_id=UK_SPINE_RUN,
            resource_plan={**UK_PLAN, "household_recipe": recipe},
            country_code="GB",
        )
    )
    assert result.readings == ()
    assert result.skipped is not None and "household_recipe" in result.skipped


def test_a_uk_build_is_read_under_its_survey_years_and_household_copies() -> None:
    """A UK build that records its recipe and computed every step gives a
    reading of each step it completed, keyed by its survey years and
    household copies. The end of a step that never started gives none."""
    result = readings_from_run(
        _run(
            _uk_events(),
            pipeline="uk-frs-spine",
            run_kind="spine",
            run_id=UK_SPINE_RUN,
            resource_plan=UK_PLAN,
            country_code="GB",
        )
    )
    assert result.skipped is None
    assert [keyed.key.stage for keyed in result.readings] == ["spine_graph"]
    keyed = result.readings[0]
    assert keyed.key == StageKey(
        pipeline="uk-frs-spine",
        run_kind="spine",
        stage="spine_graph",
        sample_fraction=1.0,
        batch_band=None,
        survey_years=3,
        household_copies=5,
    )
    assert keyed.reading.tree_peak.bytes == 6 * GIB
    assert keyed.reading.threads == "16"


@pytest.mark.parametrize("reports_reuse", [False, True], ids=["no count", "count 0"])
def test_a_us_build_names_no_survey_years_or_household_copies(reports_reuse) -> None:
    """A US build records no recipe and is read as before: both numbers are
    ``None``, whether or not it reports ``nodes_reused``."""
    events = (
        _Events()
        .stage("calibrating", "started", 0)
        .heartbeat(30, ["calibrating"], 3 * GIB)
        .stage("calibrating", "completed", 40)
    )
    if reports_reuse:
        events.stage("graph_steps", "completed", 41, nodes_reused=0)
    result = readings_from_run(_run(events, resource_plan=FULL_RELEASE_PLAN))
    assert result.skipped is None
    key = _only(result.readings, "calibrating").key
    assert (key.survey_years, key.household_copies) == (None, None)
