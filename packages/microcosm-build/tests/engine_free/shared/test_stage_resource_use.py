"""Each telemetry stage's memory footprint and CPU time over the build's process tree.

``microcosm.build.stage_resource_use`` reads the footprint of the build process
and every descendant, keeps each stage's peaks, and computes the tree's CPU
time during the stage. The telemetry adapter attaches the figures to the event
that ends each stage, and to a ``progress`` event while a long stage runs.
These tests drive the recorder with readings and a clock they choose, and the
adapter with the in-memory emitter; one test reads this process's own tree.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from microcosm.build import program_telemetry
from microcosm.build import stage_resource_use as resource_use
from microcosm.build.stage_resource_use import StageResourceRecorder, TreeFootprints
from microcosm.build.telemetry_emitter import LocalTelemetryEmitter, TelemetryRun
from test_support.microcosm_build.telemetry import FakeTelemetryEmitter
from test_support.paths import paths_for

FIGURE_NAMES = (
    "tree_peak_footprint_bytes",
    "main_process_peak_footprint_bytes",
    "largest_child_peak_footprint_bytes",
    "main_and_largest_child_peak_footprint_bytes",
    "tree_cpu_user_seconds",
    "tree_cpu_system_seconds",
    "footprint_readings",
    "wall_seconds",
    "linux_threads_left_out",
)


class ChosenReadings:
    """Footprint and CPU readings, and a clock, that a test sets as it goes."""

    def __init__(self) -> None:
        self.footprints = TreeFootprints(main_process_bytes=100, child_bytes=())
        self.cpu = (1.0, 0.5)
        self.now = 10.0

    def read_footprints(self) -> TreeFootprints:
        return self.footprints

    def read_cpu(self) -> tuple[float, float]:
        return self.cpu

    def clock(self) -> float:
        return self.now


def _recorder(readings: ChosenReadings, **options) -> StageResourceRecorder:
    return StageResourceRecorder(
        run_id="run-1",
        read_footprints=readings.read_footprints,
        read_cpu=readings.read_cpu,
        clock=readings.clock,
        **options,
    )


def _emitter_with(recorder: StageResourceRecorder | None) -> FakeTelemetryEmitter:
    return FakeTelemetryEmitter(
        TelemetryRun("run-1", "US", "us_fiscal_refresh"), stage_resources=recorder
    )


def _stage_events(emitter) -> list[tuple[str, str]]:
    return [
        (event["stage_id"], event["status"])
        for event in emitter.events
        if event["event_type"] == "stage"
    ]


def _event(emitter, stage_id: str, status: str) -> dict:
    [event] = [
        event
        for event in emitter.events
        if event["event_type"] == "stage"
        and event["stage_id"] == stage_id
        and event["status"] == status
    ]
    return event


# ---------------------------------------------------------------------------
# The recorder
# ---------------------------------------------------------------------------


def test_a_stage_records_its_peaks_cpu_time_and_elapsed_time() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings)

    recorder.start_stage("calibrate")
    readings.footprints = TreeFootprints(main_process_bytes=300, child_bytes=(50, 70))
    recorder.take_reading()
    readings.footprints = TreeFootprints(main_process_bytes=200, child_bytes=(400,))
    recorder.take_reading()
    readings.footprints = TreeFootprints(main_process_bytes=150, child_bytes=())
    readings.cpu = (4.25, 1.5)
    readings.now = 12.5
    figures = recorder.end_stage("completed")

    assert figures == {
        # 200 + 400 is the largest total at one reading; 300 + 50 + 70 is not.
        "tree_peak_footprint_bytes": 600,
        "main_process_peak_footprint_bytes": 300,
        "largest_child_peak_footprint_bytes": 400,
        "main_and_largest_child_peak_footprint_bytes": 600,
        "tree_cpu_user_seconds": 3.25,
        "tree_cpu_system_seconds": 1.0,
        # The start reading, the two between, and the end reading.
        "footprint_readings": 4,
        "wall_seconds": 2.5,
        "linux_threads_left_out": True,
    }
    assert recorder.current_stage is None
    assert recorder.completed_stages() == [
        {"run_id": "run-1", "stage_id": "calibrate", "status": "completed", **figures}
    ]


def test_a_stage_without_descendants_has_no_largest_child() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings)

    recorder.start_stage("qa")
    figures = recorder.end_stage("failed")

    assert figures["largest_child_peak_footprint_bytes"] is None
    assert figures["tree_peak_footprint_bytes"] == 100
    # The main process alone, with no child read.
    assert figures["main_and_largest_child_peak_footprint_bytes"] == 100
    assert recorder.completed_stages()[0]["status"] == "failed"


def test_a_reading_that_failed_is_not_counted() -> None:
    readings = ChosenReadings()
    readings.footprints = TreeFootprints(main_process_bytes=None, child_bytes=())
    recorder = _recorder(readings)

    recorder.start_stage("finalize")
    figures = recorder.end_stage("completed")

    assert figures["footprint_readings"] == 0
    assert figures["tree_peak_footprint_bytes"] is None
    assert figures["main_process_peak_footprint_bytes"] is None
    assert figures["main_and_largest_child_peak_footprint_bytes"] is None


def test_the_main_process_and_its_largest_child_are_added_at_one_reading() -> None:
    """Tracker task 3.1 · 2: what the main process and one worker held at the
    same moment. The largest total over the stage's readings of the main
    process and its largest child at that reading, never its two peaks added:
    here the main process peaks at 900 before its child starts, and the child
    peaks at 500 while the main process holds 200."""
    readings = ChosenReadings()
    recorder = _recorder(readings)

    recorder.start_stage("materialize")
    readings.footprints = TreeFootprints(main_process_bytes=900, child_bytes=(40,))
    recorder.take_reading()
    readings.footprints = TreeFootprints(
        main_process_bytes=200, child_bytes=(500, 450, 30)
    )
    recorder.take_reading()
    readings.footprints = TreeFootprints(main_process_bytes=None, child_bytes=(800,))
    recorder.take_reading()
    readings.footprints = TreeFootprints(main_process_bytes=150, child_bytes=())
    figures = recorder.end_stage("completed")

    assert figures["main_process_peak_footprint_bytes"] == 900
    assert figures["largest_child_peak_footprint_bytes"] == 800
    assert figures["tree_peak_footprint_bytes"] == 1_180
    # 900 + 40 at the first reading; 200 + 500 = 700 at the second. The
    # reading without the main process counts for no total, and 900 + 800,
    # the two peaks added, was never held.
    assert figures["main_and_largest_child_peak_footprint_bytes"] == 940


def test_a_stage_whose_main_process_was_never_read_has_no_one_worker_total() -> None:
    readings = ChosenReadings()
    readings.footprints = TreeFootprints(main_process_bytes=None, child_bytes=(700,))
    recorder = _recorder(readings)

    recorder.start_stage("qa")
    figures = recorder.end_stage("completed")

    assert figures["largest_child_peak_footprint_bytes"] == 700
    assert figures["main_and_largest_child_peak_footprint_bytes"] is None


def test_cpu_time_that_appears_to_fall_is_recorded_as_none_used() -> None:
    """On macOS a grandchild's CPU can leave the running total until its
    parent is waited for; a stage never records negative CPU time."""
    readings = ChosenReadings()
    recorder = _recorder(readings)

    recorder.start_stage("materialize")
    readings.cpu = (0.75, 0.25)
    figures = recorder.end_stage("completed")

    assert figures["tree_cpu_user_seconds"] == 0.0
    assert figures["tree_cpu_system_seconds"] == 0.0


def test_figures_so_far_leave_the_stage_open() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings)
    recorder.start_stage("calibrating")
    serial = recorder.current_serial

    readings.cpu = (2.0, 0.5)
    readings.now = 70.0
    so_far = recorder.figures_so_far(serial)

    assert so_far["tree_cpu_user_seconds"] == 1.0
    assert so_far["wall_seconds"] == 60.0
    assert recorder.current_stage == "calibrating"
    assert recorder.completed_stages() == []


def test_figures_so_far_for_a_stage_that_ended_are_none() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings)
    recorder.start_stage("qa")
    serial = recorder.current_serial
    recorder.end_stage("completed")
    recorder.start_stage("qa")

    # The same stage ID again is another stage: its serial differs.
    assert recorder.figures_so_far(serial) is None
    assert not recorder.is_current(serial)
    assert recorder.is_current(recorder.current_serial)


def test_a_stage_s_figures_say_threads_are_left_out() -> None:
    """Tracker task 5.2 · 3: since ac7dd7c76 the Linux process list keeps only
    processes, leaving out the threads gVisor lists as children, and each
    stage's figures now say so, so that a reader can tell them from figures
    that may have been recorded before then."""
    readings = ChosenReadings()
    recorder = _recorder(readings)
    recorder.start_stage("materialize")
    readings.now = 70.0
    so_far = recorder.figures_so_far(recorder.current_serial)
    readings.now = 80.0
    ended = recorder.end_stage("completed")

    assert so_far is not None and so_far["linux_threads_left_out"] is True
    assert ended is not None and ended["linux_threads_left_out"] is True
    assert list(ended)[-1] == "linux_threads_left_out"


def test_a_report_is_due_each_report_interval_after_the_stage_starts() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings, report_interval_seconds=60.0)
    recorder.start_stage("calibrating")
    serial = recorder.current_serial

    readings.now = 69.0
    assert recorder.due_report() is None
    readings.now = 70.0
    assert recorder.due_report() == ("calibrating", serial)
    assert recorder.due_report() is None
    readings.now = 130.0
    assert recorder.due_report() == ("calibrating", serial)


def test_a_stage_end_listener_receives_each_completed_entry() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings)
    received = []
    recorder.add_stage_end_listener(received.append)

    recorder.start_stage("materialize")
    recorder.end_stage("completed")

    assert received == recorder.completed_stages()


def test_a_failing_stage_end_listener_leaves_the_figures_in_place(capsys) -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings)

    def refuse(entry) -> None:
        raise OSError("checkpoint disk full")

    recorder.add_stage_end_listener(refuse)
    recorder.start_stage("materialize")
    figures = recorder.end_stage("completed")

    assert figures is not None and set(figures) == set(FIGURE_NAMES)
    assert recorder.completed_stages()[0]["stage_id"] == "materialize"
    assert "checkpoint disk full" in capsys.readouterr().err


def test_no_stage_starts_once_recording_finished() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings)
    recorder.finish()

    recorder.start_stage("package")

    assert recorder.current_stage is None
    assert recorder.end_stage("completed") is None


def test_the_background_thread_reads_and_reports_the_open_stage() -> None:
    readings = ChosenReadings()
    reported = []
    reported_once = threading.Event()

    def report(stage_id, serial, figures) -> None:
        reported.append((stage_id, figures))
        reported_once.set()

    recorder = StageResourceRecorder(
        run_id="run-1",
        read_footprints=readings.read_footprints,
        read_cpu=readings.read_cpu,
        reading_interval_seconds=0.01,
        report_interval_seconds=0.05,
    )
    recorder.start_stage("calibrating")
    readings.footprints = TreeFootprints(main_process_bytes=100, child_bytes=(900,))
    recorder.start_background_readings(report=report)
    try:
        assert reported_once.wait(timeout=5)
    finally:
        recorder.stop()

    stage_id, figures = reported[0]
    assert stage_id == "calibrating"
    assert figures["tree_peak_footprint_bytes"] == 1000
    assert figures["footprint_readings"] >= 2
    assert set(figures) == set(FIGURE_NAMES)
    assert recorder.current_stage == "calibrating"


def test_the_manifest_block_names_the_measure_and_the_interval() -> None:
    entries = [{"run_id": "run-1", "stage_id": "qa", "status": "completed"}]

    block = resource_use.stage_resource_use_block(entries)

    assert block == {
        "memory_measure": "footprint",
        "reading_interval_seconds": 0.5,
        "stages": entries,
    }
    assert block["stages"] is not entries


def test_readings_between_steps_raise_only_the_run_s_peak() -> None:
    """The background thread reads the tree whether or not a step is open, so
    the run's peak covers the work between steps (the UK household build's
    validation nodes, say). Each step's own figures, which telemetry and the
    US manifests carry, stay as they were."""
    readings = ChosenReadings()
    recorder = _recorder(readings)

    recorder.start_stage("materialize")
    first = recorder.end_stage("completed")
    readings.footprints = TreeFootprints(main_process_bytes=900, child_bytes=(50,))
    recorder.take_reading()
    readings.footprints = TreeFootprints(main_process_bytes=200, child_bytes=())
    recorder.start_stage("calibrate")
    second = recorder.end_stage("completed")

    assert first["tree_peak_footprint_bytes"] == 100
    assert second["tree_peak_footprint_bytes"] == 200
    assert second["footprint_readings"] == 2
    assert recorder.run_tree_peak_footprint_bytes == 950
    assert [
        entry["tree_peak_footprint_bytes"] for entry in recorder.completed_stages()
    ] == [
        100,
        200,
    ]


def test_the_run_s_peak_counts_the_readings_at_each_step_s_start_and_end() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings)
    assert recorder.run_tree_peak_footprint_bytes is None

    recorder.start_stage("qa")
    readings.footprints = TreeFootprints(main_process_bytes=300, child_bytes=(20,))
    recorder.end_stage("completed")

    assert recorder.run_tree_peak_footprint_bytes == 320


def test_a_reading_with_nothing_read_leaves_the_run_s_peak_unset() -> None:
    readings = ChosenReadings()
    readings.footprints = TreeFootprints(main_process_bytes=None, child_bytes=())
    recorder = _recorder(readings)

    recorder.take_reading()

    assert recorder.run_tree_peak_footprint_bytes is None


def test_a_reading_taken_while_one_step_ends_and_the_next_starts_counts_in_neither() -> (
    None
):
    """The background thread reads the process tree outside the recorder's
    lock, and the build's thread may end one step and start the next while
    it reads: that reading counts in the run's peak, but in neither step's
    figures, which telemetry and the US manifests carry."""
    readings = ChosenReadings()
    switch_during_the_next_read = {"pending": False}

    def read_footprints() -> TreeFootprints:
        if not switch_during_the_next_read["pending"]:
            return readings.footprints
        switch_during_the_next_read["pending"] = False
        recorder.end_stage("completed")
        recorder.start_stage("calibrate")
        return TreeFootprints(main_process_bytes=5000, child_bytes=())

    recorder = StageResourceRecorder(
        run_id="run-1",
        read_footprints=read_footprints,
        read_cpu=readings.read_cpu,
        clock=readings.clock,
    )
    recorder.start_stage("materialize")
    switch_during_the_next_read["pending"] = True
    recorder.take_reading()
    recorder.end_stage("completed")

    [first, second] = recorder.completed_stages()
    assert (first["stage_id"], second["stage_id"]) == ("materialize", "calibrate")
    for entry in (first, second):
        assert entry["tree_peak_footprint_bytes"] == 100
        assert entry["main_process_peak_footprint_bytes"] == 100
        assert entry["footprint_readings"] == 2
    assert recorder.run_tree_peak_footprint_bytes == 5000


def test_a_reading_listener_receives_the_running_step_s_figures_at_each_report() -> (
    None
):
    readings = ChosenReadings()
    recorder = _recorder(readings, report_interval_seconds=60.0)
    received = []
    recorder.add_reading_listener(received.append)
    recorder.start_stage("calibrating")

    readings.now = 69.0
    recorder.read_and_report()
    assert received == []
    readings.cpu = (3.0, 0.75)
    readings.now = 70.0
    recorder.read_and_report()

    assert received == [
        {
            "run_id": "run-1",
            "stage_id": "calibrating",
            "status": "running",
            "tree_peak_footprint_bytes": 100,
            "main_process_peak_footprint_bytes": 100,
            "largest_child_peak_footprint_bytes": None,
            "main_and_largest_child_peak_footprint_bytes": 100,
            "tree_cpu_user_seconds": 2.0,
            "tree_cpu_system_seconds": 0.25,
            # The start reading and one at each call.
            "footprint_readings": 3,
            "wall_seconds": 60.0,
            "linux_threads_left_out": True,
        }
    ]
    assert recorder.current_stage == "calibrating"
    assert recorder.completed_stages() == []


def test_a_reading_listener_hears_nothing_between_steps() -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings, report_interval_seconds=60.0)
    received = []
    recorder.add_reading_listener(received.append)
    recorder.start_stage("qa")
    recorder.end_stage("completed")

    readings.now = 200.0
    recorder.read_and_report()

    assert received == []


def test_a_failing_reading_listener_warns_and_the_recording_goes_on(capsys) -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings, report_interval_seconds=60.0)

    def refuse(entry) -> None:
        raise OSError("figures disk full")

    recorder.add_reading_listener(refuse)
    recorder.start_stage("calibrating")
    readings.now = 70.0
    recorder.read_and_report()

    assert "figures disk full" in capsys.readouterr().err
    assert recorder.end_stage("completed") is not None


def test_the_background_thread_hands_the_running_step_to_reading_listeners() -> None:
    readings = ChosenReadings()
    received = []
    received_once = threading.Event()

    def keep(entry) -> None:
        received.append(entry)
        received_once.set()

    recorder = StageResourceRecorder(
        run_id="run-1",
        read_footprints=readings.read_footprints,
        read_cpu=readings.read_cpu,
        reading_interval_seconds=0.01,
        report_interval_seconds=0.05,
    )
    recorder.add_reading_listener(keep)
    recorder.start_stage("calibrating")
    readings.footprints = TreeFootprints(main_process_bytes=100, child_bytes=(900,))
    # No report function: the listeners hear each report all the same.
    recorder.start_background_readings()
    try:
        assert received_once.wait(timeout=5)
    finally:
        recorder.stop()

    assert received[0]["stage_id"] == "calibrating"
    assert received[0]["status"] == "running"
    assert received[0]["tree_peak_footprint_bytes"] == 1000
    assert recorder.run_tree_peak_footprint_bytes == 1000


# ---------------------------------------------------------------------------
# The per-step figures file
# ---------------------------------------------------------------------------


def _ended(stage_id: str, run_id: str = "run-1", status: str = "completed") -> dict:
    return {
        "run_id": run_id,
        "stage_id": stage_id,
        "status": status,
        **{name: 1 for name in FIGURE_NAMES},
        "linux_threads_left_out": True,
    }


def test_the_figures_file_keeps_each_ended_step_in_the_order_it_ended(
    tmp_path,
) -> None:
    figures = resource_use.StageResourceFile(tmp_path / "checkpoint" / "figures.json")
    assert figures.entries() == []

    figures.add(_ended("materialize"))
    figures.add(_ended("calibrate", status="failed"))

    assert figures.entries() == [
        _ended("materialize"),
        _ended("calibrate", status="failed"),
    ]
    assert figures.path.read_text() == json.dumps(
        [_ended("materialize"), _ended("calibrate", status="failed")], indent=1
    )
    assert sorted(path.name for path in figures.path.parent.iterdir()) == [
        "figures.json"
    ]


def test_the_figures_file_writes_the_bytes_the_us_local_area_tool_wrote(
    tmp_path,
) -> None:
    """The fixture is the file the US local-area tool's own functions wrote
    before the shared class replaced them: three stage ends, then a second
    invocation's start of ``calibrate``, which drops it and every later
    stage, and that invocation's ``calibrate`` end. A checkpoint written
    before the change resumes with the same file."""
    fixture = (
        paths_for("microcosm-build").tests
        / "fixtures"
        / "stage_resource_use"
        / "us_local_area_figures_file.json"
    )
    kept = json.loads(fixture.read_text())
    earlier, rerun = kept[0], kept[1]
    figures = resource_use.StageResourceFile(tmp_path / "stage_resource_use.json")

    figures.add(earlier)
    figures.add({**rerun, "run_id": "first-run"})
    figures.add(_ended("qa", run_id="first-run", status="failed"))
    assert figures.drop_stages(["calibrate", "qa", "finalize", "package"])
    figures.add(rerun)

    assert figures.path.read_bytes() == fixture.read_bytes()


def test_dropping_steps_writes_only_when_one_goes(tmp_path) -> None:
    figures = resource_use.StageResourceFile(tmp_path / "figures.json")

    assert not figures.drop_stages(["qa"])
    assert not figures.path.exists()
    figures.add(_ended("materialize"))
    written = figures.path.stat().st_mtime_ns
    assert not figures.drop_stages(["qa"])
    assert figures.path.stat().st_mtime_ns == written
    assert figures.drop_stages(["materialize"])
    assert figures.entries() == []


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", '{"stages": []}'])
def test_a_figures_file_that_cannot_be_read_counts_as_none_with_a_warning(
    tmp_path, capsys, text
) -> None:
    figures = resource_use.StageResourceFile(tmp_path / "figures.json")
    figures.path.write_text(text)

    assert figures.entries() == []
    assert str(figures.path) in capsys.readouterr().err
    figures.add(_ended("materialize"))
    assert figures.entries() == [_ended("materialize")]


def test_the_running_step_is_shown_but_never_counted_as_ended(tmp_path) -> None:
    figures = resource_use.StageResourceFile(tmp_path / "figures.json")
    figures.add(_ended("input_verification"))

    figures.show_running({**_ended("hmrc_spi_income_spine"), "status": "completed"})
    shown = json.loads(figures.path.read_text())
    assert [(entry["stage_id"], entry["status"]) for entry in shown] == [
        ("input_verification", "completed"),
        ("hmrc_spi_income_spine", "running"),
    ]
    assert figures.entries() == [_ended("input_verification")]

    # A later reading replaces the running entry, and the step's end too.
    figures.show_running({**_ended("hmrc_spi_income_spine"), "wall_seconds": 120})
    assert [entry["stage_id"] for entry in json.loads(figures.path.read_text())] == [
        "input_verification",
        "hmrc_spi_income_spine",
    ]
    figures.add(_ended("hmrc_spi_income_spine"))
    assert json.loads(figures.path.read_text()) == [
        _ended("input_verification"),
        _ended("hmrc_spi_income_spine"),
    ]


def test_the_recorder_keeps_a_figures_file_as_steps_end_and_while_they_run(
    tmp_path,
) -> None:
    readings = ChosenReadings()
    recorder = _recorder(readings, report_interval_seconds=60.0)
    figures = resource_use.StageResourceFile(tmp_path / "figures.json")
    recorder.add_stage_end_listener(figures.add)
    recorder.add_reading_listener(figures.show_running)

    recorder.start_stage("graph_evidence_capture")
    recorder.end_stage("completed")
    recorder.start_stage("validation")
    readings.now = 70.0
    recorder.read_and_report()

    assert [
        (entry["stage_id"], entry["status"])
        for entry in json.loads(figures.path.read_text())
    ] == [("graph_evidence_capture", "completed"), ("validation", "running")]
    assert figures.entries() == recorder.completed_stages()


# ---------------------------------------------------------------------------
# The telemetry adapter
# ---------------------------------------------------------------------------


def test_a_stage_change_ends_the_previous_stage_with_its_figures() -> None:
    readings = ChosenReadings()
    emitter = _emitter_with(_recorder(readings))

    emitter.transition_stage("preflight")
    readings.footprints = TreeFootprints(main_process_bytes=500, child_bytes=(20,))
    emitter.transition_stage("target_registry", n_targets=3)

    assert _stage_events(emitter) == [
        ("preflight", "started"),
        ("preflight", "completed"),
        ("target_registry", "started"),
    ]
    ended = _event(emitter, "preflight", "completed")["details"]
    assert set(ended) == set(FIGURE_NAMES)
    assert ended["tree_peak_footprint_bytes"] == 520
    assert _event(emitter, "target_registry", "started")["details"] == {"n_targets": 3}
    assert emitter.stage_resources.current_stage == "target_registry"


def test_ending_the_current_stage_attaches_its_figures_to_the_build_s_details() -> None:
    readings = ChosenReadings()
    emitter = _emitter_with(_recorder(readings))

    emitter.transition_stage("weeks_unemployed_input")
    emitter.transition_stage(
        "weeks_unemployed_input", status="failed", failures=["signal collapsed"]
    )

    ended = _event(emitter, "weeks_unemployed_input", "failed")["details"]
    assert ended["failures"] == ["signal collapsed"]
    assert set(FIGURE_NAMES) <= set(ended)
    assert emitter.stage_resources.current_stage is None
    assert emitter.stage_resources.completed_stages()[0]["status"] == "failed"


def test_passed_ends_the_current_stage_as_completed() -> None:
    emitter = _emitter_with(_recorder(ChosenReadings()))

    emitter.transition_stage("qa")
    emitter.transition_stage("qa", status="passed")

    assert emitter.stage_resources.completed_stages()[0]["status"] == "completed"


def test_a_marker_for_another_stage_ends_the_current_stage_first() -> None:
    """A failed gate marker names a stage that never started; the stage that
    was running ends first, with its figures, as the emitter would end it."""
    emitter = _emitter_with(_recorder(ChosenReadings()))

    emitter.transition_stage("load_base_frame")
    emitter.transition_stage("input_gate", status="failed", failures=["x"])

    assert _stage_events(emitter) == [
        ("load_base_frame", "started"),
        ("load_base_frame", "completed"),
        ("input_gate", "failed"),
    ]
    assert set(FIGURE_NAMES) <= set(
        _event(emitter, "load_base_frame", "completed")["details"]
    )
    assert _event(emitter, "input_gate", "failed")["details"] == {"failures": ["x"]}
    assert emitter.stage_resources.current_stage is None


def test_starting_the_current_stage_again_keeps_it_open() -> None:
    emitter = _emitter_with(_recorder(ChosenReadings()))

    emitter.transition_stage("calibrate")
    serial = emitter.stage_resources.current_serial
    emitter.transition_stage("calibrate", message="still calibrating")

    assert _stage_events(emitter) == [
        ("calibrate", "started"),
        ("calibrate", "progress"),
    ]
    assert emitter.stage_resources.is_current(serial)


def test_the_first_calibration_epoch_ends_the_previous_stage() -> None:
    emitter = _emitter_with(_recorder(ChosenReadings()))
    epoch = {"kind": "calibration_epoch", "epoch": 0}

    emitter.transition_stage("target_compilation")
    emitter.transition_calibration_progress(epoch)
    emitter.transition_calibration_progress({**epoch, "epoch": 1})
    emitter.transition_stage("export")

    assert _stage_events(emitter) == [
        ("target_compilation", "started"),
        ("target_compilation", "completed"),
        ("calibrating", "started"),
        ("calibrating", "completed"),
        ("export", "started"),
    ]
    assert set(FIGURE_NAMES) <= set(
        _event(emitter, "target_compilation", "completed")["details"]
    )
    assert set(FIGURE_NAMES) <= set(
        _event(emitter, "calibrating", "completed")["details"]
    )


def test_completion_ends_the_open_stage_with_its_figures() -> None:
    emitter = _emitter_with(_recorder(ChosenReadings()))

    emitter.transition_stage("package")
    emitter.complete()

    assert set(FIGURE_NAMES) <= set(_event(emitter, "package", "completed")["details"])
    assert [entry["stage_id"] for entry in emitter.completed_stage_resource_use()] == [
        "package"
    ]


def test_failure_ends_the_open_stage_as_failed_and_names_it() -> None:
    emitter = _emitter_with(_recorder(ChosenReadings()))

    emitter.transition_stage("calibrate")
    emitter.fail(RuntimeError("solver diverged"))

    ended = _event(emitter, "calibrate", "failed")
    assert set(FIGURE_NAMES) <= set(ended["details"])
    # The failure's text and details, which the emitter carries to the stage
    # it ends when the run fails, stay on the failing stage's end.
    assert ended["message"] == "solver diverged"
    assert {
        key: ended["details"][key]
        for key in ("error_type", "failure_class", "failed_during")
    } == {
        "error_type": "RuntimeError",
        "failure_class": "build_failure",
        "failed_during": "calibrate",
    }
    [run_failure] = [
        event
        for event in emitter.events
        if event["event_type"] == "run" and event["status"] == "failed"
    ]
    assert run_failure["details"]["failed_during"] == "calibrate"
    assert emitter.completed_stage_resource_use()[0]["status"] == "failed"


def test_a_failure_s_given_stage_class_and_code_reach_the_failing_stage() -> None:
    emitter = _emitter_with(_recorder(ChosenReadings()))

    emitter.transition_stage("reform_coverage_smoke")
    emitter.fail(
        SystemExit(143),
        failed_during="post_export",
        failure_class="terminated",
        error_code="SIGTERM",
    )

    ended = _event(emitter, "reform_coverage_smoke", "failed")
    assert ended["message"] == "143"
    assert {
        key: ended["details"].get(key)
        for key in ("error_type", "failure_class", "failed_during", "error_code")
    } == {
        "error_type": "SystemExit",
        "failure_class": "terminated",
        "failed_during": "post_export",
        "error_code": "SIGTERM",
    }


def test_an_interrupt_while_the_failing_stage_ends_still_records_the_failure() -> None:
    """A SIGTERM or Ctrl-C during the stage's end must not cost the run its
    failure: the emitter would otherwise record only an unexpected exit."""
    readings = ChosenReadings()
    interrupt = threading.Event()

    def read_cpu() -> tuple[float, float]:
        if interrupt.is_set():
            raise KeyboardInterrupt
        return readings.read_cpu()

    emitter = _emitter_with(
        StageResourceRecorder(
            run_id="run-1",
            read_footprints=readings.read_footprints,
            read_cpu=read_cpu,
            clock=readings.clock,
        )
    )
    emitter.transition_stage("calibrate")

    interrupt.set()
    with pytest.raises(KeyboardInterrupt):
        emitter.fail(RuntimeError("solver diverged"))

    [run_failure] = [
        event
        for event in emitter.events
        if event["event_type"] == "run" and event["status"] == "failed"
    ]
    assert run_failure["details"]["failed_during"] == "calibrate"


def test_a_refusal_ends_the_open_stage_as_completed() -> None:
    emitter = _emitter_with(_recorder(ChosenReadings()))

    emitter.transition_stage("release_gates")
    emitter.block(phase="release_gates", blocking_gate_ids=["a"])

    assert set(FIGURE_NAMES) <= set(
        _event(emitter, "release_gates", "completed")["details"]
    )


def test_a_progress_report_reaches_only_the_stage_it_was_read_for() -> None:
    readings = ChosenReadings()
    emitter = _emitter_with(_recorder(readings))
    emitter.transition_stage("calibrating")
    serial = emitter.stage_resources.current_serial
    figures = emitter.stage_resources.figures_so_far(serial)

    emitter._report_stage_progress("calibrating", serial, figures)
    emitter.transition_stage("export")
    # A report read before the stage ended, sent after it: nothing is sent,
    # so it cannot end the stage that runs now.
    emitter._report_stage_progress("calibrating", serial, figures)

    assert _stage_events(emitter) == [
        ("calibrating", "started"),
        ("calibrating", "progress"),
        ("calibrating", "completed"),
        ("export", "started"),
    ]
    assert _event(emitter, "calibrating", "progress")["details"] == figures


def test_the_reading_thread_reports_the_open_stage_and_never_one_that_ended() -> None:
    readings = ChosenReadings()
    recorder = StageResourceRecorder(
        run_id="run-1",
        read_footprints=readings.read_footprints,
        read_cpu=readings.read_cpu,
        reading_interval_seconds=0.01,
        report_interval_seconds=0.03,
    )
    emitter = _emitter_with(recorder)
    emitter.transition_stage("calibrating")
    recorder.start_background_readings(report=emitter._report_stage_progress)
    try:
        deadline = time.monotonic() + 5
        while ("calibrating", "progress") not in _stage_events(emitter):
            assert time.monotonic() < deadline, "no report within 5 seconds"
            time.sleep(0.01)
        emitter.transition_stage("export")
        # Several report intervals while export runs.
        time.sleep(0.15)
    finally:
        recorder.stop()

    events = _stage_events(emitter)
    calibrating_ended = events.index(("calibrating", "completed"))
    assert ("calibrating", "progress") in events[:calibrating_ended]
    assert all(stage != "calibrating" for stage, _ in events[calibrating_ended + 1 :])
    assert ("export", "completed") not in events
    assert recorder.current_stage == "export"


def test_figures_are_recorded_when_no_emitter_runs() -> None:
    """A build without telemetry still writes the figures to its manifests."""
    emitter = LocalTelemetryEmitter(
        run=TelemetryRun("run-1", "US", "us_acs_local_release"),
        client=None,
        stage_resources=_recorder(ChosenReadings()),
    )

    emitter.transition_stage("materialize")
    emitter.transition_stage("calibrate")
    emitter.complete()

    assert [
        (entry["stage_id"], entry["status"])
        for entry in emitter.completed_stage_resource_use()
    ] == [("materialize", "completed"), ("calibrate", "completed")]


def test_an_adapter_without_a_recorder_sends_what_it_did_before() -> None:
    emitter = _emitter_with(None)

    emitter.transition_stage("preflight")
    emitter.transition_stage("target_registry")
    emitter.complete()

    assert _event(emitter, "preflight", "completed")["details"] == {}
    assert emitter.completed_stage_resource_use() == []


def test_the_adapter_starts_the_recorder_s_thread_and_stops_it_at_the_outcome(
    monkeypatch, tmp_path
) -> None:
    """The adapter's own start, with an emitter that cannot be prepared."""
    from microcosm.build import telemetry_emitter
    from test_support.microcosm_build.telemetry import ADAPTER_START

    monkeypatch.setattr(LocalTelemetryEmitter, "start", classmethod(ADAPTER_START))

    def unavailable_identity():
        raise OSError("no identity here")

    monkeypatch.setattr(telemetry_emitter, "runtime_identity", unavailable_identity)

    emitter = LocalTelemetryEmitter.start(
        run_id="run-1",
        country_code="US",
        pipeline="us_acs_local_release",
        record_stage_resources=True,
    )
    recorder = emitter.stage_resources
    assert emitter.client is None
    assert recorder is not None and recorder.reading_thread_alive
    emitter.transition_stage("materialize")
    emitter.complete()

    assert not recorder.reading_thread_alive
    assert emitter.completed_stage_resource_use()[0]["stage_id"] == "materialize"


def test_the_adapter_records_nothing_unless_asked(monkeypatch) -> None:
    from microcosm.build import telemetry_emitter
    from test_support.microcosm_build.telemetry import ADAPTER_START

    monkeypatch.setattr(LocalTelemetryEmitter, "start", classmethod(ADAPTER_START))

    def unavailable_identity():
        raise OSError("no identity here")

    monkeypatch.setattr(telemetry_emitter, "runtime_identity", unavailable_identity)

    emitter = LocalTelemetryEmitter.start(
        run_id="run-1", country_code="US", pipeline="us_puf_support_base"
    )

    assert emitter.stage_resources is None


def test_a_build_program_asks_its_adapter_to_record_stage_resources(
    fake_telemetry_emitters,
) -> None:
    with program_telemetry.program_telemetry(
        pipeline="us_acs_local_release", record_stage_resources=True
    ) as emitter:
        emitter.transition_stage("materialize")

    assert emitter.stage_resources is not None
    assert emitter.completed_stage_resource_use()[0]["stage_id"] == "materialize"


def test_a_build_program_records_nothing_unless_asked(fake_telemetry_emitters) -> None:
    with program_telemetry.program_telemetry(pipeline="us_puf_support_base") as emitter:
        emitter.transition_stage("prepare")

    assert emitter.stage_resources is None


# ---------------------------------------------------------------------------
# Reading the process tree
# ---------------------------------------------------------------------------


def _fake_linux_process(
    proc_root: Path,
    pid: int,
    *,
    parent: int,
    times: tuple[int, int, int, int] = (0, 0, 0, 0),
    children_by_thread: dict[int, list[int]] | None = None,
    thread_group: int | None = None,
    command_name: str = "python",
) -> None:
    """One process's ``stat`` and ``status`` and, if given, its threads'
    ``children`` files.

    The ``status`` file's ``Tgid`` field is the process's own ID, or
    ``thread_group`` for the entry of a thread of that process. Its ``Name``
    field is ``command_name``.
    """
    directory = proc_root / str(pid)
    (directory / "task").mkdir(parents=True)
    (directory / "status").write_text(
        f"Name:\t{command_name}\n"
        "State:\tS (sleeping)\n"
        f"Tgid:\t{pid if thread_group is None else thread_group}\n"
        f"Pid:\t{pid}\n"
        f"PPid:\t{parent}\n"
    )
    utime, stime, cutime, cstime = times
    fields = [
        "S",
        str(parent),
        *["0"] * 9,
        str(utime),
        str(stime),
        str(cutime),
        str(cstime),
        *["0"] * 5,
    ]
    # A command name with spaces and a ")" is why the fields are read after
    # the last ")".
    (directory / "stat").write_text(f"{pid} (python (w) x) " + " ".join(fields))
    for thread, children in (children_by_thread or {}).items():
        (directory / "task" / str(thread)).mkdir()
        (directory / "task" / str(thread) / "children").write_text(
            " ".join(map(str, children)) + (" " if children else "")
        )


def test_linux_descendants_come_from_every_thread_s_children_file(
    tmp_path,
) -> None:
    proc_root = tmp_path / "proc"
    _fake_linux_process(
        proc_root, 10, parent=1, children_by_thread={10: [11], 12: [13]}
    )
    _fake_linux_process(proc_root, 11, parent=10, children_by_thread={11: [14]})
    _fake_linux_process(proc_root, 13, parent=10, children_by_thread={13: []})
    _fake_linux_process(proc_root, 14, parent=11, children_by_thread={14: []})
    _fake_linux_process(proc_root, 99, parent=1, children_by_thread={99: []})

    assert sorted(resource_use.linux_descendant_pids(10, proc_root=proc_root)) == [
        11,
        13,
        14,
    ]


def test_linux_descendants_leave_out_threads_listed_as_children(tmp_path) -> None:
    """gVisor, which runs Modal's containers, lists a child's threads in the
    same ``children`` file as the child. Each thread's own entry names the
    child as its thread group; read as processes, the threads would add the
    child's memory and CPU time once more each."""
    proc_root = tmp_path / "proc"
    child_threads = {20: [], 21: [], 22: []}
    _fake_linux_process(proc_root, 10, parent=1, children_by_thread={10: [20, 21, 22]})
    _fake_linux_process(proc_root, 20, parent=10, children_by_thread=child_threads)
    for thread in (21, 22):
        _fake_linux_process(
            proc_root,
            thread,
            parent=10,
            children_by_thread=child_threads,
            thread_group=20,
        )

    assert resource_use.linux_descendant_pids(10, proc_root=proc_root) == [20]


def test_linux_descendants_leave_out_a_listed_child_that_has_exited(
    tmp_path,
) -> None:
    """A listed number with no ``status`` to read is a process that has gone."""
    proc_root = tmp_path / "proc"
    _fake_linux_process(proc_root, 10, parent=1, children_by_thread={10: [11, 12]})
    _fake_linux_process(proc_root, 11, parent=10, children_by_thread={11: []})

    assert resource_use.linux_descendant_pids(10, proc_root=proc_root) == [11]


def test_linux_descendants_reach_a_child_s_children_past_its_listed_threads(
    tmp_path,
) -> None:
    """gVisor lists a grandchild's threads in its parent's ``children`` file
    too: the grandchild is reached through its parent, and its threads left
    out, as the child's are."""
    proc_root = tmp_path / "proc"
    child_threads = {20: [30, 31], 21: [], 22: []}
    grandchild_threads = {30: [], 31: []}
    _fake_linux_process(proc_root, 10, parent=1, children_by_thread={10: [20, 21, 22]})
    _fake_linux_process(proc_root, 20, parent=10, children_by_thread=child_threads)
    for thread in (21, 22):
        _fake_linux_process(
            proc_root,
            thread,
            parent=10,
            children_by_thread=child_threads,
            thread_group=20,
        )
    _fake_linux_process(proc_root, 30, parent=20, children_by_thread=grandchild_threads)
    _fake_linux_process(
        proc_root,
        31,
        parent=20,
        children_by_thread=grandchild_threads,
        thread_group=30,
    )

    assert resource_use.linux_descendant_pids(10, proc_root=proc_root) == [20, 30]


def test_linux_descendants_leave_out_a_listed_number_without_a_thread_group(
    tmp_path,
) -> None:
    """A ``status`` with no ``Tgid`` field says nothing of which process a
    listed number belongs to."""
    proc_root = tmp_path / "proc"
    _fake_linux_process(proc_root, 10, parent=1, children_by_thread={10: [11, 12]})
    _fake_linux_process(proc_root, 11, parent=10, children_by_thread={11: []})
    _fake_linux_process(proc_root, 12, parent=10, children_by_thread={12: []})
    (proc_root / "12" / "status").write_text("Name:\tpython\nPid:\t12\n")

    assert resource_use.linux_descendant_pids(10, proc_root=proc_root) == [11]


def test_linux_thread_group_ends_a_field_only_at_a_newline(tmp_path) -> None:
    """A command name may hold a character that ``str.splitlines`` also ends
    a line at, such as ``\\x1c``; ``status`` ends each field with a newline."""
    proc_root = tmp_path / "proc"
    _fake_linux_process(proc_root, 10, parent=1, children_by_thread={10: [11]})
    _fake_linux_process(
        proc_root,
        11,
        parent=10,
        children_by_thread={11: []},
        command_name="x\x1cTgid:\t99",
    )

    assert resource_use.linux_descendant_pids(10, proc_root=proc_root) == [11]


def test_linux_descendants_come_from_every_process_s_parent_without_children_files(
    tmp_path,
) -> None:
    """A kernel built without ``children`` files: every ``stat`` names its parent."""
    proc_root = tmp_path / "proc"
    for pid, parent in ((10, 1), (11, 10), (13, 10), (14, 11), (99, 1)):
        _fake_linux_process(proc_root, pid, parent=parent)
    (proc_root / "self").mkdir()

    assert sorted(resource_use.linux_descendant_pids(10, proc_root=proc_root)) == [
        11,
        13,
        14,
    ]


def test_linux_process_cpu_counts_the_children_it_waited_for(tmp_path) -> None:
    proc_root = tmp_path / "proc"
    _fake_linux_process(proc_root, 11, parent=10, times=(300, 100, 50, 25))

    user, system = resource_use.linux_process_cpu_seconds(
        11, proc_root=proc_root, ticks_per_second=100
    )

    assert (user, system) == (3.5, 1.25)


def test_linux_process_cpu_of_a_process_gone_is_none(tmp_path) -> None:
    assert (
        resource_use.linux_process_cpu_seconds(
            11, proc_root=tmp_path / "proc", ticks_per_second=100
        )
        is None
    )


def test_tree_footprints_sum_the_main_process_and_its_descendants() -> None:
    footprints = resource_use.read_tree_footprints(
        pid=10,
        descendants_of=lambda pid: [11, 12, 13],
        memory_of={10: 1000, 11: 200, 12: None, 13: 300}.get,
    )

    assert footprints == TreeFootprints(main_process_bytes=1000, child_bytes=(200, 300))
    assert footprints.tree_bytes == 1500
    assert footprints.largest_child_bytes == 300
    assert footprints.main_and_largest_child_bytes == 1300
    assert (
        TreeFootprints(
            main_process_bytes=1000, child_bytes=()
        ).main_and_largest_child_bytes
        == 1000
    )
    assert (
        TreeFootprints(
            main_process_bytes=None, child_bytes=(5,)
        ).main_and_largest_child_bytes
        is None
    )


@pytest.mark.skipif(
    not (sys.platform == "darwin" or sys.platform.startswith("linux")),
    reason="the tree is read on macOS and Linux only",
)
def test_this_process_s_tree_includes_a_running_child_and_its_cpu_time() -> None:
    """The real readers, on this machine: a child that used CPU time is in
    the tree while it runs, and its CPU time stays in the total after it
    exits and is waited for."""
    script = (
        "import sys, time\n"
        "end = time.process_time() + 0.3\n"
        "while time.process_time() < end:\n"
        "    pass\n"
        "sys.stdout.write('spun\\n'); sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )
    before_user, before_system = resource_use.tree_cpu_seconds()
    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline() == b"spun\n"
        assert child.pid in resource_use.descendant_pids(os.getpid())
        footprints = resource_use.read_tree_footprints()
        assert footprints.main_process_bytes > 0
        assert footprints.largest_child_bytes > 0
        running_user, running_system = resource_use.tree_cpu_seconds()
        running = (running_user + running_system) - (before_user + before_system)
        # The child spun for 0.3 s after starting; a wrong time-unit
        # conversion would make this many times larger or smaller.
        assert 0.25 <= running < 5.0
    finally:
        child.kill()
        child.wait()
    after_user, after_system = resource_use.tree_cpu_seconds()

    assert child.pid not in resource_use.descendant_pids(os.getpid())
    after = (after_user + after_system) - (before_user + before_system)
    assert 0.25 <= after < 5.0
