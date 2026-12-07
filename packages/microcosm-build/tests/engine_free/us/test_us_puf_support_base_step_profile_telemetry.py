"""The base build sends each step's and each QRF target's profile figures.

Each step of ``tools/build_us_puf_support_base.py`` writes one record to
``stage_profile.json`` in the checkpoint directory (``profile_stage``), and
each primary QRF target's worker process writes one for its target. Only the
process that holds the telemetry run sends events: the ``--stage all``
parent, or the process of a named ``--stage`` run.

That process reads the records before a step process starts and again when
the step ends, and sends each record that changed: the step's on the step's
own end event (``transition_stage`` with status ``completed`` or
``failed``), and, when ``primary_qrf_chain`` ends, each QRF target's on one
progress event in that stage, before the step's end event. For the steps
that share one step process, a step ends when the child reports the next
step's start, or when the child exits.

The tests replace the step processes with stand-ins that write records, as
the real steps' ``profile_stage`` does, and record the telemetry calls.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from microcosm.build.stage_profile import STAGE_PROFILE_FILENAME
from test_support.microcosm_build.us_base_step_processes import (
    STEP_REPORT_VARIABLE,
    replace_step_processes,
)
from test_support.paths import paths_for

_TOOL = (
    paths_for("microcosm-build").repository / "tools" / "build_us_puf_support_base.py"
)


@pytest.fixture
def builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_us_puf_support_base", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _record(
    name: str,
    *,
    peak_rss_bytes: int,
    status: str = "succeeded",
    peak_rss_source: str = "sampled_current_rss",
) -> dict[str, object]:
    """A stage_profile.json record as profile_stage writes it."""

    return {
        "children_cpu_system_seconds": 0.5,
        "children_cpu_user_seconds": 10.25,
        "entry_rss_bytes": 100,
        "error": None,
        "exit_rss_bytes": 200,
        "process_cpu_system_seconds": 0.25,
        "process_cpu_user_seconds": 1.5,
        "peak_rss_bytes": peak_rss_bytes,
        "peak_rss_source": peak_rss_source,
        "rss_sample_count": 3,
        "sampling_error": None,
        "stage": name,
        "status": status,
        "wall_seconds": 2.5,
    }


def _figures(record: dict[str, object]) -> dict[str, object]:
    """The telemetry details a record becomes."""

    return {
        "children_cpu_system_seconds": 0.5,
        "children_cpu_user_seconds": 10.25,
        "process_cpu_system_seconds": 0.25,
        "process_cpu_user_seconds": 1.5,
        "process_peak_rss_bytes": record["peak_rss_bytes"],
        "process_peak_rss_method": record["peak_rss_source"],
        "wall_seconds": 2.5,
    }


def _write_records(checkpoint_dir: Path, *records: dict[str, object]) -> None:
    """Merge ``records`` into stage_profile.json, as profile_stage does."""

    path = checkpoint_dir / STAGE_PROFILE_FILENAME
    payload = (
        json.loads(path.read_text())
        if path.exists()
        else {"schema_version": 1, "stages": {}}
    )
    for record in records:
        payload["stages"][record["stage"]] = record
    path.write_text(json.dumps(payload))


class _Telemetry:
    """Records each telemetry call, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def transition_stage(
        self, stage_id: str, *, status: str = "running", **details: object
    ) -> None:
        self.calls.append(("stage", stage_id, status, details))

    def progress(
        self,
        stage_id: str,
        *,
        done: int,
        total: int,
        unit: str | None = None,
        **details: object,
    ) -> None:
        self.calls.append(("progress", stage_id, done, total, unit, details))


def _first_step(command: Sequence[str]) -> str:
    return command[list(command).index("--stage") + 1]


class _StepProcesses:
    """Stand-ins for the step processes the parent starts.

    Each writes the records ``records_for(step)`` gives for each step it
    runs, as the step's profile_stage would, before reporting the next step.
    ``failing_step`` exits with status 1 after writing its records;
    ``last_step`` makes the child for the steps that share one process exit
    with status 0 after that step; with ``unreported`` that child reports no
    step, as one that does not find its report pipe runs one step and reports
    nothing.
    """

    def __init__(
        self,
        builder: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        checkpoint_dir: Path,
        records_for: Callable[[str], list[dict[str, object]]],
    ) -> None:
        self.failing_step: str | None = None
        self.last_step: str | None = None
        self.unreported = False
        processes = self

        def run(command, *, check, env):
            assert not check
            step = _first_step(command)
            _write_records(checkpoint_dir, *records_for(step))
            return SimpleNamespace(returncode=int(step == processes.failing_step))

        class Popen:
            def __init__(self, command, *, env, pass_fds):
                report_fd = json.loads(env[STEP_REPORT_VARIABLE])["fd"]
                assert tuple(pass_fds) == (report_fd,)
                steps = builder.ONE_PROCESS_STEPS
                self.returncode = 0
                for step in steps[steps.index(_first_step(command)) :]:
                    if processes.unreported:
                        _write_records(checkpoint_dir, *records_for(step))
                        break
                    os.write(report_fd, f"{step}\n".encode())
                    _write_records(checkpoint_dir, *records_for(step))
                    if step == processes.failing_step:
                        self.returncode = 1
                        break
                    if step == processes.last_step:
                        break

            def __enter__(self):
                return self

            def __exit__(self, *_exc_info) -> bool:
                return False

            def wait(self, timeout: float | None = None) -> int:
                return self.returncode

            def kill(self) -> None:
                pass

        replace_step_processes(builder, monkeypatch, run=run, popen=Popen)


def _stand_in_parent(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, completed: Sequence[str]
) -> None:
    """A --stage all parent whose checkpoint already completed ``completed``."""

    class CompletedPrefix:
        def __init__(self, *_args, **_kwargs) -> None:
            self.context = SimpleNamespace(completed=tuple(completed))

    monkeypatch.setattr(builder, "StageRuntime", CompletedPrefix)
    monkeypatch.setattr(builder, "_stage_run_config", lambda _args: {})
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    monkeypatch.setattr(
        builder, "_stage_cli_args", lambda _args, stage: ["--stage", stage]
    )


def _peak(step: str, steps: Sequence[str]) -> int:
    """A different peak for each step."""

    return 1_000 * (list(steps).index(step) + 1)


def _start_and_end(step: str, status: str, details: dict) -> list[tuple]:
    return [("stage", step, "running", {}), ("stage", step, status, details)]


def test_each_step_ends_with_the_figures_of_the_record_it_wrote(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a run that resumes after clone_feature_extraction, so the steps
    # left are primary_qrf_chain, qrf_finalization, the 16 that share one
    # step process, and the three after them, each in its own process.
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:3])
    _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: [_record(step, peak_rss_bytes=_peak(step, steps))],
    )
    telemetry = _Telemetry()

    # When
    builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then: each step starts, then ends with its own figures, before the
    # next step starts.
    expected: list[tuple] = []
    for step in steps[3:]:
        record = _record(step, peak_rss_bytes=_peak(step, steps))
        expected += _start_and_end(step, "completed", _figures(record))
    assert telemetry.calls == expected


def test_a_record_left_by_an_earlier_attempt_is_not_sent_again(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: final_export's record from an earlier attempt, which the step
    # does not write again (as when its export was already complete).
    steps = builder.PIPELINE_STEPS
    earlier = _record("final_export", peak_rss_bytes=7)
    _write_records(tmp_path, earlier)
    _stand_in_parent(builder, monkeypatch, steps[:-2])
    _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: (
            [] if step == "final_export" else [_record(step, peak_rss_bytes=8)]
        ),
    )
    telemetry = _Telemetry()

    # When
    builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then
    block = _record("block_ladder_assignment", peak_rss_bytes=8)
    assert telemetry.calls == [
        *_start_and_end("block_ladder_assignment", "completed", _figures(block)),
        *_start_and_end("final_export", "completed", {}),
    ]


def test_a_failed_step_process_ends_its_step_as_failed_with_its_figures(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:3])
    processes = _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: [
            _record(
                step,
                peak_rss_bytes=_peak(step, steps),
                status="failed" if step == "qrf_finalization" else "succeeded",
            )
        ],
    )
    processes.failing_step = "qrf_finalization"
    telemetry = _Telemetry()

    # When
    with pytest.raises(SystemExit, match="'qrf_finalization' failed"):
        builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then
    chain = _record(
        "primary_qrf_chain", peak_rss_bytes=_peak("primary_qrf_chain", steps)
    )
    failed = _record(
        "qrf_finalization",
        peak_rss_bytes=_peak("qrf_finalization", steps),
        status="failed",
    )
    assert telemetry.calls == [
        *_start_and_end("primary_qrf_chain", "completed", _figures(chain)),
        *_start_and_end("qrf_finalization", "failed", _figures(failed)),
    ]


def test_a_step_of_the_one_process_child_that_fails_ends_as_failed(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: the child for the 16 fails in their third step.
    steps = builder.PIPELINE_STEPS
    first_of_16 = steps.index(builder.ONE_PROCESS_STEPS[0])
    _stand_in_parent(builder, monkeypatch, steps[:first_of_16])
    failing = builder.ONE_PROCESS_STEPS[2]
    processes = _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: [
            _record(
                step,
                peak_rss_bytes=_peak(step, steps),
                status="failed" if step == failing else "succeeded",
            )
        ],
    )
    processes.failing_step = failing
    telemetry = _Telemetry()

    # When
    with pytest.raises(SystemExit, match=f"'{failing}' failed"):
        builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then: the two steps before it ended when the next one started.
    expected: list[tuple] = []
    for step in builder.ONE_PROCESS_STEPS[:2]:
        record = _record(step, peak_rss_bytes=_peak(step, steps))
        expected += _start_and_end(step, "completed", _figures(record))
    failed = _record(failing, peak_rss_bytes=_peak(failing, steps), status="failed")
    expected += _start_and_end(failing, "failed", _figures(failed))
    assert telemetry.calls == expected


def test_a_one_process_child_that_exits_early_still_ends_its_last_step(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: the child for the 16 exits cleanly after their third step, which
    # the parent refuses, as before.
    steps = builder.PIPELINE_STEPS
    first_of_16 = steps.index(builder.ONE_PROCESS_STEPS[0])
    _stand_in_parent(builder, monkeypatch, steps[:first_of_16])
    processes = _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: [_record(step, peak_rss_bytes=_peak(step, steps))],
    )
    processes.last_step = builder.ONE_PROCESS_STEPS[2]
    telemetry = _Telemetry()

    # When
    with pytest.raises(RuntimeError, match="exited cleanly before step"):
        builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then: the third step, which wrote its record, ends with it.
    expected: list[tuple] = []
    for step in builder.ONE_PROCESS_STEPS[:3]:
        record = _record(step, peak_rss_bytes=_peak(step, steps))
        expected += _start_and_end(step, "completed", _figures(record))
    assert telemetry.calls == expected


def test_a_one_process_child_that_reports_no_step_still_ends_its_first_step(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: the child for the 16 runs only their first step, without
    # reporting it, and exits cleanly, which the parent refuses, as before.
    steps = builder.PIPELINE_STEPS
    first_of_16 = steps.index(builder.ONE_PROCESS_STEPS[0])
    _stand_in_parent(builder, monkeypatch, steps[:first_of_16])
    processes = _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: [_record(step, peak_rss_bytes=_peak(step, steps))],
    )
    processes.unreported = True
    telemetry = _Telemetry()

    # When
    with pytest.raises(RuntimeError, match="without reporting any step"):
        builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then
    first = builder.ONE_PROCESS_STEPS[0]
    record = _record(first, peak_rss_bytes=_peak(first, steps))
    assert telemetry.calls == _start_and_end(first, "completed", _figures(record))


def test_an_interrupted_step_process_sends_nothing_more(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: Ctrl-C, or a SIGTERM the build turns into BuildTerminatedError,
    # while the parent waits for a step's own process; program_telemetry
    # records those.
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:-1])

    def run(command, *, check, env):
        _write_records(tmp_path, _record("final_export", peak_rss_bytes=1))
        raise KeyboardInterrupt

    replace_step_processes(builder, monkeypatch, run=run, popen=None)
    telemetry = _Telemetry()

    # When
    with pytest.raises(KeyboardInterrupt):
        builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then
    assert telemetry.calls == [("stage", "final_export", "running", {})]


def test_each_qrf_target_s_figures_go_on_a_progress_event_of_the_chain_step(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a chain of three targets whose first finished in an earlier
    # attempt; the chain's step process runs the other two, and the last of
    # them fails, so the step fails.
    targets = ("taxable_interest_income", "qualified_tuition_expenses", "e00200")
    target_records = [
        _record(
            builder.primary_qrf_target_profile_stage(index, target),
            peak_rss_bytes=5_000 + index,
            peak_rss_source="process_peak_rss_reached_during_stage",
            status="failed" if index == 2 else "succeeded",
        )
        for index, target in enumerate(targets)
    ]
    _write_records(tmp_path, target_records[0])
    read_from: list[Path] = []

    def target_order(checkpoint_dir: Path) -> tuple[str, ...]:
        read_from.append(Path(checkpoint_dir))
        return targets

    monkeypatch.setattr(builder, "primary_qrf_target_order", target_order)
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:3])
    chain = _record("primary_qrf_chain", peak_rss_bytes=900, status="failed")
    processes = _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: (
            [*target_records[1:], chain] if step == "primary_qrf_chain" else []
        ),
    )
    processes.failing_step = "primary_qrf_chain"
    telemetry = _Telemetry()

    # When
    with pytest.raises(SystemExit, match="'primary_qrf_chain' failed"):
        builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then: the targets the step ran, in order, each with its record's status,
    # then the step's own end.
    assert read_from == [tmp_path / "primary_qrf"]
    assert telemetry.calls == [
        ("stage", "primary_qrf_chain", "running", {}),
        *(
            (
                "progress",
                "primary_qrf_chain",
                index + 1,
                3,
                "QRF targets",
                {
                    "qrf_target": targets[index],
                    "qrf_target_index": index,
                    "qrf_target_status": target_records[index]["status"],
                    **_figures(target_records[index]),
                },
            )
            for index in (1, 2)
        ),
        ("stage", "primary_qrf_chain", "failed", _figures(chain)),
    ]


def test_a_chain_step_without_a_qrf_manifest_sends_no_target_events(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    # Given: no primary_qrf directory, as when the chain never started.
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:3])
    chain = _record("primary_qrf_chain", peak_rss_bytes=900)
    _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: [chain] if step == "primary_qrf_chain" else [],
    )
    telemetry = _Telemetry()

    # When
    builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then: nothing is said about it.
    assert telemetry.calls[:2] == _start_and_end(
        "primary_qrf_chain", "completed", _figures(chain)
    )
    assert "primary_qrf" not in capsys.readouterr().err


def test_an_unreadable_qrf_manifest_leaves_the_build_running_without_targets(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    # Given
    def refuse(_checkpoint_dir: Path) -> tuple[str, ...]:
        raise ValueError("Primary QRF manifest has the wrong artifact kind.")

    monkeypatch.setattr(builder, "primary_qrf_target_order", refuse)
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:3])
    chain = _record("primary_qrf_chain", peak_rss_bytes=900)
    _StepProcesses(
        builder,
        monkeypatch,
        tmp_path,
        lambda step: [chain] if step == "primary_qrf_chain" else [],
    )
    telemetry = _Telemetry()

    # When
    builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then
    assert telemetry.calls[:2] == _start_and_end(
        "primary_qrf_chain", "completed", _figures(chain)
    )
    assert "wrong artifact kind" in capsys.readouterr().err


def test_an_unreadable_profile_leaves_the_build_running_without_figures(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    # Given: a stage_profile.json that is not JSON.
    (tmp_path / STAGE_PROFILE_FILENAME).write_text("{not json")
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:-1])

    def run(command, *, check, env):
        return SimpleNamespace(returncode=0)

    replace_step_processes(builder, monkeypatch, run=run, popen=None)
    telemetry = _Telemetry()

    # When
    builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then
    assert telemetry.calls == _start_and_end("final_export", "completed", {})
    assert STAGE_PROFILE_FILENAME in capsys.readouterr().err


def test_a_warning_that_cannot_be_written_does_not_stop_the_build(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a stage_profile.json that is not JSON, and a standard error
    # whose reader has gone.
    (tmp_path / STAGE_PROFILE_FILENAME).write_text("{not json")
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:-1])

    def run(command, *, check, env):
        return SimpleNamespace(returncode=0)

    class ClosedPipe:
        def write(self, _text: str) -> int:
            raise BrokenPipeError("standard error is closed")

        def flush(self) -> None:
            raise BrokenPipeError("standard error is closed")

    replace_step_processes(builder, monkeypatch, run=run, popen=None)
    monkeypatch.setattr(builder.sys, "stderr", ClosedPipe())
    telemetry = _Telemetry()

    # When
    builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), telemetry)

    # Then
    assert telemetry.calls == _start_and_end("final_export", "completed", {})


def test_a_warning_that_cannot_be_written_leaves_nothing_to_flush_at_exit(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: standard error is a pipe whose reader has gone. Bytes left in
    # sys.stderr's buffer would fail the interpreter's flush at exit, and the
    # process would exit with status 120.
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stream = io.TextIOWrapper(io.FileIO(write_fd, mode="w"), encoding="utf-8")
    monkeypatch.setattr(builder.sys, "stderr", stream)
    try:
        # When
        builder._warn("Could not read stage_profile.json.")

        # Then
        stream.flush()
    finally:
        monkeypatch.undo()
        try:
            stream.close()
        except BrokenPipeError:
            pass


def test_a_warning_without_standard_error_is_not_written_elsewhere(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    # Given: a process started with descriptor 2 closed has no sys.stderr.
    monkeypatch.setattr(builder.sys, "stderr", None)

    # When
    builder._warn("Could not read stage_profile.json.")

    # Then
    monkeypatch.undo()
    assert capsys.readouterr().out == ""


def test_a_parent_without_telemetry_reads_no_records(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given
    steps = builder.PIPELINE_STEPS
    _stand_in_parent(builder, monkeypatch, steps[:-1])

    def run(command, *, check, env):
        return SimpleNamespace(returncode=0)

    def no_reading(_checkpoint_dir: Path) -> dict:
        raise AssertionError("read stage_profile.json without telemetry")

    replace_step_processes(builder, monkeypatch, run=run, popen=None)
    monkeypatch.setattr(builder, "read_stage_profile_records", no_reading)

    # When / Then
    builder._run_staged_all(SimpleNamespace(checkpoint_dir=tmp_path), None)


def _named_stage_run(
    builder: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_dir: Path,
    step: Callable[[], None],
) -> SimpleNamespace:
    """Arguments for a named --stage run whose step runs ``step``."""

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(builder, "_verify_asec_source_digests", lambda _args: {})
    monkeypatch.setattr(builder, "_run_configured_stage", lambda _args: step())
    return SimpleNamespace(stage="qrf_finalization", checkpoint_dir=checkpoint_dir)


def test_a_named_stage_run_ends_its_stage_with_the_record_it_wrote(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given
    record = _record("qrf_finalization", peak_rss_bytes=4_000)
    args = _named_stage_run(
        builder, monkeypatch, tmp_path, lambda: _write_records(tmp_path, record)
    )
    telemetry = _Telemetry()

    # When
    builder._dispatch(args, telemetry)

    # Then
    assert telemetry.calls == _start_and_end(
        "qrf_finalization", "completed", _figures(record)
    )


def test_a_named_stage_that_fails_ends_as_failed_and_its_error_propagates(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given
    record = _record("qrf_finalization", peak_rss_bytes=4_000, status="failed")

    def failing_step() -> None:
        _write_records(tmp_path, record)
        raise ValueError("step exploded")

    args = _named_stage_run(builder, monkeypatch, tmp_path, failing_step)
    telemetry = _Telemetry()

    # When
    with pytest.raises(ValueError, match="step exploded"):
        builder._dispatch(args, telemetry)

    # Then
    assert telemetry.calls == _start_and_end(
        "qrf_finalization", "failed", _figures(record)
    )


def test_an_interrupted_named_stage_sends_nothing_more(
    builder: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: Ctrl-C, or a SIGTERM the build turns into BuildTerminatedError,
    # a KeyboardInterrupt; program_telemetry records those.
    def interrupted_step() -> None:
        _write_records(tmp_path, _record("qrf_finalization", peak_rss_bytes=1))
        raise KeyboardInterrupt

    args = _named_stage_run(builder, monkeypatch, tmp_path, interrupted_step)
    telemetry = _Telemetry()

    # When
    with pytest.raises(KeyboardInterrupt):
        builder._dispatch(args, telemetry)

    # Then
    assert telemetry.calls == [("stage", "qrf_finalization", "running", {})]
