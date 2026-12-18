"""The shared worker pool for household-batched work, in spawned processes."""

from __future__ import annotations

import contextlib
import gc
import multiprocessing
import os
import signal
import stat
import subprocess
import sys
import threading
import time
import weakref
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.worker_pool as worker_pool_module
from microcosm.build.worker_pool import (
    WorkerPool,
    WorkerPoolError,
    WorkerPoolSettings,
    WorkerPoolUnitError,
    process_memory_bytes,
)
from test_support.microcosm_build import worker_pool_units as units
from test_support.microcosm_build.worker_pool_identity import (
    assert_identical_across_worker_counts,
    canonical_result_bytes,
)
from test_support.paths import paths_for

MIB = 1024 * 1024
TEST_SECONDS_LIMIT = 120
#: Room above an idle worker's footprint before a test's memory cap.
CAP_MARGIN = 256 * MIB


@pytest.fixture(autouse=True)
def no_worker_left_behind():
    """Stop a hung test, and check every test leaves no worker running."""

    def expire(signum, frame):
        raise TimeoutError(f"worker-pool test ran past {TEST_SECONDS_LIMIT} seconds")

    previous_handler = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, TEST_SECONDS_LIMIT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        leftover = multiprocessing.active_children()
        for process in leftover:
            process.kill()
            process.join(5)
    assert leftover == []


@pytest.fixture(scope="module")
def idle_worker_bytes() -> int:
    """The most memory a worker here holds while it starts and waits.

    A worker imports ``microcosm.build``, and so torch and pandas: about
    0.2 GiB on macOS and about 0.5 GiB on the Linux CI runners, varying from
    start to start. Memory caps in these tests sit ``CAP_MARGIN`` above this
    figure, not at a fixed number a fresh worker might already pass.
    """
    with WorkerPool(
        WorkerPoolSettings(workers=1, memory_poll_seconds=0.02),
        unit_function=units.sleep_then_return,
    ) as pool:
        list(pool.map([(0, 1.0)]))
        peak = pool.report().peak_worker_memory_bytes
    assert peak is not None
    return peak


def test_results_come_back_in_unit_order_whatever_order_they_finish() -> None:
    # Earlier units sleep longer, so they finish after later ones.
    work = [(index, 0.6 - 0.15 * index) for index in range(4)]
    with WorkerPool(
        WorkerPoolSettings(workers=3), unit_function=units.sleep_then_return
    ) as pool:
        assert list(pool.map(work)) == [0, 1, 2, 3]


def test_the_initializer_runs_once_in_each_worker_and_its_state_reaches_each_unit() -> (
    None
):
    payload = np.arange(1_000, dtype=np.float64)
    with WorkerPool(
        WorkerPoolSettings(workers=2),
        initializer=units.initialize_with_payload,
        initargs=(payload,),
        unit_function=units.describe_worker,
    ) as pool:
        results = list(pool.map(range(6)))
        report = pool.report()

    assert [result["unit"] for result in results] == list(range(6))
    assert all(result["initializer_calls"] == 1 for result in results)
    assert all(result["payload_total"] == float(payload.sum()) for result in results)
    worker_pids = {result["pid"] for result in results}
    assert os.getpid() not in worker_pids
    assert len(worker_pids) <= report.worker_starts == 2
    assert report.units_completed == 6


def test_workers_are_replaced_after_their_unit_limit_and_never_outnumber_the_setting() -> (
    None
):
    with WorkerPool(
        WorkerPoolSettings(workers=2, max_units_per_worker=2),
        initializer=units.initialize_with_payload,
        initargs=(np.ones(10),),
        unit_function=units.describe_worker,
    ) as pool:
        results = list(pool.map(range(7)))
        report = pool.report()

    assert [result["unit"] for result in results] == list(range(7))
    units_per_worker = Counter(result["pid"] for result in results)
    assert max(units_per_worker.values()) <= 2
    assert len(units_per_worker) >= 4
    # Each replacement worker ran its own initializer once.
    assert all(result["initializer_calls"] == 1 for result in results)
    assert report.worker_starts >= len(units_per_worker)
    assert report.max_live_workers <= 2


def test_a_second_map_reuses_the_live_workers() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=1),
        initializer=units.initialize_with_payload,
        initargs=(np.ones(3),),
        unit_function=units.describe_worker,
    ) as pool:
        first = list(pool.map(range(2)))
        second = list(pool.map(range(2, 4)))
        report = pool.report()

    assert [result["unit"] for result in first + second] == [0, 1, 2, 3]
    assert len({result["pid"] for result in first + second}) == 1
    assert report.worker_starts == 1


def test_no_unit_starts_further_ahead_than_the_window_allows() -> None:
    # Unit 0 runs long. With a window of two units, unit 2 may not start until
    # unit 0's result has been handed back, although a third worker is idle.
    work = [(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.0)]
    with WorkerPool(
        WorkerPoolSettings(workers=3, max_units_ahead=2),
        unit_function=units.record_run_times,
    ) as pool:
        results = list(pool.map(work))

    assert [value for value, _, _ in results] == [0, 1, 2, 3]
    unit_zero_ended = results[0][2]
    assert all(started >= unit_zero_ended for _, started, _ in results[2:])


def test_a_worker_that_dies_has_its_unit_run_again_in_a_fresh_worker(tmp_path) -> None:
    markers = [tmp_path / f"unit-{index}" for index in range(3)]
    # Only unit 1 finds no marker, so only its first attempt kills its worker.
    markers[0].write_text("not this one")
    markers[2].write_text("not this one")
    work = [(index, str(marker)) for index, marker in enumerate(markers)]
    with WorkerPool(
        WorkerPoolSettings(workers=2, max_attempts=2),
        unit_function=units.die_on_first_attempt,
    ) as pool:
        results = list(pool.map(work))
        report = pool.report()

    assert [value for value, _ in results] == [0, 1, 2]
    dead_worker = int(markers[1].read_text())
    assert results[1][1] != dead_worker
    assert len(report.failed_attempts) == 1
    failure = report.failed_attempts[0]
    assert (failure.unit_index, failure.attempt, failure.worker_pid) == (
        1,
        1,
        dead_worker,
    )
    assert "exited with code 97" in failure.cause


def test_a_unit_that_keeps_killing_its_worker_stops_the_run_with_its_label() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=2, max_attempts=2),
        unit_function=units.always_die,
        describe_unit=lambda index, unit: f"fixture batch {index + 1}",
    ) as pool:
        with pytest.raises(
            WorkerPoolUnitError, match=r"fixture batch 1 failed on all 2 attempts"
        ) as failure:
            list(pool.map([0]))

    assert failure.value.unit_index == 0
    assert failure.value.label == "fixture batch 1"
    assert len(failure.value.causes) == 2
    assert all("exited with code 97" in cause for cause in failure.value.causes)


def test_a_worker_over_its_memory_cap_is_stopped_and_its_unit_run_again(
    tmp_path, idle_worker_bytes
) -> None:
    marker = tmp_path / "held"
    cap = idle_worker_bytes + CAP_MARGIN
    with WorkerPool(
        WorkerPoolSettings(workers=1, memory_cap_bytes=cap, memory_poll_seconds=0.05),
        unit_function=units.hold_memory_on_first_attempt,
    ) as pool:
        results = list(pool.map([(7, str(marker), 3 * CAP_MARGIN // MIB)]))
        report = pool.report()

    assert results[0][0] == 7
    assert results[0][1] != int(marker.read_text())
    assert len(report.failed_attempts) == 1
    assert "memory cap" in report.failed_attempts[0].cause
    assert report.peak_worker_memory_bytes > cap


def test_a_unit_that_needs_more_than_the_memory_cap_stops_the_run(
    idle_worker_bytes,
) -> None:
    with WorkerPool(
        WorkerPoolSettings(
            workers=1,
            memory_cap_bytes=idle_worker_bytes + CAP_MARGIN,
            memory_poll_seconds=0.05,
        ),
        unit_function=units.always_hold_memory,
    ) as pool:
        with pytest.raises(WorkerPoolUnitError, match="unit 1/1") as failure:
            list(pool.map([3 * CAP_MARGIN // MIB]))

    assert len(failure.value.causes) == 2
    assert all("memory cap" in cause for cause in failure.value.causes)


def test_a_memory_error_runs_the_unit_again_in_a_fresh_worker(tmp_path) -> None:
    marker = tmp_path / "memory-error"
    with WorkerPool(
        WorkerPoolSettings(workers=1), unit_function=units.memory_error_on_first_attempt
    ) as pool:
        results = list(pool.map([(5, str(marker))]))
        report = pool.report()

    assert results[0][0] == 5
    assert results[0][1] != int(marker.read_text())
    assert "MemoryError: fixture allocation failed" in report.failed_attempts[0].cause


def test_a_unit_exception_stops_the_run_without_running_it_again() -> None:
    pool = WorkerPool(
        WorkerPoolSettings(workers=2), unit_function=units.refuse_unit_two
    )
    with pool:
        with pytest.raises(
            WorkerPoolUnitError, match=r"unit 3/4 .*ValueError: fixture unit 2 refuses"
        ) as failure:
            list(pool.map(range(4)))

    assert len(failure.value.causes) == 1
    assert "Traceback" in str(failure.value.__cause__)
    with pytest.raises(WorkerPoolError, match="closed"):
        list(pool.map(range(1)))


def test_a_result_the_worker_cannot_send_stops_the_run() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=1), unit_function=units.return_unpicklable
    ) as pool:
        with pytest.raises(WorkerPoolUnitError, match="unit 1/1 .*could not be sent"):
            list(pool.map([0]))


def test_an_initializer_failure_stops_the_run_before_any_unit() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=2),
        initializer=units.fail_to_start,
        unit_function=units.describe_worker,
    ) as pool:
        with pytest.raises(WorkerPoolError, match="fixture initializer refuses"):
            list(pool.map(range(3)))


def test_the_worker_environment_is_set_before_the_worker_imports_anything(
    monkeypatch,
) -> None:
    monkeypatch.delenv(units.ENVIRONMENT_VARIABLE, raising=False)
    settings = WorkerPoolSettings(
        workers=1, worker_environment={units.ENVIRONMENT_VARIABLE: "set for workers"}
    )
    with WorkerPool(settings, unit_function=units.report_environment) as pool:
        (result,) = pool.map([0])

    assert result["at_import"] == "set for workers"
    assert result["at_unit"] == "set for workers"
    assert units.ENVIRONMENT_VARIABLE not in os.environ


def test_without_a_worker_environment_workers_inherit_the_parents(monkeypatch) -> None:
    monkeypatch.setenv(units.ENVIRONMENT_VARIABLE, "the parent's value")
    with WorkerPool(
        WorkerPoolSettings(workers=1), unit_function=units.report_environment
    ) as pool:
        (result,) = pool.map([0])

    assert result["at_import"] == "the parent's value"
    assert os.environ[units.ENVIRONMENT_VARIABLE] == "the parent's value"


def test_closing_an_unfinished_map_stops_every_worker() -> None:
    pool = WorkerPool(
        WorkerPoolSettings(workers=2), unit_function=units.sleep_then_return
    )
    results = pool.map([(index, 0.3) for index in range(6)])
    assert next(results) == 0
    results.close()

    assert multiprocessing.active_children() == []
    with pytest.raises(WorkerPoolError, match="closed"):
        list(pool.map([(0, 0.0)]))


@pytest.mark.parametrize(
    "setting",
    [
        {"workers": 0},
        {"max_units_per_worker": 0},
        {"max_attempts": 0},
        {"memory_cap_bytes": 0},
        {"max_units_ahead": 0},
        {"planned_worker_peak_bytes": 0},
        {"memory_poll_seconds": 0.0},
        # Longer than a thread can wait for, which would end the memory thread.
        {"memory_poll_seconds": 1e10},
    ],
)
def test_settings_refuse_values_that_cannot_run(setting) -> None:
    with pytest.raises(ValueError, match=next(iter(setting))):
        WorkerPoolSettings(**{"workers": 2, **setting})


def test_functions_a_worker_cannot_import_are_refused_before_any_worker_starts() -> (
    None
):
    with pytest.raises(TypeError, match="importable"):
        WorkerPool(
            WorkerPoolSettings(workers=1), unit_function=lambda state, unit: unit
        )
    with pytest.raises(TypeError, match="importable"):
        WorkerPool(
            WorkerPoolSettings(workers=1),
            initializer=lambda: None,
            unit_function=units.describe_worker,
        )


def test_process_memory_bytes_sees_a_process_grow_and_exit() -> None:
    """Read a fresh child process, not this one.

    A test process that has run for an hour can hold a large freed block its C
    allocator reuses, so a new array there may add no resident pages at all
    (seen on the Linux CI runners: the same 3.2 GB before and after).
    """
    script = (
        "import sys\n"
        "import numpy as np\n"
        "print('started', flush=True)\n"
        "sys.stdin.readline()\n"
        "held = np.ones(256 * 1024 * 1024 // 8)\n"
        "print('holding', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "started"
        before = process_memory_bytes(child.pid)
        child.stdin.write("\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "holding"
        after = process_memory_bytes(child.pid)
    finally:
        child.kill()
        child.wait()
        child.stdin.close()
        child.stdout.close()

    assert before is not None and before > 10 * MIB
    assert after - before >= 200 * MIB
    assert process_memory_bytes(child.pid) is None  # Exited and reaped.


def _held_by_another_thread(lock) -> bool:
    """Whether a thread other than a fresh one holds ``lock`` (an RLock)."""
    acquired = []

    def try_to_acquire() -> None:
        got = lock.acquire(timeout=0.05)
        acquired.append(got)
        if got:
            lock.release()

    thread = threading.Thread(target=try_to_acquire)
    thread.start()
    thread.join()
    return not acquired[0]


def test_the_memory_cap_is_enforced_while_another_worker_starts(monkeypatch) -> None:
    """Starting a worker can block for as long as the worker takes to import.

    The memory thread must still be able to stop a worker over its cap, so a
    start must not hold the lock that thread needs.
    """
    pool = WorkerPool(WorkerPoolSettings(workers=1), unit_function=units.echo)
    starts_under_lock = []
    real_environment_for_start = worker_pool_module._environment_for_start

    @contextlib.contextmanager
    def recording_environment_for_start(environment):
        # Entered around ``process.start()`` in the pool's worker start.
        starts_under_lock.append(_held_by_another_thread(pool._shared.lock))
        with real_environment_for_start(environment):
            yield

    monkeypatch.setattr(
        worker_pool_module, "_environment_for_start", recording_environment_for_start
    )
    with pool:
        list(pool.map([0]))
    assert starts_under_lock == [False]


def test_resuming_a_map_after_the_pool_closed_raises_and_starts_nothing() -> None:
    pool = WorkerPool(
        WorkerPoolSettings(workers=2), unit_function=units.sleep_then_return
    )
    results = pool.map([(index, 0.3) for index in range(6)])
    assert next(results) == 0
    pool.close()
    starts = pool.report().worker_starts

    with pytest.raises(WorkerPoolError, match="closed"):
        next(results)
    assert pool.report().worker_starts == starts
    assert multiprocessing.active_children() == []


def test_a_worker_that_will_not_exit_after_being_stopped_is_killed(monkeypatch) -> None:
    monkeypatch.setattr(worker_pool_module, "_STOP_SECONDS", 1.0)
    started = time.monotonic()
    with WorkerPool(
        WorkerPoolSettings(workers=1, max_units_per_worker=1),
        initializer=units.start_lingering_thread,
        unit_function=units.echo,
    ) as pool:
        results = list(pool.map(range(2)))

    assert results == [0, 1]
    assert time.monotonic() - started < 60


def _unclosed_run() -> list:
    pool = WorkerPool(WorkerPoolSettings(workers=2), unit_function=units.echo)
    return list(pool.map(range(2)))


def test_a_pool_dropped_without_closing_stops_its_workers() -> None:
    assert len(_unclosed_run()) == 2
    gc.collect()
    deadline = time.monotonic() + 30
    while multiprocessing.active_children() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert multiprocessing.active_children() == []


def _process_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if not Path("/proc/self/stat").exists():
        # No /proc on this platform: the signal is the only evidence.
        return True
    try:
        # An exited process its new parent has not reaped yet is a zombie.
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        # The process ended after the signal: its /proc entry went away before
        # or during the read.
        return False
    return state != "Z"


@pytest.mark.parametrize("fork_holder", [False, True], ids=["alone", "forked-child"])
def test_busy_workers_exit_when_their_parent_is_killed(tmp_path, fork_holder) -> None:
    """With ``forked-child``, a child the parent forked keeps copies of the
    parent's pipe ends open, so the pipes alone cannot show the parent died."""
    repository = paths_for("microcosm-build").repository
    environment = {**os.environ, "PYTHONPATH": str(repository)}
    parent = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "test_support.microcosm_build.worker_pool_orphan_parent",
            str(tmp_path),
            *(["--fork-holder"] if fork_holder else []),
        ],
        cwd=repository,
        env=environment,
    )
    holder_file = tmp_path / "holder"
    try:
        deadline = time.monotonic() + 90
        while len(list(tmp_path.glob("worker-*"))) < 2 or (
            fork_holder and not holder_file.exists()
        ):
            assert parent.poll() is None, "the parent process exited early"
            assert time.monotonic() < deadline, "the workers did not start"
            time.sleep(0.2)
        worker_pids = [
            int(path.name.split("-")[1]) for path in tmp_path.glob("worker-*")
        ]
    finally:
        parent.kill()
        parent.wait()

    try:
        deadline = time.monotonic() + 20
        while (
            any(_process_running(pid) for pid in worker_pids)
            and time.monotonic() < deadline
        ):
            time.sleep(0.2)
        still_running = [pid for pid in worker_pids if _process_running(pid)]
        for pid in still_running:
            os.kill(pid, signal.SIGKILL)
    finally:
        if holder_file.exists():
            holder = int(holder_file.read_text())
            if _process_running(holder):
                os.kill(holder, signal.SIGKILL)
    assert still_running == []


def test_taking_every_result_finishes_the_map_without_exhausting_it() -> None:
    with WorkerPool(WorkerPoolSettings(workers=2), unit_function=units.echo) as pool:
        results = pool.map(range(3))
        assert [next(results) for _ in range(3)] == [0, 1, 2]
        results.close()
        assert list(pool.map(range(2))) == [0, 1]


def test_a_unit_the_worker_cannot_unpickle_stops_the_run_with_its_cause() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=1, max_attempts=3),
        unit_function=units.echo,
    ) as pool:
        with pytest.raises(
            WorkerPoolUnitError, match=r"unit 1/1 .*ValueError: this object cannot"
        ) as failure:
            list(pool.map([units.RefusesToUnpickle()]))
        assert pool.report().worker_starts == 1
    assert len(failure.value.causes) == 1


def test_a_result_the_parent_cannot_unpickle_stops_the_run_with_its_label() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=1),
        unit_function=units.return_object_the_parent_cannot_unpickle,
    ) as pool:
        with pytest.raises(
            WorkerPoolUnitError, match=r"unit 1/1 .*could not be read in the parent"
        ):
            list(pool.map([0]))


def test_memory_a_unit_leaves_behind_is_not_charged_to_the_next_unit(
    idle_worker_bytes,
) -> None:
    # The memory thread's first reading comes long after this test ends, so
    # only the reading taken when unit 0 returns can see what it keeps.
    settings = WorkerPoolSettings(
        workers=1,
        memory_cap_bytes=idle_worker_bytes + CAP_MARGIN,
        memory_poll_seconds=300.0,
        max_attempts=1,
    )
    kept = 3 * CAP_MARGIN // MIB
    with WorkerPool(settings, unit_function=units.keep_memory_after_returning) as pool:
        assert list(pool.map([(0, kept), (1, 0)])) == [0, 1]
        report = pool.report()

    assert report.failed_attempts == ()
    assert report.workers_stopped_over_cap == 1


def test_a_worker_environment_value_that_cannot_be_encoded_is_refused() -> None:
    with pytest.raises(ValueError, match="worker_environment"):
        WorkerPoolSettings(
            workers=1,
            worker_environment={
                "MICROCOSM_TEST_OK": "1",
                "MICROCOSM_TEST_BAD": "\ud800",
            },
        )


def test_a_dead_worker_is_noticed_when_something_else_collects_children() -> None:
    previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        with WorkerPool(
            WorkerPoolSettings(workers=1, max_attempts=2),
            unit_function=units.always_die,
        ) as pool:
            with pytest.raises(WorkerPoolUnitError, match="unit 1/1 failed on all 2"):
                list(pool.map([0]))
    finally:
        signal.signal(signal.SIGCHLD, previous)


def test_a_function_defined_where_workers_cannot_import_it_is_refused(
    monkeypatch,
) -> None:
    script_main = ModuleType("__main__")  # As under ``python -c`` or a REPL.

    def typed_at_the_prompt(state, unit):
        return unit

    typed_at_the_prompt.__module__ = "__main__"
    typed_at_the_prompt.__qualname__ = "typed_at_the_prompt"
    script_main.typed_at_the_prompt = typed_at_the_prompt
    monkeypatch.setitem(sys.modules, "__main__", script_main)

    with pytest.raises(TypeError, match="importable"):
        WorkerPool(WorkerPoolSettings(workers=1), unit_function=typed_at_the_prompt)


def test_a_finished_maps_generator_cannot_release_a_running_maps_turn() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=2), unit_function=units.sleep_then_return
    ) as pool:
        first = pool.map([(0, 0.0)])
        assert next(first) == 0  # Its last result: the map is over.
        second = pool.map([(10, 0.0), (11, 2.0)])
        assert next(second) == 10
        first.close()  # Must not end the second map's turn.
        with pytest.raises(WorkerPoolError, match="already running"):
            next(pool.map([(20, 0.0)]))
        assert list(second) == [11]


def test_closing_from_inside_the_memory_thread_stops_every_worker(monkeypatch) -> None:
    """A garbage collection can run in any thread, including the memory thread
    while it holds the pool's lock, and close an abandoned map there."""
    pool = WorkerPool(
        WorkerPoolSettings(workers=2, memory_poll_seconds=0.05),
        unit_function=units.sleep_then_return,
    )
    armed = threading.Event()
    outcome: dict[str, str] = {}
    real_has_exited = worker_pool_module._has_exited

    def has_exited(worker):
        # Called by the memory thread with the pool's lock held.
        if (
            armed.is_set()
            and threading.current_thread().name == "worker-pool-memory"
            and "close" not in outcome
        ):
            outcome["close"] = "started"
            try:
                pool.close()
                outcome["close"] = "finished"
            except BaseException as error:
                outcome["close"] = repr(error)
        return real_has_exited(worker)

    monkeypatch.setattr(worker_pool_module, "_has_exited", has_exited)
    results = pool.map([(0, 0.0), (1, 30.0)])
    assert next(results) == 0
    armed.set()
    deadline = time.monotonic() + 30
    while outcome.get("close") in (None, "started") and time.monotonic() < deadline:
        time.sleep(0.05)

    assert outcome.get("close") == "finished"
    assert multiprocessing.active_children() == []
    with pytest.raises(WorkerPoolError, match="closed"):
        next(results)


def test_a_stale_memory_reading_does_not_kill_a_worker_on_a_later_unit(
    monkeypatch, tmp_path, idle_worker_bytes
) -> None:
    marker = tmp_path / "unit-0-started"
    real_reading = worker_pool_module.process_memory_bytes
    stale = threading.Event()

    def reading(pid):
        if (
            threading.current_thread().name == "worker-pool-memory"
            and marker.exists()
            and not stale.is_set()
        ):
            # Read during unit 0, acted on after unit 1 has started.
            stale.set()
            time.sleep(1.5)
            return 10 * 1024**3
        return real_reading(pid)

    monkeypatch.setattr(worker_pool_module, "process_memory_bytes", reading)
    settings = WorkerPoolSettings(
        workers=1,
        memory_cap_bytes=idle_worker_bytes + CAP_MARGIN,
        memory_poll_seconds=0.05,
        max_attempts=1,
    )
    with WorkerPool(settings, unit_function=units.mark_then_sleep) as pool:
        assert list(pool.map([(0, str(marker), 0.3), (1, "", 3.0)])) == [0, 1]
        assert pool.report().failed_attempts == ()


def test_workers_exchange_messages_over_pipes() -> None:
    """Socket pairs carry large results several times slower on macOS."""
    with WorkerPool(WorkerPoolSettings(workers=1), unit_function=units.echo) as pool:
        assert list(pool.map([0])) == [0]
        (worker,) = pool._shared.workers
        for end in (worker.to_worker, worker.from_worker):
            assert stat.S_ISFIFO(os.fstat(end.fileno()).st_mode)


def test_an_idle_worker_gets_its_next_unit_while_the_caller_holds_a_result() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=1), unit_function=units.record_run_times
    ) as pool:
        results = pool.map([(0, 0.0), (1, 0.0)])
        next(results)
        time.sleep(1.0)  # The caller works on result 0.
        resumed = time.monotonic()
        (_, unit_one_started, _) = next(results)

    assert unit_one_started < resumed


def test_a_result_already_handed_back_is_not_kept_while_map_waits() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=1), unit_function=units.array_after_sleep
    ) as pool:
        results = pool.map([0.0, 2.0])
        first = next(results)
        reference = weakref.ref(first)
        del first
        observed: dict[str, bool] = {}
        timer = threading.Timer(
            1.0, lambda: observed.setdefault("alive", reference() is not None)
        )
        timer.start()
        next(results)
        timer.join()

    assert observed == {"alive": False}


def test_a_stopped_worker_is_killed_at_its_deadline_between_maps(monkeypatch) -> None:
    monkeypatch.setattr(worker_pool_module, "_STOP_SECONDS", 1.0)
    with WorkerPool(
        WorkerPoolSettings(workers=1, max_units_per_worker=1, memory_poll_seconds=0.1),
        initializer=units.start_lingering_thread,
        unit_function=units.echo,
    ) as pool:
        assert list(pool.map([0])) == [0]
        (worker,) = pool._shared.workers  # Told to stop; kept alive by a thread.
        deadline = time.monotonic() + 20
        while (
            not worker_pool_module._has_exited(worker) and time.monotonic() < deadline
        ):
            time.sleep(0.1)
        assert worker_pool_module._has_exited(worker)


def test_a_kill_the_operating_system_refuses_does_not_raise(monkeypatch) -> None:
    def refuse(pid, signal_number):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(worker_pool_module.os, "kill", refuse)
    read_end, write_end = os.pipe()
    try:
        worker = SimpleNamespace(
            exited=False,
            pidfd=None,
            pid=999_999,
            process=SimpleNamespace(sentinel=read_end),
        )
        worker_pool_module._kill(worker)
    finally:
        os.close(read_end)
        os.close(write_end)


def _fail_one_send(monkeypatch, pool, *, while_ready: bool) -> list[int]:
    """Make the parent's next unit or start-up send find its worker dead.

    The send kills the worker and raises ``BrokenPipeError``, as a send does
    when the worker dies (an out-of-memory kill, say) while reading it.
    Returns the killed workers' process IDs.
    """
    from multiprocessing.connection import Connection

    real_send_bytes = Connection.send_bytes
    killed: list[int] = []

    def send_bytes(connection, *args, **kwargs):
        workers = pool._shared.workers
        if not killed and workers and workers[-1].ready is while_ready:
            killed.append(workers[-1].pid)
            os.kill(workers[-1].pid, signal.SIGKILL)
            raise BrokenPipeError(32, "Broken pipe")
        return real_send_bytes(connection, *args, **kwargs)

    monkeypatch.setattr(Connection, "send_bytes", send_bytes)
    return killed


def test_a_unit_whose_worker_dies_while_receiving_it_is_charged_an_attempt(
    monkeypatch,
) -> None:
    pool = WorkerPool(
        WorkerPoolSettings(workers=1, max_attempts=2), unit_function=units.echo
    )
    killed = _fail_one_send(monkeypatch, pool, while_ready=True)
    with pool:
        assert list(pool.map([0])) == [0]
        report = pool.report()

    assert len(killed) == 1
    assert [
        (attempt.unit_index, attempt.worker_pid) for attempt in report.failed_attempts
    ] == [(0, killed[0])]


def test_a_worker_that_dies_while_receiving_its_start_up_data_is_a_failed_start(
    monkeypatch,
) -> None:
    pool = WorkerPool(
        WorkerPoolSettings(workers=1, max_attempts=2),
        initializer=units.initialize_with_payload,
        initargs=(np.ones(10),),
        unit_function=units.describe_worker,
    )
    killed = _fail_one_send(monkeypatch, pool, while_ready=False)
    with pool:
        (result,) = pool.map([0])
        report = pool.report()

    assert len(killed) == 1
    assert result["pid"] != killed[0]
    assert report.worker_starts == 2


def test_a_units_iterable_that_raises_leaves_the_pool_usable() -> None:
    def units_that_fail():
        yield 0
        raise ValueError("fixture units iterable fails")

    with WorkerPool(WorkerPoolSettings(workers=1), unit_function=units.echo) as pool:
        with pytest.raises(ValueError, match="fixture units iterable fails"):
            next(pool.map(units_that_fail()))
        assert list(pool.map([1])) == [1]


def test_closing_while_this_thread_holds_the_pools_lock_returns() -> None:
    """A garbage collection inside ``report()``, which holds the lock, can close
    an abandoned map; ``close`` must not then wait for the memory thread,
    which is waiting for that lock."""
    pool = WorkerPool(
        WorkerPoolSettings(workers=2, memory_poll_seconds=0.02),
        unit_function=units.sleep_then_return,
    )
    results = pool.map([(0, 0.0), (1, 30.0)])
    assert next(results) == 0
    with pool._shared.lock:
        time.sleep(0.2)  # The memory thread is now waiting for the lock.
        pool.close()
    assert multiprocessing.active_children() == []


def test_handing_back_a_result_frees_its_place_for_an_idle_worker() -> None:
    with WorkerPool(
        WorkerPoolSettings(workers=1, max_units_ahead=1),
        unit_function=units.record_run_times,
    ) as pool:
        results = pool.map([(0, 0.0), (1, 0.0)])
        next(results)
        time.sleep(1.0)  # The caller works on result 0.
        resumed = time.monotonic()
        (_, unit_one_started, _) = next(results)

    assert unit_one_started < resumed


# ---------------------------------------------------------------------------
# Holding new work while the machine's free memory is low (tracker task 2.6 · 3)
# ---------------------------------------------------------------------------

GIB = 1024 * MIB
#: One worker's planned peak in these tests: far above what a test worker
#: holds, so each starting or running worker counts nearly all of it as
#: growth still to come.
PLANNED_PEAK = 8 * GIB


def _free_memory(monkeypatch, reading) -> list[int]:
    """Make the pool read ``reading()`` as the machine's free memory; the
    returned list collects every reading the pool took."""
    readings: list[int] = []

    def read() -> int:
        value = int(reading())
        readings.append(value)
        return value

    monkeypatch.setattr(worker_pool_module, "_free_memory_bytes", read)
    return readings


def _never_overlap(results) -> bool:
    """True when each unit started after the one before it ended."""
    spans = sorted((started, ended) for _, started, ended in results)
    return all(
        later_start >= earlier_end
        for (_, earlier_end), (later_start, _) in zip(spans, spans[1:], strict=False)
    )


def test_with_room_for_every_worker_nothing_is_held(monkeypatch) -> None:
    readings = _free_memory(monkeypatch, lambda: 100 * GIB)
    events = []
    with WorkerPool(
        WorkerPoolSettings(workers=3, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.record_run_times,
        report_hold=events.append,
    ) as pool:
        results = list(pool.map([(index, 0.5) for index in range(6)]))
        report = pool.report()

    assert [value for value, _, _ in results] == list(range(6))
    assert report.max_live_workers == 3
    assert (report.holds, report.held_seconds, report.units_sent_while_held) == (
        0,
        0.0,
        0,
    )
    assert report.lowest_free_memory_bytes == 100 * GIB
    assert readings, "the pool never read the machine's free memory"
    assert events == []


def test_without_room_for_one_more_worker_units_run_one_at_a_time(
    monkeypatch,
) -> None:
    """Below one worker's planned peak, new units and worker starts wait while
    a unit runs; with nothing starting or running, the next unit goes out
    anyway, so the run finishes one unit at a time."""
    _free_memory(monkeypatch, lambda: 1 * GIB)
    events = []
    with WorkerPool(
        WorkerPoolSettings(workers=3, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.record_run_times,
        report_hold=events.append,
    ) as pool:
        results = list(pool.map([(index, 0.2) for index in range(5)]))
        report = pool.report()

    assert [value for value, _, _ in results] == list(range(5))
    assert _never_overlap(results)
    assert report.max_live_workers == 1
    assert report.holds == 1
    assert report.units_sent_while_held == 5
    assert report.lowest_free_memory_bytes == 1 * GIB
    assert report.held_seconds > 0
    # The hold started with the run and was still on when the run ended.
    assert [(event.holding, event.run_ended) for event in events] == [
        (True, False),
        (False, True),
    ]
    started, ended = events
    assert started.free_memory_bytes == 1 * GIB
    assert started.planned_worker_peak_bytes == PLANNED_PEAK
    assert started.held_seconds is None
    assert 0 < ended.held_seconds <= report.held_seconds


def test_workers_starting_or_running_count_their_growth_up_to_the_planned_peak(
    monkeypatch,
) -> None:
    """With room for two workers at their planned peak, the pool starts two
    of the four it may: each started worker counts the planned peak less its
    memory as growth still to come."""
    _free_memory(monkeypatch, lambda: 20 * GIB)
    with WorkerPool(
        WorkerPoolSettings(workers=4, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.record_run_times,
    ) as pool:
        results = list(pool.map([(index, 0.4) for index in range(8)]))
        report = pool.report()

    assert [value for value, _, _ in results] == list(range(8))
    assert report.max_live_workers == 2
    assert report.holds >= 1
    assert report.units_sent_while_held == 0


def test_a_worker_already_at_its_planned_peak_counts_no_further_growth(
    monkeypatch,
) -> None:
    """A planned peak below what a test worker holds once it has started (a
    Python interpreter with NumPy imported): the second worker waits only
    until the first holds at least 8 MiB, when 24 MiB free less the first's
    growth still to come leaves the 16 MiB peak."""
    planned_peak = 16 * MIB
    _free_memory(monkeypatch, lambda: 24 * MIB)
    with WorkerPool(
        WorkerPoolSettings(workers=2, planned_worker_peak_bytes=planned_peak),
        unit_function=units.record_run_times,
    ) as pool:
        results = list(pool.map([(index, 0.5) for index in range(6)]))
        report = pool.report()

    assert [value for value, _, _ in results] == list(range(6))
    # Held once, at the first start, before any reading of the first worker.
    assert report.holds >= 1
    assert report.max_live_workers == 2


def test_growth_still_to_come_is_never_below_zero(monkeypatch) -> None:
    """A worker already above the planned peak frees no room for another: with
    free memory below the peak, one worker runs the units one at a time."""
    _free_memory(monkeypatch, lambda: 4 * MIB)
    with WorkerPool(
        WorkerPoolSettings(workers=2, planned_worker_peak_bytes=8 * MIB),
        unit_function=units.record_run_times,
    ) as pool:
        results = list(pool.map([(index, 0.3) for index in range(4)]))
        report = pool.report()

    assert [value for value, _, _ in results] == list(range(4))
    assert _never_overlap(results)
    assert report.max_live_workers == 1
    assert report.units_sent_while_held == 4


def test_an_idle_worker_waits_while_another_runs_without_room_for_both(
    monkeypatch, tmp_path
) -> None:
    """Unit 1 lowers free memory below room for two workers at their planned
    peak while unit 0 runs: the worker that ran unit 1 is given unit 2 only
    once unit 0 has finished. Unit 0 waits for unit 1's marker, so the two
    run at once in different workers."""
    unit_zero_started, memory_low = tmp_path / "unit-0-started", tmp_path / "low"
    _free_memory(
        monkeypatch,
        lambda: PLANNED_PEAK * 3 // 2 if memory_low.exists() else 100 * GIB,
    )
    work = [
        (0, 2.0, str(unit_zero_started), str(memory_low), None),
        (1, 0.0, None, str(unit_zero_started), str(memory_low)),
        (2, 0.2, None, None, None),
        (3, 0.2, None, None, None),
    ]
    with WorkerPool(
        WorkerPoolSettings(workers=2, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.run_after_marker,
    ) as pool:
        results = list(pool.map(work))
        report = pool.report()

    assert [value for value, _, _ in results] == [0, 1, 2, 3]
    (_, _, unit_zero_ended), _, (_, unit_two_started, _), _ = results
    assert unit_two_started >= unit_zero_ended
    assert report.max_live_workers == 2
    assert report.holds >= 1
    assert report.units_sent_while_held == 0


def test_a_hold_ends_when_free_memory_rises(monkeypatch) -> None:
    free = [1 * GIB]
    _free_memory(monkeypatch, lambda: free[0])
    events = []
    with WorkerPool(
        WorkerPoolSettings(workers=2, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.record_run_times,
        report_hold=events.append,
    ) as pool:
        results = pool.map([(index, 0.3) for index in range(8)])
        first = next(results)
        free[0] = 100 * GIB
        rest = list(results)
        report = pool.report()

    assert [first[0], *(value for value, _, _ in rest)] == list(range(8))
    assert [(event.holding, event.run_ended) for event in events] == [
        (True, False),
        (False, False),
    ]
    assert events[1].free_memory_bytes == 100 * GIB
    assert events[1].held_seconds > 0
    assert report.holds == 1
    assert report.max_live_workers == 2
    assert report.lowest_free_memory_bytes == 1 * GIB


def test_closing_the_pool_during_a_map_ends_its_hold(monkeypatch) -> None:
    _free_memory(monkeypatch, lambda: 1 * GIB)
    events = []
    pool = WorkerPool(
        WorkerPoolSettings(workers=2, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.record_run_times,
        report_hold=events.append,
    )
    results = pool.map([(index, 0.1) for index in range(4)])
    next(results)
    pool.close()

    assert [(event.holding, event.run_ended) for event in events] == [
        (True, False),
        (False, True),
    ]
    held_seconds = pool.report().held_seconds
    assert held_seconds == events[1].held_seconds
    results.close()
    assert len(events) == 2


def test_a_finished_map_closed_late_leaves_a_later_maps_hold_alone(
    monkeypatch,
) -> None:
    free = [100 * GIB]
    _free_memory(monkeypatch, lambda: free[0])
    events = []
    with WorkerPool(
        WorkerPoolSettings(workers=2, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.record_run_times,
        report_hold=events.append,
    ) as pool:
        first = pool.map([(0, 0.0)])
        assert next(first)[0] == 0
        free[0] = 1 * GIB
        second = pool.map([(index, 0.1) for index in range(3)])
        assert next(second)[0] == 0
        assert [event.holding for event in events] == [True]
        # The first map's generator, paused after its last result, closes now.
        first.close()
        assert [event.holding for event in events] == [True]
        assert [value for value, _, _ in second] == [1, 2]

    assert [(event.holding, event.run_ended) for event in events] == [
        (True, False),
        (False, True),
    ]


def test_an_error_from_report_hold_stops_the_map_and_ends_the_hold(
    monkeypatch,
) -> None:
    _free_memory(monkeypatch, lambda: 1 * GIB)
    events = []

    def refuse_a_hold(hold) -> None:
        events.append(hold)
        if hold.holding:
            raise RuntimeError("the hold could not be reported")

    pool = WorkerPool(
        WorkerPoolSettings(workers=2, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.record_run_times,
        report_hold=refuse_a_hold,
    )
    with pytest.raises(RuntimeError, match="could not be reported"):
        list(pool.map([(index, 0.1) for index in range(3)]))

    assert [(event.holding, event.run_ended) for event in events] == [
        (True, False),
        (False, True),
    ]
    assert pool.report().holds == 1
    with pytest.raises(WorkerPoolError, match="closed"):
        list(pool.map([(0, 0.0)]))


def test_a_retry_waits_for_room_like_a_new_unit(monkeypatch, tmp_path) -> None:
    """Unit 0 kills its worker while unit 1 runs, and free memory then falls
    below the planned peak: its second attempt waits until unit 1 has
    finished, then goes out with nothing else running."""
    started_one, died = tmp_path / "unit-1-started", tmp_path / "unit-0-died"
    _free_memory(monkeypatch, lambda: 1 * GIB if died.exists() else 100 * GIB)
    work = [
        (0, 0.0, None, str(died), str(started_one)),
        (1, 4.0, str(started_one), None, None),
    ]
    with WorkerPool(
        WorkerPoolSettings(workers=2, planned_worker_peak_bytes=PLANNED_PEAK),
        unit_function=units.run_or_die_once,
    ) as pool:
        (_, retry_started, _), (_, _, unit_one_ended) = list(pool.map(work))
        report = pool.report()

    assert [attempt.unit_index for attempt in report.failed_attempts] == [0]
    assert retry_started >= unit_one_ended
    assert report.units_sent_while_held == 1


def test_a_pool_that_cannot_read_free_memory_refuses_to_hold(monkeypatch) -> None:
    def unreadable() -> int:
        raise ModuleNotFoundError("No module named 'psutil'")

    monkeypatch.setattr(worker_pool_module, "_free_memory_bytes", unreadable)
    with pytest.raises(WorkerPoolError, match="free memory"):
        WorkerPool(
            WorkerPoolSettings(workers=2, planned_worker_peak_bytes=PLANNED_PEAK),
            unit_function=units.echo,
        )
    # Without a planned peak the pool reads no free memory.
    with WorkerPool(WorkerPoolSettings(workers=1), unit_function=units.echo) as pool:
        assert list(pool.map([7])) == [7]


# ---------------------------------------------------------------------------
# The 1-vs-N byte-identity helper
# ---------------------------------------------------------------------------

_HOUSEHOLDS = 5_003
_BATCH_SIZE = 500


def _household_arrays():
    generator = np.random.default_rng(20261125)
    values = generator.lognormal(10.0, 1.5, _HOUSEHOLDS)
    weights = generator.uniform(0.5, 3.0, _HOUSEHOLDS)
    return values, weights


def _household_batches():
    return [
        (start, min(start + _BATCH_SIZE, _HOUSEHOLDS))
        for start in range(0, _HOUSEHOLDS, _BATCH_SIZE)
    ]


def _join_in_batch_order(parts):
    """Concatenate per-household arrays and sum totals in batch order."""
    total = np.float64(parts[0]["weighted_total"])
    for part in parts[1:]:
        total = np.add(total, part["weighted_total"])
    return {
        "per_household": np.concatenate([part["per_household"] for part in parts]),
        "weighted_total": total,
        "batches": len(parts),
    }


def _pooled_household_run(workers: int, *, max_units_per_worker=None):
    with WorkerPool(
        WorkerPoolSettings(workers=workers, max_units_per_worker=max_units_per_worker),
        initializer=units.initialize_household_arrays,
        initargs=_household_arrays(),
        unit_function=units.score_household_batch,
    ) as pool:
        return _join_in_batch_order(list(pool.map(_household_batches())))


def test_one_and_several_workers_give_byte_identical_results() -> None:
    pooled = assert_identical_across_worker_counts(
        _pooled_household_run, worker_counts=(1, 3)
    )
    state = units.initialize_household_arrays(*_household_arrays())
    in_process = _join_in_batch_order(
        [units.score_household_batch(state, batch) for batch in _household_batches()]
    )

    assert pooled["batches"] == 11
    assert canonical_result_bytes(pooled) == canonical_result_bytes(in_process)


def test_replacing_workers_after_every_unit_keeps_results_byte_identical() -> None:
    assert_identical_across_worker_counts(
        lambda workers: _pooled_household_run(workers, max_units_per_worker=1),
        worker_counts=(1, 4),
    )


def test_the_identity_helper_names_the_first_difference() -> None:
    def run(workers: int):
        return {
            "label": "same",
            "totals": np.array([1.0, 0.0 if workers == 1 else -0.0]),
        }

    with pytest.raises(AssertionError, match=r"workers=3 .*\['totals'\]"):
        assert_identical_across_worker_counts(run, worker_counts=(1, 3))


def test_canonical_bytes_tell_apart_what_equality_hides() -> None:
    assert canonical_result_bytes(np.float64(0.0)) != canonical_result_bytes(
        np.float64(-0.0)
    )
    assert canonical_result_bytes(np.array([np.nan])) != canonical_result_bytes(
        -np.array([np.nan])
    )
    assert canonical_result_bytes(
        np.array([1, 2], dtype=np.int64)
    ) != canonical_result_bytes(np.array([1, 2], dtype=np.int32))
    assert canonical_result_bytes(np.zeros((2, 3))) != canonical_result_bytes(
        np.zeros((3, 2))
    )
    assert canonical_result_bytes({"a": 1, "b": 2}) != canonical_result_bytes(
        {"b": 2, "a": 1}
    )
    assert canonical_result_bytes(1.0) != canonical_result_bytes(1)
    assert canonical_result_bytes((1, 2)) != canonical_result_bytes([1, 2])
    with pytest.raises(TypeError, match="object"):
        canonical_result_bytes(object())


def test_canonical_bytes_keep_field_types_array_kinds_and_pandas_metadata() -> None:
    import enum

    import pandas as pd

    little_endian = np.array([(1.0,)], dtype=[("a", "<f8")])
    assert canonical_result_bytes(little_endian) != canonical_result_bytes(
        little_endian.view([("a", ">f8")])
    )
    assert canonical_result_bytes(little_endian) != canonical_result_bytes(
        little_endian.view([("b", "<f8")])
    )
    assert canonical_result_bytes(
        np.ma.array([1.0, 2.0], mask=[False, True])
    ) != canonical_result_bytes(np.ma.array([1.0, 2.0], mask=[True, False]))
    assert canonical_result_bytes(np.ma.array([1.0, 2.0])) != canonical_result_bytes(
        np.array([1.0, 2.0])
    )
    assert canonical_result_bytes(np.True_) != canonical_result_bytes(True)

    class Size(enum.IntEnum):
        ONE = 1

    assert canonical_result_bytes(Size.ONE) != canonical_result_bytes(1)
    assert canonical_result_bytes(b"ab") != canonical_result_bytes(bytearray(b"ab"))
    assert canonical_result_bytes(
        pd.Series(["a"], dtype=pd.CategoricalDtype(["a", "b"]))
    ) != canonical_result_bytes(pd.Series(["a"], dtype=pd.CategoricalDtype(["a", "c"])))
    assert canonical_result_bytes(
        pd.Series([1.0], index=pd.Index([0], name="household"))
    ) != canonical_result_bytes(pd.Series([1.0], index=pd.Index([0], name="person")))


def test_canonical_bytes_are_equal_for_equal_structured_arrays_with_object_fields() -> (
    None
):
    import pickle

    record_type = [("name", object), ("value", "<f8")]
    first = np.array([("household-" + "a" * 20, 1.0)], dtype=record_type)
    second = np.array([("household-" + "a" * 20, 1.0)], dtype=record_type)
    assert canonical_result_bytes(first) == canonical_result_bytes(second)
    assert canonical_result_bytes(first) == canonical_result_bytes(
        pickle.loads(pickle.dumps(first))
    )
    assert canonical_result_bytes(first) != canonical_result_bytes(
        np.array([("household-b", 1.0)], dtype=record_type)
    )


def test_canonical_bytes_keep_what_pandas_reprs_and_numpy_copies_lose() -> None:
    import pandas as pd

    categories = [f"category-{number:03d}" for number in range(150)]
    reordered = categories[:60] + categories[60:90][::-1] + categories[90:]
    assert canonical_result_bytes(
        pd.Series(["category-000"], dtype=pd.CategoricalDtype(categories, ordered=True))
    ) != canonical_result_bytes(
        pd.Series(["category-000"], dtype=pd.CategoricalDtype(reordered, ordered=True))
    )
    int32_levels = pd.MultiIndex.from_arrays([np.array([1, 2], dtype=np.int32)])
    int64_levels = pd.MultiIndex.from_arrays([np.array([1, 2], dtype=np.int64)])
    assert canonical_result_bytes(int32_levels) != canonical_result_bytes(int64_levels)
    # An explicit mask keeps the NaN a value: pandas 3 turns NaN into a
    # missing value on conversion.
    not_a_number = pd.Series(
        pd.arrays.FloatingArray(np.array([np.nan]), np.array([False]))
    )
    missing = pd.Series([None], dtype="Float64")
    assert canonical_result_bytes(not_a_number) != canonical_result_bytes(missing)
    plain, labelled = pd.DataFrame({"a": [1.0]}), pd.DataFrame({"a": [1.0]})
    labelled.attrs["source"] = "fixture"
    assert canonical_result_bytes(plain) != canonical_result_bytes(labelled)
    assert canonical_result_bytes(
        pd.date_range("2024-01-01", periods=3, freq="D")
    ) != canonical_result_bytes(
        pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"])
    )


def test_the_identity_helper_names_nan_keys_frame_cells_and_scalar_arrays() -> None:
    import pandas as pd

    def runs(left, right):
        return lambda workers: left if workers == 1 else right

    with pytest.raises(AssertionError, match=r"at result\[nan\]\.$"):
        assert_identical_across_worker_counts(
            runs({float("nan"): 1.0}, {float("nan"): 2.0}), worker_counts=(1, 2)
        )
    with pytest.raises(AssertionError, match=r"at result\['b'\]\.iloc\[1\]\.$"):
        assert_identical_across_worker_counts(
            runs(
                pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}),
                pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 5.0]}),
            ),
            worker_counts=(1, 2),
        )
    with pytest.raises(AssertionError, match=r"at result\['total'\]\.$"):
        assert_identical_across_worker_counts(
            runs({"total": np.array(1.0)}, {"total": np.array(2.0)}),
            worker_counts=(1, 2),
        )


class _WeightedSeries(pd.Series):
    """Like policyengine-core's MicroSeries: weights kept in ``_metadata``."""

    _metadata = ["weights"]

    @property
    def _constructor(self):
        return _WeightedSeries


class _LabelledArray(np.ndarray):
    """Like policyengine-core's EnumArray: an attribute beside the codes."""

    def __new__(cls, codes, possible_values):
        array = np.asarray(codes).view(cls)
        array.possible_values = possible_values
        return array


def test_canonical_bytes_keep_the_state_subclasses_carry() -> None:
    import enum

    first = _WeightedSeries([1.0, 2.0, 3.0])
    first.weights = np.array([1.0, 1.0, 1.0])
    second = _WeightedSeries([1.0, 2.0, 3.0])
    second.weights = np.array([5.0, 0.0, 9.0])
    assert canonical_result_bytes(first) != canonical_result_bytes(second)

    class FilingStatus(enum.Enum):
        SINGLE = "single"
        JOINT = "joint"

    class Tenure(enum.Enum):
        OWNER = "owner"
        RENTER = "renter"

    assert canonical_result_bytes(
        _LabelledArray([0, 1], FilingStatus)
    ) != canonical_result_bytes(_LabelledArray([0, 1], Tenure))


def test_canonical_bytes_keep_numpy_scalar_and_record_types() -> None:
    record_type = [("a", "<i8")]
    assert canonical_result_bytes(
        np.rec.array([(1,)], dtype=record_type)[0]
    ) != canonical_result_bytes(np.array([(1,)], dtype=record_type)[0])
    if np.longlong is not np.int64:
        assert canonical_result_bytes(np.longlong(1)) != canonical_result_bytes(
            np.int64(1)
        )
        assert canonical_result_bytes(
            np.array([1], dtype=np.longlong)
        ) != canonical_result_bytes(np.array([1], dtype=np.int64))


def test_canonical_bytes_are_equal_for_equal_multiindexes_built_differently() -> None:
    sliced = pd.MultiIndex.from_tuples(
        [(1, "a"), (2, "b"), (3, "c")], names=["unit", "code"]
    )[:2]
    built = pd.MultiIndex.from_tuples([(1, "a"), (2, "b")], names=["unit", "code"])
    assert canonical_result_bytes(sliced) == canonical_result_bytes(built)


def test_canonical_bytes_refuse_pandas_values_they_cannot_encode_with_type_error() -> (
    None
):
    import pyarrow as pa

    timestamps = pd.Series(pd.array([1, 2], dtype=pd.ArrowDtype(pa.timestamp("ns"))))
    with pytest.raises(TypeError, match="canonical_result_bytes"):
        canonical_result_bytes(timestamps)


def test_a_pool_s_report_is_written_out_as_run_metadata() -> None:
    """Tracker task 3.1 · 2: ``pool_report_record``, beside the report it
    writes out, gives each of its fields, and each failed attempt without
    its worker's process ID. Every US pool sends it under ``pool_records``,
    from which the stage cost model's reader takes the workers' peak."""
    pool_report_record = worker_pool_module.pool_report_record
    assert "pool_report_record" in worker_pool_module.__all__
    report = worker_pool_module.WorkerPoolReport(
        worker_starts=3,
        units_completed=5,
        failed_attempts=(
            worker_pool_module.FailedAttempt(
                unit_index=2,
                label="household batch 3/5",
                attempt=1,
                worker_pid=4_321,
                cause="the worker went over its memory cap",
            ),
        ),
        max_live_workers=2,
        peak_worker_memory_bytes=7 * 2**30,
        workers_stopped_over_cap=1,
        holds=1,
        held_seconds=2.5,
        lowest_free_memory_bytes=2**30,
        units_sent_while_held=1,
    )
    assert pool_report_record(report) == {
        "worker_starts": 3,
        "units_completed": 5,
        "failed_attempts": [
            {
                "unit_index": 2,
                "label": "household batch 3/5",
                "attempt": 1,
                "cause": "the worker went over its memory cap",
            }
        ],
        "max_live_workers": 2,
        "peak_worker_memory_bytes": 7 * 2**30,
        "workers_stopped_over_cap": 1,
        "holds": 1,
        "held_seconds": 2.5,
        "lowest_free_memory_bytes": 2**30,
        "units_sent_while_held": 1,
    }
