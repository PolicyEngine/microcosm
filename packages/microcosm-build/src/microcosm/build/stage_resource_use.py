"""Each telemetry stage's memory footprint and CPU time over the build's process tree.

The release and local-area tools record, for every stage of their telemetry
run, how much memory and CPU time the build process and every process
descended from it used. The telemetry adapter
(:class:`microcosm.build.telemetry_emitter.LocalTelemetryEmitter`) sends the
figures as flat details on the event that ends the stage, and on a
``progress`` event for the stage every :data:`REPORT_INTERVAL_SECONDS` while it
runs; the tools write the finished stages' figures to their manifests. The
figures, named the same everywhere:

- ``tree_peak_footprint_bytes``: the largest total, at any one reading, of the
  footprint of the build process and all its descendants;
- ``main_process_peak_footprint_bytes``: the build process's own largest
  footprint;
- ``largest_child_peak_footprint_bytes``: the largest footprint any single
  descendant reached, ``None`` when no descendant was read;
- ``main_and_largest_child_peak_footprint_bytes``: the largest total, at any
  one reading, of the build process's footprint and its largest descendant's
  at that reading (the build process alone at a reading with no descendant
  read); ``None`` when the build process was never read. It is what the build
  process and one worker held at the same moment, never the two peaks above
  added up;
- ``tree_cpu_user_seconds`` and ``tree_cpu_system_seconds``: the tree's CPU
  time at the stage's end (or now, for a report) minus at its start, never
  below 0;
- ``footprint_readings``: how many readings the four peaks come from; the
  peaks are ``None`` when there were none;
- ``wall_seconds``: the stage's elapsed time;
- ``linux_threads_left_out``: always ``True``. It is a statement, not a
  figure: the Linux process list below leaves out the threads that gVisor
  lists as children. It has done so since commit ``ac7dd7c76``, and figures
  recorded before then count each such worker once for each of its threads.
  The statement came later (tracker task 5.2 · 3), so figures without it may
  be such figures.

A process's footprint is the memory it holds whether or not it is in RAM, the
reading the worker pool's memory caps take
(:func:`microcosm.build.worker_pool.process_memory_bytes`): ``phys_footprint``
on macOS, which counts compressed pages, and ``VmRSS + VmSwap`` on Linux. The
tree is read at each stage's start and end and every
:data:`READING_INTERVAL_SECONDS` between them, by a background thread; a spike
shorter than the interval can fall between two readings.

The tree's CPU total is this process's own (``getrusage(RUSAGE_SELF)``, every
thread), plus the children it has waited for, with the descendants they
waited for (``getrusage(RUSAGE_CHILDREN)``), plus the CPU time so far of each
descendant still running: on Linux its ``utime`` and ``stime`` and the
``cutime`` and ``cstime`` of the children it waited for
(``/proc/<pid>/stat``); on macOS its own ``ri_user_time`` and
``ri_system_time`` (``proc_pid_rusage``, in Mach time units). macOS reports no
running process's waited-for children, so the CPU time of a grandchild that
exits while its parent still runs is counted only once that parent exits and
is waited for, in the stage in which that happens. A process waited for
while a total is read, after ``RUSAGE_CHILDREN`` and before its own reading,
is missing from that total: missing from a stage's start total, all its CPU
time counts in that stage; missing from its end total, its time in the stage
counts in the next.

The descendants include the telemetry emitter, which the build starts as its
child, and the processes of every worker pool. The module needs a Unix
system (it reads ``resource``). Footprints and running descendants are read
on macOS and Linux; on another Unix system no footprint is read and the CPU
total is this process's and its waited-for children's only.

On Linux a process's children are the numbers its threads'
``/proc/<pid>/task/<tid>/children`` files list. gVisor, the sandbox that runs
Modal's containers, lists there each child's threads as well as the child.
Read as processes, they added the child's footprint once more for each
thread, since every thread's ``status`` shows the memory of its whole
process, and CPU time that the child's own reading already counts. So a
listed number is kept only when the ``Tgid`` field of its
``/proc/<id>/status``, the process it belongs to, is the number itself: each
process is counted once, and no thread. A listed number is left out too
when its ``status`` can't be read, as once its process has exited, or has
no ``Tgid`` field. A Linux kernel lists only processes there.

The background thread reads the tree whether or not a stage is open, so the
recorder also keeps the run's own peak, ``run_tree_peak_footprint_bytes``,
which covers the work between stages too. A build that keeps a figures file
(:class:`StageResourceFile`) adds each ended stage's entry to it, and may
show the open stage's figures so far in it at each report, so a build that
is stopped, for lack of memory say, still leaves the figures of every stage
it ran.
"""

from __future__ import annotations

import ctypes
import json
import os
import resource
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from microcosm.build.worker_pool import process_memory_bytes

__all__ = [
    "FIGURE_NAMES",
    "MEMORY_MEASURE",
    "READING_INTERVAL_SECONDS",
    "REPORT_INTERVAL_SECONDS",
    "RUNNING_STATUS",
    "StageResourceFile",
    "StageResourceRecorder",
    "TreeFootprints",
    "descendant_pids",
    "linux_descendant_pids",
    "linux_process_cpu_seconds",
    "process_cpu_seconds",
    "read_tree_footprints",
    "stage_resource_use_block",
    "tree_cpu_seconds",
]

#: Seconds between two readings of the tree's footprint: the worker pool's
#: memory-cap interval.
READING_INTERVAL_SECONDS: Final = 0.5
#: Seconds between two ``progress`` events for a stage that is still running.
REPORT_INTERVAL_SECONDS: Final = 60.0
#: The memory each process's figure counts, as the manifests name it.
MEMORY_MEASURE: Final = "footprint"
#: The figures of one stage, in the order they are sent.
FIGURE_NAMES: Final = (
    "tree_peak_footprint_bytes",
    "main_process_peak_footprint_bytes",
    "largest_child_peak_footprint_bytes",
    "main_and_largest_child_peak_footprint_bytes",
    "tree_cpu_user_seconds",
    "tree_cpu_system_seconds",
    "footprint_readings",
    "wall_seconds",
    # A statement, not a figure: always true, since the Linux process list
    # keeps only thread-group leaders (``_linux_children_from_files``, since
    # ``ac7dd7c76``). Added by tracker task 5.2 · 3: figures without it may
    # have been recorded before ``ac7dd7c76``, when threads were counted.
    "linux_threads_left_out",
)
#: The status of an open stage's entry, which a reading listener receives and
#: a figures file shows until the stage ends.
RUNNING_STATUS: Final = "running"
_SECONDS_DIGITS: Final = 3
_PROC: Final = Path("/proc")


# ---------------------------------------------------------------------------
# Reading the process tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TreeFootprints:
    """One reading: the main process's footprint and each descendant's.

    ``main_process_bytes`` is ``None`` when the main process's footprint could
    not be read; ``child_bytes`` holds the footprints that could.
    """

    main_process_bytes: int | None
    child_bytes: tuple[int, ...]

    @property
    def readable(self) -> bool:
        """Whether anything was read."""
        return self.main_process_bytes is not None or bool(self.child_bytes)

    @property
    def tree_bytes(self) -> int:
        """The footprints read, added up."""
        return (self.main_process_bytes or 0) + sum(self.child_bytes)

    @property
    def largest_child_bytes(self) -> int | None:
        """The largest descendant's footprint, ``None`` with none read."""
        return max(self.child_bytes) if self.child_bytes else None

    @property
    def main_and_largest_child_bytes(self) -> int | None:
        """The main process's footprint plus its largest descendant's at this
        reading, the main process's alone with no descendant read; ``None``
        when the main process was not read."""
        if self.main_process_bytes is None:
            return None
        return self.main_process_bytes + (self.largest_child_bytes or 0)


def linux_descendant_pids(pid: int, *, proc_root: Path = _PROC) -> list[int]:
    """Every descendant of ``pid`` on Linux, children before their children.

    Each thread's ``/proc/<pid>/task/<tid>/children`` lists the children it
    started; a thread listed there, as gVisor lists them, is left out. A
    kernel built without those files leaves the parent of every
    process in its ``stat`` instead, so then every process's ``stat`` is read.
    """
    listed_children = _linux_children_from_files(pid, proc_root)
    if listed_children is None:
        parents = _linux_parents(proc_root)
        return _descendants(pid, lambda parent: parents.get(parent, ()))
    own_children: list[int] = listed_children

    def children_of(parent: int) -> Iterable[int]:
        # ``pid``'s own list is read once, above.
        if parent == pid:
            return own_children
        return _linux_children_from_files(parent, proc_root) or ()

    return _descendants(pid, children_of)


def _linux_children_from_files(pid: int, proc_root: Path) -> list[int] | None:
    """``pid``'s children from its threads' ``children`` files.

    Only the listed numbers that are their own thread group: gVisor also
    lists each child's threads there (see the module's description). ``None``
    when ``pid`` runs but none of its threads has the file; an empty list
    when it has exited, or when none of the listed numbers is kept.
    """
    task = proc_root / str(pid) / "task"
    try:
        threads = os.listdir(task)
    except OSError:
        return []
    listed: list[int] = []
    found = False
    for thread in threads:
        try:
            text = (task / thread / "children").read_text(encoding="ascii")
        except OSError:
            continue
        found = True
        listed.extend(int(word) for word in text.split())
    if not found:
        return None
    return [
        number for number in listed if _linux_thread_group(number, proc_root) == number
    ]


def _linux_thread_group(pid: int, proc_root: Path) -> int | None:
    """The ``Tgid`` field of ``/proc/<pid>/status``: the process ``pid`` belongs to.

    A process's own ID, or for a thread its process's. ``None`` when the file
    can't be read, as once the process has exited, or has no such field.
    Each field ends with a newline, and only there: a command name may hold
    other characters that ``str.splitlines`` also ends a line at.
    """
    try:
        text = (proc_root / str(pid) / "status").read_text(
            encoding="ascii", errors="replace", newline=""
        )
    except OSError:
        return None
    for line in text.split("\n"):
        name, _, value = line.partition(":")
        if name == "Tgid":
            try:
                return int(value)
            except ValueError:
                return None
    return None


def _linux_stat_fields(pid: int, proc_root: Path) -> list[str] | None:
    """The fields of ``/proc/<pid>/stat`` after the command name, or ``None``.

    The command name is in parentheses and may itself hold spaces and
    parentheses, so the fields start after the last ``)``: the state, then
    the parent's ID.
    """
    try:
        text = (proc_root / str(pid) / "stat").read_text(
            encoding="ascii", errors="replace"
        )
    except OSError:
        return None
    _, separator, rest = text.rpartition(")")
    return rest.split() if separator else None


def _linux_parents(proc_root: Path) -> dict[int, list[int]]:
    """Every process's children, from the parent each ``stat`` names."""
    children: dict[int, list[int]] = {}
    try:
        names = os.listdir(proc_root)
    except OSError:
        return children
    for name in names:
        if not name.isdigit():
            continue
        fields = _linux_stat_fields(int(name), proc_root)
        if fields is None or len(fields) < 2:
            continue
        children.setdefault(int(fields[1]), []).append(int(name))
    return children


def linux_process_cpu_seconds(
    pid: int,
    *,
    proc_root: Path = _PROC,
    ticks_per_second: int | None = None,
) -> tuple[float, float] | None:
    """A Linux process's user and system CPU seconds, with its waited-for children.

    ``utime + cutime`` and ``stime + cstime`` from ``/proc/<pid>/stat``, in
    clock ticks; ``None`` once the process has gone.
    """
    fields = _linux_stat_fields(pid, proc_root)
    if fields is None or len(fields) < 15:
        return None
    ticks = ticks_per_second or os.sysconf("SC_CLK_TCK")
    utime, stime, cutime, cstime = (int(value) for value in fields[11:15])
    return (utime + cutime) / ticks, (stime + cstime) / ticks


class _RusageInfoV0(ctypes.Structure):
    # struct rusage_info_v0, <sys/resource.h> on macOS.
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    ]


class _TimebaseInfo(ctypes.Structure):
    # struct mach_timebase_info, <mach/mach_time.h>.
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_RUSAGE_INFO_V0: Final = 0
#: The most child IDs one ``proc_listchildpids`` call is given room for.
_MAXIMUM_CHILDREN: Final = 1 << 16


@dataclass(frozen=True)
class _Darwin:
    """``libproc`` and the seconds in one Mach time unit, loaded once."""

    libproc: ctypes.CDLL
    seconds_per_unit: float


_DARWIN: _Darwin | None = None
_DARWIN_LOCK = threading.Lock()


def _darwin() -> _Darwin:
    global _DARWIN
    with _DARWIN_LOCK:
        if _DARWIN is None:
            libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            libproc.proc_listchildpids.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            libproc.proc_listchildpids.restype = ctypes.c_int
            libproc.proc_pid_rusage.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(_RusageInfoV0),
            ]
            libproc.proc_pid_rusage.restype = ctypes.c_int
            system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            timebase = _TimebaseInfo()
            system.mach_timebase_info(ctypes.byref(timebase))
            _DARWIN = _Darwin(libproc, timebase.numer / timebase.denom / 1e9)
        return _DARWIN


def _darwin_child_pids(pid: int) -> list[int]:
    """``pid``'s children on macOS (``proc_listchildpids``, which returns a count)."""
    darwin = _darwin()
    capacity = 256
    while True:
        buffer = (ctypes.c_int * capacity)()
        count = darwin.libproc.proc_listchildpids(pid, buffer, ctypes.sizeof(buffer))
        if count < 0:
            return []
        if count < capacity or capacity >= _MAXIMUM_CHILDREN:
            listed = min(count, capacity)
            return [buffer[index] for index in range(listed) if buffer[index] > 0]
        capacity *= 2


def _darwin_process_cpu_seconds(pid: int) -> tuple[float, float] | None:
    """A macOS process's own user and system CPU seconds (``proc_pid_rusage``)."""
    darwin = _darwin()
    info = _RusageInfoV0()
    if darwin.libproc.proc_pid_rusage(pid, _RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
        return None
    return (
        info.ri_user_time * darwin.seconds_per_unit,
        info.ri_system_time * darwin.seconds_per_unit,
    )


def _descendants(pid: int, children_of: Callable[[int], Iterable[int]]) -> list[int]:
    """``pid``'s descendants, breadth first; each process ID once."""
    found: list[int] = []
    seen = {pid}
    waiting = [pid]
    while waiting:
        parent = waiting.pop(0)
        for child in children_of(parent):
            if child not in seen:
                seen.add(child)
                found.append(child)
                waiting.append(child)
    return found


def descendant_pids(pid: int) -> list[int]:
    """Every process descended from ``pid`` on this machine, on macOS and Linux."""
    if sys.platform == "darwin":
        return _descendants(pid, _darwin_child_pids)
    if sys.platform.startswith("linux"):
        return linux_descendant_pids(pid)
    return []


def process_cpu_seconds(pid: int) -> tuple[float, float] | None:
    """A running process's user and system CPU seconds, ``None`` once it has gone.

    On Linux they include the children it waited for; macOS doesn't report
    those.
    """
    if sys.platform == "darwin":
        return _darwin_process_cpu_seconds(pid)
    if sys.platform.startswith("linux"):
        return linux_process_cpu_seconds(pid)
    return None


def read_tree_footprints(
    pid: int | None = None,
    *,
    descendants_of: Callable[[int], Sequence[int]] = descendant_pids,
    memory_of: Callable[[int], int | None] = process_memory_bytes,
) -> TreeFootprints:
    """The footprint of ``pid`` (this process by default) and its descendants."""
    main = os.getpid() if pid is None else pid
    children = tuple(
        footprint
        for footprint in (memory_of(child) for child in descendants_of(main))
        if footprint is not None
    )
    return TreeFootprints(main_process_bytes=memory_of(main), child_bytes=children)


def tree_cpu_seconds() -> tuple[float, float]:
    """This process tree's user and system CPU seconds so far.

    This process's own, plus the children it waited for with theirs, plus
    each running descendant's (see the module's description).
    """
    own = resource.getrusage(resource.RUSAGE_SELF)
    waited = resource.getrusage(resource.RUSAGE_CHILDREN)
    user = own.ru_utime + waited.ru_utime
    system = own.ru_stime + waited.ru_stime
    for descendant in descendant_pids(os.getpid()):
        running = process_cpu_seconds(descendant)
        if running is not None:
            user += running[0]
            system += running[1]
    return user, system


# ---------------------------------------------------------------------------
# Recording each stage
# ---------------------------------------------------------------------------


@dataclass
class _OpenStage:
    stage_id: str
    serial: int
    started_at: float
    cpu_at_start: tuple[float, float]
    next_report_at: float
    tree_peak: int | None = None
    main_process_peak: int | None = None
    largest_child_peak: int | None = None
    main_and_largest_child_peak: int | None = None
    readings: int = 0

    def add(self, reading: TreeFootprints) -> None:
        if not reading.readable:
            return
        self.readings += 1
        self.tree_peak = _larger(self.tree_peak, reading.tree_bytes)
        self.main_process_peak = _larger(
            self.main_process_peak, reading.main_process_bytes
        )
        self.largest_child_peak = _larger(
            self.largest_child_peak, reading.largest_child_bytes
        )
        self.main_and_largest_child_peak = _larger(
            self.main_and_largest_child_peak, reading.main_and_largest_child_bytes
        )

    def figures(self, cpu: tuple[float, float], now: float) -> dict[str, Any]:
        return {
            "tree_peak_footprint_bytes": self.tree_peak,
            "main_process_peak_footprint_bytes": self.main_process_peak,
            "largest_child_peak_footprint_bytes": self.largest_child_peak,
            "main_and_largest_child_peak_footprint_bytes": (
                self.main_and_largest_child_peak
            ),
            "tree_cpu_user_seconds": _seconds(cpu[0] - self.cpu_at_start[0]),
            "tree_cpu_system_seconds": _seconds(cpu[1] - self.cpu_at_start[1]),
            "footprint_readings": self.readings,
            "wall_seconds": _seconds(now - self.started_at),
            "linux_threads_left_out": True,
        }


def _larger(current: int | None, reading: int | None) -> int | None:
    if reading is None:
        return current
    return reading if current is None else max(current, reading)


def _seconds(value: float) -> float:
    return round(max(0.0, value), _SECONDS_DIGITS)


class StageResourceRecorder:
    """One telemetry run's stages: their peaks, CPU time and elapsed time.

    The telemetry adapter starts and ends each stage as the run's stages
    change; one stage is open at a time. :meth:`start_background_readings`
    starts a thread that reads the tree every ``reading_interval_seconds``
    and, every ``report_interval_seconds`` after a stage started, hands its
    figures so far to ``report`` and, as a ``running`` entry, to each reading
    listener. Each ended stage becomes an entry of :meth:`completed_stages`,
    ``{"run_id", "stage_id", "status"}`` and the figures, and is handed to
    each stage-end listener. The listeners are called one at a time, so a
    stage's running entry never reaches a listener after its ended entry.
    Every reading, with a stage open or not, counts towards
    :attr:`run_tree_peak_footprint_bytes`.

    A stage's serial number tells one opening of a stage from another, so a
    report read for a stage that has since ended is recognised.
    ``read_footprints``, ``read_cpu`` and ``clock`` are the machine's readers
    and ``time.perf_counter`` unless a test gives its own.
    """

    def __init__(
        self,
        *,
        run_id: str,
        read_footprints: Callable[[], TreeFootprints] = read_tree_footprints,
        read_cpu: Callable[[], tuple[float, float]] = tree_cpu_seconds,
        clock: Callable[[], float] = time.perf_counter,
        reading_interval_seconds: float = READING_INTERVAL_SECONDS,
        report_interval_seconds: float = REPORT_INTERVAL_SECONDS,
    ) -> None:
        self.run_id = run_id
        self._read_footprints = read_footprints
        self._read_cpu = read_cpu
        self._clock = clock
        self._reading_interval = reading_interval_seconds
        self._report_interval = report_interval_seconds
        self._lock = threading.Lock()
        self._stage: _OpenStage | None = None
        self._serial = 0
        self._completed: list[dict[str, Any]] = []
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self._reading_listeners: list[Callable[[dict[str, Any]], None]] = []
        #: Held while listeners run, apart from ``_lock``, which a listener's
        #: work never waits for.
        self._listener_lock = threading.Lock()
        self._run_tree_peak: int | None = None
        self._finished = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._report: Callable[[str, int, dict[str, Any]], None] | None = None
        self._warned = False

    # -- the open stage ----------------------------------------------------

    @property
    def current_stage(self) -> str | None:
        """The open stage's ID, or ``None``."""
        with self._lock:
            return None if self._stage is None else self._stage.stage_id

    @property
    def current_serial(self) -> int | None:
        """The open stage's serial number, or ``None``."""
        with self._lock:
            return None if self._stage is None else self._stage.serial

    def is_current(self, serial: int | None) -> bool:
        """Whether the stage with serial number ``serial`` is still open."""
        with self._lock:
            return self._stage is not None and self._stage.serial == serial

    @property
    def run_tree_peak_footprint_bytes(self) -> int | None:
        """The largest tree total at any reading of the run, between stages
        too; ``None`` before any footprint was read."""
        with self._lock:
            return self._run_tree_peak

    def _count_in_run(self, reading: TreeFootprints) -> None:
        """Add ``reading`` to the run's peak; the caller holds ``_lock``."""
        if reading.readable:
            self._run_tree_peak = _larger(self._run_tree_peak, reading.tree_bytes)

    def start_stage(self, stage_id: str) -> None:
        """Open ``stage_id``, reading the tree's footprint and CPU total.

        The caller ends the open stage first. Once recording has finished,
        no stage opens.
        """
        if self._finished:
            return
        cpu = self._read_cpu()
        reading = self._read_footprints()
        now = self._clock()
        with self._lock:
            self._serial += 1
            stage = _OpenStage(
                stage_id=stage_id,
                serial=self._serial,
                started_at=now,
                cpu_at_start=cpu,
                next_report_at=now + self._report_interval,
            )
            stage.add(reading)
            self._count_in_run(reading)
            self._stage = stage

    def end_stage(self, status: str) -> dict[str, Any] | None:
        """End the open stage with ``status``: its figures, or ``None`` with none open.

        The stage's entry is added to :meth:`completed_stages` and handed to
        each stage-end listener.
        """
        with self._lock:
            stage = self._stage
        if stage is None:
            return None
        reading = self._read_footprints()
        cpu = self._read_cpu()
        now = self._clock()
        with self._listener_lock:
            with self._lock:
                if self._stage is not stage:
                    return None
                stage.add(reading)
                self._count_in_run(reading)
                figures = stage.figures(cpu, now)
                entry = {
                    "run_id": self.run_id,
                    "stage_id": stage.stage_id,
                    "status": status,
                    **figures,
                }
                self._completed.append(entry)
                self._stage = None
                listeners = list(self._listeners)
            _call_listeners(listeners, entry)
        return figures

    def figures_so_far(self, serial: int | None) -> dict[str, Any] | None:
        """The figures of the stage with ``serial`` up to now, if still open."""
        cpu = self._read_cpu()
        now = self._clock()
        with self._lock:
            stage = self._stage
            if stage is None or stage.serial != serial:
                return None
            return stage.figures(cpu, now)

    def take_reading(self) -> None:
        """Read the tree's footprint into the run's peak, and into the open
        stage's peaks when the stage open before the read is still open
        after it: the tree is read outside the lock, so a reading taken
        while one stage ends and the next starts counts in neither."""
        with self._lock:
            stage = self._stage
        reading = self._read_footprints()
        with self._lock:
            self._count_in_run(reading)
            if stage is not None and self._stage is stage:
                stage.add(reading)

    def due_report(self) -> tuple[str, int] | None:
        """The open stage's ID and serial number when a report is due.

        A report is due every ``report_interval_seconds`` after the stage
        started; asking takes the report, so the next is due an interval
        later.
        """
        now = self._clock()
        with self._lock:
            stage = self._stage
            if stage is None or now < stage.next_report_at:
                return None
            while stage.next_report_at <= now:
                stage.next_report_at += self._report_interval
            return stage.stage_id, stage.serial

    # -- finished stages ---------------------------------------------------

    def completed_stages(self) -> list[dict[str, Any]]:
        """Each ended stage's entry, in the order the stages ended."""
        with self._lock:
            return [dict(entry) for entry in self._completed]

    def add_stage_end_listener(
        self, listener: Callable[[dict[str, Any]], None]
    ) -> None:
        """Hand ``listener`` each stage's entry as the stage ends."""
        with self._lock:
            self._listeners.append(listener)

    def add_reading_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        """Hand ``listener`` the open stage's entry so far at each report.

        The entry's status is :data:`RUNNING_STATUS`. The background thread
        calls it every ``report_interval_seconds`` after the stage started,
        never once the stage has ended.
        """
        with self._lock:
            self._reading_listeners.append(listener)

    def finish(self) -> None:
        """Open no stage from now on: the run has ended."""
        self._finished = True

    # -- the background thread --------------------------------------------

    @property
    def reading_thread_alive(self) -> bool:
        """Whether the background thread runs."""
        return self._thread is not None and self._thread.is_alive()

    def start_background_readings(
        self, *, report: Callable[[str, int, dict[str, Any]], None] | None = None
    ) -> None:
        """Start the thread that reads the tree and hands ``report`` each report.

        ``report`` receives the stage's ID, its serial number and its figures
        so far. An exception from a reading or from ``report`` is printed once
        and the thread goes on.
        """
        if self._thread is not None:
            return
        self._report = report
        self._thread = threading.Thread(
            target=self._run, name="stage-resource-use", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Finish recording and stop the background thread."""
        self.finish()
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.wait(self._reading_interval):
            try:
                self.read_and_report()
            except Exception as error:  # a reading must never stop the build
                if not self._warned:
                    self._warned = True
                    print(
                        "warning: a stage's memory and CPU reading failed "
                        f"({type(error).__name__}: {error}); the build goes on.",
                        file=sys.stderr,
                    )

    def read_and_report(self) -> None:
        """Take one reading and, when a report is due, hand the open stage's
        figures so far to ``report`` and to each reading listener: what the
        background thread does at each interval."""
        self.take_reading()
        due = self.due_report()
        if due is None:
            return
        stage_id, serial = due
        figures = self.figures_so_far(serial)
        if figures is None:
            return
        if self._report is not None:
            self._report(stage_id, serial, figures)
        with self._listener_lock:
            with self._lock:
                listeners = list(self._reading_listeners)
            if not listeners or not self.is_current(serial):
                return
            entry = {
                "run_id": self.run_id,
                "stage_id": stage_id,
                "status": RUNNING_STATUS,
                **figures,
            }
            _call_listeners(listeners, entry)


def _call_listeners(
    listeners: Sequence[Callable[[dict[str, Any]], None]], entry: Mapping[str, Any]
) -> None:
    """Hand each listener a copy of ``entry``; a failure warns and goes on."""
    for listener in listeners:
        try:
            listener(dict(entry))
        except Exception as error:  # bookkeeping must never stop the build
            print(
                f"warning: the entry of stage {entry['stage_id']!r} could not be "
                f"kept ({type(error).__name__}: {error}); the build goes on.",
                file=sys.stderr,
            )


def stage_resource_use_block(entries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The manifests' ``stage_resource_use`` block for ``entries``."""
    return {
        "memory_measure": MEMORY_MEASURE,
        "reading_interval_seconds": READING_INTERVAL_SECONDS,
        "stages": [dict(entry) for entry in entries],
    }


# ---------------------------------------------------------------------------
# The per-stage figures file
# ---------------------------------------------------------------------------


class StageResourceFile:
    """A JSON file of the ended stages' entries, kept as each stage ends.

    The file is a list of entries in the order the stages ended, written
    whole through a temporary file and a rename, as ``json.dumps(entries,
    indent=1)``. A build's stage-end listener adds the ended stage
    (:meth:`add`), or writes every stage that has ended (:meth:`replace`). A
    build may register :meth:`show_running` as a reading listener: the file
    then also shows the open stage's figures so far, as a last entry whose
    status is :data:`RUNNING_STATUS`, which :meth:`entries` and the next write
    leave out. A build whose stages can run in separate invocations drops a
    stage's entries before it runs the stage again (:meth:`drop_stages`).

    One object per file: a lock keeps its writes in order between the
    build's thread and the recorder's.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def entries(self) -> list[dict[str, Any]]:
        """The ended stages' entries, or none, with a warning, for a file
        that cannot be read as a list of entries; none for a missing file."""
        with self._lock:
            return self._ended()

    def add(self, entry: Mapping[str, Any]) -> None:
        """Add an ended stage's entry after the others."""
        with self._lock:
            self._write([*self._ended(), dict(entry)])

    def replace(self, entries: Iterable[Mapping[str, Any]]) -> None:
        """Hold ``entries`` as the ended stages', in place of all it held."""
        with self._lock:
            self._write([dict(entry) for entry in entries])

    def show_running(self, entry: Mapping[str, Any]) -> None:
        """Show the open stage's figures so far after the ended stages'."""
        with self._lock:
            self._write([*self._ended(), {**entry, "status": RUNNING_STATUS}])

    def drop_stages(self, stage_ids: Iterable[str]) -> bool:
        """Remove the named stages' entries; whether any was removed.

        The file is written only when an entry goes.
        """
        dropped = set(stage_ids)
        with self._lock:
            ended = self._ended()
            kept = [entry for entry in ended if entry.get("stage_id") not in dropped]
            if kept == ended:
                return False
            self._write(kept)
            return True

    def _ended(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            entries = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            entries = error
        if not isinstance(entries, list) or not all(
            isinstance(entry, dict) for entry in entries
        ):
            print(
                f"warning: {self.path} holds no list of stage entries "
                f"({type(entries).__name__}: {entries}); the stages ended before "
                "this run are not recorded.",
                file=sys.stderr,
            )
            return []
        return [entry for entry in entries if entry.get("status") != RUNNING_STATUS]

    def _write(self, entries: Sequence[Mapping[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        try:
            temporary.write_text(json.dumps(list(entries), indent=1), encoding="utf-8")
            temporary.replace(self.path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
