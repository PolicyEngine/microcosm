"""Record a resource time series for one supervise.py stage (route A).

    python sample_series.py <supervise-dir> <series.csv> <supervisor-pid> [interval-seconds]

supervise.py keeps only the latest HEARTBEAT.json (peak memory, overwritten
every 15 s), so it cannot answer "what did memory do over the run". This
sampler appends one row per interval with the stage's current process tree's
resident memory and memory footprint (the child named in PID.json plus its
descendants, summed as supervise.py sums them against the memory budget),
available RAM (as microcosm.build.host_resources reads it: the machine's,
bounded by a cgroup limit), swap in use and free disk. It stops when
RESULT.json appears or the supervisor process is gone. It records no row
values of any dataset. A series an earlier sampler wrote with other columns is
moved aside, kept whole, before the first row.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil

# Free memory and each process's footprint are read the build's way
# (microcosm.build.host_resources and worker_pool), loaded from their files
# rather than through the microcosm.build package, which would load numpy and
# pandas into a process that runs beside every stage
# (tools/load_host_resources.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_host_resources import load_build_module  # noqa: E402

del sys.path[0]
host_resources = load_build_module("host_resources")
worker_pool = load_build_module("worker_pool")

FIELDS = (
    "utc",
    "stage_dir",
    "child_pid",
    "tree_rss_bytes",
    "tree_footprint_bytes",
    "tree_cpu_seconds",
    "available_ram_bytes",
    "swap_used_bytes",
    "free_disk_bytes",
)


def _tree(pid: int) -> tuple[int, int, float]:
    """The tree's memory footprint and resident memory, in bytes, and its CPU
    seconds, in the order of supervise.py's ``_tree_memory``; a process whose
    footprint cannot be read counts its resident memory, as supervise.py
    counts it."""
    try:
        root = psutil.Process(pid)
        members = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0, 0, 0.0
    rss = 0
    footprint = 0
    cpu = 0.0
    for member in members:
        try:
            member_rss = member.memory_info().rss
            times = member.cpu_times()
        except psutil.Error:
            continue
        member_footprint = worker_pool.process_memory_bytes(member.pid)
        footprint += member_rss if member_footprint is None else member_footprint
        rss += member_rss
        cpu += times.user + times.system
    return footprint, rss, cpu


def _move_aside_other_columns(series: Path) -> None:
    """Move aside a series whose header is not :data:`FIELDS`, so rows are
    never appended under other columns."""
    try:
        with series.open(newline="") as stream:
            header = next(csv.reader(stream), None)
    except FileNotFoundError:
        return
    if header is not None and tuple(header) != FIELDS:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        series.rename(series.with_name(f"{series.name}.{stamp}.other-columns"))


def main() -> int:
    stage_dir = Path(sys.argv[1])
    series = Path(sys.argv[2])
    supervisor_pid = int(sys.argv[3])
    interval = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
    _move_aside_other_columns(series)
    new_file = not series.exists() or series.stat().st_size == 0
    with series.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if new_file:
            writer.writerow(FIELDS)
        while True:
            if (stage_dir / "RESULT.json").exists():
                return 0
            if not psutil.pid_exists(supervisor_pid):
                return 0
            child_pid = 0
            try:
                child_pid = int(json.loads((stage_dir / "PID.json").read_text())["pid"])
            except (OSError, ValueError, KeyError):
                pass
            footprint, rss, cpu = _tree(child_pid) if child_pid else (0, 0, 0.0)
            try:
                free = shutil.disk_usage(stage_dir).free
            except OSError:
                free = -1
            writer.writerow(
                (
                    datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    stage_dir.name,
                    child_pid,
                    rss,
                    footprint,
                    round(cpu, 1),
                    host_resources.available_memory_bytes(),
                    psutil.swap_memory().used,
                    free,
                )
            )
            stream.flush()
            time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())
