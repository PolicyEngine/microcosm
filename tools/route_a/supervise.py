"""Bounded supervisor for local hours-rebuild runs. Metadata-only progress.

    python supervise.py <new-output-dir> <config.json>

The config names ``argv``, ``cwd``, ``env`` and ``limits`` (wall_seconds,
cpu_seconds, output_bytes, log_bytes, disk_floor_bytes,
disk_floor_persist_seconds, disk_admission_bytes,
available_ram_admission_bytes). The output directory must not exist. The child
runs in its own process group; on a breached limit the supervisor kills
exactly that group. It writes ADMISSION.json, COMMAND.json, a HEARTBEAT.json
every 15 seconds and RESULT.json; it never prints or records row values, and
the child's log is capped, not parsed.

Its memory limit is the build's memory budget (tracker task 2.6 · 4): what
``microcosm.build.host_resources.resource_budget`` reads from
``MICROCOSM_MEMORY_BUDGET`` in the child's environment when the stage starts,
75% of memory by default. The supervisor stops the stage when its processes'
memory footprints, summed, pass it: each process's footprint as the worker
pool's own caps read it (``microcosm.build.worker_pool.process_memory_bytes``:
on macOS the physical footprint, which counts compressed pages; on Linux
resident memory plus swap), or its resident memory where that cannot be read.
Resident memory alone falls when the system compresses or swaps pages out, so
it would let a stage pass the budget. The heartbeat and the result record the
peak footprint and, beside it, the peak resident memory. Both modules are the
ones in the checkout that holds this file, the driver's, which can be at
another commit than the build worktree whose stages it runs.

A budget that cannot be computed stops the stage before it starts (refusal
``RESOURCE_BUDGET_ERROR``), and so does a config that still sets the resident
memory limit ``rss_bytes`` the supervisor read before (``RSS_LIMIT_NOT_READ``),
rather than run it under the budget without a word.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

# Free memory, the memory budget and each process's footprint are read the
# build's way (microcosm.build.host_resources and worker_pool), loaded from
# their files rather than through the microcosm.build package, which would
# load numpy and pandas into a process that runs beside every stage
# (tools/load_host_resources.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_host_resources import load_build_module  # noqa: E402

del sys.path[0]
host_resources = load_build_module("host_resources")
worker_pool = load_build_module("worker_pool")

# The driver can run from a different checkout. Let the stage's interpreter
# and working directory select its imports unless the stage config overrides them.
_INHERITED_ENVIRONMENT = (
    "PYTHONPATH",  # Extra import paths can shadow the worktree's packages.
    "PYTHONHOME",  # Overrides the interpreter's installation prefixes.
    "PYTHONPLATLIBDIR",  # Selects the platform library directory.
    "PYTHONUSERBASE",  # Relocates the user site directory.
    "PYTHONSAFEPATH",  # Changes whether Python searches the script directory.
    "PYTHONSTARTUP",  # Carries a startup script into interactive Python.
    "PYTHONEXECUTABLE",  # Overrides the executable name on macOS.
    "VIRTUAL_ENV",  # Points tools at the driver's active environment.
    "UV_PROJECT",  # Selects a different project for nested uv commands.
    "UV_PROJECT_ENVIRONMENT",  # Redirects uv to a different environment.
    "UV_PYTHON",  # Selects another interpreter for uv.
)

#: The refusal for a stage whose processes pass the memory budget.
MEMORY_BUDGET = "MEMORY_BUDGET"
#: The refusal for a budget that cannot be computed: a setting it reads
#: (``MICROCOSM_MEMORY_BUDGET``, ``MICROCOSM_MAX_CORES``,
#: ``MICROCOSM_MODAL_RESOURCES``) that is not one, or the machine's figures
#: that cannot be read.
RESOURCE_BUDGET_ERROR = "RESOURCE_BUDGET_ERROR"
#: The refusal for a config that still sets the resident memory limit
#: (``rss_bytes``) the supervisor read before the memory budget.
RSS_LIMIT_NOT_READ = "RSS_LIMIT_NOT_READ"


def _tree_size(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            pass
    return total


def _tree_memory(members: list[psutil.Process]) -> tuple[int, int, float]:
    """The processes' summed memory footprint and resident memory, in bytes,
    and their CPU seconds; a process that has gone counts nothing."""
    footprint = 0
    resident = 0
    cpu = 0.0
    for member in members:
        try:
            member_resident = member.memory_info().rss
            times = member.cpu_times()
        except psutil.Error:
            continue
        member_footprint = worker_pool.process_memory_bytes(member.pid)
        footprint += member_resident if member_footprint is None else member_footprint
        resident += member_resident
        cpu += times.user + times.system
    return footprint, resident, cpu


def _refuse(out: Path, refusal: str, error: str) -> int:
    """Record a stage refused before it starts, and the supervisor's exit
    status for it."""
    (out / "RESULT.json").write_text(
        json.dumps(
            {
                "status": "FAIL",
                "returncode": None,
                "refusal": refusal,
                "error": error,
                "release_acceptance": False,
            },
            indent=1,
        )
        + "\n"
    )
    return 1


def main() -> int:
    out = Path(sys.argv[1])
    config = json.loads(Path(sys.argv[2]).read_text())
    limits = config["limits"]
    out.mkdir(parents=True, exist_ok=False)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _INHERITED_ENVIRONMENT
    }
    env.update(config.get("env", {}))
    # Even a stage override would conflict with uv's --locked option.
    env.pop("UV_FROZEN", None)

    if "rss_bytes" in limits:
        return _refuse(
            out,
            RSS_LIMIT_NOT_READ,
            "limits.rss_bytes is no longer read: the supervisor stops a stage "
            "when its processes' memory footprint passes the memory budget, "
            "MICROCOSM_MEMORY_BUDGET in the stage's environment (75% of "
            "memory by default). Remove rss_bytes from the config, and set "
            "MICROCOSM_MEMORY_BUDGET in its env for another limit.",
        )
    try:
        budget = host_resources.resource_budget(env)
    except host_resources.HostResourcesError as error:
        return _refuse(out, RESOURCE_BUDGET_ERROR, str(error))
    budget_bytes = budget.memory_budget_bytes

    available = host_resources.available_memory_bytes()
    free = shutil.disk_usage(out).free
    admitted = (
        available >= limits["available_ram_admission_bytes"]
        and free >= limits["disk_admission_bytes"]
    )
    (out / "ADMISSION.json").write_text(
        json.dumps(
            {
                "admitted": admitted,
                "observed_available_ram_bytes": available,
                "observed_free_disk_bytes": free,
                "limits": limits,
                "memory_budget": budget.record(),
                "authorization": config.get("authorization"),
                "automatic_retry": False,
            },
            indent=1,
        )
        + "\n"
    )
    if not admitted:
        (out / "RESULT.json").write_text(
            json.dumps({"status": "REFUSED_ADMISSION"}, indent=1) + "\n"
        )
        return 3

    (out / "COMMAND.json").write_text(
        json.dumps(
            {
                "argv": config["argv"],
                "cwd": config["cwd"],
                "env": config.get("env", {}),
                "source_identity": config.get("source_identity"),
                "started_at_unix": time.time(),
            },
            indent=1,
        )
        + "\n"
    )
    start = time.monotonic()
    peak_footprint = 0
    peak_rss = 0
    cpu = 0.0
    reason = None
    last_beat = 0.0
    # A disk-floor breach must persist before it kills the child: local
    # snapshot churn on this Mac can swing free space by tens of GB within
    # seconds, and the staging child writes nothing until its export.
    floor_breach_seconds = float(limits.get("disk_floor_persist_seconds", 0))
    floor_breached_since = None
    with (out / "run.log").open("wb") as log:
        child = subprocess.Popen(
            config["argv"],
            cwd=config["cwd"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        (out / "PID.json").write_text(json.dumps({"pid": child.pid}) + "\n")
        try:
            while child.poll() is None:
                try:
                    root = psutil.Process(child.pid)
                    footprint, rss, cpu_now = _tree_memory(
                        [root, *root.children(recursive=True)]
                    )
                    peak_footprint = max(peak_footprint, footprint)
                    peak_rss = max(peak_rss, rss)
                    cpu = max(cpu, cpu_now)
                except psutil.Error:
                    pass
                wall = time.monotonic() - start
                output_bytes = _tree_size(out)
                log_bytes = os.fstat(log.fileno()).st_size
                free_now = shutil.disk_usage(out).free
                if wall > limits["wall_seconds"]:
                    reason = "WALL"
                elif cpu > limits["cpu_seconds"]:
                    reason = "CPU"
                elif peak_footprint > budget_bytes:
                    reason = MEMORY_BUDGET
                elif output_bytes > limits["output_bytes"]:
                    reason = "OUTPUT"
                elif log_bytes > limits["log_bytes"]:
                    reason = "LOG"
                elif free_now < limits["disk_floor_bytes"]:
                    if floor_breached_since is None:
                        floor_breached_since = wall
                    if wall - floor_breached_since >= floor_breach_seconds:
                        reason = "DISK_FLOOR"
                else:
                    floor_breached_since = None
                if reason:
                    break
                if wall - last_beat >= 15:
                    last_beat = wall
                    (out / "HEARTBEAT.json").write_text(
                        json.dumps(
                            {
                                "pid": child.pid,
                                "wall_seconds": wall,
                                "cpu_seconds": cpu,
                                "peak_footprint_bytes": peak_footprint,
                                "peak_rss_bytes": peak_rss,
                                "memory_budget_bytes": budget_bytes,
                                "output_bytes": output_bytes,
                                "log_bytes": log_bytes,
                                "free_disk_bytes": free_now,
                            }
                        )
                        + "\n"
                    )
                time.sleep(1.0)
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            returncode = child.wait()
    (out / "RESULT.json").write_text(
        json.dumps(
            {
                "status": "COMPLETED" if reason is None and returncode == 0 else "FAIL",
                "returncode": returncode,
                "refusal": reason,
                "wall_seconds": time.monotonic() - start,
                "cpu_seconds": cpu,
                "peak_footprint_bytes": peak_footprint,
                "peak_rss_bytes": peak_rss,
                "memory_budget_bytes": budget_bytes,
                "output_bytes": _tree_size(out),
                "release_acceptance": False,
            },
            indent=1,
        )
        + "\n"
    )
    return 0 if reason is None and returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
