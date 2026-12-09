"""How much memory and how many CPU cores a build may use, read one way.

The build reads the machine's memory and CPU count through this module
(tracker task 1.8 · 1), so the thread variables, the post-export, target
compilation, input-run and local-area materialize worker pools, telemetry's
description of the host and the Route A supervisor agree. Three
readings stay outside it: the QRF's own worker sizing (``joblib.cpu_count()``
in ``microcosm.fit``, which cannot import this package; ``--max-cores``
reaches it through ``LOKY_MAX_CPU_COUNT``), the Modal runner's record of what
its container shows, and the worker identity's reproduction of older records.

- :func:`machine_memory_bytes` and :func:`machine_cpu_count`: the machine's
  physical memory (``SC_PHYS_PAGES`` pages of ``SC_PAGE_SIZE`` bytes, the same
  as ``hw.memsize`` on macOS) and ``os.cpu_count()``, as the operating system
  reports them.
- :func:`total_memory_bytes`: the memory a build may plan with. Inside a Modal
  stage container it is the memory the container requested
  (``memory_mib`` in ``MICROCOSM_MODAL_RESOURCES``): Modal sets no memory limit
  for the repository's resource classes, and its gVisor sandbox reports the
  host's memory unless the sandbox has a smaller cgroup limit. Elsewhere it is
  the physical memory, limited by a Linux cgroup memory limit (v2
  ``memory.max``, v1 ``memory.limit_in_bytes``).
- :func:`memory_ceiling`: the most memory this process may use, with the
  figure's source: :func:`total_memory_bytes`' reading, but with the lowest
  cgroup limit on the process's own cgroup and every cgroup above it
  (:func:`lowest_cgroup_memory_limit_bytes`). :func:`check_memory_floor`
  holds it to a floor a build declares, and its sentence names the source.
- :func:`usable_cores`: the cores a build may plan with. Inside a Modal stage
  container it is the resource class's CPU limit, or its CPU request when the
  class sets no limit, rounded up. Elsewhere it is ``os.process_cpu_count()``
  (which follows the CPU affinity mask, so ``taskset``, container CPU sets and
  ``PYTHON_CPU_COUNT``), limited by a cgroup CPU quota rounded up (v2
  ``cpu.max``, v1 ``cpu.cfs_quota_us`` over ``cpu.cfs_period_us``). These are
  ``joblib.cpu_count()``'s rules without ``LOKY_MAX_CPU_COUNT``, which the
  build fills from its thread count.
- :func:`available_memory_bytes`: memory free for new work now: psutil's
  available memory, limited by the room left inside a cgroup memory limit (the
  limit less the cgroup's memory in use, not counting inactive file pages), or
  inside a Modal container's requested memory.

The cgroup files are read from ``/sys/fs/cgroup`` on Linux only: the
container's own cgroup where the container has a cgroup namespace, as Docker
and Kubernetes give it. A file that is absent or cannot be read as a figure
sets no limit.

On top of these readings, :func:`resource_budget` applies the operator's two
settings, ``--memory-budget`` (``MICROCOSM_MEMORY_BUDGET``) and ``--max-cores``
(``MICROCOSM_MAX_CORES``). A build command copies each option into its
environment variable before numpy loads (:func:`apply_resource_options`), so
its child processes and pool workers inherit the values.

This module imports only the standard library, and psutil only inside
:func:`available_memory_bytes`. Commands that run before numpy loads, and the
Route A supervisor, load it from its file (``tools/load_host_resources.py``)
rather than importing ``microcosm.build``, which loads numpy and pandas.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, TextIO

__all__ = [
    "DEFAULT_MEMORY_BUDGET",
    "MAX_CORES_OPTION",
    "MAX_CORES_VARIABLE",
    "MEMORY_BUDGET_OPTION",
    "MEMORY_BUDGET_VARIABLE",
    "MEMORY_SOURCE_TEXT",
    "MODAL_RESOURCES_ENV",
    "HostResourcesError",
    "MemoryBudget",
    "MemoryFloorCheck",
    "ResourceBudget",
    "add_resource_arguments",
    "apply_resource_options",
    "available_memory_bytes",
    "cgroup_cpu_quota",
    "cgroup_memory_in_use_bytes",
    "cgroup_memory_limit_bytes",
    "check_memory_floor",
    "check_resource_arguments",
    "lowest_cgroup_memory_limit_bytes",
    "machine_cpu_count",
    "machine_memory_bytes",
    "max_cores_setting",
    "memory_budget_setting",
    "memory_ceiling",
    "modal_resources",
    "parse_max_cores",
    "parse_memory_budget",
    "report_resource_budget",
    "resource_budget",
    "total_memory_bytes",
    "usable_cores",
]

GIB: Final = 2**30
MIB: Final = 2**20

#: The Modal stage runner (``tools/modal_us_stage_plan.py``, which imports
#: nothing from the workspace and so writes the name itself) sets this in a
#: stage tool's environment to the resource class the stage's container
#: requested, as JSON: ``class``, ``cpu`` and ``cpu_limit`` in cores (the
#: limit null when the class sets none) and ``memory_mib``.
MODAL_RESOURCES_ENV: Final = "MICROCOSM_MODAL_RESOURCES"
_MODAL_RESOURCE_KEYS: Final = frozenset({"class", "cpu", "cpu_limit", "memory_mib"})
_MODAL_RESOURCE_CLASS_MAX_CHARS: Final = 64

#: The share of total memory, or the amount, a build may plan to use.
MEMORY_BUDGET_VARIABLE: Final = "MICROCOSM_MEMORY_BUDGET"
MEMORY_BUDGET_OPTION: Final = "--memory-budget"
#: Decision 1.1 · 2: a build plans with 75% of memory unless told otherwise.
DEFAULT_MEMORY_BUDGET: Final = "0.75"
#: The most cores a build may use: the highest thread count of any library,
#: and the most cores the pooled-stage planner and the target compilation,
#: input-run and local-area materialize pools' formulas plan workers for.
MAX_CORES_VARIABLE: Final = "MICROCOSM_MAX_CORES"
MAX_CORES_OPTION: Final = "--max-cores"

_DEFAULT_CGROUP_ROOT: Final = Path("/sys/fs/cgroup")
#: The file that names this process's own cgroup in each hierarchy.
_PROCESS_CGROUP_FILE: Final = Path("/proc/self/cgroup")
#: A cgroup v1 memory limit at or above this many bytes is its "no limit", a
#: value near 2**63.
_CGROUP_V1_NO_LIMIT_BYTES: Final = 2**60
_FRACTION_PATTERN: Final = re.compile(r"[01](?:\.[0-9]*)?|\.[0-9]+")
_DECIMAL_PATTERN: Final = re.compile(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+")


class HostResourcesError(ValueError):
    """A resource setting that is not one, a budget the machine cannot give,
    or a machine whose memory cannot be read."""


# --------------------------------------------------------------------------- #
# The machine as the operating system reports it                               #
# --------------------------------------------------------------------------- #


def machine_cpu_count() -> int | None:
    """The machine's logical CPUs, ``os.cpu_count()``; ``None`` when unknown."""
    return os.cpu_count()


def machine_memory_bytes() -> int | None:
    """The machine's physical memory in bytes: ``SC_PHYS_PAGES`` pages of
    ``SC_PAGE_SIZE`` bytes (``hw.memsize`` on macOS). ``None`` on a system
    without ``sysconf`` or either name, and for sysconf's indeterminate -1."""
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        pages = int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None
    if page_size <= 0 or pages <= 0:
        return None
    return page_size * pages


# --------------------------------------------------------------------------- #
# Linux cgroup limits                                                          #
# --------------------------------------------------------------------------- #


def _cgroup_root(cgroup_root: Path | None) -> Path | None:
    if cgroup_root is not None:
        return Path(cgroup_root)
    if sys.platform.startswith("linux"):
        return _DEFAULT_CGROUP_ROOT
    return None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None


def _read_whole_number(path: Path) -> int | None:
    text = _read(path)
    if text is None or not (text.isascii() and text.isdigit()):
        return None
    return int(text)


def _cpu_quota(root: Path) -> float | None:
    text = _read(root / "cpu.max")
    if text is not None:
        fields = text.split()
        if len(fields) == 2 and fields[0] != "max":
            try:
                quota, period = int(fields[0]), int(fields[1])
            except ValueError:
                return None
            if quota > 0 and period > 0:
                return quota / period
        return None
    quota_text = _read(root / "cpu" / "cpu.cfs_quota_us")
    period_text = _read(root / "cpu" / "cpu.cfs_period_us")
    if quota_text is None or period_text is None:
        return None
    try:
        quota, period = int(quota_text), int(period_text)
    except ValueError:
        return None
    if quota > 0 and period > 0:
        return quota / period
    return None


def cgroup_cpu_quota(cgroup_root: Path | None = None) -> float | None:
    """The cgroup CPU quota in CPUs (cgroup v2 ``cpu.max``, else v1
    ``cpu.cfs_quota_us`` over ``cpu.cfs_period_us``); ``None`` for no quota,
    off Linux, or a file that cannot be read as one. ``cgroup_root`` replaces
    ``/sys/fs/cgroup``, for tests."""
    root = _cgroup_root(cgroup_root)
    return None if root is None else _cpu_quota(root)


def cgroup_memory_limit_bytes(cgroup_root: Path | None = None) -> int | None:
    """The cgroup memory limit in bytes: cgroup v2's ``memory.max``, else v1's
    ``memory.limit_in_bytes``, the first that reads as a number. ``max`` (v2)
    and a value near 2**63 (v1) mean no limit; so does a system off Linux.
    ``cgroup_root`` replaces ``/sys/fs/cgroup``, for tests."""
    root = _cgroup_root(cgroup_root)
    if root is None:
        return None
    for relative in ("memory.max", "memory/memory.limit_in_bytes"):
        text = _read(root / relative)
        if text is None:
            continue
        if text == "max":
            return None
        if not (text.isascii() and text.isdigit()):
            continue
        limit = int(text)
        if limit <= 0 or limit >= _CGROUP_V1_NO_LIMIT_BYTES:
            return None
        return limit
    return None


def _memory_limit_at(path: Path) -> int | None:
    """One cgroup memory limit file's limit in bytes; ``None`` for no limit
    (``max``, or a value near 2**63) and for a file that is absent or is not
    a number."""
    text = _read(path)
    if text is None or not (text.isascii() and text.isdigit()):
        return None
    limit = int(text)
    if limit <= 0 or limit >= _CGROUP_V1_NO_LIMIT_BYTES:
        return None
    return limit


def lowest_cgroup_memory_limit_bytes(
    cgroup_root: Path | None = None, *, process_cgroup: str | None = None
) -> int | None:
    """The lowest memory limit on this process's own cgroup and on each cgroup
    above it, in bytes; ``None`` for no limit, and off Linux.

    :func:`cgroup_memory_limit_bytes` reads the limit at the root of the
    cgroup tree the process sees. A process can sit in a cgroup below that
    root (a systemd slice or scope, a nested container without a cgroup
    namespace of its own), and a limit on that cgroup, or on any cgroup
    between it and the root, binds the process too. This reads the process's
    membership (``/proc/self/cgroup``: the ``0::/path`` line of cgroup v2,
    and a v1 line whose controllers include ``memory``), walks from that
    cgroup up to the root, and returns the lowest limit it meets, the root's
    among them. A path with a ``..`` component is not followed.

    ``cgroup_root`` replaces ``/sys/fs/cgroup`` and ``process_cgroup`` the
    text of ``/proc/self/cgroup``, for tests; with a ``cgroup_root`` and no
    ``process_cgroup`` only the root is read.
    """
    root = _cgroup_root(cgroup_root)
    if root is None:
        return None
    if process_cgroup is None and cgroup_root is None:
        process_cgroup = _read(_PROCESS_CGROUP_FILE)
    limits = []
    top = cgroup_memory_limit_bytes(root)
    if top is not None:
        limits.append(top)
    for line in (process_cgroup or "").splitlines():
        fields = line.strip().split(":", 2)
        if len(fields) != 3:
            continue
        controllers, path = fields[1], fields[2]
        if controllers == "":
            base, name = root, "memory.max"
        elif "memory" in controllers.split(","):
            base, name = root / "memory", "memory.limit_in_bytes"
        else:
            continue
        parts = [part for part in path.split("/") if part]
        if any(part in (".", "..") for part in parts):
            continue
        for depth in range(len(parts), 0, -1):
            limit = _memory_limit_at(base.joinpath(*parts[:depth]) / name)
            if limit is not None:
                limits.append(limit)
    return min(limits) if limits else None


def _inactive_file_bytes(stat_path: Path, name: str) -> int:
    text = _read(stat_path)
    if text is None:
        return 0
    for row in text.splitlines():
        fields = row.split()
        if len(fields) == 2 and fields[0] == name and fields[1].isdigit():
            return int(fields[1])
    return 0


def cgroup_memory_in_use_bytes(cgroup_root: Path | None = None) -> int | None:
    """The cgroup's memory in use, less its inactive file pages, which the
    kernel reclaims before it refuses memory: v2 ``memory.current`` less
    ``inactive_file`` in ``memory.stat``, else v1 ``memory.usage_in_bytes``
    less ``total_inactive_file``. ``None`` off Linux or where neither reads.
    ``cgroup_root`` replaces ``/sys/fs/cgroup``, for tests."""
    root = _cgroup_root(cgroup_root)
    if root is None:
        return None
    current = _read_whole_number(root / "memory.current")
    if current is not None:
        return max(
            0, current - _inactive_file_bytes(root / "memory.stat", "inactive_file")
        )
    usage = _read_whole_number(root / "memory" / "memory.usage_in_bytes")
    if usage is not None:
        inactive = _inactive_file_bytes(
            root / "memory" / "memory.stat", "total_inactive_file"
        )
        return max(0, usage - inactive)
    return None


# --------------------------------------------------------------------------- #
# Modal stage containers                                                       #
# --------------------------------------------------------------------------- #


def _positive_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _parsed_modal_request(text: str) -> dict[str, Any] | None:
    try:
        request = json.loads(text)
    except ValueError:
        return None
    if not isinstance(request, dict) or set(request) != _MODAL_RESOURCE_KEYS:
        return None
    name = request["class"]
    memory_mib = request["memory_mib"]
    if (
        not isinstance(name, str)
        or not 0 < len(name) <= _MODAL_RESOURCE_CLASS_MAX_CHARS
        or not _positive_number(request["cpu"])
        or not (request["cpu_limit"] is None or _positive_number(request["cpu_limit"]))
        or not isinstance(memory_mib, int)
        or isinstance(memory_mib, bool)
        or memory_mib <= 0
    ):
        return None
    return request


def modal_resources(environ: Mapping[str, str] = os.environ) -> dict[str, Any] | None:
    """The resource request ``MODAL_RESOURCES_ENV`` names, or None.

    None outside a Modal stage, where the variable is unset, and for a value
    that is not that JSON object exactly, which telemetry leaves out rather
    than sends. Sizing refuses such a value instead (:func:`_modal_request`).
    """
    text = environ.get(MODAL_RESOURCES_ENV)
    if text is None:
        return None
    return _parsed_modal_request(text)


def _modal_request(environ: Mapping[str, str]) -> dict[str, Any] | None:
    """The Modal request, ``None`` outside Modal; a value that is set but is
    not a request is refused, so a build does not size itself from the host's
    readings inside a Modal container."""
    text = environ.get(MODAL_RESOURCES_ENV)
    if text is None:
        return None
    request = _parsed_modal_request(text)
    if request is None:
        raise HostResourcesError(
            f"{MODAL_RESOURCES_ENV} is set but is not the Modal stage runner's "
            f"resource request (a JSON object with class, cpu, cpu_limit and "
            f"memory_mib): {text!r}."
        )
    return request


# --------------------------------------------------------------------------- #
# What a build may plan with                                                   #
# --------------------------------------------------------------------------- #


def _environ(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def _memory_reading(
    physical_memory_bytes: int | None,
    cgroup_root: Path | None,
    environ: Mapping[str, str],
) -> tuple[int, str]:
    request = _modal_request(environ)
    if request is not None:
        return int(request["memory_mib"]) * MIB, "modal_request"
    if physical_memory_bytes is None:
        physical_memory_bytes = machine_memory_bytes()
    if physical_memory_bytes is None or int(physical_memory_bytes) <= 0:
        raise HostResourcesError(
            "This machine's physical memory cannot be read (sysconf "
            "SC_PHYS_PAGES and SC_PAGE_SIZE), so no memory budget can be set."
        )
    total = int(physical_memory_bytes)
    limit = cgroup_memory_limit_bytes(cgroup_root)
    if limit is not None and limit < total:
        return limit, "cgroup_limit"
    return total, "physical_memory"


def total_memory_bytes(
    *,
    physical_memory_bytes: int | None = None,
    cgroup_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """The memory a build may plan with, in bytes (see the module docstring).

    ``physical_memory_bytes`` replaces :func:`machine_memory_bytes`,
    ``cgroup_root`` the cgroup directory and ``environ`` ``os.environ``, for
    tests.

    Raises:
        HostResourcesError: For a Modal request that is set but is not one, or
            a machine whose physical memory cannot be read.
    """
    return _memory_reading(physical_memory_bytes, cgroup_root, _environ(environ))[0]


#: How a refusal or a report names each source of a memory figure.
MEMORY_SOURCE_TEXT: Final = {
    "modal_request": "the Modal container's requested memory",
    "cgroup_limit": "a control group's memory limit",
    "physical_memory": "this machine's physical memory",
}


def memory_ceiling(
    *,
    physical_memory_bytes: int | None = None,
    cgroup_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
    process_cgroup: str | None = None,
) -> tuple[int, str]:
    """The most memory this process may use, in bytes, and the figure's source.

    :func:`total_memory_bytes`' reading, with one difference: the cgroup
    limit is the lowest on the process's own cgroup and every cgroup above it
    (:func:`lowest_cgroup_memory_limit_bytes`), not the root's alone. The
    source is a key of :data:`MEMORY_SOURCE_TEXT`. A floor check reads this:
    a build that needs more than a limit on any cgroup above it is killed
    there, whatever the root allows.

    The arguments replace the machine's readings, for tests.

    Raises:
        HostResourcesError: As :func:`total_memory_bytes`.
    """
    total, source = _memory_reading(
        physical_memory_bytes, cgroup_root, _environ(environ)
    )
    if source == "modal_request":
        return total, source
    lowest = lowest_cgroup_memory_limit_bytes(
        cgroup_root, process_cgroup=process_cgroup
    )
    if lowest is not None and lowest < total:
        return lowest, "cgroup_limit"
    return total, source


@dataclass(frozen=True)
class MemoryFloorCheck:
    """A memory floor's verdict and the sentence that reports it."""

    passed: bool
    detail: str


def check_memory_floor(
    min_gib: float,
    *,
    reading: tuple[int, str] | None,
    need: str,
    option: str,
) -> MemoryFloorCheck:
    """Hold the memory a process may use to a floor in GiB.

    ``reading`` is :func:`memory_ceiling`'s result, or ``None`` where the
    memory cannot be read. ``need`` says what the floor is for (it ends the
    sentence "too little for ..."), and ``option`` names the setting that
    lowers it. A floor of zero or less is no floor. A memory that cannot be
    read blocks unless there is no floor, and so does a floor that is not a
    finite number. The detail names the figure's source
    (:data:`MEMORY_SOURCE_TEXT`), so a container's limit does not read as
    the machine's memory.
    """
    if not math.isfinite(min_gib):
        return MemoryFloorCheck(
            False,
            f"the floor is not a finite number of GiB ({option} 0 builds without one)",
        )
    if reading is None:
        if min_gib <= 0:
            return MemoryFloorCheck(True, "could not be read; no floor")
        return MemoryFloorCheck(
            False,
            f"could not be read; floor {min_gib:g} GiB ({option} 0 builds without one)",
        )
    memory_bytes, source = reading
    gib = memory_bytes / 2**30
    detail = (
        f"{gib:.1f} GiB ({MEMORY_SOURCE_TEXT.get(source, source)}); "
        f"floor {min_gib:g} GiB"
    )
    if gib < min_gib:
        return MemoryFloorCheck(
            False, f"{detail}: too little for {need}; {option} lowers the floor"
        )
    return MemoryFloorCheck(True, detail)


def _cores_reading(
    cpu_count: int | None,
    cgroup_root: Path | None,
    environ: Mapping[str, str],
) -> tuple[int, str]:
    request = _modal_request(environ)
    if request is not None:
        if request["cpu_limit"] is not None:
            return max(1, math.ceil(request["cpu_limit"])), "modal_cpu_limit"
        return max(1, math.ceil(request["cpu"])), "modal_cpu_request"
    if cpu_count is None:
        cpu_count = os.process_cpu_count() or 1
    cores = max(1, int(cpu_count))
    quota = cgroup_cpu_quota(cgroup_root)
    if quota is not None and max(1, math.ceil(quota)) < cores:
        return max(1, math.ceil(quota)), "cgroup_quota"
    return cores, "process_cpu_count"


def usable_cores(
    *,
    cpu_count: int | None = None,
    cgroup_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """The cores a build may plan with, at least one (see the module docstring).

    ``cpu_count`` replaces ``os.process_cpu_count()``, ``cgroup_root`` the
    cgroup directory and ``environ`` ``os.environ``, for tests.

    Raises:
        HostResourcesError: For a Modal request that is set but is not one.
    """
    return _cores_reading(cpu_count, cgroup_root, _environ(environ))[0]


def available_memory_bytes(
    *,
    machine_available_bytes: int | None = None,
    physical_memory_bytes: int | None = None,
    cgroup_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Memory free for new work now, in bytes.

    psutil's available memory (``MemAvailable`` on Linux, free and inactive
    pages on macOS), limited inside a Modal stage container by its requested
    memory less what the container has in use (the machine's memory less
    psutil's available memory), and elsewhere by the room left inside a cgroup
    memory limit (:func:`cgroup_memory_limit_bytes` less
    :func:`cgroup_memory_in_use_bytes`). Never below zero.

    ``machine_available_bytes`` replaces psutil's reading,
    ``physical_memory_bytes`` :func:`machine_memory_bytes`, ``cgroup_root``
    the cgroup directory and ``environ`` ``os.environ``, for tests.

    Raises:
        HostResourcesError: For a Modal request that is set but is not one.
        ModuleNotFoundError: Where psutil is not installed and no reading is
            given; the US engine environment installs it.
    """
    if machine_available_bytes is None:
        import psutil

        machine_available_bytes = psutil.virtual_memory().available
    available = max(0, int(machine_available_bytes))
    request = _modal_request(_environ(environ))
    if request is not None:
        if physical_memory_bytes is None:
            physical_memory_bytes = machine_memory_bytes()
        if physical_memory_bytes is not None:
            in_use = max(0, int(physical_memory_bytes) - available)
            room = int(request["memory_mib"]) * MIB - in_use
            available = min(available, max(0, room))
        return available
    limit = cgroup_memory_limit_bytes(cgroup_root)
    if limit is not None:
        in_use = cgroup_memory_in_use_bytes(cgroup_root)
        if in_use is not None:
            available = min(available, max(0, limit - in_use))
    return available


# --------------------------------------------------------------------------- #
# The operator's settings                                                      #
# --------------------------------------------------------------------------- #


def _gib(count: int | float) -> str:
    return f"{count / GIB:.2f} GiB"


@dataclass(frozen=True)
class MemoryBudget:
    """A ``--memory-budget`` setting: a share of total memory, or an amount.

    Attributes:
        text: The setting as given, for records; two settings that mean the
            same budget (``.5`` and ``0.50``) are equal.
        fraction: The share of total memory, in (0, 1]; ``None`` for an amount.
        amount_bytes: The amount in bytes; ``None`` for a share.
    """

    text: str = field(compare=False)
    fraction: Fraction | None = None
    amount_bytes: int | None = None

    def bytes_of(self, total_memory_bytes: int) -> int:
        """The budget in bytes on a machine with ``total_memory_bytes``; a share
        is rounded down to a whole byte."""
        if self.fraction is not None:
            return int(self.fraction * int(total_memory_bytes))
        assert self.amount_bytes is not None
        return self.amount_bytes

    def describe(self) -> str:
        if self.fraction is not None:
            return f"{float(self.fraction) * 100:g}% of memory"
        assert self.amount_bytes is not None
        return (
            f"{_gib(self.amount_bytes)} set by {MEMORY_BUDGET_OPTION} or "
            f"{MEMORY_BUDGET_VARIABLE}"
        )


def parse_memory_budget(
    text: str, *, source: str = MEMORY_BUDGET_OPTION
) -> MemoryBudget:
    """Read a memory budget: a bare number from 0 to 1 is a share of total
    memory (``0.75``), and a number followed by ``GiB`` is an amount
    (``24GiB``). A bare number above 1 is refused, because it could mean
    either. ``source`` names the option or variable in the refusal."""
    if _FRACTION_PATTERN.fullmatch(text):
        fraction = Fraction(text)
        if 0 < fraction <= 1:
            return MemoryBudget(text=text, fraction=fraction)
    elif text.endswith("GiB") and _DECIMAL_PATTERN.fullmatch(text[: -len("GiB")]):
        amount = int(Fraction(text[: -len("GiB")]) * GIB)
        if amount > 0:
            return MemoryBudget(text=text, amount_bytes=amount)
    raise HostResourcesError(
        f"{source} must be a share of total memory from 0 to 1 (such as 0.75) "
        f"or an amount followed by GiB (such as 24GiB), got {text!r}. A bare "
        "number above 1 is refused because it could mean either."
    )


def parse_max_cores(text: str, *, source: str = MAX_CORES_OPTION) -> int:
    """Read a core count: a plain positive whole number, refused otherwise."""
    if text.isascii() and text.isdigit():
        try:
            count = int(text)
        except ValueError:  # longer than int() will parse
            count = 0
        if count > 0:
            return count
    raise HostResourcesError(
        f"{source} must be a positive whole number of cores, got {text!r}."
    )


def memory_budget_setting(environ: Mapping[str, str] = os.environ) -> MemoryBudget:
    """``MICROCOSM_MEMORY_BUDGET``, or the default 0.75 when it is unset or
    blank."""
    text = environ.get(MEMORY_BUDGET_VARIABLE, "")
    if text == "":
        return parse_memory_budget(DEFAULT_MEMORY_BUDGET)
    return parse_memory_budget(text, source=MEMORY_BUDGET_VARIABLE)


def max_cores_setting(environ: Mapping[str, str] = os.environ) -> int | None:
    """``MICROCOSM_MAX_CORES``, or ``None`` when it is unset or blank."""
    text = environ.get(MAX_CORES_VARIABLE, "")
    if text == "":
        return None
    return parse_max_cores(text, source=MAX_CORES_VARIABLE)


@dataclass(frozen=True)
class ResourceBudget:
    """What a build may use on this machine, and where each figure came from.

    Attributes:
        total_memory_bytes: :func:`total_memory_bytes`.
        memory_source: ``modal_request``, ``cgroup_limit``,
            ``physical_memory``, or ``given`` (a test's figure).
        usable_cores: :func:`usable_cores`.
        cores_source: ``modal_cpu_limit``, ``modal_cpu_request``,
            ``cgroup_quota``, ``process_cpu_count``, or ``given``.
        memory_budget: The ``--memory-budget`` setting.
        memory_budget_bytes: That setting on this machine, in bytes.
        max_cores: The ``--max-cores`` setting; ``None`` for none.
    """

    total_memory_bytes: int
    memory_source: str
    usable_cores: int
    cores_source: str
    memory_budget: MemoryBudget
    memory_budget_bytes: int
    max_cores: int | None

    @property
    def cores(self) -> int:
        """The cores a build plans for: the usable cores, at most
        ``--max-cores``."""
        if self.max_cores is None:
            return self.usable_cores
        return min(self.usable_cores, self.max_cores)

    def record(self) -> dict[str, object]:
        """The budget as run metadata."""
        return {
            "total_memory_bytes": self.total_memory_bytes,
            "memory_source": self.memory_source,
            "usable_cores": self.usable_cores,
            "cores_source": self.cores_source,
            "memory_budget": self.memory_budget.text,
            "memory_budget_bytes": self.memory_budget_bytes,
            "max_cores": self.max_cores,
            "cores": self.cores,
        }

    def describe(self) -> str:
        """One line for a build's log."""
        cores = (
            f"{self.cores} cores ({MAX_CORES_OPTION} {self.max_cores} of "
            f"{self.usable_cores} usable, {self.cores_source})"
            if self.max_cores is not None
            else f"{self.cores} usable cores ({self.cores_source})"
        )
        return (
            f"Resource budget: {_gib(self.memory_budget_bytes)} of memory "
            f"({self.memory_budget.describe()}; total "
            f"{_gib(self.total_memory_bytes)}, {self.memory_source}); {cores}."
        )


def resource_budget(
    environ: Mapping[str, str] = os.environ,
    *,
    total_memory_bytes: int | None = None,
    usable_cores: int | None = None,
    cgroup_root: Path | None = None,
) -> ResourceBudget:
    """Read this machine and apply ``MICROCOSM_MEMORY_BUDGET`` and
    ``MICROCOSM_MAX_CORES`` from ``environ``.

    ``total_memory_bytes`` and ``usable_cores`` replace the machine's
    readings, and ``cgroup_root`` the cgroup directory, for tests.

    Raises:
        HostResourcesError: For a setting that is not one, a budget above the
            total memory, or a machine whose memory cannot be read.
    """
    memory_budget = memory_budget_setting(environ)
    max_cores = max_cores_setting(environ)
    if total_memory_bytes is None:
        memory, memory_source = _memory_reading(None, cgroup_root, environ)
    else:
        memory, memory_source = int(total_memory_bytes), "given"
    if usable_cores is None:
        cores, cores_source = _cores_reading(None, cgroup_root, environ)
    else:
        cores, cores_source = max(1, int(usable_cores)), "given"
    budget_bytes = memory_budget.bytes_of(memory)
    if budget_bytes > memory:
        raise HostResourcesError(
            f"The memory budget {memory_budget.text} is {_gib(budget_bytes)}, "
            f"above this machine's {_gib(memory)} ({memory_source})."
        )
    return ResourceBudget(
        total_memory_bytes=memory,
        memory_source=memory_source,
        usable_cores=cores,
        cores_source=cores_source,
        memory_budget=memory_budget,
        memory_budget_bytes=budget_bytes,
        max_cores=max_cores,
    )


# --------------------------------------------------------------------------- #
# The build commands' options                                                  #
# --------------------------------------------------------------------------- #

_OPTIONS: Final = (
    (
        "memory_budget",
        MEMORY_BUDGET_OPTION,
        MEMORY_BUDGET_VARIABLE,
        parse_memory_budget,
    ),
    ("max_cores", MAX_CORES_OPTION, MAX_CORES_VARIABLE, parse_max_cores),
)


def _option_value(argv: Sequence[str], option: str) -> str | None:
    """The last value ``argv`` gives ``option`` (``--option value`` or
    ``--option=value``), before any ``--``; ``None`` when it is not given."""
    value = None
    for index, token in enumerate(argv):
        if token == "--":
            break
        if token == option and index + 1 < len(argv):
            value = argv[index + 1]
        elif token.startswith(option + "="):
            value = token[len(option) + 1 :]
    return value


def apply_resource_options(
    argv: Sequence[str], environ: MutableMapping[str, str] = os.environ
) -> None:
    """Copy ``--memory-budget`` and ``--max-cores`` from ``argv`` into their
    environment variables, so the libraries loaded next and every child
    process see them.

    A build command calls this before numpy loads, with its own arguments.
    A variable already set to another value is refused rather than replaced.

    Raises:
        HostResourcesError: For a value that is not a setting, or one that
            disagrees with its variable.
    """
    for _attribute, option, variable, parse in _OPTIONS:
        value = _option_value(argv, option)
        if value is None:
            continue
        parsed = parse(value, source=option)
        current = environ.get(variable, "")
        if current != "" and parse(current, source=variable) != parsed:
            raise HostResourcesError(
                f"{option} {value} disagrees with {variable}={current}; give one "
                "setting, or the same one in both."
            )
        environ[variable] = value


def add_resource_arguments(parser: Any) -> None:
    """Add ``--memory-budget`` and ``--max-cores`` to a build command's
    ``argparse`` parser. Their values reach the build through their variables
    (:func:`apply_resource_options`); :func:`check_resource_arguments` checks
    that they did."""
    parser.add_argument(
        MEMORY_BUDGET_OPTION,
        default=None,
        metavar="SHARE|AMOUNTGiB",
        help=(
            "The memory this build may plan to use: a share of total memory "
            "from 0 to 1 (default 0.75), or an amount such as 24GiB. Also "
            f"{MEMORY_BUDGET_VARIABLE}, which child processes inherit."
        ),
    )
    parser.add_argument(
        MAX_CORES_OPTION,
        default=None,
        metavar="N",
        help=(
            "The most cores this build may use: no library thread count is "
            "above N, and the pooled-stage planner and the target compilation, "
            "input-run and local-area materialize pools' formulas plan at most "
            "N - 1 workers per pool, and at least one (default: the usable "
            "cores). Below the "
            "thread count used "
            "otherwise, it can change output bytes on Linux. Also "
            f"{MAX_CORES_VARIABLE}, which child processes inherit."
        ),
    )


def check_resource_arguments(
    args: Any, environ: Mapping[str, str] = os.environ
) -> ResourceBudget:
    """Check that each option ``args`` holds reached its variable, then read
    the budget (:func:`resource_budget`).

    An option ``argparse`` took from an abbreviation (``--max-core``) never
    reached its variable before numpy loaded, so it is refused rather than
    left to apply to some libraries and not others.

    Raises:
        HostResourcesError: For an option that did not reach its variable, or
            anything :func:`resource_budget` refuses.
    """
    for attribute, option, variable, parse in _OPTIONS:
        given = getattr(args, attribute, None)
        if given is None:
            continue
        current = environ.get(variable, "")
        if current == "" or parse(current, source=variable) != parse(
            given, source=option
        ):
            raise HostResourcesError(
                f"{option} {given} did not reach {variable} before the libraries "
                f"loaded; spell the option in full as {option}."
            )
    return resource_budget(environ)


def report_resource_budget(
    args: Any,
    environ: Mapping[str, str] = os.environ,
    *,
    stream: TextIO | None = None,
) -> ResourceBudget:
    """:func:`check_resource_arguments`, printing the budget's line to
    ``stream`` (standard error by default); a refusal stops the command."""
    try:
        budget = check_resource_arguments(args, environ)
    except HostResourcesError as error:
        raise SystemExit(str(error)) from None
    print(budget.describe(), file=sys.stderr if stream is None else stream, flush=True)
    return budget
