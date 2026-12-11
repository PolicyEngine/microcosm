"""Runtime identity attached to the first telemetry event."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from importlib import metadata
from platform import platform
from typing import Any, Final

from microcosm.build import host_resources

_IDENTITY_DISTRIBUTIONS: Final = (
    "microcosm-build",
    "microcosm-graph",
    "policyengine-us",
    "policyengine-uk",
)
_GIT_IDENTITY_TIMEOUT_SECONDS: Final = 1.0


def runtime_identity(
    resource_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe source, host capacity, and installed runtime versions.

    ``host`` holds the machine's logical CPUs and physical memory as the
    operating system reports them, read through
    :mod:`microcosm.build.host_resources` (``machine_cpu_count``,
    ``machine_memory_bytes``), the build's one reading of the machine.
    ``modal_resources`` is the resource request of the Modal container a stage
    runs in (``host_resources.modal_resources``), and None for a build
    anywhere else.

    ``resource_plan`` is the run's resource plan
    (:mod:`microcosm.build.resource_plan`, tracker task 1.8 · 4), added as
    given; a run without one sends the identity it always has.
    """

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=_GIT_IDENTITY_TIMEOUT_SECONDS,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    versions = {}
    for distribution in _IDENTITY_DISTRIBUTIONS:
        try:
            versions[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
    identity: dict[str, Any] = {
        "git_commit": commit,
        "host": {
            "platform": platform(),
            "cpu_count": host_resources.machine_cpu_count(),
            "memory_bytes": host_resources.machine_memory_bytes(),
        },
        "runtime": versions,
        "modal_resources": host_resources.modal_resources(),
    }
    if resource_plan is not None:
        identity["resource_plan"] = dict(resource_plan)
    return identity
