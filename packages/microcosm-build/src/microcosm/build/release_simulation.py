"""The baseline a build runs before it is uploaded or promoted (outline).

Tracker 7b · 7. This outline names the module's interface so that its tests
fail on their assertions; the next commit implements it.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SAMPLE_HOUSEHOLDS = 2_000
SAMPLE_SEED = 20_261_208
SCRIPT = Path(__file__).with_name("release_simulation_script.py")


@dataclass(frozen=True)
class SimulationEnvironment:
    python: str
    model: str
    model_version: str
    core_version: str


@dataclass(frozen=True)
class SimulationPlan:
    release: str
    country: str | None
    environment: SimulationEnvironment | None
    datasets: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    skipped: str | None = None


@dataclass(frozen=True)
class SimulationReport:
    status: str
    reason: str | None = None
    plan: SimulationPlan | None = None
    results: tuple[Mapping[str, Any], ...] = field(default=())

    def as_json(self) -> dict[str, Any]:
        return {}

    def summary(self) -> str:
        return ""


class SimulationRefused(ValueError):
    def __init__(self, report: SimulationReport) -> None:
        super().__init__(report.reason or "")
        self.report = report


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    stderr: str


def plan_simulation(
    release_manifest: Mapping[str, Any],
    build_manifest: Mapping[str, Any],
    *,
    recertification_receipt: Mapping[str, Any] | None = None,
) -> SimulationPlan:
    return SimulationPlan(release="", country=None, environment=None)


def environment_command(
    environment: SimulationEnvironment,
    arguments: Sequence[str],
    *,
    uv: str,
    projects: Sequence[Path] = (),
) -> list[str]:
    return []


def microcosm_data_projects() -> tuple[Path, Path]:
    return Path(), Path()


def find_uv() -> str:
    return "uv"


def _run_in_environment(argv: Sequence[str], *, timeout: float) -> CommandResult:
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return CommandResult(exit_code=completed.returncode, stderr=completed.stderr)


def simulate(
    plan: SimulationPlan, files: Mapping[str, Path], *, uv: str
) -> SimulationReport:
    return SimulationReport(status="passed")


def require_passed(report: SimulationReport) -> None:
    return None


def skipped(reason: str) -> SimulationReport:
    return SimulationReport(status="passed")


def loaded_build(
    environment: SimulationEnvironment,
    *,
    country: str,
    year: int,
    variant: str,
    uv: str,
) -> str | None:
    return None
