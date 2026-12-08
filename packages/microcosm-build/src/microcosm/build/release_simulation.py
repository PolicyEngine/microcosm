"""The baseline a build runs before it is uploaded or promoted.

Before ``microcosm-publish-release-build`` hands an upload or a promotion to
the emitter, it runs a baseline simulation of each of the build's dataset
files, so a build the country model cannot simulate never reaches the Hub or
becomes current. Each file runs in a throwaway environment that ``uv`` makes
with the build's own model package and policyengine-core versions (those its
release manifest says it was built with, or, for a compatibility
recertification, those its loader receipt tested) and Python (major and
minor) version: its build manifest's ``runtime.python``, else
``code.runtime.python``, else, for a build that records none (a UK dense
build), the Python this command runs on. The
environment runs :mod:`microcosm.build.release_simulation_script`, which
takes a random sample of :data:`SAMPLE_HOUSEHOLDS` households with the seed
:data:`SAMPLE_SEED` (the same rule for every build), scales their weights so
they sum to the file's total weight, and computes the weighted total of each
output in :data:`OUTPUTS` for the year the file stores.

A result is refused when the environment or the script fails, or when any
output has an error, a missing value, no total, or a zero or negative total
(:func:`require_passed`). An annual build simulates each projected year's
file and not its base year's, which its base build published. A BE build is
not simulated: BE runs on the Axiom rules engine and EUROMOD, not on a
PolicyEngine model package. ``--skip-simulation "<reason>"`` skips it for any
build, and the reason is printed with the outcome (:func:`skipped`).

After a promotion of a release the dataset registry names,
:func:`loaded_build` runs ``microcosm.data.load`` with no build named in the
same kind of environment, with this checkout's ``microcosm-data`` installed,
and reports which build it returned. It tells a load that ran and refused
the build from one that could not run (:class:`LoadCheckError`).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from microcosm.data.compatibility_recertification import (
    RECEIPT_FILE,
    RECERTIFICATION_RELEASE_TYPE,
)
from microcosm.data.contract import (
    US_ANNUAL_BASE_RELEASES,
    US_RELEASES,
    is_be_release,
)

__all__ = [
    "OUTPUTS",
    "SAMPLE_HOUSEHOLDS",
    "SAMPLE_SEED",
    "SCRIPT",
    "CommandResult",
    "LoadCheckError",
    "SimulationEnvironment",
    "SimulationPlan",
    "SimulationRefusedError",
    "SimulationReport",
    "environment_command",
    "find_uv",
    "loaded_build",
    "microcosm_data_projects",
    "plan_simulation",
    "require_passed",
    "simulate",
    "skipped",
]

#: How many households the simulation samples from each dataset file.
SAMPLE_HOUSEHOLDS = 2_000
#: The sample's random seed, fixed so every build is sampled by one rule.
SAMPLE_SEED = 20_261_208
#: The script the throwaway environment runs.
SCRIPT = Path(__file__).with_name("release_simulation_script.py")
#: The outputs every simulation totals.
_COMMON_OUTPUTS = ("household_net_income", "income_tax")
#: The outputs whose weighted totals each country's simulation checks.
OUTPUTS: Mapping[str, tuple[str, ...]] = {
    "uk": (
        *_COMMON_OUTPUTS,
        "universal_credit",
        "child_benefit",
        "state_pension",
        "pension_credit",
        "housing_benefit",
    ),
    "us": (
        *_COMMON_OUTPUTS,
        "snap",
        "ssi",
        "eitc",
        "refundable_ctc",
        "social_security",
    ),
}
#: Why a BE build is not simulated.
BE_SKIP_REASON = (
    "BE builds run on the Axiom rules engine and EUROMOD, not on a PolicyEngine "
    "model package, so there is no PolicyEngine simulation to run"
)
#: How long one file's environment may take: making the environment, reading
#: the file (a US local-area file is about 10 GB) and simulating the sample.
SIMULATION_TIMEOUT_SECONDS = 3600.0
#: How long the load check may take, including the dataset download.
LOAD_TIMEOUT_SECONDS = 3600.0
#: How much of a failed environment's stderr the JSON result keeps; the
#: refusal quotes only its last line.
_STDERR_TAIL_CHARACTERS = 2_000
#: Variables that point ``uv`` or Python at this process's environment; the
#: throwaway environment must not start from it.
_INHERITED_ENVIRONMENT = ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH")


@dataclass(frozen=True)
class SimulationEnvironment:
    """The versions a build is simulated under: Python as ``major.minor``.

    ``python_from`` says where Python was read: the build manifest's
    ``runtime.python`` or ``code.runtime.python``, or ``command`` when the
    build records none and the command's own Python is used.
    """

    python: str
    model: str
    model_version: str
    core_version: str
    python_from: Literal["runtime.python", "code.runtime.python", "command"] = (
        "runtime.python"
    )

    def as_json(self) -> dict[str, Any]:
        return {
            "python": self.python,
            "python_from": self.python_from,
            "model": {"name": self.model, "version": self.model_version},
            "core": {"name": "policyengine-core", "version": self.core_version},
        }

    def describe(self) -> str:
        python = f"Python {self.python}"
        if self.python_from == "command":
            python += " (the command's own; the build records none)"
        return (
            f"{self.model} {self.model_version} and policyengine-core "
            f"{self.core_version} on {python}"
        )


@dataclass(frozen=True)
class SimulationPlan:
    """What a build's simulation runs: its country, environment, dataset
    files (by their path in the build folder) and outputs, or why it is
    ``skipped``."""

    release: str
    country: str | None
    environment: SimulationEnvironment | None
    datasets: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    skipped: str | None = None


@dataclass(frozen=True)
class SimulationReport:
    """What a build's simulation found.

    ``status`` is ``passed``, ``refused`` or ``skipped``; ``reason`` says why
    it was refused or skipped. ``results`` holds the script's result for each
    dataset file, with the file's ``name`` in the build folder.
    """

    status: Literal["passed", "refused", "skipped"]
    reason: str | None = None
    plan: SimulationPlan | None = None
    results: tuple[Mapping[str, Any], ...] = field(default=())

    @property
    def passed(self) -> bool:
        return self.status != "refused"

    def as_json(self) -> dict[str, Any]:
        """The ``simulation`` block of the command's JSON output."""
        environment = None if self.plan is None else self.plan.environment
        return {
            "status": self.status,
            "reason": self.reason,
            "sample": {"households": SAMPLE_HOUSEHOLDS, "seed": SAMPLE_SEED},
            "environment": None if environment is None else environment.as_json(),
            "datasets": [dict(result) for result in self.results],
        }

    def summary(self) -> str:
        """One line for stderr."""
        if self.status == "skipped":
            return f"simulation skipped: {self.reason}"
        if self.status == "refused":
            return f"simulation refused: {self.reason}"
        if self.plan is None or self.plan.environment is None:
            return f"simulation passed: {self.reason}"
        files = "; ".join(_describe_result(result) for result in self.results)
        return f"simulation passed under {self.plan.environment.describe()}: {files}"


def _describe_result(result: Mapping[str, Any]) -> str:
    households = result.get("households") or {}
    totals = ", ".join(
        f"{variable} {output.get('total'):,.0f}"
        for variable, output in (result.get("outputs") or {}).items()
        if isinstance(output, Mapping) and isinstance(output.get("total"), (int, float))
    )
    return (
        f"{households.get('sampled', 0):,} of {households.get('in_file', 0):,} "
        f"households of {result.get('name')} in {result.get('year')}, weighted "
        f"totals {totals}"
    )


class SimulationRefusedError(ValueError):
    """A build's simulation refused it; ``report`` says what it found."""

    def __init__(self, report: SimulationReport) -> None:
        super().__init__(
            f"the build's simulation refused it: {report.reason}. Nothing was "
            "handed over; fix the build, or, if the failure is the "
            "environment's and not the build's, pass --skip-simulation with "
            "the reason"
        )
        self.report = report


@dataclass(frozen=True)
class CommandResult:
    """A finished environment: its exit code and its stderr."""

    exit_code: int
    stderr: str


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} is not an object")
    return value


def _version(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} is not a version")
    return value


def _python_minor(
    build_manifest: Mapping[str, Any],
) -> tuple[str, Literal["runtime.python", "code.runtime.python", "command"]]:
    """The build's Python as ``major.minor``, and where it was read.

    National and local-area builds record it as ``runtime.python``; US
    source enrichments and compatibility recertifications only as
    ``code.runtime.python``; UK dense builds not at all, so they get the
    Python this command runs on.

    Raises:
        ValueError: If a recorded version is not ``major.minor(.patch)``.
    """
    code = build_manifest.get("code")
    places: tuple[tuple[Literal["runtime.python", "code.runtime.python"], Any], ...] = (
        ("runtime.python", build_manifest.get("runtime")),
        (
            "code.runtime.python",
            code.get("runtime") if isinstance(code, Mapping) else None,
        ),
    )
    for place, runtime in places:
        python = runtime.get("python") if isinstance(runtime, Mapping) else None
        if python is None:
            continue
        parts = python.split(".") if isinstance(python, str) else []
        if len(parts) < 2 or not all(part.isdigit() for part in parts[:2]):
            raise ValueError(
                f"build_manifest.json's {place} ({python!r}) is not a "
                "major.minor(.patch) version, so the build's simulation cannot "
                "choose its Python"
            )
        return f"{parts[0]}.{parts[1]}", place
    return f"{sys.version_info.major}.{sys.version_info.minor}", "command"


def _dataset_paths(release_manifest: Mapping[str, Any], release: str) -> list[str]:
    """The paths of the build's files to simulate.

    Every artifact of kind ``microdata``; for an annual build, each projected
    year's file that ``metadata.dataset_years`` declares, without the base
    year's, whose key is the family's own name.
    """
    artifacts = _mapping(release_manifest.get("artifacts"), "release artifacts")
    if release in US_ANNUAL_BASE_RELEASES:
        metadata = _mapping(release_manifest.get("metadata"), "release metadata")
        families = _mapping(metadata.get("dataset_years"), "metadata.dataset_years")
        keys = [
            key
            for family, years in families.items()
            for key in _mapping(years, f"annual family {family!r}").values()
            if key != family
        ]
        missing = sorted(key for key in keys if key not in artifacts)
        if missing:
            raise ValueError(
                f"metadata.dataset_years names {missing}, which the release "
                "manifest's artifacts do not"
            )
        selected = [_mapping(artifacts[key], key) for key in keys]
    else:
        selected = [
            entry
            for entry in artifacts.values()
            if isinstance(entry, Mapping) and entry.get("kind") == "microdata"
        ]
    return sorted({str(entry["path"]) for entry in selected})


def plan_simulation(
    release_manifest: Mapping[str, Any],
    build_manifest: Mapping[str, Any],
    *,
    recertification_receipt: Mapping[str, Any] | None = None,
) -> SimulationPlan:
    """Which files of a build to simulate, under which versions.

    A recertification is simulated under the versions its loader receipt
    (``compatibility_recertification_loader.json``) tested, which it claims;
    any other build under those its release manifest says it was built with.

    Raises:
        ValueError: If a manifest lacks what the plan needs, a recertification
            comes without its loader receipt, or the build has no dataset file.
    """
    release = str(release_manifest.get("release"))
    if is_be_release(release):
        return SimulationPlan(
            release=release, country=None, environment=None, skipped=BE_SKIP_REASON
        )
    country = "us" if release in US_RELEASES else "uk"
    model = _mapping(
        release_manifest.get("built_with_model_package"), "built_with_model_package"
    )
    model_name = _version(model.get("name"), "built_with_model_package.name")
    if release_manifest.get("release_type") == RECERTIFICATION_RELEASE_TYPE:
        if recertification_receipt is None:
            raise ValueError(
                f"a compatibility recertification is simulated under the versions "
                f"its {RECEIPT_FILE} tested, and none was given"
            )
        packages = _mapping(
            recertification_receipt.get("packages"), f"{RECEIPT_FILE} packages"
        )
        model_version = _version(
            _mapping(packages.get(model_name), model_name).get("version"),
            f"{RECEIPT_FILE} {model_name} version",
        )
        core_version = _version(
            _mapping(packages.get("policyengine-core"), "policyengine-core").get(
                "version"
            ),
            f"{RECEIPT_FILE} policyengine-core version",
        )
    else:
        model_version = _version(
            model.get("version"), "built_with_model_package.version"
        )
        core_version = _version(
            _mapping(
                release_manifest.get("built_with_core_package"),
                "built_with_core_package",
            ).get("version"),
            "built_with_core_package.version",
        )
    datasets = _dataset_paths(release_manifest, release)
    if not datasets:
        raise ValueError(
            f"the release manifest of release {release!r} names no microdata "
            "file to simulate"
        )
    python, python_from = _python_minor(build_manifest)
    return SimulationPlan(
        release=release,
        country=country,
        environment=SimulationEnvironment(
            python=python,
            python_from=python_from,
            model=model_name,
            model_version=model_version,
            core_version=core_version,
        ),
        datasets=tuple(datasets),
        outputs=OUTPUTS[country],
    )


def environment_command(
    environment: SimulationEnvironment,
    arguments: Sequence[str],
    *,
    uv: str,
    projects: Sequence[Path] = (),
) -> list[str]:
    """The ``uv`` command that runs the script with ``arguments`` in a
    throwaway environment, with ``projects`` (local project directories)
    installed too, as editable installs, so the environment runs their code
    as it is now and never a wheel ``uv`` built from an earlier commit."""
    command = [
        uv,
        "run",
        "--isolated",
        "--no-project",
        "--python",
        environment.python,
        "--with",
        f"{environment.model}=={environment.model_version}",
        "--with",
        f"policyengine-core=={environment.core_version}",
    ]
    for project in projects:
        command += ["--with-editable", str(project)]
    return [*command, "python", "-I", str(SCRIPT), *arguments]


def microcosm_data_projects() -> tuple[Path, Path]:
    """This checkout's ``microcosm-data`` and ``microcosm-diagnostics``
    project directories, which the load check installs.

    ``microcosm-data`` is not on PyPI, so the load check installs it from the
    checkout this command runs from.

    Raises:
        ValueError: If this command does not run from a checkout.
    """
    import microcosm.data

    data_project = Path(microcosm.data.__file__).resolve().parents[3]
    diagnostics_project = data_project.parent / "microcosm-diagnostics"
    for project in (data_project, diagnostics_project):
        if not (project / "pyproject.toml").is_file():
            raise ValueError(
                f"the check after a promotion installs microcosm-data from this "
                f"checkout, and {project} is not a project directory; run the "
                "command from a Microcosm checkout (uv run)"
            )
    return data_project, diagnostics_project


def find_uv() -> str:
    """The ``uv`` executable: the one running this command, else on ``PATH``.

    Raises:
        ValueError: If there is none.
    """
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        raise ValueError(
            "the build's simulation runs in a throwaway uv environment, and uv "
            "is not installed; install uv, or pass --skip-simulation with the "
            "reason"
        )
    return uv


def _run_in_environment(argv: Sequence[str], *, timeout: float) -> CommandResult:
    """Run ``argv`` and return its exit code and stderr (test seam).

    The command reads its Hugging Face credential from ``HF_TOKEN``, then
    ``HUGGINGFACE_TOKEN``; ``huggingface_hub`` reads only the first, so the
    environment gets the second as ``HF_TOKEN`` when only it is set.
    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in _INHERITED_ENVIRONMENT
    }
    if not environment.get("HF_TOKEN") and environment.get("HUGGINGFACE_TOKEN"):
        environment["HF_TOKEN"] = environment["HUGGINGFACE_TOKEN"]
    completed = subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=environment,
        check=False,
    )
    return CommandResult(exit_code=completed.returncode, stderr=completed.stderr)


def _run_script(
    environment: SimulationEnvironment,
    arguments: Sequence[str],
    *,
    uv: str,
    timeout: float,
    projects: Sequence[Path] = (),
) -> Mapping[str, Any]:
    """Run the script in its environment and return the JSON it wrote.

    A failure of the environment or the script comes back as ``error``.
    """
    with tempfile.TemporaryDirectory(prefix="microcosm-simulation-") as scratch:
        output = Path(scratch) / "result.json"
        command = environment_command(
            environment,
            [*arguments, "--output", str(output)],
            uv=uv,
            projects=projects,
        )
        try:
            finished = _run_in_environment(command, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {
                "error": f"the environment did not finish within {timeout:.0f} s",
                "error_kind": "environment",
            }
        if finished.exit_code != 0 or not output.is_file():
            lines = [line for line in finished.stderr.splitlines() if line.strip()]
            return {
                "error": (
                    f"the environment exited with {finished.exit_code}"
                    + (f": {lines[-1].strip()}" if lines else "")
                ),
                "stderr": finished.stderr.strip()[-_STDERR_TAIL_CHARACTERS:],
                "error_kind": "environment",
            }
        try:
            result = json.loads(output.read_text())
        except ValueError as error:
            return {
                "error": f"the script wrote no JSON result ({error})",
                "error_kind": "environment",
            }
    if not isinstance(result, Mapping):
        return {"error": "no JSON object", "error_kind": "environment"}
    return result


def _first_line(text: object) -> str:
    """The first non-empty line of an error's text, for the one-line refusal;
    the JSON result keeps the whole text."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    return lines[0] if lines else str(text).strip()


def _problems(result: Mapping[str, Any], outputs: Sequence[str]) -> list[str]:
    """What is wrong with one file's result: an error, a missing value, no
    total, or a zero or negative total."""
    name = result.get("name")
    if result.get("error"):
        return [f"{name}: {_first_line(result['error'])}"]
    reported = result.get("outputs")
    reported = reported if isinstance(reported, Mapping) else {}
    problems = []
    for variable in outputs:
        output = reported.get(variable)
        if not isinstance(output, Mapping):
            problems.append(f"{name}: {variable} was not computed")
            continue
        total, missing = output.get("total"), output.get("missing")
        if output.get("error"):
            problems.append(
                f"{name}: {variable} failed: {_first_line(output['error'])}"
            )
        elif not isinstance(missing, int) or missing:
            problems.append(f"{name}: {variable} has {missing} missing values")
        elif not isinstance(total, (int, float)) or not math.isfinite(total):
            problems.append(f"{name}: {variable} has no total")
        elif total <= 0:
            problems.append(
                f"{name}: {variable} has a zero or negative total ({total:,.0f})"
            )
    return problems


def simulate(
    plan: SimulationPlan, files: Mapping[str, Path], *, uv: str | None = None
) -> SimulationReport:
    """Simulate each of the plan's dataset files, whose local copies
    ``files`` maps by their path in the build folder, with ``uv`` (by
    default :func:`find_uv`'s)."""
    if plan.skipped is not None:
        return SimulationReport(status="skipped", reason=plan.skipped, plan=plan)
    if plan.environment is None or plan.country is None:
        raise ValueError("a simulation plan that is not skipped needs its versions")
    uv = uv or find_uv()
    results = []
    problems: list[str] = []
    for name in plan.datasets:
        result = {
            "name": name,
            **_run_script(
                plan.environment,
                [
                    "simulate",
                    "--country",
                    plan.country,
                    "--dataset",
                    str(files[name]),
                    "--households",
                    str(SAMPLE_HOUSEHOLDS),
                    "--seed",
                    str(SAMPLE_SEED),
                    "--outputs",
                    ",".join(plan.outputs),
                ],
                uv=uv,
                timeout=SIMULATION_TIMEOUT_SECONDS,
            ),
        }
        results.append(result)
        problems += _problems(result, plan.outputs)
    return SimulationReport(
        status="refused" if problems else "passed",
        reason="; ".join(problems) or None,
        plan=plan,
        results=tuple(results),
    )


def require_passed(report: SimulationReport) -> SimulationReport:
    """``report``, unless it refused the build.

    Raises:
        SimulationRefusedError: If it did.
    """
    if not report.passed:
        raise SimulationRefusedError(report)
    return report


def skipped(reason: str, *, plan: SimulationPlan | None = None) -> SimulationReport:
    """The report of a simulation skipped with ``--skip-simulation``; ``plan``
    keeps the build's versions for a check that still needs them.

    Raises:
        ValueError: If ``reason`` is blank.
    """
    if not reason.strip():
        raise ValueError("--skip-simulation needs the reason the simulation is skipped")
    return SimulationReport(status="skipped", reason=reason.strip(), plan=plan)


class LoadCheckError(ValueError):
    """The load check failed. ``ran`` is true when ``microcosm.data.load``
    ran and raised (it refuses the build), false when the environment failed
    or the Hub could not be reached; ``stderr`` holds the tail of a failed
    environment's stderr."""

    def __init__(
        self, message: str, *, ran: bool = False, stderr: str | None = None
    ) -> None:
        super().__init__(message)
        self.ran = ran
        self.stderr = stderr


def loaded_build(
    environment: SimulationEnvironment,
    *,
    country: str,
    year: int,
    variant: str,
    uv: str | None = None,
) -> str:
    """Which build ``microcosm.data.load(country, year, variant=variant)``
    returns, run in a throwaway environment with ``environment``'s versions
    and this checkout's ``microcosm-data``.

    Raises:
        LoadCheckError: If the environment or the load fails.
        ValueError: If ``uv`` or this checkout's project folders are missing.
    """
    result = _run_script(
        environment,
        ["load", "--country", country, "--year", str(year), "--variant", variant],
        uv=uv or find_uv(),
        timeout=LOAD_TIMEOUT_SECONDS,
        projects=microcosm_data_projects(),
    )
    build = result.get("build")
    if result.get("error") or not isinstance(build, str):
        raise LoadCheckError(
            f"microcosm.data.load({country!r}, {year}, variant={variant!r}) "
            f"failed: {result.get('error') or 'it named no build'}",
            ran=result.get("error_kind") not in {"environment", "transport"},
            stderr=result.get("stderr"),
        )
    return build
