"""The baseline a build runs before it is uploaded or promoted (tracker 7b · 7).

``microcosm.build.release_simulation`` plans which files of a build to
simulate and under which model, policyengine-core and Python versions, runs
each in a throwaway ``uv`` environment, and refuses a result with an error, a
missing value, or a zero or negative total. The sampling half of the script
that runs inside that environment needs only pandas, PyTables and h5py, so it
runs here; the simulation half needs the country model, so here it runs only
with a stand-in for one.
These tests start no ``uv`` environment and never reach the Hub.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

from microcosm.build import release_simulation, release_simulation_script

US_NATIONAL = "microcosm-us-2024-national"
US_ANNUAL = "microcosm-us-2024-annual"
UK_NATIONAL = "microcosm-uk-2024-25-national"
BE_NATIONAL = "microcosm-be-2025-national"
BUILD = "populace-us-2024-20261208T000000Z"
REPOSITORY = "policyengine/populace-us"
US_DATASET = "microcosm_us_2024.h5"


def _artifact(path: str, *, kind: str = "microdata", role: str = "dataset") -> dict:
    return {
        "path": path,
        "kind": kind,
        "role": role,
        "sha256": "0" * 64,
        "repo_id": REPOSITORY,
    }


def _manifests(
    release: str = US_NATIONAL,
    *,
    artifacts: dict | None = None,
    model: tuple[str, str] = ("policyengine-us", "2.145.3"),
    core: str = "3.36.1",
    python: str = "3.14.2",
    **fields,
) -> tuple[dict, dict]:
    """A release manifest and a build manifest, as a build records them."""
    release_manifest = {
        "release": release,
        "build": BUILD,
        "built_with_model_package": {"name": model[0], "version": model[1]},
        "built_with_core_package": {"name": "policyengine-core", "version": core},
        "artifacts": artifacts
        if artifacts is not None
        else {
            "dataset": _artifact(US_DATASET),
            "calibration_diagnostics": _artifact(
                "calibration_diagnostics.json",
                kind="diagnostics",
                role="calibration_diagnostics",
            ),
        },
        **fields,
    }
    build_manifest = {
        "runtime": {"python": python, "policyengine-core": core, model[0]: model[1]}
    }
    return release_manifest, build_manifest


# --- Which files, under which versions -----------------------------------


def test_a_us_build_is_simulated_under_its_own_model_core_and_python() -> None:
    plan = release_simulation.plan_simulation(*_manifests())

    assert plan.skipped is None
    assert plan.country == "us"
    assert plan.environment == release_simulation.SimulationEnvironment(
        python="3.14",
        model="policyengine-us",
        model_version="2.145.3",
        core_version="3.36.1",
    )
    assert plan.datasets == (US_DATASET,)


def test_a_us_build_reports_net_income_income_tax_and_the_us_programmes() -> None:
    plan = release_simulation.plan_simulation(*_manifests())

    assert plan.outputs == (
        "household_net_income",
        "income_tax",
        "snap",
        "ssi",
        "eitc",
        "refundable_ctc",
        "social_security",
    )


def test_a_uk_build_reports_net_income_income_tax_and_the_uk_benefits() -> None:
    plan = release_simulation.plan_simulation(
        *_manifests(
            UK_NATIONAL,
            artifacts={"dataset": _artifact("microcosm_uk_2025.h5")},
            model=("policyengine-uk", "2.179.2"),
            core="3.34.10",
            python="3.14.6",
        )
    )

    assert plan.country == "uk"
    assert plan.environment.model == "policyengine-uk"
    assert plan.environment.python == "3.14"
    assert plan.outputs == (
        "household_net_income",
        "income_tax",
        "universal_credit",
        "child_benefit",
        "state_pension",
        "pension_credit",
        "housing_benefit",
    )


def test_a_be_build_skips_the_simulation_and_says_why() -> None:
    """BE runs on the Axiom rules engine and EUROMOD, not on a PolicyEngine
    model package, so there is nothing to simulate it with."""
    release_manifest, build_manifest = _manifests(BE_NATIONAL)

    plan = release_simulation.plan_simulation(release_manifest, build_manifest)

    assert plan.datasets == ()
    assert "Axiom" in plan.skipped
    assert "EUROMOD" in plan.skipped


def test_an_annual_build_simulates_each_projected_year_and_not_its_base() -> None:
    family = "microcosm_us_2024"
    release_manifest, build_manifest = _manifests(
        US_ANNUAL,
        artifacts={
            family: _artifact(f"{family}.h5"),
            "microcosm_us_2025": _artifact("microcosm_us_2025.h5"),
            "microcosm_us_2026": _artifact("microcosm_us_2026.h5"),
        },
        metadata={
            "dataset_years": {
                family: {
                    "2024": family,
                    "2025": "microcosm_us_2025",
                    "2026": "microcosm_us_2026",
                }
            }
        },
    )

    plan = release_simulation.plan_simulation(release_manifest, build_manifest)

    assert plan.datasets == ("microcosm_us_2025.h5", "microcosm_us_2026.h5")


def test_a_build_without_a_dataset_file_is_refused() -> None:
    release_manifest, build_manifest = _manifests(
        artifacts={
            "calibration_diagnostics": _artifact(
                "calibration_diagnostics.json", kind="diagnostics"
            )
        }
    )

    with pytest.raises(ValueError, match="no microdata"):
        release_simulation.plan_simulation(release_manifest, build_manifest)


def test_a_build_recording_python_under_code_runtime_is_simulated_under_it() -> None:
    """US source enrichments (SPM-role, receipt-donor) record Python only
    under ``code.runtime``."""
    release_manifest, _ = _manifests(release_type="source_enrichment")
    build_manifest = {
        "build": BUILD,
        "code": {"git_commit": "0" * 40, "runtime": {"python": "3.13.9"}},
        "release_type": "source_enrichment",
    }

    plan = release_simulation.plan_simulation(release_manifest, build_manifest)

    assert plan.environment.python == "3.13"
    assert plan.environment.as_json()["python_from"] == "code.runtime.python"


def test_a_build_recording_no_python_is_simulated_under_the_commands_python() -> None:
    """UK dense builds record their model and core versions but no Python."""
    release_manifest, _ = _manifests(
        "microcosm-uk-2024-25-dense",
        model=("policyengine-uk", "2.162.12"),
        core="3.33.3",
    )
    build_manifest = {
        "runtime": {
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.33.3",
            "policyengine-uk": "2.162.12",
        },
        "code": {"git_commit": "0" * 40, "git_dirty": False},
    }

    plan = release_simulation.plan_simulation(release_manifest, build_manifest)

    running = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert plan.environment.python == running
    assert plan.environment.as_json()["python_from"] == "command"
    assert "the build records none" in plan.environment.describe()


def test_a_build_manifest_with_an_unreadable_python_version_is_refused() -> None:
    release_manifest, build_manifest = _manifests(python="three")

    with pytest.raises(ValueError, match="runtime.python"):
        release_simulation.plan_simulation(release_manifest, build_manifest)


# --- The throwaway environment ---------------------------------------------


def test_the_environment_pins_the_python_the_model_and_policyengine_core() -> None:
    environment = release_simulation.SimulationEnvironment(
        python="3.14",
        model="policyengine-us",
        model_version="2.145.3",
        core_version="3.36.1",
    )

    command = release_simulation.environment_command(
        environment, ["simulate", "--country", "us"], uv="uv"
    )

    assert command[:5] == ["uv", "run", "--isolated", "--no-project", "--python"]
    assert command[5] == "3.14"
    assert ["--with", "policyengine-us==2.145.3"] == command[6:8]
    assert ["--with", "policyengine-core==3.36.1"] == command[8:10]
    assert command[10:13] == ["python", "-I", str(release_simulation.SCRIPT)]
    assert command[13:] == ["simulate", "--country", "us"]


def test_the_load_check_installs_microcosm_data_from_this_checkout() -> None:
    environment = release_simulation.SimulationEnvironment(
        python="3.14",
        model="policyengine-us",
        model_version="2.145.3",
        core_version="3.36.1",
    )
    data_project, diagnostics_project = release_simulation.microcosm_data_projects()

    command = release_simulation.environment_command(
        environment,
        ["load"],
        uv="uv",
        projects=(data_project, diagnostics_project),
    )

    assert (data_project / "pyproject.toml").is_file()
    assert (diagnostics_project / "pyproject.toml").is_file()
    # Editable, so the environment runs this checkout's code, never a wheel
    # uv cached from an earlier commit.
    assert ["--with-editable", str(data_project)] == command[10:12]
    assert ["--with-editable", str(diagnostics_project)] == command[12:14]


# --- Running it, and its verdict --------------------------------------------


def _us_plan() -> release_simulation.SimulationPlan:
    return release_simulation.plan_simulation(*_manifests())


def _passing_outputs(plan, **overrides) -> dict:
    outputs = {
        variable: {"total": 1.0e9, "missing": 0, "error": None}
        for variable in plan.outputs
    }
    outputs.update(overrides)
    return outputs


def _runner(monkeypatch, *, outputs=None, error=None, exit_code=0, calls=None):
    """Replace the subprocess with one that writes the script's JSON result."""

    def run(argv, *, timeout):
        if calls is not None:
            calls.append(list(argv))
        output = Path(argv[argv.index("--output") + 1])
        dataset = argv[argv.index("--dataset") + 1]
        if exit_code == 0:
            output.write_text(
                json.dumps(
                    {
                        "dataset": dataset,
                        "year": 2024,
                        "households": {"in_file": 345_942, "sampled": 2_000},
                        "weight_scale": 172.97,
                        "versions": {
                            "policyengine-us": "2.145.3",
                            "policyengine-core": "3.36.1",
                        },
                        "outputs": outputs,
                        "error": error,
                    }
                )
            )
        return release_simulation.CommandResult(
            exit_code=exit_code, stderr="Traceback: the model failed to install"
        )

    monkeypatch.setattr(release_simulation, "_run_in_environment", run)


def test_the_simulation_runs_the_sample_of_each_dataset_file(
    tmp_path, monkeypatch
) -> None:
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")
    calls: list[list[str]] = []
    _runner(monkeypatch, outputs=_passing_outputs(plan), calls=calls)

    report = release_simulation.simulate(plan, {US_DATASET: dataset}, uv="uv")

    assert report.status == "passed"
    [argv] = calls
    assert argv[argv.index("--dataset") + 1] == str(dataset)
    assert argv[argv.index("--households") + 1] == "2000"
    assert argv[argv.index("--seed") + 1] == str(release_simulation.SAMPLE_SEED)
    assert argv[argv.index("--outputs") + 1] == ",".join(plan.outputs)
    assert report.as_json()["datasets"][0]["name"] == US_DATASET


@pytest.mark.parametrize(
    ("output", "problem"),
    [
        ({"total": None, "missing": 0, "error": "KeyError: snap"}, "KeyError"),
        ({"total": 1.0e9, "missing": 3, "error": None}, "3 missing"),
        ({"total": 0.0, "missing": 0, "error": None}, "zero or negative"),
        ({"total": -5.0, "missing": 0, "error": None}, "zero or negative"),
        ({"total": None, "missing": 0, "error": None}, "no total"),
    ],
)
def test_the_simulation_refuses_an_error_a_missing_value_or_a_nonpositive_total(
    tmp_path, monkeypatch, output, problem
) -> None:
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")
    _runner(monkeypatch, outputs=_passing_outputs(plan, snap=output))

    report = release_simulation.simulate(plan, {US_DATASET: dataset}, uv="uv")

    assert report.status == "refused"
    assert "snap" in report.reason
    assert problem in report.reason
    with pytest.raises(release_simulation.SimulationRefusedError, match="snap"):
        release_simulation.require_passed(report)


def test_the_simulation_refuses_an_output_the_script_did_not_report(
    tmp_path, monkeypatch
) -> None:
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")
    outputs = _passing_outputs(plan)
    del outputs["eitc"]
    _runner(monkeypatch, outputs=outputs)

    report = release_simulation.simulate(plan, {US_DATASET: dataset}, uv="uv")

    assert report.status == "refused"
    assert "eitc" in report.reason


def test_the_simulation_refuses_an_error_the_script_reports(
    tmp_path, monkeypatch
) -> None:
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")
    _runner(monkeypatch, outputs={}, error="ValueError: no household_weight")

    report = release_simulation.simulate(plan, {US_DATASET: dataset}, uv="uv")

    assert report.status == "refused"
    assert "no household_weight" in report.reason


def test_the_simulation_refuses_when_the_environment_fails(
    tmp_path, monkeypatch
) -> None:
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")
    _runner(monkeypatch, exit_code=2)

    report = release_simulation.simulate(plan, {US_DATASET: dataset}, uv="uv")

    assert report.status == "refused"
    assert "exited with 2" in report.reason
    assert "failed to install" in report.reason


def test_a_refused_environment_is_reported_on_one_line(tmp_path, monkeypatch) -> None:
    """The refusal quotes the environment's last stderr line; the whole tail
    stays in the JSON result."""
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")

    def run(argv, *, timeout):
        return release_simulation.CommandResult(
            exit_code=1,
            stderr=(
                "Resolved 40 packages\n"
                "error: No solution found when resolving: policyengine-us==9.9.9\n"
            ),
        )

    monkeypatch.setattr(release_simulation, "_run_in_environment", run)

    report = release_simulation.simulate(plan, {US_DATASET: dataset}, uv="uv")

    assert "\n" not in report.reason
    assert "No solution found" in report.reason
    assert "Resolved 40 packages" in report.as_json()["datasets"][0]["stderr"]


def test_an_output_error_of_several_lines_is_reported_on_one_line(
    tmp_path, monkeypatch
) -> None:
    """policyengine-core joins VariableNotFoundError's message over several
    lines; the refusal quotes its first, and the JSON result keeps it all."""
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")
    error = (
        "VariableNotFoundError: You tried to calculate or to set a value for "
        "variable 'eitc', but it was not found in the loaded tax and benefit "
        "system (policyengine-us@2.0.0).\n"
        "Are you sure you spelled 'eitc' correctly?\n"
        "If this code used to work and suddenly does not, this is most "
        "probably linked to an update of the tax and benefit system."
    )
    outputs = _passing_outputs(plan, eitc={"total": None, "missing": 0, "error": error})
    _runner(monkeypatch, outputs=outputs)

    report = release_simulation.simulate(plan, {US_DATASET: dataset}, uv="uv")

    assert report.status == "refused"
    assert "\n" not in report.reason
    assert "'eitc', but it was not found" in report.reason
    recorded = report.as_json()["datasets"][0]["outputs"]["eitc"]["error"]
    assert "spelled 'eitc' correctly" in recorded


def test_a_file_error_of_several_lines_is_reported_on_one_line(
    tmp_path, monkeypatch
) -> None:
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")
    error = (
        "HDF5ExtError: HDF5 error back trace\n\n"
        '  File "H5F.c", line 620, in H5Fopen\n'
        "    unable to open file\n"
    )
    _runner(monkeypatch, outputs={}, error=error)

    report = release_simulation.simulate(plan, {US_DATASET: dataset}, uv="uv")

    assert report.status == "refused"
    assert "\n" not in report.reason
    assert "HDF5ExtError: HDF5 error back trace" in report.reason
    assert "unable to open file" in report.as_json()["datasets"][0]["error"]


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _HTTPError(OSError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"{status_code} answer")
        self.response = _Response(status_code)


def _chained(error: BaseException, cause: BaseException) -> BaseException:
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        pytest.param(TimeoutError("read timed out"), "transport", id="timeout"),
        pytest.param(
            ConnectionRefusedError("connection refused"), "transport", id="refused"
        ),
        pytest.param(_HTTPError(503), "transport", id="503"),
        pytest.param(_HTTPError(429), "transport", id="429"),
        pytest.param(
            _chained(ValueError("could not download"), TimeoutError("timed out")),
            "transport",
            id="caused by a timeout",
        ),
        pytest.param(_HTTPError(404), "refused", id="404"),
        pytest.param(
            ValueError("compatible_model_packages excludes policyengine-us 2.145.3"),
            "refused",
            id="the loader's refusal",
        ),
    ],
)
def test_the_script_tells_an_unreachable_hub_from_a_refused_build(
    tmp_path, monkeypatch, error, kind
) -> None:
    """The load check could not run when the Hub could not be reached; any
    other error is the loader refusing the promoted build."""

    def load(_arguments):
        raise error

    monkeypatch.setattr(release_simulation_script, "_load", load)
    output = tmp_path / "result.json"

    release_simulation_script.main(
        [
            "load",
            "--country",
            "us",
            "--year",
            "2024",
            "--variant",
            "compact",
            "--output",
            str(output),
        ]
    )

    assert json.loads(output.read_text()).get("error_kind") == kind


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        ({"HUGGINGFACE_TOKEN": "token-b"}, "token-b"),
        ({"HF_TOKEN": "token-a", "HUGGINGFACE_TOKEN": "token-b"}, "token-a"),
    ],
)
def test_the_environment_gets_the_credential_the_command_uses(
    monkeypatch, variables, expected
) -> None:
    """huggingface_hub reads HF_TOKEN only; the command also accepts
    HUGGINGFACE_TOKEN, so the environment gets it as HF_TOKEN."""
    for name in ("HF_TOKEN", "HUGGINGFACE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    seen: list[dict] = []

    def run(argv, **kwargs):
        seen.append(kwargs["env"])
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(release_simulation.subprocess, "run", run)

    release_simulation._run_in_environment(["uv"], timeout=1.0)

    assert seen[0]["HF_TOKEN"] == expected


def test_the_sample_keeps_object_columns_of_a_fixed_format_file(tmp_path) -> None:
    """The US writer stores a nullable Boolean with missing values as an
    object column in the fixed format; the sample keeps it as the model
    reads it."""
    source, sample = tmp_path / "us.h5", tmp_path / "sample.h5"
    _us_like_file(source)
    with pd.HDFStore(source, mode="a") as store:
        household = store["household"]
        household["is_homeowner"] = [True, None, False] * 3 + [None]
        store.put("household", household, format="fixed")

    release_simulation_script.write_sample(
        source, sample, households=10, seed=release_simulation.SAMPLE_SEED
    )

    with pd.HDFStore(sample, mode="r") as store:
        values = store["household"]["is_homeowner"].tolist()
    assert sorted(values, key=repr) == sorted(
        [True, None, False] * 3 + [None], key=repr
    )


def test_a_passing_simulation_says_its_totals_on_one_line(
    tmp_path, monkeypatch
) -> None:
    plan = _us_plan()
    dataset = tmp_path / US_DATASET
    dataset.write_bytes(b"h5")
    _runner(monkeypatch, outputs=_passing_outputs(plan))

    summary = release_simulation.simulate(
        plan, {US_DATASET: dataset}, uv="uv"
    ).summary()

    assert "\n" not in summary
    assert "2,000 of 345,942 households" in summary
    assert "policyengine-us 2.145.3" in summary
    assert "household_net_income" in summary


def test_a_refused_simulation_names_no_option_that_skips_it() -> None:
    refusal = release_simulation.SimulationRefusedError(
        release_simulation.SimulationReport(
            status="refused",
            reason=f"{US_DATASET}: income_tax has a zero or negative total (0)",
        )
    )

    assert "Nothing was handed over" in str(refusal)
    assert "skip" not in str(refusal)


@pytest.mark.publication_checks
def test_a_missing_uv_names_no_option_that_skips_the_simulation(monkeypatch) -> None:
    monkeypatch.delenv("UV", raising=False)
    monkeypatch.setattr(release_simulation.shutil, "which", lambda _name: None)

    with pytest.raises(ValueError, match="install uv") as refusal:
        release_simulation.find_uv()

    assert "skip" not in str(refusal.value)


def test_the_check_after_promotion_reads_which_build_load_returned(
    monkeypatch,
) -> None:
    calls: list[list[str]] = []

    def run(argv, *, timeout):
        calls.append(list(argv))
        output = Path(argv[argv.index("--output") + 1])
        output.write_text(
            json.dumps({"release": US_NATIONAL, "build": BUILD, "error": None})
        )
        return release_simulation.CommandResult(exit_code=0, stderr="")

    monkeypatch.setattr(release_simulation, "_run_in_environment", run)

    loaded = release_simulation.loaded_build(
        _us_plan().environment, country="us", year=2024, variant="compact", uv="uv"
    )

    assert loaded == BUILD
    [argv] = calls
    script_arguments = argv[argv.index(str(release_simulation.SCRIPT)) + 1 :]
    assert script_arguments[0] == "load"
    assert script_arguments[script_arguments.index("--year") + 1] == "2024"
    assert script_arguments[script_arguments.index("--variant") + 1] == "compact"


# --- The sample, inside the environment -------------------------------------


def _uk_like_file(path: Path, households: int = 10) -> None:
    """A UK-shaped H5: table-format entities, a stored year and root metadata."""
    household_ids = np.arange(100, 100 + households)
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "household_weight": np.linspace(100.0, 1_000.0, households),
        }
    )
    person = pd.DataFrame(
        {
            "person_id": np.arange(2 * households),
            "person_household_id": np.repeat(household_ids, 2),
            "person_benunit_id": np.repeat(household_ids * 10, 2),
            "employment_income": np.arange(2 * households, dtype=float),
        }
    )
    benunit = pd.DataFrame({"benunit_id": household_ids * 10})
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", person, format="table", data_columns=True)
        store.put("benunit", benunit, format="table", data_columns=True)
        store.put("household", household, format="table", data_columns=True)
        store.put("time_period", pd.Series(["2025"]))
    with h5py.File(path, mode="r+") as file:
        file.attrs["energy_price_basis"] = json.dumps({"basis": "ofgem"})
        file.create_dataset("isa_metadata", data=np.arange(3))


def _us_like_file(path: Path, households: int = 10) -> None:
    """A US-shaped H5 in the fixed format the local-area builds write."""
    household_ids = np.arange(1, households + 1)
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "household_weight": np.full(households, 50.0),
        }
    )
    person = pd.DataFrame(
        {
            "person_id": np.arange(households),
            "person_household_id": household_ids,
            "person_tax_unit_id": household_ids + 1_000,
            "person_weight": np.full(households, 50.0),
        }
    )
    tax_unit = pd.DataFrame({"tax_unit_id": household_ids + 1_000})
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", person, format="fixed")
        store.put("household", household, format="fixed")
        store.put("tax_unit", tax_unit, format="fixed")
        store.put("_time_period", pd.Series([2024]), format="table")


def test_the_sample_keeps_whole_households_and_their_benefit_units(
    tmp_path,
) -> None:
    source, sample = tmp_path / "uk.h5", tmp_path / "sample.h5"
    _uk_like_file(source)

    description = release_simulation_script.write_sample(
        source, sample, households=3, seed=release_simulation.SAMPLE_SEED
    )

    with pd.HDFStore(sample, mode="r") as store:
        household, person, benunit = (
            store["household"],
            store["person"],
            store["benunit"],
        )
    assert len(household) == 3
    assert set(person["person_household_id"]) == set(household["household_id"])
    assert len(person) == 6
    assert set(benunit["benunit_id"]) == set(person["person_benunit_id"])
    assert description["households"] == {"in_file": 10, "sampled": 3}


def test_the_sample_weights_add_up_to_the_files_total_weight(tmp_path) -> None:
    source, sample = tmp_path / "uk.h5", tmp_path / "sample.h5"
    _uk_like_file(source)

    release_simulation_script.write_sample(
        source, sample, households=3, seed=release_simulation.SAMPLE_SEED
    )

    with pd.HDFStore(source, mode="r") as store:
        file_total = store["household"]["household_weight"].sum()
    with pd.HDFStore(sample, mode="r") as store:
        sample_total = store["household"]["household_weight"].sum()
    assert sample_total == pytest.approx(file_total)


def test_the_sample_scales_every_weight_column_by_the_same_factor(tmp_path) -> None:
    source, sample = tmp_path / "us.h5", tmp_path / "sample.h5"
    _us_like_file(source)

    description = release_simulation_script.write_sample(
        source, sample, households=4, seed=release_simulation.SAMPLE_SEED
    )

    with pd.HDFStore(sample, mode="r") as store:
        person_weights = store["person"]["person_weight"]
    assert description["weight_scale"] == pytest.approx(10 / 4)
    assert person_weights.tolist() == pytest.approx([50.0 * 10 / 4] * 4)


def test_the_sample_keeps_the_stored_year_metadata_and_each_tables_format(
    tmp_path,
) -> None:
    source, sample = tmp_path / "uk.h5", tmp_path / "sample.h5"
    _uk_like_file(source)

    release_simulation_script.write_sample(
        source, sample, households=3, seed=release_simulation.SAMPLE_SEED
    )

    with pd.HDFStore(sample, mode="r") as store:
        assert store["time_period"].tolist() == ["2025"]
        assert store.get_storer("person").is_table
    with h5py.File(sample, mode="r") as file:
        assert json.loads(file.attrs["energy_price_basis"]) == {"basis": "ofgem"}
        assert file["isa_metadata"][()].tolist() == [0, 1, 2]


def test_the_sample_keeps_the_fixed_format_of_a_local_area_file(tmp_path) -> None:
    source, sample = tmp_path / "us.h5", tmp_path / "sample.h5"
    _us_like_file(source)

    release_simulation_script.write_sample(
        source, sample, households=4, seed=release_simulation.SAMPLE_SEED
    )

    with pd.HDFStore(sample, mode="r") as store:
        assert not store.get_storer("person").is_table
        assert len(store["tax_unit"]) == 4


def test_the_same_file_gives_the_same_sample(tmp_path) -> None:
    source = tmp_path / "uk.h5"
    _uk_like_file(source, households=50)
    first, second = tmp_path / "first.h5", tmp_path / "second.h5"

    for sample in (first, second):
        release_simulation_script.write_sample(
            source, sample, households=5, seed=release_simulation.SAMPLE_SEED
        )

    with pd.HDFStore(first, mode="r") as one, pd.HDFStore(second, mode="r") as two:
        assert one["household"]["household_id"].tolist() == (
            two["household"]["household_id"].tolist()
        )


def test_a_file_with_fewer_households_than_the_sample_is_used_whole(
    tmp_path,
) -> None:
    source, sample = tmp_path / "uk.h5", tmp_path / "sample.h5"
    _uk_like_file(source, households=4)

    description = release_simulation_script.write_sample(
        source, sample, households=2_000, seed=release_simulation.SAMPLE_SEED
    )

    assert description["households"] == {"in_file": 4, "sampled": 4}
    assert description["weight_scale"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("make_file", "year"), [(_uk_like_file, 2025), (_us_like_file, 2024)]
)
def test_the_year_is_the_one_the_file_stores(tmp_path, make_file, year) -> None:
    source = tmp_path / "data.h5"
    make_file(source)

    assert release_simulation_script.stored_year(source) == year


# --- Python's recursion limit, inside the environment -----------------------


@pytest.fixture
def default_recursion_limit():
    """Python's default limit, whatever the test session runs with."""
    before = sys.getrecursionlimit()
    sys.setrecursionlimit(1_000)
    yield 1_000
    sys.setrecursionlimit(before)


def _simulate_with_stand_in(
    monkeypatch,
    tmp_path,
    country: str,
    *,
    depth: int,
    import_limit: int | None = None,
    setup_error: Exception | None = None,
) -> tuple[dict, int]:
    """The script's result for a model whose totals need ``depth`` nested
    calls, and the recursion limit while that model was being set up.

    ``import_limit`` is the recursion limit the model sets when imported, and
    ``setup_error`` what its setup raises.
    """
    limits_in_setup: list[int] = []

    def nested(calls: int) -> float:
        return 1.0 if calls <= 1 else nested(calls - 1)

    class Microsimulation:
        def __init__(self, dataset) -> None:
            assert Path(dataset.file_path).is_file()
            limits_in_setup.append(sys.getrecursionlimit())
            if setup_error is not None:
                raise setup_error

        def calculate(self, variable: str, period: int) -> pd.Series:
            return pd.Series([nested(depth)])

    def attribute(name: str):
        if name != "Microsimulation":
            raise AttributeError(name)
        if import_limit is not None:
            sys.setrecursionlimit(import_limit)
        return Microsimulation

    package = {"us": "policyengine_us", "uk": "policyengine_uk"}[country]
    dataset_class = {"us": "USSingleYearDataset", "uk": "UKSingleYearDataset"}[country]
    model, data = ModuleType(package), ModuleType(f"{package}.data")
    model.__getattr__ = attribute
    setattr(data, dataset_class, lambda file_path: SimpleNamespace(file_path=file_path))
    monkeypatch.setitem(sys.modules, package, model)
    monkeypatch.setitem(sys.modules, f"{package}.data", data)
    monkeypatch.setattr(release_simulation_script, "version", lambda name: "0.0.0")

    source, output = tmp_path / "data.h5", tmp_path / "result.json"
    {"us": _us_like_file, "uk": _uk_like_file}[country](source)
    release_simulation_script.main(
        [
            "simulate",
            "--country",
            country,
            "--dataset",
            str(source),
            "--outputs",
            "household_net_income",
            "--households",
            "5",
            "--seed",
            "0",
            "--output",
            str(output),
        ]
    )
    (limit_in_setup,) = limits_in_setup
    return json.loads(output.read_text()), limit_in_setup


def test_a_us_calculation_deeper_than_pythons_default_limit_runs(
    tmp_path, monkeypatch, default_recursion_limit
) -> None:
    result, limit_in_setup = _simulate_with_stand_in(
        monkeypatch, tmp_path, "us", depth=1_100
    )

    assert limit_in_setup == 3_000
    assert result["error"] is None
    assert result["outputs"]["household_net_income"] == {
        "total": 1.0,
        "missing": 0,
        "error": None,
    }
    assert result["recursion_limit"] == {
        "after_import": default_recursion_limit,
        "used": 3_000,
    }


def test_a_higher_limit_that_the_us_model_sets_stays(
    tmp_path, monkeypatch, default_recursion_limit
) -> None:
    result, limit_in_setup = _simulate_with_stand_in(
        monkeypatch, tmp_path, "us", depth=10, import_limit=5_000
    )

    assert limit_in_setup == 5_000
    assert result["error"] is None
    assert result["recursion_limit"] == {"after_import": 5_000, "used": 5_000}
    assert sys.getrecursionlimit() == 5_000


def test_a_uk_simulation_keeps_the_recursion_limit_it_finds(
    tmp_path, monkeypatch, default_recursion_limit
) -> None:
    result, limit_in_setup = _simulate_with_stand_in(
        monkeypatch, tmp_path, "uk", depth=10
    )

    assert limit_in_setup == default_recursion_limit
    assert result["error"] is None
    assert "recursion_limit" not in result
    assert sys.getrecursionlimit() == default_recursion_limit


def test_a_us_model_that_fails_in_setup_still_reports_its_limits(
    tmp_path, monkeypatch, default_recursion_limit
) -> None:
    result, _ = _simulate_with_stand_in(
        monkeypatch,
        tmp_path,
        "us",
        depth=10,
        import_limit=1_555,
        setup_error=ValueError("no such column"),
    )

    assert result == {
        "recursion_limit": {"after_import": 1_555, "used": 3_000},
        "error": "ValueError: no such column",
        "error_kind": "refused",
    }
