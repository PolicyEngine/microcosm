"""The resource plan a build command runs under (tracker tasks 1.8 · 4 and
3.2 · 1)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build import (
    host_resources,
    pool_planner,
    resource_plan,
    stage_cost_model,
)
from microcosm.build.stage_cost_model import read_stage_cost_model_document
from test_support.paths import paths_for

GIB = 2**30
TOOLS = paths_for("microcosm-build").repository / "tools"
THREAD_NAMES = (
    "MICROCOSM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
    "NUMEXPR_MAX_THREADS",
)
QRF_VARIABLES = ("POPULACE_FIT_N_JOBS", "POPULACE_FIT_PREDICT_WORKERS")


@pytest.fixture(autouse=True)
def _no_qrf_settings(monkeypatch) -> None:
    for name in QRF_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def _budget(environment: dict[str, str]) -> host_resources.ResourceBudget:
    return host_resources.resource_budget(
        environment, total_memory_bytes=32 * GIB, usable_cores=6
    )


def test_a_plan_records_the_machine_the_budget_and_where_each_setting_came_from(
    monkeypatch,
) -> None:
    # joblib.cpu_count() is at most LOKY_MAX_CPU_COUNT, so one on any machine.
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    environment = {
        "MICROCOSM_MEMORY_BUDGET": "24GiB",
        "MICROCOSM_MAX_CORES": "4",
        "MICROCOSM_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "LOKY_MAX_CPU_COUNT": "4",
    }
    # --memory-budget was given on the command line and copied into its
    # variable; MICROCOSM_MAX_CORES came from the environment alone.
    options = SimpleNamespace(memory_budget="24GiB", max_cores=None)
    plan = resource_plan.resource_plan(
        _budget(environment),
        options=options,
        environment=environment,
        batch_size=resource_plan.BatchSize("--hh-chunk", 40_000),
    )
    assert plan.get("schema_version") == 1
    assert plan["machine"] == {
        "total_memory_bytes": 32 * GIB,
        "memory_source": "given",
        "usable_cores": 6,
        "cores_source": "given",
    }
    assert plan["memory_budget"] == {
        "setting": "24GiB",
        "bytes": 24 * GIB,
        "source": "--memory-budget",
    }
    assert plan["max_cores"] == {"setting": 4, "source": "MICROCOSM_MAX_CORES"}
    assert plan["cores"] == 4
    assert plan["threads"] == {name: environment.get(name) for name in THREAD_NAMES}
    assert plan["batch_size"] == {"option": "--hh-chunk", "value": 40_000}
    # The QRF sizes its workers from joblib.cpu_count(), which
    # LOKY_MAX_CPU_COUNT limits.
    assert plan["qrf"] == {
        "POPULACE_FIT_N_JOBS": {"configured": None, "resolved": -1},
        "POPULACE_FIT_PREDICT_WORKERS": {
            "configured": None,
            "resolved": 1,
            "resolution": "joblib_cpu_count_fallback",
        },
    }
    assert "post_export_workers" not in plan


def test_a_plan_without_settings_records_the_defaults() -> None:
    plan = resource_plan.resource_plan(_budget({}), options=None, environment={})
    assert plan.get("memory_budget") == {
        "setting": "0.75",
        "bytes": 24 * GIB,
        "source": "default",
    }
    assert plan["max_cores"] == {"setting": None, "source": "default"}
    assert plan["cores"] == 6
    assert plan["threads"] == dict.fromkeys(THREAD_NAMES)
    assert plan["batch_size"] is None


def test_the_plan_records_a_qrf_override_and_a_setting_the_qrf_refuses(
    monkeypatch,
) -> None:
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "3")
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "2")
    plan = resource_plan.resource_plan(_budget({}), environment={})
    assert plan.get("qrf") == {
        "POPULACE_FIT_N_JOBS": {"configured": "2", "resolved": 2},
        "POPULACE_FIT_PREDICT_WORKERS": {
            "configured": "3",
            "resolved": 3,
            "resolution": "environment_override",
        },
    }
    # The plan never stops a build: the QRF refuses the setting when it runs.
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "zero")
    refused = resource_plan.resource_plan(_budget({}), environment={})["qrf"]
    assert set(refused) == {"error"}
    assert "POPULACE_FIT_N_JOBS" in refused["error"]


def test_a_plan_carries_the_post_export_workers_it_is_given() -> None:
    workers = {"mode": "serial", "chosen_by": "MICROCOSM_POST_EXPORT_WORKERS=serial"}
    plan = resource_plan.resource_plan(
        _budget({}), environment={}, post_export_workers=workers
    )
    assert plan.get("post_export_workers") == workers


def test_a_sample_runs_plan_records_its_sample_fraction_and_households() -> None:
    """Tracker task 2.6 · 1: the per-stage cost model keeps a run on a
    sample apart from full-size runs, so the run says that it is one."""
    plan = resource_plan.resource_plan(
        _budget({}),
        environment={},
        sample=resource_plan.SampleSize(fraction=0.05, households=17_646),
    )
    assert plan.get("sample") == {"fraction": 0.05, "households": 17_646}
    reduced = resource_plan.resource_plan(
        _budget({}), environment={}, sample=resource_plan.SampleSize(fraction=0.04)
    )
    assert reduced.get("sample") == {"fraction": 0.04, "households": None}
    # A full-size run records no sample, as every run before it did.
    assert "sample" not in resource_plan.resource_plan(_budget({}), environment={})


@pytest.mark.parametrize(
    ("fraction", "households"),
    [(1.0, None), (0.0, None), (1.5, None), (True, None), (0.05, -1), (0.05, 1.5)],
)
def test_a_sample_size_is_a_fraction_below_one_and_a_count(
    fraction, households
) -> None:
    with pytest.raises(ValueError):
        resource_plan.SampleSize(fraction=fraction, households=households)


def test_a_smoke_runs_plan_records_its_household_limit() -> None:
    """Tracker task 2.6 · 1: a run capped at a number of households is not a
    full build, so the per-stage cost model leaves it out; the run says that
    it is one, with the option that capped it."""
    plan = resource_plan.resource_plan(
        _budget({}),
        environment={},
        household_limit=resource_plan.HouseholdLimit("--asec-max-households", 1_000),
    )
    assert plan.get("household_limit") == {
        "option": "--asec-max-households",
        "households": 1_000,
    }
    assert "household_limit" not in resource_plan.resource_plan(
        _budget({}), environment={}
    )


@pytest.mark.parametrize("households", [True, 1.5, "1000", None])
def test_a_household_limit_is_a_whole_number(households) -> None:
    with pytest.raises(ValueError):
        resource_plan.HouseholdLimit("--max-households", households)


def test_a_household_build_s_plan_records_its_survey_years_and_copies() -> None:
    """Tracker task 3.2 · 1: the per-stage cost model keeps a UK build's
    figures apart by the survey years it reads and the copies it makes of
    each household, so the build's plan records both. A plan with a recipe
    has every field a US plan has."""
    without = resource_plan.resource_plan(_budget({}), environment={})
    plan = resource_plan.resource_plan(
        _budget({}),
        environment={},
        household_recipe=resource_plan.HouseholdRecipe(
            survey_years=3, household_copies=5
        ),
    )
    assert plan.get("household_recipe") == {"survey_years": 3, "household_copies": 5}
    assert "household_recipe" not in without
    assert {key: value for key, value in plan.items() if key != "household_recipe"} == (
        without
    )


@pytest.mark.parametrize(
    ("survey_years", "household_copies"),
    [(0, 1), (1, 0), (-1, 5), (True, 5), (3, True), (1.0, 5), (3, "5"), (None, 5)],
)
def test_a_household_recipe_is_two_whole_numbers_of_one_or_more(
    survey_years, household_copies
) -> None:
    with pytest.raises(ValueError):
        resource_plan.HouseholdRecipe(
            survey_years=survey_years, household_copies=household_copies
        )


def test_a_plan_built_in_a_new_process_loads_no_us_runtime_module() -> None:
    """Tracker task 3.2 · 1: so that the UK builds can record a plan too
    (tracker task 3.2 · 2), building a plan loads nothing from
    ``microcosm.build.us_runtime``, whose package
    loads the US worker identity and every module it names. The QRF's
    thread counts come from :mod:`microcosm.build.qrf_thread_controls`, as
    the worker binding's do."""
    script = textwrap.dedent(
        """
        import json
        import sys

        from microcosm.build import host_resources, resource_plan

        budget = host_resources.resource_budget(
            {}, total_memory_bytes=32 * 2**30, usable_cores=6
        )
        plan = resource_plan.resource_plan(budget, environment={})
        us_modules = sorted(
            name
            for name in sys.modules
            if name == "microcosm.build.us_runtime"
            or name.startswith("microcosm.build.us_runtime.")
        )
        print(json.dumps({"us_modules": us_modules, "qrf": plan["qrf"]}))
        """
    )
    environment = {
        name: value for name, value in os.environ.items() if name not in QRF_VARIABLES
    }
    # joblib.cpu_count() is at most LOKY_MAX_CPU_COUNT, so one on any machine.
    environment["LOKY_MAX_CPU_COUNT"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.splitlines()[-1])
    assert result["us_modules"] == []
    assert result["qrf"] == {
        "POPULACE_FIT_N_JOBS": {"configured": None, "resolved": -1},
        "POPULACE_FIT_PREDICT_WORKERS": {
            "configured": None,
            "resolved": 1,
            "resolution": "joblib_cpu_count_fallback",
        },
    }


def test_the_thread_variables_are_the_ones_the_build_commands_fill(
    monkeypatch,
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    specification = importlib.util.spec_from_file_location(
        "us_build_thread_environment_for_plan_test",
        TOOLS / "us_build_thread_environment.py",
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    assert resource_plan.THREAD_SETTING == module.THREAD_SETTING
    assert resource_plan.THREAD_VARIABLES == (
        *module.FILLED_VARIABLES,
        module.NUMEXPR_MAXIMUM_VARIABLE,
    )


def _unmeasured_model():
    """A cost model in which no run has measured post-export scoring, with a
    600-character reason for each batch band."""
    return read_stage_cost_model_document(
        {
            "kind": stage_cost_model.MODEL_KIND,
            "schema_version": stage_cost_model.SCHEMA_VERSION,
            "runs_kept": stage_cost_model.RUNS_KEPT,
            "entries": [
                {
                    "pipeline": "us_fiscal_refresh",
                    "run_kind": "certification",
                    "stage": "post_export_scoring",
                    "sample_fraction": 1.0,
                    "survey_years": None,
                    "household_copies": None,
                    "batch_band": band,
                    "pooled": True,
                    "unmeasured": "x" * 600,
                    "readings": [],
                }
                for band in stage_cost_model.BATCH_BANDS
            ],
        }
    )


def test_a_full_plan_fits_in_the_first_telemetry_event(monkeypatch) -> None:
    """The emitter keeps a first event's details within 8,192 bytes and drops
    nested objects first, so the plan, with the pooled-stage planner's own
    record of post-export scoring, stays within half of that. Each interim
    figure carries the model's reason it is unmeasured; the packaged model's
    are about 400 characters, and this model's are 600, so the bound holds
    whatever the packaged model holds."""
    for name in THREAD_NAMES:
        monkeypatch.setenv(name, "128")
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "128")
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "128")
    budget = host_resources.resource_budget(
        {"MICROCOSM_MEMORY_BUDGET": "1536.125GiB", "MICROCOSM_MAX_CORES": "128"},
        total_memory_bytes=2048 * GIB,
        usable_cores=256,
    )
    for setting in ("128", ""):
        workers = pool_planner.plan_pooled_stage(
            pool_planner.POST_EXPORT_SCORING,
            budget=budget,
            model=_unmeasured_model(),
            environment={"MICROCOSM_POST_EXPORT_WORKERS": setting},
            maximum_batch_size=2_000_000,
        )
        plan = resource_plan.resource_plan(
            budget,
            options=SimpleNamespace(memory_budget="1536.125GiB", max_cores="128"),
            batch_size=resource_plan.BatchSize(
                "--maximum-microsim-batch-size", 2_000_000
            ),
            post_export_workers=workers.record(),
        )
        assert len(json.dumps(plan, separators=(",", ":"))) <= 4_096


# --------------------------------------------------------------------------- #
# One entry per invocation                                                     #
# --------------------------------------------------------------------------- #


def _entry(stages, plan_label):
    return {
        "stages": list(stages),
        "started_at": f"{plan_label}-start",
        "telemetry_run_id": f"{plan_label}-run",
        "plan": {"label": plan_label},
    }


def test_each_stage_keeps_the_plan_of_the_invocation_that_ran_it_last() -> None:
    materialize = _entry(["materialize"], "first")
    calibrate = _entry(["calibrate"], "second")
    rerun = _entry(["materialize"], "third")
    entries = resource_plan.merged_invocations([materialize, calibrate], rerun)
    assert entries == [calibrate, rerun]
    # An invocation that ran two stages keeps the one no later run took.
    both = _entry(["materialize", "calibrate"], "first")
    assert resource_plan.merged_invocations([both], calibrate) == [
        {**both, "stages": ["materialize"]},
        calibrate,
    ]


def test_recording_an_invocation_writes_the_plans_file(tmp_path: Path) -> None:
    path = tmp_path / "checkpoints" / "resource_plans.json"
    assert resource_plan.read_invocation_plans(path) == []
    plan = {"schema_version": 1, "cores": 6}
    entries = resource_plan.record_invocation_plan(
        path,
        plan,
        stages=("materialize", "calibrate"),
        telemetry_run_id="route-a.local.materialize",
        started_at="2026-12-03T10:00:00+00:00",
    )
    expected = {
        "stages": ["materialize", "calibrate"],
        "started_at": "2026-12-03T10:00:00+00:00",
        "telemetry_run_id": "route-a.local.materialize",
        "plan": plan,
    }
    assert entries == [expected]
    assert json.loads(path.read_text()) == {
        "schema_version": 1,
        "invocations": [expected],
    }
    assert resource_plan.invocation_plans(entries) == {
        "schema_version": 1,
        "invocations": [expected],
    }
    later = resource_plan.record_invocation_plan(path, {"cores": 2}, stages=["package"])
    assert [entry["stages"] for entry in later] == [
        ["materialize", "calibrate"],
        ["package"],
    ]
    assert later[1]["telemetry_run_id"] is None
    assert later[1]["started_at"]
    assert resource_plan.read_invocation_plans(path) == later
    assert not list(path.parent.glob(".*.tmp"))


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        json.dumps({"schema_version": 2, "invocations": []}),
        json.dumps({"schema_version": 1, "invocations": [{"stages": "qa"}]}),
    ],
    ids=["not JSON", "a list", "another schema", "stages not a list"],
)
def test_a_damaged_plans_file_is_replaced_with_a_warning(
    tmp_path: Path, capsys, text: str
) -> None:
    path = tmp_path / "resource_plans.json"
    path.write_text(text)
    entries = resource_plan.record_invocation_plan(path, {"cores": 1}, stages=["qa"])
    assert [entry["stages"] for entry in entries] == [["qa"]]
    assert "replaced" in capsys.readouterr().err
    assert json.loads(path.read_text())["invocations"] == entries


def test_an_invocation_adds_each_stage_it_finishes_to_its_own_entry(
    tmp_path: Path,
) -> None:
    """An entry lists the stages its invocation finished, added as each one
    finishes (review round 1 of tracker task 1.8 · 4): a refused or failed
    stage takes no stage from the run that finished it."""
    path = tmp_path / "resource_plans.json"
    first = resource_plan.InvocationPlans(
        path,
        {"cores": 6},
        telemetry_run_id="first-run",
        started_at="2026-12-03T10:00:00+00:00",
    )
    first.add(["materialize"])
    first.add(["calibrate"])
    second = resource_plan.InvocationPlans(
        path,
        {"cores": 2},
        telemetry_run_id="first-run",
        started_at="2026-12-03T11:00:00+00:00",
    )
    second.add(["calibrate"])
    entries = resource_plan.read_invocation_plans(path)
    assert [
        (entry["started_at"], entry["stages"], entry["plan"]) for entry in entries
    ] == [
        ("2026-12-03T10:00:00+00:00", ["materialize"], {"cores": 6}),
        ("2026-12-03T11:00:00+00:00", ["calibrate"], {"cores": 2}),
    ]


def test_an_invocation_that_finishes_nothing_leaves_no_entry(tmp_path: Path) -> None:
    path = tmp_path / "resource_plans.json"
    resource_plan.InvocationPlans(path, {"cores": 6}).add([])
    assert not path.exists()


def test_a_plans_file_that_cannot_be_written_never_stops_the_build(
    tmp_path: Path, capsys
) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    resource_plan.InvocationPlans(blocker / "resource_plans.json", {"cores": 6}).add(
        ["qa"]
    )
    assert "could not be written" in capsys.readouterr().err


def test_a_new_build_replaces_the_entries_of_the_build_before_it(
    tmp_path: Path,
) -> None:
    """A base run that starts with nothing finished builds anew, so once it
    finishes a step the earlier build's entries no longer describe the
    outputs beside the file (review round 2 of tracker task 1.8 · 4)."""
    path = tmp_path / "resource_plan.json"
    earlier = resource_plan.InvocationPlans(
        path, {"cores": 6}, telemetry_run_id="earlier", started_at="1"
    )
    earlier.add(["source_construction", "acs_enrichment", "puf_imputation"])
    refused = resource_plan.InvocationPlans(
        path,
        {"cores": 4},
        telemetry_run_id="refused",
        started_at="2",
        replaces_earlier=True,
    )
    refused.add([])
    assert [
        entry["telemetry_run_id"] for entry in resource_plan.read_invocation_plans(path)
    ] == ["earlier"]
    anew = resource_plan.InvocationPlans(
        path,
        {"cores": 2},
        telemetry_run_id="anew",
        started_at="3",
        replaces_earlier=True,
    )
    anew.add(["source_construction"])
    anew.add(["acs_enrichment"])
    entries = resource_plan.read_invocation_plans(path)
    assert [(entry["telemetry_run_id"], entry["stages"]) for entry in entries] == [
        ("anew", ["source_construction", "acs_enrichment"])
    ]


def test_the_entries_after_a_stage_are_read_without_writing(tmp_path: Path) -> None:
    path = tmp_path / "resource_plans.json"
    finished = resource_plan.InvocationPlans(
        path, {"cores": 6}, telemetry_run_id="finished", started_at="1"
    )
    finished.add(["materialize", "package"])
    packaging = resource_plan.InvocationPlans(
        path, {"cores": 2}, telemetry_run_id="packaging", started_at="2"
    )
    before = path.read_text()
    entries = packaging.entries_after(["package"])
    assert [(entry["telemetry_run_id"], entry["stages"]) for entry in entries] == [
        ("finished", ["materialize"]),
        ("packaging", ["package"]),
    ]
    assert path.read_text() == before


def test_a_failed_rename_leaves_no_staged_file(tmp_path: Path, monkeypatch) -> None:
    def refuse(source, destination):
        raise OSError("no space left on device")

    monkeypatch.setattr(resource_plan.os, "replace", refuse)
    path = tmp_path / "resource_plans.json"
    with pytest.raises(OSError, match="no space"):
        resource_plan.record_invocation_plan(path, {"cores": 6}, stages=["qa"])
    assert list(tmp_path.iterdir()) == []


def test_a_plans_file_holding_a_non_finite_number_is_replaced(
    tmp_path: Path, capsys
) -> None:
    """Strict JSON only: a file another program wrote with NaN would make the
    next write refuse it, and the plan never stops a build (review round 3
    of tracker task 1.8 · 4)."""
    path = tmp_path / "resource_plans.json"
    path.write_text(
        '{"schema_version": 1, "invocations": '
        '[{"stages": ["qa"], "plan": {"cores": NaN}}]}'
    )
    try:
        resource_plan.InvocationPlans(path, {"cores": 6}).add(["calibrate"])
    except ValueError as error:
        pytest.fail(f"the plans file stopped the build: {error}")
    entries = resource_plan.read_invocation_plans(path)
    assert [entry["stages"] for entry in entries] == [["calibrate"]]
    assert "replaced" in capsys.readouterr().err


def test_an_interrupted_write_is_not_hidden_by_its_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    def interrupt(source, destination):
        raise KeyboardInterrupt

    def refuse_unlink(self, missing_ok=False):
        raise OSError("read-only file system")

    path = tmp_path / "resource_plans.json"
    with monkeypatch.context() as patched:
        patched.setattr(resource_plan.os, "replace", interrupt)
        patched.setattr(resource_plan.Path, "unlink", refuse_unlink)
        try:
            resource_plan.record_invocation_plan(path, {"cores": 6}, stages=["qa"])
        except KeyboardInterrupt:
            pass
        except OSError as error:
            pytest.fail(f"the cleanup's error hid the interrupt: {error}")
        else:
            pytest.fail("the interrupt did not propagate")
