"""The registered US Modal build programs start the emitter and report to it.

``tools/build_us_acs_local_release.py``, ``tools/build_us_puf_support_base.py``
and the preserved ACS staging builder behind
``tools/build_us_acs_multispine_base.py`` each open one telemetry run
(``microcosm.build.program_telemetry``) after parsing their arguments. Their
work is replaced here by stand-ins that record what ran; the shared fixture's
in-memory emitter records what they report. The tests of an emitter that
cannot be used put the adapter's own start back and name a missing emitter
command, so no test runs a real emitter.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import signal
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from microcosm_emitter_interface import client as interface_client
from microcosm_emitter_interface import launcher as interface_launcher

from microcosm.build.stage_resource_use import FIGURE_NAMES
from microcosm.build.telemetry_emitter import (
    LocalTelemetryEmitter,
    TelemetryRequiredError,
)
from test_support.microcosm_build.telemetry import ADAPTER_START
from test_support.microcosm_build.us_base_step_processes import (
    replace_step_processes,
    report_steps,
)
from test_support.paths import paths_for

_TOOLS = paths_for("microcosm-build").repository / "tools"
#: The interface's own startup, captured before the shared fixture forbids it.
INTERFACE_START_EMITTER = interface_launcher.start_emitter
RUN_ID_VARIABLE = "MICROCOSM_TELEMETRY_RUN_ID"
PARENT_PID_VARIABLE = "MICROCOSM_TELEMETRY_PARENT_PID"
ACS_RELEASE_STAGES = ("materialize", "calibrate", "qa", "finalize", "package")
ACS_STAGING_STEPS = (
    "load_donor",
    "fetch_acs_sources",
    "build_multispine",
    "local_inputs",
    "audit_inputs",
    "export",
)


@functools.cache
def _tool(file_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        file_name.removesuffix(".py"), _TOOLS / file_name
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _acs_release() -> ModuleType:
    return _tool("build_us_acs_local_release.py")


def _puf_support_base() -> ModuleType:
    return _tool("build_us_puf_support_base.py")


def _acs_staging_builder() -> ModuleType:
    """The preserved builder the multispine command's shim runs."""
    return _tool("build_us_acs_multispine_base.py")._legacy


def _event_summary(emitter) -> list[tuple[str, str | None, str]]:
    return [
        (event["event_type"], event["stage_id"], event["status"])
        for event in emitter.events
    ]


def _step_end(emitter, step: str, status: str) -> dict:
    """The one event that ended ``step`` with ``status``."""
    [ended] = [
        event
        for event in emitter.events
        if event["event_type"] == "stage"
        and event["stage_id"] == step
        and event["status"] == status
    ]
    return ended


def _arrange_unusable_emitter(monkeypatch, tmp_path: Path) -> None:
    """The adapter's own start, looking for an emitter command that is missing."""

    monkeypatch.setattr(LocalTelemetryEmitter, "start", classmethod(ADAPTER_START))
    monkeypatch.setattr(interface_client, "start_emitter", INTERFACE_START_EMITTER)
    monkeypatch.setenv(
        "MICROCOSM_EMITTER_COMMAND", str(tmp_path / "missing" / "microcosm-emitter")
    )


# --------------------------------------------------------------------------- #
# Each program, with its work replaced by stand-ins that record what ran       #
# --------------------------------------------------------------------------- #


def _passes(*arguments, **options) -> None:
    """A stand-in for a check or setting that passes."""


def _run_acs_release(
    monkeypatch, tmp_path: Path, stages: tuple[str, ...] = ACS_RELEASE_STAGES
) -> tuple[Callable[[], object], list]:
    module = _acs_release()
    ran: list[str] = []
    # sample_fraction: the parser's default, a full-size run; the staging
    # file has no summary, so no household cap.
    args = SimpleNamespace(
        stages=list(stages),
        checkpoint_dir=tmp_path / "checkpoints",
        hh_chunk=40_000,
        sample_fraction=1.0,
        staging_h5=tmp_path / "staging.h5",
        staging_summary=None,
    )
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    for stage in ACS_RELEASE_STAGES:
        monkeypatch.setattr(
            module,
            f"do_{stage}",
            lambda parsed, stage=stage, **options: ran.append(stage),
        )
    return (lambda: module.main([])), ran


def _run_puf_support_base_compatibility_path(
    monkeypatch, tmp_path: Path, household_limit: int | None = None
) -> tuple[Callable[[], object], list]:
    module = _puf_support_base()
    ran: list[str] = []
    args = SimpleNamespace(
        stage="all",
        checkpoint_dir=None,
        out=tmp_path / "base-out",
        asec_max_households=household_limit,
        ledger_facts=tmp_path / "consumer_facts.jsonl",
    )
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    # The feed check that starts a build has its own tests.
    monkeypatch.setattr(module, "_verify_puf_donor_aging_feed", lambda parsed: None)
    monkeypatch.setattr(module, "_run_all", lambda parsed: ran.append("all"))
    return (lambda: module.main([])), ran


def _run_acs_staging_builder(
    monkeypatch, tmp_path: Path, household_limit: int | None = None
) -> tuple[Callable[[], object], list]:
    module = _acs_staging_builder()
    ran: list[str] = []
    args = SimpleNamespace(
        out_h5=tmp_path / "staging" / "staging.h5",
        acs_student_rule=False,
        acs_own_children=False,
        summary=None,
        chunksize=100_000,
        max_households=household_limit,
    )
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)

    def build(parsed, telemetry) -> int:
        ran.append("build")
        return 0

    monkeypatch.setattr(module, "_build", build)
    return (lambda: module.main([])), ran


PROGRAMS = {
    "us_acs_local_release": _run_acs_release,
    "us_puf_support_base": _run_puf_support_base_compatibility_path,
    "us_acs_multispine_staging": _run_acs_staging_builder,
}


@pytest.mark.parametrize("pipeline", PROGRAMS)
def test_each_program_reports_under_the_run_its_starter_names(
    monkeypatch, tmp_path, fake_telemetry_emitters, pipeline: str
) -> None:
    run, ran = PROGRAMS[pipeline](monkeypatch, tmp_path)
    monkeypatch.setenv(RUN_ID_VARIABLE, "plan-run.all")
    run()
    assert ran
    [emitter] = fake_telemetry_emitters
    assert (
        emitter.run.run_id,
        emitter.run.candidate_id,
        emitter.run.country_code,
        emitter.run.pipeline,
        emitter.run.run_kind,
    ) == ("plan-run.all", "plan-run", "US", pipeline, "build")
    assert _event_summary(emitter)[-1] == ("run", "complete", "completed")
    assert not emitter.available


@pytest.mark.parametrize("pipeline", PROGRAMS)
def test_each_program_started_by_hand_makes_its_own_attempt_id(
    monkeypatch, tmp_path, fake_telemetry_emitters, pipeline: str
) -> None:
    run, _ran = PROGRAMS[pipeline](monkeypatch, tmp_path)
    run()
    [emitter] = fake_telemetry_emitters
    assert emitter.run.run_id.startswith(pipeline.replace("_", "-") + "-")
    assert emitter.run.candidate_id is None


@pytest.mark.parametrize("pipeline", PROGRAMS)
def test_each_program_that_must_send_telemetry_stops_before_any_work_without_an_emitter(
    monkeypatch, tmp_path, pipeline: str
) -> None:
    run, ran = PROGRAMS[pipeline](monkeypatch, tmp_path)
    _arrange_unusable_emitter(monkeypatch, tmp_path)
    monkeypatch.setenv("MICROCOSM_TELEMETRY_REQUIRED", "1")
    with pytest.raises(TelemetryRequiredError):
        run()
    assert ran == []
    # Not even the release's checkpoint directory was made.
    assert not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize("required", ["0", None], ids=["opted-out", "unset"])
@pytest.mark.parametrize("pipeline", PROGRAMS)
def test_each_program_whose_plan_opts_out_runs_its_work_without_an_emitter(
    monkeypatch, capfd, tmp_path, pipeline: str, required: str | None
) -> None:
    # "0" is a plan's opt-out; unset is a workstation's default.
    run, ran = PROGRAMS[pipeline](monkeypatch, tmp_path)
    _arrange_unusable_emitter(monkeypatch, tmp_path)
    if required is None:
        monkeypatch.delenv("MICROCOSM_TELEMETRY_REQUIRED", raising=False)
    else:
        monkeypatch.setenv("MICROCOSM_TELEMETRY_REQUIRED", required)
    try:
        run()
    except TelemetryRequiredError as error:
        pytest.fail(f"the program stopped without an emitter: {error}")
    assert ran
    assert "command_not_found" in capfd.readouterr().err


# --------------------------------------------------------------------------- #
# Each program's resource plan (tracker task 1.8 · 4)                          #
# --------------------------------------------------------------------------- #

#: Where each program keeps its plans: the local-area release in its
#: checkpoint directory, for its package stage; the others beside their
#: summary, which their resume checks hash and so must not hold the plan.
PLAN_FILES = {
    "us_acs_local_release": Path("checkpoints") / "resource_plans.json",
    "us_puf_support_base": Path("base-out") / "resource_plan.json",
    "us_acs_multispine_staging": Path("staging") / "resource_plan.json",
}
STAGES_RUN = {
    "us_acs_local_release": list(ACS_RELEASE_STAGES),
    "us_puf_support_base": ["all"],
    "us_acs_multispine_staging": ["all"],
}
BATCH_SIZES = {
    "us_acs_local_release": {"option": "--hh-chunk", "value": 40_000},
    "us_puf_support_base": None,
    "us_acs_multispine_staging": {"option": "--chunksize", "value": 100_000},
}


@pytest.mark.parametrize("pipeline", PROGRAMS)
def test_each_program_sends_and_keeps_its_resource_plan(
    monkeypatch, tmp_path, fake_telemetry_emitters, pipeline: str
) -> None:
    run, _ran = PROGRAMS[pipeline](monkeypatch, tmp_path)
    monkeypatch.setenv(RUN_ID_VARIABLE, "plan-run.all")
    run()
    [emitter] = fake_telemetry_emitters
    plan = emitter.start_options.get("resource_plan")
    assert isinstance(plan, dict)
    assert plan["batch_size"] == BATCH_SIZES[pipeline]
    assert plan["memory_budget"]["source"] == "default"
    path = tmp_path / PLAN_FILES[pipeline]
    assert path.exists()
    document = json.loads(path.read_text())
    assert document["schema_version"] == 1
    [entry] = document["invocations"]
    assert entry["stages"] == STAGES_RUN[pipeline]
    assert entry["telemetry_run_id"] == "plan-run.all"
    assert entry["plan"] == plan


@pytest.mark.parametrize(
    ("pipeline", "option"),
    [
        ("us_puf_support_base", "--asec-max-households"),
        ("us_acs_multispine_staging", "--max-households"),
    ],
)
def test_a_household_limited_run_records_its_limit_in_its_plan(
    monkeypatch, tmp_path, fake_telemetry_emitters, pipeline: str, option: str
) -> None:
    """Tracker task 2.6 · 1: the per-stage cost model leaves out a smoke run
    capped at a number of households, so the run's plan says it is one."""
    run, _ran = PROGRAMS[pipeline](monkeypatch, tmp_path, household_limit=1_000)
    monkeypatch.setenv(RUN_ID_VARIABLE, "limited-run.all")
    run()
    [emitter] = fake_telemetry_emitters
    plan = emitter.start_options.get("resource_plan")
    assert isinstance(plan, dict)
    assert plan.get("household_limit") == {"option": option, "households": 1_000}


def test_the_acs_local_release_keeps_each_invocation_s_plan_for_package(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    """Stages run in separate invocations, on machines of their own, each
    keep their plan in the checkpoint directory (Anthony, 3 December: "Save
    and collect"); a stage run again keeps only its latest plan."""
    for stages in (
        ("materialize", "calibrate"),
        ("calibrate",),
        ("qa", "finalize", "package"),
    ):
        run, _ran = _run_acs_release(monkeypatch, tmp_path, stages=stages)
        run()
    path = tmp_path / PLAN_FILES["us_acs_local_release"]
    assert path.exists()
    entries = json.loads(path.read_text())["invocations"]
    assert [entry["stages"] for entry in entries] == [
        ["materialize"],
        ["calibrate"],
        ["qa", "finalize", "package"],
    ]
    assert [entry["telemetry_run_id"] for entry in entries] == [
        emitter.run.run_id for emitter in fake_telemetry_emitters
    ]


def test_a_base_child_stage_leaves_the_plan_to_its_parent(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _puf_support_base()
    run, _ran = _run_puf_support_base_compatibility_path(monkeypatch, tmp_path)
    dispatched: list[object] = []
    monkeypatch.setattr(
        module, "_dispatch", lambda args, telemetry: dispatched.append(telemetry)
    )
    monkeypatch.setenv(PARENT_PID_VARIABLE, str(os.getppid()))
    run()
    assert dispatched == [None]
    assert fake_telemetry_emitters == []
    assert not (tmp_path / PLAN_FILES["us_puf_support_base"]).exists()


def test_a_refused_local_area_stage_keeps_the_plan_of_the_run_that_finished_it(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    """A stage's plan is the one of the invocation that finished it: a later
    invocation refused by the stage's own checks takes nothing (review round
    1 of tracker task 1.8 · 4)."""
    module = _acs_release()
    run, _ran = _run_acs_release(
        monkeypatch, tmp_path, stages=("materialize", "calibrate")
    )
    run()
    run_again, _ran = _run_acs_release(monkeypatch, tmp_path, stages=("calibrate",))

    def refuse(parsed) -> None:
        raise SystemExit("calibrate refused its inputs")

    monkeypatch.setattr(module, "do_calibrate", refuse)
    with pytest.raises(SystemExit, match="refused"):
        run_again()
    path = tmp_path / PLAN_FILES["us_acs_local_release"]
    entries = json.loads(path.read_text())["invocations"]
    assert [(entry["telemetry_run_id"], entry["stages"]) for entry in entries] == [
        (fake_telemetry_emitters[0].run.run_id, ["materialize", "calibrate"])
    ]


def test_the_package_stage_writes_its_own_plan_with_the_others(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    """The package stage's manifests hold its own plan, which it is handed;
    the plans file takes the stage only once it returns (review round 2 of
    tracker task 1.8 · 4)."""
    module = _acs_release()
    run, _ran = _run_acs_release(monkeypatch, tmp_path, stages=("finalize", "package"))
    path = tmp_path / PLAN_FILES["us_acs_local_release"]
    handed: list[object] = []
    on_file: list[list[str]] = []

    def package(parsed, **options) -> None:
        handed.append(options.get("resource_plans"))
        on_file.append(
            [
                stage
                for entry in json.loads(path.read_text())["invocations"]
                for stage in entry["stages"]
            ]
        )

    monkeypatch.setattr(module, "do_package", package)
    run()
    [entries] = handed
    [emitter] = fake_telemetry_emitters
    assert entries is not None
    assert [(entry["telemetry_run_id"], entry["stages"]) for entry in entries] == [
        (emitter.run.run_id, ["finalize", "package"])
    ]
    assert on_file == [["finalize"]]
    final = json.loads(path.read_text())["invocations"]
    assert [entry["stages"] for entry in final] == [["finalize", "package"]]


def test_a_refused_package_stage_takes_nothing_from_the_run_that_packaged(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _acs_release()
    run, _ran = _run_acs_release(monkeypatch, tmp_path)
    run()
    run_again, _ran = _run_acs_release(monkeypatch, tmp_path, stages=("package",))

    def refuse(parsed, **options) -> None:
        raise SystemExit("the release directory already exists")

    monkeypatch.setattr(module, "do_package", refuse)
    with pytest.raises(SystemExit, match="already exists"):
        run_again()
    path = tmp_path / PLAN_FILES["us_acs_local_release"]
    entries = json.loads(path.read_text())["invocations"]
    assert [(entry["telemetry_run_id"], entry["stages"]) for entry in entries] == [
        (fake_telemetry_emitters[0].run.run_id, list(ACS_RELEASE_STAGES))
    ]


def _write_finished_steps(checkpoints: Path, steps: list[str]) -> None:
    """The steps the base's checkpoint run context lists as finished."""
    checkpoints.mkdir(parents=True, exist_ok=True)
    (checkpoints / "stage_run_context.json").write_text(
        json.dumps({"completed": steps})
    )


def test_each_base_run_keeps_the_plan_of_the_steps_it_finished(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    """A resumed ``--stage all`` run skips the steps an earlier run finished,
    so each run's entry lists the steps it added to the checkpoint run
    context, a failed run's included, and a refused run adds none (review
    round 1 of tracker task 1.8 · 4)."""
    module = _puf_support_base()
    checkpoints = tmp_path / "checkpoints"
    args = SimpleNamespace(
        stage="all",
        checkpoint_dir=checkpoints,
        out=tmp_path / "base-out",
        asec_max_households=None,
    )
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    # A step finished before plans were recorded.
    _write_finished_steps(checkpoints, ["source_construction"])
    outcomes = iter(
        [
            (["source_construction", "acs_enrichment", "puf_imputation"], None),
            (
                [
                    "source_construction",
                    "acs_enrichment",
                    "puf_imputation",
                    "household_location",
                ],
                SystemExit("Checkpointed stage 'final_export' failed"),
            ),
            (None, SystemExit("ASEC source digests differ")),
        ]
    )

    def dispatch(parsed, telemetry) -> None:
        finished, error = next(outcomes)
        if finished is not None:
            _write_finished_steps(checkpoints, finished)
        if error is not None:
            raise error

    monkeypatch.setattr(module, "_dispatch", dispatch)
    module.main([])
    for _attempt in range(2):
        with pytest.raises(SystemExit):
            module.main([])
    path = tmp_path / PLAN_FILES["us_puf_support_base"]
    entries = json.loads(path.read_text())["invocations"]
    assert [(entry["telemetry_run_id"], entry["stages"]) for entry in entries] == [
        (fake_telemetry_emitters[0].run.run_id, ["acs_enrichment", "puf_imputation"]),
        (fake_telemetry_emitters[1].run.run_id, ["household_location"]),
    ]


def test_a_new_base_build_replaces_the_earlier_build_s_entries(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    """A run that starts with nothing finished, in a new checkpoint
    directory or on the compatibility path, builds anew: once it finishes a
    step, the entries of the build before it go. One refused before any step
    leaves them (review round 2 of tracker task 1.8 · 4)."""
    module = _puf_support_base()
    out = tmp_path / "base-out"
    runs = iter(
        [
            (tmp_path / "first", ["source_construction", "acs_enrichment"], None),
            (None, None, None),
            (tmp_path / "second", ["source_construction"], None),
            (tmp_path / "third", None, SystemExit("ASEC source digests differ")),
        ]
    )
    current: dict[str, object] = {}

    def parse(argv):
        checkpoints, finished, error = next(runs)
        current.update(checkpoints=checkpoints, finished=finished, error=error)
        return SimpleNamespace(
            stage="all", checkpoint_dir=checkpoints, out=out, asec_max_households=None
        )

    def dispatch(parsed, telemetry) -> None:
        if current["finished"] is not None:
            _write_finished_steps(current["checkpoints"], current["finished"])
        if current["error"] is not None:
            raise current["error"]

    monkeypatch.setattr(module, "_parse_args", parse)
    monkeypatch.setattr(module, "_dispatch", dispatch)
    path = out / "resource_plan.json"
    module.main([])
    module.main([])
    assert [
        entry["stages"] for entry in json.loads(path.read_text())["invocations"]
    ] == [["all"]]
    module.main([])
    with pytest.raises(SystemExit, match="digests"):
        module.main([])
    entries = json.loads(path.read_text())["invocations"]
    assert [(entry["telemetry_run_id"], entry["stages"]) for entry in entries] == [
        (fake_telemetry_emitters[2].run.run_id, ["source_construction"])
    ]


def test_a_base_compatibility_run_that_fails_records_no_plan(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _puf_support_base()
    run, _ran = _run_puf_support_base_compatibility_path(monkeypatch, tmp_path)

    def fail(parsed) -> None:
        raise RuntimeError("export failed")

    monkeypatch.setattr(module, "_run_all", fail)
    with pytest.raises(RuntimeError, match="export failed"):
        run()
    assert not (tmp_path / PLAN_FILES["us_puf_support_base"]).exists()


def test_a_refused_acs_staging_run_records_no_plan(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _acs_staging_builder()
    run, _ran = _run_acs_staging_builder(monkeypatch, tmp_path)

    def refuse(parsed, telemetry) -> int:
        raise SystemExit("--out-h5 must end with .h5")

    monkeypatch.setattr(module, "_build", refuse)
    with pytest.raises(SystemExit, match="out-h5"):
        run()
    assert not (tmp_path / PLAN_FILES["us_acs_multispine_staging"]).exists()


# --------------------------------------------------------------------------- #
# The ACS local release: one stage per stage it runs                          #
# --------------------------------------------------------------------------- #


def test_the_acs_local_release_records_each_stage_it_runs(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    run, ran = _run_acs_release(monkeypatch, tmp_path)
    assert run() == 0
    assert ran == list(ACS_RELEASE_STAGES)
    [emitter] = fake_telemetry_emitters
    assert _event_summary(emitter) == [
        *(
            (event_type, stage, status)
            for stage in ACS_RELEASE_STAGES
            for event_type, status in (("stage", "started"), ("stage", "completed"))
        ),
        ("run", "complete", "completed"),
    ]


def test_the_acs_local_release_records_the_stage_that_failed(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _acs_release()
    run, ran = _run_acs_release(monkeypatch, tmp_path)

    def diverge(parsed) -> None:
        raise RuntimeError("calibration diverged")

    monkeypatch.setattr(module, "do_calibrate", diverge)
    with pytest.raises(RuntimeError, match="calibration diverged"):
        run()
    assert ran == ["materialize"]
    [emitter] = fake_telemetry_emitters
    assert _event_summary(emitter) == [
        ("stage", "materialize", "started"),
        ("stage", "materialize", "completed"),
        ("stage", "calibrate", "started"),
        ("stage", "calibrate", "failed"),
        ("run", "failed", "failed"),
    ]
    assert emitter.events[-1]["details"]["error_type"] == "RuntimeError"
    # The memory samples are still written when a stage fails.
    assert (tmp_path / "checkpoints" / "rss_samples.json").is_file()


class UnhandledSigtermError(Exception):
    """The test's own SIGTERM handler ran: nothing in the program took the signal."""


def test_the_acs_local_release_records_a_budget_stop_as_a_termination(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _acs_release()
    run, ran = _run_acs_release(monkeypatch, tmp_path)

    def stopped_at_the_budget(parsed) -> None:
        # The runner's budget sends SIGTERM to the tool's process group.
        os.kill(os.getpid(), signal.SIGTERM)

    def reached_the_default(signum, frame) -> None:
        raise UnhandledSigtermError()

    monkeypatch.setattr(module, "do_calibrate", stopped_at_the_budget)
    previous = signal.signal(signal.SIGTERM, reached_the_default)
    try:
        with pytest.raises(BaseException) as raised:
            run()
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert isinstance(raised.value, SystemExit), repr(raised.value)
    assert raised.value.code == 128 + signal.SIGTERM
    assert ran == ["materialize"]
    [emitter] = fake_telemetry_emitters
    failure = emitter.events[-1]["details"]
    assert (failure["failed_during"], failure["failure_class"]) == (
        "calibrate",
        "terminated",
    )
    # The memory samples are still written.
    assert (tmp_path / "checkpoints" / "rss_samples.json").is_file()


def test_the_acs_local_release_records_only_the_stage_a_plan_names(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    run, ran = _run_acs_release(monkeypatch, tmp_path, stages=("qa",))
    run()
    assert ran == ["qa"]
    assert _event_summary(fake_telemetry_emitters[0]) == [
        ("stage", "qa", "started"),
        ("stage", "qa", "completed"),
        ("run", "complete", "completed"),
    ]


# --------------------------------------------------------------------------- #
# The PUF support base: the --stage all parent records its children           #
# --------------------------------------------------------------------------- #


def _arrange_staged_parent(
    monkeypatch, tmp_path: Path, *, failing_stage: str | None = None
) -> tuple[ModuleType, list[tuple[str, dict[str, str]]]]:
    """``--stage all`` with a checkpoint directory and stand-in children.

    The parent starts each step's child with ``subprocess.run``, except the
    one child for the 16 steps of ``ONE_PROCESS_STEPS``, which it starts
    with ``subprocess.Popen``; that stand-in reports each of its steps on
    the pipe the parent opened, as the real child does.
    """

    module = _puf_support_base()
    children: list[tuple[str, dict[str, str]]] = []
    args = SimpleNamespace(
        stage="all",
        checkpoint_dir=tmp_path / "checkpoints",
        out=tmp_path / "base-out",
        asec_max_households=None,
        ledger_facts=tmp_path / "consumer_facts.jsonl",
    )
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    # The feed check that starts a build has its own tests.
    monkeypatch.setattr(module, "_verify_puf_donor_aging_feed", lambda parsed: None)

    class FreshRuntime:
        def __init__(self, *runtime_args, **runtime_options) -> None:
            self.context = SimpleNamespace(completed=())

    monkeypatch.setattr(module, "StageRuntime", FreshRuntime)
    monkeypatch.setattr(module, "_stage_run_config", lambda parsed: {})
    monkeypatch.setattr(
        module, "_stage_cli_args", lambda parsed, stage: ["--stage", stage]
    )

    def run_child(command, *, check, env):
        stage = command[-1]
        children.append((stage, env))
        return SimpleNamespace(returncode=3 if stage == failing_stage else 0)

    class ChildForSeveralSteps:
        def __init__(self, command, *, env, pass_fds):
            stage = command[-1]
            children.append((stage, env))
            report_steps(module, stage, env, pass_fds)
            self.returncode = 3 if stage == failing_stage else 0

        def __enter__(self):
            return self

        def __exit__(self, *exc_info) -> bool:
            return False

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode

        def kill(self) -> None:
            raise AssertionError("the parent stopped its child")

    replace_step_processes(
        module, monkeypatch, run=run_child, popen=ChildForSeveralSteps
    )
    return module, children


def test_the_staged_puf_support_base_parent_records_each_child_stage(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module, children = _arrange_staged_parent(monkeypatch, tmp_path)
    monkeypatch.setenv(RUN_ID_VARIABLE, "route-a-base.all")
    module.main([])

    # One child per step, except one for the 16 of ONE_PROCESS_STEPS.
    assert [stage for stage, _env in children] == [
        stage
        for stage in module.PIPELINE_STEPS
        if stage not in module.ONE_PROCESS_STEPS[1:]
    ]
    # Each child is told its parent records its telemetry, and keeps the
    # parent's run ID and hash seed default.
    for _stage, env in children:
        assert env[PARENT_PID_VARIABLE] == str(os.getpid())
        assert env["PYTHONHASHSEED"] == os.environ.get("PYTHONHASHSEED", "0")
    [emitter] = fake_telemetry_emitters
    assert emitter.run.run_id == "route-a-base.all"
    assert _event_summary(emitter) == [
        *(
            ("stage", stage, status)
            for stage in module.PIPELINE_STEPS
            for status in ("started", "completed")
        ),
        ("run", "complete", "completed"),
    ]


def test_the_staged_puf_support_base_parent_records_a_failing_child(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _puf_support_base()
    first, failing = module.PIPELINE_STEPS[:2]
    module, children = _arrange_staged_parent(
        monkeypatch, tmp_path, failing_stage=failing
    )
    with pytest.raises(SystemExit, match="failed with exit code 3"):
        module.main([])

    assert [stage for stage, _env in children] == [first, failing]
    [emitter] = fake_telemetry_emitters
    assert _event_summary(emitter) == [
        ("stage", first, "started"),
        ("stage", first, "completed"),
        ("stage", failing, "started"),
        ("stage", failing, "failed"),
        ("run", "failed", "failed"),
    ]
    assert emitter.events[-1]["details"]["failed_during"] == failing


def _arrange_named_stage(monkeypatch, tmp_path: Path) -> tuple[ModuleType, list[str]]:
    module = _puf_support_base()
    ran: list[str] = []
    args = SimpleNamespace(
        stage="source_construction",
        checkpoint_dir=tmp_path / "cp",
        out=tmp_path / "base-out",
        asec_max_households=None,
    )
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    monkeypatch.setattr(
        module, "_run_configured_stage", lambda parsed: ran.append(parsed.stage)
    )
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    return module, ran


def test_a_child_stage_of_the_puf_support_base_starts_no_emitter(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module, ran = _arrange_named_stage(monkeypatch, tmp_path)
    monkeypatch.setenv(PARENT_PID_VARIABLE, str(os.getppid()))
    module.main([])
    assert ran == ["source_construction"]
    assert fake_telemetry_emitters == []


def test_a_puf_support_base_stage_run_by_hand_records_its_own_telemetry(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module, ran = _arrange_named_stage(monkeypatch, tmp_path)
    # A value left in the shell names no parent of this process.
    monkeypatch.setenv(PARENT_PID_VARIABLE, str(os.getpid()))
    module.main([])
    assert ran == ["source_construction"]
    [emitter] = fake_telemetry_emitters
    assert _event_summary(emitter) == [
        ("stage", "source_construction", "started"),
        ("stage", "source_construction", "completed"),
        ("run", "complete", "completed"),
    ]


def test_the_puf_support_base_compatibility_path_records_one_stage(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    run, ran = _run_puf_support_base_compatibility_path(monkeypatch, tmp_path)
    run()
    assert ran == ["all"]
    assert _event_summary(fake_telemetry_emitters[0]) == [
        ("stage", "all", "started"),
        ("stage", "all", "completed"),
        ("run", "complete", "completed"),
    ]


def test_a_puf_support_base_input_refusal_is_recorded_as_a_failure(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _puf_support_base()
    run, ran = _run_puf_support_base_compatibility_path(monkeypatch, tmp_path)

    def refuse(parsed) -> None:
        raise SystemExit("ASEC 2024 source failed digest verification.")

    monkeypatch.setattr(module, "_verify_asec_source_digests", refuse)
    with pytest.raises(SystemExit, match="digest verification"):
        run()
    assert ran == []
    [emitter] = fake_telemetry_emitters
    assert _event_summary(emitter)[-1] == ("run", "failed", "failed")


# --------------------------------------------------------------------------- #
# The ACS staging builder: one stage per main phase                           #
# --------------------------------------------------------------------------- #


def _stand_in_acs_staging_build(monkeypatch, tmp_path: Path) -> ModuleType:
    """The staging builder with each piece of its work replaced by a stand-in.

    Every check passes, and every step returns what the next one reads, so
    ``main`` runs all six steps and writes its summary to
    ``tmp_path / "staging.summary.json"``. A test replaces one stand-in to
    make that step fail.
    """

    module = _acs_staging_builder()
    args = SimpleNamespace(
        chunksize=100_000,
        summary=tmp_path / "staging.summary.json",
        out_h5=tmp_path / "staging.h5",
        source_manifest=None,
        base_h5=tmp_path / "base.h5",
        donor_release_manifest=tmp_path / "donor.json",
        donor_channel="asec",
        sipp_donor=None,
        period=2024,
        puma_ladder=tmp_path / "ladder.npz",
        inputs_dir=tmp_path / "acs-pums",
        # The parser's household-location defaults (#696).
        location_rule="legacy",
        location_seed=0,
        location_clones=1,
        block_ladder=None,
        # microcosm#454: the ESI premium is enforced by default.
        allow_esi_premium_gaps=False,
        # The parser's default: no default-valued donor column is allowed (#922).
        allow_default_donor_column=None,
        # The parser's default: no household limit.
        max_households=None,
        # The parser's default: the investment answer isn't split by person.
        own_investment=False,
        # The parser's defaults for the multispine build's own options.
        acs_share=0.5,
        hours_under15_policy=None,
        seed=0,
        n_estimators=32,
        max_targets_per_fit=8,
        geography_seed=0,
    )
    base = SimpleNamespace(weights_for=lambda unit: SimpleNamespace(total=1.0))
    pooled = SimpleNamespace(frame=object(), provenance={})
    passed_check = SimpleNamespace(name="check", passed=True, failures=(), details={})
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    # The real one asks for the core that the lock pins for the US engine.
    engine = {"policyengine_core": "1.2.3", "policyengine_us": None}
    monkeypatch.setattr(module, "_engine_versions", lambda: engine)
    monkeypatch.setattr(module, "_validate_artifact_paths", _passes)
    monkeypatch.setattr(
        module.acs_sources, "load_acs_source_manifest", lambda path: object()
    )
    monkeypatch.setattr(module, "_manifest_file", lambda override: tmp_path / "m")
    monkeypatch.setattr(module, "_sha256", lambda path: "0" * 64)
    monkeypatch.setattr(
        module, "_donor_release_identity", lambda manifest, base_sha256: {}
    )
    monkeypatch.setattr(module, "_load_base_frame", lambda path: base)
    for check in (
        "_require_benefit_participation_inputs",
        "_require_donor_spm_independence_role",
        "_require_immigration_donor",
        "_require_income_donor",
        "_require_snap_asset_donor",
        "_require_ssi_disability_donor",
        "_require_donor_work_experience",
        "_require_dense_donor_coverage",
        "_qualify_esi_premium_donor",
        "_require_puma_ladder_assignment",
        "_require_benefit_participation_transfer",
        "_require_pooled_spm_independence_role",
        "_write_dataset",
    ):
        monkeypatch.setattr(module, check, _passes)
    monkeypatch.setattr(module, "declared_acs_transfer_target_families", tuple)
    monkeypatch.setattr(
        module, "_load_ssi_disability_donor", lambda path, *, period: (None, {})
    )
    # microcosm#1720: the voluntary-filing donor reads the SIPP file the SSI
    # loader resolved, which the stand-in above does not name.
    monkeypatch.setattr(
        module, "_load_voluntary_filing_donor", lambda ssi_identity: (None, {})
    )
    # microcosm#1720: the tip, overtime and car-loan donor loaders would fetch.
    monkeypatch.setattr(module, "_load_obbba_input_donors", lambda args: {})
    monkeypatch.setattr(module, "_row_counts", lambda frame: {})
    monkeypatch.setattr(module, "load_us_puma_ladder", lambda path: None)
    monkeypatch.setattr(
        module.acs_sources,
        "fetch_acs_pums_sources",
        lambda inputs_dir, *, manifest: object(),
    )
    # The real decision asks the installed engine.
    monkeypatch.setattr(module, "_drop_acs_group_quarters_children", lambda: True)
    monkeypatch.setattr(
        module, "build_optional_acs_multispine", lambda base, source, **options: pooled
    )
    # Each reads one input and returns the record the summary keeps.
    for recording_step in (
        "_require_local_receipt_anchors",
        # microcosm#1023: the pooled frame's adult-nonrelative SPM units.
        "_require_local_spm_units",
        "_require_local_work_disability",
        "_require_local_income_transfer",
        "_require_local_dependent_income",
        "_require_local_farm_rent_holders",
        "_engine_input_null_audit",
        "_local_start_receipts",
        "_base_location_rule",
    ):
        monkeypatch.setattr(module, recording_step, lambda step_input: {})
    monkeypatch.setattr(
        module, "_require_acs_self_employment_identity", lambda frame: passed_check
    )
    monkeypatch.setattr(module, "_local_coverage_plan", lambda *, esi_premiums: {})
    monkeypatch.setattr(
        module,
        "_require_default_transfer_coverage",
        lambda *arguments, **options: {},
    )
    monkeypatch.setattr(module, "_audit_fits", lambda result: None)
    # Each reads the pooled result and the transfer plan, and returns the
    # record the summary keeps; microcosm#1712 added the SNAP asset one.
    for planned_check in (
        "_require_local_tax_scale_predictors",
        "_require_local_snap_asset_predictors",
    ):
        monkeypatch.setattr(module, planned_check, lambda result, *, plan: {})
    for frame_step in (
        "_with_local_immigration",
        "_with_local_ssi_disability",
        "_with_local_voluntary_filing",
    ):
        monkeypatch.setattr(module, frame_step, lambda result, **options: (result, {}))
    monkeypatch.setattr(
        module,
        "acs_local_hours_signal_gate",
        lambda frame, *, source_null_audit: passed_check,
    )
    monkeypatch.setattr(
        module, "_local_esi_premium_evidence", lambda result, **options: {}
    )
    monkeypatch.setattr(module, "_preflight_staging_export", lambda frame: 0)
    monkeypatch.setattr(
        module,
        "_build_summary",
        lambda **parts: {
            "orchestration": {},
            "reviewed_limitations": [],
            "engine_versions": engine,
        },
    )
    return module


def test_the_acs_staging_builder_records_its_phases_up_to_a_failure(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    module = _stand_in_acs_staging_build(monkeypatch, tmp_path)

    def fetch(*fetch_args, **fetch_options):
        raise OSError("archive unavailable")

    monkeypatch.setattr(module.acs_sources, "fetch_acs_pums_sources", fetch)
    with pytest.raises(OSError, match="archive unavailable"):
        module.main([])

    [emitter] = fake_telemetry_emitters
    assert emitter.run.pipeline == "us_acs_multispine_staging"
    assert _event_summary(emitter) == [
        ("stage", "load_donor", "started"),
        ("stage", "load_donor", "completed"),
        ("stage", "fetch_acs_sources", "started"),
        ("stage", "fetch_acs_sources", "failed"),
        ("run", "failed", "failed"),
    ]
    # Tracker task 3.1 · 1: the adapter ends each step itself, the failing
    # one too, so both ends carry the step's figures, and the failing step's
    # end keeps the failure's details.
    assert set(FIGURE_NAMES) <= set(
        _step_end(emitter, "load_donor", "completed")["details"]
    )
    failed = _step_end(emitter, "fetch_acs_sources", "failed")["details"]
    assert set(FIGURE_NAMES) <= set(failed)
    assert (failed["error_type"], failed["failed_during"]) == (
        "OSError",
        "fetch_acs_sources",
    )
    [run_failure] = [event for event in emitter.events if event["event_type"] == "run"]
    assert run_failure["details"]["failed_during"] == "fetch_acs_sources"


def test_each_acs_staging_step_s_end_carries_its_memory_and_cpu_figures(
    monkeypatch, tmp_path, fake_telemetry_emitters
) -> None:
    """Tracker task 3.1 · 1: the builder asks its telemetry adapter to record
    each step's memory footprint and CPU time, so the event that ends each of
    its six steps carries them, ``export`` too."""
    module = _stand_in_acs_staging_build(monkeypatch, tmp_path)

    assert module.main([]) == 0

    [emitter] = fake_telemetry_emitters
    assert emitter.start_options.get("record_stage_resources") is True
    assert _event_summary(emitter) == [
        *(
            ("stage", step, status)
            for step in ACS_STAGING_STEPS
            for status in ("started", "completed")
        ),
        ("run", "complete", "completed"),
    ]
    for step in ACS_STAGING_STEPS:
        ended = _step_end(emitter, step, "completed")
        assert set(FIGURE_NAMES) <= set(ended["details"]), step
