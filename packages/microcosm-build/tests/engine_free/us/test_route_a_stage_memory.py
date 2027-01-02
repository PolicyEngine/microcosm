"""The free memory a Route A stage waits for (tracker task 2.6 · 4).

``tools/route_a/stage_memory.py`` tells the driver how much free memory a
stage waits for before it starts: a stage whose command runs a pooled stage
waits for that pool's parent and one worker as the pool planner
(``microcosm.build.pool_planner``) plans them, and every other stage waits for
none. It loads the planner, the budget and the cost model from the build
worktree's files, and plans every pooled stage a run will start, so the driver
refuses a run the planner would refuse before its first stage.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from collections.abc import Mapping
from pathlib import Path

import pytest

from microcosm.build.host_resources import resource_budget
from microcosm.build.pool_planner import (
    POST_EXPORT_SCORING,
    PooledStagePlan,
    plan_pooled_stage,
)
from microcosm.build.stage_cost_model import load_stage_cost_model
from test_support.microcosm_build.route_a_driver import ROUTE_A_TOOLS

GIB = 2**30
#: The checkout these tests run in, as the build worktree the command reads.
REPOSITORY = ROUTE_A_TOOLS.parents[1]
#: The build Mac's 128 GiB of memory and 18 cores, given as the Modal stage
#: runner's resource request, which the budget reads in place of this
#: machine's own figures, so the tests plan the same on any machine.
BUILD_MAC = {
    "MICROCOSM_MODAL_RESOURCES": json.dumps(
        {"class": "build-mac", "cpu": 18, "cpu_limit": None, "memory_mib": 128 * 1024}
    )
}
#: The stages that run no pooled stage today.
NO_POOLED_STAGE = (
    "prefetch",
    "sample",
    "base",
    "preflight-base",
    "release-dry-run",
    "release",
    "sparse-release-dry-run",
    "sparse-release",
    "probe-sample",
    "preflight-release",
    "verify",
    "stage-bundle",
    "upload",
    # The dense build's verification, staging and upload, and the US
    # local-area build's stages (tracker task 3.1 · 9).
    "dense-verify",
    "dense-stage-bundle",
    "dense-upload",
    "local-staging",
    "local-fills-check",
    "local-materialize",
    "local-calibrate",
    "local-qa",
    "local-finalize",
    "local-package",
    "local-verify",
    "local-stage-bundle",
    "local-upload",
)


def _stage_memory() -> types.ModuleType:
    specification = importlib.util.spec_from_file_location(
        "route_a_stage_memory_under_test", ROUTE_A_TOOLS / "stage_memory.py"
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    # Dataclasses look their module up in sys.modules while they are made.
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def _run(
    capsys,
    *arguments: str,
    environment: Mapping[str, str] | None = None,
    build_worktree: Path = REPOSITORY,
) -> tuple[int, str, str]:
    """The command's exit status, its output and its errors."""
    returncode = _stage_memory().main(
        ["--build-worktree", str(build_worktree), *arguments],
        {**BUILD_MAC, **(environment or {})},
    )
    captured = capsys.readouterr()
    return returncode, captured.out, captured.err


def _planned(
    environment: Mapping[str, str] | None = None,
    *,
    maximum_batch_size: int | None,
) -> PooledStagePlan:
    """Post-export scoring as certification plans it on the build Mac."""
    environment = {**BUILD_MAC, **(environment or {})}
    return plan_pooled_stage(
        POST_EXPORT_SCORING,
        budget=resource_budget(environment),
        model=load_stage_cost_model(),
        environment=environment,
        maximum_batch_size=maximum_batch_size,
    )


def _parent_and_one_worker(plan: PooledStagePlan) -> int:
    return plan.parent_peak.bytes + plan.worker_peak.bytes


def _build_record(tmp_path: Path, scoring_plan: object = None) -> Path:
    """A build record whose post-export scoring plan is ``scoring_plan``;
    none for ``None``."""
    record: dict[str, object] = {"kind": "us_fiscal_refresh_build", "build": "x"}
    if scoring_plan is not None:
        record["post_export_scoring_plan"] = scoring_plan
    path = tmp_path / "build_record.json"
    path.write_text(json.dumps(record))
    return path


def test_certification_waits_for_the_planned_parent_and_one_worker(
    capsys, tmp_path: Path
) -> None:
    record = _build_record(tmp_path, {"maximum_batch_size": 2_000})
    returncode, out, err = _run(
        capsys, "admission", "certify", "--build-record", str(record)
    )
    assert returncode == 0, err
    planned = _planned(maximum_batch_size=2_000)
    assert out == f"{_parent_and_one_worker(planned)}\n"
    # The pool's other workers start as memory frees up (tracker task
    # 2.6 · 3), so the stage waits for less than its whole planned peak.
    assert planned.workers is not None and planned.workers > 1
    assert _parent_and_one_worker(planned) < (planned.planned_peak_bytes or 0)


def test_the_dense_build_s_certification_plans_as_the_sparse_build_s(
    capsys, tmp_path: Path
) -> None:
    """dense-certify runs certification's pooled stage at the batch size its
    build recorded, as certify does (tracker task 3.1 · 9)."""
    record = _build_record(tmp_path, {"maximum_batch_size": 5_000})
    sparse = _run(capsys, "admission", "certify", "--build-record", str(record))
    dense = _run(capsys, "admission", "dense-certify", "--build-record", str(record))
    assert dense == sparse
    returncode, out, err = dense
    assert returncode == 0, err
    assert out == f"{_parent_and_one_worker(_planned(maximum_batch_size=5_000))}\n"


@pytest.mark.parametrize(
    ("scoring_plan", "maximum_batch_size"),
    [
        ({"maximum_batch_size": 2_000}, 2_000),
        ({"maximum_batch_size": 5_000}, 5_000),
        ({"maximum_batch_size": 0}, 0),
        # A plan the build could not make, or none, records no batch size,
        # and certification plans without one.
        ({"error": "no plan", "maximum_batch_size": 2_000}, None),
        (None, None),
    ],
)
def test_certification_plans_at_the_batch_size_its_build_recorded(
    capsys, tmp_path: Path, scoring_plan: object, maximum_batch_size: int | None
) -> None:
    """The build record decides, as it decides for certification, whatever
    the release arguments say now."""
    record = _build_record(tmp_path, scoring_plan)
    returncode, out, err = _run(
        capsys,
        "admission",
        "certify",
        "--build-record",
        str(record),
        "--release-args=--maximum-microsim-batch-size 1000",
    )
    assert returncode == 0, err
    expected = _parent_and_one_worker(_planned(maximum_batch_size=maximum_batch_size))
    assert out == f"{expected}\n"


@pytest.mark.parametrize(
    ("release_arguments", "maximum_batch_size"),
    [
        ("--maximum-microsim-batch-size 2000", 2_000),
        ("--maximum-microsimulation-batch-size=2000", 2_000),
        ("--scf-education-debt --maximum-microsim-batch-size 2000", 2_000),
        (
            "--maximum-microsim-batch-size 5000 --maximum-microsim-batch-size 2000",
            2_000,
        ),
        ("--maximum-microsim-batch-size 0", 0),
        ("", None),
        ("--scf-education-debt", None),
    ],
)
def test_without_a_build_record_the_release_arguments_give_the_batch_size(
    capsys, release_arguments: str, maximum_batch_size: int | None
) -> None:
    """Before the build exists, certification is planned at the batch size
    the release will record: the last --maximum-microsim-batch-size in
    RELEASE_EXTRA_ARGS, split into words as the driver splits it."""
    returncode, out, err = _run(
        capsys, "admission", "certify", f"--release-args={release_arguments}"
    )
    assert returncode == 0, err
    expected = _parent_and_one_worker(_planned(maximum_batch_size=maximum_batch_size))
    assert out == f"{expected}\n"


def test_a_batch_size_that_is_not_a_whole_number_is_refused(capsys) -> None:
    returncode, out, err = _run(
        capsys,
        "admission",
        "certify",
        "--release-args=--maximum-microsim-batch-size lots",
    )
    assert returncode == 1
    assert out == ""
    assert "--maximum-microsim-batch-size" in err


def test_the_probe_plans_at_its_own_batch_size(capsys) -> None:
    returncode, out, err = _run(
        capsys,
        "admission",
        "probe",
        "--release-args=--maximum-microsim-batch-size 5000",
    )
    assert returncode == 0, err
    expected = _parent_and_one_worker(_planned(maximum_batch_size=2_000))
    assert out == f"{expected}\n"


@pytest.mark.parametrize("stage", NO_POOLED_STAGE)
def test_a_stage_that_runs_no_pooled_stage_waits_for_no_memory(
    capsys, stage: str
) -> None:
    returncode, out, err = _run(capsys, "admission", stage)
    assert returncode == 0, err
    assert out == "0\n"


def test_a_pooled_stage_of_a_stage_s_run_makes_it_wait(capsys, monkeypatch) -> None:
    """A pooled stage the planner adds to a run, such as the release's, makes
    the stage that starts that run wait for it, with no change here: the
    dense release's stage and the sparse one's, which runs the same tool."""
    stage_memory = _stage_memory()
    planner = stage_memory.load_build_modules(REPOSITORY).pool_planner
    release_stage = dataclasses.replace(
        planner.POST_EXPORT_SCORING,
        name="test_release_pool",
        run_kind="release",
        workers_setting="MICROCOSM_TEST_RELEASE_POOL_WORKERS",
    )
    monkeypatch.setattr(
        planner,
        "POOLED_STAGES",
        {**planner.POOLED_STAGES, release_stage.name: release_stage},
    )
    returncode, out, err = _run(
        capsys,
        "admission",
        "release",
        "--release-args=--maximum-microsim-batch-size 2000",
    )
    assert returncode == 0, err
    # No run has measured it, so the planner plans its interim figures.
    interim = (
        release_stage.interim_parent_peak_bytes
        + release_stage.interim_worker_peak_bytes["up_to_2000"]
    )
    assert out == f"{interim}\n"
    assert (
        _run(
            capsys,
            "admission",
            "sparse-release",
            "--release-args=--maximum-microsim-batch-size 2000",
        )[1]
        == f"{interim}\n"
    )
    assert _run(capsys, "admission", "release-dry-run")[1] == "0\n"
    assert _run(capsys, "admission", "sparse-release-dry-run")[1] == "0\n"


def test_a_serial_setting_waits_for_the_parent_alone(capsys, tmp_path: Path) -> None:
    serial = {"MICROCOSM_POST_EXPORT_WORKERS": "serial"}
    record = _build_record(tmp_path, {"maximum_batch_size": 2_000})
    returncode, out, err = _run(
        capsys,
        "admission",
        "certify",
        "--build-record",
        str(record),
        environment=serial,
    )
    assert returncode == 0, err
    planned = _planned(serial, maximum_batch_size=2_000)
    assert planned.serial
    assert out == f"{planned.parent_peak.bytes}\n"


def test_a_stage_never_waits_for_more_than_the_budget(capsys) -> None:
    """A worker count the operator set can plan a parent and one worker
    above the budget; the stage waits for the budget."""
    setting = {
        "MICROCOSM_POST_EXPORT_WORKERS": "2",
        "MICROCOSM_MEMORY_BUDGET": "8GiB",
    }
    planned = _planned(setting, maximum_batch_size=2_000)
    assert _parent_and_one_worker(planned) > 8 * GIB
    returncode, out, err = _run(capsys, "admission", "probe", environment=setting)
    assert returncode == 0, err
    assert out == f"{8 * GIB}\n"


def test_the_planner_s_refusal_refuses_the_stage_and_the_run(capsys) -> None:
    small = {"MICROCOSM_MEMORY_BUDGET": "8GiB"}
    returncode, out, err = _run(capsys, "admission", "probe", environment=small)
    assert returncode == 1
    assert out == ""
    assert "There is no room for post-export scoring" in err

    returncode, out, err = _run(
        capsys, "check", "base", "release", "certify", environment=small
    )
    assert returncode == 1
    assert "certify" in err
    assert "There is no room for post-export scoring" in err

    returncode, out, err = _run(capsys, "check", "base", "release", environment=small)
    assert returncode == 0, err


def test_a_budget_setting_that_is_not_one_is_refused(capsys) -> None:
    returncode, out, err = _run(
        capsys,
        "check",
        "release",
        environment={"MICROCOSM_MEMORY_BUDGET": "lots"},
    )
    assert returncode == 1
    assert out == ""
    assert "MICROCOSM_MEMORY_BUDGET" in err


def test_the_check_prints_the_budget_and_each_pooled_stage_s_plan(capsys) -> None:
    returncode, out, err = _run(
        capsys,
        "check",
        "base",
        "release-dry-run",
        "release",
        "certify",
        "--release-args=--maximum-microsim-batch-size 2000",
    )
    assert returncode == 0, err
    assert out.splitlines() == [
        resource_budget(BUILD_MAC).describe(),
        "certify: " + _planned(maximum_batch_size=2_000).describe(),
    ]


def test_the_check_plans_certification_at_the_batch_size_its_build_recorded(
    capsys, tmp_path: Path
) -> None:
    """A run that certifies a build already accepted plans certification at
    the batch size that build recorded, as the certify stage plans it, and
    not at the one the release arguments give: here, the larger batches
    would not fit."""
    record = _build_record(tmp_path, {"maximum_batch_size": 2_000})
    small = {"MICROCOSM_MEMORY_BUDGET": "13GiB"}
    release_arguments = "--release-args=--maximum-microsim-batch-size 5000"
    returncode, _, err = _run(
        capsys, "check", "certify", release_arguments, environment=small
    )
    assert returncode == 1
    assert "There is no room for post-export scoring" in err

    returncode, out, err = _run(
        capsys,
        "check",
        "certify",
        release_arguments,
        "--build-record",
        str(record),
        environment=small,
    )
    assert returncode == 0, err
    assert out.splitlines()[1:] == [
        "certify: " + _planned(small, maximum_batch_size=2_000).describe()
    ]


def test_planner_modules_it_cannot_load_are_refused_in_one_message(
    capsys, tmp_path: Path
) -> None:
    """A build worktree whose planner modules cannot be loaded gives the
    driver one sentence to report, not a traceback."""
    # This process has loaded the checkout's own modules, so a worktree's
    # copy is refused, as any module that cannot be loaded is.
    _stage_memory().load_build_modules(REPOSITORY)
    modules = tmp_path / "packages" / "microcosm-build" / "src" / "microcosm" / "build"
    modules.mkdir(parents=True)
    (modules / "pool_planner.py").write_text("")
    returncode, out, err = _run(capsys, "check", "certify", build_worktree=tmp_path)
    assert returncode == 1
    assert out == ""
    assert err.startswith(
        f"cannot load the pool planner from the build worktree {tmp_path}: "
    )
    assert len(err.splitlines()) == 1


def test_a_cost_model_it_cannot_read_is_refused_in_one_message(
    capsys, monkeypatch
) -> None:
    cost_model = _stage_memory().load_build_modules(REPOSITORY).stage_cost_model

    def unreadable() -> None:
        raise cost_model.StageCostModelError("the cost model is not JSON.")

    monkeypatch.setattr(cost_model, "load_stage_cost_model", unreadable)
    for arguments in (("check", "certify"), ("admission", "probe")):
        returncode, out, err = _run(capsys, *arguments)
        assert returncode == 1
        assert out == ""
        assert err == "the cost model is not JSON.\n"


def test_a_build_commit_without_the_planner_has_no_stage_to_wait_for(
    capsys, tmp_path: Path
) -> None:
    returncode, out, err = _run(capsys, "admission", "certify", build_worktree=tmp_path)
    assert returncode == 0, err
    assert out == "0\n"
    returncode, out, err = _run(capsys, "check", "certify", build_worktree=tmp_path)
    assert returncode == 0, err
    assert "no pool planner" in out


def test_an_unknown_stage_is_refused(capsys) -> None:
    with pytest.raises(SystemExit) as stopped:
        _run(capsys, "admission", "compile")
    assert stopped.value.code == 2


def test_the_command_knows_every_stage_the_driver_configures() -> None:
    """Every stage route_a.sh and its local_area.sh configure, with the
    local-area tool's steps, which local_area.sh configures in a loop
    (tracker task 3.1 · 9)."""
    configured: set[str] = set()
    for script in ("route_a.sh", "local_area.sh"):
        source = (ROUTE_A_TOOLS / script).read_text(encoding="utf-8")
        configured |= set(re.findall(r"write_config ([a-z][a-z-]*) ", source))
    local_area = (ROUTE_A_TOOLS / "local_area.sh").read_text(encoding="utf-8")
    [steps] = re.findall(r'^LOCAL_RELEASE_STEPS="([a-z ]+)"$', local_area, re.M)
    assert re.search(r"^    stage=local-\$step$", local_area, re.M)
    assert 'write_config "$stage" ' in local_area
    configured |= {f"local-{step}" for step in steps.split()}
    assert configured == set(_stage_memory().STAGES)


def test_the_probe_s_batch_size_is_the_probe_s_default() -> None:
    probe = ast.parse((REPOSITORY / "tools" / "probe_us_post_export.py").read_text())
    defaults = [
        ast.literal_eval(statement.value)
        for statement in probe.body
        if isinstance(statement, ast.Assign)
        and [getattr(target, "id", None) for target in statement.targets]
        == ["DEFAULT_BATCH_SIZE"]
    ]
    assert defaults == [_stage_memory().PROBE_BATCH_SIZE]


def test_the_command_runs_as_the_driver_runs_it(tmp_path: Path) -> None:
    """The driver runs it by its path with the build worktree's interpreter,
    from any directory; it finds the modules it loads from its own file and
    the build worktree's."""
    record = _build_record(tmp_path, {"maximum_batch_size": 2_000})
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROUTE_A_TOOLS / "stage_memory.py"),
            "--build-worktree",
            str(REPOSITORY),
            "admission",
            "certify",
            "--build-record",
            str(record),
        ],
        env={"PATH": os.environ["PATH"], **BUILD_MAC},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    expected = _parent_and_one_worker(_planned(maximum_batch_size=2_000))
    assert completed.stdout == f"{expected}\n"
