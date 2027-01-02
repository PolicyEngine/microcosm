"""What the Route A driver waits for and where it stops a stage (tracker task
2.6 · 4).

``route_a.sh`` writes no memory figure of its own. A stage waits for free
memory only when its command runs a pooled stage, for what the pool planner
plans (``tools/route_a/stage_memory.py``); the supervisor stops any stage whose
processes pass the memory budget, ``MICROCOSM_MEMORY_BUDGET``. The driver plans
every pooled stage a run will start before its first stage, and refuses the
settings that set the fixed figures it no longer reads.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from microcosm.build.host_resources import resource_budget
from microcosm.build.pool_planner import POST_EXPORT_SCORING, plan_pooled_stage
from microcosm.build.stage_cost_model import load_stage_cost_model
from test_support.microcosm_build.route_a_driver import (
    ROUTE_A_TOOLS,
    run_driver_settings,
)

GIB = 2**30
REPOSITORY = ROUTE_A_TOOLS.parents[1]
#: The build Mac's 128 GiB of memory and 18 cores, given as the Modal stage
#: runner's resource request, which the budget reads in place of this
#: machine's own figures.
BUILD_MAC = {
    "MICROCOSM_MODAL_RESOURCES": json.dumps(
        {"class": "build-mac", "cpu": 18, "cpu_limit": None, "memory_mib": 128 * 1024}
    )
}
#: The opening of the driver's check of the run's pooled stages.
RUN_CHECK = "# The pool planner plans every pooled stage this run will start"
#: The dense release stages, and the sparse ones, of a run that dry-runs
#: its releases.
DENSE = ["release-dry-run", "release"]
SPARSE = ["sparse-release-dry-run", "sparse-release"]


def _driver_source() -> str:
    return (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")


def _function(name: str) -> str:
    match = re.search(rf"(?ms)^{name}\(\)\s*\{{.*?^\}}", _driver_source())
    assert match is not None, f"driver has no {name} function"
    return match.group(0)


def _driver_helpers() -> str:
    """The driver's own log, fail, sha_of and file_bytes."""
    source = _driver_source()
    return source[source.index("log() {") : source.index("free_bytes() {")]


def _acceptance_helpers() -> str:
    """The driver's stage_done, result_accepted and stage_kept, which it
    defines as soon as the run directory is known."""
    source = _driver_source()
    return source[
        source.index("stage_done() {") : source.index("# --- 1. Clean worktree")
    ]


def _shell_settings(settings: dict[str, str]) -> str:
    return "".join(f"{name}={shlex.quote(value)}\n" for name, value in settings.items())


def _run_script(
    script: str, environment: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", **(environment or {})},
    )


@pytest.mark.parametrize("setting", ["RELEASE_RAM_GIB", "SAMPLE_RAM_GIB"])
@pytest.mark.parametrize("arguments", [(), ("--sample",)])
@pytest.mark.parametrize("where", ["settings file", "environment"])
def test_the_driver_refuses_the_memory_settings_it_no_longer_reads(
    tmp_path: Path, setting: str, arguments: tuple[str, ...], where: str
) -> None:
    """A settings file or an environment that still sets the free memory a
    stage waits for is refused, naming what decides it now, before the run
    root is made."""
    sample = {
        "SAMPLE_BASE_H5": "/fixture/base-out/base.h5",
        "SAMPLE_BASE_SHA": "a" * 64,
    }
    retired = {setting: "8"}
    result = run_driver_settings(
        tmp_path,
        {**sample, **(retired if where == "settings file" else {})},
        "\necho PASSED\n",
        arguments,
        environment=retired if where == "environment" else None,
    )
    assert result.returncode == 64, result.stdout.decode() + result.stderr.decode()
    refusal = result.stderr.decode()
    assert setting in refusal
    assert "MICROCOSM_MEMORY_BUDGET" in refusal
    assert b"PASSED" not in result.stdout
    assert not (tmp_path / "run_root").exists()


def test_the_driver_writes_no_memory_figure_of_its_own() -> None:
    source = _driver_source()
    for retired in (
        "RELEASE_RSS_LIMIT_GIB",
        "SAMPLE_MEMORY_LIMIT_GIB",
        "PREFETCH_RAM_GIB",
        "RELEASE_RAM_GIB:=",
        "SAMPLE_RAM_GIB:=",
        "rss_bytes",
    ):
        assert retired not in source, retired
    # Each stage's configuration names its free disk, wall time and CPU time,
    # then its directory: no memory figure.
    calls = re.findall(r"write_config ([a-z][a-z-]*) (.*)", source)
    assert calls
    for stage, arguments in calls:
        assert re.match(r'(\S+) (\S+) (\S+) "\$P?W" ', arguments), (stage, arguments)
    # A stage is run by its name and the return codes it accepts, with an
    # optional hint on freeing disk: its configuration holds what it waits for.
    for call in re.findall(r"run_stage ([a-z][a-z-]*) (.*)", source):
        stage, rest = call
        words = shlex.split(rest.split(" )")[0].split(" ||")[0])
        assert len(words) <= 2, (stage, rest)
        if len(words) == 2:
            assert not words[1].isdigit(), (stage, rest)


def _write_configs(
    tmp_path: Path,
    record: dict[str, object] | None,
    calls: str,
    environment: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the driver's write_config ``calls``, with the real stage memory
    command over this checkout on the build Mac, the release arguments
    planning batches of up to 5,000 households, and a build whose record is
    ``record`` (none for ``None``)."""
    rel_out = tmp_path / "release-out"
    rel_out.mkdir(parents=True)
    if record is not None:
        (rel_out / "build_record.json").write_text(json.dumps(record))
    run = tmp_path / "run"
    run.mkdir()
    settings = {
        "RUN": str(run),
        "RUN_ROOT": str(tmp_path),
        "LOG": str(tmp_path / "route_a.log"),
        "PY": sys.executable,
        "W": str(REPOSITORY),
        "C": "c" * 40,
        "AUTH": "test",
        "REL_OUT": str(rel_out),
        "RELEASE_EXTRA_ARGS": "--maximum-microsim-batch-size 5000",
        "STAGE_MEMORY": str(ROUTE_A_TOOLS / "stage_memory.py"),
    }
    source = _driver_source()
    script = "set -u\n" + _shell_settings(settings) + _driver_helpers()
    # write_config's own Python has lines that start with a brace, so it is
    # read from the line that starts stage_memory_bytes to the next function.
    script += source[
        source.index("stage_memory_bytes() {") : source.index(
            "wait_prior_supervisor() {"
        )
    ]
    script += calls
    return _run_script(script, {**BUILD_MAC, **(environment or {})}), run


def test_a_stage_s_config_waits_for_what_the_planner_plans(tmp_path: Path) -> None:
    """Certification waits for its pool's parent and one worker, planned at
    the batch size its build recorded; the prefetch waits for no memory. No
    configuration carries a memory limit: the supervisor reads the budget."""
    result, run = _write_configs(
        tmp_path,
        {"post_export_scoring_plan": {"maximum_batch_size": 2_000}},
        "write_config certify 45 345600 2000000 \"$W\" '{}' -- /bin/echo certify\n"
        "write_config prefetch 26 10800 20000 \"$W\" '{}' -- /bin/echo prefetch\n",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    certify = json.loads((run / "certify-config.json").read_text())
    planned = plan_pooled_stage(
        POST_EXPORT_SCORING,
        budget=resource_budget(BUILD_MAC),
        model=load_stage_cost_model(),
        environment=BUILD_MAC,
        maximum_batch_size=2_000,
    )
    assert certify["limits"]["available_ram_admission_bytes"] == (
        planned.parent_peak.bytes + planned.worker_peak.bytes
    )
    assert certify["limits"]["disk_admission_bytes"] == 45 * GIB
    assert certify["argv"] == ["/bin/echo", "certify"]
    prefetch = json.loads((run / "prefetch-config.json").read_text())
    assert prefetch["limits"]["available_ram_admission_bytes"] == 0
    for config in (certify, prefetch):
        assert "rss_bytes" not in config["limits"]


def test_a_planner_refusal_fails_the_stage_before_its_config(tmp_path: Path) -> None:
    result, run = _write_configs(
        tmp_path,
        None,
        "write_config probe 10 172800 800000 \"$W\" '{}' -- /bin/echo probe\n"
        "echo WRITTEN\n",
        {"MICROCOSM_MEMORY_BUDGET": "8GiB"},
    )
    assert result.returncode == 1
    assert "WRITTEN" not in result.stdout
    assert "There is no room for post-export scoring" in result.stdout
    assert not (run / "probe-config.json").exists()
    assert "There is no room" in (tmp_path / "ROUTE_A_FAILED").read_text()


def _wait(tmp_path: Path, admission_bytes: int, readings: list[int]):
    """Run the driver's wait_resources for a stage whose configuration asks
    for ``admission_bytes`` free and 10 GiB of disk, where free memory reads
    ``readings`` in turn and disk is always free."""
    config = tmp_path / "certify-config.json"
    config.write_text(
        json.dumps(
            {
                "limits": {
                    "available_ram_admission_bytes": admission_bytes,
                    "disk_admission_bytes": 10 * GIB,
                }
            }
        )
    )
    readings_file = tmp_path / "readings.txt"
    readings_file.write_text("".join(f"{reading}\n" for reading in readings))
    settings = {
        "RUN_ROOT": str(tmp_path),
        "LOG": str(tmp_path / "route_a.log"),
        "PY": sys.executable,
        "GIB": str(GIB),
        "RESOURCE_WAIT_HOURS": "12",
        "READINGS": str(readings_file),
    }
    stubs = r"""
avail_ram_bytes() {
  local first
  first=$(head -1 "$READINGS")
  [ "$(wc -l < "$READINGS")" -gt 1 ] && sed -i.old 1d "$READINGS"
  echo "$first"
}
free_bytes() { echo $(( 500 * GIB )); }
sleep() { echo slept >> "$RUN_ROOT/slept.txt"; }
"""
    script = "set -u\n" + _shell_settings(settings) + _driver_helpers() + stubs
    script += _function("wait_resources") + "\n"
    script += f'wait_resources {shlex.quote(str(config))} certify ""\necho WAITED\n'
    return _run_script(script)


def test_a_stage_waits_for_the_free_memory_its_config_names(tmp_path: Path) -> None:
    result = _wait(tmp_path, 12 * GIB, [GIB, 3 * GIB, 13 * GIB])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WAITED" in result.stdout
    assert (tmp_path / "slept.txt").read_text().count("slept") == 2
    log = (tmp_path / "route_a.log").read_text()
    assert "certify waiting" in log
    assert "12.0 GiB" in log


def test_a_stage_that_waits_for_no_memory_starts_at_once(tmp_path: Path) -> None:
    result = _wait(tmp_path, 0, [0])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WAITED" in result.stdout
    assert not (tmp_path / "slept.txt").exists()


def _run_check(
    tmp_path: Path,
    settings: dict[str, str],
    stub_exit: int = 0,
    running: tuple[str, ...] = (),
):
    """Run the driver's check of the run's pooled stages, with a stage memory
    command that records its arguments, prints a plan, and exits
    ``stub_exit``. The run directory is ``tmp_path / "run"``; ``running``
    names the stages whose supervisor, left by an earlier, stopped driver,
    pgrep finds still running."""
    source = _driver_source()
    start = source.index(RUN_CHECK)
    end = source.index("# --- 2. Wait for the overnight chain")
    called = tmp_path / "called.json"
    stub = tmp_path / "stage_memory.py"
    stub.write_text(
        "import json, sys\n"
        f"json.dump(sys.argv[1:], open({str(called)!r}, 'w'))\n"
        "print('certify: a plan')\n"
        f"sys.exit({stub_exit})\n"
    )
    every = {
        "RUN_ROOT": str(tmp_path),
        "RUN": str(tmp_path / "run"),
        "BUILT_FAILED_GATES_RC": "3",
        "LOG": str(tmp_path / "route_a.log"),
        "PY": sys.executable,
        "W": "/fixture/worktree",
        "STAGE_MEMORY": str(stub),
        "RELEASE_EXTRA_ARGS": "--maximum-microsim-batch-size 2000",
        "CERTIFY_ONLY": "0",
        "ROUTE_A_DRY_RUN": "1",
        "ROUTE_A_BUILD_CHECKS": "enforce",
        "MODE": "run",
        "REBUILD": "0",
        "SPARSE_HOUSEHOLDS": "57240",
        "SPARSE_MAX_WEIGHT_RATIO": "",
        "SPARSE_TARGET_LOSS_MULTIPLIERS": "",
        **settings,
    }
    script = "set -u\n" + _shell_settings(every) + _driver_helpers()
    patterns = "".join(f' *"/{stage}-sup "*) return 0 ;;' for stage in running)
    script += f'pgrep() {{ case "$*" in{patterns} *) return 1 ;; esac; }}\n'
    script += _acceptance_helpers()
    # The write-access check that follows the plan has tests of its own.
    script += "check_release_write_access() { :; }\n"
    script += source[start:end] + "echo CHECKED\n"
    result = _run_script(script)
    arguments = json.loads(called.read_text()) if called.exists() else None
    return result, arguments


@pytest.mark.parametrize(
    ("settings", "stages"),
    [
        # Every build run certifies its sparse build unless its build mode is
        # skip (tracker task 3.1 · 6).
        ({}, ["base", *DENSE, *SPARSE, "certify"]),
        ({"ROUTE_A_DRY_RUN": "0"}, ["base", "release", "sparse-release", "certify"]),
        # The dry runs run only when the run enforces its checks.
        (
            {"ROUTE_A_BUILD_CHECKS": "report"},
            ["base", "release", "sparse-release", "certify"],
        ),
        ({"ROUTE_A_BUILD_CHECKS": "skip"}, ["base", "release", "sparse-release"]),
        ({"MODE": "probe", "CERTIFY_ONLY": "1"}, ["probe"]),
        # A sample run makes no sparse build.
        ({"MODE": "sample"}, DENSE),
        # A run that goes on into the local-area build certifies the dense
        # build too (tracker task 3.1 · 9), unless its build mode is skip.
        ({"LOCAL_AREA": "1"}, ["base", *DENSE, *SPARSE, "certify", "dense-certify"]),
        (
            {"LOCAL_AREA": "1", "ROUTE_A_BUILD_CHECKS": "skip"},
            ["base", "release", "sparse-release"],
        ),
        ({"LOCAL_AREA": "1", "MODE": "sample"}, DENSE),
    ],
)
def test_the_driver_plans_every_pooled_stage_the_run_will_start(
    tmp_path: Path, settings: dict[str, str], stages: list[str]
) -> None:
    """A run that builds plans its dense release, then its sparse one."""
    result, arguments = _run_check(tmp_path, settings)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CHECKED" in result.stdout
    assert arguments == [
        "--build-worktree",
        "/fixture/worktree",
        "check",
        *stages,
        "--release-args=--maximum-microsim-batch-size 2000",
    ]
    assert "certify: a plan" in (tmp_path / "route_a.log").read_text()


def _accept(run: Path, stage: str) -> None:
    (run / f"{stage}-sup").mkdir(parents=True, exist_ok=True)
    (run / f"{stage}-sup" / "ACCEPTED").write_text("returncode=0\n")
    if stage == "sparse-release":
        _sparse_settings(run)


def _sparse_settings(run: Path, households: str = "57240") -> None:
    """What the driver records of the sparse release as it starts it:
    the dense build it took its settings from, and its own settings."""
    (run / "sparse-release.settings").write_text(
        "dense_build=build-1\n"
        f"sparse_settings=households={households} max_weight_ratio= "
        "target_loss_multipliers=\n"
    )


def _finish_by_an_earlier_supervisor(run: Path, stage: str) -> None:
    """The result the supervisor of an earlier, stopped driver wrote for
    ``stage``, which the driver accepts without starting it again."""
    (run / f"{stage}-sup").mkdir(parents=True, exist_ok=True)
    (run / f"{stage}-sup" / "RESULT.json").write_text(
        json.dumps({"refusal": None, "returncode": 0}, indent=1)
    )


def _accepted_build(run: Path, accepted_by: str, households: str = "57240") -> Path:
    """An accepted dense release and an accepted sparse one of
    ``households`` households, whose build records are on disk: accepted by
    this driver (their ``ACCEPTED`` files) or finished by the supervisor of
    an earlier, stopped driver (their ``RESULT.json`` alone). Returns the
    sparse build's record."""
    records = []
    for stage, out in (
        ("release", run / "release-out" / "build-1"),
        ("sparse-release", run / f"sparse-{households}-out" / "sparse-1"),
    ):
        supervisor = run / f"{stage}-sup"
        supervisor.mkdir(parents=True)
        argv = ["python", "build", "--out", str(out), "--release-id", out.name]
        (supervisor / "COMMAND.json").write_text(json.dumps({"argv": argv}))
        if accepted_by == "driver":
            (supervisor / "ACCEPTED").write_text("returncode=0\n")
        else:
            (supervisor / "RESULT.json").write_text(
                json.dumps({"refusal": None, "returncode": 0}, indent=1)
            )
        out.mkdir(parents=True)
        (out / "build_record.json").write_text("{}")
        records.append(out / "build_record.json")
    _sparse_settings(run, households)
    return records[-1]


@pytest.mark.parametrize("accepted_by", ["driver", "earlier supervisor"])
def test_a_run_that_certifies_an_accepted_build_plans_at_its_recorded_batch_size(
    tmp_path: Path, accepted_by: str
) -> None:
    """Certification of an accepted build is planned at the start as at its
    own stage: at the batch size the sparse build's record holds, since
    certification certifies the sparse build."""
    record = _accepted_build(tmp_path / "run", accepted_by)
    result, arguments = _run_check(tmp_path, {"CERTIFY_ONLY": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert arguments == [
        "--build-worktree",
        "/fixture/worktree",
        "check",
        "certify",
        "--release-args=--maximum-microsim-batch-size 2000",
        "--build-record",
        str(record),
    ]


def test_a_rerun_with_another_household_count_plans_the_sparse_release(
    tmp_path: Path,
) -> None:
    """A sparse build kept for other sparse settings than the run gives now
    is built again, so the run plans the sparse release and its dry run,
    and plans certification at the release's arguments, not at the batch
    size of the sparse build it sets aside."""
    _accepted_build(tmp_path / "run", "driver", households="100000")
    result, arguments = _run_check(tmp_path, {"CERTIFY_ONLY": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert arguments == [
        "--build-worktree",
        "/fixture/worktree",
        "check",
        *SPARSE,
        "certify",
        "--release-args=--maximum-microsim-batch-size 2000",
    ]


def test_a_rerun_with_another_household_count_plans_certification_again(
    tmp_path: Path,
) -> None:
    """A certification of the sparse build a rerun with another household
    count sets aside is set aside with it, so the run that certifies the new
    sparse build plans that certification, though an accepted one is on disk
    when the plan is made."""
    run = tmp_path / "run"
    _accepted_build(run, "driver", households="100000")
    _accept(run, "certify")
    result, arguments = _run_check(tmp_path, {"CERTIFY_ONLY": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert arguments == [
        "--build-worktree",
        "/fixture/worktree",
        "check",
        *SPARSE,
        "certify",
        "--release-args=--maximum-microsim-batch-size 2000",
    ]


@pytest.mark.parametrize(
    ("settings", "accepted", "finished", "stages"),
    [
        (
            {},
            ["base", "release-dry-run", "certify"],
            [],
            # The dry run is planned whenever the release is: it is kept only
            # for the settings it checked. A dense release built again makes
            # the sparse build again, and a certification on disk then read
            # another build, so it runs again too.
            [*DENSE, *SPARSE, "certify"],
        ),
        # A run that doesn't skip its checks certifies its sparse build
        # (tracker task 3.1 · 6).
        ({}, ["base", "release", "sparse-release"], [], ["certify"]),
        # A sparse build is made once the dense one is accepted.
        ({}, ["base", "release"], [], [*SPARSE, "certify"]),
        (
            {"MODE": "probe", "CERTIFY_ONLY": "1"},
            ["release", "sparse-release", "probe"],
            [],
            [],
        ),
        # A certification without an accepted sparse build certified another
        # build (one an earlier driver made), so it runs after the sparse
        # release.
        (
            {},
            ["base"],
            ["release", "certify"],
            [*SPARSE, "certify"],
        ),
        (
            {},
            ["base", "sparse-release"],
            ["release", "certify"],
            [],
        ),
        (
            {"MODE": "probe", "CERTIFY_ONLY": "1"},
            ["base", "release", "sparse-release"],
            ["probe"],
            [],
        ),
    ],
)
def test_a_stage_an_earlier_run_accepted_is_not_planned(
    tmp_path: Path,
    settings: dict[str, str],
    accepted: list[str],
    finished: list[str],
    stages: list[str],
) -> None:
    """A rerun plans only the stages it will start: one a driver accepted
    earlier, or one the supervisor of an earlier, stopped driver finished,
    is kept, not started again."""
    for stage in accepted:
        _accept(tmp_path / "run", stage)
    for stage in finished:
        _finish_by_an_earlier_supervisor(tmp_path / "run", stage)
    result, arguments = _run_check(tmp_path, settings)
    assert result.returncode == 0, result.stdout + result.stderr
    assert arguments == [
        "--build-worktree",
        "/fixture/worktree",
        "check",
        *stages,
        "--release-args=--maximum-microsim-batch-size 2000",
    ]


@pytest.mark.parametrize(
    ("settings", "accepted", "running", "stages"),
    [
        (
            {"CERTIFY_ONLY": "1"},
            ["base", "release", "sparse-release"],
            "certify",
            [],
        ),
        (
            {"MODE": "probe", "CERTIFY_ONLY": "1"},
            ["base", "release", "sparse-release"],
            "probe",
            [],
        ),
        # Certification is planned at the release's arguments, since the
        # builds still to come have recorded no batch size yet; the sparse
        # release starts once the dense one is accepted.
        ({}, ["base"], "release", [*SPARSE, "certify"]),
        (
            {},
            ["base", "release"],
            "sparse-release",
            ["certify"],
        ),
    ],
)
def test_a_stage_an_earlier_supervisor_still_runs_is_not_planned(
    tmp_path: Path,
    settings: dict[str, str],
    accepted: list[str],
    running: str,
    stages: list[str],
) -> None:
    """A stage the supervisor of an earlier, stopped driver is still running
    is waited for and its result kept, not started again by this run, so the
    start check does not plan it."""
    for stage in accepted:
        _accept(tmp_path / "run", stage)
    if running == "sparse-release":
        # The driver that started it recorded its settings.
        _sparse_settings(tmp_path / "run")
    result, arguments = _run_check(tmp_path, settings, running=(running,))
    assert result.returncode == 0, result.stdout + result.stderr
    assert arguments == [
        "--build-worktree",
        "/fixture/worktree",
        "check",
        *stages,
        "--release-args=--maximum-microsim-batch-size 2000",
    ]


def test_a_rebuild_plans_the_release_it_builds_again(tmp_path: Path) -> None:
    """--rebuild sets the accepted builds aside after the start check and
    builds again with the settings now given: the check plans both releases
    and their dry runs, and plans certification at those settings, not at
    the batch size of the build set aside."""
    _accept(tmp_path / "run", "base")
    _accepted_build(tmp_path / "run", "driver")
    result, arguments = _run_check(tmp_path, {"REBUILD": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert arguments == [
        "--build-worktree",
        "/fixture/worktree",
        "check",
        *DENSE,
        *SPARSE,
        "certify",
        "--release-args=--maximum-microsim-batch-size 2000",
    ]


#: Where the driver configures and starts each pooled stage: from the
#: section's first line to the line after it.
POOLED_STAGE_SECTIONS = {
    "certify": (
        "wait_prior_supervisor certify\n",
        '[ -f "$REL_DIR/release_manifest.json" ] || fail',
    ),
    "probe": ("  if ! stage_done probe; then\n", '  log "ROUTE A PROBED'),
}


@pytest.mark.parametrize("stage", sorted(POOLED_STAGE_SECTIONS))
@pytest.mark.parametrize("finished", [True, False])
def test_a_pooled_stage_an_earlier_supervisor_finished_is_not_planned_again(
    tmp_path: Path, stage: str, finished: bool
) -> None:
    """A pooled stage the supervisor of an earlier, stopped driver finished
    is accepted as it is: its config, which plans it, is not written again,
    so a budget lowered since cannot refuse a stage that will not start."""
    source = _driver_source()
    opening, after = POOLED_STAGE_SECTIONS[stage]
    start = source.index(opening)
    end = source.index(after, start)
    run = tmp_path / "run"
    run.mkdir()
    if finished:
        _finish_by_an_earlier_supervisor(run, stage)
    settings = {
        "RUN": str(run),
        "LOG": str(tmp_path / "route_a.log"),
        "W": "/fixture/worktree",
        "BUILD_ENV": "{}",
    }
    script = "set -u\n" + _shell_settings(settings) + _driver_helpers()
    script += _acceptance_helpers()
    script += "wait_prior_supervisor() { :; }\n"
    script += "certify_command() { CERTIFY_ARGV=(certify); }\n"
    script += "PROBE_ARGV=(probe)\n"
    script += 'write_config() { echo "configured $1"; }\n'
    script += 'run_stage() { echo "ran $1"; }\n'
    script += source[start:end]
    result = _run_script(script)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"ran {stage}" in result.stdout
    assert (f"configured {stage}" in result.stdout) is not finished


def test_the_driver_refuses_a_run_the_planner_refuses(tmp_path: Path) -> None:
    result, _ = _run_check(tmp_path, {}, stub_exit=1)
    assert result.returncode == 1
    assert "CHECKED" not in result.stdout
    assert "certify: a plan" in (tmp_path / "ROUTE_A_FAILED").read_text()


def test_the_run_s_pooled_stages_are_planned_before_its_first_stage() -> None:
    source = _driver_source()
    worktree = source.index("PY=$W/.venv/bin/python\n")
    check = source.index(RUN_CHECK)
    chain = source.index("# --- 2. Wait for the overnight chain")
    first_stage = source.index("run_stage prefetch")
    assert worktree < check < chain < first_stage
