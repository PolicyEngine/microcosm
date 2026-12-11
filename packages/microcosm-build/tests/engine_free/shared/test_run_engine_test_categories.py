"""Tests for resource-aware country-engine test scheduling and reporting."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from tools import ci_test_plan
from tools import run_engine_test_categories as runner
from tools.run_engine_test_categories import (
    CategorySummary,
    TaskResult,
    TaskSpec,
    active_seconds,
    batched,
    build_tasks,
    parse_timing_record,
    render_markdown,
    report_payload,
)


def test_batched_preserves_order_and_keeps_the_remainder() -> None:
    paths = tuple(Path(f"test_{index}.py") for index in range(5))

    assert batched(paths, 2) == (
        paths[:2],
        paths[2:4],
        paths[4:],
    )


def test_active_seconds_unions_overlapping_task_intervals() -> None:
    assert active_seconds(((0.0, 5.0), (2.0, 7.0), (10.0, 12.5))) == 9.5


def test_timing_record_accepts_pytest_progress_prefix() -> None:
    assert parse_timing_record('.MICROCOSM_TIMING {"kind":"test"}') == {"kind": "test"}
    assert parse_timing_record("ordinary pytest output") is None


@pytest.mark.parametrize("line_bytes", [1024**2, 20 * 1024**2], ids=["1MiB", "20MiB"])
@pytest.mark.parametrize("returncode", [0, 1], ids=["pass", "fail"])
def test_run_task_streams_long_lines_and_keeps_timings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    line_bytes: int,
    returncode: int,
) -> None:
    spec = TaskSpec("scenario", 2, (Path("test_long_output.py"),))
    timings = (
        {"kind": "test", "nodeid": "before", "wall_seconds": 0.25},
        {"kind": "test", "nodeid": "after", "wall_seconds": 0.5},
    )
    script = "\n".join(
        (
            "import sys",
            f"print({runner.TIMING_PREFIX + json.dumps(timings[0])!r})",
            f"print('x' * {line_bytes})",
            "print('after long line')",
            f"print({runner.TIMING_PREFIX + json.dumps(timings[1])!r})",
            "sys.stdout.write('final line without newline')",
            f"sys.exit({returncode})",
        )
    )
    create_subprocess = asyncio.create_subprocess_exec
    process = None

    async def start_output_process(*_args, **kwargs):
        nonlocal process
        process = await create_subprocess(sys.executable, "-c", script, **kwargs)
        return process

    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", start_output_process)

    async def run() -> TaskResult:
        try:
            return await asyncio.wait_for(
                runner.run_task(spec, suite_started=time.monotonic()), timeout=30
            )
        finally:
            # Reap the child even when the old read loop fails mid-write.
            if process is not None:
                if process.returncode is None:
                    process.kill()
                await process.communicate()

    result = asyncio.run(run())

    assert (result.category, result.index, result.paths, result.returncode) == (
        spec.category,
        spec.index,
        spec.paths,
        returncode,
    )
    assert result.timings == timings
    output = capsys.readouterr()
    assert output.err == ""
    lines = output.out.split("\n")
    label = f"[{spec.label}]"
    assert lines[:4] == [
        f"{label} START files=1 test_long_output.py",
        f"{label} " + "x" * line_bytes,
        f"{label} after long line",
        f"{label} final line without newline",
    ]
    outcome = "PASS" if returncode == 0 else f"FAIL ({returncode})"
    assert lines[4].startswith(f"{label} {outcome} in ")
    assert lines[4].endswith("s")
    assert lines[5:] == [""]


def _result(category: str, index: int, start: float, finish: float) -> TaskResult:
    path = f"packages/example/tests/engine_{category}/us/test_{index}.py"
    return TaskResult(
        category=category,
        index=index,
        paths=(Path(path),),
        returncode=0,
        started_offset=start,
        finished_offset=finish,
        timings=(
            {
                "kind": "test",
                "nodeid": f"{path}::test_example",
                "path": path,
                "wall_seconds": finish - start - 0.5,
                "phase_seconds": finish - start - 0.75,
                "outcome": "passed",
            },
            {
                "collection_seconds": 0.25,
                "kind": "file",
                "path": path,
                "test_count": 1,
                "test_wall_seconds": finish - start - 0.75,
                "wall_seconds": finish - start - 0.5,
                "phase_seconds": finish - start - 0.75,
            },
        ),
    )


def test_report_breaks_time_down_by_category_file_and_test() -> None:
    results = (
        _result("contract", 0, 0.0, 4.0),
        _result("scenario", 0, 0.0, 6.0),
        _result("workflow", 0, 6.0, 15.0),
    )

    payload = report_payload(results, overall_wall_seconds=15.0, exit_code=0)

    assert payload["overall"] == {
        "wall_seconds": 15.0,
        "process_seconds": 19.0,
        "exit_code": 0,
        "task_count": 3,
        "file_count": 3,
        "test_count": 3,
    }
    assert payload["categories"]["contract"]["active_seconds"] == 4.0
    assert payload["categories"]["scenario"]["process_seconds"] == 6.0
    assert payload["categories"]["workflow"]["overhead_seconds"] == 0.5
    assert len(payload["files"]) == 3
    assert len(payload["tests"]) == 3

    markdown = render_markdown(payload)
    assert "## Category timing" in markdown
    assert "## File timing" in markdown
    assert "## Individual test timing" in markdown
    assert "engine_workflow/us/test_0.py" in markdown
    json.dumps(payload, allow_nan=False)


def test_category_summary_handles_a_category_with_no_test_records() -> None:
    result = TaskResult(
        category="workflow",
        index=0,
        paths=(Path("test_failure.py"),),
        returncode=1,
        started_offset=2.0,
        finished_offset=5.0,
        timings=(),
    )

    summary = CategorySummary.from_results((result,))

    assert summary.process_seconds == 3.0
    assert summary.active_seconds == 3.0
    assert summary.overhead_seconds == 3.0
    assert summary.file_count == 1
    assert summary.test_count == 0


def test_repository_plan_batches_light_files_and_isolates_workflows() -> None:
    light, workflows = build_tasks(contract_batch_size=10, scenario_batch_size=8)

    assert {task.category for task in light} == {"contract", "scenario"}
    assert all(
        len(task.paths) <= (10 if task.category == "contract" else 8) for task in light
    )
    assert workflows
    assert all(task.category == "workflow" for task in workflows)
    assert all(len(task.paths) == 1 for task in workflows)


def test_light_batches_and_workflow_files_share_two_process_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = (
        TaskSpec("workflow", 1, (Path("workflow_1.py"),)),
        TaskSpec("contract", 0, (Path("contract.py"),)),
        TaskSpec("workflow", 0, (Path("workflow_0.py"),)),
    )
    calls: list[tuple[tuple[TaskSpec, ...], int]] = []

    async def fake_run_bounded(
        specs, *, max_processes: int, run_one
    ) -> tuple[TaskResult, ...]:
        del run_one
        members = tuple(specs)
        calls.append((members, max_processes))
        return tuple(
            _result(spec.category, spec.index, float(spec.index), spec.index + 1.0)
            for spec in members
        )

    monkeypatch.setattr(runner, "run_bounded", fake_run_bounded)

    results, _wall_seconds = asyncio.run(runner.run_suite(tasks))

    assert len(results) == 3
    assert calls == [(tasks, 2)]


def test_no_task_starts_after_a_task_fails() -> None:
    """The first task fails while the second still runs; the third and fourth
    never start, and the second finishes."""

    tasks = tuple(
        TaskSpec("workflow", index, (Path(f"workflow_{index}.py"),))
        for index in range(4)
    )
    started: list[int] = []

    async def run_one(spec: TaskSpec) -> TaskResult:
        started.append(spec.index)
        if spec.index == 1:
            await asyncio.sleep(0.05)
        result = _result(spec.category, spec.index, 0.0, 1.0)
        return dataclasses.replace(result, returncode=int(spec.index == 0))

    results = asyncio.run(runner.run_bounded(tasks, max_processes=2, run_one=run_one))

    assert started == [0, 1]
    assert [(result.index, result.returncode) for result in results] == [
        (0, 1),
        (1, 0),
    ]


def test_tasks_start_the_longest_first_and_equal_ones_keep_their_order() -> None:
    """Light batches no longer all run before the first workflow file: the
    longest task starts first, so a long workflow file runs beside the rest
    instead of after them."""

    contract = TaskSpec("contract", 0, (Path("a.py"), Path("b.py")))
    scenario = TaskSpec("scenario", 0, (Path("c.py"),))
    long_workflow = TaskSpec("workflow", 0, (Path("long.py"),))
    short_workflow = TaskSpec("workflow", 1, (Path("short.py"),))
    tied_workflow = TaskSpec("workflow", 2, (Path("tied.py"),))
    expected_seconds = {
        Path("a.py"): 100.0,
        Path("b.py"): 200.0,
        Path("c.py"): 50.0,
        Path("long.py"): 1300.0,
        Path("short.py"): 40.0,
        Path("tied.py"): 50.0,
    }

    ordered = runner.scheduled_tasks(
        (contract, scenario),
        (long_workflow, short_workflow, tied_workflow),
        expected_seconds,
    )

    assert ordered == (
        long_workflow,
        contract,
        scenario,
        tied_workflow,
        short_workflow,
    )


def test_with_equal_expected_times_light_batches_start_first() -> None:
    light = (
        TaskSpec("contract", 0, (Path("a.py"),)),
        TaskSpec("scenario", 0, (Path("b.py"),)),
    )
    workflows = (TaskSpec("workflow", 0, (Path("c.py"),)),)

    ordered = runner.scheduled_tasks(
        light, workflows, dict.fromkeys(map(Path, ("a.py", "b.py", "c.py")), 1.0)
    )

    assert ordered == (*light, *workflows)


# ``derandomize`` seeds the property from its own source, so a rerun draws no
# new seed. Hypothesis also draws on constants of the local modules loaded at
# that point, so two runs that load different modules can draw differently.
_PROPERTY = settings(
    max_examples=300,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
_CATEGORIES = st.sampled_from(["contract", "scenario", "workflow", "parity", None])
_LIGHT = ("contract", "scenario")


@st.composite
def _plans(
    draw: st.DrawFn,
) -> tuple[dict[str, ci_test_plan.TestGroup], tuple[Path, ...]]:
    """A registry of engine-us and engine-uk groups, and each group's files."""

    if draw(st.booleans()):
        # The repository plan's shape: one engine-us group for each category
        # the runner runs, alone or with up to two more groups.
        more = draw(st.lists(_CATEGORIES, max_size=2))
        us_categories = draw(st.permutations([*_LIGHT, "workflow", *more]))
    else:
        us_categories = draw(st.lists(_CATEGORIES, min_size=1, max_size=5))
    jobs = [
        *(("engine-us", category) for category in us_categories),
        *(
            ("engine-uk", category)
            for category in draw(st.lists(_CATEGORIES, max_size=2))
        ),
    ]
    counts = [draw(st.integers(1, 4)) for _ in jobs]
    # Now and then a group with no file, which the plan refuses before any rule.
    if draw(st.integers(0, 7)) == 0:
        counts[draw(st.integers(0, len(jobs) - 1))] = 0
    groups: dict[str, ci_test_plan.TestGroup] = {}
    files: list[Path] = []
    for index, ((job, category), count) in enumerate(zip(jobs, counts, strict=True)):
        country = job.removeprefix("engine-")
        directory = (f"group_{index}", country)
        groups[f"group-{index}"] = ci_test_plan.TestGroup(
            directory,
            job,
            country,
            report_category=category,
            engine_module=f"policyengine_{country}",
        )
        files.extend(
            Path("/plan/packages/example/tests", *directory, f"test_{index}_{n}.py")
            for n in range(count)
        )
    return groups, tuple(sorted(files))


@_PROPERTY
@given(
    plan=_plans(),
    contract_batch_size=st.integers(1, 5),
    scenario_batch_size=st.integers(1, 5),
)
def test_the_runner_runs_each_listed_file_once_or_refuses_to_start(
    plan: tuple[dict[str, ci_test_plan.TestGroup], tuple[Path, ...]],
    contract_batch_size: int,
    scenario_batch_size: int,
) -> None:
    """Invariant, for a plan with an engine-us group: the runner's tasks hold
    each file the plan lists for engine-us once and no other file, or the
    runner refuses before it starts any task. It refuses, naming the group,
    when an engine-us group holds no file. Otherwise it refuses exactly when
    ``verify`` names a group the runner never runs, and its refusal names each
    file of those groups.

    The rule, stated here: for each category it runs, the runner runs the last
    engine-us group that reports the category."""

    groups, files = plan
    filled = {path.parent.parts[-2:] for path in files}
    empty = [
        name
        for name, spec in groups.items()
        if spec.job == "engine-us" and spec.directory not in filled
    ]
    last = {
        spec.report_category: name
        for name, spec in groups.items()
        if spec.job == "engine-us"
    }
    runs = {last[category] for category in (*_LIGHT, "workflow") if category in last}
    never_run = [
        name
        for name, spec in groups.items()
        if spec.job == "engine-us" and name not in runs
    ]
    sizes = {"contract": contract_batch_size, "scenario": scenario_batch_size}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ci_test_plan, "TEST_GROUPS", groups)
        patch.setattr(
            ci_test_plan,
            "GROUP_BY_DIRECTORY",
            {spec.directory: name for name, spec in groups.items()},
        )
        patch.setattr(ci_test_plan, "test_files", lambda: files)
        patch.setattr(
            runner,
            "CATEGORY_GROUPS",
            ci_test_plan.reporting_groups_for_job("engine-us"),
        )
        named = [error.split(":")[0] for error in ci_test_plan.us_runner_errors()]
        # The plan itself refuses to list an empty group's files.
        listed = () if empty else ci_test_plan.selected_files_for_job("engine-us")
        unrun = (
            {}
            if empty
            else {name: ci_test_plan.selected_files(name) for name in never_run}
        )
        try:
            light, workflows = build_tasks(
                contract_batch_size=contract_batch_size,
                scenario_batch_size=scenario_batch_size,
            )
        except SystemExit as refusal:
            light, workflows, refused = (), (), str(refusal)
        else:
            refused = None

    assert named == never_run
    if empty:
        event("refused: a group holds no file")
        assert refused in {f"group is empty: {name}" for name in empty}
        return
    event("refused" if refused is not None else "built")
    if never_run:
        assert refused is not None
        assert refused.splitlines()[1:] == [
            f"  {path}: no task runs it"
            for path in listed
            if any(path in members for members in unrun.values())
        ]
        return
    assert refused is None
    held = [path for task in (*light, *workflows) for path in task.paths]
    assert Counter(held) == Counter(listed)
    # Light batches first, by batch then contract before scenario, each full
    # but the last of its category; then one workflow file to a process.
    assert list(light) == sorted(
        light, key=lambda task: (task.index, task.category != "contract")
    )
    for category in _LIGHT:
        batches = [task for task in light if task.category == category]
        assert [task.index for task in batches] == list(range(len(batches)))
        assert all(len(task.paths) == sizes[category] for task in batches[:-1])
        assert all(0 < len(task.paths) <= sizes[category] for task in batches)
    assert [(task.category, len(task.paths)) for task in workflows] == [
        ("workflow", 1)
    ] * len(workflows)


def test_the_runner_refuses_to_start_when_the_plan_lists_a_group_it_never_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan's workflow group, given a report category the runner doesn't
    run, makes ``main`` refuse before it starts a test process."""

    group = ci_test_plan.TEST_GROUPS["engine-workflow-us"]
    monkeypatch.setitem(
        ci_test_plan.TEST_GROUPS,
        "engine-workflow-us",
        dataclasses.replace(group, report_category="parity"),
    )
    monkeypatch.setattr(
        runner, "CATEGORY_GROUPS", ci_test_plan.reporting_groups_for_job("engine-us")
    )

    async def no_suite(*_specs: object) -> None:
        raise AssertionError("the runner started a test process")

    monkeypatch.setattr(runner, "run_suite", no_suite)

    with pytest.raises(SystemExit) as refused:
        runner.main([])

    lines = str(refused.value).splitlines()
    assert lines[0] == (
        "the US runner refuses to start, because its tasks must run each file "
        "the plan lists for engine-us exactly once. `python3 "
        "tools/ci_test_plan.py verify` names each group the runner never runs. "
        "Files:"
    )
    assert lines[1:] == [
        f"  {path.relative_to(ci_test_plan.ROOT)}: no task runs it"
        for path in ci_test_plan.selected_files("engine-workflow-us")
    ]


def test_task_file_errors_name_a_missing_a_repeated_and_an_unlisted_file() -> None:
    """``build_tasks`` draws every task from the plan's groups, so it can leave
    a listed file out and can't repeat one or add one. This test hands
    ``task_file_errors`` all three cases."""

    listed = ci_test_plan.selected_files_for_job("engine-us")
    first, second = listed[:2]
    outside = ci_test_plan.ROOT / "packages/example/tests/elsewhere/test_other.py"
    tasks = (
        TaskSpec("contract", 0, tuple(path for path in listed if path != second)),
        TaskSpec("contract", 1, (first, outside)),
    )

    def shown(path: Path) -> Path:
        return path.relative_to(ci_test_plan.ROOT)

    assert runner.task_file_errors(tasks) == (
        f"{shown(second)}: no task runs it",
        f"{shown(first)}: the tasks run it 2 times",
        f"{shown(outside)}: a task runs it, and the plan doesn't list it for engine-us",
    )


# What the runner imports or reads from ``tools/``.
_RUNNER_FILES = (
    "ci_test_file_seconds.json",
    "ci_test_plan.py",
    "pytest_timing.py",
    "run_engine_test_categories.py",
)


def _checkout(root: Path, failing: str | None) -> None:
    """Copy the runner and the plan into ``root``, with one trivial test in the
    directory of each category the runner runs. The test of ``failing`` fails."""

    (root / "tools").mkdir()
    for name in _RUNNER_FILES:
        shutil.copyfile(Path(runner.__file__).with_name(name), root / "tools" / name)
    for category, group in ci_test_plan.reporting_groups_for_job("engine-us").items():
        directory = root.joinpath(
            "packages", "example", "tests", *ci_test_plan.TEST_GROUPS[group].directory
        )
        directory.mkdir(parents=True)
        body = "assert False" if category == failing else "pass"
        (directory / f"test_{category}.py").write_text(
            f"def test_{category}():\n    {body}\n", encoding="utf-8"
        )


@pytest.mark.parametrize(
    ("failing", "always_ran", "exit_code"),
    [
        (None, ("contract", "scenario", "workflow"), 0),
        ("workflow", ("contract", "scenario", "workflow"), 1),
        # The table records none of these files, so each task is expected to
        # take the same time and the two light batches start first. The
        # workflow file starts only if the passing scenario batch finishes
        # before the failing contract batch.
        ("contract", ("contract", "scenario"), 1),
    ],
)
def test_the_runner_exits_with_its_tests_result_when_run_as_ci_runs_it(
    tmp_path: Path, failing: str | None, always_ran: tuple[str, ...], exit_code: int
) -> None:
    """``engine-us`` passes or fails on this module's exit status, which no
    call of ``main`` inside pytest can see. So this runs the module as
    ``tools/run_engine_us_tests.sh`` does, from a copy of the checkout that
    holds the runner, the plan and one trivial test for each US category, so
    no US engine is needed. If the module's last line called ``main()``
    without ``raise SystemExit(...)``, the script would exit 0 after a failed
    test, the job would pass, and the two failing cases here would fail."""

    _checkout(tmp_path, failing)
    # The run starts as CI's does, with no option from the pytest running this.
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("PYTEST_") and name != "PYTHONSAFEPATH"
    }

    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.run_engine_test_categories",
            "--json-report",
            "engine-us-timings.json",
            "--markdown-report",
            "engine-us-timings.md",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
        timeout=600,
    )

    assert run.returncode == exit_code, run.stdout + run.stderr
    report = json.loads(
        (tmp_path / "engine-us-timings.json").read_text(encoding="utf-8")
    )
    assert report["overall"]["exit_code"] == exit_code
    ran = sorted(task["category"] for task in report["tasks"])
    assert set(always_ran) <= set(ran) <= {"contract", "scenario", "workflow"}
    assert len(ran) == len(set(ran))
    assert {task["category"]: task["returncode"] for task in report["tasks"]} == {
        category: int(category == failing) for category in ran
    }
    # The copies ran: their plan found the tests below the copy's root.
    assert all(
        Path(path).is_relative_to(tmp_path.resolve())
        for task in report["tasks"]
        for path in task["paths"]
    )
    assert (tmp_path / "engine-us-timings.md").read_text(encoding="utf-8") in run.stdout


@pytest.mark.parametrize(
    ("status", "arguments"), [(0, ()), (1, ()), (3, ()), (0, ("3",)), (1, ("3",))]
)
def test_the_us_engine_script_exits_with_its_runner_status(
    tmp_path: Path, status: int, arguments: tuple[str, ...]
) -> None:
    """Each ``engine-us`` leg runs ``bash tools/run_engine_us_tests.sh`` with
    its shard, so the leg passes or fails on that script's exit status. This runs a copy of the
    script with a stand-in ``uv`` first on ``PATH``, so no engine runs. The
    stand-in exits with ``status`` when the script asks it to run the runner
    and with 0 for any other call. The copy drops ``/usr/bin/time -v``, since
    macOS's ``time`` has no ``-v``, and keeps every other character. If the
    script let ``|| true`` or a later command replace the runner's status, the
    failing cases here would fail."""

    runner = "-m tools.run_engine_test_categories"
    uv = tmp_path / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$*" >> "$0.calls"\n'
        f'case "$*" in *"{runner}"*) exit {status} ;; esac\n'
        "exit 0\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    script = (ci_test_plan.ROOT / "tools/run_engine_us_tests.sh").read_text(
        encoding="utf-8"
    )
    assert script.count("/usr/bin/time -v uv ") == 1
    copy = tmp_path / "run_engine_us_tests.sh"
    copy.write_text(script.replace("/usr/bin/time -v uv ", "uv "), encoding="utf-8")
    bash = shutil.which("bash")
    assert bash is not None

    run = subprocess.run(
        [bash, str(copy), *arguments],
        cwd=tmp_path,
        env={"PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', os.defpath)}"},
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
        timeout=60,
    )

    assert run.returncode == status, run.stdout + run.stderr
    calls = (tmp_path / "uv.calls").read_text(encoding="utf-8").splitlines()
    shard = "".join(f" --shard {argument}" for argument in arguments)
    assert [call for call in calls if runner in call] == [
        f"run --no-sync python {runner}{shard} "
        f"--test-reports {ci_test_plan.TEST_REPORT_DIRECTORY} "
        "--json-report engine-us-timings.json "
        "--markdown-report engine-us-timings.md"
    ]


@pytest.mark.parametrize("shard", range(1, ci_test_plan.SHARD_COUNTS["engine-us"] + 1))
def test_a_shard_s_tasks_run_exactly_its_files(shard: int) -> None:
    light, workflows = build_tasks(
        contract_batch_size=10, scenario_batch_size=8, shard=shard
    )
    held = [path for task in (*light, *workflows) for path in task.paths]

    assert sorted(held) == sorted(
        ci_test_plan.selected_files_for_shard("engine-us", shard)
    )
    assert all(len(task.paths) == 1 for task in workflows)


def test_the_runner_names_the_shard_whose_file_no_task_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file the shard lists outside every category the runner runs."""

    outside = ci_test_plan.ROOT / "packages/example/tests/elsewhere/test_other.py"
    listed = (*ci_test_plan.selected_files_for_shard("engine-us", 2), outside)
    monkeypatch.setattr(runner, "selected_files_for_shard", lambda job, shard: listed)

    with pytest.raises(SystemExit) as refused:
        build_tasks(contract_batch_size=10, scenario_batch_size=8, shard=2)

    lines = str(refused.value).splitlines()
    assert "the plan lists for shard 2 of engine-us exactly once" in lines[0]
    assert lines[1:] == [
        "  packages/example/tests/elsewhere/test_other.py: no task runs it"
    ]


class _FinishedProcess:
    """A pytest process that printed nothing and exited with 0."""

    def __init__(self) -> None:
        self.stdout = self._lines()
        self.returncode = 0

    async def _lines(self):
        for line in ():
            yield line

    async def wait(self) -> int:
        return 0


@pytest.mark.parametrize("report_directory", [None, Path("test-reports")])
def test_each_task_writes_its_junit_report_when_asked(
    monkeypatch: pytest.MonkeyPatch, report_directory: Path | None
) -> None:
    started: list[tuple[str, ...]] = []

    async def start(*arguments: str, **_options: object) -> _FinishedProcess:
        started.append(arguments)
        return _FinishedProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    spec = TaskSpec("contract", 1, (Path("contract.py"),))

    asyncio.run(
        runner.run_task(spec, suite_started=0.0, report_directory=report_directory)
    )

    (arguments,) = started
    expected = (
        ()
        if report_directory is None
        else (f"--junitxml={report_directory / 'contract-2.xml'}",)
    )
    assert arguments[-len(runner.PYTEST_ARGUMENTS) - len(expected) :] == (
        *runner.PYTEST_ARGUMENTS,
        *expected,
    )


def test_main_runs_the_given_shard_s_tasks_longest_first_with_reports_where_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``main`` orders the tasks by the plan's expected seconds per file."""

    expected = ci_test_plan.expected_file_seconds("engine-us")
    shortest_contract_file = min(
        runner._category_files("contract", tuple(expected)), key=expected.__getitem__
    )
    longest_workflow_file = max(
        runner._category_files("workflow", tuple(expected)), key=expected.__getitem__
    )
    light = (TaskSpec("contract", 0, (shortest_contract_file,)),)
    workflows = (TaskSpec("workflow", 0, (longest_workflow_file,)),)
    built: dict[str, object] = {}
    started: list[tuple[tuple[TaskSpec, ...], Path | None]] = []

    def build(**options: object) -> tuple[tuple[TaskSpec, ...], tuple[TaskSpec, ...]]:
        built.update(options)
        return light, workflows

    async def run_suite(tasks, report_directory=None):
        started.append((tuple(tasks), report_directory))
        return tuple(
            _result(task.category, task.index, 0.0, 1.0) for task in tasks
        ), 1.0

    monkeypatch.setattr(runner, "build_tasks", build)
    monkeypatch.setattr(runner, "run_suite", run_suite)

    assert runner.main(["--shard", "3", "--test-reports", str(tmp_path)]) == 0
    assert built["shard"] == 3
    assert started == [((*workflows, *light), tmp_path)]
