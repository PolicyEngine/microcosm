"""Running the 5% national run at two commits for a comparison, without an engine.

``tools/run_us_before_after.py side`` runs one commit's own
``route_a.sh --sample`` from that commit's worktree, in a run folder of its
own, with one thread count in every thread variable, and records the count
and the machine beside the run. ``run`` runs a before commit, then an after
commit on the before commit's sample, or reuses a finished before run, and
compares the two with ``tools/compare_us_sample_builds.py``.

The commits here are in a throwaway repository, and each carries a
stand-in ``route_a.sh`` that records what it was given and writes a
finished sample run with ``test_support.microcosm_build.sample_builds``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from test_support.git_repositories import (
    NO_BACKGROUND_MAINTENANCE,
    NO_BACKGROUND_MAINTENANCE_ENV,
)
from test_support.microcosm_build.sample_builds import (
    SAMPLE_SHA256,
    write_sample_side,
)
from test_support.paths import paths_for
from tools.modal_us_stage_plan import GIT_REPOSITORY_ENV

REPOSITORY = paths_for("microcosm-build").repository
TOOL_PATH = REPOSITORY / "tools" / "run_us_before_after.py"
THREAD_VARIABLES = (
    "MICROCOSM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)

#: A stand-in for a commit's route_a.sh with the sample mode and the
#: drawn-sample setting. ``@CHANGE@`` becomes 1 in a commit whose build
#: changes one household's value.
STAND_IN_DRIVER = r"""#!/usr/bin/env bash
# Stand-in for route_a.sh: records what it was given and writes a finished
# sample run. It reads SAMPLE_DRAWN_RECEIPT and SAMPLE_DRAWN_SHA.
set -eu
case "${1:-}" in
  --sample) ;;
  *) exit 64 ;;
esac
set -a
. "$ROUTE_A_ENV"
set +a
STAND_IN_WORKTREE=$(cd "$(dirname "$0")/../.." && pwd)
STAND_IN_CHANGE=@CHANGE@
export STAND_IN_WORKTREE STAND_IN_CHANGE
exec "$STAND_IN_PYTHON" - <<'EOF'
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["STAND_IN_REPOSITORY"])
from test_support.microcosm_build.sample_builds import (
    SAMPLE_SHA256, default_households, write_sample_side,
)
from tools.modal_us_stage_plan import GIT_REPOSITORY_ENV
root = Path(os.environ["RUN_ROOT"])
root.mkdir(parents=True, exist_ok=True)
names = (
    "COMMIT RUN_ROOT PREFLIGHT_COMMIT OPERATOR_SETTING MICROCOSM_THREADS "
    "OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS "
    "VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS NUMEXPR_MAX_THREADS "
    "LOKY_MAX_CPU_COUNT SAMPLE_BASE_H5 SAMPLE_BASE_SHA SAMPLE_FRACTION "
    "SAMPLE_SEED SAMPLE_DRAWN_RECEIPT SAMPLE_DRAWN_SHA STOP_BEFORE_RELEASE"
).split()
seen = {name: os.environ.get(name) for name in names}
seen["git_variables"] = sorted(GIT_REPOSITORY_ENV.intersection(os.environ))
seen["kept_marker"] = os.environ.get("STAND_IN_MARKER") == "kept"
(root / "seen.json").write_text(json.dumps(seen))
households = default_households()
if os.environ["STAND_IN_CHANGE"] == "1":
    households["employment_income"][0] = 1234.75
drawn = os.environ.get("SAMPLE_DRAWN_RECEIPT")
exit_code = int(os.environ.get("STAND_IN_EXIT", "0"))
if os.environ.get("STAND_IN_NO_BUILD") == "1":
    # route_a.sh stopped before the release, as STOP_BEFORE_RELEASE=1 makes it.
    sys.exit(exit_code)
write_sample_side(
    root,
    commit=os.environ["COMMIT"],
    threads=int(os.environ["MICROCOSM_THREADS"]),
    side_record=False,
    sample_sha256=os.environ.get("SAMPLE_DRAWN_SHA") or SAMPLE_SHA256,
    sample_h5=str(Path(drawn).parent / "base.h5") if drawn else str(root / "sample" / "base.h5"),
    households=households,
    worktree=Path(os.environ["STAND_IN_WORKTREE"]),
    release_gates_failed=exit_code == 3,
)
sys.exit(exit_code)
EOF
"""

#: A commit's route_a.sh before the sample mode existed.
DRIVER_WITHOUT_SAMPLE_MODE = """#!/usr/bin/env bash
case "${1:-}" in
  --certify) ;;
esac
exit 64
"""

#: A commit's route_a.sh with the sample mode but without the drawn sample.
DRIVER_WITHOUT_DRAWN_SAMPLE = """#!/usr/bin/env bash
case "${1:-}" in
  --sample) ;;
esac
exit 64
"""


def _load_tool():
    spec = importlib.util.spec_from_file_location("run_us_before_after", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        [
            "git",
            *NO_BACKGROUND_MAINTENANCE,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-C",
            str(repository),
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@dataclass
class Machine:
    """A throwaway repository with commits, and the operator's settings."""

    root: Path
    main: Path
    settings: Path
    worktrees: Path
    commits: dict[str, str]

    def worktree(self, commit: str) -> Path:
        return self.worktrees / f"microcosm-route-a-{commit[:12]}"


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Machine:
    main = tmp_path / "microcosm"
    driver = main / "tools" / "route_a" / "route_a.sh"
    driver.parent.mkdir(parents=True)
    _git(main, "init", "-q")
    commits: dict[str, str] = {}
    for name, text in (
        ("without_sample_mode", DRIVER_WITHOUT_SAMPLE_MODE),
        ("without_drawn_sample", DRIVER_WITHOUT_DRAWN_SAMPLE),
        ("before", STAND_IN_DRIVER.replace("@CHANGE@", "0")),
        ("same", STAND_IN_DRIVER.replace("@CHANGE@", "0") + "# another commit\n"),
        ("changed", STAND_IN_DRIVER.replace("@CHANGE@", "1")),
    ):
        driver.write_text(text)
        driver.chmod(0o755)
        _git(main, "add", "-A")
        _git(main, "commit", "-q", "-m", name)
        commits[name] = _git(main, "rev-parse", "HEAD")
    worktrees = tmp_path / "worktrees"
    settings = tmp_path / "route_a.env"
    settings.write_text(
        "\n".join(
            [
                f'PE="{tmp_path}"',
                f': "${{MAIN:={main}}}"',
                f': "${{WT_ROOT:={worktrees}}}"',
                f': "${{RUN_ROOT:={tmp_path / "operator-runs"}}}"',
                "COMMIT=0000000",
                "PREFLIGHT_COMMIT=0000000",
                "STOP_BEFORE_RELEASE=1",
                "OPERATOR_SETTING=kept",
                "",
            ]
        )
    )
    monkeypatch.setenv("STAND_IN_PYTHON", sys.executable)
    monkeypatch.setenv("STAND_IN_REPOSITORY", str(REPOSITORY))
    # The caller's own thread settings, which a side replaces.
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.setenv("NUMEXPR_MAX_THREADS", "2")
    monkeypatch.delenv("MICROCOSM_THREADS", raising=False)
    monkeypatch.delenv("STAND_IN_EXIT", raising=False)
    monkeypatch.delenv("STAND_IN_NO_BUILD", raising=False)
    return Machine(tmp_path, main, settings, worktrees, commits)


def _side(machine: Machine, commit: str, side_root: Path, *options: str) -> int:
    return _load_tool().main(
        [
            "side",
            "--commit",
            commit,
            "--settings",
            str(machine.settings),
            "--side-root",
            str(side_root),
            *options,
        ]
    )


def _seen(side_root: Path) -> dict[str, Any]:
    return json.loads((side_root / "seen.json").read_text())


def _side_record(side_root: Path) -> dict[str, Any]:
    return json.loads((side_root / "before_after_side.json").read_text())


# --- One side -----------------------------------------------------------------


@pytest.mark.parametrize("inherited", ["git_dir", "work_tree_and_index"])
def test_inherited_git_settings_do_not_redirect_the_fetch_or_worktree(
    machine: Machine, monkeypatch: pytest.MonkeyPatch, inherited: str
) -> None:
    tool = _load_tool()
    origin = machine.root / "origin.git"
    bystander = machine.root / "bystander"
    _git(machine.root, "clone", "--bare", str(machine.main), str(origin))
    _git(machine.main, "remote", "add", "origin", str(origin))
    _git(machine.root, "clone", str(origin), str(bystander))
    refs = _git(bystander, "show-ref")
    worktrees = _git(bystander, "worktree", "list", "--porcelain")

    # Only the bare origin has this commit. Either checkout could fetch it.
    commit = _git(origin, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "new")
    _git(origin, "update-ref", "refs/heads/candidate", commit)
    with monkeypatch.context() as caller:
        for name, value in NO_BACKGROUND_MAINTENANCE_ENV.items():
            caller.setenv(name, value)
        if inherited == "git_dir":
            caller.setenv("GIT_DIR", str(bystander / ".git"))
        else:
            caller.setenv("GIT_WORK_TREE", str(bystander))
            caller.setenv("GIT_INDEX_FILE", str(bystander / ".git" / "index"))

        assert tool.resolve_commit(machine.main, commit) == commit
        worktree = tool.ensure_worktree(machine.main, machine.worktrees, commit)
        # A fetch alone need not use the working tree or the index.
        paths = tool._git(
            machine.main,
            "rev-parse",
            "--show-toplevel",
            "--path-format=absolute",
            "--git-path",
            "index",
        )
        assert paths.stdout.splitlines() == [
            str(machine.main),
            str(machine.main / ".git" / "index"),
        ]

    assert _git(machine.main, "rev-parse", "refs/remotes/origin/candidate") == commit
    assert _git(worktree, "rev-parse", "HEAD") == commit
    assert (
        f"worktree {worktree}"
        in _git(machine.main, "worktree", "list", "--porcelain").splitlines()
    )
    assert _git(bystander, "show-ref") == refs
    assert _git(bystander, "worktree", "list", "--porcelain") == worktrees
    assert (
        commit
        not in _git(
            bystander, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)"
        ).splitlines()
    )


def test_a_side_drops_inherited_git_settings_and_keeps_the_callers_other_settings(
    machine: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in GIT_REPOSITORY_ENV:
        monkeypatch.setenv(name, "stand-in")
    monkeypatch.setenv("STAND_IN_MARKER", "kept")
    side_root = machine.root / "out" / "before"
    assert _side(machine, machine.commits["before"], side_root, "--threads", "1") == 0
    seen = _seen(side_root)
    assert seen["git_variables"] == []
    assert seen["kept_marker"]
    for name in THREAD_VARIABLES:
        assert seen[name] == "1", name
    for name in GIT_REPOSITORY_ENV:
        assert os.environ[name] == "stand-in"


def test_a_side_runs_its_commit_s_own_driver_in_its_own_run_folder(
    machine: Machine,
) -> None:
    """The commit's worktree is made where route_a.sh would make it, and the
    commit's own route_a.sh --sample runs with settings that read the
    operator's file and then name this commit and this side's run folder."""
    commit = machine.commits["before"]
    side_root = machine.root / "out" / "before"
    assert _side(machine, commit[:10], side_root, "--threads", "3") == 0
    worktree = machine.worktree(commit)
    assert _git(worktree, "rev-parse", "HEAD") == commit
    seen = _seen(side_root)
    assert seen["COMMIT"] == commit
    assert Path(seen["RUN_ROOT"]) == side_root
    assert seen["PREFLIGHT_COMMIT"] == ""
    # The operator's file stops before the release; a side never does.
    assert seen["STOP_BEFORE_RELEASE"] == "0"
    assert seen["OPERATOR_SETTING"] == "kept"
    assert seen["SAMPLE_DRAWN_RECEIPT"] is None
    assert (side_root / "ROUTE_A_SAMPLED.json").is_file()


@pytest.mark.parametrize("threads", [3, 65])
def test_a_side_sets_one_thread_count_everywhere_and_records_the_machine(
    machine: Machine, threads: int
) -> None:
    """Every thread variable holds the one count, replacing the caller's
    own; numexpr's maximum is the count above 64, numexpr's own 64 below
    it, so it never limits the count. The side record names
    the count, the variables, the operating system, the CPU architecture
    and the CPU model."""
    side_root = machine.root / "out" / "before"
    commit = machine.commits["before"]
    assert _side(machine, commit, side_root, "--threads", str(threads)) == 0
    seen = _seen(side_root)
    for name in THREAD_VARIABLES:
        assert seen[name] == str(threads), name
    assert seen["NUMEXPR_MAX_THREADS"] == (str(threads) if threads > 64 else None)
    record = _side_record(side_root)
    assert record["kind"] == "microcosm_us_before_after_side"
    assert record["commit"] == commit
    assert record["threads"] == threads
    assert record["thread_environment"]["OMP_NUM_THREADS"] == str(threads)
    assert record["host"]["operating_system"] == platform.system()
    assert record["host"]["architecture"] == platform.machine()
    assert isinstance(record["host"]["cpu_model"], str)
    assert record["host"]["cpu_model"]
    assert Path(record["worktree"]) == machine.worktree(commit)
    assert record["route_a_exit_code"] == 0


def test_a_side_on_another_side_s_sample_gives_its_driver_that_sample(
    machine: Machine,
) -> None:
    before = machine.root / "out" / "before"
    assert _side(machine, machine.commits["before"], before, "--threads", "3") == 0
    sampled = json.loads((before / "ROUTE_A_SAMPLED.json").read_text())
    after = machine.root / "out" / "after"
    code = _side(
        machine,
        machine.commits["same"],
        after,
        "--threads",
        "3",
        "--sample-from",
        str(before),
    )
    assert code == 0
    seen = _seen(after)
    assert seen["SAMPLE_DRAWN_RECEIPT"] == sampled["sample_receipt"]
    assert seen["SAMPLE_DRAWN_SHA"] == sampled["sample_sha256"]
    assert seen["SAMPLE_BASE_H5"] == sampled["sampled_base_h5"]
    assert seen["SAMPLE_BASE_SHA"] == sampled["sampled_base_sha256"]
    assert float(seen["SAMPLE_FRACTION"]) == sampled["sample_fraction"]
    assert int(seen["SAMPLE_SEED"]) == sampled["sample_seed"]
    assert _side_record(after)["sample_from"] == str(before)


@pytest.mark.parametrize(
    ("commit", "sample_from", "message"),
    [
        ("without_sample_mode", False, "--sample"),
        ("without_drawn_sample", True, "SAMPLE_DRAWN_RECEIPT"),
    ],
    ids=["without_sample_mode", "without_drawn_sample"],
)
def test_a_commit_whose_driver_cannot_run_the_side_is_refused(
    machine: Machine,
    capsys: pytest.CaptureFixture[str],
    commit: str,
    sample_from: bool,
    message: str,
) -> None:
    """Before any worktree is made or anything runs."""
    before = machine.root / "out" / "before"
    if sample_from:
        assert _side(machine, machine.commits["before"], before) == 0
    side_root = machine.root / "out" / "after"
    options = ("--sample-from", str(before)) if sample_from else ()
    assert _side(machine, machine.commits[commit], side_root, *options) == 2
    assert message in capsys.readouterr().err
    assert not machine.worktree(machine.commits[commit]).exists()
    assert not (side_root / "seen.json").exists()


def test_a_side_from_a_folder_without_a_finished_run_is_refused(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = machine.root / "empty"
    empty.mkdir()
    side_root = machine.root / "out" / "after"
    code = _side(
        machine, machine.commits["same"], side_root, "--sample-from", str(empty)
    )
    assert code == 2
    assert "ROUTE_A_SAMPLED.json" in capsys.readouterr().err
    assert not (side_root / "seen.json").exists()


@pytest.mark.parametrize(("driver_exit", "side_exit"), [(3, 0), (1, 1)])
def test_a_side_reports_its_driver_s_exit(
    machine: Machine,
    monkeypatch: pytest.MonkeyPatch,
    driver_exit: int,
    side_exit: int,
) -> None:
    """Exit 3, a build that failed its release checks, is a finished run to
    compare; any other failure is the side's failure."""
    monkeypatch.setenv("STAND_IN_EXIT", str(driver_exit))
    side_root = machine.root / "out" / "before"
    assert _side(machine, machine.commits["before"], side_root) == side_exit
    assert _side_record(side_root)["route_a_exit_code"] == driver_exit


def test_a_driver_that_finished_without_a_build_fails_the_side(
    machine: Machine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """route_a.sh exits 0 without a build when it stopped before the
    release; with no ROUTE_A_SAMPLED.json there is nothing to compare."""
    monkeypatch.setenv("STAND_IN_NO_BUILD", "1")
    side_root = machine.root / "out" / "before"
    assert _side(machine, machine.commits["before"], side_root) == 1
    assert "ROUTE_A_SAMPLED.json" in capsys.readouterr().err


def test_a_side_folder_is_resumed_only_with_its_commit_and_thread_count(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rerun resumes the run in its folder; with another commit or thread
    count it would mix two runs' stages, so it is refused."""
    side_root = machine.root / "out" / "before"
    commit = machine.commits["before"]
    assert _side(machine, commit, side_root, "--threads", "3") == 0
    assert _side(machine, commit, side_root, "--threads", "3") == 0
    (side_root / "seen.json").unlink()
    assert _side(machine, commit, side_root, "--threads", "4") == 2
    assert "thread" in capsys.readouterr().err
    assert _side(machine, machine.commits["same"], side_root, "--threads", "3") == 2
    assert "commit" in capsys.readouterr().err
    assert not (side_root / "seen.json").exists()


# --- Both sides and the comparison --------------------------------------------


def _run(machine: Machine, *options: str) -> int:
    return _load_tool().main(["run", "--settings", str(machine.settings), *options])


@pytest.mark.parametrize(("after", "expected"), [("same", 0), ("changed", 1)])
def test_one_command_runs_both_sides_on_one_sample_and_compares_them(
    machine: Machine, after: str, expected: int
) -> None:
    out = machine.root / "out"
    code = _run(
        machine,
        "--before",
        machine.commits["before"],
        "--after",
        machine.commits[after],
        "--out",
        str(out),
        "--threads",
        "3",
    )
    assert code == expected
    before_sampled = json.loads((out / "before" / "ROUTE_A_SAMPLED.json").read_text())
    assert _seen(out / "after")["SAMPLE_DRAWN_SHA"] == before_sampled["sample_sha256"]
    report = json.loads((out / "comparison" / "comparison.json").read_text())
    assert report["exit_code"] == expected
    assert report["before"]["commit"] == machine.commits["before"]
    assert report["after"]["commit"] == machine.commits[after]
    assert (out / "comparison" / "comparison.md").is_file()


def test_an_after_folder_another_run_used_is_refused_before_the_before_side(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    """The after side's folder is checked before the before side builds
    for hours."""
    out = machine.root / "out"
    assert _side(machine, machine.commits["changed"], out / "after") == 0
    code = _run(
        machine,
        "--before",
        machine.commits["before"],
        "--after",
        machine.commits["same"],
        "--out",
        str(out),
    )
    assert code == 2
    assert "commit" in capsys.readouterr().err
    assert not (out / "before").exists()


def test_a_failed_before_side_stops_the_run(
    machine: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STAND_IN_EXIT", "1")
    out = machine.root / "out"
    code = _run(
        machine,
        "--before",
        machine.commits["before"],
        "--after",
        machine.commits["same"],
        "--out",
        str(out),
    )
    assert code == 2
    assert not (out / "after").exists()
    assert not (out / "comparison").exists()


def test_a_run_that_compares_nothing_leaves_no_earlier_report(
    machine: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier comparison's report in the output folder would show its
    verdict as this run's."""
    out = machine.root / "out"
    (out / "comparison").mkdir(parents=True)
    for name in ("comparison.json", "comparison.md"):
        (out / "comparison" / name).write_text("an earlier comparison")
    monkeypatch.setenv("STAND_IN_EXIT", "1")
    code = _run(
        machine,
        "--before",
        machine.commits["before"],
        "--after",
        machine.commits["same"],
        "--out",
        str(out),
    )
    assert code == 2
    assert not (out / "comparison" / "comparison.json").exists()
    assert not (out / "comparison" / "comparison.md").exists()


def _finished_run(machine: Machine, threads: int) -> Path:
    """A finished sample run this tool did not start."""

    reused = machine.root / "earlier-run"
    write_sample_side(
        reused,
        commit=machine.commits["before"],
        threads=threads,
        side_record=False,
        worktree=machine.worktree(machine.commits["before"]),
    )
    return reused


def test_a_finished_before_run_is_reused_with_its_thread_count(
    machine: Machine,
) -> None:
    """The before side is not run again; the after side runs on its sample
    with the thread count its calibration recorded."""
    reused = _finished_run(machine, threads=5)
    out = machine.root / "out"
    code = _run(
        machine,
        "--before",
        machine.commits["before"],
        "--reuse-before",
        str(reused),
        "--after",
        machine.commits["same"],
        "--out",
        str(out),
    )
    assert code == 0
    assert not (reused / "seen.json").exists()
    assert not (out / "before").exists()
    seen = _seen(out / "after")
    assert seen["MICROCOSM_THREADS"] == "5"
    assert seen["SAMPLE_DRAWN_SHA"] == SAMPLE_SHA256
    report = json.loads((out / "comparison" / "comparison.json").read_text())
    assert Path(report["before"]["root"]) == reused
    assert any("before_after_side.json" in warning for warning in report["warnings"])


def test_a_reused_run_from_another_machine_is_refused_before_the_after_side(
    machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    """A finished run whose side record names another operating system or
    CPU architecture cannot be compared with a run on this machine, so the
    after side is not run for hours first."""
    reused = machine.root / "earlier-run"
    write_sample_side(
        reused,
        commit=machine.commits["before"],
        threads=5,
        operating_system=f"not-{platform.system()}",
        worktree=machine.worktree(machine.commits["before"]),
    )
    out = machine.root / "out"
    code = _run(
        machine,
        "--before",
        machine.commits["before"],
        "--reuse-before",
        str(reused),
        "--after",
        machine.commits["same"],
        "--out",
        str(out),
    )
    assert code == 2
    assert "operating system" in capsys.readouterr().err
    assert not (out / "after").exists()


def test_an_error_the_tool_does_not_expect_exits_2_not_1(
    machine: Machine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit 1 means the builds differ; a run that could not finish exits 2."""
    tool = _load_tool()

    def broken(arguments: Any) -> int:
        raise RuntimeError("the run stopped")

    monkeypatch.setattr(tool, "run_both", broken)
    try:
        code: int | str = tool.main(
            [
                "run",
                "--settings",
                str(machine.settings),
                "--before",
                machine.commits["before"],
                "--after",
                machine.commits["same"],
                "--out",
                str(machine.root / "out"),
            ]
        )
    except Exception as error:  # noqa: BLE001 - the escape is what is checked
        code = f"raised {type(error).__name__}"
    assert code == 2
    assert "the run stopped" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("before", "threads", "message"),
    [("same", "5", "commit"), ("before", "4", "thread")],
    ids=["other_commit", "other_threads"],
)
def test_a_reused_run_must_be_the_before_commit_s_with_its_thread_count(
    machine: Machine,
    capsys: pytest.CaptureFixture[str],
    before: str,
    threads: str,
    message: str,
) -> None:
    reused = _finished_run(machine, threads=5)
    out = machine.root / "out"
    code = _run(
        machine,
        "--before",
        machine.commits[before],
        "--reuse-before",
        str(reused),
        "--after",
        machine.commits["same"],
        "--out",
        str(out),
        "--threads",
        threads,
    )
    assert code == 2
    assert message in capsys.readouterr().err
    assert not (out / "after").exists()
