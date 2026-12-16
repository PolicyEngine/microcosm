"""Contracts for executing every test environment in one CI workflow."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from test_support.paths import paths_for
from tools import ci_test_plan

_ROOT = paths_for("microcosm-build").repository
_TEST_WORKFLOW = _ROOT / ".github/workflows/test.yml"
_LEGACY_INTEGRATION_WORKFLOW = _ROOT / ".github/workflows/integration-tests.yml"
_INTEGRATION_SCRIPT = _ROOT / "tools/run_integration_tests.sh"
_ENGINE_RUNNER = _ROOT / "tools/run_engine_test_categories.py"
_LEGACY_TEST_GROUPS = _ROOT / "tools/ci_test_groups.py"
_LEGACY_CHANGE_CLASSIFIER = _ROOT / "tools/classify_ci_changes.py"
_ENGINE_FREE_SCRIPT = _ROOT / "tools/run_engine_free_tests.sh"
_ENGINE_US_SCRIPT = _ROOT / "tools/run_engine_us_tests.sh"
_ENGINE_US_SUMMARY_SCRIPT = _ROOT / "tools/add_engine_us_timing_summary.sh"
_ENGINE_UK_SCRIPT = _ROOT / "tools/run_engine_uk_tests.sh"
_INSTALLED_EMITTER_SCRIPT = _ROOT / "tools/run_installed_emitter_tests.sh"
_INSTALLED_EMITTER_PINS = _ROOT / "tools/installed-emitter"
_LEGACY_CI_RESULTS_SCRIPT = _ROOT / "tools/require_ci_results.sh"
_AGENT_GUIDE = _ROOT / "docs/agent-guide.md"
_AGENT_POINTERS = (_ROOT / "AGENTS.md", _ROOT / "CLAUDE.md")
_AGENT_POINTER_TEXT = (
    "# Microcosm agent instructions\n\n"
    "The canonical instructions for every coding agent are in "
    "[docs/agent-guide.md](docs/agent-guide.md).\n"
)

_WORKFLOW_SCRIPTS = (
    _ENGINE_FREE_SCRIPT,
    _ENGINE_US_SCRIPT,
    _ENGINE_US_SUMMARY_SCRIPT,
    _ENGINE_UK_SCRIPT,
    _INTEGRATION_SCRIPT,
    _INSTALLED_EMITTER_SCRIPT,
)


def test_tests_workflow_selects_every_test_environment() -> None:
    workflow = _TEST_WORKFLOW.read_text(encoding="utf-8")
    scripts = "\n".join(path.read_text(encoding="utf-8") for path in _WORKFLOW_SCRIPTS)
    engine_runner = _ENGINE_RUNNER.read_text(encoding="utf-8")

    assert not _LEGACY_INTEGRATION_WORKFLOW.exists()
    assert "push:" in workflow
    assert "pull_request:" in workflow
    assert "workflow_dispatch:" not in workflow
    assert "  integration-uk:\n" in workflow
    for job in {spec.job for spec in ci_test_plan.TEST_GROUPS.values()}:
        assert f"  {job}:\n" in workflow
    assert "uv sync --all-packages --locked --extra uk" in scripts
    assert "list-job integration-uk" in scripts
    assert "--run-integration" in scripts
    assert "reporting_groups_for_job" in engine_runner


def test_only_the_after_merge_uk_job_waits_for_a_push_to_main() -> None:
    """UK engine tests too slow for every pull request run after merge only."""
    jobs = yaml.safe_load(_TEST_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    after_merge = jobs["engine-uk-after-merge"]

    assert after_merge["if"] == "github.event_name == 'push'"
    assert after_merge["if"] == ci_test_plan.selection_condition(
        "engine-uk-after-merge"
    )
    assert "needs" not in after_merge
    # ci waits for it: a push must run it, and any other event skips it.
    assert "engine-uk-after-merge" in jobs["ci"]["needs"]
    assert after_merge["steps"][-1]["run"] == (
        "bash tools/run_engine_uk_tests.sh engine-uk-after-merge"
    )
    assert [
        step["run"]
        for step in jobs["engine-uk"]["steps"]
        if "run_engine_uk_tests" in step.get("run", "")
    ] == ["bash tools/run_engine_uk_tests.sh engine-uk ${{ matrix.shard }}"]
    assert [
        name for name, job in jobs.items() if "event_name" in str(job.get("if", ""))
    ] == ["engine-uk-after-merge"]


def test_integration_job_is_uk_selected_and_read_only() -> None:
    workflow = _TEST_WORKFLOW.read_text(encoding="utf-8")
    integration = workflow.split("\n  integration-uk:\n", maxsplit=1)[1].split(
        "\n  wheels:\n", maxsplit=1
    )[0]

    assert "needs: select-countries" in integration
    assert "if: needs['select-countries'].outputs.run_uk == 'true'" in integration
    assert "timeout-minutes: 20" in integration
    assert "permissions:\n      contents: read" in integration
    assert "persist-credentials: false" in integration
    assert "environment:" not in integration
    assert "head.repo.full_name" not in integration
    assert "HF_STAGING_READ_TOKEN: ${{ secrets.HF_STAGING_READ_TOKEN }}" in integration
    assert "run: bash tools/run_integration_tests.sh" in integration


def test_installed_emitter_job_tests_two_releases_without_secrets() -> None:
    """One job, without a matrix or secrets, runs the installed-emitter runner.

    Which releases it installs, and how it runs them, is tested in
    ``test_installed_emitter_releases``."""
    job = yaml.safe_load(_TEST_WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "installed-emitter"
    ]
    constrained = _requirement_lines(_INSTALLED_EMITTER_PINS / "constraints.txt")

    assert "strategy" not in job
    assert "needs" not in job
    assert "environment" not in job
    assert job["permissions"] == {"contents": "read"}
    assert "secrets." not in yaml.safe_dump(job)
    assert {"persist-credentials": False} in [step.get("with") for step in job["steps"]]
    assert [step["run"] for step in job["steps"] if "run" in step] == [
        "uv sync --all-packages --locked",
        f"bash {_INSTALLED_EMITTER_SCRIPT.relative_to(_ROOT)}",
    ]
    assert any(line.startswith("huggingface-hub==") for line in constrained)
    for line in constrained:
        assert re.fullmatch(r"[a-z0-9-]+==\d+(\.\d+)*", line), line


def _requirement_lines(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_every_workflow_job_caps_its_runtime() -> None:
    """A hung job must not hold an org-shared runner for GitHub's 6-hour default."""
    jobs = yaml.safe_load(_TEST_WORKFLOW.read_text(encoding="utf-8"))["jobs"]

    assert jobs
    for name, job in jobs.items():
        cap = job.get("timeout-minutes")
        # A literal number of minutes below GitHub's 360-minute default.
        assert type(cap) is int and 0 < cap < 360, name


def test_every_workflow_job_runs_on_one_pinned_image_with_uv_managed_python() -> None:
    """A job's image and interpreter must not depend on which runner GitHub assigns.

    ``ubuntu-latest`` moves between images, and uv takes an image's own Python
    when it holds no managed one, so a leg can run a patch release that
    predates a fix its tests need.
    """
    workflow = yaml.safe_load(_TEST_WORKFLOW.read_text(encoding="utf-8"))

    assert workflow["env"]["UV_MANAGED_PYTHON"] == "1"
    images = {name: job.get("runs-on") for name, job in workflow["jobs"].items()}
    assert images
    assert set(images.values()) == {"ubuntu-24.04"}, images


def test_workflow_uses_one_country_selector_only_for_country_jobs() -> None:
    workflow = _TEST_WORKFLOW.read_text(encoding="utf-8")
    selector = workflow.split("\n  select-countries:\n", maxsplit=1)[1].split(
        "\n  lint:\n", maxsplit=1
    )[0]
    engine_free = workflow.split("\n  engine-free:\n", maxsplit=1)[1].split(
        "\n  engine-us:\n", maxsplit=1
    )[0]
    engine_us = workflow.split("\n  engine-us:\n", maxsplit=1)[1].split(
        "\n  engine-uk:\n", maxsplit=1
    )[0]
    engine_uk = workflow.split("\n  engine-uk:\n", maxsplit=1)[1].split(
        "\n  integration-uk:\n", maxsplit=1
    )[0]

    assert "  changes:\n" not in workflow
    assert "  ci-ok:\n" not in workflow
    assert "  select-countries:\n" in workflow
    assert "permissions:\n      contents: read\n      pull-requests: read" in selector
    assert "run_us: ${{ steps.plan.outputs.run_us }}" in workflow
    assert "run_uk: ${{ steps.plan.outputs.run_uk }}" in workflow
    assert "run: python3 tools/ci_test_plan.py select-countries" in workflow
    assert "needs:" not in engine_free
    assert "RUN_US" not in engine_free
    assert "RUN_UK" not in engine_free
    assert "needs: select-countries" in engine_us
    assert "if: needs['select-countries'].outputs.run_us == 'true'" in engine_us
    assert "needs: select-countries" in engine_uk
    assert "if: needs['select-countries'].outputs.run_uk == 'true'" in engine_uk
    assert not _LEGACY_CHANGE_CLASSIFIER.exists()
    assert not _LEGACY_TEST_GROUPS.exists()
    assert not _LEGACY_CI_RESULTS_SCRIPT.exists()


def test_workflow_invokes_versioned_shell_scripts_without_inline_blocks() -> None:
    workflow = _TEST_WORKFLOW.read_text(encoding="utf-8")

    assert "run: |" not in workflow
    for path in _WORKFLOW_SCRIPTS:
        relative = path.relative_to(_ROOT)
        assert f"run: bash {relative}" in workflow
        assert path.read_text(encoding="utf-8").startswith(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
        )


def test_country_engine_jobs_bound_their_process_concurrency() -> None:
    """Country-engine tests should bound their peak memory use."""
    engine_free = _ENGINE_FREE_SCRIPT.read_text(encoding="utf-8")
    engine_us = _ENGINE_US_SCRIPT.read_text(encoding="utf-8")
    engine_uk = _ENGINE_UK_SCRIPT.read_text(encoding="utf-8")

    assert "-n 4 --dist loadfile" in engine_free
    assert "-m tools.run_engine_test_categories" in engine_us
    assert "--json-report engine-us-timings.json" in engine_us
    assert "--markdown-report engine-us-timings.md" in engine_us
    assert "-n 2" not in engine_us
    assert "--dist loadfile" not in engine_us
    assert "-n 2" not in engine_uk
    assert "--dist loadfile" not in engine_uk


def test_ordinary_jobs_report_the_first_failure_with_test_names() -> None:
    """CI must identify each test and finish reporting the first failure."""
    engine_runner = _ENGINE_RUNNER.read_text(encoding="utf-8")
    engine_free = _ENGINE_FREE_SCRIPT.read_text(encoding="utf-8")
    engine_uk = _ENGINE_UK_SCRIPT.read_text(encoding="utf-8")

    for ordinary_job in (engine_free, engine_uk):
        assert "-v --tb=short --maxfail=1" in ordinary_job
    for option in ('"-v"', '"--tb=short"', '"--maxfail=1"'):
        assert option in engine_runner


def test_agent_entrypoints_share_one_provider_neutral_guide() -> None:
    guide = _AGENT_GUIDE.read_text(encoding="utf-8")

    for pointer in _AGENT_POINTERS:
        assert pointer.read_text(encoding="utf-8") == _AGENT_POINTER_TEXT
    assert "tools/ci_test_plan.py" in guide
    assert "only authority" in guide
    assert "tools/classify_ci_changes.py" not in guide
    assert "tools/ci_test_groups.py" not in guide
    assert "ci-ok" not in guide
    assert "Claude" not in guide
    assert "Codex" not in guide


def test_each_shard_uploads_the_junit_reports_record_file_seconds_reads() -> None:
    """Each leg of a sharded job passes its shard to its runner script, which
    has pytest write JUnit XML reports below the plan's report directory. The
    leg uploads that directory, even when a test failed, under the artifact
    name ``record-file-seconds`` reads, and no other artifact of the run has a
    name of that form."""

    jobs = yaml.safe_load(_TEST_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    directory = ci_test_plan.TEST_REPORT_DIRECTORY
    uploaded_names = []
    for job in ci_test_plan.SHARD_COUNTS:
        steps = jobs[job]["steps"]
        runs = [
            step["run"] for step in steps if "tools/run_engine_" in step.get("run", "")
        ]
        uploads = [
            step["with"]
            for step in steps
            if step.get("uses", "").startswith("actions/upload-artifact@")
            and step.get("if") == "always()"
            and step["with"].get("path") == f"{directory}/"
        ]

        assert len(runs) == 1 and runs[0].endswith(" ${{ matrix.shard }}"), job
        assert [upload["name"] for upload in uploads] == [
            ci_test_plan.shard_artifact_name(
                job, "${{ matrix.shard }}", "${{ matrix.python-version }}"
            )
        ]
    for job in jobs.values():
        uploaded_names.extend(
            step["with"]["name"]
            for step in job.get("steps", ())
            if step.get("uses", "").startswith("actions/upload-artifact@")
        )
    report_names = [
        name for name in uploaded_names if "-shard-" in name and "-python-" in name
    ]
    assert sorted(report_names) == sorted(
        ci_test_plan.shard_artifact_name(
            job, "${{ matrix.shard }}", "${{ matrix.python-version }}"
        )
        for job in ci_test_plan.SHARD_COUNTS
    )

    scripts = {
        "engine-free": _ENGINE_FREE_SCRIPT.read_text(encoding="utf-8"),
        "engine-us": _ENGINE_US_SCRIPT.read_text(encoding="utf-8"),
        "engine-uk": _ENGINE_UK_SCRIPT.read_text(encoding="utf-8"),
    }
    assert f"--junitxml={directory}/engine-free.xml" in scripts["engine-free"]
    assert f"--test-reports {directory}" in scripts["engine-us"]
    assert f'--junitxml="{directory}/$job.xml"' in scripts["engine-uk"]


def _run_with_stand_in_uv(
    tmp_path: Path,
    script: Path,
    arguments: tuple[str, ...],
    listing_status: int,
    listing_output: str = "a/test_one.py\nb/test_two.py\n",
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run a copy of a runner script with a stand-in ``uv`` first on ``PATH``.

    The stand-in records each call. Asked for ``list-job``, it prints
    ``listing_output`` and exits with ``listing_status``; other calls exit 0.
    The copy drops ``/usr/bin/time -v``, which macOS's ``time`` lacks.
    """

    uv = tmp_path / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$*" >> "$0.calls"\n'
        'case "$*" in *list-job*) printf \'%s\' "$LISTING"; '
        f"exit {listing_status} ;; esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    source = script.read_text(encoding="utf-8")
    if script != _INTEGRATION_SCRIPT:
        assert source.count("/usr/bin/time -v uv ") == 1
    copy = tmp_path / script.name
    copy.write_text(source.replace("/usr/bin/time -v uv ", "uv "), encoding="utf-8")
    bash = shutil.which("bash")
    assert bash is not None
    run = subprocess.run(
        [bash, str(copy), *arguments],
        cwd=tmp_path,
        env={"PATH": str(tmp_path), "LISTING": listing_output},
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
        timeout=60,
    )
    calls_file = tmp_path / "uv.calls"
    calls = (
        calls_file.read_text(encoding="utf-8").splitlines()
        if calls_file.exists()
        else []
    )
    return run, calls


@pytest.mark.parametrize(
    ("script", "arguments", "listing", "report"),
    [
        (
            _ENGINE_FREE_SCRIPT,
            ("2",),
            "list-job engine-free --shard 2",
            "--junitxml=test-reports/engine-free.xml",
        ),
        (_ENGINE_FREE_SCRIPT, (), "list-job engine-free", None),
        (
            _ENGINE_UK_SCRIPT,
            ("engine-uk", "3"),
            "list-job engine-uk --shard 3",
            "--junitxml=test-reports/engine-uk.xml",
        ),
        (
            _ENGINE_UK_SCRIPT,
            ("engine-uk-after-merge",),
            "list-job engine-uk-after-merge",
            "--junitxml=test-reports/engine-uk-after-merge.xml",
        ),
    ],
)
def test_a_runner_script_runs_the_files_its_listing_prints(
    tmp_path: Path,
    script: Path,
    arguments: tuple[str, ...],
    listing: str,
    report: str | None,
) -> None:
    run, calls = _run_with_stand_in_uv(tmp_path, script, arguments, listing_status=0)

    assert run.returncode == 0, run.stdout + run.stderr
    assert calls[0] == f"run --no-sync python tools/ci_test_plan.py {listing}"
    (pytest_call,) = calls[1:]
    assert pytest_call.startswith("run --no-sync pytest a/test_one.py b/test_two.py ")
    if report is not None:
        assert report in pytest_call


@pytest.mark.parametrize(
    ("script", "arguments"),
    [(_ENGINE_FREE_SCRIPT, ("2",)), (_ENGINE_UK_SCRIPT, ("engine-uk", "3"))],
)
def test_a_runner_script_stops_when_its_listing_fails(
    tmp_path: Path, script: Path, arguments: tuple[str, ...]
) -> None:
    """Read through ``< <(...)``, a failed listing would leave pytest no file
    argument, and pytest would run its default paths instead."""

    run, calls = _run_with_stand_in_uv(tmp_path, script, arguments, listing_status=2)

    assert run.returncode == 2, run.stdout + run.stderr
    assert [call for call in calls if "pytest" in call] == []


@pytest.mark.parametrize("listing_output", ["", "a/test_one.py\n"])
def test_integration_runner_stops_when_its_listing_fails(
    tmp_path: Path, listing_output: str
) -> None:
    """A failed listing must stop the runner even after printing a file."""
    run, calls = _run_with_stand_in_uv(
        tmp_path,
        _INTEGRATION_SCRIPT,
        (),
        listing_status=2,
        listing_output=listing_output,
    )

    assert run.returncode == 2, run.stdout + run.stderr
    assert calls == [
        "sync --all-packages --locked --extra uk",
        "run --no-sync python tools/ci_test_plan.py list-job integration-uk",
    ]


def test_integration_runner_runs_only_the_listed_files(tmp_path: Path) -> None:
    run, calls = _run_with_stand_in_uv(
        tmp_path, _INTEGRATION_SCRIPT, (), listing_status=0
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert calls == [
        "sync --all-packages --locked --extra uk",
        "run --no-sync python tools/ci_test_plan.py list-job integration-uk",
        "run --no-sync pytest a/test_one.py b/test_two.py "
        "--run-integration -q -s -p no:cacheprovider",
    ]
