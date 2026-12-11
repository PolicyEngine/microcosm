#!/usr/bin/env python3
"""Define, validate, select, and describe the complete CI test plan."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import statistics
import sys
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "packages"
WORKFLOW = ROOT / ".github" / "workflows" / "test.yml"
API_ROOT = "https://api.github.com"


@dataclass(frozen=True)
class TestGroup:
    """One directory-defined test group and its complete CI ownership.

    ``after_merge`` marks a group too slow for every pull request: its job
    runs on pushes to ``main`` only, after merge (:func:`after_merge_job`).
    """

    directory: tuple[str, str]
    job: str
    country: str
    report_category: str | None = None
    engine_module: str | None = None
    integration: bool = False
    after_merge: bool = False


# This registry is the only authority for test directories, country ownership,
# CI job assignment, engine dependencies, integration collection, and US
# timing-report categories. Consumers must query or import it rather than
# maintaining parallel mappings.
TEST_GROUPS = {
    "engine-free-shared": TestGroup(("engine_free", "shared"), "engine-free", "shared"),
    "engine-free-us": TestGroup(("engine_free", "us"), "engine-free", "us"),
    "engine-free-uk": TestGroup(("engine_free", "uk"), "engine-free", "uk"),
    "engine-contract-us": TestGroup(
        ("engine_contract", "us"),
        "engine-us",
        "us",
        report_category="contract",
        engine_module="policyengine_us",
    ),
    "engine-scenario-us": TestGroup(
        ("engine_scenario", "us"),
        "engine-us",
        "us",
        report_category="scenario",
        engine_module="policyengine_us",
    ),
    "engine-workflow-us": TestGroup(
        ("engine_workflow", "us"),
        "engine-us",
        "us",
        report_category="workflow",
        engine_module="policyengine_us",
    ),
    "engine-uk": TestGroup(
        ("engine", "uk"), "engine-uk", "uk", engine_module="policyengine_uk"
    ),
    # UK engine tests too slow for every pull request: the engine-uk-after-merge
    # job runs them on pushes to main only, after merge (microcosm#931). ``ci``
    # needs the job, and passes its skip on any other event.
    "engine-after-merge-uk": TestGroup(
        ("engine_after_merge", "uk"),
        "engine-uk-after-merge",
        "uk",
        engine_module="policyengine_uk",
        after_merge=True,
    ),
    "integration-uk": TestGroup(
        ("integration", "uk"),
        "integration-uk",
        "uk",
        engine_module="policyengine_uk",
        integration=True,
    ),
    # Tests that start the separately installed microcosm-emitter. Their
    # runner installs each release they cover and passes --run-integration.
    "installed-emitter-shared": TestGroup(
        ("installed_emitter", "shared"),
        "installed-emitter",
        "shared",
        integration=True,
    ),
}
GROUP_BY_DIRECTORY = {spec.directory: name for name, spec in TEST_GROUPS.items()}
JOBS = tuple(dict.fromkeys(spec.job for spec in TEST_GROUPS.values()))
WORKFLOW_INFRASTRUCTURE_JOBS = {
    "select-countries": "selects the country-specific test categories",
    "lint": "runs static checks and verifies this test plan",
    "wheels": "builds and inspects distribution archives",
    "ci": "reports one result for all the other jobs, for the main ruleset to require",
}
# ``ci`` gives the ``main`` ruleset one check that covers the country jobs. It
# fails unless every other job passed, the selection left it out, or it runs
# after merge and the run is not a push to ``main``. A skipped
# matrix job reports under its unexpanded name (``engine-uk``, not
# ``engine-uk (3.13)``), so a ruleset cannot require ``engine-us`` or
# ``engine-uk`` by name. The ruleset also names the two ``engine-free`` legs
# of shard PLAN_TESTS_SHARD (``engine-free (3.13, 1)`` and
# ``engine-free (3.14, 1)``), which run this plan's tests. A change that breaks
# ``ci`` therefore fails a check the ruleset reads without ``ci``.
AGGREGATE_JOB = "ci"
# The event an after-merge job runs on, and the ``if`` that says so. Such a job
# waits on no selection: a push to ``main`` selects every country.
AFTER_MERGE_EVENT = "push"
AFTER_MERGE_CONDITION = f"github.event_name == '{AFTER_MERGE_EVENT}'"
# The job and step whose outputs say which country jobs a run needs.
SELECTION_JOB = "select-countries"
SELECTION_STEP = "plan"
SELECTION_COMMAND = "python3 tools/ci_test_plan.py select-countries"
# The one ``run`` step of ``ci``, and the context GitHub hands it.
REQUIRE_RESULTS_COMMAND = "python3 tools/ci_test_plan.py require-results"
NEEDS_EXPRESSION = "${{ toJSON(needs) }}"
AGGREGATE_JOB_KEYS = (
    "if",
    "needs",
    "permissions",
    "runs-on",
    "timeout-minutes",
    "steps",
)
# The shell every ``run`` step runs under. GitHub runs an explicit
# ``shell: bash`` as ``bash -eo pipefail``, and a step with no shell as
# ``bash -e``, where a pipe hides the exit status of the command that feeds it.
WORKFLOW_DEFAULTS = {"run": {"shell": "bash"}}
# Step conditions that run a step whenever its job is still passing.
STEP_CONDITIONS = ("always()", "!cancelled()", "success()")
# The tests of this plan, and the job that must run them. The ruleset reads
# that job without ``ci``, so the tests of the code ``ci`` runs stay in it.
PLAN_TESTS = "packages/microcosm-build/tests/engine_free/shared/test_ci_test_plan.py"
PLAN_TESTS_JOB = "engine-free"
# The job that ``tools/run_engine_test_categories.py`` runs, and the only
# report categories it runs: contract and scenario files in batches, then each
# workflow file in a fresh process. The runner refuses to start unless its
# tasks hold each file the plan lists for the job exactly once, and ``verify``
# refuses a group of the job that the runner never runs.
US_RUNNER_JOB = "engine-us"
US_RUNNER_CATEGORIES = ("contract", "scenario", "workflow")
# Jobs whose test files are split across several legs of each Python version,
# called shards, and into how many. The leg with matrix value ``shard: <i>``
# runs the files that ``list-job <job> --shard <i>`` prints, and
# ``shard_assignment`` decides which files those are.
SHARD_COUNTS = {"engine-free": 6, "engine-us": 8, "engine-uk": 3}
# For each sharded job, the job that checks its legs' test reports. It runs
# after every leg passed, and fails unless each file the plan lists for the job
# ran, or pytest skipped it whole while collecting it, in exactly one shard of
# each Python version and every test those legs collected finished.
SHARD_CHECK_JOBS = {f"{job}-shards": job for job in SHARD_COUNTS}
# The shard that runs PLAN_TESTS. The main ruleset names that shard's legs of
# PLAN_TESTS_JOB, for the reason the comment on AGGREGATE_JOB gives.
PLAN_TESTS_SHARD = 1
# The seconds each test file took in CI, by repository path. The assignment
# balances these; ``record-file-seconds`` rewrites the table from a run's
# reports.
FILE_SECONDS_PATH = ROOT / "tools" / "ci_test_file_seconds.json"
# The directory a leg's pytest processes write their reports to (pytest's
# ``--shard-report``), the directory the check job downloads every leg's
# reports to, and the version of the reports' layout.
SHARD_REPORT_DIRECTORY = "test-reports"
SHARD_REPORTS_DOWNLOAD = "shard-reports"
SHARD_REPORT_SCHEMA_VERSION = 1
# Errors ``check-shards`` prints before it gives the count of the rest.
SHOWN_ERRORS_LIMIT = 60
# GitHub lists at most this many files of one pull request.
LISTED_FILES_LIMIT = 3000

DOC_PREFIXES = ("docs/",)
DOC_FILES = {"LICENSE"}
DOC_SUFFIXES = {".md", ".rst"}

RequestJSON = Callable[[str, str], Any]

# A word of a file name: a maximal run of ASCII letters.
_WORD = re.compile(r"[A-Za-z]+")
# Line breaks in YAML 1.1 (PyYAML) that YAML 1.2 reads as ordinary characters.
_YAML_1_1_LINE_BREAKS = "\x85\u2028\u2029"


def plan_jobs() -> tuple[str, ...]:
    """Return every workflow job the plan declares, except the aggregate job."""

    return tuple(
        name
        for name in (*WORKFLOW_INFRASTRUCTURE_JOBS, *JOBS, *SHARD_CHECK_JOBS)
        if name != AGGREGATE_JOB
    )


def _tested_job(job: object) -> object:
    """Return the job whose tests ``job`` runs: the sharded job that a shard
    check job checks, or ``job`` itself."""

    return SHARD_CHECK_JOBS.get(job, job) if isinstance(job, str) else job


def after_merge_job(job: object) -> bool:
    """Say whether one job runs on pushes to ``main`` only, after merge.

    It does when it runs test groups and every one of them is marked
    ``after_merge``, or when it checks the shards of such a job. ``verify``
    refuses a job whose groups disagree.
    """

    specs = [spec for spec in TEST_GROUPS.values() if spec.job == _tested_job(job)]
    return bool(specs) and all(spec.after_merge for spec in specs)


def after_merge_errors() -> tuple[str, ...]:
    """Return an error for each job whose test groups disagree on running
    after merge, since its ``if`` cannot follow both."""

    return tuple(
        f"{job}: its test groups must all run after merge, or none of them"
        for job in JOBS
        if len({spec.after_merge for spec in TEST_GROUPS.values() if spec.job == job})
        > 1
    )


def selection_output(job: object) -> str | None:
    """Return the selection output that decides whether one job runs.

    A job whose every test group needs the same country's engine runs only
    when ``select-countries`` reports that country, unless it runs after
    merge: a push to ``main`` selects every country, so no output decides it.
    The job that checks a sharded job's shards runs when that job does. Every
    other job always runs, and this returns ``None`` for both.
    """

    if after_merge_job(job):
        return None
    specs = [spec for spec in TEST_GROUPS.values() if spec.job == _tested_job(job)]
    countries = {spec.country for spec in specs}
    if len(countries) == 1 and all(spec.engine_module for spec in specs):
        return f"run_{countries.pop()}"
    return None


def selection_errors() -> tuple[str, ...]:
    """Return errors for jobs that wait on an output the selection never writes."""

    written = set(select_countries(()))
    return tuple(
        f"{job}: the selection writes no {output} output"
        for job in JOBS
        if (output := selection_output(job)) is not None and output not in written
    )


def plan_tests_errors() -> tuple[str, ...]:
    """Return errors unless ``engine-free`` runs this plan's own tests.

    The selection must not decide that job. The root ``conftest.py`` leaves a
    group's files out when the group needs an engine the environment lacks,
    or holds integration tests and pytest runs without ``--run-integration``.
    """

    path = ROOT / PLAN_TESTS
    group = group_name_for_test_path(path)
    spec = TEST_GROUPS.get(group) if group is not None else None
    if (
        path in test_files()
        and spec is not None
        and spec.job == PLAN_TESTS_JOB
        and spec.engine_module is None
        and not spec.integration
        and not spec.after_merge
        and selection_condition(PLAN_TESTS_JOB) is None
    ):
        return ()
    return (
        f"{PLAN_TESTS}: {PLAN_TESTS_JOB} must run this file, the plan's own "
        "tests, on every pull request, because the main ruleset reads that job "
        f"without {AGGREGATE_JOB}. If the tests moved, update PLAN_TESTS",
    )


def us_runner_errors() -> tuple[str, ...]:
    """Return an error for each ``US_RUNNER_JOB`` group the US runner never runs.

    For each category in ``US_RUNNER_CATEGORIES``, the runner runs the one
    group that ``reporting_groups_for_job`` maps the category to. So it never
    runs a group with no report category or with another one, nor a group
    whose category a later group also reports.
    """

    runs = {
        group
        for category, group in reporting_groups_for_job(US_RUNNER_JOB).items()
        if category in US_RUNNER_CATEGORIES
    }
    return tuple(
        f"{name}: the US runner never runs this group, since it runs one "
        f"{US_RUNNER_JOB} group for each report category in "
        f"{', '.join(US_RUNNER_CATEGORIES)}"
        for name, spec in TEST_GROUPS.items()
        if spec.job == US_RUNNER_JOB and name not in runs
    )


def selection_condition(job: object) -> str | None:
    """Return the ``if`` the workflow must give one job, or ``None`` for no ``if``.

    An after-merge job's is :data:`AFTER_MERGE_CONDITION`; a job the selection
    decides reads its output.
    """

    if after_merge_job(job):
        return AFTER_MERGE_CONDITION
    output = selection_output(job)
    if output is None:
        return None
    return f"needs['{SELECTION_JOB}'].outputs.{output} == 'true'"


def load_workflow(source: str) -> object:
    """Parse workflow YAML, and refuse three things GitHub may read differently.

    PyYAML keeps the last of two keys it reads as one and says nothing,
    applies merge keys (``<<``), which GitHub's docs do not list beside anchors
    and aliases, and reads U+0085, U+2028 and U+2029 as line breaks, which YAML
    1.2 does not. PyYAML reads two keys as one when it builds the same value
    from them, as it does from ``NO`` and ``OFF``. The import sits here because
    ``select-countries`` and ``ci`` run this module on bare ``python3``, where
    PyYAML may not exist.
    """

    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict:
        written: dict[object, str] = {}
        for key, _ in node.value:
            if key.tag == "tag:yaml.org,2002:merge":
                problem = "a mapping uses a merge key (`<<`)"
            elif not isinstance(key, yaml.ScalarNode):
                problem = "a mapping uses a list or a mapping as a key"
            else:
                value = loader.construct_object(key)
                if value not in written:
                    written[value] = key.value
                    continue
                problem = (
                    f"a mapping sets `{key.value}` twice"
                    if written[value] == key.value
                    else f"PyYAML reads `{written[value]}` and `{key.value}` as one key"
                )
            raise yaml.constructor.ConstructorError(None, None, problem, key.start_mark)
        return loader.construct_mapping(node, deep=True)

    Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    for number, line in enumerate(source.split("\n"), start=1):
        for character in _YAML_1_1_LINE_BREAKS:
            if character in line:
                raise ValueError(
                    f"workflow line {number} holds U+{ord(character):04X}, which "
                    "PyYAML reads as a line break and YAML 1.2 does not"
                )
    try:
        return yaml.load(source, Loader=Loader)
    except yaml.YAMLError as error:
        raise ValueError(f"workflow fails to load: {error}") from error


def _job_needs(job: Mapping[object, object]) -> tuple[str, ...] | None:
    """Return the jobs one job needs.

    Return ``None`` unless ``needs`` holds a job name or a list of them.
    """

    needs = job.get("needs", [])
    if isinstance(needs, str):
        return (needs,)
    if isinstance(needs, list) and all(isinstance(name, str) for name in needs):
        return tuple(needs)
    return None


def _job_steps(job: Mapping[object, object]) -> list[Mapping[object, object]] | None:
    """Return one job's steps, or ``None`` unless ``steps`` holds a list of mappings."""

    steps = job.get("steps", [])
    if isinstance(steps, list) and all(isinstance(step, Mapping) for step in steps):
        return steps
    return None


def _steps_within(steps: object) -> Iterator[Mapping[object, object]]:
    """Yield every step, and every step that a step groups in a list."""

    for step in steps if isinstance(steps, list) else ():
        if isinstance(step, Mapping):
            yield step
            for value in step.values():
                yield from _steps_within(value)


def _skips_while_passing(step: Mapping[object, object]) -> bool:
    """Say whether a step's ``if`` falls outside ``STEP_CONDITIONS``."""

    condition = step.get("if", "success()")
    if not isinstance(condition, str):
        return True
    text = condition.strip(" ")
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2].strip(" ")
    return text not in STEP_CONDITIONS


def _aggregate_errors(
    job: Mapping[object, object],
    needs: Sequence[str],
    steps: Sequence[Mapping[object, object]],
    others: Sequence[object],
) -> list[str]:
    """Return errors unless ``ci`` always runs, needs every other job, and
    does nothing but check out the repository and run ``require-results``."""

    errors: list[str] = []
    if job.get("if") != "always()":
        errors.append(
            f"{AGGREGATE_JOB}: `if` must read always(), because GitHub reports a "
            "skipped required check as passing"
        )
    errors.extend(
        f"{AGGREGATE_JOB}: needs must list {name}"
        for name in others
        if name not in needs
    )
    errors.extend(
        f"{AGGREGATE_JOB}: needs lists {name}, which the workflow does not declare"
        for name in needs
        if name not in others
    )
    if any(key not in AGGREGATE_JOB_KEYS for key in job):
        errors.append(
            f"{AGGREGATE_JOB}: job may set only {', '.join(AGGREGATE_JOB_KEYS)}"
        )
    checkout, run = steps if len(steps) == 2 else ({}, {})
    if not str(checkout.get("uses")).startswith("actions/checkout@") or any(
        key not in ("name", "uses", "with") for key in checkout
    ):
        errors.append(
            f"{AGGREGATE_JOB}: steps must be a checkout that sets only `name`, "
            "`uses` and `with`, then one `run` step"
        )
    elif (
        run.get("run") != REQUIRE_RESULTS_COMMAND
        or run.get("env") != {"NEEDS": NEEDS_EXPRESSION}
        or any(key not in ("name", "env", "run") for key in run)
    ):
        errors.append(
            f"{AGGREGATE_JOB}: its `run` step must set `run` to "
            f"`{REQUIRE_RESULTS_COMMAND}` on one line, `env` to NEEDS: "
            f"{NEEDS_EXPRESSION} alone, and no other key but `name`"
        )
    return errors


def _sharded_job_errors(name: str, job: Mapping[object, object]) -> list[str]:
    """Return an error unless a sharded job's matrix runs each of its shards."""

    strategy = job.get("strategy")
    matrix = strategy.get("matrix") if isinstance(strategy, Mapping) else None
    shards = matrix.get("shard") if isinstance(matrix, Mapping) else None
    wanted = list(range(1, SHARD_COUNTS[name] + 1))
    if (
        not isinstance(shards, list)
        or [type(shard) for shard in shards] != [int] * len(wanted)
        or shards != wanted
    ):
        return [
            f"{name}: strategy.matrix.shard must list 1 to {SHARD_COUNTS[name]}, "
            "the shards the plan splits its files into"
        ]
    return []


def _shard_check_job_errors(
    name: str, needs: Sequence[str], steps: Sequence[Mapping[object, object]]
) -> list[str]:
    """Return errors unless a shard check job waits for every leg of its
    sharded job and runs the check of their reports."""

    job = SHARD_CHECK_JOBS[name]
    command = shard_check_command(job)
    errors: list[str] = []
    if job not in needs:
        errors.append(f"{name}: needs must list {job}, whose reports it checks")
    if not any(step.get("run") == command for step in steps):
        errors.append(f"{name}: a step must run `{command}` on one line")
    return errors


def _selection_job_errors(
    job: Mapping[object, object], steps: Sequence[Mapping[object, object]]
) -> list[str]:
    """Return errors unless the selection job publishes what its step writes."""

    errors: list[str] = []
    wanted = {
        output: f"${{{{ steps.{SELECTION_STEP}.outputs.{output} }}}}"
        for output in select_countries(())
    }
    outputs = job.get("outputs")
    if not isinstance(outputs, Mapping) or any(
        outputs.get(output) != value for output, value in wanted.items()
    ):
        errors.append(
            f"{SELECTION_JOB}: outputs must map each of {', '.join(wanted)} to "
            f"`${{{{ steps.{SELECTION_STEP}.outputs.<its name> }}}}`"
        )
    plans = [step for step in steps if step.get("id") == SELECTION_STEP]
    if len(plans) != 1 or plans[0].get("run") != SELECTION_COMMAND:
        errors.append(
            f"{SELECTION_JOB}: one step with id `{SELECTION_STEP}` must run "
            f"`{SELECTION_COMMAND}` on one line"
        )
    return errors


def workflow_document_errors(document: object) -> tuple[str, ...]:
    """Return an error for each way the parsed workflow breaks the test plan.

    ``document`` holds the workflow as a YAML parser reads it. These rules keep
    a failure from passing. The plan and the workflow declare the same jobs,
    no job or step sets ``continue-on-error``, no step can skip while its job
    passes, every ``run`` step runs under ``bash -eo pipefail``, and no job sets
    ``name``. ``ci`` runs whatever the other jobs report, needs each of them,
    and does nothing but hand their results to ``require-results``. The
    selection job publishes the outputs its ``plan`` step writes. A sharded
    job's matrix runs each of its shards, and the job that checks its shards
    needs it and runs ``check-shards`` on their reports. Two more
    rules keep a run from failing for no fault of its
    pull request. Each other job carries the ``if`` the plan gives it, and
    needs ``select-countries`` when that ``if`` reads its outputs; an
    after-merge job's ``if`` reads the event alone. A job needs only jobs that
    run whenever it runs, so only an after-merge job may need an after-merge
    job.
    """

    jobs = document.get("jobs") if isinstance(document, Mapping) else None
    if not isinstance(jobs, Mapping):
        return ("workflow has no jobs mapping",)
    expected = (*plan_jobs(), AGGREGATE_JOB)
    errors = [
        f"{name}: the test plan doesn't declare this workflow job"
        for name in jobs
        if name not in expected
    ]
    if document.get("defaults") != WORKFLOW_DEFAULTS:
        errors.append(
            "workflow: `defaults` must set `run: shell: bash` and nothing else, "
            "so every `run` step runs under `bash -eo pipefail` and a pipe cannot "
            "hide a failed command"
        )
    errors.extend(
        f"{name}: the workflow lacks this job of the test plan"
        for name in expected
        if name not in jobs
    )
    for name, job in jobs.items():
        if not isinstance(job, Mapping):
            errors.append(f"{name}: job must be a mapping")
            continue
        needs, steps = _job_needs(job), _job_steps(job)
        if needs is None:
            errors.append(f"{name}: needs must be a job name or a list of job names")
            needs = ()
        if steps is None:
            errors.append(f"{name}: steps must be a list of mappings")
            steps = []
        if name == AGGREGATE_JOB:
            others = [other for other in jobs if other != AGGREGATE_JOB]
            errors.extend(_aggregate_errors(job, needs, steps, others))
            continue
        if "continue-on-error" in job:
            errors.append(
                f"{name}: job sets `continue-on-error`, which can let the run "
                "pass when the job fails"
            )
        if "name" in job:
            errors.append(
                f"{name}: job sets `name`, which would report the job under "
                "another check name"
            )
        within = tuple(_steps_within(steps))
        if any("continue-on-error" in step for step in within):
            errors.append(
                f"{name}: a step sets `continue-on-error`, which can let the job "
                "pass when the step fails"
            )
        if any(map(_skips_while_passing, within)):
            errors.append(
                f"{name}: a step sets an `if` other than `always()`, `success()` "
                "or `!cancelled()`. Write `if: always()`, `if: ${{ !cancelled() }}` "
                "or no `if`, so the step runs whenever its job passes"
            )
        if "defaults" in job or any("shell" in step for step in within):
            errors.append(
                f"{name}: job sets `defaults` or a step sets `shell`, which "
                "can replace the workflow's `bash -eo pipefail`"
            )
        if name == SELECTION_JOB:
            errors.extend(_selection_job_errors(job, steps))
        if name in SHARD_COUNTS:
            errors.extend(_sharded_job_errors(name, job))
        if name in SHARD_CHECK_JOBS:
            errors.extend(_shard_check_job_errors(name, needs, steps))
        condition, output = selection_condition(name), selection_output(name)
        if condition is None and "if" in job:
            errors.append(
                f"{name}: job must have no `if`, because the plan runs it on "
                f"every run and {AGGREGATE_JOB} refuses its skip"
            )
        elif condition is not None and job.get("if") != condition:
            errors.append(f"{name}: `if` must read {condition}")
        elif output is not None and SELECTION_JOB not in needs:
            errors.append(f"{name}: needs must list {SELECTION_JOB}")
        errors.extend(
            f"{name}: needs {needed}, which the selection may leave out when "
            f"it runs {name}, and GitHub would then skip {name} too"
            for needed in needs
            if selection_output(needed) not in (None, output)
        )
        errors.extend(
            f"{name}: needs {needed}, which runs only after merge, and GitHub "
            f"would then skip {name} on every pull request"
            for needed in needs
            if after_merge_job(needed) and not after_merge_job(name)
        )
    return tuple(errors)


def _job_result(needs: Mapping[str, object], job: str) -> object:
    entry = needs.get(job)
    return entry.get("result") if isinstance(entry, Mapping) else None


def _unplanned_skip(needs: Mapping[str, object], output: str | None) -> str | None:
    """Say why the selection did not ask for this skip, or ``None`` when it did."""

    if output is None:
        return "but the plan runs it on every run"
    if _job_result(needs, SELECTION_JOB) != "success":
        return f"and {SELECTION_JOB} did not succeed"
    entry = needs.get(SELECTION_JOB)
    outputs = entry.get("outputs") if isinstance(entry, Mapping) else None
    selected = outputs.get(output) if isinstance(outputs, Mapping) else None
    if selected == "false":
        return None
    if selected == "true":
        return f"but {SELECTION_JOB} selected it ({output}=true)"
    return f"and {SELECTION_JOB} did not report {output} as true or false"


def _after_merge_skip(event_name: object) -> str | None:
    """Say why an after-merge job should not have skipped, or ``None`` when it
    skipped as planned: it runs on a push to ``main`` and skips on any other
    event."""

    if not isinstance(event_name, str) or not event_name:
        return "and the run names no event (GITHUB_EVENT_NAME)"
    if event_name == AFTER_MERGE_EVENT:
        return f"but it runs on every {AFTER_MERGE_EVENT} to main"
    return None


def aggregate_result_errors(
    needs: Mapping[str, object],
    *,
    jobs: Sequence[str],
    selected_by: Mapping[str, str],
    after_merge: Collection[str] = frozenset(),
    event_name: str | None = None,
) -> tuple[str, ...]:
    """Return errors unless every job passed, or the selection left it out.

    ``needs`` holds GitHub's ``needs`` context for the aggregate job: one
    entry per needed job with its ``result`` (``success``, ``failure``,
    ``cancelled`` or ``skipped``) and its ``outputs``. ``selected_by`` names
    the selection output that decides each job the selection may leave out. A
    skip passes only when ``selected_by`` names the job, the selection job
    succeeded and that output reads ``false``. ``after_merge`` names the jobs
    that run on pushes to ``main`` only: such a skip passes only when
    ``event_name``, the run's event, names another one. Any other result, a
    missing job and a job outside ``jobs`` each add an error, so the aggregate
    job passes only when every job in ``jobs`` reported, none failed, and
    nothing skipped that the selection or the event asked for.
    """

    errors: list[str] = []
    for job in jobs:
        result = _job_result(needs, job)
        if result == "success":
            continue
        if result is None:
            errors.append(f"{job}: reported no result")
        elif result != "skipped":
            errors.append(f"{job}: {result}")
        else:
            reason = (
                _after_merge_skip(event_name)
                if job in after_merge
                else _unplanned_skip(needs, selected_by.get(job))
            )
            if reason is not None:
                errors.append(f"{job}: skipped, {reason}")
    errors.extend(
        f"{job}: reported a result, but the plan declares no such job"
        for job in needs
        if job not in jobs
    )
    return tuple(errors)


def engine_guard_lines(source: str) -> tuple[int, ...]:
    """Return lines containing country-engine availability checks."""

    engine_modules = {
        spec.engine_module
        for spec in TEST_GROUPS.values()
        if spec.engine_module is not None
    }
    engine_markers = {
        f"requires_{spec.country}"
        for spec in TEST_GROUPS.values()
        if spec.engine_module is not None
    }
    tree = ast.parse(source)
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            first = node.args[0]
            if not (isinstance(first, ast.Constant) and first.value in engine_modules):
                continue
            function = node.func
            if isinstance(function, ast.Attribute) and function.attr in {
                "importorskip",
                "find_spec",
            }:
                lines.add(node.lineno)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for decorator in node.decorator_list:
                expression = (
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                )
                if (
                    isinstance(expression, ast.Attribute)
                    and expression.attr in engine_markers
                ):
                    lines.add(decorator.lineno)
    return tuple(sorted(lines))


def test_files() -> tuple[Path, ...]:
    """Return every test module below a workspace package's test directory."""

    return tuple(
        sorted(
            path
            for package in PACKAGES.iterdir()
            if package.is_dir()
            for path in (package / "tests").rglob("test_*.py")
            if path.is_file()
        )
    )


def _relative_test_parts(path: Path | PurePosixPath) -> tuple[str, ...] | None:
    parts = path.parts
    try:
        tests_index = max(
            index for index, component in enumerate(parts) if component == "tests"
        )
    except ValueError:
        return None
    return parts[tests_index + 1 :]


def group_name_for_collection_path(path: Path | PurePosixPath) -> str | None:
    """Return the registered group containing a pytest collection path."""

    relative = _relative_test_parts(path)
    if relative is None or len(relative) < 2:
        return None
    return GROUP_BY_DIRECTORY.get((relative[0], relative[1]))


def group_name_for_test_path(path: Path | PurePosixPath) -> str | None:
    """Return the registered group for a test module with a valid layout."""

    relative = _relative_test_parts(path)
    if relative is None:
        return None
    if len(relative) != 3:
        return None
    return GROUP_BY_DIRECTORY.get((relative[0], relative[1]))


def selected_files(group: str) -> tuple[Path, ...]:
    """Return the files belonging to one registered group."""

    if group not in TEST_GROUPS:
        raise SystemExit(f"unknown group: {group}")
    files = tuple(
        path for path in test_files() if group_name_for_test_path(path) == group
    )
    if not files:
        raise SystemExit(f"group is empty: {group}")
    return files


def selected_files_for_job(job: str) -> tuple[Path, ...]:
    """Return all files owned by one CI job."""

    if job not in JOBS:
        raise SystemExit(f"unknown job: {job}")
    files = tuple(
        path
        for group, spec in TEST_GROUPS.items()
        if spec.job == job
        for path in selected_files(group)
    )
    if not files:
        raise SystemExit(f"job has no test files: {job}")
    return files


def reporting_groups_for_job(job: str) -> dict[str, str]:
    """Return report-category to test-group mappings declared for ``job``."""

    if job not in JOBS:
        raise SystemExit(f"unknown job: {job}")
    return {
        spec.report_category: group
        for group, spec in TEST_GROUPS.items()
        if spec.job == job and spec.report_category is not None
    }


def repository_path(path: Path) -> str:
    """Return a test file's path from the repository root, as pytest's node IDs
    and the file-seconds table spell it."""

    return path.relative_to(ROOT).as_posix()


def _shown_path(path: Path) -> Path:
    """Return a path from the repository root when it lies inside it."""

    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def file_seconds() -> dict[str, float]:
    """Return the seconds ``FILE_SECONDS_PATH`` records for each test file."""

    shown = _shown_path(FILE_SECONDS_PATH)
    try:
        recorded = json.loads(FILE_SECONDS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"{shown}: {error}") from error
    if not isinstance(recorded, dict) or not all(
        isinstance(path, str)
        and type(seconds) in (int, float)
        and math.isfinite(seconds)
        and seconds >= 0
        for path, seconds in recorded.items()
    ):
        raise SystemExit(
            f"{shown}: must map each test file's path from the repository root "
            "to the seconds its tests took, a number of at least 0"
        )
    return {path: float(seconds) for path, seconds in recorded.items()}


def expected_file_seconds(job: str) -> dict[Path, float]:
    """Return the seconds each of ``job``'s files is expected to take.

    That is the seconds the table records for it, or, for a file the table
    does not record, the median of the job's recorded files, or one second
    when the table records none of them.
    """

    files = selected_files_for_job(job)
    recorded = file_seconds()
    measured = [
        recorded[repository_path(path)]
        for path in files
        if repository_path(path) in recorded
    ]
    unmeasured = statistics.median(measured) if measured else 1.0
    return {path: recorded.get(repository_path(path), unmeasured) for path in files}


def shard_assignment(job: str) -> tuple[tuple[Path, ...], ...]:
    """Split one sharded job's files into ``SHARD_COUNTS[job]`` shards.

    Each file goes whole to one shard. Files go in order of their recorded
    seconds, the most first and then by path, each to the shard whose files
    have the fewest seconds so far, the lowest-numbered of equal ones. A file
    the table does not record counts as the median of the job's recorded
    files, or as one second when the table records none of them. PLAN_TESTS
    goes to ``PLAN_TESTS_SHARD`` before any other file. The split depends on
    nothing but the plan, the table and the files in the checkout, so every
    leg of a run computes the same one. Each shard's files are in path order.
    """

    count = SHARD_COUNTS.get(job)
    if count is None:
        raise SystemExit(f"{job}: the plan doesn't split this job into shards")
    seconds = expected_file_seconds(job)
    shards: list[list[Path]] = [[] for _ in range(count)]
    loads = [0.0] * count
    pinned = ROOT / PLAN_TESTS if job == PLAN_TESTS_JOB else None
    if pinned in seconds:
        shards[PLAN_TESTS_SHARD - 1].append(pinned)
        loads[PLAN_TESTS_SHARD - 1] += seconds[pinned]
    for path in sorted(seconds, key=lambda path: (-seconds[path], path)):
        if path == pinned:
            continue
        lightest = min(range(count), key=lambda index: (loads[index], index))
        shards[lightest].append(path)
        loads[lightest] += seconds[path]
    return tuple(tuple(sorted(shard)) for shard in shards)


def selected_files_for_shard(job: str, shard: int) -> tuple[Path, ...]:
    """Return the files one shard of a sharded job runs."""

    count = SHARD_COUNTS.get(job)
    if count is None:
        raise SystemExit(f"{job}: the plan doesn't split this job into shards")
    if not 1 <= shard <= count:
        raise SystemExit(f"{job}: shard must be from 1 to {count}, not {shard}")
    files = shard_assignment(job)[shard - 1]
    if not files:
        raise SystemExit(f"{job}: shard {shard} has no test files")
    return files


def shard_errors() -> tuple[str, ...]:
    """Return errors unless each sharded job splits its files into two or more
    shards that each hold a file, with PLAN_TESTS in ``PLAN_TESTS_SHARD``."""

    errors: list[str] = []
    for job, count in SHARD_COUNTS.items():
        if job not in JOBS:
            errors.append(f"{job}: the plan shards a job that runs no test group")
        elif type(count) is not int or count < 2:
            errors.append(f"{job}: a sharded job needs at least 2 shards")
        elif job == PLAN_TESTS_JOB and not 1 <= PLAN_TESTS_SHARD <= count:
            errors.append(f"{job}: PLAN_TESTS_SHARD must be from 1 to {count}")
        else:
            try:
                shards = shard_assignment(job)
            except SystemExit as error:
                errors.append(str(error))
                continue
            errors.extend(
                f"{job}: shard {index} holds no test file, so split the job "
                "into fewer shards"
                for index, files in enumerate(shards, start=1)
                if not files
            )
    return tuple(errors)


def shard_check_command(job: str) -> str:
    """Return the one command the job that checks ``job``'s shards must run."""

    return f"python3 tools/ci_test_plan.py check-shards {job} {SHARD_REPORTS_DOWNLOAD}"


def shard_artifact_name(job: str, shard: object, python_version: object) -> str:
    """Return the name of the artifact that holds one leg's test reports."""

    return f"{job}-shard-{shard}-python-{python_version}"


_SHARD_ARTIFACT = re.compile(
    r"(?P<job>.+)-shard-(?P<shard>[0-9]+)-python-(?P<python>[0-9]+\.[0-9]+)"
)
# One leg's reports, by Python version and shard: each report's file and its
# parsed contents.
ShardReports = dict[tuple[str, int], list[tuple[Path, Mapping[str, Any]]]]


def _shard_report_problem(report: object) -> str | None:
    """Say how a parsed report breaks the layout ``--shard-report`` writes, or
    return ``None`` when it follows it."""

    if not isinstance(report, Mapping):
        return "a report must hold a JSON object"
    if report.get("schema_version") != SHARD_REPORT_SCHEMA_VERSION:
        return f"schema_version must be {SHARD_REPORT_SCHEMA_VERSION}"
    if not isinstance(report.get("python_version"), str):
        return "python_version must be a string"
    collected = report.get("collected")
    if not isinstance(collected, list) or not all(
        isinstance(node, str) for node in collected
    ):
        return "collected must list node IDs"
    tests = report.get("tests")
    if not isinstance(tests, Mapping) or not all(
        isinstance(node, str)
        and isinstance(entry, Mapping)
        and isinstance(entry.get("phases"), Mapping)
        and all(
            isinstance(phase, str) and isinstance(outcome, str)
            for phase, outcome in entry["phases"].items()
        )
        and type(entry.get("seconds")) in (int, float)
        for node, entry in tests.items()
    ):
        return "tests must map node IDs to their phases' outcomes and seconds"
    skipped = report.get("skipped_at_collection")
    if not isinstance(skipped, list) or not all(
        isinstance(node, str) for node in skipped
    ):
        return "skipped_at_collection must list node IDs"
    return None


def read_shard_reports(job: str, directory: Path) -> tuple[ShardReports, list[str]]:
    """Read every leg's reports of ``job`` below ``directory``.

    ``actions/download-artifact`` puts each artifact it downloads by pattern
    in a directory named after it, which ``shard_artifact_name`` gives. Return
    the reports by Python version and shard, and an error for each report that
    does not load or does not follow the layout.
    """

    reports: ShardReports = {}
    errors: list[str] = []
    for leg in sorted(directory.iterdir()) if directory.is_dir() else ():
        match = _SHARD_ARTIFACT.fullmatch(leg.name)
        if not leg.is_dir() or match is None or match["job"] != job:
            continue
        key = (match["python"], int(match["shard"]))
        reports.setdefault(key, [])
        for path in sorted(leg.rglob("*.json")):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                errors.append(f"{path}: {error}")
                continue
            problem = _shard_report_problem(report)
            if problem is not None:
                errors.append(f"{path}: {problem}")
                continue
            reports[key].append((path, report))
    return reports, errors


def _test_file(node: str) -> str:
    return node.split("::", 1)[0]


def shard_check_errors(job: str, reports: ShardReports) -> tuple[str, ...]:
    """Return errors unless the reports show each test of ``job`` ran once.

    For each Python version that sent a report, each of the plan's shards must
    have sent one, and their reports must name only that version. Within one
    shard, pytest collected each test once and every test it collected
    finished (its teardown ran) without failing, and no test has results that
    were not collected. Across the shards of a version, each file the plan
    lists for ``job`` ran in exactly the shard the plan assigns it to. A file
    pytest skipped whole while collecting it, such as a module that calls
    ``pytest.importorskip`` for a package the job does not install, counts as
    run in the shard that skipped it, and one shard skipped it once.
    """

    count = SHARD_COUNTS[job]
    assigned = {
        repository_path(path): index
        for index, shard in enumerate(shard_assignment(job), start=1)
        for path in shard
    }
    versions = sorted({version for version, _ in reports})
    if not versions:
        return (f"{job}: no leg sent a test report",)
    errors = [
        f"{job}: python {version} shard {shard} is not one of the plan's {count} shards"
        for version, shard in sorted(reports)
        if not 1 <= shard <= count
    ]
    for version in versions:
        ran_in: dict[str, set[int]] = defaultdict(set)
        for shard in range(1, count + 1):
            leg = f"python {version} shard {shard}"
            legs_reports = reports.get((version, shard), [])
            if not legs_reports:
                errors.append(f"{leg}: sent no test report")
                continue
            collected = Counter(
                node for _, report in legs_reports for node in report["collected"]
            )
            skipped = Counter(
                node
                for _, report in legs_reports
                for node in report["skipped_at_collection"]
            )
            for node, times in skipped.items():
                ran_in[_test_file(node)].add(shard)
                if times > 1:
                    errors.append(
                        f"{leg}: pytest skipped {node} at collection {times} times"
                    )
            phases: dict[str, Mapping[str, str]] = {}
            for path, report in legs_reports:
                if report["python_version"] != version:
                    errors.append(
                        f"{path}: written by python {report['python_version']}, "
                        f"in the leg of python {version}"
                    )
                for node, entry in report["tests"].items():
                    if node in phases:
                        errors.append(f"{leg}: {node} ran in two pytest processes")
                    phases[node] = entry["phases"]
            for node, times in collected.items():
                ran_in[_test_file(node)].add(shard)
                outcomes = phases.get(node, {})
                if times > 1:
                    errors.append(f"{leg}: pytest collected {node} {times} times")
                if "teardown" not in outcomes:
                    errors.append(f"{leg}: {node} did not finish")
                elif "failed" in outcomes.values():
                    errors.append(f"{leg}: {node} failed")
            errors.extend(
                f"{leg}: {node} has results, but pytest did not collect it"
                for node in phases
                if node not in collected
            )
        for test_file, shards in sorted(ran_in.items()):
            planned = assigned.get(test_file)
            if planned is None:
                errors.append(
                    f"python {version}: {test_file} ran, and the plan doesn't "
                    f"list it for {job}"
                )
            elif shards != {planned}:
                errors.append(
                    f"python {version}: {test_file} ran in shard "
                    f"{', '.join(map(str, sorted(shards)))}, and the plan "
                    f"assigns it to shard {planned}"
                )
        errors.extend(
            f"python {version}: no test of {test_file} ran, and the plan assigns "
            f"it to shard {planned}"
            for test_file, planned in assigned.items()
            if test_file not in ran_in
        )
    return tuple(errors)


def check_shards(job: str, directory: Path) -> None:
    """Fail unless the legs' reports below ``directory`` show each test of
    ``job`` ran once in each Python version (``shard_check_errors``)."""

    reports, errors = read_shard_reports(job, directory)
    for (version, shard), legs_reports in sorted(reports.items()):
        tests = {
            node: entry
            for _, report in legs_reports
            for node, entry in report["tests"].items()
        }
        skipped = {
            _test_file(node)
            for _, report in legs_reports
            for node in report["skipped_at_collection"]
        }
        files = {_test_file(node) for node in tests} | skipped
        seconds = sum(entry["seconds"] for entry in tests.values())
        print(
            f"python {version} shard {shard}: {len(files)} files "
            f"({len(skipped)} skipped at collection), {len(tests)} tests, "
            f"{seconds / 60:.1f} minutes in tests",
            flush=True,
        )
    errors.extend(shard_check_errors(job, reports))
    if errors:
        shown = errors[:SHOWN_ERRORS_LIMIT]
        if len(errors) > len(shown):
            shown.append(f"and {len(errors) - len(shown)} more")
        raise SystemExit(
            f"{job}: the shards did not run each test once:\n  " + "\n  ".join(shown)
        )
    print("shards=ok", flush=True)


def record_file_seconds(directory: Path) -> None:
    """Rewrite ``FILE_SECONDS_PATH`` from the shard reports below ``directory``.

    A file's seconds are the sum of its tests' seconds in one Python version's
    legs, the larger where both versions ran it. Files the reports leave out
    keep their recorded seconds, and files no longer in the checkout lose
    theirs.
    """

    measured: dict[str, float] = {}
    for job in SHARD_COUNTS:
        reports, errors = read_shard_reports(job, directory)
        if errors:
            raise SystemExit("unreadable shard reports:\n  " + "\n  ".join(errors))
        by_version: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for (version, _), legs_reports in reports.items():
            for _, report in legs_reports:
                for node, entry in report["tests"].items():
                    by_version[version][_test_file(node)] += entry["seconds"]
        for files in by_version.values():
            for test_file, seconds in files.items():
                measured[test_file] = max(measured.get(test_file, 0.0), seconds)
    if not measured:
        raise SystemExit(f"no shard reports below {directory}")
    present = {repository_path(path) for path in test_files()}
    table = {
        path: seconds for path, seconds in file_seconds().items() if path in present
    }
    table.update(
        {
            path: round(seconds, 1)
            for path, seconds in measured.items()
            if path in present
        }
    )
    FILE_SECONDS_PATH.write_text(
        json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"recorded the seconds of {len(measured)} files in "
        f"{_shown_path(FILE_SECONDS_PATH)}"
    )


def describe() -> str:
    """Return a human-readable description generated from the registry."""

    lines = [
        "group\tdirectory\tjob\tcountry\treport_category\tengine_module\tintegration"
    ]
    for name, spec in TEST_GROUPS.items():
        lines.append(
            "\t".join(
                (
                    name,
                    "/".join(spec.directory),
                    spec.job,
                    spec.country,
                    spec.report_category or "-",
                    spec.engine_module or "-",
                    str(spec.integration).lower(),
                )
            )
        )
    return "\n".join(lines) + "\n"


def verify() -> None:
    """Fail if a test path, an engine dependency or a group disagrees with the plan.

    ``verify`` runs on bare ``python3`` and reads no YAML. The workflow, its
    jobs included, is ``verify-workflow``'s to check.
    """

    files = test_files()
    if not files:
        raise SystemExit("no test files found below packages/*/tests")

    errors = list(selection_errors())
    errors.extend(after_merge_errors())
    errors.extend(plan_tests_errors())
    errors.extend(us_runner_errors())
    counts = {name: 0 for name in TEST_GROUPS}
    seen_directories: dict[tuple[str, str], str] = {}
    seen_report_categories: dict[tuple[str, str], str] = {}
    for name, spec in TEST_GROUPS.items():
        if spec.directory in seen_directories:
            errors.append(
                f"{name}: directory {spec.directory!r} is already owned by "
                f"{seen_directories[spec.directory]}"
            )
        seen_directories[spec.directory] = name
        if spec.report_category is not None:
            report_key = (spec.job, spec.report_category)
            if report_key in seen_report_categories:
                errors.append(
                    f"{name}: report category {report_key!r} is already owned by "
                    f"{seen_report_categories[report_key]}"
                )
            seen_report_categories[report_key] = name

    for path in files:
        relative = path.relative_to(ROOT)
        group = group_name_for_test_path(path)
        if group is None:
            errors.append(f"{relative}: expected tests/<environment>/<scope>/test_*.py")
            continue
        counts[group] += 1
        guards = engine_guard_lines(path.read_text(encoding="utf-8"))
        if guards:
            errors.append(
                f"{relative}: engine availability must be expressed by its directory, "
                f"not a pytest skip or import guard (lines {guards})"
            )

    support_tests = sorted((ROOT / "test_support").rglob("test_*.py"))
    errors.extend(
        f"{path.relative_to(ROOT)}: shared support modules must not be test modules"
        for path in support_tests
    )
    errors.extend(
        f"{name}: group is empty" for name, count in counts.items() if count == 0
    )
    # The plan lists no file of a job with an empty group, so it cannot split one.
    if all(counts.values()):
        errors.extend(shard_errors())
    if errors:
        raise SystemExit("invalid test plan:\n  " + "\n  ".join(errors))

    print(f"test_files={len(files)}")
    for name, count in counts.items():
        print(f"{name}={count}")
    print("verification=ok")


def scope_for_path(value: str) -> str | None:
    """Return ``shared``, ``us``, ``uk``, or ``None`` for documentation.

    The rules for documentation, test groups and the country runtime packages
    run first, wherever a path sits. A file below ``tools/`` that none of them
    claims belongs to a country when its file name holds that country as a word
    and the other country's letters appear nowhere in its lower-cased path. A
    word is a maximal run of ASCII letters, and the rule ignores case, so
    ``run_engine_us_tests.sh`` holds the words run, engine, us, tests and sh.
    ``status.py`` holds no country as a word, ``census_uk_local_targets.py``
    holds the letters us inside census, and ``us_bundle_generation/uk_parity.py``
    holds them in its directory, so all three scope to shared. A change to such
    a file therefore never skips a country whose letters its lower-cased path
    holds.
    """

    path = PurePosixPath(value)
    normalized = path.as_posix()
    if (
        normalized in DOC_FILES
        or normalized.startswith(DOC_PREFIXES)
        or path.suffix.lower() in DOC_SUFFIXES
    ):
        return None

    group = group_name_for_test_path(path)
    if group is not None:
        return TEST_GROUPS[group].country
    if normalized.startswith("build/us/"):
        return "us"
    if normalized.startswith("build/uk/"):
        return "uk"
    if "/src/microcosm/build/us_runtime/" in f"/{normalized}":
        return "us"
    if "/src/microcosm/build/uk_runtime/" in f"/{normalized}":
        return "uk"
    if normalized.startswith("tools/"):
        lowered = normalized.lower()
        words = {word.lower() for word in _WORD.findall(path.name)}
        for country, other in (("us", "uk"), ("uk", "us")):
            if country in words and other not in lowered:
                return country
    return "shared"


def select_countries(paths: Iterable[str]) -> dict[str, bool]:
    """Return the expensive country environments affected by changed paths."""

    values = tuple(dict.fromkeys(paths))
    if not values:
        return {"run_us": True, "run_uk": True}
    scopes = {scope_for_path(path) for path in values}
    if "shared" in scopes:
        return {"run_us": True, "run_uk": True}
    return {"run_us": "us" in scopes, "run_uk": "uk" in scopes}


def api_json(url: str, token: str) -> Any:
    """Read one GitHub API response as JSON."""

    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def _file_paths(files: Iterable[Mapping[str, object]]) -> list[str]:
    paths: list[str] = []
    for file in files:
        paths.append(str(file["filename"]))
        previous = file.get("previous_filename")
        if previous:
            paths.append(str(previous))
    return paths


def pull_request_paths(
    event: Mapping[str, Any],
    repository: str,
    token: str,
    *,
    request_json: RequestJSON = api_json,
) -> list[str]:
    """Return every current and previous path from a pull request diff.

    GitHub lists at most ``LISTED_FILES_LIMIT`` files. A listing that reaches
    the limit may leave files out, so this returns an empty list for it, and
    an empty list selects both countries.
    """

    number = event["pull_request"]["number"]
    paths: list[str] = []
    listed = 0
    page = 1
    while True:
        files = request_json(
            f"{API_ROOT}/repos/{repository}/pulls/{number}/files"
            f"?per_page=100&page={page}",
            token,
        )
        if not isinstance(files, list):
            raise TypeError("pull request files response must be a list")
        listed += len(files)
        if listed >= LISTED_FILES_LIMIT:
            return []
        paths.extend(_file_paths(files))
        if len(files) < 100:
            return paths
        page += 1


def selection_for_event(
    event_name: str,
    event: Mapping[str, Any],
    repository: str,
    token: str,
    *,
    request_json: RequestJSON = api_json,
) -> tuple[list[str], dict[str, bool]]:
    """Return changed paths and country selection for one workflow event."""

    if event_name == "push":
        return [], {"run_us": True, "run_uk": True}
    if event_name != "pull_request":
        raise ValueError(f"unsupported GitHub event: {event_name}")
    paths = pull_request_paths(event, repository, token, request_json=request_json)
    return paths, select_countries(paths)


def write_country_selection() -> None:
    """Write the selected country jobs to the GitHub Actions output file."""

    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    event_name = os.environ["GITHUB_EVENT_NAME"]
    paths, selected = selection_for_event(
        event_name,
        event,
        os.environ["GITHUB_REPOSITORY"],
        os.environ["GITHUB_TOKEN"],
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        for name, value in selected.items():
            print(f"{name}={str(value).lower()}", file=output)
    if event_name == "push":
        print("main push: all country jobs selected")
    elif paths:
        print("changed paths:")
        for path in paths:
            print(path)
    else:
        print(
            "pull request lists no changed paths, or GitHub's limit of "
            f"{LISTED_FILES_LIMIT:,} files: all country jobs selected"
        )
    print("country selection:", selected)


def verify_workflow() -> None:
    """Fail unless the workflow loads and ``workflow_document_errors`` finds nothing."""

    try:
        document = load_workflow(WORKFLOW.read_text(encoding="utf-8"))
    except ImportError as error:
        raise SystemExit(
            "verify-workflow needs PyYAML: run "
            "`uv run python tools/ci_test_plan.py verify-workflow`"
        ) from error
    except ValueError as error:
        raise SystemExit(str(error)) from error
    errors = workflow_document_errors(document)
    if errors:
        raise SystemExit("workflow fails the test plan:\n  " + "\n  ".join(errors))
    print("workflow=ok")


def require_results() -> None:
    """Fail unless ``NEEDS`` shows each job passed, or the selection left it
    out, or it runs after merge and ``GITHUB_EVENT_NAME`` is not a push."""

    jobs = plan_jobs()
    selected_by = {
        job: output for job in jobs if (output := selection_output(job)) is not None
    }
    after_merge = frozenset(job for job in jobs if after_merge_job(job))
    try:
        needs = json.loads(os.environ["NEEDS"])
    except (KeyError, json.JSONDecodeError) as error:
        raise SystemExit(
            f"NEEDS must hold the workflow's `needs` context as JSON: {error!r}"
        ) from error
    if not isinstance(needs, Mapping):
        raise SystemExit("NEEDS must hold a JSON object, one entry per needed job")
    for job in jobs:
        print(f"{job}={_job_result(needs, job)}", flush=True)
    errors = aggregate_result_errors(
        needs,
        jobs=jobs,
        selected_by=selected_by,
        after_merge=after_merge,
        event_name=os.environ.get("GITHUB_EVENT_NAME"),
    )
    if errors:
        raise SystemExit("workflow did not pass:\n  " + "\n  ".join(errors))
    print("results=ok", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify")
    commands.add_parser("verify-workflow")
    commands.add_parser("describe")
    list_parser = commands.add_parser("list")
    list_parser.add_argument("group", choices=tuple(TEST_GROUPS))
    list_job_parser = commands.add_parser("list-job")
    list_job_parser.add_argument("job", choices=JOBS)
    list_job_parser.add_argument(
        "--shard", type=int, help="list only this shard's files, from 1"
    )
    commands.add_parser("select-countries")
    commands.add_parser("require-results")
    check_parser = commands.add_parser("check-shards")
    check_parser.add_argument("job", choices=tuple(SHARD_COUNTS))
    check_parser.add_argument("directory", type=Path)
    record_parser = commands.add_parser("record-file-seconds")
    record_parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    if args.command == "verify":
        verify()
    elif args.command == "verify-workflow":
        verify_workflow()
    elif args.command == "describe":
        print(describe(), end="")
    elif args.command == "list":
        for path in selected_files(args.group):
            print(path.relative_to(ROOT))
    elif args.command == "list-job":
        files = (
            selected_files_for_job(args.job)
            if args.shard is None
            else selected_files_for_shard(args.job, args.shard)
        )
        for path in files:
            print(path.relative_to(ROOT))
    elif args.command == "select-countries":
        write_country_selection()
    elif args.command == "require-results":
        require_results()
    elif args.command == "check-shards":
        check_shards(args.job, args.directory)
    elif args.command == "record-file-seconds":
        record_file_seconds(args.directory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
