"""The base tool's checks decide what its old runner decided (microcosm#2172).

``us_base_check_outcomes_before_stage_by_stage.json`` holds what the base
tool's old runner decided for each base entry, in each of several cases, with
the stand-in check functions of
``test_support/microcosm_build/us_tool_checks.py``. These tests run the same
cases through the tool's ``run_stage`` places and compare, entry by entry, the
status, the failure lines, whether the outcome blocks and whether a waiver
excused it, and whether the run stopped. Moving the checks into one stage per
place changes none of them, except the two things the design's question 5
(answer A) names, on runs that stop anyway: the stop names a stage where it
named a phase, and when a missing earlier file stops a release candidate, the
missing entries in stages after the one it stops at are ``unreached`` (not
blocking) where they were ``evidence_absent`` (blocking) in the rest of the old
phase. The build stops at the same point either way.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.us_base_check_places import (
    US_BASE_PART,
    run_step_stages,
    us_base_entries,
    us_base_part_stages,
)
from test_support.microcosm_build.us_tool_checks import (
    load_us_gate_tool,
    stand_in_gates,
)

_RECORDED = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "us_base_check_outcomes_before_stage_by_stage.json"
    ).read_text()
)


#: The stage each stopped case stops at now, where the old report named the
#: phase in ``blocked_at_phase``.
_STOPPED_AT = {
    "separate_processes_missing_step_release_candidate": (
        "base.assembled",
        "base.relationship_inputs",
    ),
    "stop_at_location": ("base.end", "base.location"),
    "stop_at_qbi_inputs": ("base.transferred", "base.qbi_inputs"),
}


#: Checks added after the recording. The old runner never decided them, so
#: these tests leave them out. Each has its own tests.
_ADDED_SINCE = frozenset(
    {"us_base_dependent_drawn_income", "us_base_support_half_levels"}
)


#: What each entry's outcome keeps from the old runner.
_COMPARED = ("status", "failures", "details", "blocking", "waived")


@pytest.fixture
def base():
    return load_us_gate_tool(US_BASE_PART)


def _run_arguments(root: Path, settings: dict, *, stage: str = "all"):
    location = settings["location"]
    return SimpleNamespace(
        target_year=2024,
        out=root / "out",
        checkpoint_dir=root / "checkpoints",
        stage=stage,
        asec_max_households=settings["asec_max_households"],
        allow_geography_ladder_gate_failures=settings[
            "allow_geography_ladder_gate_failures"
        ],
        block_ladder_artifact=(
            None if location == "without_ladder" else root / "ladder.parquet"
        ),
        location_rule="block_v1" if location == "block_v1" else "legacy",
        equivalence_boundary_dir=None,
    )


def _single_process(base, root: Path, settings: dict) -> tuple[Path, bool]:
    run_arguments = _run_arguments(root, settings)
    stopped = False
    with base._base_check_run(run_arguments):
        try:
            for step in base._pipeline_steps_for(run_arguments):
                run_step_stages(base, run_arguments, step)
            base._finish_check_run()
        except SystemExit:
            stopped = True
    return base._check_results_path(run_arguments), stopped


def _separate_processes(base, root: Path, settings: dict) -> tuple[Path, bool]:
    completed: list[str] = []
    for step in base._pipeline_steps_for(_run_arguments(root, settings)):
        if step == "final_export":
            break
        step_arguments = _run_arguments(root, settings, stage=step)
        with base._step_check_run(step_arguments, tuple(completed)) as check_run:
            run_step_stages(base, step_arguments, step)
            check_run.save()
        saved = base._step_check_results_path(step_arguments, step)
        if step == settings["missing_step"]:
            saved.unlink(missing_ok=True)
        completed.append(step)
    final_arguments = _run_arguments(root, settings, stage="final_export")
    stopped = False
    with base._step_check_run(final_arguments, tuple(completed)):
        try:
            base._finish_check_run()
        except SystemExit:
            stopped = True
    return base._check_results_path(final_arguments), stopped


def _decided(document: dict) -> dict[str, dict]:
    (part,) = document["parts"]
    return {
        outcome["entry"]: {key: outcome[key] for key in _COMPARED}
        for stage in part["stages"]
        for outcome in stage["outcomes"]
        if outcome["entry"] not in _ADDED_SINCE
    }


def _expected(case: str) -> dict[str, dict]:
    """The recorded outcomes, with question 5's named change applied: on a
    stopped run, a missing entry in a stage after the stop is ``unreached``."""

    recorded = _RECORDED["cases"][case]
    stages = us_base_part_stages()
    entries = us_base_entries()
    stop = _STOPPED_AT.get(case, (None, None))[1]
    expected = {}
    for entry_id, entry in recorded["entries"].items():
        row = {key: entry[key] for key in _COMPARED}
        if (
            stop is not None
            and row["status"] == "evidence_absent"
            and stages.index(entries[entry_id].phase) > stages.index(stop)
        ):
            row = {**row, "status": "unreached", "blocking": False}
        expected[entry_id] = row
    return expected


def test_the_recording_covers_every_base_entry_and_names_each_stop() -> None:
    entries = set(us_base_entries())
    assert _ADDED_SINCE <= entries
    for name, case in _RECORDED["cases"].items():
        assert set(case["entries"]) == entries - _ADDED_SINCE
        assert case["stopped"] is (name in _STOPPED_AT)
        if case["stopped"]:
            assert case["blocked_at_phase"] == _STOPPED_AT[name][0]


def test_only_the_missing_file_case_has_a_named_change() -> None:
    changed = {
        name
        for name in _RECORDED["cases"]
        if _expected(name)
        != {
            entry_id: {key: entry[key] for key in _COMPARED}
            for entry_id, entry in _RECORDED["cases"][name]["entries"].items()
        }
    }
    assert changed == {"separate_processes_missing_step_release_candidate"}
    statuses = {
        entry_id: row["status"]
        for entry_id, row in _expected(
            "separate_processes_missing_step_release_candidate"
        ).items()
        if row["status"] != "passed"
    }
    assert statuses == {
        "us_base_relationship_inputs": "evidence_absent",
        **{
            entry_id: "unreached"
            for entry_id in (
                "us_base_spm_independence_role",
                "us_base_medicare_take_up_pre_clone",
                "us_base_housing_inputs_pre_clone",
                "us_base_eligibility_inputs",
                "us_base_pregnancy",
                "us_base_wic_claim_pre_clone",
                "us_base_esi_premiums_pre_clone",
            )
        },
    }


@pytest.mark.parametrize("case", sorted(_RECORDED["cases"]))
def test_each_entry_is_decided_as_the_old_runner_decided_it(
    tmp_path, monkeypatch, base, case
) -> None:
    recorded = _RECORDED["cases"][case]
    settings = recorded["settings"]
    stand_in_gates(monkeypatch, US_BASE_PART, base, failing=settings["failing_checks"])
    run = _single_process if settings["processes"] == "single" else _separate_processes
    results_path, stopped = run(base, tmp_path, settings)
    document = json.loads(results_path.read_text())
    CheckResultsV1.model_validate(document)
    assert stopped is recorded["stopped"]
    assert document["parts"][0]["stopped_at"] == _STOPPED_AT.get(case, (None, None))[1]
    assert _decided(document) == _expected(case)
