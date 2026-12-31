"""The local-area tool's checks decide what its old runner decided
(microcosm#2172).

``us_local_check_outcomes_before_stage_by_stage.json`` holds what the
local-area tool's old runner decided for each local entry, in each of several
cases, with the stand-in check functions of
``test_support/microcosm_build/us_tool_checks.py``. These tests run the same
cases through the tool's ``run_stage`` places, one check run per step process,
and compare, entry by entry, the status, the failure lines, the details,
whether the outcome blocks and whether a waiver excused it, and the step that
stopped. Moving the checks into one stage per place changes none of them,
except the two things the design's question 5 (answer A) names, on runs that
stop anyway: the stop names a stage where it named a phase, and, on a stopped
run with a missing earlier file, an entry without an outcome in a stage after
the stop is ``unreached`` (not blocking) where it was ``evidence_absent`` in
the rest of the old phase. The run stops in the same step either way.

Finalize's own two decisions became entries after the recording (2.1 · 5):
they pass with their stand-in checks wherever finalize runs, and are
``unreached`` where the run stops before it.

The case the old runner ran with ``--allow-esi-premium-gaps`` runs with
``--checks report`` now, which replaced that option: the run goes on past the
two failed ESI premium entries as it did, and records them as blocking an
enforcing run and not waived, since no option waives them now.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.us_runtime.donor_limitations import DONOR_LIMITATION_ENTRIES
from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.us_local_check_places import (
    US_LOCAL_PART,
    US_LOCAL_STEP_ENTRIES,
    run_step,
    us_local_entries,
    us_local_part_stages,
)
from test_support.microcosm_build.us_tool_checks import (
    load_us_gate_tool,
    stand_in_gates,
)

_RECORDED = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "us_local_check_outcomes_before_stage_by_stage.json"
    ).read_text()
)
_COMPARED = ("status", "failures", "details", "blocking", "waived")

#: The case the old runner ran with ``--allow-esi-premium-gaps``, and the two
#: entries the option waived.
_REPORTED_CASE = "waived_esi_premium_failures"
_ESI_ENTRIES = ("us_local_esi_premiums_signal", "us_local_esi_premiums_anchor")

#: Per stopped case: the phase the old report named in ``blocked_at_phase``,
#: and the stage the run stops at now.
_STOPPED_AT = {
    "missing_step_release_candidate": ("local.assembled", "local.hours_materialize"),
    "missing_step_sample_build_stops_at_calibrate": (
        "local.assembled",
        "local.hours_calibrate",
    ),
    "stop_at_calibrate": ("local.assembled", "local.hours_calibrate"),
    "stop_at_finalize_on_two_entries": ("local.end", "local.take_up"),
    "stop_at_package": ("local.end", "local.work_experience_inputs"),
}


#: Finalize's own decisions, entries since 2.1 · 5, after the recording.
_ADDED_SINCE_THE_RECORDING = ("us_local_calibration", "us_local_consumer_ready")
#: The donor's five inherited-limitation entries, since 3.1 · 8: diagnostic
#: stages of materialize that the old runner never ran, left out of the
#: comparison.
_DONOR_LIMITATION_ENTRIES = tuple(DONOR_LIMITATION_ENTRIES.values())


def _finalize_ran(case: str) -> bool:
    stopped_step = _RECORDED["cases"][case]["stopped_step"]
    steps = list(US_LOCAL_STEP_ENTRIES)
    return stopped_step is None or steps.index(stopped_step) >= steps.index("finalize")


@pytest.fixture
def acs():
    return load_us_gate_tool(US_LOCAL_PART)


def _run_arguments(root: Path, settings: dict):
    orchestration: dict[str, object] = {"max_households": None}
    if settings["location"] == "block_v1":
        orchestration["location_rule"] = "block_v1"
    summary = root / "staging.summary.json"
    summary.write_text(json.dumps({"orchestration": orchestration}))
    return SimpleNamespace(
        checkpoint_dir=root / "checkpoints",
        staging_h5=root / "staging.h5",
        staging_summary=summary,
        sample_fraction=settings["sample_fraction"],
        # --checks report replaced --allow-esi-premium-gaps.
        checks="report" if settings["allow_esi_premium_gaps"] else "enforce",
    )


def _run(acs, root: Path, settings: dict) -> tuple[Path, str | None]:
    """Run the case's steps, each as its own process does. Returns the results
    file's path and the step that stopped."""

    run_arguments = _run_arguments(root, settings)
    for step in US_LOCAL_STEP_ENTRIES:
        fails_here = settings["failing_step"] in (None, step)
        with pytest.MonkeyPatch.context() as patch:
            stand_in_gates(
                patch,
                US_LOCAL_PART,
                acs,
                failing=set(settings["failing_checks"]) if fails_here else (),
            )
            try:
                run_step(acs, run_arguments, step)
            except SystemExit:
                return acs._local_check_results_path(run_arguments), step
        if step == settings["missing_step"]:
            acs._local_step_check_results_path(run_arguments, step).unlink()
    return acs._local_check_results_path(run_arguments), None


def _decided(document: dict) -> dict[str, dict]:
    (part,) = document["parts"]
    return {
        outcome["entry"]: {key: outcome[key] for key in _COMPARED}
        for stage in part["stages"]
        for outcome in stage["outcomes"]
        if outcome["entry"] not in _DONOR_LIMITATION_ENTRIES
    }


def _expected(case: str) -> dict[str, dict]:
    """The recorded outcomes, with the named changes applied: on a stopped
    run, a missing entry in a stage after the stop is ``unreached`` (question
    5); on the case that ran with ``--allow-esi-premium-gaps``, now run with
    ``--checks report``, the two failed ESI premium entries block and are not
    waived."""

    stages = us_local_part_stages()
    entries = us_local_entries()
    stop = _STOPPED_AT.get(case, (None, None))[1]
    expected = {}
    for entry_id, entry in _RECORDED["cases"][case]["entries"].items():
        row = {key: entry[key] for key in _COMPARED}
        if (
            stop is not None
            and row["status"] == "evidence_absent"
            and stages.index(entries[entry_id].phase) > stages.index(stop)
        ):
            row = {**row, "status": "unreached", "blocking": False}
        if case == _REPORTED_CASE and entry_id in _ESI_ENTRIES:
            row = {**row, "blocking": True, "waived": False}
        expected[entry_id] = row
    for entry_id in _ADDED_SINCE_THE_RECORDING:
        expected[entry_id] = {
            "status": "passed" if _finalize_ran(case) else "unreached",
            "failures": [],
            "details": {},
            "blocking": False,
            "waived": False,
        }
    return expected


def test_the_recording_covers_every_local_entry_and_names_each_stop() -> None:
    for name, case in _RECORDED["cases"].items():
        assert sorted(case["entries"]) == sorted(
            set(us_local_entries())
            - set(_ADDED_SINCE_THE_RECORDING)
            - set(_DONOR_LIMITATION_ENTRIES)
        )
        assert case["blocked_at_phase"] == _STOPPED_AT.get(name, (None, None))[0]
        assert (case["stopped_step"] is not None) is (name in _STOPPED_AT)


def test_only_the_named_changes_move_an_outcome() -> None:
    changed = {}
    for name, case in _RECORDED["cases"].items():
        expected = _expected(name)
        moved = {
            entry_id
            for entry_id, entry in case["entries"].items()
            if expected[entry_id] != {key: entry[key] for key in _COMPARED}
        }
        if moved:
            changed[name] = moved
    assert changed == {
        "missing_step_release_candidate": {
            "us_local_self_employment_identity_materialize",
            "us_local_ssi_medicaid_take_up_materialize",
            "us_local_aca_take_up_materialize",
            "us_local_snap_take_up_materialize",
        },
        "missing_step_sample_build_stops_at_calibrate": {
            "us_local_self_employment_identity_calibrate",
        },
        _REPORTED_CASE: set(_ESI_ENTRIES),
    }


@pytest.mark.parametrize("case", sorted(_RECORDED["cases"]))
def test_each_entry_is_decided_as_the_old_runner_decided_it(
    tmp_path, acs, case
) -> None:
    recorded = _RECORDED["cases"][case]
    results_path, stopped_step = _run(acs, tmp_path, recorded["settings"])
    document = json.loads(results_path.read_text())
    CheckResultsV1.model_validate(document)
    assert stopped_step == recorded["stopped_step"]
    (part,) = document["parts"]
    assert part["finished"] is True
    assert part["stopped_at"] == _STOPPED_AT.get(case, (None, None))[1]
    assert _decided(document) == _expected(case)
