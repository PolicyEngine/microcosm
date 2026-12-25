"""The national tool's checks decide what its old runner decided
(microcosm#2172).

``us_national_check_outcomes_before_stage_by_stage.json`` holds what the
national tool's old runner decided for each national entry, in each of several
cases, with the stand-in check functions of
``test_support/microcosm_build/us_tool_checks.py``, and what each place of the
build got back. These tests run the same cases through the tool's
``run_stage`` places, with the degraded-mode rule ``_main`` uses, and compare
each entry's status, failure lines, details, reduced-build record, whether it
blocks and whether a waiver excused it; each place's verdict and crash; the
entries reported without an outcome; and where the build stops. Moving the
checks into one stage per place changes none of them, except what the design's
question 5 (answer A) says finer stages change, on runs that stop anyway: the
stop names a stage where it named a phase, and an entry without an outcome in a
stage after the stop is ``unreached`` (not blocking) where it was
``evidence_absent``. Here that second change reaches one case: a full build
that fails at its end and whose QRF tail register never loaded.

Task 2.1 · 4 changed two things the recording cannot know. It added two
entries (``us_national_ledger_feed_pin`` and
``us_national_dollar_target_aging``), which the comparison leaves out: no
case makes them fail, so each passes wherever its stage runs. The tribal
status's three entries (microcosm#1657) came later still, and are held to the
outcome of the entry whose stage runs before theirs; the third, on the finished
file, is a diagnostic, so it never blocks. Task 2.1 · 4 also removed
the options that waived seven of the eight failures of ``waived_failures``,
so that case keeps the one failure its remaining option,
``--allow-unpinned-feed``, waives; the other seven entries are compared with
the passing run.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest

from microcosm.build.check_run import StageBlockedError, current_check_run
from microcosm.build.us_runtime.battery_bindings import US_CHECK_SPECS
from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.us_national_gate_battery import (
    NATIONAL_END_STAGE,
    NATIONAL_LAST_STAGE_BEFORE_THE_SOLVE,
    NATIONAL_PART,
    NATIONAL_RELEASE_CHECKS_STAGE,
    NATIONAL_TEST_RELEASE_ID,
    applying_stages,
    national_run_arguments,
    stage_entries,
    stage_evidence,
    us_national_entries,
    us_national_part_stages,
    waits_for_the_end,
)
from test_support.microcosm_build.us_tool_checks import (
    gate_namespace,
    load_us_gate_tool,
    stage_places_in_call_order,
    stand_in_gates,
)

_RECORDED = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "us_national_check_outcomes_before_stage_by_stage.json"
    ).read_text()
)
#: The entries added after the recording: task 2.1 · 4's two and the tribal
#: status's two before the solve (microcosm#1657).
_ADDED_AFTER_THE_RECORDING = frozenset(
    {
        "us_national_ledger_feed_pin",
        "us_national_dollar_target_aging",
        "us_national_tribal_status",
        "us_national_tribal_status_totals",
    }
)
#: The tribal status's stages come straight after this entry's, so in every case
#: the two reach the outcome recorded for it; no case makes it fail or crash.
_BEFORE_THE_TRIBAL_STATUS = "us_national_snap_discretionary_exemption"
_TRIBAL_STATUS_ENTRIES = (
    "us_national_tribal_status",
    "us_national_tribal_status_totals",
)
#: The waiver settings task 2.1 · 4 kept, and the entries each waives.
_KEPT_WAIVERS = {
    "allow_unpinned_feed": {
        "us_national_ledger_feed_pin",
        "us_national_esi_anchor_feed",
    },
    "allow_unaged_dollar_targets": {"us_national_dollar_target_aging"},
}


def _without_the_removed_waivers(case: dict) -> dict:
    """``case`` as it runs since task 2.1 · 4 removed most waiver options: the
    entries a removed option waived no longer fail, and its rows are the
    passing run's."""

    flags = case["settings"]["waiver_flags"]
    kept = [flag for flag in flags if flag in _KEPT_WAIVERS]
    if kept == flags:
        return case
    still_waived = set().union(*(_KEPT_WAIVERS[flag] for flag in kept))
    dropped = {
        entry_id
        for entry_id, row in (case["entries"] or {}).items()
        if row["waived"] and entry_id not in still_waived
    }
    settings = case["settings"]
    return {
        **case,
        "settings": {
            **settings,
            "waiver_flags": kept,
            "failing_entries": [
                entry_id
                for entry_id in settings["failing_entries"]
                if entry_id not in dropped
            ],
        },
        "entries": None
        if case["entries"] is None
        else {
            entry_id: row
            for entry_id, row in case["entries"].items()
            if entry_id not in dropped
        },
        "places": {
            entry_id: row
            for entry_id, row in case["places"].items()
            if entry_id not in dropped
        },
    }


_CASES = {
    name: _without_the_removed_waivers(case)
    for name, case in _RECORDED["cases"].items()
}
_COMPARED = (
    "status",
    "failures",
    "details",
    "reduced_build_record",
    "blocking",
    "waived",
)

#: Per case whose build stops on a check: the phase the old report named in
#: ``blocked_at_phase``, and the stage the run stops at now.
_STOPPED_AT = {
    "early_failure_then_failures_and_crashes_at_the_end": (
        "national.assembled",
        "national.retirement_distributions",
    ),
    "failures_at_the_end": ("national.end", "national.ssi_take_up_final"),
    "full_build_whose_tail_register_never_loads": (
        "national.end",
        "national.ssi_take_up_final",
    ),
    "full_build_without_an_entry": ("national.assembled", "national.pregnancy"),
    "sample_build_stops_on_a_check_that_declares_nothing": (
        "national.assembled",
        "national.pregnancy",
    ),
    "stop_at_the_first_place": (
        "national.preflight",
        "national.validation_input_coverage",
    ),
    "stop_before_the_solve": ("national.assembled", "national.pregnancy"),
    "waiting_failure_then_stop_before_the_solve": (
        "national.assembled",
        "national.retirement_distributions",
    ),
    "waived_check_that_crashes": ("national.assembled", "national.ecps_parity"),
    "written_file_fails": ("national.end", "national.end"),
}

#: The stages whose crash stops the build even after an earlier failure.
_NEVER_DEGRADED = {
    "national.retirement_distributions",
    "national.degenerate_input",
    "national.ecps_parity",
    "national.exact_k_puf_capital_gains_tail",
    "national.ssi_take_up_final",
    "national.ssi_take_up_delivery",
    "national.spm_composition",
    "national.stored_inputs",
}
#: The stages whose failure reaches the build's failure lines through the
#: release checks, not at their place.
_NO_LINE_AT_THE_PLACE = {"national.degenerate_input", "national.ecps_parity"}
#: Entries added after the recording: 2.1 · 5's, for lines the tool wrote
#: beside an entry's own, and the tribal status's totals on the finished file
#: (microcosm#1657), by the recorded entry the build reaches just before
#: each: the old runner had no entry for them. Their stages run as the build
#: runs them, waiting for the end, unless the build never reaches that entry
#: (the register's stage, where the tail check's register never loads). Their
#: stand-in checks pass, so they change no recorded outcome: each is passed
#: where its stage ran, and decided as that entry where it did not, except that
#: a diagnostic never blocks.
_ADDED_SINCE_THE_RECORDING = {
    "us_national_medicaid_final_diagnostics": "us_national_ssi_take_up_delivery",
    "us_national_medicaid_final_diagnostics_not_evaluated": (
        "us_national_ssi_take_up_delivery"
    ),
    "us_national_qrf_tail_register_current": "us_national_qrf_tail_concentration",
    "us_national_tribal_status_totals_export": "us_national_esi_premiums_export",
}


@pytest.fixture
def release():
    tool = load_us_gate_tool(NATIONAL_PART)
    tool._close_national_check_run()
    yield tool
    tool._close_national_check_run()


def _run_arguments(root: Path, settings: dict):
    conditions = settings["conditions"]
    fraction = settings["sample_fraction"]
    return national_run_arguments(
        root / "out",
        dry_run_gates_report=(
            root / "dry" / "gates.json" if settings["dry_run"] else None
        ),
        sample=None if fraction is None else {"fraction": fraction},
        sample_receipt=None if fraction is None else root / "receipt.json",
        selection_source_h5=(
            root / "selection.h5" if "frozen_support_selection" in conditions else None
        ),
        exact_k=80_000 if "exact_k_arm" in conditions else None,
        cps_educational_attainment="cps_educational_attainment" in conditions,
        scf_education_debt="scf_education_debt" in conditions,
        **dict.fromkeys(settings["waiver_flags"], True),
    )


@contextlib.contextmanager
def _faults_at(release, settings: dict, stage: str):
    """Make the case's failing and crashing entries of ``stage`` fail or crash
    while its place runs. Several entries share a check function, so the
    stand-ins change place by place."""

    entries = us_national_entries()
    check_of = {entry_id: entries[entry_id].gate for entry_id in stage_entries(stage)}
    failing = {check_of[i] for i in check_of if i in settings["failing_entries"]}
    crashing = [check_of[i] for i in check_of if i in settings["crashing_entries"]]
    with pytest.MonkeyPatch.context() as patch:
        if failing:
            stand_in_gates(patch, NATIONAL_PART, release, failing=failing)
        for name in crashing:

            def crashes(*_args, _name=name, **_kwargs):
                raise KeyError(f"{_name}: stand-in crash")

            patch.setitem(*gate_namespace(release, US_CHECK_SPECS[name].gate), crashes)
        yield


def _place_row(entry_id: str, verdict, *, blocks: bool, error) -> dict:
    return {
        entry_id: {
            "verdict": {
                "name": verdict.name,
                "passed": verdict.passed,
                "failures": list(verdict.failures),
            },
            "blocks": blocks,
            "error": None if error is None else list(error),
        }
    }


def _drive(release, settings: dict, run_arguments) -> dict:
    """Run every place as ``_main`` reaches it: what each got back, and where
    the build stopped."""

    failures: list[str] = []
    places: dict[str, dict] = {}
    recorded: dict = {"places": places, "absent_evidence": None, "stop": None}
    dry_run = settings["dry_run"]
    for stage in applying_stages(release._national_gate_conditions(run_arguments)):
        entry_ids = stage_entries(stage)
        if set(entry_ids) & set(settings["skipped_entries"]):
            continue
        if set(entry_ids) <= set(_ADDED_SINCE_THE_RECORDING):
            if not {
                _ADDED_SINCE_THE_RECORDING[entry_id] for entry_id in entry_ids
            } & set(settings["skipped_entries"]):
                release._national_stage(
                    stage, stage_evidence(stage), decide_at=NATIONAL_END_STAGE
                )
            continue
        evidence = stage_evidence(stage)
        degraded = bool(failures) and stage not in _NEVER_DEGRADED
        with _faults_at(release, settings, stage):
            try:
                if stage == NATIONAL_END_STAGE:
                    absent = current_check_run(NATIONAL_PART).absent_evidence_lines(
                        NATIONAL_END_STAGE
                    )
                    recorded["absent_evidence"] = [
                        line.split("]")[0].lstrip("[") for line in absent
                    ]
                    written, blocked = release._decide_national_checks(evidence)
                    recorded["written_file"] = written
                    if blocked is not None:
                        recorded["stop"] = {"at": "the end", "block": blocked}
                    return recorded
                if stage == NATIONAL_RELEASE_CHECKS_STAGE:
                    summary, lines, crashes = release._evaluate_release_checks(
                        evidence, degraded=degraded
                    )
                    recorded["release_checks"] = {
                        "summary": summary,
                        "failures": lines,
                        "crashes": crashes,
                    }
                    failures.extend([*crashes, *lines])
                elif waits_for_the_end(
                    stage, after_a_failure=bool(failures), dry_run=dry_run
                ):
                    checked = release._national_waiting_check(
                        stage, evidence, degraded=degraded
                    )
                    places.update(
                        _place_row(
                            *entry_ids,
                            checked.verdict,
                            blocks=checked.blocks,
                            error=checked.error,
                        )
                    )
                    if stage not in _NO_LINE_AT_THE_PLACE:
                        if checked.error is not None:
                            failures.append(checked.error_text)
                        elif checked.blocks:
                            failures.extend(checked.verdict.failures)
                else:
                    result = release._national_stage(stage, evidence)
                    (verdict,) = result.verdicts.values()
                    places.update(
                        _place_row(
                            *entry_ids,
                            verdict,
                            blocks=bool(result.blocking),
                            error=None,
                        )
                    )
            except StageBlockedError as blocked:
                recorded["stop"] = {"at": list(entry_ids), "block": blocked}
                if dry_run:
                    # As main()'s close-out does for a refused dry run.
                    assert release._finish_national_checks() is None
                return recorded
            except RuntimeError as crashed:
                recorded["stop"] = {"at": list(entry_ids), "message": str(crashed)}
                return recorded
        if dry_run and stage == NATIONAL_LAST_STAGE_BEFORE_THE_SOLVE:
            break
    assert release._finish_national_checks() is None
    return recorded


def _whole(case: str, key: str) -> dict[str, dict]:
    """A case's recorded rows; the recording leaves out those that are the
    same as in the passing run."""

    return {**_RECORDED["passing"][key], **_CASES[case][key]}


def _expected_entries(case: str) -> dict[str, dict]:
    """The recorded outcomes, with question 5's change applied: on a stopped
    run, an entry without an outcome in a stage after the stop is
    ``unreached``."""

    stages = us_national_part_stages()
    entries = us_national_entries()
    stop = _STOPPED_AT.get(case, (None, None))[1]
    expected = {}
    for entry_id, entry in _whole(case, "entries").items():
        row = {key: entry[key] for key in _COMPARED}
        if (
            stop is not None
            and row["status"] == "evidence_absent"
            and stages.index(entries[entry_id].phase) > stages.index(stop)
        ):
            row = {**row, "status": "unreached", "blocking": False}
        expected[entry_id] = row
    return expected


def _leaving_out(entry_ids: list[str] | None, left_out: set[str]) -> list[str] | None:
    """``entry_ids`` without those in ``left_out``; ``None`` where the run
    never reached the end of the build."""

    if entry_ids is None:
        return None
    return [entry_id for entry_id in entry_ids if entry_id not in left_out]


def _now_unreached(case: str) -> set[str]:
    """The entries question 5's change makes ``unreached`` in ``case``."""

    return {
        entry_id
        for entry_id, row in _expected_entries(case).items()
        if row["status"] != _whole(case, "entries")[entry_id]["status"]
    }


def test_the_recording_covers_every_national_entry_and_names_each_stop() -> None:
    assert sorted(_RECORDED["passing"]["entries"]) == sorted(
        set(us_national_entries())
        - set(_ADDED_SINCE_THE_RECORDING)
        - _ADDED_AFTER_THE_RECORDING
    )
    for name, case in _CASES.items():
        assert case["blocked_at_phase"] == _STOPPED_AT.get(name, (None, None))[0]
    assert set(_STOPPED_AT) <= set(_CASES)


def test_the_stages_whose_crash_always_stops_the_build_are_the_tools() -> None:
    places = stage_places_in_call_order(NATIONAL_PART, "_main")
    always = {place.stage for place in places if place.stops_on_a_crash}
    assert always - {NATIONAL_END_STAGE} == _NEVER_DEGRADED


def test_one_case_has_the_named_change_of_status() -> None:
    changed = {
        (name, entry_id)
        for name, case in _CASES.items()
        if case["entries"] is not None
        for entry_id, row in _expected_entries(name).items()
        if row != {key: _whole(name, "entries")[entry_id][key] for key in _COMPARED}
    }
    assert changed == {
        (
            "full_build_whose_tail_register_never_loads",
            "us_national_qrf_tail_concentration",
        )
    }


def test_the_removed_waivers_change_one_case() -> None:
    """Only ``waived_failures`` used a removed option to go on past a
    failure; it keeps the failure the remaining option waives.
    ``waived_check_that_crashes`` passed a removed option too, but a crash is
    never waived, so it loses only the option."""

    changed = {
        name for name, case in _CASES.items() if case != _RECORDED["cases"][name]
    }
    assert changed == {"waived_failures", "waived_check_that_crashes"}
    crashed = _RECORDED["cases"]["waived_check_that_crashes"]
    assert _CASES["waived_check_that_crashes"] == {
        **crashed,
        "settings": {**crashed["settings"], "waiver_flags": []},
    }
    case = _CASES["waived_failures"]
    assert case["settings"]["waiver_flags"] == ["allow_unpinned_feed"]
    assert case["settings"]["failing_entries"] == ["us_national_esi_anchor_feed"]
    assert {entry_id for entry_id, row in case["entries"].items() if row["waived"]} == {
        "us_national_esi_anchor_feed"
    }


@pytest.mark.parametrize("case", sorted(_CASES))
def test_each_entry_is_decided_as_the_old_runner_decided_it(
    tmp_path, monkeypatch, release, case
) -> None:
    recorded = _CASES[case]
    settings = recorded["settings"]
    run_arguments = _run_arguments(tmp_path, settings)
    stand_in_gates(monkeypatch, NATIONAL_PART, release)
    release._open_national_check_run(run_arguments, release_id=NATIONAL_TEST_RELEASE_ID)
    driven = _drive(release, settings, run_arguments)

    # The entries added after the recording pass wherever their places run.
    for entry_id in _ADDED_AFTER_THE_RECORDING & set(driven["places"]):
        row = driven["places"].pop(entry_id)
        assert row["verdict"]["passed"] is True, entry_id
        assert row["blocks"] is False, entry_id
        assert row["error"] is None, entry_id

    # What each place got back, and the lines the build reports.
    passing = _RECORDED["passing"]["places"]
    assert {
        entry_id: row
        for entry_id, row in driven["places"].items()
        if row != passing[entry_id]
    } == {
        entry_id: row
        for entry_id, row in recorded["places"].items()
        if entry_id != "us_national_stored_inputs_written"
    }
    assert (
        _leaving_out(driven["absent_evidence"], _ADDED_SINCE_THE_RECORDING)
        == recorded["absent_evidence"]
    )
    assert driven.get("release_checks") == recorded.get("release_checks")
    written = recorded["places"].get("us_national_stored_inputs_written")
    assert driven.get("written_file", []) == (
        [] if written is None else written["verdict"]["failures"]
    )

    # Where the build stopped, and on what.
    results_path = release._national_check_results_path(run_arguments)
    stop = recorded["stop"]
    if stop is None:
        assert driven["stop"] is None
    elif stop["raised"] == "crash":
        assert driven["stop"] == {"at": stop["at"], "message": stop["message"]}
    else:
        blocked = driven["stop"]["block"]
        assert driven["stop"]["at"] == stop["at"]
        # The old block named one phase's entries; this one names every
        # blocking entry, but none that is now ``unreached``.
        assert set(stop["blocking"]) - _now_unreached(case) <= set(
            blocked.blocking_gate_ids
        )
        assert blocked.report_path == results_path

    # The results file: the old runner wrote none where a crash left the run
    # unfinished, and neither does this one.
    if recorded["entries"] is None:
        assert not results_path.exists()
        return
    document = json.loads(results_path.read_text())
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    assert part["finished"] is True
    assert part["stopped_at"] == _STOPPED_AT.get(case, (None, None))[1]
    decided = {
        outcome["entry"]: {key: outcome[key] for key in _COMPARED}
        for stage in part["stages"]
        for outcome in stage["outcomes"]
    }
    expected = _expected_entries(case)
    for entry_id in _TRIBAL_STATUS_ENTRIES:
        assert {key: decided[entry_id][key] for key in ("status", "blocking")} == {
            key: expected[_BEFORE_THE_TRIBAL_STATUS][key]
            for key in ("status", "blocking")
        }, entry_id
    for entry_id in _ADDED_AFTER_THE_RECORDING - set(_TRIBAL_STATUS_ENTRIES):
        assert decided[entry_id]["status"] in {"passed", "unreached"}, entry_id
        assert decided[entry_id]["blocking"] is False, entry_id
    added = set(_ADDED_SINCE_THE_RECORDING) | _ADDED_AFTER_THE_RECORDING
    assert {
        entry_id: row for entry_id, row in decided.items() if entry_id not in added
    } == expected
    entries = us_national_entries()
    for entry_id, before in _ADDED_SINCE_THE_RECORDING.items():
        row = decided[entry_id]
        can_block = entries[entry_id].criticality == "release_blocking"
        assert row["status"] != "failed", entry_id
        assert row["status"] == "passed" or (row["status"], row["blocking"]) == (
            expected[before]["status"],
            expected[before]["blocking"] and can_block,
        ), entry_id
    if stop is not None and not settings["dry_run"]:
        assert blocked.stopped_at == part["stopped_at"]
        assert sorted(blocked.blocking_gate_ids) == sorted(
            entry_id for entry_id, row in decided.items() if row["blocking"]
        )
