"""The gate battery deciding a US tool's gates (microcosm#1585 item 11, PR 3).

``us_runtime.gate_enforcement`` holds one part's battery run: each gate
site evaluates its entries where today's gate ran, and the build stops only
where the battery's rule blocks, under the run's posture, conditions and
waivers. These tests drive it over a small manifest of their own, with one
stand-in gate whose verdict each test sets per entry.
"""

from __future__ import annotations

import json

import pytest

from microcosm.build import GateResult
from microcosm.build.country_spec import GatesManifest
from microcosm.build.gate_battery import (
    EvidenceContext,
    FunctionBinding,
    GateBatteryBlockedError,
    GateStatus,
    ReducedBuild,
)
from microcosm.build.us_runtime.gate_enforcement import (
    USGateEnforcement,
    active_gate_enforcement,
    current_gate_enforcement,
    gate_battery_report_path,
    stage_outcomes_path,
)

_STAGES = ["xx.assembled", "xx.transferred", "xx.end"]
_LADDER_REASON = "the run assigns no ladder"
_ALLOW = "--allow-ladder-failures"
_SIZE_DEPENDENT = {
    "classification": "size_dependent",
    "reason": "Fewer households fill fewer of its cells.",
}
_SAMPLE = ReducedBuild(household_cap=1_000)


def _entry(entry_id: str, stage: str, **overrides) -> dict:
    return {
        "id": entry_id,
        "check": "exported_nonzero",
        "stage": stage,
        "criticality": "release_blocking",
        "parameters": {"label": entry_id},
        **overrides,
    }


def _manifest(
    *, report_criticality: str = "diagnostic", size_dependent: tuple[str, ...] = ()
) -> GatesManifest:
    """The test battery; the entries named in ``size_dependent`` declare it."""

    def entry(entry_id: str, stage: str) -> dict:
        if entry_id in size_dependent:
            return _entry(entry_id, stage, size_dependent=_SIZE_DEPENDENT)
        return _entry(entry_id, stage)

    return GatesManifest.from_mapping(
        {
            "version": 1,
            "country": "xx",
            "policy": "gate enforcement test battery",
            "stages": [{"name": stage} for stage in _STAGES],
            "checks": [
                entry("a_first", "xx.assembled"),
                entry("a_second", "xx.assembled"),
                entry("t_first", "xx.transferred"),
                entry("t_second", "xx.transferred"),
                _entry(
                    "z_ladder",
                    "xx.end",
                    applies_when={"condition": "ladder", "otherwise": _LADDER_REASON},
                    waivable=True,
                ),
                _entry("z_report", "xx.end", criticality=report_criticality),
            ],
        }
    )


def _stand_in(frame, label):
    """Pass, fail or crash, as the frame says for this entry."""

    verdict = frame.get(label, True)
    if verdict == "crash":
        raise RuntimeError(f"{label} crashed")
    if verdict:
        return GateResult(name="exported_nonzero", passed=True)
    return GateResult(
        name="exported_nonzero",
        passed=False,
        failures=(f"{label} failed",),
        details={"label": label},
    )


_REGISTRY = {
    "exported_nonzero": FunctionBinding(
        name="exported_nonzero",
        gate=_stand_in,
        parameter_keys=frozenset({"label"}),
        frame_argument="frame",
    )
}


def _battery(
    tmp_path,
    *,
    part: str = "xx_tool",
    release_candidate: bool = True,
    ladder: bool = True,
    waivers=None,
    enforcing: bool = True,
    report_criticality: str = "diagnostic",
    reduced_build: ReducedBuild | None = None,
    size_dependent: tuple[str, ...] = (),
) -> USGateEnforcement:
    return USGateEnforcement(
        _manifest(report_criticality=report_criticality, size_dependent=size_dependent),
        part=part,
        release_id="xx-gate-enforcement-test",
        report_path=gate_battery_report_path(tmp_path, part),
        registry=_REGISTRY,
        release_candidate=release_candidate,
        conditions={"ladder": ladder},
        waivers=waivers,
        enforcing=enforcing,
        reduced_build=reduced_build,
    )


def _frame(**verdicts) -> EvidenceContext:
    return EvidenceContext(frame=verdicts)


def _report(battery: USGateEnforcement) -> dict:
    return json.loads(battery.report_path.read_text())


def _statuses(report: dict) -> dict[str, str]:
    return {entry_id: row["status"] for entry_id, row in report["gates"].items()}


def _gate_all(battery: USGateEnforcement, **verdicts) -> None:
    for entry_ids in (
        ["a_first", "a_second"],
        ["t_first", "t_second"],
        ["z_ladder", "z_report"],
    ):
        battery.gate(entry_ids, _frame(**verdicts))


# ---------------------------------------------------------------------------
# Stage gates: evaluate where today's gate ran, block where the rule says
# ---------------------------------------------------------------------------


def test_a_passing_run_records_every_phase_and_ships(tmp_path) -> None:
    battery = _battery(tmp_path)
    _gate_all(battery)
    payload = battery.finish()
    assert payload["shippable"] is True
    assert payload["phases_evaluated"] == _STAGES
    assert payload["blocked_at_phase"] is None
    assert set(_statuses(payload).values()) == {"passed"}
    assert _report(battery) == payload


def test_a_block_records_the_earlier_phases_then_stops_its_own(tmp_path) -> None:
    battery = _battery(tmp_path)
    battery.gate(["a_first", "a_second"], _frame())
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.gate(["t_first"], _frame(t_first=False))
    assert blocked.value.phase == "xx.transferred"
    assert blocked.value.blocking_gate_ids == ("t_first",)
    assert blocked.value.failures == ("[t_first] t_first failed",)
    assert blocked.value.report_path == battery.report_path
    report = _report(battery)
    assert report["blocked_at_phase"] == "xx.transferred"
    assert report["phases_evaluated"] == ["xx.assembled", "xx.transferred"]
    assert report["shippable"] is False
    statuses = _statuses(report)
    assert statuses["a_first"] == statuses["a_second"] == "passed"
    assert statuses["t_first"] == "failed"
    assert statuses["t_second"] == "unreached"
    # No later stage may run once the battery has blocked.
    with pytest.raises(ValueError, match="blocked"):
        battery.gate(["z_report"], _frame())


def test_every_entry_a_site_names_is_evaluated_before_one_blocks(tmp_path) -> None:
    battery = _battery(tmp_path)
    battery.gate(["a_first", "a_second"], _frame())
    battery.gate(["t_first", "t_second"], _frame())
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.gate(["z_ladder", "z_report"], _frame(z_ladder=False))
    assert blocked.value.blocking_gate_ids == ("z_ladder",)
    statuses = _statuses(_report(battery))
    assert statuses["z_ladder"] == "failed"
    assert statuses["z_report"] == "passed"


def test_a_gate_that_cannot_run_fails_closed_and_blocks(tmp_path) -> None:
    battery = _battery(tmp_path)
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.gate(["a_first"], _frame(a_first="crash"))
    assert blocked.value.blocking_gate_ids == ("a_first",)
    outcome = battery.outcome("a_first")
    assert outcome.status is GateStatus.FAILED
    assert "evaluation_error" in outcome.result.details


@pytest.mark.parametrize("release_candidate", [True, False])
def test_an_entry_whose_site_did_not_run_is_evidence_absent(
    tmp_path, release_candidate
) -> None:
    battery = _battery(tmp_path, release_candidate=release_candidate)
    battery.gate(["a_first"], _frame())
    battery.gate(["t_first", "t_second"], _frame())
    battery.gate(["z_ladder", "z_report"], _frame())
    if release_candidate:
        with pytest.raises(GateBatteryBlockedError) as blocked:
            battery.finish()
        assert blocked.value.phase == "xx.assembled"
        assert blocked.value.blocking_gate_ids == ("a_second",)
        assert "[a_second] no outcome" in str(blocked.value)
    else:
        # A build that is not a release candidate records the gap and goes on.
        battery.finish()
    report = _report(battery)
    assert report["gates"]["a_second"]["status"] == "evidence_absent"
    assert report["shippable"] is False


@pytest.mark.parametrize(
    ("criticality", "blocks"), [("diagnostic", False), ("release_blocking", True)]
)
def test_the_check_files_criticality_alone_decides_whether_a_failure_blocks(
    tmp_path, criticality, blocks
) -> None:
    battery = _battery(tmp_path, report_criticality=criticality)
    battery.gate(["a_first", "a_second"], _frame())
    battery.gate(["t_first", "t_second"], _frame())
    if blocks:
        with pytest.raises(GateBatteryBlockedError):
            battery.gate(["z_ladder", "z_report"], _frame(z_report=False))
        return
    battery.gate(["z_ladder", "z_report"], _frame(z_report=False))
    payload = battery.finish()
    assert payload["gates"]["z_report"]["status"] == "failed"
    assert payload["shippable"] is True


def test_a_dry_run_records_every_phase_and_never_blocks(tmp_path) -> None:
    battery = _battery(tmp_path, enforcing=False)
    _gate_all(battery, a_first=False)
    payload = battery.finish()
    assert payload["phases_evaluated"] == _STAGES
    assert payload["blocked_at_phase"] is None
    assert payload["gates"]["a_first"]["status"] == "failed"
    assert payload["shippable"] is False


def test_the_batched_path_blocks_when_its_phase_closes(tmp_path) -> None:
    battery = _battery(tmp_path)
    outcomes = battery.evaluate(["a_first", "a_second"], _frame(a_first=False))
    assert [outcome.status for outcome in outcomes] == [
        GateStatus.FAILED,
        GateStatus.PASSED,
    ]
    assert battery.blocked_at_phase is None
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.close_phase("xx.assembled")
    assert blocked.value.blocking_gate_ids == ("a_first",)
    assert battery.blocked_at_phase == "xx.assembled"
    with pytest.raises(ValueError, match="not in the declared order"):
        _battery(tmp_path / "other").close_phase("exported")


def test_a_batched_stage_blocks_where_a_stage_gate_would_have(tmp_path) -> None:
    # The stage gathers t_first's verdict, then stops on it; t_second belongs
    # to a later stage of the same phase.
    battery = _battery(tmp_path)
    battery.gate(["a_first", "a_second"], _frame())
    outcomes = battery.evaluate(["t_first"], _frame(t_first=False))
    assert battery.run.phases_evaluated == ()
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.enforce_stage(outcomes)
    assert blocked.value.phase == "xx.transferred"
    assert blocked.value.blocking_gate_ids == ("t_first",)
    assert blocked.value.failures == ("[t_first] t_first failed",)
    report = _report(battery)
    assert report["blocked_at_phase"] == "xx.transferred"
    statuses = _statuses(report)
    assert statuses["a_first"] == statuses["a_second"] == "passed"
    assert statuses["t_first"] == "failed"
    assert statuses["t_second"] == "unreached"


def test_a_batched_stage_that_does_not_block_leaves_its_phase_open(
    tmp_path,
) -> None:
    battery = _battery(tmp_path, waivers={"z_ladder": (_ALLOW,)})
    battery.gate(["a_first", "a_second"], _frame())
    battery.enforce_stage(battery.evaluate(["t_first"], _frame()))
    # Nothing is recorded, so a later stage goes on with the phase.
    assert battery.run.phases_evaluated == ()
    battery.gate(["t_second"], _frame())
    # A waived failure the gate measured does not stop the stage either.
    battery.enforce_stage(
        battery.evaluate(["z_ladder", "z_report"], _frame(z_ladder=False))
    )
    payload = battery.finish()
    assert payload["gates"]["z_ladder"]["status"] == "failed"
    assert payload["shippable"] is True


def test_a_batched_stage_blocks_only_on_its_runs_own_outcomes(tmp_path) -> None:
    other = _battery(tmp_path / "other")
    (foreign,) = other.evaluate(["a_first"], _frame(a_first=False))
    battery = _battery(tmp_path)
    with pytest.raises(ValueError, match=r"\['a_first'\] are not the outcomes"):
        battery.enforce_stage([foreign])
    dry = _battery(tmp_path / "dry", enforcing=False)
    dry.enforce_stage(dry.evaluate(["a_first"], _frame(a_first=False)))
    assert dry.blocked_at_phase is None
    _gate_all(battery)
    battery.finish()
    with pytest.raises(RuntimeError, match="has finished"):
        battery.enforce_stage([battery.outcome("a_first")])


# ---------------------------------------------------------------------------
# Waivers and run conditions
# ---------------------------------------------------------------------------


def test_a_waived_failure_the_gate_measured_is_recorded_and_ships(tmp_path) -> None:
    battery = _battery(tmp_path, waivers={"z_ladder": (_ALLOW,)})
    _gate_all(battery, z_ladder=False)
    payload = battery.finish()
    assert payload["gates"]["z_ladder"]["status"] == "failed"
    assert payload["waivers"] == {"z_ladder": [_ALLOW]}
    assert payload["shippable"] is True


def test_a_waiver_does_not_excuse_a_gate_that_could_not_measure(tmp_path) -> None:
    battery = _battery(tmp_path, waivers={"z_ladder": (_ALLOW,)})
    battery.gate(["a_first", "a_second"], _frame())
    battery.gate(["t_first", "t_second"], _frame())
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.gate(["z_ladder", "z_report"], _frame(z_ladder="crash"))
    assert blocked.value.blocking_gate_ids == ("z_ladder",)


def test_only_an_entry_declared_waivable_can_be_waived(tmp_path) -> None:
    with pytest.raises(ValueError, match="not declared waivable"):
        _battery(tmp_path, waivers={"t_first": (_ALLOW,)})


def test_an_entry_whose_condition_is_false_never_runs(tmp_path) -> None:
    battery = _battery(tmp_path, ladder=False)
    battery.gate(["a_first", "a_second"], _frame())
    battery.gate(["t_first", "t_second"], _frame())
    # Its site may still name it: the gate is not called.
    outcomes = battery.gate(["z_ladder", "z_report"], _frame(z_ladder="crash"))
    assert outcomes[0].status is GateStatus.NOT_APPLICABLE
    payload = battery.finish()
    assert payload["gates"]["z_ladder"]["status"] == "not_applicable"
    assert payload["gates"]["z_ladder"]["reason"] == _LADDER_REASON
    assert payload["conditions"] == {"ladder": False}
    assert payload["shippable"] is True


def test_an_entry_whose_condition_is_false_needs_no_site(tmp_path) -> None:
    battery = _battery(tmp_path, ladder=False)
    battery.gate(["a_first", "a_second"], _frame())
    battery.gate(["t_first", "t_second"], _frame())
    battery.gate(["z_report"], _frame())
    payload = battery.finish()
    assert payload["gates"]["z_ladder"]["status"] == "not_applicable"
    assert payload["shippable"] is True


def test_the_run_states_each_condition_its_entries_use(tmp_path) -> None:
    with pytest.raises(ValueError):
        USGateEnforcement(
            _manifest(),
            part="xx_tool",
            release_id="xx-gate-enforcement-test",
            report_path=tmp_path / "report.json",
            registry=_REGISTRY,
            release_candidate=True,
        )


# ---------------------------------------------------------------------------
# Reduced builds
# ---------------------------------------------------------------------------


def _reduced(tmp_path, **kwargs) -> USGateEnforcement:
    kwargs.setdefault("release_candidate", False)
    kwargs.setdefault("reduced_build", _SAMPLE)
    return _battery(tmp_path, size_dependent=("t_first",), **kwargs)


def test_a_reduced_build_records_a_size_dependent_failure_and_goes_on(
    tmp_path,
) -> None:
    battery = _reduced(tmp_path)
    assert battery.reduced_build == _SAMPLE
    _gate_all(battery, t_first=False)
    payload = battery.finish()
    assert payload["blocked_at_phase"] is None
    assert payload["phases_evaluated"] == _STAGES
    assert payload["reduced_build"] == {"sample_fraction": None, "household_cap": 1_000}
    row = payload["gates"]["t_first"]
    assert row["status"] == "failed"
    assert row["reduced_build_record"] == _SIZE_DEPENDENT
    assert payload["shippable"] is False
    # The same build at full size stops at the failure.
    full = _reduced(tmp_path / "full", reduced_build=None)
    assert full.reduced_build is None
    full.gate(["a_first", "a_second"], _frame())
    with pytest.raises(GateBatteryBlockedError) as blocked:
        full.gate(["t_first"], _frame(t_first=False))
    assert blocked.value.blocking_gate_ids == ("t_first",)


def test_a_build_says_which_entries_failures_it_lets_through(tmp_path) -> None:
    reduced = _reduced(tmp_path)
    assert reduced.size_dependence("t_first").to_payload() == _SIZE_DEPENDENT
    assert reduced.size_dependence("t_second") is None
    full = _reduced(tmp_path / "full", reduced_build=None)
    assert full.size_dependence("t_first") is None


def test_a_reduced_build_still_stops_on_another_entrys_failure(tmp_path) -> None:
    battery = _reduced(tmp_path)
    battery.gate(["a_first", "a_second"], _frame())
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.gate(["t_first", "t_second"], _frame(t_first=False, t_second=False))
    assert blocked.value.blocking_gate_ids == ("t_second",)
    report = _report(battery)
    assert report["blocked_at_phase"] == "xx.transferred"
    assert report["gates"]["t_first"]["reduced_build_record"] == _SIZE_DEPENDENT
    assert "reduced_build_record" not in report["gates"]["t_second"]


def test_a_reduced_build_still_stops_on_a_check_that_could_not_measure(
    tmp_path,
) -> None:
    battery = _reduced(tmp_path)
    battery.gate(["a_first", "a_second"], _frame())
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.gate(["t_first"], _frame(t_first="crash"))
    assert blocked.value.blocking_gate_ids == ("t_first",)


def test_the_batched_path_lets_the_same_failure_through(tmp_path) -> None:
    battery = _reduced(tmp_path)
    battery.gate(["a_first", "a_second"], _frame())
    battery.evaluate(["t_first", "t_second"], _frame(t_first=False))
    battery.close_phase("xx.transferred")
    assert battery.blocked_at_phase is None


def test_a_batched_stage_lets_the_same_failure_through(tmp_path) -> None:
    battery = _reduced(tmp_path)
    battery.gate(["a_first", "a_second"], _frame())
    battery.enforce_stage(battery.evaluate(["t_first"], _frame(t_first=False)))
    assert battery.blocked_at_phase is None
    # The same stage at full size stops at the failure.
    full = _reduced(tmp_path / "full", reduced_build=None)
    full.gate(["a_first", "a_second"], _frame())
    outcomes = full.evaluate(["t_first"], _frame(t_first=False))
    with pytest.raises(GateBatteryBlockedError) as blocked:
        full.enforce_stage(outcomes)
    assert blocked.value.blocking_gate_ids == ("t_first",)


def test_a_reduced_build_cannot_be_a_release_candidate(tmp_path) -> None:
    with pytest.raises(ValueError, match="cannot be a release candidate"):
        _reduced(tmp_path, release_candidate=True)


def _settings(path) -> tuple[object, object, object]:
    saved = json.loads(path.read_text())
    return (
        saved["schema_version"],
        saved["release_candidate"],
        saved["reduced_build"],
    )


def test_saved_outcomes_record_the_runs_release_candidate_and_reduction(
    tmp_path,
) -> None:
    checkpoints = tmp_path / "checkpoints"
    reduced = _reduced(tmp_path / "reduced")
    reduced.gate(["a_first", "a_second"], _frame())
    reduced_path = stage_outcomes_path(checkpoints, "reduced_step")
    reduced.save_outcomes(reduced_path)
    full = _battery(tmp_path / "full", size_dependent=("t_first",))
    full.gate(["a_first", "a_second"], _frame())
    full_path = stage_outcomes_path(checkpoints, "full_step")
    full.save_outcomes(full_path)

    assert _settings(reduced_path) == (
        2,
        False,
        {"sample_fraction": None, "household_cap": 1_000},
    )
    assert _settings(full_path) == (2, True, None)
    # A run with the same settings loads each file.
    assert len(_reduced(tmp_path / "later").load_outcomes(reduced_path)) == 2
    later_full = _battery(tmp_path / "later_full", size_dependent=("t_first",))
    assert len(later_full.load_outcomes(full_path)) == 2


@pytest.mark.parametrize(
    ("release_candidate", "reduced_build"),
    [
        pytest.param(True, None, id="a_full_build"),
        pytest.param(False, None, id="a_build_that_is_not_reduced"),
        pytest.param(False, ReducedBuild(household_cap=2_000), id="another_cap"),
        pytest.param(False, ReducedBuild(sample_fraction=0.05), id="a_fraction"),
    ],
)
def test_saved_outcomes_of_a_run_with_other_settings_are_refused(
    tmp_path, release_candidate, reduced_build
) -> None:
    saving = _reduced(tmp_path / "saving")
    saving.gate(["a_first", "a_second"], _frame())
    path = stage_outcomes_path(tmp_path / "checkpoints", "first_step")
    saving.save_outcomes(path)
    loading = _battery(
        tmp_path / "loading",
        release_candidate=release_candidate,
        reduced_build=reduced_build,
        size_dependent=("t_first",),
    )
    with pytest.raises(
        ValueError,
        match="saved by a run with other release-candidate or reduction "
        "settings.*start a new checkpoint directory",
    ):
        loading.load_outcomes(path)
    assert loading.outcome("a_first") is None


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param(lambda payload: payload.pop("release_candidate"), id="no_flag"),
        pytest.param(lambda payload: payload.pop("reduced_build"), id="no_reduction"),
        pytest.param(
            lambda payload: payload.update(release_candidate=0), id="a_number_for_false"
        ),
        pytest.param(
            lambda payload: payload["reduced_build"].update(household_cap=1_000.0),
            id="a_cap_that_is_not_whole",
        ),
    ],
)
def test_saved_settings_must_be_the_ones_a_run_writes(tmp_path, tamper) -> None:
    saving = _reduced(tmp_path / "saving")
    saving.gate(["a_first", "a_second"], _frame())
    path = stage_outcomes_path(tmp_path / "checkpoints", "first_step")
    saving.save_outcomes(path)
    payload = json.loads(path.read_text())
    tamper(payload)
    path.write_text(json.dumps(payload))
    loading = _reduced(tmp_path / "loading")
    with pytest.raises(ValueError, match="other release-candidate or reduction"):
        loading.load_outcomes(path)
    assert loading.outcome("a_first") is None


# ---------------------------------------------------------------------------
# One evaluation per entry, and the run's lifecycle
# ---------------------------------------------------------------------------


def test_each_entry_is_evaluated_once_per_run(tmp_path) -> None:
    battery = _battery(tmp_path)
    battery.gate(["a_first"], _frame())
    with pytest.raises(ValueError, match="already have an outcome"):
        battery.gate(["a_first"], _frame())
    with pytest.raises(TypeError, match="not one string"):
        battery.gate("a_second", _frame())


def test_a_finished_run_evaluates_nothing_more(tmp_path) -> None:
    battery = _battery(tmp_path)
    _gate_all(battery)
    battery.finish()
    with pytest.raises(RuntimeError, match="has finished"):
        battery.evaluate(["a_first"], _frame())
    with pytest.raises(RuntimeError, match="already finished"):
        battery.finish()


def test_clearing_removes_an_earlier_runs_report(tmp_path) -> None:
    battery = _battery(tmp_path)
    battery.report_path.parent.mkdir(parents=True)
    battery.report_path.write_text("{}\n")
    battery.clear_report()
    assert not battery.report_path.exists()
    battery.clear_report()


def test_the_report_and_the_saved_outcomes_have_fixed_paths(tmp_path) -> None:
    assert gate_battery_report_path(tmp_path, "base") == (
        tmp_path / "gate_battery" / "us_base.gate_battery_report.json"
    )
    assert stage_outcomes_path(tmp_path, "final_export") == (
        tmp_path / "gate_battery" / "final_export.outcomes.json"
    )
    with pytest.raises(ValueError, match="plain identifier"):
        stage_outcomes_path(tmp_path, "../final_export")


# ---------------------------------------------------------------------------
# The carry between stage processes
# ---------------------------------------------------------------------------


def _carried(outcome):
    return (outcome.status, outcome.result, outcome.reason, outcome.evidence_sha256)


def test_a_later_process_loads_each_saved_outcome_exactly(tmp_path) -> None:
    waivers = {"z_ladder": (_ALLOW,)}
    first = _battery(tmp_path / "first", waivers=waivers)
    first.gate(["a_first", "a_second"], _frame())
    first.gate(["z_ladder"], _frame(z_ladder=False))
    path = stage_outcomes_path(tmp_path / "checkpoints", "first_step")
    first.save_outcomes(path)

    second = _battery(tmp_path / "second", waivers=waivers)
    loaded = second.load_outcomes(path)
    assert [outcome.entry.id for outcome in loaded] == [
        "a_first",
        "a_second",
        "z_ladder",
    ]
    for outcome in loaded:
        assert _carried(outcome) == _carried(first.outcome(outcome.entry.id))
        assert second.outcome(outcome.entry.id) is outcome
    second.gate(["t_first", "t_second"], _frame())
    second.gate(["z_report"], _frame())
    second.save_outcomes(stage_outcomes_path(tmp_path / "checkpoints", "second"))
    payload = second.finish()
    assert payload["shippable"] is True
    assert payload["gates"]["z_ladder"]["status"] == "failed"
    # Each process saves only what it evaluated itself.
    saved = json.loads(
        stage_outcomes_path(tmp_path / "checkpoints", "second").read_text()
    )
    assert [row["id"] for row in saved["outcomes"]] == [
        "t_first",
        "t_second",
        "z_report",
    ]


def test_a_carried_outcome_keeps_its_status_when_a_later_process_stops_earlier(
    tmp_path,
) -> None:
    # Review of #2023: a process that loaded outcomes of a later phase, then
    # stopped the build in an earlier one, reported them unreached, though the
    # process that saved them had measured them.
    first = _battery(tmp_path / "first")
    first.evaluate(["t_first"], _frame(t_first=False))
    first.evaluate(["z_ladder"], _frame())
    path = stage_outcomes_path(tmp_path / "checkpoints", "first_step")
    first.save_outcomes(path)

    second = _battery(tmp_path / "second")
    loaded = second.load_outcomes(path)
    # The part's run holds them, and the runtime reads them from it.
    for outcome in loaded:
        assert second.run.stage_outcomes[outcome.entry.id] is outcome
        assert second.outcome(outcome.entry.id) is outcome
    with pytest.raises(GateBatteryBlockedError) as blocked:
        second.gate(["a_first"], _frame(a_first=False))
    assert blocked.value.phase == "xx.assembled"
    report = _report(second)
    assert report["blocked_at_phase"] == "xx.assembled"
    assert report["phases_evaluated"] == ["xx.assembled"]
    assert report["shippable"] is False
    statuses = _statuses(report)
    assert statuses["a_first"] == "failed"
    assert statuses["a_second"] == "unreached"
    # Measured by the first process, each keeps the status it saved: the
    # failure is failed, with its gate's failure line.
    assert statuses["t_first"] == "failed"
    assert report["gates"]["t_first"]["failures"] == ["t_first failed"]
    assert statuses["z_ladder"] == "passed"
    # The entries no process evaluated are unreached.
    assert statuses["t_second"] == statuses["z_report"] == "unreached"


def test_a_carried_absent_outcome_still_blocks_a_release_candidate(tmp_path) -> None:
    first = _battery(tmp_path / "first")
    # Evaluated without its frame: the gate cannot run, and says so.
    (absent,) = first.evaluate(["a_first"], EvidenceContext())
    assert absent.status is GateStatus.EVIDENCE_ABSENT
    path = stage_outcomes_path(tmp_path / "checkpoints", "first_step")
    first.save_outcomes(path)
    second = _battery(tmp_path / "second")
    second.load_outcomes(path)
    second.gate(["a_second"], _frame())
    with pytest.raises(GateBatteryBlockedError) as blocked:
        second.close_phase("xx.assembled")
    assert blocked.value.blocking_gate_ids == ("a_first",)


def _saved(tmp_path, *, release_candidate: bool = True) -> tuple[dict, object]:
    first = _battery(
        tmp_path / "first",
        release_candidate=release_candidate,
        waivers={"z_ladder": (_ALLOW,)},
    )
    first.gate(["a_first", "a_second"], _frame())
    first.gate(["z_ladder"], _frame(z_ladder=False))
    path = stage_outcomes_path(tmp_path / "checkpoints", "first_step")
    first.save_outcomes(path)
    return json.loads(path.read_text()), path


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (lambda payload: payload.update(kind="other"), "is not a"),
        (
            lambda payload: payload.update(schema_version=1),
            "is not a 'us_gate_battery_stage_outcomes' file of schema 2; start a "
            "new checkpoint directory",
        ),
        (lambda payload: payload.update(scope="yy_tool"), "of part 'yy_tool'"),
        (
            lambda payload: payload.update(gates_manifest_sha256="0" * 64),
            "another 'xx_tool' gate manifest",
        ),
        (lambda payload: payload.update(outcomes={}), "must be a list"),
        (
            lambda payload: payload["outcomes"].append(dict(payload["outcomes"][0])),
            "more than once",
        ),
        (
            lambda payload: payload["outcomes"][0].update(id="a_third"),
            "does not declare",
        ),
        (
            lambda payload: payload["outcomes"][0].update(phase="xx.end"),
            "differs from its entry",
        ),
        (
            lambda payload: payload["outcomes"][0].update(status="unreached"),
            "never saves an unreached outcome",
        ),
        (
            lambda payload: payload["outcomes"][2].update(failures="z_ladder failed"),
            "malformed",
        ),
        (
            lambda payload: payload["outcomes"][0].update(note="edited"),
            "does not rebuild exactly",
        ),
    ],
)
def test_saved_outcomes_that_do_not_rebuild_exactly_are_refused(
    tmp_path, tamper, message
) -> None:
    payload, path = _saved(tmp_path)
    tamper(payload)
    path.write_text(json.dumps(payload))
    second = _battery(tmp_path / "second", waivers={"z_ladder": (_ALLOW,)})
    with pytest.raises(ValueError, match=message):
        second.load_outcomes(path)
    # The whole file is checked before any outcome is added.
    assert second.outcome("a_first") is None


def test_unreadable_saved_outcomes_are_refused(tmp_path) -> None:
    path = stage_outcomes_path(tmp_path, "first_step")
    path.parent.mkdir(parents=True)
    path.write_text("not json")
    with pytest.raises(ValueError, match="cannot read gate outcomes"):
        _battery(tmp_path).load_outcomes(path)


def test_saved_outcomes_never_replace_or_follow_this_runs_own(tmp_path) -> None:
    _, path = _saved(tmp_path)
    holds = _battery(tmp_path / "holds", waivers={"z_ladder": (_ALLOW,)})
    holds.gate(["a_first"], _frame())
    with pytest.raises(ValueError, match="already have an outcome"):
        holds.load_outcomes(path)
    # A run that is not a release candidate closes a phase without every
    # outcome, and loads only outcomes saved under the same settings.
    _, dev_path = _saved(tmp_path / "dev", release_candidate=False)
    recorded = _battery(
        tmp_path / "recorded",
        release_candidate=False,
        waivers={"z_ladder": (_ALLOW,)},
    )
    recorded.close_phase("xx.assembled")
    with pytest.raises(ValueError, match="already recorded"):
        recorded.load_outcomes(dev_path)
    # Nor are the same outcomes loaded twice.
    twice = _battery(tmp_path / "twice", waivers={"z_ladder": (_ALLOW,)})
    twice.load_outcomes(path)
    with pytest.raises(ValueError, match="already have an outcome"):
        twice.load_outcomes(path)


def test_saved_outcomes_must_agree_with_the_runs_conditions(tmp_path) -> None:
    _, path = _saved(tmp_path)
    without_ladder = _battery(tmp_path / "second", ladder=False)
    with pytest.raises(ValueError):
        without_ladder.load_outcomes(path)
    assert without_ladder.outcome("a_first") is None


def test_a_process_whose_outcomes_are_missing_leaves_its_entries_absent(
    tmp_path,
) -> None:
    # Its entries have no outcome here, so even the phase the build stopped in
    # records them evidence_absent, never unreached: the missing process may
    # have run them.
    battery = _battery(tmp_path, release_candidate=False)
    battery.note_missing_outcomes("the first step saved no gate outcomes")
    assert battery.missing_outcomes == ("the first step saved no gate outcomes",)
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.gate(["t_first"], _frame(t_first=False))
    assert blocked.value.phase == "xx.transferred"
    report = _report(battery)
    for entry_id in ("a_first", "a_second", "t_second"):
        row = report["gates"][entry_id]
        assert row["status"] == "evidence_absent"
        assert "the first step saved no gate outcomes" in row["reason"]


# ---------------------------------------------------------------------------
# The run a tool arms for its gate sites
# ---------------------------------------------------------------------------


def test_a_gate_site_finds_the_innermost_armed_run_of_its_part(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="no 'xx_tool' gate battery is armed"):
        current_gate_enforcement("xx_tool")
    outer = _battery(tmp_path / "outer")
    inner = _battery(tmp_path / "inner")
    other = _battery(tmp_path / "other", part="yy_tool")
    with active_gate_enforcement(outer):
        with active_gate_enforcement(other), active_gate_enforcement(inner):
            assert current_gate_enforcement("xx_tool") is inner
            assert current_gate_enforcement("yy_tool") is other
        assert current_gate_enforcement("xx_tool") is outer
    with pytest.raises(RuntimeError):
        current_gate_enforcement("xx_tool")
