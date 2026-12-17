"""The ACS local release tool: the gate battery decides its gates (#1585 item 11).

``tools/build_us_acs_local_release.py`` evaluates each entry of its scope of
``us/gates.json`` (``us_local``) through the shared gate battery, which stops
a stage only where its rule blocks under the run's posture, condition and
waivers. A full build is a release candidate and a sample build is not; the
block location applies on block_v1 staging; and ``--allow-esi-premium-gaps``
waives exactly the two ESI premium entries. Each stage, whether it runs as
its own process or not, arms its own battery, takes the outcomes the earlier
stages saved and saves its own when it completes. Finalize evaluates its
entries without stopping and blocks on them together; package records the
last phases and writes the report before the release. These tests drive
those seams with stand-in gates; the stages themselves are not run.
"""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from microcosm.build.gate_battery import EvidenceContext, GateStatus
from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.battery_bindings import us_gate_specs
from microcosm.build.us_runtime.gate_enforcement import current_gate_enforcement
from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest
from test_support.microcosm_build.us_acs_local_release_tool import (
    US_LOCAL_STAGE_ENTRIES,
)
from test_support.microcosm_build.us_gate_shadow import (
    gate_namespace,
    load_us_gate_tool,
    stand_in_gates,
)

_MANIFEST = us_scoped_gate_manifest("us_local")
_ENTRIES = {entry.id: entry for entry in _MANIFEST.gates}
_SPECS = {spec.check: spec for spec in us_gate_specs("us_local")}
_STAGES = ("materialize", "calibrate", "finalize", "package")
_ALLOW = "--allow-esi-premium-gaps"
_ESI = ("us_local_esi_premiums_signal", "us_local_esi_premiums_anchor")
_LOCATION = "us_local_block_location"


@pytest.fixture
def acs():
    return load_us_gate_tool("us_local")


def _args(
    tmp_path,
    *,
    location: str = "legacy",
    sample_fraction: float = 1.0,
    max_households: int | None = None,
    allow_esi_premium_gaps: bool = False,
):
    orchestration: dict[str, object] = {"max_households": max_households}
    if location == "block_v1":
        orchestration["location_rule"] = "block_v1"
    summary = tmp_path / "staging.summary.json"
    summary.write_text(json.dumps({"orchestration": orchestration}))
    return SimpleNamespace(
        checkpoint_dir=tmp_path / "checkpoints",
        staging_h5=tmp_path / "staging.h5",
        staging_summary=summary,
        sample_fraction=sample_fraction,
        allow_esi_premium_gaps=allow_esi_premium_gaps,
    )


def _report(acs, args) -> dict:
    return json.loads(acs._local_gate_battery_report_path(args).read_text())


def _stage_of(entry_id: str) -> str:
    (stage,) = [
        stage for stage, ids in US_LOCAL_STAGE_ENTRIES.items() if entry_id in ids
    ]
    return stage


def _applies(acs, args, entry_id: str) -> bool:
    condition = _ENTRIES[entry_id].applies_when
    return condition is None or acs._local_gate_conditions(args)[condition.condition]


def _stage_entries(acs, args, stage: str) -> list[str]:
    return [
        entry_id
        for entry_id in US_LOCAL_STAGE_ENTRIES[stage]
        if _applies(acs, args, entry_id)
    ]


def _evidence(entry_id: str) -> EvidenceContext:
    """Evidence of the right shape; the stand-in gates ignore its values."""

    spec = _SPECS[_ENTRIES[entry_id].parameters["check"]]
    return EvidenceContext(
        frame=object() if spec.needs_frame else None,
        artifacts={key: object() for key in spec.artifact_keys},
    )


def _evaluate(acs, stage: str, entry_id: str, outcomes: list) -> GateResult:
    """Evaluate an entry as its stage's site does: finalize gathers its
    verdicts and blocks on them later; the other stages stop at the site."""

    if stage == "finalize":
        return acs._battery_evaluate(entry_id, _evidence(entry_id), outcomes)
    return acs._battery_gate(entry_id, _evidence(entry_id))


def _run_stage(acs, args, stage: str) -> None:
    """Run ``stage``'s sites in its own armed battery, as its process does:
    the stage saves its outcomes, and package writes the report instead."""

    with acs._local_stage_gate_battery(args, stage) as save:
        outcomes: list = []
        for entry_id in _stage_entries(acs, args, stage):
            _evaluate(acs, stage, entry_id, outcomes)
        if stage == "finalize":
            acs._enforce_battery_stage(outcomes)
        if stage == "package":
            acs._finish_gate_battery()
        else:
            save()


def test_the_stage_map_covers_the_scope_in_phase_order() -> None:
    staged = [entry_id for ids in US_LOCAL_STAGE_ENTRIES.values() for entry_id in ids]
    assert sorted(staged) == sorted(_ENTRIES)
    assert len(staged) == len(set(staged))
    phases = {
        "materialize": "assembled",
        "calibrate": "assembled",
        "finalize": "terminal",
        "package": "terminal",
    }
    for stage, ids in US_LOCAL_STAGE_ENTRIES.items():
        assert {_ENTRIES[entry_id].phase for entry_id in ids} == {phases[stage]}
    assert tuple(US_LOCAL_STAGE_ENTRIES) == _STAGES


def test_the_tool_keeps_every_gate_its_bindings_call(acs) -> None:
    tool = vars(acs)
    names = {
        reference.removeprefix("tool:")
        for spec in _SPECS.values()
        for reference in (spec.gate, spec.failure_lines)
        if reference is not None and reference.startswith("tool:")
    }
    assert all(name in tool for name in names)
    # The tuple keeps every imported one; the tool defines the others.
    imported = {
        name
        for name in names
        if getattr(tool[name], "__module__", None) != acs.__name__
    }
    assert {id(tool[name]) for name in imported} == {
        id(gate) for gate in acs._BATTERY_GATE_FUNCTIONS
    }
    assert len(acs._BATTERY_GATE_FUNCTIONS) == len(imported)


def test_the_finalize_summary_names_each_entry_the_battery_decides(acs) -> None:
    # The district ESS entry is diagnostic, and the tool's own code decides
    # its blocking under --district-ess-gate-blocking.
    assert set(acs._FINALIZE_GATE_ENTRIES.values()) == set(
        US_LOCAL_STAGE_ENTRIES["finalize"]
    ) - {"us_local_district_ess_collapse"}
    assert set(acs.ESI_PREMIUM_GATE_NAMES) <= set(acs._FINALIZE_GATE_ENTRIES)


def test_a_gate_site_outside_an_armed_run_raises(acs) -> None:
    with pytest.raises(RuntimeError, match="no 'us_local' gate battery is armed"):
        acs._battery_frame_gate("us_local_take_up", object())


@pytest.mark.parametrize(
    ("function", "stage"),
    [
        ("do_materialize", "materialize"),
        ("do_calibrate", "calibrate"),
        ("do_finalize", "finalize"),
        ("do_package", "package"),
    ],
)
def test_each_stage_runs_under_its_own_battery(acs, function, stage) -> None:
    run_stage = getattr(acs, function)
    assert run_stage.__wrapped__.__name__ == function
    assert inspect.getclosurevars(run_stage).nonlocals["stage"] == stage
    # qa evaluates no entry and arms nothing.
    assert not hasattr(acs.do_qa, "__wrapped__")


def test_a_stage_saves_its_outcomes_only_when_it_returns(
    tmp_path, monkeypatch, acs
) -> None:
    stand_in_gates(monkeypatch, "us_local", acs)
    args = _args(tmp_path)

    def materialize(args):
        for entry_id in US_LOCAL_STAGE_ENTRIES["materialize"]:
            acs._battery_gate(entry_id, _evidence(entry_id))

    acs._local_gate_stage("materialize")(materialize)(args)
    saved = json.loads(acs._local_stage_outcomes_path(args, "materialize").read_text())
    assert [row["id"] for row in saved["outcomes"]] == list(
        US_LOCAL_STAGE_ENTRIES["materialize"]
    )
    # A stage that raises saves none, and no battery stays armed.

    def calibrate(args):
        acs._battery_gate(
            "us_local_hours_calibrate", _evidence("us_local_hours_calibrate")
        )
        raise SystemExit("calibrate: refused")

    with pytest.raises(SystemExit, match="calibrate: refused"):
        acs._local_gate_stage("calibrate")(calibrate)(args)
    assert not acs._local_stage_outcomes_path(args, "calibrate").exists()
    with pytest.raises(RuntimeError, match="no 'us_local' gate battery is armed"):
        current_gate_enforcement("us_local")


def test_a_rerun_stage_that_stops_leaves_no_earlier_runs_outcomes(
    tmp_path, monkeypatch, acs
) -> None:
    # A stage first discards what an earlier run saved for it and every later
    # stage: run 2's finalize, stopped, leaves none of run 1's for package to
    # take as this run's (review of #2041).
    stand_in_gates(monkeypatch, "us_local", acs)
    args = _args(tmp_path)
    for stage in ("materialize", "calibrate", "finalize"):
        _run_stage(acs, args, stage)

    def finalize(args):
        raise SystemExit("finalize: stopped")

    with pytest.raises(SystemExit, match="finalize: stopped"):
        acs._local_gate_stage("finalize")(finalize)(args)
    assert not acs._local_stage_outcomes_path(args, "finalize").exists()
    for stage in ("materialize", "calibrate"):
        assert acs._local_stage_outcomes_path(args, stage).exists(), stage
    with acs._local_stage_gate_battery(args, "package"):
        missing = acs._gate_battery().missing_outcomes
        assert missing == (
            "the finalize stage saved no gate outcomes; run --stage finalize "
            "again with this tool",
        )
    # A rerun from calibrate drops calibrate's too, and keeps materialize's.
    _run_stage(acs, args, "finalize")

    def calibrate(args):
        raise SystemExit("calibrate: stopped")

    with pytest.raises(SystemExit, match="calibrate: stopped"):
        acs._local_gate_stage("calibrate")(calibrate)(args)
    assert acs._local_stage_outcomes_path(args, "materialize").exists()
    for stage in ("calibrate", "finalize"):
        assert not acs._local_stage_outcomes_path(args, stage).exists(), stage


@pytest.mark.parametrize("location", ["legacy", "block_v1"])
def test_a_passing_build_writes_a_shippable_report(
    tmp_path, monkeypatch, acs, location
) -> None:
    stand_in_gates(monkeypatch, "us_local", acs)
    args = _args(tmp_path, location=location)
    for stage in _STAGES:
        _run_stage(acs, args, stage)
        # Only the stage that blocks or package writes the report.
        assert acs._local_gate_battery_report_path(args).exists() is (
            stage == "package"
        )
    # Package, the last stage, saves no outcomes: its report holds them.
    assert not acs._local_stage_outcomes_path(args, "package").exists()
    report = _report(acs, args)
    assert report["release_candidate"] is True
    assert report["blocked_at_phase"] is None
    assert report["shippable"] is True
    assert report["phases_evaluated"] == ["assembled", "terminal"]
    assert report["conditions"] == {
        "staging_location_rule_block_v1": location == "block_v1"
    }
    assert "waivers" not in report
    for entry_id, row in report["gates"].items():
        if entry_id == _LOCATION and location == "legacy":
            assert row["status"] == "not_applicable"
            assert row["reason"] == _ENTRIES[_LOCATION].applies_when.otherwise
        else:
            assert row["status"] == "passed", entry_id


def _fault_cases():
    return [pytest.param(entry_id, id=entry_id) for entry_id in _ENTRIES]


@pytest.mark.parametrize("entry_id", _fault_cases())
@pytest.mark.parametrize("fault", ["fails", "crashes"])
def test_an_injected_fault_is_decided_by_the_entrys_criticality(
    tmp_path, monkeypatch, acs, entry_id, fault
) -> None:
    # block_v1 staging, where every entry applies.
    stand_in_gates(monkeypatch, "us_local", acs)
    args = _args(tmp_path, location="block_v1")
    entry = _ENTRIES[entry_id]
    stage = _stage_of(entry_id)
    for earlier in _STAGES[: _STAGES.index(stage)]:
        _run_stage(acs, args, earlier)
    spec = _SPECS[entry.parameters["check"]]
    target, name = gate_namespace(acs, spec.gate)
    line = f"{entry_id}: injected failure."
    failing = GateResult(name=spec.legacy_name, passed=False, failures=(line,))

    def injected(*args, **kwargs):
        if fault == "crashes":
            raise KeyError(f"{entry_id}: injected crash")
        if spec.refusals:
            raise spec.refusals[0](line)
        return {
            "result": failing,
            "failures": [line],
            "failures_and_details": ([line], {}),
            "result_and_details": (failing, {}),
            "failure_or_none": line,
            "mapping": {"passed": False, "failures": [line]},
        }[spec.returns]

    blocks = entry.criticality == "release_blocking"
    stage_ids = _stage_entries(acs, args, stage)
    position = stage_ids.index(entry_id)
    # A stage gate stops at its site; finalize evaluates every entry first.
    reached = stage_ids[:position] if stage != "finalize" else stage_ids
    outcomes: list = []
    with acs._local_stage_gate_battery(args, stage):
        for other in stage_ids[:position]:
            _evaluate(acs, stage, other, outcomes)
        monkeypatch.setitem(target, name, injected)
        if stage == "finalize":
            verdict = _evaluate(acs, stage, entry_id, outcomes)
            assert not verdict.passed
            for other in stage_ids[position + 1 :]:
                _evaluate(acs, stage, other, outcomes)
            if blocks:
                with pytest.raises(SystemExit) as stopped:
                    acs._enforce_battery_stage(outcomes)
            else:
                acs._enforce_battery_stage(outcomes)
        elif blocks:
            with pytest.raises(SystemExit) as stopped:
                _evaluate(acs, stage, entry_id, outcomes)
        else:
            assert not _evaluate(acs, stage, entry_id, outcomes).passed
        outcome = acs._gate_battery().outcome(entry_id)
        blocked_at = acs._gate_battery().blocked_at_phase
    assert outcome.status is GateStatus.FAILED
    if fault == "fails":
        assert outcome.result.failures == (line,)
    else:
        assert "evaluation_error" in outcome.result.details
    if not blocks:
        # A diagnostic entry is recorded and never stops the stage.
        assert blocked_at is None
        assert not acs._local_gate_battery_report_path(args).exists()
        return
    message = str(stopped.value)
    assert message.startswith(f"Gate battery blocked at phase {entry.phase!r}")
    assert f"[{entry_id}]" in message
    report = _report(acs, args)
    assert report["blocked_at_phase"] == entry.phase
    assert report["shippable"] is False
    row = report["gates"][entry_id]
    assert row["status"] == "failed"
    earlier = {
        other
        for done in _STAGES[: _STAGES.index(stage)]
        for other in US_LOCAL_STAGE_ENTRIES[done]
    }
    # What the build reached passed, earlier stages' outcomes included;
    # nothing after it ran.
    for other, other_row in report["gates"].items():
        if other == entry_id:
            continue
        if other in earlier or other in reached:
            assert other_row["status"] == "passed", other
        else:
            assert other_row["status"] == "unreached", other


@pytest.mark.parametrize("allowed", [True, False])
def test_the_allow_flag_waives_an_esi_failure_the_gate_measured(
    tmp_path, monkeypatch, acs, allowed
) -> None:
    stand_in_gates(
        monkeypatch,
        "us_local",
        acs,
        failing={"esi_premiums_signal", "esi_premiums_anchor"},
    )
    args = _args(tmp_path, allow_esi_premium_gaps=allowed)
    for stage in ("materialize", "calibrate"):
        _run_stage(acs, args, stage)
    if not allowed:
        # Both are evaluated before finalize stops on them.
        with pytest.raises(SystemExit, match=r"\[us_local_esi_premiums_signal\]"):
            _run_stage(acs, args, "finalize")
        report = _report(acs, args)
        assert report["blocked_at_phase"] == "terminal"
        assert {report["gates"][entry_id]["status"] for entry_id in _ESI} == {"failed"}
        return
    for stage in ("finalize", "package"):
        _run_stage(acs, args, stage)
    report = _report(acs, args)
    assert report["waivers"] == {entry_id: [_ALLOW] for entry_id in _ESI}
    assert {report["gates"][entry_id]["status"] for entry_id in _ESI} == {"failed"}
    assert report["shippable"] is True


def test_each_stage_applies_the_waivers_its_own_flags_give(
    tmp_path, monkeypatch, acs
) -> None:
    # Finalize ran with the flag and went on past the red ESI gates; a
    # package run without it stops on the outcomes finalize saved, as its own
    # check of the gate summary does.
    stand_in_gates(monkeypatch, "us_local", acs, failing={"esi_premiums_signal"})
    allowed = _args(tmp_path, allow_esi_premium_gaps=True)
    for stage in ("materialize", "calibrate", "finalize"):
        _run_stage(acs, allowed, stage)
    with pytest.raises(SystemExit, match=r"\[us_local_esi_premiums_signal\]"):
        _run_stage(acs, _args(tmp_path), "package")
    assert _report(acs, allowed)["blocked_at_phase"] == "terminal"


def test_the_allow_flag_does_not_excuse_an_esi_gate_that_could_not_measure(
    tmp_path, monkeypatch, acs
) -> None:
    stand_in_gates(monkeypatch, "us_local", acs)

    def crashes(*args, **kwargs):
        raise KeyError("employer_sponsored_insurance_premiums")

    monkeypatch.setitem(vars(acs), "acs_local_esi_premium_signal_gate", crashes)
    args = _args(tmp_path, allow_esi_premium_gaps=True)
    for stage in ("materialize", "calibrate"):
        _run_stage(acs, args, stage)
    with pytest.raises(SystemExit, match=r"\[us_local_esi_premiums_signal\]"):
        _run_stage(acs, args, "finalize")
    row = _report(acs, args)["gates"]["us_local_esi_premiums_signal"]
    assert row["status"] == "failed"
    assert "evaluation_error" in row["details"]


def test_a_full_build_is_a_release_candidate_and_a_sample_build_is_not(
    tmp_path, acs
) -> None:
    assert acs._local_gate_release_candidate(_args(tmp_path), "materialize")
    assert not acs._local_gate_release_candidate(
        _args(tmp_path, sample_fraction=0.1), "materialize"
    )
    # Staging built with --max-households is a sample at every stage.
    capped = _args(tmp_path, max_households=1_000)
    assert not acs._local_gate_release_candidate(capped, "materialize")
    assert not acs._local_gate_release_candidate(capped, "package")
    # The stages after materialize go by what it drew, as the run identity
    # records it, whatever their own --sample-fraction says.
    args = _args(tmp_path)
    args.checkpoint_dir.mkdir(parents=True)
    identity = args.checkpoint_dir / "run_identity.json"
    identity.write_text(
        json.dumps({"sampling": {"sampled": True, "sample_fraction": 0.1}})
    )
    assert not acs._local_gate_release_candidate(args, "finalize")
    assert acs._local_gate_release_candidate(args, "materialize")
    identity.write_text(json.dumps({"sampling": {"sampled": False}}))
    args.sample_fraction = 0.1
    assert acs._local_gate_release_candidate(args, "calibrate")


@pytest.mark.parametrize("sample", [False, True])
def test_only_a_full_build_cannot_go_on_without_an_entrys_outcome(
    tmp_path, monkeypatch, acs, sample
) -> None:
    stand_in_gates(monkeypatch, "us_local", acs)
    args = _args(tmp_path, sample_fraction=0.1 if sample else 1.0)
    # Materialize never saved its outcomes, as on a checkpoint materialized
    # before the stages saved them.
    for stage in ("calibrate", "finalize"):
        _run_stage(acs, args, stage)
    if sample:
        _run_stage(acs, args, "package")
    else:
        with pytest.raises(SystemExit, match="no outcome reached the process"):
            _run_stage(acs, args, "package")
    report = _report(acs, args)
    assert report["release_candidate"] is not sample
    assert report["shippable"] is False
    row = report["gates"]["us_local_hours_materialize"]
    assert row["status"] == "evidence_absent"
    assert "the materialize stage saved no gate outcomes" in row["reason"]


def test_a_stage_that_blocks_records_the_earlier_stages_outcomes(
    tmp_path, monkeypatch, acs
) -> None:
    stand_in_gates(monkeypatch, "us_local", acs)
    args = _args(tmp_path)
    _run_stage(acs, args, "materialize")
    stand_in_gates(monkeypatch, "us_local", acs, failing={"local_hours_staging"})
    with pytest.raises(SystemExit, match=r"\[us_local_hours_calibrate\]"):
        _run_stage(acs, args, "calibrate")
    report = _report(acs, args)
    assert report["phases_evaluated"] == ["assembled"]
    assert report["blocked_at_phase"] == "assembled"
    statuses = {entry_id: row["status"] for entry_id, row in report["gates"].items()}
    for entry_id in US_LOCAL_STAGE_ENTRIES["materialize"]:
        assert statuses[entry_id] == "passed"
    assert statuses["us_local_hours_calibrate"] == "failed"
    assert statuses["us_local_self_employment_identity_calibrate"] == "unreached"
    # The stage that blocked saved nothing: it never completed.
    assert not acs._local_stage_outcomes_path(args, "calibrate").exists()


def test_a_completed_stage_without_readable_outcomes_stops_a_full_build(
    tmp_path, monkeypatch, acs
) -> None:
    stand_in_gates(monkeypatch, "us_local", acs)
    args = _args(tmp_path)
    for stage in ("materialize", "calibrate", "finalize"):
        _run_stage(acs, args, stage)
    acs._local_stage_outcomes_path(args, "calibrate").write_text("not json")
    with acs._local_stage_gate_battery(args, "package"):
        missing = acs._gate_battery().missing_outcomes
        assert len(missing) == 1
        assert missing[0].startswith("the calibrate stage's gate outcomes:")
    with pytest.raises(SystemExit, match="no outcome reached the process"):
        _run_stage(acs, args, "package")
    row = _report(acs, args)["gates"]["us_local_hours_calibrate"]
    assert row["status"] == "evidence_absent"
    assert "the calibrate stage's gate outcomes" in row["reason"]


@pytest.mark.parametrize(
    ("summary", "block_v1"),
    [
        pytest.param(
            {"orchestration": {"location_rule": "block_v1"}}, True, id="block_v1"
        ),
        pytest.param(
            {"orchestration": {"location_rule": "legacy"}}, False, id="legacy"
        ),
        pytest.param({"orchestration": {}}, False, id="no-rule-recorded"),
        pytest.param(None, False, id="no-summary"),
    ],
)
def test_the_block_location_applies_on_block_v1_staging(
    tmp_path, acs, summary, block_v1
) -> None:
    args = _args(tmp_path)
    if summary is None:
        args.staging_summary.unlink()
    else:
        args.staging_summary.write_text(json.dumps(summary))
    assert acs._local_gate_conditions(args) == {
        "staging_location_rule_block_v1": block_v1
    }


def test_the_report_lives_beside_the_checkpoint_and_a_stage_clears_an_old_one(
    tmp_path, acs
) -> None:
    args = _args(tmp_path)
    report = acs._local_gate_battery_report_path(args)
    assert report == (
        args.checkpoint_dir / "gate_battery" / "us_local.gate_battery_report.json"
    )
    assert acs._local_stage_outcomes_path(args, "finalize") == (
        args.checkpoint_dir / "gate_battery" / "finalize.outcomes.json"
    )
    report.parent.mkdir(parents=True)
    report.write_text("{}\n")
    with acs._local_stage_gate_battery(args, "calibrate"):
        assert not report.exists()


def test_a_hint_follows_the_batterys_message(tmp_path, monkeypatch, acs) -> None:
    stand_in_gates(
        monkeypatch,
        "us_local",
        acs,
        failing={"take_up_signal", "work_experience_inputs"},
    )
    args = _args(tmp_path)
    for stage in ("materialize", "calibrate"):
        _run_stage(acs, args, stage)
    with acs._local_stage_gate_battery(args, "finalize"):
        outcomes: list = []
        for entry_id in US_LOCAL_STAGE_ENTRIES["finalize"]:
            if _applies(acs, args, entry_id):
                _evaluate(acs, "finalize", entry_id, outcomes)
        with pytest.raises(SystemExit) as stopped:
            acs._enforce_battery_stage(
                outcomes, hint="finalize: see gate_summary.json."
            )
    message = str(stopped.value)
    assert "[us_local_take_up]" in message
    assert message.endswith("\nfinalize: see gate_summary.json.")
    # A site's hint follows only a block at that site.
    with acs._local_stage_gate_battery(args, "package"):
        acs._battery_gate("us_local_stored_inputs", _evidence("us_local_stored_inputs"))
        with pytest.raises(SystemExit) as stopped:
            acs._battery_gate(
                "us_local_work_experience_inputs",
                _evidence("us_local_work_experience_inputs"),
                hint="Rebuild staging.",
            )
    assert str(stopped.value).endswith("\nRebuild staging.")


def test_a_package_check_records_the_entry_its_check_returns(acs) -> None:
    verdict = GateResult(
        name="stage_health",
        passed=True,
        details={"passed": True, "engine": "policyengine-us 1.0", "rows": 3},
    )
    entry = acs._gate_entry_mapping(verdict)
    assert entry == {
        "passed": True,
        "failures": [],
        "engine": "policyengine-us 1.0",
        "rows": 3,
    }
    assert list(entry) == ["passed", "failures", "engine", "rows"]
