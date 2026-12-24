"""The ACS local release tool: its checks run one stage at a time
(microcosm#2172).

``tools/build_us_acs_local_release.py`` runs the ``local`` part of
``us/checks.json`` through ``check_run``: each place calls ``run_stage`` with
its stage's name and evidence, and the run stops a step only where an entry
blocks under the run's release-candidate status, condition and mode. A
full build is a release candidate and a sample build is not; the block
location applies on block_v1 staging; and ``--checks`` sets the mode each
step's checks run in: ``report`` records a failed stage and goes on. Each
step, whether it runs as its own
process or not, opens a check run of its own, carries the stages the earlier
steps saved in ``<checkpoint dir>/check_results/<step>.json`` and saves its
own when it completes. Finalize's stages wait for ``local.finalize``, whose
call decides them together; package finishes the part and writes
``<checkpoint dir>/check_results.json`` before the release. These tests drive
those places with stand-in check functions; the steps themselves are not run.
"""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from microcosm.build.check_run import current_check_run
from microcosm.build.gate_battery import EvidenceContext, GateStatus, ReducedBuild
from microcosm.build.gates import GateResult
from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.us_local_check_places import (
    US_LOCAL_FINALIZE_STAGE,
    US_LOCAL_STEP_ENTRIES,
    run_place,
    run_step,
    stage_evidence,
    step_stages,
    us_local_entries,
    us_local_part_stages,
)
from test_support.microcosm_build.us_tool_checks import (
    gate_namespace,
    load_us_gate_tool,
    part_check_specs,
    stage_places_in_call_order,
    stand_in_gates,
)

_ENTRIES = us_local_entries()
_PART_STAGES = us_local_part_stages()
_SPECS = part_check_specs("local")
_STEPS = ("materialize", "calibrate", "finalize", "package")
_ESI = ("us_local_esi_premiums_signal", "us_local_esi_premiums_anchor")
_LOCATION = "us_local_block_location"


@pytest.fixture
def acs():
    return load_us_gate_tool("local")


def _args(
    tmp_path,
    *,
    location: str = "legacy",
    sample_fraction: float = 1.0,
    max_households: int | None = None,
    checks: str = "enforce",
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
        checks=checks,
    )


def _part(path) -> dict:
    document = json.loads(path.read_text())
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    return part


def _results(acs, args) -> dict:
    return _part(acs._local_check_results_path(args))


def _outcomes(part: dict) -> dict[str, dict]:
    return {
        outcome["entry"]: outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
    }


def _stage_statuses(part: dict) -> dict[str, str]:
    return {stage["stage"]: stage["status"] for stage in part["stages"]}


def _stages(acs, args, step: str) -> tuple[str, ...]:
    return step_stages(step, acs._local_gate_conditions(args))


def _step_of(entry_id: str) -> str:
    (step,) = [step for step, ids in US_LOCAL_STEP_ENTRIES.items() if entry_id in ids]
    return step


def test_the_places_cover_the_parts_stages_in_file_order() -> None:
    placed = [entry_id for ids in US_LOCAL_STEP_ENTRIES.values() for entry_id in ids]
    assert sorted(placed) == sorted(_ENTRIES)
    assert len(placed) == len(set(placed))
    assert tuple(US_LOCAL_STEP_ENTRIES) == _STEPS
    in_order: list[str] = []
    for step in _STEPS:
        in_order += step_stages(step, {"staging_location_rule_block_v1": True})
        if step == "finalize":
            in_order.append(US_LOCAL_FINALIZE_STAGE)
    assert tuple(in_order) == _PART_STAGES
    assert len(_PART_STAGES) == 29


def test_the_tool_reaches_the_stages_in_file_order() -> None:
    # Read from the tool's source, not from the table of places above.
    places = stage_places_in_call_order(
        "local", "do_materialize", "do_calibrate", "do_finalize", "do_package"
    )
    assert tuple(dict.fromkeys(place.stage for place in places)) == _PART_STAGES
    assert {place.stage for place in places if place.waits} == set(
        step_stages("finalize", {"staging_location_rule_block_v1": True})
    )


def test_every_stage_has_one_entry_but_finalizes_and_the_packaged_frames() -> None:
    by_stage = {
        stage: [
            entry_id for entry_id, entry in _ENTRIES.items() if entry.phase == stage
        ]
        for stage in _PART_STAGES
    }
    assert by_stage.pop(US_LOCAL_FINALIZE_STAGE) == []
    assert by_stage.pop("local.package_frame") == [
        "us_local_hours_package",
        "us_local_self_employment_identity_package",
    ]
    for stage, entry_ids in by_stage.items():
        (entry_id,) = entry_ids
        assert stage == "local." + entry_id.removeprefix("us_local_")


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


def test_the_finalize_summary_names_each_entry_the_check_run_decides(acs) -> None:
    # The district ESS entry is diagnostic, and the tool's own code decides
    # its blocking under --district-ess-gate-blocking.
    assert set(acs._FINALIZE_GATE_ENTRIES.values()) == set(
        US_LOCAL_STEP_ENTRIES["finalize"]
    ) - {"us_local_district_ess_collapse"}
    assert set(acs.ESI_PREMIUM_GATE_NAMES) <= set(acs._FINALIZE_GATE_ENTRIES)


def test_a_place_outside_an_open_check_run_raises(acs) -> None:
    with pytest.raises(RuntimeError, match="no check run of part 'local' is open"):
        acs._local_check("local.take_up", EvidenceContext(frame=object()))


@pytest.mark.parametrize(
    ("function", "step"),
    [
        ("do_materialize", "materialize"),
        ("do_calibrate", "calibrate"),
        ("do_finalize", "finalize"),
        ("do_package", "package"),
    ],
)
def test_each_step_runs_in_its_own_check_run(acs, function, step) -> None:
    decorated = getattr(acs, function)
    assert decorated.__wrapped__.__name__ == function
    assert inspect.getclosurevars(decorated).nonlocals["step"] == step
    # qa runs no check and opens no check run.
    assert not hasattr(acs.do_qa, "__wrapped__")


def test_a_step_saves_its_stages_only_when_it_returns(
    tmp_path, monkeypatch, acs
) -> None:
    stand_in_gates(monkeypatch, "local", acs)
    args = _args(tmp_path)

    def materialize(args):
        for stage in _stages(acs, args, "materialize"):
            acs._local_check(stage, stage_evidence(stage))

    acs._local_gate_stage("materialize")(materialize)(args)
    saved = _part(acs._local_step_check_results_path(args, "materialize"))
    assert saved["finished"] is False
    assert [stage["stage"] for stage in saved["stages"]] == list(
        _stages(acs, args, "materialize")
    )
    # A step that raises saves none, and no check run stays open.

    def calibrate(args):
        acs._local_check(
            "local.hours_calibrate", stage_evidence("local.hours_calibrate")
        )
        raise SystemExit("calibrate: refused")

    with pytest.raises(SystemExit, match="calibrate: refused"):
        acs._local_gate_stage("calibrate")(calibrate)(args)
    assert not acs._local_step_check_results_path(args, "calibrate").exists()
    with pytest.raises(RuntimeError, match="no check run of part 'local' is open"):
        current_check_run("local")


def test_a_rerun_step_that_stops_leaves_no_earlier_runs_stages(
    tmp_path, monkeypatch, acs
) -> None:
    # A step first removes what an earlier run saved for it and every later
    # step: run 2's finalize, stopped, leaves none of run 1's for package to
    # take as this run's (review of #2041).
    stand_in_gates(monkeypatch, "local", acs)
    args = _args(tmp_path)
    for step in ("materialize", "calibrate", "finalize"):
        run_step(acs, args, step)

    def finalize(args):
        raise SystemExit("finalize: stopped")

    with pytest.raises(SystemExit, match="finalize: stopped"):
        acs._local_gate_stage("finalize")(finalize)(args)
    assert not acs._local_step_check_results_path(args, "finalize").exists()
    for step in ("materialize", "calibrate"):
        assert acs._local_step_check_results_path(args, step).exists(), step
    with acs._open_local_check_run(args, "package") as check_run:
        assert check_run.missing == (
            "the finalize step saved no check results: run that step again",
        )
    # A rerun from calibrate drops calibrate's too, and keeps materialize's.
    run_step(acs, args, "finalize")

    def calibrate(args):
        raise SystemExit("calibrate: stopped")

    with pytest.raises(SystemExit, match="calibrate: stopped"):
        acs._local_gate_stage("calibrate")(calibrate)(args)
    assert acs._local_step_check_results_path(args, "materialize").exists()
    for step in ("calibrate", "finalize"):
        assert not acs._local_step_check_results_path(args, step).exists(), step


def test_a_rerun_finalize_is_the_one_package_finishes_on(
    tmp_path, monkeypatch, acs
) -> None:
    # Run 1's finalize, under --checks report, recorded the ESI failure and
    # went on; run 2's finalize measured no failure. Package records run 2's
    # stages.
    stand_in_gates(monkeypatch, "local", acs, failing={"us_local_esi_premiums_signal"})
    reporting = _args(tmp_path, checks="report")
    for step in ("materialize", "calibrate", "finalize"):
        run_step(acs, reporting, step)
    stand_in_gates(monkeypatch, "local", acs)
    args = _args(tmp_path)
    for step in ("finalize", "package"):
        run_step(acs, args, step)
    part = _results(acs, args)
    assert part["stopped_at"] is None
    assert _outcomes(part)["us_local_esi_premiums_signal"]["status"] == "passed"


@pytest.mark.parametrize("location", ["legacy", "block_v1"])
def test_a_passing_build_writes_finished_check_results(
    tmp_path, monkeypatch, acs, location
) -> None:
    stand_in_gates(monkeypatch, "local", acs)
    args = _args(tmp_path, location=location)
    for step in _STEPS:
        run_step(acs, args, step)
        # Only the step that stops, or package, writes the finished file.
        assert acs._local_check_results_path(args).exists() is (step == "package")
    # Package, the last step, saves no stages: the finished file holds them.
    assert not acs._local_step_check_results_path(args, "package").exists()
    part = _results(acs, args)
    assert (part["part"], part["finished"], part["stopped_at"]) == ("local", True, None)
    assert [stage["stage"] for stage in part["stages"]] == list(_PART_STAGES)
    assert part["run"]["release_candidate"] is True
    assert part["run"]["reduced_build"] is None
    assert part["run"]["mode"] == "enforce"
    assert part["run"]["conditions"] == {
        "staging_location_rule_block_v1": location == "block_v1"
    }
    assert part["run"]["waivers"] == {}
    assert set(_stage_statuses(part).values()) == {"passed"}
    for stage in part["stages"]:
        finalizes = stage["stage"] in _stages(acs, args, "finalize")
        assert stage["decided_at"] == (US_LOCAL_FINALIZE_STAGE if finalizes else None)
    for entry_id, row in _outcomes(part).items():
        assert row["blocking"] is False, entry_id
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
    stand_in_gates(monkeypatch, "local", acs)
    args = _args(tmp_path, location="block_v1")
    entry = _ENTRIES[entry_id]
    step = _step_of(entry_id)
    for earlier in _STEPS[: _STEPS.index(step)]:
        run_step(acs, args, earlier)
    spec = _SPECS[entry.gate]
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
    stages = _stages(acs, args, step)
    position = stages.index(entry.phase)
    # A stage stops the step at its place; finalize runs every one of its
    # stages before local.finalize decides them.
    reached = stages[:position] if step != "finalize" else stages
    stopped = None
    with acs._open_local_check_run(args, step) as check_run:
        results: list = []
        for stage in stages[:position]:
            run_place(acs, step, stage, results)
        monkeypatch.setitem(target, name, injected)
        try:
            result = run_place(acs, step, entry.phase, results)
            assert not result.verdicts[entry_id].passed
            if step == "finalize":
                for stage in stages[position + 1 :]:
                    run_place(acs, step, stage, results)
                acs._decide_finalize_stages(hint="finalize: see gate_summary.json.")
        except SystemExit as stop:
            stopped = stop
        outcome = check_run.outcome(entry_id)
        stopped_at = check_run.stopped_at
    assert outcome.status is GateStatus.FAILED
    if fault == "fails":
        assert outcome.result.failures == (line,)
    else:
        assert "evaluation_error" in outcome.result.details
    if not blocks:
        # A diagnostic entry is recorded and never stops the step.
        assert stopped is None
        assert stopped_at is None
        assert not acs._local_check_results_path(args).exists()
        return
    message = str(stopped)
    assert message.startswith(f"Checks stopped the build at stage {entry.phase!r}")
    assert f"[{entry_id}]" in message
    part = _results(acs, args)
    assert part["finished"] is True
    assert part["stopped_at"] == stopped_at == entry.phase
    row = _outcomes(part)[entry_id]
    assert (row["status"], row["blocking"]) == ("failed", True)
    earlier_stages = {
        stage
        for done in _STEPS[: _STEPS.index(step)]
        for stage in (
            *_stages(acs, args, done),
            *((US_LOCAL_FINALIZE_STAGE,) if done == "finalize" else ()),
        )
    }
    # What the run reached passed, the earlier steps' stages included; nothing
    # after it ran.
    for stage, stage_status in _stage_statuses(part).items():
        if stage == entry.phase:
            assert stage_status == "failed"
        elif stage in earlier_stages or stage in reached:
            assert stage_status == "passed", stage
        elif stage == US_LOCAL_FINALIZE_STAGE and step == "finalize":
            assert stage_status == "passed"
        else:
            assert stage_status == "unreached", stage


@pytest.mark.parametrize("mode", ["enforce", "report"])
def test_checks_report_records_an_esi_failure_and_goes_on(
    tmp_path, monkeypatch, acs, mode
) -> None:
    stand_in_gates(
        monkeypatch,
        "local",
        acs,
        failing={"us_local_esi_premiums_signal", "us_local_esi_premiums_anchor"},
    )
    args = _args(tmp_path, checks=mode)
    for step in ("materialize", "calibrate"):
        run_step(acs, args, step)
    if mode == "enforce":
        # Both are evaluated before finalize stops on them.
        with pytest.raises(SystemExit, match=r"\[us_local_esi_premiums_signal\]"):
            run_step(acs, args, "finalize")
        part = _results(acs, args)
        assert part["stopped_at"] == "local.esi_premiums_signal"
        rows = _outcomes(part)
        assert {rows[entry_id]["status"] for entry_id in _ESI} == {"failed"}
        assert all(rows[entry_id]["blocking"] for entry_id in _ESI)
        return
    for step in ("finalize", "package"):
        run_step(acs, args, step)
    part = _results(acs, args)
    assert (part["finished"], part["stopped_at"]) == (True, None)
    assert part["run"]["mode"] == "report"
    assert part["run"]["waivers"] == {}
    for entry_id in _ESI:
        row = _outcomes(part)[entry_id]
        # Recorded as failed, and as blocking an enforcing run.
        assert (row["status"], row["blocking"], row["waived"]) == (
            "failed",
            True,
            False,
        )


def test_each_step_runs_its_checks_in_its_own_mode(tmp_path, monkeypatch, acs) -> None:
    # Finalize ran under --checks report and went on past the failed ESI
    # check; a package run that enforces stops on the stages finalize saved,
    # as its own check of gate_summary.json does.
    stand_in_gates(monkeypatch, "local", acs, failing={"us_local_esi_premiums_signal"})
    reporting = _args(tmp_path, checks="report")
    for step in ("materialize", "calibrate", "finalize"):
        run_step(acs, reporting, step)
    with pytest.raises(SystemExit, match=r"\[us_local_esi_premiums_signal\]"):
        run_step(acs, _args(tmp_path), "package")
    part = _results(acs, reporting)
    assert part["stopped_at"] == "local.esi_premiums_signal"
    assert part["run"]["mode"] == "enforce"


def test_a_step_under_checks_report_prints_the_stages_that_failed(
    tmp_path, monkeypatch, acs, capsys
) -> None:
    stand_in_gates(monkeypatch, "local", acs, failing={"us_local_esi_premiums_signal"})
    args = _args(tmp_path, checks="report")
    for step in ("materialize", "calibrate"):
        run_step(acs, args, step)
    capsys.readouterr()

    def finalize(args):
        results: list = []
        for stage in _stages(acs, args, "finalize"):
            run_place(acs, "finalize", stage, results)
        acs._decide_finalize_stages(hint="finalize: see gate_summary.json.")

    acs._local_gate_stage("finalize")(finalize)(args)
    printed = capsys.readouterr().out
    assert (
        "--checks report: the finalize step's checks failed at stage(s) "
        "local.esi_premiums_signal; the step goes on:"
    ) in printed
    assert "  - [us_local_esi_premiums_signal] " in printed
    run_step(acs, args, "package")
    printed = capsys.readouterr().out
    assert (
        "--checks report: the local part's checks failed at stage(s) "
        "local.esi_premiums_signal; package goes on"
    ) in printed


def test_a_full_build_is_a_release_candidate_and_a_sample_build_is_not(
    tmp_path, acs
) -> None:
    assert acs._local_gate_release_candidate(_args(tmp_path), "materialize")
    assert not acs._local_gate_release_candidate(
        _args(tmp_path, sample_fraction=0.1), "materialize"
    )
    # Staging built with --max-households is a sample at every step.
    capped = _args(tmp_path, max_households=1_000)
    assert not acs._local_gate_release_candidate(capped, "materialize")
    assert not acs._local_gate_release_candidate(capped, "package")
    # A recorded cap below 1 is no reduction a run can state, but the build is
    # no release candidate either: package refuses it by its cap.
    for cap in (0, -1):
        unusable = _args(tmp_path, max_households=cap)
        assert not acs._local_gate_release_candidate(unusable, "package")
        assert acs._local_gate_reduced_build(unusable, "package") is None
        sampled = _args(tmp_path, max_households=cap, sample_fraction=0.1)
        assert acs._local_gate_reduced_build(sampled, "materialize") == ReducedBuild(
            sample_fraction=0.1
        )
    # The steps after materialize go by what it drew, as the run identity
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
    stand_in_gates(monkeypatch, "local", acs)
    args = _args(tmp_path, sample_fraction=0.1 if sample else 1.0)
    # Materialize never saved its stages, as on a checkpoint materialized
    # before the steps saved them.
    for step in ("calibrate", "finalize"):
        run_step(acs, args, step)
    if sample:
        run_step(acs, args, "package")
    else:
        with pytest.raises(SystemExit, match="no outcome reached the process"):
            run_step(acs, args, "package")
    part = _results(acs, args)
    assert part["run"]["release_candidate"] is not sample
    assert part["stopped_at"] == (None if sample else "local.hours_materialize")
    row = _outcomes(part)["us_local_hours_materialize"]
    assert (row["status"], row["blocking"]) == ("evidence_absent", not sample)
    assert (
        "the materialize step saved no check results: run that step again"
        in row["reason"]
    )


def test_a_step_that_stops_records_the_earlier_steps_stages(
    tmp_path, monkeypatch, acs
) -> None:
    stand_in_gates(monkeypatch, "local", acs)
    args = _args(tmp_path)
    run_step(acs, args, "materialize")
    stand_in_gates(monkeypatch, "local", acs, failing={"us_local_hours_staging"})
    with pytest.raises(SystemExit, match=r"\[us_local_hours_calibrate\]"):
        run_step(acs, args, "calibrate")
    part = _results(acs, args)
    assert part["stopped_at"] == "local.hours_calibrate"
    statuses = _stage_statuses(part)
    for stage in _stages(acs, args, "materialize"):
        assert statuses[stage] == "passed"
    assert statuses["local.hours_calibrate"] == "failed"
    assert statuses["local.self_employment_identity_calibrate"] == "unreached"
    # The step that stopped saved nothing: it never completed.
    assert not acs._local_step_check_results_path(args, "calibrate").exists()


def test_a_completed_step_without_readable_stages_stops_a_full_build(
    tmp_path, monkeypatch, acs
) -> None:
    stand_in_gates(monkeypatch, "local", acs)
    args = _args(tmp_path)
    for step in ("materialize", "calibrate", "finalize"):
        run_step(acs, args, step)
    acs._local_step_check_results_path(args, "calibrate").write_text("not json")
    with acs._open_local_check_run(args, "package") as check_run:
        (missing,) = check_run.missing
        assert missing.startswith("the calibrate step's check results:")
    with pytest.raises(SystemExit, match="no outcome reached the process"):
        run_step(acs, args, "package")
    part = _results(acs, args)
    assert part["stopped_at"] == "local.hours_calibrate"
    row = _outcomes(part)["us_local_hours_calibrate"]
    assert row["status"] == "evidence_absent"
    assert "the calibrate step's check results" in row["reason"]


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


def test_the_results_live_beside_the_checkpoint_and_a_step_clears_old_ones(
    tmp_path, acs
) -> None:
    args = _args(tmp_path)
    results = acs._local_check_results_path(args)
    assert results == args.checkpoint_dir / "check_results.json"
    saved = {
        step: acs._local_step_check_results_path(args, step) for step in _STEPS[:-1]
    }
    assert saved["finalize"] == (
        args.checkpoint_dir / "check_results" / "finalize.json"
    )
    for path in (results, *saved.values()):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    with acs._open_local_check_run(args, "calibrate"):
        assert not results.exists()
        assert saved["materialize"].exists()
        assert not saved["calibrate"].exists()
        assert not saved["finalize"].exists()


def test_a_hint_follows_the_stops_message(tmp_path, monkeypatch, acs) -> None:
    stand_in_gates(
        monkeypatch,
        "local",
        acs,
        failing={"us_local_take_up_signal", "us_work_experience_inputs"},
    )
    args = _args(tmp_path)
    for step in ("materialize", "calibrate"):
        run_step(acs, args, step)
    with pytest.raises(SystemExit) as stopped:
        run_step(acs, args, "finalize")
    message = str(stopped.value)
    assert "[us_local_take_up]" in message
    assert message.endswith("\nfinalize: see gate_summary.json.")
    # A place's hint follows only a stop at that place.
    with acs._open_local_check_run(args, "package"):
        acs._local_check("local.stored_inputs", stage_evidence("local.stored_inputs"))
        with pytest.raises(SystemExit) as stopped:
            acs._local_check(
                "local.work_experience_inputs",
                stage_evidence("local.work_experience_inputs"),
                hint="Rebuild staging.",
            )
    assert str(stopped.value).endswith("\nRebuild staging.")


def test_a_package_check_records_the_entry_its_check_returns(acs) -> None:
    verdict = GateResult(
        name="us_local_stored_inputs",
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
