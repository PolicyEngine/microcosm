"""One part's check run and its ``check_results.json`` (1.1 · 7).

A tool opens one part's run, calls :func:`run_stage` with a stage's name at
each place where it has made what the stage's checks read, and the run stops
the build where an entry blocks under the run's settings. These tests drive it over a small US
check document of their own, with one stand-in check whose verdict each test
sets per entry through the evidence it passes.
"""

from __future__ import annotations

import copy
import json

import pytest

from microcosm.build import GateResult
from microcosm.build.check_run import (
    StageBlockedError,
    checks_file_record,
    open_check_run,
    recorded_part_policy,
    run_stage,
)
from microcosm.build.country_spec import GatesManifest
from microcosm.build.gate_battery import (
    EvidenceContext,
    FunctionBinding,
    GateBatteryBlockedError,
    ReducedBuild,
)
from microcosm.diagnostics.check_results import CheckResultsV1

_LADDER_REASON = "the run assigns no ladder"
_ALLOW = "--allow-ladder-failures"
_SIZE_REASON = "the count scales with the number of households drawn"

#: The document's stages, in run order. ``base.finalize`` holds no entry: the
#: stage where ``base.alpha`` and ``base.beta`` are decided in some tests.
_STAGES = (
    "base.alpha",
    "base.beta",
    "base.gamma",
    "base.delta",
    "base.sized",
    "base.finalize",
)


def _entry(entry_id: str, stage: str, **overrides) -> dict:
    return {
        "id": entry_id,
        "check": "exported_nonzero",
        "stage": stage,
        "criticality": "release_blocking",
        "parameters": {"label": entry_id},
        **overrides,
    }


def _manifest(*, report_criticality: str = "diagnostic") -> GatesManifest:
    return GatesManifest.from_mapping(
        {
            "version": 1,
            "country": "us",
            "policy": "check run test document",
            "stages": [{"name": name} for name in _STAGES],
            "checks": [
                _entry("a_first", "base.alpha"),
                _entry("a_second", "base.alpha"),
                _entry("b_only", "base.beta"),
                _entry(
                    "g_ladder",
                    "base.gamma",
                    applies_when={"condition": "ladder", "otherwise": _LADDER_REASON},
                    waivable=True,
                ),
                _entry("d_report", "base.delta", criticality=report_criticality),
                _entry(
                    "s_sized",
                    "base.sized",
                    size_dependent={
                        "classification": "size_dependent",
                        "reason": _SIZE_REASON,
                    },
                ),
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


def _open(
    tmp_path,
    *,
    name: str = "check_results.json",
    release_candidate: bool = True,
    ladder: bool = True,
    waivers=None,
    reduced_build: ReducedBuild | None = None,
    report_criticality: str = "diagnostic",
    save_path=None,
    carry_from=(),
    missing_file_advice: str | None = None,
    discard=(),
    mode: str = "enforce",
):
    return open_check_run(
        _manifest(report_criticality=report_criticality),
        "base",
        release_id="us-check-run-test",
        registry=_REGISTRY,
        results_path=tmp_path / name,
        save_path=save_path,
        carry_from=carry_from,
        missing_file_advice=missing_file_advice,
        discard=discard,
        release_candidate=release_candidate,
        reduced_build=reduced_build,
        conditions={"ladder": ladder},
        waivers=waivers,
        mode=mode,
    )


def _read(path) -> dict:
    document = json.loads(path.read_text())
    CheckResultsV1.model_validate(document)
    return document


def _part(path) -> dict:
    (part,) = _read(path)["parts"]
    return part


def _stage_statuses(part: dict) -> dict[str, str]:
    return {stage["stage"]: stage["status"] for stage in part["stages"]}


def _outcomes(part: dict) -> dict[str, dict]:
    return {
        outcome["entry"]: outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
    }


def _entry_statuses(part: dict) -> dict[str, str]:
    return {entry: row["status"] for entry, row in _outcomes(part).items()}


def _run_all(*, skip=(), **verdicts) -> None:
    for stage in _STAGES:
        if stage not in skip:
            run_stage(stage, verdicts)


# ---------------------------------------------------------------------------
# One process
# ---------------------------------------------------------------------------


def test_a_passing_run_decides_every_stage_and_writes_a_finished_file(
    tmp_path,
) -> None:
    with _open(tmp_path) as run:
        _run_all()
        document = run.finish()
    part = _part(tmp_path / "check_results.json")
    assert document == _read(tmp_path / "check_results.json")
    assert (part["part"], part["finished"], part["stopped_at"]) == ("base", True, None)
    assert [stage["stage"] for stage in part["stages"]] == list(_STAGES)
    assert set(_stage_statuses(part).values()) == {"passed"}
    assert {stage["decided_at"] for stage in part["stages"]} == {None}
    assert set(_entry_statuses(part).values()) == {"passed"}
    assert part["run"] == {
        "release_candidate": True,
        "reduced_build": None,
        "synthetic_smoke": False,
        "mode": "enforce",
        "conditions": {"ladder": True},
        "waivers": {},
        "policy_sha256": part["run"]["policy_sha256"],
    }
    assert part["checks_file"] == checks_file_record("us")


def test_the_check_file_is_described_by_its_repository_path_digest_and_version() -> (
    None
):
    record = checks_file_record("us")
    assert (
        record["path"] == "packages/microcosm-build/src/microcosm/build/us/checks.json"
    )
    assert len(record["sha256"]) == 64
    assert isinstance(record["version"], int) and record["version"] >= 1


def test_a_block_writes_the_file_and_leaves_later_stages_unreached(tmp_path) -> None:
    with _open(tmp_path) as run:
        run_stage("base.alpha", {})
        with pytest.raises(StageBlockedError) as blocked:
            run_stage("base.beta", {"b_only": False})
        assert run.finish() is None
    error = blocked.value
    assert isinstance(error, GateBatteryBlockedError)
    assert (error.phase, error.stopped_at) == ("base.beta", "base.beta")
    assert error.blocking_gate_ids == ("b_only",)
    assert error.failures == ("[b_only] b_only failed",)
    assert error.report_path == tmp_path / "check_results.json"
    assert [result.stage for result in error.results] == ["base.beta"]
    part = _part(tmp_path / "check_results.json")
    assert (part["finished"], part["stopped_at"]) == (True, "base.beta")
    assert _stage_statuses(part) == {
        "base.alpha": "passed",
        "base.beta": "failed",
        "base.gamma": "unreached",
        "base.delta": "unreached",
        "base.sized": "unreached",
        "base.finalize": "unreached",
    }
    statuses = _entry_statuses(part)
    assert statuses["b_only"] == "failed"
    assert _outcomes(part)["b_only"]["blocking"] is True
    assert statuses["g_ladder"] == statuses["d_report"] == "unreached"


def test_every_entry_of_a_stage_is_evaluated_before_one_blocks(tmp_path) -> None:
    with _open(tmp_path), pytest.raises(StageBlockedError) as blocked:
        run_stage("base.alpha", {"a_first": False, "a_second": False})
    assert blocked.value.blocking_gate_ids == ("a_first", "a_second")
    statuses = _entry_statuses(_part(tmp_path / "check_results.json"))
    assert statuses["a_first"] == statuses["a_second"] == "failed"


def test_a_check_that_crashes_fails_closed_blocks_and_names_its_error(
    tmp_path,
) -> None:
    with _open(tmp_path, mode="report") as run:
        result = run_stage("base.beta", {"b_only": "crash"})
        run.finish()
    assert result.blocking == ("b_only",)
    assert result.errors == {"b_only": ("RuntimeError", "b_only crashed")}
    assert result.verdicts["b_only"].passed is False


def test_the_stage_result_gives_each_entrys_verdict(tmp_path) -> None:
    with _open(tmp_path, ladder=False, release_candidate=False, mode="report"):
        result = run_stage("base.alpha", {"a_first": False})
        ladder = run_stage("base.gamma", {})
    assert result.stage == "base.alpha" and result.decided
    assert list(result.outcomes) == ["a_first", "a_second"]
    assert result.verdicts["a_first"].failures == ("a_first failed",)
    assert result.verdicts["a_second"].passed is True
    assert result.blocking == ("a_first",)
    # An entry nothing evaluated gets a failed verdict naming its status.
    assert ladder.verdicts["g_ladder"].failures == (
        f"not_applicable: {_LADDER_REASON}",
    )
    assert ladder.blocking == ()


def test_a_stage_no_call_made_is_evidence_absent_and_stops_a_release_candidate(
    tmp_path,
) -> None:
    with _open(tmp_path) as run:
        _run_all(skip=("base.beta",))
        with pytest.raises(StageBlockedError) as blocked:
            run.finish()
    assert blocked.value.stopped_at == "base.beta"
    part = _part(tmp_path / "check_results.json")
    assert part["stopped_at"] == "base.beta"
    row = _outcomes(part)["b_only"]
    assert (row["status"], row["blocking"]) == ("evidence_absent", True)
    assert row["reason"] == "no outcome: the build did not call stage 'base.beta'"
    # finish() closed the run, so the stage it decided names no other stage.
    assert {stage["decided_at"] for stage in part["stages"]} == {None}
    # Stages after the stop that a call decided keep their outcomes.
    assert _stage_statuses(part)["base.gamma"] == "passed"


def test_a_stage_no_call_made_does_not_stop_a_sample_build(tmp_path) -> None:
    with _open(tmp_path, release_candidate=False) as run:
        _run_all(skip=("base.beta",))
        run.finish()
    part = _part(tmp_path / "check_results.json")
    assert part["stopped_at"] is None
    assert _stage_statuses(part)["base.beta"] == "passed"
    assert _outcomes(part)["b_only"]["status"] == "evidence_absent"
    assert _outcomes(part)["b_only"]["blocking"] is False


def test_the_check_files_criticality_alone_decides_whether_a_failure_blocks(
    tmp_path,
) -> None:
    with _open(tmp_path) as run:
        _run_all(d_report=False)
        run.finish()
    assert _entry_statuses(_part(tmp_path / "check_results.json"))["d_report"] == (
        "failed"
    )
    with (
        _open(tmp_path, name="blocking.json", report_criticality="release_blocking"),
        pytest.raises(StageBlockedError, match="base.delta"),
    ):
        _run_all(d_report=False)


def test_a_dry_run_records_every_stage_and_never_stops(tmp_path) -> None:
    with _open(tmp_path, mode="report") as run:
        _run_all(a_first=False, b_only=False)
        run.finish()
    part = _part(tmp_path / "check_results.json")
    assert part["run"]["mode"] == "report"
    assert part["stopped_at"] is None
    assert _stage_statuses(part)["base.alpha"] == "failed"
    assert _stage_statuses(part)["base.beta"] == "failed"
    assert _stage_statuses(part)["base.gamma"] == "passed"


# ---------------------------------------------------------------------------
# Stages decided at a later stage
# ---------------------------------------------------------------------------


def test_a_stage_called_with_decide_at_waits_for_that_stages_call(tmp_path) -> None:
    with _open(tmp_path):
        waiting = run_stage("base.alpha", {"a_first": False}, decide_at="base.finalize")
        assert (waiting.decided, waiting.blocking) == (False, ("a_first",))
        run_stage("base.beta", {})
        with pytest.raises(StageBlockedError) as blocked:
            run_stage("base.finalize")
    error = blocked.value
    assert error.stopped_at == "base.alpha"
    assert [result.stage for result in error.results] == [
        "base.alpha",
        "base.finalize",
    ]
    part = _part(tmp_path / "check_results.json")
    stages = {stage["stage"]: stage for stage in part["stages"]}
    assert (stages["base.alpha"]["status"], stages["base.alpha"]["decided_at"]) == (
        "failed",
        "base.finalize",
    )
    # The stage without entries holds no failure, so it is not where the run stopped.
    assert stages["base.finalize"]["status"] == "passed"
    assert part["stopped_at"] == "base.alpha"


def test_a_waiting_stage_that_passes_is_decided_by_its_later_stages_call(
    tmp_path,
) -> None:
    with _open(tmp_path) as run:
        run_stage("base.alpha", {}, decide_at="base.finalize")
        for stage in _STAGES[1:-1]:
            run_stage(stage, {})
        final = run_stage("base.finalize")
        run.finish()
    assert [result.stage for result in final.also_decided] == ["base.alpha"]
    assert final.also_decided[0].decided
    stages = {
        stage["stage"]: stage
        for stage in _part(tmp_path / "check_results.json")["stages"]
    }
    assert stages["base.alpha"]["decided_at"] == "base.finalize"


def test_a_stopping_call_decides_every_other_waiting_stage(tmp_path) -> None:
    with _open(tmp_path) as run:
        run_stage("base.alpha", {"a_first": False}, decide_at="base.finalize")
        with pytest.raises(StageBlockedError) as blocked:
            run_stage("base.beta", {"b_only": False})
    assert blocked.value.stopped_at == "base.alpha"
    stages = {
        stage["stage"]: stage
        for stage in _part(tmp_path / "check_results.json")["stages"]
    }
    assert (stages["base.alpha"]["status"], stages["base.alpha"]["decided_at"]) == (
        "failed",
        "base.beta",
    )
    assert (stages["base.beta"]["status"], stages["base.beta"]["decided_at"]) == (
        "failed",
        None,
    )
    assert run.stopped_at == "base.alpha"


def test_finish_decides_a_stage_whose_later_stage_was_never_called(tmp_path) -> None:
    with _open(tmp_path, release_candidate=False) as run:
        run_stage("base.alpha", {}, decide_at="base.finalize")
        run.finish()
    stages = {
        stage["stage"]: stage
        for stage in _part(tmp_path / "check_results.json")["stages"]
    }
    assert (stages["base.alpha"]["status"], stages["base.alpha"]["decided_at"]) == (
        "passed",
        None,
    )


def test_decide_at_must_name_a_later_stage_of_the_same_part(tmp_path) -> None:
    with _open(tmp_path):
        run_stage("base.beta", {})
        for later in ("base.alpha", "base.gamma.x", "national.end", "base.beta"):
            with pytest.raises(ValueError, match="decide_at"):
                run_stage("base.gamma", {}, decide_at=later)


# ---------------------------------------------------------------------------
# Waivers, conditions and reduced builds
# ---------------------------------------------------------------------------


def test_a_waived_failure_the_check_measured_is_recorded_and_does_not_block(
    tmp_path,
) -> None:
    with _open(tmp_path, waivers={"g_ladder": [_ALLOW]}) as run:
        _run_all(g_ladder=False)
        run.finish()
    part = _part(tmp_path / "check_results.json")
    row = _outcomes(part)["g_ladder"]
    assert (row["status"], row["waived"], row["blocking"]) == ("failed", True, False)
    assert part["run"]["waivers"] == {"g_ladder": [_ALLOW]}


def test_a_waiver_does_not_excuse_a_check_that_could_not_measure(tmp_path) -> None:
    with (
        _open(tmp_path, waivers={"g_ladder": [_ALLOW]}),
        pytest.raises(StageBlockedError, match="base.gamma"),
    ):
        _run_all(g_ladder="crash")
    row = _outcomes(_part(tmp_path / "check_results.json"))["g_ladder"]
    assert (row["waived"], row["blocking"]) == (False, True)


def test_an_entry_whose_condition_is_false_needs_no_call(tmp_path) -> None:
    with _open(tmp_path, ladder=False) as run:
        _run_all(skip=("base.gamma",))
        run.finish()
    part = _part(tmp_path / "check_results.json")
    row = _outcomes(part)["g_ladder"]
    assert (row["status"], row["reason"]) == ("not_applicable", _LADDER_REASON)
    assert _stage_statuses(part)["base.gamma"] == "passed"


def test_a_reduced_build_lets_a_size_dependent_failure_through(tmp_path) -> None:
    reduction = ReducedBuild(sample_fraction=0.1)
    with _open(tmp_path, release_candidate=False, reduced_build=reduction) as run:
        _run_all(s_sized=False)
        run.finish()
    part = _part(tmp_path / "check_results.json")
    assert part["run"]["reduced_build"] == {
        "sample_fraction": 0.1,
        "household_cap": None,
    }
    row = _outcomes(part)["s_sized"]
    assert (row["status"], row["blocking"]) == ("failed", False)
    assert row["reduced_build_record"] == {
        "classification": "size_dependent",
        "reason": _SIZE_REASON,
    }


def test_a_reduced_build_stops_on_a_size_dependent_check_that_crashed(
    tmp_path,
) -> None:
    reduction = ReducedBuild(sample_fraction=0.1)
    with _open(tmp_path, release_candidate=False, reduced_build=reduction):
        with pytest.raises(StageBlockedError) as stopped:
            _run_all(s_sized="crash")
    assert stopped.value.blocking_gate_ids == ("s_sized",)
    assert _part(tmp_path / "check_results.json")["stopped_at"] == "base.sized"


def test_a_stops_message_adds_the_hint_of_the_stage_that_blocked(tmp_path) -> None:
    with _open(tmp_path), pytest.raises(StageBlockedError) as stopped:
        _run_all(s_sized=False)
    blocked = stopped.value
    assert blocked.message_at("base.sized", "See the sizes.") == (
        f"{blocked}\nSee the sizes."
    )
    assert blocked.message_at("base.sized", None) == str(blocked)
    # Another stage's place stopped for this one's failure.
    assert blocked.message_at("base.alpha", "See alpha.") == str(blocked)


def test_a_run_says_which_entrys_failure_it_lets_through(tmp_path) -> None:
    reduction = ReducedBuild(sample_fraction=0.1)
    reduced = _open(tmp_path, release_candidate=False, reduced_build=reduction)
    assert reduced.size_dependence("s_sized").to_payload() == {
        "classification": "size_dependent",
        "reason": _SIZE_REASON,
    }
    assert reduced.size_dependence("a_first") is None
    full = _open(tmp_path, name="full.json")
    assert full.size_dependence("s_sized") is None


# ---------------------------------------------------------------------------
# Refusals and the open run
# ---------------------------------------------------------------------------


def test_each_stage_runs_once_and_only_a_declared_stage_runs(tmp_path) -> None:
    with _open(tmp_path):
        run_stage("base.alpha", {})
        with pytest.raises(ValueError, match="already run"):
            run_stage("base.alpha", {})
        with pytest.raises(ValueError, match="not declared"):
            run_stage("base.omega", {})


def test_a_closed_run_runs_no_stage(tmp_path) -> None:
    with _open(tmp_path, release_candidate=False) as run:
        run.finish()
        with pytest.raises(RuntimeError, match="closed"):
            run_stage("base.alpha", {})
        with pytest.raises(RuntimeError, match="already finished"):
            run.finish()


def test_a_stage_runs_only_inside_an_open_run_of_its_part(tmp_path) -> None:
    run = _open(tmp_path)
    with pytest.raises(RuntimeError, match="no check run of part 'base' is open"):
        run_stage("base.alpha", {})
    with run:
        with pytest.raises(RuntimeError, match="already open"):
            _open(tmp_path, name="second.json").__enter__()
        assert run_stage("base.alpha", {}).decided
    with pytest.raises(RuntimeError, match="no check run"):
        run_stage("base.beta", {})


def test_opening_a_run_removes_an_earlier_runs_file(tmp_path) -> None:
    (tmp_path / "check_results.json").write_text("{}")
    _open(tmp_path)
    assert not (tmp_path / "check_results.json").exists()


def test_a_manifest_holding_another_parts_stage_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="stages of another part"):
        open_check_run(
            _manifest(),
            "local",
            release_id="us-check-run-test",
            registry=_REGISTRY,
            results_path=tmp_path / "check_results.json",
            release_candidate=False,
            conditions={"ladder": True},
        )


def test_evidence_may_be_a_context_with_artifacts_added(tmp_path) -> None:
    with _open(tmp_path, mode="report"):
        result = run_stage("base.alpha", EvidenceContext(frame={"a_first": False}))
    assert result.blocking == ("a_first",)


def test_absent_evidence_lines_name_the_earlier_entries_that_would_block(
    tmp_path,
) -> None:
    with _open(tmp_path, ladder=False) as run:
        run_stage("base.alpha", {})
        assert run.absent_evidence_lines("base.delta") == [
            "[b_only] no outcome: the build reached stage 'base.delta' without "
            "running stage 'base.beta'"
        ]
    with _open(tmp_path, name="sample.json", release_candidate=False) as run:
        assert run.absent_evidence_lines("base.finalize") == []


# ---------------------------------------------------------------------------
# Steps as separate processes
# ---------------------------------------------------------------------------


def _first_step(tmp_path, **settings) -> None:
    with _open(
        tmp_path,
        name="first.json",
        save_path=tmp_path / "check_results" / "first.json",
        **settings,
    ) as run:
        run_stage("base.alpha", {})
        run_stage("base.beta", {})
        run.save()


def test_a_later_process_carries_each_earlier_steps_stages(tmp_path) -> None:
    _first_step(tmp_path)
    saved = _part(tmp_path / "check_results" / "first.json")
    assert saved["finished"] is False
    assert [stage["stage"] for stage in saved["stages"]] == ["base.alpha", "base.beta"]
    with _open(
        tmp_path, carry_from=[("first", tmp_path / "check_results" / "first.json")]
    ) as run:
        for stage in _STAGES[2:]:
            run_stage(stage, {})
        run.finish()
        assert run.missing == ()
    part = _part(tmp_path / "check_results.json")
    assert part["finished"] is True
    assert set(_stage_statuses(part).values()) == {"passed"}
    assert _outcomes(part)["a_first"] == {
        **_outcomes(saved)["a_first"],
    }


def test_a_carried_stage_runs_no_second_time(tmp_path) -> None:
    _first_step(tmp_path)
    with (
        _open(
            tmp_path, carry_from=[("first", tmp_path / "check_results" / "first.json")]
        ),
        pytest.raises(ValueError, match="already run"),
    ):
        run_stage("base.alpha", {})


def test_a_carried_stage_keeps_its_outcome_when_a_later_process_stops_earlier(
    tmp_path,
) -> None:
    with _open(
        tmp_path,
        name="first.json",
        save_path=tmp_path / "check_results" / "first.json",
    ) as run:
        run_stage("base.gamma", {})
        run.save()
    with (
        _open(
            tmp_path, carry_from=[("first", tmp_path / "check_results" / "first.json")]
        ),
        pytest.raises(StageBlockedError),
    ):
        run_stage("base.alpha", {"a_first": False})
    statuses = _stage_statuses(_part(tmp_path / "check_results.json"))
    assert statuses["base.gamma"] == "passed"
    assert statuses["base.beta"] == "unreached"


def test_a_carried_stage_is_decided_again_under_the_later_processs_waivers(
    tmp_path,
) -> None:
    with _open(
        tmp_path,
        name="first.json",
        save_path=tmp_path / "check_results" / "first.json",
        waivers={"g_ladder": [_ALLOW]},
    ) as run:
        run_stage("base.gamma", {"g_ladder": False})
        run.save()
    with _open(
        tmp_path, carry_from=[("first", tmp_path / "check_results" / "first.json")]
    ) as run:
        assert run.missing == ()
        run_stage("base.alpha", {})
        run_stage("base.beta", {})
        with pytest.raises(StageBlockedError) as blocked:
            run.finish()
    assert blocked.value.stopped_at == "base.gamma"
    row = _outcomes(_part(tmp_path / "check_results.json"))["g_ladder"]
    assert (row["waived"], row["blocking"]) == (False, True)


def test_the_note_of_a_missing_step_file_says_what_the_tool_advises(tmp_path) -> None:
    unreadable = tmp_path / "check_results" / "second.json"
    unreadable.parent.mkdir()
    unreadable.write_text("{")
    with _open(
        tmp_path,
        carry_from=[
            ("first", tmp_path / "check_results" / "first.json"),
            ("second", unreadable),
        ],
        missing_file_advice="run that step again",
    ) as run:
        missing, refused = run.missing
    assert missing == "the first step saved no check results: run that step again"
    assert refused.startswith("the second step's check results: cannot read ")
    assert "run that step again" not in refused


def test_a_missing_step_file_is_noted_and_its_stages_are_absent(tmp_path) -> None:
    missing = tmp_path / "check_results" / "first.json"
    with _open(tmp_path, carry_from=[("first", missing)]) as run:
        assert run.missing == ("the first step saved no check results",)
        for stage in _STAGES[2:]:
            run_stage(stage, {})
        with pytest.raises(StageBlockedError) as blocked:
            run.finish()
    assert blocked.value.stopped_at == "base.alpha"
    part = _part(tmp_path / "check_results.json")
    row = _outcomes(part)["a_first"]
    assert row["status"] == "evidence_absent"
    assert "the first step saved no check results" in row["reason"]
    # The stop is at the first stage in file order that blocks; base.beta, also
    # without an outcome, comes after it, so it is not reached (question 5, A).
    assert _stage_statuses(part)["base.beta"] == "unreached"
    assert _stage_statuses(part)["base.gamma"] == "passed"


def test_a_stop_after_a_missing_step_file_leaves_the_later_stages_unreached(
    tmp_path,
) -> None:
    missing = tmp_path / "check_results" / "first.json"
    with (
        _open(tmp_path, release_candidate=False, carry_from=[("first", missing)]),
        pytest.raises(StageBlockedError) as blocked,
    ):
        run_stage("base.gamma", {"g_ladder": False})
    assert blocked.value.stopped_at == "base.gamma"
    part = _part(tmp_path / "check_results.json")
    assert _stage_statuses(part) == {
        "base.alpha": "passed",
        "base.beta": "passed",
        "base.gamma": "failed",
        "base.delta": "unreached",
        "base.sized": "unreached",
        "base.finalize": "unreached",
    }
    assert _entry_statuses(part)["a_first"] == "evidence_absent"
    stages = {stage["stage"]: stage for stage in part["stages"]}
    assert stages["base.alpha"]["decided_at"] == "base.gamma"


def test_an_unreadable_step_file_is_noted(tmp_path) -> None:
    source = tmp_path / "check_results" / "first.json"
    source.parent.mkdir()
    source.write_text("not json")
    with _open(
        tmp_path, release_candidate=False, carry_from=[("first", source)]
    ) as run:
        (note,) = run.missing
    assert note.startswith("the first step's check results: cannot read")


def _name_an_unknown_stage(part) -> None:
    part["stages"][0]["stage"] = "base.other"


def _hold_a_stage_twice(part) -> None:
    again = {**copy.deepcopy(part["stages"][0]), "position": len(part["stages"])}
    part["stages"].append(again)


def _leave_an_entry_out(part) -> None:
    part["stages"][0]["outcomes"].pop()


def _swap_two_entries(part) -> None:
    part["stages"][0]["outcomes"].reverse()


def _name_another_part(part) -> None:
    part["part"] = "national"


def _say_it_finished(part) -> None:
    part["finished"] = True


def _name_another_check_file(part) -> None:
    checks_file = part["checks_file"]
    checks_file["path"] = checks_file["path"].replace("/us/", "/uk/")


def _rename_a_check_in_the_second_stage(part) -> None:
    part["stages"][1]["outcomes"][0]["check"] = "another_check"


@pytest.mark.parametrize(
    "alter",
    [
        _name_an_unknown_stage,
        _hold_a_stage_twice,
        _leave_an_entry_out,
        _swap_two_entries,
        _name_another_part,
        _say_it_finished,
        _name_another_check_file,
        _rename_a_check_in_the_second_stage,
    ],
)
def test_an_altered_step_file_adds_nothing_to_the_run(tmp_path, alter) -> None:
    _first_step(tmp_path)
    source = tmp_path / "check_results" / "first.json"
    document = json.loads(source.read_text())
    alter(document["parts"][0])
    source.write_text(json.dumps(document))
    with _open(tmp_path, carry_from=[("first", source)]) as run:
        (note,) = run.missing
        assert note.startswith("the first step's check results: ")
        for entry in _manifest().gates:
            assert run.outcome(entry.id) is None
        # The stages the file held can run here, as if it had held none.
        for stage in _STAGES:
            run_stage(stage, {})
        run.finish()
    statuses = _stage_statuses(_part(tmp_path / "check_results.json"))
    assert set(statuses.values()) == {"passed"}


def test_a_step_file_whose_outcome_does_not_rebuild_exactly_is_noted(
    tmp_path,
) -> None:
    _first_step(tmp_path)
    source = tmp_path / "check_results" / "first.json"
    document = json.loads(source.read_text())
    document["parts"][0]["stages"][0]["outcomes"][0]["check"] = "another_check"
    source.write_text(json.dumps(document))
    with _open(tmp_path, carry_from=[("first", source)]) as run:
        (note,) = run.missing
    assert "does not rebuild exactly" in note


@pytest.mark.parametrize(
    ("settings", "key"),
    [
        ({"release_candidate": False}, "release_candidate"),
        ({"ladder": False}, "conditions"),
        ({"report_criticality": "release_blocking"}, "policy_sha256"),
    ],
    ids=["release_candidate", "conditions", "policy"],
)
def test_a_step_file_saved_under_other_settings_is_noted(
    tmp_path, settings, key
) -> None:
    _first_step(tmp_path, **settings)
    with _open(
        tmp_path, carry_from=[("first", tmp_path / "check_results" / "first.json")]
    ) as run:
        (note,) = run.missing
    assert note.endswith(f"was saved with another run {key}.")


def test_a_step_file_saved_under_another_reduction_is_noted(tmp_path) -> None:
    _first_step(
        tmp_path,
        release_candidate=False,
        reduced_build=ReducedBuild(household_cap=100),
    )
    with _open(
        tmp_path,
        release_candidate=False,
        reduced_build=ReducedBuild(household_cap=200),
        carry_from=[("first", tmp_path / "check_results" / "first.json")],
    ) as run:
        (note,) = run.missing
    assert note.endswith("was saved with another run reduced_build.")


def test_a_waiting_stage_saved_by_one_step_is_decided_by_a_later_one(
    tmp_path,
) -> None:
    with _open(
        tmp_path,
        name="first.json",
        save_path=tmp_path / "check_results" / "first.json",
    ) as run:
        run_stage("base.alpha", {"a_first": False}, decide_at="base.finalize")
        run.save()
    saved = _part(tmp_path / "check_results" / "first.json")
    assert saved["stages"][0]["status"] == "pending"
    with _open(
        tmp_path, carry_from=[("first", tmp_path / "check_results" / "first.json")]
    ):
        for stage in _STAGES[1:-1]:
            run_stage(stage, {})
        with pytest.raises(StageBlockedError) as blocked:
            run_stage("base.finalize")
    assert blocked.value.stopped_at == "base.alpha"
    stages = {
        stage["stage"]: stage
        for stage in _part(tmp_path / "check_results.json")["stages"]
    }
    assert stages["base.alpha"]["decided_at"] == "base.finalize"


def test_a_step_that_recorded_no_stage_saves_a_file_without_stages(tmp_path) -> None:
    # A step with nothing to check, or whose checks don't apply on the run,
    # still says it ran, so a later step does not take it for a step whose
    # results are missing.
    target = tmp_path / "check_results" / "empty.json"
    with _open(tmp_path, save_path=target) as run:
        document = run.save()
    saved = _part(target)
    assert document == _read(target)
    assert (saved["finished"], saved["stages"]) == (False, [])
    with _open(tmp_path, carry_from=[("empty", target)]) as run:
        assert run.missing == ()


def test_opening_a_step_removes_its_own_and_the_later_steps_saved_files(
    tmp_path,
) -> None:
    # A step that runs again and stops leaves neither its own earlier file nor
    # a later step's for the process after it to carry as this run's.
    directory = tmp_path / "check_results"
    directory.mkdir()
    for step in ("first", "second", "third"):
        (directory / f"{step}.json").write_text("{}")
    open_check_run(
        _manifest(),
        "base",
        release_id="us-check-run-test",
        registry=_REGISTRY,
        results_path=tmp_path / "check_results.json",
        save_path=directory / "second.json",
        discard=[directory / "third.json", directory / "never_saved.json"],
        release_candidate=False,
        conditions={"ladder": True},
    )
    assert sorted(path.name for path in directory.iterdir()) == ["first.json"]


# ---------------------------------------------------------------------------
# The run's mode: enforce, report or skip (2.1 · 4)
# ---------------------------------------------------------------------------

_SKIPPED_LINE = "skipped: the run's build checks are skipped (--checks skip)"


def test_a_skipped_run_finishes_with_no_stages(tmp_path) -> None:
    """A skipped run evaluates nothing and records nothing, still refuses a
    stage its part doesn't declare, and finishes a release candidate's part
    with no stages even though no stage ran."""

    with _open(tmp_path, mode="skip") as run:
        assert run.mode == "skip"
        result = run_stage("base.alpha", {"a_first": "crash"})
        waiting = run_stage("base.beta", {"b_only": False}, decide_at="base.finalize")
        with pytest.raises(ValueError, match="not declared"):
            run_stage("base.omega", {})
        with pytest.raises(ValueError, match="decide_at"):
            run_stage("base.gamma", {}, decide_at="base.alpha")
        assert run.absent_evidence_lines("base.finalize") == []
        assert run.outcome("a_first") is None
        document = run.finish()
    assert (result.stage, result.decided, result.blocking) == ("base.alpha", True, ())
    assert (dict(result.outcomes), dict(result.errors)) == ({}, {})
    assert list(result.verdicts) == ["a_first", "a_second"]
    for verdict in result.verdicts.values():
        assert verdict.name == "exported_nonzero"
        assert verdict.passed is False
        assert verdict.failures == (_SKIPPED_LINE,)
        assert verdict.details == {"gate_battery_status": "skipped"}
    assert (waiting.decided, waiting.blocking, list(waiting.verdicts)) == (
        True,
        (),
        ["b_only"],
    )
    part = _part(tmp_path / "check_results.json")
    assert document == _read(tmp_path / "check_results.json")
    assert (part["finished"], part["stopped_at"], part["stages"]) == (True, None, [])
    assert part["run"]["mode"] == "skip"
    assert part["run"]["release_candidate"] is True


def test_a_skipped_run_saves_and_carries_nothing(tmp_path) -> None:
    """A skipped step reads no earlier step's file and saves none of its own,
    so the next step notes it as a step that saved nothing; it still removes
    its own and the later steps' files from an earlier run."""

    _first_step(tmp_path)
    first = tmp_path / "check_results" / "first.json"
    second = tmp_path / "check_results" / "second.json"
    third = tmp_path / "check_results" / "third.json"
    second.write_text("{}")
    third.write_text("{}")
    with _open(
        tmp_path,
        name="second_results.json",
        mode="skip",
        save_path=second,
        carry_from=[("first", first)],
        discard=[third],
    ) as run:
        assert run.missing == ()
        assert run.outcome("a_first") is None
        run_stage("base.gamma", {"g_ladder": False})
        assert run.save() is None
    assert first.is_file()
    assert not second.exists()
    assert not third.exists()
    with _open(tmp_path, carry_from=[("first", first), ("second", second)]) as run:
        assert run.missing == ("the second step saved no check results",)


def test_a_report_step_read_into_an_enforcing_run_blocks_at_finish(tmp_path) -> None:
    """A step saved by a run that records without stopping is read into a
    later run that stops: its failed stage blocks when that run finishes. The
    two runs' modes are not compared, so the UK graph nodes' saved stages
    (2.1 · 1, 2.1 · 2) still reach the run that finishes the part."""

    first = tmp_path / "check_results" / "first.json"
    with _open(tmp_path, name="first.json", save_path=first, mode="report") as run:
        run_stage("base.alpha", {"a_first": False})
        run_stage("base.beta", {})
        run.save()
    assert _part(first)["run"]["mode"] == "report"
    with _open(tmp_path, carry_from=[("first", first)], mode="enforce") as run:
        assert run.missing == ()
        for stage in _STAGES[2:]:
            run_stage(stage, {})
        with pytest.raises(StageBlockedError) as blocked:
            run.finish()
    assert blocked.value.stopped_at == "base.alpha"
    part = _part(tmp_path / "check_results.json")
    assert (part["run"]["mode"], part["stopped_at"]) == ("enforce", "base.alpha")
    assert _outcomes(part)["a_first"]["blocking"] is True


def test_blocking_results_give_the_decided_stages_that_block_carried_ones_too(
    tmp_path,
) -> None:
    """A later step finds the failures an earlier ``report`` step went on
    past, and its own decided ones, in file order; a waiting stage is not
    decided yet, and a skipped run records nothing."""

    first = tmp_path / "check_results" / "first.json"
    with _open(tmp_path, name="first.json", save_path=first, mode="report") as run:
        run_stage("base.alpha", {"a_first": False})
        run_stage("base.beta", {})
        run.save()
    with _open(tmp_path, carry_from=[("first", first)], mode="report") as run:
        assert not run.closed
        run_stage("base.gamma", {"g_ladder": False}, decide_at="base.finalize")
        run_stage("base.sized", {"s_sized": False})
        results = run.blocking_results()
        assert [result.stage for result in results] == ["base.alpha", "base.sized"]
        assert [result.blocking for result in results] == [("a_first",), ("s_sized",)]
        assert results[0].verdicts["a_first"].failures == ("a_first failed",)
        run_stage("base.finalize", {})
        assert [result.stage for result in run.blocking_results()] == [
            "base.alpha",
            "base.gamma",
            "base.sized",
        ]
        run.finish()
        assert run.closed
    with _open(tmp_path, mode="skip") as run:
        run_stage("base.alpha", {"a_first": False})
        assert run.blocking_results() == ()


def test_a_report_run_names_the_block_it_did_not_raise(tmp_path) -> None:
    """A finished run that records without stopping gives the stop an
    enforcing run would have raised, naming its first failed stage in file
    order and every failed stage's lines, and writes nothing more."""

    with _open(tmp_path, mode="report") as run:
        _run_all(b_only=False, d_report=False, s_sized=False)
        with pytest.raises(RuntimeError, match="not closed"):
            run.report_block()
        run.finish()
        written = (tmp_path / "check_results.json").read_bytes()
        block = run.report_block()
    assert (tmp_path / "check_results.json").read_bytes() == written
    assert isinstance(block, StageBlockedError)
    assert block.stopped_at == "base.beta"
    assert block.blocking_gate_ids == ("b_only", "s_sized")
    assert block.failures == ("[b_only] b_only failed", "[s_sized] s_sized failed")
    assert block.report_path == tmp_path / "check_results.json"
    assert [result.stage for result in block.results] == ["base.beta", "base.sized"]
    part = _part(tmp_path / "check_results.json")
    assert (part["run"]["mode"], part["stopped_at"]) == ("report", None)
    with _open(tmp_path, name="passing.json", mode="report") as run:
        _run_all(d_report=False)
        run.finish()
        assert run.report_block() is None


def test_a_run_refuses_an_unknown_mode(tmp_path) -> None:
    with pytest.raises(ValueError, match="mode"):
        _open(tmp_path, mode="lenient")


# ---------------------------------------------------------------------------
# What every file a run writes holds, beyond what its schema refuses
# ---------------------------------------------------------------------------


def _passing(tmp_path) -> None:
    with _open(tmp_path) as run:
        _run_all()
        run.finish()


def _stopping(tmp_path) -> None:
    with _open(tmp_path), pytest.raises(StageBlockedError):
        _run_all(b_only=False)


def _waiting_stages_stop(tmp_path) -> None:
    with _open(tmp_path), pytest.raises(StageBlockedError):
        run_stage("base.alpha", {}, decide_at="base.finalize")
        run_stage("base.beta", {"b_only": False}, decide_at="base.finalize")
        run_stage("base.finalize")


def _missing_step_stops(tmp_path) -> None:
    with _open(tmp_path, carry_from=[("first", tmp_path / "absent.json")]) as run:
        _run_all(skip=("base.alpha", "base.beta"))
        with pytest.raises(StageBlockedError):
            run.finish()


def _waived(tmp_path) -> None:
    with _open(tmp_path, waivers={"g_ladder": (_ALLOW,)}) as run:
        _run_all(g_ladder=False)
        run.finish()


def _dry_run(tmp_path) -> None:
    with _open(tmp_path, mode="report") as run:
        _run_all(b_only=False, skip=("base.sized",))
        run.finish()


@pytest.mark.parametrize(
    "build",
    [
        _passing,
        _stopping,
        _waiting_stages_stop,
        _missing_step_stops,
        _waived,
        _dry_run,
    ],
    ids=lambda build: build.__name__.lstrip("_"),
)
def test_a_finished_file_states_its_stop_and_every_block(tmp_path, build) -> None:
    """``CheckResultsV1`` accepts some files no run should write. On each kind
    of run: an enforcing run with a failed stage names its stop, which is the
    first failed stage in file order; ``stopped_at`` and ``decided_at`` name
    stages of the part; a release candidate's failed release-blocking outcome
    blocks unless a waiver excuses it; and no outcome of an unreached stage
    blocks, or claims its evidence was absent."""

    build(tmp_path)
    part = _part(tmp_path / "check_results.json")
    assert part["finished"] is True
    names = [stage["stage"] for stage in part["stages"]]
    assert names == list(_STAGES)
    failed = [stage["stage"] for stage in part["stages"] if stage["status"] == "failed"]
    if part["run"]["mode"] == "enforce":
        assert part["stopped_at"] == (failed[0] if failed else None)
    else:
        assert part["stopped_at"] is None
    for stage in part["stages"]:
        assert stage["decided_at"] in (None, *names)
        blocking = [row["entry"] for row in stage["outcomes"] if row["blocking"]]
        if stage["status"] == "unreached":
            assert part["stopped_at"] is not None
            assert blocking == []
            assert "evidence_absent" not in {row["status"] for row in stage["outcomes"]}
            continue
        assert (stage["status"] == "failed") is bool(blocking)
        for row in stage["outcomes"]:
            if (
                row["criticality"] == "release_blocking"
                and row["status"] in ("failed", "evidence_absent")
                and not row["waived"]
            ):
                assert row["blocking"] is True, row["entry"]


def _one_part_file(tmp_path, part="national", **changes):
    """A UK part file of one finished part, with ``changes`` to the part."""

    from test_support.microcosm_build.uk_local_candidate import part_file_document

    document = part_file_document(part, policy_sha256="a" * 64)
    document["parts"][0].update(changes)
    part_path = tmp_path / f"{part}.check_results.json"
    part_path.write_text(json.dumps(document))
    return part_path, document


def test_recorded_part_policy_reads_a_part_file_s_one_finished_part(tmp_path):
    """Tracker task 2.1 · 6: the build-manifest writers copy each part's
    name and policy digest from its own file."""

    part_path, _ = _one_part_file(tmp_path)

    assert recorded_part_policy(part_path) == ("national", "a" * 64)
    assert recorded_part_policy(part_path, part="national") == ("national", "a" * 64)


@pytest.mark.parametrize(
    ("changes", "expected_part", "message"),
    [
        pytest.param({"finished": False}, None, "is not finished", id="unfinished"),
        pytest.param({}, "national_release", "not 'national_release'", id="another"),
        pytest.param({"run": {}}, None, "is not a check results file", id="invalid"),
    ],
)
def test_recorded_part_policy_refuses_anything_but_the_finished_part(
    tmp_path, changes, expected_part, message
):
    part_path, _ = _one_part_file(tmp_path, **changes)

    with pytest.raises(ValueError, match=message):
        recorded_part_policy(part_path, part=expected_part)


def test_recorded_part_policy_refuses_a_file_of_several_parts(tmp_path):
    part_path, document = _one_part_file(tmp_path)
    document["parts"].append({**document["parts"][0], "part": "spine"})
    part_path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="holds 2 parts"):
        recorded_part_policy(part_path)


def test_recorded_part_policy_refuses_a_missing_file(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        recorded_part_policy(tmp_path / "national.check_results.json")
