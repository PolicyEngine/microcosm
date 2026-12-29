"""Route A's base builder: its checks run one stage at a time (microcosm#2172).

``tools/build_us_puf_support_base.py`` runs the ``base`` part of
``us/checks.json`` through ``check_run``: each place calls ``run_stage`` with
its stage's name and evidence, and the run stops the build only where an entry
blocks under the run's release-candidate status, conditions and waivers. A
full build is a release candidate and a sample build is not; the geography
ladder and the block draw apply on the runs that assign them;
``--allow-geography-ladder-gate-failures`` waives exactly the two location
entries; and ``--checks`` sets the mode the run's checks run in, which every
step's process takes from its parent. The single-process build opens one check run around its pipeline and
writes ``<out>/check_results.json``; a checkpointed build opens one in each
step's process, which saves its stages to
``<checkpoint dir>/check_results/<step>.json`` for the steps after it. These
tests drive those places with stand-in check functions; the steps themselves
are not run.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from microcosm.build import FitWeightRecord, GateResult
from microcosm.build.check_run import current_check_run
from microcosm.build.gate_battery import EvidenceContext, ReducedBuild
from microcosm.build.gates import UNWEIGHTED_KIND
from microcosm.diagnostics.check_results import CheckResultsV1
from test_support.microcosm_build.us_base_check_places import (
    US_BASE_LOCATION_EVIDENCE,
    run_step_stages,
    stage_evidence,
    step_stages,
    us_base_entries,
    us_base_part_stages,
)
from test_support.microcosm_build.us_tool_checks import (
    gate_namespace,
    load_us_gate_tool,
    part_check_specs,
    stage_places_in_call_order,
    stand_in_gates,
)

_ALLOW = "--allow-geography-ladder-gate-failures"
_LADDER = "us_base_geography_ladder"
_LOCATION = "us_base_block_location"
_AUDIT = "us_base_weights_audit"
_ENTRIES = us_base_entries()
_STAGES = us_base_part_stages()
#: The spec of each check the part names, but the fit weight audit.
_SPECS = part_check_specs("base")


@pytest.fixture
def base():
    return load_us_gate_tool("base")


def _args(tmp_path, *, location: str = "legacy_ladder", **overrides):
    values = {
        "target_year": 2024,
        "out": tmp_path / "out",
        "checkpoint_dir": tmp_path / "checkpoints",
        "stage": "all",
        "asec_max_households": None,
        "allow_geography_ladder_gate_failures": False,
        "block_ladder_artifact": (
            None if location == "without_ladder" else tmp_path / "ladder.parquet"
        ),
        "location_rule": "block_v1" if location == "block_v1" else "legacy",
        "equivalence_boundary_dir": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _read(path) -> dict:
    document = json.loads(path.read_text())
    CheckResultsV1.model_validate(document)
    return document


def _part(base, args) -> dict:
    (part,) = _read(base._check_results_path(args))["parts"]
    return part


def _outcomes(part: dict) -> dict[str, dict]:
    return {
        outcome["entry"]: outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
    }


def _stage_statuses(part: dict) -> dict[str, str]:
    return {stage["stage"]: stage["status"] for stage in part["stages"]}


def _run_stages(base, args, *, before: str | None = None, skip=()) -> list[str]:
    """Run, as the build reaches them, the stages the build runs on this run:
    every one, or those before ``before``."""

    reached: list[str] = []
    for step in base._pipeline_steps_for(args):
        for stage in step_stages(base, args, step):
            if stage == before:
                return reached
            if stage in skip:
                continue
            base._base_stage(stage, stage_evidence(stage))
            reached.append(stage)
    return reached


def test_the_tool_keeps_every_gate_its_bindings_call(base) -> None:
    tool = vars(base)
    references = {spec.gate for spec in _SPECS.values()}
    names = {
        reference.removeprefix("tool:")
        for reference in references
        if reference.startswith("tool:")
    }
    assert all(name in tool for name in names)
    assert len(base._BATTERY_GATE_FUNCTIONS) == len(names)
    assert {id(tool[name]) for name in names} == {
        id(gate) for gate in base._BATTERY_GATE_FUNCTIONS
    }
    # The one check that calls a function on its own module, not a tool
    # global: the block draw's.
    assert references - {f"tool:{name}" for name in names} == {
        "microcosm.build.us_runtime.block_location:us_block_location_gate"
    }


def test_the_build_reaches_the_stages_in_file_order(base) -> None:
    # A stage listed before the one that stops the run, and not run yet, is
    # recorded as absent evidence, so the file's order must be the build's.
    in_one_process = stage_places_in_call_order("base", "_run_all_steps")
    assert tuple(dict.fromkeys(place.stage for place in in_one_process)) == _STAGES
    # One step per process: the same order, except that the source has the
    # block draw's branch before the steps it runs after.
    by_step = [
        place.stage for place in stage_places_in_call_order("base", "_run_outer_step")
    ]
    assert by_step.count("base.location") == 2
    by_step.remove("base.location")
    assert tuple(by_step) == _STAGES
    for pipeline, location_step in (
        (base.OUTER_STAGE_PIPELINE, "block_ladder_assignment"),
        (base.BLOCK_V1_OUTER_STAGE_PIPELINE, base.HOUSEHOLD_LOCATION_STAGE_NAME),
    ):
        last_steps = pipeline.names[pipeline.index("education_inputs_post_clone") + 1 :]
        assert last_steps[-2:] == (location_step, "final_export")


def test_every_stage_has_one_entry_but_the_location_stage() -> None:
    by_stage = {
        stage: [
            entry_id for entry_id, entry in _ENTRIES.items() if entry.phase == stage
        ]
        for stage in _STAGES
    }
    assert set(by_stage.pop("base.location")) == {_LOCATION, _LADDER}
    for stage, entry_ids in by_stage.items():
        (entry_id,) = entry_ids
        assert stage == "base." + entry_id.removeprefix("us_base_")
    assert len(_STAGES) == 38


def test_a_place_outside_an_open_check_run_raises(base) -> None:
    with pytest.raises(RuntimeError, match="no check run of part 'base' is open"):
        base._base_check("base.pregnancy", object())


@pytest.mark.parametrize("location", ["without_ladder", "legacy_ladder", "block_v1"])
def test_a_passing_build_writes_finished_check_results(
    tmp_path, monkeypatch, base, location
) -> None:
    stand_in_gates(monkeypatch, "base", base)
    args = _args(tmp_path, location=location)
    with base._base_check_run(args):
        _run_stages(base, args)
        base._finish_check_run()
    part = _part(base, args)
    assert (part["part"], part["finished"], part["stopped_at"]) == ("base", True, None)
    assert [stage["stage"] for stage in part["stages"]] == list(_STAGES)
    assert part["run"]["release_candidate"] is True
    assert part["run"]["reduced_build"] is None
    assert part["run"]["conditions"] == {
        "block_ladder_artifact": location != "without_ladder",
        "location_rule_block_v1": location == "block_v1",
    }
    assert part["run"]["waivers"] == {}
    applies = {
        "without_ladder": set(),
        "legacy_ladder": {_LADDER},
        "block_v1": {_LADDER, _LOCATION},
    }[location]
    for entry_id, row in _outcomes(part).items():
        assert row["blocking"] is False, entry_id
        if entry_id in {_LADDER, _LOCATION} - applies:
            assert row["status"] == "not_applicable"
            assert row["reason"] == _ENTRIES[entry_id].applies_when.otherwise
        else:
            assert row["status"] == "passed", entry_id
    assert set(_stage_statuses(part).values()) == {"passed"}


def _fault_cases():
    return [
        pytest.param(entry_id, id=entry_id)
        for entry_id, entry in _ENTRIES.items()
        if entry.gate in _SPECS
    ]


@pytest.mark.parametrize("entry_id", _fault_cases())
@pytest.mark.parametrize("fault", ["fails", "crashes"])
def test_an_injected_fault_stops_the_build_at_its_stage(
    tmp_path, monkeypatch, base, entry_id, fault
) -> None:
    # A block_v1 run, where every entry applies.
    stand_in_gates(monkeypatch, "base", base)
    args = _args(tmp_path, location="block_v1")
    entry = _ENTRIES[entry_id]
    spec = _SPECS[entry.gate]
    target, name = gate_namespace(base, spec.gate)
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

    with base._base_check_run(args):
        reached = _run_stages(base, args, before=entry.phase)
        monkeypatch.setitem(target, name, injected)
        with pytest.raises(SystemExit) as stopped:
            base._base_stage(entry.phase, stage_evidence(entry.phase))
    message = str(stopped.value)
    assert message.startswith(f"Checks stopped the build at stage {entry.phase!r}")
    assert f"[{entry_id}]" in message
    part = _part(base, args)
    assert part["stopped_at"] == entry.phase
    row = _outcomes(part)[entry_id]
    assert (row["status"], row["blocking"]) == ("failed", True)
    if fault == "fails":
        assert row["failures"] == [line]
    else:
        assert "evaluation_error" in row["details"]
    # The stages the build reached before passed; nothing after it ran.
    statuses = _stage_statuses(part)
    for stage in _STAGES:
        if stage in reached:
            assert statuses[stage] == "passed", stage
        elif stage != entry.phase:
            assert statuses[stage] == "unreached", stage


def test_an_unweighted_fit_stops_the_build_at_the_weights_audit(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "base", base)
    args = _args(tmp_path)
    records = [FitWeightRecord("us_puf_tax_detail_support", UNWEIGHTED_KIND)]
    with base._base_check_run(args):
        _run_stages(base, args, before="base.weights_audit")
        with pytest.raises(SystemExit, match=r"\[us_base_weights_audit\]"):
            base._base_check(
                "base.weights_audit",
                EvidenceContext(artifacts={"fit_weight_records": records}),
            )
    part = _part(base, args)
    assert part["stopped_at"] == "base.weights_audit"
    assert _outcomes(part)[_AUDIT]["status"] == "failed"


@pytest.mark.parametrize("allowed", [True, False])
def test_the_allow_flag_waives_a_location_failure_the_gate_measured(
    tmp_path, monkeypatch, base, allowed
) -> None:
    stand_in_gates(
        monkeypatch,
        "base",
        base,
        failing={"us_geography_ladder", "us_block_location"},
    )
    args = _args(
        tmp_path,
        location="block_v1",
        allow_geography_ladder_gate_failures=allowed,
    )
    with base._base_check_run(args):
        _run_stages(base, args, skip=("base.location",))
        if not allowed:
            # Both are evaluated before either stops the build.
            with pytest.raises(SystemExit, match=r"\[us_base_block_location\]"):
                base._base_stage("base.location", US_BASE_LOCATION_EVIDENCE)
            part = _part(base, args)
            assert _outcomes(part)[_LADDER]["status"] == "failed"
            assert part["stopped_at"] == "base.location"
            return
        result = base._base_stage("base.location", US_BASE_LOCATION_EVIDENCE)
        assert not result.verdicts[_LOCATION].passed
        assert not result.verdicts[_LADDER].passed
        base._finish_check_run()
    part = _part(base, args)
    assert part["run"]["waivers"] == {_LADDER: [_ALLOW], _LOCATION: [_ALLOW]}
    for entry_id in (_LADDER, _LOCATION):
        row = _outcomes(part)[entry_id]
        assert (row["status"], row["blocking"], row["waived"]) == (
            "failed",
            False,
            True,
        )
    assert part["stopped_at"] is None


def test_the_allow_flag_does_not_excuse_a_location_gate_that_could_not_measure(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "base", base)

    def crashes(*args, **kwargs):
        raise KeyError("household_weights")

    monkeypatch.setitem(vars(base), "us_geography_ladder_gate", crashes)
    args = _args(
        tmp_path, location="block_v1", allow_geography_ladder_gate_failures=True
    )
    with base._base_check_run(args):
        _run_stages(base, args, skip=("base.location",))
        with pytest.raises(SystemExit, match=r"\[us_base_geography_ladder\]"):
            base._base_stage("base.location", US_BASE_LOCATION_EVIDENCE)


@pytest.mark.parametrize("sample", [False, True])
def test_only_a_full_build_cannot_go_on_without_an_entrys_outcome(
    tmp_path, monkeypatch, base, sample
) -> None:
    stand_in_gates(monkeypatch, "base", base)
    args = _args(tmp_path, asec_max_households=1_000 if sample else None)
    with base._base_check_run(args):
        _run_stages(base, args, skip=("base.pregnancy",))
        if sample:
            base._finish_check_run()
        else:
            with pytest.raises(SystemExit, match=r"\[us_base_pregnancy\] no outcome"):
                base._finish_check_run()
    part = _part(base, args)
    assert part["run"]["release_candidate"] is not sample
    row = _outcomes(part)["us_base_pregnancy"]
    assert (row["status"], row["blocking"]) == ("evidence_absent", not sample)
    assert part["stopped_at"] == (None if sample else "base.pregnancy")


def test_a_sample_build_still_stops_on_a_failed_gate(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "base", base, failing={"us_pregnancy_signal"})
    args = _args(tmp_path, asec_max_households=1_000)
    with base._base_check_run(args):
        _run_stages(base, args, before="base.pregnancy")
        with pytest.raises(SystemExit, match=r"\[us_base_pregnancy\]"):
            base._base_check("base.pregnancy", object())


def test_a_sample_build_from_raw_sources_is_a_reduced_build(
    tmp_path, monkeypatch, base
) -> None:
    sample = _args(tmp_path / "sample", asec_max_households=1_000)
    assert base._gate_reduced_build(sample) == ReducedBuild(household_cap=1_000)
    assert base._gate_reduced_build(_args(tmp_path)) is None
    # A base read whole from --base-h5 ignores the cap, so it is not reduced.
    from_base = _args(
        tmp_path / "from_base",
        asec_max_households=1_000,
        base_h5=tmp_path / "base.h5",
    )
    assert base._gate_reduced_build(from_base) is None
    stand_in_gates(monkeypatch, "base", base)
    for args in (sample, from_base):
        with base._base_check_run(args):
            _run_stages(base, args)
            base._finish_check_run()
    sample_run = _part(base, sample)["run"]
    assert sample_run["reduced_build"] == {
        "sample_fraction": None,
        "household_cap": 1_000,
    }
    assert sample_run["release_candidate"] is False
    assert _part(base, from_base)["run"]["reduced_build"] is None


def _base_command(tmp_path, *households: str) -> list[str]:
    puf = tmp_path / "puf.h5"
    puf.write_bytes(b"puf")
    return [
        "--base-h5",
        str(tmp_path / "base.h5"),
        "--puf-h5",
        str(puf),
        "--out",
        str(tmp_path / "out"),
        "--without-block-ladder",
        *households,
    ]


@pytest.mark.parametrize("households", ["0", "-5"])
def test_a_household_cap_below_one_is_refused(tmp_path, base, households) -> None:
    with pytest.raises(SystemExit) as refused:
        base._parse_args(_base_command(tmp_path, "--asec-max-households", households))
    assert refused.value.code == 2
    assert (
        base._parse_args(
            _base_command(tmp_path, "--asec-max-households", "1")
        ).asec_max_households
        == 1
    )


def _sample_run(root, base) -> tuple[dict, str | None]:
    """A sample base run's part results, and the message it stopped with
    (None when it ran to the end), with the run's directory written ``<run>``."""

    args = _args(root, location="block_v1", asec_max_households=1_000)
    stop = None
    with base._base_check_run(args):
        try:
            _run_stages(base, args)
            base._finish_check_run()
        except SystemExit as stopped:
            stop = str(stopped).replace(str(root), "<run>")
    return _part(base, args), stop


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param((), id="every_check_passes"),
        pytest.param(("us_pregnancy_signal",), id="a_check_fails"),
    ],
)
def test_the_reduction_changes_no_outcome_of_the_base_checks(
    tmp_path, monkeypatch, base, failing
) -> None:
    # No entry of the base part declares size_dependent, so a sample base's
    # checks decide what they decided before the reduction existed.
    assert all(entry.size_dependent is None for entry in _ENTRIES.values())
    stand_in_gates(monkeypatch, "base", base, failing=failing)
    reduced, reduced_stop = _sample_run(tmp_path / "reduced", base)
    monkeypatch.setattr(base, "_gate_reduced_build", lambda args: None)
    not_reduced, not_reduced_stop = _sample_run(tmp_path / "not_reduced", base)
    assert reduced["run"]["reduced_build"] == {
        "sample_fraction": None,
        "household_cap": 1_000,
    }
    assert not_reduced["run"]["reduced_build"] is None
    assert reduced["stages"] == not_reduced["stages"]
    assert reduced["stopped_at"] == not_reduced["stopped_at"]
    assert reduced_stop == not_reduced_stop
    assert (reduced_stop is None) is (not failing)


def test_the_housing_draw_needs_the_acs_donor_whatever_the_base_holds(
    monkeypatch, base
) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(base, "load_acs_2022_rent_donor", lambda path: f"donor {path}")
    monkeypatch.setattr(
        base,
        "with_us_housing_inputs",
        lambda frame, *, seed, time_period, acs_rent_donor: (
            calls.append((frame, seed, time_period, acs_rent_donor)) or "drawn"
        ),
    )
    args = SimpleNamespace(acs_h5=None, seed=7, target_year=2024)
    with pytest.raises(ValueError, match="need --acs-h5"):
        base._with_drawn_housing_inputs(args, "a base that already passes")
    assert calls == []
    args.acs_h5 = "acs.h5"
    drawn = base._with_drawn_housing_inputs(args, "a base that already passes")
    assert drawn == ("drawn", "donor acs.h5")
    assert calls == [("a base that already passes", 7, 2024, "donor acs.h5")]


def test_the_single_process_build_opens_a_check_run_around_its_pipeline(
    tmp_path, monkeypatch, base
) -> None:
    # The tests run with the US shadow switch off (tests/conftest.py); the
    # base builder reads no switch, so its checks decide regardless.
    stand_in_gates(monkeypatch, "base", base)
    args = _args(tmp_path, checkpoint_dir=None)
    monkeypatch.setattr(base, "_verify_asec_source_digests", lambda args: None)
    monkeypatch.setattr(base, "_verify_puf_donor_aging_feed", lambda args: None)

    def run_all_steps(args, *, boundary_observer):
        _run_stages(base, args)
        base._finish_check_run()

    monkeypatch.setattr(base, "_run_all_steps", run_all_steps)
    base._dispatch(args, None)
    part = _part(base, args)
    assert (part["finished"], part["stopped_at"]) == (True, None)
    with pytest.raises(RuntimeError, match="no check run of part 'base' is open"):
        current_check_run("base")


@pytest.mark.parametrize("staged", [False, True])
def test_a_run_removes_earlier_check_results_before_its_checks_run(
    tmp_path, base, staged
) -> None:
    args = _args(tmp_path, stage="qrf_finalization" if staged else "all")
    stale = base._check_results_path(args)
    stale.parent.mkdir(parents=True)
    stale.write_text("{}\n")
    opened = base._step_check_run(args, ()) if staged else base._base_check_run(args)
    with opened:
        assert not stale.exists()


# ---------------------------------------------------------------------------
# A checkpointed build: each step's process carries its stages forward
# ---------------------------------------------------------------------------


def _run_steps(base, root, steps, *, completed=(), **settings) -> list[str]:
    """Run each step's stages in its own check run, as the step's process
    does, saving them before the step completes."""

    completed = list(completed)
    for step in steps:
        args = _args(root, stage=step, **settings)
        with base._step_check_run(args, tuple(completed)) as check_run:
            run_step_stages(base, args, step)
            check_run.save()
        completed.append(step)
    return completed


def _steps_before_final_export(base, args) -> list[str]:
    steps = list(base._pipeline_steps_for(args))
    return steps[: steps.index("final_export")]


def test_each_step_carries_its_stages_to_the_steps_after_it(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "base", base)
    steps = _steps_before_final_export(base, _args(tmp_path))
    completed = _run_steps(base, tmp_path, steps)
    for step in steps:
        args = _args(tmp_path, stage=step)
        saved = base._step_check_results_path(args, step)
        ran = step_stages(base, args, step)
        # A step that runs no stage saves a file without stages, so a missing
        # file always means a step that recorded nothing.
        (part,) = _read(saved)["parts"]
        assert part["finished"] is False
        assert [stage["stage"] for stage in part["stages"]] == list(ran), step
    # Only the step that stops the build or finishes the part writes the
    # part's check results.
    assert not base._check_results_path(_args(tmp_path)).exists()
    final = _args(tmp_path, stage="final_export")
    with base._step_check_run(final, tuple(completed)):
        base._finish_check_run()
    part = _part(base, final)
    assert (part["finished"], part["stopped_at"]) == (True, None)
    assert set(_stage_statuses(part).values()) == {"passed"}
    assert not base._step_check_results_path(final, "final_export").exists()


def test_a_step_that_stops_records_the_earlier_steps_stages(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "base", base)
    steps = _steps_before_final_export(base, _args(tmp_path))
    earlier = steps[: steps.index("prior_year_income_post_clone")]
    completed = _run_steps(base, tmp_path, earlier)
    stand_in_gates(monkeypatch, "base", base, failing={"us_qbi_inputs_signal"})
    stopping = _args(tmp_path, stage="prior_year_income_post_clone")
    with pytest.raises(SystemExit, match=r"\[us_base_qbi_inputs\]"):
        with base._step_check_run(stopping, tuple(completed)):
            run_step_stages(base, stopping, "prior_year_income_post_clone")
    part = _part(base, stopping)
    assert part["stopped_at"] == "base.qbi_inputs"
    statuses = _stage_statuses(part)
    carried = [
        stage
        for step in earlier
        for stage in step_stages(base, _args(tmp_path, stage=step), step)
    ]
    assert "base.weights_audit" in carried
    for stage in carried:
        assert statuses[stage] == "passed", stage
    assert statuses["base.prior_year_income"] == "passed"
    assert statuses["base.farm_business_income"] == "unreached"
    # The step that stopped saved nothing: it never completed.
    assert not base._step_check_results_path(
        stopping, "prior_year_income_post_clone"
    ).exists()


def test_a_sample_step_saves_its_reduction_for_the_steps_after_it(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "base", base)
    _run_steps(base, tmp_path, ["pre_clone_enrichment"], asec_max_households=1_000)
    first = _args(tmp_path, stage="pre_clone_enrichment")
    (part,) = _read(base._step_check_results_path(first, "pre_clone_enrichment"))[
        "parts"
    ]
    assert part["run"]["release_candidate"] is False
    assert part["run"]["reduced_build"] == {
        "sample_fraction": None,
        "household_cap": 1_000,
    }
    later = _args(tmp_path, stage="qrf_finalization", asec_max_households=1_000)
    with base._step_check_run(later, ("pre_clone_enrichment",)) as check_run:
        assert check_run.missing == ()
    full = _args(tmp_path, stage="qrf_finalization")
    with base._step_check_run(full, ("pre_clone_enrichment",)) as check_run:
        (note,) = check_run.missing
        assert note.startswith("the pre_clone_enrichment step's check results: ")
        assert note.endswith(" was saved with another run release_candidate.")


def test_a_completed_step_without_readable_check_results_stops_a_full_build(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "base", base)
    final = _args(tmp_path, stage="final_export")
    unreadable = base._step_check_results_path(final, "source_construction")
    unreadable.parent.mkdir(parents=True)
    unreadable.write_text("not json")
    with base._step_check_run(
        final, ("source_construction", "pre_clone_enrichment")
    ) as check_run:
        missing = check_run.missing
        assert missing[0].startswith("the source_construction step's check results:")
        assert missing[1] == (
            "the pre_clone_enrichment step saved no check results: start the "
            "build again in a new checkpoint directory, because a completed step "
            "does not run again"
        )
        with pytest.raises(SystemExit, match="no outcome reached the process"):
            base._finish_check_run()
    part = _part(base, final)
    assert part["stopped_at"] == "base.relationship_inputs"
    row = _outcomes(part)["us_base_relationship_inputs"]
    assert row["status"] == "evidence_absent"
    assert "the pre_clone_enrichment step saved no check results" in row["reason"]
    # Question 5's answer A: the stages after the stop are not reached.
    assert _outcomes(part)["us_base_pregnancy"]["status"] == "unreached"


def test_the_run_config_holds_no_shadow_switch(tmp_path, monkeypatch, base) -> None:
    # PR 2 locked the shadow switch into the run config when it was off; the
    # base builder reads no switch now, so a resume never depends on it.
    puf = tmp_path / "puf.h5"
    puf.write_bytes(b"puf")
    args = base._parse_args(
        [
            "--base-h5",
            str(tmp_path / "base.h5"),
            "--puf-h5",
            str(puf),
            "--out",
            str(tmp_path / "out"),
            "--without-block-ladder",
        ]
    )
    monkeypatch.setattr(
        base, "_builder_code_identity", lambda: {"source_sha256": "builder"}
    )
    assert "gate_battery_shadow" not in base._stage_run_config(args)


# ---------------------------------------------------------------------------
# --checks: the mode of the run's checks
# ---------------------------------------------------------------------------


def _parsed_build(base, root, *options: str):
    """A checkpointed build's arguments, parsed by the tool."""

    root.mkdir(parents=True, exist_ok=True)
    puf = root / "puf.h5"
    puf.write_bytes(b"puf")
    return base._parse_args(
        [
            "--base-h5",
            str(root / "base.h5"),
            "--puf-h5",
            str(puf),
            "--out",
            str(root / "out"),
            "--without-block-ladder",
            "--stage",
            "all",
            "--checkpoint-dir",
            str(root / "checkpoints"),
            *options,
        ]
    )


@pytest.mark.parametrize("mode", ["enforce", "report", "skip"])
def test_each_step_process_runs_its_checks_in_the_runs_mode(
    tmp_path, base, mode
) -> None:
    command = base._stage_cli_args(
        _parsed_build(base, tmp_path, "--checks", mode), "qrf_finalization"
    )
    enforcing = base._stage_cli_args(_parsed_build(base, tmp_path), "qrf_finalization")
    assert base._parse_args(command).checks == mode
    if mode == "enforce":
        # Passed only off the default, so an enforcing build's step command
        # lines are what they were before --checks.
        assert command == enforcing
        return
    position = command.index("--checks")
    assert command[position + 1] == mode
    assert command[:position] + command[position + 2 :] == enforcing


def test_a_resume_runs_the_checks_in_the_mode_the_first_run_recorded(
    tmp_path, monkeypatch, base
) -> None:
    monkeypatch.setattr(
        base, "_builder_code_identity", lambda: {"source_sha256": "builder"}
    )
    first = tmp_path / "first"
    enforcing = _parsed_build(base, first)
    reporting = _parsed_build(base, first, "--checks", "report")
    config = base._stage_run_config(enforcing)
    # Recorded only off the default, so a run config recorded before --checks
    # existed is an enforcing run's.
    assert "checks" not in config
    assert base._stage_run_config(reporting) == {**config, "checks": "report"}
    base._open_stage_runtime(reporting)
    base._open_stage_runtime(reporting)
    with pytest.raises(ValueError, match="run_config differs"):
        base._open_stage_runtime(enforcing)
    # A checkpoint directory an enforcing run started, or one started before
    # --checks existed, resumes only at enforce.
    earlier = tmp_path / "earlier"
    base._open_stage_runtime(_parsed_build(base, earlier))
    base._open_stage_runtime(_parsed_build(base, earlier, "--checks", "enforce"))
    for mode in ("report", "skip"):
        with pytest.raises(ValueError, match="run_config differs"):
            base._open_stage_runtime(_parsed_build(base, earlier, "--checks", mode))


def test_a_report_run_prints_the_stages_that_failed_and_goes_on(
    tmp_path, monkeypatch, base, capsys
) -> None:
    stand_in_gates(monkeypatch, "base", base, failing={"us_qbi_inputs_signal"})
    args = _args(tmp_path, checks="report")
    with base._base_check_run(args):
        _run_stages(base, args)
        base._finish_check_run()
    printed = capsys.readouterr().err
    assert (
        "--checks report: the base part's checks failed at stage(s) "
        "base.qbi_inputs; the build goes on and writes the base"
    ) in printed
    assert "[us_base_qbi_inputs]" in printed
    part = _part(base, args)
    assert (part["run"]["mode"], part["finished"], part["stopped_at"]) == (
        "report",
        True,
        None,
    )
    assert _outcomes(part)["us_base_qbi_inputs"]["blocking"] is True
