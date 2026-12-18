"""Route A's base builder: the gate battery decides its gates (microcosm#1585 item 11).

``tools/build_us_puf_support_base.py`` evaluates each entry of its scope of
``us/gates.json`` (``us_base``) through the shared gate battery, which stops
the build only where its rule blocks under the run's posture, conditions and
waivers. A full build is a release candidate and a sample build is not; the
geography ladder and the block draw apply on the runs that assign them; and
``--allow-geography-ladder-gate-failures`` waives exactly the two location
entries. The single-process build arms one battery around its pipeline; a
checkpointed build arms one in each step's process, which saves its outcomes
for the steps after it. These tests drive those seams with stand-in gates;
the stages themselves are not run.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from microcosm.build import FitWeightRecord, GateResult
from microcosm.build.gate_battery import EvidenceContext, ReducedBuild
from microcosm.build.gates import UNWEIGHTED_KIND
from microcosm.build.us_runtime.gate_enforcement import current_gate_enforcement
from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest
from test_support.microcosm_build.us_gate_shadow import (
    gate_namespace,
    load_us_gate_tool,
    scope_check_specs,
    stand_in_gates,
)

_ALLOW = "--allow-geography-ladder-gate-failures"
_LADDER = "us_base_geography_ladder"
_LOCATION = "us_base_block_location"
_AUDIT = "us_base_weights_audit"
_MANIFEST = us_scoped_gate_manifest("us_base")
_ENTRIES = {entry.id: entry for entry in _MANIFEST.gates}
#: The spec of each check the scope names, but the fit weight audit.
_SPECS = scope_check_specs("us_base")
_LOCATION_ARTIFACTS = EvidenceContext(
    artifacts={
        "household": object(),
        "household_weights": object(),
        "location_ladder": object(),
    }
)


@pytest.fixture
def base():
    return load_us_gate_tool("us_base")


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


def _report(base, args) -> dict:
    return json.loads(base._gate_battery_report_path(args).read_text())


def _applies(base, args, entry) -> bool:
    condition = entry.applies_when
    return condition is None or base._gate_conditions(args)[condition.condition]


def _evidence(entry) -> EvidenceContext:
    """Evidence of the right shape; the stand-in gates ignore its values."""

    if entry.gate == "us_weights_audit":
        records = [FitWeightRecord("us_puf_tax_detail_support", "design")]
        return EvidenceContext(artifacts={"fit_weight_records": records})
    spec = _SPECS[entry.gate]
    return EvidenceContext(
        frame=object() if spec.needs_frame else None,
        artifacts={key: object() for key in spec.artifact_keys},
    )


def _order(entry) -> tuple[int, int]:
    return _MANIFEST.phases.index(entry.phase), list(_ENTRIES).index(entry.id)


def _pass_entries(base, args, *, before=None, skip=()) -> list[str]:
    """Evaluate, as the build reaches them, the entries that apply on this
    run: every one, or those the build reaches before ``before``."""

    evaluated = []
    for entry in sorted(_ENTRIES.values(), key=_order):
        if before is not None and _order(entry) >= _order(before):
            break
        if entry.id in skip or not _applies(base, args, entry):
            continue
        base._battery_gate(entry.id, _evidence(entry))
        evaluated.append(entry.id)
    return evaluated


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


def test_a_gate_site_outside_an_armed_run_raises(base) -> None:
    with pytest.raises(RuntimeError, match="no 'us_base' gate battery is armed"):
        base._battery_frame_gate("us_base_pregnancy", object())


@pytest.mark.parametrize("location", ["without_ladder", "legacy_ladder", "block_v1"])
def test_a_passing_build_writes_a_shippable_report(
    tmp_path, monkeypatch, base, location
) -> None:
    stand_in_gates(monkeypatch, "us_base", base)
    args = _args(tmp_path, location=location)
    with base._armed_base_gate_battery(args):
        _pass_entries(base, args)
        base._finish_gate_battery()
    report = _report(base, args)
    assert report["release_candidate"] is True
    assert report["blocked_at_phase"] is None
    assert report["shippable"] is True
    assert report["conditions"] == {
        "block_ladder_artifact": location != "without_ladder",
        "location_rule_block_v1": location == "block_v1",
    }
    assert "waivers" not in report
    applies = {
        "without_ladder": set(),
        "legacy_ladder": {_LADDER},
        "block_v1": {_LADDER, _LOCATION},
    }[location]
    for entry_id, row in report["gates"].items():
        if entry_id in {_LADDER, _LOCATION} - applies:
            assert row["status"] == "not_applicable"
            assert row["reason"] == _ENTRIES[entry_id].applies_when.otherwise
        else:
            assert row["status"] == "passed", entry_id


def _fault_cases():
    return [
        pytest.param(entry_id, id=entry_id)
        for entry_id, entry in _ENTRIES.items()
        if entry.gate in _SPECS
    ]


@pytest.mark.parametrize("entry_id", _fault_cases())
@pytest.mark.parametrize("fault", ["fails", "crashes"])
def test_an_injected_fault_stops_the_build_at_its_entry(
    tmp_path, monkeypatch, base, entry_id, fault
) -> None:
    # A block_v1 run, where every entry applies.
    stand_in_gates(monkeypatch, "us_base", base)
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

    with base._armed_base_gate_battery(args):
        reached = _pass_entries(base, args, before=entry)
        monkeypatch.setitem(target, name, injected)
        with pytest.raises(SystemExit) as stopped:
            base._battery_gate(entry_id, _evidence(entry))
    message = str(stopped.value)
    assert message.startswith(f"Gate battery blocked at phase {entry.phase!r}")
    assert f"[{entry_id}]" in message
    report = _report(base, args)
    assert report["blocked_at_phase"] == entry.phase
    assert report["shippable"] is False
    row = report["gates"][entry_id]
    assert row["status"] == "failed"
    if fault == "fails":
        assert row["failures"] == [line]
    else:
        assert "evaluation_error" in row["details"]
    # What the build reached before passed; nothing after it ran.
    for other, other_row in report["gates"].items():
        if other in reached:
            assert other_row["status"] == "passed", other
        elif other != entry_id:
            assert other_row["status"] == "unreached", other


def test_an_unweighted_fit_stops_the_build_at_the_weights_audit(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "us_base", base)
    args = _args(tmp_path)
    records = [FitWeightRecord("us_puf_tax_detail_support", UNWEIGHTED_KIND)]
    with base._armed_base_gate_battery(args):
        _pass_entries(base, args, before=_ENTRIES[_AUDIT])
        with pytest.raises(SystemExit, match=r"\[us_base_weights_audit\]"):
            base._battery_gate(
                _AUDIT, EvidenceContext(artifacts={"fit_weight_records": records})
            )
    report = _report(base, args)
    assert report["blocked_at_phase"] == "transferred"
    assert report["gates"][_AUDIT]["status"] == "failed"


@pytest.mark.parametrize("allowed", [True, False])
def test_the_allow_flag_waives_a_location_failure_the_gate_measured(
    tmp_path, monkeypatch, base, allowed
) -> None:
    stand_in_gates(
        monkeypatch,
        "us_base",
        base,
        failing={"us_geography_ladder", "us_block_location"},
    )
    args = _args(
        tmp_path,
        location="block_v1",
        allow_geography_ladder_gate_failures=allowed,
    )
    with base._armed_base_gate_battery(args):
        _pass_entries(base, args, skip=(_LADDER, _LOCATION))
        if not allowed:
            # Both are evaluated before either stops the build.
            with pytest.raises(SystemExit, match=r"\[us_base_block_location\]"):
                base._battery_gates((_LOCATION, _LADDER), _LOCATION_ARTIFACTS)
            report = _report(base, args)
            assert report["gates"][_LADDER]["status"] == "failed"
            assert report["blocked_at_phase"] == "terminal"
            return
        location, ladder = base._battery_gates(
            (_LOCATION, _LADDER), _LOCATION_ARTIFACTS
        )
        assert not location.passed and not ladder.passed
        base._finish_gate_battery()
    report = _report(base, args)
    assert report["waivers"] == {_LADDER: [_ALLOW], _LOCATION: [_ALLOW]}
    assert report["gates"][_LADDER]["status"] == "failed"
    assert report["gates"][_LOCATION]["status"] == "failed"
    assert report["shippable"] is True


def test_the_allow_flag_does_not_excuse_a_location_gate_that_could_not_measure(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "us_base", base)

    def crashes(*args, **kwargs):
        raise KeyError("household_weights")

    monkeypatch.setitem(vars(base), "us_geography_ladder_gate", crashes)
    args = _args(
        tmp_path, location="block_v1", allow_geography_ladder_gate_failures=True
    )
    with base._armed_base_gate_battery(args):
        _pass_entries(base, args, skip=(_LADDER, _LOCATION))
        with pytest.raises(SystemExit, match=r"\[us_base_geography_ladder\]"):
            base._battery_gates((_LOCATION, _LADDER), _LOCATION_ARTIFACTS)


@pytest.mark.parametrize("sample", [False, True])
def test_only_a_full_build_cannot_go_on_without_an_entrys_outcome(
    tmp_path, monkeypatch, base, sample
) -> None:
    stand_in_gates(monkeypatch, "us_base", base)
    args = _args(tmp_path, asec_max_households=1_000 if sample else None)
    with base._armed_base_gate_battery(args):
        _pass_entries(base, args, skip=("us_base_pregnancy",))
        if sample:
            base._finish_gate_battery()
        else:
            with pytest.raises(SystemExit, match=r"\[us_base_pregnancy\] no outcome"):
                base._finish_gate_battery()
    report = _report(base, args)
    assert report["release_candidate"] is not sample
    assert report["gates"]["us_base_pregnancy"]["status"] == "evidence_absent"
    assert report["shippable"] is False


def test_a_sample_build_still_stops_on_a_failed_gate(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "us_base", base, failing={"us_pregnancy_signal"})
    args = _args(tmp_path, asec_max_households=1_000)
    with base._armed_base_gate_battery(args):
        _pass_entries(base, args, before=_ENTRIES["us_base_pregnancy"])
        with pytest.raises(SystemExit, match=r"\[us_base_pregnancy\]"):
            base._battery_frame_gate("us_base_pregnancy", object())


def test_a_sample_build_from_raw_sources_is_a_reduced_build(tmp_path, base) -> None:
    sample = _args(tmp_path, asec_max_households=1_000)
    assert base._gate_reduced_build(sample) == ReducedBuild(household_cap=1_000)
    assert base._gate_reduced_build(_args(tmp_path)) is None
    # A base read whole from --base-h5 ignores the cap, so it is not reduced.
    from_base = _args(tmp_path, asec_max_households=1_000, base_h5=tmp_path / "base.h5")
    assert base._gate_reduced_build(from_base) is None
    with base._armed_base_gate_battery(sample) as battery:
        assert battery.reduced_build == ReducedBuild(household_cap=1_000)
        assert battery.release_candidate is False
    with base._armed_base_gate_battery(from_base) as battery:
        assert battery.reduced_build is None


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
    """A sample base run's report, and the message it stopped with (None
    when it ran to the end), with the run's directory written ``<run>``."""

    args = _args(root, location="block_v1", asec_max_households=1_000)
    stop = None
    with base._armed_base_gate_battery(args):
        try:
            _pass_entries(base, args)
            base._finish_gate_battery()
        except SystemExit as stopped:
            stop = str(stopped).replace(str(root), "<run>")
    return _report(base, args), stop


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
    # No us_base entry declares size_dependent, so a sample base's checks
    # decide what they decided before the reduction existed.
    assert all(entry.size_dependent is None for entry in _MANIFEST.gates)
    stand_in_gates(monkeypatch, "us_base", base, failing=failing)
    reduced, reduced_stop = _sample_run(tmp_path / "reduced", base)
    monkeypatch.setattr(base, "_gate_reduced_build", lambda args: None)
    not_reduced, not_reduced_stop = _sample_run(tmp_path / "not_reduced", base)
    assert reduced["reduced_build"] == {
        "sample_fraction": None,
        "household_cap": 1_000,
    }
    assert "reduced_build" not in not_reduced
    assert reduced["gates"] == not_reduced["gates"]
    assert reduced["blocked_at_phase"] == not_reduced["blocked_at_phase"]
    assert reduced["phases_evaluated"] == not_reduced["phases_evaluated"]
    assert reduced_stop == not_reduced_stop
    assert (reduced_stop is None) is (not failing)


def test_the_housing_hint_follows_a_housing_block(tmp_path, monkeypatch, base) -> None:
    stand_in_gates(monkeypatch, "us_base", base)
    args = _args(tmp_path)
    entry = _ENTRIES["us_base_housing_inputs_pre_clone"]
    with base._armed_base_gate_battery(args):
        _pass_entries(base, args, before=entry)
        stand_in_gates(monkeypatch, "us_base", base, failing={entry.gate})
        with pytest.raises(SystemExit) as stopped:
            base._battery_frame_gate(
                entry.id, object(), hint=base._HOUSING_RESTORATION_HINT
            )
    message = str(stopped.value)
    assert "[us_base_housing_inputs_pre_clone]" in message
    assert message.endswith("\n" + base._HOUSING_RESTORATION_HINT)


def test_the_single_process_build_arms_the_battery_around_its_pipeline(
    tmp_path, monkeypatch, base
) -> None:
    # The tests run with the US shadow switch off (tests/conftest.py); the
    # base builder reads no switch, so its battery decides regardless.
    stand_in_gates(monkeypatch, "us_base", base)
    args = _args(tmp_path, checkpoint_dir=None)
    monkeypatch.setattr(base, "_verify_asec_source_digests", lambda args: None)
    monkeypatch.setattr(base, "_verify_puf_donor_aging_feed", lambda args: None)

    def run_all_steps(args, *, boundary_observer):
        _pass_entries(base, args)
        base._finish_gate_battery()

    monkeypatch.setattr(base, "_run_all_steps", run_all_steps)
    base._dispatch(args, None)
    assert _report(base, args)["shippable"] is True
    with pytest.raises(RuntimeError, match="no 'us_base' gate battery is armed"):
        current_gate_enforcement("us_base")


@pytest.mark.parametrize("staged", [False, True])
def test_a_run_removes_an_earlier_report_before_its_gates_run(
    tmp_path, base, staged
) -> None:
    args = _args(tmp_path, stage="qrf_finalization" if staged else "all")
    stale = base._gate_battery_report_path(args)
    stale.parent.mkdir(parents=True)
    stale.write_text("{}\n")
    armed = (
        base._armed_stage_gate_battery(args, ())
        if staged
        else base._armed_base_gate_battery(args)
    )
    with armed:
        assert not stale.exists()


# ---------------------------------------------------------------------------
# A checkpointed build: each step's process carries its outcomes forward
# ---------------------------------------------------------------------------


def _phase_entries(base, args, phase: str) -> list[str]:
    return [
        entry_id
        for entry_id, entry in _ENTRIES.items()
        if entry.phase == phase and _applies(base, args, entry)
    ]


def test_each_step_carries_its_outcomes_to_the_steps_after_it(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "us_base", base)
    completed: list[str] = []
    for stage, phase in (
        ("pre_clone_enrichment", "assembled"),
        ("qrf_finalization", "transferred"),
        ("block_ladder_assignment", "terminal"),
    ):
        args = _args(tmp_path, stage=stage)
        entry_ids = _phase_entries(base, args, phase)
        with base._armed_stage_gate_battery(args, tuple(completed)) as save:
            for entry_id in entry_ids:
                base._battery_gate(entry_id, _evidence(_ENTRIES[entry_id]))
            save()
        completed.append(stage)
        # Only the step that blocks or finishes writes the report.
        assert not base._gate_battery_report_path(args).exists()
        saved = json.loads(base._stage_gate_outcomes_path(args, stage).read_text())
        assert [row["id"] for row in saved["outcomes"]] == entry_ids
    final = _args(tmp_path, stage="final_export")
    with base._armed_stage_gate_battery(final, tuple(completed)) as save:
        base._finish_gate_battery()
        save()
    report = _report(base, final)
    assert report["phases_evaluated"] == ["assembled", "transferred", "terminal"]
    assert report["shippable"] is True


def test_a_step_that_blocks_records_the_earlier_steps_outcomes(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "us_base", base)
    first = _args(tmp_path, stage="pre_clone_enrichment")
    assembled = _phase_entries(base, first, "assembled")
    with base._armed_stage_gate_battery(first, ()) as save:
        for entry_id in assembled:
            base._battery_gate(entry_id, _evidence(_ENTRIES[entry_id]))
        save()
    stand_in_gates(monkeypatch, "us_base", base, failing={"us_qbi_inputs_signal"})
    second = _args(tmp_path, stage="qbi_inputs")
    with pytest.raises(SystemExit, match=r"\[us_base_qbi_inputs\]"):
        with base._armed_stage_gate_battery(second, ("pre_clone_enrichment",)):
            base._battery_frame_gate("us_base_qbi_inputs", object())
    report = _report(base, second)
    assert report["phases_evaluated"] == ["assembled", "transferred"]
    assert report["blocked_at_phase"] == "transferred"
    assert {report["gates"][entry_id]["status"] for entry_id in assembled} == {"passed"}
    # The step that blocked saved nothing: it never completed.
    assert not base._stage_gate_outcomes_path(second, "qbi_inputs").exists()


def test_a_sample_step_saves_its_reduction_for_the_steps_after_it(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "us_base", base)
    first = _args(tmp_path, stage="pre_clone_enrichment", asec_max_households=1_000)
    with base._armed_stage_gate_battery(first, ()) as save:
        for entry_id in _phase_entries(base, first, "assembled"):
            base._battery_gate(entry_id, _evidence(_ENTRIES[entry_id]))
        save()
    path = base._stage_gate_outcomes_path(first, "pre_clone_enrichment")
    saved = json.loads(path.read_text())
    assert saved["schema_version"] == 2
    assert saved["release_candidate"] is False
    assert saved["reduced_build"] == {"sample_fraction": None, "household_cap": 1_000}
    later = _args(tmp_path, stage="qrf_finalization", asec_max_households=1_000)
    with base._armed_stage_gate_battery(later, ("pre_clone_enrichment",)):
        assert base._gate_battery().missing_outcomes == ()


def test_a_completed_step_without_readable_outcomes_stops_a_full_build(
    tmp_path, monkeypatch, base
) -> None:
    stand_in_gates(monkeypatch, "us_base", base)
    final = _args(tmp_path, stage="final_export")
    unreadable = base._stage_gate_outcomes_path(final, "source_construction")
    unreadable.parent.mkdir(parents=True)
    unreadable.write_text("not json")
    with base._armed_stage_gate_battery(
        final, ("source_construction", "pre_clone_enrichment")
    ):
        missing = base._gate_battery().missing_outcomes
        assert missing[0].startswith("the source_construction step's gate outcomes:")
        assert missing[1] == "the pre_clone_enrichment step saved no gate outcomes"
        with pytest.raises(SystemExit, match="no outcome reached the process"):
            base._finish_gate_battery()
    row = _report(base, final)["gates"]["us_base_relationship_inputs"]
    assert row["status"] == "evidence_absent"
    assert "the pre_clone_enrichment step saved no gate outcomes" in row["reason"]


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
