"""The household base's admission checks as entries of ``uk/checks.json``.

Before 2.1 · 1 the national build refused a household base (the UK spine) it
could not build on with a ``ValueError`` from code: an area-basis exclusion
not signed for the national line, a household base of another clone count or
other FRS years, a roster that is not geography-first, savings columns in
another layout, and a household-base checks report that did not pass. The
local-area build refused the same roster and savings columns on a household
base read from a file. Each refusal is now a failed entry of stage
``calibration.household_base``, which the build runs before its graph
(``calibration_run.run_household_base_stage``): the stage stops the build
with today's message after its entry id, and writes the calibration part
file stopped at that stage.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from microcosm.build.check_run import StageBlockedError
from microcosm.build.gate_battery import GateStatus, ReducedBuild
from microcosm.build.uk_runtime import spine_posture
from microcosm.build.uk_runtime.calibration_run import run_household_base_stage
from microcosm.build.uk_runtime.household_base_checks import (
    HOUSEHOLD_BASE_STAGE,
    household_base_evidence,
    household_base_release_candidate,
    require_household_base_checks_passed,
)
from microcosm.build.uk_runtime.local_doctrine import (
    UK_LOCAL_CLONE_COUNT,
    UK_LOCAL_FRS_YEARS,
)
from microcosm.build.uk_runtime.national_frame import (
    require_uk_producer_isa_income_contract,
)
from microcosm.frame.adapters.policyengine_uk import (
    UK_ISA_INCOME_CONTRACT_ATTR,
    UK_LEGACY_ISA_INCOME_CONTRACT,
)
from test_support.microcosm_build.uk_full_build_cli import (
    geography_first_sidecar_fields,
    write_national_exclusion_register,
)
from test_support.microcosm_build.uk_household_base import (
    passing_household_base,
    passing_registry,
)

#: A review date inside the test register's window.
REVIEW_DATE = date(2027, 1, 15)
NATIONAL = {"uk_national_role": True, "uk_household_base_from_file": True}
LOCAL_AREA = {"uk_national_role": False, "uk_household_base_from_file": True}
#: A local-area build on a spine request, which composes its household base
#: in its graph rather than reading it from a file (2.1 · 2).
SPINE_REQUEST = {"uk_national_role": False, "uk_household_base_from_file": False}

#: Today's exclusion check, before any test holds it to a test register.
_EXCLUSION_CHECK = spine_posture.require_national_exclusion_signed
#: The roster of a household base built before its area stages.
_PRE_AREA_STAGES = ["frs_spine", "geographic_expand", "geographic_identity"]


def _signed_register(monkeypatch, tmp_path: Path, **register) -> Path:
    """Hold the exclusion check to a test register, as the national build
    holds it to the committed one."""

    path = write_national_exclusion_register(tmp_path / "register.json", **register)
    monkeypatch.setattr(
        spine_posture,
        "require_national_exclusion_signed",
        lambda review_date, *, source=None: _EXCLUSION_CHECK(review_date, source=path),
    )
    return path


def _frame(contract=None) -> SimpleNamespace:
    """A stand-in household base: only its savings declaration is read."""

    metadata = (
        {}
        if contract is None
        else {UK_ISA_INCOME_CONTRACT_ATTR: json.dumps(dict(contract))}
    )
    return SimpleNamespace(metadata=metadata)


def _sidecar(tmp_path: Path, **fields) -> dict:
    """A household base's sidecar the national build accepts: one clone, a
    geography-first roster, and a passing household-base part file it binds."""

    sidecar = {
        **geography_first_sidecar_fields("frs_spine"),
        "geographic_clone_count": 1,
    }
    passing_household_base(tmp_path, sidecar)
    sidecar.update(fields)
    return sidecar


def _spine_check_results(tmp_path: Path, sidecar: dict) -> dict | None:
    binding = sidecar.get("spine_check_results")
    if binding is None:
        return None
    return json.loads((tmp_path / binding["filename"]).read_text())


def _run(tmp_path: Path, evidence, conditions=NATIONAL, **settings):
    return run_household_base_stage(
        evidence,
        release_id="uk-household-base-test",
        results_path=tmp_path / "calibration.check_results.json",
        save_path=tmp_path / ".check_runs" / "calibration.household_base.json",
        release_candidate=settings.get("release_candidate", False),
        reduced_build=settings.get("reduced_build"),
        conditions=conditions,
    )


def _today(refusal, *args, **kwargs) -> str:
    with pytest.raises(ValueError) as refused:
        refusal(*args, **kwargs)
    return str(refused.value)


def _stopped_part(tmp_path: Path, failing_check: str) -> dict:
    """A household-base part file whose ``failing_check`` blocked the
    ``spine.assembled`` stage."""

    from microcosm.build.check_run import open_check_run
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import EvidenceContext, part_manifest
    from microcosm.build.gates import GateResult

    manifest = part_manifest(load_country_spec("uk").gates, "spine")
    registry = passing_registry(manifest)
    binding = registry[failing_check]
    registry[failing_check] = type(binding)(
        name=failing_check,
        evaluator=lambda context, parameters: GateResult(
            name=failing_check, passed=False, failures=("synthetic failure",)
        ),
        parameter_keys=binding.parameter_keys,
        needs_frame=False,
    )
    path = tmp_path / "stopped.spine.check_results.json"
    with pytest.raises(StageBlockedError):
        with open_check_run(
            manifest,
            "spine",
            release_id="uk-household-base-fixture",
            results_path=path,
            release_candidate=False,
            registry=registry,
        ) as run:
            for stage in manifest.phases:
                run.run_stage(stage, EvidenceContext())
    return json.loads(path.read_text())


def _case_unsigned_exclusion(monkeypatch, tmp_path):
    register = _signed_register(monkeypatch, tmp_path, release_lines=("local",))
    message = _today(_EXCLUSION_CHECK, REVIEW_DATE, source=register)
    sidecar = _sidecar(tmp_path)
    return "uk_national_area_basis_exclusion_signed", sidecar, _frame(), message


def _case_other_clone_count(monkeypatch, tmp_path):
    _signed_register(monkeypatch, tmp_path)
    sidecar = _sidecar(tmp_path, geographic_clone_count=3)
    message = _today(spine_posture.require_national_spine, sidecar)
    return "uk_household_base_national_shape", sidecar, _frame(), message


def _case_other_frs_years(monkeypatch, tmp_path):
    _signed_register(monkeypatch, tmp_path)
    sidecar = _sidecar(tmp_path, frs_vintages=["2022_23", "2023_24", "2024_25"])
    message = _today(spine_posture.require_national_spine, sidecar)
    return "uk_household_base_national_shape", sidecar, _frame(), message


def _case_pre_area_roster(monkeypatch, tmp_path):
    _signed_register(monkeypatch, tmp_path)
    sidecar = _sidecar(
        tmp_path,
        stages=_PRE_AREA_STAGES,
        operations={name: [] for name in _PRE_AREA_STAGES},
        geography=None,
    )
    message = _today(spine_posture.require_national_spine, sidecar)
    return "uk_household_base_roster", sidecar, _frame(), message


def _case_legacy_savings_columns(monkeypatch, tmp_path):
    _signed_register(monkeypatch, tmp_path)
    frame = _frame(UK_LEGACY_ISA_INCOME_CONTRACT)
    message = _today(require_uk_producer_isa_income_contract, frame, label="--input-h5")
    return "uk_household_base_isa_income_contract", _sidecar(tmp_path), frame, message


def _case_spine_gate_bypass(monkeypatch, tmp_path):
    _signed_register(monkeypatch, tmp_path)
    sidecar = _sidecar(
        tmp_path, spine_gate_bypass={"reviewed": True, "reason": "synthetic"}
    )
    return (
        "uk_household_base_spine_checks_passed",
        sidecar,
        _frame(),
        "Canonical spine checkpoints do not accept spine_gate_bypass.",
    )


def _case_other_spine_digests(monkeypatch, tmp_path):
    _signed_register(monkeypatch, tmp_path)
    sidecar = _sidecar(tmp_path)
    sidecar["spine_check_digests"] = {
        **sidecar["spine_check_digests"],
        "policy_sha256": "0" * 64,
    }
    return (
        "uk_household_base_spine_checks_passed",
        sidecar,
        _frame(),
        "Spine checkpoint gate report policy_sha256 differs from current declarations.",
    )


@pytest.mark.parametrize(
    "case",
    [
        _case_unsigned_exclusion,
        _case_other_clone_count,
        _case_other_frs_years,
        _case_pre_area_roster,
        _case_legacy_savings_columns,
        _case_spine_gate_bypass,
        _case_other_spine_digests,
    ],
    ids=lambda case: case.__name__.removeprefix("_case_"),
)
def test_each_admission_refusal_is_a_failed_entry(tmp_path, monkeypatch, case):
    """For each of the national build's refusals of a household base, a
    household base it refuses today gives one failed entry with today's
    message, and a stop of stage ``calibration.household_base`` that writes
    the calibration part file stopped there."""

    entry_id, sidecar, frame, message = case(monkeypatch, tmp_path)
    evidence = household_base_evidence(
        frame,
        sidecar=sidecar,
        spine_check_results=_spine_check_results(tmp_path, sidecar),
        role="national",
        review_date=REVIEW_DATE,
        local_release_candidate=False,
    )
    with pytest.raises(StageBlockedError) as stopped:
        _run(tmp_path, evidence)
    assert stopped.value.stopped_at == HOUSEHOLD_BASE_STAGE
    (result,) = stopped.value.results
    assert result.stage == HOUSEHOLD_BASE_STAGE
    assert result.blocking == (entry_id,)
    assert result.outcomes[entry_id].status is GateStatus.FAILED
    assert result.verdicts[entry_id].failures == (message,)
    assert f"[{entry_id}] {message}" in str(stopped.value)
    written = json.loads((tmp_path / "calibration.check_results.json").read_text())
    (part,) = written["parts"]
    assert part["part"] == "calibration"
    assert part["finished"] is True
    assert part["stopped_at"] == HOUSEHOLD_BASE_STAGE
    assert [row["status"] for row in part["stages"]] == ["failed", "unreached"]


def test_the_local_area_roster_refusal_keeps_its_own_message(tmp_path):
    """The local-area build's roster refusal of a household-base file is the
    same entry with the local-area build's message, and the two entries only
    the national build runs are not applicable."""

    stages = _PRE_AREA_STAGES
    sidecar = _sidecar(
        tmp_path,
        geographic_clone_count=4,
        stages=stages,
        operations={name: [] for name in stages},
        geography=None,
    )
    message = _today(
        spine_posture.require_geography_first_spine,
        sidecar["stages"],
        sidecar["operations"],
        sidecar["geography"],
    )
    evidence = household_base_evidence(
        _frame(),
        sidecar=sidecar,
        spine_check_results=_spine_check_results(tmp_path, sidecar),
        role="dense",
        review_date=None,
        local_release_candidate=False,
    )
    with pytest.raises(StageBlockedError) as stopped:
        _run(tmp_path, evidence, conditions=LOCAL_AREA)
    (result,) = stopped.value.results
    assert result.blocking == ("uk_household_base_roster",)
    assert result.verdicts["uk_household_base_roster"].failures == (message,)
    for entry_id in (
        "uk_household_base_national_shape",
        "uk_national_area_basis_exclusion_signed",
    ):
        assert result.outcomes[entry_id].status is GateStatus.NOT_APPLICABLE


def test_a_household_base_without_its_part_file_is_refused(tmp_path, monkeypatch):
    """A household base made before its part file existed has none to bind,
    so its checks' entry has no evidence and blocks, on a run that is not a
    release candidate too (``evidence_absent_blocks``)."""

    _signed_register(monkeypatch, tmp_path)
    sidecar = _sidecar(tmp_path)
    del sidecar["spine_check_results"]
    evidence = household_base_evidence(
        _frame(),
        sidecar=sidecar,
        spine_check_results=None,
        role="national",
        review_date=REVIEW_DATE,
        local_release_candidate=False,
    )
    with pytest.raises(StageBlockedError) as stopped:
        _run(tmp_path, evidence)
    (result,) = stopped.value.results
    assert result.blocking == ("uk_household_base_spine_checks_passed",)
    outcome = result.outcomes["uk_household_base_spine_checks_passed"]
    assert outcome.status is GateStatus.EVIDENCE_ABSENT


def test_a_household_base_whose_checks_stopped_is_refused(tmp_path, monkeypatch):
    """A household base whose own checks stopped at ``spine.assembled`` is
    refused, naming the stage it stopped at."""

    _signed_register(monkeypatch, tmp_path)
    sidecar = _sidecar(tmp_path)
    stopped_part = _stopped_part(tmp_path, "uk_stage_age_tail_targets")
    evidence = household_base_evidence(
        _frame(),
        sidecar=sidecar,
        spine_check_results=stopped_part,
        role="national",
        review_date=REVIEW_DATE,
        local_release_candidate=False,
    )
    with pytest.raises(StageBlockedError) as stopped:
        _run(tmp_path, evidence)
    (result,) = stopped.value.results
    failures = result.verdicts["uk_household_base_spine_checks_passed"].failures
    assert failures == (
        "input H5 spine gate report blocked_at_phase must be null; "
        "got 'spine.assembled'.",
    )
    with pytest.raises(ValueError, match="blocked_at_phase must be null"):
        require_household_base_checks_passed(sidecar, stopped_part)


def test_an_accepted_household_base_passes_and_saves_its_stage(tmp_path, monkeypatch):
    """A household base the national build accepts passes every entry of the
    stage, whose results are saved for the run that finishes the part, and no
    part file is written yet."""

    _signed_register(monkeypatch, tmp_path)
    sidecar = _sidecar(tmp_path)
    evidence = household_base_evidence(
        _frame(),
        sidecar=sidecar,
        spine_check_results=_spine_check_results(tmp_path, sidecar),
        role="national",
        review_date=REVIEW_DATE,
        local_release_candidate=False,
    )
    result = _run(tmp_path, evidence)
    assert result.blocking == ()
    assert {outcome.status for outcome in result.outcomes.values()} == {
        GateStatus.PASSED
    }
    saved = json.loads(
        (tmp_path / ".check_runs" / "calibration.household_base.json").read_text()
    )
    (part,) = saved["parts"]
    assert part["finished"] is False
    assert [row["stage"] for row in part["stages"]] == [HOUSEHOLD_BASE_STAGE]
    assert not (tmp_path / "calibration.check_results.json").exists()
    require_household_base_checks_passed(
        sidecar, _spine_check_results(tmp_path, sidecar)
    )


def test_a_reduced_release_candidate_is_refused_when_the_stage_opens(tmp_path):
    """A release candidate on a sampled household base is refused when the
    stage opens its run, before any entry is evaluated."""

    sidecar = _sidecar(tmp_path)
    evidence = household_base_evidence(
        _frame(),
        sidecar=sidecar,
        spine_check_results=_spine_check_results(tmp_path, sidecar),
        role="dense",
        review_date=None,
        local_release_candidate=False,
    )
    with pytest.raises(ValueError, match="a reduced build cannot be a release"):
        _run(
            tmp_path,
            evidence,
            conditions=LOCAL_AREA,
            release_candidate=True,
            reduced_build=ReducedBuild(sample_fraction=0.1),
        )


def test_the_household_base_loader_leaves_its_savings_columns_to_the_stage(
    tmp_path, monkeypatch
):
    """Both graphs that read a household-base H5 (``uk-spine-h5-v1``) run
    after stage ``calibration.household_base``, whose entry
    ``uk_household_base_isa_income_contract`` checks the savings columns, so
    the graph's loader reads the frame without checking them again
    (2.1 · 1)."""
    from microcosm.build.uk_runtime import graph_build, national_frame

    frame = object()
    monkeypatch.setattr(
        national_frame, "load_uk_national_frame", lambda path: (frame, None)
    )

    def checked_again(*args, **kwargs):
        raise AssertionError("the loader checked the savings columns again")

    monkeypatch.setattr(
        national_frame, "require_uk_producer_isa_income_contract", checked_again
    )
    assert graph_build._load_spine_h5(tmp_path / "spine.h5") is frame


# -- the local-area build's checks of its household base (2.1 · 2) ------------------

#: The lead of the local-area release candidate's refusal of its household base.
_RELEASE_CANDIDATE_LEAD = (
    "--release-candidate builds only on a release-candidate spine (microcosm#931): "
)
#: The doctrine's clone count and FRS years, which a local-area release
#: candidate's household base is held to.
_DOCTRINE = {
    "doctrine_clone_count": UK_LOCAL_CLONE_COUNT,
    "doctrine_frs_vintages": UK_LOCAL_FRS_YEARS,
}


def _development_binding() -> dict:
    """A household base's binding at K = 1 over the FRS anchor year, built in
    the development posture, with no geography block beside its K."""

    return {
        "geographic_clone_count": 1,
        "frs_vintages": ["2024_25"],
        "release_posture": "development",
        "geography": {"geographic_clone_count": 1},
    }


def test_the_release_candidate_check_passes_a_build_that_is_not_a_release_candidate(
    tmp_path,
):
    """The local-area build held a release candidate's household base to the
    release's only under ``--release-candidate``; the check keeps that: with
    ``local_release_candidate`` false, a household base at K = 1 in the
    development posture gives no failures, and the entry passes, as on every
    national build; with it true, the entry fails with the refusal's own
    message, naming every failure. A household base read from a file is also
    held to this checkout's package by its sidecar, whose pins this test's
    sidecar does not record."""

    binding = _development_binding()
    doctrine = {
        "clone_count": UK_LOCAL_CLONE_COUNT,
        "frs_vintages": UK_LOCAL_FRS_YEARS,
    }
    assert (
        household_base_release_candidate(
            local_release_candidate=False, binding=binding, **doctrine
        )
        == ()
    )
    refusal = (
        _RELEASE_CANDIDATE_LEAD
        + "; ".join(
            [
                "its geographic clone count is K = 1, not the doctrine's K = 5",
                "its FRS years are ['2024_25'], not the doctrine's "
                "['2022_23', '2023_24', '2024_25']",
                "it was not built as a release candidate",
                "it records no geography binding (a spine that runs no area "
                "draw writes none)",
            ]
        )
        + "."
    )
    assert household_base_release_candidate(
        local_release_candidate=True, binding=binding, **doctrine
    ) == (refusal,)
    sidecar = _sidecar(tmp_path)
    spine_check_results = _spine_check_results(tmp_path, sidecar)

    def evidence(local_release_candidate: bool):
        return household_base_evidence(
            _frame(),
            sidecar=sidecar,
            spine_check_results=spine_check_results,
            role="dense",
            review_date=None,
            local_release_candidate=local_release_candidate,
            spine_binding=binding,
            **_DOCTRINE,
        )

    entry_id = "uk_local_household_base_release_candidate"
    passed = _run(tmp_path, evidence(False), conditions=LOCAL_AREA)
    assert passed.blocking == ()
    assert passed.outcomes[entry_id].status is GateStatus.PASSED
    with pytest.raises(StageBlockedError) as stopped:
        _run(tmp_path, evidence(True), conditions=LOCAL_AREA, release_candidate=True)
    (result,) = stopped.value.results
    assert result.blocking == (entry_id,)
    assert result.verdicts[entry_id].failures == (
        refusal.removesuffix(".")
        + "; its sidecar's resource_pins is not a record of the resources it "
        "read; its sidecar's stage_artifact_pins is not a record of its "
        "stages' declared artifacts.",
    )


def test_a_release_candidate_check_without_its_binding_is_refused():
    """A local-area release candidate's evidence carries its household base's
    binding and the doctrine's values, which the check reads; evidence that
    leaves them out is refused when it is made, never recorded as a pass."""

    with pytest.raises(ValueError, match="binding and the doctrine"):
        household_base_evidence(
            _frame(),
            sidecar={},
            spine_check_results=None,
            role="dense",
            review_date=None,
            local_release_candidate=True,
        )


def test_a_spine_request_skips_the_checks_of_a_household_base_file(tmp_path):
    """A spine request composes its household base in the build's own graph,
    so no part file or frame of it exists when the stage runs: the two checks
    the build made only of a household-base file (its own checks passed, and
    its savings columns) are not applicable under ``uk_household_base_from_file``,
    and the stage passes on the composed roster, read as a spine request's
    roster. A roster that is not geography-first fails with the spine
    request's own message, as the preparation refused it before (2.1 · 2)."""

    from microcosm.build.country_spec import load_country_spec

    stages, operations = spine_posture.spec_roster(load_country_spec("uk"))

    def composed(stages, operations):
        return household_base_evidence(
            None,
            sidecar={
                "stages": list(stages),
                "operations": {name: list(kinds) for name, kinds in operations.items()},
            },
            spine_check_results=None,
            role="dense",
            review_date=None,
            local_release_candidate=False,
            from_file=False,
        )

    result = _run(tmp_path, composed(stages, operations), conditions=SPINE_REQUEST)
    assert result.blocking == ()
    assert {
        entry_id: outcome.status for entry_id, outcome in result.outcomes.items()
    } == {
        "uk_household_base_spine_checks_passed": GateStatus.NOT_APPLICABLE,
        "uk_household_base_roster": GateStatus.PASSED,
        "uk_household_base_national_shape": GateStatus.NOT_APPLICABLE,
        "uk_household_base_isa_income_contract": GateStatus.NOT_APPLICABLE,
        "uk_national_area_basis_exclusion_signed": GateStatus.NOT_APPLICABLE,
        "uk_local_household_base_release_candidate": GateStatus.PASSED,
    }
    pre_area = {name: [] for name in _PRE_AREA_STAGES}
    message = _today(
        spine_posture.require_geography_first_spine,
        _PRE_AREA_STAGES,
        pre_area,
        from_sidecar=False,
    )
    assert "the spine request's stage roster lacks:" in message
    with pytest.raises(StageBlockedError) as stopped:
        _run(tmp_path, composed(_PRE_AREA_STAGES, pre_area), conditions=SPINE_REQUEST)
    (result,) = stopped.value.results
    assert result.blocking == ("uk_household_base_roster",)
    assert result.verdicts["uk_household_base_roster"].failures == (message,)
