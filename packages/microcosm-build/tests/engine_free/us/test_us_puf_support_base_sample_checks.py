"""A sampled base build records its size-dependent checks (tracker task 2.7 · 4).

``tools/build_us_puf_support_base.py --asec-sample-fraction`` (task 2.7 · 3)
builds a base from about a twentieth of the ASEC households. The checks in
``US_BASE_SAMPLE_INFORMATIONAL_CHECKS`` can change their verdict on such a
base only because it holds fewer records, so a sampled build records each
one's verdict, failure lines and reason instead of failing on it. Every other
check fails a sampled build as it fails a full one, and a full build records
nothing and fails as before. These tests drive the recording with stand-in
checks; the stages' imputations are not run.
"""

from __future__ import annotations

import ast
from collections import Counter
from types import SimpleNamespace

import pytest

from microcosm.build import GateResult
from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest
from test_support.microcosm_build.us_gate_shadow import (
    arm_us_tool_gate_shadows,
    load_us_gate_tool,
    us_gate_tool_path,
)

#: The capital-gains tail transfer's three refusals: the donors' weighted
#: 99.5th percentile above the ASEC topcode, and the concentration of the
#: selected donors and of the frame after the transfer. None has a
#: us/gates.json entry.
COPY_STEP_CHECKS = {
    "puf_capital_gains_tail_boundary_topcode",
    "puf_capital_gains_tail_donor_concentration",
    "puf_capital_gains_tail_transfer_concentration",
}

#: The list Anthony approved on 10 and 11 December 2026 (task 2.7 · 4's
#: questions 2 and 3, the donor-side and the percentile-limit questions):
#: nine named checks and the copy step's three refusals.
APPROVED_CHECKS = {
    "us_base_prior_year_income",
    "us_base_retirement_distributions",
    "us_base_casualty_loss",
    "us_base_capital_gain_details",
    "us_base_qbi_inputs",
    "us_base_child_support",
    "us_base_disability_benefits",
    "us_base_energy_subsidy",
    "us_base_spm_independence_role",
    *COPY_STEP_CHECKS,
}
NAMED_CHECKS = APPROVED_CHECKS - COPY_STEP_CHECKS


@pytest.fixture
def base():
    return load_us_gate_tool("us_base")


def _sampled_args(**overrides):
    values = {
        "asec_sample_fraction": 0.05,
        "asec_sample_seed": 0,
        "seed": 0,
        "target_year": 2024,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _full_args(**overrides):
    values = {"asec_sample_fraction": None, "seed": 0, "target_year": 2024}
    values.update(overrides)
    return SimpleNamespace(**values)


def _failing(name: str = "stand_in") -> GateResult:
    return GateResult(name=name, passed=False, failures=(f"{name}: stand-in.",))


def _passing(name: str = "stand_in") -> GateResult:
    return GateResult(name=name, passed=True)


def test_the_list_holds_the_approved_checks(base) -> None:
    listed = set(base.US_BASE_SAMPLE_INFORMATIONAL_CHECKS)
    assert listed == APPROVED_CHECKS
    entries = {entry.id for entry in us_scoped_gate_manifest("us_base").gates}
    assert NAMED_CHECKS <= entries
    assert COPY_STEP_CHECKS.isdisjoint(entries)
    for reason in base.US_BASE_SAMPLE_INFORMATIONAL_CHECKS.values():
        assert isinstance(reason, str) and reason.endswith(".")


def test_a_full_build_fails_on_a_listed_check_and_records_nothing(base) -> None:
    checks = base._BaseSampleChecks.for_args(_full_args())
    assert checks.enabled is False
    assert checks.fails("us_base_casualty_loss", _failing()) is True
    assert checks.fails("us_base_casualty_loss", _passing()) is False
    assert checks.results() == {}


def test_hand_built_arguments_without_the_option_are_a_full_build(base) -> None:
    checks = base._BaseSampleChecks.for_args(SimpleNamespace(seed=0))
    assert checks.enabled is False
    assert checks.fails("us_base_child_support", _failing()) is True


def test_a_sampled_build_records_a_listed_check_instead_of_failing(base) -> None:
    checks = base._BaseSampleChecks.for_args(_sampled_args())
    assert checks.enabled is True
    assert checks.fails("us_base_casualty_loss", _failing("casualty_loss")) is False
    assert checks.fails("us_base_qbi_inputs", _passing("qbi_inputs")) is False
    assert checks.results() == {
        "us_base_casualty_loss": {
            "passed": False,
            "failures": ["casualty_loss: stand-in."],
            "reason": base.US_BASE_SAMPLE_INFORMATIONAL_CHECKS["us_base_casualty_loss"],
        },
        "us_base_qbi_inputs": {
            "passed": True,
            "failures": [],
            "reason": base.US_BASE_SAMPLE_INFORMATIONAL_CHECKS["us_base_qbi_inputs"],
        },
    }


def test_a_sampled_build_still_fails_on_an_unlisted_check(base) -> None:
    checks = base._BaseSampleChecks.for_args(_sampled_args())
    assert checks.fails("us_base_pregnancy", _failing()) is True
    assert checks.fails("us_base_wic_claim_post_clone", _passing()) is False
    assert checks.results() == {}


def test_enforced_returns_the_lines_that_still_fail(base) -> None:
    tail = base.TAIL_TRANSFER_CONCENTRATION_CHECK
    lines = ["non_sch_d_capital_gains: over the threshold and worsened."]
    full = base._BaseSampleChecks.for_args(_full_args())
    assert full.enforced(tail, lines) == lines
    sampled = base._BaseSampleChecks.for_args(_sampled_args())
    assert sampled.enforced(tail, lines) == []
    assert sampled.results()[tail]["passed"] is False
    assert sampled.results()[tail]["failures"] == lines
    assert sampled.enforced("us_base_pregnancy", lines) == lines


def test_a_check_recorded_twice_is_refused(base) -> None:
    checks = base._BaseSampleChecks.for_args(_sampled_args())
    checks.fails("us_base_child_support", _passing())
    with pytest.raises(RuntimeError, match="recorded twice"):
        checks.fails("us_base_child_support", _passing())


def test_an_unknown_check_name_is_refused_on_any_build(base) -> None:
    for args in (_full_args(), _sampled_args()):
        checks = base._BaseSampleChecks.for_args(args)
        with pytest.raises(ValueError, match="us_base_casualty_los"):
            checks.fails("us_base_casualty_los", _passing())


def test_the_checkpointed_payload_records_a_listed_check_on_a_sampled_build(
    base,
) -> None:
    checks = base._BaseSampleChecks.for_args(_sampled_args())
    payload = base._checked_gate_payload(
        _failing("spm_independence_role"),
        "SPM independence role signal gate failed before support cloning",
        check="us_base_spm_independence_role",
        sample_checks=checks,
    )
    assert payload["passed"] is False
    assert payload["failures"] == ["spm_independence_role: stand-in."]
    assert checks.results()["us_base_spm_independence_role"]["passed"] is False


def test_the_checkpointed_payload_fails_a_full_build_on_a_listed_check(base) -> None:
    checks = base._BaseSampleChecks.for_args(_full_args())
    with pytest.raises(SystemExit, match="SPM independence role signal gate failed"):
        base._checked_gate_payload(
            _failing(),
            "SPM independence role signal gate failed before support cloning",
            check="us_base_spm_independence_role",
            sample_checks=checks,
        )


def _stand_in_child_support(monkeypatch, base, result: GateResult) -> None:
    monkeypatch.setitem(
        vars(base), "with_us_child_support_inputs", lambda frame, **kwargs: frame
    )
    monkeypatch.setitem(
        vars(base), "us_child_support_signal_gate", lambda frame: result
    )


def test_a_sampled_post_qrf_step_records_its_listed_check_in_its_metadata(
    monkeypatch, base
) -> None:
    _stand_in_child_support(monkeypatch, base, _failing("child_support"))
    frame = object()
    after, metadata = base._post_qrf_frame_stage(
        "child_support_post_clone", _sampled_args(), frame, {}
    )
    assert after is frame
    assert metadata["signals"]["child_support_signal"]["passed"] is False
    assert metadata["sample_checks"] == {
        "us_base_child_support": {
            "passed": False,
            "failures": ["child_support: stand-in."],
            "reason": base.US_BASE_SAMPLE_INFORMATIONAL_CHECKS["us_base_child_support"],
        }
    }


def test_a_full_post_qrf_step_fails_on_the_same_check(monkeypatch, base) -> None:
    _stand_in_child_support(monkeypatch, base, _failing("child_support"))
    with pytest.raises(SystemExit, match="Child-support signal gate failed"):
        base._post_qrf_frame_stage(
            "child_support_post_clone", _full_args(), object(), {}
        )


def test_a_full_post_qrf_step_adds_no_metadata_key(monkeypatch, base) -> None:
    _stand_in_child_support(monkeypatch, base, _passing("child_support"))
    _, metadata = base._post_qrf_frame_stage(
        "child_support_post_clone", _full_args(), object(), {}
    )
    assert "sample_checks" not in metadata


def test_a_sampled_post_qrf_step_fails_on_an_unlisted_check(monkeypatch, base) -> None:
    monkeypatch.setitem(
        vars(base), "with_us_workers_compensation", lambda frame, **kwargs: frame
    )
    monkeypatch.setitem(
        vars(base),
        "us_workers_compensation_signal_gate",
        lambda frame: _failing("workers_compensation"),
    )
    with pytest.raises(SystemExit, match="Workers-compensation signal gate failed"):
        base._post_qrf_frame_stage(
            "workers_compensation_post_clone", _sampled_args(), object(), {}
        )


def test_the_summary_section_merges_every_steps_records(base) -> None:
    reasons = base.US_BASE_SAMPLE_INFORMATIONAL_CHECKS
    stage_metadata = {
        "pre_clone_enrichment": {
            "signals": {},
            "sample_checks": {
                "us_base_spm_independence_role": {
                    "passed": True,
                    "failures": [],
                    "reason": reasons["us_base_spm_independence_role"],
                }
            },
        },
        "child_support_post_clone": {
            "signals": {},
            "sample_checks": {
                "us_base_child_support": {
                    "passed": False,
                    "failures": ["child_support: stand-in."],
                    "reason": reasons["us_base_child_support"],
                }
            },
        },
        "workers_compensation_post_clone": {"signals": {}},
    }
    section = base._sample_checks_summary(_sampled_args(), stage_metadata)
    assert set(section) == {"rule", "checks", "failed", "not_run"}
    assert list(section["checks"]) == [
        "us_base_child_support",
        "us_base_spm_independence_role",
    ]
    assert section["failed"] == ["us_base_child_support"]
    assert section["not_run"] == sorted(
        APPROVED_CHECKS - {"us_base_child_support", "us_base_spm_independence_role"}
    )


def test_a_full_build_summary_gets_no_section(base) -> None:
    assert base._sample_checks_summary(_full_args(), {"final_export": {}}) is None


def test_the_single_process_section_matches_the_checkpointed_one(base) -> None:
    checks = base._BaseSampleChecks.for_args(_sampled_args())
    checks.fails("us_base_child_support", _failing("child_support"))
    stage_metadata = {"child_support_post_clone": checks.with_records({})}
    assert checks.section() == base._sample_checks_summary(
        _sampled_args(), stage_metadata
    )
    full = base._BaseSampleChecks.for_args(_full_args())
    assert full.section() is None
    assert full.with_records({"signals": {}}) == {"signals": {}}


def test_absorbed_records_join_the_section_and_repeats_are_refused(base) -> None:
    checks = base._BaseSampleChecks.for_args(_sampled_args())
    tail = base.TAIL_TRANSFER_CONCENTRATION_CHECK
    record = {"passed": False, "failures": ["stand-in."], "reason": "stand-in."}
    checks.absorb({tail: record})
    assert checks.section()["failed"] == [tail]
    with pytest.raises(RuntimeError, match="recorded twice"):
        checks.absorb({tail: record})
    with pytest.raises(ValueError, match="not_a_check"):
        checks.absorb({"not_a_check": record})


def test_two_steps_recording_one_check_are_refused(base) -> None:
    record = {"passed": True, "failures": [], "reason": "stand-in."}
    stage_metadata = {
        "qbi_reconciliation": {"sample_checks": {"us_base_qbi_inputs": record}},
        "prior_year_income_post_clone": {
            "sample_checks": {"us_base_qbi_inputs": record}
        },
    }
    with pytest.raises(ValueError, match="us_base_qbi_inputs"):
        base._sample_checks_summary(_sampled_args(), stage_metadata)


def test_the_shadow_names_the_sample_option_for_each_listed_entry(
    tmp_path, monkeypatch, base
) -> None:
    arm_us_tool_gate_shadows(monkeypatch)
    sampled = _sampled_args(
        allow_geography_ladder_gate_failures=False,
        out=tmp_path / "out",
        checkpoint_dir=None,
    )
    waivers = base._base_gate_shadow(sampled, tmp_path).finish(stopped_at="test")[
        "waivers"
    ]
    assert waivers == {
        entry: ["--asec-sample-fraction"] for entry in sorted(NAMED_CHECKS)
    }
    full = _full_args(
        allow_geography_ladder_gate_failures=False,
        out=tmp_path / "out",
        checkpoint_dir=None,
    )
    assert (
        base._base_gate_shadow(full, tmp_path).finish(stopped_at="test")["waivers"]
        == {}
    )


def _tail_manifest() -> dict[str, object]:
    return {
        "manifest_sha256": "payload-sha",
        "donor_records_sha256": "donor-sha",
        "assignment_sha256": "assignment-sha",
        "record_count": 2,
        "boundary": {"quantile": 0.995},
        "weight_domain": {"assigned_tail_weight": 4.0},
        "joint_vector_columns": ["short_term_capital_gains"],
        "joint_vector_policy": {"legs_scaled_independently": False},
        "clone": {"household_weight_difference": 0.0},
        "carrier_reconciliation": {"passed": True},
        "tail_distribution_receipts": {
            "donor": {},
            "frame_after_stage": {"positive_mass_five_x_target_exceeded": True},
        },
        "signed_leg_reconciliation": {"short_term_capital_gains": {}},
        "tail_concentration_gate": {"passed": True},
        "frame_after_stage_concentration_gate": {"passed": True},
    }


def _run_tail_step(base, monkeypatch, tmp_path, args, transfer):
    monkeypatch.setitem(vars(base), "transfer_puf_capital_gains_tail", transfer)
    monkeypatch.setitem(
        vars(base), "write_puf_capital_gains_tail_manifest", lambda *_: "file-sha"
    )
    args.out = tmp_path
    args.checkpoint_dir = None
    return base._capital_gains_tail_transfer_stage(args, object(), donor=object())


def test_a_sampled_tail_step_records_its_three_refusals(
    tmp_path, monkeypatch, base
) -> None:
    above_topcode = ["q99.5 boundary exceeds the measured ASEC recipient topcode."]
    concentrated = ["short_term_capital_gains: the top 100 donors hold too much."]
    worsened = ["long_term_capital_gains: over the threshold and worsened."]
    returned = []

    def transfer(frame, donor, *, seed, **recording):
        assert sorted(recording) == [
            "enforced_boundary_topcode_failures",
            "enforced_concentration_failures",
            "enforced_donor_concentration_failures",
        ]
        returned.append(recording["enforced_boundary_topcode_failures"](above_topcode))
        returned.append(
            recording["enforced_donor_concentration_failures"](concentrated)
        )
        returned.append(recording["enforced_concentration_failures"](worsened))
        return frame, _tail_manifest()

    _, metadata = _run_tail_step(base, monkeypatch, tmp_path, _sampled_args(), transfer)
    assert returned == [[], [], []]
    reasons = base.US_BASE_SAMPLE_INFORMATIONAL_CHECKS
    assert metadata["sample_checks"] == {
        "puf_capital_gains_tail_boundary_topcode": {
            "passed": False,
            "failures": above_topcode,
            "reason": reasons["puf_capital_gains_tail_boundary_topcode"],
        },
        "puf_capital_gains_tail_donor_concentration": {
            "passed": False,
            "failures": concentrated,
            "reason": reasons["puf_capital_gains_tail_donor_concentration"],
        },
        "puf_capital_gains_tail_transfer_concentration": {
            "passed": False,
            "failures": worsened,
            "reason": reasons["puf_capital_gains_tail_transfer_concentration"],
        },
    }


def test_a_full_tail_step_passes_no_recording_and_adds_no_key(
    tmp_path, monkeypatch, base
) -> None:
    def transfer(frame, donor, *, seed):
        return frame, _tail_manifest()

    _, metadata = _run_tail_step(base, monkeypatch, tmp_path, _full_args(), transfer)
    assert "sample_checks" not in metadata


def test_a_full_export_hands_on_the_tail_steps_metadata_itself(base) -> None:
    """Review round 1: a full build passes the tail step's own metadata to the
    E01000 reconciliation and the summary, not a copy of it."""

    full = {"record_count": 2}
    assert base._summary_tail_metadata(full) is full
    tail = base.TAIL_TRANSFER_CONCENTRATION_CHECK
    sampled = {"record_count": 2, "sample_checks": {tail: {"passed": True}}}
    assert base._summary_tail_metadata(sampled) == {"record_count": 2}
    assert "sample_checks" in sampled


def _call_name(node: ast.Call) -> str | None:
    function = node.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        return function.attr
    return None


def _literal(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _shadowed_entry(node: ast.AST | None) -> str | None:
    """The entry ID of a ``_shadow_frame_gate("<id>", ...)`` call, else None."""

    if isinstance(node, ast.Call) and _call_name(node) == "_shadow_frame_gate":
        return _literal(node.args[0]) if node.args else None
    return None


def test_every_site_of_a_listed_check_goes_through_the_recording(base) -> None:
    """Each listed check runs once in the single-process run and once in a
    checkpointed step; both sites must hand its verdict to the recording."""

    tree = ast.parse(us_gate_tool_path("us_base").read_text())
    named = NAMED_CHECKS
    gate_names: dict[str, str] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _shadowed_entry(node.value) in named
        ):
            gate_names[node.targets[0].id] = _shadowed_entry(node.value)
    evaluated: Counter[str] = Counter()
    recorded: Counter[str] = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        entry = _shadowed_entry(node)
        if entry in named:
            evaluated[entry] += 1
        name = _call_name(node)
        if name == "fails" and len(node.args) == 2:
            entry = _literal(node.args[0])
            gate = node.args[1]
            if (
                entry in named
                and isinstance(gate, ast.Name)
                and gate_names.get(gate.id) == entry
            ):
                recorded[entry] += 1
        if name == "_checked_gate_payload" and node.args:
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            entry = _shadowed_entry(node.args[0])
            if (
                entry in named
                and _literal(keywords.get("check")) == entry
                and "sample_checks" in keywords
            ):
                recorded[entry] += 1
    assert evaluated == Counter({entry: 2 for entry in named})
    assert recorded == evaluated
