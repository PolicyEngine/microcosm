"""Synthetic baseline child SSI qualification and its interface to take-up."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.child_disability import (
    solve_child_ssi_cutoff,
    us_child_disability_stage_spec,
    us_child_ssi_delivery,
    with_us_child_disability,
)
from microcosm.build.us_runtime.child_disability_donor import (
    SIPP_CHILD_DISABILITY_SOURCE_COLUMNS,
    build_sipp_2023_child_disability_donor,
    child_ssi_medical_severity_scores,
)
from microcosm.build.us_runtime.sipp_december_person_rows import (
    read_sipp_december_person_rows,
)
from microcosm.build.us_runtime.source_runtime import us_source_operation_handlers
from microcosm.build.us_runtime.ssi_take_up import (
    _band_prior,
    ssi_take_up_prior_basis_from_artifact,
    ssi_take_up_prior_basis_from_diagnostics,
    us_ssi_take_up_delivery_gate,
    us_ssi_take_up_gate,
    us_ssi_take_up_reporter_source_ids,
    with_us_ssi_take_up,
)
from microcosm.build.us_runtime.take_up_contract import load_take_up_contract
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_CRITERIA = "meets_ssi_disability_criteria"
_FLAG = "takes_up_ssi_if_eligible"
_TARGETS = {"under_18": 6.0, "18_64": 1.0, "65_plus": 1.0}
_SEED = 37
_YOUNG = ("EHEARING", "ESEEING", "EDDELAY")
_OLDER = (
    "EHEARING",
    "ESEEING",
    "ECOGNIT",
    "EAMBULAT",
    "ESELFCARE",
    "EPLAYDIF",
    "ESCHOOLWK",
)


def _donor() -> pd.DataFrame:
    # Exact-age cells identify each count without assuming a particular draw.
    rows = []
    for age, n in enumerate((3, 1, 0, 0, 1, 2, 2, 1, 0, 0, 0, 0, 0, 7), start=1):
        asked = _YOUNG if age <= 4 else _OLDER
        rows.append(
            {
                "SSUID": age,
                "MONTHCODE": 12,
                "THHLDSTATUS": 1,
                "TAGE": age,
                "ESEX": 1,
                "WPFINWGT": 1.0,
                **{item: 1 if i < n else 2 for i, item in enumerate(asked)},
            }
        )
    return pd.DataFrame(rows)


def _frame(*, infant_weight: float = 1.0) -> Frame:
    # Two copies per source, one unit of total weight. Many currently
    # ineligible 14-year-olds let us check both sides of the draw threshold.
    ages = np.repeat([*range(18), 40, 50, 65, 70, *([14] * 64)], 2)
    ids = np.arange(len(ages))
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_source_id": [f"id-{i // 2}" for i in ids],
            "person_support_channel": np.where(ids % 2, "puf_tax_detail", "asec"),
            "age": ages,
            "is_female": False,
            "SSI_VAL": np.where(np.isin(ages, [3, 13, 15]) & (ids % 2 == 0), 100, 0),
            _CRITERIA: np.isin(ages, [15, 16, 40, 50]),
            "is_disabled": ages == 50,
        }
    )
    tables = {"person": person}
    for group in US_SCHEMA.group_entities:
        person[f"person_{group}_id"] = ids
        tables[group] = pd.DataFrame({f"{group}_id": ids})
    weights = np.where(ages == 0, infant_weight, 1.0) * np.where(ids % 2, 0.25, 0.75)
    return Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.DESIGN)})


def _probe(frame):
    # 13 is an ineligible reporter. At 17 the existing criteria are false.
    age = frame.table("person")["age"]
    return np.where(age.isin([13, 14, 17]), 0.0, 100.0)


def _qualify(frame, *, seed=_SEED, prior_basis=None):
    return with_us_child_disability(
        frame,
        sipp_donor=_donor(),
        seed=seed,
        target=_TARGETS["under_18"],
        reporter_source_ids=us_ssi_take_up_reporter_source_ids(frame),
        probe_uncapped_ssi=_probe(frame),
        prior_basis=prior_basis,
    )


def _assign(frame, *, prior_basis=None, amounts=None):
    person = frame.table("person")
    # Stand in for the full December run after the probe criteria are gone.
    qualifies = person[_CRITERIA] | person["age"].ge(65)
    return with_us_ssi_take_up(
        frame,
        uncapped_ssi=np.where(qualifies, _probe(frame), 0)
        if amounts is None
        else amounts,
        seed=_SEED,
        targets=_TARGETS,
        prior_basis=prior_basis,
        under_18_current_frame=True,
    )


def test_source_handler_uses_the_same_baseline_inputs_as_the_builder():
    frame = _frame()
    result = run_source_stage(
        us_child_disability_stage_spec(),
        tables={"sipp_person": _donor()},
        config=SourceRuntimeConfig(
            seed=_SEED,
            extra={
                "frame": frame,
                "target": _TARGETS["under_18"],
                "probe_uncapped_ssi": _probe(frame),
                "reporter_source_ids": us_ssi_take_up_reporter_source_ids(frame),
            },
        ),
        operation_handlers=us_source_operation_handlers(),
    )
    expected, _ = _qualify(frame)
    pd.testing.assert_frame_equal(result, expected.table("person"))


def test_identity_includes_teen_reporters_and_only_eligible_nonreporters():
    _, diagnostics = _qualify(_frame())
    solution = diagnostics["reference"]
    assert solution["capacity"] == pytest.approx(6 / 0.707)
    assert solution["reporter_floor"] == 2  # ages 3 and 15
    assert solution["teen_nonreporters"] == 1  # age 16
    assert solution["required_child_nonreporters"] == pytest.approx(6 / 0.707 - 3)
    assert solution["available_child_nonreporters"] == 12
    assert solution["eligible_child_nonreporters"] == 6
    assert solution["eligible_child_nonreporters_without_difficulties"] == 0
    assert solution["eligible_under_18"] == 9
    assert solution["boundary_weight"] == 1


def _solve(*, weights=(2.0, 3.0, 1.0, 1.0), target=3.0):
    return solve_child_ssi_cutoff(
        age=np.array([4, 0, 15, 17]),
        severity=np.array([1.3, 2.1, 0, 0]),
        financial_eligible=np.ones(4, dtype=bool),
        weights=np.array(weights),
        reporter=np.array([False, False, False, True]),
        target=target,
        rate=0.5,
    )


def test_weighted_cutoff_crosses_within_one_record_and_allows_exact_exhaustion():
    solution = _solve()
    assert solution.required_child_nonreporters == 4
    assert solution.cutoff == 1.3
    assert solution.eligible_child_nonreporters == 5
    assert solution.eligible_under_18 - solution.capacity < solution.boundary_weight
    assert _solve(target=3.5).cutoff == 1.3
    assert _solve(target=2.5).cutoff == 2.1


def test_infeasible_capacity_and_excess_reporters_are_refused():
    with pytest.raises(ValueError, match="outside"):
        _solve(target=1)  # residual exactly zero
    with pytest.raises(ValueError, match="outside"):
        _solve(target=1, weights=(2, 3, 2, 1))  # negative residual
    with pytest.raises(ValueError, match="outside"):
        _solve(target=4)  # exceeds total pool
    with pytest.raises(ValueError, match="floor"):
        _solve(target=0.9)


def test_infeasible_sensitivity_is_never_silently_skipped():
    frame = _frame()
    # Capacity 15 can support 9 / .707 but not 9 / .573.
    with pytest.raises(ValueError, match="rate 0.573"):
        with_us_child_disability(
            frame,
            seed=_SEED,
            sipp_donor=_donor(),
            target=9,
            reporter_source_ids=us_ssi_take_up_reporter_source_ids(frame),
            probe_uncapped_ssi=_probe(frame),
        )


@pytest.mark.parametrize("bad", [np.nan, -1.0])
def test_invalid_weights_refused_in_solve_and_donor(bad):
    with pytest.raises(ValueError, match="weight"):
        _solve(weights=(bad, 3, 1, 1))
    donor = _donor()
    donor.loc[0, "WPFINWGT"] = bad
    with pytest.raises(ValueError, match="weight"):
        child_ssi_medical_severity_scores(_frame(), donor, seed=_SEED)


def test_battery_universes_infant_transport_and_shared_december_reader(tmp_path):
    donor = _donor()
    path = tmp_path / "synthetic.csv"
    pd.concat([donor, donor.assign(MONTHCODE=11)]).to_csv(path, sep="|", index=False)
    rows = read_sipp_december_person_rows(
        path, columns=SIPP_CHILD_DISABILITY_SOURCE_COLUMNS
    )
    scores = child_ssi_medical_severity_scores(
        _frame(), build_sipp_2023_child_disability_donor(rows), seed=_SEED
    )
    np.testing.assert_array_equal(
        np.floor(scores[:30:2]), [3, 3, 1, 0, 0, 1, 2, 2, 1, 0, 0, 0, 0, 0, 7]
    )
    np.testing.assert_array_equal(scores[::2], scores[1::2])
    assert scores[0] != scores[2]
    assert (scores[30:44] == 0).all()
    assert "age-1" in _qualify(_frame())[1]["age_zero_assumption"]


def test_missing_battery_and_out_of_universe_answers_are_refused():
    donor = _donor()
    with pytest.raises(ValueError, match="ESCHOOLWK"):
        child_ssi_medical_severity_scores(
            _frame(), donor.drop(columns="ESCHOOLWK"), seed=0
        )
    for age, item, code in ((4, "ECOGNIT", 2), (5, "EDDELAY", 1), (14, "ESEEING", 9)):
        invalid = donor.copy()
        invalid.loc[invalid.TAGE == age, item] = code
        with pytest.raises(ValueError, match=item):
            child_ssi_medical_severity_scores(_frame(), invalid, seed=0)


def test_weighted_draws_use_exact_sex_and_ignore_receipt_and_income():
    frame = _frame()
    donor = _donor()
    # For males age 14, one quarter of donor mass has zero difficulties.
    male = donor.loc[donor.TAGE == 14].assign(WPFINWGT=3.0)
    zero = male.assign(**dict.fromkeys(_OLDER, 2), WPFINWGT=1.0)
    donor = pd.concat(
        [donor[donor.TAGE < 14], male, zero, zero.assign(ESEX=2)], ignore_index=True
    )
    person = frame.table("person")
    ids = person["person_source_id"].to_numpy()
    mask = person.age.eq(14).to_numpy()
    draws = stable_identity_uniforms(
        ids[mask], seed=_SEED, salt="child_disability:donor"
    )
    scores = child_ssi_medical_severity_scores(frame, donor, seed=_SEED)
    np.testing.assert_array_equal(np.floor(scores[mask]), np.where(draws < 0.25, 0, 7))
    female = frame.with_columns("person", is_female=mask)
    other = child_ssi_medical_severity_scores(female, donor, seed=_SEED)
    assert (other[mask] < 1).all()
    changed = frame.with_columns(
        "person", SSI_VAL=900, ssi_reported=900, employment_income=500
    )
    for receipt in (1, 2):
        altered = donor.iloc[::-1].assign(
            RSSI_MNYN=receipt, RSSI_YRYN=receipt, TPTOTINC=9_000
        )
        np.testing.assert_array_equal(
            scores, child_ssi_medical_severity_scores(changed, altered, seed=_SEED)
        )


def test_reference_attribute_is_stable_and_applies_beyond_financial_pool():
    frame = _frame()
    before = frame.table("person")
    qualified, diagnostics = _qualify(frame)
    after = qualified.table("person")
    scores = child_ssi_medical_severity_scores(frame, _donor(), seed=_SEED)
    child = before.age.lt(15).to_numpy()
    reporters = before.age.isin([3, 13]).to_numpy()
    expected = reporters | (scores >= diagnostics["reference"]["cutoff"])
    np.testing.assert_array_equal(after.loc[child, _CRITERIA], expected[child])
    assert after.loc[after.age.isin([0, 3, 13, 14]), _CRITERIA].all()
    pd.testing.assert_frame_equal(before.loc[~child], after.loc[~child])
    pd.testing.assert_series_equal(before.is_disabled, after.is_disabled)
    repeated, second = _qualify(frame)
    assert diagnostics == second
    pd.testing.assert_frame_equal(after, repeated.table("person"))
    first_take_up, _ = _assign(qualified)
    second_take_up, _ = _assign(repeated)
    pd.testing.assert_series_equal(
        first_take_up.table("person")[_FLAG], second_take_up.table("person")[_FLAG]
    )
    assert not before.loc[child, _CRITERIA].any()


def test_ordinary_take_up_draw_uses_floor_corrected_prior_even_for_new_eligibles():
    frame, diagnostics = _qualify(_frame())
    # The solve sizes the medical cutoff for T/r with the probe's floor.
    reference = diagnostics["reference"]
    assert reference["capacity"] == pytest.approx(6 / 0.707)
    assert reference["nonreporter_prior"] == pytest.approx((6 - 2) / (6 / 0.707 - 2))
    assigned, measurement = _assign(frame)
    assert us_ssi_take_up_gate(measurement, targets=_TARGETS).passed
    # The draw uses the capacity measured on the assignment pass, so the
    # expected count stays at T when that pass differs from the probe.
    child_band = measurement["age_bands"][0]
    p = (6 - 2) / (9 - 2)
    assert child_band["candidate_capacity"] == 9
    assert child_band["prior_basis_candidate_capacity"] == 9
    assert child_band["assignment_prior"] == pytest.approx(p)
    assert child_band["prior_recomputed_from_current_weights"] == pytest.approx(p)
    assert 2 + p * (9 - 2) == pytest.approx(6)
    children = assigned.table("person").query("age < 18")
    draw = stable_identity_uniforms(
        children.person_source_id.to_numpy(), seed=_SEED, salt=_FLAG
    )
    expected = children.age.isin([3, 13, 15]).to_numpy() | (draw < p)
    np.testing.assert_array_equal(children[_FLAG], expected)
    newly_eligible = children.age.eq(14).to_numpy()
    assert (newly_eligible & (draw >= p) & (draw < 0.707)).any()
    assert children.loc[newly_eligible, _FLAG].nunique() == 2


def test_naive_rate_would_overshoot_review_example_by_39027():
    target, floor, rate = 1_001_922, 133_199.4635042685, 0.707
    capacity = target / rate
    p = _band_prior(target, capacity, floor)
    assert floor + p * (capacity - floor) == pytest.approx(target)
    assert floor + rate * (capacity - floor) - target == pytest.approx(39_027, abs=1)


def test_stale_child_artifact_replaced_without_changing_adult_retry_or_chain_guard():
    frame = _frame(infant_weight=4.0)
    baseline, diagnostics = _qualify(frame)
    _, legacy = _assign(baseline)
    legacy.update(schema_version=3, measurement_phase="release_final")
    legacy["age_bands"][0].update(candidate_capacity=1, reporter_candidate_floor=0)
    legacy["age_bands"][1].update(candidate_capacity=4, reporter_candidate_floor=0)
    basis = ssi_take_up_prior_basis_from_artifact(
        legacy, targets=_TARGETS, source_sha256="a" * 64
    )
    solved, retry = _qualify(frame, prior_basis=basis)
    assert retry["weight_basis"] == "current_frame"
    assert retry["replaced_under_18_basis"]["candidate_capacity"] == 1
    assert retry["reference"] == diagnostics["reference"]
    assert retry["reference"]["cutoff"] >= 2  # the infant now supplies four units
    assert _qualify(_frame())[1]["reference"]["cutoff"] < 2
    _, assigned = _assign(solved, prior_basis=basis)
    actual = ssi_take_up_prior_basis_from_diagnostics(assigned)
    assert actual.band("18_64") == basis.band("18_64")
    assert actual.band("65_plus") == basis.band("65_plus")
    # The artifact's under-18 capacity of 1 is not used: the band is measured
    # on the assignment pass.
    child_band = assigned["age_bands"][0]
    assert actual.band("under_18").candidate_capacity == pytest.approx(
        child_band["candidate_capacity"]
    )
    assert actual.band("under_18").candidate_capacity > _TARGETS["under_18"]
    assert actual.band("under_18").reporter_candidate_floor == 2
    # A band left at or below its target is refused, not given the
    # reporter-share fallback.
    person = solved.table("person")
    starved = np.where(person["age"].lt(18) & ~person["age"].isin([3, 15]), 0.0, 100.0)
    with pytest.raises(ValueError, match="not above"):
        _assign(solved, prior_basis=basis, amounts=starved)
    assigned["measurement_phase"] = "release_final"
    with pytest.raises(ValueError, match="chaining"):
        ssi_take_up_prior_basis_from_artifact(
            assigned, targets=_TARGETS, source_sha256="b" * 64
        )


def test_research_rate_exception_is_sourced_and_scoped_to_children():
    programs = load_take_up_contract().program_map()
    owners = {
        key
        for key, program in programs.items()
        if "research_rate_exception" in program.raw.get("calibration", {})
    }
    assert owners == {_FLAG}
    exception = programs[_FLAG].raw["calibration"]["research_rate_exception"]
    assert exception["age_band"] == "under_18"
    assert exception["reference_rate"] == 0.707
    assert exception["sensitivity_rate"] == 0.573
    assert exception["authorization"] == "Max's ruling on microcosm#509, 2026-12-16"
    assert "2019 Medicaid" in exception["population"]
    assert "10.1086/739783" in exception["source"]
    assert "upper bound" in exception["interpretation"]
    assert "Appendix Table 4" in exception["sensitivity_source"]


def test_sensitivity_solved_and_recorded_without_overwriting_reference_flags():
    frame, diagnostics = _qualify(_frame())
    json.dumps(diagnostics, allow_nan=False)
    solution = diagnostics["sensitivity"]
    assert solution["rate"] == 0.573
    assert solution["cutoff"] < diagnostics["reference"]["cutoff"]
    assert solution["capacity"] == pytest.approx(6 / 0.573)
    assert solution["required_child_nonreporters"] == pytest.approx(6 / 0.573 - 3)
    assert solution["nonreporter_prior"] == pytest.approx(4 / (6 / 0.573 - 2))
    assert solution["eligible_child_nonreporters"] == 8
    assert solution["eligible_child_nonreporters_without_difficulties"] == 1
    assert solution["eligible_under_18"] == 11
    person = frame.table("person")
    scores = child_ssi_medical_severity_scores(frame, _donor(), seed=_SEED)
    extra = (scores >= solution["cutoff"]) & (
        scores < diagnostics["reference"]["cutoff"]
    )
    extra &= person.age.lt(15).to_numpy() & ~person.age.isin([3, 13]).to_numpy()
    assert extra.any()
    assert not person.loc[extra, _CRITERIA].any()


def test_independent_two_difficulty_check_and_delivered_capacity():
    frame, diagnostics = _qualify(_frame())
    # Four eligible nonreporters with 2+ difficulties plus F=2 and A=1.
    assert diagnostics["fixed_cutoff"] == {
        "minimum_difficulties": 2,
        "capacity": 7,
        "implied_rate": 6 / 7,
        "outside_57_77": True,
    }
    person = frame.table("person")
    amounts = np.where(person[_CRITERIA], _probe(frame), 0)
    assert us_child_ssi_delivery(frame, uncapped_ssi=amounts, target=6) == {
        "capacity": 9,
        "implied_rate": 6 / 9,
        "outside_57_77": False,
    }
    delivered = _frame(infant_weight=4).with_columns(
        "person", **{_CRITERIA: person[_CRITERIA]}
    )
    result = us_child_ssi_delivery(delivered, uncapped_ssi=amounts, target=6)
    assert result == {"capacity": 12, "implied_rate": 0.5, "outside_57_77": True}
    empty = us_child_ssi_delivery(frame, uncapped_ssi=np.zeros(len(person)), target=6)
    assert empty["implied_rate"] is None and empty["outside_57_77"]


def test_child_fence_survives_and_adult_delivery_is_checked_separately():
    delivered = {
        "schema_version": 4,
        "measurement_phase": "release_final",
        "age_bands": [
            {
                "age_band": band,
                "selected_recipient_weight": 0 if band == "under_18" else target,
            }
            for band, target in _TARGETS.items()
        ],
    }
    gate = us_ssi_take_up_delivery_gate(delivered, targets=_TARGETS)
    assert gate.passed
    assert gate.details["enforced_band_keys"] == ["18_64", "65_plus"]
    (fenced,) = gate.details["fenced_bands"]
    assert fenced["age_band"] == "under_18"
    assert (
        "child_disability" in fenced["fence"] and "release weights" in fenced["fence"]
    )
    delivered["age_bands"][1]["selected_recipient_weight"] = 0.0
    assert not us_ssi_take_up_delivery_gate(delivered, targets=_TARGETS).passed
