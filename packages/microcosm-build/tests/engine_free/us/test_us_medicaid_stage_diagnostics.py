"""Synthetic engine responses for the pre-calibration Medicaid comparison."""

import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.us_medicaid_stage_diagnostics import (
    acs_medicaid_diagnostics,
    compare_medicaid_stage,
    medicaid_pass,
    national_medicaid_diagnostics,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_TAKE_UP_VARIABLE as FLAG,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights


def _frame(weights=(2.5, 3.5), *, donor=False):
    # Caretaker and child in each household. Only the second child has other coverage.
    hh = [91001, 91002] + ([91003] if donor else [])
    ids = np.arange(83001, 83005 + int(donor))
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": [hh[0], hh[0], hh[1], hh[1]] + hh[2:],
            "age": [40, 6, 37, 4] + ([25] if donor else []),
            "other_coverage": [False, False, False, True] + ([False] if donor else []),
            FLAG: [True, False, True, False] + ([True] if donor else []),
            spine_column("person"): [ACS_2024_1YR_SPINE] * 4
            + [ASEC_PUF_DONOR_SPINE] * int(donor),
        }
    )
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": hh, "state_fips": 6}),
    }
    for entity in US_SCHEMA.entities:
        if entity not in tables:
            person[f"person_{entity}_id"] = ids
            tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.array(weights, dtype=float), WeightKind.CALIBRATED)},
    )


def _targets(count=7.0):
    return pd.DataFrame(
        {
            "state_fips": ["06"],
            "target": [count],
            "source_record_id": [
                "cms_medicaid.month2024_12.state_enrollment.ca.total_medicaid_enrollment"
            ],
        }
    )


def _fresh(view):
    assert view.table("person")[FLAG].tolist() == [True, False, True, False]
    assert view.table("person")["person_household_id"].tolist() == [
        91001,
        91001,
        91002,
        91002,
    ]
    return medicaid_pass(
        view, np.array([False, True, True, True]), np.array([False, False, True, False])
    ).iloc[::-1]


def test_caretaker_loss_control_and_initial_shortfall():
    frame = _frame()
    frame = frame.with_columns("person", **{FLAG: True})
    before = medicaid_pass(frame, np.ones(4, dtype=bool))
    frame = frame.with_columns("person", **{FLAG: [True, False, True, False]})
    original = frame.table("person").copy()
    result = national_medicaid_diagnostics(
        frame, before.iloc[[2, 0, 3, 1]], state_targets=_targets(), evaluate=_fresh
    )
    row = result["states"][0]
    assert row["state_fips"] == "06"
    assert row["assigned"] == 6
    assert row["delivered"] == 3.5
    assert row["loss"] == 2.5
    assert row["delivered_without_flag"] == 0
    assert row["delivered_while_ineligible"] == 0
    assert row["gain"] == 0
    assert row["assigned_minus_target"] == -1
    assert row["delivered_minus_target"] == -3.5
    assert row["eligible_before"] == 12
    assert row["eligible_after"] == 9.5
    pd.testing.assert_frame_equal(frame.table("person"), original)
    serialized = json.dumps(result, allow_nan=False)
    for token in ("83001", "91001", "person_id", "household_id"):
        assert token not in serialized


def test_stale_enrollment_exposes_distinct_flag_and_eligibility_disagreements():
    frame = _frame()
    before = medicaid_pass(frame, np.ones(4, dtype=bool))

    def stale(view):
        # The first caretaker lost eligibility. Both children have False
        # flags, and the second child also fails fresh eligibility.
        return medicaid_pass(
            view,
            np.array([False, True, True, False]),
            np.array([True, False, True, True]),
        ).iloc[::-1]

    result = national_medicaid_diagnostics(
        frame, before, evaluate=stale, state_targets=_targets()
    )
    row = result["states"][0]
    assert result["evaluation_basis"]["eligible_before"] == "national"
    assert row["delivered"] == 9.5
    assert row["delivered_without_flag"] == 3.5
    assert row["delivered_while_ineligible"] == 6
    assert row["gain"] == 3.5


def test_population_scaling_uses_all_people_and_preserves_substitution():
    frame = _frame()
    before = medicaid_pass(frame, np.ones(4, dtype=bool))
    targets = _targets()
    targets["source_record_id"] = (
        "cms_medicaid.month2024_11.state_enrollment.ca.total_medicaid_enrollment.medicaid_enrollment_substitution"
    )
    population = pd.DataFrame({"state_fips": [6], "population": [24]})
    substitution = {
        "state_fips": "06",
        "substituted_for_source_period": "2024-12",
        "substitute_source_period": "2024-11",
        "substitute_value": 7.0,
        "applied": True,
        "stale": False,
    }
    result = national_medicaid_diagnostics(
        frame,
        before,
        state_targets=targets,
        state_population_targets=population,
        substitutions=[{**substitution, "person_id": 83001}],
        evaluate=_fresh,
    )
    row = result["states"][0]
    assert result["route"] == "national"
    assert result["medicaid_enrollment_substitutions"] == [substitution]
    assert row["source_record_id"] == targets["source_record_id"][0]
    assert row["population_scale_factor"] == 2
    assert row["assigned"] == 12
    assert row["delivered"] == 7
    assert row["loss"] == 5
    assert row["delivered_minus_target"] == 0
    assert frame.resolve_weights("person").values.tolist() == [2.5, 2.5, 3.5, 3.5]
    assert before["person_weight"].tolist() == [2.5, 2.5, 3.5, 3.5]
    assert population.to_dict("records") == [{"state_fips": 6, "population": 24}]


@pytest.mark.parametrize("second_weight", [2.5, 4.5])
def test_loss_and_gain_do_not_cancel_in_the_breakdown(second_weight):
    frame = _frame((2.5, second_weight))
    before = medicaid_pass(frame, np.array([True, True, False, True]))
    result = national_medicaid_diagnostics(
        frame,
        before,
        state_targets=_targets(0),
        evaluate=_fresh,
        state_population_targets=pd.DataFrame(columns=["state_fips", "population"]),
    )
    row = result["states"][0]
    assert row["loss"] == row["assigned_minus_target"] == 2.5
    assert row["gain"] == row["delivered_minus_target"] == second_weight
    assert row["assigned_minus_delivered"] == 2.5 - second_weight
    assert row["target"] == 0
    assert row["coverage"] == "complete"


@pytest.mark.parametrize("target", [10.0, 2.0])
def test_actual_acs_stage_keeps_fixed_donor_evidence_separate(target):
    from microcosm.build.us_runtime.acs_local_ssi_medicaid_take_up import (
        with_acs_local_ssi_medicaid_take_up,
    )
    from microcosm.build.us_runtime.take_up_engine_view import take_up_engine_view
    from test_support.microcosm_build.us_local_gate_thresholds import (
        with_declared_thresholds,
    )

    # The stage reads its SSI band tolerance from the materialize entry of
    # us/checks.json, its only source (microcosm#1585 item 11).
    stage = with_declared_thresholds(
        with_acs_local_ssi_medicaid_take_up,
        "us_local_ssi_medicaid_take_up_materialize",
    )
    frame = _frame((2.5, 3.5, 4), donor=True)
    person = frame.table("person")
    person["SPORDER"] = [1, 2, 1, 2, 1]
    person["ssi_reported"] = 0.0
    person["HINS4"] = 2
    person["takes_up_ssi_if_eligible"] = False
    # Preserve both caretakers and the second child's stored False flag.
    person[FLAG] = [True, None, True, False, True]
    frame = frame.replace_tables(person=person)
    frame = frame.with_columns("household", SERIALNO=["mock-a", "mock-b", "mock-donor"])
    passes = []

    def prepass(mask, columns):
        # The step hands a person mask and the columns to set; the view is
        # built from them as the release tool builds it. Only missing flags
        # default to True in the pre-pass.
        view = take_up_engine_view(frame, mask, columns, entity="person")
        expected = {83001: True, 83002: True, 83003: True, 83004: False, 83005: True}
        rows = view.table("person")
        assert rows[FLAG].tolist() == rows["person_id"].map(expected).tolist()
        values = np.ones(len(view.table("person")), dtype=bool)
        passes.append(medicaid_pass(view, values))
        return pd.Series(values, index=rows["person_id"].to_numpy())

    def no_ssi(mask, _columns):
        return pd.Series(0.0, index=frame.table("person")["person_id"][mask].to_numpy())

    targets = _targets(target)
    assigned, receipt = stage(
        frame,
        seed=14,
        ssi_band_targets={"under_18": 1, "18_64": 1, "65_plus": 1},
        medicaid_state_targets=targets,
        uncapped_ssi=no_ssi,
        medicaid_eligibility=prepass,
    )
    assert len(passes) == 2
    before = pd.concat(passes, ignore_index=True)
    assert assigned.table("person")[FLAG].tolist() == [True, False, True, False, True]

    def fresh(view):
        assert view.table("person")[FLAG].tolist() == [True, False, True, False, True]
        # The donor also loses enrollment in this explicit synthetic response.
        return medicaid_pass(
            view,
            np.array([False, True, True, True, False]),
            np.array([False, False, True, False, False]),
        )

    result = acs_medicaid_diagnostics(
        assigned,
        before,
        receipt=receipt,
        state_targets=targets,
        evaluate=fresh,
    )
    assert result["route"] == "acs_local"
    assert result["evaluation_basis"]["eligible_before"] == "donor_and_acs_separate"
    assert (
        result["evaluation_basis"]["eligible_after_and_enrolled"]
        == "donor_and_acs_pooled"
    )
    with pytest.raises(ValueError, match="ACS substitutions"):
        compare_medicaid_stage(
            assigned,
            before,
            fresh(assigned),
            state_targets=targets,
            acs_receipt=receipt,
            substitutions=[{"applied": True}],
        )
    row = result["states"][0]
    assert row["target"] == max(target - 4, 0)
    assert row["assigned"] == 6
    assert row["delivered"] == 3.5
    assert row["loss"] == 2.5
    assert row["delivered_minus_target"] == 3.5 - row["target"]
    assert row["donor_assigned"] == 4
    assert row["donor_delivered"] == 0
    assert row["donor_delivered_without_flag"] == 0
    assert row["pooled"]["delivered_while_ineligible"] == 0
    assert row["pooled_with_fixed_donors"] == 7.5
    assert row["pooled"]["target"] == target
    assert row["pooled"]["assigned"] == 10
    assert row["pooled"]["delivered"] == 3.5
    assert row["pooled"]["loss"] == 6.5
    assert row["pooled"]["delivered_minus_target"] == 3.5 - target
    receipt["medicaid"]["state_targets"][0]["donor_enrolled_weight"] += 1
    with pytest.raises(ValueError, match="receipt"):
        acs_medicaid_diagnostics(
            assigned, before, receipt=receipt, state_targets=targets, evaluate=fresh
        )


def test_missing_target_and_missing_people_have_no_fabricated_gap():
    frame = _frame()
    frame = frame.with_columns("household", state_fips=[6, 36])
    before = medicaid_pass(frame, np.ones(4, dtype=bool))
    targets = pd.concat([_targets(), pd.DataFrame([{"state_fips": "48", "target": 1}])])
    result = national_medicaid_diagnostics(
        frame, before, state_targets=targets, evaluate=_fresh
    )
    ca, ny, tx = result["states"]
    assert ca["state_fips"] == "06" and ca["loss"] == 2.5
    assert ny["coverage"] == "missing_target"
    assert ny["delivered"] == 3.5
    assert ny["target"] is ny["delivered_minus_target"] is None
    assert tx["coverage"] == "no_people"
    assert tx["target"] == 1
    assert tx["delivered_without_flag"] is tx["delivered_while_ineligible"] is None
    assert tx["delivered"] is tx["delivered_minus_target"] is None


@pytest.mark.parametrize(
    "bad,reason",
    [
        ({"person_id": None}, "ambiguous person_id"),
        ({"person_id": 83001}, "Duplicate person_id"),
        ({"person_id": 99999}, "cover the same people"),
        ({"person_household_id": 91002}, "changed between passes"),
        ({"state_fips": 36}, "changed between passes"),
        ({"state_fips": None}, "state_fips contains missing"),
        ({"person_weight": -1}, "finite nonnegative"),
        ({"person_weight": 8}, "changed between passes"),
        ({"person_weight": np.inf}, "finite nonnegative"),
        ({"person_weight": np.nan}, "finite nonnegative"),
        ({"is_medicaid_eligible": None}, "invalid Medicaid boolean"),
        ({"is_medicaid_eligible": "False"}, "invalid Medicaid boolean"),
        ({"is_medicaid_eligible": 2}, "invalid Medicaid boolean"),
    ],
)
@pytest.mark.parametrize("pass_name", ["before", "after"])
def test_refuse_invalid_or_misaligned_pass(bad, reason, pass_name):
    frame = _frame()
    before = medicaid_pass(frame, np.ones(4, dtype=bool))
    after = _fresh(frame)
    data = before if pass_name == "before" else after
    for key, value in bad.items():
        data[key] = data[key].astype(object)
        data.loc[1, key] = value
    with pytest.raises(ValueError, match=reason):
        national_medicaid_diagnostics(
            frame, before, state_targets=_targets(), evaluate=lambda _: after
        )


@pytest.mark.parametrize(
    "corrupt,reason",
    [
        (lambda table: table.drop(columns="person_id"), "unique columns"),
        (lambda table: table.drop(columns="medicaid_enrolled"), "unique columns"),
        (
            lambda table: table.assign(medicaid_enrolled=np.nan),
            "invalid Medicaid boolean",
        ),
        (
            lambda table: table.assign(medicaid_enrolled="False"),
            "invalid Medicaid boolean",
        ),
        (lambda table: table.iloc[1:], "cover the same people"),
        (lambda table: pd.concat([table, table.iloc[[0]]]), "Duplicate person_id"),
        (
            lambda table: pd.concat([table, table[["person_id"]]], axis=1),
            "unique columns",
        ),
    ],
)
def test_require_complete_unambiguous_engine_output(corrupt, reason):
    frame = _frame()
    before = medicaid_pass(frame, np.ones(4, dtype=bool))
    with pytest.raises(ValueError, match=reason):
        national_medicaid_diagnostics(
            frame,
            before,
            state_targets=_targets(),
            evaluate=lambda view: corrupt(_fresh(view)),
        )


@pytest.mark.parametrize(
    "targets,reason",
    [
        (
            pd.DataFrame({"state_fips": [6, "06"], "target": [1, 1]}),
            "single record per state",
        ),
        (
            pd.DataFrame({"state_fips": [None], "target": [1]}),
            "state_fips contains missing",
        ),
        (_targets(-1), "finite nonnegative"),
        (_targets(np.inf), "finite nonnegative"),
        (_targets(np.nan), "finite nonnegative"),
    ],
)
def test_refuse_ambiguous_or_invalid_targets(targets, reason):
    frame = _frame()
    with pytest.raises(ValueError, match=reason):
        national_medicaid_diagnostics(
            frame,
            medicaid_pass(frame, np.ones(4, dtype=bool)),
            state_targets=targets,
            evaluate=_fresh,
        )


@settings(max_examples=30, deadline=None)
@given(
    st.lists(st.booleans(), min_size=4, max_size=4),
    st.lists(st.booleans(), min_size=4, max_size=4),
    st.tuples(st.integers(0, 1000), st.integers(1, 1000)),
    st.permutations([0, 1, 2, 3]),
)
def test_identity_alignment_and_conservation(eligible, enrolled, weights, order):
    frame = _frame(weights)
    before = medicaid_pass(frame, np.array(eligible))
    # Explicit enrolled outcomes can disagree with the assigned flags.
    after = medicaid_pass(frame, np.ones(4, dtype=bool), np.array(enrolled))
    targets = _targets()
    expected = compare_medicaid_stage(frame, before, after, state_targets=targets)
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = tables["person"].iloc[order].reset_index(drop=True)
    shuffled = Frame(tables, US_SCHEMA, {"household": frame.weights_for("household")})
    actual = compare_medicaid_stage(
        shuffled, before.iloc[order[::-1]], after, state_targets=targets
    )
    assert expected == actual
    row = actual["states"][0]
    assigned = [eligible[0], False, eligible[2], False]
    assert row["assigned"] == sum(weights[i // 2] for i in range(4) if assigned[i])
    assert row["delivered"] == sum(weights[i // 2] for i in range(4) if enrolled[i])
    assert row["delivered_without_flag"] == sum(
        weights[i // 2] for i in (1, 3) if enrolled[i]
    )
    assert row["delivered_while_ineligible"] == 0
    assert row["loss"] - row["gain"] == row["assigned"] - row["delivered"]


def test_national_stage_matches_scaled_assignment_and_isolates_engine_edits():
    from microcosm.build.us_runtime.medicaid_take_up import (
        US_MEDICAID_TAKE_UP_ANCHOR,
        with_us_medicaid_take_up,
    )

    frame = _frame()
    frame = frame.with_columns(
        "person", **{US_MEDICAID_TAKE_UP_ANCHOR: [True, False, True, False]}
    )
    eligible = np.ones(4, dtype=bool)
    before = medicaid_pass(frame, eligible)
    targets = _targets(12.0)
    population = pd.DataFrame({"state_fips": ["06"], "population": [24.0]})
    assigned, diagnostics = with_us_medicaid_take_up(
        frame,
        is_medicaid_eligible=eligible,
        state_fips=frame.broadcast("state_fips").to_numpy(),
        state_targets=targets,
        state_population_targets=population,
        seed=14,
    )

    def evaluate(view):
        view = view.replace_tables(
            person=view.table("person").drop(columns=["other_coverage"])
        )
        return _fresh(view)

    result = national_medicaid_diagnostics(
        assigned,
        before,
        evaluate=evaluate,
        state_targets=targets,
        state_population_targets=population,
    )
    assert (
        result["states"][0]["assigned"] == diagnostics["states"][0]["enrolled_weight"]
    )
    assert result["weights_basis"] == diagnostics["weights_basis"]
    assert "other_coverage" in assigned.table("person")


@pytest.mark.parametrize(
    "column", ["person_id", "person_household_id", "state_fips", "person_weight"]
)
def test_refuse_missing_key_columns(column):
    frame = _frame()
    before = medicaid_pass(frame, np.ones(4, dtype=bool)).drop(columns=column)
    with pytest.raises(ValueError, match="unique columns"):
        national_medicaid_diagnostics(
            frame, before, state_targets=_targets(), evaluate=_fresh
        )


def test_refuse_partial_or_unkeyed_engine_pass():
    frame = _frame()
    with pytest.raises(ValueError, match="one is_medicaid_eligible result"):
        medicaid_pass(frame, np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="invalid Medicaid boolean"):
        medicaid_pass(frame, np.ones(4, dtype=bool), np.full(4, np.nan))
    with pytest.raises(ValueError, match="one is_medicaid_eligible result"):
        medicaid_pass(frame, pd.Series([True] * 4, index=[3, 2, 1, 0]))


def test_small_loss_survives_subtraction_of_large_enrollment_totals():
    frame = _frame((0.1, 1e9))
    before = medicaid_pass(frame, np.ones(4, dtype=bool))
    row = compare_medicaid_stage(
        frame, before, _fresh(frame), state_targets=_targets()
    )["states"][0]
    assert row["loss"] == 0.1
    assert row["gain"] == 0
    assert row["assigned_minus_delivered"] == pytest.approx(0.1)


def test_refuse_mixed_origin_household():
    frame = _frame()
    person = frame.table("person")
    person.loc[0, spine_column("person")] = ASEC_PUF_DONOR_SPINE
    frame = frame.replace_tables(person=person)
    before = medicaid_pass(frame, np.ones(4, dtype=bool))
    with pytest.raises(ValueError, match="whole ACS households"):
        compare_medicaid_stage(
            frame, before, _fresh(frame), state_targets=_targets(), acs_receipt={}
        )


def test_national_builder_reports_fresh_delivery(monkeypatch):
    from tools import build_us_fiscal_refresh_release as fiscal
    from tools import us_medicaid_evaluation as evaluation

    assigned = _frame()
    initial = assigned.with_columns("person", **{FLAG: True})
    monkeypatch.setattr(fiscal, "_medicaid_source_target_table", lambda _: _targets())
    monkeypatch.setattr(
        fiscal, "_state_population_target_table", lambda _: pd.DataFrame()
    )
    monkeypatch.setattr(
        fiscal, "_medicaid_person_eligibility", lambda *a, **kw: np.ones(4, dtype=bool)
    )
    monkeypatch.setattr(
        fiscal, "with_us_medicaid_take_up", lambda *a, **kw: (assigned, {})
    )

    def evaluate(view, *, route, batch_size):
        assert (route, batch_size) == ("national", 1)
        assert view.person[FLAG].tolist() == [True, False, True, False]
        return np.array([0, 1, 1, 1]), np.array([0, 0, 1, 0])

    monkeypatch.setattr(evaluation, "evaluate_assigned_medicaid", evaluate)
    result, stage = fiscal._with_medicaid_take_up_outputs(
        initial, (), seed=1, maximum_microsim_batch_size=1
    )
    assert result is assigned
    release = fiscal._attach_medicaid_stage_time_diagnostics({"states": []}, stage)
    (row,) = release["stage_time"]["pre_calibration_delivery"]["states"]
    assert row["assigned"] == 6.0000
    assert row["loss"] == 2.5000
    assert row["delivered_minus_target"] == -3.5000
