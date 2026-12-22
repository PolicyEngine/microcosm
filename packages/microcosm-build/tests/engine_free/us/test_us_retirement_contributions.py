"""ASEC retirement-contribution restoration and PUF-half QRF treatment."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.retirement_contributions as module
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime.puf_support import clone_us_frame_for_puf_support
from microcosm.build.us_runtime.retirement_contributions import (
    US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS,
    derive_us_retirement_contributions_from_manifest,
    us_retirement_contributions_signal_gate,
    us_retirement_contributions_stage_spec,
    us_retirement_contributions_summary,
    with_us_retirement_contribution_inputs,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

IRA = "traditional_ira_contributions_desired"
PENSION = "self_employed_pension_contributions_desired"
WORKPLACE = [
    "traditional_401k_contributions_desired",
    "roth_401k_contributions_desired",
]
ROTH_IRA = "roth_ira_contributions_desired"


def _person_source() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_household_id": np.asarray([10, 20, 30, 40], dtype="int64"),
            "person_tax_unit_id": np.asarray([100, 200, 300, 400], dtype="int64"),
            "person_spm_unit_id": np.asarray([1_000, 2_000, 3_000, 4_000]),
            "person_family_id": np.asarray([10_000, 20_000, 30_000, 40_000]),
            "person_marital_unit_id": np.asarray([100_000, 200_000, 300_000, 400_000]),
            # Wage-only, self-employment-only, both, and neither.
            "RETCB_VAL": [1.0, 1.0, 1.0, 1.0],
            "WSAL_VAL": [50_000.0, 0.0, 50_000.0, 0.0],
            "SEMP_VAL": [0.0, 30_000.0, 30_000.0, 0.0],
            "employment_income_before_lsr": [50_000.0, 0.0, 50_000.0, 0.0],
            "self_employment_income_before_lsr": [0.0, 30_000.0, 30_000.0, 0.0],
            "age": [35, 45, 55, 25],
            "is_female": [False, True, False, True],
            "has_esi": [True, False, True, False],
            "tax_unit_role_input": ["HEAD", "HEAD", "HEAD", "HEAD"],
            "social_security_retirement": [0.0, 0.0, 2_000.0, 0.0],
            "social_security_disability": [0.0, 0.0, 0.0, 0.0],
            "social_security_dependents": [0.0, 0.0, 0.0, 0.0],
            "social_security_survivors": [0.0, 0.0, 0.0, 0.0],
        }
    )


def _frame(*, joint: bool = False) -> Frame:
    person = _person_source()
    if joint:
        # The first household files jointly and has one dependent.
        person["tax_unit_role_input"] = ["HEAD", "SPOUSE", "DEPENDENT", "HEAD"]
        for group in US_SCHEMA.group_entities:
            link = US_SCHEMA.membership_column(group)
            end = 1 if group == "marital_unit" else 2
            person.loc[:end, link] = person.loc[0, link]
    tables = {
        entity: pd.DataFrame(
            {f"{entity}_id": person[US_SCHEMA.membership_column(entity)].unique()}
        )
        for entity in US_SCHEMA.group_entities
    }
    tables["person"] = person
    tables["tax_unit"]["filing_status_input"] = (
        ["JOINT", "SINGLE"] if joint else ["SINGLE"] * 4
    )
    weights = np.array([4.0, 10.0]) if joint else np.ones(4)
    return Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.DESIGN)})


def _derive(frame: pd.DataFrame) -> pd.DataFrame:
    operation = next(
        operation
        for operation in us_retirement_contributions_stage_spec().operations
        if operation.kind == "derive_retirement_contributions"
    )
    return derive_us_retirement_contributions_from_manifest(frame, operation, None)


def _stacked_frame() -> Frame:
    direct = with_us_retirement_contribution_inputs(
        _frame(),
        seed=0,
        time_period=2024,
    )
    stacked = clone_us_frame_for_puf_support(direct)
    person = stacked.table("person")
    source_record = np.tile(np.arange(4, dtype=np.int64), 2)
    person["person_spine_source_id"] = source_record
    person["person_support_channel"] = np.where(
        source_record < 2,
        "asec",
        "acs",
    )
    acs = person["person_support_channel"].eq("acs")
    person.loc[acs, ["RETCB_VAL", "WSAL_VAL", "SEMP_VAL"]] = np.nan
    return stacked.replace_tables(person=person)


def test_stage_manifest_pins_sources_operations_and_five_desired_leaves() -> None:
    spec = us_retirement_contributions_stage_spec()

    assert spec.stage == "retirement_contributions"
    assert spec.grain == "person"
    assert tuple(spec.outputs) == US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
    assert [operation.kind for operation in spec.operations] == [
        "read_table",
        "derive_retirement_contributions",
        "impute_retirement_contributions_to_puf_support",
    ]
    assert spec.operations[2].parameters["puf_owned_columns"] == [IRA, PENSION]
    derive = spec.operations[1]
    assert derive.parameters == {
        "se_pension_share": 0.046,
        "dc_share_of_remainder": 0.908,
        "roth_dc_share": 0.15,
        "traditional_ira_share": 0.392,
    }


def test_direct_split_matches_archived_wage_and_self_employment_cases() -> None:
    result = _derive(_person_source())

    np.testing.assert_allclose(
        result[list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)].to_numpy(),
        np.asarray(
            [
                [0.7718, 0.1362, 0.036064, 0.055936, 0.0],
                [0.0, 0.0, 0.373968, 0.580032, 0.046],
                [0.7362972, 0.1299348, 0.034405056, 0.053362944, 0.046],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        rtol=0,
        atol=1e-12,
    )


def test_direct_split_fails_closed_without_measured_asec_source() -> None:
    with pytest.raises(SourceRuntimeError, match="RETCB_VAL"):
        _derive(_person_source().drop(columns=["RETCB_VAL"]))


@pytest.mark.parametrize(
    ("bad_value", "message"),
    [(np.nan, "nonfinite"), (-1.0, "negative")],
)
def test_direct_split_rejects_invalid_measured_totals(
    bad_value: float,
    message: str,
) -> None:
    person = _person_source()
    person.loc[0, "RETCB_VAL"] = bad_value

    with pytest.raises(SourceRuntimeError, match=message):
        _derive(person)


def test_with_inputs_materializes_signal_and_preserves_reported_total() -> None:
    result = with_us_retirement_contribution_inputs(
        _frame(),
        seed=0,
        time_period=2024,
    )

    gate = us_retirement_contributions_signal_gate(result)
    assert gate.passed, gate.failures
    person = result.table("person")
    allocated = person[list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)].sum(axis=1)
    np.testing.assert_allclose(allocated.iloc[:3], person["RETCB_VAL"].iloc[:3])
    assert allocated.iloc[3] == 0.0


def test_stacked_gate_validates_physical_source_and_reconciles_direct_role() -> None:
    stacked = _stacked_frame()

    gate = us_retirement_contributions_signal_gate(stacked)

    assert gate.passed, gate.failures
    assert gate.details["source_rows"] == 4
    assert gate.details["source_reconciliation_rows"] == 2
    assert gate.details["allocation_mismatch_rows"] == 0

    person = stacked.table("person")
    asec_puf_role = person["person_support_channel"].eq("asec") & person[
        "person_support_clone_index"
    ].eq(1)
    person.loc[person.index[asec_puf_role][0], "RETCB_VAL"] = np.nan
    stacked = stacked.replace_tables(person=person)
    with pytest.raises(SourceRuntimeError, match="RETCB_VAL"):
        us_retirement_contributions_summary(stacked)


def _tax_draw(*, joint: bool = False) -> Frame:
    direct = with_us_retirement_contribution_inputs(
        _frame(joint=joint), seed=7, time_period=2024
    )
    expanded = clone_us_frame_for_puf_support(direct)
    person = expanded.table("person")
    copies = person["person_support_clone_index"].gt(0)
    person.loc[copies, IRA] = [0.0, 50.25, 0.0, -0.0]
    person.loc[copies, PENSION] = [20.5, 22.0, -0.0, 0.0]
    return expanded.replace_tables(person=person)


def test_imputation_waits_for_copies_and_refuses_unknown_ownership() -> None:
    operation = us_retirement_contributions_stage_spec().operations[2]
    impute = module.impute_us_retirement_contributions_to_puf_support_from_manifest
    person = _person_source()
    pd.testing.assert_frame_equal(impute(person, operation, None), person)
    parameters = dict(operation.parameters)
    del parameters["puf_owned_columns"]
    for invalid, message in (
        (parameters, "puf_owned_columns"),
        ({**parameters, "puf_owned_columns": [IRA, ROTH_IRA]}, "puf_owned_columns"),
        ({**operation.parameters, "unknown": []}, "unknown"),
    ):
        bad = replace(operation, parameters=invalid)
        with pytest.raises(SourceRuntimeError, match=message):
            impute(person, bad, None)


@pytest.mark.parametrize("column", [IRA, PENSION])
@pytest.mark.parametrize("bad", ["absent", np.nan, np.inf, -1.0, "all zero"])
def test_invalid_tax_draw_stops_before_prediction(column, bad, monkeypatch) -> None:
    frame = _tax_draw()
    person = frame.table("person")
    copies = person["person_support_clone_index"].gt(0)
    if bad == "absent":
        person = person.drop(columns=column)
    elif bad == "all zero":
        person.loc[copies, column] = 0.0
    else:
        person.loc[person.index[copies][-1], column] = bad
    monkeypatch.setattr(module, "QRF", lambda **kwargs: pytest.fail("fit started"))
    with pytest.raises(SourceRuntimeError, match=column):
        with_us_retirement_contribution_inputs(
            frame.replace_tables(person=person), seed=7, time_period=2024
        )


@pytest.fixture
def qrf(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    class FakeFitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            calls["test"] = test.copy()
            return pd.DataFrame(
                {
                    column: np.full(len(test), index + 1.0)
                    for index, column in enumerate(
                        US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
                    )
                },
                index=test.index,
            )

    class FakeQRF:
        def __init__(self, **kwargs: object) -> None:
            calls["init"] = kwargs

        def fit(
            self,
            training: pd.DataFrame,
            predictors: list[str],
            targets: list[str],
            *,
            weights: np.ndarray,
        ) -> FakeFitted:
            calls["training"] = training.copy()
            calls["predictors"] = predictors
            calls["targets"] = targets
            calls["weights"] = weights.copy()
            return FakeFitted()

    monkeypatch.setattr(module, "QRF", FakeQRF)
    return calls


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_copies_keep_deduction_bytes_and_survey_keeps_its_split(qrf, dtype) -> None:
    frame = _tax_draw()
    before = frame.table("person").astype({IRA: dtype, PENSION: dtype})
    frame = frame.replace_tables(person=before)
    result = with_us_retirement_contribution_inputs(frame, seed=7, time_period=2024)
    assert qrf["init"] == {"n_estimators": 100, "seed": 7}
    assert len(qrf["training"]) == len(qrf["test"]) == 4
    assert qrf["targets"] == list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)

    after = result.table("person")
    copies = before["person_support_clone_index"].gt(0)
    pd.testing.assert_frame_equal(
        after.loc[~copies], before.loc[~copies], check_exact=True
    )
    for column in (IRA, PENSION):
        original = before.loc[copies, column].to_numpy()
        kept = after.loc[copies, column].to_numpy()
        assert kept.dtype == original.dtype
        assert kept.tobytes() == original.tobytes()
    # The first copy has a pension despite zero Schedule C income. Only
    # the two wage earners without an IRA deduction keep workplace draws.
    assert after.loc[copies, PENSION].iloc[0] == 20.5
    np.testing.assert_array_equal(
        after.loc[copies, [*WORKPLACE, ROTH_IRA]].to_numpy(),
        [[1, 2, 4], [0, 0, 4], [1, 2, 4], [0, 0, 4]],
    )
    assert us_retirement_contributions_summary(result)["workplace_removals"] == {
        "people": 0,
        "weighted_dollars": 0.0,
    }


@pytest.mark.parametrize("holder", [0, 1])
def test_ira_clears_both_filers_workplace_draws_and_counts_removed_dollars(
    qrf, holder
) -> None:
    frame = _tax_draw(joint=True)
    person = frame.table("person")
    copies = person["person_support_clone_index"].gt(0)
    person.loc[copies, "employment_income_before_lsr"] = 1.0
    person.loc[copies, IRA] = 0.0
    person.loc[person.index[copies][holder], IRA] = 50.0
    person.loc[copies, PENSION] = [30.0, 20.0, 0.0, 1.0]
    result = with_us_retirement_contribution_inputs(
        frame.replace_tables(person=person), seed=7, time_period=2024
    )
    after = result.table("person")
    np.testing.assert_array_equal(
        after.loc[copies, [*WORKPLACE, ROTH_IRA]].to_numpy(),
        [[0, 0, 4], [0, 0, 4], [1, 2, 4], [1, 2, 4]],
    )
    pd.testing.assert_frame_equal(
        after.loc[copies, [IRA, PENSION]],
        person.loc[copies, [IRA, PENSION]],
        check_exact=True,
    )
    # Each copy has half the original weight. Each filer loses both plans.
    assert us_retirement_contributions_signal_gate(result).details[
        "workplace_removals"
    ] == {
        "people": 2,
        "weighted_dollars": 2 * (1 + 2) * (4 / 2),
    }


def test_later_copies_keep_the_primary_tax_draw(qrf) -> None:
    frame = _tax_draw()
    person = frame.table("person")
    person["person_spine_source_id"] = person["person_source_id"]
    person["person_support_channel"] = "asec"
    person.loc[[6, 7], "person_support_clone_index"] = [2, 3]
    for column in ("person_source_id", "person_spine_source_id", IRA, PENSION):
        person.loc[[6, 7], column] = person.loc[5, column]
    result = with_us_retirement_contribution_inputs(
        frame.replace_tables(person=person), seed=7, time_period=2024
    ).table("person")
    for column in (IRA, PENSION):
        assert result.loc[[5, 6, 7], column].to_numpy().tobytes() == (
            person.loc[[5], column].to_numpy().tobytes() * 3
        )
    assert (result.loc[[6, 7], WORKPLACE] == 0).all().all()


def test_signal_gate_rejects_a_default_leaf() -> None:
    result = with_us_retirement_contribution_inputs(
        _frame(),
        seed=0,
        time_period=2024,
    )
    result = result.with_columns("person", roth_ira_contributions_desired=0.0)

    gate = us_retirement_contributions_signal_gate(result)

    assert not gate.passed
    assert any("roth_ira_contributions_desired" in failure for failure in gate.failures)
