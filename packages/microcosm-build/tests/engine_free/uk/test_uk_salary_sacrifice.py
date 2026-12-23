from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.country_spec import load_country_spec
from microcosm.build.source_manifest import SourceOperationSpec
from microcosm.build.uk_runtime import salary_sacrifice
from microcosm.build.uk_runtime.cgt_structure import HOUSEHOLD_IS_CGT_CLONE
from microcosm.build.uk_runtime.cgt_support import HOUSEHOLD_IS_CGT_SUPPORT_COPY
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.household_lineage import GEOGRAPHIC_FOLD_EVIDENCE
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.salary_sacrifice import (
    BONUS_SACRIFICE_OUTPUT,
    BONUS_SACRIFICE_SOURCE,
    SALSAC_MOVE_PAY_SHARE_CAP,
    SALSAC_OUTPUT,
    SALSAC_PRE_CONVERSION_PAY_COLUMN,
    SALSAC_RATE_CAP,
    SALSAC_STAGE_TARGET,
    UKSalarySacrificeStageTransform,
    _assert_bonus_sacrifice_anchor,
    _assert_salary_sacrifice_stage_parameters,
    bonus_sacrifice_excess,
    convert_bonuses_to_bonus_sacrifice,
    draw_spi_bonuses,
    impute_salary_sacrifice,
    load_bonus_sacrifice_anchor,
    load_salary_sacrifice_anchor,
)
from test_support.microcosm_build.frame_contents import (
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.step_table_sharing import (
    SharingStep,
    check_input_unchanged_and_receipts_carried,
    check_no_fragmentation_warning,
    check_recorded_contents,
    check_result_shares_unchanged_columns,
    on_this_machine,
)
from test_support.microcosm_build.uk_clone_first_frames import (
    GEOGRAPHIC_RADIX,
    clone_first_frame,
)
from test_support.microcosm_build.uk_geographic_clones import with_geographic_clones


class _Fitted:
    value = 0.0

    def predict_from_uniforms(
        self, predictors: pd.DataFrame, *, quantiles, sign_uniforms
    ) -> pd.DataFrame:
        # The stage keys each person's uniforms on their own id.
        for uniforms in (quantiles[SALSAC_OUTPUT], sign_uniforms[SALSAC_OUTPUT]):
            assert uniforms.shape == (len(predictors),)
        return pd.DataFrame({SALSAC_OUTPUT: self.value}, index=predictors.index)

    def gate_outcomes(self) -> dict[str, str]:
        return {SALSAC_OUTPUT: "cross_fitted"}


class _FakeQRF:
    training_frames: list[pd.DataFrame] = []

    def __init__(self, *, n_estimators: int, seed: int, gate_calibration: str) -> None:
        assert n_estimators == 100
        assert seed == 42
        assert gate_calibration == "cross_fitted"

    def fit(self, frame, predictors, targets, *, weights, groups):
        assert predictors == ["age", "employment_income"]
        assert targets == [SALSAC_OUTPUT]
        assert weights == "_fit_weight"
        # One household key per training person, for the gate's folds.
        assert len(groups) == len(frame)
        self.training_frames.append(frame.copy())
        return _Fitted()


def _frame(
    *,
    asked,
    salary_sacrifice_values,
    employee_pension,
    channels=None,
    clones=None,
    donors=None,
    weights=None,
    employment_income=None,
    bonus=None,
    dependent_child=None,
):
    n = len(asked)
    ids = np.arange(1, n + 1, dtype="int64")
    channels = channels or ["frs"] * n
    clones = clones or [False] * n
    donors = donors or [False] * n
    dependent_child = dependent_child or [False] * n
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_benunit_id": ids,
            "person_household_id": ids,
            "age": np.linspace(25, 55, n),
            "employment_income": (
                np.full(n, 30_000.0)
                if employment_income is None
                else np.asarray(employment_income, dtype=float)
            ),
            "salary_sacrifice_asked": asked,
            SALSAC_OUTPUT: salary_sacrifice_values,
            "employee_pension_contributions": employee_pension,
            BONUS_SACRIFICE_SOURCE: np.zeros(n) if bonus is None else bonus,
            "is_hbai_dependent_child": dependent_child,
        }
    )
    household = pd.DataFrame(
        {
            "household_id": ids,
            "household_source_id": ids,
            "source_household_id": ids,
            "household_support_channel": channels,
            # The copy steps' ordinals beside their flags, as on the spine.
            "household_support_clone_index": np.where(
                np.asarray(channels) == "spi", 1, 0
            ),
            HOUSEHOLD_IS_CGT_CLONE: clones,
            HOUSEHOLD_IS_CGT_SUPPORT_COPY: donors,
            "cgt_support_copy_index": np.asarray(donors, dtype=np.int64),
        }
    )
    return uk_national_frame(
        person=person,
        benunit=pd.DataFrame({"benunit_id": ids}),
        household=household,
        household_weights=np.ones(n) if weights is None else weights,
        time_period="2024",
    )


@lru_cache
def _stage():
    return load_country_spec("uk").sources.stage_map()["salary_sacrifice"]


def _drift(operation_index: int, parameter: str):
    stage = _stage()
    operations = list(stage.operations)
    operation = operations[operation_index]
    operations[operation_index] = SourceOperationSpec(
        operation.kind,
        {**operation.parameters, parameter: "__drift__"},
    )
    return replace(stage, operations=tuple(operations))


def test_qrf_preserves_asked_rows_and_excludes_nonbase_training_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeQRF.training_frames = []
    _Fitted.value = -25.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(
        asked=[1, 1, 1, 1, 0],
        salary_sacrifice_values=[10.0, 20.0, 30.0, 40.0, 0.0],
        employee_pension=[0.0] * 5,
        channels=["frs", "spi", "frs", "frs", "spi"],
        clones=[False, False, True, False, False],
        donors=[False, False, False, True, False],
    )

    result = impute_salary_sacrifice(frame)

    assert len(_FakeQRF.training_frames) == 1
    assert _FakeQRF.training_frames[0].index.tolist() == [0]
    assert result.frame.table("person")[SALSAC_OUTPUT].tolist() == [
        10.0,
        20.0,
        30.0,
        40.0,
        0.0,
    ]
    assert result.training_rows == 1
    assert result.prediction_rows == 1


def test_qrf_predicts_only_for_people_not_asked_who_are_paid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given people not asked the question, with and without employment
    # income, one of them carrying a stale amount.
    _FakeQRF.training_frames = []
    _Fitted.value = 900.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(
        asked=[1, 1, 0, 0, 0],
        salary_sacrifice_values=[10.0, 20.0, 0.0, 0.0, 55.0],
        employee_pension=[0.0] * 5,
        employment_income=[30_000.0, 0.0, 25_000.0, 0.0, 0.0],
        weights=np.asarray([1.0, 1.0, 1.0, 2.0, 3.0]),
    )

    result = impute_salary_sacrifice(frame)

    # Then the paid person not asked is predicted for and the unpaid ones are
    # zero. The asked person without pay reported 20: a sacrifice comes out of
    # pay, so it is limited to none (uk-data#518).
    assert result.frame.table("person")[SALSAC_OUTPUT].tolist() == [
        10.0,
        0.0,
        900.0,
        0.0,
        0.0,
    ]
    assert result.prediction_rows == 1
    assert result.limited_to_pay_rows == 1
    assert result.limited_to_pay_mass == 1.0
    assert result.limited_to_pay_amount == 20.0
    assert result.not_asked_without_pay_rows == 2
    assert result.not_asked_without_pay_mass == 5.0
    qrf = result.evidence()["qrf"]
    assert qrf["not_asked_without_pay_rows"] == 2
    assert qrf["not_asked_without_pay_mass"] == 5.0
    assert "employment_income > 0" in qrf["target_population"]
    assert qrf["limited_to_pay_rows"] == 1
    assert qrf["limited_to_pay_amount"] == 20.0
    assert "employment_income" in qrf["amount_limit"]
    # The headcount the conversion tops up starts from true users only: the
    # asked person without pay is no longer one of them.
    assert result.pre_headcount == 2.0


def test_a_dependent_child_with_pay_takes_no_predicted_sacrifice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given an asked adult, and an adult and a dependent child who were not
    # asked, both paid: the child's pay is CHILD.CHEARNS
    # (PolicyEngine/microcosm#1663).
    _FakeQRF.training_frames = []
    _Fitted.value = 900.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(
        asked=[1, 0, 0],
        salary_sacrifice_values=[10.0, 0.0, 0.0],
        employee_pension=[0.0] * 3,
        employment_income=[30_000.0, 3_000.0, 3_000.0],
        dependent_child=[False, False, True],
        weights=np.asarray([1.0, 1.0, 4.0]),
    )

    result = impute_salary_sacrifice(frame)

    # Then the forest predicts for the adult alone, and the child sacrifices
    # none of their pay (Vahid's final review of PolicyEngine/microcosm#1663).
    assert result.frame.table("person")[SALSAC_OUTPUT].tolist() == [10.0, 900.0, 0.0]
    assert result.prediction_rows == 1
    assert result.not_asked_dependent_child_rows == 1
    assert result.not_asked_dependent_child_mass == 4.0
    qrf = result.evidence()["qrf"]
    assert qrf["not_asked_dependent_child_rows"] == 1
    assert qrf["not_asked_dependent_child_mass"] == 4.0
    assert "is_hbai_dependent_child" in qrf["target_population"]
    # The headcount the conversion tops up counts the two adults alone.
    assert result.pre_headcount == 2.0


def test_the_stage_needs_every_persons_dependent_child_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(
        asked=[1, 0], salary_sacrifice_values=[0.0, 0.0], employee_pension=[0.0, 0.0]
    )

    def rebuilt(person: pd.DataFrame):
        return uk_national_frame(
            person=person,
            benunit=frame.table("benunit"),
            household=frame.table("household"),
            household_weights=frame.weights_for("household").values,
            time_period="2024",
        )

    person = frame.table("person")
    with pytest.raises(ValueError, match="is_hbai_dependent_child"):
        impute_salary_sacrifice(rebuilt(person.drop(columns="is_hbai_dependent_child")))
    with pytest.raises(ValueError, match="is_hbai_dependent_child"):
        impute_salary_sacrifice(rebuilt(person.assign(is_hbai_dependent_child=[0, 2])))


def test_qrf_trains_only_on_asked_respondents_with_pay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A respondent without pay shows nothing about what paid people sacrifice."""

    _FakeQRF.training_frames = []
    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(
        asked=[1, 1, 1, 0],
        salary_sacrifice_values=[10.0, 0.0, 30.0, 0.0],
        employee_pension=[0.0] * 4,
        employment_income=[30_000.0, 0.0, 20_000.0, 25_000.0],
    )

    result = impute_salary_sacrifice(frame)

    assert _FakeQRF.training_frames[0].index.tolist() == [0, 2]
    assert result.training_rows == 2


def test_the_forest_needs_an_asked_respondent_with_pay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(
        asked=[1, 0],
        salary_sacrifice_values=[0.0, 0.0],
        employee_pension=[0.0, 0.0],
        employment_income=[0.0, 25_000.0],
    )

    with pytest.raises(ValueError, match="no eligible asked FRS rows with pay"):
        impute_salary_sacrifice(frame)


def test_every_amount_is_limited_to_the_pay_that_remains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reported and predicted amounts alike, on FRS and SPI-channel rows.

    An SPI-channel row keeps its FRS twin's answer beside pay redrawn from the
    SPI, so its reported amount can sit above its pay.
    """

    _FakeQRF.training_frames = []
    _Fitted.value = 900.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(
        asked=[1, 1, 0, 0, 1],
        salary_sacrifice_values=[4_000.0, 4_000.0, 0.0, 0.0, 250.0],
        employee_pension=[0.0] * 5,
        employment_income=[30_000.0, 1_500.0, 500.0, 25_000.0, 250.0],
        channels=["frs", "spi", "frs", "spi", "frs"],
        weights=np.asarray([1.0, 2.0, 3.0, 4.0, 5.0]),
    )

    result = impute_salary_sacrifice(frame)
    person = result.frame.table("person")

    # The SPI-channel respondent's 4,000 against pay of 1,500 and the
    # prediction of 900 against pay of 500 are limited; an amount equal to pay
    # stays.
    assert person[SALSAC_OUTPUT].tolist() == [4_000.0, 1_500.0, 500.0, 900.0, 250.0]
    assert (person[SALSAC_OUTPUT] <= person["employment_income"]).all()
    assert result.limited_to_pay_rows == 2
    assert result.limited_to_pay_mass == 5.0
    assert result.limited_to_pay_amount == 2_500.0 + 400.0


def test_conversion_moves_a_contribution_within_half_the_pay_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    n_donors = 100
    frame = _frame(
        asked=[1, *([0] * n_donors)],
        salary_sacrifice_values=[0.0] * (n_donors + 1),
        employee_pension=[0.0, *np.linspace(100.0, 1_000.0, n_donors)],
        weights=[1.0, *([100_000.0] * n_donors)],
    )

    result = impute_salary_sacrifice(frame)
    person = result.frame.table("person")
    converted = person[SALSAC_OUTPUT] > 0.0

    assert result.rate == SALSAC_RATE_CAP
    assert result.cap_bound is True
    assert 0 < result.converted_rows < n_donors
    assert (person.loc[converted, "employee_pension_contributions"] == 0.0).all()
    assert result.moved_amount == pytest.approx(
        person.loc[converted, SALSAC_OUTPUT].sum()
    )
    # Sacrificed pay leaves employment_income (microcosm#1069 c9); records the
    # stage does not convert keep their reported pay.
    np.testing.assert_allclose(
        person.loc[converted, "employment_income"],
        30_000.0 - person.loc[converted, SALSAC_OUTPUT],
    )
    assert (person.loc[~converted, "employment_income"] == 30_000.0).all()
    # The converted record's pay before the conversion stays on the carrier,
    # zero for everyone else, so the rewrite reverses exactly (microcosm#1063).
    assert (person.loc[converted, SALSAC_PRE_CONVERSION_PAY_COLUMN] == 30_000.0).all()
    assert (person.loc[~converted, SALSAC_PRE_CONVERSION_PAY_COLUMN] == 0.0).all()
    assert SALSAC_PRE_CONVERSION_PAY_COLUMN in (
        UKSalarySacrificeStageTransform.output_columns()
    )
    evidence = result.evidence()["headcount_receipt"]
    assert evidence["target"] == SALSAC_STAGE_TARGET
    assert evidence["converted_rows"] == result.converted_rows
    assert evidence["pre_conversion_pay_column"] == SALSAC_PRE_CONVERSION_PAY_COLUMN
    # No contribution here is above half the pay, so none is split.
    assert evidence["move_pay_share_cap"] == SALSAC_MOVE_PAY_SHARE_CAP
    assert evidence["pay_share_capped_rows"] == 0
    assert evidence["retained_employee_amount"] == 0.0


def test_conversion_moves_at_most_half_the_pay_and_keeps_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sacrifice never exceeds the pay that remains (uk-data#518).

    The whole contribution used to move, and pay was floored at zero, which
    left a converted record with a sacrifice and no pay.
    """

    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    n_donors = 100
    pay = np.asarray([30_000.0, *([1_000.0] * n_donors)])
    # Contributions from 100 to 1,000: above half the pay from 500 up, and at
    # most the whole pay, where the spine caps a net-pay contribution
    # (uk_runtime.pension_coherence).
    contributions = np.asarray([0.0, *np.linspace(100.0, 1_000.0, n_donors)])
    frame = _frame(
        asked=[1, *([0] * n_donors)],
        salary_sacrifice_values=[0.0] * (n_donors + 1),
        employee_pension=contributions,
        employment_income=pay,
        weights=[1.0, *([100_000.0] * n_donors)],
    )

    result = impute_salary_sacrifice(frame)
    person = result.frame.table("person")
    converted = (person[SALSAC_PRE_CONVERSION_PAY_COLUMN] > 0.0).to_numpy()

    assert 0 < result.converted_rows < n_donors
    moved = person.loc[converted, SALSAC_OUTPUT].to_numpy()
    np.testing.assert_array_equal(
        moved, np.minimum(contributions[converted], 0.5 * pay[converted])
    )
    # Pay falls by the amount moved, so pay plus sacrifice is the carrier and
    # the sacrifice is within the pay that remains.
    np.testing.assert_array_equal(
        person.loc[converted, "employment_income"].to_numpy() + moved,
        person.loc[converted, SALSAC_PRE_CONVERSION_PAY_COLUMN].to_numpy(),
    )
    assert (person[SALSAC_OUTPUT] <= person["employment_income"]).all()
    assert (person.loc[converted, "employment_income"] > 0.0).all()
    # What does not move stays an employee contribution, so the two columns
    # still add up to the contribution.
    np.testing.assert_allclose(
        person["employee_pension_contributions"].to_numpy()
        + np.where(converted, person[SALSAC_OUTPUT].to_numpy(), 0.0),
        contributions,
    )
    capped = converted & (contributions > 0.5 * pay)
    assert capped.any() and (converted & ~capped).any()
    assert result.pay_share_capped_rows == int(capped.sum())
    assert result.moved_amount == pytest.approx(moved.sum())
    assert result.retained_employee_amount == pytest.approx(
        (contributions[capped] - 0.5 * pay[capped]).sum()
    )


_AMOUNTS = st.sampled_from(
    [0.0, 0.01, 250.0, 499.99, 500.0, 1_000.0, 2_500.0, 40_000.0]
)


@settings(max_examples=60, deadline=None)
@given(
    rows=st.lists(
        st.tuples(
            st.booleans(),  # asked
            _AMOUNTS,  # reported salary sacrifice
            _AMOUNTS,  # employee pension contribution
            _AMOUNTS,  # pay
            st.sampled_from(["frs", "spi"]),
        ),
        min_size=1,
        max_size=12,
    ),
    predicted=_AMOUNTS,
)
def test_no_amount_exceeds_pay_and_nothing_is_lost(rows, predicted) -> None:
    """Whatever is reported, predicted or converted, the sacrifice is within pay.

    The invariants of uk-data#518's rule: a sacrifice is at most the pay that
    remains and nil without pay; a converted record's pay and sacrifice add up
    to its pay before; and a contribution is moved or kept, never dropped.
    """

    # One asked, paid FRS respondent always leads, so the forest has a row.
    rows = [(True, 0.0, 0.0, 30_000.0, "frs"), *rows]
    asked = [1 if row[0] else 0 for row in rows]
    reported = np.asarray([row[1] if row[0] else 0.0 for row in rows])
    pay = np.asarray([row[3] for row in rows])
    # The spine caps net-pay contributions at pay before this stage
    # (uk_runtime.pension_coherence), so the stage only ever sees them there.
    contributions = np.minimum(np.asarray([row[2] for row in rows]), pay)
    frame = _frame(
        asked=asked,
        salary_sacrifice_values=reported,
        employee_pension=contributions,
        employment_income=pay,
        channels=[row[4] for row in rows],
        weights=np.full(len(rows), 1_000_000.0),
    )
    original_qrf, original_value = salary_sacrifice.QRF, _Fitted.value
    salary_sacrifice.QRF, _Fitted.value = _FakeQRF, predicted
    try:
        result = impute_salary_sacrifice(frame)
    finally:
        salary_sacrifice.QRF, _Fitted.value = original_qrf, original_value
    person = result.frame.table("person")
    sacrifice = person[SALSAC_OUTPUT].to_numpy()
    pay_after = person["employment_income"].to_numpy()
    carrier = person[SALSAC_PRE_CONVERSION_PAY_COLUMN].to_numpy()
    converted = carrier > 0.0

    assert (sacrifice >= 0.0).all() and (sacrifice <= pay_after).all()
    assert (sacrifice[pay_after == 0.0] == 0.0).all()
    np.testing.assert_array_equal(pay_after[~converted], pay[~converted])
    np.testing.assert_array_equal(
        pay_after[converted] + sacrifice[converted], carrier[converted]
    )
    np.testing.assert_array_equal(carrier[converted], pay[converted])
    kept = person["employee_pension_contributions"].to_numpy()
    np.testing.assert_array_equal(kept[~converted], contributions[~converted])
    np.testing.assert_allclose(
        kept[converted] + sacrifice[converted], contributions[converted]
    )
    assert (sacrifice[converted] <= SALSAC_MOVE_PAY_SHARE_CAP * pay[converted]).all()


def test_a_contribution_above_the_pay_that_remains_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spine caps net-pay contributions at pay; the stage refuses one above it."""

    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(
        asked=[1, 1],
        salary_sacrifice_values=[0.0, 0.0],
        employee_pension=[0.0, 3_000.0],
        employment_income=[30_000.0, 1_000.0],
    )

    with pytest.raises(ValueError, match="must not exceed the pay that remains"):
        impute_salary_sacrifice(frame)


def test_draws_move_only_for_the_people_whose_inputs_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each prediction reads uniforms keyed on the person's own id: reversing
    the people, changing one and adding another moves no other person's draw
    (Vahid's review of microcosm#1332)."""

    from test_support.microcosm_build.uk_keyed_draws import (
        assert_draws_are_keyed_on_ids,
    )

    drawn: dict[str, pd.Series] = {}

    class _Keyed(_Fitted):
        def predict_from_uniforms(self, predictors, *, quantiles, sign_uniforms):
            drawn["quantile"] = pd.Series(
                quantiles[SALSAC_OUTPUT], index=predictors.index
            )
            return pd.DataFrame({SALSAC_OUTPUT: 0.0}, index=predictors.index)

    class _KeyedQRF(_FakeQRF):
        def fit(self, frame, predictors, targets, *, weights, groups):
            super().fit(frame, predictors, targets, weights=weights, groups=groups)
            return _Keyed()

    monkeypatch.setattr(salary_sacrifice, "QRF", _KeyedQRF)

    def draw(recipient: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
        # The person rows keep the recipients' order; the group tables are
        # sorted by id, as a frame requires.
        groups = np.sort(ids)
        frame = uk_national_frame(
            person=recipient.assign(
                person_id=ids, person_benunit_id=ids, person_household_id=ids
            ),
            benunit=pd.DataFrame({"benunit_id": groups}),
            household=pd.DataFrame(
                {
                    "household_id": groups,
                    "household_support_channel": "frs",
                    "household_support_clone_index": 0,
                    HOUSEHOLD_IS_CGT_CLONE: False,
                    HOUSEHOLD_IS_CGT_SUPPORT_COPY: False,
                    "cgt_support_copy_index": 0,
                    "household_source_id": groups,
                    "source_household_id": groups,
                }
            ),
            household_weights=np.ones(len(ids)),
            time_period="2024",
        )
        drawn.clear()
        impute_salary_sacrifice(frame)
        quantile = pd.Series(np.nan, index=frame.table("person").index)
        quantile.loc[drawn["quantile"].index] = drawn["quantile"].to_numpy()
        return pd.DataFrame({"quantile": quantile.to_numpy()})

    rows = 6
    recipient = pd.DataFrame(
        {
            "age": np.linspace(25, 55, rows),
            "employment_income": np.full(rows, 30_000.0),
            "salary_sacrifice_asked": [1, 1, 0, 0, 0, 0],
            SALSAC_OUTPUT: [10.0, 20.0, 0.0, 0.0, 0.0, 0.0],
            "employee_pension_contributions": np.zeros(rows),
            BONUS_SACRIFICE_SOURCE: np.zeros(rows),
            "is_hbai_dependent_child": np.zeros(rows, dtype=bool),
        }
    )
    assert_draws_are_keyed_on_ids(
        draw,
        recipient,
        np.arange(101, 101 + rows, dtype="int64"),
        perturbed_column="age",
        perturbed_value=61.0,
    )


def test_anchor_is_self_consistent() -> None:
    anchor = load_salary_sacrifice_anchor()
    assert anchor["hmrc_anchor"]["total_users"] * anchor["derived"][
        "staging_ratio"
    ] == pytest.approx(anchor["derived"]["stage_target"])


@pytest.mark.parametrize(
    "operation_index,parameter",
    [
        *[
            (0, name)
            for name in (
                "artifact_role",
                "resource",
                "feed_pin",
                "record_sets",
                "source_vintage",
                "mapped_build_period",
                "period_mapping",
                "require_before_source_read",
                "runtime_sha256_required",
                "fail_on_mismatch",
            )
        ],
        *[
            (1, name)
            for name in (
                "training_population",
                "target_population",
                "predictors",
                "targets",
                "weights",
                "weight_mapping",
                "seed",
                "n_estimators",
                "clamp_minimum",
                "clamp_maximum",
                "preserve_asked_rows",
                "cache",
            )
        ],
        *[
            (2, name)
            for name in (
                "resource",
                "target",
                "donor_pool",
                "rate_cap",
                "move_pay_share_cap",
                "move",
                "seed",
                "salt",
                "receipt",
            )
        ],
        *[
            (3, name)
            for name in (
                "resource",
                "facts",
                "source",
                "output",
                "candidates",
                "move",
                "move_pay_share_cap",
                "spi_bonus_draw",
                "spi_cell_quantiles",
                "spi_min_donor_sources",
                "spi_salt",
                "threshold",
                "solve",
                "seed",
                "salt",
                "receipt",
            )
        ],
    ],
)
def test_manifest_drift_assert_covers_every_reviewed_parameter(
    operation_index: int, parameter: str
) -> None:
    with pytest.raises(ValueError, match="drifted"):
        _assert_salary_sacrifice_stage_parameters(
            _drift(operation_index, parameter),
            anchor=load_salary_sacrifice_anchor(),
        )


def test_resource_drift_assert_rejects_anchor_change() -> None:
    anchor = dict(load_salary_sacrifice_anchor())
    anchor["derived"] = {**anchor["derived"], "stage_target": 1}
    with pytest.raises(ValueError, match="stage_target.*drifted"):
        _assert_salary_sacrifice_stage_parameters(_stage(), anchor=anchor)


def test_drift_assert_rejects_extra_keys_and_operations() -> None:
    with pytest.raises(ValueError, match="drifted"):
        _assert_salary_sacrifice_stage_parameters(
            _drift(2, "undeclared_extra_key"),
            anchor=load_salary_sacrifice_anchor(),
        )
    stage = _stage()
    extra = replace(stage, operations=(*stage.operations, stage.operations[-1]))
    with pytest.raises(ValueError, match="operation order drifted"):
        _assert_salary_sacrifice_stage_parameters(
            extra, anchor=load_salary_sacrifice_anchor()
        )


def _toy_bonus_anchor(**overrides) -> dict:
    anchor = {
        "engine": {"package": "policyengine-uk", "version": "toy"},
        "source": {},
        "obr_base_above_threshold": 0.0,
        "threshold": 2000,
        "data_year": 2024,
        "base_year": 2027,
        "earnings_growth": {"factor": 1.0},
        "weight_growth": {"factor": 1.0},
        "upper_earnings_limit": {"weekly": 50_000 / 52, "annual": 50_000.0},
    }
    anchor.update(overrides)
    return anchor


def test_bonus_excess_is_the_bonus_routes_share_above_the_threshold() -> None:
    """The threshold applies to the two routes summed (microcosm#1340)."""

    salary = np.asarray([0.0, 1_500.0, 3_000.0, 0.0])
    bonus = np.asarray([1_000.0, 1_000.0, 1_000.0, 3_000.0])
    np.testing.assert_allclose(
        bonus_sacrifice_excess(salary, bonus, earnings_growth=1.0),
        [0.0, 500.0, 1_000.0, 1_000.0],
    )
    # The amounts grow to the base year before the fixed threshold applies.
    np.testing.assert_allclose(
        bonus_sacrifice_excess(salary, bonus, earnings_growth=2.0),
        [0.0, 2_000.0, 2_000.0, 4_000.0],
    )


def _conversion(target: float, **kwargs):
    defaults = dict(
        bonus=np.asarray([10_000.0, 10_000.0, 10_000.0, 10_000.0, 0.0, 10_000.0]),
        employment_income=np.asarray(
            [100_000.0, 100_000.0, 100_000.0, 100_000.0, 100_000.0, 45_000.0]
        ),
        salary_sacrifice=np.zeros(6),
        weights=np.ones(6),
        uniforms=np.asarray([0.4, 0.1, 0.3, 0.2, 0.05, 0.01]),
        anchor=_toy_bonus_anchor(obr_base_above_threshold=target),
    )
    defaults.update(kwargs)
    return convert_bonuses_to_bonus_sacrifice(**defaults)


def test_bonus_candidates_have_a_bonus_and_pay_at_the_limit() -> None:
    """A sacrificed bonus sits beside pay, so pay itself must reach the limit."""

    result = _conversion(0.0)
    # No bonus (row 4), and pay under the limit (row 5).
    np.testing.assert_array_equal(
        result.candidates, [True, True, True, True, False, False]
    )
    assert not result.participants.any()


def test_bonus_participants_follow_their_uniforms_to_the_nearest_base() -> None:
    """Each candidate adds 8,000 above the threshold; 17,000 is nearest two."""

    result = _conversion(17_000.0)
    # The two candidates with the smallest uniforms: rows 1 (0.1) and 3 (0.2).
    np.testing.assert_array_equal(
        result.participants, [False, True, False, True, False, False]
    )
    np.testing.assert_allclose(result.sacrificed, [0, 10_000, 0, 10_000, 0, 0])
    assert result.projected_base == pytest.approx(16_000.0)
    assert result.all_candidates_fall_short is False
    # The engine's growth moves the base, not who is first.
    grown = _conversion(
        17_000.0,
        anchor=_toy_bonus_anchor(
            obr_base_above_threshold=17_000.0, weight_growth={"factor": 2.0}
        ),
    )
    np.testing.assert_array_equal(
        grown.participants, [False, True, False, False, False, False]
    )
    assert grown.projected_base == pytest.approx(16_000.0)


def test_every_candidate_converts_where_all_fall_short() -> None:
    result = _conversion(1e12)
    np.testing.assert_array_equal(result.participants, result.candidates)
    assert result.all_candidates_fall_short is True


def test_a_bonus_is_sacrificed_whole_up_to_half_the_pay() -> None:
    """María's ruling of 2026-10-24 (Vahid's review of #1383, item 5).

    The sacrifice is added beside pay, so no other route's share of the pay
    limits it: only half the pay does, as an imputation bound.
    """

    result = _conversion(
        1e12,
        bonus=np.asarray([80_000.0, 10_000.0, 10_000.0, 0.0, 0.0, 0.0]),
        employment_income=np.asarray([140_000.0, 100_000.0, 100_000.0, 0.0, 0.0, 0.0]),
        salary_sacrifice=np.asarray([0.0, 0.0, 95_000.0, 0.0, 0.0, 0.0]),
    )
    # Half of 140,000; the whole bonus twice, the salary route beside it.
    np.testing.assert_allclose(result.sacrificed, [70_000, 10_000, 10_000, 0, 0, 0])
    np.testing.assert_array_equal(
        result.pay_share_capped, [True, False, False, False, False, False]
    )


def _spi_draw(**kwargs):
    n_donors = 25
    defaults = dict(
        # 25 FRS donors at 100,000 with a tenth of pay as bonus, then two
        # SPI adults (one paid, one not) and one FRS adult with a bonus of
        # its own.
        bonus=np.asarray([10_000.0] * n_donors + [99_000.0, 5_000.0, 7_000.0]),
        employment_income=np.asarray(
            [100_000.0] * n_donors + [300_000.0, 0.0, 80_000.0]
        ),
        weights=np.ones(n_donors + 3),
        person_ids=np.arange(1, n_donors + 4),
        source_ids=np.arange(1, n_donors + 4),
        donors=np.asarray([True] * n_donors + [False, False, False]),
        spi=np.asarray([False] * n_donors + [True, True, False]),
    )
    defaults.update(kwargs)
    return draw_spi_bonuses(**defaults)


def test_an_spi_adult_draws_a_bonus_share_of_its_own_pay() -> None:
    """Vahid's review of #1383, item 6, and María's ruling of 2026-10-24.

    The SPI adult's twin's bonus is set aside: it takes a donor's tenth of
    pay, on its own pay. One without pay has none, and an FRS adult that is
    no donor keeps its own.
    """

    draw = _spi_draw()
    np.testing.assert_allclose(draw.bonus[-3:], [30_000.0, 0.0, 7_000.0])
    np.testing.assert_array_equal(draw.recipients[-3:], [True, False, False])
    np.testing.assert_allclose(draw.bonus[:-3], 10_000.0)


def test_spi_bonus_cells_hold_the_donor_floor_and_the_draw_is_keyed() -> None:
    """A cell with fewer than 20 donor households joins the one below.

    Five high-paid donors with half their pay as bonus are too few for a cell
    of their own, so they draw with the others. The draw is keyed on person
    ids, so shuffling the rows leaves each SPI adult's bonus where it was.
    """

    bonus = np.asarray([10_000.0] * 25 + [250_000.0] * 5 + [0.0])
    pay = np.asarray([100_000.0] * 25 + [500_000.0] * 5 + [600_000.0])
    ids = np.arange(1, 32)
    donors = np.asarray([True] * 30 + [False])
    spi = np.asarray([False] * 30 + [True])
    draw = _spi_draw(
        bonus=bonus,
        employment_income=pay,
        weights=np.ones(31),
        person_ids=ids,
        source_ids=ids,
        donors=donors,
        spi=spi,
    )
    assert draw.cells == 1
    assert draw.bonus[-1] in {60_000.0, 300_000.0}
    order = np.random.default_rng(7).permutation(31)
    shuffled = _spi_draw(
        bonus=bonus[order],
        employment_income=pay[order],
        weights=np.ones(31),
        person_ids=ids[order],
        source_ids=ids[order],
        donors=donors[order],
        spi=spi[order],
    )
    assert shuffled.bonus[np.flatnonzero(order == 30)[0]] == draw.bonus[-1]


def test_spi_bonuses_need_paid_frs_donors() -> None:
    with pytest.raises(ValueError, match="base-FRS adults with pay"):
        _spi_draw(donors=np.zeros(28, dtype=bool))


def test_the_stage_adds_bonus_sacrifice_beside_pay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    n = 12
    frame = _frame(
        asked=[1] * n,
        salary_sacrifice_values=[0.0] * n,
        employee_pension=[0.0] * n,
        employment_income=[120_000.0] * n,
        bonus=[20_000.0] * n,
    )
    result = impute_salary_sacrifice(
        frame, bonus_anchor=_toy_bonus_anchor(obr_base_above_threshold=90_000.0)
    )
    person = result.frame.table("person")
    converted = person[BONUS_SACRIFICE_OUTPUT] > 0.0
    # Each converted bonus adds 18,000 above the threshold: five is nearest.
    assert int(converted.sum()) == 5
    assert (person.loc[converted, BONUS_SACRIFICE_OUTPUT] == 20_000.0).all()
    # A sacrificed bonus is never received, so pay stays as it is.
    assert (person["employment_income"] == 120_000.0).all()
    assert (person[SALSAC_PRE_CONVERSION_PAY_COLUMN] == 0.0).all()
    receipt = result.evidence()["bonus_sacrifice_receipt"]
    assert receipt["pay"] == "unchanged: a sacrificed bonus is never received"
    assert receipt["spi_drawn_support"] == 0
    assert receipt["target_base"] == 90_000.0
    # Five sources: above the floor of three, so the band reads "3-9" and the
    # base is given: five bonuses of 18,000 above the threshold.
    assert receipt["participant_support"] == "3-9"
    assert receipt["projected_base"] == pytest.approx(90_000.0)
    assert receipt["candidate_support"] == "10-29"
    assert BONUS_SACRIFICE_OUTPUT in UKSalarySacrificeStageTransform.output_columns()


def test_the_spi_bonus_draw_takes_adults_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Since PolicyEngine/microcosm#1663 a dependent child's CHILD.CHEARNS is
    # their pay. The draw's donors are base-FRS adults and its drawers
    # SPI-channel adults (BONUS_SACRIFICE_SPI_DRAW), so a paid child is
    # neither: they no longer join the donors or move the pay cells' edges.
    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    seen: dict[str, np.ndarray] = {}
    real = salary_sacrifice.draw_spi_bonuses

    def spy(**kwargs):
        seen["donors"] = np.asarray(kwargs["donors"]).copy()
        seen["spi"] = np.asarray(kwargs["spi"]).copy()
        return real(**kwargs)

    monkeypatch.setattr(salary_sacrifice, "draw_spi_bonuses", spy)
    frame = _frame(
        asked=[1, 0, 0, 0],
        salary_sacrifice_values=[0.0] * 4,
        employee_pension=[0.0] * 4,
        channels=["frs", "frs", "spi", "spi"],
        employment_income=[60_000.0, 3_000.0, 70_000.0, 3_000.0],
        dependent_child=[False, True, False, True],
        bonus=[6_000.0, 0.0, 0.0, 0.0],
    )

    result = impute_salary_sacrifice(frame, bonus_anchor=_toy_bonus_anchor())

    # The FRS adult is the one donor and the SPI-channel adult the one drawer;
    # neither child is either.
    assert seen["donors"].tolist() == [True, False, False, False]
    assert seen["spi"].tolist() == [False, False, True, False]
    assert result.frame.table("person")[BONUS_SACRIFICE_OUTPUT].tolist()[1::2] == [
        0.0,
        0.0,
    ]


def test_the_stage_refuses_a_frame_without_the_bonus_carrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(asked=[1], salary_sacrifice_values=[0.0], employee_pension=[0.0])
    person = frame.table("person").drop(columns=BONUS_SACRIFICE_SOURCE)
    bare = uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=frame.table("household"),
        household_weights=frame.weights_for("household").values,
        time_period="2024",
    )
    with pytest.raises(ValueError, match=BONUS_SACRIFICE_SOURCE):
        impute_salary_sacrifice(bare, bonus_anchor=_toy_bonus_anchor())


def test_the_stage_refuses_an_anchor_for_another_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    frame = _frame(asked=[1], salary_sacrifice_values=[0.0], employee_pension=[0.0])
    with pytest.raises(ValueError, match="projects from 2023"):
        impute_salary_sacrifice(frame, bonus_anchor=_toy_bonus_anchor(data_year=2023))


def test_the_packaged_bonus_anchor_is_the_vendored_obr_row() -> None:
    anchor = load_bonus_sacrifice_anchor()
    _assert_bonus_sacrifice_anchor(anchor)
    assert anchor["base_year"] == 2027
    assert anchor["obr_base_above_threshold"] == 13.0e9
    with pytest.raises(ValueError, match="differs from the vendored row"):
        _assert_bonus_sacrifice_anchor({**anchor, "obr_base_above_threshold": 1.0})


def test_the_hmrc_salary_sacrifice_rows_bind_the_salary_route_alone() -> None:
    """ASHE, which HMRC's salary-sacrifice figures come from, covers no bonus
    sacrifice, so those rows keep reading the salary route (microcosm#1340)."""

    import json
    from importlib.resources import files

    targets = json.loads(
        files("microcosm.build.uk")
        .joinpath("uk_population_targets.json")
        .read_text("utf-8")
    )["targets"]
    rows = [t for t in targets if t["target_id"].startswith("hmrc.salary_sacrifice")]
    assert rows
    for row in rows:
        text = json.dumps(row)
        assert BONUS_SACRIFICE_OUTPUT not in text, row["target_id"]


def test_geographic_clones_train_each_respondent_once_at_their_whole_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two geographic clones of every household at half its weight hand the
    forest the respondents and weights they hand it alone (microcosm#931)."""

    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    _Fitted.value = 5.0
    frame = _frame(
        asked=[1, 1, 1, 0, 0],
        salary_sacrifice_values=[10.0, 20.0, 30.0, 0.0, 0.0],
        employee_pension=[0.0] * 5,
        channels=["frs", "frs", "frs", "frs", "spi"],
        weights=np.asarray([2.0, 4.0, 6.0, 8.0, 10.0]),
    )
    _FakeQRF.training_frames = []
    impute_salary_sacrifice(frame)
    impute_salary_sacrifice(with_geographic_clones(frame))
    alone, cloned = _FakeQRF.training_frames
    pd.testing.assert_frame_equal(cloned, alone)


#: Invented donors for the per-clone bonus draws: 24 base-FRS adults paid at
#: each of two levels, so two pay cells of 24 donor households each, with
#: bonus shares of pay from 0.05 up in steps of 0.004.
_DONOR_PAY = np.repeat([60_000.0, 150_000.0], 24)
_DONOR_SHARES = 0.05 + 0.004 * np.arange(len(_DONOR_PAY))
#: Five SPI-channel adults: two in each pay cell and one without pay.
_SPI_PAY = np.asarray([80_000.0, 90_000.0, 300_000.0, 400_000.0, 0.0])
#: How far each later clone's donor shares sit above clone 0's, so that every
#: clone's shares are its own.
_CLONE_SHARE_STEP = 0.0013


def _clone_draw_inputs(n_clones: int) -> dict[str, np.ndarray]:
    """The SPI bonus draw's inputs at ``n_clones`` geographic clones.

    Clone-major, as the clone-first spine orders them: clone ``k`` repeats
    the one-clone rows with ids up ``k x 10**9``, the same source
    households, ``1 / n_clones`` of each weight and donor shares
    ``k x _CLONE_SHARE_STEP`` higher. Clone 0 is the one-clone draw's rows
    at ``w / n_clones``.
    """

    n_donors, n_spi = len(_DONOR_PAY), len(_SPI_PAY)
    ids = np.arange(1, n_donors + n_spi + 1, dtype=np.int64)
    rows = np.arange(len(ids))
    weights = 1.0 + 0.5 * (ids % 4)

    def clone(k: int) -> dict[str, np.ndarray]:
        return {
            "bonus": np.concatenate(
                [
                    _DONOR_PAY * (_DONOR_SHARES + _CLONE_SHARE_STEP * k),
                    np.full(n_spi, 99_000.0),
                ]
            ),
            "employment_income": np.concatenate([_DONOR_PAY, _SPI_PAY]),
            "weights": weights / n_clones,
            "person_ids": ids + k * GEOGRAPHIC_RADIX,
            "source_ids": ids,
            "donors": rows < n_donors,
            "spi": rows >= n_donors,
            "clone_indices": np.full(len(ids), k, dtype=np.int64),
        }

    clones = [clone(k) for k in range(n_clones)]
    return {name: np.concatenate([c[name] for c in clones]) for name in clones[0]}


def _drawn_donor_rows(draw, inputs: dict[str, np.ndarray]) -> dict[int, int]:
    """For each SPI adult with a drawn bonus, the donor row whose share it took.

    Every donor share differs from every other by at least
    ``_CLONE_SHARE_STEP``, so the nearest share names the donor.
    """

    pay = inputs["employment_income"]
    donors = np.flatnonzero(inputs["donors"])
    shares = np.minimum(inputs["bonus"][donors] / pay[donors], 1.0)
    return {
        int(row): int(donors[np.argmin(np.abs(shares - draw.bonus[row] / pay[row]))])
        for row in np.flatnonzero(draw.recipients)
    }


def test_each_spi_adult_draws_a_bonus_share_from_its_own_clones_donors() -> None:
    """Geographic clones of a spine draw SPI bonuses within each clone
    (microcosm#931). The pay cells and the donor-source floor pool every
    clone's donors, counted in source households, so three clones keep the
    one-clone cells; each SPI adult takes a donor of its own clone in its
    cell; and clone 0, whose ids are the one-clone ids, draws as one clone
    does at a third of the weight."""

    one = _clone_draw_inputs(1)
    del one["clone_indices"]
    alone = draw_spi_bonuses(**one)
    # A one-clone index draws as no index, value for value.
    indexed = draw_spi_bonuses(
        **one, clone_indices=np.zeros(len(one["spi"]), dtype=np.int64)
    )
    assert indexed.bonus.tobytes() == alone.bonus.tobytes()
    assert indexed.cells == alone.cells == 2

    three = _clone_draw_inputs(3)
    cloned = draw_spi_bonuses(**three)
    assert cloned.cells == alone.cells
    assert cloned.bonus[: len(alone.bonus)].tobytes() == alone.bonus.tobytes()
    clone, pay = three["clone_indices"], three["employment_income"]
    drawn = _drawn_donor_rows(cloned, three)
    # Two SPI adults with pay in each cell, in each of the three clones.
    assert len(drawn) == 12
    for row, donor in drawn.items():
        assert clone[donor] == clone[row]
        assert (pay[donor] == _DONOR_PAY.min()) == (pay[row] < _DONOR_PAY.max())


def test_a_cell_with_no_donor_in_an_spi_adults_clone_is_refused() -> None:
    """The refusal names no count, id or value."""

    inputs = _clone_draw_inputs(2)
    # Clone 1's donors carry no weight, so its SPI adults find no donor in
    # their cells, though clone 0's donors fill both cells' floor.
    second_clone_donors = inputs["donors"] & (inputs["clone_indices"] == 1)
    inputs["weights"] = np.where(second_clone_donors, 0.0, inputs["weights"])
    with pytest.raises(
        ValueError, match="no donor to draw in an SPI adult's"
    ) as refused:
        draw_spi_bonuses(**inputs)
    assert not any(character.isdigit() for character in str(refused.value))


def _bonus_clone_frame():
    """The draw's invented donors and SPI adults as a one-clone stage frame.

    Everyone is asked and nobody contributes to a pension, so the forest
    predicts for no one and the salary conversion moves no pay.
    """

    pay = np.concatenate([_DONOR_PAY, _SPI_PAY])
    n = len(pay)
    return _frame(
        asked=[1] * n,
        salary_sacrifice_values=[0.0] * n,
        employee_pension=[0.0] * n,
        channels=["frs"] * len(_DONOR_PAY) + ["spi"] * len(_SPI_PAY),
        weights=1.0 + 0.5 * (np.arange(1, n + 1) % 4),
        employment_income=pay,
        bonus=np.concatenate(
            [_DONOR_PAY * _DONOR_SHARES, np.full(len(_SPI_PAY), 99_000.0)]
        ),
    )


def test_the_stage_draws_each_clones_spi_bonuses_from_that_clone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stage reads a person's geographic clone from its household's
    ``household_clone_index`` (microcosm#931). A one-clone index changes
    nothing; at three clones, clone 0 sacrifices the bonuses one clone
    sacrifices, and every SPI adult's bonus is a share of a donor in its own
    clone."""

    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    # Every candidate converts, and each drawn bonus is under half its pay,
    # so an SPI adult sacrifices the bonus it drew.
    anchor = _toy_bonus_anchor(obr_base_above_threshold=1e12)
    frame = _bonus_clone_frame()
    alone = impute_salary_sacrifice(frame, bonus_anchor=anchor)
    indexed = impute_salary_sacrifice(clone_first_frame(frame, 1), bonus_anchor=anchor)
    pd.testing.assert_frame_equal(
        indexed.frame.table("person"), alone.frame.table("person"), check_exact=True
    )
    assert indexed.evidence() == alone.evidence()

    three = clone_first_frame(frame, 3)
    household = three.table("household").set_index("household_id")
    person = three.table("person").copy()
    members = person["person_household_id"]
    clone = members.map(household[ladder_clone_index_column("household")]).to_numpy()
    donors = members.map(household["household_support_channel"]).eq("frs").to_numpy()
    pay = person["employment_income"].to_numpy()
    # Each later clone's donors give bonus shares of their own.
    person[BONUS_SACRIFICE_SOURCE] += np.where(
        donors, _CLONE_SHARE_STEP * clone * pay, 0.0
    )
    cloned = impute_salary_sacrifice(
        uk_national_frame(
            person=person,
            benunit=three.table("benunit"),
            household=three.table("household"),
            household_weights=three.weights_for("household").values,
            weight_kind=three.weights_for("household").kind,
            time_period="2024",
        ),
        bonus_anchor=anchor,
    )
    sacrificed = cloned.frame.table("person")[BONUS_SACRIFICE_OUTPUT].to_numpy()
    one_clone = alone.frame.table("person")[BONUS_SACRIFICE_OUTPUT].to_numpy()
    assert sacrificed[: len(one_clone)].tobytes() == one_clone.tobytes()
    donor_rows = np.flatnonzero(donors)
    shares = person[BONUS_SACRIFICE_SOURCE].to_numpy()[donor_rows] / pay[donor_rows]
    takers = np.flatnonzero(~donors & (pay > 0.0))
    assert len(takers) == 12
    for row in takers:
        donor = donor_rows[np.argmin(np.abs(shares - sacrificed[row] / pay[row]))]
        assert clone[donor] == clone[row]


def test_the_forests_fold_receipt_is_absent_at_one_clone_and_rounded_at_three(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stage records how its forest's geographic fold met the asked
    respondents only on more than one clone, so a one-clone frame's evidence
    keeps its bytes; the counts are true source households, rounded
    (microcosm#931)."""

    _Fitted.value = 0.0
    monkeypatch.setattr(salary_sacrifice, "QRF", _FakeQRF)
    anchor = _toy_bonus_anchor(obr_base_above_threshold=1e12)
    frame = _bonus_clone_frame()
    for one in (frame, clone_first_frame(frame, 1)):
        evidence = impute_salary_sacrifice(one, bonus_anchor=anchor).evidence()
        assert GEOGRAPHIC_FOLD_EVIDENCE not in evidence
    three = impute_salary_sacrifice(clone_first_frame(frame, 3), bonus_anchor=anchor)
    # The 48 paid FRS respondents read 50; their clones agree on the forest's
    # inputs.
    assert three.evidence()[GEOGRAPHIC_FOLD_EVIDENCE] == {
        "clone_count": 3,
        "records": 50,
        "varied_records": 0,
        "varied_share": 0,
    }


# --- the stage shares the columns it leaves unchanged ------------------------


def _salary_sacrifice_frame():
    """The bonus draw's invented donors and SPI adults, half of the donors
    asked, so the forest predicts for the rest, and a third of everyone
    contributing to a pension, so the conversion moves pay."""

    pay = np.concatenate([_DONOR_PAY, _SPI_PAY])
    rows = np.arange(len(pay))
    asked = np.where((rows < len(_DONOR_PAY)) & (rows % 2 == 0), 1, 0)
    return with_receipts(
        with_platform_independent_floats(
            _frame(
                asked=asked,
                salary_sacrifice_values=np.where(
                    (asked == 1) & (rows % 4 == 0), 1_500.0, 0.0
                ),
                employee_pension=np.where(rows % 3 == 0, 2_000.0, 0.0),
                channels=["frs"] * len(_DONOR_PAY) + ["spi"] * len(_SPI_PAY),
                weights=1.0 + 0.5 * (rows % 4),
                employment_income=pay,
                bonus=np.concatenate(
                    [_DONOR_PAY * _DONOR_SHARES, np.full(len(_SPI_PAY), 99_000.0)]
                ),
            )
        )
    )


def _sacrifice_salaries(frame):
    return UKSalarySacrificeStageTransform(stage=_stage())(frame)


#: The stage, on the packaged anchors, which runs ``impute_salary_sacrifice``.
#: It adds columns to the person table. It fits a quantile forest, so its
#: digest is recorded per machine.
_SHARING_STEPS = {
    "salary_sacrifice.UKSalarySacrificeStageTransform.__call__": SharingStep(
        run=_sacrifice_salaries,
        source=_salary_sacrifice_frame,
        digest=on_this_machine(
            "1d1e47835bf3f109e62f05b9d77cd92cae53b912a42586a897c98c8332e1abbe"
        ),
        written_entities=("person",),
    ),
}


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_shares_the_columns_it_leaves_unchanged(step_name) -> None:
    check_result_shares_unchanged_columns(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_leaves_its_input_unchanged_and_carries_its_receipts(step_name) -> None:
    check_input_unchanged_and_receipts_carried(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_adds_columns_to_a_table_of_many_blocks_without_a_warning(
    step_name,
) -> None:
    check_no_fragmentation_warning(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_has_the_recorded_contents(step_name) -> None:
    check_recorded_contents(step_name, _SHARING_STEPS[step_name])
