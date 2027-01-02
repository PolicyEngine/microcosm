"""Property and example tests for the under-15 income rule (microcosm#2105).

Neither the ACS nor the CPS ASEC asks anyone under 15 about income, so a
transfer's draw there measures nothing. ``transfer_acs_inputs`` clears it
before any other step that follows the fits.

Invariants of :func:`clear_under_15_income`, for every person table and
imputation mask, checked against an oracle written here:

* **Exact cells.** A covered cell becomes 0 (a flag: False) exactly when the
  transfer filled it and the person is under 15. Losses go as gains do.
* **Nothing else moves.** Social Security, SSI, every other column, and every
  covered cell the transfer did not fill keep their values.
* **Idempotent.** A second run clears nothing.
* **Receipt.** The people and the dollars equal what was cleared, and a loss
  adds to the absolute sum while it lowers the net.

The transfer tests run the real transfer with a donor-mean double, so every
recipient draws the same nonzero amount and only the rule can make a child's
zero. The classification test makes a new transfer target declare whether the
rule covers it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.acs_transfer as acs_transfer_module
from microcosm.build.us_runtime import stacked_spine
from microcosm.build.us_runtime.acs_income_universe import acs_people_under_income_age
from microcosm.build.us_runtime.acs_local_esi_premiums import (
    acs_local_esi_premium_transfer_target_families,
)
from microcosm.build.us_runtime.acs_local_hours import (
    acs_local_hours_transfer_target_families,
)
from microcosm.build.us_runtime.acs_local_income import (
    acs_local_income_transfer_target_families,
)
from microcosm.build.us_runtime.acs_local_weeks_deferrals import (
    ACS_LOCAL_WEEKS_DEFERRALS_FAMILIES,
)
from microcosm.build.us_runtime.acs_transfer import (
    ACS_INCOME_UNIVERSE_AMOUNT_INPUTS,
    ACS_INCOME_UNIVERSE_FLAG_INPUTS,
    ACS_INCOME_UNIVERSE_INPUTS,
    ACS_INCOME_UNIVERSE_MIN_AGE,
    ACS_NATIVE_PERSON_INPUTS,
    acs_transfer_execution_contract_identity,
    clear_under_15_income,
    declared_acs_transfer_target_families,
    transfer_acs_inputs,
)
from microcosm.build.us_runtime.capital_gain_distributions import (
    load_capital_gain_distribution_shares,
)
from microcosm.build.us_runtime.qbi_inputs import US_QBI_OUTPUT_COLUMNS
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from test_support.microcosm_build.qrf_chain_doubles import FitPredictChainDouble

_S = "s_corp_income"
_P = "partnership_income"
_PASSIVE = "passive_partnership_s_corp_income"
_LONG_TERM = "long_term_capital_gains_before_response"
_NON_SCHEDULE_D = "non_sch_d_capital_gains"
_MEMO = "schedule_d_capital_gain_distributions"
_DEPENDENTS_BENEFIT = "social_security_dependents"
_SSI = "ssi"
_FLAG = "business_is_sstb"


# ---------------------------------------------------------------------------
# The rule on its own

_amount = st.one_of(
    st.just(0.0),
    st.just(np.nan),
    st.integers(min_value=-5_000_000, max_value=5_000_000).map(float),
)
_age = st.one_of(
    st.sampled_from([0.0, 14.0, 14.9, 15.0, 15.1]),
    st.integers(min_value=0, max_value=90).map(float),
)


@st.composite
def _drawn_tables(draw):
    rows = draw(st.integers(min_value=1, max_value=8))

    def column(strategy):
        return draw(st.lists(strategy, min_size=rows, max_size=rows))

    person = pd.DataFrame(
        {
            "age": column(_age),
            _S: column(_amount),
            _P: column(_amount),
            _DEPENDENTS_BENEFIT: column(_amount),
            _SSI: column(_amount),
            _FLAG: np.asarray(column(st.booleans()), dtype=bool),
        },
        index=draw(st.permutations(range(rows))),
    )
    masks = {
        ("person", name): np.asarray(column(st.booleans()), dtype=bool)
        for name in (_S, _P, _DEPENDENTS_BENEFIT, _SSI, _FLAG)
    }
    # Whole weights, so the weighted sums are exact in any order.
    weights = np.asarray(
        column(st.integers(min_value=0, max_value=500)), dtype=np.float64
    )
    return person, masks, weights


@given(case=_drawn_tables())
@settings(deadline=None, max_examples=200, derandomize=True)
def test_the_rule_clears_exactly_the_drawn_income_under_15(case) -> None:
    person, masks, weights = case
    before = person.copy(deep=True)

    receipts = clear_under_15_income(
        person, imputed_masks=masks, person_weights=weights
    )

    young = np.asarray([age < 15 for age in before["age"]])
    for column in (_DEPENDENTS_BENEFIT, _SSI, "age"):
        pd.testing.assert_series_equal(person[column], before[column])
    holders = np.zeros(len(person), dtype=bool)
    for column in (_S, _P, _FLAG):
        filled = masks["person", column]
        cleared = filled & young
        pd.testing.assert_series_equal(
            person.loc[~cleared, column], before.loc[~cleared, column]
        )
        assert person[column].dtype == before[column].dtype
        assert (person.loc[cleared, column] == 0).all()
        if not filled.any():
            assert column not in receipts
            continue
        receipt = receipts[column]
        drawn = [
            (float(value), weight)
            for value, hit, weight in zip(before[column], cleared, weights, strict=True)
            if hit and value == value and value != 0
        ]
        assert receipt["cells_cleared"] == int(cleared.sum())
        assert receipt["people_cleared"] == len(drawn)
        assert receipt["household_weighted_people_cleared"] == sum(w for _, w in drawn)
        assert receipt["household_weights_applied"] == 1
        if column == _FLAG:
            assert not any("dollars" in name for name in receipt)
            continue
        holders |= cleared & np.asarray(
            [value == value and value != 0 for value in before[column]]
        )
        assert receipt["net_dollars_cleared"] == sum(v for v, _ in drawn)
        assert receipt["absolute_dollars_cleared"] == sum(abs(v) for v, _ in drawn)
        assert receipt["positive_dollars_cleared"] == sum(v for v, _ in drawn if v > 0)
        assert receipt["negative_dollars_cleared"] == sum(v for v, _ in drawn if v < 0)
        assert receipt["household_weighted_net_dollars_cleared"] == sum(
            v * w for v, w in drawn
        )
        assert receipt["household_weighted_absolute_dollars_cleared"] == sum(
            abs(v) * w for v, w in drawn
        )
    for column in (_S, _P):
        if column in receipts:
            assert receipts[column]["transfer_people_cleared"] == int(holders.sum())

    once = person.copy(deep=True)
    again = clear_under_15_income(person, imputed_masks=masks)
    pd.testing.assert_frame_equal(person, once)
    assert all(receipt["people_cleared"] == 0 for receipt in again.values())


def test_a_childs_loss_is_cleared_and_counted_in_absolute_dollars() -> None:
    """One record's very large loss would move a small area's net income."""

    person = pd.DataFrame(
        {"age": [9.0, 14.0, 40.0], _S: [500.0, -250_000.0, -250_000.0]}
    )
    receipts = clear_under_15_income(
        person,
        imputed_masks={("person", _S): np.ones(3, dtype=bool)},
        person_weights=np.asarray([2.0, 10.0, 1.0]),
    )

    assert person[_S].tolist() == [0.0, 0.0, -250_000.0]
    assert receipts[_S] == {
        "cells_cleared": 2,
        "people_cleared": 2,
        "household_weighted_people_cleared": 12,
        "positive_dollars_cleared": 500,
        "household_weighted_positive_dollars_cleared": 1_000,
        "negative_dollars_cleared": -250_000,
        "household_weighted_negative_dollars_cleared": -2_500_000,
        "net_dollars_cleared": -249_500,
        "absolute_dollars_cleared": 250_500,
        "household_weighted_net_dollars_cleared": -2_499_000,
        "household_weighted_absolute_dollars_cleared": 2_501_000,
        "transfer_people_cleared": 2,
        "household_weighted_transfer_people_cleared": 12,
        "household_weights_applied": 1,
    }


def test_the_receipt_has_no_weighted_sums_without_weights() -> None:
    person = pd.DataFrame({"age": [9.0], _S: [-7.0]})
    receipts = clear_under_15_income(
        person, imputed_masks={("person", _S): np.ones(1, dtype=bool)}
    )

    assert receipts[_S]["household_weights_applied"] == 0
    assert not any(name.startswith("household_weighted_") for name in receipts[_S])


@pytest.mark.parametrize(
    "flags",
    [
        pd.Series([True, True]),
        pd.Series([True, True], dtype=object),
        pd.Series([True, True], dtype="boolean"),
        pd.Series([1.0, 1.0]),
    ],
    ids=["bool", "object", "nullable", "number"],
)
def test_a_childs_business_flag_becomes_false_in_its_own_type(flags) -> None:
    person = pd.DataFrame({"age": [9.0, 40.0], _FLAG: flags})
    receipts = clear_under_15_income(
        person, imputed_masks={("person", _FLAG): np.ones(2, dtype=bool)}
    )

    assert person[_FLAG].dtype == flags.dtype
    assert not person[_FLAG].iloc[0]
    assert person[_FLAG].iloc[1]
    if flags.dtype == object:
        assert person[_FLAG].iloc[0] is False
    assert receipts[_FLAG] == {
        "cells_cleared": 1,
        "people_cleared": 1,
        "household_weights_applied": 0,
    }


def test_the_rule_refuses_drawn_income_on_a_person_without_an_age() -> None:
    mask = np.asarray([True, True])
    person = pd.DataFrame({"age": [np.nan, 40.0], _S: [1.0, 2.0]})
    with pytest.raises(ValueError, match="no finite age"):
        clear_under_15_income(person, imputed_masks={("person", _S): mask})
    with pytest.raises(ValueError, match="age"):
        clear_under_15_income(
            person.drop(columns="age"), imputed_masks={("person", _S): mask}
        )

    # A row the transfer left alone may lack an age.
    receipts = clear_under_15_income(person, imputed_masks={("person", _S): ~mask})
    assert receipts == {}
    assert person[_S].tolist() == [1.0, 2.0]


def test_only_acs_people_in_scope_and_under_15_are_named() -> None:
    """The PUF pass and the capital gains tail take their children from here."""

    person = pd.DataFrame(
        {
            "person_support_channel": ["acs", "acs", "acs", "acs", "asec", "asec"],
            "age": [14.0, 15.0, 3.0, np.nan, 14.0, np.nan],
        },
        index=[5, 3, 8, 1, 9, 2],
    )
    scope = np.asarray([True, True, False, False, True, True])
    under = acs_people_under_income_age(person, person_scope=scope, boundary="test")
    pd.testing.assert_series_equal(
        under,
        pd.Series([True, False, False, False, False, False], index=person.index),
        check_names=False,
    )
    # An ACS person in scope needs an age.
    for broken in (person, person.drop(columns="age")):
        with pytest.raises(ValueError, match="under-15 income rule"):
            acs_people_under_income_age(broken, boundary="test")
    # Without ACS people in scope, or without origins, nobody does.
    for table in (person.iloc[4:], person.drop(columns="person_support_channel")):
        nobody = acs_people_under_income_age(table.drop(columns="age"), boundary="test")
        assert nobody.index.equals(table.index)
        assert not nobody.any()


# ---------------------------------------------------------------------------
# The rule inside a transfer

_SCHEMA = EntitySchema(group_entities=("household", "tax_unit"))
_AGES = np.asarray([44.0, 42.0, 9.0, 14.0, 15.0, 9.0])
_YOUNG = _AGES < 15
#: Row 5 already holds an S corporation loss, so the transfer leaves it alone.
_STORED = 5


def _frame(person: pd.DataFrame, weights: list[float], kind: WeightKind) -> Frame:
    households = np.unique(person["person_household_id"])
    units = np.unique(person["person_tax_unit_id"])
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {"household_id": households, "state_fips": [6] * len(households)}
            ),
            "tax_unit": pd.DataFrame({"tax_unit_id": units}),
        },
        _SCHEMA,
        {"household": Weights(np.asarray(weights), kind)},
    )


def _donor(**columns: list[float]) -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 5, dtype=np.int64),
            "person_household_id": np.asarray([10, 10, 20, 20], dtype=np.int64),
            "person_tax_unit_id": np.asarray([1, 1, 2, 2], dtype=np.int64),
            "age": [45.0, 43.0, 30.0, 52.0],
            "is_female": [False, True, True, False],
            **columns,
        }
    )
    return _frame(person, [1.0, 2.0], WeightKind.CALIBRATED)


def _recipient(targets: tuple[str, ...]) -> Frame:
    rows = len(_AGES)
    person = pd.DataFrame(
        {
            "person_id": np.arange(101, 101 + rows, dtype=np.int64),
            "person_household_id": np.asarray(
                [110, 110, 110, 120, 120, 130], dtype=np.int64
            ),
            "person_tax_unit_id": np.asarray([11, 11, 11, 12, 12, 13], dtype=np.int64),
            "age": _AGES,
            "is_female": [True, False, True, False, True, False],
            **{target: np.full(rows, np.nan) for target in targets},
        }
    )
    if _S in targets:
        person.loc[_STORED, _S] = -300.0
    return _frame(person, [5.0, 7.0, 3.0], WeightKind.DESIGN)


class _DonorMeanQRF(FitPredictChainDouble):
    """Draw the donor's plain mean, the same for a child as for an adult."""

    def __init__(self, *, n_estimators: int, seed: int) -> None:
        del n_estimators, seed

    def fit(self, frame, predictors, targets, *, weights):
        del predictors
        table = frame.table(frame.column_entity(targets[0]))
        return _DonorMeanFitted(
            {target: float(table[target].mean()) for target in targets}, weights
        )


class _DonorMeanFitted:
    def __init__(self, means: dict[str, float], weight_kind: str) -> None:
        self.means = means
        self.weight_kind = weight_kind

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {target: np.full(len(frame), mean) for target, mean in self.means.items()},
            index=frame.index,
        )


def _transfer(monkeypatch, **columns: list[float]):
    monkeypatch.setattr(acs_transfer_module, "QRF", _DonorMeanQRF)
    targets = tuple(columns)
    result = transfer_acs_inputs(
        _recipient(targets),
        _donor(**columns),
        target_families={"person": {"income": targets}},
        donor_channel=None,
        n_estimators=1,
    )
    records = {item.column: item for item in result.imputed_inputs}
    return result.frame.table("person").reset_index(drop=True), records


@pytest.mark.parametrize("mean", [2_000.0, -2_000.0], ids=["gain", "loss"])
def test_a_transfer_leaves_no_drawn_income_under_15(monkeypatch, mean) -> None:
    person, records = _transfer(
        monkeypatch,
        **{_S: [mean] * 4, _DEPENDENTS_BENEFIT: [900.0] * 4},
    )

    stored = np.arange(len(_AGES)) == _STORED
    assert person.loc[_YOUNG & ~stored, _S].tolist() == [0.0, 0.0]
    assert person.loc[_STORED, _S] == -300.0
    assert person.loc[~_YOUNG, _S].tolist() == [mean] * 3
    # Children do receive Social Security.
    assert person[_DEPENDENTS_BENEFIT].tolist() == [900.0] * len(_AGES)
    assert records[_DEPENDENTS_BENEFIT].under_15_income is None
    # Rows 2 and 3 are in households of weight 5 and 7.
    receipt = records[_S].under_15_income
    assert receipt["people_cleared"] == receipt["transfer_people_cleared"] == 2
    assert receipt["household_weighted_people_cleared"] == 12
    assert receipt["net_dollars_cleared"] == 2 * mean
    assert receipt["absolute_dollars_cleared"] == 4_000
    assert receipt["household_weighted_net_dollars_cleared"] == 12 * mean
    assert receipt["household_weighted_absolute_dollars_cleared"] == 24_000


def test_the_columns_derived_from_drawn_income_agree_with_the_rule(
    monkeypatch,
) -> None:
    """The Schedule D memo and the passive part follow their parents to zero."""

    person, records = _transfer(
        monkeypatch,
        **{
            _S: [1_000.0] * 4,
            _P: [500.0] * 4,
            _PASSIVE: [200.0] * 4,
            _LONG_TERM: [8_000.0] * 4,
            _NON_SCHEDULE_D: [0.0] * 4,
        },
    )

    share = load_capital_gain_distribution_shares().schedule_d_cgd_share_of_lt_net_gains
    for column in (_LONG_TERM, _MEMO, _PASSIVE, _P):
        assert person.loc[_YOUNG, column].eq(0.0).all(), column
    assert person.loc[~_YOUNG, _LONG_TERM].eq(8_000.0).all()
    np.testing.assert_allclose(person.loc[~_YOUNG, _MEMO], float(share) * 8_000.0)
    assert person.loc[~_YOUNG, _PASSIVE].eq(200.0).all()
    # The memo is derived after the rule, so there is nothing to take out of it.
    assert records[_MEMO].under_15_income is None
    assert records[_LONG_TERM].under_15_income["people_cleared"] == 3


# ---------------------------------------------------------------------------
# What the rule covers, and the transfer's identity

#: Every person column a declared plan draws and the rule leaves alone.
_LEFT_OUT = {
    "children do receive it": (
        "social_security_dependents",
        "social_security_disability",
        "social_security_retirement",
        "social_security_survivors",
        "ssi",
    ),
    "a deduction or an expense, not income": (
        "alimony_expense",
        "casualty_loss",
        "charitable_cash_donations",
        "charitable_non_cash_donations",
        "child_support_expense",
        "educator_expense",
        "home_mortgage_interest",
        "investment_interest_expense",
        "other_medical_expenses",
        "over_the_counter_health_expenses",
        "health_insurance_premiums_without_medicare_part_b",
        "pre_subsidy_care_expenses",
        "pre_subsidy_rent",
        "qualified_tuition_expenses",
        "student_loan_interest",
        "unreimbursed_business_employee_expenses",
    ),
    "a contribution out of income": (
        "roth_401k_contributions_desired",
        "roth_ira_contributions_desired",
        "self_employed_pension_contributions_desired",
        "traditional_401k_contributions_desired",
        "traditional_ira_contributions_desired",
    ),
    "paid by an employer to an insurer": ("employer_sponsored_insurance_premiums",),
    "an asset": ("bank_account_assets", "bond_assets", "stock_assets"),
    "time worked or out of work": (
        "hours_worked_last_week",
        "weekly_hours_worked_before_lsr",
        "weeks_unemployed",
    ),
    "health coverage": (
        "has_champva_health_coverage_at_interview",
        "has_esi",
        "has_indian_health_service_coverage_at_interview",
        "has_marketplace_health_coverage_at_interview",
        "has_medicaid_health_coverage_at_interview",
        "has_non_marketplace_direct_purchase_health_coverage_at_interview",
        "has_other_means_tested_health_coverage_at_interview",
        "has_tricare_health_coverage_at_interview",
        "has_va_health_coverage_at_interview",
    ),
    "a fact about the person or a receipt flag": (
        "immigration_status_str",
        "is_blind",
        "is_disabled",
        "is_incapable_of_self_care",
        "is_pregnant",
        "is_separated",
        "is_surviving_spouse",
        "own_children_in_household",
        "previous_year_income_available",
        "receives_wic",
        "ssn_card_type",
        "years_since_us_entry",
    ),
    "schooling": (
        "attends_eligible_educational_institution_for_american_opportunity_credit",
        "attends_eligible_educational_institution_for_lifetime_learning_credit",
        "has_american_opportunity_credit_1098_t_or_exception",
        "has_american_opportunity_credit_institution_ein",
        "has_lifetime_learning_credit_1098_t_or_exception",
        "is_enrolled_at_least_half_time_for_american_opportunity_credit",
        "is_full_time_college_student",
        "is_pursuing_credential_for_american_opportunity_credit",
    ),
    "take-up, which decides a program and not an amount": (
        "takes_up_ak_permanent_fund_dividend_if_eligible",
        "takes_up_basic_health_program_if_eligible",
        "takes_up_chip_if_eligible",
        "takes_up_csfp_if_eligible",
        "takes_up_early_head_start_if_eligible",
        "takes_up_head_start_if_eligible",
        "takes_up_medicaid_if_eligible",
        "takes_up_medicare_if_eligible",
        "takes_up_medicare_part_d_if_eligible",
        "takes_up_part_d_lis_if_eligible",
        "takes_up_ssi_if_eligible",
        "takes_up_wic_if_eligible",
    ),
}


def _planned_person_targets() -> set[str]:
    plans = (
        declared_acs_transfer_target_families(),
        stacked_spine.CANONICAL_STACKED_DECLARED_SURFACE,
        acs_local_hours_transfer_target_families(),
        acs_local_income_transfer_target_families(),
        acs_local_esi_premium_transfer_target_families(),
        {"person": ACS_LOCAL_WEEKS_DEFERRALS_FAMILIES},
    )
    return {
        target
        for plan in plans
        for targets in plan["person"].values()
        for target in targets
    }


def test_every_planned_person_target_is_covered_or_left_out_for_a_reason() -> None:
    planned = _planned_person_targets()
    covered = set(ACS_INCOME_UNIVERSE_INPUTS)
    left_out = [column for columns in _LEFT_OUT.values() for column in columns]

    assert len(left_out) == len(set(left_out))
    assert len(ACS_INCOME_UNIVERSE_INPUTS) == len(covered)
    assert covered.isdisjoint(left_out)
    assert planned - covered == set(left_out)
    # The exempt subset follows the total and never has a separate fit.
    derived = stacked_spine.CANONICAL_STACKED_DECLARED_SURFACE["person"][
        "derived_transfer"
    ]
    assert "tax_exempt_disability_benefits" in derived
    assert "tax_exempt_disability_benefits" in covered
    assert covered - planned == {
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
    }
    assert covered - planned <= set(ACS_NATIVE_PERSON_INPUTS)


def test_the_rule_covers_every_business_column() -> None:
    assert set(US_QBI_OUTPUT_COLUMNS) <= set(ACS_INCOME_UNIVERSE_INPUTS)
    assert set(ACS_INCOME_UNIVERSE_FLAG_INPUTS) < set(US_QBI_OUTPUT_COLUMNS)


@pytest.mark.parametrize("lane", [False, True], ids=["shared", "semp_lane"])
@pytest.mark.parametrize(
    "targets",
    [("bank_account_assets",), (_P, _S), tuple(sorted(ACS_INCOME_UNIVERSE_INPUTS))],
    ids=["no_income", "partnership", "all_income"],
)
def test_every_transfer_contract_binds_the_rule(targets, lane) -> None:
    contract = acs_transfer_execution_contract_identity(
        targets=targets, semp_covers_partnership_income=lane
    )

    assert contract["post_transfer_structure"]["under_15_income"] == {
        "enabled": True,
        "age": "age",
        "minimum_age": 15,
        "amounts": list(ACS_INCOME_UNIVERSE_AMOUNT_INPUTS),
        "flags": list(ACS_INCOME_UNIVERSE_FLAG_INPUTS),
        "operation": "set_amounts_to_zero_and_flags_to_false",
        "order": "before_every_other_post_transfer_step",
        "mutable_rows": "newly_imputed_cells_below_the_minimum_age",
        "refuse": ["age_not_finite_on_a_newly_imputed_cell"],
        "receipt": "cleared_draws_net_and_absolute",
    }


def test_the_contract_identity_follows_the_age_and_the_columns(monkeypatch) -> None:
    identity = acs_transfer_execution_contract_identity()["sha256"]

    with monkeypatch.context() as patch:
        patch.setattr(acs_transfer_module, "ACS_INCOME_UNIVERSE_MIN_AGE", 14)
        assert acs_transfer_execution_contract_identity()["sha256"] != identity
    with monkeypatch.context() as patch:
        patch.setattr(
            acs_transfer_module,
            "ACS_INCOME_UNIVERSE_AMOUNT_INPUTS",
            ACS_INCOME_UNIVERSE_AMOUNT_INPUTS[1:],
        )
        assert acs_transfer_execution_contract_identity()["sha256"] != identity
    assert ACS_INCOME_UNIVERSE_MIN_AGE == 15
    assert acs_transfer_execution_contract_identity()["sha256"] == identity
