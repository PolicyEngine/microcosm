"""Invented ACS people with known survey answers and tax draws."""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import acs_local_dependent_income as income
from microcosm.build.us_runtime.acs_income_universe import (
    ACS_INCOME_UNIVERSE_AMOUNT_INPUTS as AMOUNTS,
)
from microcosm.build.us_runtime.acs_income_universe import (
    ACS_INCOME_UNIVERSE_FLAG_INPUTS as FLAGS,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_INVESTMENT = "acs_interest_dividend_rental_income"
_RETIREMENT = "acs_retirement_income"


def _person(age=20, role="DEPENDENT", investment=0.0, retirement=0.0, **draws):
    return {
        **dict.fromkeys(AMOUNTS, 0.0),
        **dict.fromkeys(FLAGS, False),
        "age": age,
        "tax_unit_role_input": role,
        _INVESTMENT: investment,
        _RETIREMENT: retirement,
        "OIP": 0.0,
        "ADJINC": 1_000_000.0,
        "social_security_dependents": 900.0,
        "ssi": 100.0,
        "bank_account_assets": 300.0,
        "health_insurance_premiums": 15.0,
        **draws,
    }


def _frame(*people) -> Frame:
    ids = np.arange(1, len(people) + 1)
    person = pd.DataFrame(people).assign(person_id=ids)
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity != "person":
            person[f"person_{entity}_id"] = ids
            tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    return Frame(
        tables, US_SCHEMA, {"household": Weights(ids * 10.0, WeightKind.DESIGN)}
    )


_CASES = [
    (
        _person(
            investment=300,
            taxable_interest_income=12_000.0,
            qualified_dividend_income=3_000.0,
        ),
        {"taxable_interest_income": 240, "qualified_dividend_income": 60},
    ),
    (_person(30, taxable_private_pension_income=50_000.0), {}),
    (_person(investment=500), {"taxable_interest_income": 500}),
    (_person(retirement=800), {"taxable_private_pension_income": 800}),
    (
        _person(investment=-2_000, taxable_interest_income=100.0),
        {"rental_income": -2_000},
    ),
    (
        _person(investment=400, taxable_interest_income=800.0, rental_income=-700.0),
        {"taxable_interest_income": 400},
    ),
    (
        _person(
            60,
            retirement=6_000,
            taxable_401k_distributions=9_000.0,
            taxable_public_pension_income=3_000.0,
            taxable_federal_pension_income=1_500.0,
        ),
        {
            "taxable_401k_distributions": 4_500,
            "taxable_public_pension_income": 1_500,
            "taxable_federal_pension_income": 750,
        },
    ),
    (
        _person(
            s_corp_income=1_000_000.0,
            long_term_capital_gains_before_response=-400_000.0,
            w2_wages_from_qualified_business=70_000.0,
            **dict.fromkeys(FLAGS, True),
        ),
        {},
    ),
    (_person(partnership_income=20_000.0), {}),
    (
        _person(
            self_employment_income_before_lsr=8_000.0,
            partnership_income=20_000.0,
            farm_income=-5_000.0,
        ),
        {"self_employment_income_before_lsr": 8_000},
    ),
    (_person(alimony_income=5_000.0), {}),
    (
        _person(
            OIP=1_000,
            ADJINC=1_010_000,
            alimony_income=5_000.0,
            miscellaneous_income=-300.0,
        ),
        {"alimony_income": 1_010},
    ),
    (
        _person(OIP=2_000, alimony_income=500.0, unemployment_compensation=1_500.0),
        {"alimony_income": 500, "unemployment_compensation": 1_500},
    ),
    (
        _person(
            14,
            investment=np.nan,
            retirement=np.nan,
            OIP=np.nan,
            miscellaneous_income=-400_000.0,
            workers_compensation=900.0,
        ),
        {},
    ),
]


@pytest.mark.parametrize("case", range(1, 15))
def test_own_answers(case) -> None:
    draws, expected = _CASES[case - 1]
    frame = _frame(draws)
    original = frame.person.copy(deep=True)
    want = original.copy()
    for column in AMOUNTS:
        want[column] = float(expected.get(column, 0))
    for column in FLAGS:
        want[column] = False
    # Check the counterfactual on exactly the same people and all 58 inputs.
    assert original.equals(want) == (case == 13)
    done, _ = income.with_acs_local_dependent_income(frame)
    pd.testing.assert_frame_equal(
        done.person, want, check_exact=False, rtol=0, atol=1e-9
    )
    pd.testing.assert_frame_equal(frame.person, original, check_exact=True)


@pytest.mark.parametrize("role", ["HEAD", "spouse", b"head"])
def test_filers_keep_the_same_draws_except_under_15(role) -> None:
    frame = _frame(*(person | {"tax_unit_role_input": role} for person, _ in _CASES))
    done, receipt = income.with_acs_local_dependent_income(frame)
    pd.testing.assert_frame_equal(
        done.person.iloc[:-1], frame.person.iloc[:-1], check_exact=True
    )
    assert (done.person.iloc[-1][list(AMOUNTS)] == 0).all()
    assert receipt["untouched_people"] == 13
    assert len(receipt["untouched_before_sha256"]) == 64
    assert receipt["untouched_before_sha256"] == receipt["untouched_after_sha256"]


def test_reordering_and_reapplication_are_exact() -> None:
    frame = _frame(
        *(person for person, _ in _CASES),
        _person(
            15,
            role=b"dependent",
            investment=1,
            taxable_interest_income=2.0,
            estate_income=5.0,
        ),
        _person(
            24,
            retirement=401,
            taxable_public_pension_income=43.0,
            taxable_federal_pension_income=50.0,
        ),
        _person(25, OIP=800, alimony_income=300.0, miscellaneous_income=700.0),
        _person(role="SPOUSE", rental_income=-700.0),
    )
    done, _ = income.with_acs_local_dependent_income(frame)
    assert done.person["estate_income"].iloc[-4] == pytest.approx(5 / 7)
    assert done.person["taxable_federal_pension_income"].iloc[-3] == pytest.approx(401)
    assert done.person["alimony_income"].iloc[-2] == pytest.approx(240)
    assert done.person["miscellaneous_income"].iloc[-2] == pytest.approx(560)
    again, receipt = income.with_acs_local_dependent_income(done)
    assert receipt["under_15_cleared"]["people"] == 0
    pd.testing.assert_frame_equal(again.person, done.person, check_exact=True)
    reversed_frame = frame.replace_tables(
        person=frame.person.iloc[::-1].reset_index(drop=True)
    )
    reversed_done, _ = income.with_acs_local_dependent_income(reversed_frame)
    pd.testing.assert_frame_equal(
        reversed_done.person.iloc[::-1].reset_index(drop=True),
        done.person,
        check_exact=True,
    )


@pytest.mark.parametrize(
    ("column", "bad", "reason"),
    [
        ("tax_unit_role_input", None, "tax_unit_role_input"),
        ("tax_unit_role_input", "CHILD", "tax_unit_role_input"),
        ("tax_unit_role_input", "ſpouſe", "tax_unit_role_input"),
        ("age", np.nan, "age"),
        (_INVESTMENT, np.nan, _INVESTMENT),
        (_RETIREMENT, "", _RETIREMENT),
        ("OIP", np.nan, "OIP"),
        (_RETIREMENT, -1, "negative retirement"),
        ("ADJINC", np.nan, "ADJINC"),
    ],
)
def test_refusals_count_people(column, bad, reason) -> None:
    broken = _person(15) | {column: bad}
    with pytest.raises(ValueError, match=f"^2 ACS .*{reason}"):
        income.with_acs_local_dependent_income(_frame(_person(), broken, broken))


@pytest.mark.parametrize("age", [10, 20, 40])
def test_an_amount_that_is_not_a_number_is_refused_and_not_read_as_blank(age) -> None:
    """A child's blank answer passes, so text can't be read as one."""
    role = "HEAD" if age == 40 else "DEPENDENT"
    filer = _person(
        40,
        role="HEAD",
        taxable_interest_income=20.0,
        taxable_private_pension_income=40.0,
        alimony_income=60.0,
    )
    people = [_person(age, role=role, taxable_interest_income=0.0), filer]
    done, receipt = income.with_acs_local_dependent_income(_frame(*people))
    problem = "1 ACS taxable_interest_income value(s) aren't numbers."

    people[0]["taxable_interest_income"] = "1,000"
    with pytest.raises(ValueError, match=re.escape(problem)):
        income.with_acs_local_dependent_income(_frame(*people))

    person = done.person.astype({"taxable_interest_income": object})
    person.loc[0, "taxable_interest_income"] = "1,000"
    gate = income.acs_local_dependent_income_signal_gate(
        done.replace_tables(person=person),
        acs_rows=np.ones(2, dtype=bool),
        receipt=receipt,
    )
    assert problem in gate.failures


def _summary(receipt, **gate) -> dict:
    key = income.ACS_LOCAL_DEPENDENT_INCOME_KEY
    passing = {"name": f"{key}_signal", "passed": True, "failures": []}
    return {key: receipt, f"{key}_gate": passing | gate}


def test_only_a_current_receipt_and_passing_gate_show_that_the_step_ran() -> None:
    failures = income.acs_local_dependent_income_record_failures
    _, receipt = income.with_acs_local_dependent_income(
        _frame(_person(40, role="HEAD"))
    )
    # A file with no dependents is a valid one.
    assert receipt["dependents_15_plus"] == 0
    assert failures(json.loads(json.dumps(_summary(receipt)))) == []
    key = income.ACS_LOCAL_DEPENDENT_INCOME_KEY
    broken = [
        {},
        _summary(None),
        _summary({}),
        _summary({k: v for k, v in receipt.items() if k != "method"}),
        _summary(receipt | {"method": "own_answers_v1"}),
        _summary(receipt | {"dependents_15_plus": -1}),
        _summary(receipt | {"dependents_15_plus": True}),
        _summary(receipt | {"untouched_after_sha256": "f" * 64}),
        _summary(receipt | {"untouched_before_sha256": None}),
        {key: receipt},
        _summary(receipt, passed=False),
        _summary(receipt, passed="true"),
        _summary(receipt, failures=["1 ACS dependents violate the other answer."]),
        _summary(receipt, name="acs_local_income_transfer_signal"),
    ]
    for summary in broken:
        assert failures(summary), summary


def test_every_universe_input_is_classified_once() -> None:
    classified = (*income.ACS_LOCAL_DEPENDENT_INCOME_COLUMNS, *income._PRESERVED)
    assert len(AMOUNTS) == 50
    assert len(FLAGS) == 8
    assert len(set(classified)) == len(classified)
    assert Counter(classified) == Counter((*AMOUNTS, *FLAGS))
    assert income._ZERO_GROUPS["flags"] == FLAGS


def test_all_zero_and_preserved_columns_with_nonzero_draws() -> None:
    draws = _person(**dict.fromkeys(AMOUNTS, 75.0), **dict.fromkeys(FLAGS, True))
    frame = _frame(draws, draws | {"age": 14})
    done, receipt = income.with_acs_local_dependent_income(frame)
    keep = {
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
        "self_employment_income_last_year",
        "unemployment_compensation",
        "workers_compensation",
        "strike_benefits",
        "veterans_benefits",
        "child_support_received",
        "educational_assistance",
    }
    for column in AMOUNTS:
        assert done.person[column].tolist() == [75 if column in keep else 0, 0]
    assert not done.person[list(FLAGS)].any().any()
    assert receipt["under_15_cleared"] == {"people": 1, "weighted_people": 20.0}


@pytest.mark.parametrize("group", ["investment", "retirement", "other"])
def test_partial_groups_work_but_empty_groups_fail(group) -> None:
    frame = _frame(_person(investment=20, retirement=30))
    missing = ["estate_income", "disability_benefits", "business_is_sstb"]
    partial = frame.replace_tables(person=frame.person.drop(columns=missing))
    done, receipt = income.with_acs_local_dependent_income(partial)
    assert receipt["skipped_columns"] == missing
    assert set(done.person) == set(partial.person)
    assert done.person["taxable_interest_income"].item() == 20
    assert done.person["taxable_private_pension_income"].item() == 30
    absent = frame.person.drop(columns=list(income._ANSWER_GROUPS[group]))
    with pytest.raises(ValueError, match=f"no {group} columns"):
        income.with_acs_local_dependent_income(frame.replace_tables(person=absent))


def test_short_plan_uses_available_columns_without_creating_a_missing_one() -> None:
    frame = _frame(_person(investment=30, retirement=80), _person(investment=-100))
    omitted = [
        "taxable_interest_income",
        "rental_income",
        "taxable_private_pension_income",
    ]
    partial = frame.replace_tables(person=frame.person.drop(columns=omitted))
    done, receipt = income.with_acs_local_dependent_income(partial)
    assert receipt["skipped_columns"] == omitted
    assert set(done.person) == set(partial.person)
    assert done.person["tax_exempt_interest_income"].tolist() == [30.0, 0.0]
    assert done.person["tax_exempt_private_pension_income"].tolist() == [80.0, 0.0]
    assert done.person["farm_rent_income"].tolist() == [0.0, -100.0]
    no_rent = partial.person.drop(columns="farm_rent_income")
    with pytest.raises(ValueError, match="Missing rent column for 1 negative"):
        income.with_acs_local_dependent_income(partial.replace_tables(person=no_rent))


def test_integer_draws_can_split_to_fractional_dollars() -> None:
    frame = _frame(
        _person(investment=1, taxable_interest_income=3, qualified_dividend_income=1),
        _person(role="HEAD", taxable_interest_income=33, qualified_dividend_income=11),
    )
    done, receipt = income.with_acs_local_dependent_income(frame)
    assert done.person["taxable_interest_income"].tolist() == [0.75, 33]
    assert done.person["qualified_dividend_income"].tolist() == [0.25, 11]
    assert receipt["untouched_before_sha256"] == receipt["untouched_after_sha256"]


def test_a_childs_native_blanks_stay_blank_and_pass_the_gate() -> None:
    blanks = {
        "employment_income_before_lsr": np.nan,
        "self_employment_income_before_lsr": np.nan,
    }
    frame = _frame(
        _person(10, **blanks, taxable_interest_income=70.0),
        _person(11, **blanks),
        _person(20, investment=300, taxable_interest_income=10.0),
        _person(
            40,
            role="HEAD",
            taxable_interest_income=20.0,
            taxable_private_pension_income=40.0,
            alimony_income=60.0,
        ),
    )
    done, receipt = income.with_acs_local_dependent_income(frame)
    assert done.person.loc[:1, list(blanks)].isna().all(axis=None)
    assert done.person.loc[0, "taxable_interest_income"] == 0
    assert receipt["under_15_cleared"] == {"people": 1, "weighted_people": 10.0}
    gate = income.acs_local_dependent_income_signal_gate(
        done, acs_rows=np.ones(4, dtype=bool), receipt=receipt
    )
    assert gate.passed, gate.failures


def test_receipt_keeps_signs_age_bands_and_design_weights() -> None:
    frame = _frame(
        _person(
            15, investment=300, taxable_interest_income=1_000.0, rental_income=-100.0
        ),
        _person(18, retirement=500, taxable_private_pension_income=100.0),
        _person(24, retirement=800),
        _person(25, investment=-200, s_corp_income=-50.0, business_is_sstb=True),
        _person(14, workers_compensation=900.0, miscellaneous_income=-400.0),
        _person(12, employment_income_before_lsr=np.nan),
        _person(35, role="HEAD", taxable_interest_income=3_000.0),
    )
    _, receipt = income.with_acs_local_dependent_income(frame)
    json.dumps(receipt, allow_nan=False)
    columns = receipt["columns"]
    assert set(columns) == set(AMOUNTS) | set(FLAGS)
    assert columns["taxable_interest_income"]["before"]["positive"]["dollars"] == 1_000
    assert (
        columns["taxable_interest_income"]["after"]["positive"]["weighted_dollars"]
        == 3_000
    )
    assert columns["s_corp_income"]["before"]["negative"]["weighted_dollars"] == -2_000
    assert columns["business_is_sstb"]["before"]["weighted_people"] == 40
    assert (
        columns["taxable_private_pension_income"]["fallback"]["weighted_dollars"]
        == 24_000
    )
    assert columns["rental_income"]["negative_answers"]["people"] == 1
    assert columns["taxable_interest_income"]["above_answer"]["dollars"] == 700
    groups = receipt["groups_by_age"]
    young = groups["investment"]["15_to_17"]
    assert young["before"]["negative"]["weighted_dollars"] == -1_000
    assert young["above_answer"] == {
        "people": 1,
        "weighted_people": 10,
        "dollars": 700,
        "weighted_dollars": 7_000,
    }
    older = groups["investment"]["25_plus"]
    assert older["negative_answers"]["weighted_dollars"] == -8_000
    assert older["after"]["negative"]["people"] == 1
    pensions = groups["retirement"]["18_to_24"]
    assert pensions["raised_to_answer"]["weighted_dollars"] == 32_000
    assert pensions["fallback"]["people"] == 1
    assert pensions["fallback"]["weighted_people"] == 30
    assert receipt["under_15_cleared"] == {"people": 1, "weighted_people": 50}
    assert (
        receipt["under_15_before_clearing"]["miscellaneous_income"]["negative"][
            "dollars"
        ]
        == -400
    )


@pytest.mark.parametrize(
    ("row", "column", "bad"),
    [
        (0, "taxable_interest_income", 299.99),
        (0, "taxable_public_pension_income", 0.0),
        (0, "taxable_federal_pension_income", 301.0),
        (0, "miscellaneous_income", 2_000.0),
        (0, "s_corp_income", -0.01),
        (0, "partnership_income", 1.0),
        (0, "business_is_sstb", True),
        (1, "workers_compensation", 0.01),
        (2, "taxable_interest_income", 0.0),
        (2, "taxable_private_pension_income", 0.0),
        (2, "alimony_income", 0.0),
    ],
)
def test_gate_rechecks_staging_and_ignores_non_acs_rows(row, column, bad) -> None:
    filer = _person(
        role="HEAD",
        taxable_interest_income=10.0,
        taxable_private_pension_income=1.0,
        alimony_income=5.0,
    )
    frame = _frame(
        _person(
            investment=300,
            retirement=300,
            taxable_public_pension_income=500.0,
            OIP=2_000,
            alimony_income=500.0,
        ),
        _person(14),
        filer,
    )
    done, receipt = income.with_acs_local_dependent_income(frame)
    pool = _frame(
        *done.person.to_dict("records"), filer | {"tax_unit_role_input": "INVALID"}
    )
    pooled = pool.person.copy()
    selected = np.array([True, True, True, False])

    def gate(data, evidence):
        return income.acs_local_dependent_income_signal_gate(
            pool.replace_tables(person=data), acs_rows=selected, receipt=evidence
        )

    assert gate(pooled, receipt).passed
    assert not gate(pooled, None).passed
    assert not gate(pooled, receipt | {"method": "own_answers_v1"}).passed
    assert not gate(pooled, receipt | {"untouched_after_sha256": "f" * 64}).passed
    pooled.loc[row, column] = bad
    assert not gate(pooled, receipt).passed


def test_own_investment_splits_spouses_separately_and_preserves_blanks():
    from microcosm.build.us_runtime.acs_own_investment import (
        PARTS,
        require_own_investment,
        with_own_investment,
    )

    people = [
        _person(
            41,
            "HEAD",
            300,
            taxable_interest_income=800.0,
            rental_income=400.0,
            employment_income_before_lsr=1000.0,
        ),
        _person(40, "SPOUSE", -60, estate_income=20.0, taxable_401k_distributions=50.0),
        _person(18, investment=40, rental_income=40.0),
        _person(35, "HEAD", np.nan, rental_income=55.0),
        _person(15, "HEAD", 80),
        _person(14, "HEAD", 500),
    ]
    person = pd.DataFrame(people).assign(person_id=np.arange(1, 7))
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity != "person":
            person[f"person_{entity}_id"] = [1, 1, 1, 2, 3, 4]
            tables[entity] = pd.DataFrame({f"{entity}_id": [1, 2, 3, 4]})
    tables["household"]["state_fips"] = [6, 36, 36, 36]
    frame = Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.array([2.0, 3.0, 4.0, 5.0]), WeightKind.DESIGN)},
    )
    expected = person.copy()
    expected.loc[0, ["taxable_interest_income", "rental_income"]] = [200, 100]
    expected.loc[1, ["estate_income", "rental_income"]] = [0, -60]
    expected.loc[4, "taxable_interest_income"] = 80
    done, receipt = with_own_investment(frame)
    pd.testing.assert_frame_equal(done.person, expected, check_exact=True)
    assert receipt["answered"] == 3
    assert set(receipt["all"]) == set(PARTS)
    rent = receipt["states"]["06"]["rental_income"]
    assert rent["before"]["positive"]["weighted_dollars"] == 880
    assert rent["after"]["negative"]["weighted_people"] == 2
    assert rent["after"]["negative"]["weighted_dollars"] == -120
    total = receipt["all"]["rental_income"]["after"]
    assert total["positive"]["weighted_dollars"] == 445
    json.dumps(receipt, allow_nan=False)
    for row in range(len(person)):
        damaged = done.person.copy()
        damaged.loc[row, "rental_income"] += 1
        with pytest.raises(ValueError, match="investment"):
            require_own_investment(damaged, np.ones(len(person), bool), before=person)


def test_staging_checks_after_own_investment():
    from microcosm.build.us_runtime.acs_own_investment import (
        require_own_investment,
        with_own_investment,
    )

    frame = _frame(
        _person(
            48,
            "HEAD",
            200,
            taxable_interest_income=100.0,
            taxable_private_pension_income=50.0,
            alimony_income=10.0,
        ),
        _person(41, "HEAD", 50, qualified_dividend_income=100.0),
        _person(38, "HEAD", 100, rental_income=100.0),
        _person(47, "SPOUSE", -60, rental_income=20.0),
        _person(18, investment=40, taxable_interest_income=80.0),
    )
    frame = frame.replace_tables(
        household=frame.table("household").assign(state_fips=6)
    )
    split, receipt = income.with_acs_local_dependent_income(frame)
    staged, _ = with_own_investment(split)
    # Each positive answer has one draw, so that component gets the full answer.
    assert staged.person["taxable_interest_income"].tolist() == [
        200.0000,
        0.0000,
        0.0000,
        0.0000,
        40.0000,
    ]
    assert staged.person.at[1, "qualified_dividend_income"] == 50.0000
    assert staged.person.at[2, "rental_income"] == 100.0000
    assert staged.person.at[3, "rental_income"] == -60.0000

    rows = np.ones(len(staged.person), dtype=bool)
    gate = income.acs_local_dependent_income_signal_gate(
        staged, acs_rows=rows, receipt=receipt
    )
    assert gate.passed, gate.failures
    require_own_investment(staged.person, rows)

    damaged = staged.person.copy()
    damaged.at[4, "taxable_interest_income"] += 1
    gate = income.acs_local_dependent_income_signal_gate(
        staged.replace_tables(person=damaged), acs_rows=rows, receipt=receipt
    )
    assert not gate.passed
    assert "1 ACS dependents violate the investment answer." in gate.failures
