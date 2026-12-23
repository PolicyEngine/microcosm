"""The donor money report on six invented people."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.adapters.axiom import BE_SCHEMA
from tools import report_be_money as report

_COLUMNS = {"person": ["employment_income", "rental_income"], "household": ["rent"]}


def _tables():
    household = pd.DataFrame(
        {
            "household_id": [1, 2, 3],
            "source_household_id": ["a", "a", "b"],
            "donor_support_stratum": ["us:asec", "us:puf_tax_detail", "us:asec"],
            "rent": [1000.0, 1000.0, 0.0],
        }
    )
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5, 6],
            "person_household_id": [1, 1, 2, 2, 3, 3],
            "age": [40, 10, 40, 10, 50, 20],
            "parent_1_person_id": pd.array([None, 1, None, 3, None, 5], dtype="Int64"),
            "parent_2_person_id": pd.array([None] * 6, dtype="Int64"),
            "enrolled_full_time": [False, True, False, True, False, True],
            "employment_income": [100.0, 0.0, 100.0, 0.0, 200.0, 10.0],
            "rental_income": [0.0, 0.0, -5.0, 30.0, 7.0, 0.0],
        }
    )
    return person, household, [2.0, 3.0, 1.0]


def test_the_report_splits_each_column_by_donor_half_and_holder():
    result = report.money_report(*_tables(), _COLUMNS)
    assert result["households_by_donor_stratum"] == {
        "us:asec": 3.0,
        "us:puf_tax_detail": 3.0,
    }
    assert result["source_households"] == 2
    assert result["source_households_in_every_stratum"] == 1
    rent = result["columns"]["person.rental_income"]
    assert rent["label"] == report.RENTAL_LABEL
    assert rent["all"] == {
        "total": 82.0,
        "positive": 97.0,
        "negative": -15.0,
        "weighted_count_nonzero": 7.0,
    }
    # Worked out by hand: weights 2, 3 and 1 on households 1, 2 and 3.
    assert rent["by_donor_stratum"] == {
        "us:asec": {
            "total": 7.0,
            "positive": 7.0,
            "negative": 0.0,
            "weighted_count_nonzero": 1.0,
        },
        "us:puf_tax_detail": {
            "total": 75.0,
            "positive": 90.0,
            "negative": -15.0,
            "weighted_count_nonzero": 6.0,
        },
    }
    assert rent["held_by"]["under_18"]["us:puf_tax_detail"]["total"] == 90.0
    assert rent["held_by"]["under_18"]["us:asec"]["total"] == 0.0
    pay = result["columns"]["person.employment_income"]
    assert pay["label"] == report.PAY_LABEL
    assert {half: row["total"] for half, row in pay["by_donor_stratum"].items()} == {
        "us:asec": 410.0,
        "us:puf_tax_detail": 300.0,
    }
    # The 20-year-old student with a parent at home isn't under 18.
    assert pay["held_by"]["likely_dependents"]["us:asec"]["total"] == 10.0
    assert pay["held_by"]["under_18"]["us:asec"]["total"] == 0.0
    paid = result["columns"]["household.rent"]
    assert paid["all"]["total"] == 5000.0
    assert {half: row["total"] for half, row in paid["by_donor_stratum"].items()} == {
        "us:asec": 2000.0,
        "us:puf_tax_detail": 3000.0,
    }
    assert "held_by" not in result["columns"]["household.rent"]


def test_the_report_refuses_a_missing_amount_or_an_unknown_household():
    person, household, weights = _tables()
    person.loc[0, "rental_income"] = float("nan")
    with pytest.raises(ValueError, match="person.rental_income holds a missing"):
        report.money_report(person, household, weights, _COLUMNS)
    person, household, weights = _tables()
    person.loc[0, "person_household_id"] = 9
    with pytest.raises(ValueError, match="belong to a household"):
        report.money_report(person, household, weights, _COLUMNS)


def _frame():
    person, household, weights = _tables()
    return Frame(
        {"person": person, "household": household},
        BE_SCHEMA,
        {"household": Weights(np.array(weights), WeightKind.CALIBRATED)},
    )


def test_the_report_marks_capital_gains_as_unusable():
    person, household, weights = _tables()
    person["realized_capital_gains"] = [0.0, 0.0, 9.0, 0.0, 1.0, 0.0]
    columns = {**_COLUMNS, "person": ["realized_capital_gains"]}
    result = report.money_report(person, household, weights, columns)
    gains = result["columns"]["person.realized_capital_gains"]
    assert gains["label"] == report.GAINS_LABEL
    assert gains["label"].endswith("Don't use.")
    assert gains["all"]["total"] == 28.0


_DECLARED = {**_COLUMNS, "person": ["rental_income"]}


def test_the_report_reads_a_built_frame():
    # A Frame refuses tables whose id or membership columns have other names.
    assert BE_SCHEMA.membership_column("household") == "person_household_id"
    assert report.frame_report(_frame(), _DECLARED) == report.money_report(
        *_tables(), _COLUMNS
    )
