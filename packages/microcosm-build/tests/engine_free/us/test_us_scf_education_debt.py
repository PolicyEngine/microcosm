"""SCF 2025 federal student loan stage tests (microcosm#1073).

Federal education debt reads the 2025 SCF: per-loan federal flags, whose
education each loan paid for, the year borrowed and the program financed. The
stage writes four person inputs that policyengine-us#9721 and #9724 add.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.scf_education_debt as education_debt
from microcosm.build.us_runtime import educational_attainment as ea
from microcosm.build.us_runtime.scf_education_debt import (
    SCF_2025_FULL_EXTRACT,
    SCF_2025_SUMMARY_EXTRACT,
    SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR,
    SCF_EDUCATION_DEBT_ATTAINMENT_PREDICTORS,
    SCF_EDUCATION_DEBT_COMPOSITION_TARGETS,
    SCF_EDUCATION_DEBT_HOLDER_SHARE_TARGETS,
    SCF_EDUCATION_DEBT_PREDICTORS,
    SCF_EDUCATION_DEBT_TOTAL_TARGET,
    SCF_EDUCATION_LOAN_AMOUNT_BORROWED_COLUMNS,
    SCF_EDUCATION_LOAN_BALANCE_COLUMNS,
    SCF_EDUCATION_LOAN_FEDERAL_COLUMNS,
    SCF_EDUCATION_LOAN_PROGRAM_COLUMNS,
    SCF_EDUCATION_LOAN_REMAINING_BALANCE_COLUMN,
    SCF_EDUCATION_LOAN_WHOSE_COLUMNS,
    SCF_EDUCATION_LOAN_YEAR_COLUMNS,
    SCF_HOUSEHOLD_LISTING_AGE_COLUMNS,
    SCF_HOUSEHOLD_LISTING_RELATIONSHIP_COLUMNS,
    US_SCF_EDUCATION_DEBT_OUTPUT_COLUMNS,
    ScfPublicFile,
    derive_scf_education_debt_targets,
    draw_scf_education_debt_households,
    education_debt_attainment_table,
    education_debt_fit_table,
    fetch_scf_public_file,
    impute_us_scf_education_debt,
    load_scf_2025_education_debt_donor,
    scf_education_debt_composition_predictors,
    scf_education_debt_donor_fit_table,
    us_scf_education_debt_fit_table,
    us_scf_education_debt_signal_gate,
    us_scf_education_debt_stage_spec,
    us_scf_education_debt_summary,
    with_us_scf_education_debt_inputs,
)
from microcosm.build.us_runtime.scf_wealth import SCF_WEALTH_PREDICTORS
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_declared_thresholds import at_declared_thresholds

# The battery calls these at the thresholds us/checks.json declares.
us_scf_education_debt_signal_gate = at_declared_thresholds(
    us_scf_education_debt_signal_gate, "us_national_scf_education_debt"
)
us_scf_education_debt_summary = at_declared_thresholds(
    us_scf_education_debt_summary, "us_national_scf_education_debt"
)

TIME_PERIOD = 2024
_DONOR_WEIGHT_COLUMN = "scf_weight"
_LOAN_ITEMS = {
    "balance": SCF_EDUCATION_LOAN_BALANCE_COLUMNS,
    "federal": SCF_EDUCATION_LOAN_FEDERAL_COLUMNS,
    "whose": SCF_EDUCATION_LOAN_WHOSE_COLUMNS,
    "year": SCF_EDUCATION_LOAN_YEAR_COLUMNS,
    "program": SCF_EDUCATION_LOAN_PROGRAM_COLUMNS,
    "borrowed": SCF_EDUCATION_LOAN_AMOUNT_BORROWED_COLUMNS,
}


def _family(
    *loans: dict[str, float],
    remaining: float = 0.0,
    reversed_codes: bool = False,
    listed: tuple[tuple[int, int], ...] = (),
) -> dict[str, float]:
    """One full-file row: up to six loans given as item dictionaries.

    ``listed`` gives household-listing persons 3-12 as (relationship, public
    age code) pairs; ``reversed_codes`` sets X8000 = 1.
    """

    row = {column: 0.0 for columns in _LOAN_ITEMS.values() for column in columns}
    row[SCF_EDUCATION_LOAN_REMAINING_BALANCE_COLUMN] = remaining
    row["x8000"] = 1.0 if reversed_codes else 5.0
    for column in (
        *SCF_HOUSEHOLD_LISTING_RELATIONSHIP_COLUMNS,
        *SCF_HOUSEHOLD_LISTING_AGE_COLUMNS,
    ):
        row[column] = 0.0
    for index, (relationship, age_code) in enumerate(listed):
        row[SCF_HOUSEHOLD_LISTING_RELATIONSHIP_COLUMNS[index]] = float(relationship)
        row[SCF_HOUSEHOLD_LISTING_AGE_COLUMNS[index]] = float(age_code)
    for index, loan in enumerate(loans):
        for item, value in loan.items():
            row[_LOAN_ITEMS[item][index]] = value
    return row


def _loan(
    balance: float,
    *,
    federal: int = 1,
    whose: int = 1,
    year: int = 2018,
    program: int = 12,
    borrowed: float | None = None,
) -> dict[str, float]:
    return {
        "balance": balance,
        "federal": federal,
        "whose": whose,
        "year": year,
        "program": program,
        "borrowed": balance if borrowed is None else borrowed,
    }


def _derive(*families: dict[str, float]) -> pd.DataFrame:
    return derive_scf_education_debt_targets(pd.DataFrame.from_records(families))


# --------------------------------------------------------------------------- #
# Donor targets                                                                 #
# --------------------------------------------------------------------------- #
def test_only_federal_loans_count_and_holders_follow_whose_education() -> None:
    row = _derive(
        _family(
            _loan(10_000, whose=1, year=2016, program=12),
            _loan(20_000, whose=2, year=2010, program=13, borrowed=25_000),
            _loan(5_000, whose=3, year=2019, program=12),
            _loan(7_000, federal=5, whose=1),
            _loan(3_000, federal=0, whose=1),
        )
    ).iloc[0]

    assert row["head_federal_student_loan_balance"] == 10_000
    assert row["spouse_federal_student_loan_balance"] == 20_000
    assert row["federal_parent_plus_loan_balance"] == 5_000
    assert row[SCF_EDUCATION_DEBT_TOTAL_TARGET] == 35_000
    assert row["head_own_share"] == pytest.approx(10_000 / 35_000)
    assert row["spouse_own_share"] == pytest.approx(20_000 / 35_000)
    # The head holds the 2016 own loan and the 2019 Parent PLUS loan.
    assert row["head_is_ibr_new_borrower"] == 1.0
    assert row["spouse_is_ibr_new_borrower"] == 0.0
    assert row["head_graduate_share"] == 0.0
    assert row["spouse_graduate_share"] == 1.0
    assert row["education_debt"] == 45_000
    assert row["federal_status_unrecorded_balance"] == 3_000


def test_remaining_loans_take_the_family_federal_share_and_holder_split() -> None:
    row = _derive(
        _family(
            _loan(6_000, whose=1),
            _loan(4_000, federal=5, whose=1),
            _loan(2_000, whose=3),
            remaining=6_000,
        )
    ).iloc[0]

    # Loans 1-6 total 12,000, so each is scaled by 1 + 6,000 / 12,000.
    assert row["head_federal_student_loan_balance"] == pytest.approx(9_000)
    assert row["federal_parent_plus_loan_balance"] == pytest.approx(3_000)
    assert row[SCF_EDUCATION_DEBT_TOTAL_TARGET] == pytest.approx(12_000)
    assert row["education_debt"] == pytest.approx(18_000)
    assert row["remaining_loans_without_detail"] == 0.0


def test_remaining_loans_without_detail_are_dropped_and_reported() -> None:
    row = _derive(_family(remaining=4_000)).iloc[0]

    assert row[SCF_EDUCATION_DEBT_TOTAL_TARGET] == 0.0
    assert row["remaining_loans_without_detail"] == 4_000
    assert row["head_own_share"] == 0.0
    assert row["head_is_ibr_new_borrower"] == 0.0


@pytest.mark.parametrize("code", [6, 7, -7, 0, 4])
def test_multiple_unrelated_other_and_unknown_codes_go_to_the_head(code) -> None:
    row = _derive(_family(_loan(8_000, whose=code))).iloc[0]

    assert row["head_federal_student_loan_balance"] == 8_000
    assert row["spouse_federal_student_loan_balance"] == 0.0
    assert row["federal_parent_plus_loan_balance"] == 0.0
    assert row["head_own_share"] == 1.0


def test_graduate_share_weights_by_amount_borrowed_with_balance_fallback() -> None:
    weighted = _derive(
        _family(
            _loan(5_000, program=14, borrowed=30_000),
            _loan(9_000, program=11, borrowed=10_000),
        )
    ).iloc[0]
    fallback = _derive(
        _family(
            _loan(5_000, program=15, borrowed=0.0),
            _loan(15_000, program=16, borrowed=0.0),
        )
    ).iloc[0]
    parent_plus_only = _derive(_family(_loan(5_000, whose=3, program=12))).iloc[0]
    graduate_for_a_child = _derive(_family(_loan(5_000, whose=3, program=13))).iloc[0]

    assert weighted["head_graduate_share"] == pytest.approx(0.75)
    assert fallback["head_graduate_share"] == pytest.approx(0.25)
    # An undergraduate loan for a child who lives elsewhere is Parent PLUS,
    # which is not the parent's own loan.
    assert parent_plus_only["federal_parent_plus_loan_balance"] == 5_000
    assert parent_plus_only["head_graduate_share"] == 0.0
    # A graduate loan cannot be Parent PLUS: with no listed child it fits, it
    # is the head's own graduate loan.
    assert graduate_for_a_child["federal_parent_plus_loan_balance"] == 0.0
    assert graduate_for_a_child["head_federal_student_loan_balance"] == 5_000
    assert graduate_for_a_child["head_graduate_share"] == 1.0


def test_new_borrower_status_counts_2014_as_new_and_needs_every_loan() -> None:
    rows = _derive(
        _family(_loan(1_000, year=2014)),
        _family(_loan(1_000, year=2013)),
        _family(_loan(1_000, year=2020), _loan(1_000, year=2005, whose=3)),
        _family(_loan(1_000, year=2020), _loan(1_000, year=2005, federal=5)),
    )

    assert rows["head_is_ibr_new_borrower"].tolist() == [1.0, 0.0, 0.0, 1.0]


def test_derivation_refuses_a_missing_loan_item() -> None:
    frame = pd.DataFrame.from_records([_family(_loan(1_000))]).drop(columns="x9338")
    with pytest.raises(ValueError, match="x9338"):
        derive_scf_education_debt_targets(frame)
    listing = pd.DataFrame.from_records([_family(_loan(1_000))]).drop(columns="x8000")
    with pytest.raises(ValueError, match="x8000"):
        derive_scf_education_debt_targets(listing)


def test_reversed_families_swap_the_codes_of_loans_4_and_6_back() -> None:
    loans = [_loan(1_000.0 * (index + 1), whose=1) for index in range(6)]
    reversed_row, unreversed_row = _derive(
        _family(*loans, reversed_codes=True), _family(*loans)
    ).to_dict("records")

    # Loans 4 and 6 (4,000 and 6,000) still name the original respondent, now
    # the spouse or partner, in a reversed family; loans 1, 2, 3 and 5 do not.
    assert reversed_row["head_federal_student_loan_balance"] == 11_000
    assert reversed_row["spouse_federal_student_loan_balance"] == 10_000
    assert unreversed_row["head_federal_student_loan_balance"] == 21_000
    assert unreversed_row["spouse_federal_student_loan_balance"] == 0.0
    spouse_coded = _derive(
        _family(
            _loan(1_000, whose=2),
            _loan(1_000, whose=2),
            _loan(1_000, whose=2),
            _loan(4_000, whose=2),
            _loan(1_000, whose=3),
            _loan(6_000, whose=2),
            reversed_codes=True,
        )
    ).iloc[0]
    assert spouse_coded["head_federal_student_loan_balance"] == 10_000
    assert spouse_coded["spouse_federal_student_loan_balance"] == 3_000
    # Code 3 names neither partner, so it is never swapped.
    assert spouse_coded["federal_parent_plus_loan_balance"] == 1_000


_CHILD = 4
_GRANDCHILD = 5


@pytest.mark.parametrize(
    ("listed", "loan", "holder"),
    [
        # A child aged 18-27 (code 25) who could have borrowed it in 2022.
        (((_CHILD, 25),), _loan(9_000, whose=3, year=2022), "child"),
        # No listed child: the student lives elsewhere.
        ((), _loan(9_000, whose=3, year=2022), "parent_plus"),
        # Only a 13-17-year-old (code 17) and a grandchild.
        (((_CHILD, 17), (_GRANDCHILD, 25)), _loan(9_000, whose=3, year=2022),
         "parent_plus"),
        # At most 27 now, so at most 2 when a 2000 loan was borrowed.
        (((_CHILD, 25),), _loan(9_000, whose=3, year=2000), "parent_plus"),
        # Above the $31,000 dependent limit while possibly dependent.
        (((_CHILD, 25),), _loan(9_000, whose=3, year=2022, borrowed=40_000),
         "parent_plus"),
        # At the limit itself, which the child's own loans can reach.
        (((_CHILD, 25),), _loan(9_000, whose=3, year=2022, borrowed=31_000),
         "child"),
        # A graduate loan is never Parent PLUS, whatever its size.
        (((_CHILD, 25),),
         _loan(9_000, whose=3, year=2022, program=13, borrowed=80_000), "child"),
        # A program code the codebook does not list as undergraduate (10-12,
        # 16) is never Parent PLUS for being over the limit.
        (((_CHILD, 25),),
         _loan(9_000, whose=3, year=2022, program=9, borrowed=40_000), "child"),
        # A child aged 38-42 (code 40) was at least 28 in 2015: independent.
        (((_CHILD, 40),), _loan(9_000, whose=3, year=2015, borrowed=50_000),
         "child"),
        # The age-24 boundary: aged 28-32 (code 30), so at least 24 in 2021,
        # when the youngest age in the band reached 24. Over the limit, the
        # loan still stays the child's own.
        (((_CHILD, 30),), _loan(9_000, whose=3, year=2021, borrowed=40_000),
         "child"),
        # The age-16 boundary: aged 18-27 (code 25), so at most 16 in 2014,
        # when the oldest age in the band reached 16. The child fits and keeps
        # the loan.
        (((_CHILD, 25),), _loan(9_000, whose=3, year=2014), "child"),
        # Aged 28-32 (code 30), so possibly 23 in 2018: possibly dependent.
        (((_CHILD, 30),), _loan(9_000, whose=3, year=2018, borrowed=50_000),
         "parent_plus"),
        # The dependent limit follows the loan year. Aged 38-42, so 20-24 in
        # 2007: $25,000 exceeds that year's $23,000 limit.
        (((_CHILD, 40),), _loan(9_000, whose=3, year=2007, borrowed=25_000),
         "parent_plus"),
        # A 2008 loan counts as borrowed from July 1, under the $31,000 limit.
        (((_CHILD, 40),), _loan(9_000, whose=3, year=2008, borrowed=25_000),
         "child"),
        # Aged 48-52 (code 50): $20,000 exceeds the $17,250 limit of 1992,
        # not the $23,000 one of 1993.
        (((_CHILD, 50),), _loan(9_000, whose=3, year=1992, borrowed=20_000),
         "parent_plus"),
        (((_CHILD, 50),), _loan(9_000, whose=3, year=1993, borrowed=20_000),
         "child"),
        # A graduate loan that no listed child fits is the head's own loan:
        # no child listed, only a minor and a grandchild, or an adult child
        # who was at most 2 in 2000.
        ((), _loan(9_000, whose=3, year=2022, program=13), "head"),
        (((_CHILD, 17), (_GRANDCHILD, 25)),
         _loan(9_000, whose=3, year=2022, program=14), "head"),
        (((_CHILD, 25),), _loan(9_000, whose=3, year=2000, program=15), "head"),
    ],
)  # fmt: skip
def test_loans_for_a_child_go_to_a_co_resident_adult_child_who_fits(
    listed, loan, holder
) -> None:
    row = _derive(_family(loan, listed=listed)).iloc[0]

    observed = {
        "child": row["child_federal_student_loan_balance"],
        "parent_plus": row["federal_parent_plus_loan_balance"],
        "head": row["head_federal_student_loan_balance"],
    }
    assert observed == {key: 9_000 if key == holder else 0.0 for key in observed}
    shares = {
        "child": row["child_own_share"],
        "parent_plus": row["parent_plus_share"],
        "head": row["head_own_share"],
    }
    assert shares == {key: 1.0 if key == holder else 0.0 for key in shares}


def test_the_dependent_limit_follows_the_loan_year() -> None:
    years = np.array([1983.0, 1992.0, 1993.0, 2007.0, 2008.0, 2025.0])
    np.testing.assert_array_equal(
        education_debt._dependent_undergraduate_limit(years),
        [17_250.0, 17_250.0, 23_000.0, 23_000.0, 31_000.0, 31_000.0],
    )


def _child_and_parent_plus(*loans, listed=((_CHILD, 25),)) -> tuple[float, float]:
    row = _derive(_family(*loans, listed=listed)).iloc[0]
    return (
        row["child_federal_student_loan_balance"],
        row["federal_parent_plus_loan_balance"],
    )


def test_the_dependent_limit_sums_an_only_fitting_childs_loans(monkeypatch) -> None:
    bachelors_2016 = _loan(20_000, whose=3, year=2016, program=12)
    # Two 2016 bachelor's loans of $20,000 sum above the $31,000 limit for an
    # only child of dependent age, so they read as one $40,000 loan does.
    assert _child_and_parent_plus(bachelors_2016, bachelors_2016) == (0.0, 40_000)
    assert _child_and_parent_plus(_loan(40_000, whose=3, year=2016)) == (0.0, 40_000)
    # Years are read oldest first: the 2014 loan fits within the limit, and
    # the 2016 one would take the child's total past it.
    assert _child_and_parent_plus(
        _loan(20_000, whose=3, year=2014), bachelors_2016
    ) == (20_000, 20_000)
    # A loan over the limit on its own is the parent's and leaves the child's
    # total untouched.
    assert _child_and_parent_plus(
        _loan(40_000, whose=3, year=2014), bachelors_2016
    ) == (20_000, 40_000)
    # With two fitting children each loan is compared with the limit alone.
    two_children = ((_CHILD, 25), (_CHILD, 25))
    assert _child_and_parent_plus(
        bachelors_2016, bachelors_2016, listed=two_children
    ) == (40_000, 0.0)
    # The per-loan reading the receipt sizes reads both loans as the child's.
    monkeypatch.setattr(
        education_debt, "_DEPENDENT_LIMIT_SUMS_AN_ONLY_CHILDS_LOANS", False
    )
    assert _child_and_parent_plus(bachelors_2016, bachelors_2016) == (40_000, 0.0)
    assert _child_and_parent_plus(_loan(40_000, whose=3, year=2016)) == (0.0, 40_000)


def _for_a_child(borrowed: float, year: int, **items: int) -> dict[str, float]:
    return _loan(borrowed, whose=3, year=year, **items)


@pytest.mark.parametrize(
    ("loans", "listed_at", "expected"),
    [
        pytest.param(
            [_for_a_child(25_000, 2014), _for_a_child(10_000, 2016)],
            (25,),
            (25_000, 10_000),
            id="years-read-oldest-first",
        ),
        pytest.param(
            [
                _for_a_child(20_000, 2014),
                _for_a_child(20_000, 2015),
                _for_a_child(10_000, 2016),
            ],
            (25,),
            (30_000, 20_000),
            id="the-parents-years-stay-out-of-the-total",
        ),
        pytest.param(
            [
                _for_a_child(10_000, 2014),
                _for_a_child(10_000, 2015),
                _for_a_child(15_000, 2016),
            ],
            (25,),
            (20_000, 15_000),
            id="the-total-keeps-every-year-the-child-keeps",
        ),
        pytest.param(
            [_for_a_child(40_000, 2016), _for_a_child(5_000, 2016)],
            (25,),
            (5_000, 40_000),
            id="a-loan-over-the-limit-stays-out-of-its-years-group",
        ),
        pytest.param(
            [_for_a_child(31_000, 2016), _for_a_child(1_000, 2017)],
            (25,),
            (31_000, 1_000),
            id="a-loan-at-the-limit-counts",
        ),
        pytest.param(
            [_for_a_child(20_000, 2016, federal=5), _for_a_child(20_000, 2016)],
            (25,),
            (20_000, 0.0),
            id="a-private-loan-stays-out-of-the-total",
        ),
        pytest.param(
            [
                _for_a_child(20_000, 2008),
                _for_a_child(20_000, 2008),
                _for_a_child(5_000, 2022, program=13),
            ],
            (35, 25),
            (5_000, 40_000),
            id="only-pooled-loans-decide-how-many-children-fit",
        ),
        pytest.param(
            [_for_a_child(12_000, 2005), _for_a_child(12_000, 2005)],
            (35,),
            (0.0, 24_000),
            id="the-limit-from-1993-to-2007",
        ),
        pytest.param(
            [_for_a_child(10_000, 1992), _for_a_child(10_000, 1992)],
            (50,),
            (0.0, 20_000),
            id="the-limit-before-1993",
        ),
    ],
)
def test_the_summing_rule_for_an_only_fitting_child(loans, listed_at, expected) -> None:
    listed = tuple((_CHILD, code) for code in listed_at)
    assert _child_and_parent_plus(*loans, listed=listed) == expected


def test_over_the_total_skips_a_year_the_child_could_not_be_dependent() -> None:
    family = _family(
        _for_a_child(20_000, 2010),
        _for_a_child(15_000, 2017),
        listed=((_CHILD, 35),),
    )
    holders = education_debt._scf_education_loan_holders(
        pd.DataFrame.from_records([family])
    )
    assert holders.over_the_total[0, :2].tolist() == [False, False]


def test_child_targets_carry_the_childs_flags_shares_and_ages() -> None:
    row = _derive(
        _family(
            _loan(10_000, whose=1, year=2010),
            _loan(6_000, whose=3, year=2020, program=12),
            _loan(4_000, whose=3, year=2023, program=13, borrowed=12_000),
            _loan(2_000, whose=3, year=2001),
            listed=((_CHILD, 30), (_CHILD, 25), (_CHILD, 12)),
        )
    ).iloc[0]

    assert row["child_federal_student_loan_balance"] == 10_000
    # The 2001 loan fits no listed adult child (at most 32 now, 8 then).
    assert row["federal_parent_plus_loan_balance"] == 2_000
    assert row[SCF_EDUCATION_DEBT_TOTAL_TARGET] == 22_000
    assert row["child_own_share"] == pytest.approx(10_000 / 22_000)
    assert row["child_graduate_share"] == pytest.approx(12_000 / 18_000)
    assert row["child_is_ibr_new_borrower"] == 1.0
    # The head holds a 2010 loan and the 2001 Parent PLUS loan.
    assert row["head_is_ibr_new_borrower"] == 0.0
    assert row[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] == 2.0
    assert row["youngest_adult_child_age_code"] == 25.0
    assert row["child_borrower_age_code"] == 25.0
    shares = [f"{holder}_own_share" for holder in ("head", "spouse", "child")]
    assert row[[*shares, "parent_plus_share"]].sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Loader                                                                        #
# --------------------------------------------------------------------------- #
def _summary_and_full(n_families: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, float]] = []
    full_rows: list[dict[str, float]] = []
    for family in range(1, n_families + 1):
        loans = [_loan(1_000.0 * family, whose=1 + family % 3)] if family % 2 else []
        for implicate in range(1, 6):
            y1 = family * 10 + implicate
            full = {
                "y1": float(y1),
                "yy1": float(family),
                "x19": 40.0 + family,
                # The reference person's and the partner's highest education.
                "x5931": 12.0,
                "x6111": 9.0 if family % 2 else 0.0,
            }
            full.update(_family(*loans))
            full_rows.append(full)
            debt = sum(loan["balance"] for loan in loans)
            summary_rows.append(
                {
                    "y1": float(y1),
                    "yy1": float(family),
                    "wgt": 1_000.0 + family,
                    "age": 25.0 + family,
                    "hhsex": 1.0 + family % 2,
                    "racecl5": float(family % 5 + 1),
                    "racecl4": float(family % 4 + 1),
                    "married": float(family % 2),
                    "kids": float(family % 3),
                    "wageinc": 30_000.0 + family,
                    "intdivinc": 100.0 * family,
                    "ssretinc": 0.0,
                    "income": 40_000.0 + 1_000.0 * family,
                    "kginc": 500.0 * family,
                    "edn_inst": debt,
                    "educ": 12.0,
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(full_rows).iloc[::-1]


#: Synthetic fixtures are not the pinned Federal Reserve members.
_UNPINNED = {"summary_pin": None, "full_pin": None}


def _write(tmp_path, summary: pd.DataFrame, full: pd.DataFrame):
    summary_path = tmp_path / "rscfp2025.dta"
    full_path = tmp_path / "p25i6.dta"
    summary.to_stata(summary_path, write_index=False)
    full.to_stata(full_path, write_index=False)
    return summary_path, full_path


def test_loader_joins_both_files_and_derives_targets_and_predictors(tmp_path) -> None:
    summary, full = _summary_and_full()
    donor = load_scf_2025_education_debt_donor(
        *_write(tmp_path, summary, full), expected_rows=None, **_UNPINNED
    )

    assert len(donor) == len(summary)
    assert set(SCF_EDUCATION_DEBT_PREDICTORS) <= set(donor.columns)
    assert set(SCF_EDUCATION_DEBT_COMPOSITION_TARGETS) <= set(donor.columns)
    first = donor.iloc[0]
    assert first["household_income"] == pytest.approx(41_000.0 - 500.0)
    assert first["spouse_age"] == 41.0
    assert sorted(donor["implicate"].unique()) == [1, 2, 3, 4, 5]
    family_three = donor.loc[donor["yy1"] == 3].iloc[0]
    assert family_three[SCF_EDUCATION_DEBT_TOTAL_TARGET] == 3_000.0
    assert family_three["head_federal_student_loan_balance"] == 3_000.0


def test_loader_refuses_drifted_education_debt_and_row_counts(tmp_path) -> None:
    summary, full = _summary_and_full()
    with pytest.raises(ValueError, match="expected 30"):
        load_scf_2025_education_debt_donor(
            *_write(tmp_path, summary.iloc[:-5], full.iloc[:-5]),
            expected_rows=30,
            **_UNPINNED,
        )
    drifted = summary.copy()
    drifted.loc[0, "edn_inst"] = 99_999.0
    with pytest.raises(ValueError, match="edn_inst"):
        load_scf_2025_education_debt_donor(
            *_write(tmp_path, drifted, full), expected_rows=None, **_UNPINNED
        )


def test_loader_refuses_an_unmatched_implicate(tmp_path) -> None:
    summary, full = _summary_and_full()
    full = full.copy()
    full.iloc[0, full.columns.get_loc("y1")] = 999.0
    with pytest.raises(ValueError, match="unmatched"):
        load_scf_2025_education_debt_donor(
            *_write(tmp_path, summary, full), expected_rows=None, **_UNPINNED
        )


#: X5931 and X6111 codes of the 2025 codebook -> class number.
_SURVEY_CLASSES = {
    **dict.fromkeys((-1, 1, 2, 3, 4, 5, 6, 7), 0),
    8: 1,
    9: 2,
    10: 3,
    11: 3,
    12: 4,
    13: 5,
    14: 5,
    15: 5,
}


def _loaded_with_codes(tmp_path, reference, partner) -> pd.DataFrame:
    """The donor of families with these X5931 and X6111 codes, one each."""

    summary, full = _summary_and_full(len(reference))
    family = full["yy1"].astype(int) - 1
    full["x5931"] = np.asarray(reference, dtype=np.float64)[family]
    full["x6111"] = np.asarray(partner, dtype=np.float64)[family]
    return load_scf_2025_education_debt_donor(
        *_write(tmp_path, summary, full), expected_rows=None, **_UNPINNED
    )


def test_loader_maps_every_education_code_to_its_class(tmp_path) -> None:
    codes = list(_SURVEY_CLASSES)
    donor = _loaded_with_codes(tmp_path, [*codes, 12], [*codes, 0])
    by_family = donor.groupby("yy1")[list(SCF_EDUCATION_DEBT_ATTAINMENT_PREDICTORS)]
    assert (by_family.nunique() == 1).all(axis=None)
    classes = by_family.first()
    # -1, "less than first grade", is the lowest class; 0 in X6111 is nobody.
    assert classes["reference_person_education"].tolist() == [
        *_SURVEY_CLASSES.values(),
        4,
    ]
    assert classes["partner_education"].tolist() == [*_SURVEY_CLASSES.values(), -1]


@pytest.mark.parametrize(
    ("column", "code", "named"),
    [
        ("X5931", 0, "0"),
        ("X5931", 16, "16"),
        ("X5931", np.nan, "missing"),
        ("X6111", 16, "16"),
        ("X6111", np.nan, "missing"),
    ],
)
def test_loader_refuses_any_other_education_code(tmp_path, column, code, named) -> None:
    codes = {"X5931": [12, 8], "X6111": [9, 0]}
    codes[column][0] = code
    with pytest.raises(ValueError, match=rf"{column} .*: {named}\."):
        _loaded_with_codes(tmp_path, codes["X5931"], codes["X6111"])


def _pin_of(path, public_file: ScfPublicFile) -> ScfPublicFile:
    return ScfPublicFile(
        url=public_file.url,
        member=public_file.member,
        zip_sha256=public_file.zip_sha256,
        member_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rows=public_file.rows,
    )


def test_loader_holds_local_files_to_their_pinned_member_digests(tmp_path) -> None:
    summary, full = _summary_and_full()
    summary_path, full_path = _write(tmp_path, summary, full)
    # By default a local file must be the pinned Federal Reserve member.
    with pytest.raises(ValueError, match="summary extract rscfp2025.dta failed"):
        load_scf_2025_education_debt_donor(summary_path, full_path, expected_rows=None)
    summary_pin = _pin_of(summary_path, SCF_2025_SUMMARY_EXTRACT)
    with pytest.raises(ValueError, match="full file p25i6.dta failed"):
        load_scf_2025_education_debt_donor(
            summary_path, full_path, expected_rows=None, summary_pin=summary_pin
        )
    donor = load_scf_2025_education_debt_donor(
        summary_path,
        full_path,
        expected_rows=None,
        summary_pin=summary_pin,
        full_pin=_pin_of(full_path, SCF_2025_FULL_EXTRACT),
    )
    assert len(donor) == len(summary)


# --------------------------------------------------------------------------- #
# Declaration and source files                                                  #
# --------------------------------------------------------------------------- #
def test_stage_declares_the_person_outputs_and_pinned_2025_files() -> None:
    spec = us_scf_education_debt_stage_spec()

    assert set(US_SCF_EDUCATION_DEBT_OUTPUT_COLUMNS) <= set(spec.outputs)
    locators = {artifact.get("locator"): artifact for artifact in spec.artifacts}
    for public_file in (SCF_2025_SUMMARY_EXTRACT, SCF_2025_FULL_EXTRACT):
        artifact = locators[public_file.url]
        assert artifact["vintage"] == "2025"
        assert artifact["sha256"] == public_file.zip_sha256
        assert artifact["member_sha256"] == public_file.member_sha256
        assert artifact["expected_rows"] == public_file.rows
    # Net worth and the other wealth outputs stay on the 2022 files.
    assert spec.artifacts[0]["vintage"] == "2022"
    assert spec.artifacts[1]["vintage"] == "2022"
    assert spec.artifacts[2]["member"] == "pu2023.csv"
    # Both QRFs condition on the production predictors; the borrower fit adds
    # the adult children and the drawn total.
    fits = {
        operation.parameters["donor"]: operation.parameters
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
        and str(operation.parameters.get("donor", "")).startswith("scf_2025")
    }
    assert tuple(fits["scf_2025_education_debt"]["predictors"]) == (
        SCF_EDUCATION_DEBT_PREDICTORS
    )
    assert tuple(fits["scf_2025_education_debt_borrowers"]["predictors"]) == (
        *SCF_EDUCATION_DEBT_PREDICTORS,
        SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR,
        SCF_EDUCATION_DEBT_TOTAL_TARGET,
    )
    assert scf_education_debt_composition_predictors() == tuple(
        fits["scf_2025_education_debt_borrowers"]["predictors"]
    )
    assert tuple(fits["scf_2025_education_debt_borrowers"]["targets"]) == (
        SCF_EDUCATION_DEBT_COMPOSITION_TARGETS
    )
    # Parent PLUS is drawn first, for itself, not left as a residual.
    assert SCF_EDUCATION_DEBT_COMPOSITION_TARGETS[0] == "parent_plus_share"


def test_stage_refuses_a_manifest_without_the_fits_by_attainment(
    tmp_path, monkeypatch
) -> None:
    packaged = Path(education_debt.__file__).parents[1] / "us" / "source_stages.json"
    donor = "scf_2025_education_debt_borrowers_by_attainment"

    def check(change=None) -> None:
        manifest = json.loads(packaged.read_text(encoding="utf-8"))
        stage = next(s for s in manifest["stages"] if s["stage"] == "scf_wealth")
        (fit,) = [o for o in stage["operations"] if o.get("donor") == donor]
        if change is not None:
            change(stage["operations"], fit)
        (tmp_path / "source_stages.json").write_text(json.dumps(manifest))
        us_scf_education_debt_stage_spec()

    monkeypatch.setattr(education_debt, "files", lambda package: tmp_path)
    check()

    def swap(operations, fit) -> None:
        first, second = SCF_EDUCATION_DEBT_ATTAINMENT_PREDICTORS
        at = fit["predictors"].index(first)
        fit["predictors"][at : at + 2] = [second, first]

    for change in (lambda operations, fit: operations.remove(fit), swap):
        with pytest.raises(ValueError, match=donor):
            check(change)


def test_production_predictors_drop_only_the_reviewed_exclusions() -> None:
    candidates = education_debt.SCF_EDUCATION_DEBT_CANDIDATE_PREDICTORS
    excluded = education_debt.SCF_EDUCATION_DEBT_EXCLUDED_PREDICTORS
    assert set(excluded) == {
        "interest_dividend_income",
        "social_security_pension_income",
    }
    assert all(reason.strip() for reason in excluded.values())
    assert SCF_EDUCATION_DEBT_PREDICTORS == tuple(
        predictor for predictor in candidates if predictor not in excluded
    )
    assert education_debt.SCF_EDUCATION_DEBT_RECIPIENT_DEFINITION == (
        education_debt.RecipientDefinition(
            reference_person="householder_couple",
            partnered="spouse_or_partner",
            children="of_reference_or_partner",
            income_unit="reference_couple_and_children",
        )
    )


def _zip_with(member: str, payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, payload)
    return buffer.getvalue()


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_verifies_both_pins_and_reuses_a_verified_cache(
    tmp_path, monkeypatch
) -> None:
    member = b"stata bytes"
    archive = _zip_with("p25i6.dta", member)
    pinned = ScfPublicFile(
        url="https://example.invalid/scf2025s.zip",
        member="p25i6.dta",
        zip_sha256=hashlib.sha256(archive).hexdigest(),
        member_sha256=hashlib.sha256(member).hexdigest(),
        rows=1,
    )
    fetched: list[str] = []

    def fake_urlopen(request, timeout):
        fetched.append(request.full_url)
        return _Response(archive)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    path = fetch_scf_public_file(pinned, tmp_path)
    assert path.read_bytes() == member
    assert fetch_scf_public_file(pinned, tmp_path) == path
    assert fetched == [pinned.url]

    wrong_zip = ScfPublicFile(
        url=pinned.url,
        member=pinned.member,
        zip_sha256="0" * 64,
        member_sha256=pinned.member_sha256,
        rows=1,
    )
    with pytest.raises(ValueError, match="sha-256"):
        fetch_scf_public_file(wrong_zip, tmp_path / "other")


# --------------------------------------------------------------------------- #
# Imputation                                                                    #
# --------------------------------------------------------------------------- #
def _ready_donor(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(1073)
    donor = pd.DataFrame({name: rng.normal(size=n) for name in SCF_WEALTH_PREDICTORS})
    donor["age"] = rng.integers(20, 85, n).astype(np.float64)
    donor["is_female"] = rng.integers(0, 2, n).astype(np.float64)
    donor["cps_race"] = rng.integers(1, 8, n).astype(np.float64)
    donor["is_married"] = rng.integers(0, 2, n).astype(np.float64)
    donor["own_children_in_household"] = rng.integers(0, 3, n).astype(np.float64)
    donor["employment_income"] = rng.gamma(2.0, 25_000.0, n)
    donor["interest_dividend_income"] = rng.gamma(1.0, 800.0, n)
    donor["social_security_pension_income"] = rng.gamma(1.0, 5_000.0, n)
    donor["household_income"] = donor["employment_income"] + rng.gamma(1.0, 5_000.0, n)
    donor[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] = np.where(
        donor["age"] >= 40, rng.integers(0, 3, n), 0
    ).astype(np.float64)
    borrower = (rng.random(n) < 0.2) & (donor["age"] < 65)
    total = np.where(borrower, rng.gamma(1.5, 25_000.0, n).round(), 0.0)
    # Holders: 0 head, 1 spouse, 2 Parent PLUS, 3 an adult child.
    holder = rng.choice(4, n, p=[0.55, 0.25, 0.1, 0.1])
    holder = np.where(
        (holder == 3) & (donor[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] == 0),
        0,
        holder,
    )
    for index, column in enumerate(
        ("head_own_share", "spouse_own_share", "parent_plus_share", "child_own_share")
    ):
        donor[column] = np.where(borrower, (holder == index).astype(float), 0.0)
    donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] = total
    for prefix, choices in (
        ("head", [0.0, 0.5, 1.0]),
        ("spouse", [0.0, 1.0]),
        ("child", [0.0, 1.0]),
    ):
        donor[f"{prefix}_graduate_share"] = np.where(
            donor[f"{prefix}_own_share"] > 0, rng.choice(choices, n), 0.0
        )
    head_holds = (donor["head_own_share"] + donor["parent_plus_share"]) > 0
    for prefix, holds in (
        ("head", head_holds),
        ("spouse", donor["spouse_own_share"] > 0),
        ("child", donor["child_own_share"] > 0),
    ):
        donor[f"{prefix}_is_ibr_new_borrower"] = np.where(
            holds, (rng.random(n) < 0.5).astype(float), 0.0
        )
    donor[_DONOR_WEIGHT_COLUMN] = rng.uniform(500.0, 2_000.0, n)
    return donor


def _features(donor: pd.DataFrame) -> pd.DataFrame:
    return donor.loc[
        :, [*SCF_EDUCATION_DEBT_PREDICTORS, SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR]
    ]


def _person_rows(n_households: int = 150, *, adult_children: bool = False):
    """Couples (A_SPOUSE pointers) and single adults with a child.

    With ``adult_children``, every couple's child is 19 to 24 and every fourth
    couple also has a 30-year-old child (line 4).
    """

    rng = np.random.default_rng(97)
    records: list[dict[str, object]] = []
    person_id = 1
    for household_id in range(1, n_households + 1):
        couple = household_id % 3 != 0
        members = (
            [(1, 2, 1, 0), (2, 1, 1, 1), (3, 0, 7, 0)]
            if couple
            else [(1, 0, 7, 0), (2, 0, 7, 1)]
        )
        if adult_children and couple and household_id % 4 == 0:
            members.append((4, 0, 7, 1))
        for line, spouse, marital, female in members:
            child = line >= 3 or (not couple and line == 2)
            if not child:
                age = float(rng.integers(24, 60))
            elif adult_children and couple:
                age = 30.0 if line == 4 else float(rng.integers(19, 25))
            else:
                age = float(rng.integers(5, 17))
            records.append(
                {
                    "person_id": person_id,
                    "person_household_id": household_id,
                    "PH_SEQ": household_id,
                    "A_LINENO": line,
                    "A_SPOUSE": spouse,
                    "age": age,
                    "is_female": bool(female),
                    "PRDTRACE": int(rng.integers(1, 5)),
                    "PRDTHSP": int(rng.integers(0, 2)),
                    "A_MARITL": marital,
                    "PEPAR1": 1 if child else -1,
                    "PEPAR2": -1,
                    "employment_income_before_lsr": 0.0
                    if child
                    else float(rng.gamma(2.0, 20_000.0)),
                    "taxable_interest_income": float(rng.gamma(1.0, 300.0)),
                }
            )
            person_id += 1
    return pd.DataFrame.from_records(records)


def _us_frame(person: pd.DataFrame) -> Frame:
    person = person.copy()
    household_ids = np.sort(person["person_household_id"].unique())
    n_person = len(person)
    person["person_tax_unit_id"] = person["person_household_id"] + 1_000
    person["person_spm_unit_id"] = person["person_household_id"] + 2_000
    person["person_family_id"] = person["person_household_id"] + 3_000
    person["person_marital_unit_id"] = np.arange(n_person) + 4_000
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": household_ids}),
        "tax_unit": pd.DataFrame({"tax_unit_id": household_ids + 1_000}),
        "spm_unit": pd.DataFrame({"spm_unit_id": household_ids + 2_000}),
        "family": pd.DataFrame({"family_id": household_ids + 3_000}),
        "marital_unit": pd.DataFrame({"marital_unit_id": np.arange(n_person) + 4_000}),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                values=np.full(len(household_ids), 1_000.0),
                kind=WeightKind.DESIGN,
            )
        },
    )


#: One ``cps_educational_attainment`` value for each class number, 0 to 5.
_CLASS_VALUES = (
    ea.GRADE_9_TO_12_NO_DIPLOMA,
    ea.HIGH_SCHOOL_GRADUATE,
    ea.SOME_COLLEGE_NO_DEGREE,
    ea.ASSOCIATES_DEGREE,
    ea.BACHELORS_DEGREE,
    ea.GRADUATE_OR_PROFESSIONAL_DEGREE,
)


def _with_education(
    person: pd.DataFrame, classes: int | Sequence[int], *, source_year=2024
) -> pd.DataFrame:
    """The columns a by-attainment draw reads beside today's.

    ``classes`` is each person's class number. Married couples also point to
    each other in ``PECOHAB``, since each income year needs a pointer above 0;
    that finds nobody whom ``A_SPOUSE`` doesn't.
    """

    person = person.copy()
    numbers = np.broadcast_to(classes, len(person))
    person["source_year"] = source_year
    person["cps_educational_attainment"] = [_CLASS_VALUES[n] for n in numbers]
    pointer = person["PECOHAB"] if "PECOHAB" in person.columns else 0
    person["PECOHAB"] = np.where(pointer > 0, pointer, person["A_SPOUSE"])
    return person


def _donor_with_education(n: int = 600, **shares: float) -> pd.DataFrame:
    """``_ready_donor`` with families of five rows and the two adults' education.

    Given ``shares``, every family owes, and the loan is held in these shares.
    """

    donor = _ready_donor(n)
    rng = np.random.default_rng(297)
    donor["yy1"] = np.arange(n) // 5
    donor["reference_person_education"] = rng.integers(0, 6, n).astype(np.float64)
    donor["partner_education"] = np.where(
        donor["is_married"] > 0, rng.integers(0, 6, n), -1
    ).astype(np.float64)
    if shares:
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] = np.maximum(
            donor[SCF_EDUCATION_DEBT_TOTAL_TARGET], 1_000.0
        )
        for column in SCF_EDUCATION_DEBT_HOLDER_SHARE_TARGETS:
            donor[column] = shares.get(column, 0.0)
    return donor


def _couple(*children: dict[str, object], **both) -> list[dict[str, object]]:
    """A married couple, the man on line 1, and their children."""

    return [
        {"age": 50.0, "A_SPOUSE": 2, "A_MARITL": 1, **both},
        {"age": 48.0, "A_SPOUSE": 1, "A_MARITL": 1, "is_female": True, **both},
        *({"PEPAR1": 1, **child} for child in children),
    ]


def _homes(*homes: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame.from_records(
        [
            row
            for number, home in enumerate(homes, 1)
            for row in _household(home, number)
        ]
    )


def test_household_draws_are_seeded_coherent_and_nonnegative() -> None:
    donor = _ready_donor()
    features = _features(donor).iloc[:200]
    first = draw_scf_education_debt_households(features, donor, seed=3, n_estimators=15)
    second = draw_scf_education_debt_households(
        features, donor, seed=3, n_estimators=15
    )
    pd.testing.assert_frame_equal(first, second)

    total = first[SCF_EDUCATION_DEBT_TOTAL_TARGET].to_numpy()
    parts = (
        first["head_federal_student_loan_balance"]
        + first["spouse_federal_student_loan_balance"]
        + first["child_federal_student_loan_balance"]
        + first["federal_parent_plus_loan_balance"]
    ).to_numpy()
    assert (total >= 0).all() and (total > 0).any()
    np.testing.assert_array_equal(parts, total)
    borrowers = total > 0
    shares = first[list(SCF_EDUCATION_DEBT_HOLDER_SHARE_TARGETS)].sum(axis=1)
    np.testing.assert_allclose(shares[borrowers], 1.0)
    assert not first.loc[~borrowers, list(SCF_EDUCATION_DEBT_COMPOSITION_TARGETS)].any(
        axis=None
    )
    # A household without an adult child holds no child balance.
    no_adult_child = features[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] == 0
    assert (first.loc[no_adult_child, "child_federal_student_loan_balance"] == 0).all()


def test_a_donor_family_without_parent_plus_rarely_draws_one() -> None:
    """Parent PLUS is drawn for itself, not left over by the own shares.

    Own debt splits between the two partners in fractions, and only families
    with a reference person 55 or older hold Parent PLUS. The draw for every
    donor family's own predictors gives Parent PLUS to few of the others.
    """

    rng = np.random.default_rng(1074)
    donor = _ready_donor(1_500)
    borrower = donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] > 0
    older = donor["age"] >= 55
    head_share = rng.uniform(0.2, 0.8, len(donor))
    donor["head_own_share"] = np.where(borrower & ~older, head_share, 0.0)
    donor["spouse_own_share"] = np.where(borrower & ~older, 1.0 - head_share, 0.0)
    donor["parent_plus_share"] = np.where(borrower & older, 1.0, 0.0)
    donor["child_own_share"] = 0.0
    donor["child_graduate_share"] = 0.0
    donor["child_is_ibr_new_borrower"] = 0.0
    drawn = draw_scf_education_debt_households(
        _features(donor), donor, seed=8, n_estimators=20
    )
    with_debt = drawn[SCF_EDUCATION_DEBT_TOTAL_TARGET] > 0
    draws_plus = drawn["federal_parent_plus_loan_balance"] > 0
    assert draws_plus[with_debt & ~older].mean() < 0.02
    assert draws_plus[with_debt & older].mean() > 0.9
    # A donor with no Parent PLUS at all never draws it.
    donor["parent_plus_share"] = 0.0
    donor["head_own_share"] = np.where(borrower, head_share, 0.0)
    donor["spouse_own_share"] = np.where(borrower, 1.0 - head_share, 0.0)
    none = draw_scf_education_debt_households(
        _features(donor), donor, seed=9, n_estimators=20
    )
    assert (none["federal_parent_plus_loan_balance"] == 0).all()


def test_imputation_reaches_only_reference_persons_spouses_and_adult_children() -> None:
    frame = _us_frame(_person_rows())
    imputed = impute_us_scf_education_debt(
        frame, _ready_donor(), seed=5, n_estimators=15
    )
    person = frame.table("person")

    assert list(imputed.columns) == list(US_SCF_EDUCATION_DEBT_OUTPUT_COLUMNS)
    adult = person["age"] >= 18
    balance = (
        imputed["federal_student_loan_balance"]
        + imputed["federal_parent_plus_loan_balance"]
    )
    assert (balance >= 0).all() and (balance > 0).any()
    assert (balance[~adult] == 0).all()
    # Parent PLUS sits on the reference person (line 1 in these fixtures).
    assert (
        imputed.loc[person["A_LINENO"] != 1, "federal_parent_plus_loan_balance"] == 0
    ).all()
    own = imputed["federal_student_loan_balance"]
    assert (imputed.loc[own <= 0, "federal_student_loan_graduate_share"] == 0).all()
    assert imputed["federal_student_loan_graduate_share"].between(0, 1).all()
    assert imputed["is_income_based_repayment_new_borrower"].dtype == bool
    assert not (
        imputed["is_income_based_repayment_new_borrower"] & (balance <= 0)
    ).any()
    single_adults = person["A_MARITL"].eq(7) & adult
    assert (person.loc[single_adults, "A_LINENO"] == 1).all()


def test_a_spouse_draw_without_a_spouse_moves_to_the_reference_person() -> None:
    frame = _us_frame(_person_rows(30))
    donor = _ready_donor()
    # Every donor family borrows, so every household draws a positive total and
    # the test checks only where the spouse's draw lands. With the synthetic
    # donor's random incidence, a 30-household frame otherwise draws no debt for
    # any couple on about 2 seeds in 20.
    donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] = np.maximum(
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET], 1_000.0
    )
    donor["head_own_share"] = 0.0
    donor["parent_plus_share"] = 0.0
    donor["child_own_share"] = 0.0
    donor["spouse_own_share"] = np.where(
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] > 0, 1.0, 0.0
    )
    donor["head_graduate_share"] = 0.0
    donor["head_is_ibr_new_borrower"] = 0.0
    imputed = impute_us_scf_education_debt(frame, donor, seed=11, n_estimators=10)
    person = frame.table("person")

    single = person["person_household_id"] % 3 == 0
    reference = person["A_LINENO"] == 1
    couple_spouse = ~single & (person["A_LINENO"] == 2)
    own = imputed["federal_student_loan_balance"]
    assert (own[single & ~reference] == 0).all()
    assert (own[single & reference] > 0).any()
    assert (own[~single & reference] == 0).all()
    assert (own[couple_spouse] > 0).any()
    assert (imputed["federal_parent_plus_loan_balance"] == 0).all()


def test_a_childs_draw_goes_to_the_youngest_adult_child() -> None:
    frame = _us_frame(_person_rows(40, adult_children=True))
    donor = _ready_donor()
    donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] = np.maximum(
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET], 1_000.0
    )
    for column in ("head_own_share", "spouse_own_share", "parent_plus_share"):
        donor[column] = 0.0
    donor["child_own_share"] = 1.0
    donor["child_graduate_share"] = 1.0
    donor["child_is_ibr_new_borrower"] = 1.0
    donor["head_is_ibr_new_borrower"] = 0.0
    donor[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] = 1.0
    imputed = impute_us_scf_education_debt(frame, donor, seed=4, n_estimators=10)
    person = frame.table("person")

    single = person["person_household_id"] % 3 == 0
    youngest_child = ~single & (person["A_LINENO"] == 3)
    older_child = person["A_LINENO"] == 4
    own = imputed["federal_student_loan_balance"]
    plus = imputed["federal_parent_plus_loan_balance"]
    # Couples have an adult child, who holds the whole draw as an own loan.
    assert (own[youngest_child] > 0).all()
    assert (own[~youngest_child & ~single] == 0).all()
    assert (own[older_child] == 0).all()
    assert (
        imputed.loc[youngest_child, "federal_student_loan_graduate_share"] == 1
    ).all()
    assert imputed.loc[youngest_child, "is_income_based_repayment_new_borrower"].all()
    # Single parents' children are minors, so the child's draw is a loan for
    # a student who lives elsewhere. Every drawn child loan here financed a
    # graduate program, which Parent PLUS cannot: the head holds it as an own
    # graduate loan, and nobody else in the household holds any.
    single_head = single & (person["A_LINENO"] == 1)
    assert (own[single_head] > 0).all()
    assert (imputed.loc[single_head, "federal_student_loan_graduate_share"] == 1).all()
    assert (own[single & ~single_head] == 0).all()
    assert (plus == 0).all()


def test_a_childs_draw_without_an_adult_child_splits_by_its_graduate_share() -> None:
    donor = _ready_donor()
    donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] = np.maximum(
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET], 1_000.0
    )
    # Every donor family holds half its debt itself (none of it graduate) and
    # half as an adult child's loan, half of whose principal was graduate.
    # The drawn shares sum to 0.6 before the draw normalizes them, so the
    # moved dollars must divide by that sum. The head's own loans are new IBR
    # loans and the child's are not.
    donor["head_own_share"] = 0.3
    donor["child_own_share"] = 0.3
    donor["spouse_own_share"] = 0.0
    donor["parent_plus_share"] = 0.0
    donor["head_graduate_share"] = 0.0
    donor["child_graduate_share"] = 0.5
    donor["head_is_ibr_new_borrower"] = 1.0
    donor["child_is_ibr_new_borrower"] = 0.0
    donor[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] = 1.0
    features = _features(donor).iloc[:120].copy()
    features[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] = 0.0
    drawn = draw_scf_education_debt_households(features, donor, seed=6, n_estimators=10)

    total = drawn[SCF_EDUCATION_DEBT_TOTAL_TARGET].to_numpy()
    assert (total > 0).all()
    head = drawn["head_federal_student_loan_balance"].to_numpy()
    plus = drawn["federal_parent_plus_loan_balance"].to_numpy()
    # The graduate quarter joins the head's own half; the undergraduate
    # quarter is Parent PLUS. Whole dollars round each part by under $1.
    np.testing.assert_allclose(head, 0.75 * total, atol=1.0)
    np.testing.assert_allclose(plus, 0.25 * total, atol=1.0)
    assert (drawn["child_federal_student_loan_balance"] == 0).all()
    np.testing.assert_allclose(drawn["head_graduate_share"], 1 / 3)
    assert (drawn["child_graduate_share"] == 0).all()
    np.testing.assert_allclose(
        drawn["child_graduate_balance_moved_to_head"], 0.25 * total
    )
    np.testing.assert_allclose(
        drawn["child_undergraduate_balance_moved_to_parent_plus"], 0.25 * total
    )
    # The head now holds the child's loan too, which is not new, so the head
    # is no longer a new IBR borrower.
    assert (drawn["head_is_ibr_new_borrower"] == 0).all()
    # With an adult child present, nothing moves.
    kept = draw_scf_education_debt_households(
        _features(donor).iloc[:120], donor, seed=6, n_estimators=10
    )
    assert (kept["child_federal_student_loan_balance"] > 0).all()
    assert (kept["child_graduate_balance_moved_to_head"] == 0).all()
    assert (kept["child_undergraduate_balance_moved_to_parent_plus"] == 0).all()
    np.testing.assert_allclose(kept["head_graduate_share"], 0.0)
    assert (kept["head_is_ibr_new_borrower"] == 1).all()
    assert (kept["child_is_ibr_new_borrower"] == 0).all()


def test_moved_dollars_stay_finite_when_the_shares_sum_to_a_subnormal() -> None:
    # 2e-310 is subnormal: 10,000 / 2e-310 overflows, and 0 * inf is NaN.
    sums = np.array([2e-310, 2e-310, 0.6, 0.0])
    part = np.array([1e-310, 0.0, 0.15, 0.0])
    total = np.array([10_000.0, 10_000.0, 8_000.0, 5_000.0])
    np.testing.assert_allclose(
        education_debt._part_of_drawn_total(part, sums, total),
        [5_000.0, 0.0, 2_000.0, 0.0],
    )


def test_adult_children_count_children_of_either_partner_aged_18_or_over() -> None:
    frame = _us_frame(
        pd.DataFrame.from_records(
            _household(
                [
                    {"age": 50.0, "A_SPOUSE": 2, "A_MARITL": 1},
                    {"age": 48.0, "A_SPOUSE": 1, "A_MARITL": 1, "is_female": True},
                    {"age": 25.0, "PEPAR1": 2},
                    {"age": 19.0, "PEPAR1": 1, "PEPAR2": 2},
                    {"age": 19.0, "PEPAR1": 1},
                    {"age": 12.0, "PEPAR1": 1},
                    {"age": 22.0},
                ]
            )
        )
    )
    recipients = education_debt._recipients(frame)

    assert recipients.features[
        SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR
    ].tolist() == [3.0]
    # The youngest adult child, the lower line number on a tie.
    assert recipients.child_position.tolist() == [3]


def test_with_inputs_is_idempotent_and_passes_its_gate() -> None:
    frame = _us_frame(_person_rows())
    out = with_us_scf_education_debt_inputs(
        frame,
        seed=1,
        time_period=TIME_PERIOD,
        scf_education_debt_donor=_ready_donor(),
        n_estimators=15,
    )
    again = with_us_scf_education_debt_inputs(
        out,
        seed=2,
        time_period=TIME_PERIOD,
        scf_education_debt_donor=_ready_donor(),
        n_estimators=15,
    )
    assert again is out
    gate = us_scf_education_debt_signal_gate(out)
    assert gate.passed, gate.failures
    summary = us_scf_education_debt_summary(out)
    assert summary["household_income_columns_present"] == [
        "employment_income_before_lsr",
        "taxable_interest_income",
    ]
    fit = us_scf_education_debt_fit_table(out)
    assert 0 < fit["households"]["share_with_federal_education_debt"] < 1
    assert set(fit["borrowers"]["balance_bands"]) == {
        label for label, _, _ in education_debt.SCF_EDUCATION_DEBT_BALANCE_BANDS
    }


def test_gate_refuses_missing_negative_and_incoherent_columns() -> None:
    frame = _us_frame(_person_rows())
    missing = us_scf_education_debt_signal_gate(frame)
    assert not missing.passed
    assert "person columns missing" in missing.failures[0]

    out = with_us_scf_education_debt_inputs(
        frame,
        seed=1,
        time_period=TIME_PERIOD,
        scf_education_debt_donor=_ready_donor(),
        n_estimators=15,
    )
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    person = tables["person"]
    person.loc[person.index[0], "federal_student_loan_balance"] = -1.0
    no_balance = person["federal_student_loan_balance"] <= 0
    person.loc[no_balance, "federal_student_loan_graduate_share"] = 0.5
    person["is_income_based_repayment_new_borrower"] = True
    broken = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )
    failures = " ".join(us_scf_education_debt_signal_gate(broken).failures)
    assert "negative" in failures
    assert "without a federal_student_loan_balance" in failures
    assert "without a federal balance" in failures


def test_every_census_attainment_code_gets_the_surveys_class() -> None:
    expected = {
        **dict.fromkeys(range(31, 39), 0),
        39: 1,
        40: 2,
        41: 3,
        42: 3,
        43: 4,
        44: 5,
        45: 5,
        46: 5,
    }
    codes = [code for code in ea.ASEC_A_HGA_ATTAINMENT_CLASSES if code != 0]
    person = pd.DataFrame(
        {"cps_educational_attainment": ea.attainment_from_a_hga(codes)}
    )
    everybody = np.arange(len(codes))
    classes, columns = education_debt._recipient_education(
        person, everybody, np.full(len(codes), -1)
    )
    assert dict(zip(codes, classes.tolist(), strict=True)) == expected
    assert columns["reference_person_education"].tolist() == classes.tolist()
    assert (columns["partner_education"] == -1).all()


def _two_years_of_unmarried_couples() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A home in each of two income years, and the Census rows behind them.

    Each home has an unmarried couple and a third adult. The Census identity
    of the three is the same in both years, but in 2024 the couple are lines 1
    and 3, and in 2023 lines 1 and 2. Only the 2024 rows carry the pointer.
    """

    pointers = {2024: [3, 0, 1], 2023: [2, 1, 0]}
    person = _homes(
        *(
            [
                {"age": 40.0, "PECOHAB": pointers[year][0]},
                {"age": 38.0, "is_female": True, "PECOHAB": pointers[year][1]},
                {"age": 36.0, "is_female": True, "PECOHAB": pointers[year][2]},
            ]
            for year in pointers
        )
    )
    person["source_year"] = np.repeat(list(pointers), 3)
    person["PERIDNUM"] = [f"{line:022d}" for line in (1, 2, 3)] * 2
    person["P_SEQ"] = person["A_LINENO"]
    person["A_AGE"] = person["age"].astype(int)
    person["source_household_id"] = 7
    sources = person.loc[
        :, ["source_year", "PERIDNUM", "P_SEQ", "A_LINENO", "A_AGE", "PECOHAB"]
    ].assign(PH_SEQ=7, A_HGA=43)
    person["PECOHAB"] = person["PECOHAB"].where(person["source_year"] == 2024)
    return person, sources


def test_blank_partner_pointers_are_filled_before_the_loans_are_drawn() -> None:
    person, sources = _two_years_of_unmarried_couples()
    donor = _donor_with_education(spouse_own_share=1.0)

    def own_loans(sources: pd.DataFrame, **option) -> list[bool]:
        staged, _ = ea.with_us_cps_educational_attainment(
            _us_frame(person), sources=sources
        )
        out = with_us_scf_education_debt_inputs(
            staged,
            seed=3,
            time_period=TIME_PERIOD,
            scf_education_debt_donor=donor,
            n_estimators=10,
            **option,
        )
        return (out.table("person")["federal_student_loan_balance"] > 0).tolist()

    # The loan is always the partner's: line 3 in 2024 and line 2 in 2023.
    assert own_loans(sources, by_attainment=True) == [
        *(False, False, True),
        *(False, True, False),
    ]
    # Without the option the 2023 couple reads as a single man, who holds it.
    assert own_loans(sources.drop(columns="PECOHAB")) == [
        *(False, False, True),
        *(True, False, False),
    ]


def test_a_draw_by_attainment_refuses_an_income_year_without_pointers() -> None:
    person = _with_education(_person_rows(40), 2)
    person["source_year"] = np.where(person["person_household_id"] <= 20, 2023, 2024)
    person["PECOHAB"] = person["PECOHAB"].where(person["source_year"] == 2024)
    donor = _donor_with_education(head_own_share=0.5, spouse_own_share=0.5)
    pointers = int((person["PECOHAB"] > 0).sum())
    assert pointers > 0

    def drawn(person: pd.DataFrame, **option) -> pd.DataFrame:
        return impute_us_scf_education_debt(
            _us_frame(person), donor, seed=5, n_estimators=5, **option
        )

    def counted(person: pd.DataFrame) -> object:
        loans = drawn(person)
        table = us_scf_education_debt_fit_table(
            _us_frame(person.assign(**{c: loans[c].to_numpy() for c in loans}))
        )
        return table["partner_pointers_by_income_year"]

    with pytest.raises(ValueError, match=r"\['2023'\]"):
        drawn(person, by_attainment=True)
    assert counted(person) == {"2023": 0, "2024": pointers}

    with pytest.raises(ValueError, match="source_year"):
        drawn(person.drop(columns="source_year"), by_attainment=True)
    assert counted(person.drop(columns="source_year")) is None

    # One person of a pointing couple has no income year. A build without the
    # option goes on and shows it; the option stops there too.
    filled = person.assign(PECOHAB=person["A_SPOUSE"])
    every = int((filled["PECOHAB"] > 0).sum())
    filled["source_year"] = filled["source_year"].astype(np.float64)
    filled.loc[filled.index[0], "source_year"] = np.nan
    assert filled["PECOHAB"].iloc[0] > 0
    counts = counted(filled)
    assert counts.pop("unknown") == 1
    assert sum(counts.values()) == every - 1
    with pytest.raises(ValueError, match=r"\['unknown'\]"):
        drawn(filled, by_attainment=True)
    drawn(filled.assign(source_year=2024), by_attainment=True)


def test_pointers_are_counted_by_whole_income_year() -> None:
    person = pd.DataFrame(
        {
            "source_year": [2023, 2023, 2023.5, None, 2024, 2024],
            "PECOHAB": [2, "none", 1, 3, 0, None],
        }
    )
    assert education_debt.partner_pointers_by_income_year(person) == {
        "2023": 1,
        "2024": 0,
        "unknown": 2,
    }


def _record_features(monkeypatch) -> list[pd.DataFrame]:
    """Keep the household features that each draw is given."""

    seen: list[pd.DataFrame] = []
    draw = education_debt.draw_scf_education_debt_households

    def recorded(features, *args, **kwargs):
        seen.append(features)
        return draw(features, *args, **kwargs)

    monkeypatch.setattr(education_debt, "draw_scf_education_debt_households", recorded)
    return seen


def test_each_education_predictor_is_the_class_of_its_own_adult(monkeypatch) -> None:
    person = _homes(
        # A woman on line 1: the reference person is her partner, the man.
        [
            {"age": 40.0, "is_female": True, "PECOHAB": 2},
            {"age": 38.0, "PECOHAB": 1},
        ],
        # Two men: the older one, on line 2, is the reference person.
        [
            {"age": 35.0, "A_SPOUSE": 2, "A_MARITL": 1},
            {"age": 45.0, "A_SPOUSE": 1, "A_MARITL": 1},
        ],
        [{"age": 30.0}],
    )
    seen = _record_features(monkeypatch)
    impute_us_scf_education_debt(
        _us_frame(_with_education(person, [0, 1, 2, 3, 4])),
        _donor_with_education(head_own_share=1.0),
        seed=1,
        n_estimators=5,
        by_attainment=True,
    )
    (features,) = seen
    assert features["reference_person_education"].tolist() == [1, 3, 4]
    assert features["partner_education"].tolist() == [0, 2, -1]


def test_the_loan_follows_the_adult_with_the_degree() -> None:
    rng = np.random.default_rng(12)
    donor = _donor_with_education(1_500, head_own_share=1.0)
    head_studied = rng.random(len(donor)) < 0.5
    below = rng.integers(0, 4, len(donor))
    donor["is_married"] = 1.0
    donor["reference_person_education"] = np.where(head_studied, 4, below).astype(float)
    donor["partner_education"] = np.where(head_studied, below, 4).astype(float)
    donor["head_own_share"] = head_studied.astype(float)
    donor["spouse_own_share"] = (~head_studied).astype(float)

    couples = 200
    person = _homes(*(_couple() for _ in range(couples)))
    ours = rng.random(couples) < 0.5
    lower = rng.integers(0, 4, couples)
    classes = np.column_stack([np.where(ours, 4, lower), np.where(ours, lower, 4)])
    imputed = impute_us_scf_education_debt(
        _us_frame(_with_education(person, classes.ravel())),
        donor,
        seed=2,
        n_estimators=15,
        by_attainment=True,
    )
    holds = imputed["federal_student_loan_balance"].to_numpy() > 0
    with_degree = classes.ravel() == 4
    assert holds.sum() >= couples
    share = (holds & with_degree).sum() / holds.sum()
    assert share >= 0.95, f"{share:.3f} of the loans follow the degree"


def test_both_forests_read_education_and_keep_families_together(monkeypatch) -> None:
    import microcosm.fit

    fits: list[dict[str, object]] = []

    class Recorder(microcosm.fit.QRF):
        def fit(self, table, predictors, targets, **options):
            fits.append({"predictors": tuple(predictors), "rows": table, **options})
            return super().fit(table, predictors, targets, **options)

    monkeypatch.setattr(microcosm.fit, "QRF", Recorder)
    donor = _donor_with_education()
    donor["yy1"] = 900 - donor["yy1"]
    impute_us_scf_education_debt(
        _us_frame(_with_education(_person_rows(60), 3)),
        donor,
        seed=1,
        n_estimators=5,
        by_attainment=True,
    )
    first, second = fits
    nine = (*SCF_EDUCATION_DEBT_PREDICTORS, *SCF_EDUCATION_DEBT_ATTAINMENT_PREDICTORS)
    assert first["predictors"] == nine
    assert second["predictors"] == (
        *nine,
        SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR,
        SCF_EDUCATION_DEBT_TOTAL_TARGET,
    )
    borrowers = donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] > 0
    assert 0 < borrowers.sum() < len(donor)
    for fit, rows in ((first, donor), (second, donor.loc[borrowers])):
        assert fit["rows"].index.equals(rows.index)
        assert np.asarray(fit["groups"]).tolist() == rows["yy1"].tolist()


def test_a_loan_drawn_for_nobody_goes_to_the_higher_class() -> None:
    # Every family owes and holds none of the four shares.
    donor = _donor_with_education(head_own_share=0.0)
    features = _features(donor).iloc[:4].copy()
    # The partner's class is higher; a tie; the head's is higher; no partner.
    features["reference_person_education"] = [2.0, 4.0, 5.0, 3.0]
    features["partner_education"] = [4.0, 4.0, 1.0, -1.0]
    options = {"seed": 4, "n_estimators": 5, "attainment_rules": True}
    drawn = draw_scf_education_debt_households(features, donor, **options)
    total = drawn[SCF_EDUCATION_DEBT_TOTAL_TARGET]
    partner = pd.Series([True, False, False, False], index=features.index)
    assert (total > 0).all()
    assert drawn["holder_by_fallback"].tolist() == [True] * 4
    pd.testing.assert_series_equal(
        drawn["spouse_federal_student_loan_balance"],
        total.where(partner, 0.0),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        drawn["head_federal_student_loan_balance"],
        total.where(~partner, 0.0),
        check_names=False,
    )

    # A loan drawn with a share, and a home without a loan, aren't marked.
    some_owe = _donor_with_education()
    for column in SCF_EDUCATION_DEBT_HOLDER_SHARE_TARGETS:
        some_owe[column] = 0.0
    some_owe["head_own_share"] = (some_owe[SCF_EDUCATION_DEBT_TOTAL_TARGET] > 0).astype(
        float
    )
    shared = draw_scf_education_debt_households(
        some_owe.loc[
            :,
            [*_features(some_owe).columns, *SCF_EDUCATION_DEBT_ATTAINMENT_PREDICTORS],
        ],
        some_owe,
        **options,
    )
    owes = shared[SCF_EDUCATION_DEBT_TOTAL_TARGET] > 0
    assert owes.any() and (~owes).any()
    assert not shared["holder_by_fallback"].any()

    with pytest.raises(ValueError, match="partner_education"):
        draw_scf_education_debt_households(
            features.drop(columns="partner_education"), donor, **options
        )


def test_the_stage_gives_a_loan_for_nobody_to_the_higher_class() -> None:
    # Every family owes and holds none of the four shares, as above.
    imputed = impute_us_scf_education_debt(
        _us_frame(_with_education(_homes(_couple(), _couple()), [1, 4, 4, 1])),
        _donor_with_education(head_own_share=0.0),
        seed=4,
        n_estimators=5,
        by_attainment=True,
    )
    holds = imputed["federal_student_loan_balance"] > 0
    assert holds.tolist() == [False, True, True, False]


def _drawn_graduate_shares(person: pd.DataFrame, classes, **shares) -> list[float]:
    """Each person's graduate share, nan without an own loan, if all were drawn 1."""

    donor = _donor_with_education(**shares)
    for holder in ("head", "spouse", "child"):
        donor[f"{holder}_graduate_share"] = 1.0
    donor[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] = 1.0
    imputed = impute_us_scf_education_debt(
        _us_frame(_with_education(person, classes)),
        donor,
        seed=6,
        n_estimators=5,
        by_attainment=True,
    )
    holds = imputed["federal_student_loan_balance"] > 0
    return imputed["federal_student_loan_graduate_share"].where(holds).tolist()


def test_nobody_below_a_bachelors_degree_keeps_a_graduate_share() -> None:
    # Reference person, partner and adult child, all with a graduate loan.
    family = _couple({"age": 20.0})
    assert _drawn_graduate_shares(
        _homes(family, family),
        [3, 3, 3, 4, 5, 4],
        head_own_share=0.3,
        spouse_own_share=0.3,
        child_own_share=0.3,
    ) == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_an_absent_partners_graduate_share_follows_the_reference_person() -> None:
    # The absent partner's graduate loan becomes the reference person's, who
    # keeps the share with a graduate degree and loses it without a bachelor's.
    singles = _homes(_couple(), [{"age": 30.0}], [{"age": 30.0}])
    shares = _drawn_graduate_shares(singles, [5, 5, 5, 1], spouse_own_share=1.0)
    assert shares[2:] == [1.0, 0.0]


def test_the_draw_itself_drops_a_moved_childs_graduate_share() -> None:
    donor = _donor_with_education(child_own_share=1.0)
    donor["child_graduate_share"] = 1.0
    donor[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] = 1.0
    features = _features(donor).iloc[:2].copy()
    # No adult child here, so the child's graduate loan is the head's own.
    features[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] = 0.0
    features["reference_person_education"] = [1.0, 5.0]
    features["partner_education"] = -1.0
    drawn = draw_scf_education_debt_households(
        features, donor, seed=6, n_estimators=5, attainment_rules=True
    )
    assert (drawn["head_federal_student_loan_balance"] > 0).all()
    assert (drawn["child_graduate_balance_moved_to_head"] > 0).all()
    assert drawn["head_graduate_share"].tolist() == [0.0, 1.0]


def test_the_draw_itself_drops_a_partners_graduate_share() -> None:
    donor = _donor_with_education(spouse_own_share=1.0)
    donor["spouse_graduate_share"] = 1.0
    features = _features(donor).iloc[:3].copy()
    features["reference_person_education"] = 5.0
    # Below a bachelor's degree, with one, and nobody there.
    features["partner_education"] = [3.0, 4.0, -1.0]
    drawn = draw_scf_education_debt_households(
        features, donor, seed=6, n_estimators=5, attainment_rules=True
    )
    assert (drawn["spouse_federal_student_loan_balance"] > 0).all()
    assert drawn["spouse_graduate_share"].tolist() == [0.0, 1.0, 1.0]


def test_a_childs_loan_goes_to_the_youngest_with_some_college(monkeypatch) -> None:
    family = _couple({"age": 19.0}, {"age": 24.0})
    donor = _donor_with_education(child_own_share=1.0)
    donor[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR] = 1.0
    seen = _record_features(monkeypatch)
    classes = [*(4, 4, 1, 4), *(4, 4, 1, 2), *(4, 4, 1, 1)]
    imputed = impute_us_scf_education_debt(
        _us_frame(_with_education(_homes(family, family, family), classes)),
        donor,
        seed=6,
        n_estimators=5,
        by_attainment=True,
    )
    assert (imputed["federal_student_loan_balance"] > 0).tolist() == [
        # The 24-year-old has a bachelor's degree, the 19-year-old no college.
        *(False, False, False, True),
        # Some college without a degree is enough.
        *(False, False, False, True),
        # Neither has any college: the youngest, as without the option.
        *(False, False, True, False),
    ]
    (features,) = seen
    assert features[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR].tolist() == [2, 2, 2]


def test_a_draw_by_attainment_refuses_adults_without_a_class() -> None:
    person = _with_education(_person_rows(30), 3)
    donor = _donor_with_education()

    def draw(person: pd.DataFrame) -> pd.DataFrame:
        return impute_us_scf_education_debt(
            _us_frame(person), donor, seed=1, n_estimators=5, by_attainment=True
        )

    with pytest.raises(ValueError, match="cps_educational_attainment"):
        draw(person.drop(columns="cps_educational_attainment"))
    child = person.index[person["PEPAR1"].eq(1)][0]
    outside = person.copy()
    outside.loc[child, "cps_educational_attainment"] = ea.NOT_IN_UNIVERSE
    draw(outside)
    householder = person["A_LINENO"].eq(1)
    alone = person.index[householder & person["A_SPOUSE"].eq(0)][0]
    reference = person.index[householder & person["A_SPOUSE"].eq(2)][0]
    partner = person.index[person["A_SPOUSE"].eq(1)][0]
    for adult in (alone, reference, partner):
        for value in (ea.NOT_IN_UNIVERSE, "phd"):
            changed = outside.copy()
            changed.loc[adult, "cps_educational_attainment"] = value
            with pytest.raises(ValueError, match=f"1 reference person.*{value}"):
                draw(changed)


def test_a_draw_by_attainment_replaces_loans_that_are_there() -> None:
    frame = _us_frame(_with_education(_person_rows(), 3))
    donor = _donor_with_education()

    def stage(frame: Frame, seed: int, **option) -> Frame:
        return with_us_scf_education_debt_inputs(
            frame,
            seed=seed,
            time_period=TIME_PERIOD,
            scf_education_debt_donor=donor,
            n_estimators=15,
            **option,
        )

    earlier = stage(frame, 1)
    assert stage(earlier, 2) is earlier
    fresh = stage(frame, 2, by_attainment=True)
    assert not fresh.table("person").equals(earlier.table("person"))
    pd.testing.assert_frame_equal(
        stage(earlier, 2, by_attainment=True).table("person"), fresh.table("person")
    )


def test_without_the_option_the_draw_reads_no_education(monkeypatch) -> None:
    rng = np.random.default_rng(5)
    person = _with_education(_person_rows(), 0)
    person["cps_educational_attainment"] = rng.choice(_CLASS_VALUES, len(person))
    shuffled = person.assign(
        cps_educational_attainment=rng.permutation(
            person["cps_educational_attainment"].to_numpy()
        )
    )
    donor = _donor_with_education()
    drawn: list[pd.DataFrame] = []
    draw = education_debt.draw_scf_education_debt_households

    def recorded(*args, **kwargs):
        drawn.append(draw(*args, **kwargs))
        return drawn[-1]

    monkeypatch.setattr(education_debt, "draw_scf_education_debt_households", recorded)
    missing, right, other = (
        impute_us_scf_education_debt(_us_frame(table), donor, seed=5, n_estimators=10)
        for table in (
            person.drop(columns="cps_educational_attainment"),
            person,
            shuffled,
        )
    )
    pd.testing.assert_frame_equal(missing, right)
    pd.testing.assert_frame_equal(missing, other)
    pd.testing.assert_frame_equal(drawn[0], drawn[1])
    assert set(drawn[1].columns) == {
        SCF_EDUCATION_DEBT_TOTAL_TARGET,
        *SCF_EDUCATION_DEBT_COMPOSITION_TARGETS,
        "head_federal_student_loan_balance",
        "spouse_federal_student_loan_balance",
        "child_federal_student_loan_balance",
        "federal_parent_plus_loan_balance",
        "child_graduate_balance_moved_to_head",
        "child_undergraduate_balance_moved_to_parent_plus",
    }


# --------------------------------------------------------------------------- #
# Fit table                                                                     #
# --------------------------------------------------------------------------- #
def test_fit_table_matches_hand_computed_shares_medians_and_bands() -> None:
    table = education_debt_fit_table(
        household_debt=np.array([0.0, 4_000.0, 30_000.0, 250_000.0]),
        household_weight=np.array([2.0, 1.0, 1.0, 1.0]),
        head_age=np.array([70.0, 24.0, 30.0, 40.0]),
        race_group=np.array([1, 1, 2, 3]),
        income_quintile=np.array([1, 2, 3, 5]),
        borrower_balance=np.array([4_000.0, 30_000.0, 250_000.0]),
        borrower_age=np.array([24.0, 30.0, 40.0]),
        borrower_weight=np.array([1.0, 1.0, 2.0]),
        parent_plus_total=25_000.0,
        graduate_numerator=10.0,
        graduate_denominator=40.0,
        new_borrower_weight=1.0,
    )

    households = table["households"]
    assert households["share_with_federal_education_debt"] == pytest.approx(3 / 5)
    assert households["mean_among_borrowers"] == pytest.approx(284_000 / 3)
    assert households["median_among_borrowers"] == 30_000.0
    assert households["parent_plus_share_of_total"] == pytest.approx(25_000 / 284_000)
    assert table["household_balance_bands"]["under_5k"] == pytest.approx(1 / 3)
    assert table["household_balance_bands"]["200k_plus"] == pytest.approx(1 / 3)
    assert (
        table["by_head_age_band"]["62_and_older"]["share_with_federal_education_debt"]
        == 0.0
    )
    assert table["by_race"]["white_non_hispanic"][
        "share_with_federal_education_debt"
    ] == pytest.approx(1 / 3)
    borrowers = table["borrowers"]
    assert borrowers["median_balance"] == 30_000.0
    assert borrowers["age_bands"]["24_and_younger"] == pytest.approx(0.25)
    assert borrowers["age_bands"]["35_to_49"] == pytest.approx(0.5)
    assert borrowers["graduate_share_of_own_original_principal"] == 0.25
    assert borrowers["ibr_new_borrower_share"] == pytest.approx(0.25)


def test_donor_fit_table_tabulates_observed_and_imputed_rows_alike() -> None:
    donor = _ready_donor(200)
    donor["head_federal_student_loan_balance"] = (
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] * donor["head_own_share"]
    )
    donor["spouse_federal_student_loan_balance"] = (
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] * donor["spouse_own_share"]
    )
    donor["child_federal_student_loan_balance"] = (
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] * donor["child_own_share"]
    )
    donor["federal_parent_plus_loan_balance"] = (
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET]
        - donor["head_federal_student_loan_balance"]
        - donor["spouse_federal_student_loan_balance"]
        - donor["child_federal_student_loan_balance"]
    )
    donor["racecl4"] = (np.arange(len(donor)) % 4 + 1).astype(float)
    donor["spouse_age"] = donor["age"]
    donor["child_borrower_age_code"] = np.where(donor["child_own_share"] > 0, 25.0, 0.0)
    donor["youngest_adult_child_age_code"] = donor["child_borrower_age_code"]
    observed = scf_education_debt_donor_fit_table(donor)
    same = scf_education_debt_donor_fit_table(donor, imputed=donor)
    assert json.dumps(observed, sort_keys=True) == json.dumps(same, sort_keys=True)
    expected_share = float(
        donor.loc[
            donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] > 0, _DONOR_WEIGHT_COLUMN
        ].sum()
        / donor[_DONOR_WEIGHT_COLUMN].sum()
    )
    assert observed["households"]["share_with_federal_education_debt"] == (
        pytest.approx(expected_share)
    )
    # Each child borrower counts once, its weight spread over ages 18-27.
    children = donor["child_own_share"] > 0
    assert children.any()
    head_or_spouse = (
        (donor["head_own_share"] + donor["parent_plus_share"] > 0).astype(float)
        + (donor["spouse_own_share"] > 0)
        + children
    )
    assert observed["borrowers"]["borrower_weight"] == pytest.approx(
        float(np.dot(head_or_spouse, donor[_DONOR_WEIGHT_COLUMN]))
    )


def test_attainment_table_matches_hand_computed_figures() -> None:
    # Four reference persons and partners, and an adult child.
    table = education_debt_attainment_table(
        adult_class=np.array([0, 1, 1, 4]),
        adult_own_balance=np.array([8_000.0, 20_000.0, 0.0, 30_000.0]),
        adult_weight=np.array([2.0, 1.0, 1.0, 3.0]),
        other_class=np.array([2]),
        other_own_balance=np.array([5_000.0]),
        other_weight=np.array([4.0]),
    )
    adults = table["reference_persons_and_partners"]
    assert list(adults) == list(education_debt.SCF_EDUCATION_DEBT_ATTAINMENT_GROUPS)
    # Without college: weights 2 + 1 + 1, of which 2 + 1 borrow $36,000 in all
    # of the $126,000 that everybody owes.
    assert adults["no_college"] == pytest.approx(
        {
            "person_weight": 4.0,
            "share_with_own_loan": 0.75,
            "mean_own_balance_among_borrowers": 12_000.0,
            "share_of_own_dollars": 36 / 126,
        }
    )
    assert adults["bachelors"] == pytest.approx(
        {
            "person_weight": 3.0,
            "share_with_own_loan": 1.0,
            "mean_own_balance_among_borrowers": 30_000.0,
            "share_of_own_dollars": 90 / 126,
        }
    )
    empty = adults["graduate_or_professional"]
    assert empty["person_weight"] == empty["share_of_own_dollars"] == 0.0
    assert np.isnan(empty["share_with_own_loan"])
    assert np.isnan(empty["mean_own_balance_among_borrowers"])
    assert table["other_borrower_weight"] == {
        "no_college": 0.0,
        "some_college_or_associates": 4.0,
        "bachelors": 0.0,
        "graduate_or_professional": 0.0,
    }


def test_fit_table_tabulates_education_only_when_asked() -> None:
    person = _with_education(_person_rows(60, adult_children=True), 0)
    person["cps_educational_attainment"] = np.random.default_rng(8).choice(
        _CLASS_VALUES, len(person)
    )
    frame = with_us_scf_education_debt_inputs(
        _us_frame(person),
        seed=1,
        time_period=TIME_PERIOD,
        scf_education_debt_donor=_donor_with_education(
            head_own_share=0.4, spouse_own_share=0.4, child_own_share=0.2
        ),
        n_estimators=5,
        by_attainment=True,
    )
    without = us_scf_education_debt_fit_table(frame)
    assert set(without) == {
        "households",
        "household_balance_bands",
        "by_head_age_band",
        "by_race",
        "by_income_quintile",
        "borrowers",
        "partner_pointers_by_income_year",
    }
    table = us_scf_education_debt_fit_table(frame, by_attainment=True)
    section = table.pop("by_educational_attainment")
    assert json.dumps(table) == json.dumps(without)

    adults = section["reference_persons_and_partners"]
    out = frame.table("person")
    own = out["federal_student_loan_balance"].to_numpy()
    # Every home weighs 1,000. Lines 1 and 2 are the couple, or line 1 alone.
    adult = (out["PEPAR1"] < 0).to_numpy()
    assert sum(row["person_weight"] for row in adults.values()) == 1_000 * adult.sum()
    assert sum(row["share_of_own_dollars"] for row in adults.values()) == (
        pytest.approx(1.0)
    )
    bachelors = out["cps_educational_attainment"].eq(ea.BACHELORS_DEGREE).to_numpy()
    assert adults["bachelors"]["share_with_own_loan"] == pytest.approx(
        (own[adult & bachelors] > 0).mean()
    )
    assert (own[~adult] > 0).any()
    assert section["other_borrower_weight"]["bachelors"] == (
        1_000 * (own[~adult & bachelors] > 0).sum()
    )


# --------------------------------------------------------------------------- #
# The check of the draw by attainment                                           #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def check():
    """``experiments/check_1073_loans_by_attainment.py`` as a module."""

    path = (
        Path(__file__)
        .resolve()
        .parents[5]
        .joinpath("experiments", "check_1073_loans_by_attainment.py")
    )
    spec = importlib.util.spec_from_file_location("check_1073", path)
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses look their module up by name.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        yield module


def _survey_rows() -> pd.DataFrame:
    """Five made-up families for the main measures, worked out by hand."""

    columns = (
        "scf_weight",
        "reference_person_education",
        "partner_education",
        "head_federal_student_loan_balance",
        "spouse_federal_student_loan_balance",
    )
    rows = [
        # No partner is there, so the partner's loan is the reference person's.
        (1.0, 0, -1, 0.0, 6_000.0),
        # Two couples where one of the two has no college: she doesn't owe
        # in the first, he does in the second.
        (2.0, 4, 1, 10_000.0, 0.0),
        (1.0, 0, 5, 4_000.0, 20_000.0),
        # Both with some college; and a mixed couple where nobody owes.
        (4.0, 2, 3, 0.0, 0.0),
        (1.0, 1, 4, 0.0, 0.0),
    ]
    table = pd.DataFrame(rows, columns=columns).astype(np.float64)
    table["yy1"] = np.arange(len(rows))
    table["head_graduate_share"] = [0.0, 0.5, 1.0, 0.0, 0.0]
    table["spouse_graduate_share"] = [1.0, 0.0, 1.0, 0.0, 0.0]
    return table.assign(employment_income=100.0, age=45.0, spouse_age=35.0)


def test_the_checks_main_measures_match_hand_computed_shares(check) -> None:
    rows = _survey_rows()
    survey = check.survey_homes(rows, rows)
    values = check.values(survey)
    # 5 people without college, of whom the 1 alone and the 1 beside a
    # graduate degree owe; 3 with a bachelor's, of whom 2 owe.
    assert values["1 no_college"] == pytest.approx(2 / 5)
    assert values["1 some_college_or_associates"] == 0.0
    assert values["1 bachelors"] == pytest.approx(2 / 3)
    assert values["1 graduate_or_professional"] == 1.0
    # Mixed couples that owe weigh 2 and 1; only in the second does the one
    # without college owe.
    assert values["2"] == pytest.approx(1 / 3)
    assert values["2 where it's the reference person"] == 1.0
    assert values["2 where it's the partner"] == 0.0
    # $6,000 + 2 x $10,000 + $4,000 + $20,000 = $50,000.
    assert values["3 no_college"] == pytest.approx(10 / 50)
    assert values["3 some_college_or_associates"] == 0.0
    assert values["3 bachelors"] == pytest.approx(20 / 50)
    assert values["3 graduate_or_professional"] == pytest.approx(20 / 50)
    # Graduate dollars: 6,000 + 2 x 5,000 + 4,000 + 20,000 of 50,000; after
    # the rule only the graduate degree's 20,000 and the bachelor's 10,000.
    share = "graduate share of own dollars"
    assert values[share] == pytest.approx(40 / 50)
    after = check.survey_homes(rows, rows, graduate_rule=True)
    assert check.values(after)[share] == pytest.approx(30 / 50)
    # The planted fault: after the swap the one without college owes in both.
    assert check.planted_fault(survey) == pytest.approx(0.85 / 3 + 0.15)
    # The host's mix: rates times people are 10, 5, 5 and 0 in 20.
    mix = check.expected_mix(np.array([0.1, 0.1, 0.4, 0.5]), np.array([8, 4, 1, 0]))
    assert mix.tolist() == pytest.approx([0.5, 0.25, 0.25, 0.0])


def test_the_family_draws_keep_a_familys_rows_together(check) -> None:
    rows = _survey_rows()
    alone = check.family_draws(check.survey_homes(rows, rows))
    assert list(alone.columns) == list(check.values(check.survey_homes(rows, rows)))
    assert len(alone) == 1_000
    assert 0 < alone["1 no_college"].std() < 1
    # Five equal rows of each family carry no more information than one.
    fivefold = pd.concat([rows] * 5, ignore_index=True)
    pd.testing.assert_frame_equal(
        check.family_draws(check.survey_homes(fivefold, fivefold)), alone
    )


def test_the_check_decides_by_its_written_limits(check) -> None:
    labels = check.main_measures()
    assert len(labels) == 8
    near = {**dict.fromkeys(labels, 0.0), "2": 0.0}
    far = {**near, "2": 9.0}

    def verdict(new=near, today=far, planted=5.0) -> str:
        return check.holdout_verdict(new, today, planted)[0]

    assert verdict() == "PASS"
    assert verdict(today=near) == verdict(planted=1.9) == "BROKEN"
    assert verdict({**near, "2": 2.1}) == "FAIL"
    assert verdict({**near, "2": -9.0}) == "PASS"
    one = {**near, labels[0]: -2.5}
    assert check.holdout_verdict(one, far, 5.0) == (
        "PASS",
        [f"flag: {labels[0]} is -2.50 SE away"],
    )
    assert verdict({**one, labels[5]: 2.1}) == "FAIL"
    assert verdict({**near, labels[0]: 3.1}) == "FAIL"

    passes = {
        "adults_not_in_universe": 0,
        "mix_distances": {"no_college": 2.5, "bachelors": -1.0},
        "measure_2_distance": 1.0,
        "graduate_share_below_bachelors": 0,
        "gate_passed": True,
        "gate_failures": [],
        "pointer_partners_with_own_loan": {"2023": 1, "2024": 2},
    }
    misses = {"measure_2_distance": 5.0}
    assert check.host_verdict(passes, misses)[0] == "PASS"
    assert check.host_verdict(passes, misses)[1] == [
        "flag: check 2: no_college is +2.50 SE away"
    ]
    assert check.host_verdict(passes, {"measure_2_distance": 1.0})[0] == "BROKEN"
    for change in (
        {"adults_not_in_universe": 1},
        {"mix_distances": {"no_college": -4.1}},
        {"measure_2_distance": 2.1},
        {"graduate_share_below_bachelors": 1},
        {"gate_passed": False},
        {"pointer_partners_with_own_loan": {"2023": 0, "2024": 2}},
    ):
        assert check.host_verdict({**passes, **change}, misses)[0] == "FAIL", change

    # A side row is flagged when new errs by more than today plus 2 spreads.
    errors = {
        "today": [{"a": 1.0, "b": -1.0}, {"a": -2.0, "b": 2.0}],
        "new": [{"a": 2.9, "b": 3.0}, {"a": -2.9, "b": -3.0}],
    }
    assert check.side_flags(errors) == ["b"]


def _full_survey(n: int = 600) -> pd.DataFrame:
    """A made-up donor with every column that the check reads."""

    donor = _donor_with_education(n)
    total = donor[SCF_EDUCATION_DEBT_TOTAL_TARGET]
    for holder, share in (
        ("head_federal_student_loan", "head_own_share"),
        ("spouse_federal_student_loan", "spouse_own_share"),
        ("child_federal_student_loan", "child_own_share"),
        ("federal_parent_plus_loan", "parent_plus_share"),
    ):
        donor[f"{holder}_balance"] = total * donor[share]
    donor["racecl4"] = np.arange(n) % 4 + 1.0
    donor["spouse_age"] = donor["age"]
    donor["child_borrower_age_code"] = np.where(donor["child_own_share"] > 0, 25.0, 0)
    donor["youngest_adult_child_age_code"] = 25.0
    return donor


def test_the_holdout_never_trains_on_a_family_that_it_draws(check, monkeypatch) -> None:
    donor = _full_survey(100)
    calls: list[dict[str, object]] = []

    def recorded(features, others, **options) -> pd.DataFrame:
        calls.append({"rows": features, "others": others, **options})
        return pd.DataFrame({"row": features.index}, index=features.index)

    monkeypatch.setattr(check, "draw_scf_education_debt_households", recorded)
    seven = SCF_EDUCATION_DEBT_PREDICTORS
    nine = (*seven, *SCF_EDUCATION_DEBT_ATTAINMENT_PREDICTORS)
    arms = {
        "today": (seven, {}),
        "families": (seven, {"family_groups": "yy1"}),
        "new": (nine, {"family_groups": "yy1", "attainment_rules": True}),
    }
    assert set(arms) == set(check.ARMS)
    dealt = []
    for arm, (predictors, options) in arms.items():
        calls.clear()
        drawn = check.draw_arm(donor, arm, seed=2601, folds=5, n_estimators=7)
        # Every row is drawn once and comes back in its place.
        assert drawn["row"].tolist() == donor.index.tolist()
        assert [call.pop("seed") for call in calls] == [2601 + k for k in range(5)]
        dealt.append([call["rows"].index.tolist() for call in calls])
        for call in calls:
            rows, others = call.pop("rows"), call.pop("others")
            families = set(donor.loc[rows.index, "yy1"])
            assert families
            assert not families & set(others["yy1"])
            assert len(rows) + len(others) == len(donor)
            assert set(predictors) <= set(rows.columns)
            assert tuple(call.pop("predictors")) == predictors
            assert call == {"n_estimators": 7, **options}
    # The same folds in every arm.
    assert dealt[0] == dealt[1] == dealt[2]


def test_the_checks_distances_are_value_minus_survey_in_se(check) -> None:
    names = (*check.main_measures(), "2")
    survey, se = dict.fromkeys(names, 0.3), dict.fromkeys(names, 0.04)
    away = check.distances({**survey, "1 no_college": 0.4, "2": 0.2}, survey, se)
    assert away == pytest.approx(
        {**dict.fromkeys(names, 0.0), "1 no_college": 2.5, "2": -2.5}
    )


def _holdout_of_two_seeds(check, monkeypatch) -> tuple[pd.DataFrame, dict]:
    """The hold-out where seed 1 draws the survey itself and seed 2 other loans.

    Returns the other loans and every figure of the hold-out.
    """

    donor = _full_survey()
    order = np.random.default_rng(8).permutation(len(donor))
    other = donor.iloc[order].set_axis(donor.index)

    def draw_arm(donor, arm, *, seed, folds, n_estimators) -> pd.DataFrame:
        return {1: donor, 2: other}[seed].assign(holder_by_fallback=False)

    monkeypatch.setattr(check, "draw_arm", draw_arm)
    _, table = check.holdout(donor, seeds=(1, 2))
    return check.survey_homes(donor, other), table


def test_the_holdout_judges_the_mean_of_its_seeds(check, monkeypatch) -> None:
    homes, table = _holdout_of_two_seeds(check, monkeypatch)
    survey, se, other = table["survey"], table["standard_error"], check.values(homes)
    for name in (*check.main_measures(), "2"):
        second = (other[name] - survey[name]) / se[name]
        assert abs(second) > 0.01, name
        # The first seed is no distance away, so the mean is half the second's.
        for arm in check.ARMS:
            away = table["distance_in_standard_errors"][arm][name]
            assert away == pytest.approx(second / 2), (arm, name)
    judged = (table["distance_in_standard_errors"][arm] for arm in ("new", "today"))
    assert (table["verdict"], table["reasons"]) == check.holdout_verdict(
        *judged, table["planted_fault_distance"]
    )


def test_the_log_keeps_shares_by_education_out(check, monkeypatch, capsys) -> None:
    _, table = _holdout_of_two_seeds(check, monkeypatch)
    log = capsys.readouterr().out
    side = log.partition("\nSide measures")[2].partition("\nFor information")[0]
    rows = dict(line.strip().rsplit(": ", 1) for line in side.splitlines()[1:] if line)
    assert set(rows) == set(table["side_errors"]["new"][0])
    without_errors = {name for name, row in rows.items() if "today" not in row}
    share = "has a graduate share"
    assert without_errors == {
        "graduate share of own dollars, survey as it is (pp)",
        f"{share}, no_college (pp)",
        f"{share}, some_college_or_associates (pp)",
    }
    assert not any(c.isdigit() for name in without_errors for c in rows[name])
    flagged = {name for name, row in rows.items() if row.endswith("  FLAG")}
    assert flagged == set(table["side_flags"])
    # The observed shares themselves are nowhere in the log.
    for label in ("no_college", "some_college_or_associates"):
        observed = 100 * table["survey"][f"{share}, {label}"]
        assert observed > 1
        assert f"{-observed:+.3f}" not in log


def test_the_holdout_check_runs_to_its_verdict(check, capsys) -> None:
    verdict, table = check.holdout(_full_survey(), seeds=(1,), folds=2, n_estimators=3)
    log = capsys.readouterr().out
    assert log.splitlines()[-1] == f"VERDICT holdout: {verdict}"
    assert verdict in {"PASS", "FAIL", "BROKEN"}
    assert set(table["side_errors"]) == {"today", "families", "new"}
    json.dumps(table, default=float)


def _published_file(tmp_path) -> tuple[Path, pd.DataFrame]:
    """A made-up release file with a blank pointer year, and its Census rows."""

    person = _with_education(_person_rows(600), 0)
    n = len(person)
    unmarried = person["person_household_id"] % 2 == 0
    person["A_SPOUSE"] = person["A_SPOUSE"].where(~unmarried, 0)
    person["source_year"] = np.where(person["person_household_id"] <= 300, 2023, 2024)
    person["PERIDNUM"] = [f"{row:022d}" for row in range(n)]
    person["P_SEQ"] = person["A_LINENO"]
    person["A_AGE"] = person["age"].astype(int)
    person["source_household_id"] = person["PH_SEQ"]
    person["person_support_channel"] = "asec"
    rng = np.random.default_rng(4)
    sources = person.loc[
        :,
        [
            *("source_year", "PERIDNUM", "PH_SEQ", "P_SEQ", "A_LINENO", "A_AGE"),
            "PECOHAB",
        ],
    ].assign(A_HGA=rng.choice([37, 39, 40, 41, 43, 44], n))
    person["PECOHAB"] = person["PECOHAB"].where(person["source_year"] == 2024)
    frame = _us_frame(person.drop(columns="cps_educational_attainment"))
    path = tmp_path / "release.h5"
    with pd.HDFStore(path, "w") as store:
        for entity in frame.entities:
            table = frame.table(entity)
            if entity == "household":
                table = table.assign(household_weight=1_000.0)
            store.put(entity, table, format="table", data_columns=True)
    return path, sources


def test_the_host_and_unchanged_checks_run_on_a_release_file(
    check, tmp_path, capsys
) -> None:
    pytest.importorskip("tables")
    path, sources = _published_file(tmp_path)
    base = check.read_host(path)
    assert check.income_years(base) == [2023, 2024]
    without_pointer = sources.drop(columns="PECOHAB")
    donor = _full_survey()
    verdict, table = check.host(
        base, donor, {True: sources, False: without_pointer}, n_estimators=3
    )
    log = capsys.readouterr().out
    assert log.splitlines()[0] == "with the option: adults not in universe: 0"
    assert "income years without a pointer in the published file: ['2023']" in log
    assert log.splitlines()[-1] == f"VERDICT host: {verdict}"
    option, without = table["with_the_option"], table["without_the_option"]
    assert option["graduate_share_below_bachelors"] == 0
    assert option["pointer_partners_with_own_loan"]["2023"] > 0
    assert without["pointer_partners_with_own_loan"]["2023"] == 0
    assert set(option["adult_borrowers_by_support_channel"]) == {"asec"}
    json.dumps(table, default=float)

    hashes = check.unchanged(base, donor, without_pointer, n_estimators=3)
    assert len(hashes) == 10
    assert hashes == check.unchanged(base, donor, without_pointer, n_estimators=3)
    # A changed code within one class moves the one hash that holds it.
    other = without_pointer.assign(
        A_HGA=without_pointer["A_HGA"].replace({44: 46}).to_numpy()
    )
    moved = check.unchanged(base, donor, other, n_estimators=3)
    assert {name for name in hashes if hashes[name] != moved[name]} == {"A_HGA"}


# --------------------------------------------------------------------------- #
# Recipient definitions                                                         #
# --------------------------------------------------------------------------- #
def _household(members: list[dict[str, object]], household_id: int = 1) -> list[dict]:
    rows = []
    for index, member in enumerate(members, start=1):
        rows.append(
            {
                "person_id": household_id * 100 + index,
                "person_household_id": household_id,
                "PH_SEQ": household_id,
                "A_LINENO": index,
                "A_SPOUSE": 0,
                "PECOHAB": 0,
                "age": 40.0,
                "is_female": False,
                "PRDTRACE": 1,
                "PRDTHSP": 0,
                "A_MARITL": 7,
                "PEPAR1": -1,
                "PEPAR2": -1,
                "employment_income_before_lsr": 0.0,
                **member,
            }
        )
    return rows


def _definition_frame() -> Frame:
    rows = [
        # 1: a 30-year-old woman householder with her cohabiting partner (31),
        # his child, and her 62-year-old mother.
        *_household(
            [
                {"age": 30.0, "is_female": True, "PECOHAB": 2,
                 "employment_income_before_lsr": 40_000.0},
                {"age": 31.0, "PECOHAB": 1, "employment_income_before_lsr": 50_000.0},
                {"age": 8.0, "PEPAR1": 2},
                {"age": 62.0, "is_female": True,
                 "employment_income_before_lsr": 30_000.0},
            ],
            household_id=1,
        ),
        # 2: a married same-sex couple, the householder younger.
        *_household(
            [
                {"age": 35.0, "A_SPOUSE": 2, "A_MARITL": 1},
                {"age": 45.0, "A_SPOUSE": 1, "A_MARITL": 1},
            ],
            household_id=2,
        ),
    ]  # fmt: skip
    person = pd.DataFrame.from_records(rows)
    return _us_frame(person)


def test_recipient_definition_refuses_unknown_rules() -> None:
    with pytest.raises(ValueError, match="reference_person"):
        education_debt.RecipientDefinition(reference_person="eldest")
    with pytest.raises(ValueError, match="income_unit"):
        education_debt.RecipientDefinition(income_unit="tax_unit")


def test_default_definition_follows_the_scf_definitions() -> None:
    frame = _definition_frame()
    recipients = education_debt._recipients(frame)
    person = frame.table("person")
    features = recipients.features

    # The householder's cohabiting partner is the man of the couple; the
    # same-sex couple's older spouse leads.
    assert person["age"].to_numpy()[recipients.head_position].tolist() == [31.0, 45.0]
    assert features["is_married"].tolist() == [1.0, 1.0]
    # Household 1 counts the partner's child; the mother is no one's child.
    assert features["own_children_in_household"].tolist() == [1.0, 0.0]
    # Income sums over the couple and their children; the mother's wages are
    # outside the SCF primary economic unit.
    assert features["employment_income"].tolist() == [90_000.0, 0.0]
    assert list(features.columns) == [
        *education_debt.SCF_EDUCATION_DEBT_CANDIDATE_PREDICTORS,
        SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR,
    ]
    assert features[SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR].tolist() == [0.0, 0.0]


def test_first_receipt_definition_reproduces_the_oldest_adult_rule() -> None:
    frame = _definition_frame()
    recipients = education_debt._recipients(
        frame, education_debt.SCF_EDUCATION_DEBT_FIRST_RECEIPT_DEFINITION
    )
    person = frame.table("person")

    assert person["age"].to_numpy()[recipients.head_position].tolist() == [62.0, 45.0]
    assert recipients.features["is_married"].tolist() == [0.0, 1.0]
    assert recipients.features["own_children_in_household"].tolist() == [0.0, 0.0]


def test_income_units_sum_the_declared_members() -> None:
    frame = _definition_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    # The mother forms her own SPM unit.
    spm = tables["person"]["person_spm_unit_id"].to_numpy().copy()
    spm[3] = 9_999
    tables["person"]["person_spm_unit_id"] = spm
    tables["spm_unit"] = pd.DataFrame({"spm_unit_id": np.unique(spm)})
    frame = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )
    for unit, expected in (
        ("household", 120_000.0),
        ("spm_unit", 90_000.0),
        ("reference_couple_and_children", 90_000.0),
    ):
        definition = education_debt.RecipientDefinition(income_unit=unit)
        features = education_debt._recipients(frame, definition).features
        assert features["employment_income"].iloc[0] == expected, unit
