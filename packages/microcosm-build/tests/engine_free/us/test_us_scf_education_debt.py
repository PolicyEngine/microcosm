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
import zipfile

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import microcosm.build.us_runtime.scf_education_debt as education_debt
from microcosm.build.us_runtime.h5_io import (
    load_legacy_calibrated_us_h5,
    write_nullable_us_h5,
)
from microcosm.build.us_runtime.relationship_inputs import US_UNMARRIED_PARTNER_FLAG
from microcosm.build.us_runtime.scf_education_debt import (
    SCF_2025_FULL_EXTRACT,
    SCF_2025_SUMMARY_EXTRACT,
    SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR,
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
from test_support.paths import paths_for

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
            full = {"y1": float(y1), "yy1": float(family), "x19": 40.0 + family}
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
    # The allocation starts from the declared household head.
    (allocation,) = (
        operation.parameters
        for operation in spec.operations
        if str(operation.parameters.get("method", "")).startswith(
            "allocate_household_education_debt"
        )
    )
    assert "is_household_head" in allocation["inputs"]
    assert US_UNMARRIED_PARTNER_FLAG in allocation["inputs"]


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


def _roommate_household(household_id: int = 1) -> list[dict]:
    """The declared head and their child on lines 2 and 3, a roommate on line 1."""

    return _household(
        [
            {"age": 52.0, "is_female": True, "PRDTRACE": 2, "is_household_head": False,
             "employment_income_before_lsr": 90_000.0},
            {"age": 29.0, "is_household_head": True,
             "employment_income_before_lsr": 40_000.0},
            {"age": 5.0, "PEPAR1": 2, "is_household_head": False},
        ],
        household_id=household_id,
    )  # fmt: skip


def test_the_declared_head_is_the_reference_person_beside_a_roommate() -> None:
    frame = _us_frame(pd.DataFrame.from_records(_roommate_household()))
    recipients = education_debt._recipients(frame)

    assert recipients.head_position.tolist() == [1]
    assert recipients.spouse_position.tolist() == [-1]
    features = recipients.features.iloc[0]
    assert features["age"] == 29.0
    assert features["is_female"] == 0.0
    assert features["cps_race"] == 1.0
    assert features["own_children_in_household"] == 1.0
    # The roommate's wages are outside the head's economic unit.
    assert features["employment_income"] == 40_000.0


def test_string_household_ids_keep_the_same_debt_recipients() -> None:
    frame = _us_frame(
        pd.DataFrame.from_records([*_roommate_household(1), *_roommate_household(2)])
    )
    expected = education_debt._recipients(frame)
    labels = {1: "h01", 2: "h02"}
    person = frame.table("person")
    household = frame.table("household")
    person["person_household_id"] = person["person_household_id"].map(labels)
    household["household_id"] = household["household_id"].map(labels)
    actual = education_debt._recipients(
        frame.replace_tables(person=person, household=household)
    )
    assert actual.head_position.tolist() == expected.head_position.tolist() == [1, 4]
    pd.testing.assert_frame_equal(actual.features, expected.features, check_exact=True)


def test_the_receipt_script_picks_the_same_recipients_as_the_build(tmp_path) -> None:
    """A file read by the #1073 receipt's loader gives the build's recipients."""

    script = (
        paths_for("microcosm-build").repository
        / "experiments"
        / "build_1073_scf_education_debt_receipt.py"
    )
    spec = importlib.util.spec_from_file_location("receipt_1073", script)
    receipt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(receipt)

    frame = _us_frame(
        pd.DataFrame.from_records(
            [
                *_roommate_household(1),
                *_household(
                    [{"PECOHAB": 2, "is_household_head": True},
                     {"PECOHAB": 1, "age": 45.0, "is_household_head": False}],
                    household_id=2,
                ),
                *_household(
                    [{"is_household_head": False},
                     {"is_household_head": True, "is_female": True}],
                    household_id=3,
                ),
            ]
        )
    )  # fmt: skip
    frame = frame.with_columns(
        "person", **{US_UNMARRIED_PARTNER_FLAG: frame.person["person_id"].eq(301)}
    )
    path = tmp_path / "host.h5"
    with pd.HDFStore(path, mode="w") as store:
        for entity in frame.entities:
            table = frame.table(entity)
            if entity == "household":
                table = table.assign(household_weight=1_000.0)
            store.put(entity, table, format="table", data_columns=True)

    expected = education_debt._recipients(frame)
    read = education_debt._recipients(receipt.load_host_frame(path))
    assert read.head_position.tolist() == expected.head_position.tolist() == [1, 4, 5]
    assert read.spouse_position.tolist() == expected.spouse_position.tolist()
    pd.testing.assert_frame_equal(read.features, expected.features)


def _all_borrowing_donor() -> pd.DataFrame:
    """A donor whose every family owes something, so every household draws debt."""

    donor = _ready_donor()
    donor[SCF_EDUCATION_DEBT_TOTAL_TARGET] = np.maximum(
        donor[SCF_EDUCATION_DEBT_TOTAL_TARGET], 1_000.0
    )
    return donor


def test_the_declared_head_holds_the_debt_beside_a_roommate() -> None:
    rows = [row for number in range(1, 9) for row in _roommate_household(number)]
    frame = _us_frame(pd.DataFrame.from_records(rows))
    imputed = impute_us_scf_education_debt(
        frame, _all_borrowing_donor(), seed=6, n_estimators=10
    )

    # With no partner and no adult child, the head holds the whole draw.
    debt = (
        imputed["federal_student_loan_balance"]
        + imputed["federal_parent_plus_loan_balance"]
    )
    head = frame.table("person")["is_household_head"].to_numpy()
    assert (debt[head] > 0).all()
    assert (debt[~head] == 0).all()


def test_debt_redraws_legacy_balances_and_reuses_the_rule_after_h5(tmp_path) -> None:
    person = pd.DataFrame.from_records(
        [row for number in range(1, 9) for row in _roommate_household(number)]
    )
    roommate = person["A_LINENO"] == 1
    person["federal_student_loan_balance"] = roommate.astype(float) * 100
    person["federal_parent_plus_loan_balance"] = roommate.astype(float) * 50
    person["is_income_based_repayment_new_borrower"] = False
    person["federal_student_loan_graduate_share"] = 0.0
    donor = _all_borrowing_donor().assign(
        head_own_share=0.5,
        spouse_own_share=0.0,
        child_own_share=0.0,
        parent_plus_share=0.5,
    )

    def draw(frame):
        return with_us_scf_education_debt_inputs(
            frame,
            seed=6,
            time_period=TIME_PERIOD,
            scf_education_debt_donor=donor,
            n_estimators=10,
        )

    legacy = _us_frame(person)
    current = draw(legacy)
    assert current is not legacy
    for column in education_debt.US_SCF_EDUCATION_DEBT_BALANCE_COLUMNS:
        assert current.person[column].gt(0).equals(person["is_household_head"])
    path = tmp_path / "debt.h5"
    write_nullable_us_h5(current, path, period=TIME_PERIOD, artifact_kind="test")
    loaded = load_legacy_calibrated_us_h5(path)
    assert draw(loaded) is loaded
    stale = loaded.person
    key = education_debt.SCF_EDUCATION_DEBT_RULE_ATTR
    assert stale.attrs[key] == current.person.attrs[key]
    stale.attrs[key] = "old"
    previous = loaded.replace_tables(person=stale)
    assert draw(previous) is not previous
    constant = loaded.with_columns("person", federal_student_loan_balance=0.0)
    assert draw(constant) is not constant


@pytest.mark.parametrize(
    "change",
    [
        {"reference_person": "oldest_adult"},
        {"partnered": "married_spouse"},
        {"children": "of_reference"},
        {"income_unit": "household"},
    ],
    ids=lambda change: next(iter(change)),
)
def test_debt_redraws_when_any_part_of_its_definition_changes(change) -> None:
    frame = _us_frame(
        pd.DataFrame.from_records(
            [row for number in range(1, 9) for row in _roommate_household(number)]
        )
    )
    donor = _all_borrowing_donor().assign(
        head_own_share=0.5,
        spouse_own_share=0.0,
        child_own_share=0.0,
        parent_plus_share=0.5,
    )

    def draw(frame, **definition):
        return with_us_scf_education_debt_inputs(
            frame,
            seed=6,
            time_period=TIME_PERIOD,
            scf_education_debt_donor=donor,
            n_estimators=2,
            definition=education_debt.RecipientDefinition(**definition),
        )

    current = draw(frame)
    assert draw(current) is current
    changed = draw(current, **change)
    assert changed is not current
    assert draw(changed, **change) is changed


@pytest.mark.parametrize("head_line", [None, 1, 2])
@pytest.mark.parametrize(
    ("couple", "reference_line"),
    [
        pytest.param(
            [
                {"age": 47.0, "is_female": True, "A_SPOUSE": 2, "A_MARITL": 1},
                {"age": 41.0, "A_SPOUSE": 1, "A_MARITL": 1},
            ],
            2,
            id="married-the-man",
        ),
        pytest.param(
            [
                {"age": 35.0, "A_SPOUSE": 2, "A_MARITL": 1},
                {"age": 45.0, "A_SPOUSE": 1, "A_MARITL": 1},
            ],
            2,
            id="married-same-sex-the-older",
        ),
        pytest.param(
            [
                {"age": 30.0, "PECOHAB": 2},
                {"age": 33.0, "is_female": True, "PECOHAB": 1},
            ],
            1,
            id="cohabiting-the-man",
        ),
    ],
)
def test_a_couples_reference_person_is_the_same_whichever_partner_is_head(
    couple, reference_line, head_line
) -> None:
    person = pd.DataFrame.from_records(_household([*couple, {"age": 60.0}]))
    if head_line is not None:
        person["is_household_head"] = person["A_LINENO"] == head_line
    recipients = education_debt._recipients(_us_frame(person))

    assert recipients.head_position.tolist() == [reference_line - 1]
    assert recipients.spouse_position.tolist() == [2 - reference_line]


@pytest.mark.parametrize("pointer", ["A_SPOUSE", "PECOHAB"])
def test_one_way_pointer_keeps_both_partners_for_either_head(pointer) -> None:
    rows = []
    for number, (head, source) in enumerate(((1, 1), (1, 2), (2, 1), (2, 2)), start=1):
        couple = _household(
            [
                {"is_female": True, "employment_income_before_lsr": 60.0},
                {"employment_income_before_lsr": 40.0},
            ],
            household_id=number,
        )
        couple[source - 1][pointer] = 3 - source
        for member in couple:
            member["is_household_head"] = member["A_LINENO"] == head
        rows.extend(couple)
    recipients = education_debt._recipients(_us_frame(pd.DataFrame.from_records(rows)))
    assert recipients.head_position.tolist() == [1, 3, 5, 7]
    assert recipients.spouse_position.tolist() == [0, 2, 4, 6]
    assert recipients.features["employment_income"].tolist() == [100.0] * 4


def test_partner_flag_requires_a_unique_couple_and_yields_to_pointers() -> None:
    rows = []
    for number, (heads, partners, spouse, cohab) in enumerate(
        [
            ([2], [1], 0, 0),
            ([2], [1], 9, 2),  # Neither pointer resolves to another member.
            ([2], [1], 3, 0),
            ([2], [1], 0, 3),
            ([], [2], 0, 0),
            ([1, 3], [2], 0, 0),
            ([2], [1, 3], 0, 0),
            ([2], [2], 0, 0),
        ],
        start=1,
    ):
        members = _household(
            [
                {"employment_income_before_lsr": 40.0},
                {
                    "is_female": True,
                    "employment_income_before_lsr": 60.0,
                    "A_SPOUSE": spouse,
                    "PECOHAB": cohab,
                },
                {"employment_income_before_lsr": 10.0},
            ],
            household_id=number,
        )
        for member in members:
            member["is_household_head"] = member["A_LINENO"] in heads
            member[US_UNMARRIED_PARTNER_FLAG] = member["A_LINENO"] in partners
        rows.extend(members)
    recipients = education_debt._recipients(_us_frame(pd.DataFrame.from_records(rows)))
    assert recipients.features["is_married"].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    income = recipients.features["employment_income"]
    assert income.tolist() == [100, 100, 70, 70, 40, 40, 60, 60]


@pytest.mark.parametrize("head_line", [1, 2])
def test_an_unlinked_unmarried_couple_follows_the_declared_head(head_line) -> None:
    # These rows lack both a usable pointer and the Census partner flag.
    person = pd.DataFrame.from_records(
        _household(
            [
                {"age": 30.0, "PECOHAB": np.nan},
                {"age": 33.0, "is_female": True, "PECOHAB": np.nan},
            ]
        )
    )
    person["is_household_head"] = person["A_LINENO"] == head_line
    recipients = education_debt._recipients(_us_frame(person))

    assert recipients.head_position.tolist() == [head_line - 1]
    assert recipients.spouse_position.tolist() == [-1]


def test_a_married_couples_debt_is_the_same_whichever_partner_is_head() -> None:
    person = _person_rows(30)
    couple = person["person_household_id"] % 3 != 0
    donor = _all_borrowing_donor()
    without_flag, first_partner, second_partner = (
        impute_us_scf_education_debt(_us_frame(rows), donor, seed=5, n_estimators=10)
        for rows in (
            person,
            person.assign(is_household_head=person["A_LINENO"] == 1),
            person.assign(
                is_household_head=person["A_LINENO"] == np.where(couple, 2, 1)
            ),
        )
    )
    assert (without_flag["federal_student_loan_balance"] > 0).any()
    pd.testing.assert_frame_equal(first_partner, without_flag)
    pd.testing.assert_frame_equal(second_partner, without_flag)


@pytest.mark.parametrize("head_line", [1, 2])
def test_a_same_sex_couple_of_equal_age_follows_the_declared_head(head_line) -> None:
    person = pd.DataFrame.from_records(
        _household(
            [
                {"A_SPOUSE": 2, "A_MARITL": 1, "is_household_head": head_line == 1},
                {"A_SPOUSE": 1, "A_MARITL": 1, "is_household_head": head_line == 2},
            ]
        )
    )
    recipients = education_debt._recipients(_us_frame(person))
    assert recipients.head_position.tolist() == [head_line - 1]


@pytest.mark.parametrize(
    "flags",
    [
        None,
        [False, False, False],
        [True, False, True],
        pd.array([pd.NA, pd.NA, False], dtype="boolean"),
    ],
    ids=["no-flag-column", "nobody-flagged", "two-flagged", "missing-flags"],
)
def test_the_lowest_line_leads_without_one_declared_head(flags) -> None:
    person = pd.DataFrame.from_records(
        _household(
            [
                {"A_LINENO": 3, "age": 60.0},
                {"A_LINENO": 1, "age": 25.0},
                {"A_LINENO": 2, "age": 45.0},
            ]
        )
    )
    if flags is not None:
        person["is_household_head"] = flags
    recipients = education_debt._recipients(_us_frame(person))
    assert recipients.head_position.tolist() == [1]


def test_a_person_without_a_household_id_leads_no_other_household() -> None:
    person = pd.DataFrame.from_records(
        [*_household([{}, {}]), *_household([{}], household_id=2)]
    )
    # A frame refuses a missing id. The row stands alone here, so its flag
    # does not count towards household 1.
    person["person_household_id"] = [1.0, np.nan, 2.0]
    person["is_household_head"] = [False, True, True]

    positions, _ = education_debt._householder_couple_positions(
        person, np.array([1.0, 2.0])
    )
    assert positions.tolist() == [0, 2]
    with pytest.raises(ValueError, match=r"no householder for household id\(s\) \[3"):
        education_debt._householder_couple_positions(person, np.array([1.0, 3.0]))


_ADULT = st.tuples(st.integers(18, 80), st.booleans())


@settings(max_examples=150, deadline=None)
@given(
    households=st.lists(
        st.tuples(
            st.lists(_ADULT, min_size=1, max_size=5), st.integers(0, 4), st.booleans()
        ),
        min_size=1,
        max_size=4,
    ),
    shuffler=st.randoms(use_true_random=False),
)
@example(households=[([(52, True), (29, False)], 1, False)], shuffler=None)
def test_the_reference_person_is_the_head_or_the_partner_the_scf_lists_first(
    households, shuffler
) -> None:
    """For any household, any declared head and any order of the person rows.

    Each household is its adults' (age, is_female), the head's index, and
    whether its first two adults are married to each other.
    """

    rows, expected = [], []
    for household_id, (adults, pick, married) in enumerate(households, start=1):
        head = pick % len(adults)
        members = [
            {"age": float(age), "is_female": female, "is_household_head": index == head}
            for index, (age, female) in enumerate(adults)
        ]
        reference = head
        if married and len(adults) > 1:
            members[0]["A_SPOUSE"], members[1]["A_SPOUSE"] = 2, 1
            if head < 2:
                (head_age, head_female), (age, female) = adults[head], adults[1 - head]
                partner_first = head_female if head_female != female else age > head_age
                reference = 1 - head if partner_first else head
        household = _household(members, household_id=household_id)
        rows.extend(household)
        expected.append(household[reference]["person_id"])
    if shuffler is not None:
        shuffler.shuffle(rows)
    person = pd.DataFrame.from_records(rows)
    positions, _ = education_debt._householder_couple_positions(
        person, np.arange(1, len(households) + 1)
    )
    assert person["person_id"].to_numpy()[positions].tolist() == expected


def test_first_receipt_definition_reproduces_the_oldest_adult_rule() -> None:
    frame = _definition_frame()
    recipients = education_debt._recipients(
        frame, education_debt.SCF_EDUCATION_DEBT_FIRST_RECEIPT_DEFINITION
    )
    person = frame.table("person")

    assert person["age"].to_numpy()[recipients.head_position].tolist() == [62.0, 45.0]
    assert recipients.features["is_married"].tolist() == [0.0, 1.0]
    assert recipients.features["own_children_in_household"].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("column", ["financial_assistance", "survivor_benefits"])
def test_outside_help_and_survivor_income_are_household_income(column) -> None:
    """Somebody who lives on 30,000 from family outside the home, or on survivor
    income, has a household income of 30,000. A file built before the two inputs
    has neither column and counts none."""

    alone = [{"age": 40.0, column: 30_000.0}]
    frame = _us_frame(pd.DataFrame.from_records(_household(alone)))
    features = education_debt._recipients(frame).features
    assert features["household_income"].tolist() == [30_000.0]
    # It is no wage, interest or pension.
    for other in (
        "employment_income",
        "interest_dividend_income",
        "social_security_pension_income",
    ):
        assert features[other].tolist() == [0.0]
    older = frame.replace_tables(person=frame.table("person").drop(columns=[column]))
    features = education_debt._recipients(older).features
    assert features["household_income"].tolist() == [0.0]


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
