"""The council tax collection check (microcosm#1521, workstream 3).

Every authority, bill and published total here is synthetic: the codes are
unassigned numbers (9xxxxx) in the billing-authority entity blocks (E06900001,
W06900001, S12900001 and so on) except where a test needs the real Barnsley
and Sheffield codes of the default code changes, and no figure is a
published or modelled one.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.uk_runtime.chronicle_feed import load_uk_chronicle_feed
from microcosm.build.uk_runtime.council_tax_collection_check import (
    AFTER_REDUCTION,
    BEFORE_REDUCTION,
    CHARGEABLE,
    COUNCIL_TAX_AFTER_REDUCTION_COLUMN,
    DWELLING_COUNTS_COLUMNS,
    EMPTY_HOMES,
    ENGLAND,
    FLAGGED,
    MODELLED_ONLY,
    NO_PUBLISHED_ROWS_FOR_YEAR,
    PUBLISHED_ONLY,
    PUBLISHED_TOTALS_COLUMNS,
    PUBLISHED_YEAR_DIFFERS,
    PUBLISHED_ZERO,
    REDUCTION,
    REVIEW,
    SCOTLAND,
    SECOND_HOMES,
    SUMMARY_RELEASE_CHECK,
    SUMMARY_SCOPE,
    UK_COUNCIL_TAX_BASES,
    UK_COUNCIL_TAX_DWELLING_MEASURES,
    UK_COUNCIL_TAX_DWELLING_PERIODS,
    UK_COUNCIL_TAX_NATIONS,
    UK_COUNCIL_TAX_PUBLISHED_MEASURES,
    WALES,
    WITHIN,
    CollectionCheckThresholds,
    PublishedCouncilTaxMeasure,
    YearCarry,
    collection_status,
    council_tax_collection_gate,
    dwelling_counts_from_rows,
    dwelling_counts_table,
    fold_gap,
    load_council_tax_dwelling_counts,
    load_published_council_tax_totals,
    published_totals_from_rows,
    published_totals_table,
    uk_council_tax_collection_check,
    with_council_tax_after_reduction,
)
from microcosm.build.uk_runtime.ledger_fact_vendoring import (
    VENDORED_RESOURCE_KIND,
    feed_identity,
    vendor_row,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    distinct_count,
)

ENGLAND_NET = "mhclg.council_tax.net_collectable_debit"
WALES_NET = "welshgov.council_tax.net_collectable_debit"
SCOTLAND_NET = "scotgov.council_tax.income_after_ctr"
SCOTLAND_REDUCTION = "scotgov.council_tax_reduction.reduction_in_liability"
_MEASURES_BY_LETTER = {
    "E": (ENGLAND_NET,),
    "W": (WALES_NET,),
    "S": (SCOTLAND_NET, SCOTLAND_REDUCTION),
}
_RANK = {WITHIN: 0, REVIEW: 1, FLAGGED: 2}
_YEAR = 2024
#: The check for bills of the synthetic tables' year.
_check = partial(uk_council_tax_collection_check, fiscal_year=_YEAR)
_ENTITY_BY_LETTER = {"E": "E06", "W": "W06", "S": "S12"}


def _synthetic_code(letter: str, index: int) -> str:
    return f"{_ENTITY_BY_LETTER[letter]}9{index:05d}"


def _household(rows: list[dict], *, lineage: bool = False) -> pd.DataFrame:
    """Household rows; with ``lineage``, ids and source households too.

    A row's ``source_household_id`` defaults to its own ``household_id``.
    """

    columns = [
        "local_authority_code",
        "council_tax",
        "council_tax_rebate",
        "household_weight",
    ]
    if lineage:
        rows = [
            {
                "household_id": index + 1,
                "source_household_id": row.get("source_household_id", index + 1),
                **{column: row[column] for column in columns},
            }
            for index, row in enumerate(rows)
        ]
        columns = ["household_id", "source_household_id", *columns]
    frame = pd.DataFrame(rows, columns=columns)
    return with_council_tax_after_reduction(frame)


def _row(code: str, bill: float = 100.0, weight: float = 1.0, **extra) -> dict:
    return {
        "local_authority_code": code,
        "council_tax": bill,
        "council_tax_rebate": 0.0,
        "household_weight": weight,
        **extra,
    }


def _published(rows: list[tuple[str, str, float]], year: int = _YEAR) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "authority_code": code,
                "measure": measure,
                "value": value,
                "source": "synthetic.illustrative",
                "year": year,
            }
            for code, measure, value in rows
        ],
        columns=list(PUBLISHED_TOTALS_COLUMNS),
    )


_NATION_OF_LETTER = {"E": ENGLAND, "W": WALES, "S": SCOTLAND}
_DWELLING_CONCEPT = {
    (measure.nation, measure.role): measure.concept
    for measure in UK_COUNCIL_TAX_DWELLING_MEASURES
}


def _dwellings(
    rows: list[tuple[str, float, float, float]], fiscal_year: int = _YEAR
) -> pd.DataFrame:
    """Synthetic dwelling counts: (code, chargeable, second homes, empty homes).

    Each nation's counts are stamped with the period its councils set
    ``fiscal_year``'s tax on.
    """

    records = []
    for code, *counts in rows:
        nation = _NATION_OF_LETTER[code[0]]
        period = UK_COUNCIL_TAX_DWELLING_PERIODS[nation].label(fiscal_year)
        for role, value in zip(
            (CHARGEABLE, SECOND_HOMES, EMPTY_HOMES), counts, strict=True
        ):
            records.append(
                {
                    "authority_code": code,
                    "measure": _DWELLING_CONCEPT[(nation, role)],
                    "value": value,
                    "source": "synthetic.illustrative",
                    "period": period,
                }
            )
    return pd.DataFrame(records, columns=list(DWELLING_COUNTS_COLUMNS))


@st.composite
def synthetic_worlds(draw, lineage: bool = False):
    """Synthetic authorities, households and published totals (illustrative).

    Weights are multiples of 1/8 and bills of 1/100; authorities with
    households and authorities with published totals are drawn separately,
    so either side can miss an authority. With ``lineage`` each row draws its
    source household from a small pool, so one source can carry rows in
    several authorities, as a geographic clone does.
    """

    counts = {
        "E": draw(st.integers(1, 5)),
        "W": draw(st.integers(0, 3)),
        "S": draw(st.integers(0, 3)),
    }
    codes = [
        _synthetic_code(letter, index)
        for letter, count in counts.items()
        for index in range(1, count + 1)
    ]
    modelled = draw(st.lists(st.sampled_from(codes), unique=True))
    published = draw(st.lists(st.sampled_from(codes), unique=True))
    households = []
    for code in modelled:
        for _ in range(draw(st.integers(1, 4))):
            bill = draw(st.integers(0, 400_000)) / 100
            rebate = bill * draw(st.sampled_from([0.0, 0.25, 0.5, 1.0]))
            households.append(
                {
                    "local_authority_code": code,
                    "council_tax": bill,
                    "council_tax_rebate": rebate,
                    "household_weight": draw(st.integers(0, 4_000)) / 8,
                    "source_household_id": draw(st.integers(1, 8)),
                }
            )
    totals = []
    for code in published:
        for measure in _MEASURES_BY_LETTER[code[0]]:
            value = draw(
                st.one_of(
                    st.just(0.0),
                    st.floats(1.0, 1e9, allow_nan=False, allow_infinity=False),
                )
            )
            totals.append((code, measure, value))
    return _household(households, lineage=lineage), _published(totals)


def _codes(check, nation: str, basis: str, status: str | None = None) -> set[str]:
    table = check.authorities
    mask = (table["nation"] == nation) & (table["basis"] == basis)
    if status is not None:
        mask &= table["status"] == status
    return set(table.loc[mask, "authority_code"])


# -- the gap and the status ---------------------------------------------------


def test_fold_gap_is_zero_at_agreement_and_the_same_either_way() -> None:
    assert fold_gap(250.0, 250.0) == 0.0
    assert fold_gap(500.0, 250.0) == fold_gap(250.0, 500.0) == 1.0
    assert fold_gap(0.0, 250.0) == math.inf
    with pytest.raises(ValueError, match="positive published"):
        fold_gap(1.0, 0.0)
    with pytest.raises(ValueError, match="nonnegative modelled"):
        fold_gap(-1.0, 1.0)


def test_status_follows_the_two_thresholds() -> None:
    thresholds = CollectionCheckThresholds(review_gap=0.1, flag_gap=0.25)
    assert collection_status(0.1, thresholds) == WITHIN
    assert collection_status(0.2, thresholds) == REVIEW
    assert collection_status(0.25, thresholds) == REVIEW
    assert collection_status(0.3, thresholds) == FLAGGED
    assert collection_status(math.inf, thresholds) == FLAGGED
    with pytest.raises(ValueError, match="must not exceed"):
        CollectionCheckThresholds(review_gap=0.3, flag_gap=0.2)
    with pytest.raises(ValueError, match="finite nonnegative"):
        CollectionCheckThresholds(review_gap=-0.1)


def test_the_default_thresholds_are_reported_as_provisional() -> None:
    household = _household(
        [
            {
                "local_authority_code": "E06900001",
                "council_tax": 2000.0,
                "council_tax_rebate": 0.0,
                "household_weight": 1.0,
            }
        ]
    )
    check = _check(household, _published([("E06900001", ENGLAND_NET, 2000.0)]))
    assert check.summary["thresholds"]["provisional"] is True
    fixed = _check(
        household,
        _published([("E06900001", ENGLAND_NET, 2000.0)]),
        thresholds=CollectionCheckThresholds(0.05, 0.2, provisional=False),
    )
    assert fixed.summary["thresholds"]["provisional"] is False


# -- properties -----------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(world=synthetic_worlds(), power=st.integers(-8, 8))
def test_ratios_are_invariant_to_scaling_weights_and_totals_together(
    world, power: int
) -> None:
    household, published = world
    factor = 2.0**power
    base = _check(household, published)
    scaled = _check(
        household.assign(household_weight=household["household_weight"] * factor),
        published.assign(value=published["value"] * factor),
    )
    # A power of two scales every product and sum exactly, so the ratios,
    # gaps and statuses agree to the bit.
    columns = ["authority_code", "basis", "ratio", "fold_gap", "status"]
    pd.testing.assert_frame_equal(
        base.authorities[columns], scaled.authorities[columns]
    )
    if len(base.nations):
        pd.testing.assert_series_equal(
            base.nations["matched_ratio"], scaled.nations["matched_ratio"]
        )


@settings(max_examples=60, deadline=None)
@given(
    world=synthetic_worlds(),
    factor=st.floats(0.01, 100.0, allow_nan=False, allow_infinity=False),
)
def test_ratios_are_close_under_any_common_scale(world, factor: float) -> None:
    household, published = world
    base = _check(household, published).authorities
    scaled = _check(
        household.assign(household_weight=household["household_weight"] * factor),
        published.assign(value=published["value"] * factor),
    ).authorities
    np.testing.assert_allclose(
        scaled["ratio"].to_numpy(), base["ratio"].to_numpy(), rtol=1e-12
    )


@settings(max_examples=60, deadline=None)
@given(world=synthetic_worlds())
def test_missing_authorities_are_listed_never_dropped(world) -> None:
    household, published = world
    check = _check(household, published)
    for measure in UK_COUNCIL_TAX_PUBLISHED_MEASURES:
        letter = measure.nation[0]
        modelled = {
            code for code in household["local_authority_code"] if code[0] == letter
        }
        printed = set(
            published.loc[published["measure"] == measure.concept, "authority_code"]
        )
        listed = _codes(check, measure.nation, measure.basis)
        if not printed:
            assert not listed
            assert any(
                item["nation"] == measure.nation and item["basis"] == measure.basis
                for item in check.summary["not_compared"]
            )
            continue
        assert listed == modelled | printed
        assert (
            _codes(check, measure.nation, measure.basis, PUBLISHED_ONLY)
            == printed - modelled
        )
        assert (
            _codes(check, measure.nation, measure.basis, MODELLED_ONLY)
            == modelled - printed
        )
        entry = next(
            item
            for item in check.summary["compared"]
            if item["nation"] == measure.nation and item["basis"] == measure.basis
        )
        assert set(entry[PUBLISHED_ONLY]) == printed - modelled
        assert set(entry[MODELLED_ONLY]) == modelled - printed


@settings(max_examples=60, deadline=None)
@given(
    world=synthetic_worlds(),
    gaps=st.lists(
        st.floats(0.0, 3.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
)
def test_the_flag_is_monotone_in_the_thresholds(world, gaps: list[float]) -> None:
    household, published = world
    low_review, low_flag, high_review, high_flag = gaps
    low_review, low_flag = sorted((low_review, low_flag))
    high_review = max(high_review, low_review)
    high_flag = max(high_flag, low_flag, high_review)
    low = _check(
        household,
        published,
        thresholds=CollectionCheckThresholds(low_review, low_flag),
    ).authorities
    high = _check(
        household,
        published,
        thresholds=CollectionCheckThresholds(high_review, high_flag),
    ).authorities
    assert list(low["authority_code"]) == list(high["authority_code"])
    for before, after in zip(low["status"], high["status"], strict=True):
        if before in _RANK:
            assert _RANK[after] <= _RANK[before]
        else:
            assert after == before
    assert set(high.index[high["status"] == FLAGGED]) <= set(
        low.index[low["status"] == FLAGGED]
    )


@settings(max_examples=60, deadline=None)
@given(world=synthetic_worlds())
def test_nation_totals_equal_the_sums_of_their_authorities(world) -> None:
    household, published = world
    check = _check(household, published)
    for row in check.nations.itertuples():
        authorities = check.authorities.loc[
            (check.authorities["nation"] == row.nation)
            & (check.authorities["basis"] == row.basis)
        ]
        assert row.authorities == len(authorities)
        # A published-only authority's modelled total is NaN, not zero.
        assert (
            authorities["modelled_total"].isna() == ~authorities["has_households"]
        ).all()
        assert math.isclose(
            row.modelled_total,
            math.fsum(authorities["modelled_total"].dropna()),
            rel_tol=1e-9,
            abs_tol=1e-6,
        )
        assert row.published_total == math.fsum(authorities["published_total"].dropna())
        matched = authorities.loc[authorities["status"].isin(list(_RANK))]
        assert row.authorities_matched == len(matched)
        assert row.matched_modelled_total == math.fsum(matched["modelled_total"])
        assert row.matched_published_total == math.fsum(matched["published_total"])
        # And the nation's modelled total is its households' weighted bills.
        letter = row.nation[0]
        rows = household.loc[household["local_authority_code"].str[0] == letter]
        amount = {
            BEFORE_REDUCTION: rows["council_tax"],
            AFTER_REDUCTION: rows[COUNCIL_TAX_AFTER_REDUCTION_COLUMN],
            REDUCTION: rows["council_tax"] - rows[COUNCIL_TAX_AFTER_REDUCTION_COLUMN],
        }[row.basis]
        assert math.isclose(
            row.modelled_total,
            float(np.dot(rows["household_weight"], amount)),
            rel_tol=1e-9,
            abs_tol=1e-6,
        )


# -- like for like ------------------------------------------------------------


def test_each_nation_is_compared_on_its_published_basis_only() -> None:
    household = _household(
        [
            {
                "local_authority_code": code,
                "council_tax": 100.0,
                "council_tax_rebate": 40.0,
                "household_weight": 3.0,
            }
            for code in ("E06900001", "W06900001", "S12900001")
        ]
    )
    published = _published(
        [
            ("E06900001", ENGLAND_NET, 180.0),
            ("W06900001", WALES_NET, 180.0),
            ("S12900001", SCOTLAND_NET, 180.0),
            ("S12900001", SCOTLAND_REDUCTION, 120.0),
        ]
    )
    check = _check(household, published)
    compared = {(item["nation"], item["basis"]) for item in check.summary["compared"]}
    assert compared == {
        (ENGLAND, AFTER_REDUCTION),
        (WALES, AFTER_REDUCTION),
        (SCOTLAND, AFTER_REDUCTION),
        (SCOTLAND, REDUCTION),
    }
    not_compared = {
        (item["nation"], item["basis"]) for item in check.summary["not_compared"]
    }
    every = {(n, b) for n in UK_COUNCIL_TAX_NATIONS for b in UK_COUNCIL_TAX_BASES}
    assert not_compared == every - compared
    table = check.authorities.set_index(["authority_code", "basis"])
    # The net bills (60 x 3) meet the net totals; the reduction (40 x 3)
    # meets Scotland's reduction in liability. The gross bill (100 x 3) is
    # never set against a net total.
    for code in ("E06900001", "W06900001", "S12900001"):
        assert table.at[(code, AFTER_REDUCTION), "modelled_total"] == 180.0
        assert table.at[(code, AFTER_REDUCTION), "status"] == WITHIN
    assert table.at[("S12900001", REDUCTION), "modelled_total"] == 120.0
    assert BEFORE_REDUCTION not in set(check.authorities["basis"])


def test_the_default_register_pairs_each_nation_once_per_basis() -> None:
    pairs = [(m.nation, m.basis) for m in UK_COUNCIL_TAX_PUBLISHED_MEASURES]
    assert len(pairs) == len(set(pairs))
    assert {nation for nation, _ in pairs} == set(UK_COUNCIL_TAX_NATIONS)
    assert all((nation, AFTER_REDUCTION) in pairs for nation in UK_COUNCIL_TAX_NATIONS)
    assert (SCOTLAND, REDUCTION) in pairs


def test_a_register_with_two_measures_on_one_basis_is_refused() -> None:
    doubled = (
        *UK_COUNCIL_TAX_PUBLISHED_MEASURES,
        PublishedCouncilTaxMeasure(
            concept="synthetic.england.second_net_measure",
            nation=ENGLAND,
            basis=AFTER_REDUCTION,
            source="synthetic",
        ),
    )
    with pytest.raises(ValueError, match="two published measures"):
        published_totals_table(_published([]), measures=doubled)


def test_published_totals_are_refused_in_another_nation_or_unregistered() -> None:
    with pytest.raises(ValueError, match="another nation"):
        published_totals_table(_published([("E06900001", SCOTLAND_NET, 1.0)]))
    with pytest.raises(ValueError, match="no registered basis"):
        published_totals_table(
            _published(
                [("E06900001", "mhclg.council_tax.amount_collected_in_year", 1.0)]
            )
        )
    with pytest.raises(ValueError, match="not Great Britain billing"):
        published_totals_table(_published([("N99000001", ENGLAND_NET, 1.0)]))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        published_totals_table(_published([("E06900001", ENGLAND_NET, -1.0)]))
    with pytest.raises(ValueError, match="repeat"):
        published_totals_table(
            _published(
                [("E06900001", ENGLAND_NET, 1.0), ("E06900001", ENGLAND_NET, 2.0)]
            )
        )


def test_household_rows_need_an_authority_and_consistent_bills() -> None:
    published = _published([("E06900001", ENGLAND_NET, 1.0)])
    row = {
        "local_authority_code": "E06900001",
        "council_tax": 100.0,
        "council_tax_rebate": 0.0,
        "household_weight": 1.0,
    }
    with pytest.raises(ValueError, match="missing on some rows"):
        _check(_household([row, {**row, "local_authority_code": None}]), published)
    with pytest.raises(ValueError, match="exceeds"):
        _check(_household([row]).assign(council_tax_after_reduction=150.0), published)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        _check(_household([{**row, "household_weight": -1.0}]), published)


def test_northern_ireland_rows_are_left_out() -> None:
    household = _household(
        [
            {
                "local_authority_code": code,
                "council_tax": 100.0,
                "council_tax_rebate": 0.0,
                "household_weight": 1.0,
            }
            for code in ("E06900001", "N99000001")
        ]
    )
    check = _check(household, _published([("E06900001", ENGLAND_NET, 100.0)]))
    assert not any(code.startswith("N") for code in check.authorities["authority_code"])
    assert "Northern Ireland" in check.summary["excluded"]


# -- code changes and years -----------------------------------------------------


def test_default_code_changes_map_2025_codes_to_the_roster_and_are_listed() -> None:
    household = _household(
        [
            {
                "local_authority_code": code,
                "council_tax": 100.0,
                "council_tax_rebate": 0.0,
                "household_weight": 1.0,
            }
            for code in ("E08000016", "E08000019")
        ]
    )
    published = _published(
        [("E08000038", ENGLAND_NET, 100.0), ("E08000039", ENGLAND_NET, 100.0)]
    )
    check = _check(household, published)
    table = check.authorities.set_index("authority_code")
    assert set(table.index) == {"E08000016", "E08000019"}
    assert table.at["E08000016", "recoded_from"] == "E08000038"
    assert table.at["E08000019", "recoded_from"] == "E08000039"
    assert set(table["status"]) == {WITHIN}
    assert check.summary["recodes"] == [
        {"from": "E08000038", "to": "E08000016", "side": "published"},
        {"from": "E08000039", "to": "E08000019", "side": "published"},
    ]


def test_merged_codes_sum_and_a_double_print_is_refused() -> None:
    changes = {"E06900002": "E06900001", "E06900003": "E06900001"}
    household = _household(
        [
            {
                "local_authority_code": "E06900001",
                "council_tax": 100.0,
                "council_tax_rebate": 0.0,
                "household_weight": 2.0,
            }
        ]
    )
    merged = _check(
        household,
        _published(
            [("E06900002", ENGLAND_NET, 120.0), ("E06900003", ENGLAND_NET, 80.0)]
        ),
        code_changes=changes,
    )
    row = merged.authorities.set_index("authority_code").loc["E06900001"]
    assert row["published_total"] == 200.0
    assert row["recoded_from"] == "E06900002,E06900003"
    with pytest.raises(ValueError, match="both codes"):
        _check(
            household,
            _published(
                [("E06900001", ENGLAND_NET, 120.0), ("E06900002", ENGLAND_NET, 80.0)]
            ),
            code_changes=changes,
        )
    with pytest.raises(ValueError, match="chains"):
        _check(
            household,
            _published([]),
            code_changes={"E06900003": "E06900002", "E06900002": "E06900001"},
        )


def test_the_bills_year_picks_each_measures_published_rows() -> None:
    household = _household([_row("E06900001")])
    published = pd.concat(
        [
            _published([("E06900001", ENGLAND_NET, 100.0)], year=2024),
            _published([("E06900001", ENGLAND_NET, 300.0)], year=2025),
        ]
    )
    run = partial(uk_council_tax_collection_check, household, published)
    assert run(fiscal_year=2024).authorities["status"].tolist() == [WITHIN]
    later = run(fiscal_year=2025)
    assert later.authorities["status"].tolist() == [FLAGGED]
    entry = later.summary["compared"][0]
    assert (entry["fiscal_year"], entry["published_year"], entry["carry"]) == (
        2025,
        2025,
        None,
    )
    assert later.summary["fiscal_year"] == 2025
    # Published for other years only, with no carry: listed, never compared.
    absent = run(fiscal_year=2023)
    assert absent.authorities.empty
    (differs,) = [
        item
        for item in absent.summary["not_compared"]
        if item.get("measure") == ENGLAND_NET
    ]
    assert differs["reason"] == PUBLISHED_YEAR_DIFFERS
    assert (differs["fiscal_year"], differs["published_years"]) == (2023, [2024, 2025])
    # An empty comparison still has the nation table's columns.
    assert list(absent.nations.columns) == list(later.nations.columns)
    assert absent.nations.empty
    for bad in (2024.9, 2024.0, True, "2024", None):
        with pytest.raises(ValueError, match="opening year as an integer"):
            run(fiscal_year=bad)
    with pytest.raises(TypeError, match="fiscal_year"):
        run()


@settings(max_examples=80, deadline=None)
@given(
    years=st.sets(st.integers(2022, 2026), max_size=3),
    fiscal_year=st.integers(2022, 2026),
    carry_year=st.none() | st.integers(2022, 2026),
    factor=st.sampled_from([0.5, 1.0, 1.25, 2.0]),
)
def test_a_measure_is_read_at_the_bills_year_or_through_its_carry(
    years: set[int], fiscal_year: int, carry_year: int | None, factor: float
) -> None:
    household = _household([_row("E06900001", bill=120.0)])
    published = pd.DataFrame(
        [
            {
                "authority_code": "E06900001",
                "measure": ENGLAND_NET,
                "value": 100.0 + year,
                "source": "synthetic.illustrative",
                "year": year,
            }
            for year in sorted(years)
        ],
        columns=list(PUBLISHED_TOTALS_COLUMNS),
    )
    carries = (
        ()
        if carry_year is None
        else (YearCarry(ENGLAND_NET, carry_year, factor, "synthetic carry"),)
    )
    run = partial(
        uk_council_tax_collection_check,
        household,
        published,
        fiscal_year=fiscal_year,
        carries=carries,
    )
    if carry_year is not None and (fiscal_year in years or carry_year not in years):
        # A carry that answers no gap, or reads a year with no rows.
        with pytest.raises(ValueError, match="answers no gap|no published rows"):
            run()
        return
    check = run()
    entries = [e for e in check.summary["compared"] if e["measure"] == ENGLAND_NET]
    reasons = {
        item["reason"]
        for item in check.summary["not_compared"]
        if item.get("measure") == ENGLAND_NET
    }
    read = fiscal_year if fiscal_year in years else carry_year
    if read is None:
        assert entries == []
        assert reasons == (
            {PUBLISHED_YEAR_DIFFERS} if years else {NO_PUBLISHED_ROWS_FOR_YEAR}
        )
        assert not council_tax_collection_gate(check.summary).passed
        return
    assert reasons == set()
    (entry,) = entries
    applied = 1.0 if carry_year is None else factor
    assert (entry["fiscal_year"], entry["published_year"]) == (fiscal_year, read)
    assert entry["published_total"] == pytest.approx((100.0 + read) * applied)
    (row,) = check.authorities.itertuples()
    assert (row.fiscal_year, row.published_year) == (fiscal_year, read)
    assert row.published_before_carry == 100.0 + read
    assert row.carry_factor == applied
    assert row.ratio == pytest.approx(120.0 / ((100.0 + read) * applied))
    nation = check.nations.iloc[0]
    assert nation["carry_reason"] == ("" if carry_year is None else "synthetic carry")


@settings(max_examples=40, deadline=None)
@given(world=synthetic_worlds(), factor=st.sampled_from([0.5, 0.8, 1.25, 4.0]))
def test_a_national_carry_scales_every_published_total_by_its_factor(
    world, factor: float
) -> None:
    household, published = world
    earlier = published.assign(year=_YEAR - 1)
    carries = tuple(
        YearCarry(concept, _YEAR - 1, factor, "synthetic carry")
        for concept in sorted(set(published["measure"]))
    )
    base = _check(household, published)
    carried = _check(household, earlier, carries=carries)
    a, b = base.authorities, carried.authorities
    assert b["authority_code"].tolist() == a["authority_code"].tolist()
    has = b["has_published"].to_numpy()
    np.testing.assert_allclose(
        b.loc[has, "published_total"], a.loc[has, "published_total"] * factor
    )
    np.testing.assert_array_equal(
        b.loc[has, "published_before_carry"], a.loc[has, "published_total"]
    )
    assert b.loc[has, "carry_factor"].eq(factor).all()
    assert b.loc[~has, "carry_factor"].isna().all()
    assert b["published_year"].eq(_YEAR - 1).all() and b["fiscal_year"].eq(_YEAR).all()
    np.testing.assert_allclose(
        carried.nations["published_total"], base.nations["published_total"] * factor
    )
    for entry in carried.summary["compared"]:
        assert entry["carry"] == {
            "published_year": _YEAR - 1,
            "factor": factor,
            "reason": "synthetic carry",
        }


def test_scotland_published_for_an_earlier_year_needs_a_carry() -> None:
    # Vahid's case on #2116: Scotland publishes 2024-25 only and the bills are
    # 2026-27. Without a carry Scotland is listed, not compared; with one, each
    # council's factor (say its Band D change) carries its total. Synthetic.
    codes = ("E06900001", "S12900001", "S12900002")
    household = _household([_row(code, bill=110.0) for code in codes])
    published = pd.concat(
        [
            _published([("E06900001", ENGLAND_NET, 110.0)], year=2026),
            _published(
                [
                    (code, concept, 100.0)
                    for code in codes[1:]
                    for concept in (SCOTLAND_NET, SCOTLAND_REDUCTION)
                ],
                year=2024,
            ),
        ]
    )
    dwellings = _dwellings(
        [(code, 1_000.0, 20.0, 30.0) for code in codes], fiscal_year=2026
    )
    run = partial(
        uk_council_tax_collection_check,
        household,
        published,
        fiscal_year=2026,
        dwellings=dwellings,
    )
    plain = run()
    assert {entry["nation"] for entry in plain.summary["compared"]} == {ENGLAND}
    differs = {
        item["measure"]: item
        for item in plain.summary["not_compared"]
        if item["reason"] == PUBLISHED_YEAR_DIFFERS
    }
    assert set(differs) == {SCOTLAND_NET, SCOTLAND_REDUCTION}
    assert all(item["published_years"] == [2024] for item in differs.values())
    gate = council_tax_collection_gate(plain.summary)
    assert any(PUBLISHED_YEAR_DIFFERS in failure for failure in gate.failures)
    assert council_tax_collection_gate(
        plain.summary, allow_uncompared_measures=True
    ).passed

    band_d = {"S12900001": 1.10, "S12900002": 1.05}
    reason = "synthetic Band D change, 2024-25 to 2026-27"
    carried = run(carries=(YearCarry(SCOTLAND_NET, 2024, band_d, reason),))
    entry = next(e for e in carried.summary["compared"] if e["measure"] == SCOTLAND_NET)
    assert (entry["fiscal_year"], entry["published_year"]) == (2026, 2024)
    assert entry["carry"] == {
        "published_year": 2024,
        "factor": "per authority (see the authority table)",
        "reason": reason,
    }
    # The dwelling counts follow the bills' year, not the carried one.
    assert entry["dwelling_period"] == "2025-09"
    scotland = carried.authorities.loc[
        carried.authorities["measure"] == SCOTLAND_NET
    ].set_index("authority_code")
    for code, factor in band_d.items():
        assert scotland.at[code, "carry_factor"] == factor
        assert scotland.at[code, "published_total"] == pytest.approx(100.0 * factor)
        assert scotland.at[code, "ratio"] == pytest.approx(110.0 / (100.0 * factor))
    nation = carried.nations.set_index("measure").loc[SCOTLAND_NET]
    assert (nation["published_year"], nation["carry_reason"]) == (2024, reason)
    assert carried.summary["carries"] == [{"measure": SCOTLAND_NET, **entry["carry"]}]
    # The reduction has no carry of its own, so it stays listed.
    assert any(
        item.get("measure") == SCOTLAND_REDUCTION
        and item["reason"] == PUBLISHED_YEAR_DIFFERS
        for item in carried.summary["not_compared"]
    )


def test_a_carry_that_cannot_apply_is_refused() -> None:
    household = _household([_row("E06900001"), _row("S12900001"), _row("S12900002")])
    published = pd.concat(
        [
            _published([("E06900001", ENGLAND_NET, 100.0)], year=2026),
            _published(
                [("S12900001", SCOTLAND_NET, 100.0), ("S12900002", SCOTLAND_NET, 90.0)],
                year=2024,
            ),
        ]
    )
    run = partial(
        uk_council_tax_collection_check, household, published, fiscal_year=2026
    )

    def carry(**changes) -> tuple[YearCarry, ...]:
        fields = {
            "measure": SCOTLAND_NET,
            "published_year": 2024,
            "factor": 1.1,
            "reason": "synthetic carry",
        }
        return (YearCarry(**{**fields, **changes}),)

    refused = {
        "answers no gap": carry(measure=ENGLAND_NET, published_year=2026),
        "no published rows": carry(published_year=2025),
        r"missing \['S12900002'\]": carry(factor={"S12900001": 1.1}),
        r"not published \['S12900003'\]": carry(
            factor={"S12900001": 1.1, "S12900002": 1.1, "S12900003": 1.1}
        ),
        "gives no authority a factor": carry(factor={}),
        "needs a reason": carry(reason="  "),
        "not a registered measure": carry(measure="synthetic.unregistered"),
        "opening year as an integer": carry(published_year=2024.0),
    }
    for match, carries in refused.items():
        with pytest.raises(ValueError, match=match):
            run(carries=carries)
    for bad in (0.0, -1.0, math.nan, math.inf, True, "1.1"):
        with pytest.raises(ValueError, match="finite positive"):
            run(carries=carry(factor=bad))
        with pytest.raises(ValueError, match="finite positive"):
            run(carries=carry(factor={"S12900001": bad, "S12900002": 1.0}))
    with pytest.raises(ValueError, match="two carries"):
        run(carries=carry() + carry(factor=1.2))
    with pytest.raises(TypeError, match="YearCarry"):
        run(carries=({"measure": SCOTLAND_NET},))


def test_a_per_authority_carry_names_codes_after_the_code_changes() -> None:
    # Barnsley prints under its 2025 code; the check compares it under the
    # code the households carry, so the carry names that one.
    household = _household([_row("E08000016")])
    published = _published([("E08000038", ENGLAND_NET, 100.0)], year=2025)
    run = partial(
        uk_council_tax_collection_check, household, published, fiscal_year=2026
    )
    check = run(
        carries=(YearCarry(ENGLAND_NET, 2025, {"E08000016": 1.1}, "synthetic"),)
    )
    (row,) = check.authorities.itertuples()
    assert (row.authority_code, row.recoded_from, row.carry_factor) == (
        "E08000016",
        "E08000038",
        1.1,
    )
    with pytest.raises(ValueError, match="E08000038"):
        run(carries=(YearCarry(ENGLAND_NET, 2025, {"E08000038": 1.1}, "synthetic"),))


def test_a_zero_published_total_is_listed_not_divided() -> None:
    household = _household(
        [
            {
                "local_authority_code": "E06900001",
                "council_tax": 100.0,
                "council_tax_rebate": 0.0,
                "household_weight": 1.0,
            }
        ]
    )
    check = _check(household, _published([("E06900001", ENGLAND_NET, 0.0)]))
    assert check.authorities["status"].tolist() == [PUBLISHED_ZERO]
    assert check.summary["compared"][0][PUBLISHED_ZERO] == ["E06900001"]


# -- disclosure ---------------------------------------------------------------


def test_thin_authorities_are_marked_below_the_floor() -> None:
    # Two source households carry the first authority, three the second.
    sources = [("E06900001", 1), ("E06900001", 2)] + [
        ("E06900002", source) for source in (3, 4, 5)
    ]
    household = _household(
        [_row(code, source_household_id=source) for code, source in sources],
        lineage=True,
    )
    check = _check(
        household,
        _published(
            [("E06900001", ENGLAND_NET, 200.0), ("E06900002", ENGLAND_NET, 300.0)]
        ),
    )
    table = check.authorities.set_index("authority_code")
    assert table.at["E06900001", "source_households"] == 2
    assert bool(table.at["E06900001", "support_below_floor"]) is True
    assert table.at["E06900002", "source_households"] == 3
    assert bool(table.at["E06900002", "support_below_floor"]) is False
    assert check.summary["disclosure_checked"] is True
    # The floor count is one part of the summary's check; the joint check of
    # every table a run publishes is the other, so the summary stays local.
    assert check.summary["summary_scope"] == SUMMARY_SCOPE
    assert check.summary["summary_release_check"] == SUMMARY_RELEASE_CHECK
    assert check.summary["compared"][0]["below_floor"] == ["E06900001"]
    unlabelled = _check(
        household.drop(columns=["source_household_id"]),
        _published([("E06900001", ENGLAND_NET, 200.0)]),
    )
    assert unlabelled.authorities["source_households"].isna().all()
    assert unlabelled.summary["compared"][0]["below_floor"] is None
    # Without the count, the summary says no disclosure check ran.
    assert unlabelled.summary["disclosure_checked"] is False
    assert unlabelled.summary["summary_scope"] == SUMMARY_SCOPE


def test_a_below_floor_authority_status_is_withheld_from_summary_and_gate() -> None:
    # E06900001 rests on one source household and is far off its total;
    # E06900002 and E06900003 rest on three each and agree.
    rows = [_row("E06900001", bill=500.0, source_household_id=1)] + [
        _row(code, source_household_id=10 * block + source)
        for block, code in enumerate(("E06900002", "E06900003"), start=1)
        for source in (1, 2, 3)
    ]
    household = _household(rows, lineage=True)
    published = _published(
        [
            ("E06900001", ENGLAND_NET, 100.0),
            ("E06900002", ENGLAND_NET, 300.0),
            ("E06900003", ENGLAND_NET, 300.0),
        ]
    )
    check = _check(household, published)
    # The run-directory table keeps the reading.
    table = check.authorities.set_index("authority_code")
    assert table.at["E06900001", "status"] == FLAGGED
    entry = check.summary["compared"][0]
    assert entry["below_floor"] == ["E06900001"]
    for status in (REVIEW, FLAGGED, PUBLISHED_ONLY, MODELLED_ONLY, PUBLISHED_ZERO):
        assert "E06900001" not in entry[status]
    assert entry["counts"][FLAGGED] == 0
    assert entry["counts"][WITHIN] == 2
    assert entry["authorities"] == 3
    assert entry["authorities_matched"] == 2
    result = _england_gate(check.summary)
    assert result.passed
    assert result.details["comparisons"][0]["below_floor"] == 1


def test_a_thin_remainder_withholds_the_nation_total() -> None:
    # Three matched authorities on three source households each, and one
    # modelled-only authority on a single source household: the nation's
    # modelled total less the matched ratio times the public matched totals
    # would give that authority's total back.
    rows = [
        _row(code, bill=100.0, weight=5.0, source_household_id=10 * block + source)
        for block, code in enumerate(("E06900001", "E06900002", "E06900003"), 1)
        for source in (1, 2, 3)
    ] + [_row("E06900009", bill=777.0, weight=3.0, source_household_id=99)]
    household = _household(rows, lineage=True)
    published = _published(
        [
            (code, ENGLAND_NET, 1500.0)
            for code in ("E06900001", "E06900002", "E06900003")
        ]
    )
    entry = _check(household, published).summary["compared"][0]
    assert entry["below_floor"] == ["E06900009"]
    assert entry[MODELLED_ONLY] == []
    assert entry["modelled_total"] == UK_WITHHELD
    assert entry["matched_ratio"] == 1.0
    # With the modelled-only authority on three source households, nothing
    # is withheld.
    wider = _household(
        rows[:-1]
        + [
            _row("E06900009", bill=777.0, weight=1.0, source_household_id=source)
            for source in (97, 98, 99)
        ],
        lineage=True,
    )
    entry = _check(wider, published).summary["compared"][0]
    assert entry["below_floor"] == []
    assert entry[MODELLED_ONLY] == ["E06900009"]
    assert entry["modelled_total"] == pytest.approx(4500.0 + 3 * 777.0)


def test_a_thin_matched_group_withholds_the_matched_ratio() -> None:
    household = _household(
        [_row("E06900001", source_household_id=1)]
        + [_row("E06900002", source_household_id=source) for source in (2, 3, 4)],
        lineage=True,
    )
    entry = _check(household, _published([("E06900001", ENGLAND_NET, 100.0)])).summary[
        "compared"
    ][0]
    assert entry["matched_ratio"] == UK_WITHHELD
    # The remainder (E06900002) rests on three, the nation on four.
    assert entry["modelled_total"] == 400.0


def test_interleaved_authorities_sharing_sources_do_not_clear_the_floor() -> None:
    matched, first, second = "E06900001", "E06900002", "E06900003"
    household = _household(
        [
            _row(first, source_household_id=1),
            _row(matched, source_household_id=3),
            _row(second, source_household_id="1"),
            _row(first, source_household_id=2),
            _row(second, source_household_id=2),
            _row(matched, source_household_id=4),
            _row(first, source_household_id=1.0),
            _row(second, weight=0, source_household_id=6),
            _row(matched, source_household_id=5),
        ],
        lineage=True,
    )
    check = _check(household, _published([(matched, ENGLAND_NET, 300.0)]))
    assert check.authorities.set_index("authority_code")[
        "source_households"
    ].to_dict() == {
        matched: 3,
        first: 2,
        second: 2,
    }
    entry = check.summary["compared"][0]
    assert entry["below_floor"] == [first, second]
    assert entry["modelled_total"] == UK_WITHHELD
    assert entry["matched_ratio"] == 1.0


def test_blank_lineage_cannot_make_a_source_look_absent() -> None:
    household = _household([_row("E06900001", source_household_id="  ")], lineage=True)
    with pytest.raises(ValueError, match="source_household_id is blank"):
        _check(household, _published([("E06900001", ENGLAND_NET, 100.0)]))


def test_below_floor_recode_and_flag_stay_in_the_local_table() -> None:
    old, new = "E06900002", "E06900001"
    check = _check(
        _household([_row(old)], lineage=True),
        _published([(new, ENGLAND_NET, 500.0)]),
        code_changes={old: new},
    )
    assert check.authorities.loc[0, "recoded_from"] == old
    assert check.authorities.loc[0, "status"] == FLAGGED
    assert check.summary["recodes"] == []
    entry = check.summary["compared"][0]
    assert entry["below_floor"] == [new]
    assert entry["matched_ratio"] == entry["modelled_total"] == UK_WITHHELD
    result = _england_gate(check.summary)
    assert not result.passed
    assert result.details["recodes"] == []
    assert result.details["comparisons"][0]["matched_ratio"] == UK_WITHHELD
    assert all(new not in failure and old not in failure for failure in result.failures)


@settings(max_examples=80, deadline=None)
@given(world=synthetic_worlds(lineage=True))
def test_the_summary_never_carries_a_below_floor_reading(world) -> None:
    household, published = world
    check = _check(household, published)
    assert check.summary["disclosure_checked"] is True
    json.loads(json.dumps(check.summary, allow_nan=False))
    codes = household["local_authority_code"].to_numpy()
    sources = household["source_household_id"].to_numpy()
    weights = household["household_weight"].to_numpy()

    def carried(group) -> int:
        return distinct_count(sources, np.isin(codes, list(group)), weights)

    for entry in check.summary["compared"]:
        table = check.authorities.loc[
            (check.authorities["nation"] == entry["nation"])
            & (check.authorities["basis"] == entry["basis"])
        ]
        # Each authority's count is the receipts' rule on its own rows.
        for row in table.itertuples():
            assert row.source_households == carried([row.authority_code])
            assert bool(row.support_below_floor) == (
                0 < row.source_households < UK_DISCLOSURE_FLOOR
            )
        thin = set(table.loc[table["support_below_floor"], "authority_code"])
        assert set(entry["below_floor"]) == thin
        listed = [
            code
            for status in (
                REVIEW,
                FLAGGED,
                PUBLISHED_ONLY,
                MODELLED_ONLY,
                PUBLISHED_ZERO,
            )
            for code in entry[status]
        ]
        assert not thin & set(listed)
        assert sum(entry["counts"].values()) + len(thin) == entry["authorities"]
        # A nation figure is printed only when neither it nor the remainder
        # outside the matched authorities rests on one or two households.
        matched = table["status"].isin(list(_RANK))
        nation_sources = carried(table.loc[table["has_households"], "authority_code"])
        remainder = carried(
            table.loc[table["has_households"] & ~matched, "authority_code"]
        )
        floor_hit = any(
            0 < n < UK_DISCLOSURE_FLOOR for n in (nation_sources, remainder)
        )
        assert (entry["modelled_total"] == UK_WITHHELD) == floor_hit
        matched_sources = carried(table.loc[matched, "authority_code"])
        assert (entry["matched_ratio"] == UK_WITHHELD) == (
            0 < matched_sources < UK_DISCLOSURE_FLOOR
        )
        result = council_tax_collection_gate(check.summary, allow_unmatched=True)
        assert not any(code in failure for failure in result.failures for code in thin)


# -- the gate -----------------------------------------------------------------

#: The gate on an England-only comparison, which leaves the other nations'
#: registered measures without rows on purpose.
_england_gate = partial(council_tax_collection_gate, allow_uncompared_measures=True)


def _three_sourced(codes: tuple[str, ...], bill: float = 100.0) -> pd.DataFrame:
    """Household rows with three source households behind each authority."""

    return _household(
        [
            _row(code, bill=bill, weight=1 / 3, source_household_id=10 * block + source)
            for block, code in enumerate(codes, start=1)
            for source in (1, 2, 3)
        ],
        lineage=True,
    )


def test_the_gate_reads_flag_share_and_unmatched_authorities() -> None:
    codes = ("E06900001", "E06900002", "E06900003")
    household = _three_sourced(codes)
    agreeing = _published([(code, ENGLAND_NET, 100.0) for code in codes])
    summary = _check(household, agreeing).summary
    assert _england_gate(summary).passed
    one_off = agreeing.assign(value=[100.0, 100.0, 500.0])
    summary = _check(household, one_off).summary
    result = _england_gate(summary)
    assert not result.passed
    assert "E06900003" in result.failures[0]
    assert _england_gate(summary, maximum_flagged_share=0.5).passed
    two = agreeing.iloc[:2]
    summary = _check(household, two).summary
    assert not _england_gate(summary).passed
    assert _england_gate(summary, allow_unmatched=True).passed
    details = _england_gate(summary).details
    json.dumps(details)
    assert details["thresholds"]["provisional"] is True
    assert details["disclosure_checked"] is True


def test_the_gate_gives_counts_not_codes_without_a_disclosure_check() -> None:
    codes = ("E06900001", "E06900002", "E06900003")
    household = _three_sourced(codes).drop(columns=["source_household_id"])
    published = _published(
        [
            (code, ENGLAND_NET, value)
            for code, value in zip(codes, (100, 100, 500), strict=True)
        ]
    )
    recoded = "E06900004"
    summary = _check(
        household, published.iloc[1:], code_changes={codes[0]: recoded}
    ).summary
    assert summary["recodes"]
    result = council_tax_collection_gate(summary)
    assert not result.passed
    assert result.details["disclosure_checked"] is False
    assert result.details["summary_scope"] == "run directory only"
    assert result.details["comparisons"][0]["matched_ratio"] == UK_WITHHELD
    assert result.details["recodes"] == []
    assert all(code not in str(result) for code in (*codes, recoded))
    assert any("1 of 2 matched authorities flagged" in f for f in result.failures)
    assert any("1 authorities without a pair" in f for f in result.failures)


def test_the_gate_fails_when_nothing_is_compared() -> None:
    household = _three_sourced(("E06900001",))
    published = _published([("E06900001", ENGLAND_NET, 100.0)], year=2024)
    summary = uk_council_tax_collection_check(
        household, published, fiscal_year=2025
    ).summary
    assert summary["compared"] == []
    result = council_tax_collection_gate(summary)
    assert not result.passed
    assert result.failures[0].startswith("Nothing was compared")
    # Allowing a missing measure never lets an empty comparison pass.
    for allowed in (
        {"allow_unmatched": True},
        {"allow_uncompared_measures": True},
        {"allow_unmatched": True, "allow_uncompared_measures": True},
    ):
        assert not council_tax_collection_gate(summary, **allowed).passed
    empty = _check(household, _published([])).summary
    assert not council_tax_collection_gate(empty).passed


def test_the_gate_fails_when_a_registered_measure_has_no_rows() -> None:
    household = _three_sourced(("E06900001",))
    summary = _check(household, _published([("E06900001", ENGLAND_NET, 100.0)])).summary
    missing = {
        (item["nation"], item["basis"])
        for item in summary["not_compared"]
        if item["reason"] == NO_PUBLISHED_ROWS_FOR_YEAR
    }
    assert missing == {
        (WALES, AFTER_REDUCTION),
        (SCOTLAND, AFTER_REDUCTION),
        (SCOTLAND, REDUCTION),
    }
    result = council_tax_collection_gate(summary)
    assert not result.passed
    assert "no published rows for the year compared" in result.failures[-1]
    assert council_tax_collection_gate(summary, allow_uncompared_measures=True).passed


def test_the_gate_fails_when_no_authority_is_matched() -> None:
    household = _three_sourced(("E06900001",))
    summary = _check(household, _published([("E06900002", ENGLAND_NET, 100.0)])).summary
    entry = summary["compared"][0]
    assert entry[PUBLISHED_ONLY] == ["E06900002"]
    assert entry[MODELLED_ONLY] == ["E06900001"]
    result = council_tax_collection_gate(
        summary, allow_unmatched=True, allow_uncompared_measures=True
    )
    assert not result.passed
    assert result.failures == (
        f"{ENGLAND} {AFTER_REDUCTION} ({ENGLAND_NET}, {_YEAR}): no authority has "
        "both a modelled and a published total.",
    )


# -- the loader ---------------------------------------------------------------


def _consumer_fact(
    code: str,
    concept: str,
    value: float,
    *,
    level: str = "local_authority",
    unit: str = "gbp",
    year: int = _YEAR,
) -> dict:
    record_set = "synthetic.illustrative.record_set"
    return {
        "aggregate_fact_key": f"ledger.aggregate.{code}.{concept}",
        "semantic_fact_key": f"ledger.semantic.{code}.{concept}",
        "observed_measure": {
            "source_concept": concept,
            "source_measure_id": concept.rsplit(".", 1)[-1],
            "unit": unit,
        },
        "aggregation": {"method": "sum"},
        "entity": {"name": "government", "role": "billing_authority"},
        "geography": {"id": code, "level": level, "vintage": "lad_2023"},
        "period": {"type": "fiscal_year", "value": year},
        "period_coverage": {"start_date": None, "end_date": None, "basis": "fiscal"},
        "layout": {
            "record_set_id": record_set,
            "groupby_dimension": "synthetic.geography_row",
            "groupby_value_id": code.lower(),
            "table_record_kind": "total",
        },
        "dimensions": {},
        "lineage": {"source_record_id": f"{record_set}.{code}"},
        "source": {"source_name": "synthetic"},
        "value": value,
        "illustrative": True,
    }


def _synthetic_facts() -> list[dict]:
    return [
        _consumer_fact("E06900001", ENGLAND_NET, 1_500_000.0),
        _consumer_fact("E92000001", ENGLAND_NET, 1_500_000.0, level="country"),
        _consumer_fact("W06900001", WALES_NET, 700_000.0),
        _consumer_fact("S12900001", SCOTLAND_NET, 900_000.0),
        _consumer_fact("S12900001", SCOTLAND_REDUCTION, 60_000.0),
        _consumer_fact("E06900001", "mhclg.council_tax.amount_collected_in_year", 1.0),
    ]


def _expected_loaded() -> list[tuple[str, str, float, int]]:
    return [
        ("E06900001", ENGLAND_NET, 1_500_000.0, _YEAR),
        ("S12900001", SCOTLAND_NET, 900_000.0, _YEAR),
        ("S12900001", SCOTLAND_REDUCTION, 60_000.0, _YEAR),
        ("W06900001", WALES_NET, 700_000.0, _YEAR),
    ]


def _loaded(table: pd.DataFrame) -> list[tuple[str, str, float, int]]:
    assert list(table.columns[: len(PUBLISHED_TOTALS_COLUMNS)]) == list(
        PUBLISHED_TOTALS_COLUMNS
    )
    return [
        (row.authority_code, row.measure, row.value, row.year)
        for row in table.itertuples()
    ]


def test_the_loader_reads_consumer_facts_lines(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    path.write_text("".join(json.dumps(fact) + "\n" for fact in _synthetic_facts()))
    table = load_published_council_tax_totals(path)
    assert _loaded(table) == _expected_loaded()
    assert set(table["source"]) == {"synthetic.illustrative.record_set"}


def _vendored_payload(rows: list[dict], **feed_changes) -> dict:
    """A synthetic vendored resource recording the committed feed pin."""

    return {
        "kind": VENDORED_RESOURCE_KIND,
        "resource": "synthetic_illustrative_vendored.json",
        "illustrative": True,
        "source_fact_feed": {
            **feed_identity(load_uk_chronicle_feed()),
            **feed_changes,
        },
        "row_count": len(rows),
        "rows": rows,
    }


def test_the_loader_reads_a_vendored_resource(tmp_path: Path) -> None:
    rows = [vendor_row(fact) for fact in _synthetic_facts()]
    path = tmp_path / "synthetic_illustrative_vendored.json"
    path.write_text(json.dumps(_vendored_payload(rows)))
    assert _loaded(load_published_council_tax_totals(path)) == _expected_loaded()
    path.write_text(json.dumps({"kind": "something_else", "rows": []}))
    with pytest.raises(ValueError, match="not a vendored"):
        load_published_council_tax_totals(path)


def test_the_loader_refuses_a_resource_vendored_from_another_feed(
    tmp_path: Path,
) -> None:
    rows = [vendor_row(fact) for fact in _synthetic_facts()]
    path = tmp_path / "synthetic_illustrative_vendored.json"
    path.write_text(json.dumps(_vendored_payload(rows, source_commit="0" * 40)))
    with pytest.raises(ValueError, match="differs from the committed UK pin"):
        load_published_council_tax_totals(path)
    unrecorded = _vendored_payload(rows)
    del unrecorded["source_fact_feed"]
    path.write_text(json.dumps(unrecorded))
    with pytest.raises(ValueError, match="records no source_fact_feed"):
        load_published_council_tax_totals(path)


def test_vendored_rows_become_the_published_table() -> None:
    # The rows vendored_rows returns for a packaged resource.
    rows = [vendor_row(fact) for fact in _synthetic_facts()]
    assert _loaded(published_totals_from_rows(rows)) == _expected_loaded()
    with pytest.raises(ValueError, match="no local-authority total"):
        published_totals_from_rows(rows[1:2] + rows[-1:])
    with pytest.raises(ValueError, match="no local-authority total"):
        published_totals_from_rows([])


@pytest.mark.parametrize("year", [True, np.bool_(False), 2024.9, "2024.9", None])
def test_published_years_are_checked_before_conversion(year) -> None:
    table = _published([("E06900001", ENGLAND_NET, 100.0)]).assign(year=year)
    row = vendor_row(_synthetic_facts()[0])
    row["period"]["value"] = year
    with pytest.raises(ValueError, match="integer year"):
        published_totals_table(table)
    with pytest.raises(ValueError, match="integer year"):
        published_totals_from_rows([row])


def test_chronicle_period_can_be_a_string_of_digits() -> None:
    row = vendor_row(_synthetic_facts()[0])
    row["period"]["value"] = str(_YEAR)
    assert published_totals_from_rows([row])["year"].tolist() == [_YEAR]


@pytest.mark.parametrize("column", ["authority_code", "measure", "source"])
@pytest.mark.parametrize("missing", [None, "   "])
def test_published_totals_need_a_code_measure_and_source(column, missing) -> None:
    table = _published([("E06900001", ENGLAND_NET, 100.0)])
    table[column] = missing
    with pytest.raises(ValueError, match=f"nonblank {column}"):
        published_totals_table(table)


def test_the_loader_refuses_a_file_with_no_registered_total(tmp_path: Path) -> None:
    # A country row and an unregistered concept only: a wrong file or a
    # vendoring selection that missed.
    facts = [_synthetic_facts()[1], _synthetic_facts()[-1]]
    lines = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    lines.write_text("".join(json.dumps(fact) + "\n" for fact in facts))
    with pytest.raises(ValueError, match="no local-authority total"):
        load_published_council_tax_totals(lines)
    vendored = tmp_path / "synthetic_illustrative_vendored.json"
    vendored.write_text(
        json.dumps(_vendored_payload([vendor_row(fact) for fact in facts]))
    )
    with pytest.raises(ValueError, match="no local-authority total"):
        load_published_council_tax_totals(vendored)
    table = tmp_path / "synthetic_illustrative_totals.csv"
    _published([]).to_csv(table, index=False)
    with pytest.raises(ValueError, match="holds no published total"):
        load_published_council_tax_totals(table)


def test_a_country_code_is_not_an_authority(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_totals.csv"
    _published(
        [("E06900001", ENGLAND_NET, 100.0), ("E92000001", ENGLAND_NET, 100.0)]
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"not Great Britain billing.*E92000001"):
        load_published_council_tax_totals(path)
    for code in ("W92000004", "S92000003", "E12000007", "E10000002"):
        with pytest.raises(ValueError, match="not Great Britain billing"):
            published_totals_table(_published([(code, ENGLAND_NET, 1.0)]))
    with pytest.raises(ValueError, match="not billing authorities"):
        _check(
            _household([_row("E92000001")]),
            _published([("E06900001", ENGLAND_NET, 100.0)]),
        )
    with pytest.raises(ValueError, match="not between billing authorities"):
        _check(
            _household([_row("E06900001")]),
            _published([("E06900001", ENGLAND_NET, 100.0)]),
            code_changes={"E10000002": "E06900001"},
        )


def test_the_loader_reads_the_table_itself_and_checks_a_digest(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_totals.csv"
    _published([("E06900001", ENGLAND_NET, 1_500_000.0)]).to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    table = load_published_council_tax_totals(path, expected_sha256=digest)
    assert _loaded(table) == [("E06900001", ENGLAND_NET, 1_500_000.0, _YEAR)]
    with pytest.raises(ValueError, match="sha256"):
        load_published_council_tax_totals(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match=r"\.json, \.jsonl or \.csv"):
        load_published_council_tax_totals(tmp_path / "totals.parquet")


def test_the_loader_refuses_a_total_not_in_gbp(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    path.write_text(
        json.dumps(_consumer_fact("E06900001", ENGLAND_NET, 1.0, unit="count")) + "\n"
    )
    with pytest.raises(ValueError, match="not a sum in GBP"):
        load_published_council_tax_totals(path)


def test_loaded_totals_feed_the_check(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    path.write_text("".join(json.dumps(fact) + "\n" for fact in _synthetic_facts()))
    household = _household(
        [
            {
                "local_authority_code": "E06900001",
                "council_tax": 2_000.0,
                "council_tax_rebate": 500.0,
                "household_weight": 1_000.0,
            }
        ]
    )
    check = _check(household, load_published_council_tax_totals(path))
    england = check.authorities.loc[check.authorities["nation"] == ENGLAND]
    assert england["ratio"].tolist() == [1.0]
    assert _codes(check, WALES, AFTER_REDUCTION, PUBLISHED_ONLY) == {"W06900001"}
    assert _codes(check, SCOTLAND, REDUCTION, PUBLISHED_ONLY) == {"S12900001"}


def test_with_council_tax_after_reduction_floors_at_zero() -> None:
    frame = pd.DataFrame(
        {"council_tax": [100.0, 50.0], "council_tax_rebate": [30.0, 80.0]}
    )
    out = with_council_tax_after_reduction(frame)
    assert out[COUNCIL_TAX_AFTER_REDUCTION_COLUMN].tolist() == [70.0, 0.0]
    assert COUNCIL_TAX_AFTER_REDUCTION_COLUMN not in frame


# -- second homes and empty homes beside the ratio (D8) -----------------------


def test_each_nation_registers_its_three_dwelling_counts() -> None:
    by_nation: dict[str, dict[str, str]] = {}
    for measure in UK_COUNCIL_TAX_DWELLING_MEASURES:
        by_nation.setdefault(measure.nation, {})[measure.role] = measure.concept
    assert by_nation == {
        ENGLAND: {
            CHARGEABLE: "mhclg.council_taxbase.chargeable_dwellings",
            SECOND_HOMES: "mhclg.council_taxbase.second_homes",
            EMPTY_HOMES: "mhclg.council_taxbase.empty_dwellings",
        },
        WALES: {
            CHARGEABLE: "welshgov.council_tax_dwellings.all_chargeable_dwellings",
            SECOND_HOMES: "welshgov.council_tax_dwellings.total_chargeable_second_homes",
            EMPTY_HOMES: (
                "welshgov.council_tax_dwellings.total_chargeable_empty_properties"
            ),
        },
        SCOTLAND: {
            CHARGEABLE: "scotgov.chargeable_dwellings_total",
            SECOND_HOMES: "scotgov.council_tax.second_homes",
            EMPTY_HOMES: "scotgov.council_tax.empty_properties",
        },
    }
    # Each nation counts in the autumn before the year opens.
    assert {
        nation: UK_COUNCIL_TAX_DWELLING_PERIODS[nation].label(2026)
        for nation in UK_COUNCIL_TAX_NATIONS
    } == {ENGLAND: "2025-10", WALES: "2026", SCOTLAND: "2025-09"}
    # A share needs all three counts, each in one role.
    with pytest.raises(ValueError, match="a share needs all three"):
        dwelling_counts_table([], measures=UK_COUNCIL_TAX_DWELLING_MEASURES[1:])
    twice = replace(UK_COUNCIL_TAX_DWELLING_MEASURES[0], concept="synthetic.count")
    with pytest.raises(ValueError, match="two dwelling counts"):
        dwelling_counts_table([], measures=(*UK_COUNCIL_TAX_DWELLING_MEASURES, twice))


@settings(max_examples=40, deadline=None)
@given(world=synthetic_worlds(lineage=True), data=st.data())
def test_dwelling_shares_sit_beside_the_ratios_and_move_nothing(world, data) -> None:
    household, published = world
    codes = sorted(
        set(household["local_authority_code"]) | set(published["authority_code"])
    )
    counted = data.draw(st.lists(st.sampled_from(codes), unique=True)) if codes else []
    rows = []
    for code in counted:
        chargeable = data.draw(st.integers(1, 5_000))
        second = data.draw(st.integers(0, chargeable))
        empty = data.draw(st.integers(0, chargeable - second))
        rows.append((code, float(chargeable), float(second), float(empty)))
    plain = _check(household, published)
    shared = _check(household, published, dwellings=_dwellings(rows))
    # Nothing is judged on a share: the statuses, ratios and gate are the same.
    for column in ("authority_code", "status", "ratio", "fold_gap", "published_total"):
        pd.testing.assert_series_equal(
            shared.authorities[column], plain.authorities[column]
        )
    gate, plain_gate = (
        council_tax_collection_gate(shared.summary),
        council_tax_collection_gate(plain.summary),
    )
    assert (gate.passed, gate.failures) == (plain_gate.passed, plain_gate.failures)
    expected = {
        code: (second + empty) / chargeable for code, chargeable, second, empty in rows
    }
    for row in shared.authorities.itertuples():
        if row.authority_code in expected:
            assert row.second_or_empty_share == pytest.approx(
                expected[row.authority_code]
            )
        else:
            assert math.isnan(row.second_or_empty_share)
    assert plain.authorities["second_or_empty_share"].isna().all()
    assert plain.authorities["dwelling_period"].isna().all()
    # A nation's share is its published counts' alone: the ratio of its sums.
    for nation_row in shared.nations.itertuples():
        held = [r for r in rows if _NATION_OF_LETTER[r[0][0]] == nation_row.nation]
        if not held:
            assert math.isnan(nation_row.second_or_empty_share)
            continue
        assert nation_row.second_or_empty_share == pytest.approx(
            sum(r[2] + r[3] for r in held) / sum(r[1] for r in held)
        )
    for entry in shared.summary["compared"]:
        reportable = {
            code
            for code in shared.authorities.loc[
                (shared.authorities["measure"] == entry["measure"])
                & ~shared.authorities["support_below_floor"].fillna(False).astype(bool),
                "authority_code",
            ]
        }
        assert set(entry["without_dwelling_counts"]) == reportable - set(expected)
    assert all(e["without_dwelling_counts"] is None for e in plain.summary["compared"])
    assert (shared.summary["dwelling_counts"], plain.summary["dwelling_counts"]) == (
        True,
        False,
    )


def test_a_second_homes_authority_shows_its_share_beside_its_gap() -> None:
    # The review's case: published totals carry the charges and premiums on
    # second homes and empty homes, which no resident household carries in
    # the model, so an authority with many of them reads low. Synthetic.
    household = _household(
        [_row("W06900001", bill=100.0), _row("W06900002", bill=85.0)]
    )
    published = _published(
        [("W06900001", WALES_NET, 100.0), ("W06900002", WALES_NET, 100.0)]
    )
    dwellings = _dwellings(
        [("W06900001", 1_000.0, 10.0, 10.0), ("W06900002", 1_000.0, 120.0, 30.0)]
    )
    check = _check(household, published, dwellings=dwellings)
    table = check.authorities.set_index("authority_code")
    assert table.at["W06900001", "status"] == WITHIN
    assert table.at["W06900001", "second_or_empty_share"] == pytest.approx(0.02)
    assert table.at["W06900002", "status"] == REVIEW
    assert table.at["W06900002", "second_or_empty_share"] == pytest.approx(0.15)
    assert table.at["W06900002", "dwelling_period"] == str(_YEAR)
    (entry,) = [e for e in check.summary["compared"] if e["nation"] == WALES]
    assert entry["second_or_empty_share"] == pytest.approx(170 / 2_000)
    assert entry["dwelling_period"] == str(_YEAR)
    assert entry["dwelling_sources"] == ["synthetic.illustrative"]
    assert entry["without_dwelling_counts"] == []
    # The summary names authorities, never one authority's share.
    assert "0.15" not in json.dumps(check.summary)


def test_only_the_counts_the_years_tax_is_set_on_are_read() -> None:
    household = _household([_row("E06900001"), _row("W06900001")])
    published = _published(
        [("E06900001", ENGLAND_NET, 100.0), ("W06900001", WALES_NET, 100.0)],
        year=2026,
    )
    current = _dwellings(
        [("E06900001", 100.0, 10.0, 5.0), ("W06900001", 200.0, 20.0, 0.0)],
        fiscal_year=2026,
    )
    earlier = _dwellings(
        [("E06900001", 100.0, 50.0, 50.0), ("W06900001", 200.0, 100.0, 100.0)],
        fiscal_year=2025,
    )
    check = uk_council_tax_collection_check(
        household,
        published,
        fiscal_year=2026,
        dwellings=pd.concat([current, earlier], ignore_index=True),
    )
    table = check.authorities.set_index("authority_code")
    assert table.at["E06900001", "second_or_empty_share"] == pytest.approx(0.15)
    assert table.at["W06900001", "second_or_empty_share"] == pytest.approx(0.1)
    assert table.at["E06900001", "dwelling_period"] == "2025-10"
    assert table.at["W06900001", "dwelling_period"] == "2026"
    # Without the year's counts the share is missing, not read from another year.
    stale = uk_council_tax_collection_check(
        household, published, fiscal_year=2026, dwellings=earlier
    )
    assert stale.authorities["second_or_empty_share"].isna().all()
    assert {
        code for e in stale.summary["compared"] for code in e["without_dwelling_counts"]
    } == {"E06900001", "W06900001"}


def test_dwelling_counts_follow_the_code_changes() -> None:
    household = _household([_row("E08000016")])
    published = _published([("E08000016", ENGLAND_NET, 100.0)])
    moved = _dwellings([("E08000038", 100.0, 5.0, 5.0)])
    check = _check(household, published, dwellings=moved)
    table = check.authorities.set_index("authority_code")
    assert table.at["E08000016", "second_or_empty_share"] == pytest.approx(0.1)
    assert {
        "from": "E08000038",
        "to": "E08000016",
        "side": "dwellings",
    } in check.summary["recodes"]
    both = pd.concat([moved, _dwellings([("E08000016", 100.0, 5.0, 5.0)])])
    with pytest.raises(ValueError, match="both codes"):
        _check(household, published, dwellings=both)
    with pytest.raises(ValueError, match="exceed the chargeable dwellings"):
        _check(
            household, published, dwellings=_dwellings([("E08000016", 10.0, 8.0, 5.0)])
        )


def test_the_dwelling_counts_table_refuses_what_it_cannot_read() -> None:
    good = _dwellings([("E06900001", 100.0, 5.0, 5.0)])
    assert dwelling_counts_table(good)["value"].tolist() == [100.0, 5.0, 5.0]
    first = good.iloc[[0]]
    refused = {
        "nonblank period": first.assign(period=" "),
        "nonblank source": first.assign(source=""),
        "not Great Britain billing": first.assign(authority_code="E92000001"),
        "no registered role": first.assign(measure="synthetic.unregistered"),
        "another nation": first.assign(authority_code="W06900001"),
        "finite and nonnegative": first.assign(value=-1.0),
        "repeat": pd.concat([first, first]),
        "carry no": first.drop(columns=["period"]),
    }
    for match, table in refused.items():
        with pytest.raises(ValueError, match=match):
            dwelling_counts_table(table)


def _dwelling_fact(
    code: str,
    concept: str,
    value: float,
    period: str,
    *,
    level: str = "local_authority",
    dimensions: dict | None = None,
    unit: str = "count",
) -> dict:
    fact = _consumer_fact(code, concept, value, level=level, unit=unit)
    kind = "fiscal_year" if period.isdecimal() else "month"
    fact["period"] = {
        "type": kind,
        "value": int(period) if kind == "fiscal_year" else period,
    }
    fact["dimensions"] = dimensions or {}
    fact["entity"] = {"name": "dwelling", "role": "chargeable_dwelling"}
    return fact


def _synthetic_dwelling_facts() -> list[dict]:
    """Every nation's three counts, a band row, a country row and another year."""

    facts = []
    for code, counts in (
        ("E06900001", (100.0, 4.0, 6.0)),
        ("W06900001", (50.0, 5.0, 0.0)),
        ("S12900001", (80.0, 2.0, 2.0)),
    ):
        nation = _NATION_OF_LETTER[code[0]]
        period = UK_COUNCIL_TAX_DWELLING_PERIODS[nation].label(_YEAR)
        for role, value in zip(
            (CHARGEABLE, SECOND_HOMES, EMPTY_HOMES), counts, strict=True
        ):
            facts.append(
                _dwelling_fact(code, _DWELLING_CONCEPT[(nation, role)], value, period)
            )
    england = _DWELLING_CONCEPT[(ENGLAND, CHARGEABLE)]
    facts += [
        _dwelling_fact(
            "E06900001", england, 60.0, "2023-10", dimensions={"council_tax_band": "A"}
        ),
        _dwelling_fact("E92000001", england, 100.0, "2023-10", level="country"),
        _dwelling_fact("E06900001", england, 90.0, "2022-10"),
        _consumer_fact("E06900001", ENGLAND_NET, 1.0),
    ]
    return facts


def _dwellings_loaded(table: pd.DataFrame) -> list[tuple[str, str, float, str]]:
    return [
        (row.authority_code, row.measure, row.value, row.period)
        for row in table.itertuples()
    ]


def test_the_dwelling_loader_reads_each_form(tmp_path: Path) -> None:
    facts = _synthetic_dwelling_facts()
    lines = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    lines.write_text("".join(json.dumps(fact) + "\n" for fact in facts))
    from_lines = load_council_tax_dwelling_counts(lines)
    # The band row and the country row are parts and sums of the totals kept.
    assert len(from_lines) == 10
    assert ("E06900001", _DWELLING_CONCEPT[(ENGLAND, CHARGEABLE)], 90.0, "2022-10") in (
        _dwellings_loaded(from_lines)
    )
    rows = [vendor_row(fact) for fact in facts]
    vendored = tmp_path / "synthetic_illustrative_vendored.json"
    vendored.write_text(json.dumps(_vendored_payload(rows)))
    assert _dwellings_loaded(load_council_tax_dwelling_counts(vendored)) == (
        _dwellings_loaded(from_lines)
    )
    assert _dwellings_loaded(dwelling_counts_from_rows(rows)) == _dwellings_loaded(
        from_lines
    )
    csv = tmp_path / "synthetic_illustrative_dwellings.csv"
    from_lines.loc[:, list(DWELLING_COUNTS_COLUMNS)].to_csv(csv, index=False)
    assert _dwellings_loaded(load_council_tax_dwelling_counts(csv)) == (
        _dwellings_loaded(from_lines)
    )
    # The loaded counts feed the check.
    household = _household([_row("E06900001"), _row("W06900001"), _row("S12900001")])
    check = _check(household, _published([]), dwellings=from_lines)
    assert check.summary["compared"] == []
    shares = _check(
        household,
        _published([("E06900001", ENGLAND_NET, 100.0)]),
        dwellings=from_lines,
    ).authorities.set_index("authority_code")["second_or_empty_share"]
    assert shares.to_dict() == pytest.approx({"E06900001": 0.1})


def test_the_dwelling_loader_refuses_rows_it_cannot_read(tmp_path: Path) -> None:
    england = _DWELLING_CONCEPT[(ENGLAND, CHARGEABLE)]
    path = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    cases = {
        "not a count of dwellings": _dwelling_fact(
            "E06900001", england, 1.0, "2023-10", unit="gbp"
        ),
        "stamped by 'fiscal_year', not by 'month'": _dwelling_fact(
            "E06900001", england, 1.0, "2023"
        ),
        "no local-authority count": _consumer_fact("E06900001", ENGLAND_NET, 1.0),
    }
    for match, fact in cases.items():
        path.write_text(json.dumps(fact) + "\n")
        with pytest.raises(ValueError, match=match):
            load_council_tax_dwelling_counts(path)


@settings(max_examples=25, deadline=None)
@given(world=synthetic_worlds(lineage=True), counted=st.booleans())
def test_the_summary_stays_in_the_run_directory(world, counted: bool) -> None:
    # The floor count is one part of the summary's check; workstream 10's
    # joint check of every published table is the other, so it stays local.
    household, published = world
    summary = _check(household, published, count_source_households=counted).summary
    assert summary["summary_scope"] == SUMMARY_SCOPE == "run directory only"
    assert summary["summary_release_check"] == SUMMARY_RELEASE_CHECK
    assert "workstream 10" in SUMMARY_RELEASE_CHECK
    details = council_tax_collection_gate(summary).details
    assert details["summary_scope"] == SUMMARY_SCOPE
    assert details["summary_release_check"] == SUMMARY_RELEASE_CHECK
