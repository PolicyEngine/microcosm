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
    COUNCIL_TAX_AFTER_REDUCTION_COLUMN,
    ENGLAND,
    FLAGGED,
    MODELLED_ONLY,
    NO_PUBLISHED_ROWS_FOR_YEAR,
    PUBLISHED_ONLY,
    PUBLISHED_TOTALS_COLUMNS,
    PUBLISHED_ZERO,
    REDUCTION,
    REVIEW,
    SCOTLAND,
    UK_COUNCIL_TAX_BASES,
    UK_COUNCIL_TAX_NATIONS,
    UK_COUNCIL_TAX_PUBLISHED_MEASURES,
    WALES,
    WITHIN,
    CollectionCheckThresholds,
    PublishedCouncilTaxMeasure,
    collection_status,
    council_tax_collection_gate,
    fold_gap,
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
    check = uk_council_tax_collection_check(
        household, _published([("E06900001", ENGLAND_NET, 2000.0)])
    )
    assert check.summary["thresholds"]["provisional"] is True
    fixed = uk_council_tax_collection_check(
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
    base = uk_council_tax_collection_check(household, published)
    scaled = uk_council_tax_collection_check(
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
    base = uk_council_tax_collection_check(household, published).authorities
    scaled = uk_council_tax_collection_check(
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
    check = uk_council_tax_collection_check(household, published)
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
    low = uk_council_tax_collection_check(
        household,
        published,
        thresholds=CollectionCheckThresholds(low_review, low_flag),
    ).authorities
    high = uk_council_tax_collection_check(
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
    check = uk_council_tax_collection_check(household, published)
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
    check = uk_council_tax_collection_check(household, published)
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
        uk_council_tax_collection_check(
            _household([row, {**row, "local_authority_code": None}]), published
        )
    with pytest.raises(ValueError, match="exceeds"):
        uk_council_tax_collection_check(
            _household([row]).assign(council_tax_after_reduction=150.0), published
        )
    with pytest.raises(ValueError, match="finite and nonnegative"):
        uk_council_tax_collection_check(
            _household([{**row, "household_weight": -1.0}]), published
        )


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
    check = uk_council_tax_collection_check(
        household, _published([("E06900001", ENGLAND_NET, 100.0)])
    )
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
    check = uk_council_tax_collection_check(household, published)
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
    merged = uk_council_tax_collection_check(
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
        uk_council_tax_collection_check(
            household,
            _published(
                [("E06900001", ENGLAND_NET, 120.0), ("E06900002", ENGLAND_NET, 80.0)]
            ),
            code_changes=changes,
        )
    with pytest.raises(ValueError, match="chains"):
        uk_council_tax_collection_check(
            household,
            _published([]),
            code_changes={"E06900003": "E06900002", "E06900002": "E06900001"},
        )


def test_a_measure_published_for_two_years_needs_a_year_choice() -> None:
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
    published = pd.concat(
        [
            _published([("E06900001", ENGLAND_NET, 100.0)], year=2024),
            _published([("E06900001", ENGLAND_NET, 300.0)], year=2025),
        ]
    )
    with pytest.raises(ValueError, match="several years"):
        uk_council_tax_collection_check(household, published)
    by_year = uk_council_tax_collection_check(household, published, years=2024)
    assert by_year.authorities["status"].tolist() == [WITHIN]
    by_nation = uk_council_tax_collection_check(
        household, published, years={ENGLAND: 2025}
    )
    assert by_nation.authorities["status"].tolist() == [FLAGGED]
    assert by_nation.summary["compared"][0]["year"] == 2025
    absent = uk_council_tax_collection_check(household, published, years=2023)
    assert absent.authorities.empty
    assert any(
        item.get("reason") == NO_PUBLISHED_ROWS_FOR_YEAR
        for item in absent.summary["not_compared"]
    )
    # An empty comparison still has the nation table's columns.
    assert list(absent.nations.columns) == list(by_year.nations.columns)
    assert absent.nations.empty
    for bad in (2024.9, 2024.0, True, "2024"):
        with pytest.raises(ValueError, match="opening year as an integer"):
            uk_council_tax_collection_check(household, published, years=bad)
    with pytest.raises(ValueError, match="opening year as an integer"):
        uk_council_tax_collection_check(household, published, years={ENGLAND: 2024.5})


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
    check = uk_council_tax_collection_check(
        household, _published([("E06900001", ENGLAND_NET, 0.0)])
    )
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
    check = uk_council_tax_collection_check(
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
    assert check.summary["summary_scope"] == "report"
    assert check.summary["compared"][0]["below_floor"] == ["E06900001"]
    unlabelled = uk_council_tax_collection_check(
        household.drop(columns=["source_household_id"]),
        _published([("E06900001", ENGLAND_NET, 200.0)]),
    )
    assert unlabelled.authorities["source_households"].isna().all()
    assert unlabelled.summary["compared"][0]["below_floor"] is None
    # Without the count, the summary says no disclosure check ran and stays
    # in the run directory.
    assert unlabelled.summary["disclosure_checked"] is False
    assert unlabelled.summary["summary_scope"] == "run directory only"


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
    check = uk_council_tax_collection_check(household, published)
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
    entry = uk_council_tax_collection_check(household, published).summary["compared"][0]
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
    entry = uk_council_tax_collection_check(wider, published).summary["compared"][0]
    assert entry["below_floor"] == []
    assert entry[MODELLED_ONLY] == ["E06900009"]
    assert entry["modelled_total"] == pytest.approx(4500.0 + 3 * 777.0)


def test_a_thin_matched_group_withholds_the_matched_ratio() -> None:
    household = _household(
        [_row("E06900001", source_household_id=1)]
        + [_row("E06900002", source_household_id=source) for source in (2, 3, 4)],
        lineage=True,
    )
    entry = uk_council_tax_collection_check(
        household, _published([("E06900001", ENGLAND_NET, 100.0)])
    ).summary["compared"][0]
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
    check = uk_council_tax_collection_check(
        household, _published([(matched, ENGLAND_NET, 300.0)])
    )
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
        uk_council_tax_collection_check(
            household, _published([("E06900001", ENGLAND_NET, 100.0)])
        )


def test_below_floor_recode_and_flag_stay_in_the_local_table() -> None:
    old, new = "E06900002", "E06900001"
    check = uk_council_tax_collection_check(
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
    check = uk_council_tax_collection_check(household, published)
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
    summary = uk_council_tax_collection_check(household, agreeing).summary
    assert _england_gate(summary).passed
    one_off = agreeing.assign(value=[100.0, 100.0, 500.0])
    summary = uk_council_tax_collection_check(household, one_off).summary
    result = _england_gate(summary)
    assert not result.passed
    assert "E06900003" in result.failures[0]
    assert _england_gate(summary, maximum_flagged_share=0.5).passed
    two = agreeing.iloc[:2]
    summary = uk_council_tax_collection_check(household, two).summary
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
    summary = uk_council_tax_collection_check(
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
    summary = uk_council_tax_collection_check(household, published, years=2025).summary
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
    empty = uk_council_tax_collection_check(household, _published([])).summary
    assert not council_tax_collection_gate(empty).passed


def test_the_gate_fails_when_a_registered_measure_has_no_rows() -> None:
    household = _three_sourced(("E06900001",))
    summary = uk_council_tax_collection_check(
        household, _published([("E06900001", ENGLAND_NET, 100.0)])
    ).summary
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
    summary = uk_council_tax_collection_check(
        household, _published([("E06900002", ENGLAND_NET, 100.0)])
    ).summary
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
        uk_council_tax_collection_check(
            _household([_row("E92000001")]),
            _published([("E06900001", ENGLAND_NET, 100.0)]),
        )
    with pytest.raises(ValueError, match="not between billing authorities"):
        uk_council_tax_collection_check(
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
    check = uk_council_tax_collection_check(
        household, load_published_council_tax_totals(path)
    )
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
