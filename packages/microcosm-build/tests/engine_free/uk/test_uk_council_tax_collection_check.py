"""The council tax collection check (microcosm#1521, workstream 3).

Every authority, bill and published total here is synthetic: the codes use
the unassigned ``99`` blocks (E99000001 and so on) except where a test needs
the real Barnsley and Sheffield codes of the default code changes, and no
figure is a published or modelled one.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.uk_runtime.council_tax_collection_check import (
    AFTER_REDUCTION,
    BEFORE_REDUCTION,
    COUNCIL_TAX_AFTER_REDUCTION_COLUMN,
    ENGLAND,
    FLAGGED,
    MODELLED_ONLY,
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
    published_totals_table,
    uk_council_tax_collection_check,
    with_council_tax_after_reduction,
)
from microcosm.build.uk_runtime.ledger_fact_vendoring import VENDORED_RESOURCE_KIND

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


def _synthetic_code(letter: str, index: int) -> str:
    return f"{letter}99{index:06d}"


def _household(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(
        rows,
        columns=[
            "local_authority_code",
            "council_tax",
            "council_tax_rebate",
            "household_weight",
        ],
    )
    return with_council_tax_after_reduction(frame)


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
def synthetic_worlds(draw):
    """Synthetic authorities, households and published totals (illustrative).

    Weights are multiples of 1/8 and bills of 1/100; authorities with
    households and authorities with published totals are drawn separately,
    so either side can miss an authority.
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
    return _household(households), _published(totals)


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
                "local_authority_code": "E99000001",
                "council_tax": 2000.0,
                "council_tax_rebate": 0.0,
                "household_weight": 1.0,
            }
        ]
    )
    check = uk_council_tax_collection_check(
        household, _published([("E99000001", ENGLAND_NET, 2000.0)])
    )
    assert check.summary["thresholds"]["provisional"] is True
    fixed = uk_council_tax_collection_check(
        household,
        _published([("E99000001", ENGLAND_NET, 2000.0)]),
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
        assert math.isclose(
            row.modelled_total,
            math.fsum(authorities["modelled_total"]),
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
            for code in ("E99000001", "W99000001", "S99000001")
        ]
    )
    published = _published(
        [
            ("E99000001", ENGLAND_NET, 180.0),
            ("W99000001", WALES_NET, 180.0),
            ("S99000001", SCOTLAND_NET, 180.0),
            ("S99000001", SCOTLAND_REDUCTION, 120.0),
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
    for code in ("E99000001", "W99000001", "S99000001"):
        assert table.at[(code, AFTER_REDUCTION), "modelled_total"] == 180.0
        assert table.at[(code, AFTER_REDUCTION), "status"] == WITHIN
    assert table.at[("S99000001", REDUCTION), "modelled_total"] == 120.0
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
        published_totals_table(_published([("E99000001", SCOTLAND_NET, 1.0)]))
    with pytest.raises(ValueError, match="no registered basis"):
        published_totals_table(
            _published(
                [("E99000001", "mhclg.council_tax.amount_collected_in_year", 1.0)]
            )
        )
    with pytest.raises(ValueError, match="not Great Britain GSS"):
        published_totals_table(_published([("N99000001", ENGLAND_NET, 1.0)]))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        published_totals_table(_published([("E99000001", ENGLAND_NET, -1.0)]))
    with pytest.raises(ValueError, match="repeat"):
        published_totals_table(
            _published(
                [("E99000001", ENGLAND_NET, 1.0), ("E99000001", ENGLAND_NET, 2.0)]
            )
        )


def test_household_rows_need_an_authority_and_consistent_bills() -> None:
    published = _published([("E99000001", ENGLAND_NET, 1.0)])
    row = {
        "local_authority_code": "E99000001",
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
            for code in ("E99000001", "N99000001")
        ]
    )
    check = uk_council_tax_collection_check(
        household, _published([("E99000001", ENGLAND_NET, 100.0)])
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
    changes = {"E99000002": "E99000001", "E99000003": "E99000001"}
    household = _household(
        [
            {
                "local_authority_code": "E99000001",
                "council_tax": 100.0,
                "council_tax_rebate": 0.0,
                "household_weight": 2.0,
            }
        ]
    )
    merged = uk_council_tax_collection_check(
        household,
        _published(
            [("E99000002", ENGLAND_NET, 120.0), ("E99000003", ENGLAND_NET, 80.0)]
        ),
        code_changes=changes,
    )
    row = merged.authorities.set_index("authority_code").loc["E99000001"]
    assert row["published_total"] == 200.0
    assert row["recoded_from"] == "E99000002,E99000003"
    with pytest.raises(ValueError, match="both codes"):
        uk_council_tax_collection_check(
            household,
            _published(
                [("E99000001", ENGLAND_NET, 120.0), ("E99000002", ENGLAND_NET, 80.0)]
            ),
            code_changes=changes,
        )
    with pytest.raises(ValueError, match="chains"):
        uk_council_tax_collection_check(
            household,
            _published([]),
            code_changes={"E99000003": "E99000002", "E99000002": "E99000001"},
        )


def test_a_measure_published_for_two_years_needs_a_year_choice() -> None:
    household = _household(
        [
            {
                "local_authority_code": "E99000001",
                "council_tax": 100.0,
                "council_tax_rebate": 0.0,
                "household_weight": 1.0,
            }
        ]
    )
    published = pd.concat(
        [
            _published([("E99000001", ENGLAND_NET, 100.0)], year=2024),
            _published([("E99000001", ENGLAND_NET, 300.0)], year=2025),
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
        item.get("reason") == "no published rows for the year compared"
        for item in absent.summary["not_compared"]
    )


def test_a_zero_published_total_is_listed_not_divided() -> None:
    household = _household(
        [
            {
                "local_authority_code": "E99000001",
                "council_tax": 100.0,
                "council_tax_rebate": 0.0,
                "household_weight": 1.0,
            }
        ]
    )
    check = uk_council_tax_collection_check(
        household, _published([("E99000001", ENGLAND_NET, 0.0)])
    )
    assert check.authorities["status"].tolist() == [PUBLISHED_ZERO]
    assert check.summary["compared"][0][PUBLISHED_ZERO] == ["E99000001"]


# -- disclosure ---------------------------------------------------------------


def test_thin_authorities_are_marked_below_the_floor() -> None:
    # Two source households carry the first authority, three the second.
    sources = [("E99000001", 1), ("E99000001", 2)] + [
        ("E99000002", source) for source in (3, 4, 5)
    ]
    rows = [
        {
            "household_id": index + 1,
            "source_household_id": source,
            "local_authority_code": code,
            "council_tax": 100.0,
            "council_tax_rebate": 0.0,
            "household_weight": 1.0,
        }
        for index, (code, source) in enumerate(sources)
    ]
    household = with_council_tax_after_reduction(pd.DataFrame(rows))
    check = uk_council_tax_collection_check(
        household,
        _published(
            [("E99000001", ENGLAND_NET, 200.0), ("E99000002", ENGLAND_NET, 300.0)]
        ),
    )
    table = check.authorities.set_index("authority_code")
    assert table.at["E99000001", "source_households"] == 2
    assert bool(table.at["E99000001", "support_below_floor"]) is True
    assert table.at["E99000002", "source_households"] == 3
    assert bool(table.at["E99000002", "support_below_floor"]) is False
    assert check.summary["compared"][0]["below_floor"] == ["E99000001"]
    unlabelled = uk_council_tax_collection_check(
        household.drop(columns=["source_household_id"]),
        _published([("E99000001", ENGLAND_NET, 200.0)]),
    )
    assert unlabelled.authorities["source_households"].isna().all()
    assert unlabelled.summary["compared"][0]["below_floor"] is None


# -- the gate -----------------------------------------------------------------


def test_the_gate_reads_flag_share_and_unmatched_authorities() -> None:
    household = _household(
        [
            {
                "local_authority_code": code,
                "council_tax": 100.0,
                "council_tax_rebate": 0.0,
                "household_weight": 1.0,
            }
            for code in ("E99000001", "E99000002", "E99000003")
        ]
    )
    agreeing = _published(
        [(code, ENGLAND_NET, 100.0) for code in ("E99000001", "E99000002", "E99000003")]
    )
    summary = uk_council_tax_collection_check(household, agreeing).summary
    assert council_tax_collection_gate(summary).passed
    one_off = agreeing.assign(value=[100.0, 100.0, 500.0])
    summary = uk_council_tax_collection_check(household, one_off).summary
    result = council_tax_collection_gate(summary)
    assert not result.passed
    assert "E99000003" in result.failures[0]
    assert council_tax_collection_gate(summary, maximum_flagged_share=0.5).passed
    partial = agreeing.iloc[:2]
    summary = uk_council_tax_collection_check(household, partial).summary
    assert not council_tax_collection_gate(summary).passed
    assert council_tax_collection_gate(summary, allow_unmatched=True).passed
    details = council_tax_collection_gate(summary).details
    json.dumps(details)
    assert details["thresholds"]["provisional"] is True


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
        _consumer_fact("E99000001", ENGLAND_NET, 1_500_000.0),
        _consumer_fact("E92000001", ENGLAND_NET, 1_500_000.0, level="country"),
        _consumer_fact("W99000001", WALES_NET, 700_000.0),
        _consumer_fact("S99000001", SCOTLAND_NET, 900_000.0),
        _consumer_fact("S99000001", SCOTLAND_REDUCTION, 60_000.0),
        _consumer_fact("E99000001", "mhclg.council_tax.amount_collected_in_year", 1.0),
    ]


def _expected_loaded() -> list[tuple[str, str, float, int]]:
    return [
        ("E99000001", ENGLAND_NET, 1_500_000.0, _YEAR),
        ("S99000001", SCOTLAND_NET, 900_000.0, _YEAR),
        ("S99000001", SCOTLAND_REDUCTION, 60_000.0, _YEAR),
        ("W99000001", WALES_NET, 700_000.0, _YEAR),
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


def test_the_loader_reads_a_vendored_resource(tmp_path: Path) -> None:
    from microcosm.build.uk_runtime.ledger_fact_vendoring import vendor_row

    rows = [vendor_row(fact) for fact in _synthetic_facts()]
    path = tmp_path / "synthetic_illustrative_vendored.json"
    path.write_text(
        json.dumps(
            {
                "kind": VENDORED_RESOURCE_KIND,
                "illustrative": True,
                "row_count": len(rows),
                "rows": rows,
            }
        )
    )
    assert _loaded(load_published_council_tax_totals(path)) == _expected_loaded()
    path.write_text(json.dumps({"kind": "something_else", "rows": []}))
    with pytest.raises(ValueError, match="not a vendored"):
        load_published_council_tax_totals(path)


def test_the_loader_reads_the_table_itself_and_checks_a_digest(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_totals.csv"
    _published([("E99000001", ENGLAND_NET, 1_500_000.0)]).to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    table = load_published_council_tax_totals(path, expected_sha256=digest)
    assert _loaded(table) == [("E99000001", ENGLAND_NET, 1_500_000.0, _YEAR)]
    with pytest.raises(ValueError, match="sha256"):
        load_published_council_tax_totals(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match=r"\.json, \.jsonl or \.csv"):
        load_published_council_tax_totals(tmp_path / "totals.parquet")


def test_the_loader_refuses_a_total_not_in_gbp(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    path.write_text(
        json.dumps(_consumer_fact("E99000001", ENGLAND_NET, 1.0, unit="count")) + "\n"
    )
    with pytest.raises(ValueError, match="not a sum in GBP"):
        load_published_council_tax_totals(path)


def test_loaded_totals_feed_the_check(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    path.write_text("".join(json.dumps(fact) + "\n" for fact in _synthetic_facts()))
    household = _household(
        [
            {
                "local_authority_code": "E99000001",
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
    assert _codes(check, WALES, AFTER_REDUCTION, PUBLISHED_ONLY) == {"W99000001"}
    assert _codes(check, SCOTLAND, REDUCTION, PUBLISHED_ONLY) == {"S99000001"}


def test_with_council_tax_after_reduction_floors_at_zero() -> None:
    frame = pd.DataFrame(
        {"council_tax": [100.0, 50.0], "council_tax_rebate": [30.0, 80.0]}
    )
    out = with_council_tax_after_reduction(frame)
    assert out[COUNCIL_TAX_AFTER_REDUCTION_COLUMN].tolist() == [70.0, 0.0]
    assert COUNCIL_TAX_AFTER_REDUCTION_COLUMN not in frame
