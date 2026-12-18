"""The national land level comparison and the ledger checks (microcosm#1521, D5).

Every input here is synthetic and illustrative: small round numbers on an
illustrative index, so no test prints or asserts a real UK total. One test
reads the committed stock cell resources for their stock date and price
year only.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.uk_runtime import land_level_comparison as llc
from microcosm.build.uk_runtime.household_land_overlay import DEFAULT_LAND_CAP_SHARE
from microcosm.build.uk_runtime.stock_cells import (
    StockCellStructure,
    StockCellValues,
    load_uk_stock_cells_structure,
    load_uk_stock_cells_value,
    resource_digest,
)

ILLUSTRATIVE = True
EW = llc.ENGLAND_AND_WALES
UK = llc.UNITED_KINGDOM
EDITION = "illustrative balance sheet"
STOCK_EDITION = "illustrative stock table"
SPLIT = llc.UkSplit(0.9, "illustrative dwelling share")
INDEX = llc.PriceIndex(
    name="illustrative price index",
    edition="illustrative",
    geography=UK,
    levels={"2021-12": 80.0, "2024": 100.0, "2024-12": 104.0, "2025": 110.0},
)
TARGET = llc.ComparisonBasis(stock_date="2024-12-31", price_year="2024")
LUD_S1 = "ons.land_under_dwellings.S.1"
LUD_S14 = "ons.land_under_dwellings.S.14"
DWELLINGS_S1 = "ons.dwellings.S.1"
DWELLINGS_S14 = "ons.dwellings.S.14"
E44N = "ons.household_land"
ONS_INPUTS = (LUD_S1, LUD_S14, DWELLINGS_S1, DWELLINGS_S14, E44N)


def _uk(price_year: str = "2024", **changes) -> llc.Basis:
    basis = llc.Basis(UK, "2024-12-31", price_year, EDITION, SPLIT)
    return dataclasses.replace(basis, **changes)


def _ew(price_year: str = "2024", **changes) -> llc.Basis:
    basis = llc.Basis(EW, "2024-12-31", price_year, STOCK_EDITION, llc.UkSplit.native())
    return dataclasses.replace(basis, **changes)


def _tenure_cells(land, value) -> llc.StockCells:
    """One illustrative cell per tenure, holding one home with its tenure's
    land share."""

    return llc.StockCells(
        names=tuple(f"illustrative:{tenure}" for tenure in llc.TENURES),
        land_share=tuple(
            float(a) / float(v) if v else 0.0 for a, v in zip(land, value, strict=True)
        ),
        value_per_home=tuple(float(v) for v in value),
        homes={
            tenure: tuple(1.0 if other == tenure else 0.0 for other in llc.TENURES)
            for tenure in llc.TENURES
        },
    )


_TENURE_CELLS = object()


def _stock(
    land=(600.0, 200.0, 100.0),
    value=(800.0, 300.0, 200.0),
    basis=None,
    cells=_TENURE_CELLS,
):
    return llc.StockTableLand(
        variant="illustrative",
        land=dict(zip(llc.TENURES, land, strict=True)),
        value=dict(zip(llc.TENURES, value, strict=True)),
        basis=basis or _ew(),
        cells=_tenure_cells(land, value) if cells is _TENURE_CELLS else cells,
    )


def _floor(gbp: float = 500.0, **basis_changes) -> llc.LowerReference:
    """An illustrative lower reference for the household sector's land."""

    return llc.LowerReference(
        llc.Figure("illustrative.lower_reference", gbp, _uk(**basis_changes)),
        "illustrative: E44N less households' land other than under dwellings",
    )


def _accounts(
    lud=1000.0, lud_hh=700.0, dw=400.0, dw_hh=250.0, e44n=900.0, bases=None
) -> llc.SectorAccounts:
    bases = bases or {}

    def figure(name: str, gbp: float, series: str) -> llc.Figure:
        return llc.Figure(name, gbp, bases.get(name, _uk()), series)

    return llc.SectorAccounts(
        edition=EDITION,
        reference_date="2024-12-31",
        land_under_dwellings={
            "S.1": figure(LUD_S1, lud, "illustrative.lud.s1"),
            "S.14": figure(LUD_S14, lud_hh, "illustrative.lud.s14"),
        },
        dwellings={
            "S.1": figure(DWELLINGS_S1, dw, "illustrative.an111.s1"),
            "S.14": figure(DWELLINGS_S14, dw_hh, "illustrative.an111.s14"),
        },
        household_land=figure(E44N, e44n, "illustrative.e44n"),
    )


def _coverage(share: float = 0.5, covers=("household_let_homes",)):
    return llc.LandlordCoverage(share, "illustrative landlord share", frozenset(covers))


def _compare(stock=None, accounts=None, target=TARGET, *, index=INDEX, **kwargs):
    kwargs.setdefault("tolerance", 0.5)
    return llc.compare_land_levels(
        stock or _stock(), accounts or _accounts(), index, target, **kwargs
    )


# ----------------------------------------------------------------------------
# The routes on one basis


def test_routes_on_aligned_inputs_match_the_hand_sums() -> None:
    out = _compare(landlord_coverage=_coverage(0.5))
    routes = out.routes
    ons_land, ons_dwellings = 1000 * 0.9, 400 * 0.9
    ratio = ons_land / (ons_land + ons_dwellings)
    assert routes["stock_value"] == pytest.approx(1300)
    assert routes["route_a_land"] == pytest.approx(900)
    assert routes["route_a_implied_buildings"] == pytest.approx(400)
    assert routes["ons_land_under_dwellings"] == pytest.approx(ons_land)
    assert routes["ons_dwellings"] == pytest.approx(ons_dwellings)
    assert routes["ons_land_ratio"] == pytest.approx(ratio)
    assert routes["route_b_land"] == pytest.approx(1300 * ratio)
    # Route (b) rescales the residual by one stated factor, so the tenure
    # pattern stays the stock table's.
    rescale = 1300 * ratio / 900
    assert routes["route_b_rescale"] == pytest.approx(rescale)
    for tenure in llc.TENURES:
        assert out.by_tenure["route_b_land"][tenure] == pytest.approx(
            out.by_tenure["route_a_land"][tenure] * rescale
        )
    assert out.ratios["route_a_over_ons"] == pytest.approx(900 / ons_land)
    assert out.ratios["route_b_over_ons"] == pytest.approx(1300 * ratio / ons_land)
    household = out.household
    assert household["land_route_a"] == pytest.approx(600 + 0.5 * 200)
    assert household["value"] == pytest.approx(800 + 0.5 * 300)
    assert household["ons_household_land_e44n"] == pytest.approx(900 * 0.9)
    assert household["ons_dwellings_plus_e44n"] == pytest.approx((250 + 900) * 0.9)
    assert out.ratios["household_route_a_over_ons_household_land"] == pytest.approx(
        700 / (700 * 0.9)
    )
    assert out.flag_codes() == frozenset()
    assert out.adjustments == ()
    json.dumps(out.to_dict(), allow_nan=False)


def test_the_index_moves_each_input_and_the_record_says_by_how_much() -> None:
    accounts = _accounts(bases={name: _uk("2024-12") for name in ONS_INPUTS})
    out = _compare(accounts=accounts)
    carry = 100.0 / 104.0
    assert out.routes["ons_land_under_dwellings"] == pytest.approx(1000 * 0.9 * carry)
    record = {r.name: r for r in out.inputs}[LUD_S1]
    assert record.price_carry == pytest.approx(carry)
    assert record.split == 0.9 and record.split_basis == SPLIT.basis
    assert record.factor == pytest.approx(0.9 * carry)
    assert record.adjusted_fields == ()


# ----------------------------------------------------------------------------
# Moving every input to another date with the same index changes nothing

_KEYS = tuple(INDEX.levels)
_gbp = st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False)
# Shares of 0 or of at least 1e-6: a subnormal share would lose its digits
# to rounding, which no basis rule is about.
_fraction = st.just(0.0) | st.floats(min_value=1e-6, max_value=1.0)


@st.composite
def _land_inputs(draw):
    values = [draw(_gbp) for _ in llc.TENURES]
    land = [v * draw(_fraction) for v in values]
    stock = _stock(land=land, value=values)
    accounts = _accounts(*(draw(_gbp) for _ in range(5)))
    levels = {key: draw(st.floats(10.0, 1000.0)) for key in _KEYS}
    index = dataclasses.replace(INDEX, levels=levels)
    coverage = draw(st.none() | _fraction.map(_coverage))
    return stock, accounts, index, coverage


def _restated_stock(stock, index, price_year):
    carry = index.carry(stock.basis.price_year, price_year)
    cells = stock.cells and dataclasses.replace(
        stock.cells, value_per_home=tuple(v * carry for v in stock.cells.value_per_home)
    )
    return dataclasses.replace(
        stock,
        land={t: v * carry for t, v in stock.land.items()},
        value={t: v * carry for t, v in stock.value.items()},
        basis=dataclasses.replace(stock.basis, price_year=price_year),
        cells=cells,
    )


def _restated_accounts(accounts, index, years):
    def move(figure):
        return llc.restate_prices(figure, index, years[figure.name])

    return dataclasses.replace(
        accounts,
        land_under_dwellings={
            code: move(f) for code, f in accounts.land_under_dwellings.items()
        },
        dwellings={code: move(f) for code, f in accounts.dwellings.items()},
        household_land=move(accounts.household_land),
    )


def _numbers(out) -> dict[str, float]:
    flat = {f"routes.{k}": v for k, v in out.routes.items() if v is not None}
    for group, row in out.by_tenure.items():
        flat.update({f"{group}.{k}": v for k, v in row.items()})
    flat.update({f"household.{k}": v for k, v in out.household.items() if v})
    flat.update({f"ratios.{k}": v for k, v in out.ratios.items()})
    return flat


@settings(max_examples=150, deadline=None)
@given(_land_inputs(), st.data())
def test_moving_every_input_to_another_price_year_leaves_the_comparison_unchanged(
    inputs, data
) -> None:
    stock, accounts, index, coverage = inputs
    tolerance = 0.2
    base = llc.compare_land_levels(
        stock, accounts, index, TARGET, tolerance=tolerance, landlord_coverage=coverage
    )
    years = {
        name: data.draw(st.sampled_from(_KEYS), label=name)
        for name in (llc.STOCK_TABLE, *ONS_INPUTS)
    }
    moved = llc.compare_land_levels(
        _restated_stock(stock, index, years[llc.STOCK_TABLE]),
        _restated_accounts(accounts, index, years),
        index,
        TARGET,
        tolerance=tolerance,
        landlord_coverage=coverage,
    )
    before, after = _numbers(base), _numbers(moved)
    assert before.keys() == after.keys()
    for key, value in before.items():
        assert after[key] == pytest.approx(value, rel=1e-9, abs=1e-9), key
    assert [(f.code, f.subject) for f in moved.flags] == [
        (f.code, f.subject) for f in base.flags
    ]


@settings(max_examples=100, deadline=None)
@given(_land_inputs(), st.sampled_from(_KEYS))
def test_a_new_price_year_scales_every_pound_and_no_ratio(inputs, price_year) -> None:
    stock, accounts, index, coverage = inputs

    def compare(target):
        return _compare(
            stock,
            accounts,
            target,
            index=index,
            tolerance=0.2,
            landlord_coverage=coverage,
            ledger_blocks=[_corporate()],
            ledger_comparator=llc.Figure("illustrative total", 1500, _uk("2021-12")),
            household_lower_reference=_floor(),
        )

    base = compare(TARGET)
    moved = compare(dataclasses.replace(TARGET, price_year=price_year))
    land = accounts.land_under_dwellings["S.1"].gbp
    dwellings = accounts.dwellings["S.1"].gbp
    expected_b = sum(stock.value.values()) * land / (land + dwellings)
    assert base.routes["route_b_land"] == pytest.approx(expected_b)
    share = 0.0 if coverage is None else coverage.share
    owner, rented = llc.TENURES[:2]
    household_a = stock.land[owner] + share * stock.land[rented]
    assert base.ledger["total_route_a"] == pytest.approx(household_a + 300 * 0.9)
    if sum(stock.land.values()):
        household_b = household_a * expected_b / sum(stock.land.values())
        assert base.household["land_route_b"] == pytest.approx(household_b)

    carry = index.carry(TARGET.price_year, price_year)
    for key in ("stock_value", "route_a_land", "route_b_land", "ons_dwellings"):
        assert moved.routes[key] == pytest.approx(base.routes[key] * carry, rel=1e-9)
    for key in ("ons_land_ratio", "route_b_rescale"):
        if base.routes[key] is not None:
            assert moved.routes[key] == pytest.approx(base.routes[key], rel=1e-9)
    for key in ("land_route_a", "land_route_b", "value", "lower_reference"):
        assert moved.household[key] == pytest.approx(base.household[key] * carry)
    for key in ("total_route_a", "total_route_b", "comparator"):
        assert moved.ledger[key] == pytest.approx(base.ledger[key] * carry)
    assert moved.ratios == base.ratios
    assert [(f.code, f.subject) for f in moved.flags] == [
        (f.code, f.subject) for f in base.flags
    ]


# ----------------------------------------------------------------------------
# Refusals: each missing or mismatched field, on each input

_MISSING = {
    "geography": {"geography": ""},
    "uk_split": {"uk_split": None},
    "stock_date": {"stock_date": ""},
    "price_year": {"price_year": ""},
    "edition": {"edition": ""},
}
_MISMATCHED_UK = {
    "geography": {"geography": "great_britain"},
    "uk_split": {"uk_split": llc.UkSplit.native()},
    "stock_date": {"stock_date": "2021-12-31"},
    "price_year": {"price_year": "1999"},
    "edition": {"edition": "another edition"},
}
_MISMATCHED_EW = {
    **_MISMATCHED_UK,
    "uk_split": {"uk_split": llc.UkSplit(0.9, "a split on an E&W figure")},
}
_CASES = [
    (name, field, mode)
    for name in (llc.STOCK_TABLE, *ONS_INPUTS)
    for field in llc.FIELDS
    for mode in ("missing", "mismatched")
]
_PINNED = dataclasses.replace(TARGET, stock_edition=STOCK_EDITION)


def _broken(name: str, field: str, mode: str):
    if name == llc.STOCK_TABLE:
        changes = (_MISSING if mode == "missing" else _MISMATCHED_EW)[field]
        return _stock(basis=_ew(**changes)), _accounts()
    changes = (_MISSING if mode == "missing" else _MISMATCHED_UK)[field]
    return _stock(), _accounts(bases={name: _uk(**changes)})


@pytest.mark.parametrize(("name", "field", "mode"), _CASES)
def test_a_missing_or_mismatched_field_is_refused_unless_adjusted(
    name, field, mode
) -> None:
    stock, accounts = _broken(name, field, mode)
    with pytest.raises(llc.ComparisonRefusedError) as refused:
        _compare(stock, accounts, target=_PINNED)
    assert (refused.value.input_name, refused.value.field_name) == (name, field)

    adjustment = llc.Adjustment(name, field, 0.95, "illustrative recorded choice")
    out = _compare(stock, accounts, target=_PINNED, adjustments=[adjustment])
    assert out.adjustments == (adjustment,)
    record = {r.name: r for r in out.inputs}[name]
    assert record.adjusted_fields == (field,)
    if field in ("geography", "uk_split"):
        assert record.split == 0.95 and "illustrative recorded choice" in (
            record.split_basis
        )
    elif field == "price_year":
        assert record.price_carry == 0.95
    else:
        assert record.adjustment == 0.95
    assert ("mixed_vintages" in out.flag_codes()) == (
        field in ("stock_date", "edition")
    )
    json.dumps(out.to_dict(), allow_nan=False)


def test_the_stock_edition_is_checked_only_when_the_comparison_pins_one() -> None:
    stock = _stock(basis=_ew(edition="another build"))
    assert "mixed_vintages" not in _compare(stock).flag_codes()
    with pytest.raises(llc.ComparisonRefusedError, match="edition"):
        _compare(stock, target=_PINNED)


_ANSWER = llc.Adjustment(LUD_S1, "edition", 1.0, "answers the edition gap")


@pytest.mark.parametrize(
    ("adjustments", "message"),
    [
        (
            [_ANSWER, llc.Adjustment(LUD_S1, "stock_date", 1.0, "nothing to answer")],
            "no gap",
        ),
        (
            [_ANSWER, llc.Adjustment("ons.unknown", "edition", 1.0, "no such input")],
            "no gap",
        ),
        ([llc.Adjustment(LUD_S1, "colour", 1.0, "no such field")], "fields are"),
        ([llc.Adjustment(LUD_S1, "edition", 1.0, "")], "no reason"),
        ([llc.Adjustment(LUD_S1, "edition", 1.0, "   ")], "no reason"),
        ([llc.Adjustment(LUD_S1, "edition", 0.0, "zero")], "positive"),
        (
            [
                llc.Adjustment(LUD_S1, "edition", 1.0, "once"),
                llc.Adjustment(LUD_S1, "edition", 1.0, "twice"),
            ],
            "Two adjustments",
        ),
    ],
)
def test_an_adjustment_must_answer_one_real_gap(adjustments, message) -> None:
    accounts = _accounts(bases={LUD_S1: _uk(edition="another edition")})
    with pytest.raises(ValueError, match=message):
        _compare(accounts=accounts, adjustments=adjustments)
    assert _compare(accounts=accounts, adjustments=[_ANSWER]).adjustments == (_ANSWER,)


def test_whitespace_is_not_a_stated_basis() -> None:
    blank_split = _uk(uk_split=llc.UkSplit(0.9, "  "))
    with pytest.raises(llc.ComparisonRefusedError) as refused:
        _compare(accounts=_accounts(bases={LUD_S1: blank_split}))
    assert (refused.value.input_name, refused.value.field_name) == (LUD_S1, "uk_split")
    with pytest.raises(llc.ComparisonRefusedError) as refused:
        _compare(accounts=_accounts(bases={LUD_S1: _uk(edition=" ")}))
    assert (refused.value.input_name, refused.value.field_name) == (LUD_S1, "edition")
    with pytest.raises(ValueError, match="state its basis"):
        _compare(landlord_coverage=llc.LandlordCoverage(0.5, " "))
    with pytest.raises(ValueError, match="edition"):
        _compare(accounts=dataclasses.replace(_accounts(), edition="\t"))


def test_a_blank_source_price_year_needs_an_adjustment_even_as_an_index_key() -> None:
    index = dataclasses.replace(INDEX, levels={**INDEX.levels, " ": 50.0})
    stock = _stock(basis=_ew(" "))
    with pytest.raises(llc.ComparisonRefusedError, match="price_year"):
        _compare(stock, index=index)
    answer = llc.Adjustment(llc.STOCK_TABLE, "price_year", 1.2, "illustrative carry")
    out = _compare(stock, index=index, adjustments=[answer])
    assert out.adjustments == (answer,)
    assert out.routes["stock_value"] == pytest.approx(1300 * answer.factor)


def test_a_blank_target_price_year_is_refused_even_as_an_index_key() -> None:
    index = dataclasses.replace(INDEX, levels={**INDEX.levels, "": 120.0})
    with pytest.raises(ValueError, match="price year"):
        _compare(index=index, target=dataclasses.replace(TARGET, price_year=""))


def test_an_index_from_another_area_requires_a_recorded_proxy() -> None:
    stock = _stock(basis=_ew("2021-12"))
    proxy = dataclasses.replace(INDEX, geography="france")
    with pytest.raises(llc.ComparisonRefusedError, match="price_index: geography"):
        _compare(stock, index=proxy)
    local = _compare(stock, index=dataclasses.replace(INDEX, geography=EW))
    assert local.routes == _compare(stock).routes
    answer = llc.Adjustment(llc.PRICE_INDEX, "geography", 1.0, "illustrative proxy")
    out = _compare(stock, index=proxy, adjustments=[answer])
    assert out.routes == local.routes
    assert out.basis["price_index"]["geography"] == proxy.geography
    assert out.adjustments == (answer,)
    with pytest.raises(ValueError, match="factor of 1"):
        _compare(
            stock, index=proxy, adjustments=[dataclasses.replace(answer, factor=2)]
        )


def test_the_index_and_the_basis_are_checked_before_any_input() -> None:
    with pytest.raises(ValueError, match="not in"):
        _compare(target=dataclasses.replace(TARGET, price_year="1999"))
    with pytest.raises(ValueError, match="England and Wales"):
        _compare(target=dataclasses.replace(TARGET, geography=UK))
    with pytest.raises(ValueError, match="ISO date"):
        _compare(target=dataclasses.replace(TARGET, stock_date="end-2024"))
    for broken in ({"edition": ""}, {"name": ""}, {"levels": {}}):
        with pytest.raises(ValueError, match="price index"):
            llc.compare_land_levels(
                _stock(),
                _accounts(),
                dataclasses.replace(INDEX, **broken),
                TARGET,
                tolerance=0.1,
            )
    with pytest.raises(ValueError, match="tolerance"):
        _compare(tolerance=-0.1)
    with pytest.raises(ValueError, match="exceeds its value"):
        _compare(_stock(land=(900.0, 200.0, 100.0)))
    with pytest.raises(ValueError, match="total economy"):
        accounts = _accounts()
        _compare(
            accounts=dataclasses.replace(
                accounts, dwellings={"S.14": accounts.dwellings["S.14"]}
            )
        )


# ----------------------------------------------------------------------------
# Mixed vintages: the end-2021 land against end-2024 buildings


def test_land_from_another_edition_and_date_is_refused_then_flagged() -> None:
    old = _uk("2021-12", stock_date="2021-12-31", edition="illustrative 2022 article")
    accounts = _accounts(bases={LUD_S1: old})
    with pytest.raises(llc.ComparisonRefusedError) as refused:
        _compare(accounts=accounts)
    assert refused.value.field_name == "stock_date"
    out = _compare(
        accounts=accounts,
        adjustments=[
            llc.Adjustment(LUD_S1, "stock_date", 1.0, "end-2021 stock, not carried"),
            llc.Adjustment(LUD_S1, "edition", 1.0, "the only land under dwellings"),
        ],
    )
    (flag,) = [f for f in out.flags if f.code == "mixed_vintages"]
    assert flag.subject == LUD_S1
    assert flag.detail["stock_dates"][LUD_S1] == "2021-12-31"
    assert flag.detail["stock_dates"][DWELLINGS_S1] == "2024-12-31"
    assert flag.detail["adjusted"] == {LUD_S1: ["stock_date", "edition"]}
    # The price index still carries the end-2021 prices to the basis.
    record = {r.name: r for r in out.inputs}[LUD_S1]
    assert record.price_carry == pytest.approx(100.0 / 80.0)


def test_every_figure_must_state_the_accounts_reference_date() -> None:
    # Accounts labelled end-2021 whose figures, and the target, say end-2024.
    mislabelled = dataclasses.replace(_accounts(), reference_date="2021-12-31")
    with pytest.raises(llc.ComparisonRefusedError, match="reference date") as refused:
        _compare(accounts=mislabelled)
    assert (refused.value.input_name, refused.value.field_name) == (
        LUD_S1,
        "stock_date",
    )
    answers = [
        llc.Adjustment(name, "stock_date", 1.0, "illustrative: the label is wrong")
        for name in ONS_INPUTS
    ]
    out = _compare(accounts=mislabelled, adjustments=answers)
    (flag,) = [f for f in out.flags if f.code == "mixed_vintages"]
    assert set(flag.detail["adjusted"]) == set(ONS_INPUTS)
    assert out.basis["ons_reference_date"] == "2021-12-31"
    # Ledger blocks and the comparator are held to the same date.
    with pytest.raises(llc.ComparisonRefusedError, match="reference date") as refused:
        _compare(
            accounts=mislabelled, adjustments=answers, ledger_blocks=[_corporate()]
        )
    assert refused.value.input_name == "ons.corporate_land"
    # One adjustment answers a stock date that differs from both the target
    # and the reference date.
    both = _accounts(bases={LUD_S1: _uk(stock_date="2023-12-31")})
    out = _compare(
        accounts=both,
        adjustments=[llc.Adjustment(LUD_S1, "stock_date", 1.0, "illustrative")],
    )
    assert {r.name: r for r in out.inputs}[LUD_S1].adjusted_fields == ("stock_date",)


def test_differing_uk_splits_are_flagged() -> None:
    other = _uk(uk_split=llc.UkSplit(0.85, "illustrative land share"))
    out = _compare(accounts=_accounts(bases={LUD_S1: other}))
    (flag,) = [f for f in out.flags if f.code == "uk_splits_differ"]
    assert flag.detail[LUD_S1] == {"share": 0.85, "basis": "illustrative land share"}
    assert flag.detail[DWELLINGS_S1]["share"] == 0.9


def test_an_adjusted_uk_split_contributes_to_the_split_check() -> None:
    accounts = _accounts(bases={LUD_S1: _uk(uk_split=None)})
    answer = llc.Adjustment(LUD_S1, "uk_split", 0.8, "illustrative split")
    out = _compare(accounts=accounts, adjustments=[answer])
    assert out.routes["ons_land_under_dwellings"] == pytest.approx(800)
    (flag,) = [f for f in out.flags if f.code == "uk_splits_differ"]
    assert flag.detail[LUD_S1]["share"] == 0.8
    assert answer.reason in flag.detail[LUD_S1]["basis"]
    assert flag.detail[DWELLINGS_S1]["share"] == 0.9
    assert llc.STOCK_TABLE not in flag.detail


# ----------------------------------------------------------------------------
# The household sector


@settings(max_examples=200, deadline=None)
@given(_land_inputs(), st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_adding_landlord_coverage_never_lowers_the_household_sector(
    inputs, first, second
) -> None:
    stock, accounts, index, _ = inputs
    low, high = sorted((first, second))

    def household(coverage):
        out = llc.compare_land_levels(
            stock, accounts, index, TARGET, tolerance=0.1, landlord_coverage=coverage
        )
        return out

    absent, lower, higher = (
        household(None),
        household(_coverage(low)),
        household(_coverage(high)),
    )
    for key in ("land_route_a", "land_route_b", "value"):
        assert absent.household[key] <= lower.household[key] * (1 + 1e-12)
        assert lower.household[key] <= higher.household[key] * (1 + 1e-12)
    assert "landlord_coverage_absent" in absent.flag_codes()
    assert "landlord_coverage_absent" not in lower.flag_codes()
    assert absent.household["landlord_share"] is None


@pytest.mark.parametrize(
    "missing", [{"E44N"}, {"S.14 dwellings"}, {"E44N", "S.14 dwellings"}]
)
def test_missing_household_comparators_are_named(missing) -> None:
    accounts = _accounts()
    dwellings = dict(accounts.dwellings)
    if "S.14 dwellings" in missing:
        del dwellings["S.14"]
    accounts = dataclasses.replace(
        accounts,
        land_under_dwellings={"S.1": accounts.land_under_dwellings["S.1"]},
        dwellings=dwellings,
        household_land=None if "E44N" in missing else accounts.household_land,
    )
    out = _compare(accounts=accounts, landlord_coverage=_coverage())
    (flag,) = [f for f in out.flags if f.code == "household_comparison_missing"]
    assert set(flag.detail["missing"]) == missing
    assert out.household["ons_dwellings_plus_e44n"] is None
    assert "household_value_over_ons_dwellings_plus_e44n" not in out.ratios


def test_landlord_coverage_is_recorded_even_without_a_ledger() -> None:
    for source in ("illustrative A", "illustrative B"):
        covers = frozenset({"household_let_homes", "company_let_homes"})
        out = _compare(landlord_coverage=llc.LandlordCoverage(0.5, source, covers))
        record = json.loads(json.dumps(out.to_dict(), allow_nan=False))
        assert record["ledger"] is None
        assert record["basis"]["landlord_coverage"] == {
            "share": 0.5,
            "basis": source,
            "covers": sorted(covers),
            "effective_covers": sorted(covers),
        }


def test_household_land_above_e44n_is_flagged_as_data() -> None:
    out = _compare(accounts=_accounts(e44n=500.0), landlord_coverage=_coverage(1.0))
    bounds = {f.subject: f for f in out.flags if f.code == "above_upper_bound"}
    assert "household_route_a_land_over_e44n" in bounds
    detail = bounds["household_route_a_land_over_e44n"].detail
    assert detail["ratio"] == pytest.approx(800 / (500 * 0.9))
    # The bound is already on England and Wales; its detail names the split
    # that put it there and the land that keeps it a bound.
    assert detail["splits"] == {E44N: {"share": 0.9, "basis": SPLIT.basis}}
    assert "England and Wales" in detail["bound"]
    assert "Scotland" not in detail["bound"]
    value_bound = _compare(
        accounts=_accounts(dw_hh=100.0, e44n=10.0), landlord_coverage=_coverage(1.0)
    )
    (flag,) = [
        f
        for f in value_bound.flags
        if f.subject == "household_value_over_ons_dwellings_plus_e44n"
    ]
    assert set(flag.detail["splits"]) == {DWELLINGS_S14, E44N}
    below = _compare(accounts=_accounts(e44n=5000.0), landlord_coverage=_coverage(1.0))
    assert "above_upper_bound" not in below.flag_codes()


def test_zero_household_bounds_still_limit_the_amounts() -> None:
    accounts = _accounts(e44n=0, dw_hh=0, lud_hh=0)
    out = _compare(accounts=accounts, landlord_coverage=_coverage())
    bounds = {
        "household_route_a_land_over_e44n",
        "household_route_b_land_over_e44n",
        "household_value_over_ons_dwellings_plus_e44n",
    }
    undefined = bounds | {
        "household_route_a_over_ons_household_land",
        "household_route_b_over_ons_household_land",
    }
    assert {f.subject for f in out.flags if f.code == "above_upper_bound"} == bounds
    assert {f.subject for f in out.flags if f.code == "ratio_undefined"} == undefined
    assert undefined.isdisjoint(out.ratios)
    json.dumps(out.to_dict(), allow_nan=False)

    zero = _stock(land=(0, 0, 0), value=(0, 0, 0))
    equal = _compare(stock=zero, accounts=accounts, landlord_coverage=_coverage())
    assert "above_upper_bound" not in equal.flag_codes()
    assert "ratio_undefined" in equal.flag_codes()


def test_repricing_preserves_equality_at_the_household_bounds() -> None:
    native = _ew(edition=EDITION)
    accounts = _accounts(e44n=700, bases={E44N: native, DWELLINGS_S14: native})
    target = dataclasses.replace(TARGET, price_year="2025")
    for level in range(30, 181):
        out = _compare(
            accounts=accounts,
            index=dataclasses.replace(INDEX, levels={"2024": 100, "2025": level}),
            target=target,
            landlord_coverage=_coverage(),
            tolerance=0.1,
        )
        # Route (a) equals E44N, and the homes' value equals E44N plus dwellings.
        # Only route (b) exceeds its bound.
        assert {f.subject for f in out.flags if f.code == "above_upper_bound"} == {
            "household_route_b_land_over_e44n"
        }, level


# ----------------------------------------------------------------------------
# Ratios outside the tolerance


def test_a_ratio_is_flagged_exactly_when_it_leaves_the_tolerance() -> None:
    # Route (a) over ONS is 900 / 900 = 1; the household ratio is 1 / 0.9.
    out = _compare(tolerance=0.1, landlord_coverage=_coverage(0.5))
    outside = {f.subject for f in out.flags if f.code == "ratio_outside_tolerance"}
    for name, ratio in out.ratios.items():
        if "e44n" in name:  # upper bounds, flagged above 1 instead
            continue
        assert (name in outside) == (abs(ratio - 1) > 0.1), name
    assert "route_a_over_ons" not in outside
    wide = _compare(tolerance=10.0, landlord_coverage=_coverage(0.5))
    assert "ratio_outside_tolerance" not in wide.flag_codes()


def _illustrative_ledger(amount, comparator, level, tolerance=0.1):
    basis = _ew(edition=EDITION)
    block = llc.LandBlock(
        llc.Figure("illustrative block", amount, basis), frozenset({"government_land"})
    )
    return llc.check_ledger(
        [block],
        comparator=llc.Figure("illustrative comparator", comparator, basis),
        edition=EDITION,
        tolerance=tolerance,
        index=dataclasses.replace(INDEX, levels={"2024": 100, "2025": level}),
        target=dataclasses.replace(TARGET, price_year="2025"),
    )


@pytest.mark.parametrize(
    ("amount", "outside"),
    [
        (110, False),
        (90, False),
        (math.nextafter(110, math.inf), False),
        (math.nextafter(90, 0), False),
        (110.000001, True),
        (89.999999, True),
    ],
)
def test_the_ledger_tolerance_is_inclusive_after_repricing(amount, outside) -> None:
    original = _illustrative_ledger(amount, 100, 100)
    moved = _illustrative_ledger(amount, 100, 82)
    assert moved.ratio == original.ratio
    assert moved.ratio == pytest.approx(amount / 100)
    assert moved.flag_codes() == original.flag_codes()
    assert ("ratio_outside_tolerance" in moved.flag_codes()) == outside


def test_a_lower_tolerance_boundary_close_to_zero_is_inclusive() -> None:
    for level in (82, 100):
        check = _illustrative_ledger(1, 1_000_000, level, tolerance=0.999999)
        assert check.ratio == 0.000001
        assert not check.flags


def test_a_zero_ledger_comparator_flags_each_undefined_ratio() -> None:
    check = _illustrative_ledger(110, 0, 100)
    assert check.ratio is None
    assert [(f.code, f.subject) for f in check.flags] == [
        ("ratio_undefined", "ledger_total_over_comparator")
    ]
    out = _compare(
        landlord_coverage=_coverage(),
        ledger_blocks=[_corporate()],
        ledger_comparator=llc.Figure("illustrative comparator", 0, _uk()),
    )
    assert {f.subject for f in out.flags if f.code == "ratio_undefined"} == {
        "ledger_route_a_over_comparator",
        "ledger_route_b_over_comparator",
    }


# ----------------------------------------------------------------------------
# Land counted twice

_segments = st.frozensets(st.sampled_from(sorted(llc.SEGMENTS)), min_size=1)


@st.composite
def _blocks(draw):
    count = draw(st.integers(0, 6))
    return [
        llc.LandBlock(
            llc.Figure(f"block_{i}", draw(_gbp), _uk(), ""),
            draw(_segments),
            draw(st.booleans()),
        )
        for i in range(count)
    ]


@settings(max_examples=300, deadline=None)
@given(_blocks())
def test_double_counting_is_flagged_exactly_when_overlapping_blocks_are_included(
    blocks,
) -> None:
    included = [b for b in blocks if b.included]
    expected = {
        (a.name, b.name): a.covers & b.covers
        for i, a in enumerate(included)
        for b in included[i + 1 :]
        if a.covers & b.covers
    }
    pairs = llc.overlapping_blocks(blocks)
    assert {(a, b): shared for a, b, shared in pairs} == expected
    check = llc.check_ledger(
        blocks, index=INDEX, target=TARGET, tolerance=0.1, edition=EDITION
    )
    twice = [f for f in check.flags if f.code == "land_counted_twice"]
    assert len(twice) == len(expected)
    assert ("land_counted_twice" in check.flag_codes()) == bool(expected)
    assert check.total == pytest.approx(sum(b.figure.gbp * 0.9 for b in included))

    if blocks:
        out = _compare(landlord_coverage=_coverage(), ledger_blocks=blocks)
        household = {"owner_occupied_homes", "household_let_homes"}
        for block in included:
            if shared := household & block.covers:
                expected[llc.HOUSEHOLD_BLOCK, block.name] = shared
        assert {
            tuple(f.detail["blocks"]): set(f.detail["segments"])
            for f in out.flags
            if f.code == "land_counted_twice"
        } == expected
        assert out.ledger["total_route_a"] == pytest.approx(700 + check.total)


def _corporate(included: bool = True) -> llc.LandBlock:
    return llc.LandBlock(
        llc.Figure("ons.corporate_land", 300.0, _uk(), "illustrative.e43b"),
        frozenset(
            {"company_let_homes", "housing_association_homes", "corporate_other_land"}
        ),
        included,
    )


def test_household_land_plus_corporate_land_holding_the_same_homes() -> None:
    every_let = _coverage(1.0, covers=("household_let_homes", "company_let_homes"))
    out = _compare(landlord_coverage=every_let, ledger_blocks=[_corporate()])
    (flag,) = [f for f in out.flags if f.code == "land_counted_twice"]
    assert flag.detail == {
        "blocks": [llc.HOUSEHOLD_BLOCK, "ons.corporate_land"],
        "segments": ["company_let_homes"],
    }
    assert out.ledger["total_route_a"] == pytest.approx(600 + 200 + 300 * 0.9)

    households_only = _compare(
        landlord_coverage=_coverage(0.5), ledger_blocks=[_corporate()]
    )
    assert "land_counted_twice" not in households_only.flag_codes()
    excluded = _compare(landlord_coverage=every_let, ledger_blocks=[_corporate(False)])
    assert "land_counted_twice" not in excluded.flag_codes()
    assert excluded.ledger["total_route_a"] == pytest.approx(800)


def test_zero_landlord_share_covers_no_lets_even_when_named() -> None:
    coverage = _coverage(0.0, covers=("company_let_homes",))
    out = _compare(landlord_coverage=coverage, ledger_blocks=[_corporate()])
    assert out.ledger["total_route_a"] == pytest.approx(600 + 300 * 0.9)
    assert "land_counted_twice" not in out.flag_codes()
    assert out.ledger["covers"][llc.HOUSEHOLD_BLOCK] == ["owner_occupied_homes"]
    record = out.to_dict()["basis"]["landlord_coverage"]
    assert record["covers"] == ["company_let_homes"]
    assert record["effective_covers"] == []


def test_full_landlord_share_includes_company_lets_by_default() -> None:
    company = dataclasses.replace(_corporate(), covers=frozenset({"company_let_homes"}))
    coverage = llc.LandlordCoverage(1.0, "illustrative")
    out = _compare(landlord_coverage=coverage, ledger_blocks=[company])
    (flag,) = [f for f in out.flags if f.code == "land_counted_twice"]
    assert flag.detail["segments"] == ["company_let_homes"]
    record = out.to_dict()["basis"]["landlord_coverage"]
    assert record["covers"] == ["household_let_homes"]
    assert record["effective_covers"] == ["company_let_homes", "household_let_homes"]


def test_the_ledger_total_is_compared_on_the_same_basis() -> None:
    comparator = llc.Figure("ons.whole_economy_land", 1500.0, _uk(), "illustrative")
    out = _compare(
        landlord_coverage=_coverage(0.5),
        ledger_blocks=[_corporate()],
        ledger_comparator=comparator,
        tolerance=0.05,
    )
    total = 600 + 0.5 * 200 + 300 * 0.9
    assert out.ratios["ledger_route_a_over_comparator"] == pytest.approx(
        total / (1500 * 0.9)
    )
    assert "ledger_route_a_over_comparator" in {
        f.subject for f in out.flags if f.code == "ratio_outside_tolerance"
    }
    stale = dataclasses.replace(
        _corporate(),
        figure=llc.Figure(
            "ons.corporate_land", 300.0, _uk(edition="another edition"), "illustrative"
        ),
    )
    with pytest.raises(llc.ComparisonRefusedError, match="edition"):
        _compare(ledger_blocks=[stale])
    with pytest.raises(ValueError, match="undeclared"):
        _compare(ledger_blocks=[dataclasses.replace(_corporate(), covers={"farmland"})])


_STALE = "ons.stale_land"


def _ledger_with_stale(where: str, series: str):
    stale = llc.Figure(
        _STALE, 300.0, _uk(edition="illustrative earlier edition"), series
    )
    if where == "block":
        return [
            llc.LandBlock(stale, frozenset({"government_land"})),
            _corporate(),
        ], None
    return [_corporate()], stale


def _run_ledger(function: str, blocks, comparator, adjustments=()):
    if function == "compare":
        return _compare(
            ledger_blocks=blocks,
            ledger_comparator=comparator,
            adjustments=adjustments,
            tolerance=50.0,
        )
    return llc.check_ledger(
        blocks,
        index=INDEX,
        target=TARGET,
        tolerance=50.0,
        edition=EDITION,
        comparator=comparator,
        adjustments=adjustments,
    )


@pytest.mark.parametrize("function", ["compare", "check_ledger"])
@pytest.mark.parametrize("where", ["block", "comparator"])
@pytest.mark.parametrize("series", ["", "illustrative.series"])
def test_a_ledger_input_from_another_edition_is_refused_whatever_its_series(
    function, where, series
) -> None:
    blocks, comparator = _ledger_with_stale(where, series)
    with pytest.raises(llc.ComparisonRefusedError) as refused:
        _run_ledger(function, blocks, comparator)
    assert (refused.value.input_name, refused.value.field_name) == (_STALE, "edition")
    answer = llc.Adjustment(_STALE, "edition", 1.0, "illustrative: another source")
    out = _run_ledger(function, blocks, comparator, adjustments=[answer])
    assert out.adjustments == (answer,)
    (flag,) = [f for f in out.flags if f.code == "mixed_vintages"]
    assert flag.subject == _STALE


def test_check_ledger_reads_one_named_edition() -> None:
    blocks = [_corporate()]
    with pytest.raises(TypeError):
        llc.check_ledger(blocks, index=INDEX, target=TARGET, tolerance=0.1)
    with pytest.raises(ValueError, match="one edition"):
        llc.check_ledger(blocks, index=INDEX, target=TARGET, tolerance=0.1, edition=" ")
    check = llc.check_ledger(
        blocks, index=INDEX, target=TARGET, tolerance=0.1, edition=EDITION
    )
    assert check.flag_codes() == frozenset()
    assert check.total == pytest.approx(300 * 0.9)


# ----------------------------------------------------------------------------
# The committed stock cells' central land by tenure


def _resources(stock_date="2026-03-31", basis_year=2024, structure_basis_year=None):
    """Synthetic stock cell resources: their bytes, as the reader takes them,
    and the digests the blocks loaded from them record."""

    value_data = {
        "kind": "uk_stock_cells_value",
        "schema_version": 1,
        "illustrative": True,
        "stock_date": stock_date,
        "basis_year": basis_year,
    }
    value_digest = resource_digest(value_data)
    structure_data = {
        "kind": "uk_stock_cells_structure",
        "schema_version": 1,
        "illustrative": True,
        "stock_date": stock_date,
        "basis_year": basis_year
        if structure_basis_year is None
        else structure_basis_year,
        "value_block_sha256": value_digest,
    }
    payloads = {
        "value_payload": json.dumps(value_data).encode(),
        "structure_payload": json.dumps(structure_data).encode(),
    }
    return payloads, value_digest, resource_digest(structure_data)


def _cells(resources=None):
    payloads, value_digest, structure_digest = resources or _resources()
    value = StockCellValues(
        msoa=np.array(["M1", "M1", "M2"]),
        band=np.array(["A", "B", "A"]),
        voa_count=np.array([12.0, 8.0, 10.0]),
        private_count=np.array([10.0, 8.0, 10.0]),
        social_count=np.array([2.0, 0.0, 0.0]),
        homes_sold=np.array([5, 4, 6]),
        owner_share=np.array([0.5, 0.75, 0.6]),
        mean_value=np.array([100.0, 200.0, 150.0]),
        knots=np.zeros((3, 2)),
        knot_grid=np.array([0.0, 1.0]),
        knot_cap=1e3,
        seat_rows=np.array([0, 1, 2]),
        seat_codes=np.array(["S1", "S1", "S2"]),
        seat_shares=np.ones(3),
        social={"LA1": (4.0, 80.0), "LA2": (1.0, 60.0)},
        msoa_authority={"M1": "LA1", "M2": "LA2"},
        msoa_region={"M1": "R1", "M2": "R1"},
        inputs_sha256="",
        digest=value_digest,
    )
    structure = StockCellStructure(
        floor_area=np.array([50.0, 60.0, 70.0]),
        retained_share=np.array([0.5, 0.5, 0.5]),
        unit_cost=np.array([40.0, 60.0, 50.0]),
        land_per_home=np.array([60.0, 140.0, 100.0]),
        social={"LA1": (50.0, 0.5, 30.0, 50.0), "LA2": (50.0, 0.5, 30.0, 30.0)},
        kappa=1.0,
        level_status="illustrative",
        value_block_sha256=value_digest,
        digest=structure_digest,
    )
    return value, structure, payloads


def test_stock_cells_sum_to_land_and_value_by_tenure() -> None:
    value, structure, payloads = _cells()
    stock = llc.stock_table_land_from_cells(value, structure, **payloads)
    assert stock.land["owner_occupied"] == pytest.approx(
        10 * 0.5 * 60 + 8 * 0.75 * 140 + 10 * 0.6 * 100
    )
    assert stock.land["privately_rented"] == pytest.approx(
        10 * 0.5 * 60 + 8 * 0.25 * 140 + 10 * 0.4 * 100
    )
    assert stock.land["social"] == pytest.approx(4 * 50 + 1 * 30)
    assert stock.value["owner_occupied"] == pytest.approx(
        10 * 0.5 * 100 + 8 * 0.75 * 200 + 10 * 0.6 * 150
    )
    assert stock.value["social"] == pytest.approx(4 * 80 + 1 * 60)
    assert stock.basis.geography == EW and stock.basis.uk_split.share == 1.0
    # The labels are the resources', not a caller's.
    assert (stock.basis.stock_date, stock.basis.price_year) == ("2026-03-31", "2024")
    assert value.digest[:12] in stock.basis.edition
    # Counted at March 2026, the stock table needs a recorded stock-date
    # adjustment before it sits beside end-2024 accounts.
    with pytest.raises(llc.ComparisonRefusedError, match="stock_date"):
        _compare(stock)
    with pytest.raises(ValueError, match="another value block"):
        llc.stock_table_land_from_cells(
            dataclasses.replace(value, digest="c" * 64), structure, **payloads
        )


def test_stock_cells_keep_each_cells_land_share_and_homes() -> None:
    value, structure, payloads = _cells()
    stock = llc.stock_table_land_from_cells(value, structure, **payloads)
    cells = stock.cells
    assert cells.names == ("M1:A", "M1:B", "M2:A", "social:LA1", "social:LA2")
    per_home = (100.0, 200.0, 150.0, 80.0, 60.0)
    assert cells.value_per_home == per_home
    assert cells.land_share == pytest.approx(
        (60 / 100, 140 / 200, 100 / 150, 50 / 80, 30 / 60)
    )
    assert cells.homes["owner_occupied"] == pytest.approx((5.0, 6.0, 6.0, 0.0, 0.0))
    assert cells.homes["privately_rented"] == pytest.approx((5.0, 2.0, 4.0, 0, 0))
    assert cells.homes["social"] == (0.0, 0.0, 0.0, 4.0, 1.0)
    # Homes × share × value per home, summed over the cells, is each
    # tenure's land: the cells are the stock table's own, and the comparison
    # takes them.
    counted_in_march = llc.Adjustment(
        llc.STOCK_TABLE, "stock_date", 1.0, "illustrative: homes counted in March"
    )
    out = _compare(stock, adjustments=[counted_in_march])
    assert out.basis["stock_cells"] == len(cells.names)
    for tenure in llc.TENURES:
        assert math.fsum(
            homes * share * worth
            for homes, share, worth in zip(
                cells.homes[tenure], cells.land_share, per_home, strict=True
            )
        ) == pytest.approx(stock.land[tenure])
    # A cell with no homes is left out.
    empty = dataclasses.replace(value, private_count=np.array([10.0, 0.0, 10.0]))
    assert (
        "M1:B"
        not in llc.stock_table_land_from_cells(empty, structure, **payloads).cells.names
    )


def test_the_stock_date_and_price_year_are_the_resources() -> None:
    value, structure, payloads = _cells()
    # A caller's label is a check: the same labels pass, others are refused.
    llc.stock_table_land_from_cells(
        value, structure, stock_date="2026-03-31", price_year="2024", **payloads
    )
    for label, match in (
        ({"stock_date": "2024-12-31"}, "stock_date '2024-12-31' is not"),
        ({"price_year": "2025"}, "price_year '2025' is not"),
    ):
        with pytest.raises(ValueError, match=match):
            llc.stock_table_land_from_cells(value, structure, **payloads, **label)
    # The labels come from the resource the block was loaded from.
    other, _, _ = _resources(stock_date="2025-03-31")
    with pytest.raises(ValueError, match="digests differ"):
        llc.stock_table_land_from_cells(
            value, structure, **{**payloads, "value_payload": other["value_payload"]}
        )
    unknown = dataclasses.replace(value, digest="")
    with pytest.raises(ValueError, match="records no digest"):
        llc.stock_table_land_from_cells(
            unknown,
            dataclasses.replace(structure, value_block_sha256=""),
            **payloads,
        )
    # The two resources must agree, and must state both labels.
    for resources, match in (
        (_resources(structure_basis_year=2025), "different stock dates or price years"),
        (_resources(stock_date=None), "states no ISO stock_date"),
        (_resources(stock_date="31 March 2026"), "states no ISO stock_date"),
        (_resources(basis_year=True), "states no basis_year"),
        (_resources(basis_year=None), "states no basis_year"),
    ):
        other_value, other_structure, other_payloads = _cells(resources)
        with pytest.raises(ValueError, match=match):
            llc.stock_table_land_from_cells(
                other_value, other_structure, **other_payloads
            )


def test_the_committed_resources_state_the_labels() -> None:
    # Labels and structure only: no figure of the committed blocks is
    # asserted or printed here.
    value = load_uk_stock_cells_value()
    structure = load_uk_stock_cells_structure(value=value)
    stock = llc.stock_table_land_from_cells(value, structure)
    assert (stock.basis.stock_date, stock.basis.price_year) == ("2026-03-31", "2024")
    # The cells are valid StockCells of this stock table: unique names that
    # sum back to its land and value by tenure.
    llc._check_stock(stock)
    assert stock.cells is not None and stock.cells.names


# ----------------------------------------------------------------------------
# Route (b)'s factor, cell by cell


def _cells_of(rows, value_per_home: float = 100.0) -> llc.StockCells:
    """Illustrative cells from (land share, owner, rented, social homes)."""

    return llc.StockCells(
        names=tuple(f"illustrative:{i}" for i in range(len(rows))),
        land_share=tuple(row[0] for row in rows),
        value_per_home=(value_per_home,) * len(rows),
        homes={
            tenure: tuple(row[1 + k] for row in rows)
            for k, tenure in enumerate(llc.TENURES)
        },
    )


def _stock_from(cells: llc.StockCells):
    """An illustrative stock table whose totals are its cells' sums."""

    def total(tenure: str, with_share: bool) -> float:
        return math.fsum(
            h * (a if with_share else 1.0) * v
            for h, a, v in zip(
                cells.homes[tenure], cells.land_share, cells.value_per_home, strict=True
            )
        )

    return _stock(
        land=[total(t, True) for t in llc.TENURES],
        value=[total(t, False) for t in llc.TENURES],
        cells=cells,
    )


@settings(max_examples=120, deadline=None)
@given(
    rows=st.lists(
        st.tuples(
            _fraction,
            st.floats(0.5, 50.0),
            st.floats(0.0, 50.0),
            st.floats(0.0, 50.0),
        ),
        min_size=1,
        max_size=8,
    ),
    ons_share=st.floats(0.05, 0.95),
    cap=st.floats(0.1, 1.0),
)
def test_route_b_flags_exactly_the_cells_its_factor_puts_over_a_limit(
    rows, ons_share: float, cap: float
) -> None:
    stock = _stock_from(_cells_of(rows))
    accounts = _accounts(lud=1000 * ons_share, dw=1000 * (1 - ons_share))
    out = _compare(stock, accounts, land_cap_share=cap)
    factor = out.routes["route_b_rescale"]
    ons = out.routes["ons_land_ratio"]
    flagged = {f.code: f.detail for f in out.flags if f.subject == "route_b"}
    named = {}
    for code, limit in (
        ("rescaled_cell_land_above_value", 1.0),
        ("rescaled_cell_land_above_cap", cap),
    ):
        names = set(flagged[code]["cell_names"]) if code in flagged else set()
        named[code] = names
        for i, (share, *_) in enumerate(rows):
            # With no land under route (a), route (b) gives every cell ONS's
            # ratio.
            level = ons if factor is None else factor * share
            if level > limit * (1 + 1e-9):
                assert f"illustrative:{i}" in names
            elif level < limit * (1 - 1e-9):
                assert f"illustrative:{i}" not in names
        if code not in flagged:
            continue
        detail = flagged[code]
        over = [i for i in range(len(rows)) if f"illustrative:{i}" in names]
        assert detail["cells"] == len(over)
        assert detail["cell_names"] == sorted(detail["cell_names"])
        assert (detail["factor"], detail["limit"]) == (factor, limit)
        for k, tenure in enumerate(llc.TENURES):
            assert detail["homes"][tenure] == pytest.approx(
                math.fsum(rows[i][1 + k] for i in over)
            )
        assert detail["homes"]["all"] == pytest.approx(
            math.fsum(sum(rows[i][1:]) for i in over)
        )
    # A cap of at most 1 binds on every cell above its value.
    assert (
        named["rescaled_cell_land_above_value"] <= named["rescaled_cell_land_above_cap"]
    )


def test_the_reviews_case_a_high_share_cell_above_its_value_is_flagged() -> None:
    # The review's case on #2101: two owner-occupied cells with land shares
    # of 0.9 and 0.3 and a factor of 1.3. The first cell's land reaches 117%
    # of its value while each tenure's land stays below its value. Synthetic.
    stock = _stock_from(_cells_of([(0.9, 1.0, 0.0, 0.0), (0.3, 1.0, 0.0, 0.0)]))
    assert (stock.land["owner_occupied"], stock.value["owner_occupied"]) == (120, 200)
    accounts = _accounts(lud=780.0, dw=220.0)  # route (b): 0.78 of 200 = 156
    out = _compare(stock, accounts)
    assert out.routes["route_b_rescale"] == pytest.approx(1.3)
    assert "rescaled_land_above_value" not in out.flag_codes()
    flags = {f.code: f.detail for f in out.flags if f.subject == "route_b"}
    for code, limit in (
        ("rescaled_cell_land_above_value", 1.0),
        ("rescaled_cell_land_above_cap", DEFAULT_LAND_CAP_SHARE),
    ):
        detail = flags[code]
        assert (detail["cell_names"], detail["cells"], detail["limit"]) == (
            ["illustrative:0"],
            1,
            limit,
        )
        assert detail["homes"] == {
            "owner_occupied": 1.0,
            "privately_rented": 0.0,
            "social": 0.0,
            "all": 1.0,
        }
    # The cap is the land overlay's by default, and a parameter.
    assert out.basis["land_cap_share"] == DEFAULT_LAND_CAP_SHARE == 0.9
    lower_cap = _compare(stock, accounts, land_cap_share=0.3)
    (cap_flag,) = [
        f for f in lower_cap.flags if f.code == "rescaled_cell_land_above_cap"
    ]
    assert cap_flag.detail["cell_names"] == ["illustrative:0", "illustrative:1"]
    for bad in (0.0, 1.5, math.nan, True, "0.9"):
        with pytest.raises(ValueError, match="land cap share"):
            _compare(stock, accounts, land_cap_share=bad)


def test_a_stock_table_without_cells_says_route_b_was_checked_by_tenure() -> None:
    out = _compare(_stock(cells=None))
    (flag,) = [f for f in out.flags if f.code == "route_b_cells_unchecked"]
    assert flag.detail["checked"] == "tenure totals only"
    assert out.basis["stock_cells"] is None
    assert _compare().basis["stock_cells"] == len(llc.TENURES)
    good = _tenure_cells((600.0, 200.0, 100.0), (800.0, 300.0, 200.0))
    broken = {
        "own nonblank name": dataclasses.replace(good, names=("a", "a", "b")),
        "land shares do not align": dataclasses.replace(good, land_share=(0.5,)),
        "values per home do not align": dataclasses.replace(
            good, value_per_home=(800.0,)
        ),
        "value per home must be a finite": dataclasses.replace(
            good, value_per_home=(800.0, -1.0, 200.0)
        ),
        "do not sum to the stock table's owner_occupied land": dataclasses.replace(
            good, land_share=(0.5, *good.land_share[1:])
        ),
        "do not sum to the stock table's social value": dataclasses.replace(
            good, value_per_home=(800.0, 300.0, 250.0)
        ),
        "must hold exactly": dataclasses.replace(
            good, homes={"owner_occupied": (1.0, 0.0, 0.0)}
        ),
        "social homes do not align": dataclasses.replace(
            good, homes={**good.homes, "social": (1.0,)}
        ),
        "land share must be a finite": dataclasses.replace(
            good, land_share=(0.5, math.nan, 0.5)
        ),
        "homes must be a finite": dataclasses.replace(
            good, homes={**good.homes, "social": (0.0, 0.0, -1.0)}
        ),
        "hold no cell": llc.StockCells((), (), (), {t: () for t in llc.TENURES}),
    }
    for match, cells in broken.items():
        with pytest.raises(ValueError, match=match):
            _compare(_stock(cells=cells))


# ----------------------------------------------------------------------------
# The household check's floor


def _without_household_land(accounts: llc.SectorAccounts) -> llc.SectorAccounts:
    return dataclasses.replace(
        accounts,
        land_under_dwellings={"S.1": accounts.land_under_dwellings["S.1"]},
    )


@pytest.mark.parametrize("two_sided", [True, False])
@pytest.mark.parametrize("floor", [True, False])
def test_the_household_check_says_when_it_ran_on_ceilings_only(
    two_sided: bool, floor: bool
) -> None:
    accounts = _accounts() if two_sided else _without_household_land(_accounts())
    out = _compare(
        accounts=accounts,
        landlord_coverage=_coverage(),
        household_lower_reference=_floor(50.0) if floor else None,
    )
    one_sided = [f for f in out.flags if f.code == "household_check_one_sided"]
    assert bool(one_sided) == (not two_sided and not floor)
    if one_sided:
        assert one_sided[0].detail["ran"] == [
            "household_route_a_land_over_e44n",
            "household_route_b_land_over_e44n",
            "household_value_over_ons_dwellings_plus_e44n",
        ]
    # Without E44N too, no ceiling ran and the flag says so.
    bare = dataclasses.replace(
        _without_household_land(_accounts()), household_land=None
    )
    (flag,) = [
        f
        for f in _compare(accounts=bare).flags
        if f.code == "household_check_one_sided"
    ]
    assert flag.detail["ran"] == []


def test_a_route_with_too_little_land_passes_the_ceilings_but_not_a_floor() -> None:
    # The review's case on #2101: without ONS's households' land under
    # dwellings only the ceilings run, so a route whose land is too low passes
    # them. A lower reference catches it. Synthetic.
    accounts = _without_household_land(_accounts())
    low = _stock(land=(150.0, 50.0, 25.0))
    ceilings = _compare(low, accounts, landlord_coverage=_coverage())
    assert "above_upper_bound" not in ceilings.flag_codes()
    assert "household_check_one_sided" in ceilings.flag_codes()

    banded = _compare(
        low, accounts, landlord_coverage=_coverage(), household_lower_reference=_floor()
    )
    assert "household_check_one_sided" not in banded.flag_codes()
    below = {f.subject: f.detail for f in banded.flags if f.code == "below_lower_bound"}
    assert set(below) == {"household_route_a_land_over_lower_reference"}
    detail = below["household_route_a_land_over_lower_reference"]
    assert detail["amount"] == pytest.approx(150 + 0.5 * 50)
    assert detail["limit"] == pytest.approx(500 * 0.9)
    assert detail["ratio"] == pytest.approx(175 / 450)
    assert detail["bound"] == _floor().provenance
    assert detail["splits"] == {
        "illustrative.lower_reference": {"share": 0.9, "basis": SPLIT.basis}
    }
    # The floor's ratios are reported but kept out of the tolerance check.
    route_b = banded.ratios["household_route_b_land_over_lower_reference"]
    assert abs(route_b - 1) > 0.5
    assert not any(
        f.code == "ratio_outside_tolerance" and "lower_reference" in f.subject
        for f in banded.flags
    )
    assert banded.household["lower_reference"] == pytest.approx(450)
    assert banded.basis["household_lower_reference"] == {
        "name": "illustrative.lower_reference",
        "provenance": _floor().provenance,
    }
    json.dumps(banded.to_dict(), allow_nan=False)


def test_a_lower_reference_states_its_basis_like_any_input() -> None:
    with pytest.raises(ValueError, match="provenance"):
        _compare(
            household_lower_reference=dataclasses.replace(_floor(), provenance=" ")
        )
    with pytest.raises(ValueError, match="positive"):
        _compare(household_lower_reference=_floor(0.0))
    stale = _floor(stock_date="2021-12-31")
    with pytest.raises(llc.ComparisonRefusedError) as refused:
        _compare(household_lower_reference=stale)
    assert (refused.value.input_name, refused.value.field_name) == (
        "illustrative.lower_reference",
        "stock_date",
    )
    adjustment = llc.Adjustment(
        "illustrative.lower_reference", "stock_date", 1.0, "illustrative choice"
    )
    out = _compare(household_lower_reference=stale, adjustments=[adjustment])
    assert "mixed_vintages" in out.flag_codes()
    clash = llc.LowerReference(llc.Figure(E44N, 500.0, _uk()), "illustrative")
    with pytest.raises(ValueError, match="Two inputs are named"):
        _compare(household_lower_reference=clash)


def test_the_comparison_is_illustrative_and_pure() -> None:
    assert ILLUSTRATIVE
    first = _compare(landlord_coverage=_coverage(0.5)).to_dict()
    second = _compare(landlord_coverage=_coverage(0.5)).to_dict()
    assert first == second
    assert not math.isnan(first["routes"]["route_b_rescale"])
