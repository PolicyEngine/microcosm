"""The council tax carries, built from each authority's Band D and tax base
(microcosm#1521).

Every figure is synthetic and every code illustrative (E06900001 and
similar), except where a test checks the default code changes, or the
registers against the pinned feed (feed-gated: CI has no feed).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from microcosm.build.uk_runtime.chronicle_feed import load_uk_chronicle_feed
from microcosm.build.uk_runtime.council_tax_collection_check import (
    AFTER_REDUCTION,
    BEFORE_REDUCTION,
    CARRY_FACTS_COLUMNS,
    REDUCTION,
    UK_COUNCIL_TAX_CARRY_BASES,
    UK_COUNCIL_TAX_PUBLISHED_MEASURES,
    carry_facts_from_rows,
    carry_facts_table,
    load_council_tax_carry_facts,
    load_published_council_tax_totals,
    uk_council_tax_collection_check,
    uk_council_tax_year_carries,
    with_council_tax_after_reduction,
)
from microcosm.build.uk_runtime.ledger_fact_vendoring import (
    VENDORED_RESOURCE_KIND,
    feed_identity,
    vendor_row,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

ENGLAND_NET = "mhclg.council_tax.net_collectable_debit"
WALES_NET = "welshgov.council_tax.net_collectable_debit"
SCOTLAND_NET = "scotgov.council_tax.income_after_ctr"
SCOTLAND_REDUCTION = "scotgov.council_tax_reduction.reduction_in_liability"
_BASIS = {basis.measure: basis for basis in UK_COUNCIL_TAX_CARRY_BASES}
_LETTER = {
    ENGLAND_NET: "E",
    WALES_NET: "W",
    SCOTLAND_NET: "S",
    SCOTLAND_REDUCTION: "S",
}
_ENTITY = {"E": "E06", "W": "W06", "S": "S12"}
_SOURCE = "synthetic.illustrative.record_set"
_BAND_D = frozenset(basis.band_d for basis in UK_COUNCIL_TAX_CARRY_BASES)
#: How Chronicle stamps each concept the default bases read.
_PERIOD_TYPE = {
    **{
        concept: basis.base_period_type
        for basis in UK_COUNCIL_TAX_CARRY_BASES
        for concept in (basis.base, basis.base_less)
        if concept is not None
    },
    **dict.fromkeys(_BAND_D, "fiscal_year"),
}


def _code(letter: str, index: int) -> str:
    return f"{_ENTITY[letter]}9{index:05d}"


def _households(codes: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "local_authority_code": codes,
            "council_tax": 1_000.0,
            "council_tax_rebate": 100.0,
            "household_weight": 10.0,
        }
    )
    return with_council_tax_after_reduction(frame)


def _published(rows: list[tuple[str, str, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "authority_code": code,
                "measure": measure,
                "value": value,
                "source": _SOURCE,
                "year": year,
            }
            for code, measure, value, year in rows
        ]
    )


def _facts(rows: dict[tuple[str, str, int], float]) -> pd.DataFrame:
    """A carry-facts table from ``(concept, code, period) -> value``."""

    return carry_facts_table(
        pd.DataFrame(
            [
                {
                    "authority_code": code,
                    "measure": concept,
                    "value": value,
                    "source": _SOURCE,
                    "period": period,
                }
                for (concept, code, period), value in sorted(rows.items())
            ],
            columns=list(CARRY_FACTS_COLUMNS),
        )
    )


@dataclass(frozen=True)
class World:
    """Synthetic Band D and base facts for every year in ``years``, and a
    published total for each measure and authority."""

    years: tuple[int, ...]
    codes: dict[str, list[str]]
    facts: dict[tuple[str, str, int], float]
    totals: dict[tuple[str, str], float]

    def fact_table(self) -> pd.DataFrame:
        return _facts(self.facts)

    def published(self, year: int) -> pd.DataFrame:
        return _published(
            [
                (code, measure, value, year)
                for (measure, code), value in sorted(self.totals.items())
            ]
        )

    def scaled(self, scale: float, chosen: Callable[[str, int], bool]) -> World:
        return replace(
            self,
            facts={
                (concept, code, period): value * scale
                if chosen(concept, period)
                else value
                for (concept, code, period), value in self.facts.items()
            },
        )


_MONEY = st.floats(400.0, 4_000.0)
_STOCK = st.floats(50.0, 250_000.0)


@st.composite
def worlds(draw, years: int = 2) -> World:
    covered = tuple(
        sorted(
            draw(
                st.lists(
                    st.integers(2016, 2028),
                    min_size=years,
                    max_size=years,
                    unique=True,
                )
            )
        )
    )
    codes = {
        letter: [_code(letter, index + 1) for index in range(draw(st.integers(1, 4)))]
        for letter in "EWS"
    }
    reduction = _BASIS[SCOTLAND_REDUCTION]
    facts: dict[tuple[str, str, int], float] = {}
    for year in covered:
        for measure in (ENGLAND_NET, WALES_NET):
            basis = _BASIS[measure]
            for code in codes[_LETTER[measure]]:
                facts[(basis.band_d, code, year)] = draw(_MONEY)
                facts[(basis.base, code, year + basis.base_year_offset)] = draw(_STOCK)
        for code in codes["S"]:
            counted = year + reduction.base_year_offset
            before = draw(_STOCK)
            facts[(reduction.band_d, code, year)] = draw(_MONEY)
            facts[(reduction.base, code, counted)] = before
            facts[(reduction.base_less, code, counted)] = before * (
                1 - draw(st.floats(0.05, 0.6))
            )
    totals = {
        (measure, code): draw(st.floats(1e5, 1e9))
        for measure, letter in _LETTER.items()
        for code in codes[letter]
    }
    return World(covered, codes, facts, totals)


def _yield(world: World, measure: str, code: str, year: int) -> float:
    """Band D times the base, for bills of ``year``, read from the rule."""

    basis = _BASIS[measure]
    counted = year + basis.base_year_offset
    base = world.facts[(basis.base, code, counted)]
    if basis.base_less is not None:
        base -= world.facts[(basis.base_less, code, counted)]
    return world.facts[(basis.band_d, code, year)] * base


def _factors(world: World, published_year: int, fiscal_year: int) -> dict:
    carries = uk_council_tax_year_carries(
        world.fact_table(), world.published(published_year), fiscal_year=fiscal_year
    )
    return {carry.measure: dict(carry.factor) for carry in carries}


@settings(max_examples=60, deadline=None)
@given(world=worlds(), data=st.data())
def test_each_factor_is_the_change_in_band_d_times_base(world, data) -> None:
    published_year, fiscal_year = data.draw(st.permutations(world.years))
    carries = uk_council_tax_year_carries(
        world.fact_table(), world.published(published_year), fiscal_year=fiscal_year
    )
    assert {carry.measure for carry in carries} == set(_LETTER)
    for carry in carries:
        codes = world.codes[_LETTER[carry.measure]]
        assert carry.published_year == published_year
        assert set(carry.factor) == set(codes)
        for code in codes:
            expected = _yield(world, carry.measure, code, fiscal_year) / _yield(
                world, carry.measure, code, published_year
            )
            assert carry.factor[code] == pytest.approx(expected, rel=1e-12)


@settings(max_examples=30, deadline=None)
@given(world=worlds(), data=st.data())
def test_the_check_compares_each_carried_total_at_its_factor(world, data) -> None:
    published_year, fiscal_year = data.draw(st.permutations(world.years))
    published = world.published(published_year)
    carries = uk_council_tax_year_carries(
        world.fact_table(), published, fiscal_year=fiscal_year
    )
    codes = [code for letter in "EWS" for code in world.codes[letter]]
    check = uk_council_tax_collection_check(
        _households(codes),
        published,
        fiscal_year=fiscal_year,
        carries=carries,
        count_source_households=False,
    )
    rows = check.authorities.set_index(["measure", "authority_code"])
    for carry in carries:
        for code, factor in carry.factor.items():
            row = rows.loc[(carry.measure, code)]
            assert row["published_year"] == published_year
            assert row["carry_factor"] == pytest.approx(factor, rel=1e-12)
            assert row["published_total"] == pytest.approx(
                world.totals[(carry.measure, code)] * factor, rel=1e-12
            )
    assert {carry.reason for carry in carries} <= set(check.nations["carry_reason"])


@settings(max_examples=40, deadline=None)
@given(world=worlds(years=3))
def test_carries_chain_through_a_middle_year_and_reverse(world) -> None:
    first, middle, last = world.years
    direct = _factors(world, first, last)
    first_leg = _factors(world, first, middle)
    second_leg = _factors(world, middle, last)
    backward = _factors(world, last, first)
    for measure, by_code in direct.items():
        for code, factor in by_code.items():
            assert factor == pytest.approx(
                first_leg[measure][code] * second_leg[measure][code], rel=1e-9
            )
            assert backward[measure][code] == pytest.approx(1 / factor, rel=1e-9)


@settings(max_examples=40, deadline=None)
@given(world=worlds(), data=st.data(), scale=st.floats(0.25, 4.0))
def test_a_factor_moves_with_its_years_band_d_and_base_only(world, data, scale) -> None:
    published_year, fiscal_year = data.draw(st.permutations(world.years))
    counted = {
        (concept, published_year + basis.base_year_offset)
        for basis in UK_COUNCIL_TAX_CARRY_BASES
        for concept in (basis.base, basis.base_less)
        if concept is not None
    }
    baseline = _factors(world, published_year, fiscal_year)
    cases = (
        # Every Band D in both years: a common scale cancels.
        (lambda concept, period: concept in _BAND_D, 1.0),
        # The bills' year's Band D: every factor scales with it.
        (lambda concept, period: concept in _BAND_D and period == fiscal_year, scale),
        # The published year's bases, the count before and after a reduction
        # together: every factor scales inversely.
        (lambda concept, period: (concept, period) in counted, 1 / scale),
    )
    for chosen, moves in cases:
        moved = _factors(world.scaled(scale, chosen), published_year, fiscal_year)
        for measure, by_code in baseline.items():
            for code, factor in by_code.items():
                assert moved[measure][code] == pytest.approx(factor * moves, rel=1e-9)


@settings(max_examples=40, deadline=None)
@given(world=worlds(years=3), data=st.data())
def test_only_measures_unpublished_for_the_bills_year_are_carried(world, data) -> None:
    fiscal_year = data.draw(st.sampled_from(world.years))
    published_for = {
        measure: data.draw(st.sets(st.sampled_from(world.years))) for measure in _LETTER
    }
    assume(any(published_for.values()))
    published = _published(
        [
            (code, measure, world.totals[(measure, code)], year)
            for measure, years in published_for.items()
            for year in sorted(years)
            for code in world.codes[_LETTER[measure]]
        ]
    )
    carries = uk_council_tax_year_carries(
        world.fact_table(), published, fiscal_year=fiscal_year
    )
    assert {carry.measure for carry in carries} == {
        measure
        for measure, years in published_for.items()
        if years and fiscal_year not in years
    }
    for carry in carries:
        years = published_for[carry.measure]
        nearest = min(abs(year - fiscal_year) for year in years)
        assert carry.published_year == max(
            year for year in years if abs(year - fiscal_year) == nearest
        )
    # The check takes every carry built: none is refused as answering no gap.
    codes = [code for letter in "EWS" for code in world.codes[letter]]
    uk_council_tax_collection_check(
        _households(codes),
        published,
        fiscal_year=fiscal_year,
        carries=carries,
        count_source_households=False,
    )


# The fixed example: 2026-27 bills, with England and Wales published for
# 2025-26 and Scotland for 2024-25, as in the review of microcosm#2116.
_E, _W, _S = "E06900001", "W06900001", "S12900001"
_ENGLAND = _BASIS[ENGLAND_NET]
_WALES = _BASIS[WALES_NET]
_SCOTLAND = _BASIS[SCOTLAND_REDUCTION]


def _fixed_facts() -> dict[tuple[str, str, int], float]:
    return {
        (_ENGLAND.band_d, _E, 2025): 2_000.0,
        (_ENGLAND.band_d, _E, 2026): 2_100.0,
        (_ENGLAND.base, _E, 2025): 1_000.0,
        (_ENGLAND.base, _E, 2026): 1_010.0,
        (_WALES.band_d, _W, 2025): 1_900.0,
        (_WALES.band_d, _W, 2026): 2_000.0,
        (_WALES.base, _W, 2025): 500.0,
        (_WALES.base, _W, 2026): 505.0,
        (_SCOTLAND.band_d, _S, 2024): 1_400.0,
        (_SCOTLAND.band_d, _S, 2025): 1_500.0,
        (_SCOTLAND.band_d, _S, 2026): 1_600.0,
        # September 2023 and 2025 set the 2024-25 and 2026-27 taxes; the
        # September 2024 and 2026 counts are decoys no carry here reads.
        (_SCOTLAND.base, _S, 2023): 900.0,
        (_SCOTLAND.base, _S, 2025): 950.0,
        (_SCOTLAND.base_less, _S, 2023): 800.0,
        (_SCOTLAND.base_less, _S, 2025): 860.0,
        (_SCOTLAND.base, _S, 2024): 1.0,
        (_SCOTLAND.base_less, _S, 2024): 0.5,
        (_SCOTLAND.base, _S, 2026): 1e9,
        (_SCOTLAND.base_less, _S, 2026): 1e8,
    }


def _fixed_published() -> pd.DataFrame:
    return _published(
        [
            (_E, ENGLAND_NET, 2_500_000.0, 2025),
            (_W, WALES_NET, 1_100_000.0, 2025),
            (_S, SCOTLAND_NET, 1_300_000.0, 2024),
            (_S, SCOTLAND_REDUCTION, 120_000.0, 2024),
        ]
    )


def _fixed_carries(facts=None, published=None, **options) -> dict:
    carries = uk_council_tax_year_carries(
        _facts(_fixed_facts() if facts is None else facts),
        _fixed_published() if published is None else published,
        fiscal_year=2026,
        **options,
    )
    return {carry.measure: carry for carry in carries}


def test_each_years_base_is_the_count_its_tax_was_set_on() -> None:
    carries = _fixed_carries()
    assert {measure: carry.published_year for measure, carry in carries.items()} == {
        ENGLAND_NET: 2025,
        WALES_NET: 2025,
        SCOTLAND_NET: 2024,
        SCOTLAND_REDUCTION: 2024,
    }
    expected = {
        ENGLAND_NET: (2_100.0 * 1_010.0) / (2_000.0 * 1_000.0),
        WALES_NET: (2_000.0 * 505.0) / (1_900.0 * 500.0),
        SCOTLAND_NET: (1_600.0 * 860.0) / (1_400.0 * 800.0),
        SCOTLAND_REDUCTION: (1_600.0 * (950.0 - 860.0)) / (1_400.0 * (900.0 - 800.0)),
    }
    code_of = {ENGLAND_NET: _E, WALES_NET: _W, SCOTLAND_NET: _S, SCOTLAND_REDUCTION: _S}
    for measure, factor in expected.items():
        assert dict(carries[measure].factor) == {
            code_of[measure]: pytest.approx(factor, rel=1e-12)
        }
    # Without the September 2025 count no carry reaches 2026-27, decoys or not.
    facts = _fixed_facts()
    del facts[(_SCOTLAND.base_less, _S, 2025)]
    with pytest.raises(ValueError) as refused:
        _fixed_carries(facts)
    assert f"{_S} has no {_SCOTLAND.base_less} at 2025" in str(refused.value)


def test_the_reason_names_the_years_the_tables_and_a_crossed_basis() -> None:
    carries = _fixed_carries()
    england = carries[ENGLAND_NET].reason
    assert "2026-27 over 2025-26" in england
    assert _ENGLAND.source in england
    assert "before the council tax reduction" not in england
    wales = carries[WALES_NET].reason
    assert "before the council tax reduction" in wales
    assert "after the council tax reduction" in wales
    assert "at its 2025-26 level" in wales
    for measure in (SCOTLAND_NET, SCOTLAND_REDUCTION):
        assert "2026-27 over 2024-25" in carries[measure].reason
        assert "September before the year" in carries[measure].reason


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (
            lambda facts: facts.pop((_ENGLAND.band_d, _E, 2026)),
            [f"{_E} has no {_ENGLAND.band_d} at 2026"],
        ),
        (
            lambda facts: facts.update({(_SCOTLAND.base_less, _S, 2023): 900.0}),
            [f"{_S} has a Band D of 1400 and a base of 0 for 2024-25"],
        ),
        (
            lambda facts: (
                facts.pop((_WALES.base, _W, 2025)),
                facts.update({(_ENGLAND.base, _E, 2025): 0.0}),
            ),
            [
                f"{_W} has no {_WALES.base} at 2025",
                f"{_E} has a Band D of 2000 and a base of 0 for 2025-26",
            ],
        ),
    ],
)
def test_facts_that_cannot_carry_are_refused_all_at_once(change, named) -> None:
    facts = _fixed_facts()
    change(facts)
    with pytest.raises(ValueError, match="cannot carry every measure") as refused:
        _fixed_carries(facts)
    for problem in named:
        assert problem in str(refused.value)


def test_a_published_authority_with_no_facts_is_refused() -> None:
    published = pd.concat(
        [_fixed_published(), _published([("W06900002", WALES_NET, 9.0e5, 2025)])],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="W06900002 has no Band D or base for 2025-26"):
        _fixed_carries(published=published)


def test_the_default_code_changes_reach_the_facts() -> None:
    """MHCLG's levels table prints Barnsley under E08000038, Table 6a under
    E08000016; the carry names the code the check compares."""

    facts = {
        (_ENGLAND.band_d, "E08000038", 2025): 2_000.0,
        (_ENGLAND.band_d, "E08000038", 2026): 2_100.0,
        (_ENGLAND.base, "E08000038", 2025): 1_000.0,
        (_ENGLAND.base, "E08000038", 2026): 1_010.0,
    }
    published = _published([("E08000016", ENGLAND_NET, 2_500_000.0, 2025)])
    carries = _fixed_carries(facts, published)
    assert dict(carries[ENGLAND_NET].factor) == {
        "E08000016": pytest.approx(1.0605, rel=1e-12)
    }
    facts[(_ENGLAND.band_d, "E08000016", 2026)] = 2_100.0
    with pytest.raises(ValueError, match="print both codes of a code change"):
        _fixed_carries(facts, published)


def test_merged_authorities_carry_on_their_summed_yields() -> None:
    """Band D is a mean and does not add; Band D times the base does."""

    changes = {"E06900002": _E, "E06900003": _E}
    facts = {
        (_ENGLAND.band_d, "E06900002", 2025): 1_800.0,
        (_ENGLAND.base, "E06900002", 2025): 600.0,
        (_ENGLAND.band_d, "E06900003", 2025): 2_200.0,
        (_ENGLAND.base, "E06900003", 2025): 400.0,
        (_ENGLAND.band_d, _E, 2026): 2_100.0,
        (_ENGLAND.base, _E, 2026): 1_010.0,
    }
    published = _published(
        [
            ("E06900002", ENGLAND_NET, 1_200_000.0, 2025),
            ("E06900003", ENGLAND_NET, 900_000.0, 2025),
        ]
    )
    carries = _fixed_carries(facts, published, code_changes=changes)
    factor = (2_100.0 * 1_010.0) / (1_800.0 * 600.0 + 2_200.0 * 400.0)
    assert dict(carries[ENGLAND_NET].factor) == {_E: pytest.approx(factor, rel=1e-12)}
    check = uk_council_tax_collection_check(
        _households([_E]),
        published,
        fiscal_year=2026,
        carries=tuple(carries.values()),
        code_changes=changes,
        count_source_households=False,
    )
    row = check.authorities.set_index("authority_code").loc[_E]
    assert row["published_total"] == pytest.approx(2_100_000.0 * factor, rel=1e-12)


def test_a_chosen_published_year_must_be_published_and_needed() -> None:
    facts = _fixed_facts()
    facts.update({(_WALES.band_d, _W, 2024): 1_800.0, (_WALES.base, _W, 2024): 498.0})
    published = pd.concat(
        [_fixed_published(), _published([(_W, WALES_NET, 1_000_000.0, 2024)])],
        ignore_index=True,
    )
    nearest = _fixed_carries(facts, published)
    assert nearest[WALES_NET].published_year == 2025
    chosen = _fixed_carries(facts, published, published_years={WALES_NET: 2024})
    assert chosen[WALES_NET].published_year == 2024
    assert dict(chosen[WALES_NET].factor) == {
        _W: pytest.approx((2_000.0 * 505.0) / (1_800.0 * 498.0), rel=1e-12)
    }
    with pytest.raises(ValueError, match="cannot read 2023"):
        _fixed_carries(facts, published, published_years={WALES_NET: 2023})
    with pytest.raises(ValueError, match="no carry basis"):
        _fixed_carries(facts, published, published_years={"unknown.measure": 2025})
    bills_year = pd.concat(
        [published, _published([(_E, ENGLAND_NET, 2_600_000.0, 2026)])],
        ignore_index=True,
    )
    assert ENGLAND_NET not in _fixed_carries(facts, bills_year)
    with pytest.raises(ValueError, match="needs no carry"):
        _fixed_carries(facts, bills_year, published_years={ENGLAND_NET: 2025})


def test_the_default_bases_carry_each_registered_measure_once() -> None:
    nation_of = {
        measure.concept: measure.nation for measure in UK_COUNCIL_TAX_PUBLISHED_MEASURES
    }
    basis_of = {
        measure.concept: measure.basis for measure in UK_COUNCIL_TAX_PUBLISHED_MEASURES
    }
    assert sorted(_BASIS) == sorted(nation_of)
    assert len(_BASIS) == len(UK_COUNCIL_TAX_CARRY_BASES)
    # Each concept belongs to its measure's publisher.
    prefix = {"England": "mhclg.", "Wales": "welshgov.", "Scotland": "scotgov."}
    for basis in UK_COUNCIL_TAX_CARRY_BASES:
        for concept in (basis.band_d, basis.base, basis.base_less):
            if concept is not None:
                assert concept.startswith(prefix[nation_of[basis.measure]])
    # The two Scottish carries read one CTAXBASE count, in the September
    # before the year; England and Wales read the year's own return.
    assert _BASIS[SCOTLAND_NET].base == _BASIS[SCOTLAND_REDUCTION].base_less
    for measure in (SCOTLAND_NET, SCOTLAND_REDUCTION):
        assert (_BASIS[measure].base_period_type, _BASIS[measure].base_year_offset) == (
            "calendar_year",
            -1,
        )
    for measure in (ENGLAND_NET, WALES_NET):
        assert (_BASIS[measure].base_period_type, _BASIS[measure].base_year_offset) == (
            "fiscal_year",
            0,
        )
    # Only Wales's base crosses its measure's basis: CT1 deducts no council
    # tax reduction scheme.
    crossed = {
        basis.measure
        for basis in UK_COUNCIL_TAX_CARRY_BASES
        if basis.base_basis != basis_of[basis.measure]
    }
    assert crossed == {WALES_NET}
    assert _BASIS[WALES_NET].base_basis == BEFORE_REDUCTION
    assert _BASIS[SCOTLAND_REDUCTION].base_basis == REDUCTION
    assert _BASIS[ENGLAND_NET].base_basis == AFTER_REDUCTION


_EMPTY = pd.DataFrame(columns=list(CARRY_FACTS_COLUMNS))


@pytest.mark.parametrize(
    ("bases", "message"),
    [
        (
            (*UK_COUNCIL_TAX_CARRY_BASES, replace(_ENGLAND, measure="unknown.measure")),
            "not a registered measure",
        ),
        ((*UK_COUNCIL_TAX_CARRY_BASES, _ENGLAND), "two carry bases"),
        ((replace(_ENGLAND, base_basis="gross"),), "is not one of"),
        ((replace(_ENGLAND, base_period_type="month"),), "stamped by one of"),
        ((replace(_ENGLAND, base_year_offset=0.5),), "must be an integer"),
        ((replace(_ENGLAND, base=_ENGLAND.band_d),), "distinct, nonblank"),
        ((replace(_ENGLAND, source="  "),), "needs a source"),
        (
            (_SCOTLAND, replace(_WALES, base=_SCOTLAND.base)),
            "read scotgov.council_tax.band_d_equivalents two ways",
        ),
        ((object(),), "is a CarryBasis"),
    ],
)
def test_a_basis_register_refuses_what_it_cannot_read(bases, message) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        carry_facts_table(_EMPTY, bases=bases)


def _consumer_fact(
    code: str,
    concept: str,
    value: float,
    period: int,
    *,
    unit: str | None = None,
    aggregation: str | None = None,
    period_type: str | None = None,
    level: str = "local_authority",
    record_set: str = _SOURCE,
    dimensions: dict | None = None,
) -> dict:
    band_d = concept in _BAND_D
    return {
        "aggregate_fact_key": f"ledger.aggregate.{record_set}.{code}.{concept}.{period}",
        "semantic_fact_key": f"ledger.semantic.{code}.{concept}.{period}",
        "observed_measure": {
            "source_concept": concept,
            "source_measure_id": concept.rsplit(".", 1)[-1],
            "unit": unit or ("gbp" if band_d else "count"),
        },
        "aggregation": {"method": aggregation or ("mean" if band_d else "sum")},
        "entity": {"name": "dwelling", "role": "chargeable_dwelling"},
        "geography": {"id": code, "level": level, "vintage": "lad_2023"},
        "period": {
            "type": period_type or _PERIOD_TYPE.get(concept, "fiscal_year"),
            "value": period,
        },
        "period_coverage": {"start_date": None, "end_date": None, "basis": "fiscal"},
        "layout": {
            "record_set_id": record_set,
            "groupby_dimension": "synthetic.geography_row",
            "groupby_value_id": code.lower(),
            "table_record_kind": "total",
        },
        "dimensions": dimensions or {},
        "lineage": {"source_record_id": f"{record_set}.{code}"},
        "source": {"source_name": "synthetic"},
        "value": value,
        "illustrative": True,
    }


def _fixed_consumer_facts() -> list[dict]:
    facts = [
        _consumer_fact(code, concept, value, period)
        for (concept, code, period), value in sorted(_fixed_facts().items())
    ]
    # Left out: a nation row, a row split by band, and a concept no basis reads.
    facts.append(_consumer_fact("W92000004", _WALES.band_d, 1.0, 2026, level="country"))
    facts.append(_consumer_fact(_E, _ENGLAND.base, 1.0, 2026, dimensions={"band": "a"}))
    facts.append(
        _consumer_fact(_E, "mhclg.council_tax.amount_collected_in_year", 1.0, 2026)
    )
    return facts


def _core(table: pd.DataFrame) -> list[tuple]:
    return [
        (row.authority_code, row.measure, row.value, row.period)
        for row in table.itertuples()
    ]


def test_the_loader_reads_each_form(tmp_path: Path) -> None:
    expected = _core(_facts(_fixed_facts()))
    lines = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    lines.write_text(
        "".join(json.dumps(fact) + "\n" for fact in _fixed_consumer_facts())
    )
    assert _core(load_council_tax_carry_facts(lines)) == expected
    rows = [vendor_row(fact) for fact in _fixed_consumer_facts()]
    vendored = tmp_path / "synthetic_illustrative_vendored.json"
    vendored.write_text(
        json.dumps(
            {
                "kind": VENDORED_RESOURCE_KIND,
                "resource": vendored.name,
                "illustrative": True,
                "source_fact_feed": feed_identity(load_uk_chronicle_feed()),
                "row_count": len(rows),
                "rows": rows,
            }
        )
    )
    assert _core(load_council_tax_carry_facts(vendored)) == expected
    table = tmp_path / "synthetic_illustrative_carry_facts.csv"
    _facts(_fixed_facts()).to_csv(table, index=False)
    assert _core(load_council_tax_carry_facts(table)) == expected


@pytest.mark.parametrize(
    ("fact", "message"),
    [
        (
            _consumer_fact(_E, _ENGLAND.band_d, 2_000.0, 2025, unit="count"),
            "not a 'mean' in 'gbp'",
        ),
        (
            _consumer_fact(_S, _SCOTLAND.base, 900.0, 2023, period_type="fiscal_year"),
            "not by 'calendar_year'",
        ),
        (
            _consumer_fact(_W, _WALES.base, 500.0, 2025, aggregation="mean"),
            "not a 'sum' in 'count'",
        ),
    ],
)
def test_the_loader_refuses_a_fact_its_basis_cannot_read(
    tmp_path: Path, fact: dict, message: str
) -> None:
    path = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    path.write_text(json.dumps(fact) + "\n")
    with pytest.raises(ValueError, match=message):
        load_council_tax_carry_facts(path)


def test_the_loader_refuses_a_file_with_no_carry_fact(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_illustrative_consumer_facts.jsonl"
    path.write_text(
        json.dumps(
            _consumer_fact("W92000004", _WALES.band_d, 1.0, 2026, level="country")
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="hold no local-authority fact"):
        load_council_tax_carry_facts(path)


def test_a_figure_two_record_sets_restate_is_kept_once_if_they_agree() -> None:
    """Wales prints its 2026-27 Band D in the levels table, at full precision,
    and in the series, at six decimals."""

    levels = "synthetic.illustrative.levels"
    series = "synthetic.illustrative.series"

    def restated(levels_value: float, series_value: float) -> list[dict]:
        return [
            vendor_row(
                _consumer_fact(_W, _WALES.band_d, value, 2026, record_set=record_set)
            )
            for record_set, value in ((series, series_value), (levels, levels_value))
        ]

    table = carry_facts_from_rows(restated(2_000.0000004937, 2_000.000000))
    # The value of the record set whose name sorts first, naming both.
    assert _core(table) == [(_W, _WALES.band_d, 2_000.0000004937, 2026)]
    assert table.loc[0, "source"] == f"{levels},{series}"
    with pytest.raises(ValueError, match="restate carry facts differently") as refused:
        carry_facts_from_rows(restated(2_000.0, 2_000.01))
    assert levels in str(refused.value) and series in str(refused.value)


def _pinned_feed() -> Path:
    """The pinned consumer feed, or skip (the artifact is untracked)."""

    configured = os.environ.get("CHRONICLE_UK_FACTS")
    feed = (
        Path(configured)
        if configured
        else _TEST_PATHS.repository / ".codex-work/consumer_facts_uk.jsonl"
    )
    if feed.is_dir():
        feed = feed / "consumer_facts.jsonl"
    if not feed.is_file():
        pytest.skip("pinned UK Chronicle consumer feed is not present")
    return feed


def test_the_pinned_feed_carries_every_measure_to_2026_27() -> None:
    """The default bases read the pinned feed whole: each measure is carried
    to 2026-27 for every authority it is compared on. The factors' loose band
    catches a unit or a year read wrongly, not a real change."""

    feed = _pinned_feed()
    published = load_published_council_tax_totals(
        feed, expected_sha256=load_uk_chronicle_feed().facts_sha256
    )
    carries = {
        carry.measure: carry
        for carry in uk_council_tax_year_carries(
            load_council_tax_carry_facts(feed), published, fiscal_year=2026
        )
    }
    assert {measure: carry.published_year for measure, carry in carries.items()} == {
        ENGLAND_NET: 2025,
        WALES_NET: 2025,
        SCOTLAND_NET: 2024,
        SCOTLAND_REDUCTION: 2024,
    }
    assert {measure: len(carry.factor) for measure, carry in carries.items()} == {
        ENGLAND_NET: 296,
        WALES_NET: 22,
        SCOTLAND_NET: 32,
        SCOTLAND_REDUCTION: 32,
    }
    for carry in carries.values():
        assert all(0.5 < factor < 2.0 for factor in carry.factor.values())
