"""The shared pool core: years, shares, totals, scales and ids (microcosm#1765)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from microcosm.build.source_pool import (
    SOURCE_YEAR_COLUMN,
    PoolIdRule,
    anchor_total,
    globalize_unit_ids,
    newest_years,
    require_unique_years,
    resolve_shares,
    shares_by_count,
    year_scale,
)

# A field rule like the UK's: ordinal k adds k x 10**8 to every id.
_RADIX = 10**8


def _mint(ids: np.ndarray, ordinal: int) -> np.ndarray:
    return np.asarray(ids, dtype=np.int64) + ordinal * _RADIX


_FIELD_RULE = PoolIdRule.field(_mint, 10)


def test_require_unique_years_names_the_duplicates_only() -> None:
    require_unique_years([2022, 2023, 2024], label="FRS")
    with pytest.raises(ValueError, match=r"FRS source years must be unique; .*2023"):
        require_unique_years([2023, 2024, 2023], label="FRS")


def test_resolve_shares_equal_when_none_declared() -> None:
    assert resolve_shares([None], label="X") == (1.0,)
    assert resolve_shares([None, None, None], label="X") == (1 / 3, 1 / 3, 1 / 3)


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        ([0.5, None], "Either all X sources declare share or none do."),
        ([0.5, -0.5, 1.0], "X source shares must be positive."),
        ([0.5, 0.25], "X source shares must sum to 1"),
        ([], "needs at least one source year"),
    ],
)
def test_resolve_shares_refusals(declared: list[float | None], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_shares(declared, label="X")


def test_shares_by_count_are_proportional() -> None:
    assert shares_by_count([1, 1, 2]) == (0.25, 0.25, 0.5)
    with pytest.raises(ValueError):
        shares_by_count([0, 0])
    with pytest.raises(ValueError):
        shares_by_count([3, -1])


def test_anchor_total_reads_the_anchor_or_the_first_year() -> None:
    assert anchor_total([2024, 2023], [10.0, 20.0], None, label="X") == 10.0
    assert anchor_total([2023, 2024, 2025], [1.0, 2.0, 3.0], 2024, label="X") == 2.0
    with pytest.raises(ValueError, match="not among source years: 2023, 2025"):
        anchor_total([2023, 2025], [1.0, 2.0], 2024, label="X")
    with pytest.raises(ValueError, match="appears more than once"):
        anchor_total([2024, 2024], [1.0, 2.0], 2024, label="X")


def test_a_one_year_pool_scales_by_exactly_one() -> None:
    raw = 66_543_210.123456
    assert year_scale(anchor_total([2024], [raw], 2024, label="X"), 1.0, raw) == 1.0
    assert year_scale(5.0, 0.5, 0.0) == 0.0


@given(
    totals=st.lists(
        st.floats(min_value=1.0, max_value=1e9, allow_nan=False), min_size=1, max_size=5
    ),
    anchor=st.integers(min_value=0, max_value=4),
)
def test_scaled_years_hold_their_share_of_the_anchor_total(
    totals: list[float], anchor: int
) -> None:
    years = [2020 + index for index in range(len(totals))]
    anchor_year = years[min(anchor, len(years) - 1)]
    shares = resolve_shares([None] * len(years), label="X")
    target = anchor_total(years, totals, anchor_year, label="X")

    pooled = [
        raw * year_scale(target, share, raw)
        for raw, share in zip(totals, shares, strict=True)
    ]

    assert sum(pooled) == pytest.approx(target, rel=1e-12)
    for value in pooled:
        assert value == pytest.approx(target / len(years), rel=1e-12)


def test_newest_years_takes_the_newest_oldest_first() -> None:
    assert newest_years([2024, 2022, 2023], 2) == (2023, 2024)
    with pytest.raises(ValueError, match="at least one survey year, got 0"):
        newest_years([2024], 0, unit="survey year")
    with pytest.raises(ValueError, match="Cannot pool the 3 newest income years"):
        newest_years([2023, 2024], 3, unit="income year")
    with pytest.raises(ValueError, match="must be unique"):
        newest_years([2024, 2024], 1)


def test_renumbering_numbers_each_year_after_the_ones_before() -> None:
    rule = PoolIdRule.renumber()

    first, offset = rule.numbering(pd.Series([7, 3, 3, 9]), offset=0)
    second, end = rule.numbering([3, 1], offset=offset)

    assert first == {3: 1, 7: 2, 9: 3}
    assert second == {1: 4, 3: 5}
    assert end == 5
    # The same raw id in two years takes two pooled ids.
    assert first[3] != second[3]


@pytest.mark.parametrize("years", [(2024,), (2023, 2024), (2022, 2023, 2024)])
def test_a_field_rule_keeps_the_anchor_and_mints_older_years(
    years: tuple[int, ...],
) -> None:
    anchor_year = max(years)
    # Every year reuses the same raw ids on purpose.
    raw = np.array([11, 12, 40], dtype=np.int64)

    pooled = {
        year: _FIELD_RULE.pooled_ids(raw, year=year, anchor_year=anchor_year)
        for year in years
    }

    assert np.array_equal(pooled[anchor_year], raw)
    every = np.concatenate(list(pooled.values()))
    assert len(np.unique(every)) == len(every)
    for year, ids in pooled.items():
        assert np.array_equal(ids // _RADIX, np.full(3, anchor_year - year))
        assert np.array_equal(ids % _RADIX, raw)


def test_a_field_rule_refuses_newer_years_and_years_past_its_bound() -> None:
    with pytest.raises(ValueError, match="newer than the anchor year 2024"):
        _FIELD_RULE.ordinal(2025, anchor_year=2024)
    with pytest.raises(ValueError, match="holds at most 9"):
        _FIELD_RULE.ordinal(2014, anchor_year=2024)
    assert _FIELD_RULE.ordinal(2015, anchor_year=2024) == 9


def test_rule_modes_refuse_each_others_steps() -> None:
    with pytest.raises(ValueError, match="Only a field pool-id rule"):
        PoolIdRule.renumber().ordinal(2023, anchor_year=2024)
    with pytest.raises(ValueError, match="Only a renumbering pool-id rule"):
        _FIELD_RULE.numbering([1], offset=0)
    with pytest.raises(ValueError, match="bound of at least 2"):
        PoolIdRule.field(_mint, 1)
    with pytest.raises(TypeError):
        PoolIdRule.field(None, 10)  # type: ignore[arg-type]


def test_globalize_unit_ids_numbers_units_across_years() -> None:
    table = pd.DataFrame(
        {
            SOURCE_YEAR_COLUMN: [2024, 2024, 2023, 2023, 2023],
            "unit": [5.0, np.nan, 5.0, 2.0, 2.0],
        }
    )

    result = globalize_unit_ids(table, "unit")

    # (2023, 2) -> 1, (2023, 5) -> 2, (2024, 5) -> 3; a missing id stays missing.
    assert result["unit"].tolist()[:1] == [3]
    assert pd.isna(result["unit"].iloc[1])
    assert result["unit"].tolist()[2:] == [2, 1, 1]
    assert globalize_unit_ids(table, "absent") is table


@given(
    sizes=st.lists(st.integers(min_value=1, max_value=6), min_size=1, max_size=3),
)
def test_field_ids_are_unique_for_any_pool(sizes: list[int]) -> None:
    years = list(range(2024 - len(sizes) + 1, 2025))
    # Raw ids 1..n repeat in every year.
    pooled = [
        _FIELD_RULE.pooled_ids(
            np.arange(1, size + 1, dtype=np.int64), year=year, anchor_year=2024
        )
        for year, size in zip(years, sizes, strict=True)
    ]
    every = np.concatenate(pooled)
    assert len(np.unique(every)) == len(every)
    assert np.array_equal(pooled[-1], np.arange(1, sizes[-1] + 1))
