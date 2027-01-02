"""Per-record aging of pooled survey years (microcosm#1765)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from microcosm.calibrate.record_aging import (
    KeyedSeries,
    RecordAgingDeclaration,
    age_records,
)
from microcosm.calibrate.static_aging import SeriesProjection

_SERIES = SeriesProjection(
    totals={"national_wages": {2022: 900.0, 2023: 950.0, 2024: 1000.0}},
    indices={
        "earnings": {2022: 100.0, 2023: 104.0, 2024: 110.0, 2025: 113.3},
        "prices": {2022: 120.0, 2023: 126.0, 2024: 130.0},
        "social_rent": {2022: 50.0, 2023: 53.5, 2024: 57.0},
        "private_rent": {2022: 80.0, 2023: 87.0, 2024: 95.0},
    },
)

_DECLARATION = RecordAgingDeclaration(
    series=_SERIES,
    column_series={
        "wages": "earnings",
        "childcare": "prices",
        "rent": KeyedSeries(
            "tenure", {"social": "social_rent", "private": "private_rent"}
        ),
    },
    exempt=frozenset({"person_id", "age", "hours", "tenure", "is_carer"}),
)


def _table(years: list[int]) -> pd.DataFrame:
    n = len(years)
    return pd.DataFrame(
        {
            "person_id": np.arange(1, n + 1, dtype=np.int64),
            "age": np.full(n, 40, dtype=np.int64),
            "hours": np.linspace(10.0, 40.0, n),
            "wages": np.linspace(-500.0, 25_000.0, n),
            "childcare": np.where(np.arange(n) % 2 == 0, 0.0, 30.0),
            "rent": np.full(n, 100.0),
            "tenure": np.where(np.arange(n) % 2 == 0, "social", "private"),
            "is_carer": np.arange(n) % 3 == 0,
        }
    )


@pytest.mark.parametrize(
    "years",
    [[2024, 2024, 2024], [2023, 2024, 2023, 2024], [2022, 2023, 2024, 2022, 2023]],
)
def test_each_money_column_ages_by_its_series_ratio(years: list[int]) -> None:
    table = _table(years)

    aged, receipt = age_records(
        table, years=np.array(years), to_year=2024, declaration=_DECLARATION
    )

    for position, year in enumerate(years):
        row, out = table.iloc[position], aged.iloc[position]
        earnings = _SERIES.value("earnings", 2024) / _SERIES.value("earnings", year)
        prices = _SERIES.value("prices", 2024) / _SERIES.value("prices", year)
        rent_series = f"{row['tenure']}_rent"
        rent = _SERIES.value(rent_series, 2024) / _SERIES.value(rent_series, year)
        assert out["wages"] == row["wages"] * earnings
        assert out["childcare"] == row["childcare"] * prices
        assert out["rent"] == row["rent"] * rent
        # Exempt columns never move.
        for column in ("person_id", "age", "hours", "tenure", "is_carer"):
            assert out[column] == row[column]
    assert receipt.to_year == 2024
    assert receipt.years == tuple(sorted(set(years)))
    assert set(receipt.factors) <= {"earnings", "prices", "social_rent", "private_rent"}
    assert 2024 not in {year for by in receipt.factors.values() for year in by}


def test_rows_in_the_target_year_stay_bit_identical() -> None:
    years = [2022, 2024, 2023, 2024]
    table = _table(years)

    aged, _receipt = age_records(
        table, years=np.array(years), to_year=2024, declaration=_DECLARATION
    )

    anchor = np.array(years) == 2024
    pd.testing.assert_frame_equal(
        aged.loc[anchor].reset_index(drop=True),
        table.loc[anchor].reset_index(drop=True),
        check_exact=True,
    )
    assert list(aged.columns) == list(table.columns)
    assert dict(aged.dtypes) == dict(table.dtypes)


def test_the_aged_table_shares_the_columns_it_does_not_age() -> None:
    years = [2022, 2023, 2024]
    table = _table(years)
    before = table.copy(deep=True)

    aged, _receipt = age_records(
        table, years=np.array(years), to_year=2024, declaration=_DECLARATION
    )

    unaged = [
        column
        for column in table.columns
        if column not in _DECLARATION.column_series
        and isinstance(table[column].dtype, np.dtype)
    ]
    assert unaged == ["person_id", "age", "hours", "is_carer"]
    for column in unaged:
        assert np.shares_memory(aged[column].to_numpy(), table[column].to_numpy())
    pd.testing.assert_frame_equal(table, before, check_exact=True)


def test_a_table_wholly_in_the_target_year_comes_back_unchanged() -> None:
    table = _table([2024, 2024])

    aged, receipt = age_records(
        table, years=np.array([2024, 2024]), to_year=2024, declaration=_DECLARATION
    )

    assert aged is table
    assert receipt.factors == {}
    assert receipt.years == (2024,)


def test_a_row_newer_than_the_target_ages_down() -> None:
    table = _table([2025]).drop(columns=["childcare", "rent", "tenure"])
    declaration = RecordAgingDeclaration(
        series=_SERIES,
        column_series={"wages": "earnings"},
        exempt=frozenset({"person_id", "age", "hours", "is_carer"}),
    )

    aged, receipt = age_records(
        table, years=np.array([2025]), to_year=2024, declaration=declaration
    )

    assert receipt.factors["earnings"][2025] == pytest.approx(110.0 / 113.3)
    assert aged["wages"].iloc[0] == table["wages"].iloc[0] * (110.0 / 113.3)


def test_zeros_and_signs_are_kept() -> None:
    years = [2022, 2023, 2022]
    table = _table(years)
    table["wages"] = [-200.0, 0.0, 300.0]

    aged, _receipt = age_records(
        table, years=np.array(years), to_year=2024, declaration=_DECLARATION
    )

    assert aged["wages"].iloc[0] < 0.0
    assert aged["wages"].iloc[1] == 0.0
    assert aged["wages"].iloc[2] > 300.0


def test_an_undeclared_column_is_refused() -> None:
    table = _table([2023]).assign(pension=5.0)

    with pytest.raises(ValueError, match=r"\['pension'\] are neither aged nor exempt"):
        age_records(
            table, years=np.array([2023]), to_year=2024, declaration=_DECLARATION
        )


def test_a_national_total_is_refused() -> None:
    with pytest.raises(ValueError, match="national totals"):
        RecordAgingDeclaration(
            series=_SERIES,
            column_series={"wages": "national_wages"},
            exempt=frozenset(),
        )


def test_declaration_refusals() -> None:
    with pytest.raises(ValueError, match="not among the declaration's indices"):
        RecordAgingDeclaration(series=_SERIES, column_series={"wages": "nowhere"})
    with pytest.raises(ValueError, match="both aged and exempt"):
        RecordAgingDeclaration(
            series=_SERIES,
            column_series={"wages": "earnings"},
            exempt=frozenset({"wages"}),
        )
    with pytest.raises(ValueError, match="cannot themselves be aged"):
        RecordAgingDeclaration(
            series=_SERIES,
            column_series={
                "rent": KeyedSeries("tenure", {"social": "social_rent"}),
                "tenure": "prices",
            },
        )


def test_a_year_the_series_lacks_is_refused() -> None:
    table = _table([2021])

    with pytest.raises(ValueError, match="has no value for 2021 or 2024"):
        age_records(
            table, years=np.array([2021]), to_year=2024, declaration=_DECLARATION
        )


def test_an_unmapped_key_is_refused_by_its_label() -> None:
    table = _table([2023, 2023])
    table["tenure"] = ["social", "owner"]

    with pytest.raises(ValueError, match=r"\['owner'\] of 'tenure' map to no series"):
        age_records(
            table, years=np.array([2023, 2023]), to_year=2024, declaration=_DECLARATION
        )


def test_years_must_align_with_rows() -> None:
    with pytest.raises(ValueError, match="one year per row"):
        age_records(
            _table([2023, 2024]),
            years=np.array([2023]),
            to_year=2024,
            declaration=_DECLARATION,
        )


def test_an_integer_money_column_becomes_float_only_when_rows_age() -> None:
    declaration = RecordAgingDeclaration(
        series=_SERIES,
        column_series={"wages": "earnings"},
        exempt=frozenset({"person_id"}),
    )
    table = pd.DataFrame({"person_id": [1, 2], "wages": np.array([100, 200])})

    same, _ = age_records(
        table, years=np.array([2024, 2024]), to_year=2024, declaration=declaration
    )
    moved, _ = age_records(
        table, years=np.array([2023, 2024]), to_year=2024, declaration=declaration
    )

    assert same["wages"].dtype == table["wages"].dtype
    assert moved["wages"].tolist() == [100 * 110.0 / 104.0, 200.0]


def test_the_receipt_is_json_ready_and_holds_no_counts() -> None:
    years = [2022, 2023]
    _aged, receipt = age_records(
        _table(years), years=np.array(years), to_year=2024, declaration=_DECLARATION
    )

    data = receipt.as_dict()

    assert set(data) == {"to_year", "years", "column_series", "factors"}
    assert data["column_series"]["rent"] == {
        "private": "private_rent",
        "social": "social_rent",
    }
    assert data["factors"]["earnings"] == {"2022": 1.1, "2023": 110.0 / 104.0}


@given(
    wages=st.lists(
        st.floats(min_value=-1e7, max_value=1e7, allow_nan=False),
        min_size=1,
        max_size=8,
    ),
    year=st.sampled_from([2022, 2023, 2025]),
)
def test_aging_there_and_back_returns_the_input(wages: list[float], year: int) -> None:
    declaration = RecordAgingDeclaration(
        series=_SERIES,
        column_series={"wages": "earnings"},
        exempt=frozenset(),
    )
    table = pd.DataFrame({"wages": wages})
    there, _ = age_records(
        table, years=np.full(len(wages), year), to_year=2024, declaration=declaration
    )

    back, _ = age_records(
        there, years=np.full(len(wages), 2024), to_year=year, declaration=declaration
    )

    np.testing.assert_allclose(back["wages"], table["wages"], rtol=1e-12, atol=1e-9)
