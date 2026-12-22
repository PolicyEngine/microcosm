import hashlib
import json
import math
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import asec_pool
from microcosm.build.us_runtime.asec_pool import (
    ASEC_PERSON_WEIGHT_COLUMN,
    AsecSource,
    build_pooled_asec_unit_frame,
    load_asec_h5_tables,
    pool_asec_sources,
)

pytest.importorskip("microunit")
pytest.importorskip("tables")


def _asec_person(
    year_household: int,
    line: int,
    *,
    spouse: int = 0,
    parent1: int = 0,
) -> dict:
    sex = 1 if line == 1 else 2
    relationship_recode = 2
    if line == 1:
        relationship_recode = 1 if spouse else 2
    elif spouse:
        relationship_recode = 3 if sex == 1 else 4
    elif parent1:
        relationship_recode = 5
    return {
        "PERIDNUM": f"{year_household}-{line}",
        "PH_SEQ": year_household,
        "P_SEQ": line,
        "A_LINENO": line,
        "PF_SEQ": 1,
        "A_AGE": 40 if line == 1 else 38 if spouse else 10,
        "A_SEX": sex,
        "A_MARITL": 1 if spouse else 7,
        "A_SPOUSE": spouse,
        "PEPAR1": parent1,
        "PEPAR2": 0,
        "SPM_ID": year_household,
        "A_EXPRRP": relationship_recode,
        "A_FNLWGT": 10_000,
    }


def _write_asec(
    path: Path,
    *,
    households: list[
        tuple[int, int] | tuple[int, int, int] | tuple[int, int, int, int]
    ],
    include_relationship_recode: bool = True,
    household_kinds: dict[int, int] | None = None,
    spm_missing_households: tuple[int, ...] = (),
) -> None:
    person_rows = []
    household_rows = []
    for household in households:
        if len(household) == 2:
            household_id, n_people = household
            household_weight = 10_000
            state_fips = 6
        elif len(household) == 3:
            household_id, n_people, household_weight = household
            state_fips = 6
        else:
            household_id, n_people, household_weight, state_fips = household
        household_rows.append(
            {
                "H_SEQ": household_id,
                "HSUP_WGT": household_weight,
                "GESTFIPS": state_fips,
                "H_TENURE": 1 + (household_id % 2),
                "HRHTYPE": (household_kinds or {}).get(household_id, 1),
            }
        )
        if n_people >= 2:
            person_rows.append(_asec_person(household_id, 1, spouse=2))
            person_rows.append(_asec_person(household_id, 2, spouse=1))
            for line in range(3, n_people + 1):
                person_rows.append(_asec_person(household_id, line, parent1=1))
        else:
            person_rows.append(_asec_person(household_id, 1))
    person = pd.DataFrame(person_rows)
    if spm_missing_households:
        person["SPM_ID"] = person["SPM_ID"].astype("float64")
        person.loc[person["PH_SEQ"].isin(spm_missing_households), "SPM_ID"] = np.nan
    if not include_relationship_recode:
        person = person.drop(columns=["A_EXPRRP"])
    person.to_hdf(path, key="person", mode="w")
    pd.DataFrame(household_rows).to_hdf(path, key="household", mode="a")


def test_pool_asec_sources_makes_households_unique_and_scales_person_population(
    tmp_path: Path,
) -> None:
    current = tmp_path / "asec_2024.h5"
    prior = tmp_path / "asec_2023.h5"
    _write_asec(current, households=[(1, 2), (2, 1)])
    _write_asec(
        prior,
        households=[(1, 2), (3, 2)],
        include_relationship_recode=False,
    )

    pooled = pool_asec_sources(
        [
            AsecSource(year=2024, path=current),
            AsecSource(year=2023, path=prior),
        ]
    )
    person = pooled.person

    assert person["source_household_id"].tolist() == [1, 1, 2, 1, 1, 3, 3]
    assert person.groupby("source_year")["PH_SEQ"].nunique().to_dict() == {
        2023: 2,
        2024: 2,
    }
    assert (
        person.groupby("source_year")["PH_SEQ"]
        .apply(set)
        .iloc[0]
        .isdisjoint(person.groupby("source_year")["PH_SEQ"].apply(set).iloc[1])
    )

    weighted_population = person.groupby("source_year")[ASEC_PERSON_WEIGHT_COLUMN].sum()
    assert weighted_population.loc[2024] == pytest.approx(150.0)
    assert weighted_population.loc[2023] == pytest.approx(150.0)
    assert pooled.metadata["weighted_person_population"] == pytest.approx(300.0)
    assert {
        item["relationship_recode_source"] for item in pooled.metadata["sources"]
    } == {"source:A_EXPRRP", "derived:line_spouse_parent"}
    assert {item["source_file"] for item in pooled.metadata["sources"]} == {
        "asec_2023.h5",
        "asec_2024.h5",
    }
    assert person.loc[person["source_year"] == 2024, "A_EXPRRP"].tolist() == [
        1,
        4,
        2,
    ]
    assert person.loc[person["source_year"] == 2023, "A_EXPRRP"].tolist() == [
        1,
        4,
        1,
        4,
    ]
    assert set(person.loc[person["source_year"] == 2024, "SPM_ID"]).isdisjoint(
        set(person.loc[person["source_year"] == 2023, "SPM_ID"])
    )

    # Spouse pointers are line numbers within household; they must not be
    # offset with globally unique household ids.
    assert person.loc[0, "A_SPOUSE"] == 2
    assert person.loc[1, "A_SPOUSE"] == 1


def test_pool_asec_sources_rejects_duplicate_source_years(tmp_path: Path) -> None:
    first = tmp_path / "asec_2023_a.h5"
    second = tmp_path / "asec_2023_b.h5"
    _write_asec(first, households=[(1, 1)])
    _write_asec(second, households=[(1, 1)])

    with pytest.raises(ValueError, match="duplicate year"):
        pool_asec_sources(
            [
                AsecSource(year=2023, path=first),
                AsecSource(year=2023, path=second),
            ]
        )


def test_build_pooled_asec_unit_frame_runs_unit_assignment_on_pooled_source(
    tmp_path: Path,
) -> None:
    current = tmp_path / "asec_2024.h5"
    prior = tmp_path / "asec_2023.h5"
    _write_asec(current, households=[(1, 2, 10_000, 6)])
    _write_asec(prior, households=[(1, 2, 10_000, 36)])

    frame, metadata = build_pooled_asec_unit_frame(
        [
            AsecSource(year=2024, path=current),
            AsecSource(year=2023, path=prior),
        ],
        target_year=2024,
    )

    assert frame.n("person") == 4
    assert frame.n("household") == 2
    assert frame.n("spm_unit") == 2
    assert frame.n("tax_unit") == 2
    assert set(frame.table("person")["source_year"]) == {2023, 2024}
    assert set(frame.table("tax_unit")["filing_status_input"]) == {"JOINT"}
    assert frame.weights_for("household").total == pytest.approx(100.0)
    assert metadata["anchor_year"] == 2024
    assert metadata["target_person_population"] == pytest.approx(200.0)
    assert metadata["weighted_person_population"] == pytest.approx(200.0)
    assert np.array_equal(frame.table("household")["household_id"], np.array([1, 2]))
    assert frame.table("household")["state_fips"].tolist() == [6, 36]
    assert frame.table("household")["H_TENURE"].tolist() == [2, 2]
    assert frame.table("household")["HRHTYPE"].tolist() == [1, 1]
    assert "state_fips" not in frame.table("person")
    assert "H_TENURE" not in frame.table("person")
    assert "HRHTYPE" not in frame.table("person")


def test_pool_preserves_native_group_quarters_through_unit_assignment(
    tmp_path: Path,
) -> None:
    current = tmp_path / "asec_2024.h5"
    prior = tmp_path / "asec_2023.h5"
    # Deliberately unsorted ids, repeated across years, and group quarters
    # with valid householders. Native ASEC GQ need not be one-person records.
    _write_asec(
        current,
        households=[(20, 1), (10, 3), (30, 1)],
        household_kinds={20: 6, 10: 9, 30: 10},
    )
    _write_asec(prior, households=[(10, 1)], household_kinds={10: 7})
    sources = [AsecSource(2024, current), AsecSource(2023, prior)]
    pooled = pool_asec_sources(sources, anchor_year=2024)
    assert pooled.person["HRHTYPE"].tolist() == [6, 9, 9, 9, 10, 7]

    frame, metadata = build_pooled_asec_unit_frame(sources, target_year=2024)
    assert frame.table("household")["HRHTYPE"].tolist() == [9, 6, 10, 7]
    assert "HRHTYPE" not in frame.table("person")
    assert (frame.weights_for("household").values > 0).all()
    assert frame.n("person") == 6
    assert metadata["weighted_person_population"] == pytest.approx(500)


@pytest.mark.parametrize("kind", [0, 11, 1.5, "unknown"])
def test_pool_rejects_invalid_native_household_type(tmp_path: Path, kind) -> None:
    source = tmp_path / "asec.h5"
    _write_asec(source, households=[(1, 1)], household_kinds={1: kind})
    with pytest.raises(ValueError, match="HRHTYPE"):
        pool_asec_sources([AsecSource(2024, source)])


@pytest.fixture
def raw_asec_source(monkeypatch, tmp_path):
    """Preserve the exact source dtype, including mixed object columns."""
    tables = {}
    monkeypatch.setattr(asec_pool, "load_asec_h5_tables", tables.__getitem__)

    def source(year, household_ids, kinds=None, *, person=None, weights=10_000):
        path = tmp_path / f"asec_{year}.h5"
        household = pd.DataFrame({"H_SEQ": household_ids, "HSUP_WGT": weights})
        if kinds is not None:
            household["HRHTYPE"] = kinds
        if person is None:
            person = pd.DataFrame(
                [_asec_person(hid, 1) for hid in household["H_SEQ"].unique()]
            )
        tables[path] = {"person": person, "household": household}
        return AsecSource(year, path)

    return source


class _ZeroConvertingFloat(np.float64):
    """A float64 subclass whose float() conversion reports zero."""

    def __float__(self) -> float:
        return 0.0


def test_pool_refuses_missing_household_id(raw_asec_source):
    source = raw_asec_source(2024, [17, np.nan])
    with pytest.raises(ValueError, match=r"2024.*H_SEQ.*1 missing.*rows \[1\]"):
        pool_asec_sources([source])


@pytest.mark.parametrize("kinds", [None, [1, 9, 9], [1, 1, 9], [1, 9, 1]])
def test_pool_refuses_repeated_household_id_regardless_of_hrhtype(
    raw_asec_source, kinds
):
    source = raw_asec_source(2024, [23, 17, 17], kinds)
    with pytest.raises(ValueError, match=r"2024.*H_SEQ.*2 rows.*repeated.*\[17\]"):
        pool_asec_sources([source])


def test_pool_refuses_repeated_household_id_outside_cap(raw_asec_source):
    source = raw_asec_source(2024, [17, 23, 23], [9, 1, 10])
    capped = AsecSource(source.year, source.path, max_households=1)
    with pytest.raises(ValueError, match=r"2024.*H_SEQ.*2 rows.*repeated.*\[23\]"):
        pool_asec_sources([capped])


@pytest.mark.parametrize(
    "bad", [np.nan, "unusable", np.inf, -np.inf, -1.5, True, np.bool_(False)]
)
def test_pool_refuses_invalid_household_weight(raw_asec_source, bad):
    source = raw_asec_source(2023, [17, 23], weights=[10_000, bad])
    with pytest.raises(ValueError, match=r"2023.*HSUP_WGT.*1 invalid.*23") as exc:
        pool_asec_sources([source])
    assert str(bad) in str(exc.value)


def test_pool_counts_bad_weights_before_cap_and_shows_five_examples(raw_asec_source):
    source = raw_asec_source(
        2024,
        [11, 12, 13, 14, 15, 16, 17],
        weights=[10_000, -1, -2, -3, -4, -5, -6],
        person=pd.DataFrame([_asec_person(11, 1)]),
    )
    capped = AsecSource(source.year, source.path, max_households=1)
    with pytest.raises(ValueError, match=r"2024.*HSUP_WGT.*6 invalid") as exc:
        pool_asec_sources([capped])
    assert all(f"-{n}" in str(exc.value) for n in range(1, 6))
    assert "-6" not in str(exc.value)


@pytest.mark.parametrize(
    "bad",
    [
        np.datetime64("1970-01-02", "ns"),
        np.timedelta64(1, "D"),
        np.array(True),
        np.array(5.0),
        1 + 0j,
        "-1e-400",
        b"-1",
        10**5000,
        "1_e_2",
        "1__2",
        b"_12_",
        "1_000",
        "\u0661\u0662",
        b"1\xff2",
        Decimal("-1e-400"),
        Decimal("sNaN"),
        _ZeroConvertingFloat(-1),
        _ZeroConvertingFloat(3),
    ],
    ids=[
        "date",
        "duration",
        "bool-array",
        "number-array",
        "complex",
        "negative-text-below-float-range",
        "negative-bytes",
        "int-too-large-to-print",
        "underscore-in-exponent",
        "double-underscore",
        "underscore-bytes",
        "digit-group-underscore",
        "non-ascii-digits",
        "non-ascii-bytes",
        "negative-decimal-below-float-range",
        "signaling-nan-decimal",
        "negative-float-subclass",
        "positive-float-subclass",
    ],
)
def test_pool_refuses_object_weights_that_are_not_nonnegative_numbers(
    raw_asec_source, bad
):
    weights = pd.Series([10_000, bad], dtype=object)
    source = raw_asec_source(2023, [17, 23], weights=weights)
    with pytest.raises(ValueError, match=r"2023.*HSUP_WGT.*1 invalid.*H_SEQ 23"):
        pool_asec_sources([source])


def test_pool_refuses_native_boolean_weight_column(raw_asec_source):
    source = raw_asec_source(2023, [17, 23], weights=pd.Series([True, False]))
    with pytest.raises(ValueError, match=r"2023.*HSUP_WGT.*2 invalid"):
        pool_asec_sources([source])


_WIDE_LONG_DOUBLE = bool(np.longdouble("-1e-400") < 0)


@pytest.mark.skipif(
    not _WIDE_LONG_DOUBLE, reason="this platform's long double has float64 range"
)
@pytest.mark.parametrize("as_object", [False, True], ids=["native", "object"])
def test_pool_refuses_long_double_negative_below_float_range(
    raw_asec_source, as_object
):
    raw = np.array([10_000, np.longdouble("-1e-400")], dtype=np.longdouble)
    try:
        weights = pd.Series(raw)
    except (TypeError, ValueError):
        pytest.skip("pandas cannot hold a long double column here")
    if as_object:
        weights = weights.astype(object)
    source = raw_asec_source(2024, [17, 23], weights=weights)
    with pytest.raises(ValueError, match=r"2024.*HSUP_WGT.*1 invalid.*H_SEQ 23"):
        pool_asec_sources([source])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # pandas' own text parser reads this as 10000; it is 12000.
        ("0.00000000000000012e20", 120.0),
        (b"0.00000000000000012e20", 120.0),
        ("0.30000000000000004", 0.30000000000000004 * 0.01),
        ("  12500 ", 125.0),
    ],
    ids=["long-mantissa", "long-mantissa-bytes", "shortest-repr", "padded"],
)
def test_pool_reads_text_weights_exactly(raw_asec_source, text, expected):
    weights = pd.Series([10_000, text], dtype=object)
    source = raw_asec_source(2024, [17, 23], weights=weights)
    pooled = pool_asec_sources([source])
    assert pooled.household_weights.values.tolist() == [100.0, expected]


def test_pool_refuses_tiny_negative_text_weight_outside_cap(raw_asec_source):
    source = raw_asec_source(
        2024,
        [17, 23],
        weights=pd.Series([10_000, "-1e-400"], dtype=object),
        person=pd.DataFrame([_asec_person(17, 1)]),
    )
    capped = AsecSource(source.year, source.path, max_households=1)
    with pytest.raises(ValueError, match=r"2024.*HSUP_WGT.*1 invalid.*H_SEQ 23"):
        pool_asec_sources([capped])


@pytest.mark.parametrize(
    "weights",
    [[-0.0, 12_500.0], pd.Series(["-0", "12500"], dtype=object)],
    ids=["float", "text"],
)
def test_pool_stores_negative_zero_weight_as_zero(raw_asec_source, weights):
    source = raw_asec_source(2024, [17, 23], weights=weights)
    pooled = pool_asec_sources([source])
    first = pooled.household_weights.values.tolist()[0]
    assert first == 0.0
    assert math.copysign(1.0, first) == 1.0


def test_pool_refuses_nan_household_id_in_nullable_float_column(raw_asec_source):
    ids = pd.Series([1.0, 0.0], dtype="Float64")
    # 0/0 is an IEEE NaN that a nullable float column need not mark missing.
    ids = ids / ids
    source = raw_asec_source(2024, ids, person=pd.DataFrame([_asec_person(1, 1)]))
    capped = AsecSource(source.year, source.path, max_households=1)
    with pytest.raises(ValueError, match=r"2024.*H_SEQ.*1 missing.*rows \[1\]"):
        pool_asec_sources([capped])


@pytest.mark.parametrize(
    "ids",
    [
        pd.Series([1, np.ma.masked], dtype=object),
        pd.Series([1, np.array(np.nan)], dtype=object),
        pd.Series([1, np.array([2, 3])], dtype=object),
        pd.Series([1, Decimal("NaN")], dtype=object),
        pd.Series([1, Decimal("sNaN")], dtype=object),
        pd.Series([1, None], dtype=object),
        pd.Series([1, pd.NA], dtype="Int64"),
    ],
    ids=[
        "masked",
        "zero-dimensional-nan-array",
        "array",
        "decimal-nan",
        "signaling-decimal-nan",
        "none",
        "nullable-integer-na",
    ],
)
def test_pool_refuses_unusable_household_id_outside_cap(raw_asec_source, ids):
    source = raw_asec_source(2024, ids, person=pd.DataFrame([_asec_person(1, 1)]))
    capped = AsecSource(source.year, source.path, max_households=1)
    with pytest.raises(ValueError, match=r"2024.*H_SEQ.*1 missing.*rows \[1\]"):
        pool_asec_sources([capped])


def test_pool_counts_missing_household_ids_before_cap_and_shows_five_rows(
    raw_asec_source,
):
    source = raw_asec_source(
        2024, [11] + [np.nan] * 6, person=pd.DataFrame([_asec_person(11, 1)])
    )
    capped = AsecSource(source.year, source.path, max_households=1)
    with pytest.raises(
        ValueError, match=r"2024.*H_SEQ.*6 missing.*rows \[1, 2, 3, 4, 5\]\)"
    ):
        pool_asec_sources([capped])


def test_pool_counts_repeated_household_ids_before_cap_and_shows_five(
    raw_asec_source,
):
    ids = [10] + [hid for hid in range(11, 17) for _ in range(2)]
    source = raw_asec_source(2024, ids, person=pd.DataFrame([_asec_person(10, 1)]))
    capped = AsecSource(source.year, source.path, max_households=1)
    with pytest.raises(
        ValueError,
        match=r"2024.*H_SEQ.*12 rows.*repeated.*\[11, 12, 13, 14, 15\]\)",
    ):
        pool_asec_sources([capped])


def test_pool_names_year_column_and_count_for_ids_too_large_to_print(
    raw_asec_source,
):
    huge = 10**5000
    source = raw_asec_source(
        2024,
        pd.Series([huge, huge], dtype=object),
        person=pd.DataFrame([_asec_person(1, 1)]),
    )
    with pytest.raises(ValueError, match=r"2024.*H_SEQ.*2 rows.*repeated") as exc:
        pool_asec_sources([source])
    # Bounded whatever sys.set_int_max_str_digits allows: the ID is shortened
    # or replaced, never printed in full.
    assert len(str(exc.value)) < 300


@pytest.mark.parametrize(
    "weights",
    [
        [0, 12_500],
        [0.0, 12_500.0],
        ["0", "12500"],
        [b"0", b"12500"],
        [Decimal("0"), Decimal("12500")],
        pd.Series([0, 12_500], dtype="Int64"),
    ],
)
def test_pool_keeps_zero_and_convertible_household_weights(raw_asec_source, weights):
    source = raw_asec_source(2024, [17, 23], weights=weights)
    pooled = pool_asec_sources([source])
    assert pooled.person["source_household_id"].tolist() == [17, 23]
    assert pooled.person[ASEC_PERSON_WEIGHT_COLUMN].tolist() == [0.0, 125.0]
    assert pooled.household_weights.values.tolist() == [0.0, 125.0]
    assert pooled.metadata["weighted_person_population"] == 125.0


def test_pool_reports_person_whose_household_is_absent(raw_asec_source):
    person = pd.DataFrame([_asec_person(17, 1), _asec_person(23, 1)])
    source = raw_asec_source(2024, [17], person=person)
    with pytest.raises(
        ValueError, match=r"household ids missing from household: \[23\]"
    ):
        pool_asec_sources([source])


@pytest.mark.parametrize("years", [(2023, 2024), (2024, 2023)])
def test_pool_without_hrhtype_keeps_it_absent(raw_asec_source, years):
    sources = [raw_asec_source(year, [17]) for year in years]
    assert "HRHTYPE" not in pool_asec_sources(sources).person
    frame, _ = build_pooled_asec_unit_frame(sources, target_year=2024)
    assert "HRHTYPE" not in frame.table("household")
    assert "HRHTYPE" not in frame.table("person")


def test_pool_refuses_duplicate_hrhtype_columns(raw_asec_source):
    source = raw_asec_source(2024, [17], [9])
    household = asec_pool.load_asec_h5_tables(source.path)["household"]
    household.insert(0, "HRHTYPE", 9, allow_duplicates=True)
    with pytest.raises(ValueError, match=r"2024.*duplicate.*HRHTYPE"):
        pool_asec_sources([source])


@pytest.mark.parametrize("years", [(2023, 2024), (2024, 2023)])
def test_pool_refuses_mixed_hrhtype_coverage(raw_asec_source, years):
    sources = [
        raw_asec_source(year, [17], [9] if year == 2024 else None) for year in years
    ]
    with pytest.raises(ValueError, match=r"HRHTYPE.*present.*2024.*absent.*2023"):
        pool_asec_sources(sources)


@pytest.mark.parametrize(
    "kinds",
    [
        [np.nan],
        [0],
        [11],
        [9.5],
        [np.nextafter(9.0, 10.0)],
        [True],
        ["9"],
        ["9.0"],
        ["9e0"],
        pd.Series([9], dtype="string"),
    ],
)
def test_pool_refuses_invalid_hrhtype_with_source_ids(raw_asec_source, kinds):
    source = raw_asec_source(2023, [107], kinds)
    with pytest.raises(ValueError, match=r"2023.*HRHTYPE.*H_SEQ.*\[107\]"):
        pool_asec_sources([source])


@pytest.mark.parametrize(
    "bad",
    [
        "1",
        True,
        np.bool_(True),
        Decimal(2),
        complex(2, 0),
        np.timedelta64(2, "ns"),
        pd.Timestamp(2),
    ],
)
def test_pool_refuses_mixed_object_hrhtype(raw_asec_source, bad):
    source = raw_asec_source(2023, [107, 112], pd.Series([9, bad], dtype=object))
    with pytest.raises(ValueError, match=r"2023.*HRHTYPE.*H_SEQ.*\[107, 112\]") as exc:
        pool_asec_sources([source])
    assert "dtype object" in str(exc.value)
    assert f"type {type(bad).__name__}" in str(exc.value)
    assert repr(bad) not in str(exc.value)


def test_pool_reports_at_most_five_invalid_hrhtype_ids(raw_asec_source):
    source = raw_asec_source(2024, [11, 12, 13, 14, 15, 16], [0] * 6)
    with pytest.raises(
        ValueError, match=r"2024.*HRHTYPE.*H_SEQ.*\[11, 12, 13, 14, 15\]"
    ):
        pool_asec_sources([source])


def test_pool_accepts_whole_float_hrhtype_as_int64(raw_asec_source):
    source = raw_asec_source(2024, [17], [9.0])
    kinds = pool_asec_sources([source]).person["HRHTYPE"]
    assert kinds.dtype == np.dtype("int64")
    assert kinds.tolist() == [9]


@pytest.mark.parametrize("dtype", ["Int64", "uint8", "float64", "object"])
def test_pool_normalizes_hrhtype_storage_to_int64(raw_asec_source, dtype):
    source = raw_asec_source(2024, [17, 23], pd.Series([1, 10], dtype=dtype))
    kinds = pool_asec_sources([source]).person["HRHTYPE"]
    assert kinds.dtype == np.dtype("int64")
    assert kinds.tolist() == [1, 10]


def test_pool_normalizes_mixed_year_hrhtype_storage_to_int64(raw_asec_source):
    sources = [
        raw_asec_source(2022, [17, 23], pd.Series([9, 2], dtype="Int64")),
        raw_asec_source(2023, [17, 23], pd.Series([3, 8], dtype="uint8")),
        raw_asec_source(2024, [17, 23], [1.0, 10.0]),
    ]
    kinds = pool_asec_sources(sources).person["HRHTYPE"]
    assert kinds.dtype == np.dtype("int64")
    assert kinds.tolist() == [9, 2, 3, 8, 1, 10]


@pytest.mark.parametrize("kinds", [pd.Series([9, pd.NA], dtype="Int64"), [9, np.nan]])
def test_pool_refuses_missing_hrhtype_codes(raw_asec_source, kinds):
    source = raw_asec_source(2024, [17, 23], kinds)
    with pytest.raises(
        ValueError, match=r"2024.*HRHTYPE requires.*codes.*H_SEQ.*\[23\]"
    ):
        pool_asec_sources([source])


def test_pool_checks_hrhtype_even_without_people(raw_asec_source):
    source = raw_asec_source(
        2024, [17, 23], [9, 11], person=pd.DataFrame([_asec_person(17, 1)])
    )
    with pytest.raises(ValueError, match=r"2024.*HRHTYPE.*H_SEQ.*\[23\]"):
        pool_asec_sources([source])


def test_pool_accepts_valid_hrhtype_for_household_without_people(raw_asec_source):
    source = raw_asec_source(
        2024, [17, 23], [1, 9], person=pd.DataFrame([_asec_person(17, 1)])
    )
    pooled = pool_asec_sources([source])
    assert pooled.metadata["sources"][0]["raw_household_rows"] == 2
    assert pooled.person["HRHTYPE"].tolist() == [1]
    assert pooled.household_weights.values.tolist() == [100.0]
    assert pooled.metadata["weighted_person_population"] == 100.0


def test_pool_reports_invalid_hrhtype_before_missing_household(raw_asec_source):
    person = pd.DataFrame([_asec_person(17, 1), _asec_person(23, 1)])
    source = raw_asec_source(2024, [17], [11], person=person)
    with pytest.raises(
        ValueError, match=r"2024.*HRHTYPE requires.*codes.*H_SEQ.*\[17\]"
    ):
        pool_asec_sources([source])


@pytest.mark.parametrize("kinds", [None, [9]])
@pytest.mark.parametrize("person_kind", [1, None])
def test_pool_refuses_person_hrhtype(raw_asec_source, kinds, person_kind):
    person = pd.DataFrame([_asec_person(17, 1)]).assign(HRHTYPE=person_kind)
    source = raw_asec_source(2024, [17], kinds, person=person)
    with pytest.raises(ValueError, match=r"2024.*person.*HRHTYPE"):
        pool_asec_sources([source])


def test_pool_maps_hrhtype_only_for_households_kept_by_the_cap(tmp_path: Path):
    sources = []
    for year, kinds in [(2023, {3: 1, 1: 4}), (2024, {3: 9, 1: 10})]:
        path = tmp_path / f"asec_{year}.h5"
        _write_asec(
            path, households=[(3, 2), (1, 1), (2, 1)], household_kinds={**kinds, 2: 11}
        )
        sources.append(AsecSource(year, path, max_households=2))

    person = pool_asec_sources(sources).person
    assert list(
        person[["source_year", "source_household_id", "HRHTYPE"]].itertuples(
            index=False
        )
    ) == [
        (2023, 3, 1),
        (2023, 3, 1),
        (2023, 1, 4),
        (2024, 3, 9),
        (2024, 3, 9),
        (2024, 1, 10),
    ]

    frame, _ = build_pooled_asec_unit_frame(sources, target_year=2024)
    # Pooled IDs follow source order, then ascending H_SEQ within each year.
    assert frame.table("household")["HRHTYPE"].tolist() == [4, 1, 10, 9]
    assert "HRHTYPE" not in frame.table("person")


def test_build_pooled_asec_unit_frame_aligns_household_weights_by_remapped_id(
    tmp_path: Path,
) -> None:
    current = tmp_path / "asec_2024.h5"
    _write_asec(current, households=[(2, 1, 10_000), (1, 1, 40_000)])

    frame, metadata = build_pooled_asec_unit_frame(
        [AsecSource(year=2024, path=current)],
        target_year=2024,
    )

    assert metadata["target_person_population"] == pytest.approx(500.0)
    assert frame.table("household")["household_id"].tolist() == [1, 2]
    assert frame.weights_for("household").values.tolist() == [400.0, 100.0]


def test_build_pooled_asec_unit_frame_anchors_population_to_target_year(
    tmp_path: Path,
) -> None:
    current = tmp_path / "asec_2024.h5"
    prior = tmp_path / "asec_2023.h5"
    _write_asec(current, households=[(1, 2), (2, 1)])
    _write_asec(prior, households=[(1, 2), (3, 2)])

    _frame, metadata = build_pooled_asec_unit_frame(
        [
            AsecSource(year=2023, path=prior),
            AsecSource(year=2024, path=current),
        ],
        target_year=2024,
    )

    assert metadata["anchor_year"] == 2024
    assert metadata["target_person_population"] == pytest.approx(300.0)
    by_year = {
        item["year"]: item["weighted_person_population"] for item in metadata["sources"]
    }
    assert by_year == {2023: pytest.approx(150.0), 2024: pytest.approx(150.0)}


def test_load_asec_h5_tables_opens_source_read_only(tmp_path: Path) -> None:
    source = tmp_path / "asec_2024.h5"
    _write_asec(source, households=[(1, 2)])
    source.chmod(0o444)
    try:
        tables = load_asec_h5_tables(source)
    finally:
        source.chmod(0o644)

    assert set(tables) == {"person", "household"}
    assert len(tables["person"]) == 2


# --- Characterization pins (microcosm #1765) --------------------------------
#
# These digests were taken from the pooling code on main 6b87a0c28, before its
# year-pool core moved to the shared ``microcosm.build.source_pool``. The same
# pins hold after the move, which proves that the move changes no US output.
# A change that is meant to move US pooled outputs updates these pins in the
# same commit and says why.


def _canonical_scalar(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return f"{type(value).__name__}:{value!r}"


def _values_bytes(values: np.ndarray) -> bytes:
    if values.dtype.kind == "O":
        return json.dumps([_canonical_scalar(item) for item in values]).encode()
    return np.ascontiguousarray(values).tobytes()


def _table_digest(table: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([str(column) for column in table.columns]).encode())
    digest.update(json.dumps([str(dtype) for dtype in table.dtypes]).encode())
    digest.update(_values_bytes(table.index.to_numpy()))
    for position in range(table.shape[1]):
        digest.update(_values_bytes(table.iloc[:, position].to_numpy()))
    return digest.hexdigest()


def _json_digest(value: Mapping[str, Any]) -> str:
    text = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _weights_digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _frame_digest(frame: Any) -> str:
    digest = hashlib.sha256()
    for entity in frame.entities:
        digest.update(entity.encode())
        digest.update(_table_digest(frame.table(entity)).encode())
    for entity in frame.weighted_entities:
        weights = frame.weights_for(entity)
        digest.update(entity.encode())
        digest.update(str(weights.kind).encode())
        digest.update(_weights_digest(weights.values).encode())
    digest.update(_values_bytes(frame.strata.to_numpy()))
    return digest.hexdigest()


def test_group_quarters_hrhtype_preserves_capped_pool_and_unit_frame(tmp_path: Path):
    path = tmp_path / "asec_2024.h5"
    _write_asec(
        path,
        households=[(3, 2, 12_500), (1, 1, 20_000), (2, 3, 5_000)],
        household_kinds={3: 9, 1: 1},
    )
    sources = [AsecSource(2024, path, max_households=2)]
    pooled = pool_asec_sources(sources)
    frame, metadata = build_pooled_asec_unit_frame(sources, target_year=2024)
    assert pooled.person["HRHTYPE"].tolist() == [9, 9, 1]
    assert frame.table("household")["HRHTYPE"].tolist() == [1, 9]

    household = pd.read_hdf(path, key="household")
    household.drop(columns="HRHTYPE").to_hdf(path, key="household", mode="a")
    baseline = pool_asec_sources(sources)
    baseline_frame, baseline_metadata = build_pooled_asec_unit_frame(
        sources, target_year=2024
    )

    # The pooled person table includes each person's scaled weight.
    pd.testing.assert_frame_equal(
        pooled.person.drop(columns="HRHTYPE"), baseline.person, check_exact=True
    )
    assert pooled.household_weights.kind == baseline.household_weights.kind
    np.testing.assert_array_equal(
        pooled.household_weights.values, baseline.household_weights.values
    )
    assert pooled.metadata == baseline.metadata
    assert metadata == baseline_metadata
    assert frame.metadata == baseline_frame.metadata
    for entity in ("household", "person"):
        np.testing.assert_array_equal(
            frame.resolve_weights(entity).values,
            baseline_frame.resolve_weights(entity).values,
        )
    household = frame.table("household").drop(columns="HRHTYPE")
    pd.testing.assert_frame_equal(
        household, baseline_frame.table("household"), check_exact=True
    )
    without_type = frame.replace_tables(household=household)
    assert _frame_digest(without_type) == _frame_digest(baseline_frame)


def _characterization_inputs(
    tmp_path: Path, *, with_missing_spm: bool
) -> dict[int, Path]:
    paths = {year: tmp_path / f"asec_{year}.h5" for year in (2023, 2024, 2025)}
    _write_asec(
        paths[2023],
        households=[(3, 2, 12_500, 6), (1, 3, 20_000, 36), (7, 1, 5_000, 48)],
        include_relationship_recode=False,
        spm_missing_households=(7,) if with_missing_spm else (),
    )
    _write_asec(
        paths[2024],
        households=[(2, 1, 10_000, 6), (1, 2, 40_000, 36), (5, 3, 20_000, 6)],
    )
    _write_asec(
        paths[2025],
        households=[(4, 2, 30_000, 12), (9, 1, 7_500, 36)],
        spm_missing_households=(9,) if with_missing_spm else (),
    )
    return paths


def _characterization_case(
    tmp_path: Path, case: str
) -> tuple[list[AsecSource], int | None]:
    paths = _characterization_inputs(tmp_path, with_missing_spm=True)
    if case == "one_year":
        return [AsecSource(year=2024, path=paths[2024])], None
    if case == "two_years_first_anchor":
        return [
            AsecSource(year=2024, path=paths[2024]),
            AsecSource(year=2023, path=paths[2023]),
        ], None
    if case == "three_years_declared_shares_middle_anchor":
        return [
            AsecSource(year=2023, path=paths[2023], share=0.25),
            AsecSource(year=2024, path=paths[2024], share=0.5),
            AsecSource(year=2025, path=paths[2025], share=0.25),
        ], 2024
    if case == "three_years_max_households_newest_anchor":
        return [
            AsecSource(year=2023, path=paths[2023], max_households=2),
            AsecSource(year=2024, path=paths[2024]),
            AsecSource(year=2025, path=paths[2025]),
        ], 2025
    raise AssertionError(case)


#: case -> (person table, household weights, metadata) SHA-256 digests.
#: The person and unit-frame digests carry the household HRHTYPE column
#: (microcosm#880); without that column they are the digests main pinned.
_POOL_PINS: dict[str, tuple[str, str, str]] = {
    "one_year": (
        "3dd28f650f015a2bce781728f3a0185d2df4a845e3847ed3d2887e85afcfd02c",
        "a8c7ec1d3d8d58a6d675db3ec855924abbd382ebfb66183a4cfa2da1a28c6f63",
        "de95aaa57ccd801bcc3bafcec780ed60754b90ca81853989024dbec01d171a98",
    ),
    "two_years_first_anchor": (
        "68d1c2f2f6aaccaf2a5ea7493beaa6384c9c89d9b627936a1bb82d874b7b2711",
        "7767babdd4997ff2622b9ee675e621d71fe3d4cb4017bc4910e6411db1517c61",
        "92a0ffbb8455906e34ec838290da8cc2086f563ae41478649122575bf66d1c7e",
    ),
    "three_years_declared_shares_middle_anchor": (
        "4b2a5e2117bb76af5e2da5ad3fe90445c59fe87352028a3ae332ddde2c6e3312",
        "81ecca8f80fe738fd263eb02b42530107476076d00a4c759227b104162aac2a2",
        "c9e6d7f60dc051f91d191a870eaff2c20904fa2755c36dd3b87f07bc05f686b4",
    ),
    "three_years_max_households_newest_anchor": (
        "2053ff7fe4595ed393298e8ab30e5aef9ff17991c8a5c3e2be8ee843a39e9e5b",
        "400149d3d882a1928d689fdbd1858382508277aa7b283acbce56f3029bbb44b9",
        "13f77ab03fada60531138fa69094ecd82337d1a64d6a2c1e73c70fd031db8920",
    ),
}

#: (unit frame, metadata) SHA-256 digests of the 2023-2025 pool at 2024.
_UNIT_FRAME_PINS: tuple[str, str] = (
    "ca1213c7f8bf09244b9af16b06c900e6512a316fe13605d8d68b2b517d207e49",
    "d59baf01d4b39c1f50621f35cbdf61e3969e347ec96de2ac3bcc7f44869b0d17",
)

# Main's digests before the HRHTYPE carry (microcosm#880).
_PERSON_PINS_WITHOUT_HRHTYPE = {
    "one_year": "0278b890a6dc699a135276d645e7ed714ac692c499a45c8509abb57c24cb4dfd",
    "two_years_first_anchor": "43b9af6d48ca3b107cbefbc6c435c67b0339c224840cc0f586b6b651beaedbce",
    "three_years_declared_shares_middle_anchor": "2260d57a478e73f0d23d2bec6415ec150ed137306ecc80bd66f8e965ed75a10e",
    "three_years_max_households_newest_anchor": "09ad92af0295a4337861dce911d286654bdc1489d990dcbb84dbc451b623107d",
}
_UNIT_FRAME_PIN_WITHOUT_HRHTYPE = (
    "a9aac8dd7673f5abd8a7995bb1e48c15aad41ff9cc556f3b2756ebfd10080966"
)


@pytest.mark.parametrize(
    "case",
    [
        "one_year",
        "two_years_first_anchor",
        "three_years_declared_shares_middle_anchor",
        "three_years_max_households_newest_anchor",
    ],
)
def test_pool_asec_sources_output_is_pinned(tmp_path: Path, case: str) -> None:
    sources, anchor_year = _characterization_case(tmp_path, case)

    pooled = pool_asec_sources(sources, anchor_year=anchor_year)

    assert (
        _table_digest(pooled.person),
        _weights_digest(pooled.household_weights.values),
        _json_digest(pooled.metadata),
    ) == _POOL_PINS[case]
    assert (
        _table_digest(pooled.person.drop(columns="HRHTYPE"))
        == _PERSON_PINS_WITHOUT_HRHTYPE[case]
    )


def test_build_pooled_asec_unit_frame_output_is_pinned(tmp_path: Path) -> None:
    paths = _characterization_inputs(tmp_path, with_missing_spm=False)

    frame, metadata = build_pooled_asec_unit_frame(
        [AsecSource(year=year, path=paths[year]) for year in (2023, 2024, 2025)],
        target_year=2024,
    )

    assert (_frame_digest(frame), _json_digest(metadata)) == _UNIT_FRAME_PINS
    without_type = frame.replace_tables(
        household=frame.table("household").drop(columns="HRHTYPE")
    )
    assert _frame_digest(without_type) == _UNIT_FRAME_PIN_WITHOUT_HRHTYPE
