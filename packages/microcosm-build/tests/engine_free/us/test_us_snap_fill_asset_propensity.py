"""SNAP take-up fill propensity by carried income and liquid assets (microcosm#1712 part 2)."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import snap_fill_asset_propensity as fill_module
from microcosm.build.us_runtime.population_structure_holdout import (
    SOCIAL_SECURITY_COMPONENTS,
)
from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SIPP_2023_REFERENCE_DECEMBER,
    SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS,
    SNAP_FILL_ASSET_BAND_LABELS,
    SNAP_FILL_INCOME_BAND_EDGES,
    SNAP_FILL_INCOME_BAND_LABELS,
    SNAP_FILL_INCOME_COLUMNS,
    SNAP_FILL_PERSON_INPUT_COLUMNS,
    SnapFillAssetOnlyPropensity,
    measure_snap_fill_asset_propensity,
    snap_bbce_measurement_state_fips,
    snap_fill_asset_propensity_from_record,
    us_snap_fill_income_columns,
    us_snap_unit_fill_propensity,
    us_snap_unit_income_ratio,
)
from microcosm.build.us_runtime.support_provenance import (
    spine_source_id_column,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights


def _person(
    ssuid,
    pnum,
    *,
    residence=1,
    state=6,
    ratio=0.5,
    transfers=0,
    threshold=1000,
    snap=2,
    bank=0.0,
    weight=100.0,
    month=12,
    stocks=0.0,
    bonds=0.0,
) -> dict[str, object]:
    return {
        "SSUID": ssuid,
        "PNUM": pnum,
        "MONTHCODE": month,
        "ERESIDENCEID": residence,
        "WPFINWGT": weight,
        "TEHC_ST": state,
        "THTOTINC": ratio * threshold,
        "RHPOV": threshold,
        "TPTRNINC": transfers,
        "RSNAP_YRYN": snap,
        "TVAL_BANK": bank,
        "TVAL_STMF": stocks,
        "TVAL_BOND": bonds,
    }


def _households(rows: list[dict[str, object]], *, copies: int) -> pd.DataFrame:
    """``copies`` households of each row pattern, distinct SSUIDs."""
    out = []
    for copy in range(copies):
        for row in rows:
            out.append({**row, "SSUID": f"{row['SSUID']}-{copy}"})
    return pd.DataFrame(out)


def _measure(rows, *, minimum=30):
    propensity = measure_snap_fill_asset_propensity(
        rows, measurement_state_fips=[6], min_households=minimum
    )
    # Every table the measurement gives reads back from its stored record as
    # itself: the reader's checks refuse nothing the measurement writes.
    stored = json.loads(json.dumps(propensity.record(), allow_nan=False))
    rebuilt = snap_fill_asset_propensity_from_record(stored)
    assert rebuilt == propensity
    assert rebuilt.record() == stored
    return propensity


def test_joint_receipt_weights_and_sparse_fallback() -> None:
    # Four supported cells, equally weighted in total, with receipt .75, .5,
    # .25 and 0. The zero cell stays in the reference rate of .375, and it and
    # the sparse cell take the lowest measured factor of 2/3.
    rows = _households(
        [
            _person("a", 1, snap=1, weight=3),
            _person("b", 1, weight=1),
            _person("c", 1, snap=1, bank=250, weight=2),
            _person("d", 1, bank=250, weight=2),
            _person("e", 1, snap=1, ratio=1.3, weight=1),
            _person("f", 1, ratio=1.3, weight=3),
        ],
        copies=15,
    )
    zero = _households([_person("z", 1, bank=3000, weight=2)], copies=30)
    sparse = _households([_person("s", 1, bank=1000, snap=1)], copies=29)
    propensity = _measure(pd.concat([rows, zero, sparse]))
    assert propensity.reference_rate == pytest.approx(0.375)
    np.testing.assert_allclose(
        propensity.factor_for(
            np.array([-1, np.nan, 249.99, 250, 1000, 3000, 0, 0, 0]),
            np.array([0, 0, 0.99, 0, 0, 0, 1, 1.3, 2]),
        ),
        [2, 2, 2, 4 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3],
    )
    record = propensity.record()
    json.dumps(record, allow_nan=False)
    assert record["reference_december"] == "2022-12-01"
    assert len(record["bands"]) == 24
    assert record["bands"][2]["donor_households"] == 29
    assert record["bands"][2]["fallback"] == "sparse"
    assert record["bands"][2]["factor"] <= record["bands"][12]["factor"]
    assert record["bands"][3]["donor_households"] == 30
    assert record["bands"][3]["fallback"] == "zero_receipt"
    assert record["bands"][-1]["fallback"] == "above_gross_limit"
    with pytest.raises(ValueError, match="positive and finite"):
        replace(propensity, factors=(0.0,) * 24)


def test_the_top_income_band_takes_each_asset_bands_lowest_factor() -> None:
    # Five cells of 100 households, so the reference rate is their mean, .62.
    # With under $250 the empty 130-200% cell takes the floor, .4 / .62. The
    # next asset band's lowest receipt is .6, above that floor, so one minimum
    # across all asset bands would give the wrong factor there.
    receipt = {(0.5, 0): 4, (1.1, 0): 6, (0.5, 250): 6, (1.1, 250): 7, (1.5, 250): 8}
    rows = [
        _person(f"r{ratio}b{bank}n{n}", 1, ratio=ratio, bank=bank, snap=1 + (n >= k))
        for (ratio, bank), k in receipt.items()
        for n in range(10)
    ]
    propensity = _measure(_households(rows, copies=10))
    assert propensity.reference_rate == pytest.approx(0.62)
    factors = np.asarray(propensity.factors).reshape(4, 6) * 0.62
    np.testing.assert_allclose(factors[:3, 0], [0.4, 0.6, 0.4])
    np.testing.assert_allclose(factors[:3, 1], [0.6, 0.7, 0.8])
    np.testing.assert_allclose(factors[3], [0.4, 0.6, 0.4, 0.4, 0.4, 0.4])
    assert propensity.record()["bands"][18]["fallback"] == "above_gross_limit"


def test_households_split_by_december_residence_and_sum_members() -> None:
    # Summing both transfers moves the two-person household below 100%.
    # The first PNUM supplies its weight even when the second reports SNAP.
    # The $300 of assets reaches the second band only if the bank, stock and
    # bond amounts of both members all count.
    rows = _households(
        [
            _person(
                "s",
                102,
                residence=1,
                snap=1,
                stocks=100,
                bonds=100,
                ratio=1.4,
                transfers=300,
            ),
            _person(
                "s", 101, residence=1, weight=4, bank=100, ratio=1.4, transfers=200
            ),
            _person("s", 103, residence=2, bank=5_000, ratio=1.0),
        ],
        copies=40,
    )
    bands = _measure(rows).record()["bands"]
    assert bands[1]["income_band"] == "under_100"
    assert bands[1]["asset_band"] == "250_to_1k"
    assert bands[1]["donor_households"] == 40
    assert bands[1]["weight"] == 160
    assert bands[1]["observed_receipt"] == 1
    assert bands[9]["income_band"] == "100_to_130"
    assert bands[9]["asset_band"] == "3k_to_10k"
    assert bands[9]["donor_households"] == 40
    assert bands[9]["observed_receipt"] == 0
    assert bands[9]["fallback"] == "zero_receipt"


def test_large_households_and_above_limit_only_inform_diagnostics() -> None:
    small = _households(
        [_person("in", 1, snap=1), _person("mid", 1, ratio=1.2)], copies=40
    )
    others = _households(
        [
            _person("out", 1, state=16),
            _person("rich", 1, ratio=2),
            _person("nov", 1, month=11),
            _person("bad", 1, threshold=0),
            *[_person("large", n) for n in range(3)],
        ],
        copies=40,
    )
    measured = _measure(pd.concat([small, others]))
    assert measured.factors == _measure(small).factors
    assert measured.state_fips == (6,)
    gradient = measured.record()["income_gradients"]
    assert gradient[0]["one_or_two"]["households"] == 40
    assert gradient[0]["one_or_two"]["rate"] == 1
    assert gradient[0]["three_or_more_comparison_only"]["households"] == 40
    assert gradient[0]["three_or_more_comparison_only"]["rate"] == 0
    assert gradient[-1]["one_or_two"]["households"] == 40
    assert measured.factors[-6:] == (1.0,) * 6


def test_measurement_refuses_missing_columns_and_empty_inputs() -> None:
    rows = _households([_person("a", 101)], copies=2)
    assert set(SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS) == set(rows)
    assert SIPP_2023_REFERENCE_DECEMBER == "2022-12-01"
    with pytest.raises(ValueError, match="lack columns"):
        _measure(rows.drop(columns=["TPTRNINC"]))
    with pytest.raises(ValueError, match="at least one measurement state"):
        measure_snap_fill_asset_propensity(rows, measurement_state_fips=[])
    with pytest.raises(ValueError, match="no SIPP household"):
        measure_snap_fill_asset_propensity(rows, measurement_state_fips=[36])


#: Values an object column can hold that aren't amounts. The date and the
#: duration are 500 nanoseconds, and the numbers 500, or 0 and 1, so that
#: reading one as an amount or a flag gives an ordinary one instead of failing
#: for another reason.
_NOT_AMOUNTS = [
    "unknown",
    "1e400",
    math.inf,
    -math.inf,
    complex(0.0, 1.0),
    complex(500.0, 0.0),
    complex(500.0, math.nan),
    complex(1.0, 0.0),
    complex(0.0, 0.0),
    np.complex64(1.0),
    np.complex64(complex(500.0, math.nan)),
    np.clongdouble(500.0),
    np.longdouble(500.0),
    pd.Timestamp(500),
    pd.Timedelta(500),
]
_NOT_AMOUNT_IDS = [
    "text",
    "text_past_the_float_range",
    "infinity",
    "minus_infinity",
    "imaginary",
    "complex_with_no_imaginary_part",
    "complex_with_a_nan_part",
    "complex_one",
    "complex_zero",
    "numpy_complex_one",
    "numpy_complex_with_a_nan_part",
    "extended_complex",
    "extended_precision",
    "date",
    "duration",
]

#: Columns of a type that can't hold an amount, one value present and, where
#: the type has one, missing values in the rest.
_NOT_AMOUNT_COLUMNS = {
    "dates": ("datetime64[ns]", pd.Timestamp(500), pd.NaT),
    "dates_with_zone": ("datetime64[ns, UTC]", pd.Timestamp(500, tz="UTC"), pd.NaT),
    "durations": ("timedelta64[ns]", pd.Timedelta(500), pd.NaT),
    "complex": (np.complex128, 500.0, math.nan),
    "extended_complex": (np.clongdouble, 500.0, math.nan),
    "extended_precision": (np.longdouble, 500.0, math.nan),
}


#: A sparse numeric column whose fill is a complex number with a NaN part:
#: pandas reads each value as missing, and gives it back as the fill.
_COMPLEX_FILLS = {
    "floats": pd.SparseDtype(float, complex(math.nan, 500.0)),
    "integers": pd.SparseDtype(np.int64, complex(math.nan, 500.0)),
    "numpy_complex": pd.SparseDtype(float, np.complex64(complex(math.nan, 500.0))),
}


def _complex_fill(dtype, n: int = 1) -> pd.Series:
    return pd.Series([math.nan] * n).astype(dtype)


def _not_amounts(kind: str, index: pd.Index, *, present: bool) -> pd.Series:
    dtype, value, blank = _NOT_AMOUNT_COLUMNS[kind]
    values = [value if present else blank] * len(index)
    if not isinstance(dtype, str):
        # Through numpy: where extended precision is no wider than float64,
        # pandas takes the two types for one and leaves the column as it was.
        values = np.array(values, dtype=dtype)
    return pd.Series(values, index=index, dtype=dtype)


def _names_among_refused(column: str) -> str:
    """Match the refusal that lists ``column``. It can list others too: where
    extended precision is no wider than float64, pandas stores a frame's columns
    of the two types together, so they all come back as extended precision."""
    return rf"\[[^\]]*'{column}'[^\]]*\] hold dates, durations, or"


@pytest.mark.parametrize("column", ["TPTRNINC", "TVAL_BANK", "TVAL_STMF", "TVAL_BOND"])
@pytest.mark.parametrize("value", _NOT_AMOUNTS, ids=_NOT_AMOUNT_IDS)
def test_measurement_refuses_a_sipp_amount_it_cannot_read(column, value) -> None:
    """A transfer or asset amount that is present but not a finite real number
    would read as zero, or move its household to an end band. It is refused in
    a household the measurement reads, whatever its income or size, and
    nowhere else. A missing amount still reads as zero."""

    sample = _households(
        [_person("a", 1, snap=1), _person("b", 1), _person("c", 1, ratio=1.1)],
        copies=30,
    )
    for where in ("small", "large", "outside"):
        rows = sample.astype({column: object})
        extra = pd.DataFrame(
            [
                _person("x", pnum, state=16 if where == "outside" else 6)
                for pnum in range(1 if where != "large" else 3)
            ]
        ).astype({column: object})
        extra.loc[0, column] = value
        rows = pd.concat([rows, extra], ignore_index=True)
        if where == "outside":
            assert _measure(rows) == _measure(sample)
        else:
            with pytest.raises(ValueError, match="present but not finite numbers"):
                _measure(rows)
    missing = sample.astype({column: object})
    missing.loc[0, column] = None
    assert _measure(missing) == _measure(sample)


@pytest.mark.parametrize("column", SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS[1:])
@pytest.mark.parametrize("present", [True, False], ids=["present", "missing"])
@pytest.mark.parametrize("kind", _NOT_AMOUNT_COLUMNS)
def test_measurement_refuses_a_column_type_that_holds_no_amounts(
    kind, present, column
) -> None:
    """A date or duration would convert to a count of time units, and a missing
    one to a large negative sentinel; a complex number would lose its imaginary
    part and an extended-precision one its extra digits. The column is refused
    whatever it holds, before any household is left out."""

    rows = _households([_person("a", 1, snap=1), _person("b", 1)], copies=30)
    rows[column] = _not_amounts(kind, rows.index, present=present)
    with pytest.raises(ValueError, match=rf"\['{column}'\] hold dates, durations, or"):
        _measure(rows)


@pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning")
@pytest.mark.parametrize("dtype", _COMPLEX_FILLS.values(), ids=_COMPLEX_FILLS)
def test_measurement_refuses_a_sipp_column_with_a_complex_fill(dtype) -> None:
    rows = _households([_person("a", 1, snap=1), _person("b", 1)], copies=30)
    rows["TVAL_BANK"] = _complex_fill(dtype, len(rows))
    with pytest.raises(ValueError, match="present but not finite numbers"):
        _measure(rows)


def test_measurement_reads_a_missing_categorical_amount_as_missing() -> None:
    """A column of complex categories gives a missing value back as NaN+0j. The
    complex category sits in a household outside the measured states."""

    sample = _households(
        [_person("a", 1, snap=1), _person("b", 1), _person("c", 1, ratio=1.1)],
        copies=30,
    )
    rows = pd.concat([sample, pd.DataFrame([_person("x", 1, state=16)])], ignore_index=True)
    missing = rows.assign(TVAL_BANK=pd.Series([None] * len(rows), dtype=object))
    values = [None] * len(rows)
    values[-1] = 1j
    rows["TVAL_BANK"] = pd.Categorical(values)
    assert _measure(rows) == _measure(missing)


@pytest.mark.parametrize("kind", _NOT_AMOUNT_COLUMNS)
def test_measurement_checks_column_types_before_copying_the_rows(
    kind, monkeypatch
) -> None:
    """A copy can store columns of float64 and extended precision together where
    the two are the same width, so the check reads the caller's columns."""

    def copy(rows):
        raise AssertionError("copied the rows before checking their column types")

    monkeypatch.setattr(fill_module, "copy_for_pandas_writes", copy)
    rows = _households([_person("a", 1, snap=1), _person("b", 1)], copies=30)
    rows["TVAL_BANK"] = _not_amounts(kind, rows.index, present=True)
    with pytest.raises(ValueError, match=r"\['TVAL_BANK'\] hold dates, durations, or"):
        _measure(rows)


@pytest.mark.parametrize("column", ["THTOTINC", "RHPOV", "WPFINWGT"])
@pytest.mark.parametrize(
    "value",
    [*_NOT_AMOUNTS, None, pd.NA, pd.NaT],
    ids=[*_NOT_AMOUNT_IDS, "none", "na", "nat"],
)
def test_measurement_leaves_out_a_household_it_cannot_place(column, value) -> None:
    """A household's income, poverty threshold or weight that isn't a finite
    real number leaves the household out, as a missing one does."""

    sample = _households([_person("a", 1, snap=1), _person("b", 1)], copies=30)
    extra = pd.DataFrame([_person("x", 1)]).astype({column: object})
    extra.loc[0, column] = value
    rows = pd.concat([sample.astype({column: object}), extra], ignore_index=True)
    assert _measure(rows) == _measure(sample)


@pytest.mark.parametrize(
    "dtype", [str, "string", "category", "Float64", "float32", object]
)
def test_measurement_reads_the_same_amounts_from_any_readable_column(dtype) -> None:
    """Text, nullable, narrower and mixed columns of real numbers read as the
    float64 column does."""

    rows = _households(
        [
            _person("a", 1, snap=1, bank=500.0),
            _person("b", 1),
            _person("c", 1, ratio=1.1),
        ],
        copies=30,
    )
    amounts = ["THTOTINC", "RHPOV", "WPFINWGT", "TPTRNINC", "TVAL_BANK"]
    assert _measure(rows.astype(dict.fromkeys(amounts, dtype))) == _measure(rows)


@pytest.mark.parametrize("scalar", [np.float16, np.float32, np.int64])
def test_measurement_reads_numpy_numbers_from_a_mixed_column(scalar) -> None:
    """A column that can hold anything keeps each number's own type, and every
    real number of at most 64 bits reads as its float64 value does."""

    rows = _households(
        [
            _person("a", 1, snap=1, bank=500.0),
            _person("b", 1),
            _person("c", 1, ratio=1.1),
        ],
        copies=30,
    )
    mixed = rows.copy()
    for column in ["THTOTINC", "RHPOV", "WPFINWGT", "TPTRNINC", "TVAL_BANK"]:
        held = [scalar(value) for value in rows[column]]
        mixed[column] = pd.Series(held, index=rows.index, dtype=object)
        assert {type(value) for value in mixed[column]} == {scalar}
        assert [float(value) for value in held] == rows[column].tolist()
    assert _measure(mixed) == _measure(rows)


@pytest.mark.parametrize("threshold", [0.001, 0.0, -1.0, 1e307, math.inf, math.nan])
def test_measurement_leaves_out_a_threshold_that_is_no_whole_cents(threshold) -> None:
    """The ratio reads a household's poverty threshold in whole cents, so one
    that comes to no positive, finite number of cents (under half a cent, at
    or below zero, or past the float range once counted in cents) is left out
    of the measurement, as a household outside it is."""

    sample = _households(
        [_person("a", 1, snap=1), _person("b", 1), _person("c", 1, ratio=1.1)],
        copies=30,
    )
    extra = _person("x", 1, ratio=0.0, threshold=1.0)
    extra["RHPOV"] = threshold
    rows = pd.concat([sample, pd.DataFrame([extra])], ignore_index=True)
    assert _measure(rows) == _measure(sample)


@pytest.mark.parametrize("case", ["assets", "transfers", "income_less_transfers"])
def test_measurement_refuses_sipp_amounts_that_sum_past_the_float_range(case) -> None:
    """Each amount is finite, but a household's sum isn't, and an infinite sum
    would put the household in an end band."""

    big = 1e308
    sample = _households([_person("a", 1, snap=1), _person("b", 1)], copies=30)
    if case == "assets":
        extra = [_person("x", 1, bank=big), _person("x", 2, stocks=big)]
    elif case == "transfers":
        extra = [_person("x", 1, transfers=-big), _person("x", 2, transfers=-big)]
    else:
        extra = [_person("x", 1, ratio=1e305, transfers=-big)]
    with pytest.raises(ValueError, match="SIPP amounts sum past the float range"):
        _measure(pd.concat([sample, pd.DataFrame(extra)], ignore_index=True))


def test_measurement_requires_both_state_limits() -> None:
    assets = {
        "AL": math.inf,
        "AK": -math.inf,
        "ID": 5_000,
        "DC": math.inf,
        "GU": math.inf,
    }
    gross = {"AL": 1.85, "AK": 2.0, "ID": 2.0, "DC": 2.0, "GU": 2.0}
    assert snap_bbce_measurement_state_fips(assets, gross) == (11,)


def _with_reported_inputs(person: pd.DataFrame) -> pd.DataFrame:
    """Add each required input a test leaves out: zero income and no head."""
    defaults: dict[str, object] = dict.fromkeys(SNAP_FILL_INCOME_COLUMNS, 0.0)
    defaults["is_household_head"] = False
    for name in SOCIAL_SECURITY_COMPONENTS:
        if f"{name}_reported" not in person:
            defaults[name] = 0.0
    return person.assign(
        **{column: value for column, value in defaults.items() if column not in person}
    )


def _frame(person: pd.DataFrame) -> Frame:
    households = np.unique(person["person_household_id"])
    units = np.unique(person["person_spm_unit_id"])
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": households}),
            "tax_unit": pd.DataFrame({"tax_unit_id": households + 1_000}),
            "spm_unit": pd.DataFrame({"spm_unit_id": units}),
            "family": pd.DataFrame({"family_id": households + 3_000}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": person["person_marital_unit_id"].unique()}
            ),
        },
        US_SCHEMA,
        {"household": Weights(values=np.ones(len(households)), kind=WeightKind.DESIGN)},
    )


def test_spm_units_take_their_household_liquid_assets() -> None:
    # Household 1 has two SPM units and $3,300 in all, so both units read the
    # 3k-10k band. Leaving out any one amount gives at most $2,800, one band
    # lower. Household 2 holds $100.
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "person_household_id": [1, 1, 2],
            "person_spm_unit_id": [10, 11, 20],
            "person_tax_unit_id": [1_001, 1_001, 1_002],
            "person_family_id": [3_001, 3_001, 3_002],
            "person_marital_unit_id": [4_001, 4_002, 4_003],
            "age": [42, 30, 28],
            "employment_income_before_lsr": [0, 18_000, 0],
            "bank_account_assets": [2_000.0, 0.0, 100.0],
            "stock_assets": [0.0, 800.0, 0.0],
            "bond_assets": [500.0, 0.0, 0.0],
        }
    )
    propensity = _measure(
        _households(
            [
                _person("a", 1, snap=1, bank=5000),
                _person("b", 1, bank=5000),
                _person("c", 1, snap=1, bank=5000, ratio=1.1),
                _person("d", 1, snap=1),
            ],
            copies=40,
        )
    )
    np.testing.assert_allclose(
        us_snap_unit_fill_propensity(_frame(_with_reported_inputs(person)), propensity),
        [2 / 3, 4 / 3, 4 / 3],
    )
    with pytest.raises(ValueError, match="imputed asset columns"):
        us_snap_unit_fill_propensity(
            _frame(_with_reported_inputs(person.drop(columns=["bond_assets"]))),
            propensity,
        )


def test_unit_income_uses_only_input_leaves_in_spm_unit_order() -> None:
    # Two units sharing one household, deliberately out of unit order. Unit 10
    # (person 1) has half of its threshold and unit 20 (person 2) all of it.
    person = pd.DataFrame(
        {
            "person_id": [2, 1],
            "person_household_id": [1, 1],
            "person_spm_unit_id": [20, 10],
            "person_tax_unit_id": [1001, 1001],
            "person_family_id": [3001, 3001],
            "person_marital_unit_id": [4001, 4002],
            "age": [30, 64],
            "employment_income_before_lsr": [13_920, 1_840],
            "self_employment_income_before_lsr": [-500, 0],
            "tax_exempt_ira_distributions": [100, 0],
            "keogh_distributions": [200, 0],
            "strike_benefits": [300, 0],
            "miscellaneous_income": [400, 0],
            "taxable_interest_income": [60, 0],
            "tax_exempt_interest_income": [40, 0],
            "qualified_dividend_income": [300, 0],
            "rental_income": [500, 0],
            "unemployment_compensation": [1000, 0],
            "taxable_private_pension_income": [0, 2000],
            "social_security_retirement_reported": [0, 4320],
            "social_security_retirement": [0, 9000],
            "employment_income": [90_000, 90_000],
            "ssi": [999, 999],
            "tanf": [999, 999],
            "general_assistance": [999, 999],
            "snap": [999, 999],
            "eitc": [999, 999],
        }
    )
    frame = _frame(_with_reported_inputs(person)).with_columns(
        "spm_unit",
        snap_gross_income=100_000,
        snap_net_income=80_000,
        spm_unit_net_income=95_000,
    )
    np.testing.assert_allclose(us_snap_unit_income_ratio(frame), [0.5, 1])


def test_unit_income_ignores_the_source_of_a_row() -> None:
    # A native ASEC row, its PUF copy and an ACS row carry the same amounts.
    ids = np.arange(3) + 1
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_spm_unit_id": ids * 10,
            "person_tax_unit_id": ids + 1_000,
            "person_family_id": ids + 3_000,
            "person_marital_unit_id": ids + 4_000,
            "age": 40,
            "employment_income_before_lsr": 15_500.0,
            "taxable_interest_income": 680.0,
            "tax_exempt_interest_income": 140.0,
            support_channel_column("person"): ["asec", "asec", "acs"],
            support_clone_index_column("person"): [0, 1, 0],
            spine_source_id_column("person"): ids,
            support_source_id_column("person"): ids,
        }
    )
    np.testing.assert_array_equal(
        us_snap_unit_income_ratio(_frame(_with_reported_inputs(person))), np.ones(3)
    )


def test_split_income_that_adds_up_to_the_threshold_reaches_it() -> None:
    # The 59/41 pension split adds back to a fraction of a cent too little.
    pension = 3_492
    parts = [16_320.0 - pension, pension * 0.59, pension * (1 - 0.59)]
    assert parts[0] + parts[1] + parts[2] < 16_320
    person = pd.DataFrame(
        {
            "person_id": [1],
            "person_household_id": [1],
            "person_spm_unit_id": [10],
            "person_tax_unit_id": [1_001],
            "person_family_id": [3_001],
            "person_marital_unit_id": [4_001],
            "age": [40],
            "employment_income_before_lsr": parts[:1],
            "taxable_private_pension_income": parts[1:2],
            "tax_exempt_private_pension_income": parts[2:],
        }
    )
    assert us_snap_unit_income_ratio(_frame(_with_reported_inputs(person)))[0] == 1


@pytest.mark.parametrize("edge", [1.0, 1.3, 2.0])
def test_income_on_a_band_edge_reaches_it_for_every_threshold(edge) -> None:
    from microcosm.build.us_runtime import snap_fill_asset_propensity as fill

    assert edge in SNAP_FILL_INCOME_BAND_EDGES
    rows, thresholds = [], []
    for row, size in enumerate([*range(1, 10), 1, 2]):
        for children in range(size):
            threshold = fill._POVERTY_THRESHOLDS_2024[row, children]
            ages = [70 if row > 8 else 40]
            ages += [68 if row > 8 else 30] * (size - 1 - children) + [10] * children
            # Two units per cell: exactly on the edge, and one cent under it.
            for under in (0.0, 0.01):
                unit = len(thresholds) + 1
                thresholds.append(threshold)
                on_edge = round(edge * threshold, 2) - under
                for member, age in enumerate(ages):
                    head = member == 0
                    rows.append(
                        {
                            "person_household_id": unit,
                            "person_spm_unit_id": unit * 10,
                            "person_tax_unit_id": unit + 1_000,
                            "person_family_id": unit + 3_000,
                            "age": age,
                            "is_household_head": head,
                            # A split pension adds back to a hair off the total.
                            "employment_income_before_lsr": (
                                on_edge - 10_001 if head else 0.0
                            ),
                            "taxable_private_pension_income": (
                                10_001 * 0.59 if head else 0.0
                            ),
                            "tax_exempt_private_pension_income": (
                                10_001 * (1 - 0.59) if head else 0.0
                            ),
                        }
                    )
    person = pd.DataFrame(rows)
    person["person_id"] = np.arange(len(person)) + 1
    person["person_marital_unit_id"] = person["person_id"] + 4_000
    ratio = us_snap_unit_income_ratio(_frame(_with_reported_inputs(person)))
    assert len(ratio) == 2 * 48
    # Exactly on the edge gives the edge itself, so the unit lands in the band
    # above it; a cent under it stays below.
    np.testing.assert_array_equal(ratio[0::2], np.full(48, edge))
    assert (ratio[1::2] < edge).all()


def test_sipp_income_on_a_band_edge_reaches_it() -> None:
    # Each income is exactly 130% of its threshold, in whole cents. Dividing
    # dollars gives less for the first; scaling to cents without rounding the
    # income or the threshold gives less for the second or the third.
    edges = [(1_300.26, 1_000.20), (1_306.11, 1_004.70), (1_334.32, 1_026.40)]
    assert 1_300.26 / 1_000.20 < 1.3
    assert 1_306.11 * 100 / 100_470 < 1.3
    assert 133_432 / (1_026.40 * 100) < 1.3
    rows = [
        {**_person(f"e{i}", 1, snap=1), "THTOTINC": income, "RHPOV": threshold}
        for i, (income, threshold) in enumerate(edges)
    ]
    # One cent under the edge stays below it.
    rows.append({**_person("u", 1), "THTOTINC": 1_300.25, "RHPOV": 1_000.20})
    record = _measure(pd.DataFrame(rows), minimum=1).record()
    gradient = {row["income_band"]: row for row in record["income_gradients"]}
    assert gradient["100_to_130"]["one_or_two"]["households"] == 1
    assert gradient["130_to_200"]["one_or_two"]["households"] == 3


def test_income_sums_members_and_selects_threshold_by_head_age_and_children(
    monkeypatch,
) -> None:
    # A synthetic dollar matrix isolates lookup from the published dollar values.
    from microcosm.build.us_runtime import snap_fill_asset_propensity as fill

    thresholds = np.arange(11 * 9).reshape(11, 9) + 10_000
    monkeypatch.setattr(fill, "_POVERTY_THRESHOLDS_2024", thresholds)
    households = np.array([1, 1, 2, 2, 3, 3, 3, 4])
    person = pd.DataFrame(
        {
            "person_id": np.arange(8) + 1,
            "person_household_id": households,
            "person_spm_unit_id": households * 10,
            "person_tax_unit_id": households + 1_000,
            "person_family_id": households + 3_000,
            "person_marital_unit_id": np.arange(8) + 4_000,
            "is_household_head": [False, True, True, False, True, False, False, True],
            "age": [64, 65, 64, 17, 70, 8, 7, 66],
            "employment_income_before_lsr": [6_000, 0, 10_000, 1_000, 0, 0, 0, 0],
            "social_security_retirement": [0, 3_000, 0, 0, 8_000, 0, 0, 9_000],
        }
    )
    np.testing.assert_allclose(
        us_snap_unit_income_ratio(_frame(_with_reported_inputs(person))),
        [
            9_000 / thresholds[10, 0],
            11_000 / thresholds[1, 1],
            8_000 / thresholds[2, 2],
            9_000 / thresholds[9, 0],
        ],
    )


def test_thresholds_are_the_2024_census_table() -> None:
    # Each unit's income equals its published threshold, so every ratio is 1.
    units = [
        ([42, 70], 21_006),  # the head sets the age, not the oldest member
        ([30], 16_320),  # one person under 65
        ([70], 15_045),  # one person 65 or older
        ([30, 5], 21_621),  # two people, head under 65, one child
        ([70, 10], 21_540),  # two people, head 65 or older, one child
        ([70, 68], 18_961),  # two people, head 65 or older, no child
        ([70, 40, 40], 24_537),  # three people, no child: head age is moot
        ([40, 9, 7], 25_273),  # three people, two children
        ([40, 38, 9, 7], 31_812),  # four people, two children
        ([50, *[30] * 7, 9], 69_810),  # nine people, one child
        ([45, *[9] * 9], 60_645),  # ten people, eight or more children
        ([17, 40], 21_621),  # a minor head is a child too
        ([17, 8], 21_621),  # only minors: the last published cell for two
    ]
    # With no household head, the first adult is the reference person.
    headless = len(units) + 1
    units.append(([10, 70], 21_540))
    rows = []
    for unit, (ages, threshold) in enumerate(units, start=1):
        for member, age in enumerate(ages):
            rows.append(
                {
                    "person_household_id": unit,
                    "person_spm_unit_id": unit * 10,
                    "person_tax_unit_id": unit + 1_000,
                    "person_family_id": unit + 3_000,
                    "age": age,
                    "is_household_head": member == 0 and unit != headless,
                    # Children count whether or not they are related.
                    "is_related_to_head_or_spouse": age >= 18,
                    "employment_income_before_lsr": threshold if member == 0 else 0,
                }
            )
    person = pd.DataFrame(rows)
    person["person_id"] = np.arange(len(person)) + 1
    person["person_marital_unit_id"] = person["person_id"] + 4_000
    np.testing.assert_allclose(
        us_snap_unit_income_ratio(_frame(_with_reported_inputs(person))),
        np.ones(len(units)),
    )


def test_threshold_cells_are_filled_exactly_where_a_unit_can_reach() -> None:
    from microcosm.build.us_runtime import snap_fill_asset_propensity as fill

    table = fill._POVERTY_THRESHOLDS_2024
    assert table.shape == (11, 9)
    sizes = [*range(1, 10), 1, 2]
    for row, size in enumerate(sizes):
        reachable = np.arange(9) < size
        assert (np.isfinite(table[row]) == reachable).all(), row
        assert (table[row, reachable] > 10_000).all(), row


@pytest.mark.parametrize(
    "column",
    [
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
        "taxable_ira_distributions",
        "veterans_benefits",
        "age",
        "is_household_head",
        "taxable_interest_income",
        "tax_exempt_interest_income",
    ],
)
def test_unit_income_refuses_a_missing_person_input(column) -> None:
    assert column in SNAP_FILL_PERSON_INPUT_COLUMNS
    person = _with_reported_inputs(
        pd.DataFrame(
            {
                "person_id": [1],
                "person_household_id": [1],
                "person_spm_unit_id": [10],
                "person_tax_unit_id": [1_001],
                "person_family_id": [3_001],
                "person_marital_unit_id": [4_001],
                "age": [40],
            }
        )
    )
    np.testing.assert_allclose(us_snap_unit_income_ratio(_frame(person)), [0])
    with pytest.raises(ValueError, match=column):
        us_snap_unit_income_ratio(_frame(person.drop(columns=[column])))


def test_unit_income_needs_each_social_security_component_by_either_name() -> None:
    person = _with_reported_inputs(
        pd.DataFrame(
            {
                "person_id": [1],
                "person_household_id": [1],
                "person_spm_unit_id": [10],
                "person_tax_unit_id": [1_001],
                "person_family_id": [3_001],
                "person_marital_unit_id": [4_001],
                "age": [70],
                "social_security_survivors_reported": [15_045.0],
            }
        )
    )
    assert "social_security_survivors" not in person
    np.testing.assert_allclose(us_snap_unit_income_ratio(_frame(person)), [1])
    with pytest.raises(ValueError, match="social_security_disability"):
        us_snap_unit_income_ratio(
            _frame(person.drop(columns=["social_security_disability"]))
        )


def _one_person(**income: float) -> pd.DataFrame:
    return _with_reported_inputs(
        pd.DataFrame(
            {
                "person_id": [1],
                "person_household_id": [1],
                "person_spm_unit_id": [10],
                "person_tax_unit_id": [1_001],
                "person_family_id": [3_001],
                "person_marital_unit_id": [4_001],
                "age": [40],
                **{column: [amount] for column, amount in income.items()},
            }
        )
    )


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("employment_income_before_lsr", "unknown"),
        ("employment_income_before_lsr", math.inf),
        ("rental_income", -math.inf),
        ("is_household_head", "yes"),
        ("is_household_head", 2),
    ],
)
def test_unit_income_refuses_a_value_it_cannot_read(column, value) -> None:
    """A present value that isn't a finite number (or True/False for the head
    flag) would read as zero, or as a head, with nothing to say so."""

    person = _one_person(employment_income_before_lsr=12_000.0)
    person[column] = person[column].astype(object)
    person.loc[0, column] = value
    with pytest.raises(ValueError, match=rf"not finite numbers.*'{column}': 1"):
        us_snap_unit_income_ratio(_frame(person))


@pytest.mark.parametrize("column", ["rental_income", "age", "is_household_head"])
@pytest.mark.parametrize("present", [True, False], ids=["present", "missing"])
@pytest.mark.parametrize("kind", _NOT_AMOUNT_COLUMNS)
def test_unit_income_refuses_a_column_type_that_holds_no_amounts(
    kind, present, column
) -> None:
    """Missing dates convert to a finite integer, which would read as an amount
    or an age, and a cast to float drops an imaginary part."""

    person = _one_person(employment_income_before_lsr=12_000.0)
    person[column] = _not_amounts(kind, person.index, present=present)
    with pytest.raises(ValueError, match=_names_among_refused(column)):
        us_snap_unit_income_ratio(_frame(person))


@pytest.mark.parametrize("value", _NOT_AMOUNTS, ids=_NOT_AMOUNT_IDS)
@pytest.mark.parametrize(
    ("column", "match"),
    [
        ("rental_income", r"not finite numbers.*'rental_income': 1"),
        ("age", "needs age for every person"),
        ("is_household_head", r"not finite numbers.*'is_household_head': 1"),
    ],
)
def test_unit_income_refuses_an_object_that_is_no_amount(column, match, value) -> None:
    person = _one_person(employment_income_before_lsr=12_000.0)
    person[column] = pd.Series([value], dtype=object)
    with pytest.raises(ValueError, match=match):
        us_snap_unit_income_ratio(_frame(person))


@pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning")
@pytest.mark.parametrize("dtype", _COMPLEX_FILLS.values(), ids=_COMPLEX_FILLS)
def test_unit_income_refuses_a_numeric_sparse_column_with_a_complex_fill(dtype) -> None:
    """Read as floats, the fill would lose its imaginary part."""
    person = _one_person(employment_income_before_lsr=12_000.0)
    person["rental_income"] = _complex_fill(dtype)
    with pytest.raises(ValueError, match=r"not finite numbers.*'rental_income': 1"):
        us_snap_unit_income_ratio(_frame(person))


def test_unit_income_reads_a_missing_categorical_amount_as_missing() -> None:
    """A column of complex categories gives a missing value back as NaN+0j."""

    person = _one_person(employment_income_before_lsr=12_000.0)
    want = us_snap_unit_income_ratio(_frame(person.assign(rental_income=None)))
    person["rental_income"] = pd.Series(pd.Categorical([None], categories=[1j]))
    assert np.array_equal(us_snap_unit_income_ratio(_frame(person)), want)


def test_unit_income_refuses_a_complex_amount_with_a_nan_part_in_a_sparse_column() -> None:
    """pandas reads it as missing, which would add nothing to the unit's income.
    A sparse column whose fill isn't NaN keeps it, where a categorical column or
    one filled with NaN drops it when built."""

    person = _one_person(employment_income_before_lsr=12_000.0)
    person["rental_income"] = pd.Series(
        [complex(math.nan, 500.0)], dtype=object
    ).astype(pd.SparseDtype(object, 0.0))
    with pytest.raises(ValueError, match=r"not finite numbers.*'rental_income': 1"):
        us_snap_unit_income_ratio(_frame(person))


def _two_person_unit(first: dict, second: dict) -> pd.DataFrame:
    return _with_reported_inputs(
        pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_household_id": [1, 1],
                "person_spm_unit_id": [10, 10],
                "person_tax_unit_id": [1_001, 1_001],
                "person_family_id": [3_001, 3_001],
                "person_marital_unit_id": [4_001, 4_002],
                "age": [40, 40],
                **{
                    column: [first.get(column, 0.0), second.get(column, 0.0)]
                    for column in {*first, *second}
                },
            }
        )
    )


_OBJECT_COLUMN_TYPES = {
    "object": object,
    "categorical": "category",
    "sparse": pd.SparseDtype(object),
}


@pytest.mark.parametrize("dtype", _OBJECT_COLUMN_TYPES.values(), ids=_OBJECT_COLUMN_TYPES)
def test_unit_income_refuses_complex_head_flags_equal_to_true_and_false(dtype) -> None:
    """pandas matches 0j and 1+0j to False and True. Read that way, the second
    person would be the head, and the unit's poverty threshold would follow
    their age."""

    person = _two_person_unit({"employment_income_before_lsr": 12_000.0}, {})
    person["age"] = [40, 70]
    person["is_household_head"] = pd.Series([0j, 1 + 0j], dtype=object).astype(dtype)
    with pytest.raises(ValueError, match=r"not finite numbers.*'is_household_head': 2"):
        us_snap_unit_income_ratio(_frame(person))


@pytest.mark.parametrize(
    "case", ["one_persons_leaves", "two_people", "ratio_only", "negative"]
)
def test_unit_income_refuses_a_sum_past_the_float_range(case) -> None:
    """Each amount is finite, but a sum isn't, and an infinite or undefined
    sum would put the unit in an end band whatever its income. The first
    case's income is exactly zero: added in order, its leaves overflow."""

    big = 1e308
    leaves = SNAP_FILL_INCOME_COLUMNS[:4]
    if case == "one_persons_leaves":
        person = _one_person(**dict(zip(leaves, [big, big, -big, -big], strict=True)))
    elif case == "two_people":
        person = _two_person_unit({leaves[0]: big}, {leaves[1]: big})
    elif case == "ratio_only":
        # The unit's sum is finite, but in cents it isn't.
        person = _one_person(**{leaves[0]: big})
    else:
        person = _two_person_unit({leaves[0]: -big}, {leaves[0]: -big})
    with pytest.raises(ValueError, match="sums past the float range"):
        us_snap_unit_income_ratio(_frame(person))


@pytest.mark.parametrize("dtype", ["Int64", "boolean", "object", "float64"])
def test_a_null_head_flag_reads_as_false_in_any_column_type(dtype) -> None:
    """The head flag picks the reference person, whose age sets the threshold.
    A null reads as False however the column holds it, a nullable integer
    included, which refuses a fill with False."""

    from microcosm.build.us_runtime import snap_fill_asset_propensity as fill

    young = fill._POVERTY_THRESHOLDS_2024[1, 0]
    older = fill._POVERTY_THRESHOLDS_2024[10, 0]
    # The first person (40) and the second (70) earn halfway between the two
    # thresholds. With the second as head the unit is over 100%; with no head
    # the first person is the reference person and the unit is under it.
    person = _two_person_unit({"employment_income_before_lsr": (young + older) / 2}, {})
    person["age"] = [40, 70]

    def ratio(flags, as_dtype):
        person["is_household_head"] = pd.Series(flags, dtype=as_dtype)
        return us_snap_unit_income_ratio(_frame(person))[0]

    null = np.nan if dtype == "float64" else pd.NA if dtype != "object" else None
    held = {"Int64": [0, null], "boolean": [False, null]}.get(dtype, [False, null])
    assert ratio(held, dtype) == ratio([False, False], bool) < 1
    head = {"Int64": [0, 1], "boolean": [False, True]}.get(dtype, [False, True])
    assert ratio(head, dtype) == ratio([False, True], bool) > 1


def test_a_null_income_input_reads_exactly_as_zero_at_a_band_edge() -> None:
    """Just under 130% of poverty with the null at zero: a null read as even
    a dollar would cross the edge."""

    from microcosm.build.us_runtime import snap_fill_asset_propensity as fill

    edge = 1.3 * fill._POVERTY_THRESHOLDS_2024[0, 0]
    null = _one_person(employment_income_before_lsr=edge - 0.5, rental_income=np.nan)
    zero = _one_person(employment_income_before_lsr=edge - 0.5, rental_income=0.0)
    dollar = _one_person(employment_income_before_lsr=edge - 0.5, rental_income=1.0)
    ratios = [us_snap_unit_income_ratio(_frame(p))[0] for p in (null, zero, dollar)]
    assert ratios[0] == ratios[1] < 1.3 <= ratios[2]


PUBLIC_PENSIONS = ["taxable_public_pension_income", "tax_exempt_public_pension_income"]


def test_a_base_from_before_the_public_pension_split_gets_the_same_ratio() -> None:
    split = _one_person(
        taxable_private_pension_income=5_000.0,
        tax_exempt_private_pension_income=1_000.0,
        taxable_public_pension_income=2_000.0,
        tax_exempt_public_pension_income=160.0,
    )
    # Before the split, the private leaves held every pension.
    older = _one_person(
        taxable_private_pension_income=7_000.0,
        tax_exempt_private_pension_income=1_160.0,
    ).drop(columns=PUBLIC_PENSIONS)
    for person in (split, older):
        np.testing.assert_allclose(us_snap_unit_income_ratio(_frame(person)), [0.5])


@pytest.mark.parametrize("column", PUBLIC_PENSIONS)
def test_a_base_with_half_of_the_public_pension_split_is_refused(column) -> None:
    with pytest.raises(ValueError, match=rf"\['{column}'\]"):
        us_snap_unit_income_ratio(_frame(_one_person().drop(columns=[column])))


def test_a_base_without_strike_benefits_counts_them_as_zero() -> None:
    person = _one_person(miscellaneous_income=8_160.0)
    older = person.drop(columns=["strike_benefits"])
    np.testing.assert_allclose(us_snap_unit_income_ratio(_frame(older)), [0.5])
    # Where a base has the column, its amounts count.
    person["strike_benefits"] = 8_160.0
    np.testing.assert_allclose(us_snap_unit_income_ratio(_frame(person)), [1])


OUTSIDE_HELP_AND_SURVIVOR_INCOME = ["financial_assistance", "survivor_benefits"]


@pytest.mark.parametrize("column", OUTSIDE_HELP_AND_SURVIVOR_INCOME)
def test_outside_help_and_survivor_income_count_as_income(column) -> None:
    """An adult living alone on 30,000 from family outside the home, or from
    survivor income, isn't poor: 30,000 over 16,320, between 130% and 200%."""

    person = _one_person(**{column: 30_000.0})
    ratio = us_snap_unit_income_ratio(_frame(person))
    np.testing.assert_allclose(ratio, [30_000 / 16_320])
    band = np.searchsorted(SNAP_FILL_INCOME_BAND_EDGES[1:-1], ratio, side="right")
    assert [SNAP_FILL_INCOME_BAND_LABELS[i] for i in band] == ["130_to_200"]
    both = _one_person(
        **dict.fromkeys(OUTSIDE_HELP_AND_SURVIVOR_INCOME, 4_080.0),
        veterans_benefits=8_160.0,
    )
    np.testing.assert_allclose(us_snap_unit_income_ratio(_frame(both)), [1])


def test_a_base_from_before_outside_help_was_fetched_keeps_its_ratio() -> None:
    person = _one_person(veterans_benefits=8_160.0)
    older = person.drop(columns=OUTSIDE_HELP_AND_SURVIVOR_INCOME)
    np.testing.assert_allclose(us_snap_unit_income_ratio(_frame(older)), [0.5])
    assert set(us_snap_fill_income_columns(person)) - set(
        us_snap_fill_income_columns(older)
    ) == set(OUTSIDE_HELP_AND_SURVIVOR_INCOME)


@pytest.mark.parametrize("column", OUTSIDE_HELP_AND_SURVIVOR_INCOME)
def test_a_base_with_one_of_the_two_incomes_is_refused(column) -> None:
    with pytest.raises(ValueError, match=rf"\['{column}'\]"):
        us_snap_unit_income_ratio(_frame(_one_person().drop(columns=[column])))


def test_only_the_older_base_groups_can_be_missing() -> None:
    columns = set(_one_person().columns)
    optional = {
        *PUBLIC_PENSIONS,
        "strike_benefits",
        *OUTSIDE_HELP_AND_SURVIVOR_INCOME,
    }
    needed = {*SNAP_FILL_PERSON_INPUT_COLUMNS, *SOCIAL_SECURITY_COMPONENTS}
    for column in sorted(needed - optional):
        with pytest.raises(ValueError, match=rf"\['{column}'\]"):
            us_snap_fill_income_columns(columns - optional - {column})
    assert optional.isdisjoint(us_snap_fill_income_columns(columns - optional))
    assert optional < set(us_snap_fill_income_columns(columns))


def test_an_input_a_later_stage_adds_passes_the_early_check() -> None:
    columns = set(_one_person().columns) - {"keogh_distributions"}
    with pytest.raises(ValueError, match=r"\['keogh_distributions'\]"):
        us_snap_fill_income_columns(columns)
    assert "keogh_distributions" in us_snap_fill_income_columns(
        columns, added_later=["keogh_distributions"]
    )


# Records read back (microcosm#1712 part B): the ACS local lane rebuilds its
# donor release's propensity from the record that release stored.


def _joint_sample():
    """The cells of the joint receipt test: supported, sparse and zero cells."""
    rows = _households(
        [
            _person("a", 1, snap=1, weight=3),
            _person("b", 1, weight=1),
            _person("c", 1, snap=1, bank=250, weight=2),
            _person("d", 1, bank=250, weight=2),
            _person("e", 1, snap=1, ratio=1.3, weight=1),
            _person("f", 1, ratio=1.3, weight=3),
        ],
        copies=15,
    )
    zero = _households([_person("z", 1, bank=3000, weight=2)], copies=30)
    sparse = _households([_person("s", 1, bank=1000, snap=1)], copies=29)
    return _measure(pd.concat([rows, zero, sparse]))


def _stored(propensity) -> dict:
    return json.loads(json.dumps(propensity.record(), allow_nan=False))


def test_a_joint_record_rebuilds_the_propensity_it_describes() -> None:
    propensity = _joint_sample()
    rebuilt = snap_fill_asset_propensity_from_record(_stored(propensity))
    assert rebuilt == propensity
    assert rebuilt.record() == propensity.record()


def _edited_joint(edit) -> dict:
    record = _stored(_joint_sample())
    edit(record)
    return record


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        # The record's own keys pick its shape, exactly.
        (
            lambda r: r.pop("income_gradients"),
            r"match neither stored shape.*missing \['income_gradients'\], extra \[\]",
        ),
        (lambda r: r.pop("reference_rate"), r"missing \['reference_rate'\]"),
        (lambda r: r.update(note="x"), r"match neither.*extra \['note'\]"),
        # Half of each shape is neither.
        (lambda r: r.update(neutral_bands=[]), "match neither stored shape"),
        (lambda r: r.update(bands={}), "must be lists"),
        (lambda r: r["bands"].__setitem__(3, [1.0]), "cell 3 is not a mapping"),
        (lambda r: r["bands"][5].update(band="under_250"), "cell 5 needs exactly"),
        (lambda r: r["bands"][5].pop("weight"), r"cell 5 needs.*missing \['weight'\]"),
        (lambda r: r["income_gradients"][1].update(x=1), "gradient 1 needs exactly"),
        (
            lambda r: r["income_gradients"][1]["one_or_two"].pop("rate"),
            r"gradient 1's one_or_two needs exactly.*missing \['rate'\]",
        ),
        (lambda r: r["bands"][5].update(factor="1.0"), "incomplete or malformed"),
        (lambda r: r["bands"][5].update(factor=0.0), "positive and finite"),
        # On a measured cell, where 30.0 households would otherwise pass.
        (lambda r: r["bands"][0].update(donor_households=30.0), "not a count"),
        # On a measured cell, where a rate of 1 would otherwise be a valid one.
        (lambda r: r["bands"][0].update(observed_receipt=True), "malformed"),
        (lambda r: r.update(reference_rate="0.375"), "malformed"),
        # A cell out of place would give its factor to another cell's units.
        (
            lambda r: r["bands"].insert(1, r["bands"].pop(0)),
            "follow the module's income and asset bands",
        ),
        (lambda r: r["bands"].pop(), "follow the module's income and asset bands"),
        (
            lambda r: r["income_gradients"].reverse(),
            "follow the module's income and asset bands",
        ),
        (lambda r: r.update(min_households="30"), "must be integers"),
        (lambda r: r.update(state_fips=[6.0]), "must be integers"),
        (lambda r: r["bands"][2].update(fallback=None), "fallbacks disagree"),
        # The sparse cell has 29 households: at a minimum of 1 it isn't sparse.
        (lambda r: r.update(min_households=1), "fallbacks disagree"),
        # A receipt the measurement can't give: the supported zero-receipt cell
        # (30 households) with no rate, a rate past 1, weight without
        # households, and numbers that aren't finite.
        (lambda r: r["bands"][3].update(observed_receipt=None), "not one the"),
        (lambda r: r["bands"][0].update(observed_receipt=1.5), "not one the"),
        # A positive rate that has lost precision below the smallest normal float.
        (lambda r: r["bands"][0].update(observed_receipt=1e-310), "not one the"),
        # A lone household received or didn't.
        (
            lambda r: r["bands"][0].update(donor_households=1, observed_receipt=0.5),
            "rate 0.5 is not one the",
        ),
        # Measurement names at least one state, sorted, each once.
        (lambda r: r.update(state_fips=[]), "at least one state"),
        (lambda r: r.update(state_fips=[6, 6]), "at least one state"),
        (lambda r: r.update(state_fips=[8, 6]), "at least one state"),
        # Each income band's small households are its cells' households.
        (
            lambda r: r["income_gradients"][0]["one_or_two"].update(
                households=0, weight=0.0, rate=None
            ),
            "not its cells' totals",
        ),
        (lambda r: r["bands"][0].update(donor_households=0), "not one the"),
        (lambda r: r["bands"][5].update(observed_receipt=0.0), "not one the"),
        (lambda r: r["bands"][0].update(donor_households=-1), "not a count"),
        (lambda r: r["bands"][0].update(weight=math.nan), "not finite"),
        (lambda r: r["bands"][0].update(weight=math.inf), "not finite"),
        (lambda r: r["bands"][0].update(weight=10**400), "not finite"),
        # A count the float can't hold reads as another number, so the table
        # writes back a record that differs from the stored one.
        (
            lambda r: r["income_gradients"][0]["one_or_two"].update(weight=2**53 + 1),
            "differs from the one its table writes back",
        ),
        # The factors and reference rate must be the measurement's on the cells.
        (lambda r: r.update(reference_rate=1.5), "factors or reference rate disagree"),
        (lambda r: r.update(reference_rate=None), "factors or reference rate disagree"),
        (
            lambda r: r["bands"][0].update(factor=r["bands"][0]["factor"] * 1.5),
            "factors or reference rate disagree",
        ),
        (lambda r: r["bands"][0].update(weight=2**53 + 1), "disagree"),
        (
            lambda r: r["income_gradients"][0]["one_or_two"].update(rate=math.nan),
            "not finite",
        ),
        (lambda r: r.update(reference_rate=math.nan), "not finite"),
        (lambda r: r.update(reference_december=20221201), "must be text"),
        # Anything the reader skipped would be lost from the receipt.
        (lambda r: r["bands"][0].update(asset_band=0), "follow the module's"),
    ],
)
def test_a_malformed_joint_record_is_refused(edit, match) -> None:
    with pytest.raises(ValueError, match=match):
        snap_fill_asset_propensity_from_record(_edited_joint(edit))


def test_a_joint_record_refuses_a_minimum_below_one() -> None:
    """With every lower cell supported, a minimum of 0 changes no fallback or
    factor, so only the minimum's own check refuses it."""

    rows = _households(
        [
            _person(f"{i}{a}{snap}", 1, ratio=ratio, bank=bank, snap=snap)
            for i, ratio in enumerate((0.5, 1.1, 1.5))
            for a, bank in enumerate((0.0, 500.0, 2_000.0, 5_000.0, 20_000.0, 60_000.0))
            for snap in (1, 2)
        ],
        copies=30,
    )
    record = _stored(_measure(rows))
    assert all(band["fallback"] is None for band in record["bands"][:18])
    record["min_households"] = 0
    with pytest.raises(ValueError, match="min_households must be positive"):
        snap_fill_asset_propensity_from_record(record)


def test_the_sample_cells_the_receipt_checks_name_are_the_ones_meant() -> None:
    bands = _stored(_joint_sample())["bands"]
    # 3 is the supported zero-receipt cell, 5 an empty one.
    assert (bands[3]["donor_households"], bands[3]["observed_receipt"]) == (30, 0.0)
    assert (bands[5]["donor_households"], bands[5]["observed_receipt"]) == (0, None)


def test_a_joint_record_keeps_the_donors_own_descriptions() -> None:
    """The ACS receipt records what the donor stored, not this module's text."""

    record = _stored(_joint_sample())
    record["reference_december"] = "2021-12-01"
    record["basis"] = "an older donor's basis text"
    rebuilt = snap_fill_asset_propensity_from_record(record)
    assert rebuilt.record() == record
    assert _joint_sample().record()["reference_december"] == "2022-12-01"


@pytest.mark.parametrize("minimum", [np.int64(1), True, 1.0, 0])
def test_measurement_refuses_a_minimum_that_is_not_a_positive_int(minimum) -> None:
    rows = _households([_person("a", 1)], copies=2)
    with pytest.raises(ValueError, match="positive integer sample minimum"):
        _measure(rows, minimum=minimum)


def test_measurement_refuses_weights_that_sum_past_the_float_range() -> None:
    rows = _households([_person("a", 1, weight=1e308)], copies=2)
    with pytest.raises(ValueError, match="past the float range"):
        _measure(rows, minimum=1)


def test_measurement_refuses_a_cell_sum_past_the_float_range() -> None:
    """All eight households share an income band, whose sum stays finite,
    while one asset cell's sum doesn't: every number the record holds is
    checked, not the total or a band alone."""

    top = np.finfo(np.float64).max
    big = 3.0 * 2.0**968
    weights = np.asarray([1.0, 1.0, 1.0, 1.0, big, 1.0, big, top])
    cell = weights > 1
    # Households sort by SSUID, so these weights keep this order.
    assert np.isfinite(weights.sum())
    with np.errstate(over="ignore"):
        assert np.isinf(weights[cell].sum())
    rows = pd.DataFrame(
        [
            _person(f"h{k}", 1, ratio=0.5, bank=0.0 if heavy else 500.0, weight=weight)
            for k, (weight, heavy) in enumerate(zip(weights, cell, strict=True))
        ]
    )
    with pytest.raises(ValueError, match="past the float range"):
        _measure(rows)


@pytest.mark.parametrize("receipts", [(1, 2), (2, 2)], ids=["one_receives", "none"])
def test_measurement_refuses_supported_weights_that_sum_past_the_float_range(
    receipts,
) -> None:
    """Each supported cell's weight is finite, but their sum across income
    bands isn't. With one cell receiving, the reference rate would be zero
    under a positive cell rate; with neither, zero by overflow. Both are
    refused, not a ZeroDivisionError or a silent rate."""

    rows = pd.DataFrame(
        [
            _person("h0", 1, ratio=0.5, weight=1e308, snap=receipts[0]),
            _person("h1", 1, ratio=1.1, weight=1e308, snap=receipts[1]),
        ]
    )
    with pytest.raises(ValueError, match="past the float range"):
        _measure(rows, minimum=1)


def test_measurement_refuses_a_receipt_rate_that_rounds_to_zero() -> None:
    """Each asset cell's recipient weighs 400 orders of magnitude less than its
    nonrecipient, so both cells' receipt rates round to zero: their factors
    would read 1 and 1, not 2/3 and 4/3."""

    rows = pd.DataFrame(
        [
            _person("a0", 1, weight=1e200),
            _person("a1", 1, weight=1e-200, snap=1),
            _person("b0", 1, bank=500.0, weight=1e200),
            _person("b1", 1, bank=500.0, weight=2e-200, snap=1),
        ]
    )
    with pytest.raises(ValueError, match="too far apart"):
        _measure(rows, minimum=2)


def test_measurement_refuses_a_reference_rate_that_rounds_to_zero() -> None:
    """Each cell's and band's rate is exact (1 and 0), but the reference rate
    across them rounds to zero, and the receiving cell's factor would divide
    by it."""

    rows = pd.DataFrame(
        [
            _person("a", 1, weight=1e-200, snap=1),
            _person("b", 1, ratio=1.3, weight=1e200),
        ]
    )
    with pytest.raises(ValueError, match="too far apart"):
        _measure(rows, minimum=1)


_TINY = float(np.finfo(np.float64).tiny)


def test_measurement_refuses_a_positive_cell_rate_below_the_smallest_normal() -> None:
    """A recipient weighing 1 beside a nonrecipient weighing 1e308 gives the
    cell a positive rate of about 1e-308, below the smallest normal float,
    where it has lost precision. Two recipients at the same income with more
    assets keep the income band's rate and the reference rate normal, so only
    the cell's own rate is refused."""

    assert 0 < 1 / 1e308 < _TINY < 201 / 1e308
    rows = pd.DataFrame(
        [
            _person("a0", 1, weight=1e308),
            _person("a1", 1, weight=1.0, snap=1),
            _person("b0", 1, weight=100.0, snap=1, bank=500.0),
            _person("b1", 1, weight=100.0, snap=1, bank=500.0),
        ]
    )
    with pytest.raises(ValueError, match="below the smallest normal float"):
        _measure(rows, minimum=2)


def test_measurement_refuses_a_positive_reference_rate_below_the_smallest_normal() -> (
    None
):
    """Each cell's and band's rate is exact (1 and 0), but the reference rate
    across them is a positive 1e-308, below the smallest normal float, and the
    receiving cell's factor would divide by it."""

    assert 0 < 1e-10 / 1e298 < _TINY
    rows = pd.DataFrame(
        [
            _person("a", 1, weight=1e-10, snap=1),
            _person("b", 1, ratio=1.3, weight=1e298),
        ]
    )
    with pytest.raises(ValueError, match="below the smallest normal float"):
        _measure(rows, minimum=1)


@pytest.mark.parametrize("moved_to_top_band", [False, True])
def test_a_joint_record_refuses_a_donor_with_no_measurement_sample(
    moved_to_top_band,
) -> None:
    """Measurement refuses a sample with no small household below 200% of
    poverty, so a record that holds none, or only one at 200% or more, is not
    one it wrote."""

    record = _stored(_measure(pd.DataFrame([_person("a", 1)])))
    cell = dict(record["bands"][0])
    gradient = dict(record["income_gradients"][0]["one_or_two"])
    record["bands"][0].update(donor_households=0, weight=0.0, observed_receipt=None)
    record["income_gradients"][0]["one_or_two"].update(
        households=0, weight=0.0, rate=None
    )
    if moved_to_top_band:
        top = 3 * len(SNAP_FILL_ASSET_BAND_LABELS)
        record["bands"][top].update(
            donor_households=cell["donor_households"],
            weight=cell["weight"],
            observed_receipt=cell["observed_receipt"],
        )
        record["income_gradients"][3]["one_or_two"].update(gradient)
    with pytest.raises(ValueError, match="measured no small household"):
        snap_fill_asset_propensity_from_record(record)


def test_a_joint_record_refuses_supported_weights_past_the_float_range() -> None:
    """With no supported cell receiving, the reference rate is zero and every
    factor 1. Supported weights summing past the float range would give the
    same zero rate, so the reader must refuse the sum itself."""

    rows = pd.concat(
        [
            _households([_person("a", 1)], copies=30),
            _households([_person("b", 1, ratio=1.3)], copies=30),
        ],
        ignore_index=True,
    )
    record = _stored(_measure(rows))
    assert record["reference_rate"] == 0.0
    assert {band["factor"] for band in record["bands"]} == {1.0}
    for index in (0, 12):
        record["bands"][index]["weight"] = 1e308
    with pytest.raises(ValueError, match="disagree"):
        snap_fill_asset_propensity_from_record(record)


def _asset_only(factors) -> SnapFillAssetOnlyPropensity:
    n = len(SNAP_FILL_ASSET_BAND_LABELS)
    return SnapFillAssetOnlyPropensity(
        factors=tuple(factors),
        donor_households=(50,) * n,
        observed_receipt=(0.5,) * n,
        expected_receipt=(0.5,) * n,
        state_fips=(6,),
    )


def test_an_asset_only_record_rebuilds_the_older_propensity() -> None:
    """A donor built before the joint table stored one factor per asset band."""

    propensity = _asset_only((1.5, 1.2, 0.8, 0.5, 0.3, 0.2))
    record = _stored(propensity)
    assert [band["band"] for band in record["bands"]] == list(
        SNAP_FILL_ASSET_BAND_LABELS
    )
    rebuilt = snap_fill_asset_propensity_from_record(record)
    assert isinstance(rebuilt, SnapFillAssetOnlyPropensity)
    assert rebuilt.record() == propensity.record()
    values = np.array([-10.0, np.nan, 0.0, 249.99, 250.0, 3_000.0, 49_999.0, 1e7])
    np.testing.assert_allclose(
        rebuilt.factor_for(values), [1.5, 1.5, 1.5, 1.5, 1.2, 0.5, 0.3, 0.2]
    )


def _edited_asset_only(edit) -> dict:
    record = _stored(_asset_only((1.5, 1.2, 0.8, 0.5, 0.3, 0.2)))
    edit(record)
    return record


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda r: r.pop("bands"), r"match neither.*missing \['bands'\]"),
        (lambda r: r.pop("neutral_bands"), r"missing \['neutral_bands'\]"),
        (lambda r: r.update(reference_rate=0.3), r"extra \['reference_rate'\]"),
        (lambda r: r.update(bands=[]), "no list of bands"),
        (lambda r: r["bands"][2].pop("factor"), r"band 2 needs.*missing \['factor'\]"),
        (
            lambda r: r["bands"][2].update(income_band="under_100"),
            r"band 2 needs.*extra \['income_band'\]",
        ),
        (lambda r: r["bands"][2].update(factor=0.0), "positive and finite"),
        (lambda r: r["bands"][2].update(donor_households=50.5), "integers"),
        (lambda r: r["bands"][2].update(lower=1_500.0), "starting where"),
        (lambda r: r["bands"][0].update(lower=-1.0), "run from 0"),
        # Edges that touch but go down would misband every value above them.
        (
            lambda r: (
                r["bands"][1].update(upper=100.0),
                r["bands"][2].update(lower=100.0),
            ),
            "rising",
        ),
        (lambda r: r["bands"][1].update(upper=[1_000.0]), "upper edge"),
        (lambda r: r["bands"][-1].update(upper=1e9), "one open top band"),
        (lambda r: r["bands"][1].update(upper=None), "one open top band"),
        (lambda r: r.update(min_households="30"), "wrong type"),
    ],
)
def test_a_malformed_asset_only_record_is_refused(edit, match) -> None:
    with pytest.raises(ValueError, match=match):
        snap_fill_asset_propensity_from_record(_edited_asset_only(edit))


# microcosm main at 7b5d0f9f33 (packages/microcosm-build/src/microcosm/build/
# us_runtime/snap_fill_asset_propensity.py, blob d5ef04efba7e), copied with
# ``self`` replaced by arguments: the asset-only record(), factor_for() and
# us_snap_unit_fill_propensity(). A donor that stored this shape must give
# its ACS units exactly the factors main gave them.
_MAIN_EDGES = (0.0, 250.0, 1_000.0, 3_000.0, 10_000.0, 50_000.0, math.inf)
_MAIN_LABELS = (
    "under_250",
    "250_to_1k",
    "1k_to_3k",
    "3k_to_10k",
    "10k_to_50k",
    "50k_plus",
)


def _main_record(factors, donor_households, observed, expected) -> dict:
    return {
        "basis": (
            "2023 SIPP December households under 200% of poverty in states "
            "whose BBCE has no asset test; receipt by liquid-asset band over "
            "receipt expected at each household's income-band rate"
        ),
        "reference_december": "2022-12-01",
        "state_fips": [4, 8, 53],
        "min_households": 30,
        "neutral_bands": ["50k_plus"],
        "bands": [
            {
                "band": label,
                "lower": _MAIN_EDGES[index],
                "upper": (
                    None
                    if math.isinf(_MAIN_EDGES[index + 1])
                    else _MAIN_EDGES[index + 1]
                ),
                "factor": factors[index],
                "donor_households": donor_households[index],
                "observed_receipt": observed[index],
                "expected_receipt": expected[index],
            }
            for index, label in enumerate(_MAIN_LABELS)
        ],
    }


def _main_factor_for(factors, liquid_assets: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(liquid_assets, dtype=np.float64), nan=0.0)
    values = np.maximum(values, 0.0)
    bands = np.searchsorted(_MAIN_EDGES, values, side="right") - 1
    bands = np.clip(bands, 0, len(factors) - 1)
    return np.asarray(factors, dtype=np.float64)[bands]


def _main_unit_fill_propensity(frame: Frame, factors) -> np.ndarray:
    if frame.schema != US_SCHEMA:
        raise ValueError("SNAP fill propensity requires the US schema.")
    person = frame.table("person")
    missing = [
        column
        for column in ("bank_account_assets", "stock_assets", "bond_assets")
        if column not in person
    ]
    if missing:
        raise ValueError(
            f"SNAP fill propensity needs the imputed asset columns {missing} "
            "on the person table (the scf_wealth stage)."
        )
    liquid = (
        person.loc[:, ["bank_account_assets", "stock_assets", "bond_assets"]]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .sum(axis=1)
    )
    by_household = liquid.groupby(person["person_household_id"].to_numpy()).sum()
    unit_household = person.groupby("person_spm_unit_id")["person_household_id"].first()
    spm_unit_ids = frame.table("spm_unit")["spm_unit_id"]
    unit_liquid = (
        unit_household.reindex(spm_unit_ids)
        .map(by_household)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    return _main_factor_for(factors, unit_liquid)


def _parity_frame(rng: np.random.Generator) -> Frame:
    """Households of one to three SPM units, each of one to four people, whose
    liquid assets land on, just under and just over every band edge, below
    zero, missing, and far above the top edge."""

    edges = np.array([0.0, 250.0, 1_000.0, 3_000.0, 10_000.0, 50_000.0])
    totals = np.concatenate(
        [edges, edges + 0.01, np.maximum(edges - 0.01, 0.0), [-500.0, 2e6, 7e8]]
    )
    rows, person_id, unit_id = [], 0, 0
    for household in range(1, 241):
        total = totals[household % len(totals)]
        members = []
        for _ in range(rng.integers(1, 4)):
            unit_id += 1
            members += [unit_id] * int(rng.integers(1, 5))
        rng.shuffle(members)
        # One member holds the whole amount, split over the three kinds; the
        # rest hold zero or a missing value, so the household sum is exact.
        for index, unit in enumerate(members):
            person_id += 1
            if index == 0:
                bank, stock, bond = total, 0.0, 0.0
                if household % 3 == 1:
                    bank, stock = 0.0, total
                elif household % 3 == 2:
                    bank, bond = 0.0, total
            else:
                bank = stock = bond = np.nan if person_id % 5 == 0 else 0.0
            rows.append(
                {
                    "person_id": person_id,
                    "person_household_id": household,
                    "person_spm_unit_id": unit,
                    "person_tax_unit_id": household + 1_000,
                    "person_family_id": household + 3_000,
                    "person_marital_unit_id": 100_000 + person_id,
                    "age": 40,
                    "bank_account_assets": bank,
                    "stock_assets": stock,
                    "bond_assets": bond,
                }
            )
    return _frame(pd.DataFrame(rows))


def test_an_asset_only_record_gives_mains_factors_exactly() -> None:
    """An old-shape record, as main's record() wrote it, read through the new
    reader, gives every SPM unit the factor main's own code gives it: compared
    exactly, not within a tolerance."""

    rng = np.random.default_rng(1712)
    factors = tuple(float(value) for value in rng.uniform(0.2, 2.0, 6))
    written = _main_record(
        factors,
        donor_households=(412, 97, 63, 58, 41, 12),
        observed=tuple(float(v) for v in rng.uniform(0.1, 0.6, 6)),
        expected=tuple(float(v) for v in rng.uniform(0.1, 0.6, 6)),
    )
    stored = json.loads(json.dumps(written, allow_nan=False))
    rebuilt = snap_fill_asset_propensity_from_record(stored)
    assert isinstance(rebuilt, SnapFillAssetOnlyPropensity)
    assert rebuilt.record() == stored

    frame = _parity_frame(rng)
    want = _main_unit_fill_propensity(frame, factors)
    got = us_snap_unit_fill_propensity(frame, rebuilt)
    assert got.dtype == want.dtype == np.float64
    assert np.array_equal(got, want)
    # Every band is reached, so every factor is compared.
    assert set(want.tolist()) == set(factors)


@pytest.mark.parametrize(
    "column", ["bank_account_assets", "stock_assets", "bond_assets"]
)
def test_an_asset_only_record_refuses_what_main_refuses(column) -> None:
    """Main's input refusals hold too: the same error for a missing asset
    column."""

    factors = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)
    rebuilt = snap_fill_asset_propensity_from_record(
        json.loads(
            json.dumps(
                _main_record(
                    factors,
                    donor_households=(412, 97, 63, 58, 41, 12),
                    observed=(0.3,) * 6,
                    expected=(0.3,) * 6,
                ),
                allow_nan=False,
            )
        )
    )
    person = _parity_frame(np.random.default_rng(3)).table("person")
    lacking = _frame(person.drop(columns=[column]))
    errors = []
    for read in (
        lambda: _main_unit_fill_propensity(lacking, factors),
        lambda: us_snap_unit_fill_propensity(lacking, rebuilt),
    ):
        with pytest.raises(ValueError) as caught:
            read()
        errors.append(str(caught.value))
    assert errors[0] == errors[1]
    assert column in errors[0]


def _household_with_assets(**columns: object) -> pd.DataFrame:
    """One person with $500 in stocks: the second asset band, $250 to $1,000."""
    assets = {"bank_account_assets": 0.0, "stock_assets": 500.0, "bond_assets": 0.0}
    return _one_person(employment_income_before_lsr=12_000.0).assign(
        **{**assets, **columns}
    )


_ASSET_COLUMNS = ("bank_account_assets", "stock_assets", "bond_assets")


@pytest.mark.parametrize("column", _ASSET_COLUMNS)
@pytest.mark.parametrize("present", [True, False], ids=["present", "missing"])
@pytest.mark.parametrize("kind", _NOT_AMOUNT_COLUMNS)
def test_the_joint_table_refuses_an_asset_column_type_that_holds_no_amounts(
    kind, present, column
) -> None:
    """A missing date would read as a large negative balance and a present one
    as a count of nanoseconds, either of which can move the household's band."""

    person = _household_with_assets()
    person[column] = _not_amounts(kind, person.index, present=present)
    with pytest.raises(ValueError, match=_names_among_refused(column)):
        us_snap_unit_fill_propensity(_frame(person), _joint_sample())


@pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning")
@pytest.mark.parametrize("dtype", _COMPLEX_FILLS.values(), ids=_COMPLEX_FILLS)
def test_the_joint_table_refuses_an_asset_column_with_a_complex_fill(dtype) -> None:
    person = _household_with_assets(bank_account_assets=_complex_fill(dtype))
    with pytest.raises(
        ValueError, match=r"asset inputs .*not finite numbers: {'bank_account_assets': 1}"
    ):
        us_snap_unit_fill_propensity(_frame(person), _joint_sample())


@pytest.mark.parametrize("column", _ASSET_COLUMNS)
@pytest.mark.parametrize("value", _NOT_AMOUNTS, ids=_NOT_AMOUNT_IDS)
def test_the_joint_table_refuses_an_asset_it_cannot_read(column, value) -> None:
    """It would read as zero, or put the household in the top band."""

    person = _household_with_assets(**{column: pd.Series([value], dtype=object)})
    with pytest.raises(
        ValueError, match=rf"asset inputs .*not finite numbers: {{'{column}': 1}}"
    ):
        us_snap_unit_fill_propensity(_frame(person), _joint_sample())


@pytest.mark.parametrize("case", ["one_person", "two_people", "two_finite_people"])
def test_the_joint_table_refuses_assets_that_sum_past_the_float_range(case) -> None:
    """Each amount is finite, but the household's sum isn't. Together the two
    people's balances come to nothing, which added in order they can't show.
    Each of the two finite people's totals is finite, and only the household's
    passes the float range."""

    big = 1e308
    if case == "one_person":
        person = _household_with_assets(bank_account_assets=big, stock_assets=big)
    elif case == "two_finite_people":
        person = _two_person_unit(
            {"bank_account_assets": big, "stock_assets": 0.0, "bond_assets": 0.0},
            {"bank_account_assets": big, "stock_assets": 0.0, "bond_assets": 0.0},
        )
    else:
        person = _two_person_unit(
            {"bank_account_assets": big, "stock_assets": big, "bond_assets": 0.0},
            {"bank_account_assets": -big, "stock_assets": -big, "bond_assets": 0.0},
        )
    with pytest.raises(ValueError, match="liquid assets sum past the float range"):
        us_snap_unit_fill_propensity(_frame(person), _joint_sample())


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, pd.NaT], ids=str)
def test_the_joint_table_reads_a_missing_asset_as_zero(missing) -> None:
    propensity = _joint_sample()
    want = us_snap_unit_fill_propensity(_frame(_household_with_assets()), propensity)
    for column in ("bank_account_assets", "bond_assets"):
        person = _household_with_assets(**{column: pd.Series([missing], dtype=object)})
        got = us_snap_unit_fill_propensity(_frame(person), propensity)
        assert np.array_equal(got, want)


@pytest.mark.parametrize("column", _ASSET_COLUMNS)
@pytest.mark.parametrize(
    "value",
    [
        pd.Series(["unknown"], dtype=object),
        pd.Series([math.inf]),
        pd.Series([pd.NaT], dtype="datetime64[ns]"),
        pd.Series([pd.Timedelta(days=1)], dtype="timedelta64[ns]"),
        pd.Series([1e308]),
        pd.Series([complex(500.0, math.nan)], dtype=object),
    ],
    ids=["text", "infinity", "missing_date", "duration", "huge", "complex_with_a_nan_part"],
)
def test_an_asset_only_record_still_converts_assets_as_main_does(column, value) -> None:
    """The joint table's refusals don't reach an older release's replay: it
    gives the factor main's own code gives, whatever the asset column holds."""

    factors = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)
    frame = _frame(_household_with_assets(**{column: value}))
    got = us_snap_unit_fill_propensity(frame, _asset_only(factors))
    assert np.array_equal(got, _main_unit_fill_propensity(frame, factors))


def test_a_missing_record_is_refused() -> None:
    with pytest.raises(ValueError, match="not a mapping"):
        snap_fill_asset_propensity_from_record(None)


def test_an_asset_only_propensity_reads_no_income_input() -> None:
    # Household 1 holds $3,300 (3k-10k) and household 2 $100 (under $250).
    # The frame carries no income leaf: the asset-only factor needs none, and
    # the joint table refuses the frame rather than read income as zero.
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "person_household_id": [1, 1, 2],
            "person_spm_unit_id": [10, 11, 20],
            "person_tax_unit_id": [1_001, 1_001, 1_002],
            "person_family_id": [3_001, 3_001, 3_002],
            "person_marital_unit_id": [4_001, 4_002, 4_003],
            "age": [42, 30, 28],
            "bank_account_assets": [2_000.0, 0.0, 100.0],
            "stock_assets": [0.0, 800.0, 0.0],
            "bond_assets": [500.0, 0.0, 0.0],
        }
    )
    frame = _frame(person)
    np.testing.assert_allclose(
        us_snap_unit_fill_propensity(
            frame, _asset_only((1.5, 1.2, 0.8, 0.5, 0.3, 0.2))
        ),
        [0.5, 0.5, 1.5],
    )
    with pytest.raises(ValueError, match="person inputs"):
        us_snap_unit_fill_propensity(frame, _joint_sample())
