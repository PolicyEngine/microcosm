"""SNAP take-up fill propensity by liquid assets (microcosm#1712 part 2)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SIPP_2023_REFERENCE_DECEMBER,
    SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS,
    SNAP_FILL_ASSET_BAND_LABELS,
    SnapFillAssetPropensity,
    measure_snap_fill_asset_propensity,
    snap_bbce_no_asset_test_state_fips,
    snap_fill_asset_propensity_from_record,
    us_snap_unit_fill_propensity,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights


def _person(
    ssuid,
    pnum,
    *,
    residence=1,
    state=6,
    ratio=0.5,
    snap=2,
    bank=0.0,
    weight=100.0,
    month=12,
    stocks=0.0,
) -> dict[str, object]:
    return {
        "SSUID": ssuid,
        "PNUM": pnum,
        "MONTHCODE": month,
        "ERESIDENCEID": residence,
        "WPFINWGT": weight,
        "TEHC_ST": state,
        "THINCPOV": ratio,
        "RSNAP_YRYN": snap,
        "TVAL_BANK": bank,
        "TVAL_STMF": stocks,
        "TVAL_BOND": 0.0,
    }


def _households(rows: list[dict[str, object]], *, copies: int) -> pd.DataFrame:
    """``copies`` households of each row pattern, distinct SSUIDs."""
    out = []
    for copy in range(copies):
        for row in rows:
            out.append({**row, "SSUID": f"{row['SSUID']}-{copy}"})
    return pd.DataFrame(out)


def test_propensity_is_observed_over_income_expected_receipt() -> None:
    # Below 100% of poverty: 40 households under $250, all receiving, and 40
    # with $20,000, none receiving -> band rate 0.5. In 100-130%: 40 under $250,
    # half receiving -> band rate 0.5, and no $20,000 households.
    rows = _households(
        [
            _person("a", 101, ratio=0.5, snap=1, bank=100.0),
            _person("b", 101, ratio=0.5, snap=2, bank=20_000.0),
            _person("c", 101, ratio=1.1, snap=1, bank=100.0),
            _person("d", 101, ratio=1.1, snap=2, bank=100.0),
        ],
        copies=40,
    )
    propensity = measure_snap_fill_asset_propensity(rows, no_asset_test_state_fips=[6])

    factors = dict(zip(SNAP_FILL_ASSET_BAND_LABELS, propensity.factors, strict=True))
    counts = dict(
        zip(SNAP_FILL_ASSET_BAND_LABELS, propensity.donor_households, strict=True)
    )
    # Under $250: observed (40 + 40) / 120, expected 0.5 everywhere -> 4/3.
    assert factors["under_250"] == pytest.approx((80 / 120) / 0.5)
    # $10k-$50k: observed 0, so the band is neutral rather than zero.
    assert factors["10k_to_50k"] == 1.0
    assert counts["under_250"] == 120 and counts["10k_to_50k"] == 40
    assert "10k_to_50k" in propensity.neutral_bands
    # Bands with no donors are neutral too.
    assert factors["50k_plus"] == 1.0 and counts["50k_plus"] == 0


def test_households_split_by_december_residence_and_sum_members() -> None:
    # One sample unit at two residences: residence 1 has two members whose
    # banks sum to $600 (the 250-1k band) and receives; residence 2 holds
    # $5,000 and does not. Grouping by SSUID alone would merge them.
    base = [
        _person("s", 101, residence=1, snap=1, bank=300.0),
        _person("s", 102, residence=1, snap=2, bank=300.0),
        _person("s", 103, residence=2, snap=2, bank=5_000.0),
    ]
    rows = _households(base, copies=40)
    propensity = measure_snap_fill_asset_propensity(
        rows, no_asset_test_state_fips=[6], min_households=1
    )
    counts = dict(
        zip(SNAP_FILL_ASSET_BAND_LABELS, propensity.donor_households, strict=True)
    )
    observed = dict(
        zip(SNAP_FILL_ASSET_BAND_LABELS, propensity.observed_receipt, strict=True)
    )
    assert counts["250_to_1k"] == 40 and counts["3k_to_10k"] == 40
    assert observed["250_to_1k"] == 1.0 and observed["3k_to_10k"] == 0.0


def test_other_states_high_income_and_other_months_are_left_out() -> None:
    rows = pd.concat(
        [
            _households([_person("in", 101, snap=1, bank=100.0)], copies=40),
            _households([_person("out", 101, state=16, snap=2)], copies=40),
            _households([_person("rich", 101, ratio=2.5, snap=2)], copies=40),
            _households([_person("nov", 101, month=11, snap=2)], copies=40),
        ]
    )
    propensity = measure_snap_fill_asset_propensity(rows, no_asset_test_state_fips=[6])
    assert sum(propensity.donor_households) == 40
    assert propensity.state_fips == (6,)


def test_measurement_refuses_missing_columns_and_empty_inputs() -> None:
    rows = _households([_person("a", 101)], copies=2)
    with pytest.raises(ValueError, match="lack columns"):
        measure_snap_fill_asset_propensity(
            rows.drop(columns=["THINCPOV"]), no_asset_test_state_fips=[6]
        )
    with pytest.raises(ValueError, match="at least one no-asset-test state"):
        measure_snap_fill_asset_propensity(rows, no_asset_test_state_fips=[])
    with pytest.raises(ValueError, match="no SIPP household"):
        measure_snap_fill_asset_propensity(rows, no_asset_test_state_fips=[36])


def test_source_columns_cover_the_measurement() -> None:
    assert set(SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS) == set(_person("a", 1))
    assert SIPP_2023_REFERENCE_DECEMBER == "2022-12-01"


def test_no_asset_test_states_are_the_infinite_limits_of_states_and_dc() -> None:
    limits = {
        "AL": math.inf,
        "AK": -math.inf,  # no BBCE
        "ID": 5_000.0,  # an asset test
        "DC": math.inf,
        "GU": math.inf,  # outside the SIPP frame
    }
    assert snap_bbce_no_asset_test_state_fips(limits) == (1, 11)


def _propensity(factors) -> SnapFillAssetPropensity:
    n = len(SNAP_FILL_ASSET_BAND_LABELS)
    return SnapFillAssetPropensity(
        factors=tuple(factors),
        donor_households=(50,) * n,
        observed_receipt=(0.5,) * n,
        expected_receipt=(0.5,) * n,
        state_fips=(6,),
    )


def test_factor_for_reads_left_closed_bands_and_floors_at_zero() -> None:
    propensity = _propensity((1.5, 1.2, 0.8, 0.5, 0.3, 0.2))
    values = np.array([-10.0, np.nan, 0.0, 249.99, 250.0, 3_000.0, 49_999.0, 1e7])
    np.testing.assert_allclose(
        propensity.factor_for(values), [1.5, 1.5, 1.5, 1.5, 1.2, 0.5, 0.3, 0.2]
    )


def test_propensity_refuses_nonpositive_factors() -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        _propensity((1.0, 1.0, 0.0, 1.0, 1.0, 1.0))


def test_record_lists_each_band_with_its_factor() -> None:
    record = _propensity((1.5, 1.2, 0.8, 0.5, 0.3, 0.2)).record()
    assert record["reference_december"] == "2022-12-01"
    assert [band["band"] for band in record["bands"]] == list(
        SNAP_FILL_ASSET_BAND_LABELS
    )
    assert record["bands"][0]["factor"] == 1.5
    assert record["bands"][-1]["upper"] is None


def test_a_record_rebuilds_the_propensity_it_describes() -> None:
    """microcosm#1712 part B: the ACS local lane reads the donor's factors
    back from the record its us_snap_state_take_up.json holds."""

    propensity = _propensity((1.5, 1.2, 0.8, 0.5, 0.3, 0.2))
    record = json.loads(json.dumps(propensity.record()))
    rebuilt = snap_fill_asset_propensity_from_record(record)
    assert rebuilt.record() == propensity.record()
    values = np.array([0.0, 249.99, 250.0, 3_000.0, 49_999.0, 1e7])
    np.testing.assert_array_equal(
        rebuilt.factor_for(values), propensity.factor_for(values)
    )


def _edited(edit) -> dict:
    record = json.loads(
        json.dumps(_propensity((1.5, 1.2, 0.8, 0.5, 0.3, 0.2)).record())
    )
    edit(record)
    return record


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda r: r.pop("bands"), "incomplete or malformed"),
        (lambda r: r.update(bands=[]), "no list of bands"),
        (lambda r: r["bands"][2].pop("factor"), "band is incomplete"),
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
def test_a_malformed_record_is_refused(edit, match) -> None:
    with pytest.raises(ValueError, match=match):
        snap_fill_asset_propensity_from_record(_edited(edit))


def test_a_missing_record_is_refused() -> None:
    with pytest.raises(ValueError, match="not a mapping"):
        snap_fill_asset_propensity_from_record(None)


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
    # Household 1 has two SPM units; the head carries the household's $5,000,
    # so both units read the 3k-10k band. Household 2 holds $100.
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "person_household_id": [1, 1, 2],
            "person_spm_unit_id": [10, 11, 20],
            "person_tax_unit_id": [1_001, 1_001, 1_002],
            "person_family_id": [3_001, 3_001, 3_002],
            "person_marital_unit_id": [4_001, 4_002, 4_003],
            "bank_account_assets": [4_000.0, 0.0, 100.0],
            "stock_assets": [1_000.0, 0.0, 0.0],
            "bond_assets": [0.0, 0.0, 0.0],
        }
    )
    propensity = _propensity((1.5, 1.2, 0.8, 0.5, 0.3, 0.2))
    np.testing.assert_allclose(
        us_snap_unit_fill_propensity(_frame(person), propensity), [0.5, 0.5, 1.5]
    )
    with pytest.raises(ValueError, match="imputed asset columns"):
        us_snap_unit_fill_propensity(
            _frame(person.drop(columns=["bond_assets"])), propensity
        )
