"""SNAP take-up fill propensity by reported income and liquid assets (microcosm#1712 part 2)."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SIPP_2023_REFERENCE_DECEMBER,
    SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS,
    measure_snap_fill_asset_propensity,
    snap_bbce_measurement_state_fips,
    us_snap_unit_fill_propensity,
    us_snap_unit_income_ratio,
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
        "TVAL_BOND": 0.0,
    }


def _households(rows: list[dict[str, object]], *, copies: int) -> pd.DataFrame:
    """``copies`` households of each row pattern, distinct SSUIDs."""
    out = []
    for copy in range(copies):
        for row in rows:
            out.append({**row, "SSUID": f"{row['SSUID']}-{copy}"})
    return pd.DataFrame(out)


def _measure(rows, *, minimum=30):
    return measure_snap_fill_asset_propensity(
        rows, measurement_state_fips=[6], min_households=minimum
    )


def test_joint_receipt_weights_and_sparse_fallback() -> None:
    # Supported cells, equally weighted in total, with receipt .75, .5, .25.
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
    sparse = _households([_person("s", 1, bank=1000, snap=1)], copies=29)
    propensity = _measure(pd.concat([rows, sparse]))
    assert propensity.reference_rate == pytest.approx(0.5)
    np.testing.assert_allclose(
        propensity.factor_for(
            np.array([-1, np.nan, 249.99, 250, 1000, 0, 0, 0]),
            np.array([0, 0, 0.99, 0, 0, 1, 1.3, 2]),
        ),
        [1.5, 1.5, 1.5, 1, 0.5, 0.5, 0.5, 1],
    )
    record = propensity.record()
    json.dumps(record, allow_nan=False)
    assert record["reference_december"] == "2022-12-01"
    assert len(record["bands"]) == 24
    assert record["bands"][2]["donor_households"] == 29
    assert record["bands"][2]["fallback"] == "sparse"
    assert record["bands"][2]["factor"] <= record["bands"][12]["factor"]
    assert record["bands"][-1]["fallback"] == "above_gross_limit"
    with pytest.raises(ValueError, match="positive and finite"):
        replace(propensity, factors=(0.0,) * 24)


def test_households_split_by_december_residence_and_sum_members() -> None:
    # Summing both transfers moves the two-person household below 100%.
    # The first PNUM supplies its weight even when the second reports SNAP.
    rows = _households(
        [
            _person("s", 102, residence=1, snap=1, bank=300, ratio=1.4, transfers=300),
            _person(
                "s", 101, residence=1, weight=4, bank=300, ratio=1.4, transfers=200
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
            "age": [42, 30, 28],
            "employment_income_before_lsr": [0, 18_000, 0],
            "bank_account_assets": [4_000.0, 0.0, 100.0],
            "stock_assets": [1_000.0, 0.0, 0.0],
            "bond_assets": [0.0, 0.0, 0.0],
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
        us_snap_unit_fill_propensity(_frame(person), propensity), [2 / 3, 4 / 3, 4 / 3]
    )
    with pytest.raises(ValueError, match="imputed asset columns"):
        us_snap_unit_fill_propensity(
            _frame(person.drop(columns=["bond_assets"])), propensity
        )


def test_unit_income_uses_only_reported_leaves_in_spm_unit_order() -> None:
    # Two units sharing one household, deliberately out of unit order.
    person = pd.DataFrame(
        {
            "person_id": [2, 1],
            "person_household_id": [1, 1],
            "person_spm_unit_id": [20, 10],
            "person_tax_unit_id": [1001, 1001],
            "person_family_id": [3001, 3001],
            "person_marital_unit_id": [4001, 4002],
            "age": [30, 64],
            "employment_income_before_lsr": [14_000, 10_000],
            "self_employment_income_before_lsr": [-500, 0],
            "tax_exempt_ira_distributions": [100, 0],
            "keogh_distributions": [200, 0],
            "strike_benefits": [300, 0],
            "miscellaneous_income": [400, 0],
            "taxable_interest_income": [20, 0],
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
    frame = _frame(person).with_columns(
        "spm_unit",
        snap_gross_income=100_000,
        snap_net_income=80_000,
        spm_unit_net_income=95_000,
    )
    np.testing.assert_allclose(us_snap_unit_income_ratio(frame), [1, 1])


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
            "is_related_to_head_or_spouse": [1, 1, 1, 1, 1, 1, 0, 1],
            "employment_income_before_lsr": [6_000, 0, 10_000, 1_000, 0, 0, 0, 0],
            "social_security_retirement": [0, 3_000, 0, 0, 8_000, 0, 0, 9_000],
        }
    )
    np.testing.assert_allclose(
        us_snap_unit_income_ratio(_frame(person)),
        [
            9_000 / thresholds[10, 0],
            11_000 / thresholds[1, 1],
            8_000 / thresholds[2, 1],
            9_000 / thresholds[9, 0],
        ],
    )
