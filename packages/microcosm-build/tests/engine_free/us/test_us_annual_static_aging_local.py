"""Annual candidates of a local-area build: the County Files' 2026 and 2027.

The builder projects a build of ``microcosm-us-2024-local`` from its folder,
its H5 checked against the build's manifest, and writes each requested year in
the base's own fixed nullable layout. These tests run the real builder on a
real fixed-format base with every engine touchpoint stood in for
(``test_support.microcosm_build.us_annual_local``); static aging is the real
operator unless a test says otherwise.
"""

from __future__ import annotations

import gc
import json
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
import weakref
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.build import us_annual_static_aging as annual
from microcosm.calibrate import (
    ColumnGroup,
    DemographicProjection,
    RakingInfeasibleError,
    cbo_population_projection,
    ssa_population_projection,
)
from test_support.microcosm_build.us_annual_local import (
    CBO_GROWTH,
    HOUSEHOLD_GEOGRAPHY,
    LOCAL_BUILD,
    LOCAL_DATASET,
    LOCAL_FILE,
    LOCAL_RELEASE,
    MONETARY,
    PERSON_ATTRIBUTES,
    ROOT_ATTRIBUTES,
    Household,
    default_households,
    install_engine_stand_ins,
    local_build_kwargs,
    local_frame,
    multi_year_export,
    provenance_map,
    read_tables,
    scaling_static_aging,
    sha256,
    uprating_map,
    write_cbo_csv,
    write_local_base,
    write_local_build_folder,
)

_PROPERTY = settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


def _root_attributes(path: Path) -> dict[str, str]:
    with pd.HDFStore(path, "r") as store:
        return annual.local_root_attributes(store)


def _period(path: Path) -> list[int]:
    with pd.HDFStore(path, "r") as store:
        return store["_time_period"].tolist()


# --- The candidate --------------------------------------------------------------


def test_a_local_build_writes_exactly_the_requested_years_in_the_base_layout(
    tmp_path, monkeypatch
):
    from microcosm.build.us_runtime.h5_io import read_nullable_us_h5_metadata

    native = install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    base_h5 = kwargs["base_artifact_root"] / LOCAL_FILE
    base_sha = sha256(base_h5)

    manifest = annual.build_annual_static_aging(**kwargs, years=[2027, 2026])

    output = kwargs["output_dir"]
    assert {p.name for p in output.iterdir()} == {
        "annual_manifest.json",
        "build_status.json",
        "microcosm_us_2026_acs_local.h5",
        "microcosm_us_2027_acs_local.h5",
        "projection_2026.json",
        "projection_2027.json",
    }
    assert json.loads((output / "annual_manifest.json").read_text()) == manifest
    assert manifest["layout"] == "fixed_nullable"
    assert manifest["base"] == {
        "dataset": LOCAL_DATASET,
        "year": 2024,
        "parent_release": LOCAL_BUILD,
        "release": LOCAL_RELEASE,
        "path": str(base_h5),
        "sha256": base_sha,
    }
    assert manifest["settings"]["years"] == [2026, 2027]
    assert manifest["metadata"]["dataset_years"] == {
        LOCAL_DATASET: {
            "2024": LOCAL_DATASET,
            "2026": "microcosm_us_2026_acs_local",
            "2027": "microcosm_us_2027_acs_local",
        }
    }
    base_artifact = manifest["artifacts"][LOCAL_DATASET]
    assert base_artifact["source"] == "base_build"
    assert (base_artifact["path"], base_artifact["sha256"], base_artifact["year"]) == (
        LOCAL_FILE,
        base_sha,
        2024,
    )
    assert set(manifest["artifacts"]) == {
        LOCAL_DATASET,
        "microcosm_us_2026_acs_local",
        "microcosm_us_2027_acs_local",
    }
    base = read_tables(base_h5)
    for year in (2026, 2027):
        name = f"microcosm_us_{year}_acs_local"
        record = manifest["artifacts"][name]
        path = output / record["path"]
        assert record["sha256"] == sha256(path)
        assert record["year"] == year
        assert record["projection_receipt"]["sha256"] == sha256(
            output / record["projection_receipt"]["path"]
        )
        assert read_nullable_us_h5_metadata(path) == dict(annual.LOCAL_BASE_METADATA)
        assert _period(path) == [year]
        assert _root_attributes(path) == ROOT_ATTRIBUTES
        projected = read_tables(path)
        for entity, table in base.items():
            assert list(projected[entity].columns) == list(table.columns)
            assert len(projected[entity]) == len(table)
        for column in HOUSEHOLD_GEOGRAPHY:
            pd.testing.assert_series_equal(
                projected["household"][column], base["household"][column]
            )
        for column in PERSON_ATTRIBUTES:
            pd.testing.assert_series_equal(
                projected["person"][column], base["person"][column]
            )
        weights = projected["household"]["household_weight"].to_numpy()
        assert np.isfinite(weights).all() and (weights > 0).all()
        assert not np.array_equal(
            projected["person"]["employment_income_before_lsr"],
            base["person"]["employment_income_before_lsr"],
        )
        receipt = json.loads((output / f"projection_{year}.json").read_text())
        shares = receipt["geography_shares"]
        assert set(shares) == {"state_fips", "county_fips_2023"}
        assert sum(
            v["base_share"] for v in shares["state_fips"]["values"].values()
        ) == (pytest.approx(1.0))
    assert [(p.name, year) for p, year, _ in native] == [
        ("microcosm_us_2026_acs_local.h5", 2026),
        ("microcosm_us_2027_acs_local.h5", 2027),
    ]
    assert json.loads((output / "build_status.json").read_text()) == {
        "status": "complete",
        "completed_years": [2026, 2027],
    }


def test_without_years_a_local_build_writes_every_year_after_its_base(
    tmp_path, monkeypatch
):
    install_engine_stand_ins(monkeypatch, static_aging=scaling_static_aging())
    kwargs = local_build_kwargs(tmp_path, root_attributes=None)

    manifest = annual.build_annual_static_aging(**kwargs)

    assert sorted(p.name for p in kwargs["output_dir"].glob("*.h5")) == [
        "microcosm_us_2025_acs_local.h5",
        "microcosm_us_2026_acs_local.h5",
        "microcosm_us_2027_acs_local.h5",
    ]
    assert manifest["settings"]["years"] == [2025, 2026, 2027]
    assert (
        _root_attributes(kwargs["output_dir"] / "microcosm_us_2025_acs_local.h5") == {}
    )


def _cps_cell(age: int) -> int:
    """The CPS age band, written out here rather than read from the builder."""
    return 80 if 80 <= age <= 84 else min(age, 85)


def _nonuniform_ssa(kwargs: dict) -> pd.DataFrame:
    """Rewrite the fixture's SSA table so every cell grows at its own rate."""
    ssa = pd.read_csv(kwargs["ssa_csv"])
    for year in (2025, 2026, 2027):
        rows = ssa.Year == year
        age = ssa.loc[rows, "Age"].to_numpy()
        ssa.loc[rows, "M Tot"] *= (1 + 0.001 + age % 11 / 1000) ** (year - 2024)
        ssa.loc[rows, "F Tot"] *= (1 + 0.002 + age % 7 / 1000) ** (year - 2024)
    ssa.to_csv(kwargs["ssa_csv"], index=False)
    kwargs["ssa_sha256"] = sha256(kwargs["ssa_csv"])
    return ssa


def test_each_year_calibrates_the_base_to_its_own_cells_and_solves_total_factors(
    tmp_path, monkeypatch
):
    """Nonuniform cell targets, total and index factors, base inputs, lifetimes.

    Every expected value is computed here from the raw SSA table and the base
    H5. Each year's calibration must start from the base's own weights and
    values, not the previous year's, and no completed year's tables may
    survive into the next year's work.
    """
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    ssa = _nonuniform_ssa(kwargs)
    base = read_tables(kwargs["base_artifact_root"] / LOCAL_FILE)
    person, household = base["person"], base["household"]
    base_weights = household["household_weight"].to_numpy()
    base_wages = person["employment_income_before_lsr"].to_numpy()
    member_of = person["person_household_id"].to_numpy() - 1
    base_person_weights = base_weights[member_of]
    ssa["cell"] = [_cps_cell(age) for age in ssa.Age]
    ssa_cells = ssa.groupby(["Year", "cell"])[["M Tot", "F Tot"]].sum()
    person_cells = np.array([_cps_cell(age) for age in person["age"]])
    female = person["is_female"].to_numpy()

    calibrated_tables: list = []
    exported_tables: list = []
    calls: list = []
    real_static_aging = annual.static_aging

    def checking_static_aging(frame, **options):
        gc.collect()
        assert all(ref() is None for ref in exported_tables), (
            "the previous year's tables survived into the next calibration"
        )
        np.testing.assert_array_equal(
            frame.weights_for("household").values, base_weights
        )
        np.testing.assert_array_equal(
            frame.person["employment_income_before_lsr"], base_wages
        )
        calls.append(options["years"])
        result = real_static_aging(frame, **options)
        (year,) = options["years"]
        calibrated_frame = result.year(year).calibration.frame
        calibrated_tables[:] = [weakref.ref(calibrated_frame._tables["person"])]
        return result

    def checking_export(frame, base_year, years):
        gc.collect()
        assert all(ref() is None for ref in calibrated_tables), (
            "the calibration's tables survived into the export"
        )
        result = multi_year_export(frame, base_year, years)
        (year,) = years
        exported_tables[:] = [
            weakref.ref(getattr(result.datasets[year], entity))
            for entity in frame.entities
        ]
        return result

    monkeypatch.setattr(annual, "static_aging", checking_static_aging)
    monkeypatch.setattr(annual, "multi_year_dataset", checking_export)

    annual.build_annual_static_aging(**kwargs, years=[2026, 2027])

    assert calls == [(2026,), (2027,)]
    gc.collect()
    assert all(ref() is None for ref in exported_tables)
    growths = set()
    for year in (2026, 2027):
        output = kwargs["output_dir"]
        receipt = json.loads((output / f"projection_{year}.json").read_text())
        for cell in receipt["demographic_fit"]:
            age, is_female = cell["_ssa_age_cell"], cell["is_female"]
            chosen = (person_cells == age) & (female == is_female)
            expected_base = base_person_weights[chosen].sum()
            sex = "F Tot" if is_female else "M Tot"
            growth = ssa_cells.loc[(year, age), sex] / ssa_cells.loc[(2024, age), sex]
            growths.add(round(float(growth), 12))
            np.testing.assert_allclose(cell["base"], expected_base, rtol=1e-13)
            np.testing.assert_allclose(
                cell["target"], expected_base * growth, rtol=1e-13
            )
        projected = read_tables(output / f"microcosm_us_{year}_acs_local.h5")
        weights = projected["household"]["household_weight"].to_numpy()[member_of]
        wage_growth = 1.04 ** (year - 2024)
        base_total = (base_person_weights * base_wages).sum()
        reweighted_total = (weights * base_wages).sum()
        # The reweighting moved the total, so the factor is not the plain growth.
        assert not np.isclose(reweighted_total, base_total)
        np.testing.assert_allclose(
            receipt["factors"]["employment_income_before_lsr"],
            wage_growth * base_total / reweighted_total,
            rtol=1e-13,
        )
        np.testing.assert_allclose(
            (weights * projected["person"]["employment_income_before_lsr"]).sum(),
            base_total * wage_growth,
            rtol=1e-13,
        )
        np.testing.assert_allclose(
            projected["person"]["self_employment_income_before_lsr"],
            person["self_employment_income_before_lsr"] * 1.03 ** (year - 2024),
            rtol=1e-13,
        )
    assert len(growths) > 2, "the cells must grow at different rates"


def test_a_custom_weight_cap_reaches_the_calibration_and_binds(tmp_path, monkeypatch):
    """A cap below every target's growth holds each weight at the cap, no higher."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cap = 1.0001
    caps: list = []
    real_static_aging = annual.static_aging

    def recording_static_aging(frame, **options):
        caps.append(options["max_weight_ratio"])
        return real_static_aging(frame, **options)

    monkeypatch.setattr(annual, "static_aging", recording_static_aging)
    base = read_tables(kwargs["base_artifact_root"] / LOCAL_FILE)
    base_weights = base["household"]["household_weight"].to_numpy()

    manifest = annual.build_annual_static_aging(
        **kwargs, years=[2026, 2027], max_weight_ratio=cap
    )

    assert caps == [cap, cap]
    assert manifest["settings"]["max_weight_ratio"] == cap
    for year in (2026, 2027):
        path = kwargs["output_dir"] / f"microcosm_us_{year}_acs_local.h5"
        ratio = read_tables(path)["household"]["household_weight"].to_numpy()
        ratio = ratio / base_weights
        assert ratio.max() <= cap * (1 + 1e-6)
        assert ratio.max() >= cap * (1 - 1e-6), "the cap must bind"


# --- Properties -------------------------------------------------------------------

_households = st.lists(
    st.builds(
        Household,
        state=st.sampled_from([1, 6, 9, 36, 48]),
        county=st.integers(1, 999),
        weight=st.floats(0.5, 5_000.0, allow_nan=False, allow_infinity=False),
        members=st.lists(
            st.tuples(
                st.integers(0, 99),
                st.booleans(),
                st.booleans(),
                st.integers(0, 9999),
                st.integers(0, 9999),
                st.floats(0, 250_000, allow_nan=False, allow_infinity=False),
                st.floats(-50_000, 50_000, allow_nan=False, allow_infinity=False),
            ),
            min_size=1,
            max_size=3,
        ).map(tuple),
    ),
    min_size=1,
    max_size=6,
)
_years = st.sets(st.sampled_from([2025, 2026, 2027]), min_size=1)


@_PROPERTY
@given(households=_households, years=_years)
def test_for_all_households_geography_ids_and_rows_carry_and_weights_stay_positive(
    monkeypatch, households, years
):
    """For every household, each projected year's geography equals the base's.

    Row counts, ids and memberships are identical across years, the written
    years are exactly the requested ones, and projected weights are positive
    and finite. Static aging is the real operator.
    """
    install_engine_stand_ins(monkeypatch)
    with tempfile.TemporaryDirectory() as directory:
        kwargs = local_build_kwargs(Path(directory), households)
        manifest = annual.build_annual_static_aging(**kwargs, years=iter(sorted(years)))
        output = kwargs["output_dir"]
        assert sorted(p.name for p in output.glob("*.h5")) == sorted(
            f"microcosm_us_{year}_acs_local.h5" for year in years
        )
        assert manifest["settings"]["years"] == sorted(years)
        base = read_tables(kwargs["base_artifact_root"] / LOCAL_FILE)
        for year in years:
            projected = read_tables(output / f"microcosm_us_{year}_acs_local.h5")
            for entity, table in base.items():
                assert len(projected[entity]) == len(table)
                identity = [
                    c
                    for c in table.columns
                    if c == f"{entity}_id" or c.startswith("person_")
                ]
                pd.testing.assert_frame_equal(
                    projected[entity][identity], table[identity], check_exact=True
                )
            pd.testing.assert_frame_equal(
                projected["household"][list(HOUSEHOLD_GEOGRAPHY)],
                base["household"][list(HOUSEHOLD_GEOGRAPHY)],
                check_exact=True,
            )
            pd.testing.assert_frame_equal(
                projected["person"][list(PERSON_ATTRIBUTES)],
                base["person"][list(PERSON_ATTRIBUTES)],
                check_exact=True,
            )
            weights = projected["household"]["household_weight"].to_numpy()
            assert np.isfinite(weights).all()
            assert (weights > 0).all()


@_PROPERTY
@given(data=st.data(), ledger=st.booleans())
def test_a_base_whose_manifest_or_ledger_differs_from_its_h5_is_refused(
    monkeypatch, data, ledger
):
    """Any one changed byte of the H5, against the digest the build's
    manifest (or its ledger) records, refuses the build before anything is
    written."""
    install_engine_stand_ins(monkeypatch)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        kwargs = local_build_kwargs(tmp)
        h5 = kwargs["base_artifact_root"] / LOCAL_FILE
        original = sha256(h5)
        if ledger:
            # The manifest matches; the ledger lists another digest.
            other = data.draw(
                st.text("0123456789abcdef", min_size=64, max_size=64).filter(
                    lambda digest: digest != original
                )
            )
            shutil.rmtree(kwargs["base_build_dir"].parent)
            write_local_build_folder(
                kwargs["base_artifact_root"], h5, ledger_sha256=other
            )
            match = "sha256sums.txt"
        else:
            # The manifest pins the original bytes; one byte changes.
            raw = bytearray(h5.read_bytes())
            offset = data.draw(st.integers(0, len(raw) - 1))
            raw[offset] ^= data.draw(st.integers(1, 255))
            h5.write_bytes(bytes(raw))
            assert sha256(h5) != original
            match = "do not match"
        with pytest.raises(ValueError, match=match):
            annual.build_annual_static_aging(**kwargs, years=[2026, 2027])
        assert not kwargs["output_dir"].exists()


@settings(max_examples=200, deadline=None)
@given(
    base_year=st.integers(1990, 2100),
    span=st.integers(1, 15),
    data=st.data(),
)
def test_projection_years_are_exactly_the_requested_years(base_year, span, data):
    end_year = base_year + span
    window = list(range(base_year + 1, end_year + 1))
    chosen = data.draw(st.lists(st.sampled_from(window), min_size=1, unique=True))
    assert annual.projection_years(base_year, end_year, chosen) == tuple(sorted(chosen))
    assert annual.projection_years(base_year, end_year) == tuple(window)
    names = annual.annual_dataset_names(
        base_year, end_year, line=annual.LOCAL_LINE, years=iter(chosen)
    )
    assert names == {
        base_year: f"microcosm_us_{base_year}_acs_local",
        **{year: f"microcosm_us_{year}_acs_local" for year in chosen},
    }
    outside = data.draw(
        st.integers(base_year - 50, end_year + 50).filter(
            lambda year: not base_year < year <= end_year
        )
    )
    for bad in ([], [*chosen, chosen[0]], [*chosen, outside], [True]):
        with pytest.raises(ValueError, match="years must be"):
            annual.projection_years(base_year, end_year, bad)


def test_the_national_names_are_unchanged_by_the_local_line():
    assert annual.annual_dataset_names(2024, 2026) == {
        2024: "microcosm_us_2024",
        2025: "microcosm_us_2025",
        2026: "microcosm_us_2026",
    }
    assert annual.annual_dataset_names(2024, 2027, years=[2026]) == {
        2024: "microcosm_us_2024",
        2026: "microcosm_us_2026",
    }
    with pytest.raises(ValueError, match="base_dataset"):
        annual.annual_dataset_names(
            2024,
            2027,
            line=annual.LOCAL_LINE,
            base_dataset="microcosm_us_2025_acs_local",
        )


@settings(max_examples=200, deadline=None)
@given(
    ages=st.lists(st.integers(0, 120), min_size=1, max_size=50),
    bad=st.sampled_from([-1.0, 40.5, float("nan"), float("inf")]),
)
def test_age_cells_band_single_year_and_cps_coded_ages_alike(ages, bad):
    cells = annual.age_cells(pd.Series(ages, dtype="float64"))
    expected = [80 if 80 <= a <= 84 else min(a, 85) for a in ages]
    assert cells.tolist() == expected
    with pytest.raises(ValueError, match="whole nonnegative"):
        annual.age_cells(pd.Series([*ages, bad]))


@settings(max_examples=200, deadline=None)
@given(
    column=st.sampled_from(
        sorted(annual.GEOGRAPHY_COLUMNS)
        + ["congressional_district_geoid__2025", "age", "is_female", "is_disabled"]
        + [
            "detailed_occupation_recode",
            "industry_code",
            "worked_last_year",
            "relationship_to_household_head",
        ]
    ),
    others=st.lists(st.sampled_from(MONETARY), unique=True),
)
def test_a_factor_on_geography_or_a_person_attribute_is_refused(column, others):
    annual.refuse_protected_factors(others, what="the map")
    with pytest.raises(ValueError, match="carry unchanged"):
        annual.refuse_protected_factors([*others, column], what="the map")


@settings(max_examples=100, deadline=None)
@given(data=st.data())
def test_a_changed_carried_column_is_refused_and_a_factored_one_is_not(data):
    frame = local_frame(default_households())
    entity = data.draw(st.sampled_from(["person", "household"]))
    table = frame.table(entity)
    column = data.draw(st.sampled_from(list(table.columns)))
    row = data.draw(st.integers(0, len(table) - 1))
    projected = {name: frame.table(name).copy() for name in frame.entities}
    projected["household"]["household_weight"] = frame.weights_for("household").values
    annual.check_carried_columns(frame, projected, factored=())
    changed = projected[entity][column].copy()
    value = changed.iloc[row]
    changed.iloc[row] = (
        (not value)
        if isinstance(value, (bool, np.bool_))
        else value + 1
        if isinstance(value, (int, float, np.number))
        else f"{value}x"
    )
    projected[entity][column] = changed
    with pytest.raises(ValueError, match="differs from the base"):
        annual.check_carried_columns(frame, projected, factored=())
    annual.check_carried_columns(frame, projected, factored={column})


@settings(max_examples=100, deadline=None)
@given(
    weights=st.lists(st.floats(0.1, 1e4, allow_nan=False), min_size=5, max_size=5),
    scale=st.floats(0.2, 5.0, allow_nan=False),
)
def test_share_drift_is_zero_under_uniform_scaling_and_shares_sum_to_one(
    weights, scale
):
    households = local_frame(default_households()).table("household")
    base = np.array(weights)
    drift = annual.geography_share_drift(households, base, base * scale)
    assert set(drift) == {"state_fips", "county_fips_2023"}
    for summary in drift.values():
        assert summary["max_abs_share_change"] == pytest.approx(0.0, abs=1e-12)
        assert sum(v["projected_share"] for v in summary["values"].values()) == (
            pytest.approx(1.0)
        )
        assert summary["value_count"] == len(summary["values"])


@pytest.mark.parametrize("vintage", ["county_fips_2023", "county_fips"])
def test_share_drift_reports_each_county_s_change_under_nonuniform_weights(vintage):
    """Two counties of one state, weights [1, 1] to [1, 3]."""
    households = pd.DataFrame(
        {
            "state_fips": [6, 6],
            "county_fips_2023": ["06001", "06003"],
            "county_fips": ["06005", "06007"],
        }
    )
    if vintage == "county_fips":
        households = households.drop(columns="county_fips_2023")
    drift = annual.geography_share_drift(
        households, np.array([1.0, 1.0]), np.array([1.0, 3.0])
    )
    assert set(drift) == {"state_fips", vintage}
    county = drift[vintage]
    codes = households[vintage].tolist()
    assert county["value_count"] == 2
    assert county["max_abs_share_change"] == pytest.approx(0.25)
    for code, projected in zip(codes, (0.25, 0.75), strict=True):
        assert county["values"][code]["base_share"] == pytest.approx(0.5)
        assert county["values"][code]["projected_share"] == pytest.approx(projected)
    state = drift["state_fips"]
    assert state["values"]["6"] == {"base_share": 1.0, "projected_share": 1.0}
    assert state["max_abs_share_change"] == 0.0


def _two_state_households() -> pd.DataFrame:
    return pd.DataFrame({"state_fips": [6, 36], "county_fips": ["06001", "36061"]})


def test_share_drift_keeps_the_plain_shares_on_ordinary_weights():
    """Each share is the group's total over the weights' total, as before,
    bit for bit: weights [1, 3] to [2, 2] are shares 1/4 and 3/4, then 1/2."""
    households = _two_state_households()
    base, year = np.array([1.0, 3.0]), np.array([2.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        drift = annual.geography_share_drift(households, base, year)
    state = drift["state_fips"]
    assert state["values"] == {
        "6": {"base_share": 1.0 / base.sum(), "projected_share": 2.0 / year.sum()},
        "36": {"base_share": 3.0 / base.sum(), "projected_share": 2.0 / year.sum()},
    }
    assert state["max_abs_share_change"] == 0.25
    assert drift["county_fips"]["values"]["06001"]["base_share"] == 0.25


def test_share_drift_refuses_totals_and_shares_float64_cannot_hold():
    """Two households of ``1e308`` each sum past float64's largest value: each
    share came out 0 (``1e308 / inf``), a wrong number the receipt wrote. A
    household of ``1e-300`` beside one of ``1e10`` has a share of ``1e-310``,
    below float64's smallest normal value, where it rounds or loses digits.
    Both are refused, naming the cause, rather than written."""
    households = _two_state_households()
    ordinary = np.array([1.0, 1.0])
    with pytest.raises(ValueError, match="finite in float64"):
        annual.geography_share_drift(households, np.array([1e308, 1e308]), ordinary)
    with pytest.raises(ValueError, match="finite in float64"):
        annual.geography_share_drift(households, ordinary, np.array([1e308, 1e308]))
    with pytest.raises(ValueError, match=r"state_fips \['6'\].*smallest normal"):
        annual.geography_share_drift(households, np.array([1e-300, 1e10]), ordinary)


# --- Refusals ---------------------------------------------------------------------


@settings(max_examples=30, deadline=None)
@given(
    row=st.integers(0, 4),
    bad=st.one_of(
        st.just(0.0),
        st.floats(max_value=-1e-10, allow_infinity=False),
        st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    ),
)
def test_any_nonpositive_or_nonfinite_projected_household_weight_is_refused(row, bad):
    frame = local_frame(default_households())
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    weights = frame.weights_for("household").values.copy()
    weights[row] = bad
    tables["household"]["household_weight"] = weights
    with pytest.raises(ValueError, match="finite and strictly positive"):
        annual.projected_local_frame(tables, frame)


@settings(max_examples=5, deadline=None)
@given(row=st.integers(0, 4))
def test_any_zero_weight_local_household_is_refused_by_reader_and_writer(row):
    households = default_households()
    households[row] = replace(households[row], weight=0.0)
    with tempfile.TemporaryDirectory() as directory:
        frame = local_frame(households)
        projected_path = Path(directory) / "projected.h5"
        with pytest.raises(ValueError, match="finite and strictly positive"):
            annual.write_local_year(
                frame, projected_path, 2026, root_attributes={}, columns={}
            )
        assert not projected_path.exists()
        path = write_local_base(Path(directory) / "base.h5", frame)
        with pytest.raises(ValueError, match="finite and strictly positive"):
            annual.read_local_base(path, 2024)


def test_a_geography_column_in_the_uprating_map_is_refused_before_writing(
    tmp_path, monkeypatch
):
    install_engine_stand_ins(monkeypatch)

    def with_geography(columns, years, *, system):
        totals, indices, mapping = uprating_map(columns, years, system=system)
        return totals, indices, {**mapping, "county_fips_2023": "cpi"}

    monkeypatch.setattr(annual, "uprating_series", with_geography)
    kwargs = local_build_kwargs(tmp_path)
    with pytest.raises(ValueError, match="county_fips_2023"):
        annual.build_annual_static_aging(**kwargs, years=[2026])
    assert not kwargs["output_dir"].exists()


def test_a_base_without_the_local_metadata_row_is_refused(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    h5 = kwargs["base_artifact_root"] / LOCAL_FILE
    write_local_base(h5, local_frame(default_households()), artifact_kind="other")
    shutil.rmtree(kwargs["base_build_dir"].parent)
    write_local_build_folder(kwargs["base_artifact_root"], h5)
    with pytest.raises(ValueError, match="not a calibrated local-area artifact"):
        annual.build_annual_static_aging(**kwargs, years=[2026])
    assert not kwargs["output_dir"].exists()


def test_a_base_of_another_year_is_refused(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    with pytest.raises(ValueError, match="_time_period must be exactly 2025"):
        annual.build_annual_static_aging(**{**kwargs, "base_year": 2025}, years=[2026])


@pytest.mark.parametrize(
    "extra",
    [
        {"base_h5": "x.h5"},
        {"base_sha256": "a" * 64},
        {"parent_release": "populace-us-2024-x"},
        {"base_dataset": LOCAL_DATASET},
    ],
)
def test_a_build_folder_and_explicit_base_flags_are_refused_together(
    tmp_path, monkeypatch, extra
):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    with pytest.raises(ValueError, match="do not also pass"):
        annual.build_annual_static_aging(**kwargs, **extra)


def test_a_local_base_needs_its_build_folder(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    h5 = kwargs.pop("base_artifact_root") / LOCAL_FILE
    kwargs.pop("base_build_dir")
    with pytest.raises(ValueError, match="needs its build folder"):
        annual.build_annual_static_aging(
            **kwargs,
            base_h5=h5,
            base_sha256=sha256(h5),
            parent_release=LOCAL_BUILD,
            base_dataset=LOCAL_DATASET,
        )
    with pytest.raises(ValueError, match="name the base"):
        annual.build_annual_static_aging(**kwargs)


def test_an_h5_outside_the_folder_needs_the_artifact_root(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    kwargs.pop("base_artifact_root")
    with pytest.raises(ValueError, match="--base-artifact-root"):
        annual.build_annual_static_aging(**kwargs)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda m, b: m.update(release="microcosm-us-2024-evidence"),
            "is not a build of",
        ),
        (
            lambda m, b: b.update(build="populace-us-2024-other"),
            "does not name release",
        ),
        (
            lambda m, b: m.update(default_datasets={"national": LOCAL_DATASET}),
            "no default",
        ),
        (
            lambda m, b: m["artifacts"][LOCAL_DATASET].update(path="../x.h5"),
            "bare file name",
        ),
        (
            lambda m, b: m["artifacts"]["gate_summary"].update(kind="microdata"),
            "one microdata",
        ),
    ],
)
def test_a_malformed_base_build_folder_is_refused(tmp_path, change, match):
    kwargs = local_build_kwargs(tmp_path)
    folder = kwargs["base_build_dir"]
    release = json.loads((folder / "release_manifest.json").read_text())
    build = json.loads((folder / "build_manifest.json").read_text())
    change(release, build)
    (folder / "release_manifest.json").write_text(json.dumps(release))
    (folder / "build_manifest.json").write_text(json.dumps(build))
    with pytest.raises(ValueError, match=match):
        annual.read_base_build(folder, kwargs["base_artifact_root"])


def test_the_command_takes_a_build_folder_and_years():
    args = annual.command_parser().parse_args(
        [
            "--base-build-dir=package/releases/microcosm-us-2024-local",
            "--base-artifact-root=package",
            "--ssa-csv=ssa.csv",
            f"--ssa-sha256={'b' * 64}",
            "--model-source=model",
            f"--model-commit={'c' * 40}",
            "--model-version=2.2.1",
            "--output-dir=candidate",
            "--end-year=2027",
            "--years",
            "2026",
            "2027",
        ]
    )
    assert args.years == [2026, 2027]
    assert args.base_build_dir == "package/releases/microcosm-us-2024-local"
    assert (args.base_h5, args.base_sha256, args.parent_release) == (None, None, None)


# --- Aging method and the marital margin ------------------------------------------

#: A_MARITL for default_households()' seven persons, in order: married, married,
#: a child (never married), widowed, married, married, never married.
_A_MARITL = [1, 1, 7, 4, 1, 1, 7]


def _raking_kwargs(tmp_path: Path, **options) -> dict:
    kwargs = local_build_kwargs(tmp_path, **options)
    del kwargs["epochs"]  # epochs configure Adam; raking refuses a moved value
    return kwargs


def test_an_adam_build_passes_static_aging_the_previous_arguments(
    tmp_path, monkeypatch
):
    """The default build's static_aging call and settings are those of the
    builder before raking existed, plus the method, named so that a change of
    the library's default cannot change the build."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    calls: list = []
    real_static_aging = annual.static_aging

    def recording(frame, **options):
        calls.append(options)
        return real_static_aging(frame, **options)

    monkeypatch.setattr(annual, "static_aging", recording)
    manifest = annual.build_annual_static_aging(**kwargs, years=[2026])

    (options,) = calls
    assert set(options) == {
        "base_year",
        "years",
        "demographics",
        "series",
        "column_series",
        "method",
        "epochs",
        "seed",
        "max_weight_ratio",
        "anchor",
        "learning_rate",
        "l2_lambda",
    }
    assert options["method"] == "adam"
    assert (options["epochs"], options["seed"], options["max_weight_ratio"]) == (
        2,
        0,
        5.0,
    )
    assert (options["anchor"], options["learning_rate"], options["l2_lambda"]) == (
        "frame",
        0.02,
        0.0,
    )
    settings = manifest["settings"]
    assert settings["aging_method"] == "adam"
    assert (settings["epochs"], settings["seed"]) == (2, 0)
    assert (settings["learning_rate"], settings["l2_lambda"]) == (0.02, 0.0)
    assert "marital_margin" not in settings
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    assert receipt["weight_shift"]["kl_distance"] >= 0.0
    assert "raking" not in receipt and "marital_fit" not in receipt
    assert receipt["bounds"] is None
    assert receipt["person_distance"]["chi_square_lower_bound"] is not None


def test_every_receipt_records_the_weights_growth_beside_each_population_path(
    tmp_path, monkeypatch
):
    """Each year's receipt names the weights' file (SSA, with its digest),
    the weights' own targeted growth, CBO's SS-area growth and PolicyEngine-US's
    population series. Cells grow at their own rates, so the weights' growth
    (the frame's mix of cell growths) differs from the file's total growth,
    and the growth ratio is taken against CBO's growth. The synthetic CBO
    file stands in for the January 2026 one by taking over its pinned
    digest."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    _nonuniform_ssa(kwargs)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    monkeypatch.setattr(annual, "CBO_JANUARY_2026_SHA256", sha256(cbo))
    manifest = annual.build_annual_static_aging(
        **kwargs, years=[2026, 2027], vintage_cbo_csv=cbo
    )
    assert manifest["inputs"]["vintage_cbo"] == {
        "path": str(cbo.absolute()),
        "sha256": sha256(cbo),
    }
    assert "cbo" not in manifest["inputs"]
    assert manifest["settings"]["demographic_source"] == "ssa"
    ssa = ssa_population_projection(
        kwargs["ssa_csv"],
        age_top=annual._SSA_AGE_TOP,
        age_bands=dict(annual._SSA_AGE_BANDS),
        age_column=annual._AGE_CELL_COLUMN,
    )
    for year in (2026, 2027):
        receipt = json.loads(
            (kwargs["output_dir"] / f"projection_{year}.json").read_text()
        )
        vintages = receipt["vintages"]
        demographic = vintages["demographic"]
        assert demographic["sha256"] == kwargs["ssa_sha256"]
        assert Path(demographic["path"]) == Path(kwargs["ssa_csv"]).absolute()
        assert demographic["source"].startswith("SSA")
        assert demographic["population"] == pytest.approx(ssa.total(year), rel=1e-12)
        assert demographic["growth"] == pytest.approx(
            ssa.total(year) / ssa.total(2024), rel=1e-12
        )
        fit = pd.DataFrame(receipt["demographic_fit"])
        weights = vintages["weights"]
        target_growth = fit["target"].sum() / fit["base"].sum()
        assert weights["target_growth"] == pytest.approx(target_growth, rel=1e-12)
        assert weights["achieved_growth"] == pytest.approx(
            fit["achieved"].sum() / fit["base"].sum(), rel=1e-12
        )
        # The frame's age-sex mix is not SSA's, so the two growths differ.
        assert abs(target_growth / demographic["growth"] - 1) > 1e-6
        factor = vintages["factor_demographics"]
        assert (factor["compared"], factor["vintage"]) == (True, "cbo_2026_01")
        assert factor["sha256"] == factor["required_sha256"] == sha256(cbo)
        assert Path(factor["path"]) == cbo.absolute()
        assert "reason" not in factor
        assert factor["source"].startswith("CBO")
        assert factor["growth"] == pytest.approx(CBO_GROWTH ** (year - 2024))
        assert vintages["growth_ratio"] == pytest.approx(
            target_growth / factor["growth"], rel=1e-12
        )
        aggregate = vintages["aggregate"]
        assert aggregate["population_series"] == "population"
        assert aggregate["population"] == pytest.approx(1000.0 * 1.01 ** (year - 2024))
        assert aggregate["growth"] == pytest.approx(1.01 ** (year - 2024))
        assert aggregate["series"] == {path: [path] for path in receipt["totals"]}
        assert aggregate["references"]["wages"] == [{"title": "wages source"}]
        assert vintages["policyengine_us_growth_ratio"] == pytest.approx(
            target_growth / aggregate["growth"], rel=1e-12
        )
        assert vintages["population_ratio"] == pytest.approx(
            demographic["population"] / aggregate["population"], rel=1e-12
        )


def test_the_default_ssa_build_records_the_vintage_comparison_as_not_made(
    tmp_path, monkeypatch
):
    """Without vintage_cbo_csv the default SSA build compares nothing, and
    each receipt says so and why rather than leaving a bare null."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    manifest = annual.build_annual_static_aging(**kwargs, years=[2026])
    assert "cbo" not in manifest["inputs"]
    assert "vintage_cbo" not in manifest["inputs"]
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    factor = receipt["vintages"]["factor_demographics"]
    assert set(factor) == {"vintage", "required_sha256", "compared", "reason"}
    assert factor["vintage"] == "cbo_2026_01"
    assert factor["required_sha256"] == annual.CBO_JANUARY_2026_SHA256
    assert factor["compared"] is False
    assert factor["reason"].startswith("no vintage_cbo_csv was given")
    assert receipt["vintages"]["growth_ratio"] is None
    assert receipt["vintages"]["unavailable"] == {
        "growth_ratio": "the comparison with the factor demographics was not "
        "made; factor_demographics.reason says why"
    }


#: The stand-in series provenance over the vintage records' years.
_PROVENANCE = provenance_map(["wages"], (2024, 2025, 2026), system=None)
_INPUT = {"path": "ssa.csv", "sha256": "f" * 64}


def _projection(counts: dict[int, list[float]]) -> DemographicProjection:
    """Men and women aged 70, counted ``[men, women]`` in each year."""
    rows = [
        {"year": year, "age": 70, "is_female": female, "count": count}
        for year, pair in counts.items()
        for female, count in zip((False, True), pair, strict=True)
    ]
    return DemographicProjection(
        pd.DataFrame(rows), cells=("age", "is_female"), source="synthetic"
    )


def _not_compared() -> annual._VintageComparison:
    return annual._VintageComparison(
        required_sha256=annual.CBO_JANUARY_2026_SHA256,
        reason="no vintage_cbo_csv was given",
    )


def test_a_zero_source_year_records_its_file_growth_as_withheld():
    """The reviewer's case: a balanced source that counts nobody in the base
    year or the year. Frame anchoring keeps each held cell's frame count, so
    the fit is 100 before and after, but the file's growth is 0 over 0,
    which raised ZeroDivisionError and stopped the year. It is now null,
    with the reason, and the rest are the plain quotients."""
    fit = pd.DataFrame({"base": [100.0], "target": [100.0], "achieved": [100.0]})
    zero = _projection({2024: [0.0, 0.0], 2026: [0.0, 0.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        record = annual._vintage_record(
            2026, 2024, fit, zero, _INPUT, _not_compared(), _PROVENANCE
        )
    assert record["demographic"]["population"] == 0.0
    assert record["demographic"]["growth"] is None
    assert record["unavailable"]["demographic.growth"] == (
        "withheld: the file's population in 2024 is 0, so the quotient is undefined"
    )
    assert record["weights"] == {"target_growth": 1.0, "achieved_growth": 1.0}
    # The file counts nobody in the year: its level is 0 of PolicyEngine-US's.
    assert record["population_ratio"] == 0.0
    series_growth = _PROVENANCE["population"][2026] / _PROVENANCE["population"][2024]
    assert record["aggregate"]["growth"] == series_growth
    assert record["policyengine_us_growth_ratio"] == 1.0 / series_growth
    assert record["growth_ratio"] is None
    assert set(record["unavailable"]) == {"demographic.growth", "growth_ratio"}
    json.dumps(record, allow_nan=False)


def test_a_build_on_a_source_that_counts_nobody_completes_its_year(
    tmp_path, monkeypatch
):
    """The same case through the builder: an SSA file whose every count is
    zero in every year passes the reader, each held cell keeps its frame
    count, and the year's receipt is written, the file's growth null with
    its reason."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    ssa = pd.read_csv(kwargs["ssa_csv"])
    ssa[["M Tot", "F Tot"]] = 0.0
    ssa.to_csv(kwargs["ssa_csv"], index=False)
    kwargs["ssa_sha256"] = sha256(kwargs["ssa_csv"])
    annual.build_annual_static_aging(**kwargs, years=[2026])
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    assert receipt["zero_source_cells"]
    vintages = receipt["vintages"]
    assert vintages["demographic"]["population"] == 0.0
    assert vintages["demographic"]["growth"] is None
    assert vintages["unavailable"]["demographic.growth"] == (
        "withheld: the file's population in 2024 is 0, so the quotient is undefined"
    )
    assert vintages["weights"]["target_growth"] == 1.0
    assert vintages["population_ratio"] == 0.0
    status = json.loads((kwargs["output_dir"] / "build_status.json").read_text())
    assert status == {"status": "complete", "completed_years": [2026]}


def test_the_vintage_record_keeps_the_plain_quotients_on_ordinary_counts():
    """With the comparison made and every count ordinary, each value is the
    quotient the receipt wrote before, bit for bit, and nothing is withheld."""
    weights_file = _projection({2024: [300.0, 500.0], 2026: [330.0, 540.0]})
    comparison_file = _projection({2024: [310.0, 490.0], 2026: [325.0, 520.0]})
    comparison = annual._VintageComparison(
        required_sha256=annual.CBO_JANUARY_2026_SHA256,
        path=Path("ss_area_population_2026-01.csv"),
        projection=comparison_file,
    )
    fit = pd.DataFrame(
        {"base": [30.0, 52.5], "target": [33.0, 56.7], "achieved": [32.9, 56.8]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        record = annual._vintage_record(
            2026, 2024, fit, weights_file, _INPUT, comparison, _PROVENANCE
        )
    # The expressions the receipt used before, on the same doubles.
    base = float(fit["base"].sum())
    target_growth = float(fit["target"].sum()) / base
    file_population = float(weights_file.total(2026))
    file_growth = file_population / float(weights_file.total(2024))
    factor_growth = float(comparison_file.total(2026)) / float(
        comparison_file.total(2024)
    )
    series_population = float(_PROVENANCE["population"][2026])
    series_growth = series_population / float(_PROVENANCE["population"][2024])
    assert record["unavailable"] == {}
    assert record["demographic"]["population"] == file_population
    assert record["demographic"]["growth"] == file_growth
    assert record["weights"] == {
        "target_growth": target_growth,
        "achieved_growth": float(fit["achieved"].sum()) / base,
    }
    factor = record["factor_demographics"]
    assert factor["population"] == float(comparison_file.total(2026))
    assert factor["growth"] == factor_growth
    assert record["aggregate"]["population"] == series_population
    assert record["aggregate"]["growth"] == series_growth
    assert record["growth_ratio"] == target_growth / factor_growth
    assert record["policyengine_us_growth_ratio"] == target_growth / series_growth
    assert record["population_ratio"] == file_population / series_population


def test_the_vintage_record_withholds_what_float64_cannot_hold():
    """Each population, growth and ratio float64 cannot give is null with its
    reason, never ``inf``, ``NaN`` or a rounded 0, and the record stays
    writable as JSON: the file's year counts sum past float64's largest value;
    the comparison file grows from ``1e-300`` to ``1e10`` (a growth of
    ``1e310``); the achieved count falls from ``1e300`` to ``1e-10`` (a
    growth of ``1e-310``, below the smallest normal value); and the model's
    base-year population is 0."""
    weights_file = _projection({2024: [1.0, 1.0], 2026: [1e308, 1e308]})
    comparison = annual._VintageComparison(
        required_sha256=annual.CBO_JANUARY_2026_SHA256,
        path=Path("ss_area_population_2026-01.csv"),
        projection=_projection({2024: [1e-300, 0.0], 2026: [1e10, 0.0]}),
    )
    fit = pd.DataFrame({"base": [1e300], "target": [1e300], "achieved": [1e-10]})
    provenance = {**_PROVENANCE, "population": {2024: 0.0, 2026: 5.0}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        record = annual._vintage_record(
            2026, 2024, fit, weights_file, _INPUT, comparison, provenance
        )
    json.dumps(record, allow_nan=False)
    unavailable = record["unavailable"]
    assert record["demographic"]["population"] is None
    assert unavailable["demographic.population"] == (
        "withheld: the file's population in 2026 is not finite in float64"
    )
    assert record["demographic"]["growth"] is None
    assert unavailable["demographic.growth"] == (
        "withheld: the value divided by the file's population in 2024 is not "
        "finite in float64"
    )
    assert record["factor_demographics"]["growth"] is None
    assert unavailable["factor_demographics.growth"] == (
        "withheld: the quotient by the comparison file's population in 2024 is "
        "past float64's largest value"
    )
    assert record["factor_demographics"]["population"] == 1e10
    assert record["weights"]["target_growth"] == 1.0
    assert record["weights"]["achieved_growth"] is None
    assert unavailable["weights.achieved_growth"].startswith(
        "withheld: the quotient by the base-year weighted count of the 2026 "
        "demographic cells is nonzero but below float64's smallest normal value"
    )
    assert record["aggregate"]["growth"] is None
    assert unavailable["aggregate.growth"] == (
        "withheld: PolicyEngine-US's population in 2024 is 0, so the quotient "
        "is undefined"
    )
    assert record["growth_ratio"] is None
    assert unavailable["growth_ratio"] == (
        "withheld: factor_demographics.growth is withheld"
    )
    assert record["policyengine_us_growth_ratio"] is None
    assert unavailable["policyengine_us_growth_ratio"] == (
        "withheld: aggregate.growth is withheld"
    )
    assert record["population_ratio"] is None
    assert set(unavailable) == {
        "demographic.population",
        "demographic.growth",
        "factor_demographics.growth",
        "weights.achieved_growth",
        "aggregate.growth",
        "growth_ratio",
        "policyengine_us_growth_ratio",
        "population_ratio",
    }


def test_the_pinned_digest_is_a_sha256():
    assert re.fullmatch(r"[0-9a-f]{64}", annual.CBO_JANUARY_2026_SHA256)
    assert annual.CBO_JANUARY_2026_VINTAGE == "cbo_2026_01"


@pytest.mark.parametrize("source", ["ssa", "cbo"])
def test_a_vintage_file_other_than_the_january_2026_one_is_refused(
    tmp_path, monkeypatch, source
):
    """A CBO file whose bytes are not the pinned January 2026 projection is
    refused for the comparison, whatever cbo_sha256 says (here the file's
    own digest, under the CBO source), before the build writes anything."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    assert sha256(cbo) != annual.CBO_JANUARY_2026_SHA256
    options = {"vintage_cbo_csv": cbo}
    if source == "cbo":
        options.update(demographic_source="cbo", cbo_csv=cbo, cbo_sha256=sha256(cbo))
    with pytest.raises(ValueError, match="vintage comparison file") as error:
        annual.build_annual_static_aging(**kwargs, years=[2026], **options)
    assert sha256(cbo) in str(error.value)
    assert annual.CBO_JANUARY_2026_SHA256 in str(error.value)
    assert not kwargs["output_dir"].exists()


def test_a_cbo_build_on_another_vintage_records_why_it_compares_nothing(
    tmp_path, monkeypatch
):
    """Under the CBO source the weights' file serves the comparison only when
    it is the January 2026 file; another vintage leaves the comparison
    unmade, with the reason, and its weights still come from it."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2025-01.csv")
    manifest = annual.build_annual_static_aging(
        **kwargs,
        years=[2026],
        demographic_source="cbo",
        cbo_csv=cbo,
        cbo_sha256=sha256(cbo),
    )
    assert manifest["inputs"]["cbo"] == {
        "path": str(cbo.absolute()),
        "sha256": sha256(cbo),
    }
    assert "vintage_cbo" not in manifest["inputs"]
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    vintages = receipt["vintages"]
    assert vintages["demographic"]["sha256"] == sha256(cbo)
    factor = vintages["factor_demographics"]
    assert factor["compared"] is False
    assert factor["reason"].startswith(f"the weights' CBO file (SHA-256 {sha256(cbo)})")
    assert vintages["growth_ratio"] is None


def test_a_vintage_file_changed_during_the_build_fails_it(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    monkeypatch.setattr(annual, "CBO_JANUARY_2026_SHA256", sha256(cbo))
    real_static_aging = annual.static_aging

    def tampering(frame, **options):
        with cbo.open("a") as stream:
            stream.write("2027,0,married,male,1\n")
        return real_static_aging(frame, **options)

    monkeypatch.setattr(annual, "static_aging", tampering)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        annual.build_annual_static_aging(**kwargs, years=[2026], vintage_cbo_csv=cbo)
    assert not (kwargs["output_dir"] / "annual_manifest.json").exists()


def test_the_pinned_files_are_parsed_from_the_bytes_their_digests_were_checked_on(
    tmp_path, monkeypatch
):
    """r2 verifier: a file swapped after its digest check and restored before
    the end-of-build recheck passed both checks, yet the build parsed the
    swapped file. The SSA and vintage CBO files are now each read once,
    checked and parsed from those bytes, so the swap reaches nothing: the
    receipts carry the pinned files' populations and growth."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    ssa = Path(kwargs["ssa_csv"])
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    monkeypatch.setattr(annual, "CBO_JANUARY_2026_SHA256", sha256(cbo))
    pinned = {path: path.read_bytes() for path in (ssa, cbo)}
    expected_ssa = ssa_population_projection(
        ssa,
        age_top=annual._SSA_AGE_TOP,
        age_bands=dict(annual._SSA_AGE_BANDS),
        age_column=annual._AGE_CELL_COLUMN,
    )
    # The swapped files double every population after the base year.
    swapped_ssa = pd.read_csv(ssa)
    swapped_ssa.loc[swapped_ssa["Year"] > 2024, ["M Tot", "F Tot"]] *= 2.0
    swapped_cbo = pd.read_csv(cbo, dtype={"age": str})
    swapped_cbo.loc[swapped_cbo["year"] > 2024, "number_of_people"] *= 2.0
    events: list[str] = []
    real_runtime = annual._runtime_provenance
    real_static_aging = annual.static_aging

    def swapping():
        # First called just after the pins are read, before any parse.
        if not events:
            swapped_ssa.to_csv(ssa, index=False)
            swapped_cbo.to_csv(cbo, index=False)
            assert ssa.read_bytes() != pinned[ssa]
            assert cbo.read_bytes() != pinned[cbo]
            events.append("swapped")
        return real_runtime()

    def restoring(frame, **options):
        if events == ["swapped"]:
            for path, data in pinned.items():
                path.write_bytes(data)
            events.append("restored")
        return real_static_aging(frame, **options)

    monkeypatch.setattr(annual, "_runtime_provenance", swapping)
    monkeypatch.setattr(annual, "static_aging", restoring)
    annual.build_annual_static_aging(**kwargs, years=[2026, 2027], vintage_cbo_csv=cbo)
    assert events == ["swapped", "restored"]
    for year in (2026, 2027):
        receipt = json.loads(
            (kwargs["output_dir"] / f"projection_{year}.json").read_text()
        )
        vintages = receipt["vintages"]
        assert vintages["demographic"]["population"] == pytest.approx(
            expected_ssa.total(year), rel=1e-12
        )
        factor = vintages["factor_demographics"]
        assert factor["compared"] is True
        assert factor["growth"] == pytest.approx(CBO_GROWTH ** (year - 2024))


def test_a_cbo_build_takes_its_cells_and_marital_split_from_cbo(tmp_path, monkeypatch):
    """The CBO file behind the weights also serves the vintage comparison
    when it is the January 2026 file (here a stand-in taking over its
    digest), with no vintage_cbo_csv."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path, person_columns={"A_MARITL": _A_MARITL})
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    monkeypatch.setattr(annual, "CBO_JANUARY_2026_SHA256", sha256(cbo))
    seen: list = []
    real_static_aging = annual.static_aging

    def recording(frame, **options):
        seen.append(options)
        return real_static_aging(frame, **options)

    monkeypatch.setattr(annual, "static_aging", recording)
    manifest = annual.build_annual_static_aging(
        **kwargs,
        years=[2026],
        demographic_source="cbo",
        cbo_csv=cbo,
        cbo_sha256=sha256(cbo),
        marital_margin=True,
    )
    ((options),) = seen
    expected = cbo_population_projection(
        cbo,
        age_top=annual._SSA_AGE_TOP,
        age_bands=dict(annual._SSA_AGE_BANDS),
        age_column=annual._AGE_CELL_COLUMN,
    )
    pd.testing.assert_frame_equal(
        options["demographics"].counts.reset_index(drop=True),
        expected.counts.reset_index(drop=True),
    )
    (margin,) = options["nested"]
    assert margin.projection.source.startswith("CBO")
    assert manifest["settings"]["demographic_source"] == "cbo"
    assert manifest["settings"]["marital_margin"]["rule"].startswith(
        "CBO never married, married, widowed and divorced counts"
    )
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    vintages = receipt["vintages"]
    assert vintages["demographic"]["path"] == str(cbo.absolute())
    assert vintages["demographic"]["growth"] == pytest.approx(CBO_GROWTH**2)
    # The weights' file and the factors' demographics are the same file.
    assert manifest["inputs"]["vintage_cbo"] == manifest["inputs"]["cbo"]
    assert vintages["factor_demographics"]["compared"] is True
    assert vintages["factor_demographics"]["path"] == str(cbo.absolute())
    assert vintages["growth_ratio"] == pytest.approx(1.0, rel=1e-9)


def test_a_raking_build_meets_every_cell_within_its_bounds(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = _raking_kwargs(tmp_path)
    base = read_tables(kwargs["base_artifact_root"] / LOCAL_FILE)
    base_weights = base["household"]["household_weight"].to_numpy()

    manifest = annual.build_annual_static_aging(
        **kwargs,
        years=[2026, 2027],
        aging_method="raking",
        raking_bounds="fixed",
        min_weight_ratio=0.5,
        max_weight_ratio=2.0,
    )

    settings = manifest["settings"]
    assert settings["aging_method"] == "raking"
    assert settings["distance"] == "kl"
    assert (settings["distance_form"], settings["raking_bounds"]) == ("count", "fixed")
    assert "bounds_ladder" not in settings
    assert (settings["min_weight_ratio"], settings["max_weight_ratio"]) == (0.5, 2.0)
    assert (settings["margin_tolerance"], settings["max_iterations"]) == (1e-9, 100)
    assert not {"epochs", "seed", "learning_rate", "l2_lambda"} & set(settings)
    for year in (2026, 2027):
        output = kwargs["output_dir"]
        receipt = json.loads((output / f"projection_{year}.json").read_text())
        for cell in receipt["demographic_fit"]:
            if cell["target"] > 0:
                np.testing.assert_allclose(cell["achieved"], cell["target"], rtol=1e-9)
        assert receipt["raking"]["max_relative_error"] <= 1e-9
        shift = receipt["weight_shift"]
        assert shift["max_margin_error"] <= 1e-9
        weights = read_tables(output / f"microcosm_us_{year}_acs_local.h5")[
            "household"
        ]["household_weight"].to_numpy()
        ratio = weights / base_weights
        assert 0.5 <= ratio.min() and ratio.max() <= 2.0
        # The fixture's cells all grow 1% a year, so the nearest weights scale
        # every household alike.
        np.testing.assert_allclose(ratio, 1.01 ** (year - 2024), rtol=1e-9)
        assert shift["min_ratio"] == pytest.approx(1.01 ** (year - 2024))
        assert receipt["bounds"] is None


def test_a_raking_build_runs_the_bounds_ladder_by_default(tmp_path, monkeypatch):
    """Every cell grows 1% a year, so the unbounded solve scales each
    household alike, inside the box: rung 2. Single ages below 80 pool into
    five-year bands, oldest first, should a year need them."""
    install_engine_stand_ins(monkeypatch)
    kwargs = _raking_kwargs(tmp_path)
    seen: list = []
    real_static_aging = annual.static_aging

    def recording(frame, **options):
        seen.append(options)
        return real_static_aging(frame, **options)

    monkeypatch.setattr(annual, "static_aging", recording)
    manifest = annual.build_annual_static_aging(
        **kwargs, years=[2026], aging_method="raking", distance_form="mean"
    )
    ((options),) = seen
    assert options["ratio_bounds"] == "ladder"
    assert options["distance_form"] == "mean"
    assert options["max_weight_ratio"] is None
    pooling = options["pooling"]
    assert pooling.column == annual._AGE_CELL_COLUMN
    assert pooling.groups[0] == (75, 76, 77, 78, 79)
    assert pooling.groups[-1] == (0, 1, 2, 3, 4)
    settings = manifest["settings"]
    assert (settings["distance_form"], settings["raking_bounds"]) == (
        "mean",
        "ladder",
    )
    assert settings["max_weight_ratio"] is None
    assert settings["min_weight_ratio"] is None
    ladder = settings["bounds_ladder"]
    assert ladder["box_multipliers"] == [0.8, 1.25]
    assert ladder["wide_bounds"] == pytest.approx([1 / 3, 3.0])
    assert ladder["pooling"]["groups"][0] == [75, 76, 77, 78, 79]
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    bounds = receipt["bounds"]
    assert (bounds["rung"], bounds["bounds"]) == (2, "unbounded")
    assert bounds["growth_range"] == pytest.approx([1.0201, 1.0201])
    assert receipt["person_distance"]["kl_lower_bound"] == pytest.approx(
        receipt["person_distance"]["kl_distance"], rel=1e-6
    )
    assert receipt["skipped_cells"]


def test_the_ladder_refuses_fixed_bounds(tmp_path):
    with pytest.raises(ValueError, match="set fixed bounds"):
        annual.build_annual_static_aging(
            ssa_csv=tmp_path / "missing.csv",
            ssa_sha256="0" * 64,
            model_source=tmp_path,
            model_commit="c" * 40,
            model_version="2.2.1",
            output_dir=tmp_path / "candidate",
            base_build_dir=tmp_path / "missing",
            aging_method="raking",
            max_weight_ratio=2.0,
        )
    assert not (tmp_path / "candidate").exists()


def test_a_raking_build_fails_closed_when_no_weights_meet_the_cells(
    tmp_path, monkeypatch
):
    """Household 2 alone holds a 37-year-old woman and a 9-year-old boy, whose
    cells grow at different rates: no weight meets both, so the build fails
    and says so rather than writing weights that miss them."""
    install_engine_stand_ins(monkeypatch)
    kwargs = _raking_kwargs(tmp_path)
    _nonuniform_ssa(kwargs)
    with pytest.raises(RakingInfeasibleError, match="jointly|needs ratio"):
        annual.build_annual_static_aging(**kwargs, years=[2026], aging_method="raking")
    status = json.loads((kwargs["output_dir"] / "build_status.json").read_text())
    assert status["status"] == "failed"
    assert status["error"].startswith("RakingInfeasibleError")
    assert not (kwargs["output_dir"] / "annual_manifest.json").exists()


@pytest.mark.parametrize(
    "options, match",
    [
        ({"aging_method": "newton"}, "aging_method must be one of"),
        ({"aging_method": "raking", "epochs": 2}, "epochs configure"),
        ({"aging_method": "raking", "seed": 1}, "seed configure"),
        ({"min_weight_ratio": 0.5}, "apply only to aging_method='raking'"),
        ({"max_iterations": 10}, "apply only to aging_method='raking'"),
        ({"distance_form": "mean"}, "apply only to aging_method='raking'"),
        ({"raking_bounds": "ladder"}, "apply only to aging_method='raking'"),
        (
            {"aging_method": "raking", "min_weight_ratio": 0.5},
            "min_weight_ratio set fixed bounds",
        ),
        (
            {"aging_method": "raking", "distance_form": "median"},
            "distance_form must be one of",
        ),
        (
            {"aging_method": "raking", "raking_bounds": "loose"},
            "raking_bounds must be one of",
        ),
        ({"demographic_source": "census"}, "demographic_source must be one of"),
        ({"cbo_csv": "cbo.csv"}, "go together"),
        ({"cbo_sha256": "0" * 64}, "go together"),
        ({"demographic_source": "cbo"}, "needs cbo_csv"),
        (
            {"cbo_csv": "cbo.csv", "cbo_sha256": "0" * 64},
            "pass that file as vintage_cbo_csv",
        ),
    ],
)
def test_aging_options_are_checked_before_any_work(tmp_path, options, match):
    kwargs = {
        "ssa_csv": tmp_path / "missing.csv",
        "ssa_sha256": "0" * 64,
        "model_source": tmp_path,
        "model_commit": "c" * 40,
        "model_version": "2.2.1",
        "output_dir": tmp_path / "candidate",
        "base_build_dir": tmp_path / "missing",
    }
    with pytest.raises(ValueError, match=match):
        annual.build_annual_static_aging(**kwargs, **options)
    assert not (tmp_path / "candidate").exists()


@pytest.mark.parametrize("method", ["adam", "raking"])
def test_the_marital_margin_reaches_static_aging_and_its_receipt(
    tmp_path, monkeypatch, method
):
    install_engine_stand_ins(monkeypatch)
    options = {"person_columns": {"A_MARITL": _A_MARITL}, "marital_ssa": True}
    if method == "raking":
        kwargs = _raking_kwargs(tmp_path, **options)
    else:
        kwargs = local_build_kwargs(tmp_path, **options)
    seen: list = []
    real_static_aging = annual.static_aging

    def recording(frame, **options):
        seen.append(
            (
                options["nested"],
                frame.person[["_ssa_marital_band", "_ssa_marital_status"]].copy(),
            )
        )
        return real_static_aging(frame, **options)

    monkeypatch.setattr(annual, "static_aging", recording)
    manifest = annual.build_annual_static_aging(
        **kwargs, years=[2026], aging_method=method, marital_margin=True
    )

    ((nested, person),) = seen
    (margin,) = nested
    assert margin.within == ("_ssa_marital_band", "is_female")
    assert person["_ssa_marital_band"].tolist() == [35, 35, -1, 75, 85, 85, 25]
    assert person["_ssa_marital_status"].tolist() == [
        "married",
        "married",
        "under_15",
        "widowed",
        "married",
        "married",
        "never_married",
    ]
    assert manifest["settings"]["marital_margin"]["age_bands"] == [
        15,
        25,
        35,
        45,
        55,
        65,
        75,
        85,
    ]
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    fit = pd.DataFrame(receipt["marital_fit"])
    assert {"_ssa_marital_band", "is_female", "_ssa_marital_status"} <= set(fit)
    widowed = fit[
        (fit["_ssa_marital_band"] == 75)
        & fit["is_female"]
        & (fit["_ssa_marital_status"] == "widowed")
    ]
    assert widowed["base"].item() == pytest.approx(200.0)
    if method == "raking":
        supported = fit["target"] > 0
        np.testing.assert_allclose(
            fit.loc[supported, "achieved"], fit.loc[supported, "target"], rtol=1e-9
        )
    # The marital columns stay off the written year.
    written = read_tables(kwargs["output_dir"] / "microcosm_us_2026_acs_local.h5")
    assert "_ssa_marital_status" not in written["person"]
    assert written["person"]["A_MARITL"].tolist() == _A_MARITL


def test_the_marital_margin_needs_a_maritl_column_and_ssa_marital_columns(
    tmp_path, monkeypatch
):
    install_engine_stand_ins(monkeypatch)
    for name in ("no_maritl", "no_ssa_split"):
        (tmp_path / name).mkdir()
    kwargs = local_build_kwargs(tmp_path / "no_maritl", marital_ssa=True)
    with pytest.raises(ValueError, match="A_MARITL"):
        annual.build_annual_static_aging(**kwargs, years=[2026], marital_margin=True)
    assert not kwargs["output_dir"].exists()
    kwargs = local_build_kwargs(
        tmp_path / "no_ssa_split", person_columns={"A_MARITL": _A_MARITL}
    )
    with pytest.raises(ValueError, match="marital-status columns"):
        annual.build_annual_static_aging(**kwargs, years=[2026], marital_margin=True)
    assert not kwargs["output_dir"].exists()


def test_marital_cells_map_cps_codes_to_ssa_statuses():
    person = pd.DataFrame(
        {
            "age": [10, 15, 82, 85, 40, 30, 50],
            "A_MARITL": [0, 6, 4, 2, 3, 5, 7],
        }
    )
    cells = annual.marital_cells(person)
    assert cells["_ssa_marital_band"].tolist() == [-1, 15, 75, 85, 35, 25, 45]
    assert cells["_ssa_marital_status"].tolist() == [
        "under_15",
        "married",
        "widowed",
        "married",
        "married",
        "divorced",
        "never_married",
    ]
    for bad in (0, 8, None):
        broken = person.assign(A_MARITL=[7, bad, 4, 2, 3, 5, 7])
        with pytest.raises(ValueError, match="outside CPS"):
            annual.marital_cells(broken)
    with pytest.raises(ValueError, match="A_MARITL"):
        annual.marital_cells(person.drop(columns=["A_MARITL"]))


def test_the_command_takes_the_aging_options_by_the_builder_s_names():
    import inspect

    required = [
        "--ssa-csv=ssa.csv",
        f"--ssa-sha256={'b' * 64}",
        "--model-source=model",
        f"--model-commit={'c' * 40}",
        "--model-version=2.2.1",
        "--output-dir=candidate",
    ]
    defaults = annual.command_parser().parse_args(required)
    assert defaults.aging_method == "adam"
    assert defaults.marital_margin is False
    assert (
        defaults.min_weight_ratio,
        defaults.margin_tolerance,
        defaults.max_iterations,
    ) == (None, None, None)
    args = annual.command_parser().parse_args(
        [
            *required,
            "--aging-method=raking",
            "--min-weight-ratio=0.5",
            "--margin-tolerance=1e-10",
            "--max-iterations=50",
            "--marital-margin",
        ]
    )
    assert (args.aging_method, args.min_weight_ratio) == ("raking", 0.5)
    assert (args.margin_tolerance, args.max_iterations) == (1e-10, 50)
    assert args.marital_margin is True
    assert (defaults.distance_form, defaults.raking_bounds) == (None, None)
    assert (defaults.max_weight_ratio, defaults.demographic_source) == (None, "ssa")
    assert (defaults.cbo_csv, defaults.cbo_sha256) == (None, None)
    assert defaults.vintage_cbo_csv is None
    args = annual.command_parser().parse_args(
        [
            *required,
            "--aging-method=raking",
            "--distance-form=mean",
            "--raking-bounds=fixed",
            "--max-weight-ratio=3",
            "--demographic-source=cbo",
            "--cbo-csv=cbo.csv",
            f"--cbo-sha256={'d' * 64}",
            "--vintage-cbo-csv=ss_area_population_2026-01.csv",
        ]
    )
    assert (args.distance_form, args.raking_bounds) == ("mean", "fixed")
    assert (args.max_weight_ratio, args.demographic_source) == (3.0, "cbo")
    assert (args.cbo_csv, args.cbo_sha256) == ("cbo.csv", "d" * 64)
    assert args.vintage_cbo_csv == "ss_area_population_2026-01.csv"
    parameters = inspect.signature(annual.build_annual_static_aging).parameters
    assert set(vars(args)) <= set(parameters)


def test_composition_reports_untargeted_shares_by_age_and_sex():
    """The fixture's households plus a 70-year-old woman living with a
    30-year-old: shares over persons, each carrying their household's weight;
    CPS code 85 counts as 85 and over."""
    households = [
        *default_households(),
        Household(
            9,
            110,
            10.0,
            (
                (70, True, False, 0, 0, 0.0, 0.0),
                (30, False, True, 6170, 9130, 1_000.0, 0.0),
            ),
        ),
    ]
    frame = local_frame(households).with_columns("person", A_MARITL=[*_A_MARITL, 4, 7])
    weights = np.array([120.0, 80.5, 200.0, 55.25, 64.0, 10.0])
    composition = annual.composition_diagnostics(frame, weights)
    groups = composition["groups"]
    # Women 65 and over: 82 (alone, widowed, 200), 85 (with 91, married,
    # 55.25) and 70 (with 30, widowed, 10).
    women = groups["65_plus_female"]
    assert women["persons"] == pytest.approx(265.25)
    assert women["living_alone_share"] == pytest.approx(200 / 265.25)
    assert women["married_share"] == pytest.approx(55.25 / 265.25)
    assert groups["65_plus_male"] == {
        "persons": 55.25,
        "living_alone_share": 0.0,
        "married_share": 1.0,
        "married_share_unavailable": None,
    }
    assert groups["85_plus_female"]["persons"] == pytest.approx(55.25)
    assert groups["85_plus_female"]["living_alone_share"] == 0.0
    # Only the 70-year-old lives with someone 20 or more years younger.
    assert composition["multigenerational_share_65_plus"] == pytest.approx(
        10 / (265.25 + 55.25)
    )
    sizes = np.array([1, 2, 1, 2, 1, 2])
    assert composition["mean_household_size"] == pytest.approx(
        (weights * sizes).sum() / weights.sum()
    )
    assert composition["marital_counts"] == {
        "60_plus": {"widowed": 210.0, "never_married": 0.0, "unavailable": None},
        "65_plus": {"widowed": 210.0, "never_married": 0.0, "unavailable": None},
    }
    assert composition["marital_codes"] == {
        "column": "A_MARITL",
        "stored": True,
        "coverage": 1.0,
        "unmapped_persons": 0,
        "unmapped_codes": [],
    }
    # Without A_MARITL every marital statistic is unavailable, with the reason.
    bare = annual.composition_diagnostics(local_frame(households), weights)
    no_column = "the base stores no A_MARITL (CPS marital status)"
    assert bare["marital_counts"] == {
        "60_plus": {"widowed": None, "never_married": None, "unavailable": no_column},
        "65_plus": {"widowed": None, "never_married": None, "unavailable": no_column},
    }
    for group in bare["groups"].values():
        assert group["married_share"] is None
        assert group["married_share_unavailable"] == no_column
    assert bare["marital_codes"] == {
        "column": "A_MARITL",
        "stored": False,
        "coverage": None,
        "unmapped_persons": None,
        "unmapped_codes": None,
    }
    with pytest.raises(ValueError, match="one weight per household"):
        annual.composition_diagnostics(frame, weights[:2])


def test_an_unknown_marital_code_makes_the_statistics_it_touches_unavailable():
    """The reviewer's case: a married man of 70 and an equally weighted man of
    72 whose A_MARITL (9) is no CPS code. Over the mapped codes alone the men's
    65-plus married share would read 50% and the widowed and never-married
    counts would leave him out, so each statistic whose population holds him
    is unavailable, with the reason. A widowed woman of 68 keeps her group's
    share; coverage is the weighted share of persons whose code maps."""
    households = [
        Household(6, 1, 50.0, ((70, False, False, 0, 0, 0.0, 0.0),)),
        Household(6, 3, 50.0, ((72, False, False, 0, 0, 0.0, 0.0),)),
        Household(6, 5, 25.0, ((68, True, False, 0, 0, 0.0, 0.0),)),
    ]
    frame = local_frame(households).with_columns("person", A_MARITL=[1, 9, 4])
    weights = np.array([50.0, 50.0, 25.0])
    composition = annual.composition_diagnostics(frame, weights)
    men = composition["groups"]["65_plus_male"]
    assert men["persons"] == 100.0
    assert men["married_share"] is None
    assert men["married_share_unavailable"].startswith(
        "1 of the 2 persons in this population hold an A_MARITL code outside "
        "CPS's [1, 2, 3, 4, 5, 6, 7]"
    )
    women = composition["groups"]["65_plus_female"]
    assert (women["married_share"], women["married_share_unavailable"]) == (0.0, None)
    for lower in ("60_plus", "65_plus"):
        counts = composition["marital_counts"][lower]
        assert (counts["widowed"], counts["never_married"]) == (None, None)
        assert counts["unavailable"].startswith("1 of the 3 persons")
    assert composition["marital_codes"] == {
        "column": "A_MARITL",
        "stored": True,
        "coverage": pytest.approx(75.0 / 125.0),
        "unmapped_persons": 1,
        "unmapped_codes": ["9"],
    }
    # The same weights with the code known give the share the receipt withholds.
    known = local_frame(households).with_columns("person", A_MARITL=[1, 7, 4])
    assert annual.composition_diagnostics(known, weights)["groups"]["65_plus_male"][
        "married_share"
    ] == pytest.approx(0.5)
    # A missing code is unmapped too, and an unmapped code outside a
    # statistic's population leaves that statistic available.
    missing = local_frame(households).with_columns(
        "person", A_MARITL=pd.array([1, 7, pd.NA], dtype="Int64")
    )
    composition = annual.composition_diagnostics(missing, weights)
    assert composition["marital_codes"]["unmapped_codes"] == ["<NA>"]
    assert composition["groups"]["65_plus_male"] == {
        "persons": 100.0,
        "living_alone_share": 1.0,
        "married_share": 0.5,
        "married_share_unavailable": None,
    }
    assert composition["groups"]["65_plus_female"]["married_share"] is None
    assert composition["marital_counts"]["60_plus"]["widowed"] is None


def test_composition_keeps_the_plain_quotients_on_ordinary_weights():
    """On the fixture's weights every share, count and mean is the quotient
    or sum the receipt wrote before, bit for bit, and nothing is withheld."""
    frame = local_frame(default_households()).with_columns("person", A_MARITL=_A_MARITL)
    weights = np.array([120.0, 80.5, 200.0, 55.25, 64.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        composition = annual.composition_diagnostics(frame, weights)
    assert composition["unavailable"] == {}
    person = frame.person
    schema = frame.schema
    ids = frame.table("household")[schema.entity_id_column("household")].to_numpy()
    membership = person[schema.membership_column("household")].to_numpy()
    member = np.array([int(np.flatnonzero(ids == m)[0]) for m in membership])
    person_weight = weights[member]
    size = np.bincount(member, minlength=len(weights))
    alone = size[member] == 1
    age = person["age"].to_numpy()
    female = person["is_female"].to_numpy(dtype=bool)
    married = np.isin(np.array(_A_MARITL), [1, 2, 3, 6])
    for lower in (65, 85):
        for sex, is_female in (("female", True), ("male", False)):
            chosen = (age >= lower) & (female == is_female)
            total = float(person_weight[chosen].sum())
            group = composition["groups"][f"{lower}_plus_{sex}"]
            assert group == {
                "persons": total,
                "living_alone_share": float(person_weight[chosen & alone].sum())
                / total,
                "married_share": float(person_weight[chosen & married].sum()) / total,
                "married_share_unavailable": None,
            }
    assert composition["mean_household_size"] == float(
        (weights * size).sum() / weights.sum()
    )
    assert composition["multigenerational_share_65_plus"] == 0.0
    assert composition["marital_codes"]["coverage"] == 1.0


def test_composition_gives_the_reason_for_each_share_of_an_empty_group():
    """A woman of 70 and a man of 68: no one is 85 or over, so each 85-plus
    share is 0 over 0. It was a bare null; it is now null with its reason,
    the married share's in ``married_share_unavailable`` and the others' in
    ``unavailable``."""
    households = [
        Household(6, 1, 40.0, ((70, True, False, 0, 0, 0.0, 0.0),)),
        Household(6, 3, 60.0, ((68, False, False, 0, 0, 0.0, 0.0),)),
    ]
    frame = local_frame(households).with_columns("person", A_MARITL=[4, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        composition = annual.composition_diagnostics(frame, np.array([40.0, 60.0]))
    for sex in ("female", "male"):
        empty = f"withheld: the weighted count of {sex} persons 85 and over is 0"
        assert composition["groups"][f"85_plus_{sex}"] == {
            "persons": 0.0,
            "living_alone_share": None,
            "married_share": None,
            "married_share_unavailable": f"{empty}, so the quotient is undefined",
        }
        assert composition["unavailable"][
            f"groups.85_plus_{sex}.living_alone_share"
        ] == (f"{empty}, so the quotient is undefined")
    assert set(composition["unavailable"]) == {
        "groups.85_plus_female.living_alone_share",
        "groups.85_plus_male.living_alone_share",
    }
    assert composition["groups"]["65_plus_female"] == {
        "persons": 40.0,
        "living_alone_share": 1.0,
        "married_share": 0.0,
        "married_share_unavailable": None,
    }
    json.dumps(composition, allow_nan=False)


def test_composition_withholds_what_float64_cannot_hold():
    """Two women of 70 and 72, one married and one widowed, each alone in a
    household of weight ``1e308``. Their weighted count sums past float64's
    largest value: the married share came out ``1e308 / inf``, 0, where it is
    one half. Each share, count and mean over that sum is now null with its
    reason, the receipt stays writable as JSON, and a count that float64
    holds (the widowed woman's ``1e308``) is kept."""
    households = [
        Household(6, 1, 1.0, ((70, True, False, 0, 0, 0.0, 0.0),)),
        Household(6, 3, 1.0, ((72, True, False, 0, 0, 0.0, 0.0),)),
    ]
    frame = local_frame(households).with_columns("person", A_MARITL=[1, 4])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        composition = annual.composition_diagnostics(frame, np.array([1e308, 1e308]))
    women = "the weighted count of female persons 65 and over"
    group = composition["groups"]["65_plus_female"]
    assert group == {
        "persons": None,
        "living_alone_share": None,
        "married_share": None,
        "married_share_unavailable": f"withheld: {women} is not finite in float64",
    }
    unavailable = composition["unavailable"]
    assert unavailable["groups.65_plus_female.persons"] == (
        f"withheld: {women} is not finite in float64"
    )
    assert unavailable["groups.65_plus_female.living_alone_share"] == (
        f"withheld: the value divided by {women} is not finite in float64"
    )
    for name in (
        "multigenerational_share_65_plus",
        "mean_household_size",
        "marital_codes.coverage",
    ):
        assert unavailable[name].startswith("withheld: ")
        assert name.split(".")[0] in composition
    assert composition["multigenerational_share_65_plus"] is None
    assert composition["mean_household_size"] is None
    assert composition["marital_codes"]["coverage"] is None
    assert composition["marital_counts"]["65_plus"] == {
        "widowed": 1e308,
        "never_married": 0.0,
        "unavailable": None,
    }
    json.dumps(composition, allow_nan=False)


def test_the_ss_area_marital_view_derives_from_the_cps_code_mapping():
    """The builder reads A_MARITL through the one CPS code table, viewed in
    the Social Security area files' four statuses: separated counts as
    married, every other code keeps its status. Both live in
    ``microcosm.build.cps_constants``; the population-structure holdout
    reads the same table object, still importable from it by name."""
    from microcosm.build.cps_constants import (
        A_MARITL_SS_AREA_STATUS,
        A_MARITL_STATUS,
    )
    from microcosm.build.us_runtime import population_structure_holdout
    from microcosm.calibrate import MARITAL_STATUSES

    assert annual.A_MARITL_SS_AREA_STATUS is A_MARITL_SS_AREA_STATUS
    assert population_structure_holdout.A_MARITL_STATUS is A_MARITL_STATUS
    assert not hasattr(population_structure_holdout, "A_MARITL_SS_AREA_STATUS")
    assert not hasattr(annual, "CPS_MARITAL_STATUS")
    assert list(A_MARITL_SS_AREA_STATUS) == list(A_MARITL_STATUS)
    for code, status in A_MARITL_STATUS.items():
        expected = "married" if status == "separated" else status
        assert A_MARITL_SS_AREA_STATUS[code] == expected
    assert set(A_MARITL_SS_AREA_STATUS.values()) == set(MARITAL_STATUSES)
    with pytest.raises(TypeError):
        A_MARITL_SS_AREA_STATUS[8] = "married"
    with pytest.raises(TypeError):
        A_MARITL_STATUS[8] = "married"


def test_importing_the_builder_does_not_load_the_us_runtime_package():
    """The builder reads the CPS marital table from the light constants
    module, so importing it runs no ``microcosm.build.us_runtime``
    initializer, which imports dozens of runtime modules. The check runs in
    a fresh interpreter: this process may have loaded the package already
    (the engine stand-ins import its writer)."""
    script = "\n".join(
        [
            "import json, sys",
            "import microcosm.build.us_annual_static_aging",
            "print(json.dumps(sorted(sys.modules)))",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    loaded = set(json.loads(result.stdout.strip().splitlines()[-1]))
    assert {
        "microcosm.build.us_annual_static_aging",
        "microcosm.build.cps_constants",
    } <= loaded
    runtime = sorted(
        name
        for name in loaded
        if name == "microcosm.build.us_runtime"
        or name.startswith("microcosm.build.us_runtime.")
    )
    assert runtime == []


def test_each_receipt_carries_base_and_projected_composition(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path, person_columns={"A_MARITL": _A_MARITL})
    annual.build_annual_static_aging(**kwargs, years=[2026])
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    frame = local_frame(default_households()).with_columns("person", A_MARITL=_A_MARITL)
    base = frame.weights_for("household").values
    # The receipt went through JSON, which keeps every float exactly.
    assert receipt["composition"]["base"] == json.loads(
        json.dumps(annual.composition_diagnostics(frame, base))
    )
    written = read_tables(kwargs["output_dir"] / "microcosm_us_2026_acs_local.h5")
    projected = written["household"]["household_weight"].to_numpy()
    assert receipt["composition"]["projected"] == json.loads(
        json.dumps(annual.composition_diagnostics(frame, projected))
    )


# --- Chronicle's population pins ----------------------------------------------------

#: The digests Chronicle registers at the pinned commit (PolicyEngine/chronicle#471,
#: merged as 00151520f3): the CBO one is the January 2026 digest this module
#: pinned before, unchanged.
_CHRONICLE_COMMIT = "00151520f356529d93725ccda1167d9fa2cb6454"
_CBO_JANUARY_2026 = "9f0d8b9032e177f05d3b3dbf853e3fa34c3333098e31845276c45bc55b23dfe0"
_SSA_TR2024 = "cb6ab96eba35554e92e279e839662106602078ba7ff0dfaa306a8a0ca5a919e5"


def test_the_pin_names_chronicle_s_two_population_registrations():
    pins = annual.SS_AREA_POPULATION_PINS
    assert (pins["repository"], pins["commit"]) == (
        "PolicyEngine/chronicle",
        _CHRONICLE_COMMIT,
    )
    ssa, cbo = pins["registrations"]["ssa"], pins["registrations"]["cbo"]
    assert (ssa["package_id"], ssa["sha256"], ssa["size_bytes"]) == (
        "ssa-trustees-population-tr2024",
        _SSA_TR2024,
        1_294_096,
    )
    assert (cbo["package_id"], cbo["sha256"], cbo["size_bytes"]) == (
        "cbo-ss-area-population-2026-01",
        _CBO_JANUARY_2026,
        1_756_575,
    )
    assert {ssa["registration_kind"], cbo["registration_kind"]} == {"raw_only"}
    assert ssa["path"] == (
        "db/data/ssa/trustees_population_tr2024_raw_only/SSPopJul_TR2024.csv"
    )
    assert cbo["path"] == (
        "db/data/cbo/ss_area_population_2026_01_raw_only/ss_area_population_2026-01.csv"
    )
    assert annual.CBO_JANUARY_2026_SHA256 == _CBO_JANUARY_2026
    assert annual.CBO_JANUARY_2026_VINTAGE == cbo["vintage"] == "cbo_2026_01"
    assert annual.SSA_TR2024_SHA256 == _SSA_TR2024


def _packaged_pin() -> dict:
    from importlib.resources import files

    return json.loads(
        files("microcosm.build")
        .joinpath(annual.SS_AREA_POPULATION_PINS_RESOURCE)
        .read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda pin: pin.update(repository="someone/chronicle"), "schema 1"),
        (lambda pin: pin.update(schema_version=True), "schema 1"),
        (lambda pin: pin.update(note="x"), "exactly"),
        (lambda pin: pin["registrations"]["cbo"].update(path=5), "nonempty text"),
        (lambda pin: pin["registrations"]["ssa"].update(filename=""), "nonempty text"),
        (lambda pin: pin.update(commit="0015152"), "full Chronicle commit"),
        (lambda pin: pin["registrations"].pop("ssa"), "exactly"),
        (lambda pin: pin["registrations"]["cbo"].pop("vintage"), "exactly"),
        (lambda pin: pin["registrations"]["cbo"].update(extra=1), "exactly"),
        (lambda pin: pin["registrations"]["ssa"].update(sha256="AB" * 32), "hex"),
        (lambda pin: pin["registrations"]["ssa"].update(size_bytes=0), "positive"),
        (lambda pin: pin["registrations"]["ssa"].update(size_bytes=True), "positive"),
        (lambda pin: pin["registrations"]["cbo"].update(path="/etc/x"), "checkout"),
        (
            lambda pin: pin["registrations"]["cbo"].update(manifest_path="../m.yaml"),
            "checkout",
        ),
    ],
)
def test_a_malformed_pin_is_refused(tmp_path, monkeypatch, change, match):
    pin = _packaged_pin()
    change(pin)
    (tmp_path / annual.SS_AREA_POPULATION_PINS_RESOURCE).write_text(json.dumps(pin))
    monkeypatch.setattr(annual, "files", lambda package: tmp_path)
    with pytest.raises(ValueError, match=match):
        annual.load_ss_area_population_pins()


def _chronicle_checkout(
    root: Path, ssa: Path, cbo: Path, monkeypatch, changes=None, paths=None
) -> Path:
    """A Chronicle checkout holding ``ssa`` and ``cbo`` at the pinned paths,
    each with a manifest that registers it as the pin says. The synthetic
    files take over the pin's digests and sizes, in the pin and in the
    digest constants taken from it. ``changes`` maps ``ssa`` or ``cbo`` to a
    function that edits that manifest before it is written; ``paths`` maps
    either to another pinned path for its file."""
    from types import MappingProxyType

    import yaml

    manifest_changes = changes or {}
    sources = {"ssa": ssa, "cbo": cbo}
    pins = {
        key: MappingProxyType(
            {
                **annual.SS_AREA_POPULATION_PINS["registrations"][key],
                "sha256": sha256(source),
                "size_bytes": source.stat().st_size,
                **({"path": paths[key]} if key in (paths or {}) else {}),
            }
        )
        for key, source in sources.items()
    }
    monkeypatch.setattr(
        annual,
        "SS_AREA_POPULATION_PINS",
        MappingProxyType(
            {
                **annual.SS_AREA_POPULATION_PINS,
                "registrations": MappingProxyType(pins),
            }
        ),
    )
    monkeypatch.setattr(annual, "SSA_TR2024_SHA256", sha256(ssa))
    monkeypatch.setattr(annual, "CBO_JANUARY_2026_SHA256", sha256(cbo))
    for key, source in sources.items():
        pin = pins[key]
        target = root / pin["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest = {
            "source_id": pin["source_id"],
            "package_id": pin["package_id"],
            "registration_kind": pin["registration_kind"],
            "files": {
                pin["file_key"]: {
                    "filename": pin["filename"],
                    "sha256": pin["sha256"],
                    "size_bytes": pin["size_bytes"],
                    "vintage": pin["vintage"],
                }
            },
        }
        if key in manifest_changes:
            manifest_changes[key](manifest)
        manifest_path = root / pin["manifest_path"]
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(yaml.safe_dump(manifest))
    return root


def _without_paths(value):
    """A receipt or manifest value with every ``path`` field dropped."""
    if isinstance(value, dict):
        return {k: _without_paths(v) for k, v in value.items() if k != "path"}
    if isinstance(value, list):
        return [_without_paths(v) for v in value]
    return value


def test_a_build_from_a_chronicle_checkout_makes_the_comparison(tmp_path, monkeypatch):
    """With chronicle_root and no ssa_csv, the SSA source reads Chronicle's
    SSA table and the receipts compare the weights' growth with Chronicle's
    CBO file. The weights, tables and receipts equal a build given the same
    two files explicitly; only the paths and inputs.chronicle differ. The
    explicit SSA file takes Chronicle's file name, which the receipts' source
    label carries."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    ssa = tmp_path / "explicit" / "SSPopJul_TR2024.csv"
    ssa.parent.mkdir()
    shutil.copyfile(kwargs["ssa_csv"], ssa)
    kwargs["ssa_csv"] = ssa
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch
    )
    explicit = annual.build_annual_static_aging(
        **kwargs, years=[2026, 2027], vintage_cbo_csv=cbo
    )
    pinned = {k: v for k, v in kwargs.items() if k not in ("ssa_csv", "ssa_sha256")}
    pinned["output_dir"] = tmp_path / "from_chronicle"
    manifest = annual.build_annual_static_aging(
        **pinned, years=[2026, 2027], chronicle_root=root
    )
    pins = annual.SS_AREA_POPULATION_PINS
    ssa_pin, cbo_pin = (pins["registrations"][k] for k in ("ssa", "cbo"))
    assert manifest["inputs"]["ssa"] == {
        "path": str(root / ssa_pin["path"]),
        "sha256": sha256(kwargs["ssa_csv"]),
    }
    assert manifest["inputs"]["vintage_cbo"] == {
        "path": str(root / cbo_pin["path"]),
        "sha256": sha256(cbo),
    }
    assert "cbo" not in manifest["inputs"]
    chronicle = manifest["inputs"]["chronicle"]
    assert (chronicle["repository"], chronicle["pin_commit"]) == (
        "PolicyEngine/chronicle",
        _CHRONICLE_COMMIT,
    )
    assert chronicle["root"] == str(root)
    assert chronicle["registrations"]["ssa"] == {
        "source_id": "ssa",
        "package_id": "ssa-trustees-population-tr2024",
        "registration_kind": "raw_only",
        "manifest_path": ssa_pin["manifest_path"],
        "path": ssa_pin["path"],
        "sha256": sha256(kwargs["ssa_csv"]),
        "used_as": ["ssa_csv"],
    }
    assert chronicle["registrations"]["cbo"]["used_as"] == ["vintage_cbo_csv"]
    assert chronicle["registrations"]["cbo"]["package_id"] == (
        "cbo-ss-area-population-2026-01"
    )
    assert "chronicle" not in explicit["inputs"]
    assert manifest["settings"] == explicit["settings"]
    for year in (2026, 2027):
        name = f"projection_{year}.json"
        receipt = json.loads((pinned["output_dir"] / name).read_text())
        factor = receipt["vintages"]["factor_demographics"]
        assert (factor["compared"], factor["sha256"]) == (True, sha256(cbo))
        assert Path(factor["path"]) == root / cbo_pin["path"]
        assert _without_paths(receipt) == _without_paths(
            json.loads((kwargs["output_dir"] / name).read_text())
        )
        h5 = f"microcosm_us_{year}_acs_local.h5"
        ours = read_tables(pinned["output_dir"] / h5)
        theirs = read_tables(kwargs["output_dir"] / h5)
        for entity, table in theirs.items():
            pd.testing.assert_frame_equal(ours[entity], table)


@pytest.mark.parametrize("explicit", ["ssa", "vintage", "cbo", "cbo_january", "all"])
def test_explicit_files_take_precedence_over_the_checkout(
    tmp_path, monkeypatch, explicit
):
    """An argument given explicitly keeps its place over the checkout's
    file, and inputs.chronicle names only the registrations the build took,
    with the arguments each supplied; with every file given explicitly it
    names none, though the checkout was still checked. The checkout's SSA
    table differs from the explicit one. The explicit comparison file is a
    copy of the checkout's at another path, since only the January 2026
    file serves the comparison. Under the CBO source the comparison still
    comes from the checkout, whether the explicit weights' file is another
    CBO table, one that grows 5% more by 2026 (``cbo``), or a copy of the
    January 2026 file, which would serve the comparison without a checkout
    (``cbo_january``): --cbo-csv never stands in for --vintage-cbo-csv
    there."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    other = tmp_path / "SSPopJul_TR2024.csv"
    shutil.copyfile(kwargs["ssa_csv"], other)
    with other.open("a") as stream:
        stream.write("\n")
    root = _chronicle_checkout(tmp_path / "chronicle", other, cbo, monkeypatch)
    elsewhere = tmp_path / "elsewhere" / cbo.name
    elsewhere.parent.mkdir()
    shutil.copyfile(cbo, elsewhere)
    pins = annual.SS_AREA_POPULATION_PINS["registrations"]
    from_checkout = {key: str(root / pins[key]["path"]) for key in ("ssa", "cbo")}
    arguments = {k: v for k, v in kwargs.items() if k not in ("ssa_csv", "ssa_sha256")}
    options = {"years": [2026], "chronicle_root": root}
    if explicit in ("ssa", "all"):
        options.update(ssa_csv=kwargs["ssa_csv"], ssa_sha256=kwargs["ssa_sha256"])
    if explicit in ("vintage", "all"):
        options["vintage_cbo_csv"] = elsewhere
    weights = write_cbo_csv(tmp_path / "ss_area_population_2025-01.csv")
    table = pd.read_csv(weights)
    table.loc[table["year"] >= 2026, "number_of_people"] *= 1.05
    table.to_csv(weights, index=False)
    assert sha256(weights) != sha256(cbo)
    if explicit == "cbo_january":
        weights = elsewhere
    if explicit in ("cbo", "cbo_january"):
        options.update(
            demographic_source="cbo", cbo_csv=weights, cbo_sha256=sha256(weights)
        )
    manifest = annual.build_annual_static_aging(**arguments, **options)
    inputs = manifest["inputs"]
    registrations = inputs["chronicle"]["registrations"]
    used = {key: entry["used_as"] for key, entry in registrations.items()}
    if explicit in ("ssa", "all"):
        assert inputs["ssa"] == {
            "path": str(Path(kwargs["ssa_csv"]).absolute()),
            "sha256": kwargs["ssa_sha256"],
        }
    else:
        assert inputs["ssa"] == {"path": from_checkout["ssa"], "sha256": sha256(other)}
    vintage = str(elsewhere) if explicit in ("vintage", "all") else from_checkout["cbo"]
    assert inputs["vintage_cbo"] == {"path": vintage, "sha256": sha256(cbo)}
    if explicit in ("cbo", "cbo_january"):
        assert inputs["cbo"] == {"path": str(weights), "sha256": sha256(weights)}
    else:
        assert "cbo" not in inputs
    assert (
        used
        == {
            "ssa": {"cbo": ["vintage_cbo_csv"]},
            "vintage": {"ssa": ["ssa_csv"]},
            "cbo": {"ssa": ["ssa_csv"], "cbo": ["vintage_cbo_csv"]},
            "cbo_january": {"ssa": ["ssa_csv"], "cbo": ["vintage_cbo_csv"]},
            "all": {},
        }[explicit]
    )
    assert inputs["chronicle"]["root"] == str(root)
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    factor = receipt["vintages"]["factor_demographics"]
    assert (factor["compared"], factor["path"]) == (True, vintage)
    assert factor["growth"] == pytest.approx(CBO_GROWTH**2)
    if explicit == "cbo":
        # The weights follow the explicit table; the comparison, the checkout.
        growth = receipt["vintages"]["demographic"]["growth"]
        assert growth == pytest.approx(1.05 * CBO_GROWTH**2)


def test_the_cbo_source_reads_the_checkout_s_cbo_file(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch
    )
    pinned = {k: v for k, v in kwargs.items() if k not in ("ssa_csv", "ssa_sha256")}
    manifest = annual.build_annual_static_aging(
        **pinned, years=[2026], chronicle_root=root, demographic_source="cbo"
    )
    cbo_path = str(
        root / annual.SS_AREA_POPULATION_PINS["registrations"]["cbo"]["path"]
    )
    assert manifest["inputs"]["cbo"] == {"path": cbo_path, "sha256": sha256(cbo)}
    assert manifest["inputs"]["vintage_cbo"]["path"] == cbo_path
    registrations = manifest["inputs"]["chronicle"]["registrations"]
    assert registrations["cbo"]["used_as"] == ["cbo_csv", "vintage_cbo_csv"]
    assert registrations["ssa"]["used_as"] == ["ssa_csv"]
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    assert receipt["vintages"]["factor_demographics"]["compared"] is True


def _float_size(entry):
    entry["size_bytes"] = float(entry["size_bytes"])


def _set_file(key, **fields):
    return {key: lambda manifest: next(iter(manifest["files"].values())).update(fields)}


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"ssa": lambda m: m.update(package_id="ssa-other")}, "not the pinned"),
        ({"cbo": lambda m: m.update(source_id="cbo2")}, "not the pinned"),
        ({"cbo": lambda m: m.update(registration_kind="committed")}, "not the pinned"),
        (_set_file("cbo", sha256="0" * 64), "not the pinned"),
        (_set_file("ssa", filename="SSPopJul_TR2025.csv"), "not the pinned"),
        (_set_file("ssa", size_bytes=1), "not the pinned"),
        (_set_file("cbo", vintage="cbo_2026_02"), "not the pinned"),
        (
            {"ssa": lambda m: _float_size(next(iter(m["files"].values())))},
            "not the pinned",
        ),
        (
            {"cbo": lambda m: m["files"].update(extra={"filename": "x.csv"})},
            "exactly one file",
        ),
    ],
)
def test_a_checkout_that_does_not_match_the_pin_is_refused(
    tmp_path, monkeypatch, changes, match
):
    """Each manifest must be the pinned registration of the pinned file, and
    the file must have the size its manifest states; the build stops before
    it writes anything."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch, changes
    )
    with pytest.raises(ValueError, match=match):
        annual.build_annual_static_aging(**kwargs, years=[2026], chronicle_root=root)
    assert not kwargs["output_dir"].exists()


@pytest.mark.parametrize("key", ["ssa", "cbo"])
@pytest.mark.parametrize("explicit", [False, True])
def test_a_checkout_file_that_differs_from_its_pin_is_refused(
    tmp_path, monkeypatch, key, explicit
):
    """A file whose bytes are not the pinned ones, at the pinned size and
    with a manifest that states the pinned digest, is refused before the
    build writes anything: also when explicit arguments stand in for every
    file, so the build would not use it."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch
    )
    target = root / annual.SS_AREA_POPULATION_PINS["registrations"][key]["path"]
    data = bytearray(target.read_bytes())
    data[-2] = ord("9") if data[-2] != ord("9") else ord("8")
    target.write_bytes(bytes(data))
    if explicit:
        options = {**kwargs, "vintage_cbo_csv": cbo}
    else:
        options = {
            k: v for k, v in kwargs.items() if k not in ("ssa_csv", "ssa_sha256")
        }
    with pytest.raises(ValueError, match="not the pinned"):
        annual.build_annual_static_aging(**options, years=[2026], chronicle_root=root)
    assert not kwargs["output_dir"].exists()


def test_a_missing_or_linked_checkout_file_is_refused(tmp_path, monkeypatch):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    with pytest.raises(ValueError, match="not a directory"):
        annual.build_annual_static_aging(
            **kwargs, years=[2026], chronicle_root=tmp_path / "nowhere"
        )
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch
    )
    target = root / annual.SS_AREA_POPULATION_PINS["registrations"]["cbo"]["path"]
    target.unlink()
    target.symlink_to(cbo)
    with pytest.raises(ValueError, match="regular file, not a link"):
        annual.build_annual_static_aging(**kwargs, years=[2026], chronicle_root=root)
    (
        root / annual.SS_AREA_POPULATION_PINS["registrations"]["ssa"]["manifest_path"]
    ).unlink()
    with pytest.raises(ValueError, match="checkout of PolicyEngine/chronicle"):
        annual.build_annual_static_aging(**kwargs, years=[2026], chronicle_root=root)
    assert not kwargs["output_dir"].exists()


def _pinned_build(kwargs: dict) -> dict:
    """The local build's arguments without the SSA file, for a checkout to
    supply."""
    return {k: v for k, v in kwargs.items() if k not in ("ssa_csv", "ssa_sha256")}


@pytest.mark.parametrize("source", ["ssa", "cbo"])
def test_each_checkout_file_is_read_once(tmp_path, monkeypatch, source):
    """The build checks and parses the bytes the checkout check read: each
    checkout file is read once before it is parsed, whichever arguments it
    supplies (under the CBO source, the CBO file is both the weights' file
    and the comparison file). The end-of-build recheck streams each path
    again; it does not read its bytes whole and is not counted here."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch
    )
    pins = annual.SS_AREA_POPULATION_PINS["registrations"]
    watched = {root / pins[key]["path"]: key for key in ("ssa", "cbo")}
    reads = dict.fromkeys(("ssa", "cbo"), 0)
    read_bytes = Path.read_bytes

    def counting(path):
        if path in watched:
            reads[watched[path]] += 1
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counting)
    manifest = annual.build_annual_static_aging(
        **_pinned_build(kwargs),
        years=[2026],
        chronicle_root=root,
        demographic_source=source,
    )
    assert reads == {"ssa": 1, "cbo": 1}
    used = {
        key: entry["used_as"]
        for key, entry in manifest["inputs"]["chronicle"]["registrations"].items()
    }
    assert (
        used
        == {
            "ssa": {"ssa": ["ssa_csv"], "cbo": ["vintage_cbo_csv"]},
            "cbo": {"ssa": ["ssa_csv"], "cbo": ["cbo_csv", "vintage_cbo_csv"]},
        }[source]
    )
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    assert receipt["vintages"]["factor_demographics"]["compared"] is True


def test_a_manifest_that_gives_a_key_twice_is_refused(tmp_path, monkeypatch):
    """YAML's safe loader keeps the last of two values for one key, so a
    manifest that registers its file twice would read as one registration;
    the checkout check refuses it instead."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch
    )
    pin = annual.SS_AREA_POPULATION_PINS["registrations"]["cbo"]
    manifest_path = root / pin["manifest_path"]
    text = manifest_path.read_text()
    assert f"files:\n  {pin['file_key']}:\n" in text
    manifest_path.write_text(
        text.replace(
            "files:\n",
            f"files:\n  {pin['file_key']}:\n    filename: other.csv\n",
            1,
        )
    )
    with pytest.raises(ValueError, match="given twice"):
        annual.build_annual_static_aging(
            **_pinned_build(kwargs), years=[2026], chronicle_root=root
        )
    manifest_path.write_text("- not\n- a mapping\n")
    with pytest.raises(ValueError, match="not a YAML mapping"):
        annual.build_annual_static_aging(
            **_pinned_build(kwargs), years=[2026], chronicle_root=root
        )
    assert not kwargs["output_dir"].exists()


def test_links_out_of_the_checkout_are_refused(tmp_path, monkeypatch):
    """A linked manifest is refused, and so is a file whose folder links out
    of the checkout; a checkout reached through a link is read as usual and
    recorded by the path given."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch
    )
    pins = annual.SS_AREA_POPULATION_PINS["registrations"]
    manifest_path = root / pins["ssa"]["manifest_path"]
    moved = tmp_path / "ssa-manifest.yaml"
    shutil.move(manifest_path, moved)
    manifest_path.symlink_to(moved)
    with pytest.raises(ValueError, match="regular file, not a link"):
        annual.build_annual_static_aging(
            **_pinned_build(kwargs), years=[2026], chronicle_root=root
        )
    manifest_path.unlink()
    shutil.move(moved, manifest_path)
    folder = (root / pins["cbo"]["path"]).parent
    outside = tmp_path / "outside"
    shutil.move(folder, outside)
    folder.symlink_to(outside, target_is_directory=True)
    # The folder holds the manifest and the file; the manifest is refused.
    with pytest.raises(ValueError, match="the manifest .* resolves outside"):
        annual.build_annual_static_aging(
            **_pinned_build(kwargs), years=[2026], chronicle_root=root
        )
    assert not kwargs["output_dir"].exists()
    folder.unlink()
    shutil.move(outside, folder)
    linked = tmp_path / "linked-checkout"
    linked.symlink_to(root, target_is_directory=True)
    manifest = annual.build_annual_static_aging(
        **_pinned_build(kwargs), years=[2026], chronicle_root=linked
    )
    assert manifest["inputs"]["chronicle"]["root"] == str(linked)
    assert manifest["inputs"]["ssa"]["path"] == str(linked / pins["ssa"]["path"])
    # The file's own guard: a pin whose CSV sits in a folder apart from its
    # manifest, that folder linked out of the checkout. The manifest passes;
    # the file is refused. (This re-pins CBO's path for the rest of the test.)
    separate = _chronicle_checkout(
        tmp_path / "separate",
        kwargs["ssa_csv"],
        cbo,
        monkeypatch,
        paths={"cbo": "db/data/cbo/elsewhere/ss_area_population_2026-01.csv"},
    )
    csv_folder = separate / "db/data/cbo/elsewhere"
    shutil.move(csv_folder, tmp_path / "outside-csv")
    csv_folder.symlink_to(tmp_path / "outside-csv", target_is_directory=True)
    output = tmp_path / "separate-output"
    with pytest.raises(ValueError, match="the file .* resolves outside"):
        annual.build_annual_static_aging(
            **{**_pinned_build(kwargs), "output_dir": output},
            years=[2026],
            chronicle_root=separate,
        )
    assert not output.exists()


def test_a_checkout_file_of_another_size_is_refused(tmp_path, monkeypatch):
    """A file that is not the pinned size is refused before it is read, even
    when its manifest states the pinned size; and a file the size check
    passes whose read gives another length (one changed in between) is
    refused on the bytes read."""
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    cbo = write_cbo_csv(tmp_path / "ss_area_population_2026-01.csv")
    root = _chronicle_checkout(
        tmp_path / "chronicle", kwargs["ssa_csv"], cbo, monkeypatch
    )
    target = root / annual.SS_AREA_POPULATION_PINS["registrations"]["ssa"]["path"]
    original = target.read_bytes()
    reads = []
    read_bytes = Path.read_bytes

    def counting(path):
        if path == target:
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counting)
    target.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match=r"has \d+ bytes, not the pinned"):
        annual.build_annual_static_aging(
            **_pinned_build(kwargs), years=[2026], chronicle_root=root
        )
    assert reads == []
    target.write_bytes(original)

    def longer(path):
        data = read_bytes(path)
        return data + b"\n" if path == target else data

    monkeypatch.setattr(Path, "read_bytes", longer)
    with pytest.raises(ValueError, match="bytes when read, not the pinned"):
        annual.build_annual_static_aging(
            **_pinned_build(kwargs), years=[2026], chronicle_root=root
        )
    assert not kwargs["output_dir"].exists()


def test_a_pin_changed_after_the_builder_loaded_it_is_refused(tmp_path, monkeypatch):
    """The runtime record would otherwise attest a pin other than the one the
    digests came from, so a build whose packaged pin changed after the
    builder loaded it stops, at its start or at its end."""
    monkeypatch.setattr(annual.importlib.metadata, "version", lambda name: "0")
    assert (
        annual._runtime_provenance()["source_sha256"][
            annual.SS_AREA_POPULATION_PINS_RESOURCE
        ]
        == annual.SS_AREA_POPULATION_PINS_SHA256
    )
    pin = _packaged_pin()
    pin["commit"] = "0" * 40
    (tmp_path / annual.SS_AREA_POPULATION_PINS_RESOURCE).write_text(json.dumps(pin))
    monkeypatch.setattr(annual, "files", lambda package: tmp_path)
    with pytest.raises(ValueError, match="changed after the builder was imported"):
        annual._runtime_provenance()


def test_without_a_checkout_the_ssa_file_and_its_digest_are_required(tmp_path):
    kwargs = local_build_kwargs(tmp_path)
    without = {k: v for k, v in kwargs.items() if k not in ("ssa_csv", "ssa_sha256")}
    with pytest.raises(ValueError, match="pass chronicle_root"):
        annual.build_annual_static_aging(**without)
    with pytest.raises(ValueError, match="go together"):
        annual.build_annual_static_aging(**without, ssa_csv=kwargs["ssa_csv"])
    with pytest.raises(ValueError, match="or chronicle_root"):
        annual.build_annual_static_aging(**kwargs, demographic_source="cbo")
    assert not kwargs["output_dir"].exists()


def test_the_command_takes_a_chronicle_checkout_instead_of_the_ssa_file():
    args = annual.command_parser().parse_args(
        [
            "--chronicle-root=chronicle",
            "--model-source=model",
            f"--model-commit={'c' * 40}",
            "--model-version=2.2.1",
            "--output-dir=candidate",
        ]
    )
    assert args.chronicle_root == "chronicle"
    assert (args.ssa_csv, args.ssa_sha256) == (None, None)


def test_the_runtime_record_hashes_the_pin_and_its_reader(monkeypatch):
    import hashlib
    from importlib.resources import files

    from microcosm.build import pinned_inputs

    monkeypatch.setattr(annual.importlib.metadata, "version", lambda name: "0")
    sources = annual._runtime_provenance()["source_sha256"]
    pin = (
        files("microcosm.build")
        .joinpath(annual.SS_AREA_POPULATION_PINS_RESOURCE)
        .read_bytes()
    )
    assert sources["us_ss_area_population_pins.json"] == (
        hashlib.sha256(pin).hexdigest()
    )
    assert sources["pinned_inputs.py"] == sha256(Path(pinned_inputs.__file__))


# The pooled Social Security factor.

#: One amount per default-household person (ages 40, 37, 9, 82, 91, 85, 26).
_SOCIAL_SECURITY = {
    "social_security_retirement": [0.0, 0.0, 0.0, 18_000.0, 24_000.0, 21_000.0, 0.0],
    "social_security_disability": [9_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12_000.0],
    "social_security_survivors": [0.0, 0.0, 0.0, 0.0, 0.0, 7_000.0, 0.0],
    "social_security_dependents": [0.0, 0.0, 2_000.0, 0.0, 0.0, 0.0, 0.0],
}


def _with_social_security(columns, years, *, system):
    """The stand-in map, with the benefit columns (and any stored sum or
    other column below) following one total."""
    totals, indices, mapping = uprating_map(columns, years, system=system)
    totals = {
        **totals,
        "ss": {year: 50.0 * 1.06 ** (year - years[0]) for year in years},
    }
    followers = (
        *_SOCIAL_SECURITY,
        "social_security",
        "social_security_lagged",
        "social_security_retirement_reported",
    )
    benefits = {column: "ss" for column in followers if column in columns}
    return totals, indices, {**mapping, **benefits}


def _social_security_build(
    tmp_path, monkeypatch, *, extra=None, **options
) -> tuple[dict, dict]:
    install_engine_stand_ins(monkeypatch)
    monkeypatch.setattr(annual, "uprating_series", _with_social_security)
    kwargs = local_build_kwargs(
        tmp_path, person_columns={**_SOCIAL_SECURITY, **(extra or {})}
    )
    manifest = annual.build_annual_static_aging(**kwargs, years=[2026], **options)
    return kwargs, manifest


def test_pooled_social_security_columns_share_one_factor(tmp_path, monkeypatch):
    kwargs, manifest = _social_security_build(
        tmp_path, monkeypatch, social_security_factor="pooled"
    )
    members = list(annual.SOCIAL_SECURITY_COLUMNS)
    assert manifest["settings"]["social_security_factor"] == "pooled"
    assert manifest["settings"]["column_groups"] == {
        "social_security": {"columns": members, "borrowers": []}
    }
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    assert "ss" not in receipt["ungrouped_shared_series"]
    (group,) = receipt["column_groups"]
    assert (group["name"], group["columns"], group["series"]) == (
        "social_security",
        members,
        "ss",
    )
    assert group["growth"] == pytest.approx(1.06**2)
    assert group["factor"] == pytest.approx(
        group["growth"] * group["base_positive"] / group["aged_positive"], rel=1e-15
    )
    assert {receipt["factors"][column] for column in members} == {group["factor"]}
    # The other mapped columns keep their own factors.
    assert "employment_income_before_lsr" in receipt["factors"]
    written = read_tables(kwargs["output_dir"] / "microcosm_us_2026_acs_local.h5")
    for column, values in _SOCIAL_SECURITY.items():
        np.testing.assert_allclose(
            written["person"][column], np.array(values) * group["factor"], rtol=1e-12
        )


def test_the_local_line_keeps_per_column_social_security_factors_by_default(
    tmp_path, monkeypatch
):
    # A default local rebuild keeps the County Files line's values: the
    # local-area line pools only when asked (design item 3).
    calls: list = []
    real_static_aging = annual.static_aging

    def recording(frame, **options):
        calls.append(options)
        return real_static_aging(frame, **options)

    (tmp_path / "default").mkdir()
    (tmp_path / "per_column").mkdir()
    monkeypatch.setattr(annual, "static_aging", recording)
    default_kwargs, default_manifest = _social_security_build(
        tmp_path / "default", monkeypatch
    )
    per_kwargs, _ = _social_security_build(
        tmp_path / "per_column", monkeypatch, social_security_factor="per_column"
    )
    assert annual.DEFAULT_SOCIAL_SECURITY_FACTORS[annual.LOCAL_LINE] == "per_column"
    assert default_manifest["settings"]["social_security_factor"] == "per_column"
    assert "column_groups" not in default_manifest["settings"]
    assert [call.get("column_groups") for call in calls] == [None, None]
    receipts = [
        json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
        for kwargs in (default_kwargs, per_kwargs)
    ]
    assert receipts[0]["factors"] == receipts[1]["factors"]
    assert "column_groups" not in receipts[0]


def test_per_column_social_security_factors_stay_ungrouped_with_the_same_weights(
    tmp_path, monkeypatch
):
    """``per_column`` passes no group: each Social Security column keeps a
    factor of its own, the receipt lists their total among the shared
    series, and the weights equal a pooled build's, whose factor lies
    between the columns' own."""
    calls: list = []
    real_static_aging = annual.static_aging

    def recording(frame, **options):
        calls.append(options)
        return real_static_aging(frame, **options)

    (tmp_path / "per_column").mkdir()
    (tmp_path / "pooled").mkdir()
    per_kwargs, per_manifest = _social_security_build(
        tmp_path / "per_column", monkeypatch, social_security_factor="per_column"
    )
    monkeypatch.setattr(annual, "static_aging", recording)
    pooled_kwargs, _ = _social_security_build(
        tmp_path / "pooled", monkeypatch, social_security_factor="pooled"
    )
    assert per_manifest["settings"]["social_security_factor"] == "per_column"
    assert "column_groups" not in per_manifest["settings"]
    per = json.loads((per_kwargs["output_dir"] / "projection_2026.json").read_text())
    pooled = json.loads(
        (pooled_kwargs["output_dir"] / "projection_2026.json").read_text()
    )
    assert "column_groups" not in per
    # Per-column factors leave Social Security among the shared series.
    assert per["ungrouped_shared_series"]["ss"] == sorted(
        annual.SOCIAL_SECURITY_COLUMNS
    )
    assert calls[0]["column_groups"] == {
        "social_security": ColumnGroup(annual.SOCIAL_SECURITY_COLUMNS)
    }
    own = [per["factors"][column] for column in annual.SOCIAL_SECURITY_COLUMNS]
    assert len(set(own)) > 1
    # The pooled factor is a weighted mediant of the columns' own factors.
    assert min(own) <= pooled["column_groups"][0]["factor"] <= max(own)
    # The factor choice never reaches the weights.
    written = {
        name: read_tables(kwargs["output_dir"] / "microcosm_us_2026_acs_local.h5")
        for name, kwargs in (("per", per_kwargs), ("pooled", pooled_kwargs))
    }
    np.testing.assert_array_equal(
        written["per"]["household"]["household_weight"],
        written["pooled"]["household"]["household_weight"],
    )


def test_a_stored_social_security_sum_borrows_the_pooled_factor(tmp_path, monkeypatch):
    total = list(np.sum(list(_SOCIAL_SECURITY.values()), axis=0))
    (tmp_path / "plain").mkdir()
    (tmp_path / "with_sum").mkdir()
    plain_kwargs, _ = _social_security_build(
        tmp_path / "plain", monkeypatch, social_security_factor="pooled"
    )
    kwargs, manifest = _social_security_build(
        tmp_path / "with_sum",
        monkeypatch,
        extra={"social_security": total},
        social_security_factor="pooled",
    )
    assert manifest["settings"]["column_groups"]["social_security"]["borrowers"] == [
        "social_security"
    ]
    receipt = json.loads((kwargs["output_dir"] / "projection_2026.json").read_text())
    (group,) = receipt["column_groups"]
    assert group["borrowers"] == ["social_security"]
    assert receipt["factors"]["social_security"] == group["factor"]
    # The sum adds nothing to the pooled totals: they and the factor are the
    # four types' alone.
    plain = json.loads(
        (plain_kwargs["output_dir"] / "projection_2026.json").read_text()
    )
    (alone,) = plain["column_groups"]
    for key in ("factor", "base_positive", "aged_positive"):
        assert group[key] == alone[key]
    written = read_tables(kwargs["output_dir"] / "microcosm_us_2026_acs_local.h5")
    np.testing.assert_allclose(
        written["person"]["social_security"],
        np.array(total) * group["factor"],
        rtol=1e-12,
    )


def test_an_undeclared_column_on_the_pooled_series_fails_the_build(
    tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="member or a borrower"):
        _social_security_build(
            tmp_path,
            monkeypatch,
            extra={"social_security_lagged": [0.0] * 7},
            social_security_factor="pooled",
        )


def test_a_pooled_build_whose_base_stores_no_member_refuses_the_followers(
    tmp_path, monkeypatch
):
    install_engine_stand_ins(monkeypatch)
    monkeypatch.setattr(annual, "uprating_series", _with_social_security)
    kwargs = local_build_kwargs(
        tmp_path,
        person_columns={
            "social_security_retirement_reported": _SOCIAL_SECURITY[
                "social_security_retirement"
            ]
        },
    )
    with pytest.raises(
        ValueError,
        match=r"\['social_security_retirement_reported'\] follow the Social "
        "Security total, but the base stores none",
    ):
        annual.build_annual_static_aging(
            **kwargs, years=[2026], social_security_factor="pooled"
        )


def _with_retirement_moved(columns, years, *, system):
    """An engine that grows retirement by a national total of its own and
    every other Social Security column, the reported disability twin
    included, by the shared one."""
    totals, indices, mapping = _with_social_security(columns, years, system=system)
    totals = {**totals, "ss_retirement": dict(totals["ss"])}
    mapping = dict(mapping)
    if "social_security_disability_reported" in columns:
        mapping["social_security_disability_reported"] = "ss"
    if "social_security_retirement" in columns:
        mapping["social_security_retirement"] = "ss_retirement"
    return totals, indices, mapping


@pytest.mark.parametrize(
    "engine, stored, match",
    [
        # Sol review r1 of #1965: retirement moved to another total. Checking
        # only the stored columns would pool retirement alone and leave the
        # disability twin a factor of its own.
        (
            _with_retirement_moved,
            {
                "social_security_retirement": "social_security_retirement",
                "social_security_disability_reported": "social_security_disability",
            },
            r"maps \{'social_security_retirement': 'ss_retirement \(national "
            r"total\)', 'social_security_disability': 'ss \(national total\)'",
        ),
        # An engine that grows none of them by any series.
        (
            uprating_map,
            {column: column for column in _SOCIAL_SECURITY},
            r"'social_security_retirement': 'no uprating series'.*"
            r"'social_security': 'no uprating series'",
        ),
    ],
)
def test_a_pooled_build_needs_the_whole_declaration_on_one_total(
    tmp_path, monkeypatch, engine, stored, match
):
    install_engine_stand_ins(monkeypatch)
    monkeypatch.setattr(annual, "uprating_series", engine)
    kwargs = local_build_kwargs(
        tmp_path,
        person_columns={
            column: _SOCIAL_SECURITY[source] for column, source in stored.items()
        },
    )
    with pytest.raises(ValueError, match=match):
        annual.build_annual_static_aging(
            **kwargs, years=[2026], social_security_factor="pooled"
        )
    assert not kwargs["output_dir"].exists()


def test_a_stored_sum_holding_a_type_the_base_does_not_store_fails_the_build(
    tmp_path, monkeypatch
):
    """Sol review r1 of #1965: retirement [100, 0] is the only type stored,
    beside a sum [100, 100] that also holds a benefit no stored type holds.
    Lent the pooled factor under weights [1, 1] to [2, 1] and growth 1.2, the
    sum would take 1.2 * 100 / 200 = 0.6 and its weighted total would fall
    from 200 to 2 * 60 + 60 = 180 instead of growing to 240 [I]. The
    contract verifier's weights [1, 1] to [1, 2] would give it 1.2 * 100 /
    100 = 1.2 and take it to 120 + 2 * 120 = 360 [I]: the sum misses the
    series either way. The check reads the stored values alone, before any
    weights are solved, so these same values fail the build whichever way
    the weights would move, and the error claims no direction."""
    install_engine_stand_ins(monkeypatch)
    monkeypatch.setattr(annual, "uprating_series", _with_social_security)
    zeros = [0.0] * 5
    kwargs = local_build_kwargs(
        tmp_path,
        person_columns={
            "social_security_retirement": [100.0, 0.0, *zeros],
            "social_security": [100.0, 100.0, *zeros],
        },
    )
    with pytest.raises(
        ValueError,
        match=r"stored 'social_security' borrows the pooled Social Security "
        r"factor, .*\['social_security_retirement'\], record by record; 1 of 7 "
        r"person records differ .* the first at row 1 \(social_security 100\.0, "
        r"the types' sum 0\.0\)\. A sum holding anything else, such as a type "
        r"the base does not store, takes a factor solved without it and need "
        r"not grow by the series: ",
    ):
        annual.build_annual_static_aging(
            **kwargs, years=[2026], social_security_factor="pooled"
        )
    assert not kwargs["output_dir"].exists()


def test_the_sum_check_allows_float_rounding_and_nothing_more():
    members = (
        "social_security_retirement",
        "social_security_disability",
        "social_security_survivors",
    )
    zeros = [0.0] * 6
    types = {
        column: [value, *zeros]
        for column, value in zip(members, (0.1, 0.2, 0.3), strict=True)
    }
    base = local_frame(default_households())

    def check(total, dtype=np.float64):
        frame = base.with_columns(
            "person",
            **{
                column: np.array(values, dtype=dtype)
                for column, values in types.items()
            },
            social_security=np.array(total, dtype=dtype),
        )
        annual.check_social_security_sums(frame, members, ("social_security",))

    # 0.6 against ((0.1 + 0.2) + 0.3) = 0.6000000000000001, one unit in the
    # last place apart: rounding, so it passes.
    check([0.6, *zeros])
    # A record whose types are all zero needs a sum of exactly zero.
    with pytest.raises(ValueError, match=r"1 of 7 person records .* at row 3"):
        check([0.6, 0.0, 0.0, 1e-300, 0.0, 0.0, 0.0])
    # An extra cent on the first record is no rounding.
    with pytest.raises(ValueError, match=r"1 of 7 person records .* at row 0"):
        check([0.61, *zeros])
    # A sum that is not a number never matches.
    with pytest.raises(ValueError, match=r"1 of 7 person records .* at row 0"):
        check([float("nan"), *zeros])
    # Float32 columns: float32's own sum of the three types is float32(0.6),
    # about 7.5e-9 from their float64 sum (relative 1.2e-8 [I]), within four
    # float32 epsilons (4.8e-7) though far beyond 1e-12.
    single = np.float32(0.1) + np.float32(0.2) + np.float32(0.3)
    check([single, *zeros], dtype=np.float32)
    # The sum and its types must sit on one entity.
    split = base.with_columns(
        "person", social_security_retirement=types["social_security_retirement"]
    ).with_columns("household", social_security=[0.1, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(
        ValueError,
        match=r"'social_security' sits on 'household' but members "
        r"\{'social_security_retirement': 'person'\}",
    ):
        annual.check_social_security_sums(
            split, ("social_security_retirement",), ("social_security",)
        )


def test_a_zero_float16_type_does_not_widen_the_sum_check() -> None:
    """r2 of microcosm#1965, P0 3: the gap allowed was four epsilons of the
    coarsest column times the record's scale, so a float16 type holding 0
    let float64 amounts ``[20000, 20000]`` carry a sum ``[20000, 20070]``.
    Each field now widens the gap only by its own amount's rounding."""
    members = ("social_security_retirement", "social_security_disability")
    zeros = [0.0] * 5
    base = local_frame(default_households())

    def check(retirement, disability, total):
        frame = base.with_columns(
            "person",
            social_security_retirement=np.array([*retirement, *zeros]),
            social_security_disability=np.array(
                [*disability, *zeros], dtype=np.float16
            ),
            social_security=np.array([*total, *zeros]),
        )
        annual.check_social_security_sums(frame, members, ("social_security",))

    check([20000.0, 20000.0], [0.0, 0.0], [20000.0, 20000.0])
    with pytest.raises(ValueError, match=r"1 of 7 person records .* at row 1"):
        check([20000.0, 20000.0], [0.0, 0.0], [20000.0, 20070.0])
    # A float16 type holding 1000 widens the gap by its own rounding, about
    # 3.9 (four float16 epsilons of 1000), and by no more.
    check([19000.0, 20000.0], [1000.0, 0.0], [20003.0, 20000.0])
    with pytest.raises(ValueError, match=r"1 of 7 person records .* at row 0"):
        check([19000.0, 20000.0], [1000.0, 0.0], [20005.0, 20000.0])


#: Three of the types, for the sum check's range tests.
_SUMMED_TYPES = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
)


def _check_first_person_sum(types: tuple[float, ...], total: float) -> None:
    """Check a stored sum of ``total`` against ``types`` on the first person
    of the default households; every other person holds zeros."""
    zeros = [0.0] * 6
    frame = local_frame(default_households()).with_columns(
        "person",
        **{
            column: np.array([value, *zeros])
            for column, value in zip(_SUMMED_TYPES, types, strict=True)
        },
        social_security=np.array([total, *zeros]),
    )
    annual.check_social_security_sums(frame, _SUMMED_TYPES, ("social_security",))


@pytest.mark.parametrize(
    "types, total",
    [
        # verify-R1a-numbers on #1965: types of opposite signs near float64's
        # limit cancel to a finite sum, 1e308 - 1e308 + 0 = 0 in any order,
        # while their magnitudes sum to 2e308, past float64's largest value
        # (about 1.8e308) [I]. The scale was infinite, so a stored 12,345,
        # 12,345 from the types' sum, passed.
        ((1e308, -1e308, 0.0), 12_345.0),
        # Types of one sign whose sum itself overflows: 1e308 + 1e308 = 2e308
        # [I]. The infinite sum already refused this record, as a difference;
        # it now fails as a sum float64 cannot hold.
        ((1e308, 1e308, 0.0), 1.7e308),
    ],
)
def test_the_sum_check_refuses_magnitudes_past_float64s_range(types, total):
    with pytest.raises(
        ValueError,
        match=r"stored 'social_security' cannot be checked against the sum of "
        r"the types .*: on 1 of 7 person records the magnitudes .* add up past "
        r"float64's largest value, so no relative tolerance bounds their gap; "
        r"the first is row 0 ",
    ):
        _check_first_person_sum(types, total)


@pytest.mark.parametrize(
    "types, total",
    [
        # One sign: 2**1022 + 2**1021 + 2**1020 = 7 * 2**1020, about 7.9e307,
        # exact in float64 and below its largest value [I].
        ((2.0**1022, 2.0**1021, 2.0**1020), 7 * 2.0**1020),
        # Opposite signs whose magnitudes sum to 1.5 * 2**1023, about 1.3e308,
        # still finite: 2**1023 - 2**1022 + 0 = 2**1022 exactly [I].
        ((2.0**1023, -(2.0**1022), 0.0), 2.0**1022),
    ],
)
def test_the_sum_check_passes_a_large_but_finite_sum(types, total):
    _check_first_person_sum(types, total)


def test_ungrouped_shared_series_lists_totals_several_columns_follow():
    mapping = {
        "wages": "soi.wages",
        "wages_last_year": "soi.wages",
        "pension": "soi.pension",
        "a": "ss",
        "b": "ss",
        "c": "ss",
        "rent": "cpi",
        "hourly": "cpi",
    }
    totals = {"soi.wages": {}, "soi.pension": {}, "ss": {}}
    groups = {"social_security": ColumnGroup(("a", "b"), ("c",))}
    assert annual.ungrouped_shared_series(mapping, totals, groups) == {
        "soi.wages": ["wages", "wages_last_year"]
    }
    assert annual.ungrouped_shared_series(mapping, totals, {}) == {
        "soi.wages": ["wages", "wages_last_year"],
        "ss": ["a", "b", "c"],
    }


def test_a_build_without_social_security_columns_passes_no_column_groups(
    tmp_path, monkeypatch
):
    install_engine_stand_ins(monkeypatch)
    # The engine grows the declared columns by one total, as policyengine-us
    # does; the base stores none of them.
    monkeypatch.setattr(annual, "uprating_series", _with_social_security)
    calls: list = []
    real_static_aging = annual.static_aging

    def recording(frame, **options):
        calls.append(options)
        return real_static_aging(frame, **options)

    monkeypatch.setattr(annual, "static_aging", recording)
    kwargs = local_build_kwargs(tmp_path)
    manifest = annual.build_annual_static_aging(
        **kwargs, years=[2026], social_security_factor="pooled"
    )
    assert "column_groups" not in calls[0]
    assert manifest["settings"]["social_security_factor"] == "pooled"
    assert "column_groups" not in manifest["settings"]


def test_an_unknown_social_security_factor_is_refused_before_work(
    tmp_path, monkeypatch
):
    install_engine_stand_ins(monkeypatch)
    kwargs = local_build_kwargs(tmp_path)
    with pytest.raises(ValueError, match="social_security_factor must be one of"):
        annual.build_annual_static_aging(
            **kwargs, years=[2026], social_security_factor="joint"
        )
    assert not kwargs["output_dir"].exists()


def test_the_social_security_factor_flag():
    required = [
        "--base-build-dir=base",
        "--ssa-csv=ssa.csv",
        f"--ssa-sha256={'b' * 64}",
        "--model-source=model",
        f"--model-commit={'c' * 40}",
        "--model-version=2.2.1",
        "--output-dir=candidate",
    ]
    parser = annual.command_parser()
    # Unset, the builder takes the line's default.
    assert parser.parse_args(required).social_security_factor is None
    args = parser.parse_args([*required, "--social-security-factor=per_column"])
    assert args.social_security_factor == "per_column"
    with pytest.raises(SystemExit):
        parser.parse_args([*required, "--social-security-factor=joint"])
