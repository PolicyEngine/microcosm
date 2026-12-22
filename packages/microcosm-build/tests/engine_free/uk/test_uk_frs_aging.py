"""Each pooled FRS year's money aged to the anchor year (microcosm#1765)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime import frs_aging
from microcosm.build.uk_runtime.frs_pool import (
    concat_frs_years,
    mint_frs_frame_ids,
    uk_frs_pool,
)
from microcosm.build.uk_runtime.frs_release import load_uk_frs_releases
from microcosm.build.uk_runtime.frs_spine import REGION_MAP, TENURE_MAP
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from test_support.microcosm_build.fragmented_tables import (
    fragmentation_warning_messages,
    with_fragmented_table,
)
from test_support.microcosm_build.frame_contents import (
    unchanged_columns_in_other_memory,
)

_THREE = ("2022_23", "2023_24", "2024_25")


def _stages():
    return {stage.stage: stage for stage in load_country_spec("uk").sources.stages}


def test_the_declaration_ages_or_exempts_each_column_written_before_it() -> None:
    stages = list(load_country_spec("uk").sources.stages)
    names = [stage.stage for stage in stages]
    before = stages[: names.index(frs_aging.FRS_YEAR_AGING_STAGE)]
    written = [column for stage in before for column in stage.outputs]
    declared = []
    for entity in frs_aging.UK_FRS_AGING_ENTITIES:
        aged, exempt = frs_aging.uk_frs_aging_columns(entity)
        declared += [*aged, *exempt]

    assert len(declared) == len(set(declared))
    assert set(declared) == set(written)
    # The stage runs after the last FRS stage, then Scotland's bills are
    # levelled once, before the clones.
    assert names[names.index(frs_aging.FRS_YEAR_AGING_STAGE) + 1 :][:2] == [
        "scottish_council_tax_level",
        "geographic_expand",
    ]
    assert names[names.index(frs_aging.FRS_YEAR_AGING_STAGE) - 1] == (
        "frs_annual_income_spells"
    )


def test_the_stage_declares_the_aged_columns_as_its_rewrites() -> None:
    stage = _stages()[frs_aging.FRS_YEAR_AGING_STAGE]
    aged = [
        column
        for entity in frs_aging.UK_FRS_AGING_ENTITIES
        for column in frs_aging.uk_frs_aging_columns(entity)[0]
    ]

    frs_aging.assert_frs_year_aging_stage_parameters(stage)
    assert list(stage.rewrites) == aged
    assert list(stage.outputs) == []


def test_every_series_is_pinned_at_each_survey_year_and_moves_unless_frozen() -> None:
    years = sorted({release.survey_year for release in load_uk_frs_releases().values()})
    series = frs_aging.uk_frs_aging_series()

    assert frs_aging.uk_frs_aging_pin_instants() == tuple(f"{y}-01-01" for y in years)
    assert frs_aging.uk_frs_aging_series_faults() == ()
    for name, by_year in series.indices.items():
        assert sorted(by_year) == years, name
        assert all(level > 0 for level in by_year.values()), name


def test_a_flat_step_or_a_moving_frozen_rate_is_a_fault() -> None:
    pins = frs_aging.uk_frs_aging_pins()
    values = {path: dict(by_instant) for path, by_instant in pins["values"].items()}
    earnings = "gov.economic_assumptions.indices.obr.average_earnings"
    values[earnings]["2023-01-01"] = values[earnings]["2022-01-01"]
    winter_fuel = "gov.dwp.winter_fuel_payment.amount.lower"
    values[winter_fuel]["2024-01-01"] = values[winter_fuel]["2024-01-01"] + 50

    faults = frs_aging.uk_frs_aging_series_faults({**pins, "values": values})

    assert any(fault.startswith("average_earnings:") for fault in faults)
    assert any(fault.startswith("winter_fuel_payment_rate:") for fault in faults)


def test_the_keyed_series_map_every_tenure_and_region() -> None:
    household = frs_aging.uk_frs_aging_declaration("household").column_series

    assert set(household["rent"].series_by_key) == set(TENURE_MAP.values())
    assert set(household["water_and_sewerage_charges"].series_by_key) == set(
        REGION_MAP.values()
    )
    for column in ("council_tax_reported", "council_tax_rebate", "council_tax"):
        assert set(household[column].series_by_key) == set(REGION_MAP.values())
    # A person's reported council tax benefit is the household's rebate, so it
    # takes the same series, read off its household's region.
    person = frs_aging.uk_frs_aging_declaration("person").column_series
    assert person["council_tax_benefit_reported"] == household["council_tax_rebate"]
    # Housing benefit pays rent, so it follows its household's rent series.
    assert person["housing_benefit_reported"] == household["rent"]


def test_council_tax_ages_by_each_nations_official_band_d() -> None:
    """María's ruling of 1 December 2026: each nation's published average
    Band D, not CPI (microcosm#1765)."""

    series = frs_aging.uk_frs_aging_series()
    published = {
        "council_tax_band_d_england": (1966, 2065, 2171),
        "council_tax_band_d_wales": (1777, 1879, 2024),
        "council_tax_band_d_scotland": (1347, 1417, 1418),
    }
    for name, levels in published.items():
        assert [series.value(name, year) for year in (2022, 2023, 2024)] == list(
            levels
        ), name
    rule = frs_aging.uk_frs_aging_declaration("household").column_series["council_tax"]
    assert rule.series_by_key["LONDON"] == "council_tax_band_d_england"
    assert rule.series_by_key["WALES"] == "council_tax_band_d_wales"
    assert rule.series_by_key["SCOTLAND"] == "council_tax_band_d_scotland"


def _year_frame():
    sernums = [3, 8]
    household = pd.DataFrame(
        {
            "household_id": np.array(sernums, dtype=np.int64),
            "tenure_type": ["RENT_FROM_COUNCIL", "RENT_PRIVATELY"],
            "region": ["SCOTLAND", "LONDON"],
            "rent": [100.0, 200.0],
            "water_and_sewerage_charges": [300.0, 400.0],
            "council_tax": [1000.0, 1500.0],
        }
    )
    benunit = pd.DataFrame(
        {
            "benunit_id": np.array([s * 100 + 1 for s in sernums], dtype=np.int64),
            "frs_benunit_capital": [1000.0, 0.0],
        }
    )
    person = pd.DataFrame(
        {
            "person_id": np.array([s * 1000 + 1 for s in sernums], dtype=np.int64),
            "person_household_id": np.array(sernums, dtype=np.int64),
            "person_benunit_id": np.array(
                [s * 100 + 1 for s in sernums], dtype=np.int64
            ),
            "age": np.array([40, 70], dtype=np.int64),
            "employment_income": [20000.0, 0.0],
            "state_pension_reported": [0.0, 9000.0],
            "winter_fuel_allowance_reported": [0.0, 200.0],
        }
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period="2024",
        household_weights=np.array([10.0, 20.0]),
    )


def _pooled_frame(pool):
    return concat_frs_years(
        {
            vintage: mint_frs_frame_ids(_year_frame(), pool=pool, vintage=vintage)
            for vintage in pool.vintages
        },
        pool,
    )


def _factor(name: str, year: int) -> float:
    series = frs_aging.uk_frs_aging_series()
    return series.value(name, 2024) / series.value(name, year)


def test_each_older_record_moves_by_its_series_and_the_anchor_stays_bit_identical() -> (
    None
):
    pool = uk_frs_pool(_THREE)
    frame = _pooled_frame(pool)
    transform = frs_aging.UKFRSYearAgingStageTransform(
        stage=_stages()[frs_aging.FRS_YEAR_AGING_STAGE], pool=pool
    )

    aged = transform(frame)

    person = aged.table("person")
    raw = frame.table("person")
    years = np.repeat([2024, 2023, 2022], 2)
    for column, series in (
        ("employment_income", "average_earnings"),
        ("state_pension_reported", "triple_lock"),
        ("winter_fuel_allowance_reported", "winter_fuel_payment_rate"),
    ):
        expected = [
            value * (1.0 if year == 2024 else _factor(series, year))
            for value, year in zip(raw[column], years, strict=True)
        ]
        assert person[column].tolist() == pytest.approx(expected), column
        # The anchor's rows are untouched bit for bit.
        assert (
            person[column].to_numpy()[:2].tobytes()
            == raw[column].to_numpy()[:2].tobytes()
        ), column
    # So is every exempt column.
    assert person["age"].tolist() == raw["age"].tolist()
    assert person["person_id"].tolist() == raw["person_id"].tolist()
    # A frozen rate's factor is 1, so its amounts stay as reported.
    assert _factor("winter_fuel_payment_rate", 2022) == 1.0
    household = aged.table("household")
    assert household["rent"].tolist() == pytest.approx(
        [
            100.0,
            200.0,
            100.0 * _factor("social_rent", 2023),
            200.0 * _factor("private_rent", 2023),
            100.0 * _factor("social_rent", 2022),
            200.0 * _factor("private_rent", 2022),
        ]
    )
    assert household["water_and_sewerage_charges"].tolist() == pytest.approx(
        [
            300.0,
            400.0,
            300.0 * _factor("water_bills_scotland", 2023),
            400.0 * _factor("water_bills_england_and_wales", 2023),
            300.0 * _factor("water_bills_scotland", 2022),
            400.0 * _factor("water_bills_england_and_wales", 2022),
        ]
    )
    assert household["council_tax"].tolist() == pytest.approx(
        [
            1000.0,
            1500.0,
            1000.0 * _factor("council_tax_band_d_scotland", 2023),
            1500.0 * _factor("council_tax_band_d_england", 2023),
            1000.0 * _factor("council_tax_band_d_scotland", 2022),
            1500.0 * _factor("council_tax_band_d_england", 2022),
        ]
    )
    assert np.array_equal(
        aged.weights_for("household").values, frame.weights_for("household").values
    )
    assert len(aged.mass_log) == len(frame.mass_log)
    evidence = transform.checkpoint_metadata()["evidence"]
    assert evidence["aged"] is True
    assert evidence["to_year"] == 2024
    assert evidence["frs_years"] == {"2022_23": 2022, "2023_24": 2023, "2024_25": 2024}
    assert evidence["tables"]["person"]["factors"]["average_earnings"]["2022"] == (
        pytest.approx(_factor("average_earnings", 2022))
    )
    # The receipt names series, years and factors, never a row count.
    assert "rows" not in str(evidence) and "count" not in str(evidence)


def test_both_records_of_a_council_tax_reduction_take_one_factor() -> None:
    """The household's rebate and its person's reported council tax benefit
    both come from CTREBAMT, so they age by one series, the household
    nation's Band D, and stay equal; the person table is returned without
    the region it borrowed (the review of #1838)."""
    pool = uk_frs_pool(_THREE)
    frame = _pooled_frame(pool)
    household = frame.table("household").copy()
    household["council_tax_rebate"] = np.tile([520.0, 0.0], 3)
    person = frame.table("person").copy()
    person["council_tax_benefit_reported"] = np.tile([520.0, 0.0], 3)
    frame = frame.replace_tables(household=household, person=person)

    aged = frs_aging.UKFRSYearAgingStageTransform(
        stage=_stages()[frs_aging.FRS_YEAR_AGING_STAGE], pool=pool
    )(frame)

    rebate = aged.table("household").set_index("household_id")["council_tax_rebate"]
    person = aged.table("person")
    reported = person["council_tax_benefit_reported"].to_numpy()
    assert reported.tolist() == pytest.approx(
        rebate.reindex(person["person_household_id"]).tolist()
    )
    assert reported[4] == pytest.approx(
        520.0 * _factor("council_tax_band_d_scotland", 2022)
    )
    assert "region" not in person.columns


def test_housing_benefit_ages_with_its_households_rent() -> None:
    """Housing benefit pays rent, so an older year's housing benefit takes
    its household's rent factor, by tenure, and the benefit's share of the
    rent is the one the survey year gave (Vahid Ahmadi's review of #1838)."""
    pool = uk_frs_pool(_THREE)
    frame = _pooled_frame(pool)
    person = frame.table("person").copy()
    person["housing_benefit_reported"] = np.tile([50.0, 80.0], 3)
    frame = frame.replace_tables(person=person)

    aged = frs_aging.UKFRSYearAgingStageTransform(
        stage=_stages()[frs_aging.FRS_YEAR_AGING_STAGE], pool=pool
    )(frame)

    raw_rent = frame.table("household").set_index("household_id")["rent"]
    rent = aged.table("household").set_index("household_id")["rent"]
    person = aged.table("person")
    households = person["person_household_id"]
    rent_factor = (rent / raw_rent).reindex(households).to_numpy()
    benefit_factor = person["housing_benefit_reported"].to_numpy() / np.tile(
        [50.0, 80.0], 3
    )
    assert benefit_factor.tolist() == pytest.approx(rent_factor.tolist())
    assert not {"region", "tenure_type"} & set(person.columns)


def test_lending_household_keys_shares_the_columns_of_the_table() -> None:
    frame = with_fragmented_table(_pooled_frame(uk_frs_pool(_THREE)), "person")
    person = frame.table("person")
    before = person.copy(deep=True)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        keyed, _, lent = frs_aging._lend_household_keys(
            "person",
            person,
            frame.table("household"),
            frs_aging.uk_frs_aging_declaration("person"),
        )

    assert lent == ("region", "tenure_type")
    assert set(keyed.columns) == {*person.columns, *lent}
    assert unchanged_columns_in_other_memory(keyed, person) == []
    assert fragmentation_warning_messages(recorded) == []
    pd.testing.assert_frame_equal(person, before, check_exact=True)


def test_one_frs_year_is_returned_unchanged() -> None:
    frame = _year_frame()
    transform = frs_aging.UKFRSYearAgingStageTransform(
        stage=_stages()[frs_aging.FRS_YEAR_AGING_STAGE]
    )

    assert transform(frame) is frame
    evidence = transform.checkpoint_metadata()["evidence"]
    assert evidence["aged"] is False
    assert evidence["frs_years"] == {"2024_25": 2024}


def test_a_pooled_column_neither_aged_nor_exempt_is_refused_by_name() -> None:
    pool = uk_frs_pool(_THREE)
    frame = _pooled_frame(pool)
    person = frame.table("person").copy()
    person["undeclared_amount"] = 1.0
    transform = frs_aging.UKFRSYearAgingStageTransform(
        stage=_stages()[frs_aging.FRS_YEAR_AGING_STAGE], pool=pool
    )

    with pytest.raises(ValueError, match="undeclared_amount"):
        transform(frame.replace_tables(person=person))


def test_the_agers_inputs_are_checked_before_any_stage_runs(monkeypatch) -> None:
    """For a pool, the spine's preparation loads each table's declaration and
    checks the pins hold every pooled year's 1 January, the ager's own
    refusals raised before the FRS stages; one year reads neither
    (microcosm#1765)."""

    frs_aging.check_uk_frs_aging(uk_frs_pool())
    frs_aging.check_uk_frs_aging(uk_frs_pool(("2022_23", "2023_24", "2024_25")))
    monkeypatch.setattr(
        frs_aging, "uk_frs_aging_pin_instants", lambda: ("2023-01-01", "2024-01-01")
    )
    with pytest.raises(ValueError, match=r"pins no level at \['2022-01-01'\]"):
        frs_aging.check_uk_frs_aging(uk_frs_pool(("2022_23", "2024_25")))
    frs_aging.check_uk_frs_aging(uk_frs_pool())


def test_the_pin_tool_writes_the_hmrc_pins_whatever_the_agers_pins_say(
    tmp_path, monkeypatch, capsys
) -> None:
    """A fault in the ager's pins leaves them as they are and is reported on
    its own; the national line's HMRC pins are still written (microcosm#1765)."""
    import importlib.util

    from test_support.paths import paths_for

    path = (
        paths_for("microcosm-build").repository
        / "tools"
        / ("pin_uk_uprating_engine_values.py")
    )
    spec = importlib.util.spec_from_file_location("pin_tool_under_test", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    payload = {
        "engine": {"package": "policyengine-uk", "version": "0.0.0"},
        "instants": ["2024-01-01"],
        "values": {},
    }
    monkeypatch.setattr(tool, "build_pins", lambda: payload)

    def faulty(version):
        raise SystemExit("a stand-in series is flat between two pinned years")

    monkeypatch.setattr(tool, "build_aging_pins", faulty)
    hmrc, aging = tmp_path / "hmrc.json", tmp_path / "aging.json"

    status = tool.main(["--output", str(hmrc), "--aging-output", str(aging)])

    assert status == 1
    assert hmrc.is_file() and not aging.exists()
    assert "a stand-in series is flat" in capsys.readouterr().err
