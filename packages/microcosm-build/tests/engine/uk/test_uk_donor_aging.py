"""The UK's declared donor aging against the installed policyengine-uk."""

from __future__ import annotations

import json

import pytest

from microcosm.build.uk_runtime import donor_aging as uk
from microcosm.build.uk_runtime import spi_income
from microcosm.build.uk_runtime.etb_services import rail_fare_index_denominator_key
from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows
from test_support.paths import paths_for

UK_PACKAGE = (
    paths_for("microcosm-build").repository
    / "packages/microcosm-build/src/microcosm/build/uk"
)
CPI = "gov.economic_assumptions.indices.obr.consumer_price_index"
AVERAGE_EARNINGS = "gov.economic_assumptions.indices.obr.average_earnings"


@pytest.fixture(scope="module")
def engine() -> uk.EngineIndices:
    __import__("policyengine_uk")
    return uk.engine_indices()


def _level(engine: uk.EngineIndices, path: str, year: int) -> float:
    """The index's level for ``year`` as the engine's own growth confirms it:
    where the step to the next year misses one plus the engine's growth for
    that year, the entry is a placeholder and the level is the next year's
    over one plus that growth."""

    entry = engine.read(path, year)
    following = engine.read(path, year + 1)
    growth = engine.read(path.replace(".indices.", ".yoy_growth.", 1), year + 1)
    if abs(following / entry - (1.0 + growth)) <= uk.INDEX_GROWTH_TOLERANCE:
        return entry
    return _level(engine, path, year + 1) / (1.0 + growth)


def _round_8_centre(engine: uk.EngineIndices, path: str) -> float:
    """WAS round 8 (April 2020 to March 2022) at its centre: each fiscal year
    at three quarters of its first calendar year and one of the next."""

    level = {year: _level(engine, path, year) for year in (2020, 2021, 2022)}
    return (
        (0.75 * level[2020] + 0.25 * level[2021])
        + (0.75 * level[2021] + 0.25 * level[2022])
    ) / 2.0


def test_every_declared_plan_resolves_on_the_installed_engine(engine) -> None:
    # Every index a plan reads has a level the engine's growth confirms, and
    # every engine variable a group names is uprated by one index.
    for name in uk.uk_donor_aging_declaration()["plans"]:
        plan = uk.resolve_uk_donor_aging_plan(name, indices=engine)
        for column, factor in uk.plan_column_factors(plan).items():
            assert factor > 0.0, (name, column)


def test_round_8_ages_by_each_groups_engine_index_from_its_centre(engine) -> None:
    for name in ("was_wealth", "was_lisa", "company_cars"):
        plan = uk.resolve_uk_donor_aging_plan(name, indices=engine)
        for group in plan.groups:
            (leg,) = group.legs
            lineage = leg.lineage
            if lineage["basis"] != uk.BASIS_ENGINE_VARIABLE:
                continue
            path = lineage["index"]
            expected = _level(engine, path, 2024) / _round_8_centre(engine, path)
            assert leg.factor == pytest.approx(expected, rel=1e-12), (
                name,
                group.name,
            )
    wealth = uk.resolve_uk_donor_aging_plan("was_wealth", indices=engine)
    paths = {group.name: group.legs[0].lineage["index"] for group in wealth.groups}
    # María's rulings of 17 Dec 2026: property on house prices, financial
    # wealth and debts on GDP per head, capital income on interest income.
    assert paths["house_prices"] == (
        "gov.economic_assumptions.indices.obr.house_prices"
    )
    assert (
        paths["gdp_per_head"] == "gov.economic_assumptions.indices.obr.per_capita.gdp"
    )
    assert paths["investment_income"] == (
        "gov.economic_assumptions.indices.ons.household_interest_income"
    )
    assert paths["earnings"] == AVERAGE_EARNINGS


def test_the_lcfs_and_etb_factors_are_todays_to_the_bit(engine) -> None:
    lcfs = uk.plan_column_factors(
        uk.resolve_uk_donor_aging_plan("lcfs_consumption", indices=engine)
    )
    # The April 2024 to March 2025 diary steps back a quarter to calendar
    # 2024 (microcosm#1164): a factor below one.
    diary = engine.read(CPI, 2024) / (
        0.75 * engine.read(CPI, 2024) + 0.25 * engine.read(CPI, 2025)
    )
    diary_columns = uk.plan_declaration("lcfs_consumption")["groups"][0]["members"]
    # Thirteen diary spend columns and, from microcosm#1278, the liquid and
    # solid heating fuels.
    assert len(diary_columns) == 15
    for column in diary_columns:
        assert lcfs[column] == diary, column
    assert diary < 1.0
    # The diary year is the FRS 2024-25 year: incomes take one, and so do the
    # litre proxies, whose level step sets petrol and diesel anyway.
    for column in ("employment_income", "petrol_spending", "diesel_spending"):
        assert lcfs[column] == 1.0, column

    # The ETB FYE-2024 donor moves a full year's step from calendar 2023.
    services = uk.plan_column_factors(
        uk.resolve_uk_donor_aging_plan("etb_services", indices=engine)
    )
    assert services["dfe_education_spending"] == engine.read(CPI, 2024) / engine.read(
        CPI, 2023
    )
    assert services["rail_subsidy_spending"] == pytest.approx(0.9351, abs=5e-4)
    assert services["bus_subsidy_spending"] == pytest.approx(1.1407, abs=5e-4)
    vat = uk.plan_column_factors(
        uk.resolve_uk_donor_aging_plan("etb_vat", indices=engine)
    )
    earnings = engine.read(AVERAGE_EARNINGS, 2024) / engine.read(AVERAGE_EARNINGS, 2023)
    assert set(vat.values()) == {earnings}


def test_the_spi_factors_read_through_the_shared_reader_are_todays(engine) -> None:
    system = __import__("policyengine_uk").CountryTaxBenefitSystem()
    factors, receipt = spi_income._spi_income_uprating_factors.__wrapped__(
        2024, rebased_columns=frozenset()
    )
    checked = 0
    for column, variable in spi_income.SPI_INCOME_UPRATING_VARIABLES.items():
        if variable is None:
            assert factors[column] == 1.0
            continue
        path = system.variables[variable].uprating
        assert receipt["columns"][column]["index"] == path
        assert factors[column] == engine.read(path, 2024) / engine.read(
            path, spi_income.SPI_DONOR_INCOME_YEAR
        ), column
        assert "levels" not in receipt["columns"][column], column
        checked += 1
    assert checked == 15


def test_rail_fare_index_anchor_and_orr_series_lockstep_with_the_engine(
    engine,
) -> None:
    anchors = json.loads((UK_PACKAGE / "etb_services_anchors.json").read_text("utf-8"))
    key = rail_fare_index_denominator_key()
    assert (
        engine.read(anchors[key]["parameter_path"], anchors[key]["period"])
        == anchors[key]["value"]
    )
    engine_step = engine.read("gov.dft.rail.fare_index", 2025) / engine.read(
        "gov.dft.rail.fare_index", 2024
    )
    orr = {
        row["period"]["value"]: row["value"]
        for row in vendored_rows(
            "orr_rail_facts.json",
            concept="orr.rail.fare_index",
            dimensions={"fare_category": "regulated_standard"},
        )
    }
    assert abs(engine_step / (orr[2025] / orr[2024]) - 1.0) < 0.01
