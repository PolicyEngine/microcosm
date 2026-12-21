"""The UK's declared donor aging on the shared kernel, on invented data."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.donor_aging import DONOR_AGING_ATTR, DonorAgingError
from microcosm.build.donor_aging_declaration import declaration_problems
from microcosm.build.uk_runtime import donor_aging as uk
from microcosm.build.uk_runtime.etb_services import rail_fare_index_denominator_key
from microcosm.build.uk_runtime.lcfs_consumption import (
    UK_LCFS_AGED_DONOR_COLUMNS,
    UK_LCFS_DIARY_PRICE_COLUMNS,
)
from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows
from test_support.microcosm_build.uk_donor_aging import (
    INVENTED_INDEX,
    invented_engine_indices,
    step_engine_indices,
)
from test_support.paths import paths_for

UK_PACKAGE = (
    paths_for("microcosm-build").repository
    / "packages/microcosm-build/src/microcosm/build/uk"
)

#: Each stage that ages a donor, and the plan it names.
AGED_STAGES = {
    "lcfs_consumption": "lcfs_consumption",
    "etb_vat": "etb_vat",
    "etb_services": "etb_services",
    "was_wealth": "was_wealth",
    "was_lisa": "was_lisa",
    "company_cars": "company_cars",
}
#: WAS round 8 at its centre: FY2020-21 and FY2021-22, each placed at three
#: quarters of its first calendar year and one quarter of the next.
ROUND_8 = {"fiscal_years": [2020, 2021]}


def _stages():
    spec = load_country_spec("uk")
    assert spec.sources is not None
    return spec.sources.stage_map()


def _round_8_centre(level) -> float:
    return (
        (0.75 * level(2020) + 0.25 * level(2021))
        + (0.75 * level(2021) + 0.25 * level(2022))
    ) / 2.0


def _growing(year: int) -> float:
    return 1.02 ** (year - 2015)


def test_every_aging_stage_declares_and_pins_its_plan() -> None:
    stages = _stages()
    for name, plan in AGED_STAGES.items():
        stage = stages[name]
        assert uk.declared_plan_name(stage) == plan, name
        # The plan's file is a pinned artifact, so a change to it re-keys the
        # stage as a change to its inline parameters would.
        assert any(
            artifact.get("resource") == uk.UK_DONOR_AGING_RESOURCE
            for artifact in stage.artifacts
        ), name
    # A stage that declares none ages nothing.
    assert uk.declared_plan_name(stages["regional_property_uprating"]) is None
    assert uk.donor_aging_columns_view(stages["regional_property_uprating"]) is None


def test_every_declared_plan_is_well_formed_and_named_by_a_stage() -> None:
    declaration = uk.uk_donor_aging_declaration()
    assert declaration["to_period"] == 2024
    assert set(declaration["plans"]) == set(AGED_STAGES.values())
    for name, plan in declaration["plans"].items():
        assert (
            declaration_problems(plan, unaged_kinds=uk.UK_DONOR_AGING_UNAGED_KINDS)
            == []
        ), name
        for reason in plan.get("unaged", {}).values():
            assert reason["kind"] in uk.UK_DONOR_AGING_UNAGED_KINDS
            assert reason["reason"]


def test_the_donors_are_placed_in_their_own_survey_years() -> None:
    plans = uk.uk_donor_aging_declaration()["plans"]
    for name in ("was_wealth", "was_lisa", "company_cars"):
        assert plans[name]["from"] == ROUND_8, name
    # The LCFS diary is the FRS 2024-25 year; the ETB donor FYE 2024's
    # calendar 2023 (microcosm#1164).
    assert plans["lcfs_consumption"]["from"] == {"fiscal_years": [2024]}
    assert plans["etb_vat"]["from"] == {"calendar_year": 2023}
    assert plans["etb_services"]["from"] == {"calendar_year": 2023}


def test_round_8_ages_from_its_centre_by_each_columns_engine_index() -> None:
    plan = uk.resolve_uk_donor_aging_plan(
        "was_wealth", indices=invented_engine_indices()
    )
    expected = _growing(2024) / _round_8_centre(_growing)
    factors = uk.plan_column_factors(plan)
    for column in (
        "main_residence_value",
        "buy_to_let_property_value",
        "savings",
        "net_financial_wealth",
        "mortgage_debt",
        "employment_income",
    ):
        assert factors[column] == pytest.approx(expected), column
    # The follow column takes the larger of its parts' factors.
    assert factors["property_wealth"] == pytest.approx(expected)
    # Capital income is held: the recipient's parts are deflated instead.
    assert "capital_income" not in factors
    lineage = next(g for g in plan.groups if g.name == "house_prices").legs[0].lineage
    assert lineage["basis"] == uk.BASIS_ENGINE_VARIABLE
    assert lineage["index"] == INVENTED_INDEX
    assert lineage["from"]["fiscal_years"] == [2020, 2021]
    assert lineage["from"]["fiscal_year_bridge"] == {
        "start_year_weight": 0.75,
        "next_year_weight": 0.25,
    }
    assert lineage["from"]["level"] == pytest.approx(_round_8_centre(_growing))
    assert lineage["to"]["level"] == pytest.approx(_growing(2024))


def test_each_group_takes_the_index_the_engine_uprates_its_variables_by() -> None:
    house, wealth = "gov.test.indices.house", "gov.test.indices.wealth"
    paths = {"main_residence_value": house, "other_residential_property_value": house}

    def variable_index(name: str) -> str:
        return paths.get(name, wealth)

    def level(year: int) -> float:
        return _growing(year)

    indices = invented_engine_indices(level=level, variable_index=variable_index)
    plan = uk.resolve_uk_donor_aging_plan("was_wealth", indices=indices)
    groups = {group.name: group.legs[0].lineage for group in plan.groups}
    assert groups["house_prices"]["index"] == house
    assert groups["gdp_per_head"]["index"] == wealth
    # Two variables of one group on two indices stop the build.
    paths["other_residential_property_value"] = wealth
    with pytest.raises(DonorAgingError, match="must name one index"):
        uk.resolve_uk_donor_aging_plan("was_wealth", indices=indices)


def test_a_placeholder_entry_is_cast_back_from_the_engines_growth() -> None:
    # The series starts in 2021: the engine holds 1.0 before it, and its own
    # growth into 2021 is 5 percent.
    real = {2021: 1.0, 2022: 1.08, 2023: 1.12, 2024: 1.15, 2025: 1.18}
    growth = {2021: 0.05, **{y: real[y] / real[y - 1] - 1.0 for y in range(2022, 2026)}}

    def read(path: str, year: int) -> float:
        if ".yoy_growth." in path:
            return growth.get(year, growth[2021])
        return real.get(year, 1.0)

    indices = uk.EngineIndices(read=read, variable_index=lambda _name: INVENTED_INDEX)
    level, detail = indices.level(INVENTED_INDEX, 2020)
    assert level == pytest.approx(1.0 / 1.05)
    assert detail["placeholder_entry"] == 1.0
    assert detail["cast_back_from"] == 2021
    # A confirmed year is read as it stands.
    assert indices.level(INVENTED_INDEX, 2022) == (1.08, {"level": 1.08})


def test_an_index_no_growth_confirms_stops_the_build() -> None:
    def read(path: str, year: int) -> float:
        return 0.5 if ".yoy_growth." in path else 1.0

    indices = uk.EngineIndices(read=read, variable_index=lambda _name: INVENTED_INDEX)
    with pytest.raises(DonorAgingError, match="cannot be read"):
        indices.level(INVENTED_INDEX, 2020)


def test_the_diary_year_steps_back_a_quarter_and_its_incomes_stay() -> None:
    # microcosm#1164: the April 2024 to March 2025 diary sits a quarter past
    # calendar 2024; the income predictors are the FRS 2024-25 year's.
    plan = uk.resolve_uk_donor_aging_plan(
        "lcfs_consumption", indices=invented_engine_indices()
    )
    factors = uk.plan_column_factors(plan)
    diary = _growing(2024) / (0.75 * _growing(2024) + 0.25 * _growing(2025))
    assert diary < 1.0
    for column in UK_LCFS_DIARY_PRICE_COLUMNS:
        assert factors[column] == pytest.approx(diary), column
    assert factors["employment_income"] == 1.0
    assert factors["self_employment_income"] == 1.0
    # Road fuel from calendar 2024 to calendar 2024 is the identity.
    assert factors["petrol_spending"] == 1.0
    assert factors["diesel_spending"] == 1.0
    assert set(uk.plan_declaration("lcfs_consumption")["unaged"]) == {
        "electricity_consumption",
        "gas_consumption",
        "domestic_energy_consumption",
    }
    declared = {
        *(member for group in plan.groups for member in group.members),
        *plan.unaged,
    }
    assert declared == set(UK_LCFS_AGED_DONOR_COLUMNS)


def test_the_lcfs_view_carries_each_columns_declared_leg() -> None:
    view = uk.donor_aging_columns_view(_stages()["lcfs_consumption"])
    assert view["to_period"] == 2024
    petrol = view["columns"]["petrol_spending"]
    assert petrol["basis"] == uk.BASIS_VENDORED_LITRE_PROXY
    assert petrol["resource"] == "road_fuel_anchors.json"
    assert view["columns"]["health_consumption"]["basis"] == uk.BASIS_ENGINE_PARAMETER


def _litre_proxy_plan(fuel: str) -> dict:
    declaration = copy.deepcopy(uk.uk_donor_aging_declaration())
    plan = declaration["plans"]["lcfs_consumption"]
    group = next(g for g in plan["groups"] if g["name"] == fuel)
    group["legs"][0]["from"] = {"calendar_year": 2023}
    return declaration


def test_litre_proxy_reads_the_vendored_desnz_hmrc_ons_rows() -> None:
    def level(year: int) -> float:
        return {2023: 1.6, 2024: 1.4}.get(year, 1.0)

    plan = uk.resolve_uk_donor_aging_plan(
        "lcfs_consumption",
        indices=invented_engine_indices(level=level),
        declaration=_litre_proxy_plan("petrol"),
    )
    leg = next(g for g in plan.groups if g.name == "petrol").legs[0]
    price = {
        row["period"]["value"]: row["value"]
        for row in vendored_rows(
            "road_fuel_anchors.json",
            concept="desnz.road_fuel.annual_ulsp_pump_price",
            period_type="calendar_year",
        )
    }
    litres = {
        row["period_coverage"]["start_date"]: row["value"]
        for row in vendored_rows(
            "road_fuel_anchors.json",
            concept="hmrc.hydrocarbon_oils.total_petrol_quantity",
            period_type="fiscal_year",
        )
    }
    population = {
        row["period"]["value"]: row["value"]
        for row in vendored_rows(
            "road_fuel_anchors.json",
            concept="ons.mid_year_population_estimate",
            period_type="calendar_year",
        )
    }
    expected = (
        (price[2024] / price[2023])
        * (litres["2024-04-01"] / litres["2023-04-01"])
        / (population[2024] / population[2023])
    )
    assert leg.factor == pytest.approx(expected)
    assert leg.lineage["formula"] == "price_ratio * litres_ratio / population_ratio"
    # The engine's litre proxy is recorded beside the outturn, not applied.
    audit = leg.lineage["engine_audit"]
    assert audit["engine_ratio"] == pytest.approx(1.4 / 1.6)
    assert audit["applied"] == "outturn"


def test_vendored_ratio_selects_by_fiscal_start_and_geography() -> None:
    plan = uk.resolve_uk_donor_aging_plan(
        "etb_services", indices=invented_engine_indices()
    )
    legs = {group.name: group.legs[0] for group in plan.groups}
    rail = {
        row["period_coverage"]["start_date"]: row["value"]
        for row in vendored_rows(
            "orr_rail_facts.json", concept="orr.rail.total_government_support"
        )
    }
    assert legs["rail_support"].factor == pytest.approx(
        rail["2024-04-01"] / rail["2023-04-01"]
    )
    bus = {
        row["period_coverage"]["start_date"]: row["value"]
        for row in vendored_rows(
            "dft_bus_value_anchors.json",
            concept="dft.local_bus_total_estimated_net_support",
            geography_id="E92000001",
        )
    }
    assert legs["bus_support"].factor == pytest.approx(
        bus["2024-04-01"] / bus["2023-04-01"]
    )
    # Without the geography the England row is not unique across areas.
    declaration = copy.deepcopy(uk.uk_donor_aging_declaration())
    group = next(
        g
        for g in declaration["plans"]["etb_services"]["groups"]
        if g["name"] == "bus_support"
    )
    del group["legs"][0]["geography_id"]
    with pytest.raises(ValueError, match="expected exactly one row"):
        uk.resolve_uk_donor_aging_plan(
            "etb_services",
            indices=invented_engine_indices(),
            declaration=declaration,
        )


def test_a_plan_group_leg_takes_the_other_plans_factor() -> None:
    indices = invented_engine_indices()
    wealth = uk.plan_column_factors(
        uk.resolve_uk_donor_aging_plan("was_wealth", indices=indices)
    )
    lisa_plan = uk.resolve_uk_donor_aging_plan("was_lisa", indices=indices)
    lisa = uk.plan_column_factors(lisa_plan)
    # The recipient's copies of these are was_wealth's aged draws.
    for column in ("gross_financial_wealth", "savings", "cash_isa"):
        assert lisa[column] == wealth[column], column
    assert lisa["employment_income"] == wealth["employment_income"]
    lineage = (
        next(g for g in lisa_plan.groups if g.name == "household_financial_wealth")
        .legs[0]
        .lineage
    )
    assert lineage["basis"] == uk.BASIS_PLAN_GROUP
    assert (lineage["plan"], lineage["group"]) == ("was_wealth", "gdp_per_head")


def test_a_cycle_of_plan_group_legs_is_refused() -> None:
    declaration = copy.deepcopy(uk.uk_donor_aging_declaration())
    gdp = next(
        g
        for g in declaration["plans"]["was_wealth"]["groups"]
        if g["name"] == "gdp_per_head"
    )
    gdp["legs"] = [
        {
            "leg": "signed",
            "basis": "plan_group",
            "plan": "was_lisa",
            "group": "household_financial_wealth",
        }
    ]
    with pytest.raises(DonorAgingError, match="cycle"):
        uk.resolve_uk_donor_aging_plan(
            "was_lisa", indices=invented_engine_indices(), declaration=declaration
        )


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda leg: leg.update(basis="made_up"), "unknown basis"),
        (lambda leg: leg.pop("numerator_period"), "numerator_period"),
    ],
)
def test_a_broken_leg_is_refused(mutate, match) -> None:
    declaration = copy.deepcopy(uk.uk_donor_aging_declaration())
    group = next(
        g
        for g in declaration["plans"]["etb_services"]["groups"]
        if g["name"] == "rail_support"
    )
    mutate(group["legs"][0])
    with pytest.raises((DonorAgingError, KeyError, ValueError), match=match):
        uk.resolve_uk_donor_aging_plan(
            "etb_services", indices=invented_engine_indices(), declaration=declaration
        )


def test_an_undeclared_plan_or_alternate_is_refused() -> None:
    with pytest.raises(DonorAgingError, match="declares no plan"):
        uk.plan_declaration("nowhere")
    with pytest.raises(DonorAgingError, match="no group"):
        uk.resolve_uk_donor_aging_plan(
            "was_wealth", indices=invented_engine_indices(), alternates=("nowhere",)
        )
    with pytest.raises(DonorAgingError, match="no alternate leg"):
        uk.resolve_uk_donor_aging_plan(
            "was_wealth",
            indices=invented_engine_indices(),
            alternates=("gdp_per_head",),
        )


def _was_like_donor() -> pd.DataFrame:
    """An invented household donor carrying every was_wealth column."""

    plan = uk.plan_declaration("was_wealth")
    columns = [
        *(member for group in plan["groups"] for member in group["members"]),
        *(rule["column"] for rule in plan["follows"]),
        *plan["unaged"],
    ]
    rows = 4
    donor = pd.DataFrame({column: np.arange(rows, dtype=float) for column in columns})
    donor["main_residence_value"] = [0.0, 200_000.0, 150_000.0, 0.0]
    donor["other_residential_property_value"] = [0.0, 0.0, 50_000.0, 80_000.0]
    donor["buy_to_let_property_value"] = [0.0, 0.0, 30_000.0, 60_000.0]
    donor["owned_land"] = [0.0, 10_000.0, 0.0, 5_000.0]
    donor["non_residential_property_value"] = [0.0, 0.0, 20_000.0, 0.0]
    donor["other_property_value"] = [1_000.0, 0.0, 4_000.0, 0.0]
    donor["property_wealth"] = (
        donor[
            [
                "main_residence_value",
                "other_residential_property_value",
                "owned_land",
                "non_residential_property_value",
                "other_property_value",
            ]
        ]
        .sum(axis=1)
        .astype(float)
    )
    donor["region"] = ["NORTH_EAST", "LONDON", "WALES", "SCOTLAND"]
    donor["weight"] = [100.0, 200.0, 150.0, 50.0]
    return donor


def test_the_was_donor_ages_and_its_property_total_follows_its_parts(
    monkeypatch,
) -> None:
    from microcosm.build.uk_runtime.was_wealth import age_was_wealth_donor

    indices = step_engine_indices(1.25)
    monkeypatch.setattr(uk, "engine_indices", lambda: indices)
    donor = _was_like_donor()
    aged, receipt = age_was_wealth_donor(donor, _stages()["was_wealth"])
    # Every money column moves by exactly 1.25; counts and labels stay, and
    # so does capital income, whose recipient parts are deflated instead.
    for column in ("main_residence_value", "savings", "employment_income"):
        np.testing.assert_allclose(aged[column], donor[column] * 1.25)
    pd.testing.assert_series_equal(aged["capital_income"], donor["capital_income"])
    np.testing.assert_allclose(aged["property_wealth"], donor["property_wealth"] * 1.25)
    parts = aged[
        [
            "main_residence_value",
            "other_residential_property_value",
            "owned_land",
            "non_residential_property_value",
            "other_property_value",
        ]
    ].sum(axis=1)
    np.testing.assert_allclose(aged["property_wealth"], parts)
    assert aged["region"].tolist() == donor["region"].tolist()
    pd.testing.assert_series_equal(aged["num_adults"], donor["num_adults"])
    pd.testing.assert_series_equal(aged["weight"], donor["weight"])
    # The helpers are gone, the frame is marked aged, and the receipt has
    # each leg's lineage.
    assert not [column for column in aged.columns if column.startswith("__")]
    assert aged.attrs[DONOR_AGING_ATTR] == "uk:was_wealth"
    assert receipt["plan"] == "uk:was_wealth"
    assert receipt["lineage"]["house_prices"]["signed"]["factor"] == pytest.approx(1.25)
    # Four households: the receipt bands its record counts.
    assert receipt["records"] == 4


def test_a_donor_column_the_plan_does_not_declare_stops_the_aging() -> None:
    donor = _was_like_donor()
    donor["undeclared_amount"] = 1.0
    with pytest.raises(DonorAgingError):
        uk.age_uk_donor(
            donor,
            plan=uk.resolve_uk_donor_aging_plan(
                "was_wealth", indices=step_engine_indices(1.1)
            ),
            weights=donor["weight"].to_numpy(),
            columns=[column for column in donor.columns if column != "weight"],
        )


def test_factor_ranges_bound_a_follow_column_on_both_sides() -> None:
    def house(year: int) -> float:
        return 1.0 if year <= 2022 else 1.1

    def wealth(year: int) -> float:
        return 1.0 if year <= 2022 else 1.3

    def read(path: str, year: int) -> float:
        level = house if "house" in path else wealth
        if ".yoy_growth." in path:
            return level(year) / level(year - 1) - 1.0
        return level(year)

    def variable_index(name: str) -> str:
        if name in ("main_residence_value", "other_residential_property_value"):
            return "gov.test.indices.house"
        return "gov.test.indices.wealth"

    plan = uk.resolve_uk_donor_aging_plan(
        "was_wealth",
        indices=uk.EngineIndices(read=read, variable_index=variable_index),
    )
    ranges = uk.plan_column_factor_ranges(plan)
    assert ranges["main_residence_value"] == pytest.approx((1.1, 1.1))
    assert ranges["owned_land"] == pytest.approx((1.3, 1.3))
    # The property total's parts take both indices.
    assert ranges["property_wealth"] == pytest.approx((1.1, 1.3))
    assert uk.plan_column_factors(plan)["property_wealth"] == pytest.approx(1.3)
    assert "num_adults" not in ranges


def test_rail_denominator_is_the_2024_fare_index_anchor() -> None:
    import json

    assert rail_fare_index_denominator_key() == "rail_fare_index_2024"
    anchors = json.loads((UK_PACKAGE / "etb_services_anchors.json").read_text("utf-8"))
    assert anchors["rail_fare_index_2024"]["period"] == 2024
    assert anchors["rail_fare_index_2024"]["parameter_path"] == (
        "gov.dft.rail.fare_index"
    )
    assert (
        anchors["rail_fare_index_2024"]["value"]
        > anchors["rail_fare_index_2023"]["value"]
    )


INTEREST = "gov.economic_assumptions.indices.ons.household_interest_income"
GDP_PER_HEAD = "gov.invented.indices.gdp_per_head"


def _two_index_engine() -> uk.EngineIndices:
    """Interest at 1.0 to 2022 and 4.0 from 2023, so round 8 ages by exactly
    4; every engine variable on an invented GDP per head growing 2% a year."""

    levels = {
        INTEREST: lambda year: 1.0 if year <= 2022 else 4.0,
        GDP_PER_HEAD: _growing,
    }

    def read(path: str, year: int) -> float:
        if ".yoy_growth." in path:
            level = levels[path.replace(".yoy_growth.", ".indices.", 1)]
            return level(year) / level(year - 1) - 1.0
        return levels[path](year)

    return uk.EngineIndices(read=read, variable_index=lambda _name: GDP_PER_HEAD)


def test_the_was_capital_income_is_held_and_deflated_part_by_part() -> None:
    from microcosm.build.uk_runtime.was_wealth import UK_WAS_CAPITAL_INCOME_PARTS

    plan = uk.uk_donor_aging_declaration()["plans"]["was_wealth"]
    assert plan["unaged"]["capital_income"]["kind"] == "held"
    deflation = uk.resolve_recipient_deflation(
        "was_wealth", indices=_two_index_engine()
    )
    assert (deflation.column, deflation.total) == ("capital_income", "capital_income")
    assert sorted(deflation.variables) == sorted(UK_WAS_CAPITAL_INCOME_PARTS)
    parts = {part.name: part for part in deflation.parts}
    assert parts["interest"].factor == pytest.approx(4.0)
    assert parts["interest"].lineage["from"]["fiscal_years"] == [2020, 2021]
    # Dividends and other investment income take the factor the donor's
    # financial wealth ages by.
    gdp = _growing(2024) / _round_8_centre(_growing)
    assert parts["dividends_and_other"].factor == pytest.approx(gdp)
    wealth = uk.plan_column_factors(
        uk.resolve_uk_donor_aging_plan("was_wealth", indices=_two_index_engine())
    )
    assert parts["dividends_and_other"].factor == pytest.approx(wealth["savings"])
    # Each part comes back on its own factor: a household living on interest
    # and one living on dividends each keep their own mix.
    deflated = deflation.deflate(
        {
            "savings_interest_income": np.array([400.0, 0.0]),
            "tax_free_savings_income": np.array([40.0, 0.0]),
            "dividend_income": np.array([0.0, 100.0 * gdp]),
            "individual_savings_account_dividend_income": np.array([0.0, 0.0]),
            "other_investment_income": np.array([0.0, 10.0 * gdp]),
        }
    )
    assert deflated == pytest.approx([110.0, 110.0])
    assert set(deflation.evidence()["parts"]) == {"interest", "dividends_and_other"}


def _with_was_deflation(mutate) -> dict:
    declaration = copy.deepcopy(uk.uk_donor_aging_declaration())
    mutate(declaration["plans"]["was_wealth"])
    return declaration


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (
            lambda plan: plan["unaged"].pop("capital_income"),
            "the donor must hold it",
        ),
        (
            lambda plan: plan["recipient_deflation"]["parts"][0].update(
                basis=uk.BASIS_VENDORED_RATIO
            ),
            "must take an engine index",
        ),
        (
            lambda plan: plan["recipient_deflation"]["parts"][1]["variables"].append(
                "savings_interest_income"
            ),
            "repeats variables",
        ),
        (
            lambda plan: plan["recipient_deflation"]["parts"][1].update(
                name="interest"
            ),
            "its own name",
        ),
        (
            lambda plan: plan["recipient_deflation"].pop("total"),
            "needs the engine total",
        ),
    ],
)
def test_a_broken_recipient_deflation_is_refused(mutate, match) -> None:
    with pytest.raises(DonorAgingError, match=match):
        uk.resolve_recipient_deflation(
            "was_wealth",
            indices=_two_index_engine(),
            declaration=_with_was_deflation(mutate),
        )


def test_a_plan_without_a_recipient_deflation_is_refused_by_name() -> None:
    with pytest.raises(DonorAgingError, match="declares no recipient_deflation"):
        uk.resolve_recipient_deflation(
            "lcfs_consumption", indices=invented_engine_indices()
        )
