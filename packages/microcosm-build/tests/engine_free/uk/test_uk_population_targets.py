"""Guarantees for the merged UK population calibration contract resource.

``uk/uk_population_targets.json`` is the consumer-side selection contract over
Chronicle facts (chronicle#166 ruling: contracts live in Microcosm; Chronicle
is facts-only). It carries the national and local-geography target rows in one
value-free resource, with separate scoped provenance blocks for the retired
national registry and local profile surfaces.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import resources as importlib_resources

from microcosm.build.uk_runtime.fiscal_targets import UK_CGT_TARGET_SPECS
from microcosm.build.uk_runtime.local_targets import (
    load_uk_local_geography_contract,
    metric_names,
    metric_names_from_target_profile,
)
from microcosm.build.uk_runtime.uprating_holds import (
    load_uk_uprating_holds,
)

FORBIDDEN_VALUE_KEYS = {"aggregation", "operation", "registry", "target_value", "value"}
FORBIDDEN_RUNTIME_KEYS = {
    "callable",
    "command",
    "execute",
    "executable",
    "function",
    "import",
    "imports",
    "module",
    "python_code",
    "runtime_code",
    "script",
    "solver",
}
BINDING_KINDS = {
    "input_substitution_counterfactual",
    "parameter_gated_threshold",
    "baseline_flag_crosstab",
}
PROJECTION_FAMILIES = {
    "obr",
    "slc_borrowers",
    "scotgov_social_security",
    "hmrc_itl",
    "hmrc_itl_marginal_rate",
    "hmrc_itl_age",
    "hmrc_itl_savings_rate",
    "dwp_benefit_expenditure",
}
# Rows outside PROJECTION_FAMILIES that read a source projection. DWP's Table 28
# gives 2025-26 as its projection, and the young LCWRA row's calendar-2025
# window takes nine twelfths of it (PolicyEngine/microcosm#1663).
PROJECTION_TARGET_IDS = {"dwp.uc.people_aged_16_to_24_lcwra_element"}
NATIONAL_SELECTOR_KEYS = {
    "aggregate_fact_key",
    "source_name",
    "source_table",
    "source_concept",
    "source_measure_id",
    "groupby_dimension",
    "dimensions",
    "dimension_values",
    "entity_name",
    "period_type",
    "period_value",
    "layout_groupby_value_id",
    "source_measure_id_by_opening_year",
    # microcosm#1430: the 19 OBR rows windowed into calendar 2025 read
    # FY2024-25 from the March 2026 EFO and FY2025-26 from October's.
    "source_table_by_opening_year",
    # microcosm#1301: the high-value homes region rows select the derived
    # stock's record set, as its local cells do.
    "record_set_spec_id",
    # microcosm#1095 R8: a selector may declare its fact's geography, which
    # wins over the inferred pin; the devolved SLC repayment rows do.
    "geography_id",
}
LOCAL_SELECTOR_KEYS = {
    "source_name",
    "source_measure_id",
    "record_set_spec_id",
    # microcosm#1123: the UC area rows select DWP's monthly series by concept,
    # child count and the twelve calendar-2025 months.
    "source_concept",
    "dimensions",
    "dimension_values",
    "period_type",
    "period_value",
}
POLICYENGINE_BINDING_KEYS = {
    "affected_flag_variable",
    "allocation",
    "band",
    "band_filter_dimension",
    "band_period_factor",
    "band_semantics",
    "band_upper_bound",
    "band_upper_bound_inclusive",
    "count_of",
    "filters",
    "folded_into",
    "from_entity",
    "gate_comparison",
    "gate_parameter",
    "gated_variable",
    "groupby_variable",
    "household_conditions",
    "kind",
    "value_reduction",
    "map_to",
    "metric_name",
    "measurement_period",
    "require_matching_fact_period",
    "notes",
    "output_delta",
    "output_variable",
    "reduce",
    "source_lines",
    "threshold_price_base_year",
    "value_expression",
    "value_variable",
    "zeroed_input",
}
LOCAL_POLICYENGINE_BINDING_KEYS = {
    "filters",
    "from_entity",
    "map_to",
    "metric_name",
    "value_expression",
    "value_variable",
}
ASSERTION_POLICIES = {"allow_source_projection"}
BINDING_REDUCERS = {"any"}
PREDICATE_REDUCERS = {"any", "any_child_under", "count", "sum"}
PREDICATE_ENTITIES = {"person", "benunit", "household"}
LOCAL_UC_RENAMES = {
    "dwp.universal_credit.households": "dwp.uc.households_by_area",
    "dwp.universal_credit.households.0_children": (
        "dwp.uc.households_by_area_children_0"
    ),
    "dwp.universal_credit.households.1_child": ("dwp.uc.households_by_area_children_1"),
    "dwp.universal_credit.households.2_children": (
        "dwp.uc.households_by_area_children_2"
    ),
    "dwp.universal_credit.households.3plus_children": (
        "dwp.uc.households_by_area_children_3plus"
    ),
}


def _load() -> dict:
    payload = (
        importlib_resources.files("microcosm.build.uk")
        .joinpath("uk_population_targets.json")
        .read_text()
    )
    return json.loads(payload)


def _is_filter_predicate(node: Mapping) -> bool:
    return (
        "value" in node
        and "operator" in node
        and ("concept" in node or "variable" in node)
    )


def _carried_forbidden_keys(node, *, in_defaults: bool = False) -> set[str]:
    carried: set[str] = set()
    if isinstance(node, Mapping):
        forbidden = set(FORBIDDEN_VALUE_KEYS | FORBIDDEN_RUNTIME_KEYS)
        if _is_filter_predicate(node):
            forbidden.discard("value")
        if in_defaults:
            forbidden.discard("operation")
        carried.update(forbidden.intersection(node))
        for child in node.values():
            carried.update(_carried_forbidden_keys(child))
    elif isinstance(node, (list, tuple)):
        for child in node:
            carried.update(_carried_forbidden_keys(child))
    return carried


def test_uk_population_targets_is_registered_in_the_country_package() -> None:
    package = json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath("country_package.json")
        .read_text()
    )

    paths = [
        row["path"] if isinstance(row, dict) else row for row in package["resources"]
    ]
    assert "uk_population_targets.json" in paths
    assert "uk_national_targets.json" not in paths
    assert "uk_local_geography_targets.json" not in paths


def test_uk_population_targets_shape_order_and_registry_accounting() -> None:
    resource = _load()

    assert resource["schema_version"] == 2
    assert resource["country"] == "uk"
    assert resource["allowed_value_operations"] == [
        "identity",
        "sum",
        "difference",
        "calendar_year_average",
        "monthly_window_average",
        "monthly_window_sum_average",
        "monthly_window_count_x_mean",
        "quarterly_window_average",
        "linear_combination",
        "scaled_by_ratio",
        "calendar_year_window",
        "calendar_year_window_scaled_by_ratio",
        "rolled_forward_by_ratio",
    ]
    assert resource["resolution_defaults"] == {
        "base_period_policy": "latest_not_after_build_base_period",
        "operation": "sum",
        "assertion_policy": "observed_only",
    }
    # 26 State Pension targets since microcosm#1069 c3; the OBR State Pension
    # line became a diagnostic in c4; 14 Pension Credit caseload targets in c7;
    # four SPI pension contribution band targets in c8; c9 adds the DWP employer
    # and employee contribution totals and the salary-sacrifice amount and drops
    # the salary-sacrifice users total; c10 adds two Attendance Allowance and
    # three pension-age Housing Benefit caseload targets; the four Table 3.8
    # contribution targets and the DWP employee total leave the fit again (their
    # relief-mechanism and gross definitions do not match the engine's columns;
    # microcosm#1069 c9 arm); microcosm#1095 adds DWP's Great Britain
    # pension-age Housing Benefit spending, and OBR's NICs total and the
    # all-rates salary-sacrifice relief become diagnostics beside the bound
    # rows they repeat, as do the two PIP daily-living caseload rows;
    # microcosm#1113 adds ONS 07.2.2 household road fuel; microcosm#1123 adds
    # the four nation household controls (LFS English regions, NRS, Welsh
    # Government, NI); microcosm#1095 splits the two national 15_19 sex
    # bands into ages 15, 16-17 and 18-19 (uk-data#563), six rows for two;
    # microcosm#1240 adds the three Microcosm-derived high-value homes local
    # targets; microcosm#1207 adds the three DESNZ local-authority energy
    # targets and DfT BUS01a journeys for London and the eight other English
    # regions; microcosm#1095 keeps DWP's five-or-more-children count as a
    # diagnostic beside the two-child-limit rows; microcosm#1301 adds the three
    # high-value homes region rows, bound on the local line only, and
    # microcosm#1262 binds Scotland's PIPR rents at BRMA grain; microcosm#1278
    # adds the ONS single years 0, 1 and 2 for all persons inside the 0_4 sex
    # bands, and the childcare costing fixes (item 6) the UK's single years 3
    # to 6 and England's 0 to 6, and the DfE single-age rows five more
    # funded-childcare counts (working parent 9 to 11 months and ages 1-3,
    # nursery age 3; the age-4 cells are signed out, as the bound rows fix
    # them). The next policyengine-uk bump retires the OBR welfare-cap split
    # and the England postgraduate repayments to registry_parity.excluded
    # (microcosm#1095), adds England's single adult discount cells by
    # billing authority and HMRC's Child Benefit families in payment by
    # number of children, five national rows (microcosm#1095); microcosm#1359
    # adds five OBR excise receipts rows, measured at FY2024-25 and held out
    # of the objective; microcosm#1069 adds HMRC's Income Tax payers of State
    # Pension age and aged 65 and over by region and nation; microcosm#1418
    # adds HMRC's Income Tax on savings at the basic, higher and additional
    # rates, three national rows, SPI pension income and the taxpayers with
    # it by constituency and local authority, SPI Table 3.7's other income by
    # total-income band, and SPI Table 3.10's self-employment counts and
    # amounts by self-employment band and the counts with employment income
    # among them, and DWP's income-based Jobseeker's Allowance spending;
    # microcosm#1095 R4 splits SLC's devolved repayments into one row per
    # nation, three rows for one; microcosm#1418 binds HMRC's 2024-25 company
    # cars, five national rows: Table 1's recipients and taxable value and
    # Table 2C's recipients by fuel; microcosm#1426 adds HMRC's Table 16 count
    # of taxpayers liable to the High Income Child Benefit Charge and its
    # revenue, two national rows held as measured diagnostics; microcosm#1490
    # adds the APS's people in employment by SOC 2020 major group, nine rows
    # over the region tier, and by sub-major group and sex, 50 UK rows (not
    # community and civil enforcement, the thinnest group); Y5 of the November
    # event-data plan (microcosm#1095) binds the single years 16 to 24 by sex
    # in place of the 16-17, 18-19 and 20-24 sex bands, eighteen rows for six;
    # and the November event data adds PRIS 2026's Scottish landlords' receipts
    # and expenses, two national rows held as measured diagnostics, and PR2
    # HMRC's Scottish NSND income tax outturn and taxpayers for 2024-25, two
    # more (S4). PR3 adds B1's two PAYE RTI payrolled employee rows (0 to 17
    # and 18 to 24), held as measured diagnostics, and B2's five broad England
    # PIP age bands, bound (María's call of 2026-11-11). PolicyEngine/microcosm#1663
    # adds RTI's pay of employees aged 18 to 24 and England's PIP cases aged 16
    # to 24 at each component's enhanced rate, three rows held out as checks
    # (María's go of 2026-11-18), and DWP's young people with the UC health
    # element in England and Wales, bound (part 3 of #1663). microcosm#1399
    # adds CenTax's five parent cells on the national line (its non-employee
    # cell is a diagnostic, María's ruling of 2026-11-24). microcosm#1868 binds
    # Scottish taxpayers' property income, count and amount, two rows of their
    # own family from the Scottish Government's published 2023-24 shares, and
    # microcosm#1999 splits both over eight income bands, sixteen rows in the
    # same family.
    assert len(resource["targets"]) == 680

    providers = resource["hierarchy"]["providers"]
    categories = resource["hierarchy"]["categories"]
    assert providers and categories
    assert all(provider["label"].strip() for provider in providers.values())
    assert all(category["label"].strip() for category in categories.values())
    assert all(category["provider_id"] in providers for category in categories.values())
    assert all(target["label"].strip() for target in resource["targets"])
    assert all(target["category_id"] in categories for target in resource["targets"])

    target_ids = [target["target_id"] for target in resource["targets"]]
    registry_scope = resource["registry_parity"]["scope_target_ids"]
    profile_scope = resource["profile_parity"]["scope_target_ids"]
    assert len(registry_scope) == 618
    assert len(profile_scope) == 62
    assert target_ids[: len(registry_scope)] == registry_scope
    assert target_ids[len(registry_scope) :] == profile_scope

    parity = resource["registry_parity"]
    assert parity["pinned_ref"] == "12a1e028afeef08d8b2d74ee03fd9de3a78b2dd3"
    assert parity["pinned_version"] == "1.56.16"
    assert parity["mapped_rows"] + parity["excluded_rows"] == parity["registry_rows"]
    assert len(parity["mapped"]) == parity["mapped_rows"]
    assert len(parity["excluded"]) == parity["excluded_rows"]
    mapped_target_ids = set(parity["mapped"].values())
    unmapped_declarations = parity["unmapped_declarations"]
    assert set(mapped_target_ids).isdisjoint(unmapped_declarations)
    assert mapped_target_ids | set(unmapped_declarations) == set(registry_scope)
    assert all(reason for reason in unmapped_declarations.values())
    # microcosm#1095: obr/ni, the two PIP daily-living caseload rows and the
    # five-or-more-children UC count leave the mapped rows for diagnostics,
    # and the two incumbent 15_19 sex bands leave them for the rows that
    # partition them; microcosm#1207's nine BUS01a journey rows and
    # microcosm#1301's three high-value homes region rows have no uk-data
    # metric, nor do microcosm#1278's three single years of age or the eleven
    # the childcare costing fixes add (UK 3 to 6, England 0 to 6), nor the
    # five DfE funded-childcare single-age rows. The next policyengine-uk bump
    # retires the OBR welfare-cap split and the England postgraduate
    # repayments to the excluded rows (microcosm#1095), and HMRC's five Child
    # Benefit family rows have no uk-data metric either. microcosm#1359's five
    # OBR excise rows have no uk-data metric (uk-data never measured excise
    # duty), nor microcosm#1069's two Income Tax payer by age rows, nor
    # microcosm#1418's three Income Tax on savings rows, its SPI other income
    # row or its three Table 3.10 rows, nor its five company car rows, nor
    # microcosm#1428's income-based JSA spending row. microcosm#1095 R4 maps
    # the incumbent's three devolved SLC
    # repayment metrics one to one, to three nation rows in place of one
    # devolved row. microcosm#1426's two HICBC rows have no uk-data metric either,
    # nor microcosm#1490's 59 APS occupation rows, nor the November event data's
    # two Scottish PRIS rows, nor PR2's two Scottish NSND outturn rows (S4). Y5
    # of the November event-data plan moves the two
    # incumbent 20_24 sex bands from mapped to excluded, and its eighteen single
    # years 16 to 24 have no uk-data metric, in place of the four 16-17 and
    # 18-19 rows (microcosm#1095). PolicyEngine/microcosm#1663's RTI pay row and
    # two England PIP award-by-age rows have no uk-data metric either, nor its
    # young UC health element row, nor microcosm#1399's five CenTax parent
    # cells, nor microcosm#1868's two Scottish property income rows, nor
    # microcosm#1999's sixteen rows that split them by income band.
    assert len(mapped_target_ids) == 183
    assert len(unmapped_declarations) == 435
    suppressed_ancestors = parity["suppressed_ancestors"]
    assert len(suppressed_ancestors) == 5
    assert set(suppressed_ancestors).isdisjoint(parity["mapped"])
    assert set(suppressed_ancestors).isdisjoint(parity["excluded"])
    assert {
        entry["contract_target_id"] for entry in suppressed_ancestors.values()
    } <= set(registry_scope)
    assert all(
        "410-Gone" in entry["rationale"] for entry in suppressed_ancestors.values()
    )


def test_uk_population_targets_profile_accounting_and_local_renames() -> None:
    resource = _load()

    parity = resource["profile_parity"]
    assert parity["source_profile_id"] == "uk_local_geography"
    assert parity["source_target_count"] == 25
    assert parity["contract_target_count"] == 62
    assert parity["corrected_rows"] == len(parity["corrected"]) == 25
    assert parity["activation_added_rows"] == len(parity["activation_additions"]) == 37

    targets = {target["target_id"]: target for target in resource["targets"]}
    corrected_ids = {entry["target_id"] for entry in parity["corrected"]}
    added_ids = {entry["target_id"] for entry in parity["activation_additions"]}
    assert corrected_ids | added_ids == set(parity["scope_target_ids"])
    assert corrected_ids.isdisjoint(added_ids)
    for entry in parity["corrected"]:
        target = targets[entry["target_id"]]
        assert entry["corrected_selector"] == target["ledger_selector"]
        assert entry["profile_selector"]
        assert entry["reason"]

    assert {
        entry["target_id"]: entry["renamed_from"]
        for entry in parity["corrected"]
        if "renamed_from" in entry
    } == {new: old for old, new in LOCAL_UC_RENAMES.items()}


def test_uk_population_targets_all_declare_geography_levels() -> None:
    """Ruling on PR #795 review finding 3: absent geography reads as national
    by doctrine, so the committed contract must never omit the field -- a
    non-national target that dropped it would silently leak into the national
    surface. The runtime warns on hand-built contracts; this test makes the
    committed one incapable of triggering that warning."""

    contract = _load()
    undeclared = [
        target["target_id"]
        for target in contract["targets"]
        if not target.get("geography_levels")
    ]
    assert undeclared == []


def test_uk_population_targets_accounting_blocks_partition_all_targets() -> None:
    resource = _load()
    target_ids = {target["target_id"] for target in resource["targets"]}
    registry_scope = set(resource["registry_parity"]["scope_target_ids"])
    profile_scope = set(resource["profile_parity"]["scope_target_ids"])

    assert registry_scope.isdisjoint(profile_scope)
    assert registry_scope | profile_scope == target_ids
    assert not (target_ids - registry_scope - profile_scope)


def test_uk_population_targets_split_terminal_sex_age_bands() -> None:
    resource = _load()
    parity = resource["registry_parity"]

    assert parity["mapped"]["ons/female_85_90"] == "ons.population.female_85_89"
    assert parity["mapped"]["ons/male_85_90"] == "ons.population.male_85_89"
    assert {
        "ons.population.female_90_plus",
        "ons.population.male_90_plus",
    } <= set(parity["unmapped_declarations"])
    assert (
        "single-age-90 share"
        in parity["accounting_notes"]["ons_terminal_sex_band_split"]
    )

    female_85_89 = _target_by_id(resource, "ons.population.female_85_89")
    female_90_plus = _target_by_id(resource, "ons.population.female_90_plus")
    male_85_89 = _target_by_id(resource, "ons.population.male_85_89")
    male_90_plus = _target_by_id(resource, "ons.population.male_90_plus")

    assert female_85_89["ledger_selector"]["dimension_values"] == {
        "sex": "female",
        "age": [85, 86, 87, 88, 89],
    }
    assert male_85_89["ledger_selector"]["dimension_values"] == {
        "sex": "male",
        "age": [85, 86, 87, 88, 89],
    }
    assert female_90_plus["ledger_selector"]["dimension_values"] == {
        "sex": "female",
        "age": ["90_plus"],
    }
    assert male_90_plus["ledger_selector"]["dimension_values"] == {
        "sex": "male",
        "age": ["90_plus"],
    }
    assert female_85_89["measurement"]["filters"] == [
        {"concept": "uk.demographics.gender", "equals": "female"},
        {"concept": "uk.demographics.age", "operator": ">=", "value": 85},
        {"concept": "uk.demographics.age", "operator": "<=", "value": 89},
    ]
    assert female_90_plus["measurement"]["filters"] == [
        {"concept": "uk.demographics.gender", "equals": "female"},
        {"concept": "uk.demographics.age", "operator": ">=", "value": 90},
    ]


def test_uk_population_targets_split_the_15_24_sex_bands_into_single_years() -> None:
    """Single years of age partition each incumbent 15_19 and 20_24 sex band.

    A fit to the five-year band left the ages inside it free to drift
    (uk-data#563), so the contract bound ages 15, 16-17 and 18-19 instead
    (microcosm#1095). Y5 of the November event-data plan carries the split to
    single years 15 to 24, since single ages inside the fitted bands drifted
    around the ages the young people and work review's measures cut at. The
    incumbent rows are excluded, not mapped onto one piece.
    """

    resource = _load()
    parity = resource["registry_parity"]
    target_ids = [target["target_id"] for target in resource["targets"]]
    bands = {"15_19": range(15, 20), "20_24": range(20, 25)}

    for sex in ("female", "male"):
        # In scope order, the single years replace the bands, just before
        # the 25_29 band.
        first = target_ids.index(f"ons.population.{sex}_15")
        assert target_ids[first : first + 11] == [
            *(f"ons.population.{sex}_{age}" for age in range(15, 25)),
            f"ons.population.{sex}_25_29",
        ]
        for band, ages in bands.items():
            assert f"ons/{sex}_{band}" not in parity["mapped"]
            assert "Split, not dropped" in parity["excluded"][f"ons/{sex}_{band}"]
            assert f"ons.population.{sex}_{band}" not in target_ids
            for age in ages:
                target = _target_by_id(resource, f"ons.population.{sex}_{age}")
                assert target["target_id"] in parity["unmapped_declarations"]
                assert (
                    f"ons/{sex}_{band}"
                    in (parity["unmapped_declarations"][target["target_id"]])
                )
                assert target["family"] == "ons_population"
                assert target["geography_levels"] == ["country"]
                assert target["ledger_selector"] == {
                    "source_name": "ons",
                    "source_concept": "ons.mid_year_population_estimate",
                    "dimension_values": {"sex": sex, "age": [age]},
                }
                assert target["measurement"]["filters"] == [
                    {"concept": "uk.demographics.gender", "equals": sex},
                    {"concept": "uk.demographics.age", "operator": ">=", "value": age},
                    {"concept": "uk.demographics.age", "operator": "<=", "value": age},
                ]
                binding = target["bindings"]["policyengine"]
                assert binding["metric_name"] == f"ons/{sex}_{age}"
                assert binding["filters"] == [
                    {"variable": "gender", "equals": sex.upper()},
                    {"variable": "age", "operator": ">=", "value": age},
                    {"variable": "age", "operator": "<=", "value": age},
                ]
                assert binding["value_variable"] == "person_count"
                assert binding["map_to"] == "household"
    for suffix in ("_15_19", "_16_17", "_18_19", "_20_24"):
        assert not any(
            target_id.endswith(suffix) and target_id.startswith("ons.population.")
            for target_id in target_ids
        )
    assert "partition" in parity["accounting_notes"]["ons_15_19_sex_band_split"]
    assert "partition" in parity["accounting_notes"]["ons_20_24_sex_band_split"]


def test_uk_population_targets_bind_single_years_0_to_6_inside_the_sex_bands() -> None:
    """The UK's ages 0 to 6 bind for all persons beside the sex bands.

    The 0_4 sex bands left the single years inside them free to move, so the
    contract binds the three youngest single years too (microcosm#1278,
    #1095), and the childcare costing fixes (item 6) carry the UK rows on to
    age 6, inside the 5_9 bands. Unlike the 15_19 split the bands stay mapped
    and bound: the new rows cover both sexes, so no row replaces a band.
    """

    resource = _load()
    parity = resource["registry_parity"]
    target_ids = [target["target_id"] for target in resource["targets"]]
    ages = range(7)
    new_ids = [f"ons.population.age_{age}" for age in ages]
    england_ids = [f"ons.population.england_age_{age}" for age in ages]

    for band in ("female_0_4", "male_0_4", "female_5_9", "male_5_9"):
        assert parity["mapped"][f"ons/{band}"] == f"ons.population.{band}"
        assert f"ons.population.{band}" in target_ids
    # In scope order, the UK rows then England's, just before the national
    # sex bands.
    first = target_ids.index(new_ids[0])
    assert target_ids[first : first + 15] == [
        *new_ids,
        *england_ids,
        "ons.population.female_0_4",
    ]

    for age, target_id in zip(ages, new_ids, strict=True):
        target = _target_by_id(resource, target_id)
        assert target_id in parity["unmapped_declarations"]
        assert target_id not in set(parity["mapped"].values())
        assert target["family"] == "ons_population"
        assert target["geography_levels"] == ["country"]
        assert target["ledger_selector"] == {
            "source_name": "ons",
            "source_concept": "ons.mid_year_population_estimate",
            "dimension_values": {"age": [age]},
        }
        # All persons: no sex or region filter, and a half-open single year.
        assert target["measurement"]["filters"] == [
            {"concept": "uk.demographics.age", "operator": ">=", "value": age},
            {"concept": "uk.demographics.age", "operator": "<", "value": age + 1},
        ]
        binding = target["bindings"]["policyengine"]
        assert binding["metric_name"] == f"ons/age_{age}"
        assert binding["filters"] == [
            {"variable": "age", "operator": ">=", "value": age},
            {"variable": "age", "operator": "<", "value": age + 1},
        ]
        assert binding["value_variable"] == "person_count"
        assert binding["map_to"] == "household"
    assert "stay bound" in parity["accounting_notes"]["ons_single_year_ages_0_2"]
    assert "stays bound" in parity["accounting_notes"]["ons_single_year_ages_0_6"]


def test_uk_population_targets_bind_england_single_years_0_to_6() -> None:
    """England's ages 0 to 6 bind for all persons on England's own series.

    England's funded childcare is costed on England's children, so the
    childcare costing fixes (item 6) bind England's single years 0 to 6 beside
    the UK rows. Each row reads the ONS estimate the UK rows read, scoped by
    the target id to England, and counts persons in English households. The
    other nations get no single-year rows; Scotland's age 0 keeps its own row.
    """

    resource = _load()
    parity = resource["registry_parity"]
    target_ids = {target["target_id"] for target in resource["targets"]}

    for age in range(7):
        target_id = f"ons.population.england_age_{age}"
        target = _target_by_id(resource, target_id)
        assert target_id in parity["unmapped_declarations"]
        assert target_id not in set(parity["mapped"].values())
        assert target["family"] == "ons_population"
        assert target["category_id"] == "ons.population"
        assert target["geography_levels"] == ["country"]
        assert target["ledger_selector"] == {
            "source_name": "ons",
            "source_concept": "ons.mid_year_population_estimate",
            "dimension_values": {"age": [age]},
        }
        assert target["measurement"]["filters"] == [
            {"concept": "uk.geography.country", "equals": "england"},
            {"concept": "uk.demographics.age", "operator": ">=", "value": age},
            {"concept": "uk.demographics.age", "operator": "<", "value": age + 1},
        ]
        binding = target["bindings"]["policyengine"]
        assert binding["metric_name"] == f"ons/england_age_{age}"
        assert binding["filters"] == [
            {"variable": "country", "equals": "ENGLAND"},
            {"variable": "age", "operator": ">=", "value": age},
            {"variable": "age", "operator": "<", "value": age + 1},
        ]
        assert binding["value_variable"] == "person_count"
        assert binding["from_entity"] == "person"
        assert binding["map_to"] == "household"
    for nation in ("wales", "scotland", "northern_ireland"):
        assert not any(
            target_id.startswith(f"ons.population.{nation}_age_")
            for target_id in target_ids
        )
    assert "ons.population.scotland_babies_under_1" in target_ids


DFE_SINGLE_AGE_IDS = (
    "dfe.funded_childcare.working_parent_children_9_to_11_months",
    *(f"dfe.funded_childcare.working_parent_children_age_{age}" for age in (1, 2, 3)),
    "dfe.funded_childcare.universal_nursery_children_age_3",
)
# The age-4 cells stay signed out: the bound 2 to 4 and universal-only rows,
# less the bound ages 2 and 3, already fix them.
DFE_SIGNED_OUT_AGE_4_IDS = (
    "dfe.funded_childcare.working_parent_children_age_4",
    "dfe.funded_childcare.universal_nursery_children_age_4",
    "dfe.funded_childcare.universal_reception_children_age_4",
)
_DFE_AGE_LABEL = {0: "9 to 11 months", 1: "1 year", 2: "2 years", 3: "3 years"}
#: The spring-term measures every DfE row binds through (dfe_spring_term.py).
_DFE_SPRING_MEASURES = {
    "dfe_age_at_31_december",
    "dfe_spring_working_parent",
    "dfe_spring_universal",
    "dfe_spring_early_learning_2",
}


def _dfe_age(target_id: str) -> int:
    if target_id.endswith("_9_to_11_months"):
        return 0
    return int(target_id.rsplit("_", 1)[1])


def _dfe_age_filters(key: str, lower: int, upper: int | None = None) -> list[dict]:
    name = (
        "uk.childcare.dfe_age_at_31_december"
        if key == "concept"
        else "dfe_age_at_31_december"
    )
    filters = [{key: name, "operator": ">=", "value": lower}]
    if upper is not None:
        filters.append({key: name, "operator": "<", "value": upper})
    return filters


def _dfe_country(key: str) -> dict:
    name = "uk.geography.country" if key == "concept" else "country"
    return {key: name, "equals": "ENGLAND"}


def _dfe_flag(key: str, measure: str, value: bool = True) -> dict:
    name = f"uk.childcare.{measure}" if key == "concept" else measure
    return {key: name, "equals": value}


def _dfe_expected_filters(target_id: str, key: str) -> list[dict]:
    slug = target_id.removeprefix("dfe.funded_childcare.")
    if slug == "working_parent_children_2_to_4":
        return [
            _dfe_flag(key, "dfe_spring_working_parent"),
            *_dfe_age_filters(key, 2),
            _dfe_country(key),
        ]
    if slug == "early_learning_2_year_olds":
        return [_dfe_flag(key, "dfe_spring_early_learning_2"), _dfe_country(key)]
    if slug == "universal_only_children":
        return [
            _dfe_flag(key, "dfe_spring_universal"),
            _dfe_flag(key, "dfe_spring_working_parent", False),
            _dfe_country(key),
        ]
    age = _dfe_age(target_id)
    measure = (
        "dfe_spring_working_parent"
        if "working_parent" in slug
        else "dfe_spring_universal"
    )
    return [
        _dfe_flag(key, measure),
        *_dfe_age_filters(key, age, age + 1),
        _dfe_country(key),
    ]


def test_uk_population_targets_bind_dfe_funded_childcare_by_single_age() -> None:
    """DfE's January census binds by single age beside the 2 to 4 row.

    María's ruling (2026-10-21) binds every DfE funded-childcare count the
    model can carry, even on few records, and signs out only those with a real
    reason: working parent registrations at 9 to 11 months and at ages 1, 2
    and 3, and universal nursery registrations at age 3, are bound beside the
    working parent 2 to 4, early learning and universal-only rows. Her ruling
    of 2026-10-22 counts every row at the spring term, by the age on 31
    December, through the spring-term measures (Vahid's round-2 finding A);
    the under-2 rows take their own take-up. The three age-4 cells stay
    signed out: the bound rows fix them.
    """

    resource = _load()
    parity = resource["registry_parity"]
    target_ids = [target["target_id"] for target in resource["targets"]]
    anchor = target_ids.index("dfe.funded_childcare.universal_only_children")
    assert target_ids[anchor - 2 : anchor + 1 + len(DFE_SINGLE_AGE_IDS)] == [
        "dfe.funded_childcare.working_parent_children_2_to_4",
        "dfe.funded_childcare.early_learning_2_year_olds",
        "dfe.funded_childcare.universal_only_children",
        *DFE_SINGLE_AGE_IDS,
    ]
    for target_id in DFE_SINGLE_AGE_IDS:
        assert target_id in parity["scope_target_ids"]
        assert parity["unmapped_declarations"][target_id].startswith(
            "Requested by María on 2026-10-21"
        )
        assert target_id not in set(parity["mapped"].values())
        target = _target_by_id(resource, target_id)
        age = _dfe_age(target_id)
        assert target["family"] == "dfe_funded_childcare"
        assert target["category_id"] == "dfe.funded_childcare"
        assert target["geography_levels"] == ["country"]
        assert "value_operation" not in target
        measurement = target["measurement"]
        assert measurement["entity"] == "person"
        assert measurement["map_to"] == "household"
        assert measurement["concept"] == "uk.person.count"
        assert measurement["observation_basis"] == "january_stock"
        assert measurement["filters"] == _dfe_expected_filters(target_id, "concept")
        binding = target["bindings"]["policyengine"]
        slug = target_id.removeprefix("dfe.funded_childcare.")
        assert binding["metric_name"] == f"dfe/funded_childcare/{slug}"
        assert binding["value_variable"] == "person_count"
        assert binding["from_entity"] == "person"
        assert binding["map_to"] == "household"
        assert binding["filters"] == _dfe_expected_filters(target_id, "variable")
        selector = target["ledger_selector"]
        if "working_parent" in target_id:
            concept, measure = (
                "dfe.number_of_registered_children",
                "registered_children_count",
            )
            entitlement, provision = "Working parents", "all"
        else:
            concept = "dfe.number_of_registered_children_nursery"
            measure = "registered_children_nursery_count"
            entitlement, provision = "Universal", "nursery"
        assert selector == {
            "source_name": "dfe",
            "source_concept": concept,
            "source_measure_id": measure,
            "entity_name": "person",
            "dimension_values": {
                "entitlement_type": entitlement,
                "age": _DFE_AGE_LABEL[age],
                "registration_basis": "registered_children",
                "provision": provision,
            },
        }

    # The age-4 cells are signed out: no target, scope entry or declaration.
    for target_id in DFE_SIGNED_OUT_AGE_4_IDS:
        assert target_id not in target_ids
        assert target_id not in parity["scope_target_ids"]
        assert target_id not in parity["unmapped_declarations"]

    # The three earlier rows keep their facts and move to the spring term.
    for slug in (
        "working_parent_children_2_to_4",
        "early_learning_2_year_olds",
        "universal_only_children",
    ):
        target = _target_by_id(resource, f"dfe.funded_childcare.{slug}")
        assert target["measurement"]["filters"] == _dfe_expected_filters(
            target["target_id"], "concept"
        )
        assert target["bindings"]["policyengine"]["filters"] == (
            _dfe_expected_filters(target["target_id"], "variable")
        )
    combined = _target_by_id(
        resource, "dfe.funded_childcare.working_parent_children_2_to_4"
    )
    assert combined["ledger_selector"]["dimension_values"]["age"] == [
        "2 years",
        "3 to 4 years",
    ]
    note = parity["accounting_notes"]["dfe_funded_childcare_single_ages"]
    assert note.startswith("Requested by María on 2026-10-21")
    for reason in (
        "measures every DfE row at the spring term",
        "by their age on the preceding 31 December",
        "No row reads current_education",
        "each declares observation_period 2026-01",
        "the three age-4 cells",
        "already fix them",
        "reception at age 3",
        "survey-based inputs",
        "registered percentages",
        "their own take-up",
    ):
        assert reason in note, reason


def test_dfe_rows_read_the_spring_term_measures_only() -> None:
    """The January-stock label is backed by the measure (finding A)."""

    for target in _load()["targets"]:
        if target["family"] != "dfe_funded_childcare":
            continue
        assert target["measurement"]["observation_basis"] == "january_stock"
        binding = target["bindings"]["policyengine"]
        names = {predicate["variable"] for predicate in binding["filters"]}
        assert names - {"country"} <= _DFE_SPRING_MEASURES, target["target_id"]
        assert names & (_DFE_SPRING_MEASURES - {"dfe_age_at_31_december"})
        assert not names & {"age", "current_education"}, target["target_id"]


def test_dfe_rows_read_the_january_2026_census_without_a_hold() -> None:
    """Model year 2025's spring term is the January 2026 census (D5).

    Every DfE row selects its fact at January 2026, a period after the 2025
    target period, so none is held (María's ruling of 2026-10-29,
    microcosm#1095 D5); the January 2025 census, held as an in-year snapshot
    before, was a year out.
    """

    dfe = [
        target
        for target in _load()["targets"]
        if target["target_id"].startswith("dfe.funded_childcare.")
    ]
    assert len(dfe) == 8
    assert {target["observation_period"] for target in dfe} == {"2026-01"}
    assert set(DFE_SINGLE_AGE_IDS) <= {target["target_id"] for target in dfe}
    holds = load_uk_uprating_holds()["holds"]
    assert not any(
        target_id.startswith("dfe.")
        for entry in holds
        for target_id in entry["target_ids"]
    )


def test_uk_population_targets_have_unique_target_ids() -> None:
    resource = _load()

    target_ids = [target["target_id"] for target in resource["targets"]]
    assert len(target_ids) == 680
    assert len(target_ids) == len(set(target_ids))


def test_uk_population_targets_are_value_free_and_hook_free() -> None:
    resource = _load()

    carried = _carried_forbidden_keys(
        {key: value for key, value in resource.items() if key != "resolution_defaults"}
    )
    carried |= _carried_forbidden_keys(
        resource["resolution_defaults"], in_defaults=True
    )
    assert not carried, sorted(carried)
    assert resource["resolution_defaults"]["operation"] == "sum"


def test_uk_population_targets_declare_selector_vocabularies_and_bindings() -> None:
    resource = _load()
    registry_scope = set(resource["registry_parity"]["scope_target_ids"])
    profile_scope = set(resource["profile_parity"]["scope_target_ids"])

    metric_scopes_seen: dict[str, list[frozenset[str] | None]] = {}
    for target in resource["targets"]:
        target_id = target["target_id"]
        selector = target["ledger_selector"]
        assert selector, target_id
        binding = target["bindings"]["policyengine"]
        metric_scopes_seen.setdefault(binding["metric_name"], []).append(
            _local_authority_scope(target)
        )

        if target_id in registry_scope:
            assert set(selector) <= NATIONAL_SELECTOR_KEYS, target_id
            assert "assertion" not in selector, target_id
            assert set(binding) <= POLICYENGINE_BINDING_KEYS, target_id
            kind = binding.get("kind")
            assert kind is None or kind in BINDING_KINDS, target_id
        elif target_id in profile_scope:
            assert set(selector) <= LOCAL_SELECTOR_KEYS, target_id
            assert "chronicle_selector" not in target
            assert set(target["bindings"]) == {"policyengine", "axiom"}
            assert set(binding) <= LOCAL_POLICYENGINE_BINDING_KEYS, target_id
        else:  # pragma: no cover - partition test proves this cannot happen.
            raise AssertionError(f"unscoped target {target_id}")

        if (
            target["family"] in PROJECTION_FAMILIES
            or target_id in PROJECTION_TARGET_IDS
        ):
            assert target.get("assertion_policy") == "allow_source_projection", (
                target_id
            )
        else:
            assert "assertion_policy" not in target, target_id

    assert PROJECTION_TARGET_IDS <= {
        target["target_id"] for target in resource["targets"]
    }

    # A metric name is bound once, except by nation-scoped local families
    # whose GSS prefixes are disjoint (microcosm#929: the council-tax bands
    # from MHCLG, StatsWales and CTAXBASE share one metric column).
    for metric_name, scopes in metric_scopes_seen.items():
        if len(scopes) == 1:
            continue
        assert all(scopes), metric_name
        claimed: set[str] = set()
        for scope in scopes:
            assert scope.isdisjoint(claimed), metric_name
            claimed |= scope
        assert metric_name.startswith("council_tax/band_"), metric_name


def _local_authority_scope(target: Mapping[str, object]) -> frozenset[str] | None:
    area_scope = target.get("area_scope")
    if not isinstance(area_scope, Mapping):
        return None
    level = area_scope.get("local_authority")
    if not isinstance(level, Mapping):
        return None
    return frozenset(str(prefix) for prefix in level.get("gss_prefixes", ())) or None


def test_childcare_bus_observation_basis_and_entity_pins_are_closed_world() -> None:
    resource = _load()
    registry_scope = set(resource["registry_parity"]["scope_target_ids"])
    allowed_basis = {
        "annual_flow",
        "annual_unique_count",
        "january_stock",
        "fiscal_year_flow",
        "individuals_observed_disposal_year_2024_liability",
        "individuals_observed_disposal_year_2024_net_gains_and_aea",
        "individuals_observed_disposal_year_2024_net_gains_and_aea_by_age_band",
        "individuals_observed_disposal_year_2024_liability_by_age_band",
        "individuals_observed_disposal_year_2024_net_gains_and_aea_by_size_of_gain",
        "all_taxpayers_by_area_disposal_year_2024_scaled_to_individuals_by_table1_share",
        "uk_residents_reporting_residential_property_disposals_disposal_year_2024_all_channels_scaled_to_individuals_by_table8b_share",
        "individuals_claiming_badr_or_investors_relief_disposal_year_2024_by_band_of_qualifying_gain",
        "individuals_observed_disposal_year_2024_net_gains_and_aea_by_taxable_income",
    }
    allowed_operations = set(resource["allowed_value_operations"])
    for target in resource["targets"]:
        operation = target.get("value_operation", "identity")
        assert operation in allowed_operations, target["target_id"]
        basis = target["measurement"].get("observation_basis")
        if basis is not None:
            assert basis in allowed_basis, target["target_id"]
        if target["target_id"] in registry_scope and target["measurement"][
            "concept"
        ].endswith(".amount"):
            assert "entity_name" in target["ledger_selector"], target["target_id"]

    childcare = [
        target
        for target in resource["targets"]
        if target["family"] == "dfe_funded_childcare"
    ]
    # The working parent 2 to 4, early learning 2-year-olds and universal-only
    # rows, and the five single-age rows of the DfE single-age binding.
    assert len(childcare) == 8
    assert all(
        not target["measurement"]["concept"].endswith(".amount") for target in childcare
    )


def test_diagnostic_only_cma_comparator_is_not_a_target() -> None:
    resource = _load()

    assert all(
        "cma" not in target["target_id"].lower() for target in resource["targets"]
    )
    assert all("role" not in target for target in resource["targets"])


def test_uk_population_targets_declare_chronicle_loader_guarantees() -> None:
    resource = _load()
    registry_scope = set(resource["registry_parity"]["scope_target_ids"])

    for target in resource["targets"]:
        if target["target_id"] not in registry_scope:
            continue
        selector = target["ledger_selector"]
        if "dimension_values" in selector:
            assert _valid_dimension_values(selector["dimension_values"]), target[
                "target_id"
            ]
        if "dimensions" in selector:
            dimensions = selector["dimensions"]
            assert isinstance(dimensions, list), target["target_id"]
            assert all(isinstance(name, str) and name for name in dimensions), target[
                "target_id"
            ]

        binding = target["bindings"]["policyengine"]
        kind = binding.get("kind")
        if kind == "input_substitution_counterfactual":
            assert {
                "zeroed_input",
                "folded_into",
                "output_variable",
                "output_delta",
            } <= set(binding), target["target_id"]
        elif kind == "parameter_gated_threshold":
            assert {
                "gate_parameter",
                "gated_variable",
                "gate_comparison",
            } <= set(binding), target["target_id"]
        elif kind == "baseline_flag_crosstab":
            assert "affected_flag_variable" in binding, target["target_id"]
            # The two-child-limit rebinding counts a real value_variable per
            # record; count_of survives as the legacy spelling the provider
            # still accepts. Either key must name the counted column.
            assert {"value_variable", "count_of"} & set(binding), target["target_id"]

        reduction = binding.get("value_reduction")
        if reduction is not None:
            assert set(reduction) == {"variable", "entity", "reduce"}, target[
                "target_id"
            ]
            assert reduction["reduce"] in PREDICATE_REDUCERS, target["target_id"]
            assert reduction["entity"] in PREDICATE_ENTITIES, target["target_id"]
            assert reduction["variable"] == binding.get("value_variable"), target[
                "target_id"
            ]

        if "reduce" in binding:
            assert binding["reduce"] in BINDING_REDUCERS, target["target_id"]
        for field in ("filters", "household_conditions"):
            for predicate in binding.get(field, ()):
                if "reduce" in predicate:
                    assert predicate["reduce"] in PREDICATE_REDUCERS, (
                        target["target_id"],
                        predicate,
                    )
                if "entity" in predicate:
                    assert predicate["entity"] in PREDICATE_ENTITIES, (
                        target["target_id"],
                        predicate,
                    )
                if "map_to" in predicate:
                    assert field == "household_conditions", target["target_id"]
                    assert predicate["map_to"] in PREDICATE_ENTITIES
                    assert predicate["map_to"] == binding.get(
                        "from_entity", "household"
                    )
                    assert "reduce" in predicate

        assertion_policy = target.get("assertion_policy")
        if assertion_policy is not None:
            assert assertion_policy in ASSERTION_POLICIES, target["target_id"]

    assert (
        _target_by_id(resource, "obr.esa")["bindings"]["policyengine"][
            "value_expression"
        ]
        == "esa_income + esa_contrib + incapacity_benefit + sda"
    )


def test_uk_population_targets_use_corrected_local_selector_vocabulary() -> None:
    resource = _load()
    targets = {target["target_id"]: target for target in resource["targets"]}

    assert targets["ons.age.0_10"]["ledger_selector"] == {
        "source_measure_id": "population",
        "record_set_spec_id": "uk.local_geography.population.age_0_10.v1",
    }
    assert "source_name" not in targets["ons.age.70_80"]["ledger_selector"]
    assert targets["ons.age.70_80"]["ledger_selector"]["record_set_spec_id"] == (
        "uk.local_geography.population.age_70_80.v1"
    )
    # microcosm#1123: the calendar-2025 mean of DWP's monthly series, the
    # three-plus band summed from its three published child counts; paid
    # claims only, as the national rows count (microcosm#1300).
    assert targets["dwp.uc.households_by_area_children_3plus"]["ledger_selector"] == {
        "source_name": "dwp",
        "source_concept": "dwp.uc_households",
        "source_measure_id": "universal_credit_households_by_children",
        "dimensions": ["number_of_children", "payment_indicator"],
        "dimension_values": {
            "number_of_children": [3, 4, "5 or more"],
            "payment_indicator": "Yes",
        },
        "period_type": "month",
        "period_value": [f"2025-{month:02d}" for month in range(1, 13)],
    }
    assert targets["dwp.uc.households_by_area_children_3plus"]["value_operation"] == (
        "monthly_window_sum_average"
    )
    # Each summed cell names every dimension its facts carry.
    assert targets["dwp.uc.households_by_area_children_3plus"]["value_operands"] == [
        {
            "dimension_values": {
                "number_of_children": children,
                "payment_indicator": "Yes",
            }
        }
        for children in (3, 4, "5 or more")
    ]
    for target_id, target in targets.items():
        if target_id.startswith("dwp.uc.households_by_area"):
            selector = target["ledger_selector"]
            assert "payment_indicator" in selector["dimensions"], target_id
            assert selector["dimension_values"]["payment_indicator"] == "Yes"
    assert (
        targets["dwp.uc.households_by_area_children_3plus"]["bindings"]["policyengine"][
            "metric_name"
        ]
        == "uc_hh_3plus_children"
    )
    assert targets["ons.tenure.private_rent"]["ledger_selector"] == {
        "source_measure_id": "households",
        "record_set_spec_id": "uk.local_geography.tenure.private_rent.v1",
    }
    assert targets["hmrc.employment_income.amount"]["ledger_selector"][
        "source_measure_id"
    ] == ["employment_income_count", "employment_income_mean"]
    assert "count_x_mean" in targets["hmrc.employment_income.amount"]["selector_note"]
    assert (
        targets["ons.equiv_net_income_bhc"]["ledger_selector"]["source_measure_id"]
        == "equivalised_net_income_before_housing_costs"
    )
    assert (
        targets["ons.equiv_housing_costs"]["bindings"]["policyengine"][
            "value_expression"
        ]
        == "equiv_hbai_household_net_income - equiv_hbai_household_net_income_ahc"
    )


def test_uk_population_targets_preserve_local_metric_ordering_contract() -> None:
    resource = load_uk_local_geography_contract()

    assert metric_names_from_target_profile(resource, "constituency") == metric_names(
        "constituency"
    )
    assert metric_names_from_target_profile(resource, "la") == metric_names("la")
    assert len(metric_names_from_target_profile(resource, "constituency")) == 27
    assert len(metric_names_from_target_profile(resource, "la")) == 41


def test_uk_population_uc_households_target_counts_benunits() -> None:
    resource = _load()
    target = _target_by_id(resource, "dwp.uc.households")

    assert target["measurement"] == {
        "entity": "benunit",
        "concept": "uk.benefit_unit.count",
        "source_months": [f"2025-{month:02}" for month in range(1, 13)],
        "filters": [
            {
                "concept": "uk.benefits.universal_credit.amount",
                "operator": ">",
                "value": 0,
            }
        ],
    }
    assert target["bindings"]["policyengine"]["value_variable"] == "benunit_count"
    assert target["bindings"]["policyengine"]["from_entity"] == "benunit"
    assert target["bindings"]["policyengine"]["filters"] == [
        {
            "variable": "universal_credit",
            "operator": ">",
            "value": 0,
        }
    ]
    assert target["ledger_selector"] == {
        "source_name": "dwp",
        "source_concept": "dwp.uc_households",
        "source_measure_id": "benefit_units",
        "groupby_dimension": "dwp.uc_family_type",
        "dimensions": ["family_type", "payment_indicator", "child_entitlement"],
        "dimension_values": {
            "payment_indicator": "Yes",
            "child_entitlement": ["No", "Yes"],
            "family_type": [
                "Single, no children",
                "Single, with children",
                "Couple, no children",
                "Couple, with children",
                "Unknown or missing family type",
            ],
        },
        "period_type": "month",
        "period_value": [f"2025-{month:02}" for month in range(1, 13)],
    }
    assert target["value_operation"] == "monthly_window_sum_average"
    assert target["period_match_policy"] == "source_window"
    assert len(target["value_operands"]) == 10
    assert "derived" in target["bindings"]["policyengine"]["notes"]
    assert "publisher grand Total" in target["bindings"]["policyengine"]["notes"]


def test_uk_census_households_measurement_is_occupied_households() -> None:
    target = _target_by_id(_load(), "ons.census.households")
    assert target["label"] == "Occupied households"
    assert target["category_id"] == "ons.household_composition"
    assert target["measurement"] == {
        "entity": "household",
        "concept": "uk.household.count",
        "filters": [{"concept": "uk.household.occupancy", "equals": "occupied"}],
    }


def test_uk_uc_composition_and_disability_children_targets_are_rebound() -> None:
    resource = _load()
    composition_target_ids = {
        "dwp.uc.households_children_1",
        "dwp.uc.households_children_2",
        "dwp.uc.households_children_3",
        "dwp.uc.households_children_4",
        "dwp.uc.households_single_no_children",
        "dwp.uc.households_single_with_children",
        "dwp.uc.households_couple_no_children",
        "dwp.uc.households_couple_with_children",
    }
    allowed_filter_variables = {
        "universal_credit",
        "uc_calibration_child_count",
        "uc_calibration_administrative_family_type",
    }

    for target_id in composition_target_ids:
        binding = _target_by_id(resource, target_id)["bindings"]["policyengine"]
        assert binding["from_entity"] == "benunit"
        assert binding["value_variable"] == "benunit_count"
        assert all(
            condition["variable"] == "region" and condition["map_to"] == "benunit"
            for condition in binding.get("household_conditions", ())
        )
        assert "reduce" not in binding
        assert all(
            predicate["variable"] in allowed_filter_variables
            for predicate in binding["filters"]
        )

    for target_id, flag in {
        "dwp.uc.two_child_limit.children_claimant_pip": "uc_tcl_claimant_receives_pip",
        "dwp.uc.two_child_limit.children_disabled_child_element": (
            "uc_tcl_receives_disabled_child_element"
        ),
    }.items():
        binding = _target_by_id(resource, target_id)["bindings"]["policyengine"]
        assert binding["from_entity"] == "benunit"
        assert binding["value_variable"] == "uc_tcl_qualifying_child_count"
        assert "value_reduction" not in binding
        assert binding["kind"] == "baseline_flag_crosstab"
        assert binding["affected_flag_variable"] == "uc_tcl_affected_benunit_proxy"
        assert binding["filters"] == [{"variable": flag, "operator": ">", "value": 0}]


def test_paid_uc_targets_preserve_entitlement_margins_and_exact_calendar_months() -> (
    None
):
    """#252's paid margin is broader than its paid/child-entitled joint.

    No target may silently replace either entitlement status with Yes, or
    reconstruct the independently published child-count Total from detail cells.
    """
    targets = _load()["targets"]
    months = [f"2025-{month:02}" for month in range(1, 13)]
    paid_targets = [
        t
        for t in targets
        if t["target_id"] == "dwp.uc.households"
        or t["target_id"].startswith("dwp.uc.households_children_")
        or t["target_id"]
        in {
            "dwp.uc.households_single_no_children",
            "dwp.uc.households_single_with_children",
            "dwp.uc.households_couple_no_children",
            "dwp.uc.households_couple_with_children",
        }
    ]
    # microcosm#1095: the five-or-more-children count is a diagnostic, not a
    # target.
    assert len(paid_targets) == 9
    for target in paid_targets:
        selector = target["ledger_selector"]
        assert target["measurement"]["source_months"] == months
        assert selector["period_type"] == "month"
        assert selector["period_value"] == months
        assert selector["dimension_values"]["payment_indicator"] == "Yes"
        assert not any(
            f["variable"] == "uc_calibration_child_entitlement"
            for f in target["bindings"]["policyengine"]["filters"]
        )
        if target["target_id"].startswith("dwp.uc.households_children_"):
            assert selector["source_measure_id"] == "total_benefit_units"
            assert selector["dimension_values"]["child_entitlement"] == "all"
            assert target["value_operation"] == "monthly_window_average"
            assert target["period_match_policy"] == "source_window"
            assert "value_operands" not in target
        else:
            assert selector["source_measure_id"] == "benefit_units"
            assert target["value_operation"] == "monthly_window_sum_average"
            assert target["period_match_policy"] == "source_window"
            terms = [o["dimension_values"] for o in target["value_operands"]]
            assert all(
                set(term) == {"family_type", "payment_indicator", "child_entitlement"}
                for term in terms
            )
            assert {term["child_entitlement"] for term in terms} == {"No", "Yes"}
            assert len(terms) == (
                10 if target["target_id"] == "dwp.uc.households" else 2
            )
            families = selector["dimension_values"]["family_type"]
            if isinstance(families, str):
                families = [families]
            assert {
                (
                    term["family_type"],
                    term["payment_indicator"],
                    term["child_entitlement"],
                )
                for term in terms
            } == {
                (family, "Yes", entitlement)
                for family in families
                for entitlement in ("No", "Yes")
            }


def test_uc_payment_bands_share_administrative_family_but_keep_source_window() -> None:
    targets = [
        t
        for t in _load()["targets"]
        if t["target_id"].startswith("dwp.uc.payment_distribution_")
    ]
    assert len(targets) == 4
    for target in targets:
        assert target["measurement"]["source_months"] == [
            f"2025-{month:02}" for month in range(4, 13)
        ]
        assert (
            target["bindings"]["policyengine"]["filters"][0]["variable"]
            == "uc_calibration_administrative_family_type"
        )
        binding = target["bindings"]["policyengine"]
        # microcosm#1095: whole-pence bands, closed at GBP 2,500.00 a month.
        assert binding["band_semantics"] == "whole_pence_upper_closed"
        assert binding["band_upper_bound"] == 2500
        assert "band_upper_bound_inclusive" not in binding


def test_paid_joint_diagnostics_do_not_add_active_targets() -> None:
    targets = _load()["targets"]
    assert len(targets) == 680
    assert not any(
        f.get("variable") == "uc_calibration_child_entitlement"
        for target in targets
        for f in target["bindings"]["policyengine"].get("filters", [])
    )


def test_uc_gb_bindings_match_the_committed_source_geography_and_finite_bands():
    """Source K03000001 is GB; DWP £2400.01–2500 is not its £2500.01+ row."""
    resource = _load()
    references = json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath("target_references.json")
        .read_text()
    )["target_references"]
    gb_ids = {
        row["metadata"]["contract_target_id"]
        for row in references
        if row["metadata"]["contract_target_id"].startswith("dwp.uc.")
        and row["ledger_selector"]["geography_id"] == "K03000001"
    }
    # Y4's three people-by-age rows and B5's four conditionality-group rows
    # join the 35 benefit-unit rows.
    assert len(gb_ids) == 42
    for target_id in gb_ids:
        binding = _target_by_id(resource, target_id)["bindings"]["policyengine"]
        geographic = [
            condition
            for condition in binding["household_conditions"]
            if condition["variable"] == "region"
        ]
        assert len(geographic) == 1
        assert geographic[0]["entity"] == "household"
        assert geographic[0]["operator"] == "in"
        assert set(geographic[0]["value"]) == {
            "NORTH_EAST",
            "NORTH_WEST",
            "YORKSHIRE",
            "EAST_MIDLANDS",
            "WEST_MIDLANDS",
            "EAST_OF_ENGLAND",
            "LONDON",
            "SOUTH_EAST",
            "SOUTH_WEST",
            "WALES",
            "SCOTLAND",
        }
        assert geographic[0].get("map_to", "household") == binding.get(
            "from_entity", "household"
        )
        if target_id.startswith("dwp.uc.payment_distribution_"):
            assert binding["band_semantics"] == "whole_pence_upper_closed"
            assert binding["band_upper_bound"] == 2500
            assert binding["band_period_factor"] == 12
    # The omitted source top-coded row is not introduced or merged into a
    # finite reference by these measurement-only changes.
    payment = [
        row for row in references if row["name"].startswith("dwp/uc_payment_dist/")
    ]
    assert len(payment) == 100
    assert all(
        "or over"
        not in row["ledger_selector"]["dimension_values"]["monthly_award_amount_bands"]
        for row in payment
    )


def test_uk_population_cgt_contract_names_match_runtime_specs() -> None:
    resource = _load()

    cgt_metric_names = sorted(
        target["bindings"]["policyengine"]["metric_name"]
        for target in resource["targets"]
        if target["target_id"].startswith("hmrc.cgt.")
    )
    mapped = resource["registry_parity"]["mapped"]

    assert UK_CGT_TARGET_SPECS == ()
    assert cgt_metric_names == [
        "hmrc/capital_gains_band",
        "hmrc/capital_gains_by_age_band",
        "hmrc/capital_gains_by_region",
        "hmrc/capital_gains_by_taxable_income_band",
        "hmrc/capital_gains_total",
        "hmrc/cgt_badr_ir_qualifying_gains_by_band",
        "hmrc/cgt_badr_ir_taxpayers_by_band",
        "hmrc/cgt_liability",
        "hmrc/cgt_liability_by_age_band",
        "hmrc/cgt_residential_property_gains",
        "hmrc/cgt_residential_property_taxpayers",
        "hmrc/cgt_taxpayers",
        "hmrc/cgt_taxpayers_band",
        "hmrc/cgt_taxpayers_by_age_band",
        "hmrc/cgt_taxpayers_by_region",
        "hmrc/cgt_taxpayers_by_taxable_income_band",
    ]
    assert mapped["hmrc/capital_gains_total"] == "hmrc.cgt.gains_total"
    assert mapped["hmrc/cgt_taxpayers"] == "hmrc.cgt.taxpayers_total"
    # The eighteen incumbent banded names are mapped (microcosm#467), nine
    # per measure, onto the Table 2.1a fan-out targets.
    band_lowers = (
        12300,
        25000,
        50000,
        100000,
        250000,
        500000,
        1000000,
        2000000,
        5000000,
    )
    for lower in band_lowers:
        assert mapped[f"hmrc/cgt_taxpayers_band_{lower}"] == (
            "hmrc.cgt.taxpayers_by_gain_band"
        )
        assert mapped[f"hmrc/capital_gains_band_{lower}"] == (
            "hmrc.cgt.gains_by_gain_band"
        )
    excluded = resource["registry_parity"]["excluded"]
    assert not any("cgt" in name for name in excluded)
    region = _target_by_id(resource, "hmrc.cgt.taxpayers_by_region")
    assert region["value_operation"] == "scaled_by_ratio"
    assert [operand["role"] for operand in region["value_operands"]] == [
        "base",
        "numerator",
        "denominator",
    ]
    assert region["geography_levels"] == ["country", "region"]


def _target_by_id(resource: Mapping, target_id: str) -> Mapping:
    for target in resource["targets"]:
        if target["target_id"] == target_id:
            return target
    raise AssertionError(f"missing target {target_id!r}")


def _valid_dimension_values(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    if not value:
        return False
    for key, expected in value.items():
        if not isinstance(key, str) or not key:
            return False
        if _is_dimension_scalar(expected):
            continue
        if (
            isinstance(expected, list)
            and expected
            and all(_is_dimension_scalar(item) for item in expected)
        ):
            continue
        return False
    return True


def _is_dimension_scalar(value: object) -> bool:
    return isinstance(value, str | int | float | bool)


def test_household_composition_rows_bind_on_the_frs_relationships_column() -> None:
    # microcosm#791: the ten ONS Table 7 cells bind on one frame column whose
    # values are Chronicle's ons.household_type value ids, so each row's
    # condition value is its own selector dimension value and the ten cover
    # the declared domain exactly once.
    from microcosm.build.uk_runtime.frs_relationships import (
        CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS,
    )

    resource = _load()
    rows = [
        target
        for target in resource["targets"]
        if target["family"] == "ons_household_composition"
    ]
    assert len(rows) == 10
    seen = []
    for target in rows:
        binding = target["bindings"]["policyengine"]
        conditions = binding["household_conditions"]
        assert len(conditions) == 1, target["target_id"]
        (condition,) = conditions
        assert condition == {
            "variable": "ons_household_type",
            "operator": "==",
            "value": target["ledger_selector"]["dimension_values"]["household_type"],
        }, target["target_id"]
        assert "reduce" not in condition and "entity" not in condition
        assert binding["value_variable"] == "household_count"
        assert "microcosm#791" in binding["notes"], target["target_id"]
        # The partition is declared on the measurement too (microcosm#929):
        # the cross-grain operator groups contract rows by their exact
        # measurement signature, and an unfiltered household count would put
        # these ten cells in the same group as every other household total.
        assert target["measurement"] == {
            "entity": "household",
            "concept": "uk.household.count",
            "filters": [
                {
                    "concept": "uk.household.composition_type",
                    "equals": condition["value"],
                }
            ],
        }, target["target_id"]
        seen.append(condition["value"])
    assert seen == list(CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS)


def test_household_composition_cells_do_not_share_the_household_total_signature() -> (
    None
):
    # microcosm#929: with `control_grains = (country, region)` (microcosm#906)
    # every K02000001 row whose exact signature matches a lower-grain total is
    # a control for it. The ten composition cells used to carry the bare
    # `uk.household.count` signature and collided with the council-tax stock
    # totals ("two different control values at grain 'country'").
    from microcosm.build.cross_grain import _measurement_signature
    from microcosm.build.uk_runtime.ledger_targets import UK_CROSS_GRAIN_RULE

    resource = _load()
    by_id = {target["target_id"]: target for target in resource["targets"]}
    fields = UK_CROSS_GRAIN_RULE.signature_fields
    composition = {
        _measurement_signature(target, fields)
        for target in resource["targets"]
        if target["family"] == "ons_household_composition"
    }
    assert len(composition) == 10
    other_household_counts = [
        _measurement_signature(target, fields)
        for target in resource["targets"]
        if target["measurement"].get("concept") == "uk.household.count"
        and target["family"] != "ons_household_composition"
    ]
    assert other_household_counts, "the contract still carries household counts"
    assert composition.isdisjoint(other_household_counts)
    # The stock totals leave the group from their side too (#906 round 2):
    # each carries its nation's band list as a filter.
    for target_id, bands in (
        ("scotgov.council_tax_stock.total", list("ABCDEFGH")),
        ("mhclg.council_tax_stock.total", list("ABCDEFGH")),
        ("welshgov.council_tax_stock.total", list("ABCDEFGHI")),
    ):
        assert by_id[target_id]["measurement"]["filters"] == [
            {"concept": "uk.housing.council_tax_band", "operator": "in", "value": bands}
        ], target_id


def test_only_the_uc_award_bands_read_whole_pence() -> None:
    """microcosm#1095: the four UC payment families opt in to whole-pence,
    upper-closed bands; the other 32 banded bindings keep the half-open
    reading."""

    banded = {
        target["target_id"]: target["bindings"]["policyengine"]
        for target in _load()["targets"]
        if target["bindings"]["policyengine"].get("groupby_variable")
    }
    whole_pence = {
        target_id
        for target_id, binding in banded.items()
        if binding.get("band_semantics") == "whole_pence_upper_closed"
    }
    assert len(banded) == 36
    assert whole_pence == {
        f"dwp.uc.payment_distribution_{family}"
        for family in (
            "single",
            "lone_parent",
            "couple_no_children",
            "couple_with_children",
        )
    }
    assert not [
        target_id
        for target_id, binding in banded.items()
        if target_id not in whole_pence and "band_semantics" in binding
    ]


def test_every_hmrc_employment_income_row_reads_the_benefit_in_kind_term() -> None:
    """HMRC's employment income holds taxable benefits in kind, so every HMRC
    employment income row, amount or count, national or local, reads pay plus
    the company car benefits, never pay alone: a tape row carved to zero pay
    that keeps its car still counts (microcosm#1430, and the merge with
    microcosm#1428's Table 3.10 row in its third review)."""

    term = "employment_income_with_benefits_in_kind_annual"
    rows = {
        target["target_id"]: target["bindings"]["policyengine"]
        for target in _load()["targets"]
        if target["target_id"].startswith(
            ("hmrc.spi.employment_income.", "hmrc.employment_income.")
        )
    }
    assert {
        "hmrc.spi.employment_income.amount_by_total_income_band",
        "hmrc.spi.employment_income.count_by_total_income_band",
        "hmrc.employment_income.amount",
        "hmrc.employment_income.count",
    } <= set(rows)
    for target_id, binding in rows.items():
        read = [binding.get("value_variable"), binding.get("value_expression")]
        read += [entry.get("variable") for entry in binding.get("filters", ())]
        assert "employment_income_annual" not in read, target_id
        if binding.get("value_variable") == "person_count":
            assert {"variable": term, "operator": "!=", "value": 0} in binding[
                "filters"
            ], target_id
        else:
            assert binding.get("value_variable") == term, target_id
