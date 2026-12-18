"""The M2 UK firm target candidates: declarations only, none in the contract."""

from __future__ import annotations

import json
from dataclasses import asdict

from microcosm.build.uk_runtime.firm_generation import (
    UK_FIRM_TARGET_IDS,
    load_uk_firms_contract,
)
from microcosm.build.uk_runtime.firm_table import (
    UK_FIRM_POLICYENGINE_UK_INPUT_STATUS,
)
from microcosm.build.uk_runtime.firm_target_candidates import (
    FIXTURE_AVAILABLE,
    PENDING_LEDGER_SOURCE,
    UK_FIRM_TARGET_CANDIDATE_STATUSES,
    UK_FIRM_TARGET_CANDIDATES,
    uk_firm_target_candidates_feeding,
)
from test_support.microcosm_build.uk_firm_target_keys import carried_forbidden_keys
from test_support.paths import paths_for

SNAPSHOT = (
    paths_for("microcosm-build").tests
    / "fixtures"
    / "uk"
    / "policyengine_uk_firm_inputs.json"
)

#: The ONS UK Business 2025 tables Microcosm holds as fixtures.
_FIXTURE_TABLES = {"Table 8", "Table 13", "Table 15"}

#: The tables pending candidates name: ONS UK Business Table 3 (no regional
#: extract in Microcosm) and Corporation Tax statistics Table 12A.
_PENDING_TABLES = {"Table 3", "Table 12A"}

#: Every family that must declare at least one pending candidate.
_PENDING_FAMILIES = {
    "ons_uk_business",
    "dbt_bpe",
    "ons_abs",
    "hmrc_corporation_tax",
    "hmrc_capital_allowances",
    "hmrc_rd_tax_relief",
    "hmrc_paye_rti",
    "mhclg_nndr",
    "voa_non_domestic_rating",
}


def _snapshot_inputs() -> set[str]:
    return set(json.loads(SNAPSHOT.read_text(encoding="utf-8"))["firm_input_names"])


def test_candidates_are_value_free_and_hook_free() -> None:
    carried = carried_forbidden_keys(
        [asdict(candidate) for candidate in UK_FIRM_TARGET_CANDIDATES]
    )

    assert not carried, sorted(carried)


def test_candidate_ids_are_unique_and_outside_the_contract() -> None:
    ids = [candidate.target_id for candidate in UK_FIRM_TARGET_CANDIDATES]

    assert len(ids) == len(set(ids))
    assert set(ids).isdisjoint(UK_FIRM_TARGET_IDS.values())


def test_candidates_carry_no_ledger_record_set_id() -> None:
    assert all(
        candidate.ledger_record_set_id is None
        for candidate in UK_FIRM_TARGET_CANDIDATES
    )


def test_committed_contract_keeps_its_eight_targets() -> None:
    contract = load_uk_firms_contract()

    assert len(contract["targets"]) == 8
    assert [target["target_id"] for target in contract["targets"]] == list(
        UK_FIRM_TARGET_IDS.values()
    )


def test_candidates_feed_policyengine_uk_firm_inputs() -> None:
    inputs = _snapshot_inputs()

    for candidate in UK_FIRM_TARGET_CANDIDATES:
        assert candidate.feeds_inputs, candidate.target_id
        assert set(candidate.feeds_inputs) <= inputs, (
            candidate.target_id,
            sorted(set(candidate.feeds_inputs) - inputs),
        )


def test_candidate_statuses_families_and_fixture_tables() -> None:
    for candidate in UK_FIRM_TARGET_CANDIDATES:
        assert candidate.status in UK_FIRM_TARGET_CANDIDATE_STATUSES
        assert candidate.entity == "firm"
        assert candidate.publication
        assert candidate.concept.startswith(("uk.firm.", "uk.tax."))
        assert all(
            dimension.startswith(("uk.firm.", "uk.tax.", "uk.property."))
            for dimension in candidate.dimensions
        ), candidate.target_id
        assert candidate.target_id.startswith(f"{candidate.source_name}."), (
            candidate.target_id
        )
    fixture = [c for c in UK_FIRM_TARGET_CANDIDATES if c.status == FIXTURE_AVAILABLE]
    pending = [
        c for c in UK_FIRM_TARGET_CANDIDATES if c.status == PENDING_LEDGER_SOURCE
    ]

    assert {c.source_table for c in fixture} == _FIXTURE_TABLES
    assert all(c.family == "ons_uk_business" for c in fixture)
    assert {c.family for c in pending} == _PENDING_FAMILIES
    assert {c.source_table for c in pending} - {None} == _PENDING_TABLES


#: not_set policyengine-uk inputs that no candidate informs yet: no source is
#: declared for them.
_NOT_SET_WITHOUT_CANDIDATE = {
    # Class 1A, live music venue relief and the RDEC PAYE/NIC cap
    # (policyengine-uk d856de5a7).
    "firm_class_1a_benefits",
    # Welsh rates, the small profits rate exclusion and full expensing
    # (policyengine-uk 0d1c25010).
    "firm_capex_main_pool_new_for_leasing",
    "firm_disposal_proceeds_full_expensing",
    "firm_is_wales_higher_multiplier_excluded",
    "firm_is_wales_retail_property",
    "firm_small_profits_rate_excluded",
    "firm_is_live_music_venue",
    "firm_rd_staff_paye_nic",
    "firm_rdec_paye_nic_cap_supplied",
    "firm_relevant_paye_nic_liabilities",
    "firm_apprenticeship_levy_allowance_share",
    "firm_deductions_allowance_share",
    "firm_exempt_distributions",
    "firm_in_freeport",
    "firm_is_limited_cost_trader",
    "firm_reduced_rated_supplies",
    "firm_uses_flat_rate_scheme",
    "firm_zero_rated_class_1_earnings",
    "firm_zero_rated_supplies",
    # Bank surcharge allowance share (policyengine-uk 57a99a67a).
    "firm_bank_surcharge_allowance_share",
    # Pay-distribution and minimum-wage inputs (policyengine-uk ca037fad2).
    "firm_employees_above_auto_enrolment_upper_limit",
    "firm_employees_below_auto_enrolment_earnings_trigger",
    "firm_low_paid_hours",
    "firm_low_paid_paybill",
    "firm_paybill_above_auto_enrolment_upper_limit",
    "firm_paybill_below_auto_enrolment_earnings_trigger",
    # Added to policyengine-uk after 0d1c25010 (snapshot at b40cca0f4); no
    # candidate source yet.
    "firm_applies_partial_exemption_de_minimis",
    "firm_epl_profits",
    "firm_group_digital_services_revenues",
    "firm_group_relief_claimed",
    "firm_group_relief_for_carried_forward_losses_claimed",
    "firm_group_uk_digital_services_revenues",
    "firm_input_vat_attributable_to_exempt_supplies",
    "firm_input_vat_attributable_to_taxable_supplies",
    "firm_non_banking_group_relief_claimed",
    "firm_northern_ireland_district",
    "firm_off_payroll_deemed_payments",
    "firm_off_payroll_deemed_workers",
    "firm_plastic_packaging_tonnes_chargeable",
    "firm_psa_chargeable_earnings",
    "firm_psa_income_tax",
    "firm_relevant_ip_profits",
    "firm_rpd_profits",
    "firm_rpdt_allowance_share",
    "firm_sdil_litres_higher_rate",
    "firm_sdil_litres_lower_rate",
    "firm_termination_award_recipients",
    "firm_termination_awards",
    "firm_trading_loss_surrendered",
    "firm_uk_digital_services_revenues",
    # Added to policyengine-uk after b40cca0f4 (snapshot at 14babd3d8, the
    # firm stack head, step N0); no candidate source yet.
    "firm_aggregates_levy_tonnes",
    "firm_aia_transition_restricted_share",
    "firm_bank_levy_allowance_share",
    "firm_bank_levy_long_term_liabilities",
    "firm_bank_levy_short_term_liabilities",
    "firm_ccl_electricity_kwh",
    "firm_ccl_gas_kwh",
    "firm_ccl_lpg_kg",
    "firm_ccl_other_kg",
    "firm_connected_companies_rd_expenditure",
    "firm_connected_companies_total_relevant_expenditure",
    "firm_cps_coal_gj",
    "firm_cps_gas_kwh",
    "firm_cps_lpg_kg",
    "firm_creative_core_expenditure",
    "firm_creative_relief_type",
    "firm_creative_uk_core_expenditure",
    "firm_creative_uk_vfx_expenditure",
    "firm_egl_allowance_share",
    "firm_egl_receipts_before_allowance",
    "firm_excluded_from_flat_rate_scheme",
    "firm_flat_rate_capital_goods_input_vat",
    "firm_flat_rate_category",
    "firm_flat_rate_first_year_share",
    "firm_flat_rate_relevant_goods_expenditure",
    "firm_flat_rate_relevant_goods_supplied",
    "firm_flat_rate_scheme_continuing_member",
    "firm_has_climate_change_agreement",
    "firm_ipt_higher_rate_premiums",
    "firm_ipt_standard_rate_premiums",
    "firm_is_film_studio",
    "firm_landfill_tonnes_lower_rate",
    "firm_landfill_tonnes_standard_rate",
    "firm_largest_property_rateable_value",
    "firm_lpg_kg",
    "firm_main_rate_first_year_allowance_share_from_1_january",
    "firm_n_local_authorities",
    "firm_n_non_residential_purchases",
    "firm_natural_gas_kg",
    "firm_non_residential_consideration",
    "firm_non_residential_lease_npv",
    "firm_partners",
    "firm_petrol_diesel_litres",
    "firm_pillar_two_excess_profit",
    "firm_pillar_two_in_scope",
    "firm_rateable_value_march_2023",
    "firm_rateable_value_march_2026",
    "firm_rates_on_scottish_island",
    "firm_rates_relief_property_class",
    "firm_rd_in_ring_fence_trade",
    "firm_rebated_gas_oil_litres",
    "firm_retail_hospitality_leisure_cap_share",
    "firm_ring_fence_activated_allowance_brought_forward",
    "firm_ring_fence_financing_costs",
    "firm_ring_fence_investment_expenditure",
    "firm_ring_fence_profits",
    "firm_ring_fence_profits_supplied",
    "firm_ring_fence_relevant_income",
    "firm_ring_fence_unactivated_allowance_brought_forward",
    "firm_sba_first_year_use_share",
    "firm_sba_special_tax_site_cost_brought_forward",
    "firm_sba_special_tax_site_share",
    "firm_second_largest_property_rateable_value",
    "firm_special_tax_site",
    "firm_special_tax_site_employees",
    "firm_special_tax_site_paybill",
    "firm_special_tax_site_rates_relief_share",
    "firm_special_tax_site_special_rate_share",
    "firm_uk_ets_emissions",
    "firm_uk_ets_free_allocation",
}


def test_not_set_inputs_without_a_candidate_are_pinned() -> None:
    not_set = {
        name
        for name, status in UK_FIRM_POLICYENGINE_UK_INPUT_STATUS.items()
        if status == "not_set"
    }
    without = {name for name in not_set if not uk_firm_target_candidates_feeding(name)}

    assert without == _NOT_SET_WITHOUT_CANDIDATE


def test_candidates_feeding_names_the_candidates_for_an_input() -> None:
    feeding = uk_firm_target_candidates_feeding("firm_paybill")

    assert feeding
    assert all(
        "firm_paybill" in candidate.feeds_inputs
        for candidate in UK_FIRM_TARGET_CANDIDATES
        if candidate.target_id in feeding
    )
    assert uk_firm_target_candidates_feeding("not_a_firm_input") == ()
