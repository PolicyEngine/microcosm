"""Late uk-data target, anchor, and credibility-check parity register."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import date
from importlib.resources import files
from pathlib import Path
from typing import Any

from microcosm.build.uk_runtime.local_targets import load_uk_population_contract

UK_DATA_TARGET_PARITY_RESOURCE = "uk_data_target_parity.json"
UK_DATA_TARGET_PARITY_SCHEMA_VERSION = 1
UK_DATA_TARGET_INVENTORY_RESOURCE = "uk_data_target_inventory.json"
UK_DATA_TARGET_INVENTORY_SCHEMA_VERSION = 1
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")

_INVENTORY_PACKAGE = "policyengine_" + "uk_data"


def _inventory_id(path: str) -> str:
    return f"{_INVENTORY_PACKAGE}.{path.removesuffix('.py').replace('/', '.')}"


def _source(name: str) -> str:
    return _inventory_id(f"targets/sources/{name}.py")


def _test(name: str) -> str:
    return _inventory_id(f"tests/{name}.py")


UK_DATA_TARGET_INVENTORY_HELPER_EXEMPTIONS = frozenset(
    {
        _source("__init__"),
        _source("_common"),
        _source("_land"),
        _inventory_id("datasets/local_areas/constituencies/targets/__init__.py"),
    }
)

VALID_PARITY_STATUSES = frozenset(
    {
        "ported_national",
        "ported_local_declared",
        "ported_local_bound",
        "routed",
        "blocked_source",
        "reviewed_exclusion",
    }
)
PORTED_PARITY_STATUSES = frozenset(
    {"ported_national", "ported_local_declared", "ported_local_bound"}
)

_REFERENCE = {
    "incumbent_inventory": UK_DATA_TARGET_INVENTORY_RESOURCE,
    "incumbent_commit": "a43e8c5",
    "verified_on": "2026-10-16",
    "inventory_nature": (
        "A sha-stamped snapshot of the incumbent's target-bearing modules, "
        "re-extracted manually against a local checkout and committed. CI "
        "checks the parity concerns against the committed snapshot; the "
        "recorded per-file hashes are re-verified against a tree only by "
        "verify_uk_data_target_inventory_against_tree (env-gated test or by "
        "hand), so 'uk-data moved' is caught on re-extraction, not "
        "continuously."
    ),
    "governing_rule": (
        "Every late uk-data target family, dataset-level anchor, and credibility "
        "check has a Microcosm home or an explicit Chesterton fence."
    ),
    "issue_citation_rule": "Incumbent issues are cited as uk-data#NNN.",
}

_CONCERN_COVERS: dict[str, tuple[str, ...]] = {
    "national_obr_receipts": (_source("obr"),),
    "national_obr_national_insurance": (_source("obr"),),
    "national_obr_national_insurance_class_3": (_source("obr"),),
    "national_obr_council_tax": (_source("obr"),),
    "national_obr_welfare": (_source("obr"),),
    "national_tv_licence_and_policy_statics": (_source("obr"),),
    "national_hmrc_spi_income_bands": (_source("hmrc_spi"),),
    "national_hmrc_cgt_size_bands": (_source("hmrc_cgt"),),
    "national_hmrc_salary_sacrifice": (_source("hmrc_salary_sacrifice"),),
    "national_dwp_benefits_and_uc_caseloads": (_source("dwp"),),
    "national_dwp_housing_benefit_pension_age": (_source("dwp_housing_benefit"),),
    "national_dwp_housing_benefit_working_age": (_source("dwp_housing_benefit"),),
    "national_dwp_pension_credit": (_source("dwp_pension_credit"),),
    "national_ons_lfs_employment": (_source("ons_labour_market"),),
    "national_ons_demographics": (_source("ons_demographics"),),
    "national_ons_household_composition": (_source("ons_households"),),
    "national_ons_england_tenure": (_source("ons_tenure"),),
    "national_ons_savings_interest": (_source("ons_savings"),),
    "national_ons_public_sector_employment": (_source("ons_public_sector_employment"),),
    "local_ons_public_sector_employment": (_source("ons_public_sector_employment"),),
    "national_ons_land_values": (_source("ons_land_values"),),
    "regional_household_land_values": (_source("mhclg_regional_land"),),
    "national_council_tax_stock": (_source("voa_council_tax"),),
    "national_housing_rate_headcount_products": (_source("housing"),),
    "national_nts_vehicle_counts": (
        _source("nts_vehicles"),
        _test("test_vehicle_ownership"),
    ),
    "national_student_loans": (_source("slc"), _source("slc_repayments")),
    "national_scottish_child_payment": (_source("scottish_government"),),
    "local_council_tax_band_counts": (
        _source("la_council_tax"),
        _inventory_id("datasets/local_areas/local_authorities/loss.py"),
    ),
    "local_private_rent_pipr": (
        _source("local_la_extras"),
        _inventory_id("datasets/local_areas/local_authorities/loss.py"),
    ),
    "cross_grain_private_rent_scotland_brma": (_source("local_la_extras"),),
    "local_council_tax_net": (
        _source("local_la_extras"),
        _inventory_id("datasets/local_areas/local_authorities/loss.py"),
    ),
    "cross_grain_council_tax_stock_country_over_la": (
        _source("la_council_tax"),
        _source("voa_council_tax"),
    ),
    "cross_grain_council_tax_stock_england_region": (_source("voa_council_tax"),),
    "local_council_tax_band_d_rate": (_source("la_council_tax"),),
    "local_devolved_constituency_rent_anchors": (
        _inventory_id("datasets/local_areas/constituencies/devolved_housing.py"),
    ),
    "dataset_anchor_rail_subsidy": (
        _inventory_id("datasets/imputations/services/services.py"),
    ),
    "dataset_anchor_bus_subsidy_and_fares": (
        _inventory_id("datasets/imputations/services/services.py"),
        _inventory_id("datasets/imputations/consumption.py"),
    ),
    "dataset_anchor_dfe_education_spending": (
        _inventory_id("datasets/imputations/services/services.py"),
        _test("test_aggregates"),
    ),
    "dataset_anchor_vat_band_shares": (_inventory_id("datasets/imputations/vat.py"),),
    "credibility_population_fidelity": (
        _test("test_population"),
        _test("test_population_fidelity"),
    ),
    "credibility_aggregate_smokes": (_test("test_aggregates"),),
    "credibility_bus_fare_distribution": (_test("test_bus_fare_distribution"),),
    "credibility_nic_signal": (_test("test_obr_nic_signal"),),
    "credibility_public_sector_employment": (
        _test("test_public_sector_employment_target"),
    ),
    "credibility_regional_land_ordering": (_test("test_regional_land_value_targets"),),
    "credibility_local_council_tax_outliers": (
        _test("test_la_council_tax_targets"),
        _test("test_la_loss_council_tax"),
    ),
    "credibility_local_missing_source_mask": (_test("test_la_loss_missing_sources"),),
    "credibility_reform_impact_regression": (
        _inventory_id("tests/microsimulation/test_reform_impacts.py"),
    ),
    "credibility_registry_and_database_contracts": (
        _test("test_target_registry"),
        _test("test_target_db"),
        _test("test_publish_local_h5s"),
    ),
}


def _fence(origin: str, purpose: str, verdict_basis: str) -> dict[str, str]:
    return {
        "origin": origin,
        "purpose": purpose,
        "verdict_basis": verdict_basis,
    }


_CONCERN_DECLARATIONS: tuple[dict[str, Any], ...] = (
    {
        "concern_id": "national_obr_receipts",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/obr.py: OBR receipt rows; Microcosm uk/uk_population_targets.json: obr.income_tax, obr.vat, obr.fuel_duty, obr.capital_gains_tax, and obr.stamp_duty_land_tax.",
    },
    {
        "concern_id": "national_obr_national_insurance",
        "status": "ported_national",
        "classification": "red_line_national_family",
        "evidence": "uk-data at a43e8c5 targets/sources/obr.py:366 (_parse_nics); Microcosm target ids obr.ni_employee, obr.ni_employer, and obr.ni_self_employed; OBR's cash total obr.ni is a diagnostic on obr.ni_employee (microcosm#1095).",
    },
    {
        "concern_id": "national_obr_national_insurance_class_3",
        "status": "reviewed_exclusion",
        "classification": "not_modeled",
        "reason": "The incumbent deliberately skipped Class 3 and no Microcosm dataset path exists.",
        "evidence": "uk-data at a43e8c5 targets/sources/obr.py:420-427 (the Class 3 note in _parse_nics) and uk-data#88.",
        "fence": _fence(
            "uk-data skipped the Class 3 OBR row pending uk-data#88.",
            "Avoid pretending voluntary Class 3 contributions are represented by another NIC variable.",
            "Keep the omission explicit until the country model exposes a source-faithful Class 3 path.",
        ),
    },
    {
        "concern_id": "national_obr_council_tax",
        "status": "ported_national",
        "classification": "red_line_national_family",
        "evidence": "uk-data at a43e8c5 targets/sources/obr.py:302 (_parse_council_tax); Microcosm target ids obr.council_tax (OBR table 4.1 row 15, England, Scotland and Wales receipts over Great Britain's households, microcosm#1095) and country legs obr.council_tax_{england,scotland,wales}.",
    },
    {
        "concern_id": "national_obr_welfare",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data at a43e8c5 targets/sources/obr.py:502 (_parse_welfare) welfare rows; Microcosm uk_population_targets.json OBR benefit-spending targets. Since uk-data a43e8c5 the Housing Benefit and Pension Credit lines come from DWP's benefit expenditure and caseload tables (targets/sources/dwp_housing_benefit.py, uk-data#490; dwp_pension_credit.py, uk-data#510) and Universal Credit is one Great Britain total (uk-data#530).",
    },
    {
        "concern_id": "national_tv_licence_and_policy_statics",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data at a43e8c5 targets/sources/obr.py:620 (_parse_tv_licence) and 668-684 (the private-school and salary-sacrifice static rows before get_targets); Microcosm uk_population_targets.json tv_licence, private-school, and salary-sacrifice target rows.",
    },
    {
        "concern_id": "national_hmrc_spi_income_bands",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data at a43e8c5 targets/sources/hmrc_spi.py:229 (get_targets); Microcosm HMRC SPI amount/count-by-total-income-band targets and replay fences.",
    },
    {
        "concern_id": "national_hmrc_cgt_size_bands",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data at a43e8c5 targets/sources/hmrc_cgt.py:196 (_band_targets); Microcosm hmrc_cgt_conditioning_facts.json (vendored HMRC Table 2.1a 2024-25 rows read by the donor stage and the amounts redraw) and uk_population_targets.json CGT rows.",
    },
    {
        "concern_id": "national_hmrc_salary_sacrifice",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/hmrc_salary_sacrifice.py; Microcosm hmrc.salary_sacrifice target rows.",
    },
    {
        "concern_id": "national_dwp_benefits_and_uc_caseloads",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/dwp.py, including post-ebf733c uk-data#458 UC claimant-by-children, family-type, and two-child-limit caseload rows; Microcosm DWP target rows in uk_population_targets.json.",
    },
    {
        "concern_id": "national_dwp_housing_benefit_pension_age",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/dwp_housing_benefit.py (uk-data#490): Housing Benefit spending and claims over Pension Credit qualifying age, Great Britain, from DWP's benefit expenditure and caseload tables (Spring 2026); Microcosm binds the same DWP line as dwp.hb.amount_pension_age and the pension-age caseloads dwp.hb.households_pension_age (all tenures, social and private rented) from Stat-Xplore. The age split differs: uk-data counts a unit as pension-age when the claimant or partner has reached State Pension age and neither is on Universal Credit, Income Support, income-based Jobseeker's Allowance or income-related Employment and Support Allowance (the pension-age regulations, which policyengine-uk 2.132.6 encodes as housing_benefit_pension_age_regulations_apply), while Microcosm's four rows filter on eldest_adult_age >= 66 alone, a variable policyengine-uk marks deprecated, so a unit on one of those benefits falls in Microcosm's pension-age rows. Re-binding on the regulations variable goes with microcosm#867.",
    },
    {
        "concern_id": "national_dwp_housing_benefit_working_age",
        "status": "routed",
        "classification": "adjudication_pending",
        "reason": "uk-data binds working-age Housing Benefit net of supported and temporary accommodation, which neither the frame nor policyengine-uk carries; Microcosm holds working-age Housing Benefit out of the objective while microcosm#867 decides how the accommodation part is declared.",
        "evidence": "uk-data targets/sources/dwp_housing_benefit.py (uk-data#490; policyengine-uk#1911 for the unmodelled accommodation); Microcosm obr.housing_benefit and the all-age dwp.hb.households rows are measure exclusions tracking microcosm#867.",
        "fence": _fence(
            "uk-data split DWP's Housing Benefit line by age and netted supported and temporary accommodation out of the working-age part.",
            "Anchor working-age Housing Benefit without asking the frame for claims it cannot hold.",
            "Never bind the full working-age line; route with microcosm#867, which decides whether the accommodation part is a declared reconciliation.",
        ),
    },
    {
        "concern_id": "national_dwp_pension_credit",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/dwp_pension_credit.py (uk-data#510): Pension Credit spending and claims, Great Britain, from DWP's benefit expenditure and caseload tables (Spring 2026), replacing OBR table 4.9's same GB series; Microcosm binds obr.pension_credit (stamped Great Britain since microcosm#1300) and dwp.pension_credit.benefit_units with its type, couple and age splits, beside dfc_ni.pension_credit.benefit_units for Northern Ireland.",
    },
    {
        "concern_id": "national_ons_lfs_employment",
        "status": "blocked_source",
        "classification": "awaiting_facts",
        "reason": "The pinned Chronicle feed carries no ONS Labour Force Survey employment series (MGRN employees, MGRQ self-employed).",
        "evidence": "uk-data targets/sources/ons_labour_market.py (uk-data#529): LFS employees and self-employed, UK, four-quarter averages, bound on the FRS employment_status; no Chronicle ONS labour-market package. The same change made the local employment-income count validation-only (local_contract.hmrc.employment_income.count).",
        "fence": _fence(
            "uk-data tied the counts of employees and the self-employed to the LFS because HMRC's annual counts of employment-income taxpayers include part-year earners.",
            "Anchor the stock of employed people at a point in time, not only annual taxpayer counts.",
            "Request the LFS series from Chronicle before any binding; do not derive an employment control from HMRC taxpayer counts.",
        ),
    },
    {
        "concern_id": "national_ons_demographics",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/ons_demographics.py; Microcosm ONS population targets in uk_population_targets.json.",
    },
    {
        "concern_id": "national_ons_household_composition",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": (
            "uk-data targets/sources/ons_households.py; Microcosm ten-row "
            "ons.household_composition partition and UK_CROSS_GRAIN_BRIDGES "
            "declaration. Since microcosm#791 the ten cells bind on the "
            "frs_relationships stage's household.ons_household_type column "
            "(FRS household grid, ONS family definitions) rather than on the "
            "uk-data compute/households.py benefit-unit proxies, and the "
            "partition bridge to ons.census.households is bound."
        ),
    },
    {
        "concern_id": "national_ons_england_tenure",
        "status": "routed",
        "classification": "national_grain_follow_up",
        "reason": "The incumbent England-national tenure controls are not part of the current national contract; local tenure is declared separately.",
        "evidence": "uk-data at a43e8c5 targets/sources/ons_tenure.py:69 (get_targets); Microcosm local ons.tenure.* contract rows.",
        "fence": _fence(
            "uk-data calibrated five England tenure controls.",
            "Preserve an England-level representation check independently of the local Census tenure surface.",
            "Route to the national target workstream; do not synthesize an England total from local cells.",
        ),
    },
    {
        "concern_id": "national_ons_savings_interest",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/ons_savings.py; Microcosm savings-interest target translation in uk_runtime/ledger_targets.py.",
    },
    {
        "concern_id": "national_ons_public_sector_employment",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/ons_public_sector_employment.py; Microcosm target id ons.public_sector_employment.",
    },
    {
        "concern_id": "local_ons_public_sector_employment",
        "status": "routed",
        "classification": "awaiting_facts",
        "reason": "No pinned local-grain PSE facts are available.",
        "evidence": "Microcosm local_validation_levels.json regional PSE placeholder; Chronicle fact request required.",
        "fence": _fence(
            "uk-data carried only the national PSE control and a credibility test.",
            "Do not infer regional employment from the national total.",
            "Retain a report-only placeholder until Chronicle supplies regional facts.",
        ),
    },
    {
        "concern_id": "national_ons_land_values",
        "status": "ported_national",
        "classification": "red_line_national_family",
        "evidence": "uk-data targets/sources/ons_land_values.py and _land.py; Microcosm target ids ons.land.{land_value,household_land_value,corporate_land_value}, all three measure exclusions tracking microcosm#1521: ons.land.land_value and ons.land.corporate_land_value since the #931 move, ons.land.household_land_value since María's ruling of 2026-12-15.",
    },
    {
        "concern_id": "regional_household_land_values",
        "status": "routed",
        "classification": "adjudication_pending",
        "reason": "The incumbent uses a uniform national land-to-property ratio; uk-data#357 per-region ratios never merged and Chronicle#205 WAS R8 facts are pending.",
        "evidence": "uk-data targets/sources/mhclg_regional_land.py and storage/regional_land_values.csv; adjudication A5.",
        "fence": _fence(
            "uk-data calibrated 11 GB regional household-land rows using a uniform ratio.",
            "Guard regional ordering without presenting a national scalar as region-specific evidence.",
            "Await A5 and Chronicle#205; property_wealth_intensity is currently national and the target alone cannot move regional intensity.",
        ),
    },
    {
        "concern_id": "national_council_tax_stock",
        "status": "ported_national",
        "classification": "red_line_national_family",
        "evidence": "uk-data at a43e8c5 targets/sources/voa_council_tax.py:235,275; Microcosm mhclg.council_tax_stock.* (England, composed from the MHCLG taxbase authority rows per region), welshgov.council_tax_stock.* and scotgov.council_tax_stock.* targets on the councils' taxbase basis (microcosm#929).",
    },
    {
        "concern_id": "national_housing_rate_headcount_products",
        "status": "blocked_source",
        "classification": "source_unpinned",
        "reason": "The mortgage/rent product source is not pinned.",
        "evidence": "uk-data targets/sources/housing.py; housing/total_mortgage cites uk-data#453.",
        "fence": _fence(
            "uk-data multiplied three housing rates by headcounts.",
            "Prevent an unpinned derived product from becoming a calibration control.",
            "Block until the underlying rate and population sources are pinned and their universes reconciled.",
        ),
    },
    {
        "concern_id": "national_nts_vehicle_counts",
        "status": "routed",
        "classification": "national_grain_follow_up",
        "reason": "The three NTS vehicle controls have no current national contract analog.",
        "evidence": "uk-data targets/sources/nts_vehicles.py; route to the transport workstream.",
        "fence": _fence(
            "uk-data calibrated household vehicle-count controls from NTS.",
            "Preserve the vehicle-distribution anchor.",
            "Route to the national transport surface; no local allocation is authorized.",
        ),
    },
    {
        "concern_id": "national_student_loans",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/slc.py and slc_repayments.py; Microcosm slc.* target rows and slc_liable_stocks.json.",
    },
    {
        "concern_id": "national_scottish_child_payment",
        "status": "ported_national",
        "classification": "national_registry_family",
        "evidence": "uk-data targets/sources/scottish_government.py; Microcosm Scottish Child Payment contract row.",
    },
    {
        "concern_id": "local_council_tax_band_counts",
        "status": "ported_local_declared",
        "classification": "local_registry_family",
        "evidence": "uk-data at a43e8c5 targets/sources/la_council_tax.py and datasets/local_areas/local_authorities/loss.py:251-300; Microcosm council_tax/band_a..i contract rows (mhclg, welshgov and scotgov by_area families) bind 2,511 authority cells on the taxbase basis with the 296 English band-H cells and Shetland's band-H cell signed deferred (microcosm#929).",
    },
    {
        "concern_id": "local_private_rent_pipr",
        "status": "ported_local_declared",
        "classification": "local_registry_family",
        "evidence": "Microcosm ons.rent.private_rent binds 316 local-authority cells at 12 x the calendar-2025 PIPR mean x the reconciled private renters (PIPR's July 2026 edition, the record set the selector resolves in the pinned feed); 45 cells stay signed deferred: 32 Scottish LAs have BRMA-only facts, which bind at BRMA grain (ons.rent.private_rent_brma, microcosm#1090), 11 NI LAs are absent and 2 English LAs are not published.",
    },
    {
        "concern_id": "cross_grain_private_rent_scotland_brma",
        "status": "ported_local_declared",
        "classification": "local_registry_family",
        "evidence": "Microcosm ons.rent.private_rent_brma binds PIPR's 18 Scottish BRMA rows at their own grain (statistical_scope, microcosm#1090, #1262): each row is 12 x the calendar-2025 mean x the BRMA's private renters, the councils' reconciled private renters in Census 2022's council shares of each BRMA's renters (uk/scotland_brma_la_overlap.json, UV404 by output area), and the model side sums each Scottish household's rent by the BRMA of its assigned output area. No BRMA average is allocated over councils: the 32 Scottish council cells stay signed deferred, councils having no published rent.",
    },
    {
        "concern_id": "local_council_tax_net",
        "status": "blocked_source",
        "classification": "awaiting_facts",
        "reason": "The pinned feed has no comparable 2025 local-authority council-tax net series across the 361-area roster.",
        "evidence": "Pinned feed contains country totals and partial/local later-vintage budget series, but no uk.local_geography 2025 LA net record-set spec; needs Chronicle.",
        "fence": _fence(
            "uk-data wired housing/council_tax_net for 318 local authorities.",
            "Anchor net council-tax liability after reductions at LA grain.",
            "Do not combine unlike country totals, 2026 Welsh budgets, or gross dwelling stock; await a comparable pinned LA series.",
        ),
    },
    {
        "concern_id": "cross_grain_council_tax_stock_country_over_la",
        "status": "ported_local_declared",
        "classification": "cross_grain_rule",
        "evidence": "Local mhclg/welshgov/scotgov council_tax_stock.by_area.band_* measurement signatures exactly match the national band-count signatures; apply_uk_cross_grain_reconciliation uses UK_CROSS_GRAIN_RULE so a bound country control rescales LA values.",
    },
    {
        "concern_id": "cross_grain_council_tax_stock_england_region",
        "status": "ported_national",
        "classification": "cross_grain_rule",
        "reason": "The English council-tax taxbase rows (MHCLG CTB, microcosm#929) fan out over the nine English regions and sit at the region grain of the cross-grain rule (country > nation > region > constituency > la); each region is its own leg, so the LA solve reconciles to its region's composed control rather than to a single England row (microcosm#905).",
        "evidence": "mhclg.council_tax_stock.band_* references mhclg.council_tax_stock.band_*@E12000001..E12000009, each composed from its authorities' MHCLG taxbase rows (microcosm#929); UK_CROSS_GRAIN_RULE declares control_grains (country, region), so the English region rows and the Scottish CTAXBASE country row share the band signature group and each authority takes its nearest covering control (test_uk_ledger_targets::test_voa_region_controls_and_the_scottish_country_control_share_the_surface); parent_geography_legs maps every E12 code to itself; English legs come from the run ladder or the crosswalk's region_code_by_area.",
    },
    {
        "concern_id": "local_council_tax_band_d_rate",
        "status": "reviewed_exclusion",
        "classification": "non_linear",
        "reason": "Band D currency amounts are per-rate, not additive household controls. So are the eight per-band amounts, band_A_amount to band_H_amount, that uk-data#482 (open, so not in the a43e8c5 inventory) adds to storage/la_council_tax.csv: each English authority's 2026-27 amount for one band (MHCLG Table 9, England only), its Band D amount times the band's statutory ratio. None of the eight is to be ported as a target either.",
        "evidence": "uk-data targets/sources/la_council_tax.py module doctrine; no Microcosm contract row.",
        "fence": _fence(
            "uk-data emitted each authority's Band D amount as a registry target but never as a column of the additive LA loss; Band D entered that loss only as the multiplier in England's housing/council_tax_net proxy (MHCLG taxbase after support times Band D).",
            "Avoid treating a rate as an additive target.",
            "Keep excluded until a rate-aware non-linear objective exists.",
        ),
    },
    {
        "concern_id": "local_devolved_constituency_rent_anchors",
        "status": "reviewed_exclusion",
        "classification": "fabricated_allocation",
        "reason": "The incumbent allocated country totals across constituencies by population share; Microcosm doctrine forbids fabricated local targets.",
        "evidence": "uk-data datasets/local_areas/constituencies/devolved_housing.py; uk-data#316 and uk-data#206.",
        "fence": _fence(
            "uk-data created Wales and Scotland constituency rent anchors from hardcoded country totals.",
            "Provide a smooth constraint where no constituency facts existed.",
            "Do not rebuild: compile-time signed absence is preferred to population-share fabrication.",
        ),
    },
    {
        "concern_id": "dataset_anchor_rail_subsidy",
        "status": "routed",
        "classification": "imputation_anchor",
        "reason": "The £21.6bn rail anchor belongs to WS-E/F (#148), not the local target solve.",
        "evidence": "uk-data at a43e8c5 datasets/imputations/services/services.py:18; Chronicle transport facts landed in #200/#202.",
        "fence": _fence(
            "uk-data rescaled rail_usage to a national subsidy total.",
            "Anchor the imputed service-consumption mass.",
            "Route to WS-E/F (#148); do not recast it as a local calibration target.",
        ),
    },
    {
        "concern_id": "dataset_anchor_bus_subsidy_and_fares",
        "status": "routed",
        "classification": "imputation_anchor",
        "reason": "BUS05 subsidy/fare totals are consumed by the #789 rows; the NTS0705 quintile gradient remains routed to WS-E/F (#148).",
        "evidence": "uk-data at a43e8c5 datasets/imputations/services/services.py:33 and datasets/imputations/consumption.py:790,830; Chronicle#200/#202.",
        "fence": _fence(
            "uk-data post-imputation-rescaled bus subsidy and fares, including London share and quintile rates.",
            "Preserve service-consumption totals and distribution.",
            "Route to WS-E/F (#148), using landed DfT facts; never allocate the national total over local areas.",
        ),
    },
    {
        "concern_id": "dataset_anchor_dfe_education_spending",
        "status": "reviewed_exclusion",
        "classification": "untargeted_both_sides",
        "reason": "Education spending was imputed but its aggregate test was commented out; corrected post-ebf733c DfE entitlement data from uk-data#474 remains input-side.",
        "evidence": "uk-data at a43e8c5 datasets/imputations/services/services.py:137-148 (the dfe_education_spending imputation) and tests/test_aggregates.py:5 (its commented-out aggregate); uk-data#199 and uk-data#474.",
        "fence": _fence(
            "uk-data imputed DfE education spending without an active calibration target.",
            "Retain the imputed input while avoiding an unsupported aggregate claim.",
            "No target fence to rebuild; keep the corrected DfE entitlement data on the input side until an official aggregate is declared.",
        ),
    },
    {
        "concern_id": "dataset_anchor_vat_band_shares",
        "status": "routed",
        "classification": "imputation_side",
        "reason": "VAT band shares are imputation-side; only the OBR VAT receipts total is a calibration target.",
        "evidence": "uk-data datasets/imputations/vat.py and uk-data#241; Microcosm target id obr.vat.",
        "fence": _fence(
            "uk-data imputed VAT categories from the ETB and calibrated only aggregate receipts.",
            "Preserve category composition without presenting it as administrative calibration evidence.",
            "Keep the band shares in the imputation lane and the compiled OBR receipts total in calibration.",
        ),
    },
    {
        "concern_id": "credibility_population_fidelity",
        "status": "routed",
        "classification": "validation_check",
        "reason": "Population fidelity is a release validation concern, not another calibration target.",
        "evidence": "uk-data population fidelity test (69.5m ±4%); Microcosm release/gate validation lane.",
        "fence": _fence(
            "uk-data aggregate test.",
            "Detect gross population-scale drift.",
            "Retain as a validation check in the gate workstream, outside this target-activation PR.",
        ),
    },
    {
        "concern_id": "credibility_aggregate_smokes",
        "status": "routed",
        "classification": "validation_check",
        "reason": "NHS/rail/bus ±70% smokes belong to report-only validation.",
        "evidence": "uk-data aggregate smoke tests; DfE and bus-fare checks were commented out.",
        "fence": _fence(
            "uk-data aggregate tests.",
            "Catch order-of-magnitude imputation failures.",
            "Route to the credibility-gate workstream; do not bind the validation totals.",
        ),
    },
    {
        "concern_id": "credibility_bus_fare_distribution",
        "status": "routed",
        "classification": "validation_check",
        "reason": "Bus total and London-share checks follow the WS-E/F transport anchors.",
        "evidence": "uk-data bus fare distribution test; Chronicle#200/#202.",
        "fence": _fence(
            "uk-data consumption test.",
            "Protect the bus-fare total and London share.",
            "Route with the transport imputation anchors to #148.",
        ),
    },
    {
        "concern_id": "credibility_nic_signal",
        "status": "routed",
        "classification": "validation_check",
        "reason": "Non-zero variation per active NIC target is a validation invariant over the ported national family.",
        "evidence": "uk-data OBR NIC signal test; Microcosm obr.ni* target rows.",
        "fence": _fence(
            "uk-data target credibility test.",
            "Catch inert NIC target columns.",
            "Route to national target-materialization validation; the targets themselves are ported.",
        ),
    },
    {
        "concern_id": "credibility_public_sector_employment",
        "status": "routed",
        "classification": "validation_check",
        "reason": "The incumbent's 50% simulated / 20% target sanity check validates the ported PSE target.",
        "evidence": "uk-data public-sector-employment aggregate test; Microcosm ons.public_sector_employment.",
        "fence": _fence(
            "uk-data aggregate test documented the FRS overcount.",
            "Expose PSE universe/model mismatch.",
            "Route to post-solve validation; do not alter the pinned target value.",
        ),
    },
    {
        "concern_id": "credibility_regional_land_ordering",
        "status": "routed",
        "classification": "validation_check",
        "reason": "Regional sum/order checks depend on the unresolved regional-land A5 decision.",
        "evidence": "uk-data regional-land tests; uk-data#357 and Chronicle#205.",
        "fence": _fence(
            "uk-data regional land validation tests.",
            "Guard the London-highest and London/NE relationship.",
            "Route with A5; do not validate a regional surface that is not yet evidenced.",
        ),
    },
    {
        "concern_id": "credibility_local_council_tax_outliers",
        "status": "ported_local_declared",
        "classification": "compile_contract",
        "evidence": "uk-data LA council-tax outlier test and uk-data#371 guard band-count/rate joins such as the Scilly 2000x leak. Microcosm binds dwelling counts by band, never a Band D amount, and compiles each authority's cells from that authority's own taxbase row with no fallback join; a cell with no fact is a signed deferral, and the Isles of Scilly and the City of London stand under the local-authority support floor. The release-blocking uk_ledger_compile_parity_local_incumbent_2025 preflight pins every compiled council-tax cell's ledger value (microcosm#929, microcosm#1278).",
    },
    {
        "concern_id": "credibility_local_missing_source_mask",
        "status": "ported_local_declared",
        "classification": "compile_contract",
        "evidence": "uk-data finite/NaN missing-source test; Microcosm AreaSignedDeferral compiler, stale-deferral refusal, and finite-target solve surface.",
    },
    {
        "concern_id": "credibility_reform_impact_regression",
        "status": "routed",
        "classification": "validation_check",
        "reason": "The £0.1bn reform-impact suite belongs to microcosm#365, not the target contract.",
        "evidence": "uk-data reform-impact regression tests; microcosm#365.",
        "fence": _fence(
            "uk-data regression suite.",
            "Detect economically material end-to-end drift.",
            "Route to microcosm#365; target activation must not tune inputs to this outcome test.",
        ),
    },
    {
        "concern_id": "credibility_registry_and_database_contracts",
        "status": "routed",
        "classification": "validation_check",
        "reason": "Registry/database and local-H5 publication contracts are superseded by Microcosm spec and artifact gates.",
        "evidence": "uk-data registry/db tests and publish_local_h5s.py::validate_local_h5s; Microcosm country-package and release gates.",
        "fence": _fence(
            "uk-data packaging tests.",
            "Prevent malformed target registries and local artifacts.",
            "Use Microcosm country-spec/load and release gates rather than porting the retired H5 publisher.",
        ),
    },
)

_CONCERNS: tuple[dict[str, Any], ...] = tuple(
    {**row, "covers": _CONCERN_COVERS[str(row["concern_id"])]}
    for row in _CONCERN_DECLARATIONS
)


def _local_contract_covers(target_id: str, levels: tuple[str, ...]) -> tuple[str, ...]:
    covers: set[str] = set()
    if "constituency" in levels:
        covers.add(_inventory_id("datasets/local_areas/constituencies/loss.py"))
    if "local_authority" in levels:
        covers.add(_inventory_id("datasets/local_areas/local_authorities/loss.py"))

    # The incumbent shipped one producer script per grain; a row bound at a
    # grain covers that grain's script, so neither twin can go uncovered.
    grains = tuple(
        grain
        for grain, level in (
            ("constituencies", "constituency"),
            ("local_authorities", "local_authority"),
        )
        if level in levels
    )
    if target_id.startswith("hmrc."):
        covers.add(_source("local_income"))
        for grain in grains:
            covers.update(
                {
                    _inventory_id(
                        f"datasets/local_areas/{grain}/targets/"
                        "create_employment_incomes.py"
                    ),
                    _inventory_id(
                        f"datasets/local_areas/{grain}/targets/create_total_incomes.py"
                    ),
                }
            )
    elif target_id.startswith("ons.age."):
        covers.add(_source("local_age"))
        for grain in grains:
            covers.add(
                _inventory_id(
                    f"datasets/local_areas/{grain}/targets/"
                    "fill_missing_age_demographics.py"
                )
            )
    elif target_id.startswith("dwp.uc."):
        covers.add(_source("local_uc"))
    elif target_id.startswith(("ons.equiv_", "ons.tenure.", "ons.rent.")):
        covers.add(_source("local_la_extras"))
    elif target_id.startswith(
        (
            "mhclg.council_tax_stock.by_area.",
            "welshgov.council_tax_stock.by_area.",
            "scotgov.council_tax_stock.by_area.",
        )
    ):
        covers.add(_source("la_council_tax"))
    return tuple(sorted(covers))


def _incumbent_path(inventory_id: str) -> str:
    prefix = f"{_INVENTORY_PACKAGE}."
    if not inventory_id.startswith(prefix):
        raise ValueError(f"invalid incumbent inventory id {inventory_id!r}.")
    return inventory_id.removeprefix(prefix).replace(".", "/") + ".py"


#: Notes on local contract rows whose incumbent treatment changed outside the
#: inventory's fixed scope.
_LOCAL_CONTRACT_NOTES: dict[str, str] = {
    "hmrc.employment_income.count": (
        " Since uk-data#529 the incumbent's local calibration logs this count "
        "but does not train on it (datasets/create_datasets.py "
        "VALIDATION_ONLY_LOCAL_TARGETS, outside the inventory's scope): HMRC's "
        "annual counts include part-year earners the FRS records as out of "
        "work. Microcosm still binds it under the hmrc_spi_frame_model_proxy "
        "fence; whether to follow is a ruling owed on microcosm#1095."
    ),
}


def _local_contract_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in load_uk_population_contract().get("targets", ()):
        levels = tuple(target.get("geography_levels", ()))
        if not {"constituency", "local_authority"}.intersection(levels):
            continue
        target_id = str(target["target_id"])
        covers = _local_contract_covers(target_id, levels)
        paths = ", ".join(f"uk-data {_incumbent_path(item)}" for item in covers)
        rows.append(
            {
                "concern_id": f"local_contract.{target_id}",
                "status": "ported_local_declared",
                "classification": "red_line_local_contract_target",
                "covers": covers,
                "evidence": (
                    "Microcosm uk/uk_population_targets.json target "
                    f"{target_id}; {UK_DATA_TARGET_INVENTORY_RESOURCE} pins "
                    f"the incumbent paths {paths}."
                    + _LOCAL_CONTRACT_NOTES.get(target_id, "")
                ),
            }
        )
    return rows


def build_uk_data_target_parity() -> dict[str, Any]:
    """Build the canonical parity register from declarations and live targets."""

    rows = [copy.deepcopy(row) for row in _CONCERNS]
    rows.extend(_local_contract_rows())
    rows.sort(key=lambda row: str(row["concern_id"]))
    _validate_rows(rows)
    return {
        "schema_version": UK_DATA_TARGET_PARITY_SCHEMA_VERSION,
        "register_kind": "uk_data_target_parity",
        "reference": copy.deepcopy(_REFERENCE),
        "status_definitions": {
            "ported_national": "Represented on the Microcosm national target surface.",
            "ported_local_declared": "Declared and compile-accounted on the local contract; solve binding still requires adjudication.",
            "ported_local_bound": "Declared, compiled, and admitted to the local solve.",
            "routed": "Owned by another named workstream or report-only validation lane.",
            "blocked_source": "Cannot proceed without pinned source evidence.",
            "reviewed_exclusion": "Deliberately not ported after review, with a complete fence.",
        },
        "concerns": rows,
    }


def _validate_rows(rows: list[dict[str, Any]]) -> None:
    ids = [str(row.get("concern_id", "")) for row in rows]
    if any(not concern_id for concern_id in ids):
        raise ValueError("UK data-target parity rows require concern_id.")
    duplicates = sorted({value for value in ids if ids.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate UK data-target parity concern(s): {duplicates}.")
    for row in rows:
        status = str(row.get("status", ""))
        if status not in VALID_PARITY_STATUSES:
            raise ValueError(
                f"parity concern {row['concern_id']!r} has invalid status {status!r}."
            )
        for key in ("classification", "evidence"):
            if not str(row.get(key, "")):
                raise ValueError(
                    f"parity concern {row['concern_id']!r} requires {key}."
                )
        covers = row.get("covers")
        if (
            not isinstance(covers, (list, tuple))
            or not covers
            or any(
                not isinstance(inventory_id, str) or not inventory_id
                for inventory_id in covers
            )
        ):
            raise ValueError(
                f"parity concern {row['concern_id']!r} requires at least one "
                "inventory covers id."
            )
        if status not in PORTED_PARITY_STATUSES:
            if not str(row.get("reason", "")):
                raise ValueError(
                    f"non-ported parity concern {row['concern_id']!r} requires reason."
                )
            fence = row.get("fence")
            if not isinstance(fence, dict) or any(
                not str(fence.get(key, ""))
                for key in ("origin", "purpose", "verdict_basis")
            ):
                raise ValueError(
                    f"non-ported parity concern {row['concern_id']!r} requires a complete fence."
                )


def committed_uk_data_target_parity_path() -> Path:
    return Path(
        str(files("microcosm.build.uk").joinpath(UK_DATA_TARGET_PARITY_RESOURCE))
    )


def committed_uk_data_target_inventory_path() -> Path:
    return Path(
        str(files("microcosm.build.uk").joinpath(UK_DATA_TARGET_INVENTORY_RESOURCE))
    )


def _load_uk_data_target_inventory(
    path: str | Path | None = None,
) -> dict[str, Any]:
    source = committed_uk_data_target_inventory_path() if path is None else Path(path)
    inventory = json.loads(source.read_text(encoding="utf-8"))
    if inventory.get("schema_version") != UK_DATA_TARGET_INVENTORY_SCHEMA_VERSION:
        raise ValueError(
            "UK data-target inventory schema_version does not match the runtime."
        )
    if inventory.get("incumbent_commit") != _REFERENCE["incumbent_commit"]:
        raise ValueError(
            "UK data-target inventory incumbent_commit does not match the parity "
            "reference."
        )
    entries = inventory.get("entries")
    if not isinstance(entries, list):
        raise ValueError("UK data-target inventory requires an entries list.")
    inventory_ids = [str(entry.get("inventory_id", "")) for entry in entries]
    if any(not inventory_id for inventory_id in inventory_ids):
        raise ValueError("UK data-target inventory entries require inventory_id.")
    duplicates = sorted(
        {
            inventory_id
            for inventory_id in inventory_ids
            if inventory_ids.count(inventory_id) > 1
        }
    )
    if duplicates:
        raise ValueError(
            f"duplicate UK data-target inventory entry id(s): {duplicates}."
        )
    if inventory_ids != sorted(inventory_ids):
        raise ValueError(
            "UK data-target inventory entries must be sorted by inventory_id."
        )
    try:
        date.fromisoformat(str(inventory.get("extracted_on", "")))
    except ValueError as error:
        raise ValueError(
            "UK data-target inventory extracted_on must be an ISO date."
        ) from error
    for entry in entries:
        digest = str(entry.get("sha256", ""))
        if not _SHA256_HEX.fullmatch(digest):
            raise ValueError(
                "UK data-target inventory entry "
                f"{entry.get('inventory_id')!r} has a malformed sha256."
            )
    return inventory


def verify_uk_data_target_inventory_against_tree(
    tree: str | Path,
    inventory_path: str | Path | None = None,
) -> None:
    """Re-hash every inventory entry against a local incumbent checkout.

    The committed snapshot records a sha256 per file; this is the only place
    those hashes are read. It refuses on a missing file or a digest mismatch,
    naming each, so a moved incumbent is caught when someone re-verifies —
    it is not a continuous CI property.
    """

    inventory = _load_uk_data_target_inventory(inventory_path)
    root = Path(tree)
    problems: list[str] = []
    for entry in inventory["entries"]:
        path = root / str(entry["path"])
        if not path.is_file():
            problems.append(f"missing: {entry['path']}")
            continue
        measured = hashlib.sha256(path.read_bytes()).hexdigest()
        if measured != entry["sha256"]:
            problems.append(f"sha256 mismatch: {entry['path']}")
    if problems:
        raise ValueError(
            "UK data-target inventory does not match the incumbent tree at "
            f"{root}: {problems[:10]}."
        )


def _assert_inventory_bijection(
    rows: list[dict[str, Any]], inventory: dict[str, Any]
) -> None:
    entries = {
        str(entry["inventory_id"]): entry for entry in inventory.get("entries", ())
    }
    inventory_ids = set(entries)
    covered_ids = {
        str(inventory_id) for row in rows for inventory_id in row.get("covers", ())
    }
    unknown = sorted(covered_ids - inventory_ids)
    if unknown:
        raise ValueError(
            f"UK data-target parity concern covers unknown inventory id(s): {unknown}."
        )

    unknown_exemptions = sorted(
        UK_DATA_TARGET_INVENTORY_HELPER_EXEMPTIONS - inventory_ids
    )
    if unknown_exemptions:
        raise ValueError(
            "UK data-target helper exemption(s) are absent from the inventory: "
            f"{unknown_exemptions}."
        )
    invalid_exemptions = sorted(
        inventory_id
        for inventory_id in UK_DATA_TARGET_INVENTORY_HELPER_EXEMPTIONS
        if entries[inventory_id].get("kind") != "helper"
    )
    if invalid_exemptions:
        raise ValueError(
            "UK data-target inventory exemption(s) are not helper-classified: "
            f"{invalid_exemptions}."
        )

    uncovered = sorted(
        inventory_ids - covered_ids - UK_DATA_TARGET_INVENTORY_HELPER_EXEMPTIONS
    )
    if uncovered:
        raise ValueError(
            f"UK data-target inventory entry id(s) have no parity concern: {uncovered}."
        )


def write_uk_data_target_parity(path: str | Path | None = None) -> Path:
    output = committed_uk_data_target_parity_path() if path is None else Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(build_uk_data_target_parity(), indent=2, sort_keys=True) + "\n"
    )
    return output


def assert_uk_data_target_parity_current(
    path: str | Path | None = None,
    *,
    inventory_path: str | Path | None = None,
) -> None:
    source = committed_uk_data_target_parity_path() if path is None else Path(path)
    committed = json.loads(source.read_text())
    live = build_uk_data_target_parity()
    inventory = _load_uk_data_target_inventory(inventory_path)
    _assert_inventory_bijection(live["concerns"], inventory)
    if json.dumps(committed, sort_keys=True) != json.dumps(live, sort_keys=True):
        raise ValueError(
            "UK data-target parity register is stale; regenerate with "
            "`uv run --no-sync python tools/census_uk_data_target_parity.py`."
        )
