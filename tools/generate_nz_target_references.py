"""Generate the reviewed NZ selector inventory through G8-w3a from a pinned artifact.

Run with ``NZ_CHRONICLE_ARTIFACT`` or ``--artifact``. Observations stay in
Chronicle: references contain selectors only; the separate inventory resource
records source discrepancies and independently computed bridge diagnostics.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.tail_estimators import grouped_pareto_mle
from microcosm.frame.concepts import SEX_DOMAIN, TENURE_DOMAIN

SPEC = (
    Path(__file__).resolve().parents[1]
    / "packages/microcosm-build/src/microcosm/build/nz"
)
HOLDOUT_TEMPLATES = Path(__file__).with_name("nz_holdout_reference_templates.json")
PRECAL_TEMPLATES = Path(__file__).with_name("nz_precal_reference_templates.json")
REGIONS = (
    "01",
    "02",
    "03",
    "04",
    "05",
    "06",
    "07",
    "08",
    "09",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18",
)
AGE_BANDS = (
    ("0_14", 0, 15),
    ("15_39", 15, 40),
    ("40_64", 40, 65),
    ("65_plus", 65, None),
)
RECEIPT_AGES = (
    ("18_24", "18-24 years", 18, 25),
    ("25_39", "25-39 years", 25, 40),
    ("40_54", "40-54 years", 40, 55),
    ("55_64", "55-64 years", 55, 65),
)
PROGRAMS = ("jobseeker_support", "sole_parent_support", "supported_living_payment")
TENURE = {
    "owned": ["owned_outright", "owned_with_mortgage"],
    "not_owned": [
        "rented_public_authority",
        "rented_nonprofit_social",
        "rented_private",
        "rent_free",
    ],
}
RESIDUAL_REASON = "The shared reference-profile resolver must apply d1886 Census not-stated residual allocation before the single ERP bridge; G8-w3b selects the resolved tenure rows."
SIZE_REASON = "G8-w4 must provide Census household-structure support and release-input coverage evidence, or obtain a reviewed diagnostic posture; d1886 residual resolution alone does not release these size rows."
HOUSEHOLD_SIZE_SCOPE_GAP_REASON = (
    "G8-w4: 2023 Census occupied private dwelling household-size distribution "
    "implies 4,860,964 people after B2 ERP growth (-8.70% below June 2025 ERP "
    "5,324,200, e.g. Auckland 1.629M vs 1.816M ERP), making simultaneous "
    "satisfaction with demography and housing_tenure algebraically impossible; "
    "retained as diagnostic comparators."
)
YOUTH_INCOME_PARKING_REASON = (
    "G8-w4: donor f50bd5d carries 5,483 initial weighted 15-19 earners in "
    "$40k-$60k against the IRD target 20,090, a 3.66x gap above the 3.5 weight "
    "cap. Even with every such household at the cap the total stays 4.48% short, "
    "so the 5% tolerance would need nearly all of them there; retained as a "
    "diagnostic comparator."
)
SPS_EXPENDITURE_PARKING_REASON = (
    "G8-w4: FY2026/27 Main Estimates Sole Parent Support appropriation "
    "($2,474M) divided by June 2026 snapshot 81,258 implies $30,446/yr "
    "(96.5% of the 52-week April 2026 statutory max $31,548/yr, algebraic "
    "ceiling +3.35% against snapshot rates); retained as a diagnostic "
    "comparator while JS, SLP, WEP, and NZ Super remain active (93.1% of "
    "modeled Vote Social Development expenditure)."
)
WEST_COAST_NZS_PARKED_TA_CODES = frozenset(("055", "056", "057"))
WEST_COAST_NZS_PARKING_REASON = (
    "G8-w4: June 2026 MSD NZ Super recipients in Buller (3,156), Grey (3,213), "
    "and Westland (2,154) sum to 8,523, strictly exceeding June 2025 Stats NZ "
    "West Coast ERP aged 65+ (8,300) by +2.69% (> 2.00% demography gate); "
    "retained as diagnostic comparators while all 63 other mainland TAs, "
    "national domestic NZ Super, age, and sex remain active."
)
REGION_99_REASON = "G8-w4 must provide support and release-input coverage evidence for the separate region-99 national-growth proxy; G8-m2 supplies joint geography but no regional ERP series."
RESIDUAL_DISCLOSURE = (
    "d1886 modelling convention, 23 October 2026. Microcosm allocates Census "
    "counts with unstated household size across stated size categories in "
    "proportion to their stated counts, assuming missing at random. Each region's "
    "computed residual is its independently published household total minus its "
    "stated leaves. The national size calculation is 61,725 households; regional "
    "calculations sum to 61,713. Tenure uses the same proportional convention: "
    "the national difference is 426 and regional differences sum to 429. These "
    "regional differences and allocated leaves are Microcosm calculations, not "
    "Stats NZ published residual cells or allocated estimates. The sensitivity "
    "allocates size residuals only to one- and two-person households in their "
    "stated proportions. Fractional targets are retained. Allocation precedes "
    "one application of B2 ERP growth. Region 99 remains separate and uses the "
    "disclosed national-growth proxy."
)
FAMILY_REASON = "G8-r3b Census-family multiplicity classification (census_families_type_1/2/3) activates mainland regional family-type targets under the signed d1932 family_discrepancy reconciliation."
IRD_REASON = "B4: G8-r2c must supply reviewed IRD-definition taxable-income measurement, annual component closure and the record universe. Ageing resolution does not establish that measurement."
IRD_MEASUREMENT_BINDING = "ird_taxable_income_ty2027_v1"
IRD_STANDIN_REASON = "G8-r2c: these 36 coarse rows need composition's proof (R2C-1, R2C-15) that exactly one node upstream of each calibration node, declaring measurement_id ird_taxable_income_ty2027_v1, writes the stand-in income and universe columns on person. Until that proof holds they stay parked and compilation refuses; nothing exempts them."
IRD_NATIVE_REASON = "R2C-4: the 474 native IRD taxable-income rows are diagnostic selectors only. The 24 coarse stand-in rows replace them in the calibration roster; the native-band report compares each coarse band with these rows."
IRD_STANDIN_TABLE = "ird_taxable_income_standin_ty2024"
IRD_STANDIN_MEASURE = "ird_taxable_income_proxy_nzd"
IRD_STANDIN_COUNT = "ird_taxable_income_standin_people_by_band"
IRD_STANDIN_AMOUNT = "ird_taxable_income_standin_total_by_band"
IRD_STANDIN_TAX = "ird_tax_on_taxable_income_standin_by_band"
IRD_STANDIN_TAX_MEASURE = "individual_income_tax_after_ietc"
IRD_AGE_INCOME_CONTRACT = "ird_taxable_income_people_by_age_band"
IRD_AGE_INCOME_BANDS = (
    ("15_19", "15-19", "individuals_age_d", 15, 20),
    ("20_24", "20-24", "individuals_age_e", 20, 25),
    ("25_29", "25-29", "individuals_age_f", 25, 30),
    ("30_34", "30-34", "individuals_age_g", 30, 35),
    ("35_39", "35-39", "individuals_age_h", 35, 40),
    ("40_44", "40-44", "individuals_age_i", 40, 45),
    ("45_49", "45-49", "individuals_age_j", 45, 50),
    ("50_54", "50-54", "individuals_age_k", 50, 55),
    ("55_59", "55-59", "individuals_age_l", 55, 60),
    ("60_64", "60-64", "individuals_age_m", 60, 65),
    ("65_69", "65-69", "individuals_age_n", 65, 70),
    ("70_74", "70-74", "individuals_age_o", 70, 75),
    ("75_plus", "75+", "individuals_age_p", 75, None),
)
IRD_AGE_INCOME_TIERS_15_19 = (
    (
        "40k_60k",
        "$40,000 - $60,000",
        tuple(f"row_{r}" for r in range(48, 68)),
        ("b01", "b02"),
    ),
    (
        "60k_plus",
        "Over $60,000",
        tuple(f"row_{r}" for r in range(68, 189)),
        tuple(f"b{i:02d}" for i in range(3, 13)),
    ),
)
IRD_AGE_INCOME_TIERS_ADULT = (
    (
        "40k_60k",
        "$40,000 - $60,000",
        tuple(f"row_{r}" for r in range(48, 68)),
        ("b01", "b02"),
    ),
    (
        "60k_100k",
        "$60,000 - $100,000",
        tuple(f"row_{r}" for r in range(68, 108)),
        ("b03", "b04", "b05"),
    ),
    (
        "100k_plus",
        "Over $100,000",
        tuple(f"row_{r}" for r in range(108, 189)),
        tuple(f"b{i:02d}" for i in range(6, 13)),
    ),
)
WAGE_MEASUREMENT_BINDING = "ird_wage_salary_ty2027_v1"
WAGE_STANDIN_TABLE = "ird_wage_salary_standin_ty2026"
WAGE_STANDIN_COUNT = "ird_wage_salary_standin_people_by_band"
WAGE_STANDIN_AMOUNT = "ird_wage_salary_standin_total_by_band"
WAGE_STANDIN_MEASURE = "employment_income"
WAGE_STANDIN_CUTS_DOLLARS = (
    10_000,
    20_000,
    30_000,
    40_000,
    50_000,
    60_000,
    70_000,
    80_000,
    100_000,
    125_000,
    150_000,
    200_000,
    300_000,
    None,
)
WAGE_STANDIN_REASON = (
    "These 28 coarse wage-and-salary rows need composition's proof (R2C-1, R2C-15) "
    "that exactly one node upstream of each calibration node, declaring measurement_id "
    "ird_wage_salary_ty2027_v1, writes employment_income_cents and "
    "employment_income_universe_status on person."
)
TA_CODES = (
    "001",
    "002",
    "003",
    "011",
    "012",
    "013",
    "015",
    "016",
    "017",
    "018",
    "019",
    "020",
    "021",
    "022",
    "023",
    "024",
    "025",
    "026",
    "027",
    "028",
    "029",
    "030",
    "031",
    "032",
    "033",
    "034",
    "035",
    "036",
    "037",
    "038",
    "039",
    "040",
    "041",
    "042",
    "043",
    "044",
    "045",
    "046",
    "047",
    "048",
    "049",
    "050",
    "051",
    "052",
    "053",
    "054",
    "055",
    "056",
    "057",
    "058",
    "059",
    "060",
    "062",
    "063",
    "064",
    "065",
    "066",
    "067",
    "068",
    "069",
    "070",
    "071",
    "072",
    "073",
    "074",
    "075",
    "076",
)
NAMED_NZ_SUPER_TA_CODES = tuple(code for code in TA_CODES if code != "067")
NZS_AGE_GROUPS = (
    ("65_69", ("65_69",), 65, 70, "65-69 years"),
    ("70_74", ("70_74",), 70, 75, "70-74 years"),
    ("75_79", ("75_79",), 75, 80, "75-79 years"),
    ("80_plus", ("80_84", "85_89", "90_plus"), 80, None, "80+ years"),
)
NZS_AGE_DENOMINATOR_MEMBERS = ("65_69", "70_74", "75_79", "80_84", "85_89", "90_plus")
NZS_SEX_GROUPS = ("female", "male")
WFF_INCOME_CUTS = (30_000, 45_000, 60_000, 75_000, 90_000, 110_000, 140_000)
WFF_INCOME_COLUMN = "wff_family_scheme_income"
WFF_INCOME_DIMENSION = "family_scheme_income_band_source_label"
WFF_INCOME_CREDITS = ("wff", "ftc", "iwtc", "bstc")
WFF_PARKING_REASON = (
    "G8-w3b: all 43 IRD TY2024 WFF recipient and child-count rows remain parked "
    "as diagnostic comparators: between TY2024 and TY2027 the FTC abatement "
    "threshold ($42,700->$44,900, +5.2% vs +11.85% wage growth) and rate "
    "(27%->27.5%), IWTC rate, and Budget 2025 first-year Best Start targeting "
    "shifted eligibility across bands, and IRD claims reflect ~87% take-up "
    "rather than full entitlement. Wave 4 activates the three major FY2026/27 "
    "Treasury Vote Revenue Main Estimates paid-credit targets (FTC, IWTC, "
    "Best Start = 99.77% of WFF) from PolicyEngine/chronicle#500."
)
WFF_MFTC_PARKING_REASON = (
    "G8-w4: FY2026/27 Treasury Vote Revenue Main Estimates Minimum Family Tax "
    "Credit ($8.4M, 0.23% of WFF spending) is tiny and highly sensitive to "
    "donor full-time hours thresholds (20h sole parent / 30h couple) under the "
    "hard 5% per-family release gate; retained as a diagnostic comparator."
)
TREASURY_WFF_EXPENSES = (
    (
        "treasury_family_tax_credit_expenditure",
        "Family Tax Credit",
        "family_tax_credit_paid",
        "FY2026/27 Treasury Vote Revenue Main Estimates Family Tax Credit expenditure",
        True,
    ),
    (
        "treasury_in_work_tax_credit_expenditure",
        "In-Work Tax Credit",
        "in_work_tax_credit_paid",
        "FY2026/27 Treasury Vote Revenue Main Estimates In-Work Tax Credit expenditure",
        True,
    ),
    (
        "treasury_best_start_tax_credit_expenditure",
        "Best Start Tax Credit",
        "best_start_tax_credit_paid",
        "FY2026/27 Treasury Vote Revenue Main Estimates Best Start Tax Credit expenditure",
        True,
    ),
    (
        "treasury_minimum_family_tax_credit_expenditure",
        "Minimum Family Tax Credit",
        "minimum_family_tax_credit_paid",
        "FY2026/27 Treasury Vote Revenue Main Estimates Minimum Family Tax Credit expenditure",
        False,
    ),
)
MSD_SUBNATIONAL_RECONCILIATION_MAX_RATIO = 1.05
WFF_CHILD_COUNTS = (
    ("1", ("1_child",)),
    ("2", ("2_children",)),
    ("3", ("3_children",)),
    ("4", ("4_children",)),
    ("5_plus", ("5_children", "6_children", "7_plus_children")),
)
TREASURY_BENEFIT_EXPENSES = (
    (
        "treasury_jobseeker_support_expenditure",
        "Jobseeker Support and Emergency Benefit",
        "jobseeker_support_annual_gross_transfer_nzd",
        "FY2025/26 Treasury Main Estimates Jobseeker Support and Emergency Benefit expenditure",
    ),
    (
        "treasury_sole_parent_support_expenditure",
        "Sole Parent Support",
        "sole_parent_support_annual_gross_transfer_nzd",
        "FY2025/26 Treasury Main Estimates Sole Parent Support expenditure",
    ),
    (
        "treasury_supported_living_payment_expenditure",
        "Supported Living Payment",
        "supported_living_payment_annual_gross_transfer_nzd",
        "FY2025/26 Treasury Main Estimates Supported Living Payment expenditure",
    ),
    (
        "treasury_winter_energy_payment_expenditure",
        "Winter Energy Payment",
        "winter_energy_payment_amount_per_winter_period",
        "FY2025/26 Treasury Main Estimates Winter Energy Payment expenditure",
    ),
)
# Design 80 section 3: cuts at $50k ... $1m above a first lower cut of $40k.
IRD_STANDIN_FIRST_CUT_DOLLARS = 40_000
IRD_STANDIN_CUTS_DOLLARS = (
    50_000,
    60_000,
    70_000,
    80_000,
    100_000,
    125_000,
    150_000,
    200_000,
    300_000,
    500_000,
    1_000_000,
    None,
)
# Reviewed national detail-row map: nil row 8 through open tail row 244.
# Published national total row 246 is diagnostic and is deliberately absent.
IRD_NATIONAL_ROWS = tuple(f"row_{row}" for row in range(8, 245))
IRD_AGE_ROWS = tuple(f"row_{row}" for row in range(6, 189))
IRD_NATIONAL_TABLE = "ird_taxable_income_national_ty2024"
IRD_AGE_TABLE = "ird_taxable_income_age_ty2024"
# Columns name the d1952 stand-in measure, not IRD's taxable-income definition.
IRD_PROXY_INCOME_COLUMN = "ird_taxable_income_proxy_cents"
IRD_PROXY_UNIVERSE_COLUMN = "ird_taxable_income_proxy_universe_status"
# Rows whose published lower label repeats the previous row's upper endpoint.
IRD_SHARED_ENDPOINT_ROWS = {
    IRD_NATIONAL_TABLE: ("row_30", "row_60", "row_90", "row_230"),
    IRD_AGE_TABLE: ("row_28", "row_58", "row_88"),
}
INTERVAL_DISCLOSURE = (
    "IRD publishes no band closure or cents semantics for these tables. The "
    "cuts, closure, nil band and integer-cent arithmetic are Microcosm's declared "
    "convention (G8-r open rulings 2, section 1, 23 October 2026), not IRD's own "
    "semantics: t = max(0, x) in integer cents with no dollar rounding; t == 0 is "
    "the nil band, including qualifying loss records; each positive band is "
    "previous_upper < t <= upper; and the open tail is t > its lower cut. Four "
    "published label pairs share an endpoint ($20,000, $50,000, $80,000 and "
    "$300,000: national rows 29/30, 59/60, 89/90 and 229/230; age rows 27/28, "
    "57/58 and 87/88); the ordered right-closed cuts assign each shared endpoint "
    "to the lower band. Ageing scales every finite cut exactly by the selected "
    "factor and keeps fractional cents. Taxable income uses the d1952 stand-in "
    "measure. WFF uses adult family scheme income and pools nil with the lowest "
    "positive band for FTC recipient counts. Boundary diagnostics report "
    "weighted mass within $1 of every cut and the fixed-weight change under the "
    "left-closed alternative; publisher reclassification is unavailable."
)
WAGE_TABLE = "ird_wage_salary_national_ty2026"
# Reviewed wage-and-salary detail rows: "$1 - $1,000" (row 7) through
# "Over $1 million" (row 241). Published total row 242 is diagnostic.
WAGE_ROWS = tuple(f"row_{row}" for row in range(7, 242))
# Rows whose published lower label repeats the previous row's upper endpoint:
# "$20,000 - $21,000", "$50,000 - $51,000" and "$80,000 - $81,000".
WAGE_SHARED_ENDPOINT_ROWS = ("row_27", "row_57", "row_87")
WAGE_INCOME_COLUMN = "employment_income_cents"
# Declared so the table validates; no producer writes it, so preparation
# never classifies wages into these bands (design 80, section 2).
WAGE_UNIVERSE_COLUMN = "employment_income_universe_status"
WAGE_DISCLOSURE = (
    "IRD publishes the TY2026 wage-and-salary bands as labels only. The cuts, "
    "right closure and integer-cent arithmetic are Microcosm's declared "
    "convention. Three published label pairs share an endpoint ($20,000, $50,000 "
    "and $80,000: rows 26/27, 56/57 and 86/87); the right-closed cuts give each "
    "shared endpoint to the lower band. The table has no nil band, because IRD counts only people "
    "with wages, and refuses negative wages. It serves as the single source of "
    "cuts for earnings_bands.json, which scales every cut by the P1 TY2026 to "
    "TY2027 factor for the transport.quantile_map@2 producer; it carries no "
    "companions and no fit rows."
)
RENT_CONTRACT = "stats_nz_census_households_by_weekly_rent_region"
RENT_DIMENSION = "nz_census_2023.weekly_rent_source_label"
#: Census code, published label, and weekly cuts in dollars. The labels use
#: whole dollars, so "$200 - $299" reads as the contiguous band [200, 300).
RENT_BANDS = (
    (1, "Under $200", 0, 200),
    (2, "$200 - $299", 200, 300),
    (3, "$300 - $399", 300, 400),
    (4, "$400 - $499", 400, 500),
    (5, "$500 - $599", 500, 600),
    (6, "$600 - $699", 600, 700),
    (7, "$700 - $799", 700, 800),
    (8, "$800 and over", 800, None),
)
RENT_WEEKS_PER_YEAR = 52
#: The national bands the open top's Pareto alpha is fitted to, and the
#: bracket and bisection count the wage tail declares (R2C-9).
RENT_TAIL_CODES = (6, 7, 8)
RENT_TAIL_BRACKET = ("1.00000095367431640625", "64")
RENT_TAIL_ITERATIONS = 64
RENT_DISCLOSURE = (
    "Each edge is a Census 2023 weekly-rent cut times 52, in NZD per year, "
    "because the rent concept is annual and the Accommodation Supplement's "
    "weekly-rent input divides it by 52. The counts hold Census 2023 levels, "
    "and the C1 rent ageing ruling remains open. The publisher's product does "
    "not state the table's population; its label reads weekly rent paid by "
    "household. The map keeps zero rent at zero and ranks positive rents, so "
    "these bands set shares among rent-paying households and the map does not "
    "change how many households pay rent."
)
VP_REASON = "G8-w3b must refuse Veterans Pension as unsupported under H4. Activation needs veteran facts and a reviewed receipt producer; G8-y owns the closing step."
MSD_PENSION_TOTAL = "msd_nzs_vp.june2026.recipient_total"
MSD_NZ_SUPER_TA = "msd_nzs_vp.june2026.nzs_territorial_authority"
MSD_TA_OTHER_UNKNOWN = "nz-msd-ta-other-unknown"
NZ_SUPER_TA_MEMBER_COUNT = 66


def _selector(fact, *, pin_key=True):
    measure, geography = fact["observed_measure"], fact["geography"]
    result = {
        "source_name": measure["source_name"],
        "source_measure_id": measure["source_measure_id"],
        "source_concept": measure["source_concept"],
        "entity_name": fact["entity"]["name"],
        "period_type": fact["period"]["type"],
        "period_value": fact["period"]["value"],
        "geography_level": geography["level"],
        "geography_id": geography["id"],
        "geography_vintage": geography["vintage"],
        "record_set_id": fact["layout"]["record_set_id"],
        "dimensions": list(fact["dimensions"]),
    }
    if fact["dimensions"]:
        result["dimension_values"] = dict(fact["dimensions"])
    if pin_key:
        result["aggregate_fact_key"] = fact["aggregate_fact_key"]
    return result


class Inventory:
    def __init__(self, facts):
        self.by_record_set = {}
        for fact in facts:
            self.by_record_set.setdefault(
                fact.get("layout", {}).get("record_set_id"), []
            ).append(fact)

    def cells(self, record_set, *, measure=None, geography=None, dimensions=None):
        result = self.by_record_set.get(record_set, [])
        if measure is not None:
            result = [
                f
                for f in result
                if f["observed_measure"]["source_measure_id"] == measure
            ]
        if geography is not None:
            result = [f for f in result if f["geography"]["id"] == geography]
        if dimensions is not None:
            result = [f for f in result if _typed_equal(f["dimensions"], dimensions)]
        return result

    def one(self, *args, **kwargs):
        matches = self.cells(*args, **kwargs)
        if len(matches) != 1:
            raise ValueError(
                f"Expected one source cell for {args!r} {kwargs!r}; found {len(matches)}"
            )
        return matches[0]


def _typed_equal(actual, expected):
    return actual.keys() == expected.keys() and all(
        type(actual[k]) is type(v) and actual[k] == v for k, v in expected.items()
    )


def _reference(
    fact,
    *,
    name,
    contract,
    entity,
    measure,
    family,
    reference_set="calibration",
    status="active",
    reason=None,
    filter_column=None,
    period=None,
    method_card="MC5",
    label=None,
):
    provider = fact["observed_measure"]["source_name"]
    provider_label = {
        "stats_nz": "Stats NZ",
        "ird": "Inland Revenue",
        "msd": "Ministry of Social Development",
        "treasury": "The Treasury",
    }[provider]
    result = {
        "name": name,
        "ledger_selector": _selector(fact),
        "entity": entity,
        "measure": measure,
        "period": fact["period"]["value"] if period is None else period,
        "family": family,
        "assertion_policy": "observed_only",
        "metadata": {
            "contract_target_id": contract,
            "activation_status": status,
            "criticality": "release_blocking",
            "measure_kind": "prepared_column",
            "publisher": provider_label,
            "target_role": "calibration"
            if reference_set == "calibration"
            else "pre_calibration",
            "reference_set": reference_set,
            "method_card_row": method_card,
        },
        "hierarchy": {
            "provider": {"id": provider, "label": provider_label},
            "category": {
                "id": family,
                "label": family.replace("_", " ").title(),
                "provider_id": provider,
            },
            "target_label": label or fact["label"],
        },
    }
    legacy_contracts = {
        "stats_nz_population_by_age_region": "stats_nz_population_by_age_sex_region",
        "stats_nz_census_households_by_size_region": "stats_nz_census_households_by_composition",
        "stats_nz_census_families_by_type_region": "stats_nz_census_families_by_type",
        "msd_nz_super_recipients": "msd_nz_super_veterans_pension_recipients",
        "msd_veterans_pension_recipients": "msd_nz_super_veterans_pension_recipients",
    }
    if contract in legacy_contracts:
        result["metadata"]["legacy_contract_target_id"] = legacy_contracts[contract]
    if filter_column is not None:
        result["filter"] = filter_column
    if reason:
        result["metadata"]["parking_reason"] = reason
        result["notes"] = reason
    return result


def _nz_super_ta_members(inventory, ta_facts):
    """Select the named MSD TA2025 cells using the TA ERP roster as a check."""
    # The model's TA ERP roster also includes Chatham Islands Territory.
    expected_ids = {fact["geography"]["id"] for fact in ta_facts} - {"nz-ta-067"}
    members = sorted(
        (
            fact
            for fact in inventory.cells(
                MSD_NZ_SUPER_TA,
                measure="nzs_recipients",
                dimensions={"msd_nzs_vp.benefit_type": "nzs"},
            )
            if fact["geography"]["level"] == "local_authority"
            and fact["geography"]["vintage"] == "ta_2025"
            and fact["geography"]["id"].startswith("nz-ta-")
        ),
        key=lambda fact: fact["geography"]["id"],
    )
    ids = {fact["geography"]["id"] for fact in members}
    keys = {fact["aggregate_fact_key"] for fact in members}
    if (
        len(members) != NZ_SUPER_TA_MEMBER_COUNT
        or len(ids) != NZ_SUPER_TA_MEMBER_COUNT
        or len(keys) != NZ_SUPER_TA_MEMBER_COUNT
        or ids != expected_ids
    ):
        raise ValueError(
            f"Expected {NZ_SUPER_TA_MEMBER_COUNT} named TA2025 NZ Super recipient "
            f"facts with unique TAs and keys; found {len(members)} facts, "
            f"{len(ids)} unique TAs and {len(keys)} unique keys. "
            f"Missing TAs: {sorted(expected_ids - ids)}. "
            f"Unexpected TAs: {sorted(ids - expected_ids)}."
        )
    return members


def _nz_super_scope_disclosure(inventory, members):
    dimensions = {"msd_nzs_vp.benefit_type": "nzs"}
    national = _integer_fact(
        inventory.one(
            MSD_PENSION_TOTAL,
            measure="nzs_recipients",
            geography="NZ",
            dimensions={**dimensions, "msd_nzs_vp.recipient_total": "all"},
        )
    )
    other_unknown = _integer_fact(
        inventory.one(
            MSD_NZ_SUPER_TA,
            measure="nzs_recipients",
            geography=MSD_TA_OTHER_UNKNOWN,
            dimensions=dimensions,
        )
    )
    named_sum = sum(_integer_fact(fact) for fact in members)
    return (
        "June 2026 recipient snapshot stock. The NZ Super named-TA, all-age "
        f"proxy of {named_sum:,} recipients sums {len(members)} named TA2025 "
        "facts. It excludes "
        f"{other_unknown:,} recipients in MSD Other/Unknown "
        f"(statistical_scope:{MSD_TA_OTHER_UNKNOWN}). The cell comprises "
        "Chatham Islands, Area Outside Territorial Authorities, and Unknown "
        "Territorial Authority. MSD's separate overseas note describes "
        "eligibility for NZ Super and Veteran's Pension and leaves Territorial "
        "Authority assignment unspecified. The Chatham Islands remain in the "
        f"model geography. Independent rounding gives {national:,} - "
        f"{other_unknown:,} = {national - other_unknown:,}, while the named TA "
        f"counts sum to {named_sum:,}. Veteran's Pension remains parked."
    )


def _bridge(reference, region, erp, *, members=None):
    growth_region = "NZ" if region in {"99", "NZ"} else region
    base = {"role": "base"}
    if members is not None:
        base["expected_member_count"] = len(members)
        selector = reference["ledger_selector"]
        selector.pop("aggregate_fact_key")
        dimension = selector["dimensions"][0]
        selector["dimension_values"][dimension] = members
    reference.update(
        {
            "value_operation": "rolled_forward_by_ratio",
            "value_operands": [
                base,
                {"role": "numerator", **_selector(erp[growth_region][2025])},
                {"role": "denominator", **_selector(erp[growth_region][2023])},
            ],
            "period_match_policy": "latest_not_after",
            "period": 2025,
        }
    )
    reference["metadata"].update(
        {
            "source_snapshot": "2023-03-07 Census",
            "growth_denominator_snapshot": "2023-06-30 ERP",
            "target_level_snapshot": "2025-06-30 ERP",
            "model_rules_period": "TY2026-27",
            "bridge": "national_growth_proxy"
            if region == "99"
            else "national_erp_density_preserving"
            if region == "NZ"
            else "regional_erp_density_preserving",
            "bridge_status": "national-growth proxy"
            if region == "99"
            else "national ERP growth"
            if region == "NZ"
            else "regional ERP growth",
            "held_households_per_erp_person": "true",
            "held_census_families_per_erp_person": "true",
            "projection_from_june2025_to_model_period": "none",
            "method_decision": "d1598; g8r-hub-rulings 2026-10-22",
        }
    )


def calibration_bindings():
    """Return observation-free column declarations consumed by the neutral helper."""
    regions = [*REGIONS, "99"]
    columns = [
        {"entity": "person", "name": "people", "constant": 1},
        {"entity": "household", "name": "households", "constant": 1},
    ]
    for region in REGIONS:
        for band, low, high in AGE_BANDS:
            predicates = [
                {"column": "region_code", "operator": "eq", "value": region},
                {"column": "age", "operator": "ge", "value": low},
            ]
            if high is not None:
                predicates.append({"column": "age", "operator": "lt", "value": high})
            columns.append(
                {
                    "entity": "person",
                    "name": f"population_region_{region}_age_{band}_indicator",
                    "predicates": predicates,
                }
            )
    for region in regions:
        columns.append(
            {
                "entity": "household",
                "name": f"region_{region}_indicator",
                "predicates": [
                    {
                        "column": "household_region_code",
                        "operator": "eq",
                        "value": region,
                    }
                ],
            }
        )
        for size in range(1, 9):
            columns.append(
                {
                    "entity": "household",
                    "name": f"household_region_{region}_size_{size}_indicator",
                    "predicates": [
                        {
                            "column": "household_region_code",
                            "operator": "eq",
                            "value": region,
                        },
                        {
                            "column": "household_size",
                            "operator": "ge" if size == 8 else "eq",
                            "value": size,
                        },
                    ],
                }
            )
        if region in REGIONS:
            columns.append(
                {
                    "entity": "household",
                    "name": f"household_region_{region}_size_5_plus_indicator",
                    "predicates": [
                        {
                            "column": "household_region_code",
                            "operator": "eq",
                            "value": region,
                        },
                        {"column": "household_size", "operator": "ge", "value": 5},
                    ],
                }
            )
        for tenure, values in TENURE.items():
            columns.append(
                {
                    "entity": "household",
                    "name": f"household_region_{region}_{tenure}_indicator",
                    "predicates": [
                        {
                            "column": "household_region_code",
                            "operator": "eq",
                            "value": region,
                        },
                        {"column": "tenure", "operator": "in", "value": values},
                    ],
                }
            )
    for size in (5, 6, 7, 8):
        columns.append(
            {
                "entity": "household",
                "name": f"household_size_{size}_indicator",
                "predicates": [
                    {
                        "column": "household_size",
                        "operator": "ge" if size == 8 else "eq",
                        "value": size,
                    }
                ],
            }
        )
    # G8-r2c G: the coarse stand-in table's band indicators, prepared from
    # nz.income.standin's income and universe columns.
    for band_id, *_ in coarse_band_members():
        columns.append(
            {
                "entity": "person",
                "name": f"ird_taxable_income_standin_band_{band_id}_indicator",
                "interval": {"table": IRD_STANDIN_TABLE, "band": band_id},
            }
        )
    for band_id, *_ in coarse_wage_band_members():
        columns.append(
            {
                "entity": "person",
                "name": f"ird_wage_salary_standin_band_{band_id}_indicator",
                "interval": {"table": WAGE_STANDIN_TABLE, "band": band_id},
            }
        )
    for age_code, _, _, low, high in IRD_AGE_INCOME_BANDS:
        tiers = (
            IRD_AGE_INCOME_TIERS_15_19
            if age_code == "15_19"
            else IRD_AGE_INCOME_TIERS_ADULT
        )
        age_predicates = [{"column": "age", "operator": "ge", "value": low}]
        if high is not None:
            age_predicates.append({"column": "age", "operator": "lt", "value": high})
        for tier_code, _, _, standin_bands in tiers:
            columns.append(
                {
                    "entity": "person",
                    "name": f"ird_age_{age_code}_income_{tier_code}_indicator",
                    "interval_bands": {
                        "table": IRD_STANDIN_TABLE,
                        "bands": list(standin_bands),
                    },
                    "predicates": list(age_predicates),
                }
            )
    for code, _, low, high in RECEIPT_AGES:
        columns.append(
            {
                "entity": "person",
                "name": f"age_{code}_indicator",
                "predicates": [
                    {"column": "age", "operator": "ge", "value": low},
                    {"column": "age", "operator": "lt", "value": high},
                ],
            }
        )
    for region in REGIONS:
        columns.append(
            {
                "entity": "person",
                "name": f"person_region_{region}_indicator",
                "predicates": [
                    {"column": "region_code", "operator": "eq", "value": region}
                ],
            }
        )
        for sex in NZS_SEX_GROUPS:
            columns.append(
                {
                    "entity": "person",
                    "name": f"person_region_{region}_sex_{sex}_indicator",
                    "predicates": [
                        {"column": "region_code", "operator": "eq", "value": region},
                        {"column": "sex", "operator": "eq", "value": sex},
                    ],
                }
            )
        for code, _, low, high in RECEIPT_AGES:
            columns.append(
                {
                    "entity": "person",
                    "name": f"person_region_{region}_age_{code}_indicator",
                    "predicates": [
                        {"column": "region_code", "operator": "eq", "value": region},
                        {"column": "age", "operator": "ge", "value": low},
                        {"column": "age", "operator": "lt", "value": high},
                    ],
                }
            )
    for ta_code in NAMED_NZ_SUPER_TA_CODES:
        columns.append(
            {
                "entity": "person",
                "name": f"ta_{ta_code}_indicator",
                "predicates": [
                    {"column": "person_ta_code", "operator": "eq", "value": ta_code}
                ],
            }
        )
    for age_code, _, low, high, _ in NZS_AGE_GROUPS:
        predicates = [{"column": "age", "operator": "ge", "value": low}]
        if high is not None:
            predicates.append({"column": "age", "operator": "lt", "value": high})
        columns.append(
            {
                "entity": "person",
                "name": f"nzs_age_{age_code}_indicator",
                "predicates": predicates,
            }
        )
    for sex in NZS_SEX_GROUPS:
        columns.append(
            {
                "entity": "person",
                "name": f"sex_{sex}_indicator",
                "predicates": [{"column": "sex", "operator": "eq", "value": sex}],
            }
        )
    return {
        "schema_version": 1,
        "country": "nz",
        "required_inputs": {
            "family": ["family_id"],
            "person": [
                "age",
                "sex",
                "region_code",
                "person_ta_code",
                "person_id",
                "person_household_id",
                "partner_person_id",
                "parent_1_person_id",
                "parent_2_person_id",
            ],
            "household": [
                "household_region_code",
                "tenure",
                "household_id",
                "reference_person_id",
            ],
        },
        "roster_counts": [
            {
                "entity": "household",
                "name": "household_size",
                "member_entity": "person",
                "entity_id": "household_id",
                "member_id": "person_id",
                "membership": "person_household_id",
                "representation": "Model roster represents usual-resident household membership.",
            }
        ],
        "census_family_counts": [
            {
                "entity": "household",
                "member_entity": "person",
                "entity_id": "household_id",
                "member_id": "person_id",
                "membership": "person_household_id",
                "partner_id": "partner_person_id",
                "parent_1_id": "parent_1_person_id",
                "parent_2_id": "parent_2_person_id",
                "age": "age",
                "reference_person_id": "reference_person_id",
                "assigned_parent_max_age": 15,
                "assigned_parent_min_age": 18,
                "split_parents": "parent_1",
                "outputs": {
                    "1": "census_families_type_1",
                    "2": "census_families_type_2",
                    "3": "census_families_type_3",
                },
                "representation": (
                    "Stats NZ Statistical Standard for Families (Census 2023): "
                    "type 1 couple without children, type 2 couple with child(ren), "
                    "type 3 one parent with child(ren); youngest-generation rule; "
                    "Step 2e parent-role assignment for parentless children under 15 "
                    "approximated via household.reference_person_id (oldest member >= 15 "
                    "fallback when reference person is under 15)."
                ),
            }
        ],
        "input_domains": {
            "family": {"family_id": {"kind": "identity"}},
            "person": {
                "person_id": {"kind": "identity"},
                "person_household_id": {"kind": "identity"},
                "partner_person_id": {"kind": "nullable_identity"},
                "parent_1_person_id": {"kind": "nullable_identity"},
                "parent_2_person_id": {"kind": "nullable_identity"},
                "age": {"kind": "nonnegative_integer"},
                "sex": {"values": list(SEX_DOMAIN)},
                "region_code": {"values": regions},
                "person_ta_code": {"values": list(TA_CODES)},
            },
            "household": {
                "household_id": {"kind": "identity"},
                "reference_person_id": {"kind": "nullable_identity"},
                "household_region_code": {"values": regions},
                "tenure": {"values": list(TENURE_DOMAIN)},
            },
        },
        "columns": columns,
        "citations": [
            "packages/microcosm-frame/src/microcosm/frame/concepts.py TENURE_DOMAIN",
            "d1598",
            "g8r-hub-rulings:2026-10-22",
            "design-g8r:Prepared-column requirements",
        ],
        "parked_columns": [
            {
                "name": "receives_veterans_pension",
                "activation_status": "requires_unsupported_veterans_pension",
                "reason": VP_REASON,
            },
        ],
        "geography_inputs": "Geography stage supplies person.region_code and broadcasts the household location to household.household_region_code.",
        "region_99_support": {
            "calibration": "national-growth proxy",
            "geography": "99 remains separate from every region and from TA 999",
            "support": "G8-m2 supplies region-99 geography support (#1393, main 4e31e42e). No ERP series exists for region 99 or TA 999. G8-r3b supplies Census-family multiplicities (mainland active; region 99 exempt under G8-w4).",
        },
    }


def merge_zero_count_bands(bands):
    """Hand each zero-count band's width to the nearest lower band with a count.

    ``bands`` holds ordered, contiguous rows with ``lower``, ``upper``,
    ``reference`` and ``count``. ``transport.quantile_map`` refuses a zero
    share, so a zero-count band cannot stay in the list. The band below it
    takes its upper edge and keeps its own reference, because the merged count
    equals that band's count. Returns the kept rows and one record per merge.
    A list whose lowest band is empty has no band to absorb it, and is refused.
    """
    kept, merges = [], []
    for band in bands:
        if band["count"] > 0:
            kept.append(dict(band))
            continue
        if not kept:
            raise ValueError(
                f"Rent band {band['reference']} publishes 0 and has no "
                "lower band to merge into."
            )
        kept[-1]["upper"] = band["upper"]
        merges.append(
            {"zero_count_reference": band["reference"], "kept": kept[-1]["reference"]}
        )
    return kept, merges


def _rent_annual(weekly):
    return None if weekly is None else float(weekly * RENT_WEEKS_PER_YEAR)


def _rent_fact(inventory, place, code, label):
    scope = "nz" if place == "NZ" else f"rc_{place}"
    fact = inventory.one(
        f"stats_nz.census_2023.{scope}.weekly_rent",
        measure="count",
        dimensions={RENT_DIMENSION: code},
    )
    published = fact["dimension_value_labels"][RENT_DIMENSION][str(code)]
    if published != label:
        raise ValueError(f"Rent code {code} reads {published!r}, not {label!r}")
    return fact


def rent_bands_and_references(inventory):
    """Regional rent bands for ``transport.quantile_map@1`` and their selectors.

    Returns the precal rows (one per band with a positive count) and the
    ``rent_bands.json`` document. Every region takes one Pareto alpha, fitted
    to the national counts at $600 a week and above, for its open top band.
    """
    references, components, merges = [], [], []
    for region in (*REGIONS, "99"):
        bands, facts = [], {}
        for code, label, lower, upper in RENT_BANDS:
            name = f"{RENT_CONTRACT}__r{region}__b{code}"
            facts[name] = (_rent_fact(inventory, region, code, label), label)
            bands.append(
                {
                    "lower": _rent_annual(lower),
                    "upper": _rent_annual(upper),
                    "reference": name,
                    "count": _integer_fact(facts[name][0]),
                }
            )
        kept, region_merges = merge_zero_count_bands(bands)
        for band in kept:
            fact, label = facts[band["reference"]]
            row = _reference(
                fact,
                name=band["reference"],
                contract=RENT_CONTRACT,
                entity="household",
                measure="households",
                family="housing_costs",
                reference_set="precal",
                method_card="MC4",
                label=f"{fact['geography']['name']} 2023 Census households paying {label} weekly rent",
            )
            row["metadata"].update(
                {
                    "precal_use": "rent_quantile_band",
                    "quantile_producer": "transport.quantile_map@1",
                    "band_edges_resource": "rent_bands.json",
                }
            )
            references.append(row)
        components.append(
            {
                "value": region,
                "bands": [
                    {key: band[key] for key in ("lower", "upper", "reference")}
                    for band in kept
                ],
            }
        )
        merges.extend({"region": region, **merge} for merge in region_merges)
    anchors = [
        (
            f"national_weekly_rent_band_{code}",
            _rent_annual(lower),
            _rent_annual(upper),
            float(_integer_fact(_rent_fact(inventory, "NZ", code, label))),
        )
        for code, label, lower, upper in RENT_BANDS
        if code in RENT_TAIL_CODES
    ]
    fit = grouped_pareto_mle(
        anchors,
        bracket=tuple(Fraction(text) for text in RENT_TAIL_BRACKET),
        iterations=RENT_TAIL_ITERATIONS,
    )
    receipt = fit.receipt()
    document = {
        "schema_version": 1,
        "country": "nz",
        "generator": "tools/generate_nz_target_references.py",
        "description": (
            "Annual rent band edges in NZD for transport.quantile_map@1, one band "
            "list per code in household_region_code. Each reference names one "
            "2023 Census count of households by weekly rent, so every region's "
            "shares come from its own published counts."
        ),
        "weeks_per_year": RENT_WEEKS_PER_YEAR,
        "component_column": "household_region_code",
        "map_bands": {"components": components},
        "interpolation": {"method": "pareto", "alpha": fit.alpha_float},
        # Decimal text only: the bisection's own floats can differ in the last
        # bit across platforms, and generator --check compares bytes.
        "tail_fit": {
            key: receipt[key]
            for key in (
                "estimator",
                "anchors",
                "bracket",
                "iterations",
                "alpha_decimal",
                "top_band_lower",
                "top_band_mean_decimal",
            )
        },
        "zero_count_merges": merges,
        "disclosure": RENT_DISCLOSURE,
        "zero_count_disclosure": (
            "transport.quantile_map refuses a zero share. Where the Census "
            "publishes 0 for a band, the band below it takes its upper edge and "
            "keeps its own reference, so the merged band spreads its households "
            "across the range the Census publishes as 0. A published 0 need not "
            "mean no households: every count in these tables is a multiple of 3, "
            "and the regional counts sum to the national count within 6 per band "
            "while the totals agree. A region whose open top band publishes 0 "
            "takes its Pareto top from the lower edge of the nearest band with a "
            "positive count, so part of that top maps above cuts where the Census "
            "publishes 0."
        ),
    }
    return references, document


def build_reference_documents(artifact, *, package_dir=SPEC):
    """Return generated file-name/document pairs; verify the full feed identity first."""
    from microcosm.build.ledger_artifact import validate_chronicle_feed_pin

    package_dir = Path(package_dir)
    feed_pin = json.loads((package_dir / "chronicle_feed.json").read_text())
    validate_chronicle_feed_pin(artifact, feed_pin)
    family_declaration = json.loads(
        (package_dir / "family_reconciliation.json").read_text()
    )
    inventory = Inventory(artifact.facts)
    erp = {
        region: {
            year: inventory.one(
                f"stats_nz.cy{year}.subnational_population.all_ages",
                geography=region,
                dimensions={},
            )
            for year in (2023, 2025)
        }
        for region in (*REGIONS, "NZ")
    }
    targets, precal = [], []
    for region in REGIONS:
        for band, _, _ in AGE_BANDS:
            fact = inventory.one(
                f"stats_nz.cy2025.subnational_population.age_{band}",
                geography=region,
                dimensions={"person.age_band": band},
            )
            targets.append(
                _reference(
                    fact,
                    name=f"stats_nz_population_by_age_region__r{region}__a{band}",
                    contract="stats_nz_population_by_age_region",
                    entity="person",
                    measure="people",
                    family="demography",
                    filter_column=f"population_region_{region}_age_{band}_indicator",
                )
            )
    for table, count, contract, family, status, reason in (
        (
            "household_size",
            8,
            "stats_nz_census_households_by_size_region",
            "household_structure",
            "requires_household_structure_release_evidence",
            SIZE_REASON,
        ),
        (
            "family_type",
            3,
            "stats_nz_census_families_by_type_region",
            "household_structure",
            "requires_reference_profile_resolution",
            FAMILY_REASON,
        ),
    ):
        dimension = f"nz_census_2023.{table}_source_label"
        for region in (*REGIONS, "99"):
            for code in range(1, count + 1):
                fact = inventory.one(
                    f"stats_nz.census_2023.rc_{region}.{table}",
                    dimensions={dimension: code},
                )
                is_family = table == "family_type"
                is_parked_size_scope_gap = (
                    not is_family and region in REGIONS and code <= 4
                )
                row_status = (
                    "requires_region_99_release_evidence"
                    if is_family and region == "99"
                    else "parked_census_private_dwelling_vs_erp_scope_gap"
                    if is_parked_size_scope_gap
                    else status
                )
                row_reason = (
                    REGION_99_REASON
                    if is_family and region == "99"
                    else HOUSEHOLD_SIZE_SCOPE_GAP_REASON
                    if is_parked_size_scope_gap
                    else reason
                )
                row = _reference(
                    fact,
                    name=f"{contract}__r{region}__{'t' if is_family else 'n'}{code}",
                    contract=contract,
                    entity="household",
                    measure=f"census_families_type_{code}"
                    if is_family
                    else "households",
                    family=family,
                    status=row_status,
                    reason=row_reason,
                    filter_column=f"region_{region}_indicator"
                    if is_family
                    else f"household_region_{region}_size_{code}_indicator",
                    label=f"{fact['geography']['name']} Census {'family type' if is_family else 'household size'} {code}, ERP-density bridge to June 2025",
                )
                if is_parked_size_scope_gap:
                    row["metadata"]["criticality"] = "diagnostic"
                _bridge(row, region, erp)
                if is_family:
                    row["metadata"].update(
                        {
                            "required_reference_profile": family_declaration[
                                "profile_dimension"
                            ],
                            "allocation_ruling": family_declaration["policy"]["ruling"],
                        }
                    )
                    row["hierarchy"]["target_label"] += "; d1932 signed reconciliation"
                    if region == "99":
                        row["metadata"]["growth_geography_proxy"] = (
                            "national-growth proxy"
                        )
                        row["hierarchy"]["target_label"] += " (national-growth proxy)"
                else:
                    row["metadata"]["required_reference_profile"] = (
                        "census_residual_allocation"
                    )
                    row["hierarchy"]["target_label"] += (
                        "; d1886 profile-resolved allocation"
                    )
                    if region == "99":
                        row["metadata"]["growth_geography_proxy"] = (
                            "national-growth proxy"
                        )
                        row["hierarchy"]["target_label"] += " (national-growth proxy)"
                targets.append(row)
    # Regional 5+ person household targets (16 mainland regions) and national
    # large-household targets (sizes 5, 6, 7, 8+) under d1886 residual allocation.
    size_dimension = "nz_census_2023.household_size_source_label"
    for region in REGIONS:
        fact = inventory.one(
            f"stats_nz.census_2023.rc_{region}.household_size",
            dimensions={size_dimension: 5},
        )
        for code in (5, 6, 7, 8):
            inventory.one(
                f"stats_nz.census_2023.rc_{region}.household_size",
                dimensions={size_dimension: code},
            )
        row = _reference(
            fact,
            name=f"stats_nz_census_households_by_size_region__r{region}__n5_plus",
            contract="stats_nz_census_households_by_size_region",
            entity="household",
            measure="households",
            family="household_structure",
            status="parked_census_private_dwelling_vs_erp_scope_gap",
            reason=HOUSEHOLD_SIZE_SCOPE_GAP_REASON,
            filter_column=f"household_region_{region}_size_5_plus_indicator",
            label=f"{fact['geography']['name']} Census household size 5+, ERP-density bridge to June 2025",
        )
        _bridge(row, region, erp, members=[5, 6, 7, 8])
        row["metadata"]["required_reference_profile"] = "census_residual_allocation"
        row["metadata"]["criticality"] = "diagnostic"
        row["hierarchy"]["target_label"] += "; d1886 profile-resolved allocation"
        targets.append(row)
    for code in (5, 6, 7, 8):
        fact = inventory.one(
            "stats_nz.census_2023.nz.household_size",
            dimensions={size_dimension: code},
        )
        size_label = "8+" if code == 8 else str(code)
        row = _reference(
            fact,
            name=f"stats_nz_census_households_by_size_national__n{code}",
            contract="stats_nz_census_households_by_size_national",
            entity="household",
            measure="households",
            family="household_structure",
            status="parked_census_private_dwelling_vs_erp_scope_gap",
            reason=HOUSEHOLD_SIZE_SCOPE_GAP_REASON,
            filter_column=f"household_size_{code}_indicator",
            label=f"New Zealand Census household size {size_label}, ERP-density bridge to June 2025",
        )
        _bridge(row, "NZ", erp)
        row["metadata"]["required_reference_profile"] = "census_residual_allocation"
        row["metadata"]["criticality"] = "diagnostic"
        row["hierarchy"]["target_label"] += "; d1886 profile-resolved allocation"
        targets.append(row)
    for region in (*REGIONS, "99"):
        for tenure, codes in (("owned", [1, 3]), ("not_owned", [2])):
            dimension = "nz_census_2023.household_tenure_source_label"
            fact = inventory.one(
                f"stats_nz.census_2023.rc_{region}.tenure",
                dimensions={dimension: codes[0]},
            )
            for code in codes:
                inventory.one(
                    f"stats_nz.census_2023.rc_{region}.tenure",
                    dimensions={dimension: code},
                )
            tenure_label = (
                "Owned including family trust" if tenure == "owned" else "Not owned"
            )
            label = f"{fact['geography']['name']} households: {tenure_label}, June 2025 ERP-density bridge"
            if region == "99":
                label += " (national-growth proxy)"
            row = _reference(
                fact,
                name=f"stats_nz_census_households_by_tenure_region__r{region}__{tenure}",
                contract="stats_nz_census_households_by_tenure_region",
                entity="household",
                measure="households",
                family="housing_tenure",
                status="requires_region_99_release_evidence"
                if region == "99"
                else "requires_reference_profile_resolution",
                reason=REGION_99_REASON if region == "99" else RESIDUAL_REASON,
                filter_column=f"household_region_{region}_{tenure}_indicator",
                label=label,
            )
            _bridge(row, region, erp, members=codes if tenure == "owned" else None)
            row["metadata"]["required_reference_profile"] = "census_residual_allocation"
            row["hierarchy"]["target_label"] += "; d1886 profile-resolved allocation"
            if region == "99":
                row["metadata"]["growth_geography_proxy"] = "national-growth proxy"
            targets.append(row)
    native_income = []
    for measure, contract, column in (
        ("individuals", "ird_taxable_income_people_by_band", "people"),
        (
            "taxable_income_nzd",
            "ird_taxable_income_total_by_band",
            "taxable_income_nzd",
        ),
    ):
        facts = inventory.cells(
            "ird_taxable_income_distribution.ty2024.income_bands", measure=measure
        )
        details = sorted(
            (f for f in facts if f["layout"]["table_record_kind"] == "detail"),
            key=lambda f: int(f["layout"]["source_row_id"].removeprefix("row_")),
        )
        if tuple(f["layout"]["source_row_id"] for f in details) != IRD_NATIONAL_ROWS:
            raise ValueError(
                "Expected the reviewed 237 taxable-income detail rows 8–244"
            )
        # R2C-4: the 474 native rows leave every executable document; they
        # stay reviewable selectors in income_diagnostic_references.json.
        for fact in details:
            row_id = fact["layout"]["source_row_id"]
            native_income.append(
                _reference(
                    fact,
                    name=f"{contract}__{row_id}",
                    contract=contract,
                    entity="person",
                    measure=column,
                    family="income",
                    period=2027,
                    status="diagnostic_only",
                    reason=IRD_NATIVE_REASON,
                    filter_column=f"taxable_income_band_{row_id}_indicator",
                    label=f"TY2026-27 {contract.replace('_', ' ')} {fact['dimensions']['taxable_income_band_source_label']} (diagnostic)",
                )
            )
            native_income[-1]["metadata"]["reference_value_kind"] = (
                "count" if column == "people" else "money"
            )
        if column == "people":
            count_facts = {f["layout"]["source_row_id"]: f for f in details}
        else:
            amount_facts = {f["layout"]["source_row_id"]: f for f in details}
    tax_raw = inventory.cells(
        "ird_taxable_income_distribution.ty2024.income_bands",
        measure="tax_on_taxable_income_nzd",
    )
    tax_details = sorted(
        (f for f in tax_raw if f["layout"]["table_record_kind"] == "detail"),
        key=lambda f: int(f["layout"]["source_row_id"].removeprefix("row_")),
    )
    if tuple(f["layout"]["source_row_id"] for f in tax_details) != IRD_NATIONAL_ROWS:
        raise ValueError(
            "Expected the reviewed 237 tax-on-taxable-income detail rows 8–244"
        )
    tax_facts = {f["layout"]["source_row_id"]: f for f in tax_details}
    targets.extend(coarse_income_rows(count_facts, amount_facts, tax_facts))
    targets.extend(coarse_age_income_rows(inventory))
    wage_facts = inventory.cells(
        "ird_wage_salary_distribution.ty2026.income_bands", measure="individuals"
    )
    wage_details = sorted(
        (f for f in wage_facts if f["layout"]["table_record_kind"] == "detail"),
        key=lambda f: int(f["layout"]["source_row_id"].removeprefix("row_")),
    )
    if len(wage_details) != 235:
        raise ValueError("Expected 235 wage/salary detail bands")
    wage_amount_raw = inventory.cells(
        "ird_wage_salary_distribution.ty2026.income_bands",
        measure="wage_salary_income_nzd",
    )
    wage_amount_details = sorted(
        (f for f in wage_amount_raw if f["layout"]["table_record_kind"] == "detail"),
        key=lambda f: int(f["layout"]["source_row_id"].removeprefix("row_")),
    )
    if tuple(f["layout"]["source_row_id"] for f in wage_amount_details) != WAGE_ROWS:
        raise ValueError("Expected 235 wage/salary income detail bands rows 7-241")
    wage_count_facts = {f["layout"]["source_row_id"]: f for f in wage_details}
    wage_amount_facts = {f["layout"]["source_row_id"]: f for f in wage_amount_details}
    targets.extend(coarse_wage_rows(wage_count_facts, wage_amount_facts))
    for fact in wage_details:
        precal.append(
            _reference(
                fact,
                name=f"ird_wage_salary_people_by_band__{fact['layout']['source_row_id']}",
                contract="ird_wage_salary_people_by_band",
                entity="person",
                measure="people",
                family="earnings",
                reference_set="precal",
                period=2027,
                method_card="MC4",
                label=f"TY2026-27 wage/salary band {fact['dimensions']['wage_salary_band_source_label']}",
            )
        )
        precal[-1]["metadata"].update(
            {
                "precal_use": "earnings_quantile_band",
                "quantile_producer": "transport.quantile_map@2",
                "band_edges_resource": "earnings_bands.json",
                "interval_table_id": WAGE_TABLE,
            }
        )
    rent_references, rent_bands = rent_bands_and_references(inventory)
    precal.extend(rent_references)
    precal_templates = json.loads(PRECAL_TEMPLATES.read_text())
    for contract, status, reason in (
        (
            "mbie_bond_rents_by_territorial_authority",
            "requires_rent_band_frequencies",
            "G8-d1 supplies a Census rent-band replacement at Census 2023 levels. The C1 rent ageing ruling stays open: under the hub's B6 ruling (2026-11-08, stated in #1547), C1 blocks publication but not a run. That replacement does not activate this MBIE P2 row. MBIE activation needs rent-band frequencies that medians, quartiles and bond counts cannot supply; G8-y owns the closing step.",
        ),
        (
            "stats_nz_household_financial_net_worth_distribution",
            "requires_all_household_liquid_asset_histogram",
            "P3 activation needs an all-household liquid-financial-asset histogram; nonzero-holder summaries cannot supply it. G8-x may run d1982's separate diagnostic donor-stock exception without claiming NZ calibration; that exception does not activate P3. G8-y owns the closing step.",
        ),
    ):
        row = copy.deepcopy(
            next(
                r
                for r in precal_templates["target_references"]
                if r["name"] == contract
            )
        )
        row["metadata"].update(
            {
                "contract_target_id": contract,
                "activation_status": status,
                "parking_reason": reason,
            }
        )
        row["notes"] = reason
        precal.append(row)
    ta_facts = sorted(
        inventory.cells(
            "stats_nz.cy2025.subnational_population_ta.all_ages", dimensions={}
        ),
        key=lambda f: f["geography"]["id"],
    )
    if (
        len(ta_facts) != 67
        or any(f["geography"]["id"] == "nz-ta-999" for f in ta_facts)
        or tuple(f["geography"]["id"].removeprefix("nz-ta-") for f in ta_facts)
        != TA_CODES
    ):
        raise ValueError("Expected 67 published TA ERP support facts, excluding TA 999")
    for fact in ta_facts:
        ta_code = fact["geography"]["id"].removeprefix("nz-ta-")
        row = _reference(
            fact,
            name=f"stats_nz_population_by_territorial_authority__ta{ta_code}",
            contract="stats_nz_population_by_territorial_authority",
            entity="person",
            measure="people",
            family="demography",
            reference_set="precal",
            method_card="MC9",
        )
        row["metadata"]["precal_use"] = "atomic_geography_support"
        precal.append(row)
        if ta_code != "067":
            targets.append(
                _reference(
                    fact,
                    name=f"stats_nz_population_by_territorial_authority__ta{ta_code}",
                    contract="stats_nz_population_by_territorial_authority",
                    entity="person",
                    measure="people",
                    family="demography",
                    filter_column=f"ta_{ta_code}_indicator",
                    label=f"June 2025 Stats NZ estimated resident population, {fact['geography']['name']} (TA {ta_code})",
                )
            )
    nz_super_members = _nz_super_ta_members(inventory, ta_facts)
    nz_super_disclosure = _nz_super_scope_disclosure(inventory, nz_super_members)
    for reference_set, destination in (("calibration", targets), ("precal", precal)):
        for program in PROGRAMS:
            for code, age_label, _, _ in RECEIPT_AGES:
                fact = inventory.one(
                    "msd_benefit_statistics.month2026_06.working_age_by_benefit_and_age",
                    measure=f"{program}_recipients",
                    dimensions={
                        "msd_main_benefit_age_group_source_label": age_label,
                        "msd_main_benefit_age_status": "working_age",
                        "msd_main_benefit_type": program,
                    },
                )
                row = _reference(
                    fact,
                    name=f"msd_{program}_recipients__age_{code}",
                    contract="msd_main_benefit_recipients_by_program_age",
                    entity="person",
                    measure=f"receives_{program}",
                    family="main_benefits",
                    reference_set=reference_set,
                    filter_column=f"age_{code}_indicator",
                    method_card="MC5" if reference_set == "calibration" else "MC6",
                )
                row["metadata"]["measurement_basis"] = (
                    "June 2026 recipient snapshot stock; not annual recipients or full entitlement"
                )
                destination.append(row)
        method_card = "MC5" if reference_set == "calibration" else "MC6"
        nz_super = _reference(
            nz_super_members[0],
            name="msd_nz_super_recipients",
            contract="msd_nz_super_recipients",
            entity="person",
            measure="receives_nz_super",
            family="superannuation",
            reference_set=reference_set,
            method_card=method_card,
            label="June 2026 NZ Super recipients, named TA2025 all-age proxy",
        )
        nz_super["ledger_selector"].update(
            geography_id=[fact["geography"]["id"] for fact in nz_super_members],
            aggregate_fact_key=[
                fact["aggregate_fact_key"] for fact in nz_super_members
            ],
        )
        nz_super.update(
            value_operation="sum",
            expected_member_count=NZ_SUPER_TA_MEMBER_COUNT,
            notes=nz_super_disclosure,
        )
        nz_super["metadata"].update(
            composed_from_level="local_authority",
            geography_level="country",
            geography_id="NZ",
            measurement_basis=nz_super_disclosure,
        )
        destination.append(nz_super)
        vp = _reference(
            inventory.one(
                MSD_PENSION_TOTAL,
                measure="vp_recipients",
                dimensions={
                    "msd_nzs_vp.benefit_type": "vp",
                    "msd_nzs_vp.recipient_total": "all",
                },
            ),
            name="msd_veterans_pension_recipients",
            contract="msd_veterans_pension_recipients",
            entity="person",
            measure="receives_veterans_pension",
            family="superannuation",
            reference_set=reference_set,
            status="requires_unsupported_veterans_pension",
            reason=VP_REASON,
            method_card=method_card,
        )
        vp["metadata"]["measurement_basis"] = (
            "June 2026 recipient snapshot stock; NZS and VP remain distinct"
        )
        destination.append(vp)
    targets.extend(_msd_subnational_main_benefit_rows(inventory))
    targets.extend(_nz_super_breakdown_rows(inventory, nz_super_members))
    targets.extend(_treasury_benefit_expenditure_rows(inventory, nz_super_members))
    targets.extend(_wff_rows(inventory))
    targets.extend(_accommodation_supplement_rows(inventory))
    documents = {}
    for reference_set, rows, filename in (
        ("calibration", targets, "target_references.json"),
        ("precal", precal, "precal_references.json"),
    ):
        documents[filename] = {
            "country": "nz",
            "reference_set": reference_set,
            "description": "Generated by tools/generate_nz_target_references.py from the pinned Chronicle feed. Size and tenure require d1886 profile resolution; demography uses prepared columns and TA ERP is support input. Named parked rows refuse direct compilation. No observation is carried by a reference.",
            "allowed_value_operations": [
                "identity",
                "rolled_forward_by_ratio",
                "allocated_residual_by_ratio",
                "linear_combination",
                "scaled_by_ratio",
                "sum",
            ]
            if reference_set == "calibration"
            else ["identity", "sum"],
            "target_references": rows,
            "target_profile": {"schema_version": 1, "hierarchy_reconciliations": []},
        }
    documents["mass_references.json"] = {
        "country": "nz",
        "reference_set": "mass",
        "description": "CREATE scales design weights to Stats NZ's national June 2025 estimated resident population under H8; this unfiltered person count supplies mass, not a calibration row.",
        "target_references": [
            _reference(
                erp["NZ"][2025],
                name="stats_nz_national_erp_june_2025",
                contract="national_erp",
                entity="person",
                measure="people",
                family="demography",
                reference_set="mass",
                method_card="MC5",
                label="New Zealand estimated resident population, June 2025",
            )
        ],
    }
    documents["income_diagnostic_references.json"] = {
        "country": "nz",
        "reference_set": "diagnostic",
        "executable": False,
        "description": (
            "Generated by tools/generate_nz_target_references.py. R2C-4: the 474 "
            "native IRD TY2024 taxable-income rows (237 people and 237 totals, "
            "rows 8-244) are non-executable diagnostic selectors. No compiler, "
            "profile or gate reads this document; the 24 coarse stand-in rows in "
            "target_references.json replace them in the calibration roster, and "
            "the native-band report (G8-x) compares each coarse band with them."
        ),
        "diagnostic_references": native_income,
    }
    documents["rent_bands.json"] = rent_bands
    documents["holdout_references.json"] = _holdout_references()
    documents["entitlement_comparators.json"] = _entitlement_comparators(inventory)
    documents["reference_selection.json"] = _reference_selection(documents)
    documents["calibration_bindings.json"] = calibration_bindings()
    documents["reference_profiles.json"] = _reference_profiles(
        inventory, targets, family_declaration
    )
    documents["reference_intervals.json"] = _reference_intervals(inventory)
    documents["reference_inventory.json"] = _receipts(
        inventory, erp, documents, feed_pin, ta_facts, family_declaration
    )
    return documents


def _accommodation_supplement_rows(inventory):
    """Pin active v1 Accommodation Supplement recipient count and FY2026/27 expenditure."""
    recipients_fact = inventory.one(
        "msd_benefit_statistics.month2026_06.national_supplementary_assistance",
        measure="recipients",
        geography="NZ",
        dimensions={"msd_supplementary_assistance_type": "accommodation_supplement"},
    )
    recipients_row = _reference(
        recipients_fact,
        name="msd_accommodation_supplement_recipients_national",
        contract="msd_accommodation_supplement_recipients",
        entity="family",
        measure="accommodation_supplement_entitled_precal_indicator",
        family="accommodation_supplement",
        period="2026-06",
        label="June 2026 MSD Accommodation Supplement recipients (national)",
    )
    recipients_row["metadata"]["measurement_basis"] = (
        "June 2026 MSD national Accommodation Supplement recipient snapshot "
        "stock (363,309) matched against pre-calibration statutory family "
        "Accommodation Supplement eligibility indicator (100% observable-pool "
        "statutory entitlement on the US donor, where omitted boarders per MC8 "
        "and mortgage-principal housing costs already restrict the observable "
        "statutory pool below actual NZ paid caseload; MSD 2022 Income Support "
        "Survey Findings Pack 7 [M6] take-up rates are reserved for future NZ "
        "HES / boarder-enriched builds)."
    )
    expenditure_fact = inventory.one(
        "treasury.estimates.fy2026",
        measure="published_expenses_nzd",
        geography="NZ",
        dimensions={
            "amount_type": "Main Estimates",
            "benefit_expense_component": "Accommodation Assistance",
        },
    )
    expenditure_row = _reference(
        expenditure_fact,
        name="treasury_accommodation_assistance_expenditure",
        contract="treasury_accommodation_assistance_expenditure",
        entity="family",
        measure="accommodation_supplement_entitled_precal_annual",
        family="benefit_expenditure",
        period=2026,
        label="FY2026/27 Treasury Vote Social Development Main Estimates Accommodation Assistance expenditure",
    )
    expenditure_row["assertion_policy"] = "allow_source_projection"
    expenditure_row["metadata"]["measurement_basis"] = (
        "FY2026/27 Treasury Vote Social Development Main Estimates annual "
        "Accommodation Assistance appropriation (NZD 2,322,160,000) matched "
        "against 52-week annualised pre-calibration statutory family "
        "Accommodation Supplement entitlement (100% observable-pool statutory "
        "entitlement on the US donor, where omitted boarders per MC8 and "
        "mortgage-principal housing costs already restrict the observable "
        "statutory pool below the appropriation)."
    )
    return [recipients_row, expenditure_row]


def _holdout_references():
    """Return the honest empty v1 holdout document after lifting the v0 AS holdout."""
    return {
        "country": "nz",
        "reference_set": "holdout",
        "description": (
            "tools/generate_nz_target_references.py generates the NZ v1 holdout "
            "document. In steady state (v1, post-v0), New Zealand lifts the v0 "
            "permanent Accommodation Supplement holdout and calibrates paid AS "
            "recipients and FY2026/27 expenditure in target_references.json. "
            "Full-statutory-entitlement sensitivity comparators for post-calibration "
            "scenario bands (S0-S5, V1-VPT) live in entitlement_comparators.json; "
            "no permanent program holdout remains in v1."
        ),
        "allowed_value_operations": ["identity"],
        "target_references": [],
        "target_profile": {
            "schema_version": 1,
            "hierarchy_reconciliations": [],
        },
    }


def _entitlement_comparators(inventory):
    """Pin the post-calibration full-entitlement diagnostic comparators for S0-S5/V1-VPT."""
    document = json.loads(HOLDOUT_TEMPLATES.read_text())
    document["reference_set"] = "entitlement_comparator"
    document["description"] = (
        "tools/generate_nz_target_references.py generates NZ post-calibration "
        "full-statutory-entitlement diagnostic comparators for sensitivity "
        "scenarios S0-S5 and V1-VPT. H1 compares full-entitlement national "
        "positive-payment units with June 2026 MSD recipients and H2 compares "
        "annualised full-entitlement model dollars with historical FY2024/25 "
        "Accommodation Assistance expenditure. These are not held out from v1 "
        "calibration (paid AS recipients and FY2026/27 expenditure are active "
        "targets in target_references.json). The historical Treasury AN 24/01 "
        "comparator remains parked pending a pinned fact and scope review."
    )
    rows = document["target_references"]
    for row in rows:
        row["metadata"]["reference_set"] = "entitlement_comparator"
    recipients = next(
        row
        for row in rows
        if row["name"]
        in {
            "msd_accommodation_supplement_recipients_by_region",
            "msd_accommodation_supplement_recipients_national",
        }
    )
    recipients.update(
        {
            "name": "msd_accommodation_supplement_recipients_national",
            "ledger_selector": _selector(
                inventory.one(
                    "msd_benefit_statistics.month2026_06.national_supplementary_assistance",
                    measure="recipients",
                    geography="NZ",
                    dimensions={
                        "msd_supplementary_assistance_type": "accommodation_supplement"
                    },
                )
            ),
            "measure": "accommodation_supplement_positive_payment_indicator",
            "period": "2026-06",
            "notes": "H1 compares the June 2026 national recipient stock with family units whose full statutory accommodation_supplement_entitled_weekly_payment exceeds zero: the rounded payment where the engine judges the non-rate entitlement requirements to hold and, outside S5, the unit is not superannuitant. The declared positive-payment indicator counts each unit once, with factor 1; it never sums dollars. In v1 this is a post-calibration full-entitlement sensitivity comparator rather than an uncalibrated holdout, because target_references.json calibrates full statutory entitlement, with no take-up adjustment, to national AS recipients and FY2026/27 expenditure.",
        }
    )
    recipients["metadata"].update(
        {
            "activation_status": "active",
            "annualisation_factor": "1",
            "indicator_input_column": "accommodation_supplement_entitled_weekly_payment",
            "indicator_operator": "positive",
            "indicator_threshold": "0",
            "measurement_basis": "National positive-payment recipient count; June 2026 snapshot stock, not annual recipients or dollars.",
        }
    )
    expenditure = next(
        row
        for row in rows
        if row["name"] == "msd_annual_report_accommodation_assistance_expenditure"
    )
    expenditure.update(
        {
            "ledger_selector": _selector(
                inventory.one(
                    "msd.benefit_expenses.fy2024",
                    measure="actual_expenses_nzd",
                    geography="NZ",
                    dimensions={
                        "benefit_expense_component": "Accommodation Assistance"
                    },
                )
            ),
            "measure": "accommodation_supplement_entitled_weekly_payment",
            "notes": "H2 annualises full statutory accommodation_supplement_entitled_weekly_payment by 52 and compares model dollars with the historical fiscal-year 2024/25 Accommodation Assistance line in MSD Annual Report 2025. The published appropriation may cover more than Accommodation Supplement; this comparator makes no AS-only scope claim and never uprates the historical observation. The selector pins msd.benefit_expenses.fy2024 because the feed repeats this amount in another record set.",
        }
    )
    expenditure["metadata"].update(
        {
            "activation_status": "active",
            "annualisation_factor": "52",
            "measurement_basis": "Historical fiscal-year 2024/25 Accommodation Assistance expenditure versus annualised model dollars; no period alignment or AS-only scope claim.",
        }
    )
    return document


def _reference_selection(documents):
    """Exempt only rows that remain parked after the declared profile resolver."""
    resources = {}
    for filename in (
        "target_references.json",
        "precal_references.json",
        "holdout_references.json",
        "entitlement_comparators.json",
        "mass_references.json",
    ):
        exemptions = []
        for row in documents[filename]["target_references"]:
            metadata = row["metadata"]
            status = metadata["activation_status"]
            # Non-99 tenure has complete d1886 transformations. Its effective
            # profile rows activate; raw unresolved rows cannot compile directly.
            if status in {"active", "requires_reference_profile_resolution"}:
                continue
            # The coarse stand-in rows stay parked until composition proves
            # their measurement producer; no exemption hides them (R2C-1).
            if row["metadata"].get("required_measurement_binding"):
                continue
            if row["name"] == "treasury_an24_01_accommodation_supplement_fiscal_total":
                reason = "G8-w3b keeps H3 outside its comparison requests. Activation needs a pinned fact and reviewed scope for the existing Treasury row; G8-y owns the closing step."
            else:
                reason = metadata["parking_reason"]
            exemptions.append(
                {"name": row["name"], "activation_status": status, "reason": reason}
            )
        resources[filename.removesuffix(".json")] = {"exempt": exemptions}
    return {"schema_version": 1, "resources": resources}


def _national_upper_dollars(row):
    if row == 9:
        return 100
    if row == 10:
        return 1000
    if 11 <= row <= 209:
        return 1000 * (row - 9)
    if 210 <= row <= 229:
        return 200000 + 5000 * (row - 209)
    if 230 <= row <= 243:
        return 300000 + 50000 * (row - 229)
    if row == 244:
        return None
    raise ValueError(f"No national taxable-income cut for row {row}")


def _age_upper_dollars(row):
    if row == 7:
        return 100
    if row == 8:
        return 1000
    if 9 <= row <= 187:
        return 1000 * (row - 7)
    if row == 188:
        return None
    raise ValueError(f"No age-table taxable-income cut for row {row}")


def _label_bounds(label):
    """Read a published band label as (lower, upper) dollars; upper None is open."""
    if label == "nil":
        return None
    match = re.fullmatch(r"\$([\d,]+(?:\.\d+)?)\s*-\s*\$([\d,]+)", label)
    if match:
        lower, upper = match.groups()
        return Decimal(lower.replace(",", "")), Decimal(upper.replace(",", ""))
    match = re.fullmatch(r"Over \$([\d,]+)", label)
    if match:
        return Decimal(match.group(1).replace(",", "")), None
    raise ValueError(f"Unreadable taxable-income band label {label!r}")


def _band_labels(facts, rows):
    labels = {}
    for fact in facts:
        if fact["layout"]["table_record_kind"] != "detail":
            continue
        row = fact["layout"]["source_row_id"]
        label = fact["dimensions"]["taxable_income_band_source_label"]
        if labels.setdefault(row, label) != label:
            raise ValueError(f"Taxable-income row {row} has inconsistent labels")
    if tuple(sorted(labels, key=lambda row: int(row[4:]))) != rows:
        raise ValueError("Taxable-income detail rows differ from the reviewed roster")
    return labels


def _interval_table(table_id, rows, labels, upper_dollars, locator, companions):
    """Generate cuts from the row formulas and check them against the labels."""
    bands, previous, shared = [], Decimal(0), []
    for row_id in rows:
        row = int(row_id.removeprefix("row_"))
        label = labels[row_id]
        bounds = _label_bounds(label)
        indicator = (
            f"taxable_income_band_{row_id}_indicator"
            if table_id == IRD_NATIONAL_TABLE
            else f"taxable_income_age_table_band_{row_id}_indicator"
        )
        band = {"id": row_id}
        if bounds is None:
            if row_id != rows[0]:
                raise ValueError("Only the first taxable-income row is nil")
            band.update(kind="nil")
        else:
            upper = upper_dollars(row)
            lower, published_upper = bounds
            if published_upper != (None if upper is None else Decimal(upper)):
                raise ValueError(f"Row {row_id} label {label!r} disagrees with its cut")
            if lower == previous:
                shared.append(row_id)
            elif lower != previous + (Decimal("0.01") if previous == 0 else 1):
                raise ValueError(f"Row {row_id} label {label!r} leaves a gap")
            band.update(
                kind="positive", upper_cent=None if upper is None else upper * 100
            )
            if upper is not None:
                previous = Decimal(upper)
        band.update(indicator=indicator, source_label=label)
        if companions:
            band.update(
                count_reference=f"ird_taxable_income_people_by_band__{row_id}",
                amount_reference=f"ird_taxable_income_total_by_band__{row_id}",
            )
        bands.append(band)
    # "Over $X" names its own lower cut, so the open tail is not a shared label.
    shared = tuple(row for row in shared if row != rows[-1])
    if shared != IRD_SHARED_ENDPOINT_ROWS[table_id]:
        raise ValueError(f"{table_id} shared endpoint rows changed: {shared}")
    return {
        "id": table_id,
        "entity": "person",
        "currency": "NZD",
        "input_unit": "integer_cent",
        "income_column": IRD_PROXY_INCOME_COLUMN,
        "universe_column": IRD_PROXY_UNIVERSE_COLUMN,
        "source_period": 2024,
        "target_period": 2027,
        "positive_band_closure": "right",
        "nil_band": "present",
        "negative_income_policy": "floor_zero",
        "first_lower_cut_cents": 0,
        "source_locator": locator,
        "diagnostics": {
            "boundary_window_cents": 100,
            "alternative_positive_band_closure": "left",
        },
        "bands": bands,
    }


def _wage_upper_dollars(row):
    """Each wage row's published upper cut in dollars; None is the open tail."""
    if 7 <= row <= 206:
        return 1000 * (row - 6)
    if 207 <= row <= 226:
        return 200000 + 5000 * (row - 206)
    if 227 <= row <= 240:
        return 300000 + 50000 * (row - 226)
    if row == 241:
        return None
    raise ValueError(f"No wage-and-salary cut for row {row}")


def _wage_label_bounds(label):
    """Read a wage label as (lower, upper) dollars; IRD spells $1,000,000 "$1 million"."""
    return _label_bounds(re.sub(r"\$1 million$", "$1,000,000", " ".join(label.split())))


def wage_interval_table(labels):
    """Generate the wage cuts from the row formulas and check every label.

    Labels must tile (0, $1,000,000] with no gap, from "$1 - $1,000" to the
    open tail. Exactly the three reviewed rows repeat the previous row's
    upper endpoint; the right-closed cuts give each shared endpoint to the
    lower band.
    """
    if tuple(sorted(labels, key=lambda row: int(row[4:]))) != WAGE_ROWS:
        raise ValueError("Wage detail rows differ from the reviewed rows 7-241")
    bands, previous, shared = [], Decimal(0), []
    for row_id in WAGE_ROWS:
        row = int(row_id.removeprefix("row_"))
        label = labels[row_id]
        lower, published_upper = _wage_label_bounds(label)
        upper = _wage_upper_dollars(row)
        if published_upper != (None if upper is None else Decimal(upper)):
            raise ValueError(
                f"Wage row {row_id} label {label!r} disagrees with its cut"
            )
        if lower == previous and upper is not None:
            shared.append(row_id)
        elif lower != (previous if upper is None else previous + 1):
            raise ValueError(f"Wage row {row_id} label {label!r} leaves a gap")
        bands.append(
            {
                "id": row_id,
                "kind": "positive",
                "upper_cent": None if upper is None else upper * 100,
                "indicator": f"wage_salary_band_{row_id}_indicator",
                "source_label": label,
            }
        )
        if upper is not None:
            previous = Decimal(upper)
    if tuple(shared) != WAGE_SHARED_ENDPOINT_ROWS:
        raise ValueError(f"{WAGE_TABLE} shared endpoint rows changed: {shared}")
    return {
        "id": WAGE_TABLE,
        "entity": "person",
        "currency": "NZD",
        "input_unit": "integer_cent",
        "income_column": WAGE_INCOME_COLUMN,
        "universe_column": WAGE_UNIVERSE_COLUMN,
        "source_period": 2026,
        "target_period": 2027,
        "positive_band_closure": "right",
        "nil_band": "absent",
        "negative_income_policy": "refuse",
        "first_lower_cut_cents": 0,
        "source_locator": "ird_wage_salary_distribution.ty2026.income_bands rows 7-241",
        "diagnostics": {
            "boundary_window_cents": 100,
            "alternative_positive_band_closure": "left",
        },
        "description": (
            "National TY2026 wage-and-salary bands, rows 7-241: 200 bands of "
            "$1,000 to $200,000, 20 of $5,000 to $300,000, 14 of $50,000 to "
            "$1,000,000 and the open tail. Declared and validated only: no "
            "companions and no fit rows. " + WAGE_DISCLOSURE
        ),
        "bands": bands,
    }


def _wage_labels(inventory):
    labels = {}
    for fact in inventory.cells(
        "ird_wage_salary_distribution.ty2026.income_bands", measure="individuals"
    ):
        if fact["layout"]["table_record_kind"] != "detail":
            continue
        row = fact["layout"]["source_row_id"]
        label = fact["dimensions"]["wage_salary_band_source_label"]
        if labels.setdefault(row, label) != label:
            raise ValueError(f"Wage row {row} has inconsistent labels")
    return labels


def coarse_band_members():
    """Native rows of each coarse band: (band id, lower $, upper $, row ids).

    A native row joins the coarse band whose (lower, upper] holds its own
    upper cut; the open native tail joins the open coarse tail. Every coarse
    band must tile whole native rows (design 80 section 3: rows 50-244).
    """
    native = [
        (row_id, _national_upper_dollars(int(row_id.removeprefix("row_"))))
        for row_id in IRD_NATIONAL_ROWS[1:]
    ]
    bands, lower = [], IRD_STANDIN_FIRST_CUT_DOLLARS
    for index, upper in enumerate(IRD_STANDIN_CUTS_DOLLARS, start=1):
        members = [
            row_id
            for row_id, cut in native
            if (cut is None and upper is None)
            or (cut is not None and cut > lower and (upper is None or cut <= upper))
        ]
        if (
            upper is not None
            and _national_upper_dollars(int(members[-1].removeprefix("row_"))) != upper
        ):
            raise ValueError(f"Coarse band {index} does not end on a native cut")
        bands.append((f"b{index:02d}", lower, upper, tuple(members)))
        lower = upper
    covered = [row for *_, members in bands for row in members]
    expected = [
        row for row, cut in native if cut is None or cut > IRD_STANDIN_FIRST_CUT_DOLLARS
    ]
    if covered != expected:
        raise ValueError("Coarse bands do not tile the native rows above $40,000")
    return bands


def coarse_wage_band_members():
    """Native wage rows of each coarse band: (band id, lower $, upper $, row ids)."""
    native = [
        (row_id, _wage_upper_dollars(int(row_id.removeprefix("row_"))))
        for row_id in WAGE_ROWS
    ]
    bands, lower = [], 0
    for index, upper in enumerate(WAGE_STANDIN_CUTS_DOLLARS, start=1):
        members = [
            row_id
            for row_id, cut in native
            if (cut is None and upper is None)
            or (cut is not None and cut > lower and (upper is None or cut <= upper))
        ]
        if (
            upper is not None
            and _wage_upper_dollars(int(members[-1].removeprefix("row_"))) != upper
        ):
            raise ValueError(f"Coarse wage band {index} does not end on a native cut")
        bands.append((f"w{index:02d}", lower, upper, tuple(members)))
        lower = upper
    covered = [row for *_, members in bands for row in members]
    if tuple(covered) != WAGE_ROWS:
        raise ValueError("Coarse wage bands do not tile native rows 7-241")
    return bands


def coarse_wage_rows(count_facts, amount_facts):
    """The 14 summed count rows and 14 summed wage-amount rows for TY2026."""
    dimension = "wage_salary_band_source_label"
    rows = []
    specs = (
        ("count", count_facts, WAGE_STANDIN_COUNT, "people", "people"),
        (
            "money",
            amount_facts,
            WAGE_STANDIN_AMOUNT,
            WAGE_STANDIN_MEASURE,
            "total",
        ),
    )
    for band_id, lower, upper, members in coarse_wage_band_members():
        for kind, facts, contract, measure, label_kind in specs:
            row = _reference(
                facts[members[0]],
                name=f"{contract}__{band_id}",
                contract=contract,
                entity="person",
                measure=measure,
                family="wages_and_salaries",
                period=2027,
                status="requires_prerequisites",
                reason=WAGE_STANDIN_REASON,
                filter_column=f"ird_wage_salary_standin_band_{band_id}_indicator",
                label=f"TY2026-27 IRD wage and salary {label_kind} {_coarse_label(lower, upper)} (rows {members[0].removeprefix('row_')}-{members[-1].removeprefix('row_')})",
            )
            selector = row["ledger_selector"]
            selector.pop("aggregate_fact_key")
            labels = [facts[member]["dimensions"][dimension] for member in members]
            if len(set(labels)) != len(labels):
                raise ValueError(f"Coarse wage band {band_id} repeats a native label")
            selector["dimension_values"] = {dimension: labels}
            row["expected_member_count"] = len(members)
            if kind == "count":
                row["value_operation"] = "sum"
            row["metadata"].update(
                {
                    "reference_prerequisites": json.dumps(
                        [
                            "reference_profile:aging_index",
                            f"measurement:{WAGE_MEASUREMENT_BINDING}",
                        ],
                        separators=(",", ":"),
                    ),
                    "required_reference_profile": "aging_index",
                    "required_measurement_binding": WAGE_MEASUREMENT_BINDING,
                    "reference_value_kind": kind,
                    "interval_table_id": WAGE_STANDIN_TABLE,
                    "native_rows": ",".join(members),
                }
            )
            rows.append(row)
    return rows


def _coarse_wage_table():
    bands = []
    for band_id, lower, upper, members in coarse_wage_band_members():
        bands.append(
            {
                "id": band_id,
                "kind": "positive",
                "upper_cent": None if upper is None else upper * 100,
                "indicator": f"ird_wage_salary_standin_band_{band_id}_indicator",
                "source_label": f"{_coarse_label(lower, upper)}: native rows {members[0].removeprefix('row_')}-{members[-1].removeprefix('row_')}",
                "count_reference": f"{WAGE_STANDIN_COUNT}__{band_id}",
                "amount_reference": f"{WAGE_STANDIN_AMOUNT}__{band_id}",
            }
        )
    return {
        "id": WAGE_STANDIN_TABLE,
        "entity": "person",
        "currency": "NZD",
        "input_unit": "integer_cent",
        "income_column": WAGE_INCOME_COLUMN,
        "universe_column": WAGE_UNIVERSE_COLUMN,
        "source_period": 2026,
        "target_period": 2027,
        "positive_band_closure": "right",
        "nil_band": "absent",
        "negative_income_policy": "refuse",
        "first_lower_cut_cents": 0,
        "source_locator": "ird_wage_salary_distribution.ty2026.income_bands rows 7-241 (14 coarse bands)",
        "diagnostics": {
            "boundary_window_cents": 100,
            "alternative_positive_band_closure": "left",
            "support_household_entity": "household",
        },
        "description": (
            "Coarse TY2026 wage-and-salary bands tiling native rows 7-241 into "
            "14 calibration bands, scaled to TY2027 by the P1 ageing factor."
        ),
        "bands": bands,
    }


def coarse_age_income_rows(inventory):
    """38 joint TY2024 age-by-taxable-income count targets above $40,000."""
    by_age = {}
    for fact in inventory.cells(
        "ird_taxable_income_distribution.ty2024.age_by_income_band"
    ):
        if fact["layout"]["table_record_kind"] != "detail":
            continue
        age_label = fact["dimensions"]["age_band_source_label"]
        row_id = fact["layout"]["source_row_id"]
        by_age.setdefault(age_label, {})[row_id] = fact
    rows = []
    for age_code, age_label, measure_id, _, _ in IRD_AGE_INCOME_BANDS:
        age_facts = by_age[age_label]
        tiers = (
            IRD_AGE_INCOME_TIERS_15_19
            if age_code == "15_19"
            else IRD_AGE_INCOME_TIERS_ADULT
        )
        for tier_code, tier_label, row_ids, _ in tiers:
            first_fact = age_facts[row_ids[0]]
            if first_fact["observed_measure"]["source_measure_id"] != measure_id:
                raise ValueError(
                    f"Unexpected age-by-income measure for {age_label}: "
                    f"{first_fact['observed_measure']['source_measure_id']!r}"
                )
            labels = [
                age_facts[row_id]["dimensions"]["taxable_income_band_source_label"]
                for row_id in row_ids
            ]
            if len(set(labels)) != len(labels):
                raise ValueError(
                    f"Age-by-income cell {age_code}/{tier_code} repeats a label"
                )
            is_parked_youth = age_code == "15_19" and tier_code == "40k_60k"
            row = _reference(
                first_fact,
                name=f"{IRD_AGE_INCOME_CONTRACT}__a{age_code}__i{tier_code}",
                contract=IRD_AGE_INCOME_CONTRACT,
                entity="person",
                measure="people",
                family="income_by_age",
                period=2027,
                status="parked_donor_support_ratio_exceeds_weight_cap"
                if is_parked_youth
                else "requires_prerequisites",
                reason=YOUTH_INCOME_PARKING_REASON
                if is_parked_youth
                else IRD_STANDIN_REASON,
                filter_column=f"ird_age_{age_code}_income_{tier_code}_indicator",
                label=f"TY2026-27 IRD taxpayers age {age_label}, taxable income {tier_label}",
            )
            selector = row["ledger_selector"]
            selector.pop("aggregate_fact_key")
            selector["dimension_values"] = {
                "age_band_source_label": age_label,
                "taxable_income_band_source_label": labels,
            }
            row["expected_member_count"] = len(row_ids)
            row["value_operation"] = "sum"
            if is_parked_youth:
                row["metadata"].update(
                    {
                        "criticality": "diagnostic",
                        "reference_value_kind": "count",
                        "interval_table_id": IRD_STANDIN_TABLE,
                        "native_rows": ",".join(row_ids),
                    }
                )
            else:
                row["metadata"].update(
                    {
                        "reference_prerequisites": json.dumps(
                            [
                                "reference_profile:aging_index",
                                f"measurement:{IRD_MEASUREMENT_BINDING}",
                            ],
                            separators=(",", ":"),
                        ),
                        "required_reference_profile": "aging_index",
                        "required_measurement_binding": IRD_MEASUREMENT_BINDING,
                        "reference_value_kind": "count",
                        "interval_table_id": IRD_STANDIN_TABLE,
                        "native_rows": ",".join(row_ids),
                    }
                )
            rows.append(row)
    return rows


def _msd_subnational_main_benefit_rows(inventory):
    """210 subnational June 2026 MSD main-benefit targets with per-region/per-TA coherence."""
    national_program_facts = [
        inventory.one(
            "msd_benefit_statistics.month2026_06.working_age_benefit_totals",
            measure=f"{program}_recipients",
            geography="NZ",
            dimensions={
                "msd_main_benefit_age_status": "working_age",
                "msd_main_benefit_type": program,
            },
        )
        for program in PROGRAMS
    ]
    rows = []

    # 1. 48 Regional Council x Benefit Type (16 mainland regions x 3 programs),
    #    reconciled to exact national working-age program totals (409,236).
    reg_facts_by_region = {region: [] for region in REGIONS}
    for program, national_fact in zip(PROGRAMS, national_program_facts, strict=True):
        reg_facts = [
            inventory.one(
                "msd_benefit_statistics.month2026_06.working_age_regional_by_benefit",
                measure=f"{program}_recipients",
                geography=region,
                dimensions={
                    "msd_main_benefit_age_status": "working_age",
                    "msd_main_benefit_type": program,
                },
            )
            for region in REGIONS
        ]
        reg_denom = _selector(reg_facts[0])
        reg_denom.update(
            geography_id=[fact["geography"]["id"] for fact in reg_facts],
            aggregate_fact_key=[fact["aggregate_fact_key"] for fact in reg_facts],
        )
        program_label = program.replace("_", " ")
        for region, fact in zip(REGIONS, reg_facts, strict=True):
            reg_facts_by_region[region].append(fact)
            row = _reference(
                fact,
                name=f"msd_{program}_recipients__r{region}",
                contract="msd_main_benefit_recipients_by_program_region",
                entity="person",
                measure=f"receives_{program}",
                family="main_benefits",
                filter_column=f"person_region_{region}_indicator",
                label=(
                    f"June 2026 MSD {program_label} recipients, "
                    f"{fact['geography']['name']} (reconciled to national working-age total)"
                ),
            )
            row.update(
                value_operation="scaled_by_ratio",
                value_operands=[
                    {
                        "role": "base",
                        "max_ratio": MSD_SUBNATIONAL_RECONCILIATION_MAX_RATIO,
                    },
                    {"role": "numerator", **_selector(national_fact)},
                    {
                        "role": "denominator",
                        "expected_member_count": len(reg_facts),
                        **reg_denom,
                    },
                ],
                notes=(
                    "June 2026 MSD Regional Council working-age recipient stock "
                    "reconciled proportionally to the national working-age program "
                    "total so the 16 mainland regions allocate MSD Other/Regional "
                    "Council Unknown and sum exactly to the national program total."
                ),
            )
            row["metadata"]["measurement_basis"] = (
                "June 2026 MSD Regional Council working-age recipient snapshot stock "
                "reconciled proportionally to national working-age program total."
            )
            rows.append(row)

    # Per-region 3-benefit (JS + SPS + SLP) numerator selectors shared by the
    # regional gender and regional age partitions so every region closes exactly:
    # sum(region sex) == sum(region age) == region (JS + SPS + SLP).
    reg_3benefit_numerators = {}
    for region in REGIONS:
        region_program_facts = reg_facts_by_region[region]
        numerator = _selector(region_program_facts[0])
        numerator.update(
            source_measure_id=[f"{program}_recipients" for program in PROGRAMS],
            aggregate_fact_key=[
                fact["aggregate_fact_key"] for fact in region_program_facts
            ],
            dimension_values={
                "msd_main_benefit_age_status": "working_age",
                "msd_main_benefit_type": list(PROGRAMS),
            },
        )
        reg_3benefit_numerators[region] = numerator

    # 2. 32 Regional Council x Gender (16 mainland regions x female/male),
    #    reconciled per region to that region's 3 modeled benefits (total 405,351).
    for region in REGIONS:
        reg_sex_facts = [
            inventory.one(
                "msd_benefit_statistics.month2026_06.working_age_regional_recipient_characteristics",
                measure=f"{sex}_recipients",
                geography=region,
                dimensions={
                    "msd_main_benefit_age_status": "working_age",
                    "msd_main_benefit_type": "all_main_benefits",
                    "msd_main_benefit_gender": sex,
                },
            )
            for sex in NZS_SEX_GROUPS
        ]
        sex_denom = _selector(reg_sex_facts[0])
        sex_denom.update(
            source_measure_id=[f"{sex}_recipients" for sex in NZS_SEX_GROUPS],
            aggregate_fact_key=[fact["aggregate_fact_key"] for fact in reg_sex_facts],
            dimension_values={
                "msd_main_benefit_age_status": "working_age",
                "msd_main_benefit_type": "all_main_benefits",
                "msd_main_benefit_gender": list(NZS_SEX_GROUPS),
            },
        )
        for sex, fact in zip(NZS_SEX_GROUPS, reg_sex_facts, strict=True):
            row = _reference(
                fact,
                name=f"msd_main_benefit_recipients__r{region}__sex_{sex}",
                contract="msd_main_benefit_recipients_by_region_sex",
                entity="person",
                measure="receives_any_main_benefit",
                family="main_benefits",
                filter_column=f"person_region_{region}_sex_{sex}_indicator",
                label=(
                    f"June 2026 MSD working-age main-benefit recipients, "
                    f"{fact['geography']['name']}, {sex} (reconciled to regional 3-benefit total)"
                ),
            )
            row.update(
                value_operation="scaled_by_ratio",
                value_operands=[
                    {
                        "role": "base",
                        "max_ratio": MSD_SUBNATIONAL_RECONCILIATION_MAX_RATIO,
                    },
                    {
                        "role": "numerator",
                        "expected_member_count": len(PROGRAMS),
                        **reg_3benefit_numerators[region],
                    },
                    {
                        "role": "denominator",
                        "expected_member_count": len(reg_sex_facts),
                        **sex_denom,
                    },
                ],
                notes=(
                    "June 2026 MSD Regional Council working-age all-main-benefits "
                    "recipient stock by gender scaled per region to that region's "
                    "modeled three-benefit total (Jobseeker Support + Sole Parent "
                    "Support + Supported Living Payment) so each region's female+male "
                    "sum equals its modeled 3-benefit total without distorting "
                    "gender-diverse shares across regions."
                ),
            )
            row["metadata"]["measurement_basis"] = (
                "June 2026 MSD Regional Council working-age recipient snapshot stock by "
                "gender reconciled per region to regional modeled 3-benefit total."
            )
            rows.append(row)

    # 3. 64 Regional Council x Age Group (16 mainland regions x 4 working-age bands),
    #    reconciled per region to that region's 3 modeled benefits (total 405,351).
    for region in REGIONS:
        reg_age_facts = [
            inventory.one(
                "msd_benefit_statistics.month2026_06.working_age_regional_recipient_characteristics",
                measure=f"age_{code}_recipients",
                geography=region,
                dimensions={
                    "msd_main_benefit_age_group_source_label": age_label,
                    "msd_main_benefit_age_status": "working_age",
                    "msd_main_benefit_type": "all_main_benefits",
                },
            )
            for code, age_label, _, _ in RECEIPT_AGES
        ]
        age_denom = _selector(reg_age_facts[0])
        age_denom.update(
            source_measure_id=[
                f"age_{code}_recipients" for code, _, _, _ in RECEIPT_AGES
            ],
            aggregate_fact_key=[fact["aggregate_fact_key"] for fact in reg_age_facts],
            dimension_values={
                "msd_main_benefit_age_group_source_label": [
                    age_label for _, age_label, _, _ in RECEIPT_AGES
                ],
                "msd_main_benefit_age_status": "working_age",
                "msd_main_benefit_type": "all_main_benefits",
            },
        )
        for (code, age_label, _, _), fact in zip(
            RECEIPT_AGES, reg_age_facts, strict=True
        ):
            row = _reference(
                fact,
                name=f"msd_main_benefit_recipients__r{region}__age_{code}",
                contract="msd_main_benefit_recipients_by_region_age",
                entity="person",
                measure="receives_any_main_benefit",
                family="main_benefits",
                filter_column=f"person_region_{region}_age_{code}_indicator",
                label=(
                    f"June 2026 MSD working-age main-benefit recipients, "
                    f"{fact['geography']['name']}, {age_label} (reconciled to regional 3-benefit total)"
                ),
            )
            row.update(
                value_operation="scaled_by_ratio",
                value_operands=[
                    {"role": "base"},
                    {
                        "role": "numerator",
                        "expected_member_count": len(PROGRAMS),
                        **reg_3benefit_numerators[region],
                    },
                    {
                        "role": "denominator",
                        "expected_member_count": len(reg_age_facts),
                        **age_denom,
                    },
                ],
                notes=(
                    "June 2026 MSD Regional Council working-age all-main-benefits "
                    "recipient stock by age group scaled per region to that region's "
                    "modeled three-benefit total (Jobseeker Support + Sole Parent "
                    "Support + Supported Living Payment) so every region's age-group "
                    "sum equals its gender sum and modeled 3-benefit total."
                ),
            )
            row["metadata"]["measurement_basis"] = (
                "June 2026 MSD Regional Council working-age recipient snapshot stock by "
                "age group reconciled per region to regional modeled 3-benefit total."
            )
            rows.append(row)

    # 4. 66 Territorial Authority total working-age main-benefit recipients:
    #    exact per-TA sum of the 3 modeled benefits (JS + SPS + SLP = 406,557).
    for ta_code in NAMED_NZ_SUPER_TA_CODES:
        ta_bt_facts = [
            inventory.one(
                "msd_benefit_statistics.month2026_06.working_age_ta_by_benefit",
                measure=f"{program}_recipients",
                geography=f"nz-ta-{ta_code}",
                dimensions={
                    "msd_main_benefit_age_status": "working_age",
                    "msd_main_benefit_type": program,
                },
            )
            for program in PROGRAMS
        ]
        row = _reference(
            ta_bt_facts[0],
            name=f"msd_main_benefit_recipients__ta{ta_code}",
            contract="msd_main_benefit_recipients_by_ta",
            entity="person",
            measure="receives_any_main_benefit",
            family="main_benefits",
            filter_column=f"ta_{ta_code}_indicator",
            label=(
                f"June 2026 MSD working-age modeled main-benefit recipients (JS + SPS + SLP), "
                f"{ta_bt_facts[0]['geography']['name']} (TA {ta_code})"
            ),
        )
        row["ledger_selector"].update(
            source_measure_id=[f"{program}_recipients" for program in PROGRAMS],
            aggregate_fact_key=[fact["aggregate_fact_key"] for fact in ta_bt_facts],
            dimension_values={
                "msd_main_benefit_age_status": "working_age",
                "msd_main_benefit_type": list(PROGRAMS),
            },
        )
        row.update(
            value_operation="sum",
            expected_member_count=len(PROGRAMS),
            notes=(
                "June 2026 MSD Territorial Authority working-age modeled "
                "three-benefit recipient stock (exact sum of Jobseeker Support + "
                "Sole Parent Support + Supported Living Payment per TA, excluding "
                "unmodelled other_main_benefits_incl_youth_payment)."
            ),
        )
        row["metadata"]["measurement_basis"] = (
            "June 2026 MSD Territorial Authority working-age recipient snapshot "
            "stock summed directly across the three modeled main benefits."
        )
        rows.append(row)

    return rows


def _nz_super_breakdown_rows(inventory, nz_super_members):
    """66 TA2025 NZ Super counts + 4 domestic-scoped age groups + 2 sex totals."""
    rows = []
    for fact in nz_super_members:
        ta_code = fact["geography"]["id"].removeprefix("nz-ta-")
        is_west_coast = ta_code in WEST_COAST_NZS_PARKED_TA_CODES
        row = _reference(
            fact,
            name=f"msd_nz_super_recipients__ta{ta_code}",
            contract="msd_nz_super_recipients_by_ta",
            entity="person",
            measure="receives_nz_super",
            family="superannuation",
            status="parked_vintage_gap_nzs2026_exceeds_erp2025_65plus"
            if is_west_coast
            else "active",
            reason=WEST_COAST_NZS_PARKING_REASON if is_west_coast else None,
            filter_column=f"ta_{ta_code}_indicator",
            label=f"June 2026 NZ Super recipients, {fact['geography']['name']} (TA {ta_code})",
        )
        if is_west_coast:
            row["metadata"]["criticality"] = "diagnostic"
        row["metadata"]["measurement_basis"] = (
            "June 2026 MSD Territorial Authority recipient snapshot stock."
        )
        rows.append(row)
    nzs_numerator = _selector(nz_super_members[0])
    nzs_numerator.update(
        geography_id=[fact["geography"]["id"] for fact in nz_super_members],
        aggregate_fact_key=[fact["aggregate_fact_key"] for fact in nz_super_members],
    )
    age_dim = "msd_nzs_vp.age_group"
    age_denom_fact = inventory.one(
        "msd_nzs_vp.june2026.age_group",
        measure="nzs_recipients",
        geography="NZ",
        dimensions={"msd_nzs_vp.benefit_type": "nzs", age_dim: "65_69"},
    )
    age_denom = _selector(age_denom_fact, pin_key=False)
    age_denom["dimension_values"] = {
        "msd_nzs_vp.benefit_type": "nzs",
        age_dim: list(NZS_AGE_DENOMINATOR_MEMBERS),
    }
    for age_code, members, _, _, age_label in NZS_AGE_GROUPS:
        first_fact = inventory.one(
            "msd_nzs_vp.june2026.age_group",
            measure="nzs_recipients",
            geography="NZ",
            dimensions={"msd_nzs_vp.benefit_type": "nzs", age_dim: members[0]},
        )
        for member in members:
            inventory.one(
                "msd_nzs_vp.june2026.age_group",
                measure="nzs_recipients",
                geography="NZ",
                dimensions={"msd_nzs_vp.benefit_type": "nzs", age_dim: member},
            )
        row = _reference(
            first_fact,
            name=f"msd_nz_super_recipients__age_{age_code}",
            contract="msd_nz_super_recipients_by_age",
            entity="person",
            measure="receives_nz_super",
            family="superannuation",
            filter_column=f"nzs_age_{age_code}_indicator",
            label=f"June 2026 NZ Super recipients aged {age_label} (named-TA domestic scope)",
        )
        base_operand = {"role": "base"}
        if len(members) > 1:
            row["ledger_selector"].pop("aggregate_fact_key")
            row["ledger_selector"]["dimension_values"] = {
                "msd_nzs_vp.benefit_type": "nzs",
                age_dim: list(members),
            }
            base_operand["expected_member_count"] = len(members)
        row.update(
            value_operation="scaled_by_ratio",
            value_operands=[
                base_operand,
                {
                    "role": "numerator",
                    "expected_member_count": NZ_SUPER_TA_MEMBER_COUNT,
                    **nzs_numerator,
                },
                {
                    "role": "denominator",
                    "expected_member_count": len(NZS_AGE_DENOMINATOR_MEMBERS),
                    **age_denom,
                },
            ],
            notes=(
                "June 2026 MSD NZ Super recipients by age group scaled by the "
                "named-TA2025 domestic share (66 named TAs over age 65+ total) so "
                "the four domestic age groups sum to msd_nz_super_recipients."
            ),
        )
        row["metadata"]["measurement_basis"] = (
            "June 2026 MSD NZ Super recipient stock scaled to domestic named-TA scope."
        )
        rows.append(row)
    sex_dim = "msd_nzs_vp.gender"
    sex_denom_fact = inventory.one(
        "msd_nzs_vp.june2026.gender",
        measure="nzs_recipients",
        geography="NZ",
        dimensions={"msd_nzs_vp.benefit_type": "nzs", sex_dim: "female"},
    )
    sex_denom = _selector(sex_denom_fact, pin_key=False)
    sex_denom["dimension_values"] = {
        "msd_nzs_vp.benefit_type": "nzs",
        sex_dim: list(NZS_SEX_GROUPS),
    }
    for sex in NZS_SEX_GROUPS:
        fact = inventory.one(
            "msd_nzs_vp.june2026.gender",
            measure="nzs_recipients",
            geography="NZ",
            dimensions={"msd_nzs_vp.benefit_type": "nzs", sex_dim: sex},
        )
        row = _reference(
            fact,
            name=f"msd_nz_super_recipients__sex_{sex}",
            contract="msd_nz_super_recipients_by_sex",
            entity="person",
            measure="receives_nz_super",
            family="superannuation",
            filter_column=f"sex_{sex}_indicator",
            label=f"June 2026 NZ Super recipients, {sex} (named-TA domestic scope)",
        )
        row.update(
            value_operation="scaled_by_ratio",
            value_operands=[
                {"role": "base"},
                {
                    "role": "numerator",
                    "expected_member_count": NZ_SUPER_TA_MEMBER_COUNT,
                    **nzs_numerator,
                },
                {
                    "role": "denominator",
                    "expected_member_count": len(NZS_SEX_GROUPS),
                    **sex_denom,
                },
            ],
            notes=(
                "June 2026 MSD NZ Super recipients by sex scaled by the named-TA2025 "
                "domestic share (66 named TAs over female+male total) so the two "
                "domestic sex rows sum to msd_nz_super_recipients."
            ),
        )
        row["metadata"]["measurement_basis"] = (
            "June 2026 MSD NZ Super recipient stock scaled to domestic named-TA scope."
        )
        rows.append(row)
    return rows


def _coarse_label(lower, upper):
    return f"${lower:,} - ${upper:,}" if upper is not None else f"Over ${lower:,}"


def _wff_income_bands():
    lower = None
    for index, upper in enumerate((*WFF_INCOME_CUTS, None), start=1):
        yield f"b{index:02d}", lower, upper
        lower = upper


def wff_child_filters():
    """Child counts use fixed bounds. Income bands use the selected aging profile."""
    return {
        f"wff_children_{code}_indicator": (
            "n_dependent_children",
            count - 1,
            count if len(members) == 1 else None,
        )
        for count, (code, members) in enumerate(WFF_CHILD_COUNTS, start=1)
    }


def _wff_rows(inventory):
    """Pin 3 active + 1 diagnostic FY2026/27 Vote Revenue WFF dollar rows + 43 parked IRD counts."""
    rows = []

    for name, component, measure, label, active in TREASURY_WFF_EXPENSES:
        fact = inventory.one(
            "treasury.estimates.revenue.benefits.fy2026",
            measure="published_expenses_nzd",
            geography="NZ",
            dimensions={
                "amount_type": "Main Estimates",
                "benefit_expense_component": component,
            },
        )
        row = _reference(
            fact,
            name=name,
            contract="treasury_wff_expenditure",
            entity="family",
            measure=measure,
            family="working_for_families",
            status="active" if active else "parked_tiny_hours_sensitive_credit",
            reason=None if active else WFF_MFTC_PARKING_REASON,
            period=2026,
            label=label,
        )
        row["assertion_policy"] = "allow_source_projection"
        row["metadata"]["measurement_basis"] = (
            "FY2026/27 Treasury Vote Revenue Main Estimates annual credit "
            "appropriation (NZD) matched against take-up-adjusted annual paid "
            "family Working for Families transfers (100% take-up for MSD "
            "main-benefit families; 80% non-benefit core WFF midpoint per "
            "McLeod & Wilson 2022; 97% non-benefit Best Start per MSD evaluation)."
        )
        if not active:
            row["metadata"]["criticality"] = "diagnostic"
        rows.append(row)

    def add(
        facts,
        *,
        name,
        contract,
        measure,
        label,
        filter_column=None,
        counted="families whose take-up-adjusted TY2027 payment is positive",
    ):
        row = _reference(
            facts[0],
            name=name,
            contract=contract,
            entity=facts[0]["entity"]["name"],
            measure=measure,
            family="working_for_families",
            status="parked_policy_shift_or_takeup",
            reason=WFF_PARKING_REASON,
            filter_column=filter_column,
            label=f"IRD TY2024 {label}",
        )
        row["metadata"]["measurement_basis"] = (
            "IRD TY2024 claims with non-zero final entitlement, compared with "
            f"{counted}. "
            "Counts retain their source levels."
        )
        row["metadata"]["criticality"] = "diagnostic"
        if len(facts) > 1:
            row.update(value_operation="sum", expected_member_count=len(facts))
            row["ledger_selector"]["aggregate_fact_key"] = [
                fact["aggregate_fact_key"] for fact in facts
            ]
        rows.append(row)
        return row["ledger_selector"]

    for credit in (*WFF_INCOME_CREDITS, "mftc"):
        fact = inventory.one(
            "ird_wff_statistics.ty2024.recipient_families",
            measure=f"{credit}_recipient_families",
            geography="NZ",
            dimensions={
                "wff_credit_component": "any" if credit == "wff" else credit,
                "wff_entitlement_status": "nonzero",
            },
        )
        add(
            [fact],
            name=f"ird_{credit}_recipient_families",
            contract="ird_wff_recipient_families",
            measure=f"receives_{credit}",
            label=fact["layout"]["measure_label"],
        )
    children = inventory.one(
        "ird_wff_statistics.ty2024.supported_children",
        measure="wff_supported_children",
        geography="NZ",
        dimensions={},
    )
    add(
        [children],
        name="ird_wff_supported_children",
        contract="ird_wff_supported_children",
        measure="wff_supported_child",
        label=children["layout"]["measure_label"],
        counted="supported children in families whose take-up-adjusted TY2027 "
        "payment is positive",
    )

    for code, members in WFF_CHILD_COUNTS:
        measures = [f"wff_families_{member}" for member in members]
        facts = [
            inventory.one(
                "ird_wff_statistics.ty2024.recipient_families_by_child_count",
                measure=measure,
                geography="NZ",
                dimensions={},
            )
            for measure in measures
        ]
        count = code.replace("_plus", "+")
        selector = add(
            facts,
            name=f"ird_wff_recipient_families__children_{code}",
            contract="ird_wff_recipient_families_by_child_count",
            measure="receives_wff",
            filter_column=f"wff_children_{code}_indicator",
            label=f"WFF recipient families with {count} supported "
            + ("child" if code == "1" else "children"),
        )
        if len(measures) > 1:
            selector["source_measure_id"] = measures

    for band, lower, upper in _wff_income_bands():
        # The last numeric label closes the $175,001-$180,000 band. IRD's
        # separate 180,000+ text label is the open tail. Omit Unknown** and All.
        labels = list(range((lower or 0) + 5_000, (upper or 180_000) + 1, 5_000))
        if upper is None:
            labels.append("180,000+")
        if lower is None:
            bounds = f"up to ${upper:,}"
        elif upper is None:
            bounds = f"over ${lower:,}"
        else:
            bounds = f"over ${lower:,} and up to ${upper:,}"
        for credit in WFF_INCOME_CREDITS:
            facts = [
                inventory.one(
                    "ird_wff_statistics.ty2024.income_distribution",
                    measure=f"{credit}_recipient_families",
                    geography="NZ",
                    dimensions={
                        "wff_credit_component": "any" if credit == "wff" else credit,
                        WFF_INCOME_DIMENSION: label,
                    },
                )
                for label in labels
            ]
            selector = add(
                facts,
                name=f"ird_{credit}_recipient_families_by_family_income_band__{band}",
                contract="ird_wff_recipient_families_by_family_income_band",
                measure=f"receives_{credit}",
                filter_column=f"wff_income_{band}_indicator",
                label=f"{credit.upper()} recipient families with scheme income {bounds}",
            )
            selector["dimension_values"][WFF_INCOME_DIMENSION] = labels
    return rows


def _treasury_benefit_expenditure_rows(inventory, nz_super_members):
    """Calculated FY2025/26 Treasury Main Estimates benefit expenditure targets."""
    rows = []
    for name, component, measure, label in TREASURY_BENEFIT_EXPENSES:
        fact = inventory.one(
            "treasury.estimates.fy2026",
            measure="published_expenses_nzd",
            geography="NZ",
            dimensions={
                "amount_type": "Main Estimates",
                "benefit_expense_component": component,
            },
        )
        is_parked_sps = name == "treasury_sole_parent_support_expenditure"
        row = _reference(
            fact,
            name=name,
            contract="treasury_benefit_expenditure",
            entity="person",
            measure=measure,
            family="benefit_expenditure",
            status="parked_fiscal_year_indexation_vs_snapshot_rate_ceiling"
            if is_parked_sps
            else "active",
            reason=SPS_EXPENDITURE_PARKING_REASON if is_parked_sps else None,
            period=2026,
            label=label,
        )
        if is_parked_sps:
            row["metadata"]["criticality"] = "diagnostic"
        row["assertion_policy"] = "allow_source_projection"
        if component == "Winter Energy Payment":
            row["notes"] = (
                "The Treasury appropriation also covers Veteran's Pension, Emergency "
                "Benefit, Youth Payment, Young Parent Payment, Jobseeker Support "
                "Student Hardship and Emergency Maintenance Allowance. The model "
                "omits these groups (estimated 1–2% scope difference)."
            )
        row["metadata"]["measurement_basis"] = (
            "FY2025/26 Treasury Main Estimates annual benefit appropriation (NZD) "
            + (
                "matched against the model payment for one winter per eligible family."
                if component == "Winter Energy Payment"
                else "matched against model annual gross benefit transfers."
            )
        )
        rows.append(row)
    nzs_fact = inventory.one(
        "treasury.estimates.fy2026",
        measure="published_expenses_nzd",
        geography="NZ",
        dimensions={
            "amount_type": "Main Estimates",
            "benefit_expense_component": "New Zealand Superannuation",
        },
    )
    nzs_national = inventory.one(
        MSD_PENSION_TOTAL,
        measure="nzs_recipients",
        geography="NZ",
        dimensions={
            "msd_nzs_vp.benefit_type": "nzs",
            "msd_nzs_vp.recipient_total": "all",
        },
    )
    nzs_numerator = _selector(nz_super_members[0])
    nzs_numerator.update(
        geography_id=[fact["geography"]["id"] for fact in nz_super_members],
        aggregate_fact_key=[fact["aggregate_fact_key"] for fact in nz_super_members],
    )
    nzs_row = _reference(
        nzs_fact,
        name="treasury_nz_super_expenditure",
        contract="treasury_benefit_expenditure",
        entity="person",
        measure="nz_super_annual_gross_transfer_nzd",
        family="benefit_expenditure",
        period=2026,
        label="FY2025/26 Treasury Main Estimates NZ Superannuation expenditure (named-TA domestic scope)",
    )
    nzs_row["assertion_policy"] = "allow_source_projection"
    nzs_row.update(
        value_operation="scaled_by_ratio",
        value_operands=[
            {"role": "base"},
            {
                "role": "numerator",
                "expected_member_count": NZ_SUPER_TA_MEMBER_COUNT,
                **nzs_numerator,
            },
            {"role": "denominator", **_selector(nzs_national)},
        ],
        notes=(
            "FY2025/26 Treasury Main Estimates New Zealand Superannuation expenditure "
            "scaled by the June 2026 named-TA2025 recipient share (66 named TAs over "
            "the national total) to align with the domestic named-TA NZ Super recipient "
            "scope used in calibration."
        ),
    )
    nzs_row["metadata"]["measurement_basis"] = (
        "FY2025/26 Treasury Main Estimates NZ Superannuation appropriation scaled to "
        "the June 2026 named-TA recipient scope (excluding overseas/Other-Unknown)."
    )
    rows.append(nzs_row)
    return rows


def coarse_income_rows(count_facts, amount_facts, tax_facts=None):
    """The 12 summed count rows, 12 summed income rows, and 12 summed tax rows.

    R2C-17: a summed count row carries value_operation sum and no operands;
    its income and tax companions are identity, which the aging_index resolver
    turns into weighted operands. Each pins its band's native labels.
    """
    dimension = "taxable_income_band_source_label"
    rows = []
    specs = [
        ("count", count_facts, IRD_STANDIN_COUNT, "people", "income", "people"),
        (
            "money",
            amount_facts,
            IRD_STANDIN_AMOUNT,
            IRD_STANDIN_MEASURE,
            "income",
            "total",
        ),
    ]
    if tax_facts is not None:
        specs.append(
            (
                "money",
                tax_facts,
                IRD_STANDIN_TAX,
                IRD_STANDIN_TAX_MEASURE,
                "income_tax",
                "tax on taxable income",
            )
        )
    for band_id, lower, upper, members in coarse_band_members():
        for kind, facts, contract, measure, family, label_kind in specs:
            row = _reference(
                facts[members[0]],
                name=f"{contract}__{band_id}",
                contract=contract,
                entity="person",
                measure=measure,
                family=family,
                period=2027,
                status="requires_prerequisites",
                reason=IRD_STANDIN_REASON,
                filter_column=f"ird_taxable_income_standin_band_{band_id}_indicator",
                label=f"TY2026-27 IRD taxable income stand-in {label_kind} {_coarse_label(lower, upper)} (rows {members[0].removeprefix('row_')}-{members[-1].removeprefix('row_')})",
            )
            selector = row["ledger_selector"]
            selector.pop("aggregate_fact_key")
            labels = [facts[member]["dimensions"][dimension] for member in members]
            if len(set(labels)) != len(labels):
                raise ValueError(f"Coarse band {band_id} repeats a native label")
            selector["dimension_values"] = {dimension: labels}
            row["expected_member_count"] = len(members)
            if kind == "count":
                row["value_operation"] = "sum"
            if contract == IRD_STANDIN_TAX:
                row["metadata"]["measurement_basis"] = (
                    "Schedule 1 tax less the independent earner tax credit, excluding "
                    "WFF and donation credits. The model omits the additional IR3/PTS "
                    "rebates specified in the IRD series."
                )
            row["metadata"].update(
                {
                    "reference_prerequisites": json.dumps(
                        [
                            "reference_profile:aging_index",
                            f"measurement:{IRD_MEASUREMENT_BINDING}",
                        ],
                        separators=(",", ":"),
                    ),
                    "required_reference_profile": "aging_index",
                    "required_measurement_binding": IRD_MEASUREMENT_BINDING,
                    "reference_value_kind": kind,
                    "interval_table_id": IRD_STANDIN_TABLE,
                    "native_rows": ",".join(members),
                }
            )
            rows.append(row)
    return rows


def _coarse_table():
    bands = []
    for band_id, lower, upper, members in coarse_band_members():
        bands.append(
            {
                "id": band_id,
                "kind": "positive",
                "upper_cent": None if upper is None else upper * 100,
                "indicator": f"ird_taxable_income_standin_band_{band_id}_indicator",
                "source_label": f"{_coarse_label(lower, upper)}: native rows {members[0].removeprefix('row_')}-{members[-1].removeprefix('row_')}",
                "count_reference": f"{IRD_STANDIN_COUNT}__{band_id}",
                "amount_reference": f"{IRD_STANDIN_AMOUNT}__{band_id}",
            }
        )
    return {
        "id": IRD_STANDIN_TABLE,
        "entity": "person",
        "currency": "NZD",
        "input_unit": "integer_cent",
        "income_column": IRD_PROXY_INCOME_COLUMN,
        "universe_column": IRD_PROXY_UNIVERSE_COLUMN,
        "source_period": 2024,
        "target_period": 2027,
        "positive_band_closure": "right",
        "nil_band": "absent",
        "negative_income_policy": "floor_zero",
        "first_lower_cut_cents": IRD_STANDIN_FIRST_CUT_DOLLARS * 100,
        "source_locator": "Income tables 2001-24!BE50:BE244 (coarse sums of native rows 50-244)",
        "diagnostics": {
            "boundary_window_cents": 100,
            "alternative_positive_band_closure": "left",
            "support_household_entity": "household",
        },
        "description": (
            "Coarse TY2024 taxable-income bands for the d1952 stand-in measure: "
            "eleven finite bands above $40,000 and the open tail over $1,000,000, "
            "each the sum of whole native rows 50-244. No nil band: records at or "
            "below the first cut stay visible as below-first-cut in the boundary "
            "diagnostics. Every band names its summed count and amount rows, and "
            "per-band source-household support feeds measurement_prefit."
        ),
        "bands": bands,
    }


def _reference_intervals(inventory):
    national = _band_labels(
        inventory.cells(
            "ird_taxable_income_distribution.ty2024.income_bands",
            measure="individuals",
        ),
        IRD_NATIONAL_ROWS,
    )
    age = _band_labels(
        inventory.cells("ird_taxable_income_distribution.ty2024.age_by_income_band"),
        IRD_AGE_ROWS,
    )
    tables = [
        _interval_table(
            IRD_NATIONAL_TABLE,
            IRD_NATIONAL_ROWS,
            national,
            _national_upper_dollars,
            "Income tables 2001-24!BE8:BE244",
            companions=False,
        ),
        _interval_table(
            IRD_AGE_TABLE,
            IRD_AGE_ROWS,
            age,
            _age_upper_dollars,
            "A6:A188",
            companions=False,
        ),
    ]
    tables[0]["description"] = (
        "National TY2024 taxable-income bands, rows 8-244: one nil band, 235 "
        "finite bands and the open tail over $1,000,000. Declared and validated "
        "only (R2C-4): no companions and no fit rows; the 474 native rows are "
        "diagnostic selectors in income_diagnostic_references.json, and the "
        "coarse stand-in table carries the calibration rows."
    )
    tables[1]["description"] = (
        "Age-by-income TY2024 taxable-income bands, rows 6-188: one nil band, "
        "181 finite bands and the open tail over $180,000. Declared and "
        "validated only; no reference companions and no fit rows."
    )
    tables.append(wage_interval_table(_wage_labels(inventory)))
    tables.append(_coarse_table())
    tables.append(_coarse_wage_table())
    return {
        "schema_version": 1,
        "country": "nz",
        "description": "Generated by tools/generate_nz_target_references.py from the row formulas and checked against the pinned feed's own band labels.",
        "disclosure": INTERVAL_DISCLOSURE,
        "tables": tables,
    }


def _allocation_operands(inventory, row, recipients, *, family_declaration=None):
    selector = row["ledger_selector"]
    region = selector["geography_id"]
    scope = "nz" if region == "NZ" else f"rc_{region}"
    family = "families_by_type" in row["name"]
    size = "households_by_size" in row["name"]
    table = "family_type" if family else "household_size" if size else "tenure"
    dimension = f"nz_census_2023.{'household_tenure' if table == 'tenure' else table}_source_label"
    leaves = [
        inventory.one(
            f"stats_nz.census_2023.{scope}.{table}",
            dimensions={dimension: code},
        )
        for code in range(1, 9 if size else 4)
    ]
    codes = selector["dimension_values"][dimension]
    operands = [
        {
            "role": "base",
            "expected_member_count": len(codes) if isinstance(codes, list) else 1,
        },
        {
            "role": "total",
            **_selector(
                inventory.one(
                    f"stats_nz.census_2023.{scope}.{'families' if family else 'households'}",
                    dimensions={},
                )
            ),
        },
        {
            "role": "partition",
            "member_selectors": [_selector(fact) for fact in leaves],
            "allocation_member_keys": [
                fact["aggregate_fact_key"]
                for fact in leaves
                if fact["dimensions"][dimension] in recipients
            ],
        },
        *copy.deepcopy(row["value_operands"][1:]),
    ]
    if family:
        operands[2]["allocation_member_keys"] = [
            fact["aggregate_fact_key"] for fact in leaves
        ]
        operands[2]["discrepancy_policy"] = copy.deepcopy(family_declaration["policy"])
        if recipients != [1, 2, 3]:
            operands[2]["positive_allocation_member_keys"] = [
                fact["aggregate_fact_key"]
                for fact in leaves
                if fact["dimensions"][dimension] in recipients
            ]
    return operands


def _reference_profiles(inventory, rows, family_declaration):
    profiles = {}
    for profile in ("mar", "small_households"):
        transformations = []
        for row in rows:
            if "families_by_type" in row["name"]:
                continue
            if row["metadata"]["activation_status"] not in {
                "requires_reference_profile_resolution",
                "requires_household_structure_release_evidence",
                "requires_region_99_release_evidence",
                "parked_census_private_dwelling_vs_erp_scope_gap",
            }:
                continue
            size = "households_by_size" in row["name"]
            recipients = (
                [1, 2]
                if size and profile == "small_households"
                else list(range(1, 9 if size else 4))
            )
            transformations.append(
                {
                    "reference_names": [row["name"]],
                    "operation": "allocated_residual_by_ratio",
                    "value_operands": _allocation_operands(inventory, row, recipients),
                    "metadata": {
                        "allocation_ruling": "d1886",
                        "census_residual_allocation": profile,
                    },
                    "notes": f"d1886 modelling convention: {'missing at random proportional size and tenure allocation' if profile == 'mar' else 'size residual only to one- and two-person households; tenure remains proportional'}. Computed regional residuals and fractional targets; allocation precedes one B2 ERP bridge.",
                    "target_label": row["hierarchy"]["target_label"] + f" ({profile})",
                }
            )
        profiles[profile] = {"transformations": transformations}
    family_profiles = {}
    for profile, declaration in family_declaration["profiles"].items():
        transformations = []
        for row in rows:
            if "families_by_type" not in row["name"]:
                continue
            transformations.append(
                {
                    "reference_names": [row["name"]],
                    "operation": "allocated_residual_by_ratio",
                    "value_operands": _allocation_operands(
                        inventory,
                        row,
                        declaration["positive_recipient_codes"],
                        family_declaration=family_declaration,
                    ),
                    "metadata": {
                        "allocation_ruling": family_declaration["policy"]["ruling"],
                        "family_discrepancy": profile,
                    },
                    "notes": FAMILY_REASON
                    + " "
                    + family_declaration["policy"]["disclosure"],
                    "target_label": row["hierarchy"]["target_label"] + f" ({profile})",
                }
            )
        family_profiles[profile] = {"transformations": transformations}
    return {
        "schema_version": 1,
        "factor_context_resource": "reference_aging.json",
        "interval_resource": "reference_intervals.json",
        "dimensions": {
            "census_residual_allocation": {"default": "mar", "profiles": profiles},
            family_declaration["profile_dimension"]: {
                "default": family_declaration["default_profile"],
                "profiles": family_profiles,
            },
            "aging_index": {
                "default": "central",
                "profiles": {
                    profile: {
                        "transformations": [
                            {
                                "operation": "scale_money_and_intervals",
                                "factor_id": f"ird_ty2024_to_ty2027_{profile}",
                                "reference_names": [
                                    f"{IRD_STANDIN_AMOUNT}__{band_id}"
                                    for band_id, *_ in coarse_band_members()
                                ],
                                "count_reference_names": [
                                    f"{IRD_STANDIN_COUNT}__{band_id}"
                                    for band_id, *_ in coarse_band_members()
                                ],
                                "interval_table_ids": [IRD_STANDIN_TABLE],
                                "required_measurement_binding": IRD_MEASUREMENT_BINDING,
                            },
                            {
                                "operation": "scale_money",
                                "factor_id": f"ird_ty2024_to_ty2027_{profile}",
                                "reference_names": [
                                    f"{IRD_STANDIN_TAX}__{band_id}"
                                    for band_id, *_ in coarse_band_members()
                                ],
                                "required_measurement_binding": IRD_MEASUREMENT_BINDING,
                            },
                            {
                                "operation": "bind_measurement_counts",
                                "factor_id": f"ird_ty2024_to_ty2027_{profile}",
                                "reference_names": [
                                    row["name"]
                                    for row in rows
                                    if row["metadata"].get("contract_target_id")
                                    == IRD_AGE_INCOME_CONTRACT
                                    and row["metadata"]["activation_status"]
                                    == "requires_prerequisites"
                                ],
                                "required_measurement_binding": IRD_MEASUREMENT_BINDING,
                            },
                            {
                                "operation": "scale_money_and_intervals",
                                "factor_id": f"p1_ty2026_to_ty2027_{profile}",
                                "reference_names": [
                                    f"{WAGE_STANDIN_AMOUNT}__{band_id}"
                                    for band_id, *_ in coarse_wage_band_members()
                                ],
                                "count_reference_names": [
                                    f"{WAGE_STANDIN_COUNT}__{band_id}"
                                    for band_id, *_ in coarse_wage_band_members()
                                ],
                                "interval_table_ids": [WAGE_STANDIN_TABLE],
                                "required_measurement_binding": WAGE_MEASUREMENT_BINDING,
                            },
                        ]
                    }
                    for profile in ("low", "central", "high")
                },
            },
        },
    }


def _residual_receipts(inventory, erp):
    receipts = []
    for region in (*REGIONS, "99"):
        total = inventory.one(
            f"stats_nz.census_2023.rc_{region}.households", dimensions={}
        )
        growth = erp["NZ" if region == "99" else region]
        ratio = growth[2025]["value"] / growth[2023]["value"]
        for table, dimension, codes in (
            ("household_size", "household_size", range(1, 9)),
            ("tenure", "household_tenure", range(1, 4)),
        ):
            leaves = [
                inventory.one(
                    f"stats_nz.census_2023.rc_{region}.{table}",
                    dimensions={f"nz_census_2023.{dimension}_source_label": code},
                )
                for code in codes
            ]
            leaf_sum = math.fsum(fact["value"] for fact in leaves)
            residual = total["value"] - leaf_sum
            if residual < 0:
                raise ValueError(f"Negative {table} residual for {region}")
            for profile in ("mar", "small_households"):
                recipients = (
                    [1, 2]
                    if table == "household_size" and profile == "small_households"
                    else list(codes)
                )
                mass = math.fsum(
                    fact["value"]
                    for code, fact in zip(codes, leaves, strict=True)
                    if code in recipients
                )
                allocated = [
                    fact["value"]
                    + (
                        residual * fact["value"] / mass
                        if code in recipients and residual
                        else 0
                    )
                    for code, fact in zip(codes, leaves, strict=True)
                ]
                closure = math.fsum(allocated)
                final_closure = math.fsum(count * ratio for count in allocated)
                if not math.isclose(
                    closure, total["value"], rel_tol=1e-12, abs_tol=1e-7
                ) or not math.isclose(
                    final_closure, total["value"] * ratio, rel_tol=1e-12, abs_tol=1e-7
                ):
                    raise ValueError(
                        f"Allocation does not close for {region} {table} {profile}"
                    )
                receipts.append(
                    {
                        "geography_id": region,
                        "table": table,
                        "profile": profile,
                        "classification": "Microcosm computed regional residual and allocated outputs; not published Stats NZ cells",
                        "allocation_ruling": "d1886",
                        "total_selector": _selector(total),
                        "leaf_selectors": [_selector(fact) for fact in leaves],
                        "published_total": total["value"],
                        "raw_leaf_sum": leaf_sum,
                        "computed_residual": residual,
                        "recipient_codes": recipients,
                        "allocation_policy": "proportional to stated recipient counts",
                        "allocated_counts": allocated,
                        "allocated_closure": closure,
                        "numerator_selector": _selector(growth[2025]),
                        "denominator_selector": _selector(growth[2023]),
                        "growth_ratio": ratio,
                        "growth_applications": 1,
                        "bridge": "national-growth proxy"
                        if region == "99"
                        else "regional ERP growth",
                        "final_closure": final_closure,
                        "expected_final_closure": total["value"] * ratio,
                        "tolerance": {"rel_tol": 1e-12, "abs_tol": 1e-7},
                    }
                )
    return receipts


def _integer_fact(fact):
    value = Fraction(str(fact["value"]))
    if value.denominator != 1 or value < 0:
        raise ValueError(
            f"Expected a nonnegative integer count: {fact['aggregate_fact_key']}"
        )
    return value.numerator


def _rational(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def _family_receipts(inventory, erp, declaration):
    """Compute exact signed outputs with the operation used by the resolver."""
    from microcosm.build.ledger_targets import reconcile_signed_partition

    receipts = []
    totals = {
        profile: {str(code): Fraction() for code in (1, 2, 3)}
        for profile in declaration["profiles"]
    }
    for region in (*REGIONS, "99"):
        dimension = "nz_census_2023.family_type_source_label"
        leaves = [
            inventory.one(
                f"stats_nz.census_2023.rc_{region}.family_type",
                dimensions={dimension: code},
            )
            for code in (1, 2, 3)
        ]
        total = inventory.one(
            f"stats_nz.census_2023.rc_{region}.families", dimensions={}
        )
        growth = erp["NZ" if region == "99" else region]
        partition = {
            fact["aggregate_fact_key"]: Fraction(_integer_fact(fact)) for fact in leaves
        }
        keys = {
            str(code): fact["aggregate_fact_key"]
            for code, fact in zip((1, 2, 3), leaves, strict=True)
        }
        published_total = Fraction(_integer_fact(total))
        leaf_sum = sum(partition.values(), Fraction())
        residual = published_total - leaf_sum
        numerator = _integer_fact(growth[2025])
        denominator = _integer_fact(growth[2023])
        ratio = Fraction(numerator, denominator)
        for profile, selection in declaration["profiles"].items():
            positive_codes = selection["positive_recipient_codes"]
            positive_keys = (
                tuple(keys[str(code)] for code in positive_codes)
                if positive_codes != [1, 2, 3]
                else None
            )
            allocated, increments, passed_bounds = reconcile_signed_partition(
                partition,
                published_total,
                declaration["policy"],
                region=region,
                positive_recipient_keys=positive_keys,
            )
            final = {key: value * ratio for key, value in allocated.items()}
            if (
                sum(allocated.values(), Fraction()) != published_total
                or sum(final.values(), Fraction()) != published_total * ratio
            ):
                raise ValueError(
                    f"Family reconciliation does not close for {region} {profile}"
                )
            for code, key in keys.items():
                totals[profile][code] += final[key]
            receipts.append(
                {
                    "geography_id": region,
                    "geography_vintage": declaration["geography_vintage"],
                    "profile": profile,
                    "classification": "Signed modelling adjustment for independently base-3 rounded Census cells; published leaves stay diagnostic",
                    "raw_fact_keys": {
                        "leaves": keys,
                        "total": total["aggregate_fact_key"],
                    },
                    "leaf_selectors": [_selector(fact) for fact in leaves],
                    "total_selector": _selector(total),
                    "x": {code: partition[key].numerator for code, key in keys.items()},
                    "F": published_total.numerator,
                    "L": leaf_sum.numerator,
                    "R": residual.numerator,
                    "policy": copy.deepcopy(declaration["policy"]),
                    "ruling": declaration["policy"]["ruling"],
                    "bounds_passed": list(passed_bounds),
                    "recipient_codes": positive_codes if residual > 0 else [1, 2, 3],
                    "increments": {
                        code: _rational(increments[key]) for code, key in keys.items()
                    },
                    "a": {
                        code: _rational(allocated[key]) for code, key in keys.items()
                    },
                    "growth_operands": {
                        "numerator": {
                            "selector": _selector(growth[2025]),
                            "value": numerator,
                        },
                        "denominator": {
                            "selector": _selector(growth[2023]),
                            "value": denominator,
                        },
                    },
                    "q": _rational(ratio),
                    "growth_applications": 1,
                    "bridge": "national-growth proxy"
                    if region == "99"
                    else "regional ERP growth",
                    "T": {code: _rational(final[key]) for code, key in keys.items()},
                    "final_closure": _rational(published_total * ratio),
                    "activation": (
                        "exempt: requires_region_99_release_evidence (G8-w4)"
                        if region == "99"
                        else "active: G8-r3b"
                    ),
                }
            )
    check = declaration["numerical_check"]
    tolerance = Fraction(check["absolute_tolerance"])
    for profile, values in totals.items():
        actual = [values[str(code)] for code in check["type_order"]]
        expected = [Fraction(value) for value in check[profile]]
        comparisons = [
            *zip(actual, expected, strict=True),
            (sum(actual, Fraction()), Fraction(check["total"])),
        ]
        if any(abs(value - target) > tolerance for value, target in comparisons):
            raise ValueError(
                f"Family reconciliation disagrees with the declared independent check for {profile}: actual={list(map(str, actual))}; expected={check[profile]}; total={sum(actual, Fraction())}; expected_total={check['total']}; absolute_tolerance={check['absolute_tolerance']}"
            )
    closures = [sum(values.values(), Fraction()) for values in totals.values()]
    if any(value != closures[0] for value in closures):
        raise ValueError("Family discrepancy profiles do not share exact closure.")
    return receipts, {
        "type_order": check["type_order"],
        "type_labels": declaration["type_labels"],
        "discrepancy_summary": {
            "positive": sum(
                row["R"]
                for row in receipts
                if row["profile"] == declaration["default_profile"] and row["R"] > 0
            ),
            "negative": sum(
                row["R"]
                for row in receipts
                if row["profile"] == declaration["default_profile"] and row["R"] < 0
            ),
            "net": sum(
                row["R"]
                for row in receipts
                if row["profile"] == declaration["default_profile"]
            ),
        },
        "totals": {
            profile: {code: _rational(value) for code, value in values.items()}
            for profile, values in totals.items()
        },
        "total": _rational(closures[0]),
        "numerical_check": copy.deepcopy(check),
    }


def _receipts(inventory, erp, documents, feed_pin, ta_facts, family_declaration):
    discrepancies, diagnostics = [], []
    for table, dimension, codes, total_table in (
        ("tenure", "household_tenure", range(1, 4), "households"),
        ("household_size", "household_size", range(1, 9), "households"),
        ("family_type", "family_type", range(1, 4), "families"),
    ):
        total = inventory.one(f"stats_nz.census_2023.nz.{total_table}", dimensions={})
        national_leaves = [
            inventory.one(
                f"stats_nz.census_2023.nz.{table}",
                dimensions={f"nz_census_2023.{dimension}_source_label": code},
            )
            for code in codes
        ]
        source_sum = math.fsum(f["value"] for f in national_leaves)
        regional_scaled, regional_totals_scaled, regional_total_selectors = [], [], []
        for region in (*REGIONS, "99"):
            growth = erp["NZ" if region == "99" else region]
            ratio = growth[2025]["value"] / growth[2023]["value"]
            regional_total = inventory.one(
                f"stats_nz.census_2023.rc_{region}.{total_table}", dimensions={}
            )
            regional_totals_scaled.append(regional_total["value"] * ratio)
            regional_total_selectors.append(_selector(regional_total))
            for code in codes:
                fact = inventory.one(
                    f"stats_nz.census_2023.rc_{region}.{table}",
                    dimensions={f"nz_census_2023.{dimension}_source_label": code},
                )
                regional_scaled.append(fact["value"] * ratio)
        nz_ratio = erp["NZ"][2025]["value"] / erp["NZ"][2023]["value"]
        discrepancies.append(
            {
                "table": table,
                "published_national_total_selector": _selector(total),
                "national_leaf_selectors": [_selector(f) for f in national_leaves],
                "published_national_total": total["value"],
                "published_national_leaf_sum": source_sum,
                "deficit": total["value"] - source_sum,
                "handling": "Preserve raw published discrepancies and allocate each region's independently computed residual under d1886; national calculations remain separate diagnostics."
                if table != "family_type"
                else "Preserve published leaves and totals as diagnostics. Apply the declared d1932 signed reconciliation to each regional family total before one ERP bridge; this is a disclosed modelling adjustment, not an observed category.",
                "activation": "active on 16 mainland regions (01-09, 12-18); region 99 exempt pending G8-w4: "
                + FAMILY_REASON
                if table == "family_type"
                else "Requires d1886 reference-profile resolution; total is an allocation operand and never an additional fitted target.",
            }
        )
        if table == "family_type":
            regional_sums = {
                str(code): sum(
                    _integer_fact(
                        inventory.one(
                            f"stats_nz.census_2023.rc_{region}.family_type",
                            dimensions={
                                "nz_census_2023.family_type_source_label": code
                            },
                        )
                    )
                    for region in (*REGIONS, "99")
                )
                for code in codes
            }
            discrepancies[-1].update(
                regional_type_sums=regional_sums,
                regional_minus_national_by_type={
                    str(code): regional_sums[str(code)] - _integer_fact(fact)
                    for code, fact in zip(codes, national_leaves, strict=True)
                },
                geography_vintage=family_declaration["geography_vintage"],
            )
        diagnostics.append(
            {
                "table": table,
                "regional_leaf_sum_scaled": math.fsum(regional_scaled),
                "regional_published_total_sum_scaled": math.fsum(
                    regional_totals_scaled
                ),
                "regional_published_total_selectors": regional_total_selectors,
                "independently_scaled_published_national_total": total["value"]
                * nz_ratio,
                "independently_scaled_published_national_leaves": source_sum * nz_ratio,
                "national_growth_operand_geography": "NZ",
                "region_99": "included separately using national-growth proxy",
                "use": "diagnostic only; never selected with the fitted leaves; aggregate_admin does not synthesize this roll-up",
            }
        )
    counts = {}
    for filename in (
        "target_references.json",
        "precal_references.json",
        "holdout_references.json",
        "entitlement_comparators.json",
        "mass_references.json",
    ):
        rows = documents[filename]["target_references"]
        counts[filename] = {
            "total": len(rows),
            "by_contract": dict(
                Counter(
                    row["metadata"].get("contract_target_id", row["name"])
                    for row in rows
                )
            ),
            "by_activation_status": dict(
                Counter(row["metadata"]["activation_status"] for row in rows)
            ),
        }
    diagnostic = documents["income_diagnostic_references.json"]["diagnostic_references"]
    counts["income_diagnostic_references.json"] = {
        "total": len(diagnostic),
        "by_contract": dict(
            Counter(row["metadata"]["contract_target_id"] for row in diagnostic)
        ),
        "by_activation_status": dict(
            Counter(row["metadata"]["activation_status"] for row in diagnostic)
        ),
    }
    excluded = [
        (
            "ird_taxable_income_native_bands",
            "R2C-4: the 474 native rows are diagnostic selectors only; 24 coarse stand-in rows (sums of native rows 50-244) replace them in calibration.",
        ),
        (
            "regional_all_age_erp",
            "Bridge operands only; selecting totals together with age leaves duplicates the fit partition.",
        ),
        (
            "national_erp",
            "CREATE uses the national June 2025 ERP as mass; bridge operands and diagnostics retain independent national and regional source totals. Never fit this total alongside regional age leaves.",
        ),
        (
            "sex_specific_regional_erp",
            "Chosen source surface is age-by-region, all sexes; no sex-specific split is emitted.",
        ),
        (
            "census_national_and_regional_totals",
            "Allocation operands or diagnostic receipts only; do not select totals as fitted rows with leaves.",
        ),
        (
            "ird_taxable_income_total_row_246",
            "Detail bands are the selected partition; published Total remains diagnostic.",
        ),
        (
            "ird_wage_salary_total_row_242",
            "Detail bands are the quantile input partition; published Total remains diagnostic.",
        ),
        (
            "other_main_benefits",
            "Unsupported aggregate of other programs; outside the three declared working-age receipt programs and NZ Super.",
        ),
        ("all_main_benefits", "Aggregate overlaps selected program-age leaves."),
        (
            "combined_youth_and_young_parent",
            "Combined source category has no separate reviewed program binding.",
        ),
        (
            "msd_program_totals",
            "Do not add program totals to the program-age fit partition.",
        ),
        (
            "combined_nzs_vp",
            "No combined published total is emitted; NZS and unsupported VP remain distinct.",
        ),
        (
            "msd_nz_super_national_total",
            "The published national NZ Super total includes the Other/Unknown "
            "scope. Calibration and receipt assignment use the named-TA, "
            "all-age proxy.",
        ),
        (
            f"statistical_scope:{MSD_TA_OTHER_UNKNOWN}",
            "The MSD Other/Unknown fact sits outside the named TA2025 roster "
            "summed for NZ Super calibration and receipt assignment.",
        ),
        (
            "ta_999_erp",
            "No ERP fact exists for TA 999; its crosswalk Census population is 33; it is not region 99.",
        ),
        (
            "region_99_erp",
            "No regional ERP series exists; Census region 99 keeps its local total and computed residual, then uses the explicit national-growth proxy.",
        ),
        (
            "qes_prefu_and_b5_ageing",
            "QES/PREFU feed rows support the declared factor calculations in reference_aging.json; they never become direct calibration references or carried target values.",
        ),
        (
            "wff_entitlement_dollars",
            "IRD TY2024 entitlement amounts predate the IWTC rate increase and "
            "Budget 2025 Best Start income test. Wave 4 activates FY2026/27 "
            "Treasury Vote Revenue Main Estimates for take-up-adjusted paid "
            "FTC, IWTC, and Best Start (99.77% of WFF; MFTC $8.4M remains "
            "diagnostic) from PolicyEngine/chronicle#500.",
        ),
        (
            "wff_income_unknown_and_total",
            "The income bands omit Unknown** and All. The separate national "
            "recipient counts include recipients whose income is unknown.",
        ),
    ]
    family_receipts, family_totals = _family_receipts(
        inventory, erp, family_declaration
    )
    return {
        "schema_version": 1,
        "country": "nz",
        "generated_by": "tools/generate_nz_target_references.py",
        "feed_identity": feed_pin,
        "reference_counts": counts,
        "regions": list(REGIONS),
        "census_regions": [*REGIONS, "99"],
        "age_bands": [band for band, _, _ in AGE_BANDS],
        "erp_bridges": [
            {
                "geography_id": region,
                "numerator_selector": _selector(values[2025]),
                "denominator_selector": _selector(values[2023]),
                "numerator": values[2025]["value"],
                "denominator": values[2023]["value"],
                "ratio": values[2025]["value"] / values[2023]["value"],
            }
            for region, values in erp.items()
        ],
        "source_discrepancies": discrepancies,
        "modelling_convention": {
            "ruling": "d1886",
            "date": "2026-10-23",
            "disclosure": RESIDUAL_DISCLOSURE,
        },
        "regional_profile_allocations": _residual_receipts(inventory, erp),
        "family_modelling_convention": copy.deepcopy(family_declaration),
        "regional_family_reconciliations": family_receipts,
        "family_reconciliation_totals": family_totals,
        "national_bridge_diagnostics": diagnostics,
        "ta_support": {
            "count": len(ta_facts),
            "population_sum": math.fsum(f["value"] for f in ta_facts),
            "ta_999": "absent ERP; crosswalk Census population 33 remains explicit",
        },
        "exclusions": [{"id": name, "reason": reason} for name, reason in excluded],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=os.environ.get("NZ_CHRONICLE_ARTIFACT"))
    parser.add_argument("--out", type=Path, default=SPEC)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.artifact:
        parser.error("--artifact or NZ_CHRONICLE_ARTIFACT is required")
    artifact = load_ledger_consumer_artifact(args.artifact)
    documents = build_reference_documents(artifact)
    for filename, document in documents.items():
        encoded = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        destination = args.out / filename
        if args.check:
            if destination.read_text() != encoded:
                raise SystemExit(f"Stale generated resource: {destination}")
        else:
            destination.write_text(encoded)


if __name__ == "__main__":
    main()
