"""Regenerate the US release input-column coverage manifest (microcosm #368).

The manifest is the declared column-coverage contract the release gate enforces:
every input column the reference eCPS exports must be persisted by a microcosm
release as a real key with non-default signal, or carry a reviewed exclusion.

Derivation (fully from checked-in, sha-pinned facts — no transient artifact):

- Required surface = every input-variable column the pinned reference eCPS
  populates, i.e. the ``nonzero_shares`` keys of ``ecps_parity_reference.json``
  (computed once from the sha-verified ``enhanced_cps_2024.h5``; an input the
  incumbent exports but leaves all-zero is not a coverage requirement, the same
  rule the parity gate uses), plus explicit later inputs needed by shipped
  reform probes or by the ACS local-area donor (the #978 reported-receipt
  inputs).
- Status per column:
    * ``reviewed_exclusion`` — the column is a documented incumbent-parity gap
      (an entry in ``ecps_parity_known_gaps.json``, carrying that register's
      reason and tracking issue), so the current candidate does not populate it
      yet. EXCEPT the SSI countable-resource asset inputs (below). Reference
      layers and register names both resolve through the runtime
      ``REFERENCE_ECPS_LAYER_RENAMES`` register the parity gate uses.
    * ``required`` — every other populated layer, PLUS the SSI countable-resource
      asset inputs. Per #368 ("it must be an actual gate"), the asset inputs get
      NO exclusion even though they are currently absent, so the gate ships red
      for today's artifacts and Deliverable 2 (asset restoration) turns it green.

The SSI asset inputs are ``bank_account_assets``, ``stock_assets``, and
``bond_assets`` — the exact ``adds`` list of ``ssi_countable_resources``. With
them absent, countable resources are 0 for every record, so the SSI asset-limit
reform probe scores $0; that is the failure the gate exists to surface.

A probe that changes a list-valued parameter declares only the items it removes
or adds under ``list_edits``; the list is resolved against the installed
PolicyEngine-US baseline when the reform is built. Pinning the whole list in
``parameter_changes`` is refused by the loader: a pinned copy silently reverts
any later engine change to the list (the 2026-09-28 release failure, where
pinned SNAP source lists re-added TANF after PolicyEngine-US 2.2.1 moved it to
``unearned_spm_unit``).

Run:  uv run python tools/build_us_release_input_coverage_manifest.py
It rewrites packages/microcosm-build/src/microcosm/build/us/
release_input_coverage_manifest.json. A test asserts the committed file matches
this regeneration, so the manifest cannot silently drift from the pinned eCPS
surface or the parity register.
"""

from __future__ import annotations

import json
from pathlib import Path

from microcosm.build.us_runtime.release_input_coverage import (
    REFERENCE_ECPS_LAYER_RENAMES,
    REFERENCE_ECPS_RETIRED_LAYERS,
    US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION,
    project_ecps_parity_known_gap_names,
)

US_PACKAGE_DIR = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "microcosm-build"
    / "src"
    / "microcosm"
    / "build"
    / "us"
)
MANIFEST_PATH = US_PACKAGE_DIR / "release_input_coverage_manifest.json"

#: The ``adds`` list of PolicyEngine-US ``ssi_countable_resources``: the asset
#: leaves SSI eligibility keys on. Absent from the release, they zero countable
#: resources and the SSI asset-limit reform scores $0. Per #368 these ship as
#: hard requirements with NO reviewed exclusion.
SSI_COUNTABLE_RESOURCE_ASSETS = (
    "bank_account_assets",
    "stock_assets",
    "bond_assets",
)

# The pinned reference H5 predates the retired pipeline's FLSA-premium export,
# OBBBA's distinct qualifying passenger-vehicle interest leaf, its five final
# desired retirement-contribution inputs, its final SIPP-imputed SSI
# disability criterion, and the #282 capital-gain-distributions route split's
# Schedule-D leg. These later inputs are hard requirements because the
# shipped validation provisions must bind.
POST_REFERENCE_ECPS_REQUIRED_INPUTS = (
    "fsla_overtime_premium",
    "qualified_passenger_vehicle_loan_interest",
    "traditional_401k_contributions_desired",
    "roth_401k_contributions_desired",
    "traditional_ira_contributions_desired",
    "roth_ira_contributions_desired",
    "self_employed_pension_contributions_desired",
    "meets_ssi_disability_criteria",
    "schedule_d_capital_gain_distributions",
    "health_insurance_premiums",
    "is_self_employed",
    "pre_subsidy_care_expenses",
    "is_incapable_of_self_care",
    "is_spm_independent_minor_role",
    # PolicyEngine/microcosm#978 option 1: the ASEC reported-receipt inputs the
    # ACS local-area transfer requires in its donor.
    "receives_wic",
    "receives_snap",
    "receives_tanf",
    # PolicyEngine/microcosm#719: the work-experience carries the county-file
    # person schema commits to (industry and a working indicator, with
    # occupation), written by the org_wages release stage.
    "detailed_industry_recode",
    "major_industry_recode",
    "worked_last_year",
    # PolicyEngine/microcosm#776: the immigration stage's entry clock.
    "years_since_us_entry",
    # PolicyEngine/microcosm#1068: public DB pension leaves split from private
    # pensions using ASEC PEN_SC1/PEN_SC2 and PEN_VAL1/PEN_VAL2.
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
    "taxable_federal_pension_income",
    # PolicyEngine/microcosm#1239: the NIIT passive pass-through probe's input.
    # The reform-coverage smoke is a diagnostic (microcosm#2088), so this gate
    # is the structural check of every probe's binding inputs.
    "passive_partnership_s_corp_income",
    # PolicyEngine/microcosm#876: without it nobody under 65 qualifies for
    # Medicare through disability.
    "months_receiving_social_security_disability",
)

# Shared tail of the three #978 reported-receipt notes: why each is a hard
# requirement and why today's published default fails it.
_RECEIPT_INPUT_NOTE_TAIL = (
    "Required with NO reviewed exclusion per PolicyEngine/microcosm#978 "
    "option 1: the ACS local-area transfer requires it in its donor, and a "
    "local-area release must name a published donor, so a national default "
    "that drops it cannot serve the local chain. The published "
    "populace-us-2024-spm-20260915 default does not persist it (its Build P "
    "parent, built 2026-07-28 at cae8640, predates the ASEC receipt carry of "
    "PolicyEngine/microcosm#600) — the intended red gate until a national "
    "build persists it."
)

# Per-column annotations for post-reference hard requirements whose absence
# from today's artifacts is the intended red gate (the #368 SSI-asset
# pattern, extended by #462 to the capital-gain-distributions route).
POST_REFERENCE_COLUMN_NOTES = {
    "employer_sponsored_insurance_premiums": (
        "Employer share of the premium for employed current ESI policyholders "
        "(PolicyEngine/microcosm#454), written by the meps_esi_premiums "
        "base-builder stage from Census ASEC NOW_OWNGRP / NOW_HIPAID / "
        "NOW_GRPFTYP2 / PEMLR / NOEMP (restored from the pinned Census person "
        "files) and MEPS-IC tier x firm-size x State cells, scaled over every "
        "policyholder to BEA NIPA 7.8 line 17 (B4923C). A release must persist it: CBO "
        "household market income (gov.household.cbo_market_income_additions) "
        "and every ESI-to-wages reform bind through it. Required with NO "
        "reviewed exclusion; absent on pre-#454 bases by construction — the "
        "intended red gate until a base built with the stage ships. The "
        "release also holds the anchor-universe total to the anchor "
        "(us_esi_premiums_anchor_gate)."
    ),
    "schedule_d_capital_gain_distributions": (
        "Schedule D line 13 route leg of the #282 capital-gain-distributions "
        "split (memo component of long_term_capital_gains, written by the "
        "capital_gain_distributions source stage); required with NO reviewed "
        "exclusion per PolicyEngine/microcosm#462 so a release whose export "
        "drops the route (the Build M live default shipped it at $0 while "
        "non_sch_d_capital_gains carried 7.3x its SOI target) fails the "
        "coverage gate. Currently absent — this is the intended red gate "
        "until the Build N rebuild carries the split through."
    ),
    "health_insurance_premiums": (
        "Self-employed premium attribution leaf (PolicyEngine/microcosm#451 "
        "item 2): the deterministic attribution operation of the "
        "other_health_insurance_premiums release stage copies the reported "
        "non-Part-B premium onto this person input for strictly-positive "
        "Schedule C people outside the Medicare proxy, which is the only "
        "channel populating the section 162(l) self-employed health ALD "
        "(SOI Pub 1304 Table 1.4 TY2023: 3,595,764 returns / $31.23B, "
        "ledger#105). Absent on pre-attribution artifacts by construction; "
        "any new release produces it."
    ),
    "is_self_employed": (
        "Gate flag for the self-employed premium attribution "
        "(PolicyEngine/microcosm#451 item 2): opens the defined_for gate on "
        "the engine's self_employed_health_insurance_premiums "
        "adds-aggregation for every strictly-positive Schedule C person. "
        "Written by the same attribution operation as "
        "health_insurance_premiums."
    ),
    "pre_subsidy_care_expenses": (
        "Adult/disabled-dependent care expense leaf of the section 21 CDCC "
        "(PolicyEngine/microcosm#451 item 1), written by the adult_care_inputs "
        "base-builder stage: without it every CDCC reform binding through "
        "adult care scores exactly $0 (the #368 absent-input class). "
        "Currently absent — the intended red gate until the next base "
        "rebuild carries the stage through."
    ),
    "is_spm_independent_minor_role": (
        "The one dataset source input policyengine_us.spm.DATASET_SOURCE_INPUTS "
        "declares: the measured Census SPM independence role, stored before "
        "any age gate, that lets spm-calculator classify a 15-to-17-year-old "
        "SPM unit head or spouse as an adult. Without it one such unit "
        "refuses the whole population's SPM measurement "
        "(SPM_COMPOSITION_REQUIRED) and the 104 state SPM poverty rows cannot "
        "be validated. Written by the spm_independence_role base-builder "
        "stage from the SHA-pinned complete Census ASEC person files through "
        "the certified derive_spm_role_source; the certified default carries "
        "it through the Build P source enrichment. Required with NO reviewed "
        "exclusion: the anti-rot check would fail an exclusion whose column "
        "carries signal, and the certified default's does."
    ),
    "is_incapable_of_self_care": (
        "Section 21 qualifying-individual flag for the CDCC adult-care leg "
        "(PolicyEngine/microcosm#451 item 1), derived from the measured ASEC "
        "self-care difficulty item PEDISDRS by the adult_care_inputs "
        "base-builder stage. Also read by SNAP/Medicaid work-requirement "
        "logic and multiple state dependent-care formulas in PolicyEngine-US "
        "2.2.1. "
        "Currently absent — the intended red gate until the next base "
        "rebuild carries the stage through."
    ),
    "receives_wic": (
        "ASEC reported WIC receipt (WICYN == 1), stored on the reporting "
        "adult as her SPM unit's receipt carrier by "
        "cps_carried.derive_us_cps_carried_inputs; a formula-less monthly "
        "boolean person input in PolicyEngine-US 2.2.1. " + _RECEIPT_INPUT_NOTE_TAIL
    ),
    "receives_snap": (
        "ASEC reported SNAP receipt (maximum member SPM_SNAPSUB > 0 per SPM "
        "unit), carried by cps_carried.derive_us_cps_carried_inputs; a "
        "formula-less monthly boolean spm_unit input in PolicyEngine-US "
        "2.2.1. " + _RECEIPT_INPUT_NOTE_TAIL
    ),
    "receives_tanf": (
        "ASEC reported TANF receipt (any member with PAW_VAL > 0 and PAW_TYP "
        "1 or 3, per SPM unit), carried by "
        "cps_carried.derive_us_cps_carried_inputs; a formula-less monthly "
        "boolean spm_unit input in PolicyEngine-US 2.2.1. " + _RECEIPT_INPUT_NOTE_TAIL
    ),
    **{
        column: (
            f"{description}, carried from ASEC {source}"
            + (
                " (restored before pooling by asec_census_person_columns)"
                if source in {"WEIND", "WEMIND"}
                else ""
            )
            + " by the org_wages release stage "
            "(org_wages.derive_us_org_occupation_inputs). ACS derives the "
            "same input from native INDP/WKWN through the shared crosswalk "
            "in the fiscal release predictor join and native ACS mapper; "
            "a formula-less person input in "
            "PolicyEngine-US 2.2.1. Required with NO reviewed exclusion per "
            "PolicyEngine/microcosm#719: the county-file person schema "
            "carries a working indicator, industry and occupation on every "
            "record. Currently absent from every published US default (all "
            "predate #719) — this is the intended red gate until the next "
            "release is built with the carry."
        )
        for column, description, source in (
            (
                "detailed_industry_recode",
                "Industry of the longest job last year, 23 CPS detailed groups",
                "WEIND",
            ),
            (
                "major_industry_recode",
                "Industry of the longest job last year, 15 CPS major groups",
                "WEMIND",
            ),
            ("worked_last_year", "Worked at any time last year", "WKSWORK > 0"),
        )
    },
    "taxable_federal_pension_income": (
        "Indiana and West Virginia use the taxable federal portion of public "
        "pensions (PolicyEngine/microcosm#2173). The build uses code 3 in "
        "either ASEC pension slot, reapplies the federal share to tax-detail "
        "support amounts and models that share for ACS recipients."
    ),
    "months_receiving_social_security_disability": (
        "24 for people aged 20 to 64 whose ASEC record reports Social "
        "Security and Medicare and who have a disability benefit, else 0 "
        "(PolicyEngine/microcosm#876), written by the ssdi_medicare_months "
        "release stage. Without it nobody under 65 qualifies for Medicare "
        "through disability. Required with NO reviewed exclusion; absent on "
        "artifacts built before the stage."
    ),
    "years_since_us_entry": (
        "Entry clock of the immigration stage (PolicyEngine/microcosm#776): "
        "the time period minus an arrival year drawn within the CPS PEINUSYR "
        "band for the foreign-born, age for the US-born. The engine's federal "
        "five-year bar (8 USC 1613), Washington TANF's five-year bar and the "
        "Washington RCA window read it (PolicyEngine-US 2.2.1), and "
        "PolicyEngine-US 2.125.1 also reads it for the Missouri SSP waiting "
        "period; without it every person gets the PolicyEngine-US default "
        "of 5, past the bar, and PolicyEngine/policyengine-us#9732 removes "
        "that default. Required with NO reviewed exclusion; artifacts "
        "labelled before #776 do not persist it — the intended red gate "
        "until a national build carries it."
    ),
    **{
        column: (
            f"{description} (PolicyEngine/microcosm#1068): split from private "
            "pensions using Census ASEC PEN_SC1/PEN_SC2 and PEN_VAL1/PEN_VAL2 "
            "in cps_carried.derive_us_cps_carried_inputs, reconciled on PUF "
            "clones, and transferred onto ACS rows. Required with NO reviewed "
            "exclusion so no national default can silently drop public DB "
            "pensions back to zero."
        )
        for column, description in (
            (
                "taxable_public_pension_income",
                "Taxable income from public (government) defined-benefit pensions",
            ),
            (
                "tax_exempt_public_pension_income",
                "Tax-exempt income from public (government) defined-benefit pensions",
            ),
        )
    },
}

QBI_INPUTS = (
    "estate_income_would_be_qualified",
    "farm_operations_income_would_be_qualified",
    "farm_rent_income_would_be_qualified",
    "partnership_s_corp_income_would_be_qualified",
    "rental_income_would_be_qualified",
    "self_employment_income_would_be_qualified",
    "sstb_self_employment_income_would_be_qualified",
    "business_is_sstb",
    "qualified_bdc_income",
    "qualified_reit_and_ptp_income",
    "sstb_self_employment_income_before_lsr",
    "sstb_unadjusted_basis_qualified_property",
    "sstb_w2_wages_from_qualified_business",
    "unadjusted_basis_qualified_property",
    "w2_wages_from_qualified_business",
)

CHILD_SUPPORT_INPUTS = (
    "child_support_received",
    "child_support_expense",
)

DISABILITY_BENEFITS_INPUTS = ("disability_benefits",)

WORKERS_COMPENSATION_INPUTS = ("workers_compensation",)

WEEKS_UNEMPLOYED_INPUTS = ("weeks_unemployed",)

WIC_CLAIM_INPUTS = ("takes_up_wic_if_eligible",)

EDUCATOR_EXPENSE_INPUTS = ("educator_expense",)

OTHER_HEALTH_INSURANCE_INPUTS = ("other_health_insurance_premiums",)

ESI_PREMIUM_INPUTS = ("employer_sponsored_insurance_premiums",)

PRIOR_YEAR_INCOME_INPUTS = (
    "self_employment_income_last_year",
    "previous_year_income_available",
)

FARM_BUSINESS_INCOME_INPUTS = (
    "farm_operations_income",
    "farm_rent_income",
)

SIPP_VEHICLE_INPUTS = (
    "household_vehicles_owned",
    "household_vehicles_value",
)

VOLUNTARY_FILING_INPUTS = ("would_file_taxes_voluntarily",)

SSI_TAKE_UP_INPUTS = ("takes_up_ssi_if_eligible",)

HEAD_START_INPUTS = ("takes_up_head_start_if_eligible",)

SCF_NET_WORTH_INPUTS = ("net_worth",)

FORM_4952_INPUTS = ("investment_income_elected_form_4952",)

CAPITAL_GAIN_DETAIL_INPUTS = (
    "long_term_capital_gains_on_collectibles",
    "unrecaptured_section_1250_gain",
)

SALT_REFUND_INPUTS = ("salt_refund_income",)

ENERGY_SUBSIDY_INPUTS = ("spm_unit_energy_subsidy",)

RELATIONSHIP_INPUTS = (
    "is_household_head",
    "is_separated",
    "is_surviving_spouse",
    "is_unmarried_partner_of_household_head",
)

HOUSING_INPUTS = (
    "pre_subsidy_rent",
    "receives_housing_assistance",
    "takes_up_housing_assistance_if_eligible",
    "spm_unit_tenure_type",
    "tenure_type",
)

RETIREMENT_DISTRIBUTION_INPUTS = (
    "taxable_401k_distributions",
    "taxable_403b_distributions",
    "tax_exempt_ira_distributions",
    "taxable_ira_distributions",
    "keogh_distributions",
    "taxable_sep_distributions",
)

SURVIVOR_AND_ASSISTANCE_INPUTS = ("financial_assistance", "survivor_benefits")

# Reference-populated inputs whose primary-source restoration has shipped.
# They remain hard requirements even if a stale parity-gap entry is
# accidentally reintroduced later.
RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS = (
    "alimony_expense",
    "alimony_income",
    "casualty_loss",
    *CHILD_SUPPORT_INPUTS,
    *DISABILITY_BENEFITS_INPUTS,
    *WORKERS_COMPENSATION_INPUTS,
    *WEEKS_UNEMPLOYED_INPUTS,
    *WIC_CLAIM_INPUTS,
    *EDUCATOR_EXPENSE_INPUTS,
    *OTHER_HEALTH_INSURANCE_INPUTS,
    *ESI_PREMIUM_INPUTS,
    *FARM_BUSINESS_INCOME_INPUTS,
    *SCF_NET_WORTH_INPUTS,
    *SIPP_VEHICLE_INPUTS,
    *VOLUNTARY_FILING_INPUTS,
    *HEAD_START_INPUTS,
    *SSI_TAKE_UP_INPUTS,
    *FORM_4952_INPUTS,
    *CAPITAL_GAIN_DETAIL_INPUTS,
    *SALT_REFUND_INPUTS,
    *ENERGY_SUBSIDY_INPUTS,
    *RELATIONSHIP_INPUTS,
    *HOUSING_INPUTS,
    *PRIOR_YEAR_INCOME_INPUTS,
    *RETIREMENT_DISTRIBUTION_INPUTS,
    *SURVIVOR_AND_ASSISTANCE_INPUTS,
    "domestic_production_ald",
    "household_weight",
    "investment_interest_expense",
    "spm_unit_pre_subsidy_childcare_expenses",
    "unreimbursed_business_employee_expenses",
    *QBI_INPUTS,
)

RETIREMENT_CONTRIBUTION_INPUTS = (
    "traditional_401k_contributions_desired",
    "roth_401k_contributions_desired",
    "traditional_ira_contributions_desired",
    "roth_ira_contributions_desired",
    "self_employed_pension_contributions_desired",
)

AOTC_EDUCATION_INPUTS = (
    "qualified_tuition_expenses",
    "is_pursuing_credential_for_american_opportunity_credit",
    "attends_eligible_educational_institution_for_american_opportunity_credit",
    "is_enrolled_at_least_half_time_for_american_opportunity_credit",
    "has_american_opportunity_credit_1098_t_or_exception",
    "has_american_opportunity_credit_institution_ein",
)

#: Pinned reform-coverage probes. Raising the SSI resource limit from
#: the 2024 statutory $2,000 individual / $3,000 couple to $10,000 / $20,000 is
#: a pure relaxation that binds only through ``ssi_countable_resources``. Nonzero
#: iff the asset inputs are restored. Dense-native reference magnitudes: +$1.6B
#: at $10k/$20k and ~+$16.1B with no limit (microcosm #356). ``min_abs_effect`` is
#: a floor far below the plausible effect but far above simulation noise, so a
#: structural $0 fails while a real (even conservative) score passes.
REFORM_COVERAGE_PROBES = [
    {
        "id": "employer_sponsored_insurance_premium_neutralization",
        "name": "Employer-sponsored insurance premium neutralization",
        "parameter_changes": {},
        "neutralized_variable": "employer_sponsored_insurance_premiums",
        "budget_measure": "cbo_household_market_income",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["employer_sponsored_insurance_premiums"],
        "min_abs_effect": 500_000_000_000.0,
        "reason": (
            "PolicyEngine-US adds employer_sponsored_insurance_premiums "
            "to CBO household market income through "
            "gov.household.cbo_market_income_additions, so neutralizing it "
            "lowers cbo_household_market_income by the weighted "
            "employer-premium total. In 2.247.2 its only other reader is the "
            "expanded base of a contributed surtax "
            "(gov.contrib.crfb.surtax.increased_base.sources), which is off. "
            "The total is about $864 billion at 2024 (the "
            "employed policyholders' part of BEA NIPA 7.8 line 17's $977.0 "
            "billion, the meps_esi_premiums anchor; the stage measured $863.9 "
            "billion over 74.0 million weighted employed policyholders on the "
            "default 2023-2025 pool, before calibration). The floor sits at "
            "about half of that. A structural zero means the column was "
            "dropped or the stage never ran."
        ),
        "issue": "PolicyEngine/microcosm#454",
    },
    {
        "id": "prior_year_self_employment_neutralization",
        "name": "Prior-year self-employment support neutralization",
        "parameter_changes": {},
        "neutralized_variable": "self_employment_income_last_year",
        "budget_measure": "tax_unit_earned_income_last_year",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["self_employment_income_last_year"],
        "min_abs_effect": 1_000_000_000.0,
        "reason": (
            "PolicyEngine-US adds self_employment_income_last_year to "
            "earned_income_last_year and then aggregates it over tax-unit "
            "nondependents. The Wyden-Smith ACTC lookback is a downstream "
            "policy consumer, and from PolicyEngine-US 2.239.23 Oklahoma's "
            "EITC is another, because a filer may use the prior year's "
            "earnings. Both also read formula-owned prior-year wages, so "
            "neutralizing this one leaf is the unique coverage probe. The "
            "SHA-locked strict equal-share 2022-2024 ASEC "
            "pool carries $357.24 billion of weighted net source amount; "
            "without the adjacent-year carry the neutralization is a "
            "structural zero. The distinct "
            "previous_year_income_available flag has no formula consumer in "
            "PolicyEngine-US 2.2.1 and remains protected by the hard "
            "non-default column gate."
        ),
        "issue": "PolicyEngine/microcosm#38",
    },
    {
        "id": "keogh_distribution_neutralization",
        "name": "Keogh distribution neutralization",
        "parameter_changes": {},
        "neutralized_variable": "keogh_distributions",
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["keogh_distributions"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "PolicyEngine-US includes keogh_distributions directly in taxable "
            "retirement distributions and federal gross income. Neutralizing "
            "only the measured code-5 ASEC leaf lowers federal income tax. On "
            "the 865,046-person staged Build-J support, the locked ASEC source "
            "carries $148.97 million of weighted Keogh distributions and the "
            "baseline-minus-neutralized income-tax effect is +$24.47 million. "
            "Without the restored DST_SC*/DST_VAL* mapping the effect is a "
            "structural zero."
        ),
        "issue": "PolicyEngine/microcosm#38",
    },
    {
        "id": "tip_income_neutralization",
        "name": "Tip income neutralization",
        "parameter_changes": {},
        "neutralized_variable": "tip_income",
        "budget_measure": "income_tax",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["tip_income"],
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "PolicyEngine-US treats W-2 wages as already containing tips; "
            "tip_income is the attribution column whose only federal tax "
            "channel is the OBBBA qualified-tips deduction (2025-2028), so "
            "the probe runs at 2026 law and the sign is negative: "
            "neutralizing the column removes the deduction and raises "
            "reform-side tax. Measured on certified Build N (549 carriers, "
            "$34.28 billion weighted): baseline-minus-reform -$1.63 "
            "billion. External class: IRS SOI W-2 Table 4.B Box 7 $26.79 "
            "billion (TY2020); JCT JCX-35-25 no-tax-on-tips FY2026 "
            "-$10.121 billion (ledger fact jct.obbba_title_vii.fy2026."
            "no_tax_on_tips.revenue_effect); Treasury filing-season claims "
            "over 7.5 million filers averaging over $7,000 (sb0517, June "
            "2026). A structural zero means the tip attribution column was "
            "dropped or the deduction channel broke."
        ),
        "issue": "PolicyEngine/microcosm#451",
    },
    {
        "id": "fsla_overtime_premium_neutralization",
        "name": "FLSA overtime premium neutralization",
        "parameter_changes": {},
        "neutralized_variable": "fsla_overtime_premium",
        "budget_measure": "income_tax",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["fsla_overtime_premium"],
        "min_abs_effect": 4_000_000_000.0,
        "reason": (
            "PolicyEngine-US treats W-2 wages as already containing "
            "overtime; fsla_overtime_premium is the attribution column "
            "whose only federal tax channel is the OBBBA qualified-overtime "
            "deduction (2025-2028), so the probe runs at 2026 law with a "
            "negative expected sign. Measured on certified Build N (8,748 "
            "carriers, $114.79 billion weighted): baseline-minus-reform "
            "-$16.86 billion. External anchors: JCT JCX-35-25 "
            "no-tax-on-overtime FY2026 -$32.806 billion (ledger fact "
            "jct.obbba_title_vii.fy2026.no_tax_on_overtime.revenue_effect "
            "— the only exact-valued official overtime anchor: no BLS or "
            "Census FLSA-premium aggregate exists); Treasury filing-season "
            "claims over 29 million filers averaging over $3,100, an "
            "approximately $90 billion claimed floor (sb0517, June 2026). "
            "A structural zero means the attribution column was dropped or "
            "the deduction channel broke."
        ),
        "issue": "PolicyEngine/microcosm#451",
    },
    {
        "id": "household_head_childcare_cap_neutralization",
        "name": "Household-head childcare earned-cap neutralization",
        "parameter_changes": {},
        "neutralized_variable": "is_household_head",
        "budget_measure": "spm_unit_capped_work_childcare_expenses",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["is_household_head"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "PolicyEngine-US uses is_household_head to identify whose earnings "
            "cap SPM work-childcare expenses when an SPM unit contains multiple "
            "tax units. Neutralizing only the measured head flag falls back to "
            "tax-unit roles and changes the cap. On the 865,046-person staged "
            "Build-J artifact, baseline-minus-neutralized capped expenses are "
            "-$265.50 million. Without the restored P_SEQ input the "
            "neutralization is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#38",
    },
    {
        "id": "self_employed_health_premium_neutralization",
        "name": "Self-employed health premium neutralization",
        "parameter_changes": {},
        "neutralized_variable": "health_insurance_premiums",
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["health_insurance_premiums", "is_self_employed"],
        "min_abs_effect": 300_000_000.0,
        "reason": (
            "PolicyEngine-US computes the section 162(l) self-employed health "
            "ALD as min(total_self_employment_income, "
            "self_employed_health_insurance_premiums), where the premium "
            "aggregation adds the person health_insurance_premiums input under "
            "the is_self_employed gate — the two leaves the deterministic "
            "attribution operation of the other_health_insurance_premiums "
            "release stage populates for strictly-positive Schedule C people "
            "outside the Medicare proxy and outside measured employer-"
            "sponsored coverage (the 162(l)(2)(B) subsidized-plan exclusion "
            "proxy). The Medicare-proxy guard keeps the statutory "
            "medical-expense premium concept numerically invariant, so this "
            "neutralization isolates exactly the ALD channel on federal "
            "income tax. Measured on the certified Build N frame "
            "(c3e378a-20260722T010408Z, seed 0): $16.37 billion attributed to "
            "1,402 carrier rows (3.57 million weighted people, against the "
            "SOI Pub 1304 Table 1.4 TY2023 fact of 3,595,764 returns / "
            "$31.23 billion, ledger#105, buildn v9.2 feed), baseline ALD "
            "$11.97 billion, baseline-minus-reform -$1.45 billion; the "
            "level gap to the banked SOI fact is the calibration solve's to "
            "close over this support. A structural zero means the attribution "
            "operation was dropped or the defined_for gate never opened."
        ),
        "issue": "PolicyEngine/microcosm#451",
    },
    {
        "id": "cdcc_adult_care_expense_neutralization",
        "name": "CDCC adult-care expense neutralization",
        "parameter_changes": {},
        "neutralized_variable": "pre_subsidy_care_expenses",
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["is_incapable_of_self_care", "pre_subsidy_care_expenses"],
        "min_abs_effect": 30_000_000.0,
        "reason": (
            "PolicyEngine-US sums pre_subsidy_care_expenses (via care_expenses) "
            "into cdcc_relevant_expenses as the section 21 adult/disabled-"
            "dependent care leg; the is_incapable_of_self_care flag supplies "
            "the 21(b)(1) qualifying individuals and the 21(d)(2) spouse "
            "deeming, and stays active in both arms so the neutralization "
            "isolates exactly the dollar leg. Measured on the certified "
            "Build N frame (c3e378a-20260722T010408Z, seed 0) after the "
            "adult_care_inputs stage: 2,067 measured PEDISDRS carriers "
            "(5.998 million weighted, a 1.76% person share consistent with the "
            "published self-care difficulty prevalence), $3.41 billion of "
            "donor-matched expenses on 137 carrier rows, baseline-minus-reform "
            "-$153.9 million on federal income tax. A structural zero means "
            "the base rebuild dropped the stage or the CDCC adult-care channel "
            "broke."
        ),
        "issue": "PolicyEngine/microcosm#451",
    },
    {
        "id": "spm_unit_energy_subsidy_neutralization",
        "name": "SPM energy-subsidy neutralization",
        "parameter_changes": {},
        "neutralized_variable": "spm_unit_energy_subsidy",
        "budget_measure": "spm_unit_benefits",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["spm_unit_energy_subsidy"],
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "PolicyEngine-US adds this measured LIHEAP resource dollar-for-dollar "
            "to spm_unit_benefits. Neutralizing the leaf must therefore lower "
            "benefits by its weighted source mass; without the restored "
            "SPM_ENGVAL carry, the effect is a structural zero. No OBBBA "
            "provision consumes this SPM resource, so the direct neutralization "
            "is the uniquely isolating policy-engine probe. Under PolicyEngine-US "
            "2.x this measure reaches SPM geography: spm_unit_benefits adds "
            "spm_unit_capped_housing_subsidy, which consults the calculator's "
            "canonical housing portion for housing-assisted units only. Every SPM "
            "unit with positive housing assistance must therefore carry a "
            "five-digit string county_fips, and every SPM unit evaluated on that "
            "path must classify at least one adult; an SPMInputError of "
            "SPM_GEOGRAPHY_REQUIRED or SPM_COMPOSITION_REQUIRED here is an SPM "
            "input defect, not a LIHEAP coverage failure."
        ),
        "issue": "PolicyEngine/microcosm#32",
    },
    {
        "id": "medicare_take_up_neutralization",
        "name": "Measured Medicare enrollment neutralization",
        "parameter_changes": {},
        "neutralized_variable": "takes_up_medicare_if_eligible",
        "budget_measure": "medicare_cost",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["takes_up_medicare_if_eligible"],
        "min_abs_effect": 1_000_000_000.0,
        "reason": (
            "PolicyEngine-US computes medicare_enrolled from the measured "
            "takes_up_medicare_if_eligible leaf and modeled eligibility, then "
            "gates Medicare costs on enrollment. Neutralizing only the "
            "restored MCARE == 1 leaf must reduce aggregate Medicare cost; "
            "without the measured carry the probe is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#312",
    },
    {
        "id": "ssi_asset_limit_10k_20k",
        "name": "SSI asset limits raised to $10k individual / $20k couple",
        "parameter_changes": {
            "gov.ssa.ssi.eligibility.resources.limit.individual": {
                "2024-01-01.2100-12-31": 10_000
            },
            "gov.ssa.ssi.eligibility.resources.limit.couple": {
                "2024-01-01.2100-12-31": 20_000
            },
        },
        "budget_measure": "ssi",
        "period": 2024,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": list(SSI_COUNTABLE_RESOURCE_ASSETS),
        "min_abs_effect": 1_000_000_000.0,
        "reason": (
            "Raising the SSI resource limit is a pure relaxation that only "
            "changes who passes meets_ssi_resource_test, which compares "
            "ssi_countable_resources = bank_account_assets + stock_assets + "
            "bond_assets against the limit. With those asset inputs absent, "
            "countable resources are 0 for every record, everyone already "
            "passes the resource test, and raising the limit scores exactly "
            "$0. Dense-native reference: +$1.6B at $10k/$20k, ~+$16.1B with no "
            "limit (PolicyEngine/microcosm#356)."
        ),
        "issue": "PolicyEngine/microcosm#356",
    },
    {
        "id": "ssi_disability_criteria_neutralization",
        "name": "SSI disability-criteria neutralization",
        "parameter_changes": {},
        "neutralized_variable": "meets_ssi_disability_criteria",
        "budget_measure": "ssi",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["meets_ssi_disability_criteria"],
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "PolicyEngine-US requires the person-level disability criterion "
            "for non-aged SSI eligibility. Neutralizing only the restored "
            "SIPP-imputed criterion must therefore remove SSI from otherwise "
            "eligible disabled or blind people, so baseline-minus-neutralized "
            "SSI is positive. If the post-reference exported input is absent "
            "or degenerate, this isolated eligibility channel scores exactly "
            "$0. A deterministic 6,000-source-household Build-J smoke with "
            "the pinned SIPP and SCF donors scored +$586.393 million "
            "baseline-minus-neutralized SSI; the $100 million floor retains "
            "ample sampling margin while rejecting a materially weakened "
            "criterion channel."
        ),
        "issue": "PolicyEngine/microcosm#312",
    },
    {
        "id": "ssi_take_up_neutralization",
        "name": "SSI take-up neutralization",
        "parameter_changes": {},
        "neutralized_variable": "takes_up_ssi_if_eligible",
        "budget_measure": "ssi",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["takes_up_ssi_if_eligible"],
        "min_abs_effect": 10_000_000_000.0,
        "reason": (
            "PolicyEngine-US gates SSI benefits on the restored person-level "
            "take-up leaf after eligibility. Neutralizing only that leaf must "
            "therefore remove SSI from source-reported and SSA-count-calibrated "
            "recipients, so baseline-minus-neutralized SSI is positive. If the "
            "restored exported input is absent, all false, or not persisted, "
            "this isolated channel scores exactly $0. A production-ingredient "
            "sparse smoke (staged artifact sha256 c5939dad81153da51b2cc57081"
            "ddb3e729700366144868df742b3ad86eafcd7c; restored artifact sha256 "
            "9269360d3409fdc15c90c43dda394ada6c91eff5bb64c12ccd9def7d670dd077) "
            "measured +$57,114,569,526.38 of baseline-minus-neutralized 2024 "
            "SSI. The $10 billion floor retains over 5.7x observed margin while "
            "rejecting a materially degenerate persisted flag."
        ),
        "issue": "PolicyEngine/microcosm#312",
    },
    {
        "id": "head_start_take_up_neutralization",
        "name": "Measured Head Start take-up neutralization",
        "parameter_changes": {},
        "neutralized_variable": "takes_up_head_start_if_eligible",
        "budget_measure": "head_start",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": list(HEAD_START_INPUTS),
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "PolicyEngine-US gates Head Start benefits on the person-level "
            "take-up leaf after modeled age, income, and categorical "
            "eligibility. Neutralizing only the restored SIPP response model "
            "must therefore remove Head Start from measured-proxy recipients, "
            "so baseline-minus-neutralized Head Start is positive. If the "
            "restored export is absent, all false, or not persisted, this "
            "isolated channel scores exactly $0. A production-ingredient sparse "
            "smoke (staged artifact sha256 "
            "67ad74b9ad9222ed342a0279dfc8175e872966fa59f86aeecb7fad52021ba500) "
            "measured +$4,575,181,976.69 of baseline-minus-neutralized 2024 "
            "Head Start. The $100 million floor retains over 45x observed "
            "margin while remaining far above numerical noise."
        ),
        "issue": "PolicyEngine/microcosm#312",
    },
    {
        "id": "aotc_abolition",
        "name": "American Opportunity Tax Credit abolition",
        "parameter_changes": {
            "gov.irs.credits.education.american_opportunity_credit.abolition": {
                "2024-01-01.2100-12-31": True
            }
        },
        "budget_measure": "american_opportunity_credit",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": list(AOTC_EDUCATION_INPUTS),
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "Abolishing the American Opportunity Tax Credit sets the credit "
            "to zero, so baseline-minus-reform AOTC must be positive. With "
            "qualified tuition or any of the five affirmative AOTC factual "
            "inputs absent or degenerate, the baseline credit is a structural "
            "zero and the abolition scores exactly $0."
        ),
        "issue": "PolicyEngine/microcosm#253",
    },
    {
        "id": "savers_credit_abolition",
        "name": "Retirement Saver's Credit abolition",
        "parameter_changes": {
            "gov.irs.credits.retirement_saving.contributions_cap": {
                "2024-01-01.2100-12-31": 0
            }
        },
        "budget_measure": "savers_credit",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": list(RETIREMENT_CONTRIBUTION_INPUTS),
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "Setting the Saver's Credit contribution cap to zero abolishes "
            "the credit, so baseline-minus-reform Saver's Credit must be "
            "positive. PolicyEngine-US builds qualified contributions from "
            "the realized forms of all five desired retirement-contribution "
            "inputs. If the desired-input family is absent or degenerate, "
            "the baseline credit is a structural zero and abolition scores $0."
        ),
        "issue": "PolicyEngine/microcosm#278",
    },
    {
        "id": "qbi_reit_ptp_rate_abolition",
        "name": "Section 199A qualified REIT/PTP component abolition",
        "parameter_changes": {
            "gov.irs.deductions.qbi.max.reit_ptp_rate": {"2024-01-01.2100-12-31": 0}
        },
        "budget_measure": "qualified_business_income_deduction",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["qualified_reit_and_ptp_income"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Setting only the qualified REIT/PTP component rate to zero "
            "removes that component from the Section 199A deduction, so "
            "baseline-minus-reform QBID must be positive. Without populated "
            "qualified_reit_and_ptp_income the change is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#298",
    },
    {
        "id": "qbi_wage_property_guardrails_zeroed",
        "name": "Section 199A W-2 wage and UBIA guardrails zeroed",
        "parameter_changes": {
            "gov.irs.deductions.qbi.max.w2_wages.rate": {"2024-01-01.2100-12-31": 0},
            "gov.irs.deductions.qbi.max.w2_wages.alt_rate": {
                "2024-01-01.2100-12-31": 0
            },
            "gov.irs.deductions.qbi.max.business_property.rate": {
                "2024-01-01.2100-12-31": 0
            },
        },
        "budget_measure": "qualified_business_income_deduction",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": [
            "w2_wages_from_qualified_business",
            "unadjusted_basis_qualified_property",
        ],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Zeroing all W-2 wage and UBIA cap rates tightens the Section "
            "199A deduction for high-income qualified businesses, so "
            "baseline-minus-reform QBID must be positive. If the total W-2 "
            "and UBIA inputs are absent, both baseline and reform guardrails "
            "are zero and the change is a structural zero. The archived "
            "all-or-nothing SSTB routing leaves its SSTB-allocable copies to "
            "the hard signal gate rather than overclaiming reform coverage."
        ),
        "issue": "PolicyEngine/microcosm#298",
    },
    {
        "id": "qbi_farm_operations_income_exclusion",
        "name": "Exclude farm-operations income from Section 199A QBI",
        "parameter_changes": {},
        "list_edits": {
            "gov.irs.deductions.qbi.income_definition": {
                "period": "2026-01-01.2026-12-31",
                "remove": ["farm_operations_income"],
            }
        },
        "budget_measure": "qualified_business_income_deduction",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "either",
        "binding_inputs": ["farm_operations_income"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Removing only farm_operations_income from the 2026 Section 199A "
            "income definition isolates the restored Schedule F leaf. The "
            "leaf is signed and two-channel: the ASEC channel carries the "
            "measured FRSE farm self-employment values (net-positive in the "
            "pooled frame) and the PUF channel carries the donor-pinned "
            "signed Schedule F values (net-negative, loss-heavy, "
            "microcosm#435), so the aggregate QBID effect direction is a "
            "property of the frame mix and the solve, not of coverage. The "
            "probe therefore requires a binding effect of at least the floor "
            "in either direction; a structural zero still fails."
        ),
        "issue": "PolicyEngine/microcosm#298",
    },
    {
        "id": "qbi_farm_rent_income_exclusion",
        "name": "Exclude farm-rent income from Section 199A QBI",
        "parameter_changes": {},
        "list_edits": {
            "gov.irs.deductions.qbi.income_definition": {
                "period": "2026-01-01.2026-12-31",
                "remove": ["farm_rent_income"],
            }
        },
        "budget_measure": "qualified_business_income_deduction",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["farm_rent_income"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Removing only farm_rent_income from the 2026 Section 199A income "
            "definition isolates the restored signed E27200 leaf. The real "
            "staged candidate produces +$9.14M baseline-minus-reform QBID. "
            "Without farm_rent_income the reform is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#298",
    },
    {
        "id": "niit_passive_pass_through_exclusion",
        "name": "Exclude passive partnership and S-corp income from the NIIT base",
        "parameter_changes": {},
        "list_edits": {
            "gov.irs.investment.income.sources": {
                "period": "2024-01-01.2024-12-31",
                "remove": ["passive_partnership_s_corp_income"],
            }
        },
        "budget_measure": "net_investment_income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["passive_partnership_s_corp_income"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Removing only passive_partnership_s_corp_income from the 2024 "
            "net investment income sources isolates the section 1411(c)(1)(A)"
            "(ii) pass-through leg, which the PUF channel carries from "
            "Schedule E line 28 columns (g) minus (f) (microcosm#1239). The "
            "donor's passive leg is net positive and concentrated at high "
            "AGI, so baseline-minus-reform NIIT must be positive; without the "
            "leaf the reform is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#1239",
    },
    {
        "id": "domestic_production_ald_reactivation",
        "name": "Former Section 199 domestic-production deduction reactivation",
        "parameter_changes": {},
        "list_edits": {
            "gov.irs.ald.deductions": {
                "period": "2024-01-01.2024-12-31",
                "add": ["domestic_production_ald"],
            }
        },
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["domestic_production_ald"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "PolicyEngine-US 2.2.1 excludes the former Section 199 deduction "
            "from current-law above-the-line deductions. This probe adds only "
            "domestic_production_ald to the installed engine's 2024 list, so "
            "baseline-minus-reform income tax must be positive. Without the "
            "restored E03240 input, reactivation is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#298",
    },
    {
        "id": "form_4952_election_neutralization",
        "name": "Form 4952 elected investment income neutralization",
        "parameter_changes": {},
        "neutralized_variable": "investment_income_elected_form_4952",
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["investment_income_elected_form_4952"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "PolicyEngine-US subtracts the tax-unit sum of "
            "investment_income_elected_form_4952 from net capital gain. "
            "Neutralizing only that leaf increases preferential net capital "
            "gain and lowers income tax, so baseline-minus-reform income tax "
            "must be positive. Without the restored E58990 input the "
            "neutralization is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#274",
    },
    {
        "id": "salt_refund_income_neutralization",
        "name": "State and local tax refund income neutralization",
        "parameter_changes": {},
        "neutralized_variable": "salt_refund_income",
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["salt_refund_income"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "PolicyEngine-US 2.145.3 counts salt_refund_income in federal "
            "gross income (gov.irs.gross_income.sources). Neutralizing only "
            "that leaf lowers adjusted gross income and income tax, so "
            "baseline-minus-reform income tax must be positive. (The 2.2.1 "
            "probe measured state income tax through three state subtraction "
            "lists; about 29 state lists now read the leaf, in both "
            "directions, so that sign is no longer fixed.) Without the "
            "restored E00700 input the neutralization is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#38",
    },
    {
        "id": "collectibles_gain_neutralization",
        "name": "Long-term collectibles gain neutralization",
        "parameter_changes": {},
        "neutralized_variable": "long_term_capital_gains_on_collectibles",
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["long_term_capital_gains_on_collectibles"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "PolicyEngine-US includes collectibles in capital_gains_28_percent_"
            "rate_gain. Neutralizing only the E24518 memo leaf reclassifies "
            "those gains from the special 28-percent bucket to the ordinary "
            "preferential capital-gain schedule, so baseline-minus-reform "
            "income tax must be positive. Without the restored leaf the "
            "neutralization is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#274",
    },
    {
        "id": "unrecaptured_section_1250_gain_neutralization",
        "name": "Unrecaptured section 1250 gain neutralization",
        "parameter_changes": {},
        "neutralized_variable": "unrecaptured_section_1250_gain",
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["unrecaptured_section_1250_gain"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "PolicyEngine-US taxes the E24515 memo leaf at the special "
            "unrecaptured-section-1250 rate. Neutralizing only that leaf "
            "reclassifies the same net gain onto the ordinary preferential "
            "capital-gain schedule, so baseline-minus-reform income tax must "
            "be positive. Without the restored leaf the neutralization is a "
            "structural zero."
        ),
        "issue": "PolicyEngine/microcosm#274",
    },
    {
        "id": "child_support_received_snap_exclusion",
        "name": "Exclude child-support receipts from SNAP unearned income",
        "parameter_changes": {},
        "list_edits": {
            "gov.usda.snap.income.sources.unearned": {
                "period": "2024-01-01.2024-12-31",
                "remove": ["child_support_received"],
            }
        },
        "budget_measure": "snap",
        "period": 2024,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": ["child_support_received"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Removing only child_support_received from SNAP unearned-income "
            "sources lowers countable income and must increase SNAP for some "
            "recipients. Without the measured/QRF child-support receipt leaf, "
            "the source-list reform is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#32",
    },
    {
        "id": "child_support_expense_snap_deduction_abolition",
        "name": "Abolish the SNAP child-support expense deduction",
        "parameter_changes": {},
        "list_edits": {
            "gov.usda.snap.income.deductions.allowed": {
                "period": "2024-01-01.2024-12-31",
                "remove": ["snap_child_support_deduction"],
            }
        },
        "budget_measure": "snap",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["child_support_expense"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Removing only snap_child_support_deduction raises countable net "
            "income and must reduce SNAP in states that take the expense as a "
            "net-income deduction. Without the measured/QRF positive expense "
            "leaf, abolition is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#32",
    },
    {
        "id": "disability_benefits_snap_exclusion",
        "name": "Exclude disability benefits from SNAP unearned income",
        "parameter_changes": {},
        "list_edits": {
            "gov.usda.snap.income.sources.unearned": {
                "period": "2024-01-01.2024-12-31",
                "remove": ["disability_benefits"],
            }
        },
        "budget_measure": "snap",
        "period": 2024,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": ["disability_benefits"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Removing only disability_benefits from SNAP unearned-income "
            "sources lowers countable income and must increase SNAP for some "
            "recipients. Without the measured/QRF non-workers-compensation "
            "benefit leaf, the source-list reform is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#38",
    },
    {
        "id": "workers_compensation_snap_exclusion",
        "name": "Exclude workers' compensation from SNAP unearned income",
        "parameter_changes": {},
        "list_edits": {
            "gov.usda.snap.income.sources.unearned": {
                "period": "2024-01-01.2024-12-31",
                "remove": ["workers_compensation"],
            }
        },
        "budget_measure": "snap",
        "period": 2024,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": ["workers_compensation"],
        "min_abs_effect": 10_000_000.0,
        "reason": (
            "Removing only workers_compensation from SNAP unearned-income "
            "sources lowers countable income and must increase SNAP for some "
            "recipients. On the 2026-09-27 Route A export (PolicyEngine-US "
            "2.2.1) the corrected list scored +$277.9M reform-minus-baseline "
            "over all 1,708 households carrying the leaf; without the measured "
            "WC_VAL carry and PUF-half QRF, the source-list reform is a "
            "structural zero. The probe declares only the removal, so it "
            "resolves against the installed engine's person-level unearned "
            "sources: the whole list it pinned before re-added TANF, which "
            "2.2.1 counts once on unearned_spm_unit."
        ),
        "issue": "PolicyEngine/microcosm#32",
    },
    {
        "id": "wic_claim_neutralization",
        "name": "WIC claim neutralization",
        "parameter_changes": {},
        "neutralized_variable": "takes_up_wic_if_eligible",
        "budget_measure": "wic",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["takes_up_wic_if_eligible"],
        "min_abs_effect": 25_000_000.0,
        "reason": (
            "PolicyEngine-US multiplies each eligible person's monthly WIC "
            "food package by takes_up_wic_if_eligible. A 6,000-household production-"
            "ingredient smoke with the FNS category-rate stage scored "
            "+$57.19M baseline-minus-neutralized; without the restored claim "
            "surface the probe is a structural zero."
        ),
        "issue": "PolicyEngine/microcosm#312",
    },
    {
        "id": "educator_expense_ald_abolition",
        "name": "Abolish the educator-expense above-the-line deduction",
        "parameter_changes": {},
        "list_edits": {
            "gov.irs.ald.deductions": {
                "period": "2024-01-01.2024-12-31",
                "remove": ["educator_expense_ald"],
            }
        },
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": ["educator_expense"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Removing only educator_expense_ald (the capped deduction built "
            "from the educator_expense input; policyengine-us lists it in the "
            "above-the-line deduction sources in place of the raw input) "
            "raises taxable income and must increase income tax for some "
            "filers. Without the restored PUF E03220 leaf, abolition is a "
            "structural zero."
        ),
        "issue": "PolicyEngine/microcosm#32",
    },
    {
        "id": "alimony_expense_ald_abolition",
        "name": "Alimony expense above-the-line deduction abolition",
        "parameter_changes": {},
        "list_edits": {
            "gov.irs.ald.deductions": {
                "period": "2024-01-01.2024-12-31",
                "remove": ["alimony_expense_ald"],
            }
        },
        "budget_measure": "income_tax",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["alimony_expense"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Removing only alimony_expense_ald from the above-the-line "
            "deduction list raises payers' taxable income, so "
            "baseline-minus-reform income tax must be negative. The "
            "divorce_year_threshold bracket is not used: since "
            "PolicyEngine-US a8e8a2e2ab it also gates the recipient-side "
            "taxable_alimony_income, so flipping it untaxes receipts too; on "
            "the 2026-09-27 Route A export that scored +$1.89B, the wrong "
            "sign. On the same export the corrected list scored -$2.52B. With "
            "alimony_expense absent or degenerate, the abolition scores "
            "exactly $0."
        ),
        "issue": "PolicyEngine/microcosm#38",
    },
    {
        "id": "obbba_casualty_loss_limit",
        "name": "OBBBA casualty-loss deduction reactivation",
        "parameter_changes": {
            "gov.irs.deductions.itemized.casualty.active": {
                "2026-01-01.2026-12-31": True
            }
        },
        "budget_measure": "income_tax",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["casualty_loss"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Reactivating the casualty-loss deduction lowers income tax only "
            "for tax units with casualty_loss above the statutory AGI floor, "
            "so baseline-minus-reform income tax must be positive. With the "
            "casualty-loss input absent or degenerate, the reactivation scores "
            "exactly $0."
        ),
        "issue": "PolicyEngine/microcosm#32",
    },
    {
        "id": "obbba_misc_itemized_deductions",
        "name": "OBBBA miscellaneous-itemized deduction reactivation",
        "parameter_changes": {
            "gov.irs.deductions.itemized.misc.applies": {"2026-01-01.2026-12-31": True}
        },
        "budget_measure": "income_tax",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["unreimbursed_business_employee_expenses"],
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "Reactivating the miscellaneous itemized deduction lowers income "
            "tax only for tax units with qualifying expenses above its AGI "
            "floor, so baseline-minus-reform income tax must be positive. "
            "Without unreimbursed_business_employee_expenses, the retired "
            "pipeline's only populated miscellaneous-expense input, the "
            "reactivation is a structural zero on the export."
        ),
        "issue": "PolicyEngine/microcosm#32",
    },
    {
        "id": "obbba_cdcc",
        "name": "OBBBA Child and Dependent Care Credit reversion",
        "parameter_changes": {
            "gov.irs.credits.cdcc.phase_out.max": {"2026-01-01.2026-12-31": 0.35},
            "gov.irs.credits.cdcc.phase_out.min": {"2026-01-01.2026-12-31": 0.2},
            "gov.irs.credits.cdcc.phase_out.amended_structure.applies": {
                "2026-01-01.2026-12-31": False
            },
        },
        "budget_measure": "income_tax",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["spm_unit_pre_subsidy_childcare_expenses"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Reverting the OBBBA CDCC enhancement raises income tax, so "
            "baseline-minus-reform income tax must be negative. With measured "
            "pre-subsidy childcare expenses absent or degenerate, no filer has "
            "qualifying care expenses and the reversion scores exactly $0."
        ),
        "issue": "PolicyEngine/microcosm#278",
    },
    {
        "id": "obbba_no_tax_on_tips",
        "name": "OBBBA no-tax-on-tips deduction",
        "parameter_changes": {
            "gov.irs.deductions.tip_income.cap": {"2026-01-01.2026-12-31": 0}
        },
        "budget_measure": "income_tax",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": [
            "tip_income",
            "treasury_tipped_occupation_code",
        ],
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "Setting the OBBBA tip-deduction cap to zero removes the deduction, "
            "so baseline-minus-reform income tax must be negative in 2026. "
            "With tip_income or the Treasury tipped-occupation code absent, "
            "qualified tip income is zero and the repeal scores exactly $0. "
            "External anchor: JCT JCX-35-25 no-tax-on-tips FY2026 -$10.121 "
            "billion (ledger fact jct.obbba_title_vii.fy2026.no_tax_on_tips."
            "revenue_effect); certified Build N measures -$1.63 billion."
        ),
        "issue": "PolicyEngine/microcosm#38",
    },
    {
        "id": "obbba_no_tax_on_overtime",
        "name": "OBBBA no-tax-on-overtime deduction",
        "parameter_changes": {
            "gov.irs.deductions.overtime_income.cap.JOINT": {
                "2026-01-01.2026-12-31": 0
            },
            "gov.irs.deductions.overtime_income.cap.SINGLE": {
                "2026-01-01.2026-12-31": 0
            },
            "gov.irs.deductions.overtime_income.cap.HEAD_OF_HOUSEHOLD": {
                "2026-01-01.2026-12-31": 0
            },
            "gov.irs.deductions.overtime_income.cap.SURVIVING_SPOUSE": {
                "2026-01-01.2026-12-31": 0
            },
            "gov.irs.deductions.overtime_income.cap.SEPARATE": {
                "2026-01-01.2026-12-31": 0
            },
        },
        "budget_measure": "income_tax",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["fsla_overtime_premium"],
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "Setting every OBBBA overtime-deduction cap to zero removes the "
            "deduction, so reform income tax rises and baseline-minus-reform "
            "must be negative in 2026. With fsla_overtime_premium absent or "
            "degenerate, qualified overtime is zero and the repeal scores $0. "
            "External anchor: JCT JCX-35-25 no-tax-on-overtime FY2026 "
            "-$32.806 billion (ledger fact jct.obbba_title_vii.fy2026."
            "no_tax_on_overtime.revenue_effect); certified Build N measures "
            "-$16.86 billion."
        ),
        "issue": "PolicyEngine/microcosm#242",
    },
    {
        "id": "obbba_auto_loan_interest",
        "name": "OBBBA no-tax-on-auto-loan-interest deduction",
        "parameter_changes": {
            "gov.irs.deductions.auto_loan_interest.cap": {"2026-01-01.2026-12-31": 0}
        },
        "budget_measure": "income_tax",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "negative",
        "binding_inputs": ["qualified_passenger_vehicle_loan_interest"],
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "Setting the OBBBA auto-loan-interest deduction cap to zero "
            "removes the deduction, so reform income tax rises and "
            "baseline-minus-reform must be negative in 2026. With qualified "
            "passenger-vehicle loan interest absent or degenerate, the repeal "
            "scores exactly $0."
        ),
        "issue": "PolicyEngine/microcosm#252",
    },
    {
        "id": "tx_snap_additional_vehicle_exemption_abolition",
        "name": "Texas SNAP additional-vehicle exemption abolition",
        "parameter_changes": {
            "gov.hhs.tanf.non_cash.tx_additional_vehicle_exemption": {
                "2026-01-01.2100-12-31": 0
            }
        },
        "budget_measure": "snap",
        "period": 2026,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": list(SIPP_VEHICLE_INPUTS),
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "Setting the Texas TANF non-cash additional-vehicle exemption "
            "to zero tightens the asset test used by Texas SNAP categorical "
            "eligibility, so baseline-minus-reform SNAP must be positive. "
            "PolicyEngine-US computes the exemption from both household "
            "vehicle count and value; if either restored SIPP vehicle input "
            "is absent or degenerate, this vehicle-specific reform loses its "
            "intended binding channel. A persisted 30,000-household Microcosm "
            "smoke scored +$3.58 million in 2026 SNAP."
        ),
        "issue": "PolicyEngine/microcosm#49",
    },
    {
        "id": "voluntary_filing_aca_ptc_neutralization",
        "name": "Voluntary tax filing ACA PTC neutralization",
        "parameter_changes": {},
        "neutralized_variable": "would_file_taxes_voluntarily",
        "budget_measure": "aca_ptc",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": list(VOLUNTARY_FILING_INPUTS),
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "PolicyEngine-US includes would_file_taxes_voluntarily in "
            "tax_unit_is_filer alongside required and credit filers. In "
            "2.145.3 aca_ptc is the credit before take-up, and a tax unit gets "
            "it when it files for any reason or takes up ACA coverage with a "
            "positive credit (files_return_for_aca_ptc). The credit a "
            "household receives, assigned_aca_ptc (aca_ptc times take-up), "
            "does not move under this neutralization. Neutralizing only the "
            "restored SIPP filing-response leaf removes the pre-take-up credit "
            "of eligible voluntary filers who do not take up coverage, so "
            "baseline-minus-neutralized aca_ptc must be positive. The probe "
            "checks that the filing leaf binds into the graph: with the leaf "
            "absent or degenerate, this isolated response channel scores "
            "exactly $0."
        ),
        "issue": "PolicyEngine/microcosm#312",
    },
    {
        "id": "pre_subsidy_rent_neutralization",
        "name": "Pre-subsidy rent neutralization",
        "parameter_changes": {},
        "neutralized_variable": "pre_subsidy_rent",
        "budget_measure": "snap",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["pre_subsidy_rent"],
        "min_abs_effect": 1_000_000.0,
        "reason": (
            "PolicyEngine-US includes pre_subsidy_rent in the SNAP shelter "
            "deduction. Neutralizing only the restored ACS rent leaf therefore "
            "reduces SNAP; on the pinned retired small eCPS artifact under "
            "PolicyEngine-US 1.764.6, baseline-minus-neutralized SNAP is "
            "+$11.731 billion. Without nondefault ACS rent, that effect is a "
            "structural zero. The "
            "other source-mapped housing leaves are enforced by their exact "
            "ASEC mappings and signal gate. In PolicyEngine-US 2.247.2 only "
            "two state formulas read household tenure_type: Hawaii's LIHEAP "
            "flat rate and Colorado's in-kind support rule for its SSI "
            "supplement."
        ),
        "issue": "PolicyEngine/microcosm#32",
    },
    {
        "id": "housing_assistance_take_up_neutralization",
        "name": "Measured housing-assistance take-up neutralization",
        "parameter_changes": {},
        "neutralized_variable": "takes_up_housing_assistance_if_eligible",
        "budget_measure": "housing_assistance",
        "period": 2024,
        "effect_direction": "baseline_minus_reform",
        "expected_sign": "positive",
        "binding_inputs": ["takes_up_housing_assistance_if_eligible"],
        "min_abs_effect": 100_000_000.0,
        "reason": (
            "PolicyEngine-US multiplies HUD HAP by the restored SPM-unit "
            "take-up leaf after eligibility. Microcosm keeps that leaf exactly "
            "equal to source-backed housing-assistance receipt, so neutralizing "
            "it must remove the assistance paid to measured/imputed recipients. "
            "A 6,000-household production-ingredient smoke scored $202.795 "
            "million baseline-minus-neutralized; the $100 million floor is "
            "below that observed subset effect but far above numerical noise. "
            "A default-only or absent carry makes the source reconciliation "
            "or this uniquely isolating probe fail."
        ),
        "issue": "PolicyEngine/microcosm#312",
    },
    {
        "id": "hr1_medicaid_humanitarian_eligibility_restoration",
        "name": "H.R.1 SS71109 Medicaid humanitarian-status restoration",
        "parameter_changes": {},
        "list_edits": {
            "gov.hhs.medicaid.eligibility.eligible_immigration_statuses": {
                "period": "2026-10-01.2100-12-31",
                "add": [
                    "REFUGEE",
                    "ASYLEE",
                    "DEPORTATION_WITHHELD",
                    "CONDITIONAL_ENTRANT",
                    "PAROLED_ONE_YEAR",
                ],
            }
        },
        "budget_measure": "medicaid_enrolled",
        "measure_unit": "persons",
        "period": 2027,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": ["immigration_status_str"],
        "min_abs_effect": 10_000.0,
        "reason": (
            "H.R.1 SS71109 narrows the Medicaid qualified-immigrant list to "
            "citizens, LPRs, and Cuban/Haitian entrants from 2026-10-01. The "
            "probe restores the pre-narrowing list at 2027 law, adding "
            "REFUGEE, ASYLEE, DEPORTATION_WITHHELD, PAROLED_ONE_YEAR and "
            "CONDITIONAL_ENTRANT; the source stage draws no conditional "
            "entrants, so the reform binds only through the first four values "
            "of immigration_status_str. The probe counts weighted people in "
            "medicaid_enrolled rather than summing medicaid dollars, because "
            "PolicyEngine-US prices each enrollee through "
            "medicaid_slcsp_state_denominator, an aggregate over the whole "
            "file that the household-batched post-export scorer refuses "
            "(PolicyEngine/microcosm#956). On the default-pool stage receipt "
            "(docs/evidence/us-immigration-statuses-767), 0.391 million of "
            "the 0.714 million weighted people in the restored statuses "
            "report Medicaid at interview, and the Medicaid take-up stage "
            "sets takes_up_medicaid_if_eligible for every reporter. The "
            "reform only widens the status list, so every reporter whom the "
            "narrowed list alone kept out enrolls. The 10,000-person floor is "
            "2.6% of the reporters: a structural zero fails it, and the effect "
            "clears it unless Medicaid's other rules keep out more than 97% of "
            "the reporters. A ~0 count "
            "means the humanitarian statuses regressed to zero records "
            "(microcosm #767's silent-zero failure) or the engine channel "
            "broke."
        ),
        "issue": "PolicyEngine/microcosm#767",
    },
    {
        "id": "hr1_aca_below_fpl_exception_restoration",
        "name": "H.R.1 SS71302 ACA below-FPL immigrant exception restoration",
        "parameter_changes": {
            "gov.aca.below_fpl_immigration_exception_in_effect": {
                "2026-01-01.2026-12-31": True
            }
        },
        "budget_measure": "aca_ptc",
        "period": 2026,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": ["immigration_status_str"],
        "min_abs_effect": 5_000_000.0,
        "reason": (
            "H.R.1 SS71302 repeals the 26 USC 36B(c)(1)(B) below-FPL "
            "lawfully-present exception from 2026. Restoring it for 2026 "
            "binds, at 2026 law, only through tax units containing a "
            "non-citizen who is ACA-lawfully-present yet "
            "Medicaid-ineligible by status - on this file exactly the TPS "
            "population the source stage draws to the CRS RS20844 per-country "
            "stocks (0.860 million weighted persons on the default-pool stage "
            "receipt, docs/evidence/us-immigration-statuses-767; the other "
            "humanitarian classes remain Medicaid-qualified at 2026 annual "
            "parameters). "
            "Below-poverty TPS units with marketplace take-up must regain "
            "premium tax credits above the floor; ~$0 means the TPS records "
            "vanished or the exception channel broke."
        ),
        "issue": "PolicyEngine/microcosm#767",
    },
    {
        "id": "hr1_aca_lawful_presence_restoration",
        "name": "H.R.1 SS71301 ACA lawful-presence list restoration",
        "parameter_changes": {},
        "list_edits": {
            "gov.aca.ineligible_immigration_statuses": {
                "period": "2027-01-01.2100-12-31",
                "remove": [
                    "TPS",
                    "REFUGEE",
                    "ASYLEE",
                    "DEPORTATION_WITHHELD",
                    "PAROLED_ONE_YEAR",
                ],
            }
        },
        "budget_measure": "aca_ptc",
        "period": 2027,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": ["immigration_status_str"],
        "min_abs_effect": 10_000_000.0,
        "reason": (
            "H.R.1 SS71301 adds TPS/REFUGEE/ASYLEE/DEPORTATION_WITHHELD/"
            "PAROLED_ONE_YEAR to the ACA ineligible-status list from "
            "2027-01-01. The probe restores the pre-H.R.1 list (DACA and "
            "UNDOCUMENTED only) at 2027, re-qualifying every humanitarian "
            "status the source stage draws (1.574 million weighted persons "
            "across parole, refugee, asylee and TPS on the default-pool stage "
            "receipt). Units among them with "
            "marketplace take-up must regain premium tax credits above the "
            "floor; ~$0 means the humanitarian statuses regressed or the "
            "lawful-presence channel broke."
        ),
        "issue": "PolicyEngine/microcosm#767",
    },
    {
        "id": "hr1_snap_humanitarian_eligibility_restoration",
        "name": "H.R.1 SS10108 SNAP humanitarian-status restoration",
        "parameter_changes": {},
        "list_edits": {
            "gov.usda.snap.eligibility.eligible_immigration_statuses": {
                "period": "2025-07-01.2100-12-31",
                "add": [
                    "REFUGEE",
                    "ASYLEE",
                    "DEPORTATION_WITHHELD",
                    "CONDITIONAL_ENTRANT",
                    "PAROLED_ONE_YEAR",
                ],
            }
        },
        "budget_measure": "snap",
        "period": 2026,
        "effect_direction": "reform_minus_baseline",
        "expected_sign": "positive",
        "binding_inputs": ["immigration_status_str"],
        "min_abs_effect": 25_000_000.0,
        "reason": (
            "H.R.1 SS10108 narrows SNAP alien eligibility to citizens, LPRs, "
            "Cuban/Haitian entrants, and COFA citizens from 2025-07-01 "
            "(modeled 2025-07). Restoring the pre-H.R.1 list at 2026 "
            "re-includes the REFUGEE/ASYLEE/DEPORTATION_WITHHELD/"
            "PAROLED_ONE_YEAR members the source stage draws to cited "
            "DHS/OHSS stocks; is_snap_excluded_member stops excluding them, "
            "so SNAP allotments for their households must rise above the "
            "floor. ~$0 means the humanitarian statuses regressed to zero "
            "records or the SNAP immigration channel broke."
        ),
        "issue": "PolicyEngine/microcosm#767",
    },
]


def _load(name: str) -> dict:
    return json.loads((US_PACKAGE_DIR / name).read_text(encoding="utf-8"))


def _registered_as(live: str, register_name: str) -> str:
    """A live column name, suffixed with its register spelling when renamed."""
    if register_name == live:
        return live
    return f"{live} (registered as {register_name!r})"


def build_manifest() -> dict:
    parity = _load("ecps_parity_reference.json")
    register_gaps = _load("ecps_parity_known_gaps.json")["known_gaps"]

    # The SHA-pinned reference predates PolicyEngine-US 1.777.0 and records the
    # retired WIC name. Its layers and the known-gap register names both
    # resolve through the runtime rename register the parity gate uses, so a
    # gap filed under a historical spelling is excluded, and guarded, as the
    # live column the gate exempts. A layer whose engine input the pinned
    # engine retired (REFERENCE_ECPS_RETIRED_LAYERS) is not a requirement; its
    # live successor is required in its place.
    populated_layers = {
        REFERENCE_ECPS_LAYER_RENAMES.get(name, name)
        for name, share in parity["nonzero_shares"].items()
        if float(share) > 0.0 and name not in REFERENCE_ECPS_RETIRED_LAYERS
    } | set(POST_REFERENCE_ECPS_REQUIRED_INPUTS)
    gap_register_names = project_ecps_parity_known_gap_names(register_gaps)
    known_gaps = {
        live: register_gaps[register_name]
        for live, register_name in gap_register_names.items()
    }
    ssi_assets = set(SSI_COUNTABLE_RESOURCE_ASSETS)

    missing_assets = sorted(ssi_assets - populated_layers)
    if missing_assets:
        raise ValueError(
            "SSI countable-resource asset inputs are not in the reference eCPS "
            f"populated surface, cannot pin them as required: {missing_assets}."
        )
    restored_inputs = set(RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS)
    missing_restored = sorted(restored_inputs - populated_layers)
    if missing_restored:
        raise ValueError(
            "Restored reference inputs are absent from the reference populated "
            f"surface: {missing_restored}."
        )
    stale_restored_gaps = [
        _registered_as(name, gap_register_names[name])
        for name in sorted(restored_inputs & set(known_gaps))
    ]
    if stale_restored_gaps:
        raise ValueError(
            "Restored reference inputs cannot remain in the parity-gap register: "
            f"{stale_restored_gaps}."
        )

    columns: dict[str, dict] = {}
    for name in sorted(populated_layers):
        if name in known_gaps and name not in ssi_assets:
            entry = known_gaps[name]
            columns[name] = {
                "status": "reviewed_exclusion",
                "reason": str(entry["reason"]),
                "issue": str(entry["issue"]),
            }
            if gap_register_names[name] != name:
                columns[name]["note"] = (
                    "Filed in ecps_parity_known_gaps.json under the pinned "
                    f"reference's historical name {gap_register_names[name]!r}."
                )
        else:
            column = {"status": "required"}
            if name in ssi_assets:
                # These are currently absent; #368 forbids an exclusion so the
                # gate fails until Build J restores them.
                column["note"] = (
                    "SSI countable-resource asset input; required with NO "
                    "reviewed exclusion per PolicyEngine/microcosm#368 so the "
                    "gate fails until the asset stage is restored (Deliverable "
                    "2). Currently absent — this is the intended red gate."
                )
            elif name in POST_REFERENCE_COLUMN_NOTES:
                column["note"] = POST_REFERENCE_COLUMN_NOTES[name]
            columns[name] = column

    required = sorted(n for n, c in columns.items() if c["status"] == "required")
    reviewed = sorted(
        n for n, c in columns.items() if c["status"] == "reviewed_exclusion"
    )

    # Provenance without naming the retired data package. Only the eCPS parity
    # reference, its loader, and its test are allow-listed to name the incumbent
    # (test_us_plan.test_no_incumbent_data_package_references_in_live_tree); this
    # manifest is not, so it records the sha-locked coordinates that DON'T name a
    # package (filename + content sha + revision + vintage) and points at that
    # allow-listed parity reference for the full record. Nothing reads these
    # fields — the gate and the anti-rot check derive the surface from
    # ecps_parity_reference.json directly — so this stays pure documentation.
    parity_source = dict(parity["source"])
    reference = {
        "derived_from": "ecps_parity_reference.json",
        "filename": str(parity_source.get("filename", "")),
        "revision": str(parity_source.get("revision", "")),
        "sha256": str(parity_source.get("sha256", "")),
        "vintage": str(parity_source.get("vintage", "")),
        "period": str(parity_source.get("period", "")),
        "note": (
            "Column surface derived from the populated input layers of the "
            "pinned, sha-verified reference eCPS recorded in "
            "ecps_parity_reference.json (the launch parity contract, "
            "PolicyEngine/microcosm#313) — the single allow-listed record of the "
            "incumbent coordinates. This manifest names no data package."
        ),
    }

    return {
        "schema_version": US_RELEASE_INPUT_COVERAGE_SCHEMA_VERSION,
        "issue": "PolicyEngine/microcosm#368",
        "description": (
            "Declared full-coverage contract for a US release: every input "
            "column the reference eCPS exports must be persisted as a key with "
            "non-default signal, or carry a reviewed exclusion. Enforced as a "
            "hard release gate (microcosm.build.us_runtime.release_input_"
            "coverage) that generalizes assert_required_us_release_source_"
            "columns from 5 columns to the full eCPS input surface. Its "
            "reform-coverage probes declare list-valued parameter changes as "
            "list_edits (items removed or added), resolved against the "
            "installed PolicyEngine-US baseline when each reform is built; "
            "schema_version 2 refuses a whole list pinned in parameter_changes."
        ),
        "reference": reference,
        "derivation": (
            "Required surface = input columns in the pinned, sha-verified "
            "ecps_parity_reference.json populated layers, plus the documented "
            "post-reference fsla_overtime_premium, "
            "qualified_passenger_vehicle_loan_interest, five desired "
            "retirement-contribution inputs, "
            "meets_ssi_disability_criteria required by shipped validation "
            "probes, the #282 Schedule-D capital-gain-distributions "
            "route leg schedule_d_capital_gain_distributions "
            "(PolicyEngine/microcosm#462), the three ASEC reported-receipt "
            "inputs receives_wic, receives_snap, receives_tanf that the ACS "
            "local-area transfer requires in its donor "
            "(PolicyEngine/microcosm#978 option 1), the work-experience inputs "
            "detailed_industry_recode, major_industry_recode, worked_last_year "
            "(PolicyEngine/microcosm#719), the immigration stage's entry clock "
            "years_since_us_entry (PolicyEngine/microcosm#776), the public "
            "defined-benefit pension "
            "leaves taxable_public_pension_income and "
            "tax_exempt_public_pension_income (PolicyEngine/microcosm#1068), "
            "the federal subset taxable_federal_pension_income "
            "(PolicyEngine/microcosm#2173), the disability months "
            "months_receiving_social_security_disability "
            "(PolicyEngine/microcosm#876), "
            "and the engine's declared "
            "dataset source input is_spm_independent_minor_role (the "
            "spm_independence_role base-builder stage; "
            "PolicyEngine/microcosm#893). "
            "status='reviewed_exclusion' for ecps_parity_known_gaps.json entries "
            "(reason+issue from that register); EXCEPT every primary-source "
            "restoration pinned by RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS "
            "(including the Section 199A QBI family), and the SSI countable-"
            "resource asset inputs (bank_account_assets, "
            "stock_assets, bond_assets), which are status='required' with NO "
            "exclusion per PolicyEngine/microcosm#368 "
            "so the gate fails on today's artifacts and asset restoration "
            "(Deliverable 2) turns it green. All other populated layers are "
            "'required'. Regenerate with "
            "tools/build_us_release_input_coverage_manifest.py."
        ),
        "counts": {
            "required": len(required),
            "reviewed_exclusion": len(reviewed),
            "total": len(columns),
        },
        "ssi_countable_resource_assets": list(SSI_COUNTABLE_RESOURCE_ASSETS),
        "columns": columns,
        "reform_coverage_probes": REFORM_COVERAGE_PROBES,
    }


def main() -> None:
    manifest = build_manifest()
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {MANIFEST_PATH} — {manifest['counts']['required']} required, "
        f"{manifest['counts']['reviewed_exclusion']} reviewed exclusions, "
        f"{len(manifest['reform_coverage_probes'])} reform probe(s)."
    )


if __name__ == "__main__":
    main()
