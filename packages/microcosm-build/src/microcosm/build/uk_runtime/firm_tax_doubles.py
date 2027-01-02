"""Rule doubles for the seven UK firm taxes (policyengine-uk 14babd3d8, period 2024).

Tier 2 step T2, re-pinned in step N0. Pure numpy copies of policyengine-uk's
firm tax formulas at commit 14babd3d8 (branch firm-pillar-two, the top of the
draft firm stack, PRs PolicyEngine/policyengine-uk#2940 and #3042-#3091;
unmerged, so the pin is repeated when the stack merges), for period 2024
(tax year 2024-25): VAT, employer Class 1 NIC with the Employment Allowance,
the apprenticeship levy, business rates in England, corporation tax with the
R&D expenditure credit, and the bank surcharge. They read the exported firm
table's policyengine-uk columns; a missing column takes policyengine-uk's
default. Where policyengine-uk differs from the law, the double follows
policyengine-uk.

Dtype rule (pre-output amendment, 8 December 2026). policyengine-uk stores
every firm variable in its variable dtype (float32 for floats, int32 for
ints, bool), and its formulas combine those arrays with parameters that are
Python scalars. So each double casts its inputs to the stored dtypes,
computes each policyengine-uk variable by that variable's own expression, in
its order of operations, with the dtype numpy gives policyengine-uk at each
step, and casts the result to the stored dtype before anything reads it.
Every step carries an explicit dtype (``F`` float32, ``D`` float64, ``I``
int32); nothing relies on numpy's promotion rules. The steps policyengine-uk
runs in float64 are marked ``# float64 in pe-uk``.

A table that sets an input the doubles do not model (any row different from
policyengine-uk's default) is refused with a ``ValueError`` naming the
column. So is a head count above int32 range (2**31 - 1), which policyengine-uk
cannot store. Head-count products are float64, as in policyengine-uk
(from 32c8e0a37), which casts head counts to float before multiplying by the
threshold.

Step N0 (17 December 2026) follows two rule changes between 32c8e0a37 and
14babd3d8. The VAT partial exemption de minimis tests (SI 1995/2518 regs 106
and 105A) apply by default, and ``firm_applies_partial_exemption_de_minimis``
is a modelled input; reg 106ZA is not modelled, as in policyengine-uk. The
previous year's secondary Class 1 liabilities, which the Employment Allowance
limit reads, are estimated from this year's payroll at the previous year's
rate and threshold (policyengine-uk's C10). Inputs added to policyengine-uk
after 32c8e0a37 that reach a doubled output are refused unless at their
default.

Parity with policyengine-uk is shown by the committed fixture
``tests/fixtures/uk/firm_tax_parity_2024`` (synthetic rows evaluated by
policyengine-uk) and by the policyengine-uk session's check of the thinned
builds.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pandas as pd

F = np.float32
D = np.float64
I = np.int32  # noqa: E741 - int32, policyengine-uk's int dtype

UK_FIRM_TAX_DOUBLES_POLICYENGINE_UK_COMMIT = "14babd3d8"
UK_FIRM_TAX_DOUBLES_PERIOD = 2024
#: sha256 of the parity fixture's inputs (``tests/fixtures/uk/firm_tax_parity_2024``),
#: frozen before any policyengine-uk output existed (re-frozen on 8 December with
#: three rows above int32 head-count range, and on 17 December, step N0, with
#: the de minimis column and the de minimis and prior-year edge rows); the
#: doubles equal policyengine-uk on its rows.
UK_FIRM_TAX_DOUBLES_PARITY_INPUTS_SHA256 = (
    "f9a62b60dcc571f40f0ffaf645810a9cb5be1cb86a640031628962e1ceec744e"
)
#: sha256 of the policyengine-uk outputs on those rows (pe-uk 14babd3d8,
#: policyengine-core 3.43.0, numpy 2.5.4).
UK_FIRM_TAX_DOUBLES_PARITY_OUTPUTS_SHA256 = (
    "4de29405c677f71bbcce1c33f0928368298fea1d455616217afc57beee7914bd"
)

# --- parameters at period 2024, as the formulas receive them (Python scalars) ---
# gov.hmrc.vat
VAT_REGISTRATION_THRESHOLD = 90_000  # registration.threshold
VAT_STANDARD_RATE = 0.2  # standard_rate
VAT_REDUCED_RATE = 0.05  # reduced_rate
VAT_ROUNDING_THRESHOLD = 400_000  # partial_exemption.rounding_threshold (monthly)
# partial_exemption.de_minimis (reg 106) and its simplified test (reg 105A)
VAT_DE_MINIMIS_MONTHLY_LIMIT = 625  # monthly_limit
VAT_DE_MINIMIS_INPUT_TAX_SHARE = 0.5  # input_tax_share
VAT_DE_MINIMIS_SIMPLIFIED_IN_EFFECT = True  # simplified.in_effect (from 1 April 2010)
VAT_DE_MINIMIS_SIMPLIFIED_MONTHLY_LIMIT = 625  # simplified.monthly_limit
VAT_DE_MINIMIS_SIMPLIFIED_EXEMPT_SUPPLIES_SHARE = 0.5  # simplified share
MONTHS_IN_YEAR = 12  # policyengine_core.commons.formulas
WEEKS_IN_YEAR = 52
# gov.hmrc.national_insurance
NIC_SECONDARY_THRESHOLD_WEEKLY = 175  # class_1.employer_scale.components[1].threshold
NIC_SECONDARY_RATE = 0.138  # class_1.employer_scale.components[1].rate
# The same two at the previous year (period 2023, as
# firm_prior_year_secondary_class_1_liabilities reads them with
# parameters(period.last_year)).
NIC_PREVIOUS_YEAR_SECONDARY_THRESHOLD_WEEKLY = 175
NIC_PREVIOUS_YEAR_SECONDARY_RATE = 0.138
EA_AMOUNT = 5_000  # employment_allowance.amount
EA_PRIOR_YEAR_LIMIT = 100_000  # employment_allowance.prior_year_liabilities_limit
EA_EXCLUDES_SINGLE_DIRECTOR = (
    True  # employment_allowance.excludes_single_director_companies
)
# gov.hmrc.apprenticeship_levy
LEVY_RATE = 0.005  # rate
LEVY_ALLOWANCE = 15_000  # allowance
# gov.hmrc.business_rates
RATES_SMALL_MULTIPLIER = 0.499  # multipliers.small_business
RATES_STANDARD_MULTIPLIER = 0.546  # multipliers.standard
RATES_HIGH_VALUE_MULTIPLIER = 0.546  # multipliers.high_value
RATES_SMALL_RHL_MULTIPLIER = 0.499  # multipliers.small_business_rhl
RATES_STANDARD_RHL_MULTIPLIER = 0.546  # multipliers.standard_rhl
RATES_SMALL_THRESHOLD = 51_000  # multipliers.small_business_threshold
RATES_HIGH_VALUE_THRESHOLD = 500_000  # multipliers.high_value_threshold
RATES_SMALL_APPLIES_TO_EMPTY_AND_CHARITIES = (
    True  # multipliers.small_business_applies_to_empty_and_charities
)
SBRR_FULL_THRESHOLD = 12_000  # reliefs.small_business.full_relief_threshold
SBRR_TAPER_END = 15_000  # reliefs.small_business.taper_end_threshold
SBRR_RHL_FULL_THRESHOLD = 12_000  # reliefs.small_business.rhl_full_relief_threshold
SBRR_RHL_TAPER_END = 15_000  # reliefs.small_business.rhl_taper_end_threshold
CHARITY_RELIEF_RATE = 0.8  # reliefs.charity.rate
RHL_RATE = 0.75  # reliefs.retail_hospitality_leisure.rate
RHL_CAP = 110_000  # reliefs.retail_hospitality_leisure.cap
# gov.hmrc.corporation_tax
CT_MAIN_RATE = 0.25  # main_rate
CT_SMALL_PROFITS_RATE = 0.19  # small_profits_rate
CT_SMALL_PROFITS_RATE_APPLIES = True  # small_profits_rate_applies
CT_LOWER_LIMIT = 50_000  # marginal_relief.lower_limit
CT_UPPER_LIMIT = 250_000  # marginal_relief.upper_limit
CT_MARGINAL_RELIEF_FRACTION = 0.015  # marginal_relief.fraction
RDEC_RATE = 0.2  # rd_relief.expenditure_credit.rate
RD_MERGED_SCHEME = True  # rd_relief.merged_scheme_in_effect
# gov.hmrc.bank_surcharge
BANK_SURCHARGE_RATE = 0.03  # rate
BANK_SURCHARGE_ALLOWANCE = 100_000_000  # allowance

#: The fixture's parameter names (``parity_parameters.json``) and the value and
#: Python type the doubles assume for each.
UK_FIRM_TAX_DOUBLES_PARAMETERS: Mapping[str, object] = MappingProxyType(
    {
        "vat.registration.threshold": VAT_REGISTRATION_THRESHOLD,
        "vat.standard_rate": VAT_STANDARD_RATE,
        "vat.reduced_rate": VAT_REDUCED_RATE,
        "vat.partial_exemption.rounding_threshold": VAT_ROUNDING_THRESHOLD,
        "vat.partial_exemption.de_minimis.monthly_limit": VAT_DE_MINIMIS_MONTHLY_LIMIT,
        "vat.partial_exemption.de_minimis.input_tax_share": (
            VAT_DE_MINIMIS_INPUT_TAX_SHARE
        ),
        "vat.partial_exemption.de_minimis.simplified.in_effect": (
            VAT_DE_MINIMIS_SIMPLIFIED_IN_EFFECT
        ),
        "vat.partial_exemption.de_minimis.simplified.monthly_limit": (
            VAT_DE_MINIMIS_SIMPLIFIED_MONTHLY_LIMIT
        ),
        "vat.partial_exemption.de_minimis.simplified.exempt_supplies_share": (
            VAT_DE_MINIMIS_SIMPLIFIED_EXEMPT_SUPPLIES_SHARE
        ),
        "national_insurance.class_1.employer_scale.components[1].threshold": (
            NIC_SECONDARY_THRESHOLD_WEEKLY
        ),
        "national_insurance.class_1.employer_scale.components[1].rate": NIC_SECONDARY_RATE,
        "previous_year.national_insurance.class_1.employer_scale.components[1].threshold": (
            NIC_PREVIOUS_YEAR_SECONDARY_THRESHOLD_WEEKLY
        ),
        "previous_year.national_insurance.class_1.employer_scale.components[1].rate": (
            NIC_PREVIOUS_YEAR_SECONDARY_RATE
        ),
        "national_insurance.employment_allowance.amount": EA_AMOUNT,
        "national_insurance.employment_allowance.prior_year_liabilities_limit": (
            EA_PRIOR_YEAR_LIMIT
        ),
        "national_insurance.employment_allowance.excludes_single_director_companies": (
            EA_EXCLUDES_SINGLE_DIRECTOR
        ),
        "apprenticeship_levy.rate": LEVY_RATE,
        "apprenticeship_levy.allowance": LEVY_ALLOWANCE,
        "business_rates.multipliers.small_business": RATES_SMALL_MULTIPLIER,
        "business_rates.multipliers.standard": RATES_STANDARD_MULTIPLIER,
        "business_rates.multipliers.high_value": RATES_HIGH_VALUE_MULTIPLIER,
        "business_rates.multipliers.small_business_rhl": RATES_SMALL_RHL_MULTIPLIER,
        "business_rates.multipliers.standard_rhl": RATES_STANDARD_RHL_MULTIPLIER,
        "business_rates.multipliers.small_business_threshold": RATES_SMALL_THRESHOLD,
        "business_rates.multipliers.high_value_threshold": RATES_HIGH_VALUE_THRESHOLD,
        "business_rates.multipliers.small_business_applies_to_empty_and_charities": (
            RATES_SMALL_APPLIES_TO_EMPTY_AND_CHARITIES
        ),
        "business_rates.reliefs.small_business.full_relief_threshold": SBRR_FULL_THRESHOLD,
        "business_rates.reliefs.small_business.taper_end_threshold": SBRR_TAPER_END,
        "business_rates.reliefs.small_business.rhl_full_relief_threshold": (
            SBRR_RHL_FULL_THRESHOLD
        ),
        "business_rates.reliefs.small_business.rhl_taper_end_threshold": SBRR_RHL_TAPER_END,
        "business_rates.reliefs.charity.rate": CHARITY_RELIEF_RATE,
        "business_rates.reliefs.retail_hospitality_leisure.rate": RHL_RATE,
        "business_rates.reliefs.retail_hospitality_leisure.cap": RHL_CAP,
        "corporation_tax.main_rate": CT_MAIN_RATE,
        "corporation_tax.small_profits_rate": CT_SMALL_PROFITS_RATE,
        "corporation_tax.small_profits_rate_applies": CT_SMALL_PROFITS_RATE_APPLIES,
        "corporation_tax.marginal_relief.lower_limit": CT_LOWER_LIMIT,
        "corporation_tax.marginal_relief.upper_limit": CT_UPPER_LIMIT,
        "corporation_tax.marginal_relief.fraction": CT_MARGINAL_RELIEF_FRACTION,
        "corporation_tax.rd_relief.expenditure_credit.rate": RDEC_RATE,
        "corporation_tax.rd_relief.merged_scheme_in_effect": RD_MERGED_SCHEME,
        "bank_surcharge.rate": BANK_SURCHARGE_RATE,
        "bank_surcharge.allowance": BANK_SURCHARGE_ALLOWANCE,
        "constants.WEEKS_IN_YEAR": WEEKS_IN_YEAR,
        "constants.MONTHS_IN_YEAR": MONTHS_IN_YEAR,
    }
)

#: Head counts are stored as int32 in policyengine-uk (and cast to int32 here).
UK_FIRM_TAX_DOUBLES_MAX_EMPLOYEES = 2**31 - 1

# Inputs the doubles read, with policyengine-uk's default and stored dtype.
_FLOAT_INPUTS = {
    "firm_paybill": 0.0,
    "firm_paybill_below_secondary_threshold": 0.0,
    "firm_rateable_value": 0.0,
    "firm_taxable_trading_profit": 0.0,
    "firm_qualifying_rd_expenditure": 0.0,
    "firm_standard_rated_supplies": 0.0,
    "firm_reduced_rated_supplies": 0.0,
    "firm_zero_rated_supplies": 0.0,
    "firm_exempt_supplies": 0.0,
    "firm_input_vat": 0.0,
}
_INT_INPUTS = {"firm_employees": 0, "firm_employees_below_secondary_threshold": 0}
_BOOL_INPUTS = {
    "firm_claims_employment_allowance": True,
    "firm_is_public_body": False,
    "firm_is_charity": False,
    "firm_is_single_director_company": False,
    "firm_in_england": True,
    "firm_is_rhl_property": False,
    "firm_is_sme": False,
    "firm_is_bank": False,
    "firm_vat_voluntarily_registered": False,
    # Step N0: modelled (regs 106 and 105A), on by default as in policyengine-uk.
    "firm_applies_partial_exemption_de_minimis": True,
}
_ENUM_INPUTS = {"firm_legal_form": "COMPANY", "firm_region": "LONDON"}

#: Inputs the doubles do not model, by tax, with policyengine-uk's default. A
#: table whose column differs from the default on any row is refused. The
#: inputs added to policyengine-uk after 32c8e0a37 (step N0) are listed with
#: the outputs they reach at 14babd3d8.
UK_FIRM_TAX_DOUBLES_NOT_MODELLED: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "vat": (
            "firm_uses_flat_rate_scheme",
            "firm_is_limited_cost_trader",
            "firm_input_vat_attributable_to_taxable_supplies",
            "firm_input_vat_attributable_to_exempt_supplies",
            # Flat rate scheme (step N0): firm_vat and its liability if
            # registered.
            "firm_excluded_from_flat_rate_scheme",
            "firm_flat_rate_capital_goods_input_vat",
            "firm_flat_rate_category",
            "firm_flat_rate_first_year_share",
            "firm_flat_rate_relevant_goods_expenditure",
            "firm_flat_rate_relevant_goods_supplied",
            "firm_flat_rate_scheme_continuing_member",
        ),
        "nic_and_levy": (
            "firm_zero_rated_class_1_earnings",
            "firm_low_paid_hours",
            "firm_low_paid_paybill",
            "firm_class_1a_benefits",
            "firm_off_payroll_deemed_payments",
            "firm_off_payroll_deemed_workers",
            "firm_apprenticeship_levy_allowance_share",
            # Special tax sites (step N0): employer NI before the allowance,
            # the prior-year liabilities and so the Employment Allowance.
            # firm_special_tax_site also reaches business rates and
            # corporation tax.
            "firm_special_tax_site",
            "firm_special_tax_site_employees",
            "firm_special_tax_site_paybill",
        ),
        "rates": (
            "firm_property_occupied",
            "firm_months_empty",
            "firm_n_properties",
            "firm_is_pub_or_live_music_venue",
            "firm_is_live_music_venue",
            "firm_is_industrial_property",
            "firm_is_wales_retail_property",
            "firm_is_wales_higher_multiplier_excluded",
            "firm_northern_ireland_district",
            # Step N0. Several properties: the multiplier, gross rates and
            # every relief.
            "firm_largest_property_rateable_value",
            "firm_second_largest_property_rateable_value",
            "firm_n_local_authorities",
            "firm_rates_on_scottish_island",
            "firm_rates_relief_property_class",
            # Transitional relief: the reliefs and net rates.
            "firm_rateable_value_march_2023",
            "firm_rateable_value_march_2026",
            # The retail, hospitality and leisure relief cap.
            "firm_retail_hospitality_leisure_cap_share",
            # Film studio and special tax site reliefs: the reliefs and net
            # rates.
            "firm_is_film_studio",
            "firm_special_tax_site_rates_relief_share",
        ),
        "ct_and_surcharge": (
            "firm_aia_share",
            "firm_capex_main_pool_new",
            "firm_capex_main_pool_new_for_leasing",
            "firm_capex_main_pool_used",
            "firm_capex_special_rate_new",
            "firm_capex_special_rate_used",
            "firm_capex_structures",
            "firm_disposal_proceeds_main_pool",
            "firm_disposal_proceeds_full_expensing",
            "firm_main_pool_brought_forward",
            "firm_special_rate_pool_brought_forward",
            "firm_sba_qualifying_cost_brought_forward",
            "firm_losses_brought_forward",
            "firm_trading_loss_surrendered",
            "firm_group_relief_claimed",
            "firm_group_relief_for_carried_forward_losses_claimed",
            "firm_non_banking_group_relief_claimed",
            "firm_non_trading_profits",
            "firm_exempt_distributions",
            "firm_relevant_ip_profits",
            "firm_n_associated_companies",
            "firm_small_profits_rate_excluded",
            "firm_total_relevant_expenditure",
            "firm_rdec_paye_nic_cap_supplied",
            "firm_bank_surcharge_allowance_share",
            "firm_deductions_allowance_share",
            # Step N0. Each reaches taxable profit and so corporation tax,
            # marginal relief, the R&D credit and its excess, and the bank
            # surcharge: capital allowances and special tax sites ...
            "firm_aia_transition_restricted_share",
            "firm_main_rate_first_year_allowance_share_from_1_january",
            "firm_sba_first_year_use_share",
            "firm_sba_special_tax_site_cost_brought_forward",
            "firm_sba_special_tax_site_share",
            "firm_special_tax_site_special_rate_share",
            # ... R&D intensity and the ring fence R&D rate ...
            "firm_connected_companies_rd_expenditure",
            "firm_connected_companies_total_relevant_expenditure",
            "firm_rd_in_ring_fence_trade",
            # ... creative industry reliefs ...
            "firm_creative_core_expenditure",
            "firm_creative_relief_type",
            "firm_creative_uk_core_expenditure",
            "firm_creative_uk_vfx_expenditure",
            # ... and ring fence profits.
            "firm_ring_fence_activated_allowance_brought_forward",
            "firm_ring_fence_financing_costs",
            "firm_ring_fence_investment_expenditure",
            "firm_ring_fence_profits",
            "firm_ring_fence_profits_supplied",
            "firm_ring_fence_relevant_income",
            "firm_ring_fence_unactivated_allowance_brought_forward",
        ),
    }
)
#: policyengine-uk's default where it is not 0 (enum members by name). From
#: the input snapshot ``tests/fixtures/uk/policyengine_uk_firm_inputs.json``.
_NOT_MODELLED_DEFAULTS: Mapping[str, object] = MappingProxyType(
    {
        "firm_uses_flat_rate_scheme": False,
        "firm_is_limited_cost_trader": False,
        "firm_excluded_from_flat_rate_scheme": False,
        "firm_flat_rate_category": "UNSET",
        "firm_flat_rate_relevant_goods_supplied": False,
        "firm_flat_rate_scheme_continuing_member": False,
        "firm_special_tax_site": "NONE",
        "firm_n_local_authorities": 1,
        "firm_rates_on_scottish_island": False,
        "firm_rates_relief_property_class": "NONE",
        "firm_retail_hospitality_leisure_cap_share": 1.0,
        "firm_is_film_studio": False,
        "firm_sba_first_year_use_share": 1.0,
        "firm_rd_in_ring_fence_trade": False,
        "firm_creative_relief_type": "NONE",
        "firm_ring_fence_profits_supplied": False,
        "firm_property_occupied": True,
        "firm_n_properties": 1,
        "firm_northern_ireland_district": "UNKNOWN",
        "firm_aia_share": 1.0,
        "firm_apprenticeship_levy_allowance_share": 1.0,
        "firm_bank_surcharge_allowance_share": 1.0,
        "firm_deductions_allowance_share": 1.0,
        "firm_is_pub_or_live_music_venue": False,
        "firm_is_live_music_venue": False,
        "firm_is_industrial_property": False,
        "firm_is_wales_retail_property": False,
        "firm_is_wales_higher_multiplier_excluded": False,
        "firm_small_profits_rate_excluded": False,
        "firm_rdec_paye_nic_cap_supplied": False,
    }
)

#: Every variable the doubles return, in policyengine-uk's names.
UK_FIRM_TAX_DOUBLES_OUTPUTS: tuple[str, ...] = (
    "firm_vat_taxable_turnover",
    "firm_vat_registered",
    "firm_output_vat",
    "firm_partial_exemption_recovery_share",
    "firm_recoverable_input_vat",
    "firm_vat_liability_if_registered",
    "firm_vat",
    "firm_class_1_earnings_above_secondary_threshold",
    "firm_employer_ni_before_allowance",
    "employment_allowance_eligible",
    "employment_allowance",
    "firm_employer_ni",
    "apprenticeship_levy",
    "firm_rates_in_england",
    "firm_business_rates_multiplier",
    "firm_gross_business_rates",
    "firm_small_business_rate_relief",
    "firm_charitable_rate_relief",
    "firm_retail_hospitality_leisure_rate_relief",
    "firm_business_rates_reliefs",
    "firm_business_rates",
    "firm_liable_to_corporation_tax",
    "firm_rd_expenditure_credit",
    "firm_taxable_profit",
    "firm_marginal_relief",
    "corporation_tax_before_credits",
    "corporation_tax",
    "firm_rdec_excess_payable",
    "bank_surcharge",
    "firm_paybill_after_minimum_wage",
    "firm_prior_year_secondary_class_1_liabilities",
    "firm_claims_rd_sme_relief",
    "firm_augmented_profits",
)


def _column(table: pd.DataFrame, name: str, default: object) -> np.ndarray:
    if name in table.columns:
        return table[name].to_numpy()
    return np.full(len(table), default)


def check_uk_firm_tax_doubles_inputs(table: pd.DataFrame) -> None:
    """Refuse a table that sets an input the doubles do not model."""
    computed = sorted(set(UK_FIRM_TAX_DOUBLES_OUTPUTS) & set(table.columns))
    if computed:
        raise ValueError(
            f"UK firm tax doubles: the table sets computed variables {computed}"
        )
    for group, columns in UK_FIRM_TAX_DOUBLES_NOT_MODELLED.items():
        for name in columns:
            if name not in table.columns:
                continue
            default = _NOT_MODELLED_DEFAULTS.get(name, 0)
            values = table[name].to_numpy()
            if isinstance(default, str):
                differs = values.astype(str) != default
            else:
                differs = values != default
            if np.any(differs):
                raise ValueError(
                    f"UK firm tax doubles do not model {name} ({group}); "
                    f"{int(np.sum(differs))} rows differ from policyengine-uk's "
                    f"default {default!r}"
                )
    region = _column(table, "firm_region", "LONDON").astype(str)
    rv = _column(table, "firm_rateable_value", 0.0).astype(F)
    outside = np.isin(region, ("WALES", "SCOTLAND", "NORTHERN_IRELAND")) & (rv > 0)
    if np.any(outside):
        raise ValueError(
            "UK firm tax doubles do not model business rates outside England: "
            f"{int(outside.sum())} rows have firm_rateable_value above 0 in "
            "Wales, Scotland or Northern Ireland"
        )
    for name in ("firm_employees", "firm_employees_below_secondary_threshold"):
        heads = _column(table, name, 0).astype(np.int64)
        if np.any(heads > UK_FIRM_TAX_DOUBLES_MAX_EMPLOYEES):
            raise ValueError(
                f"UK firm tax doubles refuse {name} above "
                f"{UK_FIRM_TAX_DOUBLES_MAX_EMPLOYEES:,}: policyengine-uk stores "
                "head counts as int32"
            )


def uk_firm_tax_doubles(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """The doubles' per-firm values, in policyengine-uk's names and stored dtypes."""
    check_uk_firm_tax_doubles_inputs(table)
    x = {n: _column(table, n, d).astype(F) for n, d in _FLOAT_INPUTS.items()}
    x.update({n: _column(table, n, d).astype(I) for n, d in _INT_INPUTS.items()})
    x.update({n: _column(table, n, d).astype(bool) for n, d in _BOOL_INPUTS.items()})
    x.update({n: _column(table, n, d).astype(str) for n, d in _ENUM_INPUTS.items()})
    out: dict[str, np.ndarray] = {}
    out.update(_vat(x))
    out.update(_labour(x))
    out.update(_rates(x))
    out.update(_corporation_tax(x))
    return {name: out[name] for name in UK_FIRM_TAX_DOUBLES_OUTPUTS}


# --- VAT --------------------------------------------------------------------------


def _vat(x: dict) -> dict[str, np.ndarray]:
    standard = x["firm_standard_rated_supplies"]
    reduced = x["firm_reduced_rated_supplies"]
    zero = x["firm_zero_rated_supplies"]
    exempt = x["firm_exempt_supplies"]
    input_vat = x["firm_input_vat"]
    zeros = np.zeros_like(standard, dtype=F)

    # firm_vat_taxable_turnover: adds, 0 + standard + reduced + zero (float32).
    taxable = np.add(np.add(standard, reduced, dtype=F), zero, dtype=F)
    registered = (taxable > F(VAT_REGISTRATION_THRESHOLD)) | x[
        "firm_vat_voluntarily_registered"
    ]
    output = np.add(
        np.multiply(standard, F(VAT_STANDARD_RATE), dtype=F),
        np.multiply(reduced, F(VAT_REDUCED_RATE), dtype=F),
        dtype=F,
    )

    # firm_partial_exemption_recovery_share: float64 in pe-uk.
    taxable_d = taxable.astype(D)
    total = taxable_d + exempt.astype(D)
    share = np.ones_like(total, dtype=D)
    has = total > 0
    share[has] = taxable_d[has] / total[has]
    # Direct attribution inputs are refused, so both are 0 (float32 path).
    taxable_direct = np.minimum(np.maximum(zeros, F(0)), np.maximum(input_vat, F(0)))
    exempt_direct = np.minimum(
        np.maximum(zeros, F(0)),
        np.maximum(np.subtract(input_vat, taxable_direct, dtype=F), F(0)),
    )
    residual = np.subtract(
        np.subtract(input_vat, taxable_direct, dtype=F), exempt_direct, dtype=F
    )
    monthly = np.divide(residual, F(MONTHS_IN_YEAR), dtype=F)
    scale = np.where(monthly > F(VAT_ROUNDING_THRESHOLD), D(1e4), D(1e2))
    rounded = np.ceil(share * scale - D(1e-6)) / scale
    recovery_share = (np.clip(rounded, D(0), D(1)) + D(0.0)).astype(F)

    # firm_recoverable_input_vat: the standard method (float32) ...
    standard_method = np.add(
        taxable_direct, np.multiply(residual, recovery_share, dtype=F), dtype=F
    )
    # ... unless a de minimis test is met over the year (14babd3d8). Where the
    # stored share is that of a six-decimal one, that one is used; the tests
    # compare to the penny in double precision. float64 in pe-uk.
    six = np.round(recovery_share.astype(D), 6)
    exact = np.where(six.astype(F) == recovery_share, six, recovery_share.astype(D))
    exempt_input = np.round(
        np.add(
            exempt_direct.astype(D),
            np.multiply(residual.astype(D), np.subtract(D(1), exact), dtype=D),
            dtype=D,
        ),
        2,
    )
    input_tax_limit = np.round(
        np.multiply(D(VAT_DE_MINIMIS_INPUT_TAX_SHARE), input_vat.astype(D), dtype=D), 2
    )
    original_test = (
        exempt_input <= D(VAT_DE_MINIMIS_MONTHLY_LIMIT * MONTHS_IN_YEAR)
    ) & (exempt_input <= input_tax_limit)
    if VAT_DE_MINIMIS_SIMPLIFIED_IN_EFFECT:
        # Reg 105A. On the inputs the doubles accept (no supplied recovery
        # share or direct attribution) it is implied by reg 106, since the
        # share comes from the supplies and is rounded up; it is kept so the
        # doubles follow policyengine-uk when those inputs are accepted.
        # firm_vat_taxable_turnover + exempt supplies: float32.
        all_supplies = np.add(taxable, exempt, dtype=F)
        not_taxable = np.round(
            np.subtract(input_vat.astype(D), taxable_direct.astype(D), dtype=D), 2
        )
        simplified_test = (
            not_taxable <= D(VAT_DE_MINIMIS_SIMPLIFIED_MONTHLY_LIMIT * MONTHS_IN_YEAR)
        ) & (
            exempt
            <= np.multiply(
                F(VAT_DE_MINIMIS_SIMPLIFIED_EXEMPT_SUPPLIES_SHARE),
                all_supplies,
                dtype=F,
            )
        )
    else:
        simplified_test = np.zeros(input_vat.shape, dtype=bool)
    de_minimis = (
        x["firm_applies_partial_exemption_de_minimis"]
        & (input_vat > F(0))
        & (original_test | simplified_test)
    )
    recoverable = np.where(de_minimis, input_vat, standard_method).astype(F)
    # firm_vat_normal_liability: adds output, subtracts recoverable.
    normal = np.subtract(output, recoverable, dtype=F)
    liability = normal  # the flat rate scheme is refused
    vat = np.where(registered, liability, F(0)).astype(F)
    return {
        "firm_vat_taxable_turnover": taxable,
        "firm_vat_registered": registered,
        "firm_output_vat": output,
        "firm_partial_exemption_recovery_share": recovery_share,
        "firm_recoverable_input_vat": recoverable,
        "firm_vat_liability_if_registered": liability,
        "firm_vat": vat,
    }


# --- employer NIC, Employment Allowance, apprenticeship levy ---------------------------


def _earnings_above_secondary_threshold(
    x: dict, paybill: np.ndarray, threshold: int
) -> np.ndarray:
    """policyengine-uk's ``earnings_above_secondary_threshold`` before it is
    stored: float64 throughout (head counts cast first)."""
    heads = x["firm_employees"].astype(D)  # float64 in pe-uk
    below_n = np.minimum(
        np.maximum(x["firm_employees_below_secondary_threshold"].astype(D), D(0)),
        heads,
    )  # float64 in pe-uk
    below_cap = np.multiply(below_n, D(threshold), dtype=D)  # float64 in pe-uk
    # float64 in pe-uk: the float32 paybills meet float64 head terms.
    paybill_below = np.minimum(
        np.maximum(x["firm_paybill_below_secondary_threshold"], F(0)).astype(D),
        np.minimum(paybill.astype(D), below_cap),
    )
    head_term = np.multiply(
        np.subtract(heads, below_n, dtype=D), D(threshold), dtype=D
    )  # float64 in pe-uk
    return np.maximum(
        np.subtract(
            np.subtract(paybill.astype(D), paybill_below, dtype=D),
            head_term,
            dtype=D,
        ),
        D(0),
    )


def _labour(x: dict) -> dict[str, np.ndarray]:
    paybill = x["firm_paybill"]
    zeros = np.zeros_like(paybill, dtype=F)
    # firm_minimum_wage_cost is 0 with the low-paid inputs at their defaults,
    # so firm_paybill_after_minimum_wage (adds) is paybill + 0 in float32.
    paybill_after = np.add(paybill, zeros, dtype=F)

    # firm_class_1_earnings_above_secondary_threshold (from 32c8e0a37): head
    # counts are cast to float64 before anything multiplies them by the
    # threshold.
    threshold = NIC_SECONDARY_THRESHOLD_WEEKLY * WEEKS_IN_YEAR  # Python int 9,100
    above = _earnings_above_secondary_threshold(x, paybill_after, threshold).astype(
        F
    )  # float64 in pe-uk, then stored

    # firm_employer_ni_before_allowance: rate * max_(above - zero_rated, 0).
    before = np.multiply(
        F(NIC_SECONDARY_RATE),
        np.maximum(np.subtract(above, zeros, dtype=F), F(0)),
        dtype=F,
    )
    # firm_prior_year_secondary_class_1_liabilities (14babd3d8, C10): no
    # earlier year is supplied, so it is this year's payroll (paybill plus the
    # minimum wage cost, 0 with the low-paid inputs at their defaults) at the
    # previous year's threshold and rate. The earnings are not stored on the
    # way, so the whole estimate is float64 in pe-uk until it is stored.
    # Zero-rated and special tax site earnings are 0 (refused otherwise).
    previous_threshold = NIC_PREVIOUS_YEAR_SECONDARY_THRESHOLD_WEEKLY * WEEKS_IN_YEAR
    estimated = _earnings_above_secondary_threshold(
        x, paybill_after, previous_threshold
    )
    prior_year = np.multiply(
        D(NIC_PREVIOUS_YEAR_SECONDARY_RATE),
        np.maximum(np.subtract(estimated, D(0), dtype=D), D(0)),
        dtype=D,
    ).astype(F)

    excluded_public = x["firm_is_public_body"] & ~x["firm_is_charity"]
    excluded_single = x["firm_is_single_director_company"] & EA_EXCLUDES_SINGLE_DIRECTOR
    excluded_prior = prior_year >= F(EA_PRIOR_YEAR_LIMIT)
    eligible = (
        x["firm_claims_employment_allowance"]
        & ~excluded_public
        & ~excluded_single
        & ~excluded_prior
    )
    # employment_allowance: min_(amount, liabilities), defined_for eligible.
    ea = np.where(eligible, np.minimum(F(EA_AMOUNT), before), F(0)).astype(F)
    # firm_employer_ni: adds before, subtracts EA (0 + before - EA).
    employer_ni = np.subtract(before, ea, dtype=F)

    # apprenticeship_levy: off-payroll earnings and the allowance share are at
    # their defaults (0 and 1).
    levy_paybill = np.add(paybill_after, zeros, dtype=F)
    allowance = np.multiply(F(LEVY_ALLOWANCE), np.ones_like(paybill, dtype=F), dtype=F)
    levy = np.maximum(
        np.subtract(
            np.multiply(F(LEVY_RATE), levy_paybill, dtype=F), allowance, dtype=F
        ),
        F(0),
    )
    return {
        "firm_paybill_after_minimum_wage": paybill_after,
        "firm_class_1_earnings_above_secondary_threshold": above,
        "firm_employer_ni_before_allowance": before,
        "firm_prior_year_secondary_class_1_liabilities": prior_year,
        "employment_allowance_eligible": eligible,
        "employment_allowance": ea,
        "firm_employer_ni": employer_ni,
        "apprenticeship_levy": levy,
    }


# --- business rates (England) ---------------------------------------------------------


def _rates(x: dict) -> dict[str, np.ndarray]:
    rv = x["firm_rateable_value"]
    region = x["firm_region"]
    charity = x["firm_is_charity"]
    rhl = x[
        "firm_is_rhl_property"
    ]  # firm_property_occupied is True (refused otherwise)
    in_england = (
        x["firm_in_england"]
        & (region != "WALES")
        & (region != "SCOTLAND")
        & (region != "NORTHERN_IRELAND")
    )
    # firm_rates_in_northern_ireland is False: no district is set (refused).

    # firm_business_rates_multiplier: float64 in pe-uk (where/select of
    # Python floats), then stored as float32. Wales, Scotland and Northern
    # Ireland rows carry no rateable value (refused), so only England's
    # branch reaches a stored value that matters; theirs are copied as the
    # England default here and are multiplied by a rateable value of 0.
    small = np.where(rhl, D(RATES_SMALL_RHL_MULTIPLIER), D(RATES_SMALL_MULTIPLIER))
    standard = np.where(
        rhl, D(RATES_STANDARD_RHL_MULTIPLIER), D(RATES_STANDARD_MULTIPLIER)
    )
    small_allowed = RATES_SMALL_APPLIES_TO_EMPTY_AND_CHARITIES | ~charity
    is_small = (rv < F(RATES_SMALL_THRESHOLD)) & small_allowed
    is_high = rv >= F(RATES_HIGH_VALUE_THRESHOLD)
    england_multiplier = np.select(
        [is_high, is_small],
        [np.full(rv.shape, D(RATES_HIGH_VALUE_MULTIPLIER)), small],
        default=standard,
    )
    multiplier = england_multiplier.astype(F)

    modelled = in_england | (region == "WALES") | (region == "SCOTLAND")
    gross = np.where(modelled, np.multiply(rv, multiplier, dtype=F), F(0)).astype(F)

    # firm_small_business_rate_relief: float64 in pe-uk (int64 thresholds,
    # E and the taper relief), defined_for occupied.
    full_threshold = np.where(rhl, SBRR_RHL_FULL_THRESHOLD, SBRR_FULL_THRESHOLD).astype(
        np.int64
    )
    taper_end = np.where(rhl, SBRR_RHL_TAPER_END, SBRR_TAPER_END).astype(np.int64)
    rv_d = rv.astype(D)
    in_taper = (rv_d > full_threshold.astype(D)) & (rv_d <= taper_end.astype(D))
    excess = np.where(in_taper, rv_d - full_threshold.astype(D), D(1))
    e = np.round((taper_end - full_threshold).astype(D) / excess, 3)
    taper_relief = gross.astype(D) * (D(1) - D(1) / e)
    relief = np.select(
        [rv_d <= full_threshold.astype(D), in_taper],
        [gross.astype(D), taper_relief],
        default=D(0),
    )
    eligible = ~charity  # firm_n_properties == 1 (refused otherwise)
    sbrr = np.where(eligible & in_england, relief, D(0)).astype(F)

    # firm_charitable_rate_relief: float32, defined_for occupied.
    charitable = np.where(
        charity & modelled, np.multiply(gross, F(CHARITY_RELIEF_RATE), dtype=F), F(0)
    ).astype(F)
    # firm_retail_hospitality_leisure_rate_relief: float32, defined_for occupied.
    mandatory = np.add(charitable, sbrr, dtype=F)
    remaining = np.maximum(np.subtract(gross, mandatory, dtype=F), F(0))
    rhl_relief = np.where(
        rhl & in_england,
        np.minimum(np.multiply(remaining, F(RHL_RATE), dtype=F), F(RHL_CAP)),
        F(0),
    ).astype(F)
    # firm_business_rates_reliefs, England: add(empty (0), charitable, SBRR,
    # RHL, pubs (0)) in float32, left to right.
    zeros = np.zeros_like(rv, dtype=F)
    reliefs = np.add(
        np.add(
            np.add(np.add(zeros, charitable, dtype=F), sbrr, dtype=F),
            rhl_relief,
            dtype=F,
        ),
        zeros,
        dtype=F,
    )
    net = np.maximum(np.subtract(gross, reliefs, dtype=F), F(0))
    return {
        "firm_rates_in_england": in_england,
        "firm_business_rates_multiplier": multiplier,
        "firm_gross_business_rates": gross,
        "firm_small_business_rate_relief": sbrr,
        "firm_charitable_rate_relief": charitable,
        "firm_retail_hospitality_leisure_rate_relief": rhl_relief,
        "firm_business_rates_reliefs": reliefs,
        "firm_business_rates": net,
    }


# --- corporation tax and the bank surcharge ------------------------------------------


def _corporation_tax(x: dict) -> dict[str, np.ndarray]:
    profit = x["firm_taxable_trading_profit"]
    rd = x["firm_qualifying_rd_expenditure"]
    company = x["firm_legal_form"] == "COMPANY"  # firm_liable_to_corporation_tax
    zeros = np.zeros_like(profit, dtype=F)

    # firm_claims_rd_sme_relief: with firm_total_relevant_expenditure at 0
    # (refused otherwise) firm_rd_intensity is 0, so no company is R&D
    # intensive and none claims SME relief after April 2024.
    claims_sme = np.zeros_like(company)
    # firm_rd_expenditure_credit: where(company & ~claims, rate * R&D, 0).
    # From 14babd3d8 the rate is where(firm_rd_in_ring_fence_trade, ring fence
    # rate, rate), a float64 array (the ring fence trade is refused), so the
    # product is float64 in pe-uk until it is stored.
    rate_array = np.full(rd.shape, D(RDEC_RATE))
    credit = np.where(
        company & ~claims_sme, np.multiply(rate_array, rd.astype(D), dtype=D), D(0)
    ).astype(F)

    # firm_profits_before_patent_box: add(profit, credit, non-trading (0))
    # minus add(capital allowances (0), additional deduction (0)); then less
    # patent box (0); group relief, losses used and carried-forward group
    # relief are 0. All float32, defined_for company.
    additions = np.add(np.add(profit, credit, dtype=F), zeros, dtype=F)
    deductions = np.add(zeros, zeros, dtype=F)
    before_patent_box = np.where(
        company, np.subtract(additions, deductions, dtype=F), F(0)
    ).astype(F)
    before_losses = np.where(
        company, np.subtract(before_patent_box, zeros, dtype=F), F(0)
    ).astype(F)
    reliefs = np.add(np.add(zeros, zeros, dtype=F), zeros, dtype=F)
    taxable = np.where(
        company,
        np.maximum(np.subtract(before_losses, reliefs, dtype=F), F(0)),
        F(0),
    ).astype(F)
    # firm_augmented_profits: adds taxable + exempt distributions (0).
    augmented = np.where(company, np.add(taxable, zeros, dtype=F), F(0)).astype(F)

    # Limits: Python int / (1 + int32 associates) is float64 in pe-uk.
    associates = np.zeros(profit.shape, dtype=I)
    lower = np.where(
        company, D(CT_LOWER_LIMIT) / (I(1) + associates).astype(D), D(0)
    ).astype(F)
    upper = np.where(
        company, D(CT_UPPER_LIMIT) / (I(1) + associates).astype(D), D(0)
    ).astype(F)

    # firm_marginal_relief: float32.
    in_band = (augmented > lower) & (augmented <= upper)
    ratio = np.zeros_like(taxable, dtype=F)
    np.divide(taxable, augmented, out=ratio, where=augmented > F(0), dtype=F)
    relief = np.multiply(
        np.multiply(
            F(CT_MARGINAL_RELIEF_FRACTION),
            np.subtract(upper, augmented, dtype=F),
            dtype=F,
        ),
        ratio,
        dtype=F,
    )
    marginal = np.where(company & in_band, relief, F(0)).astype(F)

    # corporation_tax_before_credits: float32.
    main_rate_tax = np.multiply(taxable, F(CT_MAIN_RATE), dtype=F)
    before_credits = np.where(
        company,
        np.where(
            augmented <= lower,
            np.multiply(taxable, F(CT_SMALL_PROFITS_RATE), dtype=F),
            np.subtract(main_rate_tax, marginal, dtype=F),
        ),
        F(0),
    ).astype(F)
    ct = np.where(
        company,
        np.maximum(np.subtract(before_credits, credit, dtype=F), F(0)),
        F(0),
    ).astype(F)

    # firm_rdec_excess_payable: float32 up to step 1; rate and
    # credit * (1 - rate) are float64 in pe-uk; the PAYE/NIC cap is refused.
    after_step_1 = np.maximum(np.subtract(credit, before_credits, dtype=F), F(0))
    # 14babd3d8: profits outside the ring fence (all of them, the ring fence
    # inputs being refused) less the credit; augmented profits ex credit are
    # added up from it, ring fence profits (0) and exempt distributions (0),
    # not taken off the total.
    taxable_ex_credit = np.maximum(np.subtract(taxable, credit, dtype=F), F(0))
    augmented_ex_credit = np.add(
        np.add(taxable_ex_credit, zeros, dtype=F), zeros, dtype=F
    )
    main_rate_profits = (taxable_ex_credit > F(0)) & (augmented_ex_credit > lower)
    rate = np.where(main_rate_profits, D(CT_MAIN_RATE), D(CT_SMALL_PROFITS_RATE))
    after_step_2 = np.minimum(after_step_1.astype(D), credit.astype(D) * (D(1) - rate))
    excess = np.where(company, after_step_2, D(0)).astype(F)

    # bank_surcharge: float32, defined_for company. Non-banking group relief
    # and the allowance share are at their defaults (0 and 1).
    non_banking = np.minimum(np.maximum(zeros, F(0)), np.add(zeros, zeros, dtype=F))
    surcharge_profits = np.maximum(
        np.subtract(np.add(taxable, non_banking, dtype=F), credit, dtype=F), F(0)
    )
    allowance = np.multiply(
        F(BANK_SURCHARGE_ALLOWANCE), np.ones_like(profit, dtype=F), dtype=F
    )
    surcharge = np.multiply(
        F(BANK_SURCHARGE_RATE),
        np.maximum(np.subtract(surcharge_profits, allowance, dtype=F), F(0)),
        dtype=F,
    )
    bank = np.where(company & x["firm_is_bank"], surcharge, F(0)).astype(F)
    return {
        "firm_liable_to_corporation_tax": company,
        "firm_claims_rd_sme_relief": claims_sme,
        "firm_rd_expenditure_credit": credit,
        "firm_taxable_profit": taxable,
        "firm_augmented_profits": augmented,
        "firm_marginal_relief": marginal,
        "corporation_tax_before_credits": before_credits,
        "corporation_tax": ct,
        "firm_rdec_excess_payable": excess,
        "bank_surcharge": bank,
    }
