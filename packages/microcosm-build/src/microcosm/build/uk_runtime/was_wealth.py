"""UK WAS wealth imputation stage."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import FitWeightRecord
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import (
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime.area_home_values import (
    UKAreaHomeValues,
    UKAreaHomeValuesLocaliser,
    area_home_values_declared,
    clone_zero_rows,
    load_committed_area_home_values_resources,
    support_clip_exemptions,
)
from microcosm.build.uk_runtime.donor_aging import (
    RecipientDeflation,
    age_uk_donor,
    declared_plan_name,
    plan_column_factors,
    resolve_recipient_deflation,
    resolve_uk_donor_aging_plan,
    uk_donor_aging_declaration,
)
from microcosm.build.uk_runtime.frs_brma import _benunit_household_map
from microcosm.build.uk_runtime.frs_spine import read_pinned_tab
from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count
from microcosm.build.uk_runtime.household_income import (
    UK_HBAI_NET_INCOME_PREDICTOR,
    UK_HBAI_NET_INCOME_VARIABLE,
    income_tenths,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_mass_conservation_receipt,
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.property_localisation import (
    RANK_BASIS_COLUMN,
    SLICE_POINT_COLUMN,
)
from microcosm.build.uk_runtime.qrf_gates import (
    UK_DEFAULT_GATE_CALIBRATION,
    UK_GATE_OUTCOMES_EVIDENCE,
    declared_gate_calibration,
    gate_outcomes,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    distinct_count,
    extreme_count,
    record_source_households,
    support_band,
)
from microcosm.build.uk_runtime.support_clip import (
    UKSupportClipReceipt,
    UKSupportClipResult,
    support_clip_to_donor_with_receipt,
)
from microcosm.build.uk_runtime.tenure_constants import (
    UK_OWNER_TENURE_CATEGORIES,
    UK_TENURE_CATEGORIES,
    UK_TENURE_OWNED_OUTRIGHT,
    UK_TENURE_OWNED_WITH_MORTGAGE,
    UK_TENURE_PRIVATE_RENT,
    UK_TENURE_SOCIAL_RENT,
    UK_TENURE_TYPE_TO_CATEGORY,
)
from microcosm.build.uk_runtime.uc_relationships import (
    household_family_role_counts,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.rules import assert_rules_engine_country

WAS_DONOR_FILENAME = "was_round_8_hhold_eul_may_2025_230525.tab"
WAS_DONOR_SHA256 = "18b3eb980c02c99f3d8a3254af859bee31682b2bdc11703877677292b3ce9374"
WAS_DONOR_SIZE_BYTES = 39_073_613

#: The tenure category column both sides carry (never a predictor itself: the
#: strata read it and the one-hot flags below enter the forests).
UK_WAS_TENURE_CATEGORY_COLUMN = "tenure_category"
#: One flag per tenure category but the first (owned outright is the base
#: level), built the same way on the donor (``Ten1R8``, ``DVPriRntR8``) and on
#: the recipient (the frame's ``tenure_type``), so housing-association and
#: council renters are matched to social-renter donors (microcosm#1063).
UK_WAS_TENURE_PREDICTORS = tuple(
    f"tenure_{category}" for category in UK_TENURE_CATEGORIES[1:]
)
UK_WAS_WEALTH_PREDICTORS = (
    # The household's net income: the donor's WAS income against the engine's
    # closest concept (``UK_WAS_ENGINE_PREDICTOR_NAMES``; microcosm#1164).
    UK_HBAI_NET_INCOME_PREDICTOR,
    "num_adults",
    "num_children",
    "private_pension_income",
    "employment_income",
    "self_employment_income",
    "capital_income",
    # Net rental income: WAS investment income excludes rent, so without it
    # the property draws have no income of their own (uk-data#495,
    # microcosm#1095).
    "rental_income",
    "num_bedrooms",
    "council_tax",
    *UK_WAS_TENURE_PREDICTORS,
    "region",
)
#: The household counts come from the FRS family roles instead
#: (``uc_relationships.household_family_role_counts``), matching the donor's
#: NumAdultR8 and NumChildR8.
UK_WAS_ENGINE_PREDICTORS = (
    UK_HBAI_NET_INCOME_VARIABLE,
    "private_pension_income",
    "employment_income",
    "self_employment_income",
    "capital_income",
)
#: The engine's parts of ``capital_income``, which the WAS plan's recipient
#: deflation names (``uk/donor_aging.json``, plan ``was_wealth``). WAS records
#: investment income as one amount, interest and dividends together, and the
#: engine ages those parts on different indices, so the donor keeps its
#: round-8 amount and the recipient's parts are each taken back to the round's
#: centre by their own index (María's ruling of 18 Dec 2026). The stage checks
#: that they sum to the engine's ``capital_income`` on every recipient.
UK_WAS_CAPITAL_INCOME_PARTS = (
    "savings_interest_income",
    "tax_free_savings_income",
    "dividend_income",
    "individual_savings_account_dividend_income",
    "other_investment_income",
)
#: The engine's HBAI equivalence scale, by which the capital income receipt
#: ranks its deciles, as the LCFS and TV licence receipts rank theirs.
UK_WAS_DECILE_EQUIVALISATION_VARIABLE = "household_equivalisation_bhc"
#: What this stage materializes and its ``materialize_rules_engine_predictors``
#: declares: the household predictors the LISA stage also reads, then the
#: capital-income parts and the receipt's equivalence scale.
UK_WAS_WEALTH_ENGINE_PREDICTORS = (
    *UK_WAS_ENGINE_PREDICTORS,
    *UK_WAS_CAPITAL_INCOME_PARTS,
    UK_WAS_DECILE_EQUIVALISATION_VARIABLE,
)
#: The household financial capital that the engine counts for Universal
#: Credit (``gov.dwp.universal_credit.means_test.capital.sources``: savings,
#: cash ISAs and share-like capital, which is ``corporate_wealth`` as this
#: stage writes it), and Pension Credit counts beside property. Property is
#: left out: the regional property uprating sets owners' levels after this
#: stage.
UK_WAS_COUNTABLE_CAPITAL_COLUMNS = ("savings", "cash_isa", "corporate_wealth")
#: Capital thresholds fixed in cash, so aging the donor's financial wealth
#: moves households across them (the review of microcosm#2179): Universal
#: Credit's tariff income threshold and capital limit (UC Regs 2013 regs 72
#: and 18) and Pension Credit's deemed income threshold (SPC Regs 2002 reg
#: 15(6)). The receipt reads each from the engine at the plan's destination.
UK_WAS_CAPITAL_THRESHOLDS: Mapping[str, str] = MappingProxyType(
    {
        "uc_tariff_income": (
            "gov.dwp.universal_credit.means_test.capital.tariff_income.threshold"
        ),
        "pension_credit_deemed_income": (
            "gov.dwp.pension_credit.income.capital.lower_threshold"
        ),
        "uc_capital_limit": "gov.dwp.universal_credit.means_test.capital.limit",
    }
)
#: Engine variables read under another predictor name. The donor's income is
#: WAS ``DVTotinc_bhcR8``, net regular household income before housing costs
#: less council tax, so the recipient's is the engine's closest concept, its
#: HBAI net income before the reset to zero, under the name the LCFS and ETB
#: services stages give it; NTS reads the same engine variable to build gross
#: income (``household_income``; microcosm#1164). The engine's
#: ``household_net_income`` it replaces also takes off stamp duty, the TV
#: licence and the business rates and corporate stamp duty that
#: ``shareholding`` spreads over the households the engine simulates, and adds
#: the imputed value of NHS, education and transport spending, none of which
#: the donor's income counts (microcosm#931). The two are still not the same:
#: the HBAI income also counts HBAI's in-kind items (free school meals, the
#: free TV licence's value and the like) and the Warm Home Discount, which
#: WAS's regular income is not documented to include, and how WAS treats
#: pension contributions, maintenance paid, student loan repayments and
#: negative incomes is not verified.
UK_WAS_ENGINE_PREDICTOR_NAMES: Mapping[str, str] = MappingProxyType(
    {UK_HBAI_NET_INCOME_VARIABLE: UK_HBAI_NET_INCOME_PREDICTOR}
)
UK_WAS_DEBT_OUTPUT_COLUMNS = ("mortgage_debt", "consumer_debt")
#: Columns drawn only inside a tenure stratum and zero by rule outside it
#: (microcosm#1063): the main residence exists only for owner-occupiers, and
#: the mortgage on it only on a mortgaged tenure. Each maps to the tenure
#: categories of its stratum; the manifest declares the same mapping as
#: ``stratified_targets`` and the run asserts it. ``mortgage_debt`` itself is
#: not stratified: it is the main-residence mortgage plus the mortgages on
#: other property, which any tenure may hold (review of #1089, item 3).
UK_WAS_STRATIFIED_TARGETS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "main_residence_value": UK_OWNER_TENURE_CATEGORIES,
        "main_residence_mortgage": (UK_TENURE_OWNED_WITH_MORTGAGE,),
    }
)
#: Components the chain draws but the stage does not emit: the remainder of a
#: published total over the components the engine reads, so every total is the
#: sum of its drawn parts rather than a draw of its own.
UK_WAS_OTHER_PROPERTY_COLUMN = "other_property_value"
UK_WAS_OTHER_FINANCIAL_COLUMN = "other_financial_assets"
#: The household's mortgages other than the one on its main residence
#: (``HMortGR8`` less ``TotMortR8`` on the donor): buy-to-let, second homes
#: and the rest, held on every tenure, drawn without a stratum.
UK_WAS_OTHER_MORTGAGE_COLUMN = "other_mortgage"
UK_WAS_INTERNAL_COMPONENT_COLUMNS = (
    UK_WAS_OTHER_PROPERTY_COLUMN,
    UK_WAS_OTHER_FINANCIAL_COLUMN,
    UK_WAS_OTHER_MORTGAGE_COLUMN,
)
#: Totals derived from drawn components, in derivation order. WAS round 8
#: satisfies each identity on every donor row (checked when the donor is
#: cleaned): DVPropertyR8 is the sum of the property values, HFINWR8_SUM is
#: at least the listed financial assets, and net financial wealth is gross
#: less the financial liabilities.
UK_WAS_DERIVED_TOTALS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "property_wealth": (
            "owned_land",
            "main_residence_value",
            "other_residential_property_value",
            "non_residential_property_value",
            UK_WAS_OTHER_PROPERTY_COLUMN,
        ),
        "corporate_wealth": ("corporate_wealth_excl_isa", "stocks_and_shares_isa"),
        "gross_financial_wealth": (
            "savings",
            "cash_isa",
            "corporate_wealth",
            UK_WAS_OTHER_FINANCIAL_COLUMN,
        ),
        # HMortGR8 is the main-residence mortgage (TotMortR8, zero off the
        # mortgaged tenure) plus the mortgages on other property, held on any
        # tenure; the engine's mortgage_debt is their sum.
        "mortgage_debt": ("main_residence_mortgage", UK_WAS_OTHER_MORTGAGE_COLUMN),
    }
)
#: ``net_financial_wealth = gross_financial_wealth - consumer_debt -
#: student_loan_balance`` (the liabilities are subtracted, so it is declared
#: apart from the sums above).
UK_WAS_NET_FINANCIAL_LIABILITIES = ("consumer_debt", "student_loan_balance")
#: The donor aging helper holding property wealth less its four named parts,
#: before the clip at zero (``uk/donor_aging.json``, plan ``was_wealth``).
UK_WAS_PROPERTY_REMAINDER_HELPER = "property_remainder"
#: Absolute tolerance, in pounds, of the donor identity checks.
UK_WAS_IDENTITY_TOLERANCE_GBP = 1.0
#: The share-like holdings outside ISAs, split as policyengine-uk reads them
#: inside ``corporate_wealth`` (pe-uk#1974, 2.147.0; uk-data#501): directly
#: held shares are WAS UK shares plus employee shares and options
#: (DVFShUKVR8_aggr + DVFESHARESR8_aggr), unit and investment trusts WAS's
#: collective investments (DVFCollVR8_aggr, which asks about both in one
#: question). The chain draws the directly held fraction of the non-ISA total
#: last, from the donors holding either, so no earlier draw moves; the split
#: is written on the final total, so the two and the stocks-and-shares ISA sum
#: to ``corporate_wealth`` exactly and the engine's ``share_like_capital``
#: stays ``corporate_wealth``.
UK_WAS_DIRECT_SHARES_COLUMN = "directly_held_shares"
UK_WAS_TRUSTS_COLUMN = "unit_and_investment_trusts"
UK_WAS_SHARE_SPLIT_COLUMNS = (UK_WAS_DIRECT_SHARES_COLUMN, UK_WAS_TRUSTS_COLUMN)
UK_WAS_DIRECT_SHARE_FRACTION_COLUMN = "directly_held_share_fraction"
#: The fraction a household takes where the chain drew none but the final
#: non-ISA total is positive (a clip that lowered the ISA alone): directly
#: held, the holding most donors with share-like wealth carry. The receipt
#: counts such rows.
UK_WAS_UNDRAWN_DIRECT_SHARE_FRACTION = 1.0
#: The debt secured on each class of other property, by the asset it is
#: secured on (WAS DVHseDebtR8_sum + DVBLtDebtR8_sum on the other houses and
#: buy-to-let property; DVBldDebtR8_sum on buildings and land other than
#: houses), which policyengine-uk deducts after the sale costs in valuing UC
#: property capital (UC Regs 2013 reg 49(1)(b); pe-uk 2.136.1). Each is drawn
#: after the chain's other draws, from the donors holding its asset, and is
#: zero where the asset is zero. The debts are parts of the household's
#: mortgages on other property (``other_mortgage``): where their sum passes
#: it, both are scaled down to it, and the receipt counts the rows.
UK_WAS_PROPERTY_SECURED_DEBT: Mapping[str, str] = MappingProxyType(
    {
        "other_residential_property_secured_debt": "other_residential_property_value",
        "non_residential_property_secured_debt": "non_residential_property_value",
    }
)
UK_WAS_SECURED_DEBT_WITHIN = UK_WAS_OTHER_MORTGAGE_COLUMN
#: The buy-to-let part of other residential property (microcosm#1521): WAS
#: buy-to-let property (DVBltValR8_sum) inside
#: ``other_residential_property_value``, which also holds the houses other
#: than the main residence (DVHseValR8_sum), second homes among them. The
#: chain draws the buy-to-let fraction of the total last, from the donors
#: holding other residential property, so no earlier draw moves; the part is
#: written on the final total, so it is never above it, and the regional
#: property uprating scales the two together.
UK_WAS_BUY_TO_LET_COLUMN = "buy_to_let_property_value"
UK_WAS_BUY_TO_LET_FRACTION_COLUMN = "buy_to_let_property_fraction"
UK_WAS_BUY_TO_LET_OF_COLUMN = "other_residential_property_value"
#: The fraction a household takes where the chain drew none but the final
#: total is positive (a support clip that lifted a zero total, which a donor
#: with any household holding no other residential property rules out): none
#: of it is buy-to-let, so the part never holds property the chain did not
#: draw as let. The receipt counts such rows.
UK_WAS_UNDRAWN_BUY_TO_LET_FRACTION = 0.0
#: The draws appended after consumer debt, each from the donors (and for the
#: recipients) holding the column it names, in chain order.
UK_WAS_HOLDER_STRATA: Mapping[str, str] = MappingProxyType(
    {
        UK_WAS_DIRECT_SHARE_FRACTION_COLUMN: "corporate_wealth_excl_isa",
        **UK_WAS_PROPERTY_SECURED_DEBT,
        UK_WAS_BUY_TO_LET_FRACTION_COLUMN: UK_WAS_BUY_TO_LET_OF_COLUMN,
    }
)
#: The appended outputs: the share split, the secured debts and the
#: buy-to-let part.
UK_WAS_APPENDED_OUTPUT_COLUMNS = (
    *UK_WAS_SHARE_SPLIT_COLUMNS,
    *UK_WAS_PROPERTY_SECURED_DEBT,
    UK_WAS_BUY_TO_LET_COLUMN,
)
UK_WAS_WEALTH_OUTPUT_COLUMNS = (
    "owned_land",
    "property_wealth",
    "corporate_wealth",
    "private_pension_wealth",
    "gross_financial_wealth",
    "net_financial_wealth",
    "main_residence_value",
    "other_residential_property_value",
    "non_residential_property_value",
    "savings",
    "num_vehicles",
    "cash_isa",
    "stocks_and_shares_isa",
    "student_loan_balance",
    "mortgage_debt",
    "consumer_debt",
)
UK_WAS_WEALTH_HOUSEHOLD_OUTPUT_COLUMNS = tuple(
    column
    for column in UK_WAS_WEALTH_OUTPUT_COLUMNS
    if column != "student_loan_balance"
)
#: Every column the stage emits: the chain's outputs, then the appended split,
#: debts and buy-to-let part (all household columns, all nonnegative).
UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS = (
    *UK_WAS_WEALTH_OUTPUT_COLUMNS,
    *UK_WAS_APPENDED_OUTPUT_COLUMNS,
)
UK_WAS_WEALTH_NONNEGATIVE_OUTPUT_COLUMNS = tuple(
    column
    for column in UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS
    if column != "net_financial_wealth"
)


def _with_rank_basis(columns: tuple[str, ...]) -> tuple[str, ...]:
    """``columns`` with the kept draw, then the kept slice point, after the
    main residence they belong to."""

    after = columns.index("main_residence_value") + 1
    return (
        *columns[:after],
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
        *columns[after:],
    )


#: Every column a stage that declares the area home values emits, and the
#: nonnegative ones: the chain's, with the segment-2 draw the step keeps after
#: the main residence it is the draw of, which the regional property uprating
#: divides by, and the point each owner read its constituency's knots at,
#: which a moved high-value support copy reads its home at again
#: (microcosm#1815). The release boundary drops both (``area_home_values``,
#: microcosm#931). The packaged stage declares them.
UK_WAS_WEALTH_LOCALISED_OUTPUT_COLUMNS = _with_rank_basis(
    UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS
)
UK_WAS_WEALTH_LOCALISED_NONNEGATIVE_OUTPUT_COLUMNS = _with_rank_basis(
    UK_WAS_WEALTH_NONNEGATIVE_OUTPUT_COLUMNS
)
UK_WAS_WEALTH_DECLARED_SEEDS = {"was_wealth": 0}
UK_WAS_WEALTH_FIT_NAME = "uk_was_2018_20_wealth"
UK_WAS_WEALTH_STAGE_NAME = "was_wealth"

REGIONS: Mapping[int, str] = {
    1: "NORTH_EAST",
    2: "NORTH_WEST",
    4: "YORKSHIRE",
    5: "EAST_MIDLANDS",
    6: "WEST_MIDLANDS",
    7: "EAST_OF_ENGLAND",
    8: "LONDON",
    9: "SOUTH_EAST",
    10: "SOUTH_WEST",
    11: "WALES",
    12: "SCOTLAND",
}
REGION_REMAP = {"NORTHERN_IRELAND": "WALES"}
UK_WAS_ENGINE_PREDICTOR_ENTITIES: Mapping[str, str] = {
    UK_HBAI_NET_INCOME_VARIABLE: "household",
    "private_pension_income": "person",
    "employment_income": "person",
    "self_employment_income": "person",
    "capital_income": "person",
    **{part: "person" for part in UK_WAS_CAPITAL_INCOME_PARTS},
    UK_WAS_DECILE_EQUIVALISATION_VARIABLE: "household",
}

#: WAS round-8 ``Ten1R8`` owner codes onto the shared tenure categories: 1 owns
#: outright, 2 is buying with a mortgage and 3 is part rent, part mortgage
#: (UKDS SN 7215 data dictionary). Codes 4 (rented) and 5 (rent-free) split on
#: ``DVPriRntR8``: 1 is a private renting household, anything else rents from a
#: council or housing association (the 1,726 rented rows with ``DVPriRntR8``
#: 2 are exactly the ``LLordR8`` 1 and 2 rows of the pinned tab). Any other
#: code is unclassified, counted in the receipt and read as private rent, the
#: FRS spine's own fallback for an unknown tenure.
WAS_OWNER_TENURE_CODES: Mapping[int, str] = MappingProxyType(
    {
        1: UK_TENURE_OWNED_OUTRIGHT,
        2: UK_TENURE_OWNED_WITH_MORTGAGE,
        3: UK_TENURE_OWNED_WITH_MORTGAGE,
    }
)
WAS_RENTED_TENURE_CODES: tuple[int, ...] = (4, 5)
WAS_PRIVATE_RENT_CODE = 1

#: UKDS negative sentinel codes observed in the round-8 household tab.
#: Recoded to zero ONLY for columns whose domain cannot be negative and
#: which the 2026-08-19 licensed audit found carrying them: vcarnr8 (2 rows
#: of -8) and HBedRmR8 (95.8% -8 - the bedrooms question is effectively
#: unasked in the WAS household file; the predictor-quality question is
#: tracked in microcosm#1095 as num_bedrooms as a WAS predictor, uk-data#463).
#: DVPriRntR8's -9 is structural not-applicable (not a private renter), so
#: the private-renter reading (code 1) is already correct; genuinely negative
#: domains (net financial wealth, self-employment losses, BHC income) are
#: never recoded. Signed difference vs the incumbent, which trains on the
#: raw sentinel values.
_SENTINEL_CODES = (-9.0, -8.0, -7.0, -6.0)
_SENTINEL_RECODE_COLUMNS = ("num_vehicles", "num_bedrooms")

_RAW_TO_CLEAN = {
    "R8xshhwgt": "weight",
    "DVLUKValR8_sum": "owned_land",
    "DVPropertyR8": "property_wealth",
    "DVFESHARESR8_aggr": "emp_shares_options",
    "DVFShUKVR8_aggr": "uk_shares",
    "DVIISAVR8_aggr": "stocks_and_shares_isa",
    "DVCISAVR8_aggr": "cash_isa",
    "DVFCollVR8_aggr": "unit_investment_trusts",
    "totalpenr8_aggr": "pensions",
    "dvvaldbt_scaper8_aggr": "db_pensions",
    "NumAdultR8": "num_adults",
    # NumChildR8 + NumAdultR8 is the household size on 99.99% of rows; the
    # under-18 NumCh18R8 also counts the 16- and 17-year-olds NumAdultR8
    # counts, overrunning the size on 5.6% of rows (uk-data#486).
    "NumChildR8": "num_children",
    "DVGIPPENR8_AGGR": "private_pension_income",
    "DVGISER8_AGGR": "self_employment_income",
    "DVGIINVR8_aggr": "capital_income",
    "DVGIEMPR8_AGGR": "employment_income",
    "HBedRmR8": "num_bedrooms",
    "GORR8": "region_code",
    "DVPriRntR8": "private_rent_code",
    # The annual council tax paid; CTAmtR8 is one instalment (weighted mean
    # GBP 479 against 1,395 on the pinned tab; microcosm#1095).
    "DVCTaxAmtAnnualR8": "council_tax",
    "DVNetRentAmtAnnualR8_aggr": "rental_income",
    "HFINWNTR8_Sum": "net_financial_wealth",
    # WAS round-8 household derived variables (UKDS SN 7215, DOI
    # 10.5255/UKDA-SN-7215-20; round-8 user guide and derived-variable
    # specification). HMortGR8 is total outstanding mortgage debt on the
    # household's property (uk-data#426's mortgage measure); HFINWNTR8_exSLC_Sum
    # is net financial wealth excluding student loans, so gross less it is the
    # non-student-loan financial liabilities used for consumer_debt; Ten1R8 is
    # the tenure code (1 own outright, 2 buying with mortgage, 3 part own/part
    # rent, 4 rent, 5 rent free, 6 other). The I1 audit on the pinned tab
    # confirmed the tenure reading empirically: mortgage debt is positive in
    # 99.9% of code-2 and 100% of code-3 rows against 6.9% / 2.4% / 10.8% for
    # codes 1 / 4 / 5 (experiments/685-net-new-stages-receipts.md, Part A).
    "HFINWNTR8_exSLC_Sum": "net_financial_wealth_exsl",
    "HFINWR8_SUM": "gross_financial_wealth",
    "HMortGR8": "mortgage_debt",
    # Diagnostics only (microcosm#1063): the main-residence mortgage and the
    # debt on other property, so the receipt can say what the tenure rule on
    # ``mortgage_debt`` leaves out. Neither is a predictor or an output.
    "TotMortR8": "main_residence_mortgage",
    "OthMortR8_sum": "other_property_mortgage",
    "Ten1R8": "tenure_code",
    "DVhvalueR8": "main_residence_value",
    # Houses other than the main residence and buy-to-let property together
    # are the engine's other residential property; the buy-to-let value sat
    # in the undrawn other-property remainder (uk-data#501, microcosm#1095).
    # The stage also writes the buy-to-let part on its own (microcosm#1521).
    "DVHseValR8_sum": "other_houses_value",
    "DVBltValR8_sum": "buy_to_let_property_value",
    "DVBlDValR8_sum": "non_residential_property_value",
    # The debt secured on each (microcosm#1095, the WAS property draw).
    "DVHseDebtR8_sum": "other_houses_secured_debt",
    "DVBLtDebtR8_sum": "buy_to_let_secured_debt",
    "DVBldDebtR8_sum": "non_residential_property_secured_debt",
    # Net regular household income before housing costs less council tax,
    # under the name of the recipient's closest engine concept, its HBAI net
    # income (``UK_WAS_ENGINE_PREDICTOR_NAMES``).
    "DVTotinc_bhcR8": UK_HBAI_NET_INCOME_PREDICTOR,
    "DVSaValR8_aggr": "savings",
    "vcarnr8": "num_vehicles",
    "Tot_LosR8_aggr": "total_loans",
    "Tot_los_exc_SLCR8_aggr": "total_loans_exc_slc",
}


@dataclass
class UKWASWealthResult:
    """Transformed frame, donor-support clip receipt and coherence receipts."""

    frame: Frame
    support_clip: UKSupportClipReceipt
    #: Tenure coherence of the housing columns: the two structural-zero counts
    #: the stage-health gate requires to be zero, and the donor comparisons.
    tenure_coherence: Mapping[str, object] = field(default_factory=dict)
    #: Rows on which a derived total departs from its components (zero by
    #: construction unless the support clip moved a total) and the distinct
    #: true sources the donor-range cap adjusted, in bands.
    identities: Mapping[str, object] = field(default_factory=dict)
    #: Each chain target's gate outcome, when the chain is not in-sample.
    gate_outcomes: Mapping[str, str] = field(default_factory=dict)
    #: The area home values' evidence block, where the stage declares them
    #: (``area_home_values``, microcosm#931).
    area_home_values: Mapping[str, object] | None = None
    #: The donor's aging to calendar 2024, where the stage declares it.
    donor_aging: Mapping[str, object] | None = None
    #: The recipient's capital income taken back to the round's centre part
    #: by part, where the stage's plan declares it.
    capital_income_deflation: Mapping[str, object] | None = None
    #: The households whose drawn financial capital is above each cash
    #: threshold, with and without the donor's aging, where the stage ages it.
    capital_thresholds: Mapping[str, object] | None = None

    def evidence(self) -> dict[str, object]:
        evidence: dict[str, object] = {
            "stage": UK_WAS_WEALTH_STAGE_NAME,
            "support_clip": self.support_clip.evidence(),
            "tenure_coherence": dict(self.tenure_coherence),
            "identities": dict(self.identities),
        }
        if self.donor_aging is not None:
            evidence["donor_aging"] = dict(self.donor_aging)
        if self.capital_income_deflation is not None:
            evidence["capital_income_deflation"] = dict(self.capital_income_deflation)
        if self.capital_thresholds is not None:
            evidence["capital_thresholds"] = dict(self.capital_thresholds)
        if self.gate_outcomes:
            evidence[UK_GATE_OUTCOMES_EVIDENCE] = dict(self.gate_outcomes)
        if self.area_home_values is not None:
            evidence[AREA_HOME_VALUES_EVIDENCE] = dict(self.area_home_values)
        return evidence


#: The key of the stage evidence's area home values block, which the
#: home-value ranking check reads (``stage_health``, check
#: ``area_home_values``).
AREA_HOME_VALUES_EVIDENCE = "area_home_values"

#: The household-mass receipt this stage records (the manifest's
#: ``record_mass_conservation_receipt`` operation repeats it): the terminal
#: family gate requires exactly this reason on a valid mass-conserving record.
UK_WAS_WEALTH_MASS_CONSERVATION_REASON = "WAS wealth imputation on the source spine: household weights pass through unchanged and total household mass is conserved."


@dataclass
class UKWASWealthStageTransform:
    """Whole-stage callable for WAS-trained UK wealth imputation.

    Not frozen: like the HMRC restoration stage, the transform carries
    mutable post-run fit-weight evidence for the terminal weights audit.
    """

    stage: SourceStageSpec
    engine: object
    was_tab_path: str | Path | None = None
    donor: pd.DataFrame | None = None
    #: Fit-weight evidence from the most recent run, read by the national
    #: build's weights-audit collector (the HMRC-stage precedent).
    last_fit_weight_records: tuple[FitWeightRecord, ...] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    last_result: UKWASWealthResult | None = field(default=None, init=False)

    @property
    def fit_weight_records(self) -> tuple[FitWeightRecord, ...]:
        """Return immutable fit-weight evidence from the most recent run."""

        if self.last_fit_weight_records is None:
            return ()
        return tuple(self.last_fit_weight_records)

    @fragmentation_warnings_silenced()
    def __call__(self, frame: Frame) -> Frame:
        assert_rules_engine_country(self.engine, "uk")
        donor = (
            clean_was_household_table(self.donor)
            if self.donor is not None
            else clean_was_household_table(
                read_pinned_tab(
                    _require_path(self.was_tab_path), _donor_artifact(self.stage)
                )
            )
        )
        # Every later step reads the donor at calendar-2024 levels: the chain
        # and its sign gates, the clip ranges, the derived-total caps, and the
        # regional property factor's draw mean.
        donor, donor_aging = age_was_wealth_donor(donor, self.stage)
        # The donor holds its round-8 capital income, so the recipient's is
        # taken back to the round's centre part by part instead.
        capital_income_deflation = was_capital_income_deflation(self.stage)
        _assert_chain_declaration(self.stage)
        # The area home values run inside the chain only where the stage
        # declares them, so a stage without them draws as before
        # (microcosm#931).
        localiser = (
            UKAreaHomeValuesLocaliser.from_frame(
                frame, resources=load_committed_area_home_values_resources()
            )
            if area_home_values_declared(self.stage)
            else None
        )
        household_predictors, deflation_receipt = recipient_predictors_with_receipt(
            frame, self.engine, capital_income_deflation=capital_income_deflation
        )
        sources = record_source_households(
            {"household": frame.table("household")},
            "household",
            stage="The WAS wealth stage",
            before_copies=True,
        )
        counted = clone_zero_rows(frame.table("household"))
        imputation = impute_was_wealth(
            donor,
            household_predictors,
            seed=UK_WAS_WEALTH_DECLARED_SEEDS["was_wealth"],
            n_estimators=_qrf_n_estimators(self.stage),
            record_ids=frame.table("household")["household_id"].to_numpy(),
            gate_calibration=declared_gate_calibration(
                self.stage, "fit_weighted_qrf_chain"
            ),
            main_residence_localiser=localiser,
        )
        self.last_fit_weight_records = imputation.fit_weight_records
        localisation = imputation.main_residence_localisation
        capped, capped_rows = cap_derived_totals_to_donor_range(
            imputation.draws,
            donor,
            localised=None if localisation is None else localisation.rewritten,
            sources=sources,
            counted=counted,
        )
        clip_result = support_clip_to_donor(
            capped,
            donor,
            exempt=support_clip_exemptions(self.stage),
            clone_count=geographic_clone_count(
                frame.table("household"), stage=UK_WAS_WEALTH_STAGE_NAME
            ),
        )
        household_draws, appended_rows = write_share_split_and_secured_debt(
            clip_result.clipped
        )
        # The chain drew the buy-to-let fraction for the holders of its own
        # draw of the total, before the cap and the clip (microcosm#1521).
        household_draws, buy_to_let_rows = write_buy_to_let_split(
            household_draws,
            drawn=pd.to_numeric(
                imputation.draws[UK_WAS_BUY_TO_LET_OF_COLUMN], errors="coerce"
            ).to_numpy()
            > 0.0,
        )
        identities = {
            **wealth_identity_violations(household_draws),
            **capped_rows,
            **appended_rows,
            **buy_to_let_rows,
        }
        household_draws["num_vehicles"] = (
            np.rint(household_draws["num_vehicles"]).clip(lower=0).astype("int64")
        )
        tenure_coherence = tenure_coherence_receipt(
            donor=donor,
            recipient_category=household_predictors[UK_WAS_TENURE_CATEGORY_COLUMN],
            recipient_draws=household_draws,
            recipient_weights=frame.weights_for("household").values,
        )
        # The engine's capital thresholds are fixed in cash, so the donor's
        # aging moves some households across them (the review of
        # microcosm#2179): count them as drawn and without the aging.
        threshold_inputs = was_capital_threshold_inputs(self.stage)
        capital_thresholds = (
            None
            if threshold_inputs is None
            else capital_threshold_receipt(
                household_draws,
                factors=threshold_inputs[0],
                thresholds=threshold_inputs[1],
                weights=frame.weights_for("household").values,
                sources=sources,
            )
        )
        person = copy_for_pandas_writes(frame.table("person"))
        household = copy_for_pandas_writes(frame.table("household"))
        household_columns = (
            *UK_WAS_WEALTH_HOUSEHOLD_OUTPUT_COLUMNS,
            *UK_WAS_APPENDED_OUTPUT_COLUMNS,
        )
        if localisation is not None:
            # The draw the area home values read, which the regional uprating
            # divides by, beside the main residence it is the draw of, where
            # the stage declares it and the graph writes it (microcosm#931).
            household_columns = _with_rank_basis(household_columns)
        for column in household_columns:
            household[column] = household_draws[column].to_numpy()
        person["student_loan_balance"] = allocate_student_loan_balance_to_people(
            household_balances=household_draws["student_loan_balance"].clip(lower=0),
            household_ids=household["household_id"],
            person=person,
        )
        result = uk_national_frame(
            person=person,
            benunit=frame.table("benunit"),
            household=household,
            time_period=uk_time_period(frame),
            weight_kind=uk_household_weight_kind(frame),
            household_weights=frame.weights_for("household").values,
            mass_log=(
                *frame.mass_log,
                uk_household_mass_conservation_receipt(
                    frame, UK_WAS_WEALTH_MASS_CONSERVATION_REASON
                ),
            ),
        )
        validate_uk_national_frame(result)
        self.last_result = UKWASWealthResult(
            frame=result,
            support_clip=clip_result.receipt,
            tenure_coherence=tenure_coherence,
            identities=identities,
            gate_outcomes=imputation.gate_outcomes,
            area_home_values=(
                None if localisation is None else localisation.evidence()
            ),
            donor_aging=donor_aging,
            capital_income_deflation=deflation_receipt,
            capital_thresholds=capital_thresholds,
        )
        return result

    def output_columns(self) -> tuple[str, ...]:
        """The columns the stage emits: the chain's, with the draw the area
        home values keep where the stage declares them (microcosm#931)."""

        return (
            UK_WAS_WEALTH_LOCALISED_OUTPUT_COLUMNS
            if area_home_values_declared(self.stage)
            else UK_WAS_WEALTH_STAGE_OUTPUT_COLUMNS
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": self.last_result.evidence()}


def age_was_wealth_donor(
    donor: pd.DataFrame, stage: SourceStageSpec
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Age the cleaned donor by the stage's declared plan; return it and its receipt.

    Every column of the cleaned donor but its weight must be declared. The
    property total follows its parts, which take two indices: the helpers
    are the four named parts and the total less them before the clip at zero,
    so the parts sum to the total on every row.
    """

    plan = declared_plan_name(stage)
    if plan is None:
        return donor, None
    named = UK_WAS_DERIVED_TOTALS["property_wealth"][:-1]
    helpers: dict[str, np.ndarray] = {
        column: donor[column].to_numpy(dtype=float) for column in named
    }
    helpers[UK_WAS_PROPERTY_REMAINDER_HELPER] = (
        donor["property_wealth"] - donor[list(named)].sum(axis=1)
    ).to_numpy(dtype=float)
    return age_uk_donor(
        donor,
        plan=plan,
        weights=donor["weight"].to_numpy(dtype=float),
        columns=[column for column in donor.columns if column != "weight"],
        helpers=helpers,
    )


def clean_was_household_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the WAS donor table with exact lower-case column matching."""

    lowered = {str(column).lower(): column for column in raw.columns}
    if len(lowered) != len(raw.columns):
        raise ValueError("WAS donor has duplicate columns after lower-case matching.")
    renamed: dict[str, str] = {}
    missing: list[str] = []
    for source, target in _RAW_TO_CLEAN.items():
        actual = lowered.get(source.lower())
        if actual is None:
            missing.append(source)
        else:
            renamed[actual] = target
    if missing:
        raise ValueError(f"WAS donor is missing required column(s): {missing}.")
    cleaned = raw.rename(columns=renamed)[list(renamed.values())].copy()
    for column in cleaned.columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.fillna(0)
    if (cleaned["rental_income"] < 0.0).any():
        raise ValueError(
            "WAS donor DVNetRentAmtAnnualR8_aggr carries negative values; the "
            "rent predictor has no reviewed reading for a sentinel or a loss."
        )
    for column in _SENTINEL_RECODE_COLUMNS:
        values = cleaned[column]
        cleaned[column] = values.where(~values.isin(_SENTINEL_CODES), 0)
    cleaned["other_residential_property_value"] = (
        cleaned["other_houses_value"] + cleaned["buy_to_let_property_value"]
    )
    # Private renting households, the flag the Lifetime ISA stage reads on
    # both sides (``was_lisa``); this stage's own tenure predictors are the
    # four-way flags below.
    cleaned["is_renting"] = cleaned["private_rent_code"] == WAS_PRIVATE_RENT_CODE
    # Private pension wealth other than current-employment defined-benefit
    # entitlements (WAS total private pension wealth less DVValDBT_SCAPE;
    # defined-benefit-type components are valued at the SCAPE discount rate,
    # money-purchase components are reported fund values): DC pots, AVCs,
    # current personal pensions, retained DB/DC rights, pensions in payment
    # and pensions expected from a former spouse or partner.
    # The incumbent folds this into corporate_wealth, where the means-tested
    # capital tests count it; pension rights are disregarded capital (UC Regs
    # 2013 Sch 10 para 10 and the parallel HB/JSA/ESA/IS/SPC paragraphs), so
    # the stage emits it as its own column and keeps corporate_wealth to the
    # share-like holdings (uk-data#452).
    cleaned["private_pension_wealth"] = cleaned["pensions"] - cleaned["db_pensions"]
    cleaned["corporate_wealth_excl_isa"] = (
        cleaned["emp_shares_options"]
        + cleaned["uk_shares"]
        + cleaned["unit_investment_trusts"]
    )
    cleaned["corporate_wealth"] = (
        cleaned["corporate_wealth_excl_isa"] + cleaned["stocks_and_shares_isa"]
    )
    cleaned[UK_WAS_DIRECT_SHARES_COLUMN] = (
        cleaned["uk_shares"] + cleaned["emp_shares_options"]
    )
    cleaned[UK_WAS_TRUSTS_COLUMN] = cleaned["unit_investment_trusts"]
    holders = cleaned["corporate_wealth_excl_isa"] > 0.0
    cleaned[UK_WAS_DIRECT_SHARE_FRACTION_COLUMN] = (
        cleaned[UK_WAS_DIRECT_SHARES_COLUMN]
        / cleaned["corporate_wealth_excl_isa"].where(holders, 1.0)
    ).where(holders, 0.0)
    # The buy-to-let fraction of other residential property, which the chain
    # draws last for its holders (microcosm#1521).
    residential = cleaned[UK_WAS_BUY_TO_LET_OF_COLUMN] > 0.0
    cleaned[UK_WAS_BUY_TO_LET_FRACTION_COLUMN] = (
        cleaned[UK_WAS_BUY_TO_LET_COLUMN]
        / cleaned[UK_WAS_BUY_TO_LET_OF_COLUMN].where(residential, 1.0)
    ).where(residential, 0.0)
    cleaned["other_residential_property_secured_debt"] = (
        cleaned["other_houses_secured_debt"] + cleaned["buy_to_let_secured_debt"]
    )
    negative = [
        source
        for source, column in _RAW_TO_CLEAN.items()
        if column
        in (
            "uk_shares",
            "emp_shares_options",
            "unit_investment_trusts",
            # The two parts of other residential property, so that the
            # buy-to-let fraction lies in [0, 1] (microcosm#1521).
            "other_houses_value",
            UK_WAS_BUY_TO_LET_COLUMN,
            "other_houses_secured_debt",
            "buy_to_let_secured_debt",
            "non_residential_property_secured_debt",
        )
        and (cleaned[column] < 0.0).any()
    ]
    if negative:
        raise ValueError(
            f"WAS donor {negative} carry negative values; a holding or a secured "
            "debt has no reviewed reading for a sentinel."
        )
    cleaned["student_loan_balance"] = (
        cleaned["total_loans"] - cleaned["total_loans_exc_slc"]
    )
    cleaned["consumer_debt"] = (
        cleaned["gross_financial_wealth"] - cleaned["net_financial_wealth_exsl"]
    ).clip(lower=0)
    cleaned[UK_WAS_TENURE_CATEGORY_COLUMN] = was_tenure_category(
        cleaned["tenure_code"], cleaned["private_rent_code"]
    )
    cleaned["tenure_code_unclassified"] = ~cleaned["tenure_code"].isin(
        {*WAS_OWNER_TENURE_CODES, *WAS_RENTED_TENURE_CODES}
    )
    for predictor in UK_WAS_TENURE_PREDICTORS:
        cleaned[predictor] = cleaned[UK_WAS_TENURE_CATEGORY_COLUMN] == (
            predictor.removeprefix("tenure_")
        )
    cleaned[UK_WAS_OTHER_PROPERTY_COLUMN] = _donor_remainder(
        cleaned,
        total="property_wealth",
        components=UK_WAS_DERIVED_TOTALS["property_wealth"][:-1],
    )
    cleaned[UK_WAS_OTHER_FINANCIAL_COLUMN] = _donor_remainder(
        cleaned,
        total="gross_financial_wealth",
        components=UK_WAS_DERIVED_TOTALS["gross_financial_wealth"][:-1],
    )
    cleaned[UK_WAS_OTHER_MORTGAGE_COLUMN] = _donor_remainder(
        cleaned,
        total="mortgage_debt",
        components=UK_WAS_DERIVED_TOTALS["mortgage_debt"][:-1],
    )
    _assert_donor_net_financial_identity(cleaned)
    secured = cleaned[list(UK_WAS_PROPERTY_SECURED_DEBT)].sum(axis=1)
    above = (
        secured - cleaned[UK_WAS_SECURED_DEBT_WITHIN] > UK_WAS_IDENTITY_TOLERANCE_GBP
    )
    if above.any():
        raise ValueError(
            f"WAS donor secured debt {list(UK_WAS_PROPERTY_SECURED_DEBT)} passes "
            f"{UK_WAS_SECURED_DEBT_WITHIN} on {int(above.sum())} row(s); the debts "
            "are parts of the mortgages on other property."
        )
    cleaned["region"] = cleaned["region_code"].map(REGIONS)
    return cleaned[
        [
            *UK_WAS_WEALTH_PREDICTORS,
            "weight",
            UK_WAS_TENURE_CATEGORY_COLUMN,
            "tenure_code_unclassified",
            "is_renting",
            "corporate_wealth_excl_isa",
            *UK_WAS_INTERNAL_COMPONENT_COLUMNS,
            "main_residence_mortgage",
            "other_property_mortgage",
            *UK_WAS_WEALTH_HOUSEHOLD_OUTPUT_COLUMNS,
            "student_loan_balance",
            UK_WAS_DIRECT_SHARE_FRACTION_COLUMN,
            UK_WAS_BUY_TO_LET_FRACTION_COLUMN,
            *UK_WAS_APPENDED_OUTPUT_COLUMNS,
        ]
    ]


def was_tenure_category(
    tenure_code: pd.Series, private_rent_code: pd.Series
) -> pd.Series:
    """The donor's tenure category from ``Ten1R8`` and ``DVPriRntR8``."""

    code = pd.to_numeric(tenure_code, errors="coerce")
    private = pd.to_numeric(private_rent_code, errors="coerce") == WAS_PRIVATE_RENT_CODE
    category = pd.Series(UK_TENURE_PRIVATE_RENT, index=tenure_code.index, dtype=object)
    for owner_code, owner_category in WAS_OWNER_TENURE_CODES.items():
        category[code == owner_code] = owner_category
    rented = code.isin(WAS_RENTED_TENURE_CODES)
    category[rented & ~private] = UK_TENURE_SOCIAL_RENT
    return category


def recipient_tenure_category(tenure_type: pd.Series) -> pd.Series:
    """The recipient's tenure category from the frame's ``tenure_type``."""

    names = tenure_type.map(_enum_name)
    unknown = sorted(set(names) - set(UK_TENURE_TYPE_TO_CATEGORY))
    if unknown:
        raise ValueError(
            f"recipient tenure_type carries values outside the engine's enum: {unknown}."
        )
    return names.map(UK_TENURE_TYPE_TO_CATEGORY)


def _donor_remainder(
    cleaned: pd.DataFrame, *, total: str, components: Sequence[str]
) -> pd.Series:
    """A published total less its listed components, refused when negative.

    The remainder becomes a drawn component, so a donor row whose components
    exceed its total would make the total underivable from its parts.
    """

    remainder = cleaned[total] - cleaned[list(components)].sum(axis=1)
    short = remainder < -UK_WAS_IDENTITY_TOLERANCE_GBP
    if short.any():
        raise ValueError(
            f"WAS donor {total} is below the sum of {list(components)} on "
            f"{int(short.sum())} row(s); the total cannot be derived from its "
            "components."
        )
    return remainder.clip(lower=0.0)


def _assert_donor_net_financial_identity(cleaned: pd.DataFrame) -> None:
    """``net = gross - consumer_debt - student_loan_balance`` on every donor row."""

    derived = (
        cleaned["gross_financial_wealth"]
        - cleaned["consumer_debt"]
        - cleaned["student_loan_balance"]
    )
    off = (derived - cleaned["net_financial_wealth"]).abs() > (
        UK_WAS_IDENTITY_TOLERANCE_GBP
    )
    if off.any():
        raise ValueError(
            "WAS donor net financial wealth is not gross financial wealth less "
            f"consumer debt and the student loan balance on {int(off.sum())} "
            "row(s)."
        )


def recipient_predictors(
    frame: Frame,
    engine: object,
    *,
    capital_income_deflation: RecipientDeflation | None = None,
) -> pd.DataFrame:
    """Materialize the WAS predictor surface on recipient households.

    Engine variables live at their native entity; person- and benunit-level
    predictors are summed to household grain, reproducing the incumbent's
    ``map_to="household"`` semantics. Each takes its predictor name from
    ``UK_WAS_ENGINE_PREDICTOR_NAMES``, so the HBAI net income before the reset
    to zero is the household income predictor. With the WAS plan's
    ``capital_income_deflation``, capital income is read in its parts, each
    taken back to the round's centre by its own index
    (:func:`recipient_predictors_with_receipt`).
    """

    predictors, _ = recipient_predictors_with_receipt(
        frame, engine, capital_income_deflation=capital_income_deflation
    )
    return predictors


def recipient_predictors_with_receipt(
    frame: Frame,
    engine: object,
    *,
    capital_income_deflation: RecipientDeflation | None = None,
) -> tuple[pd.DataFrame, dict[str, object] | None]:
    """The recipient predictors and, where capital income is deflated, its
    receipt.

    The donor holds its round-8 capital income, one amount of interest and
    dividends together, so the recipient's is read as the engine's parts and
    each part divided by the factor its index moves from the round's centre to
    the build year; the parts must sum to the engine's ``capital_income`` on
    every household (María's ruling of 18 Dec 2026). Without a deflation the
    predictor is the engine's ``capital_income``, as before.
    """

    variables = (
        UK_WAS_ENGINE_PREDICTORS
        if capital_income_deflation is None
        else UK_WAS_WEALTH_ENGINE_PREDICTORS
    )
    materialized = engine.materialize(frame, variables, uk_time_period(frame))
    household = frame.table("household")
    person = frame.table("person")
    benunit = frame.table("benunit")
    household_ids = pd.Index(household["household_id"])
    household_values: dict[str, np.ndarray] = {}
    for variable in variables:
        entity = UK_WAS_ENGINE_PREDICTOR_ENTITIES[variable]
        declared = str(engine.variable_metadata(variable).entity)
        if declared != entity:
            raise ValueError(
                f"engine declares {variable!r} at entity {declared!r}; "
                f"the WAS wealth stage expects {entity!r}."
            )
        values = np.asarray(materialized[variable])
        if entity == "household":
            if values.shape != (len(household),):
                raise ValueError(
                    f"materialized {variable!r} has shape {values.shape}; "
                    f"expected ({len(household)},)."
                )
            household_values[variable] = values
        elif entity == "benunit":
            if values.shape != (len(benunit),):
                raise ValueError(
                    f"materialized {variable!r} has shape {values.shape}; "
                    f"expected ({len(benunit)},)."
                )
            groups = benunit["benunit_id"].map(_benunit_household_map(person))
            summed = pd.Series(values.astype(float)).groupby(groups.to_numpy()).sum()
            household_values[variable] = (
                summed.reindex(household_ids).fillna(0.0).to_numpy()
            )
        else:
            if values.shape != (len(person),):
                raise ValueError(
                    f"materialized {variable!r} has shape {values.shape}; "
                    f"expected ({len(person)},)."
                )
            summed = (
                pd.Series(values.astype(float))
                .groupby(person["person_household_id"].to_numpy())
                .sum()
            )
            household_values[variable] = (
                summed.reindex(household_ids).fillna(0.0).to_numpy()
            )
    result = pd.DataFrame(index=household.index)
    for variable in UK_WAS_ENGINE_PREDICTORS:
        predictor = UK_WAS_ENGINE_PREDICTOR_NAMES.get(variable, variable)
        result[predictor] = household_values[variable]
    receipt: dict[str, object] | None = None
    if capital_income_deflation is not None:
        result["capital_income"], receipt = _deflated_capital_income(
            frame, household_values, capital_income_deflation
        )
    adults, children = household_family_role_counts(person, household)
    result["num_adults"] = adults
    result["num_children"] = children
    if "property_income" not in person.columns:
        raise KeyError("recipient person table is missing 'property_income'.")
    rent = (
        pd.to_numeric(person["property_income"], errors="coerce")
        .fillna(0.0)
        .groupby(person["person_household_id"].to_numpy())
        .sum()
    )
    result["rental_income"] = rent.reindex(household_ids).fillna(0.0).to_numpy()
    for predictor in ("num_bedrooms", "council_tax", "region"):
        if predictor not in household.columns:
            raise KeyError(f"recipient household table is missing {predictor!r}.")
        result[predictor] = household[predictor].to_numpy()
    # The donor records the bill the household pays and the spine's
    # council_tax is the liability before council tax reduction, so the
    # predictor is the paid bill (uk-data#496/#499, microcosm#1095): the one
    # council_tax_localise keeps from before it localises the bill,
    # council_tax_frs_bill (max(council_tax - council_tax_rebate, 0) on the
    # FRS bill), so the area the spine drew does not enter the predictor
    # (microcosm#931).
    if "council_tax_frs_bill" not in household.columns:
        raise KeyError("recipient household table is missing 'council_tax_frs_bill'.")
    result["council_tax"] = household["council_tax_frs_bill"].to_numpy(dtype=float)
    result["region"] = result["region"].map(_enum_name).replace(REGION_REMAP)
    if "tenure_type" not in household.columns:
        raise KeyError("recipient household table is missing 'tenure_type'.")
    category = recipient_tenure_category(household["tenure_type"])
    for predictor in UK_WAS_TENURE_PREDICTORS:
        result[predictor] = (category == predictor.removeprefix("tenure_")).to_numpy()
    result[UK_WAS_TENURE_CATEGORY_COLUMN] = category.to_numpy()
    columns = (*UK_WAS_WEALTH_PREDICTORS, UK_WAS_TENURE_CATEGORY_COLUMN)
    return result.loc[:, columns], receipt


def was_capital_income_deflation(stage: SourceStageSpec) -> RecipientDeflation | None:
    """The stage plan's deflation of the recipient's capital income.

    ``None`` where the stage declares no aging plan, so that its donor and
    recipient both stay as they were. A plan that deflates another column or
    other parts than the ones this stage materializes is refused.
    """

    plan = declared_plan_name(stage)
    if plan is None:
        return None
    deflation = resolve_recipient_deflation(plan)
    if (deflation.column, deflation.total) != ("capital_income", "capital_income") or (
        sorted(deflation.variables) != sorted(UK_WAS_CAPITAL_INCOME_PARTS)
    ):
        raise ValueError(
            f"Plan {plan!r} deflates {deflation.column!r} from "
            f"{list(deflation.variables)}; the WAS wealth stage reads "
            f"capital_income as {list(UK_WAS_CAPITAL_INCOME_PARTS)}."
        )
    return deflation


def _deflated_capital_income(
    frame: Frame,
    household_values: Mapping[str, np.ndarray],
    deflation: RecipientDeflation,
) -> tuple[np.ndarray, dict[str, object]]:
    """The recipients' capital income on round-8 terms, and its receipt."""

    total = np.asarray(household_values[deflation.total], dtype=float)
    parts = {
        variable: np.asarray(household_values[variable], dtype=float)
        for variable in deflation.variables
    }
    summed = np.sum([parts[variable] for variable in deflation.variables], axis=0)
    if not np.allclose(summed, total, rtol=1e-6, atol=0.01):
        raise ValueError(
            f"The engine's {deflation.total!r} is not the sum of "
            f"{list(deflation.variables)} on every recipient household, so "
            "deflating those parts would drop or double one. Bring the change "
            "to the UK build's lead."
        )
    receipt = capital_income_deflation_receipt(
        deflation,
        parts,
        income=household_values[UK_HBAI_NET_INCOME_VARIABLE],
        equivalisation=household_values[UK_WAS_DECILE_EQUIVALISATION_VARIABLE],
        weights=frame.weights_for("household").values,
        sources=record_source_households(
            {"household": frame.table("household")},
            "household",
            stage="The WAS wealth stage",
            before_copies=True,
        ),
    )
    return deflation.deflate(parts), receipt


def capital_income_deflation_receipt(
    deflation: RecipientDeflation,
    parts: Mapping[str, Sequence[float] | np.ndarray],
    *,
    income: Sequence[float] | np.ndarray,
    equivalisation: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    sources: Sequence[object] | np.ndarray,
) -> dict[str, object]:
    """What the deflation's parts come to, over the recipients and by decile.

    Each cell gives ``implied_factor``, its weighted capital income over that
    income on round-8 terms (the one factor the parts' own factors come to
    over the cell's mix), each part's ``shares`` of its weighted capital
    income, and the band of distinct source households with capital income
    behind it, counted over every row the figures sum. The factor and the
    shares each give back a part's amount beside the others, so a cell's
    figures are withheld ("<3") where one or two source households carry its
    capital income or any one part of it. The deciles rank households by
    equivalised HBAI net income, as the LCFS and TV licence receipts do.
    """

    weights = np.asarray(weights, dtype=float)
    source_ids = np.asarray(sources)
    rows = len(weights)
    values = {
        variable: np.asarray(parts[variable], dtype=float)
        for variable in deflation.variables
    }
    if source_ids.shape != (rows,) or any(
        value.shape != (rows,) for value in values.values()
    ):
        raise ValueError(
            "The capital income receipt reads one weight, one source and one "
            "value of each part per household."
        )
    by_part = {
        part.name: np.sum([values[variable] for variable in part.variables], axis=0)
        for part in deflation.parts
    }
    factors = {part.name: float(part.factor) for part in deflation.parts}
    total = np.sum(list(by_part.values()), axis=0)
    deflated = np.sum([by_part[name] / factors[name] for name in by_part], axis=0)
    holds = {name: amount != 0.0 for name, amount in by_part.items()}
    holders = np.any(list(holds.values()), axis=0)

    def cell(members: np.ndarray) -> dict[str, object]:
        support = distinct_count(source_ids, members & holders, weights)
        counts = (
            support,
            *(
                distinct_count(source_ids, members & held, weights)
                for held in holds.values()
            ),
        )
        weighted_total = float(np.sum(weights[members] * total[members]))
        weighted_deflated = float(np.sum(weights[members] * deflated[members]))
        implied: float | str | None
        shares: dict[str, float | str | None]
        if any(0 < count < UK_DISCLOSURE_FLOOR for count in counts):
            implied = UK_WITHHELD
            shares = {name: UK_WITHHELD for name in by_part}
        elif not (weighted_total > 0.0 and weighted_deflated > 0.0):
            implied = None
            shares = {name: None for name in by_part}
        else:
            implied = weighted_total / weighted_deflated
            shares = {
                name: float(np.sum(weights[members] * amount[members])) / weighted_total
                for name, amount in by_part.items()
            }
        return {
            "implied_factor": implied,
            "shares": shares,
            "support": support_band(support),
        }

    deciles: dict[str, dict[str, object]] = {}
    if rows and float(weights.sum()) > 0.0:
        tenths = income_tenths(income, equivalisation, weights)
        deciles = {str(decile): cell(tenths == decile) for decile in range(1, 11)}
    return {
        **deflation.evidence(),
        "unit": "recipient household",
        "all": cell(np.ones(rows, dtype=bool)),
        "by_income_decile": deciles,
    }


def was_capital_threshold_inputs(
    stage: SourceStageSpec,
) -> tuple[dict[str, float], dict[str, tuple[str, float]]] | None:
    """The countable capital columns' factors and the engine's thresholds.

    ``None`` where the stage declares no aging plan. Each column takes the
    factor its donor column took; each threshold is the engine's at the
    plan's destination year.
    """

    # Through the module, as the resolver reads it, so a test's stand-in
    # indices reach the thresholds too.
    from microcosm.build.uk_runtime import donor_aging as uk_donor_aging

    plan = declared_plan_name(stage)
    if plan is None:
        return None
    factors = plan_column_factors(resolve_uk_donor_aging_plan(plan))
    missing = [
        column for column in UK_WAS_COUNTABLE_CAPITAL_COLUMNS if column not in factors
    ]
    if missing:
        raise ValueError(f"Plan {plan!r} ages none of the capital columns {missing}.")
    year = int(uk_donor_aging_declaration()["to_period"])
    read = uk_donor_aging.engine_indices().read
    thresholds = {
        name: (path, float(read(path, year)))
        for name, path in UK_WAS_CAPITAL_THRESHOLDS.items()
    }
    return (
        {column: float(factors[column]) for column in UK_WAS_COUNTABLE_CAPITAL_COLUMNS},
        thresholds,
    )


def capital_threshold_receipt(
    draws: pd.DataFrame,
    *,
    factors: Mapping[str, float],
    thresholds: Mapping[str, tuple[str, float]],
    weights: Sequence[float] | np.ndarray,
    sources: Sequence[object] | np.ndarray,
) -> dict[str, object]:
    """Households whose drawn financial capital is above each cash threshold,
    as drawn and without the donor's aging.

    The capital is the sum of the columns in ``factors``: as drawn, and
    without the aging each column over the factor its donor column took, so
    the two differ by the aging of the drawn values alone, not of the
    predictors. For each threshold the receipt gives the weighted households
    above it each way and those that cross it (above it only as drawn), each
    with the band of distinct source households behind it, counted over every
    row the figure sums. The figures differ from one another by the
    households that sit between two of the cut points, as drawn or without
    aging, so where any such group rests on one or two source households,
    every weighted figure but an exact zero is withheld ("<3"). The unit is the
    recipient household, before the engine splits capital between benefit
    units.
    """

    rows = len(draws)
    weights = np.asarray(weights, dtype=float)
    source_ids = np.asarray(sources)
    if weights.shape != (rows,) or source_ids.shape != (rows,):
        raise ValueError(
            "The capital threshold receipt reads one weight and one source per "
            "draw row."
        )
    drawn = np.zeros(rows)
    unaged = np.zeros(rows)
    for column, factor in factors.items():
        if not np.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"{column!r} has factor {factor!r}; it must be positive.")
        values = (
            pd.to_numeric(draws[column], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        drawn += values
        unaged += values / float(factor)
    sides = {
        name: (drawn > float(value), unaged > float(value))
        for name, (_path, value) in thresholds.items()
    }
    # Each household's side of every cut point, as drawn and without aging.
    # Every figure is a sum over these groups, so differences between figures
    # can give back any one group.
    group = np.zeros(rows, dtype=np.int64)
    for bit, side in enumerate(side for pair in sides.values() for side in pair):
        group |= side.astype(np.int64) << bit
    small_group = any(
        0 < distinct_count(source_ids, group == code, weights) < UK_DISCLOSURE_FLOOR
        for code in np.unique(group[group != 0])
    )

    def figure(mask: np.ndarray) -> dict[str, object]:
        count = distinct_count(source_ids, mask, weights)
        weighted: float | str = float(weights[mask].sum())
        if count > 0 and (small_group or count < UK_DISCLOSURE_FLOOR):
            weighted = UK_WITHHELD
        return {"weighted": weighted, "support": support_band(count)}

    cells: dict[str, object] = {}
    for name, (path, value) in thresholds.items():
        above, before = sides[name]
        cells[name] = {
            "parameter": path,
            "value": float(value),
            "above": figure(above),
            "above_without_aging": figure(before),
            "crossing": figure(above & ~before),
        }
    return {
        "unit": "recipient household",
        "capital": list(factors),
        "factors": {column: float(factor) for column, factor in factors.items()},
        "withheld_for_a_small_group": bool(small_group),
        "thresholds": cells,
    }


@dataclass(frozen=True)
class UKWASWealthImputationResult:
    """WAS wealth draws plus the auditable fit-weight evidence."""

    draws: pd.DataFrame
    fit_weight_records: tuple[FitWeightRecord, ...]
    #: The per-segment RNG roots derived from the declared stage seed.
    segment_seeds: tuple[int, ...] = ()
    #: Each target's gate outcome, when the chain is not in-sample.
    gate_outcomes: Mapping[str, str] = field(default_factory=dict)
    #: The area home values on the segment-2 draw, where a localiser ran
    #: (microcosm#931); ``None`` otherwise.
    main_residence_localisation: UKAreaHomeValues | None = None


#: The chain's segments, each with its own model and child seed:
#: 1 land; 2 main residence (owner stratum); 3 the other property components;
#: 4 pension and share-like wealth; 5 the financial components, vehicles and
#: the student loan balance; 6 the main-residence mortgage (mortgaged
#: stratum); 7 the mortgages on other property; 8 consumer debt; then, each
#: from the holders of its column (``UK_WAS_HOLDER_STRATA``), 9 the directly
#: held fraction of the non-ISA share-like total, 10 the debt secured on other
#: residential property, 11 on non-residential property and 12 the buy-to-let
#: fraction of other residential property (microcosm#1521). Totals are
#: derived between segments from the components drawn so far. The appended
#: segments come last, so the first eight draw as they did before them, and
#: the twelfth leaves the first eleven as they were.
UK_WAS_CHAIN_SEGMENTS = 12


def was_wealth_segment_seeds(
    seed: int, segments: int = UK_WAS_CHAIN_SEGMENTS
) -> tuple[int, ...]:
    """Derive one independent RNG root per chain segment from the stage seed.

    :meth:`RegimeGatedQRF.start_chain` spawns its fit and draw streams from
    the model seed on every call, so one model reused across segments would
    restart the same streams each time and couple the k-th target of every
    segment (the same quantile and sign-gate uniforms per recipient). On the
    licensed donor that coupling collapsed P(shares > 0 | property_wealth = 0)
    to 0.011 against 0.055 observed; the production child seeds recover 0.039
    (hold-out receipt re-run with exactly this derivation). The declared stage
    seed stays the root and the children are deterministic; ``spawn`` is
    prefix-stable, so the first ``k`` seeds do not depend on ``segments``.
    """

    return tuple(
        int(child.generate_state(1, dtype=np.uint32)[0])
        for child in np.random.SeedSequence(int(seed)).spawn(int(segments))
    )


def impute_was_wealth(
    donor: pd.DataFrame,
    recipient_predictor_frame: pd.DataFrame,
    *,
    seed: int,
    n_estimators: int,
    record_ids: Sequence[object] | np.ndarray,
    segments: int = UK_WAS_CHAIN_SEGMENTS,
    gate_calibration: str = UK_DEFAULT_GATE_CALIBRATION,
    main_residence_localiser: Callable[[np.ndarray], UKAreaHomeValues] | None = None,
) -> UKWASWealthImputationResult:
    """Fit segmented checkpointed QRF chains and draw WAS wealth outputs.

    The targets of ``UK_WAS_STRATIFIED_TARGETS`` are fitted on the donors of
    their tenure stratum and drawn for the recipients of the same stratum
    only; every other recipient holds zero by rule. The totals of
    ``UK_WAS_DERIVED_TOTALS`` and ``net_financial_wealth`` are never drawn:
    each is computed from its drawn components, so the accounting identities
    the donor satisfies hold on every recipient.

    Every draw reads uniforms keyed on the recipient's own identity
    (``record_ids``, the household ids in recipient row order) and the target,
    never a positional stream: a household's draws move only when its own
    predictors do, whatever happens to the other recipients. A positional
    stream shifted every later household's draws whenever an engine change
    moved one household's net income and, through the high-value copies, the
    frame's length.

    ``segments`` runs only the first *k* chain segments (a test seam: each
    segment draws from its own child seed, so the earlier segments' draws are
    identical whether or not the later ones run). ``gate_calibration`` is the
    chain's declared :class:`~microcosm.fit.GateCalibration`; when it is not
    the in-sample gate, the result names each target's gate outcome.

    ``main_residence_localiser``, where given, is called with segment 2's
    draw of ``main_residence_value`` in recipient row order, after segment 2
    and before segment 3 (the area home values, microcosm#931): segments 3 to
    12 condition on the values it returns, the draw is kept as
    ``main_residence_value_rank_basis`` and the result carries what it
    returned. Segments 1 and 2 draw bit for bit as without it. Without one,
    the chain is as before.
    """

    from microcosm.fit import RegimeGatedQRF

    if not 1 <= int(segments) <= UK_WAS_CHAIN_SEGMENTS:
        raise ValueError(
            f"segments must be between 1 and {UK_WAS_CHAIN_SEGMENTS}, got {segments!r}."
        )
    for table, side in ((donor, "donor"), (recipient_predictor_frame, "recipient")):
        if UK_WAS_TENURE_CATEGORY_COLUMN not in table.columns:
            raise KeyError(
                f"WAS {side} table is missing {UK_WAS_TENURE_CATEGORY_COLUMN!r}."
            )
    ids = pd.Series(
        integer_record_keys(record_ids, label="WAS record_ids"),
        index=recipient_predictor_frame.index,
    )
    if len(ids) != len(recipient_predictor_frame) or ids.duplicated().any():
        raise ValueError(
            "WAS record_ids must name every recipient once, in recipient row order."
        )
    donor_category = donor[UK_WAS_TENURE_CATEGORY_COLUMN].astype(str).to_numpy()
    recipient_category = (
        recipient_predictor_frame[UK_WAS_TENURE_CATEGORY_COLUMN].astype(str).to_numpy()
    )

    donor_encoded, recipient_encoded, encoded_predictors = encode_qrf_predictor_pair(
        donor, recipient_predictor_frame
    )
    # The tenure rule on the donor's conditioning copies: a later target is
    # fitted on values the recipients can hold. The main-residence mortgage is
    # zero off the mortgaged tenure on the pinned tab already; the mortgages
    # on other property are carried on every tenure.
    for target, categories in UK_WAS_STRATIFIED_TARGETS.items():
        donor_encoded.loc[~np.isin(donor_category, categories), target] = 0.0
    segment_seeds = was_wealth_segment_seeds(seed)
    segment_models = iter(
        RegimeGatedQRF(
            n_estimators=n_estimators,
            seed=segment_seed,
            gate_calibration=gate_calibration,
        )
        for segment_seed in segment_seeds
    )
    raw = pd.DataFrame(index=recipient_encoded.index)
    fit_records: list[FitWeightRecord] = []
    outcomes: dict[str, str] = {}

    def run_segment(
        base_predictors: Sequence[str],
        targets: Sequence[str],
        *,
        stratum: Sequence[str] | None = None,
        holders: str | None = None,
    ) -> None:
        model = next(segment_models)
        if stratum is not None:
            donor_rows = donor_encoded.loc[np.isin(donor_category, stratum)]
            recipient_rows = recipient_encoded.loc[np.isin(recipient_category, stratum)]
            if donor_rows.empty:
                raise ValueError(
                    f"WAS donor has no household in the tenure stratum "
                    f"{list(stratum)} that {list(targets)} is fitted on."
                )
        elif holders is not None:
            donor_rows = donor_encoded.loc[
                pd.to_numeric(donor_encoded[holders], errors="coerce").to_numpy() > 0.0
            ]
            recipient_rows = recipient_encoded.loc[raw[holders].to_numpy() > 0.0]
            if donor_rows.empty:
                raise ValueError(
                    f"WAS donor has no household holding {holders!r} that "
                    f"{list(targets)} is fitted on."
                )
        else:
            donor_rows, recipient_rows = donor_encoded, recipient_encoded
        state = model.start_chain(
            donor_rows,
            list(base_predictors),
            list(targets),
            weights="weight",
        )
        segment_raw = pd.DataFrame(index=recipient_rows.index)
        recipient_base = recipient_rows.loc[:, list(base_predictors)]
        for target in targets:
            raw[target] = 0.0
            if recipient_rows.empty:
                # No recipient holds the target: nothing is fitted, and the
                # audit still records the weight kind the chain resolved.
                fit_records.append(
                    FitWeightRecord(
                        f"{UK_WAS_WEALTH_FIT_NAME}:{target}", state.weight_kind
                    )
                )
                continue
            keys = ids.loc[recipient_rows.index].to_numpy()
            salt = f"{UK_WAS_WEALTH_FIT_NAME}:{target}"
            result = model.fit_draw_next(
                donor_rows,
                recipient_base,
                segment_raw,
                state=state,
                weights="weight",
                quantiles=stable_identity_uniforms(keys, seed=seed, salt=salt),
                sign_uniforms=stable_identity_uniforms(
                    keys, seed=seed, salt=f"{salt}:sign"
                ),
            )
            fit_records.append(
                FitWeightRecord(
                    f"{UK_WAS_WEALTH_FIT_NAME}:{target}", result.weight_kind
                )
            )
            if gate_calibration != UK_DEFAULT_GATE_CALIBRATION:
                outcomes.update(gate_outcomes(UK_WAS_WEALTH_FIT_NAME, result.fitted))
            segment_raw[target] = result.raw_draw
            raw.loc[recipient_rows.index, target] = np.asarray(
                result.raw_draw, dtype=float
            )
            state = result.state

    def derive_total(total: str) -> None:
        raw[total] = raw.loc[:, list(UK_WAS_DERIVED_TOTALS[total])].sum(axis=1)

    base = encoded_predictors
    run_segment(base, ("owned_land",))
    if segments == 1:
        return _partial_result(raw, fit_records, segment_seeds, outcomes)
    recipient_encoded["owned_land"] = raw["owned_land"]
    run_segment(
        (*base, "owned_land"),
        ("main_residence_value",),
        stratum=UK_WAS_STRATIFIED_TARGETS["main_residence_value"],
    )
    localisation: UKAreaHomeValues | None = None
    if main_residence_localiser is not None:
        drawn = raw["main_residence_value"].to_numpy(dtype=float, copy=True)
        localisation = main_residence_localiser(drawn)
        if not isinstance(
            localisation, UKAreaHomeValues
        ) or localisation.value.shape != (len(raw),):
            raise ValueError(
                "The main residence localiser returns one value per recipient, "
                "in recipient row order."
            )
        raw[RANK_BASIS_COLUMN] = drawn
        raw[SLICE_POINT_COLUMN] = np.asarray(localisation.slice_point, dtype=float)
        raw["main_residence_value"] = np.asarray(localisation.value, dtype=float)
    if segments == 2:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    recipient_encoded["main_residence_value"] = raw["main_residence_value"]
    run_segment(
        (*base, "owned_land", "main_residence_value"),
        (
            "other_residential_property_value",
            "non_residential_property_value",
            UK_WAS_OTHER_PROPERTY_COLUMN,
        ),
    )
    derive_total("property_wealth")
    if segments == 3:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    donor_encoded["corporate_wealth"] = donor_encoded["corporate_wealth"].astype(float)
    donor_encoded["private_pension_wealth"] = donor_encoded[
        "private_pension_wealth"
    ].astype(float)
    recipient_encoded["property_wealth"] = raw["property_wealth"]
    # Private pension wealth is drawn first in the position the old folded
    # corporate_wealth (84.7% pension by donor mass) occupied; the share-like
    # components condition on it, and the fold into corporate_wealth follows.
    run_segment(
        (*base, "owned_land", "property_wealth"),
        (
            "private_pension_wealth",
            "corporate_wealth_excl_isa",
            "stocks_and_shares_isa",
        ),
    )
    derive_total("corporate_wealth")
    if segments == 4:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    recipient_encoded["private_pension_wealth"] = raw["private_pension_wealth"]
    recipient_encoded["corporate_wealth"] = raw["corporate_wealth"]
    # Downstream targets condition on both components, carrying the
    # information the old folded corporate_wealth supplied as one column.
    run_segment(
        (
            *base,
            "owned_land",
            "property_wealth",
            "private_pension_wealth",
            "corporate_wealth",
        ),
        (
            "savings",
            "cash_isa",
            UK_WAS_OTHER_FINANCIAL_COLUMN,
            "num_vehicles",
            "student_loan_balance",
        ),
    )
    derive_total("gross_financial_wealth")
    if segments == 5:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    prior_outputs = tuple(
        column
        for column in UK_WAS_WEALTH_OUTPUT_COLUMNS
        if column not in (*UK_WAS_DEBT_OUTPUT_COLUMNS, "net_financial_wealth")
    )
    for output in prior_outputs:
        recipient_encoded[output] = raw[output]
    run_segment(
        (*base, *prior_outputs),
        ("main_residence_mortgage",),
        stratum=UK_WAS_STRATIFIED_TARGETS["main_residence_mortgage"],
    )
    if segments == 6:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    recipient_encoded["main_residence_mortgage"] = raw["main_residence_mortgage"]
    # The mortgages on other property are held on every tenure (an outright
    # owner's or a renter's buy-to-let), so they are drawn without a stratum
    # and conditioned on the property the chain already placed.
    run_segment(
        (*base, *prior_outputs, "main_residence_mortgage"),
        (UK_WAS_OTHER_MORTGAGE_COLUMN,),
    )
    derive_total("mortgage_debt")
    if segments == 7:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    recipient_encoded["mortgage_debt"] = raw["mortgage_debt"]
    run_segment((*base, *prior_outputs, "mortgage_debt"), ("consumer_debt",))
    raw["net_financial_wealth"] = derived_net_financial_wealth(raw)
    if segments == 8:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    # The appended draws (microcosm#1095): each from the holders of its column
    # only, conditioned on everything the chain drew; nothing before them
    # reads them.
    for column in (
        "corporate_wealth_excl_isa",
        UK_WAS_OTHER_MORTGAGE_COLUMN,
        "consumer_debt",
    ):
        recipient_encoded[column] = raw[column]
    donor_encoded["corporate_wealth_excl_isa"] = donor_encoded[
        "corporate_wealth_excl_isa"
    ].astype(float)
    run_segment(
        (*base, *prior_outputs, "corporate_wealth_excl_isa"),
        (UK_WAS_DIRECT_SHARE_FRACTION_COLUMN,),
        holders=UK_WAS_HOLDER_STRATA[UK_WAS_DIRECT_SHARE_FRACTION_COLUMN],
    )
    if segments == 9:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    debt_predictors = (
        *base,
        *prior_outputs,
        "main_residence_mortgage",
        UK_WAS_OTHER_MORTGAGE_COLUMN,
        "consumer_debt",
    )
    residential, non_residential = UK_WAS_PROPERTY_SECURED_DEBT
    run_segment(
        debt_predictors,
        (residential,),
        holders=UK_WAS_HOLDER_STRATA[residential],
    )
    if segments == 10:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    recipient_encoded[residential] = raw[residential]
    run_segment(
        (*debt_predictors, residential),
        (non_residential,),
        holders=UK_WAS_HOLDER_STRATA[non_residential],
    )
    if segments == 11:
        return _partial_result(raw, fit_records, segment_seeds, outcomes, localisation)
    # The buy-to-let fraction of other residential property (microcosm#1521),
    # last so that no earlier draw moves: from the holders of other
    # residential property, conditioned on everything the chain drew.
    recipient_encoded[non_residential] = raw[non_residential]
    run_segment(
        (*debt_predictors, residential, non_residential),
        (UK_WAS_BUY_TO_LET_FRACTION_COLUMN,),
        holders=UK_WAS_HOLDER_STRATA[UK_WAS_BUY_TO_LET_FRACTION_COLUMN],
    )
    return UKWASWealthImputationResult(
        draws=raw.loc[
            :,
            (
                *UK_WAS_WEALTH_OUTPUT_COLUMNS,
                *UK_WAS_DRAWN_ONLY_COLUMNS,
                *UK_WAS_APPENDED_DRAWN_COLUMNS,
                *(
                    (RANK_BASIS_COLUMN, SLICE_POINT_COLUMN)
                    if localisation is not None
                    else ()
                ),
            ),
        ],
        fit_weight_records=tuple(fit_records),
        segment_seeds=segment_seeds,
        gate_outcomes=outcomes,
        main_residence_localisation=localisation,
    )


#: Drawn components the stage does not emit, kept beside the outputs so the
#: totals can be re-derived after the donor-range cap.
UK_WAS_DRAWN_ONLY_COLUMNS = (
    "corporate_wealth_excl_isa",
    "main_residence_mortgage",
    *UK_WAS_INTERNAL_COMPONENT_COLUMNS,
)
#: The appended segments' draws, from which the split and the secured debts
#: are written on the final totals (:func:`write_share_split_and_secured_debt`).
UK_WAS_APPENDED_DRAWN_COLUMNS = tuple(UK_WAS_HOLDER_STRATA)


def derived_net_financial_wealth(draws: pd.DataFrame) -> pd.Series:
    """Gross financial wealth less the financial liabilities."""

    liabilities = sum(
        draws[column].clip(lower=0.0) for column in UK_WAS_NET_FINANCIAL_LIABILITIES
    )
    return draws["gross_financial_wealth"] - liabilities


def _partial_result(
    raw: pd.DataFrame,
    fit_records: list[FitWeightRecord],
    segment_seeds: tuple[int, ...],
    outcomes: Mapping[str, str] | None = None,
    localisation: UKAreaHomeValues | None = None,
) -> UKWASWealthImputationResult:
    produced = [
        column
        for column in (
            *UK_WAS_WEALTH_OUTPUT_COLUMNS,
            *UK_WAS_DRAWN_ONLY_COLUMNS,
            *UK_WAS_APPENDED_DRAWN_COLUMNS,
            RANK_BASIS_COLUMN,
            SLICE_POINT_COLUMN,
        )
        if column in raw
    ]
    return UKWASWealthImputationResult(
        draws=raw.loc[:, produced],
        fit_weight_records=tuple(fit_records),
        segment_seeds=segment_seeds,
        gate_outcomes=dict(outcomes or {}),
        main_residence_localisation=localisation,
    )


#: Components a derived total gives up, in order, when the sum of donor-valued
#: draws leaves the donor's range for the total. The remainder goes first; the
#: main residence and the share-like total are never reduced (each is within
#: its own donor range, which the total's range contains).
_UK_WAS_TOTAL_CAP_ORDER: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "property_wealth": (
            UK_WAS_OTHER_PROPERTY_COLUMN,
            "non_residential_property_value",
            "other_residential_property_value",
            "owned_land",
        ),
        "corporate_wealth": ("corporate_wealth_excl_isa", "stocks_and_shares_isa"),
        "gross_financial_wealth": (
            UK_WAS_OTHER_FINANCIAL_COLUMN,
            "cash_isa",
            "savings",
        ),
        "mortgage_debt": (UK_WAS_OTHER_MORTGAGE_COLUMN, "main_residence_mortgage"),
    }
)


def cap_derived_totals_to_donor_range(
    draws: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    localised: Sequence[bool] | np.ndarray | None = None,
    sources: Sequence[object] | np.ndarray | None = None,
    counted: Sequence[bool] | np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, int | str]]:
    """Keep every derived total inside the donor's range without breaking it.

    A total's excess over the donor's largest is taken out of its components
    in the declared order and the total recomputed, so the identity survives.
    On the ``localised`` rows (none by default) the largest property total is
    raised by the main residence's excess over the donor's largest, so that
    excess never takes other property away (microcosm#931); other property
    past the donor's room is still taken. Returns the draws and, per total,
    the distinct true sources (``sources``; by default each row is its own)
    adjusted among the ``counted`` rows, in ``receipt_counts.extreme_count``
    bands (C-40). It counts every record it adjusted, rows of zero weight
    included, as a count of records picked out by an extreme value.
    """

    capped = draws.copy()
    rows = len(capped)
    localised_rows = (
        np.zeros(rows, dtype=bool)
        if localised is None
        else np.asarray(localised, dtype=bool)
    )
    source_ids = np.arange(rows) if sources is None else np.asarray(sources)
    counted_rows = (
        np.ones(rows, dtype=bool)
        if counted is None
        else np.asarray(counted, dtype=bool)
    )
    if (
        localised_rows.shape != (rows,)
        or source_ids.shape != (rows,)
        or counted_rows.shape != (rows,)
    ):
        raise ValueError(
            "The WAS donor-range cap reads one localised flag, one source and one "
            "counted flag per draw row."
        )
    fired: dict[str, int | str] = {}

    def adjusted(mask: np.ndarray) -> int | str:
        return extreme_count(distinct_count(source_ids, mask & counted_rows))

    # A localised main residence's excess over the donor's largest, which its
    # row's property total may carry above the donor's largest total. Without
    # a localised row every largest total is the donor's scalar, as before.
    main_residence_excess: pd.Series | None = None
    if localised_rows.any():
        main_residence_maximum = float(
            pd.to_numeric(donor["main_residence_value"], errors="coerce").max()
        )
        main_residence_excess = (
            (
                pd.to_numeric(capped["main_residence_value"], errors="coerce")
                - main_residence_maximum
            )
            .clip(lower=0.0)
            .fillna(0.0)
            .where(localised_rows, 0.0)
        )

    def largest(total: str) -> float | pd.Series:
        maximum = float(pd.to_numeric(donor[total], errors="coerce").max())
        if total == "property_wealth" and main_residence_excess is not None:
            return maximum + main_residence_excess
        return maximum

    def reduce(total: str, excess: pd.Series) -> None:
        remaining = excess.clip(lower=0.0)
        for component in _UK_WAS_TOTAL_CAP_ORDER[total]:
            take = np.minimum(remaining, capped[component].clip(lower=0.0))
            capped[component] = capped[component] - take
            remaining = remaining - take
        recomputed = capped.loc[:, list(UK_WAS_DERIVED_TOTALS[total])].sum(axis=1)
        # The reduced components sum back to the maximum up to float
        # rounding; a sum a few ulp above it would be clipped as a real
        # excess by the support clip, so it lands on the maximum exactly
        # (inside the identity tolerance).
        maximum = largest(total)
        capped[total] = np.where(
            (recomputed > maximum) & (recomputed - maximum <= 1e-6),
            maximum,
            recomputed,
        )

    for total, components in UK_WAS_DERIVED_TOTALS.items():
        # Recomputed first: a reduced share-like total moves gross financial
        # wealth with it.
        capped[total] = capped.loc[:, list(components)].sum(axis=1)
        excess = capped[total] - largest(total)
        above = (excess > 0).to_numpy(dtype=bool)
        fired[f"{total}_capped_rows"] = adjusted(above)
        if above.any():
            reduce(total, excess)
    net = pd.to_numeric(donor["net_financial_wealth"], errors="coerce")
    capped["net_financial_wealth"] = derived_net_financial_wealth(capped)
    above = capped["net_financial_wealth"] - float(net.max())
    high = (above > 0).to_numpy(dtype=bool)
    fired["net_financial_wealth_capped_high_rows"] = adjusted(high)
    if high.any():
        reduce("gross_financial_wealth", above)
        capped["net_financial_wealth"] = derived_net_financial_wealth(capped)
    below = float(net.min()) - capped["net_financial_wealth"]
    low = (below > 0).to_numpy(dtype=bool)
    fired["net_financial_wealth_capped_low_rows"] = adjusted(low)
    if low.any():
        remaining = below.clip(lower=0.0)
        for liability in UK_WAS_NET_FINANCIAL_LIABILITIES:
            take = np.minimum(remaining, capped[liability].clip(lower=0.0))
            capped[liability] = capped[liability] - take
            remaining = remaining - take
        capped["net_financial_wealth"] = derived_net_financial_wealth(capped)
    return capped, fired


def wealth_identity_violations(table: pd.DataFrame) -> dict[str, int]:
    """Rows on which a total departs from its components, by identity."""

    tolerance = UK_WAS_IDENTITY_TOLERANCE_GBP
    violations: dict[str, int] = {}
    for total, components in UK_WAS_DERIVED_TOTALS.items():
        available = [column for column in components if column in table.columns]
        if len(available) == len(components):
            gap = table[total] - table.loc[:, available].sum(axis=1)
            violations[f"{total}_violation_rows"] = int((gap.abs() > tolerance).sum())
        else:
            # The emitted frame carries no remainder column: the total must
            # still cover the components it does carry.
            gap = table[total] - table.loc[:, available].sum(axis=1)
            violations[f"{total}_below_components_rows"] = int((gap < -tolerance).sum())
    gap = table["net_financial_wealth"] - derived_net_financial_wealth(table)
    violations["net_financial_wealth_violation_rows"] = int(
        (gap.abs() > tolerance).sum()
    )
    if set(UK_WAS_SHARE_SPLIT_COLUMNS) <= set(table.columns):
        # The split and the ISA are corporate_wealth (microcosm#1095).
        gap = table["corporate_wealth"] - table.loc[
            :, [*UK_WAS_SHARE_SPLIT_COLUMNS, "stocks_and_shares_isa"]
        ].sum(axis=1)
        violations["share_split_violation_rows"] = int((gap.abs() > tolerance).sum())
    if set(UK_WAS_PROPERTY_SECURED_DEBT) <= set(table.columns):
        # Each debt sits on a held asset, and together they are within the
        # mortgages on other property where the table carries them.
        off = pd.Series(False, index=table.index)
        for debt, asset in UK_WAS_PROPERTY_SECURED_DEBT.items():
            off |= (table[debt] > 0.0) & (table[asset] <= 0.0)
        off |= (table.loc[:, list(UK_WAS_PROPERTY_SECURED_DEBT)] < 0.0).any(axis=1)
        if UK_WAS_SECURED_DEBT_WITHIN in table.columns:
            off |= (
                table.loc[:, list(UK_WAS_PROPERTY_SECURED_DEBT)].sum(axis=1)
                - table[UK_WAS_SECURED_DEBT_WITHIN]
                > tolerance
            )
        violations["secured_debt_violation_rows"] = int(off.sum())
    if {UK_WAS_BUY_TO_LET_COLUMN, UK_WAS_BUY_TO_LET_OF_COLUMN} <= set(table.columns):
        # The buy-to-let part lies in [0, other residential property], exactly:
        # it is written as a fraction of it (microcosm#1521).
        part = table[UK_WAS_BUY_TO_LET_COLUMN]
        violations["buy_to_let_violation_rows"] = int(
            ((part < 0.0) | (part > table[UK_WAS_BUY_TO_LET_OF_COLUMN])).sum()
        )
    return violations


def write_share_split_and_secured_debt(
    draws: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Write the share split and the secured debts on the final draws.

    The split takes the drawn directly held fraction of the final non-ISA
    share-like total (``corporate_wealth`` less ``stocks_and_shares_isa``,
    floored at zero; ``UK_WAS_UNDRAWN_DIRECT_SHARE_FRACTION`` where the chain
    drew none), so the two and the ISA sum to ``corporate_wealth``. Each
    secured debt is zero where the final value of its asset is zero, and the
    two are scaled down together where they pass ``other_mortgage``. Run after
    the donor-range cap and the support clip, which may move the totals and the
    assets these are written on. Returns the draws with the four outputs and
    the rows each rule touched.
    """

    out = draws.copy()
    non_isa = (
        pd.to_numeric(out["corporate_wealth"], errors="coerce")
        - pd.to_numeric(out["stocks_and_shares_isa"], errors="coerce")
    ).clip(lower=0.0)
    drawn = pd.to_numeric(out[UK_WAS_DIRECT_SHARE_FRACTION_COLUMN], errors="coerce")
    held = pd.to_numeric(out["corporate_wealth_excl_isa"], errors="coerce") > 0.0
    undrawn = (non_isa > 0.0) & ~held
    fraction = drawn.where(held, UK_WAS_UNDRAWN_DIRECT_SHARE_FRACTION).clip(0.0, 1.0)
    out[UK_WAS_DIRECT_SHARES_COLUMN] = fraction * non_isa
    out[UK_WAS_TRUSTS_COLUMN] = non_isa - out[UK_WAS_DIRECT_SHARES_COLUMN]
    zeroed = 0
    for debt, asset in UK_WAS_PROPERTY_SECURED_DEBT.items():
        value = pd.to_numeric(out[debt], errors="coerce").clip(lower=0.0)
        without = (pd.to_numeric(out[asset], errors="coerce") <= 0.0) & (value > 0.0)
        zeroed += int(without.sum())
        out[debt] = value.where(~without, 0.0)
    debts = list(UK_WAS_PROPERTY_SECURED_DEBT)
    total = out[debts].sum(axis=1)
    within = pd.to_numeric(out[UK_WAS_SECURED_DEBT_WITHIN], errors="coerce").clip(
        lower=0.0
    )
    above = total > within
    scale = (within / total.where(above, 1.0)).where(above, 1.0)
    for debt in debts:
        out[debt] = out[debt] * scale
    return out, {
        "share_split_undrawn_fraction_rows": int(undrawn.sum()),
        "secured_debt_zeroed_without_asset_rows": zeroed,
        f"secured_debt_scaled_to_{UK_WAS_SECURED_DEBT_WITHIN}_rows": int(above.sum()),
    }


def write_buy_to_let_split(
    draws: pd.DataFrame,
    *,
    drawn: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Write the buy-to-let part of other residential property on the final draws.

    The part is the drawn buy-to-let fraction, clipped to [0, 1], of the final
    ``other_residential_property_value`` floored at zero, so it is never below
    zero or above the total (microcosm#1521). ``drawn`` marks, in row order,
    the households the chain drew the fraction for: those holding other
    residential property in its own draw, before the donor-range cap and the
    support clip. A household outside them whose final total is positive takes
    ``UK_WAS_UNDRAWN_BUY_TO_LET_FRACTION``. Run after the cap and the clip,
    which may move the total. Returns the draws with the part and the rows the
    undrawn rule touched.
    """

    held = np.asarray(drawn, dtype=bool)
    if held.shape != (len(draws),):
        raise ValueError(
            "The buy-to-let draw marks name every household once, in row order."
        )
    out = draws.copy()
    held_rows = pd.Series(held, index=out.index)
    total = pd.to_numeric(out[UK_WAS_BUY_TO_LET_OF_COLUMN], errors="coerce").clip(
        lower=0.0
    )
    fraction = (
        pd.to_numeric(out[UK_WAS_BUY_TO_LET_FRACTION_COLUMN], errors="coerce")
        .where(held_rows, UK_WAS_UNDRAWN_BUY_TO_LET_FRACTION)
        .clip(0.0, 1.0)
    )
    undrawn = (total > 0.0) & ~held_rows
    out[UK_WAS_BUY_TO_LET_COLUMN] = fraction * total
    return out, {"buy_to_let_undrawn_fraction_rows": int(undrawn.sum())}


def encode_qrf_predictor_pair(
    donor: pd.DataFrame,
    recipient: pd.DataFrame,
    *,
    predictors: Sequence[str] = UK_WAS_WEALTH_PREDICTORS,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    """One-hot the region predictor jointly across donor and recipient.

    Mirrors the SPI stage's paired dummy encoding and the incumbent's
    dummy-encoded region. Donor rows with an unmapped region code (the
    incumbent's absent GOR code 3) become all-zero dummy rows. The tenure
    category is a label for the strata, not a number, and is left out of the
    encoded tables; its one-hot flags enter as 0/1 floats.
    """

    numeric_predictors = tuple(
        predictor for predictor in predictors if predictor != "region"
    )
    combined_region = pd.concat(
        [
            donor["region"].reset_index(drop=True),
            recipient["region"].reset_index(drop=True),
        ],
        ignore_index=True,
    )
    dummies = pd.get_dummies(combined_region, prefix="region", dtype=float)
    dummies = dummies.reindex(sorted(dummies.columns), axis=1)

    def _encode(table: pd.DataFrame, block: pd.DataFrame) -> pd.DataFrame:
        encoded = table.drop(
            columns=["region", UK_WAS_TENURE_CATEGORY_COLUMN], errors="ignore"
        ).copy()
        for column in ("is_renting", *UK_WAS_TENURE_PREDICTORS):
            if column in encoded.columns:
                encoded[column] = encoded[column].astype(bool).astype(float)
        for column in encoded.columns:
            if column == "weight":
                continue
            encoded[column] = pd.to_numeric(encoded[column], errors="coerce").fillna(
                0.0
            )
        block = block.copy()
        block.index = encoded.index
        return pd.concat([encoded, block], axis=1)

    donor_encoded = _encode(donor, dummies.iloc[: len(donor)])
    recipient_encoded = _encode(recipient, dummies.iloc[len(donor) :])
    return (
        donor_encoded,
        recipient_encoded,
        (*numeric_predictors, *tuple(dummies.columns)),
    )


def _weighted_share(mask: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    return float(weights[mask].sum() / total) if total > 0.0 else 0.0


#: Housing columns whose share of positive values the receipt reports by
#: tenure on both sides.
UK_WAS_TENURE_RECEIPT_COLUMNS = (
    "main_residence_value",
    "main_residence_mortgage",
    UK_WAS_OTHER_MORTGAGE_COLUMN,
    "mortgage_debt",
    "property_wealth",
    "other_residential_property_value",
)


def tenure_coherence_receipt(
    *,
    donor: pd.DataFrame,
    recipient_category: pd.Series,
    recipient_draws: pd.DataFrame,
    recipient_weights: Sequence[float],
) -> dict[str, object]:
    """Tenure coherence of the housing columns, donor against recipient.

    The first two counts are the structural zeros the stage-health gate
    requires: no main-residence mortgage off a mortgaged tenure and no
    main-residence value off an owner tenure. The rest compares the recipient
    frame with the donor at each side's own weights, and records the mortgage
    mass held off the mortgaged tenure on each side (the mortgages on other
    property, which the chain carries on every tenure since the review of
    #1089; on the donor, TotMortR8 and OthMortR8_sum are read for that record
    only).
    """

    donor_category = donor[UK_WAS_TENURE_CATEGORY_COLUMN].astype(str).to_numpy()
    donor_weights = pd.to_numeric(donor["weight"], errors="coerce").to_numpy(float)
    category = np.asarray(recipient_category.astype(str))
    weights = np.asarray(recipient_weights, dtype=float)
    owner = np.isin(category, UK_OWNER_TENURE_CATEGORIES)
    mortgaged = category == UK_TENURE_OWNED_WITH_MORTGAGE
    donor_owner = np.isin(donor_category, UK_OWNER_TENURE_CATEGORIES)
    donor_mortgaged = donor_category == UK_TENURE_OWNED_WITH_MORTGAGE

    def values(table: pd.DataFrame, column: str) -> np.ndarray:
        return pd.to_numeric(table[column], errors="coerce").fillna(0.0).to_numpy(float)

    main = values(recipient_draws, "main_residence_value")
    debt = values(recipient_draws, "main_residence_mortgage")
    total_debt = values(recipient_draws, "mortgage_debt")
    donor_main = values(donor, "main_residence_value")
    donor_debt = values(donor, "main_residence_mortgage")
    donor_total_debt = values(donor, "mortgage_debt")
    donor_debt_mass = float((donor_total_debt * donor_weights).sum())
    donor_off_tenure = float((donor_total_debt * donor_weights)[~donor_mortgaged].sum())
    off_tenure = float((total_debt * weights)[~mortgaged].sum())
    positive_share: dict[str, dict[str, dict[str, float]]] = {}
    for column in UK_WAS_TENURE_RECEIPT_COLUMNS:
        recipient_positive = values(recipient_draws, column) > 0.0
        donor_positive = values(donor, column) > 0.0
        positive_share[column] = {
            tenure: {
                "donor": _weighted_share(
                    donor_positive[donor_category == tenure],
                    donor_weights[donor_category == tenure],
                ),
                "recipient": _weighted_share(
                    recipient_positive[category == tenure],
                    weights[category == tenure],
                ),
            }
            for tenure in UK_TENURE_CATEGORIES
        }
    return {
        "main_residence_mortgage_off_mortgaged_tenure_rows": int(
            ((debt > 0.0) & ~mortgaged).sum()
        ),
        # Carried, not a defect: the mortgages on other property that
        # households off the mortgaged tenure hold.
        "mortgage_debt_rows_off_mortgaged_tenure": int(
            ((total_debt > 0.0) & ~mortgaged).sum()
        ),
        "mortgage_debt_mass_off_mortgaged_tenure": off_tenure,
        "main_residence_value_off_owner_tenure_rows": int(
            ((main > 0.0) & ~owner).sum()
        ),
        "owner_rows": int(owner.sum()),
        "owner_rows_without_main_residence_value": int(((main <= 0.0) & owner).sum()),
        "owner_share_without_main_residence_value": _weighted_share(
            main[owner] <= 0.0, weights[owner]
        ),
        "donor_owner_share_without_main_residence_value": _weighted_share(
            donor_main[donor_owner] <= 0.0, donor_weights[donor_owner]
        ),
        "mortgaged_share_without_main_residence_mortgage": _weighted_share(
            debt[mortgaged] <= 0.0, weights[mortgaged]
        ),
        "donor_mortgaged_share_without_main_residence_mortgage": _weighted_share(
            donor_debt[donor_mortgaged] <= 0.0, donor_weights[donor_mortgaged]
        ),
        # The main-residence mortgage against the main-residence value, read
        # before the regional property uprating, which moves the value and
        # leaves the debt alone.
        "mortgaged_share_debt_above_main_residence_value": _weighted_share(
            debt[mortgaged] > main[mortgaged], weights[mortgaged]
        ),
        "donor_mortgaged_share_debt_above_main_residence_value": _weighted_share(
            donor_debt[donor_mortgaged] > donor_main[donor_mortgaged],
            donor_weights[donor_mortgaged],
        ),
        "donor_mortgage_debt_mass": donor_debt_mass,
        "donor_mortgage_debt_mass_off_mortgaged_tenure": donor_off_tenure,
        "donor_mortgage_debt_share_off_mortgaged_tenure": (
            donor_off_tenure / donor_debt_mass if donor_debt_mass > 0.0 else 0.0
        ),
        "donor_other_property_mortgage_mass_off_mortgaged_tenure": float(
            (values(donor, "other_property_mortgage").clip(min=0.0) * donor_weights)[
                ~donor_mortgaged
            ].sum()
        ),
        "donor_main_residence_mortgage_mass_off_mortgaged_tenure": float(
            (values(donor, "main_residence_mortgage").clip(min=0.0) * donor_weights)[
                ~donor_mortgaged
            ].sum()
        ),
        "donor_unclassified_tenure_rows": int(
            donor["tenure_code_unclassified"].astype(bool).sum()
        ),
        "donor_rows_by_tenure": {
            tenure: int((donor_category == tenure).sum())
            for tenure in UK_TENURE_CATEGORIES
        },
        "recipient_rows_by_tenure": {
            tenure: int((category == tenure).sum()) for tenure in UK_TENURE_CATEGORIES
        },
        "positive_share_by_tenure": positive_share,
    }


def support_clip_to_donor(
    draws: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    exempt: set[str] | frozenset[str] | None = None,
    clone_count: int = 1,
) -> UKSupportClipResult:
    """Clip output draws to donor-realized support.

    ``exempt`` names the columns the stage's support clip declares exempt:
    the main residence and the property total, where the stage declares the
    area home values, whose localised homes can pass the donor's range
    (``area_home_values.support_clip_exemptions``, microcosm#931); none
    otherwise. ``clone_count`` is the frame's geographic clone count, which
    the receipt carries for the support-clip check (microcosm#931).
    """

    return support_clip_to_donor_with_receipt(
        draws,
        donor,
        columns=UK_WAS_WEALTH_OUTPUT_COLUMNS,
        stage=UK_WAS_WEALTH_STAGE_NAME,
        exempt=set(exempt or ()),
        clone_count=clone_count,
    )


def allocate_student_loan_balance_to_people(
    *,
    household_balances: pd.Series,
    household_ids: Sequence[object],
    person: pd.DataFrame,
) -> np.ndarray:
    """Allocate household student-loan balances to plausible holders by id."""

    balances_by_household = pd.Series(
        np.asarray(household_balances, dtype=float),
        index=pd.Index(household_ids),
    )
    allocated = np.zeros(len(person), dtype=float)
    if len(person) == 0:
        return allocated
    group_indices = person.groupby("person_household_id", sort=False).indices
    age = _numeric_person(person, "age", 0.0)
    repayments = _numeric_person(person, "student_loan_repayments", 0.0)
    student_loans = _numeric_person(person, "student_loans", 0.0)
    highest_education = _string_person(person, "highest_education", "UPPER_SECONDARY")
    current_education = _string_person(person, "current_education", "NOT_IN_EDUCATION")
    for household_id, household_balance in balances_by_household.items():
        if household_balance <= 0 or household_id not in group_indices:
            continue
        idx = np.asarray(group_indices[household_id], dtype=int)
        tier_masks = (
            repayments[idx] > 0,
            student_loans[idx] > 0,
            highest_education[idx] == "TERTIARY",
            current_education[idx] == "TERTIARY",
            (age[idx] >= 18) & (age[idx] <= 55),
            np.ones(len(idx), dtype=bool),
        )
        selected_mask = next(mask for mask in tier_masks if mask.any())
        selected = idx[selected_mask]
        if tier_masks[0].any() and repayments[idx][tier_masks[0]].sum() > 0:
            repayers = idx[tier_masks[0]]
            weights = repayments[repayers]
            allocated[repayers] += household_balance * weights / weights.sum()
        else:
            allocated[selected] += household_balance / len(selected)
    return allocated


def donor_realized_ranges(donor: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Return exact donor min/max ranges for synthetic receipts and tests."""

    ranges: dict[str, tuple[float, float]] = {}
    for column in UK_WAS_WEALTH_OUTPUT_COLUMNS:
        values = pd.to_numeric(donor[column], errors="coerce")
        finite = values[np.isfinite(values)]
        if not finite.empty:
            ranges[column] = (float(finite.min()), float(finite.max()))
    return ranges


def _numeric_person(person: pd.DataFrame, column: str, default: float) -> np.ndarray:
    values = (
        person[column] if column in person else pd.Series(default, index=person.index)
    )
    return pd.to_numeric(values, errors="coerce").fillna(default).to_numpy(dtype=float)


def _string_person(person: pd.DataFrame, column: str, default: str) -> np.ndarray:
    values = (
        person[column] if column in person else pd.Series(default, index=person.index)
    )
    return values.fillna(default).map(_enum_name).astype(str).to_numpy()


def _donor_artifact(stage: SourceStageSpec) -> Mapping[str, Any]:
    for artifact in stage.artifacts:
        if artifact.get("role") == "was_qrf_donor":
            return artifact
    raise ValueError(
        "was_wealth stage declares no was_qrf_donor artifact; refusing to read "
        "an unpinned WAS tab."
    )


def _assert_chain_declaration(stage: SourceStageSpec) -> None:
    """Refuse a declaration that drifts from what the run uses.

    The chain's strata, predictors, derived totals and appended draws, the
    engine reads and the donor columns the cleaning step names must all be the
    runtime's.
    """

    operation = next(
        op for op in stage.operations if op.kind == "fit_weighted_qrf_chain"
    )
    declared_strata = {
        str(target): tuple(categories)
        for target, categories in dict(
            operation.parameters.get("stratified_targets", {})
        ).items()
    }
    if declared_strata != dict(UK_WAS_STRATIFIED_TARGETS):
        raise ValueError(
            "was_wealth stratified_targets drifted: manifest declares "
            f"{declared_strata!r}, runtime uses {dict(UK_WAS_STRATIFIED_TARGETS)!r}."
        )
    declared_predictors = tuple(operation.parameters.get("predictors", ()))
    if declared_predictors != UK_WAS_WEALTH_PREDICTORS:
        raise ValueError(
            "was_wealth predictors drifted: manifest declares "
            f"{declared_predictors!r}, runtime uses {UK_WAS_WEALTH_PREDICTORS!r}."
        )
    materialized = next(
        op
        for op in stage.operations
        if op.kind == "materialize_rules_engine_predictors"
    )
    declared_engine = tuple(materialized.parameters.get("predictors", ()))
    if declared_engine != UK_WAS_WEALTH_ENGINE_PREDICTORS:
        raise ValueError(
            "was_wealth engine predictors drifted: manifest declares "
            f"{declared_engine!r}, runtime materializes "
            f"{UK_WAS_WEALTH_ENGINE_PREDICTORS!r}."
        )
    # Every donor column the cleaning step declares is one the cleaning reads
    # under that name (matched in lower case, as the cleaning matches them),
    # so the household income's donor column is declared beside its engine
    # variable.
    cleaned_from = {target: source.lower() for source, target in _RAW_TO_CLEAN.items()}
    drifted_maps = {
        str(target): str(source)
        for op in stage.operations
        if op.kind == "derive"
        for target, source in dict(op.parameters.get("direct_maps", {})).items()
        if cleaned_from.get(str(target)) != str(source).lower()
    }
    if drifted_maps:
        raise ValueError(
            "was_wealth direct_maps drifted: manifest maps "
            f"{drifted_maps!r}, which the donor cleaning does not read."
        )
    declared_totals = {
        str(total): tuple(components)
        for total, components in dict(
            operation.parameters.get("derived_totals", {})
        ).items()
    }
    runtime_totals = {
        **dict(UK_WAS_DERIVED_TOTALS),
        "net_financial_wealth": (
            "gross_financial_wealth",
            *(f"-{column}" for column in UK_WAS_NET_FINANCIAL_LIABILITIES),
        ),
    }
    if declared_totals != runtime_totals:
        raise ValueError(
            "was_wealth derived_totals drifted: manifest declares "
            f"{declared_totals!r}, runtime uses {runtime_totals!r}."
        )
    appended = {
        "holder_strata": {
            str(target): str(holder)
            for target, holder in dict(
                operation.parameters.get("holder_strata", {})
            ).items()
        },
        "share_split": dict(operation.parameters.get("share_split", {})),
        "secured_debt_within": operation.parameters.get("secured_debt_within"),
        "buy_to_let_split": dict(operation.parameters.get("buy_to_let_split", {})),
    }
    runtime_appended = {
        "holder_strata": dict(UK_WAS_HOLDER_STRATA),
        "share_split": {
            "fraction": UK_WAS_DIRECT_SHARE_FRACTION_COLUMN,
            "outputs": list(UK_WAS_SHARE_SPLIT_COLUMNS),
            "undrawn_fraction": UK_WAS_UNDRAWN_DIRECT_SHARE_FRACTION,
        },
        "secured_debt_within": UK_WAS_SECURED_DEBT_WITHIN,
        "buy_to_let_split": {
            "fraction": UK_WAS_BUY_TO_LET_FRACTION_COLUMN,
            "of": UK_WAS_BUY_TO_LET_OF_COLUMN,
            "output": UK_WAS_BUY_TO_LET_COLUMN,
            "undrawn_fraction": UK_WAS_UNDRAWN_BUY_TO_LET_FRACTION,
        },
    }
    if appended != runtime_appended:
        raise ValueError(
            "was_wealth appended draws drifted: manifest declares "
            f"{appended!r}, runtime uses {runtime_appended!r}."
        )


def _qrf_n_estimators(stage: SourceStageSpec) -> int:
    for operation in stage.operations:
        if operation.kind == "fit_weighted_qrf_chain":
            value = operation.parameters.get("n_estimators", 100)
            if isinstance(value, int) and value > 0:
                return value
    return 100


def _require_path(path: str | Path | None) -> Path:
    if path is None:
        raise ValueError("WAS wealth stage requires a caller-supplied WAS tab path.")
    return Path(path).expanduser().resolve()


def _enum_name(value: object) -> str:
    name = getattr(value, "name", None)
    return str(name if name is not None else value)
