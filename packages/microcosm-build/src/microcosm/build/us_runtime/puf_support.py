"""US support expansion for PUF tax-detail imputations.

The PUF tax-detail donor needs a distinct support channel: the ASEC/CPS
records remain as the baseline channel, and a cloned channel receives
PUF-sourced tax detail without overwriting the baseline rows. The expansion is
mass-conserving: with two support channels, each channel receives half of the
incoming weights so the frame's aggregate population does not double.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from microcosm.build.donor_aging import (
    RECEIPT_MIN_RECORDS as DONOR_AGING_RECEIPT_MIN_RECORDS,
)
from microcosm.build.gates import FitWeightRecord
from microcosm.build.stochastic_assignment import keyed_tie_order, keyed_tie_uniforms
from microcosm.build.us_runtime.acs_income_universe import (
    ACS_INCOME_UNIVERSE_INPUTS,
    ACS_PUMS_EARNINGS_MINIMUM_AGE,
    ACS_PUMS_EARNINGS_SOURCE_COLUMNS,
    acs_people_under_income_age,
    resolve_acs_pums_earnings_universe,
)
from microcosm.build.us_runtime.education_tuition import (
    AOTC_TOTAL,
    EDUCATION_TOTALS,
    LLC_TOTAL,
    TUITION,
    credit_student_counts,
    disclosed_placement,
    disclosed_share_bound,
    place_education_tuition,
)
from microcosm.build.us_runtime.eligibility_inputs import (
    US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
)
from microcosm.build.us_runtime.pension_source import validate_federal_pension
from microcosm.build.us_runtime.puf_aggregate_records import (
    load_default_puf_aggregate_disaggregation_spec,
)
from microcosm.build.us_runtime.puf_e01000_reconciliation import (
    PUF_SCHEDULE_D_JOINT_COLUMNS,
    puf_capital_gains_by_sign,
    puf_capital_gains_joint_metrics,
    puf_processed_capital_gains_stage,
)
from microcosm.build.us_runtime.puf_interest_components import (
    split_us_puf_e19200_by_agi_band,
)
from microcosm.build.us_runtime.puf_source_schedule_e import (
    PUF_PARTNERSHIP_PASSIVE_INCOME,
    PUF_PARTNERSHIP_PASSIVE_LOSS_ALLOWED,
    PUF_S_CORP_PASSIVE_INCOME,
    PUF_S_CORP_PASSIVE_LOSS_ALLOWED,
    PUF_SCHEDULE_E_PARTNERSHIP_LEGS,
    PUF_SCHEDULE_E_S_CORP_LEGS,
    SCHEDULE_E_DONOR_OUTPUTS,
)
from microcosm.build.us_runtime.qbi_inputs import (
    US_QBI_BOOLEAN_OUTPUT_COLUMNS,
    US_QBI_NONNEGATIVE_OUTPUT_COLUMNS,
    US_QBI_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_CLONE_INDEX,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    has_assembled_support_metadata,
    has_support_role_metadata,
    puf_tax_detail_clone_mask,
    spine_source_id_column,
    support_channel_column,
    support_clone_index_column,
    support_copy_rank_series,
    support_role_series,
    support_source_id_column,
    validate_assembly_provenance,
)
from microcosm.build.us_runtime.unit_placement import (
    TAX_UNIT_ROLE_COLUMN,
    TAX_UNIT_ROLES,
    DroppedUnitTotals,
    dropped_unit_totals,
    split_unit_totals,
    tax_unit_carrier_mask,
    tax_unit_filer_mask,
)
from microcosm.build.us_runtime.us_late_overlap_ownership import (
    US_LATE_RETIREMENT_PUF_TARGETS,
)
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    WeightKind,
    Weights,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
    wquantile,
)
from microcosm.frame.schema import EntitySchema

if TYPE_CHECKING:
    from microcosm.build.us_runtime.puf_donor_aging import UsPufDonorAging

QRF: Any | None = None

#: Person columns whose *values* are ``person_id``s rather than payload.
#: The support clone renumbers ``person_id``, so these move with it; 0 is the
#: "no such person" sentinel and is left alone. Source identities
#: (``source_person_id`` and friends) are deliberately not here — several
#: operators key clone-stable draws on them precisely because they do not move.
US_PERSON_REFERENCE_ID_COLUMNS: tuple[str, ...] = (
    US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS
)

__all__ = [
    "BASE_ASEC_SUPPORT_CHANNEL",
    "PUF_TAX_DETAIL_DEMOGRAPHIC_SOURCES",
    "PUF_TAX_DETAIL_INCOME_RANK_COMPONENTS",
    "PUF_TAX_DETAIL_EARNINGS_COMPONENTS",
    "PUF_TAX_DETAIL_EARNINGS_INDICATOR_SOURCE",
    "PUF_TAX_DETAIL_INCOME_RANK_SOURCE",
    "PUF_TAX_DETAIL_PERSON_LEAVES",
    "PUF_TAX_DETAIL_PERSON_OUTPUTS",
    "PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE",
    "PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_RULE",
    "PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_RULE",
    "PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS",
    "PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE",
    "PufTaxDetailChainInputs",
    "PUF_ABSENT_CELLS_LEGACY_ZERO_FILL",
    "PUF_ABSENT_CELLS_PRESERVE_NULLS",
    "PUF_CLONE_ATTACHMENT_MANIFEST_KEY",
    "PUF_TAX_DETAIL_CLONE_INDEX",
    "PUF_TAX_DETAIL_FORMULA_OWNED_OUTPUTS",
    "PUF_TAX_DETAIL_SUPPORT_CHANNEL",
    "PUF_SE_HEALTH_DEDUCTION",
    "PUF_TAX_DETAIL_NATIONAL_TAX_UNIT_OUTPUTS",
    "PUF_DONOR_SOURCE_ADJUSTED_GROSS_INCOME_COLUMN",
    "US_PUF_DONOR_MORTGAGE_QUARANTINE_FIELDS",
    "US_PUF_DONOR_MORTGAGE_OUTLIER_CEILING",
    "US_PERSON_REFERENCE_ID_COLUMNS",
    "US_PUF_SUPPORT_FIT_NAME",
    "US_PUF_SUPPORT_STAGE_NAME",
    "assert_formula_owned_blocklist_current",
    "bind_puf_clone_attachment_tail_descendant",
    "clone_us_frame_for_puf_support",
    "finalize_us_puf_tax_detail_predictions",
    "has_assembled_support_metadata",
    "has_support_role_metadata",
    "impute_us_puf_tax_detail_support",
    "puf_tax_detail_clone_mask",
    "puf_recipient_predictor_universe_receipt",
    "puf_tax_detail_donor_level_pin_identity",
    "puf_tax_detail_owner_property_tax_carry_identity",
    "puf_tax_detail_recipient_share_bound_identity",
    "puf_tax_detail_tail_bound_quantiles_identity",
    "puf_tax_unit_donor_from_arrays",
    "prepare_us_puf_tax_detail_chain_inputs",
    "resolve_formula_owned_outputs",
    "spine_source_id_column",
    "support_channel_column",
    "support_clone_index_column",
    "support_role_series",
    "support_source_id_column",
    "us_survey_rental_map_identity",
    "validate_puf_clone_attachment",
    "with_us_survey_rental_on_line_26",
]

US_PUF_SUPPORT_STAGE_NAME = "puf_support_channel"

#: Frozen receipt binding a seeded clone attachment (microcosm#578 revision
#: item 3) to the live rows: fraction, seed, the floor-rule counts, and the
#: digest of the attached households' assembly-unique source IDs.
PUF_CLONE_ATTACHMENT_MANIFEST_KEY = "us_puf_clone_attachment_manifest"
_PUF_CLONE_ATTACHMENT_MANIFEST_VERSION = 1
_PUF_CLONE_ATTACHMENT_TAIL_DESCENDANT_MANIFEST_VERSION = 2
_SUPPORTED_PUF_CLONE_ATTACHMENT_MANIFEST_VERSIONS = {
    _PUF_CLONE_ATTACHMENT_MANIFEST_VERSION,
    _PUF_CLONE_ATTACHMENT_TAIL_DESCENDANT_MANIFEST_VERSION,
}

#: Finalization policies for cells the PUF pass does not own (microcosm#578
#: revision, audit item 1).  The legacy policy reproduces the historical
#: two-arm behavior byte for byte: every requested output column is coerced
#: with a global ``fillna(0.0)``, so cells that were never imputed read as
#: observed zeros.  The preserve-nulls policy is the stacked-spine doctrine:
#: absence stays null until an authorized stage fills it — finalization only
#: writes the PUF clone arm's cells, creates missing columns as null, and
#: never converts absence into an observed ``0.0``.
PUF_ABSENT_CELLS_LEGACY_ZERO_FILL = "legacy_zero_fill"
PUF_ABSENT_CELLS_PRESERVE_NULLS = "preserve_nulls"
_PUF_ABSENT_CELLS_POLICIES = (
    PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    PUF_ABSENT_CELLS_PRESERVE_NULLS,
)

#: The name the PUF tax-detail support fit records in the build weights audit
#: (microcosm #300). Stable so a release manifest and its allowlist can refer to
#: this fit by name.
US_PUF_SUPPORT_FIT_NAME = "us_puf_tax_detail_support"
PUF_DONOR_SOURCE_ADJUSTED_GROSS_INCOME_COLUMN = "puf_source_adjusted_gross_income"

# microcosm#516 donor mortgage quarantine: $10M of annual home-mortgage
# interest implies roughly a $250M mortgage at 4%, not a genuine Schedule A
# return; the pinned artifact's maximum REAL-scale unit values are only low
# single-digit millions. Its grouped-raw >=$10M intersection contains 3,066
# tax units (max $235.97B; weight 3,684 of 161M) and $2.947T of phantom
# mortgage-interest mass, versus $418B retained; 1,823 have synthetic IDs
# >= 1,000,000 and 1,243 have ordinary IDs.
#
# microcosm#567 measured that whole-row removal also deleted $98.176B of
# positive capital gains that are unrelated to E19200. The quarantine is
# therefore field-local: only the raw E19200 lineage and its conserving
# non-mortgage residual are zeroed. Mortgage balances and origination years
# are independently sourced and remain intact, as do every non-mortgage field.
# This is an outlier screen, NOT aggregate-lineage removal: an ID-range union
# would also delete 2,162 healthy synthetic donors.
US_PUF_DONOR_MORTGAGE_OUTLIER_CEILING = 10_000_000.0

# Reserved internal column used to thread the grouped RAW mortgage value to
# the outlier screen; never a legal requested output (microcosm#516).
_MORTGAGE_OUTLIER_SCREEN_COLUMN = "_raw_home_mortgage_interest_for_outlier_screen"
_E19200_AGI_BAND_COLUMN = "_adjusted_gross_income_for_e19200_band"

_DEFAULT_SUPPORT_CHANNELS = (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
)

# policyengine-us removed the tax-unit first/second_home_mortgage_interest
# legs (policyengine-us#9605): the person-level home_mortgage_interest carries
# the whole amount, and second-residence interest is its own person input.
_US_PUF_E19200_LINEAGE_DONOR_COLUMNS = (
    "home_mortgage_interest",
    "interest_deduction",
)
US_PUF_DONOR_MORTGAGE_QUARANTINE_FIELDS = (
    "home_mortgage_interest",
    "investment_interest_expense",
    "interest_deduction",
)


@dataclass(frozen=True)
class PufTaxDetailChainInputs:
    """Normalized donor and recipient surfaces for the raw PUF QRF chain."""

    donor: pd.DataFrame
    donor_frame: Frame
    recipient_features: pd.DataFrame
    recipient_tax_unit_ids: np.ndarray
    predictors: tuple[str, ...]
    person_outputs: tuple[str, ...]
    tax_unit_outputs: tuple[str, ...]
    recipient_predictor_universe: Mapping[str, object]

    @property
    def target_order(self) -> tuple[str, ...]:
        """Return the exact person-then-tax-unit chained target order."""

        return (*self.person_outputs, *self.tax_unit_outputs)


@dataclass(frozen=True)
class _PredictorSourcePlan:
    """One fail-closed source choice shared by strict receipt and features."""

    source_column: str
    entity: str
    columns: tuple[str, ...]


#: Survey-side tax-unit demographics the PUF imputation conditions on
#: (microcosm#982). Each is derived identically on both sides from person age,
#: sex and tax-unit role (``HEAD``/``SPOUSE``/``DEPENDENT``): the PUF donor from
#: its processed person arrays, the survey recipient from its person table.
#: ``spouse_age`` is zero when the unit has no spouse (a structural absence,
#: not a missing value); ``head_age`` is missing when a unit has no head.
PUF_TAX_DETAIL_DEMOGRAPHIC_SOURCES = (
    "head_age",
    "spouse_age",
    "head_is_female",
    "dependent_count",
)
#: The income items whose filers' total ranks each tax unit within its own
#: population (microcosm#982). The same six concepts exist on both sides, so
#: the survey household and the PUF return are ranked on one definition. A PUF
#: total holds only the filer's and spouse's amounts, so the survey side adds
#: up the unit's HEAD and SPOUSE and leaves out its dependents' own income
#: (microcosm#2105). Self-employment income is the whole business on both
#: sides: the PUF splits off service businesses, and the survey doesn't.
PUF_TAX_DETAIL_INCOME_RANK_COMPONENTS = (
    "employment_income",
    "self_employment_income",
    "taxable_interest_income",
    "dividend_income",
    "short_term_capital_gains",
    "long_term_capital_gains",
)
PUF_TAX_DETAIL_INCOME_RANK_SOURCE = "income_rank_share"
#: Earnings participation (microcosm#982): 1.0 when the unit's head and spouse
#: have nonzero wages or self-employment income, else 0.0. The PUF covers
#: filers only, so without it the rank maps the survey's large zero-income
#: group onto low but positive PUF incomes and hands wages to survey
#: non-workers (measured before this predictor: 51% of survey zero-wage units).
#: Surveys observe well whether the head or spouse works; the PUF still
#: supplies how much. A dependent's job does not count: it is not on the
#: return, so counting it would draw a worker's wage for a parent who reported
#: none (microcosm#2105). The donor's value comes from its own wage and
#: self-employment outputs, so it fixes only participation, never an income
#: level.
PUF_TAX_DETAIL_EARNINGS_COMPONENTS = ("employment_income", "self_employment_income")
PUF_TAX_DETAIL_EARNINGS_INDICATOR_SOURCE = "has_earnings"
_PUF_COMPOSITE_INCOME_SOURCES: Mapping[str, tuple[str, ...]] = {
    PUF_TAX_DETAIL_INCOME_RANK_SOURCE: PUF_TAX_DETAIL_INCOME_RANK_COMPONENTS,
    PUF_TAX_DETAIL_EARNINGS_INDICATOR_SOURCE: PUF_TAX_DETAIL_EARNINGS_COMPONENTS,
}

#: Predictors for the PUF tax-detail imputation (microcosm#982).
#:
#: The survey's income amounts are deliberately NOT predictors. Conditioning an
#: income target on the recipient's own survey value of that item teaches the
#: forest "output ~ input": measured on the 2026-09-12 base build, PUF-clone
#: wages had rank correlation 1.000 with the survey value and, among units
#: with positive survey wages, 99.98% landed within 10% of it, so no clone
#: passed the survey topcodes and survey underreporting carried into the PUF
#: half. Demographics (as in the archived eCPS, ``calibration/puf_impute.py``)
#: plus the unit's weighted income rank in its own population let a top-ranked
#: survey household draw a top-ranked PUF return's income vector while ordinary
#: households keep their position; the earnings flag reduces earnings
#: assignments to survey non-earners (7 of 67,908 units in the offline
#: evaluation, experiments/982-puf-self-prediction, which counted every
#: member's income).
#:
#: The rank and the flag read the head and spouse only, as a return does. The
#: person count and the dependent count cover everybody in the unit, which the
#: donor's do too (microcosm#2105).
PUF_TAX_DETAIL_DEFAULT_PREDICTORS = (
    "puf_predictor_filing_status_code",
    "puf_predictor_tax_unit_person_count",
    "puf_predictor_head_age",
    "puf_predictor_spouse_age",
    "puf_predictor_head_is_female",
    "puf_predictor_dependent_count",
    "puf_predictor_income_rank_share",
    "puf_predictor_has_earnings",
)

PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS = (
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "taxable_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
    "tax_exempt_interest_income",
    "short_term_capital_gains",
    "long_term_capital_gains_before_response",
    "long_term_capital_gains_on_collectibles",
    "non_sch_d_capital_gains",
    "taxable_private_pension_income",
    "taxable_public_pension_income",
    "taxable_ira_distributions",
    "social_security_retirement",
    "social_security_disability",
    "social_security_dependents",
    "social_security_survivors",
    "alimony_income",
    "alimony_expense",
    "salt_refund_income",
    "charitable_cash_donations",
    "charitable_non_cash_donations",
    "real_estate_taxes",
    "home_mortgage_interest",
    "investment_interest_expense",
    "investment_income_elected_form_4952",
    "student_loan_interest",
    "educator_expense",
    *EDUCATION_TOTALS,
    "casualty_loss",
    "unreimbursed_business_employee_expenses",
    # The engine owns the realized contribution amounts through the
    # IRA-limit scale and self-employment caps; the persistable leaves are
    # the desired contributions, equal to the PUF's observed deductions at
    # baseline (issue #278).
    "traditional_ira_contributions_desired",
    "self_employed_pension_contributions_desired",
    "rental_income",
    "estate_income",
    "farm_income",
    "farm_operations_income",
    "farm_rent_income",
    "miscellaneous_income",
    # Schedule E line 32 by entity (microcosm#1239, #1258): each entity's
    # share is its own leaf, and their section 469 passive subset follows both
    # in the chain so the passive draw conditions on the drawn total.
    "partnership_income",
    "s_corp_income",
    "passive_partnership_s_corp_income",
    "partnership_self_employment_net_earnings",
    *US_QBI_OUTPUT_COLUMNS,
)

# These two return draws yield one engine input. Keep the original leaf
# order for the person transfer and never export the draw columns.
PUF_TAX_DETAIL_PERSON_OUTPUTS = tuple(
    TUITION if column == AOTC_TOTAL else column
    for column in PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS
    if column != LLC_TOTAL
)
PUF_TAX_DETAIL_PERSON_LEAVES = (
    *PUF_TAX_DETAIL_PERSON_OUTPUTS,
    "taxable_federal_pension_income",
)

# Who holds a drawn total on a copied record (microcosm#2105). A return's total
# is its head's and spouse's, so it is split between those two. What a
# dependent holds depends on the output, and each person output is named in
# exactly one of the three sets below. A test fails on an output that is in
# none of them, so whoever adds one has to say what a dependent holds. On a
# copied ACS record a person under 15 holds nothing in any income output
# (``ACS_INCOME_UNIVERSE_INPUTS``), whichever set names it and whatever the role.
#
# The survey asks each person about these amounts. A dependent keeps the amount
# copied from their own survey record, a missing one read as zero. Their
# federal pension follows their own public pension.
PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS = frozenset(
    {
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
        "taxable_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        "short_term_capital_gains",
        "long_term_capital_gains_before_response",
        "taxable_private_pension_income",
        "taxable_public_pension_income",
        "taxable_ira_distributions",
        "social_security_retirement",
        "social_security_disability",
        "social_security_dependents",
        "social_security_survivors",
        "alimony_income",
        "rental_income",
        "farm_operations_income",
        "miscellaneous_income",
    }
)
# These belong to the return's filers alone. A dependent holds zero, or False
# for a flag.
_PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS = frozenset(
    {
        "tax_exempt_interest_income",
        "long_term_capital_gains_on_collectibles",
        "non_sch_d_capital_gains",
        "alimony_expense",
        "salt_refund_income",
        "charitable_cash_donations",
        "charitable_non_cash_donations",
        "real_estate_taxes",
        "home_mortgage_interest",
        "investment_interest_expense",
        "investment_income_elected_form_4952",
        "student_loan_interest",
        "educator_expense",
        "casualty_loss",
        "unreimbursed_business_employee_expenses",
        "traditional_ira_contributions_desired",
        "self_employed_pension_contributions_desired",
        "estate_income",
        "farm_income",
        "farm_rent_income",
        "partnership_income",
        "s_corp_income",
        "passive_partnership_s_corp_income",
        "partnership_self_employment_net_earnings",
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
    }
)
# Tuition is paid for a student, who is often a dependent, and
# policyengine-us reads it for each student. Everybody in the unit may hold it.
# Where the survey shows no student in the unit, the head does: the enrollment
# flag marks full-time college students only, so a unit without one can still
# have paid tuition.
_PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS = frozenset({"qualified_tuition_expenses"})

#: Rule name of the diagnostics record for drawn totals nobody could hold.
PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE = "no_eligible_holder"

PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS = (
    "taxable_private_pension_income",
    "taxable_public_pension_income",
)

PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_dependents",
    "social_security_survivors",
)

PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS: tuple[str, ...] = (
    "domestic_production_ald",
    "unrecaptured_section_1250_gain",
    "first_home_mortgage_balance",
    "second_home_mortgage_balance",
    "first_home_mortgage_origination_year",
    "second_home_mortgage_origination_year",
    "health_savings_account_ald",
)

# The national base carries this return total only until premium placement.
# The shared transfer lists describe engine inputs. Keep the extra draw last
# so all their forests and random draws keep the same predictors and seed.
PUF_SE_HEALTH_DEDUCTION = "puf_se_health_deduction"
PUF_TAX_DETAIL_NATIONAL_TAX_UNIT_OUTPUTS = (
    *PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    PUF_SE_HEALTH_DEDUCTION,
)

# The build moves these draws between returns and drops the columns. The
# finished file shows where they ended up, so a receipt that gave their level
# could give one return's draw away.
PUF_PLACED_DRAWS = (*EDUCATION_TOTALS, PUF_SE_HEALTH_DEDUCTION)

_EDUCATION_INCOME = (
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
    "taxable_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
    "tax_exempt_interest_income",
    "short_term_capital_gains",
    "long_term_capital_gains_before_response",
    "non_sch_d_capital_gains",
    *PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS,
    "taxable_ira_distributions",
    *PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS,
    "alimony_income",
    "salt_refund_income",
    "rental_income",
    "estate_income",
    "farm_operations_income",
    "farm_rent_income",
    "miscellaneous_income",
    "partnership_income",
    "s_corp_income",
)

_PUF_TAX_DETAIL_DISCRETE_TAX_UNIT_OUTPUTS = frozenset(
    {
        "first_home_mortgage_origination_year",
        "second_home_mortgage_origination_year",
    }
)
_PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS = frozenset(US_QBI_BOOLEAN_OUTPUT_COLUMNS)
_PUF_TAX_DETAIL_SPARSE_TAX_UNIT_OUTPUTS = frozenset(
    {
        *EDUCATION_TOTALS,
        "domestic_production_ald",
        "unrecaptured_section_1250_gain",
    }
)
_PUF_TAX_DETAIL_SPARSE_PERSON_OUTPUTS = frozenset(
    {
        "taxable_interest_income",
        "qualified_tuition_expenses",
        "educator_expense",
        "casualty_loss",
        "investment_income_elected_form_4952",
        "long_term_capital_gains_on_collectibles",
        "alimony_income",
        "alimony_expense",
        "salt_refund_income",
    }
)

# Interim weight-reintroduction at the finalize seam: the root fix
# (weight-aware leaf draws) is #481, and the dead manifest support_clip is
# #482. Tail bounds are defined for amount outputs. A sparse output's bound is
# lowered onto its donor snap grid, as the recipient-share bound's cap is, so
# snapping cannot carry a value past it. The donor-rate sparsification and the
# donor-level pin after it scale a column or leg by one factor, so the bound
# limits a draw's share and the donor sets the level. Discrete and boolean
# outputs stay excluded.
_PUF_TAX_DETAIL_TAIL_BOUND_QUANTILES: dict[str, float] = {
    "non_sch_d_capital_gains": 0.999,
    # Collectibles gains are the one QRF output whose top-100 weighted share is
    # above the release tail threshold before calibration (the 3 Nov 2026 Route
    # A base), and #1259 measured its draws well above the donor-implied total.
    # Interim, like the bound above: #481 stays the root fix.
    "long_term_capital_gains_on_collectibles": 0.999,
}


def puf_tax_detail_tail_bound_quantiles_identity() -> dict[str, float]:
    """Return the exact canonical QRF-finalization tail-bound map."""

    return dict(sorted(_PUF_TAX_DETAIL_TAIL_BOUND_QUANTILES.items()))


# Recipient-share bound at the same finalize seam. A PUF-clone recipient whose
# weight is the share ``s`` of the recipient population stands for ``s`` of the
# population, but a QRF draw hands it one donor's value. At the top of the
# income rank a recipient stands for ~600 tax units while the donors it reaches
# stand for a fraction of one: the PUF's synthetic Forbes-tail records carry
# ~0.13 weight each. One such draw carried $141B of line-32 mass in the #1251
# base, about 5,000 times what its donor represents. Weight-aware leaf draws
# (#481) cannot fix this: the slice of the population such a donor belongs to
# is smaller than one recipient, so whichever donor is drawn, one record
# carries it. The bound caps each raw amount draw at the positive mass, per
# unit of slice weight, of the donor's top slice of the recipient's own share
# (and floors losses from the bottom slice), so no record carries more mass
# than the most extreme slice of the population it could stand for. One
# exception: a snapped output is bounded by the larger of that cap and its
# smallest positive donor value, so the bound never erases a carrier. It limits
# a record to its slice; it does not remove concentration the slice itself
# has, and the mass it clips from passthrough columns is dropped. It is an
# interim censor at the finalize seam, like the quantile map above: tail
# support below pool resolution is the pool's job (DESIGN.md), and the root
# fix is a tail stratum carrying PUF donors at their own weights (#958, #964),
# with weight-aware draws (#481) as a complement. Each column is bounded on
# its own, so a clipped record's links to other columns (mortgage balance and
# interest, gains and their subsets) loosen further. Shares depend on the
# recipient population, so a smaller sample rung, whose records stand for
# more of it, is bounded more tightly. Discrete and boolean outputs are not
# amounts and are left alone.
PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_RULE = "recipient_share_slice_mass"
_PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_SCHEMA_VERSION = 1


def puf_tax_detail_recipient_share_bound_identity() -> dict[str, object]:
    """Return the exact identity of the recipient-share finalization bound."""

    return {
        "rule": PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_RULE,
        "schema_version": _PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_SCHEMA_VERSION,
        "scope": "every_amount_output_of_the_invocation",
        "excluded_output_classes": [
            "boolean_person_outputs",
            "discrete_tax_unit_outputs",
        ],
        "recipient_share": "household_design_weight_over_puf_recipient_total",
        "cap": "top_slice_positive_mass_per_slice_weight",
        "floor": "bottom_slice_negative_mass_per_slice_weight",
        "snapped_outputs": "bounded_on_snap_grid_values_cap_lowered_onto_positive_grid",
        "seam": "raw_tax_unit_draws_after_tail_bound_quantiles",
    }


def _recipient_share_bound_amount_outputs(outputs: Sequence[str]) -> tuple[str, ...]:
    """Every amount output of an invocation, in chain order."""

    excluded = (
        _PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS
        | _PUF_TAX_DETAIL_DISCRETE_TAX_UNIT_OUTPUTS
    )
    return tuple(output for output in outputs if output not in excluded)


# ASEC directly measures recipient alimony. The PUF QRF therefore sparsifies
# only the cloned PUF half for this leaf; pruning the ASEC half would discard
# reported source observations. Expense has no ASEC analogue, so its zero ASEC
# half is unaffected by the ordinary all-channel sparsification loop.
_PUF_TAX_DETAIL_PRESERVE_BASE_ASEC_OUTPUTS = frozenset({"alimony_income"})

# Donor-level pin at the end of finalization (microcosm#1248, ruling R13). The
# donor build ages every donor dollar column to the build year by one declared
# plan (``us/puf_donor_aging.json``), but the transfer to the PUF clone arm does
# not keep that level: the donor-rate sparsification cuts carriers and restores
# the drawn mass on the rest, the regime-gated QRF regresses a sign-mixed
# column's legs toward balance, and the bounds clip draws. On the 16 Dec
# measure, with the donor aged, the arm's level per carrier was 0.31 to 2.59
# times the 2024 level on the anchored rows.
# The pin matches each sign leg to the donor's weighted level per carrier.
# It skips the tentative credit because scaling it can change student counts.
# It generalizes the signed-mass calibration that held three sparse sign-mixed
# outputs (farm operations, partnership self-employment earnings and the passive
# subset, microcosm#432 and #1239) to their donor's leg mass per unit of weight.
PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE = "donor_level_per_carrier"
# 2: The arm's amount for a tax unit is its head's and spouse's
# (microcosm#2105). Version 1 read and scaled everybody's.
# Version 3 exempts the tentative American Opportunity credit.
_PUF_TAX_DETAIL_DONOR_LEVEL_PIN_SCHEMA_VERSION = 3

_SCHEDULE_C_COLUMNS = (
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
)

# Outputs that the build splits again after the draw keep one level as a total.
# Finalization splits the drawn Social Security and pension totals by CPS
# shares, and the QBI reconciliation moves the self-employment total between
# its two leaves by ``business_is_sstb``. The pin acts on each total and scales
# its members by one factor, so the split inside a unit is kept.
_PUF_TAX_DETAIL_DONOR_LEVEL_PIN_JOINT_OUTPUTS: tuple[
    tuple[str, tuple[str, ...]], ...
] = (
    ("social_security", PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS),
    ("taxable_pensions", PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS),
    ("self_employment", _SCHEDULE_C_COLUMNS),
)

# A pin receipt gives no donor level or donor carrier rate: the donor-aging
# receipt gives them, under one disclosure rule. It withholds a leg's factor,
# level ratio and arm carrier rate when the donor or the arm has fewer carriers
# in it than the donor-aging receipt floor, so no record or small group of
# donor records can be read from a published receipt.
_PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RECEIPT_MIN_CARRIERS = DONOR_AGING_RECEIPT_MIN_RECORDS


def puf_tax_detail_donor_level_pin_identity() -> dict[str, object]:
    """Return the exact identity of the finalization donor-level pin."""

    return {
        "rule": PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE,
        "schema_version": _PUF_TAX_DETAIL_DONOR_LEVEL_PIN_SCHEMA_VERSION,
        "scope": "every_amount_output_of_the_invocation",
        "excluded_output_classes": [
            "boolean_person_outputs",
            "discrete_tax_unit_outputs",
        ],
        "excluded_outputs": [AOTC_TOTAL],
        "joint_outputs": {
            name: list(members)
            for name, members in _PUF_TAX_DETAIL_DONOR_LEVEL_PIN_JOINT_OUTPUTS
        },
        "unit": "tax_unit",
        "arm_people": "head_and_spouse",
        "all_member_outputs": sorted(_PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS),
        "legs": "sign_of_the_tax_unit_total",
        "level": "weighted_amount_per_weighted_carrier",
        "weights": {
            "donor": "donor_weight",
            "arm": "household_design_weight",
        },
        "leg_the_donor_lacks": "zeroed_on_the_arm",
        "leg_the_arm_lacks": "left_unchanged_and_recorded",
        "channel": "puf_clone_arm_only",
        "seam": "after_placement_and_sparsification_before_cps_social_security_restore",
        "receipt_min_carriers": _PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RECEIPT_MIN_CARRIERS,
    }


# A return shows property tax only when it itemizes, so an owner matched to any
# other return draws zero. The housing step gave every owner household an ACS
# amount before the frame was copied. An owner household whose copy ends
# finalization with no property tax gets that amount back (microcosm#2242), a
# dependent's on the head of their return. Version 1 gave it to the dependent.
PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_RULE = "owner_household_zero_total_survey_carry"
_PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_SCHEMA_VERSION = 2
_OWNER_PROPERTY_TAX = "real_estate_taxes"


def puf_tax_detail_owner_property_tax_carry_identity() -> dict[str, object]:
    """Return the exact identity of the owner property tax carry."""

    return {
        "rule": PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_RULE,
        "schema_version": _PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_SCHEMA_VERSION,
        "output": _OWNER_PROPERTY_TAX,
        "source": "own_row_before_finalization_dependents_to_return_head",
        "household_test": "owned_tenure_and_zero_household_total",
        "owned_tenures": sorted(_HOUSEHOLD_HOMEOWNER_TENURES),
        "channel": "puf_clone_arm_only",
        "seam": "after_donor_level_pin_before_cps_social_security_restore",
        "receipt_min_households": DONOR_AGING_RECEIPT_MIN_RECORDS,
    }


_RENTAL_SEED = 26
_RENTAL_MAP_SALT = "survey_rental_line_26"
_RENTAL_CARRIER_SALT = "puf_rental_carriers"
_FARM_RENT_CARRIER_SALT = "puf_farm_rent_carriers"
# The outputs whose excess carriers the national base removes, each in an order
# of its own.
_THINNED_PUF_RENT_SALTS: Mapping[str, str] = {
    "rental_income": _RENTAL_CARRIER_SALT,
    "farm_rent_income": _FARM_RENT_CARRIER_SALT,
}
_RENTAL_GROUP_MIN_CARRIERS = 50


def us_survey_rental_map_identity() -> dict[str, object]:
    """Describe the national base's rental map and its two carrier thinnings.

    Version 2 thins farm rent carriers too.
    """

    return {
        "rule": "survey_rental_line_26",
        "schema_version": 2,
        "seed": _RENTAL_SEED,
        "map_salt": _RENTAL_MAP_SALT,
        "carrier_salt": _RENTAL_CARRIER_SALT,
        "farm_rent_carrier_salt": _FARM_RENT_CARRIER_SALT,
        "unit": "tax_unit",
        "people": "head_and_spouse",
        "weights": "household_design_weight",
        "rank_components": list(PUF_TAX_DETAIL_INCOME_RANK_COMPONENTS),
        "min_carriers_per_half": _RENTAL_GROUP_MIN_CARRIERS,
    }


# Known formula-owned outputs the PUF tax-detail donor must never carry as
# persistable leaves. This is a documented *seed* set, not the whole story:
# :func:`resolve_formula_owned_outputs` unions it with the set derived from the
# installed PolicyEngine-US source metadata, so a new formula-owned aggregate
# added upstream is rejected even before anyone adds it here (microcosm issue
# #301). Every name here has a stated reason; a build-time consistency check
# (:func:`assert_formula_owned_blocklist_current`) fails if the engine stops
# treating one of these as formula-owned, so a stale entry cannot linger.
PUF_TAX_DETAIL_FORMULA_OWNED_OUTPUTS = frozenset(
    {
        "interest_deduction",
        "state_withheld_income_tax",
        # The self-employed ALDs are engine aggregates of formula-owned
        # per-person caps; the persistable leaves are the contribution and
        # premium inputs those formulas cap.
        "self_employed_pension_contribution_ald",
        "self_employed_pension_contribution_ald_person",
        "self_employed_health_insurance_ald",
        "self_employed_health_insurance_ald_person",
    }
)

# Both Schedule D terms are signed. A long-term loss offsets short-term
# gains before the engine limits the net loss deduction.
# Schedule C reports net profit or loss. Both business columns must keep
# their signs so the pin and QBI reconciliation see the full net amount.
_PUF_TAX_DETAIL_NONNEGATIVE_OUTPUTS = frozenset(
    {
        "employment_income",
        "employment_income_before_lsr",
        "taxable_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        "tax_exempt_interest_income",
        "long_term_capital_gains_on_collectibles",
        "taxable_pension_income",
        "taxable_private_pension_income",
        "taxable_public_pension_income",
        "taxable_ira_distributions",
        "social_security_retirement",
        "social_security_disability",
        "social_security_dependents",
        "social_security_survivors",
        "alimony_income",
        "alimony_expense",
        "salt_refund_income",
        "charitable_cash_donations",
        "charitable_non_cash_donations",
        "real_estate_taxes",
        "home_mortgage_interest",
        "investment_interest_expense",
        "investment_income_elected_form_4952",
        "student_loan_interest",
        "educator_expense",
        *EDUCATION_TOTALS,
        "qualified_tuition_expenses",
        "casualty_loss",
        "unreimbursed_business_employee_expenses",
        "domestic_production_ald",
        "unrecaptured_section_1250_gain",
        "traditional_ira_contributions_desired",
        "self_employed_pension_contributions_desired",
        "health_savings_account_ald",
        PUF_SE_HEALTH_DEDUCTION,
        "first_home_mortgage_balance",
        "second_home_mortgage_balance",
        "first_home_mortgage_origination_year",
        "second_home_mortgage_origination_year",
        *US_QBI_NONNEGATIVE_OUTPUT_COLUMNS,
    }
)
# Person-grain PE input leaves the processed PUF artifact only observes as
# tax-unit-grain deduction arrays. The donor carries the tax-unit total under
# the leaf's name; an imputed total is split between the unit's head and spouse
# by the leaf's distribution basis below.
_PERSON_OUTPUT_TAX_UNIT_GRAIN_SOURCES: Mapping[str, str] = {
    "self_employed_pension_contributions_desired": (
        "self_employed_pension_contribution_ald"
    ),
}
# The base builder can split survey contributions before cloning. Ignore
# those shares for tax deductions because each filer's limit uses earnings.
_PERSON_OUTPUT_EARNINGS_ONLY = frozenset(US_LATE_RETIREMENT_PUF_TARGETS)

# The imputed tax-unit total is split by its holders' shares of these
# person columns, and goes to the unit's head, else its spouse, when no holder
# has any. The holders are the head and spouse, or for tuition everybody.
# Contributions require compensation, so an earnings basis keeps per-person
# contribution limits binding the way they do on the donor records.
_PERSON_OUTPUT_DISTRIBUTION_BASIS: Mapping[str, tuple[str, ...]] = {
    "casualty_loss": (
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
    ),
    "educator_expense": ("employment_income_before_lsr",),
    "traditional_ira_contributions_desired": (
        "employment_income_before_lsr",
        *_SCHEDULE_C_COLUMNS,
    ),
    "self_employed_pension_contributions_desired": _SCHEDULE_C_COLUMNS,
    "qualified_tuition_expenses": ("is_full_time_college_student",),
    "estate_income_would_be_qualified": ("estate_income",),
    "farm_operations_income_would_be_qualified": ("farm_operations_income",),
    "farm_rent_income_would_be_qualified": ("farm_rent_income",),
    "partnership_s_corp_income_would_be_qualified": (
        "partnership_income",
        "s_corp_income",
    ),
    # The passive subset belongs to whoever carries the line-32 total.
    "passive_partnership_s_corp_income": (
        "partnership_income",
        "s_corp_income",
    ),
    "rental_income_would_be_qualified": ("rental_income",),
    "self_employment_income_would_be_qualified": (
        "self_employment_income_before_lsr",
        "sstb_self_employment_income_before_lsr",
    ),
    "sstb_self_employment_income_would_be_qualified": (
        "sstb_self_employment_income_before_lsr",
        "self_employment_income_before_lsr",
    ),
    "business_is_sstb": (
        "sstb_self_employment_income_before_lsr",
        "self_employment_income_before_lsr",
        "partnership_income",
        "s_corp_income",
        "estate_income",
    ),
    "qualified_bdc_income": ("non_qualified_dividend_income",),
    "qualified_reit_and_ptp_income": (
        "non_qualified_dividend_income",
        "partnership_income",
        "s_corp_income",
    ),
    "sstb_self_employment_income_before_lsr": (
        "business_is_sstb",
        "self_employment_income_before_lsr",
    ),
    "sstb_unadjusted_basis_qualified_property": ("business_is_sstb",),
    "sstb_w2_wages_from_qualified_business": ("business_is_sstb",),
    "unadjusted_basis_qualified_property": (
        *_SCHEDULE_C_COLUMNS,
        "partnership_income",
        "s_corp_income",
        "rental_income",
        "estate_income",
    ),
    "w2_wages_from_qualified_business": (
        *_SCHEDULE_C_COLUMNS,
        "partnership_income",
        "s_corp_income",
        "rental_income",
        "estate_income",
    ),
}
# A loss identifies the person with the business. It supplies no positive
# compensation for a contribution or an earnings-based allocation.
_SCHEDULE_C_ACTIVITY_OUTPUTS = frozenset(
    {
        "self_employment_income_would_be_qualified",
        "sstb_self_employment_income_would_be_qualified",
        "business_is_sstb",
        "sstb_self_employment_income_before_lsr",
        "unadjusted_basis_qualified_property",
        "w2_wages_from_qualified_business",
    }
)
# Outputs that are a signed subset of their distribution basis's sum. Their
# fallback weight is the magnitude of each person's own signed basis total, so a
# person whose line 32 is a loss carries a share of the passive subset and a
# person with no line 32 carries none. Clipping the basis at zero instead would
# move a loss carrier's passive amount onto a spouse with no pass-through
# activity (microcosm#1239).
_PERSON_OUTPUT_SIGNED_SUBSET_DISTRIBUTION_OUTPUTS = frozenset(
    {"passive_partnership_s_corp_income"}
)
_PERSON_OUTPUT_BOOLEAN_INCIDENCE_DISTRIBUTION_BASES = frozenset(
    {
        ("qualified_tuition_expenses", "is_full_time_college_student"),
        ("sstb_self_employment_income_before_lsr", "business_is_sstb"),
        ("sstb_unadjusted_basis_qualified_property", "business_is_sstb"),
        ("sstb_w2_wages_from_qualified_business", "business_is_sstb"),
    }
)
_PUF_EARNINGS_UNIVERSE_PERSON_OUTPUTS = frozenset(
    {
        *ACS_PUMS_EARNINGS_SOURCE_COLUMNS,
        "sstb_self_employment_income_before_lsr",
    }
)
_PUF_HOMEOWNER_UNIVERSE_PERSON_OUTPUTS = frozenset({"real_estate_taxes"})
_PUF_MORTGAGED_HOMEOWNER_UNIVERSE_PERSON_OUTPUTS = frozenset({"home_mortgage_interest"})
_PUF_MORTGAGED_HOMEOWNER_UNIVERSE_TAX_UNIT_OUTPUTS = frozenset(
    {
        "first_home_mortgage_balance",
        "first_home_mortgage_origination_year",
    }
)
_SPM_HOMEOWNER_TENURES = frozenset({"OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE"})
_SPM_MORTGAGED_TENURES = frozenset({"OWNER_WITH_MORTGAGE"})
_SPM_VALID_TENURES = frozenset(
    {"OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE", "RENTER"}
)
_HOUSEHOLD_HOMEOWNER_TENURES = frozenset({"OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT"})
_HOUSEHOLD_MORTGAGED_TENURES = frozenset({"OWNED_WITH_MORTGAGE"})
_HOUSEHOLD_VALID_TENURES = frozenset(
    {"NONE", "OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT", "RENTED"}
)
_PREDICTOR_LEAF_ALIASES: Mapping[str, tuple[str, ...]] = {
    "employment_income": ("employment_income_before_lsr",),
    "self_employment_income": ("self_employment_income_before_lsr",),
    "long_term_capital_gains": ("long_term_capital_gains_before_response",),
    "taxable_pension_income": (
        "taxable_private_pension_income",
        "taxable_public_pension_income",
    ),
    "social_security": (
        "social_security_retirement",
        "social_security_disability",
        "social_security_survivors",
        "social_security_dependents",
    ),
}

_FILING_STATUS_CODES = {
    "SINGLE": 1.0,
    "JOINT": 2.0,
    "SEPARATE": 3.0,
    "HEAD_OF_HOUSEHOLD": 4.0,
    "SURVIVING_SPOUSE": 5.0,
}
_PUF_MEDICAL_EXPENSE_CATEGORY_BREAKDOWNS = {
    "health_insurance_premiums_without_medicare_part_b": 0.453,
    "other_medical_expenses": 0.325,
    "over_the_counter_health_expenses": 0.085,
}
# The omitted 13.7% E17500 share represented reported Medicare Part B premiums.
# Do not redistribute it: the engine computes its distinct singular Part B output.
# Raw-PUF inputs of the archived partnership self-employment derivation
# (:func:`_puf_partnership_se_net_earnings_from_raw_columns`). All eight are
# required: a raw PUF carrying only some of them derives nothing, so the donor
# build fails closed instead of substituting a different quantity.
_PUF_PARTNERSHIP_SE_RAW_COLUMNS = (
    "E30400",
    "E30500",
    "E00900",
    "E02100",
    "E25920",
    "E25940",
    "E25960",
    "E25980",
)
# The archived pipeline's ``SE_DEDUCTION_FACTOR``: it treats E30400 and E30500
# as already multiplied by this factor and divides it back out.
_PUF_SE_NET_EARNINGS_FACTOR = 0.9235
_PUF_PREDICTOR_PREFIX = "puf_predictor_"


def clone_us_frame_for_puf_support(
    frame: Frame,
    *,
    channels: Sequence[str] = _DEFAULT_SUPPORT_CHANNELS,
    clone_attachment_fraction: float | None = None,
    clone_attachment_seed: int | None = None,
) -> Frame:
    """Clone a US frame into support channels for PUF detail imputation.

    Args:
        frame: A US-schema frame. A frame without support metadata follows the
            legacy ASEC expansion. A frame whose entity tables all carry
            native (clone-index zero) support provenance keeps its source
            channels unchanged while receiving one PUF-detail clone.
        channels: The canonical ``("asec", "puf_tax_detail")`` operator-role
            pair. Custom roles are rejected at this boundary because downstream
            operators accept only these two roles.
        clone_attachment_fraction: Optional seeded-attachment fraction in
            ``(0, 1]`` (microcosm#578 revision item 3).  When set — assembled
            frames only — the PUF clone arm attaches to a seeded whole-
            household sample of the spine: ``floor(fraction * households)``
            households keep their clone pair at half weight each, every other
            household keeps a single full-weight native lineage, and partial
            attachments carry a manifest binding fraction, seed, and the
            realized selection digest to the live rows.  ``None`` and exact
            ``1.0`` both return the ordinary full two-arm clone unchanged.
        clone_attachment_seed: Non-negative selection seed; required exactly
            when a fraction is given so the attachment identity is always
            explicit.

    Returns:
        A new frame with every entity table cloned once per support role, all
        structural IDs remapped consistently, and typed weights mass-conserved.
        Preassembled source-channel provenance is preserved.

    Raises:
        ValueError: If the frame is not US-schema, channel names are invalid,
            metadata is partial or already operated, an ID remapping would
            collide, or the attachment configuration is invalid.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("PUF support expansion currently requires the US schema.")
    support_channels = _validate_channels(channels)
    has_assembly_provenance = _has_native_assembly_provenance(frame)
    if (clone_attachment_fraction is None) != (clone_attachment_seed is None):
        raise ValueError(
            "clone_attachment_fraction and clone_attachment_seed must be "
            "provided together; a seeded attachment identity is never implicit."
        )
    if clone_attachment_fraction is not None:
        if not has_assembly_provenance:
            raise ValueError(
                "Seeded clone attachment requires an assembled frame with "
                "native support provenance."
            )
        if (
            isinstance(clone_attachment_fraction, bool)
            or not isinstance(clone_attachment_fraction, (int, float))
            or not np.isfinite(clone_attachment_fraction)
            or not 0.0 < float(clone_attachment_fraction) <= 1.0
        ):
            raise ValueError(
                "clone_attachment_fraction must be a finite number in (0, 1]; "
                f"got {clone_attachment_fraction!r}."
            )
        if (
            isinstance(clone_attachment_seed, bool)
            or not isinstance(clone_attachment_seed, int)
            or clone_attachment_seed < 0
        ):
            raise ValueError(
                "clone_attachment_seed must be a non-negative integer; got "
                f"{clone_attachment_seed!r}."
            )
    if has_assembly_provenance:
        validate_assembly_provenance(
            frame,
            boundary="PUF support clone entry",
        )
        if support_channels != _DEFAULT_SUPPORT_CHANNELS:
            raise ValueError(
                "Preassembled spine frames use the canonical native/PUF clone "
                "roles; custom support channels are not accepted."
            )
    else:
        _reject_metadata_collisions(frame, support_channels)
    id_multiplier = _id_multiplier_for_frame(frame)

    tables: dict[str, pd.DataFrame] = {}
    for entity in frame.entities:
        if has_assembly_provenance:
            tables[entity] = _clone_preassembled_entity_table(
                frame.table(entity),
                entity=entity,
                schema=frame.schema,
                id_multiplier=id_multiplier,
            )
        else:
            tables[entity] = _clone_entity_table(
                frame.table(entity),
                entity=entity,
                schema=frame.schema,
                channels=support_channels,
                id_multiplier=id_multiplier,
            )
    for link_name in frame.links:
        tables[link_name] = _clone_link_table(
            frame.link(link_name),
            link_name=link_name,
            schema=frame.schema,
            clone_count=len(support_channels),
            id_multiplier=id_multiplier,
        )

    weights = {
        entity: Weights(
            values=np.tile(
                frame.weights_for(entity).values / len(support_channels),
                len(support_channels),
            ),
            kind=frame.weights_for(entity).kind,
        )
        for entity in frame.weighted_entities
    }
    strata = pd.concat(
        [frame.strata.copy() for _channel in support_channels],
        ignore_index=True,
    )
    result = Frame(
        tables,
        frame.schema,
        weights,
        strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )
    if has_assembly_provenance:
        validate_assembly_provenance(
            result,
            boundary="PUF support clone output",
        )
    if clone_attachment_fraction is not None:
        assert clone_attachment_seed is not None  # validated at entry
        if float(clone_attachment_fraction) == 1.0:
            validate_puf_clone_attachment(
                result,
                boundary="PUF support full-clone identity output",
                expected_fraction=float(clone_attachment_fraction),
                expected_seed=clone_attachment_seed,
            )
            return result
        result = _attach_clone_arm_to_seeded_sample(
            result,
            fraction=clone_attachment_fraction,
            seed=clone_attachment_seed,
        )
        validate_assembly_provenance(
            result,
            boundary="PUF support clone attachment output",
        )
        validate_puf_clone_attachment(
            result,
            boundary="PUF support clone attachment output",
            expected_fraction=float(clone_attachment_fraction),
            expected_seed=clone_attachment_seed,
        )
    return result


def _attach_clone_arm_to_seeded_sample(
    cloned: Frame,
    *,
    fraction: float,
    seed: int,
) -> Frame:
    """Keep the PUF clone pair on a seeded household sample only.

    Operates on the full two-arm clone so the selected pairs are byte-
    identical to the full expansion: the detail lineages of unselected
    households are dropped whole (via :meth:`Frame.select`) and those
    households' native weights are restored to their pre-clone values.
    Mass is conserved: selected households carry half weight on each arm,
    unselected households carry full weight on their native lineage.
    """

    household = cloned.table("household")
    household_clone = household[support_clone_index_column("household")]
    household_source = household[support_source_id_column("household")]
    native_source_ids = np.sort(
        household_source.loc[household_clone.eq(0)].to_numpy(dtype=np.int64)
    )
    eligible = int(len(native_source_ids))
    requested = int(np.floor(fraction * eligible))
    if requested < 1:
        raise ValueError(
            f"clone_attachment_fraction {fraction!r} floors to zero households "
            f"(floor(fraction * eligible) with eligible={eligible}); the PUF "
            "pass requires at least one attached household."
        )
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(native_source_ids, size=requested, replace=False))
    selected_set = frozenset(int(value) for value in selected)

    person = cloned.table("person")
    person_clone = person[support_clone_index_column("person")]
    person_household_source = _person_household_source_ids(cloned)
    keep_person = person_clone.eq(0).to_numpy() | np.isin(
        person_household_source, selected
    )
    trimmed = cloned.select(keep_person)

    trimmed_household = trimmed.table("household")
    trimmed_clone = trimmed_household[support_clone_index_column("household")]
    trimmed_source = trimmed_household[support_source_id_column("household")]
    restored = np.array(
        trimmed.weights_for("household").values,
        dtype=np.float64,
        copy=True,
    )
    unattached_native = (
        trimmed_clone.eq(0) & ~trimmed_source.isin(list(selected_set))
    ).to_numpy()
    restored[unattached_native] *= 2.0
    weights = {
        entity: trimmed.weights_for(entity) for entity in trimmed.weighted_entities
    }
    weights["household"] = Weights(restored, trimmed.weights_for("household").kind)

    manifest = {
        PUF_CLONE_ATTACHMENT_MANIFEST_KEY: {
            "version": _PUF_CLONE_ATTACHMENT_MANIFEST_VERSION,
            "clone_attachment_fraction": float(fraction),
            "clone_attachment_seed": int(seed),
            "eligible_household_count": eligible,
            "requested_household_count": requested,
            "realized_household_count": requested,
            "exact_count_rule": "floor(fraction * eligible)",
            "selected_household_source_ids_sha256": _source_ids_sha256(selected),
        }
    }
    trimmed_metadata = {**trimmed.metadata, **manifest}
    # ``trimmed`` is the frame ``select`` just built for this function, and it
    # is discarded here, so the result stores its tables without copying
    # them, with the restored household weights.
    return Frame.adopt(
        {entity: trimmed.table(entity) for entity in trimmed.entities},
        trimmed.schema,
        weights,
        trimmed.strata,
        mass_log=trimmed.mass_log,
        metadata=trimmed_metadata,
    )


def _person_household_source_ids(frame: Frame) -> np.ndarray:
    """Map each person row to its household's assembly-unique source ID."""

    household = frame.table("household")
    lookup = pd.Series(
        household[support_source_id_column("household")].to_numpy(),
        index=household["household_id"].to_numpy(),
    )
    mapped = frame.table("person")["person_household_id"].map(lookup)
    if mapped.isna().any():
        raise ValueError(
            "Clone attachment cannot resolve household source IDs for "
            f"{int(mapped.isna().sum())} person row(s)."
        )
    return mapped.to_numpy(dtype=np.int64)


def bind_puf_clone_attachment_tail_descendant(
    frame: Frame,
    *,
    attachment_receipt: Mapping[str, Any],
    tail_manifest: Mapping[str, Any],
) -> Frame:
    """Bind a clone-2 tail split into the live attachment identity.

    The initial attachment contract proves equal native/clone-1 weights.  A
    capital-gains-tail split intentionally moves part of clone-1's weight to
    clone 2, so retaining the version-1 receipt would make the live frame fail
    its own identity validator.  Version 2 binds the tail manifest and the
    exact clone-2 lineage inventory; its live invariant is native weight equal
    to the sum of clone-1 and clone-2 weights for every attached household.
    """

    if not isinstance(attachment_receipt, Mapping):
        raise TypeError("Clone attachment receipt must be a mapping.")
    if not isinstance(tail_manifest, Mapping):
        raise TypeError("PUF tail manifest must be a mapping.")
    records = tail_manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("PUF tail descendant binding requires nonempty records.")
    try:
        record_source_ids = np.sort(
            np.asarray(
                [int(record["recipient_household_source_id"]) for record in records],
                dtype=np.int64,
            )
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "PUF tail descendant records have malformed household lineage."
        ) from error
    if len(np.unique(record_source_ids)) != len(record_source_ids):
        raise ValueError("PUF tail descendant household lineages must be unique.")

    household = frame.table("household")
    clone_index = pd.to_numeric(
        household[support_clone_index_column("household")], errors="raise"
    ).astype("int64")
    live_source_ids = np.sort(
        household.loc[
            clone_index.eq(2),
            support_source_id_column("household"),
        ].to_numpy(dtype=np.int64)
    )
    if not np.array_equal(live_source_ids, record_source_ids):
        raise ValueError(
            "PUF tail descendant manifest lineages differ from live clone-2 households."
        )

    required_attachment_fields = {
        "clone_attachment_fraction",
        "clone_attachment_seed",
        "eligible_household_count",
        "requested_household_count",
        "realized_household_count",
        "selected_household_source_ids_sha256",
    }
    missing = sorted(required_attachment_fields - set(attachment_receipt))
    if missing:
        raise ValueError(
            f"PUF tail descendant attachment receipt is missing {missing}."
        )
    tail_manifest_sha256 = tail_manifest.get("manifest_sha256")
    stage = tail_manifest.get("stage")
    if not isinstance(tail_manifest_sha256, str) or not isinstance(stage, str):
        raise ValueError("PUF tail descendant manifest identity is malformed.")

    descendant_manifest = {
        **dict(attachment_receipt),
        "version": _PUF_CLONE_ATTACHMENT_TAIL_DESCENDANT_MANIFEST_VERSION,
        "exact_count_rule": "floor(fraction * eligible)",
        "post_attachment_transform": {
            "stage": stage,
            "tail_clone_index": 2,
            "tail_manifest_sha256": tail_manifest_sha256,
            "tail_household_count": int(len(record_source_ids)),
            "tail_household_source_ids_sha256": _source_ids_sha256(record_source_ids),
        },
    }
    descendant = frame.replace_tables(
        metadata={
            **frame.metadata,
            PUF_CLONE_ATTACHMENT_MANIFEST_KEY: descendant_manifest,
        },
    )
    validate_puf_clone_attachment(
        descendant,
        boundary="PUF clone attachment tail descendant",
        expected_fraction=float(descendant_manifest["clone_attachment_fraction"]),
        expected_seed=int(descendant_manifest["clone_attachment_seed"]),
    )
    return descendant


def validate_puf_clone_attachment(
    frame: Frame,
    *,
    boundary: str,
    expected_fraction: float | None = None,
    expected_seed: int | None = None,
) -> Mapping[str, Any]:
    """Validate the clone-attachment manifest against live clone lineages.

    The realized clone-pair count, the selection digest over live detail-arm
    household source IDs, the floor rule, and per-pair weight symmetry must
    all match the manifest; any mutation of the sample, the counts, or the
    manifest fails closed with a named error.  An explicitly expected full
    attachment uses the metadata-symmetric ordinary clone instead: exact
    native/detail household lineage and pair-weight identity are validated
    and returned as an out-of-frame authority receipt.
    """

    if (expected_fraction is None) != (expected_seed is None):
        raise ValueError(
            f"{boundary}: expected clone attachment fraction and seed must be "
            "provided together."
        )
    if expected_fraction is not None:
        if (
            isinstance(expected_fraction, bool)
            or not isinstance(expected_fraction, (int, float))
            or not np.isfinite(expected_fraction)
            or not 0.0 < float(expected_fraction) <= 1.0
        ):
            raise ValueError(
                f"{boundary}: expected clone attachment fraction must be a "
                f"finite number in (0, 1], got {expected_fraction!r}."
            )
        if (
            isinstance(expected_seed, bool)
            or not isinstance(expected_seed, int)
            or expected_seed < 0
        ):
            raise ValueError(
                f"{boundary}: expected clone attachment seed must be a "
                f"non-negative integer, got {expected_seed!r}."
            )

    manifest = frame.metadata.get(PUF_CLONE_ATTACHMENT_MANIFEST_KEY)
    if (
        expected_fraction is not None
        and float(expected_fraction) == 1.0
        and manifest is None
    ):
        return _validate_full_clone_identity(
            frame,
            boundary=boundary,
            expected_seed=expected_seed,
        )
    if manifest is None:
        raise ValueError(
            f"{boundary}: clone attachment manifest "
            f"{PUF_CLONE_ATTACHMENT_MANIFEST_KEY!r} is absent."
        )
    if (
        expected_fraction is not None
        and float(expected_fraction) == 1.0
        and (
            not isinstance(manifest, Mapping)
            or manifest.get("version")
            != _PUF_CLONE_ATTACHMENT_TAIL_DESCENDANT_MANIFEST_VERSION
        )
    ):
        raise ValueError(
            f"{boundary}: full-clone metadata symmetry failed: attachment "
            "manifest must be absent before the tail split."
        )
    if not isinstance(manifest, Mapping) or manifest.get("version") not in (
        _SUPPORTED_PUF_CLONE_ATTACHMENT_MANIFEST_VERSIONS
    ):
        raise ValueError(f"{boundary}: clone attachment manifest is malformed.")
    version = int(manifest["version"])
    if expected_fraction is not None and float(expected_fraction) == 1.0:
        if version != _PUF_CLONE_ATTACHMENT_TAIL_DESCENDANT_MANIFEST_VERSION:
            raise ValueError(
                f"{boundary}: full-clone metadata symmetry failed: attachment "
                "manifest must be absent before the tail split."
            )
    fraction = manifest.get("clone_attachment_fraction")
    if not isinstance(fraction, float) or isinstance(fraction, bool):
        raise ValueError(
            f"{boundary}: clone attachment fraction must be a float, got {fraction!r}."
        )
    seed = manifest.get("clone_attachment_seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(
            f"{boundary}: clone attachment seed must be a non-negative "
            f"integer, got {seed!r}."
        )
    if expected_fraction is not None and fraction != float(expected_fraction):
        raise ValueError(
            f"{boundary}: clone attachment fraction {fraction!r} differs from "
            f"the expected fraction {float(expected_fraction)!r}."
        )
    if expected_seed is not None and seed != expected_seed:
        raise ValueError(
            f"{boundary}: clone attachment seed {seed!r} differs from the "
            f"expected seed {expected_seed!r}."
        )

    household = frame.table("household")
    clone_index = household[support_clone_index_column("household")]
    source_ids = household[support_source_id_column("household")]
    native = clone_index.eq(0)
    detail = clone_index.eq(PUF_TAX_DETAIL_CLONE_INDEX)
    eligible = int(native.sum())
    if int(manifest.get("eligible_household_count", -1)) != eligible:
        raise ValueError(
            f"{boundary}: live eligible household count {eligible} differs "
            "from the clone attachment manifest "
            f"{manifest.get('eligible_household_count')!r}."
        )
    requested = int(manifest.get("requested_household_count", -1))
    if requested != int(np.floor(float(fraction) * eligible)):
        raise ValueError(
            f"{boundary}: clone attachment requested count {requested} "
            "violates floor(fraction * eligible) for "
            f"fraction={fraction!r}, eligible={eligible}."
        )
    realized = int(manifest.get("realized_household_count", -1))
    live_detail_ids = np.sort(source_ids.loc[detail].to_numpy(dtype=np.int64))
    if realized != requested or int(detail.sum()) != realized:
        raise ValueError(
            f"{boundary}: live attached clone-pair count {int(detail.sum())} "
            f"differs from the manifest's realized attachment count "
            f"{realized} (requested {requested})."
        )
    live_sha = _source_ids_sha256(live_detail_ids)
    if live_sha != manifest.get("selected_household_source_ids_sha256"):
        raise ValueError(
            f"{boundary}: live attached-household selection digest {live_sha} "
            "differs from the clone attachment manifest digest "
            f"{manifest.get('selected_household_source_ids_sha256')!r}."
        )
    native_ids = set(source_ids.loc[native].to_numpy(dtype=np.int64).tolist())
    orphaned = [int(value) for value in live_detail_ids if int(value) not in native_ids]
    if orphaned:
        raise ValueError(
            f"{boundary}: {len(orphaned)} attached clone lineage(s) have no "
            f"native partner (first: {orphaned[:5]})."
        )

    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    pair_frame = pd.DataFrame(
        {
            "source_id": source_ids.to_numpy(dtype=np.int64),
            "clone_index": clone_index.to_numpy(),
            "weight": weights,
        }
    )
    attached = pair_frame[pair_frame["source_id"].isin(live_detail_ids)]
    duplicated_roles = attached.duplicated(["source_id", "clone_index"], keep=False)
    if duplicated_roles.any():
        raise ValueError(
            f"{boundary}: attached clone lineages contain duplicate household roles."
        )
    by_pair = attached.pivot_table(
        index="source_id",
        columns="clone_index",
        values="weight",
        aggfunc="sum",
    )
    if version == _PUF_CLONE_ATTACHMENT_MANIFEST_VERSION:
        unexpected_roles = sorted(
            set(pd.to_numeric(clone_index, errors="raise").astype("int64"))
            - {0, PUF_TAX_DETAIL_CLONE_INDEX}
        )
        if unexpected_roles:
            raise ValueError(
                f"{boundary}: version-1 attachment has unauthorized clone "
                f"roles {unexpected_roles}."
            )
        if not np.allclose(
            by_pair[0].to_numpy(dtype=np.float64),
            by_pair[PUF_TAX_DETAIL_CLONE_INDEX].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=0.0,
        ):
            raise ValueError(
                f"{boundary}: attached clone pairs must split household mass "
                "evenly between the native and detail arms."
            )
        return manifest

    transform = manifest.get("post_attachment_transform")
    if not isinstance(transform, Mapping):
        raise ValueError(
            f"{boundary}: tail-descendant attachment transform is malformed."
        )
    expected_transform_fields = {
        "stage",
        "tail_clone_index",
        "tail_manifest_sha256",
        "tail_household_count",
        "tail_household_source_ids_sha256",
    }
    if set(transform) != expected_transform_fields:
        raise ValueError(
            f"{boundary}: tail-descendant attachment transform fields are malformed."
        )
    if transform["tail_clone_index"] != 2:
        raise ValueError(
            f"{boundary}: tail-descendant attachment must use clone index 2."
        )
    stage = transform["stage"]
    tail_sha = transform["tail_manifest_sha256"]
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError(f"{boundary}: tail-descendant stage is malformed.")
    if (
        not isinstance(tail_sha, str)
        or len(tail_sha) != 64
        or any(character not in "0123456789abcdef" for character in tail_sha)
    ):
        raise ValueError(f"{boundary}: tail-descendant manifest SHA-256 is malformed.")
    all_roles = set(pd.to_numeric(clone_index, errors="raise").astype("int64"))
    unexpected_roles = sorted(all_roles - {0, PUF_TAX_DETAIL_CLONE_INDEX, 2})
    if unexpected_roles:
        raise ValueError(
            f"{boundary}: tail-descendant attachment has unauthorized clone "
            f"roles {unexpected_roles}."
        )
    tail = clone_index.eq(2)
    live_tail_ids = np.sort(source_ids.loc[tail].to_numpy(dtype=np.int64))
    if int(transform["tail_household_count"]) != len(live_tail_ids):
        raise ValueError(
            f"{boundary}: live tail household count {len(live_tail_ids)} differs "
            "from the tail-descendant attachment transform."
        )
    live_tail_sha = _source_ids_sha256(live_tail_ids)
    if live_tail_sha != transform["tail_household_source_ids_sha256"]:
        raise ValueError(
            f"{boundary}: live tail household lineage digest differs from the "
            "tail-descendant attachment transform."
        )
    orphaned_tail = sorted(set(live_tail_ids) - set(live_detail_ids))
    if orphaned_tail:
        raise ValueError(
            f"{boundary}: tail clone lineages have no attached detail parent: "
            f"{orphaned_tail[:5]}."
        )
    by_pair = by_pair.reindex(
        index=live_detail_ids,
        columns=[0, PUF_TAX_DETAIL_CLONE_INDEX, 2],
        fill_value=0.0,
    ).fillna(0.0)
    if not np.allclose(
        by_pair[0].to_numpy(dtype=np.float64),
        by_pair[PUF_TAX_DETAIL_CLONE_INDEX].to_numpy(dtype=np.float64)
        + by_pair[2].to_numpy(dtype=np.float64),
        rtol=1e-12,
        atol=0.0,
    ):
        raise ValueError(
            f"{boundary}: tail-descendant clone lineages must conserve each "
            "native household's weight across clone 1 and clone 2."
        )
    return manifest


def _validate_full_clone_identity(
    frame: Frame,
    *,
    boundary: str,
    expected_seed: int,
) -> Mapping[str, Any]:
    """Receipt exact full-clone coverage without mutating frame metadata."""

    household = frame.table("household")
    clone_index = household[support_clone_index_column("household")]
    source_ids = household[support_source_id_column("household")]
    native = clone_index.eq(0)
    detail = clone_index.eq(PUF_TAX_DETAIL_CLONE_INDEX)
    weights = frame.weights_for("household").values

    native_ids = source_ids.loc[native].to_numpy(dtype=np.int64)
    detail_ids = source_ids.loc[detail].to_numpy(dtype=np.int64)
    native_order = np.argsort(native_ids, kind="stable")
    detail_order = np.argsort(detail_ids, kind="stable")
    ordered_native_ids = native_ids[native_order]
    ordered_detail_ids = detail_ids[detail_order]
    native_weights = np.ascontiguousarray(weights[native.to_numpy()][native_order])
    detail_weights = np.ascontiguousarray(weights[detail.to_numpy()][detail_order])

    lineages_exact = (
        bool((native | detail).all())
        and len(ordered_native_ids) == len(ordered_detail_ids)
        and len(np.unique(ordered_native_ids)) == len(ordered_native_ids)
        and len(np.unique(ordered_detail_ids)) == len(ordered_detail_ids)
        and np.array_equal(ordered_native_ids, ordered_detail_ids)
    )
    weights_exact = (
        native_weights.dtype == detail_weights.dtype
        and native_weights.shape == detail_weights.shape
        and native_weights.tobytes(order="C") == detail_weights.tobytes(order="C")
    )
    if not lineages_exact or not weights_exact:
        raise ValueError(
            f"{boundary}: full-clone identity failed: native/detail household "
            "lineages or pair weights are not exact."
        )

    return {
        "authority_form": "full_clone_identity_no_manifest",
        "clone_attachment_fraction": 1.0,
        "clone_attachment_seed": expected_seed,
        "eligible_household_count": len(ordered_native_ids),
        "requested_household_count": len(ordered_native_ids),
        "realized_household_count": len(ordered_detail_ids),
        "exact_count_rule": "full native/detail identity",
        "selected_household_source_ids_sha256": _source_ids_sha256(ordered_detail_ids),
    }


def _source_ids_sha256(ids: np.ndarray) -> str:
    payload = json.dumps(
        [int(value) for value in np.asarray(ids).tolist()],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def puf_tax_unit_donor_from_arrays(
    arrays: Mapping[str, Sequence[Any]],
    *,
    adjusted_gross_income: Sequence[Any] | None = None,
    schedule_e_partnership_s_corp: Mapping[str, Sequence[Any]] | None = None,
    person_outputs: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    tax_unit_outputs: Sequence[str] = PUF_TAX_DETAIL_NATIONAL_TAX_UNIT_OUTPUTS,
    donor_build_summary: dict[str, object] | None = None,
    donor_aging: UsPufDonorAging | None = None,
) -> pd.DataFrame:
    """Build a tax-unit donor table from processed PUF array columns.

    The processed PUF array artifact stores person-grain and tax-unit-grain
    arrays in one HDF file. This helper reduces person-grain PUF variables to
    tax-unit aggregates so the shared QRF imputer can fit one tax-unit model
    and later distribute person outputs over the cloned CPS people.

    An aggregate is the filer's and spouse's: the archived generator divides a
    return between the two and writes zero for every dependent's amounts
    (``datasets/puf/puf.py`` of the retired US data package, at 42ed5d45).
    Adding up every person of a unit therefore gives the return's total.

    Args:
        arrays: Mapping from column name to array-like values.
        adjusted_gross_income: Explicit tax-unit-grain AGI used to select the
            published TY2015 SOI Table 2.1 component share for each record.
            Required whenever the processed PUF carries nonzero E19200.
        schedule_e_partnership_s_corp: Tax-unit-grain Schedule E line 32 by
            entity (``partnership_income`` and ``s_corp_income``) and their
            passive subset (``passive_partnership_s_corp_income``) aligned to
            ``tax_unit_id``, from
            :func:`~microcosm.build.us_runtime.puf_source_schedule_e.source_year_puf_partnership_s_corp_income`.
            The processed artifact has neither line 32 nor its entity split,
            so a processed donor that requests any of these leaves must supply
            it (microcosm#1239, #1258).
        person_outputs: Person-grain PE input variables to aggregate by tax
            unit.
        tax_unit_outputs: Return totals to carry or derive, including the
            temporary self-employed health deduction.
        donor_build_summary: Optional mutable sink for donor-construction
            provenance. When supplied, receives the field-local mortgage
            quarantine cohort and per-field removed masses, and the aging
            receipt under ``donor_aging``.
        donor_aging: The declared aging to the build year
            (:func:`~microcosm.build.us_runtime.puf_donor_aging.prepare_us_puf_donor_aging`,
            microcosm#1248). It runs after the E19200 split and before every
            step that reads donor levels: the capital-gains metrics, the
            mortgage quarantine's removed masses and the predictors. The
            mortgage screen keeps the stored value. ``None`` keeps the stored
            levels (unit tests of the table's construction).

    Returns:
        A tax-unit donor DataFrame with numeric predictors, requested outputs,
        and a ``weight`` column.
    """

    _require_array_columns(
        arrays,
        ["tax_unit_id", "household_weight", "filing_status", "person_tax_unit_id"],
        label="PUF arrays",
    )
    tax_unit_id = _numeric_array(arrays["tax_unit_id"]).astype("int64")
    person_tax_unit_id = _numeric_array(arrays["person_tax_unit_id"]).astype("int64")

    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": tax_unit_id,
            "weight": _numeric_array(arrays["household_weight"]),
            "filing_status_code": _filing_status_codes(arrays["filing_status"]),
        }
    )
    if adjusted_gross_income is not None:
        # Strict conversion (PR #561 review findings, rounds 1-2):
        # _numeric_array coerces nonnumeric/NaN to 0.0, and errors="raise"
        # alone is parse-strict but not real-number-strict — datetime and
        # timedelta arrays (including NaT) convert to finite epoch/sentinel
        # integers, complex drops its imaginary part, and booleans pass.
        # Any of those would route records to the wrong AGI band with the
        # finiteness check below none the wiser, so non-real dtypes are
        # rejected up front. NaN/inf survive strict conversion and fail the
        # explicit check.
        agi_series = pd.Series(adjusted_gross_income)
        if agi_series.dtype.kind not in "iufO":
            raise TypeError(
                "adjusted_gross_income must be real-valued; got dtype "
                f"{agi_series.dtype}."
            )
        if agi_series.dtype.kind == "O":
            # Element screen (PR #561 review, round 3): object and
            # categorical arrays reach the strict parse below with kind
            # "O", where object-wrapped booleans become 1.0/0.0 and
            # object-wrapped complex keeps its real part with only a
            # warning. Allow only element types whose float conversion is
            # faithful: real numbers, Decimal, strings (strict-parsed),
            # and missing values (which fail the finiteness check).
            inferred = pd.api.types.infer_dtype(agi_series, skipna=True)
            if inferred not in {
                "integer",
                "floating",
                "mixed-integer-float",
                "decimal",
                "string",
                "empty",
            }:
                raise TypeError(
                    f"adjusted_gross_income must be real-valued; got {inferred} values."
                )
        agi = pd.to_numeric(agi_series, errors="raise").to_numpy(dtype=np.float64)
        if len(agi) != len(tax_unit_id):
            raise ValueError(
                "adjusted_gross_income must align one-for-one with tax_unit_id."
            )
        if not np.isfinite(agi).all():
            raise ValueError("adjusted_gross_income must contain only finite values.")
        tax_unit[_E19200_AGI_BAND_COLUMN] = agi
        # Preserve the source-year value solely as donor provenance for the
        # post-QRF capital-gains tail transfer. QRF preparation selects an
        # explicit predictor/output surface, so this never becomes a modeled
        # carrier or a shipped PolicyEngine input.
        tax_unit[PUF_DONOR_SOURCE_ADJUSTED_GROSS_INCOME_COLUMN] = agi
    person = pd.DataFrame({"tax_unit_id": person_tax_unit_id})
    reserved_outputs = {
        _MORTGAGE_OUTLIER_SCREEN_COLUMN,
        _E19200_AGI_BAND_COLUMN,
    }
    requested_reserved = reserved_outputs.intersection(
        (*person_outputs, *tax_unit_outputs)
    )
    if requested_reserved:
        raise ValueError(
            f"{sorted(requested_reserved)!r} are reserved for donor E19200 "
            "processing and cannot be requested outputs."
        )
    raw_home_mortgage_interest = _person_source_values(
        arrays,
        "home_mortgage_interest",
    )
    if raw_home_mortgage_interest is not None:
        person[_MORTGAGE_OUTLIER_SCREEN_COLUMN] = raw_home_mortgage_interest

    engine = _formula_owned_engine()
    assert_formula_owned_blocklist_current(engine)
    _reject_formula_owned_outputs(person_outputs, tax_unit_outputs, engine=engine)
    person_source_columns = set(person_outputs)
    if "interest_deduction" in tax_unit_outputs:
        person_source_columns.add("home_mortgage_interest")
    for output in sorted(person_source_columns):
        if output in EDUCATION_TOTALS:
            continue
        source = _person_source_values(arrays, output)
        if source is not None:
            person[output] = source

    if set(EDUCATION_TOTALS).intersection(person_outputs):
        if donor_aging is None or not set(EDUCATION_TOTALS).issubset(person_outputs):
            raise ValueError(
                "Both education draws require aligned TY2015 source fields."
            )
        # The aging gate checks this component before replacing it with
        # both source tuition amounts. Never read processed credit dollars.
        # The processed artifact also names that amount by its engine leaf.
        deduction = "E03230" if "E03230" in arrays else TUITION
        _require_array_columns(arrays, [deduction], label="Processed PUF deduction")
        processed = np.asarray(arrays[deduction], dtype=np.float64)
        if not np.isfinite(processed).all():
            raise ValueError("The processed tuition deduction must be finite.")
        if processed.shape == person_tax_unit_id.shape:
            person[LLC_TOTAL] = processed
        elif processed.shape == tax_unit_id.shape:
            tax_unit[LLC_TOTAL] = processed
        else:
            raise ValueError("The processed tuition deduction has an unknown grain.")
        tax_unit[AOTC_TOTAL] = 0.0
    grouped = person.groupby("tax_unit_id", sort=False).sum(numeric_only=True)
    tax_unit = tax_unit.join(grouped, on="tax_unit_id")
    tax_unit["tax_unit_person_count"] = (
        person.groupby("tax_unit_id", sort=False).size().reindex(tax_unit_id).to_numpy()
    )
    donor_demographics = _puf_donor_demographics(arrays, tax_unit_id)
    if donor_demographics is not None:
        for column in PUF_TAX_DETAIL_DEMOGRAPHIC_SOURCES:
            tax_unit[column] = donor_demographics[column].to_numpy(dtype=np.float64)
    for output in person_outputs:
        if output in tax_unit.columns:
            continue
        source = _PERSON_OUTPUT_TAX_UNIT_GRAIN_SOURCES.get(output)
        if source is None or source not in arrays:
            continue
        values = _numeric_array(arrays[source])
        if len(values) == len(tax_unit_id):
            tax_unit[output] = values

    for output in tax_unit_outputs:
        values = _tax_unit_source_values(arrays, tax_unit_id, output, grouped)
        if values is not None:
            tax_unit[output] = values

    if schedule_e_partnership_s_corp is not None:
        _attach_schedule_e_partnership_s_corp(
            tax_unit,
            schedule_e_partnership_s_corp,
            person_outputs=person_outputs,
        )

    required_outputs = [*person_outputs, *tax_unit_outputs]
    missing = [column for column in required_outputs if column not in tax_unit.columns]
    if missing:
        raise ValueError(f"PUF donor cannot derive requested output(s): {missing}.")

    for column in tax_unit.columns:
        if column == "tax_unit_id":
            continue
        tax_unit[column] = pd.to_numeric(tax_unit[column], errors="coerce").fillna(0.0)
    mortgage_quarantine_mask = np.zeros(len(tax_unit), dtype=bool)
    if _MORTGAGE_OUTLIER_SCREEN_COLUMN in tax_unit:
        # Threshold the grouped RAW person value: thresholding the carved
        # mortgage value at the same literal would miss corrupt rows in the
        # $10M-to-$10.75M raw band. Keep the mask while the E19200 split
        # materializes both conserving components, then quarantine only those
        # implicated fields so unrelated donor values remain available.
        mortgage_quarantine_mask = (
            tax_unit[_MORTGAGE_OUTLIER_SCREEN_COLUMN].to_numpy(
                dtype=np.float64,
                copy=False,
            )
            >= US_PUF_DONOR_MORTGAGE_OUTLIER_CEILING
        )
    # Keep the split BEFORE _add_predictor_aliases: no mortgage predictor alias
    # exists today, but if one is ever added it must derive from the decomposed
    # column (aliases skip already-present columns, so a post-alias split would
    # leave a stale total-interest predictor copy).
    _split_us_puf_e19200_components(tax_unit)
    if donor_aging is not None:
        # Age every output once, to the build year, before any step reads a
        # donor level (microcosm#1248). The aging reads the two E19200
        # components after the split, at the stored level its gate checks.
        # The mortgage mask above keeps the stored value.
        tax_unit = donor_aging.apply(
            tax_unit,
            columns=required_outputs,
            donor_build_summary=donor_build_summary,
        )
    if donor_build_summary is not None and set(PUF_SCHEDULE_D_JOINT_COLUMNS).issubset(
        tax_unit.columns
    ):
        donor_build_summary["capital_gains_before_mortgage_screen"] = (
            puf_processed_capital_gains_stage(tax_unit)
        )
    _quarantine_us_puf_mortgage_fields(
        tax_unit,
        mortgage_quarantine_mask,
        donor_build_summary=donor_build_summary,
    )
    _add_predictor_aliases(tax_unit, PUF_TAX_DETAIL_DEFAULT_PREDICTORS)
    return tax_unit


_SCHEDULE_E_DONOR_OUTPUTS = SCHEDULE_E_DONOR_OUTPUTS


def _attach_schedule_e_partnership_s_corp(
    tax_unit: pd.DataFrame,
    schedule_e: Mapping[str, Sequence[Any]],
    *,
    person_outputs: Sequence[str],
) -> None:
    """Carry source-year Schedule E line 32 by entity and its passive subset.

    The three leaves must be supplied together, aligned to ``tax_unit_id`` and
    finite. A leaf the arrays already derived (a stored leaf or raw Schedule E
    fields) is a second source for the same value and is refused rather than
    silently overwritten.
    """

    supplied = set(schedule_e)
    if supplied != set(_SCHEDULE_E_DONOR_OUTPUTS):
        raise ValueError(
            "Schedule E donor supplement must carry exactly "
            f"{list(_SCHEDULE_E_DONOR_OUTPUTS)}; got {sorted(supplied)}."
        )
    for output in _SCHEDULE_E_DONOR_OUTPUTS:
        values = np.asarray(schedule_e[output], dtype=np.float64)
        if values.ndim != 1 or len(values) != len(tax_unit):
            raise ValueError(
                f"Schedule E donor supplement {output!r} must align one-for-one "
                "with tax_unit_id."
            )
        if not np.isfinite(values).all():
            raise ValueError(f"Schedule E donor supplement {output!r} must be finite.")
        if output not in person_outputs:
            continue
        if output in tax_unit.columns:
            raise ValueError(
                f"PUF arrays already derive {output!r}; the Schedule E donor "
                "supplement would be a second source for it."
            )
        tax_unit[output] = values


def _quarantine_us_puf_mortgage_fields(
    donor: pd.DataFrame,
    quarantine_mask: np.ndarray,
    *,
    donor_build_summary: dict[str, object] | None,
) -> None:
    """Zero only E19200-derived fields and record removed donor mass."""

    mask = np.asarray(quarantine_mask, dtype=bool)
    if mask.ndim != 1 or len(mask) != len(donor):
        raise ValueError(
            "PUF mortgage quarantine mask must align one-for-one with donor rows."
        )
    weights = donor["weight"].to_numpy(dtype=np.float64, copy=False)
    has_capital_gains = set(PUF_SCHEDULE_D_JOINT_COLUMNS).issubset(donor.columns)
    capital_gains_before = (
        puf_capital_gains_joint_metrics(donor, mask=mask) if has_capital_gains else None
    )
    fields: dict[str, dict[str, float | int]] = {}
    for column in US_PUF_DONOR_MORTGAGE_QUARANTINE_FIELDS:
        if column not in donor:
            continue
        values = donor[column].to_numpy(dtype=np.float64, copy=False)
        screened_values = values[mask]
        screened_weights = weights[mask]
        nonzero = screened_values != 0.0
        positive = screened_values > 0.0
        negative = screened_values < 0.0
        fields[column] = {
            "screened_record_count": int(mask.sum()),
            "screened_nonzero_record_count": int(nonzero.sum()),
            "screened_weight": float(screened_weights.sum()),
            "screened_unweighted_signed_mass": float(screened_values.sum()),
            "screened_weighted_signed_mass": float(
                np.dot(screened_values, screened_weights)
            ),
            "screened_weighted_absolute_mass": float(
                np.dot(np.abs(screened_values), screened_weights)
            ),
            "screened_weighted_positive_mass": float(
                np.dot(screened_values[positive], screened_weights[positive])
            ),
            "screened_weighted_negative_mass": float(
                np.dot(screened_values[negative], screened_weights[negative])
            ),
        }
        donor.loc[mask, column] = 0.0

    if donor_build_summary is not None:
        quarantine: dict[str, object] = {
            "method": "field_local_zero",
            "source_field": "grouped_raw_home_mortgage_interest",
            "comparison": "greater_than_or_equal",
            "ceiling": US_PUF_DONOR_MORTGAGE_OUTLIER_CEILING,
            "screened_record_count": int(mask.sum()),
            "screened_weight": float(weights[mask].sum()),
            "fields": fields,
        }
        if capital_gains_before is not None:
            capital_gains_after = puf_capital_gains_joint_metrics(donor, mask=mask)
            capital_gains_difference = {
                key: capital_gains_after[key] - value
                for key, value in capital_gains_before.items()
            }
            if any(value != 0 for value in capital_gains_difference.values()):
                raise AssertionError(
                    "Field-local PUF mortgage quarantine changed capital gains."
                )
            quarantine["capital_gains_preserved"] = {
                "columns": list(PUF_SCHEDULE_D_JOINT_COLUMNS),
                "before": capital_gains_before,
                "after": capital_gains_after,
                "difference": capital_gains_difference,
            }
        donor_build_summary["mortgage_field_quarantine"] = quarantine


def _split_us_puf_e19200_components(donor: pd.DataFrame) -> None:
    """Split raw E19200 into mortgage and modeled non-mortgage components."""

    if _MORTGAGE_OUTLIER_SCREEN_COLUMN not in donor:
        donor.drop(columns=[_E19200_AGI_BAND_COLUMN], errors="ignore", inplace=True)
        return
    raw_total = donor[_MORTGAGE_OUTLIER_SCREEN_COLUMN].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    has_nonzero_e19200 = bool((raw_total != 0).any())
    if has_nonzero_e19200 and _E19200_AGI_BAND_COLUMN not in donor:
        raise ValueError(
            "adjusted_gross_income is required to split nonzero PUF E19200 "
            "records by the published SOI AGI bands."
        )
    if "investment_interest_expense" in donor:
        existing = donor["investment_interest_expense"].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        if (existing != 0).any():
            raise ValueError(
                "Processed PUF already carries nonzero investment_interest_expense; "
                "refusing to overwrite independently sourced values with the "
                "E19200 residual."
            )
    if not has_nonzero_e19200:
        if "investment_interest_expense" in donor:
            donor["investment_interest_expense"] = np.zeros_like(raw_total)
        donor.drop(
            columns=[
                _MORTGAGE_OUTLIER_SCREEN_COLUMN,
                _E19200_AGI_BAND_COLUMN,
            ],
            errors="ignore",
            inplace=True,
        )
        return

    mortgage, non_mortgage = split_us_puf_e19200_by_agi_band(
        raw_total,
        donor[_E19200_AGI_BAND_COLUMN].to_numpy(dtype=np.float64, copy=False),
    )
    band_share = np.divide(
        mortgage,
        raw_total,
        out=np.ones_like(mortgage),
        where=raw_total != 0,
    )
    for column in _US_PUF_E19200_LINEAGE_DONOR_COLUMNS:
        if column in donor:
            donor[column] = (
                donor[column].to_numpy(dtype=np.float64, copy=False) * band_share
            )
    if "investment_interest_expense" in donor:
        donor["investment_interest_expense"] = non_mortgage
    donor.drop(
        columns=[
            _MORTGAGE_OUTLIER_SCREEN_COLUMN,
            _E19200_AGI_BAND_COLUMN,
        ],
        inplace=True,
    )


_DONOR_DISCLOSURE_COLUMN = "_puf_regular_donor"


def _regular_donor_records(
    donor: pd.DataFrame, *, synthetic_recid_start: int | None = None
) -> np.ndarray:
    """Identify regular returns before the model replaces the source IDs."""

    if synthetic_recid_start is None:
        synthetic_recid_start = (
            load_default_puf_aggregate_disaggregation_spec().synthetic_recid_start
        )
    ids = pd.to_numeric(donor["tax_unit_id"], errors="raise").to_numpy()
    return ids < synthetic_recid_start


def _tax_detail_model_donor(
    donor: pd.DataFrame, predictors: Sequence[str], outputs: Sequence[str]
) -> pd.DataFrame:
    """Keep the disclosure mask in the donor bank, outside the predictors."""

    model = donor.loc[:, [*predictors, *outputs, "weight"]].copy()
    for column in model.columns:
        model[column] = pd.to_numeric(model[column], errors="coerce").fillna(0.0)
    if "tax_unit_id" in donor:
        model[_DONOR_DISCLOSURE_COLUMN] = _regular_donor_records(donor)
    return model


def impute_us_puf_tax_detail_support(
    frame: Frame,
    donor_tax_units: pd.DataFrame,
    *,
    predictors: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_PREDICTORS,
    person_outputs: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    tax_unit_outputs: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    seed: int = 0,
    n_estimators: int = 100,
    fit_records: list[FitWeightRecord] | None = None,
    raw_predictions_callback: Callable[[pd.DataFrame], None] | None = None,
    tail_bound_diagnostics: list[dict[str, object]] | None = None,
    survey_rental_map: dict[str, object] | None = None,
    education_receipt: dict[str, object] | None = None,
    tail_bound_quantiles: Mapping[str, float] | None = None,
    recipient_share_bound_outputs: Sequence[str] | None = None,
    donor_level_pin_outputs: Sequence[str] | None = None,
    predictor_universe_receipts: list[dict[str, object]] | None = None,
    require_complete_recipient_predictors: bool = False,
    absent_cells: str = PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
) -> Frame:
    """Impute PUF-observed inputs onto the PUF support channel.

    No drawn amount goes on a baseline ASEC support row. The legacy zero-fill
    policy still changes those rows: a missing cell of an output becomes zero,
    and an output pruned to the donor's rate is pruned on them too, except
    alimony income. PUF support rows receive tax-unit predictions from the PUF
    donor. A predicted total of a person output is the return's, so it is split
    between the unit's head and spouse by their copied ASEC amounts, else by a
    declared basis, else it goes to the head, or to the spouse where the head
    may not hold it. A dependent keeps the copied amounts of the outputs the
    survey asks each person about and holds nothing else; tuition alone also
    goes to dependents. The two education draws place tuition on students
    and record any unmatched credit or expenses. Boolean QBI targets are modeled as tax-unit
    person counts, snapped to observed integer counts, and placed on the
    source-aligned filers instead of collapsing every positive count onto one
    person.

    Args:
        fit_records: An optional sink for the build-level weights audit (microcosm
            #300). When a list is passed, this production fit appends one
            :class:`~microcosm.build.gates.FitWeightRecord`
            (``US_PUF_SUPPORT_FIT_NAME`` -> the kind the QRF *resolved* to,
            ``"design"`` here) so a release can prove the fit did not silently
            resolve unweighted (:func:`~microcosm.build.gates.weights_audit_gate`).
            Opt-in: omitting it leaves the imputation byte-for-byte unchanged, so
            existing callers are unaffected. This is the seam a build stage wires
            to run the audit and abort a release on an unweighted fit.
        raw_predictions_callback: Test-only observer called synchronously with
            the complete raw chained draws before any clipping, snapping, or
            finalization. Production callers leave it unset.
        survey_rental_map: Supply the national base's record to thin rental
            and farm rent carriers by sign before the donor-level pin.
        education_receipt: Takes the education placement's full receipt. The
            diagnostics leave its credit totals out, so keep it on the host.
        tail_bound_diagnostics: Optional output sink for the per-target tail-bound
            records produced during finalization. Build callers publish these
            records with the QRF-finalization telemetry.
        recipient_share_bound_outputs: Test-only narrowing of the
            recipient-share bound (see
            :func:`finalize_us_puf_tax_detail_predictions`). Production callers
            leave it unset, which bounds every amount output.
        donor_level_pin_outputs: Test-only narrowing of the donor-level pin
            (see :func:`finalize_us_puf_tax_detail_predictions`). Production
            callers leave it unset, which pins every amount output.
        predictor_universe_receipts: Optional output sink for the exact
            recipient predictor source-universe receipt. Stacked callers bind
            this receipt into the PUF-pass provenance; legacy callers omit it.
        require_complete_recipient_predictors: Stacked-spine doctrine switch
            (microcosm#578): build recipient features null-preserving and fail
            closed by name when any recipient row is missing a predictor
            value, instead of the legacy silent zero-fill.
        absent_cells: Finalization policy for cells outside the PUF clone arm
            (see :func:`finalize_us_puf_tax_detail_predictions`).
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("PUF tax-detail support imputation requires the US schema.")
    tax_unit_clone_index = support_clone_index_column("tax_unit")
    person_clone_index = support_clone_index_column("person")
    if tax_unit_clone_index not in frame.table("tax_unit").columns:
        raise ValueError("PUF clone metadata is missing from the tax_unit table.")
    if person_clone_index not in frame.table("person").columns:
        raise ValueError("PUF clone metadata is missing from the person table.")

    engine = _formula_owned_engine()
    assert_formula_owned_blocklist_current(engine)
    _reject_formula_owned_outputs(person_outputs, tax_unit_outputs, engine=engine)
    predictors = tuple(predictors)
    person_outputs = tuple(person_outputs)
    tax_unit_outputs = tuple(tax_unit_outputs)
    # Refuse a partial or misordered signed-subset basis before any fit, not
    # only at finalization after the QRF has run (review of microcosm#1261).
    # The same goes for an output that names no holder.
    _require_signed_subset_outputs_after_their_basis(person_outputs)
    _require_declared_person_output_holders(person_outputs)
    outputs = (*person_outputs, *tax_unit_outputs)
    puf_mask = puf_tax_detail_clone_mask(
        frame.table("tax_unit"),
        entity="tax_unit",
    )
    if not puf_mask.any():
        raise ValueError("PUF detail clone has no tax-unit rows.")
    if _outputs_need_filers(person_outputs, tax_unit_outputs):
        # Placement needs every copied person's role, so refuse a missing or
        # unknown one before any fit too.
        _recipient_filer_rows(frame, puf_mask)
    strict_features: pd.DataFrame | None = None
    if require_complete_recipient_predictors:
        strict_features, predictor_universe = _strict_recipient_predictor_surface(
            frame,
            puf_mask,
            predictors,
            person_outputs=person_outputs,
        )
        if predictor_universe_receipts is not None:
            predictor_universe_receipts.append(
                json.loads(json.dumps(predictor_universe))
            )
    donor_tax_units = donor_tax_units.copy()
    _add_predictor_aliases(donor_tax_units, predictors)
    missing_donor = [
        column
        for column in (*predictors, *outputs, "weight")
        if column not in donor_tax_units
    ]
    if missing_donor:
        raise ValueError(
            f"PUF donor tax-unit table missing column(s): {missing_donor}."
        )

    global QRF
    if QRF is None:
        from importlib import import_module

        QRF = import_module("microcosm.fit").QRF

    donor = _tax_detail_model_donor(donor_tax_units, predictors, outputs)
    donor_frame = _tax_unit_model_frame(donor)
    fitted = QRF(n_estimators=n_estimators, seed=seed).fit(
        donor_frame,
        list(predictors),
        list(outputs),
        weights="design",
    )
    if fit_records is not None:
        # Record the kind the fit *resolved* to (not the "design" spec above):
        # the build-level weights audit reads this back to prove the production
        # fit did not silently resolve unweighted (microcosm #300).
        fit_records.append(FitWeightRecord(US_PUF_SUPPORT_FIT_NAME, fitted.weight_kind))

    features = (
        strict_features
        if strict_features is not None
        else _tax_unit_feature_frame(frame, predictors, preserve_nulls=False)
    )
    predictions = fitted.predict(
        features.loc[puf_mask, list(predictors)], release_models=True
    )
    if raw_predictions_callback is not None:
        raw_predictions_callback(predictions)
    return finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        predictions,
        seed=seed,
        person_outputs=person_outputs,
        tax_unit_outputs=tax_unit_outputs,
        tail_bound_diagnostics=tail_bound_diagnostics,
        survey_rental_map=survey_rental_map,
        education_receipt=education_receipt,
        tail_bound_quantiles=tail_bound_quantiles,
        recipient_share_bound_outputs=recipient_share_bound_outputs,
        donor_level_pin_outputs=donor_level_pin_outputs,
        absent_cells=absent_cells,
    )


def prepare_us_puf_tax_detail_chain_inputs(
    frame: Frame,
    donor_tax_units: pd.DataFrame,
    *,
    predictors: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_PREDICTORS,
    person_outputs: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    tax_unit_outputs: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    require_complete_recipient_predictors: bool = False,
) -> PufTaxDetailChainInputs:
    """Prepare lossless donor and recipient inputs for targetwise QRF workers.

    ``require_complete_recipient_predictors`` is the stacked-spine doctrine
    switch (microcosm#578): recipient features are built null-preserving and a
    missing predictor value on any recipient row is a named terminal failure
    instead of a silent zero-fill.  The legacy default keeps the historical
    zero-filled feature surface byte for byte.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("PUF tax-detail support imputation requires the US schema.")
    tax_unit_clone_index = support_clone_index_column("tax_unit")
    person_clone_index = support_clone_index_column("person")
    if tax_unit_clone_index not in frame.table("tax_unit").columns:
        raise ValueError("PUF clone metadata is missing from the tax_unit table.")
    if person_clone_index not in frame.table("person").columns:
        raise ValueError("PUF clone metadata is missing from the person table.")

    engine = _formula_owned_engine()
    assert_formula_owned_blocklist_current(engine)
    _reject_formula_owned_outputs(person_outputs, tax_unit_outputs, engine=engine)
    predictors = tuple(predictors)
    person_outputs = tuple(person_outputs)
    tax_unit_outputs = tuple(tax_unit_outputs)
    # Refuse a partial or misordered signed-subset basis before any fit, not
    # only at finalization after the QRF has run (review of microcosm#1261).
    # The same goes for an output that names no holder.
    _require_signed_subset_outputs_after_their_basis(person_outputs)
    _require_declared_person_output_holders(person_outputs)
    outputs = (*person_outputs, *tax_unit_outputs)
    puf_mask = puf_tax_detail_clone_mask(
        frame.table("tax_unit"),
        entity="tax_unit",
    )
    if not puf_mask.any():
        raise ValueError("PUF detail clone has no tax-unit rows.")
    if _outputs_need_filers(person_outputs, tax_unit_outputs):
        # Placement needs every copied person's role, so refuse a missing or
        # unknown one before any fit too.
        _recipient_filer_rows(frame, puf_mask)
    strict_features: pd.DataFrame | None = None
    predictor_universe: Mapping[str, object] = {}
    if require_complete_recipient_predictors:
        strict_features, predictor_universe = _strict_recipient_predictor_surface(
            frame,
            puf_mask,
            predictors,
            person_outputs=person_outputs,
        )
    donor_tax_units = donor_tax_units.copy()
    _add_predictor_aliases(donor_tax_units, predictors)
    missing_donor = [
        column
        for column in (*predictors, *outputs, "weight")
        if column not in donor_tax_units
    ]
    if missing_donor:
        raise ValueError(
            f"PUF donor tax-unit table missing column(s): {missing_donor}."
        )

    donor = _tax_detail_model_donor(donor_tax_units, predictors, outputs)
    donor_frame = _tax_unit_model_frame(donor)
    features = (
        strict_features
        if strict_features is not None
        else _tax_unit_feature_frame(frame, predictors, preserve_nulls=False)
    )
    recipient_features = features.loc[puf_mask, list(predictors)].copy()
    recipient_tax_unit_ids = (
        frame.table("tax_unit").loc[puf_mask, "tax_unit_id"].to_numpy(copy=True)
    )
    return PufTaxDetailChainInputs(
        donor=donor,
        donor_frame=donor_frame,
        recipient_features=recipient_features,
        recipient_tax_unit_ids=recipient_tax_unit_ids,
        predictors=predictors,
        person_outputs=person_outputs,
        tax_unit_outputs=tax_unit_outputs,
        recipient_predictor_universe=predictor_universe,
    )


@fragmentation_warnings_silenced()
def finalize_us_puf_tax_detail_predictions(
    frame: Frame,
    donor: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    seed: int = 0,
    person_outputs: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    tax_unit_outputs: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    tail_bound_diagnostics: list[dict[str, object]] | None = None,
    survey_rental_map: dict[str, object] | None = None,
    education_receipt: dict[str, object] | None = None,
    tail_bound_quantiles: Mapping[str, float] | None = None,
    recipient_share_bound_outputs: Sequence[str] | None = None,
    donor_level_pin_outputs: Sequence[str] | None = None,
    absent_cells: str = PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
) -> Frame:
    """Finalize a complete raw PUF QRF chain onto its support channel.

    Raw draws must arrive in the exact person-then-tax-unit chain order and
    retain the recipient tax-unit index.  Clipping, snapping, reconciliation,
    placement, and sparsification happen only here, after every target has
    drawn; later targets therefore always condition on raw predecessor draws.
    CPS Social Security reporters retain their source components after
    placement; only nonreporters receive the PUF Social Security imputation.

    A drawn total of a person output is the return's, so its holders are the
    unit's head and spouse, among the people the output's age or tenure rule
    allows (microcosm#2105). A dependent keeps the copied survey amount in
    ``PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS`` and holds zero elsewhere.
    ``_PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS`` may sit on anybody. The ACS
    asks nobody under 15 about income, so on a copied ACS record a person under
    15 holds zero in every ``ACS_INCOME_UNIVERSE_INPUTS`` output, the unit's
    head included. A total nobody may hold is written nowhere. That includes a
    mortgage balance drawn for a unit with no filer in a mortgaged home, and a
    passive amount drawn for a unit with no partnership or S-corporation total.
    Where an output had any, one diagnostics record under
    :data:`PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE` gives the units and the weighted
    total; an output without a record dropped nothing. Every copied person needs
    a tax-unit role, and a missing or unknown one raises.

    The steps around the placement read the same people. The Social Security,
    pension and federal pension shares, the mortgage mask, the donor-rate
    sparsification and the donor-level pin take the head's and spouse's amounts
    only (everybody's for tuition), so no dependent's amount changes a filer's
    and none of these steps changes a dependent's.

    The module tail-bound configuration is validated against the canonical
    production surface and applies whenever a configured target is present.
    Deliberately reduced chains disjoint from every configured target remain
    isolated. Explicit test configurations are instead validated against the
    invocation's exact output surface. Diagnostics report recipient-design-
    weighted mass over the affected raw tax-unit draws before and after
    clipping; build callers must provide the sink and publish every active cap.

    The recipient-share bound then applies to every amount output of the
    invocation (see :func:`puf_tax_detail_recipient_share_bound_identity`); an
    explicit ``recipient_share_bound_outputs`` narrows it for tests and must
    name amount outputs of this invocation. It writes one diagnostics record
    per bounded output, including outputs it leaves unchanged. It holds on the
    raw tax-unit draws and, for snapped outputs, after snapping; a snapped
    output's cap is never below its smallest positive donor value, so the
    bound moves no draw to zero. Later steps move bounded values. The donor-rate
    sparsification of sparse outputs restores the column's mass after zeroing
    carriers, except for the tentative credit. That credit stays on the
    donor grid. The Social Security reconciliation re-splits the four
    components' bounded total by the CPS shares, keeping the total. The national
    base supplies ``survey_rental_map`` to thin rental and farm rent carriers
    separately for gains and losses, without restoring the previous mass. Last, the
    donor-level pin (see :func:`puf_tax_detail_donor_level_pin_identity`)
    skips the tentative credit and multiplies each other amount by one
    factor per sign leg to match the donor's level. It can add or remove
    mass, and a snapped value leaves its grid. So the bounds limit a draw's
    share of its leg, and the donor sets the leg's level. An explicit
    ``donor_level_pin_outputs`` narrows the pin for tests to the units that
    hold the named amount outputs; the pin writes one diagnostics record per
    unit.

    After the pin, an owner household on the copied half with no property tax
    gets back the survey amount its people held before this pass, a
    dependent's on the head of their return (see
    :func:`_carry_survey_property_tax_to_owners`). One diagnostics record
    counts the households. The pin reads the draws alone, so it does not see
    these amounts.

    ``absent_cells`` selects the finalization policy for cells outside the PUF
    clone arm (microcosm#578 audit item 1).  The legacy default reproduces the
    historical global zero-fill byte for byte.  Under
    :data:`PUF_ABSENT_CELLS_PRESERVE_NULLS` — the stacked-spine doctrine —
    absence stays null on every row this pass does not own, and the
    donor-rate sparsification and placement rewrites are scoped to the PUF
    clone arm so no boundary converts absence into an observed zero.
    """

    if absent_cells not in _PUF_ABSENT_CELLS_POLICIES:
        raise ValueError(
            f"absent_cells must be one of {list(_PUF_ABSENT_CELLS_POLICIES)}; "
            f"got {absent_cells!r}."
        )
    preserve_nulls = absent_cells == PUF_ABSENT_CELLS_PRESERVE_NULLS
    person_outputs = tuple(person_outputs)
    tax_unit_outputs = tuple(tax_unit_outputs)
    _require_declared_person_output_holders(person_outputs)
    outputs = (*person_outputs, *tax_unit_outputs)
    if tail_bound_quantiles is None:
        canonical_outputs = (
            *PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
            *PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
        )
        configured_tail_bounds = _validated_tail_bound_quantiles(
            canonical_outputs,
            _PUF_TAX_DETAIL_TAIL_BOUND_QUANTILES,
        )
        requested_outputs = set(outputs)
        active_tail_bounds = {
            output: quantile
            for output, quantile in configured_tail_bounds.items()
            if output in requested_outputs
        }
    else:
        active_tail_bounds = _validated_tail_bound_quantiles(
            outputs,
            tail_bound_quantiles,
        )
    if tuple(predictions.columns) != outputs:
        raise ValueError(
            "PUF raw prediction columns must match the exact target order: "
            f"expected {list(outputs)}, got {list(predictions.columns)}."
        )
    missing_donor = [column for column in (*outputs, "weight") if column not in donor]
    if missing_donor:
        raise ValueError(f"PUF finalization donor missing column(s): {missing_donor}.")

    resolved_tail_bounds: dict[str, tuple[float, float]] = {}
    for output, quantile in active_tail_bounds.items():
        try:
            bound = _weighted_positive_donor_quantile(
                donor[output], donor["weight"], quantile
            )
        except ValueError as exc:
            if "no positive donor support" not in str(exc):
                raise
            raise ValueError(
                f"PUF tax-detail tail-bound output {output!r} has no positive "
                "donor support."
            ) from None
        if output in (
            _PUF_TAX_DETAIL_SPARSE_PERSON_OUTPUTS
            | _PUF_TAX_DETAIL_SPARSE_TAX_UNIT_OUTPUTS
        ):
            # A snapped output is bounded on its donor grid, so the snap that
            # follows keeps every value at or below the bound.
            bound = float(
                _largest_grid_values_within(
                    np.array([bound], dtype=np.float64),
                    _observed_snap_grid(donor[output]),
                )[0]
            )
        resolved_tail_bounds[output] = (quantile, bound)
    amount_outputs = _recipient_share_bound_amount_outputs(outputs)
    if recipient_share_bound_outputs is None:
        share_bound_outputs = amount_outputs
    else:
        share_bound_outputs = tuple(recipient_share_bound_outputs)
        not_amounts = [
            output for output in share_bound_outputs if output not in amount_outputs
        ]
        if not_amounts or len(set(share_bound_outputs)) != len(share_bound_outputs):
            raise ValueError(
                "PUF recipient-share bound outputs must be distinct amount "
                f"outputs of this invocation; got {not_amounts or 'duplicates'}."
            )
    # The education draws occupy the old tuition slot in the chain. Keep
    # them at return grain. Only Lifetime Learning tuition takes a level pin.
    education = AOTC_TOTAL in person_outputs
    if education:
        person_outputs = tuple(c for c in person_outputs if c not in EDUCATION_TOTALS)
        tax_unit_outputs = (*tax_unit_outputs, *EDUCATION_TOTALS)
        if tail_bound_diagnostics is None:
            raise ValueError("Education placement requires a diagnostics sink.")
    pin_units = _donor_level_pin_units(
        person_outputs,
        tax_unit_outputs,
        donor_level_pin_outputs,
    )
    if (resolved_tail_bounds or share_bound_outputs) and tail_bound_diagnostics is None:
        raise ValueError(
            "PUF tax-detail tail-bound finalization requires a diagnostics sink; "
            "tail bounds must not be silent."
        )

    tax_unit_clone_index = support_clone_index_column("tax_unit")
    person_clone_index = support_clone_index_column("person")
    puf_mask = puf_tax_detail_clone_mask(
        frame.table("tax_unit"),
        entity="tax_unit",
    )
    expected_index = frame.table("tax_unit").index[puf_mask]
    if not predictions.index.equals(expected_index):
        raise ValueError(
            "PUF raw predictions changed recipient row order or index before "
            "finalization."
        )
    tax_unit_ids = frame.table("tax_unit").loc[puf_mask, "tax_unit_id"].to_numpy()
    recipient_weights = _tax_unit_household_weights(frame, tax_unit_ids)
    business_before = None
    if tail_bound_diagnostics is not None and set(_SCHEDULE_C_COLUMNS).issubset(
        person_outputs
    ):
        business_before = (
            predictions[list(_SCHEDULE_C_COLUMNS)].sum(axis=1).to_numpy(dtype=float)
        )
    gains_before = None
    if tail_bound_diagnostics is not None and set(
        PUF_SCHEDULE_D_JOINT_COLUMNS
    ).issubset(person_outputs):
        gains_before = predictions.loc[:, list(PUF_SCHEDULE_D_JOINT_COLUMNS)].copy()
    # A copied record's drawn totals go to its head and spouse.
    filers = (
        _recipient_filer_rows(frame, puf_mask)
        if _outputs_need_filers(person_outputs, tax_unit_outputs)
        else np.zeros(len(frame.table("person")), dtype=bool)
    )
    snapped_outputs = (
        _PUF_TAX_DETAIL_SPARSE_PERSON_OUTPUTS | _PUF_TAX_DETAIL_SPARSE_TAX_UNIT_OUTPUTS
    )
    resolved_share_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for output in share_bound_outputs:
        if not np.isfinite(predictions[output].to_numpy(dtype=np.float64)).all():
            raise ValueError(
                f"PUF raw predictions for bounded output {output!r} must be finite."
            )
        if output in snapped_outputs:
            # A snapped output lives on its snap grid, so it is bounded on the
            # donor's grid values: a slice inside one grid value caps at that
            # value exactly, and the cap is then lowered onto the grid.
            floor, cap = _recipient_share_slice_bounds(
                _snap_grid_values(donor[output]), donor["weight"], recipient_weights
            )
            cap = _largest_grid_values_within(cap, _observed_snap_grid(donor[output]))
        else:
            floor, cap = _recipient_share_slice_bounds(
                donor[output], donor["weight"], recipient_weights
            )
        resolved_share_bounds[output] = (floor, cap)
    if resolved_tail_bounds:
        for output, (quantile, bound) in resolved_tail_bounds.items():
            values = predictions[output].to_numpy(dtype=np.float64, copy=False)
            clipped = values > bound
            clipped_mass_before = float(
                (values[clipped] * recipient_weights[clipped]).sum()
            )
            predictions.loc[clipped, output] = bound
            clipped_mass_after = float(
                (
                    predictions.loc[clipped, output].to_numpy(dtype=np.float64)
                    * recipient_weights[clipped]
                ).sum()
            )
            tail_bound_diagnostics.append(
                {
                    "output": output,
                    "rule": "weighted_positive_donor_quantile",
                    "quantile": quantile,
                    "bound_value": bound,
                    "clipped_row_count": int(clipped.sum()),
                    "clipped_mass_before": clipped_mass_before,
                    "clipped_mass_after": clipped_mass_after,
                }
            )
    for output, (floor, cap) in resolved_share_bounds.items():
        values = predictions[output].to_numpy(dtype=np.float64, copy=True)
        bounded = np.minimum(np.maximum(values, floor), cap)
        capped = values > cap
        floored = values < floor
        moved = capped | floored
        weighted_before = np.abs(values * recipient_weights)
        weighted_after = np.abs(bounded * recipient_weights)
        predictions[output] = bounded
        record = {
            "output": output,
            "rule": PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_RULE,
            "clipped_row_count": int(moved.sum()),
            "capped_row_count": int(capped.sum()),
            "floored_row_count": int(floored.sum()),
            "clipped_mass_before": float(
                (values[moved] * recipient_weights[moved]).sum()
            ),
            "clipped_mass_after": float(
                (bounded[moved] * recipient_weights[moved]).sum()
            ),
            "largest_weighted_draw_before": float(weighted_before.max(initial=0.0)),
            "largest_weighted_draw_after": float(weighted_after.max(initial=0.0)),
            "recipient_count": int(len(recipient_weights)),
            "recipient_weight_total": float(recipient_weights.sum()),
            "donor_weight_total": float(
                pd.to_numeric(donor["weight"], errors="coerce").fillna(0.0).sum()
            ),
        }
        if output in PUF_PLACED_DRAWS:
            record = disclosed_share_bound(record)
        tail_bound_diagnostics.append(record)

    for column in outputs:
        if column in _PUF_TAX_DETAIL_NONNEGATIVE_OUTPUTS:
            predictions[column] = predictions[column].clip(lower=0.0)
        if column in _PUF_TAX_DETAIL_SPARSE_PERSON_OUTPUTS:
            predictions[column] = _snap_to_observed_values(
                predictions[column],
                donor[column],
            )
        if column in _PUF_TAX_DETAIL_SPARSE_TAX_UNIT_OUTPUTS:
            predictions[column] = _snap_to_observed_values(
                predictions[column],
                donor[column],
            )
        if column in _PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS:
            predictions[column] = _snap_to_observed_values(
                predictions[column],
                donor[column],
            )
        if column in _PUF_TAX_DETAIL_DISCRETE_TAX_UNIT_OUTPUTS:
            predictions[column] = _snap_to_observed_values(
                predictions[column],
                donor[column],
            )

    unit_weights = pd.Series(recipient_weights, index=tax_unit_ids)
    passive_without_line_32 = dropped_unit_totals(
        pd.Series(
            _zero_passive_partnership_s_corp_without_line_32(predictions),
            index=tax_unit_ids,
        ),
        unit_weights=unit_weights,
    )
    tables = {
        entity: copy_for_pandas_writes(frame.table(entity)) for entity in frame.entities
    }
    _reconcile_puf_social_security_components(
        predictions,
        tables["person"],
        filers=filers,
        tax_unit_ids=tax_unit_ids,
        requested_components=person_outputs,
    )
    person_weights = frame.resolve_weights("person").values
    _reconcile_puf_pension_components(
        predictions,
        tables["person"],
        filers=filers,
        tax_unit_ids=tax_unit_ids,
        requested_components=person_outputs,
        person_weights=person_weights,
    )
    person_puf_mask = puf_tax_detail_clone_mask(
        tables["person"],
        entity="person",
    )
    federal_shares = None
    if "taxable_public_pension_income" in person_outputs:
        federal_shares = _puf_federal_pension_shares(
            tables["person"], person_puf_mask, person_weights, filers
        )
    homeowner_eligible_mask: pd.Series | None = None
    mortgaged_eligible_mask: pd.Series | None = None
    if set(person_outputs) & _PUF_HOMEOWNER_UNIVERSE_PERSON_OUTPUTS:
        homeowner_eligible_mask = _puf_tenure_allocation_mask(
            tables,
            person_puf_mask=person_puf_mask,
            mortgaged_only=False,
        )
    if (
        set(person_outputs) & _PUF_MORTGAGED_HOMEOWNER_UNIVERSE_PERSON_OUTPUTS
        or set(tax_unit_outputs) & _PUF_MORTGAGED_HOMEOWNER_UNIVERSE_TAX_UNIT_OUTPUTS
    ):
        mortgaged_eligible_mask = _puf_tenure_allocation_mask(
            tables,
            person_puf_mask=person_puf_mask,
            mortgaged_only=True,
        )
    mortgaged_tax_unit_mask: pd.Series | None = None
    if (
        mortgaged_eligible_mask is not None
        and set(tax_unit_outputs) & _PUF_MORTGAGED_HOMEOWNER_UNIVERSE_TAX_UNIT_OUTPUTS
    ):
        mortgaged_tax_unit_mask = _puf_tax_unit_mask_from_person_mask(
            tables,
            puf_mask=puf_mask,
            person_mask=mortgaged_eligible_mask & filers,
        )
    for column in tax_unit_outputs:
        _ensure_float_output_column(
            tables["tax_unit"],
            column,
            preserve_nulls=preserve_nulls,
        )
        values = predictions[column].to_numpy(copy=True)
        if (
            column in _PUF_MORTGAGED_HOMEOWNER_UNIVERSE_TAX_UNIT_OUTPUTS
            and mortgaged_tax_unit_mask is not None
        ):
            eligible_in_puf = mortgaged_tax_unit_mask.loc[puf_mask].to_numpy(dtype=bool)
            unplaced = dropped_unit_totals(
                pd.Series(np.where(eligible_in_puf, 0.0, values), index=tax_unit_ids),
                unit_weights=unit_weights,
            )
            # An origination year is no amount, so it has no total to record.
            if (
                unplaced.units
                and tail_bound_diagnostics is not None
                and column not in _PUF_TAX_DETAIL_DISCRETE_TAX_UNIT_OUTPUTS
            ):
                tail_bound_diagnostics.append(_unplaced_totals_record(column, unplaced))
            values = np.where(eligible_in_puf, values, 0.0)
        tables["tax_unit"].loc[puf_mask, column] = values
    for column in tax_unit_outputs:
        if column in _PUF_TAX_DETAIL_SPARSE_TAX_UNIT_OUTPUTS:
            _sparsify_tax_unit_output_to_donor_positive_rate(
                tables,
                column=column,
                donor_positive_rate=_weighted_positive_rate(
                    donor[column],
                    donor["weight"],
                ),
                household_weights=frame.weights_for("household").values,
                tax_unit_clone_index=tax_unit_clone_index,
                puf_role_only=preserve_nulls,
                seed=seed,
            )

    _require_signed_subset_outputs_after_their_basis(person_outputs)
    earnings_eligible_mask: pd.Series | None = None
    if set(person_outputs) & _PUF_EARNINGS_UNIVERSE_PERSON_OUTPUTS:
        earnings_eligible_mask = _puf_earnings_allocation_mask(
            tables["person"],
            person_puf_mask=person_puf_mask,
        )
    income_outputs = set(person_outputs) & set(ACS_INCOME_UNIVERSE_INPUTS)
    acs_under_income_age: pd.Series | None = None
    if income_outputs:
        acs_under_income_age = acs_people_under_income_age(
            tables["person"],
            person_scope=person_puf_mask,
            boundary="PUF person-output placement",
        )
    # Who a drawn total can sit on: the filers, or everybody for tuition. The
    # sparsification and the pin compare these people's amounts with a return.
    copied_people = np.asarray(person_puf_mask, dtype=bool)
    return_holders = {
        column: (
            copied_people
            if column in _PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS
            else filers
        )
        for column in person_outputs
    }
    # A service-only draw would erase the survey evidence of who ran the
    # business before the flags and the service amount are placed. Use that
    # evidence as the service column's own basis until its draw replaces it.
    main, service = _SCHEDULE_C_COLUMNS
    person = tables["person"]
    service_survey = None
    if main in person and {main, service}.issubset(person_outputs):
        service_only = predictions[main].eq(0) & predictions[service].ne(0)
        if service_only.any():
            _ensure_float_output_column(person, service, preserve_nulls=preserve_nulls)
            units = tax_unit_ids[service_only.to_numpy()]
            sides = pd.Series(
                np.sign(predictions.loc[service_only, service].to_numpy()), index=units
            )
            unit = person["person_tax_unit_id"]
            service_filers = filers & unit.isin(units)
            # Positive scores match the draw's sign. Save them before the
            # main draw replaces the survey, even if service is populated.
            survey = person.loc[service_filers, main].fillna(0.0)
            service_survey = survey * unit[service_filers].map(sides)
            use_survey = service_filers & person[service].fillna(0).eq(0)
            person.loc[use_survey, service] = person.loc[use_survey, main]
    # Keep the draw and the table's column order. Split the deductions only
    # after placing wages and both parts of Schedule C.
    for column in person_outputs:
        if column in _PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS and preserve_nulls:
            _ensure_boolean_output_column(person, column)
        else:
            _ensure_float_output_column(person, column, preserve_nulls=preserve_nulls)
    for column in sorted(person_outputs, key=_PERSON_OUTPUT_EARNINGS_ONLY.__contains__):
        is_boolean_column = (
            column in _PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS and preserve_nulls
        )
        allocation_mask = person_puf_mask
        if column in _PUF_EARNINGS_UNIVERSE_PERSON_OUTPUTS:
            if earnings_eligible_mask is None:  # pragma: no cover - loop invariant
                raise AssertionError("PUF earnings allocation mask was not resolved.")
            allocation_mask = allocation_mask & earnings_eligible_mask
        if column in income_outputs:
            if acs_under_income_age is None:  # pragma: no cover - loop invariant
                raise AssertionError("The ACS income-age mask was not resolved.")
            allocation_mask = allocation_mask & ~acs_under_income_age
        if (
            column in _PUF_HOMEOWNER_UNIVERSE_PERSON_OUTPUTS
            and homeowner_eligible_mask is not None
        ):
            allocation_mask = allocation_mask & homeowner_eligible_mask
        if (
            column in _PUF_MORTGAGED_HOMEOWNER_UNIVERSE_PERSON_OUTPUTS
            and mortgaged_eligible_mask is not None
        ):
            allocation_mask = allocation_mask & mortgaged_eligible_mask
        allocation_mask = np.asarray(allocation_mask, dtype=bool)
        holders = allocation_mask & return_holders[column]
        keeps_survey_amount = (
            allocation_mask & ~filers
            if column in PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
            else np.zeros(len(filers), dtype=bool)
        )
        # Everybody else on the copied half holds an explicit zero: a dependent
        # in an output they don't keep, and anybody outside the output's age or
        # tenure universe.
        tables["person"].loc[
            person_puf_mask & ~holders & ~keeps_survey_amount, column
        ] = False if is_boolean_column else 0.0
        tables["person"].loc[keeps_survey_amount, column] = (
            tables["person"].loc[keeps_survey_amount, column].fillna(0.0)
        )
        totals = pd.Series(predictions[column].to_numpy(), index=tax_unit_ids)
        if (
            column == service
            and service_survey is not None
            and "business_is_sstb" in person
        ):
            # Own amounts take precedence over flags in the split. Keep that
            # evidence only on flagged filers unless nobody has the flag.
            flagged = service_filers & person["business_is_sstb"].eq(1).fillna(False)
            clear = service_filers & ~flagged & unit.isin(unit[flagged])
            person.loc[clear, service] = 0.0
        if column in _PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS:
            unplaced = _write_person_tax_unit_boolean_counts(
                tables["person"],
                mask=holders,
                column=column,
                totals=totals,
                unit_weights=unit_weights,
                preserve_boolean_dtype=preserve_nulls,
                service_survey=service_survey,
                fallback_basis_columns=_PERSON_OUTPUT_DISTRIBUTION_BASIS.get(
                    column, ()
                ),
            )
        else:
            unplaced = _write_person_tax_unit_totals(
                tables["person"],
                mask=holders,
                column=column,
                totals=totals,
                unit_weights=unit_weights,
                nonnegative=column in _PUF_TAX_DETAIL_NONNEGATIVE_OUTPUTS,
                all_members=column in _PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS,
                allow_legacy_numeric_boolean_basis=not preserve_nulls,
                fallback_basis_columns=_PERSON_OUTPUT_DISTRIBUTION_BASIS.get(
                    column, ()
                ),
                fallback_basis_is_signed_superset=(
                    column in _PERSON_OUTPUT_SIGNED_SUBSET_DISTRIBUTION_OUTPUTS
                ),
            )
        if column == "passive_partnership_s_corp_income":
            unplaced += passive_without_line_32
        if unplaced.units and tail_bound_diagnostics is not None:
            tail_bound_diagnostics.append(_unplaced_totals_record(column, unplaced))
    for column in person_outputs:
        if column in _PUF_TAX_DETAIL_SPARSE_PERSON_OUTPUTS:
            _sparsify_tax_unit_person_output_to_donor_positive_rate(
                tables,
                column=column,
                donor_positive_rate=_weighted_positive_rate(
                    donor[column],
                    donor["weight"],
                ),
                household_weights=frame.weights_for("household").values,
                return_holders=return_holders[column],
                person_clone_index=person_clone_index,
                tax_unit_clone_index=tax_unit_clone_index,
                puf_role_only=preserve_nulls,
            )
    disclosed_terms: set[str] = set()
    if pin_units:
        disclosed_terms = _pin_puf_arm_levels_to_donor(
            tables,
            donor=donor,
            units=pin_units,
            household_weights=frame.weights_for("household").values,
            return_holders=return_holders,
            diagnostics=tail_bound_diagnostics,
            survey_rental_map=survey_rental_map,
        )
    if education:
        status_column = (
            "filing_status_input"
            if "filing_status_input" in tables["tax_unit"]
            else "filing_status"
        )
        units = (
            tables["tax_unit"]
            .loc[puf_mask, ["tax_unit_id", *EDUCATION_TOTALS]]
            .set_index("tax_unit_id")
        )
        people = tables["person"]
        copied = people.loc[
            copied_people,
            [
                "person_id",
                "person_tax_unit_id",
                TAX_UNIT_ROLE_COLUMN,
                "age",
                "is_full_time_college_student",
            ],
        ]
        if not preserve_nulls and has_assembled_support_metadata(
            people, entity="person"
        ):
            # The retiring two-spine pool fills this flag for ACS people after
            # the draw. Its allocation read a missing flag as not enrolled. No
            # other route may leave the flag out.
            flag = copied["is_full_time_college_student"].astype(object)
            copied = copied.assign(
                is_full_time_college_student=flag.mask(flag.isna(), False)
            )
        units["weight"] = unit_weights
        if status_column not in tables["tax_unit"]:
            raise ValueError("Education placement requires filing status.")
        status = _filing_status_codes(
            tables["tax_unit"].loc[puf_mask, status_column], preserve_nulls=True
        )
        if not np.isfinite(status).all():
            raise ValueError("Education placement requires known filing status.")
        units["joint"] = status == _FILING_STATUS_CODES["JOINT"]
        units["separate"] = status == _FILING_STATUS_CODES["SEPARATE"]
        # Use the drawn income of both filers, with losses signed. Exclude
        # subsets, memo lines and self-employment earnings counted elsewhere.
        income = [c for c in _EDUCATION_INCOME if c in predictions]
        units["total_income"] = predictions[income].sum(axis=1).to_numpy()
        draw = _credit_draw_ratios(donor, units)
        placed, receipt = place_education_tuition(copied, units, seed=seed)
        if education_receipt is not None:
            education_receipt.update(receipt)
        tail_bound_diagnostics.append(
            {
                "output": TUITION,
                "rule": "education_placement",
                "aotc_draw_to_donor": draw,
                **disclosed_placement(receipt),
            }
        )
        tables["tax_unit"].drop(columns=list(EDUCATION_TOTALS), inplace=True)
        _ensure_float_output_column(people, TUITION, preserve_nulls=preserve_nulls)
        for column in placed:
            if column != TUITION:
                _ensure_boolean_output_column(people, column)
            people.loc[copied_people, column] = placed[column].to_numpy()
    if federal_shares is not None:
        # Only the allocated person amount can be split by that person's
        # federal share. A third QRF target would count these dollars twice.
        # The split runs after the donor-level pin, which scales the private
        # and public pension leaves by one factor, so the federal subset
        # follows the public amount the frame finally holds.
        person = tables["person"]
        public = person.loc[person_puf_mask, "taxable_public_pension_income"].to_numpy(
            dtype=np.float64
        )
        federal = public * federal_shares
        validate_federal_pension(public, federal)
        if "taxable_federal_pension_income" not in person:
            # Synthetic sources without codes have no measured federal basis.
            person["taxable_federal_pension_income"] = np.where(
                person["taxable_public_pension_income"].notna(), 0.0, np.nan
            )
        else:
            _ensure_float_output_column(
                person, "taxable_federal_pension_income", preserve_nulls=preserve_nulls
            )
        person.loc[person_puf_mask, "taxable_federal_pension_income"] = federal
    if _OWNER_PROPERTY_TAX in person_outputs:
        _carry_survey_property_tax_to_owners(
            tables,
            source_person=frame.table("person"),
            person_puf_mask=copied_people,
            household_weights=frame.weights_for("household").values,
            diagnostics=tail_bound_diagnostics,
        )
    _preserve_cps_reported_social_security(
        tables["person"],
        source_person=frame.table("person"),
        requested_components=person_outputs,
    )
    if business_before is not None and tail_bound_diagnostics is not None:
        business_after = (
            tables["person"]
            .loc[filers, ["person_tax_unit_id", *_SCHEDULE_C_COLUMNS]]
            .groupby("person_tax_unit_id", sort=False)
            .sum()
            .reindex(tax_unit_ids, fill_value=0.0)
            .sum(axis=1)
            .to_numpy(dtype=float)
        )
        tail_bound_diagnostics.append(
            _schedule_c_receipt(
                business_before,
                business_after,
                recipient_weights,
                disclosed="self_employment" in disclosed_terms,
            )
        )
    if gains_before is not None and tail_bound_diagnostics is not None:
        # Count each copy once. Dependents keep their own survey amounts.
        gains_after = (
            tables["person"]
            .loc[filers, ["person_tax_unit_id", *PUF_SCHEDULE_D_JOINT_COLUMNS]]
            .groupby("person_tax_unit_id", sort=False)
            .sum()
            .reindex(tax_unit_ids, fill_value=0.0)
        )
        tail_bound_diagnostics.append(
            {
                "rule": "capital_gains_by_sign",
                "output": "net_capital_gain",
                "before": puf_capital_gains_by_sign(
                    gains_before, recipient_weights, disclosed_terms=disclosed_terms
                ),
                "after": puf_capital_gains_by_sign(
                    gains_after, recipient_weights, disclosed_terms=disclosed_terms
                ),
            }
        )
    return frame.replace_tables(**tables)


def _schedule_c_receipt(
    before: np.ndarray, after: np.ndarray, weights: np.ndarray, *, disclosed: bool
) -> dict[str, object]:
    """Report signed dollars and weighted copies only for well-supported legs."""

    # Bounds can change the sign of a mixed draw. Check the raw counts too.
    floor = _PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RECEIPT_MIN_CARRIERS
    show = disclosed and all(
        np.count_nonzero(mask & (weights > 0)) >= floor
        for values in (before, after)
        for mask in (values < 0, values > 0)
    )

    def by_sign(values: np.ndarray) -> dict[str, object]:
        return {
            sign: {
                "weighted_returns": float(weights[mask].sum()) if show else None,
                "weighted_dollars": float(weights[mask] @ values[mask])
                if show
                else None,
                "withheld": not show,
            }
            for sign, mask in (
                ("negative", values < 0),
                ("zero", values == 0),
                ("positive", values > 0),
            )
        }

    return {
        "rule": "schedule_c_by_sign",
        "output": "total_self_employment_income",
        "before": by_sign(before),
        "after": by_sign(after),
    }


def _outputs_need_filers(
    person_outputs: Sequence[str], tax_unit_outputs: Sequence[str]
) -> bool:
    """Say whether finalization reads the roles of the copied people.

    Every person output does. So does a mortgage held on the tax unit, which
    is written only where the head or spouse lives in a mortgaged home.
    """

    return bool(
        person_outputs
        or set(tax_unit_outputs) & _PUF_MORTGAGED_HOMEOWNER_UNIVERSE_TAX_UNIT_OUTPUTS
    )


def _require_declared_person_output_holders(person_outputs: Sequence[str]) -> None:
    """Refuse a person output nobody has said a dependent holds or doesn't."""

    declared = (
        PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS
        | _PUF_TAX_DETAIL_FILER_ONLY_PERSON_OUTPUTS
        | _PUF_TAX_DETAIL_ALL_MEMBER_PERSON_OUTPUTS
    )
    if set(EDUCATION_TOTALS).intersection(person_outputs):
        if (
            not set(EDUCATION_TOTALS).issubset(person_outputs)
            or TUITION in person_outputs
        ):
            raise ValueError("Use both education totals in place of person tuition.")
        declared = declared.union(EDUCATION_TOTALS)
    undeclared = sorted(set(person_outputs) - declared)
    if undeclared:
        raise ValueError(
            f"PUF person output(s) {undeclared} do not say what a dependent "
            "holds: name each in one of the three holder sets (microcosm#2105)."
        )


def _unplaced_totals_record(
    output: str, unplaced: DroppedUnitTotals
) -> dict[str, object]:
    """Describe one output's drawn totals that nobody could hold.

    The totals are withheld when fewer units than the donor-aging receipt
    floor dropped one, as the donor-level pin's receipt withholds its factors.
    """

    withheld = unplaced.units < DONOR_AGING_RECEIPT_MIN_RECORDS
    return {
        "output": output,
        "rule": PUF_TAX_DETAIL_UNPLACED_TOTALS_RULE,
        "measure": (
            "people" if output in _PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS else "dollars"
        ),
        "tax_unit_count": None if withheld else unplaced.units,
        "weighted_total": None if withheld else unplaced.weighted_total,
        "weighted_absolute_total": (
            None if withheld else unplaced.weighted_absolute_total
        ),
        "withheld": withheld,
    }


def _require_signed_subset_outputs_after_their_basis(
    person_outputs: Sequence[str],
) -> None:
    """Refuse a placement order that would split a subset by a stale basis.

    A signed-subset output is placed by its basis columns as the person table
    holds them when its turn comes, so every basis column must be imputed in
    the same pass and placed first. A missing one would leave the placement
    reading whatever the frame carried before the imputation; for the passive
    subset that is half of line 32 now that the S-corporation share is its
    own leaf (microcosm#1258).
    """

    position = {column: index for index, column in enumerate(person_outputs)}
    for column in person_outputs:
        if column not in _PERSON_OUTPUT_SIGNED_SUBSET_DISTRIBUTION_OUTPUTS:
            continue
        basis = _PERSON_OUTPUT_DISTRIBUTION_BASIS[column]
        missing = [name for name in basis if name not in position]
        if missing:
            raise ValueError(
                f"PUF output {column!r} is a subset of {list(basis)!r}; impute "
                f"all of them in the same pass (missing {missing!r})."
            )
        imputed_basis = list(basis)
        late = [name for name in imputed_basis if position[name] > position[column]]
        if late:
            raise ValueError(
                f"PUF output {column!r} is placed by {late!r}, which must come "
                "before it in the person outputs."
            )


def _zero_passive_partnership_s_corp_without_line_32(
    predictions: pd.DataFrame,
) -> np.ndarray:
    """Zero a drawn passive subset whose unit drew no line-32 total.

    The passive amount is a subset of Schedule E line 32, so a unit with no
    partnership or S-corporation activity has none. The chained draw conditions
    on the drawn total but its sign gate can still place a passive amount on a
    zero-total unit. The donor nearly never shows that pattern: 27 of 207,692
    regular TY2015 records report a passive amount with a zero line 32 (net
    passive and nonpassive legs cancelling): 3,120 weighted returns with -$14.0
    million of net passive amounts, $20.5 million in absolute value
    (microcosm#1239). Units with a nonzero total keep their draw in full,
    because a passive amount larger than, or of the other sign from, the total
    is legitimate when nonpassive losses offset it.

    Returns each unit's zeroed amount, and zero where the draw stands.
    """

    passive = "passive_partnership_s_corp_income"
    if passive not in predictions:
        return np.zeros(len(predictions), dtype=np.float64)
    totals = ["partnership_income", "s_corp_income"]
    missing = [column for column in totals if column not in predictions]
    if missing:
        raise ValueError(
            "PUF passive partnership/S-corp draws need the line-32 total "
            "(partnership_income and s_corp_income) in the same chain; "
            f"missing {missing!r}."
        )
    without_line_32 = predictions[totals].sum(axis=1).to_numpy() == 0.0
    drawn = predictions[passive].to_numpy(dtype=np.float64, copy=True)
    predictions.loc[without_line_32, passive] = 0.0
    return np.where(without_line_32, drawn, 0.0)


def _clone_entity_table(
    table: pd.DataFrame,
    *,
    entity: str,
    schema: EntitySchema,
    channels: tuple[str, ...],
    id_multiplier: int,
) -> pd.DataFrame:
    id_columns = _entity_id_columns(schema, entity)
    reference_columns = _person_reference_columns(table, schema=schema, entity=entity)
    source_id = support_source_id_column(entity)
    channel_column = support_channel_column(entity)
    clone_index_column = support_clone_index_column(entity)
    primary_id = schema.entity_id_column(entity)

    clones: list[pd.DataFrame] = []
    for clone_index, channel in enumerate(channels):
        clone = table.copy(deep=True)
        clone[source_id] = table[primary_id].to_numpy()
        clone[channel_column] = channel
        clone[clone_index_column] = clone_index
        for column in id_columns:
            clone[column] = _remap_ids(
                clone[column].to_numpy(),
                clone_index=clone_index,
                id_multiplier=id_multiplier,
            )
        for column in reference_columns:
            clone[column] = _remap_person_reference_ids(
                clone[column].to_numpy(),
                clone_index=clone_index,
                id_multiplier=id_multiplier,
            )
        clones.append(clone)
    result = pd.concat(clones, ignore_index=True)
    if result[primary_id].duplicated().any():
        duplicates = result.loc[result[primary_id].duplicated(), primary_id].unique()
        raise ValueError(
            f"remapped {primary_id!r} values are not unique; id multiplier "
            "is too small. Duplicate value(s): "
            f"{list(map(str, duplicates[:5]))}."
        )
    return result


def _clone_preassembled_entity_table(
    table: pd.DataFrame,
    *,
    entity: str,
    schema: EntitySchema,
    id_multiplier: int,
) -> pd.DataFrame:
    """Clone one preassembled entity table while preserving source provenance."""

    id_columns = _entity_id_columns(schema, entity)
    reference_columns = _person_reference_columns(table, schema=schema, entity=entity)
    clone_index_column = support_clone_index_column(entity)
    primary_id = schema.entity_id_column(entity)

    native = table.copy(deep=True)
    detail = table.copy(deep=True)
    detail[clone_index_column] = PUF_TAX_DETAIL_CLONE_INDEX
    for column in id_columns:
        detail[column] = _remap_ids(
            detail[column].to_numpy(),
            clone_index=PUF_TAX_DETAIL_CLONE_INDEX,
            id_multiplier=id_multiplier,
        )
    for column in reference_columns:
        detail[column] = _remap_person_reference_ids(
            detail[column].to_numpy(),
            clone_index=PUF_TAX_DETAIL_CLONE_INDEX,
            id_multiplier=id_multiplier,
        )
    result = pd.concat([native, detail], ignore_index=True)
    if result[primary_id].duplicated().any():
        duplicates = result.loc[result[primary_id].duplicated(), primary_id].unique()
        raise ValueError(
            f"remapped {primary_id!r} values are not unique; id multiplier "
            "is too small. Duplicate value(s): "
            f"{list(map(str, duplicates[:5]))}."
        )
    return result


def _clone_link_table(
    table: pd.DataFrame,
    *,
    link_name: str,
    schema: EntitySchema,
    clone_count: int,
    id_multiplier: int,
) -> pd.DataFrame:
    links = {link.name: link for link in schema.links}
    link = links[link_name]
    id_columns = (
        schema.entity_id_column(link.left_entity),
        schema.entity_id_column(link.right_entity),
    )
    missing = [column for column in id_columns if column not in table]
    if missing:
        raise ValueError(
            f"link table {link_name!r} is missing ID column(s): {missing}."
        )

    clones: list[pd.DataFrame] = []
    for clone_index in range(clone_count):
        clone = table.copy(deep=True)
        for column in id_columns:
            clone[column] = _remap_ids(
                clone[column].to_numpy(),
                clone_index=clone_index,
                id_multiplier=id_multiplier,
            )
        clones.append(clone)
    return pd.concat(clones, ignore_index=True)


def _entity_id_columns(schema: EntitySchema, entity: str) -> tuple[str, ...]:
    if entity == schema.person_entity:
        return (
            schema.person_id_column,
            *(schema.membership_column(group) for group in schema.group_entities),
        )
    return (schema.entity_id_column(entity),)


def _person_reference_columns(
    table: pd.DataFrame, *, schema: EntitySchema, entity: str
) -> tuple[str, ...]:
    """Non-structural person columns whose values are ``person_id``s.

    The clone renumbers ``person_id``, so a column that *names* a person has
    to move with it or it silently points into the other support arm. These
    are the only such columns on the US person table
    (:data:`US_PERSON_REFERENCE_ID_COLUMNS`); ``source_person_id`` and its
    siblings are deliberately excluded — a source identity is the
    clone-stable key several operators draw on.
    """

    if entity != schema.person_entity:
        return ()
    return tuple(
        column for column in US_PERSON_REFERENCE_ID_COLUMNS if column in table.columns
    )


def _remap_person_reference_ids(
    values: Sequence[Any],
    *,
    clone_index: int,
    id_multiplier: int,
) -> np.ndarray:
    """Shift a person-referencing column, leaving the 0 sentinel alone.

    ``0`` means "no such person" on these columns, so it must not be shifted
    into ``clone_index * id_multiplier`` — a valid-looking id naming a
    stranger. A missing value (a row, such as a preassembled PUF tax-detail
    person, that never had a parent pointer to resolve) is that same
    "unknown" and is written as ``0``.
    """

    known = pd.to_numeric(pd.Series(values), errors="coerce").fillna(0)
    shifted = _remap_ids(
        known.to_numpy(),
        clone_index=clone_index,
        id_multiplier=id_multiplier,
    )
    original = _validated_integral_ids(
        known.to_numpy(), label="PUF support person references"
    )
    return np.where(original == 0, 0, shifted).astype(np.int64)


def _validate_channels(channels: Sequence[str]) -> tuple[str, ...]:
    if isinstance(channels, str):
        raise ValueError("support channels must be a sequence of names, not a string.")
    values = tuple(channels)
    if len(values) < 2:
        raise ValueError("PUF support expansion requires at least two channels.")
    bad = [value for value in values if not isinstance(value, str) or not value]
    if bad:
        raise ValueError("support channels must be non-empty strings.")
    if len(set(values)) != len(values):
        raise ValueError(f"support channels must be unique, got {values!r}.")
    return values


def _validated_integral_ids(
    values: Sequence[Any],
    *,
    label: str,
) -> np.ndarray:
    """Return int64 IDs only when every input value is exactly integral."""

    try:
        numeric = pd.to_numeric(pd.Series(values), errors="raise")
        as_float = numeric.to_numpy(dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be integral.") from exc
    if (
        not np.isfinite(as_float).all()
        or not np.equal(as_float, np.floor(as_float)).all()
    ):
        raise ValueError(f"{label} must be integral.")
    try:
        integral = numeric.astype("int64").to_numpy()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be integral.") from exc
    if not np.equal(as_float, integral.astype(np.float64)).all():
        raise ValueError(f"{label} must be integral.")
    return integral


def _has_native_assembly_provenance(frame: Frame) -> bool:
    """Validate support metadata and identify a preassembled native frame."""

    expected_by_entity = {
        entity: {
            support_source_id_column(entity),
            support_channel_column(entity),
            support_clone_index_column(entity),
        }
        for entity in frame.entities
    }
    present_by_entity = {
        entity: expected & set(frame.table(entity).columns)
        for entity, expected in expected_by_entity.items()
    }
    present = {column for columns in present_by_entity.values() for column in columns}
    if not present:
        return False
    missing = sorted(
        column
        for entity, expected in expected_by_entity.items()
        for column in expected - present_by_entity[entity]
    )
    if missing:
        raise ValueError(
            f"PUF support expansion metadata is partial; missing column(s): {missing}."
        )

    for entity in frame.entities:
        table = frame.table(entity)
        clone_index_column = support_clone_index_column(entity)
        clone_indices = pd.to_numeric(
            table[clone_index_column],
            errors="coerce",
        )
        if (
            clone_indices.isna().any()
            or not (clone_indices.to_numpy(dtype=np.float64) == 0.0).all()
        ):
            raise ValueError(
                "PUF support expansion metadata column(s) already exist. "
                "The stage should run exactly once."
            )

    missing_spine_source = sorted(
        spine_source_id_column(entity)
        for entity in frame.entities
        if spine_source_id_column(entity) not in frame.table(entity)
    )
    if missing_spine_source:
        raise ValueError(
            "Preassembled support provenance is incomplete; missing raw spine "
            f"source ID column(s): {missing_spine_source}."
        )

    for entity in frame.entities:
        table = frame.table(entity)
        channel_column = support_channel_column(entity)
        channels = table[channel_column]
        if (
            channels.isna().any()
            or not channels.map(
                lambda value: isinstance(value, str) and bool(value)
            ).all()
        ):
            raise ValueError(
                f"Preassembled support channel {channel_column!r} must contain "
                "non-empty strings."
            )
        for source_id_column in (
            support_source_id_column(entity),
            spine_source_id_column(entity),
        ):
            _validated_integral_ids(
                table[source_id_column],
                label=f"Preassembled source IDs in {source_id_column!r}",
            )
    return True


def _reject_metadata_collisions(
    frame: Frame,
    channels: tuple[str, ...],
) -> None:
    expected = {
        column
        for entity in frame.entities
        for column in (
            support_source_id_column(entity),
            spine_source_id_column(entity),
            support_channel_column(entity),
            support_clone_index_column(entity),
        )
    }
    existing = {
        column for entity in frame.entities for column in frame.table(entity).columns
    }
    collisions = sorted(expected & existing)
    if collisions:
        raise ValueError(
            "PUF support expansion metadata column(s) already exist: "
            f"{collisions}. The stage should run exactly once."
        )
    if channels[0] != BASE_ASEC_SUPPORT_CHANNEL:
        raise ValueError(
            f"support channels must start with {BASE_ASEC_SUPPORT_CHANNEL!r} "
            "so the baseline ASEC channel keeps the original IDs."
        )
    if PUF_TAX_DETAIL_SUPPORT_CHANNEL not in channels:
        raise ValueError(
            f"support channels must include {PUF_TAX_DETAIL_SUPPORT_CHANNEL!r}."
        )
    if channels != _DEFAULT_SUPPORT_CHANNELS:
        raise ValueError(
            "PUF support expansion accepts only the canonical ASEC/PUF roles "
            f"{_DEFAULT_SUPPORT_CHANNELS!r}; got {channels!r}."
        )


def _id_multiplier_for_frame(frame: Frame) -> int:
    values = [
        frame.table(entity)[frame.schema.entity_id_column(entity)]
        for entity in frame.entities
    ]
    return _id_multiplier_for_values(*values)


# The decimal remap (id + clone_index * 10**digits(max_id)) must stay inside
# int64 for every clone index the builder can produce. Capping assembled
# source IDs at 10**15 - 1 bounds the multiplier at 10**16, leaving clone
# indices up to 921 before int64 overflow — orders beyond any configured
# clone count. Assembly enforces this bound; _remap_ids re-checks it so a
# violation is a governed ValueError, never an OverflowError.
PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID = 10**15 - 1

_INT64_MAX = 2**63 - 1


def _id_multiplier_for_values(*values: Sequence[Any]) -> int:
    if not values:
        raise ValueError("at least one ID value sequence is required.")
    max_id = 0
    for sequence in values:
        numeric = _validated_integral_ids(
            sequence,
            label="PUF support structural IDs",
        )
        if len(numeric):
            max_id = max(max_id, int(np.abs(numeric).max()))
    return 10 ** max(1, len(str(max_id)))


def _remap_ids(
    ids: Sequence[Any],
    *,
    clone_index: int,
    id_multiplier: int,
) -> np.ndarray:
    values = _validated_integral_ids(
        ids,
        label="PUF support structural IDs",
    )
    if clone_index == 0:
        return values.copy()
    shift = int(clone_index) * int(id_multiplier)
    if len(values) and shift + int(values.max()) > _INT64_MAX:
        raise ValueError(
            "PUF support ID remap would overflow int64: max source ID "
            f"{int(values.max())} with clone index {clone_index} and "
            f"multiplier {id_multiplier} exceeds {_INT64_MAX}. Assembled "
            "source IDs must not exceed "
            f"{PUF_SUPPORT_MAX_CLONE_SAFE_SOURCE_ID}."
        )
    return values + shift


def _tax_unit_model_frame(donor: pd.DataFrame) -> Frame:
    n = len(donor)
    tax_unit = donor.drop(columns=["weight"]).copy()
    tax_unit.insert(0, "tax_unit_id", np.arange(1, n + 1, dtype="int64"))
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, n + 1, dtype="int64"),
            "person_tax_unit_id": tax_unit["tax_unit_id"].to_numpy(),
        }
    )
    schema = EntitySchema(group_entities=("tax_unit",))
    return Frame(
        {"person": person, "tax_unit": tax_unit},
        schema,
        {
            "tax_unit": Weights(
                donor["weight"].to_numpy(dtype=np.float64),
                WeightKind.DESIGN,
            )
        },
    )


def _validated_tail_bound_quantiles(
    outputs: Sequence[str],
    configured: Mapping[str, float],
) -> dict[str, float]:
    """Validate tail-bound configuration against this finalization surface."""

    transformed_outputs = (
        _PUF_TAX_DETAIL_DISCRETE_TAX_UNIT_OUTPUTS
        | _PUF_TAX_DETAIL_BOOLEAN_PERSON_OUTPUTS
    )
    requested = set(outputs)
    active: dict[str, float] = {}
    for output, configured_quantile in configured.items():
        if output not in requested:
            raise ValueError(
                f"PUF tax-detail tail-bound configured output {output!r} is "
                "missing from outputs."
            )
        try:
            quantile = float(configured_quantile)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"PUF tax-detail tail-bound quantile for {output!r} must be in "
                f"(0, 1), got {configured_quantile!r}."
            ) from exc
        if not np.isfinite(quantile) or not 0.0 < quantile < 1.0:
            raise ValueError(
                f"PUF tax-detail tail-bound quantile for {output!r} must be in "
                f"(0, 1), got {configured_quantile!r}."
            )
        if output in transformed_outputs:
            raise ValueError(
                f"PUF tax-detail output {output!r}: tail bound is defined for "
                "amount outputs only."
            )
        active[output] = quantile
    return active


def _weighted_positive_donor_quantile(
    values: Sequence[Any],
    weights: Sequence[Any],
    quantile: float,
) -> float:
    """Return an inverse-CDF quantile over positive, weighted donor support."""

    numeric_values = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(
        dtype=np.float64
    )
    numeric_weights = pd.to_numeric(pd.Series(weights), errors="coerce").to_numpy(
        dtype=np.float64
    )
    if len(numeric_values) != len(numeric_weights):
        raise ValueError(
            "PUF tail-bound donor values and weights must align, got "
            f"{len(numeric_values)} values and {len(numeric_weights)} weights."
        )
    positive = numeric_values > 0.0
    if not (positive & (numeric_weights > 0.0)).any():
        raise ValueError("PUF tail-bound donor has no positive donor support.")
    positive_donor = pd.DataFrame(
        {
            "tail_bound_value": numeric_values[positive],
            "weight": numeric_weights[positive],
        }
    )
    positive_frame = _tax_unit_model_frame(positive_donor)
    return float(
        wquantile(
            positive_frame,
            "tail_bound_value",
            quantile,
            entity="tax_unit",
        )
    )


def _top_slice_means(
    values: np.ndarray,
    weights: np.ndarray,
    slice_weights: np.ndarray,
) -> np.ndarray:
    """Weighted mean of each requested top slice of a donor column.

    The donors are ordered from the largest value down. A slice of donor weight
    ``t`` takes whole donors until their weight reaches ``t`` and the needed
    fraction of the donor at the edge, so the slice holds exactly ``t``. A
    zero-weight slice has no mean; it reads the largest donor value, which no
    draw can exceed, so the bound it implies is vacuous.
    """

    order = np.argsort(-values, kind="stable")
    ordered_values = values[order]
    ordered_weights = weights[order]
    cumulative_weight = np.cumsum(ordered_weights)
    cumulative_mass = np.cumsum(ordered_values * ordered_weights)
    take = np.clip(slice_weights, 0.0, cumulative_weight[-1])
    edge = np.minimum(
        np.searchsorted(cumulative_weight, take, side="left"),
        len(ordered_values) - 1,
    )
    previous = edge - 1
    weight_before = np.where(
        previous >= 0, cumulative_weight[np.maximum(previous, 0)], 0.0
    )
    mass_before = np.where(previous >= 0, cumulative_mass[np.maximum(previous, 0)], 0.0)
    mass = mass_before + (take - weight_before) * ordered_values[edge]
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(take > 0.0, mass / take, ordered_values[0])
    # The mean of a slice lies between its inner edge and the largest value.
    # Running sums can miss that by the last bits (a slice made only of donors
    # at one value can come out a hair below it), which would clip draws that
    # equal the slice's own values, so the exact bounds are restored here.
    return np.clip(means, ordered_values[edge], ordered_values[0])


def _recipient_share_slice_bounds(
    donor_values: Sequence[Any],
    donor_weights: Sequence[Any],
    recipient_weights: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return each recipient's (floor, cap) under the recipient-share bound.

    A recipient whose weight is the share ``s`` of all PUF recipients stands
    for ``s`` of the population. The most positive mass it can carry on an
    amount column is the positive mass of the donor slice holding the same
    share ``s`` of donor weight at the top of the column, so a positive value
    is capped at that mass per unit of slice weight; losses are floored the
    same way from the bottom slice. Within the positive donors the cap is the
    slice's weighted mean, and it falls as the share grows. Only donors with
    positive weight count. A side is infinite only when no such donor has a
    value of that sign, and a zero-weight recipient's cap is the largest
    weighted donor value, which binds nothing a weighted draw can reach.
    Shares make the bound independent of either population's weight scale.
    """

    values = pd.to_numeric(pd.Series(donor_values), errors="coerce").to_numpy(
        dtype=np.float64
    )
    weights = pd.to_numeric(pd.Series(donor_weights), errors="coerce").to_numpy(
        dtype=np.float64
    )
    recipients = np.asarray(recipient_weights, dtype=np.float64)
    if values.ndim != 1 or values.shape != weights.shape:
        raise ValueError(
            "Recipient-share bound donor values and weights must be aligned "
            f"1-D arrays, got {values.shape} and {weights.shape}."
        )
    if recipients.ndim != 1:
        raise ValueError("Recipient-share bound recipient weights must be 1-D.")
    if len(values) == 0:
        raise ValueError("Recipient-share bound needs at least one donor.")
    if not (np.isfinite(values).all() and np.isfinite(weights).all()):
        raise ValueError("Recipient-share bound donor values must be finite.")
    if not np.isfinite(recipients).all():
        raise ValueError("Recipient-share bound recipient weights must be finite.")
    if (weights < 0.0).any() or (recipients < 0.0).any():
        raise ValueError("Recipient-share bound weights must be nonnegative.")
    donor_total = float(weights.sum())
    recipient_total = float(recipients.sum())
    if donor_total <= 0.0 or recipient_total <= 0.0:
        raise ValueError("Recipient-share bound weights must have positive mass.")
    slice_weights = recipients / recipient_total * donor_total
    # Only donors with weight stand for anyone, and a zero-weight donor cannot
    # be drawn (the forests resample by weight), so slices and the largest
    # value come from the weighted donors alone.
    weighted = weights > 0.0
    values = values[weighted]
    weights = weights[weighted]
    # Ordering by the positive part orders the top slice exactly as the values
    # do; donors at or below zero tie at zero and add no positive mass.
    top = _top_slice_means(np.maximum(values, 0.0), weights, slice_weights)
    bottom = -_top_slice_means(np.maximum(-values, 0.0), weights, slice_weights)
    cap = np.where(top > 0.0, top, np.inf)
    floor = np.where(bottom < 0.0, bottom, -np.inf)
    return floor, cap


def _largest_grid_values_within(caps: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Lower each finite cap to the largest positive ``grid`` value not above it.

    A capped value that is itself a grid value snaps to itself, and every value
    at or below it snaps to a grid value at or below it, so snapping after the
    bound cannot carry a value past it. Only positive grid values are used: a
    cap below the smallest of them keeps that smallest value, so the bound
    never turns a positive draw into a zero. How many records carry a sparse
    output is the donor-rate sparsification's job, not this bound's.
    """

    lowered = np.array(caps, dtype=np.float64, copy=True)
    positive_grid = grid[grid > 0.0]
    finite = np.isfinite(lowered)
    if not finite.any() or len(positive_grid) == 0:
        return lowered
    position = np.searchsorted(positive_grid, lowered[finite], side="right") - 1
    lowered[finite] = positive_grid[np.maximum(position, 0)]
    return lowered


def _tax_unit_household_weights(
    frame: Frame,
    tax_unit_ids: Sequence[Any],
) -> np.ndarray:
    """Resolve household design weights for tax units in the requested order."""

    household = frame.table("household")
    household_weights = frame.weights_for("household").values
    if len(household_weights) != len(household):
        raise ValueError(
            "Household weights must align with household rows, got "
            f"{len(household_weights)} weights for {len(household)} households."
        )
    weight_by_household_id = pd.Series(
        np.asarray(household_weights, dtype=np.float64),
        index=household["household_id"].to_numpy(),
    )
    household_id_by_tax_unit_id = (
        frame.table("person")
        .groupby("person_tax_unit_id", sort=False)["person_household_id"]
        .first()
    )
    requested = pd.Series(np.asarray(tax_unit_ids), dtype=object)
    resolved = requested.map(household_id_by_tax_unit_id).map(weight_by_household_id)
    if resolved.isna().any():
        missing = requested.loc[resolved.isna()].tolist()
        raise ValueError(
            "Could not resolve household weights for PUF recipient tax unit(s): "
            f"{missing}."
        )
    return resolved.to_numpy(dtype=np.float64)


def _formula_owned_engine() -> Any | None:
    """An import-free PolicyEngine-US source index, or ``None`` if absent.

    Importing ``policyengine_us`` constructs a full tax-benefit system, and a
    second adapter system registers another complete set of variable modules.
    The ownership guard needs only class metadata, so the source index parses
    the installed variable declarations without importing the country package.
    A missing ``[us]`` extra still degrades to the static seed set.
    """
    try:
        from microcosm.frame.adapters.policyengine_us import (
            PolicyEngineUSVariableMetadataIndex,
        )
    except ImportError:
        return None
    try:
        return PolicyEngineUSVariableMetadataIndex()
    except ImportError:
        return None


def resolve_formula_owned_outputs(
    requested: Iterable[str],
    *,
    engine: Any | None = None,
) -> set[str]:
    """Return the formula-owned names among ``requested``.

    The rejection set is the union of two sources:

    - the static :data:`PUF_TAX_DETAIL_FORMULA_OWNED_OUTPUTS` seed set (always
      applied, so the guard works even without ``policyengine_us`` installed),
      and
    - the set PolicyEngine-US variable metadata reports as formula-owned for
      exactly the requested names (a variable with a formula, an
      ``adds``/``subtracts`` aggregation, or a compatibility-blocked aggregate)
      — the part that keeps the guard current as the engine adds variables
      (microcosm issue #301).

    Deriving the second source from metadata means a newly added formula-owned
    aggregate is rejected the moment it appears in a requested output list, with
    no edit to the static set required.

    Args:
        requested: The output variable names a fit intends to impute/persist.
        engine: A metadata source exposing ``formula_owned_outputs(names) ->
            set[str]`` (a
            :class:`~microcosm.frame.adapters.policyengine_us.PolicyEngineUSVariableMetadataIndex`
            in production). ``None`` resolves one lazily, falling back to the
            static seed set when ``policyengine_us`` is not installed.

    Returns:
        The subset of ``requested`` that is formula-owned.
    """
    requested_set = set(requested)
    rejected = requested_set & PUF_TAX_DETAIL_FORMULA_OWNED_OUTPUTS
    if engine is None:
        engine = _formula_owned_engine()
    if engine is not None:
        try:
            rejected |= set(engine.formula_owned_outputs(requested_set))
        except ImportError:
            # An injected metadata source may resolve the optional package
            # lazily; degrade to the static seed exactly as when unavailable.
            pass
    return rejected


def assert_formula_owned_blocklist_current(engine: Any | None = None) -> None:
    """Fail if the static seed set has drifted from engine metadata.

    Every name in :data:`PUF_TAX_DETAIL_FORMULA_OWNED_OUTPUTS` must still be
    formula-owned according to PolicyEngine-US, so a stale entry (a variable the
    engine has since turned into a plain input, or renamed away) cannot silently
    linger in the blocklist and wrongly reject a legitimate leaf. This is the
    reverse-direction check to :func:`resolve_formula_owned_outputs`: the latter
    catches formula-owned names *missing* from the static set, this catches
    static names the engine no longer *considers* formula-owned.

    A no-op when no metadata index is available or an injected source reports
    the optional package missing, so the check runs only where the ``[us]``
    extra is installed — the build.

    Raises:
        ValueError: If a static-set entry is not reported formula-owned by the
            engine, naming the drifted entries.
    """
    if engine is None:
        engine = _formula_owned_engine()
    if engine is None:
        return
    try:
        still_formula_owned = engine.formula_owned_outputs(
            PUF_TAX_DETAIL_FORMULA_OWNED_OUTPUTS
        )
    except ImportError:
        # Missing [us] extra at call time: same no-op as having no engine.
        return
    drifted = sorted(PUF_TAX_DETAIL_FORMULA_OWNED_OUTPUTS - set(still_formula_owned))
    if drifted:
        raise ValueError(
            "PUF_TAX_DETAIL_FORMULA_OWNED_OUTPUTS has stale entries no longer "
            f"reported as formula-owned by PolicyEngine-US: {drifted}. Remove "
            "them (each blocklist entry must still be a formula-owned output)."
        )


def _reject_formula_owned_outputs(
    person_outputs: Sequence[str],
    tax_unit_outputs: Sequence[str],
    *,
    engine: Any | None = None,
) -> None:
    requested = (set(person_outputs) | set(tax_unit_outputs)) - set(EDUCATION_TOTALS)
    formula_owned = sorted(resolve_formula_owned_outputs(requested, engine=engine))
    if formula_owned:
        raise ValueError(
            "PUF tax-detail support outputs must be PolicyEngine leaf inputs, "
            f"not formula-owned aggregate outputs: {formula_owned}."
        )


def puf_recipient_predictor_universe_receipt(
    frame: Frame,
    *,
    predictors: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_PREDICTORS,
    person_outputs: Sequence[str] = PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
) -> dict[str, object]:
    """Recompute the strict recipient feature/universe receipt for validation."""

    tax_unit = frame.table("tax_unit")
    puf_mask = puf_tax_detail_clone_mask(tax_unit, entity="tax_unit")
    if not puf_mask.any():
        raise ValueError("PUF detail clone has no tax-unit rows.")
    _features, receipt = _strict_recipient_predictor_surface(
        frame,
        puf_mask,
        tuple(predictors),
        person_outputs=tuple(person_outputs),
    )
    return json.loads(json.dumps(receipt))


def _strict_recipient_predictor_surface(
    frame: Frame,
    recipient_mask: np.ndarray,
    predictors: Sequence[str],
    *,
    person_outputs: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build strict features and the exact source-universe receipt together."""

    tax_unit = frame.table("tax_unit")
    person = frame.table("person")
    recipient_ids = tax_unit.loc[recipient_mask, "tax_unit_id"]
    person_scope = person["person_tax_unit_id"].isin(recipient_ids)
    source_plans = {
        str(predictor): _strict_predictor_source_plan(
            str(predictor),
            tax_unit=tax_unit,
            person=person,
        )
        for predictor in predictors
    }
    if any(
        plan.source_column in _PUF_COMPOSITE_INCOME_SOURCES
        for plan in source_plans.values()
    ):
        # Refuse a missing or unknown role by name here; the completeness
        # check below would name only the predictors it leaves missing.
        _recipient_filer_rows(frame, recipient_mask)
    source_mapping = {
        predictor: {
            "entity": plan.entity,
            "columns": list(plan.columns),
        }
        for predictor, plan in source_plans.items()
    }
    universe_columns = tuple(
        dict.fromkeys(
            source_column
            for plan in source_plans.values()
            if plan.entity == "person"
            for source_column in plan.columns
            if source_column in ACS_PUMS_EARNINGS_SOURCE_COLUMNS
        )
    )
    structural_absence_masks: Mapping[str, pd.Series] = {}
    source_universe_rules: Mapping[str, object] = {}
    if universe_columns:
        universe_predictors = [
            predictor
            for predictor, plan in source_plans.items()
            if plan.entity == "person" and set(plan.columns) & set(universe_columns)
        ]
        universe = resolve_acs_pums_earnings_universe(
            frame,
            columns=universe_columns,
            person_scope=person_scope,
            boundary=(
                f"PUF recipient predictor source universe for {universe_predictors}"
            ),
        )
        structural_absence_masks = universe.structural_absence_masks
        receipt = dict(universe.receipt)
        source_universe_rules = receipt["rules"]
        receipt["source_universe_sha256"] = receipt.pop("sha256")
    else:
        receipt = {
            "version": 1,
            "policy": "asec_consistent_receipted_universe_zero",
            "rules": {},
            "structurally_absent_person_rows": 0,
            "affected_tax_unit_rows": 0,
            "empty_universe_tax_unit_rows": 0,
            "raw_pums_source_cells_mutated": False,
            "mapped_person_cells_materialized": False,
        }

    _require_complete_recipient_predictor_sources(
        frame,
        recipient_mask,
        predictors,
        structural_absence_masks=structural_absence_masks,
        source_universe_rules=source_universe_rules,
        source_plans=source_plans,
    )
    features = _tax_unit_feature_frame(
        frame,
        predictors,
        preserve_nulls=True,
        source_plans=source_plans,
    )
    _require_complete_recipient_predictors(features, recipient_mask, predictors)
    recipient_features = features.loc[recipient_mask, list(predictors)]
    receipt.update(
        {
            "predictor_source_mapping": source_mapping,
            "recipient_tax_unit_rows": int(recipient_mask.sum()),
            "recipient_feature_values_sha256": _predictor_feature_values_sha256(
                recipient_features,
                tax_unit.loc[recipient_mask, "tax_unit_id"],
            ),
            "person_output_allocation": _earnings_allocation_receipt(
                frame,
                recipient_mask,
                person_scope=person_scope,
                person_outputs=person_outputs,
            ),
        }
    )
    receipt["sha256"] = _receipt_sha256(receipt)
    return features, receipt


def _earnings_allocation_receipt(
    frame: Frame,
    recipient_mask: np.ndarray,
    *,
    person_scope: pd.Series,
    person_outputs: Sequence[str],
) -> dict[str, object]:
    """Describe the exact cross-arm allocation universe bound into QRF banks."""

    person = frame.table("person")
    earnings_outputs = sorted(
        set(person_outputs) & _PUF_EARNINGS_UNIVERSE_PERSON_OUTPUTS
    )
    rule_ids = sorted(
        f"acs_2024_pums_{source.lower()}_age_15_plus"
        for source in ACS_PUMS_EARNINGS_SOURCE_COLUMNS.values()
    )
    if not earnings_outputs:
        return {
            "minimum_age": ACS_PUMS_EARNINGS_MINIMUM_AGE,
            "person_outputs": [],
            "policy": "not_applicable_without_earnings_person_outputs",
            "out_of_universe_person_rows": 0,
            "empty_eligible_tax_unit_rows": 0,
            "first_person_fallback_out_of_universe_rows": 0,
            "rule_ids": rule_ids,
        }
    age = pd.to_numeric(person["age"], errors="coerce")
    out_of_universe = person_scope & age.lt(ACS_PUMS_EARNINGS_MINIMUM_AGE)
    scoped_people = person.loc[person_scope, ["person_tax_unit_id"]].copy()
    filers = _recipient_filer_rows(frame, recipient_mask)
    scoped_people["eligible"] = (
        age.ge(ACS_PUMS_EARNINGS_MINIMUM_AGE).to_numpy() & filers
    )[person_scope.to_numpy()]
    eligible_by_unit = scoped_people.groupby("person_tax_unit_id", sort=False)[
        "eligible"
    ].any()
    return {
        "minimum_age": ACS_PUMS_EARNINGS_MINIMUM_AGE,
        "person_outputs": earnings_outputs,
        "policy": (
            "allocate only to age-15-plus heads and spouses; age-15-plus "
            "dependents keep their survey amount; explicit zero under age 15"
        ),
        "out_of_universe_person_rows": int(out_of_universe.sum()),
        "empty_eligible_tax_unit_rows": int((~eligible_by_unit).sum()),
        "first_person_fallback_out_of_universe_rows": 0,
        "rule_ids": rule_ids,
    }


def _predictor_person_source_columns(
    source: str,
    person: pd.DataFrame,
) -> tuple[str, ...]:
    if source == "filing_status_code" or source == "tax_unit_person_count":
        return ()
    if source in ("head_age", "spouse_age"):
        return ("age", TAX_UNIT_ROLE_COLUMN)
    if source == "head_is_female":
        return ("is_female", TAX_UNIT_ROLE_COLUMN)
    if source == "dependent_count":
        return (TAX_UNIT_ROLE_COLUMN,)
    if source in _PUF_COMPOSITE_INCOME_SOURCES:
        # The role says whose amounts count: the head's and spouse's.
        return (
            *dict.fromkeys(
                column
                for component in _PUF_COMPOSITE_INCOME_SOURCES[source]
                for column in _predictor_person_source_columns(component, person)
            ),
            TAX_UNIT_ROLE_COLUMN,
        )
    if source == "dividend_income" and source not in person.columns:
        return ("non_qualified_dividend_income", "qualified_dividend_income")
    if source not in person.columns and source in _PREDICTOR_LEAF_ALIASES:
        return _PREDICTOR_LEAF_ALIASES[source]
    return (source,)


def _strict_predictor_source_plan(
    predictor: str,
    *,
    tax_unit: pd.DataFrame,
    person: pd.DataFrame,
) -> _PredictorSourcePlan:
    """Resolve one strict predictor source and reject ambiguous grain collisions."""

    source = _predictor_source_column(predictor)
    if source == "filing_status_code":
        columns = (
            ("filing_status_input",)
            if "filing_status_input" in tax_unit
            else ("filing_status",)
        )
        return _PredictorSourcePlan(source, "tax_unit", columns)
    if source == "tax_unit_person_count":
        return _PredictorSourcePlan(source, "derived", ("person_tax_unit_id",))
    if source in PUF_TAX_DETAIL_DEMOGRAPHIC_SOURCES:
        return _PredictorSourcePlan(
            source, "person", _predictor_person_source_columns(source, person)
        )
    if source in _PUF_COMPOSITE_INCOME_SOURCES:
        # Every component must resolve at person grain, exactly as the
        # retired income predictors did, so the ACS earnings-universe receipt
        # and the null checks keep covering the same survey cells.
        for component in _PUF_COMPOSITE_INCOME_SOURCES[source]:
            component_plan = _strict_predictor_source_plan(
                _PUF_PREDICTOR_PREFIX + component, tax_unit=tax_unit, person=person
            )
            if component_plan.entity != "person":
                raise ValueError(
                    f"PUF {source} component "
                    f"{component!r} resolves at {component_plan.entity} grain; "
                    "every component must be a person-grain survey amount."
                )
        return _PredictorSourcePlan(
            source, "person", _predictor_person_source_columns(source, person)
        )

    person_columns = _predictor_person_source_columns(source, person)
    person_source_present = all(column in person for column in person_columns)
    tax_unit_source_present = source in tax_unit
    if tax_unit_source_present and person_source_present:
        raise ValueError(
            "PUF recipient predictor source is ambiguous across entity grains: "
            f"{predictor!r} resolves to tax_unit.{source} and person column(s) "
            f"{list(person_columns)}. Remove the colliding tax-unit column or "
            "declare a single canonical source."
        )
    if tax_unit_source_present:
        return _PredictorSourcePlan(source, "tax_unit", (source,))
    return _PredictorSourcePlan(source, "person", person_columns)


def _predictor_feature_values_sha256(
    features: pd.DataFrame,
    tax_unit_ids: pd.Series,
) -> str:
    values = features.copy()
    values.insert(0, "tax_unit_id", tax_unit_ids.to_numpy(copy=True))
    header = {
        "columns": list(values.columns),
        "dtypes": [str(values[column].dtype) for column in values.columns],
    }
    digest = hashlib.sha256(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    )
    digest.update(
        pd.util.hash_pandas_object(values, index=False).to_numpy(dtype="<u8").tobytes()
    )
    return digest.hexdigest()


def _receipt_sha256(receipt: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(
            receipt,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _tax_unit_feature_frame(
    frame: Frame,
    columns: Sequence[str],
    *,
    preserve_nulls: bool = False,
    source_plans: Mapping[str, _PredictorSourcePlan] | None = None,
) -> pd.DataFrame:
    """Build the tax-unit predictor surface under the active absence policy.

    The legacy policy zero-fills every missing predictor cell — the exact
    boundary the microcosm#578 audit identified as collapsing recipient draws
    to zero-conditioned degenerates.  Under ``preserve_nulls`` absence
    propagates as null (a leaf-alias sum is null wherever any undeclared
    component is null, and an entirely absent component column is null
    everywhere) so the strict recipient check can fail closed by name instead
    of a silent fill. Exact documented earnings-universe zeros are already
    materialized on the person table by their named rule, so ordinary addition
    handles child-only units without a special null coercion. Structural person
    counts are not absence and stay zero-filled.

    The income rank and the earnings flag add up each recipient unit's head and
    spouse, because a donor total holds nobody else's income; both policies
    refuse a missing or unknown role (microcosm#2105). Every other predictor
    covers all of the unit's people. The rank and the flag are NaN outside the
    recipient rows.
    """

    tax_unit = frame.table("tax_unit")
    person = frame.table("person")
    result = pd.DataFrame(index=tax_unit.index)
    recipient_rows = np.zeros(0, dtype=bool)
    filer_rows = np.zeros(0, dtype=bool)
    if any(
        _predictor_source_column(column) in _PUF_COMPOSITE_INCOME_SOURCES
        for column in columns
    ):
        recipient_rows = np.asarray(
            puf_tax_detail_clone_mask(tax_unit, entity="tax_unit"), dtype=bool
        )
        filer_rows = _recipient_filer_rows(frame, recipient_rows)

    def resolve(
        source_column: str,
        plan: _PredictorSourcePlan | None,
    ) -> Any:
        if (plan is not None and plan.source_column == "filing_status_code") or (
            plan is None and source_column == "filing_status_code"
        ):
            source = tax_unit.get("filing_status_input")
            if source is None:
                source = tax_unit.get("filing_status")
            if source is None:
                raise ValueError("tax_unit table lacks filing-status input.")
            return _filing_status_codes(source, preserve_nulls=preserve_nulls)
        if (plan is not None and plan.entity == "derived") or (
            plan is None and source_column == "tax_unit_person_count"
        ):
            return (
                person.groupby("person_tax_unit_id", sort=False)
                .size()
                .reindex(tax_unit["tax_unit_id"])
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        if (plan is not None and plan.entity == "tax_unit") or (
            plan is None and source_column in tax_unit.columns
        ):
            tax_unit_source = plan.columns[0] if plan is not None else source_column
            numeric = pd.to_numeric(
                tax_unit[tax_unit_source],
                errors="raise" if preserve_nulls else "coerce",
            )
            return numeric if preserve_nulls else numeric.fillna(0.0)
        return _person_tax_unit_sum(
            frame,
            source_column,
            preserve_nulls=preserve_nulls,
        )

    demographics: pd.DataFrame | None = None
    for column in columns:
        source_column = _predictor_source_column(column)
        plan = None if source_plans is None else source_plans[str(column)]
        if source_column in PUF_TAX_DETAIL_DEMOGRAPHIC_SOURCES:
            if demographics is None:
                demographics = _recipient_tax_unit_demographics(
                    frame, preserve_nulls=preserve_nulls
                )
            result[column] = demographics[source_column].to_numpy(dtype=np.float64)
        elif source_column in _PUF_COMPOSITE_INCOME_SOURCES:
            components = []
            for component in _PUF_COMPOSITE_INCOME_SOURCES[source_column]:
                if component in tax_unit.columns and not any(
                    person_column in person.columns
                    for person_column in _predictor_person_source_columns(
                        component, person
                    )
                ):
                    raise ValueError(
                        f"PUF {source_column} component {component!r} is only a "
                        "tax-unit total, which does not say how much of it the "
                        "head and spouse have; it must be a person amount "
                        "(microcosm#2105)."
                    )
                components.append(
                    _person_tax_unit_sum(
                        frame,
                        component,
                        preserve_nulls=preserve_nulls,
                        people=filer_rows,
                    )
                )
            if source_column == PUF_TAX_DETAIL_INCOME_RANK_SOURCE:
                # The filers' weighted rank within the PUF-detail recipient
                # rows (microcosm#982). Those rows hold each survey unit
                # exactly once, so this is its rank in the survey population,
                # independent of any other spine or clone channel the frame
                # carries. The donor is ranked in the PUF population the same
                # way; other rows get NaN.
                total = np.zeros(len(tax_unit), dtype=np.float64)
                for values in components:
                    total += values
                total[~recipient_rows] = np.nan
                result[column] = _weighted_top_rank_share(
                    total,
                    frame.resolve_weights("tax_unit").values,
                )
            else:
                flag = _earnings_indicator(components)
                flag[~recipient_rows] = np.nan
                result[column] = flag
        else:
            result[column] = resolve(source_column, plan)
    return result


def _recipient_tax_unit_demographics(
    frame: Frame,
    *,
    preserve_nulls: bool,
) -> pd.DataFrame:
    """Survey-side tax-unit demographics for the PUF predictors (microcosm#982)."""

    tax_unit = frame.table("tax_unit")
    person = frame.table("person")
    missing = [
        column
        for column in ("age", "is_female", TAX_UNIT_ROLE_COLUMN)
        if column not in person.columns
    ]
    if missing:
        raise ValueError(
            f"PUF recipient demographic predictors require person column(s) {missing}."
        )
    return _tax_unit_demographics(
        tax_unit["tax_unit_id"].to_numpy(),
        person["person_tax_unit_id"].to_numpy(),
        age=person["age"].to_numpy(),
        is_female=person["is_female"].to_numpy(),
        role=person[TAX_UNIT_ROLE_COLUMN].to_numpy(),
        preserve_nulls=preserve_nulls,
    )


def _recipient_filer_rows(frame: Frame, recipient_rows: np.ndarray) -> np.ndarray:
    """Mark the head and spouse of every recipient tax unit (microcosm#2105).

    The predictors that ask for the filers and the placement of a drawn total
    both use it. Only recipients' roles are read. A recipient without one of
    the three declared roles is refused, never counted as a filer or as a
    dependent.
    """

    person = frame.table("person")
    if TAX_UNIT_ROLE_COLUMN not in person.columns:
        raise ValueError(
            "PUF tax detail is read from and placed on each tax unit's filers "
            f"and needs person column {TAX_UNIT_ROLE_COLUMN!r} (microcosm#2105)."
        )
    recipient_ids = frame.table("tax_unit").loc[recipient_rows, "tax_unit_id"]
    members = person["person_tax_unit_id"].isin(recipient_ids).to_numpy(dtype=bool)
    filers = np.zeros(len(person), dtype=bool)
    filers[members] = tax_unit_filer_mask(person.loc[members, TAX_UNIT_ROLE_COLUMN])
    return filers


def _person_tax_unit_sum(
    frame: Frame,
    column: str,
    *,
    preserve_nulls: bool = False,
    people: np.ndarray | None = None,
) -> np.ndarray:
    """Add up a person column by tax unit, over ``people`` or over everybody.

    A unit with nobody to add up is null when nulls are preserved, else 0.
    """

    person = frame.table("person")
    tax_unit = frame.table("tax_unit")
    if column == "dividend_income" and column not in person.columns:
        values = _optional_person(
            person,
            "non_qualified_dividend_income",
            preserve_nulls=preserve_nulls,
        ) + _optional_person(
            person,
            "qualified_dividend_income",
            preserve_nulls=preserve_nulls,
        )
    elif column not in person.columns and column in _PREDICTOR_LEAF_ALIASES:
        values = np.zeros(len(person), dtype=np.float64)
        for leaf in _PREDICTOR_LEAF_ALIASES[column]:
            values += _optional_person(
                person,
                leaf,
                preserve_nulls=preserve_nulls,
            )
    else:
        if column not in person.columns:
            raise ValueError(
                f"Cannot build tax-unit predictor {column!r}; no matching "
                "tax_unit column or person column exists."
            )
        numeric = pd.to_numeric(
            person[column],
            errors="raise" if preserve_nulls else "coerce",
        )
        if not preserve_nulls:
            numeric = numeric.fillna(0.0)
        values = numeric
    amounts = pd.DataFrame(
        {
            "person_tax_unit_id": person["person_tax_unit_id"],
            column: np.asarray(values, dtype=np.float64),
        }
    )
    if people is not None:
        amounts = amounts.loc[people]
    grouped_frame = amounts.groupby("person_tax_unit_id", sort=False)[column]
    if preserve_nulls:
        # ``sum`` normally skips partial nulls, which would turn a missing
        # member-level source into an observed unit total.  Poison any such
        # group so strict recipient validation sees the absence by name.
        grouped = grouped_frame.sum(min_count=1)
        grouped[grouped_frame.count() != grouped_frame.size()] = np.nan
        return grouped.reindex(tax_unit["tax_unit_id"]).to_numpy()
    grouped = grouped_frame.sum()
    return grouped.reindex(tax_unit["tax_unit_id"]).fillna(0.0).to_numpy()


def _optional_person(
    person: pd.DataFrame,
    column: str,
    *,
    preserve_nulls: bool = False,
) -> np.ndarray:
    if column not in person.columns:
        if preserve_nulls:
            return np.full(len(person), np.nan, dtype=np.float64)
        return np.zeros(len(person), dtype=np.float64)
    numeric = pd.to_numeric(
        person[column],
        errors="raise" if preserve_nulls else "coerce",
    )
    if not preserve_nulls:
        numeric = numeric.fillna(0.0)
    return numeric.to_numpy(dtype=np.float64)


def _require_complete_recipient_predictor_sources(
    frame: Frame,
    recipient_mask: np.ndarray,
    predictors: Sequence[str],
    *,
    structural_absence_masks: Mapping[str, pd.Series] | None = None,
    source_universe_rules: Mapping[str, object] | None = None,
    source_plans: Mapping[str, _PredictorSourcePlan] | None = None,
) -> None:
    """Reject raw recipient absence before feature conversion or coercion."""

    tax_unit = frame.table("tax_unit")
    person = frame.table("person")
    recipient_ids = tax_unit.loc[recipient_mask, "tax_unit_id"]
    absence_masks = structural_absence_masks or {}
    universe_rules = source_universe_rules or {}
    offenders: dict[str, int] = {}
    offender_rule_ids: dict[str, list[str]] = {}
    for predictor in predictors:
        predictor_rule_ids: set[str] = set()
        plan = (
            source_plans[str(predictor)]
            if source_plans is not None
            else _strict_predictor_source_plan(
                str(predictor), tax_unit=tax_unit, person=person
            )
        )
        if plan.source_column == "filing_status_code":
            values = tax_unit.get("filing_status_input")
            if values is None:
                values = tax_unit.get("filing_status")
            missing = (
                np.ones(int(recipient_mask.sum()), dtype=bool)
                if values is None
                else values.loc[recipient_mask].isna().to_numpy()
            )
        elif plan.entity == "derived":
            missing = np.zeros(int(recipient_mask.sum()), dtype=bool)
        elif plan.entity == "tax_unit":
            missing = tax_unit.loc[recipient_mask, plan.columns[0]].isna().to_numpy()
        else:
            source_columns = plan.columns
            absent_columns = [
                column for column in source_columns if column not in person.columns
            ]
            if absent_columns:
                missing = np.ones(int(recipient_mask.sum()), dtype=bool)
            else:
                link = person["person_tax_unit_id"]
                relevant = link.isin(recipient_ids)
                observed_ids = set(link.loc[relevant].tolist())
                unauthorized_nulls = pd.DataFrame(index=person.index[relevant])
                for source_column in source_columns:
                    source_null = person.loc[relevant, source_column].isna()
                    structural = absence_masks.get(source_column)
                    rule = universe_rules.get(source_column)
                    if structural is not None:
                        if not structural.index.equals(person.index):
                            raise ValueError(
                                "Recipient predictor structural-absence mask for "
                                f"{source_column!r} is not aligned."
                            )
                        if not isinstance(rule, Mapping):
                            raise ValueError(
                                "Recipient predictor structural-absence mask for "
                                f"{source_column!r} has no named universe rule."
                            )
                        rule_id = rule.get("rule_id")
                        raw_source_column = rule.get("source_column")
                        source_channel = rule.get("source_channel")
                        if not isinstance(rule_id, str) or not rule_id:
                            raise ValueError(
                                "Recipient predictor source-universe rule for "
                                f"{source_column!r} has no rule_id."
                            )
                        predictor_rule_ids.add(rule_id)
                        if (
                            not isinstance(raw_source_column, str)
                            or not raw_source_column
                        ):
                            raise ValueError(
                                f"{rule_id}: source-universe rule has no source_column."
                            )
                        if not isinstance(source_channel, str) or not source_channel:
                            raise ValueError(
                                f"{rule_id}: source-universe rule has no source_channel."
                            )
                        if raw_source_column not in person:
                            source_null |= True
                        else:
                            raw_null = person.loc[relevant, raw_source_column].isna()
                            raw_authority_scope = (
                                person.loc[relevant, support_channel_column("person")]
                                .astype(str)
                                .eq(source_channel)
                            )
                            # Raw PUMS blanks are authorized only below the named
                            # age floor. The mapped cell itself must already be the
                            # rule-applied numeric zero on those rows.
                            source_null |= (
                                raw_null
                                & raw_authority_scope
                                & ~structural.loc[relevant]
                            )
                    unauthorized_nulls[source_column] = source_null
                null_source = unauthorized_nulls.any(axis=1)
                null_ids = set(link.loc[relevant].loc[null_source].tolist())
                missing = np.asarray(
                    [
                        tax_unit_id not in observed_ids or tax_unit_id in null_ids
                        for tax_unit_id in recipient_ids
                    ],
                    dtype=bool,
                )
        count = int(missing.sum())
        if count:
            offenders[str(predictor)] = count
            if predictor_rule_ids:
                offender_rule_ids[str(predictor)] = sorted(predictor_rule_ids)
    if offenders:
        named_rules = (
            f" Named source-universe rules: {offender_rule_ids}."
            if offender_rule_ids
            else ""
        )
        raise ValueError(
            "PUF recipient predictor source(s) have missing values before "
            f"coercion: {offenders} (of {int(len(recipient_ids))} recipient rows). "
            "This is a terminal stacked-spine failure; complete the source or "
            "declare its exact source universe before the PUF pass."
            f"{named_rules}"
        )


def _require_complete_recipient_predictors(
    features: pd.DataFrame,
    recipient_mask: np.ndarray,
    predictors: Sequence[str],
) -> None:
    """Fail closed when any recipient row is missing a predictor value.

    The microcosm#578 audit found the primary QRF silently zero-filling
    target-like predictors on recipient rows whose source never measured
    them, collapsing those draws to degenerate near-zero values.  Under the
    stacked-spine doctrine that absence is a named terminal failure: the
    PUF pass runs only after gap-fill has made every predictor observable on
    every origin.
    """

    recipient = features.loc[recipient_mask, list(predictors)]
    null_counts = recipient.isna().sum()
    offenders = {
        str(name): int(count) for name, count in null_counts.items() if int(count)
    }
    if offenders:
        raise ValueError(
            "PUF recipient predictor(s) have missing values on recipient "
            f"rows: {offenders} (of {int(len(recipient))} recipient rows). "
            "The primary QRF must not zero-fill absence (microcosm#578); "
            "gap-fill the stacked spine before the PUF pass."
        )
    numeric = recipient.to_numpy(dtype=np.float64)
    nonfinite_counts = (~np.isfinite(numeric)).sum(axis=0)
    nonfinite_offenders = {
        str(name): int(count)
        for name, count in zip(recipient.columns, nonfinite_counts, strict=True)
        if int(count)
    }
    if nonfinite_offenders:
        raise ValueError(
            "PUF recipient predictor(s) have nonfinite values on recipient "
            f"rows: {nonfinite_offenders} (of {int(len(recipient))} recipient rows). "
            "The primary QRF requires a finite feature surface before fitting."
        )


def _ensure_float_output_column(
    table: pd.DataFrame,
    column: str,
    *,
    preserve_nulls: bool = False,
) -> None:
    """Coerce one requested output column to float64 under the active policy.

    The legacy policy globally converts missing cells to ``0.0`` (the
    historical two-arm behavior).  Under the preserve-nulls doctrine a missing
    column materializes as null and existing nulls survive the coercion:
    absence must stay null until the stage that owns those cells fills them
    (microcosm#578 audit item 1).  Preserve-nulls coercion is also
    parse-strict — a non-numeric observed value fails closed instead of
    silently becoming absence.
    """

    if column not in table.columns:
        table[column] = np.nan if preserve_nulls else 0.0
        return
    if preserve_nulls:
        table[column] = pd.to_numeric(table[column], errors="raise").astype("float64")
        return
    table[column] = (
        pd.to_numeric(table[column], errors="coerce").fillna(0.0).astype("float64")
    )


def _ensure_boolean_output_column(table: pd.DataFrame, column: str) -> None:
    """Materialize one null-preserving logical boolean without numeric coercion."""

    if column not in table.columns:
        table[column] = pd.Series(
            pd.array([pd.NA] * len(table), dtype="boolean"),
            index=table.index,
        )
        return

    values = table[column]
    observed = values.dropna()
    invalid = observed.map(lambda value: not isinstance(value, (bool, np.bool_)))
    if invalid.any():
        offending_types = sorted(
            {
                f"{type(value).__module__}.{type(value).__qualname__}"
                for value in observed.loc[invalid]
            }
        )
        raise TypeError(
            f"PUF boolean output {column!r} must contain only physical boolean "
            "values before null-preserving materialization; got "
            f"dtype {values.dtype!s} with offending value types "
            f"{offending_types}."
        )
    table[column] = pd.Series(
        pd.array(values, dtype="boolean"),
        index=table.index,
        name=column,
    )


def _snap_grid_values(observed: Sequence[Any]) -> np.ndarray:
    """Each donor value as :func:`_snap_to_observed_values` places it on its grid."""

    observed_values = pd.to_numeric(pd.Series(observed), errors="coerce").fillna(0.0)
    return np.rint(observed_values.to_numpy(dtype=np.float64)).clip(min=0.0)


def _observed_snap_grid(observed: Sequence[Any]) -> np.ndarray:
    """The sorted donor values :func:`_snap_to_observed_values` snaps onto."""

    return np.unique(_snap_grid_values(observed))


def _snap_to_observed_values(
    values: Sequence[Any],
    observed: Sequence[Any],
) -> np.ndarray:
    """Map predictions to nearest donor values without a pairwise matrix.

    ``observed_array`` is sorted by :func:`numpy.unique`, so each finite
    prediction needs only its insertion point and the donor values immediately
    beside it.  Equal-distance ties select the lower value, matching the first
    index returned by ``argmin`` in the former recipient-by-unique-values
    matrix implementation.  The explicit infinity branches preserve that
    implementation's edge-case behavior as well.
    """

    value_array = pd.to_numeric(pd.Series(values), errors="coerce").fillna(0.0)
    observed_array = _observed_snap_grid(observed)
    if len(observed_array) == 0:
        return value_array.to_numpy(dtype=np.float64)

    numeric_values = value_array.to_numpy(dtype=np.float64)
    snapped = np.empty_like(numeric_values)
    finite_mask = np.isfinite(numeric_values)
    finite_values = numeric_values[finite_mask]
    insertion_points = np.searchsorted(observed_array, finite_values, side="left")
    right_positions = np.minimum(insertion_points, len(observed_array) - 1)
    left_positions = np.maximum(insertion_points - 1, 0)
    left_values = observed_array[left_positions]
    right_values = observed_array[right_positions]
    choose_right = insertion_points == 0
    interior = (insertion_points > 0) & (insertion_points < len(observed_array))
    choose_right[interior] = np.abs(
        right_values[interior] - finite_values[interior]
    ) < np.abs(finite_values[interior] - left_values[interior])
    snapped[finite_mask] = np.where(choose_right, right_values, left_values)

    negative_infinity = np.isneginf(numeric_values)
    snapped[negative_infinity] = observed_array[0]
    positive_infinity = np.isposinf(numeric_values)
    snapped[positive_infinity] = (
        observed_array[-1] if np.isposinf(observed_array[-1]) else observed_array[0]
    )
    return snapped


def _decode_puf_tenure_values(values: pd.Series) -> pd.Series:
    return values.map(
        lambda value: (
            None
            if pd.isna(value)
            else value.decode("utf-8")
            if isinstance(value, (bytes, np.bytes_))
            else str(value)
        )
    )


def _puf_tenure_allocation_mask(
    tables: Mapping[str, pd.DataFrame],
    *,
    person_puf_mask: pd.Series,
    mortgaged_only: bool,
) -> pd.Series | None:
    """Return the PUF person mask eligible by housing tenure, or ``None`` if absent.

    Prefers ``spm_unit.spm_unit_tenure_type`` because CPS ``SPM_TENMORTSTATUS``
    distinguishes mortgaged from outright homeowners, falling back to
    ``household.tenure_type`` when SPM tenure is unavailable. Returns ``None``
    only when neither tenure column is present on the frame.
    """

    person = tables["person"]
    spm_unit = tables.get("spm_unit")
    household = tables.get("household")

    has_spm = (
        spm_unit is not None
        and "spm_unit_tenure_type" in spm_unit.columns
        and "spm_unit_id" in spm_unit.columns
        and "person_spm_unit_id" in person.columns
    )
    has_household = (
        household is not None
        and "tenure_type" in household.columns
        and "household_id" in household.columns
        and "person_household_id" in person.columns
    )
    if not has_spm and not has_household:
        return None

    # ACS intentionally leaves both tenure columns null on group-quarters
    # records (TYPEHUGQ 2 and 3). Verified group-quarters PUF clones are
    # outside the housing-deduction universe (0.0); housing units retain strict
    # fail-closed tenure validation.
    group_quarters_mask = pd.Series(False, index=person.index, dtype=bool)
    if (
        household is not None
        and "TYPEHUGQ" in household.columns
        and "household_id" in household.columns
        and "person_household_id" in person.columns
    ):
        hh_kind = pd.to_numeric(household["TYPEHUGQ"], errors="coerce")
        kind_lookup = pd.Series(
            hh_kind.to_numpy(), index=household["household_id"].to_numpy()
        )
        person_kind = person["person_household_id"].map(kind_lookup)
        group_quarters_mask = person_puf_mask & person_kind.isin({2.0, 3.0})

    housing_puf_mask = person_puf_mask & ~group_quarters_mask
    person_spm_tenure: pd.Series | None = None
    if has_spm:
        assert spm_unit is not None
        spm_tenure = _decode_puf_tenure_values(spm_unit["spm_unit_tenure_type"])
        spm_lookup = pd.Series(
            spm_tenure.to_numpy(), index=spm_unit["spm_unit_id"].to_numpy()
        )
        person_spm_tenure = person["person_spm_unit_id"].map(spm_lookup)
        observed_spm = person_spm_tenure.loc[housing_puf_mask].dropna()
        unknown_spm = sorted(set(observed_spm.astype(str)) - _SPM_VALID_TENURES)
        if unknown_spm:
            raise ValueError(
                "PUF housing-tenure allocation has unsupported "
                f"spm_unit.spm_unit_tenure_type value(s): {unknown_spm}."
            )

    person_hh_tenure: pd.Series | None = None
    if has_household:
        assert household is not None
        hh_tenure = _decode_puf_tenure_values(household["tenure_type"])
        hh_lookup = pd.Series(
            hh_tenure.to_numpy(), index=household["household_id"].to_numpy()
        )
        person_hh_tenure = person["person_household_id"].map(hh_lookup)
        missing_hh = housing_puf_mask & person_hh_tenure.isna()
        if missing_hh.any():
            raise ValueError(
                f"PUF housing-tenure allocation has {int(missing_hh.sum())} missing "
                "household.tenure_type value(s)."
            )
        observed_hh = person_hh_tenure.loc[housing_puf_mask].dropna()
        unknown_hh = sorted(set(observed_hh.astype(str)) - _HOUSEHOLD_VALID_TENURES)
        if unknown_hh:
            raise ValueError(
                "PUF housing-tenure allocation has unsupported "
                f"household.tenure_type value(s): {unknown_hh}."
            )

    # Every non-group-quarters PUF person must carry at least one valid tenure
    # (preferring spm_unit_tenure_type per row, falling back to
    # household.tenure_type when SPM tenure is absent on that row).
    has_row_spm = (
        person_spm_tenure.notna()
        if person_spm_tenure is not None
        else pd.Series(False, index=person.index, dtype=bool)
    )
    has_row_hh = (
        person_hh_tenure.notna()
        if person_hh_tenure is not None
        else pd.Series(False, index=person.index, dtype=bool)
    )
    missing_both = housing_puf_mask & ~has_row_spm & ~has_row_hh
    if missing_both.any():
        source_name = (
            "spm_unit.spm_unit_tenure_type" if has_spm else "household.tenure_type"
        )
        raise ValueError(
            f"PUF housing-tenure allocation has {int(missing_both.sum())} missing "
            f"{source_name} value(s)."
        )

    spm_eligible_values = (
        _SPM_MORTGAGED_TENURES if mortgaged_only else _SPM_HOMEOWNER_TENURES
    )
    hh_eligible_values = (
        _HOUSEHOLD_MORTGAGED_TENURES if mortgaged_only else _HOUSEHOLD_HOMEOWNER_TENURES
    )
    spm_eligible = (
        has_row_spm & person_spm_tenure.isin(spm_eligible_values)
        if person_spm_tenure is not None
        else pd.Series(False, index=person.index, dtype=bool)
    )
    hh_eligible = (
        ~has_row_spm & has_row_hh & person_hh_tenure.isin(hh_eligible_values)
        if person_hh_tenure is not None
        else pd.Series(False, index=person.index, dtype=bool)
    )
    eligible = housing_puf_mask & (spm_eligible | hh_eligible)
    if person_hh_tenure is not None:
        # In CPS ASEC, ~93% of H_TENURE == 3 (no-cash-rent -> household NONE)
        # carry SPM_TENMORTSTATUS == 2 (OWNER_WITHOUT_MORTGAGE) for SPM poverty
        # threshold purposes, while ACS confirms 0.00% property tax and 0.00%
        # mortgage payments for no-cash-rent units.
        eligible = eligible & ~person_hh_tenure.isin({"RENTED", "NONE"})
    return eligible


def _puf_tax_unit_mask_from_person_mask(
    tables: Mapping[str, pd.DataFrame],
    *,
    puf_mask: pd.Series,
    person_mask: pd.Series,
) -> pd.Series:
    person = tables["person"]
    tax_unit = tables["tax_unit"]
    eligible_units = set(person.loc[person_mask, "person_tax_unit_id"].to_numpy())
    return puf_mask & tax_unit["tax_unit_id"].isin(eligible_units)


def _puf_earnings_allocation_mask(
    person: pd.DataFrame,
    *,
    person_puf_mask: pd.Series,
) -> pd.Series:
    """Return the age-15-plus mask for every PUF-allocated earnings output."""

    if "age" not in person:
        raise ValueError("PUF earnings allocation requires person.age.")
    age = pd.to_numeric(person["age"], errors="coerce")
    invalid = person_puf_mask & ~np.isfinite(age.to_numpy(dtype=np.float64))
    if invalid.any():
        raise ValueError(
            "PUF earnings allocation has "
            f"{int(invalid.sum())} missing or nonfinite age value(s)."
        )
    return person_puf_mask & age.ge(ACS_PUMS_EARNINGS_MINIMUM_AGE)


def _nonnegative_allocation_basis_values(
    values: pd.Series,
    *,
    output_column: str,
    basis_column: str,
    allow_legacy_numeric_boolean: bool = False,
) -> np.ndarray:
    """Use business activity for QBI placement and positive earnings elsewhere."""

    amounts = _allocation_basis_values(
        values,
        output_column=output_column,
        basis_column=basis_column,
        allow_legacy_numeric_boolean=allow_legacy_numeric_boolean,
    )
    if (
        basis_column in _SCHEDULE_C_COLUMNS
        and output_column in _SCHEDULE_C_ACTIVITY_OUTPUTS
    ):
        return np.abs(amounts)
    return np.maximum(amounts, 0.0)


def _allocation_basis_values(
    values: pd.Series,
    *,
    output_column: str,
    basis_column: str,
    allow_legacy_numeric_boolean: bool = False,
) -> np.ndarray:
    """Return temporary numeric weights without changing a basis column's dtype.

    PUF person outputs can be distributed using canonical boolean incidence,
    including ``is_full_time_college_student`` for tuition and
    ``business_is_sstb`` for QBI amounts. Nullable booleans cannot accept a
    floating fill value, so map that declared incidence semantics to 0/1 only
    in the transient allocation vector. The stored column remains a physical
    boolean and is still checked as such by the late-output guard.
    """

    observed = values.dropna()
    observed_boolean = observed.map(lambda value: isinstance(value, (bool, np.bool_)))
    physical_boolean = bool(
        pd.api.types.is_bool_dtype(values.dtype)
        or (len(observed) and observed_boolean.all())
    )
    contains_physical_boolean = bool(
        pd.api.types.is_bool_dtype(values.dtype) or observed_boolean.any()
    )
    expects_boolean_incidence = (
        output_column,
        basis_column,
    ) in _PERSON_OUTPUT_BOOLEAN_INCIDENCE_DISTRIBUTION_BASES
    if expects_boolean_incidence and physical_boolean:
        numeric = pd.Series(
            pd.array(values, dtype="boolean").astype("Float64"),
            index=values.index,
        )
    else:
        if expects_boolean_incidence and not allow_legacy_numeric_boolean:
            offending_types = sorted(
                {
                    f"{type(value).__module__}.{type(value).__qualname__}"
                    for value in observed
                }
            )
            raise TypeError(
                f"PUF output {output_column!r} allocation basis "
                f"{basis_column!r} declares boolean_incidence and must "
                "contain only physical booleans; got "
                f"dtype {values.dtype!s} with observed value types "
                f"{offending_types}."
            )
        if not expects_boolean_incidence and contains_physical_boolean:
            raise TypeError(
                f"PUF output {output_column!r} allocation basis "
                f"{basis_column!r} declares monetary_sign_separated and "
                "cannot contain physical booleans."
            )
        invalid = observed.map(
            lambda value: (
                isinstance(value, (bool, np.bool_))
                or not isinstance(
                    value,
                    (int, float, np.integer, np.floating),
                )
            )
        )
        if invalid.any():
            offending_types = sorted(
                {
                    f"{type(value).__module__}.{type(value).__qualname__}"
                    for value in observed.loc[invalid]
                }
            )
            raise TypeError(
                f"PUF output {output_column!r} allocation basis "
                f"{basis_column!r} declares monetary_sign_separated and must "
                f"contain only real numeric values; got dtype {values.dtype!s} with "
                f"offending value types {offending_types}."
            )
        nonfinite = observed.map(lambda value: not np.isfinite(float(value)))
        if nonfinite.any():
            raise ValueError(
                f"PUF output {output_column!r} allocation basis "
                f"{basis_column!r} contains {int(nonfinite.sum())} "
                "nonfinite observed value(s)."
            )
        numeric = pd.Series(
            pd.array(values, dtype="Float64"),
            index=values.index,
        )
        if expects_boolean_incidence:
            outside_boolean_support = ~numeric.dropna().isin([0.0, 1.0])
            if outside_boolean_support.any():
                raise ValueError(
                    f"PUF output {output_column!r} legacy allocation basis "
                    f"{basis_column!r} declares boolean_incidence but contains "
                    f"{int(outside_boolean_support.sum())} numeric value(s) "
                    "outside exact {0, 1} support."
                )
    return numeric.to_numpy(dtype=np.float64, na_value=0.0)


def _write_person_tax_unit_boolean_counts(
    person: pd.DataFrame,
    *,
    mask: np.ndarray,
    column: str,
    totals: pd.Series,
    unit_weights: pd.Series,
    preserve_boolean_dtype: bool = False,
    fallback_basis_columns: tuple[str, ...] = (),
    service_survey: pd.Series | None = None,
) -> DroppedUnitTotals:
    """Place a predicted number of true people among each tax unit's holders.

    PUF QBI flags are person inputs, but the shared support model trains at
    tax-unit grain. Their donor targets are therefore integer counts. Treating
    a count as an amount would put (say) ``2`` on one person and ``0`` on the
    spouse; a later boolean cast would silently turn two true people into one.
    ``mask`` marks the rows that may hold the flag. This placement ranks them
    by the source columns the flag qualifies; on a tie the unit's head comes
    before its spouse. A count larger than the unit's number of holders flags
    them all, and the people left over are returned, weighted by
    ``unit_weights``.

    ``service_survey`` holds the survey's own business amounts in units that
    drew service income alone, signed so that a positive amount is on the draw's
    side. There, both service flags rank people by that amount, then by its
    size, then by the source columns of ``business_is_sstb``.
    """

    rank_service = service_survey is not None and column in {
        "business_is_sstb",
        "sstb_self_employment_income_would_be_qualified",
    }
    # Both flags use the classifier's usual basis to break survey ties.
    basis = (
        _PERSON_OUTPUT_DISTRIBUTION_BASIS["business_is_sstb"]
        if rank_service
        else fallback_basis_columns
    )
    basis_columns = [name for name in basis if name in person.columns]
    rows = person.loc[
        mask, ["person_tax_unit_id", TAX_UNIT_ROLE_COLUMN, *basis_columns]
    ]
    row_ids = rows["person_tax_unit_id"]
    counts = totals.fillna(0.0).round().clip(lower=0.0).astype(np.float64)
    holders = row_ids.value_counts().reindex(counts.index).fillna(0.0)
    unplaced = dropped_unit_totals(
        (counts - holders).clip(lower=0.0), unit_weights=unit_weights
    )
    if row_ids.empty:
        return unplaced
    if rank_service:
        survey = service_survey.reindex(rows.index)
    score = np.zeros(len(row_ids), dtype=np.float64)
    for basis_column in basis_columns:
        values = _nonnegative_allocation_basis_values(
            rows[basis_column],
            output_column=column,
            basis_column=basis_column,
        )
        if rank_service and basis_column not in fallback_basis_columns:
            values[survey.isna().to_numpy()] = 0.0
        score += values

    # A unit has one carrier and at most two filers, so the carrier settles
    # every tie between filers.
    placement = pd.DataFrame(
        {
            "tax_unit_id": row_ids.to_numpy(),
            "score": score,
            "carrier": tax_unit_carrier_mask(row_ids, rows[TAX_UNIT_ROLE_COLUMN]),
        },
        index=row_ids.index,
    )
    keys = ["score", "carrier"]
    if rank_service:
        placement["same_side"] = survey.fillna(0.0).clip(lower=0.0)
        placement["survey"] = survey.fillna(0.0).abs()
        keys = ["same_side", "survey", *keys]
    placement = placement.sort_values(
        ["tax_unit_id", *keys], ascending=[True] + [False] * len(keys), kind="mergesort"
    )
    rank = placement.groupby("tax_unit_id", sort=False).cumcount().to_numpy()
    placement["selected"] = rank < placement["tax_unit_id"].map(counts).fillna(0.0)
    selected_values = placement["selected"].reindex(row_ids.index).to_numpy(dtype=bool)
    if not preserve_boolean_dtype:
        selected_values = selected_values.astype(np.float64)
    person.loc[mask, column] = selected_values
    return unplaced


def _write_person_tax_unit_totals(
    person: pd.DataFrame,
    *,
    mask: np.ndarray,
    column: str,
    totals: pd.Series,
    unit_weights: pd.Series,
    nonnegative: bool,
    all_members: bool = False,
    allow_legacy_numeric_boolean_basis: bool = False,
    fallback_basis_columns: tuple[str, ...] = (),
    fallback_basis_is_signed_superset: bool = False,
) -> DroppedUnitTotals:
    """Split each tax unit's drawn total among its holders (microcosm#2105).

    ``mask`` marks the rows that may hold the output, and every one of them is
    written. The unit's head and spouse hold the total; with ``all_members``,
    everybody in ``mask`` may. Retirement deductions use the earnings basis
    directly. Other splits follow the holders' current values of
    ``column``, those on the total's side of zero first. Where a unit has none,
    it follows the nonnegative weights from ``fallback_basis_columns``. Otherwise the
    head takes the total, or the spouse where ``mask`` leaves the head out (see
    :func:`~microcosm.build.us_runtime.unit_placement.split_unit_totals`).

    With ``fallback_basis_is_signed_superset`` the output is a subset of the
    basis columns' signed sum: it ignores the column's current values, the
    weight is the magnitude of each person's own signed sum, and a unit whose
    holders all have a zero sum gets nothing, because a subset of a zero total
    is zero.

    Returns the totals of units with nobody to hold them, weighted by
    ``unit_weights``.
    """

    basis_columns = [name for name in fallback_basis_columns if name in person.columns]
    if fallback_basis_is_signed_superset and not basis_columns:
        raise ValueError(
            f"PUF output {column!r} is a subset of "
            f"{list(fallback_basis_columns)!r}, none of which is on "
            "the person table to place it by."
        )
    rows = person.loc[
        mask, ["person_tax_unit_id", TAX_UNIT_ROLE_COLUMN, column, *basis_columns]
    ]
    basis = np.zeros(len(rows), dtype=np.float64)
    earnings_only = column in _PERSON_OUTPUT_EARNINGS_ONLY
    if earnings_only:
        business = np.zeros(len(rows), dtype=np.float64)
    for basis_column in basis_columns:
        net_business = earnings_only and basis_column in _SCHEDULE_C_COLUMNS
        basis_values = (
            _allocation_basis_values
            if fallback_basis_is_signed_superset or net_business
            else _nonnegative_allocation_basis_values
        )
        values = basis_values(
            rows[basis_column],
            output_column=column,
            basis_column=basis_column,
            allow_legacy_numeric_boolean=allow_legacy_numeric_boolean_basis,
        )
        if net_business:
            business += values
        else:
            basis += values
    if earnings_only:
        basis += np.maximum(business, 0.0)
    split = split_unit_totals(
        rows["person_tax_unit_id"],
        rows[TAX_UNIT_ROLE_COLUMN],
        totals=totals,
        unit_weights=unit_weights,
        own=basis if earnings_only else rows[column],
        allowed=np.ones(len(rows), dtype=bool),
        basis=basis,
        superset=basis if fallback_basis_is_signed_superset else None,
        nonnegative=nonnegative,
        all_members=all_members,
    )
    person.loc[mask, column] = split.amounts
    return split.dropped


def _rescale_person_amounts_to_unit_totals(
    person: pd.DataFrame,
    *,
    mask: np.ndarray,
    column: str,
    totals: pd.Series,
) -> None:
    """Scale each unit's amounts in ``mask`` to a new unit total.

    Everybody in ``mask`` keeps their share of the unit, and nobody else moves.
    Pruning only shrinks or grows amounts people already hold, so nobody has to
    be chosen to hold one: a unit with no positive amount keeps what it has. A
    missing amount becomes zero.
    """

    row_ids = person.loc[mask, "person_tax_unit_id"]
    current = pd.to_numeric(person.loc[mask, column], errors="coerce").fillna(0.0)
    positive = current.clip(lower=0.0)
    unit_positive = (
        positive.groupby(row_ids, sort=False).transform("sum").to_numpy(np.float64)
    )
    target = row_ids.map(totals).fillna(0.0).to_numpy(dtype=np.float64)
    amounts = current.to_numpy(dtype=np.float64, copy=True)
    has_amount = unit_positive != 0.0
    amounts[has_amount] = (
        target[has_amount]
        * positive.to_numpy(dtype=np.float64)[has_amount]
        / unit_positive[has_amount]
    )
    person.loc[mask, column] = amounts


def _weighted_positive_rate(values: pd.Series, weights: pd.Series) -> float:
    numeric_values = pd.to_numeric(values, errors="coerce").fillna(0.0)
    numeric_weights = (
        pd.to_numeric(weights, errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    total_weight = float(numeric_weights.sum())
    if total_weight <= 0.0:
        return 0.0
    return float((numeric_weights * (numeric_values > 0.0)).sum() / total_weight)


def _support_role_values(
    table: pd.DataFrame, *, entity: str, channel: str | None
) -> pd.Series:
    """Return each row's support role: its ``channel``, or else its clone index.

    A clone index can be stored as text, so it is read as the integer that
    :func:`puf_tax_detail_clone_mask` reads. Comparing the stored values with an
    integer would match no copied row, and the step would skip the copied half.
    """

    if channel is not None:
        return table[channel]
    return support_copy_rank_series(table, entity=entity)


def _sparsify_tax_unit_output_to_donor_positive_rate(
    tables: Mapping[str, pd.DataFrame],
    *,
    column: str,
    donor_positive_rate: float,
    household_weights: np.ndarray,
    tax_unit_clone_index: str | None = None,
    tax_unit_channel: str | None = None,
    puf_role_only: bool = False,
    seed: int | None = None,
) -> None:
    """Prune a sparse tax-unit amount to the donor's weighted positive rate.

    ``puf_role_only`` scopes the pruning to the PUF clone arm: under the
    preserve-nulls doctrine other arms' cells are source- or gap-fill-owned
    (observed values or authorized nulls) and must never be rewritten here.
    """

    if (tax_unit_clone_index is None) == (tax_unit_channel is None):
        raise ValueError("Provide exactly one tax-unit support role column.")
    puf_role: int | str = (
        PUF_TAX_DETAIL_CLONE_INDEX
        if tax_unit_clone_index is not None
        else PUF_TAX_DETAIL_SUPPORT_CHANNEL
    )
    positive_rate = float(np.clip(donor_positive_rate, 0.0, 1.0))
    person = tables["person"]
    household = tables["household"]
    tax_unit = tables["tax_unit"]
    if len(household_weights) != len(household):
        raise ValueError(
            "household_weights must align with household rows, got "
            f"{len(household_weights)} weights for {len(household)} households."
        )
    household_weight = pd.Series(
        np.asarray(household_weights, dtype=np.float64),
        index=household["household_id"],
    )
    tax_unit_household_id = (
        person.groupby("person_tax_unit_id", sort=False)["person_household_id"]
        .first()
        .astype("int64")
    )
    tax_unit_weight = tax_unit_household_id.map(household_weight).fillna(0.0)

    tax_unit_role = _support_role_values(
        tax_unit, entity="tax_unit", channel=tax_unit_channel
    )
    role_values = tax_unit_role.dropna().unique()
    if puf_role_only:
        role_values = np.asarray(
            [role_value for role_value in role_values if role_value == puf_role]
        )
    for clone_index in role_values:
        clone_mask = tax_unit_role == clone_index
        channel_rows = tax_unit.loc[clone_mask]
        amounts = pd.Series(
            pd.to_numeric(channel_rows[column], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64),
            index=channel_rows["tax_unit_id"].to_numpy(),
        )
        weights = tax_unit_weight.reindex(amounts.index).fillna(0.0)
        positive = amounts > 0.0
        positive_weight = float(weights[positive].sum())
        desired_positive_weight = positive_rate * float(weights.sum())
        if positive_weight <= desired_positive_weight or positive_weight <= 0.0:
            continue

        ranked = pd.DataFrame(
            {"amount": amounts[positive], "weight": weights[positive]}
        )
        if column == AOTC_TOTAL:
            # Scaling a full credit even slightly can add a student. Keep
            # whole draws in keyed order, including the empty prefix.
            if seed is None:
                raise ValueError("Credit thinning needs the build seed.")
            order = keyed_tie_order(
                np.zeros(len(ranked)),
                ranked.index.to_numpy(),
                seed=seed,
                salt="education_credit_carriers",
            )
            ordered = ranked.iloc[order]
            cumulative = np.r_[0.0, ordered["weight"].to_numpy().cumsum()]
            stop = int(np.argmin(abs(cumulative - desired_positive_weight)))
            kept = amounts.index.isin(ordered.index[:stop])
            tax_unit.loc[clone_mask, column] = amounts.where(kept, 0.0).to_numpy()
            continue
        if column == LLC_TOTAL:
            # Equal education draws must survive pruning by ID regardless of row order.
            ranked = ranked.sort_index().sort_values(
                "amount", ascending=False, kind="stable"
            )
        else:
            ranked = ranked.sort_values("amount", ascending=False)
        cumulative = ranked["weight"].cumsum()
        keep = cumulative <= desired_positive_weight
        if not keep.any() and len(keep) > 0:
            keep.iloc[0] = True
        kept_ids = set(ranked.index[keep])

        sparse_amounts = amounts.copy()
        sparse_amounts.loc[positive & ~amounts.index.isin(kept_ids)] = 0.0
        original_total = float((amounts * weights).sum())
        sparse_total = float((sparse_amounts * weights).sum())
        if original_total != 0.0 and sparse_total != 0.0:
            sparse_amounts *= original_total / sparse_total
        tax_unit.loc[clone_mask, column] = sparse_amounts.to_numpy()


def _sparsify_tax_unit_person_output_to_donor_positive_rate(
    tables: Mapping[str, pd.DataFrame],
    *,
    column: str,
    donor_positive_rate: float,
    household_weights: np.ndarray,
    return_holders: np.ndarray,
    person_clone_index: str | None = None,
    tax_unit_clone_index: str | None = None,
    person_channel: str | None = None,
    tax_unit_channel: str | None = None,
    puf_role_only: bool = False,
) -> None:
    """Prune a sparse person amount to the donor's weighted positive rate.

    The donor's rate is a rate of returns, so on the PUF clone arm a unit's
    amount is what the people in ``return_holders`` hold: its head and spouse,
    or everybody for tuition. One factor moves them all, and a dependent's own
    amount neither counts nor changes (microcosm#2105). The survey half, which
    only the legacy zero-fill policy prunes, counts and scales everybody.
    """

    if (person_clone_index is None) == (person_channel is None) or (
        (tax_unit_clone_index is None) == (tax_unit_channel is None)
    ):
        raise ValueError("Provide exactly one person and tax-unit support role column.")
    puf_role: int | str = (
        PUF_TAX_DETAIL_CLONE_INDEX
        if tax_unit_clone_index is not None
        else PUF_TAX_DETAIL_SUPPORT_CHANNEL
    )
    positive_rate = float(np.clip(donor_positive_rate, 0.0, 1.0))
    person = tables["person"]
    household = tables["household"]
    tax_unit = tables["tax_unit"]
    if len(household_weights) != len(household):
        raise ValueError(
            "household_weights must align with household rows, got "
            f"{len(household_weights)} weights for {len(household)} households."
        )
    household_weight = pd.Series(
        np.asarray(household_weights, dtype=np.float64),
        index=household["household_id"],
    )
    tax_unit_household_id = (
        person.groupby("person_tax_unit_id", sort=False)["person_household_id"]
        .first()
        .astype("int64")
    )
    tax_unit_weight = tax_unit_household_id.map(household_weight).fillna(0.0)
    person_amount = pd.to_numeric(person[column], errors="coerce").fillna(0.0)

    person_role = _support_role_values(person, entity="person", channel=person_channel)
    tax_unit_role = _support_role_values(
        tax_unit, entity="tax_unit", channel=tax_unit_channel
    )
    clone_indices = tax_unit_role.dropna().unique()
    if puf_role_only or column in _PUF_TAX_DETAIL_PRESERVE_BASE_ASEC_OUTPUTS:
        clone_indices = np.asarray(
            [clone_index for clone_index in clone_indices if clone_index == puf_role]
        )
    for clone_index in clone_indices:
        counted = (person_role == clone_index).to_numpy(dtype=bool)
        if clone_index == puf_role:
            counted = counted & return_holders
        tax_unit_amount = (
            person_amount.loc[counted]
            .groupby(person.loc[counted, "person_tax_unit_id"], sort=False)
            .sum()
        )
        channel_tax_unit_ids = tax_unit.loc[tax_unit_role == clone_index, "tax_unit_id"]
        amounts = tax_unit_amount.reindex(channel_tax_unit_ids).fillna(0.0)
        weights = tax_unit_weight.reindex(channel_tax_unit_ids).fillna(0.0)
        positive = amounts > 0.0
        positive_weight = float(weights[positive].sum())
        desired_positive_weight = positive_rate * float(weights.sum())
        if positive_weight <= desired_positive_weight or positive_weight <= 0.0:
            continue

        ranked = (
            pd.DataFrame({"amount": amounts[positive], "weight": weights[positive]})
            .sort_values("amount", ascending=False)
            .copy()
        )
        cumulative = ranked["weight"].cumsum()
        keep = cumulative <= desired_positive_weight
        if not keep.any() and len(keep) > 0:
            keep.iloc[0] = True
        kept_ids = set(ranked.index[keep])

        sparse_totals = amounts.copy()
        sparse_totals.loc[positive & ~amounts.index.isin(kept_ids)] = 0.0
        original_total = float((amounts * weights).sum())
        sparse_total = float((sparse_totals * weights).sum())
        if original_total != 0.0 and sparse_total != 0.0:
            sparse_totals *= original_total / sparse_total

        _rescale_person_amounts_to_unit_totals(
            person,
            mask=counted,
            column=column,
            totals=sparse_totals,
        )


@dataclass(frozen=True)
class _DonorLevelPinLeg:
    """One sign leg of a pinned output: the factor and its receipt."""

    factor: float
    receipt: dict[str, object]


def _donor_level_pin_legs(
    arm_values: np.ndarray,
    arm_weights: np.ndarray,
    donor_values: np.ndarray,
    donor_weights: np.ndarray,
    *,
    disclosure_records: np.ndarray | None = None,
) -> dict[str, _DonorLevelPinLeg]:
    """Return the factor that sets each sign leg's level per carrier to the donor's.

    A leg is the set of units whose total has that sign, and its level is the
    weighted amount per weighted carrier. A leg on both sides takes the donor's
    level over the arm's. A leg the donor lacks takes 0, so the arm keeps the
    donor's sign. Scaling cannot make a leg the arm lacks, so that leg keeps
    factor 1 and its receipt says so.

    The receipt gives a leg's factor, its level ratio before the pin and the
    arm's carrier rate only when the donor and the arm each have at least the
    donor-aging receipt floor of carriers in it. Synthetic donors enter the
    level but do not count toward that floor. It gives no donor level or
    donor carrier rate. The donor-aging receipt gives those under its own
    rule: synthetic records do not count toward its floor, and where one sign
    is below the floor it withholds both signs' levels. A donor level per sign
    here, beside that receipt's net level, would give the other sign back by
    difference.
    """

    sides = {
        "arm": (
            np.asarray(arm_values, dtype=np.float64),
            np.asarray(arm_weights, dtype=np.float64),
        ),
        "donor": (
            np.asarray(donor_values, dtype=np.float64),
            np.asarray(donor_weights, dtype=np.float64),
        ),
    }
    for side, (values, weights) in sides.items():
        if values.ndim != 1 or values.shape != weights.shape:
            raise ValueError(
                f"The donor-level pin needs one {side} weight per {side} value."
            )
        if not (
            np.isfinite(values).all()
            and np.isfinite(weights).all()
            and (weights >= 0.0).all()
        ):
            raise ValueError(
                f"The donor-level pin needs finite {side} values and finite, "
                f"nonnegative {side} weights."
            )
    arm_values_array, arm_weights_array = sides["arm"]
    donor_values_array, donor_weights_array = sides["donor"]
    arm_weight_total = float(arm_weights_array.sum())
    legs: dict[str, _DonorLevelPinLeg] = {}
    for leg, sign in (("positive", 1.0), ("negative", -1.0)):
        arm_in_leg = (np.sign(arm_values_array) == sign) & (arm_weights_array > 0.0)
        donor_in_leg = (np.sign(donor_values_array) == sign) & (
            donor_weights_array > 0.0
        )
        arm_carrier_weight = float(arm_weights_array[arm_in_leg].sum())
        donor_carrier_weight = float(donor_weights_array[donor_in_leg].sum())
        counted = (
            donor_in_leg
            if disclosure_records is None
            else donor_in_leg & disclosure_records
        )
        minimum = _PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RECEIPT_MIN_CARRIERS
        withheld = int(counted.sum()) < minimum
        receipt: dict[str, object] = {
            "status": "absent",
            "factor": 1.0,
            "arm_over_donor_level_before": None,
            "arm_carrier_rate": None,
            "withheld": withheld,
        }
        factor = 1.0
        if arm_carrier_weight > 0.0 and donor_carrier_weight > 0.0:
            arm_level = (
                float(
                    (arm_values_array[arm_in_leg] * arm_weights_array[arm_in_leg]).sum()
                )
                / arm_carrier_weight
            )
            donor_level = (
                float(
                    (
                        donor_values_array[donor_in_leg]
                        * donor_weights_array[donor_in_leg]
                    ).sum()
                )
                / donor_carrier_weight
            )
            factor = donor_level / arm_level
            if not np.isfinite(factor) or factor <= 0.0:
                raise ValueError(
                    f"The donor-level pin found no finite positive factor for the "
                    f"{leg} leg."
                )
            receipt["status"] = "pinned"
            if not withheld and int(arm_in_leg.sum()) >= minimum:
                receipt.update(
                    {
                        "factor": factor,
                        "arm_over_donor_level_before": arm_level / donor_level,
                        "arm_carrier_rate": arm_carrier_weight / arm_weight_total,
                    }
                )
            else:
                receipt.update({"factor": None, "withheld": True})
        elif arm_carrier_weight > 0.0:
            factor = 0.0
            receipt.update({"status": "zeroed_donor_lacks_leg", "factor": 0.0})
        elif donor_carrier_weight > 0.0:
            receipt["status"] = "left_arm_lacks_leg"
        legs[leg] = _DonorLevelPinLeg(factor=factor, receipt=receipt)
    return legs


def _credit_draw_ratios(
    donor: pd.DataFrame, copies: pd.DataFrame
) -> dict[str, float] | None:
    """Return the copies' drawn credit over the donors', to two decimals.

    Ratios only: the donors' own totals are not public. There are none when
    either side has too few positive-weight carriers.
    """
    sides = []
    for frame in (donor, copies):
        credit = frame[AOTC_TOTAL].to_numpy(dtype=float)
        weight = frame["weight"].to_numpy(dtype=float)
        positive = (credit > 0) & (weight > 0)
        if positive.sum() < _PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RECEIPT_MIN_CARRIERS:
            return None
        w = weight[positive]
        students = credit_student_counts(credit[positive])
        sides.append((w.sum(), w @ students, w @ credit[positive]))
    names = ("returns", "students", "credit")
    return {
        name: round(float(copy / own), 2)
        for name, own, copy in zip(names, *sides, strict=True)
    }


def _donor_level_pin_units(
    person_outputs: Sequence[str],
    tax_unit_outputs: Sequence[str],
    selected: Sequence[str] | None = None,
) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """Return the pinned units as (name, entity, members), in chain order.

    The tentative credit is never scaled. Other amounts are separate units
    except the members of a joint output
    in :data:`_PUF_TAX_DETAIL_DONOR_LEVEL_PIN_JOINT_OUTPUTS`, which form one
    unit of the members this invocation imputes. ``selected`` narrows the pin
    for tests to the units that hold one of the named amount outputs.
    """

    amount_outputs = set(
        _recipient_share_bound_amount_outputs((*person_outputs, *tax_unit_outputs))
    ) - {AOTC_TOTAL}
    if selected is not None:
        selected = tuple(selected)
        not_amounts = [output for output in selected if output not in amount_outputs]
        if not_amounts or len(set(selected)) != len(selected):
            raise ValueError(
                "PUF donor-level pin outputs must be distinct amount outputs of "
                f"this invocation; got {not_amounts or 'duplicates'}."
            )
    joint_of = {
        member: (name, members)
        for name, members in _PUF_TAX_DETAIL_DONOR_LEVEL_PIN_JOINT_OUTPUTS
        for member in members
    }
    person_amounts = [output for output in person_outputs if output in amount_outputs]
    units: list[tuple[str, str, tuple[str, ...]]] = []
    placed: set[str] = set()
    for output in person_amounts:
        if output not in joint_of:
            units.append((output, "person", (output,)))
            continue
        name, members = joint_of[output]
        if name in placed:
            continue
        placed.add(name)
        units.append(
            (
                name,
                "person",
                tuple(member for member in members if member in person_amounts),
            )
        )
    for output in tax_unit_outputs:
        if output not in amount_outputs:
            continue
        if output in joint_of:
            raise ValueError(
                f"PUF output {output!r} is pinned with {joint_of[output][0]!r} "
                "as a person output, not as a tax-unit output."
            )
        units.append((output, "tax_unit", (output,)))
    if selected is None:
        return tuple(units)
    chosen = set(selected)
    return tuple(unit for unit in units if chosen.intersection(unit[2]))


def _rental_carriers(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    return {
        "positive": float(weights[values > 0].sum()),
        "negative": float(weights[values < 0].sum()),
    }


def _thin_puf_rental_carriers(
    values: np.ndarray,
    weights: np.ndarray,
    source_ids: np.ndarray,
    donor_values: np.ndarray,
    donor_weights: np.ndarray,
    *,
    output: str,
    diagnostics: dict[str, object],
    salt: str | None = None,
    keep_first: np.ndarray | None = None,
) -> np.ndarray:
    """Mark excess returns in the output's keyed order, whatever they drew.

    ``salt`` keys the order of an output outside the two rents. Returns marked
    in ``keep_first`` come before the others in it.
    """

    before = _rental_carriers(values, weights)
    donor = _rental_carriers(donor_values, donor_weights)
    donor_total = float(donor_weights.sum())
    if donor_total <= 0:
        raise ValueError(f"{output} needs positive total donor weight.")
    rates = {leg: weight / donor_total for leg, weight in donor.items()}
    removed = np.zeros(len(values), dtype=bool)
    for leg, sign in (("positive", 1), ("negative", -1)):
        target = donor[leg] * float(weights.sum()) / donor_total
        if before[leg] <= target:
            continue
        carriers = np.flatnonzero(sign * values > 0)
        order = keyed_tie_order(
            np.zeros(len(carriers))
            if keep_first is None
            else np.where(keep_first[carriers], 0.0, 1.0),
            source_ids[carriers],
            seed=_RENTAL_SEED,
            salt=_THINNED_PUF_RENT_SALTS[output] if salt is None else salt,
        )
        ordered = carriers[order]
        # Include the return that crosses the target. A missing donor leg
        # goes to zero in the subsequent pin.
        stop = np.searchsorted(np.cumsum(weights[ordered]), target, side="left")
        removed[ordered[stop + 1 :]] = True
    diagnostics.update(
        donor_rates=rates,
        puf_carriers_before=before,
        puf_carriers_after=_rental_carriers(values[~removed], weights[~removed]),
    )
    return removed


def _pin_puf_arm_levels_to_donor(
    tables: Mapping[str, pd.DataFrame],
    *,
    donor: pd.DataFrame,
    units: Sequence[tuple[str, str, tuple[str, ...]]],
    household_weights: np.ndarray,
    return_holders: Mapping[str, np.ndarray],
    diagnostics: list[dict[str, object]] | None,
    survey_rental_map: dict[str, object] | None = None,
) -> set[str]:
    """Set the PUF arm's level per carrier, by sign leg, to the donor's.

    Each unit's value is its tax-unit total, weighted by the household design
    weight. A person output's total is over the rows ``return_holders`` marks
    for it: the unit's head and spouse, or everybody for tuition. Every value
    of a leg is multiplied by that leg's factor from
    :func:`_donor_level_pin_legs`, and every member of a joint unit by the same
    factor, so each value keeps its share of its leg and each holder keeps
    their share of the unit. The national base first thins excess rental and
    farm rent carriers by sign. The pin itself removes only legs the donor lacks.
    The ASEC arm keeps its survey values here. The national base then maps
    filers' reported rent to line 26. Dependents keep their own survey rent
    on both arms (microcosm#2105). When
    a sink is given, one diagnostics record per unit gives each leg's factor
    and its level ratio before the pin; build callers always give one, because
    the recipient-share bound needs it. Return the units whose receipts
    disclose both signs.
    """

    disclosed: set[str] = set()
    if not units:
        return disclosed
    person = tables["person"]
    household = tables["household"]
    tax_unit = tables["tax_unit"]
    if len(household_weights) != len(household):
        raise ValueError(
            "household_weights must align with household rows, got "
            f"{len(household_weights)} weights for {len(household)} households."
        )
    arm_tax_unit = puf_tax_detail_clone_mask(tax_unit, entity="tax_unit")
    arm_tax_unit_ids = pd.Index(tax_unit.loc[arm_tax_unit, "tax_unit_id"].to_numpy())
    arm_person = puf_tax_detail_clone_mask(person, entity="person")
    person_position = arm_tax_unit_ids.get_indexer(
        person.loc[arm_person, "person_tax_unit_id"].to_numpy()
    )
    household_position = pd.Index(household["household_id"].to_numpy()).get_indexer(
        person.loc[arm_person, "person_household_id"].to_numpy()
    )
    if (person_position < 0).any() or (household_position < 0).any():
        raise ValueError(
            "The donor-level pin needs every PUF-arm person in a PUF-arm tax "
            "unit and a household."
        )
    tax_unit_weight = np.zeros(len(arm_tax_unit_ids), dtype=np.float64)
    tax_unit_weight[person_position] = np.asarray(household_weights, dtype=np.float64)[
        household_position
    ]
    donor_weights = (
        pd.to_numeric(donor["weight"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    disclosure_records = None
    if "tax_unit_id" in donor:
        disclosure_records = _regular_donor_records(donor)
    elif _DONOR_DISCLOSURE_COLUMN in donor:
        disclosure_records = donor[_DONOR_DISCLOSURE_COLUMN].to_numpy(dtype=bool)
    for name, entity, members in units:
        donor_values = (
            donor.loc[:, list(members)]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .sum(axis=1)
            .to_numpy(dtype=np.float64)
        )
        if entity == "person":
            table, rows = person, arm_person
        else:
            table, rows = tax_unit, arm_tax_unit
        member_values = table.loc[rows, list(members)].apply(
            pd.to_numeric, errors="coerce"
        )
        held = (
            np.column_stack([return_holders[member][rows] for member in members])
            if entity == "person"
            else np.ones(member_values.shape, dtype=bool)
        )
        row_totals = (
            member_values.fillna(0.0)
            .where(held, 0.0)
            .sum(axis=1)
            .to_numpy(dtype=np.float64)
        )
        if entity == "person":
            arm_values = np.bincount(
                person_position,
                weights=row_totals,
                minlength=len(arm_tax_unit_ids),
            )
        else:
            arm_values = row_totals
        unit_factor = np.ones(len(arm_values), dtype=np.float64)
        if name in _THINNED_PUF_RENT_SALTS and survey_rental_map is not None:
            removed = _thin_puf_rental_carriers(
                arm_values,
                tax_unit_weight,
                tax_unit.loc[
                    arm_tax_unit, support_source_id_column("tax_unit")
                ].to_numpy(),
                donor_values,
                donor_weights,
                output=name,
                diagnostics=(
                    survey_rental_map
                    if name == "rental_income"
                    else survey_rental_map.setdefault(name, {})
                ),
            )
            unit_factor[removed] = 0.0
            arm_values[removed] = 0.0
        legs = _donor_level_pin_legs(
            arm_values,
            tax_unit_weight,
            donor_values,
            donor_weights,
            disclosure_records=(
                np.zeros(len(donor), dtype=bool)
                if set(PUF_PLACED_DRAWS).intersection(members)
                else disclosure_records
            ),
        )
        unit_factor[arm_values > 0.0] = legs["positive"].factor
        unit_factor[arm_values < 0.0] = legs["negative"].factor
        if (unit_factor != 1.0).any():
            row_factor = (
                unit_factor[person_position] if entity == "person" else unit_factor
            )
            for position, member in enumerate(members):
                values = member_values[member].to_numpy(dtype=np.float64)
                table.loc[rows, member] = np.where(
                    held[:, position], values * row_factor, values
                )
        if diagnostics is None:
            continue
        # An older bank without source IDs cannot establish the donor count.
        if disclosure_records is not None and all(
            pin.receipt["status"] == "pinned" and not pin.receipt["withheld"]
            for pin in legs.values()
        ):
            disclosed.add(name)
        diagnostics.append(
            {
                "output": name,
                "outputs": list(members),
                "rule": PUF_TAX_DETAIL_DONOR_LEVEL_PIN_RULE,
                "entity": entity,
                "legs": {leg: pin.receipt for leg, pin in legs.items()},
            }
        )
    return disclosed


def _rental_groups(
    cells: np.ndarray, reported: np.ndarray, taxable: np.ndarray
) -> list[range]:
    """Pool adjacent deciles until each side has enough returns."""

    counts = np.column_stack(
        [
            np.bincount(cells[values != 0], minlength=10)
            for values in (reported, taxable)
        ]
    )
    groups = []
    start = 0
    for end in range(1, 11):
        if np.all(counts[start:end].sum(axis=0) >= _RENTAL_GROUP_MIN_CARRIERS):
            groups.append(range(start, end))
            start = end
    if not groups:
        return [range(10)]
    groups[-1] = range(groups[-1].start, 10)
    return groups


def _rental_slice_means(
    weights: np.ndarray, values: np.ndarray, donor_weights: np.ndarray
) -> np.ndarray:
    """Average the ordered taxable amounts over successive survey slices."""

    # Interpolate cumulative dollars at each survey boundary on a common
    # weight scale. Differencing takes just the fraction of each edge return
    # that belongs to the slice.
    edges = np.r_[0.0, np.cumsum(weights)]
    donor_edges = np.r_[0.0, np.cumsum(donor_weights)]
    edges = edges / edges[-1] * donor_edges[-1]

    mass = np.r_[0.0, np.cumsum(values * donor_weights)]
    net, width = np.diff(np.interp(edges, donor_edges, mass)), np.diff(edges)
    first = np.searchsorted(donor_edges[1:], edges[:-1], side="right")
    low = values[np.minimum(first, len(values) - 1)]
    high = values[np.searchsorted(donor_edges[1:], edges[1:], side="left")]
    # A survey unit with no weight has no width. It takes the return at its
    # place in the order.
    means = np.where(width > 0, net / np.where(width > 0, width, 1.0), low)
    # Restore exact bounds in single-value slices despite roundoff in the
    # cumulative sums. Only one slice can straddle zero. If its two signs
    # cancel, keep a carrier at the adjacent loss (gain if this is the last
    # slice and there are already losses).
    means = np.clip(means, low, high)
    for crossing in np.flatnonzero((low < 0) & (high > 0) & (width > 0)):
        inside = _rental_slice_overlaps(weights, donor_weights, int(crossing))
        if not inside:
            continue
        amounts = [Fraction(float(values[donor])) * held for donor, held in inside]
        net = sum(amounts)
        cancels = abs(net) <= Fraction(1, 10**9) * sum(map(abs, amounts))
        share = sum(held for _, held in inside)
        means[crossing] = 0.0 if cancels else float(net / share)
        low[crossing], high[crossing] = values[inside[0][0]], values[inside[-1][0]]
    weighted = np.flatnonzero(width > 0)
    if means[weighted[-1]] == 0 and len(weighted) > 1:
        means[weighted[-1]] = high[weighted[-1]]
    return np.where(means == 0, low, means)


def _rental_slice_overlaps(
    weights: np.ndarray, donor_weights: np.ndarray, place: int
) -> list[tuple[int, Fraction]]:
    """The returns in one survey slice, each with its weight there, in order.

    The boundaries are exact sums of the weights as stored, on the donors'
    scale. Each stored weight is itself rounded, up to twice. That moves a
    boundary between two parts of the total by a share of their product over
    their sum, so least near either end. A return that reaches into the slice
    by no more than rounding could explain isn't in it. A return that lies
    wholly inside always is.
    """

    survey = [Fraction(float(weight)) for weight in weights]
    donors = [Fraction(float(weight)) for weight in donor_weights]
    total = sum(donors)
    scale = total / sum(survey)
    start = sum(survey[:place]) * scale
    stop = start + survey[place] * scale
    # Two roundings in every weight, survey and donor, at their worst.
    unit = Fraction(float(np.finfo(np.float64).eps)) / 2
    rounding = ((1 + unit) / (1 - unit)) ** 4 - 1
    inside = []
    upper = Fraction(0)
    for donor, weight in enumerate(donors):
        lower, upper = upper, upper + weight
        held = min(upper, stop) - max(lower, start)
        if held <= 0:
            continue
        edge = start if lower < start else stop
        if held == weight or held > rounding * edge * (total - edge) / total:
            inside.append((donor, held))
    return inside


def with_us_survey_rental_on_line_26(
    frame: Frame, *, diagnostics: dict[str, object]
) -> Frame:
    """Map survey filers' reported rent to the pinned Schedule E distribution.

    Survey reports select and order carriers within income groups. The PUF
    copies supply the distribution, including losses, and the national level
    per carrier of each sign. Dependents keep their own reports on both arms.
    """

    person = frame.table("person")
    for column in ("RNT_VAL", "rental_income"):
        if column not in person:
            raise ValueError(f"Survey rental mapping requires person.{column}.")
    units = frame.table("tax_unit")
    source = support_source_id_column("tax_unit")
    clone = support_copy_rank_series(units, entity="tax_unit").to_numpy()
    survey = np.flatnonzero(clone == 0)
    copies = np.flatnonzero(clone == PUF_TAX_DETAIL_CLONE_INDEX)
    ids = units[source].to_numpy()
    survey = survey[np.argsort(ids[survey])]
    source_ids = ids[survey]
    if not pd.Index(source_ids).is_unique or not pd.Index(ids[copies]).is_unique:
        raise ValueError(f"Expected one tax unit per {source} on each half.")
    pair = pd.Index(source_ids).get_indexer(ids[copies])
    if (pair < 0).any():
        raise ValueError(f"PUF rental_income copy has no survey match on {source}.")

    filers = tax_unit_filer_mask(person[TAX_UNIT_ROLE_COLUMN])
    survey_filers = (
        filers
        & person["person_tax_unit_id"]
        .isin(units["tax_unit_id"].to_numpy()[survey])
        .to_numpy()
    )
    x = _person_tax_unit_sum(frame, "RNT_VAL", people=survey_filers)[survey]
    y = np.zeros(len(survey))
    y[pair] = _person_tax_unit_sum(frame, "rental_income", people=filers)[copies]
    weights = _tax_unit_household_weights(frame, units["tax_unit_id"])
    wx = weights[survey]
    wy = np.zeros(len(survey))
    wy[pair] = weights[copies]
    # A return with no weight stands for nobody, so it supplies no amount.
    y[wy <= 0] = 0.0
    for column, amounts, weight in (("RNT_VAL", x, wx), ("rental_income", y, wy)):
        if not np.any((amounts != 0) & (weight > 0)):
            raise ValueError(f"No head or spouse carriers of {column}.")

    income = sum(
        _person_tax_unit_sum(frame, column, people=survey_filers)[survey]
        for column in PUF_TAX_DETAIL_INCOME_RANK_COMPONENTS
    )
    # Rank the units that stand for somebody by themselves. A unit with no weight
    # takes the rank of the next one down, so it can't move anybody's rank, not
    # even by rounding.
    weighted = wx > 0
    ranks = np.empty(len(survey))
    ranks[weighted] = _weighted_top_rank_share(income[weighted], wx[weighted])
    descending = np.flatnonzero(weighted)
    descending = descending[np.argsort(-income[descending], kind="stable")]
    below = np.searchsorted(-income[descending], -income[~weighted])
    ranks[~weighted] = ranks[descending[np.minimum(below, len(descending) - 1)]]
    cells = np.minimum(9, np.floor(10 * ranks)).astype(int)
    draws = keyed_tie_uniforms(source_ids, seed=_RENTAL_SEED, salt=_RENTAL_MAP_SALT)

    def ordered(values: np.ndarray, inside: np.ndarray) -> np.ndarray:
        rows = np.flatnonzero(inside & (values != 0))
        return rows[np.lexsort((source_ids[rows], draws[rows], values[rows]))]

    mapped = np.zeros(len(survey))
    groups = []
    for group in _rental_groups(cells, np.where(wx > 0, x, 0.0), y):
        inside = (cells >= group.start) & (cells < group.stop)
        recipients = ordered(x, inside)
        donors = ordered(y, inside)
        mapped[recipients] = _rental_slice_means(wx[recipients], y[donors], wy[donors])
        groups.append(
            {
                "cells": list(group),
                "survey_carriers": _rental_carriers(mapped[inside], wx[inside]),
                "puf_carriers": _rental_carriers(y[inside], wy[inside]),
            }
        )

    legs = _donor_level_pin_legs(mapped, wx, y, wy)
    mapped[mapped > 0] *= legs["positive"].factor
    mapped[mapped < 0] *= legs["negative"].factor
    diagnostics.update(
        us_survey_rental_map_identity(),
        groups=groups,
        survey_carriers_before=_rental_carriers(x, wx),
        survey_carriers_after=_rental_carriers(mapped, wx),
        puf_carriers_pinned=_rental_carriers(y, wy),
        legs={leg: pin.receipt for leg, pin in legs.items()},
    )
    positions = pd.Index(units["tax_unit_id"].to_numpy()[survey]).get_indexer(
        person.loc[survey_filers, "person_tax_unit_id"]
    )
    basis = person.loc[survey_filers, "RNT_VAL"].fillna(0).to_numpy(dtype=float)
    basis = np.abs(basis)
    total = np.bincount(positions, weights=basis, minlength=len(survey))
    rental = person["rental_income"].to_numpy(dtype=float, copy=True)
    rental[survey_filers] = (
        mapped[positions]
        * basis
        / np.where(total[positions] > 0, total[positions], 1.0)
    )
    return frame.with_columns("person", rental_income=rental)


def _carry_survey_property_tax_to_owners(
    tables: Mapping[str, pd.DataFrame],
    *,
    source_person: pd.DataFrame,
    person_puf_mask: np.ndarray,
    household_weights: np.ndarray,
    diagnostics: list[dict[str, object]] | None,
) -> None:
    """Give copied owner households with no property tax their survey amount.

    A household on the copied half is filled when ``household.tenure_type``
    says it owns its home, nobody in it holds property tax after the donor-level
    pin, and somebody held a positive amount before finalization. A filer gets
    the same amount back. A dependent's goes to the head of the return that
    claims them, because only a filer can hold property tax on a tax-file copy
    (microcosm#2105). So a return holds what its people held in the survey. Only
    a return of dependents alone would lose it, and the release refuses a return
    without exactly one head. The test is on the whole household, so a home
    never holds the survey amount on top of one that any of its returns drew.
    What else a return drew does not matter. An owner can be matched to a
    renter's return, which has gifts and no property tax.

    A renter's copy stays at zero, and so does an owner whose survey amount is
    zero. No survey row changes, and no household that holds an amount does. A
    frame without ``tenure_type`` or without the column changes nothing.

    The record gives the filled households and the owners still at zero. Both
    can be counted in the published file, and the amounts are the survey's. It
    withholds a group with fewer households than the donor-aging receipt floor.
    """

    person, household = tables["person"], tables["household"]
    if _OWNER_PROPERTY_TAX not in source_person or "tenure_type" not in household:
        return
    home = pd.Index(household["household_id"].to_numpy()).get_indexer(
        person["person_household_id"].to_numpy()
    )
    copied = np.asarray(person_puf_mask, dtype=bool)
    if (home[copied] < 0).any():
        raise ValueError("The property tax carry needs every copied person's home.")
    amounts = pd.to_numeric(
        person.loc[copied, _OWNER_PROPERTY_TAX], errors="coerce"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(amounts).all():
        raise ValueError(
            "The property tax carry needs a finite amount on every copied person."
        )
    held = (
        pd.to_numeric(source_person[_OWNER_PROPERTY_TAX], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    units = person.loc[copied, "person_tax_unit_id"].to_numpy()
    roles = person.loc[copied, TAX_UNIT_ROLE_COLUMN].to_numpy()
    own = np.clip(held[copied], 0.0, None)
    filer = tax_unit_filer_mask(roles)
    dependents = pd.Series(np.where(filer, 0.0, own)).groupby(units).transform("sum")
    held = np.zeros(len(person), dtype=np.float64)
    held[copied] = np.where(filer, own, 0.0) + np.where(
        tax_unit_carrier_mask(units, roles), dependents, 0.0
    )
    owned = (
        _decode_puf_tenure_values(household["tenure_type"])
        .isin(_HOUSEHOLD_HOMEOWNER_TENURES)
        .to_numpy()
    )
    copied_home = np.zeros(len(household), dtype=bool)
    copied_home[home[copied]] = True
    paying = np.zeros(len(household), dtype=bool)
    paying[home[copied][amounts != 0.0]] = True
    unpaid = owned & copied_home & ~paying
    fill = (held > 0.0) & unpaid[home]
    person.loc[fill, _OWNER_PROPERTY_TAX] = held[fill]
    if diagnostics is None:
        return
    filled = np.zeros(len(household), dtype=bool)
    filled[home[fill]] = True
    weights = np.asarray(household_weights, dtype=np.float64)

    def group(homes: np.ndarray) -> dict[str, object]:
        count = int(homes.sum())
        withheld = count < DONOR_AGING_RECEIPT_MIN_RECORDS
        return {
            "household_count": None if withheld else count,
            "weighted_households": None if withheld else float(weights[homes].sum()),
            "withheld": withheld,
        }

    record = group(filled)
    record["weighted_total"] = (
        None if record["withheld"] else float(held[fill] @ weights[home[fill]])
    )
    diagnostics.append(
        {
            "output": _OWNER_PROPERTY_TAX,
            "rule": PUF_TAX_DETAIL_OWNER_PROPERTY_TAX_CARRY_RULE,
            "filled": record,
            "owners_still_at_zero": group(unpaid & ~filled),
        }
    )


def _preserve_cps_reported_social_security(
    person: pd.DataFrame,
    *,
    source_person: pd.DataFrame,
    requested_components: Sequence[str],
) -> None:
    """Keep CPS reporters' person-level benefits on the PUF support arm (#1178).

    ``SS_VAL > 0`` is the explicit source-receipt rule. The upstream
    CPS-carried producer splits that reported amount into the four engine
    leaves. Restore those components exactly after all PUF placement, even
    when a PUF draw is larger: the donor observes tax-unit gross benefits
    (E02400), not this host person's benefit or its receipt status. Taxable
    Social Security is calculated by the engine from the resulting inputs;
    it is not a persisted PUF tax-unit output that needs reconciliation.

    Nonreporters keep the existing PUF imputation, allowing donor support for
    survey underreporting. A frame without SS_VAL supplies no explicit CPS
    receipt evidence and keeps that same imputation. The ASEC arm is never
    selected. This changes finalized inputs, not the raw QRF predecessor
    draws used to condition subsequent targets. Invalid reporter source
    components fail explicitly rather than restoring an erased benefit.
    """

    components = tuple(
        component
        for component in PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS
        if component in requested_components
    )
    if not components or "SS_VAL" not in source_person:
        return
    reporters = puf_tax_detail_clone_mask(source_person, entity="person") & (
        pd.to_numeric(source_person["SS_VAL"], errors="coerce").fillna(0.0) > 0.0
    )
    if not reporters.any():
        return
    source_components = (
        source_person.loc[reporters]
        .reindex(columns=list(components))
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )
    reported = pd.to_numeric(source_person.loc[reporters, "SS_VAL"]).to_numpy(
        dtype=np.float64
    )
    source_totals = source_components.sum(axis=1)
    valid = (
        np.isfinite(source_components).all(axis=1)
        & (source_components >= 0.0).all(axis=1)
        & (source_totals >= reported)
    )
    if not valid.all():
        raise ValueError(
            "CPS-reported Social Security preservation requires nonnegative "
            "source components covering SS_VAL; "
            f"{int((~valid).sum())} PUF reporter row(s) violate the source contract."
        )
    person.loc[reporters, list(components)] = source_components


def _reported_component_amounts(
    person: pd.DataFrame, people: np.ndarray, components: Sequence[str]
) -> np.ndarray:
    """Return what ``people`` reported of each component, one column each.

    A missing amount or column reads as zero and a negative one is clipped.
    """

    amounts = np.zeros((int(people.sum()), len(components)), dtype=np.float64)
    for index, component in enumerate(components):
        if component in person.columns:
            amounts[:, index] = (
                pd.to_numeric(person.loc[people, component], errors="coerce")
                .fillna(0.0)
                .clip(lower=0.0)
                .to_numpy(dtype=np.float64)
            )
    return amounts


def _tax_unit_component_shares(
    reported: np.ndarray, person_tax_unit_ids: pd.Series, tax_unit_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return each unit's share by component, and which units have one.

    A unit whose people reported nothing has no share; its row is zero.
    """

    basis = (
        pd.DataFrame(reported)
        .groupby(person_tax_unit_ids.to_numpy(), sort=False)
        .sum()
        .reindex(tax_unit_ids)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    basis_sums = basis.sum(axis=1)
    has_basis = basis_sums > 0
    shares = np.zeros_like(basis)
    shares[has_basis] = basis[has_basis] / basis_sums[has_basis, np.newaxis]
    return shares, has_basis


def _filer_weights(
    person: pd.DataFrame, filers: np.ndarray, person_weights: np.ndarray | None
) -> np.ndarray:
    """Return the filers' weights, clipped at zero, or ones when omitted."""

    if person_weights is None:
        return np.ones(int(filers.sum()), dtype=np.float64)
    weights = np.asarray(person_weights, dtype=np.float64)
    if len(weights) != len(person):
        raise ValueError(
            "person_weights length must match person table length "
            f"({len(weights)} != {len(person)})."
        )
    return np.clip(weights[filers], 0.0, None)


def _aggregate_component_shares(
    reported: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Return the weighted mix of every reported amount, by component.

    The mix is even when nobody with a positive weight reported an amount.
    """

    basis = (reported * weights[:, np.newaxis]).sum(axis=0)
    total = float(basis.sum())
    if total > 0.0:
        return basis / total
    return np.full(len(basis), 1.0 / len(basis), dtype=np.float64)


def _reconcile_puf_social_security_components(
    predictions: pd.DataFrame,
    person: pd.DataFrame,
    *,
    filers: np.ndarray,
    tax_unit_ids: np.ndarray,
    requested_components: Sequence[str],
) -> None:
    """Split each drawn Social Security total among the four benefit types.

    The PUF reports one benefit total per return (``E02400``). A unit's total
    follows the types its head and spouse reported in the survey; ``filers``
    marks them. A dependent's benefit is on their own return, so it types no
    part of this one (microcosm#2105). Where no filer reported a type, each
    type takes a quarter.
    """

    components = tuple(
        component
        for component in PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS
        if component in requested_components
    )
    if not components:
        return
    if set(components) != set(PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS):
        raise ValueError(
            "PUF Social Security support must request all Social Security "
            f"component leaves, got {components!r}."
        )
    missing = [component for component in components if component not in predictions]
    if missing:
        raise ValueError(
            "PUF Social Security predictions are missing component column(s): "
            f"{missing}."
        )

    reported = _reported_component_amounts(person, filers, components)
    shares, has_basis = _tax_unit_component_shares(
        reported, person.loc[filers, "person_tax_unit_id"], tax_unit_ids
    )
    shares[~has_basis] = 1.0 / len(components)

    total = (
        predictions.loc[:, list(components)]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .sum(axis=1)
        .to_numpy(dtype=np.float64)
    )
    for index, component in enumerate(components):
        predictions[component] = shares[:, index] * total


def _reconcile_puf_pension_components(
    predictions: pd.DataFrame,
    person: pd.DataFrame,
    *,
    filers: np.ndarray,
    tax_unit_ids: np.ndarray,
    requested_components: Sequence[str],
    person_weights: np.ndarray | None = None,
) -> None:
    """Split taxable pensions into private and public components.

    The PUF reports only total taxable pensions (``E01700``). When both
    ``taxable_private_pension_income`` and ``taxable_public_pension_income``
    are requested, preserve the private/public share each tax unit's head and
    spouse reported in the ASEC; ``filers`` marks them. A unit whose filers
    reported no pension takes the filers' weighted aggregate share, or the
    unweighted one when ``person_weights`` is omitted, or 50/50 when no filer
    reported a positive pension. A dependent's pension is on their own return
    and enters neither share (microcosm#2105). This mirrors
    :func:`_reconcile_puf_social_security_components`
    (``PolicyEngine/microcosm#1068``).
    """

    components = tuple(
        component
        for component in PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS
        if component in requested_components
    )
    if not components:
        return
    if components == ("taxable_public_pension_income",):
        raise ValueError(
            "PUF pension reconciliation requires taxable_private_pension_income "
            "whenever taxable_public_pension_income is requested."
        )
    if set(components) != set(PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS):
        return
    missing = [component for component in components if component not in predictions]
    if missing:
        raise ValueError(
            f"PUF pension predictions are missing component column(s): {missing}."
        )

    reported = _reported_component_amounts(person, filers, components)
    shares, has_basis = _tax_unit_component_shares(
        reported, person.loc[filers, "person_tax_unit_id"], tax_unit_ids
    )
    shares[~has_basis] = _aggregate_component_shares(
        reported, _filer_weights(person, filers, person_weights)
    )

    total = (
        predictions.loc[:, list(components)]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .sum(axis=1)
        .to_numpy(dtype=np.float64)
    )
    for index, component in enumerate(components):
        predictions[component] = shares[:, index] * total


def _puf_federal_pension_shares(
    person: pd.DataFrame,
    person_puf_mask: np.ndarray,
    person_weights: np.ndarray,
    filers: np.ndarray,
) -> np.ndarray:
    """Keep each person's share in allocation order, including string clone indices.

    A person with no public pension of their own takes the weighted federal
    share of the heads' and spouses' public pensions, which ``filers`` marks. A
    dependent's pension is on their own return and sets no filer's share
    (microcosm#2105).
    """

    if "taxable_federal_pension_income" not in person:
        return np.zeros(person_puf_mask.sum(), dtype=np.float64)
    federal = person.loc[person_puf_mask, "taxable_federal_pension_income"]
    if "taxable_public_pension_income" in person:
        # Before ACS transfer, both amounts can be absent on ACS clones.
        basis = person.loc[person_puf_mask, "taxable_public_pension_income"]
        federal = federal.mask(basis.isna() & federal.isna(), 0.0)
        public = _numeric_array(basis)
    else:
        public = np.zeros(len(federal), dtype=np.float64)
    federal_values = federal.to_numpy(dtype=np.float64)
    validate_federal_pension(public, federal_values)
    filer_weights = np.where(
        filers[person_puf_mask],
        np.clip(person_weights[person_puf_mask], 0.0, None),
        0.0,
    )
    weighted_public = (public * filer_weights).sum()
    fallback = (
        (federal_values * filer_weights).sum() / weighted_public
        if weighted_public > 0.0
        else 0.0
    )
    return np.divide(
        federal_values, public, out=np.full_like(public, fallback), where=public > 0.0
    )


# Schedule E line 28 column fields by entity (2014 SOI PUF General Description
# Booklet, annotated Schedule E Part II): (g) passive income, (j) nonpassive
# income, (f) passive loss allowed, (h) nonpassive loss, (i) section 179.
_RAW_SCHEDULE_E_ENTITY_LEGS: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "partnership_income": PUF_SCHEDULE_E_PARTNERSHIP_LEGS,
    "s_corp_income": PUF_SCHEDULE_E_S_CORP_LEGS,
    "passive_partnership_s_corp_income": (
        (PUF_PARTNERSHIP_PASSIVE_INCOME, PUF_S_CORP_PASSIVE_INCOME),
        (PUF_PARTNERSHIP_PASSIVE_LOSS_ALLOWED, PUF_S_CORP_PASSIVE_LOSS_ALLOWED),
    ),
}


def _raw_schedule_e_line_32_values(
    arrays: Mapping[str, Sequence[Any]],
    output: str,
) -> np.ndarray | None:
    """Derive a line-32 leaf from raw Schedule E Part II column fields.

    ``partnership_income`` and ``s_corp_income`` are each entity's share of
    line 32, (g) + (j) - (f) - (h) - (i); together they equal E26270 to within
    the PUF's per-field rounding. ``passive_partnership_s_corp_income`` is the
    passive subset (g) - (f) of both entities. Every field of the leaf is
    required, so a raw source missing one derives nothing.
    """

    legs = _RAW_SCHEDULE_E_ENTITY_LEGS.get(output)
    if legs is None:
        return None
    income, losses = legs
    if not set((*income, *losses)).issubset(arrays):
        return None
    values = np.zeros_like(_numeric_array(arrays[income[0]]))
    for field in income:
        values = values + _numeric_array(arrays[field])
    for field in losses:
        values = values - _numeric_array(arrays[field])
    return values


def _person_source_values(
    arrays: Mapping[str, Sequence[Any]],
    output: str,
) -> np.ndarray | None:
    if output in arrays:
        return _numeric_array(arrays[output])
    source_aliases = {
        "employment_income_before_lsr": ("employment_income",),
        "self_employment_income_before_lsr": ("self_employment_income",),
        "sstb_self_employment_income_before_lsr": ("sstb_self_employment_income",),
        "long_term_capital_gains_before_response": ("long_term_capital_gains",),
        # The PUF observes realized IRA deductions; at baseline the engine's
        # desired-contribution leaf equals the realized amount.
        "traditional_ira_contributions_desired": ("traditional_ira_contributions",),
    }
    for source in source_aliases.get(output, ()):
        if source in arrays:
            return _numeric_array(arrays[source])
    raw_schedule_e = _raw_schedule_e_line_32_values(arrays, output)
    if raw_schedule_e is not None:
        return raw_schedule_e
    # The processed artifact's partnership_s_corp_income is the archived
    # nonpassive-only sum of both entities, not Schedule E line 32, so it
    # stands for neither partnership_income nor s_corp_income;
    # puf_tax_unit_donor_from_arrays takes both entity shares from the
    # source-year rows instead (microcosm#1239, #1258).
    if output == "partnership_self_employment_net_earnings" and (
        "partnership_se_income" in arrays
    ):
        return _numeric_array(arrays["partnership_se_income"])
    if output == "partnership_self_employment_net_earnings" and set(
        _PUF_PARTNERSHIP_SE_RAW_COLUMNS
    ).issubset(arrays):
        return _puf_partnership_se_net_earnings_from_raw_columns(arrays)
    if output in _PUF_MEDICAL_EXPENSE_CATEGORY_BREAKDOWNS and "E17500" in arrays:
        return (
            _numeric_array(arrays["E17500"])
            * _PUF_MEDICAL_EXPENSE_CATEGORY_BREAKDOWNS[output]
        )
    if output == "unemployment_compensation" and (
        "taxable_unemployment_compensation" in arrays
    ):
        return _numeric_array(arrays["taxable_unemployment_compensation"])
    if output in PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS:
        if output != "taxable_private_pension_income":
            for source in ("taxable_pension_income", "E01700"):
                if source in arrays:
                    return np.zeros_like(_numeric_array(arrays[source]))
            return None
        for source in ("taxable_pension_income", "E01700"):
            if source in arrays:
                return _numeric_array(arrays[source])
    if output in PUF_TAX_DETAIL_SOCIAL_SECURITY_COMPONENT_OUTPUTS:
        if output != "social_security_retirement":
            for source in ("social_security", "total_social_security", "E02400"):
                if source in arrays:
                    return np.zeros_like(_numeric_array(arrays[source]))
            return None
        for source in ("social_security", "total_social_security", "E02400"):
            if source in arrays:
                return _numeric_array(arrays[source])
    return None


def _puf_partnership_se_net_earnings_from_raw_columns(
    arrays: Mapping[str, Sequence[Any]],
) -> np.ndarray:
    """Derive partnership self-employment net earnings from raw PUF columns.

    This ports, operation for operation, the derivation the archived
    processed-PUF pipeline used for this leaf (the retired enhanced-CPS
    repository at 42ed5d45c56df80d754fbe24cce21cfeb8d05cbe,
    ``datasets/puf/puf.py`` lines 723-746), which matches ``part_se`` in Yale
    Budget Lab Tax-Data's ``src/process_puf.R``. It is a
    residual, not a read of a Schedule K-1 box 14 field: gross self-employment
    earnings less the Schedule C and Schedule F amounts.

    The column meanings below are the archived pipeline's own; this module does
    not check them against the PUF documentation:

    * ``E30400`` and ``E30500``: the taxpayer's and the spouse's taxable
      self-employment income, already multiplied by 0.9235. Their sum is
      divided by that factor to recover gross self-employment earnings.
    * ``E00900`` and ``E02100``: Schedule C net profit or loss and Schedule F
      farm income, subtracted from the gross amount.
    * ``E25940 + E25980 - E25920 - E25960``: net partnership income. A record
      where it is exactly zero has no partnership activity and gets zero.

    No S corporation column (``E26180``, ``E26190``) enters the derivation. A
    missing value counts as zero, as the archived ``fillna(0)`` did.
    ``_numeric_array`` also turns a nonnumeric value into zero, where the
    archived arithmetic would raise; on numeric float64 arrays the result
    equals the archived formula bit for bit.

    Args:
        arrays: Mapping carrying every column of
            ``_PUF_PARTNERSHIP_SE_RAW_COLUMNS`` at one common grain.

    Returns:
        Partnership self-employment net earnings, one value per input row.
    """

    raw = {
        column: _numeric_array(arrays[column])
        for column in _PUF_PARTNERSHIP_SE_RAW_COLUMNS
    }
    gross_se = (raw["E30400"] + raw["E30500"]) / _PUF_SE_NET_EARNINGS_FACTOR
    schedule_c_f_income = raw["E00900"] + raw["E02100"]
    has_partnership = (
        raw["E25940"] + raw["E25980"] - raw["E25920"] - raw["E25960"]
    ) != 0
    return np.where(has_partnership, gross_se - schedule_c_f_income, 0.0)


def _weighted_top_rank_share(values: Any, weights: Any) -> np.ndarray:
    """Return each row's weighted mid-rank share, counted from the top.

    A unit with weight ``w`` stands for the population slice between the weight
    strictly above it and that plus ``w``; its share is the slice's midpoint
    divided by the total weight. Tied values form one slice and share its
    midpoint, so survey topcode ties and clone copies stay tied. The midpoint,
    not the top edge, keeps a heavily weighted survey unit from being ranked
    with the single most extreme donor (microcosm#982). Rows with a non-finite
    value get NaN and are excluded from the population total, which lets
    strict recipient validation fail them by name.
    """

    value_array = np.asarray(values, dtype=np.float64)
    weight_array = np.asarray(weights, dtype=np.float64)
    if value_array.ndim != 1 or value_array.shape != weight_array.shape:
        raise ValueError("Income-rank values and weights must be aligned 1-D arrays.")
    result = np.full(value_array.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(value_array)
    if not finite.any():
        return result
    ranked_weights = weight_array[finite]
    if not np.isfinite(ranked_weights).all() or (ranked_weights < 0).any():
        raise ValueError("Income-rank weights must be finite and nonnegative.")
    total = float(ranked_weights.sum())
    if total <= 0:
        raise ValueError("Income-rank weights must have positive total mass.")
    ranked_values = value_array[finite]
    order = np.argsort(-ranked_values, kind="stable")
    sorted_values = ranked_values[order]
    sorted_weights = ranked_weights[order]
    weight_before = np.cumsum(sorted_weights) - sorted_weights
    first_of_tie = np.r_[True, sorted_values[1:] != sorted_values[:-1]]
    tie_group = np.cumsum(first_of_tie) - 1
    tie_weight = np.bincount(tie_group, weights=sorted_weights)
    midpoint = weight_before[first_of_tie] + tie_weight / 2.0
    shares = np.empty(len(ranked_values), dtype=np.float64)
    shares[order] = midpoint[tie_group] / total
    result[finite] = shares
    return result


def _earnings_indicator(components: Sequence[Any]) -> np.ndarray:
    """Return 1.0 where any earnings component is nonzero, else 0.0 (#982).

    One definition serves both sides of the PUF imputation: each row's
    components are a return's totals, or a surveyed unit's totals over its head
    and spouse. A row with a non-finite component gets NaN, so strict recipient
    validation names it instead of reading a missing amount as "does not work".
    """

    stacked = np.vstack([np.asarray(values, dtype=np.float64) for values in components])
    indicator = (stacked != 0).any(axis=0).astype(np.float64)
    indicator[~np.isfinite(stacked).all(axis=0)] = np.nan
    return indicator


def _tax_unit_demographics(
    tax_unit_ids: Any,
    person_tax_unit_ids: Any,
    *,
    age: Any,
    is_female: Any,
    role: Any,
    preserve_nulls: bool,
) -> pd.DataFrame:
    """Derive head age, spouse age, head sex and dependent count per tax unit.

    One definition serves both sides of the PUF imputation (microcosm#982).
    ``spouse_age`` is 0.0 for a unit without a spouse. A role outside
    ``HEAD``/``SPOUSE``/``DEPENDENT`` and a unit with two heads or two spouses
    are malformed role structures and fail closed. When nulls are preserved, a
    unit with no head, a missing role, or a missing head or spouse age or head
    sex gets NaN demographics so the strict completeness check names it; the
    legacy policy refuses missing roles and zero-fills the rest.
    """

    roles = pd.Series(role, dtype="object").astype("string").str.upper()
    unknown = roles.notna() & ~roles.isin(TAX_UNIT_ROLES)
    if unknown.any():
        raise ValueError(
            "PUF predictor demographics found unrecognized tax-unit role(s) "
            f"{sorted(roles[unknown].unique().tolist())}; expected one of "
            f"{list(TAX_UNIT_ROLES)}."
        )
    missing_role = roles.isna().to_numpy()
    if missing_role.any() and not preserve_nulls:
        affected = pd.unique(np.asarray(person_tax_unit_ids)[missing_role])
        raise ValueError(
            f"PUF predictor demographics found {int(missing_role.sum())} person(s) "
            f"without a tax-unit role, in tax unit(s) {affected[:5].tolist()}"
            f"{' and more' if len(affected) > 5 else ''}."
        )
    persons = pd.DataFrame(
        {
            "tax_unit_id": np.asarray(person_tax_unit_ids),
            "age": pd.to_numeric(pd.Series(age), errors="coerce").to_numpy(
                dtype=np.float64
            ),
            "is_female": pd.to_numeric(
                pd.Series(is_female, dtype="object"), errors="coerce"
            ).to_numpy(dtype=np.float64),
            "role": roles.to_numpy(dtype=object),
        }
    )
    index = pd.Index(np.asarray(tax_unit_ids))
    heads = persons.loc[roles.eq("HEAD").fillna(False).to_numpy()]
    spouses = persons.loc[roles.eq("SPOUSE").fillna(False).to_numpy()]
    dependents = persons.loc[roles.eq("DEPENDENT").fillna(False).to_numpy()]
    for label, members in (("head", heads), ("spouse", spouses)):
        if members["tax_unit_id"].duplicated().any():
            raise ValueError(
                f"PUF predictor demographics found a tax unit with more than one {label}."
            )
    head_rows = heads.set_index("tax_unit_id")
    spouse_rows = spouses.set_index("tax_unit_id")
    has_spouse = index.isin(spouse_rows.index)
    spouse_age = spouse_rows["age"].reindex(index).to_numpy(dtype=np.float64)
    result = pd.DataFrame(
        {
            "head_age": head_rows["age"].reindex(index).to_numpy(dtype=np.float64),
            "spouse_age": np.where(has_spouse, spouse_age, 0.0),
            "head_is_female": head_rows["is_female"]
            .reindex(index)
            .to_numpy(dtype=np.float64),
            "dependent_count": dependents.groupby("tax_unit_id")
            .size()
            .reindex(index)
            .fillna(0)
            .to_numpy(dtype=np.float64),
        },
        index=index,
    )
    if missing_role.any():
        unresolved = index.isin(persons.loc[missing_role, "tax_unit_id"].unique())
        result.loc[unresolved, :] = np.nan
    if not preserve_nulls:
        result = result.fillna(0.0)
    return result


def _strict_numeric(values: Any) -> np.ndarray:
    """Numeric array that keeps missing and unparseable entries as NaN."""

    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=np.float64)


def _puf_donor_demographics(
    arrays: Mapping[str, Sequence[Any]],
    tax_unit_id: np.ndarray,
) -> pd.DataFrame | None:
    """Donor demographics from processed PUF person arrays, or None if absent.

    Missing values are never filled: a missing age, sex or role flag, a person
    with no role or several, sex encodings that disagree, or a unit without a
    head fails closed by name, so the donor cannot state a demographic the PUF
    did not record (the survey side keeps the same cells missing under the
    strict policy).
    """

    required = ("person_tax_unit_id", "age", "is_tax_unit_head", "is_tax_unit_spouse")
    if any(column not in arrays for column in required):
        return None
    if "is_female" not in arrays and "is_male" not in arrays:
        return None
    columns = {
        "person_tax_unit_id": _strict_numeric(arrays["person_tax_unit_id"]),
        "age": _strict_numeric(arrays["age"]),
        "is_tax_unit_head": _strict_numeric(arrays["is_tax_unit_head"]),
        "is_tax_unit_spouse": _strict_numeric(arrays["is_tax_unit_spouse"]),
    }
    if "is_tax_unit_dependent" in arrays:
        columns["is_tax_unit_dependent"] = _strict_numeric(
            arrays["is_tax_unit_dependent"]
        )
    if "is_female" in arrays:
        columns["is_female"] = _strict_numeric(arrays["is_female"])
    if "is_male" in arrays:
        columns["is_male"] = _strict_numeric(arrays["is_male"])
    missing = {name: int(np.isnan(values).sum()) for name, values in columns.items()}
    missing = {name: count for name, count in missing.items() if count}
    if missing:
        raise ValueError(f"PUF donor person arrays have missing values: {missing}.")
    if "is_female" in columns:
        is_female = columns["is_female"]
        if "is_male" in columns and not np.array_equal(
            is_female, 1.0 - columns["is_male"]
        ):
            raise ValueError("PUF donor is_female and is_male disagree.")
    else:
        is_female = 1.0 - columns["is_male"]
    head = columns["is_tax_unit_head"] > 0
    spouse = columns["is_tax_unit_spouse"] > 0
    dependent = (
        columns["is_tax_unit_dependent"] > 0
        if "is_tax_unit_dependent" in columns
        else ~(head | spouse)
    )
    role_count = head.astype(int) + spouse.astype(int) + dependent.astype(int)
    if (role_count > 1).any():
        raise ValueError("PUF donor person carries more than one tax-unit role.")
    if (role_count == 0).any():
        raise ValueError(
            f"PUF donor has {int((role_count == 0).sum())} person(s) with no "
            "tax-unit role."
        )
    role = np.where(head, "HEAD", np.where(spouse, "SPOUSE", "DEPENDENT"))
    demographics = _tax_unit_demographics(
        tax_unit_id,
        columns["person_tax_unit_id"].astype("int64"),
        age=columns["age"],
        is_female=is_female,
        role=role,
        preserve_nulls=True,
    )
    headless = demographics["head_age"].isna()
    if headless.any():
        raise ValueError(
            f"PUF donor has {int(headless.sum())} tax unit(s) without a head."
        )
    return demographics


def _donor_rank_component_values(table: pd.DataFrame, source: str) -> np.ndarray | None:
    """One donor income-rank component, resolved like its predictor alias.

    The donor's main self-employment column leaves service businesses out, and
    the survey's amount covers the whole business. So a service business counts
    here. :data:`_PREDICTOR_LEAF_ALIASES` can't add it: the survey side reads
    that map too, and has no service column before the draw.

    Returns None when the donor table cannot supply the component, so the rank
    predictor stays absent exactly like any other unresolvable alias and the
    imputation's missing-donor-column check fails closed by name.
    """

    if source in table.columns:
        values = table[source]
    elif source == "dividend_income" and {
        "qualified_dividend_income",
        "non_qualified_dividend_income",
    }.issubset(table.columns):
        values = pd.to_numeric(
            table["qualified_dividend_income"], errors="coerce"
        ).fillna(0.0) + pd.to_numeric(
            table["non_qualified_dividend_income"], errors="coerce"
        ).fillna(0.0)
    elif source in _PREDICTOR_LEAF_ALIASES and any(
        leaf in table.columns for leaf in _PREDICTOR_LEAF_ALIASES[source]
    ):
        values = sum(
            pd.to_numeric(table[leaf], errors="coerce").fillna(0.0)
            for leaf in _PREDICTOR_LEAF_ALIASES[source]
            if leaf in table.columns
        )
    else:
        return None
    _, service = _SCHEDULE_C_COLUMNS
    parts = [values]
    if source == "self_employment_income" and service in table.columns:
        parts.append(table[service])
    return sum(
        pd.to_numeric(pd.Series(part), errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
        for part in parts
    )


def _add_predictor_aliases(
    table: pd.DataFrame,
    predictors: Sequence[str],
) -> None:
    for predictor in predictors:
        if predictor in table.columns:
            continue
        source = _predictor_source_column(predictor)
        if source in _PUF_COMPOSITE_INCOME_SOURCES:
            # Built from the donor's own outputs on the same component
            # concepts the survey recipient uses (microcosm#982): the rank in
            # the PUF population, or earnings participation. An output is the
            # return's total, which holds no dependent's income, so the survey
            # side reads its head and spouse only (microcosm#2105).
            components = [
                _donor_rank_component_values(table, component)
                for component in _PUF_COMPOSITE_INCOME_SOURCES[source]
            ]
            if any(values is None for values in components):
                continue
            if source == PUF_TAX_DETAIL_INCOME_RANK_SOURCE:
                if "weight" not in table.columns:
                    continue
                total = np.sum(components, axis=0, dtype=np.float64)
                table[predictor] = _weighted_top_rank_share(
                    total,
                    pd.to_numeric(table["weight"], errors="coerce").fillna(0.0),
                )
            else:
                table[predictor] = _earnings_indicator(components)
            continue
        if source in table.columns:
            table[predictor] = table[source]
        elif source == "dividend_income" and {
            "qualified_dividend_income",
            "non_qualified_dividend_income",
        }.issubset(table.columns):
            table[predictor] = pd.to_numeric(
                table["qualified_dividend_income"],
                errors="coerce",
            ).fillna(0.0) + pd.to_numeric(
                table["non_qualified_dividend_income"],
                errors="coerce",
            ).fillna(0.0)
        elif source in _PREDICTOR_LEAF_ALIASES:
            pieces = [
                pd.to_numeric(table[leaf], errors="coerce").fillna(0.0)
                for leaf in _PREDICTOR_LEAF_ALIASES[source]
                if leaf in table.columns
            ]
            if pieces:
                table[predictor] = sum(pieces)


def _predictor_source_column(column: str) -> str:
    if column.startswith(_PUF_PREDICTOR_PREFIX):
        return column.removeprefix(_PUF_PREDICTOR_PREFIX)
    return column


def _tax_unit_source_values(
    arrays: Mapping[str, Sequence[Any]],
    tax_unit_id: np.ndarray,
    output: str,
    grouped_person: pd.DataFrame,
) -> np.ndarray | None:
    if output == PUF_SE_HEALTH_DEDUCTION:
        # The engine computes the deduction. Use its processed source only
        # under the build name so it never overrides that formula.
        output = "self_employed_health_insurance_ald"
    if output in arrays:
        values = _numeric_array(arrays[output])
        if len(values) == len(tax_unit_id):
            return values
    if (
        output == "state_withheld_income_tax"
        and "state_and_local_sales_or_income_tax" in arrays
    ):
        return _numeric_array(arrays["state_and_local_sales_or_income_tax"])
    if output == "interest_deduction":
        if "home_mortgage_interest" in grouped_person:
            return (
                grouped_person["home_mortgage_interest"]
                .reindex(tax_unit_id)
                .fillna(0.0)
                .to_numpy()
            )
        pieces = [
            _numeric_array(arrays[name])
            for name in (
                "first_home_mortgage_interest",
                "second_home_mortgage_interest",
            )
            if name in arrays
        ]
        if pieces:
            return np.sum(np.column_stack(pieces), axis=1)
    return None


def _filing_status_codes(
    values: Sequence[Any],
    *,
    preserve_nulls: bool = False,
) -> np.ndarray:
    decoded = pd.Series(values).map(_decode_status).str.upper()
    codes = decoded.map(_FILING_STATUS_CODES)
    if not preserve_nulls:
        codes = codes.fillna(0.0)
    return codes.to_numpy(dtype=np.float64)


def _decode_status(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode()
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return str(value)


def _numeric_array(values: Any) -> np.ndarray:
    if values is None:
        raise ValueError("Cannot convert missing array to numeric values.")
    if np.isscalar(values):
        return np.asarray(values, dtype=np.float64)
    return (
        pd.to_numeric(pd.Series(values), errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )


def _require_array_columns(
    arrays: Mapping[str, Sequence[Any]],
    columns: Sequence[str],
    *,
    label: str,
) -> None:
    missing = [column for column in columns if column not in arrays]
    if missing:
        raise ValueError(f"{label} missing required array(s): {missing}.")
