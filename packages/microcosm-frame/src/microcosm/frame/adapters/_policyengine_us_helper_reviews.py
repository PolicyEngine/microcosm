"""Reviewed reads of the PolicyEngine-US helpers defined outside ``variables/``.

The static consumer index interprets formula modules only.  A formula that
calls a package helper (``tax_unit_non_dep_add`` in ``tools/general.py``, the
section 911 tests in ``tools/section_911.py``, the HUD loaders under
``parameters/``) reads whatever that helper reads.  Each helper the locked
engine's formulas call is reviewed here: which call arguments name variables
the helper reads, and which variables its body reads on its own.  The index
records both as ``helper_call`` receipts of the calling formula.

Each review pins a digest of the helper's code, of every package function it
uses and of the module constants they read (docstrings excluded).  A formula
calling a helper with no review, or one whose code has changed, stops the
index until the helper is reviewed again.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class HelperReview:
    """What one PolicyEngine-US helper reads, reviewed at one digest."""

    #: SHA-256 from ``_helper_digest`` for the reviewed code.
    digest: str
    #: Call arguments naming variables the helper reads, as ``(position,
    #: keyword)``: a variable name or a list of them.
    arguments: tuple[tuple[int, str], ...] = ()
    #: Variables the helper's body reads whatever it is passed.
    reads: tuple[str, ...] = ()
    #: Variables read only when the argument at ``(position, keyword)`` is
    #: omitted or ``None``, as ``(position, keyword, variables)``.
    reads_when_omitted: tuple[tuple[int, str, tuple[str, ...]], ...] = ()
    #: Variables read for each exact value of a string argument, as
    #: ``(position, keyword, ((value, variables), ...))``: a helper that
    #: builds names from the argument (``f"social_security_{component}_..."``).
    #: A call passing a value not listed, or one the index cannot read as an
    #: exact string, stops the index.
    reads_by_argument: tuple[
        tuple[int, str, tuple[tuple[str, tuple[str, ...]], ...]], ...
    ] = ()
    #: What was checked, in a sentence or two.
    rationale: str = ""


# ``tools/section_911.py``'s SECTION_911_LEAF_INPUTS: the Form 2555 leaves.
_SECTION_911_LEAVES = (
    "foreign_earned_income_exclusion_amount",
    "foreign_housing_exclusion",
    "foreign_earned_income_exclusion_allocable_deductions",
    "foreign_housing_deduction",
    "foreign_earned_income_exclusion_disallowed_deductions",
)
_SECTION_911_ELECTION = (
    "foreign_earned_income_exclusion",
    "foreign_earned_income_exclusion_gross",
    "section_911_excluded_income",
    *_SECTION_911_LEAVES,
)
_EITC_FILING = (
    "tax_unit_is_required_to_file",
    "would_file_taxes_voluntarily",
    "would_file_if_eligible_for_refundable_credit",
)
_READ_FREE = (
    "Reads no variable: it works only on the arrays, parameters or "
    "simulation objects it is passed, or on package data files."
)

_EITC_SEPARATION = (
    "is_tax_unit_head_or_spouse",
    "is_separated",
    "is_separated_under_decree",
    "is_eitc_qualifying_child",
    "eitc_child_lived_with_taxpayer_more_than_half_year",
    "eitc_spouses_lived_apart_last_six_months",
    "eitc_legal_separation_and_apart_at_year_end",
)
# ``tools/mt_separate_return.py``: the net long-term capital gain and the
# tax unit's status for spouses filing separately on one return.
_MT_CAPITAL_GAINS = (
    "long_term_capital_gains",
    "short_term_capital_gains",
    "state_filing_status_if_married_filing_separately_on_same_return",
)
_MT_DEPENDENT_EXEMPTIONS = (
    "mt_dependent_exemptions_person",
    "is_tax_unit_head",
    "is_tax_unit_spouse",
)
# ``tools/ltss_mn_inputs.py``: a person's annual age, its marker and birth date.
_LTSS_AGE = (
    "age",
    "medicaid_ltss_age_explicit_marker",
    "birth_year",
    "social_security_birth_month",
    "social_security_birth_day",
)

# The Social Security helpers build variable names from a component.
_SS_COMPONENTS = ("retirement", "disability", "survivors", "dependents")


def _ss(component: str, *fields: str) -> tuple[str, ...]:
    return tuple(f"social_security_{component}_{field}" for field in fields)


def _calculator(*fields: str) -> tuple[str, ...]:
    return tuple(f"ss_calculator_{field}" for field in fields)


# The ss_calculator inputs a SuppliedRecord and a SurvivorBasis take.
_CALCULATOR_RECORD = _calculator(
    "worker_id",
    "birth_date",
    "entitlement_month",
    "insured",
    "eligibility_year",
    "source_basis",
)
_CALCULATOR_SURVIVOR_BASIS = _calculator(
    "prior_disability_eligibility",
    "same_year_death_before_62",
    "worker_birth_year",
    "death_year",
    "basis_provenance",
    "worker_birth_date",
    "death_date",
    "authoritative_year",
    "ordinary_non_windex",
    "year_only_not_january_1",
)
# The further ss_calculator inputs the benefit calculator reads.
_CALCULATOR_PAYMENT = _calculator(
    "monthly_amount",
    "valuation_month",
    "composite_ratio",
    "ratio_description",
    "nonbinding_rib_lim",
    "nonbinding_family_maximum",
    "no_dual_entitlement",
    "no_earnings_test_at_valuation",
    "supplied_aime",
    "supplied_pia",
    "claiming_factor",
    "no_special_monthly_test",
    "no_prior_withholding_adjustment",
    "earnings_test_no_trigger",
    "earnings_history",
    "donut_variant",
    "earnings_test_settlement_month",
    "annual_earnings",
    "pre_fra_earnings",
    "withhold_cola",
    "immediate_earnings_test_payment",
)


def _calculator_basis_reads(component: str) -> tuple[str, ...]:
    """``means_test.calculator_component_basis``: calculated sources only."""

    if component not in ("retirement", "survivors"):
        return ()
    return (
        *_ss(component, "source"),
        "ss_calculator_source",
        *_CALCULATOR_RECORD,
        *_CALCULATOR_SURVIVOR_BASIS,
    )


def _means_test_reads(component: str) -> tuple[str, ...]:
    """``means_test.component_withholding`` and the dates it resolves."""

    return (
        *_ss(
            component,
            "cola_withheld",
            "cola_override",
            "worker_eligibility_year",
            "worker_id",
            "entitlement_year",
            "entitlement_month",
        ),
        "social_security_worker_computation_year",
        "age",
        "social_security_cola_means_test_withheld",
        *_calculator_basis_reads(component),
    )


def _joint_cola_reads(component: str) -> tuple[str, ...]:
    return (
        *_ss(
            component,
            "source",
            "first_cola_year",
            "first_cola_month",
            "entitlement_month",
            "worker_eligibility_year",
            "worker_id",
            "entitlement_year",
            "cola_withheld",
        ),
        "social_security_worker_computation_year",
        "age",
        *_means_test_reads(component),
    )


def _selected_benefit_reads(component: str) -> tuple[str, ...]:
    calculated = (
        ("ss_calculator_source", f"ss_calculated_{component}")
        if component in ("retirement", "survivors")
        else ()
    )
    return (*_ss(component, "source", "reported"), *calculated)


def _pia_ratio_reads(component: str) -> tuple[str, ...]:
    """``population.reported_pia_ratio_output`` through ``_record_basis``."""

    reads = [
        *_ss(
            component,
            "reported",
            "source",
            "worker_eligibility_year",
            "worker_id",
            "entitlement_year",
        ),
        "age",
        "birth_year",
        "social_security_worker_computation_year",
    ]
    if component == "retirement":
        for other in ("survivors", "dependents", "disability"):
            reads.extend(_ss(other, "reported"))
        reads.extend(
            (
                "social_security_retirement_claim_age_months",
                "social_security_birth_month",
                "social_security_birth_day",
                "ss_calculator_birth_date",
                *_ss(component, "entitlement_month"),
            )
        )
    if component in ("survivors", "dependents"):
        reads.extend(_ss(component, "worker_benefit_ratio", "worker_ratio_identified"))
        reads.append("social_security_retirement_worker_eligibility_year")
    if component == "survivors":
        reads.extend(_CALCULATOR_SURVIVOR_BASIS)
    return tuple(reads)


def _lever_reads(component: str) -> tuple[str, ...]:
    """``social_security_benefit_levers.benefit_with_levers``."""

    return (
        *_ss(
            component,
            "base",
            "source",
            "joint_cola_factor",
            "pia_ratio_factor",
            "payable_factor",
        ),
        "social_security_across_the_board_factor",
    )


# ``tools/social_security/stage1_gate.py``'s DATA_YEAR_INPUTS.
_DATA_YEAR_INPUTS = _ss(
    "retirement", "data_year", "data_year_reported", "data_year_age"
)
# ``tools/social_security/data_year_projection.py``'s CALENDAR_INPUTS.
_CALENDAR_INPUTS = (
    "birth_year",
    *(
        name
        for component in _SS_COMPONENTS
        for name in _ss(
            component,
            "worker_eligibility_year",
            "entitlement_year",
            "first_cola_year",
        )
    ),
    "social_security_worker_computation_year",
    *_calculator(
        "eligibility_year",
        "worker_birth_year",
        "death_year",
        "birth_date",
        "worker_birth_date",
        "entitlement_month",
        "death_date",
    ),
)
# What ``data_year_projection.projection_basis`` reads: first the values, then
# the inputs it refuses when any is supplied (its ABSENT).
_PROJECTION_BASIS = (
    *_DATA_YEAR_INPUTS,
    "projected_year_reweighted",
    "age",
    *(name for component in _SS_COMPONENTS for name in _ss(component, "reported")),
    *(name for component in _SS_COMPONENTS for name in _ss(component, "source")),
    *_ss(
        "retirement",
        "projected",
        "projected_from_data_year",
        "data_year_pia",
        "grown",
        "grown_from_data_year",
    ),
    "social_security",
    *(f"social_security_{component}" for component in _SS_COMPONENTS),
    *(name for component in _SS_COMPONENTS for name in _ss(component, "base")),
    *_ss("retirement", "worker_id", "claim_age_months"),
    *_CALENDAR_INPUTS,
    *(
        name
        for component in _SS_COMPONENTS
        for name in _ss(
            component, "first_cola_month", "entitlement_month", "cola_withheld"
        )
    ),
    *_ss("retirement", "joint_cola_factor", "payable_factor"),
    "social_security_across_the_board_factor",
    "social_security_payable_factor",
)


#: Reviews of every helper policyengine-us 2.247.2's formulas call.
POLICYENGINE_US_HELPER_REVIEWS: Mapping[str, HelperReview] = MappingProxyType(
    {
        "policyengine_us.model_api.all_of_variables": HelperReview(
            digest="a98ff1663acb94be709ec337409b7ef6568333f467ea4bb90f47a70e117c2079",
            arguments=((0, "variables"),),
            rationale=(
                "Builds a formula that adds each listed variable over the "
                "entity and requires every sum to be positive."
            ),
        ),
        "policyengine_us.model_api.allocate_joint_amount_to_minimize_combined_tax": HelperReview(
            digest=("027b9e2b1d14ef65ed4079a6273edae6ce8f391f2c6b2343fe0b15b0f8f9d908"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.model_api.move_dependent_amounts_to_filer": HelperReview(
            digest="f6fc6e72c2facb2f72ba22218f1841a086f23fef83db8f400ba8f1ca094d065d",
            reads=("is_tax_unit_dependent", "is_tax_unit_head", "is_tax_unit_spouse"),
            rationale=(
                "Moves the passed person amounts of tax unit dependents onto the "
                "head's or spouse's column, by the tax unit roles."
            ),
        ),
        "policyengine_us.parameters.gov.hud.fmr.nearest_fmr_year": HelperReview(
            digest="f93ec524019d3517cfe1c86e88ca43e848e2495786aefdd0e61d0bc4e12e4618",
            rationale=_READ_FREE,
        ),
        "policyengine_us.parameters.gov.hud.fmr.nearest_safmr_year": HelperReview(
            digest="8c42a8e4a82dd91b351c5aa869bcd0cb2298a8f73eba3694e88a361ac9d6a396",
            rationale=_READ_FREE,
        ),
        "policyengine_us.parameters.gov.hud.income_limits.lookup_income_limit": HelperReview(
            digest=("96ddc1c7280222e74881df5e056b6da114cf0b2180c11e9bb19072e1321069da"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.parameters.gov.hud.income_limits.lookup_sized_income_limit": HelperReview(
            digest=("4cbe425b3791e506c3768ac95e9afdbe67c3e3d6caec09349bf263cb998eaa24"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.parameters.gov.hud.payment_standards.nearest_payment_standard_year": HelperReview(
            digest=("9c1c3f1cb0e6992700ec5b3eacdf3476506a94da174897d428ed7a39371ff461"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.parameters.gov.hud.utility_allowance.utility_allowance_schedule": HelperReview(
            digest=("b6d0e07f37586325e0993737d940030f662e424770c3fa3c9db2874c0fbe9676"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.parameters.gov.states.fl.doe.sr.rates.reimbursement.get_reimbursement_rates": HelperReview(
            digest=("e375122c4fb90ff4d90c9acad374f63bf747923fd8e1ac3af28b1eb2280ab62a"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.parameters.gov.states.tx.twc.ccs.payment.rates_expanded_age_groups.get_rates": HelperReview(
            digest=("ebfe1df37f3fb33dc62a8d117fa892ca9c8f0da7cefe00ef1d98aea8d6b1d277"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.reforms.congress.s770.section_8.active_residual": HelperReview(
            digest="894b460a37181ec07cf0b5f0adfff905e829ae06479169ae39f72e2fea7eb4ba",
            rationale=_READ_FREE,
        ),
        "policyengine_us.reforms.congress.s770.section_8.allocate_bases": HelperReview(
            digest="8afbd009829379a97168a5bd18156a0ab8163aa3df02fe95f0f991bee7474557",
            rationale=_READ_FREE,
        ),
        "policyengine_us.reforms.congress.s770.section_8.enabled": HelperReview(
            digest="99f288e2328421dfbf635f618139f06813efeeea0690e4c02fdb6eb52c0c57f0",
            rationale=_READ_FREE,
        ),
        "policyengine_us.reforms.congress.s770.section_8.revenue_shares": HelperReview(
            digest="13a07c63cccd8505c958d1a455fc45c91320164b45b689f52451bcf6ca3685eb",
            rationale=_READ_FREE,
        ),
        "policyengine_us.reforms.tax_exempt.tax_exempt_reform.payroll_tax_exempt_income": HelperReview(
            digest="a017efc029591791be06922ff7f4dafb3d4f47ce324bd086ba8d318550ef95e7",
            reads=("tip_income", "fsla_overtime_premium"),
            rationale=(
                "Sums person tip_income and fsla_overtime_premium when the "
                "tax_exempt payroll-tax parameters exempt them."
            ),
        ),
        "policyengine_us.spm.clone_spm_system": HelperReview(
            digest="8d6955b9cefde5889496fe300204f62bda5a6e5d3813ef8d9de654c890f521e1",
            rationale=_READ_FREE,
        ),
        "policyengine_us.spm.masked_policyengine_amount": HelperReview(
            digest="9ed181def9984ed10aaf40879f62cd5585e296ec0f203b528608948301bdefc8",
            reads=("spm_unit_tenure_type", "county_fips"),
            rationale=(
                "Reads the SPM unit's tenure and, when the provider is "
                "county-based, the household county, for the selected units. "
                "It also reads spm_measurement_adults and "
                "spm_measurement_children, which spm-calculator defines at run "
                "time outside this source tree, so no receipt can name them."
            ),
        ),
        "policyengine_us.spm.validate_text_geography_input": HelperReview(
            digest="cfb83e34983f38f056f8ad32f7370fe34f3e0322fcfcac9c0c260c6c5cd42cb4",
            rationale=(
                "Pads numeric codes in the passed array to the width the passed name "
                "fixes, or raises on a value that is no such code. The name only "
                "selects the form; no variable is read."
            ),
        ),
        "policyengine_us.tools.general.earliest_input_year": HelperReview(
            digest="20bf73d19ef9bc496303bb03386d16eb5d780df079f2e06125cfb39b1df6b918",
            rationale=(
                "Scans which periods every supplied input covers, whatever "
                "the variable, leaving out the Social Security calculator "
                "records and COLA overrides. No one variable's value is read, "
                "so it adds no receipt; the IRMAA lookback that calls it reads "
                "its income variables directly."
            ),
        ),
        "policyengine_us.tools.general.filer_share": HelperReview(
            digest="132452887c967bfd4cbc9657407b9136891586d87a058a2d2d49baabe27eab2f",
            reads=("is_tax_unit_dependent",),
            rationale="Splits passed amounts among each tax unit's non-dependents.",
        ),
        "policyengine_us.tools.general.get_itemization_branch": HelperReview(
            digest="5c25a86371894bcebc5138f88a94d5f44cb0d004162696d0f8b0158781edf2cd",
            reads=(
                "claim_of_right_section_1341_eligible",
                "claim_of_right_credit_applies",
            ),
            rationale=(
                "Returns the branch that sets tax_unit_itemizes, and also "
                "claim_of_right_credit_applies when any tax unit qualifies under "
                "section 1341, so it reads both. The overrides are written, not "
                "read; the stored-value check on them only decides whether "
                "inherited values are dropped."
            ),
        ),
        "policyengine_us.tools.general.get_previous_threshold": HelperReview(
            digest="fe2deb6c514f6c48a131536270b29d254ccc18231a992510168f2acffd630c38",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.general.has_input_for_period": HelperReview(
            digest="026021ea7dba312a0803b808a2e6946493c50cda63925dc2fa01277ec8a8b040",
            arguments=((1, "variable"),),
            rationale="Tests whether the named variable was supplied for the period.",
        ),
        "policyengine_us.tools.general.has_input_or_carry_over": HelperReview(
            digest="668b1e4aa7f595adf4e4c33519771384cfbf5c99b11b522cc5ed765e39d8a8bc",
            arguments=((1, "variable"),),
            rationale=(
                "Tests whether the named variable was supplied for the period, or for "
                "an earlier one that Core carries forward."
            ),
        ),
        "policyengine_us.tools.general.in_state": HelperReview(
            digest="6e4def773609523032dec0787f2744955486cae5674b32fc7edaddb82266bd5a",
            reads=("state_code_str",),
            rationale="Builds a formula comparing state_code_str with a state.",
        ),
        "policyengine_us.tools.general.person_non_dep_add": HelperReview(
            digest="524378701c59f49193e0e871feec0fac306b30a4e996c1f787e7402c24874d36",
            arguments=((2, "variables"),),
            reads=("is_tax_unit_dependent",),
            rationale=(
                "Adds each listed person variable for each person, leaving out "
                "dependents' own amounts. include_dependents only names listed "
                "variables kept for dependents, so it names no further read."
            ),
        ),
        "policyengine_us.tools.general.person_share_of_tax_unit_amount": HelperReview(
            digest="a6c2f1203b13596e7104793c1acc43a1396e75c900aadd10080c76ea87ea23b3",
            arguments=((2, "tax_unit_variable"), (3, "person_variable")),
            reads=(
                "is_tax_unit_dependent",
                "is_tax_unit_head",
                "is_tax_unit_head_or_spouse",
            ),
            rationale=(
                "Reads the named tax-unit amount and person amounts, and "
                "attributes the amount to the head and spouse; with "
                "split_between_spouses it reads is_tax_unit_head_or_spouse."
            ),
        ),
        "policyengine_us.tools.general.reads_each_month": HelperReview(
            digest="ea32c7c5df4be8ad2f77f73efe86801e0a5434e6000e8f5be45c51fa1f377e56",
            rationale=(
                "Checks a passed variable's definition (its period, quantity type and "
                "formulas) for whether Core reads it month by month; reads no value."
            ),
        ),
        "policyengine_us.tools.general.reform_changed_variable": HelperReview(
            digest="6972e81ea2ae78e93fa1ce5cdee23529e654fa5d93ac970814d5f3698447aece",
            rationale=(
                "Compares the named variable's definition with the model's own "
                "declaration, as recorded when the system loaded, and reads its "
                "abolition parameter; reads no variable's value."
            ),
        ),
        "policyengine_us.tools.general.spouse": HelperReview(
            digest="fac41183a12c8e73a6ec7060ec38ff9c8031b4a4ca8d1fa690f4ed672a42436f",
            arguments=((2, "variable"),),
            rationale="Reads the named person variable for the marital-unit partner.",
        ),
        "policyengine_us.tools.general.sum_among_non_dependents": HelperReview(
            digest="d2f6ecaa8ca742a50fe93fe48b78d935fa43531526a9b13f9e01023357f4ebc3",
            arguments=((0, "variable"),),
            reads=("is_tax_unit_dependent",),
            rationale=(
                "Builds a formula summing the named person variable over "
                "non-dependents (tax_unit_non_dep_sum)."
            ),
        ),
        "policyengine_us.tools.general.sum_contained_tax_units": HelperReview(
            digest="6a2e6bd0ed3c76f01525c92571abd94655a8247589c46d08f179f7afe4eca722",
            arguments=((0, "var"),),
            reads=("is_tax_unit_head",),
            rationale=(
                "Sums the named tax-unit variable over the tax units whose "
                "heads the group contains."
            ),
        ),
        "policyengine_us.tools.general.tax_unit_non_dep_add": HelperReview(
            digest="d4c3a56e340a5442ac1864769979bf1f421cf8eb833f1a8caa35aba3e508a3ca",
            arguments=((2, "variables"),),
            reads=("is_tax_unit_dependent",),
            rationale=(
                "Adds each listed variable over the tax unit, leaving out "
                "dependents' person amounts. include_dependents only changes "
                "how a listed variable is summed, so it names no further read."
            ),
        ),
        "policyengine_us.tools.general.tax_unit_non_dep_sum": HelperReview(
            digest="69538fd4f1ceb072421c5dea5fbf0b595ac0e9ba6c5762cc42c9ab14ca3df9c3",
            arguments=((0, "var"),),
            reads=("is_tax_unit_dependent",),
            rationale="Sums the named person variable over non-dependents.",
        ),
        "policyengine_us.tools.geography.county_helpers.county_has_state_suffix": HelperReview(
            digest="85c7a06f4e739c20bb74f2d7a4cd8794b719ce8527f37f8c6097f0d00ff3fa6f",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.geography.county_helpers.county_str_by_fips": HelperReview(
            digest="5dd4b1a430a7fbd9cee56f5a86183b4081320be8adddf4df87090efea0e5785b",
            rationale=(
                "Maps county FIPS codes to county names from the county FIPS file, "
                "the packaged one unless the working directory has its own "
                "data/county_fips_2020.csv.gz; caches the result and reads no variable."
            ),
        ),
        "policyengine_us.tools.geography.county_helpers.load_county_fips_dataset": HelperReview(
            digest=("6aa0734d69ad2ae78207cb463166e4069942487061a70970784b28bff9c6ebb2"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.geography.county_helpers.map_county_string_to_enum": HelperReview(
            digest=("ac55be83f3c3e124e85c9383de959dd799c2854bd6d748d4444c35f7ea8e8401"),
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.local_sales_tax_geography.sales_tax_location": HelperReview(
            digest="3f402ef0af01b2aa597a1f114421f042e2eea48c26504e1cf8b0bf5788f1fe64",
            reads=(
                "state_code_str",
                "county_fips",
                "block_geoid",
                "county",
                "place_fips",
                "in_nyc",
                "in_yonkers",
            ),
            rationale=(
                "Locates each household for local sales tax from its state, county "
                "FIPS, block and place codes, and, where those leave the county or "
                "place unknown, from a supplied county, in_nyc or in_yonkers."
            ),
        ),
        "policyengine_us.tools.local_sales_tax_rates.locality_sales_tax_rates": HelperReview(
            digest="d208872dece196b533f66e34198b155a871aad07882b355e5e3ad2d3642de176",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.local_sales_tax_rates.state_general_sales_tax_rates": HelperReview(
            digest="b5649421e505852bb894d1c4c0e1201e92f6341a716f044de3c046b5fe4ef8fb",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.ltss_inputs.delete_non_input_periods_preserving_inputs": HelperReview(
            digest="fca08cb37d60916e8c32313082c3b95be7981ca91ded33ef9d9a7175f966fd34",
            rationale=(
                "Evicts derived cached periods from a passed holder while "
                "preserving explicit input arrays; reads no variable."
            ),
        ),
        "policyengine_us.tools.ltss_inputs.ltss_formula_returned_none": HelperReview(
            digest="97355089edca20c73cb1eac6d17f37d87b5941eb77cb013a7bd923c79997a700",
            rationale=(
                "Checks whether the passed holder's formula returned None for "
                "the period (falling back to probing that variable's own "
                "defined_for gate and formula); the caller already holds and "
                "reads that variable directly."
            ),
        ),
        "policyengine_us.tools.ltss_inputs.ltss_monthly_age_explicit_mask": HelperReview(
            digest="9597b471b42c36924e41e3ad035334349a47d44df6841bcd627ad4c4d86d28ba",
            reads=("medicaid_ltss_monthly_age_explicit_marker",),
            rationale=(
                "Returns the row-level explicit monthly_age input mask: the "
                "recorded medicaid_ltss_monthly_age_explicit_marker input if "
                "there is one, else holder metadata, else the marker's stored "
                "values. The passed holder is the caller's monthly_age."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs._is_reformed_in_tbs": HelperReview(
            digest="60e33417fabb69ad33652ca12a53bfcc17669b380f8a60dde881e0eb37335e0d",
            rationale=(
                "Compares the named variable's definition and abolition switch in the "
                "passed system with policyengine_us.system's unreformed one; reads no "
                "variable's value."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs._is_var_reformed": HelperReview(
            digest="6e6dff99bd55f811b9b064c07f695ba777443156cade16825f4780c466c98ace",
            rationale=(
                "Compares the named variable's definition and abolition switch in the "
                "passed system with policyengine_us.system's unreformed one; reads no "
                "variable's value."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs.compute_ltss_medicare_age": HelperReview(
            digest="ff3272f04e55cba6560dbdda8dacbc84eeee77e8abfb7c77365ed33da9bd6f5c",
            reads=_LTSS_AGE,
            rationale=(
                "Works out the age for Medicare Part A from the birth date, else from "
                "the supplied or calculated annual age, else from the passed age. It "
                "also reads birth_month and birth_day if the system defines them; "
                "policyengine-us does not, so no receipt can name them."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs.compute_ltss_month_age": HelperReview(
            digest="307ca4477e6d5587cec2ee15f641fd86a41a5b30a58ce3db077e0642f3d95d84",
            reads=(
                *_LTSS_AGE,
                "monthly_age",
                "medicaid_ltss_monthly_age_explicit_marker",
            ),
            rationale=(
                "Works out each person's age in the month from the birth date and the "
                "annual age, or from monthly_age where supplied, and which people "
                "supplied one. The markers show which rows of an input were entered."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs.compute_medicaid_ltss_gross_earned_effective64": HelperReview(
            digest="c9813ce8efc3d744869be13822a04703bbe12e51582f0750b7280dbe23667840",
            reads=(
                "medicaid_ltss_gross_earned_income",
                "medicaid_ltss_gross_earned_income_precision_residual",
                "medicaid_ltss_gross_earned_income_override",
                "medicaid_ltss_gross_earned_income_override_precision_residual",
                "medicaid_ltss_gross_earned_income_explicit_marker",
                "medicaid_ltss_reported_gross_earned_income",
                "medicaid_ltss_reported_gross_earned_income_precision_residual",
            ),
            rationale=(
                "Restores the cents of medicaid_ltss_gross_earned_income from its "
                "precision residuals, override, marker and reported amount. Only where "
                "a reform changes that variable does it also run the variable's own "
                "formula, adds, subtracts and defined_for, whose reads belong to that "
                "variable and cannot be named here."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs.ltss_is_abolished": HelperReview(
            digest="a8c80ff9673b6b3b551559f8a57a1459c0817bf4fbbc12524abe8d014158f409",
            rationale=(
                "Reads the passed variable's abolition switch from the passed "
                "parameters; reads no variable's value."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs.ltss_is_hospital_inpatient_at": HelperReview(
            digest="7c08630377dacc94cea68c32714a3bbfc0a809751540d0157d87171f4cc4c22d",
            reads=(
                "medicaid_ltss_is_hospital_inpatient",
                "medicaid_ltss_carry_forward_synth_bitmask",
                "state_code",
            ),
            rationale=(
                "Reads the hospital flag for the month, overlays inputs that span "
                "months on rows with no value of their own, and keeps an earlier flag "
                "only in New Jersey and Colorado. The bitmask, or else the raw "
                "situation, shows which rows were entered."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs.ltss_setting_at": HelperReview(
            digest="a639d93f845a307e61b8d6f927b4c508ee258c0858ec6380a9a2cfd98810e07f",
            reads=(
                "medicaid_ltss_setting",
                "medicaid_ltss_carry_forward_synth_bitmask",
            ),
            rationale=(
                "Reads the care setting for the month and overlays inputs that span "
                "months on rows with no value of their own. The raw situation, or else "
                "the bitmask, shows which rows were entered."
            ),
        ),
        "policyengine_us.tools.ltss_mn_inputs.receives_ssi_for_period": HelperReview(
            digest="fbd9348befab6456b9483451eee6586142df46fd9f4597771ffb0f7421aa258b",
            reads=("receives_ssi",),
            rationale=(
                "Reads receives_ssi only if it is supplied for the month or its year, "
                "or calculated, so an earlier month's input does not carry."
            ),
        ),
        "policyengine_us.tools.mt_separate_return.mt_allocate_dependent_exemptions": HelperReview(
            digest="af0cba2dc21ec08fc65c72e72625085f8a0e73c6e64f6a153ab69d3bc7b55b2b",
            reads=_MT_DEPENDENT_EXEMPTIONS,
            rationale=(
                "Allocates the dependent exemptions between the head's and "
                "spouse's columns of the passed income."
            ),
        ),
        "policyengine_us.tools.mt_separate_return.mt_capital_gains_tax": HelperReview(
            digest="dded334e4b8182cd92e53d6804f3a60eff8cdb45367245aae953357b42a89757",
            reads=_MT_CAPITAL_GAINS,
            rationale=(
                "Taxes each column's net long-term capital gain at the filing "
                "status's lower and higher capital gains rates."
            ),
        ),
        "policyengine_us.tools.mt_separate_return.mt_capital_gains_threshold": HelperReview(
            digest="b376784bc351e9828fc18389889c38a6943b936196c37e3d4bbe2f2c7337799d",
            reads=_MT_CAPITAL_GAINS,
            rationale=(
                "Finds the part of the lower capital gains band left after each "
                "column's ordinary income, by filing status."
            ),
        ),
        "policyengine_us.tools.mt_separate_return.mt_medical_deduction": HelperReview(
            digest="5542022186cd97199a320768c51e96b6271c8d0e23304b90dfff519bcc5bd3ac",
            reads=(
                "mt_agi_indiv",
                "mt_eligible_medical_insurance_premiums",
                "mt_eligible_long_term_care_insurance_premiums",
                "is_tax_unit_head_or_spouse",
            ),
            rationale=(
                "Floors the passed line 1a expenses at 7.5% of each column's AGI "
                "and adds the medical (and, 2021-2023, long-term care) premiums."
            ),
        ),
        "policyengine_us.tools.mt_separate_return.mt_medical_floor_room": HelperReview(
            digest="0eed71a61db099b67427e90cb36f85c983b1936a8789acc9c50c28a15c43219d",
            reads=(
                "is_tax_unit_head_or_spouse",
                "other_medical_expenses",
                "mt_eligible_medical_insurance_premiums",
                "mt_agi_indiv",
            ),
            rationale=(
                "Measures how far each column's medical expenses (and, from 2024, "
                "premiums) sit below its 7.5% AGI floor."
            ),
        ),
        "policyengine_us.tools.mt_separate_return.mt_regular_tax": HelperReview(
            digest="90b2f4390479963e7c017bb23b1ab43a577f2201709c8f677f719611767f5e2e",
            reads=_MT_CAPITAL_GAINS,
            rationale=(
                "Applies the filing status's rate schedule to the passed taxable "
                "income, less net long-term capital gains while those are taxed "
                "apart."
            ),
        ),
        "policyengine_us.tools.mt_separate_return.mt_separate_tax_before_refundable_credits": HelperReview(
            digest="3f009d58826ee48e49da90d27fa241bf41970f1a7ba1e07d5e727ae85992f8c7",
            reads=(
                "mt_agi_indiv",
                "mt_personal_exemptions_indiv",
                "mt_non_refundable_credits",
                "is_tax_unit_head_or_spouse",
                *_MT_DEPENDENT_EXEMPTIONS,
                *_MT_CAPITAL_GAINS,
            ),
            rationale=(
                "Computes the couple's combined separate-column tax for the passed "
                "deductions: AGI less exemptions, the dependent exemption split, "
                "the rate schedule, capital gains tax and non-refundable credits."
            ),
        ),
        "policyengine_us.tools.ny_ccap.ny_ccap_monthly_rate": HelperReview(
            digest="8f8bc2d232f9619030c005e086e4ad341b61eea120cfdabb505fcd0db38eed9c",
            reads=(
                "ny_ccap_duration_of_care",
                "childcare_hours_per_day",
                "childcare_days_per_week",
            ),
            rationale=(
                "Prices a month of care from the passed weekly, daily and part-day "
                "rates by the child's duration of care, hours and days."
            ),
        ),
        "policyengine_us.tools.part_d_lis_payment_inputs.payment_allocation": HelperReview(
            digest="00b79cedff57e78a30a10a5e16b231d09d17a0119aff5f7be813cfeb0b7eacab",
            reads_by_argument=(
                (
                    2,
                    "payment_name",
                    (
                        ("msp", ("msp", "msp_payment_was_allocated")),
                        ("ssi", ("ssi", "ssi_payment_was_allocated")),
                    ),
                ),
            ),
            rationale=(
                "Finds the branch that stores the payment for the month and returns "
                "that branch's marker for an amount spread from an annual input, unless "
                "the marker is abolished. It writes one entry to Core's store history, "
                "so that a later marker counts as a read; it changes no value."
            ),
        ),
        "policyengine_us.tools.period_branch.drop_inherited_values": HelperReview(
            digest="7e9d081792f54f60217b30fc862b4f4297b31a17b975553c8baa1ecf9f8480de",
            rationale="Deletes a branch's calculated arrays; reads no value.",
        ),
        "policyengine_us.tools.period_branch.drop_recomputed_values": HelperReview(
            digest="957928d7d6be2c955796f860f718c2af563051de803c46866b7f2e194878a14a",
            rationale=(
                "Deletes a branch's values of the formula variables whose names "
                "contain a passed part, keeping supplied values of the names in "
                "preserve_inputs; reads no value. The stored-input check on those "
                "names only decides which values are dropped."
            ),
        ),
        "policyengine_us.tools.period_branch.get_branch_for_period": HelperReview(
            digest="f7a1257a08da4a342ec716885b548e3fdc82e67e5cf8691ead78d3a2b9ddd0d3",
            rationale=(
                "Returns a per-period branch with no overrides; the caller's "
                "reads on it are recorded at the caller."
            ),
        ),
        "policyengine_us.tools.period_branch.get_override_branch": HelperReview(
            digest="4102f158e273a98d3401bbc78b67cd170a1fd0a7e089a2fdd329fe363f193886",
            rationale=(
                "Returns a branch with the passed inputs set. Overrides are "
                "written, not read; the stored-value check on them only "
                "decides whether inherited values are dropped. A new branch "
                "whose setup fails is removed and emptied."
            ),
        ),
        "policyengine_us.tools.period_branch.has_input": HelperReview(
            digest="a71c921e175fa96284890198d0fbb5f42c1b55a5ae9234c501a66fa749e7a895",
            arguments=((1, "variable"),),
            rationale="Tests whether the named variable was supplied for the period.",
        ),
        "policyengine_us.tools.period_branch.open_temporarily": HelperReview(
            digest="3022c5c9ef4461943f21e011b95b88ed9a6cb1887cc6b2b4c29bbaae69726e94",
            rationale=(
                "Gives the branch that the passed function makes for one with "
                "block, then removes and empties it, and puts back a branch "
                "already held under the name. It names no variable; the passed "
                "function's reads and the block's reads are recorded at the "
                "caller."
            ),
        ),
        "policyengine_us.tools.period_branch.released": HelperReview(
            digest="04e2707f46ea7196969556d9551a7f34cc9e6ea5b82ab3244b7111a4819ca673",
            rationale=(
                "Enters the passed context manager, which gives a branch, and "
                "empties that branch when the with block ends; reads no value."
            ),
        ),
        "policyengine_us.tools.period_branch.setting_up_branch": HelperReview(
            digest="e41a6a246044c59ed6fbb4a5086ff718db16312491c6edc85db61e67cfaa8506",
            rationale=(
                "Opens a branch for the with block that sets it up, and removes "
                "and empties it if the block raises; reads no value."
            ),
        ),
        "policyengine_us.tools.period_branch.temporary_override_branch": HelperReview(
            digest="afbb6851102553f6ed02ee874cb0e6bc71fde0565f5b3cb9102c1d814a5bb327",
            rationale=(
                "Gives get_override_branch's branch for one with block, then "
                "removes and empties it. Overrides are written, not read; the "
                "caller's reads on the branch are recorded at the caller."
            ),
        ),
        "policyengine_us.tools.pinned_tbs.get_2020_irc_tbs": HelperReview(
            digest="a129ec48d9486efa296e17b738e53e19af8ac0943b87ff9f9161cf6592d96b52",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.pinned_tbs.get_pre_arpa_eitc_tbs": HelperReview(
            digest="d85600a4fa0dae8ad4552e83c5fb9fbe98e1a0afa261e491ebd1158d2240964b",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.pinned_tbs.get_pre_tcja_ctc_tbs": HelperReview(
            digest="644866170c3ed9dc01690b60d10a53f93a88f6c422a67c57c118f5e4a89eb1b8",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.section_911.elects_section_911_exclusion": HelperReview(
            digest=("8a0e9554535a5a1f759d984793359a38479a4488e0d876227443c31e8f707045"),
            reads=_SECTION_911_ELECTION,
            rationale=(
                "Tests the section 911 aggregates, the Form 2555 gross exclusion "
                "and every Form 2555 leaf for a positive amount."
            ),
        ),
        "policyengine_us.tools.section_911.excludes_amount_under_section_911": HelperReview(
            digest="d611391fafa3ac7d84a51640fb58fc70151ad13d31b00826d7e4361d253670c8",
            reads=_SECTION_911_ELECTION,
            rationale=(
                "Tests the Form 2555 gross exclusion and, when any leaf was "
                "supplied, the exclusion leaves, else the legacy section 911 "
                "aggregates, for a positive amount."
            ),
        ),
        "policyengine_us.tools.section_911.has_section_911_leaf_inputs": HelperReview(
            digest=("cd9018c420a718e3f4fed001a4611d66af4ade8aeac8cee169b2d108ff1db9f8"),
            reads=_SECTION_911_LEAVES,
            rationale="Tests whether any Form 2555 leaf was supplied.",
        ),
        "policyengine_us.tools.section_911.section_911_gross_exclusion": HelperReview(
            digest=("6f203a5f296db8900707a89bac362c3603c4375228868bc83aed3283c7e2e43b"),
            reads=(
                "foreign_earned_income_exclusion_gross",
                "foreign_earned_income_exclusion",
                *_SECTION_911_LEAVES,
            ),
            rationale=(
                "Reads the Form 2555 gross exclusion when any leaf was "
                "supplied, else the legacy aggregate."
            ),
        ),
        "policyengine_us.tools.social_security.data_year_projection.check_data_year_only_projected": HelperReview(
            digest="258d1a4813ad0ee9c1a569e45fbb0ca7a60e994e1ccaac48fb2c3849cb07bf0a",
            reads=_ss("retirement", "data_year_reported", "reported"),
            rationale=(
                "Raises if a record with a data-year amount that the projection does "
                "not pay has no reported amount for the year."
            ),
        ),
        "policyengine_us.tools.social_security.data_year_projection.check_switch_off_inputs": HelperReview(
            digest="e89ee7fb5b9485380ab76115274fc7c1570da86368efdca61d0bbf49ac835348",
            reads=(
                *_DATA_YEAR_INPUTS,
                *_CALENDAR_INPUTS,
                *_ss("retirement", "reported"),
            ),
            rationale=(
                "Checks the data-year inputs with the projection off: raises on a wrong "
                "shape, a missing data year, an amount with no reported amount beside "
                "it, or any supplied birth_year or Social Security date input. The "
                "tests for supplied inputs are recorded in Core's store history."
            ),
        ),
        "policyengine_us.tools.social_security.data_year_projection.grow_from_data_year": HelperReview(
            digest="dd62feb2f481daef409dff946232e213c862037fd8001834ba8930b792434ef1",
            reads=_PROJECTION_BASIS,
            rationale=(
                "Grows each retirement amount that projection_basis selects by the "
                "average retired-worker benefit. It opens the two average-benefit "
                "parameter files to see which years they publish."
            ),
        ),
        "policyengine_us.tools.social_security.data_year_projection.project_reported_retirement": HelperReview(
            digest="af21217b44609830a42e8060428c8ef70778c37ae8d019374acd0ecc85c56a30",
            reads=_PROJECTION_BASIS,
            rationale=(
                "Projects the records that projection_basis selects from their "
                "data-year amount and ages, by the PIA formula, COLA and claiming "
                "parameters."
            ),
        ),
        "policyengine_us.tools.social_security.data_year_projection.projection_basis": HelperReview(
            digest="625fbe78d922fcd21629fcc2bf8697c94ab173658f764e0f976d3699736b1878",
            reads=_PROJECTION_BASIS,
            rationale=(
                "Selects the records to project or grow from the data-year inputs, age, "
                "reweighting marker and each component's reported amount and source, "
                "and raises when any of the inputs it rules out is supplied. The tests "
                "for supplied inputs are recorded in Core's store history."
            ),
        ),
        "policyengine_us.tools.social_security.earnings.highest_earnings": HelperReview(
            digest="d6dd276333c0bcbe3ce750a96dbc09ec634445915ad2223824c0acec764109d7",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.social_security.earnings.index_covered_earnings": HelperReview(
            digest="9a119ba9a58a6bf7b205ecd31abbdfdd77be56241b6f0df6474b5d864c91fa36",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.social_security.engine.calculator_output": HelperReview(
            digest="7070a8fb5ddafbddd2b5ab51c9a577dcca4a09d02b77449f2c20a0c0a343b19c",
            reads=(
                "ss_calculator_source",
                "ss_calculator_cola_override",
                *_CALCULATOR_RECORD,
                *_CALCULATOR_SURVIVOR_BASIS,
                *_CALCULATOR_PAYMENT,
                *_ss("retirement", "cola_withheld", "cola_override"),
                *_ss("survivors", "cola_withheld", "cola_override"),
                "social_security_cola_means_test_withheld",
            ),
            rationale=(
                "Runs the supplied-record benefit calculator for each person whose "
                "ss_calculator_source is set: it reads the ss_calculator record, "
                "survivor basis, earnings and COLA inputs, and, while the COLA "
                "means test applies, the retirement or survivors COLA override "
                "and withholding and the tax unit's means-test decision. The "
                "output argument only selects which result is returned."
            ),
        ),
        "policyengine_us.tools.social_security.means_test.component_withholding": HelperReview(
            digest="24041f9a9e03cd4b1f3d67e42c38c559d205f0fe493ff76d489afb1e5a535fc5",
            reads_by_argument=(
                (
                    3,
                    "component",
                    tuple(
                        (component, _means_test_reads(component))
                        for component in _SS_COMPONENTS
                    ),
                ),
            ),
            rationale=(
                "Decides whether one component's COLA is withheld: its legacy "
                "withheld input when the means test is off, else its override, "
                "eligibility and first-receipt dates (from the ss_calculator "
                "record for retirement and survivors) and the tax unit's "
                "means-test decision."
            ),
        ),
        "policyengine_us.tools.social_security.means_test.tax_unit_withholding": HelperReview(
            digest="17a4f12e75e9d447d144702cf15c6c4e0ff920036d1e50879f7233ad766d2ddd",
            reads=("social_security_cola_means_test_magi", "filing_status"),
            rationale=(
                "Compares the prior year's means-test MAGI with the indexed "
                "threshold for the prior year's filing status."
            ),
        ),
        "policyengine_us.tools.social_security.population.reported_pia_ratio_output": HelperReview(
            digest="9a29a69ba04a1f7f8d0233c30685630b19b7ddcb9cdf96437f0b3fa2e548172d",
            reads_by_argument=(
                (
                    3,
                    "component",
                    tuple(
                        (component, _pia_ratio_reads(component))
                        for component in _SS_COMPONENTS
                    ),
                ),
            ),
            rationale=(
                "Infers a component's PIA ratio and diagnostics from its reported "
                "amount, source, worker links and entitlement dates, with age and "
                "birth year; retirement also reads the other components' amounts, "
                "claim age and birth date, survivors and dependents the worker "
                "benefit ratio, and survivors the ss_calculator survivor basis. "
                "rows, an array, limits which records it infers and names no "
                "further read."
            ),
        ),
        "policyengine_us.tools.social_security.stage1_gate.projection_on": HelperReview(
            digest="c7fe8b73dd0b1732aebfdb26a86d2ed26749308d1b194635d7e3cc202cc16c62",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.social_security.stage1_gate.stores_data_year_input": HelperReview(
            digest="c8dded4dcca75d20f1b504e0a8d13bf98e8c1645092b145afa57cc97005f01e1",
            reads=_DATA_YEAR_INPUTS,
            rationale=(
                "Tests whether any data-year input was supplied for any period."
            ),
        ),
        "policyengine_us.tools.social_security_benefit_levers.benefit_with_levers": HelperReview(
            digest="906571921d3bf9ab444c04df8448e44b516948d7ad595a7532a1faf6569bc691",
            reads=("social_security_across_the_board_factor",),
            reads_by_argument=(
                (
                    2,
                    "component",
                    tuple(
                        (component, _lever_reads(component))
                        for component in _SS_COMPONENTS
                    ),
                ),
            ),
            rationale=(
                "Multiplies a component's base by its COLA, PIA-ratio, across-the-board "
                "and payable-share factors where its source is reported. "
                "adjust_pia_ratio is the caller's own function, whose reads are the "
                "caller's."
            ),
        ),
        "policyengine_us.tools.social_security_benefit_levers.cola_events": HelperReview(
            digest="66dc8e420d308b9ad1a07c020679246bf1f6c42f105863e6fcb9ce8c3932568c",
            rationale=_READ_FREE,
        ),
        "policyengine_us.tools.social_security_benefit_levers.government_pension_offsets": HelperReview(
            digest="f6f6b6478a980a00baf6c0f3439581f4eacffa271677aa7260b8a25ad5fb18ff",
            reads=(
                "ss_gpo_amount",
                *_lever_reads("dependents"),
                *_ss("dependents", "entitlement_year", "entitlement_month"),
                *_lever_reads("survivors"),
                *_ss("survivors", "entitlement_year", "entitlement_month"),
            ),
            rationale=(
                "Splits the Government Pension Offset between the dependents and "
                "survivors benefits after levers, by the months each is payable. It "
                "reads only ss_gpo_amount when no one has an offset."
            ),
        ),
        "policyengine_us.tools.social_security_benefit_levers.reported_joint_cola_factor": HelperReview(
            digest="b96cd5bf79e7fcc5aa34783352af3a509309d599faf11097f62c443fa5314a04",
            reads_by_argument=(
                (
                    3,
                    "component",
                    tuple(
                        (component, _joint_cola_reads(component))
                        for component in _SS_COMPONENTS
                    ),
                ),
            ),
            rationale=(
                "Builds a reported component's COLA factor from its source, first "
                "COLA and entitlement dates, worker links and age, its withheld "
                "COLAs, and, once the means test has applied, the means-test "
                "withholding inputs."
            ),
        ),
        "policyengine_us.tools.social_security_benefit_levers.selected_reported_benefit": HelperReview(
            digest="f8b073a574f0977c35adb6d2a12e4375defbd0b537e3aea920664888dc21786b",
            reads_by_argument=(
                (
                    2,
                    "component",
                    tuple(
                        (component, _selected_benefit_reads(component))
                        for component in _SS_COMPONENTS
                    ),
                ),
            ),
            rationale=(
                "Returns a component's reported amount, or for a calculated "
                "retirement or survivors source the calculator's amount."
            ),
        ),
        "policyengine_us.tools.social_security_inputs.holds_dataset_inputs": HelperReview(
            digest="88aba4ede891fea47185d00ddc2661b0e79d320bd1b62c9c20542242fd963c62",
            rationale=(
                "Tests two attributes of the passed simulation for whether its inputs "
                "came from a dataset; reads no variable."
            ),
        ),
        "policyengine_us.tools.state_eitc_helpers.calculate_eitc_demographic_eligibility": HelperReview(
            digest="b7220992479dca5cf79b5f96727f2ac24ec34e9e1c47561055e267944af78c09",
            reads=(
                "age",
                "is_full_time_student",
                "is_tax_unit_dependent",
                "head_or_spouse_is_dependent_elsewhere_without_filing_exception",
            ),
            reads_when_omitted=((3, "child_count", ("eitc_child_count",)),),
            rationale=(
                "Applies the EITC child-count test and, without a child, the age "
                "test to the filer and spouse and the bar on a filer who is "
                "another taxpayer's dependent."
            ),
        ),
        "policyengine_us.tools.state_eitc_helpers.calculate_eitc_like_amount": HelperReview(
            digest="7d5e0aaf33a0b3425c4c0199bef1a3067d3d83044e35c93f0d6ea7465de838a9",
            reads=(
                "takes_up_eitc",
                "eitc_earned_income",
                "adjusted_gross_income",
                "tax_unit_is_joint",
                "filing_status",
                *_EITC_SEPARATION,
                *_EITC_FILING,
                *_SECTION_911_ELECTION,
            ),
            reads_when_omitted=(
                (
                    8,
                    "investment_income_eligible",
                    ("eitc_relevant_investment_income",),
                ),
            ),
            rationale=(
                "Computes a federal-style EITC: earnings and AGI phase-in "
                "and phase-out, the filing, filing-status (with the separated "
                "spouse exception), take-up and section 911 tests."
            ),
        ),
        "policyengine_us.tools.state_eitc_helpers.calculate_eitc_max_agi_limit": HelperReview(
            digest=("dcc6efa060f8b7d0f61f1785225cceb7e425b1137bce1e8a518441c189c86ff1"),
            reads=("tax_unit_is_joint",),
            rationale="Computes the EITC phase-out end, with the joint bonus.",
        ),
        "policyengine_us.tools.state_eitc_helpers.eitc_filing_requirement_met": HelperReview(
            digest=("ecb333c8100d731e0a1d3c60ca43ae8e14dfdf52a9a0590f50add285ae7d2d84"),
            reads=_EITC_FILING,
            rationale="Mirrors the federal EITC filing condition.",
        ),
        "policyengine_us.tools.state_eitc_helpers.eitc_filing_status_eligible": HelperReview(
            digest="490028b6333667c4c54581167ac6ee8b9c0bad105276c0fde88e477c5e37a191",
            reads=("filing_status", *_EITC_SEPARATION),
            rationale=(
                "Applies the EITC separate-filer rule and, where the switch allows "
                "it, the separated spouse exception."
            ),
        ),
        "policyengine_us.tools.state_eitc_helpers.eitc_section_911_eligible": HelperReview(
            digest=("b337a12bc8b9942106b68e5aa264d6926ad03f8e7067f6e8d0e06999406f977b"),
            reads=_SECTION_911_ELECTION,
            rationale="Negates the section 911 election test.",
        ),
        "policyengine_us.tools.state_eitc_helpers.has_eitc_qualifying_child": HelperReview(
            digest="504c6f490b4e3df2d804c62ec4221819f56ffe7d574b1ab0644a6c35dce97c6e",
            reads=("eitc_child_count", "is_eitc_qualifying_child"),
            rationale=(
                "Tests for a positive EITC child count or any member who is a "
                "qualifying child."
            ),
        ),
        "policyengine_us.tools.tob.income_tax_with_social_security_override": HelperReview(
            digest="fe057fecd4ef294475f3163c4676806efe6b15430c88c114c57f016cf0fd6d41",
            reads=("income_tax_chapter_1",),
            rationale=(
                "Reads chapter 1 income tax on a short-lived branch where taxable "
                "Social Security is neutralized or replaced by the passed array, "
                "which it writes, not reads."
            ),
        ),
        "policyengine_us.tools.unemployment_compensation_inputs.validate_start_month": HelperReview(
            digest="2b266b9b6b5ffcba718062916eb64db42d96148fdc640ddb3bf488f3895ccc86",
            rationale=_READ_FREE,
        ),
    }
)

__all__ = ["POLICYENGINE_US_HELPER_REVIEWS", "HelperReview"]
