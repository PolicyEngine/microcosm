"""Shared US critical-target requirements for building and publishing.

The US release builder and the publication contract are two independent gates
over the same calibration diagnostics. Keeping their requirement values in
one dependency-light module makes it impossible for a release build to pass a
weaker hand-copied register than the publisher later enforces (microcosm#462).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR",
    "US_CRITICAL_DEDUCTION_MAX_ABS_RELATIVE_ERROR",
    "US_CRITICAL_TARGET_FIT_REQUIREMENTS",
    "US_CRITICAL_TARGET_IMPROVEMENT_MAX_ABS_RELATIVE_ERROR",
    "US_EXACT_CRITICAL_TARGET_FIT_REQUIREMENTS",
    "US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS",
    "US_SOI_TABLE_1_4_NATIONAL_DOLLAR_FIT_REQUIREMENT",
    "USCriticalTargetFitRequirement",
    "is_congressional_district_target",
]


@dataclass(frozen=True)
class USCriticalTargetFitRequirement:
    """One shared critical-target row class and its publication tolerance.

    ``excluded_names`` are rows the selectors would match that another
    requirement holds instead, with a bound of its own. A requirement with
    ``required`` false passes a release that has no row it matches; the
    publication contract fails a release that has no row of a required one.
    """

    requirement_id: str
    label: str
    max_abs_relative_error: float
    names: tuple[str, ...] = ()
    families: tuple[str, ...] = ()
    target_roles: tuple[str, ...] = ()
    name_substrings: tuple[str, ...] = ()
    name_suffixes: tuple[str, ...] = ()
    allow_incumbent_improvement: bool = True
    excluded_names: tuple[str, ...] = ()
    required: bool = True

    def matches(self, *, name: str, family: str = "", target_role: str = "") -> bool:
        """Return whether a diagnostic row belongs to this requirement.

        Exact names, name patterns, and the family/role pair are alternative
        selectors. Pattern fields are conjunctive across fields and
        disjunctive within a field. A name in ``excluded_names`` never matches.
        """
        if name in self.excluded_names:
            return False
        exact_match = name in self.names
        has_name_pattern = bool(self.name_substrings or self.name_suffixes)
        pattern_match = (
            has_name_pattern
            and (
                not self.name_substrings
                or any(part in name for part in self.name_substrings)
            )
            and (
                not self.name_suffixes
                or any(name.endswith(suffix) for suffix in self.name_suffixes)
            )
        )
        semantic_match = (
            bool(self.families and self.target_roles)
            and family in self.families
            and target_role in self.target_roles
        )
        return exact_match or pattern_match or semantic_match


def is_congressional_district_target(
    name: object,
    metadata: Mapping | None,
) -> bool:
    """Return whether any shared evidence identifies a US CD target."""
    metadata = metadata if isinstance(metadata, Mapping) else {}
    return (
        str(metadata.get("ledger_layout_groupby_dimension") or "")
        == "irs_soi.congressional_district"
        or ".congressional_district_"
        in str(metadata.get("ledger_source_record_id") or "")
        or str(metadata.get("ledger_geography_level") or "") == "congressional_district"
        or str(metadata.get("geography_scope") or "") == "congressional_district"
        or bool(metadata.get("congressional_district_geoid"))
        or ".congressional_district_" in str(name or "")
    )


US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR = 0.15
US_CRITICAL_DEDUCTION_MAX_ABS_RELATIVE_ERROR = 0.15
US_CRITICAL_TARGET_IMPROVEMENT_MAX_ABS_RELATIVE_ERROR = 0.25

#: A Historic Table 2 row is named in both of its tax years: tax year 2022, the
#: file of the releases before microcosm#1760, and tax year 2023, the file of
#: the feed since. A release carries one of them. Where a newer national table
#: now holds the level of a row that a requirement names (microcosm#1760: the
#: national-to-state pairs of decision 2, and fix 3), that row binds no target,
#: so the requirement also names the newer table's row. It keeps the old
#: names, so the releases published before still pass.
US_EXACT_CRITICAL_TARGET_FIT_REQUIREMENTS = (
    USCriticalTargetFitRequirement(
        requirement_id="federal_income_tax_amount",
        label="federal income tax after nonrefundable credits (Form 1040 line 22)",
        max_abs_relative_error=0.05,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024",
            "irs_soi.ty2023.historic_table_2.us.all.income_tax_liability_amount@2024",
        ),
        families=("irs_soi",),
        target_roles=("federal_income_tax_total",),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="income_tax_liability_returns",
        label="income tax liability returns",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_returns@2024",
            "irs_soi.ty2023.historic_table_2.us.all.income_tax_liability_returns@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="social_security_benefits",
        label="Social Security benefits",
        max_abs_relative_error=0.05,
        names=(
            "ssa_supplement.cy2024.oasdi_ssi_payments."
            "social_security_benefits.payment_amount@2024",
        ),
        families=("ssa",),
        target_roles=("social_security_total",),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="ctc_amount",
        label="Child Tax Credit amount",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all.ctc_amount@2024",
            "irs_soi.ty2023.historic_table_2.us.all.ctc_amount@2024",
        ),
        families=("irs_soi",),
        target_roles=("ctc_total",),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="ctc_claims",
        label="Child Tax Credit claims",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all.ctc_claims@2024",
            "irs_soi.ty2023.historic_table_2.us.all.ctc_claims@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="actc_amount",
        label="Additional Child Tax Credit amount",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all.actc_amount@2024",
            "irs_soi.ty2023.historic_table_2.us.all.actc_amount@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="actc_claims",
        label="Additional Child Tax Credit claims",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all.actc_claims@2024",
            "irs_soi.ty2023.historic_table_2.us.all.actc_claims@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="eitc_amount",
        label="Earned Income Tax Credit amount",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_amount@2024",
            # Fix 3 of microcosm#1760: Table 2.5 holds the national level, and
            # the partial-year filing-season rows bind no target.
            "irs_soi.ty2023.table_2_5.eitc_all_returns.total."
            "total_earned_income_credit_amount@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="eitc_claims",
        label="Earned Income Tax Credit claims",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_returns@2024",
            "irs_soi.ty2023.table_2_5.eitc_all_returns.total."
            "total_earned_income_credit_returns@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="premium_tax_credit_amount",
        label="Premium Tax Credit amount",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        # Decision d3800 / microcosm#168/#232: new 2024 builds target CMS 2024
        # OEP annualized APTC outlays ($127.04B) instead of stale TY2022 IRS
        # SOI PTC ($53.9B -> $60.4B AGI-aged); the legacy TY2022 SOI name stays
        # listed so previously published releases still pass their contract.
        names=(
            "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays@2024",
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount@2024",
            "irs_soi.ty2023.historic_table_2.us.all.premium_tax_credit_amount@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="premium_tax_credit_returns",
        label="Premium Tax Credit returns",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        # Decision d3800 / microcosm#168/#232: new 2024 builds target CMS 2024
        # OEP APTC recipients (19.74M people) instead of stale TY2022 IRS SOI
        # PTC returns (7.84M); keep the legacy requirement_id, label, and TY2022
        # SOI name so existing release contracts stay intact.
        names=(
            "cms_aca.oep2024.state_marketplace.us.aptc_recipients@2024",
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns@2024",
            "irs_soi.ty2023.historic_table_2.us.all.premium_tax_credit_returns@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="taxable_social_security_amount",
        label="taxable Social Security amount",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all."
            "taxable_social_security_amount@2024",
            "irs_soi.ty2023.historic_table_2.us.all."
            "taxable_social_security_amount@2024",
            # Decision 2 of microcosm#1760 (microcosm#1791): Table 1.4 holds
            # the national level, and the Historic Table 2 US row binds no
            # target.
            "irs_soi.ty2023.table_1_4.all.taxable_social_security_amount@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="taxable_social_security_returns",
        label="taxable Social Security returns",
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all."
            "taxable_social_security_returns@2024",
            "irs_soi.ty2023.historic_table_2.us.all."
            "taxable_social_security_returns@2024",
            "irs_soi.ty2023.table_1_4.all.taxable_social_security_returns@2024",
        ),
    ),
    USCriticalTargetFitRequirement(
        requirement_id="itemized_deduction_amount",
        label="itemized deduction amount",
        max_abs_relative_error=US_CRITICAL_DEDUCTION_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all.itemized_deductions_amount@2024",
            "irs_soi.ty2023.historic_table_2.us.all.itemized_deductions_amount@2024",
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "total_itemized_deductions_amount@2024",
        ),
        families=("irs_soi",),
        target_roles=("itemized_deduction_total",),
        allow_incumbent_improvement=False,
    ),
    USCriticalTargetFitRequirement(
        requirement_id="salt_deduction_amount",
        label="state and local tax deduction amount",
        max_abs_relative_error=0.10,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all."
            "limited_state_local_taxes_amount@2024",
            "irs_soi.ty2023.historic_table_2.us.all."
            "limited_state_local_taxes_amount@2024",
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "limited_state_local_taxes_amount@2024",
        ),
        families=("irs_soi",),
        target_roles=("salt_deduction_total",),
        allow_incumbent_improvement=False,
    ),
    USCriticalTargetFitRequirement(
        requirement_id="medical_expense_deduction_amount",
        label="medical expense deduction amount",
        # 2026-07-22 adjudication (Max): the N release does not hold on this
        # row. Build N's truthful capital-gains/interest target moves
        # (microcosm#462, #488) re-equilibrated the solve and pushed medical
        # from certified M's +4.4% to +20.8%, stable across a 2x-epoch run.
        # Post-publish decomposition (microcosm#462, 2026-07-22): the national
        # overshoot ($18.68B) is the six states' excess ($18.80B, within
        # 0.7%) — AR/DC/NV/NY/TN/UT; returns fit everywhere except UT
        # (+146%), amounts blow out; all six amount rows sit past the loss
        # cap. A support defect, not a loss-priority problem, and the
        # owner doctrine (microcosm#492) forbids per-target loss knobs.
        # Relaxed to the established 0.25 broad-fit bound; restore
        # US_CRITICAL_DEDUCTION_MAX_ABS_RELATIVE_ERROR once the six-state
        # carriers are fixed (owners microcosm#481/#487) and a run holds 0.15
        # on truthful support.
        max_abs_relative_error=0.25,
        names=(
            "irs_soi.ty2022.historic_table_2.us.all.medical_dental_expense_amount@2024",
            "irs_soi.ty2023.historic_table_2.us.all.medical_dental_expense_amount@2024",
        ),
        families=("irs_soi",),
        target_roles=("medical_expense_deduction_total",),
        allow_incumbent_improvement=False,
    ),
    USCriticalTargetFitRequirement(
        requirement_id="home_mortgage_interest_amount",
        label="home mortgage interest deduction amount",
        # 2026-07-23 (microcosm#511 forensics): certified O-1 shipped this row
        # at +29.5% with no gate in its way because mortgage was never
        # registered. The +29.5% was two stacked concept gaps: the target
        # column summed gross home_mortgage_interest (rebound to the
        # engine-capped deductible concept in the same change as this entry),
        # and the donor column carries the E19200 total-interest lineage
        # (microcosm#515). The capped column measured +15.0% at O-1 final
        # weights while the solve was still fighting the gross column, and
        # ~+6.9% once the donor concept scale is removed. Interim 0.20
        # catches the shipped +29.5% class with margin for solve variance;
        # ratchet to US_CRITICAL_DEDUCTION_MAX_ABS_RELATIVE_ERROR once
        # microcosm#515 lands and a run holds 0.15.
        max_abs_relative_error=0.20,
        names=(
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "home_mortgage_interest_amount@2024",
        ),
        allow_incumbent_improvement=False,
    ),
    USCriticalTargetFitRequirement(
        requirement_id="home_mortgage_interest_returns",
        label="home mortgage interest deduction returns",
        # Paired count row for the amount entry above (O-1 landed +2.45%).
        max_abs_relative_error=US_CRITICAL_CREDIT_MAX_ABS_RELATIVE_ERROR,
        names=(
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "home_mortgage_interest_returns@2024",
        ),
        allow_incumbent_improvement=False,
    ),
    USCriticalTargetFitRequirement(
        requirement_id="rental_royalty_income_amount",
        label="rental and royalty income less loss",
        # microcosm#2254: three national files passed every check with 2.6 to
        # 3.1 times this row's target. No escape for a file that improves on
        # its incumbent, because the incumbent may be one of them.
        #
        # It names the tax year 2023 row only, so it doesn't reach back to the
        # releases that carry the tax year 2022 row. One release published
        # before this entry, f50bd5d-36d85b031e01, carries the 2023 row at 3.1
        # times its target, and it fails if it is validated again. The entry
        # isn't required, so the publication contract passes a release without
        # the row. The builder's gate still fails a national build without it.
        max_abs_relative_error=0.25,
        names=(
            "irs_soi.ty2023.historic_table_2.us.all.rental_royalty_income_amount@2024",
        ),
        allow_incumbent_improvement=False,
        required=False,
    ),
)

#: Table 1.4 dollar rows that the frame cannot yet fit within the blanket's
#: 0.25, each with a wider bound of its own until its tracked fix lands. The
#: blanket below excludes these names, so each row has exactly one bound. An
#: entry is a ruling, and it names the issue whose fix removes it. An entry is
#: not required, because releases published before the row was a target do
#: not have it.
US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS = (
    USCriticalTargetFitRequirement(
        requirement_id="soi_table_1_4_partnership_net_loss_amount_interim",
        label="SOI Pub 1304 Table 1.4 partnership net loss amount (interim bound)",
        # microcosm#2118 (ruling of 15 December 2026, microcosm#2088): the
        # frame has too little partnership loss for each loss return. On the
        # 5% household sample of the build at d005d5cfe, the 2.10 million loss
        # returns fit, but the amount reached $101.2B of $183.6B (-44.9%),
        # from $51.1B at base weights. The current national release reads
        # $62.8B (-65.8%) on the same row, so 0.60 still fails a build at
        # that level. Back to the blanket when microcosm#2118 is fixed.
        max_abs_relative_error=0.60,
        names=("irs_soi.ty2023.table_1_4.all.partnership_net_loss_amount@2024",),
        allow_incumbent_improvement=False,
        required=False,
    ),
)

# microcosm#462: every national SOI Pub 1304 Table 1.4 dollar row is
# within-tolerance-blocking by name pattern, not enumeration. The Build M live
# default shipped capital-gain-distributions at +634.8% because no exact-name
# entry covered it. There is no incumbent-improvement escape for this blanket.
# The rows of US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS have their own bound.
US_SOI_TABLE_1_4_NATIONAL_DOLLAR_FIT_REQUIREMENT = USCriticalTargetFitRequirement(
    requirement_id="soi_table_1_4_national_dollar_rows",
    label="SOI Pub 1304 Table 1.4 national dollar rows",
    max_abs_relative_error=0.25,
    name_substrings=(".table_1_4.",),
    name_suffixes=("_amount@2024",),
    allow_incumbent_improvement=False,
    excluded_names=tuple(
        name
        for requirement in US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS
        for name in requirement.names
    ),
)

US_CRITICAL_TARGET_FIT_REQUIREMENTS = (
    *US_EXACT_CRITICAL_TARGET_FIT_REQUIREMENTS,
    US_SOI_TABLE_1_4_NATIONAL_DOLLAR_FIT_REQUIREMENT,
    *US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS,
)
