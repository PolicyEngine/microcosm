"""SPI income stages for the raw UK FRS spine build."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import FitWeightRecord
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.annuity_trust_column import (
    ANNUITY_AND_TRUST_INCOME_COLUMN,
)
from microcosm.build.uk_runtime.employer_pension_contributions import (
    draw_employer_pension_contributions,
    employer_scheme_and_sector,
    load_ashe_employer_rates,
)
from microcosm.build.uk_runtime.frs_annual_income import (
    FRS_ANNUAL_INCOME_OUTPUT_COLUMNS,
)
from microcosm.build.uk_runtime.frs_hmrc_source import (
    FRS_HMRC_INCPBEN_COLUMN,
    FRS_HMRC_PAY_COLUMN,
    FRS_HMRC_RETAINED_LEAF_COLUMNS,
    FRS_HMRC_UBISJA_COLUMN,
    _materialize_source_leaves,
    _raw_source_person_ids,
    _read_raw_frs_table,
)
from microcosm.build.uk_runtime.frs_spine import frs_tab_artifacts
from microcosm.build.uk_runtime.frs_take_up import uk_take_up_population_policy
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.hmrc_income import (
    HMRCIncomeTargetSet,
    materialize_hmrc_spi_income_band_targets,
    verify_hmrc_spi_collated_ods,
)
from microcosm.build.uk_runtime.hmrc_replay import (
    HMRCReplayReport,
    build_conservative_hmrc_replay_report,
)
from microcosm.build.uk_runtime.hmrc_source_contract import (
    HMRC_DISTRIBUTIONAL_INPUTS,
)
from microcosm.build.uk_runtime.household_lineage import GEOGRAPHIC_FOLD_EVIDENCE
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.qrf_gates import (
    UK_GATE_LEVELS_EVIDENCE,
    UK_GATE_OUTCOMES_EVIDENCE,
    declared_gate_calibration,
    declared_gate_level_columns,
)
from microcosm.build.uk_runtime.receipt_counts import floored_share, rounded_count
from microcosm.build.uk_runtime.release_input_coverage import (
    DEFAULT_MINIMUM_NONDEFAULT_MASS_SHARE,
)
from microcosm.build.uk_runtime.spi_band_donors import (
    PERSON_IS_SPI_INCOME_BAND_CARRIER,
    SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
    SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
)
from microcosm.build.uk_runtime.spi_income import (
    DEFAULT_SPI_DONOR_SAMPLE_SIZE,
    SPI_DONOR_AGE_DRAW_METHOD,
    SPI_DONOR_AGE_POPULATION_PERIOD,
    SPI_DONOR_AGE_POPULATION_RESOURCE,
    SPI_DONOR_FRAME_DESIGNS,
    SPI_DONOR_FRAME_FACT_BOOTSTRAP,
    SPI_DONOR_FRAME_FIT_WEIGHT,
    SPI_DONOR_INCOME_YEAR,
    SPI_DONOR_VINTAGE,
    SPI_EMPLOYMENT_PAY_FLOOR_ANNUAL_RULE,
    SPI_EMPLOYMENT_PAY_FLOOR_EMPLOYEE_STATUSES,
    SPI_EMPLOYMENT_PAY_FLOOR_PARAMETER,
    SPI_EMPLOYMENT_PAY_FLOOR_WEEKS,
    SPI_INCOME_BAND_CARRIER_KEY_COLUMN,
    SPI_INCOME_BAND_DONOR_LEAF_DRAW_SALT,
    SPI_INCOME_RECIPIENT_COLUMN,
    SPI_INCOME_UPRATING_VARIABLES,
    SPI_MINIMUM_RECIPIENT_AGE,
    SPI_RECIPIENT_ROLE_COLUMN,
    SPI_RECIPIENT_UNEARNED_INCOME_FLOOR_GBP,
    SPI_SOURCE_TI_FORMULA,
    SPI_STAGE1_CATEGORICAL_PREDICTORS,
    SPI_STAGE1_PREDICTOR_COLUMNS,
    SPI_STAGE2_REVIEWED_ABSENT_OUTPUTS,
    UKSPIIncomeImputationResult,
    UKSPIStatePensionAgeGuard,
    assert_frs_hmrc_auxiliary_crosswalk_available,
    impute_uk_spi_income_support,
    load_spi_donor_age_model,
    load_spi_employment_pay_floor,
    verify_spi_donor_identity,
)
from microcosm.build.uk_runtime.spi_rank_transport import (
    SPI_DOMINANT_REDRAW_OPERATION,
    SPI_DOMINANT_REDRAW_SALT_SUFFIX,
    SPI_STAGE1_ANALOGUE_COLUMNS,
    SPI_TRANSPORT_DRAW,
    SPI_TRANSPORT_FOLDS,
    SPI_TRANSPORT_KEY_COLUMN,
    SPI_TRANSPORT_SALT,
    SPI_TRANSPORT_SEED_OFFSET,
    SPIDominantDrawRule,
)
from microcosm.build.uk_runtime.spi_support import (
    DEFAULT_SPI_PRIOR_MASS_SHARE,
    DEFAULT_SPI_SUPPORT_HOUSEHOLDS,
    FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS,
    HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN,
    SPI_HMRC_DERIVED_AUXILIARY_COLUMNS,
    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
    SPI_HMRC_EMPLOYMENT_EXPENSES_COLUMN,
    SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN,
    SPI_HMRC_OTHER_INCOME_COLUMN,
    SPI_HMRC_OTHER_SOCIAL_SECURITY_INCOME_COLUMN,
    SPI_HMRC_STATE_PENSION_INCOME_COLUMN,
    SPI_HMRC_TAXABLE_TERMINATION_PAY_COLUMN,
    SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN,
    SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN,
    SPI_INCOME_QRF_OUTPUT_COLUMNS,
    SPI_SHARE_GATE_RULE,
    SPI_SUPPORT_ID_REMAPPING,
    SPI_SUPPORT_INCLUSION_SALT,
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    UKSPISupportResult,
    build_uk_spi_support_channel,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.build.uk_runtime.spi_support import (
    _spi_prior_mass_change_reason as _support_mass_change_reason,
)
from microcosm.frame import (
    Frame,
    WeightKind,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.materialize import table_with_weights

UK_FRS_HMRC_SPINE_LEAVES_STAGE_NAME = "frs_hmrc_spine_leaves"
UK_HMRC_SPI_INCOME_SPINE_STAGE_NAME = "hmrc_spi_income_spine"
EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN = "employer_pension_contributions"
UK_HMRC_SPI_SPINE_REPLAY_REPORT_KIND = "uk_hmrc_spi_income_spine_208_fact_replay"
#: The reserved band carriers' pool: the full prepared tape by published band.
SPI_SPINE_BAND_DONOR_POOL = (
    "full prepared donor tape by published total income band (TEI + TII), "
    "narrowed to the carrier's SPI age band where that pool holds the age "
    "minimum (composites never age-match), then to the carrier's region where "
    "that pool holds the regional minimum"
)
SPI_SPINE_BAND_DONOR_DRAW = (
    "identity_keyed_inverse_cdf: stable_identity_uniforms(draw_key, seed, salt) "
    "over the pool's cumulative FACT in tape order"
)
SPI_SPINE_BAND_DONOR_REGIONAL_POOL_MINIMUM = 20
SPI_SPINE_BAND_DONOR_AGE_POOL_MINIMUM = 20
SPI_SPINE_STATE_PENSION_AGE_SOURCE = (
    "policyengine-uk gov.dwp.state_pension.age at the build instant"
)
#: Reviewed declaration of the donor age draw (microcosm#1069, WP2 c5).
SPI_SPINE_DONOR_AGE_DRAW: Mapping[str, object] = {
    "artifact_role": "qrf_donor",
    "resource": SPI_DONOR_AGE_POPULATION_RESOURCE,
    "population_period": SPI_DONOR_AGE_POPULATION_PERIOD,
    "method": SPI_DONOR_AGE_DRAW_METHOD,
    "state_pension_age": SPI_SPINE_STATE_PENSION_AGE_SOURCE,
}
#: Reviewed declaration of the State Pension age guard (ruling R8: zero with
#: a receipt). The SPI State Pension leaf is zeroed before the stage-2 receipt
#: bridge; imputed synthetic-channel reports after stage 2; the base
#: channel's State Pension reports before stage 2 trains on them.
SPI_SPINE_STATE_PENSION_AGE_GUARD: Mapping[str, object] = {
    "spi_state_pension_leaf": SPI_HMRC_STATE_PENSION_INCOME_COLUMN,
    "spi_channel_columns": [
        "state_pension_reported",
        "pension_credit_reported",
        "winter_fuel_allowance_reported",
    ],
    "base_channel_columns": ["state_pension_reported"],
    "state_pension_age": SPI_SPINE_STATE_PENSION_AGE_SOURCE,
    "receipt": "rows, weighted people and amounts removed per column and step",
}
#: Reviewed declaration of the employment pay floor (spi_income's
#: SPI_EMPLOYMENT_PAY_FLOOR_* notes give the reasons).
SPI_SPINE_EMPLOYMENT_PAY_FLOOR: Mapping[str, object] = {
    "column": "hmrc_spi_pay",
    "hours_column": "hours_worked",
    "hours_basis": (
        "annual usual hours: the FRS adult's usual weekly hours in all jobs "
        "(TOTHOURS) times 52, read back to weekly hours"
    ),
    "weeks_in_year": SPI_EMPLOYMENT_PAY_FLOOR_WEEKS,
    "hourly_rate": (
        f"the lower of policyengine-uk {SPI_EMPLOYMENT_PAY_FLOOR_PARAMETER} by the "
        "twin's age, read as the engine reads the build year (30 April), and the "
        "twin's own hourly pay (its employment income before the draw over its "
        "annual hours)"
    ),
    "employee_statuses": list(SPI_EMPLOYMENT_PAY_FLOOR_EMPLOYEE_STATUSES),
    "rows": (
        "drawn recipients other than reserved band carriers, whose twin has no "
        "trade (has_trade 0), an employee main job and usual hours above zero, "
        "and whose drawn PAY is positive; FRS rows, undrawn copies and every "
        "other leaf keep their values"
    ),
    "pay_basis": (
        "tape PAY is taxable pay, net of net-pay pension contributions and "
        "salary sacrifice; the minimum wage binds gross pay, and the engine "
        "reads employment_income (PAY + EPB + TAXTERM) as gross pay, so PAY "
        "alone is compared with the gross minimum and a twin at the minimum "
        "wage who pays net-pay contributions can be lifted by up to them"
    ),
    "reason": (
        "stage 1 draws annual tape pay without hours and the tape holds "
        "part-year workers, so a twin reporting usual employee hours could "
        "draw a year's pay below what those hours earn at the minimum wage "
        "(uk-data#629)"
    ),
    "annual_income": SPI_EMPLOYMENT_PAY_FLOOR_ANNUAL_RULE,
    "receipt": (
        "eligible and floored source households (rounded), weighted people, "
        "the weighted share floored, the weighted mean uplift and the amount "
        "added; figures on one or two source households are <3, and the "
        "floored weight, share and amount are given only where neither the "
        "floored nor the unfloored side rests on one or two; the hourly-pay "
        "check gives the weighted shares of the drawn employees below the "
        "minimum wage for their age before and after the floor, beside the FRS "
        "employees' share, each withheld beside a side on one or two, and the "
        "source households of the eligible rows still below their floor, over "
        "every clone (banded, zero exact)"
    ),
}
#: Reviewed declaration of the dominant identity-draw redraw
#: (spi_rank_transport.redraw_dominant_identity_draws, microcosm#1765).
SPI_SPINE_DOMINANT_DRAW_REDRAW: Mapping[str, object] = {
    "leaves": (
        "the stage-1 leaves drawn at identity-keyed uniforms, those without an "
        "FRS analogue"
    ),
    "unit": "one source household's copies in one geographic clone",
    "share": (
        "the copies' drawn mass of a leaf (the absolute draw times the prior "
        "weight) over the clone's drawn mass of that leaf, without the reserved "
        "band carriers"
    ),
    "maximum_copy_share": 0.5,
    "minimum_carrying_copies": 20,
    "tries": 8,
    "salt": (
        f"{SPI_TRANSPORT_SALT}:<target>:quantile:{SPI_DOMINANT_REDRAW_SALT_SUFFIX}<n>"
    ),
    "rows": (
        "the eligible recipients of a dominant copy: drawn recipients other than "
        "reserved band carriers, whose leaves the band pool draws again; their "
        "sign uniforms and the located leaves' uniforms stay, and the forest "
        "draws each joint vector again whole"
    ),
    "fallback": (
        "after the last try a copy still dominant keeps the draw at which its "
        "largest share was smallest; the rule never refuses"
    ),
    "reason": (
        "an identity-drawn leaf carries nothing of the twin, so one copy's "
        "extreme draw there is chance alone, and it can carry a column's input "
        "mass on its own"
    ),
    "receipt": (
        "the copies drawn again and the copies still dominant after the rule, "
        "in distinct source households (rounded), and the leaves that made a "
        "copy dominant; no share, value or id"
    ),
}

UK_FRS_HMRC_SPINE_LEAF_OUTPUT_COLUMNS = (
    *FRS_HMRC_RETAINED_LEAF_COLUMNS,
    EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN,
)
#: The support channel's own columns. The households' source columns
#: (source_household_id, source_year, source_household_key) come from
#: geographic_expand, which writes them on every household of the
#: clone-first spine before this stage runs, so the stage reads them and its
#: copies inherit them; it no longer declares them (microcosm#931).
UK_SPI_SUPPORT_CHANNEL_OUTPUT_COLUMNS = (
    HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN,
    support_channel_column("person"),
    support_clone_index_column("person"),
    support_source_id_column("person"),
    support_channel_column("benunit"),
    support_clone_index_column("benunit"),
    support_source_id_column("benunit"),
    support_channel_column("household"),
    support_clone_index_column("household"),
    support_source_id_column("household"),
)
UK_SPI_INCOME_SPINE_OUTPUT_COLUMNS = (
    "gift_aid",
    "charitable_investment_gifts",
    # Restricted residential finance costs: the SPI channel's tape draw; the
    # FRS channel starts at zero and property_components imputes its
    # landlords (microcosm#1106).
    "property_finance_costs",
    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
    SPI_HMRC_EMPLOYMENT_EXPENSES_COLUMN,
    SPI_HMRC_OTHER_SOCIAL_SECURITY_INCOME_COLUMN,
    SPI_HMRC_TAXABLE_TERMINATION_PAY_COLUMN,
    SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN,
    SPI_HMRC_OTHER_INCOME_COLUMN,
    SPI_HMRC_STATE_PENSION_INCOME_COLUMN,
    *SPI_HMRC_DERIVED_AUXILIARY_COLUMNS,
    # The rows stage 1 drew, for the later stages that tell tape-concept rows
    # from FRS-concept ones (microcosm#840).
    SPI_INCOME_RECIPIENT_COLUMN,
)
UK_SPI_INCOME_SPINE_NONNEGATIVE_OUTPUT_COLUMNS = tuple(
    column
    for column in UK_SPI_INCOME_SPINE_OUTPUT_COLUMNS
    if column
    not in (
        SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN,
        SPI_INCOME_RECIPIENT_COLUMN,
    )
)
UK_SPI_INCOME_SPINE_REWRITE_COLUMNS = (
    "employment_income",
    "self_employment_income",
    "savings_interest_income",
    "dividend_income",
    # The tape's OTHERINV on SPI rows; FRS rows carry their own gilt interest
    # from frs_spine (microcosm#1418), NS&I being interest (microcosm#1428).
    "other_investment_income",
    "private_pension_income",
    "property_income",
    "employee_pension_contributions",
    EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN,
    "personal_pension_contributions",
    "pension_contributions_via_salary_sacrifice",
    "individual_savings_account_interest_income",
    "universal_credit_reported",
    "pension_credit_reported",
    "child_benefit_reported",
    "housing_benefit_reported",
    "income_support_reported",
    "working_tax_credit_reported",
    "child_tax_credit_reported",
    "attendance_allowance_reported",
    "state_pension_reported",
    "dla_sc_reported",
    "dla_m_reported",
    "pip_m_reported",
    "pip_dl_reported",
    "sda_reported",
    "carers_allowance_reported",
    "iidb_reported",
    "afcs_reported",
    "bsp_reported",
    "war_widows_pension_reported",
    "widowed_parents_allowance_reported",
    "winter_fuel_allowance_reported",
    "council_tax_benefit_reported",
    "jsa_contrib_reported",
    "jsa_income_reported",
    "esa_contrib_reported",
    "esa_income_reported",
    # The stage-2 fill's trading loss (uk-data#528, microcosm#1095).
    "trading_loss",
    # The tape's losses brought forward, moved out of the profit (microcosm#1095).
    "loss_relief",
    "ni_class_4_losses_brought_forward",
    # The stage-2 fill's owner-manager inputs (microcosm#1095).
    "stands_as_sole_owner_or_partner_of_company",
    "is_engaged_in_owned_company_trade",
    "owned_company_is_main_employment",
    "owned_company_carries_on_trade",
    "owned_company_carries_on_property_business",
    "owned_company_income_share",
    FRS_HMRC_PAY_COLUMN,
    FRS_HMRC_UBISJA_COLUMN,
    FRS_HMRC_INCPBEN_COLUMN,
    # The annual income descriptors follow a drawn row's drawn incomes: the
    # tape's income is the tax year's, so each share is 1, and the twin's
    # other spells stay only where the tape drew none of that income.
    *FRS_ANNUAL_INCOME_OUTPUT_COLUMNS,
    # A drawn row's private pension is the tape's, which books annuity and
    # trust payments as other income, so its descriptor of them is zero
    # (microcosm#1428).
    ANNUITY_AND_TRUST_INCOME_COLUMN,
)

# Reviewed constants for every load-bearing manifest parameter the spine
# transforms consume. The drift asserts below fail closed on any manifest-only
# edit (adversarial-review finding on #717): a manifest change to these values
# requires a matching reviewed code change here. The #730/#684 two-arm rule
# applies to every declared parameter: it needs (1) a drift assert and (2) an
# executed-effect receipt, or an explicit absence statement. Seeded draws use
# twin-build determinism as their executed-effect receipt.
#: The SPI age band (uk-data#628), gender and region, then the four bridge
#: predictors the tape and the twin derive from their own leaves (microcosm#840).
SPI_SPINE_STAGE1_PREDICTORS = SPI_STAGE1_PREDICTOR_COLUMNS
SPI_SPINE_STAGE1_CATEGORICAL_PREDICTORS = SPI_STAGE1_CATEGORICAL_PREDICTORS
#: The stage-1 draw: each drawn recipient's twin is located on the FRS
#: reference forest and the tape forest draws at those uniforms.
SPI_SPINE_STAGE1_DRAW = SPI_TRANSPORT_DRAW
SPI_SPINE_REFERENCE_POPULATION = (
    "uk_frs_raw_spine_base_support_channel claimants and partners "
    "(is_uc_claimant) aged 16 and over with taxable income under "
    "recipient_income_rule"
)
SPI_SPINE_STAGE2_PREDICTORS = (
    "age",
    "gender",
    "region",
    *FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS,
    "state_pension_receipt",
)
SPI_SPINE_STAGE2_OUTPUT_COLUMNS = tuple(
    column
    for column in UK_SPI_INCOME_SPINE_REWRITE_COLUMNS
    if column not in FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS
    and column
    not in (
        FRS_HMRC_PAY_COLUMN,
        FRS_HMRC_UBISJA_COLUMN,
        FRS_HMRC_INCPBEN_COLUMN,
        # Written from the stage-1 loss draws, not drawn by stage 2.
        "loss_relief",
        "ni_class_4_losses_brought_forward",
        # A stage-1 tape draw, not drawn by stage 2 (microcosm#1418).
        "other_investment_income",
    )
    # Held to the drawn incomes by rule, not drawn by stage 2.
    and column not in FRS_ANNUAL_INCOME_OUTPUT_COLUMNS
    and column != ANNUITY_AND_TRUST_INCOME_COLUMN
)
#: Both forests are queried over every SPI-channel person aged 16 and over,
#: and the dependants' rows are discarded (uk-data#504, microcosm#1095).
SPI_SPINE_STAGE2_TARGET_POPULATION = (
    "spi_synthetic_support_channel claimants and partners (is_uc_claimant) "
    "aged 16 and over"
)
SPI_SPINE_FRS_CHANNEL_INITIALIZATION = {
    "gift_aid": 0.0,
    "charitable_investment_gifts": 0.0,
}
SPI_SPINE_SUPPORT_CHANNELS = {"base": "frs", "synthetic": SPI_SYNTHETIC_SUPPORT_CHANNEL}
#: The support channel's draw, as the manifest restates it: a keyed Bernoulli
#: share whose numerator is the declared count (microcosm#931).
SPI_SPINE_SUPPORT_DRAW = (
    "keyed_bernoulli_share: stable_identity_uniforms(household_id, seed, salt) "
    "< min(1, count x sample fraction / distinct source households)"
)
SPI_SPINE_SHARE_GATE_NAME = "e7_spi_synthetic_share"
#: The share gate's bound: the repo's four-sigma binomial band above the
#: share (the latent-attribute receipts' sigma; ruled 2026-11-07).
SPI_SPINE_SHARE_GATE_RULE = {"rule": SPI_SHARE_GATE_RULE, "sigma": 4.0}
#: The reviewed SPI-channel prior share of households with a member at or over
#: State Pension age, and the stratum rule the manifest declares beside it
#: (microcosm#1069 c6). The channel's households are drawn unweighted with one
#: weight per region, so a region-only allocation gave the channel more
#: pension-age mass than the FRS design gives pension-age households, its adults
#: on incomes drawn from the tape, mostly taxpayers' on the 2022-23 tape. 0.2
#: (ruled 2026-10-02 over the measured 0.5, on that tape) keeps the low-income
#: pensioners the benefit caseloads need in the prior. The 2023-24 tape adds a
#: supplementary sample of State Pension recipients, most of them not taxpayers
#: (microcosm#1879).
SPI_SPINE_PENSION_AGE_PRIOR_MASS_SHARE = 0.2
SPI_SPINE_PENSION_AGE_STRATUM = "any_member_at_or_over_state_pension_age"
SPI_SPINE_EFFECTIVE_MASS_COLUMNS = ("gift_aid", "charitable_investment_gifts")


@dataclass(frozen=True)
class UKFRSHMRCSpineLeavesResult:
    frame: Frame
    source_signal_rows: dict[str, int]
    structural_zero_columns: tuple[str, ...]
    employer_pension_contributions: Mapping[str, object] | None = None

    def evidence(self) -> dict[str, object]:
        evidence: dict[str, object] = {
            "stage": UK_FRS_HMRC_SPINE_LEAVES_STAGE_NAME,
            "source_signal_rows": dict(self.source_signal_rows),
            "structural_zero_columns": list(self.structural_zero_columns),
        }
        if self.employer_pension_contributions is not None:
            evidence["employer_pension_contributions"] = dict(
                self.employer_pension_contributions
            )
        return evidence


@dataclass(frozen=True)
class UKSPIIncomeSpineResult:
    frame: Frame
    support: UKSPISupportResult
    imputation: UKSPIIncomeImputationResult
    source_targets: HMRCIncomeTargetSet
    replay_report: HMRCReplayReport
    distributional_mass_shares: Mapping[str, float]
    post_draw_identity_rows: int

    def evidence(self) -> dict[str, object]:
        evidence: dict[str, object] = {
            "stage": UK_HMRC_SPI_INCOME_SPINE_STAGE_NAME,
            "source_vintages": {
                "spi_donor": SPI_DONOR_VINTAGE,
                "hmrc_surface": self.source_targets.source.source_vintage,
                "mapped_build_period": self.source_targets.source.build_period,
            },
            "spi_prior": {
                "households": self.support.n_spi_households,
                "mass_share": self.support.spi_prior_mass_share,
                "weight_kind": self.support.household_weight_kind.value,
                "mass_change_reason": self.support.mass_log[-1].reason,
            },
            "reviewed_absent_stage2_outputs": dict(
                self.imputation.reviewed_absent_stage2_outputs
            ),
            "recipient_minimum_age": SPI_MINIMUM_RECIPIENT_AGE,
            "recipient_role_column": SPI_RECIPIENT_ROLE_COLUMN,
            "recipient_domain": self.imputation.recipient_domain,
            "state_pension_age": self.imputation.state_pension_age,
            "bridge_validation": self.imputation.bridge_validation,
            "stage1_transport": self.imputation.stage1_transport,
            "reference_training_rows": self.imputation.reference_training_rows,
            "pension_receipt_bridge": self.imputation.pension_receipt_bridge,
            "income_uprating": self.imputation.income_uprating,
            "band_donor_resample": self.imputation.band_donor_resample,
            "donor_age_draw": self.imputation.donor_age_draw,
            "donor_property_finance_costs": (
                self.imputation.donor_property_finance_costs
            ),
            "gainful_self_employment_refresh": (
                self.imputation.gainful_self_employment_refresh
            ),
            "carer_link_refresh": self.imputation.carer_link_refresh,
            "pension_coherence": self.imputation.pension_coherence,
            "gift_anchor": self.imputation.gift_anchor,
            "state_pension_age_guard": list(self.imputation.state_pension_age_guard),
            "employment_pay_floor": self.imputation.employment_pay_floor,
            "dominant_draw_redraw": self.imputation.dominant_draw_redraw,
            "employed_income_floor": self.imputation.employed_income_floor,
            "targets": {
                "count": len(self.source_targets.targets),
                "classification": dict(self.replay_report.summary),
            },
            "effective_mass": {
                "minimum_nondefault_mass_share": (
                    DEFAULT_MINIMUM_NONDEFAULT_MASS_SHARE
                ),
                "columns": dict(self.distributional_mass_shares),
            },
            "post_draw_identity": {
                "formula": SPI_SOURCE_TI_FORMULA,
                "rows_checked": self.post_draw_identity_rows,
                "exact": True,
            },
        }
        if self.imputation.gate_outcomes:
            evidence[UK_GATE_OUTCOMES_EVIDENCE] = dict(self.imputation.gate_outcomes)
        if self.imputation.donor_frame:
            evidence["donor_frame"] = dict(self.imputation.donor_frame)
        if self.imputation.gate_levels:
            evidence[UK_GATE_LEVELS_EVIDENCE] = dict(self.imputation.gate_levels)
        # How the two forests' fold met their survey records, on a frame of
        # more than one geographic clone only (microcosm#931).
        if self.imputation.geographic_fold is not None:
            evidence[GEOGRAPHIC_FOLD_EVIDENCE] = dict(self.imputation.geographic_fold)
        return evidence


@dataclass(frozen=True)
class UKFRSHMRCSpineLeavesStageTransform:
    frs_raw_dir: Path
    stage: SourceStageSpec
    # A #627 scale-ladder receipt build: the spine was subsampled after
    # frs_spine, so raw-tab person coverage legitimately exceeds the frame.
    sampled_rung: bool = False
    # The FRS vintage whose tabs frs_raw_dir holds (microcosm#1765); none when
    # the stage declares a single vintage. A pooled older year's person ids
    # carry its ordinal in the copy-id table's vintage field.
    vintage: str | None = None
    vintage_ordinal: int = 0
    # Populated only by a live run; resume paths must re-run or skip evidence.
    last_result: UKFRSHMRCSpineLeavesResult | None = field(default=None, init=False)

    def __init__(
        self,
        frs_raw_dir: str | Path,
        *,
        stage: SourceStageSpec,
        sampled_rung: bool = False,
        vintage: str | None = None,
        vintage_ordinal: int = 0,
    ) -> None:
        object.__setattr__(self, "frs_raw_dir", Path(frs_raw_dir))
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "sampled_rung", bool(sampled_rung))
        object.__setattr__(self, "vintage", vintage)
        object.__setattr__(self, "vintage_ordinal", int(vintage_ordinal))
        object.__setattr__(self, "last_result", None)

    def _pooled_person_ids(self, ids: np.ndarray) -> np.ndarray:
        """Raw person ids with this year's vintage ordinal (microcosm#1765);
        unchanged for the anchor year."""

        if self.vintage_ordinal == 0:
            return ids
        return copy_id_table.mint(
            np.asarray(ids, dtype=np.int64), "vintage", self.vintage_ordinal
        )

    @fragmentation_warnings_silenced()
    def __call__(self, frame: Frame) -> Frame:
        validate_uk_national_frame(frame)
        artifacts = frs_tab_artifacts(
            self.stage,
            tables=("adult", "benefits", "child", "job", "penprov"),
            vintage=self.vintage,
        )
        adult, adult_identity = _read_raw_frs_table(
            self.frs_raw_dir / str(artifacts["adult"]["locator"]),
            expected_filename=str(artifacts["adult"]["locator"]).lower(),
            source_vintage=str(artifacts["adult"].get("vintage", "unspecified")),
            required_columns=("sernum", "person", "inearns"),
        )
        # A dependent child's pay, CHILD.CHEARNS, for the HMRC pay leaf
        # (PolicyEngine/microcosm#1663).
        child, child_identity = _read_raw_frs_table(
            self.frs_raw_dir / str(artifacts["child"]["locator"]),
            expected_filename=str(artifacts["child"]["locator"]).lower(),
            source_vintage=str(artifacts["child"].get("vintage", "unspecified")),
            required_columns=("sernum", "person", "chearns"),
        )
        benefits, benefits_identity = _read_raw_frs_table(
            self.frs_raw_dir / str(artifacts["benefits"]["locator"]),
            expected_filename=str(artifacts["benefits"]["locator"]).lower(),
            source_vintage=str(artifacts["benefits"].get("vintage", "unspecified")),
            required_columns=("sernum", "person", "benefit", "benamt", "var2"),
        )
        penprov, penprov_identity = _read_raw_frs_table(
            self.frs_raw_dir / str(artifacts["penprov"]["locator"]),
            expected_filename=str(artifacts["penprov"]["locator"]).lower(),
            source_vintage=str(artifacts["penprov"].get("vintage", "unspecified")),
            required_columns=("sernum", "person", "stemppen"),
        )
        job, job_identity = _read_raw_frs_table(
            self.frs_raw_dir / str(artifacts["job"]["locator"]),
            expected_filename=str(artifacts["job"]["locator"]).lower(),
            source_vintage=str(artifacts["job"].get("vintage", "unspecified")),
            required_columns=("sernum", "person", "jobsect"),
        )
        _assert_identity_matches_artifact(adult_identity.evidence(), artifacts["adult"])
        _assert_identity_matches_artifact(child_identity.evidence(), artifacts["child"])
        _assert_identity_matches_artifact(
            benefits_identity.evidence(), artifacts["benefits"]
        )
        _assert_identity_matches_artifact(
            penprov_identity.evidence(), artifacts["penprov"]
        )
        _assert_identity_matches_artifact(job_identity.evidence(), artifacts["job"])
        source_leaves = _materialize_source_leaves(adult, benefits, child)
        source_leaves.index = pd.Index(
            self._pooled_person_ids(source_leaves.index.to_numpy()),
            name=source_leaves.index.name,
        )
        person = copy_for_pandas_writes(frame.table("person"))
        missing_ids = sorted(set(source_leaves.index) - set(person["person_id"]))
        if missing_ids and not self.sampled_rung:
            raise ValueError(
                f"Raw FRS retained leaves contain {len(missing_ids)} person "
                "identity value(s) absent from the raw spine."
            )
        if missing_ids:
            # A rung sample deliberately drops most source people; restrict
            # the raw surface to the survivors (the full-scale fence above
            # stays strict).
            source_leaves = source_leaves.loc[
                source_leaves.index.isin(person["person_id"].to_numpy())
            ]
        aligned = source_leaves.reindex(person["person_id"], fill_value=0.0)
        for column in FRS_HMRC_RETAINED_LEAF_COLUMNS:
            person[column] = aligned[column].to_numpy(dtype=float)
        # Employer contributions: each member of an employer scheme draws an
        # ASHE contribution rate for their scheme type and sector, applied to
        # their pay (microcosm#1069 R6), replacing the incumbent's three times
        # the employee contribution.
        if "employment_income" not in person:
            raise ValueError(
                "FRS HMRC spine leaves require employment_income to draw employer "
                "pension contributions."
            )
        pay = pd.to_numeric(person["employment_income"], errors="coerce")
        if pay.isna().any():
            raise ValueError("employment_income must be finite.")
        scheme, sector = employer_scheme_and_sector(
            person["person_id"].to_numpy(),
            penprov.assign(
                source_person_id=self._pooled_person_ids(
                    _raw_source_person_ids(penprov, label="PENPROV")
                )
            ),
            job.assign(
                source_person_id=self._pooled_person_ids(
                    _raw_source_person_ids(job, label="JOB")
                )
            ),
        )
        employer_amounts, employer_receipt = draw_employer_pension_contributions(
            person["person_id"].to_numpy(),
            employment_income=pay.to_numpy(dtype=float),
            scheme=scheme,
            sector=sector,
            rates=load_ashe_employer_rates(),
        )
        person[EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN] = employer_amounts
        result_frame = uk_national_frame(
            person=person,
            benunit=frame.table("benunit"),
            household=table_with_weights(frame, "household"),
            time_period=uk_time_period(frame),
            weight_kind=uk_household_weight_kind(frame),
            household_weights=frame.weights_for("household").values,
            mass_log=frame.mass_log,
        )
        validate_uk_national_frame(result_frame)
        source_signal_rows = {
            column: int((source_leaves[column] > 0.0).sum())
            for column in FRS_HMRC_RETAINED_LEAF_COLUMNS
        }
        result = UKFRSHMRCSpineLeavesResult(
            frame=result_frame,
            source_signal_rows=source_signal_rows,
            structural_zero_columns=tuple(
                column for column, rows in source_signal_rows.items() if rows == 0
            ),
            employer_pension_contributions=employer_receipt,
        )
        object.__setattr__(self, "last_result", result)
        return result.frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UK_FRS_HMRC_SPINE_LEAF_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": self.last_result.evidence()}


@dataclass(frozen=True)
class UKSPISupportChannelStageTransform:
    stage: SourceStageSpec
    seed: int = 42
    # A #627 scale-ladder receipt build: the declared count times the
    # survey-side sample fraction is the share's expected copy count, a survey
    # year (microcosm#1765), so the prior-mass pairing holds at every rung in
    # expectation (microcosm#931).
    sample_fraction: float = 1.0
    # The engine's State Pension age at the build instant; None reads it from
    # policyengine-uk (tests without the engine pass it).
    state_pension_age: int | None = None
    # Populated only by a live run; resume paths must re-run or skip evidence.
    last_result: UKSPISupportResult | None = field(default=None, init=False)

    def __call__(self, frame: Frame) -> Frame:
        validate_uk_national_frame(frame)
        count, share, strata, declarations, pension_age_share = (
            _support_stage_parameters(self.stage, seed=self.seed)
        )
        # The declared count is the share's numerator: each household is
        # copied with probability min(1, count x sample fraction / its survey
        # year's distinct source households), computed by the builder
        # (microcosm#931, microcosm#1765).
        expected = float(count) * float(self.sample_fraction)
        state_pension_age = None
        if pension_age_share is not None:
            state_pension_age = (
                self.state_pension_age
                if self.state_pension_age is not None
                else uk_take_up_population_policy(
                    uk_time_period(frame)
                ).state_pension_age
            )
        # The builder copies, for pandas writes, the tables it adds columns
        # to; the household table carries the weights it allocates.
        result = build_uk_spi_support_channel(
            frame.table("person"),
            frame.table("benunit"),
            table_with_weights(frame, "household"),
            expected_spi_households=expected,
            seed=self.seed,
            source_year=int(uk_time_period(frame)),
            spi_prior_mass_share=share,
            strata_columns=strata,
            input_weight_kind=uk_household_weight_kind(frame),
            mass_log=frame.mass_log,
            zero_weight_declarations=declarations,
            pension_age_share=pension_age_share,
            state_pension_age=state_pension_age,
        )
        if result.household_weight_kind is not WeightKind.IMPORTANCE:
            got = (
                None
                if result.household_weight_kind is None
                else result.household_weight_kind.value
            )
            raise ValueError(
                "SPI support channel builder must return importance household "
                f"weights, got {got!r}."
            )
        result_frame = uk_national_frame(
            person=result.person,
            benunit=result.benunit,
            household=result.household,
            time_period=uk_time_period(frame),
            weight_kind=result.household_weight_kind,
            household_weights=result.household["household_weight"].to_numpy(
                dtype=float
            ),
            mass_log=result.mass_log,
        )
        validate_uk_national_frame(result_frame)
        object.__setattr__(self, "last_result", result)
        return result_frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UK_SPI_SUPPORT_CHANNEL_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        result = self.last_result
        if (
            result.spi_inclusion_probability is None
            or result.spi_source_households is None
        ):
            raise RuntimeError("The SPI support stage records a drawn share.")
        return {
            "evidence": {
                "stage": "spi_support_channel",
                # The frame's geographic clone count (microcosm#931).
                "clone_count": result.clone_count,
                # The copy count is exact: the stage gate reads it, and it
                # counts a draw over every household, not an attribute cell.
                "spi_households": result.n_spi_households,
                # The share (microcosm#931): its expected count is the declared
                # count times the sample fraction and the survey years the
                # households pool, each year drawn at its own probability and
                # the probability recorded their mean (microcosm#1765); the
                # probability and the source households it divides by follow
                # the receipts' disclosure rules, since an exact probability
                # gives the source count back; and the gate's bound is
                # recorded as its rule, not the maximum it resolved to.
                "expected_spi_households": result.expected_spi_households,
                "source_years": result.spi_source_years,
                "inclusion_probability": floored_share(
                    result.spi_inclusion_probability
                ),
                "source_households": rounded_count(result.spi_source_households),
                # The allocation's year cells the share left without a copy,
                # whose SPI share the stratum's other copies carry: a count of
                # strata, not of households (microcosm#1765).
                "source_year_cells_without_copy": (
                    result.spi_source_year_cells_without_copy
                ),
                "zero_weight_gate": {
                    "name": SPI_SPINE_SHARE_GATE_NAME,
                    **SPI_SPINE_SHARE_GATE_RULE,
                },
                "spi_prior_mass_share": result.spi_prior_mass_share,
                "pension_age_spi_prior_mass_share": (
                    result.pension_age_spi_prior_mass_share
                ),
                "state_pension_age": result.state_pension_age,
                "pension_age_allocation": _pension_age_allocation_receipt(
                    result.pension_age_allocation
                ),
                "household_weight_kind": (
                    result.household_weight_kind.value
                    if result.household_weight_kind is not None
                    else None
                ),
            }
        }


#: The pension-age allocation's counts of survey households, which the stage's
#: receipt rounds: the pension-age base households' distinct sources and clone
#: 0's pension-age SPI copies' (microcosm#931).
_PENSION_AGE_ALLOCATION_COUNTS = (
    "pension_age_households",
    "pension_age_spi_households",
)


def _pension_age_allocation_receipt(
    allocation: Mapping[str, object] | None,
) -> dict[str, object] | None:
    """The pension-age allocation as the receipt gives it.

    Its two counts of distinct source households rounded by the receipts'
    rule (``receipt_counts.rounded_count``), its masses as they are.
    """

    if allocation is None:
        return None
    return {
        key: (
            rounded_count(int(value))
            if key in _PENSION_AGE_ALLOCATION_COUNTS
            else value
        )
        for key, value in allocation.items()
    }


@dataclass(frozen=True)
class UKSPIIncomeSpineStageTransform:
    spi_tab_path: Path
    hmrc_ods_path: Path
    stage: SourceStageSpec
    seed: int = 42
    qrf_estimators: int = 100
    donor_sample_size: int | None = DEFAULT_SPI_DONOR_SAMPLE_SIZE
    # A #627 scale-ladder receipt build: a sampled stack cannot carry mass in
    # ultra-sparse restored columns, so the effective-mass fence records the
    # gap instead of raising (f100 keeps the strict fence).
    sampled_rung: bool = False
    donor_table: pd.DataFrame | None = field(default=None, repr=False, compare=False)
    source_targets: HMRCIncomeTargetSet | None = None
    # Populated only by a live run; resume paths must re-run or skip evidence.
    last_result: UKSPIIncomeSpineResult | None = field(default=None, init=False)

    def __init__(
        self,
        spi_tab_path: str | Path,
        hmrc_ods_path: str | Path,
        *,
        stage: SourceStageSpec,
        seed: int = 42,
        qrf_estimators: int = 100,
        donor_sample_size: int | None = DEFAULT_SPI_DONOR_SAMPLE_SIZE,
        sampled_rung: bool = False,
        donor_table: pd.DataFrame | None = None,
        source_targets: HMRCIncomeTargetSet | None = None,
    ) -> None:
        if donor_table is not None and not isinstance(donor_table, pd.DataFrame):
            raise TypeError("donor_table must be a pandas DataFrame.")
        if source_targets is not None and not isinstance(
            source_targets, HMRCIncomeTargetSet
        ):
            raise TypeError("source_targets must be an HMRCIncomeTargetSet.")
        object.__setattr__(self, "spi_tab_path", Path(spi_tab_path))
        object.__setattr__(self, "hmrc_ods_path", Path(hmrc_ods_path))
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "qrf_estimators", qrf_estimators)
        object.__setattr__(self, "donor_sample_size", donor_sample_size)
        object.__setattr__(self, "sampled_rung", bool(sampled_rung))
        object.__setattr__(
            self,
            "donor_table",
            None if donor_table is None else donor_table.copy(deep=True),
        )
        object.__setattr__(self, "source_targets", source_targets)
        object.__setattr__(self, "last_result", None)

    @property
    def fit_weight_records(self) -> tuple[FitWeightRecord, ...]:
        if self.last_result is None:
            return ()
        return tuple(self.last_result.imputation.fit_weight_records)

    def __call__(self, frame: Frame) -> Frame:
        validate_uk_national_frame(frame)
        _assert_income_stage_parameters(
            self.stage,
            seed=self.seed,
            qrf_estimators=self.qrf_estimators,
            donor_sample_size=self.donor_sample_size,
        )
        donor_identity = (
            verify_spi_donor_identity(self.spi_tab_path)
            if self.donor_table is None
            else None
        )
        ods_identity = (
            verify_hmrc_spi_collated_ods(self.hmrc_ods_path)
            if self.source_targets is None
            else None
        )
        # The imputation copies the person table for pandas writes; the
        # household table carries the weights it reads, and the benefit
        # units pass through.
        tables = {
            "person": frame.table("person"),
            "benunit": frame.table("benunit"),
            "household": table_with_weights(frame, "household"),
        }
        assert_frs_hmrc_auxiliary_crosswalk_available(tables["person"])
        support = _support_result_from_frame(frame, tables)
        stage1_op = _operation(self.stage, "fit_weighted_qrf_stage1")
        resample_op = _optional_operation(self.stage, "resample_band_donor_leaves")
        band_donor_resample = (
            None
            if resample_op is None
            else {
                "lower_bounds": tuple(
                    int(value) for value in resample_op.parameters["band_lower_bounds"]
                ),
                "regional_pool_minimum": int(
                    resample_op.parameters["regional_pool_minimum"]
                ),
                "seed": int(resample_op.parameters["seed"]),
                **(
                    {
                        "age_pool_minimum": int(
                            resample_op.parameters["age_pool_minimum"]
                        )
                    }
                    if "age_pool_minimum" in resample_op.parameters
                    else {}
                ),
            }
        )
        age_op = _optional_operation(self.stage, "draw_spi_donor_ages_by_population")
        guard_op = _optional_operation(
            self.stage, "zero_pension_age_reports_below_state_pension_age"
        )
        donor_age_model = (
            load_spi_donor_age_model(uk_time_period(frame))
            if age_op is not None or guard_op is not None
            else None
        )
        floor_op = _optional_operation(
            self.stage, "floor_spi_employment_pay_at_minimum_wage"
        )
        employment_pay_floor = (
            None
            if floor_op is None
            else load_spi_employment_pay_floor(uk_time_period(frame))
        )
        redraw_op = _optional_operation(self.stage, SPI_DOMINANT_REDRAW_OPERATION)
        dominant_draw_rule = (
            None
            if redraw_op is None
            else SPIDominantDrawRule(
                maximum_copy_share=redraw_op.parameters["maximum_copy_share"],
                minimum_carrying_copies=redraw_op.parameters["minimum_carrying_copies"],
                tries=redraw_op.parameters["tries"],
            )
        )
        state_pension_age_guard = (
            None
            if guard_op is None or donor_age_model is None
            else UKSPIStatePensionAgeGuard(
                state_pension_age=donor_age_model.state_pension_age,
                spi_channel_columns=tuple(guard_op.parameters["spi_channel_columns"]),
                base_channel_columns=tuple(guard_op.parameters["base_channel_columns"]),
            )
        )
        imputation = impute_uk_spi_income_support(
            support,
            self.spi_tab_path,
            seed=self.seed,
            n_estimators=self.qrf_estimators,
            donor_sample_size=self.donor_sample_size,
            # A sampled rung or a synthetic fixture may hold too few predictor
            # cells to cross-fit the reference; a full build never does.
            allow_in_sample_reference=self.sampled_rung,
            build_period=uk_time_period(frame),
            verified_donor=donor_identity,
            donor_table=self.donor_table,
            initialize_frs_channel_columns=stage1_op.parameters[
                "initialize_frs_channel_columns"
            ],
            rebase_income_to_build_period=stage1_op.parameters[
                "rebase_income_to_build_period"
            ],
            condition_on_state_pension_receipt=(
                "state_pension_receipt"
                in _operation(self.stage, "fit_weighted_qrf_stage2").parameters[
                    "predictors"
                ]
            ),
            band_donor_resample=band_donor_resample,
            donor_age_model=donor_age_model if age_op is not None else None,
            state_pension_age_guard=state_pension_age_guard,
            state_pension_age=(
                None if donor_age_model is None else donor_age_model.state_pension_age
            ),
            employment_pay_floor=employment_pay_floor,
            stage1_gate_calibration=declared_gate_calibration(
                self.stage, "fit_weighted_qrf_stage1"
            ),
            stage2_gate_calibration=declared_gate_calibration(
                self.stage, "fit_weighted_qrf_stage2"
            ),
            donor_frame_design=declared_donor_frame_design(self.stage),
            stage1_gate_level_columns=declared_gate_level_columns(
                self.stage, "fit_weighted_qrf_stage1"
            ),
            dominant_draw_rule=dominant_draw_rule,
        )
        result_frame = uk_national_frame(
            person=imputation.person,
            benunit=tables["benunit"],
            household=tables["household"],
            time_period=uk_time_period(frame),
            weight_kind=uk_household_weight_kind(frame),
            household_weights=frame.weights_for("household").values,
            mass_log=frame.mass_log,
        )
        validate_uk_national_frame(result_frame)
        source_targets = (
            materialize_hmrc_spi_income_band_targets(
                ods_identity,
                build_period=uk_time_period(frame),
            )
            if self.source_targets is None
            else self.source_targets
        )
        identity_rows = _assert_post_draw_identity(result_frame)
        distributional_mass_shares = _distributional_mass_shares(result_frame)
        insufficient = {
            name: share
            for name, share in distributional_mass_shares.items()
            if share < DEFAULT_MINIMUM_NONDEFAULT_MASS_SHARE
        }
        if insufficient and not self.sampled_rung:
            raise RuntimeError(
                "Rebuilt SPI spine channel did not restore required "
                f"effective-mass coverage: {insufficient}."
            )
        # On a sampled rung the scaled stack cannot carry mass in
        # ultra-sparse restored columns (e.g. charitable_investment_gifts at
        # ~0.02 percent density); the gap is receipted via the replay
        # report's distributional_mass_shares — the full-scale fence above
        # stays strict.
        report = _build_spine_replay_report(
            source_targets=source_targets,
            support=support,
            imputation=imputation,
            frame=result_frame,
            distributional_mass_shares=distributional_mass_shares,
            identity_rows=identity_rows,
        )
        result = UKSPIIncomeSpineResult(
            frame=result_frame,
            support=support,
            imputation=imputation,
            source_targets=source_targets,
            replay_report=report,
            distributional_mass_shares=distributional_mass_shares,
            post_draw_identity_rows=identity_rows,
        )
        object.__setattr__(self, "last_result", result)
        return result.frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UK_SPI_INCOME_SPINE_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {
            "fit_weight_records": [
                {
                    "fit_name": record.fit_name,
                    "weight_kind": record.weight_kind,
                }
                for record in self.last_result.imputation.fit_weight_records
            ],
            "evidence": self.last_result.evidence(),
            "replay_payload": self.last_result.replay_report.to_payload(),
        }


def _support_result_from_frame(
    frame: Frame,
    tables: Mapping[str, pd.DataFrame],
) -> UKSPISupportResult:
    household = tables["household"]
    channel = support_channel_column("household")
    if channel not in household:
        raise ValueError("SPI income spine stage requires a support-channel frame.")
    spi_households = household[channel].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL)
    if not spi_households.any():
        raise ValueError("SPI income spine stage found no SPI support households.")
    return UKSPISupportResult(
        person=tables["person"],
        benunit=tables["benunit"],
        household=household,
        id_multiplier=1,
        spi_household_ids=tuple(household.loc[spi_households, "household_id"]),
        household_weight_kind=uk_household_weight_kind(frame),
        mass_log=frame.mass_log,
        spi_prior_mass_share=DEFAULT_SPI_PRIOR_MASS_SHARE,
    )


def _assert_post_draw_identity(frame: Frame) -> int:
    """Require deterministic TEI + TII = TI on every rebuilt SPI draw."""

    person = frame.table("person")
    channel = support_channel_column("person")
    required = (
        channel,
        SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN,
        SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN,
        "hmrc_spi_assessable_income",
    )
    missing = sorted(set(required) - set(person.columns))
    if missing:
        raise RuntimeError(
            f"HMRC replay omitted post-draw identity column(s): {missing}."
        )
    spi = person[channel].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).to_numpy(dtype=bool)
    if not spi.any():
        raise RuntimeError("HMRC replay contains no rebuilt SPI person draws.")
    numeric = person.loc[
        spi,
        [
            SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN,
            SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN,
            "hmrc_spi_assessable_income",
        ],
    ].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError("HMRC post-draw identity contains non-finite values.")
    if not np.array_equal(
        numeric["hmrc_spi_assessable_income"].to_numpy(dtype=float),
        numeric[SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN].to_numpy(dtype=float)
        + numeric[SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN].to_numpy(dtype=float),
    ):
        raise RuntimeError("HMRC TI must equal deterministic TEI + TII exactly.")
    return int(spi.sum())


def _distributional_mass_shares(frame: Frame) -> dict[str, float]:
    """Audit charitable signal on strictly positive rebuilt-SPI mass."""

    person = frame.table("person")
    person_channel = support_channel_column("person")
    if person_channel not in person:
        raise RuntimeError(
            "Cannot audit HMRC distributional inputs without person support "
            "channel provenance."
        )
    spi_people = (
        person[person_channel].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).to_numpy(dtype=bool)
    )
    if not spi_people.any():
        raise RuntimeError("Rebuilt HMRC family contains no SPI support people.")
    household = frame.table("household")
    household_weights = pd.Series(
        frame.weights_for("household").values,
        index=household["household_id"].to_numpy(),
    )
    mapped = pd.to_numeric(
        person["person_household_id"].map(household_weights),
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(mapped).all() or (mapped < 0.0).any():
        raise RuntimeError(
            "Cannot audit HMRC distributional inputs without finite, "
            "non-negative person mass."
        )
    positive = mapped > 0.0
    total = float(mapped[positive].sum())
    if total <= 0.0:
        raise RuntimeError("HMRC distributional audit has no positive person mass.")
    shares: dict[str, float] = {}
    for column in HMRC_DISTRIBUTIONAL_INPUTS:
        if column not in person:
            raise RuntimeError(f"HMRC stage omitted distributional input {column!r}.")
        values = pd.to_numeric(person[column], errors="coerce").to_numpy(
            dtype=float,
            na_value=np.nan,
        )
        if not np.isfinite(values).all():
            raise RuntimeError(f"HMRC distributional input {column!r} is non-finite.")
        shares[column] = (
            float(mapped[positive & spi_people & (values != 0.0)].sum()) / total
        )
    return shares


def _build_spine_replay_report(
    *,
    source_targets: HMRCIncomeTargetSet,
    support: UKSPISupportResult,
    imputation: UKSPIIncomeImputationResult,
    frame: Frame,
    distributional_mass_shares: Mapping[str, float],
    identity_rows: int,
) -> HMRCReplayReport:
    source_evidence = {
        "spi_donor": {
            "release": SPI_DONOR_VINTAGE,
            "sha256": imputation.donor_sha256,
            "size_bytes": imputation.donor_size_bytes,
            "rows_used": imputation.donor_rows,
        },
        "hmrc_surface": {
            "vintage": source_targets.source.source_vintage,
            "mapped_build_period": source_targets.source.build_period,
            "sha256": source_targets.source.sha256,
            "size_bytes": source_targets.source.size_bytes,
            "mime_type": source_targets.source.mime_type,
            "tables": list(source_targets.source.table_names),
        },
    }
    build_evidence = {
        "stage": UK_HMRC_SPI_INCOME_SPINE_STAGE_NAME,
        "output_weight_kind": uk_household_weight_kind(frame).value,
        "calibration_performed": False,
        "spi_prior_mass_share": support.spi_prior_mass_share,
        "spi_households": support.n_spi_households,
        "mass_change_reason": support.mass_log[-1].reason,
    }
    qrf_evidence = {
        "fits": {
            record.fit_name: {"weight_kind": record.weight_kind}
            for record in imputation.fit_weight_records
        },
        "donor_rows": imputation.donor_rows,
        "reference_training_rows": imputation.reference_training_rows,
        "stage2_training_rows": imputation.stage2_training_rows,
        "spi_prediction_rows": imputation.spi_prediction_rows,
        "stage1_draw": SPI_SPINE_STAGE1_DRAW,
        "stage1_transport": imputation.stage1_transport,
        "bridge_validation": imputation.bridge_validation,
        "recipient_domain": imputation.recipient_domain,
        "gainful_self_employment_refresh": imputation.gainful_self_employment_refresh,
        "carer_link_refresh": imputation.carer_link_refresh,
        "pension_coherence": imputation.pension_coherence,
        "post_draw_identity": {
            "formula": SPI_SOURCE_TI_FORMULA,
            "rows_checked": identity_rows,
            "exact": True,
        },
    }
    effective_mass_evidence = {
        "minimum_nondefault_mass_share": DEFAULT_MINIMUM_NONDEFAULT_MASS_SHARE,
        "denominator": "all_person_effective_mass",
        "required_support_channel": SPI_SYNTHETIC_SUPPORT_CHANNEL,
        "columns": dict(distributional_mass_shares),
    }
    return build_conservative_hmrc_replay_report(
        source_targets,
        source_evidence=source_evidence,
        build_evidence=build_evidence,
        qrf_evidence=qrf_evidence,
        effective_mass_evidence=effective_mass_evidence,
        report_kind=UK_HMRC_SPI_SPINE_REPLAY_REPORT_KIND,
    )


def _support_stage_parameters(
    stage: SourceStageSpec,
    *,
    seed: int,
) -> tuple[
    int,
    float,
    tuple[str, ...],
    tuple[Mapping[str, object], ...],
    float | None,
]:
    """The support stage's reviewed parameters, checked against the code.

    Returns the declared count (the share's numerator), the prior-mass share,
    the allocation strata, the zero-weight gate's one declaration with its
    maximum rule (resolved after the draw, microcosm#931) and the pension-age
    share.
    """

    stack = _operation(stage, "stack_zero_weight_donors")
    gate = _operation(stage, "gate_zero_weight_strata")
    allocation = _operation(stage, "allocate_zero_weight_prior_mass")
    if stack.parameters.get("count") != DEFAULT_SPI_SUPPORT_HOUSEHOLDS:
        raise ValueError("SPI support manifest count drifted from the reviewed value.")
    if stack.parameters.get("seed") != seed:
        raise ValueError("SPI support manifest seed drifted from the reviewed value.")
    if stack.parameters.get("draw") != SPI_SPINE_SUPPORT_DRAW:
        raise ValueError(
            "SPI support manifest must declare the keyed Bernoulli share draw."
        )
    if stack.parameters.get("salt") != SPI_SUPPORT_INCLUSION_SALT:
        raise ValueError("SPI support manifest salt drifted from the reviewed value.")
    if stack.parameters.get("id_remapping") != SPI_SUPPORT_ID_REMAPPING:
        raise ValueError(
            "SPI support manifest id_remapping drifted from the copy-id table's "
            "spi_support_channel rule."
        )
    if stack.parameters.get("flag_column") != HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN:
        raise ValueError("SPI support manifest flag column drifted.")
    if dict(stack.parameters.get("channels", {})) != SPI_SPINE_SUPPORT_CHANNELS:
        raise ValueError("SPI support manifest channel labels drifted.")
    if allocation.parameters.get("share") != DEFAULT_SPI_PRIOR_MASS_SHARE:
        raise ValueError("SPI support prior-mass share drifted from 0.5.")
    if allocation.parameters.get("weight_kind_out") != WeightKind.IMPORTANCE.value:
        raise ValueError("SPI support allocation must advance to importance weights.")
    if allocation.parameters.get("conservation") != "exact_total":
        raise ValueError(
            "SPI support allocation must declare exact-total conservation."
        )
    strata = tuple(allocation.parameters.get("strata", ()))
    if strata != ("region",):
        raise ValueError("SPI support spine allocation must use strata ['region'].")
    if allocation.parameters.get(
        "geographic_clone_stratum"
    ) != ladder_clone_index_column("household"):
        raise ValueError(
            "SPI support allocation must split its strata by geographic clone "
            f"on {ladder_clone_index_column('household')!r}."
        )
    pension_age_share = allocation.parameters.get("pension_age_share")
    if pension_age_share is not None:
        if pension_age_share != SPI_SPINE_PENSION_AGE_PRIOR_MASS_SHARE:
            raise ValueError(
                "SPI support pension-age prior-mass share drifted from "
                f"{SPI_SPINE_PENSION_AGE_PRIOR_MASS_SHARE}."
            )
        if allocation.parameters.get("pension_age_stratum") != (
            SPI_SPINE_PENSION_AGE_STRATUM
        ):
            raise ValueError(
                "SPI support pension-age stratum must be "
                f"{SPI_SPINE_PENSION_AGE_STRATUM!r}."
            )
    elif "pension_age_stratum" in allocation.parameters:
        raise ValueError("SPI support pension-age stratum declared without a share.")
    declarations = gate.parameters.get("declarations", ())
    if (
        not isinstance(declarations, Sequence)
        or isinstance(declarations, str | bytes)
        or len(declarations) != 1
        or not isinstance(declarations[0], Mapping)
    ):
        raise ValueError("SPI support gate must declare exactly one share stratum.")
    declaration = dict(declarations[0])
    rule = declaration.get("maximum_zero_weight_rows_rule")
    reason = declaration.get("reason")
    if (
        set(declaration)
        != {"name", "selector", "maximum_zero_weight_rows_rule", "reason"}
        or declaration["name"] != SPI_SPINE_SHARE_GATE_NAME
        or not isinstance(declaration["selector"], Mapping)
        or dict(declaration["selector"]) != {HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN: True}
        or not isinstance(rule, Mapping)
        or dict(rule) != SPI_SPINE_SHARE_GATE_RULE
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise ValueError(
            "SPI support share gate declaration drifted from the reviewed "
            "name/selector/maximum rule."
        )
    declaration["selector"] = dict(declaration["selector"])
    declaration["maximum_zero_weight_rows_rule"] = dict(rule)
    return (
        int(stack.parameters["count"]),
        float(allocation.parameters["share"]),
        strata,
        (declaration,),
        None if pension_age_share is None else float(pension_age_share),
    )


def uk_spi_support_mass_change_reason(stage: SourceStageSpec) -> str:
    """The reason the declared SPI support allocation writes on its MassChangeRecord.

    Read from the manifest's shares, so the readers that reconstruct or require
    the record (the SPI income stage's graph kernel and the release-input
    coverage manifest) carry the stratified sentence once a pension-age share is
    declared (microcosm#1069 c6).
    """

    allocation = _operation(stage, "allocate_zero_weight_prior_mass")
    pension_age_share = allocation.parameters.get("pension_age_share")
    return _support_mass_change_reason(
        float(allocation.parameters["share"]),
        pension_age_share=(
            None if pension_age_share is None else float(pension_age_share)
        ),
    )


def declared_donor_frame_design(stage: SourceStageSpec) -> str:
    """The stage-1 donor frame design the manifest declares (microcosm#1276).

    An undeclared ``sample_design`` is the FACT-weighted bootstrap.
    """

    design = _operation(stage, "fit_weighted_qrf_stage1").parameters.get(
        "sample_design", SPI_DONOR_FRAME_FACT_BOOTSTRAP
    )
    if design not in SPI_DONOR_FRAME_DESIGNS:
        raise ValueError(
            f"SPI income stage-1 sample_design {design!r} is not one of "
            f"{SPI_DONOR_FRAME_DESIGNS}."
        )
    return str(design)


def _assert_income_stage_parameters(
    stage: SourceStageSpec,
    *,
    seed: int,
    qrf_estimators: int,
    donor_sample_size: int | None,
) -> None:
    stage1 = _operation(stage, "fit_weighted_qrf_stage1")
    stage2 = _operation(stage, "fit_weighted_qrf_stage2")
    if _optional_operation(stage, "redraw_columns_from_fitted_qrf") is not None:
        raise ValueError(
            "SPI income stage must not redraw FRS-channel incomes from the SPI "
            "forest: FRS respondents keep their reported dividends "
            "(uk-data#498, microcosm#1095)."
        )
    effective_mass = _operation(stage, "gate_distributional_effective_mass")
    if stage1.parameters.get("seed") != seed:
        raise ValueError("SPI income stage-1 seed drifted from the reviewed value.")
    if stage2.parameters.get("seed") != seed + 1:
        raise ValueError(
            "SPI income stage-2 seed drifted from the reviewed seed + 1 "
            "derivation convention."
        )
    if stage1.parameters.get("n_estimators") not in (None, qrf_estimators):
        raise ValueError("SPI income stage-1 estimator count drifted.")
    if stage2.parameters.get("n_estimators") not in (None, qrf_estimators):
        raise ValueError("SPI income stage-2 estimator count drifted.")
    if stage1.parameters.get("sample_size") != donor_sample_size:
        raise ValueError("SPI income donor sample size drifted.")
    design = declared_donor_frame_design(stage)
    if (
        stage1.parameters.get("post_sample_fit_weight")
        != SPI_DONOR_FRAME_FIT_WEIGHT[design]
    ):
        raise ValueError(
            f"SPI income donor frame {design!r} must fit at "
            f"{SPI_DONOR_FRAME_FIT_WEIGHT[design]!r} weight."
        )
    if stage1.parameters.get("sample_with_replacement") is not (
        design == SPI_DONOR_FRAME_FACT_BOOTSTRAP
    ):
        raise ValueError(
            "SPI income donor frame: only the FACT-weighted bootstrap samples "
            "with replacement."
        )
    if tuple(stage1.parameters.get("predictors", ())) != SPI_SPINE_STAGE1_PREDICTORS:
        raise ValueError("SPI income stage-1 predictors drifted.")
    level_columns = declared_gate_level_columns(stage, "fit_weighted_qrf_stage1")
    if not set(level_columns) <= set(SPI_SPINE_STAGE1_PREDICTORS):
        raise ValueError(
            "SPI income stage-1 gate_level_columns must be stage-1 predictors, got "
            f"{list(level_columns)}."
        )
    if (
        tuple(stage1.parameters.get("categorical_predictors", ()))
        != SPI_SPINE_STAGE1_CATEGORICAL_PREDICTORS
    ):
        raise ValueError("SPI income stage-1 categorical predictors drifted.")
    bridge = stage1.parameters.get("bridge_predictors")
    if not isinstance(bridge, Mapping) or set(bridge) != set(
        SPI_SPINE_STAGE1_PREDICTORS[3:]
    ):
        raise ValueError(
            "SPI income stage-1 bridge predictors drifted from the reviewed set "
            "(microcosm#840)."
        )
    rule = stage1.parameters.get("recipient_income_rule")
    if (
        not isinstance(rule, Mapping)
        or rule.get("unearned_income_floor_gbp")
        != SPI_RECIPIENT_UNEARNED_INCOME_FLOOR_GBP
    ):
        raise ValueError(
            "SPI income recipient income rule drifted from the reviewed floor "
            "(microcosm#840)."
        )
    if stage1.parameters.get("draw") != SPI_SPINE_STAGE1_DRAW:
        raise ValueError("SPI income stage-1 draw drifted from the reviewed method.")
    reference = stage1.parameters.get("reference_model")
    if not isinstance(reference, Mapping):
        raise ValueError("SPI income stage-1 reference model is not declared.")
    if reference.get("seed") != seed + SPI_TRANSPORT_SEED_OFFSET:
        raise ValueError(
            "SPI reference forest seed drifted from the reviewed seed + 3 "
            "derivation convention."
        )
    if reference.get("n_estimators") not in (None, qrf_estimators):
        raise ValueError("SPI reference forest estimator count drifted.")
    if reference.get("population") != SPI_SPINE_REFERENCE_POPULATION:
        raise ValueError("SPI reference forest population drifted.")
    if reference.get("folds") != SPI_TRANSPORT_FOLDS:
        raise ValueError(
            "SPI reference forest fold count drifted from the reviewed cross-fit."
        )
    if dict(reference.get("analogue_columns", {})) != dict(SPI_STAGE1_ANALOGUE_COLUMNS):
        raise ValueError(
            "SPI reference forest analogue columns drifted from the reviewed map."
        )
    identity = stage1.parameters.get("identity_uniforms")
    if (
        not isinstance(identity, Mapping)
        or identity.get("key") != SPI_TRANSPORT_KEY_COLUMN
        or identity.get("seed") != seed
        or identity.get("salt") != f"{SPI_TRANSPORT_SALT}:<target>:<sign|quantile>"
    ):
        raise ValueError("SPI income stage-1 identity uniforms drifted.")
    if stage1.parameters.get("recipient_minimum_age") != SPI_MINIMUM_RECIPIENT_AGE:
        raise ValueError("SPI income recipient age domain drifted.")
    if stage1.parameters.get("recipient_role_column") != SPI_RECIPIENT_ROLE_COLUMN:
        raise ValueError(
            "SPI income recipient role drifted: the tape's draws go to FRS "
            "claimants and partners only (uk-data#504, microcosm#1095)."
        )
    if stage1.parameters.get("rebase_income_to_build_period") is not True:
        raise ValueError("SPI income build-year rebasing drifted.")
    if stage1.parameters.get("donor_income_period") != SPI_DONOR_INCOME_YEAR:
        raise ValueError("SPI donor income period drifted.")
    if (
        stage1.parameters.get("income_uprating_variables")
        != SPI_INCOME_UPRATING_VARIABLES
    ):
        raise ValueError("SPI income uprating-variable map drifted.")
    if tuple(stage1.parameters.get("outputs", ())) != SPI_INCOME_QRF_OUTPUT_COLUMNS:
        raise ValueError("SPI income stage-1 outputs drifted.")
    initialization = dict(stage1.parameters.get("initialize_frs_channel_columns", {}))
    if initialization != SPI_SPINE_FRS_CHANNEL_INITIALIZATION:
        raise ValueError("SPI income FRS-channel initialization map drifted.")
    if tuple(stage2.parameters.get("predictors", ())) != SPI_SPINE_STAGE2_PREDICTORS:
        raise ValueError("SPI income stage-2 predictors drifted.")
    if stage2.parameters.get("target_population") != SPI_SPINE_STAGE2_TARGET_POPULATION:
        raise ValueError("SPI income stage-2 target population drifted.")
    if tuple(stage2.parameters.get("outputs", ())) != SPI_SPINE_STAGE2_OUTPUT_COLUMNS:
        raise ValueError("SPI income stage-2 outputs drifted.")
    reviewed_absent = stage2.parameters.get("reviewed_absent_outputs", {})
    if set(reviewed_absent) != set(SPI_STAGE2_REVIEWED_ABSENT_OUTPUTS):
        raise ValueError("SPI income stage-2 reviewed-absent outputs drifted.")
    if (
        tuple(effective_mass.parameters.get("columns", ()))
        != SPI_SPINE_EFFECTIVE_MASS_COLUMNS
    ):
        raise ValueError("SPI income effective-mass columns drifted.")
    if (
        effective_mass.parameters.get("minimum_nondefault_mass_share")
        != DEFAULT_MINIMUM_NONDEFAULT_MASS_SHARE
    ):
        raise ValueError("SPI income effective-mass floor drifted.")
    if effective_mass.parameters.get("fail_below_floor") is not True:
        raise ValueError("SPI income effective-mass gate must fail below the floor.")
    if (
        effective_mass.parameters.get("required_support_channel")
        != SPI_SYNTHETIC_SUPPORT_CHANNEL
    ):
        raise ValueError("SPI income effective-mass support channel drifted.")
    resample = _optional_operation(stage, "resample_band_donor_leaves")
    if resample is not None:
        expected = {
            "carrier_column": PERSON_IS_SPI_INCOME_BAND_CARRIER,
            "band_column": SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
            "band_lower_bounds": list(SPI_INCOME_BAND_DONOR_LOWER_BOUNDS),
            "pool": SPI_SPINE_BAND_DONOR_POOL,
            "regional_pool_minimum": SPI_SPINE_BAND_DONOR_REGIONAL_POOL_MINIMUM,
            "age_pool_minimum": SPI_SPINE_BAND_DONOR_AGE_POOL_MINIMUM,
            "weighting": "FACT",
            "with_replacement": True,
            "draw": SPI_SPINE_BAND_DONOR_DRAW,
            "draw_key": SPI_INCOME_BAND_CARRIER_KEY_COLUMN,
            "salt": SPI_INCOME_BAND_DONOR_LEAF_DRAW_SALT,
            "outputs": "stage-1 outputs, uprated as the stage-1 draws",
            "seed": seed + 2,
        }
        actual = dict(resample.parameters)
        if actual != expected:
            drifted = sorted(
                key
                for key in {*actual, *expected}
                if actual.get(key) != expected.get(key)
            )
            raise ValueError(
                "SPI income resample_band_donor_leaves declaration drifted from "
                f"the reviewed mapping on parameter(s) {drifted}."
            )
    for kind, reviewed in (
        ("draw_spi_donor_ages_by_population", SPI_SPINE_DONOR_AGE_DRAW),
        (
            "zero_pension_age_reports_below_state_pension_age",
            SPI_SPINE_STATE_PENSION_AGE_GUARD,
        ),
        (
            "floor_spi_employment_pay_at_minimum_wage",
            SPI_SPINE_EMPLOYMENT_PAY_FLOOR,
        ),
        (SPI_DOMINANT_REDRAW_OPERATION, SPI_SPINE_DOMINANT_DRAW_REDRAW),
    ):
        operation = _optional_operation(stage, kind)
        if operation is None:
            continue
        actual = dict(operation.parameters)
        if actual != dict(reviewed):
            drifted = sorted(
                key
                for key in {*actual, *reviewed}
                if actual.get(key) != reviewed.get(key)
            )
            raise ValueError(
                f"SPI income {kind} declaration drifted from the reviewed mapping "
                f"on parameter(s) {drifted}."
            )


def _operation(stage: SourceStageSpec, kind: str):
    matches = [operation for operation in stage.operations if operation.kind == kind]
    if len(matches) != 1:
        raise ValueError(
            f"Stage {stage.stage!r} must declare exactly one {kind!r} operation."
        )
    return matches[0]


def _optional_operation(stage: SourceStageSpec, kind: str):
    matches = [operation for operation in stage.operations if operation.kind == kind]
    if len(matches) > 1:
        raise ValueError(
            f"Stage {stage.stage!r} must declare at most one {kind!r} operation."
        )
    return matches[0] if matches else None


def _assert_identity_matches_artifact(
    evidence: Mapping[str, object],
    artifact: Mapping[str, Any],
) -> None:
    if evidence["sha256"] != artifact["sha256"]:
        raise ValueError(
            f"FRS tab {artifact['locator']!r} hashes to {evidence['sha256']}, "
            f"not the pinned {artifact['sha256']}."
        )
    if evidence["size_bytes"] != artifact["size_bytes"]:
        raise ValueError(
            f"FRS tab {artifact['locator']!r} is {evidence['size_bytes']} bytes, "
            f"not the pinned {artifact['size_bytes']}."
        )


__all__ = [
    "EMPLOYER_PENSION_CONTRIBUTIONS_COLUMN",
    "UK_FRS_HMRC_SPINE_LEAF_OUTPUT_COLUMNS",
    "UK_FRS_HMRC_SPINE_LEAVES_STAGE_NAME",
    "UK_HMRC_SPI_INCOME_SPINE_STAGE_NAME",
    "UK_HMRC_SPI_SPINE_REPLAY_REPORT_KIND",
    "UK_SPI_INCOME_SPINE_NONNEGATIVE_OUTPUT_COLUMNS",
    "UK_SPI_INCOME_SPINE_OUTPUT_COLUMNS",
    "UK_SPI_INCOME_SPINE_REWRITE_COLUMNS",
    "UK_SPI_SUPPORT_CHANNEL_OUTPUT_COLUMNS",
    "UKFRSHMRCSpineLeavesResult",
    "UKFRSHMRCSpineLeavesStageTransform",
    "UKSPIIncomeSpineResult",
    "UKSPIIncomeSpineStageTransform",
    "UKSPISupportChannelStageTransform",
    "uk_spi_support_mass_change_reason",
]
