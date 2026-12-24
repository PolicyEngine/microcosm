"""UK SPI support rows for enhanced-FRS style imputations.

The enhanced FRS pipeline creates a zero-weight FRS copy, fills that copy with
SPI-trained income imputations, and lets calibration upweight those synthetic
high-income rows where they help fit SPI targets. These helpers keep that
structural step in Microcosm while preserving source-household lineage for
row-wise local geography.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import (
    binomial_share_tolerance,
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.geographic_clones import (
    SOURCE_YEAR_COLUMN,
    UK_GEOGRAPHIC_SOURCE_COLUMNS,
    ladder_clone_index_column,
)
from microcosm.build.uk_runtime.hmrc_income import (
    HMRC_SPI_ASSESSABLE_INCOME_COLUMN,
)
from microcosm.build.uk_runtime.support_channel_names import (
    SPI_SUPPORT_COPY_ID_FIELD,
)
from microcosm.build.uk_runtime.terminal_gates import (
    UKZeroWeightStratumDeclaration,
    uk_zero_weight_strata_gate,
)
from microcosm.frame import (
    MassChangeRecord,
    WeightKind,
    Weights,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

BASE_FRS_SUPPORT_CHANNEL = "frs"
SPI_SYNTHETIC_SUPPORT_CHANNEL = "spi"
UK_SPI_SUPPORT_STAGE_NAME = "spi_support_channel"
#: The copy-id field the SPI copies (ordinal 1) and the income band donors
#: (ordinal 2) take (microcosm#931).
#: The id rule the stage manifest restates.
SPI_SUPPORT_ID_REMAPPING = (
    "copy-id table field spi_support_channel; the SPI copy takes every entity "
    "id + 1 x the field's radix (10**11)"
)
#: The SPI share's numerator: the channel copies each household with
#: probability min(1, this x the rung's sample fraction / the distinct source
#: households entering the stage from its survey year), so it holds about this
#: many copies a survey year at full scale (microcosm#931). A table that pools
#: several FRS years copies each year at its own share, so every year holds
#: about this many copies whatever its sample size (microcosm#1765).
DEFAULT_SPI_SUPPORT_HOUSEHOLDS = 10_000
#: The salt the share's inclusion uniforms are keyed under, with the stage's
#: declared seed, on each household's own id (microcosm#931).
SPI_SUPPORT_INCLUSION_SALT = "spi_support_channel:inclusion"
#: The rule the share's zero-weight gate is bounded by: the share plus the
#: repo's binomial band at the declared sigma
#: (:func:`~microcosm.build.stochastic_assignment.binomial_share_tolerance`).
SPI_SHARE_GATE_RULE = "binomial_share_band"
#: The allocation stratum derived from the household's geographic clone
#: index (``geographic_clones.ladder_clone_index_column("household")``, the
#: ``geographic_support`` branch of the UK copy lineage; microcosm#931): where
#: the frame carries the index, the prior allocation's strata split by it, so
#: each clone keeps its own mass. For the allocation only and never
#: written to the frame.
SPI_GEOGRAPHIC_CLONE_STRATUM_COLUMN = "household_geographic_clone_stratum"
DEFAULT_SPI_PRIOR_MASS_SHARE = 0.5
HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN = "household_is_spi_synthetic"
SPI_REPLACEMENT_STRATA_COLUMNS = (
    "clone_index",
    "household_is_capital_gains_clone",
    "region",
)
SPI_PRIOR_MASS_CHANGE_REASON = (
    "Allocate 50% of certified UK national household prior mass to the "
    "rebuilt 2023-24 SPI support channel; total national mass is conserved."
)
#: The allocation stratum that separates households with a member at or over
#: State Pension age (microcosm#1069). It is derived for the allocation only and
#: never written to the frame.
SPI_PENSION_AGE_STRATUM_COLUMN = "household_has_state_pension_age_member"

SPI_INCOME_COMPONENT_COLUMNS = (
    "employment_income",
    "self_employment_income",
    "savings_interest_income",
    "dividend_income",
    "private_pension_income",
    "property_income",
    "other_investment_income",
)

# Mirrors the eFRS SPI-trained first-stage QRF output surface. Gift Aid and
# qualifying investment gifts are relief variables, not income components, but
# they need to be drawn jointly with high-income SPI rows.
SPI_INCOME_IMPUTATION_COLUMNS = SPI_INCOME_COMPONENT_COLUMNS + (
    "gift_aid",
    "charitable_investment_gifts",
)
SPI_HMRC_EMPLOYED_INCOME_COLUMN = "hmrc_spi_employed_income"
SPI_HMRC_OTHER_INCOME_COLUMN = "hmrc_spi_other_income"
SPI_HMRC_STATE_PENSION_INCOME_COLUMN = "hmrc_spi_state_pension_income"
SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN = "hmrc_spi_total_earned_income"
SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN = "hmrc_spi_total_investment_income"
SPI_HMRC_PAY_COLUMN = "hmrc_spi_pay"
SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN = "hmrc_spi_employment_benefits"
SPI_HMRC_EMPLOYMENT_EXPENSES_COLUMN = "hmrc_spi_employment_expenses"
SPI_HMRC_INCAPACITY_BENEFIT_INCOME_COLUMN = "hmrc_spi_incapacity_benefit_income"
SPI_HMRC_OTHER_SOCIAL_SECURITY_INCOME_COLUMN = "hmrc_spi_other_social_security_income"
SPI_HMRC_TAXABLE_TERMINATION_PAY_COLUMN = "hmrc_spi_taxable_termination_pay"
SPI_HMRC_UNEMPLOYMENT_BENEFIT_INCOME_COLUMN = "hmrc_spi_unemployment_benefit_income"
SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN = (
    "hmrc_spi_miscellaneous_employment_income"
)
SPI_HMRC_EMPLOYED_INCOME_LEAF_COLUMNS = (
    SPI_HMRC_PAY_COLUMN,
    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
    SPI_HMRC_EMPLOYMENT_EXPENSES_COLUMN,
    SPI_HMRC_INCAPACITY_BENEFIT_INCOME_COLUMN,
    SPI_HMRC_OTHER_SOCIAL_SECURITY_INCOME_COLUMN,
    SPI_HMRC_TAXABLE_TERMINATION_PAY_COLUMN,
    SPI_HMRC_UNEMPLOYMENT_BENEFIT_INCOME_COLUMN,
    SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN,
)

# These are source leaves drawn jointly by the first-stage QRF.  TI itself is
# deliberately absent: the documented accounting aggregates below are derived
# after every draw so the identity cannot drift stochastically.
SPI_HMRC_QRF_AUXILIARY_COLUMNS = (
    *SPI_HMRC_EMPLOYED_INCOME_LEAF_COLUMNS,
    SPI_HMRC_OTHER_INCOME_COLUMN,
    SPI_HMRC_STATE_PENSION_INCOME_COLUMN,
)
SPI_HMRC_DERIVED_AUXILIARY_COLUMNS = (
    SPI_HMRC_EMPLOYED_INCOME_COLUMN,
    SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN,
    SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN,
    HMRC_SPI_ASSESSABLE_INCOME_COLUMN,
)
#: Residential finance costs restricted by ITTOIA 2005 s. 272A: the tape's
#: LLIR_RESTRICT_AMT_TOT, "restricted land property finance cost (tax relief is
#: included in TAX_CRED)" (SPI Public Use Tape documentation, 2022-23 and
#: 2023-24). Drawn last, so it conditions on every income leaf and leaves every
#: earlier draw where it was (microcosm#1106).
SPI_PROPERTY_FINANCE_COSTS_COLUMN = "property_finance_costs"
#: The year's trading profit before losses brought forward (PROFITS less
#: CAPALL, floored at zero) and the losses brought forward themselves (LOSSBF),
#: drawn after every other leaf so every earlier draw stays where it was. The
#: stage moves the losses out of self_employment_income, which the chain
#: still draws net of them, into loss_relief and the Class 4 losses brought
#: forward, then drops both draws (uk-data#528, microcosm#1095).
SPI_PROFIT_BEFORE_LOSSES_DRAW_COLUMN = "spi_profit_before_losses_draw"
SPI_LOSSES_BROUGHT_FORWARD_DRAW_COLUMN = "spi_losses_brought_forward_draw"
SPI_LOSS_DRAW_COLUMNS = (
    SPI_PROFIT_BEFORE_LOSSES_DRAW_COLUMN,
    SPI_LOSSES_BROUGHT_FORWARD_DRAW_COLUMN,
)
SPI_INCOME_QRF_OUTPUT_COLUMNS = (
    *(
        column
        for column in SPI_INCOME_IMPUTATION_COLUMNS
        if column != "employment_income"
    ),
    *SPI_HMRC_QRF_AUXILIARY_COLUMNS,
    SPI_PROPERTY_FINANCE_COSTS_COLUMN,
    *SPI_LOSS_DRAW_COLUMNS,
)

# The enhanced-FRS FRS-only stage uses these six income predictors. OTHERINV
# is a first-stage SPI draw and HMRC accounting component. The FRS base
# carries `other_investment_income` only from its gilt accounts (microcosm#1418,
# NS&I being interest since microcosm#1428), not OTHERINV's concept, so it stays
# out of second-stage training.
FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS = (
    "employment_income",
    "self_employment_income",
    "savings_interest_income",
    "dividend_income",
    "private_pension_income",
    "property_income",
)

FRS_ONLY_SPI_FILL_PREDICTOR_COLUMNS = (
    "age",
    "gender",
    "region",
    *FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS,
)

# Mirrors the eFRS second-stage FRS-only QRF output surface. These fields are
# replaced on SPI support rows so high-income synthetic rows do not retain a
# random middle-income FRS donor's benefit receipt or pension behavior.
FRS_ONLY_SPI_FILL_PERSON_COLUMNS = (
    "employee_pension_contributions",
    "employer_pension_contributions",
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
    "incapacity_benefit_reported",
    "maternity_allowance_reported",
    "winter_fuel_allowance_reported",
    "council_tax_benefit_reported",
    "jsa_contrib_reported",
    "jsa_income_reported",
    "esa_contrib_reported",
    "esa_income_reported",
    # uk-data#528: the year's trading loss, which the SPI tape does not
    # carry; a redrawn row with a positive profit keeps none (microcosm#1095).
    "trading_loss",
    # The owner-manager inputs the root stage reads from the FRS job tab, which
    # the tape does not carry: drawn last, in this order, so each flag follows
    # the drawn incomes and the ones before it, then held to the root stage's
    # rules (microcosm#1095; María's ruling of 2026-10-16).
    "stands_as_sole_owner_or_partner_of_company",
    "is_engaged_in_owned_company_trade",
    "owned_company_is_main_employment",
    "owned_company_carries_on_trade",
    "owned_company_carries_on_property_business",
    "owned_company_income_share",
)
#: The owner-manager flags among the FRS-only fill's outputs: drawn as 0 or 1
#: (the fill's zero regime gate) and stored as booleans again.
FRS_ONLY_SPI_FILL_OWNER_MANAGER_FLAGS = (
    "stands_as_sole_owner_or_partner_of_company",
    "is_engaged_in_owned_company_trade",
    "owned_company_is_main_employment",
    "owned_company_carries_on_trade",
    "owned_company_carries_on_property_business",
)

_PERSON_ID_COLUMNS = (
    "person_id",
    "person_household_id",
    "person_benunit_id",
)
_BENUNIT_ID_COLUMNS = ("benunit_id",)
_HOUSEHOLD_ID_COLUMNS = ("household_id",)


@dataclass(frozen=True)
class UKSPISupportResult:
    """UK entity tables with an enhanced-FRS SPI support channel."""

    person: pd.DataFrame
    benunit: pd.DataFrame
    household: pd.DataFrame
    id_multiplier: int
    spi_household_ids: tuple[Any, ...]
    household_weight_kind: WeightKind | None = None
    mass_log: tuple[MassChangeRecord, ...] = ()
    replaced_spi_households: int = 0
    spi_prior_mass_share: float = 0.0
    pension_age_spi_prior_mass_share: float | None = None
    state_pension_age: int | None = None
    pension_age_allocation: Mapping[str, float] | None = None
    #: The share's draw (microcosm#931): the expected copy count it was given,
    #: the distinct source households it counted and the probability it drew
    #: at. Copying every household draws at one and counts nothing; named
    #: copies (the tests-only replace path) record none of the three. The
    #: expected count is the declared count times the survey years the
    #: households pool, which ``spi_source_years`` records; each year draws at
    #: its own probability, and the probability recorded is their mean over
    #: the source households (microcosm#1765).
    expected_spi_households: float | None = None
    spi_source_households: int | None = None
    spi_inclusion_probability: float | None = None
    spi_source_years: int | None = None
    #: The frame's geographic clone count ``K``, which the prior allocation
    #: reads from ``household_clone_index``: one more than the largest index,
    #: one on a household table without the column (microcosm#931).
    clone_count: int = 1
    #: The allocation's positive-mass source-year cells that the share left
    #: without a copy; their stratum's other copies carry their SPI share. Zero
    #: on a one-year table, which has no year cells (microcosm#1765).
    spi_source_year_cells_without_copy: int = 0

    @property
    def n_spi_households(self) -> int:
        return len(self.spi_household_ids)


@fragmentation_warnings_silenced()
def create_uk_spi_support_tables(
    *,
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    expected_spi_households: float | None = DEFAULT_SPI_SUPPORT_HOUSEHOLDS,
    seed: int = 42,
    source_year: int | None = None,
    selected_household_ids: Sequence[Any] | None = None,
) -> UKSPISupportResult:
    """Create a zero-weight SPI support copy from UK single-year tables.

    The base FRS channel keeps all original rows and weights. The SPI support
    channel contains a sampled FRS copy with remapped IDs, zero household
    weights, ``household_is_spi_synthetic=True``, and source-household lineage
    columns that deliberately point back to the original FRS household. Keeping
    that lineage stable prevents long local-geography support summaries from
    counting the SPI copy as additional independent FRS support.

    The copies are a keyed Bernoulli share (microcosm#931): with ``pi_y =
    min(1, expected_spi_households / N_y)``, where ``N_y`` counts the distinct
    ``source_household_id`` values of the incoming households of survey year
    ``y`` (their true sources, so geographic clones count once; one year
    without a ``source_year`` column), each household is copied when its
    year's ``pi_y`` is one or its uniform, keyed on its own ``household_id``
    under ``seed`` and :data:`SPI_SUPPORT_INCLUSION_SALT`, falls below it
    (:func:`spi_share_inclusion`). The copy count is about
    ``expected_spi_households`` per year and clone, and the copies keep frame
    order. A table that pools several FRS years so holds about as many copies
    of each year, whatever the year's sample size. Each year's copies carry
    the SPI share of their own year's base mass
    (:func:`_allocate_spi_prior_mass`), so where the years hold equal shares
    of the mass, as the pool scales them, a copy weighs about the same in
    every year (microcosm#1765). The probability recorded is the years' mean
    over the source households, ``sum_y N_y x pi_y / N``.
    ``None`` copies every household; ``selected_household_ids`` names them
    instead (the tests-only replace path).

    Each copy's five id columns take ``id + radix``, the declared radix of the
    copy-id table's ``spi_support_channel`` field (:data:`SPI_SUPPORT_ID_REMAPPING`),
    so every incoming id must sit below it (microcosm#931).
    """

    # The person and benefit-unit tables are only read: each channel's rows
    # are cloned and joined below. The lineage helper copies the households
    # it adds source columns to.
    person_frame = person
    benunit_frame = benunit
    household_frame = _prepare_household_lineage(
        household,
        source_year=source_year,
    )
    _validate_uk_support_inputs(person_frame, benunit_frame, household_frame)
    _reject_metadata_collisions(person_frame, benunit_frame, household_frame)

    for column, values in (
        ("household_id", household_frame["household_id"]),
        ("person_id", person_frame["person_id"]),
        ("person_household_id", person_frame["person_household_id"]),
        ("person_benunit_id", person_frame["person_benunit_id"]),
        ("benunit_id", benunit_frame["benunit_id"]),
    ):
        copy_id_table.require_below(
            values, SPI_SUPPORT_COPY_ID_FIELD, what=f"incoming {column} values"
        )

    expected = source_households = inclusion_probability = source_years = None
    if selected_household_ids is not None:
        selected_household_ids = _validate_selected_household_ids(
            household_frame,
            selected_household_ids,
        )
    elif expected_spi_households is None:
        selected_household_ids = tuple(household_frame["household_id"].tolist())
        inclusion_probability = 1.0
    else:
        per_year = _expected_spi_households(expected_spi_households)
        year_sources = _source_households_by_year(household_frame)
        source_years = len(year_sources)
        expected = per_year * source_years
        source_households = sum(year_sources.values())
        # Each survey year draws at its own share of the declared count
        # (microcosm#1765).
        year_probabilities = {
            year: min(1.0, per_year / sources) for year, sources in year_sources.items()
        }
        if source_years == 1:
            (inclusion_probability,) = year_probabilities.values()
        else:
            # Their mean over the source households, sum_y min(N_y, E) / N,
            # summed as copy counts so no division is multiplied back.
            inclusion_probability = (
                sum(min(float(sources), per_year) for sources in year_sources.values())
                / source_households
            )
        selected_household_ids = _sample_spi_household_ids(
            household_frame,
            year_probabilities=year_probabilities,
            seed=seed,
        )
    selected_household_set = set(selected_household_ids)
    selected_person = person_frame[
        person_frame["person_household_id"].isin(selected_household_set)
    ]
    selected_benunit_ids = set(selected_person["person_benunit_id"])
    selected_benunit = benunit_frame[
        benunit_frame["benunit_id"].isin(selected_benunit_ids)
    ]

    base_household = _clone_support_frame(
        household_frame,
        entity="household",
        id_columns=_HOUSEHOLD_ID_COLUMNS,
        channel=BASE_FRS_SUPPORT_CHANNEL,
        clone_index=0,
    )
    base_household[HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN] = False

    spi_household = _clone_support_frame(
        household_frame[household_frame["household_id"].isin(selected_household_set)],
        entity="household",
        id_columns=_HOUSEHOLD_ID_COLUMNS,
        channel=SPI_SYNTHETIC_SUPPORT_CHANNEL,
        clone_index=1,
    )
    spi_household["household_weight"] = 0.0
    spi_household[HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN] = True

    base_person = _clone_support_frame(
        person_frame,
        entity="person",
        id_columns=_PERSON_ID_COLUMNS,
        channel=BASE_FRS_SUPPORT_CHANNEL,
        clone_index=0,
    )
    spi_person = _clone_support_frame(
        selected_person,
        entity="person",
        id_columns=_PERSON_ID_COLUMNS,
        channel=SPI_SYNTHETIC_SUPPORT_CHANNEL,
        clone_index=1,
    )

    base_benunit = _clone_support_frame(
        benunit_frame,
        entity="benunit",
        id_columns=_BENUNIT_ID_COLUMNS,
        channel=BASE_FRS_SUPPORT_CHANNEL,
        clone_index=0,
    )
    spi_benunit = _clone_support_frame(
        selected_benunit,
        entity="benunit",
        id_columns=_BENUNIT_ID_COLUMNS,
        channel=SPI_SYNTHETIC_SUPPORT_CHANNEL,
        clone_index=1,
    )

    result = UKSPISupportResult(
        person=pd.concat([base_person, spi_person], ignore_index=True),
        benunit=pd.concat([base_benunit, spi_benunit], ignore_index=True),
        household=pd.concat([base_household, spi_household], ignore_index=True),
        id_multiplier=copy_id_table.radix(SPI_SUPPORT_COPY_ID_FIELD),
        spi_household_ids=selected_household_ids,
        expected_spi_households=expected,
        spi_source_households=source_households,
        spi_inclusion_probability=inclusion_probability,
        spi_source_years=source_years,
    )
    _validate_uk_support_outputs(result.person, result.benunit, result.household)
    return result


def replace_uk_spi_support_tables(
    *,
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    seed: int = 42,
    source_year: int | None = None,
    spi_prior_mass_share: float = DEFAULT_SPI_PRIOR_MASS_SHARE,
    input_weight_kind: WeightKind = WeightKind.DESIGN,
    mass_log: tuple[MassChangeRecord, ...] = (),
    strata_columns: Sequence[str] = SPI_REPLACEMENT_STRATA_COLUMNS,
) -> UKSPISupportResult:
    """Drop one dead SPI channel and rebuild it with conserved positive mass.

    The certified Microcosm UK candidate contains a complete enhanced-FRS base
    plus a zero-weight SPI-synthetic channel. This transform removes that dead
    channel, samples replacement source households within the exact reviewed
    clone/capital-gains/region quotas, rebuilds linked rows once, and allocates
    a fixed share of every stratum's household mass to the new channel. Because
    the source draw is uniform within each stratum, its SPI design weight is the
    stratum's allocated mass divided by its sampled quota; selected donors do
    not propagate their incoming calibrated weights. The allocation advances
    weights to ``IMPORTANCE`` and records a deliberate, factor-one
    :class:`MassChangeRecord`; national and stratum mass never double or
    disappear.

    The rebuilt copies mint their ids in the copy-id table's
    ``spi_support_channel`` field, as the spine stage does, so a base whose
    surviving ids already reach that field (a compact whose ids carry other
    copy or clone offsets) is refused by count rather than given colliding
    ids (microcosm#931). No build calls this path; its tests run on
    synthetic bases.
    """

    if not isinstance(input_weight_kind, WeightKind):
        raise TypeError("input_weight_kind must be a WeightKind.")
    if not isinstance(mass_log, tuple) or any(
        not isinstance(record, MassChangeRecord) for record in mass_log
    ):
        raise TypeError("mass_log must be a tuple of MassChangeRecord.")
    share = float(spi_prior_mass_share)
    if not np.isfinite(share) or not 0.0 < share < 1.0:
        raise ValueError("spi_prior_mass_share must be finite and in (0, 1).")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    # The tables are only read: their surviving rows are selected below.
    person_frame = person
    benunit_frame = benunit
    household_frame = household
    _validate_uk_support_inputs(person_frame, benunit_frame, household_frame)
    if HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN not in household_frame:
        raise ValueError(
            "Certified UK base is missing household_is_spi_synthetic; the "
            "replacement stage requires one explicit existing SPI channel."
        )
    synthetic = _strict_bool_mask(
        household_frame[HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN],
        label=HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN,
    )
    if not synthetic.any():
        raise ValueError(
            "Certified UK base has no SPI-synthetic households to replace."
        )
    incoming_weights = pd.to_numeric(
        household_frame["household_weight"], errors="coerce"
    ).to_numpy(dtype=float, na_value=np.nan)
    if not np.allclose(incoming_weights[synthetic], 0.0, rtol=0.0, atol=0.0):
        raise ValueError(
            "Existing SPI-synthetic households must all have zero incoming "
            "weight before replacement; refusing to discard live population mass."
        )

    stratum_columns = tuple(str(column) for column in strata_columns)
    if not stratum_columns or any(not column for column in stratum_columns):
        raise ValueError("strata_columns must contain non-empty column names.")
    _require_columns(household_frame, stratum_columns, label="household")
    replacement_source_ids = _sample_replacement_household_ids(
        household_frame,
        synthetic=synthetic,
        strata_columns=stratum_columns,
        seed=seed,
    )

    dead_household_ids = set(household_frame.loc[synthetic, "household_id"])
    dead_people = person_frame["person_household_id"].isin(dead_household_ids)
    dead_benunit_ids = set(person_frame.loc[dead_people, "person_benunit_id"])
    surviving_people = person_frame.loc[~dead_people].copy()
    surviving_benunits = benunit_frame.loc[
        ~benunit_frame["benunit_id"].isin(dead_benunit_ids)
    ].copy()
    surviving_households = household_frame.loc[~synthetic].copy()
    surviving_people = _strip_support_metadata(surviving_people, entity="person")
    surviving_benunits = _strip_support_metadata(surviving_benunits, entity="benunit")
    surviving_households = _strip_support_metadata(
        surviving_households,
        entity="household",
    ).drop(columns=[HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN])

    rebuilt = create_uk_spi_support_tables(
        person=surviving_people,
        benunit=surviving_benunits,
        household=surviving_households,
        expected_spi_households=None,
        seed=seed,
        source_year=source_year,
        selected_household_ids=replacement_source_ids,
    )
    allocated = _allocate_spi_prior_mass(
        rebuilt,
        spi_prior_mass_share=share,
        input_weight_kind=input_weight_kind,
        mass_log=mass_log,
        strata_columns=stratum_columns,
    )
    return UKSPISupportResult(
        person=allocated.person,
        benunit=allocated.benunit,
        household=allocated.household,
        id_multiplier=allocated.id_multiplier,
        spi_household_ids=allocated.spi_household_ids,
        household_weight_kind=allocated.household_weight_kind,
        mass_log=allocated.mass_log,
        replaced_spi_households=int(synthetic.sum()),
        spi_prior_mass_share=share,
        clone_count=allocated.clone_count,
        spi_source_year_cells_without_copy=(
            allocated.spi_source_year_cells_without_copy
        ),
    )


@fragmentation_warnings_silenced()
def build_uk_spi_support_channel(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    *,
    expected_spi_households: float | None = DEFAULT_SPI_SUPPORT_HOUSEHOLDS,
    seed: int = 42,
    source_year: int | None = None,
    spi_prior_mass_share: float = DEFAULT_SPI_PRIOR_MASS_SHARE,
    strata_columns: Sequence[str] = ("region",),
    input_weight_kind: WeightKind = WeightKind.DESIGN,
    mass_log: tuple[MassChangeRecord, ...] = (),
    zero_weight_declarations: (
        Sequence[UKZeroWeightStratumDeclaration] | Sequence[Mapping[str, Any]]
    ) = (),
    pension_age_share: float | None = None,
    state_pension_age: int | None = None,
) -> UKSPISupportResult:
    """Stack the E7 SPI support channel and allocate prior mass by stratum.

    The channel is the keyed Bernoulli share of
    :func:`create_uk_spi_support_tables`. A zero-weight declaration given as
    a mapping may bound its stratum by ``maximum_zero_weight_rows_rule``
    instead of a fixed maximum; the rule is resolved after the draw, over the
    ``n`` household rows entering the stage, to ``min(n, ceil(n x (pi +
    band)))`` (:func:`spi_share_gate_maximum`), and the gate then runs as for
    any declaration.

    With ``pension_age_share`` the strata also split households with a member
    at or over ``state_pension_age`` from the rest, and the SPI channel takes
    that share of the pension-age strata's mass (``spi_prior_mass_share`` of
    the others). The channel's households are drawn unweighted with one weight
    per region, and their adults carry incomes drawn from the tape, mostly
    taxpayers' on the 2022-23 tape, so without the split the channel holds more
    pension-age mass than the FRS design gives pension-age households
    (microcosm#1069). The 2023-24 tape adds a supplementary sample of State
    Pension recipients, most of them not taxpayers (microcosm#1879). Where the
    frame carries geographic clones, the strata split by clone as well, and a
    clone's stratum that the share left without a copy refuses the stage
    (:func:`_allocate_spi_prior_mass`).
    """

    if not isinstance(input_weight_kind, WeightKind):
        raise TypeError("input_weight_kind must be a WeightKind.")
    if not isinstance(mass_log, tuple) or any(
        not isinstance(record, MassChangeRecord) for record in mass_log
    ):
        raise TypeError("mass_log must be a tuple of MassChangeRecord.")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    share = float(spi_prior_mass_share)
    if not np.isfinite(share) or not 0.0 < share < 1.0:
        raise ValueError("spi_prior_mass_share must be finite and in (0, 1).")
    stratum_columns = tuple(str(column) for column in strata_columns)
    if not stratum_columns or any(not column for column in stratum_columns):
        raise ValueError("strata_columns must contain non-empty column names.")
    if pension_age_share is not None:
        pension_share = float(pension_age_share)
        if not np.isfinite(pension_share) or not 0.0 < pension_share < 1.0:
            raise ValueError("pension_age_share must be finite and in (0, 1).")
        if not isinstance(state_pension_age, int) or state_pension_age <= 0:
            raise ValueError(
                "pension_age_share needs a positive integer state_pension_age."
            )
        if SPI_PENSION_AGE_STRATUM_COLUMN in stratum_columns:
            raise ValueError(
                f"{SPI_PENSION_AGE_STRATUM_COLUMN} is derived by the allocation; "
                "do not pass it as a stratum column."
            )
    # The clone strata are checked on the incoming households, so a refusal
    # counts them rather than them and their copies.
    _geographic_clone_strata(household)

    stacked = create_uk_spi_support_tables(
        person=person,
        benunit=benunit,
        household=household,
        expected_spi_households=expected_spi_households,
        seed=seed,
        source_year=source_year,
    )
    declarations = _coerce_zero_weight_declarations(
        zero_weight_declarations,
        inclusion_probability=stacked.spi_inclusion_probability,
        household_rows=len(household),
    )
    if declarations:
        gate = uk_zero_weight_strata_gate(
            stacked.household,
            declarations=declarations,
        )
        if not gate.passed:
            raise ValueError(
                f"UK SPI support zero-weight gate failed: {list(gate.failures)}."
            )
    if pension_age_share is None:
        return _allocate_spi_prior_mass(
            stacked,
            spi_prior_mass_share=share,
            input_weight_kind=input_weight_kind,
            mass_log=mass_log,
            strata_columns=stratum_columns,
        )
    pension_age = _households_with_member_at_or_over(
        stacked.person, stacked.household, age=int(state_pension_age)
    )
    flagged = replace(
        stacked,
        household=stacked.household.assign(
            **{SPI_PENSION_AGE_STRATUM_COLUMN: pension_age}
        ),
    )
    allocated = _allocate_spi_prior_mass(
        flagged,
        spi_prior_mass_share=share,
        input_weight_kind=input_weight_kind,
        mass_log=mass_log,
        strata_columns=(*stratum_columns, SPI_PENSION_AGE_STRATUM_COLUMN),
        pension_age_share=float(pension_age_share),
    )
    return replace(
        allocated,
        household=allocated.household.drop(columns=[SPI_PENSION_AGE_STRATUM_COLUMN]),
        state_pension_age=int(state_pension_age),
    )


def _households_with_member_at_or_over(
    person: pd.DataFrame, household: pd.DataFrame, *, age: int
) -> np.ndarray:
    """True where a household has a member aged ``age`` or over."""

    _require_columns(person, ("person_household_id", "age"), label="person")
    ages = pd.to_numeric(person["age"], errors="coerce")
    if ages.isna().any():
        raise ValueError("person.age must be numeric to form the pension-age strata.")
    members = set(person.loc[ages.ge(age), "person_household_id"])
    return household["household_id"].isin(members).to_numpy(dtype=bool)


@fragmentation_warnings_silenced()
def fill_support_channel_from_source(
    frame: pd.DataFrame,
    donor: pd.DataFrame,
    *,
    entity: str,
    columns: Sequence[str],
    channel: str = SPI_SYNTHETIC_SUPPORT_CHANNEL,
    donor_id_column: str | None = None,
    fill_missing_columns_with: Any = 0.0,
) -> pd.DataFrame:
    """Fill selected columns on one support channel from source-keyed values.

    ``donor`` should contain one row per original source entity ID, such as a
    QRF prediction frame keyed by original ``person_id``. Rows outside
    ``channel`` are left unchanged. Missing target columns are initialized to
    ``fill_missing_columns_with`` before the channel-specific update, matching
    the eFRS treatment of SPI-only variables such as charitable-giving fields.
    """

    entity = _require_entity(entity)
    values = tuple(columns)
    if not values:
        raise ValueError("columns must include at least one column name.")
    invalid_columns = [
        column for column in values if not isinstance(column, str) or not column
    ]
    if invalid_columns:
        raise ValueError("columns must be non-empty strings.")

    donor_id_column = donor_id_column or _entity_id_column(entity)
    missing_donor = sorted({donor_id_column, *values} - set(donor.columns))
    if missing_donor:
        raise ValueError(f"donor is missing column(s): {missing_donor}.")
    if donor[donor_id_column].isna().any():
        raise ValueError(f"donor.{donor_id_column} contains missing values.")
    if donor[donor_id_column].duplicated().any():
        raise ValueError(
            f"donor.{donor_id_column} must be unique; a row repeats an earlier "
            "row's id."
        )

    channel_column = support_channel_column(entity)
    source_id_column = support_source_id_column(entity)
    missing_frame = sorted({channel_column, source_id_column} - set(frame.columns))
    if missing_frame:
        raise ValueError(
            f"frame is missing support metadata column(s): {missing_frame}."
        )

    out = copy_for_pandas_writes(frame)
    for column in values:
        if column not in out.columns:
            out[column] = fill_missing_columns_with

    mask = out[channel_column] == channel
    if not mask.any():
        raise ValueError(f"frame has no rows in support channel {channel!r}.")

    donor_indexed = donor.set_index(donor_id_column, drop=False)
    source_ids = out.loc[mask, source_id_column]
    if (~source_ids.isin(donor_indexed.index)).any():
        raise ValueError(
            "donor is missing source ID value(s) required by the support "
            "channel: channel rows name a source it lacks."
        )

    aligned = donor_indexed.loc[source_ids.to_numpy()]
    for column in values:
        out.loc[mask, column] = aligned[column].to_numpy()
    return out


def _coerce_zero_weight_declarations(
    declarations: Sequence[UKZeroWeightStratumDeclaration]
    | Sequence[Mapping[str, Any]],
    *,
    inclusion_probability: float | None,
    household_rows: int,
) -> tuple[UKZeroWeightStratumDeclaration, ...]:
    """The declarations as the gate takes them, each rule resolved to a maximum."""

    materialized: list[UKZeroWeightStratumDeclaration] = []
    for declaration in declarations:
        if isinstance(declaration, UKZeroWeightStratumDeclaration):
            materialized.append(declaration)
        elif isinstance(declaration, Mapping):
            fields = dict(declaration)
            rule = fields.pop("maximum_zero_weight_rows_rule", None)
            if rule is not None:
                if "maximum_zero_weight_rows" in fields:
                    raise ValueError(
                        f"UK zero-weight stratum {fields.get('name')!r} declares "
                        "both a maximum and a maximum rule."
                    )
                fields["maximum_zero_weight_rows"] = spi_share_gate_maximum(
                    rule,
                    inclusion_probability=inclusion_probability,
                    household_rows=household_rows,
                )
            materialized.append(UKZeroWeightStratumDeclaration(**fields))
        else:
            raise TypeError(
                "zero_weight_declarations must contain "
                "UKZeroWeightStratumDeclaration instances or mappings."
            )
    return tuple(materialized)


def spi_share_gate_maximum(
    rule: Mapping[str, Any],
    *,
    inclusion_probability: float | None,
    household_rows: int,
) -> int:
    """The SPI share gate's maximum: ``min(n, ceil(n x (pi + band(pi, n))))``.

    ``n`` is the household rows entering the stage and ``pi`` the share's
    inclusion probability: on a table that pools survey years, the years'
    mean, where the count's variance is at most the binomial one at that
    mean, so the band still holds (microcosm#1765). ``rule`` is
    ``{"rule": "binomial_share_band", "sigma": s}``: the band is the repo's
    binomial band at ``s`` standard errors (:func:`~microcosm.build.
    stochastic_assignment.binomial_share_tolerance`), so a share drawn at
    ``pi`` passes unless its count lies more than ``s`` standard errors above
    ``n x pi`` (microcosm#931).
    """

    if (
        not isinstance(rule, Mapping)
        or set(rule) != {"rule", "sigma"}
        or rule["rule"] != SPI_SHARE_GATE_RULE
    ):
        raise ValueError(
            "A zero-weight maximum rule must be {'rule': "
            f"{SPI_SHARE_GATE_RULE!r}, 'sigma': <positive number>}}."
        )
    sigma = rule["sigma"]
    if (
        isinstance(sigma, bool)
        or not isinstance(sigma, int | float)
        or not math.isfinite(sigma)
        or sigma <= 0
    ):
        raise ValueError("A zero-weight maximum rule's sigma must be positive.")
    if inclusion_probability is None:
        raise ValueError(
            "A zero-weight maximum rule needs the SPI share's inclusion "
            "probability; named copies are not a share."
        )
    rows = int(household_rows)
    probability = float(inclusion_probability)
    band = binomial_share_tolerance(target=probability, rows=rows, sigma=float(sigma))
    return min(rows, math.ceil(rows * (probability + band)))


def spi_share_inclusion(
    household_ids: Sequence[object] | np.ndarray,
    *,
    inclusion_probability: float,
    seed: int,
) -> np.ndarray:
    """Which households the SPI share copies: ``True`` where one is drawn.

    A household is drawn when ``inclusion_probability`` is one, or when its
    uniform, keyed on its own integer id under ``seed`` and
    :data:`SPI_SUPPORT_INCLUSION_SALT`, falls below it. Each household's draw
    reads its id, the seed, the salt and the probability alone, so permuting
    the rows, or adding other households at the same probability, leaves it
    unchanged; a geographic clone's id carries its clone, so each clone draws
    on its own (microcosm#931). At one no uniform is read, since an integer
    over ``2**64`` can round up to one.
    """

    keys = integer_record_keys(household_ids, label=UK_SPI_SUPPORT_STAGE_NAME)
    probability = float(inclusion_probability)
    if not math.isfinite(probability) or not 0.0 < probability <= 1.0:
        raise ValueError("The SPI share's inclusion probability must lie in (0, 1].")
    if probability >= 1.0:
        return np.ones(keys.size, dtype=bool)
    uniforms = stable_identity_uniforms(
        keys, seed=seed, salt=SPI_SUPPORT_INCLUSION_SALT
    )
    return uniforms < probability


def support_channel_column(entity: str) -> str:
    """Return the entity-prefixed support-channel column name."""

    return f"{_require_entity(entity)}_support_channel"


def support_clone_index_column(entity: str) -> str:
    """Return the entity-prefixed support-clone-index column name."""

    return f"{_require_entity(entity)}_support_clone_index"


def support_source_id_column(entity: str) -> str:
    """Return the entity-prefixed original-ID provenance column name."""

    return f"{_require_entity(entity)}_source_id"


@fragmentation_warnings_silenced()
def _clone_support_frame(
    frame: pd.DataFrame,
    *,
    entity: str,
    id_columns: tuple[str, ...],
    channel: str,
    clone_index: int,
) -> pd.DataFrame:
    """Copy rows into a support channel; clone ``k >= 1`` mints its ids.

    The copy's id columns take ``id + k x radix`` in the copy-id table's
    ``spi_support_channel`` field (the SPI copy at 1, the income band donor at
    2), which refuses an ordinal outside the field, an id already carrying
    one and an int64 overflow; ``{entity}_source_id`` keeps the row's own id.
    """

    clone = copy_for_pandas_writes(frame)
    source_id = support_source_id_column(entity)
    clone[source_id] = clone[_entity_id_column(entity)].to_numpy()
    clone[support_channel_column(entity)] = channel
    clone[support_clone_index_column(entity)] = clone_index
    for column in id_columns:
        clone[column] = _remap_ids(clone[column].to_numpy(), clone_index=clone_index)
    return clone


@fragmentation_warnings_silenced()
def _prepare_household_lineage(
    household: pd.DataFrame,
    *,
    source_year: int | None,
) -> pd.DataFrame:
    """The households with their source columns.

    On the clone-first spine, geographic_expand writes every household's
    source columns before this stage runs, and a clone's own ids are not its
    source, so a household table carrying the geographic clone index must
    carry all three and is refused, by column name alone, if it lacks any
    (microcosm#931). A table without the clone index (the replacement path's
    certified bases and unit fixtures) defaults the missing ones from its own
    ids, as before: each household its own source.
    """

    frame = copy_for_pandas_writes(household)
    if ladder_clone_index_column("household") in frame.columns:
        missing = [
            column
            for column in UK_GEOGRAPHIC_SOURCE_COLUMNS
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(
                "The SPI support channel's households carry "
                f"{ladder_clone_index_column('household')!r} but not {missing}: on the "
                "clone-first spine geographic_expand writes every household's "
                "source columns, and the stage never takes a clone's own ids "
                "for its source (microcosm#931)."
            )
        return frame
    if "source_household_id" not in frame.columns:
        frame["source_household_id"] = frame["household_id"]
    if "source_year" not in frame.columns and source_year is not None:
        frame["source_year"] = source_year
    if "source_household_key" not in frame.columns:
        years = frame["source_year"] if "source_year" in frame.columns else None
        frame["source_household_key"] = _source_household_keys(
            years,
            frame["source_household_id"],
            source_year=source_year,
        )
    return frame


def _expected_spi_households(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float | np.integer | np.floating)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError("expected_spi_households must be a positive number or None.")
    return float(value)


def _distinct_source_households(household: pd.DataFrame) -> int:
    """The share's denominator: the distinct true sources of the households."""

    sources = household["source_household_id"]
    if sources.isna().any():
        raise ValueError(
            "Household rows carry no source_household_id; the SPI share counts "
            "distinct source households."
        )
    count = int(sources.nunique())
    if count == 0:
        raise ValueError("The SPI share needs at least one source household.")
    return count


def _source_years(household: pd.DataFrame) -> pd.Series | None:
    """Each household's survey year, or None on a table without the column.

    A table that carries the column on some rows only is refused by its
    column name, never by a count or a year (microcosm#1765).
    """

    if SOURCE_YEAR_COLUMN not in household.columns:
        return None
    years = household[SOURCE_YEAR_COLUMN]
    if years.isna().any():
        raise ValueError(
            f"Household rows carry no {SOURCE_YEAR_COLUMN}; the SPI share counts "
            "the survey years the households pool."
        )
    return years


def _source_households_by_year(household: pd.DataFrame) -> dict[object, int]:
    """Each survey year's distinct source households, in year order: one
    entry, keyed None, on a table without the ``source_year`` column
    (microcosm#1765)."""

    _distinct_source_households(household)
    years = _source_years(household)
    if years is None:
        return {None: _distinct_source_households(household)}
    return {
        year: _distinct_source_households(household.loc[years.eq(year)])
        for year in sorted(years.unique().tolist())
    }


def _sample_spi_household_ids(
    household: pd.DataFrame,
    *,
    year_probabilities: Mapping[object, float],
    seed: int,
) -> tuple[Any, ...]:
    """The households the share copies, in frame order: each survey year's
    at its own probability (:func:`_source_households_by_year`'s keys, None
    for a table without the column, microcosm#1765)."""

    if not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    household_ids = household["household_id"].to_numpy()
    years = _source_years(household)
    selected = np.zeros(len(household), dtype=bool)
    for year, probability in year_probabilities.items():
        rows = (
            np.ones(len(household), dtype=bool)
            if year is None
            else years.eq(year).to_numpy(dtype=bool)
        )
        selected[rows] = spi_share_inclusion(
            household_ids[rows],
            inclusion_probability=probability,
            seed=seed,
        )
    return tuple(household.loc[selected, "household_id"].tolist())


def _validate_selected_household_ids(
    household: pd.DataFrame,
    selected_household_ids: Sequence[Any],
) -> tuple[Any, ...]:
    if isinstance(selected_household_ids, str | bytes):
        raise TypeError("selected_household_ids must be a sequence of IDs.")
    selected = tuple(selected_household_ids)
    if not selected:
        raise ValueError("selected_household_ids must not be empty.")
    if len(set(selected)) != len(selected):
        raise ValueError("selected_household_ids must be unique.")
    available = set(household["household_id"])
    if any(value not in available for value in selected):
        raise ValueError(
            "selected_household_ids contains values absent from household."
        )
    selected_set = set(selected)
    return tuple(
        value for value in household["household_id"].tolist() if value in selected_set
    )


def _sample_replacement_household_ids(
    household: pd.DataFrame,
    *,
    synthetic: np.ndarray,
    strata_columns: tuple[str, ...],
    seed: int,
) -> tuple[Any, ...]:
    base = household.loc[~synthetic]
    dead = household.loc[synthetic]
    base_groups = base.groupby(
        list(strata_columns),
        sort=True,
        dropna=False,
    ).indices
    dead_groups = dead.groupby(
        list(strata_columns),
        sort=True,
        dropna=False,
    ).indices
    rng = np.random.default_rng(seed)
    selected_ids: list[Any] = []
    for key in sorted(dead_groups, key=_stratum_sort_key):
        quota = len(dead_groups[key])
        candidates = base_groups.get(key)
        if candidates is None or len(candidates) < quota:
            capacity = 0 if candidates is None else len(candidates)
            raise ValueError(
                "Cannot rebuild the certified SPI quota for stratum "
                f"{key!r}: need {quota} base household(s), found {capacity}."
            )
        chosen_positions = rng.choice(candidates, size=quota, replace=False)
        selected_ids.extend(base.iloc[chosen_positions]["household_id"].tolist())
    return _validate_selected_household_ids(base, selected_ids)


def _stratum_sort_key(value: Any) -> tuple[str, ...]:
    values = value if isinstance(value, tuple) else (value,)
    return tuple("<NA>" if pd.isna(item) else str(item) for item in values)


def _strict_bool_mask(values: pd.Series, *, label: str) -> np.ndarray:
    if values.isna().any():
        raise ValueError(f"{label} contains missing values.")
    if pd.api.types.is_bool_dtype(values):
        return values.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce")
        if not numeric.isin([0, 1]).all():
            raise ValueError(f"{label} must contain only boolean/0/1 values.")
        return numeric.to_numpy(dtype=float) != 0.0
    normalized = values.astype(str).str.strip().str.lower()
    if not normalized.isin(["true", "false", "1", "0"]).all():
        raise ValueError(f"{label} must contain only boolean/0/1 values.")
    return normalized.isin(["true", "1"]).to_numpy(dtype=bool)


def _strip_support_metadata(frame: pd.DataFrame, *, entity: str) -> pd.DataFrame:
    metadata = {
        support_channel_column(entity),
        support_clone_index_column(entity),
        support_source_id_column(entity),
    }
    return frame.drop(columns=sorted(metadata & set(frame.columns)))


def _allocate_spi_prior_mass(
    result: UKSPISupportResult,
    *,
    spi_prior_mass_share: float,
    input_weight_kind: WeightKind,
    mass_log: tuple[MassChangeRecord, ...],
    strata_columns: tuple[str, ...],
    pension_age_share: float | None = None,
) -> UKSPISupportResult:
    """Give the SPI channel its share of every stratum's base mass.

    Where the household table carries ``household_clone_index`` (the
    clone-first spine's geographic clones, which its ``geographic_expand``
    stage writes, microcosm#931), each clone is its own stratum within
    ``strata_columns``, so every clone keeps its own mass and a clone's SPI
    weights depend on its own base households and copies alone; the stratum
    is derived for the allocation only and never written to the frame. A
    household table without the column allocates exactly as before, and so
    does a one-clone spine, whose clone stratum is the same for every
    household. A positive-mass stratum with no SPI copy is refused, by count,
    at every clone count: a clone's stratum that the share left without a
    copy is not given its base mass back, which would leave that clone short
    of its SPI share (microcosm#931). The f010, K = 15 arm drew a copy in
    every clone stratum, and a fuller rung draws more in each, since the share
    copies each household with about the same probability at every rung.

    Where the household table pools several survey years (more than one
    ``source_year``), each stratum's SPI share splits by year: a year's copies
    carry the share of their own year's base mass in the stratum, so each
    year keeps the SPI share of its own households (microcosm#1765). A year
    the share left without a copy in a stratum is not refused: its base mass
    is shared by the stratum's copies of every year, and the result counts
    such cells. A stratum's SPI mass is the same as without the split, and a
    one-year table, or one without the column, allocates exactly as before.
    """

    household = copy_for_pandas_writes(result.household)
    channels = household[support_channel_column("household")]
    base_mask = channels.eq(BASE_FRS_SUPPORT_CHANNEL).to_numpy()
    spi_mask = channels.eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).to_numpy()
    if not base_mask.any() or not spi_mask.any() or np.any(~(base_mask | spi_mask)):
        raise ValueError(
            "Rebuilt UK support must contain exactly FRS and SPI channels."
        )

    pre_weights = pd.to_numeric(
        household["household_weight"], errors="coerce"
    ).to_numpy(dtype=float, na_value=np.nan)
    old_total = float(pre_weights.sum())
    _require_columns(household, strata_columns, label="rebuilt household")
    if SPI_GEOGRAPHIC_CLONE_STRATUM_COLUMN in strata_columns:
        raise ValueError(
            f"{SPI_GEOGRAPHIC_CLONE_STRATUM_COLUMN} is derived by the allocation; "
            "do not pass it as a stratum column."
        )
    allocation = household[list(strata_columns)].copy()
    group_columns = list(strata_columns)
    clone_strata = _geographic_clone_strata(household)
    if clone_strata is not None:
        allocation[SPI_GEOGRAPHIC_CLONE_STRATUM_COLUMN] = clone_strata
        group_columns.append(SPI_GEOGRAPHIC_CLONE_STRATUM_COLUMN)
    allocation["_base_mass"] = np.where(base_mask, pre_weights, 0.0)
    allocation["_spi_count"] = spi_mask.astype(np.int64)
    grouped = allocation.groupby(
        group_columns,
        sort=False,
        dropna=False,
    )
    stratum_base_mass = grouped["_base_mass"].transform("sum").to_numpy(dtype=float)
    stratum_spi_count = grouped["_spi_count"].transform("sum").to_numpy(dtype=np.int64)
    unrepresented_base = (
        base_mask & (stratum_base_mass > 0.0) & (stratum_spi_count == 0)
    )
    if unrepresented_base.any():
        stratum = grouped.ngroup().to_numpy()
        positive = base_mask & (stratum_base_mass > 0.0)
        raise ValueError(
            "Every positive-mass UK base stratum must have rebuilt SPI support; "
            f"{np.unique(stratum[unrepresented_base]).size} of the "
            f"{np.unique(stratum[positive]).size} positive-mass strata have no "
            "SPI copy."
        )
    invalid_spi = spi_mask & (
        ~np.isfinite(stratum_base_mass)
        | (stratum_base_mass <= 0.0)
        | (stratum_spi_count <= 0)
    )
    if invalid_spi.any():
        raise ValueError(
            "Every rebuilt SPI stratum must resolve to positive finite base "
            "mass and a positive support quota."
        )

    pension_age = (
        household[SPI_PENSION_AGE_STRATUM_COLUMN].to_numpy(dtype=bool)
        if pension_age_share is not None
        else np.zeros(len(household), dtype=bool)
    )
    household_share = np.where(
        pension_age,
        spi_prior_mass_share if pension_age_share is None else pension_age_share,
        spi_prior_mass_share,
    )
    final_weights = np.zeros_like(pre_weights)
    final_weights[base_mask] = pre_weights[base_mask] * (
        1.0 - household_share[base_mask]
    )
    years = _source_years(household)
    cells_without_copy = 0
    if years is None or years.nunique() <= 1:
        final_weights[spi_mask] = (
            stratum_base_mass[spi_mask]
            * household_share[spi_mask]
            / stratum_spi_count[spi_mask]
        )
    else:
        # A table that pools survey years splits each stratum's SPI share by
        # year: a year's copies carry the share of their own year's base mass,
        # and the base mass of a year the share left without a copy is shared
        # by the stratum's copies of every year (microcosm#1765). The share is
        # one value in a stratum, so each stratum's SPI mass is its share of
        # the stratum's base mass, as on a one-year table.
        cells = allocation.groupby([*group_columns, years], sort=False, dropna=False)
        cell_base_mass = cells["_base_mass"].transform("sum").to_numpy(dtype=float)
        cell_spi_count = cells["_spi_count"].transform("sum").to_numpy(dtype=np.int64)
        uncopied = base_mask & (cell_spi_count == 0)
        allocation["_uncopied_base_mass"] = np.where(uncopied, pre_weights, 0.0)
        stratum_uncopied_mass = (
            allocation.groupby(group_columns, sort=False, dropna=False)[
                "_uncopied_base_mass"
            ]
            .transform("sum")
            .to_numpy(dtype=float)
        )
        final_weights[spi_mask] = (
            cell_base_mass[spi_mask]
            * household_share[spi_mask]
            / cell_spi_count[spi_mask]
            + stratum_uncopied_mass[spi_mask]
            * household_share[spi_mask]
            / stratum_spi_count[spi_mask]
        )
        cell_index = cells.ngroup().to_numpy()
        cells_without_copy = int(
            np.unique(cell_index[uncopied & (cell_base_mass > 0.0)]).size
        )

    # This is a newly assembled two-channel population, not an in-place
    # replacement of the incoming weight vector. Like the US ACS multispine
    # pool, its explicitly uncalibrated allocation is therefore IMPORTANCE
    # weighted even when the certified base arrived with CALIBRATED weights.
    # Calling Frame.with_weights here would incorrectly treat that legitimate
    # pool construction as a forbidden backward transition.
    allocated_weights = _importance_weights_with_exact_total(
        final_weights,
        old_total,
    )
    household["household_weight"] = allocated_weights.values
    if allocated_weights.total != old_total:
        raise ValueError("UK SPI prior allocation failed to conserve national mass.")
    if not (household.loc[spi_mask, "household_weight"] > 0.0).all():
        raise ValueError("Rebuilt UK SPI channel contains dead zero-weight rows.")
    allocation_record = MassChangeRecord(
        entity="household",
        old_total=old_total,
        new_total=allocated_weights.total,
        declared_factor=1.0,
        reason=_spi_prior_mass_change_reason(
            spi_prior_mass_share, pension_age_share=pension_age_share
        ),
    )
    pension_age_allocation = None
    if pension_age_share is not None:
        final = allocated_weights.values
        # The two counts are of survey households: the base households' true
        # sources, which every geographic clone shares, and those of clone 0's
        # SPI copies, which a one-clone spine copies alike (the share draws
        # each clone on its own ids, so the copies of every clone together
        # grow with the clone count). Both are the same at every clone count;
        # the stage's receipt rounds them (microcosm#931). Each counts the
        # carriers of the mass printed beside it, as every receipt counts
        # them: a source on a row of positive weight.
        sources = household["source_household_id"].to_numpy()
        clone_zero = (
            np.ones(len(household), dtype=bool)
            if clone_strata is None
            else clone_strata == 0
        )
        pension_age_allocation = {
            "pension_age_households": _distinct_sources(
                sources, pension_age & base_mask, pre_weights
            ),
            "pension_age_spi_households": _distinct_sources(
                sources, pension_age & spi_mask & clone_zero, final
            ),
            "pension_age_prior_mass": float(pre_weights[pension_age].sum()),
            "pension_age_spi_mass": float(final[pension_age & spi_mask].sum()),
            "other_prior_mass": float(pre_weights[~pension_age].sum()),
            "other_spi_mass": float(final[~pension_age & spi_mask].sum()),
        }
    return UKSPISupportResult(
        person=result.person,
        benunit=result.benunit,
        household=household,
        id_multiplier=result.id_multiplier,
        spi_household_ids=result.spi_household_ids,
        household_weight_kind=WeightKind.IMPORTANCE,
        mass_log=(*mass_log, allocation_record),
        spi_prior_mass_share=spi_prior_mass_share,
        pension_age_spi_prior_mass_share=pension_age_share,
        pension_age_allocation=pension_age_allocation,
        expected_spi_households=result.expected_spi_households,
        spi_source_households=result.spi_source_households,
        spi_inclusion_probability=result.spi_inclusion_probability,
        spi_source_years=result.spi_source_years,
        clone_count=(
            1
            if clone_strata is None or not clone_strata.size
            else int(clone_strata.max()) + 1
        ),
        spi_source_year_cells_without_copy=cells_without_copy,
    )


def _distinct_sources(
    sources: np.ndarray, mask: np.ndarray, weights: np.ndarray
) -> int:
    """The distinct source households carrying the rows ``mask`` selects.

    A carrier is the receipts' (``receipt_counts.distinct_carriers``): a
    source household that is not missing, on a row of positive weight, so a
    row of zero weight adds nothing to the count.
    """

    selected = np.asarray(mask, dtype=bool) & (np.asarray(weights, dtype=float) > 0.0)
    return int(pd.Series(sources[selected]).dropna().nunique())


def _geographic_clone_strata(household: pd.DataFrame) -> np.ndarray | None:
    """Each household's geographic clone, or None without the index column.

    Refuses a non-integer column, a household without an index and a
    negative index, each by its column or dtype, never by a count, an id or a
    value.
    """

    column = ladder_clone_index_column("household")
    if column not in household.columns:
        return None
    values = household[column]
    if pd.api.types.is_bool_dtype(values.dtype) or not (
        pd.api.types.is_integer_dtype(values.dtype)
    ):
        raise ValueError(
            "The SPI prior allocation stratifies geographic clones on an integer "
            f"{column!r} column; it has dtype {values.dtype}."
        )
    if values.isna().any():
        raise ValueError(
            f"Household rows carry no {column!r}; the SPI prior allocation "
            "stratifies each geographic clone."
        )
    indices = values.to_numpy(dtype=np.int64)
    if (indices < 0).any():
        raise ValueError(
            f"Household rows carry a negative {column!r}; the SPI prior "
            "allocation stratifies each geographic clone."
        )
    return indices


def _importance_weights_with_exact_total(
    values: np.ndarray,
    target: float,
) -> Weights:
    """Return importance weights whose NumPy reduction is exactly ``target``."""

    weights = Weights(values, WeightKind.IMPORTANCE)
    if weights.total == target:
        return weights
    positive_indices = np.flatnonzero(weights.values > 0.0)
    correction_indices = dict.fromkeys(
        (
            int(np.argmax(weights.values)),
            int(positive_indices[-1]),
            int(positive_indices[0]),
            int(positive_indices[np.argmin(weights.values[positive_indices])]),
            int(positive_indices[len(positive_indices) // 2]),
        )
    )
    for correction_index in correction_indices:
        corrected = _exact_total_correction(
            weights.values,
            target=target,
            correction_index=correction_index,
        )
        if corrected is not None:
            return Weights(corrected, WeightKind.IMPORTANCE)
    raise ValueError("UK SPI allocation has no representable exact-total correction.")


def _exact_total_correction(
    values: np.ndarray,
    *,
    target: float,
    correction_index: int,
) -> np.ndarray | None:
    corrected = np.array(values, dtype=np.float64, copy=True)
    initial_value = float(corrected[correction_index])
    initial_total = float(corrected.sum())
    candidate_value = initial_value + (target - initial_total)
    if not np.isfinite(candidate_value) or candidate_value <= 0.0:
        return None

    def total_at(value: float) -> float:
        corrected[correction_index] = value
        return float(corrected.sum())

    candidate_total = total_at(candidate_value)
    if candidate_total == target:
        return corrected

    initial_total = total_at(initial_value)
    bracket = _target_bracket(
        target=target,
        left=(initial_value, initial_total),
        right=(candidate_value, candidate_total),
    )
    if bracket is None:
        origin_value = candidate_value
        origin_total = candidate_total
        origin_bits = _positive_float_bits(origin_value)
        direction = 1 if origin_total < target else -1
        step = 1
        for _ in range(64):
            trial_bits = origin_bits + direction * step
            if trial_bits <= 0 or trial_bits >= 0x7FF0000000000000:
                break
            trial_value = _positive_float_from_bits(trial_bits)
            trial_total = total_at(trial_value)
            if trial_total == target:
                return corrected
            bracket = _target_bracket(
                target=target,
                left=(origin_value, origin_total),
                right=(trial_value, trial_total),
            )
            if bracket is not None:
                break
            step *= 2
    if bracket is None:
        return None

    low, high = bracket
    low_bits = _positive_float_bits(low[0])
    high_bits = _positive_float_bits(high[0])
    while high_bits - low_bits > 1:
        middle_bits = (low_bits + high_bits) // 2
        middle_value = _positive_float_from_bits(middle_bits)
        middle_total = total_at(middle_value)
        if middle_total == target:
            return corrected
        if middle_total < target:
            low_bits = middle_bits
        else:
            high_bits = middle_bits

    for bits in (low_bits, high_bits):
        value = _positive_float_from_bits(bits)
        if total_at(value) == target:
            return corrected
    return None


def _target_bracket(
    *,
    target: float,
    left: tuple[float, float],
    right: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    low, high = sorted((left, right), key=lambda item: item[0])
    if low[1] <= target <= high[1]:
        return low, high
    return None


def _positive_float_bits(value: float) -> int:
    return int(np.asarray(value, dtype=np.float64).view(np.uint64))


def _positive_float_from_bits(bits: int) -> float:
    return float(np.asarray(bits, dtype=np.uint64).view(np.float64))


def _spi_prior_mass_change_reason(
    share: float, *, pension_age_share: float | None = None
) -> str:
    if pension_age_share is not None:
        return (
            f"Allocate {share:.12g} of certified UK national household prior mass "
            "in households without, and "
            f"{pension_age_share:.12g} in households with, a member at or over "
            "State Pension age to the rebuilt 2023-24 SPI support channel; total "
            "national mass is conserved."
        )
    if np.isclose(share, DEFAULT_SPI_PRIOR_MASS_SHARE, rtol=0.0, atol=0.0):
        return SPI_PRIOR_MASS_CHANGE_REASON
    return (
        f"Allocate {share:.12g} of certified UK national household prior mass "
        "to the rebuilt 2023-24 SPI support channel; total national mass is "
        "conserved."
    )


def _validate_uk_support_inputs(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
) -> None:
    _require_columns(person, _PERSON_ID_COLUMNS, label="person")
    _require_columns(benunit, _BENUNIT_ID_COLUMNS, label="benunit")
    _require_columns(
        household,
        (*_HOUSEHOLD_ID_COLUMNS, "household_weight"),
        label="household",
    )
    _require_unique(person, "person_id", label="person")
    _require_unique(benunit, "benunit_id", label="benunit")
    _require_unique(household, "household_id", label="household")

    weights = household["household_weight"].to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("household.household_weight must be finite and non-negative.")

    for column, table, id_column, label in (
        ("person_household_id", household, "household_id", "household"),
        ("person_benunit_id", benunit, "benunit_id", "benunit"),
    ):
        if (~person[column].isin(table[id_column])).any():
            raise ValueError(f"person.{column} names a {label} absent from {label}.")


def _validate_uk_support_outputs(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
) -> None:
    _validate_uk_support_inputs(person, benunit, household)
    if not household[HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN].isin([True, False]).all():
        raise ValueError(
            f"{HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN} must contain boolean values."
        )


def _reject_metadata_collisions(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
) -> None:
    tables = {
        "person": person,
        "benunit": benunit,
        "household": household,
    }
    expected = {
        entity: {
            support_channel_column(entity),
            support_clone_index_column(entity),
            support_source_id_column(entity),
        }
        for entity in tables
    }
    expected["household"].add(HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN)
    collisions = {
        entity: sorted(columns & set(tables[entity].columns))
        for entity, columns in expected.items()
        if columns & set(tables[entity].columns)
    }
    if collisions:
        raise ValueError(
            "UK SPI support metadata column(s) already exist: "
            f"{collisions}. The stage should run exactly once."
        )


def _require_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    label: str,
) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} table is missing column(s): {missing}.")


def _require_unique(frame: pd.DataFrame, column: str, *, label: str) -> None:
    if frame[column].isna().any():
        raise ValueError(f"{label}.{column} contains missing values.")
    if frame[column].duplicated().any():
        raise ValueError(
            f"{label}.{column} must be unique; a row repeats an earlier row's value."
        )


def _source_household_keys(
    years: pd.Series | None,
    source_household_ids: pd.Series,
    *,
    source_year: int | None,
) -> list[str]:
    year_values = [source_year] * len(source_household_ids) if years is None else years
    keys = []
    for year, household_id in zip(year_values, source_household_ids, strict=True):
        if year is None or pd.isna(year):
            keys.append(str(household_id))
        else:
            keys.append(f"{year}:{household_id}")
    return keys


def _remap_ids(ids: Sequence[Any], *, clone_index: int) -> np.ndarray:
    values = pd.to_numeric(pd.Series(ids), errors="raise").astype("int64").to_numpy()
    if clone_index == 0:
        return values.copy()
    return copy_id_table.mint(values, SPI_SUPPORT_COPY_ID_FIELD, clone_index)


def _entity_id_column(entity: str) -> str:
    entity = _require_entity(entity)
    if entity == "household":
        return "household_id"
    return f"{entity}_id"


def _require_entity(entity: str) -> str:
    if entity not in {"person", "benunit", "household"}:
        raise ValueError("entity must be one of: 'person', 'benunit', 'household'.")
    return entity


__all__ = [
    "BASE_FRS_SUPPORT_CHANNEL",
    "DEFAULT_SPI_PRIOR_MASS_SHARE",
    "DEFAULT_SPI_SUPPORT_HOUSEHOLDS",
    "FRS_ONLY_SPI_FILL_INCOME_PREDICTOR_COLUMNS",
    "FRS_ONLY_SPI_FILL_OWNER_MANAGER_FLAGS",
    "FRS_ONLY_SPI_FILL_PERSON_COLUMNS",
    "FRS_ONLY_SPI_FILL_PREDICTOR_COLUMNS",
    "HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN",
    "SPI_SYNTHETIC_SUPPORT_CHANNEL",
    "SPI_INCOME_COMPONENT_COLUMNS",
    "SPI_HMRC_DERIVED_AUXILIARY_COLUMNS",
    "SPI_HMRC_EMPLOYED_INCOME_LEAF_COLUMNS",
    "SPI_HMRC_EMPLOYED_INCOME_COLUMN",
    "SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN",
    "SPI_HMRC_EMPLOYMENT_EXPENSES_COLUMN",
    "SPI_HMRC_INCAPACITY_BENEFIT_INCOME_COLUMN",
    "SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN",
    "SPI_HMRC_OTHER_INCOME_COLUMN",
    "SPI_HMRC_OTHER_SOCIAL_SECURITY_INCOME_COLUMN",
    "SPI_HMRC_PAY_COLUMN",
    "SPI_HMRC_QRF_AUXILIARY_COLUMNS",
    "SPI_HMRC_STATE_PENSION_INCOME_COLUMN",
    "SPI_HMRC_TAXABLE_TERMINATION_PAY_COLUMN",
    "SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN",
    "SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN",
    "SPI_HMRC_UNEMPLOYMENT_BENEFIT_INCOME_COLUMN",
    "SPI_INCOME_IMPUTATION_COLUMNS",
    "SPI_INCOME_QRF_OUTPUT_COLUMNS",
    "SPI_GEOGRAPHIC_CLONE_STRATUM_COLUMN",
    "SPI_LOSSES_BROUGHT_FORWARD_DRAW_COLUMN",
    "SPI_LOSS_DRAW_COLUMNS",
    "SPI_PENSION_AGE_STRATUM_COLUMN",
    "SPI_PRIOR_MASS_CHANGE_REASON",
    "SPI_PROFIT_BEFORE_LOSSES_DRAW_COLUMN",
    "SPI_PROPERTY_FINANCE_COSTS_COLUMN",
    "SPI_REPLACEMENT_STRATA_COLUMNS",
    "SPI_SHARE_GATE_RULE",
    "SPI_SUPPORT_COPY_ID_FIELD",
    "SPI_SUPPORT_ID_REMAPPING",
    "SPI_SUPPORT_INCLUSION_SALT",
    "UKSPISupportResult",
    "UK_SPI_SUPPORT_STAGE_NAME",
    "build_uk_spi_support_channel",
    "create_uk_spi_support_tables",
    "fill_support_channel_from_source",
    "replace_uk_spi_support_tables",
    "spi_share_gate_maximum",
    "spi_share_inclusion",
    "support_channel_column",
    "support_clone_index_column",
    "support_source_id_column",
]
