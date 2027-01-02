"""UK simulated-measure inputs for the national calibration seam."""

from __future__ import annotations

import functools
import json
import warnings
from collections.abc import Iterable, Mapping
from datetime import date
from importlib import resources as importlib_resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.declared_registers import (
    ReviewWindow,
    canonical_date,
    stale_entries,
)
from microcosm.build.target_materialization import (
    evaluate_named_term,
    named_term_leaves,
)
from microcosm.build.uk_runtime.annuity_trust_column import (
    ANNUITY_AND_TRUST_INCOME_COLUMN,
)
from microcosm.build.uk_runtime.atomic_area_support import (
    without_uk_native_alias_columns,
)
from microcosm.build.uk_runtime.centax_childcare_parents import (
    CENTAX_EMPLOYEE_MAIN_SOURCE,
    CENTAX_EMPLOYEE_SOURCE_INPUTS,
    CENTAX_PARENT_ENGINE_INPUTS,
    CENTAX_PARENT_MEASURES,
    CENTAX_PARENT_OF_ELIGIBLE_3_4,
    employment_main_income_source,
    parent_of_eligible_3_4_year_old,
)
from microcosm.build.uk_runtime.cgt_calibration import UK_CGT_DATED_MEASURE
from microcosm.build.uk_runtime.dfe_spring_term import (
    DFE_SPRING_TERM_ENGINE_INPUTS,
    DFE_SPRING_TERM_MEASURES,
    dfe_spring_term_status,
)
from microcosm.build.uk_runtime.domestic_energy_targets import (
    household_energy_kwh,
    household_energy_prices,
)
from microcosm.build.uk_runtime.energy_pricing import ELECTRICITY_KWH, GAS_KWH
from microcosm.build.uk_runtime.frs_annual_income import (
    CONTRIBUTORY_BENEFITS_ANNUAL_SHARE,
    EMPLOYMENT_INCOME_ANNUAL_SHARE,
    EMPLOYMENT_INCOME_OTHER_SPELLS,
    FRS_ANNUAL_INCOME_OUTPUT_COLUMNS,
    PRIVATE_PENSION_INCOME_ANNUAL_SHARE,
    SELF_EMPLOYMENT_INCOME_ANNUAL_SHARE,
    SELF_EMPLOYMENT_INCOME_OTHER_SPELLS,
)
from microcosm.build.uk_runtime.high_value_homes import (
    high_value_home_mask,
    uk_high_value_home_thresholds,
)
from microcosm.build.uk_runtime.hmrc_company_car_statistics import (
    company_car_dated_benefit_year,
)
from microcosm.build.uk_runtime.hmrc_income import UK_LOSS_RELIEF_TERMS
from microcosm.build.uk_runtime.income_tax_rate_classes import (
    UK_RATE_CLASS_ALLOCATION,
    UK_RATE_CLASS_ENGINE_FLOAT32_STEPS,
    UK_RATE_CLASS_ENGINE_TOLERANCE_GBP,
    UK_RATE_CLASS_ENGINE_VARIABLE,
    UK_RATE_CLASSES,
    rate_class_engine_tolerance,
    relief_by_rate_class,
)
from microcosm.build.uk_runtime.national_frame import (
    UK_BUILD_IDENTIFIER_COLUMNS,
    UK_RELEASE_EXPORT_DROPPED_COLUMNS,
    UK_TIME_PERIOD_METADATA_KEY,
    load_uk_national_frame,
    uk_release_identifier_tables,
    write_uk_national_frame,
)
from microcosm.build.uk_runtime.uc_relationships import (
    frs_uc_claimant_mask,
    uc_family_child_member,
)
from microcosm.build.uk_runtime.uc_target_measurements import (
    UC_PAID_TARGET_VARIABLES,
    UC_TARGET_VARIABLES,
    compute_uc_target_measure,
    uc_administrative_family_type,
    uc_child_entitlement,
    uc_paid_comparison_contract,
    uc_tcl_comparison_contract,
)
from microcosm.build.uk_runtime.weighted_integrity import (
    exclusion_evaluation_date,
)
from microcosm.calibrate import TargetRegistry
from microcosm.frame import Frame, MassChangeRecord, Weights
from microcosm.frame.adapters.engine_population import (
    MEASURE_PASS,
    EngineBlock,
    PoolShare,
    validate_pool_shares,
)
from microcosm.frame.adapters.engine_release import release_engine_simulation
from microcosm.frame.adapters.policyengine_uk import (
    frame_isa_income_contract,
    uk_dataset_through,
    uk_rebalancing_years_through,
    uk_whole_rebalancing_years,
    validate_uc_claimant_input,
)
from microcosm.frame.adapters.policyengine_uk_population import UK_ENGINE_POPULATION

_ENTITY_LINK = {"benunit": "person_benunit_id", "household": "person_household_id"}
_ENTITY_ID = {
    "person": "person_id",
    "benunit": "benunit_id",
    "household": "household_id",
}
_UC_CALIBRATION_VARIABLES = frozenset(
    {"uc_calibration_family_type", "uc_calibration_child_count"}
)
#: The children each benefit unit claims Child Benefit for (microcosm#1095),
#: on policyengine-uk's own definition: a child or a qualifying young person
#: who is not the unit's claimant or partner. HMRC bands its families in
#: payment by these children; the engine's own child counts are deprecated
#: age cut-offs.
UK_CHILD_BENEFIT_CHILD_COUNT = "child_benefit_child_count"
_CHILD_BENEFIT_CHILD = "is_child_or_qualifying_young_person_for_child_benefit"

# Reserved, transient measurement names: using the model's input name here
# would let a persisted base-period column bypass requested-year calculation.
# Both the taxpayer mask and amount must use the same engine-year net gains.
#: The engine variable a dated company car benefit reads
#: (``company_car_benefit_2024``).
_COMPANY_CAR_BENEFIT = "company_car_benefit"
_CGT_CALIBRATION_VARIABLES = {
    "cgt_calibration_gains": "capital_gains",
    "cgt_calibration_tax": "capital_gains_tax",
    # The BADR/Investors' Relief qualifying gain the asset-type stage writes
    # (microcosm#1014); banded and filtered on for the Table 4.1 rows.
    "cgt_calibration_badr_gains": "capital_gains_badr",
    # Derived, not a policyengine-uk variable: see _cgt_taxable_income.
    "cgt_calibration_taxable_income": "cgt_taxable_income",
}

#: The taxable income policyengine-uk's ``capital_gains_tax`` sets the CGT
#: rate bands on, which the engine computes inline and exposes as no
#: variable; HMRC's Table 3 bands individuals on the same concept
#: (microcosm#1014). Derived from these engine variables at the measure year.
_CGT_TAXABLE_INCOME = "cgt_taxable_income"
_CGT_TAXABLE_INCOME_COMPONENTS = (
    "net_income",
    "allowances",
    "personal_pension_contributions",
    "pension_contributions_relief",
)
_CGT_TAXABLE_INCOME_DEFINITION = (
    "max(0, net_income - max(0, allowances - "
    "min(personal_pension_contributions, pension_contributions_relief))), as "
    "policyengine-uk's capital_gains_tax computes the taxable income it stacks "
    "gains on; from 2.128.0 Gift Aid extends the basic rate band instead of "
    "reducing allowances (pe-uk#2271)"
)


def cgt_taxable_income_from_components(parts: Mapping[str, Any]) -> np.ndarray:
    """The engine CGT formula's taxable income from its component arrays.

    policyengine-uk 2.128.0 and later stack gains on net income less the
    allowances, with relief-at-source pension contributions taken off the
    allowances; Gift Aid extends the basic rate band instead (pe-uk#2271), so
    it moves where the band ends, not the income the band is measured on.
    """

    values = {
        name: np.asarray(parts[name], dtype=float)
        for name in _CGT_TAXABLE_INCOME_COMPONENTS
    }
    band_extension = np.minimum(
        values["personal_pension_contributions"],
        values["pension_contributions_relief"],
    )
    allowances = np.maximum(0.0, values["allowances"] - band_extension)
    return np.maximum(0.0, values["net_income"] - allowances)


#: DfT BUS01 boardings from the NTS trips the frame carries (microcosm#1207):
#: each household's trips on the series times the boardings per trip the
#: lcfs stage priced that series at, by the household's region (Wales is
#: unpriced and no row binds it). Reserved names: a persisted column of
#: either would bypass the stage's factor.
_BUS_BOARDING_MEASURES = {
    "bus_in_london_boardings": "bus_in_london_trips",
    "other_local_bus_boardings": "other_local_bus_trips",
}


def household_bus_boardings(frame: Any, variable: str) -> np.ndarray:
    """A household's boardings on one bus series, in the frame's household order."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.bus_fare_pricing import bus_fare_prices
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_VENDORED_RESOURCES,
        bus_pricing_operation,
    )

    trips_column = _BUS_BOARDING_MEASURES[variable]
    declared = bus_pricing_operation(
        load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
    )
    if declared is None:
        raise KeyError("the lcfs stage declares no bus pricing")
    prices = bus_fare_prices(declared, allowed_resources=UK_LCFS_VENDORED_RESOURCES)
    person = frame.table("person")
    household = frame.table("household")
    trips = person[trips_column].to_numpy(dtype=float)
    if not np.isfinite(trips).all() or (trips < 0).any():
        raise ValueError(f"{trips_column} must be finite and non-negative.")
    if variable == "bus_in_london_boardings":
        # London's buses carry every resident's bus-in-London trips, wherever
        # they live: the series is priced once, at London's factor.
        per_trip = np.full(len(person), prices.london.boardings_per_trip)
    else:
        region_by_household = pd.Series(
            household["region"].astype(str).to_numpy(),
            index=household["household_id"].to_numpy(),
        )
        region = region_by_household.loc[
            person["person_household_id"].to_numpy()
        ].to_numpy()
        per_trip = np.asarray(
            [
                prices.other_by_region[name].boardings_per_trip
                if name in prices.other_by_region
                else 0.0
                for name in region
            ]
        )
    boardings = (
        pd.Series(trips * per_trip)
        .groupby(person["person_household_id"].to_numpy())
        .sum()
    )
    return boardings.reindex(
        household["household_id"].to_numpy(), fill_value=0.0
    ).to_numpy(dtype=float)


#: Owner-occupied homes over each high-value threshold, one indicator per
#: household: the measure of the region rows that control the family's area
#: cells on the local line (microcosm#1301). The indicator is the stored
#: main_residence_value and tenure_type through ``high_value_home_mask`` at the
#: threshold's frame-basis value, as the local metrics and the release gates
#: read them, never an engine-uprated value. Reserved names: a persisted column
#: of any would bypass the mask.
_HIGH_VALUE_HOME_MEASURES = {
    "owner_occupied_home_over_gbp_1m": "over_gbp_1m",
    "owner_occupied_home_over_gbp_1_5m": "over_gbp_1_5m",
    "owner_occupied_home_over_gbp_2m": "over_gbp_2m",
}
_HIGH_VALUE_HOME_COLUMNS = ("main_residence_value", "tenure_type")


def household_high_value_home(frame: Any, variable: str) -> np.ndarray:
    """One for an owner-occupied household whose stored home value is over the threshold."""

    threshold_id = _HIGH_VALUE_HOME_MEASURES[variable]
    threshold = {
        candidate.threshold_id: candidate
        for candidate in uk_high_value_home_thresholds()
    }[threshold_id]
    household = frame.table("household")
    missing = [column for column in _HIGH_VALUE_HOME_COLUMNS if column not in household]
    if missing:
        raise ValueError(f"{variable} needs the stored household columns {missing}.")
    return high_value_home_mask(
        household["main_residence_value"].to_numpy(dtype=float),
        household["tenure_type"].to_numpy(),
        threshold_basis_gbp=threshold.basis_gbp,
    ).astype(float)


#: Savings interest outside ISAs, from the frame's stored columns. SPI Table
#: 3.7 counts the recipients of taxable interest, so its count rows filter on
#: this, read at the frame as a filter's stored columns are (microcosm#1095).
#: The producer's additive layout stores it as savings_interest_income; a
#: legacy gross frame (the enhanced FRS reference) stores gross interest with
#: the ISA part in tax_free_savings_income (microcosm#1360). A reserved name: a
#: persisted column would bypass the frame's contract.
UK_SAVINGS_INTEREST_OUTSIDE_ISAS = "savings_interest_income_outside_isas"


def _legacy_gross_savings(frame: Any) -> bool:
    return frame_isa_income_contract(frame)["representation"] == "legacy_gross"


def savings_interest_outside_isas(frame: Any) -> np.ndarray:
    """Each person's stored savings interest outside ISAs, not below zero."""

    person = frame.table("person")
    if "savings_interest_income" not in person:
        raise ValueError(
            f"{UK_SAVINGS_INTEREST_OUTSIDE_ISAS} needs the stored person column "
            "savings_interest_income."
        )
    interest = person["savings_interest_income"].to_numpy(dtype=float)
    if _legacy_gross_savings(frame) and "tax_free_savings_income" in person:
        interest = interest - person["tax_free_savings_income"].to_numpy(dtype=float)
    return np.maximum(interest, 0.0)


#: SPI Table 3.7's other income (note 6): the engine's other_investment_income
#: plus the purchased-annuity and trust payments that FRS rows keep in
#: private_pension_income, where the engine's means tests, household income
#: and tax read them (microcosm#1428). The frame stores each person's annuity
#: and trust payments at the dataset's year
#: (annuity_trust_column.ANNUITY_AND_TRUST_INCOME_COLUMN), and their share of
#: the stored private pension carries them to the measurement year on the
#: engine's own private pension path. A frame without the column (the enhanced
#: FRS reference) reads the engine's other income alone. A reserved name.
UK_SPI_OTHER_INVESTMENT_INCOME = "other_investment_income_spi_concept"


def annuity_and_trust_share(frame: Any) -> np.ndarray:
    """Each person's annuity and trust share of their stored private pension."""

    person = frame.table("person")
    if (
        ANNUITY_AND_TRUST_INCOME_COLUMN not in person
        or "private_pension_income" not in person
    ):
        return np.zeros(len(person))
    part = person[ANNUITY_AND_TRUST_INCOME_COLUMN].to_numpy(dtype=float)
    pension = person["private_pension_income"].to_numpy(dtype=float)
    share = np.divide(part, pension, out=np.zeros(len(person)), where=pension > 0)
    return np.clip(share, 0.0, 1.0)


#: The named terms the resolver computes: measures declared once as
#: expressions of the binding interpreter's grammar, evaluated from their
#: leaves wherever a binding names them (a value, a band or a filter, on the
#: national and the local line). Each is person-grain. HMRC's statistics
#: count the year's profit after losses brought forward, which policyengine-uk
#: keeps apart in loss_relief: the self-employment rows read that profit, and
#: every row on HMRC's total income (its bands, its amounts, its regional
#: filters) reads total income with that profit (microcosm#1095). HMRC's
#: employment income counts taxable benefits in kind, which policyengine-uk
#: 2.165.0 keeps out of employment_income: the rows on it read pay plus
#: benefits_in_kind, the company car and car fuel benefits, whose SPI-channel
#: part the company_cars stage carves out of the tape's pay
#: (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
UK_EMPLOYMENT_INCOME_WITH_BENEFITS_IN_KIND = "employment_income_with_benefits_in_kind"
UK_NAMED_TERMS: Mapping[str, str] = MappingProxyType(
    {
        **UK_LOSS_RELIEF_TERMS,
        UK_EMPLOYMENT_INCOME_WITH_BENEFITS_IN_KIND: (
            "employment_income + benefits_in_kind"
        ),
    }
)
UK_SELF_EMPLOYMENT_INCOME_AFTER_LOSS_RELIEF = "self_employment_income_after_loss_relief"
UK_TOTAL_INCOME_AFTER_LOSS_RELIEF = "total_income_after_loss_relief"


#: DESNZ's sub-national domestic energy (microcosm#1207): each household's
#: electricity and gas kWh, and whether it is gas-connected. The lcfs stage
#: stores each household's calendar-2024 spend; read at the dataset's period
#: the engine does not uprate it, the stage's own prices turn it back into
#: the kWh it raked, and a household that pays for gas is gas-connected.
_GAS_CONNECTED = "gas_connected"
UK_HOUSEHOLD_ENERGY_MEASURES: Mapping[str, str] = {
    "domestic_electricity_kwh": ELECTRICITY_KWH,
    "domestic_gas_kwh": GAS_KWH,
    "domestic_gas_connected": _GAS_CONNECTED,
}


#: HMRC's income statistics count the income each taxpayer received over a
#: tax year, banded by what they received; they cover individuals liable to UK
#: income tax. The frame's incomes are current, annualised ones, and
#: ``frs_annual_income_spells`` stores beside them what each adult received
#: over the 12 months before the interview. Each annual measure is its current
#: measure computed on a second simulation whose inputs are each person's year,
#: so the engine's own rules give the tax on it. That year is a proxy for the
#: tax year: the 12 months before the interview, applied to the engine's
#: amounts at the calibration year (the stage module says how). Poverty,
#: benefits and the engine's published tax keep reading current income.
#: CenTax's tabulations of parents' adjusted net income come from the same
#: HMRC data, so they band on the year's ANI too.
UK_ANNUAL_INCOME_MEASURES: Mapping[str, str] = {
    "employment_income_annual": "employment_income",
    # Pay plus the company car and car fuel benefits, which HMRC's employment
    # income counts (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
    "employment_income_with_benefits_in_kind_annual": (
        UK_EMPLOYMENT_INCOME_WITH_BENEFITS_IN_KIND
    ),
    "self_employment_income_after_loss_relief_annual": (
        UK_SELF_EMPLOYMENT_INCOME_AFTER_LOSS_RELIEF
    ),
    "private_pension_income_annual": "private_pension_income",
    "state_pension_annual": "state_pension",
    # Private and State Pension together, the SPI area tables' pension income
    # (microcosm#1418): the engine's sum of the two annual inputs.
    "total_pension_income_annual": "total_pension_income",
    "total_income_after_loss_relief_annual": UK_TOTAL_INCOME_AFTER_LOSS_RELIEF,
    "income_tax_annual": "income_tax",
    # The HMRC and OBR income tax rows read the tax before the Winter Fuel
    # Payment charge, which policyengine-uk adds to income_tax from 2.157.0:
    # HMRC's statistics predate the charge, and the OBR window's receipts hold
    # almost none of 2025's recovery (María's ruling of 2026-10-25,
    # microcosm#1095).
    "income_tax_before_winter_fuel_payment_charge_annual": (
        "income_tax_before_winter_fuel_payment_charge"
    ),
    "tax_band_annual": "tax_band",
    # The savings income each rate charges, which HMRC's Table 2.6 taxes
    # (microcosm#1418).
    "basic_rate_savings_income_annual": "basic_rate_savings_income",
    "higher_rate_savings_income_annual": "higher_rate_savings_income",
    "add_rate_savings_income_annual": "add_rate_savings_income",
    # CenTax's parent cells band on the year's ANI (microcosm#1399).
    "adjusted_net_income_annual": "adjusted_net_income",
}
#: The inputs the annual simulation replaces at the measurement year: the
#: engine's current amount times its annual share, plus its other spells,
#: carried from the dataset's year by the engine's own factor for the input.
_ANNUAL_INCOME_INPUTS: tuple[tuple[str, str, str | None], ...] = (
    (
        "employment_income_before_lsr",
        EMPLOYMENT_INCOME_ANNUAL_SHARE,
        EMPLOYMENT_INCOME_OTHER_SPELLS,
    ),
    (
        "self_employment_income",
        SELF_EMPLOYMENT_INCOME_ANNUAL_SHARE,
        SELF_EMPLOYMENT_INCOME_OTHER_SPELLS,
    ),
    ("private_pension_income", PRIVATE_PENSION_INCOME_ANNUAL_SHARE, None),
    ("jsa_contrib_reported", CONTRIBUTORY_BENEFITS_ANNUAL_SHARE, None),
    ("esa_contrib_reported", CONTRIBUTORY_BENEFITS_ANNUAL_SHARE, None),
    ("incapacity_benefit_reported", CONTRIBUTORY_BENEFITS_ANNUAL_SHARE, None),
)
#: The growth series policyengine-uk's dataset projection carries each input
#: with other spells by (its ``data/uprating_indices.yaml``: pay, stored as
#: ``employment_income``, by average earnings; profit by mixed income per
#: head). The other spells grow from the dataset's year by the product of the
#: engine's own rates in that series, read from its parameters, so the factor
#: is the same in every per-clone engine block and in one engine over the pool
#: (María's ruling of 2026-11-06, microcosm#931; it was the median of the
#: engine's own year-on-year ratios, a statistic of whichever block ran).
_ANNUAL_INCOME_OTHER_SPELLS_GROWTH: Mapping[str, str] = MappingProxyType(
    {
        "employment_income_before_lsr": (
            "gov.economic_assumptions.yoy_growth.obr.average_earnings"
        ),
        "self_employment_income": (
            "gov.economic_assumptions.yoy_growth.obr.per_capita.mixed_income"
        ),
    }
)
#: Taxable benefits whose entitlement reads earnings, held at their baseline
#: values: a carer was paid in the year at the earnings of the time, which the
#: current concept records, not at the year's total.
_ANNUAL_INCOME_HELD_VARIABLES = (
    "carers_allowance",
    "carer_support_payment",
    "scottish_carer_supplement",
)
#: The engine prorates the company car and car fuel benefits by the share of
#: the tax year the car is available (ITEPA 2003 ss. 143 and 152), so the
#: annual simulation makes a car available for the share of the year the
#: person's pay covers, as it takes that share of the pay
#: (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
_COMPANY_CAR_AVAILABILITY = "company_car_availability"
#: ``months_since_state_pension_age`` counts to the middle of the fiscal year
#: (6 October), so someone attaining State Pension age within the year was
#: paid for that many months plus six of it.
_FISCAL_HALF_YEAR_MONTHS = 6.0


def state_pension_annual_share(months_since_state_pension_age: Any) -> np.ndarray:
    """The share of the fiscal year a State Pension starting in it was paid.

    Only someone attaining State Pension age within the year, less than six
    months either side of its middle, is paid for part of it. Anyone else
    keeps the whole year, an amount reported below the age included: the
    current concept carries it, and the descriptors say nothing about it.
    """

    months = np.asarray(months_since_state_pension_age, dtype=float)
    in_year = np.isfinite(months) & (np.abs(months) < _FISCAL_HALF_YEAR_MONTHS)
    share = np.ones(months.shape)
    share[in_year] = (months[in_year] + _FISCAL_HALF_YEAR_MONTHS) / (
        2.0 * _FISCAL_HALF_YEAR_MONTHS
    )
    return share


#: Every binding key that names a measured variable: a dated CGT measure in
#: any of them must carry its own measurement period (microcosm#1014 bands
#: and filters on dated measures, not only gates and values).
_BINDING_VARIABLE_KEYS = ("gated_variable", "value_variable", "groupby_variable")


def _binding_variable_names(binding: Mapping[str, Any]) -> list[str]:
    names = [str(binding.get(key, "")) for key in _BINDING_VARIABLE_KEYS]
    for key in ("filters", "household_conditions"):
        for predicate in binding.get(key, ()) or ():
            if isinstance(predicate, Mapping):
                names.append(str(predicate.get("variable", "")))
    return [name for name in names if name]


def _cgt_model_measure(variable: str, default_year: int) -> tuple[str, int] | None:
    if variable in _CGT_CALIBRATION_VARIABLES:
        return _CGT_CALIBRATION_VARIABLES[variable], default_year
    match = UK_CGT_DATED_MEASURE.fullmatch(variable)
    if match:
        return _CGT_CALIBRATION_VARIABLES[f"cgt_calibration_{match[2]}"], int(match[1])
    return None


def _dated_measure_year(variable: str) -> int | None:
    """The year a measure dated by its name is computed at, else None."""

    match = UK_CGT_DATED_MEASURE.fullmatch(variable)
    if match:
        return int(match[1])
    return company_car_dated_benefit_year(variable)


def _uc_calibration_composition(
    frame: Any, simulation: Any, year: int
) -> tuple[np.ndarray, np.ndarray]:
    """Measure FRS families without promoting an older child to a partner.

    FRS ``is_parent`` identifies adult-file members of benefit units with
    children, including unmarried partners; ``is_married`` alone would miss
    cohabiting couples. In units without recorded children all members are
    the single claimant or couple. These retained roles survive SPI cloning.

    DWP's post-April-2019 child-presence definition includes reported under-20
    children beyond those eligible for a UC child element. Include those FRS
    child members as well as UC qualifying children, never the claimants:
    https://stat-xplore.dwp.gov.uk/webapi/metadata/UC_Households/Family%20Type.html
    This is a calibration composition proxy, not a change to UC entitlement.
    """
    person = frame.table("person")
    benunit = frame.table("benunit")
    member_ids = person["person_benunit_id"].to_numpy()
    ids = benunit["benunit_id"].to_numpy()
    claimant = frs_uc_claimant_mask(person, benunit)
    claimant_count = (
        pd.Series(claimant).groupby(member_ids).sum().reindex(ids).to_numpy()
    )
    qualifying = _values(
        simulation.calculate(
            "is_child_or_qualifying_young_person_for_universal_credit", year
        )
    ).astype(bool)
    if len(qualifying) != len(person):
        raise ValueError("UC child status must align with the person table.")
    children = uc_family_child_member(
        claimant, qualifying, person["age"].to_numpy(dtype=float)
    )
    child_count = pd.Series(children).groupby(member_ids).sum().reindex(ids).to_numpy()
    couple = claimant_count == 2
    has_children = child_count > 0
    family_type = np.select(
        [couple & has_children, couple, has_children],
        ["COUPLE_WITH_CHILDREN", "COUPLE_NO_CHILDREN", "LONE_PARENT"],
        default="SINGLE",
    )
    return family_type, child_count.astype(float)


def _measured_at_frame_period(frame: Any, year: int | str) -> bool:
    """Whether ``year`` is the period the frame's stored columns hold.

    A frame with no period label is treated as holding the requested year,
    which keeps the frame route of hermetic frames that carry no metadata.
    """

    metadata = getattr(frame, "metadata", None) or {}
    period = metadata.get(UK_TIME_PERIOD_METADATA_KEY)
    if not isinstance(period, str) or not period.strip():
        return True
    return period == str(year)


def compute_uk_measure_input(
    frame: Any,
    simulation: Any,
    entity: str,
    variable: str,
    year: int,
    *,
    frame_columns: bool = True,
) -> tuple[np.ndarray, str]:
    """Compute one policyengine-uk variable at the requested entity grain.

    ``frame_columns`` is false for a simulation whose inputs are not the
    frame's stored columns (the annual income simulation), so a named term
    never reads those columns as its values.
    """

    cgt_measure = _cgt_model_measure(variable, year)
    if cgt_measure is not None:
        if entity != "person":
            raise KeyError(f"CGT calibration measures are person-only: {entity}")
        model_variable, measure_year = cgt_measure
        values, route = compute_uk_measure_input(
            frame, simulation, entity, model_variable, measure_year
        )
        return values, f"engine_period:{measure_year}:{model_variable}:{route}"

    benefit_year = company_car_dated_benefit_year(variable)
    if benefit_year is not None:
        if entity != "person":
            raise KeyError(f"the dated company car benefit is person-only: {entity}")
        values, route = compute_uk_measure_input(
            frame, simulation, entity, _COMPANY_CAR_BENEFIT, benefit_year
        )
        return values, f"engine_period:{benefit_year}:{_COMPANY_CAR_BENEFIT}:{route}"

    if variable == _CGT_TAXABLE_INCOME:
        if entity != "person":
            raise KeyError(f"CGT taxable income is person-only: {entity}")
        parts = {
            name: compute_uk_measure_input(frame, simulation, "person", name, year)[0]
            for name in _CGT_TAXABLE_INCOME_COMPONENTS
        }
        return (
            cgt_taxable_income_from_components(parts),
            "engine_components:capital_gains_tax_taxable_income",
        )

    if variable in _BUS_BOARDING_MEASURES:
        if entity != "household":
            raise KeyError(f"bus boardings are household-only: {entity}")
        return (
            household_bus_boardings(frame, variable),
            f"stage_boardings_per_trip:{_BUS_BOARDING_MEASURES[variable]}",
        )

    if variable in _HIGH_VALUE_HOME_MEASURES:
        if entity != "household":
            raise KeyError(f"high-value home measures are household-only: {entity}")
        return (
            household_high_value_home(frame, variable),
            f"frame_columns:high_value_home_mask:{_HIGH_VALUE_HOME_MEASURES[variable]}",
        )

    if variable == UK_SAVINGS_INTEREST_OUTSIDE_ISAS:
        if entity != "person":
            raise KeyError(f"{variable} is person-only: {entity}")
        return (
            savings_interest_outside_isas(frame),
            "frame_columns:savings_interest_income_less_tax_free_savings_income"
            if _legacy_gross_savings(frame)
            else "frame_columns:savings_interest_income",
        )

    if variable == UK_SPI_OTHER_INVESTMENT_INCOME:
        if entity != "person":
            raise KeyError(f"{variable} is person-only: {entity}")
        other, route = compute_uk_measure_input(
            frame, simulation, "person", "other_investment_income", year
        )
        pension, _ = compute_uk_measure_input(
            frame, simulation, "person", "private_pension_income", year
        )
        return (
            other + annuity_and_trust_share(frame) * pension,
            "engine_components:other_investment_income"
            f"+annuity_and_trust_share*private_pension_income:{route}",
        )

    if variable in DFE_SPRING_TERM_MEASURES:
        if entity != "person":
            raise KeyError(f"DfE spring-term measures are person-only: {entity}")
        status = dfe_spring_term_status(
            lambda name: compute_uk_measure_input(
                frame, simulation, "person", name, year
            )[0],
            year,
        )
        return status[variable], f"dfe_spring_term:{variable}"

    if variable == CENTAX_PARENT_OF_ELIGIBLE_3_4:
        if entity != "person":
            raise KeyError(f"{variable} is person-only: {entity}")
        inputs = {
            name: compute_uk_measure_input(frame, simulation, "person", name, year)[0]
            for name in CENTAX_PARENT_ENGINE_INPUTS
        }
        return (
            parent_of_eligible_3_4_year_old(
                birth_year=inputs["birth_year"],
                country=inputs["country"],
                term_share_before_school=inputs["early_years_term_share_before_school"],
                dependent_child=inputs["is_hbai_dependent_child"],
                benunit_id=frame.table("person")[_ENTITY_LINK["benunit"]].to_numpy(),
                year=year,
            ),
            f"engine_terms_and_benunit_roles:{variable}",
        )
    if variable == CENTAX_EMPLOYEE_MAIN_SOURCE:
        raise KeyError(
            f"{variable} compares the year's income sources; resolve it through "
            "UKMeasureResolver, which computes the annual measures."
        )

    if variable in UK_NAMED_TERMS:
        if entity != "person":
            raise KeyError(f"{variable} is person-only: {entity}")
        return _named_term(
            frame, simulation, variable, year, frame_columns=frame_columns
        )

    if variable in UC_TARGET_VARIABLES:
        if entity != "benunit":
            raise KeyError(f"UC statistical measurements are benunit-only: {entity}")
        return compute_uc_target_measure(
            frame, simulation, variable, year
        ), "uc_claim_statistical_proxy"
    if variable == UK_CHILD_BENEFIT_CHILD_COUNT:
        if entity != "benunit":
            raise KeyError(f"{variable} is benunit-only: {entity}")
        children = _values(simulation.calculate(_CHILD_BENEFIT_CHILD, year))
        members = frame.table("person")["person_benunit_id"].to_numpy()
        ids = frame.table("benunit")["benunit_id"].to_numpy()
        counts = (
            pd.Series(children.astype(float))
            .groupby(members)
            .sum()
            .reindex(ids, fill_value=0.0)
        )
        return counts.to_numpy(dtype=float), f"engine_members:{_CHILD_BENEFIT_CHILD}"
    if variable == "uc_calibration_child_entitlement":
        if entity != "benunit":
            raise KeyError(f"UC child entitlement is benunit-only: {entity}")
        return uc_child_entitlement(
            frame, simulation, year
        ), "uc_child_element_entitlement_proxy"
    if variable in _UC_CALIBRATION_VARIABLES | UC_PAID_TARGET_VARIABLES:
        if entity != "benunit":
            raise KeyError(f"UC calibration composition is benunit-only: {entity}")
        family_type, child_count = _uc_calibration_composition(frame, simulation, year)
        if variable == "uc_calibration_administrative_family_type":
            return uc_administrative_family_type(
                frame, simulation, year, child_count
            ), "uc_allowance_and_reported_child_proxy"
        values = (
            family_type if variable == "uc_calibration_family_type" else child_count
        )
        return values, "frs_relationships_and_uc_child_status"

    definition = simulation.tax_benefit_system.variables.get(variable)
    if definition is None:
        raise KeyError(f"policyengine-uk has no variable {variable!r}")
    native = definition.entity.key
    table = frame.table(entity)
    raw = simulation.calculate(variable, year)

    if native == entity:
        values = _values(raw)
        route = "native"
    else:
        native_values = _values(raw)
        if native_values.dtype.kind in {"O", "U", "S", "b"}:
            if entity == "person" and native in ("benunit", "household"):
                native_table = frame.table(native)
                lookup = pd.Series(
                    native_values, index=native_table[_ENTITY_ID[native]].to_numpy()
                )
                keys = frame.table("person")[_ENTITY_LINK[native]].to_numpy()
                values = lookup.loc[keys].to_numpy()
                route = f"categorical_broadcast_{native}_to_person"
            elif native == "person" and native_values.dtype.kind == "b":
                person = frame.table("person")
                collapsed = (
                    pd.Series(native_values.astype(bool))
                    .groupby(person[_ENTITY_LINK[entity]].to_numpy())
                    .max()
                )
                keys = table[_ENTITY_ID[entity]].to_numpy()
                values = collapsed.loc[keys].to_numpy().astype(float)
                route = f"bool_any_collapse_person_to_{entity}"
            else:
                raise KeyError(
                    f"no categorical mapping from {native} to {entity} for {variable!r}"
                )
        else:
            mapped = simulation.calculate(variable, year, map_to=entity)
            values = _values(mapped)
            route = f"map_to_{entity}"

    if len(values) != len(table):
        raise ValueError(
            f"{variable!r} produced {len(values)} values for {len(table)} "
            f"{entity} rows."
        )
    if values.dtype.kind not in {"O", "U", "S"}:
        values = values.astype(float)
    return values, route


def _named_term(
    frame: Any, simulation: Any, variable: str, year: int, *, frame_columns: bool
) -> tuple[np.ndarray, str]:
    """A named term from its leaves, all read from one source (microcosm#1095).

    At the frame's own period the stored columns are the values, so a term
    whose every leaf the frame stores reads them there (the profit after the
    relief). Otherwise the engine computes every leaf at ``year``, as it does
    every other stored value (microcosm#1324): a term never mixes the frame's
    columns with the engine's, so total income after the relief takes the
    profit from the engine, as it takes the total.
    """

    leaves = named_term_leaves(variable, UK_NAMED_TERMS)
    person = frame.table("person")
    if (
        frame_columns
        and _measured_at_frame_period(frame, year)
        and all(leaf in person for leaf in leaves)
    ):
        values = evaluate_named_term(
            variable,
            UK_NAMED_TERMS,
            lambda leaf: person[leaf].to_numpy(dtype=float),
        )
        return values, f"frame_columns:{variable}"
    values = evaluate_named_term(
        variable,
        UK_NAMED_TERMS,
        lambda leaf: compute_uk_measure_input(frame, simulation, "person", leaf, year)[
            0
        ],
    )
    return values, f"engine_components:{variable}"


def compute_uc_paid_diagnostic_masks(
    frame: Any, simulation: Any, year: int
) -> dict[str, np.ndarray]:
    """Return out-of-fit Boolean masks in the frame's benefit-unit row order.

    The simulation must use that same row order, as for all UK measure inputs.
    Callers retain their own weights and source-ancestry aggregation. Model
    zero awards are labelled as such: they do not identify administrative open
    nil-payment claims. Family and child-count partitions are separate, matching
    the two available publisher cubes rather than inventing their joint.
    """
    uc = _values(simulation.calculate("universal_credit", year))
    if (
        uc.ndim != 1
        or len(uc) != len(frame.table("benunit"))
        or uc.dtype.kind not in "biuf"
        or not np.isfinite(uc).all()
        or (uc < 0).any()
    ):
        raise ValueError(
            "UC diagnostic awards must be finite nonnegative benunit values."
        )
    structural_family, reported_children = _uc_calibration_composition(
        frame, simulation, year
    )
    administrative_family = uc_administrative_family_type(
        frame, simulation, year, reported_children
    )
    own_qualifying_children = compute_uc_target_measure(
        frame, simulation, "uc_tcl_qualifying_child_count", year
    )
    entitled = uc_child_entitlement(frame, simulation, year)
    paid = uc > 0
    masks = {
        "paid.total": paid,
        "model.zero_award": uc == 0,
        "paid.child_entitled": paid & entitled,
        "paid.no_child_entitlement": paid & ~entitled,
        "paid.family_measure_disagreement": paid
        & (administrative_family != structural_family),
        "paid.child_count_measure_disagreement": paid
        & (reported_children != own_qualifying_children),
    }
    partitions = {
        "family": {
            category: administrative_family == category
            for category in (
                "SINGLE",
                "LONE_PARENT",
                "COUPLE_NO_CHILDREN",
                "COUPLE_WITH_CHILDREN",
                "UNKNOWN",
            )
        },
        "children": {
            **{str(count): reported_children == count for count in range(5)},
            "5_or_more": reported_children >= 5,
        },
    }
    for dimension, categories in partitions.items():
        for category, selected in categories.items():
            masks[f"paid.{dimension}.{category}"] = paid & selected
            masks[f"paid_child_entitled.{dimension}.{category}"] = (
                paid & entitled & selected
            )
            masks[f"paid_no_child_entitlement.{dimension}.{category}"] = (
                paid & ~entitled & selected
            )
    return masks


ENGINE_WEIGHT_SCALE_REASON = (
    "engine population representation: household weights scaled from the "
    "engine block's mass to the pool's so weight-share formulas (a national "
    "total allocated by x*w / sum(x*w)) see the pool's denominator; engine "
    "scratch only, discarded after resolution"
)


def _release_identifier_tables(
    tables: Mapping[str, pd.DataFrame], universe: Any | None
) -> dict[str, pd.DataFrame] | None:
    """The engine tables on the release's identifiers, or None if they already are.

    The build identifiers the release keeps beside them are not engine inputs
    and do not go to the scratch file.
    """

    whole = (
        None
        if universe is None
        else {entity: universe.table(entity) for entity in UK_BUILD_IDENTIFIER_COLUMNS}
    )
    released = uk_release_identifier_tables(
        {entity: tables[entity] for entity in UK_BUILD_IDENTIFIER_COLUMNS},
        universe=whole,
    )
    result = {}
    changed = False
    for entity, carrier in UK_BUILD_IDENTIFIER_COLUMNS.items():
        if carrier in tables[entity].columns:
            # Already on release identifiers (a loaded release): leave it.
            return None
        table = released[entity].drop(columns=[carrier])
        changed = changed or not table.equals(tables[entity])
        result[entity] = table
    return result if changed else None


def _engine_scratch_frame(
    frame: Any,
    *,
    engine_weight_scale: float | None = None,
    identifier_universe: Any | None = None,
) -> tuple[Any, tuple[str, ...]]:
    """The frame a scratch-mode engine loads, and the columns it leaves behind.

    The scratch H5 is an engine boundary like the release export, so the
    release export's reviewed drops (``UK_RELEASE_EXPORT_DROPPED_COLUMNS``)
    leave here too. Among them ``property_wealth`` is formula-owned in
    policyengine-uk: a persisted copy would override the engine's sum of the
    three persisted property components in the calibration year
    (microcosm#1106). The resolver's own frame keeps every column;
    frame-column measures read it.

    The nation-native alias codes of the derived geography layers
    (microcosm#931) are NA outside their own nation by design and are never
    engine inputs; the single-year dataset policyengine-uk loads refuses any
    NaN column, so they leave here exactly as they leave at the export
    boundary.

    ``engine_weight_scale`` multiplies the household weights the engine sees
    (and only those: the resolver's own frame keeps the block's true mass).
    A per-clone engine block carries a K-th of the pool, so a formula that
    allocates a national total by weighted share would hand every block the
    whole total; scaled to the pool's mass each block hands out a share of it
    instead. That share is the pool's for identical clone copies; for clones
    that differ, the resolver's pool-share correction (``engine_pool_shares``)
    sets each share formula to the pool's value. The scaling is declared on
    the engine frame's mass log.

    The identifiers leave as the release's too (microcosm#1194,
    ``national_frame.uk_release_identifier_tables``): policyengine-uk stores
    them as 32-bit integers and keys a person's birth month on ``person_id``,
    so a solve measured on other identifiers fits a deal of birth dates the
    released file does not have. ``identifier_universe`` is the whole frame
    when this one is a per-clone block of it, so a block's rows take the
    identifiers they have in the release. The resolver's own frame keeps the
    build identifiers.

    A frame that needs none of this is returned as is.
    """

    trimmed: dict[str, pd.DataFrame] = {}
    for entity, columns in UK_RELEASE_EXPORT_DROPPED_COLUMNS.items():
        table = frame.table(entity)
        present = [column for column in columns if column in table.columns]
        if present:
            trimmed[entity] = table.drop(columns=present)
    household = trimmed.get("household", frame.table("household"))
    kept = without_uk_native_alias_columns(household)
    scale = None if engine_weight_scale is None else float(engine_weight_scale)
    if scale is not None and not (np.isfinite(scale) and scale > 0.0):
        raise ValueError("engine weight scale must be a positive finite factor.")
    renumbered = _release_identifier_tables(
        {
            **{
                entity: trimmed.get(entity, frame.table(entity))
                for entity in UK_BUILD_IDENTIFIER_COLUMNS
            },
            "household": kept,
        },
        identifier_universe,
    )
    if (
        not trimmed
        and kept is household
        and renumbered is None
        and (scale is None or scale == 1.0)
    ):
        return frame, ()
    dropped = tuple(
        column
        for entity in UK_RELEASE_EXPORT_DROPPED_COLUMNS
        for column in frame.table(entity).columns
        if entity in trimmed and column not in trimmed[entity].columns
    ) + tuple(c for c in household.columns if c not in kept.columns)
    tables = {name: frame.table(name) for name in frame.entities}
    tables.update(trimmed)
    tables["household"] = kept
    if renumbered is not None:
        tables.update(renumbered)
    weights = {entity: frame.weights_for(entity) for entity in frame.weighted_entities}
    mass_log = frame.mass_log
    if scale is not None and scale != 1.0:
        if "household" not in weights:
            raise ValueError("engine weight scaling needs explicit household weights.")
        household_weights = weights["household"]
        scaled = Weights(
            np.asarray(household_weights.values, dtype=np.float64) * scale,
            kind=household_weights.kind,
        )
        mass_log = (
            *mass_log,
            MassChangeRecord(
                entity="household",
                old_total=float(household_weights.total),
                new_total=float(scaled.total),
                declared_factor=scale,
                reason=ENGINE_WEIGHT_SCALE_REASON,
            ),
        )
        weights["household"] = scaled
    # The scratch frame shares the columns of every table it does not
    # trim, keep or renumber.
    engine_frame = Frame.adopt(
        {**tables, **{name: frame.link(name) for name in frame.links}},
        frame.schema,
        weights,
        frame.strata,
        mass_log=mass_log,
        metadata=frame.metadata,
    )
    return engine_frame, dropped


def engine_bus_pricing_parameters(tax_benefit_system: Any, year: int) -> dict[str, Any]:
    """policyengine-uk's bus boardings per trip and yield per boarding by area.

    Read at ``year`` in the resolver's own period form (the engine resolves
    a year to its 1 January instant) for every area the stage prices
    (``UK_ENGINE_BUS_AREA_BY_STAGE_AREA``); raises AttributeError when the
    engine carries no such parameters. An engine that moves the benchmark
    yield by the published fares index adds its ``benchmark_year`` and
    ``local_bus_fares_index_ratio``, the index in ``year`` over the benchmark
    year's, by the areas the fare receipts move by.
    """

    from microcosm.build.uk_runtime.bus_fare_pricing import (
        UK_ENGINE_BUS_AREA_BY_STAGE_AREA,
    )
    from microcosm.build.uk_runtime.ledger_targets import (
        UK_ENGINE_BUS_INDEX_AREA_BY_SERIES,
    )

    parameters = getattr(tax_benefit_system, "parameters", None)
    if parameters is None:
        raise AttributeError("the engine exposes no parameters")
    bus = parameters(str(int(year))).gov.dft.bus
    engine: dict[str, Any] = {
        name: {
            area: float(getattr(getattr(bus, name), area))
            for area in UK_ENGINE_BUS_AREA_BY_STAGE_AREA.values()
        }
        for name in ("boardings_per_trip", "yield_per_boarding")
    }
    # From policyengine-uk 2.145.0 (PolicyEngine/policyengine-uk#2546) the
    # benchmark yield moves with each area's fares index, read as the engine
    # reads it: the model year's blend over the benchmark year's.
    index = getattr(bus, "local_bus_fares_index", None)
    benchmark_year = getattr(bus, "benchmark_year", None)
    if index is not None and benchmark_year is not None:
        benchmark = parameters(
            f"{int(benchmark_year)}-01-01"
        ).gov.dft.bus.local_bus_fares_index
        engine["benchmark_year"] = int(benchmark_year)
        engine["local_bus_fares_index_ratio"] = {
            area: float(getattr(index, area)) / float(getattr(benchmark, area))
            for area in UK_ENGINE_BUS_INDEX_AREA_BY_SERIES.values()
        }
    return engine


class UKMeasureResolver:
    """B2 measure provider backed by a policyengine-uk Microsimulation.

    ``engine_pool_shares`` makes the resolver one per-clone engine block of
    the dense measure step (microcosm#931): a :class:`PoolShare` for each of
    policyengine-uk's share formulas (``UK_ENGINE_POPULATION.corrected``),
    carrying the block's ``engine_weight_scale``. Right after its simulation
    is built the resolver opens the shared :class:`EngineBlock` on it, with
    the UK declaration and the measure pass, which records and never raises
    (María's ruling of 2026-11-06). Every simulation the resolver builds then
    reads the pool's shares, and :meth:`receipt` says how;
    :meth:`close_engine_block` judges what the block computed, once it has
    computed everything. Scratch mode only.
    """

    def __init__(
        self,
        *,
        simulation_source: Path | None,
        scratch_dir: Path,
        year: int,
        frame: Any,
        microsimulation_factory: Any | None = None,
        engine_weight_scale: float | None = None,
        engine_identifier_universe: Any | None = None,
        engine_pool_shares: Mapping[str, PoolShare] | None = None,
    ):
        self.year = int(year)
        self._engine_weight_scale = (
            None if engine_weight_scale is None else float(engine_weight_scale)
        )
        self._engine_pool_block: EngineBlock | None = None
        if engine_pool_shares is not None:
            # A block's shares carry the factor its engine weights do (1 when
            # unscaled); checked before any engine is built.
            validate_pool_shares(
                UK_ENGINE_POPULATION,
                engine_pool_shares,
                weight_scale=(
                    1.0
                    if self._engine_weight_scale is None
                    else self._engine_weight_scale
                ),
            )
        policyengine_uk = _policyengine_uk_module()
        factory = (
            microsimulation_factory
            if microsimulation_factory is not None
            else policyengine_uk.Microsimulation
        )
        if simulation_source is None:
            if frame is None:
                raise ValueError("scratch-mode UKMeasureResolver requires a frame.")
            scratch_dir.mkdir(parents=True, exist_ok=True)
            source_path = scratch_dir / "simulation-input.h5"
            engine_frame, dropped = _engine_scratch_frame(
                frame,
                engine_weight_scale=self._engine_weight_scale,
                identifier_universe=engine_identifier_universe,
            )
            write_uk_national_frame(engine_frame, source_path)
            _project_scratch_engine_input(source_path, self.year)
            mode = "scratch_frame_export"
            # The scratch engine holds no year after the resolver's.
            simulation_end_year: int | None = self.year
        else:
            if self._engine_weight_scale is not None:
                raise ValueError(
                    "engine weight scaling needs scratch-mode resolution; a direct "
                    "H5 source carries its own weights."
                )
            if engine_identifier_universe is not None:
                raise ValueError(
                    "an identifier universe needs scratch-mode resolution; a direct "
                    "H5 source carries its own identifiers."
                )
            if engine_pool_shares is not None:
                raise ValueError(
                    "pool shares need scratch-mode resolution; a direct H5 source "
                    "carries its own weights and is no engine block of a pool."
                )
            dropped = ()
            source_path = Path(simulation_source)
            mode = "direct_h5"
            # A release is scored as users load it: policyengine-uk's whole
            # projection and its checks on every year.
            simulation_end_year = None
            if frame is None:
                frame, _provenance = load_uk_national_frame(source_path)
        self.frame = frame
        self._engine_scratch_dropped_columns = tuple(dropped)
        self._factory = factory
        self._source_path = source_path
        self._simulation_end_year = simulation_end_year
        self._counterfactuals: dict[tuple[str, str | None], Any] = {}
        self._counterfactual_measures: dict[str, dict[str, Any]] = {}
        # The domestic energy measures, computed together on first read.
        self._household_energy_cache: dict[str, np.ndarray] | None = None
        reserved = {
            str(name)
            for name in frame.table("person")
            if _cgt_model_measure(str(name), self.year) is not None
        }
        if reserved:
            raise ValueError(
                "CGT calibration measures must not be persisted as source inputs: "
                f"{sorted(reserved)}"
            )
        persisted_boardings = sorted(
            set(_BUS_BOARDING_MEASURES) & set(map(str, frame.table("household")))
        )
        if persisted_boardings:
            raise ValueError(
                "Bus boarding measures must not be persisted as source inputs: "
                f"{persisted_boardings}"
            )
        persisted_high_value = sorted(
            set(_HIGH_VALUE_HOME_MEASURES) & set(map(str, frame.table("household")))
        )
        if persisted_high_value:
            raise ValueError(
                "High-value home measures must not be persisted as source inputs: "
                f"{persisted_high_value}"
            )
        for reserved in (
            UK_SAVINGS_INTEREST_OUTSIDE_ISAS,
            UK_SPI_OTHER_INVESTMENT_INCOME,
        ):
            if reserved in set(map(str, frame.table("person"))):
                raise ValueError(f"{reserved} must not be persisted as a source input.")
        persisted_spring_term = sorted(
            set(DFE_SPRING_TERM_MEASURES) & set(map(str, frame.table("person")))
        )
        if persisted_spring_term:
            raise ValueError(
                "DfE spring-term measures must not be persisted as source inputs: "
                f"{persisted_spring_term}"
            )
        persisted_centax = sorted(
            set(CENTAX_PARENT_MEASURES) & set(map(str, frame.table("person")))
        )
        if persisted_centax:
            raise ValueError(
                "CenTax parent measures must not be persisted as source inputs: "
                f"{persisted_centax}"
            )
        self.simulation = self._new_simulation()
        validate_uc_claimant_input(self.simulation, frame.table("person"), self.year)
        self.contract_targets = _uk_contract_targets()
        bound_cgt_periods = {}
        # The years a dated measure is computed at besides this one: an engine
        # block corrects its shares at each one its scratch engine holds
        # (microcosm#931).
        bound_years: set[int] = set()
        for target_id, target in self.contract_targets.items():
            binding = target["bindings"]["policyengine"]
            for name in _binding_variable_names(binding):
                # A company car benefit dated by its name is priced in that
                # year, so it must be measured there, as a CGT measure is.
                benefit_year = company_car_dated_benefit_year(name)
                if benefit_year is not None and (
                    int(binding.get("measurement_period", self.year)) != benefit_year
                ):
                    raise ValueError(
                        f"company car benefit year/period mismatch: {target_id}"
                    )
                if benefit_year is not None:
                    bound_years.add(int(benefit_year))
                cgt_measure = _cgt_model_measure(name, self.year)
                if cgt_measure is None:
                    continue
                model_variable, measure_year = cgt_measure
                if int(binding.get("measurement_period", self.year)) != measure_year:
                    raise ValueError(
                        f"CGT amount/threshold period mismatch: {target_id}"
                    )
                bound_cgt_periods[name] = {
                    "model_variable": model_variable,
                    "measurement_period": measure_year,
                }
                bound_years.add(int(measure_year))
        self._receipt = {
            "mode": mode,
            "source_path": str(source_path),
            "policyengine_uk_version": _policyengine_uk_version(policyengine_uk),
            "cgt_period_contract": {
                "version": "uk-cgt-measurement-v3",
                "input_period": getattr(frame, "metadata", {}).get("time_period"),
                "calibration_period": self.year,
                "default_engine_period": self.year,
                "bound_measurements": bound_cgt_periods,
                "dated_measures": {
                    "naming": (
                        "cgt_<disposal_year>_<gains|tax|badr_gains|taxable_income>"
                    ),
                    "derived_measures": {
                        _CGT_TAXABLE_INCOME: _CGT_TAXABLE_INCOME_DEFINITION
                    },
                    "scanned_binding_keys": list(_BINDING_VARIABLE_KEYS),
                    "period": "explicit_disposal_year_in_variable_name",
                    "policy_threshold_period": "binding.measurement_period",
                },
                "model_variables": dict(_CGT_CALIBRATION_VARIABLES),
                "gains_basis": "after_losses_before_annual_exempt_amount",
                "losses_treatment": "already_in_net_gains_no_second_deduction",
                "population": "individuals",
                "taxpayer_proxy": "engine_year_net_gains_above_engine_year_aea",
                "gate_parameter": "gov.hmrc.cgt.annual_exempt_amount",
                "input_mutation": False,
            },
        }

        self._uc_tcl_measures_used: set[str] = set()
        self._uc_paid_measures_used: set[str] = set()
        self._annual_income_measures_used: set[str] = set()
        self._annual_income_fallback: str | None = None
        self._annual_income_simulation_cache: Any | None = None
        self._annual_income_factors: dict[str, float] = {}
        if engine_pool_shares is not None:
            # After the simulation is built and its roles validated, before
            # anything reads it: the dataset's year, this year and every
            # dated measure's year up to this one are the periods the block
            # computes at. Pool shares need a scratch engine, which holds no
            # later year: a measure dated later is refused before it is
            # computed (:meth:`_refuse_dated_measure_after_window`), so the
            # block neither checks the engine's growth nor sets the pool's
            # shares there.
            dataset_year = self._dataset_year()
            held_years = {
                bound_year for bound_year in bound_years if bound_year <= self.year
            }
            self._engine_pool_block = EngineBlock(
                self.simulation,
                engine_pool_shares,
                declaration=UK_ENGINE_POPULATION,
                policy=MEASURE_PASS,
                periods=(dataset_year, self.year, *held_years),
                dataset_year=dataset_year,
            )
            self._factory = self._engine_pool_block.wrap(self._factory)

    def close_engine_block(self) -> None:
        """Judge what this engine block's simulations computed (microcosm#931).

        The dense measure step calls it once the block has resolved every
        measure and local metric, before reading :meth:`receipt`; the
        receipt then carries the verdict (``engine_population_reach``). A
        resolver that is no engine block has nothing to judge.
        """

        block = getattr(self, "_engine_pool_block", None)
        if block is not None:
            block.close()

    def release(self) -> None:
        """Release every simulation this resolver built, and let go of them.

        Its simulation, each counterfactual and the annual-income simulation
        go through
        :func:`~microcosm.frame.adapters.engine_release.release_engine_simulation`,
        which empties their holders: an array nothing else holds is freed
        before any collection, although policyengine-uk simulations refer to
        themselves. Every field that leads to one is emptied, the engine
        block and the factory it wraps among them, so a collection frees the
        rest even while the resolver is held.
        ``_new_simulation`` built each one from the file, so none is shared
        with a simulation that lives on. Call it once every measure is
        resolved and the receipt is read: the resolver computes nothing
        after it.
        """

        simulations = [
            self.simulation,
            *self._counterfactuals.values(),
            self._annual_income_simulation_cache,
        ]
        self.simulation = None
        self._counterfactuals = {}
        self._annual_income_simulation_cache = None
        self._engine_pool_block = None
        self._factory = None
        for simulation in simulations:
            if simulation is not None:
                release_engine_simulation(simulation)

    def _note_engine_request(self, variable: str) -> None:
        block = getattr(self, "_engine_pool_block", None)
        if block is not None:
            block.note_request(variable, self.year)

    def _refuse_pool_share_substitution(
        self, names: Iterable[str | None], route: str
    ) -> None:
        """Refuse a sibling that would change what the block's correction read."""

        block = getattr(self, "_engine_pool_block", None)
        if block is not None:
            block.refuse_substitution(names, route)

    def use_current_income_for_annual_measures(self, *, reason: str) -> None:
        """Let a frame without annual income descriptors read current values.

        Only a file built before the descriptors existed (the incumbent a
        candidate is scored against) takes this: its annual measures are its
        current ones, a share of 1 and no other spells. A frame that carries
        the descriptors still reads them, and any other frame without them
        refuses every annual measure.
        """

        if not str(reason).strip():
            raise ValueError("the current-income fallback needs a reason.")
        self._annual_income_fallback = str(reason)

    def _carries_annual_income_descriptors(self) -> bool:
        person = self.frame.table("person")
        present = [
            column for column in FRS_ANNUAL_INCOME_OUTPUT_COLUMNS if column in person
        ]
        if present and len(present) != len(FRS_ANNUAL_INCOME_OUTPUT_COLUMNS):
            missing = sorted(set(FRS_ANNUAL_INCOME_OUTPUT_COLUMNS) - set(present))
            raise ValueError(
                f"The frame carries only some annual income descriptors; missing "
                f"{missing}."
            )
        return bool(present)

    def validate_period(self, period: int | str) -> None:
        """Refuse thresholds and simulated inputs from different periods."""
        if str(period) != str(self.year):
            raise ValueError(
                f"UK measurement period {self.year} does not match target period "
                f"{period}."
            )

    def knows(self, entity: str, variable: str) -> bool:
        """Whether a route in :func:`compute_uk_measure_input` reaches here.

        The resolution loop turns a False into a named refusal; anything this
        answers True to must actually compute, or the operator gets a wrapped
        provider exception instead of the fence's message.
        """

        if (
            variable
            in _UC_CALIBRATION_VARIABLES
            | UC_TARGET_VARIABLES
            | UC_PAID_TARGET_VARIABLES
        ):
            return entity == "benunit"
        if variable == UK_CHILD_BENEFIT_CHILD_COUNT:
            return entity == "benunit" and self.knows("person", _CHILD_BENEFIT_CHILD)
        if variable in _BUS_BOARDING_MEASURES or variable in _HIGH_VALUE_HOME_MEASURES:
            return entity == "household"
        if variable == UK_SAVINGS_INTEREST_OUTSIDE_ISAS:
            return entity == "person" and "savings_interest_income" in set(
                map(str, self.frame.table("person"))
            )
        if variable == UK_SPI_OTHER_INVESTMENT_INCOME:
            return (
                entity == "person"
                and self.knows("person", "other_investment_income")
                and self.knows("person", "private_pension_income")
            )
        if variable in DFE_SPRING_TERM_MEASURES:
            return entity == "person" and all(
                self.knows("person", name) for name in DFE_SPRING_TERM_ENGINE_INPUTS
            )
        if variable == CENTAX_PARENT_OF_ELIGIBLE_3_4:
            return entity == "person" and all(
                self.knows("person", name) for name in CENTAX_PARENT_ENGINE_INPUTS
            )
        if variable == CENTAX_EMPLOYEE_MAIN_SOURCE:
            return entity == "person" and all(
                self.knows("person", name) for name in CENTAX_EMPLOYEE_SOURCE_INPUTS
            )
        cgt_measure = _cgt_model_measure(variable, self.year)
        if cgt_measure is not None:
            return entity == "person" and self.knows(entity, cgt_measure[0])
        if company_car_dated_benefit_year(variable) is not None:
            return entity == "person" and self.knows(entity, _COMPANY_CAR_BENEFIT)
        if variable == _CGT_TAXABLE_INCOME:
            return entity == "person" and all(
                self.knows("person", name) for name in _CGT_TAXABLE_INCOME_COMPONENTS
            )
        if variable in UK_NAMED_TERMS:
            return entity == "person" and all(
                self.knows("person", name)
                for name in named_term_leaves(variable, UK_NAMED_TERMS)
            )
        if variable in UK_HOUSEHOLD_ENERGY_MEASURES:
            return entity == "household"
        if variable in UK_ANNUAL_INCOME_MEASURES:
            readable = (
                self._carries_annual_income_descriptors()
                or self._annual_income_fallback is not None
            )
            return readable and self.knows(entity, UK_ANNUAL_INCOME_MEASURES[variable])
        definition = self.simulation.tax_benefit_system.variables.get(variable)
        if definition is None or entity not in _ENTITY_ID:
            return False
        native = definition.entity.key
        if native == entity:
            return True
        if "person" in (native, entity):
            # Person-to-group and group-to-person are covered by the
            # broadcast, any-collapse, and map_to routes alike.
            return True
        # Group to group has only the numeric map_to route: a categorical or
        # boolean variable has no mapping between benunit and household and
        # refuses here rather than deep inside the provider.
        return getattr(definition, "value_type", None) in (int, float)

    def entity_for(self, variable: str) -> str | None:
        if variable in _BUS_BOARDING_MEASURES or variable in _HIGH_VALUE_HOME_MEASURES:
            return "household"
        if variable == UK_CHILD_BENEFIT_CHILD_COUNT:
            return "benunit"
        if variable in (
            UK_SAVINGS_INTEREST_OUTSIDE_ISAS,
            UK_SPI_OTHER_INVESTMENT_INCOME,
        ):
            return "person"
        if _cgt_model_measure(variable, self.year) is not None:
            return "person"
        if company_car_dated_benefit_year(variable) is not None:
            return "person"
        if (
            variable in UK_NAMED_TERMS
            or variable in DFE_SPRING_TERM_MEASURES
            or variable in CENTAX_PARENT_MEASURES
        ):
            return "person"
        if variable in UK_HOUSEHOLD_ENERGY_MEASURES:
            return "household"
        if variable in UK_ANNUAL_INCOME_MEASURES:
            return self.entity_for(UK_ANNUAL_INCOME_MEASURES[variable])
        if (
            variable
            in _UC_CALIBRATION_VARIABLES
            | UC_TARGET_VARIABLES
            | UC_PAID_TARGET_VARIABLES
        ):
            return "benunit"
        definition = self.simulation.tax_benefit_system.variables.get(variable)
        if definition is None:
            return None
        return str(definition.entity.key)

    def _refuse_dated_measure_after_window(self, variable: str) -> None:
        """Refuse a measure dated after the last year a scratch engine holds.

        A scratch engine stops at the resolver's year: its dataset is projected
        no further, and policyengine-uk's Universal Credit rebalancing loop
        did not run for a later year. policyengine-uk still answers a read
        there, from the last year's inputs, with other values than a release
        gives. A direct H5 keeps the whole projection and answers every year.
        :meth:`knows` still answers for the measure, so the refusal reaches
        the operator with its reason, not as an unknown variable.
        """

        end_year = getattr(self, "_simulation_end_year", None)
        if end_year is None:
            return
        measure_year = _dated_measure_year(variable)
        if measure_year is not None and measure_year > end_year:
            raise ValueError(
                f"{variable} is measured in {measure_year}, but this resolver's "
                f"scratch engine holds no year after {end_year}: the engine's "
                "projection and its Universal Credit rebalancing loop stop "
                "there, so the values would not be the ones a release gives. "
                "Measure it from a direct H5 source, or with a resolver whose "
                f"year is {measure_year} or later."
            )

    def compute(self, entity: str, variable: str) -> tuple[np.ndarray, str]:
        self._refuse_dated_measure_after_window(variable)
        self._note_engine_request(variable)
        if variable in UK_ANNUAL_INCOME_MEASURES:
            return self._annual_income_measure(entity, variable)
        if variable == CENTAX_EMPLOYEE_MAIN_SOURCE:
            return self._employment_main_income_source(entity)
        if variable in UK_HOUSEHOLD_ENERGY_MEASURES:
            return self._household_energy(entity, variable)
        result = compute_uk_measure_input(
            self.frame, self.simulation, entity, variable, self.year
        )
        if variable.startswith("uc_tcl_") and variable in UC_TARGET_VARIABLES:
            self._uc_tcl_measures_used.add(variable)
        if variable in UC_PAID_TARGET_VARIABLES:
            if not hasattr(self, "_uc_paid_measures_used"):
                self._uc_paid_measures_used = set()
            self._uc_paid_measures_used.add(variable)
        return result

    def counterfactual_delta(
        self, binding: Mapping[str, Any], period: int | str
    ) -> tuple[np.ndarray, str]:
        """A binding's per-row output delta under its input substitution.

        One extra simulation per (zeroed input, folded-into) pair, from the same
        source at the measurement year: the zeroed input is set to zero and its
        amount added to the folded-into input (salary sacrifice returned to
        pay, uk-data's recipe), and the output's delta against this resolver's
        baseline comes back for the binding's entity (microcosm#1069 c11).

        A binding that declares ``allocation`` splits the delta by HMRC rate
        category instead (microcosm#1095, uk-data#533): its output is the rise
        in tax on the declared taxable income under each person's schedule,
        computed once per substitution pair and cached. The old adjusted-net-
        income ``band`` test stays refused: it compared after-allowance
        thresholds and ignored the Scottish bands.
        """

        self.validate_period(period)
        if binding.get("band"):
            raise ValueError(
                "banded counterfactual measures are refused: the band test "
                "compares adjusted net income with after-allowance thresholds "
                "and ignores the Scottish bands; declare a rate-class "
                "allocation instead (microcosm#1095)"
            )
        if binding.get("kind") != "input_substitution_counterfactual":
            raise ValueError(f"unsupported counterfactual kind {binding.get('kind')!r}")
        zeroed = str(binding["zeroed_input"])
        folded = binding.get("folded_into")
        folded = None if folded is None else str(folded)
        output = str(binding["output_variable"])
        self._refuse_dated_measure_after_window(output)
        entity = str(binding.get("from_entity") or "person")
        direction = str(binding.get("output_delta", "counterfactual_minus_baseline"))
        if direction not in (
            "counterfactual_minus_baseline",
            "baseline_minus_counterfactual",
        ):
            raise ValueError(f"unsupported output_delta {direction!r}")
        metric = str(binding.get("metric_name") or output)
        self._note_engine_request(output)
        allocation = binding.get("allocation")
        if allocation is not None:
            rate_class = _declared_rate_class(allocation, output, direction, entity)
            delta = self._rate_class_relief(zeroed, folded)[rate_class]
            self._counterfactual_measures[metric] = {
                "entity": entity,
                "zeroed_input": zeroed,
                "folded_into": folded,
                "output_variable": output,
                "output_delta": direction,
                "allocation": str(allocation["kind"]),
                "rate_class": rate_class,
                "rows_nonzero": int(np.count_nonzero(delta)),
            }
            route = (
                f"policyengine-uk counterfactual: {zeroed} set to zero"
                + (f" and folded into {folded}" if folded else "")
                + f"; rise in tax on {entity}.{output} at the {rate_class} rate"
            )
            return delta, route
        counterfactual = self._counterfactual_simulation(zeroed, folded)
        baseline_values, _ = compute_uk_measure_input(
            self.frame, self.simulation, entity, output, self.year
        )
        counterfactual_values, _ = compute_uk_measure_input(
            self.frame, counterfactual, entity, output, self.year
        )
        delta = np.asarray(counterfactual_values, dtype=float) - np.asarray(
            baseline_values, dtype=float
        )
        if direction == "baseline_minus_counterfactual":
            delta = -delta
        self._counterfactual_measures[metric] = {
            "entity": entity,
            "zeroed_input": zeroed,
            "folded_into": folded,
            "output_variable": output,
            "output_delta": direction,
            "rows_nonzero": int(np.count_nonzero(delta)),
        }
        route = (
            f"policyengine-uk counterfactual: {zeroed} set to zero"
            + (f" and folded into {folded}" if folded else "")
            + f"; {entity}.{output} {direction}"
        )
        return delta, route

    def _rate_class_relief(
        self, zeroed: str, folded: str | None
    ) -> Mapping[str, np.ndarray]:
        """Each person's rise in tax on earned income by rate class, cached."""

        cache = getattr(self, "_rate_class_reliefs", None)
        if cache is None:
            cache = self._rate_class_reliefs = {}
            self._rate_class_receipts = {}
        key = (zeroed, folded)
        if key in cache:
            return cache[key]
        counterfactual = self._counterfactual_simulation(zeroed, folded)
        income = str(UK_RATE_CLASS_ALLOCATION["taxable_income"])
        flag = str(UK_RATE_CLASS_ALLOCATION["schedule_flag"])
        baseline_income, _ = compute_uk_measure_input(
            self.frame, self.simulation, "person", income, self.year
        )
        counterfactual_income, _ = compute_uk_measure_input(
            self.frame, counterfactual, "person", income, self.year
        )
        scottish, _ = compute_uk_measure_input(
            self.frame, self.simulation, "person", flag, self.year
        )
        # A donor's grossed-up Gift Aid extends their bands; returning the
        # sacrifice to pay does not change the gift.
        gross_gift, _ = compute_uk_measure_input(
            self.frame,
            self.simulation,
            "person",
            str(UK_RATE_CLASS_ALLOCATION["gift_aid_extends_bands"]),
            self.year,
        )
        # The simulation's own parameters at the measurement year are its
        # fiscal-year values, so the Scottish bands are the ones in force from
        # 6 April, as the engine taxes them.
        rates = self.simulation.tax_benefit_system.parameters(self.year)
        schedules = {}
        for name, path in dict(UK_RATE_CLASS_ALLOCATION["schedules"]).items():
            node = rates
            for part in str(path).split("."):
                node = getattr(node, part)
            schedules[name] = (list(node.thresholds), list(node.rates))
        relief = relief_by_rate_class(
            baseline_income=np.asarray(baseline_income, dtype=float),
            counterfactual_income=np.asarray(counterfactual_income, dtype=float),
            scottish=np.asarray(scottish, dtype=bool),
            schedules=schedules,
            gross_gift=np.asarray(gross_gift, dtype=float),
        )
        # The allocation re-implements the engine's earned_income_tax, the
        # schedule applied to earned taxable income with a donor's bands
        # extended by their gift. Its classes must add up
        # to that variable's rise, or the schedule has moved away from the
        # brackets read here.
        engine_variable = UK_RATE_CLASS_ENGINE_VARIABLE
        baseline_earned, _ = compute_uk_measure_input(
            self.frame, self.simulation, "person", engine_variable, self.year
        )
        counterfactual_earned, _ = compute_uk_measure_input(
            self.frame, counterfactual, "person", engine_variable, self.year
        )
        earned_tax_change = np.asarray(counterfactual_earned, dtype=float) - np.asarray(
            baseline_earned, dtype=float
        )
        earned_gap = np.abs(earned_tax_change - sum(relief.values()))
        # GBP 1 plus a few float32 steps at the person's own amounts: the
        # engine rounds a very large income to more than GBP 1.
        tolerance = rate_class_engine_tolerance(
            baseline_income,
            counterfactual_income,
            baseline_earned,
            counterfactual_earned,
        )
        beyond = earned_gap > tolerance
        if beyond.any():
            raise ValueError(
                f"The {UK_RATE_CLASS_ALLOCATION['kind']} allocation no longer adds "
                f"up to the engine's {engine_variable}: {int(beyond.sum())} "
                f"person(s) differ by more than GBP "
                f"{UK_RATE_CLASS_ENGINE_TOLERANCE_GBP:g} and "
                f"{UK_RATE_CLASS_ENGINE_FLOAT32_STEPS} float32 steps, by up to "
                f"GBP {float(earned_gap[beyond].max()):.2f}. "
                "Review the income tax schedule it reads."
            )
        baseline_tax, _ = compute_uk_measure_input(
            self.frame, self.simulation, "person", "income_tax", self.year
        )
        counterfactual_tax, _ = compute_uk_measure_input(
            self.frame, counterfactual, "person", "income_tax", self.year
        )
        income_tax_change = np.asarray(counterfactual_tax, dtype=float) - np.asarray(
            baseline_tax, dtype=float
        )
        classes_total = float(sum(np.sum(values) for values in relief.values()))
        self._rate_class_receipts[f"{zeroed}->{folded}"] = {
            "allocation": str(UK_RATE_CLASS_ALLOCATION["kind"]),
            "relief_by_class_unweighted_total": {
                name: float(np.sum(values)) for name, values in relief.items()
            },
            "engine_variable": engine_variable,
            "engine_variable_change_unweighted_total": float(np.sum(earned_tax_change)),
            "largest_gap_to_engine_variable": float(earned_gap.max())
            if earned_gap.size
            else 0.0,
            "income_tax_change_unweighted_total": float(np.sum(income_tax_change)),
            "gap_to_income_tax_change_unweighted": float(
                np.sum(income_tax_change) - classes_total
            ),
            "persons_with_gap": int(
                np.count_nonzero(
                    ~np.isclose(
                        income_tax_change,
                        sum(relief.values()),
                        rtol=0.0,
                        atol=0.01,
                    )
                )
            ),
        }
        cache[key] = relief
        return relief

    def _annual_income_measure(
        self, entity: str, variable: str
    ) -> tuple[np.ndarray, str]:
        """An annual measure: its current measure on the annual simulation."""

        current = UK_ANNUAL_INCOME_MEASURES[variable]
        if not self._carries_annual_income_descriptors():
            if self._annual_income_fallback is None:
                raise KeyError(
                    f"{variable} reads the annual income descriptors "
                    f"(frs_annual_income_spells), which this frame does not carry."
                )
            self._annual_income_measures_used.add(variable)
            values, route = compute_uk_measure_input(
                self.frame, self.simulation, entity, current, self.year
            )
            return values, f"current_values_without_annual_income_descriptors:{route}"
        simulation = self._annual_income_simulation()
        self._annual_income_measures_used.add(variable)
        # The annual simulation's inputs are each person's year: the frame's
        # stored columns hold the current one, so a named term reads the
        # engine's leaves there.
        values, route = compute_uk_measure_input(
            self.frame, simulation, entity, current, self.year, frame_columns=False
        )
        return values, f"annual_income_simulation:{route}"

    def _employment_main_income_source(self, entity: str) -> tuple[np.ndarray, str]:
        """One where employment is the largest of the year's income sources.

        Every source is the year's, as in the annual ANI the cells band on: the
        annual measures through their own route, and the rest on the annual
        simulation, which carries the contributory benefits at their share of
        the year and every other source as the engine computes it. At their
        current amounts, a benefit paid for part of the year could outrank the
        year's pay.
        """

        if entity != "person":
            raise KeyError(f"{CENTAX_EMPLOYEE_MAIN_SOURCE} is person-only: {entity}")
        simulation = (
            self._annual_income_simulation()
            if self._carries_annual_income_descriptors()
            else self.simulation
        )
        sources = {
            name: (
                self.compute("person", name)[0]
                if name in UK_ANNUAL_INCOME_MEASURES
                else compute_uk_measure_input(
                    self.frame, simulation, "person", name, self.year
                )[0]
            )
            for name in CENTAX_EMPLOYEE_SOURCE_INPUTS
        }
        return (
            employment_main_income_source(sources),
            "annual_income_sources:" + ",".join(CENTAX_EMPLOYEE_SOURCE_INPUTS),
        )

    def _household_energy(self, entity: str, variable: str) -> tuple[np.ndarray, str]:
        """A household's domestic energy measure from its stored spend."""

        if entity != "household":
            raise KeyError(f"{variable} is household-only: {entity}")
        cached = self._household_energy_cache
        if cached is None:
            year = self._dataset_year()
            electricity = _values(
                self.simulation.calculate("electricity_consumption", year)
            ).astype(float)
            gas = _values(self.simulation.calculate("gas_consumption", year)).astype(
                float
            )
            raw_region = self.simulation.calculate("region", year)
            region = (
                np.asarray(raw_region.decode_to_str())
                if hasattr(raw_region, "decode_to_str")
                else _values(raw_region)
            )
            cached = self._household_energy_cache = {
                **household_energy_kwh(
                    electricity, gas, region=region, prices=household_energy_prices()
                ),
                _GAS_CONNECTED: (gas > 0).astype(float),
            }
        values = np.asarray(cached[UK_HOUSEHOLD_ENERGY_MEASURES[variable]], dtype=float)
        return values, "stored_spend_at_dataset_period:household_energy"

    def _dataset_year(self) -> int:
        metadata = getattr(self.frame, "metadata", None) or {}
        period = metadata.get(UK_TIME_PERIOD_METADATA_KEY)
        if isinstance(period, str) and period.strip():
            return int(period)
        return self.year

    def _new_simulation(self) -> Any:
        """A new engine simulation of the resolver's source.

        In scratch mode the source holds the frame's year through the
        resolver's year (:func:`_project_scratch_engine_input`), and
        policyengine-uk's Universal Credit rebalancing loop stops at the
        resolver's year while the simulation is built: the measures read no
        later year, and :meth:`_refuse_dated_measure_after_window` refuses one
        that would. A direct H5 keeps the engine's whole projection, and is
        built where no cut of that loop is in force
        (:func:`~microcosm.frame.adapters.policyengine_uk.uk_whole_rebalancing_years`).

        Once the resolver is an engine block, ``self._factory`` is the block's
        wrapped factory (``EngineBlock.wrap``), so each sibling built here,
        the annual-income and counterfactual simulations, reads the pool's
        shares and is built inside the same cut (microcosm#931).
        """

        if self._simulation_end_year is None:
            with uk_whole_rebalancing_years():
                return self._factory(dataset=str(self._source_path))
        with uk_rebalancing_years_through(self._simulation_end_year):
            return self._factory(dataset=str(self._source_path))

    def _annual_income_simulation(self) -> Any:
        """The simulation of each person's year, built once from the same source.

        The engine projects a dataset's inputs to its later years as it loads
        it, so the year's inputs are set at the measurement year: pay, profit,
        private pensions and the contributory benefits to the engine's current
        amount times its annual share, plus the other spells carried from the
        dataset's year by the factor the engine carries the current amount by.
        The State Pension is set to the share of it paid in the fiscal year,
        a company car is available for the share of the year the pay covers,
        and the earnings-tested carer benefits to their baseline values.
        Pension contributions and salary sacrifice keep their current values:
        for a part-year entrant they can be large against the year's pay,
        which lowers the year's income tax a little.
        """

        if self._annual_income_simulation_cache is not None:
            return self._annual_income_simulation_cache
        self._refuse_pool_share_substitution(
            (
                *(name for name, _share, _other in _ANNUAL_INCOME_INPUTS),
                "state_pension",
                _COMPANY_CAR_AVAILABILITY,
                *_ANNUAL_INCOME_HELD_VARIABLES,
            ),
            "the annual-income simulation",
        )
        person = self.frame.table("person")
        simulation = self._new_simulation()
        annual_inputs: dict[str, np.ndarray] = {}
        for name, share_column, other_column in _ANNUAL_INCOME_INPUTS:
            current = _values(self.simulation.calculate(name, self.year)).astype(float)
            share = person[share_column].to_numpy(dtype=float)
            other = (
                person[other_column].to_numpy(dtype=float)
                if other_column is not None
                else np.zeros(len(person))
            )
            if current.shape != share.shape:
                raise ValueError(
                    f"{name} must align with the frame's person table to read "
                    "its annual income descriptors."
                )
            factor = self._engine_projection_factor(name) if other.any() else 1.0
            annual = current * share + other * factor
            if not np.isfinite(annual).all():
                raise ValueError(f"The annual {name} must be finite.")
            simulation.set_input(name, self.year, annual)
            annual_inputs[name] = annual
        months = _values(
            self.simulation.calculate("months_since_state_pension_age", self.year)
        )
        pension = _values(self.simulation.calculate("state_pension", self.year))
        annual_pension = pension.astype(float) * state_pension_annual_share(months)
        simulation.set_input("state_pension", self.year, annual_pension)
        annual_inputs["state_pension"] = annual_pension
        availability = _values(
            self.simulation.calculate(_COMPANY_CAR_AVAILABILITY, self.year)
        ).astype(float) * np.clip(
            person[EMPLOYMENT_INCOME_ANNUAL_SHARE].to_numpy(dtype=float), 0.0, 1.0
        )
        simulation.set_input(_COMPANY_CAR_AVAILABILITY, self.year, availability)
        annual_inputs[_COMPANY_CAR_AVAILABILITY] = availability
        for name in _ANNUAL_INCOME_HELD_VARIABLES:
            held = _values(self.simulation.calculate(name, self.year)).astype(float)
            simulation.set_input(name, self.year, held)
            annual_inputs[name] = held
        for name, expected in annual_inputs.items():
            read = _values(simulation.calculate(name, self.year)).astype(float)
            tolerance = 1e-6 * np.maximum(np.abs(expected), 1.0) + 0.01
            if (
                read.shape != expected.shape
                or (np.abs(read - expected) > tolerance).any()
            ):
                raise ValueError(
                    f"The annual simulation does not read back the {name} set "
                    f"for {self.year}."
                )
        self._annual_income_simulation_cache = simulation
        return simulation

    def _engine_projection_factor(self, name: str) -> float:
        """The factor the engine carries ``name`` by from the dataset's year.

        The product, over each year after the dataset's up to this one, of
        one plus the engine's own growth rate in the series its dataset
        projection carries ``name`` by (``_ANNUAL_INCOME_OTHER_SPELLS_GROWTH``),
        read from the simulation's parameters as the projection reads them.
        A parameter, not a statistic of the rows, so every engine block and
        one engine over the pool carry the other spells alike (microcosm#931).
        The engine's own arrays must agree with it, within 1e-5, on every row
        that carries ``name``; otherwise no single factor carries the other
        spells as the engine carries pay, and it refuses.
        """

        series = _ANNUAL_INCOME_OTHER_SPELLS_GROWTH.get(name)
        if series is None:
            raise ValueError(
                f"No engine growth series is declared for {name}, so its other "
                "spells cannot be carried to the measurement year."
            )
        dataset_year = self._dataset_year()
        if self.year < dataset_year:
            raise ValueError(
                f"The engine projects the dataset from {dataset_year} forward, so "
                f"the other spells of {name} cannot be carried back to {self.year}."
            )
        growth = self.simulation.tax_benefit_system.parameters.get_child(series)
        factor = 1.0
        for year in range(dataset_year + 1, self.year + 1):
            factor *= 1.0 + float(growth(str(year)))
        then = _values(self.simulation.calculate(name, dataset_year)).astype(float)
        now = _values(self.simulation.calculate(name, self.year)).astype(float)
        carried = np.abs(then) > 0
        if not carried.any():
            raise ValueError(
                f"No row carries {name} in {dataset_year}, so the engine's factor "
                f"to {self.year} for the other spells cannot be checked."
            )
        factors = now[carried] / then[carried]
        if (np.abs(factors - factor) > 1e-5 * max(abs(factor), 1.0)).any():
            raise ValueError(
                f"The engine does not carry {name} from {dataset_year} to "
                f"{self.year} by one factor, its growth series {series}, so the "
                "other spells cannot follow it."
            )
        self._annual_income_factors[name] = factor
        return factor

    def _counterfactual_simulation(self, zeroed: str, folded: str | None) -> Any:
        self._refuse_pool_share_substitution((zeroed, folded), "a counterfactual")
        key = (zeroed, folded)
        if key in self._counterfactuals:
            return self._counterfactuals[key]
        simulation = self._new_simulation()
        amount = np.asarray(self.simulation.calculate(zeroed, self.year), dtype=float)
        if not np.isfinite(amount).all():
            raise ValueError(f"{zeroed} must be finite to substitute it.")
        if folded is not None:
            base = np.asarray(self.simulation.calculate(folded, self.year), dtype=float)
            if base.shape != amount.shape:
                raise ValueError(
                    f"{zeroed} and {folded} must share an entity to fold one into the other."
                )
            simulation.set_input(folded, self.year, base + amount)
        simulation.set_input(zeroed, self.year, np.zeros_like(amount))
        self._counterfactuals[key] = simulation
        return simulation

    def _bus_engine_parity(self) -> dict[str, Any]:
        """The engine's bus pricing against the lcfs stage's, computed once.

        Report only (microcosm#1207): the engine prices bus fares from the
        trips the dataset carries at its own boardings per trip and yield per
        boarding, so the receipt records how far those stand from the ones the
        stage priced at. An engine without them records why it has none.
        """

        cached = getattr(self, "_bus_parity", None)
        if cached is not None:
            return cached
        from microcosm.build.country_spec import load_country_spec
        from microcosm.build.uk_runtime.bus_fare_pricing import (
            bus_engine_parity,
            bus_fare_prices,
        )
        from microcosm.build.uk_runtime.lcfs_consumption import (
            UK_LCFS_VENDORED_RESOURCES,
            bus_pricing_operation,
        )

        declared = bus_pricing_operation(
            load_country_spec("uk").sources.stage_map()["lcfs_consumption"]
        )
        try:
            if declared is None:
                raise AttributeError("the lcfs stage declares no bus pricing")
            engine = engine_bus_pricing_parameters(
                getattr(self.simulation, "tax_benefit_system", None), self.year
            )
        except AttributeError as error:
            parity: dict[str, Any] = {
                "report_only": True,
                "available": False,
                "reason": str(error),
            }
        else:
            from microcosm.build.uk_runtime.ledger_targets import (
                uk_bus_fare_alignment_factors,
            )

            parity = bus_engine_parity(
                bus_fare_prices(declared, allowed_resources=UK_LCFS_VENDORED_RESOURCES),
                engine,
                alignment_factors=(
                    uk_bus_fare_alignment_factors(
                        int(engine["benchmark_year"]), int(self.year)
                    )
                    if "benchmark_year" in engine
                    else None
                ),
            )
        self._bus_parity = parity
        return parity

    def receipt(self) -> dict[str, Any]:
        receipt = dict(self._receipt)
        receipt["bus_engine_parity"] = self._bus_engine_parity()
        if getattr(self, "_engine_weight_scale", None) is not None:
            receipt["engine_weight_scale"] = float(self._engine_weight_scale)
        if getattr(self, "_engine_scratch_dropped_columns", ()):
            receipt["engine_scratch_dropped_columns"] = list(
                self._engine_scratch_dropped_columns
            )
        counterfactual_measures = getattr(self, "_counterfactual_measures", None)
        if counterfactual_measures:
            receipt["counterfactual_measures"] = {
                name: dict(entry)
                for name, entry in sorted(counterfactual_measures.items())
            }
        rate_class_receipts = getattr(self, "_rate_class_receipts", None)
        if rate_class_receipts:
            receipt["rate_class_reliefs"] = {
                name: dict(entry) for name, entry in sorted(rate_class_receipts.items())
            }
        if self._uc_tcl_measures_used:
            receipt["uc_tcl_comparison_contract"] = {
                **uc_tcl_comparison_contract(self.year),
                "computed_measures": sorted(self._uc_tcl_measures_used),
            }
        if getattr(self, "_uc_paid_measures_used", None):
            receipt["uc_paid_comparison_contract"] = {
                **uc_paid_comparison_contract(self.year),
                "computed_measures": sorted(self._uc_paid_measures_used),
            }
        if getattr(self, "_annual_income_measures_used", None):
            receipt["annual_income_measures"] = self._annual_income_receipt()
        block = getattr(self, "_engine_pool_block", None)
        if block is not None:
            # Only an engine block of the dense measure step carries these
            # (engine_pool_shares, and engine_population_reach once judged),
            # so a single-block receipt keeps its bytes (microcosm#931).
            receipt.update(block.receipt_entries())
        return receipt

    def _annual_income_receipt(self) -> dict[str, Any]:
        measures = {
            name: UK_ANNUAL_INCOME_MEASURES[name]
            for name in sorted(self._annual_income_measures_used)
        }
        if not self._carries_annual_income_descriptors():
            return {
                "computed_measures": measures,
                "route": "current_values_without_annual_income_descriptors",
                "reason": self._annual_income_fallback,
            }
        return {
            "computed_measures": measures,
            "route": "annual_income_simulation",
            "descriptors": list(FRS_ANNUAL_INCOME_OUTPUT_COLUMNS),
            "dataset_year": self._dataset_year(),
            "measurement_year": self.year,
            "inputs": {
                name: {"annual_share": share, "other_spells": other}
                for name, share, other in _ANNUAL_INCOME_INPUTS
            },
            "other_spells_engine_factors": dict(
                sorted(self._annual_income_factors.items())
            ),
            "state_pension": (
                "state_pension at the measurement year times the share of the "
                "fiscal year paid: (months_since_state_pension_age + 6) / 12 "
                "within six months of the year's middle, else 1"
            ),
            "company_car_availability": (
                "company_car_availability at the measurement year times "
                f"{EMPLOYMENT_INCOME_ANNUAL_SHARE}, at most 1"
            ),
            "held_at_baseline": list(_ANNUAL_INCOME_HELD_VARIABLES),
        }


#: Every field a reviewed measure exclusion must carry (the
#: ``weighted_integrity`` reviewed-exclusion record shape, microcosm#757 /
#: the #743-audit adjudication): an exclusion narrows the calibrated target
#: surface, so it names who approved the narrowing, under which adjudication,
#: and for how long — nothing lapses silently and nothing lives forever.
_UK_MEASURE_EXCLUSION_FIELDS = (
    "name",
    "reason",
    "tracking",
    "approved_by",
    "adjudication",
    "approved_on",
    "expires_on",
)


def load_uk_calibration_measure_exclusions(
    path: Path | None = None,
) -> tuple[dict[str, str], ...]:
    """Load and validate the reviewed UK calibration-measure exclusions."""

    if path is None:
        text = (
            importlib_resources.files("microcosm.build.uk")
            .joinpath("calibration_measure_exclusions.json")
            .read_text(encoding="utf-8")
        )
    else:
        text = Path(path).read_text(encoding="utf-8")
    payload = json.loads(text)
    # Schema 4 carries the signed zero-support floor (microcosm#1095 U3) in
    # scopes of one unit each, which
    # ``support_floor.load_uk_support_floor_declaration`` reads; schema 3's
    # single-scope floor is retired with it.
    schema_version = payload.get("schema_version")
    allowed_top = {"schema_version", "exclusions"}
    if schema_version == 4:
        allowed_top.add("support_floor")
    unknown = sorted(set(payload) - allowed_top)
    if unknown:
        raise ValueError(f"unknown top-level exclusion key(s): {unknown}")
    if schema_version not in (2, 4):
        raise ValueError(
            "UK calibration measure exclusions schema_version must be 2 or 4."
        )
    exclusions = payload.get("exclusions")
    if not isinstance(exclusions, list):
        raise ValueError("UK calibration measure exclusions must contain a list.")
    seen: set[str] = set()
    loaded: list[dict[str, str]] = []
    for entry in exclusions:
        if not isinstance(entry, dict):
            raise ValueError(
                "UK calibration measure exclusion entries must be objects."
            )
        unknown_fields = sorted(set(entry) - set(_UK_MEASURE_EXCLUSION_FIELDS))
        if unknown_fields:
            raise ValueError(
                "unknown UK calibration measure exclusion field(s) "
                f"{unknown_fields} on {entry.get('name')!r}."
            )
        record = {
            field: str(entry.get(field, "")) for field in _UK_MEASURE_EXCLUSION_FIELDS
        }
        name = record["name"]
        if name in seen:
            raise ValueError(f"duplicate UK calibration measure exclusion {name!r}.")
        for field in _UK_MEASURE_EXCLUSION_FIELDS:
            if not record[field].strip():
                raise ValueError(
                    f"UK calibration measure exclusion {name!r} has empty {field}; "
                    "a narrowed target surface names why, where it is being "
                    "resolved, who approved it, and for how long."
                )
        for field in ("approved_on", "expires_on"):
            if canonical_date(record[field]) is None:
                raise ValueError(
                    f"UK calibration measure exclusion {name!r} {field} must be "
                    f"canonical ISO (YYYY-MM-DD), got {record[field]!r}."
                )
        if canonical_date(record["expires_on"]) <= canonical_date(
            record["approved_on"]
        ):
            raise ValueError(
                f"UK calibration measure exclusion {name!r} expires_on must be "
                "after approved_on."
            )
        seen.add(name)
        loaded.append(record)
    return tuple(loaded)


def apply_uk_calibration_measure_exclusions(
    registry: TargetRegistry,
    exclusions: tuple[dict[str, str], ...],
    *,
    now: date | None = None,
) -> tuple[TargetRegistry, dict[str, dict[str, str]]]:
    """Remove reviewed excluded references from a UK target registry.

    The receipt carries every field the register declares, tracking included:
    an exclusion narrows the calibrated target surface, so the run evidence
    must say where each narrowing is being resolved, not only why. The window
    is enforced at apply time — outside ``approved_on``..``expires_on`` the
    run fails with a correct-or-renew message rather than the narrowing
    lapsing silently or living forever.
    """

    evaluated_on = exclusion_evaluation_date(now)
    for entry in exclusions:
        window = ReviewWindow(
            date.fromisoformat(entry["approved_on"]),
            date.fromisoformat(entry["expires_on"]),
        )
        if not window.in_force(evaluated_on):
            raise ValueError(
                f"UK calibration measure exclusion {entry['name']!r} is outside "
                f"its reviewed window ({entry['approved_on']}..{entry['expires_on']}, "
                f"evaluated {evaluated_on.isoformat()}): correct the underlying "
                f"gap ({entry['tracking']}) or renew the adjudication with a new "
                "approval and expiry."
            )
        if window.days_left(evaluated_on) <= 7:
            warnings.warn(
                f"UK calibration measure exclusion {entry['name']!r} expires "
                f"{entry['expires_on']} — within one week of the evaluation "
                f"date {evaluated_on.isoformat()}; correct the underlying gap "
                f"({entry['tracking']}) or renew the adjudication before the "
                "run fails on expiry.",
                UserWarning,
                stacklevel=2,
            )
    declared = {entry["name"]: entry for entry in exclusions}
    matched = {spec.name for spec in registry.specs if spec.name in declared}
    stale = stale_entries(declared, matched)
    if stale:
        raise ValueError(
            "UK calibration measure exclusion matched zero registry specs: "
            + ", ".join(stale)
        )
    kept = [spec for spec in registry.specs if spec.name not in declared]
    receipt = {
        name: {
            field: declared[name][field]
            for field in _UK_MEASURE_EXCLUSION_FIELDS
            if field != "name"
        }
        for name in sorted(matched)
    }
    for record in receipt.values():
        record["evaluated_on"] = evaluated_on.isoformat()
    return TargetRegistry(kept, country=registry.country), receipt


def _values(raw: Any) -> np.ndarray:
    return np.asarray(raw.values if hasattr(raw, "values") else raw)


def _policyengine_uk_version(module: Any) -> str:
    """The engine version: the module's own ``__version__`` when it declares
    one (test doubles do), else the installed distribution metadata (the real
    module exposes none), else ``unknown``."""

    declared = getattr(module, "__version__", None)
    if declared:
        return str(declared)
    try:
        from importlib.metadata import version

        return str(version("policyengine-uk"))
    except Exception:  # pragma: no cover - metadata absent in odd envs
        return "unknown"


def _policyengine_uk_module() -> Any:
    import policyengine_uk

    return policyengine_uk


@functools.lru_cache(maxsize=1)
def _current_law_parameters() -> Any:
    """policyengine-uk's current-law parameter tree, built once per process.

    The scratch projection only reads it. A ``CountryTaxBenefitSystem`` built
    for each resolver cost time, and memory the process never got back, so
    one tree serves every resolver.
    """

    return _policyengine_uk_module().CountryTaxBenefitSystem().parameters


def _project_scratch_engine_input(path: Path, end_year: int) -> None:
    """Rewrite the one-year scratch H5 at ``path`` through ``end_year``.

    policyengine-uk projects a one-year file to its ``PROJECTION_END_YEAR``
    (2032) when it loads it. The measure step reads only the frame's year and
    the resolver's, so the scratch file becomes a multi-year H5 of those years
    alone, projected by policyengine-uk's own uprating on current-law
    parameters (:func:`~microcosm.frame.adapters.policyengine_uk.uk_dataset_through`).
    policyengine-uk loads a multi-year file as given.
    """

    from policyengine_uk.data import UKSingleYearDataset

    one_year = UKSingleYearDataset(file_path=str(path))
    projected = uk_dataset_through(one_year, end_year, _current_law_parameters())
    with warnings.catch_warnings():
        # PyTables warns once per table that a year ("2025") is no Python
        # identifier; policyengine-uk's multi-year layout names tables so.
        warnings.filterwarnings(
            "ignore", message="object name is not a valid Python identifier"
        )
        projected.save(str(path))


def _uk_contract_targets() -> dict[str, Any]:
    payload = (
        importlib_resources.files("microcosm.build.uk")
        .joinpath("uk_population_targets.json")
        .read_text(encoding="utf-8")
    )
    contract = json.loads(payload)
    from microcosm.build.uk_runtime.ledger_targets import (
        _warn_on_undeclared_geography,
    )

    _warn_on_undeclared_geography(contract["targets"])
    national_geography_levels = {"country", "region"}
    return {
        target["target_id"]: target
        for target in contract["targets"]
        if set(target.get("geography_levels") or ()) <= national_geography_levels
    }


def _declared_rate_class(
    allocation: object, output: str, direction: str, entity: str
) -> str:
    """The rate class a binding's allocation names, refused unless declared."""

    if not isinstance(allocation, Mapping):
        raise ValueError("a counterfactual allocation must be a mapping")
    rate_class = allocation.get("rate_class")
    expected = {**UK_RATE_CLASS_ALLOCATION, "rate_class": rate_class}
    if (
        rate_class not in UK_RATE_CLASSES
        or dict(allocation) != expected
        or output != UK_RATE_CLASS_ALLOCATION["taxable_income"]
        or direction != "counterfactual_minus_baseline"
        or entity != "person"
    ):
        raise ValueError(
            "a rate-class allocation must declare "
            f"{dict(UK_RATE_CLASS_ALLOCATION)} with a rate_class in "
            f"{UK_RATE_CLASSES}, on person {UK_RATE_CLASS_ALLOCATION['taxable_income']} "
            f"counterfactual_minus_baseline; got {allocation!r} on {entity}.{output} "
            f"{direction}"
        )
    return str(rate_class)
