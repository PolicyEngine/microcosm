"""Company cars per employee, for policyengine-uk's benefits in kind.

policyengine-uk 2.165.0 (PolicyEngine/policyengine-uk#2750) taxes the company car
and car fuel benefits (ITEPA 2003 ss. 120 to 152) from nine person inputs that
default to no car. This stage writes six of them, so Budget 2026's company car
tax rise can be scored (PolicyEngine/uk-autumn-budget-dashboard-2026#316):
``company_car_list_price``, ``company_car_co2_emissions``,
``company_car_fuel_type``, ``company_car_electric_range``,
``company_car_capital_contributions`` and ``company_car_private_fuel_provided``.
The other three keep the engine's defaults (a car available all year, no
payments for private use, the s. 139 rates of 2020-21 and 2021-22), since no
survey records them.

The stage runs right after the SPI income stage (``hmrc_spi_income_spine``), so
every later stage reads the tape rows' pay without the car benefits in it, as
the engine's ``employment_income`` excludes them: ``salary_sacrifice`` and its
bounds, the take-up draws' earnings rules and the CGT and ISA stages' income
proxy (María's ruling of 31 October 2026).

Who has a car, its list price band, fuel and private fuel, and the employee's
capital contributions come from the FRS job record, through the root stage's
carriers (``frs_spine.frs_company_car_carriers``). SPI-channel rows carry their
FRS twin's carriers, as they carry every root column. The steps, every draw keyed
on identity, so reordering rows moves none:

1. **Holders.** An FRS-channel person with a company car keeps it, and so does
   every row of the SPI channel, which carries its twin's carriers: the tape rows
   (``person_is_spi_income_recipient``), the undrawn copies and the dependants
   aged 16 to 19. A tape row's EPB (expenses payments and benefits in kind) is
   drawn on uniforms the car never conditions, so every tape row keeps its
   twin's car, whatever EPB it drew, and step 5 moves any part of the car's
   benefits above its EPB from its PAY into its EPB (María's rulings of 3
   November 2026).
2. **Fuel.** The FRS fuel codes map to the engine's fuel types (a hybrid is an
   alternative fuel, a diesel is taken to meet RDE2, as the declaration says).
   The cars whose fuel the respondent did not know draw at Table 2C's shares
   together: where the respondent reports private fuel, among the fuels other
   than electricity, and the others draw electricity at the share that keeps
   Table 2C's at the stage's weights.
3. **List price.** Within the respondent's band, a draw from WAS round-8 company
   cars' list prices, aged to calendar 2024 from the round's centre by the
   engine's CPI index (``uk/donor_aging.json``, plan ``company_cars``); the open
   top band and an unknown band draw from the WAS cars of the same fuel class.
   A band with fewer WAS donor households than the disclosure floor is drawn
   uniformly instead, from no lower than the declared minimum list price.
4. **CO2.** An electric car emits none. The others are split between the 1 to
   50 g/km band (hybrids first) and the bands above it so the weighted share in
   1 to 50 g/km matches Table 2A's among cars that emit CO2, and the bands above
   it are drawn at Table 2A's shares, uniformly within each. A car at 1 to 50
   g/km takes the declared electric range.
5. **SPI pay.** A tape row's pay is the tape's PAY + EPB + TAXTERM. The engine's
   benefits on the kept cars come out of ``employment_income``, capped at EPB +
   PAY within the pay the row's employee pension contribution leaves, which
   ``salary_sacrifice`` requires. EPB holds them first, and the part above EPB
   moves from the row's PAY into its EPB, so its PAY + EPB + TAXTERM stays the
   tape's and its split agrees with what the engine taxes (María's rulings of 3
   November 2026; a cap of EPB alone dropped or shrank cars on the rows that drew
   a little EPB, Vahid's review of microcosm#1491). Where the car and fuel
   benefits do not fit together, private fuel goes first; a car whose benefit
   still exceeds the cap has its list price scaled down to fit (its
   contributions dropped), or is dropped below the declared minimum price
   (María's rulings of 30 and 31 October 2026), as a car on a row with neither
   EPB nor PAY is. A scaled price is the room
   over the car's appropriate percentage, so the CO2 draw, the declared electric
   range and the RDE2 diesel set it, and with it the base a later rate rise acts
   on. A carved row's UC gainful self-employment takes the root's rule again on
   its carved pay. The stage then prices the cars again on its output: pay plus
   the engine's benefits must equal the pay the row brought in.

Receipts carry rounded counts, support bands and weighted aggregates only, each
aggregate withheld when a cell it rests on has fewer source households than the
disclosure floor. They are at the stage's weights, before calibration. A count
of cars or holders is a count of distinct source households among geographic
clone 0's rows (``receipt_counts.record_clone_zero_rows``), a household's
copies once, since each clone draws its own cars; a count of rows that break
an invariant counts distinct source households over every clone, so a break in
any clone fails the check.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime.donor_aging import (
    EngineIndices,
    age_uk_donor,
    declared_plan_name,
)
from microcosm.build.uk_runtime.frs_spine import (
    FRS_COMPANY_CAR_CARRIER_COLUMNS,
    FRS_COMPANY_CAR_FUEL_DIESEL,
    FRS_COMPANY_CAR_FUEL_ELECTRIC,
    FRS_COMPANY_CAR_FUEL_HYBRID,
    FRS_COMPANY_CAR_FUEL_OTHER,
    FRS_COMPANY_CAR_FUEL_PETROL,
    FRS_COMPANY_CAR_PRICE_BAND_BOUNDS,
    FRS_COMPANY_CAR_PRICE_BAND_OPEN,
    FRS_COMPANY_CAR_PRICE_BAND_UNKNOWN,
    read_pinned_tab,
    uc_gainful_self_employment,
)
from microcosm.build.uk_runtime.hmrc_company_car_statistics import (
    HMRC_LOW_EMISSION_BAND,
    HMRCCompanyCarStatistics,
    check_company_car_statistics_declaration,
    co2_band_bounds,
    load_hmrc_company_car_statistics,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_mass_conservation_receipt,
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_DISCLOSURE_FLOOR,
    distinct_count,
    extreme_count,
    record_clone_zero_rows,
    record_source_households,
    rounded_count,
    small_cell_share,
    support_band,
)
from microcosm.build.uk_runtime.spi_income import (
    SELF_EMPLOYED_STATUSES,
    SPI_INCOME_RECIPIENT_COLUMN,
)
from microcosm.build.uk_runtime.spi_support import (
    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
    SPI_HMRC_PAY_COLUMN,
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    support_channel_column,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.rules import assert_rules_engine_country

UK_COMPANY_CARS_STAGE_NAME = "company_cars"
#: The household-mass receipt this stage records (the manifest's
#: ``record_mass_conservation_receipt`` operation repeats it).
UK_COMPANY_CARS_MASS_CONSERVATION_REASON = (
    "Company cars per employee from the FRS job record, WAS round-8 list prices "
    "and HMRC's company car tables on the source spine: household weights pass "
    "through unchanged and total household mass is conserved."
)
UK_WAS_PERSON_TAB_ROLE = "was_person_tab"

CLEAN_WAS_COMPANY_CAR_DONOR_KIND = "clean_was_company_car_donor"
ASSIGN_COMPANY_CAR_FUEL_TYPES_KIND = "assign_company_car_fuel_types"
DRAW_COMPANY_CAR_LIST_PRICES_KIND = "draw_company_car_list_prices"
DRAW_COMPANY_CAR_CO2_EMISSIONS_KIND = "draw_company_car_co2_emissions"
CARVE_SPI_COMPANY_CAR_BENEFITS_KIND = "carve_spi_company_car_benefits"
VERIFY_VENDORED_FACT_RESOURCE_KIND = "verify_vendored_fact_resource"
CLASSIFY_COMPANY_CAR_FACTS_KIND = "classify_company_car_facts_with_reviewed_fence"

#: The reviewed fence over every vendored company car fact (the manifest's
#: ``classify_company_car_facts_with_reviewed_fence`` operation repeats it). The
#: fact count is the vendored resource's, set when the feed carries it.
UK_COMPANY_CAR_FACT_FENCE: dict[str, Any] = {
    "calibration_permitted": False,
    "fact_fence_id": "company_car_facts_imputation_seeds_measured_only",
    "fenced_fact_composition": (
        "HMRC Benefits in kind statistics (July 2026): Table 1 car and car fuel "
        "benefit recipients, taxable value, income tax and NICs; Table 2A "
        "recipients by CO2 band; Table 2C recipients by fuel; Tables 3A and 3B "
        "recipients and taxable value by income range; Table 4 recipients by region"
    ),
    "classification_rationale": (
        "The stage draws fuel and CO2 to Tables 2A and 2C from this resource, which "
        "the weight solve never reads. The national calibration binds Table 1's car "
        "recipients and taxable value and Table 2C's recipients by fuel from the "
        "Chronicle feed instead (calibrated_facts). Comparing the calibrated file with "
        "Tables 2A, 3A and 4 is a manual step for now; none blocks a build."
    ),
    "calibrated_facts": (
        "HMRC Benefits in kind statistics (July 2026), 2024-25: Table 1's car recipients "
        "and car taxable value (hmrc.benefits_in_kind.company_car_recipients, "
        "hmrc.benefits_in_kind.company_car_taxable_value) and Table 2C's recipients "
        "by fuel (hmrc.benefits_in_kind.company_car_fuel.*) in "
        "uk_population_targets.json, María's ruling of 3 November 2026 "
        "(microcosm#1418)."
    ),
    "adjudication": (
        "https://github.com/PolicyEngine/uk-autumn-budget-dashboard-2026/issues/316"
    ),
}

#: The root stage's carriers (frs_spine.frs_company_car_carriers).
CARRIER_COLUMNS = FRS_COMPANY_CAR_CARRIER_COLUMNS
(
    PRICE_BAND_CARRIER,
    FUEL_CODE_CARRIER,
    PRIVATE_FUEL_CARRIER,
    CONTRIBUTION_CARRIER,
) = FRS_COMPANY_CAR_CARRIER_COLUMNS

LIST_PRICE = "company_car_list_price"
CO2_EMISSIONS = "company_car_co2_emissions"
FUEL_TYPE = "company_car_fuel_type"
ELECTRIC_RANGE = "company_car_electric_range"
CAPITAL_CONTRIBUTIONS = "company_car_capital_contributions"
PRIVATE_FUEL = "company_car_private_fuel_provided"
EMPLOYMENT_INCOME = "employment_income"
EMPLOYEE_PENSION_CONTRIBUTIONS = "employee_pension_contributions"
UC_GAINFUL_SELF_EMPLOYMENT = "uc_is_in_gainful_self_employment"
#: What the root's UC gainful self-employment rule reads beside pay
#: (frs_spine.uc_gainful_self_employment), with the flag it sets.
UC_GAINFUL_SELF_EMPLOYMENT_INPUTS = (
    "employment_status",
    "self_employment_income",
    UC_GAINFUL_SELF_EMPLOYMENT,
)
#: The six engine inputs the stage writes.
UK_COMPANY_CARS_INPUT_COLUMNS = (
    LIST_PRICE,
    CO2_EMISSIONS,
    FUEL_TYPE,
    ELECTRIC_RANGE,
    CAPITAL_CONTRIBUTIONS,
    PRIVATE_FUEL,
)
#: The manifest's outputs: the inputs, the tape rows' pay it rewrites, their
#: UC gainful self-employment, which the SPI income stage derived from that pay,
#: and the PAY and EPB of the tape rows whose car's benefit moves into EPB.
UK_COMPANY_CARS_OUTPUT_COLUMNS = (
    *UK_COMPANY_CARS_INPUT_COLUMNS,
    EMPLOYMENT_INCOME,
    UC_GAINFUL_SELF_EMPLOYMENT,
    SPI_HMRC_PAY_COLUMN,
    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
)
UK_COMPANY_CARS_NONNEGATIVE_OUTPUT_COLUMNS = (
    LIST_PRICE,
    CO2_EMISSIONS,
    ELECTRIC_RANGE,
    CAPITAL_CONTRIBUTIONS,
    EMPLOYMENT_INCOME,
    SPI_HMRC_PAY_COLUMN,
    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
)
UK_COMPANY_CARS_REWRITES = (
    EMPLOYMENT_INCOME,
    UC_GAINFUL_SELF_EMPLOYMENT,
    SPI_HMRC_PAY_COLUMN,
    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
)
#: The engine variables the SPI carve-out reads.
COMPANY_CAR_BENEFIT = "company_car_benefit"
CAR_FUEL_BENEFIT = "car_fuel_benefit"

#: policyengine-uk's ``CarFuelType`` names.
PETROL = "PETROL"
DIESEL_RDE2 = "DIESEL_RDE2"
DIESEL_NON_RDE2 = "DIESEL_NON_RDE2"
ALTERNATIVE_FUEL = "ALTERNATIVE_FUEL"
ELECTRIC = "ELECTRIC"
ENGINE_FUEL_TYPES = (PETROL, DIESEL_RDE2, DIESEL_NON_RDE2, ALTERNATIVE_FUEL, ELECTRIC)
#: The engine's default, written for people without a car.
DEFAULT_FUEL_TYPE = PETROL
#: The declared rule for the fuels the respondents did not know: Table 2C's
#: shares together, without electricity where the respondent reports private
#: fuel, which an electric car cannot carry, and with the others' electric share
#: raised to keep Table 2C's.
UNKNOWN_FUEL_RULE = "table_2c_shares_together_non_electric_with_private_fuel"
#: The declared cap on a tape row's car benefits: EPB + PAY within the pay its
#: employee pension contribution leaves, EPB holding them first and the part
#: above it moving from PAY into EPB.
CARVE_CAP_RULE = "epb_then_pay"

#: The donor table's list price column, the engine variable whose index ages it.
UK_COMPANY_CAR_LIST_PRICE_COLUMN = "company_car_list_price"
CAPITAL_CONTRIBUTION_CAP = (
    "gov.hmrc.income_tax.benefits_in_kind.company_car.capital_contribution_cap"
)


class CompanyCarsError(ValueError):
    """Raised when the inputs or the declaration do not carry what the stage needs."""


# --------------------------------------------------------------------------
# Declaration
# --------------------------------------------------------------------------


def _operation(stage: SourceStageSpec, kind: str) -> Mapping[str, Any]:
    for operation in stage.operations:
        if operation.kind == kind:
            return dict(operation.parameters)
    raise CompanyCarsError(f"{stage.stage} declares no {kind!r} operation.")


def _artifact(stage: SourceStageSpec, role: str) -> Mapping[str, Any]:
    for artifact in stage.artifacts:
        if artifact.get("role") == role:
            return artifact
    raise CompanyCarsError(f"{stage.stage} declares no {role!r} artifact.")


@dataclass(frozen=True)
class WASCompanyCarColumns:
    """The declared WAS round-8 person-tab names and codes the donor reads."""

    household_key: str
    household_weight: str
    has_company_vehicle: str
    car_or_van: tuple[str, ...]
    fuel: tuple[str, ...]
    list_price: tuple[str, ...]
    yes_code: int
    car_code: int
    electric_code: int

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any]) -> WASCompanyCarColumns:
        vehicles = parameters.get("vehicles")
        if not isinstance(vehicles, Sequence) or not vehicles:
            raise CompanyCarsError(
                f"{CLEAN_WAS_COMPANY_CAR_DONOR_KIND} needs a vehicles list."
            )
        try:
            return cls(
                household_key=str(parameters["household_key"]),
                household_weight=str(parameters["household_weight"]),
                has_company_vehicle=str(parameters["has_company_vehicle"]),
                car_or_van=tuple(str(vehicle["car_or_van"]) for vehicle in vehicles),
                fuel=tuple(str(vehicle["fuel"]) for vehicle in vehicles),
                list_price=tuple(str(vehicle["list_price"]) for vehicle in vehicles),
                yes_code=int(parameters["yes_code"]),
                car_code=int(parameters["car_code"]),
                electric_code=int(parameters["electric_code"]),
            )
        except (KeyError, TypeError) as error:
            raise CompanyCarsError(
                f"{CLEAN_WAS_COMPANY_CAR_DONOR_KIND} lacks {error.args[0]!r}."
            ) from None

    def raw_columns(self) -> tuple[str, ...]:
        return (
            self.household_key,
            self.household_weight,
            self.has_company_vehicle,
            *self.car_or_van,
            *self.fuel,
            *self.list_price,
        )


@dataclass(frozen=True)
class CompanyCarsSpec:
    """Every declared parameter of the stage, read once from the manifest."""

    columns: WASCompanyCarColumns
    diesel_fuel_type: str
    fuel_seed: int
    fuel_salt: str
    price_seed: int
    price_salt: str
    minimum_donor_households: int
    open_band_fallback_upper_gbp: float
    co2_seed: int
    co2_salt: str
    top_band_upper_g_km: int
    electric_range_miles: float
    minimum_scaled_list_price_gbp: float
    #: The vendored rows the fence covers; the stage compares it with the
    #: resource it loads.
    fenced_fact_count: int

    @classmethod
    def from_stage(cls, stage: SourceStageSpec) -> CompanyCarsSpec:
        donor = _operation(stage, CLEAN_WAS_COMPANY_CAR_DONOR_KIND)
        fuel = _operation(stage, ASSIGN_COMPANY_CAR_FUEL_TYPES_KIND)
        prices = _operation(stage, DRAW_COMPANY_CAR_LIST_PRICES_KIND)
        co2 = _operation(stage, DRAW_COMPANY_CAR_CO2_EMISSIONS_KIND)
        carve = _operation(stage, CARVE_SPI_COMPANY_CAR_BENEFITS_KIND)
        fence = dict(_operation(stage, CLASSIFY_COMPANY_CAR_FACTS_KIND))
        fenced_fact_count = fence.pop("fenced_fact_count", None)
        if isinstance(fenced_fact_count, bool) or not isinstance(
            fenced_fact_count, int
        ):
            raise CompanyCarsError(
                "the company car fact fence must count the vendored rows it covers."
            )
        if fence != UK_COMPANY_CAR_FACT_FENCE:
            raise CompanyCarsError(
                "the declared company car fact fence differs from the reviewed one: "
                "the vendored facts seed the draws and none is a calibration target."
            )
        for operation, outputs in (
            (fuel, [FUEL_TYPE]),
            (prices, [LIST_PRICE, CAPITAL_CONTRIBUTIONS]),
            (co2, [CO2_EMISSIONS, ELECTRIC_RANGE]),
            (
                carve,
                [
                    EMPLOYMENT_INCOME,
                    PRIVATE_FUEL,
                    UC_GAINFUL_SELF_EMPLOYMENT,
                    SPI_HMRC_PAY_COLUMN,
                    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
                ],
            ),
        ):
            if list(operation.get("outputs", ())) != outputs:
                raise CompanyCarsError(
                    f"the declaration writes {operation.get('outputs')!r}, the stage "
                    f"writes {outputs!r}."
                )
        diesel = str(fuel["diesel_fuel_type"])
        if diesel not in (DIESEL_RDE2, DIESEL_NON_RDE2):
            raise CompanyCarsError(
                f"diesel_fuel_type must be {DIESEL_RDE2} or {DIESEL_NON_RDE2}."
            )
        if fuel.get("unknown_fuel") != UNKNOWN_FUEL_RULE:
            raise CompanyCarsError(
                "the unknown fuels draw at Table 2C's shares together: among the "
                "fuels other than electricity where the respondent reports private "
                f"fuel ({UNKNOWN_FUEL_RULE!r})."
            )
        bands = {int(band): tuple(bounds) for band, bounds in prices["bands"].items()}
        expected_bands = {
            band: (low, high)
            for band, (low, high) in FRS_COMPANY_CAR_PRICE_BAND_BOUNDS.items()
        }
        if bands != expected_bands:
            raise CompanyCarsError(
                f"the declared list price bands {bands} are not the FRS's CARVAL "
                f"bands {expected_bands}."
            )
        if co2.get("margins") != "table_2a_nonzero_shares_hybrids_first":
            raise CompanyCarsError(
                "CO2 is drawn to Table 2A's shares among cars that emit it, "
                "hybrids first into 1 to 50 g/km."
            )
        if (
            carve.get("epb_column") != SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN
            or carve.get("pay_column") != SPI_HMRC_PAY_COLUMN
            or carve.get("cap") != CARVE_CAP_RULE
            or list(carve.get("benefits", ()))
            != [COMPANY_CAR_BENEFIT, CAR_FUEL_BENEFIT]
        ):
            raise CompanyCarsError(
                "the SPI carve-out takes the engine's company car and car fuel "
                f"benefits out of pay, capped at {SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN} + "
                f"{SPI_HMRC_PAY_COLUMN}, EPB first ({CARVE_CAP_RULE!r})."
            )
        minimum_households = int(prices["minimum_donor_households"])
        # No list price cell may rest on fewer WAS households than the
        # disclosure floor, CD171's absolute floor of 3 (María, 29 October 2026).
        if minimum_households < UK_DISCLOSURE_FLOOR:
            raise CompanyCarsError(
                f"a donor cell needs at least {UK_DISCLOSURE_FLOOR} households."
            )
        return cls(
            columns=WASCompanyCarColumns.from_parameters(donor),
            diesel_fuel_type=diesel,
            fuel_seed=int(fuel["seed"]),
            fuel_salt=str(fuel["salt"]),
            price_seed=int(prices["seed"]),
            price_salt=str(prices["salt"]),
            minimum_donor_households=minimum_households,
            open_band_fallback_upper_gbp=float(prices["open_band_fallback_upper_gbp"]),
            co2_seed=int(co2["seed"]),
            co2_salt=str(co2["salt"]),
            top_band_upper_g_km=int(co2["top_band_upper_g_km"]),
            electric_range_miles=float(co2["electric_range_miles"]),
            minimum_scaled_list_price_gbp=float(carve["minimum_scaled_list_price_gbp"]),
            fenced_fact_count=fenced_fact_count,
        )


# --------------------------------------------------------------------------
# Donor: WAS round-8 company cars' list prices
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WASCompanyCarDonor:
    """One row per WAS company car with a list price, in the donor's money."""

    price: np.ndarray
    is_electric: np.ndarray
    weight: np.ndarray
    household: np.ndarray
    receipt: Mapping[str, Any]


def age_company_car_donor(
    donor: WASCompanyCarDonor,
    stage: SourceStageSpec,
    *,
    indices: EngineIndices | None = None,
) -> WASCompanyCarDonor:
    """Age the donor's list prices by the stage's declared plan.

    The plan (``company_cars`` in ``uk/donor_aging.json``) places WAS round 8
    at its centre, as ``was_wealth``'s donor, and must declare every column
    of the donor table. ``indices`` are the engine's (engine-free runs supply
    their own). The receipt is added to the donor's under ``donor_aging``.
    """

    plan = declared_plan_name(stage)
    if plan is None:
        raise CompanyCarsError(
            f"{UK_COMPANY_CARS_STAGE_NAME} declares no donor aging; the WAS list "
            "prices must reach the build year."
        )
    table = pd.DataFrame(
        {
            UK_COMPANY_CAR_LIST_PRICE_COLUMN: donor.price,
            "is_electric": donor.is_electric,
            "household": donor.household,
        }
    )
    aged, receipt = age_uk_donor(
        table,
        plan=plan,
        weights=donor.weight,
        columns=list(table.columns),
        indices=indices,
    )
    return WASCompanyCarDonor(
        price=aged[UK_COMPANY_CAR_LIST_PRICE_COLUMN].to_numpy(dtype=float),
        is_electric=donor.is_electric,
        weight=donor.weight,
        household=donor.household,
        receipt={**donor.receipt, "donor_aging": receipt},
    )


def _lowered(table: pd.DataFrame) -> dict[str, str]:
    lowered: dict[str, str] = {}
    for column in table.columns:
        key = str(column).lower()
        if key in lowered:
            raise CompanyCarsError(f"the WAS person tab repeats column {key!r}.")
        lowered[key] = column
    return lowered


def _numeric(table: pd.DataFrame, lowered: Mapping[str, str], name: str) -> np.ndarray:
    actual = lowered.get(name.lower())
    if actual is None:
        raise CompanyCarsError(
            f"the WAS person tab lacks the declared column {name!r}."
        )
    return pd.to_numeric(table[actual], errors="coerce").to_numpy(dtype=float)


def clean_was_company_car_donor(
    person_raw: pd.DataFrame, *, columns: WASCompanyCarColumns
) -> WASCompanyCarDonor:
    """The WAS round-8 company cars (not vans) with a stated list price.

    A person may have up to three company vehicles; each car with a positive list
    price is one donor row, weighted by its household's cross-sectional weight.
    """

    lowered = _lowered(person_raw)
    has_vehicle = _numeric(person_raw, lowered, columns.has_company_vehicle)
    weight = _numeric(person_raw, lowered, columns.household_weight)
    household = person_raw[lowered[columns.household_key.lower()]].to_numpy()
    prices: list[np.ndarray] = []
    electric: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    households: list[np.ndarray] = []
    for kind, fuel, price in zip(
        columns.car_or_van, columns.fuel, columns.list_price, strict=True
    ):
        car_or_van = _numeric(person_raw, lowered, kind)
        list_price = _numeric(person_raw, lowered, price)
        fuel_code = _numeric(person_raw, lowered, fuel)
        keep = (
            (has_vehicle == columns.yes_code)
            & (car_or_van == columns.car_code)
            & np.isfinite(list_price)
            & (list_price > 0)
            & np.isfinite(weight)
            & (weight > 0)
        )
        prices.append(list_price[keep])
        electric.append(fuel_code[keep] == columns.electric_code)
        weights.append(weight[keep])
        households.append(household[keep])
    price_values = np.concatenate(prices)
    if price_values.size == 0:
        raise CompanyCarsError("the WAS person tab has no company car with a price.")
    is_electric = np.concatenate(electric)
    household_values = np.concatenate(households)
    receipt = {
        "cars": rounded_count(int(price_values.size)),
        "households": support_band(len(set(household_values.tolist()))),
        "electric_households": support_band(
            len(set(household_values[is_electric].tolist()))
        ),
    }
    return WASCompanyCarDonor(
        price=price_values,
        is_electric=is_electric,
        weight=np.concatenate(weights),
        household=household_values,
        receipt=receipt,
    )


# --------------------------------------------------------------------------
# The population
# --------------------------------------------------------------------------


def holder_table(frame: Frame) -> pd.DataFrame:
    """One row per person: identity, weight, source household, channel, whether
    it is a tape row, carriers, the tape's EPB and PAY, and pay."""

    person = frame.table("person")
    household = frame.table("household")
    missing = [
        column
        for column in ("person_id", "person_household_id", EMPLOYMENT_INCOME)
        + CARRIER_COLUMNS
        if column not in person
    ]
    if missing:
        raise CompanyCarsError(
            f"the person table lacks {missing} (frs_spine writes the carriers)."
        )
    weights = pd.Series(
        np.asarray(frame.weights_for("household").values, dtype=float),
        index=household["household_id"].to_numpy(),
    )
    sources = record_source_households(
        {"person": person, "household": household},
        "person",
        stage=UK_COMPANY_CARS_STAGE_NAME,
    )
    household_ids = person["person_household_id"].to_numpy()
    channel_column = support_channel_column("person")
    spi = (
        person[channel_column].astype(str).eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).to_numpy()
        if channel_column in person
        else np.zeros(len(person), dtype=bool)
    )
    tape = np.zeros(len(person), dtype=bool)
    if spi.any():
        lacking = [
            column
            for column in (
                SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
                SPI_HMRC_PAY_COLUMN,
                SPI_INCOME_RECIPIENT_COLUMN,
                EMPLOYEE_PENSION_CONTRIBUTIONS,
                *UC_GAINFUL_SELF_EMPLOYMENT_INPUTS,
            )
            if column not in person
        ]
        if lacking:
            raise CompanyCarsError(
                f"SPI-channel rows lack {lacking} (the SPI income stage writes them)."
            )
        # The income stage's flag tells the rows drawn from the tape from the
        # undrawn copies and dependants, who keep their twin's pay
        # (spi_income.SPI_INCOME_RECIPIENT_COLUMN, as property_components reads it).
        flag = person[SPI_INCOME_RECIPIENT_COLUMN]
        if not pd.api.types.is_bool_dtype(flag):
            raise CompanyCarsError(
                f"the income stage's {SPI_INCOME_RECIPIENT_COLUMN!r} must be boolean."
            )
        tape = flag.to_numpy(dtype=bool)
        if (tape & ~spi).any():
            raise CompanyCarsError(
                f"{SPI_INCOME_RECIPIENT_COLUMN!r} is set outside the SPI channel."
            )

    def _number(column: str) -> np.ndarray:
        if column not in person:
            return np.zeros(len(person))
        return (
            pd.to_numeric(person[column], errors="coerce").fillna(0.0).to_numpy(float)
        )

    return pd.DataFrame(
        {
            "person_id": person["person_id"].to_numpy(),
            "household_id": household_ids,
            "source_household": sources,
            "weight": weights.reindex(household_ids).to_numpy(float),
            "spi": spi,
            "tape": tape,
            "price_band": _number(PRICE_BAND_CARRIER).astype(int),
            "fuel_code": _number(FUEL_CODE_CARRIER).astype(int),
            "private_fuel": person[PRIVATE_FUEL_CARRIER].astype(bool).to_numpy(),
            "contribution": np.maximum(_number(CONTRIBUTION_CARRIER), 0.0),
            "epb": np.where(tape, _number(SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN), 0.0),
            "spi_pay": np.where(tape, _number(SPI_HMRC_PAY_COLUMN), 0.0),
            "employment_income": _number(EMPLOYMENT_INCOME),
            # The SPI income stage capped a tape row's net-pay contribution at
            # the pay it drew (spi_income, uk_runtime.pension_coherence).
            "employee_contribution": np.where(
                tape, np.maximum(_number(EMPLOYEE_PENSION_CONTRIBUTIONS), 0.0), 0.0
            ),
        },
        index=person.index,
    )


def _uniforms(ids: np.ndarray, seed: int, salt: str) -> np.ndarray:
    return np.asarray(
        stable_identity_uniforms(list(ids), seed=seed, salt=salt), dtype=float
    )


def _guarded(value: float | None, *supports: int) -> float | str | None:
    """A weighted figure, withheld when any cell it rests on is small.

    Each support counts a cell's distinct source households. An empty cell
    discloses nothing, so the smallest non-empty one decides, by the floor
    :func:`small_cell_share` applies. A figure built from shares that sum to one
    names every share's cell, since one withheld share is the others' complement.
    """

    resting = [int(count) for count in supports if count > 0]
    if value is None or not resting:
        return value
    return small_cell_share(value, min(resting))


# --------------------------------------------------------------------------
# Step 2: fuel
# --------------------------------------------------------------------------


#: The FRS fuel codes a car's fuel maps from; any other code is drawn.
KNOWN_FUEL_CODES = (
    FRS_COMPANY_CAR_FUEL_PETROL,
    FRS_COMPANY_CAR_FUEL_DIESEL,
    FRS_COMPANY_CAR_FUEL_HYBRID,
    FRS_COMPANY_CAR_FUEL_ELECTRIC,
    FRS_COMPANY_CAR_FUEL_OTHER,
)


def _table_2c_shares(statistics: HMRCCompanyCarStatistics) -> np.ndarray:
    """Table 2C's electric, petrol and diesel shares, in that order."""

    shares = statistics.fuel_type_shares()
    return np.array(
        [
            shares["fully_electric"],
            shares["petrol_including_hybrids"],
            shares["diesel_including_hybrids"],
        ],
        dtype=float,
    )


def unknown_fuel_electric_share(
    codes: np.ndarray,
    *,
    private_fuel: np.ndarray,
    weights: np.ndarray,
    statistics: HMRCCompanyCarStatistics,
) -> float:
    """The chance that a car whose fuel is drawn, without private fuel, draws
    electricity.

    The private-fuel holders among the drawn cars cannot draw it, so the others
    take Table 2C's electric share over the share of the drawn cars' mass they
    hold, at most 1: together the drawn cars then meet Table 2C at these
    weights, so far as the others can carry it.
    """

    drawn = ~np.isin(np.asarray(codes, dtype=int), KNOWN_FUEL_CODES)
    table_2c = _table_2c_shares(statistics)
    electric_share = float(table_2c[0] / table_2c.sum())
    fueled = np.asarray(private_fuel, dtype=bool)[drawn]
    mass = np.asarray(weights, dtype=float)[drawn]
    open_share = 1.0 - float(mass[fueled].sum() / mass.sum()) if mass.sum() > 0 else 1.0
    return min(electric_share / open_share, 1.0) if open_share > 0 else 1.0


def assign_fuel_types(
    codes: np.ndarray,
    ids: np.ndarray,
    *,
    private_fuel: np.ndarray,
    weights: np.ndarray,
    statistics: HMRCCompanyCarStatistics,
    spec: CompanyCarsSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """The engine fuel type of each car, and whether it was drawn.

    ``codes``, ``private_fuel`` and ``weights`` hold the cars only. An electric
    car carries no fuel benefit, so a car whose fuel is drawn and whose holder
    reports private fuel draws among the other fuels, at their Table 2C shares.
    The other drawn cars draw electricity at the share that keeps Table 2C's
    among these drawn cars (``unknown_fuel_electric_share``), and petrol and
    diesel at Table 2C's shares between them.
    """

    codes = np.asarray(codes, dtype=int)
    mapped = {
        FRS_COMPANY_CAR_FUEL_PETROL: PETROL,
        FRS_COMPANY_CAR_FUEL_DIESEL: spec.diesel_fuel_type,
        FRS_COMPANY_CAR_FUEL_HYBRID: ALTERNATIVE_FUEL,
        FRS_COMPANY_CAR_FUEL_ELECTRIC: ELECTRIC,
        FRS_COMPANY_CAR_FUEL_OTHER: ALTERNATIVE_FUEL,
    }
    fuel = np.array([mapped.get(int(code), "") for code in codes], dtype=object)
    drawn = fuel == ""
    if drawn.any():
        unfueled_electric = unknown_fuel_electric_share(
            codes, private_fuel=private_fuel, weights=weights, statistics=statistics
        )
        names = np.array([ELECTRIC, PETROL, spec.diesel_fuel_type], dtype=object)
        table_2c = _table_2c_shares(statistics)
        uniforms = _uniforms(ids[drawn], spec.fuel_seed, f"{spec.fuel_salt}:fuel")
        fueled = np.asarray(private_fuel, dtype=bool)[drawn]
        is_electric = names == ELECTRIC
        others = np.where(is_electric, 0.0, table_2c)
        unfueled = np.where(
            is_electric,
            unfueled_electric,
            (1.0 - unfueled_electric) * others / others.sum(),
        )
        draws = np.empty(int(drawn.sum()), dtype=object)
        for rows, shares in ((~fueled, unfueled), (fueled, others)):
            if not rows.any():
                continue
            cumulative = np.cumsum(shares)
            index = np.searchsorted(
                cumulative / cumulative[-1], uniforms[rows], side="right"
            )
            draws[rows] = names[np.minimum(index, len(names) - 1)]
        fuel[drawn] = draws
    return fuel, drawn


# --------------------------------------------------------------------------
# Step 3: list price
# --------------------------------------------------------------------------


class _NoDonorError(Exception):
    """A list price cell with fewer donor households than the declared minimum."""


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, uniforms: np.ndarray
) -> np.ndarray:
    """The weighted empirical quantile function, linear between donor values."""

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights) - 0.5 * sorted_weights
    cumulative = cumulative / sorted_weights.sum()
    return np.interp(uniforms, cumulative, sorted_values)


def draw_list_prices(
    bands: np.ndarray,
    electric: np.ndarray,
    ids: np.ndarray,
    *,
    donor: WASCompanyCarDonor,
    spec: CompanyCarsSpec,
    sources: np.ndarray | None = None,
    counted: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Each holder's list price, in the build year's money.

    ``donor`` is already aged to the build year. Bands 1 to 8 draw from the donor
    cars inside the band; the open band and an unknown band from the donor cars of
    the holder's fuel class (above GBP 40,000 for the open band), falling back to
    every donor car, then to a uniform draw, when a cell has fewer donor households
    than the declared minimum. A uniform draw starts no lower than the declared
    minimum list price, the least the SPI carve-out keeps a car at, so band 1's
    starts there rather than at zero.

    The receipt counts each route's holders in distinct source households
    (``sources``, one per holder when omitted) among the ``counted`` holders
    (geographic clone 0's on the spine; every holder when omitted).
    """

    bands = np.asarray(bands, dtype=int)
    electric = np.asarray(electric, dtype=bool)
    uniforms = _uniforms(ids, spec.price_seed, f"{spec.price_salt}:price")
    prices = np.zeros(len(bands), dtype=float)
    sources = np.arange(len(bands)) if sources is None else np.asarray(sources)
    counted = (
        np.ones(len(bands), dtype=bool)
        if counted is None
        else np.asarray(counted, dtype=bool)
    )
    routes: dict[str, np.ndarray] = {}

    def _route(key: str, rows: np.ndarray) -> None:
        routes[key] = routes.get(key, np.zeros(len(bands), dtype=bool)) | rows

    def _households(mask: np.ndarray) -> int:
        return len(set(donor.household[mask].tolist()))

    def _draw(rows: np.ndarray, candidates: Sequence[np.ndarray], route: str) -> None:
        for level, mask in enumerate(candidates):
            if _households(mask) >= spec.minimum_donor_households:
                prices[rows] = _weighted_quantile(
                    donor.price[mask], donor.weight[mask], uniforms[rows]
                )
                _route(f"{route}:donor_level_{level}", rows)
                return
        raise _NoDonorError(route)

    for band, (low, high) in FRS_COMPANY_CAR_PRICE_BAND_BOUNDS.items():
        rows = bands == band
        if not rows.any():
            continue
        if band == FRS_COMPANY_CAR_PRICE_BAND_OPEN:
            for is_electric in (True, False):
                class_rows = rows & (electric == is_electric)
                if not class_rows.any():
                    continue
                above = donor.price > low
                try:
                    _draw(
                        class_rows,
                        (above & (donor.is_electric == is_electric), above),
                        f"band_{band}",
                    )
                except _NoDonorError:
                    upper = spec.open_band_fallback_upper_gbp
                    prices[class_rows] = low + uniforms[class_rows] * (upper - low)
                    _route(f"band_{band}:uniform", class_rows)
            continue
        inside = (donor.price > low) & (donor.price <= float(high))
        try:
            _draw(rows, (inside,), f"band_{band}")
        except _NoDonorError:
            floor = max(low, spec.minimum_scaled_list_price_gbp)
            prices[rows] = floor + uniforms[rows] * (float(high) - floor)
            _route(f"band_{band}:uniform", rows)
    unknown = bands == FRS_COMPANY_CAR_PRICE_BAND_UNKNOWN
    for is_electric in (True, False):
        class_rows = unknown & (electric == is_electric)
        if not class_rows.any():
            continue
        everyone = np.ones(len(donor.price), dtype=bool)
        try:
            _draw(
                class_rows,
                (donor.is_electric == is_electric, everyone),
                f"band_{FRS_COMPANY_CAR_PRICE_BAND_UNKNOWN}",
            )
        except _NoDonorError:
            raise CompanyCarsError(
                f"fewer than {spec.minimum_donor_households} WAS donor households "
                "carry a company car list price."
            ) from None
    if (prices <= 0).any() or not np.isfinite(prices).all():
        raise CompanyCarsError("a holder drew no positive list price.")
    return prices, {
        "routes": {
            route: rounded_count(distinct_count(sources, rows & counted))
            for route, rows in sorted(routes.items())
        }
    }


# --------------------------------------------------------------------------
# Step 4: CO2
# --------------------------------------------------------------------------


def draw_co2_emissions(
    fuel: np.ndarray,
    hybrid: np.ndarray,
    weights: np.ndarray,
    ids: np.ndarray,
    *,
    sources: np.ndarray,
    statistics: HMRCCompanyCarStatistics,
    spec: CompanyCarsSpec,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Each car's CO2 figure (g/km) and electric range (miles).

    ``sources`` holds each car's source household: a receipt figure is withheld
    when a cell it rests on is small.
    """

    fuel = np.asarray(fuel, dtype=object)
    hybrid = np.asarray(hybrid, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    emits = fuel != ELECTRIC
    shares = statistics.nonzero_co2_shares()
    low_share = shares[HMRC_LOW_EMISSION_BAND]
    hybrid_mass = float(weights[emits & hybrid].sum())
    other_mass = float(weights[emits & ~hybrid].sum())
    target = low_share * (hybrid_mass + other_mass)
    if hybrid_mass >= target:
        hybrid_rate = target / hybrid_mass if hybrid_mass > 0 else 0.0
        other_rate = 0.0
    else:
        hybrid_rate = 1.0
        other_rate = (target - hybrid_mass) / other_mass if other_mass > 0 else 0.0
    rate = np.where(hybrid, hybrid_rate, other_rate)
    low = emits & (_uniforms(ids, spec.co2_seed, f"{spec.co2_salt}:low") < rate)
    position = _uniforms(ids, spec.co2_seed, f"{spec.co2_salt}:g_km")
    co2 = np.zeros(len(fuel), dtype=float)
    co2[low] = 1.0 + np.floor(position[low] * 50.0)
    above_bands = [band for band in shares if band != HMRC_LOW_EMISSION_BAND]
    above_shares = np.array([shares[band] for band in above_bands], dtype=float)
    cumulative = np.cumsum(above_shares) / above_shares.sum()
    above = emits & ~low
    band_index = np.minimum(
        np.searchsorted(
            cumulative,
            _uniforms(ids[above], spec.co2_seed, f"{spec.co2_salt}:band"),
            side="right",
        ),
        len(above_bands) - 1,
    )
    floors = np.empty(int(above.sum()), dtype=float)
    widths = np.empty(int(above.sum()), dtype=float)
    for index, band in enumerate(above_bands):
        lowest, highest = co2_band_bounds(band)
        top = spec.top_band_upper_g_km if highest is None else highest
        rows = band_index == index
        floors[rows] = lowest
        widths[rows] = top - lowest + 1
    co2[above] = floors + np.floor(position[above] * widths)
    electric_range = np.where(low, spec.electric_range_miles, 0.0)
    emitting_mass = float(weights[emits].sum())
    achieved = float(weights[low].sum()) / emitting_mass if emitting_mass > 0 else None

    def support(mask: np.ndarray) -> int:
        return distinct_count(sources, mask, weights)

    above_rows = np.flatnonzero(above)
    drawn_shares = {}
    band_supports = []
    for index, band in enumerate(above_bands):
        in_band = np.zeros(len(fuel), dtype=bool)
        in_band[above_rows[band_index == index]] = True
        mass = float(weights[in_band].sum())
        drawn_shares[band] = mass / emitting_mass if emitting_mass > 0 else None
        band_supports.append(support(in_band))
    # The rates rest on the hybrids' and the other cars' masses alike.
    split = (support(emits & hybrid), support(emits & ~hybrid))
    return (
        co2,
        electric_range,
        {
            "hybrid_rate_into_1_50": _guarded(hybrid_rate, *split),
            "other_rate_into_1_50": _guarded(other_rate, *split),
            "table_2a_share_1_50": low_share,
            "weighted_share_1_50": _guarded(achieved, support(low), support(above)),
            "max_abs_band_share_gap": _guarded(
                max(
                    abs((drawn_shares[band] or 0.0) - shares[band])
                    for band in above_bands
                ),
                support(low),
                *band_supports,
            ),
        },
    )


# --------------------------------------------------------------------------
# Step 5: the SPI carve-out
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SPICarveOut:
    """What the carve-out leaves on the tape rows' holders."""

    keep: np.ndarray
    scaled: np.ndarray
    private_fuel: np.ndarray
    list_price: np.ndarray
    contributions: np.ndarray
    benefit: np.ndarray
    receipt: Mapping[str, Any]
    #: The list price each car gives up to the room the employee pension
    #: contribution takes from the cap, beside a cap of EPB within pay alone.
    list_price_given_up_for_the_contribution: np.ndarray


def _fit_inside(
    budget: np.ndarray,
    *,
    car_benefit: np.ndarray,
    fuel_benefit: np.ndarray,
    private_fuel: np.ndarray,
    list_price: np.ndarray,
    contributions: np.ndarray,
    contribution_cap: float,
    minimum_price: float,
) -> dict[str, np.ndarray]:
    """Fit each car's benefits inside ``budget``: the fuel goes first, then the
    price is scaled, and a car below ``minimum_price`` is dropped."""

    car = np.asarray(car_benefit, dtype=float)
    fuel = np.where(private_fuel, np.asarray(fuel_benefit, dtype=float), 0.0)
    fuel_dropped = (fuel > 0.0) & (car + fuel > budget)
    private = np.asarray(private_fuel, dtype=bool) & ~fuel_dropped
    fuel = np.where(fuel_dropped, 0.0, fuel)
    room = budget - fuel
    scaled = car > room
    price = np.asarray(list_price, dtype=float).copy()
    contribution = np.asarray(contributions, dtype=float).copy()
    interim = np.maximum(price - np.minimum(contribution, contribution_cap), 0.0)
    rate = np.divide(car, interim, out=np.zeros_like(car), where=interim > 0)
    new_price = np.divide(room, rate, out=np.zeros_like(room), where=rate > 0)
    dropped = scaled & (new_price < minimum_price)
    kept_scaled = scaled & ~dropped
    price[kept_scaled] = new_price[kept_scaled]
    contribution[kept_scaled] = 0.0
    car = np.where(kept_scaled, room, car)
    keep = ~dropped
    private &= keep
    return {
        "keep": keep,
        "scaled": kept_scaled,
        "dropped": dropped,
        "fuel_dropped": fuel_dropped,
        "private": private,
        "price": price,
        "contribution": contribution,
        "benefit": np.where(keep, car + np.where(private, fuel, 0.0), 0.0),
    }


def carve_spi_benefits(
    *,
    epb: np.ndarray,
    spi_pay: np.ndarray,
    pay: np.ndarray,
    employee_contributions: np.ndarray,
    list_price: np.ndarray,
    contributions: np.ndarray,
    private_fuel: np.ndarray,
    car_benefit: np.ndarray,
    fuel_benefit: np.ndarray,
    contribution_cap: float,
    spec: CompanyCarsSpec,
    sources: np.ndarray | None = None,
    counted: np.ndarray | None = None,
) -> SPICarveOut:
    """Fit each tape row's car benefits inside its EPB and PAY.

    Every array holds the tape rows' holders only; ``spi_pay`` is the tape's
    PAY. The cap is EPB + PAY within the pay the row's employee pension
    contribution leaves: the SPI income stage capped that contribution at the
    pay it drew, and ``salary_sacrifice`` refuses one above the pay that
    remains, so the carve-out never takes pay below it. EPB holds the benefits
    first, and the stage moves the part above EPB from the row's PAY into its
    EPB, which the cap leaves neither negative. EPB is drawn on uniforms the
    car never conditions, so a small drawn EPB caps a car no more than a zero
    one does (María's rulings of 3 November 2026, the second on Vahid's review
    of microcosm#1491). Where the car and fuel benefits do not fit together, the private
    fuel goes first, so a car that fits without its fuel is always kept (María's
    ruling of 31 October 2026). A car whose benefit still exceeds the cap has
    its list price scaled down to fit. The engine's car benefit is the price
    less contributions up to the cap, times the appropriate percentage (the
    stage leaves availability and private-use payments at their defaults), so
    scaling the price above zero contributions scales the benefit exactly.

    The receipt counts holders in distinct source households (``sources``,
    one per row when omitted) among the ``counted`` rows (geographic clone
    0's on the spine; every row when omitted).
    """

    epb = np.maximum(np.asarray(epb, dtype=float), 0.0)
    spi_pay = np.maximum(np.asarray(spi_pay, dtype=float), 0.0)
    pay = np.maximum(np.asarray(pay, dtype=float), 0.0)
    employee = np.maximum(np.asarray(employee_contributions, dtype=float), 0.0)
    without_epb = epb <= 0.0
    source = epb + spi_pay
    budget = np.minimum(source, np.maximum(pay - employee, 0.0))
    cars = {
        "car_benefit": car_benefit,
        "fuel_benefit": fuel_benefit,
        "private_fuel": private_fuel,
        "list_price": list_price,
        "contributions": contributions,
        "contribution_cap": contribution_cap,
        "minimum_price": spec.minimum_scaled_list_price_gbp,
    }
    fit = _fit_inside(budget, **cars)
    # The same cars inside EPB + PAY within pay alone: what the contribution's
    # room costs, measured rather than ruled on (the third review of
    # microcosm#1430).
    without_room = _fit_inside(np.minimum(source, pay), **cars)
    room_costs = fit["benefit"] < without_room["benefit"] - 1e-9
    given_up = np.where(without_room["keep"], without_room["price"], 0.0) - np.where(
        fit["keep"], fit["price"], 0.0
    )
    moved = np.maximum(fit["benefit"] - epb, 0.0)
    sources = np.arange(len(epb)) if sources is None else np.asarray(sources)
    counted = (
        np.ones(len(epb), dtype=bool)
        if counted is None
        else np.asarray(counted, dtype=bool)
    )

    def count(mask: np.ndarray) -> int | str:
        return rounded_count(distinct_count(sources, mask & counted))

    receipt = {
        "holders": count(np.ones(len(epb), dtype=bool)),
        # The rows without EPB and those of them that keep their car; the rows
        # with EPB whose car takes more than it, the rest from PAY; and the rows
        # whose car takes all of their PAY, leaving TAXTERM as their cash pay.
        "holders_without_epb": count(without_epb),
        "kept_without_epb": count(without_epb & fit["keep"]),
        "kept_with_epb_topped_up_from_pay": count(
            ~without_epb & fit["keep"] & (moved > 0.0)
        ),
        "kept_leaving_no_pay": count(
            fit["keep"] & (spi_pay > 0.0) & (spi_pay - moved <= 0.005)
        ),
        "cap_below_epb_and_pay_for_the_employee_contribution": count(
            budget < np.minimum(source, pay)
        ),
        "cars_the_employee_contribution_scales_or_drops": count(room_costs),
        "private_fuel_dropped": count(fit["fuel_dropped"] & fit["keep"]),
        "list_price_scaled": count(fit["scaled"]),
        "dropped_below_minimum_price": count(fit["dropped"]),
    }
    return SPICarveOut(
        keep=fit["keep"],
        scaled=fit["scaled"],
        private_fuel=fit["private"],
        list_price=fit["price"],
        contributions=fit["contribution"],
        benefit=fit["benefit"],
        receipt=receipt,
        list_price_given_up_for_the_contribution=np.where(room_costs, given_up, 0.0),
    )


# --------------------------------------------------------------------------
# The whole stage on one frame
# --------------------------------------------------------------------------

#: Computes (company_car_benefit, car_fuel_benefit) per person on a frame that
#: carries the stage's inputs, at the frame's period.
BenefitCalculator = Callable[[Frame], tuple[np.ndarray, np.ndarray]]


def _frame_with(frame: Frame, person: pd.DataFrame, reason: str | None) -> Frame:
    mass_log = tuple(frame.mass_log)
    if reason is not None:
        mass_log = (*mass_log, uk_household_mass_conservation_receipt(frame, reason))
    result = uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=frame.table("household"),
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=np.asarray(
            frame.weights_for("household").values, dtype=float
        ),
        mass_log=mass_log,
    )
    validate_uk_national_frame(result)
    return result


def co2_share_receipt(
    co2: np.ndarray,
    cars: np.ndarray,
    fuel: np.ndarray,
    weights: np.ndarray,
    *,
    sources: np.ndarray,
    statistics: HMRCCompanyCarStatistics,
) -> dict[str, Any]:
    """Table 2A's shares against the cars the output holds.

    ``cars`` marks the kept cars among every row. The carve-out drops or scales
    cars in inverse proportion to their appropriate percentage, so the output's
    shares can sit away from the draw's; the draw's receipt states those.
    """

    emits = cars & (fuel != ELECTRIC)
    emitting_mass = float(weights[emits].sum())
    shares = statistics.nonzero_co2_shares()

    def support(mask: np.ndarray) -> int:
        return distinct_count(sources, mask, weights)

    gaps = []
    supports = []
    low_share = None
    low = np.zeros(len(cars), dtype=bool)
    for band, share in shares.items():
        lowest, highest = co2_band_bounds(band)
        in_band = emits & (co2 >= lowest)
        if highest is not None:
            in_band &= co2 <= highest
        held = float(weights[in_band].sum()) / emitting_mass if emitting_mass else None
        if band == HMRC_LOW_EMISSION_BAND:
            low_share, low = held, in_band
            continue
        gaps.append(abs((held or 0.0) - share))
        supports.append(support(in_band))
    # The 1 to 50 share rests on its cell and the cars above it, as the draw's
    # receipt guards it; the band gaps on every band.
    return {
        "weighted_share_1_50": _guarded(low_share, support(low), support(emits & ~low)),
        "max_abs_band_share_gap": _guarded(
            max(gaps) if gaps else None, support(low), *supports
        ),
    }


@fragmentation_warnings_silenced()
def impute_company_cars(
    frame: Frame,
    *,
    donor: WASCompanyCarDonor,
    statistics: HMRCCompanyCarStatistics,
    spec: CompanyCarsSpec,
    benefits: BenefitCalculator,
    contribution_cap: float,
) -> tuple[Frame, dict[str, Any]]:
    """Write the six inputs, carve the tape rows' benefits out of pay (and, on
    a row without EPB, out of PAY into EPB), and receipt it."""

    table = holder_table(frame)
    ids = table["person_id"].to_numpy()
    weights = table["weight"].to_numpy(float)
    spi = table["spi"].to_numpy(bool)
    tape = table["tape"].to_numpy(bool)
    sources = table["source_household"].to_numpy()
    # A count of cars or holders reads geographic clone 0's rows, a count of
    # rows breaking an invariant every clone's (microcosm#931).
    counted = record_clone_zero_rows(frame, "person")
    bands = table["price_band"].to_numpy(int)
    epb = table["epb"].to_numpy(float)
    spi_pay = table["spi_pay"].to_numpy(float)
    holders = bands > 0
    # Every tape row keeps its twin's car, whatever EPB it drew (María's rulings
    # of 3 November 2026); the receipt counts the ones that drew none.
    without_epb = holders & tape & (epb <= 0.0)

    def support(mask: np.ndarray) -> int:
        return distinct_count(sources, mask, weights)

    def total(values: np.ndarray, mask: np.ndarray) -> float | str | None:
        return _guarded(float((weights * values)[mask].sum()), support(mask))

    def count(mask: np.ndarray) -> int | str:
        return rounded_count(distinct_count(sources, mask & counted))

    fuel_codes = table["fuel_code"].to_numpy(int)
    reported_fuel = table["private_fuel"].to_numpy(bool)
    fuel, drawn = assign_fuel_types(
        fuel_codes[holders],
        ids[holders],
        private_fuel=reported_fuel[holders],
        weights=weights[holders],
        statistics=statistics,
        spec=spec,
    )
    drawn_rows = np.zeros(len(holders), dtype=bool)
    drawn_rows[holders] = drawn
    reported_rows = np.zeros(len(holders), dtype=bool)
    reported_rows[holders] = drawn & reported_fuel[holders]
    hybrid = fuel_codes[holders] == FRS_COMPANY_CAR_FUEL_HYBRID
    electric = fuel == ELECTRIC
    prices, price_receipt = draw_list_prices(
        bands[holders],
        electric,
        ids[holders],
        donor=donor,
        spec=spec,
        sources=sources[holders],
        counted=counted[holders],
    )
    contributions = np.minimum(table["contribution"].to_numpy(float)[holders], prices)
    co2, electric_range, co2_receipt = draw_co2_emissions(
        fuel,
        hybrid,
        weights[holders],
        ids[holders],
        sources=sources[holders],
        statistics=statistics,
        spec=spec,
    )
    private = reported_fuel[holders] & ~electric

    person = copy_for_pandas_writes(frame.table("person"))
    columns = {
        LIST_PRICE: np.zeros(len(person)),
        CO2_EMISSIONS: np.zeros(len(person)),
        FUEL_TYPE: np.full(len(person), DEFAULT_FUEL_TYPE, dtype=object),
        ELECTRIC_RANGE: np.zeros(len(person)),
        CAPITAL_CONTRIBUTIONS: np.zeros(len(person)),
        PRIVATE_FUEL: np.zeros(len(person), dtype=bool),
    }
    columns[LIST_PRICE][holders] = prices
    columns[CO2_EMISSIONS][holders] = co2
    columns[FUEL_TYPE][holders] = fuel
    columns[ELECTRIC_RANGE][holders] = electric_range
    columns[CAPITAL_CONTRIBUTIONS][holders] = contributions
    columns[PRIVATE_FUEL][holders] = private
    for name, values in columns.items():
        person[name] = values

    pay = table["employment_income"].to_numpy(float)
    employee = table["employee_contribution"].to_numpy(float)
    new_pay = pay.copy()
    carved = np.zeros(len(pay))
    moved = np.zeros(len(pay))
    newly_gainful = np.zeros(len(pay), dtype=bool)
    tape_holders = holders & tape
    scaled_away = np.zeros(len(pay))
    scaled = np.zeros(len(pay), dtype=bool)
    carve_receipt: dict[str, Any] = {"holders": 0}
    identity_error = 0.0
    if tape_holders.any():
        car_benefit, fuel_benefit = benefits(_frame_with(frame, person, None))
        rows = np.flatnonzero(tape_holders)
        carve = carve_spi_benefits(
            epb=epb[rows],
            spi_pay=spi_pay[rows],
            pay=pay[rows],
            employee_contributions=employee[rows],
            list_price=columns[LIST_PRICE][rows],
            contributions=columns[CAPITAL_CONTRIBUTIONS][rows],
            private_fuel=columns[PRIVATE_FUEL][rows],
            car_benefit=np.asarray(car_benefit, dtype=float)[rows],
            fuel_benefit=np.asarray(fuel_benefit, dtype=float)[rows],
            contribution_cap=contribution_cap,
            spec=spec,
            sources=sources[rows],
            counted=counted[rows],
        )
        dropped = rows[~carve.keep]
        scaled[rows] = carve.scaled
        # The list price a scaled car gives up, and a dropped car's whole price:
        # the base a one-point rise loses to the cap.
        scaled_away[rows] = columns[LIST_PRICE][rows] - np.where(
            carve.keep, carve.list_price, 0.0
        )
        columns[LIST_PRICE][rows] = np.where(carve.keep, carve.list_price, 0.0)
        columns[CAPITAL_CONTRIBUTIONS][rows] = np.where(
            carve.keep, carve.contributions, 0.0
        )
        for name in (CO2_EMISSIONS, ELECTRIC_RANGE):
            columns[name][rows] = np.where(carve.keep, columns[name][rows], 0.0)
        columns[FUEL_TYPE][dropped] = DEFAULT_FUEL_TYPE
        columns[PRIVATE_FUEL][rows] = carve.private_fuel
        new_pay[rows] = pay[rows] - carve.benefit
        carved[rows] = carve.benefit
        holders[dropped] = False
        for name, values in columns.items():
            person[name] = values
        person[EMPLOYMENT_INCOME] = new_pay
        # EPB holds the car's benefits first; the part above it moves from the
        # row's PAY into its EPB, so its PAY + EPB + TAXTERM stays the tape's
        # and its split agrees with what the engine taxes.
        moved = np.where(tape, np.maximum(carved - epb, 0.0), 0.0)
        shifted = moved > 0.0
        for name, values in (
            (SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN, epb + moved),
            (SPI_HMRC_PAY_COLUMN, spi_pay - moved),
        ):
            column = pd.to_numeric(person[name], errors="coerce").to_numpy(
                float, copy=True
            )
            column[shifted] = values[shifted]
            person[name] = column
        gainful_before = person[UC_GAINFUL_SELF_EMPLOYMENT].astype(bool).to_numpy()
        gainful = refresh_uc_gainful_self_employment(person, carved > 0.0)
        newly_gainful = gainful & ~gainful_before
        person[UC_GAINFUL_SELF_EMPLOYMENT] = gainful
        # The carve-out assumes how the engine prices a car (availability and
        # private-use payments at their defaults, contributions dropped where a
        # price is scaled), so the engine prices the inputs as written again:
        # on every tape row, pay plus its benefits must be the pay the row
        # brought in. The channel's other rows keep their twin's pay, which
        # holds no benefit.
        car_after, fuel_after = benefits(_frame_with(frame, person, None))
        priced = np.asarray(car_after, dtype=float) + np.asarray(
            fuel_after, dtype=float
        )
        if not np.isfinite(priced[tape]).all():
            raise CompanyCarsError(
                "the engine priced a tape row's car at a non-finite benefit."
            )
        worst = float(np.max(np.abs(new_pay + priced - pay)[tape], initial=0.0))
        # Rounded up to the penny: the engine computes in single precision, and
        # a record's rounding below the penny is nothing the gate needs.
        identity_error = math.ceil(worst * 100.0) / 100.0
        dropped_rows = np.zeros(len(pay), dtype=bool)
        dropped_rows[dropped] = True
        given_up = np.zeros(len(pay))
        given_up[rows] = carve.list_price_given_up_for_the_contribution
        carve_receipt = {
            **carve.receipt,
            "uc_gainful_self_employment_on_the_carved_pay": count(newly_gainful),
            "weighted_benefit_carved_gbp": total(carved, holders & tape),
            # The EPB the tape rows' holders drew, and the benefits above it
            # that moved from PAY into EPB.
            "weighted_epb_gbp": total(epb, tape_holders),
            "weighted_pay_moved_into_epb_gbp": total(moved, moved > 0.0),
            "weighted_list_price_scaled_away_gbp": total(scaled_away, scaled),
            "weighted_list_price_dropped_gbp": total(scaled_away, dropped_rows),
            # Within those, the price the employee contribution's room takes
            # off beside a cap of EPB within pay alone.
            "weighted_list_price_given_up_for_the_employee_contribution_gbp": total(
                given_up, given_up > 0.0
            ),
        }

    def written(column: str) -> np.ndarray:
        """A tape row's column as the stage writes it (zero elsewhere)."""

        if column not in person:
            return np.zeros(len(person))
        values = pd.to_numeric(person[column], errors="coerce").to_numpy(float)
        return np.where(tape, values, 0.0)

    output_epb = written(SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN)
    output_spi_pay = written(SPI_HMRC_PAY_COLUMN)
    fuel_type = columns[FUEL_TYPE]
    electric_holders = holders & (fuel_type == ELECTRIC)
    other_holders = holders & ~electric_holders
    weighted_holders = float(weights[holders].sum())
    fuel_supports = [
        support(holders & (fuel_type == name)) for name in ENGINE_FUEL_TYPES
    ]
    receipt = {
        "holders": {
            "frs_channel": count(holders & ~spi),
            "spi_channel_tape": count(holders & tape),
            "spi_channel_twin_pay": count(holders & spi & ~tape),
            # The tape rows that keep their car on a drawn EPB of zero.
            "spi_channel_tape_without_epb": {
                "count": count(holders & without_epb),
                "weighted": total(np.ones(len(pay)), holders & without_epb),
            },
            "support": support_band(support(holders)),
            "weighted": total(np.ones(len(pay)), holders),
        },
        "fuel": {
            "drawn_unknown": count(drawn_rows),
            "drawn_with_private_fuel": count(reported_rows),
            "weighted_shares": {
                name: _guarded(
                    float(weights[holders & (fuel_type == name)].sum())
                    / weighted_holders
                    if weighted_holders > 0
                    else None,
                    *fuel_supports,
                )
                for name in ENGINE_FUEL_TYPES
            },
        },
        "list_price": {
            **price_receipt,
            # The base a one-point rise in every appropriate percentage acts
            # on, before contributions, by fuel class, at the stage's weights:
            # calibration moves the holders after this, so the results measure
            # the base on the calibrated file.
            "weighted_total_gbp": {
                "electric": total(columns[LIST_PRICE], electric_holders),
                "not_electric": total(columns[LIST_PRICE], other_holders),
            },
            "support": {
                "electric": support_band(support(electric_holders)),
                "not_electric": support_band(support(other_holders)),
            },
        },
        "co2": {
            # The draw matches Table 2A among the cars it draws for; the
            # carve-out then drops or scales the high-CO2 cars first.
            "drawn": co2_receipt,
            "output": co2_share_receipt(
                columns[CO2_EMISSIONS],
                holders,
                fuel_type,
                weights,
                sources=sources,
                statistics=statistics,
            ),
        },
        "spi_carve_out": {
            **carve_receipt,
            "max_abs_pay_identity_error_gbp": identity_error,
        },
        "checks": {
            # Zero exact, and the source households whose rows break one, over
            # every clone, banded as the other stages band theirs, so a failing
            # build never records 1 to 9.
            "violations": {
                name: extreme_count(count)
                for name, count in _violations(
                    columns,
                    holders=holders,
                    tape=tape,
                    epb=output_epb,
                    carved=carved,
                    pay=new_pay,
                    employee_contributions=employee,
                    spi_pay=output_spi_pay,
                    spi_pay_and_epb_change=output_spi_pay
                    + output_epb
                    - (spi_pay + epb),
                    sources=sources,
                ).items()
            },
            "frs_holders_without_pay": count(holders & ~spi & (pay <= 0)),
        },
    }
    return _frame_with(frame, person, UK_COMPANY_CARS_MASS_CONSERVATION_REASON), receipt


def _violations(
    columns: Mapping[str, np.ndarray],
    *,
    holders: np.ndarray,
    tape: np.ndarray,
    epb: np.ndarray,
    carved: np.ndarray,
    pay: np.ndarray,
    employee_contributions: np.ndarray,
    spi_pay: np.ndarray,
    spi_pay_and_epb_change: np.ndarray,
    sources: np.ndarray | None = None,
) -> dict[str, int]:
    """Counts of rows breaking an invariant every population keeps; all zero.

    ``pay`` is the stage's output pay, ``epb`` and ``spi_pay`` the tape rows'
    output EPB and PAY, ``spi_pay_and_epb_change`` how far their sum moved, and
    ``employee_contributions`` the tape rows' net-pay contributions (zero
    elsewhere). Each count is of the distinct source households whose rows
    break the invariant, over every clone (``sources``, one per row when
    omitted), so a count is zero exactly when no row breaks it."""

    sources = np.arange(len(holders)) if sources is None else np.asarray(sources)
    return {
        name: distinct_count(sources, rows)
        for name, rows in _violation_rows(
            columns,
            holders=holders,
            tape=tape,
            epb=epb,
            carved=carved,
            pay=pay,
            employee_contributions=employee_contributions,
            spi_pay=spi_pay,
            spi_pay_and_epb_change=spi_pay_and_epb_change,
        ).items()
    }


def _violation_rows(
    columns: Mapping[str, np.ndarray],
    *,
    holders: np.ndarray,
    tape: np.ndarray,
    epb: np.ndarray,
    carved: np.ndarray,
    pay: np.ndarray,
    employee_contributions: np.ndarray,
    spi_pay: np.ndarray,
    spi_pay_and_epb_change: np.ndarray,
) -> dict[str, np.ndarray]:
    """The rows breaking each invariant :func:`_violations` counts."""

    price = columns[LIST_PRICE]
    co2 = columns[CO2_EMISSIONS]
    electric_range = columns[ELECTRIC_RANGE]
    contributions = columns[CAPITAL_CONTRIBUTIONS]
    private = columns[PRIVATE_FUEL]
    fuel = columns[FUEL_TYPE]
    electric = fuel == ELECTRIC
    numbers = (price, co2, electric_range, contributions)
    # NaN compares false, so every comparison below would pass it: count it first.
    finite = np.logical_and.reduce([np.isfinite(values) for values in numbers])
    without_car = ~holders & (
        np.logical_or.reduce([values != 0 for values in numbers])
        | private
        | (fuel != DEFAULT_FUEL_TYPE)
    )
    return {
        "non_finite_values": ~finite,
        "negative_values": np.logical_or.reduce([values < 0 for values in numbers]),
        "holder_without_list_price": holders & ~(price > 0),
        "inputs_without_a_car": without_car,
        "unknown_fuel_type": holders & ~np.isin(fuel, ENGINE_FUEL_TYPES),
        "emitting_car_without_co2": holders & ~electric & (co2 < 1),
        "electric_car_with_co2": holders & electric & (co2 != 0),
        "private_fuel_on_an_electric_car": private & electric,
        "contributions_above_list_price": contributions > price + 1e-6,
        "electric_range_outside_1_to_50_g_km": (electric_range > 0)
        & ((co2 < 1) | (co2 > 50)),
        "spi_benefit_above_epb": tape & (carved > epb + 1e-6),
        # salary_sacrifice refuses a net-pay contribution above the pay that
        # remains, so the carve-out keeps it within the carved pay.
        "employee_contribution_above_carved_pay": tape
        & (employee_contributions > np.maximum(pay, 0.0) + 1e-6),
        # The benefits a row without EPB moves into EPB come out of its PAY.
        # Written so a NaN counts.
        "spi_pay_below_zero": tape & ~(spi_pay >= -1e-6),
        "spi_pay_and_epb_moved": tape & ~(np.abs(spi_pay_and_epb_change) <= 1e-6),
    }


def refresh_uc_gainful_self_employment(
    person: pd.DataFrame, carved: np.ndarray
) -> np.ndarray:
    """Every person's UC gainful self-employment after the carve-out.

    The SPI income stage derives a drawn row's flag from the pay it drew, by the
    root's rule (frs_spine.uc_gainful_self_employment, uk-data#525). The
    carve-out lowers a tape row's pay, so a side trade whose profit lies between
    the carved and the drawn pay is gainful on the pay the engine reads; the
    carved rows take the rule again on their carved pay, and every other row
    keeps its flag.
    """

    flag = person[UC_GAINFUL_SELF_EMPLOYMENT].astype(bool).to_numpy(copy=True)
    rows = np.asarray(carved, dtype=bool)
    if not rows.any():
        return flag
    main_job = person["employment_status"].astype(str).isin(SELF_EMPLOYED_STATUSES)
    profit = pd.to_numeric(person["self_employment_income"], errors="coerce")
    pay = pd.to_numeric(person[EMPLOYMENT_INCOME], errors="coerce")
    flag[rows] = uc_gainful_self_employment(
        main_job.to_numpy(dtype=bool)[rows],
        profit.fillna(0.0).to_numpy(float)[rows],
        pay.fillna(0.0).to_numpy(float)[rows],
    )
    return flag


def _live_parameter(path: str, instant: str) -> float:
    from microcosm.build.uk_runtime.hmrc_uprating import live_engine_parameter_value

    return live_engine_parameter_value(path, instant)


# --------------------------------------------------------------------------
# Stage transform
# --------------------------------------------------------------------------


@dataclass
class UKCompanyCarsStageTransform:
    """Whole-stage callable for the company cars imputation."""

    stage: SourceStageSpec
    engine: object
    was_person_tab_path: str | Path | None = None
    donor_person: pd.DataFrame | None = None
    #: Supplied facts (tests and the synthetic fixture); else the vendored resource.
    statistics: HMRCCompanyCarStatistics | None = None
    #: Supplied in engine-free runs; else read from the installed engine.
    #: The engine's index levels, supplied in engine-free runs; else read from
    #: the installed engine when the donor ages.
    aging_indices: EngineIndices | None = None
    contribution_cap: float | None = None
    benefits: BenefitCalculator | None = None
    last_receipt: Mapping[str, Any] | None = field(default=None, init=False)

    def _donor_person(self, columns: WASCompanyCarColumns) -> pd.DataFrame:
        if self.donor_person is not None:
            return self.donor_person
        if self.was_person_tab_path is None:
            raise CompanyCarsError(
                f"{UK_COMPANY_CARS_STAGE_NAME} requires the caller-supplied WAS "
                "person tab."
            )
        return read_pinned_tab(
            Path(self.was_person_tab_path).expanduser().resolve(),
            _artifact(self.stage, UK_WAS_PERSON_TAB_ROLE),
            columns=columns.raw_columns(),
        )

    def _engine_benefits(self, frame: Frame) -> tuple[np.ndarray, np.ndarray]:
        materialized = self.engine.materialize(
            frame, (COMPANY_CAR_BENEFIT, CAR_FUEL_BENEFIT), uk_time_period(frame)
        )
        return (
            np.asarray(materialized[COMPANY_CAR_BENEFIT], dtype=float),
            np.asarray(materialized[CAR_FUEL_BENEFIT], dtype=float),
        )

    def __call__(self, frame: Frame) -> Frame:
        assert_rules_engine_country(self.engine, "uk")
        spec = CompanyCarsSpec.from_stage(self.stage)
        period = int(uk_time_period(frame))
        check_company_car_statistics_declaration(
            _operation(self.stage, VERIFY_VENDORED_FACT_RESOURCE_KIND),
            stage=UK_COMPANY_CARS_STAGE_NAME,
            period=period,
        )
        statistics = self.statistics or load_hmrc_company_car_statistics()
        if (
            statistics.row_count is not None
            and statistics.row_count != spec.fenced_fact_count
        ):
            raise CompanyCarsError(
                f"the company car fact fence covers {spec.fenced_fact_count} "
                f"vendored rows; the resource carries {statistics.row_count}."
            )
        cap = self.contribution_cap
        if cap is None:
            cap = _live_parameter(CAPITAL_CONTRIBUTION_CAP, f"{period}-04-30")
        donor = age_company_car_donor(
            clean_was_company_car_donor(
                self._donor_person(spec.columns), columns=spec.columns
            ),
            self.stage,
            indices=self.aging_indices,
        )
        result, receipt = impute_company_cars(
            frame,
            donor=donor,
            statistics=statistics,
            spec=spec,
            benefits=self.benefits or self._engine_benefits,
            contribution_cap=float(cap),
        )
        self.last_receipt = {
            "stage": UK_COMPANY_CARS_STAGE_NAME,
            "facts": statistics.evidence(),
            "donor": dict(donor.receipt),
            "contribution_cap_gbp": float(cap),
            **receipt,
        }
        return result

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UK_COMPANY_CARS_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_receipt is None:
            return {}
        return {"evidence": dict(self.last_receipt)}


__all__ = [
    "UK_COMPANY_CARS_INPUT_COLUMNS",
    "UK_COMPANY_CARS_MASS_CONSERVATION_REASON",
    "UK_COMPANY_CARS_NONNEGATIVE_OUTPUT_COLUMNS",
    "UK_COMPANY_CARS_OUTPUT_COLUMNS",
    "UK_COMPANY_CARS_REWRITES",
    "UK_COMPANY_CARS_STAGE_NAME",
    "UK_COMPANY_CAR_FACT_FENCE",
    "CompanyCarsError",
    "CompanyCarsSpec",
    "SPICarveOut",
    "UKCompanyCarsStageTransform",
    "WASCompanyCarColumns",
    "WASCompanyCarDonor",
    "assign_fuel_types",
    "carve_spi_benefits",
    "clean_was_company_car_donor",
    "draw_co2_emissions",
    "draw_list_prices",
    "holder_table",
    "impute_company_cars",
    "refresh_uc_gainful_self_employment",
]
