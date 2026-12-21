"""Local-bus travel imputed onto the UK spine from the National Travel Survey.

The ``nts_bus_travel`` stage (microcosm#930) reads the NTS microdata (UKDS
SN 5340, End User Licence: Household, Individual and Trip tables linked by
``HouseholdID`` and ``IndividualID``; England residents only since 2013) and
imputes, per person of the FRS spine, the interview frequency-of-use band for
local buses, the annual local-bus trips that band carries in the diary, split
into the two published series (bus in London, other local bus), and the
statutory concessionary-travel eligibility of the person's area. It replaces
the take-up style incidence draw of microcosm#890 (published shares only) with
a conditional model (region, age band, sex, cars, household size, income band)
fitted on the survey, so that the lcfs stage can price journeys at a published
yield instead of raking fares to the receipts it is calibrated to.

Why the band, not the diary count: a seven-day diary annualised per person is
zero for about three quarters of people and a multiple of 52 for the rest,
right in aggregate and wrong in distribution. The interview band (the variable
behind DfT table NTS0313) carries incidence and level; the diary supplies the
mean annual trips per person in each band and residence group (London / rest
of England), weighted by W5 x JJXSC (short walks grossed) over W2 persons and
annualised by 52.14. A stage that declares no band variable uses the published
NTS0313 / NTS0621 shares (the #890 draw) and scales declared band midpoints to
the published trip rate; the receipt says which path ran. A declared band
variable the individual table lacks is refused, like any declared column.
Each tab is read for its declared columns only (:meth:`NTSColumns.tab_columns`):
the trip and stage tabs are about 1 GB each.

Every publisher value the stage checks itself against comes from vendored
Chronicle rows (``nts_trip_rates.json``, ``nts_bus_use_frequency.json``,
``nts_car_availability.json``); nothing derived from the licensed rows is
committed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import FitWeightRecord
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime.bus_use_incidence import (
    assign_bus_use_incidence,
    nts_band_shares,
)
from microcosm.build.uk_runtime.frs_spine import read_pinned_tab
from microcosm.build.uk_runtime.geographic_clones import geographic_clone_count
from microcosm.build.uk_runtime.household_income import (
    UK_HBAI_GROSS_INCOME_VARIABLES,
    hbai_gross_income,
)
from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows
from microcosm.build.uk_runtime.national_frame import (
    uk_household_mass_conservation_receipt,
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.qrf_gates import (
    UK_DEFAULT_GATE_CALIBRATION,
    UK_GATE_OUTCOMES_EVIDENCE,
    declared_gate_calibration,
    gate_outcomes,
)
from microcosm.build.uk_runtime.receipt_counts import UK_DISCLOSURE_FLOOR, UK_WITHHELD
from microcosm.build.uk_runtime.support_clip import (
    UKSupportClipReceipt,
    support_clip_to_donor_with_receipt,
)
from microcosm.frame import Frame
from microcosm.frame.rules import assert_rules_engine_country

UK_NTS_BUS_TRAVEL_STAGE_NAME = "nts_bus_travel"
#: The household-mass receipt this stage records (the manifest's
#: ``record_mass_conservation_receipt`` operation repeats it): the terminal
#: family gate requires exactly this reason on a valid mass-conserving record.
UK_NTS_BUS_TRAVEL_MASS_CONSERVATION_REASON = (
    "NTS bus-travel imputation on the source spine: household weights pass "
    "through unchanged and total household mass is conserved."
)
UK_NTS_HOUSEHOLD_TAB_ROLE = "nts_household_tab"
UK_NTS_INDIVIDUAL_TAB_ROLE = "nts_individual_tab"
UK_NTS_TRIP_TAB_ROLE = "nts_trip_tab"
UK_NTS_STAGE_TAB_ROLE = "nts_stage_tab"
UK_NTS_TICKET_TAB_ROLE = "nts_ticket_tab"

CLEAN_NTS_TRAVEL_TABLES_KIND = "clean_nts_travel_tables"
IMPUTE_BUS_USE_BAND_KIND = "impute_bus_use_band"
ASSIGN_TRIPS_FROM_BAND_MEANS_KIND = "assign_trips_from_band_means"
ASSIGN_BUS_PASS_ELIGIBILITY_KIND = "assign_bus_pass_eligibility"

BUS_IN_LONDON = "bus_in_london"
OTHER_LOCAL_BUS = "other_local_bus"
SERIES: tuple[str, str] = (BUS_IN_LONDON, OTHER_LOCAL_BUS)
SERIES_TRIP_COLUMNS: Mapping[str, str] = {
    BUS_IN_LONDON: "bus_in_london_trips",
    OTHER_LOCAL_BUS: "other_local_bus_trips",
}
SERIES_TRIP_RATE_CONCEPTS: Mapping[str, str] = {
    BUS_IN_LONDON: "dft.bus_in_london_trips_per_person",
    OTHER_LOCAL_BUS: "dft.other_local_bus_trips_per_person",
}

BAND_COLUMN = "local_bus_use_band"
TRIPS_COLUMN = "local_bus_trips"
ELIGIBLE_COLUMN = "bus_pass_eligible"
HOUSEHOLD_TRIPS_COLUMN = "household_local_bus_trips"
#: Share of a person's fare-paying boardings paid at the point of use (a
#: single, return or day fare bought for the journey) rather than covered by a
#: season ticket or non-concessionary pass: the boardings a per-journey fare
#: cap binds on (microcosm#930 C13, from the NTS stage and ticket tables).
SINGLE_FARE_SHARE_COLUMN = "local_bus_single_fare_share"
UK_NTS_PERSON_OUTPUT_COLUMNS: tuple[str, ...] = (
    BAND_COLUMN,
    SERIES_TRIP_COLUMNS[BUS_IN_LONDON],
    SERIES_TRIP_COLUMNS[OTHER_LOCAL_BUS],
    TRIPS_COLUMN,
    ELIGIBLE_COLUMN,
    SINGLE_FARE_SHARE_COLUMN,
)
#: Boarding payment classes read from the stage and ticket tables.
BOARDING_FARE_PAID = "fare_paid"
BOARDING_PASS = "season_or_pass"
BOARDING_CONCESSIONARY = "concessionary_pass"
BOARDING_FREE = "free_no_ticket"
BOARDING_UNKNOWN = "unknown"
BOARDING_CLASSES: tuple[str, ...] = (
    BOARDING_FARE_PAID,
    BOARDING_PASS,
    BOARDING_CONCESSIONARY,
    BOARDING_FREE,
    BOARDING_UNKNOWN,
)


def boarding_class_column(series: str, boarding_class: str) -> str:
    """The donor column holding a person's annual weighted boardings of a class."""

    return f"{boarding_class}_boardings_{series}"


UK_NTS_HOUSEHOLD_OUTPUT_COLUMNS: tuple[str, ...] = (HOUSEHOLD_TRIPS_COLUMN,)
UK_NTS_BUS_TRAVEL_OUTPUT_COLUMNS: tuple[str, ...] = (
    *UK_NTS_PERSON_OUTPUT_COLUMNS,
    *UK_NTS_HOUSEHOLD_OUTPUT_COLUMNS,
)
#: The columns the person-level support clip covers (band and trips).
UK_NTS_SUPPORT_CLIP_COLUMNS: tuple[str, ...] = (
    BAND_COLUMN,
    SERIES_TRIP_COLUMNS[BUS_IN_LONDON],
    SERIES_TRIP_COLUMNS[OTHER_LOCAL_BUS],
    TRIPS_COLUMN,
    SINGLE_FARE_SHARE_COLUMN,
)
#: Vendored resources the stage reads (the register's consumer truthfulness).
UK_NTS_TRIP_RATES_RESOURCE = "nts_trip_rates.json"
UK_NTS_CAR_AVAILABILITY_RESOURCE = "nts_car_availability.json"
UK_NTS_BUS_USE_FREQUENCY_RESOURCE = "nts_bus_use_frequency.json"
UK_NTS_BUS_TRAVEL_VENDORED_RESOURCES: frozenset[str] = frozenset(
    {
        UK_NTS_TRIP_RATES_RESOURCE,
        UK_NTS_CAR_AVAILABILITY_RESOURCE,
        UK_NTS_BUS_USE_FREQUENCY_RESOURCE,
    }
)

#: Ordinal bands, 0 = the non-user band. Higher is more frequent. Ids match the
#: NTS0313 band ids declared on the incidence resource so the fact checks join
#: on the same vocabulary.
BAND_IDS: tuple[str, ...] = (
    "less_than_once_a_year_or_never",
    "once_or_twice_a_year",
    "less_than_monthly_more_than_twice_a_year",
    "once_or_twice_a_month",
    "less_than_weekly_more_than_twice_a_month",
    "once_or_twice_a_week",
    "three_or_more_times_a_week",
)
NON_USER_BAND = 0
MAX_BAND = len(BAND_IDS) - 1
BAND_SALT_QUANTILE = "nts_bus_use_band_quantile"
#: How the declared trip weight relates to the household weight: ``trip_only``
#: is a within-household factor (multiply by it), ``household_and_trip`` is the
#: NTS W5 trip weight that already carries the diary household weight W2, so a
#: person's counted trips are divided by W2 before the W2-weighted mean (the
#: user guide's 52.14 x sum(JJXSC x W5) / sum(W2)).
TRIP_WEIGHT_TRIP_ONLY = "trip_only"
TRIP_WEIGHT_HOUSEHOLD_AND_TRIP = "household_and_trip"
TRIP_WEIGHT_BASES: frozenset[str] = frozenset(
    {TRIP_WEIGHT_TRIP_ONLY, TRIP_WEIGHT_HOUSEHOLD_AND_TRIP}
)
BAND_SALT_SIGN = "nts_bus_use_band_sign"
WEEKS_IN_YEAR = 52.14
LONDON_GROUP = "london"
REST_OF_ENGLAND_GROUP = "rest_of_england"
RESIDENCE_GROUPS: tuple[str, str] = (LONDON_GROUP, REST_OF_ENGLAND_GROUP)
FREQUENCY_SOURCE_INTERVIEW = "interview_band"
FREQUENCY_SOURCE_PUBLISHED_SHARES = "published_shares"
#: The disclosure floor of the fare-mix receipt lines (UK Data Service End User
#: Licence CD137 clause 8 and CD171 section 5.2.1; the build's floor of three
#: cases, ``receipt_counts.UK_DISCLOSURE_FLOOR``): a line, and its complement,
#: must rest on at least this many unweighted boardings and this many distinct
#: households, because one respondent makes many boardings; otherwise it reads
#: ``"<3"``.
UK_NTS_RECEIPT_MINIMUM_BOARDINGS = UK_DISCLOSURE_FLOOR
UK_NTS_RECEIPT_MINIMUM_HOUSEHOLDS = UK_DISCLOSURE_FLOOR
UK_NTS_RECEIPT_SUPPRESSED = UK_WITHHELD


class NTSBusTravelError(ValueError):
    """Raised when the NTS tabs or the declaration do not carry what the stage needs."""


# --------------------------------------------------------------------------
# Declaration readers
# --------------------------------------------------------------------------


def _artifact(stage: SourceStageSpec, role: str) -> Mapping[str, Any]:
    for artifact in stage.artifacts:
        if artifact.get("role") == role:
            return artifact
    raise NTSBusTravelError(f"{stage.stage} declares no {role!r} artifact.")


def _operation(stage: SourceStageSpec, kind: str) -> Mapping[str, Any]:
    for operation in stage.operations:
        if operation.kind == kind:
            return dict(operation.parameters)
    raise NTSBusTravelError(f"{stage.stage} declares no {kind!r} operation.")


def _optional_operation(stage: SourceStageSpec, kind: str) -> Mapping[str, Any] | None:
    for operation in stage.operations:
        if operation.kind == kind:
            return dict(operation.parameters)
    return None


@dataclass(frozen=True)
class NTSColumns:
    """The declared NTS column names and codes (one place to correct the codebook)."""

    household_id: str
    individual_id: str
    trip_id: str
    survey_year: str
    region: str
    income_band: str
    cars: str
    household_size: str
    household_weight: str
    age_band: str
    sex: str
    frequency: str | None
    main_mode: str
    trip_weight: str
    short_walk_multiplier: str
    stage_id: str
    stage_trip_id: str
    stage_individual_id: str
    stage_ticket_id: str
    stage_mode: str
    stage_boardings: str
    stage_fare_cost: str
    ticket_id: str
    ticket_special: str
    concessionary_ticket_codes: frozenset[int]
    region_codes: Mapping[int, str]
    london_region_code: int
    income_band_codes: Mapping[int, int]
    age_band_edges: tuple[int, ...]
    age_band_codes: Mapping[int, int]
    trip_weight_basis: str
    female_code: int
    mode_codes: Mapping[str, int]
    frequency_codes: Mapping[int, int]
    survey_years: tuple[int, ...]

    def tab_columns(self, role: str) -> tuple[str, ...]:
        """The declared columns the cleaning reads from the tab of ``role``.

        The individual tab's include the frequency column when one is declared.
        """

        by_role = {
            UK_NTS_HOUSEHOLD_TAB_ROLE: (
                self.household_id,
                self.survey_year,
                self.region,
                self.income_band,
                self.cars,
                self.household_size,
                self.household_weight,
            ),
            UK_NTS_INDIVIDUAL_TAB_ROLE: (
                self.individual_id,
                self.household_id,
                self.age_band,
                self.sex,
                *(() if self.frequency is None else (self.frequency,)),
            ),
            UK_NTS_TRIP_TAB_ROLE: (
                self.trip_id,
                self.individual_id,
                self.main_mode,
                self.trip_weight,
                self.short_walk_multiplier,
            ),
            UK_NTS_STAGE_TAB_ROLE: (
                self.stage_id,
                self.stage_trip_id,
                self.stage_individual_id,
                self.stage_ticket_id,
                self.stage_mode,
                self.stage_boardings,
                self.stage_fare_cost,
            ),
            UK_NTS_TICKET_TAB_ROLE: (self.ticket_id, self.ticket_special),
        }
        if role not in by_role:
            raise NTSBusTravelError(
                f"{UK_NTS_BUS_TRAVEL_STAGE_NAME} declares no columns for {role!r}."
            )
        return tuple(dict.fromkeys(by_role[role]))

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any]) -> NTSColumns:
        columns = _mapping(parameters.get("columns"), "derive.columns")
        codes = _mapping(parameters.get("codes"), "derive.codes")
        required = (
            "household_id",
            "individual_id",
            "trip_id",
            "survey_year",
            "region",
            "income_band",
            "cars",
            "household_size",
            "household_weight",
            "age_band",
            "sex",
            "main_mode",
            "trip_weight",
            "short_walk_multiplier",
            "stage_id",
            "stage_trip_id",
            "stage_individual_id",
            "stage_ticket_id",
            "stage_mode",
            "stage_boardings",
            "stage_fare_cost",
            "ticket_id",
            "ticket_special",
        )
        missing = [name for name in required if not isinstance(columns.get(name), str)]
        if missing:
            raise NTSBusTravelError(f"derive.columns lacks {missing}.")
        frequency = columns.get("frequency")
        if frequency is not None and not isinstance(frequency, str):
            raise NTSBusTravelError(
                "derive.columns.frequency must be a string or absent."
            )
        region_codes = {
            int(code): str(name)
            for code, name in _mapping(codes.get("region"), "codes.region").items()
        }
        london = [code for code, name in region_codes.items() if name == "LONDON"]
        if len(london) != 1:
            raise NTSBusTravelError("codes.region must map exactly one code to LONDON.")
        income_codes = {
            int(code): int(band)
            for code, band in _mapping(
                codes.get("income_band"), "codes.income_band"
            ).items()
        }
        if sorted(set(income_codes.values())) != [1, 2, 3]:
            raise NTSBusTravelError(
                "codes.income_band must map onto the bands 1, 2, 3."
            )
        edges = tuple(int(e) for e in parameters.get("age_band_edges", ()))
        if len(edges) < 2 or list(edges) != sorted(edges) or edges[0] != 0:
            raise NTSBusTravelError(
                "age_band_edges must be an ascending list of lower bounds starting at 0."
            )
        age_band_codes = {
            int(code): int(lower)
            for code, lower in _mapping(codes.get("age_band"), "codes.age_band").items()
        }
        if not age_band_codes or min(age_band_codes.values()) != 0:
            raise NTSBusTravelError(
                "codes.age_band must map every NTS age-band code to the band's "
                "lower age in years, the youngest band to 0."
            )
        trip_weight_basis = str(
            parameters.get("trip_weight_basis", TRIP_WEIGHT_TRIP_ONLY)
        )
        if trip_weight_basis not in TRIP_WEIGHT_BASES:
            raise NTSBusTravelError(
                f"trip_weight_basis must be one of {sorted(TRIP_WEIGHT_BASES)}, "
                f"got {trip_weight_basis!r}."
            )
        mode_codes = {
            str(series): int(code)
            for series, code in _mapping(
                codes.get("main_mode"), "codes.main_mode"
            ).items()
        }
        if set(mode_codes) != set(SERIES):
            raise NTSBusTravelError(
                f"codes.main_mode must name exactly the series {list(SERIES)}."
            )
        concessionary_ticket_codes = frozenset(
            int(code) for code in codes.get("concessionary_ticket", ())
        )
        if not concessionary_ticket_codes:
            raise NTSBusTravelError(
                "codes.concessionary_ticket must list the ticket-table codes of the "
                "concessionary passes."
            )
        frequency_codes = {
            int(code): int(band)
            for code, band in _mapping(
                codes.get("frequency", {}), "codes.frequency"
            ).items()
        }
        if frequency is not None:
            if sorted(set(frequency_codes.values())) != list(range(len(BAND_IDS))):
                raise NTSBusTravelError(
                    "codes.frequency must map the interview codes onto every band "
                    f"ordinal 0..{MAX_BAND}."
                )
        years = tuple(int(y) for y in parameters.get("survey_years", ()))
        if not years:
            raise NTSBusTravelError("derive.survey_years must name at least one year.")
        return cls(
            household_id=columns["household_id"].lower(),
            individual_id=columns["individual_id"].lower(),
            trip_id=columns["trip_id"].lower(),
            survey_year=columns["survey_year"].lower(),
            region=columns["region"].lower(),
            income_band=columns["income_band"].lower(),
            cars=columns["cars"].lower(),
            household_size=columns["household_size"].lower(),
            household_weight=columns["household_weight"].lower(),
            age_band=columns["age_band"].lower(),
            sex=columns["sex"].lower(),
            frequency=None if frequency is None else frequency.lower(),
            main_mode=columns["main_mode"].lower(),
            trip_weight=columns["trip_weight"].lower(),
            short_walk_multiplier=columns["short_walk_multiplier"].lower(),
            stage_id=columns["stage_id"].lower(),
            stage_trip_id=columns["stage_trip_id"].lower(),
            stage_individual_id=columns["stage_individual_id"].lower(),
            stage_ticket_id=columns["stage_ticket_id"].lower(),
            stage_mode=columns["stage_mode"].lower(),
            stage_boardings=columns["stage_boardings"].lower(),
            stage_fare_cost=columns["stage_fare_cost"].lower(),
            ticket_id=columns["ticket_id"].lower(),
            ticket_special=columns["ticket_special"].lower(),
            concessionary_ticket_codes=concessionary_ticket_codes,
            region_codes=region_codes,
            london_region_code=int(london[0]),
            income_band_codes=income_codes,
            age_band_edges=edges,
            age_band_codes=age_band_codes,
            trip_weight_basis=trip_weight_basis,
            female_code=int(codes.get("female", 2)),
            mode_codes=mode_codes,
            frequency_codes=frequency_codes,
            survey_years=years,
        )


@dataclass(frozen=True)
class FareCapRegime:
    """The declared fare-cap regime of the donor's survey years (microcosm#1331).

    England's per-journey cap outside London (``cap_fare``) covers the whole of
    each of ``cap_years`` (an NTS survey year is a calendar year) and none of
    ``pre_cap_years``. The single-fare share is read on the cap years, because
    most of the base year sits under the same cap: nine months of FRS 2024-25
    under England's £2 cap, the last three under the £3 cap, which no survey
    year of the extract observes. The pre-cap years show the uncapped fare
    mix. A fare paid within ``cap_tolerance`` of the cap pays the cap.
    """

    cap_fare: float
    cap_years: tuple[int, ...]
    pre_cap_years: tuple[int, ...]
    cap_tolerance: float

    @classmethod
    def from_parameters(
        cls, parameters: Mapping[str, Any], *, survey_years: Sequence[int]
    ) -> FareCapRegime:
        regime = _mapping(parameters.get("fare_cap_regime"), "derive.fare_cap_regime")
        declared = {int(year) for year in survey_years}
        cap_years = tuple(int(year) for year in regime.get("cap_years", ()))
        pre_cap_years = tuple(int(year) for year in regime.get("pre_cap_years", ()))
        if not cap_years or not set(cap_years) <= declared:
            raise NTSBusTravelError(
                "derive.fare_cap_regime.cap_years must name declared survey years "
                f"{sorted(declared)}."
            )
        if not set(pre_cap_years) <= declared or set(pre_cap_years) & set(cap_years):
            raise NTSBusTravelError(
                "derive.fare_cap_regime.pre_cap_years must be declared survey years "
                "outside the cap years."
            )
        cap_fare = float(regime.get("cap_fare", 0.0))
        cap_tolerance = float(regime.get("cap_tolerance", 0.0))
        if not cap_fare > 0.0 or not 0.0 <= cap_tolerance < cap_fare:
            raise NTSBusTravelError(
                "derive.fare_cap_regime needs a positive cap_fare and a "
                "cap_tolerance from 0 up to below it."
            )
        return cls(
            cap_fare=cap_fare,
            cap_years=cap_years,
            pre_cap_years=pre_cap_years,
            cap_tolerance=cap_tolerance,
        )


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise NTSBusTravelError(f"{label} must be a mapping.")
    return value


# --------------------------------------------------------------------------
# Donor cleaning
# --------------------------------------------------------------------------


def _lower(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    out.columns = [str(c).lower() for c in out.columns]
    return out


def _require(table: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise NTSBusTravelError(
            f"NTS {label} table lacks the declared columns {missing}; correct the "
            "stage's derive.columns against the deposited lookup tables."
        )


def age_band_ordinal(
    ages: Sequence[float] | np.ndarray, edges: Sequence[int]
) -> np.ndarray:
    """The declared age band (0-based ordinal) of each age."""

    values = np.asarray(ages, dtype=float)
    bounds = np.asarray(edges[1:], dtype=float)
    return np.searchsorted(bounds, values, side="right").astype(np.int64)


@dataclass(frozen=True)
class NTSDonor:
    """The cleaned NTS person donor and its diary trips."""

    person: pd.DataFrame
    frequency_source: str
    receipt: dict[str, Any]


def clean_nts_travel_tables(
    household: pd.DataFrame,
    individual: pd.DataFrame,
    trip: pd.DataFrame,
    stage: pd.DataFrame | None = None,
    ticket: pd.DataFrame | None = None,
    *,
    columns: NTSColumns,
    cars_clip: tuple[int, int] = (0, 5),
    fare_cap: FareCapRegime | None = None,
) -> NTSDonor:
    """One row per NTS individual of the declared survey years, with predictors.

    Columns: ``region`` (FRS region name via the declared GOR codes),
    ``residence_group`` (``london`` / ``rest_of_england``), ``age_band``
    (declared ordinal), ``is_female``, ``num_vehicles`` (clipped), ``household_size``,
    ``income_band`` (1..3), ``weight`` (W2, the diary household weight), the
    interview ``local_bus_use_band`` when the stage declares its column, and the
    annual diary trips per series (52.14 x sum of trip weight x short-walk
    multiplier over the person's trips whose main mode is that series). With the
    stage and ticket tables, also the person's annual weighted bus boardings by
    payment class per series: paid at the point of use (no ticket record and a
    positive boarding cost), a non-concessionary season ticket or pass, a
    concessionary pass (the declared ticket codes), free with no ticket, or
    unknown (no cost recorded); the share of fare-paying boardings paid at the
    point of use is the single-fare share a per-journey cap binds on. With
    ``fare_cap`` the ticket receipt also carries the fare-mix lines of
    England outside London before and under the cap.
    """

    hh = _lower(household)
    ind = _lower(individual)
    tr = _lower(trip)
    _require(
        hh,
        (
            columns.household_id,
            columns.survey_year,
            columns.region,
            columns.income_band,
            columns.cars,
            columns.household_size,
            columns.household_weight,
        ),
        "household",
    )
    _require(
        ind,
        (
            columns.individual_id,
            columns.household_id,
            columns.age_band,
            columns.sex,
            *(() if columns.frequency is None else (columns.frequency,)),
        ),
        "individual",
    )
    _require(
        tr,
        (
            columns.trip_id,
            columns.individual_id,
            columns.main_mode,
            columns.trip_weight,
            columns.short_walk_multiplier,
        ),
        "trip",
    )
    years = pd.to_numeric(hh[columns.survey_year], errors="coerce")
    hh = hh.loc[years.isin(columns.survey_years)].copy()
    if hh.empty:
        raise NTSBusTravelError(
            f"NTS household table has no rows for survey years {columns.survey_years}."
        )
    weight = pd.to_numeric(hh[columns.household_weight], errors="coerce")
    households_zero_weight = int((~(weight.notna() & (weight > 0))).sum())
    hh = hh.loc[weight.notna() & (weight > 0)].copy()
    region_code = pd.to_numeric(hh[columns.region], errors="coerce")
    region = region_code.map(columns.region_codes)
    unmapped = int(region.isna().sum())
    hh = hh.loc[region.notna()].copy()
    hh["region"] = region.loc[hh.index].astype(str)
    hh["residence_group"] = np.where(
        pd.to_numeric(hh[columns.region], errors="coerce")
        == columns.london_region_code,
        LONDON_GROUP,
        REST_OF_ENGLAND_GROUP,
    )
    income_code = pd.to_numeric(hh[columns.income_band], errors="coerce")
    income = income_code.map(columns.income_band_codes)
    income_missing = int(income.isna().sum())
    hh = hh.loc[income.notna()].copy()
    hh["income_band"] = income.loc[hh.index].astype(np.int64)
    cars = pd.to_numeric(hh[columns.cars], errors="coerce").fillna(0.0)
    hh["num_vehicles"] = cars.clip(lower=cars_clip[0], upper=cars_clip[1]).astype(
        np.int64
    )
    hh["household_size"] = (
        pd.to_numeric(hh[columns.household_size], errors="coerce")
        .fillna(1.0)
        .clip(lower=1.0)
    ).astype(np.int64)
    hh["weight"] = pd.to_numeric(hh[columns.household_weight], errors="coerce").astype(
        float
    )
    hh_keep = hh[
        [
            columns.household_id,
            columns.survey_year,
            "region",
            "residence_group",
            "income_band",
            "num_vehicles",
            "household_size",
            "weight",
        ]
    ].rename(columns={columns.survey_year: "survey_year"})
    person = ind[
        [columns.individual_id, columns.household_id, columns.age_band, columns.sex]
    ]
    person = person.merge(hh_keep, on=columns.household_id, how="inner")
    age_code = pd.to_numeric(person[columns.age_band], errors="coerce")
    # The NTS band code maps to the band's lower age through the declared
    # codebook; the declared edges then band donor and recipient alike.
    age_lower = age_code.map(columns.age_band_codes)
    persons_unmapped_age = int(age_lower.isna().sum())
    person = person.loc[age_lower.notna()].copy()
    person["age_lower"] = age_lower.loc[person.index].astype(float)
    person["age_band"] = age_band_ordinal(
        person["age_lower"].to_numpy(), columns.age_band_edges
    )
    sex = pd.to_numeric(person[columns.sex], errors="coerce")
    person["is_female"] = (sex == columns.female_code).astype(np.int64)
    frequency_source = FREQUENCY_SOURCE_PUBLISHED_SHARES
    persons_unmapped_frequency = 0
    if columns.frequency is not None:
        freq = pd.to_numeric(
            ind.set_index(columns.individual_id)[columns.frequency], errors="coerce"
        )
        band = person[columns.individual_id].map(freq).map(columns.frequency_codes)
        known = band.notna()
        persons_unmapped_frequency = int((~known).sum())
        person = person.loc[known].copy()
        person[BAND_COLUMN] = band.loc[person.index].astype(np.int64)
        frequency_source = FREQUENCY_SOURCE_INTERVIEW
    # Diary trips per person per series, annualised.
    tr = tr.loc[tr[columns.individual_id].isin(person[columns.individual_id])].copy()
    mode = pd.to_numeric(tr[columns.main_mode], errors="coerce")
    trip_weight = pd.to_numeric(tr[columns.trip_weight], errors="coerce").fillna(0.0)
    multiplier = pd.to_numeric(
        tr[columns.short_walk_multiplier], errors="coerce"
    ).fillna(0.0)
    counted = trip_weight * multiplier
    if columns.trip_weight_basis == TRIP_WEIGHT_HOUSEHOLD_AND_TRIP:
        # W5 carries W2: divide it out so the W2-weighted person mean below
        # reproduces the publisher's sum(JJXSC x W5) / sum(W2).
        household_weight = tr[columns.individual_id].map(
            person.set_index(columns.individual_id)["weight"]
        )
        counted = counted / household_weight.to_numpy(dtype=float)
    for series in SERIES:
        code = columns.mode_codes[series]
        per_person = (
            counted.where(mode == code, 0.0).groupby(tr[columns.individual_id]).sum()
        )
        person[SERIES_TRIP_COLUMNS[series]] = (
            person[columns.individual_id]
            .map(per_person)
            .fillna(0.0)
            .to_numpy(dtype=float)
            * WEEKS_IN_YEAR
        )
    person[TRIPS_COLUMN] = (
        person[SERIES_TRIP_COLUMNS[BUS_IN_LONDON]]
        + person[SERIES_TRIP_COLUMNS[OTHER_LOCAL_BUS]]
    )
    ticket_receipt: dict[str, Any] | None = None
    if stage is not None and ticket is not None:
        # Each bus stage is a boarding (NumBoardings counts the vehicles); it
        # inherits its trip's weight and is classed by how it was paid for.
        stg = _lower(stage)
        tkt = _lower(ticket)
        _require(
            stg,
            (
                columns.stage_id,
                columns.stage_trip_id,
                columns.stage_individual_id,
                columns.stage_ticket_id,
                columns.stage_mode,
                columns.stage_boardings,
                columns.stage_fare_cost,
            ),
            "stage",
        )
        _require(tkt, (columns.ticket_id, columns.ticket_special), "ticket")
        stg = stg.loc[
            stg[columns.stage_individual_id].isin(person[columns.individual_id])
        ].copy()
        stage_mode = pd.to_numeric(stg[columns.stage_mode], errors="coerce")
        series_codes = {code: series for series, code in columns.mode_codes.items()}
        stg = stg.loc[stage_mode.isin(list(series_codes))].copy()
        stg["series"] = pd.to_numeric(stg[columns.stage_mode], errors="coerce").map(
            series_codes
        )
        trip_factor = pd.to_numeric(tr[columns.trip_weight], errors="coerce").fillna(
            0.0
        ) * pd.to_numeric(tr[columns.short_walk_multiplier], errors="coerce").fillna(
            0.0
        )
        if columns.trip_weight_basis == TRIP_WEIGHT_HOUSEHOLD_AND_TRIP:
            trip_factor = trip_factor / tr[columns.individual_id].map(
                person.set_index(columns.individual_id)["weight"]
            ).to_numpy(dtype=float)
        trip_factor.index = tr[columns.trip_id].to_numpy()
        stg["trip_factor"] = (
            stg[columns.stage_trip_id]
            .map(trip_factor)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        stg["boardings"] = pd.to_numeric(
            stg[columns.stage_boardings], errors="coerce"
        ).fillna(1.0)
        ticket_special = pd.to_numeric(
            tkt.set_index(columns.ticket_id)[columns.ticket_special], errors="coerce"
        )
        special = stg[columns.stage_ticket_id].map(ticket_special)
        has_ticket = pd.to_numeric(
            stg[columns.stage_ticket_id], errors="coerce"
        ).notna()
        fare = pd.to_numeric(stg[columns.stage_fare_cost], errors="coerce")
        concessionary = has_ticket & special.isin(
            list(columns.concessionary_ticket_codes)
        )
        stg["boarding_class"] = np.select(
            [
                concessionary.to_numpy(),
                (has_ticket & ~concessionary).to_numpy(),
                (~has_ticket & (fare > 0)).to_numpy(),
                (~has_ticket & (fare == 0)).to_numpy(),
            ],
            [BOARDING_CONCESSIONARY, BOARDING_PASS, BOARDING_FARE_PAID, BOARDING_FREE],
            BOARDING_UNKNOWN,
        )
        stg["weighted_boardings"] = stg["trip_factor"] * stg["boardings"]
        stg["fare_per_boarding"] = np.where(
            (stg["boarding_class"] == BOARDING_FARE_PAID) & (stg["boardings"] > 0),
            fare.to_numpy(dtype=float) / stg["boardings"].to_numpy(dtype=float),
            np.nan,
        )
        for series in SERIES:
            for boarding_class in BOARDING_CLASSES:
                cell = (stg["series"] == series) & (
                    stg["boarding_class"] == boarding_class
                )
                per_person = (
                    stg.loc[cell, "weighted_boardings"]
                    .groupby(stg.loc[cell, columns.stage_individual_id])
                    .sum()
                )
                person[boarding_class_column(series, boarding_class)] = (
                    person[columns.individual_id]
                    .map(per_person)
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                    * WEEKS_IN_YEAR
                )
        ticket_receipt = _ticket_receipt(
            stg, person, hh_keep, columns, fare_cap=fare_cap
        )
    person = person.rename(
        columns={
            columns.individual_id: "individual_id",
            columns.household_id: "household_id",
        }
    )
    keep = [
        "individual_id",
        "household_id",
        "survey_year",
        "region",
        "residence_group",
        "age_band",
        "age_lower",
        "is_female",
        "num_vehicles",
        "household_size",
        "income_band",
        "weight",
        SERIES_TRIP_COLUMNS[BUS_IN_LONDON],
        SERIES_TRIP_COLUMNS[OTHER_LOCAL_BUS],
        TRIPS_COLUMN,
    ]
    if ticket_receipt is not None:
        keep.extend(
            boarding_class_column(series, boarding_class)
            for series in SERIES
            for boarding_class in BOARDING_CLASSES
        )
    if frequency_source == FREQUENCY_SOURCE_INTERVIEW:
        keep.append(BAND_COLUMN)
    person = person[keep].reset_index(drop=True)
    if person.empty:
        raise NTSBusTravelError("NTS cleaning left no donor persons.")
    receipt = {
        "survey_years": list(columns.survey_years),
        "households": int(len(hh_keep)),
        "persons": int(len(person)),
        "weighted_persons": float(person["weight"].sum()),
        "households_unmapped_region": unmapped,
        "households_missing_income_band": income_missing,
        "households_zero_weight": households_zero_weight,
        "persons_unmapped_age": persons_unmapped_age,
        "persons_unmapped_frequency": persons_unmapped_frequency,
        "frequency_source": frequency_source,
        "frequency_column": columns.frequency,
        "trip_weight_column": columns.trip_weight,
        "trip_weight_basis": columns.trip_weight_basis,
        "annualisation_weeks": WEEKS_IN_YEAR,
        "trips_per_person": {
            series: float(np.average(person[column], weights=person["weight"]))
            for series, column in SERIES_TRIP_COLUMNS.items()
        },
        "ticket_tables_read": ticket_receipt is not None,
        "boarding_classes": ticket_receipt,
    }
    return NTSDonor(person=person, frequency_source=frequency_source, receipt=receipt)


def _ticket_receipt(
    stg: pd.DataFrame,
    person: pd.DataFrame,
    hh_keep: pd.DataFrame,
    columns: NTSColumns,
    *,
    fare_cap: FareCapRegime | None = None,
) -> dict[str, Any]:
    """Boarding payment classes, fares paid and boardings per trip on the diary.

    Weighted by the full trip weight (the diary household weight W2 times the
    within-household trip factor, W5 x JJXSC on the NTS basis), as the
    single-fare share is; by residence group and survey year, so the fare paid
    at the point of use can be read before and after a fare cap.
    Disclosure-safe aggregates only.
    """

    person_group = person.set_index(columns.individual_id)["residence_group"]
    person_year = person.set_index(columns.individual_id)["survey_year"]
    group = stg[columns.stage_individual_id].map(person_group).astype(str)
    year = pd.to_numeric(
        stg[columns.stage_individual_id].map(person_year), errors="coerce"
    )
    # The stage's trip factor has W2 divided out for the person sums the
    # W2-weighted shares read; a boarding-level aggregate multiplies it back,
    # or every diary household would count alike.
    household_weight = (
        stg[columns.stage_individual_id]
        .map(person.set_index(columns.individual_id)["weight"])
        .to_numpy(dtype=float)
    )
    w = stg["weighted_boardings"].to_numpy(dtype=float) * household_weight
    trip_weight = stg["trip_factor"].to_numpy(dtype=float) * household_weight
    out: dict[str, Any] = {"by_group_and_year": {}, "by_series": {}}
    for g in RESIDENCE_GROUPS:
        for y in sorted(int(v) for v in year.dropna().unique()):
            cell = (group == g) & (year == y)
            if w[cell].sum() <= 0:
                continue
            classes = {
                boarding_class: float(
                    w[cell & (stg["boarding_class"] == boarding_class)].sum()
                    / w[cell].sum()
                )
                for boarding_class in BOARDING_CLASSES
            }
            paid = cell & (stg["boarding_class"] == BOARDING_FARE_PAID)
            fares = stg.loc[paid, "fare_per_boarding"].to_numpy(dtype=float)
            fw = w[paid]
            ok = np.isfinite(fares) & (fw > 0)
            out["by_group_and_year"][f"{g}:{y}"] = {
                "boarding_class_shares": classes,
                "fare_paying_single_share": (
                    classes[BOARDING_FARE_PAID]
                    / (classes[BOARDING_FARE_PAID] + classes[BOARDING_PASS])
                    if classes[BOARDING_FARE_PAID] + classes[BOARDING_PASS] > 0
                    else None
                ),
                "mean_fare_paid_per_boarding": (
                    float(np.average(fares[ok], weights=fw[ok])) if ok.any() else None
                ),
                "median_fare_paid_per_boarding": (
                    float(np.median(fares[ok])) if ok.any() else None
                ),
                "boardings_unweighted": int(cell.sum()),
            }
    for series in SERIES:
        cell = stg["series"] == series
        paid = cell & (stg["boarding_class"] == BOARDING_FARE_PAID)
        passes = cell & (stg["boarding_class"] == BOARDING_PASS)
        out["by_series"][series] = {
            "single_share_of_fare_paying_boardings": (
                float(w[paid].sum() / (w[paid].sum() + w[passes].sum()))
                if w[paid].sum() + w[passes].sum() > 0
                else None
            ),
            "boardings_per_bus_trip": (
                float(
                    w[cell.to_numpy()].sum()
                    / pd.Series(trip_weight[cell.to_numpy()])
                    .groupby(stg.loc[cell, columns.stage_trip_id].to_numpy())
                    .first()
                    .sum()
                )
                if cell.any()
                else None
            ),
        }
    out["basis"] = (
        "bus stages of the diary sample, each stage a boarding weighted by its "
        "trip's full weight (W2 x the within-household trip factor); fare paid at the point of use = no ticket record and a "
        "positive boarding cost; season_or_pass = a non-concessionary ticket "
        "record; concessionary_pass = the declared concessionary ticket codes"
    )
    if fare_cap is not None:
        household = stg[columns.stage_individual_id].map(
            person.set_index(columns.individual_id)[columns.household_id]
        )
        out["fare_mix"] = _fare_mix_receipt(
            stg,
            group.to_numpy(),
            year.to_numpy(dtype=float),
            household.to_numpy(),
            w,
            fare_cap,
        )
    return out


def _fare_mix_receipt(
    stg: pd.DataFrame,
    group: np.ndarray,
    year: np.ndarray,
    household: np.ndarray,
    w: np.ndarray,
    fare_cap: FareCapRegime,
) -> dict[str, Any]:
    """Fare-mix lines for England outside London, before and under the cap (microcosm#1331).

    Point-of-use boardings only (singles, returns and day tickets bought for
    the journey), weighted as the boarding classes are. Before the cap: the
    share paid above the cap, by more than the tolerance, and their mean fare,
    at that year's prices. Under the cap: the share paid at the cap, within
    the tolerance. A line reads ``"<3"`` unless it and its complement each
    rest on ``UK_NTS_RECEIPT_MINIMUM_BOARDINGS`` unweighted boardings and
    ``UK_NTS_RECEIPT_MINIMUM_HOUSEHOLDS`` distinct households. Shares are
    rounded to two decimals and fares to the penny; no minimum, maximum or
    percentile is reported.
    """

    fare = stg["fare_per_boarding"].to_numpy(dtype=float)
    paid = (
        (group == REST_OF_ENGLAND_GROUP)
        & (stg["boarding_class"] == BOARDING_FARE_PAID).to_numpy()
        & np.isfinite(fare)
        & (w > 0)
    )

    def supported(mask: np.ndarray) -> bool:
        return (
            int(mask.sum()) >= UK_NTS_RECEIPT_MINIMUM_BOARDINGS
            and int(pd.Series(household[mask]).nunique())
            >= UK_NTS_RECEIPT_MINIMUM_HOUSEHOLDS
        )

    def share(base: np.ndarray, part: np.ndarray) -> float | str:
        if not (supported(part) and supported(base & ~part)):
            return UK_NTS_RECEIPT_SUPPRESSED
        return round(float(w[part].sum() / w[base].sum()), 2)

    def mean_fare(part: np.ndarray) -> float | str:
        if not supported(part):
            return UK_NTS_RECEIPT_SUPPRESSED
        return round(float(np.average(fare[part], weights=w[part])), 2)

    finite = np.where(np.isfinite(fare), fare, 0.0)
    above_cap = paid & (finite > fare_cap.cap_fare + fare_cap.cap_tolerance)
    at_cap = paid & (np.abs(finite - fare_cap.cap_fare) <= fare_cap.cap_tolerance)
    before_cap = {}
    for y in fare_cap.pre_cap_years:
        base = paid & (year == y)
        before_cap[str(y)] = {
            "share_above_cap": share(base, base & above_cap),
            "mean_fare_above_cap": mean_fare(base & above_cap),
        }
    under_cap = {}
    for y in fare_cap.cap_years:
        base = paid & (year == y)
        under_cap[str(y)] = {"share_at_cap": share(base, base & at_cap)}
    return {
        "residence_group": REST_OF_ENGLAND_GROUP,
        "cap_fare": fare_cap.cap_fare,
        "cap_tolerance": fare_cap.cap_tolerance,
        "before_cap": before_cap,
        "under_cap": under_cap,
        "minimum_cell": {
            "boardings": UK_NTS_RECEIPT_MINIMUM_BOARDINGS,
            "households": UK_NTS_RECEIPT_MINIMUM_HOUSEHOLDS,
        },
        "basis": (
            "point-of-use boardings (singles, returns and day tickets bought for "
            "the journey) of residents of England outside London; the fare is the "
            "price paid, so it is capped in the cap years and the uncapped mix "
            "shows before the cap only, at that year's prices (uprate by the "
            "BUS0415a index before comparing it with fares at other prices)"
        ),
    }


def nts_support_ranges(donor: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Per-column donor min/max of the support-clip columns (the E6 bounds input).

    The band range is the declared ordinal range; the trips are the cleaned
    donor persons' annual diary trips per series and in total.
    """

    ranges: dict[str, tuple[float, float]] = {
        BAND_COLUMN: (float(NON_USER_BAND), float(MAX_BAND)),
        SINGLE_FARE_SHARE_COLUMN: (0.0, 1.0),
    }
    for column in UK_NTS_SUPPORT_CLIP_COLUMNS:
        if column in (BAND_COLUMN, SINGLE_FARE_SHARE_COLUMN):
            continue
        values = donor[column].to_numpy(dtype=float)
        ranges[column] = (float(values.min()), float(values.max()))
    return ranges


# --------------------------------------------------------------------------
# Recipient predictors
# --------------------------------------------------------------------------

#: The engine variables the recipient's income band is built from: the HBAI
#: net income and the deductions that, added back, give gross cash income, the
#: concept of the NTS household income band (microcosm#1164; the engine's
#: ``household_gross_income`` adds capital gains and imputed NHS, education and
#: transport spending, which put a fifth of households a band too high).
UK_NTS_ENGINE_PREDICTORS: tuple[str, ...] = UK_HBAI_GROSS_INCOME_VARIABLES


def _enum_name(value: object) -> str:
    name = getattr(value, "name", None)
    return str(name if name is not None else value)


def recipient_predictors(
    frame: Frame,
    engine: object,
    *,
    columns: NTSColumns,
    income_band_edges: Sequence[float],
    region_remap: Mapping[str, str],
    cars_clip: tuple[int, int] = (0, 5),
) -> pd.DataFrame:
    """Person-grain predictors of the FRS spine in the donor's vocabulary."""

    person = frame.table("person")
    household = frame.table("household")
    for column in ("person_id", "person_household_id", "age", "gender"):
        if column not in person:
            raise NTSBusTravelError(f"recipient person table lacks {column!r}.")
    for column in ("household_id", "region", "num_vehicles"):
        if column not in household:
            raise NTSBusTravelError(
                f"recipient household table lacks {column!r}"
                + (" (the was_wealth draw)." if column == "num_vehicles" else ".")
            )
    materialized = engine.materialize(
        frame, UK_NTS_ENGINE_PREDICTORS, uk_time_period(frame)
    )
    by_household = household.set_index("household_id")
    hh_ids = person["person_household_id"].to_numpy()
    region = by_household["region"].map(_enum_name).reindex(hh_ids).to_numpy()
    if pd.isna(region).any():
        raise NTSBusTravelError(
            "every recipient person must map to a household region."
        )
    remapped = np.asarray(
        [region_remap.get(str(r), str(r)) for r in region], dtype=object
    )
    unknown = sorted(set(remapped) - set(columns.region_codes.values()))
    if unknown:
        raise NTSBusTravelError(
            f"recipient regions {unknown} are outside the donor's regions; declare a "
            "region_remap for them."
        )
    gross = hbai_gross_income(frame, engine, materialized)
    gross_by_household = (
        pd.Series(gross, index=by_household.index).reindex(hh_ids).to_numpy()
    )
    edges = np.asarray(list(income_band_edges), dtype=float)
    income_band = np.searchsorted(edges, gross_by_household, side="right") + 1
    sizes = person.groupby("person_household_id").size()
    cars = pd.to_numeric(by_household["num_vehicles"], errors="coerce").fillna(0.0)
    result = pd.DataFrame(
        {
            "person_id": person["person_id"].to_numpy(),
            "person_household_id": hh_ids,
            "region": remapped,
            "residence_region": region,
            "residence_group": np.where(
                region == "LONDON", LONDON_GROUP, REST_OF_ENGLAND_GROUP
            ),
            "age": pd.to_numeric(person["age"], errors="coerce").fillna(0.0).to_numpy(),
            "age_band": age_band_ordinal(
                pd.to_numeric(person["age"], errors="coerce").fillna(0.0).to_numpy(),
                columns.age_band_edges,
            ),
            "is_female": (
                person["gender"].map(_enum_name).str.upper().isin(("FEMALE", "F", "2"))
            )
            .astype(np.int64)
            .to_numpy(),
            "num_vehicles": cars.clip(lower=cars_clip[0], upper=cars_clip[1])
            .reindex(hh_ids)
            .astype(np.int64)
            .to_numpy(),
            "household_size": sizes.reindex(hh_ids).astype(np.int64).to_numpy(),
            "income_band": income_band.astype(np.int64),
            # Not a predictor: the income-quintile receipt reads it.
            "household_gross_income": np.asarray(gross_by_household, dtype=float),
        }
    )
    return result


# --------------------------------------------------------------------------
# Band imputation
# --------------------------------------------------------------------------

BAND_PREDICTORS: tuple[str, ...] = (
    "age_band",
    "is_female",
    "num_vehicles",
    "household_size",
    "income_band",
)


def _encode_pair(
    donor: pd.DataFrame, recipient: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    base = list(BAND_PREDICTORS) + ["region"]
    combined = pd.concat(
        [donor[base].reset_index(drop=True), recipient[base].reset_index(drop=True)],
        ignore_index=True,
    )
    encoded = pd.get_dummies(
        combined, columns=["region"], drop_first=False, dtype=float
    )
    encoded = encoded.reindex(sorted(encoded.columns), axis=1).astype(float)
    predictors = list(encoded.columns)
    donor_encoded = encoded.iloc[: len(donor)].copy().reset_index(drop=True)
    recipient_encoded = encoded.iloc[len(donor) :].copy().reset_index(drop=True)
    return donor_encoded, recipient_encoded, predictors


@dataclass(frozen=True)
class BandImputation:
    band: np.ndarray
    receipt: dict[str, Any]
    fit_weight_records: tuple[FitWeightRecord, ...]


def impute_bus_use_band(
    donor: pd.DataFrame,
    recipient: pd.DataFrame,
    *,
    seed: int,
    n_estimators: int,
    gate_calibration: str = UK_DEFAULT_GATE_CALIBRATION,
) -> BandImputation:
    """Draw each recipient person's interview band from a QRF fitted on the donor.

    The band is an ordinal with a zero-inflated positive regime (0 = non-user):
    the gate draws user / non-user, the positive forest the band among users,
    both from identity-keyed uniforms (``stable_identity_uniforms`` on the
    person id), so the draw is invariant to ordering and batching. Draws are
    rounded to the nearest band. A cross-fitted gate (``gate_calibration``)
    deals each NTS household's members to the same fold, and the receipt then
    names the gate's outcome.
    """

    from microcosm.fit.qrf import RegimeGatedQRF

    if BAND_COLUMN not in donor:
        raise NTSBusTravelError("the donor carries no interview band to fit.")
    groups = donor["household_id"].to_numpy() if "household_id" in donor else None
    if groups is None and gate_calibration != UK_DEFAULT_GATE_CALIBRATION:
        # Row folds would split a household's members between fold gates.
        raise NTSBusTravelError(
            "a cross-fitted gate deals each household to one fold, but the "
            "donor carries no household_id."
        )
    donor_encoded, recipient_encoded, predictors = _encode_pair(donor, recipient)
    train = donor_encoded.copy()
    train[BAND_COLUMN] = donor[BAND_COLUMN].to_numpy(dtype=float)
    train["weight"] = donor["weight"].to_numpy(dtype=float)
    model = RegimeGatedQRF(
        n_estimators=n_estimators, seed=seed, gate_calibration=gate_calibration
    )
    fitted = model.fit(
        train,
        predictors,
        [BAND_COLUMN],
        weights="weight",
        groups=groups,
    )
    ids = recipient["person_id"].to_numpy()
    quantiles = stable_identity_uniforms(ids, seed=seed, salt=BAND_SALT_QUANTILE)
    signs = stable_identity_uniforms(ids, seed=seed, salt=BAND_SALT_SIGN)
    drawn = fitted.predict_from_uniforms(
        recipient_encoded,
        quantiles={BAND_COLUMN: quantiles},
        sign_uniforms={BAND_COLUMN: signs},
    )[BAND_COLUMN].to_numpy(dtype=float)
    band = np.clip(np.rint(drawn), NON_USER_BAND, MAX_BAND).astype(np.int64)
    weights = donor["weight"].to_numpy(dtype=float)
    donor_shares = _band_shares(donor[BAND_COLUMN].to_numpy(), weights)
    receipt = {
        "method": "regime_gated_qrf",
        "regime": str(fitted.regimes().get(BAND_COLUMN, "")),
        "n_estimators": int(n_estimators),
        "seed": int(seed),
        "predictors": predictors,
        "quantile_salt": BAND_SALT_QUANTILE,
        "sign_salt": BAND_SALT_SIGN,
        "rounding": f"nearest band, clipped to 0..{MAX_BAND}",
        "donor_band_shares": donor_shares,
        "donor_persons": int(len(donor)),
        "recipient_persons": int(len(recipient)),
    }
    if gate_calibration != UK_DEFAULT_GATE_CALIBRATION:
        receipt["gate_calibration"] = gate_calibration
        receipt[UK_GATE_OUTCOMES_EVIDENCE] = gate_outcomes(
            UK_NTS_BUS_TRAVEL_STAGE_NAME, fitted
        )
    records = (
        FitWeightRecord(
            f"{UK_NTS_BUS_TRAVEL_STAGE_NAME}:{BAND_COLUMN}", fitted.weight_kind
        ),
    )
    return BandImputation(band=band, receipt=receipt, fit_weight_records=records)


def _band_shares(bands: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    total = float(weights.sum())
    out: dict[str, float] = {}
    for ordinal, band_id in enumerate(BAND_IDS):
        mask = bands == ordinal
        out[band_id] = float(weights[mask].sum() / total) if total > 0 else 0.0
    return out


def draw_band_from_published_shares(
    recipient: pd.DataFrame,
    *,
    stage: SourceStageSpec,
    household_weights: Mapping[object, float],
    seed: int,
) -> BandImputation:
    """The fallback: the #890 draw from the vendored NTS0313 / NTS0621 shares."""

    parameters = _operation(stage, IMPUTE_BUS_USE_BAND_KIND)
    fallback = _mapping(parameters.get("fallback"), "impute_bus_use_band.fallback")
    shares, shares_receipt = nts_band_shares(fallback)
    person = pd.DataFrame(
        {
            "person_id": recipient["person_id"].to_numpy(),
            "person_household_id": recipient["person_household_id"].to_numpy(),
            "age": recipient["age"].to_numpy(),
        }
    )
    household = pd.DataFrame(
        {"household_id": sorted(set(person["person_household_id"]))}
    )
    weights = np.asarray(
        [float(household_weights[h]) for h in household["household_id"]], dtype=float
    )
    result = assign_bus_use_incidence(
        person,
        household,
        household_weights=weights,
        shares=shares,
        seed=seed,
    )
    ordinal_by_id = {band_id: ordinal for ordinal, band_id in enumerate(BAND_IDS)}
    band = np.asarray(
        [ordinal_by_id[str(b)] for b in result.person_band], dtype=np.int64
    )
    receipt = {
        "method": "published_shares",
        **{k: v for k, v in result.receipt.items() if k != "person_band_shares"},
        "shares_receipt": shares_receipt,
        "person_band_shares": result.receipt.get("person_band_shares"),
    }
    return BandImputation(band=band, receipt=receipt, fit_weight_records=())


# --------------------------------------------------------------------------
# Trips from band means
# --------------------------------------------------------------------------


def single_fare_shares_from_donor(
    donor: pd.DataFrame,
    *,
    years: Sequence[int] | None = None,
) -> tuple[dict[str, dict[str, dict[int, float]]], dict[str, Any]]:
    """Share of fare-paying boardings paid at the point of use, per series, group and band.

    Weighted by the diary household weight over the cell's boardings.
    ``years`` keeps the donors of those survey years only: the stage passes
    the declared cap years, so the share a per-journey cap binds on is read
    under a cap, as most of the base year's is (microcosm#1331); ``None`` pools every
    donor year. A cell with no fare-paying boardings takes its group's
    all-band share, then the all-England share, receipted; a series with no
    fare-paying boardings at all is refused.
    """

    donor_years = pd.to_numeric(donor["survey_year"], errors="coerce")
    if years is not None:
        keep = donor_years.isin([int(year) for year in years]).to_numpy()
        donor = donor.loc[keep]
        donor_years = donor_years.loc[keep]
        if donor.empty:
            raise NTSBusTravelError(
                f"no donor persons in the single-fare share's survey years {list(years)}."
            )
    weights = donor["weight"].to_numpy(dtype=float)
    bands = donor[BAND_COLUMN].to_numpy() if BAND_COLUMN in donor else None
    groups = donor["residence_group"].to_numpy().astype(str)
    shares: dict[str, dict[str, dict[int, float]]] = {}
    fallbacks: list[dict[str, object]] = []
    overall: dict[str, float] = {}
    for series in SERIES:
        paid = donor[boarding_class_column(series, BOARDING_FARE_PAID)].to_numpy(
            dtype=float
        )
        passes = donor[boarding_class_column(series, BOARDING_PASS)].to_numpy(
            dtype=float
        )

        def share(
            mask: np.ndarray, paid: np.ndarray = paid, passes: np.ndarray = passes
        ) -> float | None:
            p = float(np.dot(paid[mask], weights[mask]))
            q = float(np.dot(passes[mask], weights[mask]))
            return p / (p + q) if p + q > 0 else None

        england = share(np.ones(len(donor), dtype=bool))
        if england is None:
            raise NTSBusTravelError(
                f"no fare-paying boardings on the {series} series in the donor."
            )
        overall[series] = england
        shares[series] = {}
        for group in RESIDENCE_GROUPS:
            in_group = groups == group
            group_share = share(in_group)
            shares[series][group] = {}
            for band in range(len(BAND_IDS)):
                cell = in_group & (bands == band) if bands is not None else in_group
                value = share(cell)
                if value is None:
                    value = group_share if group_share is not None else england
                    fallbacks.append({"series": series, "group": group, "band": band})
                shares[series][group][band] = float(value)
    receipt = {
        "source": "donor_diary_boarding_classes",
        "survey_years": sorted(int(year) for year in donor_years.dropna().unique()),
        "all_england_single_share": overall,
        "shares": {
            series: {
                group: {BAND_IDS[b]: v for b, v in by_band.items()}
                for group, by_band in by_group.items()
            }
            for series, by_group in shares.items()
        },
        "cells_filled_from_group_or_england": fallbacks,
    }
    return shares, receipt


#: How the non-user band's diary trips are carried (microcosm#1386, María's
#: option 1). The band ("less than once a year or never") holds about half of
#: all persons, and its diary mean of a few trips a year gave every one of
#: them fares, so counts of riders read about double. It carries no trips, and
#: each series' other bands in a residence group take its trips, scaled so the
#: group's mean trips per person on the donor stay as the diary gives them.
NON_USER_BAND_RULE = (
    "the non-user band carries no trips; each series' other bands in a "
    "residence group are scaled by the group's donor-weighted trips over the "
    "trips of its other bands, so the group's mean trips per person on the "
    "donor stay as the diary gives them"
)


def band_means_from_donor(
    donor: pd.DataFrame,
) -> tuple[dict[str, dict[str, dict[int, float]]], dict[str, Any]]:
    """Weighted mean annual trips per person by series, residence group and band.

    A (group, band) cell with no donor persons falls back to the band's
    all-England mean, receipted; a band with no persons at all is refused.
    The non-user band's trips go to the other bands (``NON_USER_BAND_RULE``).
    """

    if BAND_COLUMN not in donor:
        raise NTSBusTravelError("band means need the donor's interview band.")
    weights = donor["weight"].to_numpy(dtype=float)
    bands = donor[BAND_COLUMN].to_numpy()
    groups = donor["residence_group"].to_numpy().astype(str)
    means: dict[str, dict[str, dict[int, float]]] = {}
    fallbacks: list[dict[str, object]] = []
    for series, column in SERIES_TRIP_COLUMNS.items():
        values = donor[column].to_numpy(dtype=float)
        means[series] = {}
        for group in RESIDENCE_GROUPS:
            means[series][group] = {}
            for band in range(len(BAND_IDS)):
                in_band = bands == band
                if not in_band.any():
                    raise NTSBusTravelError(f"no donor person is in band {band}.")
                cell = in_band & (groups == group)
                if weights[cell].sum() > 0:
                    means[series][group][band] = float(
                        np.average(values[cell], weights=weights[cell])
                    )
                else:
                    means[series][group][band] = float(
                        np.average(values[in_band], weights=weights[in_band])
                    )
                    fallbacks.append({"series": series, "group": group, "band": band})
    factors = _move_non_user_band_trips(means, weights, bands, groups)
    receipt = {
        "source": "donor_diary_band_means",
        "annualisation_weeks": WEEKS_IN_YEAR,
        "non_user_band": {"rule": NON_USER_BAND_RULE, "other_band_factors": factors},
        "means": {
            series: {
                group: {BAND_IDS[b]: v for b, v in by_band.items()}
                for group, by_band in by_group.items()
            }
            for series, by_group in means.items()
        },
        "cells_filled_from_all_england": fallbacks,
    }
    return means, receipt


def _move_non_user_band_trips(
    means: dict[str, dict[str, dict[int, float]]],
    weights: np.ndarray,
    bands: np.ndarray,
    groups: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Zero the non-user band's means and scale the other bands to keep the
    donor's trips in each series and residence group; return the scales."""

    factors: dict[str, dict[str, float]] = {}
    for series, by_group in means.items():
        factors[series] = {}
        for group, by_band in by_group.items():
            in_group = groups == group
            persons = {
                band: float(weights[in_group & (bands == band)].sum())
                for band in by_band
            }
            total = sum(persons[band] * mean for band, mean in by_band.items())
            rest = total - persons[NON_USER_BAND] * by_band[NON_USER_BAND]
            if total > 0.0 and rest <= 0.0:
                raise NTSBusTravelError(
                    f"{series} trips of the {group} group lie in the non-user band "
                    "alone; no other band can carry them."
                )
            factor = total / rest if rest > 0.0 else 1.0
            by_group[group] = {
                band: 0.0 if band == NON_USER_BAND else mean * factor
                for band, mean in by_band.items()
            }
            factors[series][group] = factor
    return factors


def band_means_from_published_rate(
    stage: SourceStageSpec,
    *,
    band_shares: Mapping[str, float],
) -> tuple[dict[str, dict[str, dict[int, float]]], dict[str, Any]]:
    """The fallback: declared band midpoints scaled to the vendored NTS0303 rate.

    ``sum(share_b x midpoint_b)`` is scaled to the published trips per person
    of each series; London residents are given the bus-in-London series and
    the rest the other-local-bus series (the fallback has no diary to say
    otherwise), which the receipt states.
    """

    parameters = _operation(stage, ASSIGN_TRIPS_FROM_BAND_MEANS_KIND)
    midpoints = _mapping(parameters.get("band_midpoints"), "band_midpoints")
    mid = {
        ordinal: float(midpoints[band_id])
        for ordinal, band_id in enumerate(BAND_IDS)
        if band_id in midpoints
    }
    if len(mid) != len(BAND_IDS):
        raise NTSBusTravelError("band_midpoints must name every band.")
    published = published_trip_rates(parameters)
    implied = sum(float(band_shares.get(BAND_IDS[b], 0.0)) * mid[b] for b in mid)
    if implied <= 0:
        raise NTSBusTravelError(
            "the band shares and midpoints imply no local-bus trips."
        )
    total_published = sum(published.values())
    scale = total_published / implied
    means: dict[str, dict[str, dict[int, float]]] = {series: {} for series in SERIES}
    for group in RESIDENCE_GROUPS:
        series_here = BUS_IN_LONDON if group == LONDON_GROUP else OTHER_LOCAL_BUS
        for series in SERIES:
            means[series][group] = {
                b: (mid[b] * scale if series == series_here else 0.0) for b in mid
            }
    receipt = {
        "source": "published_rate_scaled_midpoints",
        "published_trips_per_person": published,
        "implied_trips_per_person_at_midpoints": implied,
        "scale": scale,
        "series_by_residence_group": {
            LONDON_GROUP: BUS_IN_LONDON,
            REST_OF_ENGLAND_GROUP: OTHER_LOCAL_BUS,
        },
    }
    return means, receipt


def published_trip_rates(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The vendored NTS0303 all-ages trips per person per year, per series."""

    resource = str(parameters.get("trip_rates_resource") or "")
    if resource != UK_NTS_TRIP_RATES_RESOURCE:
        raise NTSBusTravelError(
            f"trip_rates_resource must be {UK_NTS_TRIP_RATES_RESOURCE!r}, not {resource!r}."
        )
    period_value = int(parameters["trip_rates_period_value"])
    out: dict[str, float] = {}
    for series, concept in SERIES_TRIP_RATE_CONCEPTS.items():
        # NTS0303 rows carry the survey year as their groupby value; the
        # NTS0705a all-households and NTS0601 rows share the concept with
        # other groupby values and dimensions.
        rows = vendored_rows(
            resource,
            concept=concept,
            period_type="calendar_year",
            period_value=period_value,
            groupby_value_id=f"cy{period_value}",
            dimensions={},
        )
        if len(rows) != 1:
            raise NTSBusTravelError(
                f"{resource}: expected one NTS0303 row for {concept} {period_value}, "
                f"found {len(rows)}."
            )
        out[series] = float(rows[0]["value"])
    return out


def assign_trips_from_band_means(
    band: np.ndarray,
    residence_group: np.ndarray,
    means: Mapping[str, Mapping[str, Mapping[int, float]]],
    single_fare_shares: Mapping[str, Mapping[str, Mapping[int, float]]] | None = None,
) -> dict[str, np.ndarray]:
    """Each person's annual trips per series from their band and residence group.

    With ``single_fare_shares`` (per series, group and band) the person's
    single-fare share is the trips-weighted combination of the two series'
    cell shares; a person with no trips takes the plain mean of the two.
    """

    out: dict[str, np.ndarray] = {}
    groups = np.asarray(residence_group).astype(str)
    band_index = np.asarray(band)
    for series in SERIES:
        values = np.zeros(len(band), dtype=float)
        for group in RESIDENCE_GROUPS:
            by_band = means[series][group]
            lookup = np.asarray(
                [by_band[int(b)] for b in range(len(BAND_IDS))], dtype=float
            )
            mask = groups == group
            values[mask] = lookup[band_index[mask]]
        out[SERIES_TRIP_COLUMNS[series]] = values
    out[TRIPS_COLUMN] = (
        out[SERIES_TRIP_COLUMNS[BUS_IN_LONDON]]
        + out[SERIES_TRIP_COLUMNS[OTHER_LOCAL_BUS]]
    )
    if single_fare_shares is not None:
        weighted = np.zeros(len(band), dtype=float)
        plain = np.zeros(len(band), dtype=float)
        for series in SERIES:
            cell_share = np.zeros(len(band), dtype=float)
            for group in RESIDENCE_GROUPS:
                by_band = single_fare_shares[series][group]
                lookup = np.asarray(
                    [by_band[int(b)] for b in range(len(BAND_IDS))], dtype=float
                )
                mask = groups == group
                cell_share[mask] = lookup[band_index[mask]]
            weighted += out[SERIES_TRIP_COLUMNS[series]] * cell_share
            plain += cell_share / len(SERIES)
        trips = out[TRIPS_COLUMN]
        out[SINGLE_FARE_SHARE_COLUMN] = np.where(
            trips > 0, weighted / np.where(trips > 0, trips, 1.0), plain
        )
    return out


# --------------------------------------------------------------------------
# Concessionary eligibility
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EligibilityRule:
    regions: tuple[str, ...]
    min_age: int | None
    max_age_exclusive: int | None

    def applies(self, ages: np.ndarray) -> np.ndarray:
        eligible = np.zeros(len(ages), dtype=bool)
        if self.min_age is not None:
            eligible |= ages >= self.min_age
        if self.max_age_exclusive is not None:
            eligible |= ages < self.max_age_exclusive
        return eligible


def eligibility_rules(parameters: Mapping[str, Any]) -> dict[str, EligibilityRule]:
    """The declared statutory rules, keyed by area label."""

    rules = _mapping(parameters.get("rules"), "assign_bus_pass_eligibility.rules")
    out: dict[str, EligibilityRule] = {}
    seen: set[str] = set()
    for label, rule in rules.items():
        rule = _mapping(rule, f"rules.{label}")
        regions = tuple(str(r) for r in rule.get("regions", ()))
        if not regions:
            raise NTSBusTravelError(f"rules.{label} names no regions.")
        dup = seen & set(regions)
        if dup:
            raise NTSBusTravelError(f"rules.{label} repeats regions {sorted(dup)}.")
        seen |= set(regions)
        min_age = rule.get("min_age")
        max_age = rule.get("max_age_exclusive")
        if min_age is None and max_age is None:
            raise NTSBusTravelError(f"rules.{label} declares no age bound.")
        out[str(label)] = EligibilityRule(
            regions=regions,
            min_age=None if min_age is None else int(min_age),
            max_age_exclusive=None if max_age is None else int(max_age),
        )
    return out


def assign_bus_pass_eligibility(
    ages: np.ndarray, regions: np.ndarray, rules: Mapping[str, EligibilityRule]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Eligibility per person from the rule of the person's residence region."""

    ages = np.asarray(ages, dtype=float)
    regions = np.asarray(regions).astype(str)
    eligible = np.zeros(len(ages), dtype=bool)
    covered = np.zeros(len(ages), dtype=bool)
    by_area: dict[str, dict[str, object]] = {}
    for label, rule in rules.items():
        mask = np.isin(regions, rule.regions)
        eligible[mask] = rule.applies(ages[mask])
        covered |= mask
        by_area[label] = {
            "regions": list(rule.regions),
            "min_age": rule.min_age,
            "max_age_exclusive": rule.max_age_exclusive,
            "persons": int(mask.sum()),
            "eligible": int(eligible[mask].sum()),
        }
    uncovered = sorted(set(regions[~covered]))
    if uncovered:
        raise NTSBusTravelError(f"no eligibility rule covers regions {uncovered}.")
    return eligible, {"by_area": by_area, "eligible_persons": int(eligible.sum())}


# --------------------------------------------------------------------------
# Fact checks (published values from vendored rows)
# --------------------------------------------------------------------------


def published_band_shares(
    stage: SourceStageSpec,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """The vendored NTS0313 (all ages) and NTS0621 (60+) band shares, as fractions.

    Read through the stage's declared fallback block (the same declaration the
    published-shares draw uses), so the fact check and the fallback agree on
    the rows.
    """

    parameters = _operation(stage, IMPUTE_BUS_USE_BAND_KIND)
    fallback = _mapping(parameters.get("fallback"), "impute_bus_use_band.fallback")
    shares, receipt = nts_band_shares(fallback)
    return dict(shares.all_ages), dict(shares.older), receipt


def published_car_availability(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The vendored NTS0205 England shares (fractions) for the declared year."""

    resource = str(parameters.get("car_availability_resource") or "")
    if resource != UK_NTS_CAR_AVAILABILITY_RESOURCE:
        raise NTSBusTravelError(
            f"car_availability_resource must be {UK_NTS_CAR_AVAILABILITY_RESOURCE!r}."
        )
    period_value = int(parameters["car_availability_period_value"])
    out: dict[str, float] = {}
    for key, concept in (
        ("no_car", "dft.households_no_car_share"),
        ("one_car", "dft.households_one_car_share"),
        ("two_plus_cars", "dft.households_two_plus_cars_share"),
    ):
        rows = vendored_rows(
            resource,
            concept=concept,
            geography_id="E92000001",
            period_type="calendar_year",
            period_value=period_value,
        )
        if len(rows) != 1:
            raise NTSBusTravelError(
                f"{resource}: expected one NTS0205 row for {concept} {period_value}."
            )
        out[key] = float(rows[0]["value"]) / 100.0
    return out


def frame_car_availability(
    household: pd.DataFrame, weights: np.ndarray, *, england_regions: Sequence[str]
) -> dict[str, float]:
    """The frame's prior-weighted no / one / two-plus car shares over England households."""

    region = household["region"].map(_enum_name).to_numpy().astype(str)
    cars = (
        pd.to_numeric(household["num_vehicles"], errors="coerce").fillna(0.0).to_numpy()
    )
    mask = np.isin(region, list(england_regions))
    w = np.asarray(weights, dtype=float)[mask]
    c = cars[mask]
    total = float(w.sum())
    if total <= 0:
        raise NTSBusTravelError("no England households to compare car availability on.")
    return {
        "no_car": float(w[c <= 0].sum() / total),
        "one_car": float(w[c == 1].sum() / total),
        "two_plus_cars": float(w[c >= 2].sum() / total),
    }


# --------------------------------------------------------------------------
# The stage
# --------------------------------------------------------------------------


@dataclass
class UKNTSBusTravelResult:
    frame: Frame
    support_clip: UKSupportClipReceipt
    donor: Mapping[str, Any]
    band: Mapping[str, Any]
    incidence: Mapping[str, Any]
    band_means: Mapping[str, Any]
    trip_rates: Mapping[str, Any]
    eligibility: Mapping[str, Any]
    vehicle_shares: Mapping[str, Any]

    def evidence(self) -> dict[str, object]:
        return {
            "stage": UK_NTS_BUS_TRAVEL_STAGE_NAME,
            "support_clip": self.support_clip.evidence(),
            "donor": dict(self.donor),
            "band": dict(self.band),
            "incidence": dict(self.incidence),
            "band_means": dict(self.band_means),
            "trip_rates": dict(self.trip_rates),
            "eligibility": dict(self.eligibility),
            "vehicle_shares": dict(self.vehicle_shares),
        }


@dataclass
class UKNTSBusTravelStageTransform:
    """Whole-stage callable for the NTS local-bus travel imputation."""

    stage: SourceStageSpec
    engine: object
    nts_household_tab_path: str | Path | None = None
    nts_individual_tab_path: str | Path | None = None
    nts_trip_tab_path: str | Path | None = None
    nts_stage_tab_path: str | Path | None = None
    nts_ticket_tab_path: str | Path | None = None
    nts_household: pd.DataFrame | None = None
    nts_individual: pd.DataFrame | None = None
    nts_trip: pd.DataFrame | None = None
    nts_stage: pd.DataFrame | None = None
    nts_ticket: pd.DataFrame | None = None
    last_result: UKNTSBusTravelResult | None = field(default=None, init=False)
    last_fit_weight_records: tuple[FitWeightRecord, ...] | None = field(
        default=None, init=False
    )

    @property
    def fit_weight_records(self) -> tuple[FitWeightRecord, ...]:
        if self.last_fit_weight_records is None:
            return ()
        return tuple(self.last_fit_weight_records)

    def _table(
        self,
        supplied: pd.DataFrame | None,
        path: str | Path | None,
        role: str,
        columns: NTSColumns,
    ):
        """The supplied table, or the pinned tab of ``role`` read for the
        columns the cleaning declares for it."""
        if supplied is not None:
            return supplied
        if path is None:
            raise NTSBusTravelError(
                f"{UK_NTS_BUS_TRAVEL_STAGE_NAME} requires the caller-supplied {role} tab."
            )
        return read_pinned_tab(
            Path(path).expanduser().resolve(),
            _artifact(self.stage, role),
            columns=columns.tab_columns(role),
        )

    def __call__(self, frame: Frame) -> Frame:
        assert_rules_engine_country(self.engine, "uk")
        derive = _operation(self.stage, CLEAN_NTS_TRAVEL_TABLES_KIND)
        columns = NTSColumns.from_parameters(derive)
        fare_cap = FareCapRegime.from_parameters(
            derive, survey_years=columns.survey_years
        )
        cars_clip = tuple(int(v) for v in derive.get("cars_clip", (0, 5)))
        donor = clean_nts_travel_tables(
            self._table(
                self.nts_household,
                self.nts_household_tab_path,
                UK_NTS_HOUSEHOLD_TAB_ROLE,
                columns,
            ),
            self._table(
                self.nts_individual,
                self.nts_individual_tab_path,
                UK_NTS_INDIVIDUAL_TAB_ROLE,
                columns,
            ),
            self._table(
                self.nts_trip, self.nts_trip_tab_path, UK_NTS_TRIP_TAB_ROLE, columns
            ),
            self._table(
                self.nts_stage, self.nts_stage_tab_path, UK_NTS_STAGE_TAB_ROLE, columns
            ),
            self._table(
                self.nts_ticket,
                self.nts_ticket_tab_path,
                UK_NTS_TICKET_TAB_ROLE,
                columns,
            ),
            columns=columns,
            cars_clip=(cars_clip[0], cars_clip[1]),
            fare_cap=fare_cap,
        )
        band_parameters = _operation(self.stage, IMPUTE_BUS_USE_BAND_KIND)
        income_edges = [float(v) for v in band_parameters["income_band_edges"]]
        region_remap = {
            str(k): str(v)
            for k, v in _mapping(
                band_parameters.get("region_remap", {}), "region_remap"
            ).items()
        }
        recipient = recipient_predictors(
            frame,
            self.engine,
            columns=columns,
            income_band_edges=income_edges,
            region_remap=region_remap,
            cars_clip=(cars_clip[0], cars_clip[1]),
        )
        seed = int(band_parameters.get("seed", 0))
        household_weights = frame.weights_for("household").values
        household_table = frame.table("household")
        weight_by_household = dict(
            zip(household_table["household_id"], household_weights, strict=True)
        )
        person_weights = np.asarray(
            [weight_by_household[h] for h in recipient["person_household_id"]],
            dtype=float,
        )
        if donor.frequency_source == FREQUENCY_SOURCE_INTERVIEW:
            imputation = impute_bus_use_band(
                donor.person,
                recipient,
                seed=seed,
                n_estimators=int(band_parameters.get("n_estimators", 100)),
                gate_calibration=declared_gate_calibration(
                    self.stage, IMPUTE_BUS_USE_BAND_KIND
                ),
            )
            means, means_receipt = band_means_from_donor(donor.person)
            single_fare_shares, shares_receipt = single_fare_shares_from_donor(
                donor.person, years=fare_cap.cap_years
            )
        else:
            imputation = draw_band_from_published_shares(
                recipient,
                stage=self.stage,
                household_weights=weight_by_household,
                seed=seed,
            )
            shares = _band_shares(imputation.band, person_weights)
            means, means_receipt = band_means_from_published_rate(
                self.stage, band_shares=shares
            )
            single_fare_shares, shares_receipt = single_fare_shares_from_donor(
                donor.person, years=fare_cap.cap_years
            )
        band = imputation.band
        trips = assign_trips_from_band_means(
            band,
            recipient["residence_group"].to_numpy(),
            means,
            single_fare_shares=single_fare_shares,
        )
        means_receipt = {**means_receipt, "single_fare_shares": shares_receipt}
        rules = eligibility_rules(
            _operation(self.stage, ASSIGN_BUS_PASS_ELIGIBILITY_KIND)
        )
        eligible, eligibility_receipt = assign_bus_pass_eligibility(
            recipient["age"].to_numpy(), recipient["residence_region"].to_numpy(), rules
        )
        # Donor-side eligible share of trips per series (the fare-paying share
        # the pricing step reads beside the publisher's concessionary share).
        donor_regions = donor.person["region"].to_numpy().astype(str)
        donor_ages = donor.person["age_lower"].to_numpy(dtype=float)
        donor_eligible, _ = assign_bus_pass_eligibility(
            donor_ages, donor_regions, rules
        )
        donor_w = donor.person["weight"].to_numpy(dtype=float)
        eligible_trip_share = {}
        for series, column in SERIES_TRIP_COLUMNS.items():
            v = donor.person[column].to_numpy(dtype=float) * donor_w
            eligible_trip_share[series] = (
                float(v[donor_eligible].sum() / v.sum()) if v.sum() > 0 else None
            )
        eligibility_receipt["donor_eligible_trip_share"] = eligible_trip_share
        eligibility_receipt["donor_age_basis"] = (
            "NTS age-band lower bound (the extract carries banded ages; the "
            "declared codebook maps each band code to its lower age)"
        )
        # Person-level support clip on the band and the trips.
        draws = pd.DataFrame({BAND_COLUMN: band.astype(float), **trips})
        donor_support = pd.DataFrame(
            {
                BAND_COLUMN: donor.person[BAND_COLUMN].to_numpy(dtype=float)
                if BAND_COLUMN in donor.person
                else np.arange(len(BAND_IDS), dtype=float),
                **{
                    column: np.asarray(
                        [
                            v
                            for group in RESIDENCE_GROUPS
                            for v in means[series][group].values()
                        ],
                        dtype=float,
                    )
                    for series, column in SERIES_TRIP_COLUMNS.items()
                },
            }
            if BAND_COLUMN not in donor.person
            else donor.person[
                [BAND_COLUMN, *SERIES_TRIP_COLUMNS.values(), TRIPS_COLUMN]
            ]
        )
        donor_support = donor_support.copy()
        # The share is a proportion: its donor support is the unit interval,
        # which the donor's fare-paying persons span by construction.
        donor_support[SINGLE_FARE_SHARE_COLUMN] = np.linspace(
            0.0, 1.0, num=len(donor_support)
        )
        if TRIPS_COLUMN not in donor_support:
            donor_support[TRIPS_COLUMN] = (
                donor_support[SERIES_TRIP_COLUMNS[BUS_IN_LONDON]]
                + donor_support[SERIES_TRIP_COLUMNS[OTHER_LOCAL_BUS]]
            )
        clip = support_clip_to_donor_with_receipt(
            draws,
            donor_support,
            columns=UK_NTS_SUPPORT_CLIP_COLUMNS,
            stage=UK_NTS_BUS_TRAVEL_STAGE_NAME,
            clone_count=geographic_clone_count(
                frame.table("household"), stage=UK_NTS_BUS_TRAVEL_STAGE_NAME
            ),
        )
        clipped = clip.clipped
        # Outputs.
        person = frame.table("person").copy()
        person[BAND_COLUMN] = clipped[BAND_COLUMN].to_numpy().astype(np.int64)
        for column in (
            SERIES_TRIP_COLUMNS[BUS_IN_LONDON],
            SERIES_TRIP_COLUMNS[OTHER_LOCAL_BUS],
            TRIPS_COLUMN,
        ):
            person[column] = clipped[column].to_numpy(dtype=float)
        person[ELIGIBLE_COLUMN] = eligible
        # Declared output order (the graph's cell order): the share follows
        # the eligibility flag.
        person[SINGLE_FARE_SHARE_COLUMN] = clipped[SINGLE_FARE_SHARE_COLUMN].to_numpy(
            dtype=float
        )
        household = household_table.copy()
        by_household = (
            pd.Series(
                person[TRIPS_COLUMN].to_numpy(),
                index=person["person_household_id"].to_numpy(),
            )
            .groupby(level=0)
            .sum()
        )
        household[HOUSEHOLD_TRIPS_COLUMN] = (
            by_household.reindex(household["household_id"])
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        # Evidence.
        recipient_shares = _band_shares(person[BAND_COLUMN].to_numpy(), person_weights)
        user_share = 1.0 - recipient_shares[BAND_IDS[NON_USER_BAND]]
        older = recipient["age"].to_numpy() >= 60
        older_shares = _band_shares(
            person[BAND_COLUMN].to_numpy()[older], person_weights[older]
        )
        incidence = {
            "frequency_source": donor.frequency_source,
            "person_band_shares": recipient_shares,
            "person_user_share": user_share,
            "aged_60_and_over_band_shares": older_shares,
            "aged_60_and_over_user_share": 1.0 - older_shares[BAND_IDS[NON_USER_BAND]],
            "household_user_share": float(
                np.asarray(household_weights)[
                    household["household_id"]
                    .isin(
                        person.loc[
                            person[BAND_COLUMN] > NON_USER_BAND, "person_household_id"
                        ]
                    )
                    .to_numpy()
                ].sum()
                / float(np.asarray(household_weights).sum())
            ),
        }
        trip_rates = _trip_rate_receipt(
            person, recipient, person_weights, band_parameters
        )
        vehicle_shares = {
            "frame": frame_car_availability(
                household_table,
                household_weights,
                england_regions=[r for r in columns.region_codes.values()],
            ),
            "published": published_car_availability(band_parameters),
            "basis": "prior-weighted England households (SPI support rows included); num_vehicles is the was_wealth draw",
        }
        result = uk_national_frame(
            person=person,
            benunit=frame.table("benunit").copy(),
            household=household,
            time_period=uk_time_period(frame),
            weight_kind=uk_household_weight_kind(frame),
            household_weights=household_weights,
            mass_log=(
                *frame.mass_log,
                uk_household_mass_conservation_receipt(
                    frame, UK_NTS_BUS_TRAVEL_MASS_CONSERVATION_REASON
                ),
            ),
        )
        validate_uk_national_frame(result)
        self.last_fit_weight_records = imputation.fit_weight_records
        self.last_result = UKNTSBusTravelResult(
            frame=result,
            support_clip=clip.receipt,
            donor=donor.receipt,
            band=imputation.receipt,
            incidence=incidence,
            band_means=means_receipt,
            trip_rates=trip_rates,
            eligibility=eligibility_receipt,
            vehicle_shares=vehicle_shares,
        )
        return result

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UK_NTS_BUS_TRAVEL_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            return {}
        return {"evidence": self.last_result.evidence()}


#: The regions outside England: NTS0705a, the publisher's trips by household
#: income quintile, covers England residents.
_NON_ENGLAND_REGIONS = frozenset({"SCOTLAND", "WALES", "NORTHERN_IRELAND"})


def _trips_by_income_quintile(
    person: pd.DataFrame, recipient: pd.DataFrame, weights: np.ndarray
) -> dict[str, Any]:
    """England residents' trips per person by household income quintile, the
    frame's side of DfT's NTS0705a (microcosm#1386)."""

    england = ~np.isin(
        recipient["residence_region"].to_numpy().astype(str),
        sorted(_NON_ENGLAND_REGIONS),
    )
    income = recipient["household_gross_income"].to_numpy(dtype=float)[england]
    w = weights[england]
    order = np.argsort(income, kind="stable")
    cumulative = np.cumsum(w[order]) / w.sum()
    quintile = np.empty(len(order), dtype=np.int64)
    quintile[order] = np.minimum((cumulative * 5.0 - 1e-12).astype(np.int64), 4) + 1
    out: dict[str, dict[str, float]] = {}
    for q in range(1, 6):
        mask = quintile == q
        out[str(q)] = {
            series: float(
                np.average(
                    person[column].to_numpy(dtype=float)[england][mask],
                    weights=w[mask],
                )
            )
            for series, column in SERIES_TRIP_COLUMNS.items()
        }
    return {
        "basis": (
            "England residents ranked by their household's HBAI gross income, "
            "the band model's income, in person-weighted fifths (1 lowest); "
            "NTS0705a ranks by total household income"
        ),
        "trips_per_person": out,
    }


def _trip_rate_receipt(
    person: pd.DataFrame,
    recipient: pd.DataFrame,
    weights: np.ndarray,
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    published = published_trip_rates(parameters)
    frame_rates = {
        series: float(np.average(person[column].to_numpy(dtype=float), weights=weights))
        for series, column in SERIES_TRIP_COLUMNS.items()
    }
    by_age: dict[str, dict[str, float]] = {}
    ages = recipient["age"].to_numpy(dtype=float)
    for label, lower, upper in (
        ("0 to 16", 0, 17),
        ("17 to 20", 17, 21),
        ("21 to 29", 21, 30),
        ("30 to 39", 30, 40),
        ("40 to 49", 40, 50),
        ("50 to 59", 50, 60),
        ("60 to 69", 60, 70),
        ("70 and over", 70, 10_000),
    ):
        mask = (ages >= lower) & (ages < upper)
        if weights[mask].sum() > 0:
            by_age[label] = {
                series: float(
                    np.average(
                        person[column].to_numpy(dtype=float)[mask],
                        weights=weights[mask],
                    )
                )
                for series, column in SERIES_TRIP_COLUMNS.items()
            }
    return {
        "basis": "prior-weighted persons of the frame (SPI support rows included)",
        "frame_trips_per_person_by_income_quintile": _trips_by_income_quintile(
            person, recipient, weights
        ),
        "frame_trips_per_person": frame_rates,
        "published_trips_per_person": published,
        "published_period_value": int(parameters["trip_rates_period_value"]),
        "relative_deviation": {
            series: (frame_rates[series] / published[series] - 1.0)
            if published[series]
            else None
            for series in SERIES
        },
        "frame_trips_per_person_by_age_band": by_age,
    }
