"""A yearly purchase probability for each owner household's main home
(microcosm#1521, workstream 6).

Until this module the spine marked 3.85% of households as this year's buyers
at random, whatever their home, age or region. This module gives each owner
household the chance that it buys its home in a year, and the share of such
purchases that are first purchases. Expected stamp duty land tax (SDLT) on
the home is then

    probability × (share × the charge as a first-time buyer
                   + (1 - share) × the charge as any other buyer).

The property purchases spine stage fits both rates within each geographic
clone, at the spine's weights, and draws the engine's two purchase flags from
them (:func:`draw_main_residence_purchases`; María's ruling of 18 December
2026): ``property_purchased`` where a household's identity-keyed uniform is
below its probability, and the first-home flag where a second one is below
its share. The release holds one purchase flag, beside the two rates. The
``obr.sdlt`` target binds on the drawn flag, so the weight solve reads this
module. After the solve the weights have moved; the dense line's report leaf
(:mod:`~microcosm.build.uk_runtime.purchase_report_leaf`) measures the drift
of the expected purchases from HMRC's at the solved weights
(:func:`main_residence_purchase_report`).

**The probability.** HMRC's Annual Stamp Tax Statistics give individuals'
residential purchases by price band and the first-listed purchaser's age band
(Table 7), and every buyer's by price band and region (Table 5a). Within a
price band the probability is an age factor × a region factor, fitted so that
the frame's expected purchases (weight × probability) reproduce both tables
(:mod:`microcosm.build.margin_rates`). The stated assumptions:

* within a price band, the age effect is the same in every region;
* Table 5a's regional shares of every buyer's purchases in a price band are
  individuals' shares too;
* purchases whose age HMRC does not know have the known ages' mix in their
  price band;
* individuals' purchases of additional dwellings, which Table 7 counts, have
  the age and region mix of all their purchases in the price band. They are
  taken out band by band at the property purchases stage's own household
  figure (:data:`ADDITIONAL_DWELLINGS`), so the probability is the main
  home's alone.

A household's age band is its reference person's, its region its own, and
its price band its ``main_residence_value``'s. An age band or a region that
fewer than :data:`MINIMUM_SOURCE_HOUSEHOLDS` distinct source households carry
in a price band is pooled, as ``margin_rates`` describes. A probability above
:data:`PROBABILITY_CAP` is cut to it. Renters, owners whose home is below
HMRC's GBP 40,000 floor and households with no reference person take 0. An
owner in Wales or Scotland, which HMRC's tables do not cover, takes the mean
of the fitted owners of its price band and age band
(:data:`OUTSIDE_SDLT_REGIONS`): the engine's LBTT and LTT read the same
purchase flag as its SDLT.

**The first purchase share.** Tables 9d and 9a give First Time Buyers'
Relief claims by age band and by region. In 2024-25 a first-time buyer owed
nothing at or below GBP 250,000 with or without the relief, so the claims
cover purchases above GBP 250,000 and up to the relief's GBP 625,000 cap
(:data:`FIRST_PURCHASE_CLAIM_WINDOW`). The share is an age factor × a region
factor, fitted so that the expected first purchases of the homes in that
window reproduce both tables. Every eligible household takes its age's and
region's share, whatever its home's value: below the window the tables do
not observe the share, and above the cap the relief does not apply.

**The facts.** Tables 7, 5a, 9a and 9d are vendored in
``hmrc_stamp_tax_purchaser_facts.json``. The additional dwellings and
individuals' receipts (Tables 6b and 8a) are the property purchases stage's
rows, ``hmrc_stamp_tax_facts.json``, and the households' part of the higher
rates is that stage's own allocation
(:func:`~microcosm.build.uk_runtime.property_purchases.property_purchase_targets_from_rows`).

**The report.** Counts are of distinct source households over every row of
positive weight (:mod:`~microcosm.build.uk_runtime.receipt_counts`). Every
weighted figure covers one set of rows, the reported ones: a price band, a
region or a regional receipts cell that one or two source households carry
is set aside, and again among the rows left until none is. So each table
breaks down the same rows, no total holds a cell another table withholds,
and two figures differ only by rows that three or more carry. The report
holds no household's value. Its checks judge nothing: each states its
threshold before the run and never stops a build.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.margin_rates import MarginRates, fit_margin_rates
from microcosm.build.replicate_strata import ReplicateStratum
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime.property_localisation import owner_mask
from microcosm.build.uk_runtime.property_purchases import (
    HMRC_SDLT_MINIMUM_CONSIDERATION,
    MAIN_RESIDENCE_FIRST_HOME_COLUMN,
    MAIN_RESIDENCE_FIRST_PURCHASE_SHARE_COLUMN,
    MAIN_RESIDENCE_OUTPUT_COLUMNS,
    MAIN_RESIDENCE_PROBABILITY_COLUMN,
    MAIN_RESIDENCE_PURCHASED_COLUMN,
    PROPERTY_PURCHASE_BAND_IDS,
    PROPERTY_PURCHASES_BUILD_PERIOD,
    PROPERTY_PURCHASES_RESOURCE,
    SDLT_REGIONS,
    property_purchase_targets_from_rows,
    sdlt_region_mask,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    distinct_count,
    rounded_count,
)
from microcosm.build.uk_runtime.rowwise_geography import (
    FRS_REGION_TO_COUNTRY,
    FRS_REGION_TO_REGION_CODE,
)

__all__ = [
    "ADDITIONAL_DWELLINGS",
    "AGE_BAND_IDS",
    "CHARGES_PERIOD",
    "CHECK_THRESHOLDS",
    "FIRST_PURCHASE_CLAIM_WINDOW",
    "FIRST_PURCHASE_SHARE_COLUMN",
    "DRAW_SEED",
    "FIRST_HOME_COLUMN",
    "METHOD_VERSION",
    "MINIMUM_SOURCE_HOUSEHOLDS",
    "PRICE_BAND_IDS",
    "PROBABILITY_CAP",
    "PROBABILITY_COLUMN",
    "PURCHASED_COLUMN",
    "PURCHASER_FACTS_ARTIFACT_ROLE",
    "PURCHASER_FACTS_RECORD_SETS",
    "PURCHASER_FACTS_RESOURCE",
    "OUTSIDE_SDLT_REGIONS",
    "SHARE_BELOW_WINDOW_CHECK",
    "MainHomeCharges",
    "MainResidenceDraws",
    "MainResidenceRates",
    "PurchaseCheckThresholds",
    "PurchaseColumns",
    "PurchaserFacts",
    "age_band_codes",
    "draw_main_residence_purchases",
    "load_purchaser_facts",
    "main_residence_operation_parameters",
    "main_residence_purchase_report",
    "main_residence_rates",
    "price_band_codes",
    "purchaser_facts_from_rows",
    "reference_person_ages",
]

METHOD_VERSION = "uk-main-residence-purchase-probability-v1"
#: The four columns, which the property purchases stage writes and names.
PROBABILITY_COLUMN = MAIN_RESIDENCE_PROBABILITY_COLUMN
FIRST_PURCHASE_SHARE_COLUMN = MAIN_RESIDENCE_FIRST_PURCHASE_SHARE_COLUMN
PURCHASED_COLUMN = MAIN_RESIDENCE_PURCHASED_COLUMN
FIRST_HOME_COLUMN = MAIN_RESIDENCE_FIRST_HOME_COLUMN
#: The seed of the two flags' streams. Each stream is the identity-keyed
#: uniform at the flag's own name, the stream of the flat draw the flag
#: replaces, so a household keeps the uniform the flat draw read.
DRAW_SEED = 0

#: The vendored HMRC rows the probability reads: Tables 7, 5a, 9a and 9d of
#: the 2024-25 edition. The additional dwellings' purchases come from the
#: property purchases stage's resource, through that stage's own allocation.
PURCHASER_FACTS_RESOURCE = "hmrc_stamp_tax_purchaser_facts.json"
#: The facts' fiscal year and the build period they are mapped to, the
#: property purchases stage's.
FACTS_FISCAL_START = "2024-04-01"
FACTS_SOURCE_VINTAGE = "2024-25"
FACTS_BUILD_PERIOD = PROPERTY_PURCHASES_BUILD_PERIOD
_RECORD_SET_STEM = "hmrc.stamp_taxes_2024_25."
_BY_AGE_TABLE = _RECORD_SET_STEM + "table_7.individuals.fy2024"
_BY_REGION_TABLE = _RECORD_SET_STEM + "table_5a."
_FIRST_BY_REGION_TABLE = _RECORD_SET_STEM + "table_9a.ftbr.fy2024"
_FIRST_BY_AGE_TABLE = _RECORD_SET_STEM + "table_9d.ftbr.fy2024"
_HRAD_TABLE = _RECORD_SET_STEM + "table_6b.hrad.fy2024"
_INDIVIDUALS_TABLE = _RECORD_SET_STEM + "table_8a.individuals.fy2024"
#: The record sets the stage's manifest declares for
#: :data:`PURCHASER_FACTS_RESOURCE` (a prefix ends in a dot; a whole record
#: set does not), and the resource's artifact role there.
PURCHASER_FACTS_RECORD_SETS = (
    _BY_AGE_TABLE,
    _BY_REGION_TABLE,
    _FIRST_BY_REGION_TABLE,
    _FIRST_BY_AGE_TABLE + ".",
)
PURCHASER_FACTS_ARTIFACT_ROLE = "stamp_tax_purchaser_facts"
_ALL_COUNTRIES = "hmrc:england_and_northern_ireland"
_ALL_PRICE_BANDS = "all_price_bands"
_NORTHERN_IRELAND = "N92000002"

#: HMRC's residential price bands, the property purchases stage's, and the
#: upper bound of each but the last: a band holds the values above the bound
#: before it and at or below its own.
PRICE_BAND_IDS = PROPERTY_PURCHASE_BAND_IDS
PRICE_BAND_UPPER_BOUNDS = (250_000.0, 500_000.0, 1_000_000.0, 1_500_000.0, 2_000_000.0)
#: Table 7's age bands of the first-listed purchaser, each from its lowest
#: age, and the band of the purchases whose age HMRC does not know.
AGE_BANDS: tuple[tuple[str, int], ...] = (
    ("age_0_to_19", 0),
    ("age_20_to_24", 20),
    ("age_25_to_29", 25),
    ("age_30_to_34", 30),
    ("age_35_to_39", 35),
    ("age_40_to_44", 40),
    ("age_45_to_49", 45),
    ("age_50_to_54", 50),
    ("age_55_to_59", 55),
    ("age_60_to_64", 60),
    ("age_65_to_69", 65),
    ("age_70_to_74", 70),
    ("age_75_to_79", 75),
    ("age_over_79", 80),
)
AGE_BAND_IDS = tuple(band for band, _ in AGE_BANDS)
_AGE_UNKNOWN = "age_unknown"
#: The regions HMRC's tables cover, in the frame's spelling, and each one's
#: geography in the tables.
PURCHASE_REGIONS = SDLT_REGIONS
_REGION_GEOGRAPHY = {
    region: _NORTHERN_IRELAND
    if FRS_REGION_TO_COUNTRY[region] == "Northern Ireland"
    else FRS_REGION_TO_REGION_CODE[region]
    for region in PURCHASE_REGIONS
}

#: The distinct source households an age band or a region needs in a price
#: band before it keeps a factor of its own.
MINIMUM_SOURCE_HOUSEHOLDS = 30
#: No household buys its home more than once a year.
PROBABILITY_CAP = 1.0
#: Whether Table 7's purchases keep individuals' additional dwellings:
#: ``excluded`` takes them out, so the probability is the main home's.
ADDITIONAL_DWELLINGS = "excluded"
_ADDITIONAL_DWELLINGS_MODES = ("excluded", "included")
#: What an owner outside England and Northern Ireland takes. HMRC's tables stop
#: at the border, and the engine's LBTT and LTT read the same purchase flag as
#: its SDLT, so a zero there would leave Scotland and Wales with no purchase.
#: Such an owner takes the weighted mean probability of the
#: England-and-Northern-Ireland owners of its price band and age band (of its
#: price band where no such owner has its age band), and the first purchase
#: share of its age band likewise. The stage's other purchase kinds also apply
#: the rule fitted in England and Northern Ireland everywhere.
OUTSIDE_SDLT_REGIONS = "england_and_northern_ireland_mean_of_price_band_and_age_band"
#: The prices at which a 2024-25 purchase needed the relief claim to be a
#: first-time buyer's: above the nil-rate band of GBP 250,000 and at or below
#: the relief's cap of GBP 625,000 (23 September 2022 to 31 March 2025).
FIRST_PURCHASE_CLAIM_WINDOW = (250_000.0, 625_000.0)
#: The period whose SDLT schedule the receipts checks charge at: the facts'.
CHARGES_PERIOD = FACTS_BUILD_PERIOD
#: The check that measures what the first purchase share decides below the
#: claim window, where Tables 9a and 9d do not observe it. The weight solve's
#: SDLT target is charged at the calibration year's schedule, which can charge
#: homes there that the facts' year did not (from 1 April 2025 the nil-rate
#: band is GBP 125,000 and first-time buyers pay nothing up to GBP 300,000).
SHARE_BELOW_WINDOW_CHECK = "expected_sdlt_below_claim_window"

#: The two main-home charges on an array of prices: as a first-time buyer and
#: as any other buyer. The build passes the engine's own schedule
#: (:mod:`~microcosm.build.uk_runtime.sdlt_main_home_charges`); no rate is
#: copied here.
MainHomeCharges = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class PurchaseCheckThresholds:
    """The checks' stated thresholds. None measures and judges nothing.

    ``margin_gap``: the largest relative gap between expected and published
    purchases at the weights the rates were fitted on, by price band and over
    the age bands and regions that keep their own factor. ``drift_gap``: the
    same by price band at any other weights (the solved ones), where the
    purchases no longer hold by construction; the age and region cells are
    then measured only. ``receipts_cell_gap`` and ``receipts_total_gap``: the
    gap of expected main-home receipts, by cell and in total.
    """

    margin_gap: float | None = 0.001
    drift_gap: float | None = 0.10
    receipts_cell_gap: float | None = 0.25
    receipts_total_gap: float | None = 0.10

    def __post_init__(self) -> None:
        for name in (
            "margin_gap",
            "drift_gap",
            "receipts_cell_gap",
            "receipts_total_gap",
        ):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and nonnegative, or None.")


#: The thresholds stated before any run. At the weights of the fit the
#: purchases hold by construction where nothing is pooled or capped; at the
#: solved weights they drift. The receipts hold at neither: they test the top
#: of the home value distribution and the first purchase share.
CHECK_THRESHOLDS = PurchaseCheckThresholds()


@dataclass(frozen=True)
class PurchaseColumns:
    """The columns the probability reads: the household's region, tenure and
    home value, its two purchase draws (for the report, where the frame
    carries them), and each person's age and reference person flag."""

    region: str = "region"
    tenure: str = "tenure_type"
    value: str = "main_residence_value"
    purchased: str = PURCHASED_COLUMN
    first_home: str = FIRST_HOME_COLUMN
    age: str = "age"
    reference_person: str = "is_household_head"


DEFAULT_COLUMNS = PurchaseColumns()


@dataclass(frozen=True)
class PurchaserFacts:
    """HMRC's 2024-25 purchases, by price band (rows) where a table has them.

    The age tables' columns are :data:`AGE_BAND_IDS` and the region tables'
    :data:`PURCHASE_REGIONS`; NaN marks a cell HMRC withholds. The
    ``additional_dwelling`` figures are households' purchases at the higher
    rates, as the property purchases stage allocates them.
    """

    purchases_by_age: np.ndarray
    purchases_age_unknown: np.ndarray
    transactions_by_region: np.ndarray
    transactions_all_regions: np.ndarray
    receipts_by_region: np.ndarray
    receipts_all_regions: np.ndarray
    individuals_receipts: np.ndarray
    additional_dwelling_purchases: np.ndarray
    additional_dwelling_receipts: np.ndarray
    first_claims_by_age: np.ndarray
    first_claims_age_unknown: float
    first_claims_by_region: np.ndarray
    first_claims_all_regions: float
    digests: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bands, ages, regions = (
            len(PRICE_BAND_IDS),
            len(AGE_BANDS),
            len(PURCHASE_REGIONS),
        )
        shapes = {
            "purchases_by_age": (bands, ages),
            "purchases_age_unknown": (bands,),
            "transactions_by_region": (bands, regions),
            "transactions_all_regions": (bands,),
            "receipts_by_region": (bands, regions),
            "receipts_all_regions": (bands,),
            "individuals_receipts": (bands,),
            "additional_dwelling_purchases": (bands,),
            "additional_dwelling_receipts": (bands,),
            "first_claims_by_age": (ages,),
            "first_claims_by_region": (regions,),
        }
        for name, shape in shapes.items():
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}; got {value.shape}.")
            stated = value[~np.isnan(value)]
            if not np.all(np.isfinite(stated)) or np.any(stated < 0):
                raise ValueError(f"{name} must be finite and nonnegative where stated.")
            object.__setattr__(self, name, value)

    def main_home_purchases(self, additional_dwellings: str) -> np.ndarray:
        """Individuals' purchases by price band, without their additional
        dwellings when ``additional_dwellings`` is ``excluded``."""

        if additional_dwellings not in _ADDITIONAL_DWELLINGS_MODES:
            raise ValueError(
                f"additional_dwellings must be one of {_ADDITIONAL_DWELLINGS_MODES}."
            )
        total = np.nansum(self.purchases_by_age, axis=1) + self.purchases_age_unknown
        if additional_dwellings == "excluded":
            total = total - self.additional_dwelling_purchases
        if not np.all(total > 0):
            raise ValueError(
                "A price band has no main-home purchases after the additional "
                "dwellings are taken out."
            )
        return total

    def main_home_receipts(self, additional_dwellings: str) -> np.ndarray:
        """Individuals' receipts by price band, without the receipts on their
        additional dwellings when those are excluded."""

        if additional_dwellings == "excluded":
            return self.individuals_receipts - self.additional_dwelling_receipts
        return self.individuals_receipts.copy()


def _record_set(row: Mapping[str, Any]) -> str:
    return str((row.get("layout") or {}).get("record_set_id") or "")


def _cell(
    cells: dict[tuple[str, ...], float], key: tuple[str, ...], value: Any
) -> None:
    if key in cells:
        raise ValueError(f"HMRC's stamp tax rows repeat the cell {key}.")
    cells[key] = float(value)


def _table(
    cells: Mapping[tuple[str, ...], float],
    rows: Sequence[str],
    columns: Sequence[str],
) -> np.ndarray:
    return np.array(
        [[cells.get((row, column), np.nan) for column in columns] for row in rows]
    )


def _required(
    cells: Mapping[tuple[str, ...], float], keys: Sequence[tuple[str, ...]], what: str
) -> np.ndarray:
    missing = [key for key in keys if key not in cells]
    if missing:
        raise ValueError(f"HMRC's stamp tax rows carry no {what} for {missing}.")
    return np.array([cells[key] for key in keys])


def purchaser_facts_from_rows(
    purchaser_rows: Sequence[Mapping[str, Any]],
    stamp_tax_rows: Sequence[Mapping[str, Any]],
    *,
    digests: Mapping[str, str] | None = None,
) -> PurchaserFacts:
    """The facts from the two vendored resources' rows.

    ``purchaser_rows`` are :data:`PURCHASER_FACTS_RESOURCE`'s and
    ``stamp_tax_rows`` the property purchases stage's, whose allocation of
    the higher-rates purchases to households is read, not repeated.
    """

    by_age: dict[tuple[str, ...], float] = {}
    by_region: dict[tuple[str, ...], float] = {}
    receipts: dict[tuple[str, ...], float] = {}
    first_by_age: dict[tuple[str, ...], float] = {}
    first_by_region: dict[tuple[str, ...], float] = {}
    for row in purchaser_rows:
        record_set = _record_set(row)
        concept = row.get("concept")
        dimensions = row.get("dimensions") or {}
        layout = row.get("layout") or {}
        geography = str((row.get("geography") or {}).get("id") or "")
        if record_set == _BY_AGE_TABLE and concept == "hmrc.sdlt.transactions":
            key = (
                str(layout.get("groupby_value_id")),
                str(dimensions.get("sdlt_purchaser_age_band")),
            )
            _cell(by_age, key, row["value"])
        elif record_set.startswith(_BY_REGION_TABLE):
            key = (str(dimensions.get("sdlt_price_band")), geography)
            if concept == "hmrc.sdlt.transactions":
                _cell(by_region, key, row["value"])
            elif concept == "hmrc.sdlt.receipts":
                _cell(receipts, key, row["value"])
        elif record_set == _FIRST_BY_REGION_TABLE:
            if row.get("measure_id") == "ftbr_claims":
                _cell(first_by_region, (geography,), row["value"])
        elif record_set.startswith(_FIRST_BY_AGE_TABLE):
            if layout.get("groupby_value_id") == "total":
                key = (str(dimensions.get("sdlt_purchaser_age_band")),)
                _cell(first_by_age, key, row["value"])

    bands = PRICE_BAND_IDS
    geographies = [_REGION_GEOGRAPHY[region] for region in PURCHASE_REGIONS]
    all_regions = [(band, _ALL_COUNTRIES) for band in bands]

    targets = property_purchase_targets_from_rows(stamp_tax_rows)
    additional = targets.additional_residential
    if additional is None or additional.band_ids != bands:
        raise ValueError(
            "The property purchases stage gives no additional-dwelling "
            "purchases on HMRC's price bands."
        )
    hrad: dict[tuple[str, ...], float] = {}
    individuals: dict[tuple[str, ...], float] = {}
    for row in stamp_tax_rows:
        band = str((row.get("layout") or {}).get("groupby_value_id") or "")
        if (
            _record_set(row) == _HRAD_TABLE
            and band != _ALL_PRICE_BANDS
            and row.get("concept")
            in ("hmrc.sdlt.hrad_receipts_gross", "hmrc.sdlt.hrad_property_value")
        ):
            # Table 6b splits the top band further; its other bands are
            # HMRC's six, so a band outside them is a part of the top one.
            top = band if band in PRICE_BAND_IDS else PRICE_BAND_IDS[-1]
            key = (str(row["concept"]), top)
            hrad[key] = hrad.get(key, 0.0) + float(row["value"])
        elif (
            _record_set(row) == _INDIVIDUALS_TABLE
            and row.get("concept") == "hmrc.sdlt.receipts"
        ):
            _cell(individuals, (band,), row["value"])
    hrad_receipts = _required(
        hrad,
        [("hmrc.sdlt.hrad_receipts_gross", band) for band in bands],
        "higher-rates receipts",
    )
    hrad_value = _required(
        hrad,
        [("hmrc.sdlt.hrad_property_value", band) for band in bands],
        "higher-rates property value",
    )
    # Households' receipts on additional dwellings follow their share of the
    # higher-rates property value in the band, which the stage allocates.
    household_share = np.asarray(additional.band_values, dtype=float) / hrad_value

    return PurchaserFacts(
        purchases_by_age=_table(by_age, bands, AGE_BAND_IDS),
        purchases_age_unknown=np.nan_to_num(
            _table(by_age, bands, [_AGE_UNKNOWN])[:, 0]
        ),
        transactions_by_region=_table(by_region, bands, geographies),
        transactions_all_regions=_required(
            by_region, all_regions, "all-regions transactions"
        ),
        receipts_by_region=_table(receipts, bands, geographies),
        receipts_all_regions=_required(receipts, all_regions, "all-regions receipts"),
        individuals_receipts=_required(
            individuals, [(band,) for band in bands], "individuals' receipts"
        ),
        additional_dwelling_purchases=np.asarray(
            additional.band_transactions, dtype=float
        ),
        additional_dwelling_receipts=hrad_receipts * household_share,
        first_claims_by_age=np.array(
            [first_by_age.get((band,), np.nan) for band in AGE_BAND_IDS]
        ),
        first_claims_age_unknown=float(first_by_age.get((_AGE_UNKNOWN,), 0.0)),
        first_claims_by_region=np.array(
            [first_by_region.get((code,), np.nan) for code in geographies]
        ),
        first_claims_all_regions=float(
            _required(first_by_region, [(_ALL_COUNTRIES,)], "relief claims")[0]
        ),
        digests=dict(digests or {}),
    )


def _resource_sha256(name: str) -> str:
    return hashlib.sha256(
        files("microcosm.build.uk").joinpath(name).read_bytes()
    ).hexdigest()


def load_purchaser_facts() -> PurchaserFacts:
    """The facts from the committed vendored resources, each checked against
    the feed pin, with the bytes' digests the report leaf binds."""

    from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows

    return purchaser_facts_from_rows(
        vendored_rows(PURCHASER_FACTS_RESOURCE, fiscal_start=FACTS_FISCAL_START),
        vendored_rows(PROPERTY_PURCHASES_RESOURCE),
        digests={
            name: _resource_sha256(name)
            for name in (PURCHASER_FACTS_RESOURCE, PROPERTY_PURCHASES_RESOURCE)
        },
    )


def price_band_codes(values: np.ndarray) -> np.ndarray:
    """Each home value's price band: above the bound before it and at or
    below its own."""

    return np.searchsorted(
        PRICE_BAND_UPPER_BOUNDS, np.asarray(values, dtype=float), side="left"
    )


def age_band_codes(ages: np.ndarray) -> np.ndarray:
    """Each age's band in :data:`AGE_BANDS`, by its lowest age."""

    lowest = [low for _, low in AGE_BANDS[1:]]
    return np.searchsorted(lowest, np.asarray(ages, dtype=float), side="right")


def reference_person_ages(
    household_ids: np.ndarray,
    person_household_ids: np.ndarray,
    person_ages: np.ndarray,
    person_is_head: np.ndarray,
) -> np.ndarray:
    """Each household's reference person's age, NaN where it has no person.

    HMRC's age is the first-listed purchaser's, and the household reference
    person is the frame's nearest reading of it. A household with no person
    flagged, or more than one, takes its oldest flagged person, and its
    oldest person where none is flagged.
    """

    people = pd.DataFrame(
        {
            "household": np.asarray(person_household_ids),
            "age": np.asarray(person_ages, dtype=float),
            "head": np.asarray(person_is_head, dtype=bool),
        }
    )
    oldest = people.groupby("household")["age"].max()
    heads = people[people["head"]].groupby("household")["age"].max()
    ages = heads.reindex(oldest.index).fillna(oldest)
    return ages.reindex(pd.Index(np.asarray(household_ids))).to_numpy(dtype=float)


@dataclass(frozen=True)
class MainResidenceRates:
    """The two columns, in the households' row order, and what the fit did.

    ``kept_ages`` and ``kept_regions`` mark, by price band, the age bands and
    the regions that keep a factor of their own. ``summary`` holds the banded
    counts of the households pooled and capped and each price band's
    pooling, for the report."""

    probability: np.ndarray
    first_purchase_share: np.ndarray
    kept_ages: np.ndarray
    kept_regions: np.ndarray
    summary: dict[str, object]


@dataclass(frozen=True)
class _Layout:
    """The households as the rule reads them, row by row."""

    weights: np.ndarray
    ages: np.ndarray
    sources: np.ndarray
    source_code: np.ndarray
    value: np.ndarray
    in_area: np.ndarray
    #: Owners of a home at or above HMRC's floor, with or without an age.
    candidate: np.ndarray
    #: Candidates with a reference person, in England and Northern Ireland
    #: (the rows HMRC's tables cover) and outside them.
    fitted: np.ndarray
    outside: np.ndarray
    band: np.ndarray
    age: np.ndarray
    region_code: np.ndarray


def _layout(
    households: pd.DataFrame,
    reference_ages: np.ndarray,
    weights: np.ndarray,
    sources: np.ndarray,
    columns: PurchaseColumns,
) -> _Layout:
    count = len(households)
    weights = np.asarray(weights, dtype=float)
    ages = np.asarray(reference_ages, dtype=float)
    sources = np.asarray(sources)
    if not (len(weights) == len(ages) == len(sources) == count):
        raise ValueError(
            "The ages, weights and sources do not align with the households."
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Household weights must be finite and nonnegative.")
    if pd.isna(sources).any():
        raise ValueError("A household has no source household to count it by.")
    region = households[columns.region].astype(str)
    in_area = sdlt_region_mask(region)
    value = pd.to_numeric(households[columns.value], errors="coerce").to_numpy(
        dtype=float
    )
    value = np.where(np.isfinite(value), value, 0.0)
    owner = owner_mask(households[columns.tenure].to_numpy())
    candidate = owner & (value >= HMRC_SDLT_MINIMUM_CONSIDERATION)
    eligible = candidate & np.isfinite(ages)
    region_code = np.zeros(count, dtype=np.int64)
    region_index = {name: index for index, name in enumerate(PURCHASE_REGIONS)}
    region_code[in_area] = region[in_area].map(region_index).to_numpy(dtype=np.int64)
    return _Layout(
        weights=weights,
        ages=ages,
        sources=sources,
        source_code=pd.factorize(sources)[0],
        value=value,
        in_area=in_area,
        candidate=candidate,
        fitted=eligible & in_area,
        outside=eligible & ~in_area,
        band=price_band_codes(value),
        age=age_band_codes(np.where(eligible, ages, 0.0)),
        region_code=region_code,
    )


def _published_shares(facts: PurchaserFacts) -> tuple[np.ndarray, np.ndarray]:
    """Each price band's published shares by age band and by region."""

    return (
        facts.purchases_by_age
        / np.nansum(facts.purchases_by_age, axis=1, keepdims=True),
        facts.transactions_by_region / facts.transactions_all_regions[:, None],
    )


def _claim_window(claim_window: tuple[float, float]) -> tuple[float, float]:
    low, high = (float(bound) for bound in claim_window)
    if not 0 <= low < high:
        raise ValueError("The claim window must be an increasing pair of prices.")
    return low, high


def _weighted_means(
    codes: np.ndarray, size: int, values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """``values``' weighted mean by code; NaN for a code of no weight."""

    total = np.bincount(codes, weights=weights, minlength=size)
    summed = np.bincount(codes, weights=weights * values, minlength=size)
    return np.where(total > 0, summed / np.where(total > 0, total, 1.0), np.nan)


def _reported_rows(
    carrying: np.ndarray, source_code: np.ndarray, *partitions: np.ndarray
) -> np.ndarray:
    """The rows the report's weighted figures cover.

    Each of ``partitions`` codes the rows into the cells of one breakdown the
    report gives. A cell that one or two source households carry is set
    aside, and again among the rows left until no such cell is left, so every
    cell of every breakdown holds no reported row or three source households
    or more."""

    kept = np.asarray(carrying, dtype=bool).copy()
    while kept.any():
        thin = np.zeros(len(kept), dtype=bool)
        for codes in partitions:
            pairs = pd.DataFrame(
                {"cell": codes[kept], "source": source_code[kept]}
            ).drop_duplicates()
            held = np.bincount(pairs["cell"].to_numpy(), minlength=int(codes.max()) + 1)
            thin |= kept & (held[codes] < UK_DISCLOSURE_FLOOR)
        if not thin.any():
            break
        kept &= ~thin
    return kept


def _guarded(value: float, carriers: int, *, digits: int = 0) -> float | str:
    """A weighted figure, withheld where one or two source households carry
    it."""

    if 0 < int(carriers) < UK_DISCLOSURE_FLOOR:
        return UK_WITHHELD
    return round(float(value), digits)


def _status(gaps: Sequence[float], threshold: float | None) -> str:
    if not len(gaps):
        return "not_evaluated"
    if threshold is None:
        return "measured"
    return "within" if max(gaps) <= threshold else "outside"


def _joined(statuses: Sequence[str]) -> str:
    """One status for a check with two thresholds: the worse of the two."""

    for status in ("outside", "not_evaluated", "measured"):
        if status in statuses:
            return status
    return "within"


def _segments(rates: MarginRates, stratum: int) -> list[list[str]]:
    """The age bands of a stratum's pooled segments, by name."""

    segment = rates.row_segments[stratum]
    return [
        [AGE_BAND_IDS[index] for index in np.flatnonzero(segment == first)]
        for first in np.unique(segment)
        if (segment == first).sum() > 1
    ]


def _pooled_regions(rates: MarginRates, stratum: int) -> list[str]:
    return [
        PURCHASE_REGIONS[index]
        for index in np.flatnonzero(rates.column_pooled[stratum])
    ]


def _fit_payload(rates: MarginRates, stratum: int) -> dict[str, object]:
    """What a stratum's fit pooled and how well it met its margins. A pooled
    level is one that under ``minimum_source_households`` carry, or one HMRC
    states no figure for; the payload gives no count."""

    return {
        "pooled_age_bands": _segments(rates, stratum),
        "pooled_regions": _pooled_regions(rates, stratum),
        "below_minimum": bool(rates.below_minimum[stratum]),
        "without_households": bool(rates.without_units[stratum]),
        "raking_sweeps": int(rates.sweeps[stratum]),
        "raking_gap": float(f"{rates.gaps[stratum]:.3g}"),
    }


def _margin_check(
    label: str,
    expected: np.ndarray,
    target: np.ndarray,
    kept: np.ndarray,
    carriers: np.ndarray,
    threshold: float | None,
) -> dict[str, object]:
    """Expected against published purchases over the cells that keep their
    own factor and that three or more source households carry."""

    compared = kept & (carriers >= UK_DISCLOSURE_FLOOR) & (target > 0)
    gaps = np.abs(expected[compared] / target[compared] - 1.0)
    whole = float(target.sum())
    return {
        "compares": label,
        "threshold": threshold,
        "cells": int(compared.sum()),
        "cells_pooled_or_withheld": int((~compared & (target > 0)).sum()),
        "published_share_compared": round(float(target[compared].sum() / whole), 4)
        if whole > 0
        else None,
        "largest_relative_gap": float(f"{gaps.max():.3g}") if len(gaps) else None,
        "status": _status(gaps, threshold),
    }


def _receipts_check(
    label: str,
    names: Sequence[str],
    expected: np.ndarray,
    reference: np.ndarray,
    carriers: np.ndarray,
    thresholds: PurchaseCheckThresholds,
) -> dict[str, object]:
    """Expected main-home receipts against HMRC's, cell by cell and over the
    cells shown: those that hold reported rows (three source households or
    more, so) and that HMRC's figures leave a positive reference for."""

    shown = (carriers >= UK_DISCLOSURE_FLOOR) & np.isfinite(reference) & (reference > 0)
    cells = []
    gaps = []
    for index, name in enumerate(names):
        if not shown[index]:
            continue
        gap = float(expected[index] / reference[index] - 1.0)
        gaps.append(abs(gap))
        cells.append(
            {
                "cell": name,
                "expected": round(float(expected[index]), -3),
                "reference": round(float(reference[index]), -3),
                "relative_gap": round(gap, 4),
            }
        )
    total_expected = float(expected[shown].sum())
    total_reference = float(reference[shown].sum())
    total_gap = (
        abs(total_expected / total_reference - 1.0) if total_reference > 0 else None
    )
    statuses = [_status(gaps, thresholds.receipts_cell_gap)]
    if total_gap is not None:
        statuses.append(_status([total_gap], thresholds.receipts_total_gap))
    return {
        "compares": label,
        "cell_threshold": thresholds.receipts_cell_gap,
        "total_threshold": thresholds.receipts_total_gap,
        "cells": cells,
        "cells_not_shown": int((~shown).sum()),
        "total_over_cells_shown": {
            "expected": round(total_expected, -3),
            "reference": round(total_reference, -3),
            "relative_gap": None if total_gap is None else round(total_gap, 4),
        },
        "status": _joined(statuses),
    }


def main_residence_rates(
    households: pd.DataFrame,
    reference_ages: np.ndarray,
    weights: np.ndarray,
    sources: np.ndarray,
    facts: PurchaserFacts,
    *,
    columns: PurchaseColumns = DEFAULT_COLUMNS,
    minimum_sources: int = MINIMUM_SOURCE_HOUSEHOLDS,
    cap: float = PROBABILITY_CAP,
    additional_dwellings: str = ADDITIONAL_DWELLINGS,
    claim_window: tuple[float, float] = FIRST_PURCHASE_CLAIM_WINDOW,
) -> MainResidenceRates:
    """Each household's purchase probability and first purchase share, fitted
    at ``weights``.

    ``households`` holds the region, tenure and home value ``columns`` names;
    ``reference_ages``, ``weights`` and ``sources`` align with its rows: the
    reference person's age, the household weight and the source household,
    one spelling per source.
    """

    if not 0 < cap <= 1:
        raise ValueError("The probability cap must lie in (0, 1].")
    low, high = _claim_window(claim_window)
    rows = _layout(households, reference_ages, weights, sources, columns)
    weights, band, age, region_code = (
        rows.weights,
        rows.band,
        rows.age,
        rows.region_code,
    )
    carrying = rows.fitted & (weights > 0)
    bands, ages = len(PRICE_BAND_IDS), len(AGE_BANDS)

    # The probability: an age factor × a region factor in each price band.
    purchases = facts.main_home_purchases(additional_dwellings)
    age_share, region_share = _published_shares(facts)
    fit = fit_margin_rates(
        band[carrying],
        age[carrying],
        region_code[carrying],
        weights[carrying],
        rows.source_code[carrying],
        row_shares=age_share,
        column_shares=region_share,
        totals=purchases,
        minimum_sources=minimum_sources,
    )
    uncapped = np.where(rows.fitted, fit.rates(band, age, region_code), 0.0)
    fitted_probability = np.minimum(uncapped, cap)
    expected = weights * fitted_probability

    # The first purchase share: an age factor × a region factor, fitted on
    # the expected purchases of the homes a relief claim was needed for.
    in_window = carrying & (rows.value > low) & (rows.value <= high)
    one_stratum = np.zeros(len(weights), dtype=np.int64)
    first_fit = fit_margin_rates(
        one_stratum[in_window],
        age[in_window],
        region_code[in_window],
        expected[in_window],
        rows.source_code[in_window],
        row_shares=(facts.first_claims_by_age / np.nansum(facts.first_claims_by_age))[
            None, :
        ],
        column_shares=(facts.first_claims_by_region / facts.first_claims_all_regions)[
            None, :
        ],
        totals=np.array([facts.first_claims_all_regions]),
        minimum_sources=minimum_sources,
    )
    first_uncapped = np.where(
        rows.fitted, first_fit.rates(one_stratum, age, region_code), 0.0
    )
    fitted_share = np.minimum(first_uncapped, 1.0)

    # An owner outside England and Northern Ireland: the mean of the fitted
    # owners of its price band and age band (:data:`OUTSIDE_SDLT_REGIONS`).
    cell = band * ages + age
    by_cell = _weighted_means(
        cell[carrying], bands * ages, fitted_probability[carrying], weights[carrying]
    )
    by_band = _weighted_means(
        band[carrying], bands, fitted_probability[carrying], weights[carrying]
    )
    outside_probability = np.nan_to_num(
        np.where(np.isnan(by_cell[cell]), by_band[band], by_cell[cell])
    )
    share_by_age = _weighted_means(
        age[in_window], ages, fitted_share[in_window], expected[in_window]
    )
    share_overall = _weighted_means(
        one_stratum[in_window], 1, fitted_share[in_window], expected[in_window]
    )[0]
    outside_share = np.nan_to_num(
        np.where(np.isnan(share_by_age[age]), share_overall, share_by_age[age])
    )

    def households_in(mask: np.ndarray) -> int | str:
        return rounded_count(distinct_count(rows.sources, mask, weights))

    summary: dict[str, object] = {
        "parameters": {
            "minimum_source_households": int(minimum_sources),
            "probability_cap": float(cap),
            "outside_sdlt_regions": OUTSIDE_SDLT_REGIONS,
        },
        "households": {
            "age_band_pooled": households_in(carrying & fit.row_pooled[band, age]),
            "region_pooled": households_in(
                carrying & fit.column_pooled[band, region_code]
            ),
            "probability_capped": households_in(carrying & (uncapped > cap)),
            "first_purchase_share_capped": households_in(
                carrying & (first_uncapped > 1.0)
            ),
        },
        "by_price_band": [_fit_payload(fit, index) for index in range(bands)],
        "first_purchase_share": _fit_payload(first_fit, 0),
    }
    return MainResidenceRates(
        probability=np.where(rows.outside, outside_probability, fitted_probability),
        first_purchase_share=np.where(rows.outside, outside_share, fitted_share),
        kept_ages=~fit.row_pooled,
        kept_regions=~fit.column_pooled,
        summary=summary,
    )


def main_residence_purchase_report(
    households: pd.DataFrame,
    reference_ages: np.ndarray,
    weights: np.ndarray,
    sources: np.ndarray,
    facts: PurchaserFacts,
    probability: np.ndarray,
    first_purchase_share: np.ndarray,
    *,
    columns: PurchaseColumns = DEFAULT_COLUMNS,
    additional_dwellings: str = ADDITIONAL_DWELLINGS,
    claim_window: tuple[float, float] = FIRST_PURCHASE_CLAIM_WINDOW,
    charges: MainHomeCharges | None = None,
    calibration_charges: MainHomeCharges | None = None,
    calibration_year: int | None = None,
    thresholds: PurchaseCheckThresholds = CHECK_THRESHOLDS,
    rates: MainResidenceRates | None = None,
) -> dict[str, object]:
    """The two columns against HMRC's tables, at ``weights``.

    ``probability`` and ``first_purchase_share`` are the households' two
    columns, however they were made. With ``rates``, the fit that made them
    at these ``weights``, the purchases are held to ``margin_gap`` over what
    the fit kept, and the report says what it pooled and capped. Without it
    (other weights, the solved ones) the price band totals are held to
    ``drift_gap`` and the age and region cells are measured. ``charges``
    gives the two main-home charges at :data:`CHARGES_PERIOD`'s schedule;
    without it the receipts checks are not evaluated. ``calibration_charges``
    gives the same two charges at ``calibration_year``'s schedule, the one
    the weight solve's SDLT target is charged at; with it the report measures
    what the first purchase share decides in the price bands at or below the
    claim window (:data:`SHARE_BELOW_WINDOW_CHECK`). The two purchase draws
    are read only where ``households`` carries them.
    """

    if (calibration_charges is None) != (calibration_year is None):
        raise ValueError("The calibration year and its charges go together.")
    if calibration_year is not None and type(calibration_year) is not int:
        raise ValueError("The calibration year must be a year.")
    low, high = _claim_window(claim_window)
    rows = _layout(households, reference_ages, weights, sources, columns)
    weights, band, age, region_code = (
        rows.weights,
        rows.band,
        rows.age,
        rows.region_code,
    )
    sources, source_code, value = rows.sources, rows.source_code, rows.value
    probability = np.asarray(probability, dtype=float)
    first_share = np.asarray(first_purchase_share, dtype=float)
    if not (len(probability) == len(first_share) == len(weights)):
        raise ValueError("The two columns do not align with the households.")
    for name, column in (
        ("purchase probability", probability),
        ("first purchase share", first_share),
    ):
        if not np.all(np.isfinite(column)) or np.any((column < 0) | (column > 1)):
            raise ValueError(f"The {name} must lie in [0, 1].")
    carrying = rows.fitted & (weights > 0)
    expected = weights * probability
    first_expected = expected * first_share
    purchases = facts.main_home_purchases(additional_dwellings)
    age_share, region_share = _published_shares(facts)

    def households_in(mask: np.ndarray) -> int | str:
        return rounded_count(distinct_count(sources, mask, weights))

    def carriers(selected: np.ndarray, shape: tuple[int, ...], *codes: np.ndarray):
        """Distinct source households of ``selected`` in each cell of ``shape``."""

        pairs = pd.DataFrame(
            {
                "cell": np.ravel_multi_index(tuple(c[selected] for c in codes), shape),
                "source": source_code[selected],
            }
        ).drop_duplicates()
        return np.bincount(
            pairs["cell"].to_numpy(), minlength=int(np.prod(shape))
        ).reshape(shape)

    def totals(
        selected: np.ndarray,
        shape: tuple[int, ...],
        amounts: np.ndarray,
        *codes: np.ndarray,
    ) -> np.ndarray:
        return np.bincount(
            np.ravel_multi_index(tuple(c[selected] for c in codes), shape),
            weights=amounts[selected],
            minlength=int(np.prod(shape)),
        ).reshape(shape)

    bands, regions = len(PRICE_BAND_IDS), len(PURCHASE_REGIONS)
    by_age, by_region = (bands, len(AGE_BANDS)), (bands, regions)

    # The purchases, over every carrying row of England and Northern Ireland.
    # The checks give a count of cells and the largest gap, and no cell's
    # figure. At the fit's weights they read what the fit kept; at other
    # weights the price band totals are judged and the cells measured.
    fitted_here = rates is not None
    everything = np.ones(by_age, dtype=bool), np.ones(by_region, dtype=bool)
    kept_ages, kept_regions = (
        (rates.kept_ages, rates.kept_regions) if fitted_here else everything
    )
    cell_threshold = thresholds.margin_gap if fitted_here else None
    checks: dict[str, object] = {
        "purchases_by_price_band": _margin_check(
            "expected purchases against HMRC's main-home purchases",
            totals(carrying, (bands,), expected, band),
            purchases,
            np.ones(bands, dtype=bool),
            carriers(carrying, (bands,), band),
            thresholds.margin_gap if fitted_here else thresholds.drift_gap,
        ),
        "purchases_by_price_band_and_age": _margin_check(
            "expected purchases against Table 7's, without the additional dwellings",
            totals(carrying, by_age, expected, band, age),
            purchases[:, None] * np.nan_to_num(age_share),
            kept_ages,
            carriers(carrying, by_age, band, age),
            cell_threshold,
        ),
        "purchases_by_price_band_and_region": _margin_check(
            "expected purchases against Table 5a's shares of the same purchases",
            totals(carrying, by_region, expected, band, region_code),
            np.nan_to_num(purchases[:, None] * region_share),
            kept_regions,
            carriers(carrying, by_region, band, region_code),
            cell_threshold,
        ),
    }

    # The receipts' references. A region's is its Table 5a receipts, which
    # count every buyer, at individuals' main-home share of the price band's;
    # it is compared over the price bands with a positive reference that HMRC
    # states for the region. The other rows of those price bands form one
    # cell of the regional breakdown, and the rows of the price bands with no
    # positive reference another, so that the breakdown covers every row.
    reference = facts.main_home_receipts(additional_dwellings)
    scaled = (
        facts.receipts_by_region
        * (np.maximum(reference, 0.0) / facts.receipts_all_regions)[:, None]
    )
    compared_band = (reference > 0)[band]
    stated = np.isfinite(scaled)[band, region_code] & compared_band
    receipts_cell = np.where(
        stated, region_code, np.where(compared_band, regions, regions + 1)
    )
    reported = _reported_rows(carrying, source_code, band, region_code, receipts_cell)
    band_carriers = carriers(reported, (bands,), band)
    band_shown = band_carriers >= UK_DISCLOSURE_FLOOR
    expected_by_band = totals(reported, (bands,), expected, band)
    held_bands = carriers(carrying, (bands,), band) > 0

    receipts_checks = (
        "expected_receipts_by_price_band",
        "expected_receipts_by_region",
        "expected_against_realised_draw",
    )
    drawn = {columns.purchased, columns.first_home} <= set(households.columns)
    facts_charges: tuple[np.ndarray, np.ndarray] | None = None
    if charges is None:
        for name in receipts_checks:
            checks[name] = {
                "status": "not_evaluated",
                "reason": "no main-home charge schedule was supplied",
            }
    else:
        first_charge, other_charge = (
            np.asarray(charge, dtype=float) for charge in charges(value)
        )
        facts_charges = first_charge, other_charge
        receipts = (
            first_expected * first_charge + (expected - first_expected) * other_charge
        )
        checks["expected_receipts_by_price_band"] = _receipts_check(
            "expected main-home SDLT against individuals' receipts in Table 8a, "
            "without the receipts on their additional dwellings (Table 6b's, "
            "before refunds, at the households' share)",
            PRICE_BAND_IDS,
            totals(reported, (bands,), receipts, band),
            reference,
            band_carriers,
            thresholds,
        )
        within = reported & stated
        checks["expected_receipts_by_region"] = _receipts_check(
            "expected main-home SDLT against Table 5a's receipts at individuals' "
            "main-home share of each price band, over the price bands HMRC "
            "states for the region",
            PURCHASE_REGIONS,
            totals(within, (regions,), receipts, region_code),
            np.where(np.isfinite(scaled) & (reference > 0)[:, None], scaled, 0.0).sum(
                axis=0
            ),
            carriers(within, (regions,), region_code),
            thresholds,
        )
        if drawn:
            bought = households[columns.purchased].to_numpy(dtype=bool) & rows.in_area
            first_home = households[columns.first_home].to_numpy(dtype=bool)
            paid = weights * np.where(
                bought, np.where(first_home, first_charge, other_charge), 0.0
            )
            payers = distinct_count(sources, paid > 0)
            realised = float(paid.sum())
            total = float(receipts[reported].sum())
            checks["expected_against_realised_draw"] = {
                "compares": (
                    "total expected main-home SDLT against the purchase draw's, "
                    "at the same weights and schedule"
                ),
                "threshold": None,
                "expected": round(total, -3),
                "realised": _guarded(realised, payers, digits=-3),
                "ratio": _guarded(total / realised, payers, digits=4)
                if realised > 0
                else None,
                "status": "measured" if realised > 0 else "not_evaluated",
            }
        else:
            checks["expected_against_realised_draw"] = {
                "status": "not_evaluated",
                "reason": "the households carry no purchase draw",
            }

    # What the first purchase share decides at or below the claim window,
    # at the calibration year's schedule. The rows are those of the price
    # bands that lie wholly at or below the window, so the figures break down
    # the same rows as the price band table.
    whole_below = np.zeros(bands, dtype=bool)
    whole_below[: len(PRICE_BAND_UPPER_BOUNDS)] = (
        np.asarray(PRICE_BAND_UPPER_BOUNDS) <= low
    )
    below = reported & whole_below[band]
    if calibration_charges is None:
        checks[SHARE_BELOW_WINDOW_CHECK] = {
            "status": "not_evaluated",
            "reason": "no charge schedule of the calibration year was supplied",
        }
    elif not below.any():
        checks[SHARE_BELOW_WINDOW_CHECK] = {
            "status": "not_evaluated",
            "reason": "no reported household is in a price band at or below "
            "the claim window",
        }
    else:
        first_due, other_due = (
            np.asarray(charge, dtype=float) for charge in calibration_charges(value)
        )
        others_expected = expected - first_expected
        # The three figures are sums of three parts: what every buyer owes as
        # a first-time buyer, and what the relief saves the first purchases
        # and the other purchases. A figure is given only where no part, and
        # no part of the gap to the facts' schedule, is carried by one or two
        # source households, so no two figures differ by so few. A part is
        # carried where its purchases are positive and its charge is not nil
        # to the penny.
        parts = [
            (expected, first_due),
            (first_expected, other_due - first_due),
            (others_expected, other_due - first_due),
        ]
        if facts_charges is not None:
            parts += [
                (first_expected, first_due - facts_charges[0]),
                (others_expected, other_due - facts_charges[1]),
            ]
        thin = any(
            0
            < len(
                np.unique(
                    source_code[below & (bought > 0) & (np.round(charge, 2) != 0)]
                )
            )
            < UK_DISCLOSURE_FLOOR
            for bought, charge in parts
        )

        def due(amounts: np.ndarray) -> float | str:
            return UK_WITHHELD if thin else round(float(amounts[below].sum()), -3)

        checks[SHARE_BELOW_WINDOW_CHECK] = {
            "compares": (
                "expected main-home SDLT in the price bands at or below the "
                "claim window, at the calibration year's schedule: with the "
                "fitted first purchase share, with no first purchase and with "
                "first purchases only"
            ),
            "threshold": None,
            "calibration_year": calibration_year,
            "price_bands": [
                PRICE_BAND_IDS[index] for index in np.flatnonzero(whole_below)
            ],
            "households": households_in(below),
            "expected_purchases": round(float(expected[below].sum())),
            "with_the_fitted_share": due(
                first_expected * first_due + others_expected * other_due
            ),
            "with_no_first_purchase": due(expected * other_due),
            "with_first_purchases_only": due(expected * first_due),
            "status": "measured",
        }

    # The purchase draw's buyers beside the expected ones, in England and
    # Northern Ireland, where the households carry the draw.
    realised_purchases: object = None
    if drawn:
        buyers = (
            households[columns.purchased].to_numpy(dtype=bool)
            & rows.in_area
            & (weights > 0)
        )
        realised_purchases = _guarded(
            float(weights[buyers].sum()), distinct_count(sources, buyers)
        )

    outside = rows.outside & (weights > 0)
    reported_weight = float(weights[reported].sum())
    in_window = reported & (value > low) & (value <= high)
    window_carriers = len(np.unique(source_code[in_window]))
    window_expected = float(expected[in_window].sum())
    # Table 7's purchases before the additional dwellings are taken out, so
    # the report shows how far the main-home figure rests on that allocation.
    with_dwellings = facts.main_home_purchases("included")
    by_price_band = [
        {
            "price_band": PRICE_BAND_IDS[index],
            "published_purchases": round(float(purchases[index])),
            "published_purchases_with_additional_dwellings": round(
                float(with_dwellings[index])
            ),
            "expected_purchases": UK_WITHHELD
            if held_bands[index] and not band_shown[index]
            else round(float(expected_by_band[index])),
        }
        for index in range(bands)
    ]
    report: dict[str, object] = {
        "schema_version": 1,
        "kind": "uk_main_residence_purchase_report",
        "method": METHOD_VERSION,
        "columns": [PROBABILITY_COLUMN, FIRST_PURCHASE_SHARE_COLUMN],
        "facts": {
            "source_vintage": FACTS_SOURCE_VINTAGE,
            "mapped_build_period": FACTS_BUILD_PERIOD,
            "resources_sha256": dict(facts.digests),
        },
        "parameters": {
            "purchaser_age": "household_reference_person",
            "additional_dwellings": additional_dwellings,
            "first_purchase_claim_window": [low, high],
            "minimum_consideration": HMRC_SDLT_MINIMUM_CONSIDERATION,
            "charges_period": CHARGES_PERIOD if charges is not None else None,
            "calibration_year": calibration_year,
        },
        "weights": "the_fit's" if fitted_here else "other_than_the_fit's",
        "counted_in": "distinct_source_households",
        "counted_among": "every_row_of_positive_weight",
        "disclosure_floor": UK_DISCLOSURE_FLOOR,
        "households": {
            "eligible": households_in(carrying),
            "without_reference_person": households_in(
                rows.candidate & ~np.isfinite(rows.ages)
            ),
            # Eligible households no weighted figure below covers.
            "not_reported": households_in(carrying & ~reported),
            "outside_sdlt_regions": households_in(outside),
        },
        # Every weighted figure of England and Northern Ireland from here on
        # covers the reported rows.
        "probability": {
            "weighted_households": round(reported_weight),
            "mean_probability": round(
                float(expected[reported].sum()) / reported_weight, 5
            )
            if reported_weight > 0
            else None,
            "published_purchases": round(float(purchases[band_shown].sum())),
            "published_purchases_with_additional_dwellings": round(
                float(with_dwellings[band_shown].sum())
            ),
            "expected_purchases": round(float(expected_by_band.sum())),
            "realised_purchases": realised_purchases,
            "by_price_band": by_price_band,
            # Outside HMRC's tables, so beside no published figure.
            "expected_purchases_outside_sdlt_regions": _guarded(
                float(expected[outside].sum()),
                len(np.unique(source_code[outside])),
            ),
        },
        "first_purchase_share": {
            "published_claims": round(float(facts.first_claims_all_regions)),
            "expected_claims": _guarded(
                float(first_expected[in_window].sum()), window_carriers
            ),
            "households_in_claim_window": households_in(in_window),
            "mean_share_in_claim_window": _guarded(
                float(first_expected[in_window].sum()) / window_expected,
                window_carriers,
                digits=4,
            )
            if window_expected > 0
            else None,
        },
        "checks": checks,
        "report_only": True,
    }
    if rates is not None:
        summary = rates.summary
        report["parameters"].update(summary["parameters"])
        report["households"].update(summary["households"])
        for entry, fitted in zip(by_price_band, summary["by_price_band"], strict=True):
            entry.update(fitted)
        report["first_purchase_share"].update(summary["first_purchase_share"])
    return report


def main_residence_operation_parameters() -> dict[str, object]:
    """The main home's part of the property purchases stage's reviewed
    operation, which the manifest carries verbatim."""

    return {
        "method": METHOD_VERSION,
        "outputs": list(MAIN_RESIDENCE_OUTPUT_COLUMNS),
        "eligibility": (
            "an owner household with a reference person whose main home is "
            "worth at least minimum_price"
        ),
        "purchaser_age": "household_reference_person",
        "probability": (
            "within each price band, an age band factor times a region factor, "
            "raked so that the weighted expected purchases of the owners in the "
            "fit regions meet the published purchases by age band and by "
            "region; an age band or region carried by fewer than "
            "minimum_source_households distinct source households in a price "
            "band is pooled; cut at probability_cap"
        ),
        "first_purchase_share": (
            "an age band factor times a region factor, raked on the expected "
            "purchases of the homes in first_purchase_claim_window so that the "
            "expected first purchases meet the published relief claims by age "
            "band and by region; pooled as the probability; cut at 1"
        ),
        "outside_fit_regions": OUTSIDE_SDLT_REGIONS,
        "additional_dwellings": ADDITIONAL_DWELLINGS,
        "minimum_source_households": MINIMUM_SOURCE_HOUSEHOLDS,
        "probability_cap": PROBABILITY_CAP,
        "first_purchase_claim_window": list(FIRST_PURCHASE_CLAIM_WINDOW),
        "weights": (
            "within each geographic clone, at the clone count times the spine "
            "design weights"
        ),
        "draws": {
            flag: {"below": rate, "salt": flag, "seed": DRAW_SEED}
            for flag, rate in (
                (FIRST_HOME_COLUMN, FIRST_PURCHASE_SHARE_COLUMN),
                (PURCHASED_COLUMN, PROBABILITY_COLUMN),
            )
        },
        "targets": (
            "Table 7 individuals' residential purchases by price band and age "
            "band, and Table 5a's regional shares of each price band, less the "
            "additional dwellings this stage allocates to households; Tables 9a "
            "and 9d First Time Buyers' Relief claims by region and by age band; "
            "2024-25"
        ),
    }


@dataclass(frozen=True)
class MainResidenceDraws:
    """The main home's four columns, in the households' row order, and the
    stage's report."""

    probability: np.ndarray
    first_purchase_share: np.ndarray
    purchased: np.ndarray
    first_home: np.ndarray
    receipt: dict[str, object]

    def columns(self) -> dict[str, np.ndarray]:
        return {
            PROBABILITY_COLUMN: self.probability,
            FIRST_PURCHASE_SHARE_COLUMN: self.first_purchase_share,
            PURCHASED_COLUMN: self.purchased,
            FIRST_HOME_COLUMN: self.first_home,
        }


def _relative_gap(report: Mapping[str, Any]) -> float | None:
    """The report's largest gap of expected purchases by price band."""

    gap = report["checks"]["purchases_by_price_band"]["largest_relative_gap"]
    return None if gap is None else float(gap)


def _draw_deviation(report: Mapping[str, Any]) -> float | None:
    """The drawn buyers' relative deviation from the expected purchases, where
    the report gives both."""

    probability = report["probability"]
    drawn, expected = (
        probability["realised_purchases"],
        probability["expected_purchases"],
    )
    if isinstance(drawn, str) or drawn is None or not expected:
        return None
    return abs(float(drawn) / float(expected) - 1.0)


def draw_main_residence_purchases(
    households: pd.DataFrame,
    reference_ages: np.ndarray,
    weights: np.ndarray,
    sources: np.ndarray,
    household_ids: np.ndarray,
    strata: Sequence[ReplicateStratum],
    facts: PurchaserFacts,
    *,
    columns: PurchaseColumns = DEFAULT_COLUMNS,
) -> MainResidenceDraws:
    """The main home's rates, fitted within each clone, and the two flags.

    ``strata`` are the households of each geographic clone
    (``clone_strata``). Each clone's rates are fitted on that clone's
    households alone, at the weights of a one-clone spine, as the stage's
    prices are (microcosm#1815), so that every clone's expected purchases
    meet HMRC's and clone 0's rates do not move with the other clones.

    A household buys where the identity-keyed uniform at
    :data:`PURCHASED_COLUMN` is below its probability, and buys as a first
    purchase where the one at :data:`FIRST_HOME_COLUMN` is below its first
    purchase share: two independent streams, so among the buyers of a cell
    the expected share of first purchases is the cell's share. A household
    that does not buy keeps its first purchase flag, which the engine reads
    only with a purchase.

    The receipt is clone 0's report at one-clone weights. With more than one
    clone it has a ``clones`` block: over the clones whose reports give the
    figures, the largest relative gap of expected purchases by price band and
    the largest relative deviation of the drawn buyers from the expected
    purchases. No check judges it.
    """

    weights = np.asarray(weights, dtype=float)
    ages = np.asarray(reference_ages, dtype=float)
    sources = np.asarray(sources)
    ids = np.asarray(household_ids)
    count = len(households)
    if not (len(weights) == len(ages) == len(sources) == len(ids) == count):
        raise ValueError(
            "The ages, weights, sources and ids do not align with the households."
        )
    if pd.Index(ids).has_duplicates:
        raise ValueError("A household id repeats; the draws are keyed by it.")
    probability = np.zeros(count, dtype=float)
    share = np.zeros(count, dtype=float)
    fits: list[tuple[ReplicateStratum, MainResidenceRates]] = []
    for stratum in strata:
        rows = stratum.rows
        rates = main_residence_rates(
            households.iloc[rows],
            ages[rows],
            weights[rows] * stratum.weight_factor,
            sources[rows],
            facts,
            columns=columns,
        )
        probability[rows] = rates.probability
        share[rows] = rates.first_purchase_share
        fits.append((stratum, rates))
    purchased = (
        stable_identity_uniforms(ids, seed=DRAW_SEED, salt=PURCHASED_COLUMN)
        < probability
    )
    first_home = (
        stable_identity_uniforms(ids, seed=DRAW_SEED, salt=FIRST_HOME_COLUMN) < share
    )

    drawn = households.assign(
        **{columns.purchased: purchased, columns.first_home: first_home}
    )
    first: dict[str, object] | None = None
    gaps: list[float] = []
    deviations: list[float] = []
    for stratum, rates in fits:
        rows = stratum.rows
        report = main_residence_purchase_report(
            drawn.iloc[rows],
            ages[rows],
            weights[rows] * stratum.weight_factor,
            sources[rows],
            facts,
            rates.probability,
            rates.first_purchase_share,
            columns=columns,
            rates=rates,
        )
        gaps.extend(gap for gap in (_relative_gap(report),) if gap is not None)
        deviations.extend(gap for gap in (_draw_deviation(report),) if gap is not None)
        if stratum.replicate == 0:
            first = report
    if first is None:
        raise ValueError("The property purchases stage found no geographic clone 0.")
    receipt: dict[str, object] = {
        **first,
        "draws": {
            flag: {"below": rate, "salt": flag, "seed": DRAW_SEED}
            for flag, rate in (
                (FIRST_HOME_COLUMN, FIRST_PURCHASE_SHARE_COLUMN),
                (PURCHASED_COLUMN, PROBABILITY_COLUMN),
            )
        },
    }
    if len(fits) > 1:
        receipt["clones"] = {
            "fit": (
                "each geographic clone's rates fitted on their own at one-clone "
                "weights; the figures given are clone 0's"
            ),
            "largest_price_band_relative_gap": max(gaps) if gaps else None,
            "largest_drawn_purchases_relative_deviation": float(
                f"{max(deviations):.3g}"
            )
            if deviations
            else None,
        }
    return MainResidenceDraws(
        probability=probability,
        first_purchase_share=share,
        purchased=purchased,
        first_home=first_home,
        receipt=receipt,
    )
