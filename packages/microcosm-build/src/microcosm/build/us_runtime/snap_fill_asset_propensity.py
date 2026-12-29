"""SNAP fill order by SPM-unit income and household liquid assets.

The 2023 SIPP December household is SSUID with ERESIDENCEID (Users' Guide,
section 3.4). Take its state, weight and household fields from the first PNUM,
sum members' bank, stock and bond assets and count receipt if any member
reports SNAP during the year. Use only states with no BBCE asset test and a
gross limit of at least 200% in December 2022, the survey reference December.

Measure joint receipt on households of one or two. Eligible households this
small get at least the minimum benefit (policyengine-us 2.180.7,
``gov.usda.snap.min_allotment.maximum_household_size``, 7 CFR 273.10(e)(2)(ii)(C)).
Larger eligible households can receive zero, so their receipt near the limit
understates take-up among positive-benefit units. Record their income
gradient for comparison only. At 200% of poverty or more, a household mostly
qualifies through an elderly or disabled member or in a month with lower
income, so SIPP receipt there mixes eligibility with take-up. That band takes
the smallest of the three lower-income factors for its asset band. This is an
assumption: take-up at 200% or more is no higher than at any lower income with
the same assets.

SIPP's monthly THTOTINC less members' TPTRNINC removes means-tested cash
transfers (including SSI, TANF, GA and Veterans Pension). RHPOV counts every
household member under 18 as a child, related to the reference person or not,
and the frame's threshold counts children the same way.

The frame uses the annual income amounts it carries, which no reform changes.
They stand in for reported income: building the base splits, imputes, prunes
or rescales some amounts, interest among them. They can still include Veterans
Pension within veterans' benefits. Assets are the household's imputed liquid
assets, including the existing single-person SIPP asset imputation limitation
(#1215). Both sides count income and threshold in whole cents, so income
exactly on a band edge lands in the band above it.

Releases built before the joint table recorded one factor per asset band. The
ACS local lane reads its donor release's record back
(``snap_fill_asset_propensity_from_record``), so a donor that recorded that
shape still orders its ACS units by those asset-only factors
(``SnapFillAssetOnlyPropensity``), as it ordered its own.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.alimony import US_ASEC_OTHER_INCOME_OUTPUT_COLUMNS
from microcosm.build.us_runtime.population_structure_holdout import (
    SOCIAL_SECURITY_COMPONENTS,
)
from microcosm.build.us_runtime.retirement_distributions import (
    US_RETIREMENT_DISTRIBUTION_OUTPUT_COLUMNS,
)
from microcosm.calibrate.geography_constants import US_STATE_POSTAL_TO_NUMERIC_FIPS
from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "SIPP_2023_REFERENCE_DECEMBER",
    "SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS",
    "SNAP_FILL_ASSET_BAND_EDGES",
    "SNAP_FILL_ASSET_BAND_LABELS",
    "SNAP_FILL_INCOME_BAND_EDGES",
    "SNAP_FILL_INCOME_BAND_LABELS",
    "SNAP_FILL_MIN_HOUSEHOLDS",
    "SNAP_FILL_INCOME_COLUMNS",
    "SNAP_FILL_LIQUID_ASSET_COLUMNS",
    "SNAP_FILL_PERSON_INPUT_COLUMNS",
    "SNAP_FILL_ASSET_ONLY_SHAPE",
    "SNAP_FILL_JOINT_SHAPE",
    "SnapFillAssetOnlyPropensity",
    "SnapFillAssetPropensity",
    "measure_snap_fill_asset_propensity",
    "snap_bbce_measurement_state_fips",
    "snap_fill_asset_propensity_from_record",
    "snap_fill_propensity_shape",
    "us_snap_fill_income_columns",
    "us_snap_unit_fill_propensity",
    "us_snap_unit_income_ratio",
]

#: December of the 2023 SIPP's reference year: its questions refer to January
#: through December 2022 (2023 SIPP Users' Guide, section 1.5.3).
SIPP_2023_REFERENCE_DECEMBER = "2022-12-01"

SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS: tuple[str, ...] = (
    "SSUID",
    "PNUM",
    "MONTHCODE",
    "ERESIDENCEID",
    "WPFINWGT",
    "TEHC_ST",
    "THTOTINC",
    "TPTRNINC",
    "RHPOV",
    "RSNAP_YRYN",
    "TVAL_BANK",
    "TVAL_STMF",
    "TVAL_BOND",
)

#: Household liquid-asset bands, dollars, left-closed.
SNAP_FILL_ASSET_BAND_EDGES: tuple[float, ...] = (
    0.0,
    250.0,
    1_000.0,
    3_000.0,
    10_000.0,
    50_000.0,
    math.inf,
)
SNAP_FILL_ASSET_BAND_LABELS: tuple[str, ...] = (
    "under_250",
    "250_to_1k",
    "1k_to_3k",
    "3k_to_10k",
    "10k_to_50k",
    "50k_plus",
)
#: Income as a share of the poverty threshold, left-closed.
SNAP_FILL_INCOME_BAND_EDGES = (-math.inf, 1.0, 1.3, 2.0, math.inf)
SNAP_FILL_INCOME_BAND_LABELS = ("under_100", "100_to_130", "130_to_200", "200_plus")
SNAP_FILL_MIN_HOUSEHOLDS = 30

_RECEIPT_YES = 1.0
_LIQUID_SIPP_COLUMNS = ("TVAL_BANK", "TVAL_STMF", "TVAL_BOND")
#: SIPP amounts the measurement adds up by household. A missing one reads as
#: zero; a present one must be a finite number.
_SIPP_AMOUNT_COLUMNS = ("TPTRNINC", *_LIQUID_SIPP_COLUMNS)
#: SIPP fields that place and weight a household. One without all three is left
#: out of the measurement.
_SIPP_HOUSEHOLD_COLUMNS = ("THTOTINC", "RHPOV", "WPFINWGT")
#: The imputed person assets the SNAP fill adds up as each unit's liquid
#: assets; the fill refuses a frame without one.
SNAP_FILL_LIQUID_ASSET_COLUMNS = ("bank_account_assets", "stock_assets", "bond_assets")
#: What is read from a column that can hold anything: text, and real numbers of
#: at most 64 bits (``np.float64`` is a ``float``).
_READABLE_SCALARS = (str, int, float, np.integer, np.bool_, np.float16, np.float32)


@dataclass(frozen=True)
class _Receipt:
    households: int
    weight: float
    rate: float | None


@dataclass(frozen=True)
class SnapFillAssetPropensity:
    """One joint table in income-major, then asset-major order."""

    factors: tuple[float, ...]
    cells: tuple[_Receipt, ...]
    small: tuple[_Receipt, ...]
    large: tuple[_Receipt, ...]
    state_fips: tuple[int, ...]
    min_households: int
    reference_rate: float | None
    #: The measurement's descriptions as a stored record carried them (read
    #: back from a donor release), so a table read from a record writes the
    #: donor's own text. None for a table measured here, which writes this
    #: module's.
    provenance: Mapping[str, str] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        n = len(SNAP_FILL_INCOME_BAND_LABELS) * len(SNAP_FILL_ASSET_BAND_LABELS)
        if len(self.factors) != n or len(self.cells) != n:
            raise ValueError(f"SNAP fill propensity needs {n} joint cells.")
        if not all(math.isfinite(f) and f > 0 for f in self.factors):
            raise ValueError(
                "SNAP fill propensity factors must be positive and finite."
            )

    def factor_for(
        self, liquid_assets: np.ndarray, income_ratio: np.ndarray
    ) -> np.ndarray:
        """Look up both attributes once. Missing or negative assets read as zero."""
        assets = np.nan_to_num(liquid_assets, nan=0.0)
        a = _bands(assets, SNAP_FILL_ASSET_BAND_EDGES)
        i = _bands(income_ratio, SNAP_FILL_INCOME_BAND_EDGES)
        return np.asarray(self.factors)[i * len(SNAP_FILL_ASSET_BAND_LABELS) + a]

    def record(self) -> dict[str, object]:
        """The joint probabilities, denominators and comparison-only gradients."""
        bands = []
        for index, (cell, factor) in enumerate(
            zip(self.cells, self.factors, strict=True)
        ):
            i, a = divmod(index, len(SNAP_FILL_ASSET_BAND_LABELS))
            bands.append(
                {
                    "income_band": SNAP_FILL_INCOME_BAND_LABELS[i],
                    "asset_band": SNAP_FILL_ASSET_BAND_LABELS[a],
                    "factor": factor,
                    "donor_households": cell.households,
                    "weight": cell.weight,
                    "observed_receipt": cell.rate,
                    "fallback": _fallback(i, cell, self.min_households),
                }
            )
        described = {
            "basis": (
                "2023 SIPP December one- and two-person households in BBCE states "
                "with no asset test and a gross limit of at least 200%. Weighted "
                "annual SNAP receipt in each joint cell divided by receipt across "
                "supported cells below 200%. Below 200%, sparse and zero-receipt "
                "cells use the lesser of 1 and the smallest positive measured "
                "factor. "
                "At 200% and above, each asset band takes the smallest of its "
                "three lower-income factors. This is an assumption, because "
                "households there mostly qualify through an elderly or disabled "
                "member or in a month with lower income, so SIPP receipt mixes "
                "eligibility with take-up."
            ),
            "income": (
                "SIPP (THTOTINC - sum(TPTRNINC)) / RHPOV for December. "
                "SPM units use the annual income amounts the frame carries "
                "and 2024 Census poverty thresholds. Both are counted in whole "
                "cents. Veterans Pension may remain in veterans' benefits."
            ),
            "reference_december": SIPP_2023_REFERENCE_DECEMBER,
            "weight": "WPFINWGT of the member with the lowest PNUM",
            "receipt": "any member with RSNAP_YRYN == 1",
            "minimum_benefit_size_parameter": (
                "gov.usda.snap.min_allotment.maximum_household_size"
            ),
        }
        if self.provenance is not None:
            described = dict(self.provenance)
        return {
            **described,
            "reference_rate": self.reference_rate,
            "state_fips": list(self.state_fips),
            "min_households": self.min_households,
            "bands": bands,
            "income_gradients": [
                {
                    "income_band": label,
                    "one_or_two": asdict(small),
                    "three_or_more_comparison_only": asdict(large),
                }
                for label, small, large in zip(
                    SNAP_FILL_INCOME_BAND_LABELS, self.small, self.large, strict=True
                )
            ],
        }


@dataclass(frozen=True)
class SnapFillAssetOnlyPropensity:
    """One factor per household liquid-asset band, as older releases recorded it.

    Releases built before the joint table measured receipt by asset band over
    the receipt each household's income band predicted, and recorded the
    factors in this shape. Only :func:`snap_fill_asset_propensity_from_record`
    builds one, for an ACS local build whose donor release recorded it.
    """

    factors: tuple[float, ...]
    donor_households: tuple[int, ...]
    observed_receipt: tuple[float, ...]
    expected_receipt: tuple[float, ...]
    state_fips: tuple[int, ...]
    min_households: int = SNAP_FILL_MIN_HOUSEHOLDS
    asset_band_edges: tuple[float, ...] = SNAP_FILL_ASSET_BAND_EDGES
    asset_band_labels: tuple[str, ...] = SNAP_FILL_ASSET_BAND_LABELS
    reference_december: str = SIPP_2023_REFERENCE_DECEMBER
    neutral_bands: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        n = len(self.asset_band_labels)
        if len(self.asset_band_edges) != n + 1:
            raise ValueError("SNAP fill asset bands need one more edge than labels.")
        for name in (
            "factors",
            "donor_households",
            "observed_receipt",
            "expected_receipt",
        ):
            if len(getattr(self, name)) != n:
                raise ValueError(f"SNAP fill propensity {name} must have {n} values.")
        if not all(math.isfinite(f) and f > 0.0 for f in self.factors):
            raise ValueError(
                "SNAP fill propensity factors must be positive and finite."
            )

    def factor_for(self, liquid_assets: np.ndarray) -> np.ndarray:
        """Each value's band factor; negative or missing assets read as zero."""
        values = np.nan_to_num(np.asarray(liquid_assets, dtype=np.float64), nan=0.0)
        values = np.maximum(values, 0.0)
        bands = np.searchsorted(self.asset_band_edges, values, side="right") - 1
        bands = np.clip(bands, 0, len(self.factors) - 1)
        return np.asarray(self.factors, dtype=np.float64)[bands]

    def record(self) -> dict[str, object]:
        """The diagnostics record: what the stage divided draws by, and why."""
        return {
            "basis": (
                "2023 SIPP December households under 200% of poverty in states "
                "whose BBCE has no asset test; receipt by liquid-asset band over "
                "receipt expected at each household's income-band rate"
            ),
            "reference_december": self.reference_december,
            "state_fips": list(self.state_fips),
            "min_households": self.min_households,
            "neutral_bands": list(self.neutral_bands),
            "bands": [
                {
                    "band": label,
                    "lower": self.asset_band_edges[index],
                    "upper": (
                        None
                        if math.isinf(self.asset_band_edges[index + 1])
                        else self.asset_band_edges[index + 1]
                    ),
                    "factor": self.factors[index],
                    "donor_households": self.donor_households[index],
                    "observed_receipt": self.observed_receipt[index],
                    "expected_receipt": self.expected_receipt[index],
                }
                for index, label in enumerate(self.asset_band_labels)
            ],
        }


def _bands(values: np.ndarray, edges: tuple[float, ...]) -> np.ndarray:
    return np.searchsorted(edges[1:-1], values, side="right")


#: The keys of each stored record shape, exactly: the joint table's record,
#: its cells, its income gradients and their receipts, then the asset-only
#: record every release before the joint table wrote, and its bands. The
#: reader refuses any other key set rather than guess which shape it meant.
_JOINT_RECORD_KEYS = frozenset(
    {
        "basis",
        "income",
        "reference_december",
        "weight",
        "receipt",
        "minimum_benefit_size_parameter",
        "reference_rate",
        "state_fips",
        "min_households",
        "bands",
        "income_gradients",
    }
)
_JOINT_CELL_KEYS = frozenset(
    {
        "income_band",
        "asset_band",
        "factor",
        "donor_households",
        "weight",
        "observed_receipt",
        "fallback",
    }
)
_JOINT_GRADIENT_KEYS = frozenset(
    {"income_band", "one_or_two", "three_or_more_comparison_only"}
)
_RECEIPT_KEYS = frozenset({"households", "weight", "rate"})
_ASSET_ONLY_RECORD_KEYS = frozenset(
    {
        "basis",
        "reference_december",
        "state_fips",
        "min_households",
        "neutral_bands",
        "bands",
    }
)
_ASSET_ONLY_BAND_KEYS = frozenset(
    {
        "band",
        "lower",
        "upper",
        "factor",
        "donor_households",
        "observed_receipt",
        "expected_receipt",
    }
)

#: The two shapes, as :func:`snap_fill_propensity_shape` names them.
SNAP_FILL_JOINT_SHAPE = "joint_income_by_liquid_assets"
SNAP_FILL_ASSET_ONLY_SHAPE = "liquid_assets_only"


def snap_fill_propensity_shape(
    propensity: SnapFillAssetPropensity | SnapFillAssetOnlyPropensity,
) -> str:
    """Which stored shape a propensity is, for a receipt that records it."""
    if isinstance(propensity, SnapFillAssetPropensity):
        return SNAP_FILL_JOINT_SHAPE
    if isinstance(propensity, SnapFillAssetOnlyPropensity):
        return SNAP_FILL_ASSET_ONLY_SHAPE
    raise ValueError(f"{type(propensity).__name__} is not a SNAP fill propensity.")


def _key_difference(found: set[object], keys: frozenset[str]) -> str:
    missing = sorted(keys - found)
    extra = sorted(str(key) for key in found - keys)
    return f"missing {missing}, extra {extra}"


def _exact_keys(name: str, value: object, keys: frozenset[str]) -> Mapping:
    """``value`` as a mapping with exactly ``keys``, or a refusal naming them."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} is not a mapping.")
    found = set(value)
    if found != keys:
        raise ValueError(
            f"{name} needs exactly the keys {sorted(keys)}: "
            f"{_key_difference(found, keys)}."
        )
    return value


def snap_fill_asset_propensity_from_record(
    record: Mapping[str, object],
) -> SnapFillAssetPropensity | SnapFillAssetOnlyPropensity:
    """The propensity a stored ``record()`` describes.

    The ACS local lane reads the factors its donor release measured from the
    record that release's ``us_snap_state_take_up.json`` holds
    (``fill_propensity``, microcosm#1712 part B). The record's key set picks
    the shape, exactly: the joint table's keys give the joint table, and the
    keys every release before it wrote give
    :class:`SnapFillAssetOnlyPropensity`. Each cell, band, gradient and
    receipt must have exactly its shape's keys too. Either is rebuilt whole
    from the record.

    Raises:
        ValueError: If the record is not a mapping, its keys or a cell's,
            band's, gradient's or receipt's keys match neither shape exactly,
            a field has the wrong type, or its cells do not follow the
            module's bands.
    """
    if not isinstance(record, Mapping):
        raise ValueError("The SNAP fill propensity record is not a mapping.")
    found = set(record)
    if found == _JOINT_RECORD_KEYS:
        return _joint_propensity_from_record(record)
    if found == _ASSET_ONLY_RECORD_KEYS:
        return _asset_only_propensity_from_record(record)
    raise ValueError(
        "The SNAP fill propensity record's keys "
        f"{sorted(str(key) for key in found)} match neither stored shape. "
        "Against the joint table's record: "
        f"{_key_difference(found, _JOINT_RECORD_KEYS)}. "
        "Against the asset-only record: "
        f"{_key_difference(found, _ASSET_ONLY_RECORD_KEYS)}."
    )


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{value!r} is not a number")
    try:
        number = float(value)
    except OverflowError:
        # A JSON integer past the float range.
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{value!r} is not finite")
    return number


#: The smallest normal float. A positive receipt rate below it has lost
#: precision, and one that rounds to zero would read as no receipt.
_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
_UNDERFLOW = (
    "SNAP fill propensity's household weights are too far apart: a positive "
    "receipt rate falls below the smallest normal float, or rounds to zero."
)


def _receipt_from(households: object, weight: object, rate: object) -> _Receipt:
    if type(households) is not int or households < 0:
        raise ValueError(f"households {households!r} is not a count")
    weight = _number(weight)
    rate = None if rate is None else _number(rate)
    # Measurement keeps only households with a positive weight, and gives a
    # rate exactly when a cell holds weight: an empty cell has no rate, and a
    # measured one has a rate from 0 to 1, zero receipt included. A lone
    # household either received or didn't, so its rate is 0 or 1 exactly. A
    # positive rate below the smallest normal float is refused as it's measured.
    if (
        weight < 0
        or (households == 0) != (weight == 0)
        or (rate is None) != (weight == 0)
        or (rate is not None and not 0 <= rate <= 1)
        or (rate is not None and 0 < rate < _SMALLEST_NORMAL)
        or (households == 1 and rate not in (0.0, 1.0))
    ):
        raise ValueError(
            f"receipt of {households!r} households, weight {weight!r} and rate "
            f"{rate!r} is not one the measurement gives"
        )
    return _Receipt(households, weight, rate)


#: The joint record's descriptions of its measurement, kept as the record
#: stored them.
_JOINT_PROVENANCE_KEYS = (
    "basis",
    "income",
    "reference_december",
    "weight",
    "receipt",
    "minimum_benefit_size_parameter",
)


def _joint_propensity_from_record(
    record: Mapping[str, object],
) -> SnapFillAssetPropensity:
    cells_in_order = [
        (income, asset)
        for income in SNAP_FILL_INCOME_BAND_LABELS
        for asset in SNAP_FILL_ASSET_BAND_LABELS
    ]
    bands = record["bands"]
    gradients = record["income_gradients"]
    if not isinstance(bands, list) or not isinstance(gradients, list):
        raise ValueError(
            "The joint SNAP fill propensity record's bands and income_gradients "
            "must be lists."
        )
    for index, band in enumerate(bands):
        _exact_keys(f"Joint SNAP fill propensity cell {index}", band, _JOINT_CELL_KEYS)
    for index, gradient in enumerate(gradients):
        name = f"Joint SNAP fill propensity income gradient {index}"
        _exact_keys(name, gradient, _JOINT_GRADIENT_KEYS)
        for key in ("one_or_two", "three_or_more_comparison_only"):
            _exact_keys(f"{name}'s {key}", gradient[key], _RECEIPT_KEYS)
    try:
        names = [(band["income_band"], band["asset_band"]) for band in bands]
        factors = tuple(_number(band["factor"]) for band in bands)
        cells = tuple(
            _receipt_from(
                band["donor_households"], band["weight"], band["observed_receipt"]
            )
            for band in bands
        )
        fallbacks = [band["fallback"] for band in bands]
        gradient_names = [gradient["income_band"] for gradient in gradients]
        small, large = (
            tuple(
                _receipt_from(
                    gradient[key]["households"],
                    gradient[key]["weight"],
                    gradient[key]["rate"],
                )
                for gradient in gradients
            )
            for key in ("one_or_two", "three_or_more_comparison_only")
        )
        state_fips = tuple(record["state_fips"])
        min_households = record["min_households"]
        reference_rate = record["reference_rate"]
        if reference_rate is not None:
            reference_rate = _number(reference_rate)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "The joint SNAP fill propensity record is incomplete or malformed: "
            f"{error!r}."
        ) from error
    if names != cells_in_order or gradient_names != list(SNAP_FILL_INCOME_BAND_LABELS):
        raise ValueError(
            "The joint SNAP fill propensity record's cells must follow the "
            "module's income and asset bands, income-major."
        )
    # Every small household falls in exactly one asset band, so each income
    # band's one_or_two households are its six cells' households.
    assets = len(SNAP_FILL_ASSET_BAND_LABELS)
    counted = [
        sum(cell.households for cell in cells[i * assets : (i + 1) * assets])
        for i in range(len(SNAP_FILL_INCOME_BAND_LABELS))
    ]
    if [receipt.households for receipt in small] != counted:
        raise ValueError(
            "The joint SNAP fill propensity record's one_or_two households per "
            f"income band are not its cells' totals {counted}."
        )
    if type(min_households) is not int or not all(
        type(state) is int for state in state_fips
    ):
        raise ValueError(
            "The joint SNAP fill propensity record's min_households and "
            "state_fips must be integers."
        )
    if min_households < 1:
        raise ValueError(
            "The joint SNAP fill propensity record's min_households must be positive."
        )
    # Measurement refuses a sample with no measurement state, or with no small
    # household below 200% of poverty, and writes its states sorted, once each.
    if not state_fips or list(state_fips) != sorted(set(state_fips)):
        raise ValueError(
            "The joint SNAP fill propensity record's state_fips must name at least "
            "one state, sorted, each once."
        )
    if not any(cell.households for cell in cells[: -len(SNAP_FILL_ASSET_BAND_LABELS)]):
        raise ValueError(
            "The joint SNAP fill propensity record measured no small household "
            "below 200% of poverty."
        )
    provenance = {key: record[key] for key in _JOINT_PROVENANCE_KEYS}
    if not all(isinstance(value, str) for value in provenance.values()):
        raise ValueError(
            "The joint SNAP fill propensity record's descriptions "
            f"{list(_JOINT_PROVENANCE_KEYS)} must be text."
        )
    propensity = SnapFillAssetPropensity(
        factors=factors,
        cells=cells,
        small=small,
        large=large,
        state_fips=state_fips,
        min_households=min_households,
        reference_rate=reference_rate,
        provenance=provenance,
    )
    if [band["fallback"] for band in propensity.record()["bands"]] != fallbacks:
        raise ValueError(
            "The joint SNAP fill propensity record's fallbacks disagree with its "
            "cells and min_households."
        )
    # The factors and reference rate are the measurement's arithmetic on the
    # cells, so the same cells give exactly the same floats.
    try:
        expected = _factors_and_rate(cells, min_households)
    except ArithmeticError:
        expected = None
    if (factors, reference_rate) != expected:
        raise ValueError(
            "The joint SNAP fill propensity record's factors or reference rate "
            "disagree with its cells and min_households."
        )
    # Every number, label and count the record holds is one its table writes
    # back: nothing the reader skipped or reinterpreted can differ.
    try:
        stored = json.loads(json.dumps(record, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"The joint SNAP fill propensity record is not strict JSON: {error!r}."
        ) from error
    written = propensity.record()
    differing = sorted(key for key in written if stored[key] != written[key])
    if differing:
        raise ValueError(
            "The joint SNAP fill propensity record differs from the one its table "
            f"writes back, in {differing}."
        )
    return propensity


def _asset_only_propensity_from_record(
    record: Mapping[str, object],
) -> SnapFillAssetOnlyPropensity:
    try:
        bands = record["bands"]
        state_fips = tuple(int(state) for state in record["state_fips"])
        min_households = record["min_households"]
        neutral_bands = tuple(str(band) for band in record["neutral_bands"])
        reference_december = record["reference_december"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"The SNAP fill propensity record is incomplete or malformed: {error!r}."
        ) from error
    if (
        not isinstance(bands, list)
        or not bands
        or not all(isinstance(band, Mapping) for band in bands)
    ):
        raise ValueError("The SNAP fill propensity record holds no list of bands.")
    for index, band in enumerate(bands):
        _exact_keys(f"SNAP fill propensity band {index}", band, _ASSET_ONLY_BAND_KEYS)
    if type(min_households) is not int or not isinstance(reference_december, str):
        raise ValueError(
            "The SNAP fill propensity record's min_households or "
            "reference_december has the wrong type."
        )
    try:
        labels = tuple(str(band["band"]) for band in bands)
        lowers = [float(band["lower"]) for band in bands]
        uppers = [band["upper"] for band in bands]
        factors = tuple(float(band["factor"]) for band in bands)
        donor_households = tuple(band["donor_households"] for band in bands)
        observed = tuple(float(band["observed_receipt"]) for band in bands)
        expected = tuple(float(band["expected_receipt"]) for band in bands)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"A SNAP fill propensity band is incomplete or malformed: {error!r}."
        ) from error
    if not all(type(count) is int for count in donor_households):
        raise ValueError("SNAP fill propensity donor_households must be integers.")
    if uppers[-1] is not None or any(upper is None for upper in uppers[:-1]):
        raise ValueError(
            "SNAP fill propensity bands need one open top band, and only one."
        )
    try:
        closed_uppers = [float(upper) for upper in uppers[:-1]]
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"A SNAP fill propensity band's upper edge is malformed: {error!r}."
        ) from error
    edges = (*lowers, math.inf)
    if (
        lowers[0] != 0.0
        or not all(math.isfinite(lower) for lower in lowers)
        or any(
            above <= below for below, above in zip(lowers[:-1], lowers[1:], strict=True)
        )
        or any(
            upper != lower
            for upper, lower in zip(closed_uppers, lowers[1:], strict=True)
        )
    ):
        raise ValueError(
            "SNAP fill propensity bands must run from 0, rising, with each band "
            "starting where the one below ends."
        )
    return SnapFillAssetOnlyPropensity(
        factors=factors,
        donor_households=donor_households,
        observed_receipt=observed,
        expected_receipt=expected,
        state_fips=state_fips,
        min_households=min_households,
        asset_band_edges=edges,
        asset_band_labels=labels,
        reference_december=reference_december,
        neutral_bands=neutral_bands,
    )


def _refuse_column_types(table: pd.DataFrame, columns: Iterable[str]) -> None:
    """Refuse columns of a type that can't hold an amount, missing values or not.

    Cast to float64, a date or duration becomes a count of time units and its
    missing values a finite sentinel, a complex number loses its imaginary
    part, and an extended-precision number is rounded. Neither the SIPP reader
    nor the frame's stages write such a column.
    """
    refused = [
        column
        for column in columns
        if table[column].dtype.kind in "mMc"
        or table[column].dtype.type is np.longdouble
    ]
    if refused:
        raise ValueError(
            f"SNAP fill inputs {refused} hold dates, durations, or complex or "
            "extended-precision numbers, not amounts."
        )


def _holds_objects(values: pd.Series) -> bool:
    """Whether a column gives its values back as Python objects that can be
    complex: an object, categorical or sparse column of them, or a sparse
    numeric column whose fill is a complex number."""
    if values.dtype.kind == "O":
        return True
    return isinstance(values.dtype, pd.SparseDtype) and isinstance(
        values.dtype.fill_value, (complex, np.complexfloating)
    )


def _complex_held(values: pd.Series) -> np.ndarray:
    """Where a column holds a complex number.

    pandas reads a complex number with a NaN part as missing, and one with no
    imaginary part as equal to the real number, so a null check or a match
    against True and False alone lets it through. A column of complex
    categories gives a missing value back as NaN+0j, which stays missing.
    """
    if not _holds_objects(values):
        return np.zeros(len(values), dtype=bool)
    held = np.fromiter(
        (
            isinstance(value, (complex, np.complexfloating))
            for value in values.to_numpy(dtype=object)
        ),
        dtype=bool,
        count=len(values),
    )
    if isinstance(values.dtype, pd.CategoricalDtype):
        held &= np.asarray(values.array.codes) >= 0
    return held


def _read_amounts(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """A column's amounts as float64, and where one is present but unreadable.

    A value is unreadable if it isn't a finite number, or, in a column that can
    hold anything, is neither text nor a real number of at most 64 bits. A
    complex number is present even with a NaN part. An unreadable value reads
    as missing here, and the caller decides what that means.
    """
    present = values.notna().to_numpy(dtype=bool) | _complex_held(values)
    if values.dtype.kind not in "biuf" or _holds_objects(values):
        held = values.to_numpy(dtype=object)
        readable = [isinstance(value, _READABLE_SCALARS) for value in held]
        values = pd.to_numeric(
            pd.Series(np.where(readable, held, None), dtype=object), errors="coerce"
        )
    amounts = values.to_numpy(dtype=np.float64, na_value=np.nan)
    unreadable = present & ~np.isfinite(amounts)
    return np.where(unreadable, np.nan, amounts), unreadable


def _sum_amounts(
    person: pd.DataFrame, columns: Iterable[str]
) -> tuple[np.ndarray, dict[str, int]]:
    """Each person's total, and each column's count of unreadable values.

    A null adds zero. An unreadable value would too, with nothing to say so, so
    callers refuse a frame that holds one.
    """
    total = np.zeros(len(person))
    unreadable = {}
    for column in columns:
        amounts, bad = _read_amounts(person[column])
        if bad.any():
            unreadable[column] = int(bad.sum())
        with np.errstate(over="ignore", invalid="ignore"):
            total += np.nan_to_num(amounts, nan=0.0)
    return total, unreadable


def _poverty_ratio(income, threshold) -> np.ndarray:
    """Income over its poverty threshold, both counted in whole cents.

    Floating-point division of two whole numbers is rounded correctly, so
    income exactly on a band edge gives the edge itself. Dollar amounts with
    cents can't do that: 42,749.20 / 32,884 is just under 1.3.
    """
    cents = np.rint(np.asarray(income, dtype=np.float64) * 100.0)
    return cents / np.rint(np.asarray(threshold, dtype=np.float64) * 100.0)


def _fallback(i: int, cell: _Receipt, minimum: int) -> str | None:
    if i == len(SNAP_FILL_INCOME_BAND_LABELS) - 1:
        return "above_gross_limit"
    if cell.households < minimum:
        return "sparse"
    if not cell.rate:
        return "zero_receipt"
    return None


def snap_bbce_measurement_state_fips(
    asset_limit_by_state: Mapping[str, float],
    gross_limit_by_state: Mapping[str, float],
) -> tuple[int, ...]:
    """The 50 states and DC with no BBCE asset test and gross limit >= 200%."""
    return tuple(
        sorted(
            int(US_STATE_POSTAL_TO_NUMERIC_FIPS[postal])
            for postal, limit in asset_limit_by_state.items()
            if postal in US_STATE_POSTAL_TO_NUMERIC_FIPS
            and limit == math.inf
            and gross_limit_by_state[postal] >= 2.0
        )
    )


def measure_snap_fill_asset_propensity(
    december_person_rows: pd.DataFrame,
    *,
    measurement_state_fips: Collection[int],
    min_households: int = SNAP_FILL_MIN_HOUSEHOLDS,
) -> SnapFillAssetPropensity:
    """Estimate a joint income and asset table from the shared SIPP rows."""
    missing = [
        column
        for column in SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS
        if column not in december_person_rows.columns
    ]
    if missing:
        raise ValueError(f"SNAP fill propensity SIPP rows lack columns {missing}.")
    if type(min_households) is not int or min_households < 1:
        raise ValueError(
            "SNAP fill propensity requires a positive integer sample minimum, "
            f"not {min_households!r}."
        )
    states = {int(state) for state in measurement_state_fips}
    if not states:
        raise ValueError("SNAP fill propensity needs at least one measurement state.")

    numeric = [
        column
        for column in SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS
        if column != "SSUID"
    ]
    # Check the caller's columns: a copy can store columns of float64 and
    # extended precision together, where the two are the same width, and the
    # copy's float64 columns would then read as extended precision too.
    _refuse_column_types(december_person_rows, numeric)
    rows = copy_for_pandas_writes(
        december_person_rows.loc[:, SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS]
    )
    unreadable = np.zeros(len(rows), dtype=bool)
    for column in numeric:
        if column in _SIPP_AMOUNT_COLUMNS:
            rows[column], bad = _read_amounts(rows[column])
            unreadable |= bad
        elif column in _SIPP_HOUSEHOLD_COLUMNS:
            # An unreadable one reads as missing, which leaves its household out.
            rows[column], _ = _read_amounts(rows[column])
        else:
            rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows["unreadable"] = unreadable
    rows = rows.loc[rows["MONTHCODE"].eq(12)]
    with np.errstate(over="ignore", invalid="ignore"):
        rows["liquid"] = rows.loc[:, list(_LIQUID_SIPP_COLUMNS)].fillna(0.0).sum(axis=1)
    rows["receipt"] = rows["RSNAP_YRYN"].eq(_RECEIPT_YES)
    key = ["SSUID", "ERESIDENCEID"]
    reference = rows.sort_values([*key, "PNUM"]).groupby(key, dropna=False).head(1)
    households = (
        rows.groupby(key, dropna=False)
        .agg(
            liquid=("liquid", "sum"),
            receipt=("receipt", "max"),
            transfers=("TPTRNINC", "sum"),
            members=("PNUM", "size"),
            unreadable=("unreadable", "sum"),
        )
        .join(
            reference.set_index(key)[["THTOTINC", "RHPOV", "TEHC_ST", "WPFINWGT"]],
            how="left",
        )
    )
    # The ratio reads the threshold in whole cents, so a threshold is one only
    # if it comes to a positive, finite number of cents: under half a cent it
    # rounds to none, and a huge one passes the float range.
    with np.errstate(over="ignore", invalid="ignore"):
        threshold_cents = np.rint(
            households["RHPOV"].to_numpy(dtype=np.float64, na_value=np.nan) * 100.0
        )
    households = households.loc[
        households["TEHC_ST"].isin(states)
        & (threshold_cents > 0)
        & np.isfinite(threshold_cents)
        & households["WPFINWGT"].gt(0)
        & households["THTOTINC"].notna()
    ]
    # A member's amount that is present but not a finite real number would
    # read as zero, or move its household to an end band. It's refused where
    # it counts: in a household the measurement reads.
    if households["unreadable"].any():
        raise ValueError(
            f"SNAP fill propensity's SIPP amounts {list(_SIPP_AMOUNT_COLUMNS)} "
            "hold values that are present but not finite numbers, for "
            f"{int(households['unreadable'].sum())} members of measured households."
        )
    # Finite amounts can still add up past the float range, and an infinite
    # sum would put the household in an end band whatever its amounts.
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = _poverty_ratio(
            households["THTOTINC"] - households["transfers"], households["RHPOV"]
        )
    liquid = households["liquid"].to_numpy(dtype=np.float64)
    if not (np.isfinite(ratio).all() and np.isfinite(liquid).all()):
        raise ValueError(
            "SNAP fill propensity's SIPP amounts sum past the float range."
        )
    income = _bands(ratio, SNAP_FILL_INCOME_BAND_EDGES)
    asset = _bands(liquid, SNAP_FILL_ASSET_BAND_EDGES)
    small = households["members"].to_numpy() <= 2
    if not (small & (ratio < 2)).any():
        raise ValueError(
            "SNAP fill propensity has no SIPP household in the measurement sample."
        )

    weight = households["WPFINWGT"].to_numpy(dtype=np.float64)
    received = weight * households["receipt"].to_numpy(dtype=bool)

    def receipt(mask: np.ndarray) -> _Receipt:
        # A sum past the float range is refused below, with the record.
        with np.errstate(over="ignore", invalid="ignore"):
            total = float(weight[mask].sum())
            taken = float(received[mask].sum())
        rate = taken / total if total else None
        # Weights far enough apart put a positive receipt rate below the
        # smallest normal float, where it loses precision, or round it to zero.
        if taken > 0 and math.isfinite(total) and not rate >= _SMALLEST_NORMAL:
            raise ValueError(_UNDERFLOW)
        return _Receipt(int(mask.sum()), total, rate)

    incomes = range(len(SNAP_FILL_INCOME_BAND_LABELS))
    assets = range(len(SNAP_FILL_ASSET_BAND_LABELS))
    cells = tuple(
        receipt(small & (income == i) & (asset == a)) for i in incomes for a in assets
    )
    try:
        factors, rate = _factors_and_rate(cells, min_households)
    except FloatingPointError as error:
        raise ValueError(_UNDERFLOW) from error
    except ArithmeticError as error:
        raise ValueError(
            "SNAP fill propensity's household weights sum past the float range."
        ) from error
    propensity = SnapFillAssetPropensity(
        factors=factors,
        cells=cells,
        small=tuple(receipt(small & (income == i)) for i in incomes),
        large=tuple(receipt(~small & (income == i)) for i in incomes),
        state_fips=tuple(sorted(states)),
        min_households=min_households,
        reference_rate=rate,
    )
    # A weight sum past the float range, in any cell or band, would store a
    # number the record can't hold.
    try:
        json.dumps(propensity.record(), allow_nan=False)
    except ValueError as error:
        raise ValueError(
            "SNAP fill propensity's household weights sum past the float range."
        ) from error
    return propensity


def _factors_and_rate(
    cells: tuple[_Receipt, ...], min_households: int
) -> tuple[tuple[float, ...], float | None]:
    """The factors and the reference rate the measurement gives for its cells.

    The record reader runs this on a stored record's cells too, so a record's
    factors and rate must be exactly these. Weights that sum past the float
    range raise an :class:`OverflowError`, and a reference rate below the
    smallest normal float (zero included) under a positive cell rate a
    :class:`FloatingPointError`.
    """

    assets = len(SNAP_FILL_ASSET_BAND_LABELS)
    # Normalize on supported cells only. An unstable donor rate cannot change
    # even the scale of the draw for units in the measured cells.
    supported = [cell for cell in cells[:-assets] if cell.households >= min_households]
    total = sum(cell.weight for cell in supported)
    # Each cell's weight is finite, but their sum need not be. Past the float
    # range the rate would be 0 or NaN, not the sample's.
    if not math.isfinite(total):
        raise OverflowError("supported cells' weights sum past the float range")
    rate = sum(cell.weight * cell.rate for cell in supported) / total if total else None
    # A positive cell rate over a reference rate below the smallest normal
    # float, or rounded to zero, would divide by it.
    if any(cell.rate for cell in supported) and not rate >= _SMALLEST_NORMAL:
        raise FloatingPointError("the reference rate underflows the float range")
    positive = [cell.rate / rate for cell in supported if cell.rate]
    floor = min([1.0, *positive])
    factors = []
    for index, cell in enumerate(cells[:-assets]):
        if _fallback(index // assets, cell, min_households):
            factors.append(floor)
        else:
            factors.append(cell.rate / rate)
    # At 200% or more, the factor is never above a lower-income factor with the
    # same assets (an assumption; see the module docstring). The draw still
    # varies, so some of these units rank ahead of some lower-income units.
    below = len(SNAP_FILL_INCOME_BAND_LABELS) - 1
    factors.extend(
        min(factors[i * assets + a] for i in range(below)) for a in range(assets)
    )
    return tuple(factors), rate


# Disjoint money income leaves the frame carries. Keep losses signed. In particular,
# farm_income and passive_partnership_s_corp_income classify sums already here.
SNAP_FILL_INCOME_COLUMNS = (
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
    "farm_operations_income",
    "farm_rent_income",
    "partnership_income",
    "s_corp_income",
    "estate_income",
    "rental_income",
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
    *US_RETIREMENT_DISTRIBUTION_OUTPUT_COLUMNS,
    *US_ASEC_OTHER_INCOME_OUTPUT_COLUMNS,
    "unemployment_compensation",
    "child_support_received",
    "veterans_benefits",
    "workers_compensation",
    "disability_benefits",
    # The other survivor income is in the pension and estate lines above.
    "survivor_benefits",
    "financial_assistance",
)


# U.S. Census Bureau, Poverty Thresholds for 2024 by Size of Family and
# Number of Related Children Under 18 Years (sheet1 of thresh24.xlsx, sha256
# c05b68dd1d4ff31eccc11e61bcb6c0038b82c128f4215cf8b40b14439b698522):
# https://www2.census.gov/programs-surveys/cps/tables/time-series/historical-poverty-thresholds/thresh24.xlsx
# The build period is 2024, so every pooled row is in 2024 dollars.
# Rows 0-8 are units of one to nine or more people with a reference person
# under 65 (the size alone sets the row from three people up). Rows 9 and 10
# are one and two people with a reference person aged 65 or older. Columns
# count children from none to eight or more. Census counts children besides
# the reference person, so it has no row with as many children as people.
# Those cells are NaN, and a unit made up only of minors reads the last cell
# before them.
_NA = math.nan
_POVERTY_THRESHOLDS_2024 = np.array(
    [
        [16_320, _NA, _NA, _NA, _NA, _NA, _NA, _NA, _NA],
        [21_006, 21_621, _NA, _NA, _NA, _NA, _NA, _NA, _NA],
        [24_537, 25_249, 25_273, _NA, _NA, _NA, _NA, _NA, _NA],
        [32_355, 32_884, 31_812, 31_922, _NA, _NA, _NA, _NA, _NA],
        [39_019, 39_586, 38_374, 37_436, 36_863, _NA, _NA, _NA, _NA],
        [44_879, 45_057, 44_128, 43_238, 41_915, 41_131, _NA, _NA, _NA],
        [51_638, 51_961, 50_849, 50_075, 48_631, 46_948, 45_100, _NA, _NA],
        [57_753, 58_263, 57_215, 56_296, 54_992, 53_337, 51_614, 51_177, _NA],
        [69_473, 69_810, 68_882, 68_102, 66_822, 65_062, 63_469, 63_075, 60_645],
        [15_045, _NA, _NA, _NA, _NA, _NA, _NA, _NA, _NA],
        [18_961, 21_540, _NA, _NA, _NA, _NA, _NA, _NA, _NA],
    ],
    dtype=np.float64,
)
_POVERTY_THRESHOLDS_2024.flags.writeable = False
del _NA

#: Person inputs the income ratio reads. A missing one would silently read as
#: zero and could move units into the wrong income band, so the fill refuses a
#: frame without one, except a whole group in ``_SNAP_FILL_OLDER_BASE_GROUPS``.
SNAP_FILL_PERSON_INPUT_COLUMNS = (
    *SNAP_FILL_INCOME_COLUMNS,
    "age",
    "is_household_head",
)

#: Every person column whose null the income ratio reads as the engine
#: default: the income leaves, each Social Security component under either
#: name, and the head flag (False). Age has no such reading: a null is refused.
SNAP_FILL_NULL_AS_DEFAULT_COLUMNS = frozenset(
    {
        *SNAP_FILL_INCOME_COLUMNS,
        *SOCIAL_SECURITY_COMPONENTS,
        *(f"{name}_reported" for name in SOCIAL_SECURITY_COMPONENTS),
        "is_household_head",
    }
)

_INCOME_PAST_FLOAT_RANGE = (
    "SNAP fill income sums past the float range, so a unit's income relative "
    "to poverty can't be read."
)

#: Income inputs an older base can lack, as a whole group, without a refusal.
#: Before the public pension split (#1068) the private leaves held every
#: pension. ASEC strike benefits are zero on every row for 2022-2024. A base
#: built before the CPS answers on outside help and survivor income were fetched
#: carries neither, so its total is the one it had when it was built.
_SNAP_FILL_OLDER_BASE_GROUPS = (
    ("taxable_public_pension_income", "tax_exempt_public_pension_income"),
    ("strike_benefits",),
    ("financial_assistance", "survivor_benefits"),
)


def us_snap_fill_income_columns(
    person_columns: Iterable[str], *, added_later: Iterable[str] = ()
) -> list[str]:
    """The income columns the fill adds up, for a person table's columns.

    ``added_later`` names inputs that a later build stage supplies, so a build
    can check its base before the long steps.

    Raises:
        ValueError: If the columns lack an input the fill needs. A base built
            before an ``_SNAP_FILL_OLDER_BASE_GROUPS`` group existed passes; one
            with part of a group doesn't.
    """
    present = {*person_columns, *added_later}
    older = {
        column
        for group in _SNAP_FILL_OLDER_BASE_GROUPS
        if present.isdisjoint(group)
        for column in group
    }
    # The US dataset constructor migrates the frame's four Social Security
    # component columns to *_reported. Read those same inputs exactly once.
    social_security = [
        f"{name}_reported" if f"{name}_reported" in present else name
        for name in SOCIAL_SECURITY_COMPONENTS
    ]
    missing = [
        column
        for column in (*SNAP_FILL_PERSON_INPUT_COLUMNS, *social_security)
        if column not in present | older
    ]
    if missing:
        raise ValueError(f"SNAP fill income needs the person inputs {missing}.")
    return [
        column
        for column in (*SNAP_FILL_INCOME_COLUMNS, *social_security)
        if column not in older
    ]


def us_snap_unit_income_ratio(frame: Frame) -> np.ndarray:
    """Annual money income the frame carries over a fixed threshold, by SPM unit.

    The household head is the reference person where present. In secondary
    SPM units use the first adult in frame order (first member if none).
    Children are the unit's members under 18, as SIPP's RHPOV counts them.

    Interest is the taxable plus the tax-exempt part on every row, as in the
    SIPP asset stages. Income and threshold are counted in whole cents, so split
    amounts that add up to a band edge reach it.

    Raises:
        ValueError: If the person table lacks an input
            (:func:`us_snap_fill_income_columns`) or holds a value that can't
            be read, a unit has no members, or a unit's income sums past the
            float range.
    """
    person = frame.table("person")
    income_columns = us_snap_fill_income_columns(person.columns)
    units = pd.Index(frame.table("spm_unit")["spm_unit_id"])
    pos = units.get_indexer(person["person_spm_unit_id"])
    if (pos < 0).any():
        raise ValueError("SNAP fill found people outside every SPM unit.")
    size = np.bincount(pos, minlength=len(units))
    if (size == 0).any():
        raise ValueError("SNAP fill requires members for every SPM unit.")

    _refuse_column_types(person, (*income_columns, "age", "is_household_head"))
    income, unreadable = _sum_amounts(person, income_columns)
    head_flag = person["is_household_head"]
    bad_head = _complex_held(head_flag) | (
        head_flag.notna() & ~head_flag.isin([True, False])
    ).to_numpy(dtype=bool)
    if bad_head.any():
        unreadable["is_household_head"] = int(bad_head.sum())
    if unreadable:
        raise ValueError(
            "SNAP fill income inputs hold values that are present but not "
            f"finite numbers (or, for the head flag, not True or False): {unreadable}."
        )
    total = np.bincount(pos, weights=income, minlength=len(units))

    age, _ = _read_amounts(person["age"])
    if np.isnan(age).any():
        raise ValueError("SNAP fill needs age for every person.")
    adult = age >= 18
    # A null head flag reads as False, the engine default. Read as a match
    # with True: a nullable integer column refuses a fill with False.
    head = head_flag.isin([True]).to_numpy(dtype=bool, na_value=False)
    children = np.bincount(pos[~adult], minlength=len(units))

    # Within each priority level reduce ties to the first person. No sorting
    # or copying of the full person table is necessary.
    priority = np.where(head, 0, np.where(adult, 1, 2))
    first = np.full(len(units), 3 * len(person))
    np.minimum.at(first, pos, priority * len(person) + np.arange(len(person)))
    older = age[first % len(person)] >= 65
    size = np.minimum(size, 9)
    children = np.minimum(children, size - 1)
    row = size - 1 + np.where((size <= 2) & older, 9, 0)
    threshold = _POVERTY_THRESHOLDS_2024[row, children]
    if not (np.isfinite(threshold) & (threshold > 0)).all():
        raise ValueError("SNAP fill read an empty 2024 poverty threshold cell.")
    # Finite amounts can still add up past the float range, in a person's sum,
    # a unit's or its count in cents, and an infinite or undefined sum would
    # put the unit in an end band whatever its income. An overflow anywhere
    # leaves the unit's ratio infinite or undefined.
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = _poverty_ratio(total, threshold)
    if not np.isfinite(ratio).all():
        raise ValueError(_INCOME_PAST_FLOAT_RANGE)
    return ratio


def _liquid_assets(person: pd.DataFrame) -> pd.Series:
    """Each person's liquid assets for the joint table. A null reads as zero."""
    _refuse_column_types(person, SNAP_FILL_LIQUID_ASSET_COLUMNS)
    liquid, unreadable = _sum_amounts(person, SNAP_FILL_LIQUID_ASSET_COLUMNS)
    if unreadable:
        raise ValueError(
            "SNAP fill asset inputs hold values that are present but not finite "
            f"numbers: {unreadable}."
        )
    return pd.Series(liquid, index=person.index)


def us_snap_unit_fill_propensity(
    frame: Frame, propensity: SnapFillAssetPropensity | SnapFillAssetOnlyPropensity
) -> np.ndarray:
    """Each unit's factor, in the frame's SPM-unit order.

    The joint table reads the unit's income ratio
    (:func:`us_snap_unit_income_ratio`) and its household's liquid assets. An
    asset-only propensity, read from an older release's record, reads the
    assets alone.

    Raises:
        ValueError: If the frame is not US-schema, the person table lacks an
            imputed asset column, or, for the joint table, an income input is
            missing or an income or asset amount can't be read or added up.
    """
    if frame.schema != US_SCHEMA:
        raise ValueError("SNAP fill propensity requires the US schema.")
    person = frame.table("person")
    missing = [
        column for column in SNAP_FILL_LIQUID_ASSET_COLUMNS if column not in person
    ]
    if missing:
        raise ValueError(
            f"SNAP fill propensity needs the imputed asset columns {missing} "
            "on the person table (the scf_wealth stage)."
        )
    asset_only = isinstance(propensity, SnapFillAssetOnlyPropensity)
    if asset_only:
        # An older release's units are ordered as they were when it was built,
        # so these amounts are converted as that build converted them.
        liquid = (
            person.loc[:, list(SNAP_FILL_LIQUID_ASSET_COLUMNS)]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .sum(axis=1)
        )
    else:
        liquid = _liquid_assets(person)
    by_household = liquid.groupby(person["person_household_id"].to_numpy()).sum()
    if not asset_only and not np.isfinite(by_household).all():
        # Finite amounts can still add up past the float range, and an infinite
        # or undefined sum would put the household in an end band.
        raise ValueError("SNAP fill liquid assets sum past the float range.")
    unit_household = person.groupby("person_spm_unit_id")["person_household_id"].first()
    spm_unit_ids = frame.table("spm_unit")["spm_unit_id"]
    unit_liquid = (
        unit_household.reindex(spm_unit_ids)
        .map(by_household)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    if asset_only:
        return propensity.factor_for(unit_liquid)
    return propensity.factor_for(unit_liquid, us_snap_unit_income_ratio(frame))
