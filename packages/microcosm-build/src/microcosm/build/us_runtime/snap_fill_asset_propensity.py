"""SNAP take-up fill propensity by household liquid assets (microcosm#1712 part 2).

The ``snap_state_take_up`` fill draws recipients from modeled-eligible SPM units
at one rate per state, so a unit with $40,000 in the bank is picked as readily as
one with $100. Survey receipt says otherwise. In the 2023 SIPP, among
households in the states whose broad-based categorical eligibility has no asset
test (where the gradient is take-up, not the resource limit), receipt falls
steeply with liquid assets within every income band: below 100% of poverty, 68%
of households under $250 report SNAP against 19% at $3,000 to $10,000 and 9%
at $50,000 or more (weighted, with this module's household and state
definitions).

This module measures that gradient from the build's own SIPP December rows and
turns it into a relative propensity for each liquid-asset band. The take-up
stage divides each unit's stable draw by its band's propensity, so the fill and
the count calibration reach low-asset units first. The counts the stage
calibrates to are unchanged.

Measurement:

- **Household.** The December SIPP household: ``SSUID`` with ``ERESIDENCEID``
  (2023 SIPP Users' Guide, section 3.4). Liquid assets are the members'
  ``TVAL_BANK + TVAL_STMF + TVAL_BOND``; receipt is any member with
  ``RSNAP_YRYN == 1`` (SNAP in at least one month of the reference year); the
  income ratio is the household's ``THINCPOV``; the weight is the minimum-PNUM
  member's ``WPFINWGT``. The state is that member's ``TEHC_ST``.
- **States.** Those whose BBCE has no asset test in December of the SIPP
  reference year, 2022 (Users' Guide, section 1.5.3), read from the engine's
  ``gov.hhs.tanf.non_cash.asset_limit`` (an infinite limit).
- **Income standardization.** Households under 200% of poverty, in three
  bands (<100%, 100-130%, 130-200%). Each asset band's propensity is its
  observed receipt over the receipt its households would have at their income
  band's rate, so the factor carries the asset gradient and not the income
  mix of each asset band. The CPS side then needs only the unit's assets.
- **Sparse bands.** An asset band with fewer than ``min_households`` donor
  households gets a propensity of 1, recorded as such.

Receiver: an SPM unit takes its household's liquid assets, the sum of the
members' ``bank_account_assets + stock_assets + bond_assets`` that the
``scf_wealth`` stage imputed. That household grain matches the SCF half of the
draw and the fix microcosm#1215 proposes. In households that take the SIPP
draw it doesn't match the SIPP measure yet: ``scf_wealth`` draws one SIPP
person's own ``TVAL_*`` and puts it on one member (#1215), so those households
carry one person's assets, which can sit in a lower band than the SIPP
household's, and get that band's factor. That holds until #1215 lands.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from microcosm.calibrate.geography_constants import US_STATE_POSTAL_TO_NUMERIC_FIPS
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "SIPP_2023_REFERENCE_DECEMBER",
    "SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS",
    "SNAP_FILL_ASSET_BAND_EDGES",
    "SNAP_FILL_ASSET_BAND_LABELS",
    "SNAP_FILL_INCOME_BAND_EDGES",
    "SNAP_FILL_MIN_HOUSEHOLDS",
    "SnapFillAssetPropensity",
    "measure_snap_fill_asset_propensity",
    "snap_bbce_no_asset_test_state_fips",
    "snap_fill_asset_propensity_from_record",
    "us_snap_unit_fill_propensity",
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
    "THINCPOV",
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
#: Income-to-poverty bands the measurement standardizes within, left-closed.
#: Households at or above 200% of poverty are left out.
SNAP_FILL_INCOME_BAND_EDGES: tuple[float, ...] = (-math.inf, 1.0, 1.3, 2.0)
SNAP_FILL_MIN_HOUSEHOLDS = 30

_RECEIPT_YES = 1.0
_LIQUID_SIPP_COLUMNS = ("TVAL_BANK", "TVAL_STMF", "TVAL_BOND")
_LIQUID_FRAME_COLUMNS = ("bank_account_assets", "stock_assets", "bond_assets")


@dataclass(frozen=True)
class SnapFillAssetPropensity:
    """Relative SNAP take-up propensity for each household liquid-asset band."""

    factors: tuple[float, ...]
    donor_households: tuple[int, ...]
    observed_receipt: tuple[float, ...]
    expected_receipt: tuple[float, ...]
    state_fips: tuple[int, ...]
    min_households: int = SNAP_FILL_MIN_HOUSEHOLDS
    asset_band_edges: tuple[float, ...] = SNAP_FILL_ASSET_BAND_EDGES
    asset_band_labels: tuple[str, ...] = SNAP_FILL_ASSET_BAND_LABELS
    income_band_edges: tuple[float, ...] = SNAP_FILL_INCOME_BAND_EDGES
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


def snap_fill_asset_propensity_from_record(
    record: Mapping[str, object],
) -> SnapFillAssetPropensity:
    """The propensity a :meth:`SnapFillAssetPropensity.record` describes.

    The ACS local lane reads the factors the donor release measured from the
    record its ``us_snap_state_take_up.json`` holds (``fill_propensity``,
    microcosm#1712 part B). Every band is rebuilt from the record: its edges,
    factor, donor households and the two receipt rates. The record does not
    hold the income bands the measurement standardized within; the module's
    are assumed, and the factors do not read them.

    Raises:
        ValueError: If the record is not a mapping, a field is missing or of
            the wrong type, or the bands do not rise from 0 without a gap to
            one open top band.
    """
    if not isinstance(record, Mapping):
        raise ValueError("The SNAP fill propensity record is not a mapping.")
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
    return SnapFillAssetPropensity(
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


def snap_bbce_no_asset_test_state_fips(
    asset_limit_by_state: Mapping[str, float],
) -> tuple[int, ...]:
    """FIPS codes of the 50 states and DC whose BBCE asset limit is infinite.

    ``asset_limit_by_state`` is the engine's
    ``gov.hhs.tanf.non_cash.asset_limit`` at one instant, keyed by postal code.
    A non-BBCE state carries negative infinity and a state with an asset test a
    finite limit; both are left out. Territories are outside the SIPP frame.
    """
    return tuple(
        sorted(
            int(US_STATE_POSTAL_TO_NUMERIC_FIPS[postal])
            for postal, limit in asset_limit_by_state.items()
            if postal in US_STATE_POSTAL_TO_NUMERIC_FIPS
            and math.isinf(limit)
            and limit > 0
        )
    )


def measure_snap_fill_asset_propensity(
    december_person_rows: pd.DataFrame,
    *,
    no_asset_test_state_fips: Collection[int],
    min_households: int = SNAP_FILL_MIN_HOUSEHOLDS,
) -> SnapFillAssetPropensity:
    """Measure the liquid-asset propensity from SIPP December person rows.

    ``december_person_rows`` holds one row per person with the columns in
    :data:`SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS` (``SSUID`` as text, the
    rest numeric or numeric text).

    Raises:
        ValueError: If a column is missing, the state list is empty, or no
            donor household remains under 200% of poverty in those states.
    """
    missing = [
        column
        for column in SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS
        if column not in december_person_rows.columns
    ]
    if missing:
        raise ValueError(f"SNAP fill propensity SIPP rows lack columns {missing}.")
    states = {int(state) for state in no_asset_test_state_fips}
    if not states:
        raise ValueError("SNAP fill propensity needs at least one no-asset-test state.")

    rows = december_person_rows.loc[:, SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS].copy()
    for column in SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS:
        if column != "SSUID":
            rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows = rows.loc[rows["MONTHCODE"].eq(12)]
    rows["liquid"] = rows.loc[:, list(_LIQUID_SIPP_COLUMNS)].fillna(0.0).sum(axis=1)
    rows["receipt"] = rows["RSNAP_YRYN"].eq(_RECEIPT_YES)
    key = ["SSUID", "ERESIDENCEID"]
    reference = rows.sort_values([*key, "PNUM"]).groupby(key, dropna=False).head(1)
    households = (
        rows.groupby(key, dropna=False)
        .agg(liquid=("liquid", "sum"), receipt=("receipt", "max"))
        .join(
            reference.set_index(key)[["THINCPOV", "TEHC_ST", "WPFINWGT"]],
            how="left",
        )
    )
    households = households.loc[
        households["TEHC_ST"].isin(states)
        & households["THINCPOV"].lt(SNAP_FILL_INCOME_BAND_EDGES[-1])
        & households["WPFINWGT"].gt(0.0)
    ]
    if households.empty:
        raise ValueError(
            "SNAP fill propensity has no SIPP household under 200% of poverty "
            "in the no-asset-test states."
        )

    weight = households["WPFINWGT"].to_numpy(dtype=np.float64)
    receipt = households["receipt"].to_numpy(dtype=np.float64)
    income_band = (
        np.searchsorted(
            SNAP_FILL_INCOME_BAND_EDGES,
            households["THINCPOV"].to_numpy(dtype=np.float64),
            side="right",
        )
        - 1
    )
    band_rate = np.zeros(len(SNAP_FILL_INCOME_BAND_EDGES) - 1)
    for band in range(len(band_rate)):
        in_band = income_band == band
        if weight[in_band].sum() > 0:
            band_rate[band] = (weight[in_band] * receipt[in_band]).sum() / weight[
                in_band
            ].sum()
    expected = band_rate[income_band]
    asset_band = np.clip(
        np.searchsorted(
            SNAP_FILL_ASSET_BAND_EDGES,
            np.maximum(households["liquid"].to_numpy(dtype=np.float64), 0.0),
            side="right",
        )
        - 1,
        0,
        len(SNAP_FILL_ASSET_BAND_LABELS) - 1,
    )

    factors: list[float] = []
    counts: list[int] = []
    observed_rates: list[float] = []
    expected_rates: list[float] = []
    neutral: list[str] = []
    for band, label in enumerate(SNAP_FILL_ASSET_BAND_LABELS):
        in_band = asset_band == band
        count = int(in_band.sum())
        band_weight = weight[in_band].sum()
        observed = (
            float((weight[in_band] * receipt[in_band]).sum() / band_weight)
            if band_weight > 0
            else 0.0
        )
        expected_rate = (
            float((weight[in_band] * expected[in_band]).sum() / band_weight)
            if band_weight > 0
            else 0.0
        )
        counts.append(count)
        observed_rates.append(observed)
        expected_rates.append(expected_rate)
        if count < min_households or observed <= 0.0 or expected_rate <= 0.0:
            factors.append(1.0)
            neutral.append(label)
        else:
            factors.append(observed / expected_rate)
    return SnapFillAssetPropensity(
        factors=tuple(factors),
        donor_households=tuple(counts),
        observed_receipt=tuple(observed_rates),
        expected_receipt=tuple(expected_rates),
        state_fips=tuple(sorted(states)),
        min_households=min_households,
        neutral_bands=tuple(neutral),
    )


def us_snap_unit_fill_propensity(
    frame: Frame, propensity: SnapFillAssetPropensity
) -> np.ndarray:
    """Each SPM unit's propensity, from its household's liquid assets.

    Raises:
        ValueError: If the frame is not US-schema or the person table lacks
            an imputed asset column.
    """
    if frame.schema != US_SCHEMA:
        raise ValueError("SNAP fill propensity requires the US schema.")
    person = frame.table("person")
    missing = [column for column in _LIQUID_FRAME_COLUMNS if column not in person]
    if missing:
        raise ValueError(
            f"SNAP fill propensity needs the imputed asset columns {missing} "
            "on the person table (the scf_wealth stage)."
        )
    liquid = (
        person.loc[:, list(_LIQUID_FRAME_COLUMNS)]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .sum(axis=1)
    )
    by_household = liquid.groupby(person["person_household_id"].to_numpy()).sum()
    unit_household = person.groupby("person_spm_unit_id")["person_household_id"].first()
    spm_unit_ids = frame.table("spm_unit")["spm_unit_id"]
    unit_liquid = (
        unit_household.reindex(spm_unit_ids)
        .map(by_household)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    return propensity.factor_for(unit_liquid)
