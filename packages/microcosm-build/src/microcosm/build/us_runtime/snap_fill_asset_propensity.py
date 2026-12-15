"""SNAP fill order by reported SPM-unit income and household liquid assets.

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
gradient for comparison only. Above the common gross limit the elderly or
disabled exemption selects a different population. Leave that band neutral.

SIPP's monthly THTOTINC less members' TPTRNINC removes means-tested cash
transfers (including SSI, TANF, GA and Veterans Pension). The frame uses
annual reported income, which can still include Veterans Pension within
veterans' benefits. Assets remain at household grain, including the existing
single-person SIPP asset imputation limitation (#1215).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.alimony import US_ASEC_OTHER_INCOME_OUTPUT_COLUMNS
from microcosm.build.us_runtime.population_structure_holdout import (
    SOCIAL_SECURITY_COMPONENTS,
)
from microcosm.build.us_runtime.retirement_distributions import (
    US_RETIREMENT_DISTRIBUTION_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.spm_composition import spm_independence_role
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
    "SnapFillAssetPropensity",
    "measure_snap_fill_asset_propensity",
    "snap_bbce_measurement_state_fips",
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
#: Reported income as a share of the poverty threshold, left-closed.
SNAP_FILL_INCOME_BAND_EDGES = (-math.inf, 1.0, 1.3, 2.0, math.inf)
SNAP_FILL_INCOME_BAND_LABELS = ("under_100", "100_to_130", "130_to_200", "200_plus")
SNAP_FILL_MIN_HOUSEHOLDS = 30

_RECEIPT_YES = 1.0
_LIQUID_SIPP_COLUMNS = ("TVAL_BANK", "TVAL_STMF", "TVAL_BOND")
_LIQUID_FRAME_COLUMNS = ("bank_account_assets", "stock_assets", "bond_assets")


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
        return {
            "basis": (
                "2023 SIPP December one- and two-person households in BBCE states "
                "with no asset test and a gross limit of at least 200%. Weighted "
                "annual SNAP receipt in each joint cell divided by receipt across "
                "supported cells below 200%. Sparse and zero-receipt cells use "
                "the lesser of 1 and the smallest positive measured factor. "
                "At 200% and above use 1 because gross-test exemptions differ."
            ),
            "income": (
                "SIPP (THTOTINC - sum(TPTRNINC)) / RHPOV for December. "
                "SPM units use annual reported income and 2024 Census poverty "
                "thresholds. Veterans Pension may remain in veterans' benefits."
            ),
            "reference_december": SIPP_2023_REFERENCE_DECEMBER,
            "weight": "WPFINWGT of the member with the lowest PNUM",
            "receipt": "any member with RSNAP_YRYN == 1",
            "minimum_benefit_size_parameter": (
                "gov.usda.snap.min_allotment.maximum_household_size"
            ),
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


def _bands(values: np.ndarray, edges: tuple[float, ...]) -> np.ndarray:
    return np.searchsorted(edges[1:-1], values, side="right")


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
    if min_households < 1:
        raise ValueError("SNAP fill propensity requires a positive sample minimum.")
    states = {int(state) for state in measurement_state_fips}
    if not states:
        raise ValueError("SNAP fill propensity needs at least one measurement state.")

    rows = copy_for_pandas_writes(
        december_person_rows.loc[:, SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS]
    )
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
        .agg(
            liquid=("liquid", "sum"),
            receipt=("receipt", "max"),
            transfers=("TPTRNINC", "sum"),
            members=("PNUM", "size"),
        )
        .join(
            reference.set_index(key)[["THTOTINC", "RHPOV", "TEHC_ST", "WPFINWGT"]],
            how="left",
        )
    )
    households = households.loc[
        households["TEHC_ST"].isin(states)
        & households["RHPOV"].gt(0)
        & households["WPFINWGT"].gt(0)
        & np.isfinite(households["WPFINWGT"])
        & np.isfinite(households["RHPOV"])
        & np.isfinite(households["THTOTINC"])
    ]
    ratio = (households["THTOTINC"] - households["transfers"]) / households["RHPOV"]
    income = _bands(ratio.to_numpy(), SNAP_FILL_INCOME_BAND_EDGES)
    asset = _bands(households["liquid"].to_numpy(), SNAP_FILL_ASSET_BAND_EDGES)
    small = households["members"].to_numpy() <= 2
    if not (small & (ratio.to_numpy() < 2)).any():
        raise ValueError(
            "SNAP fill propensity has no SIPP household in the measurement sample."
        )

    weight = households["WPFINWGT"].to_numpy(dtype=np.float64)
    received = weight * households["receipt"].to_numpy(dtype=bool)

    def receipt(mask: np.ndarray) -> _Receipt:
        total = float(weight[mask].sum())
        return _Receipt(
            int(mask.sum()),
            total,
            float(received[mask].sum()) / total if total else None,
        )

    incomes = range(len(SNAP_FILL_INCOME_BAND_LABELS))
    assets = range(len(SNAP_FILL_ASSET_BAND_LABELS))
    cells = tuple(
        receipt(small & (income == i) & (asset == a)) for i in incomes for a in assets
    )
    # Normalize on supported cells only. An unstable donor rate cannot change
    # even the scale of the draw for units in the measured cells.
    supported = [
        cell for cell in cells[: -len(assets)] if cell.households >= min_households
    ]
    total = sum(cell.weight for cell in supported)
    rate = sum(cell.weight * cell.rate for cell in supported) / total if total else None
    positive = [cell.rate / rate for cell in supported if cell.rate]
    floor = min([1.0, *positive])
    factors = []
    for index, cell in enumerate(cells):
        fallback = _fallback(index // len(assets), cell, min_households)
        if fallback == "above_gross_limit":
            factors.append(1.0)
        elif fallback:
            factors.append(floor)
        else:
            factors.append(cell.rate / rate)

    return SnapFillAssetPropensity(
        factors=tuple(factors),
        cells=cells,
        small=tuple(receipt(small & (income == i)) for i in incomes),
        large=tuple(receipt(~small & (income == i)) for i in incomes),
        state_fips=tuple(sorted(states)),
        min_households=min_households,
        reference_rate=rate,
    )


# Disjoint reported money income leaves. Keep losses signed. In particular,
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
)


# U.S. Census Bureau, Poverty Thresholds for 2024 by Size of Family and
# Number of Related Children Under 18 Years.
# https://www2.census.gov/programs-surveys/cps/tables/time-series/historical-poverty-thresholds/thresh24.xlsx
# Every pooled row represents 2024 dollars.
# Only the under-65 singleton row is available pending the Census workbook.
_POVERTY_THRESHOLDS_2024 = np.array([[16_320]])
_POVERTY_THRESHOLDS_2024.flags.writeable = False


def us_snap_unit_income_ratio(frame: Frame) -> np.ndarray:
    """Annual reported money income over a fixed threshold, in SPM-unit order.

    The household head is the reference person where present. In secondary
    SPM units use the first adult in frame order (first member if none).
    Approximate related children by dependent minors in the SPM unit, excluding
    unrelated minors where the relationship input is available.
    """
    person = frame.table("person")
    units = pd.Index(frame.table("spm_unit")["spm_unit_id"])
    pos = units.get_indexer(person["person_spm_unit_id"])
    size = np.bincount(pos, minlength=len(units))
    if (size == 0).any():
        raise ValueError("SNAP fill requires members for every SPM unit.")

    # The US dataset constructor migrates the frame's four Social Security
    # component columns to *_reported. Read those same inputs exactly once.
    sources = [
        f"{name}_reported" if f"{name}_reported" in person else name
        for name in SOCIAL_SECURITY_COMPONENTS
    ]
    income = np.zeros(len(person))
    for column in (*SNAP_FILL_INCOME_COLUMNS, *sources):
        if column in person:
            income += (
                pd.to_numeric(person[column], errors="coerce").fillna(0).to_numpy()
            )
    total = np.bincount(pos, weights=income, minlength=len(units))

    age = pd.to_numeric(person["age"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(age).all():
        raise ValueError("SNAP fill needs age for every person.")
    adult = (age >= 18) | ((age >= 15) & spm_independence_role(person)[0])
    head = np.zeros(len(person), dtype=bool)
    if "is_household_head" in person:
        head = person["is_household_head"].fillna(False).to_numpy(dtype=bool)
    child = ~adult & ~head
    if "is_related_to_head_or_spouse" in person:
        related = person["is_related_to_head_or_spouse"]
        child &= related.fillna(True).to_numpy(dtype=bool)
    children = np.bincount(pos[child], minlength=len(units))

    # Within each priority level reduce ties to the first person. No sorting
    # or copying of the full person table is necessary.
    priority = np.where(head, 0, np.where(adult, 1, 2))
    first = np.full(len(units), 3 * len(person))
    np.minimum.at(first, pos, priority * len(person) + np.arange(len(person)))
    older = age[first % len(person)] >= 65
    size = np.minimum(size, 9)
    children = np.minimum(children, size - 1)
    row = size - 1 + np.where((size <= 2) & older, 9, 0)
    if (row >= len(_POVERTY_THRESHOLDS_2024)).any():
        raise ValueError(
            "SNAP fill needs the complete 2024 Census poverty threshold table "
            "for older or multi-person units."
        )
    return total / _POVERTY_THRESHOLDS_2024[row, children]


def us_snap_unit_fill_propensity(
    frame: Frame, propensity: SnapFillAssetPropensity
) -> np.ndarray:
    """Each unit's joint factor, in the frame's SPM-unit order.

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
    return propensity.factor_for(unit_liquid, us_snap_unit_income_ratio(frame))
