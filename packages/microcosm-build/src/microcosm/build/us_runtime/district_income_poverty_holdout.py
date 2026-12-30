"""Held-out congressional-district income and poverty, never a calibration target.

The US local-area build fits district population, age bands, tax amounts and
returns by adjusted gross income. It fits neither median household income nor
poverty. A file can meet every target and still rank districts wrongly: over 30 districts, one release's SPM poverty
rates correlated with ACS district poverty at 0.08 (microcosm#1673). This
module compares a file's districts with ACS 2024 1-year estimates for the
119th Congress. It reports; it fits, gates and simulates nothing.

Three comparisons per district:

- median household market income against ACS median household income (B19013);
- the share of people in SPM poverty against the ACS official poverty rate
  (B17001);
- the share of people under 18 in SPM poverty against the ACS official poverty
  rate of people under 18 (B17001).

The model and ACS measure different things. Market income leaves out Social
Security, SSI and other benefits, which B19013 counts, and the SPM differs
from the official measure in resources, thresholds and units. The levels are
therefore not expected to agree. The ranks across districts are the signal.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "ACS_DISTRICT_REFERENCE_RESOURCE",
    "DISTRICT_HOUSEHOLD_COLUMNS",
    "DISTRICT_MEASURES",
    "acs_district_reference",
    "district_code",
    "district_comparison",
    "district_income_poverty_holdout_payload",
    "district_measures",
    "write_district_income_poverty_holdout",
]

ACS_DISTRICT_REFERENCE_RESOURCE = "acs_2024_1yr_district_income_poverty.csv"

MEDIAN_INCOME = "median_household_income"
POVERTY = "poverty_rate"
CHILD_POVERTY = "child_poverty_rate"
#: Each measure's model figure and the ACS figure it is read against.
DISTRICT_MEASURES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        MEDIAN_INCOME: MappingProxyType(
            {
                "model": "weighted median of household_market_income",
                "acs": "median household income (B19013)",
            }
        ),
        POVERTY: MappingProxyType(
            {
                "model": "share of people in SPM poverty (in_poverty)",
                "acs": "share of people below the official poverty level (B17001)",
            }
        ),
        CHILD_POVERTY: MappingProxyType(
            {
                "model": "share of people under 18 in SPM poverty (in_poverty)",
                "acs": (
                    "share of people under 18 below the official poverty level (B17001)"
                ),
            }
        ),
    }
)
_REFERENCE_COUNTS = (
    MEDIAN_INCOME,
    "people",
    "people_below_poverty",
    "children",
    "children_below_poverty",
)
#: One row per household. ``people`` and ``children`` count the members in the
#: SPM universe with a measured poverty indicator, ``poor_*`` those of them in
#: poverty. ``group_quarters`` marks a record that is no household for B19013.
DISTRICT_HOUSEHOLD_COLUMNS = (
    "district",
    "weight",
    "group_quarters",
    "market_income",
    "people",
    "poor_people",
    "children",
    "poor_children",
)

#: The loose check microcosm#1673 applied to its districts, less its SNAP
#: condition (district SNAP is microcosm#240 and #292). A count, not a gate.
WIDE_MISS_CHILD_POVERTY_GAP = 0.20
WIDE_MISS_INCOME_RATIO = (0.6, 1.5)
WIDE_MISS_LOW_POVERTY = 0.03
WIDE_MISS_ACS_POVERTY = 0.09
#: What the rounding of one division or subtraction can add to a figure at its
#: limit: a gap of exactly 20 points isn't over 20.
_ROUNDING = 8 * float(np.finfo(np.float64).eps)


def district_code(value: Any) -> str:
    """A district as Microcosm writes it: ``SSDD``, an at-large seat ``00``.

    Census numbers the District of Columbia's delegate seat 98. No other state
    has a seat of that number.
    """
    number = float(value)
    if not number.is_integer() or not 0 < number < 10_000:
        raise ValueError(f"{value!r} is no four-digit congressional district.")
    code = f"{int(number):04d}"
    if code[2:] != "98":
        return code
    if code[:2] != "11":
        raise ValueError(f"{value!r}: only the District of Columbia has a seat 98.")
    return "1100"


def acs_district_reference(path: Path | str | None = None) -> pd.DataFrame:
    """ACS 2024 1-year district figures, by ``SSDD`` code on the 119th plan.

    The packaged file holds the published counts; the rates are computed here.
    """
    source = (
        files("microcosm.build.us_runtime.data").joinpath(
            ACS_DISTRICT_REFERENCE_RESOURCE
        )
        if path is None
        else Path(path)
    )
    content = source.read_bytes()
    rows = list(csv.DictReader(content.decode("utf-8").splitlines()))
    table = pd.DataFrame(
        [[int(row[name]) for name in _REFERENCE_COUNTS] for row in rows],
        columns=list(_REFERENCE_COUNTS),
        index=pd.Index([district_code(row["district"]) for row in rows]),
        dtype=np.float64,
    )
    if not table.index.is_unique or not (table > 0).all(axis=None):
        raise ValueError("The ACS district file needs one positive row per district.")
    table[POVERTY] = table["people_below_poverty"] / table["people"]
    table[CHILD_POVERTY] = table["children_below_poverty"] / table["children"]
    table = table[list(DISTRICT_MEASURES)].sort_index()
    table.attrs["sha256"] = hashlib.sha256(content).hexdigest()
    return table


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The lowest value that at least half the weight is at or below.

    A running sum finds the place and carries rounding errors, so ``fsum``
    decides there: its sign is exact.
    """
    weighted = weights > 0
    values, weights = values[weighted], weights[weighted]
    if not len(values):
        return math.nan
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]

    def half_is_at_or_below(index: int) -> bool:
        return math.fsum((*weights[: index + 1], *-weights[index + 1 :])) >= 0

    cumulative = np.cumsum(weights)
    index = int(np.searchsorted(cumulative, cumulative[-1] / 2))
    while index > 0 and half_is_at_or_below(index - 1):
        index -= 1
    while not half_is_at_or_below(index):
        index += 1
    return float(values[index])


def _weighted_share(weights: np.ndarray, part: pd.Series, whole: pd.Series) -> float:
    denominator = float((weights * whole.to_numpy()).sum())
    if denominator <= 0:
        return math.nan
    return float((weights * part.to_numpy()).sum()) / denominator


def district_measures(households: pd.DataFrame) -> pd.DataFrame:
    """The model's figures per district from :data:`DISTRICT_HOUSEHOLD_COLUMNS`.

    Group quarters are left out of the median, which B19013 takes over
    households. The poverty shares count whoever ``people`` counts, so the
    caller decides who is in the SPM universe. A share with no weight behind it
    is missing. ``households`` and ``effective_households``, the Kish effective
    sample size, count rows outside group quarters: copies of one survey
    household are rows of their own, so neither says how many distinct
    households stand behind a figure.
    """
    missing = [c for c in DISTRICT_HOUSEHOLD_COLUMNS if c not in households]
    if missing:
        raise ValueError(f"District measures need household column(s) {missing}.")
    numbers = households[list(DISTRICT_HOUSEHOLD_COLUMNS[3:])].assign(
        weight=households["weight"]
    )
    numbers = numbers.astype(np.float64)
    if not np.isfinite(numbers.to_numpy()).all() or (numbers["weight"] < 0).any():
        raise ValueError("District measures need finite values and weights >= 0.")
    position, values = pd.factorize(households["district"])
    if (position < 0).any():
        raise ValueError("District measures need a district for every household.")
    codes = np.asarray([district_code(value) for value in values], dtype=object)[
        position
    ]
    numbers["housing_unit"] = ~households["group_quarters"].to_numpy(dtype=bool)
    rows = {}
    for code, group in numbers.groupby(codes, sort=True):
        weight = group["weight"].to_numpy()
        housed = group[group["housing_unit"]]
        housed_weight = housed["weight"].to_numpy()
        total = float(housed_weight.sum())
        rows[code] = {
            "households": len(housed),
            "effective_households": (
                total**2 / float((housed_weight**2).sum()) if total > 0 else 0.0
            ),
            MEDIAN_INCOME: _weighted_median(
                housed["market_income"].to_numpy(), housed_weight
            ),
            POVERTY: _weighted_share(weight, group["poor_people"], group["people"]),
            CHILD_POVERTY: _weighted_share(
                weight, group["poor_children"], group["children"]
            ),
        }
    columns = ["households", "effective_households", *DISTRICT_MEASURES]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def _deviations(values: pd.Series, groups: Any = None) -> np.ndarray:
    """Each value less its mean, or less its group's mean.

    The smallest value goes off first. So a constant leaves zeros, not a
    rounding error that would correlate, and values that differ only in their
    last digits keep their differences. Whole numbers are subtracted as Python
    integers: a difference can be too large for their own type, and a float
    drops the last digits of a large one. All other values become floats of
    double width first.
    """
    if pd.api.types.is_integer_dtype(values):
        values = values.astype(object).where(values.notna(), np.nan)
    else:
        values = values.astype(np.float64)
    key = np.zeros(len(values)) if groups is None else groups
    above = (values - values.groupby(key).transform("min")).astype(np.float64)
    return (above - above.groupby(key).transform("mean")).to_numpy()


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pearson's r of two sets of deviations.

    ``None`` for under three pairs or a side that doesn't vary. Each side is
    divided by its largest deviation first, so that no square overflows.
    """
    if len(x) < 3 or not x.any() or not y.any():
        return None
    x, y = x / np.abs(x).max(), y / np.abs(y).max()
    spread = math.sqrt(float((x**2).sum()) * float((y**2).sum()))
    return float(np.clip((x * y).sum() / spread, -1.0, 1.0))


def _correlations(model: pd.Series, acs: pd.Series) -> dict[str, Any]:
    states = model.index.str[:2].to_numpy()
    shared = pd.Series(states).duplicated(keep=False).to_numpy()
    return {
        "districts": len(model),
        "pearson": _pearson(_deviations(model), _deviations(acs)),
        "spearman": _pearson(_deviations(model.rank()), _deviations(acs.rank())),
        "within_state_pearson": _pearson(
            _deviations(model[shared], states[shared]),
            _deviations(acs[shared], states[shared]),
        ),
    }


def _wide_misses(model: pd.DataFrame, acs: pd.DataFrame) -> dict[str, list[str]]:
    ratio = model[MEDIAN_INCOME] / acs[MEDIAN_INCOME]
    low, high = WIDE_MISS_INCOME_RATIO
    conditions = {
        "child_poverty_gap": (
            (model[CHILD_POVERTY] - acs[CHILD_POVERTY]).abs()
            > WIDE_MISS_CHILD_POVERTY_GAP + _ROUNDING
        ),
        "income_ratio": (ratio < low - _ROUNDING) | (ratio > high + _ROUNDING),
        "low_poverty": (model[POVERTY] < WIDE_MISS_LOW_POVERTY - _ROUNDING)
        & (acs[POVERTY] >= WIDE_MISS_ACS_POVERTY - _ROUNDING),
    }
    return {
        name: sorted(model.index[condition]) for name, condition in conditions.items()
    }


def district_comparison(model: pd.DataFrame, acs: pd.DataFrame) -> dict[str, Any]:
    """How a file's districts track ACS: correlations, gaps and wide misses.

    Both tables are indexed by ``SSDD`` code with :data:`DISTRICT_MEASURES`
    columns. A district outside the ACS table raises. Two plans share most of
    their numbers, so the numbers alone don't show that a file is on the 119th
    Congress's plan: the caller has to know that. A district with no figure is
    left out of that measure's statistics, whose ``districts`` says how many
    entered.
    """
    unknown = sorted(set(model.index) - set(acs.index))
    if unknown:
        raise ValueError(
            f"{len(unknown)} district(s) are not on the 119th Congress plan of the "
            f"ACS table (first: {unknown[0]})."
        )
    acs = acs.loc[model.index]
    measures = {}
    for name in DISTRICT_MEASURES:
        known = model[name].notna()
        ours, theirs = model.loc[known, name], acs.loc[known, name]
        result = _correlations(ours, theirs)
        if name == MEDIAN_INCOME:
            result["median_ratio"] = float((ours / theirs).median())
        else:
            result["median_difference_pp"] = float(100 * (ours - theirs).median())
        measures[name] = result
    wide = _wide_misses(model, acs)
    return {
        "measures": measures,
        "wide_misses": {
            "districts": sorted(set().union(*wide.values())),
            "by_condition": wide,
        },
    }


def _strict(value: Any) -> Any:
    """Plain JSON values, with a missing number as null."""
    if isinstance(value, Mapping):
        return {str(key): _strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    return int(value) if isinstance(value, np.integer) else value


def _group_payload(households: pd.DataFrame, acs: pd.DataFrame) -> dict[str, Any]:
    model = district_measures(households)
    effective = model["effective_households"]
    quarters = int(households["group_quarters"].astype(bool).sum())
    return {
        "records": len(households),
        "households": len(households) - quarters,
        "group_quarters_records_outside_the_median": quarters,
        "districts_with_records": len(model),
        "districts_without_households": sorted(
            set(acs.index) - set(model.index[model["households"] > 0])
        ),
        "effective_households": {
            "lowest": float(effective.min()),
            "median": float(effective.median()),
        },
        **district_comparison(model, acs),
        "by_district": {
            code: {
                "households": row["households"],
                "effective_households": row["effective_households"],
                "model": {name: row[name] for name in DISTRICT_MEASURES},
                "acs": {name: acs.at[code, name] for name in DISTRICT_MEASURES},
            }
            for code, row in model.iterrows()
        },
    }


def district_income_poverty_holdout_payload(
    households: pd.DataFrame,
    *,
    period: int,
    acs: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """The report over every household row, and over each source of rows apart.

    ``households`` holds :data:`DISTRICT_HOUSEHOLD_COLUMNS`, and ``source``
    when the caller can name where each row came from. The report on one
    source keeps the file's weights.
    """
    acs = acs_district_reference() if acs is None else acs
    payload = {
        "schema_version": 1,
        "issue": "microcosm#1673",
        "period": int(period),
        "target_role": "validation",
        "enforced": False,
        "used_for_calibration": False,
        "definitions": {
            **DISTRICT_MEASURES,
            "effective_households": (
                "Kish effective sample size of the rows' weights; copies of one "
                "survey household count as rows of their own"
            ),
            "within_state_pearson": (
                "Pearson's r of the districts' differences from their state's "
                "mean, over states with two or more districts"
            ),
            "wide_misses": {
                "child_poverty_gap": (
                    f"child poverty over {100 * WIDE_MISS_CHILD_POVERTY_GAP:g} "
                    "points from ACS"
                ),
                "income_ratio": (
                    "median income below {:g} or above {:g} times ACS".format(
                        *WIDE_MISS_INCOME_RATIO
                    )
                ),
                "low_poverty": (
                    f"poverty under {100 * WIDE_MISS_LOW_POVERTY:g}% where ACS has "
                    f"{100 * WIDE_MISS_ACS_POVERTY:g}% or more"
                ),
            },
        },
        "benchmark": {
            "source": "ACS 2024 1-year, tables B19013 and B17001",
            "district_plan": "119th Congress",
            "file": ACS_DISTRICT_REFERENCE_RESOURCE,
            "sha256": acs.attrs.get("sha256"),
        },
        "comparability": (
            "The levels are not expected to agree: market income leaves out the "
            "benefits B19013 counts, and SPM poverty is not official poverty. "
            f"The model's figures are for {int(period)} and ACS's for 2024. "
            "The model's median leaves out every record that the file marks as "
            "group quarters. Its "
            "poverty shares leave out the ACS's group quarters and keep the "
            "ASEC's, which belong to the CPS's SPM universe. B17001 leaves out "
            "institutions, military quarters, college dormitories and unrelated "
            "people under 15."
        ),
        "all": _group_payload(households, acs),
    }
    if "source" in households:
        payload["by_source"] = {
            str(source): _group_payload(rows, acs)
            for source, rows in households.groupby("source", sort=True)
        }
    return _strict(payload)


def write_district_income_poverty_holdout(
    payload: Mapping[str, Any], path: Path | str
) -> Path:
    path = Path(path)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path
