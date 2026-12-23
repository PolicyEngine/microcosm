"""Held-out population-structure checks, never calibration targets.

The US target surface pins people by state, age and sex, tax returns, and
Social Security dollars by payment type, but no household-type, marital-status
or beneficiary-count series. A release can therefore meet every target while
married couples make up most of its older population and its Social Security
dollars sit on too few, or synthetic, beneficiaries (microcosm#880, #1212,
#1213, #1214). This module reports those margins beside the other post-export
diagnostics. It reads the written H5 directly and simulates, fits and enforces
nothing.

Five comparisons, each against fixed published observations:

- Household types (married couple, cohabiting couple, and a man or a woman
  without a spouse or partner), each also with own children under 18: ACS 2024
  1-year data profile DP02. This is the one comparison that also reports the
  weights calibration started from, because calibration can move households
  between types that no target counts (microcosm#880).
- Marital status of people 65 and over, by sex: ACS 2024 1-year table B12002.
- People 65 and over who live alone: ACS 2024 1-year table B09021.
- People receiving Social Security, total, 65 and over, and under 65:
  SSA Monthly Statistical Snapshot, December 2024, Table 1.
- Beneficiaries by component against the benefit types behind the release's
  SSA payment targets (retired-worker, disabled-worker, survivor, spouse and
  child): the same snapshot's Table 2.

A structural field counts people with more than one positive Social
Security component. The CPS-carried split assigns each reporter's whole
benefit to one component, so a positive count points to imputed records
(microcosm#1214). It doesn't check entitlement exactly: SSA counts a dually
entitled beneficiary once in Table 1 and under each benefit in Table 2.

The work check compares adults aged 18–59 in one-person and multi-person
SPM units. It excludes unknown work status from both shares and reports it
separately. Its benchmark awaits a tabulation of public CPS ASEC records.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

# The CPS A_MARITL -> ACS B12002 status table lives in the shared constants
# module; it stays importable from here under its name.
from microcosm.build.cps_constants import A_MARITL_STATUS
from microcosm.build.us_runtime.spm_universe_source import ASEC_NATIVE_UNIT_COLUMN

#: CPS PERRP code 48, "Child" (ASEC persons' expanded relationship categories).
_PERRP_CHILD = 48

SOCIAL_SECURITY_COMPONENTS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
)
MARITAL_STATUSES = ("married", "widowed", "divorced", "separated", "never_married")
OLDER_AGE = 65


@dataclass(frozen=True)
class MaritalCounts:
    married_spouse_present: int
    married_spouse_absent_other: int
    separated: int
    widowed: int
    divorced: int
    never_married: int

    @property
    def total(self) -> int:
        return (
            self.married_spouse_present
            + self.married_spouse_absent_other
            + self.separated
            + self.widowed
            + self.divorced
            + self.never_married
        )

    def counts(self) -> dict[str, int]:
        return {
            "married": self.married_spouse_present + self.married_spouse_absent_other,
            "widowed": self.widowed,
            "divorced": self.divorced,
            "separated": self.separated,
            "never_married": self.never_married,
        }

    def shares(self) -> dict[str, float]:
        return {status: n / self.total for status, n in self.counts().items()}

    def __add__(self, other: MaritalCounts) -> MaritalCounts:
        return MaritalCounts(
            *(
                getattr(self, field) + getattr(other, field)
                for field in self.__dataclass_fields__
            )
        )


#: ACS 2024 1-year, national, B12002 (sex by marital status by age; universe:
#: population 15 years and over). Each count sums the 65-74, 75-84 and 85+
#: cells: men B12002_015-017 (never married), 031-033 (spouse present),
#: 047-049 (separated), 062-064 (spouse absent, other), 077-079 (widowed),
#: 092-094 (divorced); women the same rows offset by 93.
ACS_2024_B12002_65_PLUS = MappingProxyType(
    {
        "male": MaritalCounts(
            married_spouse_present=17_915_854,
            married_spouse_absent_other=891_428,
            separated=359_868,
            widowed=2_834_778,
            divorced=3_671_510,
            never_married=2_009_873,
        ),
        "female": MaritalCounts(
            married_spouse_present=14_820_691,
            married_spouse_absent_other=766_485,
            separated=392_837,
            widowed=9_531_373,
            divorced=5_794_197,
            never_married=2_256_389,
        ),
    }
)
ACS_2024_B12002_SOURCE_URL = (
    "https://api.census.gov/data/2024/acs/acs1?get=group(B12002)&for=us:1"
)

#: ACS 2024 1-year, national, B09021 (living arrangements of adults 18 years
#: and over; universe: population 18+ in households): 65 years and over
#: (B09021_022E) and its "lives alone" row (B09021_023E).
ACS_2024_B09021_65_PLUS_ADULTS = 59_418_120
ACS_2024_B09021_65_PLUS_LIVES_ALONE = 15_784_869
ACS_2024_B09021_SOURCE_URL = (
    "https://api.census.gov/data/2024/acs/acs1?get=group(B09021)&for=us:1"
)

SSA_SNAPSHOT_2024_12_SOURCE_URL = (
    "https://www.ssa.gov/policy/docs/quickfacts/stat_snapshot/2024-12.html"
)


@dataclass(frozen=True)
class SocialSecurityPeople:
    """SSA snapshot Table 1 people receiving Social Security (thousands)."""

    social_security_only: int
    both_social_security_and_ssi: int

    @property
    def total(self) -> int:
        return 1_000 * (self.social_security_only + self.both_social_security_and_ssi)


#: SSA Monthly Statistical Snapshot, December 2024, Table 1 (thousands).
#: The table counts dual entitlement once. "Under 65" adds the "disabled,
#: under age 65" and "other" rows, and every count leaves out SSI-only
#: recipients.
SSA_SNAPSHOT_2024_12_TABLE_1 = MappingProxyType(
    {
        "all": SocialSecurityPeople(65_522, 2_533),
        "65_plus": SocialSecurityPeople(53_595, 1_403),
        "under_65": SocialSecurityPeople(6_387 + 5_540, 1_130),
    }
)

#: SSA Monthly Statistical Snapshot, December 2024, Table 2 beneficiaries
#: (thousands), grouped as the release's SSA payment targets label them
#: (Annual Statistical Supplement payment types): retired-worker,
#: disabled-worker, survivor, and spouse and child benefits.
SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT = MappingProxyType(
    {
        "social_security_retirement": MappingProxyType({"retired_workers": 51_773}),
        "social_security_disability": MappingProxyType({"disabled_workers": 7_231}),
        "social_security_survivors": MappingProxyType(
            {
                "children_of_deceased_workers": 2_051,
                "widowed_mothers_and_fathers": 104,
                "nondisabled_widowers": 3_434,
                "disabled_widowers": 196,
                "parents_of_deceased_workers": 1,
            }
        ),
        "social_security_dependents": MappingProxyType(
            {
                "spouses_of_retired_workers": 1_862,
                "children_of_retired_workers": 714,
                "spouses_of_disabled_workers": 86,
                "children_of_disabled_workers": 1_005,
            }
        ),
    }
)
SSA_SNAPSHOT_2024_12_TABLE_2_TOTAL = 68_456


@dataclass(frozen=True)
class HouseholdCounts:
    households: int
    with_own_children_under_18: int


#: ACS 2024 1-year, national, data profile DP02 "Households by type":
#: DP02_0002E and 0003E, 0004E and 0005E, 0006E and 0007E, 0010E and 0011E. The
#: four types add up to DP02_0001E, total households.
ACS_2024_DP02_HOUSEHOLDS = MappingProxyType(
    {
        "married_couple": HouseholdCounts(61_980_084, 22_999_943),
        "cohabiting_couple": HouseholdCounts(9_593_464, 2_949_936),
        "man_no_spouse_or_partner": HouseholdCounts(24_549_743, 1_595_145),
        "woman_no_spouse_or_partner": HouseholdCounts(36_613_855, 6_157_028),
    }
)
ACS_2024_DP02_TOTAL_HOUSEHOLDS = 132_737_146
ACS_2024_DP02_SOURCE_URL = "https://data.census.gov/table/ACSDP1Y2024.DP02?g=010XX00US"


def _benchmark_people(component: str) -> int:
    return 1_000 * sum(SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT[component].values())


def _share(numerator: float, denominator: float) -> float | None:
    """A weighted share, clipped to [0, 1] against float summation residue.

    A group without weight has no share, and a non-finite total raises.
    """
    if not (np.isfinite(numerator) and np.isfinite(denominator)):
        raise ValueError("Population structure shares need finite totals.")
    if denominator <= 0:
        return None
    return min(1.0, max(0.0, numerator / denominator))


def _require_finite(value: Any) -> None:
    """Refuse any non-finite number, which strict JSON cannot hold.

    Near the float64 limit a subset of weights can sum to infinity while the
    full total stays finite, so the payload checks every number it reports.
    """
    if isinstance(value, Mapping):
        for item in value.values():
            _require_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _require_finite(item)
    elif isinstance(value, (float, np.floating)) and not math.isfinite(value):
        raise ValueError("Population structure reports only finite numbers.")


def _difference_pp(model: float | None, benchmark: float) -> float | None:
    return None if model is None else 100.0 * (model - benchmark)


def _relative(model: float, benchmark: float) -> float:
    return model / benchmark - 1.0


def _flag(values: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    """A boolean person flag that reads missing values (NaN, None, NA) as False."""
    if values is None:
        return np.zeros(shape, dtype=bool)
    return pd.Series(values).fillna(False).astype(bool).to_numpy()


def _marital_status(
    marital_code: np.ndarray | None,
    *,
    is_surviving_spouse: np.ndarray | None,
    is_separated: np.ndarray | None,
    spouse_present: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Status labels per person and the measure that derives them.

    With ``A_MARITL``, any value outside CPS codes 1-7 (missing, 0, a donor
    record without a CPS code) gets the label ``unknown``, and the report
    counts it, so one bad value never blanks the report.
    """
    if marital_code is not None:
        codes = np.asarray(marital_code, dtype=np.float64)
        labels = np.full(codes.shape, "unknown", dtype=object)
        for code, status in A_MARITL_STATUS.items():
            labels[codes == code] = status
        return labels, "A_MARITL (CPS ASEC marital status)"
    # Releases without the raw code: married = a resident spouse in the
    # person's marital unit; widowed and separated from the engine inputs the
    # relationship stage derives from A_MARITL (codes 4 and 6). These inputs
    # cannot tell divorced, never-married and spouse-absent people apart, so
    # the report counts them together.
    shape = spouse_present.shape
    labels = np.full(shape, "other_unmarried_or_spouse_absent", dtype=object)
    labels[_flag(is_separated, shape)] = "separated"
    labels[_flag(is_surviving_spouse, shape)] = "widowed"
    labels[np.asarray(spouse_present, dtype=bool)] = "married_spouse_present"
    return labels, "marital-unit spouse, is_surviving_spouse, is_separated"


def zero_weeks_by_spm_size(
    *,
    age: np.ndarray,
    spm_unit_id: np.ndarray | None,
    weights: np.ndarray,
    worked_last_year: np.ndarray | None = None,
    wkswork: np.ndarray | None = None,
    spm_id_fallback: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure zero weeks among adults with known work status in each group.

    Inputs are aligned person rows. Prefer the validated work flag on a
    release. When only raw WKSWORK is available, validate its codes here.
    """
    if spm_unit_id is None:
        return {"status": "unavailable", "reason": "Missing person_spm_unit_id."}
    # Children and older members also determine whether an adult lives alone
    # in their SPM unit. Multiple such units can share a household.
    unit, ids = pd.factorize(np.asarray(spm_unit_id))
    if (unit < 0).any():
        return {"status": "unavailable", "reason": "Incomplete SPM membership."}
    size = np.bincount(unit)[unit]
    adults = (age >= 18) & (age < 60)

    # org_wages validates WKSWORK before creating this flag. Never substitute
    # weeks_worked, which hours_worked zero-fills for missing responses.
    if worked_last_year is not None:
        source = "worked_last_year"
        flag = pd.Series(worked_last_year)
        zero = flag.isin([False]).to_numpy()
        known = zero | flag.isin([True]).to_numpy()
    elif wkswork is not None:
        source = "WKSWORK"
        weeks = pd.to_numeric(pd.Series(wkswork), errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        known = (weeks >= 0) & (weeks <= 52) & (weeks == np.floor(weeks))
        zero = weeks == 0
    else:
        source = None
        known = zero = np.zeros(age.shape, dtype=bool)

    fallback = None
    if spm_id_fallback is not None:
        # One visible fallback applies to the entire unit, even if the
        # member with the missing ID is outside the age range.
        fallback = np.full(len(ids), np.nan)
        np.fmax.at(fallback, unit, spm_id_fallback)

    def group(mask: np.ndarray) -> dict[str, Any]:
        denominator = mask & known
        numerator = denominator & zero
        unknown = mask & ~known
        weighted_numerator = float(weights[numerator].sum())
        weighted_denominator = float(weights[denominator].sum())
        fallback_count = None
        if fallback is not None:
            flags = fallback[np.unique(unit[mask])]
            if np.isfinite(flags).any():
                fallback_count = int((flags == 1).sum())
        return {
            "weighted_numerator": weighted_numerator,
            "weighted_denominator": weighted_denominator,
            "share": _share(weighted_numerator, weighted_denominator),
            "records": int(mask.sum()),
            "numerator_records": int(numerator.sum()),
            "denominator_records": int(denominator.sum()),
            "unknown_work_records": int(unknown.sum()),
            "weighted_unknown_work": float(weights[unknown].sum()),
            "fallback_spm_units": fallback_count,
        }

    return {
        "work_source": source,
        "one_person": group(adults & (size == 1)),
        "multi_person": group(adults & (size > 1)),
    }


def household_types(
    *,
    age: np.ndarray,
    is_female: np.ndarray,
    household_id: np.ndarray,
    spouse_present: np.ndarray,
    weights: np.ndarray,
    is_household_head: np.ndarray | None,
    is_unmarried_partner: np.ndarray | None,
    relationship_code: np.ndarray | None,
    starting_weights: np.ndarray | None,
    starting_weights_note: str | None = None,
) -> dict[str, Any]:
    """Household types at final and, when given, starting weights, against ACS.

    A household takes its type from its householder: married when the
    householder's spouse is present, else cohabiting when an unmarried partner
    is, else the householder's sex. Own children are the householder's children
    under 18, by the CPS relationship code; unless everyone has that code, their
    rows are null. ``starting_weights`` are the household weights calibration
    began from, one per person like ``weights``; ``starting_weights_note`` says
    why they are missing. Missing flags, or a household without exactly one
    householder, make the section unavailable with the reason. They never stop
    the other sections.
    """
    if is_household_head is None or is_unmarried_partner is None:
        absent = [
            name
            for name, values in (
                ("is_household_head", is_household_head),
                ("is_unmarried_partner_of_household_head", is_unmarried_partner),
            )
            if values is None
        ]
        return {"status": "unavailable", "reason": f"the file has no {absent}."}
    head = _flag(is_household_head, age.shape)
    _, index = np.unique(household_id, return_inverse=True)
    n = int(index.max()) + 1 if len(index) else 0
    heads = np.bincount(index[head], minlength=n)
    if n == 0 or (heads != 1).any():
        return {
            "status": "unavailable",
            "reason": (
                f"{int((heads != 1).sum())} of {n} household(s) don't have "
                "exactly one householder."
            ),
        }

    def of_head(values: np.ndarray) -> np.ndarray:
        out = np.empty(n, dtype=values.dtype)
        out[index[head]] = values[head]
        return out

    def any_member(mask: np.ndarray) -> np.ndarray:
        return np.bincount(index[mask], minlength=n) > 0

    married = of_head(spouse_present)
    partner = ~married & any_member(_flag(is_unmarried_partner, age.shape))
    woman = of_head(is_female)
    types = {
        "married_couple": married,
        "cohabiting_couple": partner,
        "man_no_spouse_or_partner": ~married & ~partner & ~woman,
        "woman_no_spouse_or_partner": ~married & ~partner & woman,
    }
    own_child = None
    if relationship_code is not None:
        code = pd.to_numeric(pd.Series(relationship_code), errors="coerce")
        if code.notna().all():
            own_child = any_member((code == _PERRP_CHILD).to_numpy() & (age < 18))
    bases = {"final": of_head(weights)}
    if starting_weights is not None:
        bases["starting"] = of_head(starting_weights)

    def row(mask: np.ndarray | None, benchmark: int) -> dict[str, Any]:
        out: dict[str, Any] = {
            "benchmark_households": benchmark,
            "benchmark_share": benchmark / ACS_2024_DP02_TOTAL_HOUSEHOLDS,
        }
        for basis in ("starting", "final"):
            w = bases.get(basis)
            if w is None or mask is None:
                out[basis] = None
                continue
            weighted = float(w[mask].sum())
            share = _share(weighted, float(w.sum()))
            out[basis] = {
                "weighted_households": weighted,
                "share": share,
                "difference_percentage_points": _difference_pp(
                    share, out["benchmark_share"]
                ),
            }
        return out

    rows = []
    for name, mask in types.items():
        counts = ACS_2024_DP02_HOUSEHOLDS[name]
        rows.append(
            {
                "household_type": name,
                "all": row(mask, counts.households),
                "with_own_children_under_18": row(
                    None if own_child is None else mask & own_child,
                    counts.with_own_children_under_18,
                ),
            }
        )
    return {
        "status": "available",
        "measure": (
            "Households by the householder's spouse, partner and sex, as shares "
            "of all households. Starting weights are the ones calibration began "
            "from."
        ),
        "weighted_households": {
            basis: float(w.sum()) for basis, w in sorted(bases.items())
        },
        "starting_weights_note": (
            None
            if starting_weights is not None
            else starting_weights_note or "No calibration file was given."
        ),
        "by_type": rows,
        "benchmark": {
            "source": "ACS 2024 1-year, data profile DP02, national",
            "source_url": ACS_2024_DP02_SOURCE_URL,
            "total_households": ACS_2024_DP02_TOTAL_HOUSEHOLDS,
        },
        "note": (
            "No target counts household types, so calibration can move weight "
            "between them. The model's household total isn't held to ACS, so "
            "compare shares."
        ),
    }


def population_structure_holdout_payload(
    *,
    age: np.ndarray,
    is_female: np.ndarray,
    household_id: np.ndarray,
    marital_unit_id: np.ndarray,
    components: Mapping[str, np.ndarray],
    weights: np.ndarray,
    period: int,
    marital_code: np.ndarray | None = None,
    is_surviving_spouse: np.ndarray | None = None,
    is_separated: np.ndarray | None = None,
    spm_unit_id: np.ndarray | None = None,
    worked_last_year: np.ndarray | None = None,
    wkswork: np.ndarray | None = None,
    spm_id_fallback: np.ndarray | None = None,
    is_household_head: np.ndarray | None = None,
    is_unmarried_partner: np.ndarray | None = None,
    relationship_code: np.ndarray | None = None,
    starting_weights: np.ndarray | None = None,
    starting_weights_note: str | None = None,
    release_id: str | None = None,
) -> dict[str, Any]:
    """Population-structure comparisons from aligned person arrays.

    ``weights`` are each person's household weight, and ``starting_weights``
    the weight that household had before calibration. A person lives alone when
    no other person shares their ``household_id``; a spouse is present when
    another adult shares their ``marital_unit_id``. Empty weighted groups
    report null shares, never zero or a failure.
    """
    age = np.asarray(age, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    is_female = np.asarray(is_female, dtype=bool)
    household_id = np.asarray(household_id)
    marital_unit_id = np.asarray(marital_unit_id)
    arrays = {
        "is_female": is_female,
        "household_id": household_id,
        "marital_unit_id": marital_unit_id,
        "weights": weights,
    }
    missing = [name for name in SOCIAL_SECURITY_COMPONENTS if name not in components]
    if missing:
        raise ValueError(f"Population structure needs component(s) {missing}.")
    component_values = {
        name: np.asarray(components[name], dtype=np.float64)
        for name in SOCIAL_SECURITY_COMPONENTS
    }
    arrays.update(component_values)
    for name, values in (
        ("marital_code", marital_code),
        ("is_surviving_spouse", is_surviving_spouse),
        ("is_separated", is_separated),
        ("spm_unit_id", spm_unit_id),
        ("worked_last_year", worked_last_year),
        ("wkswork", wkswork),
        ("spm_id_fallback", spm_id_fallback),
        ("is_household_head", is_household_head),
        ("is_unmarried_partner", is_unmarried_partner),
        ("relationship_code", relationship_code),
        ("starting_weights", starting_weights),
    ):
        if values is not None:
            arrays[name] = np.asarray(values)
    if age.ndim != 1 or any(values.shape != age.shape for values in arrays.values()):
        raise ValueError(
            "Population structure needs aligned one-dimensional person arrays."
        )
    numeric = [age, weights, *component_values.values()]
    if starting_weights is not None:
        starting_weights = np.asarray(starting_weights, dtype=np.float64)
        numeric.append(starting_weights)
    if (
        any(not np.isfinite(values).all() for values in numeric)
        or np.any(weights < 0)
        or (starting_weights is not None and np.any(starting_weights < 0))
    ):
        raise ValueError(
            "Population structure needs finite values and nonnegative weights."
        )
    # The usual overflow comes from weights whose total exceeds float64; the
    # payload checks every reported number again before it returns.
    with np.errstate(over="ignore"):
        weight_total = weights.sum()
    if not np.isfinite(weight_total):
        raise ValueError("Population structure needs a finite weight total.")

    _, household_index = np.unique(household_id, return_inverse=True)
    household_size = np.bincount(household_index)[household_index]
    adult = age >= 18
    _, unit_index = np.unique(marital_unit_id, return_inverse=True)
    unit_adults = np.bincount(unit_index, weights=adult.astype(np.float64))[unit_index]
    spouse_present = adult & (unit_adults >= 2)
    status, marital_measure = _marital_status(
        marital_code,
        is_surviving_spouse=is_surviving_spouse,
        is_separated=is_separated,
        spouse_present=spouse_present,
    )
    older = age >= OLDER_AGE

    marital_rows = []
    benchmark_all = ACS_2024_B12002_65_PLUS["male"] + ACS_2024_B12002_65_PLUS["female"]
    for sex, mask, benchmark in (
        ("male", older & ~is_female, ACS_2024_B12002_65_PLUS["male"]),
        ("female", older & is_female, ACS_2024_B12002_65_PLUS["female"]),
        ("all", older, benchmark_all),
    ):
        unknown = float(weights[mask & (status == "unknown")].sum())
        total = float(weights[mask & (status != "unknown")].sum())
        benchmark_shares = benchmark.shares()
        if marital_code is None:
            n = benchmark.total
            benchmark_shares = {
                "married_spouse_present": benchmark.married_spouse_present / n,
                "widowed": benchmark.widowed / n,
                "separated": benchmark.separated / n,
                "other_unmarried_or_spouse_absent": (
                    benchmark.divorced
                    + benchmark.never_married
                    + benchmark.married_spouse_absent_other
                )
                / n,
            }
        rows = []
        for label in benchmark_shares:
            share = _share(float(weights[mask & (status == label)].sum()), total)
            rows.append(
                {
                    "status": label,
                    "share": share,
                    "benchmark_share": benchmark_shares[label],
                    "difference_percentage_points": _difference_pp(
                        share, benchmark_shares[label]
                    ),
                }
            )
        marital_rows.append(
            {
                "sex": sex,
                "weighted_people": total,
                "weighted_people_unknown_status": unknown,
                "benchmark_people": benchmark.total,
                "statuses": rows,
            }
        )

    older_people = float(weights[older].sum())
    alone_share = _share(
        float(weights[older & (household_size == 1)].sum()), older_people
    )
    alone_benchmark = (
        ACS_2024_B09021_65_PLUS_LIVES_ALONE / ACS_2024_B09021_65_PLUS_ADULTS
    )

    positive = np.column_stack(
        [component_values[name] > 0 for name in SOCIAL_SECURITY_COMPONENTS]
    )
    n_positive = positive.sum(axis=1)
    beneficiary = n_positive > 0
    people_rows = []
    for key, mask in (
        ("all", np.ones_like(beneficiary)),
        ("65_plus", older),
        ("under_65", ~older),
    ):
        model = float(weights[beneficiary & mask].sum())
        benchmark = SSA_SNAPSHOT_2024_12_TABLE_1[key].total
        people_rows.append(
            {
                "age_group": key,
                "weighted_beneficiaries": model,
                "benchmark_people": benchmark,
                "relative_difference": _relative(model, benchmark),
            }
        )
    component_rows = []
    for index, name in enumerate(SOCIAL_SECURITY_COMPONENTS):
        model = float(weights[positive[:, index]].sum())
        benchmark = _benchmark_people(name)
        single = positive[:, index] & (n_positive == 1)
        component_rows.append(
            {
                "component": name,
                "weighted_people_with_component": model,
                "weighted_people_with_only_this_component": float(
                    weights[single].sum()
                ),
                "benchmark_beneficiaries": benchmark,
                "benchmark_types": {
                    label: 1_000 * value
                    for label, value in SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT[
                        name
                    ].items()
                },
                "relative_difference": _relative(model, benchmark),
            }
        )
    multiple = n_positive > 1
    structure = {
        "people_by_positive_component_count": {
            str(k): {
                "records": int((n_positive == k).sum()),
                "weighted_people": float(weights[n_positive == k].sum()),
            }
            for k in range(len(SOCIAL_SECURITY_COMPONENTS) + 1)
        },
        "records_with_multiple_components": int(multiple.sum()),
        "weighted_people_with_multiple_components": float(weights[multiple].sum()),
        "share_of_beneficiaries_with_multiple_components": _share(
            float(weights[multiple].sum()), float(weights[beneficiary].sum())
        ),
        "note": (
            "The CPS-carried split assigns each reporter's whole benefit to one "
            "component, so a positive count points to imputed records spread "
            "across components. Dual entitlement exists (SSA Table 2 counts a "
            "dually entitled beneficiary under each benefit), so this is not "
            "an exact entitlement check."
        ),
    }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "available",
        "period": int(period),
        "target_role": "validation",
        "enforced": False,
        "used_for_calibration": False,
        "weight_basis": "person's calibrated household_weight",
        "zero_weeks_worked_18_59": {
            "measure": (
                "Adults aged 18–59 with zero weeks worked last year divided by "
                "adults aged 18–59 with known work status, by full SPM unit size."
            ),
            "benchmark": None,
            "benchmark_note": (
                "Run python tools/benchmark_us_zero_weeks.py --person "
                "<income-year> <CPS-ASEC-person.csv> with the following year's "
                "survey. Use its one_person and multi_person shares."
            ),
            "fallback_note": (
                "Distinct SPM units of these adults, unknown work included, with "
                "a member whose native SPM_ID is missing, so the build used the "
                "household partition. Null when the file has no SPM_ID column."
            ),
            **zero_weeks_by_spm_size(
                age=age,
                spm_unit_id=spm_unit_id,
                weights=weights,
                worked_last_year=worked_last_year,
                wkswork=wkswork,
                spm_id_fallback=spm_id_fallback,
            ),
        },
        "household_types": household_types(
            age=age,
            is_female=is_female,
            household_id=household_id,
            spouse_present=spouse_present,
            weights=weights,
            is_household_head=is_household_head,
            is_unmarried_partner=is_unmarried_partner,
            relationship_code=relationship_code,
            starting_weights=starting_weights,
            starting_weights_note=starting_weights_note,
        ),
        "marital_status_65_plus": {
            "measure": marital_measure,
            "benchmark": {
                "source": "ACS 2024 1-year, table B12002, national",
                "source_url": ACS_2024_B12002_SOURCE_URL,
                "universe": "population 15 years and over, 65+ cells",
                "married": (
                    "now married, spouse present or absent (not separated)"
                    if marital_code is not None
                    else "now married, spouse present (the only marriage the "
                    "marital unit shows); spouse-absent married people are in "
                    "other_unmarried_or_spouse_absent"
                ),
            },
            "by_sex": marital_rows,
        },
        "living_alone_65_plus": {
            "measure": "people 65+ who are the only person in their household",
            "weighted_people_65_plus": older_people,
            "share": alone_share,
            "benchmark_share": alone_benchmark,
            "difference_percentage_points": _difference_pp(
                alone_share, alone_benchmark
            ),
            "benchmark": {
                "source": "ACS 2024 1-year, table B09021, national",
                "source_url": ACS_2024_B09021_SOURCE_URL,
                "universe": "adults 18+ in households, 65 years and over",
                "lives_alone": ACS_2024_B09021_65_PLUS_LIVES_ALONE,
                "adults_65_plus": ACS_2024_B09021_65_PLUS_ADULTS,
            },
        },
        "social_security_beneficiaries": {
            "measure": "people with any positive Social Security component",
            "by_age": people_rows,
            "by_component": component_rows,
            "benchmark": {
                "source": "SSA Monthly Statistical Snapshot, December 2024",
                "source_url": SSA_SNAPSHOT_2024_12_SOURCE_URL,
                "people": "Table 1: Social Security only plus both Social Security and SSI",
                "by_component": (
                    "Table 2 beneficiaries grouped as the release's SSA payment "
                    "targets: retired workers; disabled workers; survivors; "
                    "spouses and children of retired and disabled workers"
                ),
                "table_2_total": 1_000 * SSA_SNAPSHOT_2024_12_TABLE_2_TOTAL,
            },
        },
        "social_security_component_structure": structure,
        "comparability": (
            "SSA counts people in current-payment status in December 2024; the "
            f"model counts people with a positive annual benefit in {int(period)}, "
            "which runs somewhat above a December count. The CPS ASEC asks "
            "income only of people 15 and over, so child beneficiaries under 15 "
            "(within SSA's 3.8M children) enter the model only through "
            "imputation. ACS counts the 2024 resident population; the model's "
            "household universe follows the CPS ASEC. The release neither "
            "calibrates to these diagnostics nor gates on them, and they match "
            "neither the population nor the period exactly."
        ),
    }
    _require_finite(payload)
    if release_id is not None:
        payload["release_id"] = release_id
    return payload


def _spm_id_fallback(person: pd.DataFrame) -> np.ndarray | None:
    """Flag people whose native ``SPM_ID`` is visibly missing.

    The builder takes the household partition when a native ID is missing.
    Which source spine a row came from is provenance this module may not
    read (``test_us_spine_blindness``), so only visibly missing IDs count.
    A file without the column gives no evidence either way.
    """
    if ASEC_NATIVE_UNIT_COLUMN not in person.columns:
        return None
    return person[ASEC_NATIVE_UNIT_COLUMN].isna().to_numpy()


def _starting_household_weights(
    calibration_path: Path | str, household_weight: np.ndarray
) -> np.ndarray:
    """The release's starting weights, in the household table's order.

    The calibration file stores both weight vectors in calibration order, which
    is the file's own only if the final weights match row for row. If they
    don't, this refuses instead of pairing weights with the wrong households.
    """
    with np.load(str(calibration_path), allow_pickle=False) as stored:
        final = np.asarray(stored["household_weight"], dtype=np.float64)
        starting = np.asarray(stored["initial_household_weight"], dtype=np.float64)
    if final.shape != household_weight.shape or starting.shape != final.shape:
        raise ValueError(
            f"The calibration file has {len(final)} household weights and the "
            f"release {len(household_weight)}."
        )
    if not np.allclose(final, household_weight, rtol=1e-6, atol=1e-9):
        raise ValueError(
            "The calibration file's final weights aren't the release's, row for row."
        )
    return starting


def population_structure_holdout_from_h5(
    dataset_path: Path | str,
    *,
    period: int,
    release_id: str | None = None,
    calibration_path: Path | str | None = None,
) -> dict[str, Any]:
    """Read the written release H5's person and household tables (no engine).

    ``calibration_path`` is the release's calibration NPZ. With it, household
    types are also reported at the weights calibration started from. A file that
    can't be read, or doesn't match the release, leaves those out and says why.
    """
    person_columns = [
        "person_household_id",
        "person_marital_unit_id",
        "person_spm_unit_id",
        ASEC_NATIVE_UNIT_COLUMN,
        "worked_last_year",
        "WKSWORK",
        "age",
        "A_AGE",
        "is_female",
        "A_SEX",
        "A_MARITL",
        "is_surviving_spouse",
        "is_separated",
        "is_household_head",
        "is_unmarried_partner_of_household_head",
        "PERRP",
        *SOCIAL_SECURITY_COMPONENTS,
    ]
    household_columns = [
        "household_id",
        "household_weight",
    ]

    def read(store: pd.HDFStore, name: str, columns: list[str]) -> pd.DataFrame:
        storer = store.get_storer(name)
        if not storer.is_table:
            return store[name]
        available = set(storer.non_index_axes[0][1])
        return store.select(name, columns=[c for c in columns if c in available])

    with pd.HDFStore(str(dataset_path), "r") as store:
        person = read(store, "person", person_columns)
        household = read(store, "household", household_columns)
    weight_by_household = pd.Series(
        household["household_weight"].to_numpy(dtype=np.float64),
        index=household["household_id"].to_numpy(),
    )
    weights = person["person_household_id"].map(weight_by_household)
    if weights.isna().any():
        raise ValueError(
            f"{int(weights.isna().sum())} person(s) have no household weight."
        )
    starting_weights = starting_weights_note = None
    if calibration_path is not None:
        try:
            starting = _starting_household_weights(
                calibration_path, weight_by_household.to_numpy()
            )
        except (OSError, KeyError, ValueError) as error:
            starting_weights_note = f"{type(error).__name__}: {error}"
        else:
            starting_weights = (
                person["person_household_id"]
                .map(pd.Series(starting, index=weight_by_household.index))
                .to_numpy(dtype=np.float64)
            )
    age_column = "age" if "age" in person else "A_AGE"
    if "is_female" in person:
        is_female = person["is_female"].to_numpy(dtype=bool)
    else:
        is_female = pd.to_numeric(person["A_SEX"]).to_numpy() == 2

    def optional(column: str) -> np.ndarray | None:
        return person[column].to_numpy() if column in person else None

    return population_structure_holdout_payload(
        age=pd.to_numeric(person[age_column]).to_numpy(dtype=np.float64),
        is_female=is_female,
        household_id=person["person_household_id"].to_numpy(),
        marital_unit_id=person["person_marital_unit_id"].to_numpy(),
        spm_unit_id=optional("person_spm_unit_id"),
        worked_last_year=optional("worked_last_year"),
        wkswork=optional("WKSWORK"),
        spm_id_fallback=_spm_id_fallback(person),
        components={
            name: pd.to_numeric(person[name]).fillna(0.0).to_numpy(dtype=np.float64)
            for name in SOCIAL_SECURITY_COMPONENTS
        },
        weights=weights.to_numpy(dtype=np.float64),
        period=period,
        marital_code=optional("A_MARITL"),
        is_surviving_spouse=optional("is_surviving_spouse"),
        is_separated=optional("is_separated"),
        is_household_head=optional("is_household_head"),
        is_unmarried_partner=optional("is_unmarried_partner_of_household_head"),
        relationship_code=optional("PERRP"),
        starting_weights=starting_weights,
        starting_weights_note=starting_weights_note,
        release_id=release_id,
    )


def population_structure_holdout_unavailable(
    error: Exception, *, period: int, release_id: str | None = None
) -> dict[str, Any]:
    """An observational receipt for when the step cannot read or measure the H5."""
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "unavailable",
        "period": int(period),
        "target_role": "validation",
        "enforced": False,
        "used_for_calibration": False,
        "error": f"{type(error).__name__}: {error}",
    }
    if release_id is not None:
        payload["release_id"] = release_id
    return payload


def write_population_structure_holdout(
    payload: dict[str, Any], path: Path | str
) -> Path:
    path = Path(path)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return path
