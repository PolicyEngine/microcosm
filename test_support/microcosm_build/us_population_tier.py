"""The population tier of the one call, on small inputs (microcosm#1760, decision 4).

The compile makes the population rows when a run passes the PUMA ladder: each
state's total is the sum of its Census PEP age rows, each district's row is
the sum of its ACS age bands as they nest in the state's age rows
(microcosm#2036), and the ladder's county populations are the total's shares
(``target_nesting.nest_soi_levels`` with ``population_ladder``). These
helpers give the call what it reads: the age rows of each state, the nested
age bands of each district, a congressional-district crosswalk whose current
plan is the ladder's districts, and the ladder's populations.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

from microcosm.build.us_runtime import target_nesting
from microcosm.calibrate import TargetSpec

#: The year of the Census PEP rows and of the ladder's counts, as the county
#: population bridge declares them (``year_relation``). The ACS district age
#: bands are of the PEP rows' year.
PEP_PERIOD = "2024"
LADDER_PERIOD = "2020"
BAND_PERIOD = PEP_PERIOD


def pep_age_rows(
    state: int,
    values: Sequence[float],
    *,
    ages: Sequence[float] | None = None,
    period: str = PEP_PERIOD,
    record_set_spec_id: str = target_nesting.PEP_STATE_AGE_ESTIMATES[0][0],
) -> list[TargetSpec]:
    """The Census PEP age rows of a state, whose sum is its population total.

    ``ages`` are the band edges, from zero with no upper bound: one band for
    each value. By default the values divide the ages evenly up to 85.
    ``record_set_spec_id`` names the estimate of the rows; by default the
    newest that the compile declares.
    """

    if ages is None:
        step = 85.0 / max(len(values) - 1, 1)
        ages = [*(step * index for index in range(len(values))), math.inf]
    if len(ages) != len(values) + 1:
        raise ValueError("One age band for each value.")
    rows = []
    for lower, upper, value in zip(ages[:-1], ages[1:], values, strict=True):
        name = f"pep_{state:02d}_{lower:g}"
        rows.append(
            TargetSpec(
                name=name,
                entity="person",
                value=float(value),
                measure=name,
                period=2024,
                source="fixture",
                family=target_nesting.POPULATION_FAMILY,
                metadata={
                    "ledger_geography_level": "state",
                    "ledger_measure_concept": target_nesting.PEP_POPULATION_CONCEPT,
                    target_nesting.RECORD_SET_SPEC_KEY: record_set_spec_id,
                    "target_role": target_nesting.POPULATION_AGE_ROLE,
                    "state_fips": f"{state:02d}",
                    "age_lower_bound": str(lower),
                    "age_upper_bound": str(upper),
                    "source_period": period,
                },
            )
        )
    return rows


def district_age_bands(
    district: int,
    values: Sequence[float],
    *,
    ages: Sequence[float] | None = None,
    period: str = BAND_PERIOD,
) -> list[TargetSpec]:
    """The ACS age bands of a district, whose nested sum is its population row.

    ``district`` is the state FIPS times 100 plus the district number, and
    ``ages`` the band edges as for :func:`pep_age_rows`.
    """

    if ages is None:
        step = 85.0 / max(len(values) - 1, 1)
        ages = [*(step * index for index in range(len(values))), math.inf]
    if len(ages) != len(values) + 1:
        raise ValueError("One age band for each value.")
    record_set, _name = target_nesting.ACS_DISTRICT_AGE_BANDS_RECORD_SET
    rows = []
    for lower, upper, value in zip(ages[:-1], ages[1:], values, strict=True):
        name = f"acs_cd_{district:04d}_{lower:g}"
        rows.append(
            TargetSpec(
                name=name,
                entity="person",
                value=float(value),
                measure=name,
                period=2024,
                source="fixture",
                family=target_nesting.POPULATION_FAMILY,
                metadata={
                    "ledger_geography_level": "congressional_district",
                    target_nesting.RECORD_SET_SPEC_KEY: record_set,
                    "target_role": target_nesting.POPULATION_AGE_ROLE,
                    "state_fips": f"{district // 100:02d}",
                    "congressional_district_geoid": f"{district:04d}",
                    "age_lower_bound": str(lower),
                    "age_upper_bound": str(upper),
                    "source_period": period,
                },
            )
        )
    return rows


def with_nested_district_bands(
    specs: Sequence[TargetSpec],
    districts: Mapping[int, float],
    *,
    state_record_set_spec_id: str = target_nesting.PEP_STATE_AGE_ESTIMATES[0][0],
) -> list[TargetSpec]:
    """``specs`` and one ACS age band per district, nested as the compile nests them.

    Each district of ``districts`` has one band, from age 0 with no upper
    bound, of its value; the district age tier makes the bands of a state
    shares of the state's age rows of ``state_record_set_spec_id`` among
    ``specs`` (``target_nesting.nest_district_age_bands``). The compile nests
    them in the newest estimate's rows, the Vintage 2025 age groups.
    """

    bands = [
        row
        for code, value in sorted(districts.items())
        for row in district_age_bands(int(code), [value])
    ]
    nested, _receipt = target_nesting.nest_district_age_bands(
        [*specs, *bands],
        crosswalk=crosswalk(districts),
        state_record_set_spec_id=state_record_set_spec_id,
        district_record_set_spec_id=target_nesting.ACS_DISTRICT_AGE_BANDS_RECORD_SET[0],
    )
    return nested


def crosswalk(districts: Iterable[int]) -> pd.DataFrame:
    """A crosswalk whose current plan is ``districts``, each its own source seat."""

    codes = [f"{int(code):04d}" for code in sorted(districts)]
    return pd.DataFrame(
        {
            "source_geography_id": [f"5001700US{code}" for code in codes],
            "target_geography_id": [f"5001900US{code}" for code in codes],
        }
    )


def population_tier(
    states: Mapping[int, float],
    *,
    districts: Mapping[int, float] | None = None,
    counties: Mapping[int, float] | None = None,
    specs: Sequence[TargetSpec] = (),
    ladder_period: str = LADDER_PERIOD,
) -> target_nesting.SoiLevels:
    """The one call with each state's total and the ladder's populations.

    Each state of ``states`` has one age row with its total. ``districts``
    are the districts (the state FIPS times 100 plus the district number),
    each with its ACS total, one nested age band
    (:func:`with_nested_district_bands`); the ladder has the same districts.
    By default each state has one district that holds its total.
    ``counties`` are the ladder's counties, or ``None`` for a run with no
    county geography. ``specs`` are other compiled targets.
    """

    if districts is None:
        districts = {state * 100 + 1: total for state, total in states.items()}
    ages = [
        row for state, total in states.items() for row in pep_age_rows(state, [total])
    ]
    return target_nesting.nest_soi_levels(
        with_nested_district_bands([*specs, *ages], districts),
        crosswalk=crosswalk(districts),
        population_ladder=target_nesting.LadderPopulations(
            districts=dict(districts),
            counties=None if counties is None else dict(counties),
            period=ladder_period,
        ),
    )


def population_rows(
    states: Mapping[int, float],
    **ladder,
) -> dict[tuple[str, int], TargetSpec]:
    """The population rows of :func:`population_tier`, by level and code."""

    keys = {
        "state": "state_fips",
        "congressional_district": "congressional_district_geoid",
        "county": "county_fips",
    }
    rows = {}
    for spec in population_tier(states, **ladder).added:
        if spec.metadata.get("target_role") != target_nesting.POPULATION_TOTAL_ROLE:
            continue
        level = spec.metadata["geography_level"]
        rows[(level, int(spec.metadata[keys[level]]))] = spec
    return rows
