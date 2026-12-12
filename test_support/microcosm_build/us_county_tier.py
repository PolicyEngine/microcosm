"""The county tier of the one call, from the inputs of the tool functions it replaced.

microcosm#1760 moved the county SOI rows and the ACS households rows of the
local county mode into the compile's one call
(``target_nesting.nest_soi_levels`` with ``county_facts``). The tool functions
``state_county_soi_surface(parents, facts, populations)`` and
``acs_household_surface(facts, populations)`` went with that move. The tier
reads its counties from the county facts' ACS households table, and it makes
the SOI rows and the households rows together. The county tests hold the
tier to the old code on the old inputs, so these helpers give the tier only
what it reads in addition, and return the part that the old function
returned:

- :func:`soi_surface` adds a households estimate of 1 for each county of
  ``populations`` that the facts give no estimate, so the tier's counties are
  the ones that the old function read from the ladder.
- :func:`households_surface` first refuses a ladder whose counties are not
  those of the households table, with the tool's check, as the old function
  did first. Then it adds the broad state SOI rows of the return count and of
  adjusted gross income in each state, which every state must carry, with a
  county fact of 1 for each county.

A county row of the tier carries no population: the tool adds the ladder
populations to the hold-out records (``attach_county_populations``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from microcosm.build.us_runtime import target_nesting
from microcosm.calibrate import TargetSpec

#: The tax year of the cover's SOI rows: any year, the same on both sides.
_COVER_TAX_YEAR = "2022"


def households_fact(code: int, value: float = 1.0) -> dict[str, Any]:
    """One ACS households estimate of a county."""

    return {
        "geography": {
            "id": f"{target_nesting.COUNTY_PREFIX}{code:05d}",
            "level": "county",
            "vintage": "2024",
        },
        "observed_measure": {
            "source_measure_id": target_nesting.ACS_HOUSEHOLDS_MEASURE,
            "source_name": target_nesting.ACS_SOURCE_NAME,
            "unit": "count",
        },
        "dimensions": {"statistic": "estimate"},
        "period": {"type": "calendar_year", "value": 2024},
        "value": value,
    }


def _unit(measure: str) -> str:
    return "count" if measure == "return_count" else "usd"


def soi_county_fact(code: int, measure: str, value: float = 1.0) -> dict[str, Any]:
    """One all-returns county SOI fact."""

    return {
        "geography": {
            "id": f"{target_nesting.COUNTY_PREFIX}{code:05d}",
            "level": "county",
            "vintage": _COVER_TAX_YEAR,
        },
        "period": {"type": "tax_year", "value": int(_COVER_TAX_YEAR)},
        "observed_measure": {
            "source_measure_id": measure,
            "source_name": "irs_soi",
            "unit": _unit(measure),
        },
        "dimensions": {"filing_status": "all", "income_range": "all"},
        "value": value,
    }


def broad_state_row(state: int, measure: str, value: float) -> TargetSpec:
    """A broad Historic Table 2 state row that county rows can divide."""

    name = f"cover.state.{state:02d}.{measure}"
    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=value,
        period=2024,
        source="cover state SOI",
        family="irs_soi",
        metadata={
            "ledger_geography_level": "state",
            "ledger_layout_record_set_spec_id": (
                "irs_soi.historic_table_2.state_broad_totals.v1"
            ),
            "state_fips": f"{state:02d}",
            "source_measure_id": measure,
            "source_period": _COVER_TAX_YEAR,
            "ledger_measure_unit": _unit(measure),
            "variable": "count" if measure == "return_count" else measure,
            "measure_mode": "sum",
            "agi_lower_bound": "-inf",
            "agi_upper_bound": "inf",
            "filing_status": "All",
        },
    )


def _households(facts: Iterable[Mapping[str, Any]]) -> dict[int, tuple]:
    measure = target_nesting.ACS_HOUSEHOLDS_MEASURE
    return target_nesting.acs_county_values(facts, [measure])[measure]


def tier(
    parents: Iterable[TargetSpec],
    facts: Iterable[Mapping[str, Any]],
    *,
    target_period: int | str = 2024,
    factor_band: float | None = None,
    combined_cells: Mapping[int, int] | None = None,
) -> tuple[target_nesting.NestedSurface, target_nesting.NestedSurface]:
    """The county tier alone: its SOI rows and its households rows.

    The one call with no national leg and no district row, so the county
    rows nest in the state rows as they are given, and the state rows keep
    their values. Each surface's ``operator_receipt`` is the call's.
    """

    levels = target_nesting.nest_soi_levels(
        list(parents),
        crosswalk=None,
        county_facts=list(facts),
        target_period=target_period,
        county_factor_band=factor_band,
        combined_cells=combined_cells,
    )
    family = target_nesting.ACS_HOUSEHOLDS_FAMILY
    return (
        target_nesting.NestedSurface(
            specs=tuple(spec for spec in levels.added if spec.family != family),
            receipt=levels.county,
            operator_receipt=levels.operator,
        ),
        target_nesting.NestedSurface(
            specs=tuple(spec for spec in levels.added if spec.family == family),
            receipt=levels.households,
            operator_receipt=levels.operator,
        ),
    )


def soi_surface(
    parents: Iterable[TargetSpec],
    facts: Iterable[Mapping[str, Any]],
    populations: Mapping[int, float],
    *,
    combined_cells: Mapping[int, int] | None = None,
    factor_band: float | None = None,
    target_period: int | str = 2024,
) -> target_nesting.NestedSurface:
    """The tier's SOI rows on the old function's inputs."""

    facts = list(facts)
    given = _households(facts)
    cover = [
        households_fact(int(code)) for code in populations if int(code) not in given
    ]
    return tier(
        parents,
        [*facts, *cover],
        target_period=target_period,
        factor_band=factor_band,
        combined_cells=combined_cells,
    )[0]


def households_surface(
    facts: Iterable[Mapping[str, Any]],
    populations: Mapping[int, float],
    *,
    require_boundaries: Callable[[Iterable[int], Iterable[int]], None],
    period: int | str = 2024,
) -> target_nesting.NestedSurface:
    """The tier's households rows on the old function's inputs.

    ``require_boundaries`` is the tool's check of the ladder's counties
    (``require_county_boundaries``).
    """

    facts = list(facts)
    given = _households(facts)
    require_boundaries(given, populations)
    by_state: dict[int, list[int]] = {}
    for code in sorted(given):
        by_state.setdefault(code // 1000, []).append(code)
    parents, cover = [], []
    for state, codes in by_state.items():
        for measure in ("return_count", "adjusted_gross_income"):
            parents.append(broad_state_row(state, measure, float(len(codes))))
            cover += [soi_county_fact(code, measure) for code in codes]
    return tier(parents, [*facts, *cover], target_period=period)[1]
