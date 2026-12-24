"""Invented engine index levels and plans for the UK's declared donor aging.

Engine-free tests cannot read the installed policyengine-uk, which the UK
resolver reads its index levels from. These stand invented levels in for the
engine's, and build kernel plans of invented factors for a stage's cleaning.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from microcosm.build.donor_aging import AgingGroup, DonorAgingPlan, IndexLeg
from microcosm.build.uk_runtime import donor_aging as uk_donor_aging

#: The invented index every engine variable is uprated by, unless a test maps
#: its variables elsewhere.
INVENTED_INDEX = "gov.invented.indices.level"


def invented_engine_indices(
    growth: float = 0.02,
    *,
    first_year: int = 2015,
    level: Callable[[int], float] | None = None,
    variable_index: Callable[[str], str | None] | None = None,
) -> uk_donor_aging.EngineIndices:
    """Invented index levels: growing by ``growth`` a year from 1.0 in
    ``first_year``, or ``level(year)`` where a test sets them.

    Every ``.indices.`` path reads the level and every ``.yoy_growth.`` path
    the growth into that year, so each level is one the resolver's growth
    check confirms. Every variable is uprated by :data:`INVENTED_INDEX`
    unless ``variable_index`` says otherwise.
    """

    def level_of(year: int) -> float:
        if level is not None:
            return float(level(int(year)))
        return (1.0 + float(growth)) ** (int(year) - first_year)

    def read(path: str, year: int) -> float:
        if ".yoy_growth." in path:
            return level_of(year) / level_of(int(year) - 1) - 1.0
        return level_of(year)

    return uk_donor_aging.EngineIndices(
        read=read,
        variable_index=variable_index or (lambda _name: INVENTED_INDEX),
    )


def step_engine_indices(factor: float) -> uk_donor_aging.EngineIndices:
    """Index levels of 1.0 to 2022 and ``factor`` from 2023: a donor placed in
    the years to 2022 (WAS round 8 at its centre, a 2021 calendar year) ages
    to 2024 by exactly ``factor``."""

    return invented_engine_indices(level=lambda year: 1.0 if year <= 2022 else factor)


def install_invented_engine_indices(
    monkeypatch, growth: float = 0.02
) -> uk_donor_aging.EngineIndices:
    """Make the resolver read :func:`invented_engine_indices` for the engine's."""

    indices = invented_engine_indices(growth)
    monkeypatch.setattr(uk_donor_aging, "engine_indices", lambda: indices)
    return indices


def column_factor_plan(
    columns: Sequence[str],
    factors: Mapping[str, float] | None = None,
    *,
    plan_id: str = "test:invented",
    to_period: int = 2024,
) -> DonorAgingPlan:
    """A kernel plan that ages each column by its own invented factor (1.0 by
    default), one group per column."""

    factors = dict(factors or {})
    unknown = sorted(set(factors) - set(columns))
    if unknown:
        raise ValueError(f"Factors for undeclared column(s) {unknown}.")
    return DonorAgingPlan(
        plan_id=plan_id,
        to_period=to_period,
        groups=tuple(
            AgingGroup(
                name=column,
                members=(column,),
                legs=(IndexLeg("signed", float(factors.get(column, 1.0))),),
            )
            for column in columns
        ),
    )


__all__ = [
    "INVENTED_INDEX",
    "column_factor_plan",
    "install_invented_engine_indices",
    "invented_engine_indices",
    "step_engine_indices",
]
