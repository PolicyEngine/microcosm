"""The declared target construction of the US ACS local release (microcosm#1728).

``us/local_target_construction.json`` declares how the ACS local release
(``tools/build_us_acs_local_release.py``) builds the targets that the compile
does not give it. A shared, country-free module reads each section:

- ``holdouts``: :mod:`microcosm.build.target_holdouts` (the district and the
  county hold-out passes, and how their held rows are scored).
- ``ladder_population``: :mod:`microcosm.build.ladder_population_targets`
  (the PUMA ladder's state and district population rows and specs).

This module names the US file, its passes and its label lookups.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

from microcosm.build.declared_registers import read_strict_json
from microcosm.build.ladder_population_targets import (
    LabelLookup,
    LadderPopulation,
    load_ladder_population,
)
from microcosm.build.target_holdouts import (
    HoldoutPass,
    HoldoutScoring,
    TargetHoldouts,
    load_target_holdouts,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from microcosm.calibrate.target_sets import TargetSetDeclarations

__all__ = [
    "COUNTY_HOLDOUT",
    "DISTRICT_HOLDOUT",
    "US_DISTRICT_LABEL",
    "US_LOCAL_TARGET_CONSTRUCTION_RESOURCE",
    "US_STATE_LABEL",
    "require_declared_population_levels",
    "us_holdout_pass",
    "us_holdout_scoring",
    "us_ladder_population",
    "us_local_target_construction",
    "us_local_target_construction_path",
    "us_population_labels",
    "us_target_holdouts",
]

US_LOCAL_TARGET_CONSTRUCTION_RESOURCE = "local_target_construction.json"
#: The hold-out pass over district SOI rows (``--soi-mode state_cd``).
DISTRICT_HOLDOUT = "district"
#: The hold-out pass over county rows (``--soi-mode state_county``).
COUNTY_HOLDOUT = "county"
#: The label lookups the ladder levels name: a state's Census name, and a
#: district's Census Bureau name (one label for each geography across target
#: sources, microcosm#1335).
US_STATE_LABEL = "us_state_name"
US_DISTRICT_LABEL = "us_congressional_district_name"

_ENVELOPE_KEYS = frozenset(
    {"version", "country", "description", "holdouts", "ladder_population"}
)


def us_local_target_construction_path() -> Path:
    return Path(
        str(files("microcosm.build.us").joinpath(US_LOCAL_TARGET_CONSTRUCTION_RESOURCE))
    )


@lru_cache(maxsize=1)
def us_local_target_construction() -> dict[str, Any]:
    """The packaged US file, with its envelope checked."""

    # Read strictly: a repeated JSON key (a second pass list, a second field
    # of one name) is refused, not resolved to the last one.
    payload = read_strict_json(
        us_local_target_construction_path().read_text(encoding="utf-8"),
        label=US_LOCAL_TARGET_CONSTRUCTION_RESOURCE,
    )
    if not isinstance(payload, dict) or set(payload) != _ENVELOPE_KEYS:
        raise ValueError(
            f"{US_LOCAL_TARGET_CONSTRUCTION_RESOURCE} must hold exactly the keys "
            f"{sorted(_ENVELOPE_KEYS)}."
        )
    if (
        type(payload["version"]) is not int
        or payload["version"] != 1
        or payload["country"] != "us"
    ):
        raise ValueError(
            f"{US_LOCAL_TARGET_CONSTRUCTION_RESOURCE} must be version 1 for country us."
        )
    return payload


@lru_cache(maxsize=1)
def us_target_holdouts() -> TargetHoldouts:
    """The US hold-out passes, read and checked once."""

    return load_target_holdouts(us_local_target_construction()["holdouts"])


def us_holdout_pass(pass_id: str) -> HoldoutPass:
    return us_target_holdouts().holdout_pass(pass_id)


def us_holdout_scoring(pass_id: str) -> HoldoutScoring:
    """The declared scoring of a US hold-out pass; refuse a pass without one."""

    scoring = us_holdout_pass(pass_id).scoring
    if scoring is None:
        raise ValueError(f"The US hold-out pass {pass_id!r} declares no scoring.")
    return scoring


def require_declared_population_levels(
    ladder: LadderPopulation,
    declarations: TargetSetDeclarations,
    bridge_levels: Mapping[str, str],
) -> None:
    """Refuse a ladder level that the declared target sets or bridges do not hold.

    A ladder level names the geography level of its population rows
    (``geography_level``), which the compile makes from the ladder
    (microcosm#1760, decision 4). This holds each level, when the file loads
    and before any compute, to three declarations:

    - the level rule: with a closed rule, the level is one of its values;
    - the population clauses: each mode with a compiled clause that names
      the ladder's family keeps this level in one of those clauses;
    - the population bridges: ``bridge_levels`` maps each geography whose
      rows the bridges divide to their declared level, and the ladder gives
      each of those geographies that level and has no other geography.

    It reads the packaged declarations only, never a build's rows.

    Raises:
        ValueError: With every disagreement, if there is one or more.
    """

    problems: list[str] = []
    declared = {level.geography: level.level for level in ladder.levels}
    for geography in sorted(set(declared) | set(bridge_levels)):
        if geography not in bridge_levels:
            problems.append(
                f"no population bridge divides the rows of geography {geography!r}"
            )
        elif geography not in declared:
            problems.append(
                f"the population bridges divide the rows of geography "
                f"{geography!r}, which the ladder does not declare"
            )
        elif declared[geography] != bridge_levels[geography]:
            problems.append(
                f"geography {geography!r} names the level "
                f"{declared[geography]!r}, but the population bridges divide "
                f"its rows at the level {bridge_levels[geography]!r}"
            )
    values = declarations.level_rule.values
    for level in ladder.levels:
        if values is not None and level.level not in values:
            problems.append(
                f"geography {level.geography!r} names the level {level.level!r}, "
                f"which the level rule does not declare ({sorted(values)})"
            )
    for product_name, product in declarations.products.items():
        for mode in product.mode_names:
            naming = [
                clause
                for clause in declarations.declaration(product_name, mode).compiled
                if clause.families is not None and ladder.spec_family in clause.families
            ]
            if not naming or any(clause.levels is None for clause in naming):
                continue
            kept = {level for clause in naming for level in clause.levels}
            problems.extend(
                f"{product_name}/{mode} keeps no {ladder.spec_family} row at the "
                f"level {level.level!r} of geography {level.geography!r}"
                for level in ladder.levels
                if level.level not in kept
            )
    if problems:
        raise ValueError(
            f"{US_LOCAL_TARGET_CONSTRUCTION_RESOURCE} ladder_population levels do "
            "not agree with the declared target sets: " + "; ".join(problems) + "."
        )


@lru_cache(maxsize=1)
def us_ladder_population() -> LadderPopulation:
    """The US ladder population levels, read and checked once.

    The levels are held to the declared target sets
    (:func:`require_declared_population_levels`) here, when the file loads.
    """

    # Imported here: the target sets module reaches the country spec, whose
    # own imports reach this package.
    from microcosm.build.us_runtime.cross_grain_declarations import (
        DISTRICT_POPULATION,
        us_pass_grains,
    )
    from microcosm.build.us_runtime.target_sets import us_target_set_declarations

    ladder = load_ladder_population(us_local_target_construction()["ladder_population"])
    # The compile writes the state rows and the district rows of the ladder,
    # which the district population bridge divides.
    state_level, district_level = us_pass_grains(DISTRICT_POPULATION)
    require_declared_population_levels(
        ladder,
        us_target_set_declarations(),
        {"state": state_level, "cd": district_level},
    )
    return ladder


def _state_label(code: str, geography_id: str) -> str | None:
    from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_NAME

    return US_STATE_FIPS_TO_NAME.get(code)


def _district_label(code: str, geography_id: str) -> str | None:
    from microcosm.build.us_runtime.congressional_district_vintage import (
        congressional_district_label,
    )

    return congressional_district_label(geography_id)


def us_population_labels() -> dict[str, LabelLookup]:
    """The label lookup of each label kind the US ladder levels name."""

    return {US_STATE_LABEL: _state_label, US_DISTRICT_LABEL: _district_label}
