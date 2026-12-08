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
    from microcosm.calibrate.target_sets import TargetSetDeclarations

__all__ = [
    "COUNTY_HOLDOUT",
    "DISTRICT_HOLDOUT",
    "US_DISTRICT_LABEL",
    "US_LOCAL_TARGET_CONSTRUCTION_RESOURCE",
    "US_STATE_LABEL",
    "require_declared_built_levels",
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


def require_declared_built_levels(
    ladder: LadderPopulation, declarations: TargetSetDeclarations
) -> None:
    """Refuse a ladder level that the declared target sets do not hold.

    A ladder level names the geography level that its built rows carry
    (``geography_level``). The level check of the compile reads compiled
    targets only, so nothing held a built row's level (review of
    microcosm#1755). This holds each level, when the file loads and before
    any compute, to two declarations of the target sets:

    - the level rule: with a closed rule, the level is one of its values;
    - the built rows: each mode that declares built rows of the ladder's
      family declares this geography, at this level.

    A mode may declare the family in more than one built entry: the local
    modes also declare the state totals of the feed, which ``--families``
    turns on (``state_population``, microcosm#1528). The entries of a mode
    are read together. One of them declares the geography, and none gives it
    another level. An entry need not name a geography that is not its own.

    It reads the two packaged declarations only, never a build's rows.

    Raises:
        ValueError: With every disagreement, if there is one or more.
    """

    problems: list[str] = []
    values = declarations.level_rule.values
    for level in ladder.levels:
        if values is not None and level.level not in values:
            problems.append(
                f"geography {level.geography!r} names the level {level.level!r}, "
                f"which the level rule does not declare ({sorted(values)})"
            )
    for product_name, product in declarations.products.items():
        for mode in product.mode_names:
            family_rows = [
                built
                for built in declarations.declaration(product_name, mode).built
                if built.family == ladder.spec_family
            ]
            if not family_rows:
                continue
            for level in ladder.levels:
                declared = [
                    built.levels[level.geography]
                    for built in family_rows
                    if level.geography in built.levels
                ]
                if not declared:
                    problems.append(
                        f"{product_name}/{mode} declares no built "
                        f"{ladder.spec_family} row for geography {level.geography!r}"
                    )
                for other in dict.fromkeys(declared):
                    if other != level.level:
                        problems.append(
                            f"{product_name}/{mode} declares the level {other!r} "
                            f"for geography {level.geography!r}, not {level.level!r}"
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
    (:func:`require_declared_built_levels`) here, when the file loads.
    """

    # Imported here: the target sets module reaches the country spec, whose
    # own imports reach this package.
    from microcosm.build.us_runtime.target_sets import us_target_set_declarations

    ladder = load_ladder_population(us_local_target_construction()["ladder_population"])
    require_declared_built_levels(ladder, us_target_set_declarations())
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
