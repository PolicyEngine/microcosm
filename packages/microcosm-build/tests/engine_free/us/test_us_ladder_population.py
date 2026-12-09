"""The US ladder population rows on the shared code give what the tool code gave.

microcosm#1728 moved the state and district population rows and specs of the
ACS local release to the shared ``microcosm.build.ladder_population_targets``,
with the US levels in ``us/local_target_construction.json``. These tests hold
the tool functions, which now call the shared code, to verbatim copies of the
code they replace (``test_support/microcosm_build/us_ladder_population_reference.py``)
on random households and ladders: the same records, matrix rows, dropped
cells and target specs. ``test_us_acs_local_surface_bytes.py`` checks the same
on the pinned feed and ladder.

Since decision 4 of microcosm#1760 the compile makes the state and district
population rows from the ladder: each state's total is the sum of its Census
PEP age rows, and each district row the ladder's share of it. The compile
makes them with the same shared specs, so on the compiled values each row is
the old row with the compile's source and keys.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import target_nesting
from microcosm.build.us_runtime.congressional_district_vintage import (
    CURRENT_CONGRESSIONAL_DISTRICT_PREFIX,
)
from microcosm.build.us_runtime.cross_grain_declarations import (
    DISTRICT_POPULATION,
    us_pass_grains,
)
from microcosm.build.us_runtime.local_target_construction import (
    require_declared_population_levels,
    us_ladder_population,
)
from microcosm.build.us_runtime.target_sets import us_target_set_declarations
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_NAME
from test_support.microcosm_build import us_ladder_population_reference as reference
from test_support.microcosm_build import us_population_tier
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
SEEDS = range(10)
GEOGRAPHY_LISTS = (["state"], ["cd"], ["state", "cd"], ["cd", "state"])


@pytest.fixture(scope="module")
def tool():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location("build_us_acs_local_release", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _ladder(seed: int):
    """Households, sizes and ladder populations, with some cells unsupported."""

    rng = np.random.default_rng(seed)
    states = sorted(int(code) for code in US_STATE_FIPS_TO_NAME)
    chosen = sorted(rng.choice(states, size=6, replace=False).tolist())
    districts = sorted(
        {state * 100 + int(rng.integers(0, 8)) for state in chosen for _ in range(3)}
    )
    populations = {
        "state": {state: float(rng.uniform(1e5, 4e7)) for state in chosen},
        "cd": {district: float(rng.uniform(5e5, 9e5)) for district in districts},
    }
    supported = [code for code in districts if rng.uniform() < 0.8]
    rows = []
    for _ in range(int(rng.integers(20, 80))):
        district = supported[int(rng.integers(len(supported)))]
        rows.append(
            {"state_fips": district // 100, "congressional_district_geoid": district}
        )
    households = pd.DataFrame(rows)
    sizes = rng.integers(0, 6, size=len(households)).astype(np.float32)
    return households, sizes, populations


def _matrix_bytes(matrix) -> tuple:
    return (
        matrix.shape,
        matrix.indptr.tolist(),
        matrix.indices.tolist(),
        matrix.data.astype(np.float32).tolist(),
    )


def test_the_declaration_holds_the_tool_values(tool) -> None:
    declaration = us_ladder_population()
    district = declaration.level("cd")
    assert district.geography_id_prefix == CURRENT_CONGRESSIONAL_DISTRICT_PREFIX
    assert {level.geography: level.code_digits for level in declaration.levels} == {
        geography: digits
        for geography, digits in reference.POPULATION_TARGET_CODE_DIGITS.items()
        if geography != "county"
    }
    assert tool.cd_surface.POPULATION_TARGET_CODE_DIGITS == (
        reference.POPULATION_TARGET_CODE_DIGITS
    )
    for geography, code in (("state", 6), ("cd", 601), ("county", 6037)):
        assert tool.cd_surface.population_target_name(geography, code) == (
            reference.population_target_name(geography, code)
        )


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("geographies", GEOGRAPHY_LISTS)
def test_population_rows_match(tool, seed: int, geographies: list[str]) -> None:
    households, sizes, populations = _ladder(seed)
    old_records, old_matrix, old_dropped = reference.population_rows(
        households, sizes, populations, geographies
    )
    new_records, new_matrix, new_dropped = tool.cd_surface.population_rows(
        households, sizes, populations, geographies
    )
    assert json.dumps(new_records) == json.dumps(old_records)
    assert _matrix_bytes(new_matrix) == _matrix_bytes(old_matrix)
    assert new_dropped == old_dropped


#: The keys that the compile adds to the shared specs of the population rows
#: (decision 4 of microcosm#1760), by level. It adds no other key and changes
#: no key of the shared specs.
_COMPILE_KEYS = {
    "state": {
        "state_fips",
        "target_role",
        "source_period",
        "pep_age_rows",
        "new_state_target",
    },
    "cd": {
        "state_fips",
        "congressional_district_geoid",
        "target_role",
        "source_period",
        "share_source_period",
        "cross_grain_value_before",
        "cross_grain_factor",
        "cross_grain_control",
        "cross_grain_parent",
    },
}


@pytest.mark.parametrize("seed", SEEDS)
def test_the_compiled_population_rows_are_the_old_specs(seed: int) -> None:
    """On the compiled values, each compiled state and district row is the
    old tool's spec but for its source and the keys of ``_COMPILE_KEYS``.
    Each state's Census total is the sum of its ladder districts times a
    factor inside the declared band of the population bridge."""

    _households, _sizes, populations = _ladder(seed)
    rng = np.random.default_rng(seed)
    totals = {
        state: math.fsum(
            value for code, value in populations["cd"].items() if code // 100 == state
        )
        * float(rng.uniform(0.85, 1.15))
        for state in populations["state"]
    }
    rows = us_population_tier.population_rows(totals, districts=populations["cd"])
    geographies = {"state": "state", "congressional_district": "cd"}
    values = {"state": {}, "cd": {}}
    for (level, code), spec in rows.items():
        values[geographies[level]][code] = spec.value
    assert values["state"] == totals
    old = {
        spec.name: spec
        for spec in reference.ladder_population_target_specs(values, ["state", "cd"])
    }
    assert {spec.name for spec in rows.values()} == set(old)
    for (level, _code), new in rows.items():
        spec = old[new.name]
        added = _COMPILE_KEYS[geographies[level]]
        assert set(new.metadata) == set(spec.metadata) | added, new.name
        assert not added & set(spec.metadata), new.name
        assert dataclasses.replace(
            new,
            source=spec.source,
            metadata={
                key: value for key, value in new.metadata.items() if key not in added
            },
        ) == (spec), new.name


def test_county_specs_keep_their_place(tool) -> None:
    names = ["pop_state_06", "pop_county_06037", "pop_cd_0601", "pop_county_36061"]
    values = [3.9e7, 9.7e6, 7.6e5, 1.6e6]
    specs = tool.population_target_specs(names, values)
    assert [spec.name for spec in specs] == names
    # The declared source names the Census state estimates since decision 4
    # of microcosm#1760; nothing else of the specs moved.
    source = us_ladder_population().spec_source
    for position in (0, 2):
        (old,) = reference.population_target_specs(
            names[position : position + 1], values[position : position + 1]
        )
        assert specs[position].source == source
        assert replace(specs[position], source=old.source) == old
    assert specs[1] == tool.county_surface.population_spec(
        names[1], values[1], period=tool.PERIOD
    )
    with pytest.raises(ValueError):
        tool.population_target_specs(names, values[:-1])


def test_a_state_code_with_no_name_refuses(tool) -> None:
    with pytest.raises(ValueError) as old:
        reference.population_target_specs(["pop_state_99"], [1.0])
    with pytest.raises(ValueError) as new:
        tool.population_target_specs(["pop_state_99"], [1.0])
    assert str(new.value) == str(old.value)


class _Frame:
    def __init__(self, households: pd.DataFrame, persons: pd.DataFrame) -> None:
        self._tables = {"household": households, "person": persons}

    def table(self, name: str) -> pd.DataFrame:
        return self._tables[name]


def test_the_tool_picks_the_county_rows_only_for_a_county_run(tool) -> None:
    households, _sizes, populations = _ladder(4)
    households = households.assign(household_id=np.arange(len(households)))
    persons = pd.DataFrame(
        {"person_household_id": np.repeat(households["household_id"], 2)}
    )
    frame = _Frame(households, persons)
    sizes = tool.household_sizes(frame)

    records, matrix, dropped = tool.population_targets(
        frame, populations, ["state", "cd"]
    )
    old_records, old_matrix, old_dropped = reference.population_rows(
        households, sizes, populations, ["state", "cd"]
    )
    assert json.dumps(records) == json.dumps(old_records)
    assert _matrix_bytes(matrix) == _matrix_bytes(old_matrix)
    assert dropped == old_dropped

    with pytest.raises(ValueError, match="county rung"):
        tool.cd_surface.population_rows(
            households, sizes, populations, ["state", "county"]
        )


def _ladder_with(geography: str, /, **changes):
    """The packaged ladder declaration with one level changed."""

    ladder = us_ladder_population()
    return replace(
        ladder,
        levels=tuple(
            replace(level, **changes) if level.geography == geography else level
            for level in ladder.levels
        ),
    )


def _bridge_levels() -> dict[str, str]:
    state_level, district_level = us_pass_grains(DISTRICT_POPULATION)
    return {"state": state_level, "cd": district_level}


def test_the_ladder_levels_agree_with_the_declared_target_sets() -> None:
    """The packaged construction file agrees with the declared target sets
    and bridges: each ladder level is a value of the level rule, each local
    mode keeps it in a population clause, and it is the level at which the
    population bridges divide the geography's rows."""

    declarations = us_target_set_declarations()
    ladder = us_ladder_population()
    require_declared_population_levels(ladder, declarations, _bridge_levels())
    assert {level.geography: level.level for level in ladder.levels} == (
        _bridge_levels()
    )
    for mode in declarations.products["local"].mode_names:
        kept = {
            level
            for clause in declarations.declaration("local", mode).compiled
            if clause.families is not None
            and target_nesting.POPULATION_FAMILY in clause.families
            for level in clause.levels
        }
        for level in ladder.levels:
            assert level.level in kept, mode
            assert level.level in declarations.level_rule.values


@pytest.mark.parametrize(
    ("geography", "changes", "refusal"),
    [
        # A level name outside the level rule, for each ladder level: the
        # compile's level check never reads a built row.
        (
            "state",
            {"level": "states"},
            "geography 'state' names the level 'states', which the level rule "
            "does not declare",
        ),
        (
            "cd",
            {"level": "district"},
            "geography 'cd' names the level 'district', which the level rule "
            "does not declare",
        ),
        # A declared level that is not the one at which the population
        # bridges divide the geography's rows.
        (
            "state",
            {"level": "county"},
            "geography 'state' names the level 'county', but the population "
            "bridges divide its rows at the level 'state'",
        ),
        (
            "cd",
            {"level": "state"},
            "geography 'cd' names the level 'state', but the population bridges "
            "divide its rows at the level 'congressional_district'",
        ),
        # A geography that no population bridge divides.
        (
            "cd",
            {"geography": "tract"},
            "the population bridges divide the rows of geography 'cd', which "
            "the ladder does not declare; no population bridge divides the "
            "rows of geography 'tract'",
        ),
    ],
    ids=[
        "state-level-outside-the-rule",
        "district-level-outside-the-rule",
        "state-at-another-level",
        "district-at-another-level",
        "undeclared-geography",
    ],
)
def test_a_ladder_level_the_target_sets_do_not_hold_is_refused(
    geography, changes, refusal
) -> None:
    with pytest.raises(ValueError, match=refusal):
        require_declared_population_levels(
            _ladder_with(geography, **changes),
            us_target_set_declarations(),
            _bridge_levels(),
        )


def test_an_open_level_rule_still_holds_the_levels_to_the_clauses() -> None:
    declarations = us_target_set_declarations()
    open_rule = replace(
        declarations, level_rule=replace(declarations.level_rule, values=None)
    )
    require_declared_population_levels(
        us_ladder_population(), open_rule, _bridge_levels()
    )
    with pytest.raises(
        ValueError, match="local/state keeps no census_population row at the level "
    ) as refused:
        require_declared_population_levels(
            _ladder_with("cd", level="district"),
            open_rule,
            {"state": "state", "cd": "district"},
        )
    assert "which the level rule does not declare" not in str(refused.value)
