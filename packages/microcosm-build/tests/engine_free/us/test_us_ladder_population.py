"""The US ladder population rows on the shared code give what the tool code gave.

microcosm#1728 moved the state and district population rows and specs of the
ACS local release to the shared ``microcosm.build.ladder_population_targets``,
with the US levels in ``us/local_target_construction.json``. These tests hold
the tool functions, which now call the shared code, to verbatim copies of the
code they replace (``test_support/microcosm_build/us_ladder_population_reference.py``)
on random households and ladders: the same records, matrix rows, dropped
cells and target specs. ``test_us_acs_local_surface_bytes.py`` checks the same
on the pinned feed and ladder.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.congressional_district_vintage import (
    CURRENT_CONGRESSIONAL_DISTRICT_PREFIX,
)
from microcosm.build.us_runtime.local_target_construction import (
    require_declared_built_levels,
    us_ladder_population,
)
from microcosm.build.us_runtime.target_sets import us_target_set_declarations
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_NAME
from test_support.microcosm_build import us_ladder_population_reference as reference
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


@pytest.mark.parametrize("seed", SEEDS)
def test_population_specs_match(tool, seed: int) -> None:
    _households, _sizes, populations = _ladder(seed)
    for geographies in GEOGRAPHY_LISTS:
        old = reference.ladder_population_target_specs(populations, geographies)
        new = tool.ladder_population_target_specs(populations, geographies)
        assert new == old
        assert json.dumps([spec.to_dict() for spec in new]) == json.dumps(
            [spec.to_dict() for spec in old]
        )


def test_county_specs_keep_their_place(tool) -> None:
    names = ["pop_state_06", "pop_county_06037", "pop_cd_0601", "pop_county_36061"]
    values = [3.9e7, 9.7e6, 7.6e5, 1.6e6]
    specs = tool.population_target_specs(names, values)
    assert [spec.name for spec in specs] == names
    assert specs[0] == reference.population_target_specs(names[:1], values[:1])[0]
    assert specs[2] == reference.population_target_specs(names[2:3], values[2:3])[0]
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


def test_the_ladder_levels_agree_with_the_declared_target_sets() -> None:
    """The packaged construction file agrees with the declared target sets:
    each ladder level is a value of the level rule, at the level that the
    local modes declare for their built population rows."""

    declarations = us_target_set_declarations()
    ladder = us_ladder_population()
    require_declared_built_levels(ladder, declarations)
    built = declarations.declaration("local", "state").built
    # The ladder's rows are the entry that --geographies picks. The mode also
    # declares the family's state totals from the feed (state_population,
    # microcosm#1528), which names no ladder geography.
    population, state_population = [
        rows for rows in built if rows.family == ladder.spec_family
    ]
    assert (population.built_id, population.option) == ("population", "--geographies")
    assert state_population.built_id == "state_population"
    assert not {level.geography for level in ladder.levels} & set(
        state_population.levels
    )
    for level in ladder.levels:
        assert population.levels[level.geography] == level.level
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
        # A declared level that is not the one the modes declare for the
        # geography.
        (
            "state",
            {"level": "county"},
            "local/state declares the level 'state' for geography 'state', "
            "not 'county'",
        ),
        (
            "cd",
            {"level": "state"},
            "local/state_cd declares the level 'congressional_district' for "
            "geography 'cd', not 'state'",
        ),
        # A geography for which no mode declares built rows.
        (
            "cd",
            {"geography": "tract"},
            "local/full declares no built census_population row for geography 'tract'",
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
        require_declared_built_levels(
            _ladder_with(geography, **changes), us_target_set_declarations()
        )


def _with_built_rows(declarations, mode: str, change):
    """The declarations with the built entries of one local mode changed."""

    product = declarations.product("local")
    declaration = product.mode(mode)
    changed = replace(declaration, built=tuple(change(declaration.built)))
    return replace(
        declarations,
        products={
            **declarations.products,
            "local": replace(product, modes={**product.modes, mode: changed}),
        },
    )


def test_the_built_entries_of_a_mode_are_read_together() -> None:
    """A mode may declare the ladder's family in two built entries
    (microcosm#1528). The ladder's geographies are held to the entries read
    together: one declares each geography, and none gives it another level."""

    declarations = us_target_set_declarations()
    ladder = us_ladder_population()
    family = ladder.spec_family

    # With the ladder's own entry gone, the feed's entry does not stand in for
    # it: it names no ladder geography.
    without_population = _with_built_rows(
        declarations,
        "state",
        lambda built: [rows for rows in built if rows.built_id != "population"],
    )
    with pytest.raises(ValueError) as refused:
        require_declared_built_levels(ladder, without_population)
    for level in ladder.levels:
        assert (
            f"local/state declares no built {family} row for geography "
            f"{level.geography!r}"
        ) in str(refused.value)
    assert "local/totals" not in str(refused.value)

    # A second entry that gives a ladder geography another level is refused,
    # although the first entry declares the right one.
    def second_entry_at_another_level(built):
        return [
            replace(rows, levels={**rows.levels, "cd": "state"})
            if rows.built_id == "state_population"
            else rows
            for rows in built
        ]

    with pytest.raises(
        ValueError,
        match="local/full declares the level 'state' for geography 'cd', not "
        "'congressional_district'",
    ) as refused:
        require_declared_built_levels(
            ladder,
            _with_built_rows(declarations, "full", second_entry_at_another_level),
        )
    assert "declares no built" not in str(refused.value)

    # A mode with no built entry of the family is not held.
    no_family = _with_built_rows(
        declarations,
        "state",
        lambda built: [rows for rows in built if rows.family != family],
    )
    require_declared_built_levels(ladder, no_family)


def test_an_open_level_rule_still_holds_the_levels_to_the_built_rows() -> None:
    declarations = us_target_set_declarations()
    open_rule = replace(
        declarations, level_rule=replace(declarations.level_rule, values=None)
    )
    require_declared_built_levels(us_ladder_population(), open_rule)
    with pytest.raises(ValueError, match="not 'district'") as refused:
        require_declared_built_levels(_ladder_with("cd", level="district"), open_rule)
    assert "which the level rule does not declare" not in str(refused.value)
