"""The names US release files store the four Social Security amounts under.

Microcosm's build code names the amounts ``social_security_retirement``,
``social_security_disability``, ``social_security_survivors`` and
``social_security_dependents``. Every US release file and every table handed
to policyengine-us names them ``<name>_reported``. :mod:`microcosm.data.us_stored_names`
renames between the two, and lists a stored old name as a release check
failure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.data.us_stored_names import (
    BUILD_SOCIAL_SECURITY_NAMES,
    REPORTED_SOCIAL_SECURITY_NAMES,
    build_columns,
    build_tables,
    old_name_failures,
    stored_columns,
    stored_layout,
    stored_tables,
)

_BUILD_NAMES = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
)


def _person_with_build_names() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "person_id": np.array([1, 2, 3], dtype=np.int64),
            "social_security_retirement": np.array([18_000.0, 0.0, 9_500.5]),
            "age": np.array([67, 40, 71], dtype=np.int32),
            "social_security_disability": np.array([0.0, 14_400.0, 0.0]),
            "social_security_survivors": np.array([0.0, 0.0, 3_000.0], np.float32),
            "social_security_dependents": np.array([250.0, 0.0, 0.0]),
        }
    )


def _tables(person: pd.DataFrame) -> dict[str, object]:
    return {
        "person": person,
        "household": pd.DataFrame(
            {"household_id": [1, 2], "social_security_retirement": [1.0, 2.0]}
        ),
        "time_period": 2024,
    }


def test_the_mapping_holds_the_four_pairs():
    assert dict(REPORTED_SOCIAL_SECURITY_NAMES) == {
        name: f"{name}_reported" for name in _BUILD_NAMES
    }
    assert dict(BUILD_SOCIAL_SECURITY_NAMES) == {
        f"{name}_reported": name for name in _BUILD_NAMES
    }
    with pytest.raises(TypeError):
        REPORTED_SOCIAL_SECURITY_NAMES["social_security"] = "social_security_reported"


def test_stored_tables_renames_the_four_person_columns_in_place():
    person = _person_with_build_names()

    stored = stored_tables(_tables(person))["person"]

    assert list(stored.columns) == [
        "person_id",
        "social_security_retirement_reported",
        "age",
        "social_security_disability_reported",
        "social_security_survivors_reported",
        "social_security_dependents_reported",
    ]
    for build_name, stored_name in REPORTED_SOCIAL_SECURITY_NAMES.items():
        assert stored[stored_name].dtype == person[build_name].dtype
        np.testing.assert_array_equal(
            stored[stored_name].to_numpy(), person[build_name].to_numpy()
        )
    pd.testing.assert_index_equal(stored.index, person.index)
    # The caller's table keeps its names.
    assert "social_security_retirement" in person.columns


def test_only_the_person_table_is_renamed():
    tables = _tables(_person_with_build_names())

    stored = stored_tables(tables)

    assert stored["household"] is tables["household"]
    assert stored["time_period"] == 2024
    assert set(stored) == set(tables)


def test_a_table_that_already_has_the_reported_names_is_left_as_it_is():
    person = stored_tables(_tables(_person_with_build_names()))["person"]

    assert stored_tables({"person": person})["person"] is person
    unrelated = pd.DataFrame({"person_id": [1], "age": [30]})
    assert stored_tables({"person": unrelated})["person"] is unrelated
    assert build_tables({"person": unrelated})["person"] is unrelated


@pytest.mark.parametrize("rename", [stored_tables, build_tables])
def test_a_table_holding_both_names_is_refused(rename):
    person = _person_with_build_names().assign(
        social_security_survivors_reported=[0.0, 0.0, 3_000.0]
    )

    with pytest.raises(ValueError, match="social_security_survivors"):
        rename({"person": person})


def test_build_tables_reverses_stored_tables():
    person = _person_with_build_names()

    restored = build_tables(stored_tables({"person": person}))["person"]

    pd.testing.assert_frame_equal(restored, person)


def test_the_column_lists_are_renamed_in_order():
    columns = ["person_id", "social_security_dependents", "age"]

    assert stored_columns(columns) == [
        "person_id",
        "social_security_dependents_reported",
        "age",
    ]
    assert build_columns(stored_columns(columns)) == columns
    with pytest.raises(ValueError, match="social_security_dependents"):
        stored_columns([*columns, "social_security_dependents_reported"])


def test_a_columns_record_is_renamed_on_the_person_table_only():
    columns = {
        "person": ["person_id", "social_security_retirement", "age"],
        "household": ("household_id", "social_security_retirement"),
    }

    layout = stored_layout(columns)

    assert layout == {
        "person": ["person_id", "social_security_retirement_reported", "age"],
        "household": ["household_id", "social_security_retirement"],
    }
    assert columns["person"][1] == "social_security_retirement"
    assert stored_layout(layout) == layout
    with pytest.raises(ValueError, match="both 'social_security_retirement'"):
        stored_layout(
            {
                "person": [
                    "social_security_retirement",
                    "social_security_retirement_reported",
                ]
            }
        )


def test_each_stored_old_name_is_a_failure_naming_its_reported_column():
    failures = old_name_failures(
        {
            "person": (
                "person_id",
                "social_security_retirement",
                "social_security_disability_reported",
                "social_security_dependents",
            ),
            "household": ("household_id",),
        }
    )

    assert len(failures) == 2
    retirement = next(line for line in failures if "retirement'" in line)
    dependents = next(line for line in failures if "dependents'" in line)
    assert "'social_security_retirement' (person table)" in retirement
    assert "'social_security_retirement_reported'" in retirement
    assert "'social_security_dependents' (person table)" in dependents
    assert "'social_security_dependents_reported'" in dependents
    assert old_name_failures({"person": ("person_id", "age")}) == []
