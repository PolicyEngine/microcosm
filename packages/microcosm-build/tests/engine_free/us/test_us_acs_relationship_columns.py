"""The ACS loader's relationship columns, computed by row position.

``acs_pums._with_structural_columns`` maps ACS person records to the CPS
columns the household build reads: ``A_SPOUSE`` (the spouse's line number),
``PEPAR1`` and ``PEPAR2`` (the reference person's and the spouse's line numbers
for a child), ``A_EXPRRP`` (relationship to the reference person) and
``A_MARITL``. It refuses a housing unit without exactly one ``RELSHIPP`` 20
reference person, one with more than one spouse, and a spouse pair whose
``MAR`` is not 1 for both people.

Until microcosm#2428 it filled those columns in a loop over households, kept
below as ``_household_loop_columns``. These tests check that the function reads
and writes rows by position whatever the table's index, and that on tables
indexed 0 to n - 1 in row order, as the loader's are, it returns the loop's
table and refuses with the loop's error class and message.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import acs_inputs, acs_pums

_RELATIONSHIP_COLUMNS = ("A_MARITL", "A_SPOUSE", "PEPAR1", "PEPAR2", "A_EXPRRP")

#: Every ``RELSHIPP`` code the loader accepts.
_SUPPORTED_RELATIONSHIPS = tuple(
    sorted(
        {
            acs_pums._ACS_REFERENCE_PERSON,
            *acs_pums._ACS_SPOUSE_CODES,
            *acs_pums._ACS_TO_CPS_RELATIONSHIP,
        }
    )
)
_GROUP_QUARTERS_RELATIONSHIPS = acs_inputs._ACS_GROUP_QUARTERS_PERSON


def _household_loop_columns(person: pd.DataFrame) -> pd.DataFrame:
    """``_with_structural_columns`` as it was before microcosm#2428, unchanged."""

    result = person.copy()
    result["PH_SEQ"] = result["household_id"].astype("int64")
    result["A_LINENO"] = acs_pums._required_integer(result, "SPORDER")
    result["A_AGE"] = acs_pums._required_integer(result, "AGEP")
    marital_status = acs_pums._required_integer(result, "MAR")
    unknown_marital = sorted(
        set(marital_status) - set(acs_pums._ACS_TO_CPS_MARITAL_STATUS)
    )
    if unknown_marital:
        raise ValueError(f"ACS MAR contains unsupported code(s): {unknown_marital}.")
    result["A_MARITL"] = np.asarray(
        [acs_pums._ACS_TO_CPS_MARITAL_STATUS[value] for value in marital_status],
        dtype=np.int64,
    )
    result["A_SPOUSE"] = np.zeros(len(result), dtype=np.int64)
    result["PEPAR1"] = np.zeros(len(result), dtype=np.int64)
    result["PEPAR2"] = np.zeros(len(result), dtype=np.int64)
    result["A_EXPRRP"] = np.zeros(len(result), dtype=np.int64)

    relationships = acs_pums._required_integer(result, "RELSHIPP")
    sexes = acs_pums._required_integer(result, "SEX")
    unknown = sorted(
        set(relationships)
        - {
            acs_pums._ACS_REFERENCE_PERSON,
            *acs_pums._ACS_SPOUSE_CODES,
            *acs_pums._ACS_TO_CPS_RELATIONSHIP,
        }
    )
    if unknown:
        raise ValueError(f"ACS RELSHIPP contains unsupported code(s): {unknown}.")

    for _household_id, index in result.groupby(
        "household_id", sort=False
    ).groups.items():
        positions = np.asarray(list(index), dtype=np.int64)
        household_relationships = relationships[positions]
        reference_positions = positions[
            household_relationships == acs_pums._ACS_REFERENCE_PERSON
        ]
        gq_only = np.isin(household_relationships, [37, 38]).all()
        if gq_only:
            result.loc[positions, "A_EXPRRP"] = 14
            continue
        if len(reference_positions) != 1:
            raise ValueError(
                "ACS housing-unit household must contain exactly one "
                f"RELSHIPP=20 reference person; household id {_household_id!r} "
                f"contains {len(reference_positions)}."
            )
        reference_position = int(reference_positions[0])
        reference_line = int(result.loc[reference_position, "A_LINENO"])
        spouse_positions = positions[
            np.isin(household_relationships, list(acs_pums._ACS_SPOUSE_CODES))
        ]
        if len(spouse_positions) > 1:
            raise ValueError(
                "ACS household contains multiple spouse records for reference "
                f"person; household id {_household_id!r}."
            )
        spouse_line = 0
        if len(spouse_positions) == 1:
            spouse_position = int(spouse_positions[0])
            if (
                marital_status[reference_position] != 1
                or marital_status[spouse_position] != 1
            ):
                raise ValueError(
                    "ACS RELSHIPP spouse pair must have MAR=1 for both people; "
                    f"household id {_household_id!r}."
                )
            spouse_line = int(result.loc[spouse_position, "A_LINENO"])
            result.loc[reference_position, "A_SPOUSE"] = spouse_line
            result.loc[spouse_position, "A_SPOUSE"] = reference_line
            result.loc[[reference_position, spouse_position], "A_MARITL"] = 1

        has_relatives = bool(
            np.isin(household_relationships, list(acs_pums._ACS_RELATED_CODES)).any()
        )
        result.loc[reference_position, "A_EXPRRP"] = 1 if has_relatives else 2
        for position in positions:
            relationship = int(relationships[position])
            if relationship == acs_pums._ACS_REFERENCE_PERSON:
                continue
            if relationship in acs_pums._ACS_SPOUSE_CODES:
                result.loc[position, "A_EXPRRP"] = 3 if sexes[position] == 1 else 4
                continue
            result.loc[position, "A_EXPRRP"] = acs_pums._ACS_TO_CPS_RELATIONSHIP[
                relationship
            ]
            if relationship in acs_pums._ACS_CHILD_CODES:
                result.loc[position, "PEPAR1"] = reference_line
                result.loc[position, "PEPAR2"] = spouse_line
    return result


def _outcome(fill_columns, person: pd.DataFrame) -> pd.DataFrame | tuple[str, str]:
    """The table ``fill_columns`` returns, or its error's class name and message."""

    try:
        return fill_columns(person)
    except Exception as error:  # the comparison is of the refusal itself
        return type(error).__name__, str(error)


def _person_table(**columns: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {name: np.asarray(values, dtype=np.int64) for name, values in columns.items()}
    )


def _couple_with_child_single_person_and_group_quarters() -> pd.DataFrame:
    """Household 7: a married couple and their child; household 9: one person
    living alone; household 4: one person in group quarters."""

    return _person_table(
        household_id=[7, 7, 7, 9, 4],
        SPORDER=[1, 2, 3, 1, 1],
        AGEP=[41, 39, 9, 70, 20],
        MAR=[1, 1, 5, 3, 5],
        RELSHIPP=[20, 21, 25, 20, 37],
        SEX=[1, 2, 1, 2, 1],
    )


@pytest.mark.parametrize(
    "index",
    [list(range(100, 105)), [1, 0, 2, 3, 4]],
    ids=["labels-from-100", "labels-0-to-n-minus-1-out-of-order"],
)
def test_relationship_columns_follow_row_positions_not_index_labels(index) -> None:
    table = _couple_with_child_single_person_and_group_quarters().set_axis(index)

    outcome = _outcome(acs_pums._with_structural_columns, table)

    assert isinstance(outcome, pd.DataFrame), outcome
    assert outcome.index.tolist() == index
    assert {column: outcome[column].tolist() for column in _RELATIONSHIP_COLUMNS} == {
        # MAR 1 maps to 3 (married, spouse absent) unless the spouse is
        # present, MAR 3 to 5 and MAR 5 to 7.
        "A_MARITL": [1, 1, 7, 5, 7],
        "A_SPOUSE": [2, 1, 0, 0, 0],
        "PEPAR1": [0, 0, 1, 0, 0],
        "PEPAR2": [0, 0, 2, 0, 0],
        # Reference person with relatives, wife, child, reference person
        # living alone, group-quarters person.
        "A_EXPRRP": [1, 4, 5, 2, 14],
    }
    assert outcome["A_LINENO"].tolist() == [1, 2, 3, 1, 1]


@pytest.mark.parametrize(
    "index",
    [None, list(range(100, 105))],
    ids=["labels-0-to-n-minus-1", "labels-from-100"],
)
@pytest.mark.parametrize(
    ("household_id_kind", "printed_id"),
    [
        ("int64", "9"),
        ("numpy-integers-in-object", "9"),
        ("numpy-floats-in-object", "9.0"),
    ],
)
def test_a_refusal_names_the_first_failing_household_in_row_order(
    index, household_id_kind, printed_id
) -> None:
    """Household 9, first in row order, has a wife whose MAR is 2; household 3,
    after it, has no reference person. The loop refused household 9 with the
    spouse-pair refusal, though the reference-person check comes first, and
    printed its ID as groupby gives it as a key: for IDs held as NumPy numbers
    in an object column, groupby infers their numeric dtype, so 9 or 9.0, never
    np.int64(9)."""

    table = _person_table(
        household_id=[9, 9, 3, 3, 5],
        SPORDER=[1, 2, 1, 2, 1],
        AGEP=[41, 39, 9, 30, 70],
        MAR=[1, 2, 5, 5, 3],
        RELSHIPP=[20, 21, 25, 33, 20],
        SEX=[1, 2, 1, 2, 2],
    )
    numpy_type = {
        "numpy-integers-in-object": np.int64,
        "numpy-floats-in-object": np.float64,
    }
    if household_id_kind in numpy_type:
        table["household_id"] = pd.Series(
            [
                numpy_type[household_id_kind](household_id)
                for household_id in table["household_id"]
            ],
            dtype=object,
        )
    if index is not None:
        table = table.set_axis(index)

    outcome = _outcome(acs_pums._with_structural_columns, table)

    assert outcome == (
        "ValueError",
        "ACS RELSHIPP spouse pair must have MAR=1 for both people; "
        f"household id {printed_id}.",
    )


def _random_household_rows(
    generator: np.random.Generator, household_id: int
) -> dict[str, list[int]]:
    if generator.random() < 0.15:
        size = int(generator.integers(1, 3))
        relationships = [
            int(code) for code in generator.choice(_GROUP_QUARTERS_RELATIONSHIPS, size)
        ]
    else:
        size = int(generator.integers(1, 7))
        # The first person is the reference person in most households, and the
        # second a spouse in about half; the rest take any supported code, a
        # second reference person or spouse less often than the others.
        weights = np.array(
            [
                0.05
                if code == acs_pums._ACS_REFERENCE_PERSON
                else 0.4
                if code in acs_pums._ACS_SPOUSE_CODES
                else 1.0
                for code in _SUPPORTED_RELATIONSHIPS
            ]
        )
        first = (
            acs_pums._ACS_REFERENCE_PERSON
            if generator.random() < 0.95
            else int(generator.choice(_SUPPORTED_RELATIONSHIPS))
        )
        relationships = [first] + [
            int(code)
            for code in generator.choice(
                _SUPPORTED_RELATIONSHIPS, size - 1, p=weights / weights.sum()
            )
        ]
        if size > 1 and generator.random() < 0.5:
            relationships[1] = int(generator.choice(sorted(acs_pums._ACS_SPOUSE_CODES)))
    pair_codes = {acs_pums._ACS_REFERENCE_PERSON, *acs_pums._ACS_SPOUSE_CODES}
    marital_status = [
        1
        if relationship in pair_codes and generator.random() < 0.93
        else int(generator.integers(1, 6))
        for relationship in relationships
    ]
    # Line numbers in any order, starting at 0 in some households, so that a
    # line number is never mistaken for a position or for "no spouse".
    first_line = 0 if generator.random() < 0.1 else 1
    lines = generator.permutation(np.arange(first_line, first_line + size))
    return {
        "household_id": [household_id] * size,
        "SPORDER": [int(line) for line in lines],
        "AGEP": [int(age) for age in generator.integers(0, 90, size)],
        "MAR": marital_status,
        "RELSHIPP": relationships,
        "SEX": [int(sex) for sex in generator.integers(1, 3, size)],
    }


def _random_person_table(generator: np.random.Generator) -> pd.DataFrame:
    """Households with every supported relationship code, spouses and group
    quarters, some of which the loader refuses. Household IDs are in no
    particular order, and in some tables the households' rows are interleaved,
    so the first household to appear is not the one with the smallest ID."""

    household_count = int(generator.integers(1, 9))
    household_ids = generator.choice(np.arange(1, 1000), household_count, replace=False)
    columns: dict[str, list[int]] = {
        name: []
        for name in ("household_id", "SPORDER", "AGEP", "MAR", "RELSHIPP", "SEX")
    }
    for household_id in household_ids:
        for name, values in _random_household_rows(
            generator, int(household_id)
        ).items():
            columns[name].extend(values)
    table = _person_table(**columns)
    if generator.random() < 0.3:
        table = table.iloc[generator.permutation(len(table))].reset_index(drop=True)
    return table


def _kind_of_outcome(outcome: pd.DataFrame | tuple[str, str]) -> str:
    if isinstance(outcome, pd.DataFrame):
        return "columns"
    _error_class, message = outcome
    for kind in ("exactly one RELSHIPP=20", "multiple spouse", "MAR=1 for both"):
        if kind in message:
            return kind
    return message


def test_relationship_columns_match_the_household_loop() -> None:
    generator = np.random.default_rng(20261229)
    empty_table = _person_table(
        household_id=[], SPORDER=[], AGEP=[], MAR=[], RELSHIPP=[], SEX=[]
    )
    tables = [empty_table] + [_random_person_table(generator) for _ in range(200)]

    kinds: Counter[str] = Counter()
    relationships_seen: set[int] = set()
    for table_number, table in enumerate(tables):
        expected = _outcome(_household_loop_columns, table)
        actual = _outcome(acs_pums._with_structural_columns, table)
        kinds[_kind_of_outcome(expected)] += 1
        relationships_seen.update(table["RELSHIPP"].tolist())
        if isinstance(expected, pd.DataFrame):
            assert isinstance(actual, pd.DataFrame), (table_number, actual)
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        else:
            assert isinstance(actual, tuple), (table_number, expected)
            assert actual == expected, table_number

    # The random tables reach every relationship code, both kinds of
    # household, filled columns and each of the three refusals.
    assert relationships_seen == set(_SUPPORTED_RELATIONSHIPS)
    assert set(kinds) == {
        "columns",
        "exactly one RELSHIPP=20",
        "multiple spouse",
        "MAR=1 for both",
    }, kinds
    assert min(kinds.values()) >= 20, kinds
