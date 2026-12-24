"""``selected_rows``: some rows of only the columns a step reads.

A step that reads a few columns of some rows of a wide table copies every
column of those rows when it writes ``table.loc[rows]``. ``selected_rows``
copies the named columns the table has and no others. These tests compare it
with ``table.loc[rows, columns]``, check that names the table lacks are left
out and a repeated name is read once, bound the memory a selection holds, and
check that a table whose ``in`` refuses a name makes the selection refuse it.
"""

from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from microcosm.frame.table_rows import selected_rows


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": np.asarray([30, 41, 9, 67], dtype=np.int64),
            "income": [1_000.0, np.nan, 0.0, 250.5],
            "label": pd.Series(["head", "spouse", "child", "head"], dtype=object),
            "status": pd.Series(["a", "b", "c", "d"], dtype="str"),
            "count": pd.array([1, None, 3, 4], dtype="Int64"),
        },
        index=pd.Index([10, 11, 12, 13], name="person"),
    )


@pytest.mark.parametrize(
    "rows",
    [
        np.asarray([True, False, True, True]),
        pd.Series([False, True, True, False], index=[10, 11, 12, 13]),
        [13, 10],
        slice(11, 12),
    ],
    ids=["array mask", "series mask", "labels", "label slice"],
)
def test_a_selection_matches_loc_of_the_named_columns(rows) -> None:
    table = _table()

    result = selected_rows(table, rows, ["status", "age", "count"])

    pd.testing.assert_frame_equal(result, table.loc[rows, ["status", "age", "count"]])


def test_names_the_table_lacks_are_left_out_and_a_repeat_is_read_once() -> None:
    table = _table()
    rows = np.asarray([True, True, False, True])

    result = selected_rows(table, rows, ("age", "absent", "label", "age"))

    pd.testing.assert_frame_equal(result, table.loc[rows, ["age", "label"]])


def test_a_selection_of_no_column_the_table_has_keeps_the_rows() -> None:
    table = _table()
    rows = np.asarray([False, True, False, True])

    result = selected_rows(table, rows, ["absent"])

    assert list(result.columns) == []
    assert result.index.tolist() == [11, 13]


def test_a_selection_holds_memory_for_the_named_columns_only() -> None:
    """A selection of one column of every row of a table with 200 float
    columns allocates about that one column, not the whole table."""

    rows_count = 20_000
    table = pd.DataFrame(
        np.ones((rows_count, 200)), columns=[f"unused_{index}" for index in range(200)]
    )
    table["age"] = np.arange(rows_count, dtype=np.int64)
    every_row = np.ones(rows_count, dtype=bool)
    table_bytes = int(table.memory_usage(index=True).sum())
    gc.collect()
    tracemalloc.start()
    try:
        result = selected_rows(table, every_row, ["age"])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert result["age"].tolist() == list(range(rows_count))
    assert peak < table_bytes / 20


class _RefusingTable(pd.DataFrame):
    """A table whose ``in`` raises for one name, as the release tool's tables
    of loaded columns do for a stored column they didn't load."""

    def __contains__(self, key: object) -> bool:
        if key == "unloaded":
            raise KeyError(key)
        return super().__contains__(key)


def test_a_name_the_table_refuses_is_refused() -> None:
    table = _RefusingTable({"age": [30, 41], "income": [1.0, 2.0]})

    with pytest.raises(KeyError, match="unloaded"):
        selected_rows(table, np.asarray([True, False]), ["age", "unloaded"])
