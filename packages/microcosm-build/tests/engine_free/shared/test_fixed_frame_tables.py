"""Reading and writing one pandas fixed-format frame table without holding it whole.

``microcosm.build.fixed_frame_tables`` reads selected columns, row ranges or
scattered rows of the number and Boolean arrays, from a table that
``put_frame_table`` wrote, and writes a table in the same layout one array at a
time. These tests compare both with pandas itself: the reader against
``read_frame_table`` and the writer against ``put_frame_table``, node for node.
The reader, the writer and most of these tests come from
PolicyEngine/microcosm#1822; the scattered-row reads and the unloaded-column
table were added for the ACS local-area qa, finalize and package stages.
"""

from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.frame.materialize import (
    materialize_nullable_booleans_for_pytables,
    put_frame_table,
    read_frame_table,
)

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="PyTables is required for HDF5 frame tables",
)

ROWS = 53


def _mixed_table(rows: int = ROWS) -> pd.DataFrame:
    """One column of each kind the US frame tables store."""

    generator = np.random.default_rng(7)
    floats = generator.normal(size=rows)
    floats[::5] = np.nan
    flags = pd.array(
        np.where(generator.random(rows) < 0.2, None, generator.random(rows) < 0.5),
        dtype="boolean",
    )
    complete_flags = pd.array(generator.random(rows) < 0.5, dtype="boolean")
    return pd.DataFrame(
        {
            "person_id": np.arange(1, rows + 1, dtype=np.int64),
            "spine": pd.array(
                np.where(np.arange(rows) % 3 == 0, "asec_puf", "acs_2024_1yr"),
                dtype=CANONICAL_STRING_DTYPE,
            ),
            "income": floats,
            "is_disabled": generator.random(rows) < 0.1,
            "age": generator.integers(0, 90, rows).astype(np.int32),
            "would_claim_wic": flags,
            "takes_up_snap": complete_flags,
            "county": pd.array(
                np.where(np.arange(rows) % 4 == 0, None, "06037"),
                dtype=CANONICAL_STRING_DTYPE,
            ),
            "weight": generator.uniform(1, 100, rows).astype(np.float32),
            "household_count": generator.integers(0, 5, rows).astype(np.int64),
        }
    )


def _pandas_table_file(tmp_path: Path, table: pd.DataFrame) -> Path:
    path = tmp_path / "pandas.h5"
    with pd.HDFStore(path, mode="w") as store:
        put_frame_table(store, "person", table, preferred_format="fixed")
    return path


def _table_with_object_strings() -> pd.DataFrame:
    """The mixed table plus an object column of strings, which pandas stores in
    the shared object array and reads back as its string dtype."""

    table = _mixed_table()
    table["serial"] = pd.Series(
        [f"2024HU{row:07d}" for row in range(ROWS)], dtype=object
    )
    return table


def test_reader_lists_columns_rows_and_index(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    table = _table_with_object_strings()
    path = _pandas_table_file(tmp_path, table)
    with pd.HDFStore(path, mode="r") as store:
        expected = read_frame_table(store, "person")
        reader = FixedFrameTableReader(store, "person")
        assert reader.columns == tuple(expected.columns)
        assert reader.nrows == ROWS
        pd.testing.assert_index_equal(reader.index(), expected.index, exact=True)
        pd.testing.assert_index_equal(
            reader.index(3, 11), expected.index[3:11], exact=True
        )
        assert reader.nullable_boolean_columns == frozenset({"would_claim_wic"})
        row_readable = {
            column for column in reader.columns if reader.is_row_readable(column)
        }
        assert row_readable == {
            "person_id",
            "income",
            "is_disabled",
            "age",
            "takes_up_snap",
            "weight",
            "household_count",
        }
        for column in row_readable:
            assert reader.dtype(column) == expected[column].dtype


def test_reader_whole_columns_match_read_frame_table(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _table_with_object_strings())
    with pd.HDFStore(path, mode="r") as store:
        expected = read_frame_table(store, "person")
        reader = FixedFrameTableReader(store, "person")
        columns = reader.read_columns(list(expected.columns))
        assert list(columns) == list(expected.columns)
        for column in expected.columns:
            pd.testing.assert_series_equal(
                columns[column], expected[column], check_exact=True
            )
        # One column alone decodes the same as in company.
        pd.testing.assert_series_equal(
            reader.read_columns(["would_claim_wic"])["would_claim_wic"],
            expected["would_claim_wic"],
            check_exact=True,
        )


@pytest.mark.parametrize(("start", "stop"), [(0, ROWS), (0, 1), (5, 17), (50, ROWS)])
def test_reader_row_ranges_match_read_frame_table(tmp_path, start, stop) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    with pd.HDFStore(path, mode="r") as store:
        expected = read_frame_table(store, "person")
        reader = FixedFrameTableReader(store, "person")
        columns = ["income", "age", "is_disabled", "person_id"]
        rows = reader.read_rows(columns, start, stop)
        assert list(rows) == columns
        for column in columns:
            values = rows[column]
            assert values.dtype == expected[column].dtype
            assert values.tobytes() == expected[column].to_numpy()[start:stop].tobytes()


def test_reader_refuses_row_ranges_of_a_pickled_column(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    with pd.HDFStore(path, mode="r") as store:
        reader = FixedFrameTableReader(store, "person")
        with pytest.raises(ValueError, match="spine"):
            reader.read_rows(["spine"], 0, 3)


def test_reader_refuses_an_unknown_column(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    with pd.HDFStore(path, mode="r") as store:
        reader = FixedFrameTableReader(store, "person")
        with pytest.raises(KeyError, match="no_such_column"):
            reader.read_columns(["no_such_column"])


def test_reader_refuses_a_table_format_group(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = tmp_path / "table.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", pd.DataFrame({"income": [1.0, 2.0]}), format="table")
    with pd.HDFStore(path, mode="r") as store, pytest.raises(ValueError, match="fixed"):
        FixedFrameTableReader(store, "person")


def test_reader_refuses_a_datetime_column(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = tmp_path / "dates.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put(
            "person",
            pd.DataFrame(
                {"born": pd.to_datetime(["2000-01-01", "2001-01-01"]), "age": [1, 2]}
            ),
            format="fixed",
        )
    with (
        pd.HDFStore(path, mode="r") as store,
        pytest.raises(TypeError, match="born"),
    ):
        FixedFrameTableReader(store, "person")


def test_reader_refuses_row_labels_stored_as_pickled_objects(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = tmp_path / "object_index.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put(
            "person",
            pd.DataFrame(
                {"income": np.arange(6, dtype=float)},
                index=pd.Index(list(range(6)), dtype=object),
            ),
            format="fixed",
        )
    with (
        pd.HDFStore(path, mode="r") as store,
        pytest.raises(ValueError, match="row labels as pickled objects"),
    ):
        FixedFrameTableReader(store, "person")


def test_reader_refuses_a_table_without_rows(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = tmp_path / "empty.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put(
            "person",
            pd.DataFrame({"age": np.array([], dtype=np.int64)}),
            format="fixed",
        )
    with (
        pd.HDFStore(path, mode="r") as store,
        pytest.raises(ValueError, match="has no rows"),
    ):
        FixedFrameTableReader(store, "person")


def test_reader_refuses_a_column_asked_for_twice(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    with pd.HDFStore(path, mode="r") as store:
        reader = FixedFrameTableReader(store, "person")
        with pytest.raises(ValueError, match=r"more than once: \['spine'\]"):
            reader.read_columns(["spine", "spine"])
        with pytest.raises(ValueError, match=r"more than once: \['age'\]"):
            reader.read_rows(["age", "income", "age"], 0, 3)
        with pytest.raises(ValueError, match=r"more than once: \['age'\]"):
            reader.read_rows_at(["age", "age"], np.array([0, 1]))


def test_reader_refuses_an_array_with_more_rows_than_labels(tmp_path) -> None:
    """pandas refuses a table whose arrays and row labels disagree in length;
    so does the reader, instead of reading the first rows."""

    import tables

    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    with tables.open_file(path, mode="a") as handle:
        labels = handle.get_node("/person/axis1")
        attributes = {
            name: labels._v_attrs[name] for name in labels._v_attrs._f_list("user")
        }
        shorter = labels.read()[:-3]
        labels._f_remove()
        node = handle.create_array("/person", "axis1", shorter)
        for name, value in attributes.items():
            node._v_attrs[name] = value
    with pd.HDFStore(path, mode="r") as store:
        with pytest.raises(ValueError):
            store["person"]
        with pytest.raises(ValueError, match="rows"):
            reader = FixedFrameTableReader(store, "person")
            reader.read_columns(list(reader.columns))


def _replace_node(group, name: str, values) -> None:
    node = getattr(group, name)
    attributes = {key: node._v_attrs[key] for key in node._v_attrs._f_list("user")}
    node._f_remove()
    group._v_file.create_array(group, name, values)
    for key, value in attributes.items():
        getattr(group, name)._v_attrs[key] = value


def _block_number(store: pd.HDFStore, column: str) -> int:
    storer = store.get_storer("person")
    for number in range(int(storer.group._v_attrs.nblocks)):
        if column in list(storer.read_index(f"block{number}_items")):
            return number
    raise AssertionError(column)


@pytest.mark.parametrize("extra", [1, -1])
def test_reader_refuses_an_array_wider_or_narrower_than_its_labels(
    tmp_path, extra
) -> None:
    """pandas refuses a block whose stored width differs from its column
    labels; the reader refuses it as a table it cannot read in parts."""

    import tables

    from microcosm.build.fixed_frame_tables import (
        FixedFrameLayoutError,
        FixedFrameTableReader,
    )

    path = _pandas_table_file(tmp_path, _mixed_table())
    with pd.HDFStore(path, mode="r") as store:
        number = _block_number(store, "income")
    with tables.open_file(path, mode="a") as handle:
        group = handle.get_node("/person")
        values = getattr(group, f"block{number}_values").read()
        changed = (
            np.hstack([values, values[:, :extra]]) if extra > 0 else values[:, :extra]
        )
        _replace_node(group, f"block{number}_values", changed)
    with pd.HDFStore(path, mode="r") as store:
        with pytest.raises(ValueError):
            store["person"]
        with pytest.raises(FixedFrameLayoutError, match="columns"):
            FixedFrameTableReader(store, "person")


def test_reader_refuses_a_string_block_naming_two_columns(tmp_path) -> None:
    import tables

    from microcosm.build.fixed_frame_tables import (
        FixedFrameLayoutError,
        FixedFrameTableReader,
    )

    path = _pandas_table_file(tmp_path, _mixed_table())
    with pd.HDFStore(path, mode="r") as store:
        number = _block_number(store, "spine")
        labels = list(store.get_storer("person").read_index("axis0"))
    with tables.open_file(path, mode="a") as handle:
        group = handle.get_node("/person")
        _replace_node(group, "axis0", np.array([*labels, "spine_name"], dtype="S32"))
        _replace_node(
            group,
            f"block{number}_items",
            np.array(["spine", "spine_name"], dtype="S32"),
        )
    with pd.HDFStore(path, mode="r") as store:
        with pytest.raises(ValueError):
            store["person"]
        with pytest.raises(FixedFrameLayoutError, match="string"):
            FixedFrameTableReader(store, "person")


def test_column_labels_name_is_read(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    table = _mixed_table()
    table.columns.name = "variable"
    path = _pandas_table_file(tmp_path, table)
    with pd.HDFStore(path, mode="r") as store:
        assert FixedFrameTableReader(store, "person").columns_name == "variable"


# --- Scattered rows ------------------------------------------------


@pytest.mark.parametrize(
    "positions",
    [
        [0],
        [ROWS - 1],
        [0, ROWS - 1],
        [2, 3, 4, 40],
        list(range(0, ROWS, 2)),
        list(range(ROWS)),
    ],
)
@pytest.mark.parametrize("range_bytes", [1, 17, 64 * 1024 * 1024])
def test_reader_scattered_rows_match_read_frame_table(
    tmp_path, positions, range_bytes
) -> None:
    """Any increasing set of rows, read in windows of any size, gives the
    stored values of those rows and no others."""

    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    wanted = np.asarray(positions, dtype=np.int64)
    with pd.HDFStore(path, mode="r") as store:
        expected = read_frame_table(store, "person")
        reader = FixedFrameTableReader(store, "person", range_bytes=range_bytes)
        columns = ["income", "age", "is_disabled", "person_id", "weight"]
        rows = reader.read_rows_at(columns, wanted)
        assert list(rows) == columns
        for column in columns:
            values = rows[column]
            assert values.dtype == expected[column].dtype
            assert values.flags.c_contiguous
            assert values.tobytes() == expected[column].to_numpy()[wanted].tobytes()
        pd.testing.assert_index_equal(
            reader.index_at(wanted), expected.index[wanted], exact=True
        )


def test_reader_reads_no_row_past_the_last_wanted_one(tmp_path, monkeypatch) -> None:
    """A range read starting at a wanted row stops at the last wanted row, not
    a whole range later."""

    import tables

    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    stops: list[int] = []
    original = tables.Array.__getitem__

    def recording_getitem(node, key):
        if node._v_name.endswith("_values") and isinstance(key, slice):
            stops.append(key.stop)
        return original(node, key)

    monkeypatch.setattr(tables.Array, "__getitem__", recording_getitem)
    with pd.HDFStore(path, mode="r") as store:
        reader = FixedFrameTableReader(store, "person")
        reader.read_rows_at(["income", "age"], np.array([2, 5, 9]))
    assert stops
    assert max(stops) <= 10


@pytest.mark.parametrize(
    "positions",
    [
        np.array([], dtype=np.int64),
        np.array([3, 2]),
        np.array([1, 1]),
        np.array([-1, 2]),
        np.array([0, ROWS]),
        # np.diff wraps around for unsigned integers: 9 - 10 is not negative.
        np.array([10, 9], dtype=np.uint64),
        np.array([1.0, 2.0]),
    ],
)
def test_reader_refuses_rows_that_are_not_increasing_stored_rows(
    tmp_path, positions
) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    with pd.HDFStore(path, mode="r") as store:
        reader = FixedFrameTableReader(store, "person")
        with pytest.raises(ValueError, match="row positions"):
            reader.read_rows_at(["age"], positions)
        with pytest.raises(ValueError, match="row positions"):
            reader.index_at(positions)


def test_reader_reads_a_table_with_a_column_label_that_is_not_a_string(
    tmp_path,
) -> None:
    """pandas stores and reads an integer column label; so does the reader."""

    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    table = _mixed_table()
    table[7] = np.arange(ROWS, dtype=np.float64)
    path = _pandas_table_file(tmp_path, table)
    with pd.HDFStore(path, mode="r") as store:
        expected = read_frame_table(store, "person")
        reader = FixedFrameTableReader(store, "person")
        assert reader.columns == tuple(expected.columns)
        pd.testing.assert_series_equal(
            reader.read_columns([7])[7], expected[7], check_exact=True
        )


def test_layout_refusals_are_one_exception_type(tmp_path) -> None:
    """Every table the reader cannot read in parts raises FixedFrameLayoutError,
    so a caller can read such a table whole instead. It is a ValueError and a
    TypeError, as the reader's refusals were before."""

    from microcosm.build.fixed_frame_tables import (
        FixedFrameLayoutError,
        FixedFrameTableReader,
    )

    assert issubclass(FixedFrameLayoutError, ValueError)
    assert issubclass(FixedFrameLayoutError, TypeError)
    path = tmp_path / "layouts.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put("table_format", pd.DataFrame({"income": [1.0, 2.0]}), format="table")
        store.put(
            "dates",
            pd.DataFrame({"born": pd.to_datetime(["2000-01-01", "2001-01-01"])}),
            format="fixed",
        )
        store.put("empty", pd.DataFrame({"age": np.array([], dtype=np.int64)}))
    with pd.HDFStore(path, mode="r") as store:
        for key in ("table_format", "dates", "empty"):
            with pytest.raises(FixedFrameLayoutError):
                FixedFrameTableReader(store, key)


def test_reader_refuses_scattered_rows_of_a_pickled_column(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    path = _pandas_table_file(tmp_path, _mixed_table())
    with pd.HDFStore(path, mode="r") as store:
        reader = FixedFrameTableReader(store, "person")
        with pytest.raises(ValueError, match="spine"):
            reader.read_rows_at(["spine"], np.array([0, 1]))
        with pytest.raises(ValueError, match="would_claim_wic"):
            reader.read_rows_at(["would_claim_wic"], np.array([0, 1]))


# --- Tables that hold some of the stored columns -------------------


def test_unloaded_columns_raise_instead_of_reading_as_absent() -> None:
    """A stored column the read left out is not silently absent: asking for
    it raises, so a check that starts reading it fails instead of taking its
    column-missing path. Columns the file never stored stay plainly absent."""

    from microcosm.build.fixed_frame_tables import with_unloaded_columns

    table = with_unloaded_columns(
        pd.DataFrame({"age": [30, 40], "income": [1.0, 2.0]}),
        frozenset({"weeks_worked"}),
    )
    assert "age" in table
    assert "never_stored" not in table
    assert table.get("never_stored") is None
    for attempt in (
        lambda: "weeks_worked" in table,
        lambda: table["weeks_worked"],
        lambda: table[["age", "weeks_worked"]],
        lambda: table.get("weeks_worked"),
    ):
        with pytest.raises(KeyError, match="weeks_worked"):
            attempt()
    # Row selections and copies keep the refusal.
    for derived in (table.loc[[True, False]], table.copy(), table.iloc[:1]):
        with pytest.raises(KeyError, match="weeks_worked"):
            "weeks_worked" in derived  # noqa: B015
    pd.testing.assert_frame_equal(
        pd.DataFrame(table), pd.DataFrame({"age": [30, 40], "income": [1.0, 2.0]})
    )
    # An unloaded column whose label is not a string is refused too.
    numbered = with_unloaded_columns(pd.DataFrame({"age": [30, 40]}), frozenset({7}))
    with pytest.raises(KeyError, match="7"):
        7 in numbered  # noqa: B015
    # A column written under an unloaded name is the table's own: it reads back.
    assigned = table.assign(weeks_worked=[52.0, 10.0])
    assert "weeks_worked" in assigned
    assert assigned["weeks_worked"].tolist() == [52.0, 10.0]
    table["weeks_worked"] = [1.0, 2.0]
    assert table.get("weeks_worked").tolist() == [1.0, 2.0]


def test_a_row_selection_refuses_an_unloaded_column() -> None:
    """``selected_rows`` tests each name with ``in``, so a step that names a
    stored column the release tool didn't load fails instead of leaving it
    out; a column the file never stored is left out."""

    from microcosm.build.fixed_frame_tables import with_unloaded_columns
    from microcosm.frame.table_rows import selected_rows

    table = with_unloaded_columns(
        pd.DataFrame({"age": [30, 40], "income": [1.0, 2.0]}),
        frozenset({"weeks_worked"}),
    )
    rows = np.asarray([True, False])

    assert selected_rows(table, rows, ["age", "never_stored"]).to_dict("list") == {
        "age": [30]
    }
    with pytest.raises(KeyError, match="weeks_worked"):
        selected_rows(table, rows, ["age", "weeks_worked"])


# --- Writer ------------------------------------------------------


def _hdf_nodes(path: Path) -> dict[str, tuple[str, dict[str, str], bytes | None]]:
    """Every HDF5 node: its PyTables class, user attributes and stored data."""

    import tables

    nodes = {}
    with tables.open_file(path, mode="r") as handle:
        for node in handle.walk_nodes("/"):
            attributes = {
                name: repr(node._v_attrs[name])
                for name in node._v_attrs._f_list("user")
            }
            data = None
            if isinstance(node, tables.Leaf):
                data = pickle.dumps(node.read())
            nodes[node._v_pathname] = (type(node).__name__, attributes, data)
    return nodes


def _streamed_write(path: Path, table: pd.DataFrame, *, chunk_rows: int) -> list:
    """Write ``table`` through ``write_fixed_frame_table``; return every call
    the writer made for row ranges."""

    from microcosm.build.fixed_frame_tables import write_fixed_frame_table

    materialized = materialize_nullable_booleans_for_pytables(table)
    exported = materialized.table
    row_requests = []

    def row_values(columns, start, stop):
        row_requests.append((tuple(columns), start, stop))
        return {column: exported[column].to_numpy()[start:stop] for column in columns}

    def whole_columns(columns):
        return {column: exported[column].array for column in columns}

    with pd.HDFStore(path, mode="w") as store:
        write_fixed_frame_table(
            store,
            "person",
            [(column, exported[column].dtype) for column in exported.columns],
            index=exported.index,
            columns_name=exported.columns.name,
            row_values=row_values,
            whole_columns=whole_columns,
            nullable_boolean_columns=materialized.missing_columns,
            chunk_rows=chunk_rows,
        )
    return row_requests


@pytest.mark.parametrize("chunk_rows", [1, 7, ROWS, 1000])
def test_streamed_table_matches_pandas_node_for_node(tmp_path, chunk_rows) -> None:
    table = _mixed_table()
    with pd.HDFStore(tmp_path / "pandas.h5", mode="w") as store:
        put_frame_table(store, "person", table, preferred_format="fixed")
    requests = _streamed_write(tmp_path / "streamed.h5", table, chunk_rows=chunk_rows)

    assert _hdf_nodes(tmp_path / "streamed.h5") == _hdf_nodes(tmp_path / "pandas.h5")
    assert (tmp_path / "streamed.h5").stat().st_size == (
        tmp_path / "pandas.h5"
    ).stat().st_size
    # Number and Boolean arrays are asked for in row ranges no longer than
    # chunk_rows, covering every row once per array.
    assert requests
    assert all(0 < stop - start <= chunk_rows for _, start, stop in requests)
    for columns in {columns for columns, _, _ in requests}:
        covered = sorted(
            (start, stop) for named, start, stop in requests if named == columns
        )
        assert covered[0][0] == 0
        assert covered[-1][1] == ROWS
        assert all(
            previous[1] == following[0]
            for previous, following in zip(covered, covered[1:], strict=False)
        )


def test_streamed_table_reads_back_like_the_pandas_table(tmp_path) -> None:
    table = _mixed_table()
    with pd.HDFStore(tmp_path / "pandas.h5", mode="w") as store:
        put_frame_table(store, "person", table, preferred_format="fixed")
    _streamed_write(tmp_path / "streamed.h5", table, chunk_rows=10)
    with (
        pd.HDFStore(tmp_path / "pandas.h5", mode="r") as expected_store,
        pd.HDFStore(tmp_path / "streamed.h5", mode="r") as streamed_store,
    ):
        pd.testing.assert_frame_equal(
            read_frame_table(streamed_store, "person"),
            read_frame_table(expected_store, "person"),
            check_exact=True,
        )


def test_writer_refuses_a_row_range_of_another_dtype(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import write_fixed_frame_table

    table = pd.DataFrame({"income": np.arange(5, dtype=np.float64)})
    with (
        pd.HDFStore(tmp_path / "out.h5", mode="w") as store,
        pytest.raises(TypeError, match="income"),
    ):
        write_fixed_frame_table(
            store,
            "person",
            [("income", np.dtype(np.float64))],
            index=table.index,
            row_values=lambda columns, start, stop: {
                "income": np.arange(start, stop, dtype=np.int64)
            },
            whole_columns=lambda columns: {},
            chunk_rows=2,
        )


def test_writer_refuses_a_row_range_of_the_wrong_length(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import write_fixed_frame_table

    with (
        pd.HDFStore(tmp_path / "out.h5", mode="w") as store,
        pytest.raises(ValueError, match="income"),
    ):
        write_fixed_frame_table(
            store,
            "person",
            [("income", np.dtype(np.float64))],
            index=pd.RangeIndex(5),
            row_values=lambda columns, start, stop: {
                "income": np.zeros(1, dtype=np.float64)
            },
            whole_columns=lambda columns: {},
            chunk_rows=2,
        )


@pytest.mark.parametrize(
    "dtype",
    [
        np.dtype("datetime64[ns]"),
        pd.CategoricalDtype(["a"]),
        pd.Int64Dtype(),
        pd.BooleanDtype(),
        pd.StringDtype(storage="pyarrow", na_value=np.nan),
    ],
    ids=["datetime", "category", "nullable-int", "nullable-boolean", "arrow-string"],
)
def test_writer_refuses_dtypes_it_does_not_store(tmp_path, dtype) -> None:
    from microcosm.build.fixed_frame_tables import write_fixed_frame_table

    with (
        pd.HDFStore(tmp_path / "out.h5", mode="w") as store,
        pytest.raises(TypeError, match="column 'odd'"),
    ):
        write_fixed_frame_table(
            store,
            "person",
            [("odd", dtype)],
            index=pd.RangeIndex(3),
            row_values=lambda columns, start, stop: {},
            whole_columns=lambda columns: {},
            chunk_rows=2,
        )


def test_column_labels_name_round_trips(tmp_path) -> None:
    from microcosm.build.fixed_frame_tables import FixedFrameTableReader

    table = _mixed_table()
    table.columns.name = "variable"
    path = _pandas_table_file(tmp_path, table)
    with pd.HDFStore(path, mode="r") as store:
        assert FixedFrameTableReader(store, "person").columns_name == "variable"
    _streamed_write(tmp_path / "streamed.h5", table, chunk_rows=10)
    assert _hdf_nodes(tmp_path / "streamed.h5") == _hdf_nodes(path)
