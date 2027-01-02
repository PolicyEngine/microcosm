"""Tables, strata and weights taken from a frame cannot be written back into it.

``Frame.table``, ``Frame.link``, ``Frame.person`` and ``Frame.strata`` return a
new pandas object on each call. A write made through pandas changes only that
object. An item write into the memory of one of its columns raises
``ValueError`` or changes a copy. The weight vectors a frame returns refuse an
item write, a write through ``.base`` and ``setflags(write=True)``.

``ufunc.at`` is the exception: NumPy 2.4.6 lets it write into read-only memory.
``Frame.check_shared_columns`` finds such a write in a column or a weight vector
that frames share.
"""

from __future__ import annotations

import copy
import gc
import importlib
import pickle
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import (
    EntitySchema,
    Frame,
    LinkSpec,
    MassChange,
    WeightKind,
    Weights,
)
from microcosm.frame import bundle as bundle_module
from microcosm.frame.bundle import copy_for_pandas_writes
from microcosm.frame.shared_columns import ReadOnlyMemory, SharedColumnChangedError

pandas_config = importlib.import_module("pandas._config")


@pytest.fixture(autouse=True)
def copy_on_write_on() -> Iterator[None]:
    """Turn copy-on-write on under pandas 2.x; pandas 3 always has it on."""

    if not hasattr(pandas_config, "using_copy_on_write"):
        yield
        return
    with pd.option_context("mode.copy_on_write", True):
        yield


_SCHEMA = EntitySchema(
    group_entities=("household",),
    links=(LinkSpec(name="jobs", left_entity="person", right_entity="household"),),
)

#: One column of each type that a frame's tables hold, with the value that the
#: item writes below store in its first row.
_COLUMN_TYPES: dict[str, tuple[Callable[[], pd.Series], Any]] = {
    "float64": (lambda: pd.Series([1.5, 2.5, 3.5]), 99.0),
    "Int64": (lambda: pd.Series([1, 2, 3], dtype="Int64"), 99),
    "Float64": (lambda: pd.Series([1.5, 2.5, 3.5], dtype="Float64"), 99.0),
    "boolean": (lambda: pd.Series([True, True, True], dtype="boolean"), False),
    "category": (
        lambda: pd.Series(
            pd.Categorical(["own", "rent", "own"], categories=["own", "rent"])
        ),
        "rent",
    ),
    "python_string": (
        lambda: pd.Series(
            ["own", "rent", "own"], dtype=pd.StringDtype(storage="python")
        ),
        "changed",
    ),
    "pyarrow_string": (
        lambda: pd.Series(
            ["own", "rent", "own"], dtype=pd.StringDtype(storage="pyarrow")
        ),
        "changed",
    ),
    "datetime64": (
        lambda: pd.Series(
            pd.to_datetime(["2023-01-01", "2023-06-01", "2023-12-31"])
        ).astype("datetime64[ns]"),
        pd.Timestamp("1999-01-01"),
    ),
}

#: How code reaches the array behind a column, to write one of its items.
_COLUMN_ARRAYS: dict[str, Callable[[pd.Series], Any]] = {
    "array": lambda column: column.array,
    "values": lambda column: column.values,
    "to_numpy": lambda column: column.to_numpy(),
    "asarray": lambda column: np.asarray(column.array),
}

#: The four ways to take a pandas object from a frame.
_ACCESSORS: dict[str, Callable[[Frame], pd.DataFrame | pd.Series]] = {
    "table": lambda frame: frame.table("household"),
    "link": lambda frame: frame.link("jobs"),
    "person": lambda frame: frame.person,
    "strata": lambda frame: frame.strata,
}
_TABLE_ACCESSORS = tuple(name for name in _ACCESSORS if name != "strata")


def _typed_columns(prefix: str) -> dict[str, pd.Series]:
    return {
        f"{prefix}_{type_name}": build_column()
        for type_name, (build_column, _) in _COLUMN_TYPES.items()
    }


def _frame(strata: pd.Series | None = None) -> Frame:
    """Three persons in three households, each table holding every column type."""

    identifiers = np.array([1, 2, 3], dtype="int64")
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": identifiers,
                    "person_household_id": identifiers,
                    **_typed_columns("person"),
                }
            ),
            "household": pd.DataFrame(
                {"household_id": identifiers, **_typed_columns("household")}
            ),
            "jobs": pd.DataFrame(
                {
                    "person_id": identifiers,
                    "household_id": identifiers,
                    **_typed_columns("jobs"),
                }
            ),
        },
        _SCHEMA,
        {"household": Weights(np.array([10.0, 20.0, 30.0]), WeightKind.DESIGN)},
        strata,
    )


def _labels(taken: pd.DataFrame | pd.Series) -> dict[str, list]:
    """The index, column labels and categories of a pandas object, as lists.

    A deep copy of a table shares the memory of its labels and categories with
    the table, so it cannot show a write into them.
    """

    columns = taken.items() if isinstance(taken, pd.DataFrame) else [("", taken)]
    label_sets = {
        "index": taken.index,
        **({"columns": taken.columns} if isinstance(taken, pd.DataFrame) else {}),
        **{
            f"categories of {name}": column.cat.categories
            for name, column in columns
            if isinstance(column.dtype, pd.CategoricalDtype)
        },
    }
    return {
        name: [np.asarray(labels).tolist(), list(labels.array)]
        for name, labels in label_sets.items()
    }


class _FrameContents:
    """Copies of what a frame stores, taken before a write."""

    def __init__(self, frame: Frame) -> None:
        self._values = {
            name: stored.copy(deep=True) for name, stored in _stored(frame).items()
        }
        self._labels = {
            name: _labels(stored) for name, stored in _stored(frame).items()
        }

    def assert_unchanged(self, frame: Frame) -> None:
        """What the frame stores, and what it returns, equal the copies."""

        returned = {
            **{name: frame.table(name) for name in frame.entities},
            **{name: frame.link(name) for name in frame.links},
            "strata": frame.strata,
        }
        for contents in (_stored(frame), returned):
            assert set(contents) == set(self._values)
            for name, before in self._values.items():
                if name == "strata":
                    pd.testing.assert_series_equal(contents[name], before)
                else:
                    pd.testing.assert_frame_equal(contents[name], before)
                assert _labels(contents[name]) == self._labels[name]


def _stored(frame: Frame) -> dict[str, pd.DataFrame | pd.Series]:
    """The pandas objects a frame stores, which its accessors return views of."""

    return {**frame._tables, **frame._link_tables, "strata": frame._strata}


# ----------------------------------------------------------------------
# Operations that derive a frame
# ----------------------------------------------------------------------


def _replaced_tables(frame: Frame) -> Frame:
    return frame.replace_tables(household=frame.table("household").copy())


def _added_column(frame: Frame) -> Frame:
    return frame.with_columns("person", added=np.array([1.0, 2.0, 3.0]))


def _added_weights(frame: Frame) -> Frame:
    return frame.with_weights(
        "person",
        Weights(np.array([10.0, 20.0, 30.0]), WeightKind.DESIGN),
        mass=MassChange(factor=None, reason="test"),
    )


def _placed_column(frame: Frame) -> Frame:
    return frame.place("person_float64", "household")


def _selected_everyone(frame: Frame) -> Frame:
    return frame.select(np.array([True, True, True]))


# ----------------------------------------------------------------------
# Writes made through pandas
# ----------------------------------------------------------------------


def _write_with_loc(table: pd.DataFrame, column: str) -> None:
    table.loc[0, column] = 99.0


def _assign_column(table: pd.DataFrame, column: str) -> None:
    table[column] = np.array([7.0, 8.0, 9.0])


def _delete_column(table: pd.DataFrame, column: str) -> None:
    del table[column]


def _insert_column(table: pd.DataFrame, column: str) -> None:
    table.insert(0, f"{column}_inserted", np.array([7.0, 8.0, 9.0]))


def _pop_column(table: pd.DataFrame, column: str) -> None:
    table.pop(column)


def _drop_in_place(table: pd.DataFrame, column: str) -> None:
    table.drop(columns=[column], inplace=True)


@pytest.mark.parametrize("accessor", _TABLE_ACCESSORS)
@pytest.mark.parametrize(
    "write",
    [
        _write_with_loc,
        _assign_column,
        _delete_column,
        _insert_column,
        _pop_column,
        _drop_in_place,
    ],
)
def test_a_pandas_write_into_a_taken_table_leaves_the_frame_unchanged(
    accessor: str, write: Callable[[pd.DataFrame, str], None]
) -> None:
    frame = _frame()
    before = _FrameContents(frame)
    taken = _ACCESSORS[accessor](frame)
    column = next(name for name in taken.columns if name.endswith("_float64"))
    original = taken.copy(deep=True)

    write(taken, column)

    assert not taken.equals(original), "the write must change the taken table"
    before.assert_unchanged(frame)


def _write_strata_with_loc(strata: pd.Series) -> None:
    strata.loc[0] = "changed"


def _assign_strata_item(strata: pd.Series) -> None:
    strata[0] = "changed"


def _delete_strata_item(strata: pd.Series) -> None:
    del strata[0]


def _pop_strata_item(strata: pd.Series) -> None:
    strata.pop(0)


def _replace_in_place(strata: pd.Series) -> None:
    strata.replace("cps", "changed", inplace=True)


@pytest.mark.parametrize(
    "write",
    [
        _write_strata_with_loc,
        _assign_strata_item,
        _delete_strata_item,
        _pop_strata_item,
        _replace_in_place,
    ],
)
def test_a_pandas_write_into_taken_strata_leaves_the_frame_unchanged(
    write: Callable[[pd.Series], None],
) -> None:
    frame = _frame(pd.Series(["cps", "cps", "puf"], dtype=object))
    before = _FrameContents(frame)
    taken = frame.strata
    original = taken.copy(deep=True)

    write(taken)

    assert not taken.equals(original), "the write must change the taken strata"
    before.assert_unchanged(frame)


@pytest.mark.parametrize("accessor", tuple(_ACCESSORS))
def test_names_and_attributes_set_on_a_taken_object_stay_on_it(accessor: str) -> None:
    frame = _frame()
    taken = _ACCESSORS[accessor](frame)

    taken.index.name = "renamed"
    taken.attrs["note"] = "set on the taken object"

    again = _ACCESSORS[accessor](frame)
    assert again.index.name is None
    assert again.attrs == {}


# ----------------------------------------------------------------------
# Item writes into the memory of a column
# ----------------------------------------------------------------------


def _write_item(values: Any, replacement: Any) -> None:
    """Write the first item, which read-only memory refuses with ``ValueError``."""

    try:
        values[0] = replacement
    except ValueError:
        pass


@pytest.mark.parametrize("column_array", tuple(_COLUMN_ARRAYS))
@pytest.mark.parametrize("column_type", tuple(_COLUMN_TYPES))
@pytest.mark.parametrize("accessor", tuple(_ACCESSORS))
def test_an_item_write_into_a_taken_column_leaves_the_frame_unchanged(
    accessor: str, column_type: str, column_array: str
) -> None:
    build_column, replacement = _COLUMN_TYPES[column_type]
    frame = _frame(build_column())
    before = _FrameContents(frame)
    taken = _ACCESSORS[accessor](frame)
    column = (
        taken
        if isinstance(taken, pd.Series)
        else taken[next(name for name in taken if name.endswith(f"_{column_type}"))]
    )

    _write_item(_COLUMN_ARRAYS[column_array](column), replacement)

    before.assert_unchanged(frame)


@pytest.mark.parametrize("accessor", tuple(_ACCESSORS))
def test_memory_taken_from_a_frame_cannot_be_made_writable(accessor: str) -> None:
    frame = _frame(pd.Series([1.5, 2.5, 3.5]))
    taken = _ACCESSORS[accessor](frame)
    column = (
        taken
        if isinstance(taken, pd.Series)
        else taken[next(name for name in taken if name.endswith("_float64"))]
    )
    values = column.to_numpy()

    with pytest.raises(ValueError):
        values.setflags(write=True)
    while isinstance(values.base, np.ndarray):
        values = values.base
        with pytest.raises(ValueError):
            values.setflags(write=True)
    with pytest.raises(ValueError):
        values.base[0] = 99.0


@pytest.mark.parametrize("accessor", tuple(_ACCESSORS))
@pytest.mark.parametrize(
    "build_index",
    [
        lambda: pd.RangeIndex(3),
        lambda: pd.Index([5, 6, 7], dtype="int64"),
        lambda: pd.Index(["first", "second", "third"], dtype=object),
        lambda: pd.Index(["first", "second", "third"]),
        lambda: pd.to_datetime(["2023-01-01", "2023-06-01", "2023-12-31"]),
    ],
    ids=["range", "int64", "object", "default_string", "datetime64"],
)
def test_an_item_write_into_a_taken_index_leaves_the_frame_unchanged(
    accessor: str, build_index: Callable[[], pd.Index]
) -> None:
    source = _frame()
    tables = {
        name: table.set_axis(build_index())
        for name, table in {**source._tables, **source._link_tables}.items()
    }
    frame = Frame(
        tables,
        _SCHEMA,
        source._weights,
        pd.Series(["cps", "cps", "puf"], index=build_index(), dtype=object),
    )
    before = _FrameContents(frame)
    taken = _ACCESSORS[accessor](frame)
    replacement = build_index()[-1]

    _write_item(np.asarray(taken.index), replacement)
    _write_item(taken.index.values, replacement)
    _write_item(taken.index.array, replacement)

    before.assert_unchanged(frame)


@pytest.mark.parametrize("accessor", _TABLE_ACCESSORS)
def test_an_item_write_into_taken_column_labels_leaves_the_frame_unchanged(
    accessor: str,
) -> None:
    frame = _frame()
    before = _FrameContents(frame)
    taken = _ACCESSORS[accessor](frame)

    _write_item(np.asarray(taken.columns), "changed")
    _write_item(taken.columns.values, "changed")
    _write_item(taken.columns.array, "changed")

    before.assert_unchanged(frame)


@pytest.mark.parametrize("accessor", tuple(_ACCESSORS))
def test_an_item_write_into_taken_categories_leaves_the_frame_unchanged(
    accessor: str,
) -> None:
    build_column, _ = _COLUMN_TYPES["category"]
    frame = _frame(build_column())
    before = _FrameContents(frame)
    taken = _ACCESSORS[accessor](frame)
    column = (
        taken
        if isinstance(taken, pd.Series)
        else taken[next(name for name in taken if name.endswith("_category"))]
    )

    _write_item(column.cat.categories.array, "changed")
    _write_item(column.cat.categories.values, "changed")
    _write_item(np.asarray(column.cat.categories), "changed")

    before.assert_unchanged(frame)


# ----------------------------------------------------------------------
# What a taken table holds
# ----------------------------------------------------------------------


@pytest.mark.parametrize("accessor", _TABLE_ACCESSORS)
def test_taking_a_table_copies_no_numpy_memory(accessor: str) -> None:
    frame = _frame()
    stored = {
        "table": frame._tables["household"],
        "link": frame._link_tables["jobs"],
        "person": frame._tables["person"],
    }[accessor]
    taken = _ACCESSORS[accessor](frame)

    pd.testing.assert_frame_equal(taken, stored)
    for name in stored:
        if isinstance(stored[name].dtype, np.dtype) and stored[name].dtype.kind != "M":
            assert np.shares_memory(taken[name].to_numpy(), stored[name].to_numpy())


class _LabelledTable(pd.DataFrame):
    """A pandas subclass that stores a label and refuses to read ``unloaded``."""

    _metadata = ["table_label"]

    @property
    def _constructor(self) -> type[_LabelledTable]:
        return _LabelledTable

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str) and key == "unloaded":
            raise KeyError("unloaded was not loaded")
        return super().__getitem__(key)


def _frame_of_labelled_tables() -> Frame:
    """The frame of ``_frame``, storing its household table as a subclass."""

    frame = _frame()
    household = _LabelledTable(frame._tables["household"], copy=False)
    household.table_label = "invented"
    return frame.replace_tables(household=household)


def test_taking_a_table_of_a_pandas_subclass_copies_no_numpy_memory() -> None:
    """A table loaded with only some of its columns is such a subclass."""

    frame = _frame_of_labelled_tables()
    stored = frame._tables["household"]
    assert type(stored) is _LabelledTable
    taken = frame.table("household")

    assert type(taken) is _LabelledTable
    assert taken.table_label == "invented"
    with pytest.raises(KeyError, match="unloaded was not loaded"):
        taken["unloaded"]
    pd.testing.assert_frame_equal(taken, stored)
    for name in stored:
        if isinstance(stored[name].dtype, np.dtype) and stored[name].dtype.kind != "M":
            assert np.shares_memory(taken[name].to_numpy(), stored[name].to_numpy())


@pytest.mark.parametrize("column_array", tuple(_COLUMN_ARRAYS))
@pytest.mark.parametrize("column_type", tuple(_COLUMN_TYPES))
def test_an_item_write_into_a_pandas_subclass_leaves_the_frame_unchanged(
    column_type: str, column_array: str
) -> None:
    frame = _frame_of_labelled_tables()
    before = _FrameContents(frame)
    column = frame.table("household")[f"household_{column_type}"]
    _write_item(
        _COLUMN_ARRAYS[column_array](column),
        _COLUMN_TYPES[column_type][1],
    )

    before.assert_unchanged(frame)


def test_a_pandas_write_into_a_pandas_subclass_leaves_the_frame_unchanged() -> None:
    frame = _frame_of_labelled_tables()
    before = _FrameContents(frame)
    taken = frame.table("household")

    taken.loc[0, "household_float64"] = 99.0
    taken["household_Int64"] = 99

    assert taken.loc[0, "household_float64"] == 99.0
    before.assert_unchanged(frame)


#: Interval columns, with an interval to write over their first one. pandas
#: keeps an interval column's bounds in two arrays of their own, of numbers or
#: of dates, and has no view of such a column.
_INTERVAL_COLUMNS: dict[str, tuple[Callable[[], pd.Series], pd.Interval]] = {
    "numbers": (
        lambda: pd.Series(pd.arrays.IntervalArray.from_breaks([0, 1, 2, 3])),
        pd.Interval(5, 6),
    ),
    "dates": (
        lambda: pd.Series(
            pd.arrays.IntervalArray.from_breaks(pd.date_range("2023-01-01", periods=4))
        ),
        pd.Interval(pd.Timestamp("1999-01-01"), pd.Timestamp("1999-01-02")),
    ),
}


@pytest.mark.parametrize("column_array", tuple(_COLUMN_ARRAYS))
@pytest.mark.parametrize("bounds", tuple(_INTERVAL_COLUMNS))
@pytest.mark.parametrize("accessor", tuple(_ACCESSORS))
def test_an_item_write_into_a_taken_interval_column_leaves_the_frame_unchanged(
    accessor: str, bounds: str, column_array: str
) -> None:
    """Review round 2: an item write into an interval column's bounds reached
    every later table the frame returned."""

    build_column, replacement = _INTERVAL_COLUMNS[bounds]
    frame = _frame(build_column())
    stored_tables = {
        name: frame._tables[name].assign(**{f"{name}_interval": build_column()})
        for name in ("person", "household")
    }
    frame = frame.replace_tables(
        **stored_tables,
        jobs=frame._link_tables["jobs"].assign(jobs_interval=build_column()),
    )
    before = _FrameContents(frame)
    taken = _ACCESSORS[accessor](frame)
    column = (
        taken
        if isinstance(taken, pd.Series)
        else taken[next(name for name in taken if name.endswith("_interval"))]
    )

    _write_item(_COLUMN_ARRAYS[column_array](column), replacement)

    before.assert_unchanged(frame)


def _frame_with_labelled_persons() -> Frame:
    """The frame of ``_frame``, its persons labelled 5, 6 and 7, not 0, 1 and 2."""

    frame = _frame()
    labels = pd.Index([5, 6, 7], dtype="int64")
    return Frame(
        {
            "person": frame._tables["person"].set_axis(labels),
            "household": frame._tables["household"],
            "jobs": frame._link_tables["jobs"],
        },
        _SCHEMA,
        {"household": Weights(np.array([10.0, 20.0, 30.0]), WeightKind.DESIGN)},
    )


def _rename_index(series: pd.Series) -> None:
    series.index.name = "renamed"


def _write_index_item(series: pd.Series) -> None:
    _write_item(np.asarray(series.index), 999)


@pytest.mark.parametrize(
    "write", [_rename_index, _write_index_item], ids=["index_name", "index_item"]
)
@pytest.mark.parametrize("column", ["person_float64", "household_float64"])
def test_a_write_into_the_index_of_a_broadcast_column_leaves_the_frame_unchanged(
    column: str, write: Callable[[pd.Series], None]
) -> None:
    """Review round 3: ``Frame.broadcast`` returned its column over the stored
    person index."""

    frame = _frame_with_labelled_persons()
    before = _FrameContents(frame)

    write(frame.broadcast(column))

    before.assert_unchanged(frame)


def test_a_deep_copy_of_a_taken_table_can_be_written_into() -> None:
    frame = _frame()
    before = _FrameContents(frame)

    copied = frame.person.copy()
    copied.loc[0, "person_float64"] = 99.0
    copied["person_Int64"].array[0] = 99

    assert copied.loc[0, "person_float64"] == 99.0
    assert copied.loc[0, "person_Int64"] == 99
    before.assert_unchanged(frame)


@pytest.mark.parametrize("accumulation", ["cumsum", "cumprod", "cummax", "cummin"])
@pytest.mark.parametrize("column_type", ["Int64", "Float64"])
def test_a_cumulative_function_on_a_taken_nullable_column_is_refused(
    column_type: str, accumulation: str
) -> None:
    """pandas first writes a fill value under the column's missing entries.

    The column's memory refuses that write, so the values the frame stores
    behind those entries stay as they were. A copy of the column computes the
    result.
    """

    def column_with_gap() -> pd.Series:
        return pd.Series([1, None, 3], dtype=column_type, name="household_gap")

    frame = _frame().with_columns("household", household_gap=column_with_gap())
    stored_values = frame._tables["household"]["household_gap"].array._data.copy()
    before = _FrameContents(frame)
    taken = frame.table("household")["household_gap"]

    with pytest.raises(ValueError, match="read-only"):
        getattr(taken, accumulation)()

    before.assert_unchanged(frame)
    np.testing.assert_array_equal(
        frame._tables["household"]["household_gap"].array._data, stored_values
    )
    pd.testing.assert_series_equal(
        getattr(taken.copy(), accumulation)(),
        getattr(column_with_gap(), accumulation)(),
    )


def test_taking_tables_does_not_change_the_size_of_a_pickled_frame() -> None:
    frame = _frame()
    size_before = len(pickle.dumps(frame))

    for take in _ACCESSORS.values():
        take(frame)

    assert len(pickle.dumps(frame)) == size_before


def test_a_frame_pickled_again_after_unpickling_gives_the_same_bytes() -> None:
    """Its float64 columns and its weights share one dtype object.

    Unpickling gives them one new dtype object between them. ``Weights``
    rebuilt its vector with numpy's own float64 dtype object instead, so
    pickle wrote that dtype out a second time and a household batch file read
    back from its bytes pickled to other bytes (CI's engine-free shard 4).
    """

    pickled = pickle.dumps(_frame(), protocol=pickle.HIGHEST_PROTOCOL)
    unpickled = pickle.loads(pickled)
    for take in _ACCESSORS.values():
        take(unpickled)

    assert pickle.dumps(unpickled, protocol=pickle.HIGHEST_PROTOCOL) == pickled


@pytest.mark.parametrize("accessor", _TABLE_ACCESSORS)
def test_taken_columns_and_weights_keep_the_stored_dtype_object(accessor: str) -> None:
    """Before this change a frame returned its stored arrays themselves."""

    frame = pickle.loads(pickle.dumps(_frame()))
    taken = _ACCESSORS[accessor](frame)
    stored = {**frame._tables, **frame._link_tables}
    stored_table = next(
        table for table in stored.values() if table.columns.equals(taken.columns)
    )
    float64_column = next(name for name in taken if name.endswith("_float64"))
    stored_dtype = stored_table[float64_column].to_numpy().dtype
    assert stored_dtype is not np.dtype("float64")  # unpickled, not numpy's own

    assert taken[float64_column].to_numpy().dtype is stored_dtype
    assert frame.weights_for("household").values.dtype is stored_dtype


def test_an_unpickled_taken_table_refuses_a_write_until_it_is_copied() -> None:
    """NumPy restores a read-only array as read-only, and pandas then writes
    into it in place, because the reference that made it copy first is not
    pickled. The write raises; it never reaches a frame."""

    frame = _frame()
    unpickled = pickle.loads(pickle.dumps(frame.person, protocol=5))

    with pytest.raises(ValueError, match="read-only"):
        unpickled.loc[0, "person_float64"] = 99.0
    copied = unpickled.copy()
    copied.loc[0, "person_float64"] = 99.0

    assert copied.loc[0, "person_float64"] == 99.0
    assert frame.person.loc[0, "person_float64"] == 1.5


@pytest.mark.parametrize(
    "copy_frame",
    [
        lambda frame: pickle.loads(pickle.dumps(frame)),
        copy.deepcopy,
        copy.copy,
    ],
    ids=["pickle", "deepcopy", "copy"],
)
def test_a_copied_frame_returns_read_only_tables_of_its_own(
    copy_frame: Callable[[Frame], Frame],
) -> None:
    frame = _frame()
    for take in _ACCESSORS.values():
        take(frame)
    copied = copy_frame(frame)
    before = _FrameContents(copied)

    copied.person.loc[0, "person_float64"] = 99.0
    _write_item(copied.person["person_Int64"].array, 99)

    before.assert_unchanged(copied)
    before.assert_unchanged(frame)


# ----------------------------------------------------------------------
# Tables derived from a taken table
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "derive",
    [
        lambda taken: taken,
        copy_for_pandas_writes,
        lambda taken: taken.copy(deep=False),
        lambda taken: taken.rename(columns={"household_id": "renamed"}),
        lambda taken: taken.reset_index(drop=True),
        lambda taken: taken[["household_float64", "household_Int64"]],
        lambda taken: taken.drop(columns=["household_id"]),
        lambda taken: taken.assign(added=1.0),
        lambda taken: taken.loc[np.array([True, True, True])],
        lambda taken: pd.DataFrame(
            {name: taken[name] for name in ("household_float64", "household_Int64")}
        ),
    ],
    ids=[
        "taken",
        "copy_for_pandas_writes",
        "shallow_copy",
        "rename",
        "reset_index",
        "column_subset",
        "drop",
        "assign",
        "every_row",
        "from_columns",
    ],
)
def test_a_derived_table_can_be_written_into_after_the_frame_is_freed(
    derive: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    """pandas copies the column first, though no other object holds the memory."""

    frame = _frame()
    derived = derive(frame.table("household"))
    del frame
    gc.collect()

    derived.loc[0, "household_float64"] = 99.0
    derived.loc[0, "household_Int64"] = 99

    assert derived["household_float64"].tolist() == [99.0, 2.5, 3.5]
    assert derived["household_Int64"].tolist() == [99, 2, 3]


def test_a_write_into_the_table_a_frame_was_built_from_leaves_a_taken_table() -> None:
    """The caller may go on writing to a DataFrame it gave ``replace_tables``."""

    frame = _frame()
    replacement = frame.table("household").copy()
    taken = frame.replace_tables(household=replacement).table("household")
    del frame
    gc.collect()  # only ``replacement`` still holds its memory through pandas

    replacement.loc[0, "household_float64"] = 99.0
    replacement.loc[0, "household_Int64"] = 99

    assert taken["household_float64"].tolist() == [1.5, 2.5, 3.5]
    assert taken["household_Int64"].tolist() == [1, 2, 3]


# ----------------------------------------------------------------------
# Views that frames share
# ----------------------------------------------------------------------


def _without_links(frame: Frame) -> Frame:
    return Frame(
        frame._tables, EntitySchema(group_entities=("household",)), frame._weights
    )


@pytest.mark.parametrize(
    ("operation", "rebuilt"),
    [
        (_replaced_tables, {"household"}),
        (_added_column, {"person"}),
        (_added_weights, set()),
        (_placed_column, {"person", "household"}),
        (_selected_everyone, set()),
    ],
)
def test_a_derived_frame_keeps_the_views_of_unchanged_tables(
    operation: Callable[[Frame], Frame],
    rebuilt: set[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _frame()
    if operation is _selected_everyone:
        frame = _without_links(frame)
    names = (*frame.entities, *frame.links)

    def taken_tables(source: Frame) -> dict[str, pd.DataFrame]:
        return {
            **{name: source.table(name) for name in source.entities},
            **{name: source.link(name) for name in source.links},
        }

    taken_tables(frame)
    strata = frame.strata
    derived = operation(frame)
    built: list[pd.DataFrame] = []
    build_view = bundle_module.read_only_table

    def counted_view(table: pd.DataFrame, **options: Any) -> pd.DataFrame:
        built.append(table)
        return build_view(table, **options)

    def refused_view(_strata: pd.Series, **_options: Any) -> pd.Series:
        raise AssertionError("the strata are unchanged, so their view is kept")

    monkeypatch.setattr(bundle_module, "read_only_table", counted_view)
    monkeypatch.setattr(bundle_module, "read_only_strata", refused_view)

    taken = taken_tables(derived)

    assert len(built) == len(rebuilt)
    stored = {**derived._tables, **derived._link_tables}
    for name in names:
        pd.testing.assert_frame_equal(taken[name], stored[name])
    pd.testing.assert_series_equal(derived.strata, strata)


def _read_only_wrappers(array: np.ndarray) -> int:
    """How many ``ReadOnlyMemory`` objects lie between ``array`` and its memory."""

    wrappers = 0
    while True:
        base = array.base
        if isinstance(base, ReadOnlyMemory):
            wrappers += 1
            array = base._owner
        elif isinstance(base, np.ndarray):
            array = base
        else:
            return wrappers


#: The NumPy arrays behind a column of each type ``read_only_array`` views.
_VIEWED_ARRAYS: dict[str, Callable[[pd.Series], list[np.ndarray]]] = {
    "float64": lambda column: [column.to_numpy()],
    "Int64": lambda column: [column.array._data, column.array._mask],
    "boolean": lambda column: [column.array._data, column.array._mask],
    "category": lambda column: [column.array.codes],
}


@pytest.mark.parametrize("type_name", sorted(_VIEWED_ARRAYS))
def test_a_table_taken_and_stored_again_keeps_one_wrapper_over_its_memory(
    type_name: str,
) -> None:
    # pandas' shallow copy views each block again, so a table taken from a
    # frame and stored in the next one reaches its memory through a new view.
    # Viewing it read-only once more must not put a further ReadOnlyMemory in
    # front of the last one, or a chain of steps would grow without end.
    frame = _frame()
    for _ in range(20):
        frame = frame.replace_tables(
            household=copy_for_pandas_writes(frame.table("household"))
        )

    column = frame.table("household")[f"household_{type_name}"]

    for array in _VIEWED_ARRAYS[type_name](column):
        assert _read_only_wrappers(array) == 1


@pytest.mark.parametrize("type_name", sorted(_VIEWED_ARRAYS))
def test_memory_of_a_table_taken_and_stored_again_cannot_be_written(
    type_name: str,
) -> None:
    frame = _frame()
    for _ in range(3):
        frame = frame.replace_tables(
            household=copy_for_pandas_writes(frame.table("household"))
        )
    column = frame.table("household")[f"household_{type_name}"]

    for values in _VIEWED_ARRAYS[type_name](column):
        # Every array between the column and its ReadOnlyMemory refuses an
        # item write and being made writable, and so does the memory object.
        while isinstance(values, np.ndarray):
            with pytest.raises(ValueError):
                values.setflags(write=True)
            with pytest.raises(ValueError):
                values[0] = values[0]
            values = values.base
        assert isinstance(values, ReadOnlyMemory)
        with pytest.raises(ValueError):
            values[0] = 0
    frame.check_shared_columns()


def test_a_selection_that_drops_rows_builds_its_own_views() -> None:
    frame = _without_links(_frame())
    for name in frame.entities:
        frame.table(name)
    assert frame.strata.tolist() == ["default"] * 3

    selected = frame.select(np.array([True, False, True]))

    assert selected.person["person_id"].tolist() == [1, 3]
    assert selected.table("household")["household_id"].tolist() == [1, 3]
    assert len(selected.strata) == 2


def test_revalidate_drops_the_views() -> None:
    frame = _frame()
    for take in _ACCESSORS.values():
        take(frame)
    frame._tables["household"] = frame._tables["household"].assign(added=1.0)

    frame.revalidate()

    assert frame.table("household")["added"].tolist() == [1.0] * 3


# ----------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------


_WEIGHTS: dict[str, Callable[[Frame], Weights]] = {
    "weights_for": lambda frame: frame.weights_for("household"),
    "resolve_weights": lambda frame: frame.resolve_weights("household"),
    "resolve_inherited_weights": lambda frame: frame.resolve_weights("person"),
    "pickled": lambda frame: pickle.loads(pickle.dumps(frame.weights_for("household"))),
    "deep_copied": lambda frame: copy.deepcopy(frame.weights_for("household")),
}


@pytest.mark.parametrize("weights_source", tuple(_WEIGHTS))
def test_weight_values_refuse_every_write(weights_source: str) -> None:
    weights = _WEIGHTS[weights_source](_frame())

    with pytest.raises(ValueError):
        weights.values[0] = 99.0
    with pytest.raises(ValueError):
        weights.values.setflags(write=True)
    assert weights.values.base is not None, "the values own writable memory"
    with pytest.raises(ValueError):
        weights.values.base[0] = 99.0
    assert weights.values.tolist() == [10.0, 20.0, 30.0]
    assert weights.values.dtype == np.float64
    assert weights.values.ndim == 1


def _add_to_weights(frame: Frame) -> None:
    """``ufunc.at``, which NumPy lets write into read-only memory."""

    np.add.at(frame.weights_for("household").values, [0], 1.0)


@pytest.mark.parametrize(
    "operation", [_replaced_tables, _added_column, _added_weights, _placed_column]
)
def test_a_ufunc_write_into_weights_that_frames_share_is_found(
    operation: Callable[[Frame], Frame],
) -> None:
    frame = _frame()
    derived = operation(frame)
    assert derived.weights_for("household") is frame.weights_for("household")
    frame.check_shared_columns()
    derived.check_shared_columns()

    _add_to_weights(frame)

    for sharing in (frame, derived):
        with pytest.raises(SharedColumnChangedError) as raised:
            sharing.check_shared_columns()
        assert raised.value.changed_columns == (("weights", "household"),)


def _reweighted(frame: Frame) -> Frame:
    return frame.with_weights(
        "household",
        Weights(np.array([1.0, 1.0, 1.0]), WeightKind.CALIBRATED),
        mass=MassChange(factor=None, reason="test"),
    )


def _rebuilt_under_other_weights(frame: Frame) -> Frame:
    return frame.replace_tables(
        weights={"household": Weights(np.array([1.0, 1.0, 1.0]), WeightKind.DESIGN)}
    )


@pytest.mark.parametrize("replace", [_reweighted, _rebuilt_under_other_weights])
def test_replacing_a_weight_vector_that_a_ufunc_changed_is_refused(
    replace: Callable[[Frame], Frame],
) -> None:
    """The new frame no longer holds the vector, so no later check would see
    the write."""

    frame = _frame()
    frame.with_columns("person", added=np.array([1.0, 2.0, 3.0]))
    _add_to_weights(frame)

    with pytest.raises(SharedColumnChangedError) as raised:
        replace(frame)

    assert raised.value.changed_columns == (("weights", "household"),)
