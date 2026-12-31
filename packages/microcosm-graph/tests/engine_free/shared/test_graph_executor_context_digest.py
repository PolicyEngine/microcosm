"""What makes two kernel inputs digest alike, and what tells them apart.

The executor hashes each step's input with ``_context_digest`` before and after
the step's ``run``, and refuses the step when the two digests differ. Two
inputs digest alike only when every value, dtype, null, column name and column
position agrees: a column's dtype enters through its ``repr``, which names a
string column's storage and missing-value marker (a categorical dtype through
its ordered flag, its categories' dtype and every category), and a NumPy or
masked column's values enter as the bytes it stores, so NaN payloads, the sign
of zero, values under a null and bool bytes other than 0 and 1 all count. A
text column's values enter as the offsets and UTF-8 bytes the store writes for
it, and a ``StringDtype`` column's null mask (microcosm#2454).
Memory layout does not count: a strided column digests as its contiguous copy
does.
Invented columns only: no data file, no store and no engine.
"""

from __future__ import annotations

import hashlib
import itertools
import tracemalloc
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

import microcosm.graph.executor as graph_executor
from microcosm.frame import WeightKind, Weights
from microcosm.graph.decl import DTYPES, Node
from microcosm.graph.kernel import KernelContext
from microcosm.graph.population import dtype_for_token


def _context(
    person: pd.DataFrame,
    strata: pd.Series | None = None,
    weights: dict[str, Weights] | None = None,
) -> KernelContext:
    if strata is None:
        strata = pd.Series(
            ["all"] * len(person), index=person.index, dtype=object, name="stratum"
        )
    return KernelContext(
        node=Node("step", "step@1"),
        tables={"person": person},
        weights={} if weights is None else weights,
        strata=strata,
        params={},
        rng=np.random.default_rng(0),
    )


def _digest(
    person: pd.DataFrame,
    strata: pd.Series | None = None,
    weights: dict[str, Weights] | None = None,
) -> bytes:
    return graph_executor._context_digest(_context(person, strata, weights))


def _person(columns: dict[str, object]) -> pd.DataFrame:
    """A person table over the given columns, keeping their memory as given."""

    return pd.DataFrame(columns, copy=False)


def _column_digest(values: object) -> bytes:
    return _digest(_person({"value": values}))


# ----------------------------------------------------------------------
# Each of the eight dtype tokens a node may own
# ----------------------------------------------------------------------

#: Values of each token, with a null wherever the token has one.
TOKEN_VALUES: dict[str, list[object]] = {
    "bool": [True, False, True, False],
    "boolean": [True, False, None, True],
    "int32": [7, -1, 0, np.iinfo(np.int32).max],
    "int64": [7, -1, 0, np.iinfo(np.int64).max],
    "Int64": [7, -1, None, np.iinfo(np.int64).max],
    "float32": [0.5, -0.0, np.nan, 3.25],
    "float64": [0.5, -0.0, np.nan, 3.25],
    "string": ["a", "", None, "é\U0001f600"],
}
#: A first value that differs from ``TOKEN_VALUES``'s.
CHANGED_FIRST_VALUE: dict[str, object] = {
    "bool": False,
    "boolean": False,
    "int32": 8,
    "int64": 8,
    "Int64": 8,
    "float32": 0.75,
    "float64": 0.75,
    "string": "b",
}
NULLABLE_TOKENS = ("boolean", "Int64", "float32", "float64", "string")


def _token_column(token: str, values: list[object]) -> pd.Series:
    return pd.Series(values, dtype=dtype_for_token(token))


def test_the_cases_cover_every_dtype_token() -> None:
    assert set(TOKEN_VALUES) == set(CHANGED_FIRST_VALUE) == DTYPES
    assert set(NULLABLE_TOKENS) <= DTYPES


@pytest.mark.parametrize("token", sorted(DTYPES))
def test_each_dtype_token_digests_its_values(token: str) -> None:
    """Equal values in separate memory agree; one changed value differs."""

    values = TOKEN_VALUES[token]
    column = _token_column(token, values)
    equal = _token_column(token, list(values))
    changed = _token_column(token, [CHANGED_FIRST_VALUE[token], *values[1:]])
    assert _column_digest(column) == _column_digest(equal)
    assert _column_digest(column) != _column_digest(changed)


@pytest.mark.parametrize("token", NULLABLE_TOKENS)
def test_one_null_changes_the_digest(token: str) -> None:
    values = TOKEN_VALUES[token]
    column = _token_column(token, values)
    with_null = _token_column(token, [None, *values[1:]])
    assert with_null.isna().iloc[0] and not column.isna().iloc[0]
    assert _column_digest(column) != _column_digest(with_null)


@pytest.mark.parametrize(
    ("first", "second", "values"),
    [
        ("int32", "int64", [1, 2, 3]),
        ("Int64", "int64", [1, 2, 3]),
        ("boolean", "bool", [True, False, True]),
        ("float32", "float64", [0.5, 1.5, 2.5]),
    ],
)
def test_equal_values_of_two_dtypes_digest_differently(
    first: str, second: str, values: list[object]
) -> None:
    first_column = _token_column(first, values)
    second_column = _token_column(second, values)
    assert first_column.tolist() == second_column.tolist()
    assert _column_digest(first_column) != _column_digest(second_column)


# ----------------------------------------------------------------------
# String storage and missing-value marker
# ----------------------------------------------------------------------

STRING_DTYPES: dict[str, pd.StringDtype] = {
    "python storage, pd.NA": pd.StringDtype("python", na_value=pd.NA),
    "pyarrow storage, pd.NA": pd.StringDtype("pyarrow", na_value=pd.NA),
    "python storage, NaN": pd.StringDtype("python", na_value=np.nan),
    "pyarrow storage, NaN": pd.StringDtype("pyarrow", na_value=np.nan),
}


@pytest.mark.parametrize(
    "values", [["a", "b", "c"], ["a", None, "c"]], ids=["no-null", "one-null"]
)
def test_each_string_storage_and_missing_value_marker_digests_differently(
    values: list[object],
) -> None:
    """Equal strings in the four ``StringDtype`` combinations differ.

    ``str()`` of the dtype is ``string`` for both storages with ``pd.NA`` and
    ``str`` for both with NaN; its ``repr`` names storage and marker.
    """

    digests = {}
    for name, dtype in STRING_DTYPES.items():
        column = pd.Series(values, dtype=dtype)
        assert column.dtype == dtype, name
        digests[name] = _column_digest(column)
        assert digests[name] == _column_digest(pd.Series(list(values), dtype=dtype))
    assert len(set(digests.values())) == len(STRING_DTYPES), digests


# ----------------------------------------------------------------------
# Bytes that equal values hide
# ----------------------------------------------------------------------

MASKED_HIDDEN_VALUES: dict[
    str, Callable[[object], pd.api.extensions.ExtensionArray]
] = {
    "Int64": lambda hidden: pd.arrays.IntegerArray(
        np.array([1, hidden, 3], dtype=np.int64), np.array([False, True, False])
    ),
    "boolean": lambda hidden: pd.arrays.BooleanArray(
        np.array([True, hidden, False]), np.array([False, True, False])
    ),
    "Float64": lambda hidden: pd.arrays.FloatingArray(
        np.array([0.5, hidden, 2.5]), np.array([False, True, False])
    ),
}
HIDDEN_PAIRS: dict[str, tuple[object, object]] = {
    "Int64": (5, 6),
    "boolean": (True, False),
    "Float64": (1.5, 2.5),
}


@pytest.mark.parametrize("dtype", sorted(MASKED_HIDDEN_VALUES))
def test_a_value_hidden_under_a_null_changes_the_digest(dtype: str) -> None:
    first_hidden, second_hidden = HIDDEN_PAIRS[dtype]
    first = pd.Series(MASKED_HIDDEN_VALUES[dtype](first_hidden))
    second = pd.Series(MASKED_HIDDEN_VALUES[dtype](second_hidden))
    assert first.equals(second), "the two columns hold equal values"
    assert _column_digest(first) != _column_digest(second)


def test_a_bool_byte_of_two_digests_differently_from_one() -> None:
    ones = np.array([True, False, True])
    twos = ones.copy()
    twos.view(np.uint8)[0] = 2
    person_ones = _person({"value": ones})
    person_twos = _person({"value": twos})
    assert person_twos["value"].to_numpy().view(np.uint8)[0] == 2
    assert person_ones["value"].tolist() == person_twos["value"].tolist()
    assert _digest(person_ones) != _digest(person_twos)
    strata_ones = pd.Series(ones.copy(), name="stratum", copy=False)
    strata_twos = pd.Series(twos.copy(), name="stratum", copy=False)
    assert strata_twos.to_numpy().view(np.uint8)[0] == 2
    assert _digest(person_ones, strata_ones) != _digest(person_ones, strata_twos)


def test_nan_payload_bits_and_the_sign_of_zero_enter_the_digest() -> None:
    canonical = np.array([np.nan, 0.0])
    other_payload = np.array([0x7FF8000000ABCDEF, 0], dtype=np.uint64).view(np.float64)
    negative_zero = np.array([np.nan, -0.0])
    assert np.isnan(other_payload[0])
    digests = {
        _column_digest(canonical),
        _column_digest(other_payload),
        _column_digest(negative_zero),
    }
    assert len(digests) == 3


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_integer_extremes_enter_the_digest(dtype: str) -> None:
    info = np.iinfo(dtype)
    extremes = np.array([info.min, info.max, 0], dtype=dtype)
    near = np.array([info.min + 1, info.max, 0], dtype=dtype)
    assert _column_digest(extremes) == _column_digest(extremes.copy())
    assert _column_digest(extremes) != _column_digest(near)


def test_a_categorical_column_is_not_mistaken_for_its_codes() -> None:
    categorical = pd.Series(pd.Categorical(["a", "b", "a"]))
    codes = pd.Series(categorical.cat.codes.to_numpy())
    relabelled = pd.Series(pd.Categorical(["x", "y", "x"]))
    assert codes.tolist() == [0, 1, 0]
    digests = {
        _column_digest(categorical),
        _column_digest(codes),
        _column_digest(relabelled),
    }
    assert len(digests) == 3
    assert _column_digest(categorical) == _column_digest(
        pd.Series(pd.Categorical(["a", "b", "a"]))
    )


def test_a_categorical_digest_does_not_depend_on_pandas_display_options() -> None:
    """A categorical dtype's ``repr`` is display text; the digest is not.

    pandas wraps that text at ``display.width`` and leaves out categories past
    ``display.max_seq_items``. A kernel that sets either while it runs has
    written nothing into its input.
    """

    labels = [f"local_authority_{index:03d}" for index in range(8)]
    person = _person(
        {"value": pd.Series(pd.Categorical(labels[::-1], categories=labels))}
    )
    strata = pd.Series(
        pd.Categorical(labels, categories=labels), index=person.index, name="stratum"
    )
    before = _digest(person, strata)
    text_before = repr(strata.dtype)
    with pd.option_context("display.width", 200, "display.max_seq_items", 3):
        assert repr(strata.dtype) != text_before, "the options change the repr"
        during = _digest(person, strata)
    assert during == before


def test_categoricals_that_differ_in_an_unused_category_digest_differently() -> None:
    """Every category enters, including those the dtype's ``repr`` leaves out."""

    categories = [f"c{index}" for index in range(150)]
    renamed = [*categories[:120], "renamed", *categories[121:]]
    first = pd.Series(pd.Categorical(["c0", "c1"], categories=categories))
    second = pd.Series(pd.Categorical(["c0", "c1"], categories=renamed))
    assert repr(first.dtype) == repr(second.dtype), "the repr leaves c120 out"
    assert _column_digest(first) != _column_digest(second)


def test_a_categorical_dtype_enters_with_its_ordered_flag_and_categories_dtype() -> (
    None
):
    """Equal codes and category values, told apart by the dtype's other parts."""

    values = ["x", "y", "x"]
    unordered = pd.Series(pd.Categorical(values, categories=["x", "y"]))
    ordered = pd.Series(pd.Categorical(values, categories=["x", "y"], ordered=True))
    assert _column_digest(unordered) != _column_digest(ordered)
    nullable_categories = pd.Series(
        pd.Categorical([1, 2, 1], categories=pd.Index([1, 2], dtype="Int64"))
    )
    numpy_categories = pd.Series(
        pd.Categorical([1, 2, 1], categories=pd.Index([1, 2], dtype="int64"))
    )
    assert (
        nullable_categories.cat.categories.to_numpy().tolist()
        == numpy_categories.cat.categories.to_numpy().tolist()
    )
    assert _column_digest(nullable_categories) != _column_digest(numpy_categories)


# ----------------------------------------------------------------------
# Names and positions
# ----------------------------------------------------------------------


def test_the_column_order_and_each_column_name_enter_the_digest() -> None:
    first = np.array([1.0, 2.0])
    second = np.array([3.0, 4.0])
    base = _digest(_person({"a": first, "b": second}))
    assert base == _digest(_person({"a": first.copy(), "b": second.copy()}))
    assert base != _digest(_person({"b": second, "a": first}))
    assert base != _digest(_person({"a": first, "c": second}))
    # A name is written with its length, so where one name ends and the next
    # begins cannot move between two tables of equal columns.
    assert _digest(_person({"ab": first, "c": first})) != _digest(
        _person({"a": first, "bc": first})
    )


def test_the_row_index_enters_the_digest() -> None:
    values = np.array([1.0, 2.0, 3.0])
    person = _person({"value": values})
    relabelled = person.set_axis(pd.Index([1, 2, 3]), axis=0)
    assert _digest(person) != _digest(relabelled)


# ----------------------------------------------------------------------
# Memory layout
# ----------------------------------------------------------------------

LAYOUT_DTYPES = (
    "bool",
    "int32",
    "int64",
    "float32",
    "float64",
    "datetime64[ns]",
    "timedelta64[ns]",
)


@pytest.mark.parametrize("dtype", LAYOUT_DTYPES)
def test_a_strided_column_digests_as_its_contiguous_copy(dtype: str) -> None:
    """A 2-D block hands out each column as a strided view of its memory."""

    matrix = (np.arange(12, dtype=np.int64).reshape(4, 3) % 5).astype(dtype)
    strided = pd.DataFrame(matrix, columns=["a", "b", "c"], copy=False)
    contiguous = _person(
        {
            name: np.ascontiguousarray(matrix[:, position])
            for position, name in enumerate(("a", "b", "c"))
        }
    )
    assert not strided["a"].to_numpy(copy=False).flags.c_contiguous
    assert contiguous["a"].to_numpy(copy=False).flags.c_contiguous
    assert strided["a"].dtype == contiguous["a"].dtype == np.dtype(dtype)
    assert _digest(strided) == _digest(contiguous)
    changed = contiguous.copy()
    changed["a"] = np.ascontiguousarray(matrix[::-1, 0])
    assert _digest(strided) != _digest(changed)


@pytest.mark.parametrize("dtype", ["Int64", "boolean"])
def test_a_strided_masked_column_digests_as_its_contiguous_copy(dtype: str) -> None:
    if dtype == "Int64":
        data = np.array([1, 9, 0, 9, 1, 9], dtype=np.int64)
        make = pd.arrays.IntegerArray
    else:
        data = np.array([True, True, False, True, True, True])
        make = pd.arrays.BooleanArray
    mask = np.array([False, True, True, True, False, True])
    strided = pd.Series(make(data[::2], mask[::2]), copy=False)
    contiguous = pd.Series(
        make(np.ascontiguousarray(data[::2]), np.ascontiguousarray(mask[::2]))
    )
    assert not strided.array._data.flags.c_contiguous
    assert contiguous.array._data.flags.c_contiguous
    assert _column_digest(strided) == _column_digest(contiguous)


def test_a_strided_column_longer_than_one_piece_digests_as_its_copy() -> None:
    """Pieces join without a gap or an overlap at their boundaries."""

    values = np.random.default_rng(20261230).random(2 * (2**21 + 5)) < 0.5
    strided = pd.Series(values[::2], copy=False)
    assert not strided.to_numpy(copy=False).flags.c_contiguous
    contiguous = pd.Series(np.ascontiguousarray(values[::2]), copy=False)
    assert _column_digest(strided) == _column_digest(contiguous)
    flipped = np.ascontiguousarray(values[::2])
    flipped[2**20] = not flipped[2**20]
    assert _column_digest(strided) != _column_digest(pd.Series(flipped, copy=False))


def test_strided_weights_digest_as_their_contiguous_copy() -> None:
    person = _person({"value": np.array([1.0, 2.0, 3.0])})
    values = np.array([1.0, 0.0, 2.0, 0.0, 3.0, 0.0])
    strided = {"person": Weights(values[::2], WeightKind.DESIGN)}
    contiguous = {
        "person": Weights(np.ascontiguousarray(values[::2]), WeightKind.DESIGN)
    }
    changed = {"person": Weights(np.array([1.0, 2.0, 4.0]), WeightKind.DESIGN)}
    assert _digest(person, weights=strided) == _digest(person, weights=contiguous)
    assert _digest(person, weights=strided) != _digest(person, weights=changed)


def _peak_bytes_allocated(function: Callable[[], object]) -> int:
    """The most memory ``function`` held at once, beyond what it started with."""

    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        function()
        return tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not already_tracing:
            tracemalloc.stop()


def test_hashing_a_column_holds_at_most_one_piece_of_its_memory() -> None:
    """A contiguous column is hashed in place, a strided one a piece at a time.

    The column is 16 MiB; one piece of 2**20 float64 values is 8 MiB.
    """

    values = np.arange(2 * 2**21, dtype=np.float64)
    contiguous = pd.Series(values[: 2**21], copy=False)
    strided = pd.Series(values[::2], copy=False)
    assert contiguous.to_numpy(copy=False).flags.c_contiguous
    assert not strided.to_numpy(copy=False).flags.c_contiguous

    def hash_column(series: pd.Series) -> None:
        graph_executor._update_series(hashlib.sha256(), series)

    assert _peak_bytes_allocated(lambda: hash_column(contiguous)) < 2**20
    assert _peak_bytes_allocated(lambda: hash_column(strided)) < 8 * 2**20 + 2**20


# ----------------------------------------------------------------------
# Object strata
# ----------------------------------------------------------------------


def _labels(*labels: str) -> np.ndarray:
    """Object labels built afresh, so no two calls share a string object."""

    return np.array(["".join(list(label)) for label in labels], dtype=object)


def test_object_strata_digest_their_labels_and_index() -> None:
    person = _person({"value": np.array([1.0, 2.0, 3.0])})
    strata = pd.Series(_labels("north", "south", "north"), name="stratum", dtype=object)
    equal = pd.Series(_labels("north", "south", "north"), name="stratum", dtype=object)
    assert strata.to_numpy()[0] is not equal.to_numpy()[0]
    changed = pd.Series(
        _labels("north", "south", "south"), name="stratum", dtype=object
    )
    relabelled = strata.set_axis(pd.Index([1, 2, 3]), axis=0)
    assert strata.dtype == object
    assert _digest(person, strata) == _digest(person, equal)
    assert _digest(person, strata) != _digest(person, changed)
    assert _digest(person, strata) != _digest(person, relabelled)


# ----------------------------------------------------------------------
# Text columns, as offsets and UTF-8 bytes (microcosm#2454)
# ----------------------------------------------------------------------


class _Recorder:
    """A digest-shaped sink that keeps every byte it is given."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def update(self, data: bytes | memoryview) -> None:
        self.parts.append(bytes(data))


def _written_by_update_series(series: pd.Series) -> bytes:
    recorder = _Recorder()
    graph_executor._update_series(recorder, series)
    return b"".join(recorder.parts)


def _expected_text_bytes(series: pd.Series) -> bytes:
    """What ``_update_series`` adds for a text column, built one value at a time.

    The dtype's ``repr`` after its length, the column's length, the marker
    byte 1, the int64 end offsets from 0, every value's bytes and, for a
    ``StringDtype`` column, one byte per value that is 1 where the value is
    missing. A missing value has no bytes. An object column's values each
    start with the string tag byte 7, as the store's ``object-scalars-v1``
    files have them, and the column has no null mask.
    """

    dtype_text = repr(series.dtype).encode("utf-8")
    written = [len(dtype_text).to_bytes(8, "little"), dtype_text]
    written.append(len(series).to_bytes(8, "little"))
    written.append(b"\x01")
    values = series.to_numpy(dtype=object)
    if isinstance(series.dtype, pd.StringDtype):
        nulls = [bool(pd.isna(value)) for value in values]
        chunks = [
            b"" if missing else value.encode("utf-8")
            for value, missing in zip(values, nulls, strict=True)
        ]
    else:
        nulls = None
        chunks = [b"\x07" + value.encode("utf-8") for value in values]
    ends = itertools.accumulate(map(len, chunks), initial=0)
    written.append(b"".join(end.to_bytes(8, "little") for end in ends))
    written.append(b"".join(chunks))
    if nulls is not None:
        written.append(bytes(nulls))
    return b"".join(written)


TEXT_VALUES = ["alpha", "", None, "é中\U0001f600", "beta"]


@pytest.mark.parametrize("dtype_name", [*STRING_DTYPES, "object"])
def test_a_text_column_adds_its_offsets_bytes_and_nulls(dtype_name: str) -> None:
    """The column can be read back from what it adds, whatever its form."""

    if dtype_name == "object":
        strings = [value for value in TEXT_VALUES if value is not None]
        series = pd.Series(strings, dtype=object)
        assert series.dtype == object
    else:
        series = pd.Series(TEXT_VALUES, dtype=STRING_DTYPES[dtype_name])

    assert _written_by_update_series(series) == _expected_text_bytes(series)
    assert _written_by_update_series(series.iloc[::2]) == _expected_text_bytes(
        series.iloc[::2]
    )
    assert _written_by_update_series(series.iloc[:0]) == _expected_text_bytes(
        series.iloc[:0]
    )


def test_an_object_column_holding_other_than_strings_adds_each_value() -> None:
    """One value that is not a string sends the column to ``_update_scalar``."""

    series = pd.Series(["alpha", 3, "beta"], dtype=object)
    recorder = _Recorder()
    graph_executor._update_array(recorder, series.to_numpy(dtype=object))
    dtype_text = repr(series.dtype).encode("utf-8")
    expected = (
        len(dtype_text).to_bytes(8, "little")
        + dtype_text
        + len(series).to_bytes(8, "little")
        + b"".join(recorder.parts)
    )

    assert _written_by_update_series(series) == expected
