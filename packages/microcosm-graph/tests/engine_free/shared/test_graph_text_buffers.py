"""Text columns in the content store, ``storage_equal`` and the input check.

The store writes a ``StringDtype`` column as ``utf8-offsets-v1`` files (UTF-8
bytes, int64 offsets and a null mask) and an object column as
``object-scalars-v1`` files (each value a tag byte and its bytes, and int64
offsets). Each was built one value at a time. These tests hold reference
copies of those per-value writers, and of the per-value parts
``storage_equal`` compared, as ``main`` had them at ``d123fa4e4``, and check
that the store's files are the same bytes, that it reads its old files, and
that ``storage_equal`` gives the same answers. They also check that no text
column goes through a per-value loop any more. Invented columns only.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import struct
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import microcosm.graph.executor as graph_executor
import microcosm.graph.population as graph_population
import microcosm.graph.store as graph_store
from microcosm.graph.population import dtype_for_token, storage_equal
from microcosm.graph.store import StoreCorrupt

STRING_DTYPES: dict[str, pd.StringDtype] = {
    "python, pd.NA": pd.StringDtype(storage="python", na_value=pd.NA),
    "python, NaN": pd.StringDtype(storage="python", na_value=np.nan),
    "pyarrow, pd.NA": pd.StringDtype(storage="pyarrow", na_value=pd.NA),
    # pandas 3's default ``str`` dtype.
    "pyarrow, NaN": pd.StringDtype(storage="pyarrow", na_value=np.nan),
}

#: Text with nulls, empty strings, non-ASCII text and an embedded NUL.
TEXT_CASES: dict[str, list[str | None]] = {
    "mixed": ["alpha", "", None, "é中😀", "nul\0inside", "alpha", None, "z"],
    "no nulls": ["alpha", "beta", "é", ""],
    "only nulls": [None, None, None],
    "only empty strings": ["", "", ""],
    "one value": ["solo"],
    "no values": [],
    "a long value": ["x" * 70_000, None, "é" * 9_000],
}


class _Label(str):
    """A ``str`` subclass, which the conversion without a loop refuses."""


class _EncodingLabel(str):
    """A ``str`` subclass with its own ``encode``, whose ``__str__`` raises."""

    def encode(self, encoding: str = "utf-8", errors: str = "strict") -> bytes:
        return b"<" + str.encode(self, encoding, errors) + b">"

    def __str__(self) -> str:
        raise AssertionError("_EncodingLabel.__str__ was called")


class _BufferLabel(str):
    """A ``str`` subclass whose ``encode`` gives an array of 16-bit items."""

    def encode(self, encoding: str = "utf-8", errors: str = "strict") -> np.ndarray:
        text = str.encode(self, encoding, errors)
        return np.frombuffer(text.ljust(4, b"_"), dtype=np.int16)


class _ListLabel(str):
    """A ``str`` subclass whose ``encode`` gives a list of byte values."""

    def encode(self, encoding: str = "utf-8", errors: str = "strict") -> list[int]:
        return list(str.encode(self, encoding, errors))


class _RaisingEqualityType(type):
    """A metaclass whose classes hash like ``str`` and refuse ``==``."""

    def __eq__(cls, other: object) -> bool:
        raise ValueError("no comparison")

    def __hash__(cls) -> int:
        return hash(str)


class _RaisingEqualityLabel(str, metaclass=_RaisingEqualityType):
    """A ``str`` subclass of that metaclass."""


#: Object columns: strings alone, and the per-value encoding's other values.
OBJECT_CASES: dict[str, list[object]] = {
    "str": ["alpha", "", "é中😀", "nul\0inside", "alpha"],
    "numpy.str_": [np.str_("alpha"), np.str_(""), np.str_("é中😀")],
    "str and numpy.str_": ["alpha", np.str_("beta"), "é"],
    "a str subclass": [_Label("alpha"), "beta", _Label("é")],
    "str with None": ["alpha", None, "beta"],
    "mixed values": ["a", 1, None, b"x", 2.5, True, pd.NA, pd.NaT, -(2**70)],
    "no values": [],
}


def _string_column(case: str, dtype_name: str) -> pd.Series:
    return pd.Series(TEXT_CASES[case], dtype=STRING_DTYPES[dtype_name])


def _object_column(case: str) -> pd.Series:
    values = np.empty(len(OBJECT_CASES[case]), dtype=object)
    values[:] = OBJECT_CASES[case]
    return pd.Series(values, dtype=object, copy=False)


# ----------------------------------------------------------------------
# Reference copies of the per-value writers and parts, from main at d123fa4e4
# ----------------------------------------------------------------------


def _reference_offsets(chunks: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """``store._encode_offsets``."""

    offsets = np.empty(len(chunks) + 1, dtype=np.int64)
    offsets[0] = 0
    payload = bytearray()
    for index, chunk in enumerate(chunks):
        payload.extend(chunk)
        offsets[index + 1] = len(payload)
    return offsets, np.frombuffer(bytes(payload), dtype=np.uint8).copy()


def _reference_object_scalar(value: object) -> bytes:
    """``store._encode_object_scalar``."""

    if value is None:
        return bytes([0])
    if value is pd.NA:
        return bytes([1])
    if value is pd.NaT:
        return bytes([2])
    if isinstance(value, (bool, np.bool_)):
        return bytes([4 if bool(value) else 3])
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise TypeError("numpy datetime64 or timedelta64 leaf")
    if isinstance(value, (int, np.integer)):
        return bytes([5]) + str(int(value)).encode("ascii")
    if isinstance(value, (float, np.floating)):
        return bytes([6]) + struct.pack("<d", float(value))
    if isinstance(value, str):
        return bytes([7]) + value.encode("utf-8")
    if isinstance(value, (bytes, np.bytes_)):
        return bytes([8]) + bytes(value)
    raise TypeError(f"unsupported leaf {type(value).__name__}")


def _npy(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def _reference_files(series: pd.Series) -> dict[str, bytes]:
    """The files ``store._write_series`` wrote for a text or object column."""

    if isinstance(series.dtype, pd.StringDtype):
        mask = series.isna().to_numpy(dtype=np.bool_, copy=False)
        chunks: list[bytes] = []
        for missing, value in zip(mask, series.astype(object), strict=True):
            chunks.append(b"" if missing else value.encode("utf-8"))
        offsets, payload = _reference_offsets(chunks)
        return {
            "mask.npy": _npy(mask),
            "offsets.npy": _npy(offsets),
            "values.npy": _npy(payload),
        }
    chunks = [_reference_object_scalar(value) for value in series.to_numpy(object)]
    offsets, payload = _reference_offsets(chunks)
    return {"offsets.npy": _npy(offsets), "values.npy": _npy(payload)}


def _reference_parts(series: pd.Series) -> tuple[bytes, bytes]:
    """What ``population._storage_parts`` gave a text or object column."""

    nulls = series.isna().to_numpy(dtype=np.bool_, copy=False)
    payload = bytearray()
    if isinstance(series.dtype, pd.StringDtype):
        for value, is_null in zip(
            series.to_numpy(dtype=object, copy=False), nulls, strict=True
        ):
            if is_null:
                payload.extend((0).to_bytes(8, "little"))
            else:
                encoded = str(value).encode("utf-8")
                payload.extend((len(encoded) + 1).to_bytes(8, "little"))
                payload.extend(encoded)
    else:
        for value in series.to_numpy(copy=False):
            body = _reference_object_scalar(value)
            payload.extend(len(body).to_bytes(8, "little"))
            payload.extend(body)
    return bytes(payload), np.ascontiguousarray(nulls).tobytes()


# ----------------------------------------------------------------------
# The store's files
# ----------------------------------------------------------------------


def _write(folder: Path, series: pd.Series) -> dict:
    """Write ``series``'s files as the store does; its spec.

    The store keeps each payload file once, named by its SHA-256, under its
    root's ``payloads/``. Its writer publishes them to a store beside
    ``folder``, and each is copied into ``folder`` under its payload name, so
    a test compares files, and writes its own beside them, by name.
    """

    store_root = folder.with_name(f"{folder.name}-store")
    staging = store_root / "tmp" / uuid.uuid4().hex
    staging.mkdir(parents=True)
    writer = graph_store._StagedPayloads(
        staging, store_root=store_root, checked_digests=set()
    )
    spec = graph_store._write_series(writer, "", series)
    staging.rmdir()
    folder.mkdir(parents=True, exist_ok=True)
    for name, record in writer.table().items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            graph_store._payload_file(store_root, str(record["sha256"])), target
        )
    return spec


def _stored_files(series: pd.Series, folder: Path) -> tuple[dict[str, bytes], dict]:
    folder.mkdir(parents=True)
    spec = _write(folder, series)
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir())}, spec


def _read(folder: Path, spec: dict) -> pd.Series:
    """Read the column in ``folder`` as the store does, each file once.

    The payload table records the SHA-256 and size of every file in
    ``folder``, so files a test wrote itself are read as well.
    """

    table = {
        path.name: {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size,
        }
        for path in sorted(folder.iterdir())
        if path.is_file()
    }
    # The reader finds each payload under its store's payloads/, by SHA-256.
    store_root = folder.with_name(f"{folder.name}-read-store")
    object_folder = store_root / "objects" / "00" / ("0" * 64)
    object_folder.mkdir(parents=True, exist_ok=True)
    for name, record in table.items():
        target = graph_store._payload_file(store_root, str(record["sha256"]))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / name, target)
    reader = graph_store._RecordedPayloads(object_folder, {"payloads": table})
    return graph_store._read_series(reader, "", spec, label="column")


def _assert_same_column(restored: pd.Series, expected: pd.Series) -> None:
    """Same dtype and values, with the dtype's own marker at each null."""

    assert restored.dtype == expected.dtype
    assert restored.equals(expected)
    nulls = expected.isna().to_numpy(dtype=np.bool_)
    np.testing.assert_array_equal(restored.isna().to_numpy(dtype=np.bool_), nulls)
    for position in np.flatnonzero(nulls):
        value = restored.iloc[position]
        if isinstance(expected.dtype, pd.StringDtype):
            marker = expected.dtype.na_value
            if marker is pd.NA:
                assert value is pd.NA
            else:
                assert isinstance(value, float) and np.isnan(value)
        else:
            assert value is expected.iloc[position] or (
                value is None and expected.iloc[position] is None
            )
    if expected.dtype == np.dtype(object):
        assert [type(value) for value in restored] == [
            str if isinstance(value, str) else type(value) for value in expected
        ]


@pytest.mark.parametrize("dtype_name", list(STRING_DTYPES))
@pytest.mark.parametrize("case", list(TEXT_CASES))
def test_a_string_column_is_stored_as_the_per_value_writer_stored_it(
    tmp_path: Path, case: str, dtype_name: str
) -> None:
    series = _string_column(case, dtype_name)

    files, spec = _stored_files(series, tmp_path / "column")

    assert files == _reference_files(series)
    assert spec["encoding"] == "utf8-offsets-v1"
    _assert_same_column(_read(tmp_path / "column", spec), series)


@pytest.mark.parametrize("case", list(OBJECT_CASES))
def test_an_object_column_is_stored_as_the_per_value_writer_stored_it(
    tmp_path: Path, case: str
) -> None:
    series = _object_column(case)

    files, spec = _stored_files(series, tmp_path / "column")

    assert files == _reference_files(series)
    assert spec["encoding"] == "object-scalars-v1"
    _assert_same_column(_read(tmp_path / "column", spec), series)


def _write_reference_files(series: pd.Series, folder: Path) -> None:
    folder.mkdir(parents=True)
    for name, content in _reference_files(series).items():
        (folder / name).write_bytes(content)


@pytest.mark.parametrize("dtype_name", list(STRING_DTYPES))
@pytest.mark.parametrize("case", list(TEXT_CASES))
def test_the_store_reads_a_string_column_the_per_value_writer_wrote(
    tmp_path: Path, case: str, dtype_name: str
) -> None:
    series = _string_column(case, dtype_name)
    spec = _write(tmp_path / "spec", series)
    _write_reference_files(series, tmp_path / "column")

    _assert_same_column(_read(tmp_path / "column", spec), series)


@pytest.mark.parametrize("case", list(OBJECT_CASES))
def test_the_store_reads_an_object_column_the_per_value_writer_wrote(
    tmp_path: Path, case: str
) -> None:
    series = _object_column(case)
    spec = _write(tmp_path / "spec", series)
    _write_reference_files(series, tmp_path / "column")

    _assert_same_column(_read(tmp_path / "column", spec), series)


def test_a_str_subclass_is_stored_as_the_text_it_holds(tmp_path: Path) -> None:
    """A python-storage column can hold a ``str`` subclass, which pandas keeps.

    Its bytes are the UTF-8 of its text, as ``str.encode`` gives them, the
    bytes the per-value writer wrote for every subclass that keeps
    ``str.encode``.
    """

    dtype = STRING_DTYPES["python, pd.NA"]
    series = pd.Series([_Label("alpha"), None, np.str_("é")], dtype=dtype)
    plain = pd.Series(["alpha", None, "é"], dtype=dtype)
    assert type(series.to_numpy(dtype=object)[0]) is _Label

    files, _spec = _stored_files(series, tmp_path / "column")

    assert files == _reference_files(plain)


@pytest.mark.parametrize("dtype_name", ["python, pd.NA", "python, NaN"])
def test_a_str_subclass_s_own_encode_gives_its_stored_bytes(
    tmp_path: Path, dtype_name: str
) -> None:
    """The per-value writer called each value's own ``encode``; so does the store.

    ``storage_equal`` reads each value's text, as it did through
    ``str(value)``, so the column compares like the same text in plain
    ``str`` values, not like the text the store wrote. The input check hashes
    the bytes the store writes, so swapping a value for a subclass that
    writes other bytes changes the digest. Nothing calls the value's
    ``__str__``.
    """

    dtype = STRING_DTYPES[dtype_name]
    series = pd.Series([_EncodingLabel("alpha"), None, "beta"], dtype=dtype)
    plain_text = pd.Series(["alpha", None, "beta"], dtype=dtype)
    stored_text = pd.Series(["<alpha>", None, "beta"], dtype=dtype)
    assert type(series.to_numpy(dtype=object)[0]) is _EncodingLabel

    files, spec = _stored_files(series, tmp_path / "column")

    assert files == _reference_files(series)
    _assert_same_column(_read(tmp_path / "column", spec), stored_text)
    assert storage_equal(series, plain_text)
    assert not storage_equal(series, stored_text)
    assert _series_digest(series) == _series_digest(stored_text)
    assert _series_digest(series) != _series_digest(plain_text)


@pytest.mark.parametrize("label", [_BufferLabel, _ListLabel])
def test_a_str_subclass_whose_encode_gives_other_than_bytes_is_stored_as_before(
    tmp_path: Path, label: type[str]
) -> None:
    """The per-value writer added the bytes ``bytearray.extend`` takes from it.

    An array's bytes are all its items' bytes, not one per item, and a list
    of ints gives one byte per int. The store reads the files back.
    """

    series = pd.Series([label("ab"), None, "c"], dtype=STRING_DTYPES["python, pd.NA"])

    files, spec = _stored_files(series, tmp_path / "column")

    assert files == _reference_files(series)
    _read(tmp_path / "column", spec)


def test_a_str_subclass_whose_type_refuses_comparison_is_stored_as_before(
    tmp_path: Path,
) -> None:
    """A batch's types are looked at without the comparison raising."""

    series = pd.Series(["b", "x"], dtype=STRING_DTYPES["python, pd.NA"])
    series[1] = _RaisingEqualityLabel("a")
    assert type(series.to_numpy(dtype=object)[1]) is _RaisingEqualityLabel

    files, _spec = _stored_files(series, tmp_path / "column")

    assert files == _reference_files(series)


#: pyarrow-backed columns whose Arrow memory is not one array from offset 0.
ARROW_LAYOUTS = (
    "several chunks",
    "a slice across chunks",
    "a sliced array",
    "bytes under a missing value",
)


def _arrow_layout(layout: str, dtype: pd.StringDtype) -> pd.Series:
    if layout in ("several chunks", "a slice across chunks"):
        chunked = pa.chunked_array(
            [pa.array(["ab", None, "é中"]), pa.array(["", "xyz", None])]
        )
        series = pd.Series(pd.array(chunked, dtype=dtype))
        return series if layout == "several chunks" else series.iloc[1:5]
    if layout == "a sliced array":
        array = pa.array(["skip", "ab", None, "é", "skip"], type=pa.large_string())
        return pd.Series(pd.array(array.slice(1, 3), dtype=dtype))
    hidden = pa.LargeStringArray.from_buffers(
        3,
        pa.py_buffer(np.asarray([0, 2, 5, 6], dtype=np.int64)),
        pa.py_buffer(b"abHIDc"),
        pa.py_buffer(np.packbits(np.asarray([True, False, True]), bitorder="little")),
        1,
    )
    return pd.Series(pd.array(hidden, dtype=dtype))


@pytest.mark.parametrize("dtype_name", ["pyarrow, pd.NA", "pyarrow, NaN"])
@pytest.mark.parametrize("layout", ARROW_LAYOUTS)
def test_a_pyarrow_column_s_memory_layout_leaves_its_bytes_alone(
    tmp_path: Path, layout: str, dtype_name: str
) -> None:
    """Chunks, an array offset and bytes under a null change no stored byte.

    The column also compares and hashes as the same values built afresh.
    """

    dtype = STRING_DTYPES[dtype_name]
    series = _arrow_layout(layout, dtype)
    afresh = pd.Series(series.tolist(), dtype=dtype)

    files, spec = _stored_files(series, tmp_path / "column")

    assert files == _reference_files(series)
    _assert_same_column(_read(tmp_path / "column", spec), afresh)
    assert storage_equal(series.reset_index(drop=True), afresh)
    assert _series_digest(series.reset_index(drop=True)) == _series_digest(afresh)


@pytest.mark.parametrize("dtype_name", ["pyarrow, pd.NA", "pyarrow, NaN"])
def test_string_buffers_lend_no_writable_view_of_a_column_s_memory(
    dtype_name: str,
) -> None:
    """A pyarrow column's bytes come back as a view that refuses writes."""

    from microcosm.graph import text_buffers

    series = pd.Series(["abc", "de"], dtype=STRING_DTYPES[dtype_name])

    _offsets, payload, _nulls = text_buffers.string_buffers(series)

    with pytest.raises(ValueError, match="read-only"):
        payload[0] = ord("X")
    assert series.tolist() == ["abc", "de"]


# ----------------------------------------------------------------------
# What the reader refuses
# ----------------------------------------------------------------------


def _write_utf8_files(
    folder: Path, offsets: list[int], payload: bytes, mask: list[bool]
) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(folder / "values.npy", np.frombuffer(payload, dtype=np.uint8))
    np.save(folder / "mask.npy", np.asarray(mask, dtype=np.bool_))
    return {
        "length": len(mask),
        "pandas_dtype": "string",
        "encoding": "utf8-offsets-v1",
        "string_storage": "python",
        "string_na_marker": "pd_na",
    }


def test_the_store_refuses_bytes_under_a_null(tmp_path: Path) -> None:
    spec = _write_utf8_files(tmp_path, [0, 1, 3, 3], b"abc", [False, True, False])

    with pytest.raises(StoreCorrupt, match="missing value 1 carries bytes"):
        _read(tmp_path, spec)


def test_the_store_refuses_invalid_utf8(tmp_path: Path) -> None:
    spec = _write_utf8_files(tmp_path, [0, 1, 3], b"a\xff\xfe", [False, False])

    with pytest.raises(StoreCorrupt, match="not valid UTF-8"):
        _read(tmp_path, spec)


def test_the_store_names_an_object_value_that_is_not_utf8(tmp_path: Path) -> None:
    """The per-value loop names the value, from the arrays as they were read."""

    np.save(tmp_path / "offsets.npy", np.asarray([0, 2, 5], dtype=np.int64))
    np.save(
        tmp_path / "values.npy", np.frombuffer(b"\x07a\x07\xff\xfe", dtype=np.uint8)
    )
    spec = {"length": 2, "pandas_dtype": "object", "encoding": "object-scalars-v1"}

    with pytest.raises(StoreCorrupt, match=r"Stored object scalar column\[1\]"):
        _read(tmp_path, spec)


def test_a_column_whose_ids_are_strings_of_object_dtype_loads(
    tmp_path: Path,
) -> None:
    """``load_column`` hashes the id files' bytes as it read them, after
    decoding the ids from those bytes, so decoding must leave them as read.

    pandas' string inference is off, as in pandas 2, so the store writes the
    ids as an object column; with it on, ``_write_index`` writes them as a
    ``str`` column, which ``load_column`` refuses on ``main`` as well.
    """

    store = graph_store.ContentStore(tmp_path / "store")
    ids = pd.Index(["p0", "p1", "é中😀"], dtype=object, name="person_id")
    series = pd.Series([1.5, 2.5, 3.5], index=ids)
    key = hashlib.sha256(b"object ids").hexdigest()
    with pd.option_context("future.infer_string", False):
        store.put_column(key, series, declared_dtype="float64")
        encoding = store.metadata(key)["ids"]["series"]["encoding"]
        assert encoding == "object-scalars-v1"

        loaded = store.load_column(key, declared_dtype="float64", entity_ids=ids)

    assert loaded.index.identical(ids)
    assert loaded.equals(series)


@pytest.mark.parametrize("dtype_name", list(STRING_DTYPES))
def test_strings_from_buffers_refuses_bytes_under_a_null(dtype_name: str) -> None:
    from microcosm.graph import text_buffers

    with pytest.raises(ValueError, match="missing value 1 carries bytes"):
        text_buffers.strings_from_buffers(
            np.asarray([0, 1, 3], dtype=np.int64),
            np.frombuffer(b"abc", dtype=np.uint8),
            np.asarray([False, True]),
            STRING_DTYPES[dtype_name],
        )


@pytest.mark.parametrize("dtype_name", list(STRING_DTYPES))
def test_strings_from_buffers_refuses_invalid_utf8(dtype_name: str) -> None:
    from microcosm.graph import text_buffers

    with pytest.raises(ValueError, match="not valid UTF-8"):
        text_buffers.strings_from_buffers(
            np.asarray([0, 1, 3], dtype=np.int64),
            np.frombuffer(b"a\xff\xfe", dtype=np.uint8),
            np.asarray([False, False]),
            STRING_DTYPES[dtype_name],
        )


@pytest.mark.parametrize("dtype_name", list(STRING_DTYPES))
def test_strings_from_buffers_restores_each_dtype_s_own_marker(
    dtype_name: str,
) -> None:
    from microcosm.graph import text_buffers

    dtype = STRING_DTYPES[dtype_name]
    expected = pd.Series(["a", None, "", None], dtype=dtype)

    restored = text_buffers.strings_from_buffers(
        np.asarray([0, 1, 1, 1, 1], dtype=np.int64),
        np.frombuffer(b"a", dtype=np.uint8),
        np.asarray([False, True, False, True]),
        dtype,
    )

    _assert_same_column(restored, expected)


@pytest.mark.parametrize(
    ("offsets", "payload", "nulls", "message"),
    [
        pytest.param(
            np.asarray([0, 1, 2], dtype=np.int32),
            np.frombuffer(b"ab", dtype=np.uint8),
            np.asarray([False, False]),
            "offsets must be one-dimensional int64, not int32",
            id="int32 offsets",
        ),
        pytest.param(
            np.asarray([0, 1, 2], dtype=np.int64),
            np.frombuffer(b"ab", dtype=np.int8),
            np.asarray([False, False]),
            "bytes must be one-dimensional uint8, not int8",
            id="int8 bytes",
        ),
        pytest.param(
            np.asarray([0, 1, 2], dtype=np.int64),
            np.frombuffer(b"ab", dtype=np.uint8),
            np.asarray([0, 1], dtype=np.int8),
            "null mask must be one-dimensional bool, not int8",
            id="int8 null mask",
        ),
        pytest.param(
            np.asarray([1, 2], dtype=np.int64),
            np.frombuffer(b"ab", dtype=np.uint8),
            np.asarray([False]),
            "offsets must start at 0, not 1",
            id="offsets from 1",
        ),
        pytest.param(
            np.asarray([0, 1], dtype=np.int64),
            np.frombuffer(b"ab", dtype=np.uint8),
            np.asarray([False]),
            "offsets end at 1, but there are 2 bytes",
            id="a spare byte",
        ),
    ],
)
def test_strings_from_buffers_names_arrays_it_cannot_read(
    offsets: np.ndarray, payload: np.ndarray, nulls: np.ndarray, message: str
) -> None:
    from microcosm.graph import text_buffers

    with pytest.raises(ValueError, match=message):
        text_buffers.strings_from_buffers(
            offsets, payload, nulls, STRING_DTYPES["python, pd.NA"]
        )


# ----------------------------------------------------------------------
# storage_equal
# ----------------------------------------------------------------------


def _string_pairs() -> list[tuple[str, pd.Series, pd.Series]]:
    pairs = []
    for dtype_name in STRING_DTYPES:
        for left in TEXT_CASES:
            for right in TEXT_CASES:
                pairs.append(
                    (
                        f"{dtype_name}: {left} / {right}",
                        _string_column(left, dtype_name),
                        _string_column(right, dtype_name),
                    )
                )
        moved = list(TEXT_CASES["mixed"])
        moved[1], moved[2] = moved[2], moved[1]
        pairs.append(
            (
                f"{dtype_name}: a moved null",
                _string_column("mixed", dtype_name),
                pd.Series(moved, dtype=STRING_DTYPES[dtype_name]),
            )
        )
    return pairs


def _object_pairs() -> list[tuple[str, pd.Series, pd.Series]]:
    pairs = [
        (f"{left} / {right}", _object_column(left), _object_column(right))
        for left in OBJECT_CASES
        for right in OBJECT_CASES
    ]
    pairs.append(
        (
            "a str subclass against plain str",
            _object_column("a str subclass"),
            pd.Series(["alpha", "beta", "é"], dtype=object),
        )
    )
    pairs.append(
        (
            "numpy.str_ against plain str",
            _object_column("numpy.str_"),
            pd.Series(["alpha", "", "é中😀"], dtype=object),
        )
    )
    pairs.append(
        (
            "a null sentinel against another",
            pd.Series(["a", None], dtype=object),
            pd.Series(["a", pd.NA], dtype=object),
        )
    )
    return pairs


@pytest.mark.parametrize(
    ("left", "right"),
    [(left, right) for _label, left, right in _string_pairs() + _object_pairs()],
    ids=[label for label, _left, _right in _string_pairs() + _object_pairs()],
)
def test_storage_equal_agrees_with_the_per_value_parts(
    left: pd.Series, right: pd.Series
) -> None:
    if len(left) != len(right):
        assert not storage_equal(left, right)
        return
    expected = _reference_parts(left) == _reference_parts(right)

    assert storage_equal(left, right) is expected
    assert storage_equal(right, left) is expected


@pytest.mark.parametrize("dtype_name", [*STRING_DTYPES, "object"])
def test_storage_equal_compares_only_the_selected_rows(dtype_name: str) -> None:
    dtype = "object" if dtype_name == "object" else STRING_DTYPES[dtype_name]
    left = pd.Series(["alpha", "beta", None, "é"], dtype=dtype)
    right = pd.Series(["alpha", "zeta", None, "é"], dtype=dtype)
    selected = np.asarray([True, False, True, True])

    assert storage_equal(left, right, selected)
    assert not storage_equal(left, right)
    assert not storage_equal(left, right, np.asarray([False, True, False, False]))


def test_an_object_column_equals_its_reloaded_self(tmp_path: Path) -> None:
    """A ``str`` subclass reloads as ``str``, and still compares equal."""

    series = _object_column("a str subclass")
    files, spec = _stored_files(series, tmp_path / "column")
    del files

    assert storage_equal(series, _read(tmp_path / "column", spec))


# ----------------------------------------------------------------------
# No loop per value
# ----------------------------------------------------------------------


def _refuse_per_value_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each per-value text loop of the store and the comparison raise.

    ``_encode_offsets`` was the per-value writer's step for both encodings;
    the others convert one value at a time.
    """

    def refuse(*_arguments: object, **_keywords: object) -> None:
        raise AssertionError("A text column went through a per-value loop.")

    monkeypatch.setattr(graph_store, "_encode_offsets", refuse, raising=False)
    monkeypatch.setattr(graph_store, "_encode_object_scalar", refuse)
    monkeypatch.setattr(graph_store, "_decode_object_chunks", refuse)
    monkeypatch.setattr(graph_population, "_object_storage_values", refuse)
    monkeypatch.setattr(graph_executor, "_update_scalar", refuse)


def _strata(count: int) -> pd.Series:
    return pd.Series(
        np.asarray(["asec", "puf", "acs"] * (count // 3) + ["asec"] * (count % 3)),
        dtype=object,
        name="stratum",
    )


_COLUMNS_WITHOUT_LOOPS: dict[str, Callable[[int], pd.Series]] = {
    "the graph's string token": lambda count: pd.Series(
        [f"v{position}" if position % 7 else None for position in range(count)],
        dtype=dtype_for_token("string"),
    ),
    "pandas 3's str": lambda count: pd.Series(
        [f"é{position}" if position % 5 else None for position in range(count)],
        dtype=STRING_DTYPES["pyarrow, NaN"],
    ),
    "the strata": _strata,
}


@pytest.mark.parametrize("column", list(_COLUMNS_WITHOUT_LOOPS))
def test_text_is_stored_loaded_compared_and_hashed_without_the_per_value_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, column: str
) -> None:
    series = _COLUMNS_WITHOUT_LOOPS[column](1_000)
    _refuse_per_value_loops(monkeypatch)

    spec = _write(tmp_path, series)
    restored = _read(tmp_path, spec)
    assert storage_equal(series, restored)
    graph_executor._update_series(hashlib.sha256(), series)

    assert restored.equals(series)


def _calls_while(function: Callable[[], object]) -> int:
    """How many Python and C functions ``function`` calls, at every depth."""

    calls = 0

    def count(_frame: object, event: str, _argument: object) -> None:
        nonlocal calls
        if event in ("call", "c_call"):
            calls += 1

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        function()
    finally:
        sys.setprofile(previous)
    return calls


_VALUES_FOR_CALL_COUNTS = 40_000


@pytest.mark.parametrize("column", list(_COLUMNS_WITHOUT_LOOPS))
def test_the_function_calls_do_not_grow_with_the_values(
    tmp_path: Path, column: str
) -> None:
    """Fewer calls than a quarter of the values, for every step on text.

    A loop per value calls at least one function, such as ``str.encode`` or
    ``bytes.decode``, for each value, which this counts wherever the loop is.
    """

    series = _COLUMNS_WITHOUT_LOOPS[column](_VALUES_FOR_CALL_COUNTS)
    other = series.copy(deep=True)
    folder = tmp_path / "column"
    folder.mkdir()
    spec = _write(folder, series)
    limit = _VALUES_FOR_CALL_COUNTS // 4

    steps = {
        "store": lambda: _write(tmp_path / "again", series),
        "load": lambda: _read(folder, spec),
        "compare": lambda: storage_equal(series, other),
        "hash": lambda: graph_executor._update_series(hashlib.sha256(), series),
    }
    (tmp_path / "again").mkdir()
    counts = {name: _calls_while(step) for name, step in steps.items()}

    assert {name: count < limit for name, count in counts.items()} == dict.fromkeys(
        steps, True
    ), counts


# ----------------------------------------------------------------------
# The input check
# ----------------------------------------------------------------------


def _series_digest(series: pd.Series) -> bytes:
    digest = hashlib.sha256()
    graph_executor._update_series(digest, series)
    return digest.digest()


@pytest.mark.parametrize("dtype_name", [*STRING_DTYPES, "object"])
def test_the_input_check_tells_text_columns_apart(dtype_name: str) -> None:
    dtype = "object" if dtype_name == "object" else STRING_DTYPES[dtype_name]
    values = ["alpha", "", "é中😀", "beta"]
    column = pd.Series(values, dtype=dtype)
    variants = {
        "a changed value": ["alpha", "", "é中😀", "betb"],
        "a value moved across a boundary": ["alph", "a", "é中😀", "beta"],
        "a longer value": ["alpha", "", "é中😀", "beta!"],
    }
    if dtype_name != "object":
        variants["a null"] = ["alpha", None, "é中😀", "beta"]

    assert _series_digest(column) == _series_digest(
        pd.Series(list(values), dtype=dtype)
    )
    for changed in variants.values():
        assert _series_digest(column) != _series_digest(pd.Series(changed, dtype=dtype))


def test_the_input_check_tells_strings_from_other_object_values() -> None:
    """An object column of strings and one with another value differ."""

    strings = pd.Series(["1", "2"], dtype=object)
    mixed = pd.Series(["1", 2], dtype=object)
    subclass = pd.Series([_Label("1"), "2"], dtype=object)

    assert _series_digest(strings) != _series_digest(mixed)
    assert _series_digest(strings) != _series_digest(subclass)
    assert _series_digest(subclass) == _series_digest(
        pd.Series([_Label("1"), "2"], dtype=object)
    )


# ----------------------------------------------------------------------
# More than 2**31 bytes of text
# ----------------------------------------------------------------------

_LARGE_TEXT_VARIABLE = "MICROCOSM_GRAPH_LARGE_TEXT_TEST"


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get(_LARGE_TEXT_VARIABLE) != "1",
    reason=f"set {_LARGE_TEXT_VARIABLE}=1 to run; it needs about 11 GB of memory",
)
@pytest.mark.parametrize("dtype_name", list(STRING_DTYPES))
def test_text_past_two_gibibytes_keeps_the_per_value_writer_s_bytes(
    dtype_name: str,
) -> None:
    """Offsets past 2**31, where 32-bit Arrow offsets would overflow.

    The store saves the three arrays with ``np.save``, so equal arrays of
    equal dtype are equal files; the arrays are compared by their SHA-256,
    against the per-value writer's bytes built one value at a time.
    """

    from microcosm.graph import text_buffers

    dtype = STRING_DTYPES[dtype_name]
    long_length = 2**30 + 7
    series = pd.Series(
        ["a" * long_length, None, "b" * long_length, "after-é", "", "z"], dtype=dtype
    )
    expected_offsets = [0]
    expected_digest = hashlib.sha256()
    value_digests = []
    for position in range(len(series)):
        value = series.iloc[position]
        encoded = value.encode("utf-8") if isinstance(value, str) else b""
        expected_offsets.append(expected_offsets[-1] + len(encoded))
        expected_digest.update(encoded)
        value_digests.append(hashlib.sha256(encoded).hexdigest())
        del encoded
    nulls = series.isna().to_numpy(dtype=np.bool_)

    offsets, payload, mask = text_buffers.string_buffers(series)
    del series

    assert offsets.dtype == np.dtype(np.int64) and payload.dtype == np.dtype(np.uint8)
    assert int(offsets[-2]) > 2**31
    np.testing.assert_array_equal(offsets, np.asarray(expected_offsets))
    assert hashlib.sha256(payload).hexdigest() == expected_digest.hexdigest()
    np.testing.assert_array_equal(mask, nulls)

    restored = text_buffers.strings_from_buffers(offsets, payload, mask, dtype)
    del payload
    assert restored.dtype == dtype
    np.testing.assert_array_equal(restored.isna().to_numpy(dtype=np.bool_), nulls)
    restored_digests = [
        hashlib.sha256(
            b"" if missing else str.encode(restored.iloc[position])
        ).hexdigest()
        for position, missing in enumerate(nulls)
    ]
    assert restored_digests == value_digests
