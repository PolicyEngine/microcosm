"""Text columns as offsets and UTF-8 bytes, without a loop over each value.

The content store, ``storage_equal``, the executor's input check and frame
checkpoints all turn a column of text into two or three arrays. This module
holds that conversion once, in two layouts:

- **Untagged** (the store's ``utf8-offsets-v1`` encoding of a ``StringDtype``
  column): int64 offsets, one more than the values and starting at 0, where
  ``offsets[i + 1]`` is where value ``i``'s UTF-8 bytes end; the uint8 bytes
  of every value back to back; and a bool null mask. A missing value has no
  bytes. ``string_buffers`` and ``strings_from_buffers`` convert.
- **Tagged** (the store's ``object-scalars-v1`` encoding and a frame
  checkpoint's ``object_scalars_v1``): each value is the string tag byte, 7,
  followed by its UTF-8 bytes, with one int64 offset per value. Only a column
  that holds nothing but ``str`` or ``numpy.str_`` values has this form here;
  ``tagged_string_buffers`` returns ``None`` for any other, which the caller
  then converts one value at a time. ``strings_from_tagged_buffers`` reads it.

``column_text_buffers`` picks the layout a column is compared and hashed in.
The arrays are the same everywhere except for a ``str`` subclass with its
own ``encode`` in a python-storage column: the store and the input check
take the bytes that ``encode`` gives, and ``storage_equal`` the bytes of
the value's text.

Python strings are encoded a batch at a time and joined with
``bytes.join``. Arrow is used only for columns that pyarrow already stores:
it reads a ``str`` with CPython's ``PyUnicode_AsUTF8AndSize``, which
keeps a UTF-8 copy inside every non-ASCII string for the rest of that
string's life.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

__all__ = [
    "column_text_buffers",
    "string_buffers",
    "strings_from_buffers",
    "strings_from_tagged_buffers",
    "tagged_string_buffers",
]

_TAG_STRING = 7
_STRING_TAG_BYTE = bytes([_TAG_STRING])
# The identities of the value types whose bytes the per-value codec takes
# from ``str.encode``. Types are compared by identity: a metaclass can make
# another type hash like ``str`` and compare equal to it, or not hash at all.
_PLAIN_STRING_TYPE_IDS = np.asarray([id(str), id(np.str_)], dtype=np.uintp)
# How many Python strings are encoded at a time, which bounds the temporary
# ``bytes`` objects and ``bytes.join``'s buffer table.
_STRING_ENCODE_BATCH = 8_192
# About how many payload bytes each step of placing or removing the tag bytes
# covers, which bounds that step's temporary mask and copy.
_TAG_BYTE_STEP_BYTES = 1 << 20


def string_buffers(
    series: pd.Series, *, as_written: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The offsets, UTF-8 bytes and null mask of a ``StringDtype`` column.

    They are the arrays of the store's ``utf8-offsets-v1`` files, for either
    storage and either missing-value marker. A pyarrow-backed column is read
    from its Arrow buffers after its missing values are filled with ``""``,
    so a missing value never carries bytes, whatever its slot held; its
    bytes come back as a read-only view of that memory. Python strings are
    encoded ``_STRING_ENCODE_BATCH`` at a time, and raise
    ``UnicodeEncodeError`` for a lone surrogate, as encoding each value does.
    With ``as_written``, as the store needs, a ``str`` subclass's own
    ``encode`` gives its bytes, as it did for the per-value writer. Without
    it, as comparing and hashing need, every value is encoded with
    ``str.encode``, which gives the bytes of its text whatever its type, and
    the types are not looked at.
    """

    dtype = series.dtype
    if not isinstance(dtype, pd.StringDtype):
        raise TypeError(f"string_buffers needs a StringDtype column, not {dtype!s}.")
    nulls = series.isna().to_numpy(dtype=np.bool_, copy=False)
    if dtype.storage == "pyarrow":
        offsets, payload = _arrow_string_buffers(series)
    else:
        offsets, payload = _python_string_buffers(
            series.to_numpy(dtype=object, na_value=""), as_written=as_written
        )
    return offsets, payload, nulls


def _arrow_string_buffers(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Offsets from 0 and the UTF-8 bytes of a pyarrow-backed column."""

    stored = pa.array(series.array)
    if stored.null_count:
        stored = pc.fill_null(stored, "")
    # Widen each chunk to 64-bit offsets before joining the chunks, so text
    # past 2**31 bytes never passes through 32-bit offsets.
    strings = stored.cast(pa.large_string())
    if isinstance(strings, pa.ChunkedArray):
        strings = strings.combine_chunks()
    strings.validate(full=True)  # UTF-8, as decoding each value would require
    value_count = len(strings)
    if value_count == 0:
        return np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.uint8)
    _validity, offsets_buffer, data_buffer = strings.buffers()
    # Arrow allows spare bytes after the offsets, so read exactly the
    # array's own offsets rather than the whole buffer.
    string_offsets = np.frombuffer(
        offsets_buffer,
        dtype=np.int64,
        count=value_count + 1,
        offset=strings.offset * np.dtype(np.int64).itemsize,
    )
    first, last = int(string_offsets[0]), int(string_offsets[-1])
    offsets = string_offsets - first
    if last == first:
        return offsets, np.empty(0, dtype=np.uint8)
    payload = np.frombuffer(
        data_buffer, dtype=np.uint8, count=last - first, offset=first
    )
    # The view shares the column's Arrow memory, which must not be written.
    payload.flags.writeable = False
    return offsets, payload


def _python_string_buffers(
    values: np.ndarray, *, as_written: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Offsets from 0 and the UTF-8 bytes of an object array of strings.

    Each batch's values are encoded through ``map`` and joined with
    ``bytes.join``, and the batches are joined once at the end, which bounds
    the temporary ``bytes`` objects and ``bytes.join``'s buffer table, as in
    ``_encode_python_strings``. Without ``as_written`` every value is
    encoded with ``str.encode``. With it, a batch of plain ``str`` and
    ``numpy.str_`` values, whose ``encode`` is ``str.encode``, is encoded with
    ``str.encode`` itself; a batch holding any other type, such as a ``str``
    subclass, goes through ``_encode_as_written``, so a subclass that
    overrides ``encode`` gets the bytes the per-value writer stored.
    """

    value_count = len(values)
    # Each value's UTF-8 length goes to offsets[i + 1]; summing in place then
    # gives the end of every value.
    offsets = np.zeros(value_count + 1, dtype=np.int64)
    batches: list[bytes] = []
    for start in range(0, value_count, _STRING_ENCODE_BATCH):
        batch = values[start : start + _STRING_ENCODE_BATCH]
        encoder = _batch_encoder(batch) if as_written else str.encode
        encoded = list(map(encoder, batch))
        offsets[start + 1 : start + 1 + len(encoded)] = np.fromiter(
            map(len, encoded), dtype=np.int64, count=len(encoded)
        )
        joined = b"".join(encoded)
        del encoded
        batches.append(joined)
        del joined
    np.cumsum(offsets, out=offsets)
    payload = batches[0] if len(batches) == 1 else b"".join(batches)
    del batches
    return offsets, np.frombuffer(payload, dtype=np.uint8)


def _batch_encoder(batch: np.ndarray) -> Callable[[str], bytes | bytearray]:
    """``str.encode`` for plain strings, ``_encode_as_written`` otherwise.

    The batch's types are collected in a set, which hashes and compares them.
    When a metaclass makes that raise, every value of the batch goes through
    ``_encode_as_written``. Only a metaclass that makes a class equal to
    ``str`` and hash like it would have that class encoded with ``str.encode``.
    """

    try:
        kinds = set(map(type, batch))
    except Exception:  # raised by a metaclass's own hash or equality
        return _encode_as_written
    if all(kind is str or kind is np.str_ for kind in kinds):
        return str.encode
    return _encode_as_written


def _encode_as_written(value: str) -> bytearray:
    """The bytes the per-value writer stored for ``value``.

    It called the value's own ``encode`` and added the result to its payload
    with ``bytearray.extend``, which takes every byte of a buffer, such as an
    array of wider items, and one byte per int of a list.
    """

    written = bytearray()
    written.extend(value.encode("utf-8"))
    return written


def strings_from_buffers(
    offsets: np.ndarray,
    payload: np.ndarray,
    nulls: np.ndarray,
    dtype: pd.StringDtype,
) -> pd.Series:
    """A ``dtype`` column from the arrays ``string_buffers`` returns.

    ``offsets`` must be int64, from 0 to the number of bytes, ``payload``
    uint8 and ``nulls`` bool, one fewer than the offsets, all one-dimensional.
    Each missing value becomes ``dtype``'s own marker, ``pd.NA`` or ``NaN``.
    Raises ``ValueError`` when an array is not of that form, when a missing
    value carries bytes, naming the first such value, or when the offsets or
    bytes don't hold valid UTF-8 text, with Arrow's description of the first
    fault. A pyarrow-backed result keeps ``offsets`` and ``payload`` as its
    Arrow buffers.
    """

    if not isinstance(dtype, pd.StringDtype):
        raise TypeError(f"strings_from_buffers needs a StringDtype, not {dtype!s}.")
    for array, name, wanted in (
        (offsets, "offsets", np.dtype(np.int64)),
        (payload, "bytes", np.dtype(np.uint8)),
        (nulls, "null mask", np.dtype(np.bool_)),
    ):
        if array.ndim != 1 or array.dtype != wanted:
            raise ValueError(
                f"the {name} must be one-dimensional {wanted}, not {array.dtype}"
            )
    value_count = len(nulls)
    if len(offsets) != value_count + 1:
        raise ValueError(f"{len(offsets)} offsets cannot bound {value_count} values.")
    if offsets[0] != 0:
        raise ValueError(f"the offsets must start at 0, not {int(offsets[0])}")
    if offsets[-1] != len(payload):
        raise ValueError(
            f"the offsets end at {int(offsets[-1])}, but there are {len(payload)} bytes"
        )
    offsets = np.ascontiguousarray(offsets)
    payload = np.ascontiguousarray(payload)
    missing = np.flatnonzero(nulls)
    if missing.size:
        carrying = missing[offsets[missing + 1] != offsets[missing]]
        if carrying.size:
            raise ValueError(f"missing value {int(carrying[0])} carries bytes")
        validity = pa.py_buffer(np.packbits(~nulls, bitorder="little"))
    else:
        validity = None
    strings = pa.LargeStringArray.from_buffers(
        value_count,
        pa.py_buffer(offsets),
        pa.py_buffer(payload),
        validity,
        int(missing.size),
    )
    try:
        strings.validate(full=True)
    except pa.ArrowInvalid as error:
        raise ValueError(
            f"the offsets and bytes are not valid UTF-8 text: {error}"
        ) from error
    if dtype.storage == "pyarrow":
        return pd.Series(pd.array(strings, dtype=dtype), copy=False)
    values = strings.to_numpy(zero_copy_only=False)
    if missing.size:
        values[missing] = dtype.na_value
    return pd.Series(values, dtype=dtype, copy=False)


def tagged_string_buffers(series: pd.Series) -> tuple[np.ndarray, np.ndarray] | None:
    """The per-value codec's offsets and payload, without a loop over values.

    The per-value codec stores each value as the string tag byte followed by
    its UTF-8 bytes, and ``offsets[i + 1]`` is where value ``i`` ends.
    Returns ``None`` when a value is missing or is not a string, or when a
    value cannot be converted; the per-value codec writes those columns and
    raises its own errors.
    """

    dtype = series.dtype
    if isinstance(dtype, pd.StringDtype) and dtype.storage == "pyarrow":
        return _encode_arrow_strings(series)
    return _encode_python_strings(series.to_numpy(dtype=object, copy=False))


def _encode_arrow_strings(series: pd.Series) -> tuple[np.ndarray, np.ndarray] | None:
    """Offsets and payload from a pyarrow-backed column's Arrow buffers.

    The Arrow array holds the values' UTF-8 bytes back to back with its own
    end offsets, so in the payload value ``i`` ends ``i + 1`` tag bytes later.
    """

    try:
        stored = pa.array(series.array)
        if stored.null_count:
            return None
        # Widen each chunk to 64-bit offsets before joining the chunks, so
        # text past 2**31 bytes never passes through 32-bit offsets.
        strings = stored.cast(pa.large_string())
        if isinstance(strings, pa.ChunkedArray):
            strings = strings.combine_chunks()
        strings.validate(full=True)  # UTF-8, as the per-value encode requires
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        return None
    value_count = len(strings)
    if value_count == 0:
        return np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.uint8)
    _validity, offsets_buffer, data_buffer = strings.buffers()
    # Arrow allows spare bytes after the offsets, so read exactly the
    # array's own offsets rather than the whole buffer.
    string_offsets = np.frombuffer(
        offsets_buffer,
        dtype=np.int64,
        count=value_count + 1,
        offset=strings.offset * np.dtype(np.int64).itemsize,
    )
    first, last = int(string_offsets[0]), int(string_offsets[-1])
    offsets = string_offsets - first + np.arange(value_count + 1, dtype=np.int64)
    payload = np.empty(int(offsets[-1]), dtype=np.uint8)
    payload[offsets[:-1]] = _TAG_STRING
    if last > first:
        text = np.frombuffer(
            data_buffer, dtype=np.uint8, count=last - first, offset=first
        )
        for first_value, stop_value in _value_steps(offsets):
            start_byte, stop_byte = int(offsets[first_value]), int(offsets[stop_value])
            is_value_byte = np.ones(stop_byte - start_byte, dtype=np.bool_)
            is_value_byte[offsets[first_value:stop_value] - start_byte] = False
            payload[start_byte:stop_byte][is_value_byte] = text[
                start_byte - first_value : stop_byte - stop_value
            ]
    return offsets, payload


def _encode_python_strings(values: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Offsets and payload for an object array of ``str`` values.

    Only exact ``str`` and ``np.str_`` values qualify. The per-value codec
    calls each value's own ``encode``, which a subclass can override; these
    two types use ``str.encode`` and take no instance attributes.

    The values are encoded with ``str.encode`` through ``map``, a batch at a
    time; each batch is joined with ``bytes.join``, and the batches are
    joined once at the end. Arrow is not used: it reads a ``str`` with
    CPython's ``PyUnicode_AsUTF8AndSize``, which keeps a UTF-8 copy inside
    every non-ASCII string for the rest of that string's life.
    """

    # infer_dtype refuses most other columns cheaply; the identity check
    # then refuses str subclasses, which infer_dtype counts as strings.
    if pd.api.types.infer_dtype(values, skipna=False) not in ("string", "empty"):
        return None
    value_count = len(values)
    type_ids = np.fromiter(
        map(id, map(type, values)), dtype=np.uintp, count=value_count
    )
    if not np.isin(type_ids, _PLAIN_STRING_TYPE_IDS).all():
        return None
    del type_ids
    # Each value's UTF-8 length goes to offsets[i + 1]; adding the tag byte
    # to each and summing in place then gives the end of every value.
    offsets = np.zeros(value_count + 1, dtype=np.int64)
    batches: list[bytes] = []
    try:
        for start in range(0, value_count, _STRING_ENCODE_BATCH):
            encoded = list(
                map(str.encode, values[start : start + _STRING_ENCODE_BATCH])
            )
            offsets[start + 1 : start + 1 + len(encoded)] = np.fromiter(
                map(len, encoded), dtype=np.int64, count=len(encoded)
            )
            # Joining after a leading empty value puts a tag before each value.
            encoded.insert(0, b"")
            joined = _STRING_TAG_BYTE.join(encoded)
            del encoded
            batches.append(joined)
            del joined
    except UnicodeEncodeError:
        return None
    offsets[1:] += 1
    np.cumsum(offsets, out=offsets)
    payload = batches[0] if len(batches) == 1 else b"".join(batches)
    del batches
    return offsets, np.frombuffer(payload, dtype=np.uint8)


def _value_steps(offsets: np.ndarray) -> Iterator[tuple[int, int]]:
    """Consecutive ranges of whole values, each about one step of bytes.

    Each range ``(first, stop)`` covers values ``first`` to ``stop - 1``,
    payload bytes ``offsets[first]`` to ``offsets[stop]``. A value longer
    than a step makes its range longer.
    """

    value_count = len(offsets) - 1
    targets = np.arange(
        _TAG_BYTE_STEP_BYTES, int(offsets[-1]), _TAG_BYTE_STEP_BYTES, dtype=np.int64
    )
    inner = np.searchsorted(offsets, targets).clip(1, max(value_count - 1, 1))
    boundaries = np.unique(np.concatenate([[0], inner, [value_count]]))
    return zip(boundaries[:-1].tolist(), boundaries[1:].tolist(), strict=True)


def _holds_only_strings(
    offsets: np.ndarray,
    payload: np.ndarray,
    restore_dtype: str | pd.BooleanDtype | pd.StringDtype,
) -> bool:
    """Whether checked offsets and payload hold only strings of a text dtype.

    False when the declared dtype is not text, when an offset lies outside
    the payload, or when a value's tag is not the string tag. The boundary
    check compares differences, which wrap around when offsets far outside
    the payload overflow int64; the per-value codec reads such offsets and
    raises its own error.
    """

    is_object = isinstance(restore_dtype, str) and restore_dtype == "object"
    if not (is_object or isinstance(restore_dtype, pd.StringDtype)):
        return False
    if offsets.min() < 0 or offsets.max() > len(payload):
        return False
    return bool((payload[offsets[:-1]] == _TAG_STRING).all())


def strings_from_tagged_buffers(
    offsets: np.ndarray,
    payload: np.ndarray,
    restore_dtype: str | pd.StringDtype,
) -> pd.Series | None:
    """Parse offsets and payload for which ``_holds_only_strings`` holds.

    Rewrites both arrays in place, so neither holds the stored values
    afterwards: the text moves to the front of ``payload``, without the tag
    bytes, and ``offsets`` become the text's own end offsets. A restored
    pyarrow-backed column keeps both arrays. Returns ``None`` when a value is not
    valid UTF-8, or when pandas refuses to build a pyarrow-backed column
    from the Arrow array; the per-value codec then reads the column.
    """

    value_count = len(offsets) - 1
    for first_value, stop_value in _value_steps(offsets):
        start_byte, stop_byte = int(offsets[first_value]), int(offsets[stop_value])
        is_value_byte = np.ones(stop_byte - start_byte, dtype=np.bool_)
        is_value_byte[offsets[first_value:stop_value] - start_byte] = False
        # Every earlier step wrote below this step's bytes, and this step
        # writes from its own start downwards, so no unread byte is lost.
        payload[start_byte - first_value : stop_byte - stop_value] = payload[
            start_byte:stop_byte
        ][is_value_byte]
    offsets -= np.arange(value_count + 1, dtype=np.int64)
    strings = pa.LargeStringArray.from_buffers(
        value_count,
        pa.py_buffer(offsets),
        pa.py_buffer(payload[: len(payload) - value_count]),
    )
    try:
        strings.validate(full=True)  # UTF-8, as the per-value decode checks
    except pa.ArrowInvalid:
        return None
    if isinstance(restore_dtype, pd.StringDtype) and restore_dtype.storage == "pyarrow":
        try:
            restored = pd.array(strings, dtype=restore_dtype)
        except pa.ArrowInvalid:
            # pandas 2.2 casts one Arrow array to 32-bit offsets, which
            # refuses 2**31 or more bytes of text.
            return None
        return pd.Series(restored, copy=False)
    return pd.Series(
        strings.to_numpy(zero_copy_only=False), dtype=restore_dtype, copy=False
    )


def column_text_buffers(
    series: pd.Series, *, as_written: bool
) -> tuple[np.ndarray, ...] | None:
    """The buffers in which a column of text is compared and hashed.

    A ``StringDtype`` column's ``string_buffers`` with ``as_written``; an
    object column's ``tagged_string_buffers``, when it holds only ``str`` or
    ``numpy.str_`` values; ``None`` for every other column, which the caller
    then converts one value at a time. With ``as_written``, as the input
    check needs, two columns of one dtype that both get buffers get equal
    ones exactly when they have the same nulls and the store writes the same
    bytes for their values. Without it, as ``storage_equal`` needs, exactly
    when they have the same nulls and their values have the same text.
    """

    dtype = series.dtype
    if isinstance(dtype, pd.StringDtype):
        return string_buffers(series, as_written=as_written)
    if isinstance(dtype, np.dtype) and dtype == np.dtype(object):
        return tagged_string_buffers(series)
    return None
