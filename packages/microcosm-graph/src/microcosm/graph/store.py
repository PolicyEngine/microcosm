"""Atomic, content-validated storage for graph artifacts.

Objects live at ``objects/<key[:2]>/<key>``, and that folder holds only the
object's canonical ``meta.json``.  Its payload table names each of the
object's files and records the file's SHA-256 and length.  The bytes of a
payload are stored once per store, at ``payloads/<sha256[:2]>/<sha256>``, so
objects with an identical payload, such as a column and the frame it belongs
to, share one file.

The writer takes each payload's SHA-256 from the bytes in memory, so it reads
nothing back.  It publishes each payload file before the ``meta.json`` that
names it, so a published object never names a file that is not on disk.  It
trusts an existing payload file only when the same :class:`ContentStore`
instance wrote or checked that SHA-256 earlier; otherwise it writes the file
again over it, so a run that replaces an object also replaces damaged bytes.
Loaders check the table's names and sizes against the files before reading
any, then read each file once and check its SHA-256 before decoding it, so a
damaged object is never mistaken for a cache miss.

A store of the earlier layout, ``microcosm-graph-content-store-v1``, kept each
object's payload files inside its folder.  Its objects are refused with
:class:`StoreUnavailable`, never computed again; ``python -m
microcosm.graph.store_convert ROOT`` converts such a store in place, and
``--to-v1`` converts it back.

Persisted NumPy arrays never use pickle.  Native numeric columns use their
exact NumPy buffer; nullable booleans and integers use a canonical value
buffer plus a null mask; strings use one UTF-8 byte buffer plus int64 offsets
and a null mask.  The latter representation round-trips embedded NULs and
distinguishes an empty string from a missing value without an object array.
"""

from __future__ import annotations

import ast
import errno
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import stat
import struct
import uuid
from collections.abc import Buffer, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np
import pandas as pd

from microcosm.frame import (
    EntitySchema,
    Frame,
    LinkSpec,
    MassChangeRecord,
    WeightKind,
    Weights,
    nullable_boolean_values_and_mask,
)
from microcosm.frame.bundle import _freeze_metadata_value

from . import text_buffers
from .errors import (
    GraphRuntimeError,
    StoreCorruptError,
    StoreMissError,
    StoreUnavailableError,
)

__all__ = [
    "ContentStore",
    "ResumePolicy",
    "StoreCorrupt",
    "StoreCorruptError",
    "StoreError",
    "StoreMiss",
    "StoreMissError",
    "StoreUnavailable",
    "StoreUnavailableError",
]

type ResumePolicy = Literal["auto", "require", "forbid"]

_STORE_FORMAT = "microcosm-graph-content-store-v2"
# The layout that kept payload files inside object folders. Only the refusal
# message and ``store_convert`` name it; no code path reads its objects.
_EARLIER_STORE_FORMAT = "microcosm-graph-content-store-v1"
_FRAME_FORMAT = "microcosm-graph-frame-v2"
_KEY = re.compile(r"[0-9a-f]{64}\Z")

_ENCODING_NUMPY = "numpy-v1"
_ENCODING_NULLABLE_BOOLEAN = "nullable-boolean-v1"
_ENCODING_NULLABLE_INTEGER = "nullable-integer-v1"
_ENCODING_UTF8 = "utf8-offsets-v1"
_ENCODING_OBJECT = "object-scalars-v1"

_TAG_NONE = 0
_TAG_PD_NA = 1
_TAG_PD_NAT = 2
_TAG_FALSE = 3
_TAG_TRUE = 4
_TAG_INTEGER = 5
_TAG_FLOAT64 = 6
_TAG_STRING = 7
_TAG_BYTES = 8

_DECLARED_DTYPES = frozenset(
    {"bool", "boolean", "int32", "int64", "Int64", "float32", "float64", "string"}
)

# A payload is read and hashed in pieces of this size.
_READ_PIECE_BYTES = 8 * 1024 * 1024
_NPY_MAGIC = b"\x93NUMPY"
# For each .npy format version: the header-length field and the header's text
# encoding.
_NPY_VERSIONS = {
    (1, 0): ("<H", "latin1"),
    (2, 0): ("<I", "latin1"),
    (3, 0): ("<I", "utf8"),
}
# ``np.load``'s default limit on a header's length.
_NPY_MAX_HEADER_BYTES = 10_000


# Pre-amendment aliases remain importable for callers that adopted the shard
# before the shared Error-suffixed exception contract landed.
StoreError = GraphRuntimeError
StoreMiss = StoreMissError
StoreCorrupt = StoreCorruptError
StoreUnavailable = StoreUnavailableError


def _canonical_json(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TypeError(
            "Store metadata must be finite, JSON-compatible data."
        ) from error


def _pieces_digest(pieces: Sequence[Buffer]) -> tuple[str, int]:
    """The SHA-256 and size of the bytes ``pieces`` hold, in order."""

    digest = hashlib.sha256()
    size = 0
    for piece in pieces:
        digest.update(piece)
        size += memoryview(piece).nbytes
    return digest.hexdigest(), size


def _write_new_file(path: Path, pieces: Sequence[Buffer]) -> None:
    """Write ``pieces`` to a new file and force it to disk.

    The file is opened once, to write it, and never read back.
    """

    with path.open("xb") as stream:
        for piece in pieces:
            stream.write(piece)
        stream.flush()
        os.fsync(stream.fileno())


def _write_json(path: Path, value: object) -> None:
    """Write an object's ``meta.json``, forced to disk."""

    _write_new_file(path, (_canonical_json(value),))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _payload_file(root: Path, digest: str) -> Path:
    """The file under store ``root`` that holds the payload with ``digest``."""

    return root / "payloads" / digest[:2] / digest


def _payload_relative(digest: str) -> str:
    """The payload file's path under the store root, for messages."""

    return f"payloads/{digest[:2]}/{digest}"


def _is_regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _is_regular_file_of_size(path: Path, size: int) -> bool:
    try:
        status = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(status.st_mode) and status.st_size == size


def _make_folders_durable(folder: Path) -> None:
    """Create ``folder`` and any missing parents, each forced into its parent."""

    missing: list[Path] = []
    candidate = folder
    while not candidate.is_dir():
        missing.append(candidate)
        candidate = candidate.parent
    for created in reversed(missing):
        created.mkdir(exist_ok=True)
        _fsync_directory(created.parent)


def _name_order(name: str) -> list[str]:
    """Sort key giving payload names the order of their sorted ``Path``\\s."""

    return name.split("/")


def _staged_payload_name(name: object) -> str:
    """``name`` if it names a file inside an object's folder, else ValueError."""

    candidate = PurePosixPath(name) if isinstance(name, str) else None
    if (
        candidate is None
        or candidate.is_absolute()
        or name != candidate.as_posix()
        or not candidate.parts
        or any(part in {".", ".."} for part in candidate.parts)
        or name == "meta.json"
    ):
        raise ValueError(
            f"Store payload name {name!r} does not name a file inside the "
            "object's folder."
        )
    return name


def _npy_header(array: np.ndarray) -> bytes:
    """The ``.npy`` header ``np.save`` writes for ``array``.

    ``np.save`` writes format 1.0 unless the header needs a longer length
    field or UTF-8 field names. No array the store writes needs either, nor
    Fortran order, so those are refused rather than written another way.
    """

    fields = np.lib.format.header_data_from_array_1_0(array)
    if fields["fortran_order"]:
        raise TypeError("ContentStore writes no Fortran-ordered arrays.")
    header = io.BytesIO()
    try:
        np.lib.format.write_array_header_1_0(header, fields)
    except ValueError as error:  # UnicodeEncodeError included
        raise TypeError(
            f"ContentStore cannot write a format 1.0 .npy header for an array "
            f"of dtype {array.dtype!s} and shape {array.shape}."
        ) from error
    return header.getvalue()


def _npy_layout(content: bytearray) -> tuple[np.dtype, tuple[int, ...], int]:
    """The dtype, shape and data offset of a ``.npy`` file held in memory.

    Reads format versions 1.0 to 3.0 as ``np.load`` does, and refuses with
    ValueError a Fortran-ordered array, a header over ``np.load``'s length
    limit, a ``descr`` numpy cannot read, and data whose length is not
    exactly the header's.
    """

    if len(content) < len(_NPY_MAGIC) + 2 or content[: len(_NPY_MAGIC)] != _NPY_MAGIC:
        raise ValueError("The payload is not a .npy file.")
    version = (content[len(_NPY_MAGIC)], content[len(_NPY_MAGIC) + 1])
    if version not in _NPY_VERSIONS:
        raise ValueError(f"Unsupported .npy format version {version}.")
    length_format, encoding = _NPY_VERSIONS[version]
    length_offset = len(_NPY_MAGIC) + 2
    start = length_offset + struct.calcsize(length_format)
    if len(content) < start:
        raise ValueError("The .npy header is truncated.")
    (header_length,) = struct.unpack_from(length_format, content, length_offset)
    if header_length > _NPY_MAX_HEADER_BYTES:
        raise ValueError("The .npy header is longer than np.load accepts.")
    end = start + header_length
    if len(content) < end:
        raise ValueError("The .npy header is truncated.")
    header = ast.literal_eval(bytes(content[start:end]).decode(encoding))
    if not isinstance(header, dict) or set(header) != {
        "descr",
        "fortran_order",
        "shape",
    }:
        raise ValueError("The .npy header does not have exactly its three fields.")
    shape = header["shape"]
    if not isinstance(shape, tuple) or not all(
        type(length) is int and length >= 0 for length in shape
    ):
        raise ValueError(f"The .npy header has an invalid shape {shape!r}.")
    if header["fortran_order"] is not False:
        raise ValueError("The .npy array is Fortran-ordered.")
    try:
        dtype = np.lib.format.descr_to_dtype(header["descr"])
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"The .npy header has an invalid descr {header['descr']!r}."
        ) from error
    if end + math.prod(shape) * dtype.itemsize != len(content):
        raise ValueError("The .npy data is not the length its header gives.")
    return dtype, shape, end


def _npy_pieces(values: np.ndarray) -> tuple[bytes, np.ndarray]:
    """The ``.npy`` file the store writes for ``values``: its header and data.

    The same bytes ``np.save(..., allow_pickle=False)`` writes.
    """

    array = np.asarray(values)
    if array.dtype.hasobject:
        raise TypeError("ContentStore never persists object NumPy arrays.")
    header = _npy_header(array)
    data = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    return header, data


def _array_payload_sha256(values: np.ndarray) -> str:
    """The SHA-256 the store records for the ``.npy`` file of ``values``."""

    sha256, _size = _pieces_digest(_npy_pieces(values))
    return sha256


class _StagedPayloads:
    """Writes one object's payload files into the store's ``payloads/``.

    Each payload's SHA-256 and size are taken from its bytes in memory, and
    ``table`` returns them in the form of ``meta.json``'s payload table, so no
    file is read back. A payload whose file ``payloads/<sha256[:2]>/<sha256>``
    exists as a regular file is not written again when ``checked_digests``,
    the store instance's set, holds its SHA-256: that instance wrote or
    checked the file earlier. Any other payload is written once, as a new
    file in the staging folder, forced to disk through the descriptor that
    wrote it, and moved over whatever file holds its name with
    ``os.replace``; its folder is then forced to disk and its SHA-256 added
    to the set. Every payload is published before the object's ``meta.json``
    is written, and the staging folder is left holding nothing.
    """

    def __init__(
        self,
        root: Path,
        *,
        store_root: Path,
        checked_digests: set[str],
    ) -> None:
        self.root = root
        self._store_root = store_root
        self._checked_digests = checked_digests
        self._records: dict[str, dict[str, object]] = {}
        self._kept_prefixes: list[str] = []
        self._kept: dict[str, tuple[Buffer, ...]] = {}

    def write_array(self, name: str, values: np.ndarray) -> None:
        """Write ``values`` as ``np.save(..., allow_pickle=False)`` would."""

        self._write(name, _npy_pieces(values))

    def write_bytes(self, name: str, data: bytes) -> None:
        self._write(name, (data,))

    def write_json(self, name: str, value: object) -> None:
        self._write(name, (_canonical_json(value),))

    def keep_contents(self, prefix: str) -> None:
        """Keep what is written from now on under ``prefix``, for ``contents``."""

        self._kept_prefixes.append(prefix)

    def contents(self, prefix: str) -> list[tuple[str, tuple[Buffer, ...]]]:
        """The kept files under ``prefix``: each name less the prefix, and its
        bytes in the pieces written, in sorted order."""

        return sorted(
            (
                (name.removeprefix(prefix), pieces)
                for name, pieces in self._kept.items()
                if name.startswith(prefix)
            ),
            key=lambda item: _name_order(item[0]),
        )

    def table(self) -> dict[str, dict[str, object]]:
        """The payload table of every file written, as ``meta.json`` holds it."""

        return {
            name: dict(record)
            for name, record in sorted(
                self._records.items(), key=lambda item: _name_order(item[0])
            )
        }

    def check_staging_empty(self) -> None:
        """Check nothing but this writer wrote into the staging folder.

        Every payload this writer wrote has left the folder, so anything in
        it was written by someone else and is refused.
        """

        left = sorted(entry.name for entry in self.root.iterdir())
        if left:
            raise StoreCorrupt(
                f"Staged store object {self.root.name} holds files the store's "
                f"writer did not write: {left}."
            )

    def _write(self, name: str, pieces: tuple[Buffer, ...]) -> None:
        name = _staged_payload_name(name)
        if name in self._records:
            raise ValueError(f"Store payload {name!r} is already written.")
        sha256, size = _pieces_digest(pieces)
        self._publish(sha256, size, pieces)
        self._records[name] = {"sha256": sha256, "size": size}
        if any(name.startswith(prefix) for prefix in self._kept_prefixes):
            self._kept[name] = pieces

    def _publish(self, sha256: str, size: int, pieces: tuple[Buffer, ...]) -> None:
        target = _payload_file(self._store_root, sha256)
        if sha256 in self._checked_digests and _is_regular_file_of_size(target, size):
            return
        staged = self.root / f"{uuid.uuid4().hex}.payload"
        try:
            _write_new_file(staged, pieces)
            _make_folders_durable(target.parent)
            os.replace(staged, target)
        finally:
            staged.unlink(missing_ok=True)
        _fsync_directory(target.parent)
        self._checked_digests.add(sha256)


def _safe_payload_name(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise StoreCorrupt("Store payload names must be non-empty strings.")
    candidate = PurePosixPath(value)
    if (
        candidate.is_absolute()
        or ".." in candidate.parts
        or value != candidate.as_posix()
    ):
        raise StoreCorrupt(f"Unsafe store payload name {value!r}.")
    return value


def _require_key(key: str) -> str:
    if not isinstance(key, str) or _KEY.fullmatch(key) is None:
        raise ValueError("Content-store keys must be 64 lowercase hexadecimal digits.")
    return key


def _reject_non_finite_constant(token: str) -> float:
    """Refuse the ``NaN``/``Infinity`` literals ``json`` accepts by default."""
    raise ValueError(f"Stored JSON carries the non-finite constant {token}.")


def _finite_json_number(token: str) -> float:
    """Refuse numeric literals that overflow to an infinity (e.g. ``1e999``)."""
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Stored JSON carries the non-finite number {token}.")
    return value


def _json_from_bytes(content: bytes | bytearray, *, label: str) -> Any:
    # ``_canonical_json`` writes every store JSON with ``allow_nan=False``, so
    # no valid payload can carry a non-finite value and the decode boundary is
    # the right place to refuse one.  Without these hooks a corrupt frame
    # manifest survives the load and only fails later inside the canonical
    # re-encode, which escapes as TypeError instead of StoreCorrupt.
    try:
        return json.loads(
            content.decode("utf-8"),
            parse_constant=_reject_non_finite_constant,
            parse_float=_finite_json_number,
        )
    except (UnicodeDecodeError, ValueError) as error:
        raise StoreCorrupt(f"Stored {label} is not readable canonical JSON.") from error


def _load_json_file(path: Path, *, label: str) -> Any:
    try:
        content = path.read_bytes()
    except OSError as error:
        raise StoreCorrupt(f"Stored {label} is not readable canonical JSON.") from error
    return _json_from_bytes(content, label=label)


def _object_metadata(
    path: Path,
    *,
    expected_kind: str | None = None,
    store_format: str = _STORE_FORMAT,
) -> dict[str, Any]:
    """Read ``meta.json`` and check its fields and payload table.

    Reads no payload file. An object of the earlier layout is refused with
    the command that converts its store; ``store_convert`` alone passes
    ``store_format`` to read such an object.
    """

    if not path.exists():
        raise StoreMiss(f"No stored object at {path}.")
    if path.is_symlink() or not path.is_dir():
        raise StoreCorrupt(f"Stored object path is not a real directory: {path}.")
    metadata_path = path / "meta.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise StoreCorrupt(f"Stored object {path} has no regular meta.json.")
    metadata = _load_json_file(metadata_path, label=f"metadata for {path.name}")
    if not isinstance(metadata, dict):
        raise StoreCorrupt(f"Stored object {path} metadata must be an object.")
    if (
        store_format == _STORE_FORMAT
        and metadata.get("format") == _EARLIER_STORE_FORMAT
    ):
        raise StoreUnavailable(
            f"Stored object {path.name} is in the earlier store format "
            f"'{_EARLIER_STORE_FORMAT}'. Convert its store once, while no run "
            "uses it: python -m microcosm.graph.store_convert "
            f"{shlex.quote(str(path.parents[2]))}"
        )
    if metadata.get("format") != store_format:
        raise StoreUnavailable(
            f"Stored object {path} needs unsupported format {metadata.get('format')!r}."
        )
    if metadata.get("key") != path.name or _KEY.fullmatch(path.name) is None:
        raise StoreCorrupt(f"Stored object {path} does not bind its directory key.")
    if expected_kind is not None and metadata.get("kind") != expected_kind:
        raise StoreCorrupt(
            f"Stored object {path.name} is kind {metadata.get('kind')!r}, "
            f"not {expected_kind!r}."
        )
    raw_payloads = metadata.get("payloads")
    if not isinstance(raw_payloads, dict):
        raise StoreCorrupt(f"Stored object {path.name} has no payload table.")
    for raw_name, raw_record in raw_payloads.items():
        name = _safe_payload_name(raw_name)
        if not isinstance(raw_record, dict):
            raise StoreCorrupt(f"Payload record {name!r} is not an object.")
        expected_hash = raw_record.get("sha256")
        expected_size = raw_record.get("size")
        if not isinstance(expected_hash, str) or _KEY.fullmatch(expected_hash) is None:
            raise StoreCorrupt(f"Payload {name!r} has an invalid SHA-256.")
        if type(expected_size) is not int or expected_size < 0:
            raise StoreCorrupt(f"Payload {name!r} has an invalid size.")
    return metadata


def _verified_meta(
    path: Path,
    *,
    expected_kind: str | None = None,
    checked_digests: set[str] | None = None,
) -> dict[str, Any]:
    """An object's metadata, checked without reading any payload.

    The object's folder holds only ``meta.json``, whose format, key, kind and
    payload table are right, and each payload's file under the store's
    ``payloads/`` is a regular file of its recorded size. A file of another
    size has its SHA-256 taken out of ``checked_digests``. The payloads'
    contents are checked by whoever reads them: ``_hashed_meta`` or
    ``_RecordedPayloads``.
    """

    metadata = _object_metadata(path, expected_kind=expected_kind)
    metadata_path = path / "meta.json"
    root = path.parents[2]
    for candidate in sorted(path.iterdir()):
        if candidate != metadata_path:
            raise StoreCorrupt(
                f"Stored object {path.name} holds {candidate.name!r} beside "
                "meta.json; its payloads belong under payloads/. A conversion "
                "back that stopped part-way leaves copies here: finish it with "
                "python -m microcosm.graph.store_convert --to-v1 "
                f"{shlex.quote(str(root))}, then convert the store again."
            )
    for name, record in metadata["payloads"].items():
        digest = record["sha256"]
        try:
            status = _payload_file(root, digest).lstat()
        except OSError:
            status = None
        if status is None or not stat.S_ISREG(status.st_mode):
            raise StoreCorrupt(
                f"Stored object {path.name} is missing payload {name!r} "
                f"({_payload_relative(digest)})."
            )
        if status.st_size != record["size"]:
            if checked_digests is not None:
                checked_digests.discard(digest)
            raise _failed_payload_check(path.name, name, digest)
    return metadata


def _failed_payload_check(key: str, name: str, digest: str) -> StoreCorrupt:
    return StoreCorrupt(
        f"Stored object {key}: payload {name!r} failed its size/SHA-256 check "
        f"({_payload_relative(digest)})."
    )


def _unreadable_payload(key: str, name: str, digest: str) -> StoreCorrupt:
    return StoreCorrupt(
        f"Stored object {key}: payload {name!r} cannot be read "
        f"({_payload_relative(digest)})."
    )


def _check_payload_digest(
    root: Path,
    key: str,
    name: str,
    record: Mapping[str, Any],
    checked_digests: set[str] | None,
) -> None:
    """Read one payload file in pieces and compare its SHA-256 with its record's.

    The SHA-256 is added to ``checked_digests`` when it matches, and taken
    out of it when the file differs or cannot be read.
    """

    digest = record["sha256"]
    try:
        actual_hash = _sha256_file(_payload_file(root, digest))
    except OSError as error:
        if checked_digests is not None:
            checked_digests.discard(digest)
        raise _unreadable_payload(key, name, digest) from error
    if actual_hash != digest:
        if checked_digests is not None:
            checked_digests.discard(digest)
        raise _failed_payload_check(key, name, digest)
    if checked_digests is not None:
        checked_digests.add(digest)


def _hashed_meta(
    path: Path,
    *,
    expected_kind: str | None = None,
    checked_digests: set[str] | None = None,
) -> dict[str, Any]:
    """``_verified_meta``, and then one read of each payload to check its SHA-256."""

    metadata = _verified_meta(
        path, expected_kind=expected_kind, checked_digests=checked_digests
    )
    root = path.parents[2]
    for name, record in metadata["payloads"].items():
        _check_payload_digest(root, path.name, name, record, checked_digests)
    return metadata


class _RecordedPayloads:
    """Reads one stored object's payload files, each once per name, checking each.

    It is built from the metadata ``_verified_meta`` returned for the object
    folder ``path``, so every name in its table is a regular file of the
    recorded size under the store's ``payloads/``. Each read hashes the bytes
    as it reads them and refuses a file whose SHA-256 or length is not its
    record's, before anything decodes them. A SHA-256 that passes is added to
    ``checked_digests``, the store instance's set, and one that fails is
    taken out of it.
    """

    def __init__(
        self,
        path: Path,
        metadata: Mapping[str, Any],
        *,
        keep_prefix: str | None = None,
        checked_digests: set[str] | None = None,
    ) -> None:
        self.path = path
        self._root = path.parents[2]
        self._payloads: Mapping[str, Mapping[str, Any]] = metadata["payloads"]
        self._keep_prefix = keep_prefix
        self._checked_digests = checked_digests
        self._kept: dict[str, bytearray] = {}
        self._read: set[str] = set()

    def _record(self, name: str) -> Mapping[str, Any]:
        record = self._payloads.get(name)
        if not isinstance(record, Mapping):
            raise StoreCorrupt(
                f"Stored object {self.path.name} has no payload {name!r}."
            )
        return record

    def _passed(self, name: str, digest: str) -> None:
        self._read.add(name)
        if self._checked_digests is not None:
            self._checked_digests.add(digest)

    def _failed(self, digest: str, error: StoreCorrupt) -> StoreCorrupt:
        if self._checked_digests is not None:
            self._checked_digests.discard(digest)
        return error

    def read(self, name: str) -> bytearray:
        """One payload's bytes, read once into memory and checked as read.

        A payload under ``keep_prefix`` is kept, and a second read of it
        returns the bytes already read.
        """

        if name in self._kept:
            return self._kept[name]
        record = self._record(name)
        digest = record["sha256"]
        size = record["size"]
        content = bytearray(size)
        hasher = hashlib.sha256()
        filled = 0
        try:
            with (
                _payload_file(self._root, digest).open("rb", buffering=0) as stream,
                memoryview(content) as view,
            ):
                while filled < size:
                    piece = view[filled : filled + _READ_PIECE_BYTES]
                    count = stream.readinto(piece)
                    if not count:
                        break
                    hasher.update(piece[:count])
                    filled += count
                surplus = stream.read(1)
        except OSError as error:
            raise self._failed(
                digest, _unreadable_payload(self.path.name, name, digest)
            ) from error
        if filled != size or surplus or hasher.hexdigest() != digest:
            raise self._failed(
                digest, _failed_payload_check(self.path.name, name, digest)
            )
        self._passed(name, digest)
        if self._keep_prefix is not None and name.startswith(self._keep_prefix):
            self._kept[name] = content
        return content

    def read_bytes(self, name: str) -> bytes:
        """One payload as ``bytes``, read once and checked."""

        record = self._record(name)
        digest = record["sha256"]
        try:
            with _payload_file(self._root, digest).open("rb", buffering=0) as stream:
                content = stream.readall()
        except OSError as error:
            raise self._failed(
                digest, _unreadable_payload(self.path.name, name, digest)
            ) from error
        if (
            len(content) != record["size"]
            or hashlib.sha256(content).hexdigest() != digest
        ):
            raise self._failed(
                digest, _failed_payload_check(self.path.name, name, digest)
            )
        self._passed(name, digest)
        return content

    def array(self, name: str, *, label: str) -> np.ndarray:
        """One ``.npy`` payload as a writable array over the bytes read."""

        content = self.read(name)
        try:
            dtype, shape, offset = _npy_layout(content)
        except (
            ValueError,
            TypeError,
            SyntaxError,
            MemoryError,
            RecursionError,
        ) as error:
            raise StoreCorrupt(f"Stored array {label!r} cannot be decoded.") from error
        if dtype.hasobject:
            raise StoreCorrupt(f"Stored array {label!r} is not a pickle-free ndarray.")
        count = math.prod(shape)
        try:
            if count == 0 or dtype.itemsize == 0:
                return np.empty(shape, dtype=dtype)
            return np.frombuffer(
                content, dtype=dtype, count=count, offset=offset
            ).reshape(shape)
        except ValueError as error:  # a shape numpy cannot hold
            raise StoreCorrupt(f"Stored array {label!r} cannot be decoded.") from error

    def json(self, name: str, *, label: str) -> Any:
        return _json_from_bytes(self.read(name), label=label)

    def contents(self, prefix: str) -> list[tuple[str, tuple[bytearray]]]:
        """Every payload under ``prefix``: its name less the prefix and its
        bytes, in sorted order. Read with ``keep_prefix`` equal to ``prefix``,
        so a payload already read is not read again."""

        names = sorted(
            (name for name in self._payloads if name.startswith(prefix)),
            key=_name_order,
        )
        return [(name.removeprefix(prefix), (self.read(name),)) for name in names]

    def check_unread(self) -> None:
        """Check the SHA-256 of every payload the load had no use for.

        An object as the store writes it has none, so this reads nothing; an
        object with a payload no decoder reads is still refused if that
        payload is damaged.
        """

        for name, record in self._payloads.items():
            if name not in self._read:
                _check_payload_digest(
                    self._root,
                    self.path.name,
                    name,
                    record,
                    self._checked_digests,
                )
                self._read.add(name)


def _dtype_matches_declared(dtype: object, token: str) -> bool:
    if token == "string":
        return isinstance(dtype, pd.StringDtype) and str(dtype) == "string"
    return str(dtype) == token


def _string_dtype(spec: Mapping[str, Any]) -> pd.StringDtype:
    storage = spec.get("string_storage")
    marker = spec.get("string_na_marker")
    if storage not in {"python", "pyarrow"} or marker not in {"pd_na", "nan"}:
        raise StoreCorrupt("Stored string dtype metadata is malformed.")
    na_value = pd.NA if marker == "pd_na" else np.nan
    try:
        return pd.StringDtype(storage=storage, na_value=na_value)
    except ImportError as error:
        raise StoreUnavailable(
            f"Stored string data requires pandas string storage {storage!r}."
        ) from error
    except TypeError as error:  # pandas without explicit NA-marker support
        if marker == "nan":
            raise StoreUnavailable(
                "This pandas version cannot restore the stored string NA policy."
            ) from error
        try:
            return pd.StringDtype(storage=storage)
        except ImportError as nested:
            raise StoreUnavailable(
                f"Stored string data requires pandas string storage {storage!r}."
            ) from nested


def _encode_object_values(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ``object-scalars-v1`` offsets and bytes, one value at a time.

    For an object column that holds anything but ``str`` values; a column of
    strings alone takes ``text_buffers.tagged_string_buffers``, which gives
    the same arrays. Raises what ``_encode_object_scalar`` raises.
    """

    offsets = np.empty(len(values) + 1, dtype=np.int64)
    offsets[0] = 0
    payload = bytearray()
    for index, value in enumerate(values):
        payload.extend(_encode_object_scalar(value))
        offsets[index + 1] = len(payload)
    return offsets, np.frombuffer(payload, dtype=np.uint8)


def _encode_object_scalar(value: object) -> bytes:
    if value is None:
        return bytes([_TAG_NONE])
    if value is pd.NA:
        return bytes([_TAG_PD_NA])
    if value is pd.NaT:
        return bytes([_TAG_PD_NAT])
    if isinstance(value, (bool, np.bool_)):
        return bytes([_TAG_TRUE if bool(value) else _TAG_FALSE])
    if isinstance(value, (np.timedelta64, np.datetime64)):
        # timedelta64 subclasses signedinteger at runtime; letting it reach the
        # integer branch would drop the unit and collide with a plain int.
        raise TypeError(
            "Object columns may not carry numpy datetime64 or timedelta64 leaves; "
            f"found {type(value).__name__}."
        )
    if isinstance(value, (int, np.integer)):
        return bytes([_TAG_INTEGER]) + str(int(value)).encode("ascii")
    if isinstance(value, (float, np.floating)):
        return bytes([_TAG_FLOAT64]) + struct.pack("<d", float(value))
    if isinstance(value, str):
        return bytes([_TAG_STRING]) + value.encode("utf-8")
    if isinstance(value, (bytes, np.bytes_)):
        return bytes([_TAG_BYTES]) + bytes(value)
    raise TypeError(
        "Object columns may contain only null sentinels, bool, int, float, "
        f"str, or bytes; found {type(value).__name__}."
    )


def _decode_object_chunks(
    offsets: np.ndarray, payload: np.ndarray, *, label: str
) -> np.ndarray:
    raw = payload.tobytes()
    _validate_offsets(offsets, len(raw), label=label, require_nonempty=True)
    values = np.empty(len(offsets) - 1, dtype=object)
    for index, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        chunk = raw[int(start) : int(stop)]
        tag, body = chunk[0], chunk[1:]
        try:
            if tag == _TAG_NONE and not body:
                value: object = None
            elif tag == _TAG_PD_NA and not body:
                value = pd.NA
            elif tag == _TAG_PD_NAT and not body:
                value = pd.NaT
            elif tag == _TAG_FALSE and not body:
                value = False
            elif tag == _TAG_TRUE and not body:
                value = True
            elif tag == _TAG_INTEGER:
                value = int(body.decode("ascii"))
            elif tag == _TAG_FLOAT64 and len(body) == 8:
                value = struct.unpack("<d", body)[0]
            elif tag == _TAG_STRING:
                value = body.decode("utf-8")
            elif tag == _TAG_BYTES:
                value = body
            else:
                raise ValueError
        except (UnicodeDecodeError, ValueError) as error:
            raise StoreCorrupt(
                f"Stored object scalar {label}[{index}] is malformed."
            ) from error
        values[index] = value
    return values


def _validate_offsets(
    offsets: np.ndarray,
    payload_length: int,
    *,
    label: str,
    require_nonempty: bool = False,
) -> None:
    invalid = (
        offsets.ndim != 1
        or offsets.dtype != np.dtype(np.int64)
        or len(offsets) < 1
        or offsets[0] != 0
        or offsets[-1] != payload_length
        or (np.diff(offsets) < (1 if require_nonempty else 0)).any()
    )
    if invalid:
        raise StoreCorrupt(f"Stored offsets for {label!r} are malformed.")


def _write_series(
    writer: _StagedPayloads, prefix: str, series: pd.Series
) -> dict[str, object]:
    """Write ``series``'s files under ``prefix`` and return its specification."""

    if not isinstance(series, pd.Series):
        raise TypeError(f"Expected pandas Series, got {type(series).__name__}.")
    dtype = series.dtype
    spec: dict[str, object] = {
        "length": len(series),
        "pandas_dtype": str(dtype),
    }
    if isinstance(dtype, pd.BooleanDtype):
        values, mask = nullable_boolean_values_and_mask(series)
        writer.write_array(f"{prefix}values.npy", values)
        writer.write_array(f"{prefix}mask.npy", mask)
        return {**spec, "encoding": _ENCODING_NULLABLE_BOOLEAN}
    if (
        isinstance(dtype, pd.api.extensions.ExtensionDtype)
        and isinstance(dtype, pd.api.extensions.ExtensionDtype)
        and pd.api.types.is_integer_dtype(dtype)
    ):
        numpy_dtype = getattr(dtype, "numpy_dtype", None)
        if numpy_dtype is None:
            raise TypeError(f"Unsupported nullable integer dtype {dtype!s}.")
        mask = series.isna().to_numpy(dtype=np.bool_, copy=False)
        values = series.to_numpy(dtype=numpy_dtype, na_value=0, copy=True)
        values[mask] = 0
        writer.write_array(f"{prefix}values.npy", values)
        writer.write_array(f"{prefix}mask.npy", mask)
        return {**spec, "encoding": _ENCODING_NULLABLE_INTEGER}
    if isinstance(dtype, pd.StringDtype):
        offsets, payload, mask = text_buffers.string_buffers(series)
        writer.write_array(f"{prefix}values.npy", payload)
        writer.write_array(f"{prefix}offsets.npy", offsets)
        writer.write_array(f"{prefix}mask.npy", mask)
        return {
            **spec,
            "encoding": _ENCODING_UTF8,
            "string_storage": dtype.storage,
            "string_na_marker": "pd_na" if dtype.na_value is pd.NA else "nan",
        }
    if pd.api.types.is_object_dtype(dtype):
        encoded = text_buffers.tagged_string_buffers(series)
        if encoded is None:
            encoded = _encode_object_values(series.to_numpy(dtype=object, copy=False))
        offsets, payload = encoded
        writer.write_array(f"{prefix}values.npy", payload)
        writer.write_array(f"{prefix}offsets.npy", offsets)
        return {**spec, "encoding": _ENCODING_OBJECT}
    if isinstance(dtype, pd.CategoricalDtype) or isinstance(dtype, pd.DatetimeTZDtype):
        raise TypeError(f"ContentStore does not support dtype {dtype!s}.")
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        raise TypeError(f"ContentStore does not support extension dtype {dtype!s}.")
    values = series.to_numpy(copy=False)
    if values.dtype.hasobject:
        raise TypeError(f"ContentStore cannot persist dtype {dtype!s} without pickle.")
    writer.write_array(f"{prefix}values.npy", values)
    return {**spec, "encoding": _ENCODING_NUMPY}


def _read_series(
    reader: _RecordedPayloads, prefix: str, spec: Mapping[str, Any], *, label: str
) -> pd.Series:
    """Restore the series whose files are under ``prefix``."""

    length = spec.get("length")
    pandas_dtype = spec.get("pandas_dtype")
    encoding = spec.get("encoding")
    if type(length) is not int or length < 0 or not isinstance(pandas_dtype, str):
        raise StoreCorrupt(f"Stored series specification for {label!r} is malformed.")
    try:
        if encoding == _ENCODING_NUMPY:
            values = reader.array(f"{prefix}values.npy", label=f"{label}.values")
            if values.ndim != 1:
                raise StoreCorrupt(f"Stored series {label!r} is not one-dimensional.")
            series = pd.Series(values, copy=False)
        elif encoding == _ENCODING_NULLABLE_BOOLEAN:
            values = reader.array(f"{prefix}values.npy", label=f"{label}.values")
            mask = _load_mask(reader, f"{prefix}mask.npy", length=length, label=label)
            if values.ndim != 1 or values.dtype != np.dtype(np.bool_):
                raise StoreCorrupt(f"Stored nullable boolean {label!r} has bad values.")
            if len(values) != length or values[mask].any():
                raise StoreCorrupt(
                    f"Stored nullable boolean {label!r} has noncanonical null bits."
                )
            series = pd.Series(pd.arrays.BooleanArray(values, mask, copy=False))
        elif encoding == _ENCODING_NULLABLE_INTEGER:
            values = reader.array(f"{prefix}values.npy", label=f"{label}.values")
            mask = _load_mask(reader, f"{prefix}mask.npy", length=length, label=label)
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
                raise StoreCorrupt(f"Stored nullable integer {label!r} has bad values.")
            if len(values) != length or (values[mask] != 0).any():
                raise StoreCorrupt(
                    f"Stored nullable integer {label!r} has noncanonical null bits."
                )
            array = pd.array(values, dtype=pandas_dtype)
            array[mask] = pd.NA
            series = pd.Series(array)
        elif encoding == _ENCODING_UTF8:
            payload = reader.array(f"{prefix}values.npy", label=f"{label}.values")
            offsets = reader.array(f"{prefix}offsets.npy", label=f"{label}.offsets")
            mask = _load_mask(reader, f"{prefix}mask.npy", length=length, label=label)
            if payload.ndim != 1 or payload.dtype != np.dtype(np.uint8):
                raise StoreCorrupt(f"Stored UTF-8 payload {label!r} is not bytes.")
            _validate_offsets(offsets, len(payload), label=label)
            if len(offsets) != length + 1:
                raise StoreCorrupt(f"Stored UTF-8 offsets {label!r} have bad length.")
            dtype = _string_dtype(spec)
            try:
                series = text_buffers.strings_from_buffers(
                    offsets, payload, mask, dtype
                )
            except ValueError as error:
                raise StoreCorrupt(
                    f"Stored UTF-8 series {label!r} is invalid: {error}."
                ) from error
        elif encoding == _ENCODING_OBJECT:
            series = _read_object_series(reader, prefix, label=label)
        else:
            raise StoreUnavailable(
                f"Stored series {label!r} needs unavailable encoding {encoding!r}."
            )
    except StoreError:
        raise
    except ImportError as error:
        raise StoreUnavailable(
            f"A dependency needed to restore {label!r} is unavailable."
        ) from error
    except (TypeError, ValueError, OverflowError) as error:
        raise StoreCorrupt(
            f"Stored series {label!r} cannot be reconstructed."
        ) from error
    if len(series) != length or str(series.dtype) != pandas_dtype:
        raise StoreCorrupt(
            f"Stored series {label!r} restored as {series.dtype!s}/{len(series)}, "
            f"not {pandas_dtype}/{length}."
        )
    return series


def _read_object_series(
    reader: _RecordedPayloads, prefix: str, *, label: str
) -> pd.Series:
    """Read an ``object-scalars-v1`` series, without the per-value loop if able.

    A column of strings alone is read from its arrays at once. Any other, and
    a column whose bytes aren't valid UTF-8, goes through
    ``_decode_object_chunks``, which names the value at fault.

    ``strings_from_tagged_buffers`` rewrites the arrays it is given, and the
    arrays ``reader`` returns lie over the bytes it read, which it may keep
    to hash later (a column's ids). So it is given copies, and the per-value
    loop reads the arrays as stored without a second read of the files.
    """

    payload = reader.array(f"{prefix}values.npy", label=f"{label}.values")
    offsets = reader.array(f"{prefix}offsets.npy", label=f"{label}.offsets")
    if payload.ndim != 1 or payload.dtype != np.dtype(np.uint8):
        raise StoreCorrupt(f"Stored object payload {label!r} is not bytes.")
    _validate_offsets(offsets, len(payload), label=label, require_nonempty=True)
    if text_buffers._holds_only_strings(offsets, payload, "object"):
        series = text_buffers.strings_from_tagged_buffers(
            offsets.copy(), payload.copy(), "object"
        )
        if series is not None:
            return series
    objects = _decode_object_chunks(offsets, payload, label=label)
    return pd.Series(objects, dtype=object)


def _load_mask(
    reader: _RecordedPayloads, name: str, *, length: int, label: str
) -> np.ndarray:
    mask = reader.array(name, label=f"{label}.mask")
    if mask.ndim != 1 or mask.dtype != np.dtype(np.bool_) or len(mask) != length:
        raise StoreCorrupt(f"Stored null mask for {label!r} is malformed.")
    return mask


def _axis_name_payload(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("Axis names must be finite.")
        return value
    if isinstance(value, tuple):
        return {"tuple": [_axis_name_payload(item) for item in value]}
    raise TypeError(f"Unsupported axis-name type {type(value).__name__}.")


def _axis_name_from_payload(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict) and set(value) == {"tuple"}:
        items = value["tuple"]
        if isinstance(items, list):
            return tuple(_axis_name_from_payload(item) for item in items)
    raise StoreCorrupt("Stored axis name is malformed.")


def _write_index(
    writer: _StagedPayloads, prefix: str, index: pd.Index
) -> dict[str, object]:
    if isinstance(index, pd.MultiIndex):
        raise TypeError("ContentStore does not support MultiIndex.")
    base: dict[str, object] = {
        "dtype": str(index.dtype),
        "name": _axis_name_payload(index.name),
    }
    if isinstance(index, pd.RangeIndex):
        return {
            **base,
            "kind": "range",
            "start": index.start,
            "stop": index.stop,
            "step": index.step,
        }
    # The series keeps the index's dtype: without it, pandas' string inference
    # gives strings of an ``object`` index the ``str`` dtype, and the index
    # read back would not match the dtype recorded above.
    return {
        **base,
        "kind": "values",
        "series": _write_series(
            writer, prefix, pd.Series(index.array, dtype=index.dtype, copy=False)
        ),
    }


def _read_index(
    reader: _RecordedPayloads, prefix: str, spec: Mapping[str, Any], *, label: str
) -> pd.Index:
    name = _axis_name_from_payload(spec.get("name"))
    dtype = spec.get("dtype")
    if not isinstance(dtype, str):
        raise StoreCorrupt(f"Stored index {label!r} has no dtype.")
    if spec.get("kind") == "range":
        try:
            result: pd.Index = pd.RangeIndex(
                start=spec["start"], stop=spec["stop"], step=spec["step"], name=name
            )
        except (KeyError, TypeError, ValueError) as error:
            raise StoreCorrupt(f"Stored RangeIndex {label!r} is malformed.") from error
    elif spec.get("kind") == "values":
        series_spec = spec.get("series")
        if not isinstance(series_spec, dict):
            raise StoreCorrupt(f"Stored index {label!r} has no series spec.")
        series = _read_series(reader, prefix, series_spec, label=label)
        try:
            result = pd.Index(series.array, dtype=series.dtype, name=name)
        except (TypeError, ValueError) as error:
            raise StoreCorrupt(f"Stored index {label!r} cannot be restored.") from error
    else:
        raise StoreCorrupt(f"Stored index {label!r} has an unknown kind.")
    if str(result.dtype) != dtype:
        raise StoreCorrupt(
            f"Stored index {label!r} restored as {result.dtype!s}, not {dtype}."
        )
    return result


def _serialized_series_hash(
    spec: Mapping[str, object], files: Iterable[tuple[str, Sequence[Buffer]]]
) -> str:
    """SHA-256 of a series' specification and its files' names and bytes.

    ``files`` holds each file's name relative to the series' folder and its
    bytes, whole or in pieces. They are hashed in the order of their sorted
    paths, as when they were read back from the folder.
    """

    digest = hashlib.sha256(b"microcosm-graph/serialized-series/1\0")
    encoded_spec = _canonical_json(dict(spec))
    digest.update(len(encoded_spec).to_bytes(8, "little"))
    digest.update(encoded_spec)
    for name, pieces in sorted(files, key=lambda item: _name_order(item[0])):
        relative = name.encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        length = sum(memoryview(piece).nbytes for piece in pieces)
        digest.update(length.to_bytes(8, "little"))
        for piece in pieces:
            digest.update(piece)
    return digest.hexdigest()


class ContentStore:
    """A filesystem content store rooted at ``root``."""

    def __init__(
        self, root: Path, *, codecs: object | None = None, create: bool = True
    ) -> None:
        self.root = Path(root)
        self.objects = self.root / "objects"
        self.payloads = self.root / "payloads"
        self.tmp = self.root / "tmp"
        if codecs is not None and not (
            isinstance(codecs, Mapping) or callable(getattr(codecs, "get", None))
        ):
            raise TypeError("codecs must be a mapping, codec registry, or None.")
        self.codecs = codecs
        self._write_ledgers: list[set[str]] = []
        # Payload digests this instance has written or checked. A write
        # trusts an existing payload file only for these, and writes any
        # other again, over whatever bytes the file holds.
        self._checked_digests: set[str] = set()
        if create:
            self.objects.mkdir(parents=True, exist_ok=True)
            self.payloads.mkdir(parents=True, exist_ok=True)
            self.tmp.mkdir(parents=True, exist_ok=True)

    def object_path(self, key: str) -> Path:
        """Return the canonical directory for ``key`` without reading it."""

        key = _require_key(key)
        return self.objects / key[:2] / key

    def payload_path(self, key: str, name: str) -> Path:
        """Return the file that holds payload ``name`` of object ``key``.

        Reads the object's ``meta.json`` and checks its fields, not the
        payload file itself, which may be missing or damaged: this is for
        tests and tools that look at stored files. Several objects can name
        the same file.
        """

        metadata = _object_metadata(self.object_path(key))
        record = metadata["payloads"].get(name)
        if record is None:
            raise KeyError(f"Stored object {key} has no payload {name!r}.")
        return _payload_file(self.root, record["sha256"])

    def _verified(self, key: str, kind: str | None) -> dict[str, Any]:
        return _verified_meta(
            self.object_path(key),
            expected_kind=kind,
            checked_digests=self._checked_digests,
        )

    def _hashed(self, key: str, kind: str | None) -> dict[str, Any]:
        return _hashed_meta(
            self.object_path(key),
            expected_kind=kind,
            checked_digests=self._checked_digests,
        )

    def _reader(
        self,
        key: str,
        metadata: Mapping[str, Any],
        *,
        keep_prefix: str | None = None,
    ) -> _RecordedPayloads:
        return _RecordedPayloads(
            self.object_path(key),
            metadata,
            keep_prefix=keep_prefix,
            checked_digests=self._checked_digests,
        )

    def has(self, key: str) -> bool:
        """Whether an object path is visible.

        A malformed visible directory is still a hit; its loader raises
        :class:`StoreCorrupt` rather than silently treating corruption as a miss.
        """

        return self.object_path(key).exists()

    contains = has

    @contextmanager
    def recording_writes(self) -> Iterator[set[str]]:
        """Collect the key of every object published while this block is open.

        The set is one caller's record of what it, and nothing before it, put
        in this store, so it is the set that caller may take back out. A key
        an object already satisfied is absent from it: that object is not this
        caller's to remove. A key published over an existing object -- the
        write-only replacement path -- is present, because the object standing
        there now is this caller's.

        Blocks nest, and every open block sees every publication under it. The
        ledger is the store instance's, not a thread's: two callers sharing one
        instance share its publications, so a block held open across concurrent
        work collects that work too.
        """

        written: set[str] = set()
        self._write_ledgers.append(written)
        try:
            yield written
        finally:
            # By identity: two ledgers holding the same keys compare equal, and
            # `list.remove` would take the wrong one.
            for index in reversed(range(len(self._write_ledgers))):
                if self._write_ledgers[index] is written:
                    del self._write_ledgers[index]
                    break

    def _note_write(self, key: str) -> None:
        for ledger in self._write_ledgers:
            ledger.add(key)

    def evict(self, key: str) -> bool:
        """Remove one object, so this key is a miss again.

        Returns whether an object was there to remove, and removing one that
        is already gone is not an error: calling this twice on a key leaves
        the same store as calling it once. The object is renamed out of the
        tree before anything is deleted, so a reader sees the whole object or
        no object, never a partial one. The store has no reader lock, so a
        loader that already opened this object reads on against the renamed
        directory and one that has not sees the miss.

        This is for a writer taking its own writes back. Every object is
        content-addressed and derivable, so an eviction costs recomputation
        and never a wrong answer, but it is still removal: a key another run
        also published is a miss for that run too.

        The object's payload files stay under ``payloads/``, because other
        objects may name them. Nothing removes a payload file that no object
        names; a later write of the same bytes uses it again.
        """

        key = _require_key(key)
        destination = self.object_path(key)
        if not destination.exists():
            return False
        self.tmp.mkdir(parents=True, exist_ok=True)
        displaced = self.tmp / f"{uuid.uuid4().hex}-evicted"
        try:
            os.replace(destination, displaced)
        except FileNotFoundError:
            return False
        _fsync_directory(destination.parent)
        # The object is already invisible; a tree that will not delete is
        # tmp-directory litter, not a failed eviction.
        shutil.rmtree(displaced, ignore_errors=True)
        return True

    def metadata(self, key: str, *, kind: str | None = None) -> Mapping[str, Any]:
        """Return validated object metadata.

        Every payload is read once to check its SHA-256, so the metadata
        describes the files on disk byte for byte.
        """

        return self._hashed(key, kind)

    def check_metadata(self, key: str, *, kind: str) -> Mapping[str, Any]:
        """Return object metadata after checking its form, names and sizes.

        It reads no payload: each payload is a regular file of its recorded
        size, and the files on disk are the table's, but their contents are
        checked only when a loader or :meth:`metadata` reads them.
        """

        return self._verified(key, kind)

    def _put(
        self,
        key: str,
        kind: str,
        build: Callable[[_StagedPayloads], Mapping[str, object]],
        *,
        verify_existing: bool = True,
        validate_existing: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> Path:
        key = _require_key(key)
        destination = self.object_path(key)
        if verify_existing and destination.exists():
            existing = self._hashed(key, kind)
            if validate_existing is not None:
                validate_existing(existing)
            return destination
        published = True
        staging = self.tmp / uuid.uuid4().hex
        staging.mkdir(parents=False, exist_ok=False)
        try:
            writer = _StagedPayloads(
                staging,
                store_root=self.root,
                checked_digests=self._checked_digests,
            )
            # Each payload is published under payloads/ as it is written, so
            # the files are on disk before the meta.json that names them.
            details = dict(build(writer))
            reserved = {"format", "key", "kind", "payloads"}.intersection(details)
            if reserved:
                raise ValueError(f"Store object details use reserved keys: {reserved}.")
            writer.check_staging_empty()
            metadata = {
                "format": _STORE_FORMAT,
                "key": key,
                "kind": kind,
                **details,
                "payloads": writer.table(),
            }
            _write_json(staging / "meta.json", metadata)
            _fsync_directory(staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            _fsync_directory(destination.parent)
            try:
                os.replace(staging, destination)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                if verify_existing:
                    if not destination.exists():
                        raise
                    existing = self._hashed(key, kind)
                    if validate_existing is not None:
                        validate_existing(existing)
                    # The object standing here is the incumbent's, not ours.
                    published = False
                else:
                    self._replace_write_only_collision(staging, destination)
            if published:
                self._note_write(key)
            _fsync_directory(destination.parent)
            return destination
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def _replace_write_only_collision(self, staging: Path, destination: Path) -> None:
        """Publish ``staging`` over a non-empty directory without reading it.

        POSIX cannot replace a non-empty directory directly.  Move the complete
        incumbent aside, publish the already-fsynced staging directory, and
        roll the incumbent back if publication raises.  Readers may observe a
        brief miss between the two renames, but can never observe a partial
        object, and a handled interruption leaves the complete incumbent in
        place.
        """

        displaced = self.tmp / f"{uuid.uuid4().hex}-incumbent"
        try:
            os.replace(destination, displaced)
        except FileNotFoundError:
            # A concurrent writer removed the object after the collision.  The
            # normal atomic publication path is valid again.
            os.replace(staging, destination)
            return
        try:
            os.replace(staging, destination)
        except BaseException:
            try:
                os.replace(displaced, destination)
            except OSError as rollback_error:
                raise RuntimeError(
                    f"Could not restore displaced store object {destination}."
                ) from rollback_error
            raise
        finally:
            if displaced.exists():
                shutil.rmtree(displaced)

    def put_column(
        self,
        key: str,
        series: pd.Series,
        *,
        declared_dtype: str,
        entity_ids: pd.Index | pd.Series | np.ndarray | None = None,
        node_key: str | None = None,
        verify_existing: bool = True,
    ) -> Path:
        """Atomically store one declared graph column.

        ``entity_ids`` defaults to the Series index and is stored separately so
        cache hits recover the exact id-indexed result.  Its serialized hash is
        recorded in ``meta.json``.
        """

        if declared_dtype not in _DECLARED_DTYPES:
            raise ValueError(f"Unknown declared dtype token {declared_dtype!r}.")
        if not isinstance(series, pd.Series):
            raise TypeError(
                f"series must be a pandas Series, got {type(series).__name__}."
            )
        if not _dtype_matches_declared(series.dtype, declared_dtype):
            raise TypeError(
                f"Column dtype {series.dtype!s} is not declared dtype {declared_dtype!r}."
            )
        if entity_ids is None:
            ids = series.index
        elif isinstance(entity_ids, pd.Series):
            ids = pd.Index(entity_ids.array, name=entity_ids.name)
        else:
            ids = pd.Index(entity_ids)
        if len(ids) != len(series):
            raise ValueError("entity_ids must have one value per stored column row.")
        bound_node_key = node_key

        def build(writer: _StagedPayloads) -> Mapping[str, object]:
            value_spec = _write_series(writer, "", series.reset_index(drop=True))
            # The ids hash is taken from the bytes written, not read back.
            writer.keep_contents("ids/")
            ids_spec = _write_index(writer, "ids/", ids)
            entity_hash = _serialized_series_hash(
                ids_spec["series"] if ids_spec["kind"] == "values" else ids_spec,
                writer.contents("ids/"),
            )
            return {
                "declared_dtype": declared_dtype,
                "pandas_dtype": str(series.dtype),
                "length": len(series),
                "entity_id_hash": entity_hash,
                "node_key": bound_node_key,
                "values": value_spec,
                "ids": ids_spec,
            }

        return self._put(key, "column", build, verify_existing=verify_existing)

    write_column = put_column

    def load_column(
        self,
        key: str,
        *,
        declared_dtype: str | None = None,
        entity_ids: pd.Index | pd.Series | np.ndarray | None = None,
        node_key: str | None = None,
    ) -> pd.Series:
        """Load and validate an id-indexed stored column."""

        metadata = self._verified(key, "column")
        stored_dtype = metadata.get("declared_dtype")
        if stored_dtype not in _DECLARED_DTYPES:
            raise StoreCorrupt(f"Stored column {key} has an invalid dtype token.")
        if declared_dtype is not None and stored_dtype != declared_dtype:
            raise StoreCorrupt(
                f"Stored column {key} declares {stored_dtype!r}, not {declared_dtype!r}."
            )
        if node_key is not None and metadata.get("node_key") != node_key:
            raise StoreCorrupt(f"Stored column {key} belongs to a different node.")
        value_spec = metadata.get("values")
        ids_spec = metadata.get("ids")
        if not isinstance(value_spec, dict) or not isinstance(ids_spec, dict):
            raise StoreCorrupt(f"Stored column {key} lacks series metadata.")
        # The ids' files are kept as read, so their hash reads nothing again.
        reader = self._reader(key, metadata, keep_prefix="ids/")
        values = _read_series(reader, "", value_spec, label=f"column {key}")
        ids = _read_index(reader, "ids/", ids_spec, label=f"column {key} ids")
        expected_hash = metadata.get("entity_id_hash")
        actual_hash = _serialized_series_hash(
            ids_spec["series"] if ids_spec.get("kind") == "values" else ids_spec,
            reader.contents("ids/"),
        )
        if expected_hash != actual_hash:
            raise StoreCorrupt(f"Stored column {key} entity-id hash is invalid.")
        if len(values) != len(ids) or metadata.get("length") != len(values):
            raise StoreCorrupt(f"Stored column {key} values and ids do not align.")
        if str(values.dtype) != metadata.get(
            "pandas_dtype"
        ) or not _dtype_matches_declared(values.dtype, stored_dtype):
            raise StoreCorrupt(f"Stored column {key} did not preserve its dtype.")
        if entity_ids is not None:
            if isinstance(entity_ids, pd.Series):
                expected_ids = pd.Index(entity_ids.array, name=entity_ids.name)
            else:
                expected_ids = pd.Index(entity_ids)
            if not ids.identical(expected_ids):
                raise StoreCorrupt(f"Stored column {key} has different entity ids.")
        reader.check_unread()
        values.index = ids
        return values

    read_column = load_column

    def put_frame(
        self,
        key: str,
        frame: Frame,
        *,
        node_key: str | None = None,
        verify_existing: bool = True,
    ) -> Path:
        """Atomically persist a complete Frame population version."""

        if not isinstance(frame, Frame):
            raise TypeError(f"frame must be a Frame, got {type(frame).__name__}.")
        frame.revalidate()
        bound_node_key = key if node_key is None else node_key
        metadata_sha256 = hashlib.sha256(
            _canonical_json(_encode_frame_metadata(frame.metadata))
        ).hexdigest()

        def validate_existing(metadata: Mapping[str, Any]) -> None:
            if metadata.get("frame_format") != _FRAME_FORMAT:
                raise StoreUnavailable(
                    "Stored frame predates complete metadata storage."
                )
            if metadata.get("frame_metadata_sha256") != metadata_sha256:
                raise StoreCorrupt(
                    "The same frame key cannot carry different metadata."
                )

        def build(writer: _StagedPayloads) -> Mapping[str, object]:
            _write_frame(writer, frame)
            return {
                "frame_format": _FRAME_FORMAT,
                "node_key": bound_node_key,
                "frame_metadata_sha256": metadata_sha256,
            }

        return self._put(
            key,
            "frame",
            build,
            verify_existing=verify_existing,
            validate_existing=validate_existing,
        )

    write_frame = put_frame

    def load_frame(self, key: str, *, node_key: str | None = None) -> Frame:
        """Load a complete, content-verified Frame population version."""

        metadata = self._verified(key, "frame")
        if node_key is not None and metadata.get("node_key") != node_key:
            raise StoreCorrupt(f"Stored frame {key} belongs to a different node.")
        return _read_frame(self._reader(key, metadata), metadata)

    read_frame = load_frame

    @staticmethod
    def load_frame_path(path: Path) -> Frame:
        """Load a frame from its object directory (the ``frame-store`` codec).

        The directory, ``<root>/objects/<key[:2]>/<key>``, holds only
        ``meta.json``; its payload files are under ``<root>/payloads/``, so
        the frame is read through the store at ``<root>``.
        """

        object_path = Path(path)
        if object_path.parent.parent.name != "objects":
            raise StoreCorrupt(
                f"Stored frame path {object_path} is not an object folder of a "
                "content store (<root>/objects/<key[:2]>/<key>)."
            )
        store = ContentStore(object_path.parents[2], create=False)
        try:
            canonical = store.object_path(object_path.name)
        except ValueError as error:
            raise StoreCorrupt(
                f"Stored frame path {object_path} is not named by a store key."
            ) from error
        if canonical != object_path:
            raise StoreCorrupt(
                f"Stored frame path {object_path} is not where its store keeps "
                f"key {object_path.name}."
            )
        return store.load_frame(object_path.name)

    def put_bytes(
        self,
        key: str,
        payload: bytes,
        *,
        node_key: str | None = None,
        verify_existing: bool = True,
    ) -> Path:
        """Store one opaque, content-validated byte artifact."""

        if not isinstance(payload, bytes):
            raise TypeError("Opaque store payloads must be bytes.")

        def build(writer: _StagedPayloads) -> Mapping[str, object]:
            writer.write_bytes("payload.bin", payload)
            return {"node_key": key if node_key is None else node_key}

        return self._put(key, "bytes", build, verify_existing=verify_existing)

    def load_bytes(self, key: str) -> bytes:
        """Load one opaque byte artifact."""

        reader = self._reader(key, self._verified(key, "bytes"))
        payload = reader.read_bytes("payload.bin")
        reader.check_unread()
        return payload

    def put_json(
        self,
        key: str,
        payload: Mapping[str, object],
        *,
        kind: str = "json",
        node_key: str | None = None,
        verify_existing: bool = True,
    ) -> Path:
        """Store a canonical JSON object, useful for node receipts/indexes."""

        if not isinstance(payload, Mapping):
            raise TypeError("JSON store payloads must be mappings.")
        normalized = json.loads(_canonical_json(dict(payload)))

        def build(writer: _StagedPayloads) -> Mapping[str, object]:
            writer.write_json("payload.json", normalized)
            return {"node_key": key if node_key is None else node_key}

        return self._put(key, kind, build, verify_existing=verify_existing)

    def load_json(self, key: str, *, kind: str = "json") -> dict[str, object]:
        """Load a canonical JSON object."""

        reader = self._reader(key, self._verified(key, kind))
        payload = reader.json("payload.json", label=f"JSON payload {key}")
        if not isinstance(payload, dict):
            raise StoreCorrupt(f"Stored JSON payload {key} is not an object.")
        reader.check_unread()
        return payload


def _schema_payload(schema: EntitySchema) -> dict[str, object]:
    return {
        "person_entity": schema.person_entity,
        "group_entities": list(schema.group_entities),
        "links": [
            {
                "name": link.name,
                "left_entity": link.left_entity,
                "right_entity": link.right_entity,
            }
            for link in schema.links
        ],
    }


def _encode_frame_metadata(value: object) -> object:
    """Preserve Frame metadata kinds without pickle or lossy scalar coercion."""
    if isinstance(value, Mapping):
        return [
            "mapping",
            [[key, _encode_frame_metadata(item)] for key, item in value.items()],
        ]
    if isinstance(value, tuple):
        return ["tuple", [_encode_frame_metadata(item) for item in value]]
    if isinstance(value, frozenset):
        return [
            "frozenset",
            sorted(
                (_encode_frame_metadata(item) for item in value), key=_canonical_json
            ),
        ]
    if isinstance(value, float):
        # Binary float bytes preserve signed zero and any allowed NaN payload.
        return ["float64", struct.pack(">d", value).hex()]
    if value is None or isinstance(value, (str, int, bool)):
        return ["scalar", value]
    raise TypeError(f"Unsupported Frame metadata value {type(value).__name__}.")


def _decode_frame_metadata(encoded: object) -> object:
    try:
        if not isinstance(encoded, list) or len(encoded) != 2:
            raise ValueError
        kind, value = encoded
        if kind == "mapping" and isinstance(value, list):
            result = {}
            for pair in value:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError
                key, item = pair
                if not isinstance(key, str) or not key or key in result:
                    raise ValueError
                result[key] = _decode_frame_metadata(item)
            return result
        if kind in ("tuple", "frozenset") and isinstance(value, list):
            items = [_decode_frame_metadata(item) for item in value]
            if kind == "tuple":
                return tuple(items)
            # Frame admits hashable frozen mappings, including inside tuple
            # members. Reapply its recursive freezing before building a set.
            return frozenset(
                _freeze_metadata_value(item, path="stored metadata[]") for item in items
            )
        if (
            kind == "float64"
            and isinstance(value, str)
            and re.fullmatch(r"[0-9a-f]{16}", value)
        ):
            return struct.unpack(">d", bytes.fromhex(value))[0]
        if kind == "scalar" and (value is None or type(value) in (str, int, bool)):
            return value
        raise ValueError
    except (ValueError, TypeError, KeyError, struct.error) as error:
        raise StoreCorrupt("Stored Frame metadata is malformed.") from error


def _write_frame(writer: _StagedPayloads, frame: Frame) -> None:
    writer.write_json("schema.json", _schema_payload(frame.schema))
    table_specs: list[dict[str, object]] = []
    table_rows = [
        *(("entity", entity, frame.table(entity)) for entity in frame.entities),
        *(("link", name, frame.link(name)) for name in frame.links),
    ]
    for table_index, (role, name, table) in enumerate(table_rows):
        if any(not isinstance(column, str) for column in table.columns):
            raise TypeError(f"Frame table {name!r} must use string column names.")
        table_root = f"tables/t{table_index:05d}/"
        columns: list[dict[str, object]] = []
        for column_index, column in enumerate(table.columns):
            series_spec = _write_series(
                writer, f"{table_root}columns/c{column_index:05d}/", table[column]
            )
            columns.append({"name": column, "series": series_spec})
        table_specs.append(
            {
                "name": name,
                "role": role,
                "index": _write_index(writer, f"{table_root}index/", table.index),
                "columns_name": _axis_name_payload(table.columns.name),
                "columns": columns,
            }
        )

    weight_specs: list[dict[str, object]] = []
    for weight_index, entity in enumerate(frame.weighted_entities):
        weights = frame.weights_for(entity)
        filename = f"weights/w{weight_index:05d}.npy"
        writer.write_array(filename, weights.values)
        weight_specs.append(
            {"entity": entity, "kind": weights.kind.value, "file": filename}
        )
    strata_spec = _write_series(writer, "strata/", frame.strata)
    mass_log = [
        {
            "entity": record.entity,
            "old_total": record.old_total,
            "new_total": record.new_total,
            "declared_factor": record.declared_factor,
            "reason": record.reason,
        }
        for record in frame.mass_log
    ]
    writer.write_json(
        "frame.json",
        {
            "format": _FRAME_FORMAT,
            "tables": table_specs,
            "weights": weight_specs,
            "strata": strata_spec,
            "mass_log": mass_log,
            "metadata": _encode_frame_metadata(frame.metadata),
        },
    )


def _read_schema(reader: _RecordedPayloads) -> EntitySchema:
    payload = reader.json("schema.json", label="frame schema")
    if not isinstance(payload, dict):
        raise StoreCorrupt("Stored frame schema is not an object.")
    groups = payload.get("group_entities")
    links_payload = payload.get("links")
    if not isinstance(groups, list) or not isinstance(links_payload, list):
        raise StoreCorrupt("Stored frame schema groups/links are malformed.")
    try:
        links = tuple(
            LinkSpec(
                name=item["name"],
                left_entity=item["left_entity"],
                right_entity=item["right_entity"],
            )
            for item in links_payload
            if isinstance(item, dict)
        )
        if len(links) != len(links_payload):
            raise ValueError("non-object link")
        return EntitySchema(
            person_entity=payload["person_entity"],
            group_entities=tuple(groups),
            links=links,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise StoreCorrupt("Stored frame schema is invalid.") from error


def _read_frame(reader: _RecordedPayloads, metadata: Mapping[str, Any]) -> Frame:
    if metadata.get("frame_format") != _FRAME_FORMAT:
        raise StoreUnavailable(
            f"Stored frame requires unavailable codec {metadata.get('frame_format')!r}."
        )
    schema = _read_schema(reader)
    manifest = reader.json("frame.json", label="frame manifest")
    if not isinstance(manifest, dict) or manifest.get("format") != _FRAME_FORMAT:
        raise StoreCorrupt("Stored frame manifest is invalid.")
    raw_tables = manifest.get("tables")
    raw_weights = manifest.get("weights")
    strata_spec = manifest.get("strata")
    raw_mass_log = manifest.get("mass_log")
    raw_metadata = manifest.get("metadata")
    if hashlib.sha256(_canonical_json(raw_metadata)).hexdigest() != metadata.get(
        "frame_metadata_sha256"
    ):
        raise StoreCorrupt("Stored Frame metadata identity is missing or incorrect.")
    frame_metadata = _decode_frame_metadata(raw_metadata)
    if not isinstance(frame_metadata, Mapping):
        raise StoreCorrupt("Stored Frame metadata must be a mapping.")
    if not all(
        (
            isinstance(raw_tables, list),
            isinstance(raw_weights, list),
            isinstance(strata_spec, dict),
            isinstance(raw_mass_log, list),
        )
    ):
        raise StoreCorrupt("Stored frame manifest fields are malformed.")

    tables: dict[str, pd.DataFrame] = {}
    roles: dict[str, str] = {}
    for table_index, raw_table in enumerate(raw_tables):
        if not isinstance(raw_table, dict):
            raise StoreCorrupt("Stored frame table spec is not an object.")
        name = raw_table.get("name")
        role = raw_table.get("role")
        index_spec = raw_table.get("index")
        raw_columns = raw_table.get("columns")
        if (
            not isinstance(name, str)
            or role not in {"entity", "link"}
            or not isinstance(index_spec, dict)
            or not isinstance(raw_columns, list)
            or name in tables
        ):
            raise StoreCorrupt("Stored frame table metadata is malformed.")
        table_root = f"tables/t{table_index:05d}/"
        index = _read_index(
            reader, f"{table_root}index/", index_spec, label=f"{name}.index"
        )
        columns: dict[str, pd.Series] = {}
        for column_index, raw_column in enumerate(raw_columns):
            if not isinstance(raw_column, dict):
                raise StoreCorrupt("Stored frame column spec is not an object.")
            column = raw_column.get("name")
            series_spec = raw_column.get("series")
            if (
                not isinstance(column, str)
                or not isinstance(series_spec, dict)
                or column in columns
            ):
                raise StoreCorrupt("Stored frame column metadata is malformed.")
            series = _read_series(
                reader,
                f"{table_root}columns/c{column_index:05d}/",
                series_spec,
                label=f"{name}.{column}",
            )
            if len(series) != len(index):
                raise StoreCorrupt(
                    f"Stored frame column {name}.{column} is misaligned."
                )
            series.index = index
            columns[column] = series
        table = pd.DataFrame(columns, index=index, copy=False)
        table.columns.name = _axis_name_from_payload(raw_table.get("columns_name"))
        tables[name] = table
        roles[name] = role

    expected_entities = set(schema.entities)
    expected_links = {link.name for link in schema.links}
    if {name for name, role in roles.items() if role == "entity"} != expected_entities:
        raise StoreCorrupt("Stored frame entity tables do not match its schema.")
    if {name for name, role in roles.items() if role == "link"} != expected_links:
        raise StoreCorrupt("Stored frame link tables do not match its schema.")

    weights: dict[str, Weights] = {}
    for raw_weight in raw_weights:
        if not isinstance(raw_weight, dict):
            raise StoreCorrupt("Stored frame weight spec is not an object.")
        entity = raw_weight.get("entity")
        kind_value = raw_weight.get("kind")
        filename = raw_weight.get("file")
        if (
            not isinstance(entity, str)
            or not isinstance(kind_value, str)
            or not isinstance(filename, str)
            or entity in weights
            or entity not in tables
        ):
            raise StoreCorrupt("Stored frame weight metadata is malformed.")
        try:
            kind = WeightKind(kind_value)
        except ValueError as error:
            raise StoreCorrupt(
                f"Stored frame has unknown weight kind {kind_value!r}."
            ) from error
        values = reader.array(_safe_payload_name(filename), label=f"{entity} weights")
        if values.ndim != 1 or values.dtype != np.dtype(np.float64):
            raise StoreCorrupt(
                f"Stored weights for {entity!r} are not float64 vectors."
            )
        try:
            weights[entity] = Weights(values, kind)
        except (TypeError, ValueError) as error:
            raise StoreCorrupt(f"Stored weights for {entity!r} are invalid.") from error

    strata = _read_series(reader, "strata/", strata_spec, label="strata")
    person_index = tables[schema.person_entity].index
    if len(strata) != len(person_index):
        raise StoreCorrupt("Stored frame strata do not align to persons.")
    strata.index = person_index
    strata.name = "stratum"

    mass_log: list[MassChangeRecord] = []
    for raw_record in raw_mass_log:
        if not isinstance(raw_record, dict):
            raise StoreCorrupt("Stored frame mass record is not an object.")
        try:
            entity = raw_record["entity"]
            reason = raw_record["reason"]
            old_total = float(raw_record["old_total"])
            new_total = float(raw_record["new_total"])
            declared = raw_record.get("declared_factor")
            declared_factor = None if declared is None else float(declared)
            if not isinstance(entity, str) or not isinstance(reason, str):
                raise TypeError
            if not math.isfinite(old_total) or not math.isfinite(new_total):
                raise ValueError
            if declared_factor is not None and not math.isfinite(declared_factor):
                raise ValueError
            mass_log.append(
                MassChangeRecord(
                    entity=entity,
                    old_total=old_total,
                    new_total=new_total,
                    declared_factor=declared_factor,
                    reason=reason,
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise StoreCorrupt("Stored frame mass record is malformed.") from error
    reader.check_unread()
    try:
        return Frame(
            tables,
            schema,
            weights,
            strata,
            mass_log=tuple(mass_log),
            metadata=frame_metadata,
        )
    except ImportError as error:
        raise StoreUnavailable(
            "A dependency needed to restore the Frame is missing."
        ) from error
    except (TypeError, ValueError) as error:
        raise StoreCorrupt(
            f"Stored Frame violates Frame invariants: {error}"
        ) from error
