"""A reference copy of the graph content store's earlier writer.

Until `microcosm-graph-content-store-v2`, every object kept its payload files
inside its own folder, ``objects/<key[:2]>/<key>/``, beside ``meta.json``.
The store no longer writes that layout, but stores written before it still
exist, and ``python -m microcosm.graph.store_convert`` converts them. Tests
need such a store to convert, and the earlier payload tables to compare the
new ones with, so this module keeps a copy of the earlier writer: the
encoders, the payload table and the publication of ``store.py`` at
``d123fa4e4``, unchanged apart from names. It imports nothing private from
the store, so a later change to the store's own writer can't change it.

:class:`EarlierFormatStore` writes and checks objects in that layout. It
reads only metadata, JSON and bytes objects: enough for a graph run on an
empty store and for its run evidence, which read cache records and payload
tables. Loading a column or frame from it is refused.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import shutil
import struct
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

from microcosm.frame import EntitySchema, Frame, nullable_boolean_values_and_mask
from microcosm.graph.store import (
    ContentStore,
    StoreCorrupt,
    StoreMiss,
    StoreUnavailable,
)

EARLIER_STORE_FORMAT = "microcosm-graph-content-store-v1"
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


def canonical_json(value: object) -> bytes:
    """The store's JSON encoding: sorted keys, no spaces, UTF-8, finite."""
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(value)


def _write_json(path: Path, value: object) -> None:
    _write_bytes(path, canonical_json(value))


def _write_array(path: Path, values: np.ndarray) -> None:
    array = np.asarray(values)
    if array.dtype.hasobject:
        raise TypeError("ContentStore never persists object NumPy arrays.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _payload_table(root: Path) -> dict[str, dict[str, object]]:
    payloads: dict[str, dict[str, object]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise StoreCorrupt(f"Staged store payload cannot be a symlink: {path}.")
        if not path.is_file() or path.name == "meta.json":
            continue
        relative = path.relative_to(root).as_posix()
        payloads[relative] = {
            "sha256": _sha256_file(path),
            "size": path.stat().st_size,
        }
    return payloads


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_tree(root: Path) -> None:
    directories: list[Path] = []
    for directory, _children, files in os.walk(root):
        folder = Path(directory)
        directories.append(folder)
        for filename in files:
            descriptor = os.open(folder / filename, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    for directory in reversed(directories):
        _fsync_directory(directory)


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


def _dtype_matches_declared(dtype: object, token: str) -> bool:
    if token == "string":
        return isinstance(dtype, pd.StringDtype) and str(dtype) == "string"
    return str(dtype) == token


def _encode_offsets(chunks: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.empty(len(chunks) + 1, dtype=np.int64)
    offsets[0] = 0
    payload = bytearray()
    for index, chunk in enumerate(chunks):
        payload.extend(chunk)
        offsets[index + 1] = len(payload)
    return offsets, np.frombuffer(bytes(payload), dtype=np.uint8).copy()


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


def _write_series(root: Path, series: pd.Series) -> dict[str, object]:
    if not isinstance(series, pd.Series):
        raise TypeError(f"Expected pandas Series, got {type(series).__name__}.")
    dtype = series.dtype
    spec: dict[str, object] = {
        "length": len(series),
        "pandas_dtype": str(dtype),
    }
    if isinstance(dtype, pd.BooleanDtype):
        values, mask = nullable_boolean_values_and_mask(series)
        _write_array(root / "values.npy", values)
        _write_array(root / "mask.npy", mask)
        return {**spec, "encoding": _ENCODING_NULLABLE_BOOLEAN}
    if isinstance(dtype, pd.api.extensions.ExtensionDtype) and (
        pd.api.types.is_integer_dtype(dtype)
    ):
        numpy_dtype = getattr(dtype, "numpy_dtype", None)
        if numpy_dtype is None:
            raise TypeError(f"Unsupported nullable integer dtype {dtype!s}.")
        mask = series.isna().to_numpy(dtype=np.bool_, copy=False)
        values = series.to_numpy(dtype=numpy_dtype, na_value=0, copy=True)
        values[mask] = 0
        _write_array(root / "values.npy", values)
        _write_array(root / "mask.npy", mask)
        return {**spec, "encoding": _ENCODING_NULLABLE_INTEGER}
    if isinstance(dtype, pd.StringDtype):
        mask = series.isna().to_numpy(dtype=np.bool_, copy=False)
        chunks: list[bytes] = []
        for missing, value in zip(mask, series.astype(object), strict=True):
            if missing:
                chunks.append(b"")
            elif isinstance(value, str):
                chunks.append(value.encode("utf-8"))
            else:  # pragma: no cover - pandas StringDtype guarantees strings
                raise TypeError("StringDtype yielded a non-string value.")
        offsets, payload = _encode_offsets(chunks)
        _write_array(root / "values.npy", payload)
        _write_array(root / "offsets.npy", offsets)
        _write_array(root / "mask.npy", mask)
        return {
            **spec,
            "encoding": _ENCODING_UTF8,
            "string_storage": dtype.storage,
            "string_na_marker": "pd_na" if dtype.na_value is pd.NA else "nan",
        }
    if pd.api.types.is_object_dtype(dtype):
        chunks = [_encode_object_scalar(value) for value in series.to_numpy(object)]
        offsets, payload = _encode_offsets(chunks)
        _write_array(root / "values.npy", payload)
        _write_array(root / "offsets.npy", offsets)
        return {**spec, "encoding": _ENCODING_OBJECT}
    if isinstance(dtype, pd.CategoricalDtype) or isinstance(dtype, pd.DatetimeTZDtype):
        raise TypeError(f"ContentStore does not support dtype {dtype!s}.")
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        raise TypeError(f"ContentStore does not support extension dtype {dtype!s}.")
    values = series.to_numpy(copy=False)
    if values.dtype.hasobject:
        raise TypeError(f"ContentStore cannot persist dtype {dtype!s} without pickle.")
    _write_array(root / "values.npy", values)
    return {**spec, "encoding": _ENCODING_NUMPY}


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


def _write_index(root: Path, index: pd.Index) -> dict[str, object]:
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
    return {
        **base,
        "kind": "values",
        "series": _write_series(root, pd.Series(index.array, copy=False)),
    }


def _serialized_series_hash(root: Path, spec: Mapping[str, object]) -> str:
    digest = hashlib.sha256(b"microcosm-graph/serialized-series/1\0")
    encoded_spec = canonical_json(dict(spec))
    digest.update(len(encoded_spec).to_bytes(8, "little"))
    digest.update(encoded_spec)
    for path in sorted(
        candidate for candidate in root.rglob("*") if candidate.is_file()
    ):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "little"))
        digest.update(content)
    return digest.hexdigest()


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
                (_encode_frame_metadata(item) for item in value), key=canonical_json
            ),
        ]
    if isinstance(value, float):
        return ["float64", struct.pack(">d", value).hex()]
    if value is None or isinstance(value, (str, int, bool)):
        return ["scalar", value]
    raise TypeError(f"Unsupported Frame metadata value {type(value).__name__}.")


def _write_frame(root: Path, frame: Frame) -> None:
    _write_json(root / "schema.json", _schema_payload(frame.schema))
    table_specs: list[dict[str, object]] = []
    table_rows = [
        *(("entity", entity, frame.table(entity)) for entity in frame.entities),
        *(("link", name, frame.link(name)) for name in frame.links),
    ]
    for table_index, (role, name, table) in enumerate(table_rows):
        if any(not isinstance(column, str) for column in table.columns):
            raise TypeError(f"Frame table {name!r} must use string column names.")
        table_root = root / "tables" / f"t{table_index:05d}"
        columns: list[dict[str, object]] = []
        for column_index, column in enumerate(table.columns):
            series_spec = _write_series(
                table_root / "columns" / f"c{column_index:05d}", table[column]
            )
            columns.append({"name": column, "series": series_spec})
        table_specs.append(
            {
                "name": name,
                "role": role,
                "index": _write_index(table_root / "index", table.index),
                "columns_name": _axis_name_payload(table.columns.name),
                "columns": columns,
            }
        )

    weight_specs: list[dict[str, object]] = []
    for weight_index, entity in enumerate(frame.weighted_entities):
        weights = frame.weights_for(entity)
        filename = f"weights/w{weight_index:05d}.npy"
        _write_array(root / filename, weights.values)
        weight_specs.append(
            {"entity": entity, "kind": weights.kind.value, "file": filename}
        )
    strata_spec = _write_series(root / "strata", frame.strata)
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
    _write_json(
        root / "frame.json",
        {
            "format": _FRAME_FORMAT,
            "tables": table_specs,
            "weights": weight_specs,
            "strata": strata_spec,
            "mass_log": mass_log,
            "metadata": _encode_frame_metadata(frame.metadata),
        },
    )


def _load_json_file(path: Path, *, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise StoreCorrupt(f"Stored {label} is not readable canonical JSON.") from error


def earlier_verified_meta(
    path: Path, *, expected_kind: str | None = None
) -> dict[str, Any]:
    """The earlier store's check of one object folder, hashing every payload."""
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
    if metadata.get("format") != EARLIER_STORE_FORMAT:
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
    expected_names: set[str] = set()
    for raw_name, raw_record in raw_payloads.items():
        name = _safe_payload_name(raw_name)
        if not isinstance(raw_record, dict):
            raise StoreCorrupt(f"Payload record {name!r} is not an object.")
        payload_path = path / name
        if payload_path.is_symlink() or not payload_path.is_file():
            raise StoreCorrupt(
                f"Stored object {path.name} is missing payload {name!r}."
            )
        if (
            payload_path.stat().st_size != raw_record.get("size")
            or _sha256_file(payload_path) != raw_record.get("sha256")
        ):
            raise StoreCorrupt(
                f"Stored object {path.name}: payload {name!r} failed its "
                "size/SHA-256 check."
            )
        expected_names.add(name)
    actual_names = {
        candidate.relative_to(path).as_posix()
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate != metadata_path
    }
    if actual_names != expected_names:
        raise StoreCorrupt(
            f"Stored object {path.name} payload table differs from files on disk."
        )
    return metadata


class EarlierFormatStore(ContentStore):
    """A content store that writes `microcosm-graph-content-store-v1` objects.

    Its ``put_*`` methods are the earlier store's, and its ``metadata``,
    ``load_json`` and ``load_bytes`` read that layout, so ``run_graph`` on an
    empty store and the run's evidence work on it. Loading a column or frame
    is refused: no test needs the earlier decoder, and the converter is what
    makes such a store readable again.
    """

    def __init__(self, root: Path) -> None:
        super().__init__(root, create=False)
        self.objects.mkdir(parents=True, exist_ok=True)
        self.tmp.mkdir(parents=True, exist_ok=True)

    def _verified(self, key: str, kind: str | None) -> dict[str, Any]:
        return earlier_verified_meta(self.object_path(key), expected_kind=kind)

    def metadata(self, key: str, *, kind: str | None = None) -> Mapping[str, Any]:
        return self._verified(key, kind)

    def check_metadata(
        self, key: str, *, kind: str | None = None
    ) -> Mapping[str, Any]:
        return self._verified(key, kind)

    def load_json(self, key: str, *, kind: str = "json") -> dict[str, object]:
        self._verified(key, kind)
        payload = _load_json_file(
            self.object_path(key) / "payload.json", label=f"JSON payload {key}"
        )
        if not isinstance(payload, dict):
            raise StoreCorrupt(f"Stored JSON payload {key} is not an object.")
        return payload

    def load_bytes(self, key: str) -> bytes:
        self._verified(key, "bytes")
        return (self.object_path(key) / "payload.bin").read_bytes()

    def load_column(self, key: str, **_options: object) -> pd.Series:
        raise NotImplementedError("EarlierFormatStore does not decode columns.")

    def load_frame(self, key: str, **_options: object) -> Frame:
        raise NotImplementedError("EarlierFormatStore does not decode frames.")

    def _put_earlier(
        self,
        key: str,
        kind: str,
        build: Callable[[Path], Mapping[str, object]],
        *,
        verify_existing: bool = True,
        validate_existing: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> Path:
        destination = self.object_path(key)
        if verify_existing and destination.exists():
            existing = earlier_verified_meta(destination, expected_kind=kind)
            if validate_existing is not None:
                validate_existing(existing)
            return destination
        published = True
        staging = self.tmp / uuid.uuid4().hex
        staging.mkdir(parents=False, exist_ok=False)
        try:
            details = dict(build(staging))
            reserved = {"format", "key", "kind", "payloads"}.intersection(details)
            if reserved:
                raise ValueError(f"Store object details use reserved keys: {reserved}.")
            metadata = {
                "format": EARLIER_STORE_FORMAT,
                "key": key,
                "kind": kind,
                **details,
                "payloads": _payload_table(staging),
            }
            _write_json(staging / "meta.json", metadata)
            _fsync_tree(staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            _fsync_directory(destination.parent)
            try:
                os.replace(staging, destination)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                if verify_existing:
                    existing = earlier_verified_meta(destination, expected_kind=kind)
                    if validate_existing is not None:
                        validate_existing(existing)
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
        if declared_dtype not in _DECLARED_DTYPES:
            raise ValueError(f"Unknown declared dtype token {declared_dtype!r}.")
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

        def build(root: Path) -> Mapping[str, object]:
            value_spec = _write_series(root, series.reset_index(drop=True))
            ids_spec = _write_index(root / "ids", ids)
            entity_hash = _serialized_series_hash(
                root / "ids",
                ids_spec["series"] if ids_spec["kind"] == "values" else ids_spec,
            )
            return {
                "declared_dtype": declared_dtype,
                "pandas_dtype": str(series.dtype),
                "length": len(series),
                "entity_id_hash": entity_hash,
                "node_key": node_key,
                "values": value_spec,
                "ids": ids_spec,
            }

        return self._put_earlier(key, "column", build, verify_existing=verify_existing)

    write_column = put_column

    def put_frame(
        self,
        key: str,
        frame: Frame,
        *,
        node_key: str | None = None,
        verify_existing: bool = True,
    ) -> Path:
        frame.revalidate()
        bound_node_key = key if node_key is None else node_key
        metadata_sha256 = hashlib.sha256(
            canonical_json(_encode_frame_metadata(frame.metadata))
        ).hexdigest()

        def validate_existing(metadata: Mapping[str, Any]) -> None:
            if metadata.get("frame_metadata_sha256") != metadata_sha256:
                raise StoreCorrupt(
                    "The same frame key cannot carry different metadata."
                )

        def build(root: Path) -> Mapping[str, object]:
            _write_frame(root, frame)
            return {
                "frame_format": _FRAME_FORMAT,
                "node_key": bound_node_key,
                "frame_metadata_sha256": metadata_sha256,
            }

        return self._put_earlier(
            key,
            "frame",
            build,
            verify_existing=verify_existing,
            validate_existing=validate_existing,
        )

    write_frame = put_frame

    def put_bytes(
        self,
        key: str,
        payload: bytes,
        *,
        node_key: str | None = None,
        verify_existing: bool = True,
    ) -> Path:
        def build(root: Path) -> Mapping[str, object]:
            _write_bytes(root / "payload.bin", payload)
            return {"node_key": key if node_key is None else node_key}

        return self._put_earlier(key, "bytes", build, verify_existing=verify_existing)

    def put_json(
        self,
        key: str,
        payload: Mapping[str, object],
        *,
        kind: str = "json",
        node_key: str | None = None,
        verify_existing: bool = True,
    ) -> Path:
        normalized = json.loads(canonical_json(dict(payload)))

        def build(root: Path) -> Mapping[str, object]:
            _write_json(root / "payload.json", normalized)
            return {"node_key": key if node_key is None else node_key}

        return self._put_earlier(key, kind, build, verify_existing=verify_existing)
