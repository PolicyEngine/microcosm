"""The store writes each file once, reads none back, and reads each once to load.

``ContentStore`` used to write every payload file, open it again to take its
SHA-256 for ``meta.json``, and open it once more to force it to disk; it read
a column's ids files a further time for their hash. A load read every payload
twice, once to check its SHA-256 and once to decode it, and a column's ids
files a third time. Under ``resume="require"`` the preflight loaded every
object that a step's hit then loaded again. These tests pin:

- storing a column, frame, bytes or JSON object opens each of its files once,
  to write it, and never opens one to read it;
- loading a column, frame, bytes or JSON object reads each payload file once,
  and so do a cache hit of a step that changes rows and a whole run under
  ``resume="require"``, for every column, frame and bytes object;
- every file the store writes, ``meta.json`` included, is byte-identical to
  what the writer before this change wrote for the same data. That writer is
  kept below, verbatim but for its names: its ``np.save``, its payload table
  read back from the folder and its ids hash read back from the folder;
- an object that writer wrote loads;
- the writer's ``.npy`` files equal ``np.save``'s for other arrays too, and
  the reader refuses a payload whose bytes match its table but are not a
  plain ``.npy`` array;
- ``check_metadata`` reads no payload, and ``metadata`` still reads each one.

The audit hook below records ``open`` events, and only inside ``_opens``.
Synthetic data only: no data file, no country package, no engine.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import microcosm.graph.executor as graph_executor
import microcosm.graph.store as store_module
from microcosm.frame import (
    EntitySchema,
    Frame,
    MassChangeRecord,
    WeightKind,
    Weights,
    nullable_boolean_values_and_mask,
)
from microcosm.graph.decl import (
    Graph,
    Node,
    Owned,
    Slice,
    SourceRef,
    StructuralDelta,
    WeightTransition,
    compile_graph,
)
from microcosm.graph.executor import _dtype_token, _structural_columns, run_graph
from microcosm.graph.kernel import (
    Capabilities,
    Determinism,
    KernelContext,
    KernelRegistry,
    KernelResult,
)
from microcosm.graph.population import Population
from microcosm.graph.store import ContentStore, StoreCorrupt, StoreMiss

NODE_KEY = "f" * 64


def _key(character: str) -> str:
    return character * 64


# --------------------------------------------------------------------------
# Recording which files are opened, and how.
# --------------------------------------------------------------------------

_RECORDINGS: list[list[tuple[str, str | None, int]]] = []
_HOOK_INSTALLED = False


def _record_open(event: str, arguments: tuple[Any, ...]) -> None:
    if event != "open" or not _RECORDINGS:
        return
    target, mode, flags = arguments
    if isinstance(target, int):
        return
    _RECORDINGS[-1].append((os.fsdecode(target), mode, int(flags or 0)))


@contextmanager
def _opens() -> Iterator[list[tuple[str, str | None, int]]]:
    """Every ``open`` event in the block: its path, mode and flags.

    ``open`` and ``Path.open`` give a mode (``"r"``, ``"w"``, ``"x"``...);
    ``os.open`` gives none, only its flags.
    """

    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        # An audit hook stays for the process's life; it records nothing
        # outside this block.
        sys.addaudithook(_record_open)
        _HOOK_INSTALLED = True
    recorded: list[tuple[str, str | None, int]] = []
    _RECORDINGS.append(recorded)
    try:
        yield recorded
    finally:
        for position in reversed(range(len(_RECORDINGS))):
            if _RECORDINGS[position] is recorded:
                del _RECORDINGS[position]
                break


def _opens_a_directory(mode: str | None, flags: int) -> bool:
    return mode is None and bool(flags & getattr(os, "O_DIRECTORY", 0))


def _opens_to_read(mode: str | None, flags: int) -> bool:
    """Whether an open can read: any open but one for writing only.

    ``os.open`` with ``O_RDONLY``, as the old writer used to force each file
    to disk, counts, though it read nothing through the descriptor.
    """

    if mode is None:
        return (flags & os.O_ACCMODE) != os.O_WRONLY
    return "r" in mode or "+" in mode


def _relative(path: str, root: Path) -> str | None:
    candidate = Path(path)
    if not candidate.is_relative_to(root):
        return None
    return candidate.relative_to(root).as_posix()


def _file_reads(opens: list[tuple[str, str | None, int]], root: Path) -> Counter[str]:
    """How often each file under ``root`` was opened to read."""

    return Counter(
        relative
        for path, mode, flags in opens
        if (relative := _relative(path, root)) is not None
        and not _opens_a_directory(mode, flags)
        and _opens_to_read(mode, flags)
    )


def _file_writes(opens: list[tuple[str, str | None, int]], root: Path) -> Counter[str]:
    """How often each file under ``root`` was opened to write."""

    return Counter(
        relative
        for path, mode, flags in opens
        if (relative := _relative(path, root)) is not None
        and not _opens_a_directory(mode, flags)
        and not _opens_to_read(mode, flags)
    )


def _object_files(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _payload_names(directory: Path) -> list[str]:
    return sorted(json.loads((directory / "meta.json").read_bytes())["payloads"])


def _reads_per_object(
    opens: list[tuple[str, str | None, int]], store: ContentStore
) -> dict[str, Counter[str]]:
    """Read opens of each object's files, by object key and file name."""

    reads: dict[str, Counter[str]] = {}
    for relative, count in _file_reads(opens, store.objects).items():
        _prefix, object_key, name = relative.split("/", 2)
        reads.setdefault(object_key, Counter())[name] += count
    return reads


def _payload_reads(reads: dict[str, Counter[str]], object_key: str) -> dict[str, int]:
    """One object's read opens, less its ``meta.json``, which is no payload."""

    return {
        name: count
        for name, count in reads.get(object_key, Counter()).items()
        if name != "meta.json"
    }


# --------------------------------------------------------------------------
# Data: one column per declared dtype token, ids of each kind, a frame.
# --------------------------------------------------------------------------


def _columns() -> dict[str, tuple[pd.Series, str]]:
    ids = pd.Index([11, 12, 13, 14], name="person_id")
    return {
        token: (pd.Series(values, index=ids, dtype=token), token)
        for token, values in (
            ("bool", [True, False, True, False]),
            ("boolean", [True, pd.NA, False, True]),
            ("int32", [1, -2, 3, 0]),
            ("int64", [2**40, -2, 3, 0]),
            ("Int64", [1, pd.NA, -2, 7]),
            ("float32", [0.5, -0.25, np.nan, 3.0]),
            ("float64", [-0.0, np.nan, np.inf, 5e-324]),
            ("string", ["", "é\0x", pd.NA, "\U0001f600"]),
        )
    }


def _ids(kind: str) -> pd.Index:
    if kind == "values":
        return pd.Index([11, 12, 13, 14], name="person_id")
    if kind == "range":
        return pd.RangeIndex(4, name="row")
    if kind == "strings":
        # Three files, whose sorted order (mask, offsets, values) is not the
        # order they are written in, enter the ids hash.
        return pd.Index(["b", "", pd.NA, "é"], dtype="string", name="code")
    raise AssertionError(kind)


def _frame() -> Frame:
    """A frame with strata, weights, a mass record and metadata."""

    schema = EntitySchema(group_entities=("household",))
    person_index = pd.Index([101, 103, 107], name="source_row")
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3], dtype=np.int64),
            "person_household_id": np.asarray([10, 10, 20], dtype=np.int64),
            "flag": pd.Series(
                [True, pd.NA, False], index=person_index, dtype="boolean"
            ),
            "count": pd.Series([4, pd.NA, -1], index=person_index, dtype="Int64"),
            "label": pd.Series(
                ["alpha", "nul\0inside", pd.NA], index=person_index, dtype="string"
            ),
        },
        index=person_index,
    )
    household = pd.DataFrame(
        {
            "household_id": np.asarray([10, 20], dtype=np.int32),
            "income": np.asarray([-0.0, 12.5], dtype=np.float64),
        },
    )
    return Frame(
        {"person": person, "household": household},
        schema,
        {"household": Weights(np.asarray([1.5, 2.5]), WeightKind.DESIGN)},
        pd.Series(["urban", "urban", "rural"], index=person_index, dtype=object),
        mass_log=(
            MassChangeRecord(
                entity="household",
                old_total=2.0,
                new_total=4.0,
                declared_factor=2.0,
                reason="fixture control",
            ),
        ),
        metadata={"source": "fixture", "scale": 1.5, "years": (2024, 2025)},
    )


# Each stored object of the tests: how the store writes it, and how the
# reference writer below writes the same object.
_OBJECTS: dict[str, tuple[Callable[[ContentStore], Path], Callable[[Path], Path]]]


def _column_object(
    token: str, ids_kind: str
) -> tuple[Callable[[ContentStore], Path], Callable[[Path], Path]]:
    series, declared = _columns()[token]
    ids = _ids(ids_kind)
    key = _key("1")

    def store_it(store: ContentStore) -> Path:
        return store.put_column(
            key, series, declared_dtype=declared, entity_ids=ids, node_key=NODE_KEY
        )

    def reference(directory: Path) -> Path:
        return _reference_column(
            directory,
            key,
            series,
            declared_dtype=declared,
            entity_ids=ids,
            node_key=NODE_KEY,
        )

    return store_it, reference


def _frame_object() -> tuple[Callable[[ContentStore], Path], Callable[[Path], Path]]:
    frame = _frame()
    key = _key("2")
    return (
        lambda store: store.put_frame(key, frame, node_key=NODE_KEY),
        lambda directory: _reference_frame(directory, key, frame, node_key=NODE_KEY),
    )


def _bytes_object() -> tuple[Callable[[ContentStore], Path], Callable[[Path], Path]]:
    key = _key("3")
    payload = bytes(range(256)) * 3
    return (
        lambda store: store.put_bytes(key, payload, node_key=NODE_KEY),
        lambda directory: _reference_bytes(directory, key, payload, node_key=NODE_KEY),
    )


def _json_object() -> tuple[Callable[[ContentStore], Path], Callable[[Path], Path]]:
    key = _key("4")
    payload = {"node": "n", "values": [1, 2.5, None], "label": "é"}
    return (
        lambda store: store.put_json(key, payload, kind="node-receipt"),
        lambda directory: _reference_json(directory, key, payload, kind="node-receipt"),
    )


_OBJECTS = {
    **{f"column-{token}": _column_object(token, "values") for token in _columns()},
    "column-range-ids": _column_object("int64", "range"),
    "column-string-ids": _column_object("float64", "strings"),
    "frame": _frame_object(),
    "bytes": _bytes_object(),
    "json": _json_object(),
}

# The objects whose counts the read and write tests take: every object kind
# and every kind of ids.
_COUNTED = (
    "column-float64",
    "column-string",
    "column-range-ids",
    "column-string-ids",
    "frame",
    "bytes",
    "json",
)


def _load(store: ContentStore, name: str, key: str) -> object:
    """Load object ``name`` of ``_OBJECTS``, stored under ``key``."""

    if name.startswith("column"):
        return store.load_column(key)
    if name == "frame":
        return store.load_frame(key)
    if name == "bytes":
        return store.load_bytes(key)
    return store.load_json(key, kind="node-receipt")


# --------------------------------------------------------------------------
# The writer before this change, kept verbatim but for its names.
# --------------------------------------------------------------------------


def _reference_write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(value)


def _reference_write_json(path: Path, value: object) -> None:
    _reference_write_bytes(path, store_module._canonical_json(value))


def _reference_write_array(path: Path, values: np.ndarray) -> None:
    array = np.asarray(values)
    if array.dtype.hasobject:
        raise TypeError("ContentStore never persists object NumPy arrays.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)


def _reference_encode_offsets(chunks: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """``store._encode_offsets`` as ``main`` had it before microcosm#2454."""

    offsets = np.empty(len(chunks) + 1, dtype=np.int64)
    offsets[0] = 0
    payload = bytearray()
    for index, chunk in enumerate(chunks):
        payload.extend(chunk)
        offsets[index + 1] = len(payload)
    return offsets, np.frombuffer(bytes(payload), dtype=np.uint8).copy()


def _reference_sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_payload_table(root: Path) -> dict[str, dict[str, object]]:
    payloads: dict[str, dict[str, object]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise StoreCorrupt(f"Staged store payload cannot be a symlink: {path}.")
        if not path.is_file() or path.name == "meta.json":
            continue
        relative = path.relative_to(root).as_posix()
        payloads[relative] = {
            "sha256": _reference_sha256_file(path),
            "size": path.stat().st_size,
        }
    return payloads


def _reference_serialized_series_hash(root: Path, spec: Mapping[str, object]) -> str:
    digest = hashlib.sha256(b"microcosm-graph/serialized-series/1\0")
    encoded_spec = store_module._canonical_json(dict(spec))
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


def _reference_write_series(root: Path, series: pd.Series) -> dict[str, object]:
    dtype = series.dtype
    spec: dict[str, object] = {
        "length": len(series),
        "pandas_dtype": str(dtype),
    }
    if isinstance(dtype, pd.BooleanDtype):
        values, mask = nullable_boolean_values_and_mask(series)
        _reference_write_array(root / "values.npy", values)
        _reference_write_array(root / "mask.npy", mask)
        return {**spec, "encoding": "nullable-boolean-v1"}
    if isinstance(
        dtype, pd.api.extensions.ExtensionDtype
    ) and pd.api.types.is_integer_dtype(dtype):
        mask = series.isna().to_numpy(dtype=np.bool_, copy=False)
        values = series.to_numpy(dtype=dtype.numpy_dtype, na_value=0, copy=True)
        values[mask] = 0
        _reference_write_array(root / "values.npy", values)
        _reference_write_array(root / "mask.npy", mask)
        return {**spec, "encoding": "nullable-integer-v1"}
    if isinstance(dtype, pd.StringDtype):
        mask = series.isna().to_numpy(dtype=np.bool_, copy=False)
        chunks: list[bytes] = []
        for missing, value in zip(mask, series.astype(object), strict=True):
            chunks.append(b"" if missing else value.encode("utf-8"))
        offsets, payload = _reference_encode_offsets(chunks)
        _reference_write_array(root / "values.npy", payload)
        _reference_write_array(root / "offsets.npy", offsets)
        _reference_write_array(root / "mask.npy", mask)
        return {
            **spec,
            "encoding": "utf8-offsets-v1",
            "string_storage": dtype.storage,
            "string_na_marker": "pd_na" if dtype.na_value is pd.NA else "nan",
        }
    if pd.api.types.is_object_dtype(dtype):
        chunks = [
            store_module._encode_object_scalar(value)
            for value in series.to_numpy(object)
        ]
        offsets, payload = _reference_encode_offsets(chunks)
        _reference_write_array(root / "values.npy", payload)
        _reference_write_array(root / "offsets.npy", offsets)
        return {**spec, "encoding": "object-scalars-v1"}
    _reference_write_array(root / "values.npy", series.to_numpy(copy=False))
    return {**spec, "encoding": "numpy-v1"}


def _reference_write_index(root: Path, index: pd.Index) -> dict[str, object]:
    base: dict[str, object] = {
        "dtype": str(index.dtype),
        "name": store_module._axis_name_payload(index.name),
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
        "series": _reference_write_series(root, pd.Series(index.array, copy=False)),
    }


def _reference_write_frame(root: Path, frame: Frame) -> None:
    _reference_write_json(
        root / "schema.json", store_module._schema_payload(frame.schema)
    )
    table_specs: list[dict[str, object]] = []
    table_rows = [
        *(("entity", entity, frame.table(entity)) for entity in frame.entities),
        *(("link", name, frame.link(name)) for name in frame.links),
    ]
    for table_index, (role, name, table) in enumerate(table_rows):
        table_root = root / "tables" / f"t{table_index:05d}"
        columns: list[dict[str, object]] = []
        for column_index, column in enumerate(table.columns):
            series_spec = _reference_write_series(
                table_root / "columns" / f"c{column_index:05d}", table[column]
            )
            columns.append({"name": column, "series": series_spec})
        table_specs.append(
            {
                "name": name,
                "role": role,
                "index": _reference_write_index(table_root / "index", table.index),
                "columns_name": store_module._axis_name_payload(table.columns.name),
                "columns": columns,
            }
        )
    weight_specs: list[dict[str, object]] = []
    for weight_index, entity in enumerate(frame.weighted_entities):
        weights = frame.weights_for(entity)
        filename = f"weights/w{weight_index:05d}.npy"
        _reference_write_array(root / filename, weights.values)
        weight_specs.append(
            {"entity": entity, "kind": weights.kind.value, "file": filename}
        )
    strata_spec = _reference_write_series(root / "strata", frame.strata)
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
    _reference_write_json(
        root / "frame.json",
        {
            "format": store_module._FRAME_FORMAT,
            "tables": table_specs,
            "weights": weight_specs,
            "strata": strata_spec,
            "mass_log": mass_log,
            "metadata": store_module._encode_frame_metadata(frame.metadata),
        },
    )


def _reference_put(
    directory: Path,
    key: str,
    kind: str,
    build: Callable[[Path], Mapping[str, object]],
) -> Path:
    """The old ``_put`` less its staging, forcing to disk and publication."""

    directory.mkdir(parents=True)
    details = dict(build(directory))
    metadata = {
        "format": store_module._STORE_FORMAT,
        "key": key,
        "kind": kind,
        **details,
        "payloads": _reference_payload_table(directory),
    }
    _reference_write_json(directory / "meta.json", metadata)
    return directory


def _reference_column(
    directory: Path,
    key: str,
    series: pd.Series,
    *,
    declared_dtype: str,
    entity_ids: pd.Index,
    node_key: str,
) -> Path:
    ids = pd.Index(entity_ids)

    def build(root: Path) -> Mapping[str, object]:
        value_spec = _reference_write_series(root, series.reset_index(drop=True))
        ids_spec = _reference_write_index(root / "ids", ids)
        entity_hash = _reference_serialized_series_hash(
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

    return _reference_put(directory, key, "column", build)


def _reference_frame(directory: Path, key: str, frame: Frame, *, node_key: str) -> Path:
    metadata_sha256 = hashlib.sha256(
        store_module._canonical_json(
            store_module._encode_frame_metadata(frame.metadata)
        )
    ).hexdigest()

    def build(root: Path) -> Mapping[str, object]:
        _reference_write_frame(root, frame)
        return {
            "frame_format": store_module._FRAME_FORMAT,
            "node_key": node_key,
            "frame_metadata_sha256": metadata_sha256,
        }

    return _reference_put(directory, key, "frame", build)


def _reference_bytes(
    directory: Path, key: str, payload: bytes, *, node_key: str
) -> Path:
    def build(root: Path) -> Mapping[str, object]:
        _reference_write_bytes(root / "payload.bin", payload)
        return {"node_key": node_key}

    return _reference_put(directory, key, "bytes", build)


def _reference_json(
    directory: Path, key: str, payload: Mapping[str, object], *, kind: str
) -> Path:
    normalized = json.loads(store_module._canonical_json(dict(payload)))

    def build(root: Path) -> Mapping[str, object]:
        _reference_write_json(root / "payload.json", normalized)
        return {"node_key": key}

    return _reference_put(directory, key, kind, build)


# --------------------------------------------------------------------------
# Storing: each file is opened once, to write it.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", _COUNTED)
def test_storing_opens_each_file_once_to_write_it_and_never_to_read_it(
    tmp_path: Path, name: str
) -> None:
    store = ContentStore(tmp_path / "store")
    store_it, _reference = _OBJECTS[name]

    with _opens() as opens:
        directory = store_it(store)

    assert _file_reads(opens, store.root) == Counter()
    # Each object is staged in its own folder under ``tmp`` and published
    # whole, so a written file's name is its path less that folder.
    written = Counter(
        relative.split("/", 1)[1]
        for relative in _file_writes(opens, store.tmp).elements()
    )
    assert written == Counter({name: 1 for name in _object_files(directory)})


# --------------------------------------------------------------------------
# Loading: each payload file is read once.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", _COUNTED)
def test_loading_reads_each_payload_file_once(tmp_path: Path, name: str) -> None:
    store = ContentStore(tmp_path / "store")
    store_it, _reference = _OBJECTS[name]
    directory = store_it(store)

    with _opens() as opens:
        _load(store, name, directory.name)

    assert _file_reads(opens, directory) == Counter(
        {"meta.json": 1, **{payload: 1 for payload in _payload_names(directory)}}
    )


class _Kernel:
    def __init__(self, ref: str, capabilities: Capabilities, compute) -> None:
        self.ref = ref
        self.capabilities = capabilities
        self.compute = compute

    def implementation_hash(self) -> str:
        return hashlib.sha256(self.ref.encode()).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        return self.compute(context)


def _create_node(frame: Frame) -> Node:
    return Node(
        "survey",
        "source@1",
        sources=("survey",),
        structural=StructuralDelta.CREATE,
        outputs=tuple(
            Owned(entity, column, _dtype_token(frame.table(entity)[column]))
            for entity in frame.entities
            for column in frame.table(entity).columns
            if column not in _structural_columns(frame, entity)
        ),
    )


def test_a_hit_of_a_step_that_changes_rows_reads_each_payload_file_once(
    tmp_path: Path,
) -> None:
    """Every column object, the frame and the step's bytes, each file once."""

    frame = _frame()
    node = _create_node(frame)
    store = ContentStore(tmp_path / "store")
    _artifacts, record = graph_executor._write_node(
        store,
        node,
        key=NODE_KEY,
        kernel_impl_hash=hashlib.sha256(b"source@1").hexdigest(),
        capabilities=Capabilities(
            Determinism.DETERMINISTIC, structural=StructuralDelta.CREATE
        ),
        result=KernelResult(frame=frame),
        population=Population.from_frame(frame, node.id),
        receipt={"rows": frame.n("person")},
        opaque_artifacts={"diagnostic": b"created"},
        verify_existing=True,
    )
    objects = [
        *(entry["key"] for entry in record["columns"]),
        record["frame_key"],
        *(entry["key"] for entry in record["opaque"]),
    ]

    with _opens() as opens:
        graph_executor._load_cached_result(store, node, None, record)

    reads = _reads_per_object(opens, store)
    for object_key in objects:
        payloads = _payload_names(store.object_path(object_key))
        assert payloads
        assert _payload_reads(reads, object_key) == {
            payload: 1 for payload in payloads
        }, object_key


# --------------------------------------------------------------------------
# A whole run under resume="require".
# --------------------------------------------------------------------------

SOURCE = SourceRef("survey", "csv-tables")


def _source_frame() -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype=np.int64),
            "person_household_id": np.asarray([10, 10, 20, 20], dtype=np.int64),
            "selected": np.asarray([True, True, True, False]),
            "age": np.asarray([40, 12, 70, 35], dtype=np.int64),
            "label": pd.array(["a", "", None, "é"], dtype="string"),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": np.asarray([10, 20], dtype=np.int64),
            "size": np.asarray([2, 2], dtype=np.int64),
        }
    )
    return Frame(
        {"person": person, "household": household},
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.asarray([1.0, 2.0]), WeightKind.DESIGN)},
        pd.Series(["a", "a", "b", "b"], name="stratum"),
    )


def _source(context: KernelContext) -> KernelResult:
    return KernelResult(frame=_source_frame(), artifacts={"diagnostic": b"created"})


def _double(context: KernelContext) -> KernelResult:
    table = context.tables["person"]
    return KernelResult(
        columns={
            ("person", "doubled_age"): pd.Series(
                table["age"].to_numpy(dtype=np.float64) * 2.0,
                index=pd.Index(table["person_id"], name="person_id"),
                dtype="float64",
            )
        }
    )


def _keep(context: KernelContext) -> KernelResult:
    table = context.tables["person"]
    return KernelResult(
        keep=pd.Series(
            table["selected"].to_numpy(dtype=np.bool_),
            index=table["person_id"],
            dtype="bool",
        )
    )


def _reweight(context: KernelContext) -> KernelResult:
    before = context.weights["household"].values
    return KernelResult(weights=Weights(before * 2.0, WeightKind.IMPORTANCE))


def _registry(calls: Counter[str]) -> KernelRegistry:
    def counted(ref: str, compute):
        def run(context: KernelContext) -> KernelResult:
            calls[ref] += 1
            return compute(context)

        return run

    deterministic = Capabilities(Determinism.DETERMINISTIC)
    registry = KernelRegistry()
    for ref, structural, compute in (
        ("source@1", StructuralDelta.CREATE, _source),
        ("double@1", StructuralDelta.NONE, _double),
        ("keep@1", StructuralDelta.FILTER, _keep),
        ("reweight@1", StructuralDelta.REWEIGHT, _reweight),
    ):
        capabilities = (
            deterministic
            if structural is StructuralDelta.NONE
            else Capabilities(Determinism.DETERMINISTIC, structural=structural)
        )
        registry.register(_Kernel(ref, capabilities, counted(ref, compute)))
    return registry


def _graph() -> Graph:
    """survey -> kept -> pool, with an ordinary step on the survey."""

    return Graph(
        "toy",
        (SOURCE,),
        (
            Node(
                "survey",
                "source@1",
                sources=("survey",),
                structural=StructuralDelta.CREATE,
                outputs=(
                    Owned("person", "selected", "bool"),
                    Owned("person", "age", "int64"),
                    Owned("person", "label", "string"),
                    Owned("household", "size", "int64"),
                ),
            ),
            Node(
                "doubled",
                "double@1",
                inputs=(Slice("person", ("age",)),),
                outputs=(Owned("person", "doubled_age", "float64"),),
                population="survey",
            ),
            Node(
                "kept",
                "keep@1",
                structural=StructuralDelta.FILTER,
                base="survey",
                inputs=(Slice("person", ("selected",)),),
                mass="free",
            ),
            Node(
                "pool",
                "reweight@1",
                structural=StructuralDelta.REWEIGHT,
                base="kept",
                inputs=(Slice("household", ("size",)),),
                weights=WeightTransition("household", "importance", mass="free"),
                mass="free",
            ),
        ),
    )


def _run(
    tmp_path: Path, store: ContentStore, calls: Counter[str], *, resume: str
) -> object:
    source = tmp_path / "source"
    if not source.exists():
        source.mkdir()
        (source / "value.txt").write_text("0", encoding="utf-8")
    return run_graph(
        compile_graph(_graph()),
        sources={"survey": source},
        store=store,
        kernels=_registry(calls),
        resume=resume,  # type: ignore[arg-type]
    )


def _result_objects(store: ContentStore) -> dict[str, list[str]]:
    """Every column, frame and bytes object, by key, with its payload names."""

    objects: dict[str, list[str]] = {}
    for meta_path in store.objects.rglob("meta.json"):
        metadata = json.loads(meta_path.read_bytes())
        if metadata["kind"] in {"column", "frame", "bytes"}:
            objects[metadata["key"]] = sorted(metadata["payloads"])
    return objects


def test_a_required_resume_reads_each_payload_file_once(tmp_path: Path) -> None:
    """The preflight reads no payload; each step's hit reads each file once.

    Each step's cache record is read by both, as before; it is not counted.
    """

    store = ContentStore(tmp_path / "store")
    _run(tmp_path, store, Counter(), resume="auto")
    objects = _result_objects(store)
    kinds = Counter(
        json.loads((store.object_path(key) / "meta.json").read_bytes())["kind"]
        for key in objects
    )
    assert kinds["frame"] == 3 and kinds["bytes"] == 1 and kinds["column"] > 3

    calls: Counter[str] = Counter()
    with _opens() as opens:
        manifest = _run(tmp_path, store, calls, resume="require")

    assert all(item.hit for item in manifest.nodes.values())
    assert sum(calls.values()) == 0
    reads = _reads_per_object(opens, store)
    for object_key, payloads in objects.items():
        assert _payload_reads(reads, object_key) == {
            payload: 1 for payload in payloads
        }, object_key


_DAMAGED_PAYLOADS = {
    # case: (step, kind of object, payload damaged)
    "ordinary-step-column": ("doubled", "column", "values.npy"),
    "ordinary-step-column-ids": ("doubled", "column", "ids/values.npy"),
    "created-population-strata": ("survey", "frame", "strata/values.npy"),
    "created-step-bytes": ("survey", "bytes", "payload.bin"),
    "filtered-population-table": (
        "kept",
        "frame",
        "tables/t00000/columns/c00000/values.npy",
    ),
    "reweighted-population-weights": ("pool", "frame", "weights/w00000.npy"),
}


@pytest.mark.parametrize("case", sorted(_DAMAGED_PAYLOADS))
def test_a_required_resume_refuses_a_damaged_payload_before_any_kernel_runs(
    tmp_path: Path, case: str
) -> None:
    """The preflight no longer reads payloads; the step's hit refuses it."""

    step, kind, payload_name = _DAMAGED_PAYLOADS[case]
    store = ContentStore(tmp_path / "store")
    manifest = _run(tmp_path, store, Counter(), resume="auto")
    node_key = manifest.nodes[step].key
    payload = min(
        meta_path.parent / payload_name
        for meta_path in store.objects.rglob("meta.json")
        if (metadata := json.loads(meta_path.read_bytes()))["kind"] == kind
        and metadata["node_key"] == node_key
        and payload_name in metadata["payloads"]
    )
    damaged = bytearray(payload.read_bytes())
    damaged[-1] ^= 1
    payload.write_bytes(damaged)

    calls: Counter[str] = Counter()
    with pytest.raises(StoreCorrupt, match="failed its size/SHA-256 check"):
        _run(tmp_path, store, calls, resume="require")
    assert sum(calls.values()) == 0


# --------------------------------------------------------------------------
# The bytes: what the writer before this change wrote.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(_OBJECTS))
def test_every_file_is_byte_identical_to_the_reference_writer(
    tmp_path: Path, name: str
) -> None:
    store_it, reference = _OBJECTS[name]
    stored = _object_files(store_it(ContentStore(tmp_path / "store")))
    expected = _object_files(reference(tmp_path / "reference"))

    assert list(stored) == list(expected)
    for file_name, content in expected.items():
        assert stored[file_name] == content, file_name


def test_a_frame_keeps_its_file_layout(tmp_path: Path) -> None:
    """The names the writer before this change gave a frame's files."""

    store_it, _reference = _OBJECTS["frame"]
    directory = store_it(ContentStore(tmp_path / "store"))
    person = [
        f"tables/t00000/columns/c{column:05d}/{file}"
        for column, files in enumerate(
            (
                ["values.npy"],
                ["values.npy"],
                ["mask.npy", "values.npy"],
                ["mask.npy", "values.npy"],
                ["mask.npy", "offsets.npy", "values.npy"],
            )
        )
        for file in files
    ]
    assert _payload_names(directory) == sorted(
        [
            "frame.json",
            "schema.json",
            "strata/offsets.npy",
            "strata/values.npy",
            *person,
            "tables/t00000/index/values.npy",
            "tables/t00001/columns/c00000/values.npy",
            "tables/t00001/columns/c00001/values.npy",
            "weights/w00000.npy",
        ]
    )


@pytest.mark.parametrize("name", sorted(_OBJECTS))
def test_an_object_the_reference_writer_wrote_loads(tmp_path: Path, name: str) -> None:
    store_it, reference = _OBJECTS[name]
    expected = ContentStore(tmp_path / "expected")
    key = store_it(expected).name
    store = ContentStore(tmp_path / "store")
    reference(store.object_path(key))

    loaded = _load(store, name, key)
    wanted = _load(expected, name, key)
    if isinstance(wanted, pd.Series):
        pd.testing.assert_series_equal(loaded, wanted, check_exact=True)
    elif isinstance(wanted, Frame):
        assert isinstance(loaded, Frame)
        for entity in wanted.entities:
            pd.testing.assert_frame_equal(
                loaded.table(entity), wanted.table(entity), check_exact=True
            )
        pd.testing.assert_series_equal(loaded.strata, wanted.strata, check_exact=True)
        assert loaded.metadata == wanted.metadata
        assert loaded.mass_log == wanted.mass_log
    else:
        assert loaded == wanted


# --------------------------------------------------------------------------
# The writer's .npy files, and the reader's refusals.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "array",
    [
        np.asarray([0.5, -0.0, np.nan], dtype=np.float64),
        np.asarray([1, -2, 2**62], dtype=np.int64),
        np.asarray([3, 4], dtype=">i4"),
        np.asarray([True, False, True]),
        np.asarray([b"ab", b"", b"c\0"], dtype="S2"),
        np.asarray(["é", "", "long"], dtype="U4"),
        np.asarray(["2024-01-01", "NaT"], dtype="datetime64[ns]"),
        np.asarray([], dtype=np.float32),
        np.arange(10, dtype=np.int16)[::3],
    ],
    ids=[
        "float",
        "integer",
        "big-endian",
        "bool",
        "bytes",
        "unicode",
        "datetime",
        "empty",
        "strided",
    ],
)
def test_the_writer_writes_what_np_save_writes(
    tmp_path: Path, array: np.ndarray
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    writer = store_module._StagedPayloads(staging)
    writer.write_array("values.npy", array)
    reference = tmp_path / "reference.npy"
    _reference_write_array(reference, array)

    content = (staging / "values.npy").read_bytes()
    assert content == reference.read_bytes()
    assert writer.table() == {
        "values.npy": {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size": len(content),
        }
    }
    reader = store_module._RecordedPayloads(staging, {"payloads": writer.table()})
    restored = reader.array("values.npy", label="values")
    assert restored.dtype == array.dtype
    assert restored.flags.writeable
    np.testing.assert_array_equal(restored, array)


_ARRAYS_NP_SAVE_WRITES_ANOTHER_WAY = {
    "object": np.asarray([1, "a"], dtype=object),
    "fortran-order": np.asfortranarray(np.arange(6, dtype=np.int64).reshape(2, 3)),
    # About 100,000 bytes of field descriptions: np.save would write format 2.0.
    "long-header": np.zeros(
        1, dtype=[(f"field_{index:05d}", "<f8") for index in range(4000)]
    ),
    # A field name outside Latin-1: np.save would write format 3.0.
    "utf8-field-name": np.zeros(1, dtype=[("\u0101", "<f8")]),
}


@pytest.mark.parametrize("case", sorted(_ARRAYS_NP_SAVE_WRITES_ANOTHER_WAY))
def test_the_writer_refuses_an_array_np_save_writes_another_way(
    tmp_path: Path, case: str
) -> None:
    writer = store_module._StagedPayloads(tmp_path)
    with pytest.raises(TypeError, match="ContentStore"):
        writer.write_array("values.npy", _ARRAYS_NP_SAVE_WRITES_ANOTHER_WAY[case])
    assert list(tmp_path.iterdir()) == []
    assert writer.table() == {}


@pytest.mark.parametrize(
    "name", ["../outside.npy", "/absolute.npy", "a//b.npy", "./a.npy", ".", "meta.json"]
)
def test_the_writer_refuses_a_name_outside_its_folder(
    tmp_path: Path, name: str
) -> None:
    writer = store_module._StagedPayloads(tmp_path)
    with pytest.raises(ValueError, match="payload name"):
        writer.write_bytes(name, b"x")
    assert list(tmp_path.iterdir()) == []


def test_the_writer_refuses_a_name_it_already_wrote(tmp_path: Path) -> None:
    writer = store_module._StagedPayloads(tmp_path)
    writer.write_bytes("payload.bin", b"first")
    with pytest.raises(ValueError, match="already"):
        writer.write_bytes("payload.bin", b"second")
    assert (tmp_path / "payload.bin").read_bytes() == b"first"


def test_a_staged_file_the_writer_did_not_write_is_refused(tmp_path: Path) -> None:
    store = ContentStore(tmp_path / "store")

    def build(writer: Any) -> Mapping[str, object]:
        writer.write_bytes("payload.bin", b"recorded")
        (writer.root / "stray.bin").write_bytes(b"not recorded")
        return {"node_key": None}

    with pytest.raises(StoreCorrupt, match="did not write"):
        store._put(_key("5"), "bytes", build)
    assert not store.has(_key("5"))
    assert list(store.tmp.iterdir()) == []


def _npy(
    header: dict[str, object], data: bytes, *, version: tuple[int, int] = (1, 0)
) -> bytes:
    text = repr(header).encode("latin1")
    length_format = "<H" if version == (1, 0) else "<I"
    preamble = len(b"\x93NUMPY") + 2 + struct.calcsize(length_format)
    padding = -(preamble + len(text) + 1) % 64
    text = text + b" " * padding + b"\n"
    return (
        b"\x93NUMPY"
        + bytes(version)
        + struct.pack(length_format, len(text))
        + text
        + data
    )


_VALID_HEADER = {"descr": "<f8", "fortran_order": False, "shape": (2,)}
_VALID_DATA = struct.pack("<2d", 1.5, -2.0)


@pytest.mark.parametrize(
    "content",
    [
        _npy({**_VALID_HEADER, "descr": "|O"}, b"\0" * 16),
        _npy({**_VALID_HEADER, "fortran_order": True}, _VALID_DATA),
        _npy(_VALID_HEADER, _VALID_DATA + b"\0"),
        _npy(_VALID_HEADER, _VALID_DATA[:-1]),
        _npy(_VALID_HEADER, _VALID_DATA, version=(4, 0)),
        _npy({**_VALID_HEADER, "shape": (-2,)}, _VALID_DATA),
        _npy({"descr": "<f8", "shape": (2,)}, _VALID_DATA),
        b"not an npy file",
        _npy({**_VALID_HEADER, "descr": ()}, _VALID_DATA),
        _npy({**_VALID_HEADER, "shape": (0, 2**70)}, b""),
        _npy({**_VALID_HEADER, "shape": (0,) * 65}, b""),
    ],
    ids=[
        "object-dtype",
        "fortran-order",
        "trailing-byte",
        "short-data",
        "unknown-version",
        "negative-shape",
        "missing-field",
        "no-magic",
        "empty-descr",
        "dimension-over-numpy-limit",
        "more-dimensions-than-numpy-allows",
    ],
)
def test_the_reader_refuses_a_payload_that_is_not_a_plain_npy_array(
    tmp_path: Path, content: bytes
) -> None:
    """The payload's table entry matches, so only its parsing can refuse it."""

    store = ContentStore(tmp_path / "store")
    key = _key("6")
    directory = store.put_column(
        key, pd.Series([1.5, -2.0], dtype="float64"), declared_dtype="float64"
    )
    (directory / "values.npy").write_bytes(content)
    metadata = json.loads((directory / "meta.json").read_bytes())
    metadata["payloads"]["values.npy"] = {
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
    }
    (directory / "meta.json").write_bytes(store_module._canonical_json(metadata))

    with pytest.raises(StoreCorrupt, match="Stored array"):
        store.load_column(key)


def test_a_valid_handmade_payload_loads(tmp_path: Path) -> None:
    """The same handmade file with nothing wrong loads, so the refusals above
    are each one's own fault."""

    store = ContentStore(tmp_path / "store")
    key = _key("7")
    directory = store.put_column(
        key, pd.Series([0.0, 0.0], dtype="float64"), declared_dtype="float64"
    )
    content = _npy(_VALID_HEADER, _VALID_DATA, version=(2, 0))
    (directory / "values.npy").write_bytes(content)
    metadata = json.loads((directory / "meta.json").read_bytes())
    metadata["payloads"]["values.npy"] = {
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
    }
    (directory / "meta.json").write_bytes(store_module._canonical_json(metadata))

    assert store.load_column(key).tolist() == [1.5, -2.0]


# --------------------------------------------------------------------------
# metadata reads every payload; check_metadata reads none.
# --------------------------------------------------------------------------


def test_check_metadata_reads_no_payload_and_metadata_reads_each_once(
    tmp_path: Path,
) -> None:
    store = ContentStore(tmp_path / "store")
    store_it, _reference = _OBJECTS["frame"]
    directory = store_it(store)
    key = directory.name

    with _opens() as checked:
        checked_metadata = store.check_metadata(key, kind="frame")
    with _opens() as hashed:
        hashed_metadata = store.metadata(key, kind="frame")

    assert checked_metadata == hashed_metadata
    assert _file_reads(checked, directory) == Counter({"meta.json": 1})
    assert _file_reads(hashed, directory) == Counter(
        {"meta.json": 1, **{payload: 1 for payload in _payload_names(directory)}}
    )


def test_check_metadata_still_refuses_what_it_can_see_without_reading(
    tmp_path: Path,
) -> None:
    store = ContentStore(tmp_path / "store")
    store_it, _reference = _OBJECTS["column-string"]
    directory = store_it(store)
    key = directory.name

    with pytest.raises(StoreMiss):
        store.check_metadata(_key("9"), kind="column")
    with pytest.raises(StoreCorrupt, match="not 'frame'"):
        store.check_metadata(key, kind="frame")

    payload = directory / "mask.npy"
    original = payload.read_bytes()
    damaged = bytearray(original)
    damaged[-1] ^= 1
    payload.write_bytes(damaged)
    # Same size: only reading it can tell.
    store.check_metadata(key, kind="column")
    with pytest.raises(StoreCorrupt, match="SHA-256"):
        store.metadata(key, kind="column")

    payload.write_bytes(original + b"\0")
    with pytest.raises(StoreCorrupt, match="SHA-256"):
        store.check_metadata(key, kind="column")
    payload.unlink()
    with pytest.raises(StoreCorrupt, match="missing payload"):
        store.check_metadata(key, kind="column")
    payload.write_bytes(original)
    (directory / "extra.bin").write_bytes(b"")
    with pytest.raises(StoreCorrupt, match="differs from files on disk"):
        store.check_metadata(key, kind="column")


def test_the_helpers_that_read_files_back_are_removed() -> None:
    """No caller is left for the old writer's helpers."""

    for name in (
        "_payload_table",
        "_fsync_tree",
        "_load_array",
        "_write_array",
        "_write_bytes",
    ):
        assert not hasattr(store_module, name), name
