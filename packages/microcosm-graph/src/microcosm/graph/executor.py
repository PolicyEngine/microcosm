"""Graph execution: immutable projection, validation, patching, and reuse."""

from __future__ import annotations

import hashlib
import json
import pickle
import socket
import stat
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.frame import (
    Frame,
    MassChangeRecord,
    SharedColumnChangedError,
    WeightKind,
    Weights,
)
from microcosm.frame.read_only import read_only_strata, read_only_table

from . import keys as graph_keys
from . import text_buffers
from .artifact_edges import scope_payload, typed_contracts, value_from_descriptor
from .availability import (
    EXECUTION_SCHEMA,
    execution_state,
    has_execution,
    unavailable_artifacts,
    validate_execution,
)
from .canonical import canonical_json, sha256_domain
from .codecs import SOURCE_CODECS, SourceCodecRegistry
from .decl import (
    GATE_OUTCOMES,
    ROWS_ALL,
    CompiledGraph,
    GraphError,
    Node,
    Owned,
    Ownership,
    StructuralDelta,
)
from .errors import KernelIdentityChangedError, NodeRejectedError
from .expansion import materialized_expand_coordinates
from .kernel import (
    ArtifactValue,
    Capabilities,
    KernelContext,
    KernelRegistry,
    KernelResult,
    KernelRole,
    Numeric,
    NumericScope,
    Tolerance,
)
from .keys import (
    _capabilities_projection,
    artifact_key,
    frame_key,
    node_key,
    seed,
    source_content_key,
    weights_key,
)
from .manifest import Decision, NodeReceipt, RunManifest
from .population import (
    Population,
    _expand_cells,
    entrant_strata_receipt,
    expand_lineage_receipt,
    expand_writes_receipt,
    mass_record_receipt,
    patch,
    restore_cached_expand,
    weight_cap_receipt,
)
from .store import (
    ContentStore,
    ResumePolicy,
    StoreCorrupt,
    StoreMiss,
    StoreUnavailable,
    _array_payload_sha256,
    _encode_frame_metadata,
    _require_key,
)

__all__ = ["NodeRejected", "NodeRejectedError", "run_graph"]

# Compatibility spelling from the initial interface.  Every rejection is an
# instance of the amended shared runtime exception.
NodeRejected = NodeRejectedError

_CERTIFYING_GATE_OUTCOMES = frozenset({"pass", "not_applicable"})
_EXPAND_WRITE_CLASSES = ("entrant", "copied-rewrite", "new-column")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _cache_record_key(key: str) -> str:
    return sha256_domain("node-receipt", canonical_json((key,)))


def _opaque_artifact_key(key: str, name: str) -> str:
    return graph_keys.opaque_artifact_key(key, name)


def _normal_json_mapping(value: Mapping[str, object], label: str) -> dict[str, object]:
    """Validate and detach a descriptive mapping through canonical JSON."""

    try:
        restored = json.loads(canonical_json(value))
    except (TypeError, ValueError) as error:
        raise NodeRejected(
            f"{label} must contain canonical JSON values: {error}"
        ) from error
    if not isinstance(restored, dict):  # pragma: no cover - Mapping encodes as object
        raise NodeRejected(f"{label} must encode as an object.")
    return restored


def _failed_gate_result(
    node: Node,
    population: Population | None,
    error: Exception,
) -> KernelResult:
    """Turn a gate evaluation exception into an owned, evidenced failure."""

    if node.structural is not StructuralDelta.NONE or population is None:
        raise NodeRejected(
            f"Gate node {node.id!r} cannot recover an exception without an "
            "ordinary population-bound verdict column."
        ) from error
    columns: dict[tuple[str, str], pd.Series] = {}
    for owned in node.outputs:
        if owned.dtype != "string":
            raise NodeRejected(
                f"Gate node {node.id!r} output {owned.entity}.{owned.column} "
                "must declare dtype 'string' to record a failed verdict."
            ) from error
        ids = _owned_ids(population.frame, owned, node_id=node.id)
        columns[(owned.entity, owned.column)] = pd.Series(
            "fail",
            index=ids,
            name=owned.column,
            dtype="string",
        )
    return KernelResult(
        columns=MappingProxyType(columns),
        receipt={
            "outcome": "fail",
            # A gate that declares typed outputs and raises produced none of
            # them. The executor, not the kernel, records that state so the
            # outputs' consumers are left unreached rather than the run
            # aborted (amendment 7 stays true for every legal node shape).
            **(
                {
                    "execution": {
                        "schema": EXECUTION_SCHEMA,
                        "state": "gate_exception",
                        "unavailable_artifacts": sorted(
                            output.name for output in node.artifact_outputs
                        ),
                    }
                }
                if node.artifact_outputs
                else {}
            ),
            "evidence": {
                "exception_type": type(error).__name__,
                "message": str(error),
            },
        },
    )


def _transitive_ancestors(compiled: CompiledGraph, node_id: str) -> tuple[str, ...]:
    """Return every predecessor of ``node_id`` in canonical node order."""

    pending = list(compiled.predecessors[node_id])
    ancestors: set[str] = set()
    while pending:
        predecessor = pending.pop()
        if predecessor in ancestors:
            continue
        ancestors.add(predecessor)
        pending.extend(compiled.predecessors[predecessor])
    return tuple(candidate for candidate in compiled.order if candidate in ancestors)


def _release_tier(
    compiled: CompiledGraph,
    node_id: str,
    receipts: Mapping[str, NodeReceipt],
) -> tuple[str, tuple[str, ...]]:
    """Derive a release tier solely from gate receipts in its ancestry."""

    gate_ids = tuple(
        ancestor
        for ancestor in _transitive_ancestors(compiled, node_id)
        if receipts[ancestor].capabilities.role is KernelRole.GATE
    )
    certified = all(
        receipts[gate_id].receipt.get("outcome") in _CERTIFYING_GATE_OUTCOMES
        for gate_id in gate_ids
    )
    return ("certified" if certified else "evidence"), gate_ids


def _validate_release_tier(node: Node, result: KernelResult, derived: str) -> None:
    """Require a release kernel's owned tier answer to equal the derivation."""

    tier_outputs = [owned for owned in node.outputs if owned.column == "tier"]
    if len(tier_outputs) != 1 or tier_outputs[0].dtype != "string":
        raise NodeRejected(
            f"Release node {node.id!r} must own exactly one string tier column."
        )
    owned = tier_outputs[0]
    series = result.columns[(owned.entity, owned.column)]
    answers = set(series.dropna().astype(str))
    if series.isna().any() or answers != {derived}:
        raise NodeRejected(
            f"Release node {node.id!r} returned tier {sorted(answers)!r}, "
            f"but gate ancestry derives {derived!r}."
        )


def _decision_names(decisions: tuple[Decision, ...]) -> frozenset[str]:
    names: set[str] = set()
    for decision in decisions:
        payload = dict(decision)
        names.add(payload.get("name", decision.kind))
    return frozenset(names)


def _required_decision_names(node: Node) -> tuple[str, ...]:
    """Validate and return a release node's normative decision requirements."""

    required = node.params.get("requires_decisions", ())
    if not isinstance(required, tuple) or any(
        not isinstance(name, str) or not name for name in required
    ):
        raise NodeRejected(
            f"Release node {node.id!r} params['requires_decisions'] must be a "
            "tuple of non-empty decision names."
        )
    if len(set(required)) != len(required):
        raise NodeRejected(
            f"Release node {node.id!r} repeats a required decision name."
        )
    return required


def _release_outcome(node: Node, tier: str, decisions: tuple[Decision, ...]) -> str:
    required = _required_decision_names(node)
    if not set(required) <= _decision_names(decisions):
        return "unreached"
    return "pass" if tier == "certified" else "fail"


def _dtype_matches(series: pd.Series, token: str) -> bool:
    dtype = series.dtype
    if token == "boolean":
        return isinstance(dtype, pd.BooleanDtype)
    if token == "Int64":
        return isinstance(dtype, pd.Int64Dtype)
    if token == "string":
        return isinstance(dtype, pd.StringDtype)
    expected = {
        "bool": np.dtype(np.bool_),
        "int32": np.dtype(np.int32),
        "int64": np.dtype(np.int64),
        "float32": np.dtype(np.float32),
        "float64": np.dtype(np.float64),
    }[token]
    return dtype == expected


def _dtype_token(series: pd.Series) -> str:
    dtype = series.dtype
    if isinstance(dtype, pd.BooleanDtype):
        return "boolean"
    if isinstance(dtype, pd.Int64Dtype):
        return "Int64"
    if isinstance(dtype, pd.StringDtype):
        return "string"
    numpy_dtype = np.dtype(dtype)
    by_dtype = {
        np.dtype(np.bool_): "bool",
        np.dtype(np.int32): "int32",
        np.dtype(np.int64): "int64",
        np.dtype(np.float32): "float32",
        np.dtype(np.float64): "float64",
    }
    try:
        return by_dtype[numpy_dtype]
    except KeyError as error:
        raise NodeRejected(
            f"Frame column has unsupported dtype {dtype!s}; graph columns use "
            "the frozen DTYPES tokens."
        ) from error


def _mask_values(table: pd.DataFrame, column: str, *, node_id: str) -> np.ndarray:
    series = table[column]
    if not (
        pd.api.types.is_bool_dtype(series.dtype)
        or isinstance(series.dtype, pd.BooleanDtype)
    ):
        raise NodeRejected(
            f"Node {node_id!r} row mask {column!r} has dtype {series.dtype!s}, "
            "not bool/boolean."
        )
    if series.isna().any():
        raise NodeRejected(f"Node {node_id!r} row mask {column!r} contains nulls.")
    return series.to_numpy(dtype=np.bool_, copy=True)


def _owned_ids(frame: Frame, owned: Owned, *, node_id: str) -> pd.Index:
    table = frame.table(owned.entity)
    id_column = frame.schema.entity_id_column(owned.entity)
    if owned.rows == ROWS_ALL:
        selected = table
    else:
        selected = table.loc[_mask_values(table, owned.rows, node_id=node_id)]
    return pd.Index(selected[id_column].to_numpy(copy=True), name=id_column)


def _detached_record(record):
    """Rebuild one frozen record with independently copied field values.

    Reconstructed through the dataclass constructor rather than by a
    reflective copy of its namespace, because source identities may seal
    these classes. A frozen dataclass is not immune to ``object.__setattr__``,
    so a record handed out by reference is a live handle on whatever holds
    it; every hand-out goes through here.
    """

    return replace(
        record,
        **{
            field.name: deepcopy(getattr(record, field.name))
            for field in fields(record)
        },
    )


def _observer_snapshot(population: Population) -> Population:
    """Detach every observation from the executable population and its cache.

    Pandas deep copies retain object-cell referents and some immutable-by-API
    axis/category buffers. An in-memory, in-band round trip copies those too;
    only pandas objects from this admitted population are serialized here.
    No external pickle bytes are accepted, retained, or persisted. Frame and
    graph records are reconstructed explicitly to avoid reflective copy/pickle
    writes to their dataclass namespaces (which source identities may seal).

    When enabled, this costs one full detached population and a temporary
    serialized table buffer per callback. Observers may retain that snapshot;
    changing it immediately or later cannot change a kernel input or store write.
    """
    frame = population.frame
    tables = {name: frame.table(name) for name in frame.entities}
    tables.update({name: frame.link(name) for name in frame.links})
    tables, strata = pickle.loads(pickle.dumps((tables, frame.strata), protocol=5))
    snapshot = Frame(
        tables,
        replace(
            frame.schema,
            group_entities=deepcopy(frame.schema.group_entities),
            links=tuple(_detached_record(link) for link in frame.schema.links),
        ),
        {
            entity: Weights(
                frame.weights_for(entity).values, frame.weights_for(entity).kind
            )
            for entity in frame.weighted_entities
        },
        strata,
        mass_log=tuple(_detached_record(record) for record in frame.mass_log),
        # ``Frame.__init__`` re-freezes metadata, which rebuilds every nested
        # mapping, so the snapshot shares no metadata object with its parent.
        metadata=frame.metadata,
    )
    return Population(
        snapshot,
        population.version,
        dict(population.owners),
        dict(population.weight_kind),
        mass_ledger=tuple(
            _detached_record(record) for record in population.mass_ledger
        ),
        design_weights=population.design_weights,
    )


def _update_scalar(digest: hashlib._Hash, value: object) -> None:
    if value is pd.NA:
        payload = b"pd.NA"
    elif value is pd.NaT:
        payload = b"pd.NaT"
    elif value is None:
        payload = b"None"
    elif isinstance(value, (float, np.floating)):
        payload = b"f" + np.asarray([value], dtype=np.float64).tobytes()
    elif isinstance(value, (bool, np.bool_)):
        payload = b"b1" if bool(value) else b"b0"
    elif isinstance(value, (int, np.integer)):
        payload = b"i" + str(int(value)).encode("ascii")
    elif isinstance(value, str):
        payload = b"s" + value.encode("utf-8")
    elif isinstance(value, (bytes, np.bytes_)):
        payload = b"y" + bytes(value)
    else:
        payload = b"r" + repr(value).encode("utf-8")
    digest.update(len(payload).to_bytes(8, "little"))
    digest.update(payload)


def _update_array(digest: hashlib._Hash, values: object) -> None:
    array = np.asarray(values)
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(array.shape).encode("ascii"))
    digest.update(b"\0")
    if array.dtype.hasobject:
        for value in array.ravel(order="C"):
            _update_scalar(digest, value)
    else:
        digest.update(_memory_bytes(np.ascontiguousarray(array)))


#: Values in each contiguous piece a strided column is copied into while
#: ``_update_memory`` hashes it: 8 MiB of float64.
_STRIDED_PIECE_VALUES = 2**20


def _update_framed(digest: hashlib._Hash, payload: bytes) -> None:
    """Add ``payload`` after its length, as 8 bytes, little-endian."""

    digest.update(len(payload).to_bytes(8, "little"))
    digest.update(payload)


def _memory_bytes(array: np.ndarray) -> memoryview:
    """The bytes a C-contiguous array stores, without copying them.

    ``memoryview`` refuses ``datetime64`` and ``timedelta64`` arrays, so those
    are read through a ``uint8`` view of the same memory.
    """

    if array.dtype.kind in "mM":
        array = array.view(np.uint8)
    return memoryview(array).cast("B")


def _update_memory(digest: hashlib._Hash, array: np.ndarray) -> None:
    """Add the bytes a NumPy array stores, in C order, whatever its layout.

    A C-contiguous array is hashed where it lies. A strided one is copied in
    contiguous pieces of at most ``_STRIDED_PIECE_VALUES`` values, so it adds
    the same bytes as its contiguous copy without holding a second copy of the
    whole column.
    """

    if array.flags.c_contiguous:
        digest.update(_memory_bytes(array))
        return
    for start in range(0, len(array), _STRIDED_PIECE_VALUES):
        # No name holds the piece, so it is freed before the next one is made.
        digest.update(
            _memory_bytes(
                np.ascontiguousarray(array[start : start + _STRIDED_PIECE_VALUES])
            )
        )


def _update_dtype(digest: hashlib._Hash, dtype: object) -> None:
    """Add a column's dtype: its ``repr``, or a categorical's parts.

    A dtype's ``repr`` names what its ``str`` leaves out, such as a
    ``StringDtype``'s storage. A categorical dtype's ``repr`` is pandas
    display text instead, which wraps at ``display.width`` and leaves out
    categories past ``display.max_seq_items``, so a kernel that sets either
    option would change it. That dtype adds whether it is ordered, its
    categories' dtype and every category.
    """

    if isinstance(dtype, pd.CategoricalDtype):
        _update_framed(digest, f"category ordered={dtype.ordered}".encode())
        if dtype.categories is not None:
            _update_framed(digest, repr(dtype.categories.dtype).encode("utf-8"))
            _update_array(digest, dtype.categories.to_numpy(copy=False))
        return
    _update_framed(digest, repr(dtype).encode("utf-8"))


#: What ``_update_series`` adds before a text column's buffers, after the
#: column's dtype and length. A column hashed one value at a time adds an
#: array's header there instead, which starts with its dtype's name, so the
#: two never read alike.
_TEXT_BUFFERS_MARKER = b"\x01"


def _update_series(digest: hashlib._Hash, series: pd.Series) -> None:
    """Add one column's dtype, its length and its values, but not its index.

    ``_update_dtype`` adds the dtype. A column of a NumPy dtype other than
    object adds the memory it stores, and a masked column (``Int64``,
    ``boolean``, ``Float64``) the memories of its values and its mask, so a
    NaN's payload, the sign of a zero, a value under a null and a bool byte
    other than 0 or 1 all enter; for these the dtype and the length fix how
    many bytes follow. A text column, a ``StringDtype`` column or an object
    column of strings alone, adds a marker byte and the arrays of
    ``text_buffers.column_text_buffers``: its offsets, the UTF-8 bytes the
    store writes and, for a ``StringDtype``, its null mask. Every other
    column (object, categorical, a datetime with a time zone) adds its values
    one at a time through ``_update_scalar``, which writes each value after
    its own length. ``_context_digest`` adds each table's index once, before
    its columns.
    """

    _update_dtype(digest, series.dtype)
    digest.update(len(series).to_bytes(8, "little"))
    extension = series.array
    data = getattr(extension, "_data", None)
    mask = getattr(extension, "_mask", None)
    if isinstance(data, np.ndarray) and isinstance(mask, np.ndarray):
        _update_memory(digest, data)
        _update_memory(digest, mask)
    elif isinstance(series.dtype, np.dtype) and not series.dtype.hasobject:
        _update_memory(digest, series.to_numpy(copy=False))
    elif (
        buffers := text_buffers.column_text_buffers(series, as_written=True)
    ) is not None:
        # A text column adds its offsets, bytes and (for a StringDtype) null
        # mask, each value's bytes as the store writes them. Each array's size
        # follows from the length and the last offset, so the stored column
        # can be read back from what is hashed.
        digest.update(_TEXT_BUFFERS_MARKER)
        for buffer in buffers:
            _update_memory(digest, buffer)
    else:
        _update_array(digest, series.to_numpy(dtype=object, copy=False))


def _context_digest(context: KernelContext) -> bytes:
    """Hash a kernel's input data, to compare before and after its run.

    The digest covers the context's tables, weights, strata, artifacts, frame
    metadata, frame column order and frame mass log; not its node, params,
    random generator, source paths, tolerances or numeric scopes. A kernel
    input shares the population's memory (amendment 31), and ``np.add.at``
    writes even into a read-only array, so the executor compares this digest
    before and after each step's ``run`` and refuses the step when they
    differ. Each entity name and column name is added after its length, each
    table's column count and row index before its columns, and each column
    through ``_update_series``.
    """

    digest = hashlib.sha256(b"microcosm-graph/kernel-context/2\0")
    for entity in sorted(context.tables):
        table = context.tables[entity]
        _update_framed(digest, entity.encode("utf-8"))
        digest.update(len(table.columns).to_bytes(8, "little"))
        _update_array(digest, table.index.to_numpy(copy=False))
        for column in table.columns:
            _update_framed(digest, str(column).encode("utf-8"))
            _update_series(digest, table[column])
    for entity in sorted(context.weights):
        weights = context.weights[entity]
        digest.update(entity.encode("utf-8") + b"\0")
        digest.update(weights.kind.value.encode("ascii") + b"\0")
        _update_array(digest, weights.values)
    _update_array(digest, context.strata.index.to_numpy(copy=False))
    _update_series(digest, context.strata)
    for name, value in sorted(context.artifacts.items()):
        digest.update(
            canonical_json(
                (
                    name,
                    value.key,
                    value.producer_key,
                    value.type.name,
                    value.type.schema_version,
                    scope_payload(value.numerics),
                )
            )
        )
        digest.update(len(value.payload).to_bytes(8, "little"))
        digest.update(value.payload)
    # The amendment-27 frame fields are kernel inputs like any other, so B4's
    # before/after comparison covers them too. They are handed out detached
    # (`_project_context`), so a kernel that rewrites one cannot reach the
    # live version -- but it can still make its own node's output a function
    # of something other than what it was given, and that is what this
    # catches.
    digest.update(b"frame-metadata\0")
    digest.update(_frame_metadata_payload(context.frame_metadata))
    digest.update(b"frame-column-order\0")
    # Frame both levels: flattening entity names and columns lets a changed
    # mapping reinterpret an entity name as a column without changing bytes.
    digest.update(len(context.frame_column_order).to_bytes(8, "little"))
    for entity, columns in context.frame_column_order.items():
        _update_scalar(digest, entity)
        digest.update(len(columns).to_bytes(8, "little"))
        for column in columns:
            _update_scalar(digest, column)
    digest.update(b"frame-mass-log\0")
    for record in context.frame_mass_log:
        for value in (
            getattr(record, "entity", None),
            getattr(record, "old_total", None),
            getattr(record, "new_total", None),
            getattr(record, "declared_factor", None),
            getattr(record, "reason", None),
        ):
            _update_scalar(digest, value)
    return digest.digest()


#: What a metadata tree digests to when the store codec cannot encode it.
#: Reached only after a kernel has replaced a value with something ``Frame``
#: would never have admitted, which is itself the mutation being reported.
_UNCODABLE_FRAME_METADATA = b"<frame metadata outside the store codec>"


def _frame_metadata_payload(metadata: Mapping[str, object]) -> bytes:
    """Digest bytes for a frame-metadata view, without trusting its contents.

    ``store._encode_frame_metadata`` is the codec the frame format already
    uses, so an unchanged view digests exactly as it persists. It is a codec
    for *valid* metadata, though, and this runs a second time after a kernel
    has held the object: it has to report a mutation rather than raise while
    computing the comparison that would report it.
    """

    try:
        return canonical_json(_encode_frame_metadata(metadata))
    except (TypeError, ValueError, RecursionError):
        return _UNCODABLE_FRAME_METADATA


def _structural_columns(frame: Frame, entity: str) -> list[str]:
    columns = [frame.schema.entity_id_column(entity)]
    if entity == frame.schema.person_entity:
        columns.extend(
            frame.schema.membership_column(group)
            for group in frame.schema.group_entities
        )
    return columns


def _materialized_expand_coordinates(node: Node) -> frozenset[tuple[str, str]]:
    """Return and validate the carried EXPAND cells an ordinary node claims."""

    try:
        return materialized_expand_coordinates(node)
    except GraphError as error:
        raise NodeRejected(str(error)) from error


def _expand_rewrite_coordinates(
    compiled: CompiledGraph, node: Node
) -> frozenset[tuple[str, str]]:
    """Return overlays an EXPAND's full-cell same-version claimant rewrites."""

    if node.structural is not StructuralDelta.EXPAND:
        return frozenset()
    overlay_coordinates = _expand_writer_coordinates(node)
    rewrites: set[tuple[str, str]] = set()
    for (version, entity, column), owner_id in compiled.owners.items():
        coordinate = (entity, column)
        if version != node.id or coordinate not in overlay_coordinates:
            continue
        owner = compiled.graph.node(owner_id)
        output = next(
            candidate
            for candidate in owner.outputs
            if (candidate.entity, candidate.column) == coordinate
        )
        if output.rewrite and output.rows == ROWS_ALL:
            rewrites.add(coordinate)
    return frozenset(rewrites)


def _project_context(
    node: Node,
    population: Population | None,
    *,
    key: str,
    sources: Mapping[str, Path],
    tolerances: Mapping[tuple[str, str], Tolerance | None],
    numerics: Mapping[tuple[str, str], NumericScope],
    artifacts: Mapping[str, ArtifactValue] | None = None,
    mass_log: tuple[MassChangeRecord, ...] = (),
) -> KernelContext:
    """Project one node's frozen inputs out of the population it reads.

    ``mass_log`` is the ``Frame`` mass log this node's *key* binds, which is
    not in general the cumulative log carried by ``population``: see the
    boundary selection in :func:`_execute_graph`.  It defaults to the empty log,
    so a caller that projects a context outside the executor states no mass
    history rather than inheriting one it never bound (amendment 27).
    """

    if population is None:
        return KernelContext(
            node=node,
            tables=MappingProxyType({}),
            weights=MappingProxyType({}),
            strata=pd.Series([], dtype=object, name="stratum"),
            params=node.params,
            rng=np.random.default_rng(seed(key)),
            sources=MappingProxyType({name: sources[name] for name in node.sources}),
            artifacts={} if artifacts is None else artifacts,
            tolerances=tolerances,
            numerics=numerics,
        )

    frame = population.frame
    slices: dict[str, list[object]] = {}
    for slice_ in node.inputs:
        slices.setdefault(slice_.entity, []).append(slice_)

    materialized = _materialized_expand_coordinates(node)
    for entity, column in materialized:
        coordinate = (entity, column)
        if population.owners.get(coordinate) != population.version:
            raise NodeRejected(
                f"Node {node.id!r} materialized EXPAND output "
                f"{entity}.{column!s} was not "
                f"installed by population version {population.version!r}."
            )

    tables: dict[str, pd.DataFrame] = {}
    entity_masks: dict[str, np.ndarray] = {}
    projected_entities = set(slices)
    projected_entities.update(owned.entity for owned in node.outputs)
    for entity in sorted(projected_entities):
        table = frame.table(entity)
        entity_slices = slices.get(entity, [])
        row_specs = {slice_.rows for slice_ in entity_slices}
        if len(row_specs) > 1:
            raise NodeRejected(
                f"Node {node.id!r} declares incompatible row masks for entity "
                f"{entity!r}; KernelContext has one table per entity."
            )
        columns = _structural_columns(frame, entity)
        for slice_ in entity_slices:
            columns.extend(slice_.columns)
        for owned in node.outputs:
            if owned.entity != entity or not owned.rewrite:
                continue
            if owned.column not in table:
                raise NodeRejected(
                    f"Node {node.id!r} rewrite incumbent "
                    f"{owned.entity}.{owned.column} is absent."
                )
            columns.append(owned.column)
        for materialized_entity, materialized_column in sorted(materialized):
            if materialized_entity != entity:
                continue
            if materialized_column not in table:
                raise NodeRejected(
                    f"Node {node.id!r} materialized EXPAND output "
                    f"{materialized_entity}.{materialized_column} is absent."
                )
            columns.append(materialized_column)
        columns = list(dict.fromkeys(columns))
        if row_specs and next(iter(row_specs)) != ROWS_ALL:
            row_column = str(next(iter(row_specs)))
            mask = _mask_values(table, row_column, node_id=node.id)
        else:
            mask = np.ones(len(table), dtype=np.bool_)
        entity_masks[entity] = mask
        # Kernel inputs (amendment 31). A kernel's tables and strata are new
        # pandas objects over read-only views (``microcosm.frame.read_only``):
        # of the population's own memory for a node that reads every row, and
        # of the one copy ``.loc`` makes of the selected rows otherwise. A
        # pandas write lands only in the kernel's own table, where the
        # before/after context digest sees it, and an item write raises.
        # ``np.<ufunc>.at`` writes even into a read-only array, so such a write
        # reaches the population's memory; the digest then rejects the node
        # before its result is applied or stored.
        selected = table if mask.all() else table.loc[mask, columns]
        tables[entity] = read_only_table(selected, columns)

    weights: dict[str, Weights] = {}
    for entity in sorted(projected_entities):
        try:
            effective = frame.resolve_weights(entity)
        except ValueError:
            if entity in frame.weighted_entities:
                raise
            # Some coarser groups contain members whose inherited person
            # weights differ, so Frame deliberately refuses to invent one
            # group weight.  The frozen context has no "needs weights" bit;
            # omit that ambiguous inherited entry while retaining its table.
            continue
        values = effective.values[entity_masks[entity]]
        weights[entity] = Weights(values=values, kind=effective.kind)

    person_mask = entity_masks.get(
        frame.schema.person_entity,
        np.ones(frame.n(frame.schema.person_entity), dtype=np.bool_),
    )
    strata_source = frame.strata if person_mask.all() else frame.strata.loc[person_mask]
    strata = read_only_strata(strata_source)
    # The projection above orders each table by declaration, not by the
    # version's own layout, so a consumer rebuilding the version's tables
    # needs that layout separately -- restricted to what it was given, so it
    # never learns the name of a column it cannot read (amendment 27).
    column_order: dict[str, tuple[str, ...]] = {}
    for entity, table in tables.items():
        projected = set(table.columns)
        column_order[entity] = tuple(
            column for column in frame.table(entity).columns if column in projected
        )
    return KernelContext(
        node=node,
        tables=MappingProxyType(tables),
        weights=MappingProxyType(weights),
        strata=strata,
        params=node.params,
        rng=np.random.default_rng(seed(key)),
        sources=MappingProxyType({name: sources[name] for name in node.sources}),
        artifacts={} if artifacts is None else artifacts,
        # Detached before the kernel sees them: a frozen dataclass still
        # yields to ``object.__setattr__``, so passing the version's own
        # ``_FrozenMapping`` leaves and mass records by reference would make
        # every kernel -- and anything that retains a context past its own
        # mutation check -- a live handle on the population (amendment 27).
        frame_metadata=deepcopy(frame.metadata),
        frame_mass_log=tuple(_detached_record(record) for record in mass_log),
        frame_column_order=MappingProxyType(column_order),
        tolerances=tolerances,
        numerics=numerics,
    )


_NUMERIC_RANK = {
    Numeric.BITWISE: 0,
    Numeric.PLATFORM_BITWISE: 1,
    Numeric.TOLERANCE_BOUND: 2,
}


def _input_numerics(
    compiled: CompiledGraph,
    node_id: str,
    kernels: KernelRegistry,
    *,
    writers: Mapping[tuple[str, str], tuple[str, ...]] | None = None,
) -> Mapping[tuple[str, str], NumericScope]:
    """Resolve each read coordinate to its loosest writer numeric scope."""

    writer_map = _input_writers(compiled, node_id) if writers is None else writers
    resolved: dict[tuple[str, str], NumericScope] = {}
    for coordinate, writer_ids in writer_map.items():
        capabilities = tuple(
            kernels.get(compiled.graph.node(writer_id).kernel).capabilities
            for writer_id in writer_ids
        )
        numeric = max(
            (capability.numeric for capability in capabilities),
            key=_NUMERIC_RANK.__getitem__,
            default=Numeric.BITWISE,
        )
        bounds = tuple(
            capability.tolerance
            for capability in capabilities
            if capability.numeric is Numeric.TOLERANCE_BOUND
        )
        tolerance = (
            None
            if not bounds
            else Tolerance(
                rtol=max(bound.rtol for bound in bounds if bound is not None),
                atol=max(bound.atol for bound in bounds if bound is not None),
                ulps=max(bound.ulps for bound in bounds if bound is not None),
            )
        )
        platform = (
            graph_keys.platform_fingerprint()
            if any(
                capability.numeric is Numeric.PLATFORM_BITWISE
                for capability in capabilities
            )
            else None
        )
        resolved[coordinate] = NumericScope(
            numeric=numeric,
            tolerance=tolerance,
            platform=platform,
        )
    return MappingProxyType(resolved)


def _input_tolerances(
    compiled: CompiledGraph,
    node_id: str,
    kernels: KernelRegistry,
    *,
    writers: Mapping[tuple[str, str], tuple[str, ...]] | None = None,
    numerics: Mapping[tuple[str, str], NumericScope] | None = None,
) -> Mapping[tuple[str, str], Tolerance | None]:
    """Project each input numeric scope to its legacy tolerance value."""

    scopes = (
        _input_numerics(compiled, node_id, kernels, writers=writers)
        if numerics is None
        else numerics
    )
    return MappingProxyType(
        {coordinate: scope.tolerance for coordinate, scope in scopes.items()}
    )


def _input_writers(
    compiled: CompiledGraph,
    node_id: str,
    *,
    receipts: Mapping[str, NodeReceipt] | None = None,
) -> Mapping[tuple[str, str], tuple[str, ...]]:
    """Return causal writer lists for explicit, rewrite, and claim reads."""

    node = compiled.graph.node(node_id)
    if node.structural is StructuralDelta.CREATE:
        return MappingProxyType({})
    input_version = (
        compiled.versions[node_id]
        if node.structural is StructuralDelta.NONE
        else node.base
    )
    assert input_version is not None
    coordinates = {
        (owned.entity, owned.column) for owned in node.outputs if owned.rewrite
    }
    coordinates.update(_materialized_expand_coordinates(node))
    coordinates.update(
        (slice_.entity, column) for slice_ in node.inputs for column in slice_.columns
    )
    writers: dict[tuple[str, str], tuple[str, ...]] = {}
    for coordinate in sorted(coordinates):
        entity, column = coordinate
        writers[coordinate] = _writers_of(
            compiled,
            input_version,
            entity,
            column,
            exclude_node=node.id,
            receipts=receipts,
        )
    return MappingProxyType(writers)


def _expand_writer_coordinates(node: Node) -> frozenset[tuple[str, str]]:
    """Coordinates an EXPAND declares it may materialize."""

    if node.structural is not StructuralDelta.EXPAND:
        return frozenset()
    return frozenset((entity, column) for entity, column, _dtype in _expand_cells(node))


def _expand_declared_payload(node: Node) -> list[str]:
    """Canonical receipt spellings of every declared EXPAND coordinate."""

    return [
        f"{entity}.{column}"
        for entity, column in sorted(_expand_writer_coordinates(node))
    ]


def _parse_expand_declared(node: Node, raw: object) -> frozenset[tuple[str, str]]:
    """Validate the executor-authored EXPAND declaration attestation."""

    expected = tuple(_expand_declared_payload(node))
    if not isinstance(raw, list | tuple) or tuple(raw) != expected:
        raise ValueError(
            f"EXPAND node {node.id!r} expand_declared must exactly equal its "
            f"canonical declaration {expected!r}."
        )
    return _expand_writer_coordinates(node)


def _parse_expand_writes(
    node: Node, raw: object
) -> Mapping[tuple[str, str], tuple[str, ...]]:
    """Validate an executor-authored EXPAND coordinate/row-class record."""

    if not isinstance(raw, Mapping):
        raise ValueError(f"EXPAND node {node.id!r} expand_writes must be a mapping.")
    declared = _expand_writer_coordinates(node)
    parsed: dict[tuple[str, str], tuple[str, ...]] = {}
    for spelling, raw_classes in raw.items():
        if not isinstance(spelling, str) or spelling.count(".") != 1:
            raise ValueError(
                f"EXPAND node {node.id!r} expand_writes coordinate {spelling!r} "
                "must be an 'entity.column' string."
            )
        entity, column = spelling.split(".")
        coordinate = (entity, column)
        if coordinate not in declared:
            raise ValueError(
                f"EXPAND node {node.id!r} expand_writes names undeclared "
                f"coordinate {spelling!r}."
            )
        if not isinstance(raw_classes, list | tuple) or not raw_classes:
            raise ValueError(
                f"EXPAND node {node.id!r} expand_writes {spelling!r} must name "
                "at least one row class."
            )
        classes = tuple(raw_classes)
        if any(not isinstance(value, str) for value in classes):
            raise ValueError(
                f"EXPAND node {node.id!r} expand_writes {spelling!r} row classes "
                "must be strings."
            )
        canonical = tuple(value for value in _EXPAND_WRITE_CLASSES if value in classes)
        if classes != canonical:
            raise ValueError(
                f"EXPAND node {node.id!r} expand_writes {spelling!r} row classes "
                f"must be unique and ordered as {_EXPAND_WRITE_CLASSES!r}."
            )
        parsed[coordinate] = classes
    return MappingProxyType(parsed)


def _validate_materialized_expand_outputs(
    compiled: CompiledGraph,
    node: Node,
    population: Population | None,
    receipts: Mapping[str, NodeReceipt],
) -> None:
    """Bind the no-Slice materialization bridge to its immediate EXPAND."""

    if "materialized_expand_outputs" not in node.params:
        return
    materialized = _materialized_expand_coordinates(node)
    if population is None:
        raise NodeRejected(
            f"Node {node.id!r} uses materialized_expand_outputs without an "
            "incumbent population; an immediate EXPAND population is required."
        )
    holder = compiled.graph.node(population.version)
    if holder.structural is not StructuralDelta.EXPAND:
        raise NodeRejected(
            f"Node {node.id!r} uses materialized_expand_outputs on population "
            f"version {population.version!r}, whose holder is {holder.structural.name}; "
            "an immediate EXPAND population is required."
        )
    holder_receipt = receipts.get(holder.id)
    if holder_receipt is None:  # compiled population ancestry should prevent this
        raise NodeRejected(
            f"Node {node.id!r} cannot validate materialized_expand_outputs: "
            f"EXPAND population version {holder.id!r} has no runtime receipt."
        )
    try:
        expand_declared = _parse_expand_declared(
            holder, holder_receipt.receipt.get("expand_declared")
        )
    except ValueError as error:  # executor-authored receipts cannot be malformed
        raise NodeRejected(
            f"Node {node.id!r} cannot validate materialized_expand_outputs for "
            f"EXPAND population version {holder.id!r}: {error}"
        ) from error
    for entity, column in sorted(materialized):
        if (entity, column) not in expand_declared:
            raise NodeRejected(
                f"Node {node.id!r} names materialized EXPAND output "
                f"{entity}.{column}, but EXPAND population version {holder.id!r} "
                "did not declare that coordinate."
            )


def _writers_of(
    compiled: CompiledGraph,
    version: str,
    entity: str,
    column: str,
    *,
    exclude_node: str | None = None,
    receipts: Mapping[str, NodeReceipt] | None = None,
) -> tuple[str, ...]:
    """All nodes that wrote rows of ``entity.column`` as seen from ``version``.

    The result is in causal order: the originating producer, EXPAND
    materializers, rewrites, and materialization claimants. Structural nodes
    that only carry the coordinate do not appear.
    """

    coordinate = (entity, column)
    newest_first: list[str] = []

    def add(writer_id: str) -> None:
        if writer_id != exclude_node and writer_id not in newest_first:
            newest_first.append(writer_id)

    while True:
        holder = compiled.graph.node(version)
        owner_id = compiled.owners.get((version, entity, column))
        if owner_id is not None:
            owner = compiled.graph.node(owner_id)
            output = next(
                owned
                for owned in owner.outputs
                if (owned.entity, owned.column) == coordinate
            )
            inherited = (
                output.rewrite
                or output.rows != ROWS_ALL
                or coordinate in _materialized_expand_coordinates(owner)
            )
            add(owner_id)
            if not inherited:
                break

        if _expand_wrote_rows(holder, coordinate, receipts):
            add(holder.id)
        if holder.structural is StructuralDelta.CREATE or holder.base is None:
            break
        version = holder.base
    return tuple(reversed(newest_first))


def _expand_wrote_rows(
    node: Node,
    coordinate: tuple[str, str],
    receipts: Mapping[str, NodeReceipt] | None,
) -> bool:
    """Whether this EXPAND actually wrote any row of a coordinate."""

    if coordinate not in _expand_writer_coordinates(node):
        return False
    if receipts is None:
        # Static preflight has no runtime receipt with which to refine the
        # declaration. Exact writer ids are checked during execution.
        return True
    node_receipt = receipts.get(node.id)
    if node_receipt is None:
        return False
    try:
        writes = _parse_expand_writes(node, node_receipt.receipt.get("expand_writes"))
    except ValueError as error:  # executor-authored receipts cannot be malformed
        raise NodeRejected(str(error)) from error
    return coordinate in writes


def _validate_series(
    node: Node,
    owned: Owned,
    series: pd.Series,
    population: Population,
) -> None:
    if not isinstance(series, pd.Series):
        raise NodeRejected(
            f"Node {node.id!r} output {owned.entity}.{owned.column} is "
            f"{type(series).__name__}, not a pandas Series."
        )
    if series.index.has_duplicates:
        raise NodeRejected(
            f"Node {node.id!r} output {owned.entity}.{owned.column} repeats ids."
        )
    expected = _owned_ids(population.frame, owned, node_id=node.id)
    actual = pd.Index(series.index)
    if len(actual) != len(expected) or set(actual.tolist()) != set(expected.tolist()):
        missing = expected.difference(actual).tolist()[:5]
        extra = actual.difference(expected).tolist()[:5]
        raise NodeRejected(
            f"Node {node.id!r} output {owned.entity}.{owned.column} ids do not "
            f"equal its owned ids; missing={missing}, extra={extra}."
        )
    if not _dtype_matches(series, owned.dtype):
        raise NodeRejected(
            f"Node {node.id!r} output {owned.entity}.{owned.column} has dtype "
            f"{series.dtype!s}, not declared {owned.dtype!r}."
        )
    if owned.ownership is Ownership.ABSENT and not series.isna().all():
        raise NodeRejected(
            f"Node {node.id!r} wrote a value into ABSENT-owned "
            f"{owned.entity}.{owned.column}."
        )


def _validate_filter_mask(node: Node, series: object, population: Population) -> None:
    if not isinstance(series, pd.Series):
        raise NodeRejected(f"FILTER node {node.id!r} mask is not a pandas Series.")
    if series.index.has_duplicates:
        raise NodeRejected(f"FILTER node {node.id!r} mask repeats person ids.")
    frame = population.frame
    person_entity = frame.schema.person_entity
    id_column = frame.schema.entity_id_column(person_entity)
    expected = pd.Index(
        frame.table(person_entity)[id_column].to_numpy(copy=True), name=id_column
    )
    actual = pd.Index(series.index)
    if len(actual) != len(expected) or set(actual.tolist()) != set(expected.tolist()):
        raise NodeRejected(
            f"FILTER node {node.id!r} mask ids do not equal the base person ids."
        )
    if not (
        series.dtype == np.dtype(np.bool_) or isinstance(series.dtype, pd.BooleanDtype)
    ):
        raise NodeRejected(
            f"FILTER node {node.id!r} mask has dtype {series.dtype!s}, not bool."
        )
    if series.isna().any():
        raise NodeRejected(f"FILTER node {node.id!r} mask contains nulls.")


def _validate_create(node: Node, frame: Frame) -> None:
    try:
        frame.revalidate()
    except (TypeError, ValueError) as error:
        raise NodeRejected(
            f"Node {node.id!r} returned an invalid Frame: {error}"
        ) from error
    # Amendment 15: every name the graph will spell as entity.column is dot-free.
    dotted_names = sorted(
        name
        for entity in frame.entities
        for name in (entity, *map(str, frame.table(entity).columns))
        if "." in name
    )
    if dotted_names:
        raise NodeRejected(
            f"CREATE node {node.id!r} returned a Frame with dotted names "
            f"{dotted_names[:5]}; entity and column names may not contain '.'."
        )
    expected_columns = {(owned.entity, owned.column) for owned in node.outputs}
    actual_columns = {
        (entity, str(column))
        for entity in frame.entities
        for column in frame.table(entity).columns
        if column not in _structural_columns(frame, entity)
    }
    if actual_columns != expected_columns:
        missing = sorted(expected_columns - actual_columns)
        extra = sorted(actual_columns - expected_columns)
        raise NodeRejected(
            f"CREATE node {node.id!r} data columns do not exactly equal its "
            f"declaration; missing={missing}, extra={extra}."
        )
    for owned in node.outputs:
        table = frame.table(owned.entity)
        if owned.column not in table:
            raise NodeRejected(
                f"CREATE node {node.id!r} did not load declared column "
                f"{owned.entity}.{owned.column}."
            )
        series = table[owned.column]
        if not _dtype_matches(series, owned.dtype):
            raise NodeRejected(
                f"CREATE node {node.id!r} loaded {owned.entity}.{owned.column} "
                f"as {series.dtype!s}, not {owned.dtype!r}."
            )
        if owned.ownership is Ownership.ABSENT and not series.isna().all():
            raise NodeRejected(
                f"CREATE node {node.id!r} loaded a value into ABSENT-owned "
                f"{owned.entity}.{owned.column}."
            )


def _validate_result(
    node: Node,
    kernel_capabilities: Capabilities,
    result: KernelResult,
    population: Population | None,
    *,
    cache_hit: bool = False,
) -> tuple[dict[str, object], dict[str, bytes]]:
    if not isinstance(result, KernelResult):
        raise NodeRejected(
            f"Node {node.id!r} kernel returned {type(result).__name__}, not KernelResult."
        )
    if not isinstance(result.columns, Mapping):
        raise NodeRejected(f"Node {node.id!r} result.columns is not a mapping.")
    if result.expand is not None and not isinstance(result.expand, Mapping):
        raise NodeRejected(f"Node {node.id!r} result.expand is not a mapping.")
    if not isinstance(result.artifacts, Mapping):
        raise NodeRejected(f"Node {node.id!r} result.artifacts is not a mapping.")
    if not isinstance(result.receipt, Mapping):
        raise NodeRejected(f"Node {node.id!r} result.receipt is not a mapping.")
    if result.strata is not None and not isinstance(result.strata, pd.Series):
        raise NodeRejected(f"Node {node.id!r} result.strata is not a Series.")
    if result.strata is not None and (
        cache_hit or node.structural is not StructuralDelta.EXPAND or not node.entrants
    ):
        raise NodeRejected(
            f"Node {node.id!r} returned entrant strata outside a fresh "
            "entrants=True EXPAND."
        )
    if kernel_capabilities.structural is not node.structural:
        raise NodeRejected(
            f"Node {node.id!r} declares structural={node.structural.value!r}, but "
            f"kernel capabilities declare {kernel_capabilities.structural.value!r}."
        )

    expected = {(owned.entity, owned.column): owned for owned in node.outputs}
    try:
        got = set(result.columns)
    except (TypeError, ValueError) as error:
        raise NodeRejected(
            f"Node {node.id!r} result.columns has malformed coordinates."
        ) from error
    if any(
        not isinstance(coordinate, tuple)
        or len(coordinate) != 2
        or any(not isinstance(part, str) for part in coordinate)
        for coordinate in got
    ):
        raise NodeRejected(
            f"Node {node.id!r} result.columns keys must be (entity, column) strings."
        )
    if node.structural is StructuralDelta.NONE:
        if got != set(expected):
            raise NodeRejected(
                f"Node {node.id!r} returned output keys {sorted(got)!r}, not exactly "
                f"its owned keys {sorted(expected)!r}."
            )
    elif node.structural is not StructuralDelta.EXPAND and got:
        raise NodeRejected(
            f"Structural node {node.id!r} returned column outputs; structural "
            "results use frame, keep, or weights."
        )

    if node.structural is StructuralDelta.FILTER:
        if population is None:  # pragma: no cover - compiler gives FILTER a base
            raise NodeRejected(f"FILTER node {node.id!r} has no base population.")
        _validate_filter_mask(node, result.keep, population)
    elif result.keep is not None:
        raise NodeRejected(f"Non-FILTER node {node.id!r} returned a keep mask.")

    if node.structural not in {StructuralDelta.CREATE, StructuralDelta.EXPAND} and (
        result.frame is not None
    ):
        raise NodeRejected(f"Node {node.id!r} returned a Frame outside CREATE/EXPAND.")
    if node.structural is StructuralDelta.CREATE and result.frame is None:
        raise NodeRejected(f"CREATE node {node.id!r} did not return a Frame.")
    if node.structural is StructuralDelta.EXPAND:
        if cache_hit and result.frame is None:
            raise NodeRejected(
                f"Cached EXPAND node {node.id!r} has no executor frame artifact."
            )
        if not cache_hit and result.frame is not None:
            raise NodeRejected(
                f"EXPAND node {node.id!r} returned a Frame; kernels return "
                "source lineage, cells, and weights, and the executor expands."
            )
        if not cache_hit and result.expand is None:
            raise NodeRejected(
                f"EXPAND node {node.id!r} returned no per-entity lineage."
            )
        if cache_hit and result.expand is not None:
            raise NodeRejected(
                f"Cached EXPAND node {node.id!r} returned kernel lineage instead "
                "of its executor frame artifact."
            )
    elif result.expand is not None:
        raise NodeRejected(f"Non-EXPAND node {node.id!r} returned expansion lineage.")
    if result.frame is not None and not isinstance(result.frame, Frame):
        raise NodeRejected(f"Node {node.id!r} result.frame is not a Frame.")
    if node.structural is StructuralDelta.CREATE:
        assert result.frame is not None
        _validate_create(node, result.frame)

    lineage_expand = node.structural is StructuralDelta.EXPAND
    if lineage_expand:
        weight_entity = node.params.get("expand_weight_entity")
        weight_kind = node.params.get("expand_weight_kind")
        if not isinstance(weight_entity, str) or not weight_entity:
            raise NodeRejected(
                f"EXPAND node {node.id!r} has no normative weight entity."
            )
        if not isinstance(weight_kind, str) or not weight_kind:
            raise NodeRejected(f"EXPAND node {node.id!r} has no normative weight kind.")
        if result.weights is None:
            raise NodeRejected(f"EXPAND node {node.id!r} returned no weights.")
    elif (node.weights is None) != (result.weights is None):
        state = "returned" if result.weights is not None else "did not return"
        raise NodeRejected(
            f"Node {node.id!r} {state} weights inconsistently with its declaration."
        )
    if result.weights is not None and not isinstance(result.weights, Weights):
        raise NodeRejected(f"Node {node.id!r} result.weights is not Weights.")

    if population is not None:
        for coordinate, owned in expected.items():
            _validate_series(node, owned, result.columns[coordinate], population)

    artifacts: dict[str, bytes] = {}
    for name, payload in result.artifacts.items():
        if not isinstance(name, str) or not name:
            raise NodeRejected(
                f"Node {node.id!r} artifact names must be non-empty strings."
            )
        if not isinstance(payload, bytes):
            raise NodeRejected(f"Node {node.id!r} artifact {name!r} is not bytes.")
        artifacts[name] = payload
    unavailable = execution_state(result.receipt) == "gate_exception"
    for output in node.artifact_outputs:
        if output.name not in artifacts and not unavailable:
            # A cached record that lacks a declared artifact is a miss, but
            # that decision belongs to `_require_record_shape`, which runs
            # inside the miss-to-recompute fallback. By the time a restored
            # result reaches here the record has already been accepted, so a
            # still-absent artifact is corruption, not a miss.
            error = StoreCorrupt if cache_hit else NodeRejected
            raise error(
                f"Node {node.id!r} is missing declared artifact {output.name!r}."
            )
    receipt = _normal_json_mapping(result.receipt, f"Node {node.id!r} receipt")
    try:
        validate_execution(
            receipt,
            kernel_capabilities,
            {output.name: output for output in node.artifact_outputs},
            artifacts,
            has_products=bool(
                result.columns or result.frame is not None or result.weights is not None
            ),
        )
    except ValueError as error:
        raise NodeRejected(
            f"Node {node.id!r} execution evidence rejected: {error}"
        ) from error
    if node.structural is StructuralDelta.EXPAND:
        if cache_hit:
            if not isinstance(receipt.get("expand"), dict):
                raise NodeRejected(
                    f"Cached EXPAND node {node.id!r} has no lineage receipt."
                )
        else:
            assert result.expand is not None
            try:
                receipt["expand"] = expand_lineage_receipt(result.expand)
                assert population is not None
                strata_receipt = entrant_strata_receipt(
                    population.frame, node, result.expand, result.strata
                )
            except (TypeError, ValueError) as error:
                raise NodeRejected(
                    f"EXPAND node {node.id!r} returned malformed lineage or "
                    f"entrant strata: {error}"
                ) from error
            receipt.pop("entrant_strata", None)
            if strata_receipt is not None:
                receipt["entrant_strata"] = strata_receipt
    if kernel_capabilities.role is KernelRole.GATE:
        outcome = receipt.get("outcome")
        if outcome not in GATE_OUTCOMES:
            raise NodeRejected(
                f"Gate node {node.id!r} returned outcome {outcome!r}; expected "
                f"one of {GATE_OUTCOMES!r}."
            )
    return receipt, artifacts


def _validate_entrant_materialization_contract(
    compiled: CompiledGraph,
    node: Node,
    population: Population | None,
    receipt: Mapping[str, object],
) -> None:
    """Require every entrant's carried data cells to have downstream claims."""

    if not node.entrants or population is None:
        return
    raw_expand = receipt.get("expand")
    if not isinstance(raw_expand, Mapping):
        return  # the ordinary EXPAND validation reports the malformed receipt
    entrant_entities: set[str] = set()
    for entity, entries in raw_expand.items():
        if not isinstance(entity, str) or not isinstance(entries, list):
            continue
        if any(
            isinstance(entry, list) and len(entry) == 2 and entry[1] is None
            for entry in entries
        ):
            entrant_entities.add(entity)

    frame = population.frame
    for entity in sorted(entrant_entities):
        if entity not in frame.entities:
            continue  # lineage validation supplies the node-naming rejection
        structural = set(_structural_columns(frame, entity))
        if (
            compiled.graph.mass_partition is not None
            and compiled.graph.mass_partition[0] == entity
        ):
            structural.add(compiled.graph.mass_partition[1])
        table = frame.table(entity)
        for column in table.columns:
            column = str(column)
            if column in structural:
                continue
            coordinate = (entity, column)
            claimant_id = compiled.owners.get((node.id, entity, column))
            if claimant_id is None:
                raise NodeRejected(
                    f"EXPAND node {node.id!r} entrant cell {entity}.{column} "
                    "has no materialized_expand_outputs ownership claim."
                )
            claimant = compiled.graph.node(claimant_id)
            claimed = claimant.params.get("materialized_expand_outputs", ())
            spelling = f"{entity}.{column}"
            output = next(
                (
                    owned
                    for owned in claimant.outputs
                    if (owned.entity, owned.column) == coordinate
                ),
                None,
            )
            if (
                not isinstance(claimed, tuple)
                or spelling not in claimed
                or output is None
                or output.rewrite
            ):
                raise NodeRejected(
                    f"EXPAND node {node.id!r} entrant cell {spelling} is not "
                    f"declared through node {claimant_id!r}'s "
                    "materialized_expand_outputs."
                )
            if output.rows != ROWS_ALL:
                raise NodeRejected(
                    f"EXPAND node {node.id!r} entrant cell {spelling} is claimed "
                    f"through masked rows {output.rows!r}; materialization bridge "
                    "claims must use rows='all'."
                )
            carried_dtype = _dtype_token(table[column])
            if output.dtype != carried_dtype:
                raise NodeRejected(
                    f"EXPAND node {node.id!r} entrant cell {spelling} is claimed "
                    f"as {output.dtype!r}; its carried dtype is {carried_dtype!r}."
                )


def _create_population(node: Node, frame: Frame) -> Population:
    # Entity ids and membership columns are structural Frame columns rather
    # than declaration-owned data cells, but Population ownership is total
    # over the physical carrier.  The CREATE version supplies all of them.
    return Population.from_frame(frame, node.id)


def _validate_population_declaration(node: Node, population: Population | None) -> None:
    """Reject declarations that cross implicit population boundaries."""

    if node.weights is not None and node.structural is StructuralDelta.NONE:
        raise NodeRejected(
            f"Node {node.id!r} declares a weight transition without creating a "
            "structural population version."
        )
    if population is None or node.structural is not StructuralDelta.NONE:
        return
    schema = population.frame.schema
    structural = {
        (entity, schema.entity_id_column(entity)) for entity in schema.entities
    }
    structural.update(
        (schema.person_entity, schema.membership_column(group))
        for group in schema.group_entities
    )
    for owned in node.outputs:
        if (owned.entity, owned.column) in structural:
            raise NodeRejected(
                f"Node {node.id!r} cannot own structural column "
                f"{owned.entity}.{owned.column}; use a structural node."
            )


def _apply_result(
    node: Node,
    result: KernelResult,
    population: Population | None,
    *,
    cache_hit: bool = False,
    mass_partition: tuple[str, str] | None = None,
    rewrite_coordinates: frozenset[tuple[str, str]] = frozenset(),
) -> Population:
    if (
        mass_partition is not None
        and node.structural is StructuralDelta.NONE
        and any(
            (owned.entity, owned.column) == mass_partition for owned in node.outputs
        )
    ):
        entity, column = mass_partition
        raise NodeRejected(
            f"Node {node.id!r} cannot own mass partition {entity}.{column}; "
            "partition values are fixed by the structural population."
        )
    if node.structural is StructuralDelta.CREATE:
        assert result.frame is not None
        return _create_population(node, result.frame)
    assert population is not None
    if (
        cache_hit
        and node.structural is StructuralDelta.EXPAND
        and result.frame is not None
    ):
        try:
            return restore_cached_expand(
                population,
                node,
                result,
                mass_partition=mass_partition,
                rewrite_coordinates=rewrite_coordinates,
            )
        except (TypeError, ValueError) as error:
            raise NodeRejected(
                f"Node {node.id!r} cached EXPAND rejected: {error}"
            ) from error
    if node.structural is StructuralDelta.FILTER:
        person_entity = population.frame.schema.person_entity
        id_column = population.frame.schema.entity_id_column(person_entity)
        ids = pd.Index(
            population.frame.table(person_entity)[id_column].to_numpy(copy=True),
            name=id_column,
        )
        mask = (
            result.keep.reindex(ids).to_numpy(dtype=np.bool_, copy=True)  # type: ignore[union-attr]
        )
        result = KernelResult(
            frame=population.frame.select(mask),
            weights=result.weights,
            artifacts=result.artifacts,
            receipt=result.receipt,
        )
    # The frozen context has no base-Frame field.  A pure REWEIGHT kernel can
    # therefore return only its typed replacement weights; the executor binds
    # those weights to the incumbent structural frame here.
    if node.structural is StructuralDelta.REWEIGHT and result.frame is None:
        result = KernelResult(
            columns=result.columns,
            frame=population.frame,
            weights=result.weights,
            artifacts=result.artifacts,
            receipt=result.receipt,
        )
    try:
        return patch(
            population,
            node,
            result,
            mass_partition=mass_partition,
            rewrite_coordinates=rewrite_coordinates,
        )
    except NodeRejected:
        raise
    except (TypeError, ValueError) as error:
        raise NodeRejected(f"Node {node.id!r} patch rejected: {error}") from error


def _series_for_column(table: pd.DataFrame, column: str, ids: pd.Index) -> pd.Series:
    return pd.Series(
        table[column].array.copy(),
        index=ids,
        name=column,
        dtype=table[column].dtype,
    )


def _version_series(
    frame: Frame,
) -> Iterator[tuple[tuple[str, str], tuple[pd.Series, str]]]:
    """Yield the columns a structural version stores, one copy at a time.

    They come sorted by entity and then by column, the order of the node's
    record. Each column is copied only when it is reached. Each entity's ids
    are copied once and shared by its columns: the store only reads them, so
    sharing them changes no stored byte. Holding every copy at once, each
    with its own ids, would cost about twice the frame at every structural
    write. Every dtype token is taken first, so an unsupported dtype is
    still refused before anything is written.
    """

    tokens = {
        entity: {
            column: _dtype_token(values)
            for column, values in frame.table(entity).items()
        }
        for entity in frame.entities
    }
    for entity in sorted(tokens):
        table = frame.table(entity)
        id_column = frame.schema.entity_id_column(entity)
        ids = pd.Index(table[id_column].to_numpy(copy=True), name=id_column)
        for column, token in sorted(tokens[entity].items()):
            # The copy is never bound to a name here, so once the write lets
            # it go nothing holds it.
            yield (entity, column), (_series_for_column(table, column, ids), token)


def _write_node(
    store: ContentStore,
    node: Node,
    *,
    key: str,
    kernel_impl_hash: str,
    capabilities: Capabilities,
    result: KernelResult,
    population: Population,
    receipt: Mapping[str, object],
    opaque_artifacts: Mapping[str, bytes],
    verify_existing: bool,
    typed_artifacts: Mapping[str, object] | None = None,
) -> tuple[dict[tuple[str, str], str], dict[str, object]]:
    written: Iterable[tuple[tuple[str, str], tuple[pd.Series, str]]]
    if node.structural is StructuralDelta.NONE:
        declared = {(owned.entity, owned.column): owned for owned in node.outputs}
        columns: dict[tuple[str, str], tuple[pd.Series, str]] = {}
        for coordinate, series in result.columns.items():
            columns[coordinate] = (series, declared[coordinate].dtype)
        written = sorted(columns.items())
    else:
        # A structural version stores every column it carries, so they are
        # copied and written one at a time rather than all held at once.
        written = _version_series(population.frame)

    column_entries: list[dict[str, str]] = []
    manifest_artifacts: dict[tuple[str, str], str] = {}
    for (entity, column), (series, token) in written:
        output_key = artifact_key(key, entity, column)
        store.put_column(
            output_key,
            series,
            declared_dtype=token,
            entity_ids=series.index,
            node_key=key,
            verify_existing=verify_existing,
        )
        column_entries.append({"entity": entity, "column": column, "key": output_key})
        manifest_artifacts[(entity, column)] = output_key
        # A structural column's copy goes before the next one is made.
        del series

    stored_frame_key: str | None = None
    if node.structural is not StructuralDelta.NONE:
        stored_frame_key = frame_key(key)
        store.put_frame(
            stored_frame_key,
            population.frame,
            node_key=key,
            verify_existing=verify_existing,
        )

    weight_entry: dict[str, str] | None = None
    if result.weights is not None:
        if node.weights is not None:
            entity = node.weights.entity
        elif node.structural is StructuralDelta.EXPAND and isinstance(
            node.params.get("expand_weight_entity"), str
        ):
            entity = str(node.params["expand_weight_entity"])
        else:  # defended by result validation
            raise NodeRejected(
                f"Node {node.id!r} returned weights without an entity contract."
            )
        id_column = population.frame.schema.entity_id_column(entity)
        ids = population.frame.table(entity)[id_column]
        weights_series = pd.Series(
            result.weights.values,
            index=pd.Index(ids.to_numpy(copy=True), name=id_column),
            dtype="float64",
            name="weights",
        )
        stored_weights_key = weights_key(key, entity)
        store.put_column(
            stored_weights_key,
            weights_series,
            declared_dtype="float64",
            entity_ids=weights_series.index,
            node_key=key,
            verify_existing=verify_existing,
        )
        weight_entry = {
            "entity": entity,
            "kind": result.weights.kind.value,
            "key": stored_weights_key,
        }

    opaque_entries: list[dict[str, str]] = []
    for name, payload in sorted(opaque_artifacts.items()):
        output_key = _opaque_artifact_key(key, name)
        store.put_bytes(
            output_key,
            payload,
            node_key=key,
            verify_existing=verify_existing,
        )
        opaque_entries.append({"name": name, "key": output_key})

    record: dict[str, object] = {
        # Schema 2 only when the node declares typed artifacts, so a graph
        # that predates amendment 19 keeps its schema-1 records and its
        # store hits; schema 3 only for a record carrying an executor
        # execution state (gate exception or unreached).
        "schema_version": 3
        if execution_state(receipt)
        else 2
        if typed_artifacts
        else 1,
        **({"typed_artifacts": dict(typed_artifacts)} if typed_artifacts else {}),
        "node_id": node.id,
        "node_key": key,
        "kernel_ref": node.kernel,
        "kernel_impl_hash": kernel_impl_hash,
        "capabilities": _capabilities_projection(capabilities),
        "receipt": dict(receipt),
        "columns": column_entries,
        "frame_key": stored_frame_key,
        "weight": weight_entry,
        "opaque": opaque_entries,
    }
    store.put_json(
        _cache_record_key(key),
        record,
        node_key=key,
        verify_existing=verify_existing,
    )
    return manifest_artifacts, record


def _require_record_shape(
    raw: object,
    node: Node,
    *,
    key: str,
    kernel_impl_hash: str,
    capabilities: Capabilities,
    typed_artifacts: Mapping[str, object] | None = None,
) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise StoreCorrupt(f"Cached receipt for node {node.id!r} is not an object.")
    required = {
        "schema_version",
        "node_id",
        "node_key",
        "kernel_ref",
        "kernel_impl_hash",
        "capabilities",
        "receipt",
        "columns",
        "frame_key",
        "weight",
        "opaque",
    }
    if typed_artifacts:
        required.add("typed_artifacts")
    if set(raw) != required:
        raise StoreCorrupt(
            f"Cached receipt for node {node.id!r} has fields {sorted(raw)}, "
            f"not {sorted(required)}."
        )
    raw_receipt = raw["receipt"]
    if not isinstance(raw_receipt, Mapping):
        raise StoreCorrupt(f"Cached node {node.id!r} receipt is malformed.")
    exceptional = execution_state(raw_receipt)
    if raw["schema_version"] != (3 if exceptional else 2 if typed_artifacts else 1):
        raise StoreUnavailable(
            f"Cached receipt for node {node.id!r} uses unsupported schema "
            f"{raw['schema_version']!r}."
        )
    try:
        validate_execution(
            raw_receipt,
            capabilities,
            (typed_artifacts or {}).get("outputs", {}),
            {
                entry.get("name"): entry.get("key")
                for entry in _record_entries(raw, "opaque")
            },
            has_products=bool(
                raw["columns"]
                or raw["frame_key"] is not None
                or raw["weight"] is not None
            ),
        )
    except ValueError as error:
        raise StoreCorrupt(
            f"Cached node {node.id!r} execution evidence rejected: {error}"
        ) from error
    if typed_artifacts:
        if raw.get("typed_artifacts") != dict(typed_artifacts):
            raise StoreCorrupt(
                f"Cached node {node.id!r} typed artifact contracts disagree with "
                "the graph."
            )
        opaque = _record_entries(raw, "opaque")
        names = [entry.get("name") for entry in opaque]
        if len(set(names)) != len(names):
            raise StoreCorrupt(f"Cached node {node.id!r} repeats an opaque artifact.")
        actual_outputs = {entry.get("name"): entry.get("key") for entry in opaque}
        for output in node.artifact_outputs:
            if exceptional:
                # The record proves the output was never produced; its
                # absence is that evidence, not a miss.
                continue
            if output.name not in actual_outputs:
                raise StoreMiss(
                    f"Cached node {node.id!r} is missing declared artifact "
                    f"{output.name!r}."
                )
            if actual_outputs[output.name] != _opaque_artifact_key(key, output.name):
                raise StoreCorrupt(
                    f"Cached node {node.id!r} artifact identity mismatch."
                )
    expected = (node.id, key, node.kernel, kernel_impl_hash)
    actual = (
        raw["node_id"],
        raw["node_key"],
        raw["kernel_ref"],
        raw["kernel_impl_hash"],
    )
    if actual != expected:
        raise StoreCorrupt(
            f"Cached receipt identity for node {node.id!r} is {actual!r}, "
            f"not {expected!r}."
        )
    expected_capabilities = _capabilities_projection(capabilities)
    stored_capabilities = raw["capabilities"]
    if (
        isinstance(stored_capabilities, Mapping)
        and "tolerance" not in stored_capabilities
    ):
        raise StoreMiss(
            f"Cached receipt for node {node.id!r} has legacy_capabilities: "
            "the schema-v1 contract omits tolerance."
        )
    if raw["capabilities"] != expected_capabilities:
        raise StoreMiss(
            f"Cached receipt capabilities for node {node.id!r} disagree with "
            "the registered kernel contract."
        )
    if node.structural is StructuralDelta.EXPAND and exceptional != "unreached":
        if "expand_writes" not in raw_receipt:
            raise StoreMiss(
                f"Cached EXPAND node {node.id!r} predates expand_writes provenance."
            )
        if "expand_declared" not in raw_receipt:
            raise StoreMiss(
                f"Cached EXPAND node {node.id!r} predates expand_declared provenance."
            )
        try:
            _parse_expand_declared(node, raw_receipt["expand_declared"])
            _parse_expand_writes(node, raw_receipt["expand_writes"])
        except ValueError as error:
            raise StoreCorrupt(
                f"Cached EXPAND node {node.id!r} has malformed EXPAND provenance."
            ) from error
    return raw


def _record_entries(
    record: Mapping[str, object], field: str
) -> list[dict[str, object]]:
    value = record[field]
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise StoreCorrupt(f"Cached node receipt field {field!r} is malformed.")
    return value  # type: ignore[return-value]


def _load_record(
    store: ContentStore,
    node: Node,
    *,
    key: str,
    kernel_impl_hash: str,
    capabilities: Capabilities,
    typed_artifacts: Mapping[str, object] | None = None,
) -> dict[str, object]:
    raw = store.load_json(_cache_record_key(key))
    return _require_record_shape(
        raw,
        node,
        key=key,
        kernel_impl_hash=kernel_impl_hash,
        capabilities=capabilities,
        typed_artifacts=typed_artifacts,
    )


def _tolerance_writer_payload(
    writers: Mapping[tuple[str, str], tuple[str, ...]],
) -> dict[str, list[str]]:
    return {
        f"{entity}.{column}": list(writer_ids)
        for (entity, column), writer_ids in writers.items()
    }


def _require_tolerance_writer_receipt(
    node: Node,
    record: Mapping[str, object],
    writers: Mapping[tuple[str, str], tuple[str, ...]],
    *,
    exact: bool,
) -> None:
    """Reject cache receipts predating or disagreeing with writer provenance."""

    expected = _tolerance_writer_payload(writers)
    if not expected:
        return
    raw_receipt = record.get("receipt")
    if not isinstance(raw_receipt, Mapping):
        raise StoreCorrupt(f"Cached node {node.id!r} receipt is malformed.")
    raw_capabilities = raw_receipt.get("capabilities")
    actual = (
        raw_capabilities.get("tolerance_writers")
        if isinstance(raw_capabilities, Mapping)
        else None
    )
    expected_coordinates = set(expected)
    matches = (
        actual == expected
        if exact
        else (isinstance(actual, Mapping) and set(actual) == expected_coordinates)
    )
    if not matches:
        raise StoreMiss(
            f"Cached node {node.id!r} has stale tolerance_writers provenance."
        )

    evidence = raw_receipt.get("evidence")
    if isinstance(evidence, Mapping) and "tolerance" in evidence:
        evidence_writers = evidence.get("tolerance_writers")
        evidence_matches = (
            evidence_writers == expected
            if exact
            else (
                isinstance(evidence_writers, Mapping)
                and set(evidence_writers) == expected_coordinates
            )
        )
        if not evidence_matches:
            raise StoreMiss(
                f"Cached node {node.id!r} has stale evidence "
                "tolerance_writers provenance."
            )


def _preflight_record(store: ContentStore, record: Mapping[str, object]) -> None:
    """Check that every object a cached record names is there and well formed.

    It reads no payload: under ``resume="require"`` every step is a hit, and
    each step's hit reads and checks its objects' contents once, before any
    kernel could run.
    """

    for entry in _record_entries(record, "columns"):
        store.check_metadata(str(entry.get("key")), kind="column")
    frame_artifact = record["frame_key"]
    if frame_artifact is not None:
        store.check_metadata(str(frame_artifact), kind="frame")
    weight = record["weight"]
    if weight is not None:
        if not isinstance(weight, dict) or "key" not in weight:
            raise StoreCorrupt("Cached node weight entry is malformed.")
        store.check_metadata(str(weight["key"]), kind="column")
    for entry in _record_entries(record, "opaque"):
        store.check_metadata(str(entry.get("key")), kind="bytes")


def _check_beside_frame(
    store: ContentStore,
    key: str,
    frame_files: frozenset[str],
    checked: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    """Check a column object that a step stored beside its frame.

    ``check_metadata`` reads its ``meta.json`` and checks its payload files'
    sizes; ``checked`` is that result when the caller already has it. Each
    file whose SHA-256 the frame's payload table records was read and checked
    when the frame was loaded, so only an object that names a payload the
    frame lacks is hashed, with ``metadata``.
    """

    metadata = (
        checked if checked is not None else store.check_metadata(key, kind="column")
    )
    payloads = metadata["payloads"]
    if not isinstance(payloads, Mapping) or any(
        not isinstance(payload, Mapping) or payload.get("sha256") not in frame_files
        for payload in payloads.values()
    ):
        metadata = store.metadata(key, kind="column")
    return metadata


def _cached_weight_values(
    store: ContentStore,
    key: str,
    entity: str,
    frame: Frame | None,
    frame_files: frozenset[str],
) -> np.ndarray:
    """The weight values a step's cache hit returns, read once.

    A step that changes rows stores its weights twice: as a column object,
    and in its frame, into which ``patch`` puts the step's own ``Weights``.
    When the column's ``values.npy`` holds the bytes of the frame's weights
    for ``entity``, the values come from the loaded frame and the column is
    only checked. Otherwise the column is loaded, as for a kernel whose
    returned frame holds weights equal to its returned weights under
    ``np.array_equal`` but not byte for byte, such as a ``-0.0``.
    """

    if frame is not None and entity in frame.weighted_entities:
        frame_weights = frame.weights_for(entity).values
        metadata = store.check_metadata(key, kind="column")
        payloads = metadata["payloads"]
        values_record = (
            payloads.get("values.npy") if isinstance(payloads, Mapping) else None
        )
        if (
            metadata.get("declared_dtype") == "float64"
            and isinstance(values_record, Mapping)
            and values_record.get("sha256") == _array_payload_sha256(frame_weights)
        ):
            _check_beside_frame(store, key, frame_files, metadata)
            return np.array(frame_weights, dtype=np.float64, copy=True)
    return store.load_column(key).to_numpy(dtype=np.float64, copy=True)


def _load_cached_result(
    store: ContentStore,
    node: Node,
    population: Population | None,
    record: Mapping[str, object],
) -> tuple[KernelResult, dict[tuple[str, str], str]]:
    # A step that changes rows comes back whole from its frame, which is
    # loaded first: the load reads and checks each of the frame's files once.
    # Its column objects and its weights name those same files.
    loaded_frame: Frame | None = None
    frame_files: frozenset[str] = frozenset()
    frame_artifact = record["frame_key"]
    if frame_artifact is not None:
        frame_metadata = store.check_metadata(str(frame_artifact), kind="frame")
        frame_files = frozenset(
            str(payload["sha256"]) for payload in frame_metadata["payloads"].values()
        )
        loaded_frame = store.load_frame(str(frame_artifact))
    if node.structural is not StructuralDelta.NONE and loaded_frame is None:
        raise StoreMiss(f"Cached structural node {node.id!r} has no frame artifact.")

    stored_columns: dict[tuple[str, str], pd.Series] = {}
    manifest_artifacts: dict[tuple[str, str], str] = {}
    for entry in _record_entries(record, "columns"):
        try:
            entity = str(entry["entity"])
            column = str(entry["column"])
            output_key = str(entry["key"])
        except KeyError as error:
            raise StoreCorrupt("Cached node column entry is malformed.") from error
        coordinate = (entity, column)
        if coordinate in manifest_artifacts:
            raise StoreCorrupt(f"Cached node repeats column {entity}.{column}.")
        if node.structural is StructuralDelta.NONE:
            stored_columns[coordinate] = store.load_column(output_key)
        else:
            # A structural version came back whole from its frame above, so
            # each of its column objects is only checked here, and nothing
            # is decoded or kept.
            _check_beside_frame(store, output_key, frame_files)
        manifest_artifacts[coordinate] = output_key

    result_columns: dict[tuple[str, str], pd.Series] = {}
    if node.structural is StructuralDelta.NONE:
        for owned in node.outputs:
            coordinate = (owned.entity, owned.column)
            try:
                result_columns[coordinate] = stored_columns[coordinate]
            except KeyError as error:
                raise StoreMiss(
                    f"Cached node {node.id!r} is missing {owned.entity}.{owned.column}."
                ) from error

    loaded_weights: Weights | None = None
    weight = record["weight"]
    if weight is not None:
        if not isinstance(weight, dict):
            raise StoreCorrupt(f"Cached node {node.id!r} weight entry is malformed.")
        try:
            entity = str(weight["entity"])
            kind = WeightKind(str(weight["kind"]))
            stored_weights_key = _require_key(weight["key"])
        except (KeyError, ValueError) as error:
            raise StoreCorrupt(
                f"Cached node {node.id!r} weight entry is malformed."
            ) from error
        expected_weight_entity = (
            node.weights.entity
            if node.weights is not None
            else node.params.get("expand_weight_entity")
            if node.structural is StructuralDelta.EXPAND
            else None
        )
        if entity != expected_weight_entity:
            raise StoreCorrupt(
                f"Cached node {node.id!r} carries undeclared weights for {entity!r}."
            )
        loaded_weights = Weights(
            values=_cached_weight_values(
                store, stored_weights_key, entity, loaded_frame, frame_files
            ),
            kind=kind,
        )
    elif node.weights is not None or node.structural is StructuralDelta.EXPAND:
        raise StoreMiss(f"Cached node {node.id!r} is missing its weights artifact.")

    opaque: dict[str, bytes] = {}
    for entry in _record_entries(record, "opaque"):
        try:
            name = str(entry["name"])
            output_key = str(entry["key"])
        except KeyError as error:
            raise StoreCorrupt("Cached opaque artifact entry is malformed.") from error
        opaque[name] = store.load_bytes(output_key)

    raw_receipt = record["receipt"]
    if not isinstance(raw_receipt, dict):
        raise StoreCorrupt(f"Cached node {node.id!r} receipt is malformed.")

    # Reapply FILTER/REWEIGHT to the current base so graph mass checks and
    # ledgers are reconstructed on a hit.  Their stored final frame was loaded
    # above solely for content validation.
    result_frame = loaded_frame
    loaded_keep: pd.Series | None = None
    if (
        node.structural is StructuralDelta.FILTER
        and loaded_frame is not None
        and population is not None
    ):
        person_entity = population.frame.schema.person_entity
        id_column = population.frame.schema.entity_id_column(person_entity)
        base_ids = population.frame.table(person_entity)[id_column]
        kept_ids = set(loaded_frame.table(person_entity)[id_column].tolist())
        loaded_keep = pd.Series(
            base_ids.isin(kept_ids).to_numpy(dtype=np.bool_),
            index=pd.Index(base_ids.to_numpy(copy=True), name=id_column),
            dtype="bool",
        )
        result_frame = None
    if (
        node.structural is StructuralDelta.REWEIGHT
        and loaded_weights is not None
        and population is not None
    ):
        result_frame = None
    return (
        KernelResult(
            columns=MappingProxyType(result_columns),
            frame=result_frame,
            keep=loaded_keep,
            weights=loaded_weights,
            artifacts=MappingProxyType(opaque),
            receipt=MappingProxyType(raw_receipt),
        ),
        manifest_artifacts,
    )


def _source_paths_and_keys(
    compiled: CompiledGraph,
    sources: Mapping[str, Path],
    store: ContentStore,
    *,
    identities: _SourceIdentities | None = None,
) -> tuple[dict[str, Path], dict[str, str]]:
    declared = {source.name: source for source in compiled.graph.sources}
    used = {name for node in compiled.graph.nodes for name in node.sources}
    missing = sorted(used - sources.keys())
    if missing:
        raise FileNotFoundError(f"No source path supplied for {missing!r}.")
    unknown = sorted(sources.keys() - declared.keys())
    if unknown:
        raise ValueError(f"Source paths supplied for undeclared names {unknown!r}.")
    resolved: dict[str, Path] = {}
    derived: dict[str, str] = {}
    for name in sorted(used):
        path = Path(sources[name]).resolve(strict=True)
        # Codec availability is verified before any kernel can execute.  The
        # CREATE kernel remains the declared computation that invokes it.
        codec = declared[name].codec
        configured = store.codecs
        if configured is None:
            SOURCE_CODECS.get(codec)
        elif isinstance(configured, SourceCodecRegistry):
            configured.get(codec)
        elif isinstance(configured, Mapping):
            loader = configured.get(codec)
            if not callable(loader):
                raise StoreUnavailable(f"Source codec {codec!r} is not installed.")
        else:  # defended by ContentStore.__init__
            raise StoreUnavailable("ContentStore has an invalid codec registry.")
        resolved[name] = path
        derived[name] = (
            source_content_key(name, path)
            if identities is None
            else identities.key(name, path)
        )
    return resolved, derived


def _stat_identity(info: object) -> tuple[int, int, int, int, int]:
    """The five fields every source owner in this repository binds a file by."""

    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _followed_identity(path: Path) -> tuple[object, ...]:
    """The identity a member link resolves to, or why it resolves to nothing."""

    try:
        info = path.stat()
    except OSError as error:
        return ("absent", error.errno)
    return (stat.S_IFMT(info.st_mode), _stat_identity(info))


def _source_stat_signature(path: Path) -> tuple[object, ...]:
    """A read-free signature of everything ``source_content_key`` would read.

    A regular file contributes its own stat identity. A directory contributes
    its own, plus the relative name, file type and stat identity of every entry
    ``_directory_identity`` would walk -- the roster as well as the members,
    because the directory identity hashes relative names and a file added or
    removed moves it with no member's stat changing. Anything else contributes
    its stat identity alone, so an unexpected node type is never cached past a
    change.

    A member that is a symlink contributes its target's identity as well.
    ``_directory_identity`` selects members with ``is_file()`` and reads them
    with ``read_bytes()``, and both follow the link, so the target's bytes are
    inside the content key while the link's own five stat fields never move
    when those bytes change. Following it here keeps the same member selection
    on both sides, so such a change is a miss at the next node that declares
    the source rather than a refusal deferred to run end. A link that resolves
    to nothing contributes that fact and raises nothing, exactly as
    ``_directory_identity`` skips it.
    """

    info = path.lstat()
    if stat.S_ISREG(info.st_mode):
        return ("file", _stat_identity(info))
    if not stat.S_ISDIR(info.st_mode):
        return ("other", stat.S_IFMT(info.st_mode), _stat_identity(info))
    entries = []
    for candidate in sorted(path.rglob("*")):
        entry = candidate.lstat()
        member = (
            candidate.relative_to(path).as_posix(),
            stat.S_IFMT(entry.st_mode),
            _stat_identity(entry),
        )
        if stat.S_ISLNK(entry.st_mode):
            member = (*member, _followed_identity(candidate))
        entries.append(member)
    return ("dir", _stat_identity(info), tuple(entries))


class _SourceIdentities:
    """One run's source content keys, re-derived only when a source may have moved.

    ``source_content_key`` itself stays pure and uncached: it is the declared
    path-independent identity of a source's *content*, and three key and codec
    tests call it twice on one path with the bytes changed in between. This
    cache is the caller's, lives in one ``run_graph`` call, and never outlives
    it.

    A cached key is reused only when the path's stat signature is identical to
    the signature taken both immediately before and immediately after the read
    that produced the key. A derivation whose two signatures disagree -- the
    source moved while it was being read -- is not cached at all, so every
    consumer re-derives it exactly as it does today.
    """

    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: dict[str, tuple[tuple[object, ...], str]] = {}

    def key(self, name: str, path: Path) -> str:
        signature = _source_stat_signature(path)
        entry = self._entries.get(name)
        if entry is not None and entry[0] == signature:
            return entry[1]
        identity = source_content_key(name, path)
        if _source_stat_signature(path) == signature:
            self._entries[name] = (signature, identity)
        else:
            self._entries.pop(name, None)
        return identity

    def derive(self, name: str, path: Path) -> str:
        """Re-derive one key with the cache bypassed, and refresh the cache."""

        self._entries.pop(name, None)
        return self.key(name, path)


def _all_node_keys(
    compiled: CompiledGraph,
    kernels: KernelRegistry,
    source_keys: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    keys: dict[str, str] = {}
    implementations: dict[str, str] = {}
    for node_id in compiled.order:
        node = compiled.graph.node(node_id)
        kernel = kernels.get(node.kernel)
        implementation = kernel.implementation_hash()
        if not isinstance(implementation, str) or not implementation:
            raise ValueError(
                f"Kernel {node.kernel!r} returned an invalid implementation hash."
            )
        implementations[node_id] = implementation
        keys[node_id] = node_key(
            compiled,
            node_id,
            keys,
            implementation,
            source_keys,
            kernel_capabilities=kernel.capabilities,
        )
    return keys, implementations


def _blocked_by(
    compiled: CompiledGraph,
    node: Node,
    keys: Mapping[str, str],
    receipts: Mapping[str, Mapping[str, object]],
) -> dict[str, str]:
    """The predecessors whose outputs this node cannot have, by node key.

    An unreached causal parent propagates (its version, base, cells or bytes
    were never produced); a typed byte input whose producer recorded it as
    unavailable blocks its consumer. Every other predecessor is available,
    including a failed gate that produced its verdict column.
    """

    blocked = {
        parent: keys[parent]
        for parent in compiled.predecessors[node.id]
        if execution_state(receipts.get(parent, {})) == "unreached"
    }
    for binding in node.artifact_inputs:
        producer = compiled.graph.node(binding.producer)
        if binding.artifact in unavailable_artifacts(
            receipts.get(binding.producer, {}),
            {output.name: output for output in producer.artifact_outputs},
        ):
            blocked[binding.producer] = keys[binding.producer]
    return dict(sorted(blocked.items()))


def _unreached_node(
    compiled: CompiledGraph,
    node: Node,
    *,
    blockers: Mapping[str, str],
    receipts: Mapping[str, NodeReceipt],
    store: ContentStore,
    key: str,
    implementation: str,
    capabilities: Capabilities,
    typed: Mapping[str, object],
    resume: ResumePolicy,
) -> NodeReceipt:
    """Record a proven lack of inputs without running or inventing products.

    The receipt names each blocker by node key, so a cached unreached record
    is a hit only while the same inputs are unavailable for the same reason;
    the record holds no columns, frame, weights or bytes. A release that is
    unreached has a failed or unreached gate in its ancestry by construction
    and stays evidence-tier.
    """

    receipt: dict[str, object] = {
        "outcome": "unreached",
        "execution": {
            "schema": EXECUTION_SCHEMA,
            "state": "unreached",
            "blocked_by": dict(blockers),
        },
        "evidence": {"reason": "Required graph inputs are unavailable."},
        "capabilities": _capabilities_projection(capabilities),
    }
    if capabilities.role is KernelRole.RELEASE:
        tier, gate_ids = _release_tier(compiled, node.id, receipts)
        if tier != "evidence":
            raise NodeRejected(
                f"Release node {node.id!r} is unreached but no ancestral gate "
                "failed or was unreached."
            )
        receipt.update(
            tier=tier,
            gate_ancestry=list(gate_ids),
            requires_decisions=list(_required_decision_names(node)),
        )
    hit = False
    replace_stale_record = False
    if resume != "forbid":
        try:
            record = _load_record(
                store,
                node,
                key=key,
                kernel_impl_hash=implementation,
                capabilities=capabilities,
                typed_artifacts=typed,
            )
            if record["receipt"] != receipt:
                raise StoreCorrupt(
                    f"Cached node {node.id!r} blocked provenance disagrees with "
                    "its inputs."
                )
            hit = True
        except StoreMiss:
            replace_stale_record = store.has(_cache_record_key(key))
            if resume == "require":  # defended by preflight; handles races
                raise
    if not hit:
        record = {
            "schema_version": 3,
            **({"typed_artifacts": dict(typed)} if typed else {}),
            "node_id": node.id,
            "node_key": key,
            "kernel_ref": node.kernel,
            "kernel_impl_hash": implementation,
            "capabilities": _capabilities_projection(capabilities),
            "receipt": receipt,
            "columns": [],
            "frame_key": None,
            "weight": None,
            "opaque": [],
        }
        store.put_json(
            _cache_record_key(key),
            record,
            node_key=key,
            verify_existing=resume != "forbid" and not replace_stale_record,
        )
    return NodeReceipt(
        key=key,
        hit=hit,
        seed=seed(key),
        kernel_ref=node.kernel,
        kernel_impl_hash=implementation,
        capabilities=capabilities,
        receipt=receipt,
        typed_artifacts=typed,
    )


def _preflight_require(
    compiled: CompiledGraph,
    store: ContentStore,
    keys: Mapping[str, str],
    implementations: Mapping[str, str],
    kernels: KernelRegistry,
) -> None:
    missing: list[str] = []
    receipts: dict[str, Mapping[str, object]] = {}
    for node_id in compiled.order:
        node = compiled.graph.node(node_id)
        try:
            record = _load_record(
                store,
                node,
                key=keys[node_id],
                kernel_impl_hash=implementations[node_id],
                capabilities=kernels.get(node.kernel).capabilities,
                typed_artifacts=typed_contracts(compiled, node, keys, kernels),
            )
            if any(parent not in receipts for parent in compiled.predecessors[node_id]):
                # A missing parent already made this run a miss; without its
                # receipt the blockers below could not be derived honestly.
                missing.append(node_id)
                continue
            blockers = _blocked_by(compiled, node, keys, receipts)
            if blockers:
                if record["receipt"].get("execution") != {
                    "schema": EXECUTION_SCHEMA,
                    "state": "unreached",
                    "blocked_by": blockers,
                }:
                    raise StoreCorrupt(
                        f"Cached node {node_id!r} blocked provenance disagrees "
                        "with its inputs."
                    )
            elif execution_state(record["receipt"]) == "unreached":
                raise StoreCorrupt(
                    f"Cached node {node_id!r} has no unavailable input blocker."
                )
            else:
                _require_tolerance_writer_receipt(
                    node,
                    record,
                    _input_writers(compiled, node_id),
                    exact=False,
                )
            _preflight_record(store, record)
            receipts[node_id] = record["receipt"]
        except StoreMiss:
            missing.append(node_id)
    if missing:
        raise StoreMiss(
            "resume='require' found cache misses before execution: "
            + ", ".join(repr(node_id) for node_id in missing)
        )


def _preflight_expand_declarations(compiled: CompiledGraph) -> None:
    """Reject malformed runtime EXPAND conventions before keys or cache I/O."""

    for node_id in compiled.order:
        node = compiled.graph.node(node_id)
        if node.structural is not StructuralDelta.EXPAND:
            continue
        try:
            _expand_writer_coordinates(node)
        except (TypeError, ValueError) as error:
            raise NodeRejected(
                f"Node {node.id!r} expand_cells declaration rejected: {error}"
            ) from error


def _retained_versions(
    compiled: CompiledGraph, retain_populations: Collection[str] | None
) -> frozenset[str] | None:
    """Check ``run_graph``'s ``retain_populations`` before the run does any work.

    ``None`` keeps every version, as before. A bare string is refused rather
    than read as a collection of one-letter names, and so is a name that is
    not a population version of this graph.
    """

    if retain_populations is None:
        return None
    if isinstance(retain_populations, str | bytes) or not isinstance(
        retain_populations, Collection
    ):
        raise TypeError("retain_populations must be a collection of version names.")
    names = tuple(retain_populations)
    if not all(isinstance(name, str) for name in names):
        raise TypeError("retain_populations must name each version as a string.")
    unknown = sorted(set(names) - set(compiled.versions.values()))
    if unknown:
        raise ValueError(
            f"retain_populations names {unknown!r}, which are not population "
            "versions of this graph."
        )
    return frozenset(names)


def _population_releases(
    compiled: CompiledGraph, retained: frozenset[str]
) -> dict[str, tuple[str, ...]]:
    """Map each node to the versions it is the last to use.

    The node that creates a version writes it. Each ordinary member reads the
    version as its incumbent and writes its successor, and each structural
    node built on it reads it as its base. Nothing else in a run reads a
    version, so once the last of these nodes has applied its result the
    executor holds the version only for the manifest. A version that is not
    retained can go then.
    """

    last: dict[str, str] = {}
    for node_id in compiled.order:
        node = compiled.graph.node(node_id)
        last[compiled.versions[node_id]] = node_id
        if node.structural not in (StructuralDelta.NONE, StructuralDelta.CREATE):
            assert node.base is not None
            last[node.base] = node_id
    releases: dict[str, list[str]] = {}
    for version, node_id in last.items():
        if version not in retained:
            releases.setdefault(node_id, []).append(version)
    return {node_id: tuple(versions) for node_id, versions in releases.items()}


def _evict_run_writes(store: ContentStore, written: Iterable[str]) -> list[str]:
    """Take back every object a refusing run published, and report what stayed.

    Idempotent, because :meth:`ContentStore.evict` is: a key already gone is
    not an error and a second pass removes nothing. It never raises. The
    refusal it runs under is the outcome of the run, so an object that will
    not go is named in that refusal rather than replacing it with a second
    failure, and the caller says so in the message it raises.
    """

    stranded: list[str] = []
    for key in sorted(written):
        try:
            store.evict(key)
        except Exception as error:  # every failure is reported, none replaces
            stranded.append(f"{key} ({type(error).__name__}: {error})")
    return stranded


@dataclass
class _RunSources:
    """What a failing run needs in order to decide whether its writes stand.

    ``_execute_graph`` binds the run-start paths, keys and identity cache here
    as soon as they exist, binds the populations it holds as soon as it starts
    holding them, and marks the record ``settled`` once its own run-end pass
    has decided -- either way. ``run_graph`` reads it only when the run is
    leaving by exception.
    """

    paths: Mapping[str, Path] | None = None
    keys: Mapping[str, str] | None = None
    identities: _SourceIdentities | None = None
    populations: Mapping[str, Population] | None = None
    settled: bool = False


def _settle_failed_run(
    store: ContentStore,
    written: Iterable[str],
    run_sources: _RunSources,
    error: BaseException,
) -> None:
    """Decide, for a run leaving by exception, whether what it wrote may stay.

    The run-end pass is the only check that sees a rewrite leaving every stat
    field identical, and a run that raises never reaches it. Without this, a
    node that persisted under the pre-rewrite identity would survive a later
    node's failure, a store error or an interrupt, and the next
    ``resume="auto"`` run would hit its record.

    So the same cache-bypassing re-derivation runs here. Sources that still
    match leave the store alone, which is what keeps an interrupted or failed
    run resumable. A source that moved, a re-derivation that cannot finish --
    a member removed mid-walk, a second interrupt -- or a failure before the
    run had any source key to compare against evicts everything the run
    wrote. The original error is never replaced: what happened here is added
    to it as a note.

    A :class:`~microcosm.frame.SharedColumnChangedError` evicts everything the
    run wrote too, whether ``Frame.replace_tables`` raised it while a step's
    result was stored, a kernel's ``Frame`` raised it, or the end-of-run
    comparison raised it: nodes that ran after the raw write computed from the
    changed memory and stored their results under the keys a clean run
    computes. A run that leaves by any other error before its sources are
    settled, including one stopped during the end-of-run comparison, is
    compared here first, on the populations it still holds, before the
    sources are re-derived: a raw write found there, or a comparison that
    cannot finish, evicts everything the run wrote.
    """

    written = set(written)
    if not written:
        return
    if isinstance(error, SharedColumnChangedError):
        _evict_and_note(
            store,
            written,
            error,
            reason="a raw write changed memory its populations share",
            derived_from="the changed memory",
        )
        return
    if run_sources.settled:
        return
    change = _shared_memory_change(run_sources)
    if change is not None:
        reason, derived_from = change
        _evict_and_note(store, written, error, reason=reason, derived_from=derived_from)
        return
    moved: list[str] = []
    unverified = ""
    if (
        run_sources.paths is None
        or run_sources.keys is None
        or run_sources.identities is None
    ):
        unverified = "the run failed before its source identities were derived"
    else:
        try:
            for name in sorted(run_sources.paths):
                identity = run_sources.identities.derive(name, run_sources.paths[name])
                if identity != run_sources.keys[name]:
                    moved.append(name)
        except BaseException as derivation_error:
            unverified = (
                "its sources could not be re-derived "
                f"({type(derivation_error).__name__}: {derivation_error})"
            )
    if not moved and not unverified:
        return
    reason = (
        "source " + ", ".join(repr(name) for name in moved) + " changed while it ran"
        if moved
        else unverified
    )
    _evict_and_note(
        store, written, error, reason=reason, derived_from="a changed source"
    )


def _shared_memory_change(run_sources: _RunSources) -> tuple[str, str] | None:
    """Compare the populations a failing run holds with their shared digests.

    Returns why the run's writes cannot stay -- a raw write into memory the
    populations share, or a comparison that could not finish -- and what work
    that could not be evicted may be derived from, or ``None`` when every
    population still matches.
    """

    if run_sources.populations is None:
        return None
    try:
        for population in tuple(run_sources.populations.values()):
            population.frame.check_shared_columns()
    except SharedColumnChangedError as changed:
        columns = ", ".join(
            f"column {column!r} of table {table!r}"
            for table, column in changed.changed_columns
        )
        return (
            f"a raw write changed memory its populations share, in {columns}",
            "the changed memory",
        )
    except BaseException as comparison_error:
        return (
            "its populations' shared memory could not be compared "
            f"({type(comparison_error).__name__}: {comparison_error})",
            "memory a raw write may have changed",
        )
    return None


def _evict_and_note(
    store: ContentStore,
    written: Iterable[str],
    error: BaseException,
    *,
    reason: str,
    derived_from: str,
) -> None:
    """Evict everything a refused run wrote, and say so in a note on ``error``."""

    stranded = _evict_run_writes(store, written)
    note = f"Everything this run wrote was evicted, because {reason}."
    if stranded:
        note = (
            f"Everything this run wrote was evicted, because {reason}, except "
            + ", ".join(stranded)
            + f", which could not be evicted and may hold work derived from"
            f" {derived_from}."
        )
    error.add_note(note)


def run_graph(
    compiled: CompiledGraph,
    *,
    sources: Mapping[str, Path],
    store: ContentStore,
    kernels: KernelRegistry,
    resume: ResumePolicy = "auto",
    decisions: tuple[Decision, ...] = (),
    retain_populations: Collection[str] | None = None,
    _population_observer: Callable[[str, Population], None] | None = None,
    _population_observer_detach: bool = True,
    _verification_epoch: Mapping[str, object] | None = None,
) -> RunManifest:
    """Execute a compiled graph with content-addressed reuse and receipts.

    ``retain_populations`` names the population versions the caller will read
    from the manifest. The default, ``None``, keeps every version until the
    run ends and attaches all of them. Given a collection, the run drops each
    version it does not name once the last node that reads that version has
    applied its result, before that node is observed or written, so its frame
    can be freed. It attaches only the named versions and their mass ledgers.
    A version is read by its ordinary members and by every structural node
    built on it, and its last reader frees it even when that reader is not
    reached. A name that is not a version of the graph is refused before any
    work. Each node reads the same population with or without the keyword,
    and it enters no key, no receipt and no cache record.

    A step's population shares the memory of every column and weight vector
    the step leaves alone with the population it was built from. Once every
    node has run, and before any population leaves the run, each kept
    population's frame is compared with the digests recorded when frames
    began sharing that memory (``Frame.check_shared_columns``). A raw write
    into it, such as ``np.<ufunc>.at``, which a read-only table does not stop,
    raises :class:`~microcosm.frame.SharedColumnChangedError` and fails the
    run, and everything the run wrote is evicted from the store, so a resumed
    run computes again what was derived from the changed memory. The same
    refusal, and the same eviction, comes earlier when a step replaces a
    shared column or weight vector that a raw write changed, or when a kernel
    builds a ``Frame`` over memory that a raw write changed, whatever the
    kernel's role. A run that fails for any other reason first compares the
    populations it still holds the same way, and a raw write found there
    evicts everything the run wrote too, while the run's own error is raised. A
    write made before a column was first shared, such as one into the column
    a node just wrote, becomes its recorded value and is not found. The
    comparison costs about a second per GiB of the kept populations' shared
    columns; a run that succeeds and keeps no population compares nothing,
    while a failing run compares every population it still holds.

    The private population observer exposes a detached snapshot of each node's
    admitted population, design anchors included, to an integrating verifier.
    It runs for cold execution and for restored cache hits alike, before the
    node is persisted; changes to the snapshot cannot alter execution or
    persistence, and an exception it raises refuses the run. It is never a
    kernel capability, enters no key or receipt, and an unreached node has no
    population to observe.

    The detachment costs one full independent population and a temporary
    serialized table buffer per reached node, which is the whole cost for an
    observer that only reads. ``_population_observer_detach=False`` is that
    observer's declaration that it will neither retain nor mutate what it is
    given: no snapshot is allocated and the live admitted population is passed
    instead. The declaration is the caller's, not the executor's.

    The execution and persistence guarantees stated above are withdrawn in
    this mode, and the second matters more than the first. The executor no longer enforces
    that an observer cannot alter **execution**: a mutating observer corrupts
    the run it is in. It no longer enforces that an observer cannot alter
    **persistence** either, and that damage outlives the run -- a mutation
    before the node is persisted can leave the store holding bytes that are
    not the content the node key names, with the payload digest rewritten to
    match, so every later run sharing that store serves them as a cache hit
    under an unchanged node key and nothing afterwards can detect it. Pass
    this keyword only for an observer whose whole body is a read.

    The default is unchanged and still enforces both. The keyword enters no
    key, no receipt and no cache record, and is meaningless without an
    observer.

    The private verification-epoch record is a caller's own counts mapping --
    a country runtime that scopes source verification around the whole run
    hands in the record that scope yields. It is attached to the manifest
    unchanged, as a live view rather than a copy, so counts the caller
    finalises when its scope closes are present by the time the caller holds
    the manifest. It enters no key, no receipt and no cache record.

    The run executes inside a store write ledger. A run that refuses at the
    run-end source re-derivation has already persisted whatever the per-node
    check could not discriminate, and the ledger is what lets it take those
    objects back out before the refusal reaches this caller. A run that leaves
    by any other exception never reaches that pass, so the same re-derivation
    runs on its way out (:func:`_settle_failed_run`): unchanged sources keep
    the run's work for a later resume, anything else evicts it. A
    :class:`~microcosm.frame.SharedColumnChangedError` evicts it whatever the
    sources, and so does a raw write that the comparison of the run's
    populations finds on that way out.

    What no in-process check can cover is a process that stops without
    unwinding -- SIGKILL, a power loss -- after a rewrite that left every stat
    field identical and before either pass ran. The objects such a run
    persisted stay in the store under the pre-rewrite identity.
    """

    run_sources = _RunSources()
    with store.recording_writes() as written:
        try:
            return _execute_graph(
                compiled,
                sources=sources,
                store=store,
                kernels=kernels,
                resume=resume,
                decisions=decisions,
                retain_populations=retain_populations,
                written=written,
                run_sources=run_sources,
                _population_observer=_population_observer,
                _population_observer_detach=_population_observer_detach,
                _verification_epoch=_verification_epoch,
            )
        except BaseException as error:
            _settle_failed_run(store, written, run_sources, error)
            raise


def _execute_graph(
    compiled: CompiledGraph,
    *,
    sources: Mapping[str, Path],
    store: ContentStore,
    kernels: KernelRegistry,
    resume: ResumePolicy,
    decisions: tuple[Decision, ...],
    retain_populations: Collection[str] | None,
    written: set[str],
    run_sources: _RunSources,
    _population_observer: Callable[[str, Population], None] | None,
    _population_observer_detach: bool,
    _verification_epoch: Mapping[str, object] | None,
) -> RunManifest:
    """One run, with ``written`` collecting every key it publishes.

    ``run_graph`` owns that ledger's lifetime; this is where it is spent.
    ``run_sources`` is how a run that raises tells ``run_graph`` what it
    started from, and whether its own run-end pass already decided.
    """

    if resume not in ("auto", "require", "forbid"):
        raise ValueError("resume must be 'auto', 'require', or 'forbid'.")
    if type(_population_observer_detach) is not bool:
        raise TypeError("_population_observer_detach must be a bool.")
    retained = _retained_versions(compiled, retain_populations)
    normalized_decisions: list[Decision] = []
    for decision in decisions:
        if isinstance(decision, Decision):
            normalized_decisions.append(decision)
        elif isinstance(decision, Mapping):
            normalized_decisions.append(Decision.from_mapping(decision))
        else:
            raise TypeError("decisions must contain Decision records or mappings.")
    decisions = tuple(normalized_decisions)

    _preflight_expand_declarations(compiled)
    started_at = _now()
    # One run's source identities. The run-start pass populates the cache as it
    # reads, so the per-node check below is a stat walk rather than a second
    # full read; the run-end pass bypasses the cache entirely.
    source_identities = _SourceIdentities()
    source_paths, source_keys = _source_paths_and_keys(
        compiled, sources, store, identities=source_identities
    )
    run_sources.paths = source_paths
    run_sources.keys = source_keys
    run_sources.identities = source_identities
    keys, implementations = _all_node_keys(compiled, kernels, source_keys)
    contracts = {
        node_id: typed_contracts(compiled, compiled.graph.node(node_id), keys, kernels)
        for node_id in compiled.order
    }
    if resume == "require":
        _preflight_require(compiled, store, keys, implementations, kernels)

    # Node id to the versions it is the last to use. Each leaves
    # ``populations`` once that node has applied its result, so its frame can
    # be freed. Without ``retain_populations`` none leaves, and the manifest
    # attaches all.
    releases = {} if retained is None else _population_releases(compiled, retained)
    populations: dict[str, Population] = {}
    run_sources.populations = populations
    # Each structural version's ``Frame`` mass log as that version was
    # admitted.  ``populations`` cannot answer this: an ordinary member
    # replaces its version's entry there, so by the time a later member runs
    # the boundary state is gone.
    boundary_mass_logs: dict[str, tuple[MassChangeRecord, ...]] = {}
    receipts: dict[str, NodeReceipt] = {}
    receipt_payloads: dict[str, Mapping[str, object]] = {}
    for node_id in compiled.order:
        node_started = time.perf_counter()
        node = compiled.graph.node(node_id)
        key = keys[node_id]
        implementation = implementations[node_id]
        kernel = kernels.get(node.kernel)
        if kernel.capabilities.structural is not node.structural:
            raise NodeRejected(
                f"Node {node.id!r} structural declaration does not match kernel "
                "capabilities."
            )

        blockers = _blocked_by(compiled, node, keys, receipt_payloads)
        if blockers:
            receipts[node_id] = _unreached_node(
                compiled,
                node,
                blockers=blockers,
                receipts=receipts,
                store=store,
                key=key,
                implementation=implementation,
                capabilities=kernel.capabilities,
                typed=contracts[node_id],
                resume=resume,
            )
            receipt_payloads[node_id] = receipts[node_id].receipt
            # An unreached node reads nothing, but it can still be a version's
            # last reader. That version may never have been admitted, so its
            # absence is not an error here.
            for version in releases.get(node_id, ()):
                populations.pop(version, None)
            continue

        if node.structural is StructuralDelta.CREATE:
            incumbent: Population | None = None
        elif node.structural is StructuralDelta.NONE:
            incumbent = populations[compiled.versions[node_id]]
        else:
            assert node.base is not None
            incumbent = populations[node.base]
        _validate_population_declaration(node, incumbent)
        _validate_materialized_expand_outputs(compiled, node, incumbent, receipts)
        input_writers = _input_writers(compiled, node_id, receipts=receipts)
        input_numerics = _input_numerics(
            compiled, node_id, kernels, writers=input_writers
        )
        input_tolerances = _input_tolerances(
            compiled,
            node_id,
            kernels,
            writers=input_writers,
            numerics=input_numerics,
        )
        tolerance_writers = _tolerance_writer_payload(input_writers)

        typed = contracts[node_id]
        # Authenticate every declared byte edge against the producer's receipt
        # and its descriptor now, without reading a payload: identity is all
        # this check needs, and a node that hits its cached record never runs a
        # kernel, so its inputs' bytes would be read for nothing (a fitted
        # model is not small).
        for binding in node.artifact_inputs:
            entry = typed["inputs"][binding.name]
            producer_receipt = receipts[binding.producer]
            if producer_receipt.opaque_artifacts.get(binding.artifact) != entry["key"]:
                # Generated receipts cannot reach this branch: a producer that
                # hit its record had this identity checked by
                # `_require_record_shape`, and one that ran got it from
                # `_write_node` under the same derivation. It stands so the
                # consumer's read is guarded by its own check rather than by
                # the producer's, should those two paths ever diverge.
                raise StoreCorrupt(
                    f"Node {node.id!r} artifact producer receipt disagrees with its "
                    "declaration."
                )
            value_from_descriptor(b"", entry)

        hit = False
        replace_stale_record = False
        result: KernelResult | None = None
        record: dict[str, object] | None = None
        manifest_artifacts: dict[tuple[str, str], str] = {}
        if resume != "forbid":
            try:
                record = _load_record(
                    store,
                    node,
                    key=key,
                    kernel_impl_hash=implementation,
                    capabilities=kernel.capabilities,
                    typed_artifacts=typed,
                )
                if execution_state(record["receipt"]) == "unreached":
                    raise StoreCorrupt(
                        f"Cached node {node_id!r} has no unavailable input blocker."
                    )
                try:
                    _require_tolerance_writer_receipt(
                        node, record, input_writers, exact=True
                    )
                except StoreMiss:
                    # This key predates the writer-provenance contract or was
                    # produced for different runtime entrant lineage.
                    replace_stale_record = True
                    raise
                result, manifest_artifacts = _load_cached_result(
                    store, node, incumbent, record
                )
                hit = True
            except StoreMiss:
                replace_stale_record = store.has(_cache_record_key(key))
                if resume == "require":  # defended by preflight; handles races
                    raise

        if result is None:
            artifact_values: dict[str, ArtifactValue] = {
                binding.name: value_from_descriptor(
                    store.load_bytes(typed["inputs"][binding.name]["key"]),
                    typed["inputs"][binding.name],
                )
                for binding in node.artifact_inputs
            }
            if incumbent is None:
                incoming_mass_log: tuple[MassChangeRecord, ...] = ()
            elif node.structural is StructuralDelta.NONE:
                # An ordinary node's key binds its version's structural
                # boundary and the owners of the columns it declared
                # (``population_input`` and ``input_artifacts`` in keys.py) --
                # never a sibling that merely ran earlier in the same version
                # and appended a mass record.  Projecting the cumulative log
                # would hand the kernel an input its own key does not bind, so
                # adding or re-parameterising that sibling would change what a
                # node sees while its key, and therefore its cache entry,
                # stayed put.  It is projected from the boundary instead.
                incoming_mass_log = boundary_mass_logs[compiled.versions[node_id]]
            else:
                # A structural node's key binds its base *and* every ordinary
                # member of that version (``members`` in keys.py, built from
                # ``compiled.predecessors``), so the base version's cumulative
                # log is bound by the key that will name its cache entry.
                incoming_mass_log = incumbent.frame.mass_log
            context = _project_context(
                node,
                incumbent,
                key=key,
                sources=source_paths,
                tolerances=input_tolerances,
                numerics=input_numerics,
                artifacts=artifact_values,
                mass_log=incoming_mass_log,
            )
            before = _context_digest(context)
            try:
                result = kernel.run(context)
            except KernelIdentityChangedError as error:
                # The kernel reports that it is no longer the computation its
                # key names. A verdict filed under that key would be served to
                # every later run of the unchanged kernel, so it is never one:
                # the run refuses and nothing for this node is stored
                # (amendment 29), whatever the kernel's role.
                error.add_note(
                    f"Raised by node {node.id!r} (kernel {node.kernel!r}); the "
                    "run refuses and stores nothing for that node (graph "
                    "amendment 29)."
                )
                raise
            except SharedColumnChangedError as error:
                # A Frame the kernel built found a raw write into memory the
                # populations share. Nodes after that write computed from the
                # changed memory, so this is neither the node's failure nor a
                # verdict: it leaves the run unchanged, whatever the kernel's
                # role, and run_graph evicts everything the run wrote.
                error.add_note(f"Raised by node {node.id!r} (kernel {node.kernel!r}).")
                raise
            except Exception as error:
                if kernel.capabilities.role is KernelRole.GATE:
                    result = _failed_gate_result(node, incumbent, error)
                elif isinstance(error, StoreUnavailable):
                    raise
                else:
                    raise NodeRejected(
                        f"Node {node.id!r} kernel {node.kernel!r} failed: {error}"
                    ) from error
            else:
                # The execution state is executor evidence about what a
                # kernel could not produce; a kernel that returns one is a
                # contract rejection, not an exception raised while a gate
                # computed its verdict.
                if (
                    isinstance(result, KernelResult)
                    and isinstance(result.receipt, Mapping)
                    and has_execution(result.receipt)
                ):
                    raise NodeRejected(
                        f"Node {node.id!r} kernel receipt may not author executor "
                        "execution metadata."
                    )
            after = _context_digest(context)
            if before != after:
                raise NodeRejected(f"Node {node.id!r} mutated its input context.")
            # The context holds the selected rows a row mask copied, keeps the
            # population's memory alive through its views, and its artifacts
            # are decoded payloads. Nothing below reads either, so they go
            # now, not when the next cold node replaces them.
            del context, artifact_values
            for name in node.sources:
                # A stat signature that still matches the one taken across this
                # source's own read reuses that read's key; a rewrite that moves
                # any field of that signature is re-derived in full here and
                # refused before this node's _write_node, so nothing derived
                # from it reaches the store. What this check cannot see is a
                # rewrite that leaves every field identical: that is a cache
                # hit, this node persists under the pre-rewrite identity, and
                # the run-end re-derivation below is what catches it -- and
                # evicts everything the run persisted. A run that raises
                # before reaching that pass gets the same re-derivation from
                # run_graph on its way out. Only a process that stops without
                # unwinding leaves such a node's objects behind.
                current = source_identities.key(name, source_paths[name])
                if current != source_keys[name]:
                    raise NodeRejected(
                        f"Node {node.id!r} changed source {name!r} while running."
                    )

        normalized_receipt, opaque = _validate_result(
            node,
            kernel.capabilities,
            result,
            incumbent,
            cache_hit=hit,
        )
        _validate_entrant_materialization_contract(
            compiled, node, incumbent, normalized_receipt
        )
        if kernel.capabilities.role is KernelRole.RELEASE:
            derived_tier, gate_ids = _release_tier(compiled, node_id, receipts)
            _validate_release_tier(node, result, derived_tier)
            required_decisions = _required_decision_names(node)
            normalized_receipt["tier"] = derived_tier
            normalized_receipt["outcome"] = (
                "pass" if derived_tier == "certified" else "fail"
            )
            normalized_receipt["gate_ancestry"] = list(gate_ids)
            # Required names are derived from normative node params and live in
            # authenticated release provenance. The signed records themselves
            # remain top-level run provenance and never enter a node key.
            normalized_receipt["requires_decisions"] = list(required_decisions)
        receipt_capabilities = _capabilities_projection(kernel.capabilities)
        if tolerance_writers:
            receipt_capabilities["tolerance_writers"] = tolerance_writers
        normalized_receipt["capabilities"] = receipt_capabilities
        evidence = normalized_receipt.get("evidence")
        if (
            tolerance_writers
            and isinstance(evidence, Mapping)
            and "tolerance" in evidence
        ):
            normalized_receipt["evidence"] = {
                **evidence,
                "tolerance_writers": tolerance_writers,
            }
        expand_rewrites = _expand_rewrite_coordinates(compiled, node)
        updated = _apply_result(
            node,
            result,
            incumbent,
            cache_hit=hit,
            mass_partition=compiled.graph.mass_partition,
            rewrite_coordinates=expand_rewrites,
        )
        if node.structural is StructuralDelta.EXPAND:
            assert incumbent is not None
            normalized_receipt["expand_declared"] = _expand_declared_payload(node)
            try:
                authored_expand_writes = expand_writes_receipt(
                    incumbent.frame,
                    updated.frame,
                    node,
                    normalized_receipt,
                    rewrite_coordinates=expand_rewrites,
                )
            except (TypeError, ValueError) as error:
                raise NodeRejected(
                    f"Node {node.id!r} expand_writes receipt rejected: {error}"
                ) from error
            if hit:
                try:
                    stored_expand_writes = _parse_expand_writes(
                        node, normalized_receipt.get("expand_writes")
                    )
                except ValueError as error:  # defended by cached-record validation
                    raise StoreCorrupt(
                        f"Cached EXPAND node {node.id!r} has malformed "
                        "expand_writes provenance."
                    ) from error
                stored_payload = {
                    f"{entity}.{column}": list(classes)
                    for (entity, column), classes in stored_expand_writes.items()
                }
                if stored_payload != authored_expand_writes:
                    raise StoreCorrupt(
                        f"Cached EXPAND node {node.id!r} expand_writes provenance "
                        "disagrees with its materialized frame."
                    )
            normalized_receipt["expand_writes"] = authored_expand_writes
        if node.structural not in {
            StructuralDelta.NONE,
            StructuralDelta.CREATE,
        }:
            existing_mass = normalized_receipt.get("mass", {})
            if not isinstance(existing_mass, Mapping):  # defended by mass validation
                raise NodeRejected(
                    f"Node {node.id!r} receipt['mass'] is not a mapping."
                )
            try:
                authored_mass = mass_record_receipt(updated.mass_ledger[-1])
            except (TypeError, ValueError) as error:
                raise NodeRejected(
                    f"Node {node.id!r} mass receipt rejected: {error}"
                ) from error
            normalized_receipt["mass"] = {**existing_mass, **authored_mass}
        normalized_receipt.update(weight_cap_receipt(updated, node))
        cache_receipt = normalized_receipt
        run_receipt = dict(cache_receipt)
        if kernel.capabilities.role is KernelRole.RELEASE:
            run_receipt["outcome"] = _release_outcome(
                node, str(cache_receipt["tier"]), decisions
            )
        if node.structural is StructuralDelta.NONE:
            populations[compiled.versions[node_id]] = updated
        else:
            populations[node.id] = updated
            # Captured at admission, so cold execution and a restored cache
            # hit record the same boundary: both reach this line.
            boundary_mass_logs[node.id] = updated.frame.mass_log
        # Nothing else in this iteration reads the incumbent or
        # ``populations``: the observer and the write take ``updated``. So the
        # incumbent, and each version this node is the last to use, go before
        # them. A structural node's base is then freed before its own frame
        # is written.
        incumbent = None
        for version in releases.get(node_id, ()):
            del populations[version]

        if _population_observer is not None:
            _population_observer(
                node_id,
                _observer_snapshot(updated) if _population_observer_detach else updated,
            )

        if not hit:
            manifest_artifacts, record = _write_node(
                store,
                node,
                key=key,
                kernel_impl_hash=implementation,
                capabilities=kernel.capabilities,
                result=result,
                population=updated,
                receipt=cache_receipt,
                opaque_artifacts=opaque,
                verify_existing=(resume != "forbid" and not replace_stale_record),
                typed_artifacts=typed,
            )

        assert record is not None
        raw_frame_key = record["frame_key"]
        receipt_frame_key = None if raw_frame_key is None else str(raw_frame_key)
        raw_weight = record["weight"]
        if raw_weight is None:
            receipt_weight_key = None
        elif isinstance(raw_weight, dict) and isinstance(raw_weight.get("key"), str):
            receipt_weight_key = raw_weight["key"]
        else:  # generated records cannot reach this branch
            raise StoreCorrupt(f"Node {node.id!r} weight identity is malformed.")
        receipt_opaque: dict[str, str] = {}
        for entry in _record_entries(record, "opaque"):
            name = entry.get("name")
            artifact_identity = entry.get("key")
            if not isinstance(name, str) or not isinstance(artifact_identity, str):
                raise StoreCorrupt(
                    f"Node {node.id!r} opaque artifact identity is malformed."
                )
            receipt_opaque[name] = artifact_identity

        receipts[node_id] = NodeReceipt(
            typed_artifacts=typed,
            key=key,
            hit=hit,
            seed=seed(key),
            kernel_ref=node.kernel,
            kernel_impl_hash=implementation,
            capabilities=kernel.capabilities,
            receipt=run_receipt,
            artifacts=MappingProxyType(dict(manifest_artifacts)),
            wall_time=time.perf_counter() - node_started,
            frame_key=receipt_frame_key,
            weight_key=receipt_weight_key,
            opaque_artifacts=MappingProxyType(receipt_opaque),
        )
        receipt_payloads[node_id] = receipts[node_id].receipt
        # A version this node made and released lives on only in ``updated``,
        # and a restored frame or an opaque payload in ``result`` and
        # ``opaque``. They go here, so neither a later node nor the run-end
        # pass holds them.
        del updated, result, opaque

    # Populations share the memory of the columns and weight vectors a step
    # leaves alone. Their tables refuse item writes, but ``np.<ufunc>.at`` and
    # private attributes still reach that memory, so each kept population is
    # compared with the digests recorded when frames began sharing it, once,
    # before any leaves the run. A write into a population the run did not
    # keep is found too where a kept one shares the memory. A digest is
    # recorded when a column is first shared, so a write made before that,
    # such as one into the column the observed node just wrote, is not found.
    # With no population kept, nothing is compared here.
    #
    # A refusal evicts everything the run wrote, in _settle_failed_run, as one
    # raised while a step's result is stored does. This comes before the run
    # settles its sources below, so a run stopped here for another reason, an
    # interrupt or a MemoryError, is compared again in _settle_failed_run on
    # the populations it still holds, as a run that fails earlier is.
    for population in populations.values():
        population.frame.check_shared_columns()

    # Every source is re-derived in full, cache bypassed, before any caller
    # receives a manifest. This closes the two cases a stat signature cannot
    # decide -- a rewrite that leaves every field of that signature identical,
    # and a change made during a node that declares no source at all, which the
    # per-node check has never seen.
    #
    # The guarantee the two checks make together: a rewrite that moves any stat
    # field refuses before the node that would have persisted work derived from
    # it, so the store never sees that work; a rewrite that moves none of them
    # is refused only here, after nodes have persisted artifacts and cache
    # records under the pre-rewrite source identity, so everything this run
    # published is evicted before the refusal propagates and no later
    # resume="auto" run can reuse it. The eviction is idempotent and never
    # replaces the refusal: an object that will not go is named in it.
    #
    # This pass covers a run that gets this far. One that raises earlier is
    # settled by run_graph with the same re-derivation, and one whose process
    # stops without unwinding is covered by neither: that residual is stated
    # on run_graph.
    #
    # It is written inline rather than through _source_paths_and_keys because
    # that helper answers from the per-run cache, which this pass exists to
    # bypass, and re-resolves every path and re-checks codec availability,
    # which this pass has no reason to repeat.
    #
    # Keeping it out of that helper also keeps the helper's call count where
    # the US build shard on the branch stacked on this one expects it: a
    # sys.setprofile hook there tracks _source_paths_and_keys by its exact
    # code object id and times one source-key pass per call. Grep the stacked
    # branch for "source_key" in
    # packages/microcosm-build/tests/test_us_graph_survey_population.py.
    # Nothing at this head references the helper outside this module.
    final_identities = {}
    moved = []
    for name in sorted(source_paths):
        identity = source_identities.derive(name, source_paths[name])
        final_identities[name] = identity
        if identity != source_keys[name]:
            moved.append(name)
    # Decided here, either way: run_graph must not re-derive a second time for
    # the refusal below, nor for anything raised while the manifest is built.
    run_sources.settled = True
    if moved:
        stranded = _evict_run_writes(store, written)
        refusal = (
            "Run changed source "
            + ", ".join(repr(name) for name in moved)
            + " while executing."
        )
        if stranded:
            refusal += (
                " Everything this run wrote was evicted except "
                + ", ".join(stranded)
                + ", which could not be evicted and may hold work derived from"
                " the changed source."
            )
        raise NodeRejected(refusal)

    return RunManifest(
        country=compiled.graph.country,
        nodes=MappingProxyType(receipts),
        source_identities=MappingProxyType(final_identities),
        verification_epoch=({} if _verification_epoch is None else _verification_epoch),
        decisions=decisions,
        started_at=started_at,
        finished_at=_now(),
        host=socket.gethostname(),
        populations=MappingProxyType(
            {version: population.frame for version, population in populations.items()}
        ),
        mass_ledgers=MappingProxyType(
            {
                version: population.mass_ledger
                for version, population in populations.items()
            }
        ),
    )
