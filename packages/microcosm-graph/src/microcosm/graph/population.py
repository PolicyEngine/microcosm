"""Immutable population versions and storage-preserving cell patches.

The :class:`~microcosm.frame.Frame` remains the carrier and the authority for
entity linkage, weights, and strata.  This module adds graph-version lineage,
cell ownership, strict declaration dtypes, and a per-node mass ledger.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.frame import (
    Frame,
    MassChangeRecord,
    WeightKind,
    Weights,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.table_copies import copy_table

from .canonical import canonical_json
from .decl import (
    MASS_POLICIES,
    ROWS_ALL,
    GraphError,
    Node,
    Owned,
    Ownership,
    StructuralDelta,
    WeightUpdate,
)
from .expansion import declared_expand_cells
from .kernel import KernelResult
from .store import _encode_object_values
from .text_buffers import column_text_buffers
from .weight_update import weight_update_receipt

__all__ = [
    "MassRecord",
    "Population",
    "PopulationError",
    "assert_dtype",
    "dtype_for_token",
    "dtype_matches",
    "expand_lineage_receipt",
    "entrant_strata_receipt",
    "mass_record_receipt",
    "expand_writes_receipt",
    "owned_ids",
    "patch",
    "population_from_frame",
    "restore_cached_expand",
    "storage_equal",
    "token_for_dtype",
    "weight_cap_receipt",
]

_MASS_RTOL = 1e-9
#: A table a step writes is rebuilt in one copy once it holds more NumPy blocks
#: than this: the number of blocks above which pandas warns that a table is
#: fragmented.
_MOST_NUMPY_BLOCKS = 100
_WEIGHT_ORDER = (
    WeightKind.DESIGN,
    WeightKind.IMPORTANCE,
    WeightKind.CALIBRATED,
)


class PopulationError(ValueError):
    """A kernel result cannot legally become a population version."""


def dtype_for_token(token: str) -> np.dtype | pd.api.extensions.ExtensionDtype:
    """Return the one pandas dtype represented by a declaration token."""

    if token == "boolean":
        return pd.BooleanDtype()
    if token == "Int64":
        return pd.Int64Dtype()
    if token == "string":
        # Pin Python storage so an optional pyarrow installation cannot change
        # a graph artifact's physical dtype.
        return pd.StringDtype(storage="python", na_value=pd.NA)
    if token in {"bool", "int32", "int64", "float32", "float64"}:
        return np.dtype(token)
    raise PopulationError(f"Unknown graph dtype token {token!r}.")


def token_for_dtype(dtype: object) -> str:
    """Return the graph token for a supported pandas/NumPy dtype."""

    if isinstance(dtype, pd.BooleanDtype):
        return "boolean"
    if isinstance(dtype, pd.Int64Dtype):
        return "Int64"
    if isinstance(dtype, pd.StringDtype):
        return "string"
    normalized = np.dtype(dtype)
    token = normalized.name
    if token in {"bool", "int32", "int64", "float32", "float64"}:
        return token
    raise PopulationError(f"Unsupported population dtype {dtype!s}.")


def dtype_matches(value: object, token: str) -> bool:
    """Whether a Series, array, or dtype exactly matches ``token``."""

    dtype = getattr(value, "dtype", value)
    try:
        return token_for_dtype(dtype) == token
    except (PopulationError, TypeError):
        return False


def assert_dtype(value: object, token: str, *, label: str) -> None:
    """Raise :class:`PopulationError` unless ``value`` has ``token``'s dtype."""

    dtype = getattr(value, "dtype", value)
    if not dtype_matches(dtype, token):
        raise PopulationError(
            f"{label} has dtype {dtype!s}; declaration requires {token!r}."
        )


@dataclass(frozen=True)
class MassRecord:
    """Mass before and after one population-changing graph node."""

    node_id: str
    operation: str
    policy: str
    before_total: float
    after_total: float
    before_by_stratum: tuple[tuple[object, float], ...]
    after_by_stratum: tuple[tuple[object, float], ...]
    entity: str | None = None
    partition_entity: str | None = None
    partition_column: str | None = None
    before_by_partition_stratum: tuple[
        tuple[object, tuple[tuple[object, float], ...]], ...
    ] = ()
    after_by_partition_stratum: tuple[
        tuple[object, tuple[tuple[object, float], ...]], ...
    ] = ()

    @property
    def before_strata(self) -> Mapping[object, float]:
        return MappingProxyType(dict(self.before_by_stratum))

    @property
    def after_strata(self) -> Mapping[object, float]:
        return MappingProxyType(dict(self.after_by_stratum))

    @property
    def before_partitions(self) -> Mapping[object, Mapping[object, float]]:
        return MappingProxyType(
            {
                partition: MappingProxyType(dict(strata))
                for partition, strata in self.before_by_partition_stratum
            }
        )

    @property
    def after_partitions(self) -> Mapping[object, Mapping[object, float]]:
        return MappingProxyType(
            {
                partition: MappingProxyType(dict(strata))
                for partition, strata in self.after_by_partition_stratum
            }
        )

    @property
    def old_total(self) -> float:
        """Compatibility spelling used by :mod:`microcosm.frame`."""

        return self.before_total

    @property
    def new_total(self) -> float:
        """Compatibility spelling used by :mod:`microcosm.frame`."""

        return self.after_total


def _receipt_key(value: object) -> str:
    """Return the JSON-object-key spelling of a partition or stratum value."""

    if isinstance(value, np.generic):
        value = value.item()
    return str(value)


def _partition_receipt_mapping(
    values: tuple[tuple[object, tuple[tuple[object, float], ...]], ...],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for partition, strata in values:
        partition_key = _receipt_key(partition)
        if partition_key in result:
            raise PopulationError(
                f"Partition values collide as JSON key {partition_key!r}."
            )
        converted: dict[str, float] = {}
        for stratum, mass in strata:
            stratum_key = _receipt_key(stratum)
            if stratum_key in converted:
                raise PopulationError(
                    f"Strata collide as JSON key {stratum_key!r} inside partition "
                    f"{partition_key!r}."
                )
            converted[stratum_key] = float(mass)
        result[partition_key] = converted
    return result


def mass_record_receipt(record: MassRecord) -> dict[str, object]:
    """Return executor-authored public mass accounting for one ledger record."""

    payload: dict[str, object] = {
        "policy": record.policy,
        "before": record.before_total,
        "after": record.after_total,
        "stratum_before": _receipt_mass_mapping(
            dict(record.before_by_stratum), label=f"Node {record.node_id!r} mass"
        ),
        "stratum_after": _receipt_mass_mapping(
            dict(record.after_by_stratum), label=f"Node {record.node_id!r} mass"
        ),
    }
    if record.partition_entity is not None:
        assert record.partition_column is not None
        payload["partition"] = {
            "entity": record.partition_entity,
            "column": record.partition_column,
            "stratum_before": _partition_receipt_mapping(
                record.before_by_partition_stratum
            ),
            "stratum_after": _partition_receipt_mapping(
                record.after_by_partition_stratum
            ),
        }
    return payload


@dataclass(frozen=True)
class Population:
    """One immutable graph view over a validated :class:`Frame`."""

    frame: Frame
    version: str
    owners: Mapping[tuple[str, str], str]
    weight_kind: Mapping[str, WeightKind]
    mass_ledger: tuple[MassRecord, ...] = field(default_factory=tuple)
    design_weights: Mapping[str, np.ndarray] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.frame, Frame):
            raise TypeError("Population.frame must be a Frame.")
        if not isinstance(self.version, str) or not self.version:
            raise PopulationError("Population.version must be a non-empty string.")

        expected_cells = {
            (entity, str(column))
            for entity in self.frame.entities
            for column in self.frame.table(entity).columns
        }
        copied_owners = dict(self.owners)
        if set(copied_owners) != expected_cells:
            missing = sorted(expected_cells - set(copied_owners))
            extra = sorted(set(copied_owners) - expected_cells)
            raise PopulationError(
                "Population ownership must cover every frame column exactly "
                f"(missing={missing}, extra={extra})."
            )
        if any(
            not isinstance(owner, str) or not owner for owner in copied_owners.values()
        ):
            raise PopulationError("Population owner ids must be non-empty strings.")

        expected_kinds = {
            entity: self.frame.weights_for(entity).kind
            for entity in self.frame.weighted_entities
        }
        copied_kinds = dict(self.weight_kind)
        if copied_kinds != expected_kinds:
            raise PopulationError(
                "Population.weight_kind must exactly describe the Frame's explicit "
                f"weights: expected {expected_kinds}, got {copied_kinds}."
            )
        object.__setattr__(self, "owners", MappingProxyType(copied_owners))
        object.__setattr__(self, "weight_kind", MappingProxyType(copied_kinds))
        object.__setattr__(self, "mass_ledger", tuple(self.mass_ledger))
        frozen_design: dict[str, np.ndarray] = {}
        for entity, raw_values in self.design_weights.items():
            if entity not in self.frame.entities:
                raise PopulationError(
                    f"Design-weight anchor names unknown entity {entity!r}."
                )
            values = np.asarray(raw_values, dtype=np.float64)
            expected_length = self.frame.n(entity)
            if values.shape != (expected_length,):
                raise PopulationError(
                    f"Design-weight anchor for {entity!r} has shape {values.shape}; "
                    f"expected ({expected_length},)."
                )
            if not np.isfinite(values).all() or (values < 0).any():
                raise PopulationError(
                    f"Design-weight anchor for {entity!r} must be finite and "
                    "non-negative."
                )
            # A bytes-backed array cannot be made writable again by a caller.
            frozen_design[entity] = np.frombuffer(values.tobytes(), dtype=np.float64)
        object.__setattr__(self, "design_weights", MappingProxyType(frozen_design))

    @classmethod
    def from_frame(
        cls,
        frame: Frame,
        version: str,
        owners: Mapping[tuple[str, str], str] | None = None,
        *,
        mass_ledger: tuple[MassRecord, ...] = (),
        design_weights: Mapping[str, np.ndarray] | None = None,
    ) -> Population:
        """Create a version, assigning every loaded column to ``version`` by default."""

        resolved_owners = (
            {
                (entity, str(column)): version
                for entity in frame.entities
                for column in frame.table(entity).columns
            }
            if owners is None
            else dict(owners)
        )
        kinds = {
            entity: frame.weights_for(entity).kind for entity in frame.weighted_entities
        }
        if design_weights is None:
            design_weights = {
                entity: frame.weights_for(entity).values
                for entity in frame.weighted_entities
                if frame.weights_for(entity).kind is WeightKind.DESIGN
            }
        return cls(
            frame,
            version,
            resolved_owners,
            kinds,
            mass_ledger,
            design_weights,
        )


def population_from_frame(
    frame: Frame,
    version: str,
    owners: Mapping[tuple[str, str], str] | None = None,
    *,
    mass_ledger: tuple[MassRecord, ...] = (),
    design_weights: Mapping[str, np.ndarray] | None = None,
) -> Population:
    """Functional spelling of :meth:`Population.from_frame`."""

    return Population.from_frame(
        frame,
        version,
        owners,
        mass_ledger=mass_ledger,
        design_weights=design_weights,
    )


def _lineage_json_scalar(
    value: object, *, allow_null: bool = False
) -> str | int | float | bool | None:
    """Detach one entity id into the scalar vocabulary accepted by receipts."""

    if pd.isna(value):
        if allow_null:
            return None
        raise PopulationError(f"EXPAND lineage id {value!r} is not a JSON scalar.")
    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, str | int | float | bool):
        raise PopulationError(f"EXPAND lineage id {value!r} is not a JSON scalar.")
    if isinstance(value, float) and not np.isfinite(value):
        raise PopulationError(f"EXPAND lineage id {value!r} is not finite.")
    return value


def _stratum_receipt_scalar(value: object) -> object:
    """Encode one cache-safe entrant stratum label for a JSON receipt."""

    missing = pd.isna(value)
    if isinstance(missing, bool | np.bool_) and bool(missing):
        raise PopulationError("EXPAND entrant stratum labels cannot be null.")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if not isinstance(value, str | int | float | bool):
        raise PopulationError(
            f"EXPAND entrant stratum label {value!r} is not a cache-safe scalar."
        )
    if isinstance(value, float) and not np.isfinite(value):
        raise PopulationError(f"EXPAND entrant stratum label {value!r} is not finite.")
    return value


def _stratum_from_receipt_scalar(value: object) -> object:
    """Decode one executor-authored entrant stratum label from a receipt."""

    if isinstance(value, Mapping):
        if set(value) != {"bytes_hex"} or not isinstance(value["bytes_hex"], str):
            raise PopulationError("EXPAND entrant stratum receipt label is malformed.")
        encoded = value["bytes_hex"]
        try:
            decoded = bytes.fromhex(encoded)
        except ValueError as error:
            raise PopulationError(
                "EXPAND entrant stratum receipt bytes are malformed."
            ) from error
        if encoded != decoded.hex():
            raise PopulationError(
                "EXPAND entrant stratum receipt bytes are not canonical."
            )
        return decoded
    return _stratum_receipt_scalar(value)


def expand_lineage_receipt(
    expand: Mapping[str, pd.Series],
) -> dict[str, list[list[object]]]:
    """Return the deterministic receipt payload for new-id clone lineage."""

    payload: dict[str, list[list[object]]] = {}
    for entity in sorted(expand):
        lineage = expand[entity]
        if not isinstance(entity, str) or not entity:
            raise PopulationError(
                "EXPAND lineage entity names must be non-empty strings."
            )
        if not isinstance(lineage, pd.Series):
            raise PopulationError(
                f"EXPAND lineage for {entity!r} is not a pandas Series."
            )
        payload[entity] = [
            [
                _lineage_json_scalar(target),
                _lineage_json_scalar(source, allow_null=True),
            ]
            for target, source in zip(
                lineage.index.tolist(), lineage.tolist(), strict=True
            )
        ]
    return payload


def _entrant_person_ids(frame: Frame, lineage: Mapping[str, pd.Series]) -> pd.Index:
    """Return null-lineage person targets in declared lineage order."""

    person = frame.schema.person_entity
    id_column = frame.schema.entity_id_column(person)
    person_lineage = lineage[person]
    entrant_positions = np.flatnonzero(
        person_lineage.isna().to_numpy(dtype=np.bool_, copy=False)
    )
    return pd.Index(person_lineage.index.take(entrant_positions), name=id_column)


def _validated_entrant_strata(
    frame: Frame,
    node: Node,
    lineage: Mapping[str, pd.Series],
    raw: object,
) -> pd.Series | None:
    """Validate and align the iff contract for entrant-person strata."""

    person = frame.schema.person_entity
    id_column = frame.schema.entity_id_column(person)
    id_dtype = frame.table(person)[id_column].dtype
    entrant_ids = _entrant_person_ids(frame, lineage)
    if not len(entrant_ids):
        if raw is not None:
            raise PopulationError(
                f"EXPAND node {node.id!r} returned strata without entrant persons."
            )
        return None
    if raw is None:
        raise PopulationError(
            f"EXPAND node {node.id!r} omitted strata for entrant persons "
            f"{entrant_ids[:5].tolist()}."
        )
    if not isinstance(raw, pd.Series):
        raise PopulationError(
            f"EXPAND node {node.id!r} entrant strata is not a Series."
        )
    labels_index = pd.Index(raw.index, name=id_column)
    if labels_index.nlevels != 1 or labels_index.dtype != id_dtype:
        raise PopulationError(
            f"EXPAND node {node.id!r} entrant strata index must use "
            f"{id_dtype!s} person ids."
        )
    if not labels_index.is_unique:
        raise PopulationError(
            f"EXPAND node {node.id!r} repeats entrant strata person ids."
        )
    if labels_index.isna().any():
        raise PopulationError(
            f"EXPAND node {node.id!r} entrant strata contains null person ids."
        )
    missing = entrant_ids[~entrant_ids.isin(labels_index)]
    extra = labels_index[~labels_index.isin(entrant_ids)]
    if len(missing) or len(extra):
        raise PopulationError(
            f"EXPAND node {node.id!r} entrant strata must name exactly the entrant "
            f"persons; missing={missing[:5].tolist()}, extra={extra[:5].tolist()}."
        )
    if not (
        pd.api.types.is_object_dtype(raw.dtype) or isinstance(raw.dtype, pd.StringDtype)
    ):
        raise PopulationError(
            f"EXPAND node {node.id!r} entrant strata must use object or string "
            f"labels, got {raw.dtype!s}."
        )
    if raw.isna().any():
        raise PopulationError(
            f"EXPAND node {node.id!r} entrant strata contains missing labels."
        )
    aligned = raw.reindex(entrant_ids).copy()
    for value in aligned.array:
        _stratum_receipt_scalar(value)
    return aligned


def entrant_strata_receipt(
    frame: Frame,
    node: Node,
    expand: Mapping[str, pd.Series],
    strata: pd.Series | None,
) -> list[list[object]] | None:
    """Return executor-authored entrant-person strata in lineage order."""

    lineage = _validate_expand_lineage(frame, node, expand)
    aligned = _validated_entrant_strata(frame, node, lineage, strata)
    if aligned is None:
        return None
    return [
        [_lineage_json_scalar(target), _stratum_receipt_scalar(label)]
        for target, label in zip(aligned.index, aligned.array, strict=True)
    ]


def _cached_entrant_strata(
    frame: Frame,
    node: Node,
    lineage: Mapping[str, pd.Series],
    receipt: Mapping[str, object],
) -> pd.Series | None:
    """Parse the executor-authored entrant-strata cache attestation."""

    person = frame.schema.person_entity
    id_column = frame.schema.entity_id_column(person)
    id_dtype = frame.table(person)[id_column].dtype
    entrant_ids = _entrant_person_ids(frame, lineage)
    if not len(entrant_ids):
        if "entrant_strata" in receipt:
            raise PopulationError(
                f"Cached EXPAND node {node.id!r} has entrant strata without "
                "entrant persons."
            )
        return None
    raw = receipt.get("entrant_strata")
    if not isinstance(raw, list):
        raise PopulationError(
            f"Cached EXPAND node {node.id!r} has no entrant-strata receipt."
        )
    targets: list[object] = []
    labels: list[object] = []
    for entry in raw:
        if not isinstance(entry, list) or len(entry) != 2:
            raise PopulationError(
                f"Cached EXPAND node {node.id!r} has malformed entrant strata."
            )
        targets.append(entry[0])
        labels.append(_stratum_from_receipt_scalar(entry[1]))
    try:
        target_index = pd.Index(
            pd.Series(targets, dtype=id_dtype).array, name=id_column
        )
    except (TypeError, ValueError) as error:
        raise PopulationError(
            f"Cached EXPAND node {node.id!r} entrant strata contain invalid "
            f"{id_dtype!s} person ids."
        ) from error
    if not target_index.equals(entrant_ids):
        raise PopulationError(
            f"Cached EXPAND node {node.id!r} entrant strata do not name its "
            "entrant persons in lineage order."
        )
    return pd.Series(labels, index=entrant_ids, dtype=object)


def _assert_cached_expand_strata(
    before: Frame,
    after: Frame,
    node: Node,
    lineage: Mapping[str, pd.Series],
    receipt: Mapping[str, object],
) -> None:
    """Verify cached incumbent, copied, and entrant person strata by lineage."""

    person = before.schema.person_entity
    id_column = before.schema.entity_id_column(person)
    before_ids = pd.Index(before.table(person)[id_column], name=id_column)
    person_lineage = lineage[person]
    expected_ids = before_ids.append(pd.Index(person_lineage.index, name=id_column))
    after_ids = pd.Index(after.table(person)[id_column], name=id_column)
    if not after_ids.equals(expected_ids):
        raise PopulationError(f"Cached EXPAND node {node.id!r} reordered person ids.")
    entrant_strata = _cached_entrant_strata(before, node, lineage, receipt)
    before_strata = before.strata
    expected = before_strata.astype(object).tolist()
    entrant_positions: list[int] = []
    for target, source in zip(person_lineage.index, person_lineage.array, strict=True):
        if pd.isna(source):
            assert entrant_strata is not None
            entrant_positions.append(len(expected))
            expected.append(entrant_strata.loc[target])
            continue
        source_position = before_ids.get_loc(source)
        expected.append(before_strata.iloc[source_position])
    actual = after.strata.astype(object).reset_index(drop=True)
    if not actual.equals(pd.Series(expected, dtype=object)):
        raise PopulationError(
            f"Cached EXPAND node {node.id!r} strata disagree with its lineage "
            "and entrant-strata receipt."
        )
    for position in entrant_positions:
        actual_label = _stratum_receipt_scalar(actual.iloc[position])
        expected_label = _stratum_receipt_scalar(expected[position])
        if canonical_json(actual_label) != canonical_json(expected_label):
            raise PopulationError(
                f"Cached EXPAND node {node.id!r} entrant stratum label "
                "disagrees with its receipt."
            )


def _expand_lineage_from_receipt(
    frame: Frame,
    node: Node,
    receipt: Mapping[str, object],
) -> dict[str, pd.Series]:
    """Rehydrate executor-authored EXPAND lineage from a cached receipt."""

    raw = receipt.get("expand")
    if not isinstance(raw, Mapping):
        raise PopulationError(f"Cached EXPAND node {node.id!r} has no lineage receipt.")
    lineage: dict[str, pd.Series] = {}
    for entity, entries in raw.items():
        if not isinstance(entity, str) or not isinstance(entries, list):
            raise PopulationError(
                f"Cached EXPAND node {node.id!r} has malformed lineage."
            )
        targets: list[object] = []
        sources: list[object] = []
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 2:
                raise PopulationError(
                    f"Cached EXPAND node {node.id!r} has malformed {entity!r} lineage."
                )
            targets.append(entry[0])
            sources.append(entry[1])
        if entity not in frame.entities:
            raise PopulationError(
                f"Cached EXPAND node {node.id!r} names unknown entity {entity!r}."
            )
        id_column = frame.schema.entity_id_column(entity)
        dtype = frame.table(entity)[id_column].dtype
        source_dtype: object = dtype
        has_null_source = any(pd.isna(value) for value in sources)
        if has_null_source and pd.api.types.is_bool_dtype(dtype):
            source_dtype = pd.BooleanDtype()
        elif has_null_source and pd.api.types.is_integer_dtype(dtype):
            numpy_dtype = np.dtype(getattr(dtype, "numpy_dtype", dtype))
            prefix = "UInt" if np.issubdtype(numpy_dtype, np.unsignedinteger) else "Int"
            source_dtype = pd.api.types.pandas_dtype(
                f"{prefix}{numpy_dtype.itemsize * 8}"
            )
        lineage[entity] = pd.Series(
            sources,
            index=pd.Index(pd.Series(targets, dtype=dtype).array, name=id_column),
            name=id_column,
            dtype=source_dtype,
        )
    return lineage


def _validate_expand_lineage(
    frame: Frame,
    node: Node,
    raw: object,
    *,
    after: Frame | None = None,
) -> dict[str, pd.Series]:
    """Validate per-entity new-id to incumbent-id EXPAND lineage."""

    if not isinstance(raw, Mapping):
        raise PopulationError(
            f"EXPAND node {node.id!r} returned no per-entity lineage mapping."
        )
    if set(raw) != set(frame.entities):
        raise PopulationError(
            f"EXPAND node {node.id!r} lineage entities {sorted(raw)} do not equal "
            f"the population entities {sorted(frame.entities)}."
        )

    validated: dict[str, pd.Series] = {}
    for entity in frame.entities:
        lineage = raw[entity]
        if not isinstance(lineage, pd.Series):
            raise PopulationError(
                f"EXPAND node {node.id!r} lineage for {entity!r} is not a Series."
            )
        id_column = frame.schema.entity_id_column(entity)
        source_ids = pd.Index(frame.table(entity)[id_column], name=id_column)
        targets = pd.Index(lineage.index, name=id_column)
        source_is_null = lineage.isna().to_numpy(dtype=np.bool_, copy=False)
        nullable_sources = bool(source_is_null.any())
        nullable_source_dtype = getattr(lineage.dtype, "numpy_dtype", None)
        # A declared-entrants node may always carry a nullable id dtype, even
        # on a run that admits no entrant; only its numpy dtype must match.
        if targets.dtype != source_ids.dtype or (
            lineage.dtype != source_ids.dtype
            and not (
                (nullable_sources or node.entrants)
                and nullable_source_dtype is not None
                and np.dtype(nullable_source_dtype) == np.dtype(source_ids.dtype)
            )
        ):
            raise PopulationError(
                f"EXPAND node {node.id!r} lineage for {entity!r} must use "
                f"{source_ids.dtype!s} ids for both targets and sources."
            )
        if not targets.is_unique:
            raise PopulationError(
                f"EXPAND node {node.id!r} repeats new target {entity!r} ids."
            )
        if targets.isna().any():
            raise PopulationError(
                f"EXPAND node {node.id!r} lineage for {entity!r} contains null "
                "target ids."
            )
        if nullable_sources and not node.entrants:
            raise PopulationError(
                f"EXPAND node {node.id!r} lineage for {entity!r} contains null "
                "source ids without entrants=True."
            )
        collisions = targets.intersection(source_ids)
        if len(collisions):
            raise PopulationError(
                f"EXPAND node {node.id!r} lineage target {entity!r} ids collide "
                f"with incumbents {collisions[:5].tolist()}."
            )
        source_positions = np.full(len(lineage), -1, dtype=np.int64)
        copied = ~source_is_null
        source_positions[copied] = source_ids.get_indexer(
            lineage.iloc[np.flatnonzero(copied)].to_numpy(copy=False)
        )
        if (source_positions < 0).any():
            unknown = copied & (source_positions < 0)
            if unknown.any():
                bad = lineage.iloc[np.flatnonzero(unknown)[:5]].tolist()
                raise PopulationError(
                    f"EXPAND node {node.id!r} lineage names unknown {entity!r} "
                    f"source ids {bad}."
                )
        if after is not None:
            after_ids = pd.Index(after.table(entity)[id_column], name=id_column)
            if not source_ids.isin(after_ids).all():
                raise PopulationError(
                    f"Cached EXPAND node {node.id!r} dropped incumbent {entity!r} ids."
                )
            expected_ids = source_ids.append(targets)
            if not after_ids.equals(expected_ids):
                raise PopulationError(
                    f"Cached EXPAND node {node.id!r} final {entity!r} ids "
                    "disagree with its lineage receipt."
                )
        validated[entity] = lineage
    return validated


def _assert_copied_expand_storage(
    before: Frame,
    after: Frame,
    node: Node,
    lineage: Mapping[str, pd.Series],
    *,
    rewrites: frozenset[tuple[str, str]],
) -> None:
    """Revalidate cached EXPAND storage against its cold-path invariants."""

    person = before.schema.person_entity
    declared: dict[str, dict[str, str]] = {entity: {} for entity in before.entities}
    for entity, column, dtype in _expand_cells(node):
        if entity not in declared:
            raise PopulationError(
                f"Cached EXPAND node {node.id!r} names unknown entity {entity!r}."
            )
        declared[entity][column] = dtype

    for entity in before.entities:
        before_table = before.table(entity)
        after_table = after.table(entity)
        expected_columns = set(before_table.columns) | set(declared[entity])
        actual_columns = set(after_table.columns)
        if actual_columns != expected_columns:
            missing = sorted(expected_columns - actual_columns, key=str)
            extra = sorted(actual_columns - expected_columns, key=str)
            raise PopulationError(
                f"Cached EXPAND node {node.id!r} {entity!r} column set differs "
                f"from its declaration (missing={missing}, extra={extra})."
            )
        for column, dtype in declared[entity].items():
            assert_dtype(
                after_table[column],
                dtype,
                label=f"Cached EXPAND node {node.id!r} cell {entity}.{column}",
            )
        for column in before_table.columns:
            incumbent = (
                after_table[column].iloc[: len(before_table)].reset_index(drop=True)
            )
            if not storage_equal(before_table[column], incumbent):
                raise PopulationError(
                    f"Cached EXPAND node {node.id!r} changed incumbent storage "
                    f"in {entity}.{column}."
                )

        entity_lineage = lineage[entity]
        copied = ~entity_lineage.isna().to_numpy(dtype=np.bool_, copy=False)
        if not copied.any():
            continue

        id_column = before.schema.entity_id_column(entity)
        structural = {id_column}
        if entity == person:
            structural.update(
                before.schema.membership_column(group)
                for group in before.schema.group_entities
            )
        before_ids = pd.Index(before_table[id_column], name=id_column)
        after_ids = pd.Index(after_table[id_column], name=id_column)
        copied_lineage = entity_lineage.iloc[np.flatnonzero(copied)]
        source_ids = copied_lineage.tolist()
        target_ids = copied_lineage.index.tolist()
        source_positions = before_ids.get_indexer(source_ids)
        target_positions = after_ids.get_indexer(target_ids)
        if (source_positions < 0).any() or (target_positions < 0).any():
            raise PopulationError(
                f"EXPAND node {node.id!r} cannot align copied {entity!r} rows."
            )

        for column in before_table.columns:
            column = str(column)
            if column in structural or (entity, column) in rewrites:
                continue
            copied_pairs = list(zip(target_ids, source_ids, strict=True))
            if column not in after_table:
                mismatches = copied_pairs[:5]
            else:
                source_values = (
                    before_table[column].iloc[source_positions].reset_index(drop=True)
                )
                target_values = (
                    after_table[column].iloc[target_positions].reset_index(drop=True)
                )
                if storage_equal(source_values, target_values):
                    continue
                mismatches = [
                    pair
                    for position, pair in enumerate(copied_pairs)
                    if not storage_equal(
                        source_values.iloc[[position]].reset_index(drop=True),
                        target_values.iloc[[position]].reset_index(drop=True),
                    )
                ][:5]
            raise PopulationError(
                f"EXPAND node {node.id!r} changed carried storage in "
                f"{entity}.{column} for copied target/source ids {mismatches}."
            )


def restore_cached_expand(
    population: Population,
    node: Node,
    result: KernelResult,
    *,
    mass_partition: tuple[str, str] | None = None,
    rewrite_coordinates: frozenset[tuple[str, str]] = frozenset(),
) -> Population:
    """Restore a previously validated EXPAND frame against its keyed base.

    A cache record stores the executor-materialized Frame, never a
    kernel-returned population.  Its content hash and node key already bind it
    to this base version.  This function re-establishes graph ownership,
    design-weight ancestry, and the executor mass ledger without relaxing the
    miss-path lineage validation.
    ``rewrite_coordinates`` is the executor-validated set of full-cell rewrite
    claims in this EXPAND version; only those carried cells may differ between
    a copied row and its source.
    """

    if node.structural is not StructuralDelta.EXPAND or result.frame is None:
        raise PopulationError("restore_cached_expand requires an EXPAND Frame.")
    if result.strata is not None:
        raise PopulationError(
            f"Cached EXPAND node {node.id!r} returned kernel strata instead of "
            "its executor frame artifact."
        )
    frame = result.frame
    if frame.schema != population.frame.schema:
        raise PopulationError(f"Cached EXPAND node {node.id!r} changed schema.")
    receipt_lineage = _expand_lineage_from_receipt(
        population.frame, node, result.receipt
    )
    lineage = _validate_expand_lineage(
        population.frame, node, receipt_lineage, after=frame
    )
    _assert_expand_memberships(
        population.frame,
        {entity: frame.table(entity) for entity in frame.entities},
        lineage,
        node,
    )
    _assert_copied_expand_storage(
        population.frame,
        frame,
        node,
        lineage,
        rewrites=rewrite_coordinates,
    )
    _assert_cached_expand_strata(population.frame, frame, node, lineage, result.receipt)
    _assert_expand_weights(population, frame, node, result)

    design_weights: dict[str, np.ndarray] = {}
    for entity, old_anchor in population.design_weights.items():
        id_column = frame.schema.entity_id_column(entity)
        before_ids = pd.Index(population.frame.table(entity)[id_column])
        after_table = frame.table(entity)
        after_ids = pd.Index(after_table[id_column])
        positions = before_ids.get_indexer(after_ids)
        values = np.empty(len(after_ids), dtype=np.float64)
        retained = positions >= 0
        values[retained] = old_anchor[positions[retained]]
        if not retained.all():
            sources = lineage[entity].reindex(after_ids[~retained])
            source_is_null = sources.isna().to_numpy(dtype=np.bool_, copy=False)
            introduced_positions = np.flatnonzero(~retained)
            copied_positions = introduced_positions[~source_is_null]
            source_positions = before_ids.get_indexer(
                sources.iloc[np.flatnonzero(~source_is_null)].to_numpy(copy=False)
            )
            if (source_positions < 0).any():  # defended by lineage validation
                raise PopulationError(
                    f"Cached EXPAND node {node.id!r} has unknown design lineage "
                    f"for new {entity!r} ids."
                )
            values[copied_positions] = old_anchor[source_positions]
            entrant_positions = introduced_positions[source_is_null]
            if len(entrant_positions):
                try:
                    current = frame.weights_for(entity)
                except ValueError as error:
                    raise PopulationError(
                        f"Cached EXPAND node {node.id!r} has no design anchor for "
                        f"entrant {entity!r} ids."
                    ) from error
                if current.kind is not WeightKind.DESIGN:
                    raise PopulationError(
                        f"Cached EXPAND node {node.id!r} cannot anchor entrant "
                        f"{entity!r} ids from {current.kind.value!r} weights; "
                        "explicit design weights are required."
                    )
                values[entrant_positions] = current.values[entrant_positions]
        design_weights[entity] = values

    ledger = (
        *population.mass_ledger,
        _mass_record(
            population.frame,
            frame,
            node,
            result,
            _mass_policy(node),
            mass_partition=mass_partition,
        ),
    )
    owners = {
        (entity, str(column)): node.id
        for entity in frame.entities
        for column in frame.table(entity).columns
    }
    return Population.from_frame(
        frame,
        node.id,
        owners,
        mass_ledger=ledger,
        design_weights=design_weights,
    )


def owned_ids(population: Population, owned: Owned) -> pd.Index:
    """Entity ids at exactly the positions covered by an ``Owned`` declaration."""

    table = population.frame.table(owned.entity)
    id_column = population.frame.schema.entity_id_column(owned.entity)
    if owned.rows == ROWS_ALL:
        mask = np.ones(len(table), dtype=np.bool_)
    else:
        if owned.rows not in table:
            raise PopulationError(
                f"Node-owned mask {owned.entity}.{owned.rows} is absent from the frame."
            )
        mask_series = table[owned.rows]
        if not (
            pd.api.types.is_bool_dtype(mask_series.dtype)
            or isinstance(mask_series.dtype, pd.BooleanDtype)
        ):
            raise PopulationError(
                f"Owned-row mask {owned.entity}.{owned.rows} must be boolean, "
                f"got {mask_series.dtype!s}."
            )
        if mask_series.isna().any():
            raise PopulationError(
                f"Owned-row mask {owned.entity}.{owned.rows} contains nulls."
            )
        mask = mask_series.to_numpy(dtype=np.bool_, copy=True)
    return pd.Index(table.loc[mask, id_column].to_numpy(copy=True), name=id_column)


def storage_equal(
    left: pd.Series,
    right: pd.Series,
    positions: np.ndarray | pd.Series | None = None,
) -> bool:
    """Compare physical values and nullable masks exactly, including float bits.

    Dense, string and object leaves are compared by content, so a column stays
    equal to its own persisted-and-reloaded self.  The one exception is a
    ``str`` subclass with its own ``encode`` in a ``StringDtype`` column: its
    text is compared, as ``str.encode`` gives it, while the store writes what
    its ``encode`` gives.  Object leaves are compared
    at the ContentStore's own leaf resolution, which is what makes that round
    trip a fixed point: a NumPy floating leaf compares at ``float64`` width and
    a NumPy integer leaf by value, because that is what the store decodes back.
    A leaf outside that vocabulary raises :class:`PopulationError` rather than
    comparing addresses, so for object columns this predicate is not total.

    Masked storage is not compared by content: it reads ``_data`` under the
    null mask, where pandas leaves whatever the construction route happened to
    put, so two content-equal ``Int64`` columns built by different routes can
    legitimately differ.  A digest folded from these parts is therefore an
    in-process seal — a statement about what the digest can identify, not about
    where it may be stored.  Build a cross-reconstruction pin from a content
    identity of the values instead, together with whatever population-level
    state the pin has to cover; a frame identity alone does not carry the
    version, owners, weight kinds, mass ledger or design weights.
    """

    if left.dtype != right.dtype or len(left) != len(right):
        return False
    if positions is None:
        selected = np.ones(len(left), dtype=np.bool_)
    else:
        selected = np.asarray(positions)
        if selected.dtype != np.bool_ or selected.shape != (len(left),):
            raise ValueError("storage_equal positions must be a row-aligned bool mask.")
    return _storage_parts(left, selected) == _storage_parts(right, selected)


def patch(
    population: Population,
    node: Node,
    result: KernelResult,
    *,
    mass_partition: tuple[str, str] | None = None,
    rewrite_coordinates: frozenset[tuple[str, str]] = frozenset(),
) -> Population:
    """Validate and apply one node result without mutating ``population``.

    ``EXPAND`` kernels return only the new-id to source-id mapping through
    :attr:`KernelResult.expand`.  The executor carries source rows, remaps
    person memberships to copied groups, and then applies the structural cell
    overlays enumerated by ``params['expand_cells']``. ``result.weights`` is
    the full target vector named by ``params['expand_weight_entity']`` and
    ``params['expand_weight_kind']``.
    ``rewrite_coordinates`` is the executor-validated set of full-cell rewrite
    claims in this EXPAND version; only those carried cells may differ between
    a copied row and its source.
    """

    if node.structural is StructuralDelta.CREATE:
        raise PopulationError(
            "CREATE has no incumbent Population; use Population.from_frame()."
        )
    if node.weights is not None and node.structural is StructuralDelta.NONE:
        raise PopulationError(
            f"Node {node.id!r} declares a weight transition without a structural "
            "population version."
        )
    _assert_no_ordinary_structural_outputs(population, node)
    expected_columns = {(owned.entity, owned.column) for owned in node.outputs}
    lineage_expand = node.structural is StructuralDelta.EXPAND and result.frame is None
    if result.strata is not None and not lineage_expand:
        raise PopulationError(
            f"Node {node.id!r} returned entrant strata outside a lineage EXPAND."
        )
    if not lineage_expand and set(result.columns) != expected_columns:
        raise PopulationError(
            f"Node {node.id!r} returned columns {sorted(result.columns)}; "
            f"expected exactly {sorted(expected_columns)}."
        )

    before = population.frame
    if node.structural is StructuralDelta.NONE:
        if result.frame is not None:
            raise PopulationError(f"Non-structural node {node.id!r} returned a Frame.")
        frame, owners = _patch_columns(population, node, result)
    elif lineage_expand:
        frame, owners = _patch_expand(
            population, node, result, rewrite_coordinates=rewrite_coordinates
        )
    else:
        frame, owners = _patch_structural(population, node, result)

    expand_weight_entity = _expand_weight_entity(node) if lineage_expand else None
    if expand_weight_entity is not None:
        _assert_carried_weights(
            population.frame,
            frame,
            node,
            transitioning=expand_weight_entity,
        )
        _assert_expand_weights(population, frame, node, result)
    elif node.weights is not None:
        _assert_carried_weights(
            population.frame,
            frame,
            node,
            transitioning=node.weights.entity,
        )
        frame = (
            _apply_weight_update(population, frame, node, result)
            if isinstance(node.weights, WeightUpdate)
            else _apply_weight_transition(population, frame, node, result)
        )
    elif result.weights is not None:
        raise PopulationError(
            f"Node {node.id!r} returned weights without declaring a transition."
        )
    else:
        _assert_carried_weights(population.frame, frame, node)

    frame = _append_frame_mass_log(population.frame, frame, node, result)

    design_weights = _carry_design_weights(population, frame, node, result)
    _assert_design_weight_cap(frame, design_weights, node)

    ledger = population.mass_ledger
    if node.structural is not StructuralDelta.NONE or node.weights is not None:
        policy = _mass_policy(node)
        record = _mass_record(
            before,
            frame,
            node,
            result,
            policy,
            mass_partition=mass_partition,
        )
        ledger = (*ledger, record)

    return Population.from_frame(
        frame,
        node.id if node.structural is not StructuralDelta.NONE else population.version,
        owners,
        mass_ledger=ledger,
        design_weights=design_weights,
    )


def _expand_cells(node: Node) -> tuple[tuple[str, str, str], ...]:
    """Return the normative ``(entity, column, dtype)`` EXPAND overlays."""

    try:
        return declared_expand_cells(node)
    except GraphError as error:
        raise PopulationError(str(error)) from error


def _expand_weight_entity(node: Node) -> str | None:
    raw = node.params.get("expand_weight_entity")
    if node.structural is not StructuralDelta.EXPAND:
        return None
    if not isinstance(raw, str) or not raw:
        raise PopulationError(
            f"EXPAND node {node.id!r} needs params['expand_weight_entity']."
        )
    return raw


def _targets_by_source(lineage: pd.Series) -> dict[object, list[object]]:
    """Group new target ids by their immediate source id, preserving order."""

    grouped: dict[object, list[object]] = {}
    for target, source in zip(lineage.index, lineage.array, strict=True):
        if pd.isna(source):
            continue
        grouped.setdefault(source, []).append(target)
    return grouped


def _remapped_expand_memberships(
    before: Frame,
    tables: Mapping[str, pd.DataFrame],
    lineage: Mapping[str, pd.Series],
    node: Node,
) -> dict[str, pd.Series]:
    """Return memberships whose copied rows follow their copied groups.

    Multiple copies use strict ordinal alignment: the nth copy of every member
    follows the nth copy of its source group. A copied group therefore requires
    the same number of copies of every incumbent member.
    """

    person = before.schema.person_entity
    person_lineage = lineage[person]
    source_person = before.table(person)
    person_id = before.schema.entity_id_column(person)
    source_person_ids = pd.Index(source_person[person_id])
    entrant_mask = person_lineage.isna().to_numpy(dtype=np.bool_, copy=False)
    copied_indices = np.flatnonzero(~entrant_mask)
    source_positions = source_person_ids.get_indexer(
        person_lineage.iloc[copied_indices].to_numpy(copy=False)
    )
    if (source_positions < 0).any():  # defended by lineage validation
        raise PopulationError(
            f"EXPAND node {node.id!r} cannot align copied person memberships."
        )
    person_targets = _targets_by_source(person_lineage)
    result: dict[str, pd.Series] = {}

    for group in before.schema.group_entities:
        membership = before.schema.membership_column(group)
        group_targets = _targets_by_source(lineage[group])

        for source_group, targets in group_targets.items():
            members = source_person.loc[
                source_person[membership] == source_group, person_id
            ]
            for source_member in members:
                copies = person_targets.get(source_member, [])
                if len(copies) != len(targets):
                    raise PopulationError(
                        f"EXPAND node {node.id!r} copied {group!r} id "
                        f"{source_group!r} {len(targets)} times but member "
                        f"{source_member!r} {len(copies)} times; membership clone "
                        "ordinals must align."
                    )

        seen: dict[object, int] = {}
        remapped = (
            tables[person][membership]
            .iloc[len(source_person) :]
            .reset_index(drop=True)
            .copy()
        )
        for addition_position, source_position, source_person_id in zip(
            copied_indices,
            source_positions,
            person_lineage.iloc[copied_indices].array,
            strict=True,
        ):
            # Select the membership Series directly.  Selecting a mixed-type
            # DataFrame row can coerce a large integer group id through float.
            source_group = source_person[membership].iloc[source_position]
            candidates = group_targets.get(source_group, [])
            if not candidates:
                remapped.iloc[addition_position] = source_group
                continue
            ordinal = seen.get(source_person_id, 0)
            if ordinal >= len(candidates):
                raise PopulationError(
                    f"EXPAND node {node.id!r} cannot align {membership!r} for "
                    f"copied person {source_person_id!r}."
                )
            remapped.iloc[addition_position] = candidates[ordinal]
            seen[source_person_id] = ordinal + 1

        carried = source_person[membership].reset_index(drop=True)
        result[membership] = pd.concat([carried, remapped], ignore_index=True)
    return result


def _remap_expand_memberships(
    before: Frame,
    tables: Mapping[str, pd.DataFrame],
    lineage: Mapping[str, pd.Series],
    node: Node,
) -> dict[str, pd.Series]:
    """Install the lineage-derived memberships for copied persons."""

    person = before.schema.person_entity
    remapped = _remapped_expand_memberships(before, tables, lineage, node)
    for membership, values in remapped.items():
        tables[person][membership] = values.array
    return remapped


def _assert_expand_memberships(
    before: Frame,
    tables: Mapping[str, pd.DataFrame],
    lineage: Mapping[str, pd.Series],
    node: Node,
    *,
    remapped: Mapping[str, pd.Series] | None = None,
) -> frozenset[tuple[str, str]]:
    """Validate copied and entrant memberships; return copied re-pointings."""

    person = before.schema.person_entity
    person_lineage = lineage[person]
    entrant_mask = person_lineage.isna().to_numpy(dtype=np.bool_, copy=False)
    copied_positions = np.flatnonzero(~entrant_mask)
    entrant_positions = np.flatnonzero(entrant_mask)
    if not len(copied_positions) and not len(entrant_positions):
        return frozenset()

    if remapped is None and len(copied_positions):
        remapped = _remapped_expand_memberships(before, tables, lineage, node)
    overlay_coordinates = {
        (entity, column) for entity, column, _ in _expand_cells(node)
    }
    person_table = tables[person]
    source_person_count = before.n(person)
    repointed: set[tuple[str, str]] = set()
    for group in before.schema.group_entities:
        membership = before.schema.membership_column(group)
        coordinate = (person, membership)
        actual = person_table[membership].reset_index(drop=True)
        group_lineage = lineage[group]
        group_entrant_mask = group_lineage.isna().to_numpy(dtype=np.bool_, copy=False)
        entrant_group_ids = pd.Index(group_lineage.index[group_entrant_mask])
        if len(copied_positions):
            assert remapped is not None
            expected = remapped[membership]
            for addition_position in copied_positions:
                row_position = source_person_count + int(addition_position)
                if storage_equal(
                    actual.iloc[[row_position]].reset_index(drop=True),
                    expected.iloc[[row_position]].reset_index(drop=True),
                ):
                    continue
                offending_group_id = actual.iloc[row_position]
                if (
                    coordinate in overlay_coordinates
                    and not pd.isna(offending_group_id)
                    and offending_group_id in entrant_group_ids
                ):
                    repointed.add(coordinate)
                    continue
                person_id = _lineage_json_scalar(
                    person_lineage.index[addition_position]
                )
                named_group_id = _lineage_json_scalar(offending_group_id)
                raise PopulationError(
                    f"EXPAND node {node.id!r} membership overlay "
                    f"{person}.{membership} re-pointed copied {person} id "
                    f"{person_id!r} to {group} id {named_group_id!r}; only its "
                    f"lineage-remapped group or a same-EXPAND entrant {group} "
                    "is allowed."
                )

        group_id = before.schema.entity_id_column(group)
        incumbent_group_ids = pd.Index(before.table(group)[group_id])
        copied_group_ids = pd.Index(group_lineage.index[~group_entrant_mask])
        for addition_position in entrant_positions:
            row_position = source_person_count + int(addition_position)
            offending_group_id = actual.iloc[row_position]
            if not pd.isna(offending_group_id) and (
                offending_group_id in incumbent_group_ids
                or offending_group_id in entrant_group_ids
            ):
                continue
            person_id = _lineage_json_scalar(person_lineage.index[addition_position])
            named_group_id = _lineage_json_scalar(offending_group_id, allow_null=True)
            group_kind = (
                "copied"
                if not pd.isna(offending_group_id)
                and offending_group_id in copied_group_ids
                else "unknown"
            )
            raise PopulationError(
                f"EXPAND node {node.id!r} membership overlay {person}.{membership} "
                f"assigned entrant {person} id {person_id!r} to {group_kind} "
                f"{group} id {named_group_id!r}; entrant persons may join only "
                f"incumbent or same-EXPAND entrant {group} ids."
            )
    return frozenset(repointed)


def _patch_expand(
    population: Population,
    node: Node,
    result: KernelResult,
    *,
    rewrite_coordinates: frozenset[tuple[str, str]],
) -> tuple[Frame, dict[tuple[str, str], str]]:
    """Materialize a source-lineage EXPAND result in the executor."""

    before = population.frame
    if before.links:
        raise PopulationError(
            f"EXPAND node {node.id!r} cannot yet carry association link tables."
        )
    cells = _expand_cells(node)
    for entity, column, _ in cells:
        if entity not in before.entities:
            raise PopulationError(
                f"EXPAND node {node.id!r} names unknown entity {entity!r}."
            )
        id_column = before.schema.entity_id_column(entity)
        if column == id_column:
            raise PopulationError(
                f"EXPAND node {node.id!r} cannot overlay entity id column "
                f"{entity}.{column}; lineage supplies final ids."
            )

    cell_coordinates = {(entity, column) for entity, column, _ in cells}
    if set(result.columns) != cell_coordinates:
        raise PopulationError(
            f"EXPAND node {node.id!r} returned columns {sorted(result.columns)}; "
            f"its cell-overlay contract requires exactly {sorted(cell_coordinates)}."
        )

    lineage = _validate_expand_lineage(before, node, result.expand)

    # Each ``table`` or ``strata`` access builds a new pandas object, so the
    # loops over columns and added persons below read these.
    source_tables = {entity: before.table(entity) for entity in before.entities}
    source_strata = before.strata
    lineage_positions: dict[str, np.ndarray] = {}
    target_ids: dict[str, pd.Index] = {}
    for entity, source_table in source_tables.items():
        id_column = before.schema.entity_id_column(entity)
        entity_lineage = lineage[entity]
        source_ids = pd.Index(
            source_table[id_column].to_numpy(copy=True), name=id_column
        )
        new_targets = pd.Index(entity_lineage.index, name=id_column)
        target_ids[entity] = source_ids.append(new_targets)
        entrants = entity_lineage.isna().to_numpy(dtype=np.bool_, copy=False)
        source_positions = np.full(len(entity_lineage), -1, dtype=np.int64)
        copied = ~entrants
        source_positions[copied] = source_ids.get_indexer(
            entity_lineage.iloc[np.flatnonzero(copied)].to_numpy(copy=False)
        )
        lineage_positions[entity] = np.concatenate(
            [np.arange(len(source_ids), dtype=np.int64), source_positions]
        )

        if entrants.any():
            carried = {
                (entity, str(column))
                for column in source_table.columns
                if column != id_column
            }
            missing = sorted(carried - cell_coordinates)
            if missing:
                names = [
                    f"{carried_entity}.{column}" for carried_entity, column in missing
                ]
                raise PopulationError(
                    f"EXPAND node {node.id!r} entrant rows do not materialize "
                    f"carried columns {names}."
                )

    person = before.schema.person_entity
    entrant_strata = _validated_entrant_strata(before, node, lineage, result.strata)

    aligned_cells: dict[tuple[str, str], pd.Series] = {}
    for entity, column, dtype in cells:
        coordinate = (entity, column)
        incoming = result.columns[coordinate]
        if not isinstance(incoming, pd.Series):
            raise PopulationError(
                f"EXPAND node {node.id!r} cell {entity}.{column} is not a Series."
            )
        ids = target_ids[entity]
        if (
            not incoming.index.is_unique
            or len(incoming) != len(ids)
            or set(incoming.index) != set(ids)
        ):
            raise PopulationError(
                f"EXPAND node {node.id!r} cell {entity}.{column} must name "
                "every target id exactly once."
            )
        aligned = incoming.reindex(ids)
        assert_dtype(
            aligned,
            dtype,
            label=f"EXPAND node {node.id!r} cell {entity}.{column}",
        )
        source_table = source_tables[entity]
        if column in source_table:
            carried_dtype = token_for_dtype(source_table[column].dtype)
            if dtype != carried_dtype:
                raise PopulationError(
                    f"EXPAND node {node.id!r} carried cell {entity}.{column} "
                    f"declares {dtype!r}; its incumbent dtype is {carried_dtype!r}."
                )
            incumbent = aligned.iloc[: len(source_table)].reset_index(drop=True)
            if not storage_equal(source_table[column], incumbent):
                raise PopulationError(
                    f"EXPAND node {node.id!r} changed carried storage in "
                    f"{entity}.{column} for incumbent rows."
                )
        aligned_cells[coordinate] = aligned

    tables: dict[str, pd.DataFrame] = {}
    for entity, source_table in source_tables.items():
        id_column = before.schema.entity_id_column(entity)
        positions = lineage_positions[entity]
        addition_positions = positions[len(source_table) :]
        if len(source_table):
            additions = source_table.iloc[
                np.maximum(addition_positions, 0)
            ].reset_index(drop=True)
        else:
            additions = source_table.reindex(range(len(addition_positions))).copy()
        carried = pd.concat(
            [source_table.reset_index(drop=True), additions], ignore_index=True
        )
        replacement_ids = pd.Series(
            target_ids[entity].to_numpy(copy=True),
            dtype=source_table[id_column].dtype,
        )
        if len(replacement_ids) != len(carried):
            raise PopulationError(
                f"EXPAND node {node.id!r} lineage index/value lengths disagree "
                f"for {entity!r}."
            )
        carried[id_column] = replacement_ids.array
        tables[entity] = carried

    remapped_memberships = _remap_expand_memberships(before, tables, lineage, node)

    for (entity, column), aligned in aligned_cells.items():
        tables[entity][column] = aligned.array

    _assert_expand_memberships(
        before, tables, lineage, node, remapped=remapped_memberships
    )

    for entity, expected_ids in target_ids.items():
        id_column = before.schema.entity_id_column(entity)
        final_ids = pd.Index(tables[entity][id_column], name=id_column)
        if not final_ids.equals(expected_ids):
            raise PopulationError(
                f"EXPAND node {node.id!r} final {entity!r} ids disagree with "
                "its lineage targets after cell overlays."
            )

    weight_entity = _expand_weight_entity(node)
    assert weight_entity is not None
    if weight_entity not in before.weighted_entities:
        raise PopulationError(
            f"EXPAND node {node.id!r} cannot replace inherited weights for "
            f"{weight_entity!r}."
        )
    if result.weights is None:
        raise PopulationError(f"EXPAND node {node.id!r} returned no weights.")
    weights: dict[str, Weights] = {}
    for entity in before.weighted_entities:
        if entity == weight_entity:
            weights[entity] = result.weights
            continue
        old = before.weights_for(entity)
        positions = lineage_positions[entity]
        if (positions < 0).any():
            raise PopulationError(
                f"EXPAND node {node.id!r} cannot admit entrants on weighted "
                f"entity {entity!r}; only {weight_entity!r} has materialized weights."
            )
        weights[entity] = Weights(old.values[positions], kind=old.kind)

    person_positions = lineage_positions[person]
    if entrant_strata is None:
        strata = pd.Series(
            source_strata.iloc[person_positions].array.copy(),
            index=tables[person].index,
            name=source_strata.name,
            dtype=source_strata.dtype,
        )
    else:
        additions: list[object] = []
        entrant_values = iter(entrant_strata.array)
        for source_position in person_positions[len(source_tables[person]) :]:
            additions.append(
                next(entrant_values)
                if source_position < 0
                else source_strata.iloc[source_position]
            )
        strata = pd.concat(
            [
                source_strata.astype(object).reset_index(drop=True),
                pd.Series(additions, dtype=object),
            ],
            ignore_index=True,
        )
        strata.name = source_strata.name
    # The tables, weights and strata are new, built from the expansion's row
    # positions, so the frame takes them over instead of copying them.
    frame = Frame.adopt(
        tables,
        before.schema,
        weights,
        strata,
        mass_log=before.mass_log,
        metadata=before.metadata,
    )
    _assert_copied_expand_storage(
        before,
        frame,
        node,
        lineage,
        rewrites=rewrite_coordinates,
    )
    owners = {
        (entity, str(column)): node.id
        for entity in frame.entities
        for column in frame.table(entity).columns
    }
    return frame, owners


def expand_writes_receipt(
    before: Frame,
    after: Frame,
    node: Node,
    receipt: Mapping[str, object],
    *,
    rewrite_coordinates: frozenset[tuple[str, str]] = frozenset(),
) -> dict[str, list[str]]:
    """Record each EXPAND overlay coordinate and the row classes it wrote."""

    if node.structural is not StructuralDelta.EXPAND:
        raise PopulationError("expand_writes_receipt requires an EXPAND node.")
    receipt_lineage = _expand_lineage_from_receipt(before, node, receipt)
    lineage = _validate_expand_lineage(before, node, receipt_lineage, after=after)
    cells = _expand_cells(node)
    membership_coordinates = {
        (
            before.schema.person_entity,
            before.schema.membership_column(group),
        )
        for group in before.schema.group_entities
    }
    materialized_memberships = membership_coordinates & {
        (entity, column) for entity, column, _ in cells
    }
    copied_membership_rewrites = (
        _assert_expand_memberships(
            before,
            {entity: after.table(entity) for entity in after.entities},
            lineage,
            node,
        )
        if materialized_memberships
        else frozenset()
    )

    before_columns = {
        entity: before.table(entity).columns for entity in before.entities
    }
    writes: dict[str, list[str]] = {}
    for entity, column, _ in sorted(cells):
        coordinate = (entity, column)
        source_is_null = lineage[entity].isna().to_numpy(dtype=np.bool_, copy=False)
        classes: list[str] = []
        if source_is_null.any():
            classes.append("entrant")
        if (
            (~source_is_null).any()
            and column in before_columns[entity]
            and (
                coordinate in rewrite_coordinates
                or coordinate in copied_membership_rewrites
            )
        ):
            classes.append("copied-rewrite")
        if column not in before_columns[entity] and after.n(entity):
            classes.append("new-column")
        if classes:
            writes[f"{entity}.{column}"] = classes
    return writes


def _assert_expand_weights(
    population: Population, frame: Frame, node: Node, result: KernelResult
) -> None:
    entity = _expand_weight_entity(node)
    assert entity is not None
    raw_kind = node.params.get("expand_weight_kind")
    if not isinstance(raw_kind, str):
        raise PopulationError(
            f"EXPAND node {node.id!r} needs params['expand_weight_kind']."
        )
    try:
        declared_kind = WeightKind(raw_kind)
    except ValueError as error:
        raise PopulationError(
            f"EXPAND node {node.id!r} declares unknown weight kind {raw_kind!r}."
        ) from error
    try:
        current = population.frame.weights_for(entity)
    except ValueError:
        current = None
    # Weight kinds only move forward (amendment 6); an EXPAND may carry its
    # base's kind or advance it, never regress it, so a reweighted base can
    # never be re-declared design to smuggle entrants past the design anchor.
    forward = (WeightKind.DESIGN, WeightKind.IMPORTANCE, WeightKind.CALIBRATED)
    if current is not None and forward.index(declared_kind) < forward.index(
        current.kind
    ):
        raise PopulationError(
            f"EXPAND node {node.id!r} cannot regress {entity!r} weights from "
            f"{current.kind.value!r} to {raw_kind!r}; weight kinds only move "
            "forward, and entrants need a design base."
        )
    assert result.weights is not None
    if result.weights.kind is not declared_kind:
        raise PopulationError(
            f"EXPAND node {node.id!r} returned {result.weights.kind.value!r} "
            f"weights, not declared {raw_kind!r}."
        )
    if len(result.weights.values) != frame.n(entity):
        raise PopulationError(
            f"EXPAND node {node.id!r} returned {len(result.weights.values)} "
            f"weights for {frame.n(entity)} target {entity!r} rows."
        )
    installed = frame.weights_for(entity)
    if installed.kind is not declared_kind or not np.array_equal(
        installed.values, result.weights.values
    ):
        raise PopulationError(
            f"EXPAND node {node.id!r} did not install its declared weights."
        )


def _patch_columns(
    population: Population, node: Node, result: KernelResult
) -> tuple[Frame, dict[tuple[str, str], str]]:
    """Store a node's columns, sharing every column and table it leaves alone.

    Each table the node writes is taken with ``copy_for_pandas_writes``, and
    each written column is a new Series assigned to it, so no write reaches
    memory the incumbent frame holds. ``Frame.replace_tables`` shares every
    other column and table with the incumbent frame, and compares the recorded
    digests of the columns it replaces. A written table that pandas holds in
    more than :data:`_MOST_NUMPY_BLOCKS` NumPy blocks is rebuilt once with
    ``copy_table``: each column assignment splits a block into views, and the
    views keep the whole old block alive.
    """

    frame = population.frame
    written_tables: dict[str, pd.DataFrame] = {}
    owners = dict(population.owners)
    with fragmentation_warnings_silenced():
        for owned in node.outputs:
            table = written_tables.get(owned.entity)
            if table is None:
                table = copy_for_pandas_writes(frame.table(owned.entity))
                written_tables[owned.entity] = table
            ids = owned_ids(population, owned)
            incoming = result.columns[(owned.entity, owned.column)]
            if not isinstance(incoming, pd.Series):
                raise PopulationError(
                    f"Node {node.id!r} output {owned.entity}.{owned.column} is not "
                    "a Series."
                )
            assert_dtype(
                incoming,
                owned.dtype,
                label=f"Node {node.id!r} output {owned.entity}.{owned.column}",
            )
            if not _names_exactly(incoming.index, ids):
                raise PopulationError(
                    f"Node {node.id!r} output {owned.entity}.{owned.column} ids must "
                    "equal the declared owned ids exactly."
                )
            incoming = incoming.reindex(ids)
            if owned.ownership is Ownership.ABSENT and not incoming.isna().all():
                raise PopulationError(
                    f"Node {node.id!r} declared {owned.entity}.{owned.column} ABSENT "
                    "but returned a non-null value."
                )

            id_column = frame.schema.entity_id_column(owned.entity)
            entity_ids = table[id_column]
            owned_mask = entity_ids.isin(ids).to_numpy(dtype=np.bool_)
            if owned.column in table:
                # Only read: the written column below is a new Series.
                incumbent = table[owned.column]
                if not dtype_matches(incumbent, owned.dtype):
                    if owned.rows != ROWS_ALL:
                        raise PopulationError(
                            f"Node {node.id!r} cannot change dtype of masked cell "
                            f"{owned.entity}.{owned.column}: incumbent is "
                            f"{incumbent.dtype!s}, declaration is {owned.dtype!r}."
                        )
                    # A full-cell rewrite may intentionally replace the physical
                    # dtype (the UK age-tail stage is int64 -> float64).  There
                    # are no unowned positions whose storage needs protection.
                    table[owned.column] = pd.Series(
                        incoming.array.copy(),
                        index=table.index,
                        name=owned.column,
                        dtype=dtype_for_token(owned.dtype),
                    )
                    owners[(owned.entity, owned.column)] = node.id
                    continue
            else:
                # The placeholder is built positionally; bind it to the table's
                # own index before it is assigned. A filtered population (a
                # sampled rung) carries a non-contiguous index, and a
                # label-aligned assignment would NaN-fill the gaps and silently
                # widen an int64 or bool column.
                incumbent = _empty_column(len(table), owned.dtype, owned_mask)
                incumbent.index = table.index

            positions = pd.Series(
                np.arange(len(table), dtype=np.int64), index=entity_ids.to_numpy()
            ).loc[ids]
            updated = incumbent.copy(deep=True)
            updated.iloc[positions.to_numpy(dtype=np.int64)] = incoming.array
            assert_dtype(
                updated,
                owned.dtype,
                label=f"Patched {owned.entity}.{owned.column}",
            )
            if not storage_equal(incumbent, updated, ~owned_mask):
                raise PopulationError(
                    f"Node {node.id!r} changed non-owned storage in "
                    f"{owned.entity}.{owned.column}."
                )
            table[owned.column] = updated
            owners[(owned.entity, owned.column)] = node.id

    for entity, table in written_tables.items():
        if _numpy_block_count(table) > _MOST_NUMPY_BLOCKS:
            written_tables[entity] = copy_table(table)
    return frame.replace_tables(**written_tables), owners


def _names_exactly(labels: pd.Index, ids: pd.Index) -> bool:
    """Whether ``labels`` name each of ``ids`` once, and nothing else.

    The labels are unique and as many as the ids, so finding every id among
    them shows the two sets are equal; Python sets of the ids would hold an
    object for each row. ``Index.get_indexer`` casts labels and ids of
    different types to a common one, where two int64 ids above 2**53 can match
    one float64 label, and finds no int64 id among boolean labels. Labels of
    another type are therefore also compared as Python sets, which compare an
    integer and a float exactly.
    """

    if not labels.is_unique or len(labels) != len(ids):
        return False
    if (labels.get_indexer(ids) < 0).any():
        return False
    return labels.dtype == ids.dtype or set(labels) == set(ids)


def _numpy_block_count(table: pd.DataFrame) -> int:
    """How many of the blocks pandas holds ``table`` in hold NumPy arrays.

    These are the blocks a column assignment splits into views. A nullable or
    string column is always a block of its own, which ``copy_table`` cannot
    merge, so those are not counted.
    """

    # ``table._mgr`` is only read: pandas has no public way to list the blocks
    # a table is held in.
    return sum(isinstance(block.values, np.ndarray) for block in table._mgr.blocks)


def _patch_structural(
    population: Population, node: Node, result: KernelResult
) -> tuple[Frame, dict[tuple[str, str], str]]:
    frame = result.frame
    if frame is None:
        if node.structural is StructuralDelta.REWEIGHT and result.weights is not None:
            frame = population.frame
        else:
            raise PopulationError(
                f"Structural node {node.id!r} ({node.structural.value}) must return "
                "a Frame."
            )
    if frame.schema != population.frame.schema:
        raise PopulationError(f"Structural node {node.id!r} changed the Frame schema.")
    for entity in population.frame.entities:
        before_table = population.frame.table(entity)
        after_table = frame.table(entity)
        if tuple(before_table.columns) != tuple(after_table.columns):
            raise PopulationError(
                f"Structural node {node.id!r} changed columns on {entity!r}."
            )
        for column in before_table:
            if before_table[column].dtype != after_table[column].dtype:
                raise PopulationError(
                    f"Structural node {node.id!r} changed dtype of {entity}.{column}."
                )
        id_column = frame.schema.entity_id_column(entity)
        old_ids = before_table[id_column].to_numpy(copy=False)
        new_ids = after_table[id_column].to_numpy(copy=False)
        old_set = set(old_ids.tolist())
        new_set = set(new_ids.tolist())
        if node.structural is StructuralDelta.FILTER and not new_set <= old_set:
            raise PopulationError(f"FILTER node {node.id!r} introduced {entity!r} ids.")
        if node.structural is StructuralDelta.EXPAND and not old_set <= new_set:
            raise PopulationError(
                f"EXPAND node {node.id!r} dropped original {entity!r} ids."
            )
        if node.structural is StructuralDelta.REWEIGHT and not np.array_equal(
            old_ids, new_ids
        ):
            raise PopulationError(f"REWEIGHT node {node.id!r} changed {entity!r} ids.")

        if node.structural is StructuralDelta.FILTER:
            retained_ids = new_ids
        else:
            # EXPAND must carry every incumbent row forward; REWEIGHT has the
            # same rows.  New EXPAND rows are structural output and therefore
            # have no incumbent storage to protect.
            retained_ids = old_ids
        before_index = pd.Index(old_ids)
        after_index = pd.Index(new_ids)
        before_positions = before_index.get_indexer(retained_ids)
        after_positions = after_index.get_indexer(retained_ids)
        if (before_positions < 0).any() or (after_positions < 0).any():
            raise PopulationError(
                f"Structural node {node.id!r} could not align retained {entity!r} ids."
            )
        for column in before_table:
            incumbent = (
                before_table[column].iloc[before_positions].reset_index(drop=True)
            )
            carried = after_table[column].iloc[after_positions].reset_index(drop=True)
            if not storage_equal(incumbent, carried):
                raise PopulationError(
                    f"Structural node {node.id!r} changed carried storage in "
                    f"{entity}.{column}."
                )
    owners = {
        (entity, str(column)): node.id
        for entity in frame.entities
        for column in frame.table(entity).columns
    }
    return frame, owners


def _apply_weight_transition(
    population: Population, frame: Frame, node: Node, result: KernelResult
) -> Frame:
    transition = node.weights
    assert transition is not None
    if result.weights is None:
        raise PopulationError(
            f"Node {node.id!r} declares a weight transition but returned no weights."
        )
    if transition.entity not in population.frame.weighted_entities:
        raise PopulationError(
            f"Node {node.id!r} cannot transition inherited weights for "
            f"{transition.entity!r}; explicit weights are required."
        )
    old = population.frame.weights_for(transition.entity)
    declared_kind = WeightKind(transition.to_kind)
    # Forward moves only, matching the Frame kernel's own rule: design may go
    # straight to calibrated (the UK pipeline calibrates design weights), and
    # nothing moves backwards or stays in place.
    if _WEIGHT_ORDER.index(declared_kind) <= _WEIGHT_ORDER.index(old.kind):
        raise PopulationError(
            f"Node {node.id!r} weight transition must move forward: "
            f"{old.kind.value!r} -> {transition.to_kind!r} does not."
        )
    if result.weights.kind is not declared_kind:
        raise PopulationError(
            f"Node {node.id!r} declared {transition.to_kind!r} weights but the "
            f"kernel returned {result.weights.kind.value!r}."
        )

    try:
        current = frame.weights_for(transition.entity)
    except ValueError:
        current = None
    if current is not None and current.kind is declared_kind:
        if not np.array_equal(current.values, result.weights.values):
            raise PopulationError(
                f"Node {node.id!r} returned a Frame and weights with different values."
            )
        return frame
    if current is not None and current.kind is not old.kind:
        raise PopulationError(
            f"Node {node.id!r} returned an unexpected intermediate weight kind "
            f"{current.kind.value!r}."
        )
    return _replace_weights(frame, transition.entity, result.weights)


def _apply_weight_update(
    population: Population, frame: Frame, node: Node, result: KernelResult
) -> Frame:
    """Replace an entity's weight values without moving their kind.

    The kind is checked three ways — incumbent, declaration and returned
    weights must all be the same one — and the kernel's ordered-axis
    binding is recomputed against the incumbent axis these values are
    about to be applied to. A cached hit re-enters this function with the
    restored weights and receipt, so replay is checked by the same code
    rather than a parallel rule (amendment 26).
    """

    update = node.weights
    assert isinstance(update, WeightUpdate)
    if result.weights is None:
        raise PopulationError(
            f"Node {node.id!r} declares a weight update but returned no weights."
        )
    if update.entity not in population.frame.weighted_entities:
        raise PopulationError(
            f"Node {node.id!r} cannot update inherited weights for "
            f"{update.entity!r}; explicit weights are required."
        )
    old = population.frame.weights_for(update.entity)
    declared_kind = WeightKind(update.kind)
    if old.kind is not declared_kind:
        raise PopulationError(
            f"Node {node.id!r} declares a same-kind weight update to "
            f"{update.kind!r}, but the incumbent weights are "
            f"{old.kind.value!r}; a change of kind is a WeightTransition."
        )
    if result.weights.kind is not declared_kind:
        raise PopulationError(
            f"Node {node.id!r} declared {update.kind!r} weights but the kernel "
            f"returned {result.weights.kind.value!r}."
        )

    id_column = population.frame.schema.entity_id_column(update.entity)
    axis = population.frame.table(update.entity)[id_column].tolist()
    if len(result.weights.values) != len(axis):
        raise PopulationError(
            f"Node {node.id!r} returned {len(result.weights.values)} weights for "
            f"an incumbent {update.entity!r} axis of {len(axis)} rows."
        )
    declared_axis = result.receipt.get("weight_update")
    if not isinstance(declared_axis, Mapping):
        raise PopulationError(
            f"Node {node.id!r} weight update requires receipt['weight_update']; "
            "positional weights without their ordered axis are unverifiable."
        )
    expected = weight_update_receipt(axis)
    if dict(declared_axis) != expected:
        raise PopulationError(
            f"Node {node.id!r} bound its replacement weights to a different "
            f"{update.entity!r} axis than the incumbent population carries."
        )

    return _replace_weights(frame, update.entity, result.weights)


def _replace_weights(frame: Frame, entity: str, replacement: Weights) -> Frame:
    return frame.replace_tables(weights={entity: replacement})


def _assert_no_ordinary_structural_outputs(population: Population, node: Node) -> None:
    if node.structural is not StructuralDelta.NONE:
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
            raise PopulationError(
                f"Node {node.id!r} cannot own structural column "
                f"{owned.entity}.{owned.column}."
            )


def _assert_carried_weights(
    before: Frame,
    after: Frame,
    node: Node,
    *,
    transitioning: str | None = None,
) -> None:
    """Protect explicit weight topology and retained values outside a transition."""

    excluded = set() if transitioning is None else {transitioning}
    before_entities = set(before.weighted_entities) - excluded
    after_entities = set(after.weighted_entities) - excluded
    if before_entities != after_entities:
        raise PopulationError(
            f"Node {node.id!r} changed explicit weighted entities without a "
            f"WeightTransition: {sorted(before_entities)} -> {sorted(after_entities)}."
        )
    for entity in sorted(before_entities):
        old = before.weights_for(entity)
        new = after.weights_for(entity)
        if old.kind is not new.kind:
            raise PopulationError(
                f"Node {node.id!r} changed weight kind for {entity!r} without "
                "declaring a WeightTransition."
            )
        id_column = before.schema.entity_id_column(entity)
        before_ids = pd.Index(before.table(entity)[id_column])
        after_ids = pd.Index(after.table(entity)[id_column])
        retained = (
            after_ids if node.structural is StructuralDelta.FILTER else before_ids
        )
        before_positions = before_ids.get_indexer(retained)
        after_positions = after_ids.get_indexer(retained)
        if (before_positions < 0).any() or (after_positions < 0).any():
            raise PopulationError(
                f"Node {node.id!r} could not align carried weights for {entity!r}."
            )
        before_values = np.ascontiguousarray(old.values[before_positions])
        after_values = np.ascontiguousarray(new.values[after_positions])
        if (
            before_values.dtype != after_values.dtype
            or before_values.shape != after_values.shape
            or before_values.tobytes() != after_values.tobytes()
        ):
            raise PopulationError(
                f"Node {node.id!r} changed carried weights for {entity!r} without "
                "declaring a WeightTransition."
            )


def _carry_design_weights(
    population: Population,
    frame: Frame,
    node: Node,
    result: KernelResult,
) -> dict[str, np.ndarray]:
    """Align original design weights to the new version by stable entity id."""

    carried: dict[str, np.ndarray] = {}
    for entity, old_anchor in population.design_weights.items():
        id_column = frame.schema.entity_id_column(entity)
        before_ids = pd.Index(population.frame.table(entity)[id_column])
        after_ids = pd.Index(frame.table(entity)[id_column])
        before_positions = before_ids.get_indexer(after_ids)
        if node.structural is StructuralDelta.EXPAND and result.frame is None:
            if not isinstance(result.expand, Mapping):
                raise PopulationError(
                    f"EXPAND node {node.id!r} has no design lineage for {entity!r}."
                )
            lineage = result.expand.get(entity)
            if not isinstance(lineage, pd.Series):
                raise PopulationError(
                    f"EXPAND node {node.id!r} has no design lineage for {entity!r}."
                )
            introduced = before_positions < 0
            if introduced.any():
                sources = lineage.reindex(after_ids[introduced])
                source_is_null = sources.isna().to_numpy(dtype=np.bool_, copy=False)
                introduced_positions = np.flatnonzero(introduced)
                copied_positions = introduced_positions[~source_is_null]
                before_positions[copied_positions] = before_ids.get_indexer(
                    sources.iloc[np.flatnonzero(~source_is_null)].to_numpy(copy=False)
                )
        values = np.empty(len(after_ids), dtype=np.float64)
        retained = before_positions >= 0
        values[retained] = old_anchor[before_positions[retained]]
        if not retained.all():
            if node.structural is not StructuralDelta.EXPAND:
                raise PopulationError(
                    f"Node {node.id!r} introduced {entity!r} ids outside EXPAND."
                )
            try:
                current = frame.weights_for(entity)
            except ValueError as error:
                raise PopulationError(
                    f"EXPAND node {node.id!r} has no design anchor for new "
                    f"{entity!r} ids."
                ) from error
            if current.kind is not WeightKind.DESIGN:
                raise PopulationError(
                    f"EXPAND node {node.id!r} cannot anchor new {entity!r} ids "
                    f"from {current.kind.value!r} weights; explicit design weights "
                    "are required."
                )
            values[~retained] = current.values[~retained]
        carried[entity] = values
    return carried


def _append_frame_mass_log(
    before: Frame,
    frame: Frame,
    node: Node,
    result: KernelResult,
) -> Frame:
    """Append transform-authored ``Frame.mass_log`` records from a receipt.

    Graph mass accounting remains executor-authored in ``Population``'s
    ledger.  This separate append preserves legacy Frame content identity for
    stages whose public Frame contract records a justified mass change or an
    explicit conservation check.
    """

    raw_records = result.receipt.get("frame_mass_log_append", ())
    if raw_records is None or raw_records == () or raw_records == []:
        return frame
    if not isinstance(raw_records, list | tuple):
        raise PopulationError(
            f"Node {node.id!r} receipt['frame_mass_log_append'] must be a list."
        )
    records: list[MassChangeRecord] = []
    for index, raw in enumerate(raw_records):
        if not isinstance(raw, Mapping):
            raise PopulationError(
                f"Node {node.id!r} frame mass record {index} is not a mapping."
            )
        expected = {
            "entity",
            "old_total",
            "new_total",
            "declared_factor",
            "reason",
        }
        if set(raw) != expected:
            raise PopulationError(
                f"Node {node.id!r} frame mass record {index} fields are "
                f"{sorted(raw)}, not {sorted(expected)}."
            )
        entity = raw["entity"]
        reason = raw["reason"]
        factor = raw["declared_factor"]
        if not isinstance(entity, str) or entity not in frame.weighted_entities:
            raise PopulationError(
                f"Node {node.id!r} frame mass record {index} names unknown "
                f"weighted entity {entity!r}."
            )
        if not isinstance(reason, str) or not reason.strip():
            raise PopulationError(
                f"Node {node.id!r} frame mass record {index} needs a reason."
            )
        if factor is not None and (
            isinstance(factor, bool) or not isinstance(factor, int | float)
        ):
            raise PopulationError(
                f"Node {node.id!r} frame mass record {index} has invalid factor."
            )
        numeric: list[float] = []
        for field_name in ("old_total", "new_total"):
            value = raw[field_name]
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise PopulationError(
                    f"Node {node.id!r} frame mass record {index}.{field_name} must "
                    "be numeric."
                )
            converted = float(value)
            if not np.isfinite(converted):
                raise PopulationError(
                    f"Node {node.id!r} frame mass record "
                    f"{index}.{field_name} is not finite."
                )
            numeric.append(converted)
        records.append(
            MassChangeRecord(
                entity=entity,
                old_total=numeric[0],
                new_total=numeric[1],
                declared_factor=None if factor is None else float(factor),
                reason=reason,
            )
        )

    # The legacy records describe the stage boundary, not arbitrary numbers.
    first = records[0]
    last = records[-1]
    before_total = before.weights_for(first.entity).total
    after_total = frame.weights_for(last.entity).total
    if not np.isclose(first.old_total, before_total, rtol=_MASS_RTOL, atol=0.0):
        raise PopulationError(
            f"Node {node.id!r} frame mass log starts at {first.old_total!r}; "
            f"the incumbent {first.entity!r} total is {before_total!r}."
        )
    if not np.isclose(last.new_total, after_total, rtol=_MASS_RTOL, atol=0.0):
        raise PopulationError(
            f"Node {node.id!r} frame mass log ends at {last.new_total!r}; "
            f"the resulting {last.entity!r} total is {after_total!r}."
        )
    return frame.replace_tables(mass_log=(*frame.mass_log, *records))


def _design_cap(node: Node) -> tuple[str, float] | None:
    transition = node.weights
    if transition is None or transition.to_kind != WeightKind.CALIBRATED.value:
        return None
    raw_cap = node.params.get("max_weight_ratio")
    if raw_cap is None:
        return None
    if (
        isinstance(raw_cap, bool)
        or not isinstance(raw_cap, int | float)
        or not np.isfinite(float(raw_cap))
        or float(raw_cap) <= 0
    ):
        raise PopulationError(
            f"Node {node.id!r} max_weight_ratio must be finite and positive."
        )
    if node.params.get("weight_anchor") != WeightKind.DESIGN.value:
        raise PopulationError(
            f"Node {node.id!r} max_weight_ratio must declare weight_anchor='design'."
        )
    return transition.entity, float(raw_cap)


def _weight_ratios(values: np.ndarray, design: np.ndarray) -> np.ndarray:
    ratios = np.empty(len(values), dtype=np.float64)
    positive_anchor = design > 0
    ratios[positive_anchor] = values[positive_anchor] / design[positive_anchor]
    zero_values = values[~positive_anchor] == 0
    ratios[~positive_anchor] = np.where(zero_values, 0.0, np.inf)
    return ratios


def _assert_design_weight_cap(
    frame: Frame,
    design_weights: Mapping[str, np.ndarray],
    node: Node,
) -> None:
    cap_spec = _design_cap(node)
    if cap_spec is None:
        return
    entity, cap = cap_spec
    try:
        design = design_weights[entity]
    except KeyError as error:
        raise PopulationError(
            f"Node {node.id!r} has no original design-weight anchor for {entity!r}."
        ) from error
    current = frame.weights_for(entity).values
    limits = design * cap
    positive_limits = limits > 0
    limits[positive_limits] = np.nextafter(limits[positive_limits], np.inf)
    violations = current > limits
    if violations.any():
        position = int(np.flatnonzero(violations)[0])
        id_column = frame.schema.entity_id_column(entity)
        entity_id = frame.table(entity)[id_column].iloc[position]
        raise PopulationError(
            f"Node {node.id!r} calibrated weight for {entity}.{entity_id!r} is "
            f"{current[position]!r}, above {cap!r} * original design weight "
            f"{design[position]!r}."
        )


def weight_cap_receipt(population: Population, node: Node) -> Mapping[str, object]:
    """Return executor-authored receipt fields for a validated design cap."""

    cap_spec = _design_cap(node)
    if cap_spec is None:
        return MappingProxyType({})
    entity, cap = cap_spec
    try:
        design = population.design_weights[entity]
    except KeyError as error:  # defended by patch(), useful for direct callers
        raise PopulationError(
            f"Node {node.id!r} has no original design-weight anchor for {entity!r}."
        ) from error
    current = population.frame.weights_for(entity).values
    realized = float(_weight_ratios(current, design).max())
    return MappingProxyType(
        {
            "weight_anchor": WeightKind.DESIGN.value,
            "max_weight_ratio": cap,
            "realized_max_weight_ratio": realized,
        }
    )


def _mass_policy(node: Node) -> str:
    if node.weights is None:
        return node.mass
    if node.structural is not StructuralDelta.NONE and node.mass != node.weights.mass:
        raise PopulationError(
            f"Node {node.id!r} has conflicting structural/weight mass policies "
            f"{node.mass!r} and {node.weights.mass!r}."
        )
    return node.weights.mass


def _mass_record(
    before: Frame,
    after: Frame,
    node: Node,
    result: KernelResult,
    policy: str,
    *,
    mass_partition: tuple[str, str] | None = None,
) -> MassRecord:
    if policy not in MASS_POLICIES:
        raise PopulationError(f"Node {node.id!r} has unknown mass policy {policy!r}.")
    before_mass = before.stratum_mass()
    after_mass = after.stratum_mass()
    before_pairs = tuple((key, float(value)) for key, value in before_mass.items())
    after_pairs = tuple((key, float(value)) for key, value in after_mass.items())
    before_total = float(before_mass.sum())
    after_total = float(after_mass.sum())
    before_partition: tuple[tuple[object, tuple[tuple[object, float], ...]], ...] = ()
    after_partition: tuple[tuple[object, tuple[tuple[object, float], ...]], ...] = ()
    if mass_partition is not None:
        before_partition = _mass_by_partition(before, mass_partition, node.id)
        after_partition = _mass_by_partition(after, mass_partition, node.id)
    if policy == "conserve":
        if mass_partition is not None:
            _assert_partition_mass_mapping(
                before_partition,
                after_partition,
                label=f"Node {node.id!r} mass='conserve'",
            )
        _assert_mass_mapping(
            dict(before_pairs),
            dict(after_pairs),
            label=f"Node {node.id!r} mass='conserve'",
            missing_as_zero=True,
        )

    receipt_mass = result.receipt.get("mass")
    if receipt_mass is not None:
        _validate_mass_receipt(
            receipt_mass,
            policy=policy,
            before_total=before_total,
            after_total=after_total,
            before=dict(before_pairs),
            after=dict(after_pairs),
            node_id=node.id,
            mass_partition=mass_partition,
            before_partition=before_partition,
            after_partition=after_partition,
        )
    elif policy == "declared":
        raise PopulationError(
            f"Node {node.id!r} mass='declared' requires receipt['mass']."
        )

    return MassRecord(
        node_id=node.id,
        operation=(
            node.structural.value
            if node.structural is not StructuralDelta.NONE
            else "weights"
        ),
        policy=policy,
        before_total=before_total,
        after_total=after_total,
        before_by_stratum=before_pairs,
        after_by_stratum=after_pairs,
        entity=(
            node.weights.entity
            if node.weights is not None
            else _expand_weight_entity(node)
            if node.structural is StructuralDelta.EXPAND
            and "expand_weight_entity" in node.params
            else None
        ),
        partition_entity=(None if mass_partition is None else mass_partition[0]),
        partition_column=(None if mass_partition is None else mass_partition[1]),
        before_by_partition_stratum=before_partition,
        after_by_partition_stratum=after_partition,
    )


def _partition_values_on_person(
    frame: Frame,
    mass_partition: tuple[str, str],
    node_id: str,
) -> pd.Series:
    entity, column = mass_partition
    if entity not in frame.entities:
        raise PopulationError(
            f"Node {node_id!r} mass partition names unknown entity {entity!r}."
        )
    table = frame.table(entity)
    if column not in table:
        raise PopulationError(
            f"Node {node_id!r} mass partition column {entity}.{column} is "
            "missing at run time."
        )
    person = frame.schema.person_entity
    if entity == person:
        return table[column].reset_index(drop=True)
    if entity not in frame.schema.group_entities:
        raise PopulationError(
            f"Node {node_id!r} cannot broadcast mass partition entity {entity!r} "
            "to persons."
        )
    id_column = frame.schema.entity_id_column(entity)
    membership = frame.schema.membership_column(entity)
    positions = pd.Index(table[id_column]).get_indexer(
        frame.table(person)[membership].to_numpy(copy=False)
    )
    if (positions < 0).any():  # defended by Frame linkage validation
        raise PopulationError(
            f"Node {node_id!r} cannot align mass partition {entity}.{column} "
            "to person memberships."
        )
    return table[column].iloc[positions].reset_index(drop=True)


def _mass_by_partition(
    frame: Frame,
    mass_partition: tuple[str, str],
    node_id: str,
) -> tuple[tuple[object, tuple[tuple[object, float], ...]], ...]:
    partition = _partition_values_on_person(frame, mass_partition, node_id)
    person = frame.schema.person_entity
    weights = frame.resolve_weights(person).values
    strata = frame.strata.reset_index(drop=True)
    valid = partition.notna().to_numpy(dtype=np.bool_, copy=False)
    if not valid.any():
        return ()
    grouped = (
        pd.DataFrame(
            {
                "_partition": partition.loc[valid].reset_index(drop=True),
                "_stratum": strata.loc[valid].reset_index(drop=True),
                "_mass": weights[valid],
            }
        )
        .groupby(["_partition", "_stratum"], observed=True, sort=False)["_mass"]
        .sum()
    )
    nested: dict[object, dict[object, float]] = {}
    for (partition_value, stratum), mass in grouped.items():
        nested.setdefault(partition_value, {})[stratum] = float(mass)
    return tuple(
        (
            partition_value,
            tuple(
                sorted(
                    strata_mass.items(),
                    key=lambda item: _receipt_key(item[0]),
                )
            ),
        )
        for partition_value, strata_mass in sorted(
            nested.items(), key=lambda item: _receipt_key(item[0])
        )
    )


def _validate_mass_receipt(
    raw: object,
    *,
    policy: str,
    before_total: float,
    after_total: float,
    before: Mapping[object, float],
    after: Mapping[object, float],
    node_id: str,
    mass_partition: tuple[str, str] | None,
    before_partition: tuple[tuple[object, tuple[tuple[object, float], ...]], ...],
    after_partition: tuple[tuple[object, tuple[tuple[object, float], ...]], ...],
) -> None:
    if not isinstance(raw, Mapping):
        raise PopulationError(f"Node {node_id!r} receipt['mass'] must be a mapping.")
    if raw.get("policy") != policy:
        raise PopulationError(
            f"Node {node_id!r} mass receipt policy {raw.get('policy')!r} does not "
            f"match {policy!r}."
        )
    _assert_close(raw.get("before"), before_total, f"Node {node_id!r} mass.before")
    _assert_close(raw.get("after"), after_total, f"Node {node_id!r} mass.after")
    _assert_receipt_mapping(
        raw.get("stratum_before"), before, f"Node {node_id!r} mass.stratum_before"
    )
    _assert_receipt_mapping(
        raw.get("stratum_after"), after, f"Node {node_id!r} mass.stratum_after"
    )
    if mass_partition is None and "partition" in raw:
        raise PopulationError(
            f"Node {node_id!r} mass.partition is present but the graph "
            "declares no mass partition."
        )
    if mass_partition is not None and "partition" in raw:
        _validate_partition_mass_receipt(
            raw["partition"],
            mass_partition=mass_partition,
            before=before_partition,
            after=after_partition,
            node_id=node_id,
        )


def _validate_partition_mass_receipt(
    raw: object,
    *,
    mass_partition: tuple[str, str],
    before: tuple[tuple[object, tuple[tuple[object, float], ...]], ...],
    after: tuple[tuple[object, tuple[tuple[object, float], ...]], ...],
    node_id: str,
) -> None:
    if not isinstance(raw, Mapping) or set(raw) != {
        "entity",
        "column",
        "stratum_before",
        "stratum_after",
    }:
        raise PopulationError(
            f"Node {node_id!r} mass.partition must contain entity, column, "
            "stratum_before, and stratum_after."
        )
    entity, column = mass_partition
    if raw.get("entity") != entity or raw.get("column") != column:
        raise PopulationError(
            f"Node {node_id!r} mass.partition names "
            f"{raw.get('entity')}.{raw.get('column')}; expected {entity}.{column}."
        )
    _assert_partition_receipt_mapping(
        raw.get("stratum_before"),
        before,
        label=f"Node {node_id!r} mass.partition.stratum_before",
    )
    _assert_partition_receipt_mapping(
        raw.get("stratum_after"),
        after,
        label=f"Node {node_id!r} mass.partition.stratum_after",
    )


def _assert_partition_receipt_mapping(
    observed: object,
    expected: tuple[tuple[object, tuple[tuple[object, float], ...]], ...],
    *,
    label: str,
) -> None:
    if not isinstance(observed, Mapping):
        raise PopulationError(f"{label} must be a mapping.")
    converted = _partition_receipt_mapping(expected)
    if set(observed) != set(converted):
        raise PopulationError(
            f"{label} changed partitions: expected {list(converted)}, "
            f"got {list(observed)}."
        )
    for partition, strata in converted.items():
        _assert_receipt_mapping(
            observed[partition], strata, f"{label} partition {partition!r}"
        )


def _assert_partition_mass_mapping(
    expected: tuple[tuple[object, tuple[tuple[object, float], ...]], ...],
    observed: tuple[tuple[object, tuple[tuple[object, float], ...]], ...],
    *,
    label: str,
) -> None:
    before = {partition: dict(strata) for partition, strata in expected}
    after = {partition: dict(strata) for partition, strata in observed}
    partitions = sorted(set(before) | set(after), key=_receipt_key)
    for partition in partitions:
        _assert_mass_mapping(
            before.get(partition, {}),
            after.get(partition, {}),
            label=f"{label} partition {_receipt_key(partition)!r}",
            missing_as_zero=True,
        )


def _assert_close(observed: object, expected: float, label: str) -> None:
    if isinstance(observed, bool) or not isinstance(observed, int | float):
        raise PopulationError(f"{label} must be numeric.")
    if not np.isclose(float(observed), expected, rtol=_MASS_RTOL, atol=0.0):
        raise PopulationError(
            f"{label} is {observed!r}; computed value is {expected!r}."
        )


def _assert_receipt_mapping(
    observed: object, expected: Mapping[object, float], label: str
) -> None:
    if not isinstance(observed, Mapping):
        raise PopulationError(f"{label} must be a mapping.")
    expected_json = _receipt_mass_mapping(expected, label=label)
    observed_json = _receipt_mass_mapping(observed, label=label)
    _assert_mass_mapping(expected_json, observed_json, label=label)


def _receipt_mass_mapping(
    values: Mapping[object, object], *, label: str
) -> dict[str, float]:
    """Normalize a mass mapping to its stable JSON-object-key representation."""

    result: dict[str, float] = {}
    for raw_key, value in values.items():
        key = _receipt_key(raw_key)
        if key in result:
            raise PopulationError(f"{label} has colliding JSON key {key!r}.")
        result[key] = float(value)
    return result


def _assert_mass_mapping(
    expected: Mapping[object, float],
    observed: Mapping[object, float],
    *,
    label: str,
    missing_as_zero: bool = False,
) -> None:
    expected_keys = set(expected)
    observed_keys = set(observed)
    if not missing_as_zero and expected_keys != observed_keys:
        raise PopulationError(
            f"{label} changed strata: expected {list(expected)}, got {list(observed)}."
        )
    strata = (
        sorted(expected_keys | observed_keys, key=_receipt_key)
        if missing_as_zero
        else expected
    )
    for stratum in strata:
        expected_mass = expected.get(stratum, 0.0)
        observed_mass = observed.get(stratum, 0.0)
        if not np.isclose(expected_mass, observed_mass, rtol=_MASS_RTOL, atol=0.0):
            raise PopulationError(
                f"{label} changed stratum {stratum!r}: {expected_mass!r} -> "
                f"{observed_mass!r}."
            )


def _empty_column(length: int, token: str, owned_mask: np.ndarray) -> pd.Series:
    dtype = dtype_for_token(token)
    if token in {"boolean", "Int64", "string"}:
        return pd.Series(pd.array([pd.NA] * length, dtype=dtype))
    if token in {"float32", "float64"}:
        return pd.Series(np.full(length, np.nan, dtype=dtype))
    if not owned_mask.all():
        raise PopulationError(
            f"A new masked {token!r} column cannot be null outside its owned rows; "
            "use a nullable declaration dtype or own every row."
        )
    # No unowned position observes this temporary value; the incoming full-row
    # result replaces every element before the Frame is rebuilt.
    return pd.Series(np.zeros(length, dtype=dtype))


def _object_storage_values(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ContentStore's ``object-scalars-v1`` offsets and bytes of an array.

    An object array holds PyObject pointers, so ``tobytes()`` on one
    serializes addresses: equal content re-materialized in a second array
    hashes differently, and a comparison across a store round trip or a
    rebuilt frame can never agree.  Each leaf therefore contributes the
    ContentStore's own object-scalar body, and ``offsets[i + 1]`` is where
    leaf ``i``'s body ends.  Reusing that encoder is what keeps a column equal
    to its own persisted-and-reloaded self: it is the store's definition of an
    object leaf's bytes, and its tags keep ``1``, ``1.0``, ``True``, ``"1"``
    and ``b"1"`` distinct.  (The executor's kernel-context digest keeps a
    separate leaf vocabulary in ``executor._update_scalar``, with a
    ``repr()`` fallback; storage hashing deliberately does not share it.)
    Every body carries a tag, so a body is never empty.  A column of strings
    alone gets the same arrays from ``text_buffers.tagged_string_buffers``
    without a loop per value, so equal stored bytes mean equal parts however
    they were built.

    What it deliberately does not keep distinct is a NumPy integer or float
    scalar from its Python counterpart: the encoder normalizes ``np.int32(1)``
    to ``1`` and ``np.float32(1.0)`` to ``1.0`` because the store's decoder
    hands back the Python form, so a leaf-type-only difference inside an
    object column is not a storage change.  Refusing it would mean a column
    could never equal its own persisted-and-reloaded self, which is the defect
    being fixed.  ``np.timedelta64`` and ``np.datetime64`` leaves are refused
    outright: timedelta64 is a signedinteger subclass at runtime, and encoding
    it as an integer would drop the unit and collide with a plain int.
    """

    try:
        return _encode_object_values(values)
    except (TypeError, UnicodeEncodeError) as error:
        # Both ways that encoder declines a leaf: TypeError for a type
        # outside its vocabulary, UnicodeEncodeError for a str that is not
        # encodable (a lone surrogate).  Fail closed rather than repr() an
        # unvetted leaf: a repr is neither guaranteed injective nor
        # guaranteed stable across reconstructions, and calling it can
        # itself raise.
        raise PopulationError(f"storage-object-leaf: {error}") from error


def _storage_parts(series: pd.Series, selected: np.ndarray) -> tuple[bytes, ...]:
    """The bytes ``storage_equal`` compares for the ``selected`` rows.

    A masked column gives its values and its mask as they lie in memory.  A
    text column gives the offsets, bytes and null mask of
    ``text_buffers.column_text_buffers``, which encodes each value's text.  Any other object column gives the
    same three: the store's ``object-scalars-v1`` offsets and bytes, built one
    value at a time, and its null mask.  Any other column gives its values and
    its null mask.
    """

    array = series.array
    data = getattr(array, "_data", None)
    mask = getattr(array, "_mask", None)
    if isinstance(data, np.ndarray) and isinstance(mask, np.ndarray):
        values = np.ascontiguousarray(data[selected]).tobytes()
        bitmap = np.ascontiguousarray(mask[selected]).tobytes()
        return values, bitmap
    chosen = series if selected.all() else series[selected]
    buffers = column_text_buffers(chosen, as_written=False)
    if isinstance(chosen.dtype, pd.StringDtype):
        offsets, payload, nulls = buffers
        return offsets.tobytes(), payload.tobytes(), nulls.tobytes()
    nulls = np.ascontiguousarray(chosen.isna().to_numpy(dtype=np.bool_, copy=False))
    if buffers is not None:  # an object column of strings alone
        offsets, payload = buffers
        return offsets.tobytes(), payload.tobytes(), nulls.tobytes()
    values = chosen.to_numpy(copy=False)
    if values.dtype == object:
        offsets, payload = _object_storage_values(values)
        return offsets.tobytes(), payload.tobytes(), nulls.tobytes()
    return np.ascontiguousarray(values).tobytes(), nulls.tobytes()
