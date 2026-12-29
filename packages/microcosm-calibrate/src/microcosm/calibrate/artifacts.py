"""Portable ordered calibration problems and solutions, without pickles.

The authoritative numerical input is CSR plus aligned target and entity axes.
Country adapters supply declarative row metadata and identity bindings. Python
measure closures are not serialized: ``to_target_set`` can reconstruct exact
compiled contributions, checking the consuming Frame's ordered entity IDs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from numbers import Integral
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from scipy import sparse

from microcosm.frame import Frame, WeightKind, Weights
from microcosm.graph import ArtifactType
from microcosm.graph.canonical import canonical_json

from .matrix import CalibrationProblem, SkippedTarget
from .target import Target, TargetSet

PROBLEM_TYPE = ArtifactType("microcosm.calibrate.ordered-problem", 1)
SOLUTION_TYPE = ArtifactType("microcosm.calibrate.ordered-solution", 1)
RESULT_TYPE = ArtifactType("microcosm.calibrate.calibration-result", 1)


def _ids(values: Sequence[int | str]) -> tuple[int | str, ...]:
    if isinstance(values, str | bytes):
        raise ValueError("Entity axis must be a sequence of IDs.")
    result = []
    for value in values:
        if isinstance(value, Integral) and not isinstance(value, bool):
            result.append(int(value))
        elif isinstance(value, str) and value:
            result.append(value)
        else:
            raise ValueError("Entity IDs must be integers or nonempty strings.")
    if not result or len(set(result)) != len(result):
        raise ValueError("Entity IDs must be nonempty and unique.")
    return tuple(result)


def _sha(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("A problem binding must be a lowercase SHA-256 digest.")
    return value


def _freeze(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _pack(metadata: Mapping, arrays: Mapping[str, np.ndarray]) -> bytes:
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        members = {
            **arrays,
            "metadata": np.frombuffer(canonical_json(metadata), dtype=np.uint8),
        }
        for name, array in sorted(members.items()):
            stream = BytesIO()
            np.lib.format.write_array(stream, np.asarray(array), allow_pickle=False)
            info = ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, stream.getvalue())
    return output.getvalue()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate calibration metadata key.")
        result[key] = value
    return result


def _unpack(payload: bytes, *, schema: str, members: set[str]) -> tuple[dict, dict]:
    if type(payload) is not bytes:
        raise TypeError("Calibration artifacts require immutable bytes.")
    try:
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)) or set(
                archive.files
            ) != members | {"metadata"}:
                raise ValueError("Calibration artifact members differ from its schema.")
            raw = archive["metadata"]
            if raw.dtype != np.uint8 or raw.ndim != 1:
                raise ValueError("Calibration artifact metadata must be UTF-8 bytes.")
            metadata = json.loads(raw.tobytes(), object_pairs_hook=_unique)
            if (
                canonical_json(metadata) != raw.tobytes()
                or metadata.get("schema") != schema
            ):
                raise ValueError(
                    "Calibration artifact schema/canonical metadata differs."
                )
            arrays = {key: _freeze(archive[key]) for key in members}
        return metadata, arrays
    except (OSError, KeyError, TypeError, UnicodeError) as error:
        raise ValueError("Malformed calibration artifact.") from error


def _target(target: Target) -> dict[str, object]:
    return {
        "name": target.name,
        "entity": target.entity,
        "value": target.value,
        "period": target.period,
        "source": target.source,
        "tolerance": target.tolerance,
        "metadata": dict(target.metadata),
        "measure": target.measure if isinstance(target.measure, str) else None,
        "filter": target.filter if isinstance(target.filter, str) else None,
        "compiled_measure": callable(target.measure),
        "compiled_filter": callable(target.filter),
    }


def _read_target(raw: Mapping) -> Target:
    expected = {
        "name",
        "entity",
        "value",
        "period",
        "source",
        "tolerance",
        "metadata",
        "measure",
        "filter",
        "compiled_measure",
        "compiled_filter",
    }
    if not isinstance(raw, Mapping) or set(raw) != expected:
        raise ValueError("Malformed calibration target descriptor.")
    if (
        type(raw["compiled_measure"]) is not bool
        or type(raw["compiled_filter"]) is not bool
    ):
        raise ValueError("Malformed compiled target flags.")
    if raw["compiled_measure"] != (raw["measure"] is None):
        raise ValueError("Target measure descriptor is inconsistent.")
    if raw["compiled_filter"] and raw["filter"] is not None:
        raise ValueError("Target filter descriptor is inconsistent.")
    return Target(
        **{
            key: raw[key]
            for key in (
                "name",
                "entity",
                "value",
                "period",
                "source",
                "tolerance",
                "metadata",
            )
        },
        measure=raw["measure"] or "__compiled_contribution__",
        filter=raw["filter"],
    )


def _axis_array(entity_ids: tuple[int | str, ...]) -> np.ndarray:
    """The entity axis as one array every compiled row compares against.

    Rebuilding the axis as a Python tuple from the frame on every row is
    quadratic in practice: 22,053 local rows over a 1.6 million-household
    pool is ~3.5e10 scalar conversions (the first K=25 UK dense build,
    2026-10-05). One shared array and a vectorised comparison keep the guard.
    """

    if all(isinstance(value, Integral) for value in entity_ids):
        return np.asarray(entity_ids, dtype=np.int64)
    return np.asarray(entity_ids, dtype=object)


@dataclass(frozen=True)
class _CompiledRow:
    """One stored row of a problem's rows, bound to its ordered entity axis.

    Every row of one problem shares one canonical copy of the rows (sorted
    columns, no repeated column) and one axis array; ``row`` is this target's
    row in them. Compiling reads the row's stored entries
    (:meth:`sparse_entries`), so no full-length row is built and the frame's
    entity ids are compared with the axis once per compile, not once per row.
    """

    entity: str
    entity_ids: tuple[int | str, ...]
    rows: sparse.csr_array
    row: int
    axis: np.ndarray | None = field(default=None, compare=False, hash=False, repr=False)

    def _check_axis(self, frame: Frame) -> np.ndarray:
        column = frame.schema.entity_id_column(self.entity)
        actual = frame.table(self.entity)[column].to_numpy()
        axis = _axis_array(self.entity_ids) if self.axis is None else self.axis
        if actual.shape != axis.shape or not np.array_equal(actual, axis):
            raise ValueError(
                "Compiled contribution requires its exact ordered entity axis."
            )
        return axis

    def _entries(self) -> tuple[np.ndarray, np.ndarray]:
        start = int(self.rows.indptr[self.row])
        stop = int(self.rows.indptr[self.row + 1])
        return (
            self.rows.indices[start:stop].astype(np.int64, copy=False),
            self.rows.data[start:stop].astype(np.float64, copy=False),
        )

    def sparse_entries(
        self, frame: Frame, checked_axes: dict[int, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The row's column indices (``int64``) and values (``float64``).

        Unless ``checked_axes`` already holds this row's axis, the frame's
        entity ids are compared with it first, and the axis is recorded there,
        so the rows of one problem compiled in one call compare them once.
        The entries are those stored, stored zeros included.

        Raises:
            ValueError: If the frame's entity ids are not the axis, in order.
        """
        if self.axis is None:
            self._check_axis(frame)
        elif id(self.axis) not in checked_axes:
            self._check_axis(frame)
            # Holding the array keeps its id from naming another one.
            checked_axes[id(self.axis)] = self.axis
        return self._entries()

    def __call__(self, frame: Frame) -> np.ndarray:
        self._check_axis(frame)
        # The full-length row, for a caller that evaluates one stored row on
        # its own, and for build_constraint_matrix when the row's target has a
        # filter or another entity; otherwise it reads sparse_entries.
        indices, data = self._entries()
        row = np.zeros(len(self.entity_ids), dtype=np.float64)
        # Added to zeros, as SciPy densifies: a stored -0.0 comes out as 0.0.
        row[indices] += data
        return row


def _rows_with_repeats_summed_in_order(rows: sparse.csr_array) -> sparse.csr_array:
    """``rows`` with sorted columns and each row's repeated columns summed.

    A row's entries for one column are added from zero in their stored order
    and in ``rows``' own value type, as SciPy's ``toarray`` adds them, so each
    summed row holds the values its full-length row has. SciPy's
    ``sum_duplicates`` sorts without keeping that order, so its sums can
    round differently. Stored zeros stay. A sum that overflows or adds
    infinities of both signs gives what ``toarray`` gives, without a warning.
    """
    n_rows = rows.shape[0]
    n_entries = int(rows.indptr[-1])
    row_of_entry = np.repeat(
        np.arange(n_rows, dtype=np.int64), np.diff(rows.indptr).astype(np.int64)
    )
    columns = rows.indices[:n_entries].astype(np.int64)
    # A stable sort: one row's entries for one column keep their stored order.
    order = np.lexsort((columns, row_of_entry))
    row_of_entry = row_of_entry[order]
    columns = columns[order]
    starts_sum = np.ones(n_entries, dtype=bool)
    starts_sum[1:] = (row_of_entry[1:] != row_of_entry[:-1]) | (
        columns[1:] != columns[:-1]
    )
    summed = np.zeros(int(starts_sum.sum()), dtype=rows.dtype)
    # np.add.at adds each entry in turn, in the sorted order.
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(summed, np.cumsum(starts_sum) - 1, rows.data[:n_entries][order])
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(row_of_entry[starts_sum], minlength=n_rows), out=indptr[1:])
    return sparse.csr_array((summed, columns[starts_sum], indptr), shape=rows.shape)


def compiled_row_targets(
    targets: Sequence[Target],
    matrix: sparse.csr_array | sparse.csr_matrix,
    *,
    entity: str,
    entity_ids: Sequence[int | str],
) -> TargetSet:
    """Targets whose measures are the rows of ``matrix``, on ``entity``.

    Target ``i`` becomes ``target`` on ``entity`` with no filter, measured by
    row ``i`` of ``matrix`` over ``entity_ids``, in that order: the row
    already holds the target's filter and any collapse onto ``entity``. All
    rows share one array of ``entity_ids`` and one canonical copy of the rows:
    ``matrix`` itself as a float64 CSR array, or, if its rows aren't in
    canonical form (sorted columns, no repeated column), a copy with each
    row's repeats summed in their stored order and in ``matrix``'s own value
    type, as SciPy's ``toarray`` adds them, then converted to float64. Stored
    zeros stay; compiling the rows drops them.

    Raises:
        ValueError: If ``matrix`` has a row count other than ``len(targets)``
            or a column count other than ``len(entity_ids)``.
    """
    declared = tuple(targets)
    ids = tuple(entity_ids)
    n_rows, n_columns = matrix.shape
    if n_rows != len(declared):
        raise ValueError(
            f"Stored rows have {n_rows} rows for {len(declared)} targets; "
            "each target needs exactly one row."
        )
    if n_columns != len(ids):
        raise ValueError(
            f"Stored rows have {n_columns} columns for {len(ids)} {entity} ids; "
            "each id needs exactly one column."
        )
    rows = sparse.csr_array(matrix)
    if not rows.has_canonical_format:
        # Summed in the matrix's own value type, then converted, as SciPy
        # densifies a row and the compile converts it.
        rows = _rows_with_repeats_summed_in_order(rows)
    rows = sparse.csr_array(rows, dtype=np.float64)
    axis = _axis_array(ids)
    return TargetSet(
        [
            replace(
                target,
                entity=entity,
                filter=None,
                measure=_CompiledRow(entity, ids, rows, index, axis),
            )
            for index, target in enumerate(declared)
        ]
    )


@dataclass(frozen=True)
class OrderedProblem:
    """An identified numerical problem with explicit ordered entity IDs."""

    problem: CalibrationProblem
    entity_ids: tuple[int | str, ...]
    target_metadata: tuple[Mapping, ...]
    bindings: Mapping
    sha256: str

    def to_target_set(self) -> TargetSet:
        """Use the compiled rows in the public solver without original closures.

        Contributions already include original filters and entity aggregation.
        No raw measure is recomputed; consuming a different row axis refuses.
        """
        return compiled_row_targets(
            self.problem.targets,
            self.problem.matrix,
            entity=self.problem.weight_entity,
            entity_ids=self.entity_ids,
        )


def encode_problem(
    problem: CalibrationProblem,
    *,
    entity_ids: Sequence[int | str],
    target_metadata: Sequence[Mapping] | None = None,
    bindings: Mapping | None = None,
) -> bytes:
    """Encode numerical rows, axes, skipped facts and declarative bindings."""
    ids = _ids(entity_ids)
    if not isinstance(problem, CalibrationProblem):
        raise TypeError("encode_problem requires CalibrationProblem.")
    if len(ids) != problem.n_weights:
        raise ValueError("Problem entity axis differs from the weight columns.")
    matrix = sparse.csr_array(problem.matrix, dtype=np.float64, copy=True)
    rows = (
        tuple({} for _ in problem.targets)
        if target_metadata is None
        else tuple(target_metadata)
    )
    if len(rows) != problem.n_targets or any(
        not isinstance(row, Mapping) for row in rows
    ):
        raise ValueError("Target metadata must match the ordered target axis.")
    metadata = {
        "schema": PROBLEM_TYPE.name + ".v1",
        "shape": list(matrix.shape),
        "entity_ids": ids,
        "weight_entity": problem.weight_entity,
        "weight_kind": problem.initial_weights.kind.value,
        "names": problem.names,
        "targets": [_target(target) for target in problem.targets],
        "skipped": [
            {"target": _target(item.target), "reason": item.reason}
            for item in problem.skipped
        ],
        "target_metadata": rows,
        "bindings": {} if bindings is None else bindings,
    }
    payload = _pack(
        metadata,
        {
            "data": matrix.data.astype("<f8"),
            "indices": matrix.indices.astype("<i8"),
            "indptr": matrix.indptr.astype("<i8"),
            "targets": np.asarray(problem.target_vector, dtype="<f8"),
            "weights": np.asarray(problem.initial_weights.values, dtype="<f8"),
        },
    )
    decode_problem(payload)
    return payload


def decode_problem(payload: bytes) -> OrderedProblem:
    """Decode and validate a portable problem, preserving CSR row order."""
    metadata, arrays = _unpack(
        payload,
        schema=PROBLEM_TYPE.name + ".v1",
        members={"data", "indices", "indptr", "targets", "weights"},
    )
    if set(metadata) != {
        "schema",
        "shape",
        "entity_ids",
        "weight_entity",
        "weight_kind",
        "names",
        "targets",
        "skipped",
        "target_metadata",
        "bindings",
    }:
        raise ValueError("Problem metadata fields differ.")
    ids = _ids(metadata["entity_ids"])
    shape = metadata["shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(n) is not int or n < 0 for n in shape)
    ):
        raise ValueError("Malformed problem shape.")
    if shape[1] != len(ids):
        raise ValueError("Problem entity axis differs from the weight columns.")
    for key, values in arrays.items():
        dtype = np.dtype("<i8" if key in {"indices", "indptr"} else "<f8")
        if values.ndim != 1 or values.dtype != dtype or not np.isfinite(values).all():
            raise ValueError(
                "Problem arrays must be finite, typed one-dimensional arrays."
            )
    data, indices, indptr = (arrays[key] for key in ("data", "indices", "indptr"))
    if (
        len(indptr) != shape[0] + 1
        or indptr[0] != 0
        or indptr[-1] != len(data)
        or len(indices) != len(data)
        or (np.diff(indptr) < 0).any()
        or (indices < 0).any()
        or (indices >= shape[1]).any()
    ):
        raise ValueError("Malformed CSR index arrays.")
    matrix = sparse.csr_array((data, indices, indptr), shape=tuple(shape))
    targets = tuple(_read_target(raw) for raw in metadata["targets"])
    if len({target.key for target in targets}) != len(targets) or tuple(
        metadata["names"]
    ) != tuple(target.row_name for target in targets):
        raise ValueError("Problem target IDs/names must form a unique ordered axis.")
    if arrays["targets"].tolist() != [target.value for target in targets]:
        raise ValueError("Problem target values disagree with their descriptors.")
    skipped = []
    for item in metadata["skipped"]:
        if (
            set(item) != {"target", "reason"}
            or not isinstance(item["reason"], str)
            or not item["reason"]
        ):
            raise ValueError("Malformed skipped-target evidence.")
        skipped.append(SkippedTarget(_read_target(item["target"]), item["reason"]))
    rows = metadata["target_metadata"]
    if (
        len(rows) != len(targets)
        or any(not isinstance(row, dict) for row in rows)
        or not isinstance(metadata["bindings"], dict)
    ):
        raise ValueError("Problem row metadata/bindings differ from their contract.")
    problem = CalibrationProblem(
        matrix,
        arrays["targets"],
        tuple(metadata["names"]),
        Weights(arrays["weights"], WeightKind(metadata["weight_kind"])),
        metadata["weight_entity"],
        targets,
        tuple(skipped),
    )
    return OrderedProblem(
        problem,
        ids,
        tuple(rows),
        metadata["bindings"],
        hashlib.sha256(payload).hexdigest(),
    )


@dataclass(frozen=True)
class OrderedSolution:
    """Aligned calibrated weights bound to an exact problem artifact."""

    weights: np.ndarray
    entity_ids: tuple[int | str, ...]
    problem_sha256: str
    diagnostics: Mapping
    sha256: str


def encode_solution(
    weights: Sequence[float] | np.ndarray,
    *,
    entity_ids: Sequence[int | str],
    problem_sha256: str,
    diagnostics: Mapping | None = None,
) -> bytes:
    """Encode a solution once; later population installation need not solve."""
    ids = _ids(entity_ids)
    payload = _pack(
        {
            "schema": SOLUTION_TYPE.name + ".v1",
            "entity_ids": ids,
            "problem_sha256": _sha(problem_sha256),
            "diagnostics": {} if diagnostics is None else diagnostics,
        },
        {"weights": np.asarray(weights, dtype="<f8")},
    )
    decode_solution(payload)
    return payload


def decode_solution(
    payload: bytes,
    *,
    problem_sha256: str | None = None,
    entity_ids: Sequence[int | str] | None = None,
) -> OrderedSolution:
    """Validate solution axes, finite nonnegative weights and optional binding."""
    metadata, arrays = _unpack(
        payload, schema=SOLUTION_TYPE.name + ".v1", members={"weights"}
    )
    if set(metadata) != {
        "schema",
        "entity_ids",
        "problem_sha256",
        "diagnostics",
    } or not isinstance(metadata["diagnostics"], dict):
        raise ValueError("Solution metadata fields differ.")
    ids = _ids(metadata["entity_ids"])
    digest = _sha(metadata["problem_sha256"])
    weights = arrays["weights"]
    if (
        weights.dtype != np.dtype("<f8")
        or weights.shape != (len(ids),)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError(
            "Solution weights must be finite, nonnegative and match the axis."
        )
    if problem_sha256 is not None and digest != _sha(problem_sha256):
        raise ValueError("Solution belongs to a different problem.")
    if entity_ids is not None and ids != _ids(entity_ids):
        raise ValueError("Solution belongs to a different ordered entity axis.")
    return OrderedSolution(
        weights,
        ids,
        digest,
        metadata["diagnostics"],
        hashlib.sha256(payload).hexdigest(),
    )


def encode_calibration_result(
    result, *, entity_ids: Sequence[int | str], problem_sha256: str
) -> bytes:
    """Persist the complete numerical state needed by dense/search continuation.

    A result is bound to a separately encoded ordered problem. Optimizer state
    is not claimed: continuation rebuilds completed results, never mid-epoch
    training. Grouped solves require a separate constraints-aware protocol.
    """
    ids = _ids(entity_ids)
    if len(ids) != len(result.weights):
        raise ValueError("Calibration result differs from the ordered entity axis.")
    if (
        "grouped_upper_bounds" in result.options
        or "grouped_preserve_zeros" in result.options
    ):
        raise ValueError(
            "Grouped calibration results require their original constraints."
        )
    probabilities = result.gate_open_probabilities
    return _pack(
        {
            "schema": RESULT_TYPE.name + ".v1",
            "entity_ids": ids,
            "problem_sha256": _sha(problem_sha256),
            "l0_lambda": float(result.l0_lambda),
            "n_nonzero": int(result.n_nonzero),
            "target_loss_cap": float(result.target_loss_cap),
            "closing_loss": float(result.final_loss),
            "options": dict(result.options),
            "has_probabilities": probabilities is not None,
        },
        {
            "weights": np.asarray(result.weights, dtype="<f8"),
            "initial_weights": np.asarray(result.initial_weights, dtype="<f8"),
            "loss_trajectory": np.asarray(result.loss_trajectory, dtype="<f8"),
            "target_loss_weights": np.asarray(result.target_loss_weights, dtype="<f8"),
            "target_loss_scales": np.asarray(result.target_loss_scales, dtype="<f8"),
            "probabilities": np.asarray(
                [] if probabilities is None else probabilities, dtype="<f8"
            ),
        },
    )


def decode_calibration_result(payload: bytes, *, frame: Frame, problem: OrderedProblem):
    """Rebuild a completed result with the public, non-optimizing replay seam."""
    from .solve import rebuild_calibration_result

    metadata, arrays = _unpack(
        payload,
        schema=RESULT_TYPE.name + ".v1",
        members={
            "weights",
            "initial_weights",
            "loss_trajectory",
            "target_loss_weights",
            "target_loss_scales",
            "probabilities",
        },
    )
    if set(metadata) != {
        "schema",
        "entity_ids",
        "problem_sha256",
        "l0_lambda",
        "n_nonzero",
        "target_loss_cap",
        "closing_loss",
        "options",
        "has_probabilities",
    }:
        raise ValueError("Calibration result metadata fields differ.")
    if _sha(metadata["problem_sha256"]) != problem.sha256:
        raise ValueError("Calibration result belongs to a different problem.")
    if _ids(metadata["entity_ids"]) != problem.entity_ids:
        raise ValueError("Calibration result differs from its ordered problem axis.")
    entity = problem.problem.weight_entity
    if (
        tuple(frame.table(entity)[frame.schema.entity_id_column(entity)])
        != problem.entity_ids
    ):
        raise ValueError("Calibration result differs from the Frame entity axis.")
    initial = frame.weights_for(entity)
    if (
        initial.kind != problem.problem.initial_weights.kind
        or not np.array_equal(initial.values, problem.problem.initial_weights.values)
        or not np.array_equal(arrays["initial_weights"], initial.values)
    ):
        raise ValueError(
            "Calibration result initial weights differ from the bound pool."
        )
    for values in arrays.values():
        if (
            values.dtype != np.dtype("<f8")
            or values.ndim != 1
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Calibration result arrays must be finite float64 vectors."
            )
    flag = metadata["has_probabilities"]
    if (
        type(flag) is not bool
        or (not flag and len(arrays["probabilities"]))
        or (flag and len(arrays["probabilities"]) != len(problem.entity_ids))
    ):
        raise ValueError(
            "Calibration result probabilities do not match their declaration."
        )
    if problem.problem.skipped:
        raise ValueError("Cannot rebuild a calibration result with skipped targets.")
    return rebuild_calibration_result(
        frame,
        problem.to_target_set(),
        weight_entity=entity,
        weights=arrays["weights"],
        loss_trajectory=arrays["loss_trajectory"],
        l0_lambda=metadata["l0_lambda"],
        n_nonzero=metadata["n_nonzero"],
        target_loss_weights=arrays["target_loss_weights"],
        target_loss_scales=arrays["target_loss_scales"],
        target_loss_cap=metadata["target_loss_cap"],
        options=metadata["options"],
        gate_open_probabilities=arrays["probabilities"] if flag else None,
        closing_loss=metadata["closing_loss"],
    )
