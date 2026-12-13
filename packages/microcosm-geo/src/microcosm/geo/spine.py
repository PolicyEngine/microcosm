"""Generic pure-NumPy geography spine engine (RLE interval and flat row modes).

This module has zero dependency on any tax-benefit simulation engine
(``policyengine-core``, Axiom, pandas, etc.). It loads compact ``.npz``
geography spines built by ``microcosm-build`` and provides:

- O(log N) anchor validation and vectorized batch lookup (for DAG formulas and
  microsimulations), and
- Deterministic set-intersection coarse-input resolution over populated anchor
  units, raising :class:`GeographyConflictError` on empty intersections and
  selecting ``min(anchor)`` deterministically.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np


def file_sha256(path: str | Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GeographyConflictError(ValueError):
    """Raised when geographic inputs have an empty intersection or unknown code.

    ``fields`` names the input fields in conflict, so a caller such as an API
    or a form can point at them without parsing the message. It is empty when
    the raising site does not know them.
    """

    def __init__(self, *args: object, fields: Sequence[str] = ()) -> None:
        super().__init__(*args)
        if isinstance(fields, str):
            raise TypeError("fields must be a sequence of field names, not a str.")
        self.fields: tuple[str, ...] = tuple(fields)


def _caller_fields(
    sources: Mapping[str, Sequence[str]], keys: Sequence[str]
) -> tuple[str, ...]:
    """Return the sorted caller input fields that produced canonical ``keys``.

    ``sources`` maps each canonical constraint key a resolver built to the
    caller's input fields that produced it. A key the caller did not supply
    contributes nothing.
    """
    return tuple(sorted({name for key in keys for name in sources.get(key, ())}))


def _require_utf8(constraints: Mapping[str, Any], keys: Collection[str]) -> None:
    """Raise if the ``bytes`` value of a caller input in ``keys`` is not UTF-8.

    Resolvers read ``bytes`` inputs as strict UTF-8 text. The error names the
    caller's field and chains the decoding error.
    """
    for key in sorted(k for k in constraints if k in keys):
        raw = constraints[key]
        if isinstance(raw, bytes):
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise GeographyConflictError(
                    f"Invalid {key}={raw!r}: {exc}.", fields=(key,)
                ) from exc


@dataclass(frozen=True)
class ResolvedGeography:
    """Canonical result of resolving coarse or exact geographic constraints."""

    country: str
    anchor_name: str
    anchor: str
    attributes: dict[str, Any] = field(default_factory=dict)
    is_passthrough: bool = False
    supplied_fields: tuple[str, ...] = ()
    inferred_fields: tuple[str, ...] = ()
    spine_sha256: str = ""
    vintages: dict[str, Any] = field(default_factory=dict)
    aliases_applied: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class GeographySpine:
    """In-memory pure-NumPy geography spine supporting RLE intervals or flat rows.

    Two layouts are supported:
    - ``mode == "rle_int"``: sorted disjoint integer intervals
      ``[start_anchor[i], end_anchor[i]]`` with ``first_populated_anchor[i]``
      (0 when a run has no populated anchor) and zero-padded width
      ``anchor_width``. Used for the 8,174,955 US 2020 Census blocks (1,628,603
      runs in the shipped spine).
    - ``mode == "flat_str"``: sorted unique string anchor codes ``anchors``
      (e.g. UK 2021/2022 Output Areas / NI Data Zones) with ``populated_mask``.

    Derived columns live in two dictionaries:
    - ``int_columns``: integer 1D arrays (e.g. ``state_fips``, ``zcta``).
    - ``cat_columns``: ``(code_ids, vocab, vocab_to_id)`` dictionary-encoded
      string columns for compact storage and fast integer comparisons.
    """

    mode: Literal["rle_int", "flat_str"]
    anchor_name: str
    populated_mask: np.ndarray  # bool (n_rows,)
    int_columns: Mapping[str, np.ndarray]
    cat_columns: Mapping[str, tuple[np.ndarray, np.ndarray, dict[str, int]]]
    metadata: Mapping[str, Any]
    # rle_int fields
    start_anchor: np.ndarray | None = None  # int64 (n_rows,)
    end_anchor: np.ndarray | None = None  # int64 (n_rows,)
    first_populated_anchor: np.ndarray | None = None  # int64 (n_rows,)
    anchor_width: int = 0
    # flat_str fields
    anchors: np.ndarray | None = None  # <U... sorted ascending (n_rows,)
    sha256: str = ""

    @property
    def n_rows(self) -> int:
        return int(len(self.populated_mask))

    def format_anchor_at(self, idx: int) -> str:
        """Return the deterministic first populated anchor string at row ``idx``."""
        if self.mode == "rle_int":
            assert self.first_populated_anchor is not None
            val = int(self.first_populated_anchor[idx])
            return f"{val:0{self.anchor_width}d}"
        assert self.anchors is not None
        return str(self.anchors[idx])

    def find_anchor_index(self, anchor_str: str) -> int | None:
        """Return row index matching an exact anchor string, or None if unknown."""
        if self.mode == "rle_int":
            if len(anchor_str) != self.anchor_width or not (
                anchor_str.isascii() and anchor_str.isdigit()
            ):
                return None
            assert self.start_anchor is not None and self.end_anchor is not None
            val = int(anchor_str)
            idx = int(np.searchsorted(self.start_anchor, val, side="right")) - 1
            if idx < 0 or val > int(self.end_anchor[idx]):
                return None
            return idx
        assert self.anchors is not None
        if not anchor_str:
            return None
        idx = int(np.searchsorted(self.anchors, anchor_str, side="left"))
        if idx >= len(self.anchors) or str(self.anchors[idx]) != anchor_str:
            return None
        return idx

    def find_anchor_indices(
        self, anchor_strs: Sequence[Any] | np.ndarray
    ) -> np.ndarray:
        """Vectorized anchor lookup returning int64 row indices (-1 for missing)."""
        arr = np.asarray(anchor_strs)
        n = len(arr)
        out = np.full(n, -1, dtype=np.int64)
        if n == 0:
            return out

        if self.mode == "rle_int":
            assert self.start_anchor is not None and self.end_anchor is not None
            width = self.anchor_width
            parsed = np.zeros(n, dtype=np.int64)
            valid = np.zeros(n, dtype=bool)
            for i, raw in enumerate(arr.tolist()):
                if raw is None:
                    continue
                text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                text = text.strip()
                if len(text) == width and text.isascii() and text.isdigit():
                    parsed[i] = int(text)
                    valid[i] = True
            if valid.any():
                q = parsed[valid]
                idx = np.searchsorted(self.start_anchor, q, side="right") - 1
                in_bounds = (idx >= 0) & (
                    q <= self.end_anchor[np.clip(idx, 0, self.n_rows - 1)]
                )
                matched_idx = np.where(in_bounds, idx, -1)
                out[valid] = matched_idx
            return out

        assert self.anchors is not None
        max_anchor_len = int(self.anchors.dtype.itemsize // 4)
        cleaned = np.empty(n, dtype=object)
        non_empty = np.zeros(n, dtype=bool)
        for i, raw in enumerate(arr.tolist()):
            if raw is None:
                cleaned[i] = ""
                continue
            text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            text = text.strip()
            cleaned[i] = text
            if text and len(text) <= max_anchor_len:
                non_empty[i] = True
        if non_empty.any():
            q = np.asarray(cleaned[non_empty], dtype=self.anchors.dtype)
            idx = np.searchsorted(self.anchors, q, side="left")
            clipped = np.clip(idx, 0, max(self.n_rows - 1, 0))
            in_bounds = (idx < self.n_rows) & (self.anchors[clipped] == q)
            out[non_empty] = np.where(in_bounds, idx, -1)
        return out

    def column_mask(self, column: str, value: Any) -> np.ndarray:
        """Return a boolean mask where ``column == value`` across all spine rows."""
        if column in self.int_columns:
            return self.int_columns[column] == value
        if column in self.cat_columns:
            ids, _vocab, vocab_to_id = self.cat_columns[column]
            vid = vocab_to_id.get(str(value), -1)
            if vid < 0:
                return np.zeros(self.n_rows, dtype=bool)
            return ids == vid
        raise KeyError(f"Unknown spine column {column!r}.")

    def row_matches(self, idx: int, column: str, value: Any) -> bool:
        """Check whether single row ``idx`` satisfies ``column == value``."""
        if column in self.int_columns:
            return int(self.int_columns[column][idx]) == int(value)
        if column in self.cat_columns:
            ids, _vocab, vocab_to_id = self.cat_columns[column]
            vid = vocab_to_id.get(str(value), -1)
            return vid >= 0 and int(ids[idx]) == vid
        raise KeyError(f"Unknown spine column {column!r}.")

    def get_value_at(self, idx: int, column: str) -> Any:
        """Return the scalar value of ``column`` at row ``idx``."""
        if column in self.int_columns:
            return int(self.int_columns[column][idx])
        if column in self.cat_columns:
            ids, vocab, _vocab_to_id = self.cat_columns[column]
            return str(vocab[int(ids[idx])])
        raise KeyError(f"Unknown spine column {column!r}.")

    def lookup_column(
        self,
        indices: np.ndarray,
        column: str,
        *,
        missing_int: int = 0,
        missing_str: str = "",
    ) -> np.ndarray:
        """Gather a single column for pre-resolved row ``indices`` (-1 = missing)."""
        n = len(indices)
        found = indices >= 0
        safe_idx = np.where(found, indices, 0)
        if column in self.int_columns:
            col = self.int_columns[column]
            return np.where(found, col[safe_idx], missing_int)
        if column in self.cat_columns:
            ids, vocab, _vocab_to_id = self.cat_columns[column]
            if n == 0:
                return np.empty(0, dtype=vocab.dtype)
            vals = vocab[ids[safe_idx]]
            return np.where(found, vals, missing_str)
        raise KeyError(f"Unknown spine column {column!r}.")

    def resolve_mask(
        self,
        predicates: Sequence[Callable[[GeographySpine], np.ndarray]],
        *,
        error_context: str = "",
        fields: Sequence[str] = (),
    ) -> tuple[int, str]:
        """Intersect predicates over populated rows and return ``(idx, min_anchor)``.

        ``fields`` optionally names the input field behind each predicate, in
        the same order. When the intersection becomes empty and the predicate
        that emptied it matches no populated row on its own (an unknown code,
        or one whose rows are all unpopulated), the error's ``fields`` name
        that predicate alone. Otherwise they are the names of every predicate
        applied up to and including that one, without repeats: together those
        inputs match no populated anchor. A spine with no populated rows names
        none.
        """
        mask = self._intersect_mask(
            predicates, error_context=error_context, fields=fields
        )
        best_idx = int(np.argmax(mask))
        return best_idx, self.format_anchor_at(best_idx)

    def _intersect_mask(
        self,
        predicates: Sequence[Callable[[GeographySpine], np.ndarray]],
        *,
        error_context: str = "",
        fields: Sequence[str] = (),
    ) -> np.ndarray:
        """Return the populated rows that every predicate admits.

        Raises :class:`GeographyConflictError` as :meth:`resolve_mask` describes.
        """
        if fields and len(fields) != len(predicates):
            raise ValueError(
                f"fields names {len(fields)} inputs for {len(predicates)} predicates."
            )
        msg = f"No populated {self.anchor_name} matches constraints" + (
            f": {error_context}." if error_context else "."
        )
        mask = self.populated_mask.copy()
        if not mask.any():
            raise GeographyConflictError(msg)
        for position, pred in enumerate(predicates):
            own = pred(self)
            mask &= own
            if not mask.any():
                if fields and not (own & self.populated_mask).any():
                    named = (fields[position],)
                else:
                    named = tuple(dict.fromkeys(fields[: position + 1]))
                raise GeographyConflictError(msg, fields=named)
        return mask


def load_flat_spine_npz(
    path: str | Path,
    *,
    anchor_name: str | None = None,
) -> GeographySpine:
    """Load a flat string-anchor ``.npz`` geography spine."""
    with np.load(path, allow_pickle=False) as payload:
        metadata = (
            json.loads(str(payload["metadata_json"]))
            if "metadata_json" in payload.files
            else {}
        )
        resolved_anchor_name = anchor_name or str(metadata.get("anchor_name", "anchor"))
        anchors = np.asarray(payload["anchors"], dtype=str)
        if "populated" in payload.files:
            populated_mask = np.asarray(payload["populated"], dtype=bool)
        else:
            populated_mask = np.ones(len(anchors), dtype=bool)

        int_columns: dict[str, np.ndarray] = {}
        cat_columns: dict[str, tuple[np.ndarray, np.ndarray, dict[str, int]]] = {}

        vocab_cols = {k[:-6] for k in payload.files if k.endswith("_vocab")}
        reserved = {"anchors", "populated", "metadata_json"}
        for col in sorted(vocab_cols):
            ids = np.asarray(payload[f"{col}_id"])
            vocab = np.asarray(payload[f"{col}_vocab"], dtype=str)
            vocab_to_id = {str(v): i for i, v in enumerate(vocab.tolist())}
            cat_columns[col] = (ids, vocab, vocab_to_id)
            reserved.add(f"{col}_id")
            reserved.add(f"{col}_vocab")

        for key in payload.files:
            if key in reserved:
                continue
            arr = np.asarray(payload[key])
            if np.issubdtype(arr.dtype, np.integer):
                int_columns[key] = arr

        return GeographySpine(
            mode="flat_str",
            anchor_name=resolved_anchor_name,
            populated_mask=populated_mask,
            int_columns=int_columns,
            cat_columns=cat_columns,
            metadata=metadata,
            anchors=anchors,
            sha256=file_sha256(path),
        )


def write_flat_spine_npz(
    path: str | Path,
    *,
    anchors: Sequence[str] | np.ndarray,
    columns: Mapping[str, Sequence[Any] | np.ndarray],
    anchor_name: str,
    country: str,
    populated: Sequence[bool] | np.ndarray | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Sort by anchor, dictionary-encode string columns, and write compressed NPZ."""
    anchor_arr = np.asarray([str(a).strip() for a in anchors], dtype=str)
    if len(anchor_arr) == 0:
        raise ValueError("Cannot write an empty geography spine.")
    order = np.argsort(anchor_arr, kind="mergesort")
    anchor_arr = anchor_arr[order]
    if len(anchor_arr) > 1 and np.any(anchor_arr[1:] == anchor_arr[:-1]):
        raise ValueError(f"Duplicate {anchor_name} values found while writing spine.")

    payload: dict[str, np.ndarray] = {"anchors": anchor_arr}
    if populated is not None:
        pop_arr = np.asarray(populated, dtype=bool)[order]
        payload["populated"] = pop_arr

    for col_name, raw_vals in columns.items():
        arr = np.asarray(raw_vals)
        if len(arr) != len(anchor_arr):
            raise ValueError(
                f"Column {col_name!r} length {len(arr)} != anchors length {len(anchor_arr)}."
            )
        arr = arr[order]
        if np.issubdtype(arr.dtype, np.integer):
            payload[col_name] = arr
        else:
            str_vals = np.asarray(
                ["" if v is None else str(v).strip() for v in arr.tolist()],
                dtype=str,
            )
            vocab, inv = np.unique(str_vals, return_inverse=True)
            id_dtype = np.uint16 if len(vocab) < 65535 else np.int32
            payload[f"{col_name}_id"] = inv.astype(id_dtype)
            payload[f"{col_name}_vocab"] = vocab

    meta = {
        "schema_version": 1,
        "layout": "flat_str",
        "country": country,
        "anchor_name": anchor_name,
        "n_rows": int(len(anchor_arr)),
        "columns": sorted(columns.keys()),
        **(dict(metadata) if metadata else {}),
    }
    payload["metadata_json"] = np.array(json.dumps(meta, sort_keys=True))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return out_path
