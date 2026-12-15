"""Split stored parent rows of a target matrix into their children's rows.

A child target covers some member areas of its parent's area: one county, a
declared cell of several counties, one district. Its matrix row is its
parent's stored row restricted to the households whose code is one of its
members: the parent's measure, counted only where the child is. So a split
never materializes a new column, and children that cover all of a parent's
households add up to the parent's row exactly (microcosm#1760).

No country is in this module. The caller gives the stored parent rows, the
parent and the members of each child, and the code of each household.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np
from scipy import sparse


def split_parent_rows(
    stored: sparse.csr_array | sparse.csr_matrix,
    parents: Sequence[int],
    members: Sequence[Collection[int]],
    codes: np.ndarray,
    *,
    parent_names: Sequence[str] | None = None,
) -> sparse.csr_array:
    """Each child's row: its parent's stored row on the households of its members.

    ``parents[i]`` is the row of child ``i``'s parent in ``stored``,
    ``members[i]`` the codes that child ``i`` covers, and ``codes`` the code of
    each household (one for each column of ``stored``). The result has one row
    for each child, in the order given, with the stored values and dtype.

    Refused: two children of one parent that share a member (a household
    would count twice), and a stored entry of a parent that no child of that
    parent covers (its mass would leave the split). A stored row that no
    child names is not split, and nothing is checked on it.
    """

    matrix = sparse.csr_array(stored)
    codes = np.asarray(codes)
    if codes.ndim != 1 or matrix.shape[1] != len(codes):
        raise ValueError(
            f"The stored rows have {matrix.shape[1]} household column(s) and "
            f"{len(codes)} household code(s); they must be aligned."
        )
    if len(parents) != len(members):
        raise ValueError(
            f"{len(parents)} parent(s) for {len(members)} member set(s): each "
            "child names one parent and one member set."
        )
    if parent_names is not None and len(parent_names) != matrix.shape[0]:
        raise ValueError(
            f"{len(parent_names)} parent name(s) for {matrix.shape[0]} stored row(s)."
        )

    def name(row: int) -> str:
        return f"row {row}" if parent_names is None else str(parent_names[row])

    member_sets = [
        np.asarray(sorted({int(code) for code in m}), np.int64) for m in members
    ]
    children_of: dict[int, list[int]] = {}
    for child, parent in enumerate(parents):
        parent = int(parent)
        if not 0 <= parent < matrix.shape[0]:
            raise ValueError(
                f"Child {child} names parent row {parent}; the matrix stores "
                f"{matrix.shape[0]} row(s)."
            )
        children_of.setdefault(parent, []).append(child)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []
    for parent, children in children_of.items():
        flat = np.concatenate([member_sets[child] for child in children])
        if len(np.unique(flat)) != len(flat):
            raise ValueError(f"Child rows of {name(parent)} overlap.")
        start, end = matrix.indptr[parent], matrix.indptr[parent + 1]
        positions = matrix.indices[start:end]
        values = matrix.data[start:end]
        parent_codes = codes[positions].astype(np.int64, copy=False)
        uncovered = ~np.isin(parent_codes, flat)
        if uncovered.any():
            raise ValueError(
                f"{int(uncovered.sum())} stored household(s) of {name(parent)} "
                "fall in no child row."
            )
        for child in children:
            selected = np.isin(parent_codes, member_sets[child])
            rows.append(np.full(int(selected.sum()), child, np.int32))
            cols.append(positions[selected].astype(np.int32, copy=False))
            data.append(values[selected])
    return sparse.csr_array(
        (
            _concatenate(data, matrix.dtype),
            (_concatenate(rows, np.int32), _concatenate(cols, np.int32)),
        ),
        shape=(len(parents), matrix.shape[1]),
    )


def _concatenate(parts: list[np.ndarray], dtype) -> np.ndarray:
    return (
        np.concatenate(parts).astype(dtype, copy=False) if parts else np.empty(0, dtype)
    )
