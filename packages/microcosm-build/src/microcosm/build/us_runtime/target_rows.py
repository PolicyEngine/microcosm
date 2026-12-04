"""US target values stored as float64 sparse rows (decision 1.1 · 3).

Interface only: the rows are not built yet.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

__all__ = [
    "ROW_INDEX_DTYPE",
    "ROW_VALUE_DTYPE",
    "TargetRowAssembler",
    "TargetRows",
    "constraint_matrix_for_targets",
    "target_rows_from_household_columns",
]

ROW_VALUE_DTYPE = np.dtype(np.float64)
ROW_INDEX_DTYPE = np.dtype(np.int32)


@dataclass(frozen=True)
class TargetRows:
    names: tuple[str, ...]
    household_ids: np.ndarray
    matrix: sparse.csr_array

    def __contains__(self, name: object) -> bool:
        return False

    def row_position(self, name: str) -> int:
        raise KeyError(name)

    def row(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.empty(0, dtype=ROW_INDEX_DTYPE),
            np.empty(0, dtype=ROW_VALUE_DTYPE),
        )


class TargetRowAssembler:
    def __init__(self, household_ids: Sequence[object] | np.ndarray) -> None:
        self._household_ids = np.array(household_ids, copy=True)

    def add_batch(
        self, household_positions: np.ndarray, columns: Mapping[str, object]
    ) -> None:
        return None

    def add_row(self, name: str, values: object) -> None:
        return None

    def finish(self) -> TargetRows:
        return TargetRows(
            names=(),
            household_ids=self._household_ids,
            matrix=sparse.csr_array((0, len(self._household_ids))),
        )


def target_rows_from_household_columns(
    household: pd.DataFrame, names: Iterable[str]
) -> TargetRows:
    return TargetRowAssembler(household["household_id"].to_numpy()).finish()


def constraint_matrix_for_targets(
    rows: TargetRows,
    targets: Iterable[object],
    *,
    household: pd.DataFrame | None = None,
) -> sparse.csr_array:
    return sparse.csr_array((0, len(rows.household_ids)))
