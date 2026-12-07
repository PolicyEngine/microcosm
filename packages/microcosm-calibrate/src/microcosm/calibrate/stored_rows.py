"""Compile calibration targets from measure columns stored as sparse rows.

This commit declares the names only: :func:`build_constraint_matrix_from_rows`
compiles from the frame's columns and ignores the stored rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from microcosm.calibrate.matrix import CalibrationProblem, build_constraint_matrix
from microcosm.calibrate.target import TargetSet
from microcosm.frame import Frame

__all__ = ["StoredTargetRows", "build_constraint_matrix_from_rows"]


@dataclass(frozen=True)
class StoredTargetRows:
    """Measure columns stored as sparse rows before calibration."""

    matrix: sparse.csr_array
    record_ids: np.ndarray
    row_names: tuple[str, ...]
    weight_entity: str = "household"


def build_constraint_matrix_from_rows(
    frame: Frame,
    targets: TargetSet,
    rows: StoredTargetRows,
    weight_entity: str = "household",
) -> CalibrationProblem:
    """Compile ``targets`` from the frame's columns; ``rows`` is not read yet."""

    return build_constraint_matrix(frame, targets, weight_entity)
