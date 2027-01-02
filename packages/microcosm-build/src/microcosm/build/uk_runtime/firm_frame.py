"""The UK firm solve's targets as ``Target``s over a root firm ``Frame``.

:func:`uk_firm_solve_system` states the targets of
``firm_generation.build_firm_target_matrix`` as ``Target``s and compiles them
to the matrix that function gives, bit for bit. The target values are that
function's, passed through. The frame and the compiler are the shared ones in
``microcosm.build.firms.frame`` (microcosm#2090).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy import sparse

from microcosm.build.firms import (
    FIRM_ENTITY,
    compile_firm_targets,
    firm_frame,
    in_cell,
)
from microcosm.build.uk_runtime.firm_universe import (
    EMPLOYMENT_BAND_NAMES,
    HMRC_BAND_NAMES,
)
from microcosm.calibrate.target import Target, TargetSet
from microcosm.frame import Frame

__all__ = ["uk_firm_solve_system"]

#: Solve target family -> (measure column, filter column).
_SOLVE_FAMILIES: Mapping[str, tuple[str, str]] = {
    "hmrc_vat_population": ("propensity", "turnover_band"),
    "ons_firm_population": ("in_frame", "everyone"),
    "hmrc_vat_population_sector": ("propensity", "sic"),
    "ons_firm_employment": ("in_frame", "employment_band"),
    "hmrc_vat_liability_sector": ("weighted_liability", "sic"),
    "hmrc_vat_liability": ("weighted_liability", "turnover_band"),
}


def _solve_code(family: str, label: str) -> int:
    column = _SOLVE_FAMILIES[family][1]
    if column == "turnover_band":
        return HMRC_BAND_NAMES.index(label)
    if column == "employment_band":
        return EMPLOYMENT_BAND_NAMES.index(label)
    return 0 if column == "everyone" else int(label)


def uk_firm_solve_system(
    *,
    target_names: Sequence[str],
    target_values: np.ndarray,
    turnover_band: np.ndarray,
    sic_codes: np.ndarray,
    employment_band: np.ndarray,
    propensity: np.ndarray,
    frame_mask: np.ndarray,
    vat_liability_if_registered_k: np.ndarray,
    initial_weights: np.ndarray,
) -> tuple[Frame, TargetSet, sparse.csr_array, np.ndarray]:
    """The firm solve's targets as ``Target``s over a firm ``Frame``.

    ``target_names`` and ``target_values`` are ``build_firm_target_matrix``'s;
    the other arrays are the ones it reads. Returns the frame, the targets,
    and the compiled system in the solve's own types: a float32 matrix with
    int32 indices and the float64 target vector.
    """

    propensity = np.asarray(propensity, dtype=np.float64)
    n = len(propensity)
    frame = firm_frame(
        {
            "turnover_band": np.asarray(turnover_band),
            "sic": np.asarray(sic_codes),
            "employment_band": np.asarray(employment_band),
            "everyone": np.zeros(n, dtype=np.int8),
            "in_frame": np.asarray(frame_mask, dtype=bool).astype(np.float64),
            "propensity": propensity,
            "weighted_liability": (
                np.asarray(vat_liability_if_registered_k, dtype=np.float64) * propensity
            ),
        },
        initial_weights,
        firm_id=np.arange(1, n + 1, dtype=np.int64),
    )
    targets = []
    for name, value in zip(target_names, target_values, strict=True):
        family, label = name.split("/", 1)
        measure, column = _SOLVE_FAMILIES[family]
        targets.append(
            Target(
                name=name,
                entity=FIRM_ENTITY,
                measure=measure,
                filter=in_cell(column, _solve_code(family, label)),
                value=float(value),
            )
        )
    problem = compile_firm_targets(frame, targets)
    compiled = problem.matrix
    matrix = sparse.csr_array(
        (
            compiled.data.astype(np.float32),
            compiled.indices.astype(np.int32),
            compiled.indptr.astype(np.int32),
        ),
        shape=compiled.shape,
    )
    return frame, TargetSet(tuple(targets)), matrix, problem.target_vector
