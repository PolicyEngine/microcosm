"""The UK firm table as a ``Frame`` and its totals as ``Target``s (microcosm#1705).

``EntitySchema`` describes persons who belong to groups, so it needs a person
entity and at least one group. A firm table has neither. This adapter does
what ``microcosm.calibrate.kernels`` and
``microcosm.build.transport.terminal_kernels`` already do for a table with one
entity: the firm stands in as the person entity, and a one-row dummy group
supplies the link the schema asks for. Row order, columns and weights are the
table's own, and the core schema is unchanged.

Two uses:

- the light firm sample (``firm_light_sample.py``) compiles its totals from
  this ``Frame`` with the shared ``build_constraint_matrix``;
- :func:`uk_firm_solve_system` states the firm solve's own targets as
  ``Target``s and compiles them to the matrix that
  ``build_firm_target_matrix`` gives, bit for bit. The target values are that
  function's, passed through. The default build does not call it: a ``Frame``
  copies its tables, and a full build is large.

This is a stand-in, not a firm-only ``Frame``: the schema still calls the firm
its person entity. It holds no link from firms to persons, and it does not
settle how the core should describe a table with no persons in it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from microcosm.build.uk_runtime.firm_generation import (
    EMPLOYMENT_BANDS,
    HMRC_BAND_COLUMNS,
)
from microcosm.calibrate.matrix import CalibrationProblem, build_constraint_matrix
from microcosm.calibrate.target import Target, TargetSet
from microcosm.frame import EntitySchema, Frame
from microcosm.frame.weights import WeightKind, Weights

UK_FIRM_ENTITY = "firm"
_GROUP = "uk_firm_table"
_SCHEMA = EntitySchema(person_entity=UK_FIRM_ENTITY, group_entities=(_GROUP,))


def uk_firm_frame(
    columns: Mapping[str, np.ndarray] | pd.DataFrame,
    weights: np.ndarray,
    *,
    firm_id: np.ndarray | None = None,
    kind: WeightKind = WeightKind.DESIGN,
) -> Frame:
    """``columns`` as a one-entity ``Frame`` carrying ``weights``.

    ``firm_id`` defaults to ``columns["firm_id"]``; ids must be unique.
    """

    table = pd.DataFrame(dict(columns))
    if firm_id is not None:
        table["firm_id"] = np.asarray(firm_id)
    table[_SCHEMA.membership_column(_GROUP)] = np.zeros(len(table), dtype=np.int8)
    group = pd.DataFrame({_SCHEMA.id_column(_GROUP): np.zeros(1, dtype=np.int8)})
    return Frame(
        {UK_FIRM_ENTITY: table, _GROUP: group},
        _SCHEMA,
        {UK_FIRM_ENTITY: Weights(weights, kind=kind)},
    )


def in_cell(column: str, code: int) -> Callable[[Frame], np.ndarray]:
    """A ``Target`` filter: rows whose ``column`` equals ``code``."""

    def rows(frame: Frame) -> np.ndarray:
        return frame.table(UK_FIRM_ENTITY)[column].to_numpy() == code

    return rows


def compile_uk_firm_targets(
    frame: Frame, targets: Sequence[Target]
) -> CalibrationProblem:
    """Compile ``targets``; unlike the shared compiler, refuse to skip one."""

    problem = build_constraint_matrix(
        frame, TargetSet(tuple(targets)), weight_entity=UK_FIRM_ENTITY
    )
    if problem.skipped:
        raise ValueError(
            "UK firm targets could not be compiled: "
            + "; ".join(f"{s.target.name}: {s.reason}" for s in problem.skipped)
        )
    return problem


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
        return HMRC_BAND_COLUMNS.index(label)
    if column == "employment_band":
        return list(EMPLOYMENT_BANDS).index(label)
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
    frame = uk_firm_frame(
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
                entity=UK_FIRM_ENTITY,
                measure=measure,
                filter=in_cell(column, _solve_code(family, label)),
                value=float(value),
            )
        )
    problem = compile_uk_firm_targets(frame, targets)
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
