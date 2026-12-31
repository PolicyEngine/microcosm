"""Weighted per-column input mass for microcosm frames.

These totals feed :func:`microcosm.build.gates.input_mass_parity_gate`:
comparing a derived artifact's persisted-input totals against its dense
parent (or a certified reference release) catches input bases that a sparse
selection or a rebuilt base pipeline silently zeroes — the failure mode of
microcosm issue #278, where the sparse default release carried ~$0 in
IRA-contribution, HSA, pension-contribution, and childcare inputs while
hitting its own calibration target surface.

The computation is schema-driven and country-agnostic: it reads only the
frame's entity layout (id and membership columns) and each entity's resolved
weights, so US and UK callers share one implementation instead of forking it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from microcosm.frame import EntitySchema, Frame
from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN

__all__ = [
    "PERSON_REFERENCE_COLUMNS",
    "input_mass_structural_columns",
    "input_mass_totals",
    "without_structural_columns",
]

#: Person columns whose values name another person (a co-resident parent's
#: ``person_id``, ``0`` = unknown; microcosm#884). Like entity ids they are
#: labels, not measured quantities: their weighted sum means nothing and moves
#: whenever person ids are renumbered, so a parity comparison against a release
#: on a different id space would fail for no reason. They are skipped as
#: structural in every schema that carries them.
PERSON_REFERENCE_COLUMNS: frozenset[str] = frozenset({"parent_1_id", "parent_2_id"})


def blank_summary(
    table: str, column: str, missing: np.ndarray, weights: np.ndarray
) -> dict[str, object]:
    """Count missing records at the weights of their own entity."""
    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    weighted = float(weights[missing].sum())
    return {
        "table": table,
        "column": column,
        "blank_records": int(np.count_nonzero(missing)),
        "blank_weight": weighted,
        "blank_weight_share": weighted / total if total else None,
    }


def input_mass_structural_columns(
    schema: EntitySchema,
    *,
    identifiers: Iterable[str] = (),
) -> frozenset[str]:
    """The columns input mass skips: identifiers, not measured quantities.

    The schema's id and membership columns, :data:`PERSON_REFERENCE_COLUMNS`,
    the shared lineage concept ``source_household_id`` (a household's true
    source, which its copies and clones repeat), and ``identifiers``: the
    further identifier columns a country declares, such as a build's own
    lineage and build ids (microcosm#931). A weighted sum of identifiers
    means nothing and moves whenever records are renumbered, so a parity
    comparison across id spaces would fail for no reason.
    """

    structural = {
        schema.person_id_column,
        *PERSON_REFERENCE_COLUMNS,
        SOURCE_HOUSEHOLD_ID_COLUMN,
    }
    for group in schema.group_entities:
        structural.add(schema.id_column(group))
        structural.add(schema.membership_column(group))
    structural.update(str(name) for name in identifiers)
    return frozenset(structural)


def without_structural_columns[Value](
    values: Mapping[str, Value],
    structural_columns: Iterable[str],
) -> dict[str, Value]:
    """``values`` less the structural columns, keyed by column name.

    Input-mass totals and carriers map each column to a figure. A comparison
    of two sides drops the same structural columns from both with this one
    rule (:func:`microcosm.build.gates.input_mass_parity_gate`). So a side
    written before a column was declared structural, such as a reference that
    still totals a country's lineage identifiers (microcosm#931), compares on
    the same columns as the other side.
    """

    skipped = frozenset(str(name) for name in structural_columns)
    return {
        str(name): value for name, value in values.items() if str(name) not in skipped
    }


class InputMassTotals(dict[str, float]):
    """Flat numeric totals with separate, pre-comparison column diagnostics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blanks: dict[str, dict[str, object]] = {}


def input_mass_blank_details(
    candidate: Mapping[str, float], reference: Mapping[str, float]
) -> dict[str, object]:
    """Use null for unknown counts when only saved numeric totals remain."""
    return {
        f"{side}_blanks": totals.blanks if isinstance(totals, InputMassTotals) else None
        for side, totals in (("candidate", candidate), ("reference", reference))
    }


def input_mass_totals(
    frame: Frame,
    *,
    columns: Iterable[str] | None = None,
    identifiers: Iterable[str] = (),
) -> dict[str, float]:
    """Weighted totals of the frame's numeric and boolean value columns.

    Every non-structural numeric column is summed under the owning entity's
    effective weights (household weights broadcast through membership for
    entities without their own vector); boolean columns total their weighted
    ``True`` mass. String/enum columns and the structural columns of
    :func:`input_mass_structural_columns` (entity ids, person membership ids,
    :data:`PERSON_REFERENCE_COLUMNS`, ``source_household_id`` and
    ``identifiers``) are skipped.

    Args:
        frame: A microcosm frame in any country schema.
        columns: Optional restriction — when given, only these columns are
            totalled. Pass the engine's input-variable list on raw build
            frames so source-survey scratch columns that never persist do not
            enter the comparison.
        identifiers: Further identifier columns the country declares, skipped
            as structural.

    Returns:
        Column name -> weighted total. The mapping is flat because the frame
        already enforces globally unique column names across entity tables.

    UK national frames carry a materialized ``household_weight`` column;
    UK callers should use
    ``microcosm.build.uk_runtime.weighted_integrity.uk_input_mass_totals``,
    which removes exported weight columns and skips the UK's lineage
    identifiers.
    """

    structural = input_mass_structural_columns(frame.schema, identifiers=identifiers)
    requested = None if columns is None else {str(name) for name in columns}

    totals = InputMassTotals()
    for entity in frame.entities:
        table = frame.table(entity)
        weights = np.asarray(frame.resolve_weights(entity).values, dtype=np.float64)
        for column in table.columns:
            if column in structural:
                continue
            if requested is not None and column not in requested:
                continue
            values = table[column]
            if pd.api.types.is_bool_dtype(values):
                numeric = values.fillna(False).to_numpy(dtype=np.float64)
            elif pd.api.types.is_numeric_dtype(values):
                numeric = pd.to_numeric(values, errors="coerce")
                numeric = numeric.fillna(0.0).to_numpy(dtype=np.float64)
            else:
                continue
            totals[column] = float(numeric @ weights)
            totals.blanks[column] = blank_summary(
                entity, column, values.isna().to_numpy(), weights
            )
    return totals
