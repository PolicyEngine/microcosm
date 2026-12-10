"""Scoring targets from measure columns stored as sparse rows.

``score_targets`` evaluates a target surface under an existing weight vector.
Given :class:`StoredTargetRows`, it must return the bytes it returns from the
frame's measure columns themselves: the compiled matrix, the skipped targets,
the estimates, the loss and every diagnostic.

Each comparison scores the stored rows on a frame whose target columns hold
*other* values, so a result can only match when it was computed from the
stored rows and not from the frame's columns.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from scipy import sparse

from microcosm.calibrate import StoredTargetRows, Target, TargetSet, score_targets
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

HOUSEHOLD_SCHEMA = EntitySchema(group_entities=("household",))


def _household_frame(
    household_ids: np.ndarray, columns: dict[str, np.ndarray], weights: np.ndarray
) -> Frame:
    household = pd.DataFrame({"household_id": household_ids, **columns})
    person = pd.DataFrame(
        {
            "person_id": np.arange(len(household_ids), dtype=np.int64),
            "person_household_id": household_ids,
        }
    )
    return Frame(
        {"person": person, "household": household},
        HOUSEHOLD_SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.CALIBRATED)},
    )


def _stored_rows(
    household_ids: np.ndarray, columns: dict[str, np.ndarray]
) -> StoredTargetRows:
    """Each column as a float64 row with int32 indices, named by the column."""

    value_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    row_offsets = [0]
    for values in columns.values():
        values = np.asarray(values, dtype=np.float64)
        positions = np.flatnonzero(values)
        value_parts.append(values[positions])
        index_parts.append(positions.astype(np.int32))
        row_offsets.append(row_offsets[-1] + len(positions))
    return StoredTargetRows(
        matrix=sparse.csr_array(
            (
                np.concatenate(value_parts),
                np.concatenate(index_parts),
                np.asarray(row_offsets, dtype=np.int32),
            ),
            shape=(len(columns), len(household_ids)),
        ),
        record_ids=household_ids,
        row_names=tuple(columns),
    )


def _scored_surface(n_households: int = 300, seed: int = 4):
    """The column frame, a frame whose target columns differ, targets, rows.

    The rows also hold a helper column no target reads, stored first, and one
    target reads an input column no row stores, as in the US release.
    """

    rng = np.random.default_rng(seed)
    household_ids = np.arange(n_households, dtype=np.int64) * 5 + 101
    weights = rng.lognormal(6.0, 0.5, n_households)
    income = rng.lognormal(10.0, 1.0, n_households)
    income[rng.random(n_households) < 0.5] = 0.0
    signed = rng.normal(0.0, 3_000.0, n_households)
    signed[rng.random(n_households) < 0.4] = -0.0
    with_nan = np.where(rng.random(n_households) < 0.3, 2.0, 0.0)
    with_nan[7] = np.nan
    columns = {"income": income, "signed": signed, "with_nan": with_nan}
    other_columns = {name: rng.lognormal(2.0, 1.0, n_households) for name in columns}
    input_column = rng.integers(0, 3, n_households).astype(np.float64)
    targets = TargetSet(
        (
            *(
                Target(
                    name=name,
                    entity="household",
                    measure=name,
                    value=float(np.nansum(values * weights)) * 1.05 or 1.0,
                )
                for name, values in columns.items()
            ),
            Target(
                name="input_count",
                entity="household",
                measure="input_column",
                value=float(input_column @ weights) * 0.9,
            ),
        )
    )
    column_frame = _household_frame(
        household_ids, {**columns, "input_column": input_column}, weights
    )
    other_frame = _household_frame(
        household_ids, {**other_columns, "input_column": input_column}, weights
    )
    helper = np.where(rng.random(n_households) < 0.5, 4.0, 0.0)
    rows = _stored_rows(household_ids, {"helper_column": helper, **columns})
    return column_frame, other_frame, targets, rows


def _score_bytes(result) -> bytes:
    """Everything a score returns that a reader can see, as bytes."""

    problem = result.problem
    return pickle.dumps(
        (
            problem.matrix.data.tobytes(),
            np.asarray(problem.matrix.indices, dtype=np.int64).tobytes(),
            np.asarray(problem.matrix.indptr, dtype=np.int64).tobytes(),
            problem.target_vector.tobytes(),
            problem.names,
            tuple((skipped.target.name, skipped.reason) for skipped in result.skipped),
            np.asarray(result.weights).tobytes(),
            np.asarray(result.initial_weights).tobytes(),
            tuple(
                (
                    diagnostic.name,
                    diagnostic.target,
                    diagnostic.initial_estimate,
                    diagnostic.final_estimate,
                )
                for diagnostic in result.diagnostics
            ),
            result.loss_trajectory.tobytes(),
            result.closing_loss,
            result.target_loss_weights.tobytes(),
            result.target_loss_scales.tobytes(),
            result.n_nonzero,
            sorted(result.options.items()),
        )
    )


def test_score_targets_on_stored_rows_returns_the_column_score_bytes() -> None:
    column_frame, other_frame, targets, rows = _scored_surface()

    from_columns = score_targets(column_frame, targets)
    from_rows = score_targets(other_frame, targets, target_rows=rows)

    # The NaN row is skipped from the rows as from the columns.
    assert [skipped.target.name for skipped in from_columns.skipped] == ["with_nan"]
    assert _score_bytes(from_rows) == _score_bytes(from_columns)


def test_score_targets_on_stored_rows_with_loss_weights_and_explicit_weights() -> None:
    column_frame, other_frame, targets, rows = _scored_surface(seed=9)
    loss_weights = np.linspace(0.5, 2.0, len(targets))
    score_weights = np.asarray(
        column_frame.weights_for("household").values, dtype=np.float64
    )[::-1].copy()
    options = {"mass": "existing_weights"}

    from_columns = score_targets(
        column_frame,
        targets,
        weights=score_weights,
        target_loss_weights=loss_weights,
        target_loss_cap=3.0,
        options=options,
    )
    from_rows = score_targets(
        other_frame,
        targets,
        weights=score_weights,
        target_loss_weights=loss_weights,
        target_loss_cap=3.0,
        options=options,
        target_rows=rows,
    )

    assert _score_bytes(from_rows) == _score_bytes(from_columns)
