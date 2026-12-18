"""Read-only scoring of targets against an existing frame and weight vector."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from microcosm.calibrate.matrix import build_constraint_matrix
from microcosm.calibrate.solve import (
    CalibrationResult,
    TargetDiagnostic,
    _target_loss_scale_options,
    _target_loss_weight_options,
    _validate_target_loss_cap,
    _validate_target_loss_scales,
    _validate_target_loss_weights,
    default_target_loss_scales,
    relative_error_loss,
)
from microcosm.calibrate.stored_rows import (
    StoredTargetRows,
    build_constraint_matrix_from_rows,
)
from microcosm.calibrate.target import TargetSet
from microcosm.frame import Frame


def _target_diagnostics(problem, weights: np.ndarray) -> tuple[TargetDiagnostic, ...]:
    estimates = problem.estimates(weights)
    diagnostics: list[TargetDiagnostic] = []
    for index, target in enumerate(problem.targets):
        target_value = float(problem.target_vector[index])
        estimate = float(estimates[index])
        relative_error = (
            (estimate - target_value) / target_value
            if target_value != 0.0
            else estimate - target_value
        )
        within_tolerance = (
            None
            if target.tolerance is None
            else abs(estimate - target_value) <= target.tolerance
        )
        diagnostics.append(
            TargetDiagnostic(
                name=problem.names[index],
                target=target_value,
                initial_estimate=estimate,
                final_estimate=estimate,
                relative_error=float(relative_error),
                within_tolerance=within_tolerance,
            )
        )
    return tuple(diagnostics)


def score_targets(
    frame: Frame,
    targets: TargetSet,
    *,
    weight_entity: str = "household",
    weights: np.ndarray | None = None,
    target_loss_weights: np.ndarray | None = None,
    target_loss_scales: np.ndarray | None = None,
    target_loss_cap: float = 10.0,
    options: Mapping[str, object] | None = None,
    target_rows: StoredTargetRows | None = None,
) -> CalibrationResult:
    """Evaluate a target surface under an existing dataset's weights.

    This is the no-optimizer counterpart to :func:`calibrate`: it compiles the
    same sparse target matrix, evaluates ``A @ weights``, and returns a
    :class:`CalibrationResult` so diagnostics and dashboards can consume scores
    and calibrations through the same schema.

    ``target_rows`` (optional :class:`~microcosm.calibrate.stored_rows.StoredTargetRows`)
    holds measure columns stored as sparse rows. When given, the matrix is
    compiled by
    :func:`~microcosm.calibrate.stored_rows.build_constraint_matrix_from_rows`,
    as :func:`~microcosm.calibrate.solve.calibrate` compiles it: a target whose
    measure names a stored row reads that row for the records ``frame`` holds,
    and every other target is compiled from the frame. The score is the one the
    frame's columns would give if they held the rows' values.
    """
    problem = (
        build_constraint_matrix(frame, targets, weight_entity)
        if target_rows is None
        else build_constraint_matrix_from_rows(
            frame, targets, target_rows, weight_entity
        )
    )
    initial_weights = problem.initial_weights.values.astype(np.float64, copy=True)
    score_weights = (
        initial_weights.copy()
        if weights is None
        else np.asarray(weights, dtype=np.float64).copy()
    )
    if score_weights.shape != initial_weights.shape:
        raise ValueError(
            "weights must align with the compiled weight entity, got shapes "
            f"{score_weights.shape} vs {initial_weights.shape}."
        )

    target_loss_cap = _validate_target_loss_cap(target_loss_cap)
    target_loss_weights_input = _validate_target_loss_weights(
        target_loss_weights,
        (len(targets),),
    )
    target_loss_scales_input = (
        None
        if target_loss_scales is None
        else _validate_target_loss_scales(
            target_loss_scales,
            (len(targets),),
            targets=np.asarray([target.value for target in targets], dtype=np.float64),
        )
    )
    if target_loss_weights_input is None:
        aligned_target_loss_weights = np.ones(
            problem.target_vector.shape,
            dtype=np.float64,
        )
        loss_weights = None
    else:
        weights_by_key = {
            target.key: weight
            for target, weight in zip(
                targets,
                target_loss_weights_input,
                strict=True,
            )
        }
        aligned_target_loss_weights = _validate_target_loss_weights(
            np.asarray(
                [weights_by_key[target.key] for target in problem.targets],
                dtype=np.float64,
            ),
            problem.target_vector.shape,
        )
        if aligned_target_loss_weights is None:  # pragma: no cover - guarded above
            raise RuntimeError(
                "Provided target loss weights were lost during alignment."
            )
        loss_weights = aligned_target_loss_weights

    estimates = problem.estimates(score_weights)
    if target_loss_scales_input is None:
        scales = default_target_loss_scales(problem.target_vector)
    else:
        scales_by_key = {
            target.key: scale
            for target, scale in zip(
                targets,
                target_loss_scales_input,
                strict=True,
            )
        }
        scales = _validate_target_loss_scales(
            np.asarray(
                [scales_by_key[target.key] for target in problem.targets],
                dtype=np.float64,
            ),
            problem.target_vector.shape,
            targets=problem.target_vector,
        )
    loss = relative_error_loss(
        estimates,
        problem.target_vector,
        target_loss_weights=loss_weights,
        target_loss_scales=scales,
        target_loss_cap=target_loss_cap,
    )
    prune_atol = 1e-6 * float(np.mean(initial_weights))
    return CalibrationResult(
        frame=frame,
        weight_entity=problem.weight_entity,
        weights=score_weights,
        initial_weights=initial_weights,
        diagnostics=_target_diagnostics(problem, score_weights),
        loss_trajectory=np.asarray([loss], dtype=np.float64),
        skipped=problem.skipped,
        problem=problem,
        l0_lambda=0.0,
        n_nonzero=int((score_weights > prune_atol).sum()),
        closing_loss=loss,
        target_loss_weights=aligned_target_loss_weights.copy(),
        target_loss_scales=scales.copy(),
        target_loss_cap=target_loss_cap,
        options={
            "method": "score_only",
            "target_loss_cap": float(target_loss_cap),
            "target_loss_weights": _target_loss_weight_options(
                loss_weights,
            ),
            "target_loss_scales": _target_loss_scale_options(
                scales,
                kind="provided"
                if target_loss_scales_input is not None
                else "default_target",
                target_loss_cap=target_loss_cap,
                targets=problem.target_vector,
                target_loss_weights=aligned_target_loss_weights,
            ),
            **dict(options or {}),
        },
        gate_open_probabilities=None,
    )
