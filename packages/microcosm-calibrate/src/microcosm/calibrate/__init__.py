"""microcosm.calibrate: the representation operator of the microcosm stack.

The only place :class:`~microcosm.frame.WeightKind.CALIBRATED` weights are
produced. Compiles declared facts as sum targets — including count-like facts
represented by prepared indicator/count columns — into a sparse linear
constraint system over a :class:`~microcosm.frame.Frame`, then solves for the
weight vector that best reproduces them under capped weighted MAPE,
``weighted_mean(min(abs((A @ w - b) / scale), cap))``. The default
``method="adam"`` path uses torch Adam over log-weights (positivity by
construction); ``method="prox"`` uses proximal gradient over non-negative weight
ratios for L1 selection. Multi-period targets stack as ``(target, period)`` rows
over the *same* weight vector — the charter's "one weight per trajectory".

Load-bearing options beyond the fit include: ``mass`` ("free" or "conserve") to
control the total; ``max_weight_ratio`` as a hard per-record bound (the guard
against tail "landmine" records detonating on reweight); ``target_records`` for
hard-concrete L0 pruning with budget control — the solver searches
``l0_lambda`` so the achieved non-zero count tracks the budget (the
generate-big-then-prune path); ``l1_lambda`` with ``method="prox"`` as a
proximal selection penalty; and experimental ``l2_lambda`` as a soft
concentration penalty. Under L0 gates, ``l2_lambda`` penalizes latent pre-gate
weights so a nearly closed gate cannot hide an exploding underlying weight.
``l2_basis`` selects that penalty's form: the historical record-weighted
``mean(r ** 2)`` (default) or GREG's design-weighted chi-square distance, which
pulls toward the design weights themselves. ``l0_lambda`` alone prunes at a
fixed penalty.

Importing this shard asserts compatibility with the installed
:mod:`microcosm.frame` kernel — the constellation mechanism from DESIGN.md: a
shard pins ``microcosm-frame`` in its metadata *and* checks the kernel major at
import, so a resolver that ignores ``[tool.uv.sources]`` cannot silently
assemble an incompatible pair.
"""

from microcosm.frame import __version__ as _frame_version

#: The microcosm-frame major this shard is built against. The kernel is
#: pre-1.0, so during the 0.x line compatibility is pinned at the *minor* level
#: (0.x and 0.y may differ incompatibly); from 1.0 on this becomes the major.
#: Kept in lockstep with the ``microcosm-frame>=...`` floor in ``pyproject.toml``.
_REQUIRED_FRAME_SERIES = (0, 1)


def _assert_frame_compatible(version: str, required: tuple[int, int]) -> None:
    """Raise unless the installed microcosm-frame is the expected series.

    Args:
        version: The installed ``microcosm.frame.__version__``.
        required: The ``(major, minor)`` series this shard requires. The minor
            is enforced only while the major is ``0`` (the pre-1.0 convention
            that 0.x minors may break compatibility); from major ``1`` on, only
            the major must match.

    Raises:
        ImportError: If the installed kernel is outside the required series. The
            message names both versions and the fix.
    """
    parts = version.split(".")
    try:
        installed = (int(parts[0]), int(parts[1]))
    except (IndexError, ValueError):  # pragma: no cover - defensive
        raise ImportError(
            f"microcosm-calibrate cannot parse microcosm-frame version "
            f"{version!r}; expected a {required[0]}.{required[1]}.x kernel."
        ) from None

    if required[0] == 0:
        compatible = installed == required
        expected = f"{required[0]}.{required[1]}.x"
    else:
        compatible = installed[0] == required[0]
        expected = f"{required[0]}.x"

    if not compatible:
        raise ImportError(
            f"microcosm-calibrate requires microcosm-frame {expected}, but "
            f"{version} is installed. Install the matching constellation "
            "(the workspace releases the shards in lockstep): upgrade or pin "
            f"microcosm-frame to {expected}."
        )


_assert_frame_compatible(_frame_version, _REQUIRED_FRAME_SERIES)

from microcosm.calibrate._target_loss_attribution import (  # noqa: E402
    TARGET_LOSS_ATTRIBUTION_ABS_TOLERANCE,
    TARGET_LOSS_ATTRIBUTION_REL_TOLERANCE,
    TARGET_LOSS_ATTRIBUTION_WARNING_CODES,
    TARGET_LOSS_BASIS_HASH_ALGORITHM,
)
from microcosm.calibrate.diagnostics import (  # noqa: E402 - after the compat gate
    CALIBRATION_DIAGNOSTICS_ASSEMBLY_SCHEMA_VERSION,
    CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION,
    diagnostics_payload,
    past_cap_census,
    target_surface_payload,
    write_calibration_diagnostics,
)
from microcosm.calibrate.dropped_matrix import (  # noqa: E402 - after compat gate
    ConstraintMatrixDroppedError,
    DroppedConstraintMatrix,
    without_constraint_matrix,
)
from microcosm.calibrate.exact_k import (  # noqa: E402 - after the compat gate
    assert_exact_k_support,
    exact_k_design_feasibility,
    select_exact_k,
)
from microcosm.calibrate.hierarchy import (  # noqa: E402 - after compat gate
    CalibrationHierarchy,
    CalibrationHierarchySeed,
    HierarchyCategory,
    HierarchyDimension,
    HierarchyGeography,
    HierarchyNode,
)
from microcosm.calibrate.matrix import (  # noqa: E402 - after the compat gate
    CalibrationProblem,
    SkippedTarget,
    build_constraint_matrix,
)
from microcosm.calibrate.monetary_binding import (  # noqa: E402 - after compat gate
    MonetaryBindingIntegrityError,
)
from microcosm.calibrate.provider_labels import (  # noqa: E402 - after compat gate
    CALIBRATION_PROVIDER_LABELS_BY_COUNTRY,
    US_CALIBRATION_PROVIDER_LABELS,
    calibration_provider_label,
)
from microcosm.calibrate.raking import (  # noqa: E402 - after the compat gate
    DEFAULT_MARGIN_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    RakingConvergenceError,
    RakingError,
    RakingInfeasibleError,
    RakingResult,
    bounded_raking,
    kl_distance,
)
from microcosm.calibrate.registry import (  # noqa: E402 - after the compat gate
    TargetRegistry,
    TargetSpec,
    specs_from_pe_surface,
)
from microcosm.calibrate.score import (  # noqa: E402 - after the compat gate
    score_targets,
)
from microcosm.calibrate.solve import (  # noqa: E402 - after the compat gate
    CONSERVE_MASS,
    FREE_MASS,
    L2_BASES,
    L2_BASIS_CHI_SQUARE,
    L2_BASIS_RECORD,
    MASS_PARAMETRIZATION_PROJECTION,
    MASS_PARAMETRIZATION_SOFTMAX,
    MASS_PARAMETRIZATIONS,
    CalibrationResult,
    L0RefitResult,
    TargetDiagnostic,
    calibrate,
    calibrate_l0_refit,
    chi_square_distance,
    default_target_loss_scales,
    effective_sample_size,
    rebuild_calibration_result,
    refit_l0_selection,
    relative_error_loss,
)
from microcosm.calibrate.static_aging import (  # noqa: E402 - after the compat gate
    ADAM,
    AGING_METHODS,
    BOUNDS_LADDER,
    COUNT_FORM,
    DISTANCE_FORMS,
    FIXED_BOUNDS,
    MARITAL_AGE_BANDS,
    MARITAL_LEVELS_CALIBRATED,
    MARITAL_STATUSES,
    MEAN_FORM,
    RAKING,
    RATIO_BOUNDS,
    BoundsRung,
    CellPooling,
    ColumnGroup,
    ColumnGroupFactor,
    DemographicProjection,
    NestedMargin,
    PersonDistance,
    SeriesProjection,
    StaticAgingResult,
    UncoveredPersons,
    WeightShift,
    YearProjection,
    age_band,
    cbo_marital_projection,
    cbo_population_projection,
    five_year_age_pooling,
    score_predictions,
    ssa_marital_projection,
    ssa_population_projection,
    static_aging,
    weight_shift,
)
from microcosm.calibrate.stored_rows import (  # noqa: E402 - after the compat gate
    StoredTargetRows,
    build_constraint_matrix_from_rows,
)
from microcosm.calibrate.target import (  # noqa: E402 - after the compat gate
    Target,
    TargetSet,
)
from microcosm.calibrate.variable_labels import (  # noqa: E402 - after compat gate
    CALIBRATION_VARIABLE_LABELS_BY_COUNTRY,
    US_CALIBRATION_VARIABLE_LABELS,
    calibration_variable_label,
)
from microcosm.diagnostics import (  # noqa: E402 - after the compat gate
    DiagnosticsWriteFailure,
    DiagnosticsWriteOutcome,
    DiagnosticsWriteSuccess,
    parse_calibration_diagnostics,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MARGIN_TOLERANCE",
    "DEFAULT_MAX_ITERATIONS",
    "RakingConvergenceError",
    "RakingError",
    "RakingInfeasibleError",
    "RakingResult",
    "bounded_raking",
    "kl_distance",
    "ADAM",
    "AGING_METHODS",
    "BOUNDS_LADDER",
    "COUNT_FORM",
    "DISTANCE_FORMS",
    "FIXED_BOUNDS",
    "MARITAL_AGE_BANDS",
    "MARITAL_LEVELS_CALIBRATED",
    "MARITAL_STATUSES",
    "MEAN_FORM",
    "RAKING",
    "RATIO_BOUNDS",
    "BoundsRung",
    "CellPooling",
    "ColumnGroup",
    "ColumnGroupFactor",
    "DemographicProjection",
    "NestedMargin",
    "PersonDistance",
    "SeriesProjection",
    "StaticAgingResult",
    "UncoveredPersons",
    "WeightShift",
    "YearProjection",
    "age_band",
    "cbo_marital_projection",
    "cbo_population_projection",
    "five_year_age_pooling",
    "score_predictions",
    "ssa_marital_projection",
    "ssa_population_projection",
    "static_aging",
    "weight_shift",
    "CALIBRATION_DIAGNOSTICS_ASSEMBLY_SCHEMA_VERSION",
    "CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION",
    "DiagnosticsWriteFailure",
    "DiagnosticsWriteOutcome",
    "DiagnosticsWriteSuccess",
    "CALIBRATION_PROVIDER_LABELS_BY_COUNTRY",
    "CALIBRATION_VARIABLE_LABELS_BY_COUNTRY",
    "CONSERVE_MASS",
    "FREE_MASS",
    "L2_BASES",
    "L2_BASIS_CHI_SQUARE",
    "L2_BASIS_RECORD",
    "MASS_PARAMETRIZATION_PROJECTION",
    "MASS_PARAMETRIZATION_SOFTMAX",
    "MASS_PARAMETRIZATIONS",
    "TARGET_LOSS_ATTRIBUTION_ABS_TOLERANCE",
    "TARGET_LOSS_ATTRIBUTION_REL_TOLERANCE",
    "TARGET_LOSS_ATTRIBUTION_WARNING_CODES",
    "TARGET_LOSS_BASIS_HASH_ALGORITHM",
    "CalibrationProblem",
    "ConstraintMatrixDroppedError",
    "DroppedConstraintMatrix",
    "CalibrationHierarchy",
    "CalibrationHierarchySeed",
    "CalibrationResult",
    "L0RefitResult",
    "MonetaryBindingIntegrityError",
    "HierarchyCategory",
    "HierarchyDimension",
    "HierarchyGeography",
    "HierarchyNode",
    "SkippedTarget",
    "StoredTargetRows",
    "Target",
    "TargetDiagnostic",
    "TargetRegistry",
    "TargetSet",
    "TargetSpec",
    "US_CALIBRATION_PROVIDER_LABELS",
    "US_CALIBRATION_VARIABLE_LABELS",
    "build_constraint_matrix",
    "build_constraint_matrix_from_rows",
    "calibrate",
    "calibrate_l0_refit",
    "calibration_provider_label",
    "calibration_variable_label",
    "assert_exact_k_support",
    "exact_k_design_feasibility",
    "chi_square_distance",
    "default_target_loss_scales",
    "effective_sample_size",
    "rebuild_calibration_result",
    "refit_l0_selection",
    "without_constraint_matrix",
    "diagnostics_payload",
    "past_cap_census",
    "relative_error_loss",
    "score_targets",
    "select_exact_k",
    "specs_from_pe_surface",
    "target_surface_payload",
    "write_calibration_diagnostics",
    "parse_calibration_diagnostics",
    "__version__",
]
