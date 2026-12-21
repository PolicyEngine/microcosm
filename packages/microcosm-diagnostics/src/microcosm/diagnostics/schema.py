"""Typed calibration-diagnostics schemas shared by producers and consumers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Final, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    field_validator,
    model_validator,
)

#: The schema current builds publish: 9, with hierarchy labels in catalogs.
CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION: Final[Literal[9]] = 9
#: The schema producers assemble before writing: 8, with every hierarchy
#: label on its row. The writer turns it into schema 9
#: (``catalog_calibration_diagnostics``).
CALIBRATION_DIAGNOSTICS_ASSEMBLY_SCHEMA_VERSION: Final[Literal[8]] = 8
SUPPORTED_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS = frozenset({6, 7, 8, 9})
#: The versions whose rows carry the calibration hierarchy: on each row in
#: schema 8, by reference to ``hierarchy_catalogs`` in schema 9.
HIERARCHY_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS = frozenset({8, 9})
UK_DIAGNOSTICS_SCHEMA_VERSION: Final[Literal[1]] = 1


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must contain a non-whitespace character")
    return value


NonBlankText = Annotated[str, AfterValidator(_require_non_blank)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
NonNegativeFiniteFloat = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]
PositiveFiniteFloat = Annotated[
    float,
    Field(gt=0, allow_inf_nan=False),
]
Fraction = Annotated[
    float,
    Field(ge=0, le=1, allow_inf_nan=False),
]
NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
JsonScalar = str | bool | int | FiniteFloat | None


def _require_finite_numbers(value: object, *, path: str = "$") -> None:
    """Reject non-finite floats anywhere in a current diagnostics value."""

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"diagnostic number at {path} must be finite or null")
        return
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python")
    if isinstance(value, Mapping):
        for key, nested in value.items():
            _require_finite_numbers(nested, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _require_finite_numbers(nested, path=f"{path}[{index}]")


class DiagnosticsModel(BaseModel):
    """Base for immutable schema records with no undeclared fields."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    @model_validator(mode="before")
    @classmethod
    def reject_non_finite_numbers(cls, value: object) -> object:
        _require_finite_numbers(value)
        return value


class Selector(DiagnosticsModel):
    kind: Literal["column", "callable"]
    name: NonBlankText


class HierarchyNode(DiagnosticsModel):
    id: NonBlankText
    label: NonBlankText


class HierarchyCategory(HierarchyNode):
    provider_id: NonBlankText


class HierarchyGeography(HierarchyNode):
    level: NonBlankText


class HierarchyDimension(DiagnosticsModel):
    """A dimension and the value a target selects.

    ``value_rank`` is the position, from 0, of the value's row among its
    source table's rows; absent when the source gives none.
    """

    id: NonBlankText
    label: NonBlankText
    value_id: NonBlankText
    value_label: NonBlankText
    value_rank: NonNegativeInt | None = None


class CalibrationHierarchy(DiagnosticsModel):
    provider: HierarchyNode
    category: HierarchyCategory
    geography: HierarchyGeography
    dimensions: list[HierarchyDimension]
    target: HierarchyNode

    @model_validator(mode="after")
    def category_matches_provider(self) -> CalibrationHierarchy:
        if self.category.provider_id != self.provider.id:
            raise ValueError("hierarchy category provider_id must match provider id")
        dimension_ids = [dimension.id for dimension in self.dimensions]
        if len(dimension_ids) != len(set(dimension_ids)):
            raise ValueError("hierarchy dimension ids must be unique")
        return self


class RegistryTargetMetadata(DiagnosticsModel):
    family: str
    se: float | None
    signed: bool
    notes: str


class TargetDiagnosticV8(DiagnosticsModel):
    name: NonBlankText
    target_name: NonBlankText
    period: int | NonBlankText
    entity: NonBlankText
    measure: Selector
    filter: Selector | None
    source: NonBlankText
    metadata: dict[str, JsonValue]
    target: float | None
    compiled_target: float | None
    initial_estimate: float | None
    final_estimate: float | None
    relative_error: float | None
    within_tolerance: bool | None
    hierarchy: CalibrationHierarchy
    registry: RegistryTargetMetadata | None = None
    target_loss_weight: float | None = None
    target_loss_weight_share: float | None = None
    target_loss_scale: float | None = None
    final_capped_scaled_error: float | None = None
    final_loss_contribution: float | None = None

    @model_validator(mode="after")
    def hierarchy_target_matches_row(self) -> TargetDiagnosticV8:
        if self.hierarchy.target.id != self.target_name:
            raise ValueError("hierarchy target id must match target_name")
        return self


class TargetSurfaceMatrix(DiagnosticsModel):
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)
    nnz: int = Field(ge=0)


class TargetSurface(DiagnosticsModel):
    schema_version: Literal[1]
    weight_entity: NonBlankText
    n_targets: int = Field(gt=0)
    n_records: int = Field(gt=0)
    constraint_matrix: TargetSurfaceMatrix
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    names_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    values_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def reconcile_matrix_shape(self) -> TargetSurface:
        if self.constraint_matrix.rows != self.n_targets:
            raise ValueError("constraint_matrix.rows must equal n_targets")
        if self.constraint_matrix.columns != self.n_records:
            raise ValueError("constraint_matrix.columns must equal n_records")
        if self.constraint_matrix.nnz > (
            self.constraint_matrix.rows * self.constraint_matrix.columns
        ):
            raise ValueError("constraint_matrix.nnz exceeds the matrix capacity")
        return self


class TargetRegistryRef(DiagnosticsModel):
    country: NonBlankText
    version: NonBlankText
    n_specs: int = Field(gt=0)


class SkippedTarget(DiagnosticsModel):
    name: NonBlankText
    reason: NonBlankText


class DiagnosticsWarning(DiagnosticsModel):
    code: NonBlankText
    severity: Literal["warning"]
    message: NonBlankText


class PushedOutTarget(DiagnosticsModel):
    name: NonBlankText
    init_rel: float
    final_rel: float


class PastCapCensus(DiagnosticsModel):
    cap: float = Field(gt=0)
    scale_basis: NonBlankText
    n_targets: int = Field(ge=0)
    initial_past_cap: int = Field(ge=0)
    final_past_cap: int = Field(ge=0)
    escaped: int = Field(ge=0)
    frozen: int = Field(ge=0)
    pushed_out: int = Field(ge=0)
    pushed_out_rows: list[PushedOutTarget]


class TargetLossBasis(DiagnosticsModel):
    formula: NonBlankText
    cap: float = Field(gt=0)
    target_count: int = Field(ge=0)
    total_target_weight: float = Field(gt=0)
    weight_kind: NonBlankText
    scale_kind: NonBlankText
    hash_algorithm: NonBlankText
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


#: ``brma`` is Scotland's 18 Broad Rental Market Areas, where ONS publishes
#: its Scottish private rents (microcosm#1262); its rows have no area
#: rollups, so it is not a local rollup level.
UKGeographyLevel = Literal[
    "national",
    "region",
    "country",
    "local_authority",
    "constituency",
    "brma",
]
UKLocalGeographyLevel = Literal["local_authority", "constituency"]
UKCountry = Literal["England", "Northern Ireland", "Scotland", "Wales"]
UK_TARGET_GEOGRAPHY_LEVELS: Final[tuple[UKGeographyLevel, ...]] = (
    "national",
    "region",
    "country",
    "local_authority",
    "constituency",
    "brma",
)
#: Levels a report may leave out: reports written before the level existed
#: carry no row for it. Current builds always write every level.
UK_OPTIONAL_TARGET_GEOGRAPHY_LEVELS: Final[frozenset[UKGeographyLevel]] = frozenset(
    {"brma"}
)


class UKWeightSummary(DiagnosticsModel):
    n_records: PositiveInt
    positive_weight_records: NonNegativeInt
    zero_weight_records: NonNegativeInt
    total_weight: NonNegativeFiniteFloat
    effective_sample_size: NonNegativeFiniteFloat
    ess_fraction: Fraction
    median_positive_weight: PositiveFiniteFloat | None
    max_weight: NonNegativeFiniteFloat
    max_to_median_positive_weight: (
        Annotated[
            float,
            Field(ge=1, allow_inf_nan=False),
        ]
        | None
    )
    top_1pct_weight_share: Fraction

    @model_validator(mode="after")
    def reconcile_weight_summary(self) -> UKWeightSummary:
        if self.positive_weight_records + self.zero_weight_records != self.n_records:
            raise ValueError(
                "UK positive- and zero-weight record counts must sum to n_records"
            )
        if self.effective_sample_size > self.n_records:
            raise ValueError("UK effective_sample_size cannot exceed n_records")
        if not math.isclose(
            self.ess_fraction,
            self.effective_sample_size / self.n_records,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "UK ess_fraction must equal effective_sample_size/n_records"
            )
        if self.positive_weight_records == 0:
            if (
                self.median_positive_weight is not None
                or self.max_to_median_positive_weight is not None
            ):
                raise ValueError(
                    "UK all-zero weights require null median and max-to-median ratio"
                )
        elif (
            self.median_positive_weight is None
            or self.max_to_median_positive_weight is None
        ):
            raise ValueError(
                "UK positive weights require median and max-to-median ratio"
            )
        elif not math.isclose(
            self.max_to_median_positive_weight,
            self.max_weight / self.median_positive_weight,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "UK max-to-median ratio must equal max_weight/median_positive_weight"
            )
        return self


class UKZeroWeightStratum(DiagnosticsModel):
    stratum: dict[NonBlankText, JsonScalar] = Field(min_length=1)
    rows: NonNegativeInt
    positive_weight_rows: NonNegativeInt
    zero_weight_rows: NonNegativeInt
    weight_sum: NonNegativeFiniteFloat

    @model_validator(mode="after")
    def reconcile_row_counts(self) -> UKZeroWeightStratum:
        if self.positive_weight_rows + self.zero_weight_rows != self.rows:
            raise ValueError("UK zero-weight stratum row counts do not reconcile")
        return self


class UKGeographyPassRate(DiagnosticsModel):
    geography_level: UKGeographyLevel
    n_targets: NonNegativeInt
    n_scored: NonNegativeInt
    n_skipped: NonNegativeInt
    n_within_10pct: NonNegativeInt
    pass_rate: Fraction | None

    @model_validator(mode="after")
    def reconcile_pass_rate(self) -> UKGeographyPassRate:
        if self.n_scored + self.n_skipped != self.n_targets:
            raise ValueError("UK geography scored and skipped counts do not reconcile")
        if self.n_within_10pct > self.n_scored:
            raise ValueError(
                "UK geography passing targets cannot exceed scored targets"
            )
        expected = self.n_within_10pct / self.n_targets if self.n_targets else None
        if expected is None:
            if self.pass_rate is not None:
                raise ValueError("UK empty geography rows require a null pass_rate")
        elif self.pass_rate is None or not math.isclose(
            self.pass_rate,
            expected,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "UK geography pass_rate must equal n_within_10pct/n_targets"
            )
        return self


class UKWeakestFamily(DiagnosticsModel):
    family: NonBlankText
    n_targets: PositiveInt
    n_within_10pct: NonNegativeInt
    pass_rate: Fraction
    worst_target: NonBlankText
    worst_abs_relative_error: NonNegativeFiniteFloat
    loss_contribution: NonNegativeFiniteFloat
    loss_share: Fraction

    @model_validator(mode="after")
    def reconcile_pass_rate(self) -> UKWeakestFamily:
        if self.n_within_10pct > self.n_targets:
            raise ValueError("UK family passing targets cannot exceed total targets")
        if not math.isclose(
            self.pass_rate,
            self.n_within_10pct / self.n_targets,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("UK family pass_rate must equal n_within_10pct/n_targets")
        return self


class UKAreaFit(DiagnosticsModel):
    geography_level: UKLocalGeographyLevel
    area_code: NonBlankText
    country: UKCountry
    n_targets: PositiveInt
    n_within_10pct: NonNegativeInt
    pass_rate: Fraction
    worst_target: NonBlankText
    worst_abs_relative_error: NonNegativeFiniteFloat
    loss_contribution: NonNegativeFiniteFloat
    # The per-area support figures, which the releases built between
    # microcosm#1301 and María's ruling of 2026-10-26 withheld; optional so
    # those payloads still parse. The floor flag rides beside them.
    support_below_floor: bool | None = None
    nonzero_households: NonNegativeInt | None = None
    nonzero_source_households: NonNegativeInt | None = None
    effective_sample_size: NonNegativeFiniteFloat | None = None

    @model_validator(mode="after")
    def reconcile_pass_rate(self) -> UKAreaFit:
        if self.n_within_10pct > self.n_targets:
            raise ValueError("UK area passing targets cannot exceed total targets")
        if not math.isclose(
            self.pass_rate,
            self.n_within_10pct / self.n_targets,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("UK area pass_rate must equal n_within_10pct/n_targets")
        return self


class UKCountryFit(DiagnosticsModel):
    country: UKCountry
    geography_level: UKLocalGeographyLevel
    n_areas: PositiveInt
    n_targets: PositiveInt
    n_within_10pct: NonNegativeInt
    pass_rate: Fraction
    worst_target: NonBlankText
    worst_abs_relative_error: NonNegativeFiniteFloat
    loss_contribution: NonNegativeFiniteFloat

    @model_validator(mode="after")
    def reconcile_pass_rate(self) -> UKCountryFit:
        if self.n_within_10pct > self.n_targets:
            raise ValueError("UK country passing targets cannot exceed total targets")
        if not math.isclose(
            self.pass_rate,
            self.n_within_10pct / self.n_targets,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("UK country pass_rate must equal n_within_10pct/n_targets")
        return self


class UKWeakestAreasByFit(DiagnosticsModel):
    limit: PositiveInt
    n_areas_scored: NonNegativeInt
    bottom_by_fit: list[UKAreaFit]
    countries: list[UKCountryFit]

    @model_validator(mode="after")
    def reconcile_area_counts(self) -> UKWeakestAreasByFit:
        if len(self.bottom_by_fit) > self.limit:
            raise ValueError("UK bottom-by-fit rows cannot exceed limit")
        if len(self.bottom_by_fit) > self.n_areas_scored:
            raise ValueError("UK bottom-by-fit rows cannot exceed n_areas_scored")
        return self


class UKRotatedHoldoutFold(DiagnosticsModel):
    fold: NonNegativeInt
    n_train_targets: NonNegativeInt
    n_holdout_targets: PositiveInt
    holdout_target_indices: list[NonNegativeInt]
    training_national_rows: NonNegativeInt
    holdout_loss: NonNegativeFiniteFloat

    @model_validator(mode="after")
    def reconcile_holdout_indices(self) -> UKRotatedHoldoutFold:
        if len(self.holdout_target_indices) != self.n_holdout_targets:
            raise ValueError(
                "UK holdout target-index count must equal n_holdout_targets"
            )
        if len(set(self.holdout_target_indices)) != len(self.holdout_target_indices):
            raise ValueError("UK holdout target indices must be unique")
        return self


class UKMeasuredRotatedHoldout(DiagnosticsModel):
    report_only: Literal[True]
    method: Literal["rotated_folds"]
    target_loss_cap: PositiveFiniteFloat
    loss_weight_scale: Literal["held_local_grains_only"]
    # The UK local target-weight vocabulary (microcosm#1124); a microcosm-build
    # test pins it to ``UK_LOCAL_TARGET_WEIGHT_RULES``.
    target_weight_rule: Literal[
        "uniform",
        "grain_equal",
        "grain_family_equal",
        "grain_family_equal_sqrt_count",
        "nation_grain_family_equal",
        "nation_grain_family_equal_sqrt_count",
        "nation_nested_loss_family_sqrt_count",
        "nation_nested_loss_family_sized_sqrt_count",
    ]
    population: Literal["held_out_local_targets"]
    grains: list[Literal["constituency", "local_authority", "la"]] = Field(min_length=1)
    n_folds: Annotated[int, Field(ge=2)]
    seed: int
    solve_seed: int
    mean_holdout_loss: NonNegativeFiniteFloat
    worst_holdout_loss: NonNegativeFiniteFloat
    fold_losses: list[NonNegativeFiniteFloat]
    folds: list[UKRotatedHoldoutFold]

    @model_validator(mode="after")
    def reconcile_folds(self) -> UKMeasuredRotatedHoldout:
        if len(set(self.grains)) != len(self.grains):
            raise ValueError("UK holdout grains must be unique")
        if len(self.fold_losses) != self.n_folds or len(self.folds) != self.n_folds:
            raise ValueError("UK holdout must carry one loss and row per fold")
        if {fold.fold for fold in self.folds} != set(range(self.n_folds)):
            raise ValueError("UK holdout fold identifiers must cover 0..n_folds-1")
        if any(
            not math.isclose(
                fold.holdout_loss,
                self.fold_losses[fold.fold],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            for fold in self.folds
        ):
            raise ValueError("UK holdout fold rows must match fold_losses")
        if not math.isclose(
            self.mean_holdout_loss,
            math.fsum(self.fold_losses) / self.n_folds,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("UK mean holdout loss must close over fold_losses")
        if not math.isclose(
            self.worst_holdout_loss,
            max(self.fold_losses),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("UK worst holdout loss must equal the worst fold loss")
        return self


class UKSkippedRotatedHoldout(DiagnosticsModel):
    skipped: Literal[True]


UKRotatedHoldout = UKMeasuredRotatedHoldout | UKSkippedRotatedHoldout


class UKDriftValue(DiagnosticsModel):
    """One quantity at the design weights and at the final weights."""

    design: FiniteFloat
    final: FiniteFloat
    change: FiniteFloat
    relative_change: FiniteFloat | None

    @model_validator(mode="after")
    def reconcile_change(self) -> UKDriftValue:
        if not math.isclose(
            self.change, self.final - self.design, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError("UK drift change must equal final minus design")
        if (self.relative_change is None) != (self.design == 0):
            raise ValueError("UK drift relative change is undefined only at zero")
        return self


class UKConsumptionDrift(DiagnosticsModel):
    """Stage-levelled spend and its composition, design against final weights.

    Report only (microcosm#1113): the stage sets these levels and shares, so
    calibration should barely move them; a large move means a bound row is
    pulling weight onto the columns instead.
    """

    report_only: Literal[True]
    totals: dict[NonBlankText, UKDriftValue] = Field(min_length=1)
    shares: dict[NonBlankText, UKDriftValue] = Field(min_length=1)


#: The fields of a target row that the model's weights produce. A row whose
#: model figures a UK build withholds carries none of them (microcosm#1262).
UK_MODEL_FIGURE_FIELDS: Final[tuple[str, ...]] = (
    "initial_estimate",
    "final_estimate",
    "relative_error",
    "within_tolerance",
    "final_capped_scaled_error",
    "final_loss_contribution",
)
#: The solve options a UK payload keeps while any row is withheld: settings,
#: not outcomes. Every other option reads null, since an outcome recorded
#: there may cover every row, as the iterate-selection receipt's losses do
#: (microcosm#1262).
UK_WITHHELD_PUBLISHED_OPTIONS: Final[frozenset[str]] = frozenset(
    {
        "budget_basis",
        "epochs",
        "feasible_draw_pi_hi",
        "gate_initialization_supplied",
        "iterate_selection",
        "l1_lambda",
        "l1_penalty",
        "l2_anchor",
        "l2_anchor_weights_supplied",
        "l2_basis",
        "l2_lambda",
        "l2_penalty",
        "learning_rate",
        "mass",
        "mass_parametrization",
        "mass_reason",
        "matrix_format",
        "max_weight_ratio",
        "method",
        "seed",
        "target_loss_cap",
        "target_loss_scales",
        "target_loss_weights",
        "target_records",
        "warm_start_weights",
    }
)
#: The iterate-selection receipt's fields kept while any row is withheld; its
#: selected and closing iterates' losses cover every row and read null.
UK_WITHHELD_PUBLISHED_ITERATE_FIELDS: Final[frozenset[str]] = frozenset(
    {"rule", "selected_epoch", "epochs_executed", "epoch_convention"}
)


class UKWithheldModelFigures(DiagnosticsModel):
    """Target rows whose model figures stay in the build (microcosm#1262).

    A row resting on fewer than ``min_source_households`` distinct source
    households keeps its place without its model figures. While any does, the
    payload's totals are restated over the published rows (``totals_basis``)
    so that none can be differenced against them, and its loss trajectory is
    empty.
    """

    targets: int = Field(gt=0)
    min_source_households: int = Field(gt=0)
    totals_basis: Literal["published_rows"]
    note: NonBlankText


class UKDiagnosticsV1(DiagnosticsModel):
    schema_version: Literal[UK_DIAGNOSTICS_SCHEMA_VERSION]
    weights: UKWeightSummary
    zero_weight_rows_by_stratum: list[UKZeroWeightStratum] = Field(min_length=1)
    target_pass_rates_by_geography_level: list[UKGeographyPassRate]
    target_observation_basis: dict[NonBlankText, NonBlankText]
    weakest_families: list[UKWeakestFamily] | None = None
    weakest_areas_by_fit: UKWeakestAreasByFit | None = None
    rotated_holdout: UKRotatedHoldout | None = None
    consumption_drift: UKConsumptionDrift | None = None
    model_figures_withheld: UKWithheldModelFigures | None = None

    @model_validator(mode="after")
    def reconcile_uk_diagnostics(self) -> UKDiagnosticsV1:
        stratum_rows = sum(row.rows for row in self.zero_weight_rows_by_stratum)
        stratum_positive = sum(
            row.positive_weight_rows for row in self.zero_weight_rows_by_stratum
        )
        stratum_zero = sum(
            row.zero_weight_rows for row in self.zero_weight_rows_by_stratum
        )
        if stratum_rows != self.weights.n_records:
            raise ValueError(
                "UK zero-weight stratum rows do not reconcile to weights.n_records"
            )
        if stratum_positive != self.weights.positive_weight_records:
            raise ValueError(
                "UK positive stratum rows do not reconcile to positive_weight_records"
            )
        if stratum_zero != self.weights.zero_weight_records:
            raise ValueError(
                "UK zero-weight stratum rows do not reconcile to zero_weight_records"
            )
        levels = [
            row.geography_level for row in self.target_pass_rates_by_geography_level
        ]
        if len(levels) != len(set(levels)):
            raise ValueError("UK geography pass-rate levels must be unique")
        expected_levels = set(UK_TARGET_GEOGRAPHY_LEVELS)
        missing = sorted(
            expected_levels - set(levels) - UK_OPTIONAL_TARGET_GEOGRAPHY_LEVELS
        )
        unexpected = sorted(set(levels) - expected_levels)
        if missing or unexpected:
            raise ValueError(
                "UK geography pass rates are missing level(s) or contain "
                f"unexpected levels: missing={missing}, unexpected={unexpected}"
            )
        if (self.weakest_families is None) != (self.weakest_areas_by_fit is None):
            raise ValueError(
                "UK local fit diagnostics require both family and area summaries"
            )
        return self


def _reconcile_diagnostics_counts(
    diagnostics: CalibrationDiagnosticsV8 | CalibrationDiagnosticsV9,
) -> None:
    """Counts that schema 8 and schema 9 documents must both reconcile."""

    if diagnostics.target_surface.n_targets != len(diagnostics.targets):
        raise ValueError("target_surface.n_targets must equal len(targets)")
    if diagnostics.target_registry.n_specs < len(diagnostics.targets):
        raise ValueError("target_registry.n_specs cannot be less than len(targets)")
    if diagnostics.target_surface.n_records != diagnostics.n_records:
        raise ValueError("target_surface.n_records must equal n_records")
    if diagnostics.n_nonzero > diagnostics.n_records:
        raise ValueError("n_nonzero cannot exceed n_records")
    if diagnostics.target_registry.country == "uk":
        if diagnostics.uk_diagnostics is None:
            raise ValueError(
                "UK calibration diagnostics require a uk_diagnostics block"
            )
        uk = diagnostics.uk_diagnostics
        if uk.weights.n_records != diagnostics.n_records:
            raise ValueError("UK weights.n_records must match top-level n_records")
        if diagnostics.effective_sample_size is None or not math.isclose(
            uk.weights.effective_sample_size,
            diagnostics.effective_sample_size,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "UK weights.effective_sample_size must match the top-level value"
            )
        if diagnostics.top_1pct_weight_share is None or not math.isclose(
            uk.weights.top_1pct_weight_share,
            diagnostics.top_1pct_weight_share,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "UK weights.top_1pct_weight_share must match the top-level value"
            )
        total_targets = sum(
            row.n_targets for row in uk.target_pass_rates_by_geography_level
        )
        total_scored = sum(
            row.n_scored for row in uk.target_pass_rates_by_geography_level
        )
        total_skipped = sum(
            row.n_skipped for row in uk.target_pass_rates_by_geography_level
        )
        if total_targets != diagnostics.target_registry.n_specs:
            raise ValueError(
                "UK geography target counts must match target_registry.n_specs"
            )
        if total_scored != len(diagnostics.targets):
            raise ValueError(
                "UK geography scored counts must match the target row count"
            )
        if total_skipped != len(diagnostics.skipped):
            raise ValueError(
                "UK geography skipped counts must match the skipped row count"
            )
    elif diagnostics.uk_diagnostics is not None:
        raise ValueError(
            "uk_diagnostics is only valid when target_registry.country is 'uk'"
        )


class CalibrationDiagnosticsV8(DiagnosticsModel):
    """Schema 8: every target row carries its complete hierarchy, labels included.

    Producers assemble this document; the writer publishes it as schema 9
    (``CalibrationDiagnosticsV9``), and releases published before schema 9
    carry it as written.
    """

    schema_version: Literal[8]
    weight_entity: NonBlankText
    options: dict[str, JsonValue]
    target_surface: TargetSurface
    target_registry: TargetRegistryRef
    l0_lambda: float | None
    n_nonzero: int = Field(ge=0)
    n_records: int = Field(gt=0)
    initial_loss: float | None
    final_loss: float | None
    fraction_within_10pct: float | None
    effective_sample_size: float | None
    realized_max_weight_ratio: float | None
    top_1pct_weight_share: float | None
    loss_trajectory: list[float | None]
    skipped: list[SkippedTarget]
    past_cap_census: PastCapCensus | None
    diagnostic_warnings: list[DiagnosticsWarning]
    targets: list[TargetDiagnosticV8]
    target_loss_basis: TargetLossBasis | None = None
    build: dict[str, JsonValue] | None = None
    uk_diagnostics: UKDiagnosticsV1 | None = None

    @field_validator(
        "l0_lambda",
        "initial_loss",
        "final_loss",
        "fraction_within_10pct",
        "effective_sample_size",
        "realized_max_weight_ratio",
        "top_1pct_weight_share",
    )
    @classmethod
    def finite_optional_scalar(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("diagnostic scalars must be finite or null")
        return value

    @model_validator(mode="after")
    def reconcile_counts(self) -> CalibrationDiagnosticsV8:
        _reconcile_diagnostics_counts(self)
        return self


class HierarchyProviderEntry(DiagnosticsModel):
    id: NonBlankText
    label: NonBlankText


class HierarchyCategoryEntry(DiagnosticsModel):
    id: NonBlankText
    label: NonBlankText
    provider_id: NonBlankText


class HierarchyGeographyEntry(DiagnosticsModel):
    id: NonBlankText
    label: NonBlankText
    level: NonBlankText


class HierarchyDimensionValueEntry(DiagnosticsModel):
    """One value of a catalog dimension.

    ``rank`` is the rows' ``value_rank`` for the value: the position, from 0,
    of its row among its source table's rows. It is absent when no row ranks
    the value, and for every value of a dimension whose rows rank a value two
    ways or give two values in one category the same rank
    (``catalog_calibration_diagnostics``). Ranks order values within one
    category: a reader sorts the values that category's rows select by
    ``rank``, with unranked values last. Values from different categories
    can share a rank, so ranks do not order a dimension's whole list.
    """

    id: NonBlankText
    label: NonBlankText
    rank: NonNegativeInt | None = None


class HierarchyDimensionEntry(DiagnosticsModel):
    id: NonBlankText
    label: NonBlankText
    values: list[HierarchyDimensionValueEntry]

    @model_validator(mode="after")
    def value_ids_are_unique(self) -> HierarchyDimensionEntry:
        seen: set[str] = set()
        for value in self.values:
            if value.id in seen:
                raise ValueError(
                    f"hierarchy_catalogs dimension {self.id} lists value "
                    f"{value.id} twice"
                )
            seen.add(value.id)
        return self


class HierarchyCatalogs(DiagnosticsModel):
    """Each hierarchy label, declared once (schema 9).

    A category names its provider; a dimension lists its values. Entries are
    arrays, so a repeated ID stays visible to any reader.
    """

    providers: list[HierarchyProviderEntry]
    categories: list[HierarchyCategoryEntry]
    geographies: list[HierarchyGeographyEntry]
    dimensions: list[HierarchyDimensionEntry]

    @model_validator(mode="after")
    def identifiers_are_unique_and_providers_listed(self) -> HierarchyCatalogs:
        for name in ("providers", "categories", "geographies", "dimensions"):
            seen: set[str] = set()
            for entry in getattr(self, name):
                if entry.id in seen:
                    raise ValueError(
                        f"hierarchy_catalogs.{name} lists {entry.id} twice"
                    )
                seen.add(entry.id)
        providers = {provider.id for provider in self.providers}
        for category in self.categories:
            if category.provider_id not in providers:
                raise ValueError(
                    f"category {category.id} refers to provider "
                    f"{category.provider_id}, which hierarchy_catalogs.providers "
                    "does not list"
                )
        return self


class HierarchyDimensionReference(DiagnosticsModel):
    id: NonBlankText
    value_id: NonBlankText


class CatalogHierarchyReference(DiagnosticsModel):
    """A schema 9 row's hierarchy: catalog IDs, and the target's own label.

    The provider is the category's. ``dimensions`` keep producer order; each
    ``value_id`` is listed under its own dimension in the catalog.
    """

    category_id: NonBlankText
    geography_id: NonBlankText
    dimensions: list[HierarchyDimensionReference]
    target: HierarchyNode

    @model_validator(mode="after")
    def dimension_ids_are_unique(self) -> CatalogHierarchyReference:
        dimension_ids = [dimension.id for dimension in self.dimensions]
        if len(dimension_ids) != len(set(dimension_ids)):
            raise ValueError("hierarchy dimension ids must be unique")
        return self


class TargetDiagnosticV9(DiagnosticsModel):
    """A schema 8 target row whose hierarchy refers to the catalogs.

    The fields are schema 8's, in the same order; only ``hierarchy`` differs.
    """

    name: NonBlankText
    target_name: NonBlankText
    period: int | NonBlankText
    entity: NonBlankText
    measure: Selector
    filter: Selector | None
    source: NonBlankText
    metadata: dict[str, JsonValue]
    target: float | None
    compiled_target: float | None
    initial_estimate: float | None
    final_estimate: float | None
    relative_error: float | None
    within_tolerance: bool | None
    hierarchy: CatalogHierarchyReference
    registry: RegistryTargetMetadata | None = None
    target_loss_weight: float | None = None
    target_loss_weight_share: float | None = None
    target_loss_scale: float | None = None
    final_capped_scaled_error: float | None = None
    final_loss_contribution: float | None = None

    @model_validator(mode="after")
    def hierarchy_target_matches_row(self) -> TargetDiagnosticV9:
        if self.hierarchy.target.id != self.target_name:
            raise ValueError("hierarchy target id must match target_name")
        return self


class CalibrationDiagnosticsV9(DiagnosticsModel):
    """The calibration-diagnostics schema current builds publish.

    Schema 8 with each provider, category, geography and dimension label
    declared once in ``hierarchy_catalogs`` and referred to by ID from the
    rows, so one identifier cannot carry two labels. Every other field is
    schema 8's.
    """

    schema_version: Literal[9]
    weight_entity: NonBlankText
    options: dict[str, JsonValue]
    target_surface: TargetSurface
    target_registry: TargetRegistryRef
    l0_lambda: float | None
    n_nonzero: int = Field(ge=0)
    n_records: int = Field(gt=0)
    initial_loss: float | None
    final_loss: float | None
    fraction_within_10pct: float | None
    effective_sample_size: float | None
    realized_max_weight_ratio: float | None
    top_1pct_weight_share: float | None
    loss_trajectory: list[float | None]
    skipped: list[SkippedTarget]
    past_cap_census: PastCapCensus | None
    diagnostic_warnings: list[DiagnosticsWarning]
    hierarchy_catalogs: HierarchyCatalogs
    targets: list[TargetDiagnosticV9]
    target_loss_basis: TargetLossBasis | None = None
    build: dict[str, JsonValue] | None = None
    uk_diagnostics: UKDiagnosticsV1 | None = None

    @field_validator(
        "l0_lambda",
        "initial_loss",
        "final_loss",
        "fraction_within_10pct",
        "effective_sample_size",
        "realized_max_weight_ratio",
        "top_1pct_weight_share",
    )
    @classmethod
    def finite_optional_scalar(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("diagnostic scalars must be finite or null")
        return value

    @model_validator(mode="after")
    def reconcile_counts(self) -> CalibrationDiagnosticsV9:
        _reconcile_diagnostics_counts(self)
        return self

    @model_validator(mode="after")
    def rows_refer_to_catalog_entries(self) -> CalibrationDiagnosticsV9:
        catalogs = self.hierarchy_catalogs
        categories = {category.id for category in catalogs.categories}
        geographies = {geography.id for geography in catalogs.geographies}
        dimension_values = {
            dimension.id: {value.id for value in dimension.values}
            for dimension in catalogs.dimensions
        }
        for row in self.targets:
            reference = row.hierarchy
            if reference.category_id not in categories:
                raise ValueError(
                    f"target {row.name}: category {reference.category_id} is not "
                    "in hierarchy_catalogs"
                )
            if reference.geography_id not in geographies:
                raise ValueError(
                    f"target {row.name}: geography {reference.geography_id} is not "
                    "in hierarchy_catalogs"
                )
            for dimension in reference.dimensions:
                values = dimension_values.get(dimension.id)
                if values is None:
                    raise ValueError(
                        f"target {row.name}: dimension {dimension.id} is not in "
                        "hierarchy_catalogs"
                    )
                if dimension.value_id not in values:
                    raise ValueError(
                        f"target {row.name}: value {dimension.value_id} is not "
                        f"listed under dimension {dimension.id}"
                    )
        return self


class LegacyCalibrationDiagnostics(BaseModel):
    """Typed common envelope retained for immutable schema-6/7 releases."""

    model_config = ConfigDict(extra="allow", frozen=True, strict=False)

    schema_version: Literal[6, 7]
    weight_entity: str = Field(min_length=1)
    options: dict[str, JsonValue]
    target_surface: dict[str, JsonValue]
    target_registry: dict[str, JsonValue]
    targets: list[dict[str, JsonValue]]
    loss_trajectory: list[float | None]
    skipped: list[dict[str, JsonValue]]


CalibrationDiagnostics = Annotated[
    CalibrationDiagnosticsV9 | CalibrationDiagnosticsV8 | LegacyCalibrationDiagnostics,
    Field(discriminator="schema_version"),
]
CALIBRATION_DIAGNOSTICS_ADAPTER = TypeAdapter(CalibrationDiagnostics)


def parse_calibration_diagnostics(value: object) -> CalibrationDiagnostics:
    """Validate a decoded diagnostics document and return its typed model."""

    return CALIBRATION_DIAGNOSTICS_ADAPTER.validate_python(value)


def calibration_diagnostics_json_schema() -> dict[str, JsonValue]:
    """Return the machine-readable schema generated from the typed models."""

    return CALIBRATION_DIAGNOSTICS_ADAPTER.json_schema()
